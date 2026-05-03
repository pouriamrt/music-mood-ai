from __future__ import annotations

import time
from multiprocessing import Queue
from pathlib import Path
from typing import Any

import cv2

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import Heartbeat, VAEstimate
from music_mood_ai.ipc.shared_frame import SharedFrameRing
from music_mood_ai.perception.camera import open_camera
from music_mood_ai.perception.face_detector import YuNetDetector, download_yunet_weights
from music_mood_ai.perception.face_model import FaceModel, download_weights
from music_mood_ai.perception.russell_grid import project as project_softmax_to_va
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s

READ_FAIL_LOG_THRESHOLD: int = 30  # ~1 sec at 30 fps before we warn
READ_FAIL_BAIL_THRESHOLD: int = 300  # ~10 sec before we give up


def run_face_worker(
    *,
    settings: Settings,
    estimates_q: Queue[Any],
    heartbeat_q: Queue[Any],
    frame_ring_name: str,
    stop_flag: Any,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("face_worker: starting")

    cache_dir = Path(settings.paths.weights_cache).expanduser()
    weights = download_weights(cache_dir)
    yunet_weights = download_yunet_weights(cache_dir)
    model = FaceModel(weights)
    face_detector = YuNetDetector(
        yunet_weights,
        frame_size=(settings.face.frame_width, settings.face.frame_height),
    )

    cap = open_camera(
        settings.face.camera_index,
        settings.face.frame_width,
        settings.face.frame_height,
    )
    if cap is None:
        logger.error(
            "face_worker: camera not available (tried DSHOW + MSMF). "
            "Close any other app using the webcam (Chrome/Edge tabs, Teams, "
            "Zoom, OBS) and wait ~30s for Windows to reap stuck handles."
        )
        # Just exit — the supervisor respawns dead workers. Posting
        # SHUTDOWN_SENTINEL would also kill decision_worker (shared queue),
        # which is collateral damage from a recoverable camera contention.
        return

    ring = SharedFrameRing(
        name=frame_ring_name,
        height=settings.face.frame_height,
        width=settings.face.frame_width,
    )
    expected_h = settings.face.frame_height
    expected_w = settings.face.frame_width

    last_face_ts = monotonic_s()
    last_heartbeat = 0.0
    consecutive_read_failures = 0
    actual_size_logged = False

    try:
        while not stop_flag.is_set():
            ok, bgr = cap.read()
            if not ok:
                consecutive_read_failures += 1
                if consecutive_read_failures == READ_FAIL_LOG_THRESHOLD:
                    logger.warning(
                        f"face_worker: {READ_FAIL_LOG_THRESHOLD} consecutive "
                        f"frame-grab failures — camera may have been disconnected "
                        f"or claimed by another app."
                    )
                if consecutive_read_failures >= READ_FAIL_BAIL_THRESHOLD:
                    logger.error(
                        f"face_worker: {READ_FAIL_BAIL_THRESHOLD} consecutive "
                        f"failures — bailing so the supervisor can respawn us."
                    )
                    return
                time.sleep(0.05)
                continue
            consecutive_read_failures = 0
            now = monotonic_s()

            # Webcams routinely ignore CAP_PROP_FRAME_WIDTH/HEIGHT on Windows
            # DSHOW and return their native resolution. The shared ring is
            # sized to settings.face.frame_*; if we don't normalize here,
            # ring.write throws ValueError → worker dies → respawn loop and
            # the UI sees a frozen frame from the last successful write.
            if bgr.shape[:2] != (expected_h, expected_w):
                if not actual_size_logged:
                    logger.warning(
                        f"face_worker: camera returned {bgr.shape[1]}x{bgr.shape[0]} "
                        f"(requested {expected_w}x{expected_h}) — resizing every frame"
                    )
                    actual_size_logged = True
                bgr = cv2.resize(bgr, (expected_w, expected_h))
            elif not actual_size_logged:
                logger.info(f"face_worker: camera native size {expected_w}x{expected_h}")
                actual_size_logged = True

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ring.write(rgb, ts=now)

            detections = face_detector.detect(bgr)
            if detections:
                x, y, ww, hh, score = detections[0]
                h, w = rgb.shape[:2]
                x = max(0, x)
                y = max(0, y)
                ww = min(w - x, ww)
                hh = min(h - y, hh)
                if ww > 30 and hh > 30:
                    crop = rgb[y:y + hh, x:x + ww]
                    crop = cv2.resize(crop, (224, 224))
                    sm, _v_unused, _a_unused = model.infer(crop)
                    label = max(sm, key=lambda k: sm[k])
                    conf = score * sm[label]
                    # Derive (valence, arousal) from the 8-class softmax via
                    # Russell-circumplex projection rather than the model's
                    # regression head. The regression head has very low
                    # dynamic range — it barely registers strong emotions —
                    # while the softmax is what HSEmotion is actually good
                    # at. The projection produces wide-swing VA values
                    # proportional to classification confidence.
                    # HSEmotion labels "anger"; russell_grid uses "angry".
                    sm_for_projection = {
                        ("angry" if k == "anger" else k): v for k, v in sm.items()
                    }
                    valence, arousal = project_softmax_to_va(sm_for_projection)
                    estimates_q.put(VAEstimate(
                        source="face", valence=valence, arousal=arousal,
                        confidence=conf, ts_capture=now, ts_emit=monotonic_s(),
                        raw_label=label, raw_softmax=sm,
                    ))
                    last_face_ts = now
            elif now - last_face_ts > settings.face.no_face_grace_s:
                estimates_q.put(VAEstimate(
                    source="face", valence=0.0, arousal=0.0, confidence=0.0,
                    ts_capture=now, ts_emit=monotonic_s(),
                    raw_label=None, raw_softmax={},
                ))

            if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
                heartbeat_q.put(Heartbeat(pid=0, name="face_worker", ts=now))
                last_heartbeat = now
    finally:
        cap.release()
        ring.close()
        logger.info("face_worker: exiting")
