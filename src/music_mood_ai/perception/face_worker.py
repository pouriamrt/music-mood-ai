from __future__ import annotations

import time
from multiprocessing import Queue
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import SHUTDOWN_SENTINEL, Heartbeat, VAEstimate
from music_mood_ai.ipc.shared_frame import SharedFrameRing
from music_mood_ai.perception.face_model import FaceModel, download_weights
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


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

    weights = download_weights(Path(settings.paths.weights_cache).expanduser())
    model = FaceModel(weights)
    face_detector = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(settings.face.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.face.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.face.frame_height)
    if not cap.isOpened():
        logger.error("face_worker: camera not available")
        estimates_q.put(SHUTDOWN_SENTINEL)
        return

    ring = SharedFrameRing(
        name=frame_ring_name,
        height=settings.face.frame_height,
        width=settings.face.frame_width,
    )

    last_face_ts = monotonic_s()
    last_heartbeat = 0.0

    try:
        while not stop_flag.is_set():
            ok, bgr = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = monotonic_s()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ring.write(rgb, ts=now)

            results = face_detector.process(rgb)
            if results.detections:
                det = results.detections[0]
                box = det.location_data.relative_bounding_box
                h, w = rgb.shape[:2]
                x = max(0, int(box.xmin * w))
                y = max(0, int(box.ymin * h))
                ww = min(w - x, int(box.width * w))
                hh = min(h - y, int(box.height * h))
                if ww > 30 and hh > 30:
                    crop = rgb[y:y + hh, x:x + ww]
                    crop = cv2.resize(crop, (224, 224))
                    sm, valence, arousal = model.infer(crop)
                    label = max(sm, key=lambda k: sm[k])
                    conf = float(det.score[0]) * sm[label]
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
