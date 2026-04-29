"""Run face + voice workers for 20 s, print VAEstimates to stdout.

Manual smoke test for M2. Requires real webcam, mic, and downloaded model weights.
"""

from __future__ import annotations

import time
from multiprocessing import Event, Process, Queue
from typing import Any

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import SHUTDOWN_SENTINEL, VAEstimate
from music_mood_ai.perception.face_worker import run_face_worker
from music_mood_ai.perception.voice_worker import run_voice_worker


def main() -> None:
    settings = Settings.load()
    estimates_q: Queue[Any] = Queue()
    heartbeat_q: Queue[Any] = Queue()
    mic_meter_q: Queue[Any] = Queue()
    stop_flag = Event()

    p_face = Process(
        target=run_face_worker,
        kwargs={
            "settings": settings,
            "estimates_q": estimates_q,
            "heartbeat_q": heartbeat_q,
            "frame_ring_name": "smoke_frames",
            "stop_flag": stop_flag,
        },
    )
    p_voice = Process(
        target=run_voice_worker,
        kwargs={
            "settings": settings,
            "estimates_q": estimates_q,
            "mic_meter_q": mic_meter_q,
            "heartbeat_q": heartbeat_q,
            "stop_flag": stop_flag,
        },
    )
    p_face.start()
    p_voice.start()

    end = time.monotonic() + 20.0
    while time.monotonic() < end:
        try:
            est = estimates_q.get(timeout=0.5)
        except Exception:
            continue
        if est == SHUTDOWN_SENTINEL:
            break
        if isinstance(est, VAEstimate):
            print(
                f"[{est.source}] v={est.valence:+.2f} a={est.arousal:+.2f} "
                f"conf={est.confidence:.2f} label={est.raw_label}"
            )
    stop_flag.set()
    p_face.join(timeout=5)
    p_voice.join(timeout=5)
    if p_face.is_alive():
        p_face.terminate()
    if p_voice.is_alive():
        p_voice.terminate()


if __name__ == "__main__":
    main()
