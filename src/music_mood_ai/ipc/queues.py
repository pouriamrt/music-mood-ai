from __future__ import annotations

from ctypes import c_bool
from dataclasses import dataclass
from multiprocessing import Queue, Value
from typing import Any, Final

from .messages import SHUTDOWN_SENTINEL  # re-export

QUEUE_NAMES: Final[tuple[str, ...]] = (
    "emotion_estimates_q",
    "fused_mood_q",
    "decision_q",
    "now_playing_q",
    "control_q",
    "heartbeat_q",
    "mic_meter_q",
)


@dataclass
class IpcQueues:
    emotion_estimates: Queue[Any]
    fused_mood: Queue[Any]
    decision: Queue[Any]
    now_playing: Queue[Any]
    control: Queue[Any]
    heartbeat: Queue[Any]
    mic_meter: Queue[Any]
    # Shared boolean: True iff spotify_worker has us actively playing music
    # through the speakers. voice_worker reads this to gate VAD emission so
    # our own playback doesn't bleed into mood detection. Atomic read/write
    # via .value; no lock needed for a single bool. Type-checked as Any
    # because multiprocessing.sharedctypes.Synchronized has no clean public
    # type alias.
    music_active: Any = None

    @classmethod
    def create(cls, maxsize: int = 256) -> IpcQueues:
        return cls(
            emotion_estimates=Queue(maxsize=maxsize),
            fused_mood=Queue(maxsize=maxsize),
            decision=Queue(maxsize=maxsize),
            now_playing=Queue(maxsize=maxsize),
            control=Queue(maxsize=maxsize),
            heartbeat=Queue(maxsize=maxsize),
            mic_meter=Queue(maxsize=maxsize),
            music_active=Value(c_bool, False),
        )

    def shutdown_all(self) -> None:
        for q in (self.emotion_estimates, self.fused_mood, self.decision,
                  self.now_playing, self.control, self.heartbeat, self.mic_meter):
            q.put(SHUTDOWN_SENTINEL)


__all__ = ["QUEUE_NAMES", "SHUTDOWN_SENTINEL", "IpcQueues"]
