from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.utils.timing import RingBuffer


@dataclass
class ShiftDetector:
    """Detects sustained mood shifts using rolling means + stability filter."""
    magnitude_threshold: float
    stability_threshold: float
    short_window_s: float
    mid_window_s: float
    long_window_s: float

    _buf: RingBuffer[FusedMood] = field(init=False)

    def __post_init__(self) -> None:
        self._buf = RingBuffer(window_s=self.long_window_s)

    def observe(self, mood: FusedMood) -> None:
        self._buf.append(mood.ts, mood)

    def shift_detected(self, now: float) -> bool:
        items = self._buf.items_within(now)
        if not items:
            return False
        long_window = [m for ts, m in items if ts > now - self.long_window_s]
        mid_window = [m for ts, m in items if ts > now - self.mid_window_s]
        short_window = [m for ts, m in items if ts > now - self.short_window_s]
        if len(long_window) < 5 or len(mid_window) < 5 or len(short_window) < 5:
            return False

        baseline = _vec_mean(long_window)
        recent = _vec_mean(mid_window)
        magnitude = math.hypot(recent[0] - baseline[0], recent[1] - baseline[1])
        if magnitude < self.magnitude_threshold:
            return False

        stddev = _vec_stddev(short_window)
        return stddev < self.stability_threshold


def _vec_mean(items: list[FusedMood]) -> tuple[float, float]:
    v = sum(m.valence for m in items) / len(items)
    a = sum(m.arousal for m in items) / len(items)
    return (v, a)


def _vec_stddev(items: list[FusedMood]) -> float:
    if len(items) < 2:
        return 0.0
    sv = statistics.pstdev(m.valence for m in items)
    sa = statistics.pstdev(m.arousal for m in items)
    return math.hypot(sv, sa)
