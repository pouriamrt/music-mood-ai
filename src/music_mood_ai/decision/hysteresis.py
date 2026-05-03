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
    _cache_now: float | None = field(init=False, default=None)
    _cache_result: dict[str, float] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._buf = RingBuffer(window_s=self.long_window_s)

    def observe(self, mood: FusedMood) -> None:
        self._buf.append(mood.ts, mood)
        # New observation invalidates any prior compute cache.
        self._cache_now = None

    def shift_detected(self, now: float) -> bool:
        return bool(self._compute(now)["fires"])

    def diagnostics(self, now: float) -> dict[str, float]:
        """Snapshot for live policy telemetry; all values are floats so they format uniformly."""
        return self._compute(now)

    def _compute(self, now: float) -> dict[str, float]:
        # decision_worker calls diagnostics(now) and shift_detected(now) on the
        # same tick; both go through here. The buffer doesn't change between
        # them, so a single-slot cache keyed on ``now`` halves the work.
        if self._cache_now == now:
            return self._cache_result

        items = self._buf.items_within(now)
        long_window = [m for ts, m in items if ts > now - self.long_window_s]
        mid_window = [m for ts, m in items if ts > now - self.mid_window_s]
        short_window = [m for ts, m in items if ts > now - self.short_window_s]

        n_long = len(long_window)
        n_mid = len(mid_window)
        n_short = len(short_window)

        enough_samples = n_long >= 5 and n_mid >= 5 and n_short >= 5
        magnitude = 0.0
        stddev = 0.0
        if enough_samples:
            baseline = _vec_mean(long_window)
            recent = _vec_mean(mid_window)
            magnitude = math.hypot(recent[0] - baseline[0], recent[1] - baseline[1])
            stddev = _vec_stddev(short_window)

        mag_pass = magnitude >= self.magnitude_threshold
        stab_pass = stddev < self.stability_threshold
        fires = enough_samples and mag_pass and stab_pass

        result = {
            "n_long": float(n_long),
            "n_mid": float(n_mid),
            "n_short": float(n_short),
            "magnitude": magnitude,
            "stddev": stddev,
            "magnitude_threshold": self.magnitude_threshold,
            "stability_threshold": self.stability_threshold,
            "enough_samples": float(enough_samples),
            "mag_pass": float(mag_pass),
            "stab_pass": float(stab_pass),
            "fires": float(fires),
        }
        self._cache_now = now
        self._cache_result = result
        return result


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
