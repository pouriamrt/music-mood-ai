from __future__ import annotations

import time
from collections import deque
from typing import TypeVar

T = TypeVar("T")


def monotonic_s() -> float:
    """Monotonic seconds since an unspecified epoch. Use for all timestamps."""
    return time.monotonic()


class RingBuffer[T]:
    """Time-windowed ring buffer. Keeps entries within `window_s` of the latest append."""

    __slots__ = ("_buf", "_window_s")

    def __init__(self, window_s: float) -> None:
        self._window_s = window_s
        self._buf: deque[tuple[float, T]] = deque()

    def append(self, ts: float, value: T) -> None:
        self._buf.append((ts, value))
        self._evict(ts)

    def values_within(self, now: float) -> list[T]:
        self._evict(now)
        return [v for _, v in self._buf]

    def items_within(self, now: float) -> list[tuple[float, T]]:
        self._evict(now)
        return list(self._buf)

    def _evict(self, now: float) -> None:
        cutoff = now - self._window_s
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

    def __len__(self) -> int:
        return len(self._buf)
