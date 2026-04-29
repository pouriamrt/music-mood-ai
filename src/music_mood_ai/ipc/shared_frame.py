from __future__ import annotations

import contextlib
import struct
from multiprocessing import shared_memory
from typing import Final, cast

import numpy as np

# Layout per slot: [ts:f64 | seq:u64 | RGB image bytes (H*W*3)]
_HEADER_FMT: Final[str] = "=dQ"
_HEADER_SIZE: Final[int] = struct.calcsize(_HEADER_FMT)


class SharedFrameRing:
    """Simple ring buffer of RGB frames in shared memory.

    Single producer, single consumer. Producer always writes to next slot
    and increments a monotonic sequence counter. Consumer reads the slot
    with the highest seq.
    """

    def __init__(self, name: str, height: int, width: int, slots: int = 4) -> None:
        if slots < 2:
            raise ValueError("slots must be >= 2")
        self.name = name
        self.height = height
        self.width = width
        self.slots = slots
        self.frame_bytes = height * width * 3
        self.slot_bytes = _HEADER_SIZE + self.frame_bytes
        self.size = slots * self.slot_bytes + 8  # last 8 bytes = global next-write index
        try:
            self._shm = shared_memory.SharedMemory(name=name, create=True, size=self.size)
            self._owner = True
            buf = cast("memoryview", self._shm.buf)
            buf[-8:] = struct.pack("=Q", 0)  # init write index
        except FileExistsError:
            self._shm = shared_memory.SharedMemory(name=name)
            self._owner = False

    def _slot_offset(self, idx: int) -> int:
        return idx * self.slot_bytes

    def write(self, frame: np.ndarray, ts: float) -> int:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Frame shape mismatch: {frame.shape} {frame.dtype}")
        buf = cast("memoryview", self._shm.buf)
        next_idx: int = struct.unpack("=Q", bytes(buf[-8:]))[0]
        slot = next_idx % self.slots
        off = self._slot_offset(slot)
        seq = next_idx + 1
        struct.pack_into(_HEADER_FMT, buf, off, ts, seq)
        buf[off + _HEADER_SIZE : off + _HEADER_SIZE + self.frame_bytes] = frame.tobytes()
        struct.pack_into("=Q", buf, self.size - 8, seq)
        return seq

    def read_latest(self) -> tuple[np.ndarray, float, int] | None:
        buf = cast("memoryview", self._shm.buf)
        next_idx: int = struct.unpack("=Q", bytes(buf[-8:]))[0]
        if next_idx == 0:
            return None
        slot = (next_idx - 1) % self.slots
        off = self._slot_offset(slot)
        ts, seq = struct.unpack_from(_HEADER_FMT, buf, off)
        raw = bytes(buf[off + _HEADER_SIZE : off + _HEADER_SIZE + self.frame_bytes])
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
        return frame, float(ts), int(seq)

    def close(self) -> None:
        self._shm.close()

    def unlink(self) -> None:
        if self._owner:
            with contextlib.suppress(FileNotFoundError):
                self._shm.unlink()
