import numpy as np

from music_mood_ai.ipc.shared_frame import SharedFrameRing


def test_shared_frame_ring_roundtrip():
    ring = SharedFrameRing(name="test_frames_roundtrip", height=240, width=320, slots=4)
    try:
        frame = (np.random.rand(240, 320, 3) * 255).astype(np.uint8)
        seq = ring.write(frame, ts=42.0)
        out, ts, out_seq = ring.read_latest()
        assert out_seq == seq
        assert ts == 42.0
        assert np.array_equal(out, frame)
    finally:
        ring.close()
        ring.unlink()


def test_shared_frame_ring_returns_none_when_empty():
    ring = SharedFrameRing(name="test_empty_ring", height=240, width=320, slots=2)
    try:
        assert ring.read_latest() is None
    finally:
        ring.close()
        ring.unlink()


def test_shared_frame_ring_overwrites_when_full():
    ring = SharedFrameRing(name="test_overwrite_ring", height=10, width=10, slots=2)
    try:
        for i in range(5):
            f = np.full((10, 10, 3), fill_value=i, dtype=np.uint8)
            ring.write(f, ts=float(i))
        out, ts, _ = ring.read_latest()
        assert out[0, 0, 0] == 4
        assert ts == 4.0
    finally:
        ring.close()
        ring.unlink()
