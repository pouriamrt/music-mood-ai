

from music_mood_ai.utils.timing import RingBuffer, monotonic_s


def test_monotonic_s_returns_seconds_float():
    a = monotonic_s()
    b = monotonic_s()
    assert isinstance(a, float)
    assert b >= a


def test_ring_buffer_records_within_window():
    rb = RingBuffer(window_s=2.0)
    t0 = monotonic_s()
    rb.append(t0, 1.0)
    rb.append(t0 + 1.0, 2.0)
    rb.append(t0 + 1.5, 3.0)
    values = rb.values_within(t0 + 1.5)
    assert values == [1.0, 2.0, 3.0]


def test_ring_buffer_evicts_old_entries():
    rb = RingBuffer(window_s=2.0)
    t0 = 100.0
    rb.append(t0, 1.0)
    rb.append(t0 + 3.0, 2.0)
    values = rb.values_within(t0 + 3.0)
    assert values == [2.0]


def test_ring_buffer_empty_returns_empty():
    rb = RingBuffer(window_s=1.0)
    assert rb.values_within(monotonic_s()) == []
