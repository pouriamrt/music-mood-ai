from hypothesis import given
from hypothesis import strategies as st

from music_mood_ai.decision.hysteresis import ShiftDetector
from music_mood_ai.ipc.messages import FusedMood


def _mood(v: float, a: float, ts: float) -> FusedMood:
    return FusedMood(
        valence=v, arousal=a, confidence=1.0,
        contributors={"face": 1.0, "voice": 0.0},
        smoothed_window_s=5.0, ts=ts,
    )


def test_no_shift_when_stable():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for t in range(60):
        sd.observe(_mood(0.5, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is False


def test_shift_when_mood_swings_high():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    # 60s of low valence
    for t in range(30):
        sd.observe(_mood(-0.6, 0.0, float(t)))
    # 30s of high valence
    for t in range(30, 60):
        sd.observe(_mood(0.6, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is True


def test_no_shift_when_oscillating_high_stddev():
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for t in range(60):
        sd.observe(_mood(0.5 if t % 2 == 0 else -0.5, 0.0, float(t)))
    assert sd.shift_detected(now=60.0) is False  # stddev too high


@given(st.lists(st.tuples(st.floats(-1, 1), st.floats(-1, 1)), min_size=10, max_size=200))
def test_shift_detector_does_not_crash_on_arbitrary_input(samples):
    sd = ShiftDetector(magnitude_threshold=0.3, stability_threshold=0.15,
                       short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0)
    for i, (v, a) in enumerate(samples):
        sd.observe(_mood(v, a, float(i)))
    _ = sd.shift_detected(now=float(len(samples)))
