from music_mood_ai.decision.policy import Policy, PolicyState
from music_mood_ai.ipc.messages import ControlEvent, FusedMood


def _mood(v: float = 0.0, ts: float = 0.0) -> FusedMood:
    return FusedMood(valence=v, arousal=0.0, confidence=1.0,
                     contributors={"face": 1.0, "voice": 0.0},
                     smoothed_window_s=5.0, ts=ts)


def _make_policy() -> Policy:
    return Policy(
        cold_start_s=15.0, magnitude_threshold=0.3, stability_threshold=0.15,
        min_inter_switch_s=60.0, short_window_s=15.0, mid_window_s=30.0, long_window_s=60.0,
        start_ts=0.0,
    )


def test_starts_in_cold_start():
    p = _make_policy()
    assert p.state is PolicyState.COLD_START


def test_cold_start_does_not_emit_before_window():
    p = _make_policy()
    p.observe(_mood(0.0, ts=5.0))
    assert p.next_decision(now=5.0) is None


def test_cold_start_emits_after_window_and_transitions():
    p = _make_policy()
    p.observe(_mood(0.5, ts=15.0))
    d = p.next_decision(now=15.0)
    assert d is not None and d == "cold_start"
    assert p.state is PolicyState.STABLE


def test_lock_blocks_auto_switch():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)  # cold_start
    p.handle_control(ControlEvent(kind="lock_toggle", ts=20.0))
    assert p.state is PolicyState.LOCKED


def test_skip_emits_user_skip():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)
    p.handle_control(ControlEvent(kind="skip", ts=30.0))
    d = p.next_decision(now=30.0)
    assert d == "user_skip"


def test_track_finished_releases_lock():
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)
    p.handle_control(ControlEvent(kind="lock_toggle", ts=20.0))
    p.notify_track_finished(now=200.0)
    assert p.state is PolicyState.STABLE


def test_min_inter_switch_cooldown():
    """Cooldown blocks switches inside the window, then a true mood shift fires.

    Setup: cold_start at t=15. Then observe a mood that creates a measurable
    shift between the long-window mean and the mid-window mean by t=80.
    Specifically: low valence in t=20-49 (covered by long but not mid),
    high valence in t=50-79 (covered by both). long_mean=0.0, mid_mean=+0.5,
    magnitude=0.5 > threshold 0.3.
    """
    p = _make_policy()
    p.observe(_mood(0.0, ts=15.0))
    p.next_decision(now=15.0)  # cold_start at t=15

    # Low valence for the long-window-only region.
    for t in range(20, 50):
        p.observe(_mood(-0.5, ts=float(t)))
    # High valence for the mid-window region (also still inside long).
    for t in range(50, 80):
        p.observe(_mood(0.5, ts=float(t)))

    # Within cooldown — should return None even though a shift would otherwise fire.
    d = p.next_decision(now=50.0)
    assert d is None

    # Past cooldown (now-last_switch_ts = 65 > 60), shift fires.
    d2 = p.next_decision(now=80.0)
    assert d2 == "sustained_shift"
