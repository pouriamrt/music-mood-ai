import pytest

from music_mood_ai.decision.recommender import build_decision
from music_mood_ai.ipc.messages import FusedMood


def _mood(v: float, a: float) -> FusedMood:
    return FusedMood(
        valence=v, arousal=a, confidence=0.9,
        contributors={"face": 0.6, "voice": 0.4},
        smoothed_window_s=5.0, ts=100.0,
    )


def test_target_mapping_to_spotify_scale():
    d = build_decision(
        reason="cold_start",
        fused=_mood(v=1.0, a=-1.0),
        prior_fused=None,
        seed_artists=["a1", "a2"], seed_tracks=["t1"],
    )
    assert d.target_valence == 1.0
    assert d.target_energy == 0.0
    assert d.target_tempo == pytest.approx(70.0, abs=1.0)


def test_target_clamps_within_bounds():
    d = build_decision(
        reason="sustained_shift",
        fused=_mood(v=-1.0, a=1.0),
        prior_fused=_mood(v=0.0, a=0.0),
        seed_artists=["a"], seed_tracks=[],
    )
    assert 0.0 <= d.target_valence <= 1.0
    assert 0.0 <= d.target_energy <= 1.0


def test_why_string_for_cold_start_mentions_cold_start():
    d = build_decision(
        reason="cold_start",
        fused=_mood(v=0.4, a=0.2),
        prior_fused=None,
        seed_artists=["Tame Impala"], seed_tracks=[],
    )
    assert "cold start" in d.why.lower() or "starting" in d.why.lower()
    assert "Tame Impala" in d.why


def test_why_string_for_sustained_shift_mentions_delta():
    d = build_decision(
        reason="sustained_shift",
        fused=_mood(v=0.6, a=0.5),
        prior_fused=_mood(v=0.0, a=0.0),
        seed_artists=["FKJ"], seed_tracks=["track-id-x"],
    )
    assert "+0.6" in d.why or "0.60" in d.why
    assert "FKJ" in d.why


def test_seed_lists_preserved():
    d = build_decision(
        reason="user_skip",
        fused=_mood(0.0, 0.0),
        prior_fused=None,
        seed_artists=["a", "b", "c", "d"],
        seed_tracks=["t1", "t2"],
    )
    assert len(d.seed_artists) == 2
    assert len(d.seed_tracks) == 1
