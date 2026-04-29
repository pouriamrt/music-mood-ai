import pytest
from pydantic import ValidationError

from music_mood_ai.ipc.messages import (
    SHUTDOWN_SENTINEL,
    ControlEvent,
    FusedMood,
    TrackDecision,
    VAEstimate,
)


def test_vaestimate_valid():
    e = VAEstimate(
        source="face", valence=0.5, arousal=-0.2, confidence=0.9,
        ts_capture=100.0, ts_emit=100.01, raw_label="happy",
        raw_softmax={"happy": 0.9, "neutral": 0.1},
    )
    assert e.source == "face"
    assert e.valence == 0.5


def test_vaestimate_rejects_out_of_range_valence():
    with pytest.raises(ValidationError):
        VAEstimate(
            source="voice", valence=1.5, arousal=0.0, confidence=0.5,
            ts_capture=0.0, ts_emit=0.0, raw_label=None, raw_softmax={},
        )


def test_vaestimate_is_immutable():
    e = VAEstimate(
        source="face", valence=0.0, arousal=0.0, confidence=1.0,
        ts_capture=0.0, ts_emit=0.0, raw_label=None, raw_softmax={},
    )
    with pytest.raises(ValidationError):
        e.valence = 0.5  # type: ignore[misc]


def test_track_decision_reason_is_constrained():
    with pytest.raises(ValidationError):
        TrackDecision(
            reason="bogus",  # type: ignore[arg-type]
            target_valence=0.5, target_energy=0.5, target_tempo=None,
            seed_artists=[], seed_tracks=[], why="x",
        )


def test_fused_mood_contributors_must_sum_close_to_one_when_signal_present():
    fm = FusedMood(
        valence=0.0, arousal=0.0, confidence=0.5,
        contributors={"face": 0.6, "voice": 0.4},
        smoothed_window_s=5.0, ts=0.0,
    )
    assert abs(sum(fm.contributors.values()) - 1.0) < 1e-6


def test_shutdown_sentinel_is_string():
    assert SHUTDOWN_SENTINEL == "__SHUTDOWN__"


def test_control_event_kinds():
    assert ControlEvent(kind="lock_toggle", ts=0.0).kind == "lock_toggle"
    assert ControlEvent(kind="skip", ts=0.0).kind == "skip"
    assert ControlEvent(kind="pause_detection", ts=0.0).kind == "pause_detection"
    with pytest.raises(ValidationError):
        ControlEvent(kind="bogus", ts=0.0)  # type: ignore[arg-type]
