import pytest

from music_mood_ai.decision.fusion import EmaSmoother, fuse
from music_mood_ai.ipc.messages import VAEstimate


def _est(source: str, v: float, a: float, conf: float, ts: float) -> VAEstimate:
    return VAEstimate(
        source=source, valence=v, arousal=a, confidence=conf,
        ts_capture=ts, ts_emit=ts, raw_label=None, raw_softmax={},
    )


@pytest.mark.parametrize("name,face,voice,now,expected", [
    ("both_present_equal_weight",
        _est("face", 0.5, 0.0, 1.0, 100.0),
        _est("voice", -0.5, 0.0, 1.0, 100.0),
        100.0,
        (0.0, 0.0)),
    ("face_only",
        _est("face", 0.6, -0.4, 0.8, 100.0),
        None,
        100.0,
        (0.6, -0.4)),
    ("voice_only",
        None,
        _est("voice", -0.3, 0.7, 0.9, 100.0),
        100.0,
        (-0.3, 0.7)),
    ("both_none",
        None, None, 100.0, None),
    ("face_zero_confidence",
        _est("face", 0.5, 0.5, 0.0, 100.0),
        _est("voice", -0.5, -0.5, 0.5, 100.0),
        100.0,
        (-0.5, -0.5)),
    ("face_too_stale",
        _est("face", 1.0, 0.0, 1.0, 50.0),
        _est("voice", -1.0, 0.0, 0.5, 100.0),
        100.0,
        (-1.0, 0.0)),
])
def test_fuse_scenarios(name, face, voice, now, expected):
    fm = fuse(face, voice, now=now, face_freshness_s=1.0, tau_voice_s=4.0)
    if expected is None:
        assert fm is None
    else:
        assert fm is not None
        assert fm.valence == pytest.approx(expected[0], abs=1e-6)
        assert fm.arousal == pytest.approx(expected[1], abs=1e-6)


def test_fuse_voice_recency_decay():
    face = _est("face", 0.0, 0.0, 0.5, 100.0)
    voice = _est("voice", 1.0, 1.0, 1.0, 92.0)  # 8s old, tau=4 → exp(-2)
    fm = fuse(face, voice, now=100.0, face_freshness_s=1.0, tau_voice_s=4.0)
    assert fm is not None
    assert fm.contributors["face"] > fm.contributors["voice"]
    assert sum(fm.contributors.values()) == pytest.approx(1.0)


def test_fuse_contributors_normalized_when_one_zero():
    face = _est("face", 0.5, 0.5, 0.0, 100.0)
    voice = _est("voice", -0.5, -0.5, 1.0, 100.0)
    fm = fuse(face, voice, now=100.0, face_freshness_s=1.0, tau_voice_s=4.0)
    assert fm.contributors == {"face": 0.0, "voice": 1.0}


def test_ema_smoother_first_sample_passes_through():
    s = EmaSmoother(window_s=5.0)
    v = s.update(value=0.4, ts=0.0)
    assert v == pytest.approx(0.4)


def test_ema_smoother_converges():
    s = EmaSmoother(window_s=5.0)
    for i in range(200):
        s.update(value=1.0, ts=float(i) * 0.1)
    assert s.value == pytest.approx(1.0, abs=0.01)


def test_ema_smoother_no_op_on_no_time_advance():
    s = EmaSmoother(window_s=5.0)
    s.update(value=0.0, ts=0.0)
    s.update(value=1.0, ts=0.0)
    assert s.value == pytest.approx(1.0)
