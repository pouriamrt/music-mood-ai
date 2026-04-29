import pytest

from music_mood_ai.perception.russell_grid import (
    EMOTION_TO_VA,
    nearest_label,
    project,
)


@pytest.mark.parametrize("label", list(EMOTION_TO_VA.keys()))
def test_known_labels_have_va(label: str) -> None:
    v, a = EMOTION_TO_VA[label]
    assert -1.0 <= v <= 1.0 and -1.0 <= a <= 1.0


def test_project_pure_label_returns_grid_position():
    v, a = project({"happy": 1.0})
    expected_v, expected_a = EMOTION_TO_VA["happy"]
    assert v == pytest.approx(expected_v)
    assert a == pytest.approx(expected_a)


def test_project_mixture_is_weighted_average():
    v, a = project({"happy": 0.5, "sad": 0.5})
    happy_v, happy_a = EMOTION_TO_VA["happy"]
    sad_v, sad_a = EMOTION_TO_VA["sad"]
    assert v == pytest.approx((happy_v + sad_v) / 2)
    assert a == pytest.approx((happy_a + sad_a) / 2)


def test_project_ignores_unknown_labels():
    v, a = project({"happy": 0.5, "alien": 0.5})
    assert (v, a) == EMOTION_TO_VA["happy"]


def test_project_empty_returns_origin():
    assert project({}) == (0.0, 0.0)


def test_nearest_label_round_trips():
    for label, (v, a) in EMOTION_TO_VA.items():
        assert nearest_label(v, a) == label
