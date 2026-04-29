import numpy as np
import pytest

from music_mood_ai.perception.face_model import LABELS_8, softmax


def test_softmax_sums_to_one():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    s = softmax(x)
    assert s.sum() == pytest.approx(1.0)


def test_label_count():
    assert len(LABELS_8) == 8


@pytest.mark.slow
@pytest.mark.needs_hw
def test_face_model_end_to_end_on_synthetic_face(tmp_path):
    """Smoke test: download weights, run on a uniform gray image. Requires network."""
    from music_mood_ai.perception.face_model import FaceModel, download_weights
    weights = download_weights(tmp_path)
    model = FaceModel(weights)
    img = np.full((224, 224, 3), 128, dtype=np.uint8)
    sm, v, a = model.infer(img)
    assert abs(sum(sm.values()) - 1.0) < 1e-4
    assert -1.0 <= v <= 1.0
    assert -1.0 <= a <= 1.0
