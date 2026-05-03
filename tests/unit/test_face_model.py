from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from music_mood_ai.perception import face_model
from music_mood_ai.perception.face_model import (
    LABELS_8,
    MODEL_FILENAME,
    N_EMOTION_CLASSES,
    FaceModel,
    download_weights,
    softmax,
)
from music_mood_ai.utils import downloads


def test_softmax_sums_to_one() -> None:
    s = softmax(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
    assert s.sum() == pytest.approx(1.0)


def test_label_count() -> None:
    assert len(LABELS_8) == N_EMOTION_CLASSES


class _FakeSession:
    """Minimal stand-in for ``onnxruntime.InferenceSession``."""

    def __init__(self, fake_output: np.ndarray) -> None:
        self._fake_output = fake_output

    def get_inputs(self) -> list[Any]:
        class _Spec:
            name = "input"

        return [_Spec()]

    def run(self, _: Any, __: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [self._fake_output]


def _patch_session(monkeypatch: pytest.MonkeyPatch, output: np.ndarray) -> None:
    def factory(*_a: Any, **_k: Any) -> _FakeSession:
        return _FakeSession(output)

    monkeypatch.setattr(face_model.ort, "InferenceSession", factory)


def test_infer_unpacks_mtl_tensor_into_logits_and_va(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MTL model emits (1, 10): first 8 are emotion logits, last 2 are (v, a).

    Regression guard: an earlier version read ``outputs[0]`` for logits and
    ``outputs[1]`` for valence/arousal, which silently produced v=a=0.0 because
    the model only has one output tensor.
    """
    fake = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.42, -0.31]], dtype=np.float32)
    _patch_session(monkeypatch, fake)
    model = FaceModel("dummy.onnx")

    sm, v, a = model.infer(np.full((224, 224, 3), 128, dtype=np.uint8))

    assert v == pytest.approx(0.42, abs=1e-5)
    assert a == pytest.approx(-0.31, abs=1e-5)
    assert max(sm.items(), key=lambda kv: kv[1])[0] == "surprise"
    assert sum(sm.values()) == pytest.approx(1.0, abs=1e-5)


def test_infer_clips_va_into_unit_range(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = np.array([[0.0] * N_EMOTION_CLASSES + [5.0, -5.0]], dtype=np.float32)
    _patch_session(monkeypatch, fake)
    model = FaceModel("dummy.onnx")

    _, v, a = model.infer(np.full((224, 224, 3), 0, dtype=np.uint8))
    assert v == 1.0
    assert a == -1.0


def test_download_weights_is_idempotent_when_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the cached file already exists, no HTTP call is made."""
    target = tmp_path / "HSEmotion" / MODEL_FILENAME
    target.parent.mkdir(parents=True)
    target.write_bytes(b"fake-onnx-bytes")

    def explode(*_a: Any, **_k: Any) -> None:
        raise AssertionError("download_weights should not hit the network when cached")

    monkeypatch.setattr(downloads.httpx, "stream", explode)

    result = download_weights(tmp_path)
    assert result == target
    assert result.read_bytes() == b"fake-onnx-bytes"


def test_download_weights_uses_canonical_github_url() -> None:
    """Catches accidental rollback to the dead HuggingFace URL."""
    assert face_model.MODEL_URL.startswith("https://github.com/sb-ai-lab/EmotiEffLib/")
    assert face_model.MODEL_URL.endswith(MODEL_FILENAME)
