from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from music_mood_ai.perception import face_detector
from music_mood_ai.perception.face_detector import (
    YUNET_FILENAME,
    YuNetDetector,
    download_yunet_weights,
)
from music_mood_ai.utils import downloads


def test_download_yunet_idempotent_when_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "YuNet" / YUNET_FILENAME
    target.parent.mkdir(parents=True)
    target.write_bytes(b"fake-yunet-bytes")

    def explode(*_a: Any, **_k: Any) -> None:
        raise AssertionError("download_yunet_weights must not hit the network when cached")

    monkeypatch.setattr(downloads.httpx, "stream", explode)

    result = download_yunet_weights(tmp_path)
    assert result == target
    assert result.read_bytes() == b"fake-yunet-bytes"


def test_yunet_url_anchored_at_opencv_zoo() -> None:
    """Catches accidental rollback to a stale model URL."""
    assert face_detector.YUNET_URL.startswith("https://github.com/opencv/opencv_zoo/")
    assert face_detector.YUNET_URL.endswith(YUNET_FILENAME)


class _FakeCv2Detector:
    """Stand-in for the object returned by ``cv2.FaceDetectorYN_create``."""

    def __init__(self, fake_rows: np.ndarray | None) -> None:
        self._rows = fake_rows
        self.input_size: tuple[int, int] | None = None

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 — cv2 API name
        self.input_size = size

    def detect(self, _bgr: np.ndarray) -> tuple[Any, np.ndarray | None]:
        return None, self._rows


def _patch_create(
    monkeypatch: pytest.MonkeyPatch, fake_rows: np.ndarray | None
) -> _FakeCv2Detector:
    fake = _FakeCv2Detector(fake_rows)

    def factory(*_a: Any, **_k: Any) -> _FakeCv2Detector:
        return fake

    monkeypatch.setattr(face_detector.cv2, "FaceDetectorYN_create", factory)
    return fake


def test_detect_parses_yunet_rows_into_xywh_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YuNet rows are 15 floats: [x, y, w, h, 5x(lx,ly), score]."""
    rows = np.array(
        [
            [10.4, 20.6, 80.0, 90.0,
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
             0.87],
        ],
        dtype=np.float32,
    )
    _patch_create(monkeypatch, rows)
    det = YuNetDetector("dummy.onnx", (640, 480))

    detections = det.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    assert len(detections) == 1
    x, y, w, h, score = detections[0]
    assert (x, y, w, h) == (10, 21, 80, 90)
    assert score == pytest.approx(0.87, abs=1e-5)


def test_detect_returns_empty_when_no_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_create(monkeypatch, None)
    det = YuNetDetector("dummy.onnx", (640, 480))
    assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []


def test_detect_resets_input_size_on_resolution_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _patch_create(monkeypatch, None)
    det = YuNetDetector("dummy.onnx", (640, 480))

    det.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert fake.input_size is None  # no reset needed

    det.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert fake.input_size == (1280, 720)
