"""YuNet-based face detector (OpenCV) — Mediapipe replacement.

Mediapipe was the original choice but its 0.10.35 wheel for Python 3.13
ships an incomplete API on Windows (no ``solutions`` namespace, partial
Tasks API), and no older Python-3.13 wheels exist on PyPI. YuNet is a
~227 KB ONNX face detector bundled into ``cv2`` since OpenCV 4.7+ via
``cv2.FaceDetectorYN`` — comparable accuracy on frontal faces, faster
on CPU, and removes a fragile dependency entirely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import cv2
import numpy as np

from music_mood_ai.utils.downloads import download_to_cache

YUNET_URL: Final[str] = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME: Final[str] = "face_detection_yunet_2023mar.onnx"
YUNET_SCORE_THRESHOLD: Final[float] = 0.6
YUNET_NMS_THRESHOLD: Final[float] = 0.3
YUNET_TOP_K: Final[int] = 50


def download_yunet_weights(cache_dir: str | Path) -> Path:
    """Download YuNet face-detector ONNX weights to ``cache_dir``."""
    return download_to_cache(YUNET_URL, cache_dir, "YuNet", YUNET_FILENAME)


class YuNetDetector:
    """Thin wrapper over ``cv2.FaceDetectorYN`` returning ``(x, y, w, h, score)``.

    YuNet expects BGR input at the configured ``frame_size``; if a frame of a
    different size arrives the input size is reset on the fly.
    """

    def __init__(self, weights_path: str | Path, frame_size: tuple[int, int]) -> None:
        self._det = cv2.FaceDetectorYN_create(
            str(weights_path),
            "",
            frame_size,
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_THRESHOLD,
            YUNET_TOP_K,
        )
        self._size = frame_size

    def detect(self, bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Returns a list of ``(x, y, w, h, score)`` for each detected face."""
        h, w = bgr.shape[:2]
        if (w, h) != self._size:
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, raw = self._det.detect(bgr)
        if raw is None:
            return []
        out: list[tuple[int, int, int, int, float]] = []
        for row in raw:
            x, y, ww, hh = (round(float(v)) for v in row[:4])
            score = float(row[14])
            out.append((x, y, ww, hh, score))
        return out
