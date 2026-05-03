from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

from music_mood_ai.utils.downloads import download_to_cache

# HSEmotion's `enet_b0_8_va_mtl` weights are distributed via the author's
# research repo, not HuggingFace. The canonical home is ``sb-ai-lab/EmotiEffLib``;
# the older ``HSE-asavchenko/face-emotion-recognition`` URL redirects there.
# The MTL ("multi-task learning") variant emits a single output tensor of
# shape ``(batch, 10)``: the first 8 entries are emotion logits, the last 2
# are ``(valence, arousal)``.
# Source: https://github.com/sb-ai-lab/EmotiEffLib
MODEL_URL: Final[str] = (
    "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/"
    "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
)
MODEL_FILENAME: Final[str] = "enet_b0_8_va_mtl.onnx"
N_EMOTION_CLASSES: Final[int] = 8

LABELS_8: Final[tuple[str, ...]] = (
    "anger", "contempt", "disgust", "fear",
    "happy", "neutral", "sad", "surprise",
)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    out: np.ndarray = e / e.sum()
    return out


class FaceModel:
    def __init__(self, weights_path: str | Path) -> None:
        self._sess = ort.InferenceSession(str(weights_path), providers=_providers())
        self._input_name = self._sess.get_inputs()[0].name

    def infer(self, rgb_224: np.ndarray) -> tuple[dict[str, float], float, float]:
        """Returns (softmax_dict, valence, arousal). Valence/arousal in [-1, +1]."""
        x = rgb_224.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = x.transpose(2, 0, 1)[None, :, :, :].astype(np.float32)
        outputs = self._sess.run(None, {self._input_name: x})
        scores = outputs[0][0]
        logits = scores[:N_EMOTION_CLASSES]
        va = scores[N_EMOTION_CLASSES : N_EMOTION_CLASSES + 2]
        sm = softmax(logits)
        sm_dict = {label: float(sm[i]) for i, label in enumerate(LABELS_8)}
        valence = float(np.clip(va[0], -1.0, 1.0))
        arousal = float(np.clip(va[1], -1.0, 1.0))
        return sm_dict, valence, arousal


def _providers() -> list[str]:
    avail = ort.get_available_providers()
    preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in avail] or ["CPUExecutionProvider"]


def download_weights(cache_dir: str | Path) -> Path:
    """Download HSEmotion `enet_b0_8_va_mtl` ONNX weights to ``cache_dir``."""
    return download_to_cache(MODEL_URL, cache_dir, "HSEmotion", MODEL_FILENAME)
