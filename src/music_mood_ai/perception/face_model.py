from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

# HSEmotion-ONNX returns logits over 8 classes + 2 dimensional outputs (v, a)
# in its multitask variant. See https://github.com/HSE-asavchenko/face-emotion-recognition
HF_REPO: Final[str] = "HSEmotion/EmotiEffNet_face_emotion_8_VA_MTL"
HF_FILENAME: Final[str] = "enet_b0_8_va_mtl.onnx"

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
        logits = outputs[0][0]
        va = outputs[1][0] if len(outputs) > 1 else np.array([0.0, 0.0])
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
    """Download HSEmotion weights via huggingface_hub.snapshot_download."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME, cache_dir=str(cache_dir)))
