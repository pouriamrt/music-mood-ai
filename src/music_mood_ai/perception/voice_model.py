from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

HF_REPO: Final[str] = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


@dataclass(frozen=True)
class VoiceVA:
    valence: float   # internal scale [-1, +1]
    arousal: float
    dominance: float
    confidence: float


class VoiceModel:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        cache = str(cache_dir) if cache_dir is not None else None
        self._extractor = AutoFeatureExtractor.from_pretrained(  # type: ignore[no-untyped-call]
            HF_REPO, cache_dir=cache
        )
        self._model = AutoModelForAudioClassification.from_pretrained(
            HF_REPO, cache_dir=cache
        )
        self._model.eval()

    @torch.no_grad()
    def infer(self, audio_16k_mono: np.ndarray) -> VoiceVA:
        inputs = self._extractor(audio_16k_mono, sampling_rate=16_000, return_tensors="pt")
        outputs = self._model(**inputs)
        # The MSP-DIM model returns regression outputs in approximately [0, 1].
        # Layout (per the audeering paper / model card): [arousal, dominance, valence]
        raw = outputs.logits[0].cpu().numpy()
        arousal01, dominance01, valence01 = float(raw[0]), float(raw[1]), float(raw[2])
        valence = max(-1.0, min(1.0, 2.0 * valence01 - 1.0))
        arousal = max(-1.0, min(1.0, 2.0 * arousal01 - 1.0))
        dominance = max(-1.0, min(1.0, 2.0 * dominance01 - 1.0))
        # Confidence proxy: distance from neutral midpoint, clipped to [0, 1]
        conf = float(min(1.0, np.linalg.norm([valence, arousal]) / np.sqrt(2)))
        return VoiceVA(valence=valence, arousal=arousal, dominance=dominance, confidence=conf)
