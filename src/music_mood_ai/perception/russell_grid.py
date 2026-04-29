from __future__ import annotations

import math
from typing import Final

# Russell-circumplex coordinates derived from common affective-norm tables
# (e.g., Posner, Russell & Peterson, 2005). Approximate but standard.
EMOTION_TO_VA: Final[dict[str, tuple[float, float]]] = {
    "happy":    ( 0.80,  0.55),
    "sad":      (-0.65, -0.40),
    "angry":    (-0.55,  0.70),
    "fear":     (-0.70,  0.65),
    "disgust":  (-0.60,  0.30),
    "surprise": ( 0.40,  0.80),
    "neutral":  ( 0.00,  0.00),
    "contempt": (-0.45,  0.20),
    "calm":     ( 0.30, -0.50),
    "excited":  ( 0.70,  0.75),
}


def project(softmax: dict[str, float]) -> tuple[float, float]:
    """Map a categorical distribution to (valence, arousal). Unknown labels ignored."""
    known = {k: v for k, v in softmax.items() if k in EMOTION_TO_VA}
    total = sum(known.values())
    if total <= 0.0:
        return (0.0, 0.0)
    v_sum = a_sum = 0.0
    for label, weight in known.items():
        ev, ea = EMOTION_TO_VA[label]
        v_sum += (weight / total) * ev
        a_sum += (weight / total) * ea
    return (v_sum, a_sum)


def nearest_label(valence: float, arousal: float) -> str:
    """Inverse of `project`: return the closest categorical label by Euclidean distance."""
    return min(
        EMOTION_TO_VA.items(),
        key=lambda kv: math.hypot(kv[1][0] - valence, kv[1][1] - arousal),
    )[0]
