from __future__ import annotations

import math
from dataclasses import dataclass

from music_mood_ai.ipc.messages import FusedMood, VAEstimate


def fuse(
    face_est: VAEstimate | None,
    voice_est: VAEstimate | None,
    *,
    now: float,
    face_freshness_s: float,
    tau_voice_s: float,
) -> FusedMood | None:
    """Confidence-weighted late fusion with recency decay for voice."""
    w_face = (
        face_est.confidence
        if face_est is not None and (now - face_est.ts_emit) < face_freshness_s
        else 0.0
    )
    w_voice = (
        voice_est.confidence * math.exp(-(now - voice_est.ts_emit) / tau_voice_s)
        if voice_est is not None
        else 0.0
    )
    if w_face + w_voice == 0.0:
        return None

    total = w_face + w_voice
    w_face_n, w_voice_n = w_face / total, w_voice / total

    v = a = 0.0
    if w_face_n > 0.0:
        assert face_est is not None
        v += w_face_n * face_est.valence
        a += w_face_n * face_est.arousal
    if w_voice_n > 0.0:
        assert voice_est is not None
        v += w_voice_n * voice_est.valence
        a += w_voice_n * voice_est.arousal

    return FusedMood(
        valence=max(-1.0, min(1.0, v)),
        arousal=max(-1.0, min(1.0, a)),
        confidence=max(w_face, w_voice),
        contributors={"face": w_face_n, "voice": w_voice_n},
        smoothed_window_s=0.0,
        ts=now,
    )


@dataclass
class EmaSmoother:
    """Time-aware EMA. window_s is the decay time constant."""
    window_s: float
    value: float = 0.0
    last_ts: float | None = None
    initialized: bool = False

    def update(self, value: float, ts: float) -> float:
        if not self.initialized:
            self.value = value
            self.last_ts = ts
            self.initialized = True
            return self.value
        assert self.last_ts is not None
        dt = max(0.0, ts - self.last_ts)
        if dt == 0.0:
            self.value = value  # no time advance — simply replace
        else:
            alpha = 1.0 - math.exp(-dt / self.window_s)
            self.value = (1.0 - alpha) * self.value + alpha * value
        self.last_ts = ts
        return self.value
