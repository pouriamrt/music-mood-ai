from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

# Sentinel posted on every queue at shutdown.
SHUTDOWN_SENTINEL: Final[str] = "__SHUTDOWN__"

ModalitySource = Literal["face", "voice"]
DecisionReason = Literal[
    "cold_start", "sustained_shift", "track_finished",
    "user_skip", "user_lock_release",
]
ControlKind = Literal[
    "lock_toggle", "skip", "track_end", "pause_detection", "resume_detection",
]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class VAEstimate(_Frozen):
    source: ModalitySource
    valence: Annotated[float, Field(ge=-1.0, le=1.0)]
    arousal: Annotated[float, Field(ge=-1.0, le=1.0)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    ts_capture: float
    ts_emit: float
    raw_label: str | None
    raw_softmax: dict[str, float]


class FusedMood(_Frozen):
    valence: Annotated[float, Field(ge=-1.0, le=1.0)]
    arousal: Annotated[float, Field(ge=-1.0, le=1.0)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    contributors: dict[str, float]
    smoothed_window_s: float
    ts: float


class TrackDecision(_Frozen):
    reason: DecisionReason
    target_valence: Annotated[float, Field(ge=0.0, le=1.0)]
    target_energy: Annotated[float, Field(ge=0.0, le=1.0)]
    target_tempo: float | None
    seed_artists: list[str]
    seed_tracks: list[str]
    why: str


class TrackEvent(_Frozen):
    ts: float
    spotify_track_id: str
    decision: TrackDecision
    fused_mood_at_decision: FusedMood


class Heartbeat(_Frozen):
    pid: int
    name: str
    ts: float


class ControlEvent(_Frozen):
    kind: ControlKind
    ts: float


class NowPlaying(_Frozen):
    spotify_track_id: str
    track_name: str
    artists: list[str]
    album_name: str
    album_art_url: str | None
    duration_ms: int
    progress_ms: int
    is_playing: bool
    ts: float
    why: str | None = None    # most recent TrackDecision.why for this track


class MicLevelSample(_Frozen):
    rms: Annotated[float, Field(ge=0.0, le=1.0)]
    speaking: bool
    ts: float
