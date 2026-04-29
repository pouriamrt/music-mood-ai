from __future__ import annotations

from datetime import UTC, datetime

from sqlmodel import Field, SQLModel


class Session(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    app_version: str
    machine: str


class MoodSampleRow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="session.id", index=True)
    ts: float = Field(index=True)
    valence: float
    arousal: float
    confidence: float
    face_weight: float
    voice_weight: float


class TrackEventRow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="session.id", index=True)
    ts: float = Field(index=True)
    spotify_track_id: str
    reason: str
    target_valence: float
    target_energy: float
    target_tempo: float | None
    seed_artists_csv: str
    seed_tracks_csv: str
    why: str
    fused_valence: float
    fused_arousal: float
    fused_confidence: float
