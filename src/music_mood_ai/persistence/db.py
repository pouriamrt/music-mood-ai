from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import delete
from sqlmodel import Session as SqlSession
from sqlmodel import SQLModel, col, create_engine, select

from music_mood_ai.ipc.messages import FusedMood, TrackDecision
from music_mood_ai.persistence.models import (
    MoodSampleRow,
    Session,
    TrackEventRow,
)


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(f"sqlite:///{self.path}", echo=False)
        SQLModel.metadata.create_all(self._engine)

    # --- sessions ---
    def start_session(self, *, app_version: str, machine: str) -> int:
        with SqlSession(self._engine) as s:
            row = Session(app_version=app_version, machine=machine)
            s.add(row)
            s.commit()
            s.refresh(row)
            assert row.id is not None
            return row.id

    def end_session(self, session_id: int) -> None:
        with SqlSession(self._engine) as s:
            row = s.get(Session, session_id)
            if row is None:
                return
            row.ended_at = datetime.now(UTC)
            s.add(row)
            s.commit()

    def get_session(self, session_id: int) -> Session:
        with SqlSession(self._engine) as s:
            row = s.get(Session, session_id)
            assert row is not None
            return row

    # --- mood samples ---
    def record_mood_sample(self, *, session_id: int, mood: FusedMood) -> None:
        row = MoodSampleRow(
            session_id=session_id,
            ts=mood.ts,
            valence=mood.valence,
            arousal=mood.arousal,
            confidence=mood.confidence,
            face_weight=mood.contributors.get("face", 0.0),
            voice_weight=mood.contributors.get("voice", 0.0),
        )
        with SqlSession(self._engine) as s:
            s.add(row)
            s.commit()

    def list_mood_samples(self, *, session_id: int) -> list[MoodSampleRow]:
        with SqlSession(self._engine) as s:
            stmt = select(MoodSampleRow).where(col(MoodSampleRow.session_id) == session_id)
            return list(s.exec(stmt).all())

    def purge_mood_samples_older_than_days(self, days: int) -> int:
        cutoff_ts = (datetime.now(UTC) - timedelta(days=days)).timestamp()
        with SqlSession(self._engine) as s:
            stmt = delete(MoodSampleRow).where(col(MoodSampleRow.ts) < cutoff_ts)
            result = s.execute(stmt)
            s.commit()
            return int(getattr(result, "rowcount", 0) or 0)

    # --- track events ---
    def record_track_event(self, *, session_id: int, spotify_track_id: str,
                           decision: TrackDecision, fused_mood: FusedMood) -> None:
        row = TrackEventRow(
            session_id=session_id,
            ts=fused_mood.ts,
            spotify_track_id=spotify_track_id,
            reason=decision.reason,
            target_valence=decision.target_valence,
            target_energy=decision.target_energy,
            target_tempo=decision.target_tempo,
            seed_artists_csv=",".join(decision.seed_artists),
            seed_tracks_csv=",".join(decision.seed_tracks),
            why=decision.why,
            fused_valence=fused_mood.valence,
            fused_arousal=fused_mood.arousal,
            fused_confidence=fused_mood.confidence,
        )
        with SqlSession(self._engine) as s:
            s.add(row)
            s.commit()

    def list_track_events(self, *, session_id: int) -> list[TrackEventRow]:
        with SqlSession(self._engine) as s:
            stmt = select(TrackEventRow).where(col(TrackEventRow.session_id) == session_id)
            return list(s.exec(stmt).all())

    # --- privacy ---
    def clear_session(self, session_id: int) -> None:
        with SqlSession(self._engine) as s:
            s.execute(delete(MoodSampleRow).where(col(MoodSampleRow.session_id) == session_id))
            s.execute(delete(TrackEventRow).where(col(TrackEventRow.session_id) == session_id))
            s.commit()

    def erase_all(self) -> None:
        SQLModel.metadata.drop_all(self._engine)
        SQLModel.metadata.create_all(self._engine)
