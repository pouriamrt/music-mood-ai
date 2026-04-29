from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from music_mood_ai.ipc.messages import FusedMood, TrackDecision
from music_mood_ai.persistence.db import Database


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    return Database(path=tmp_path / "test.db")


def _mood(ts: float = 100.0) -> FusedMood:
    return FusedMood(valence=0.5, arousal=-0.2, confidence=0.9,
                     contributors={"face": 1.0, "voice": 0.0},
                     smoothed_window_s=5.0, ts=ts)


def _decision() -> TrackDecision:
    return TrackDecision(
        reason="cold_start", target_valence=0.7, target_energy=0.5, target_tempo=110.0,
        seed_artists=["a1"], seed_tracks=[], why="why",
    )


def test_session_lifecycle(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    assert sid > 0
    tmp_db.end_session(sid)
    sess = tmp_db.get_session(sid)
    assert sess.ended_at is not None


def test_record_mood_and_query(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(100.0))
    samples = tmp_db.list_mood_samples(session_id=sid)
    assert len(samples) == 1
    assert samples[0].valence == pytest.approx(0.5)


def test_record_track_event(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_track_event(
        session_id=sid, spotify_track_id="abc",
        decision=_decision(), fused_mood=_mood(),
    )
    events = tmp_db.list_track_events(session_id=sid)
    assert len(events) == 1
    assert events[0].spotify_track_id == "abc"
    assert events[0].why == "why"


def test_purge_old_mood_samples(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    old_ts = (datetime.now(UTC) - timedelta(days=40)).timestamp()
    fresh_ts = datetime.now(UTC).timestamp()
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(old_ts))
    tmp_db.record_mood_sample(session_id=sid, mood=_mood(fresh_ts))
    purged = tmp_db.purge_mood_samples_older_than_days(30)
    assert purged == 1
    remaining = tmp_db.list_mood_samples(session_id=sid)
    assert len(remaining) == 1


def test_clear_session(tmp_db: Database):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood())
    tmp_db.record_track_event(session_id=sid, spotify_track_id="x",
                              decision=_decision(), fused_mood=_mood())
    tmp_db.clear_session(sid)
    assert tmp_db.list_mood_samples(session_id=sid) == []
    assert tmp_db.list_track_events(session_id=sid) == []


def test_erase_all(tmp_db: Database, tmp_path: Path):
    sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    tmp_db.record_mood_sample(session_id=sid, mood=_mood())
    tmp_db.erase_all()
    new_sid = tmp_db.start_session(app_version="0.1.0", machine="dev")
    assert new_sid == 1  # tables recreated
