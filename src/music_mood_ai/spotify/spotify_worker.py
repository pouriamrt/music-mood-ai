from __future__ import annotations

import contextlib
import queue
from collections import deque
from multiprocessing import Queue
from typing import Any

from spotipy import Spotify

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    SHUTDOWN_SENTINEL,
    FusedMood,
    Heartbeat,
    TrackDecision,
)
from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager
from music_mood_ai.spotify.controller import NoActiveDeviceError, SpotifyController
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_spotify_worker(
    *,
    settings: Settings,
    decision_q: Queue[Any],
    now_playing_q: Queue[Any],
    heartbeat_q: Queue[Any],
    db_path: str,
    session_id: int,
    stop_flag: Any,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("spotify_worker: starting")

    from music_mood_ai.persistence.db import Database

    db = Database(path=db_path)

    creds = SpotifyCredentials(
        client_id=settings.spotify_client_id,
        client_secret=settings.spotify_client_secret,
        redirect_uri=settings.spotify_redirect_uri,
    )
    auth = build_auth_manager(creds)
    sp = Spotify(auth_manager=auth)
    ctrl = SpotifyController(sp, top_pick_n=settings.recommender.top_pick_n)

    recent_played: deque[tuple[str, float]] = deque(maxlen=200)
    last_now_playing_poll = 0.0
    last_heartbeat = 0.0
    last_why: str | None = None  # piggybacks onto next NowPlaying for the WhyPanel

    while not stop_flag.is_set():
        try:
            decision = decision_q.get(timeout=0.1)
        except queue.Empty:
            decision = None
        if decision == SHUTDOWN_SENTINEL:
            break
        if isinstance(decision, TrackDecision):
            try:
                excl = _exclude_set(recent_played, age_h=settings.recommender.exclude_recent_h)
                rec = ctrl.pick_track(
                    decision,
                    exclude_track_ids=excl,
                    candidates_n=settings.recommender.candidates_n,
                )
                ctrl.play_uri(rec.spotify_uri)
                recent_played.append((rec.spotify_track_id, monotonic_s()))
                fused_proxy = _decision_to_fused(decision)
                try:
                    db.record_track_event(
                        session_id=session_id,
                        spotify_track_id=rec.spotify_track_id,
                        decision=decision,
                        fused_mood=fused_proxy,
                    )
                except Exception as e:
                    logger.warning(f"spotify_worker: track event persist failed: {e}")
                last_why = decision.why
                logger.info(f"spotify_worker: now playing {rec.name}")
            except (NoActiveDeviceError, LookupError) as e:
                logger.warning(f"spotify_worker: skipping decision: {e}")

        # Poll now_playing every second
        now = monotonic_s()
        if now - last_now_playing_poll > 1.0:
            try:
                np_state = ctrl.now_playing()
                if np_state is not None:
                    if last_why is not None:
                        np_state = np_state.model_copy(update={"why": last_why})
                    with contextlib.suppress(queue.Full):
                        now_playing_q.put_nowait(np_state)
            except Exception as e:
                logger.warning(f"spotify_worker: now_playing failed: {e}")
            last_now_playing_poll = now

        if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
            heartbeat_q.put(Heartbeat(pid=0, name="spotify_worker", ts=now))
            last_heartbeat = now

    logger.info("spotify_worker: exiting")


def _exclude_set(played: deque[tuple[str, float]], age_h: float) -> set[str]:
    cutoff = monotonic_s() - age_h * 3600.0
    return {tid for tid, ts in played if ts > cutoff}


def _decision_to_fused(decision: TrackDecision) -> FusedMood:
    """Reconstruct an approximate FusedMood from a TrackDecision's target features.

    Used only for DB persistence so we have *some* mood snapshot at decision time.
    """
    return FusedMood(
        valence=2.0 * decision.target_valence - 1.0,
        arousal=2.0 * decision.target_energy - 1.0,
        confidence=1.0,
        contributors={"face": 0.0, "voice": 0.0},
        smoothed_window_s=0.0,
        ts=monotonic_s(),
    )
