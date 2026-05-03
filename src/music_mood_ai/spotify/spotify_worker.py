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
    ControlEvent,
    FusedMood,
    Heartbeat,
    TrackDecision,
)
from music_mood_ai.spotify.auth import SpotifyCredentials, build_auth_manager
from music_mood_ai.spotify.controller import NoActiveDeviceError, SpotifyController
from music_mood_ai.spotify.library import LibraryPool, fetch_library_pool
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_spotify_worker(
    *,
    settings: Settings,
    decision_q: Queue[Any],
    now_playing_q: Queue[Any],
    heartbeat_q: Queue[Any],
    control_q: Queue[Any],
    music_active: Any,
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

    pool: LibraryPool
    try:
        pool = fetch_library_pool(sp)
        known = sum(1 for t in pool.tracks if t.is_mood_known)
        logger.info(
            f"spotify_worker: library pool built ({len(pool)} tracks, "
            f"{known} mood-known, {len(pool) - known} unknown)"
        )
        if known == 0 and len(pool) > 0:
            logger.warning(
                "spotify_worker: 0 tracks have a recognisable genre — "
                "ranking will fall back to the full pool and mood-matching "
                "will be effectively disabled. Add tags via genre_mood.GENRE_MOOD."
            )
    except Exception as e:
        logger.error(f"spotify_worker: library pool fetch failed: {e}")
        pool = LibraryPool()

    recent_played: deque[tuple[str, float]] = deque(maxlen=200)
    last_now_playing_poll = 0.0
    last_heartbeat = 0.0
    last_why: str | None = None  # piggybacks onto next NowPlaying for the WhyPanel
    # Track-end detection. ``last_play_command_at`` is the post-pick grace
    # window — for ~6 s after we issue play_uri, ignore now_playing changes
    # because Spotify takes a beat to reflect the new track in the API.
    # We then distinguish autoplay ("previous track was near its end") from
    # external manual user action ("user picked a different song mid-song
    # from their phone") via the previous track's progress vs duration.
    last_play_command_at = 0.0
    last_seen_track_id: str | None = None
    last_seen_progress_ms = 0
    last_seen_duration_ms = 0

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
                    pool=pool,
                    exclude_track_ids=excl,
                    candidates_n=settings.recommender.candidates_n,
                )
                ctrl.play_uri(rec.spotify_uri)
                recent_played.append((rec.spotify_track_id, monotonic_s()))
                last_play_command_at = monotonic_s()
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
                if np_state is None and music_active is not None:
                    # Nothing playing — voice_worker can stop gating.
                    music_active.value = False
                if np_state is not None:
                    if last_why is not None:
                        np_state = np_state.model_copy(update={"why": last_why})
                    with contextlib.suppress(queue.Full):
                        now_playing_q.put_nowait(np_state)
                    # Tell voice_worker whether speakers are currently
                    # carrying our playback so it can gate VAD emission.
                    if music_active is not None:
                        music_active.value = bool(np_state.is_playing)

                    # Track-end detection. Skip the whole block during the
                    # post-play grace window — Spotify's API takes ~1-2 s
                    # to reflect a new track, so a poll inside the window
                    # sees the *previous* track and would falsely fire on
                    # every iteration (= infinite skip loop).
                    in_grace = (now - last_play_command_at) < 6.0
                    if not in_grace and last_seen_track_id is not None:
                        track_changed = np_state.spotify_track_id != last_seen_track_id
                        # Distinguish autoplay/natural track-end from an
                        # external manual user action: autoplay only fires
                        # when the previous track was near its end, while a
                        # manual switch from the desktop/phone client
                        # typically happens mid-song. Without this gate we
                        # would override every external user action with a
                        # fresh mood pick — silently breaking Lock too,
                        # since skip_pending bypasses the LOCKED gate.
                        prev_near_end = (
                            last_seen_duration_ms > 0
                            and last_seen_progress_ms
                                >= last_seen_duration_ms - 3000
                        )
                        if track_changed and prev_near_end:
                            logger.info(
                                "spotify_worker: previous track ended naturally "
                                "— picking next"
                            )
                            with contextlib.suppress(queue.Full):
                                control_q.put_nowait(
                                    ControlEvent(kind="track_end", ts=now)
                                )
                            # Update state immediately so we don't re-fire
                            # on the next poll while waiting for our pick.
                            last_play_command_at = now
                    last_seen_track_id = np_state.spotify_track_id
                    last_seen_progress_ms = np_state.progress_ms
                    last_seen_duration_ms = np_state.duration_ms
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
