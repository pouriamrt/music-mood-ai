from __future__ import annotations

import contextlib
import queue
from multiprocessing import Queue
from typing import Any

from music_mood_ai.config import Settings
from music_mood_ai.decision.fusion import EmaSmoother, fuse
from music_mood_ai.decision.policy import Policy
from music_mood_ai.decision.recommender import build_decision
from music_mood_ai.ipc.messages import (
    SHUTDOWN_SENTINEL,
    ControlEvent,
    FusedMood,
    Heartbeat,
    VAEstimate,
)
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


def run_decision_worker(
    *,
    settings: Settings,
    emotion_estimates_q: Queue[Any],
    fused_mood_q: Queue[Any],
    decision_q: Queue[Any],
    control_q: Queue[Any],
    heartbeat_q: Queue[Any],
    seed_artists: list[str],
    seed_tracks: list[str],
    db_path: str,
    session_id: int,
    stop_flag: Any,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("decision_worker: starting")

    # Each process opens its own SQLite connection.
    from music_mood_ai.persistence.db import Database

    db = Database(path=db_path)

    last_face: VAEstimate | None = None
    last_voice: VAEstimate | None = None
    smoother_v = EmaSmoother(window_s=settings.fusion.ema_window_s)
    smoother_a = EmaSmoother(window_s=settings.fusion.ema_window_s)
    policy = Policy(
        cold_start_s=settings.policy.cold_start_s,
        magnitude_threshold=settings.policy.magnitude_threshold,
        stability_threshold=settings.policy.stability_threshold,
        min_inter_switch_s=settings.policy.min_inter_switch_s,
        short_window_s=15.0,
        mid_window_s=30.0,
        long_window_s=60.0,
        start_ts=monotonic_s(),
    )
    prior_fused: FusedMood | None = None
    last_heartbeat = 0.0
    last_mood_persist_ts = 0.0  # 1 Hz throttle for DB writes
    last_diag_ts = 0.0  # 5 s throttle for live policy diagnostics

    while not stop_flag.is_set():
        try:
            est = emotion_estimates_q.get(timeout=0.05)
        except queue.Empty:
            est = None
        if est == SHUTDOWN_SENTINEL:
            break
        if isinstance(est, VAEstimate):
            if est.source == "face":
                last_face = est
            else:
                last_voice = est

        # Drain control queue
        while True:
            try:
                ev = control_q.get_nowait()
            except queue.Empty:
                break
            if ev == SHUTDOWN_SENTINEL:
                stop_flag.set()
                break
            if isinstance(ev, ControlEvent):
                policy.handle_control(ev)

        now = monotonic_s()
        fused_raw = fuse(
            last_face,
            last_voice,
            now=now,
            face_freshness_s=settings.fusion.face_freshness_s,
            tau_voice_s=settings.fusion.tau_voice_s,
        )
        smoothed: FusedMood | None = None
        if fused_raw is not None:
            sv = smoother_v.update(fused_raw.valence, ts=now)
            sa = smoother_a.update(fused_raw.arousal, ts=now)
            smoothed = FusedMood(
                valence=sv,
                arousal=sa,
                confidence=fused_raw.confidence,
                contributors=fused_raw.contributors,
                smoothed_window_s=settings.fusion.ema_window_s,
                ts=now,
            )
            with contextlib.suppress(queue.Full):
                fused_mood_q.put_nowait(smoothed)
            # Persist downsampled mood at 1 Hz (per spec §9.1)
            if now - last_mood_persist_ts >= 1.0:
                try:
                    db.record_mood_sample(session_id=session_id, mood=smoothed)
                    last_mood_persist_ts = now
                except Exception as e:
                    logger.warning(f"decision_worker: mood persist failed: {e}")
            policy.observe(smoothed)

        # Live policy telemetry — surfaces *why* a switch isn't firing
        # (insufficient samples, magnitude below threshold, mood too
        # volatile, or still in cooldown). Throttled to once per 5 s.
        # Lazy formatting so we skip the diagnostics() call entirely
        # when the log sink is filtering INFO out.
        if now - last_diag_ts >= 5.0:
            logger.opt(lazy=True).info(
                "decision_worker: {msg}",
                msg=lambda now=now: (
                    "state={state} samples={n_short:.0f}/{n_mid:.0f}/{n_long:.0f} "
                    "(short/mid/long) mag={magnitude:.3f}/{magnitude_threshold:.2f} "
                    "stddev={stddev:.3f}/{stability_threshold:.2f} "
                    "cooldown={cooldown_remaining_s:.0f}s "
                    "fires={fires:.0f}".format(**policy.diagnostics(now))
                ),
            )
            last_diag_ts = now

        # next_decision must run every tick, even when fusion has nothing
        # to emit (no face + no recent voice). Otherwise queued ControlEvents
        # (skip from track-end detection, lock-release, etc.) and the
        # purely time-based cold_start branch latch on the Policy object
        # and only fire when the user returns and re-triggers fusion.
        reason = policy.next_decision(now=now)
        if reason is not None:
            # Fall back to prior_fused or a neutral snapshot when we have no
            # current smoothed sample — happens when a control event fires
            # during AFK (no face, no recent voice).
            snapshot = smoothed or prior_fused or _neutral_fused(now, settings.fusion.ema_window_s)
            decision = build_decision(
                reason=reason,
                fused=snapshot,
                prior_fused=prior_fused,
                seed_artists=seed_artists,
                seed_tracks=seed_tracks,
            )
            decision_q.put(decision)
            prior_fused = snapshot

        if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
            heartbeat_q.put(Heartbeat(pid=0, name="decision_worker", ts=now))
            last_heartbeat = now

    logger.info("decision_worker: exiting")


def _neutral_fused(now: float, ema_window_s: float) -> FusedMood:
    """Zero-confidence neutral mood for control events that fire during AFK."""
    return FusedMood(
        valence=0.0,
        arousal=0.0,
        confidence=0.0,
        contributors={"face": 0.0, "voice": 0.0},
        smoothed_window_s=ema_window_s,
        ts=now,
    )
