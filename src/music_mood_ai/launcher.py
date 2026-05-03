from __future__ import annotations

import queue
import signal
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import Event
from multiprocessing.process import BaseProcess
from typing import Any, Final

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import SHUTDOWN_SENTINEL, Heartbeat
from music_mood_ai.ipc.queues import IpcQueues
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s

# Per-worker cap to stop a respawn storm if a worker is permanently broken
# (e.g. webcam locked by another app, missing dep, model load failure).
MAX_RESPAWNS: Final[int] = 5

# Workers heartbeat on their first main-loop iteration, so a single beat
# isn't proof of health — a worker that crashes deterministically after
# init would otherwise have its respawn_count zeroed every cycle and
# boot-loop forever. Only consider the worker "stably healthy" after this
# many consecutive heartbeats (~5 s of real uptime at the 1 Hz cadence).
HEARTBEATS_FOR_HEALTHY: Final[int] = 5


@dataclass
class Child:
    name: str
    factory: Callable[[], BaseProcess]
    process: BaseProcess | None = None
    last_heartbeat: float = 0.0
    backoff_s: float = 1.0
    next_respawn_at: float | None = None  # monotonic ts; None = no respawn pending
    respawn_count: int = 0
    consecutive_heartbeats: int = 0  # reset on respawn, incremented per beat
    fatal: bool = False  # gave up after MAX_RESPAWNS


@dataclass
class Launcher:
    settings: Settings
    queues: IpcQueues = field(default_factory=IpcQueues.create)
    stop_flag: Any = field(default_factory=Event)
    db: Any = None  # set by __main__ (Database instance)
    session_id: int = 0  # set by __main__
    _children: list[Child] = field(default_factory=list)

    def register(self, name: str, factory: Callable[[], BaseProcess]) -> None:
        self._children.append(Child(name=name, factory=factory))

    def start(self) -> None:
        configure_logging(level=self.settings.log_level, log_dir=self.settings.paths.log_dir)
        for c in self._children:
            self._spawn(c)
        signal.signal(signal.SIGINT, lambda *_: self.shutdown())
        signal.signal(signal.SIGTERM, lambda *_: self.shutdown())

    def supervise_step(self) -> None:
        # Drain heartbeats — a healthy heartbeat resets backoff and respawn count
        # so a worker that was previously flaky can earn its way back to clean state.
        while True:
            try:
                msg = self.queues.heartbeat.get_nowait()
            except queue.Empty:
                break
            if msg == SHUTDOWN_SENTINEL:
                break
            if isinstance(msg, Heartbeat):
                for c in self._children:
                    if c.name == msg.name:
                        c.last_heartbeat = msg.ts
                        c.consecutive_heartbeats += 1
                        # Both backoff_s and respawn_count must share the
                        # same "stably healthy" gate. If we reset backoff_s
                        # on every beat, an exponential 1+2+4+8+16=31s
                        # ramp collapses to flat 1s for boot-looping
                        # workers that survive long enough to send one
                        # heartbeat per cycle — which was the entire
                        # failure mode HEARTBEATS_FOR_HEALTHY was added
                        # to defend against.
                        if c.consecutive_heartbeats >= HEARTBEATS_FOR_HEALTHY:
                            c.backoff_s = 1.0
                            c.respawn_count = 0

        now = monotonic_s()
        for c in self._children:
            if c.fatal:
                continue
            if c.process is None or not c.process.is_alive():
                # Two-phase non-blocking respawn: schedule on first detection,
                # actually spawn when the deadline elapses. Never block the caller
                # (Qt event loop) with time.sleep.
                if c.next_respawn_at is None:
                    if c.respawn_count >= MAX_RESPAWNS:
                        logger.error(
                            f"launcher: {c.name} died {c.respawn_count} times — "
                            f"marking fatal, supervisor will stop respawning it."
                        )
                        c.fatal = True
                        continue
                    c.next_respawn_at = now + c.backoff_s
                    logger.warning(
                        f"launcher: {c.name} not alive — respawn in "
                        f"{c.backoff_s:.1f}s (attempt {c.respawn_count + 1}/{MAX_RESPAWNS})"
                    )
                elif now >= c.next_respawn_at:
                    self._respawn(c)
                continue
            if c.last_heartbeat == 0:
                continue
            if now - c.last_heartbeat > self.settings.ipc.heartbeat_timeout_s:
                logger.warning(f"launcher: {c.name} silent — terminating")
                if c.process.is_alive():
                    c.process.terminate()
                    c.process.join(timeout=2.0)
                c.process = None  # next tick will schedule a respawn

    def shutdown(self) -> None:
        if self.stop_flag.is_set():
            return
        logger.info("launcher: shutdown initiated")
        self.stop_flag.set()
        try:
            self.queues.shutdown_all()
        except Exception as e:
            logger.warning(f"launcher: queue shutdown failed: {e}")
        for c in self._children:
            if c.process and c.process.is_alive():
                c.process.join(timeout=5.0)
                if c.process.is_alive():
                    c.process.terminate()
        # End the DB session if one was attached.
        if self.db is not None and self.session_id:
            try:
                self.db.end_session(self.session_id)
            except Exception as e:
                logger.warning(f"launcher: end_session failed: {e}")

    # internals
    def _spawn(self, c: Child) -> None:
        # ``Process.start()`` can raise PermissionError on Windows if the
        # parent's process token has been hardened mid-session (e.g. by Qt's
        # process mitigation policies after QApplication.exec() starts). We
        # MUST NOT let that propagate up through supervise_step into a Qt
        # slot — it crashes the parent. Treat it as "spawn failed, try again
        # later" instead.
        try:
            c.process = c.factory()
            c.process.start()
            c.last_heartbeat = 0.0
            logger.info(f"launcher: spawned {c.name} pid={c.process.pid}")
        except Exception as e:
            logger.error(f"launcher: spawn of {c.name} failed: {e!r}")
            c.process = None

    def _respawn(self, c: Child) -> None:
        c.respawn_count += 1
        c.backoff_s = min(c.backoff_s * 2, self.settings.ipc.respawn_max_backoff_s)
        c.next_respawn_at = None
        c.consecutive_heartbeats = 0  # new process must re-prove its health
        self._spawn(c)
