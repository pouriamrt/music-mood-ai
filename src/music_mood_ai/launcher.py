from __future__ import annotations

import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import Event
from multiprocessing.process import BaseProcess
from typing import Any

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import SHUTDOWN_SENTINEL, Heartbeat
from music_mood_ai.ipc.queues import IpcQueues
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s


@dataclass
class Child:
    name: str
    factory: Callable[[], BaseProcess]
    process: BaseProcess | None = None
    last_heartbeat: float = 0.0
    backoff_s: float = 1.0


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
        # Drain heartbeats
        while True:
            try:
                msg = self.queues.heartbeat.get_nowait()
            except Exception:
                break
            if msg == SHUTDOWN_SENTINEL:
                break
            if isinstance(msg, Heartbeat):
                for c in self._children:
                    if c.name == msg.name:
                        c.last_heartbeat = msg.ts
                        c.backoff_s = 1.0
        now = monotonic_s()
        for c in self._children:
            if c.process is None or not c.process.is_alive():
                logger.warning(f"launcher: {c.name} not alive — respawning")
                self._respawn(c)
                continue
            if c.last_heartbeat == 0:
                continue
            if now - c.last_heartbeat > self.settings.ipc.heartbeat_timeout_s:
                logger.warning(f"launcher: {c.name} silent — terminating")
                if c.process.is_alive():
                    c.process.terminate()
                    c.process.join(timeout=2.0)
                self._respawn(c)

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
        c.process = c.factory()
        c.process.start()
        c.last_heartbeat = 0.0
        logger.info(f"launcher: spawned {c.name} pid={c.process.pid}")

    def _respawn(self, c: Child) -> None:
        time.sleep(c.backoff_s)
        c.backoff_s = min(c.backoff_s * 2, self.settings.ipc.respawn_max_backoff_s)
        self._spawn(c)
