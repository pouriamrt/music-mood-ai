from __future__ import annotations

import queue
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    SHUTDOWN_SENTINEL,
    ControlEvent,
    FusedMood,
    MicLevelSample,
    NowPlaying,
)
from music_mood_ai.launcher import Launcher
from music_mood_ai.ui.widgets.controls import Controls
from music_mood_ai.ui.widgets.mic_level import MicLevel
from music_mood_ai.ui.widgets.now_playing import NowPlayingWidget
from music_mood_ai.ui.widgets.va_plane import VAPlane
from music_mood_ai.ui.widgets.webcam_view import WebcamView
from music_mood_ai.ui.widgets.why_panel import WhyPanel
from music_mood_ai.utils.logging import logger

if TYPE_CHECKING:
    from music_mood_ai.persistence.db import Database


class MainWindow(QMainWindow):
    def __init__(
        self,
        launcher: Launcher,
        settings: Settings,
        frame_ring_name: str = "music_mood_ai_frames",
    ) -> None:
        super().__init__()
        self.setWindowTitle("Music-Mood-AI")
        self.resize(1280, 760)
        self._launcher = launcher
        self._settings = settings
        self._last_decision_why: str = ""
        self._db: Database | None = None
        self._sid: int = 0

        self.webcam = WebcamView(
            ring_name=frame_ring_name,
            height=settings.face.frame_height,
            width=settings.face.frame_width,
        )
        self.mic = MicLevel()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(self.webcam, 1)
        ll.addWidget(self.mic)

        self.va = VAPlane()

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(left)
        top.addWidget(self.va)
        top.setSizes([520, 760])

        self.now = NowPlayingWidget()
        self.why = WhyPanel()
        self.controls = Controls()
        self.controls.control_emitted.connect(self._on_control)

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        row1 = QHBoxLayout()
        row1.addWidget(self.now, 1)
        row1.addWidget(self.why, 1)
        bl.addLayout(row1)
        bl.addWidget(self.controls)
        bottom.setMaximumHeight(220)

        central = QWidget()
        cl = QVBoxLayout(central)
        cl.addWidget(top, 1)
        cl.addWidget(bottom)
        self.setCentralWidget(central)

        # Settings → Privacy menu (privacy dialog wired in Task 22)
        menu = self.menuBar().addMenu("Settings")
        self._privacy_action = QAction("Privacy...", self)
        self._privacy_action.triggered.connect(self._open_privacy)
        menu.addAction(self._privacy_action)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)

    def attach_db(self, db: Database, session_id: int) -> None:
        self._db = db
        self._sid = session_id

    def _tick(self) -> None:
        # Each step is wrapped because an unhandled exception in a Qt slot
        # can corrupt the event loop on some platforms — a single bad frame
        # or a transient queue/process error must never kill the UI.
        try:
            self.webcam.refresh()
        except Exception as e:
            logger.warning(f"main_window: webcam refresh failed: {e!r}")
        try:
            self._drain_queue(self._launcher.queues.fused_mood, self._on_fused)
            self._drain_queue(self._launcher.queues.now_playing, self._on_now_playing)
            self._drain_queue(self._launcher.queues.mic_meter, self._on_mic)
        except Exception as e:
            logger.warning(f"main_window: queue drain failed: {e!r}")
        try:
            self._launcher.supervise_step()
        except Exception as e:
            logger.error(f"main_window: supervise_step failed: {e!r}")

    def _drain_queue(self, q: Any, handler: Callable[[Any], None]) -> None:
        for _ in range(64):
            try:
                msg = q.get_nowait()
            except queue.Empty:
                return
            if msg == SHUTDOWN_SENTINEL:
                return
            handler(msg)

    def _on_fused(self, mood: FusedMood) -> None:
        self.va.update_mood(mood)

    def _on_now_playing(self, np_state: NowPlaying) -> None:
        self.now.update_now_playing(np_state)
        if np_state.why is not None and np_state.why != self._last_decision_why:
            self.why.set_why(np_state.why)
            self._last_decision_why = np_state.why

    def _on_mic(self, sample: MicLevelSample) -> None:
        self.mic.update_sample(sample)

    def _on_control(self, ev: ControlEvent) -> None:
        self._launcher.queues.control.put(ev)

    def _open_privacy(self) -> None:
        if self._db is None:
            return
        # Lazy import to keep this file independent of the privacy dialog at startup.
        from music_mood_ai.ui.privacy_dialog import PrivacyDialog

        PrivacyDialog(self._db, self._sid, self).exec()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.webcam.close_ring()
        self.now.shutdown()
        self._launcher.shutdown()
        super().closeEvent(event)
