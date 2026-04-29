from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from music_mood_ai.ipc.messages import ControlEvent
from music_mood_ai.utils.timing import monotonic_s


class Controls(QWidget):
    control_emitted = Signal(ControlEvent)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lock_btn = QPushButton("🔒 Lock")
        self._lock_btn.setCheckable(True)
        self._skip_btn = QPushButton("⏭ Skip")
        self._pause_btn = QPushButton("⏸ Pause detection")
        self._pause_btn.setCheckable(True)
        lay = QHBoxLayout(self)
        lay.addWidget(self._lock_btn)
        lay.addWidget(self._skip_btn)
        lay.addStretch()
        lay.addWidget(self._pause_btn)

        self._lock_btn.toggled.connect(self._on_lock_toggled)
        self._skip_btn.clicked.connect(self._on_skip)
        self._pause_btn.toggled.connect(self._on_pause_toggled)

    def _on_lock_toggled(self, _checked: bool) -> None:
        self.control_emitted.emit(ControlEvent(kind="lock_toggle", ts=monotonic_s()))

    def _on_skip(self) -> None:
        self.control_emitted.emit(ControlEvent(kind="skip", ts=monotonic_s()))

    def _on_pause_toggled(self, checked: bool) -> None:
        kind = "pause_detection" if checked else "resume_detection"
        self.control_emitted.emit(ControlEvent(kind=kind, ts=monotonic_s()))
