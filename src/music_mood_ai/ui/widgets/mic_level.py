from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QWidget

from music_mood_ai.ipc.messages import MicLevelSample


class MicLevel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._label = QLabel("VAD: …")
        lay = QHBoxLayout(self)
        lay.addWidget(QLabel("🎤"))
        lay.addWidget(self._bar, 1)
        lay.addWidget(self._label)

    def update_sample(self, sample: MicLevelSample) -> None:
        self._bar.setValue(int(sample.rms * 100))
        self._label.setText("VAD: speaking" if sample.speaking else "VAD: silent")
