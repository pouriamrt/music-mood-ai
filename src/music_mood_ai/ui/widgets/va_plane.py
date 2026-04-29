from __future__ import annotations

from collections import deque

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.perception.russell_grid import nearest_label


class VAPlane(QWidget):
    def __init__(self, parent: QWidget | None = None, trail_len: int = 30) -> None:
        super().__init__(parent)
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setRange(xRange=(-1.05, 1.05), yRange=(-1.05, 1.05))
        self._plot_widget.setLabel("bottom", "valence")
        self._plot_widget.setLabel("left", "arousal")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_widget.addLine(x=0, pen=pg.mkPen(color=(120, 120, 120), width=1))
        self._plot_widget.addLine(y=0, pen=pg.mkPen(color=(120, 120, 120), width=1))
        self._trail = pg.ScatterPlotItem(
            size=6, pen=None, brush=pg.mkBrush(60, 130, 220, 80)
        )
        self._current = pg.ScatterPlotItem(
            size=18,
            pen=pg.mkPen("w", width=2),
            brush=pg.mkBrush(60, 220, 130, 200),
        )
        self._plot_widget.addItem(self._trail)
        self._plot_widget.addItem(self._current)

        self._label = QLabel("...")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self._label.setFont(f)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lay = QVBoxLayout(self)
        lay.addWidget(self._plot_widget, 1)
        lay.addWidget(self._label)
        self._buf: deque[tuple[float, float]] = deque(maxlen=trail_len)

    def update_mood(self, mood: FusedMood) -> None:
        self._buf.append((mood.valence, mood.arousal))
        xs = [p[0] for p in self._buf]
        ys = [p[1] for p in self._buf]
        self._trail.setData(x=xs, y=ys)
        self._current.setData(x=[mood.valence], y=[mood.arousal])
        label = nearest_label(mood.valence, mood.arousal)
        self._label.setText(
            f"Detected: {label.title()} · v={mood.valence:+.2f} a={mood.arousal:+.2f} "
            f"· conf={mood.confidence:.2f} (face {mood.contributors.get('face', 0):.2f} / "
            f"voice {mood.contributors.get('voice', 0):.2f})"
        )
