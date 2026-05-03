"""Russell circumplex (valence/arousal) visualizer — native Qt, no pyqtgraph.

Originally built on ``pg.PlotWidget``. On Windows + pyqtgraph 0.14, repeated
``setData`` calls into the pyqtgraph scene graph segfault the Qt event loop
inside ``qa.exec()`` after a few seconds — even after disabling OpenGL.
This rewrite uses ``QPainter`` directly: trivially correct, allocation-free
on the hot path, and a known-stable Qt API.
"""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from music_mood_ai.ipc.messages import FusedMood
from music_mood_ai.perception.russell_grid import nearest_label

_TRAIL_COLOR = QColor(60, 130, 220, 80)
_CURRENT_PEN = QColor("white")
_CURRENT_FILL = QColor(60, 220, 130, 220)
_AXIS_COLOR = QColor(120, 120, 120)
_GRID_COLOR = QColor(70, 70, 70, 120)


class _Canvas(QWidget):
    """The actual circumplex drawing surface."""

    def __init__(self, trail_len: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(240, 240)
        self._trail: deque[tuple[float, float]] = deque(maxlen=trail_len)
        self._current: tuple[float, float] | None = None
        # Pens/brushes are immutable for the widget lifetime — construct once
        # rather than per-paintEvent (~5 paints/sec from mood updates plus
        # any number from window resizes).
        self._grid_pen = QPen(_GRID_COLOR, 1, Qt.PenStyle.DotLine)
        self._axis_pen = QPen(_AXIS_COLOR, 2)
        self._label_pen = QPen(_AXIS_COLOR)
        self._trail_brush = QBrush(_TRAIL_COLOR)
        self._current_pen = QPen(_CURRENT_PEN, 2)
        self._current_brush = QBrush(_CURRENT_FILL)
        self._bg_color = QColor(20, 20, 24)

    def update_point(self, valence: float, arousal: float) -> None:
        self._trail.append((valence, arousal))
        self._current = (valence, arousal)
        self.update()  # schedule a repaint

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 — Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = self.width(), self.height()
        size = min(w, h) - 20
        cx, cy = w / 2.0, h / 2.0
        r = size / 2.0

        # background
        p.fillRect(self.rect(), self._bg_color)

        # gridlines at ±0.5
        p.setPen(self._grid_pen)
        for frac in (-0.5, 0.5):
            x = cx + frac * r
            y = cy - frac * r
            p.drawLine(QPointF(x, cy - r), QPointF(x, cy + r))
            p.drawLine(QPointF(cx - r, y), QPointF(cx + r, y))

        # axes
        p.setPen(self._axis_pen)
        p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))  # valence
        p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))  # arousal

        # axis labels
        p.setPen(self._label_pen)
        p.drawText(QPointF(cx + r - 50, cy - 6), "valence →")
        p.drawText(QPointF(cx + 6, cy - r + 12), "↑ arousal")

        # trail
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._trail_brush)
        for v, a in self._trail:
            tx = cx + max(-1.0, min(1.0, v)) * r
            ty = cy - max(-1.0, min(1.0, a)) * r
            p.drawEllipse(QPointF(tx, ty), 4, 4)

        # current cursor
        if self._current is not None:
            v, a = self._current
            tx = cx + max(-1.0, min(1.0, v)) * r
            ty = cy - max(-1.0, min(1.0, a)) * r
            p.setPen(self._current_pen)
            p.setBrush(self._current_brush)
            p.drawEllipse(QPointF(tx, ty), 9, 9)

        p.end()


class VAPlane(QWidget):
    def __init__(self, parent: QWidget | None = None, trail_len: int = 30) -> None:
        super().__init__(parent)
        self._canvas = _Canvas(trail_len=trail_len)

        self._label = QLabel("…")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self._label.setFont(f)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lay = QVBoxLayout(self)
        lay.addWidget(self._canvas, 1)
        lay.addWidget(self._label)

    def update_mood(self, mood: FusedMood) -> None:
        self._canvas.update_point(mood.valence, mood.arousal)
        label = nearest_label(mood.valence, mood.arousal)
        self._label.setText(
            f"Detected: {label.title()} · v={mood.valence:+.2f} a={mood.arousal:+.2f} "
            f"· conf={mood.confidence:.2f} (face {mood.contributors.get('face', 0):.2f} / "
            f"voice {mood.contributors.get('voice', 0):.2f})"
        )
