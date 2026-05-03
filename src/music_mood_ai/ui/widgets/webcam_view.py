"""Live webcam preview, plain Qt — no pyqtgraph.

The original implementation used ``pg.ImageItem`` driven by a 20Hz
``QTimer``. On Windows + pyqtgraph 0.14, that pattern segfaults inside
the Qt event loop after a few seconds (no Python frames in the
faulthandler trace, just C++ inside ``qa.exec()`` — symptom: "shows one
frame and dies"). The fix is to skip pyqtgraph entirely for this
widget. ``QImage`` + ``QPixmap`` is the boring path and it doesn't
crash.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from music_mood_ai.ipc.shared_frame import SharedFrameRing


class WebcamView(QWidget):
    """Reads RGB frames directly from the face_worker's shared-memory ring."""

    def __init__(
        self, ring_name: str, height: int, width: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._ring = SharedFrameRing(name=ring_name, height=height, width=width)
        self._height = height
        self._width = width
        self._label = QLabel("waiting for camera…")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setMinimumSize(320, 240)
        self._label.setScaledContents(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)
        self._last_seq = -1

    def refresh(self) -> None:
        result = self._ring.read_latest()
        if result is None:
            return
        frame, _ts, seq = result
        if seq == self._last_seq:
            return
        self._last_seq = seq
        if frame.shape != (self._height, self._width, 3) or frame.dtype.itemsize != 1:
            return  # ring contents look corrupted; skip this frame defensively

        # frame is RGB row-major uint8 — Format_RGB888 is the matching layout.
        # Bytes per line = width * 3. We pass tobytes() so QImage owns its
        # own copy and survives the numpy array going out of scope.
        raw = frame.tobytes()
        qimg = QImage(raw, self._width, self._height, self._width * 3, QImage.Format.Format_RGB888)
        # QPixmap.fromImage takes its own deep copy, decoupling from `raw`.
        self._label.setPixmap(QPixmap.fromImage(qimg))

    def close_ring(self) -> None:
        self._ring.close()
