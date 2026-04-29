from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from music_mood_ai.ipc.shared_frame import SharedFrameRing


class WebcamView(QWidget):
    """Reads RGB frames directly from the face_worker's shared-memory ring."""

    def __init__(
        self, ring_name: str, height: int, width: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._ring = SharedFrameRing(name=ring_name, height=height, width=width)
        self._image = pg.ImageItem(axisOrder="row-major")
        view = pg.GraphicsLayoutWidget()
        plot = view.addViewBox(lockAspect=True, invertY=True)
        plot.addItem(self._image)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)
        self._last_seq = -1

    def refresh(self) -> None:
        result = self._ring.read_latest()
        if result is None:
            return
        frame, _ts, seq = result
        if seq == self._last_seq:
            return
        self._last_seq = seq
        self._image.setImage(frame)

    def close_ring(self) -> None:
        self._ring.close()
