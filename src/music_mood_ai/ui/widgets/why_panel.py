from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class WhyPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = QLabel("Why this track?")
        f = QFont()
        f.setBold(True)
        self._title.setFont(f)
        self._body = QLabel("(no decision yet)")
        self._body.setWordWrap(True)
        self._body.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._body.setStyleSheet("color: #ccc;")
        lay = QVBoxLayout(self)
        lay.addWidget(self._title)
        lay.addWidget(self._body, 1)

    def set_why(self, text: str) -> None:
        self._body.setText(text)
