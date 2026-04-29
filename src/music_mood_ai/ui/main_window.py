from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


class MainWindow(QMainWindow):
    """Skeleton window. Replaced by integrated version in Task 21."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Music-Mood-AI")
        self.resize(1280, 760)
        central = QWidget()
        layout = QVBoxLayout(central)

        top = QSplitter(Qt.Orientation.Horizontal)
        self.left_panel = QLabel("Webcam + mic level (Task 19)")
        self.left_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_panel = QLabel("V/A plane + label (Task 19)")
        self.right_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.left_panel)
        top.addWidget(self.right_panel)

        self.bottom_panel = QLabel("Now playing + why panel + controls (Task 20)")
        self.bottom_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bottom_panel.setMaximumHeight(180)

        layout.addWidget(top, 1)
        layout.addWidget(self.bottom_panel)
        self.setCentralWidget(central)
