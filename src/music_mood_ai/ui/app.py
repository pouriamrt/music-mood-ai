from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from music_mood_ai.ui.main_window import MainWindow
from music_mood_ai.ui.theme import apply_dark_theme


def run_ui() -> int:
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    win = MainWindow()
    win.show()
    return app.exec()
