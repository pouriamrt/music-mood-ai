from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from music_mood_ai.persistence.db import Database


class PrivacyDialog(QDialog):
    def __init__(
        self,
        db: Database,
        current_session_id: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Privacy controls")
        self._db = db
        self._sid = current_session_id
        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel(
                "All inference is local. No audio or video leaves this device.\n"
                "Spotify network calls only occur for playback control and "
                "recommendations.\n\n"
                "These controls let you remove stored history."
            )
        )
        b1 = QPushButton("🗑 Clear today's session")
        b2 = QPushButton("🔥 Erase ALL history (irreversible)")
        b3 = QPushButton("📤 Export my data...")
        lay.addWidget(b1)
        lay.addWidget(b2)
        lay.addWidget(b3)
        b1.clicked.connect(self._clear_session)
        b2.clicked.connect(self._erase_all)
        b3.clicked.connect(self._export)

    def _clear_session(self) -> None:
        self._db.clear_session(self._sid)
        QMessageBox.information(self, "Done", "Today's session cleared.")

    def _erase_all(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Erase all?",
                "This deletes all sessions, mood samples, and track events. Continue?",
            )
            == QMessageBox.StandardButton.Yes
        ):
            self._db.erase_all()
            QMessageBox.information(self, "Done", "All history erased.")

    def _export(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export data", "music-mood-ai.json", "JSON (*.json)"
        )
        if not path_str:
            return
        # Minimal export — list session metadata. Full per-row export deferred to v2.
        sess = self._db.get_session(self._sid)
        payload = {
            "schema": "music-mood-ai/v0.1",
            "session_id": self._sid,
            "started_at": sess.started_at.isoformat(),
            "ended_at": sess.ended_at.isoformat() if sess.ended_at else None,
            "app_version": sess.app_version,
            "machine": sess.machine,
        }
        Path(path_str).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Exported", f"Wrote {path_str}")
