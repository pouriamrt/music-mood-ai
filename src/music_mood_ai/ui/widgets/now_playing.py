from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from music_mood_ai.ipc.messages import NowPlaying


class NowPlayingWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._art = QLabel()
        self._art.setFixedSize(96, 96)
        self._art.setStyleSheet("background-color: #222;")
        self._title = QLabel("(nothing playing)")
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        self._title.setFont(title_font)
        self._artist = QLabel("")
        self._album = QLabel("")
        self._album.setStyleSheet("color: #999;")

        text_lay = QVBoxLayout()
        text_lay.addWidget(self._title)
        text_lay.addWidget(self._artist)
        text_lay.addWidget(self._album)
        text_lay.addStretch()

        lay = QHBoxLayout(self)
        lay.addWidget(self._art)
        lay.addLayout(text_lay, 1)

        self._nam = QNetworkAccessManager(self)
        self._last_art_url: str | None = None
        self._reply: QNetworkReply | None = None

    def update_now_playing(self, np_state: NowPlaying) -> None:
        self._title.setText(np_state.track_name)
        self._artist.setText(", ".join(np_state.artists))
        self._album.setText(np_state.album_name)
        if np_state.album_art_url and np_state.album_art_url != self._last_art_url:
            self._last_art_url = np_state.album_art_url
            req = QNetworkRequest(QUrl(np_state.album_art_url))
            self._reply = self._nam.get(req)
            self._reply.finished.connect(self._on_art_loaded)

    def _on_art_loaded(self) -> None:
        if self._reply is None:
            return
        data = self._reply.readAll()
        pix = QPixmap()
        pix.loadFromData(data.data())
        if not pix.isNull():
            self._art.setPixmap(
                pix.scaled(
                    96,
                    96,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self._reply.deleteLater()
        self._reply = None
