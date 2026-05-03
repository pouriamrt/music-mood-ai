"""Now-playing card.

Album art is fetched via ``httpx`` on a ``QThread`` rather than Qt's
``QNetworkAccessManager``. PySide6's network stack on Windows depends on
OpenSSL DLLs that aren't bundled with the wheel; on machines without
compatible system-level OpenSSL, the first HTTPS request inside the Qt
event loop segfaults with ``0xC0000005`` ACCESS_VIOLATION (no Python
traceback — pure C++ crash inside ``qa.exec()``). httpx handles its own
TLS via the standard-library ``ssl`` module, which does work.
"""

from __future__ import annotations

import httpx
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from music_mood_ai.ipc.messages import NowPlaying
from music_mood_ai.utils.logging import logger


class _ArtFetcher(QObject):
    fetched = Signal(str, bytes)  # url, image bytes
    failed = Signal(str, str)  # url, error message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # One reusable client — TLS context + connection pool init costs
        # ~50-200 ms on Windows, so re-creating per fetch dominates the
        # actual download time when the user skips quickly between tracks.
        # Timeout kept tight: album art is small (<200 KB from scdn.co)
        # and shutdown's wait(4000) budget must cover any in-flight get().
        self._client = httpx.Client(timeout=3.0, follow_redirects=True)

    def fetch(self, url: str) -> None:
        try:
            r = self._client.get(url)
            r.raise_for_status()
            self.fetched.emit(url, r.content)
        except Exception as e:
            self.failed.emit(url, repr(e))

    def close(self) -> None:
        self._client.close()


class NowPlayingWidget(QWidget):
    _request_art = Signal(str)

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

        # Background thread for HTTPS art fetches — keeps SSL out of the Qt event loop.
        self._fetcher_thread = QThread(self)
        self._fetcher = _ArtFetcher()
        self._fetcher.moveToThread(self._fetcher_thread)
        self._request_art.connect(self._fetcher.fetch)
        self._fetcher.fetched.connect(self._on_art_loaded)
        self._fetcher.failed.connect(self._on_art_failed)
        self._fetcher_thread.start()

        self._last_art_url: str | None = None

    def update_now_playing(self, np_state: NowPlaying) -> None:
        self._title.setText(np_state.track_name)
        self._artist.setText(", ".join(np_state.artists))
        self._album.setText(np_state.album_name)
        if np_state.album_art_url and np_state.album_art_url != self._last_art_url:
            self._last_art_url = np_state.album_art_url
            self._request_art.emit(np_state.album_art_url)

    def _on_art_loaded(self, url: str, data: bytes) -> None:
        if url != self._last_art_url:
            return  # superseded
        pix = QPixmap()
        if not pix.loadFromData(data):
            return
        self._art.setPixmap(
            pix.scaled(
                96,
                96,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _on_art_failed(self, url: str, err: str) -> None:
        logger.warning(f"now_playing: album art fetch failed for {url}: {err}")

    def shutdown(self) -> None:
        # Order AND budget matter: the worker thread owns the httpx.Client
        # at runtime (fetch() runs there via QueuedConnection). Closing
        # from the main thread while the worker is mid-get() races the
        # connection pool and SSL transport — exactly the segfault class
        # this widget was rewritten to avoid. wait() must exceed the httpx
        # timeout (3 s) plus a small margin so the worker fully drains.
        self._fetcher_thread.quit()
        self._fetcher_thread.wait(4000)
        self._fetcher.close()
