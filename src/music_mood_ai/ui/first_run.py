from __future__ import annotations

from pathlib import Path

import sounddevice as sd
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QDialog, QLabel, QProgressBar, QVBoxLayout

from music_mood_ai.perception.camera import probe_camera


class WeightsDownloadThread(QThread):
    progress = Signal(str)
    done = Signal()
    error = Signal(str)

    def __init__(self, cache_dir: Path) -> None:
        super().__init__()
        self.cache_dir = cache_dir

    def run(self) -> None:
        try:
            from music_mood_ai.perception.face_detector import download_yunet_weights
            from music_mood_ai.perception.face_model import (
                download_weights as download_face,
            )

            self.progress.emit("Downloading face detector (YuNet, ~230 KB)...")
            download_yunet_weights(self.cache_dir)
            self.progress.emit("Downloading face model (HSEmotion, ~16 MB)...")
            download_face(self.cache_dir)
            self.progress.emit("Downloading voice model (Wav2Vec2-MSP-DIM, ~700 MB)...")
            from transformers import (
                AutoFeatureExtractor,
                AutoModelForAudioClassification,
            )

            from music_mood_ai.perception.voice_model import HF_REPO

            AutoFeatureExtractor.from_pretrained(  # type: ignore[no-untyped-call]
                HF_REPO, cache_dir=str(self.cache_dir)
            )
            AutoModelForAudioClassification.from_pretrained(
                HF_REPO, cache_dir=str(self.cache_dir)
            )
            self.progress.emit("Done.")
            self.done.emit()
        except Exception as e:
            self.error.emit(str(e))


class FirstRunSplash(QDialog):
    def __init__(self, cache_dir: Path, parent: QDialog | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Music-Mood-AI — first-run setup")
        self.resize(420, 160)
        self._label = QLabel("Preparing models...")
        self._bar = QProgressBar()
        self._bar.setRange(0, 0)  # indeterminate
        lay = QVBoxLayout(self)
        lay.addWidget(self._label)
        lay.addWidget(self._bar)
        self._thread = WeightsDownloadThread(cache_dir)
        self._thread.progress.connect(self._label.setText)
        self._thread.done.connect(self.accept)
        self._thread.error.connect(self._on_error)
        self._thread.start()

    def _on_error(self, msg: str) -> None:
        self._label.setText(f"Error: {msg}")


def probe_permissions() -> tuple[bool, bool, str]:
    """Returns (camera_ok, mic_ok, error_message)."""
    cam_ok = probe_camera(0)
    try:
        sd.query_devices()
        mic_ok = True
    except Exception:
        mic_ok = False
    msg = ""
    if not cam_ok:
        msg += (
            "Webcam not accessible. Close other apps using it (Chrome/Edge, "
            "Teams, Zoom, OBS) and check Windows Settings → Privacy & security "
            "→ Camera.\n"
        )
    if not mic_ok:
        msg += "Microphone not accessible. Check OS permissions.\n"
    return cam_ok, mic_ok, msg
