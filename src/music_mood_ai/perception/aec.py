from __future__ import annotations

import threading
from collections import deque
from typing import Final

import numpy as np

try:
    import soundcard as sc

    HAS_LOOPBACK = True
except ImportError:
    HAS_LOOPBACK = False

try:
    from webrtc_audio_processing import AudioProcessingModule

    HAS_AEC = True
except ImportError:
    HAS_AEC = False


SAMPLE_RATE: Final[int] = 16_000
BLOCK_SAMPLES: Final[int] = 320  # 20 ms at 16 kHz


class LoopbackReference:
    """Continuously captures system audio output as the AEC reference signal.

    Falls back to silence (and AEC becomes a no-op) when no loopback device exists.
    """

    def __init__(self) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=64)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._available = HAS_LOOPBACK

    def start(self) -> None:
        if not self._available:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            speaker = sc.default_speaker()
            mic_loopback = sc.get_microphone(speaker.name, include_loopback=True)
            with mic_loopback.recorder(
                samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK_SAMPLES
            ) as rec:
                while not self._stop.is_set():
                    block = rec.record(numframes=BLOCK_SAMPLES).reshape(-1).astype(np.float32)
                    self._buf.append(block)
        except Exception:
            self._available = False  # silently fall back

    def latest_block(self) -> np.ndarray:
        if not self._available or not self._buf:
            return np.zeros(BLOCK_SAMPLES, dtype=np.float32)
        return self._buf[-1]

    def stop(self) -> None:
        self._stop.set()


class AcousticEchoCanceller:
    """Wrapper around webrtc-audio-processing AEC3.

    No-op when the dependency is unavailable (returns mic_block unchanged).
    """

    def __init__(self) -> None:
        self._available = HAS_AEC
        if HAS_AEC:
            self._apm = AudioProcessingModule(aec_type=3)
            self._apm.set_stream_format(SAMPLE_RATE, 1)
            self._apm.set_reverse_stream_format(SAMPLE_RATE, 1)
        else:
            self._apm = None

    def process(self, mic_block: np.ndarray, ref_block: np.ndarray) -> np.ndarray:
        if not self._available or self._apm is None:
            return mic_block
        ref_int16 = (ref_block * 32767).astype(np.int16).tobytes()
        mic_int16 = (mic_block * 32767).astype(np.int16).tobytes()
        self._apm.process_reverse_stream(ref_int16)
        out = self._apm.process_stream(mic_int16)
        return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32767.0
