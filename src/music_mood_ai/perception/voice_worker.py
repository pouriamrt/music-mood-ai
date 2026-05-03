from __future__ import annotations

import contextlib
import time
import warnings
from multiprocessing import Queue
from pathlib import Path
from typing import Any, Final

import numpy as np
import sounddevice as sd
import torch

# soundcard's Windows MediaFoundation backend logs a "data discontinuity in
# recording" warning every time the loopback capture buffer underruns, which
# happens dozens of times per second on busy systems. The audio data is still
# usable (we only need an RMS reference for AEC) so we mute the noise.
with contextlib.suppress(ImportError):
    from soundcard.mediafoundation import SoundcardRuntimeWarning

    warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)

from music_mood_ai.config import Settings
from music_mood_ai.ipc.messages import (
    Heartbeat,
    MicLevelSample,
    VAEstimate,
)
from music_mood_ai.perception.aec import (
    BLOCK_SAMPLES,
    SAMPLE_RATE,
    AcousticEchoCanceller,
    LoopbackReference,
)
from music_mood_ai.perception.voice_model import VoiceModel
from music_mood_ai.utils.logging import configure_logging, logger
from music_mood_ai.utils.timing import monotonic_s

# Silero VAD v5 expects exactly 512 samples per inference at 16 kHz; our
# audio callback delivers 320-sample (20 ms) blocks. We accumulate blocks
# in a sliding buffer and run VAD on the most recent 512 samples each tick.
SILERO_CHUNK: Final[int] = 512


def _load_silero_vad() -> Any:
    """Load Silero VAD via torch.hub. Returns the model only (utils unused)."""
    model, _utils = torch.hub.load(  # type: ignore[no-untyped-call]
        "snakers4/silero-vad",
        "silero_vad",
        trust_repo=True,
        verbose=False,
    )
    return model


class _SileroGate:
    """Sliding-window wrapper around Silero VAD.

    Why this exists: Silero is the gold-standard speech-vs-everything-else
    classifier — critically, it does NOT fire on music. The pre-existing
    RMS-only gate at ``rms > 0.025`` triggers indiscriminately on any
    loud signal, so speaker bleed (our own playback) was being treated as
    speech and routed into the voice classifier.
    """

    def __init__(self, model: Any) -> None:
        self._model = model
        self._buf = np.zeros(0, dtype=np.float32)

    def speech_prob(self, block: np.ndarray) -> float:
        self._buf = np.concatenate([self._buf, block])
        if len(self._buf) < SILERO_CHUNK:
            return 0.0
        chunk = self._buf[-SILERO_CHUNK:]
        # Bound the buffer so it doesn't grow unbounded across many blocks.
        self._buf = chunk
        with torch.no_grad():
            prob = self._model(torch.from_numpy(chunk), SAMPLE_RATE).item()
        return float(prob)


def run_voice_worker(
    *,
    settings: Settings,
    estimates_q: Queue[Any],
    mic_meter_q: Queue[Any],
    heartbeat_q: Queue[Any],
    music_active: Any,
    stop_flag: Any,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("voice_worker: starting")
    cache_dir = Path(settings.paths.weights_cache).expanduser()
    voice_model = VoiceModel(cache_dir=cache_dir)
    vad: _SileroGate | None = None
    try:
        vad = _SileroGate(_load_silero_vad())
        logger.info("voice_worker: Silero VAD loaded")
    except Exception as e:
        logger.warning(f"voice_worker: Silero VAD unavailable, using RMS gate only: {e}")

    # Headphones mode: no speaker bleed possible, so loopback + AEC are
    # pure overhead and the music_active gate should be ignored.
    use_aec_pipeline = settings.voice.aec_enabled and not settings.voice.assume_headphones
    use_music_gate = not settings.voice.assume_headphones
    aec = AcousticEchoCanceller()
    loopback = LoopbackReference()
    if use_aec_pipeline:
        loopback.start()

    state: dict[str, Any] = {
        "speech_buffer": [],
        "speech_active": False,
        "speech_started_ts": 0.0,
    }

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        block = indata[:, 0].astype(np.float32)
        ref = loopback.latest_block() if use_aec_pipeline else None
        clean = aec.process(block, ref) if use_aec_pipeline and ref is not None else block

        rms = float(np.sqrt(np.mean(clean**2)))

        # Music-active gate: if our own playback is going through the speakers,
        # treat the mic as muted for VAD purposes. Silero (when loaded) catches
        # most music-vs-speech mismatches, but this is the structural guarantee
        # that our own playback can never drive a mood update.
        music_blocking = use_music_gate and music_active is not None and bool(music_active.value)

        if music_blocking:
            speaking = False
        elif vad is not None:
            speaking = vad.speech_prob(clean) >= settings.voice.vad_threshold
        else:
            # Fallback when Silero failed to load. Coarse RMS threshold —
            # not music-aware, but better than nothing.
            speaking = rms > 0.025

        with contextlib.suppress(Exception):
            mic_meter_q.put_nowait(
                MicLevelSample(rms=min(1.0, rms * 5), speaking=speaking, ts=monotonic_s())
            )

        now = monotonic_s()
        if speaking:
            if not state["speech_active"]:
                state["speech_active"] = True
                state["speech_started_ts"] = now
                state["speech_buffer"] = []
            state["speech_buffer"].append(clean)
            seg_len = sum(len(b) for b in state["speech_buffer"]) / SAMPLE_RATE
            if seg_len >= settings.voice.buffer_max_s:
                _flush_segment(state["speech_buffer"], voice_model, estimates_q, now)
                state["speech_active"] = False
                state["speech_buffer"] = []
        else:
            if state["speech_active"]:
                seg_len = sum(len(b) for b in state["speech_buffer"]) / SAMPLE_RATE
                if seg_len >= settings.voice.buffer_min_s:
                    _flush_segment(state["speech_buffer"], voice_model, estimates_q, now)
                state["speech_active"] = False
                state["speech_buffer"] = []

    last_heartbeat = 0.0
    try:
        with sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SAMPLES,
            dtype="float32",
            callback=callback,
        ):
            while not stop_flag.is_set():
                now = monotonic_s()
                if now - last_heartbeat > settings.ipc.heartbeat_interval_s:
                    heartbeat_q.put(Heartbeat(pid=0, name="voice_worker", ts=now))
                    last_heartbeat = now
                time.sleep(0.05)
    finally:
        loopback.stop()
        logger.info("voice_worker: exiting")


def _flush_segment(
    buf: list[np.ndarray], model: VoiceModel, q: Queue[Any], now: float
) -> None:
    if not buf:
        return
    audio = np.concatenate(buf)
    try:
        va = model.infer(audio)
        q.put(
            VAEstimate(
                source="voice",
                valence=va.valence,
                arousal=va.arousal,
                confidence=va.confidence,
                ts_capture=now,
                ts_emit=monotonic_s(),
                raw_label=None,
                raw_softmax={},
            )
        )
    except Exception as e:
        logger.warning(f"voice_worker: inference failed: {e}")
