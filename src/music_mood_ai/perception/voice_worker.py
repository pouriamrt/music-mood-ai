from __future__ import annotations

import contextlib
import time
import warnings
from multiprocessing import Queue
from pathlib import Path
from typing import Any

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


def _load_silero_vad(cache_dir: Path) -> tuple[Any, Any]:
    """Load Silero VAD via torch.hub. cache_dir reserved for future use."""
    model, utils = torch.hub.load(  # type: ignore[no-untyped-call]
        "snakers4/silero-vad",
        "silero_vad",
        trust_repo=True,
        verbose=False,
    )
    return model, utils


def run_voice_worker(
    *,
    settings: Settings,
    estimates_q: Queue[Any],
    mic_meter_q: Queue[Any],
    heartbeat_q: Queue[Any],
    stop_flag: Any,
) -> None:
    configure_logging(level=settings.log_level)
    logger.info("voice_worker: starting")
    cache_dir = Path(settings.paths.weights_cache).expanduser()
    voice_model = VoiceModel(cache_dir=cache_dir)
    try:
        _vad_model, _vad_utils = _load_silero_vad(cache_dir)
    except Exception as e:
        logger.warning(f"voice_worker: Silero VAD unavailable, using RMS gate only: {e}")

    aec = AcousticEchoCanceller()
    loopback = LoopbackReference()
    if settings.voice.aec_enabled:
        loopback.start()

    state: dict[str, Any] = {
        "speech_buffer": [],
        "speech_active": False,
        "speech_started_ts": 0.0,
    }

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        block = indata[:, 0].astype(np.float32)
        ref = loopback.latest_block()
        clean = aec.process(block, ref) if settings.voice.aec_enabled else block

        rms = float(np.sqrt(np.mean(clean**2)))
        speaking = rms > settings.voice.vad_threshold * 0.05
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
