from __future__ import annotations

import numpy as np
import pytest


def test_aec_module_imports_without_crash() -> None:
    from music_mood_ai.perception.aec import AcousticEchoCanceller, LoopbackReference

    aec = AcousticEchoCanceller()
    lb = LoopbackReference()
    block = np.zeros(320, dtype=np.float32)
    out = aec.process(block, block)
    assert out.shape == (320,)
    lb.stop()


def test_loopback_returns_silence_when_unavailable() -> None:
    from music_mood_ai.perception.aec import BLOCK_SAMPLES, LoopbackReference

    lb = LoopbackReference()
    block = lb.latest_block()
    assert block.shape == (BLOCK_SAMPLES,)
    assert np.all(block == 0.0)


@pytest.mark.slow
@pytest.mark.needs_hw
def test_voice_model_runs_on_silence(tmp_path) -> None:
    from music_mood_ai.perception.voice_model import VoiceModel

    m = VoiceModel(cache_dir=tmp_path)
    silence = np.zeros(16_000, dtype=np.float32)
    va = m.infer(silence)
    assert -1.0 <= va.valence <= 1.0
    assert -1.0 <= va.arousal <= 1.0
