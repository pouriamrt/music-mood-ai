import numpy as np
import pytest

from music_mood_ai.utils.logging import assert_no_raw_media


def test_rejects_rgb_image():
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="raw video frame"):
        assert_no_raw_media(fake_frame)


def test_rejects_rgba_image():
    fake_frame = np.zeros((480, 640, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="raw video frame"):
        assert_no_raw_media(fake_frame)


def test_rejects_long_audio_buffer():
    fake_audio = np.zeros(16_000, dtype=np.float32)
    with pytest.raises(ValueError, match="raw audio buffer"):
        assert_no_raw_media(fake_audio)


def test_allows_short_arrays():
    sm = np.zeros(8, dtype=np.float32)
    assert_no_raw_media(sm)


def test_allows_non_arrays():
    assert_no_raw_media({"face": 0.6, "voice": 0.4})
    assert_no_raw_media("plain string")
    assert_no_raw_media(42)
