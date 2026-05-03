from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest

from music_mood_ai.perception import camera
from music_mood_ai.perception.camera import open_camera, probe_camera


class _FakeCap:
    """Stand-in for ``cv2.VideoCapture``.

    Behavior matrix per backend instance:
      - ``open=False``           → ``isOpened()=False``
      - ``open=True, read=True`` → first ``read()`` succeeds (working)
      - ``open=True, read=False``→ ``isOpened()=True`` but ``read()`` fails
                                   (the stuck-handle MSMF pathology)
    """

    def __init__(self, *, open_ok: bool, read_ok: bool) -> None:
        self._open_ok = open_ok
        self._read_ok = read_ok
        self.released = False

    def set(self, _prop: int, _val: float) -> None:
        return None

    def isOpened(self) -> bool:  # noqa: N802
        return self._open_ok

    def read(self) -> tuple[bool, Any]:
        if self._read_ok:
            return True, np.zeros((480, 640, 3), dtype=np.uint8)
        return False, None

    def release(self) -> None:
        self.released = True


def _factory(behaviors: dict[int, tuple[bool, bool]]) -> Any:
    """Build a fake ``cv2.VideoCapture`` constructor keyed by backend value."""
    created: list[_FakeCap] = []

    def make(_index: int, backend: int) -> _FakeCap:
        open_ok, read_ok = behaviors[backend]
        cap = _FakeCap(open_ok=open_ok, read_ok=read_ok)
        created.append(cap)
        return cap

    make.created = created  # type: ignore[attr-defined]
    return make


def test_open_camera_returns_first_working_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both backends are healthy → return the first one tried."""
    backends = (101, 102)
    fake_make = _factory({101: (True, True), 102: (True, True)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)

    cap = open_camera(0, 640, 480, backends=backends)
    assert cap is not None
    assert len(fake_make.created) == 1  # second backend never tried


def test_open_camera_falls_back_when_first_backend_stuck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First backend opens but can't read (MSMF stuck-handle case) →
    must release that one and try the next."""
    backends = (200, 201)  # 200 = stuck (MSMF-like), 201 = working (DSHOW-like)
    fake_make = _factory({200: (True, False), 201: (True, True)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)

    cap = open_camera(0, 640, 480, backends=backends)
    assert cap is not None
    assert len(fake_make.created) == 2
    assert fake_make.created[0].released is True  # stuck handle was freed


def test_open_camera_returns_none_when_all_backends_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backends = (300, 301)
    fake_make = _factory({300: (False, False), 301: (True, False)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)

    cap = open_camera(0, 640, 480, backends=backends)
    assert cap is None
    # Both attempted backends must have been released
    for c in fake_make.created:
        assert c.released is True


def test_open_camera_treats_isopened_true_but_read_false_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Critical regression guard: this is the exact MSMF symptom we hit
    in production — ``isOpened()`` lies, only ``read()`` reveals truth."""
    backends = (400,)
    fake_make = _factory({400: (True, False)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)

    cap = open_camera(0, 640, 480, backends=backends)
    assert cap is None


def test_probe_camera_releases_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    backends = (500,)
    fake_make = _factory({500: (True, True)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)
    monkeypatch.setattr(camera, "BACKENDS", backends)

    assert probe_camera(0) is True
    assert fake_make.created[0].released is True


def test_probe_camera_returns_false_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backends = (600,)
    fake_make = _factory({600: (False, False)})
    monkeypatch.setattr(camera.cv2, "VideoCapture", fake_make)
    monkeypatch.setattr(camera, "BACKENDS", backends)

    assert probe_camera(0) is False


@pytest.mark.skipif(sys.platform != "win32", reason="DSHOW preference is Windows-only")
def test_windows_prefers_dshow_over_msmf() -> None:
    """On Windows, BACKENDS must put DSHOW before MSMF — this is the
    ordering that worked around the stuck-handle bug."""
    import cv2 as real_cv2

    chain = list(camera.BACKENDS)
    assert chain.index(real_cv2.CAP_DSHOW) < chain.index(real_cv2.CAP_MSMF)
