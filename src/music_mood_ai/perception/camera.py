"""Webcam open/probe helper with Windows-friendly backend preference.

Windows' default OpenCV backend is MSMF (Media Foundation). MSMF has two
chronic issues for desktop apps:

1. Stale device handles persist after the owning process dies — including
   after a ``Ctrl+C`` that skipped a clean ``cap.release()``. The next
   process sees ``MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED`` (0xC00D3704,
   surfaced as error code -1072875772) on every ``read()`` until the OS
   reaps the leaked handle, which can take 30+ seconds.
2. ``cap.isOpened()`` returns True even when the device is in this stuck
   state, so the only reliable check is to actually grab one frame.

DirectShow (DSHOW) doesn't have either problem on the same hardware. We
prefer it on Windows and fall back to MSMF only if DSHOW also fails.
"""

from __future__ import annotations

import sys

import cv2

# Default platform backend chain. DSHOW first on Windows, otherwise the
# library's auto-selection.
if sys.platform == "win32":
    BACKENDS: tuple[int, ...] = (cv2.CAP_DSHOW, cv2.CAP_MSMF)
else:
    BACKENDS = (cv2.CAP_ANY,)


def open_camera(
    index: int,
    width: int,
    height: int,
    *,
    backends: tuple[int, ...] | None = None,
) -> cv2.VideoCapture | None:
    """Return a working ``VideoCapture`` or ``None`` if no backend yields one.

    A backend is "working" only if it both opens AND yields one frame on
    the first ``read()`` — anything less is the stuck-handle pathology
    described above. Each failed backend is released before the next is
    tried so handles don't pile up.
    """
    for backend in backends or BACKENDS:
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def probe_camera(index: int = 0) -> bool:
    """Lightweight 'is the camera usable right now?' check for first-run UX."""
    cap = open_camera(index, width=640, height=480)
    if cap is None:
        return False
    cap.release()
    return True
