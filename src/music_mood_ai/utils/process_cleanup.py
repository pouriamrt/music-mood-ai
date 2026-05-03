"""Kill orphan music_mood_ai worker processes from a previous crashed run.

Multiprocessing on Windows uses ``spawn`` — child workers are full
``python.exe`` processes with ``from multiprocessing.spawn import
spawn_main`` in their command line. When the launcher (parent) crashes
abnormally, those children become orphans:

  - They hold the webcam, mic, and audio loopback devices, blocking new
    workers from claiming them.
  - They keep writing to the same named ``SharedFrameRing`` (
    ``music_mood_ai_frames``) — when a new run also creates that ring
    you have two-writer corruption of the index pointer.
  - They keep refreshing the cached Spotify token in your keychain, so
    their Spotify session stays alive and may even keep playing tracks
    in the background, masking the UI crash.

This module finds and terminates them at startup.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterable

import psutil

# Python's multiprocessing.spawn always boots children with a command line
# starting with ``from multiprocessing.spawn import spawn_main`` — that's how
# we identify our orphans. Matching on the partial import statement is
# narrow enough to avoid hitting unrelated user-launched Python processes.
_SPAWN_MARKER = "spawn_main"


def kill_orphan_workers() -> int:
    """Kill any spawn_main python processes that aren't a descendant of us.

    Returns the number of processes terminated. No-op on non-Windows
    (Unix uses fork, which doesn't have the same orphan accumulation
    problem because parent death raises SIGHUP/SIGTERM in children).
    """
    if sys.platform != "win32":
        return 0
    me = os.getpid()
    my_descendants: set[int] = set()
    with contextlib.suppress(psutil.Error):
        my_descendants = {p.pid for p in psutil.Process(me).children(recursive=True)}

    targets = list(_iter_spawn_workers(skip_pids={me, *my_descendants}))
    for proc in targets:
        with contextlib.suppress(psutil.Error):
            proc.kill()
    if targets:
        # Give the OS a moment to release file/device handles (webcam, mic).
        psutil.wait_procs(targets, timeout=3.0)
    return len(targets)


def _iter_spawn_workers(*, skip_pids: set[int]) -> Iterable[psutil.Process]:
    for proc in psutil.process_iter(attrs=("pid", "name", "cmdline")):
        if proc.info["pid"] in skip_pids:
            continue
        name = (proc.info["name"] or "").lower()
        if name not in ("python.exe", "pythonw.exe"):
            continue
        cmdline = proc.info.get("cmdline") or []
        if any(_SPAWN_MARKER in (arg or "") for arg in cmdline):
            yield proc
