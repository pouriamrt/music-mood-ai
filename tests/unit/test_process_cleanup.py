from __future__ import annotations

import os
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

from music_mood_ai.utils import process_cleanup


class _FakeProc:
    """Minimal stand-in for psutil.Process used by kill_orphan_workers."""

    def __init__(
        self, pid: int, name: str = "python.exe", cmdline: list[str] | None = None
    ) -> None:
        self.pid = pid
        self.info: dict[str, Any] = {
            "pid": pid,
            "name": name,
            "cmdline": cmdline or [],
        }
        self.killed = False

    def kill(self) -> None:
        self.killed = True


def _patch_psutil(
    monkeypatch: pytest.MonkeyPatch,
    *,
    procs: list[_FakeProc],
    children: list[_FakeProc] | None = None,
) -> None:
    monkeypatch.setattr(process_cleanup, "sys", _Win32Sys())
    monkeypatch.setattr(process_cleanup.psutil, "process_iter", lambda attrs=None: iter(procs))

    parent_proc = MagicMock()
    parent_proc.children = MagicMock(return_value=children or [])
    monkeypatch.setattr(process_cleanup.psutil, "Process", lambda _pid: parent_proc)

    waited: list[list[_FakeProc]] = []
    monkeypatch.setattr(
        process_cleanup.psutil, "wait_procs", lambda ps, timeout=0: waited.append(list(ps))
    )


class _Win32Sys:
    platform = "win32"


def test_returns_zero_on_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    class _LinuxSys:
        platform = "linux"

    monkeypatch.setattr(process_cleanup, "sys", _LinuxSys())
    assert process_cleanup.kill_orphan_workers() == 0


def test_kills_python_processes_with_spawn_main_in_cmdline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    me = os.getpid()
    orphan = _FakeProc(
        pid=999,
        cmdline=[
            "python.exe",
            "-c",
            "from multiprocessing.spawn import spawn_main; spawn_main(...)",
        ],
    )
    unrelated = _FakeProc(pid=888, cmdline=["python.exe", "myapp.py"])
    self_proc = _FakeProc(pid=me, cmdline=["python.exe", "-m", "music_mood_ai"])
    _patch_psutil(monkeypatch, procs=[orphan, unrelated, self_proc])

    killed = process_cleanup.kill_orphan_workers()
    assert killed == 1
    assert orphan.killed is True
    assert unrelated.killed is False
    assert self_proc.killed is False


def test_skips_own_descendants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live children of the current process must NOT be killed — they're our
    workers spawned this run, not orphans from a previous run."""
    me = os.getpid()
    my_child = _FakeProc(
        pid=1234,
        cmdline=["python.exe", "-c", "from multiprocessing.spawn import spawn_main"],
    )
    real_orphan = _FakeProc(
        pid=5678,
        cmdline=["python.exe", "-c", "from multiprocessing.spawn import spawn_main"],
    )
    _patch_psutil(
        monkeypatch,
        procs=[my_child, real_orphan, _FakeProc(pid=me)],
        children=[my_child],
    )

    killed = process_cleanup.kill_orphan_workers()
    assert killed == 1
    assert my_child.killed is False
    assert real_orphan.killed is True


def test_does_not_kill_unrelated_python_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user's Jupyter kernel or LSP daemon must not get caught."""
    jupyter = _FakeProc(pid=100, cmdline=["python.exe", "-m", "ipykernel_launcher"])
    pylsp = _FakeProc(pid=101, cmdline=["python.exe", "-m", "pylsp"])
    _patch_psutil(monkeypatch, procs=[jupyter, pylsp])

    assert process_cleanup.kill_orphan_workers() == 0
    assert jupyter.killed is False
    assert pylsp.killed is False


@pytest.mark.skipif(sys.platform != "win32", reason="orphan cleanup is Windows-only")
def test_real_no_orphans_returns_zero() -> None:
    """Smoke test on the actual psutil — confirms no exception in the live path."""
    # In CI / clean dev shell there are no music_mood_ai orphans, so the real
    # call should just walk processes and return 0 without errors.
    result = process_cleanup.kill_orphan_workers()
    assert result >= 0  # could be >0 if developer has stale workers; just no exception
