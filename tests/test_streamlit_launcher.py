"""Tests for the Streamlit launcher process-tree teardown (issue #242, Bug B).

The Windows Job Object / signal-handler paths cannot run on Linux CI, so we test
the platform-agnostic logic: command building, new-process-group spawn kwargs,
and that the launcher tears down the child on exit.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

import bfs2.ui.streamlit_launcher as launcher


@pytest.mark.unit
def test_build_command_runs_streamlit_entrypoint():
    """Issue #242: launcher builds a `streamlit run <entrypoint>` command."""
    cmd = launcher._build_command()
    assert cmd[0] == sys.executable
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4].endswith("streamlit_entrypoint.py")


@pytest.mark.unit
def test_spawn_in_new_group_uses_new_session_on_posix(monkeypatch):
    """Issue #242: on POSIX the child starts in a new session/process group."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    with patch.object(launcher.subprocess, "Popen") as popen:
        launcher._spawn_in_new_group(["echo", "hi"])
    _, kwargs = popen.call_args
    assert kwargs.get("start_new_session") is True
    assert "creationflags" not in kwargs


@pytest.mark.unit
def test_terminate_tree_noop_when_already_exited():
    """Issue #242: a finished child is not signalled again."""
    proc = MagicMock()
    proc.poll.return_value = 0
    launcher._terminate_tree(proc)
    proc.terminate.assert_not_called()


@pytest.mark.unit
def test_terminate_tree_signals_group_on_posix(monkeypatch):
    """Issue #242: a live child's whole process group is terminated on POSIX."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    proc = MagicMock()
    proc.poll.return_value = None
    proc.pid = 4321
    killed: list[tuple[int, int]] = []

    import os

    # raising=False: os.killpg doesn't exist on Windows, but the launcher only
    # reaches it on the (here-forced) POSIX path, so inject a stand-in either way.
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)
    launcher._terminate_tree(proc)

    assert killed and killed[0][0] == 4321
    proc.wait.assert_called_once()


@pytest.mark.unit
def test_main_registers_teardown_and_propagates_returncode(monkeypatch):
    """Issue #242: main spawns, registers atexit teardown, returns child's code."""
    proc = MagicMock()
    proc.wait.return_value = 7
    proc.poll.return_value = 7

    monkeypatch.setattr(launcher, "_spawn_in_new_group", lambda cmd: proc)
    monkeypatch.setattr(launcher, "_assign_to_job_object", lambda p: None)
    registered: list = []
    monkeypatch.setattr(launcher.atexit, "register", lambda fn, *a: registered.append((fn, a)))
    monkeypatch.setattr(launcher.signal, "signal", lambda *a, **k: None)

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 7
    assert any(fn is launcher._terminate_tree for fn, _ in registered)
