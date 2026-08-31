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
def test_build_env_pins_models_dir_to_install_root(monkeypatch, tmp_path):
    """Bundled models resolve from the install root, not the launch CWD."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert launcher._build_env()["BFS2_MODELS_DIR"] == str(models_dir)


@pytest.mark.unit
def test_build_env_preserves_explicit_models_dir(monkeypatch, tmp_path):
    """An explicit BFS2_MODELS_DIR (Docker/Beaker mount) is never overwritten."""
    monkeypatch.setenv("BFS2_MODELS_DIR", "/mounted/models")
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert launcher._build_env()["BFS2_MODELS_DIR"] == "/mounted/models"


@pytest.mark.unit
def test_build_env_omits_models_dir_when_absent(monkeypatch, tmp_path):
    """No models/ beside the venv (dev checkout) leaves the env untouched."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))

    assert "BFS2_MODELS_DIR" not in launcher._build_env()


@pytest.mark.unit
def test_spawn_in_new_group_passes_env_with_models_dir(monkeypatch, tmp_path):
    """The pinned models dir reaches the spawned Streamlit child."""
    monkeypatch.delenv("BFS2_MODELS_DIR", raising=False)
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(launcher.sys, "platform", "linux")

    with patch.object(launcher.subprocess, "Popen") as popen:
        launcher._spawn_in_new_group(["echo", "hi"])

    _, kwargs = popen.call_args
    assert kwargs["env"]["BFS2_MODELS_DIR"] == str(tmp_path / "models")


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


@pytest.mark.unit
def test_build_command_raises_the_disconnected_session_ttl():
    """A long run must survive a browser disconnect, whatever the launch CWD.

    Streamlit reaps a disconnected session after ``disconnectedSessionTTL``
    (120s by default) and stops the script -- which for BFS2 kills the pipeline
    run executing inside it. ``.streamlit/config.toml`` covers the launchers
    that ``cd`` to the install root first, but the ``bfs2-ui`` console script
    inherits the shortcut's CWD, so it has to pass the override explicitly.
    """
    cmd = launcher._build_command()

    assert "--server.disconnectedSessionTTL" in cmd, (
        "bfs2-ui no longer raises the session TTL; an overnight pipeline run would be "
        "reaped 2 minutes after the browser disconnects."
    )
    ttl = cmd[cmd.index("--server.disconnectedSessionTTL") + 1]
    assert int(ttl) == 86400, (
        f"expected the documented 24h TTL, got {ttl}s. The value is load-bearing: it is what\n"
        f"lets an overnight run outlast a browser disconnect, and .streamlit/config.toml is\n"
        f"pinned to the same number."
    )
    # The entrypoint must still come before any option, and user args after.
    assert cmd.index("--server.disconnectedSessionTTL") > 4


@pytest.mark.unit
def test_launcher_ttl_matches_the_shipped_config_toml():
    """The two mechanisms must agree, or the launch path silently changes behaviour."""
    import tomllib
    from pathlib import Path

    config_toml = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert config_toml.exists(), f"missing {config_toml}; CWD-based launchers lose the TTL override"

    # Parsed, not grepped: Streamlit reads the key from the [server] table, so the
    # same line under any other table would satisfy a regex and change nothing.
    config = tomllib.loads(config_toml.read_text())
    assert "disconnectedSessionTTL" in config.get("server", {}), (
        "disconnectedSessionTTL is not set under [server] in .streamlit/config.toml"
    )
    assert config["server"]["disconnectedSessionTTL"] == launcher._DISCONNECTED_SESSION_TTL_SECONDS, (
        "config.toml and streamlit_launcher disagree on the session TTL, so the two launch "
        "paths would behave differently for the same run."
    )
