"""Tests for the installer redirecting uv's Python/cache/temp dirs.

On locked-down domain workstations, uv's default AppData locations are blocked
by group policy (os error 1260). The exe/GUI installer must pin uv's Python
install dir, cache dir, and scratch/temp into the chosen install path before
any uv command runs, mirroring install.sh / install.ps1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Mock tkinter only when it's actually unavailable (e.g., headless CI), so we
# don't replace a real tkinter and leak MagicMocks into unrelated tests.
try:
    import tkinter  # noqa: F401
except Exception:
    for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
        if _tk_mod not in sys.modules:
            sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402


@pytest.mark.unit
def test__uv_dir_env_points_into_install_path_not_appdata():
    """uv dir env vars resolve under the install dir, never AppData/Roaming."""
    bfs_dir = Path("/opt/bfs/BFS")
    env = inst_mod._uv_dir_env(bfs_dir)

    assert set(env) == {"UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR"}
    for value in env.values():
        assert Path(value) == bfs_dir or bfs_dir in Path(value).parents
        assert "AppData" not in value
        assert "Roaming" not in value


@pytest.mark.unit
def test__redirect_uv_dirs_sets_environ_and_creates_dirs(tmp_path, monkeypatch):
    """_redirect_uv_dirs_into_install_path mutates os.environ and makes dirs."""
    monkeypatch.setattr(inst_mod.os, "environ", {})

    installer = inst_mod.BFS2Installer(
        install_dir=tmp_path,
        install_cp3=False,
        log_fn=lambda _msg: None,
    )
    installer._redirect_uv_dirs_into_install_path()

    bfs_dir = tmp_path.resolve() / "BFS"
    assert inst_mod.os.environ["UV_PYTHON_INSTALL_DIR"] == str(bfs_dir / ".uv-python")
    assert inst_mod.os.environ["UV_CACHE_DIR"] == str(bfs_dir / ".uv-cache")
    assert inst_mod.os.environ["TMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TEMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TMPDIR"] == str(bfs_dir / ".uv-tmp")

    assert (bfs_dir / ".uv-python").is_dir()
    assert (bfs_dir / ".uv-cache").is_dir()
    assert (bfs_dir / ".uv-tmp").is_dir()
