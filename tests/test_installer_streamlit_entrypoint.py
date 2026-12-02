"""The installer's UI launchers run the packaged entrypoint so the theme and fonts reach installed users.

Streamlit reads ``.streamlit/config.toml`` and serves ``static/`` from the main script's directory; a
generated ``<install>/BFS/BFS.py`` wrapper has neither, the wheel's ``bfs2/ui/streamlit_entrypoint.py``
has both beside it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
    if _tk_mod not in sys.modules:
        sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402


def _installer() -> inst_mod.BFS2Installer:
    with patch.object(inst_mod.BFS2Installer, "__init__", lambda self, *a, **k: None):
        installer = inst_mod.BFS2Installer.__new__(inst_mod.BFS2Installer)
    installer.shortcuts = False
    installer.log = MagicMock()
    return installer


def _install_entrypoint(bfs_dir: Path, *venv_parts: str) -> Path:
    entrypoint = bfs_dir.joinpath(".venv", *venv_parts, "site-packages", "bfs2", "ui", "streamlit_entrypoint.py")
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text("", encoding="utf-8")
    return entrypoint


@pytest.mark.unit
def test_packaged_entrypoint_is_found_in_the_windows_venv_layout(tmp_path):
    entrypoint = _install_entrypoint(tmp_path, "Lib")
    with patch.object(inst_mod, "IS_WINDOWS", True):
        assert inst_mod._packaged_streamlit_entrypoint(tmp_path) == entrypoint


@pytest.mark.unit
def test_packaged_entrypoint_is_found_in_the_posix_venv_layout(tmp_path):
    entrypoint = _install_entrypoint(tmp_path, "lib", "python3.13")
    with patch.object(inst_mod, "IS_WINDOWS", False):
        assert inst_mod._packaged_streamlit_entrypoint(tmp_path) == entrypoint


@pytest.mark.unit
def test_packaged_entrypoint_is_none_when_the_wheel_is_not_installed(tmp_path):
    (tmp_path / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "python3.13" / "site-packages").mkdir(parents=True)
    for is_windows in (True, False):
        with patch.object(inst_mod, "IS_WINDOWS", is_windows):
            assert inst_mod._packaged_streamlit_entrypoint(tmp_path) is None


@pytest.mark.unit
def test_linux_ui_launcher_runs_the_packaged_entrypoint_and_writes_no_wrapper(tmp_path):
    bfs_dir = tmp_path / "BFS"
    entrypoint = _install_entrypoint(bfs_dir, "lib", "python3.13")
    with patch.object(inst_mod, "IS_WINDOWS", False):
        _installer()._create_linux_launchers(bfs_dir)

    script = (bfs_dir / "bfs2-ui.sh").read_text(encoding="utf-8")
    assert f'python -m streamlit run "{entrypoint}" --server.disconnectedSessionTTL 86400' in script
    assert not (bfs_dir / "BFS.py").exists()


@pytest.mark.unit
def test_windows_ui_launchers_run_the_packaged_entrypoint_and_write_no_wrapper(tmp_path):
    bfs_dir = tmp_path / "BFS"
    entrypoint = _install_entrypoint(bfs_dir, "Lib")
    (bfs_dir / ".venv" / "Scripts").mkdir(parents=True)
    with patch.object(inst_mod, "IS_WINDOWS", True):
        _installer()._create_windows_launchers(bfs_dir)

    expected = f'python -m streamlit run "{entrypoint}" --server.disconnectedSessionTTL 86400'
    assert expected in (bfs_dir / "bfs2-ui.bat").read_text(encoding="utf-8")
    assert expected in (bfs_dir / "bfs2-ui.ps1").read_text(encoding="utf-8")
    assert not (bfs_dir / "BFS.py").exists()


@pytest.mark.unit
def test_ui_launcher_falls_back_to_the_wrapper_and_says_so_when_the_entrypoint_is_missing(tmp_path):
    bfs_dir = tmp_path / "BFS"
    (bfs_dir / ".venv" / "bin").mkdir(parents=True)
    installer = _installer()
    with patch.object(inst_mod, "IS_WINDOWS", False):
        installer._create_linux_launchers(bfs_dir)

    assert f'streamlit run "{bfs_dir / "BFS.py"}"' in (bfs_dir / "bfs2-ui.sh").read_text(encoding="utf-8")
    assert "from bfs2.ui.streamlit_app.app import main" in (bfs_dir / "BFS.py").read_text(encoding="utf-8")
    assert any("unthemed" in str(call) for call in installer.log.call_args_list)
