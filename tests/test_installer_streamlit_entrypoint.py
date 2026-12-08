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


@pytest.mark.unit
def test_ui_fallback_wrapper_warms_cublas_before_importing_the_app(tmp_path):
    """The wrapper is a Streamlit entry script too: the app import pulls in CuPy, so it must warm first."""
    import ast

    bfs_dir = tmp_path / "BFS"
    (bfs_dir / ".venv" / "bin").mkdir(parents=True)
    with patch.object(inst_mod, "IS_WINDOWS", False):
        _installer()._create_linux_launchers(bfs_dir)

    tree = ast.parse((bfs_dir / "BFS.py").read_text(encoding="utf-8"))
    warm = next(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "warmup_cublas_before_cupy_import"
    )
    app_import = next(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "bfs2.ui.streamlit_app.app"
    )
    assert warm < app_import


@pytest.mark.unit
def test_every_ui_launcher_lets_the_gui_open_native_dialogs(tmp_path):
    """The generated launchers serve a browser on this machine, so the GUI may open the system's dialogs."""
    from bfs2.ui.streamlit_app.native_dialog import NATIVE_DIALOGS_ENV

    assert inst_mod._NATIVE_DIALOGS_ENV == NATIVE_DIALOGS_ENV
    bfs_dir = tmp_path / "BFS"
    _install_entrypoint(bfs_dir, "Lib")
    (bfs_dir / ".venv" / "Scripts").mkdir(parents=True)
    with patch.object(inst_mod, "IS_WINDOWS", True):
        _installer()._create_windows_launchers(bfs_dir)
    linux_dir = tmp_path / "linux" / "BFS"
    _install_entrypoint(linux_dir, "lib", "python3.13")
    with patch.object(inst_mod, "IS_WINDOWS", False):
        _installer()._create_linux_launchers(linux_dir)

    bat = (bfs_dir / "bfs2-ui.bat").read_text(encoding="utf-8").splitlines()
    ps1 = (bfs_dir / "bfs2-ui.ps1").read_text(encoding="utf-8").splitlines()
    sh = (linux_dir / "bfs2-ui.sh").read_text(encoding="utf-8").splitlines()
    assert f'set "{NATIVE_DIALOGS_ENV}=1"' in bat
    assert f'$env:{NATIVE_DIALOGS_ENV} = "1"' in ps1
    assert f"export {NATIVE_DIALOGS_ENV}=1" in sh
    # Set before Streamlit starts, which reads it in the server process.
    for lines in (bat, ps1, sh):
        flag = next(i for i, line in enumerate(lines) if NATIVE_DIALOGS_ENV in line)
        run = next(i for i, line in enumerate(lines) if "streamlit run" in line)
        assert flag < run
