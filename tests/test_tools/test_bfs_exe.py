"""Tests for scripts/_bfs_exe.py — resolving the ``bfs`` CLI for the shell-out scripts.

A bare ``bfs`` only works when the venv's Scripts/bin dir is on PATH. The batch wrappers
are inconsistent about that (3_ and 5_ prepend it, 4_train_labelfree does not) and a
direct ``python scripts/<x>.py`` never does, so ``labelfree_train.py`` died with
FileNotFoundError before reaching training. Resolving against the running interpreter
works in every case.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

# Restore sys.path straight after the import: scripts/ holds bare module names that can
# shadow same-named modules for every test collected afterwards.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent.parent / "scripts")
sys.path.insert(0, _SCRIPTS_DIR)
try:
    import _bfs_exe  # noqa: E402
finally:
    sys.path.remove(_SCRIPTS_DIR)

pytestmark = pytest.mark.unit


def _make_runnable(path: Path) -> Path:
    """Create an executable stub. bfs_executable() requires X_OK, not mere existence."""
    path.write_text("")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_resolve_bfs_argv_resolves_bare_bfs(tmp_path, monkeypatch):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    exe = _make_runnable(scripts / "bfs.exe")
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(scripts / "python.exe"))

    assert _bfs_exe.resolve_bfs_argv(["bfs", "batch", "x"]) == [str(exe), "batch", "x"]


def test_resolve_bfs_argv_passes_other_argv_through(tmp_path, monkeypatch):
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(tmp_path / "python"))
    assert _bfs_exe.resolve_bfs_argv(["python", "-V"]) == ["python", "-V"]


def test_resolve_bfs_argv_handles_empty_argv():
    assert _bfs_exe.resolve_bfs_argv([]) == []


def test_bfs_executable_finds_the_extensionless_name(tmp_path, monkeypatch):
    """Only `bfs` present — the .exe candidate must not shadow it."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = _make_runnable(bindir / "bfs")
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(bindir / "python"))

    assert _bfs_exe.bfs_executable() == str(exe)


def test_bfs_executable_prefers_the_exe_when_both_exist(tmp_path, monkeypatch):
    """Documents the probe order rather than assuming it: bfs.exe is tried first."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    win = _make_runnable(bindir / "bfs.exe")
    _make_runnable(bindir / "bfs")
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(bindir / "python"))

    assert _bfs_exe.bfs_executable() == str(win)


def test_bfs_executable_skips_a_candidate_that_is_a_directory(tmp_path, monkeypatch):
    """exists() accepted a directory named bfs.exe and returned it, shadowing the real
    `bfs` beside it and the PATH fallback behind it."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "bfs.exe").mkdir()
    real = _make_runnable(bindir / "bfs")
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(bindir / "python"))

    assert _bfs_exe.bfs_executable() == str(real)


@pytest.mark.skipif(os.name == "nt", reason="the X_OK bit is not meaningful on Windows")
def test_bfs_executable_skips_a_non_executable_candidate(tmp_path, monkeypatch):
    """A present-but-unrunnable file must fall through to the PATH fallback."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    dud = bindir / "bfs"
    dud.write_text("")
    dud.chmod(0o644)
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(bindir / "python"))

    assert _bfs_exe.bfs_executable() == "bfs"


def test_bfs_executable_falls_back_to_bare_name(tmp_path, monkeypatch):
    monkeypatch.setattr(_bfs_exe.sys, "executable", str(tmp_path / "nope" / "python.exe"))
    assert _bfs_exe.bfs_executable() == "bfs"  # nothing alongside -> PATH lookup


def test_labelfree_train_executes_through_the_resolver():
    """The two exec sites in labelfree_train.py must not hand a bare "bfs" to
    subprocess — that is the FileNotFoundError bat 4 hit."""
    import ast

    source = (Path(__file__).resolve().parent.parent.parent / "scripts" / "labelfree_train.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    exec_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"run", "Popen"}
        and getattr(node.func.value, "id", "") == "subprocess"
    ]
    assert exec_calls, "expected labelfree_train to shell out"
    for call in exec_calls:
        assert call.args, "subprocess call must pass an argv"
        assert "resolve_bfs_argv" in ast.unparse(call.args[0])
