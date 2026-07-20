"""Tests for scripts/_winpy.py — external-Python re-exec helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import _winpy  # noqa: E402

pytestmark = pytest.mark.unit


def test_is_windows_python_detects_exe_and_drive():
    assert _winpy.is_windows_python(r"C:\dev\BFS\.venv\Scripts\python.exe")
    assert _winpy.is_windows_python("/mnt/c/dev/BFS/.venv/Scripts/python.exe")
    assert not _winpy.is_windows_python("/usr/bin/python3")


def test_resolve_external_python_override_and_env(monkeypatch):
    monkeypatch.delenv("BFS_WIN_PYTHON", raising=False)
    assert _winpy.resolve_external_python("/x/py") == "/x/py"
    assert _winpy.resolve_external_python("") == ""
    monkeypatch.setenv("BFS_WIN_PYTHON", "/win/py.exe")
    assert _winpy.resolve_external_python("") == "/win/py.exe"
    assert _winpy.resolve_external_python("/override") == "/override"  # override wins


def test_to_win_path_leaves_non_paths_unchanged():
    assert _winpy.to_win_path("translation") == "translation"
    assert _winpy.to_win_path("488,640") == "488,640"
    assert _winpy.to_win_path("") == ""


def test_maybe_reexec_noop_without_config(monkeypatch):
    monkeypatch.delenv("BFS_WIN_PYTHON", raising=False)
    # no external python configured -> returns without exec'ing
    _winpy.maybe_reexec(__file__, "")


def test_maybe_reexec_noop_when_target_is_self(monkeypatch):
    monkeypatch.delenv("BFS_WIN_PYTHON", raising=False)
    # target == current interpreter -> no re-exec
    _winpy.maybe_reexec(__file__, sys.executable)
