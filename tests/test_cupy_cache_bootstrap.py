"""Tests for the CuPy kernel-cache bootstrap in ``bfs2/__init__.py``.

The bootstrap exists to dodge ``PermissionError`` on Windows installer
deployments where ``~/.cupy/kernel_cache`` is not writable, which otherwise
makes every Zernike (and other JIT-compiled) measurement silently produce
no features. See bfs2/__init__.py::_ensure_cupy_cache_dir.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bfs2 import _ensure_cupy_cache_dir


@pytest.mark.unit
def test_ensure_cupy_cache_dir_sets_writable_path(monkeypatch, tmp_path):
    """Bootstrap sets CUPY_CACHE_DIR to a created, writable directory."""
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    _ensure_cupy_cache_dir()

    assigned = os.environ.get("CUPY_CACHE_DIR")
    assert assigned is not None
    cache_dir = Path(assigned)
    assert cache_dir.exists()
    assert cache_dir == tmp_path / ".cache" / "bfs2" / "cupy_kernels"
    probe = cache_dir / "probe"
    probe.write_text("ok")
    assert probe.read_text() == "ok"


@pytest.mark.unit
def test_ensure_cupy_cache_dir_respects_user_override(monkeypatch, tmp_path):
    """A pre-set CUPY_CACHE_DIR is not overwritten."""
    user_choice = tmp_path / "my_kernels"
    monkeypatch.setenv("CUPY_CACHE_DIR", str(user_choice))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "elsewhere")

    _ensure_cupy_cache_dir()

    assert os.environ["CUPY_CACHE_DIR"] == str(user_choice)
    # Bootstrap must not silently create the user's chosen path either —
    # that's CuPy's job at first kernel compile.
    assert not user_choice.exists()


@pytest.mark.unit
def test_ensure_cupy_cache_dir_swallows_oserror(monkeypatch):
    """If mkdir fails, the bootstrap leaves CUPY_CACHE_DIR unset and does not raise."""
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: Path("/this/path/does/not/exist"))

    def _raise(*_args, **_kwargs):
        raise OSError("simulated read-only filesystem")

    monkeypatch.setattr(Path, "mkdir", _raise)

    _ensure_cupy_cache_dir()  # must not raise

    assert "CUPY_CACHE_DIR" not in os.environ


@pytest.mark.unit
def test_ensure_cupy_cache_dir_swallows_runtime_error(monkeypatch):
    """If Path.home() fails to resolve $HOME, the bootstrap must not raise.

    Path.home() raises RuntimeError when the home directory can't be determined.
    Because the bootstrap runs at import time, an uncaught RuntimeError would
    prevent ``import bfs2`` entirely — strictly worse than the PermissionError
    we're trying to dodge.
    """
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)

    def _raise() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", _raise)

    _ensure_cupy_cache_dir()  # must not raise

    assert "CUPY_CACHE_DIR" not in os.environ
