"""Tests for the CuPy kernel-cache bootstrap in ``bfs2/__init__.py``.

The bootstrap exists to dodge ``PermissionError`` on Windows installer
deployments where ``~/.cupy/kernel_cache`` is not writable, which otherwise
makes every Zernike (and other JIT-compiled) measurement silently produce
no features. See bfs2/__init__.py::_ensure_cupy_cache_dir.
"""

from __future__ import annotations

import logging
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
    """A pre-set CUPY_CACHE_DIR that's writable is honored (and eagerly created)."""
    user_choice = tmp_path / "my_kernels"
    monkeypatch.setenv("CUPY_CACHE_DIR", str(user_choice))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "elsewhere")

    _ensure_cupy_cache_dir()

    assert os.environ["CUPY_CACHE_DIR"] == str(user_choice)
    # We mkdir as part of validating the pre-set value — same call CuPy itself
    # would make at first kernel compile, just eager so an unusable path surfaces
    # at import time instead of inside JIT-compiled GPU code.
    assert user_choice.exists()


@pytest.mark.unit
def test_ensure_cupy_cache_dir_overrides_unusable_pre_set_value(monkeypatch, tmp_path, caplog):
    """A pre-set CUPY_CACHE_DIR that can't be mkdir'd is replaced with a fallback.

    Reproduces the Windows installer regression where a launcher script sets
    CUPY_CACHE_DIR to the literal string ``$env:USERPROFILE`` (PowerShell
    variable syntax used in a CMD ``set`` command, so unexpanded). Honoring
    that value caused CuPy to explode at first JIT compile with WinError 267,
    breaking GPU ROI detection and producing garbage from gpu_max_projection.

    Also asserts the override emits a warning naming the bad value so
    operators can grep their launcher scripts for the offending `set` command.
    """
    monkeypatch.setenv("CUPY_CACHE_DIR", "$env:USERPROFILE")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    real_mkdir = Path.mkdir

    def _mkdir(self: Path, *args, **kwargs):
        if str(self) == "$env:USERPROFILE":
            raise OSError(267, "The directory name is invalid", "$env:USERPROFILE")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _mkdir)

    with caplog.at_level(logging.WARNING, logger="bfs2"):
        _ensure_cupy_cache_dir()

    assigned = os.environ.get("CUPY_CACHE_DIR")
    assert assigned == str(tmp_path / ".cache" / "bfs2" / "cupy_kernels")
    assert Path(assigned).exists()
    assert "not a usable directory; overriding with fallback" in caplog.text
    assert "$env:USERPROFILE" in caplog.text
    assert "Underlying error:" in caplog.text
    assert "The directory name is invalid" in caplog.text


@pytest.mark.unit
def test_ensure_cupy_cache_dir_swallows_oserror(monkeypatch):
    """If every candidate mkdir fails, the bootstrap leaves CUPY_CACHE_DIR unset and does not raise."""
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: Path("/this/path/does/not/exist"))

    def _raise(*_args, **_kwargs):
        raise OSError("simulated read-only filesystem")

    monkeypatch.setattr(Path, "mkdir", _raise)

    _ensure_cupy_cache_dir()  # must not raise

    assert "CUPY_CACHE_DIR" not in os.environ


@pytest.mark.unit
def test_ensure_cupy_cache_dir_swallows_runtime_error(monkeypatch, tmp_path):
    """If Path.home() fails to resolve $HOME, the bootstrap must not raise.

    Path.home() raises RuntimeError when the home directory can't be determined.
    Because the bootstrap runs at import time, an uncaught RuntimeError would
    prevent ``import bfs2`` entirely — strictly worse than the PermissionError
    we're trying to dodge. The bootstrap should still fall back to a tempdir
    so CuPy gets a usable cache.
    """
    import tempfile

    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)

    def _raise() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", _raise)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    _ensure_cupy_cache_dir()  # must not raise

    assigned = os.environ.get("CUPY_CACHE_DIR")
    assert assigned == str(tmp_path / "bfs2" / "cupy_kernels")
    assert Path(assigned).exists()


@pytest.mark.unit
def test_ensure_cupy_cache_dir_falls_back_to_tempdir_on_invalid_home(monkeypatch, tmp_path):
    """If Path.home() returns an unusable path, the bootstrap falls back to tempdir.

    On Windows we have seen USERPROFILE somehow set to the literal
    ``$env:USERPROFILE`` (an unexpanded PowerShell variable). Path.home()
    returns that path without raising, but mkdir on it fails with
    ``WinError 267: The directory name is invalid``. Without the fallback,
    CUPY_CACHE_DIR stays unset and CuPy's own default
    (``~/.cupy/kernel_cache``) hits the exact same broken USERPROFILE,
    raising the error at first JIT compile inside whatever GPU code runs
    first (e.g. _compute_robust_threshold_cp).
    """
    import tempfile

    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    bad_home = Path("$env:USERPROFILE")
    monkeypatch.setattr(Path, "home", lambda: bad_home)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    real_mkdir = Path.mkdir

    def _mkdir(self: Path, *args, **kwargs):
        # Simulate WinError 267 only for paths under the broken home.
        if str(self).startswith(str(bad_home)):
            raise OSError(267, "The directory name is invalid", str(bad_home))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _mkdir)

    _ensure_cupy_cache_dir()  # must not raise

    assigned = os.environ.get("CUPY_CACHE_DIR")
    assert assigned == str(tmp_path / "bfs2" / "cupy_kernels")
    assert Path(assigned).exists()
