"""Tests for ``bfs2.utils.cublas_warmup``: warm PyTorch's cuBLAS before CuPy is imported."""

from __future__ import annotations

import importlib
import subprocess
import sys
import threading
import types

import pytest

from bfs2.utils import cublas_warmup

_GUARD = "_bfs2_cublas_warmed"


@pytest.fixture(autouse=True)
def _clear_warmup_flag():
    """The guard lives on ``sys`` and outlives a module execution, by design."""
    had = hasattr(sys, _GUARD)
    previous = getattr(sys, _GUARD, None)
    if had:
        delattr(sys, _GUARD)
    yield
    if hasattr(sys, _GUARD):
        delattr(sys, _GUARD)
    if had:
        setattr(sys, _GUARD, previous)


def _fake_torch(monkeypatch, *, available: bool = True, device_count: int = 2) -> list[str]:
    calls: list[str] = []
    cuda = types.SimpleNamespace(
        is_available=lambda: (calls.append("is_available"), available)[1],
        device_count=lambda: device_count,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return calls


@pytest.fixture
def warmed_devices(monkeypatch):
    """Record the devices the per-device warmup is asked to warm."""
    trainer = pytest.importorskip("bfs2.training.trainer")
    devices: list[int] = []
    monkeypatch.setattr(trainer, "warmup_cublas_before_cupy", lambda device, use_gpu=True: devices.append(device))
    return devices


@pytest.mark.unit
def test_warmup_cublas_before_cupy_import_every_visible_gpu_warmed(monkeypatch, warmed_devices):
    """Test that every visible GPU is warmed, not only device 0."""
    _fake_torch(monkeypatch, device_count=2)

    cublas_warmup.warmup_cublas_before_cupy_import()

    assert warmed_devices == [0, 1]


@pytest.mark.unit
def test_warmup_cublas_before_cupy_import_repeated_calls_warm_once(monkeypatch, warmed_devices):
    """Test that Streamlit reruns 2..N skip the warmup entirely.

    Streamlit re-executes the entry script on every widget interaction; an unguarded
    warmup fired on every GPU every time (observed live: 10 rounds in one process).
    """
    _fake_torch(monkeypatch, device_count=1)

    for _ in range(5):
        cublas_warmup.warmup_cublas_before_cupy_import()

    assert warmed_devices == [0]


@pytest.mark.unit
def test_warmup_cublas_before_cupy_import_concurrent_caller_waits_for_first(monkeypatch):
    """Test that a second Streamlit session blocks until the first session's warmup finishes.

    Each session runs the entry script on its own thread; returning early would let the
    second session's app import bring in CuPy while the first is still warming.
    """
    trainer = pytest.importorskip("bfs2.training.trainer")
    _fake_torch(monkeypatch, device_count=1)
    started, release = threading.Event(), threading.Event()
    events: list[str] = []

    def _slow_warm(device, use_gpu=True):
        started.set()
        release.wait(5)
        events.append("first warm done")

    monkeypatch.setattr(trainer, "warmup_cublas_before_cupy", _slow_warm)

    def _session():
        cublas_warmup.warmup_cublas_before_cupy_import()
        events.append("second returned")

    first = threading.Thread(target=cublas_warmup.warmup_cublas_before_cupy_import)
    first.start()
    assert started.wait(5)
    second = threading.Thread(target=_session)
    second.start()
    second.join(0.2)
    assert second.is_alive(), "second caller returned while the first warmup was still running"

    release.set()
    first.join(5)
    second.join(5)
    assert events == ["first warm done", "second returned"]


@pytest.mark.unit
def test_warmup_cublas_before_cupy_import_module_reload_keeps_guard(monkeypatch):
    """Test that re-executing the module cannot re-arm the warmup (guard is on ``sys``)."""
    calls = _fake_torch(monkeypatch, available=False)

    cublas_warmup.warmup_cublas_before_cupy_import()
    importlib.reload(cublas_warmup).warmup_cublas_before_cupy_import()

    assert calls == ["is_available"]
    assert getattr(sys, _GUARD) is True


@pytest.mark.unit
def test_warmup_cublas_before_cupy_import_torch_failure_not_retried(monkeypatch):
    """Test that a GPU that always raises is probed once, and the error does not propagate."""
    probes: list[str] = []

    def _raise():
        probes.append("probed")
        raise RuntimeError("driver went away")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=_raise)))

    cublas_warmup.warmup_cublas_before_cupy_import()
    cublas_warmup.warmup_cublas_before_cupy_import()

    assert probes == ["probed"]


@pytest.mark.unit
def test_cublas_warmup_modules_import_without_cupy():
    """Test that the warmup and the module it calls never import CuPy.

    Their whole job is to run before the first CuPy import; ``bfs2.utils.gpu_scheduler``
    imports CuPy, so a convenient import from there would silently undo the fix.
    """
    pytest.importorskip("bfs2.training.trainer")
    code = (
        "import sys\n"
        "class _NoCupy:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'cupy':\n"
        "            raise SystemExit('cupy imported by ' + name)\n"
        "sys.meta_path.insert(0, _NoCupy())\n"
        "import bfs2.utils.cublas_warmup\n"
        "import bfs2.training.trainer\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stderr[-2000:]
