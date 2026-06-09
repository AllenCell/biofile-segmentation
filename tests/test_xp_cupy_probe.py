"""Unit tests for the CuPy runtime probe in bfs2.utils.xp.

Covers the CPU-fallback path for AllenCell issue #236: cupy imports fine on a
Windows machine without the standalone CUDA runtime wheels, but the first kernel
launch raises "Failed to auto-detect CUDA root directory". The probe forces that
failure up front so the process degrades to CPU instead of crashing mid-run.
"""

from types import SimpleNamespace

import pytest

from bfs2.utils.xp import _probe_cupy_runtime


@pytest.mark.unit
def test_probe_cupy_runtime_returns_exception_when_kernel_launch_fails():
    """Probe returns the raised exception when the cheap GPU op fails (#236)."""
    boom = RuntimeError("Failed to auto-detect CUDA root directory")

    def _raise(_arg):
        raise boom

    fake_cp = SimpleNamespace(asarray=_raise)

    result = _probe_cupy_runtime(fake_cp)

    assert result is boom


@pytest.mark.unit
def test_probe_cupy_runtime_returns_none_when_kernel_launch_succeeds():
    """Probe returns None when the cheap GPU op succeeds (#236)."""

    class _FakeArray:
        def sum(self):
            return 1

    fake_cp = SimpleNamespace(asarray=lambda _arg: _FakeArray())

    assert _probe_cupy_runtime(fake_cp) is None
