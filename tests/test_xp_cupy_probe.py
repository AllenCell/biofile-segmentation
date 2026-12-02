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


@pytest.mark.unit
def test_to_device_pinned_blocks_until_the_staging_buffer_is_copied(monkeypatch):
    """The staging buffer is reused on the next call, so the copy out of it must be
    synchronous: CuPy copies from pinned memory asynchronously by default, and the
    next call's np.copyto would overwrite a transfer still in flight."""
    import numpy as np

    from bfs2.utils import xp

    calls = []

    def fake_asarray(host, **kwargs):
        calls.append(kwargs)
        return np.array(host)

    fake_cp = SimpleNamespace(
        asarray=fake_asarray,
        cuda=SimpleNamespace(alloc_pinned_memory=lambda n: bytearray(n)),
    )
    monkeypatch.setattr(xp, "get_array_module", lambda *_a, **_k: fake_cp)
    monkeypatch.setattr(xp, "_PINNED", __import__("threading").local())

    arr = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    out = xp.to_device_pinned(arr)

    assert np.array_equal(out, arr)
    assert calls == [{"blocking": True}]


@pytest.mark.unit
def test_to_device_pinned_bypasses_staging_above_the_size_cap(monkeypatch):
    """An input over PINNED_STAGING_MAX_BYTES must not allocate a pinned buffer."""
    import numpy as np

    from bfs2.utils import xp

    allocated = []
    fake_cp = SimpleNamespace(
        asarray=lambda host, **_kwargs: np.array(host),
        cuda=SimpleNamespace(alloc_pinned_memory=lambda n: allocated.append(n) or bytearray(n)),
    )
    monkeypatch.setattr(xp, "get_array_module", lambda *_a, **_k: fake_cp)
    monkeypatch.setattr(xp, "_PINNED", __import__("threading").local())
    monkeypatch.setattr(xp, "PINNED_STAGING_MAX_BYTES", 16, raising=False)

    arr = np.arange(24, dtype=np.uint16)
    assert np.array_equal(xp.to_device_pinned(arr), arr)
    assert allocated == []
    assert np.array_equal(xp.to_device_pinned(arr[:8]), arr[:8])
    assert allocated == [16]


@pytest.mark.unit
def test_to_device_pinned_keeps_headroom_for_inputs_that_grow_a_little(monkeypatch):
    """Page-locking costs 0.3-0.45 s a buffer; a frame's foreground grows ~1% a frame, and an
    exact-fit buffer was re-locked on nearly every frame of a lattice series."""
    import numpy as np

    from bfs2.utils import xp

    allocated = []
    fake_cp = SimpleNamespace(
        asarray=lambda host, **_kwargs: np.array(host),
        cuda=SimpleNamespace(alloc_pinned_memory=lambda n: allocated.append(n) or bytearray(n)),
    )
    monkeypatch.setattr(xp, "get_array_module", lambda *_a, **_k: fake_cp)
    monkeypatch.setattr(xp, "_PINNED", __import__("threading").local())

    for n in range(1000, 1400, 10):  # 1% growth per call, 40 calls
        arr = np.arange(n, dtype=np.int32)
        assert np.array_equal(xp.to_device_pinned(arr), arr)
    assert len(allocated) == 1 and allocated[0] >= 1400 * 4
