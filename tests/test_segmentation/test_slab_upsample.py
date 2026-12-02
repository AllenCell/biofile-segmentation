"""seg_memfix upsample: the label upsample to full resolution in z-slabs, bit for bit the whole-volume result.

The whole-volume GPU path asks CuPy for the entire full-resolution mask (plus its z/y repeats) at once, so a large
volume fails over to the CPU (segscale s1_ds2 xy32: "Out of memory allocating 44,190,282,240 bytes"). The slabbed
path holds one z-slab sized from the free device memory. A fake CuPy with an allocation cap shows the difference
without a GPU; the real-GPU test does the same with a CuPy pool limit.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import bfs2.segmentation.orchestrator as orch
from bfs2.utils import xp


def _reference(masks, target_shape, factor):
    """upsample_masks' CPU fallback as it was: the whole-volume repeat chain, cropped."""
    up = np.repeat(np.repeat(np.repeat(masks, factor, axis=0), factor, axis=1), factor, axis=2)
    return up[: target_shape[0], : target_shape[1], : target_shape[2]]


def _same(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _labels(shape, dtype=np.uint16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, np.iinfo(dtype).max if dtype != np.uint32 else 2**20, shape).astype(dtype)


_CASES = [  # (source shape, factor, target shape)
    ((5, 7, 9), 2, (10, 14, 18)),  # exact multiples
    ((5, 7, 9), 2, (9, 13, 17)),  # odd target: the last plane/row/column of each axis cropped
    ((4, 6, 5), 3, (11, 16, 13)),  # factor 3, uneven crops
    ((3, 4, 4), 4, (12, 16, 16)),
    ((6, 5, 7), 2, (13, 11, 15)),  # target beyond source*factor: the result stops at source*factor
    ((1, 9, 8), 2, (1, 17, 16)),  # one plane
]


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
@pytest.mark.parametrize("src,factor,target", _CASES)
def test_upsample_into_equals_the_whole_volume_repeat_for_every_slab_size(src, factor, target, dtype):
    masks = _labels(src, dtype)
    want = _reference(masks, target, factor)
    for slab in (factor, 2 * factor, 3 * factor, 100 * factor):
        got = orch._upsample_into(np, masks, target, factor, slab, np.asarray)
        assert _same(got, want), (src, factor, target, slab)


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "upsample"])
@pytest.mark.parametrize("src,factor,target", _CASES)
def test_upsample_masks_cpu_path_is_unchanged_by_the_token(monkeypatch, memfix, src, factor, target):
    monkeypatch.setattr(xp, "HAS_CUPY", False)
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    masks = _labels(src)
    assert _same(orch.upsample_masks(masks, target, factor), _reference(masks, target, factor))


class _FakeCupy:
    """numpy behind CuPy's names, refusing any single array above ``cap`` bytes like a full device would."""

    class OutOfMemoryError(MemoryError):
        pass

    def __init__(self, cap: int):
        self.cap, self.largest, self.arrays = cap, 0, 0
        pool = SimpleNamespace(
            free_bytes=lambda: 0, used_bytes=lambda: 0, get_limit=lambda: 0, free_all_blocks=lambda: None
        )
        self.get_default_memory_pool = lambda: pool
        self.cuda = SimpleNamespace(Device=lambda *a: SimpleNamespace(mem_info=(cap, 4 * cap)))

    def _check(self, a):
        self.arrays += 1
        self.largest = max(self.largest, a.nbytes)
        if a.nbytes > self.cap:
            raise self.OutOfMemoryError(f"Out of memory allocating {a.nbytes:,} bytes")
        return a

    def asarray(self, a):
        return self._check(np.array(a))

    def repeat(self, a, repeats, axis):
        return self._check(np.repeat(a, repeats, axis=axis))

    @staticmethod
    def asnumpy(a):
        return np.ascontiguousarray(a)


@pytest.mark.unit
def test_slabbed_gpu_upsample_stays_on_the_gpu_when_the_whole_output_does_not_fit(monkeypatch, caplog):
    """The whole-volume path needs the full output on the device and falls back to the CPU; the slabbed path
    holds one slab (well under the cap) and returns the same array from the GPU."""
    masks = _labels((24, 30, 34))
    target = (47, 59, 67)
    out_bytes = int(np.prod(target)) * masks.dtype.itemsize
    fake = _FakeCupy(cap=out_bytes // 2)  # the one-shot y-repeat (4x the source) does not fit; 2-plane slabs do
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(xp, "HAS_CUPY", True)
    monkeypatch.setenv("BFS_SEG_MEMFIX", "upsample")
    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.orchestrator"):
        got = orch.upsample_masks(masks, target, 2)
    assert "GPU upsample failed" not in caplog.text, "the slabbed path must not need the CPU fallback"
    assert "on the GPU in" in caplog.text and fake.largest <= fake.cap
    assert _same(got, _reference(masks, target, 2))


@pytest.mark.unit
def test_whole_volume_gpu_upsample_falls_back_under_the_same_cap(monkeypatch, caplog):
    """Contrast (token off, the current code): the one-shot allocation exceeds the cap -> CPU fallback."""
    masks = _labels((24, 30, 34))
    target = (47, 59, 67)
    fake = _FakeCupy(cap=int(np.prod(target)) * masks.dtype.itemsize // 2)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(xp, "HAS_CUPY", True)
    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.orchestrator"):
        got = orch.upsample_masks(masks, target, 2)
    assert "GPU upsample failed" in caplog.text and "Out of memory allocating" in caplog.text
    assert _same(got, _reference(masks, target, 2))


@pytest.mark.unit
def test_slabbed_gpu_upsample_falls_back_to_the_cpu_when_no_slab_fits(monkeypatch, caplog):
    masks = _labels((6, 30, 34))
    fake = _FakeCupy(cap=1000)  # not even one 2-plane slab
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(xp, "HAS_CUPY", True)
    monkeypatch.setenv("BFS_SEG_MEMFIX", "upsample")
    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.orchestrator"):
        got = orch.upsample_masks(masks, (12, 60, 68), 2)
    assert "cannot hold 2 output planes" in caplog.text and "slab-wise on the CPU" in caplog.text
    assert _same(got, _reference(masks, (12, 60, 68), 2))


@pytest.mark.gpu
@pytest.mark.parametrize("memfix,on_gpu", [("upsample", True), ("", False)])
def test_slabbed_gpu_upsample_under_a_real_cupy_pool_limit(monkeypatch, caplog, memfix, on_gpu):
    """A real CuPy pool limit below the whole output: slabbed stays on the GPU, whole-volume falls back."""
    cp = pytest.importorskip("cupy")
    if not xp.HAS_CUPY:
        pytest.skip("no CUDA device")
    masks = _labels((60, 300, 320))
    target = (119, 599, 639)
    pool = cp.get_default_memory_pool()
    old = pool.get_limit()
    pool.free_all_blocks()
    pool.set_limit(size=int(np.prod(target)) * 2 // 2)  # half the full uint16 output
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    try:
        with caplog.at_level(logging.INFO, logger="bfs2.segmentation.orchestrator"):
            got = orch.upsample_masks(masks, target, 2)
    finally:
        pool.free_all_blocks()
        pool.set_limit(size=old)
    assert ("GPU upsample failed" not in caplog.text) is on_gpu
    assert _same(got, _reference(masks, target, 2))
