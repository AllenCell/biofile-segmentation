"""GPU halves of test_tracking_object_scaling: the blocked device steps equal the whole-frame ones bit for bit.

Skipped without a usable CUDA device (CI has none).
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

try:
    _HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:  # pragma: no cover - no driver or no device
    _HAS_DEVICE = False

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _HAS_DEVICE, reason="needs a CUDA device")]


def _frames(seed: int, shape=(6, 64, 80)):
    from bfs2.tracking.sparse_labels import SparseLabels

    rng = np.random.default_rng(seed)
    a = rng.integers(0, 40, size=shape).astype(np.uint32) * (rng.random(shape) < 0.5)
    b = np.roll(a, 3, axis=2) * (rng.random(shape) < 0.7)
    b[b > 0] += 70_000
    return SparseLabels.from_dense(a), SparseLabels.from_dense(b.astype(np.uint32))


@pytest.mark.parametrize("block", [1, 997, 10**9])
def test_blocked_pair_counts_on_the_device_equal_the_host(block):
    from bfs2.tracking.sparse_labels import blocked_label_counts, blocked_pair_counts
    from bfs2.utils.xp import to_device_pinned

    for seed in range(3):
        prev, curr = _frames(seed)
        host = blocked_pair_counts(prev, curr, np)
        dev = blocked_pair_counts(prev, curr, cp, to_device_pinned, block=block)
        for h, d in zip(host, dev, strict=True):
            np.testing.assert_array_equal(h, cp.asnumpy(d))
        np.testing.assert_array_equal(
            blocked_label_counts(curr.labels, np), cp.asnumpy(blocked_label_counts(curr.labels, cp, block=block))
        )


@pytest.mark.parametrize("block", [1, 4096, None])
def test_label_sums_on_the_device_equal_the_host(monkeypatch, block):
    from bfs2.tracking import nucleus_tracker

    prev, _ = _frames(7)
    values = np.random.default_rng(1).integers(0, 65535, size=prev.idx.size).astype(np.uint16)
    m = int(prev.labels.max())
    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    host = nucleus_tracker._label_sums(prev.idx, prev.labels, values, prev.shape, m)
    monkeypatch.setattr(nucleus_tracker, "USE_GPU", True)
    dev = nucleus_tracker._label_sums(prev.idx, prev.labels, values, prev.shape, m, block=block)
    for h, d in zip(host, dev, strict=True):
        for x, y in zip(h, d, strict=True) if isinstance(h, tuple) else ((h, d),):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)


def test_footprint_correlations_blocked_on_the_device_equal_the_host():
    from bfs2.tracking.mitosis_detection import footprint_correlations_from_values, footprint_correlations_on_device
    from bfs2.utils.xp import to_device_pinned

    prev, _ = _frames(4)
    rng = np.random.default_rng(9)
    a = rng.integers(0, 4000, size=prev.labels.size).astype(np.uint16)
    b = (a // 2 + rng.integers(0, 900, size=a.size)).astype(np.uint16)
    host = footprint_correlations_from_values(prev, a, b)
    assert footprint_correlations_on_device(prev.labels, a, b, cp, upload=to_device_pinned, block=333) == host


@pytest.mark.parametrize("rows_per_block", [1, 7, 10_000])
def test_rescue_distances_by_blocks_on_the_device_equal_the_dense_device_matrix(monkeypatch, rows_per_block):
    from bfs2.tracking import cost_functions

    rng = np.random.default_rng(5)
    prev = (rng.normal(0, 50, size=(301, 3))).tolist()
    curr = (rng.normal(0, 50, size=(257, 3))).tolist()
    monkeypatch.setattr(cost_functions, "RESCUE_CHUNK_PAIRS", rows_per_block * len(curr))
    row_arg, row_min, col_arg = cost_functions._nearest_both_ways(prev, curr, 2.5, cp)
    p, c = cp.asarray(prev, dtype=cp.float32), cp.asarray(curr, dtype=cp.float32)
    diffs = p[:, None, :] - c[None, :, :]
    diffs[:, :, 0] *= 2.5
    dense = cp.asnumpy(cp.sqrt(cp.sum(diffs * diffs, axis=2)))  # the previous whole-matrix device computation
    np.testing.assert_array_equal(row_arg, np.argmin(dense, axis=1))
    np.testing.assert_array_equal(row_min, dense[np.arange(len(prev)), np.argmin(dense, axis=1)])
    np.testing.assert_array_equal(col_arg, np.argmin(dense, axis=0))
