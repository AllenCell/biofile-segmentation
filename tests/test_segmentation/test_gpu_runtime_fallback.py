"""Issue #235: GPU runtime errors must fall back to CPU, not abort segmentation.

A CuPy *runtime* error (e.g. RuntimeError "Failed to auto-detect CUDA root
directory") was escaping two GPU fast-paths in ``orchestrator.py``:
``upsample_masks`` (only caught ``ImportError``) and
``compute_overlap_matrix_gpu`` (no try/except around the GPU work at all).
These tests force the GPU path to be taken, make the GPU work raise a
RuntimeError, and assert each function returns the correct CPU result.
"""

import sys
import types

import numpy as np
import pytest


def _make_exploding_cupy() -> types.ModuleType:
    """Return a fake ``cupy`` module whose ``asarray`` raises a RuntimeError."""

    fake_cp = types.ModuleType("cupy")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("Failed to auto-detect CUDA root directory")

    fake_cp.asarray = _boom
    return fake_cp


@pytest.mark.unit
def test_upsample_masks_gpu_runtime_error_falls_back_to_cpu(monkeypatch):
    """Issue #235: upsample_masks recovers on a CuPy RuntimeError via CPU path."""
    from bfs2.segmentation import orchestrator

    monkeypatch.setattr("bfs2.utils.xp.HAS_CUPY", True, raising=False)
    monkeypatch.setitem(sys.modules, "cupy", _make_exploding_cupy())

    masks = np.array([[[1, 2], [3, 4]]], dtype=np.int32)  # shape (1, 2, 2)
    target_shape = (2, 4, 4)

    result = orchestrator.upsample_masks(masks, target_shape=target_shape, factor=2)

    expected = np.repeat(np.repeat(np.repeat(masks, 2, axis=0), 2, axis=1), 2, axis=2)
    expected = expected[: target_shape[0], : target_shape[1], : target_shape[2]]

    np.testing.assert_array_equal(result, expected)


@pytest.mark.unit
def test_compute_overlap_matrix_gpu_runtime_error_falls_back_to_cpu(monkeypatch):
    """Issue #235: compute_overlap_matrix_gpu recovers on a CuPy RuntimeError."""
    from bfs2.segmentation import orchestrator

    monkeypatch.setattr("bfs2.utils.xp.HAS_CUPY", True, raising=False)
    monkeypatch.setitem(sys.modules, "cupy", _make_exploding_cupy())

    nuclei = np.array([[[1, 1], [2, 0]]], dtype=np.int32)
    cyto = np.array([[[1, 1], [1, 0]]], dtype=np.int32)

    overlap_counts, nuc_sizes, cyto_sizes = orchestrator.compute_overlap_matrix_gpu(nuclei, cyto, use_gpu=True)

    # Compare against the pure-CPU path (use_gpu=False) for ground truth.
    exp_overlap, exp_nuc, exp_cyto = orchestrator.compute_overlap_matrix_gpu(nuclei, cyto, use_gpu=False)

    assert overlap_counts == exp_overlap
    assert nuc_sizes == exp_nuc
    assert cyto_sizes == exp_cyto
    # Sanity on the actual values: nuc 1 fully overlaps cyto 1 (2 voxels),
    # nuc 2 overlaps cyto 1 once.
    assert overlap_counts == {(1, 1): 2, (2, 1): 1}
    assert nuc_sizes == {1: 2, 2: 1}
    assert cyto_sizes == {1: 3}
