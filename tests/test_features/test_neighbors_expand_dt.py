"""Tests for the per-label-bbox distance-transform neighbor-detection path.

The DT path replaces the offset-shift loop that becomes prohibitive at large
'expand' distances (a 3D ball at distance=50 enumerates ~520K offsets and
costs many minutes per task). See
``bfs2/features/cp_measure_gpu/multimask/measureobjectneighbors.py``.

These tests inject ``numpy`` + ``scipy.ndimage`` as the array/ndimage backend
so they run on CPU; the production path uses ``cupy`` +
``cupyx.scipy.ndimage`` with identical semantics. Cross-checked against the
brute-force offset-shift implementation to confirm equivalence.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as scipy_ndi

from bfs2.features.cp_measure_gpu.multimask.measureobjectneighbors import (
    _EXPAND_DT_THRESHOLD,
    _compute_neighbors_expand_dt,
    _compute_neighbors_shift,
    _get_disk_offsets,
)


def _dt(labels1, labels2, distance, unique_labels1):
    return _compute_neighbors_expand_dt(
        labels1,
        labels2,
        distance,
        unique_labels1,
        xp=np,
        ndi=scipy_ndi,
        find_objects=scipy_ndi.find_objects,
    )


def _shift(labels1, labels2, distance, unique_labels1):
    """Reference impl: run the existing offset-shift method on numpy arrays.

    The shift path uses cupy primitives directly. For CPU comparison we
    monkey-patch ``cp`` to ``numpy`` in the module namespace so the calls
    transparently dispatch to numpy. We also force ``GPU_AVAILABLE = False``
    so ``_trim_memory_pool`` (which would try ``cp.get_default_memory_pool()``)
    becomes a no-op on environments where the real GPU flag is True.
    """
    import bfs2.features.cp_measure_gpu.multimask.measureobjectneighbors as mod

    saved_cp = getattr(mod, "cp", None)
    saved_gpu_available = mod.GPU_AVAILABLE
    mod.cp = np
    mod.GPU_AVAILABLE = False
    try:
        offsets = _get_disk_offsets(distance, labels1.ndim)
        return _compute_neighbors_shift(labels1, labels2, offsets, np.asarray(unique_labels1))
    finally:
        mod.GPU_AVAILABLE = saved_gpu_available
        if saved_cp is None:
            del mod.cp
        else:
            mod.cp = saved_cp


@pytest.mark.unit
def test_dt_matches_shift_two_cubes_3d():
    """Two well-separated cubes: DT and shift methods agree across distances."""
    vol = np.zeros((20, 60, 60), dtype=np.int32)
    vol[5:15, 10:20, 10:20] = 1
    vol[5:15, 30:40, 10:20] = 2  # closest-pixel distance: |19 - 30| = 11
    unique = np.array([1, 2], dtype=np.int32)

    for distance in (5, 10, 11, 20):
        ref = _shift(vol, vol, distance, unique)
        got = _dt(vol, vol, distance, unique)
        assert got["neighbor_count"].tolist() == ref["neighbor_count"].tolist(), (
            f"neighbor_count diverges at distance={distance}"
        )
        assert got["neighbor_labels"] == ref["neighbor_labels"], f"neighbor_labels diverges at distance={distance}"


@pytest.mark.unit
def test_dt_isolated_objects_have_no_neighbors():
    """Three far-apart cubes report zero neighbors regardless of distance up to gap."""
    vol = np.zeros((20, 100, 100), dtype=np.int32)
    vol[5:10, 5:10, 5:10] = 1
    vol[5:10, 5:10, 40:45] = 2
    vol[5:10, 5:10, 80:85] = 3
    unique = np.array([1, 2, 3], dtype=np.int32)

    result = _dt(vol, vol, 10, unique)

    assert result["neighbor_count"].tolist() == [0, 0, 0]
    assert result["neighbor_labels"] == ["", "", ""]


@pytest.mark.unit
def test_dt_percent_touching_zero_for_isolated_object():
    """Object far from any other label has percent_touching = 0."""
    vol = np.zeros((10, 50, 50), dtype=np.int32)
    vol[2:8, 2:8, 2:8] = 1
    vol[2:8, 2:8, 40:46] = 2
    unique = np.array([1, 2], dtype=np.int32)

    result = _dt(vol, vol, 3, unique)

    assert np.allclose(result["percent_touching"], [0.0, 0.0])


@pytest.mark.unit
def test_dt_percent_touching_nonzero_when_within_distance():
    """When a labels2 label sits within distance of a labels1 face, percent_touching > 0."""
    vol = np.zeros((10, 30, 30), dtype=np.int32)
    vol[2:8, 5:15, 5:15] = 1
    vol[2:8, 5:15, 16:25] = 2  # one-voxel gap on the x face
    unique = np.array([1, 2], dtype=np.int32)

    result = _dt(vol, vol, 3, unique)

    assert result["neighbor_count"].tolist() == [1, 1]
    assert result["percent_touching"][0] > 0.0
    assert result["percent_touching"][1] > 0.0


@pytest.mark.unit
def test_dt_handles_2d_input():
    """2D masks: DT and shift methods agree."""
    vol = np.zeros((50, 50), dtype=np.int32)
    vol[5:15, 5:15] = 1
    vol[5:15, 20:30] = 2  # closest-pixel distance: |14 - 20| = 6
    unique = np.array([1, 2], dtype=np.int32)

    for distance in (3, 6, 10):
        ref = _shift(vol, vol, distance, unique)
        got = _dt(vol, vol, distance, unique)
        assert got["neighbor_count"].tolist() == ref["neighbor_count"].tolist(), f"2D divergence at distance={distance}"


@pytest.mark.unit
def test_dt_threshold_constant_is_sane():
    """Guard the DT-dispatch threshold against accidental tuning.

    Picking a much larger threshold re-exposes the perf bug; picking 0/1
    dispatches tiny adjacency queries through the slower codepath unnecessarily.
    """
    assert 1 < _EXPAND_DT_THRESHOLD <= 10


@pytest.mark.unit
def test_dt_returns_expected_keys():
    """Return dict must match _compute_neighbors_shift so downstream code is happy."""
    vol = np.zeros((10, 20, 20), dtype=np.int32)
    vol[2:6, 2:6, 2:6] = 1
    vol[2:6, 2:6, 10:14] = 2
    unique = np.array([1, 2], dtype=np.int32)

    result = _dt(vol, vol, 5, unique)

    assert set(result) == {"neighbor_count", "percent_touching", "neighbor_labels"}
    assert result["neighbor_count"].dtype == np.int32
    assert isinstance(result["neighbor_labels"], list)
    assert len(result["neighbor_labels"]) == 2


@pytest.mark.unit
def test_dt_three_label_chain_matches_shift():
    """A→B→C chain where A and C are out of range but B touches both.

    Exercises the multi-neighbor case and non-contiguous label ids.
    """
    vol = np.zeros((10, 60, 30), dtype=np.int32)
    vol[2:8, 5:10, 5:25] = 1
    vol[2:8, 15:20, 5:25] = 3  # in the middle; label id 3 (skipping 2)
    vol[2:8, 25:30, 5:25] = 5
    unique = np.array([1, 3, 5], dtype=np.int32)

    for distance in (3, 6, 10, 25):
        ref = _shift(vol, vol, distance, unique)
        got = _dt(vol, vol, distance, unique)
        assert got["neighbor_count"].tolist() == ref["neighbor_count"].tolist(), (
            f"chain divergence at distance={distance}"
        )
        assert got["neighbor_labels"] == ref["neighbor_labels"], (
            f"chain neighbor_labels divergence at distance={distance}"
        )
