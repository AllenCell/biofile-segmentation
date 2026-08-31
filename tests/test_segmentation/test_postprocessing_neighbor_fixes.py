"""Tests for postprocessing neighbor-detection correctness fixes.

Covers:
  * Issue 8: ``_find_labels_with_neighbors_cpu`` used a circular ``np.roll`` so
    opposite faces of the volume registered as spurious neighbors. After the
    fix the wrapped edge slab is zeroed before the boundary comparison.
  * Issue 12a: ``_find_z_connected_neighbor`` broke equal-overlap ties by dict
    insertion order; it now breaks ties deterministically by the smaller label
    id. (No volume-based tie-break: that would require an O(volume) rescan per
    candidate; the GPU variant mirrors the same rule.)
  * Finding 7: the plane-disconnect fragment fix. The CPU implementation
    (``_fix_plane_disconnected_cpu_impl``) is exercised end-to-end here; the
    GPU implementation (``_fix_plane_disconnected_gpu_impl`` and its helpers)
    is CuPy-only and NOT CI-executable — it implements the identical
    algorithm, with fragment sizes / overlap counts gathered via batched
    ``cp.bincount`` transfers instead of per-CC ``.get()`` syncs. A GPU-vs-CPU
    equivalence test below runs only when CuPy and a GPU device are available.
"""

import numpy as np
import pytest


@pytest.mark.unit
def test_find_labels_with_neighbors_cpu_opposite_faces_not_neighbors():
    """Test that labels on opposite faces are not reported as neighbors."""
    from bfs2.segmentation.postprocessing import _find_labels_with_neighbors_cpu

    # Label 1 fills the first Z-slice, label 2 fills the last Z-slice. They are
    # far apart in real space; only a circular roll would make them touch.
    masks = np.zeros((4, 3, 3), dtype=np.int32)
    masks[0] = 1
    masks[-1] = 2

    result = _find_labels_with_neighbors_cpu(masks)

    assert result == set()


@pytest.mark.unit
def test_find_labels_with_neighbors_cpu_adjacent_labels_detected():
    """Test that genuinely adjacent labels are reported as neighbors."""
    from bfs2.segmentation.postprocessing import _find_labels_with_neighbors_cpu

    # Label 1 in slice z=1, label 2 in adjacent slice z=2 -> they touch.
    masks = np.zeros((4, 3, 3), dtype=np.int32)
    masks[1] = 1
    masks[2] = 2

    result = _find_labels_with_neighbors_cpu(masks)

    assert result == {1, 2}


@pytest.mark.unit
def test_find_z_connected_neighbor_tie_prefers_smaller_label():
    """Test that equal Z-overlap ties are broken deterministically by smaller label id."""
    from bfs2.segmentation.postprocessing import _find_z_connected_neighbor

    Z, Y, X = 3, 5, 5
    masks_3d = np.zeros((Z, Y, X), dtype=np.int32)

    # Fragment (orig label 9) sits in slice z=1 at a 2x1 footprint.
    cc_mask = np.zeros((Y, X), dtype=bool)
    cc_mask[0, 0] = True
    cc_mask[0, 1] = True
    masks_3d[1][cc_mask] = 9

    # Neighbors in slice above (z=0): label 2 and label 3 each overlap the
    # fragment footprint by exactly one voxel -> equal Z-overlap (tie). The
    # slice below (z=2) is left empty so neither gets extra overlap.
    masks_3d[0, 0, 0] = 2
    masks_3d[0, 0, 1] = 3

    # Extra (non-overlapping) volume for label 3 must NOT win the tie: the
    # tie-break is purely the smaller label id, with no O(volume) rescan.
    masks_3d[0, 2:5, 2:5] = 3

    best = _find_z_connected_neighbor(cc_mask, masks_3d, z=1, Z=Z, orig_label=9)

    assert best == 2


@pytest.mark.unit
def test_find_z_connected_neighbor_picks_highest_overlap():
    """Test that the neighbor with the most Z-overlap wins outright."""
    from bfs2.segmentation.postprocessing import _find_z_connected_neighbor

    Z, Y, X = 3, 4, 4
    masks_3d = np.zeros((Z, Y, X), dtype=np.int32)

    cc_mask = np.zeros((Y, X), dtype=bool)
    cc_mask[0, 0:3] = True
    masks_3d[1][cc_mask] = 9

    # Above slice: label 5 overlaps 2 voxels, label 6 overlaps 1 voxel.
    masks_3d[0, 0, 0] = 5
    masks_3d[0, 0, 1] = 5
    masks_3d[0, 0, 2] = 6

    best = _find_z_connected_neighbor(cc_mask, masks_3d, z=1, Z=Z, orig_label=9)

    assert best == 5


@pytest.mark.unit
def test_find_z_connected_neighbor_no_candidates_returns_none():
    """Test that an isolated fragment returns None."""
    from bfs2.segmentation.postprocessing import _find_z_connected_neighbor

    Z, Y, X = 3, 4, 4
    masks_3d = np.zeros((Z, Y, X), dtype=np.int32)
    cc_mask = np.zeros((Y, X), dtype=bool)
    cc_mask[0, 0] = True
    masks_3d[1][cc_mask] = 9  # only the fragment itself, nothing adjacent

    best = _find_z_connected_neighbor(cc_mask, masks_3d, z=1, Z=Z, orig_label=9)

    assert best is None


# ---------------------------------------------------------------------------
# Finding 7: plane-disconnect fragment fixing
# ---------------------------------------------------------------------------


def _build_fragment_volume() -> np.ndarray:
    """Build a volume with a small plane-disconnected fragment.

    Label 1 has a 3x3 main body spanning all three Z-slices, plus a single
    disconnected pixel at (z=1, y=6, x=6). Label 2 sits directly above the
    fragment at (z=0, y=6, x=6), so the fragment is Z-connected to label 2
    and should be reassigned to it.
    """
    masks = np.zeros((3, 8, 8), dtype=np.int32)
    masks[:, 2:5, 2:5] = 1  # main body of label 1 (27 voxels, Z-connected)
    masks[1, 6, 6] = 1  # plane-disconnected fragment of label 1
    masks[0, 6, 6] = 2  # Z-connected neighbor above the fragment
    return masks


@pytest.mark.unit
def test_fix_plane_disconnected_fragments_cpu_reassigns_fragment():
    """Small fragment below the size gate is reassigned to its Z-neighbor.

    Exercises the CPU path end-to-end. The GPU path implements the identical
    keep/remove/relabel decisions (with batched size gathering) but is not
    CI-executable.
    """
    from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

    masks = _build_fragment_volume()

    # Label 1 volume = 28; fragment size 1 < 0.1 * 28 -> below the gate.
    fixed, count = fix_plane_disconnected_fragments(masks, fragment_max_pct=0.1, use_gpu=False)

    assert count == 1
    expected = masks.copy()
    expected[1, 6, 6] = 2
    np.testing.assert_array_equal(fixed, expected)


@pytest.mark.unit
def test_fix_plane_disconnected_fragments_cpu_size_gate_keeps_fragment():
    """Fragment at/above fragment_max_pct of the label volume is kept as-is."""
    from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

    masks = _build_fragment_volume()

    # Label 1 volume = 28; fragment size 1 >= 0.01 * 28 -> gate keeps it.
    fixed, count = fix_plane_disconnected_fragments(masks, fragment_max_pct=0.01, use_gpu=False)

    assert count == 0
    np.testing.assert_array_equal(fixed, masks)


@pytest.mark.unit
def test_fix_plane_disconnected_fragments_gpu_matches_cpu():
    """GPU implementation matches the CPU reference exactly.

    NOT CI-executable: requires CuPy and a working GPU device. Verifies the
    batched-bincount size/overlap gathering (Finding 7) preserves identical
    keep/remove/relabel decisions versus the CPU implementation.
    """
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum().get()
    except Exception:
        pytest.skip("CuPy installed but no usable GPU device")

    from bfs2.segmentation.postprocessing import (
        _fix_plane_disconnected_cpu_impl,
        _fix_plane_disconnected_gpu_impl,
    )

    masks = _build_fragment_volume()
    # Add a second fragment with an equal-overlap tie (labels 3 and 4 below)
    # to also exercise the deterministic smaller-label-id tie-break on GPU.
    masks[1, 6, 1] = 1
    masks[1, 6, 2] = 1
    masks[2, 6, 1] = 3
    masks[2, 6, 2] = 4

    cpu_result, cpu_count = _fix_plane_disconnected_cpu_impl(masks, 0.1)
    gpu_result, gpu_count = _fix_plane_disconnected_gpu_impl(masks, 0.1)

    assert gpu_count == cpu_count
    np.testing.assert_array_equal(gpu_result, cpu_result)


# --- N03: the GPU fragment fixer must read the LIVE slice, not the input -----


def _n03_divergent_volume():
    """Minimal volume where a reassignment changes a later label's components.

    Slice z=1 holds label 2 at (1, 2) and label 3 at (2, 1). Label 2's fragment
    is reassigned to 3 first; the CPU path then rebuilds label 3's connected
    components from the *updated* slice, which changes what happens to (2, 1).
    Reading the untouched input slice instead gives a different mask.
    """
    return np.array(
        [
            [[3, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 2, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 2, 2]],
        ],
        dtype=np.int32,
    )


@pytest.mark.gpu
def test_fix_plane_disconnected_gpu_reads_live_slice_after_reassignment():
    """Two reassignments in one slice: the second must see the first's write."""
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum().get()
    except Exception:
        pytest.skip("CuPy installed but no usable GPU device")

    from bfs2.segmentation.postprocessing import (
        _fix_plane_disconnected_cpu_impl,
        _fix_plane_disconnected_gpu_impl,
    )

    masks = _n03_divergent_volume()
    cpu_result, cpu_count = _fix_plane_disconnected_cpu_impl(masks.copy(), 0.5)
    gpu_result, gpu_count = _fix_plane_disconnected_gpu_impl(masks.copy(), 0.5)

    assert gpu_count == cpu_count
    np.testing.assert_array_equal(gpu_result, cpu_result)


@pytest.mark.gpu
@pytest.mark.parametrize("fragment_max_pct", [0.05, 0.5, 0.9])
@pytest.mark.parametrize("shape", [(3, 12, 12), (5, 16, 16)])
def test_fix_plane_disconnected_gpu_matches_cpu_on_random_volumes(fragment_max_pct, shape):
    """GPU and CPU must agree across fragment gates, shapes and label counts."""
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum().get()
    except Exception:
        pytest.skip("CuPy installed but no usable GPU device")

    from bfs2.segmentation.postprocessing import (
        _fix_plane_disconnected_cpu_impl,
        _fix_plane_disconnected_gpu_impl,
    )

    rng = np.random.default_rng(23)
    z_dim, y_dim, x_dim = shape
    for _ in range(8):
        masks = np.zeros(shape, dtype=np.int32)
        for lbl in range(1, 6):
            for _blob in range(int(rng.integers(2, 7))):
                z = int(rng.integers(0, z_dim))
                y = int(rng.integers(0, y_dim - 3))
                x = int(rng.integers(0, x_dim - 3))
                masks[z, y : y + int(rng.integers(1, 5)), x : x + int(rng.integers(1, 5))] = lbl

        cpu_result, cpu_count = _fix_plane_disconnected_cpu_impl(masks.copy(), fragment_max_pct)
        gpu_result, gpu_count = _fix_plane_disconnected_gpu_impl(masks.copy(), fragment_max_pct)

        assert gpu_count == cpu_count
        np.testing.assert_array_equal(gpu_result, cpu_result)


# --- N04: the 6-connectivity pre-filter rolls once per shift, not three times -


@pytest.mark.gpu
def test_find_labels_with_neighbors_gpu_rolls_once_per_shift():
    """Only the single non-zero axis is rolled: 6 volume copies, not 18."""
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum().get()
    except Exception:
        pytest.skip("CuPy installed but no usable GPU device")

    from unittest.mock import patch

    from bfs2.segmentation.postprocessing import _find_labels_with_neighbors_gpu

    masks = np.zeros((4, 6, 6), dtype=np.int32)
    masks[1, 1:3, 1:3] = 1
    masks[1, 1:3, 3:5] = 2
    masks[2, 1:3, 1:3] = 3

    calls: list = []
    real_roll = cp.roll

    def counting_roll(a, shift, axis=None):
        calls.append((int(shift), axis))
        return real_roll(a, shift, axis=axis)

    with patch.object(cp, "roll", counting_roll):
        result = _find_labels_with_neighbors_gpu(cp.asarray(masks))

    assert result == {1, 2, 3}
    assert len(calls) == 6
    assert all(shift != 0 for shift, _axis in calls)


@pytest.mark.gpu
def test_find_labels_with_neighbors_gpu_matches_cpu_on_random_volumes():
    """Rolling only the live axis leaves the reported label set unchanged."""
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum().get()
    except Exception:
        pytest.skip("CuPy installed but no usable GPU device")

    from bfs2.segmentation.postprocessing import (
        _find_labels_with_neighbors_cpu,
        _find_labels_with_neighbors_gpu,
    )

    rng = np.random.default_rng(3)
    for _ in range(20):
        shape = tuple(int(v) for v in rng.integers(3, 20, size=3))
        masks = rng.integers(0, 6, size=shape).astype(np.int32)
        assert _find_labels_with_neighbors_gpu(cp.asarray(masks)) == _find_labels_with_neighbors_cpu(masks)
