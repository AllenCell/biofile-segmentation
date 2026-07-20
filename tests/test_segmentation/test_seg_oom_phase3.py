"""Phase 3 / 3B segmentation OOM / throughput parity tests.

These cover the performance/memory remediations that must stay numerically
identical:

* **S5** – ``_fix_plane_disconnected_gpu_impl`` no longer does a per-Z-slice
  device->host ``.get()`` round-trip. The GPU implementation is exercised
  through a numpy-backed cupy shim and asserted equal to the CPU reference
  implementation.
* **S7 / S11** – ``_batch_z_profiles_for_candidates`` builds + transfers only the
  candidate rows. Each candidate row is asserted bit-identical to the
  corresponding row of the dense ``_batch_z_profiles`` matrix.
* **S10** – ``create_merged_nucleus_crop_gpu`` drops the redundant device-side
  ``.copy()``; the host crops it returns are asserted identical to a plain
  slice of the source arrays.
"""

import sys
import types

import numpy as np
import pytest
import scipy.ndimage as _scipy_ndimage


# ---------------------------------------------------------------------------
# numpy-backed cupy shim
# ---------------------------------------------------------------------------
class _Pool:
    def free_all_blocks(self):  # noqa: D401 - stub
        return None


def _install_fake_cupy(monkeypatch):
    """Install a numpy-backed ``cupy`` / ``cupyx.scipy.ndimage`` shim.

    The segmentation GPU helpers only use a subset of the cupy API that numpy
    implements identically (ravel, nonzero, bincount, unique, roll, where,
    zeros, full, arange, max, any, asarray, dtypes) plus ``asnumpy`` (identity
    to numpy), a memory-pool stub, and ``gaussian_filter1d``.
    """
    fake_cupy = types.ModuleType("cupy")
    passthrough = (
        "int64",
        "int32",
        "float32",
        "uint8",
        "bool_",
        "ravel",
        "nonzero",
        "bincount",
        "unique",
        "where",
        "zeros",
        "full",
        "arange",
        "asarray",
        "roll",
        "any",
        "max",
        "maximum",
        "sqrt",
        "argmax",
        "abs",
    )
    for attr in passthrough:
        setattr(fake_cupy, attr, getattr(np, attr))
    fake_cupy.ndarray = np.ndarray
    fake_cupy.asnumpy = np.asarray
    fake_cupy.get_default_memory_pool = lambda: _Pool()

    fake_ndimage = types.ModuleType("cupyx.scipy.ndimage")
    fake_ndimage.gaussian_filter1d = _scipy_ndimage.gaussian_filter1d
    fake_ndimage.binary_dilation = _scipy_ndimage.binary_dilation

    fake_cupyx = types.ModuleType("cupyx")
    fake_cupyx_scipy = types.ModuleType("cupyx.scipy")

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cupyx)
    monkeypatch.setitem(sys.modules, "cupyx.scipy", fake_cupyx_scipy)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.ndimage", fake_ndimage)


# ---------------------------------------------------------------------------
# S5: GPU fragment fixing == CPU fragment fixing (no per-slice round-trip)
# ---------------------------------------------------------------------------
def _make_fragment_volume():
    """Volume with one label-1 fragment that is Z-connected to label 2.

    Designed so the fragment is always reassigned via the *Z-connected
    neighbor* path; the perimeter-fallback path (which would call ``.get()``)
    is never reached, keeping the numpy shim sufficient.
    """
    Z, Y, X = 3, 7, 7
    masks = np.zeros((Z, Y, X), dtype=np.uint16)

    # Label 1 main body: rows 0..2, every slice (solid, Z-connected to itself).
    masks[:, 0:3, 0:7] = 1
    # Label 2 main body: rows 4..6, every slice (solid, Z-connected to itself).
    masks[:, 4:7, 0:7] = 2
    # Label 1 fragment: a single voxel inside label-2 territory on slice 1.
    # Row 3 is background so it is a separate 2D component; it sits directly
    # above/below label 2, so its only Z-connected neighbor is label 2.
    masks[1, 5, 0] = 1
    return masks


@pytest.mark.unit
def test_s5_gpu_fragment_fix_matches_cpu(monkeypatch):
    masks = _make_fragment_volume()

    # CPU reference first (no shim needed for the pure-numpy CPU impl).
    from bfs2.segmentation.postprocessing import (
        _fix_plane_disconnected_cpu_impl,
        _fix_plane_disconnected_gpu_impl,
    )

    cpu_result, cpu_count = _fix_plane_disconnected_cpu_impl(masks.copy(), fragment_max_pct=0.1)

    _install_fake_cupy(monkeypatch)
    gpu_result, gpu_count = _fix_plane_disconnected_gpu_impl(masks.copy(), fragment_max_pct=0.1)

    assert gpu_count == cpu_count
    np.testing.assert_array_equal(gpu_result, cpu_result)
    # Sanity: the fragment voxel was actually reassigned (path exercised).
    assert cpu_count == 1
    assert gpu_result[1, 5, 0] == 2


@pytest.mark.unit
def test_s5_gpu_fragment_fix_no_change_when_no_fragments(monkeypatch):
    # Two well-separated solid labels: nothing should be reassigned.
    masks = np.zeros((3, 6, 6), dtype=np.uint16)
    masks[:, 0:3, 0:3] = 1
    masks[:, 0:3, 3:6] = 2

    from bfs2.segmentation.postprocessing import (
        _fix_plane_disconnected_cpu_impl,
        _fix_plane_disconnected_gpu_impl,
    )

    cpu_result, cpu_count = _fix_plane_disconnected_cpu_impl(masks.copy(), fragment_max_pct=0.1)
    _install_fake_cupy(monkeypatch)
    gpu_result, gpu_count = _fix_plane_disconnected_gpu_impl(masks.copy(), fragment_max_pct=0.1)

    assert gpu_count == cpu_count == 0
    np.testing.assert_array_equal(gpu_result, cpu_result)
    np.testing.assert_array_equal(gpu_result, masks)


# ---------------------------------------------------------------------------
# S7 / S11: candidate-only z-profiles == dense rows
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_s7_s11_candidate_profiles_match_dense_rows(monkeypatch):
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_detection import (
        _batch_z_profiles,
        _batch_z_profiles_for_candidates,
    )

    rng = np.random.default_rng(1234)
    Z, Y, X = 6, 12, 12
    mask = np.zeros((Z, Y, X), dtype=np.int64)
    volume = rng.uniform(1.0, 100.0, size=(Z, Y, X)).astype(np.float32)

    # Five labels with assorted, partially overlapping Z-extents.
    mask[0:4, 0:3, 0:3] = 1
    mask[1:6, 4:7, 4:7] = 2
    mask[2:5, 8:11, 0:3] = 3
    mask[0:6, 0:3, 8:11] = 4
    mask[3:6, 8:11, 8:11] = 5
    max_label = 5

    _, dense_smooth = _batch_z_profiles(volume, mask, max_label)
    dense_smooth = np.asarray(dense_smooth)

    candidate_ids = np.array([2, 4, 5], dtype=np.int64)
    compact, id_to_row = _batch_z_profiles_for_candidates(volume, mask, candidate_ids)

    assert compact.shape == (len(candidate_ids), Z)
    for lbl in candidate_ids:
        np.testing.assert_array_equal(compact[id_to_row[int(lbl)]], dense_smooth[int(lbl)])


@pytest.mark.unit
def test_s7_s11_empty_candidates_returns_none(monkeypatch):
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_detection import _batch_z_profiles_for_candidates

    mask = np.zeros((3, 4, 4), dtype=np.int64)
    volume = np.zeros((3, 4, 4), dtype=np.float32)
    profiles, id_to_row = _batch_z_profiles_for_candidates(volume, mask, np.array([], dtype=np.int64))
    assert profiles is None and id_to_row is None


# ---------------------------------------------------------------------------
# S10: dropping the redundant device .copy() preserves the host crops
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_s10_crop_values_unchanged(monkeypatch):
    _install_fake_cupy(monkeypatch)
    from bfs2.segmentation.merge_resegmentation import create_merged_nucleus_crop_gpu

    rng = np.random.default_rng(7)
    volume = rng.integers(0, 5000, size=(12, 20, 20), dtype=np.uint16)
    mask = np.zeros((12, 20, 20), dtype=np.uint16)
    mask[3:9, 5:15, 5:15] = 42
    mask[3:9, 15:18, 15:18] = 7  # a different object that must NOT leak in

    merged_info = {"obj_id": 42, "bbox": (3, 5, 5, 9, 15, 15)}
    crop, binary, coords = create_merged_nucleus_crop_gpu(volume, mask, merged_info, padding=(1, 2, 2))

    z0, y0, x0, z1, y1, x1 = coords
    np.testing.assert_array_equal(crop, volume[z0:z1, y0:y1, x0:x1])
    np.testing.assert_array_equal(binary, (mask[z0:z1, y0:y1, x0:x1] == 42).astype(np.uint8))
