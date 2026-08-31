"""Phase 3 / 3A features OOM / throughput parity tests.

Every fix in this workstream is a *performance/memory* remediation that must
stay numerically identical.  There is no GPU/CuPy in this environment, so the
GPU-only code paths are exercised through a numpy-backed ``cupy`` shim and
asserted equal to a straightforward CPU/dense reference, or proven parity-by-
construction against the dense formulation the old code used.

Coverage:

* **F9** – ``backend.compute_fused_label_stats`` now uses
  ``bincount`` / ``minimum.at`` / ``maximum.at`` instead of a per-label kernel
  grid.  Driven through the numpy shim and asserted equal to a per-label numpy
  reference (including the empty-label min/max == 0.0 nuance).
* **F10** – ``measuregranularity`` per-label means via ``bincount`` (the
  ``_labeled_means`` helper) instead of a per-label ``mask == id`` loop.
* **F11** – ``measurecolocalization.get_correlation_pearson_gpu`` vectorized
  Pearson/slope via ``bincount`` moment sums.  The real refactored function is
  driven through the shim and asserted equal to the old per-label loop.
* **F15** – ``measureobjectsizeshape._compute_sizeshape_3d_gpu`` foreground
  coordinate decomposition via ``flatnonzero`` instead of ``cp.where(fg)``.
* **F26 / F3 / F1 / F2** – ``cp_measure_wrapper.run_cp_measurements`` compact
  ``searchsorted`` relabel (F26), on-device reuse of the relabeled mask (F3),
  and pre-return GPU array cleanup (F1/F2).  Only the relabel is numerically
  relevant; it is asserted identical to the dense forward-map and to
  ``skimage.segmentation.relabel_sequential`` for large/sparse label IDs, and
  the inverse map is shown to round-trip (F1/F2 are pure memory lifetime, no
  output change).
* **F4** – ``measuretexture.get_texture_gpu`` processes objects in chunks so the
  GLCM batch tensor is bounded.  Driven through the shim with numpy kernel /
  Haralick stubs; chunk_size=2 output is asserted identical to a single-batch
  run (chunk invariance proves correct routing + assembly).
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import scipy.ndimage as _scipy_ndimage
from skimage.segmentation import relabel_sequential


# ---------------------------------------------------------------------------
# numpy-backed cupy shim
# ---------------------------------------------------------------------------
class _Arr(np.ndarray):
    """ndarray subclass that adds the cupy ``.get()`` -> host transfer alias."""

    def get(self):  # noqa: D401 - cupy parity shim
        return np.asarray(self)


def _wrap(fn):
    """Wrap a numpy callable so array results carry the ``.get()`` alias."""

    def inner(*args, **kwargs):
        out = fn(*args, **kwargs)
        if isinstance(out, np.ndarray):
            return out.view(_Arr)
        return out

    return inner


def _make_fake_cp() -> types.ModuleType:
    fake = types.ModuleType("cupy")

    # Array-producing helpers wrapped so chained ``.get()`` works.
    for name in (
        "unique",
        "bincount",
        "zeros",
        "zeros_like",
        "ones_like",
        "full",
        "where",
        "arange",
        "broadcast_to",
        "pad",
        "sqrt",
        "asarray",
        "ravel",
        "flatnonzero",
        "concatenate",
        "searchsorted",
    ):
        setattr(fake, name, _wrap(getattr(np, name)))

    # ufuncs (need ``.at``) and scalar/reduction helpers pass straight through.
    for name in (
        "minimum",
        "maximum",
        "max",
        "min",
        "mean",
        "median",
        "sum",
        "abs",
        "log",
        "exp",
        "any",
        "isfinite",
        "int32",
        "int64",
        "uint8",
        "uint32",
        "uint64",
        "float32",
        "float64",
        "bool_",
        "inf",
        "nan",
        "newaxis",
        "finfo",
    ):
        setattr(fake, name, getattr(np, name))

    fake.ndarray = np.ndarray
    fake.asnumpy = np.asarray
    return fake


def _install_fake_cp(monkeypatch, module):
    """Point ``module.cp`` at a numpy shim and force its GPU path on.

    ``to_gpu`` must be redirected too. It is imported from ``.backend`` and is
    NOT covered by patching ``module.cp``, so on a machine where CuPy is really
    installed it returned a genuine device array while every ``cp.*`` call in the
    same function returned the numpy shim. Mixing the two raises
    "Implicit conversion to a NumPy array is not allowed" — a failure of the
    harness, not of the code under test, and one that cannot appear on a CI box
    with no CuPy.
    """
    fake = _make_fake_cp()
    monkeypatch.setattr(module, "cp", fake, raising=False)
    monkeypatch.setattr(module, "GPU_AVAILABLE", True, raising=False)
    if hasattr(module, "to_gpu"):
        monkeypatch.setattr(module, "to_gpu", _wrap(np.asarray), raising=False)
    return fake


# ===========================================================================
# F9 — compute_fused_label_stats: bincount/minimum.at/maximum.at
# ===========================================================================
@pytest.mark.unit
def test_f9_fused_label_stats_matches_per_label_reference(monkeypatch):
    from bfs2.features.cp_measure_gpu import backend

    _install_fake_cp(monkeypatch, backend)

    rng = np.random.default_rng(0)
    # Labels 1..4 present; deliberately leave label 3 *empty* to exercise the
    # empty-label min/max == 0.0 nuance the new code introduces.
    labels = np.array([1, 1, 2, 4, 4, 4, 0, 2], dtype=np.int32)
    values = rng.uniform(-5.0, 5.0, size=labels.shape).astype(np.float32)
    num_labels = 4

    sums, counts, mins, maxs = backend.compute_fused_label_stats(
        values.view(_Arr), labels.view(_Arr), num_labels
    )

    ref_sums = np.zeros(num_labels, dtype=np.float32)
    ref_counts = np.zeros(num_labels, dtype=np.uint64)
    ref_mins = np.zeros(num_labels, dtype=np.float32)
    ref_maxs = np.zeros(num_labels, dtype=np.float32)
    for k in range(1, num_labels + 1):
        sel = values[labels == k]
        ref_counts[k - 1] = sel.size
        if sel.size:
            ref_sums[k - 1] = sel.sum()
            ref_mins[k - 1] = sel.min()
            ref_maxs[k - 1] = sel.max()

    np.testing.assert_allclose(np.asarray(sums), ref_sums, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(counts).astype(np.uint64), ref_counts)
    np.testing.assert_array_equal(np.asarray(mins), ref_mins)
    np.testing.assert_array_equal(np.asarray(maxs), ref_maxs)
    # Empty label 3 -> min/max are 0.0 (not inf/-inf).
    assert mins[2] == 0.0
    assert maxs[2] == 0.0


# ===========================================================================
# F10 — granularity per-label means via bincount
# ===========================================================================
def _labeled_means_bincount(mask, values, max_label):
    """Replicates measuregranularity._labeled_means exactly (vectorized)."""
    flat_m = mask.ravel()
    flat_v = values.ravel()
    fg = flat_m > 0
    lab = flat_m[fg]
    sums = np.bincount(lab, weights=flat_v[fg], minlength=max_label + 1)
    counts = np.bincount(lab, minlength=max_label + 1)
    return sums[1:] / np.maximum(counts[1:], 1)


@pytest.mark.unit
def test_f10_labeled_means_match_per_label_loop():
    rng = np.random.default_rng(1)
    mask = np.zeros((4, 8, 8), dtype=np.int32)
    mask[0:2, 0:3, 0:3] = 1
    mask[1:4, 4:7, 4:7] = 2
    mask[2:4, 0:2, 5:8] = 4  # label 3 intentionally empty
    values = rng.uniform(1.0, 100.0, size=mask.shape).astype(np.float64)
    max_label = int(mask.max())

    # Old behaviour: per-label mean over mask == id, 0.0 where empty.
    old = np.zeros(max_label, dtype=np.float64)
    for i, label in enumerate(range(1, max_label + 1)):
        lm = mask == label
        if lm.any():
            old[i] = values[lm].mean()

    new = _labeled_means_bincount(mask, values, max_label)
    np.testing.assert_allclose(new, old, rtol=1e-12)


# ===========================================================================
# F11 — colocalization Pearson/slope via bincount moment sums
# ===========================================================================
@pytest.mark.unit
def test_f11_pearson_slope_match_per_label_loop(monkeypatch):
    from bfs2.features.cp_measure_gpu import measurecolocalization as mc

    _install_fake_cp(monkeypatch, mc)

    rng = np.random.default_rng(2)
    masks = np.zeros((4, 10, 10), dtype=np.int32)
    masks[0:2, 0:4, 0:4] = 1
    masks[1:4, 5:9, 5:9] = 2
    masks[3, 0, 0] = 3  # single-voxel label -> count < 2 -> NaN
    p1 = rng.uniform(0.0, 1.0, size=masks.shape).astype(np.float64)
    p2 = (0.5 * p1 + rng.uniform(0.0, 0.2, size=masks.shape)).astype(np.float64)

    result = mc.get_correlation_pearson_gpu(p1, p2, masks, use_gpu=True)

    unique = np.unique(masks)
    unique = unique[unique > 0]
    ref_corr, ref_slope = [], []
    for label in unique:
        m = masks == label
        fi = p1[m].astype(np.float64)
        si = p2[m].astype(np.float64)
        if fi.size < 2:
            ref_corr.append(float("nan"))
            ref_slope.append(float("nan"))
            continue
        fc = fi - fi.mean()
        sc = si - si.mean()
        num = (fc * sc).sum()
        den = np.sqrt((fc**2).sum() * (sc**2).sum())
        ref_corr.append(float(num / den) if den > 0 else float("nan"))
        var_f = (fc**2).sum()
        ref_slope.append(float(num / var_f) if var_f > 0 else float("nan"))

    from cp_measure.core.measurecolocalization import F_CORRELATION_FORMAT, F_SLOPE_FORMAT

    np.testing.assert_allclose(result[F_CORRELATION_FORMAT], ref_corr, rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(result[F_SLOPE_FORMAT], ref_slope, rtol=1e-9, equal_nan=True)


# ===========================================================================
# F15 — sizeshape foreground coord decomposition via flatnonzero
# ===========================================================================
@pytest.mark.unit
def test_f15_flatnonzero_decomposition_matches_where():
    rng = np.random.default_rng(3)
    Z, H, W = 5, 6, 7
    masks = np.zeros((Z, H, W), dtype=np.int32)
    masks[1:3, 0:2, 0:3] = 1
    masks[3:5, 4:6, 5:7] = 2
    masks[0, 5, 6] = 4
    fg = masks > 0

    # Old: cp.where(fg) (C-order voxel enumeration).
    z_ref, y_ref, x_ref = np.where(fg)
    labels_ref = masks[z_ref, y_ref, x_ref]

    # New: flatnonzero + index decomposition.
    flat_idx = np.flatnonzero(fg.ravel()).astype(np.int64)
    labels_fg = masks.ravel()[flat_idx]
    hw = H * W
    z_idx = flat_idx // hw
    rem = flat_idx % hw
    y_idx = rem // W
    x_idx = rem % W

    np.testing.assert_array_equal(z_idx, z_ref)
    np.testing.assert_array_equal(y_idx, y_ref)
    np.testing.assert_array_equal(x_idx, x_ref)
    np.testing.assert_array_equal(labels_fg, labels_ref)


# ===========================================================================
# F26 / F3 / F1 / F2 — compact searchsorted relabel + lossless inverse map
# ===========================================================================
def _compact_relabel(mask):
    """Replicates run_cp_measurements' on-device searchsorted relabel (F26/F3)."""
    unique_labels = np.unique(mask)
    unique_labels = unique_labels[unique_labels > 0]
    relabeled = np.zeros_like(mask, dtype=np.int32)
    fg = mask > 0
    if fg.any():
        relabeled[fg] = np.searchsorted(unique_labels, mask[fg]) + 1
    inverse_map = np.concatenate(
        (np.array([0], dtype=np.int32), unique_labels.astype(np.int32, copy=False))
    )
    return relabeled, inverse_map, unique_labels


def _dense_relabel(mask):
    """The old dense forward-map relabel (zeros(max_label+1))."""
    unique_labels = np.unique(mask)
    unique_labels = unique_labels[unique_labels > 0]
    max_label = int(unique_labels[-1]) + 1 if unique_labels.size > 0 else 1
    forward_map = np.zeros(max_label, dtype=np.int32)
    forward_map[unique_labels] = np.arange(1, len(unique_labels) + 1, dtype=np.int32)
    return forward_map[mask]


@pytest.mark.unit
@pytest.mark.parametrize(
    "label_values",
    [
        [1, 2, 3],
        [5, 100000, 7],  # large + sparse track IDs
        [0],  # background only
    ],
)
def test_f26_compact_relabel_matches_dense_and_skimage(label_values):
    rng = np.random.default_rng(4)
    mask = np.zeros((3, 6, 6), dtype=np.int64)
    fg_vals = [v for v in label_values if v != 0]
    flat = mask.ravel()
    # Scatter the requested label IDs across distinct voxels.
    positions = rng.choice(flat.size, size=len(fg_vals) * 4, replace=False) if fg_vals else []
    for i, v in enumerate(fg_vals):
        flat[positions[i * 4 : i * 4 + 4]] = v
    mask = flat.reshape(mask.shape)

    relabeled, inverse_map, unique_labels = _compact_relabel(mask)
    dense = _dense_relabel(mask)

    # F26/F3: compact searchsorted == dense forward map.
    np.testing.assert_array_equal(relabeled, dense)

    # Sequential 1..N labels.
    present = np.unique(relabeled[relabeled > 0])
    np.testing.assert_array_equal(present, np.arange(1, len(unique_labels) + 1))

    # Identical to skimage relabel_sequential.
    sk_relabeled, _, _ = relabel_sequential(mask)
    np.testing.assert_array_equal(relabeled, np.asarray(sk_relabeled, dtype=np.int32))

    # F1/F2: inverse map losslessly reconstructs the original labels, so freeing
    # the relabel temporaries afterwards cannot change any output.
    reconstructed = inverse_map[relabeled]
    np.testing.assert_array_equal(reconstructed, mask.astype(np.int32))


# ===========================================================================
# F4 — texture GLCM chunking: chunk_size=2 == single batch
# ===========================================================================
def _stub_glcm_2d(grid, block, args):
    (pixels_flat, masks_flat, glcm_batch, label_map, _w, _h, _dx, _dy, levels, n_labels) = args
    pf = np.asarray(pixels_flat)
    mf = np.asarray(masks_flat)
    lm = np.asarray(label_map)
    # Deterministic, per-object, direction-independent: diagonal histogram of
    # each object's own pixel intensities. Independent of chunking by design.
    for p in range(mf.size):
        lab = int(mf[p])
        if lab <= 0:
            continue
        idx = int(lm[lab])
        if idx < 0 or idx >= n_labels:
            continue
        v = int(pf[p])
        glcm_batch[idx, v, v] += 1


def _stub_haralick(glcm_batch, nobjects, levels):
    g = np.asarray(glcm_batch).reshape(nobjects, levels * levels).astype(np.float64)
    base = g @ np.arange(levels * levels, dtype=np.float64)
    return (np.arange(1, 14, dtype=np.float64)[:, None]) * base[None, :]


@pytest.mark.unit
def test_f4_glcm_chunking_is_chunk_invariant(monkeypatch):
    from bfs2.features.cp_measure_gpu import measuretexture as mt

    _install_fake_cp(monkeypatch, mt)
    monkeypatch.setattr(mt, "_glcm_2d_batched_kernel", _stub_glcm_2d, raising=False)
    monkeypatch.setattr(mt, "_compute_haralick_batched", _stub_haralick, raising=False)

    rng = np.random.default_rng(5)
    masks = np.zeros((10, 10), dtype=np.int32)
    masks[0:3, 0:3] = 1
    masks[0:3, 4:7] = 2
    masks[4:7, 0:3] = 3
    masks[4:7, 4:7] = 4
    masks[7:10, 7:10] = 5
    pixels = rng.integers(0, 4, size=masks.shape, dtype=np.uint8)

    def run(chunk):
        monkeypatch.setattr(mt, "_GLCM_CHUNK_SIZE", chunk)
        return mt.get_texture_gpu(masks, pixels, scale=1, gray_levels=4, use_gpu=True)

    chunked = run(2)
    single = run(1000)

    assert set(chunked) == set(single)
    for key in single:
        np.testing.assert_array_equal(
            np.asarray(chunked[key]), np.asarray(single[key]), err_msg=f"mismatch for {key}"
        )
    # Sanity: real feature values were produced for all 5 objects.
    any_key = next(iter(single))
    assert np.asarray(single[any_key]).shape == (5,)


# ===========================================================================
# F5 — radius stats: bbox-cropped EDT == full-volume per-label EDT
# ===========================================================================
def _radius_stats_reference(masks, unique_labels):
    """Full-volume per-label EDT radius stats (the pre-crop formulation)."""
    n = len(unique_labels)
    max_r = np.zeros(n)
    mean_r = np.zeros(n)
    med_r = np.zeros(n)
    for i, label in enumerate(unique_labels):
        binary = masks == int(label)
        if not binary.any():
            continue
        dist = _scipy_ndimage.distance_transform_edt(binary)
        obj = dist[binary]
        if obj.size:
            max_r[i] = obj.max()
            mean_r[i] = obj.mean()
            med_r[i] = np.median(obj)
    return max_r, mean_r, med_r


@pytest.mark.unit
@pytest.mark.parametrize("ndim", [2, 3])
def test_f5_bbox_cropped_edt_matches_full_volume(monkeypatch, ndim):
    from bfs2.features.cp_measure_gpu import measureobjectsizeshape as ss

    _install_fake_cp(monkeypatch, ss)
    # The cropped EDT must use the same engine as the reference.
    monkeypatch.setattr(
        ss, "_distance_transform_gpu", lambda m: _scipy_ndimage.distance_transform_edt(np.asarray(m))
    )

    if ndim == 2:
        masks = np.zeros((20, 24), dtype=np.int32)
        masks[2:8, 3:11] = 1
        masks[12:18, 15:22] = 2
        masks[1, 23] = 4  # single voxel, label 3 empty
    else:
        masks = np.zeros((10, 14, 16), dtype=np.int32)
        masks[1:5, 2:8, 3:9] = 1
        masks[6:9, 9:13, 10:15] = 2
        masks[0, 13, 15] = 4

    unique = np.unique(masks)
    unique = unique[unique > 0]

    max_r, mean_r, med_r = ss._compute_radius_stats_gpu(masks.view(_Arr), unique.view(_Arr))
    ref_max, ref_mean, ref_med = _radius_stats_reference(masks, unique)

    # Use .get() when the result is a device array: np.asarray() on a real cupy
    # array raises rather than transferring.
    def _host(a):
        return np.asarray(a.get() if hasattr(a, "get") else a)

    np.testing.assert_allclose(_host(max_r), ref_max, rtol=1e-12)
    np.testing.assert_allclose(_host(mean_r), ref_mean, rtol=1e-12)
    np.testing.assert_allclose(_host(med_r), ref_med, rtol=1e-12)
    # Sanity: a real interior radius was measured (not a degenerate all-zero).
    assert ref_max[0] > 1.0
