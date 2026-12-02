"""Vectorised quartiles / MAD / max position must equal the per-label loop they replace.

``get_intensity_gpu`` looped over labels in Python (~25 kernel launches and 3 device syncs
per object), which made CP intensity minutes-to-hours at 100k-1M objects. The loop is
reproduced verbatim below and compared bit for bit with ``_segment_order_statistics`` on
the same label-sorted voxels. On a GPU the same comparison runs in the queued GPU script.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")

import bfs2.features.cp_measure_gpu.measureobjectintensity as moi  # noqa: E402


def _loop_reference(sorted_pixels, sorted_indices, label_counts, starts, max_label, plane, X):
    """The loop removed from get_intensity_gpu, verbatim (cp -> np)."""
    cp = np
    buffer_shape = (max_label + 1,)
    lower_q, median_arr, upper_q, mad_arr, max_pos_x, max_pos_y, max_pos_z = (
        np.zeros(buffer_shape, np.float32) for _ in range(7)
    )
    for label_int in range(1, max_label + 1):
        n = int(label_counts[label_int])
        if n == 0:
            continue
        s = int(starts[label_int])
        for frac, dest in [(0.25, lower_q), (0.50, median_arr), (0.75, upper_q)]:
            idx = frac * (n - 1)
            lo = int(idx)
            hi = min(lo + 1, n - 1)
            weight = idx - lo
            dest[label_int] = sorted_pixels[s + lo] * (1 - weight) + sorted_pixels[s + hi] * weight
        label_slice = sorted_pixels[s : s + n]
        mad_values = cp.abs(label_slice - median_arr[label_int])
        mad_arr[label_int] = cp.partition(mad_values, n // 2)[n // 2]
        max_fi = int(sorted_indices[s + n - 1])
        max_pos_z[label_int] = max_fi // plane
        max_pos_y[label_int] = (max_fi % plane) // X
        max_pos_x[label_int] = max_fi % X
    return lower_q, median_arr, upper_q, mad_arr, max_pos_x, max_pos_y, max_pos_z


def _sorted_voxels(masks, pixels):
    """The sort get_intensity_gpu performs before the per-label statistics."""
    masks_flat = masks.ravel().astype(np.int32)
    pixels_flat = pixels.ravel().astype(np.float32)
    fg_indices = np.where(masks_flat > 0)[0]
    fg_labels_arr = masks_flat[fg_indices]
    fg_pixels_arr = pixels_flat[fg_indices]
    sort_order = np.lexsort(np.stack([fg_pixels_arr, fg_labels_arr]))
    sorted_pixels = fg_pixels_arr[sort_order]
    sorted_indices = fg_indices[sort_order]
    max_label = int(masks_flat.max())
    label_counts = np.bincount(fg_labels_arr[sort_order], minlength=max_label + 1)
    starts = np.cumsum(label_counts) - label_counts
    return sorted_pixels, sorted_indices, label_counts, starts, max_label


def _volume(seed, shape=(9, 30, 34), n_labels=400, levels=None):
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, n_labels + 1, shape).astype(np.int32)
    masks[rng.random(shape) < 0.3] = 0
    if levels:  # few distinct values: many ties inside a label
        pixels = (rng.integers(0, levels, shape) / levels).astype(np.float32)
    else:
        pixels = rng.random(shape).astype(np.float32)
    return masks, pixels


@pytest.mark.unit
@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize("chunk", [64_000_000, 50, 1])
def test_vectorised_statistics_equal_the_loop(levels, chunk, monkeypatch):
    """Test that quartiles, MAD and max position are bit-identical to the loop, ties included."""
    monkeypatch.setattr(moi, "_MAD_CHUNK_VOXELS", chunk)  # 1 and 50 force many MAD chunks
    masks, pixels = _volume(seed=4, levels=levels)
    # Absent labels (count 0) and single-voxel labels exercise the edges.
    masks[masks == 17] = 0
    masks[np.isin(masks, [23, 24])] = 0
    masks[0, 0, 0] = 23
    sorted_pixels, sorted_indices, label_counts, starts, max_label = _sorted_voxels(masks, pixels)
    plane, x_size = masks.shape[1] * masks.shape[2], masks.shape[2]

    want = _loop_reference(sorted_pixels, sorted_indices, label_counts, starts, max_label, plane, x_size)
    got = tuple(np.zeros(max_label + 1, np.float32) for _ in range(7))
    moi._segment_order_statistics(sorted_pixels, sorted_indices, label_counts, starts, plane, x_size, got, np)

    names = ("lower_q", "median", "upper_q", "mad", "max_x", "max_y", "max_z")
    for name, g, w in zip(names, got, want, strict=True):
        assert np.array_equal(g.view(np.uint32), w.view(np.uint32)), name


@pytest.mark.unit
def test_no_foreground_leaves_the_buffers_untouched():
    """Test that an empty label set returns without writing."""
    out = tuple(np.full(3, 7.0, np.float32) for _ in range(7))
    empty = np.zeros(0, np.float32)
    moi._segment_order_statistics(
        empty, empty.astype(np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64), 4, 2, out, np
    )
    assert all(np.all(o == 7.0) for o in out)


@pytest.mark.unit
def test_get_intensity_gpu_runs_the_vectorised_path_on_numpy(monkeypatch):
    """Test that the whole GPU intensity function, run on NumPy, reports the loop's statistics."""
    from scipy import ndimage

    monkeypatch.setattr(moi, "GPU_AVAILABLE", True)
    monkeypatch.setattr(moi, "cp", np, raising=False)
    monkeypatch.setattr(moi, "cp_ndimage", ndimage, raising=False)
    # On a box with a working GPU these would return device arrays next to NumPy ones.
    monkeypatch.setattr(moi, "to_gpu", np.asarray)
    monkeypatch.setattr(moi, "ensure_numpy", lambda result: result)
    monkeypatch.setattr(moi, "get_buffer", lambda shape, dtype: np.empty(shape, dtype=dtype))
    monkeypatch.setattr(moi, "release_buffer", lambda buffer: None)
    masks, pixels = _volume(seed=9, n_labels=60)
    result = moi.get_intensity_gpu(masks, pixels, use_gpu=True)

    sorted_pixels, sorted_indices, label_counts, starts, max_label = _sorted_voxels(masks, pixels)
    plane, x_size = masks.shape[1] * masks.shape[2], masks.shape[2]
    lower_q, median, upper_q, mad, max_x, max_y, max_z = _loop_reference(
        sorted_pixels, sorted_indices, label_counts, starts, max_label, plane, x_size
    )
    from cp_measure.core.measureobjectintensity import (
        C_LOCATION,
        INTENSITY,
        LOC_MAX_X,
        LOC_MAX_Z,
        LOWER_QUARTILE_INTENSITY,
        MAD_INTENSITY,
        MEDIAN_INTENSITY,
        UPPER_QUARTILE_INTENSITY,
    )

    assert np.array_equal(result[f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}"], lower_q[1:])
    assert np.array_equal(result[f"{INTENSITY}_{MEDIAN_INTENSITY}"], median[1:])
    assert np.array_equal(result[f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}"], upper_q[1:])
    assert np.array_equal(result[f"{INTENSITY}_{MAD_INTENSITY}"], mad[1:])
    assert np.array_equal(result[f"{C_LOCATION}_{LOC_MAX_X}"], max_x[1:])
    assert np.array_equal(result[f"{C_LOCATION}_{LOC_MAX_Z}"], max_z[1:])
