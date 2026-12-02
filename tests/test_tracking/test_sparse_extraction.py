"""Nuclei extracted from a frame's foreground equal the nuclei extracted from the dense mask and image."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import nucleus_tracker
from bfs2.tracking.nucleus_tracker import (
    _background_level,
    extract_nuclei_from_mask,
    extract_nuclei_from_sparse,
    sparse_background,
)
from bfs2.tracking.sparse_labels import SparseLabels


def _frame(shape, seed=0, image_dtype=np.uint16):
    if len(shape) == 2:
        mask, image = _frame((1, *shape), seed, image_dtype)
        return mask.reshape(shape), image.reshape(shape)
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.uint16)
    for label in range(1, 25):
        z, y, x = (int(rng.integers(0, s)) for s in shape)
        mask[max(0, z - 2) : z + 2, max(0, y - 4) : y + 5, max(0, x - 3) : x + 6] = label
    if image_dtype == np.float32:
        image = rng.normal(100, 20, shape).astype(np.float32)
    else:
        image = rng.integers(0, 250 if image_dtype == np.uint8 else 5000, shape).astype(image_dtype)
    return mask, image


def _state(nuclei):
    return [
        {k: (tuple(v) if isinstance(v, (tuple, list, np.ndarray)) else v) for k, v in vars(n).items()} for n in nuclei
    ]


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(6, 40, 50), (1, 40, 50), (40, 50)])
@pytest.mark.parametrize("image_dtype", [None, np.uint8, np.uint16, np.float32])
def test_sparse_extraction_equals_the_dense_extraction(shape, image_dtype):
    mask, image = _frame(shape, image_dtype=image_dtype or np.uint16)
    image = None if image_dtype is None else image
    dense = extract_nuclei_from_mask(mask, 3, voxel_size=(2.0, 0.5, 0.5), min_volume_um3=1.0, intensity=image)
    sparse = SparseLabels.from_dense(mask)
    values = background = None
    if image is not None:
        values = image.reshape(-1)[sparse.idx]
        background = sparse_background(sparse.idx, values, image.size, image.dtype, image=image)
    got = extract_nuclei_from_sparse(
        sparse, 3, voxel_size=(2.0, 0.5, 0.5), min_volume_um3=1.0, values=values, background=background
    )
    if image_dtype == np.float32 and nucleus_tracker.USE_GPU:
        # Float sums are not exact, and a GPU adds them in no fixed order: the dense extraction itself
        # differs from run to run in the last bits of these.
        for a, b in zip(_state(got), _state(dense), strict=True):
            for key in ("intensity_mean", "intensity_std"):
                assert a.pop(key) == pytest.approx(b.pop(key), rel=1e-12)
            assert a == b
    else:
        assert _state(got) == _state(dense)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("odd", [False, True])
def test_sparse_background_equals_the_dense_background(monkeypatch, dtype, large, odd):
    if large:  # the dense code reads a histogram from this size on, the median below it
        monkeypatch.setattr(nucleus_tracker, "LARGE_FRAME_VOXELS", 1)
    mask, image = _frame((5, 30, 31 if odd else 30), seed=2, image_dtype=dtype)
    sparse = SparseLabels.from_dense(mask)
    values = image.reshape(-1)[sparse.idx]
    want = _background_level(image, mask, values, np)
    hist = np.bincount(image.reshape(-1), minlength=1 << (8 * image.dtype.itemsize)) if dtype != np.float32 else None
    got = sparse_background(sparse.idx, values, image.size, image.dtype, image_hist=hist, image=image)
    assert got == want and type(got) is type(want)
    if hist is not None:
        counted = np.bincount(values, minlength=hist.size)
        assert sparse_background(sparse.idx, values, image.size, image.dtype, hist, None, counted) == want


@pytest.mark.unit
def test_sparse_background_of_a_fully_segmented_frame_is_none():
    mask = np.ones((2, 3, 4), dtype=np.uint16)
    image = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    sparse = SparseLabels.from_dense(mask)
    assert sparse_background(sparse.idx, image.reshape(-1), image.size, image.dtype, image=image) is None


@pytest.mark.unit
def test_sparse_extraction_of_an_empty_frame_is_empty():
    assert extract_nuclei_from_sparse(SparseLabels.from_dense(np.zeros((2, 3, 4), np.uint16)), 0) == []
