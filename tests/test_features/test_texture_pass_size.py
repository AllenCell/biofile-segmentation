"""Texture GLCM passes are sized from the gray levels, with unchanged Haralick values.

``get_texture_gpu`` accumulated GLCMs for 512 objects per pass over the volume, and every
pass runs 13 full-volume kernels (3D): ~25,000 full-volume kernels at a million objects.
Passes now hold as many objects as a 1 GiB batch allows (65,536 at the 3D default of 64
gray levels), while the Haralick features are still computed on the same 512-object
slices, so their values cannot change. Run here on NumPy with a NumPy GLCM kernel.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("cp_measure")

import bfs2.features.cp_measure_gpu.measuretexture as mt  # noqa: E402


def _numpy_glcm_2d(grid, block, args):
    """What compute_glcm_2d_batched counts, in NumPy."""
    pixels_flat, masks_flat, glcm_batch, label_map, width, height, dx, dy, levels, n_labels = args
    img = np.asarray(pixels_flat).reshape(height, width).astype(np.int64)
    lab = np.asarray(masks_flat).reshape(height, width)
    ys, xs = np.mgrid[0:height, 0:width]
    ny, nx = ys + dy, xs + dx
    ok = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
    y0, x0, y1, x1 = ys[ok], xs[ok], ny[ok], nx[ok]
    l0, l1 = lab[y0, x0], lab[y1, x1]
    same = (l0 > 0) & (l0 == l1)
    slot = np.asarray(label_map)[l0[same]]
    keep = (slot >= 0) & (slot < n_labels)
    v0, v1 = img[y0, x0][same][keep], img[y1, x1][same][keep]
    np.add.at(glcm_batch, (slot[keep], v0, v1), 1)


@pytest.fixture
def on_numpy(monkeypatch):
    shim = types.SimpleNamespace(**{name: getattr(np, name) for name in dir(np) if not name.startswith("__")})
    monkeypatch.setattr(mt, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mt, "cp", shim, raising=False)
    monkeypatch.setattr(mt, "to_gpu", np.asarray)
    monkeypatch.setattr(mt, "_glcm_2d_batched_kernel", _numpy_glcm_2d, raising=False)


def _many_objects(n_side=36, cell=4, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.arange(1, n_side * n_side + 1, dtype=np.int32).reshape(n_side, n_side)
    masks = labels.repeat(cell, 0).repeat(cell, 1)
    masks[rng.random(masks.shape) < 0.1] = 0
    pixels = rng.random(masks.shape).astype(np.float32)
    return masks, pixels


@pytest.mark.unit
def test_large_glcm_passes_give_bit_identical_haralick_features(on_numpy, monkeypatch):
    """Test that one pass over 1296 objects equals passes of 512 objects, feature for feature."""
    masks, pixels = _many_objects()
    assert len(np.unique(masks)) - 1 > 2 * mt._GLCM_CHUNK_SIZE

    monkeypatch.setattr(mt, "_GLCM_BATCH_BYTES", 1)  # -> passes of 512 objects, the old behaviour
    old = mt.get_texture_gpu(masks, pixels, scale=1, gray_levels=8, use_gpu=True)
    monkeypatch.setattr(mt, "_GLCM_BATCH_BYTES", 1 << 30)  # -> one pass for every object
    assert mt._glcm_objects_per_pass(1296, 8) == 1296
    new = mt.get_texture_gpu(masks, pixels, scale=1, gray_levels=8, use_gpu=True)

    assert list(new) == list(old)
    for key in old:
        a, b = np.asarray(old[key]), np.asarray(new[key])
        assert a.dtype == b.dtype and np.array_equal(a.view(np.uint64), b.view(np.uint64)), key
    assert np.isfinite(np.asarray(new[next(iter(new))])).any()


@pytest.mark.unit
def test_objects_per_pass_follows_the_gray_levels():
    """Test the pass size: budget / (levels**2 * 4 B), a multiple of 512, int32-safe."""
    assert mt._glcm_objects_per_pass(10**6, 64) == 65536
    assert mt._glcm_objects_per_pass(10**6, 256) == 4096
    assert mt._glcm_objects_per_pass(300, 64) == 300
    for levels in (2, 8, 64, 256):
        size = mt._glcm_objects_per_pass(10**9, levels)
        assert size % mt._GLCM_CHUNK_SIZE == 0
        assert size * levels * levels < 2**31
