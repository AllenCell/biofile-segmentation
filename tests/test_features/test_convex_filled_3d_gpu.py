"""GPU 3D size/shape: ConvexArea, Solidity, FilledArea and the axis lengths equal skimage
regionprops.

Before this, the 3D GPU path wrote the bounding-box volume as ConvexArea (so Solidity was
Extent) and the plain volume as FilledArea.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import ndimage
from skimage.measure import regionprops

cp = pytest.importorskip("cupy")

from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _compute_sizeshape_3d_gpu  # noqa: E402

pytestmark = pytest.mark.usefixtures("skip_if_no_gpu")


def _volume(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=(24, 64, 64)), (1.5, 3, 3))
    labels, _ = ndimage.label(field > 0.05)
    labels = labels.astype(np.int32)
    labels[(rng.random(labels.shape) < 0.02) & (labels > 0)] = 0
    labels[10:14, 30:34, 2:9] = labels.max() + 1  # a solid box ...
    labels[11:13, 31:33, 4:7] = labels.max() + 1  # ... with another label inside it
    labels[3, 50:55, 50:60] = labels.max() + 1  # a flat object
    return labels


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [0, 1])
def test_gpu_sizeshape_convex_solidity_filled_match_skimage(seed):
    m = _volume(seed)
    result = _compute_sizeshape_3d_gpu(cp.asarray(m))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        props = regionprops(m)
        ref = {
            k: np.array([getattr(p, k) for p in props], dtype=float) for k in ("area_convex", "area_filled", "solidity")
        }

    np.testing.assert_array_equal(cp.asnumpy(result["ConvexArea"]), ref["area_convex"])
    np.testing.assert_array_equal(cp.asnumpy(result["FilledArea"]), ref["area_filled"])
    np.testing.assert_array_equal(cp.asnumpy(result["Solidity"]), ref["solidity"])  # inf for the flat object
    assert not np.array_equal(cp.asnumpy(result["Solidity"]), cp.asnumpy(result["Extent"]))


@pytest.mark.gpu
@pytest.mark.parametrize("y0", [0, 10_000])
def test_gpu_axis_lengths_match_skimage_far_from_the_origin(y0):
    """Float32 second moments lost precision above 4096 px: at y = 10000 the small
    blob's MinorAxisLength came out 28% short. A flat object must still get 0."""
    rng = np.random.default_rng(0)
    blob = rng.random((5, 6, 7)) > 0.35
    m = np.zeros((6, y0 + 9, 12), np.int32)
    m[0:5, y0 + 2 : y0 + 8, 2:9][blob] = 1
    m[1, y0, 0:11] = 2  # one voxel thick in z and y

    result = _compute_sizeshape_3d_gpu(cp.asarray(m))
    props = regionprops(m)

    for key, attr in (("MajorAxisLength", "axis_major_length"), ("MinorAxisLength", "axis_minor_length")):
        ref = np.array([getattr(p, attr) for p in props])
        np.testing.assert_allclose(cp.asnumpy(result[key]), ref, rtol=1e-9, atol=1e-9, err_msg=key)
    assert cp.asnumpy(result["MinorAxisLength"])[1] == 0.0


@pytest.mark.gpu
def test_gpu_sizeshape_skips_filled_area_when_not_requested():
    result = _compute_sizeshape_3d_gpu(cp.asarray(_volume(0)), include_filled=False)

    assert "FilledArea" not in result
    assert "ConvexArea" in result


@pytest.mark.gpu
def test_gpu_filled_area_matches_skimage_on_many_volumes():
    """The union-find flatten pass once raced: a voxel could keep a stale non-root parent and
    be counted in a neighbouring region, leaving a hole a voxel or two short in about one
    run in three. At this size the old kernel got 4-8 of the 20 volumes wrong on every run."""
    from bfs2.features.cp_measure_gpu.convex_filled_3d import filled_areas

    for seed in range(20):
        rng = np.random.default_rng(seed)
        field = ndimage.gaussian_filter(rng.normal(size=(40, 160, 160)), (1.2, 2.5, 2.5))
        m, _ = ndimage.label(field > 0.05)
        m = m.astype(np.int32)
        m[(rng.random(m.shape) < 0.03) & (m > 0)] = 0
        labels = np.unique(m)[1:]
        volume = np.bincount(m.ravel())[labels].astype(float)

        got = filled_areas(cp.asarray(m), cp.asarray(labels), cp.asarray(volume), cp).get()

        np.testing.assert_array_equal(got, [p.area_filled for p in regionprops(m)], err_msg=f"seed {seed}")


@pytest.mark.gpu
def test_gpu_region_edge_table_regrows_when_too_small(monkeypatch):
    """A table too small for the region pairs must overflow fast and be rebuilt, not scan."""
    from bfs2.features.cp_measure_gpu import convex_filled_3d as cf

    monkeypatch.setattr(cf, "_EDGE_SLOTS_PER_REGION", 0)
    monkeypatch.setattr(cf, "_EDGE_MIN_TABLE_BITS", 4)  # 16 slots: far fewer than the pairs below
    m = _volume(0)
    labels = np.unique(m)[1:]
    volume = np.bincount(m.ravel())[labels].astype(float)

    got = cf.filled_areas(cp.asarray(m), cp.asarray(labels), cp.asarray(volume), cp).get()

    np.testing.assert_array_equal(got, [p.area_filled for p in regionprops(m)])


@pytest.mark.gpu
def test_gpu_region_edges_handle_one_region_touching_many():
    """One region adjacent to ~1,000 lower-numbered regions: its pairs share a region id.

    The edge hash once indexed by the higher id alone, so all those pairs started at one
    slot, overflowed the probe limit on every retry and grew the table without end.
    """
    from bfs2.features.cp_measure_gpu.convex_filled_3d import filled_areas

    m = np.zeros((8, 66, 66), np.int32)
    small = np.arange(1, 32 * 32 + 1, dtype=np.int32).reshape(32, 32)
    m[1:3, 1:65, 1:65] = np.kron(small, np.ones((2, 2), np.int32))  # 1,024 small labels first in raster order ...
    m[3:7, 1:65, 1:65] = 2000  # ... then one slab touching all of them
    m[4:6, 30:34, 30:34] = 0  # with a cavity inside it to fill
    labels = np.unique(m)[1:]
    volume = np.bincount(m.ravel())[labels].astype(float)

    got = filled_areas(cp.asarray(m), cp.asarray(labels), cp.asarray(volume), cp).get()

    expected = [p.area_filled for p in regionprops(m)]
    assert expected[-1] == volume[-1] + 2 * 4 * 4  # the slab's cavity
    np.testing.assert_array_equal(got, expected)
