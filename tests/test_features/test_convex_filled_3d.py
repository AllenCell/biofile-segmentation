"""3D ConvexArea / FilledArea must equal skimage regionprops, object for object.

skimage is what cp_measure's CPU path reports, so these are the values the GPU path has
to reproduce. The numpy backend runs the same algorithms as the GPU kernels; the GPU twin
is checked against skimage in ``test_convex_filled_3d_gpu.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import ConvexHull
from skimage.measure import regionprops

from bfs2.features.cp_measure_gpu.convex_filled_3d import (
    convex_areas,
    filled_areas,
    hull_candidates,
    hull_set,
)


def _edge_cases() -> np.ndarray:
    m = np.zeros((24, 40, 40), np.int32)
    zz, yy, xx = np.mgrid[:24, :40, :40]
    r = np.sqrt(((zz - 11) * 1.5) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2)
    m[(r < 9) & (r >= 5)] = 1  # hollow shell
    m[r < 2] = 2  # a label inside label 1's cavity
    m[2:8, 2:6, 28:36] = 3
    m[2:8, 6:10, 28:36] = 4  # touches label 3
    m[0:5, 30:40, 30:40] = 5  # touches the volume border
    m[12, 30:34, 2:9] = 6  # flat: one z-plane
    m[15:19, 36, 20] = 7  # a line
    m[22, 2, 2] = 8  # a single voxel
    m[14:20, 20:28, 26:34] = 9
    m[16:18, 22:26, 28:32] = 0  # cube with a cavity
    m[17, 23, 29] = 10  # one piece of label 10 inside 9's cavity ...
    m[20:23, 30:34, 20:24] = 10  # ... and one outside it
    m[3:9, 24:32, 2:4] = 11
    m[3:9, 24:32, 8:10] = 11
    m[3:9, 24:26, 4:8] = 11
    m[3:9, 30:32, 4:8] = 11  # a tube: a tunnel, not a cavity ...
    m[3:5, 26:30, 4:8] = 11
    m[7:9, 26:30, 4:8] = 11  # ... capped at both ends: now a cavity
    return m


def _blobs(seed: int, shape: tuple[int, int, int] = (16, 36, 36)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=shape), (1.2, 2.5, 2.5))
    labels, _ = ndimage.label(field > 0.05)
    labels = labels.astype(np.int32)
    labels[(rng.random(shape) < 0.02) & (labels > 0)] = 0  # pin-holes: small cavities
    return labels


def _reference(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # skimage warns on the flat objects it reports as 0
        props = regionprops(m)
        labels = np.array([p.label for p in props])
        return (
            labels,
            np.array([p.area for p in props], dtype=float),
            np.array([p.area_convex for p in props], dtype=float),
            np.array([p.area_filled for p in props], dtype=float),
        )


@pytest.mark.unit
@pytest.mark.parametrize("make", [_edge_cases, lambda: _blobs(0), lambda: _blobs(1)], ids=["edges", "blobs0", "blobs1"])
def test_convex_and_filled_areas_match_skimage_for_every_object(make):
    m = make()
    labels, volume, ref_convex, ref_filled = _reference(m)

    np.testing.assert_array_equal(convex_areas(m, labels, np), ref_convex)
    np.testing.assert_array_equal(filled_areas(m, labels, volume, np), ref_filled)


@pytest.mark.unit
def test_edge_cases_exercise_holes_and_flat_objects():
    """Guard the fixture: it must contain the cases the parity test is meant to cover."""
    _, volume, convex, filled = _reference(_edge_cases())
    assert (convex == 0).sum() == 3  # plane, line and single voxel
    assert (filled > volume).sum() >= 3  # shell (nested label), cube (other label's piece), capped tube


@pytest.mark.unit
def test_label_nested_in_a_cavity_counts_as_filled():
    m = np.zeros((9, 9, 9), np.int32)
    m[1:8, 1:8, 1:8] = 1
    m[3:6, 3:6, 3:6] = 0
    m[4, 4, 4] = 2  # label 2 sits inside label 1's cavity
    labels = np.array([1, 2])
    volume = np.bincount(m.ravel())[labels].astype(float)

    filled = filled_areas(m, labels, volume, np)

    assert filled.tolist() == [7**3, 1]


@pytest.mark.unit
def test_cavity_open_to_the_volume_border_is_not_a_hole():
    m = np.zeros((7, 7, 7), np.int32)
    m[:, 1:6, 1:6] = 1
    m[:, 2:5, 2:5] = 0  # a shaft through the whole volume: reaches the border at both ends
    labels = np.array([1])
    volume = np.array([float((m == 1).sum())])

    assert filled_areas(m, labels, volume, np).tolist() == volume.tolist()


@pytest.mark.unit
def test_flat_object_has_zero_convex_area_like_skimage():
    m = np.zeros((5, 8, 8), np.int32)
    m[2, 2:5, 2:6] = 1

    hulls = hull_set(*hull_candidates(m, np), np.array([1]))

    assert len(hulls.triangles) == 0 and hulls.extent.tolist() == [[0, 0, 0]]
    assert convex_areas(m, np.array([1]), np).tolist() == [0.0]


@pytest.mark.unit
def test_hull_candidates_keep_every_hull_vertex():
    m = _blobs(2)
    cand_labels, cand_points = hull_candidates(m, np, slab=5)  # slab smaller than depth: crosses slab seams

    for lab in np.unique(m)[1:]:
        voxels = np.argwhere(m == lab)
        if len(voxels) < 4 or np.linalg.matrix_rank(voxels - voxels[0]) < 3:
            continue
        vertices = {tuple(v) for v in voxels[ConvexHull(voxels.astype(float)).vertices]}
        kept = {tuple(p) for p in cand_points[cand_labels == lab]}
        assert vertices <= kept, f"label {lab} lost hull vertices"
        assert len(kept) < len(voxels) or len(voxels) < 30


@pytest.mark.unit
def test_hull_candidates_are_in_raster_order_within_each_label():
    """skimage feeds qhull its voxels in raster order; the candidates keep that order."""
    m = _blobs(3)
    cand_labels, cand_points = hull_candidates(m, np, slab=4)
    raster = np.ravel_multi_index(cand_points.T, m.shape)
    for lab in np.unique(cand_labels):
        assert np.all(np.diff(raster[cand_labels == lab]) > 0)
