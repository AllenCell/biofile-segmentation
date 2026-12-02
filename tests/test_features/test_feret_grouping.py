"""Feret diameters gather each object's pixels from one sort, not a full-projection compare.

``_compute_feret_for_projection`` ran ``np.argwhere(projection == label)`` per object --
O(objects x pixels). The coordinates now come from one stable sort of the foreground, in
the same C order, and the hull/caliper code is unchanged, so the diameters are identical.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")
pytest.importorskip("scipy")

from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _compute_feret_for_projection  # noqa: E402


def _feret_reference(projection, unique_labels):
    """The removed loop, verbatim."""
    from scipy.spatial import ConvexHull

    nobjects = len(unique_labels)
    min_feret = np.zeros(nobjects, dtype=np.float64)
    max_feret = np.zeros(nobjects, dtype=np.float64)
    for i, label in enumerate(unique_labels):
        obj_mask = projection == label
        coords = np.argwhere(obj_mask)
        if len(coords) < 3:
            if len(coords) == 2:
                dist = np.linalg.norm(coords[0].astype(float) - coords[1].astype(float))
                min_feret[i] = dist
                max_feret[i] = dist
            elif len(coords) == 1:
                min_feret[i] = 1.0
                max_feret[i] = 1.0
            continue
        try:
            hull = ConvexHull(coords)
            hull_pts = coords[hull.vertices].astype(np.float64)
        except Exception:  # noqa: BLE001 - verbatim reference
            dists = np.sqrt(np.sum((coords[:, None] - coords[None, :]) ** 2, axis=2))
            max_feret[i] = np.max(dists)
            min_feret[i] = max_feret[i]
            continue
        n = len(hull_pts)
        if n < 2:
            min_feret[i] = 1.0
            max_feret[i] = 1.0
            continue
        dists = np.sqrt(np.sum((hull_pts[:, None] - hull_pts[None, :]) ** 2, axis=2))
        max_feret[i] = np.max(dists)
        min_width = np.inf
        for j in range(n):
            edge = hull_pts[(j + 1) % n] - hull_pts[j]
            edge_len = np.linalg.norm(edge)
            if edge_len == 0:
                continue
            normal = np.array([-edge[1], edge[0]]) / edge_len
            projections = hull_pts @ normal
            width = np.max(projections) - np.min(projections)
            min_width = min(min_width, width)
        min_feret[i] = min_width if np.isfinite(min_width) else max_feret[i]
    return min_feret, max_feret


def _projection(seed=0):
    rng = np.random.default_rng(seed)
    proj = np.zeros((60, 64), dtype=np.int32)
    for k in range(1, 40):
        y, x = rng.integers(0, 60), rng.integers(0, 64)
        h, w = rng.integers(1, 9, 2)
        proj[y : y + h, x : x + w] = k  # later objects occlude earlier ones
    proj[5, 5] = 50  # one pixel
    proj[9, 9:11] = 51  # two pixels
    proj[20, 30:40] = 52  # collinear: degenerate hull
    return proj


@pytest.mark.unit
def test_feret_diameters_are_bit_identical():
    """Test min/max Feret for every object, incl. fully occluded, 1-, 2-pixel and collinear ones."""
    proj = _projection()
    labels = np.arange(1, 54, dtype=np.int32)  # 53 is absent; some others are fully occluded
    got = _compute_feret_for_projection(proj, labels)
    want = _feret_reference(proj, labels)
    for g, w in zip(got, want, strict=True):
        assert np.array_equal(g.view(np.uint64), w.view(np.uint64))
    assert got[1][labels == 53] == 0.0


class _NoFullCompare(np.ndarray):
    """A projection that refuses ``projection == label``: the O(objects x pixels) step."""

    def __eq__(self, other):
        if np.isscalar(other) or getattr(other, "ndim", 1) == 0:
            raise AssertionError("full-projection compare per object")
        return super().__eq__(other)

    __hash__ = None


@pytest.mark.unit
def test_feret_does_not_compare_the_whole_projection_per_object():
    """Test that per-object pixels come from the grouped foreground, not projection == label."""
    proj = _projection().view(_NoFullCompare)
    labels = np.arange(1, 53, dtype=np.int32)
    got = _compute_feret_for_projection(proj, labels)
    want = _feret_reference(np.asarray(proj), labels)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
