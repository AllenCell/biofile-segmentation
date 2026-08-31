"""Tests for the 3D moment features that close the GPU/CPU schema gap (#654).

cp_measure's CPU size/shape returns 212 features for a 3D mask; the GPU port
implemented 20. The 192 missing ones only appeared when the CPU fallback ran, so
a feature table had 712 or 976 columns depending on how much GPU memory happened
to be free. These tests pin the GPU implementation to the CPU one.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.features.cp_measure_gpu.sizeshape_moments import (
    MOMENT_ORDERS,
    compute_moments_3d,
    moment_feature_names,
)


def _labelled_volume():
    masks = np.zeros((10, 28, 28), dtype=np.int32)
    masks[1:5, 3:9, 3:9] = 1  # box
    masks[6:9, 12:20, 14:24] = 2  # larger box
    zz, yy, xx = np.ogrid[0:10, 0:28, 0:28]
    masks[((zz - 5) ** 2 / 9 + (yy - 22) ** 2 / 16 + (xx - 5) ** 2 / 16) <= 1] = 3  # ellipsoid
    return masks


def _bbox_min(masks, labels):
    zmin = np.zeros(int(labels.max()) + 1)
    ymin, xmin = zmin.copy(), zmin.copy()
    for label in labels:
        z, y, x = np.nonzero(masks == label)
        zmin[label], ymin[label], xmin[label] = z.min(), y.min(), x.min()
    return zmin, ymin, xmin


@pytest.mark.unit
def test_moment_orders_match_cp_measures_emitted_set():
    """Test the order set, which decides the column NAMES a classifier is keyed on.

    cp_measure emits every (p, q, r) in 0..3 EXCEPT (0, 3, *) -- 60, not 64.
    """
    assert len(MOMENT_ORDERS) == 60
    assert (0, 3, 0) not in MOMENT_ORDERS
    assert (3, 3, 3) in MOMENT_ORDERS
    assert len(moment_feature_names()) == 192


@pytest.mark.unit
def test_moments_match_cp_measure_cpu_exactly():
    """Test every moment feature against cp_measure, the reference implementation."""
    pytest.importorskip("cp_measure")
    from cp_measure.core.measureobjectsizeshape import get_sizeshape

    masks = _labelled_volume()
    labels = np.array([1, 2, 3])
    cpu = get_sizeshape(masks, np.zeros(masks.shape, np.float32), True, True, (1.0, 1.0, 1.0))
    got = compute_moments_3d(masks, _bbox_min(masks, labels), labels, 3, np)

    # Tolerance scaled to the raw-moment magnitude: central moments are derived
    # algebraically from raw moments of order 1e8, so a symmetric object whose
    # true value is 0 lands within cancellation noise rather than exactly on it.
    scale = max(float(np.abs(np.asarray(cpu["SpatialMoment_3_3_3"], float)).max()), 1.0)
    for name in moment_feature_names():
        expected = np.asarray(cpu[name], dtype=float)
        actual = np.asarray(got[name], dtype=float)
        assert np.allclose(expected, actual, rtol=1e-6, atol=1e-9 * scale, equal_nan=True), name


@pytest.mark.unit
def test_first_central_moment_is_zero_by_definition():
    """Test that mu_100 vanishes -- the check that caught a dropped expansion term.

    The binomial expansion of a central moment needs every raw moment M_ijk with
    i<=p, j<=q, k<=r, including the (0, 3, *) orders cp_measure never emits.
    Computing only the emitted set left mu_1_3_0 equal to the RAW moment instead
    of zero, which this asserts directly.
    """
    masks = np.zeros((8, 20, 20), dtype=np.int32)
    masks[2:6, 4:12, 4:12] = 1
    labels = np.array([1])
    got = compute_moments_3d(masks, _bbox_min(masks, labels), labels, 1, np)

    for name in (
        "CentralMoment_1_0_0",
        "CentralMoment_0_1_0",
        "CentralMoment_0_0_1",
        "CentralMoment_1_3_0",
        "CentralMoment_1_1_0",
    ):
        assert abs(float(got[name][0])) < 1e-6, f"{name} should vanish for a symmetric object"


@pytest.mark.unit
def test_normalized_moments_below_order_two_are_nan():
    """Test the scikit-image convention the CPU path follows.

    A normalised moment is a scale-invariant SHAPE descriptor; at total order 0
    or 1 it degenerates to a constant or to zero-by-construction and carries no
    shape information, so it is NaN rather than a number.
    """
    masks = np.zeros((6, 16, 16), dtype=np.int32)
    masks[1:5, 3:9, 3:9] = 1
    labels = np.array([1])
    got = compute_moments_3d(masks, _bbox_min(masks, labels), labels, 1, np)

    assert np.isnan(got["NormalizedMoment_0_0_0"][0])
    assert np.isnan(got["NormalizedMoment_1_0_0"][0])
    assert not np.isnan(got["NormalizedMoment_2_0_0"][0])


@pytest.mark.unit
def test_moments_use_bounding_box_local_coordinates():
    """Test cp_measure's convention: moments are taken over the CROPPED object.

    A 4x6x6 box at z=1..4 has mean (z - zmin) = 1.5, so SpatialMoment_1_0_0 is
    1.5 * volume. Using global z would give 2.5 * volume and every moment
    feature would be silently wrong.
    """
    masks = np.zeros((8, 16, 16), dtype=np.int32)
    masks[1:5, 3:9, 3:9] = 1
    labels = np.array([1])
    got = compute_moments_3d(masks, _bbox_min(masks, labels), labels, 1, np)

    volume = 4 * 6 * 6
    assert float(got["SpatialMoment_0_0_0"][0]) == pytest.approx(volume)
    assert float(got["SpatialMoment_1_0_0"][0]) == pytest.approx(1.5 * volume)


@pytest.mark.unit
def test_inertia_eigenvalues_are_descending_and_finite():
    """Test the batched eigendecomposition ordering, matching skimage."""
    masks = _labelled_volume()
    labels = np.array([1, 2, 3])
    got = compute_moments_3d(masks, _bbox_min(masks, labels), labels, 3, np)

    e0, e1, e2 = (got[f"InertiaTensorEigenvalues_{i}"] for i in range(3))
    assert np.all(np.isfinite(e0)) and np.all(np.isfinite(e2))
    assert np.all(e0 >= e1 - 1e-9) and np.all(e1 >= e2 - 1e-9)
