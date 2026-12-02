import numpy as np
import pytest

from bfs2.training.labelfree_shape_eval import (
    MITOTIC_CLASSES,
    descriptors,
    mean_surface_distance,
    shape_rows,
    summarize,
)

VOX = (0.5, 0.15, 0.15)


def _blobs():
    z, y, x = np.mgrid[0:20, 0:60, 0:60]
    sphere = ((z - 10) ** 2 / 16 + (y - 30) ** 2 / 100 + (x - 30) ** 2 / 100) < 1
    rod = ((z - 10) ** 2 / 16 + (y - 30) ** 2 / 16 + (x - 30) ** 2 / 400) < 1
    return sphere, rod


@pytest.mark.unit
def test_elongation_separates_round_from_elongated():
    sphere, rod = _blobs()
    assert descriptors(rod, VOX)[0] > descriptors(sphere, VOX)[0] * 2


@pytest.mark.unit
def test_elongation_is_scale_free_not_volume_driven():
    """The whole point: a bigger round object must not read as more elongated."""
    z, y, x = np.mgrid[0:20, 0:60, 0:60]
    small = ((z - 10) ** 2 / 4 + (y - 30) ** 2 / 25 + (x - 30) ** 2 / 25) < 1
    big = ((z - 10) ** 2 / 16 + (y - 30) ** 2 / 100 + (x - 30) ** 2 / 100) < 1
    assert abs(descriptors(small, VOX)[0] - descriptors(big, VOX)[0]) < 0.35


@pytest.mark.unit
def test_surface_distance_is_zero_for_identical_objects():
    sphere, _ = _blobs()
    assert mean_surface_distance(sphere, sphere, VOX) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
def test_recovery_is_low_when_a_round_shape_is_predicted_for_a_mitotic_object():
    """This is the production failure mode: an interphase-shaped blob at a mitotic site."""
    sphere, rod = _blobs()
    rows = shape_rows(
        np.where(rod, 1, 0).astype(np.int32), np.where(sphere, 1, 0).astype(np.int32), {1: "telophase"}, VOX, volume="v"
    )
    rows += shape_rows(
        np.where(sphere, 2, 0).astype(np.int32),
        np.where(sphere, 2, 0).astype(np.int32),
        {2: "interphase"},
        VOX,
        volume="v",
    )
    s = summarize(rows)
    assert set(s.population) == {"mitotic", "interphase"}
    assert "elongation_recovery_pct" in s
    assert s.elongation_recovery_pct.iloc[0] < 100.0


@pytest.mark.unit
def test_summarize_is_empty_without_rows():
    assert summarize([]).empty


@pytest.mark.unit
def test_mitotic_classes_excludes_interphase_and_apoptotic():
    assert "interphase" not in MITOTIC_CLASSES and "apoptotic" not in MITOTIC_CLASSES
    assert {"telophase", "anaphase", "metaphase"} <= MITOTIC_CLASSES


@pytest.mark.unit
def test_solidity_is_near_one_for_a_solid_ellipsoid():
    """A uniform solid ellipsoid is its own inertia-equivalent ellipsoid; solidity must read ~1."""
    sphere, rod = _blobs()
    assert descriptors(sphere, VOX)[1] == pytest.approx(1.0, abs=0.1)
    assert descriptors(rod, VOX)[1] == pytest.approx(1.0, abs=0.1)


@pytest.mark.unit
def test_matched_prediction_is_measured_over_its_own_extent_not_the_gold_box():
    """A rod predicted where gold is a sphere must read as a rod, not as the sphere-shaped
    slice of it that falls inside the gold bounding box."""
    sphere, rod = _blobs()
    rows = shape_rows(
        np.where(sphere, 1, 0).astype(np.int32), np.where(rod, 1, 0).astype(np.int32), {1: "interphase"}, VOX
    )
    assert rows[0]["pred_elongation"] == pytest.approx(descriptors(rod, VOX)[0], rel=1e-6)
    # the rod's overhang past the sphere counts: same value as the full-volume distance
    assert rows[0]["surface_distance_um"] == pytest.approx(mean_surface_distance(sphere, rod, VOX), rel=1e-6)


@pytest.mark.unit
def test_summarize_returns_empty_frame_when_neither_population_is_present():
    sphere, _ = _blobs()
    rows = shape_rows(
        np.where(sphere, 1, 0).astype(np.int32), np.where(sphere, 1, 0).astype(np.int32), {1: "apoptotic"}, VOX
    )
    assert summarize(rows).empty
