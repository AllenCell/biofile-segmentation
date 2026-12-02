"""Unit tests for bfs2.tracking.plausibility_gates module.

Tests cover:
- check_plausible_link function for single-frame links
- check_plausible_link_gap function for gap-closing links
- estimate_volume_threshold function
- Z-scaling and anisotropy handling
"""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest

from bfs2.tracking.plausibility_gates import (
    check_plausible_link,
    check_plausible_link_gap,
    estimate_volume_threshold,
)

# ============================================================================
# Test Fixtures
# ============================================================================


@dataclass
class MockNucleus:
    """Mock Nucleus object for testing."""

    label_id: int = 1
    centroid: tuple[float, float, float] | None = (5.0, 50.0, 50.0)
    area: int = 1000
    track_id: int | None = None


@pytest.fixture
def nearby_nuclei():
    """Create pair of nearby nuclei."""
    prev = MockNucleus(centroid=(5.0, 50.0, 50.0))
    curr = MockNucleus(centroid=(5.0, 55.0, 55.0))
    return prev, curr


@pytest.fixture
def distant_nuclei():
    """Create pair of distant nuclei."""
    prev = MockNucleus(centroid=(5.0, 50.0, 50.0))
    curr = MockNucleus(centroid=(5.0, 200.0, 200.0))
    return prev, curr


@pytest.fixture
def z_separated_nuclei():
    """Create pair of nuclei separated mainly in Z."""
    prev = MockNucleus(centroid=(5.0, 50.0, 50.0))
    curr = MockNucleus(centroid=(15.0, 50.0, 50.0))  # 10 Z-slices apart
    return prev, curr


# ============================================================================
# check_plausible_link Tests
# ============================================================================


class TestCheckPlausibleLink:
    """Tests for check_plausible_link function."""

    @pytest.mark.unit
    def test_nearby_nuclei_plausible(self, nearby_nuclei):
        """Test that nearby nuclei are considered plausible."""
        prev, curr = nearby_nuclei

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=2.0,
            max_z_step=None,
            z_scale=3.125,
        )

        assert result is True

    @pytest.mark.unit
    def test_distant_nuclei_implausible(self, distant_nuclei):
        """Test that distant nuclei are considered implausible."""
        prev, curr = distant_nuclei

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=2.0,
            max_z_step=None,
            z_scale=3.125,
        )

        assert result is False

    @pytest.mark.unit
    def test_z_step_constraint(self, z_separated_nuclei):
        """Test that z_step constraint is enforced."""
        prev, curr = z_separated_nuclei

        # With strict z_step limit
        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=10.0,  # Large to not limit by 3D distance
            max_z_step=5.0,  # But Z-step of 10 exceeds this
            z_scale=1.0,  # Use 1.0 so distance doesn't limit
        )

        assert result is False

    @pytest.mark.unit
    def test_z_step_none_disabled(self, z_separated_nuclei):
        """Test that z_step check is disabled when None."""
        prev, curr = z_separated_nuclei

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=10.0,
            max_z_step=None,  # Disabled
            z_scale=1.0,
        )

        assert result is True

    @pytest.mark.unit
    def test_z_scaling_affects_distance(self):
        """Test that z_scale affects 3D distance calculation."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(10.0, 0.0, 0.0))  # 10 Z-slices apart

        # With z_scale=1, distance = 10
        # With z_scale=3, distance = 30

        # Should be plausible with low z_scale
        result_low_scale = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=20.0,
            search_radius=50.0,
            max_jump_factor=1.0,  # Jump limit = 20
            max_z_step=None,
            z_scale=1.0,  # Distance = 10 < 20
        )
        assert result_low_scale is True

        # Should be implausible with high z_scale
        result_high_scale = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=20.0,
            search_radius=50.0,
            max_jump_factor=1.0,  # Jump limit = 20
            max_z_step=None,
            z_scale=3.0,  # Distance = 30 > 20
        )
        assert result_high_scale is False

    @pytest.mark.unit
    def test_none_centroid_returns_false(self):
        """Test that None centroid returns False."""
        prev = MockNucleus(centroid=None)
        curr = MockNucleus(centroid=(5.0, 50.0, 50.0))

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=2.0,
            max_z_step=None,
            z_scale=3.125,
        )

        assert result is False

    @pytest.mark.unit
    def test_both_none_centroids_returns_false(self):
        """Test that both None centroids returns False."""
        prev = MockNucleus(centroid=None)
        curr = MockNucleus(centroid=None)

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=2.0,
            max_z_step=None,
            z_scale=3.125,
        )

        assert result is False

    @pytest.mark.unit
    def test_search_radius_fallback(self):
        """Test that search_radius is used when avg_diameter is None."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(0.0, 20.0, 0.0))

        # With search_radius=50 and max_jump_factor=1, jump_limit=50
        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=None,  # None - use search_radius
            search_radius=50.0,
            max_jump_factor=1.0,
            max_z_step=None,
            z_scale=1.0,
        )

        assert result is True

    @pytest.mark.unit
    def test_identical_position(self):
        """Test identical position nuclei."""
        prev = MockNucleus(centroid=(5.0, 50.0, 50.0))
        curr = MockNucleus(centroid=(5.0, 50.0, 50.0))

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=0.1,  # Even tiny factor should pass
            max_z_step=0.1,
            z_scale=3.125,
        )

        assert result is True

    @pytest.mark.unit
    def test_minimum_jump_limit(self):
        """Test that jump_limit has minimum of 1.0."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(0.0, 0.5, 0.0))

        # Even with tiny diameter and factor, jump_limit >= 1.0
        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=0.01,
            search_radius=0.01,
            max_jump_factor=0.01,
            max_z_step=None,
            z_scale=1.0,
        )

        assert result is True  # Distance 0.5 < min jump_limit 1.0


# ============================================================================
# check_plausible_link_gap Tests
# ============================================================================


class TestCheckPlausibleLinkGap:
    """Tests for check_plausible_link_gap function."""

    @pytest.mark.unit
    def test_2_frame_gap_relaxed(self):
        """Test that 2-frame gap has relaxed constraints."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(0.0, 50.0, 0.0))

        # Single frame would reject (distance 50 > 1 * 30 = 30)
        single_frame = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,
            max_z_step=None,
            z_scale=1.0,
        )
        assert single_frame is False

        # 2-frame gap should accept (distance 50 < 2 * 30 = 60)
        gap_2_frames = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,
            max_z_step=None,
            z_scale=1.0,
            frames_spanned=2,
        )
        assert gap_2_frames is True

    @pytest.mark.unit
    def test_z_step_scaled_by_frames(self):
        """Test that z_step limit is scaled by frames_spanned."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(10.0, 0.0, 0.0))  # 10 Z-slices

        # max_z_step=5 normally rejects
        single_frame = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=100.0,
            search_radius=100.0,
            max_jump_factor=10.0,
            max_z_step=5.0,
            z_scale=1.0,
        )
        assert single_frame is False

        # 3-frame gap: scaled_z_limit = 5 * 3 = 15 > 10
        gap_3_frames = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=100.0,
            search_radius=100.0,
            max_jump_factor=10.0,
            max_z_step=5.0,
            z_scale=1.0,
            frames_spanned=3,
        )
        assert gap_3_frames is True

    @pytest.mark.unit
    def test_1_frame_span_default(self):
        """Test default 1-frame behavior when frames_spanned=1."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(0.0, 20.0, 0.0))

        result = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,
            max_z_step=None,
            z_scale=1.0,
            frames_spanned=1,
        )

        # Same as single-frame check
        assert result is True

    @pytest.mark.unit
    def test_none_centroid_returns_false(self):
        """Test that None centroid returns False."""
        prev = MockNucleus(centroid=None)
        curr = MockNucleus(centroid=(5.0, 50.0, 50.0))

        result = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=2.0,
            max_z_step=None,
            z_scale=3.125,
            frames_spanned=2,
        )

        assert result is False

    @pytest.mark.unit
    def test_large_gap_very_relaxed(self):
        """Test that large gaps have very relaxed constraints."""
        prev = MockNucleus(centroid=(0.0, 0.0, 0.0))
        curr = MockNucleus(centroid=(0.0, 100.0, 100.0))  # ~141 pixels

        # 5-frame gap: jump_limit = 5 * 1.0 * 30 = 150 > 141
        result = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,
            max_z_step=None,
            z_scale=1.0,
            frames_spanned=5,
        )

        assert result is True


# ============================================================================
# estimate_volume_threshold Tests
# ============================================================================


class TestEstimateVolumeThreshold:
    """Tests for estimate_volume_threshold function."""

    @pytest.mark.unit
    def test_median_based_threshold(self):
        """Test that threshold is 10% of median volume."""
        nuclei = [
            MockNucleus(area=1000),
            MockNucleus(area=1200),
            MockNucleus(area=800),
            MockNucleus(area=1100),
            MockNucleus(area=900),
        ]

        threshold = estimate_volume_threshold(nuclei)

        # Median of [800, 900, 1000, 1100, 1200] is 1000
        # 10% of 1000 = 100
        assert threshold == pytest.approx(100.0, abs=1.0)

    @pytest.mark.unit
    def test_empty_list_default(self):
        """Test that empty list returns default threshold."""
        nuclei = []

        threshold = estimate_volume_threshold(nuclei)

        # Default is 1000.0 * 0.1 = 100.0
        assert threshold == 100.0

    @pytest.mark.unit
    def test_zero_volume_filtered(self):
        """Test that zero volumes are filtered out."""
        nuclei = [
            MockNucleus(area=0),
            MockNucleus(area=0),
            MockNucleus(area=500),
            MockNucleus(area=0),
            MockNucleus(area=500),
        ]

        threshold = estimate_volume_threshold(nuclei)

        # Only [500, 500] are valid, median = 500
        # 10% of 500 = 50
        assert threshold == pytest.approx(50.0, abs=1.0)

    @pytest.mark.unit
    def test_single_nucleus(self):
        """Test threshold with single nucleus."""
        nuclei = [MockNucleus(area=2000)]

        threshold = estimate_volume_threshold(nuclei)

        # Median of [2000] is 2000, 10% = 200
        assert threshold == pytest.approx(200.0, abs=1.0)

    @pytest.mark.unit
    def test_large_volumes(self):
        """Test with large volume values."""
        nuclei = [
            MockNucleus(area=100000),
            MockNucleus(area=120000),
            MockNucleus(area=110000),
        ]

        threshold = estimate_volume_threshold(nuclei)

        # Median = 110000, 10% = 11000
        assert threshold == pytest.approx(11000.0, abs=100.0)


# ============================================================================
# Integration Tests
# ============================================================================


class TestPlausibilityGatesIntegration:
    """Integration tests combining plausibility functions."""

    @pytest.mark.unit
    def test_typical_tracking_scenario(self):
        """Test typical tracking scenario with reasonable parameters."""
        # Simulate 40x water immersion microscopy
        # voxel_size_xy = 0.163 um, voxel_size_z = 0.5 um
        z_scale = 0.5 / 0.163  # ~3.07

        # Average nucleus diameter ~10um = ~61 pixels
        avg_diameter = 10 / 0.163

        prev = MockNucleus(centroid=(10.0, 256.0, 256.0))
        # Typical cell movement: ~2um/frame = ~12 pixels
        curr = MockNucleus(centroid=(10.0, 268.0, 256.0))

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=avg_diameter,
            search_radius=100.0,
            max_jump_factor=1.8,
            max_z_step=6.0,
            z_scale=z_scale,
        )

        assert result is True

    @pytest.mark.unit
    def test_implausible_teleport(self):
        """Test that obvious teleports are rejected."""
        prev = MockNucleus(centroid=(10.0, 100.0, 100.0))
        curr = MockNucleus(centroid=(10.0, 400.0, 400.0))  # Jump of ~424 pixels

        result = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=60.0,
            search_radius=100.0,
            max_jump_factor=1.8,  # Max jump = 108 pixels
            max_z_step=6.0,
            z_scale=3.0,
        )

        assert result is False

    @pytest.mark.unit
    def test_gap_closing_after_occlusion(self):
        """Test gap closing after temporary occlusion."""
        prev = MockNucleus(centroid=(10.0, 100.0, 100.0))
        # Cell moves ~12 pixels/frame for 3 frames = ~36 pixels
        curr = MockNucleus(centroid=(10.0, 130.0, 110.0))

        # Would fail single frame check
        single = check_plausible_link(
            prev_nucleus=prev,
            curr_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,  # Max = 30
            max_z_step=None,
            z_scale=1.0,
        )
        assert single is False

        # Should pass gap closing
        gap = check_plausible_link_gap(
            prev_nucleus=prev,
            next_nucleus=curr,
            avg_diameter=30.0,
            search_radius=50.0,
            max_jump_factor=1.0,  # Max = 3 * 30 = 90
            max_z_step=None,
            z_scale=1.0,
            frames_spanned=3,
        )
        assert gap is True


# ============================================================================
# Centroid z quantisation allowance
# ============================================================================


def _z_pair(dz_slices: float):
    return MockNucleus(centroid=(10.0, 50.0, 50.0)), MockNucleus(centroid=(10.0 + dz_slices, 50.0, 50.0))


@pytest.mark.unit
def test_check_plausible_link_coarse_z_one_slice_step_accepted():
    """A one-slice centroid step passes a motion bound below one slice (5 um on 6 um slices)."""
    prev, curr = _z_pair(1.0)
    assert check_plausible_link(prev, curr, None, 100.0, 1.5, max_z_step=5.0 / 6.0, z_scale=4.83) is True


@pytest.mark.unit
def test_check_plausible_link_z_step_beyond_bound_plus_one_slice_rejected():
    """The allowance is one slice of measurement error, not an open gate."""
    prev, curr = _z_pair(2.0)
    assert check_plausible_link(prev, curr, None, 100.0, 1.5, max_z_step=5.0 / 6.0, z_scale=4.83) is False


@pytest.mark.unit
def test_check_plausible_link_fine_z_bound_barely_loosened():
    """On 0.2 um slices a 5 um bound (25 slices) stays 26 slices: 5.2 um, not more."""
    assert check_plausible_link(*_z_pair(26.0), None, 1000.0, 1.5, max_z_step=25.0, z_scale=1.0) is True
    assert check_plausible_link(*_z_pair(26.5), None, 1000.0, 1.5, max_z_step=25.0, z_scale=1.0) is False


@pytest.mark.unit
def test_check_plausible_link_gap_quantisation_not_scaled_by_frames():
    """Motion scales with the frames spanned; the one-slice measurement error does not."""
    ok = check_plausible_link_gap(*_z_pair(2.0), None, 100.0, 1.5, max_z_step=0.5, z_scale=1.0, frames_spanned=2)
    too_far = check_plausible_link_gap(*_z_pair(2.5), None, 100.0, 1.5, max_z_step=0.5, z_scale=1.0, frames_spanned=2)
    assert ok is True
    assert too_far is False


# ============================================================================
# Axial step: common face motion of tall objects
# ============================================================================


def _ranged(z_centroid: float, z_range: tuple[int, int]) -> MockNucleus:
    n = MockNucleus(centroid=(z_centroid, 50.0, 50.0))
    n.z_range = z_range  # type: ignore[attr-defined]
    return n


@pytest.mark.unit
def test_check_plausible_link_tall_cell_resegmented_accepted():
    """CTC Fluo-C3DH-H157 02 T25->T26: slices 0-60 then 16-63, centroid 26.1 -> 40.2 (7 um on 0.5 um
    slices). One face moved 3 slices; the rest is the segmentation keeping less of the cell."""
    prev, curr = _ranged(26.1, (0, 60)), _ranged(40.2, (16, 63))
    assert check_plausible_link(prev, curr, 121.5, 300.0, 1.5, max_z_step=10.0, z_scale=3.97) is True


@pytest.mark.unit
def test_check_plausible_link_both_faces_moved_rejected():
    """When both faces move past the bound the object moved: the gate still refuses it."""
    prev, curr = _ranged(30.0, (10, 50)), _ranged(44.0, (24, 64))
    assert check_plausible_link(prev, curr, 121.5, 300.0, 1.5, max_z_step=10.0, z_scale=3.97) is False


@pytest.mark.unit
def test_check_plausible_link_gap_tall_cell_resegmented_accepted():
    prev, curr = _ranged(26.1, (0, 60)), _ranged(52.0, (16, 90))
    moved = _ranged(52.0, (26, 90))
    gate = {"max_z_step": 10.0, "z_scale": 3.97, "frames_spanned": 2}
    assert check_plausible_link_gap(prev, curr, 121.5, 300.0, 1.5, **gate) is True
    assert check_plausible_link_gap(_ranged(26.1, (0, 60)), moved, 121.5, 300.0, 1.5, **gate) is False


@pytest.mark.unit
def test_axial_step_without_ranges_is_the_centroid_shift():
    from bfs2.tracking.plausibility_gates import axial_step

    assert axial_step(MockNucleus(centroid=(3.0, 0.0, 0.0)), MockNucleus(centroid=(10.0, 0.0, 0.0))) == 7.0
    assert axial_step(_ranged(20.0, (10, 30)), _ranged(20.0, (5, 35))) == 0.0  # grew both ways


@pytest.mark.unit
def test_growth_is_measured_from_the_tracks_recent_peak():
    """A fragment that regrows to its own recent size is not debris joining a nucleus."""
    prev = SimpleNamespace(centroid=(0.0, 100.0, 100.0), area=138)
    curr = SimpleNamespace(centroid=(0.0, 104.0, 102.0), area=2508)
    args = (prev, curr, 50.0, 100.0, 1.5, None, 1.0)

    assert not check_plausible_link(*args, max_volume_ratio=4.0)
    assert check_plausible_link(*args, max_volume_ratio=4.0, reference_area=1763)
    # Small throughout -- debris -- stays refused.
    assert not check_plausible_link(*args, max_volume_ratio=4.0, reference_area=150)


@pytest.mark.unit
def test_tracker_links_a_nucleus_through_a_one_frame_fragment():
    """Fluo-N2DH-GOWT1 01 GT cell 35: 1763, 1012, 138, 2508 px at one place. The 138 -> 2508
    link grows 18x from the last frame but 1.4x from the track's peak of its last 3."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker, extract_nuclei_from_mask

    yy, xx = np.mgrid[:200, :200]
    tracker = NucleusTracker(search_radius=60.0)
    for t, r in enumerate((24, 18, 7, 28)):
        mask = ((yy - 100) ** 2 + (xx - 100) ** 2 <= r * r).astype(np.uint16)
        # A second, steady nucleus so the frame has a population.
        mask[(yy - 30) ** 2 + (xx - 30) ** 2 <= 20 * 20] = 2
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)

    (track,) = [ns for ns in tracker.tracks.values() if any(n.area > 2000 for n in ns)]
    assert sorted(n.timepoint for n in track) == [0, 1, 2, 3]
