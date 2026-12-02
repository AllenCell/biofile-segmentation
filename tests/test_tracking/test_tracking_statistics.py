"""Tests for tracking_statistics.py module.

Tests cover:
- compute_trajectories_batch_gpu(): Per-frame trajectory vectors and distances
- compute_track_statistics_gpu(): Full CellProfiler-compatible statistics
- compute_frame_statistics_gpu(): Per-frame summary statistics
- generate_statistics_dataframe(): Export to DataFrame format
- Parent linkage verification
- Linearity and integrated distance calculations
- GPU/CPU equivalence
"""

import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Import the module under test
from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.tracking_statistics import (
    compute_frame_statistics_gpu,
    compute_track_statistics_gpu,
    compute_trajectories_batch_gpu,
    generate_statistics_dataframe,
    generate_track_summary_dataframe,
)


def create_mock_nucleus(
    label_id: int,
    timepoint: int,
    centroid: tuple[float, float, float],
    area: int = 100,
    track_id: int | None = None,
    parent_id: int | None = None,
    parent_object_number: int | None = None,
    parent_image_number: int | None = None,
) -> Nucleus:
    """Create a mock Nucleus object for testing."""
    nucleus = Nucleus(
        label_id=label_id,
        mask=None,
        timepoint=timepoint,
        centroid=centroid,
        area=area,
    )
    nucleus.track_id = track_id
    nucleus.parent_id = parent_id
    nucleus.parent_object_number = parent_object_number
    nucleus.parent_image_number = parent_image_number
    return nucleus


class TestComputeTrajectoriesBatchGpu:
    """Tests for compute_trajectories_batch_gpu function."""

    @pytest.mark.unit
    def test_empty_tracks(self):
        """Test with empty tracks dict."""
        tracks = {}
        # Should not raise
        compute_trajectories_batch_gpu(tracks, use_gpu=False)

    @pytest.mark.unit
    def test_single_nucleus_track(self):
        """Test with a single nucleus (no trajectory possible)."""
        n1 = create_mock_nucleus(1, 0, (10.0, 20.0, 30.0))
        tracks = {1: [n1]}

        compute_trajectories_batch_gpu(tracks, use_gpu=False)

        # Single nucleus has no parent, so no trajectory computed
        assert n1.trajectory_x is None
        assert n1.trajectory_y is None
        assert n1.trajectory_z is None
        assert n1.distance_traveled is None

    @pytest.mark.unit
    def test_two_nuclei_track(self):
        """Test trajectory calculation for two connected nuclei."""
        # First nucleus at (10, 20, 30)
        n1 = create_mock_nucleus(1, 0, (10.0, 20.0, 30.0))
        # Second nucleus moved to (12, 23, 34) - delta is (2, 3, 4)
        n2 = create_mock_nucleus(2, 1, (12.0, 23.0, 34.0))

        tracks = {1: [n1, n2]}
        compute_trajectories_batch_gpu(tracks, use_gpu=False)

        # First nucleus still has no trajectory (no parent in track)
        assert n1.trajectory_x is None

        # Second nucleus should have trajectory computed
        assert n2.trajectory_z == pytest.approx(2.0, abs=1e-5)
        assert n2.trajectory_y == pytest.approx(3.0, abs=1e-5)
        assert n2.trajectory_x == pytest.approx(4.0, abs=1e-5)

        # Distance = sqrt(2^2 + 3^2 + 4^2) = sqrt(29) ≈ 5.385
        expected_distance = np.sqrt(2**2 + 3**2 + 4**2)
        assert n2.distance_traveled == pytest.approx(expected_distance, abs=1e-5)

    @pytest.mark.unit
    def test_multiple_tracks(self):
        """Test trajectory calculation with multiple tracks."""
        # Track 1: moves in Z direction
        t1_n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        t1_n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))

        # Track 2: moves in Y direction
        t2_n1 = create_mock_nucleus(3, 0, (10.0, 10.0, 10.0))
        t2_n2 = create_mock_nucleus(4, 1, (10.0, 20.0, 10.0))

        tracks = {
            1: [t1_n1, t1_n2],
            2: [t2_n1, t2_n2],
        }
        compute_trajectories_batch_gpu(tracks, use_gpu=False)

        # Track 1: Z movement only
        assert t1_n2.trajectory_z == pytest.approx(5.0, abs=1e-5)
        assert t1_n2.trajectory_y == pytest.approx(0.0, abs=1e-5)
        assert t1_n2.trajectory_x == pytest.approx(0.0, abs=1e-5)
        assert t1_n2.distance_traveled == pytest.approx(5.0, abs=1e-5)

        # Track 2: Y movement only
        assert t2_n2.trajectory_z == pytest.approx(0.0, abs=1e-5)
        assert t2_n2.trajectory_y == pytest.approx(10.0, abs=1e-5)
        assert t2_n2.trajectory_x == pytest.approx(0.0, abs=1e-5)
        assert t2_n2.distance_traveled == pytest.approx(10.0, abs=1e-5)

    @pytest.mark.unit
    def test_unsorted_nuclei(self):
        """Test that nuclei are sorted by timepoint before processing."""
        # Add nuclei out of order
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 2, (10.0, 0.0, 0.0))  # timepoint 2
        n3 = create_mock_nucleus(3, 1, (5.0, 0.0, 0.0))  # timepoint 1

        tracks = {1: [n1, n2, n3]}  # Out of order
        compute_trajectories_batch_gpu(tracks, use_gpu=False)

        # n3 (timepoint 1) should get trajectory from n1 (timepoint 0)
        assert n3.trajectory_z == pytest.approx(5.0, abs=1e-5)
        assert n3.distance_traveled == pytest.approx(5.0, abs=1e-5)

        # n2 (timepoint 2) should get trajectory from n3 (timepoint 1)
        assert n2.trajectory_z == pytest.approx(5.0, abs=1e-5)
        assert n2.distance_traveled == pytest.approx(5.0, abs=1e-5)

    @pytest.mark.unit
    def test_none_centroid_handling(self):
        """Test handling of nuclei with None centroids."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, None)  # No centroid

        tracks = {1: [n1, n2]}
        # Should not raise
        compute_trajectories_batch_gpu(tracks, use_gpu=False)

        # No trajectory computed due to missing centroid
        assert n2.trajectory_x is None


class TestComputeTrackStatisticsGpu:
    """Tests for compute_track_statistics_gpu function."""

    @pytest.mark.unit
    def test_empty_tracks(self):
        """Test with empty tracks dict."""
        tracks = {}
        result = compute_track_statistics_gpu(tracks, use_gpu=False)
        assert result == {}

    @pytest.mark.unit
    def test_single_frame_track(self):
        """Test statistics for a single-frame track."""
        n1 = create_mock_nucleus(1, 0, (10.0, 20.0, 30.0))
        tracks = {1: [n1]}

        result = compute_track_statistics_gpu(tracks, use_gpu=False)

        assert 1 in result
        stats = result[1]

        # Check per_frame
        assert len(stats["per_frame"]) == 1
        frame = stats["per_frame"][0]
        assert frame["timepoint"] == 0
        assert frame["track_id"] == 1
        assert frame["lifetime"] == 1
        assert frame["integrated_distance"] == 0.0
        assert frame["displacement"] == 0.0
        assert frame["linearity"] == pytest.approx(1.0, abs=1e-5)
        assert frame["final_age"] == 1  # Only frame, so final_age is set

        # Check track_summary
        summary = stats["track_summary"]
        assert summary["total_lifetime"] == 1
        assert summary["total_distance"] == 0.0
        assert summary["final_displacement"] == 0.0
        assert summary["final_linearity"] == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.unit
    def test_multi_frame_track_straight_line(self):
        """Test statistics for a track moving in a straight line."""
        # Move 5 units per frame along Z axis
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))
        n3 = create_mock_nucleus(3, 2, (10.0, 0.0, 0.0))
        n4 = create_mock_nucleus(4, 3, (15.0, 0.0, 0.0))

        tracks = {1: [n1, n2, n3, n4]}
        result = compute_track_statistics_gpu(tracks, use_gpu=False)

        stats = result[1]

        # Check lifetime progression
        lifetimes = [f["lifetime"] for f in stats["per_frame"]]
        assert lifetimes == [1, 2, 3, 4]

        # Check integrated distance (cumulative)
        int_dists = [f["integrated_distance"] for f in stats["per_frame"]]
        assert int_dists[0] == pytest.approx(0.0, abs=1e-5)
        assert int_dists[1] == pytest.approx(5.0, abs=1e-5)
        assert int_dists[2] == pytest.approx(10.0, abs=1e-5)
        assert int_dists[3] == pytest.approx(15.0, abs=1e-5)

        # Check displacement (from start)
        displacements = [f["displacement"] for f in stats["per_frame"]]
        assert displacements == int_dists  # Same for straight line

        # Check linearity (should be 1.0 for straight line)
        linearities = [f["linearity"] for f in stats["per_frame"]]
        # First frame linearity is 1.0 (no movement yet)
        assert linearities[0] == pytest.approx(1.0, abs=1e-5)
        # All other frames should also be 1.0 for straight line
        for lin in linearities[1:]:
            assert lin == pytest.approx(1.0, abs=1e-5)

        # Check final_age (only set on last frame)
        final_ages = [f["final_age"] for f in stats["per_frame"]]
        assert final_ages[:-1] == [None, None, None]
        assert final_ages[-1] == 4

        # Check track summary
        summary = stats["track_summary"]
        assert summary["total_lifetime"] == 4
        assert summary["total_distance"] == pytest.approx(15.0, abs=1e-5)
        assert summary["final_displacement"] == pytest.approx(15.0, abs=1e-5)
        assert summary["final_linearity"] == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.unit
    def test_track_with_curved_path(self):
        """Test linearity calculation for a curved path."""
        # Move in an L-shape: right then up
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (0.0, 0.0, 10.0))  # Move X +10
        n3 = create_mock_nucleus(3, 2, (0.0, 10.0, 10.0))  # Move Y +10

        tracks = {1: [n1, n2, n3]}
        result = compute_track_statistics_gpu(tracks, use_gpu=False)

        stats = result[1]

        # Integrated distance = 10 + 10 = 20
        assert stats["track_summary"]["total_distance"] == pytest.approx(20.0, abs=1e-5)

        # Final displacement = sqrt(10^2 + 10^2) ≈ 14.14
        expected_displacement = np.sqrt(10**2 + 10**2)
        assert stats["track_summary"]["final_displacement"] == pytest.approx(expected_displacement, abs=1e-5)

        # Linearity = displacement / integrated = 14.14 / 20 ≈ 0.707
        expected_linearity = expected_displacement / 20.0
        assert stats["track_summary"]["final_linearity"] == pytest.approx(expected_linearity, abs=1e-2)

    @pytest.mark.unit
    def test_multiple_tracks(self):
        """Test statistics with multiple tracks."""
        # Track 1: short track
        t1_n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        t1_n2 = create_mock_nucleus(2, 1, (3.0, 4.0, 0.0))  # 5 units distance

        # Track 2: longer track
        t2_n1 = create_mock_nucleus(3, 0, (10.0, 10.0, 10.0))
        t2_n2 = create_mock_nucleus(4, 1, (10.0, 10.0, 20.0))
        t2_n3 = create_mock_nucleus(5, 2, (10.0, 10.0, 30.0))

        tracks = {1: [t1_n1, t1_n2], 2: [t2_n1, t2_n2, t2_n3]}
        result = compute_track_statistics_gpu(tracks, use_gpu=False)

        assert len(result) == 2
        assert 1 in result
        assert 2 in result

        # Track 1 summary
        assert result[1]["track_summary"]["total_lifetime"] == 2
        assert result[1]["track_summary"]["total_distance"] == pytest.approx(5.0, abs=1e-5)

        # Track 2 summary
        assert result[2]["track_summary"]["total_lifetime"] == 3
        assert result[2]["track_summary"]["total_distance"] == pytest.approx(20.0, abs=1e-5)


class TestComputeFrameStatisticsGpu:
    """Tests for compute_frame_statistics_gpu function."""

    @pytest.mark.unit
    def test_empty_input(self):
        """Test with empty inputs."""
        result = compute_frame_statistics_gpu({}, {}, use_gpu=False)
        assert result == {}

    @pytest.mark.unit
    def test_single_timepoint_new_objects(self):
        """Test frame statistics for first timepoint (all new objects)."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 0, (10.0, 10.0, 10.0))
        # No parent linkage for first frame

        tracks = {1: [n1], 2: [n2]}
        timepoint_nuclei = {0: [n1, n2]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert 0 in result
        stats = result[0]
        assert stats["timepoint"] == 0
        assert stats["total_objects"] == 2
        assert stats["new_object_count"] == 2  # All new
        assert stats["lost_object_count"] == 0
        assert stats["split_object_count"] == 0

    @pytest.mark.unit
    def test_two_timepoints_with_linkage(self):
        """Test frame statistics with proper parent linkage."""
        # Frame 0
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 0, (10.0, 10.0, 10.0))

        # Frame 1 - n3 linked to n1, n4 linked to n2
        n3 = create_mock_nucleus(1, 1, (1.0, 0.0, 0.0), parent_object_number=1, parent_image_number=0)
        n4 = create_mock_nucleus(2, 1, (11.0, 10.0, 10.0), parent_object_number=2, parent_image_number=0)

        tracks = {1: [n1, n3], 2: [n2, n4]}
        timepoint_nuclei = {0: [n1, n2], 1: [n3, n4]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        # Frame 0
        assert result[0]["new_object_count"] == 2
        assert result[0]["lost_object_count"] == 0

        # Frame 1
        assert result[1]["new_object_count"] == 0  # Both linked
        assert result[1]["lost_object_count"] == 0  # Both previous objects linked

    @pytest.mark.unit
    def test_lost_object_detection(self):
        """Test detection of lost objects."""
        # Frame 0: 2 nuclei
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 0, (10.0, 10.0, 10.0))

        # Frame 1: only n1 linked, n2 is lost
        n3 = create_mock_nucleus(1, 1, (1.0, 0.0, 0.0), parent_object_number=1, parent_image_number=0)

        tracks = {1: [n1, n3], 2: [n2]}
        timepoint_nuclei = {0: [n1, n2], 1: [n3]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        # Frame 1 should show 1 lost object (n2)
        assert result[1]["lost_object_count"] == 1
        assert result[1]["total_objects"] == 1

    @pytest.mark.unit
    def test_split_detection(self):
        """Test detection of split (mitosis) events."""
        # Frame 0: 1 parent
        parent = create_mock_nucleus(1, 0, (5.0, 5.0, 5.0))

        # Frame 1: 2 daughters (mitosis)
        daughter1 = create_mock_nucleus(
            1,
            1,
            (4.0, 5.0, 5.0),
            parent_id=1,  # Mitosis parent track ID
            parent_object_number=1,
            parent_image_number=0,
        )
        daughter2 = create_mock_nucleus(
            2,
            1,
            (6.0, 5.0, 5.0),
            parent_id=1,  # Mitosis parent track ID
            parent_object_number=1,
            parent_image_number=0,
        )

        tracks = {1: [parent], 2: [daughter1], 3: [daughter2]}
        timepoint_nuclei = {0: [parent], 1: [daughter1, daughter2]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        # Frame 1 should show 2 split objects
        assert result[1]["split_object_count"] == 2


class TestGenerateStatisticsDataframe:
    """Tests for generate_statistics_dataframe function."""

    @pytest.mark.unit
    def test_empty_input(self):
        """Test with empty track stats."""
        result = generate_statistics_dataframe({})
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    @pytest.mark.unit
    def test_single_track_dataframe(self):
        """Test DataFrame generation for a single track."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))

        tracks = {1: [n1, n2]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        df = generate_statistics_dataframe(track_stats, position_id="scene_01")

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2  # 2 frames

        # Check columns exist
        expected_cols = [
            "position",
            "timepoint",
            "object_id",
            "track_id",
            "lifetime",
            "integrated_distance",
            "displacement",
            "linearity",
        ]
        for col in expected_cols:
            assert col in df.columns

        # Check position is set
        assert all(df["position"] == "scene_01")

        # Check track_id is consistent
        assert all(df["track_id"] == 1)

    @pytest.mark.unit
    def test_multiple_tracks_dataframe(self):
        """Test DataFrame generation for multiple tracks."""
        # Track 1
        t1_n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        t1_n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))

        # Track 2
        t2_n1 = create_mock_nucleus(3, 0, (10.0, 10.0, 10.0))

        tracks = {1: [t1_n1, t1_n2], 2: [t2_n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        df = generate_statistics_dataframe(track_stats)

        assert len(df) == 3  # 2 + 1 frames
        assert set(df["track_id"].unique()) == {1, 2}

    @pytest.mark.unit
    def test_column_order(self):
        """Test that columns are in CellProfiler-compatible order."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        tracks = {1: [n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        df = generate_statistics_dataframe(track_stats)

        # First columns should be position, timepoint, object_id, track_id
        first_cols = list(df.columns[:4])
        assert first_cols == ["position", "timepoint", "object_id", "track_id"]


class TestGenerateTrackSummaryDataframe:
    """Tests for generate_track_summary_dataframe function."""

    @pytest.mark.unit
    def test_empty_input(self):
        """Test with empty track stats."""
        result = generate_track_summary_dataframe({})
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    @pytest.mark.unit
    def test_track_summary(self):
        """Test track summary DataFrame generation."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))
        n3 = create_mock_nucleus(3, 2, (10.0, 0.0, 0.0))

        tracks = {1: [n1, n2, n3]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        df = generate_track_summary_dataframe(track_stats, position_id="exp_001")

        assert len(df) == 1
        assert df.iloc[0]["track_id"] == 1
        assert df.iloc[0]["position"] == "exp_001"
        assert df.iloc[0]["total_lifetime"] == 3
        assert df.iloc[0]["total_distance"] == pytest.approx(10.0, abs=1e-5)


class TestParentLinkage:
    """Tests for parent linkage fields."""

    @pytest.mark.unit
    def test_parent_linkage_included_in_stats(self):
        """Test that parent_object_number and parent_image_number are in stats for daughters."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0), parent_id=1, parent_object_number=1, parent_image_number=0)

        tracks = {1: [n1, n2]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        # Check per_frame stats include parent linkage for daughter nuclei
        frame1 = track_stats[1]["per_frame"][1]  # Second frame
        assert frame1["parent_object_number"] == 1
        assert frame1["parent_image_number"] == 0

    @pytest.mark.unit
    def test_parent_linkage_in_dataframe(self):
        """Test that parent linkage columns are in DataFrame output."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0), parent_id=1, parent_object_number=1, parent_image_number=0)

        tracks = {1: [n1, n2]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)
        df = generate_statistics_dataframe(track_stats)

        assert "parent_object_number" in df.columns
        assert "parent_image_number" in df.columns


class TestLinearityCalculation:
    """Tests for linearity calculation edge cases."""

    @pytest.mark.unit
    def test_linearity_bounds(self):
        """Test that linearity is always between 0 and 1."""
        # Create a track that doubles back
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (10.0, 0.0, 0.0))
        n3 = create_mock_nucleus(3, 2, (0.0, 0.0, 0.0))  # Back to start

        tracks = {1: [n1, n2, n3]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        linearities = [f["linearity"] for f in track_stats[1]["per_frame"]]
        for lin in linearities:
            assert 0.0 <= lin <= 1.0

    @pytest.mark.unit
    def test_linearity_zero_displacement(self):
        """Test linearity when displacement is zero (returns to start)."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (10.0, 0.0, 0.0))
        n3 = create_mock_nucleus(3, 2, (0.0, 0.0, 0.0))  # Back to start

        tracks = {1: [n1, n2, n3]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        # Final frame: displacement = 0, integrated_distance = 20
        final = track_stats[1]["per_frame"][-1]
        assert final["displacement"] == pytest.approx(0.0, abs=1e-5)
        assert final["integrated_distance"] == pytest.approx(20.0, abs=1e-5)
        # Linearity should be 0 when displacement is 0 but distance is not
        assert final["linearity"] == pytest.approx(0.0, abs=1e-5)


class TestCpuGpuEquivalence:
    """Tests for CPU/GPU equivalence."""

    @pytest.mark.unit
    def test_trajectories_cpu_gpu_equivalent(self):
        """Test that CPU and GPU produce same trajectory results."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2 = create_mock_nucleus(2, 1, (3.0, 4.0, 5.0))

        # CPU version
        tracks_cpu = {1: [n1, n2]}
        compute_trajectories_batch_gpu(tracks_cpu, use_gpu=False)
        cpu_distance = n2.distance_traveled

        # Reset and test with GPU=True (will fall back to CPU if no GPU)
        n1_gpu = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
        n2_gpu = create_mock_nucleus(2, 1, (3.0, 4.0, 5.0))
        tracks_gpu = {1: [n1_gpu, n2_gpu]}
        compute_trajectories_batch_gpu(tracks_gpu, use_gpu=True)
        gpu_distance = n2_gpu.distance_traveled

        # Results should be equivalent
        assert cpu_distance == pytest.approx(gpu_distance, abs=1e-5)

    @pytest.mark.unit
    def test_statistics_cpu_gpu_equivalent(self):
        """Test that CPU and GPU produce same statistics."""

        # Create test track
        def make_tracks():
            n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0))
            n2 = create_mock_nucleus(2, 1, (5.0, 0.0, 0.0))
            n3 = create_mock_nucleus(3, 2, (10.0, 0.0, 0.0))
            return {1: [n1, n2, n3]}

        cpu_stats = compute_track_statistics_gpu(make_tracks(), use_gpu=False)
        gpu_stats = compute_track_statistics_gpu(make_tracks(), use_gpu=True)

        # Compare final linearity
        cpu_lin = cpu_stats[1]["track_summary"]["final_linearity"]
        gpu_lin = gpu_stats[1]["track_summary"]["final_linearity"]
        assert cpu_lin == pytest.approx(gpu_lin, abs=1e-5)


class TestMergeDetection:
    """Tests for merged object detection in frame statistics."""

    @pytest.mark.unit
    def test_merge_detected_when_lost_nucleus_near_matched(self):
        """Lost nucleus close to a matched current nucleus -> merge detected.

        The absorber must have volume >= 2x the frame median to be flagged.
        We include several normal-sized nuclei so the median stays ~1000,
        making the absorber (area=2500) clearly above the 2x threshold.
        """
        # Frame 0: several nuclei, n2 is close to n1
        n1 = create_mock_nucleus(1, 0, (5.0, 5.0, 5.0), area=1000)
        n2 = create_mock_nucleus(2, 0, (5.0, 8.0, 5.0), area=1000)  # 3px away from n1
        n_extra0a = create_mock_nucleus(3, 0, (50.0, 50.0, 50.0), area=1000)
        n_extra0b = create_mock_nucleus(4, 0, (60.0, 60.0, 60.0), area=1000)

        # Frame 1: n2 was "absorbed" into n3 (matched to n1), plus normal bystanders
        # Absorber volume 2500 > 2.0 * median(~1000) = 2000
        n3 = create_mock_nucleus(1, 1, (5.0, 6.0, 5.0), area=2500, parent_object_number=1, parent_image_number=0)
        n_extra1a = create_mock_nucleus(
            3, 1, (50.0, 51.0, 50.0), area=1000, parent_object_number=3, parent_image_number=0
        )
        n_extra1b = create_mock_nucleus(
            4, 1, (60.0, 61.0, 60.0), area=1000, parent_object_number=4, parent_image_number=0
        )

        tracks = {1: [n1, n3], 2: [n2], 3: [n_extra0a, n_extra1a], 4: [n_extra0b, n_extra1b]}
        timepoint_nuclei = {0: [n1, n2, n_extra0a, n_extra0b], 1: [n3, n_extra1a, n_extra1b]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert result[1]["merged_object_count"] >= 1
        assert "1" in result[1]["merged_object_ids"]

    @pytest.mark.unit
    def test_no_merge_when_lost_far_away(self):
        """Lost nucleus far from all current nuclei -> no merge."""
        # Frame 0: 2 nuclei far apart
        n1 = create_mock_nucleus(1, 0, (5.0, 5.0, 5.0), area=1000)
        n2 = create_mock_nucleus(2, 0, (500.0, 500.0, 500.0), area=1000)

        # Frame 1: only n1's successor
        n3 = create_mock_nucleus(1, 1, (5.0, 6.0, 5.0), area=1000, parent_object_number=1, parent_image_number=0)

        tracks = {1: [n1, n3], 2: [n2]}
        timepoint_nuclei = {0: [n1, n2], 1: [n3]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert result[1]["merged_object_count"] == 0
        assert result[1]["merged_object_ids"] == ""

    @pytest.mark.unit
    def test_no_merge_on_first_timepoint_normal_volumes(self):
        """First timepoint with normal-sized nuclei -> 0 merges."""
        n1 = create_mock_nucleus(1, 0, (5.0, 5.0, 5.0), area=1000)
        n2 = create_mock_nucleus(2, 0, (15.0, 5.0, 5.0), area=1100)
        n3 = create_mock_nucleus(3, 0, (25.0, 5.0, 5.0), area=900)
        tracks = {1: [n1], 2: [n2], 3: [n3]}
        timepoint_nuclei = {0: [n1, n2, n3]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)
        assert result[0]["merged_object_count"] == 0

    @pytest.mark.unit
    def test_merge_detected_on_first_timepoint_by_volume(self):
        """First timepoint: anomalously large nucleus detected as merge."""
        n1 = create_mock_nucleus(1, 0, (5.0, 5.0, 5.0), area=1000)
        n2 = create_mock_nucleus(2, 0, (15.0, 5.0, 5.0), area=1000)
        n3 = create_mock_nucleus(3, 0, (25.0, 5.0, 5.0), area=2500)  # 2.5x median
        tracks = {1: [n1], 2: [n2], 3: [n3]}
        timepoint_nuclei = {0: [n1, n2, n3]}

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)
        assert result[0]["merged_object_count"] >= 1
        assert "3" in result[0]["merged_object_ids"]


class TestVolumeRatioToMedian:
    """Tests for volume_ratio_to_median in tracking statistics."""

    @pytest.mark.unit
    def test_volume_ratio_in_stats(self):
        """volume_ratio_to_median should appear in per-frame stats."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0), area=200)
        n2 = create_mock_nucleus(2, 0, (10.0, 0.0, 0.0), area=100)

        tracks = {1: [n1], 2: [n2]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)

        # Median area at t=0 = 150. n1 ratio = 200/150 ≈ 1.333, n2 = 100/150 ≈ 0.667
        ratio1 = track_stats[1]["per_frame"][0]["volume_ratio_to_median"]
        ratio2 = track_stats[2]["per_frame"][0]["volume_ratio_to_median"]
        assert ratio1 == pytest.approx(1.333, abs=0.01)
        assert ratio2 == pytest.approx(0.667, abs=0.01)

    @pytest.mark.unit
    def test_volume_ratio_in_dataframe(self):
        """volume_ratio_to_median column should be in DataFrame output."""
        n1 = create_mock_nucleus(1, 0, (0.0, 0.0, 0.0), area=100)
        tracks = {1: [n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False)
        df = generate_statistics_dataframe(track_stats)
        assert "volume_ratio_to_median" in df.columns


class TestCentroidPhysicalUnits:
    """Tests for centroid physical unit conversion in tracking output."""

    @pytest.mark.unit
    def test_centroids_scaled_by_spacing_in_output(self):
        """Centroids in output should reflect physical spacing."""
        n1 = create_mock_nucleus(1, 0, (100.0, 50.0, 30.0), area=100)
        tracks = {1: [n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False, spacing_zyx=(0.5, 0.3, 0.3))
        df = generate_statistics_dataframe(track_stats)
        assert df["centroid_z"].iloc[0] == pytest.approx(50.0)
        assert df["centroid_y"].iloc[0] == pytest.approx(15.0)
        assert df["centroid_x"].iloc[0] == pytest.approx(9.0)

    @pytest.mark.unit
    def test_centroids_unchanged_with_unit_spacing(self):
        """With spacing=(1,1,1), centroids should match raw voxel coords."""
        n1 = create_mock_nucleus(1, 0, (100.0, 50.0, 30.0), area=100)
        tracks = {1: [n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False, spacing_zyx=(1.0, 1.0, 1.0))
        df = generate_statistics_dataframe(track_stats)
        assert df["centroid_z"].iloc[0] == pytest.approx(100.0)
        assert df["centroid_y"].iloc[0] == pytest.approx(50.0)
        assert df["centroid_x"].iloc[0] == pytest.approx(30.0)

    @pytest.mark.unit
    def test_centroids_anisotropic_spacing(self):
        """Z spacing different from XY spacing should be applied correctly."""
        n1 = create_mock_nucleus(1, 0, (200.0, 400.0, 500.0), area=100)
        tracks = {1: [n1]}
        track_stats = compute_track_statistics_gpu(tracks, use_gpu=False, spacing_zyx=(0.5, 0.25, 0.25))
        df = generate_statistics_dataframe(track_stats)
        assert df["centroid_z"].iloc[0] == pytest.approx(100.0)
        assert df["centroid_y"].iloc[0] == pytest.approx(100.0)
        assert df["centroid_x"].iloc[0] == pytest.approx(125.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# --- N09: batch the centroid transfer instead of one round-trip per nucleus ---


def _n09_tracks(seed: int = 7, n_tracks: int = 3, n_frames: int = 5):
    """``n_tracks`` tracks, one of them carrying a nucleus with no centroid."""
    rng = np.random.default_rng(seed)
    tracks = {}
    for t in range(n_tracks):
        lst = []
        for i in range(n_frames):
            centroid = tuple(float(v) for v in rng.random(3) * 137.0)
            if t == 1 and i == 0:
                centroid = None
            lst.append(Nucleus(label_id=i + 1, mask=None, timepoint=i, centroid=centroid, area=80 + i))
        tracks[t] = lst
    return tracks


def _counting_zeros(counter, real_zeros, cp):
    """``cp.zeros`` replacement that counts per-row device writes."""

    class _Counting(cp.ndarray):
        def __setitem__(self, key, value):
            if isinstance(key, int | np.integer):
                counter.append(key)
            return cp.ndarray.__setitem__(self, key, value)

    def _zeros(*args, **kwargs):
        return real_zeros(*args, **kwargs).view(_Counting)

    return _zeros


@pytest.mark.gpu
def test_compute_trajectories_batch_gpu_transfers_centroids_once():
    """Centroids must be staged on the host, not written row-by-row to the device."""
    cp = pytest.importorskip("cupy")

    from bfs2.tracking import tracking_statistics as ts

    if not ts.HAS_CUPY:
        pytest.skip("CuPy unavailable")

    writes: list = []
    tracks = _n09_tracks()
    with patch.object(cp, "zeros", _counting_zeros(writes, cp.zeros, cp)):
        compute_trajectories_batch_gpu(tracks, use_gpu=True, spacing_zyx=(2.0, 0.325, 0.325))

    # 3 tracks x 4 parented nuclei = 12 pairs; pre-fix that was 24 device writes.
    assert writes == []
    assert tracks[0][1].distance_traveled > 0.0


@pytest.mark.gpu
def test_compute_track_statistics_gpu_transfers_centroids_once():
    """The flat centroid buffer must be filled on the host, then transferred once."""
    cp = pytest.importorskip("cupy")

    from bfs2.tracking import tracking_statistics as ts

    if not ts.HAS_CUPY:
        pytest.skip("CuPy unavailable")

    writes: list = []
    tracks = _n09_tracks()
    with patch.object(cp, "zeros", _counting_zeros(writes, cp.zeros, cp)):
        stats = compute_track_statistics_gpu(tracks, use_gpu=True, spacing_zyx=(2.0, 0.325, 0.325))

    assert writes == []
    assert set(stats) == {0, 1, 2}


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("seed", "n_tracks", "n_frames"),
    [(7, 3, 5), (54, 4, 40), (55, 8, 200)],
    ids=["tiny", "medium", "long"],
)
def test_n09_gpu_and_cpu_paths_agree_including_missing_centroid(seed, n_tracks, n_frames):
    """GPU and CPU paths must agree, missing centroids included.

    Structure (which nuclei get a trajectory at all) is compared exactly: that is
    pure control flow and the N09 host-staging change must not perturb it. The
    numbers are compared with a tolerance because they must not be compared
    exactly — every downstream reduction runs in float32, and ``xp.sum``,
    ``xp.cumsum`` and the division associate differently on CuPy than on numpy.
    Measured on this box (CuPy 14.1.1, 2 devices), the ``medium`` and ``long``
    cases diverge in the last float32 bits (up to ~1e-2 absolute on an
    integrated distance of ~1e4, i.e. ~1e-6 relative); an exact assertion passed
    only because the original ``(7, 3, 5)`` case happened to agree bit-for-bit.
    """
    pytest.importorskip("cupy")

    from bfs2.tracking import tracking_statistics as ts

    if not ts.HAS_CUPY:
        pytest.skip("CuPy unavailable")

    def run(use_gpu):
        tracks = _n09_tracks(seed=seed, n_tracks=n_tracks, n_frames=n_frames)
        compute_trajectories_batch_gpu(tracks, use_gpu=use_gpu, spacing_zyx=(2.0, 0.325, 0.325))
        stats = compute_track_statistics_gpu(tracks, use_gpu=use_gpu, spacing_zyx=(2.0, 0.325, 0.325))
        traj = [
            [n.trajectory_z, n.trajectory_y, n.trajectory_x, n.distance_traveled]
            for k in sorted(tracks)
            for n in tracks[k]
        ]
        flat = np.array(
            [
                [f["displacement"], f["integrated_distance"], f["linearity"]]
                for k in sorted(stats)
                for f in stats[k]["per_frame"]
            ],
            dtype=np.float64,
        )
        return traj, flat

    gpu_traj, gpu_stats = run(True)
    cpu_traj, cpu_stats = run(False)

    # Which entries are None (no parent, or a parent with no centroid) is exact.
    assert [[v is None for v in row] for row in gpu_traj] == [[v is None for v in row] for row in cpu_traj]
    # At least one None must be present, or the None check above is vacuous.
    assert any(v is None for row in gpu_traj for v in row)

    def _numeric(traj):
        return np.array([[np.nan if v is None else float(v) for v in row] for row in traj], dtype=np.float64)

    np.testing.assert_allclose(_numeric(gpu_traj), _numeric(cpu_traj), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gpu_stats, cpu_stats, rtol=1e-5, atol=1e-5)


class TestMergeAgainstOwnTrackHistory:
    """Merges are judged against the track's own recent volume, not only the frame median.

    On a real lattice series the frame median fell from ~1080 to ~780 um3 during a
    division wave, and "2x frame median" then flagged 241 large pre-division nuclei in
    T195-263 where the masks held 14 real merges.
    """

    @staticmethod
    def _frame(t, big_area, n_small, small_area, big_track=1, big_label=1):
        big = create_mock_nucleus(big_label, t, (5.0, 5.0, 5.0), area=big_area, track_id=big_track)
        small = [
            create_mock_nucleus(100 + i, t, (50.0 + 10 * i, 50.0, 50.0), area=small_area, track_id=100 + i)
            for i in range(n_small)
        ]
        return big, small

    @pytest.mark.unit
    def test_large_nucleus_growing_through_a_division_wave_is_not_a_merge(self):
        tracks: dict = {}
        timepoint_nuclei: dict = {}
        # Big nucleus grows 1500 -> 1700 while the frame fills with small daughters.
        for t, (area, small) in enumerate([(1500, 1000), (1600, 900), (1700, 700)]):
            big, rest = self._frame(t, area, 5, small)
            tracks.setdefault(1, []).append(big)
            for n in rest:
                tracks.setdefault(n.track_id, []).append(n)
            timepoint_nuclei[t] = [big, *rest]

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert 1700 > 2.0 * 700, "the old frame-median rule would flag this nucleus"
        assert result[2]["merged_object_count"] == 0

    @pytest.mark.unit
    def test_sudden_doubling_is_a_merge_and_reports_the_track_id(self):
        tracks: dict = {}
        timepoint_nuclei: dict = {}
        for t, area in enumerate([900, 950, 1900]):
            big, rest = self._frame(t, area, 5, 1000, big_track=42, big_label=7)
            tracks.setdefault(42, []).append(big)
            for n in rest:
                tracks.setdefault(n.track_id, []).append(n)
            timepoint_nuclei[t] = [big, *rest]

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert result[2]["merged_object_count"] == 1
        assert result[2]["merged_object_ids"] == "7"
        assert result[2]["merged_track_ids"] == "42"
        assert result[1]["merged_object_count"] == 0

    @pytest.mark.unit
    def test_merged_track_id_comes_from_the_tracks_when_the_detection_has_none(self):
        tracks: dict = {}
        timepoint_nuclei: dict = {}
        for t, area in enumerate([900, 950, 1900]):
            big, rest = self._frame(t, area, 5, 1000, big_track=42, big_label=7)
            big.track_id = None
            tracks.setdefault(42, []).append(big)
            for n in rest:
                tracks.setdefault(n.track_id, []).append(n)
            timepoint_nuclei[t] = [big, *rest]

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert result[2]["merged_object_ids"] == "7"
        assert result[2]["merged_track_ids"] == "42"

    @pytest.mark.unit
    def test_small_fragment_doubling_is_not_a_merge(self):
        tracks: dict = {}
        timepoint_nuclei: dict = {}
        for t, area in enumerate([200, 200, 500]):
            frag, rest = self._frame(t, area, 5, 1000)
            tracks.setdefault(1, []).append(frag)
            for n in rest:
                tracks.setdefault(n.track_id, []).append(n)
            timepoint_nuclei[t] = [frag, *rest]

        result = compute_frame_statistics_gpu(tracks, timepoint_nuclei, use_gpu=False)

        assert result[2]["merged_object_count"] == 0, "500 is 2.5x its history but only 0.5x the frame median"


@pytest.mark.unit
def test_statistics_dataframe_adds_volume_um3_when_voxel_size_known():
    tracks = {1: [create_mock_nucleus(1, 0, (0.0, 0.0, 0.0), area=1000)]}
    stats = compute_track_statistics_gpu(tracks, use_gpu=False)

    with_size = generate_statistics_dataframe(stats, units="um", voxel_volume_um3=0.5)
    without = generate_statistics_dataframe(stats)

    assert with_size["volume_um3"].tolist() == [500.0]
    assert with_size["area"].tolist() == [1000], "area stays a voxel count"
    assert "volume_um3" not in without.columns
