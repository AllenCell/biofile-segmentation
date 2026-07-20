"""Unit tests for bfs2.tracking.cost_functions module.

Tests cover:
- Single nucleus cost calculation
- Overlap-based cost matrix construction
- Hungarian assignment solving
- Swap-if-better logic for mitosis detection
- Distance-based rescue matching
"""

from dataclasses import dataclass, field
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Import the module under test
from bfs2.tracking.cost_functions import (
    build_overlap_cost_matrix,
    calculate_single_cost,
    distance_rescue,
    solve_assignment,
    swap_if_better,
)

# ============================================================================
# Test Fixtures
# ============================================================================


@dataclass
class MockNucleus:
    """Mock Nucleus object for testing."""

    label_id: int = 1
    centroid: tuple[float, float, float] = (5.0, 50.0, 50.0)
    area: int = 1000
    track_id: int | None = None
    track_length: int = 1
    timepoint: int = 0
    parent_id: int | None = None
    children_ids: list = field(default_factory=list)


@pytest.fixture
def prev_nuclei():
    """Create list of previous frame nuclei."""
    return [
        MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        MockNucleus(label_id=2, centroid=(5.0, 150.0, 150.0), area=1200, track_id=2),
        MockNucleus(label_id=3, centroid=(5.0, 250.0, 250.0), area=900, track_id=3),
    ]


@pytest.fixture
def curr_nuclei():
    """Create list of current frame nuclei."""
    return [
        MockNucleus(label_id=1, centroid=(5.0, 55.0, 55.0), area=1050, timepoint=1),
        MockNucleus(label_id=2, centroid=(5.0, 155.0, 155.0), area=1180, timepoint=1),
        MockNucleus(label_id=3, centroid=(5.0, 255.0, 255.0), area=950, timepoint=1),
    ]


@pytest.fixture
def simple_masks():
    """Create simple labeled masks for testing."""
    prev_mask = np.zeros((10, 100, 100), dtype=np.uint16)
    curr_mask = np.zeros((10, 100, 100), dtype=np.uint16)

    # Nucleus 1: centered at (5, 30, 30) - overlapping
    prev_mask[3:7, 20:40, 20:40] = 1
    curr_mask[3:7, 22:42, 22:42] = 1

    # Nucleus 2: centered at (5, 70, 70) - overlapping
    prev_mask[3:7, 60:80, 60:80] = 2
    curr_mask[3:7, 62:82, 62:82] = 2

    return prev_mask, curr_mask


# ============================================================================
# calculate_single_cost Tests
# ============================================================================


class TestCalculateSingleCost:
    """Tests for calculate_single_cost function."""

    @pytest.mark.unit
    def test_identical_nuclei(self):
        """Test cost for identical nuclei is minimal."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)

        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[0.7, 0.3])
        assert cost == 0.0

    @pytest.mark.unit
    def test_nearby_similar_nuclei(self):
        """Test cost for nearby nuclei with similar area."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 55.0, 55.0), area=1050)

        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[0.7, 0.3])

        # Cost should be low for nearby similar nuclei
        assert 0.0 < cost < 0.5

    @pytest.mark.unit
    def test_distant_nuclei(self):
        """Test cost for distant nuclei."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 150.0, 150.0), area=1000)

        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[0.7, 0.3])

        # Cost should be high (distance > search_radius)
        assert cost > 1.0

    @pytest.mark.unit
    def test_different_area_nuclei(self):
        """Test cost for nuclei with different areas."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 50.0, 50.0), area=2000)

        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[0.0, 1.0])

        # Area difference is 1000/2000 = 0.5, so cost should be 0.5
        assert cost == pytest.approx(0.5, abs=0.01)

    @pytest.mark.unit
    def test_cost_weights_distance(self):
        """Test that cost_weights correctly weight distance."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 100.0, 50.0), area=1000)  # 50 units away in Y

        # Distance-only weighting
        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[1.0, 0.0])

        # Distance is 50, search_radius is 50, so normalized distance = 1.0
        assert cost == pytest.approx(1.0, abs=0.01)

    @pytest.mark.unit
    def test_cost_weights_area(self):
        """Test that cost_weights correctly weight area difference."""
        n_prev = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1000)
        n_curr = MockNucleus(centroid=(5.0, 50.0, 50.0), area=1500)

        # Area-only weighting
        cost = calculate_single_cost(n_prev, n_curr, search_radius=50.0, cost_weights=[0.0, 1.0])

        # Area diff is 500/1500 ≈ 0.333
        assert cost == pytest.approx(500 / 1500, abs=0.01)


# ============================================================================
# build_overlap_cost_matrix Tests
# ============================================================================


class TestBuildOverlapCostMatrix:
    """Tests for build_overlap_cost_matrix function."""

    @pytest.mark.unit
    def test_no_intersection(self, prev_nuclei, curr_nuclei):
        """Test cost matrix with no intersection data."""
        prev_mask = np.zeros((10, 100, 100), dtype=np.uint16)
        curr_mask = np.zeros((10, 100, 100), dtype=np.uint16)

        # Compute areas
        areas_prev = np.array([0, 1000, 1200, 900])  # Index 0 is background
        areas_curr = np.array([0, 1050, 1180, 950])

        cost_mat = build_overlap_cost_matrix(
            prev_mask=prev_mask,
            curr_mask=curr_mask,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            areas_prev=areas_prev,
            areas_curr=areas_curr,
            search_radius=50.0,
            dist_weight=0.03,
            intersection_counts=None,
            dummy_cost=2.0,
        )

        assert cost_mat.shape == (3, 3)
        # Off-diagonal pairs are far apart (>100px) so remain at dummy_cost.
        # Diagonal pairs are within search_radius so get distance-fallback costs.
        assert cost_mat[0, 1] == 2.0
        assert cost_mat[1, 0] == 2.0
        assert cost_mat[0, 0] < 2.0  # distance-fallback for nearby pair

    @pytest.mark.unit
    def test_with_intersections(self, simple_masks):
        """Test cost matrix with valid intersections."""
        prev_mask, curr_mask = simple_masks

        # Create nuclei matching the masks
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 30.0, 30.0), area=1600),
            MockNucleus(label_id=2, centroid=(5.0, 70.0, 70.0), area=1600),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 32.0, 32.0), area=1600),
            MockNucleus(label_id=2, centroid=(5.0, 72.0, 72.0), area=1600),
        ]

        # Calculate intersection counts
        max_prev = int(prev_mask.max())
        max_curr = int(curr_mask.max())
        intersection_counts = np.zeros((max_prev + 1) * (max_curr + 1), dtype=np.int64)

        for z in range(prev_mask.shape[0]):
            for y in range(prev_mask.shape[1]):
                for x in range(prev_mask.shape[2]):
                    p = prev_mask[z, y, x]
                    c = curr_mask[z, y, x]
                    if p > 0 and c > 0:
                        intersection_counts[p * (max_curr + 1) + c] += 1

        areas_prev = np.bincount(prev_mask.ravel())
        areas_curr = np.bincount(curr_mask.ravel())

        cost_mat = build_overlap_cost_matrix(
            prev_mask=prev_mask,
            curr_mask=curr_mask,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            areas_prev=areas_prev,
            areas_curr=areas_curr,
            search_radius=50.0,
            dist_weight=0.03,
            intersection_counts=intersection_counts,
            dummy_cost=2.0,
        )

        assert cost_mat.shape == (2, 2)
        # Diagonal should have low costs (matching nuclei)
        assert cost_mat[0, 0] < 1.0
        assert cost_mat[1, 1] < 1.0

    @pytest.mark.unit
    def test_dummy_cost_applied(self, prev_nuclei, curr_nuclei):
        """Test that dummy_cost is applied to non-overlapping pairs."""
        prev_mask = np.zeros((10, 100, 100), dtype=np.uint16)
        curr_mask = np.zeros((10, 100, 100), dtype=np.uint16)
        areas_prev = np.array([0, 1000, 1200, 900])
        areas_curr = np.array([0, 1050, 1180, 950])

        cost_mat = build_overlap_cost_matrix(
            prev_mask=prev_mask,
            curr_mask=curr_mask,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            areas_prev=areas_prev,
            areas_curr=areas_curr,
            search_radius=50.0,
            dist_weight=0.03,
            intersection_counts=None,
            dummy_cost=5.0,  # Custom dummy cost
        )

        # Off-diagonal pairs are far apart (>100px) so remain at dummy_cost.
        # Diagonal pairs are within search_radius so get distance-fallback costs.
        assert cost_mat[0, 1] == 5.0
        assert cost_mat[1, 0] == 5.0
        assert cost_mat[0, 0] < 5.0  # distance-fallback for nearby pair


# ============================================================================
# solve_assignment Tests
# ============================================================================


class TestSolveAssignment:
    """Tests for solve_assignment function."""

    @pytest.mark.unit
    def test_perfect_matching(self):
        """Test perfect one-to-one matching."""
        # Create cost matrix with clear minimum on diagonal
        cost_matrix = np.array(
            [
                [0.1, 0.9, 0.9],
                [0.9, 0.1, 0.9],
                [0.9, 0.9, 0.1],
            ],
            dtype=np.float32,
        )

        prev_nuclei = [
            MockNucleus(label_id=1, track_id=1),
            MockNucleus(label_id=2, track_id=2),
            MockNucleus(label_id=3, track_id=3),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1),
            MockNucleus(label_id=2, timepoint=1),
            MockNucleus(label_id=3, timepoint=1),
        ]

        tracks_dict = {1: [prev_nuclei[0]], 2: [prev_nuclei[1]], 3: [prev_nuclei[2]]}
        track_history_dict = {1: [0], 2: [0], 3: [0]}
        next_track_id_container = [4]

        def plausibility_fn(prev, curr):
            return True

        matched_prev, matched_curr, row_to_curr = solve_assignment(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            cost_threshold=1.0,
        )

        # All should be matched
        assert len(matched_prev) == 3
        assert len(matched_curr) == 3
        assert row_to_curr == {0: 0, 1: 1, 2: 2}

    @pytest.mark.unit
    def test_high_cost_rejected(self):
        """Test that high cost assignments are rejected."""
        cost_matrix = np.array(
            [
                [2.0, 2.0],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )

        prev_nuclei = [
            MockNucleus(label_id=1, track_id=1),
            MockNucleus(label_id=2, track_id=2),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1),
            MockNucleus(label_id=2, timepoint=1),
        ]

        tracks_dict = {1: [prev_nuclei[0]], 2: [prev_nuclei[1]]}
        track_history_dict = {1: [0], 2: [0]}
        next_track_id_container = [3]

        def plausibility_fn(prev, curr):
            return True

        matched_prev, matched_curr, row_to_curr = solve_assignment(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            cost_threshold=1.0,  # All costs >= threshold
        )

        # Nothing should be matched
        assert len(matched_prev) == 0
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_plausibility_rejection(self):
        """Test that implausible links are rejected."""
        cost_matrix = np.array(
            [
                [0.1, 0.9],
                [0.9, 0.1],
            ],
            dtype=np.float32,
        )

        prev_nuclei = [
            MockNucleus(label_id=1, track_id=1),
            MockNucleus(label_id=2, track_id=2),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1),
            MockNucleus(label_id=2, timepoint=1),
        ]

        tracks_dict = {1: [prev_nuclei[0]], 2: [prev_nuclei[1]]}
        track_history_dict = {1: [0], 2: [0]}
        next_track_id_container = [3]

        # Reject all links
        def plausibility_fn(prev, curr):
            return False

        matched_prev, matched_curr, row_to_curr = solve_assignment(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            cost_threshold=1.0,
        )

        assert len(matched_prev) == 0
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_track_id_assignment(self):
        """Test that track IDs are correctly assigned."""
        cost_matrix = np.array([[0.1]], dtype=np.float32)

        prev_nuclei = [MockNucleus(label_id=1, track_id=5, track_length=3)]
        curr_nuclei = [MockNucleus(label_id=1, timepoint=1)]

        tracks_dict = {5: [prev_nuclei[0]]}
        track_history_dict = {5: [0]}
        next_track_id_container = [6]

        def plausibility_fn(prev, curr):
            return True

        solve_assignment(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            cost_threshold=1.0,
        )

        # Current nucleus should have prev's track_id
        assert curr_nuclei[0].track_id == 5
        assert curr_nuclei[0].track_length == 4  # prev.track_length + 1


# ============================================================================
# swap_if_better Tests
# ============================================================================


class TestSwapIfBetter:
    """Tests for swap_if_better function."""

    @pytest.mark.unit
    def test_mitosis_detection(self):
        """Test that mitosis is detected when both links are strong."""
        # One prev nucleus matches two current nuclei strongly
        cost_matrix = np.array(
            [
                [0.3, 0.4],  # prev[0] matches curr[0] strongly, also matches curr[1]
                [0.9, 0.9],  # prev[1] doesn't match well
            ],
            dtype=np.float32,
        )

        prev_nuclei = [
            MockNucleus(label_id=1, track_id=1, track_length=5, area=2000),
            MockNucleus(label_id=2, track_id=2, track_length=3),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1, area=1000),  # ~50% of parent
            MockNucleus(label_id=2, timepoint=1, area=900),  # ~45% of parent
        ]

        # Initial matching: prev[0] -> curr[0]
        matched_prev = {0}
        matched_curr = {0}
        row_to_curr = {0: 0}

        tracks_dict = {1: [prev_nuclei[0], curr_nuclei[0]], 2: [prev_nuclei[1]]}
        track_history_dict = {1: [0, 1], 2: [0]}
        next_track_id_container = [3]

        curr_nuclei[0].track_id = 1  # Simulate initial assignment

        def plausibility_fn(prev, curr):
            return True

        swap_if_better(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            row_to_curr=row_to_curr,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            mitosis_cost_threshold=0.7,
        )

        # curr[1] should now also be matched (as mitosis daughter)
        assert 1 in matched_curr
        assert curr_nuclei[1].parent_id == 1

    @pytest.mark.unit
    def test_swap_if_better_mitosis_does_not_rewire_first_daughter_twice(self):
        """ISSUE 3: clearing the stale parent mapping prevents a second bogus mitosis.

        After mitosis rewires curr[0] (first daughter) and curr[1] (second
        daughter) to fresh tracks, the parent row is no longer linked to any
        current nucleus. With the stale ``row_to_curr[best_row]`` left in place,
        a later iteration (curr[2], whose argmin is the same parent row) would
        re-read the obsolete cost of the already-rewired first daughter and
        trigger a *second* mitosis on it, corrupting that daughter's lineage.
        Popping best_row from ``row_to_curr`` (while keeping it in
        ``matched_prev`` so the divided parent stays consumed) makes curr[2] take
        the clean unlinked branch instead.
        """
        # prev[0] (the parent) is the argmin for all three current columns.
        cost_matrix = np.array(
            [
                [0.30, 0.35, 0.40],  # parent row: best for curr 0, 1 AND 2
                [0.90, 0.90, 0.90],
            ],
            dtype=np.float32,
        )

        prev_nuclei = [
            MockNucleus(label_id=1, track_id=1, track_length=5, area=2000),
            MockNucleus(label_id=2, track_id=2, track_length=3),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1, area=1000),  # first child (pre-linked)
            MockNucleus(label_id=2, timepoint=1, area=900),  # second child -> mitosis
            MockNucleus(label_id=3, timepoint=1, area=950),  # third, processed later
        ]

        # Initial state: parent prev[0] linked to curr[0].
        matched_prev = {0}
        matched_curr = {0}
        row_to_curr = {0: 0}
        curr_nuclei[0].track_id = 1

        tracks_dict = {1: [prev_nuclei[0], curr_nuclei[0]], 2: [prev_nuclei[1]]}
        track_history_dict = {1: [0, 1], 2: [0]}
        next_track_id_container = [3]

        def plausibility_fn(prev, curr):
            return True

        swap_if_better(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            row_to_curr=row_to_curr,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            mitosis_cost_threshold=0.7,
        )

        # Mitosis happened: first and second child got fresh, distinct tracks
        # parented by the original parent (track 1).
        d1_id = curr_nuclei[0].track_id
        d2_id = curr_nuclei[1].track_id
        assert curr_nuclei[0].parent_id == 1
        assert curr_nuclei[1].parent_id == 1
        assert d1_id != d2_id
        assert d1_id != 1 and d2_id != 1

        # The first daughter must NOT have been re-rewired by curr[2]: its fresh
        # track still holds exactly that one nucleus, and the parent recorded
        # exactly two children (no third spurious mitosis split).
        assert tracks_dict[d1_id] == [curr_nuclei[0]]
        assert prev_nuclei[0].children_ids == [d1_id, d2_id]

        # The divided parent's row must be cleared from row_to_curr (no stale
        # mapping) yet stay in matched_prev so a later pass (e.g. distance_rescue,
        # which scans rows NOT in matched_prev) cannot re-link the parent.
        assert 0 not in row_to_curr
        assert 0 in matched_prev

    @pytest.mark.unit
    def test_swap_better_assignment(self):
        """Test that assignment is swapped when better match exists."""
        cost_matrix = np.array(
            [
                [0.8, 0.2],  # prev[0] has better match with curr[1]
            ],
            dtype=np.float32,
        )

        prev_nuclei = [MockNucleus(label_id=1, track_id=1)]
        curr_nuclei = [
            MockNucleus(label_id=1, timepoint=1),
            MockNucleus(label_id=2, timepoint=1),
        ]

        # Initial (wrong) matching: prev[0] -> curr[0]
        matched_prev = {0}
        matched_curr = {0}
        row_to_curr = {0: 0}

        tracks_dict = {1: [prev_nuclei[0], curr_nuclei[0]]}
        track_history_dict = {1: [0, 1]}
        next_track_id_container = [2]

        curr_nuclei[0].track_id = 1

        def plausibility_fn(prev, curr):
            return True

        swap_if_better(
            cost_matrix=cost_matrix,
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            row_to_curr=row_to_curr,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            mitosis_cost_threshold=0.7,
        )

        # curr[1] should now be matched to prev[0]
        assert row_to_curr[0] == 1
        assert 1 in matched_curr


# ============================================================================
# distance_rescue Tests
# ============================================================================


class TestDistanceRescue:
    """Tests for distance_rescue function."""

    @pytest.mark.unit
    def test_rescue_unmatched_nuclei(self):
        """Test rescue of unmatched nuclei by proximity."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
            MockNucleus(label_id=2, centroid=(5.0, 150.0, 150.0), area=1000),  # No track yet
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 55.0, 55.0), area=1000, timepoint=1),
            MockNucleus(label_id=2, centroid=(5.0, 155.0, 155.0), area=1000, timepoint=1),
        ]

        # prev[0] matched, prev[1] unmatched; curr[0] matched, curr[1] unmatched
        matched_prev = {0}
        matched_curr = {0}

        tracks_dict = {1: [prev_nuclei[0], curr_nuclei[0]]}
        track_history_dict = {1: [0, 1]}
        next_track_id_container = [2]

        curr_nuclei[0].track_id = 1

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=50.0,  # Large enough to include the match
            min_volume_threshold=100,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
        )

        # Both should now be matched
        assert 1 in matched_prev
        assert 1 in matched_curr

    @pytest.mark.unit
    def test_rescue_respects_proximity_gate(self):
        """Test that rescue respects proximity_gate."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 150.0, 150.0), area=1000, timepoint=1),
        ]

        matched_prev = set()
        matched_curr = set()

        tracks_dict = {}
        track_history_dict = {}
        next_track_id_container = [1]

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=10.0,  # Too small - distance is ~141 pixels
            min_volume_threshold=100,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
        )

        # Should not match due to distance
        assert len(matched_prev) == 0
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_rescue_respects_volume_ratio(self):
        """Test that rescue respects volume ratio threshold."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 55.0, 55.0), area=10000, timepoint=1),  # 10x larger
        ]

        matched_prev = set()
        matched_curr = set()

        tracks_dict = {}
        track_history_dict = {}
        next_track_id_container = [1]

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=50.0,
            min_volume_threshold=100,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
            max_volume_ratio=5.0,  # 10x ratio exceeds this
        )

        # Should not match due to volume ratio
        assert len(matched_prev) == 0
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_rescue_filters_small_volumes(self):
        """Test that rescue filters nuclei below volume threshold."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=50),  # Too small
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 55.0, 55.0), area=50, timepoint=1),  # Too small
        ]

        matched_prev = set()
        matched_curr = set()

        tracks_dict = {}
        track_history_dict = {}
        next_track_id_container = [1]

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=50.0,
            min_volume_threshold=100,  # Both nuclei below this
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
        )

        # Should not match due to volume threshold
        assert len(matched_prev) == 0
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_rescue_requires_mutual_nearest_neighbor(self):
        """T9: a rescue link requires mutual nearest-neighbor agreement.

        prev A (y=50) and prev B (y=70) both have curr X (y=68) as their
        nearest current nucleus, but X is far closer to B. The old greedy
        one-directional rule let whichever prev appeared first (A) claim X,
        producing the wrong link A->X and starving B. The mutual-NN second
        pass only accepts the link when the current nucleus also picks that
        previous nucleus as its nearest, so X links to B (its true nearest)
        and A is left unmatched.
        """
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
            MockNucleus(label_id=2, centroid=(5.0, 70.0, 50.0), area=1000, track_id=2),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 68.0, 50.0), area=1000, timepoint=1),
        ]

        matched_prev: set[int] = set()
        matched_curr: set[int] = set()
        tracks_dict = {1: [prev_nuclei[0]], 2: [prev_nuclei[1]]}
        track_history_dict = {1: [0], 2: [0]}
        next_track_id_container = [3]

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=30.0,  # both A->X (18) and B->X (2) are within gate
            min_volume_threshold=100,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
        )

        # X links to its mutual nearest neighbor B (index 1), not the greedy A.
        assert 1 in matched_prev
        assert 0 not in matched_prev
        assert 0 in matched_curr
        assert curr_nuclei[0].track_id == prev_nuclei[1].track_id == 2

    @pytest.mark.unit
    def test_rescue_mutual_pair_still_links(self):
        """Control: an isolated mutual-NN pair still gets rescued."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000, track_id=1),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 54.0, 50.0), area=1000, timepoint=1),
        ]

        matched_prev: set[int] = set()
        matched_curr: set[int] = set()
        tracks_dict = {1: [prev_nuclei[0]]}
        track_history_dict = {1: [0]}
        next_track_id_container = [2]

        def plausibility_fn(prev, curr):
            return True

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=30.0,
            min_volume_threshold=100,
            plausibility_check_fn=plausibility_fn,
            tracks_dict=tracks_dict,
            track_history_dict=track_history_dict,
            next_track_id_container=next_track_id_container,
        )

        assert 0 in matched_prev
        assert 0 in matched_curr
        assert curr_nuclei[0].track_id == 1
