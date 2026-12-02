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
    assign_with_no_link_option,
    build_overlap_cost_matrix,
    distance_rescue,
    link_cost_lookup,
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
    @pytest.mark.parametrize(("planar", "divides"), [(False, False), (True, True)])
    def test_swap_if_better_refuses_a_small_piece_as_a_daughter(self, planar, divides):
        """A 1600 + 400 split conserves the parent but is a piece coming off it, not a division.

        Balance 0.25 is under the 3D volume floor (0.40). 2D nuclei are not gated on this
        path: there, true daughters are born far more unequal.
        """
        parent = MockNucleus(label_id=1, track_id=1, track_length=5, area=2000)
        parent.planar = planar
        curr = [MockNucleus(label_id=1, timepoint=1, area=1600), MockNucleus(label_id=2, timepoint=1, area=400)]
        curr[0].track_id = 1
        tracks = {1: [parent, curr[0]]}
        matched_curr = {0}

        swap_if_better(
            cost_matrix=np.array([[0.2, 0.4]], dtype=np.float32),
            prev_nuclei=[parent],
            curr_nuclei=curr,
            matched_prev={0},
            matched_curr=matched_curr,
            row_to_curr={0: 0},
            plausibility_check_fn=lambda p, c: True,
            tracks_dict=tracks,
            track_history_dict={1: [0, 1]},
            next_track_id_container=[3],
            mitosis_cost_threshold=0.7,
        )

        assert (curr[1].parent_id == 1) is divides
        assert (1 in matched_curr) is divides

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
        """Test that rescue respects proximity_gate when the pair is not unambiguous."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 50.0, 50.0), area=1000),
            MockNucleus(label_id=2, centroid=(5.0, 140.0, 140.0), area=1000),  # already linked elsewhere
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(5.0, 150.0, 150.0), area=1000, timepoint=1),
        ]

        matched_prev = {1}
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
        assert matched_prev == {1}
        assert len(matched_curr) == 0

    @pytest.mark.unit
    def test_rescue_links_an_unambiguous_pair_past_the_proximity_gate(self):
        """BF-C2DL-MuSC 01 T649 -> T650: the only cell in each frame, 54 px apart, is one cell."""
        prev_nuclei = [MockNucleus(label_id=1, centroid=(0.0, 530.0, 422.0), area=1389)]
        curr_nuclei = [MockNucleus(label_id=1, centroid=(0.0, 510.0, 472.0), area=2933, timepoint=1)]
        matched_prev, matched_curr, tracks_dict = set(), set(), {}

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=39.75,  # 0.6 x the 66.25 px search radius the app used
            min_volume_threshold=100,
            plausibility_check_fn=lambda p, c: True,
            tracks_dict=tracks_dict,
            track_history_dict={},
            next_track_id_container=[1],
        )

        assert (matched_prev, matched_curr) == ({0}, {0})
        assert curr_nuclei[0].track_id == prev_nuclei[0].track_id

    @pytest.mark.unit
    def test_rescue_does_not_link_a_mother_to_one_of_two_newborns_past_the_gate(self):
        """Fluo-N3DL-TRIC 01: both daughters have the ending mother as their nearest nucleus."""
        mother = MockNucleus(label_id=1, centroid=(0.0, 50.0, 50.0), area=1000)
        near = MockNucleus(label_id=2, centroid=(0.0, 50.0, 60.0), area=500, timepoint=1)
        far = MockNucleus(label_id=3, centroid=(0.0, 50.0, 38.0), area=500, timepoint=1)
        matched_prev, matched_curr = set(), set()

        distance_rescue(
            prev_nuclei=[mother],
            curr_nuclei=[near, far],
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=5.0,
            min_volume_threshold=100,
            plausibility_check_fn=lambda p, c: True,
            tracks_dict={},
            track_history_dict={},
            next_track_id_container=[1],
        )

        assert (matched_prev, matched_curr) == (set(), set())

    @pytest.mark.unit
    def test_rescue_does_not_link_past_the_gate_at_the_image_edge(self):
        """Fluo-C3DH-H157 02 T31 -> T32: a cell left through the y face and another entered."""
        leaving = MockNucleus(label_id=4, centroid=(40.0, 790.0, 324.0), area=1000)
        entering = MockNucleus(label_id=22, centroid=(40.0, 791.0, 57.0), area=1000, timepoint=1)
        leaving.touches_border = entering.touches_border = True
        matched_prev, matched_curr = set(), set()

        distance_rescue(
            prev_nuclei=[leaving],
            curr_nuclei=[entering],
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=39.75,
            min_volume_threshold=100,
            plausibility_check_fn=lambda p, c: True,
            tracks_dict={},
            track_history_dict={},
            next_track_id_container=[1],
        )

        assert (matched_prev, matched_curr) == (set(), set())

    @pytest.mark.unit
    def test_rescue_does_not_link_past_the_gate_when_a_nearer_nucleus_exists(self):
        """Mutual nearest among EVERY nucleus: a closer, already-linked neighbour vetoes the pair."""
        prev_nuclei = [
            MockNucleus(label_id=1, centroid=(0.0, 0.0, 0.0), area=1000),
            MockNucleus(label_id=2, centroid=(0.0, 0.0, 70.0), area=1000),
        ]
        curr_nuclei = [
            MockNucleus(label_id=1, centroid=(0.0, 0.0, 50.0), area=1000, timepoint=1),
            MockNucleus(label_id=2, centroid=(0.0, 0.0, 75.0), area=1000, timepoint=1),
        ]
        matched_prev, matched_curr = {1}, {1}

        distance_rescue(
            prev_nuclei=prev_nuclei,
            curr_nuclei=curr_nuclei,
            matched_prev=matched_prev,
            matched_curr=matched_curr,
            proximity_gate=39.75,
            min_volume_threshold=100,
            plausibility_check_fn=lambda p, c: True,
            tracks_dict={},
            track_history_dict={},
            next_track_id_container=[1],
        )

        assert (matched_prev, matched_curr) == ({1}, {1})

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


# =====================================================================

# No-link option in the assignment
# ============================================================================

# CTC Fluo-N3DH-CHO 01, t3 -> t4: row 0 keeps its 0.5 um link (cost 0.097); row 1 ends and
# its only candidate beyond the gate is col 1 (2.0). A forced complete matching must place
# row 1 somewhere, and 0.581 + 0.875 < 0.097 + 2.0, so the two tracks swapped.
_ENDING_NUCLEUS_COSTS = np.array([[0.097, 0.581], [0.875, 2.0]], dtype=np.float32)


@pytest.mark.unit
def test_assign_with_no_link_option_ending_nucleus_keeps_neighbours_link():
    """A nucleus that ends is left unlinked instead of stealing a neighbour's match."""
    rows, cols = assign_with_no_link_option(_ENDING_NUCLEUS_COSTS, 1.0)
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 0)]


@pytest.mark.unit
def test_assign_with_no_link_option_link_below_threshold_beats_no_link():
    """Two links whose sum exceeds the threshold are still both made when each is below it."""
    rows, cols = assign_with_no_link_option(np.array([[0.9, 2.0], [2.0, 0.9]]), 1.0)
    assert sorted(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 0), (1, 1)]


@pytest.mark.unit
def test_assign_with_no_link_option_rectangular_and_empty():
    """More current than previous nuclei, and empty frames, solve without error."""
    rows, cols = assign_with_no_link_option(np.array([[0.8, 0.2, 0.5]]), 1.0)
    assert (rows.tolist(), cols.tolist()) == ([0], [1])
    rows, cols = assign_with_no_link_option(np.zeros((0, 3)), 1.0)
    assert rows.size == 0 and cols.size == 0


@pytest.mark.unit
def test_solve_assignment_ending_nucleus_does_not_swap_tracks():
    """solve_assignment links row 0 to its own continuation and leaves row 1 to end."""
    prev = [MockNucleus(label_id=1, track_id=1), MockNucleus(label_id=2, track_id=2)]
    curr = [MockNucleus(label_id=1, timepoint=1), MockNucleus(label_id=2, timepoint=1)]
    tracks = {1: [prev[0]], 2: [prev[1]]}
    matched_prev, matched_curr, row_to_curr = solve_assignment(
        _ENDING_NUCLEUS_COSTS, prev, curr, lambda p, c: True, tracks, {}, [3], cost_threshold=1.0
    )
    assert row_to_curr == {0: 0}
    assert matched_prev == {0} and matched_curr == {0}


@pytest.mark.unit
def test_link_cost_lookup_returns_only_links_the_assignment_would_accept(prev_nuclei, curr_nuclei):
    """Below the cost threshold AND plausible -> the cost; anything else -> None."""
    cost = np.array([[0.2, 1.5, 2.0], [0.9, 0.4, 2.0], [2.0, 2.0, 0.3]], dtype=np.float32)
    refused = (prev_nuclei[2], curr_nuclei[2])

    lookup = link_cost_lookup(cost, prev_nuclei, curr_nuclei, lambda p, c: (p, c) != refused)

    assert lookup(prev_nuclei[0], curr_nuclei[0]) == pytest.approx(0.2)
    assert lookup(prev_nuclei[1], curr_nuclei[0]) == pytest.approx(0.9)
    assert lookup(prev_nuclei[0], curr_nuclei[1]) is None, "at or above the 1.0 threshold"
    assert lookup(prev_nuclei[2], curr_nuclei[2]) is None, "refused by the plausibility gate"
    assert lookup(curr_nuclei[0], prev_nuclei[0]) is None, "a nucleus outside the matrix"


@pytest.mark.unit
def test_link_cost_lookup_without_a_matrix_is_none(prev_nuclei, curr_nuclei):
    assert link_cost_lookup(None, prev_nuclei, curr_nuclei, lambda p, c: True) is None
