"""Relative motion re-decides a pairing that turns a moving pair round.

Scene (4-plane band, isotropic voxels, search radius 100, no local flow: two nuclei only):
a small nucleus A and a large B sit 16 voxels apart and both move 17 voxels right, so A lands
one voxel from where B was. The segmentation also trades their sizes on that frame. Link lengths
tie (17 + 17 against 33 + 1) and the size term makes the crossed pairing -- A onto B's old
place, B jumping over it -- 0.064 cheaper, although it reverses the pair's separation vector.
"""

import numpy as np
import pytest

from bfs2.tracking.cost_functions import swap_by_relative_motion
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask

SHAPE = (4, 32, 96)


def _frame(boxes: dict[int, tuple[int, int]]) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint16)
    for label, (x0, side) in boxes.items():
        mask[:, 10 : 10 + side, x0 : x0 + side] = label
    return mask


def _track(frames: list[dict]) -> list[dict[int, int]]:
    """Per frame: label -> track id (the label names the physical nucleus)."""
    tracker = NucleusTracker(
        search_radius=100.0,
        enable_mitosis=False,
        enable_gap_closing=False,
        global_window=0,
        max_jump_factor=10.0,
        z_scale=1.0,
        dist_weight_in_cost=0.0,
        size_weight=0.05,
        enable_division_splitting=False,
    )
    for t, boxes in enumerate(frames):
        mask = _frame(boxes)
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)
    return [{n.label_id: n.track_id for n in tracker.timepoint_nuclei[t]} for t in range(len(frames))]


@pytest.mark.unit
def test_tracker_keeps_a_pair_that_moves_by_its_own_separation():
    # label: (x0 of the box, side). Centres: A 13 -> 30, B 29 -> 46 (A' is the large box now).
    still = {1: (10, 6), 2: (24, 10)}
    moved = {1: (25, 10), 2: (43, 6)}
    first, *_, last = _track([still, still, moved])
    assert last == first


def _nucleus(label: int, t: int, x: float, track_id: int) -> Nucleus:
    n = Nucleus(label, None, t, (0.0, 0.0, x), 64)
    n.track_id = track_id
    return n


def _scene(prev_x, curr_x, linked):
    """Two continuing tracks; ``linked[r]`` is the current column row r's track continues to."""
    prev = [_nucleus(k + 1, 1, x, k + 1) for k, x in enumerate(prev_x)]
    curr = [_nucleus(k + 1, 2, x, None) for k, x in enumerate(curr_x)]
    tracks = {}
    for r, c in enumerate(linked):
        curr[c].track_id = r + 1
        tracks[r + 1] = [prev[r], curr[c]]
    return prev, curr, tracks


@pytest.mark.unit
def test_swap_by_relative_motion_restores_the_pair_order():
    prev, curr, tracks = _scene([0.0, 16.0], [17.0, 34.0], linked=[1, 0])
    cost = np.array([[0.20, 0.17], [0.18, 0.20]])  # the crossed pairing (0,1),(1,0) is 0.05 cheaper
    assert swap_by_relative_motion(cost, prev, curr, lambda p, c: True, tracks, None, 1.0) == 1
    assert tracks[1][-1] is curr[0] and tracks[2][-1] is curr[1]
    assert curr[0].track_id == 1 and curr[1].track_id == 2


@pytest.mark.unit
def test_swap_by_relative_motion_leaves_a_clear_cost_margin():
    prev, curr, tracks = _scene([0.0, 16.0], [17.0, 34.0], linked=[1, 0])
    cost = np.array([[0.40, 0.17], [0.18, 0.40]])  # crossed pairing 0.45 cheaper
    assert swap_by_relative_motion(cost, prev, curr, lambda p, c: True, tracks, None, 1.0) == 0
    assert tracks[1][-1] is curr[1]


@pytest.mark.unit
def test_swap_by_relative_motion_keeps_a_pairing_that_preserves_the_pair():
    prev, curr, tracks = _scene([0.0, 16.0], [3.0, 18.0], linked=[0, 1])
    cost = np.array([[0.05, 0.12], [0.10, 0.05]])
    assert swap_by_relative_motion(cost, prev, curr, lambda p, c: True, tracks, None, 1.0) == 0


@pytest.mark.unit
def test_swap_by_relative_motion_measures_from_the_flow_carried_positions():
    # Without offsets the pairing reverses the pair; the local flow carries the previous
    # nuclei past each other's successors, so measured from there it does not.
    prev, curr, tracks = _scene([0.0, 16.0], [17.0, 34.0], linked=[1, 0])
    cost = np.array([[0.20, 0.17], [0.18, 0.20]])
    offsets = np.array([[0.0, 0.0, 40.0], [0.0, 0.0, 0.0]])
    assert swap_by_relative_motion(cost, prev, curr, lambda p, c: True, tracks, offsets, 1.0) == 0


@pytest.mark.unit
def test_swap_by_relative_motion_respects_plausibility():
    prev, curr, tracks = _scene([0.0, 16.0], [17.0, 34.0], linked=[1, 0])
    cost = np.array([[0.20, 0.17], [0.18, 0.20]])
    assert swap_by_relative_motion(cost, prev, curr, lambda p, c: False, tracks, None, 1.0) == 0
