"""Voxel support re-decides a pairing that links a nucleus to a detection it shares no voxel with.

Scene (4-plane band, isotropic voxels, search radius 100): a large nucleus A (12 x 12) touches a
small one a (8 x 8). On the next frame the segmentation moves their shared boundary: a large
detection B covers all of a and part of A, and a small one b lies inside A's old footprint. By size
and distance A -> B, a -> b is the cheaper pairing, although a and b share no voxel; the voxels
say a -> B, A -> b.
"""

import numpy as np
import pytest

from bfs2.tracking.cost_functions import swap_by_voxel_support
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask

SHAPE = (4, 40, 40)
BEFORE = {1: (10, 22, 10, 22), 2: (22, 30, 14, 22)}  # label: (x0, x1, y0, y1): A, a
AFTER = {1: (14, 29, 10, 26), 2: (10, 13, 18, 21)}  # B (covers all of a), b (inside A)


def _frame(boxes: dict[int, tuple[int, int, int, int]]) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint16)
    for label, (x0, x1, y0, y1) in boxes.items():
        mask[:, y0:y1, x0:x1] = label
    return mask


def _track(frames: list[dict]) -> list[dict[int, int]]:
    """Per frame: label -> track id."""
    tracker = NucleusTracker(
        search_radius=100.0,
        enable_mitosis=False,
        enable_gap_closing=False,
        global_window=0,
        max_jump_factor=10.0,
        z_scale=1.0,
        dist_weight_in_cost=0.1,
        size_weight=0.7,
        enable_division_splitting=False,
    )
    for t, boxes in enumerate(frames):
        mask = _frame(boxes)
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)
    return [{n.label_id: n.track_id for n in tracker.timepoint_nuclei[t]} for t in range(len(frames))]


@pytest.mark.unit
def test_tracker_follows_the_voxels_when_a_boundary_moves():
    first, *_, last = _track([BEFORE, BEFORE, AFTER])
    # A (label 1) continues into b (label 2), a (label 2) into B (label 1).
    assert last[2] == first[1] and last[1] == first[2]


def _nucleus(label: int, t: int, area: float, track_id) -> Nucleus:
    n = Nucleus(label, None, t, (0.0, 0.0, float(label)), area)
    n.track_id = track_id
    return n


def _scene():
    prev = [_nucleus(1, 1, 576, 1), _nucleus(2, 1, 256, 2)]  # A, a
    curr = [_nucleus(1, 2, 960, 1), _nucleus(2, 2, 36, 2)]  # B, b: linked A -> B, a -> b
    tracks = {1: [prev[0], curr[0]], 2: [prev[1], curr[1]]}
    overlaps = {(1, 1): 384, (2, 1): 256, (1, 2): 36}  # a inside B, b inside A, a and b disjoint
    return prev, curr, tracks, overlaps


@pytest.mark.unit
def test_swap_by_voxel_support_exchanges_an_unsupported_pairing():
    prev, curr, tracks, overlaps = _scene()
    cost = np.array([[0.3, 0.5], [0.4, 0.6]])
    assert swap_by_voxel_support(cost, prev, curr, lambda p, c: True, tracks, overlaps) == 1
    assert tracks[1][-1] is curr[1] and tracks[2][-1] is curr[0]


@pytest.mark.unit
def test_swap_by_voxel_support_needs_both_crossed_links_supported():
    prev, curr, tracks, overlaps = _scene()
    overlaps[(1, 2)] = 18  # b only half inside A
    cost = np.array([[0.3, 0.5], [0.4, 0.6]])
    assert swap_by_voxel_support(cost, prev, curr, lambda p, c: True, tracks, overlaps) == 0


@pytest.mark.unit
def test_swap_by_voxel_support_keeps_a_pairing_the_voxels_support():
    prev, curr, tracks, overlaps = _scene()
    overlaps[(2, 2)] = 30  # a and b share most of b
    cost = np.array([[0.3, 0.5], [0.4, 0.6]])
    assert swap_by_voxel_support(cost, prev, curr, lambda p, c: True, tracks, overlaps) == 0


@pytest.mark.unit
def test_swap_by_voxel_support_needs_candidate_and_plausible_crossed_links():
    prev, curr, tracks, overlaps = _scene()
    assert (
        swap_by_voxel_support(np.array([[0.3, 1.5], [0.4, 0.6]]), prev, curr, lambda p, c: True, tracks, overlaps) == 0
    )
    cost = np.array([[0.3, 0.5], [0.4, 0.6]])
    assert swap_by_voxel_support(cost, prev, curr, lambda p, c: False, tracks, overlaps) == 0


@pytest.mark.gpu
def test_gpu_matcher_reports_the_voxel_overlaps():
    from bfs2.tracking import iou_matching

    if not iou_matching.GPU_HUNGARIAN_AVAILABLE:
        pytest.skip("no usable GPU")
    masks = [_frame(BEFORE), _frame(AFTER)]
    nuclei = [extract_nuclei_from_mask(m, t) for t, m in enumerate(masks)]
    for n in nuclei[0]:
        n.track_id = n.label_id
    overlaps: dict[tuple[int, int], int] = {}
    iou_matching.gpu_overlap_hungarian(
        masks[0],
        masks[1],
        nuclei[0],
        nuclei[1],
        100.0,
        0.1,
        lambda p, c: True,
        {n.label_id: [n] for n in nuclei[0]},
        {},
        [10],
        overlaps_out=overlaps,
    )
    expected = {}
    for p in (1, 2):
        for c in (1, 2):
            shared = int(((masks[0] == p) & (masks[1] == c)).sum())
            if shared:
                expected[(p, c)] = shared
    assert overlaps == expected
