"""Appearance history re-decides a pairing the geometry gets wrong.

Scene (one 4-plane band, voxels isotropic, search radius 100): nuclei A (dim, uniform) and B
(bright, textured) sit side by side with two bystanders far away. On the frame they trade places
A moves 16 voxels right and B 16 left, so each lands 4 voxels from where the other was: the
crossed pairing is ~0.2 cheaper, far more than one frame's capped appearance term can outweigh.
"""

import numpy as np
import pytest

from bfs2.tracking.cost_functions import appearance_history_score, swap_by_appearance_history
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask

SHAPE = (4, 64, 64)
LOOK = {1: (100.0, 10.0), 2: (300.0, 40.0), 3: (150.0, 5.0), 4: (120.0, 15.0)}  # label: (mean, std)
STILL = {1: (10, 10), 2: (30, 10), 3: (10, 45), 4: (40, 45)}  # label: (x0, y0)
TRADED = {**STILL, 1: (26, 10), 2: (14, 10)}


def _frame(where: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = np.zeros(SHAPE, dtype=np.uint16)
    image = np.full(SHAPE, 10.0, dtype=np.float32)
    for label, (x0, y0) in where.items():
        mean, std = LOOK[label]
        box = (slice(0, 4), slice(y0, y0 + 8), slice(x0, x0 + 8))
        mask[box] = label
        values = rng.standard_normal(mask[box].shape)
        image[box] = mean + std * (values - values.mean()) / values.std()
    return mask, image


def _track(frames: list[dict], appearance_weight: float = 0.03) -> dict[int, list[int]]:
    """label -> track id of that label in each frame (the label names the physical nucleus)."""
    tracker = NucleusTracker(
        search_radius=100.0,
        enable_mitosis=False,
        enable_gap_closing=False,
        global_window=0,
        max_jump_factor=10.0,
        z_scale=1.0,
        dist_weight_in_cost=0.1,
        size_weight=0.0,
        enable_division_splitting=False,
        appearance_weight=appearance_weight,
    )
    for t, where in enumerate(frames):
        mask, image = _frame(where, seed=t)
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t, intensity=image), mask)
        tracker.track_timepoint(t)
    ids: dict[int, list[int]] = {}
    for t in range(len(frames)):
        for n in tracker.timepoint_nuclei[t]:
            ids.setdefault(n.label_id, []).append(n.track_id)
    return ids


@pytest.mark.unit
def test_appearance_history_score_sign_follows_the_candidates_order():
    hist_a = np.array([[90.0, 10.0], [91.0, 11.0], [89.0, 10.0]])
    hist_b = np.array([[290.0, 40.0], [291.0, 41.0], [289.0, 39.0]])
    spread = (50.0, 10.0)
    looks_a, looks_b = (90.0, 10.0), (290.0, 40.0)
    assert appearance_history_score(hist_a, hist_b, looks_a, looks_b, spread) > 40
    assert appearance_history_score(hist_a, hist_b, looks_b, looks_a, spread) < -40
    assert appearance_history_score(hist_a, hist_a, looks_a, looks_b, spread) == 0.0


@pytest.mark.unit
def test_tracker_keeps_identities_when_neighbours_trade_places():
    ids = _track([STILL, STILL, STILL, TRADED])
    assert len(set(ids[1])) == 1 and len(set(ids[2])) == 1
    assert ids[1][0] != ids[2][0]


@pytest.mark.unit
def test_tracker_without_appearance_follows_the_geometry():
    ids = _track([STILL, STILL, STILL, TRADED], appearance_weight=0.0)
    assert ids[1][3] == ids[2][0] and ids[2][3] == ids[1][0]


@pytest.mark.unit
def test_swap_by_appearance_history_needs_three_frames_of_history():
    def nucleus(label, t, mean, std, track_id):
        n = Nucleus(label, None, t, (0.0, 0.0, float(label)), 64)
        n.intensity_mean, n.intensity_std, n.intensity_background, n.track_id = mean, std, 0.0, track_id
        return n

    prev = [nucleus(k, 1, *LOOK[k], k) for k in (1, 2, 3)]
    curr = [nucleus(1, 2, *LOOK[2], 1), nucleus(2, 2, *LOOK[1], 2), nucleus(3, 2, *LOOK[3], 3)]
    tracks = {k: [nucleus(k, 0, *LOOK[k], k), prev[k - 1], curr[k - 1]] for k in (1, 2, 3)}
    cost = np.full((3, 3), 0.5)
    np.fill_diagonal(cost, 0.1)
    assert swap_by_appearance_history(cost, prev, curr, lambda p, c: True, tracks) == 0
    assert tracks[1][-1] is curr[0]
