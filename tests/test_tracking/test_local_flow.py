"""Local-flow compensation of the main assignment, for segmented nuclei as well as markers.

On CTC BF-C2DL-HSC 01 the whole field jumps ~12 px between the last two frames with cells
~19 px apart, so linking every cell from where it WAS pairs it with a neighbour; measuring
from where the local flow carried it keeps the tracks. A flow read off fewer than
``LOCAL_FLOW_MIN_NEIGHBOURS`` other cells is one or two cells' own motion, not a flow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.tracking.file_utils import estimate_search_radius
from bfs2.tracking.nucleus_tracker import (
    LOCAL_FLOW_MIN_NEIGHBOURS,
    Nucleus,
    NucleusTracker,
    extract_nuclei_from_mask,
)
from bfs2.tracking.plausibility_gates import detections_are_markers


def _disk(mask: np.ndarray, centre: np.ndarray, label: int, r: int) -> None:
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    mask[(yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= r * r] = label


def _drifting_field(shift: float = 18.0, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """40 segmented nuclei (radius 6-8 px, >= 22 px apart); the whole field drifts ``shift`` px."""
    rng = np.random.default_rng(seed)
    points: list[np.ndarray] = []
    while len(points) < 40:
        p = rng.uniform(25, 195, 2)
        if all(np.hypot(*(p - q)) >= 22 for q in points):
            points.append(p)
    before = np.array(points)
    radii = rng.integers(6, 9, len(points))
    masks = []
    for centres in (before, before + np.array([0.0, shift])):
        mask = np.zeros((230, 230), dtype=np.uint16)
        for i, (c, r) in enumerate(zip(np.round(centres).astype(int), radii, strict=True)):
            _disk(mask, c, i + 1, int(r))
        masks.append(mask)
    return masks[0], masks[1]


def _swapped(tracker: NucleusTracker, masks) -> int:
    """Track two frames; return how many nuclei did not keep their own track."""
    for t, mask in enumerate(masks):
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)
    first = {n.label_id: n.track_id for n in tracker.timepoint_nuclei[0]}
    return sum(first[n.label_id] != n.track_id for n in tracker.timepoint_nuclei[1])


@pytest.mark.unit
def test_segmented_nuclei_in_a_drifting_field_keep_their_tracks(tmp_path: Path):
    masks = _drifting_field()
    assert not detections_are_markers(np.bincount(masks[0].ravel())[1:])
    path = tmp_path / "m_T000_cp_masks.tif"
    tifffile.imwrite(path, masks[0])
    radius = estimate_search_radius([str(path)], sample_size=1)

    def tracker() -> NucleusTracker:
        return NucleusTracker(search_radius=radius, z_scale=1.0, dist_weight_in_cost=0.1, max_jump_factor=1.5)

    assert _swapped(tracker(), masks) == 0
    # Linked from where each nucleus was, the drift pairs nuclei with their neighbours.
    no_flow = tracker()
    no_flow._local_flow = lambda prev, curr: np.zeros((len(prev), 3))  # type: ignore[method-assign]
    assert _swapped(no_flow, masks) > 0


def _nuclei(points, tp: int) -> list[Nucleus]:
    return [
        Nucleus(label_id=i + 1, mask=None, timepoint=tp, centroid=(0.0, *p), area=300) for i, p in enumerate(points)
    ]


@pytest.mark.unit
def test_no_flow_is_read_off_too_few_neighbours():
    tracker = NucleusTracker(search_radius=60.0, z_scale=1.0, dist_weight_in_cost=0.1)
    before = [(100.0, 100.0 + 40.0 * i) for i in range(LOCAL_FLOW_MIN_NEIGHBOURS)]
    after = [(y, x + 10.0) for y, x in before]

    sparse = tracker._local_flow(_nuclei(before, 0), _nuclei(after, 1))
    # Each nucleus has only LOCAL_FLOW_MIN_NEIGHBOURS - 1 other links: no flow anywhere.
    assert np.all(sparse == 0.0)

    before.append((100.0, 100.0 + 40.0 * LOCAL_FLOW_MIN_NEIGHBOURS))
    after.append((100.0, 110.0 + 40.0 * LOCAL_FLOW_MIN_NEIGHBOURS))
    dense = tracker._local_flow(_nuclei(before, 0), _nuclei(after, 1))
    np.testing.assert_allclose(dense[:, 2], 10.0)
    np.testing.assert_allclose(dense[:, :2], 0.0)


@pytest.mark.unit
def test_five_independently_moving_cells_get_no_flow():
    """CTC Fluo-C2DL-MSC 02 t3 -> t4: five cells ~180 px apart each move ~145 px their own way.

    The median of the other four is their motion, not a drift, and carrying a cell by it put
    it on another cell's track.
    """
    tracker = NucleusTracker(search_radius=400.0, z_scale=1.0, dist_weight_in_cost=0.1)
    before = [(200.0, 200.0), (200.0, 380.0), (380.0, 200.0), (380.0, 380.0), (560.0, 290.0)]
    moves = [(0.0, 140.0), (140.0, 0.0), (-20.0, 150.0), (150.0, 30.0), (-140.0, -40.0)]
    after = [(y + dy, x + dx) for (y, x), (dy, dx) in zip(before, moves, strict=True)]

    assert np.all(tracker._local_flow(_nuclei(before, 0), _nuclei(after, 1)) == 0.0)


@pytest.mark.unit
def test_a_flow_far_shorter_than_the_nuclei_is_not_applied():
    """Lattice H2B spheroid: nuclei jitter ~0.7 um a frame against a 5.8 um radius, and the
    median of the neighbours' jitter shifted near-tie links onto the wrong daughters."""
    rng = np.random.default_rng(0)
    grid = np.array([(40.0 * i, 40.0 * j) for i in range(1, 7) for j in range(1, 7)])
    moved = grid + np.array([0.0, 1.0]) + rng.normal(0.0, 1.5, grid.shape)
    tracker = NucleusTracker(search_radius=60.0, z_scale=1.0, dist_weight_in_cost=0.1)

    # ~4000 voxels: radius ~9.8 px, so the ~1 px median move is 0.1 radii. The sizes vary:
    # identical ones would read as stamped markers, whose flow is always applied.
    areas = rng.integers(3600, 4400, len(grid))

    def nuclei(points, tp):
        return [
            Nucleus(label_id=i + 1, mask=None, timepoint=tp, centroid=(0.0, *p), area=int(a))
            for i, (p, a) in enumerate(zip(points, areas, strict=True))
        ]

    assert np.all(tracker._local_flow(nuclei(grid, 0), nuclei(moved, 1)) == 0.0)
    # The same field drifting by a nucleus radius is carried.
    drifted = grid + np.array([0.0, 12.0]) + rng.normal(0.0, 1.5, grid.shape)
    flow = tracker._local_flow(nuclei(grid, 0), nuclei(drifted, 1))
    assert np.all(np.abs(flow[:, 2] - 12.0) < 2.0)
