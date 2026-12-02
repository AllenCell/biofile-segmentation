"""Detections that are fixed-size markers (CTC GT TRA), not segmentations.

A marker's size is the stamp's, so the size-derived search radius and every volume gate
of division detection are meaningless on them. On CTC Fluo-N3DL-TRIC / -DRO /
Fluo-C2DL-Huh7 (GT markers) the size-derived radius cut every link longer than 0.9 radii
and all divisions were refused on volume.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.tracking import mitosis_detection
from bfs2.tracking.file_utils import MARKER_SEARCH_RADIUS_SPACINGS, estimate_search_radius
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask
from bfs2.tracking.plausibility_gates import detections_are_markers


def _stamp(mask: np.ndarray, centre: tuple[int, ...], label: int, r: int = 2) -> None:
    """A disk (2D) or ball (3D) of radius ``r`` pixels: the same voxel count wherever it is stamped."""
    grid = np.indices([2 * r + 1] * mask.ndim) - r
    ball = (grid**2).sum(axis=0) <= r * r
    sl = tuple(slice(c - r, c + r + 1) for c in centre)
    mask[sl][ball] = label


def _marker_frame(spacing: int = 30, n: int = 6) -> np.ndarray:
    mask = np.zeros((200, 200), dtype=np.uint16)
    for i in range(n):
        _stamp(mask, (20 + spacing * i, 100), i + 1)
    return mask


@pytest.mark.unit
def test_detections_are_markers_when_most_share_one_voxel_count():
    assert detections_are_markers([13] * 9 + [7])  # one marker clipped by the edge
    assert not detections_are_markers([13, 400, 520, 610, 380, 13])  # a segmentation
    assert not detections_are_markers([13, 13, 13])  # too few to tell


@pytest.mark.unit
def test_marker_search_radius_follows_marker_spacing_not_marker_size(tmp_path: Path):
    paths = []
    for t in range(3):
        p = tmp_path / f"m_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, _marker_frame(spacing=30))
        paths.append(str(p))

    radius = estimate_search_radius(paths, sample_size=3)

    # 2.5 x a 4-pixel stamp is 10 pixels, a third of the distance between markers.
    assert radius == pytest.approx(MARKER_SEARCH_RADIUS_SPACINGS * 30.0)


@pytest.mark.unit
def test_marker_spacing_is_measured_with_z_scaled(tmp_path: Path):
    mask = np.zeros((40, 64, 64), dtype=np.uint16)
    for i in range(6):
        _stamp(mask, (4 + 6 * i, 32, 32), i + 1)  # stacked 6 slices apart
    p = tmp_path / "m_T000_cp_masks.tif"
    tifffile.imwrite(p, mask)

    radius = estimate_search_radius([str(p)], sample_size=1, z_scale=5.0)

    assert radius == pytest.approx(MARKER_SEARCH_RADIUS_SPACINGS * 30.0)


@pytest.mark.unit
def test_segmentation_search_radius_is_unchanged(tmp_path: Path):
    mask = np.zeros((200, 200), dtype=np.uint16)
    for i, size in enumerate((6, 8, 10, 12, 14, 16)):  # six nuclei, six sizes
        mask[20 + 30 * i : 20 + 30 * i + size, 100 : 100 + size] = i + 1
    p = tmp_path / "s_T000_cp_masks.tif"
    tifffile.imwrite(p, mask)

    assert estimate_search_radius([str(p)], sample_size=1) == pytest.approx(2.5 * 11.0)


def _nuc(label, tp, centroid, area, track_id):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.volume_um3 = float(area)
    n.track_id = track_id
    return n


def _marker_frames(newborn_x: float):
    """Five still marker cells plus a mother at x=100 whose daughters are at x=94 and ``newborn_x``."""
    prev = [_nuc(i + 1, 10, (0.0, 200.0 + 40 * i, 50.0), 9, i + 1) for i in range(5)]
    mother = _nuc(9, 10, (0.0, 100.0, 100.0), 9, 9)
    cont = _nuc(9, 11, (0.0, 100.0, 94.0), 9, 9)  # the matcher kept the mother's id on one daughter
    newborn = _nuc(10, 11, (0.0, 100.0, newborn_x), 9, 50)
    curr = [_nuc(i + 1, 11, n.centroid, 9, i + 1) for i, n in enumerate(prev)] + [cont, newborn]
    tracks = {n.track_id: [n, c] for n, c in zip(prev, curr[:5], strict=True)}
    tracks[9] = [mother, cont]
    tracks[50] = [newborn]
    return prev + [mother], curr, tracks, mother, cont, newborn


@pytest.mark.unit
def test_marker_division_is_rewired_on_geometry_alone():
    """Mother, continuation and newborn are all 9-voxel markers: drop 0, conservation 2.0."""
    prev, curr, tracks, mother, cont, newborn = _marker_frames(newborn_x=107.0)

    n = mitosis_detection.detect_division_by_splitting(prev, curr, tracks, {}, [900], search_radius=30.0, z_scale=1.0)

    assert n == 1
    assert cont.parent_id == 9 and newborn.parent_id == 9
    assert sorted(mother.children_ids) == sorted([cont.track_id, newborn.track_id])


@pytest.mark.unit
def test_marker_newborn_beside_a_continuation_is_not_a_division():
    """A newborn on the SAME side of the mother as the continuation: she is not between them."""
    prev, curr, tracks, mother, cont, newborn = _marker_frames(newborn_x=86.0)

    n = mitosis_detection.detect_division_by_splitting(prev, curr, tracks, {}, [900], search_radius=30.0, z_scale=1.0)

    assert n == 0
    assert cont.track_id == 9 and not mother.children_ids


@pytest.mark.unit
def test_marker_sisters_must_be_neighbours():
    """Opposite the continuation but with another cell between them: not a sister."""
    prev, curr, tracks, mother, cont, newborn = _marker_frames(newborn_x=130.0)
    passer_prev = _nuc(8, 10, (0.0, 100.0, 150.0), 9, 8)  # passing through, not centred on the pair
    passer_curr = _nuc(8, 11, (0.0, 100.0, 121.0), 9, 8)
    tracks[8] = [passer_prev, passer_curr]

    n = mitosis_detection.detect_division_by_splitting(
        prev + [passer_prev], curr + [passer_curr], tracks, {}, [900], search_radius=30.0, z_scale=1.0
    )

    assert n == 0
    assert cont.track_id == 9 and not mother.children_ids


@pytest.mark.unit
def test_a_still_marker_beside_a_newborn_is_not_a_division():
    """The continuation sits exactly where the mother was: she never left, a cell appeared next to her."""
    prev, curr, tracks, mother, cont, newborn = _marker_frames(newborn_x=107.0)
    cont.centroid = mother.centroid

    n = mitosis_detection.detect_division_by_splitting(prev, curr, tracks, {}, [900], search_radius=30.0, z_scale=1.0)

    assert n == 0


@pytest.mark.unit
def test_marker_sisters_farther_apart_than_the_cell_spacing_are_not_a_division():
    prev, curr, tracks, mother, cont, newborn = _marker_frames(newborn_x=150.0)  # 56 apart, cells 40 apart

    n = mitosis_detection.detect_division_by_splitting(prev, curr, tracks, {}, [900], search_radius=60.0, z_scale=1.0)

    assert n == 0


@pytest.mark.unit
def test_a_marker_newborn_goes_to_the_mother_of_her_nearest_sister():
    """Both mothers pass every gate; the newborn's sister is 7 px away, the neighbour's continuation 18 px."""
    still_prev = [_nuc(i + 1, 10, (0.0, 200.0 + 40 * i, 50.0), 9, i + 1) for i in range(5)]
    still_curr = [_nuc(i + 1, 11, n.centroid, 9, i + 1) for i, n in enumerate(still_prev)]
    mother = _nuc(9, 10, (0.0, 100.0, 103.0), 9, 9)  # off-centre by 0.71 half-separations
    cont = _nuc(9, 11, (0.0, 100.0, 97.0), 9, 9)
    neighbour = _nuc(20, 10, (0.0, 100.0, 113.5), 9, 20)  # its continuation + the newborn centre on it
    neighbour_cont = _nuc(20, 11, (0.0, 100.0, 122.0), 9, 20)
    newborn = _nuc(10, 11, (0.0, 100.0, 104.0), 9, 50)
    tracks = {n.track_id: [n, c] for n, c in zip(still_prev, still_curr, strict=True)}
    tracks.update({9: [mother, cont], 20: [neighbour, neighbour_cont], 50: [newborn]})

    n = mitosis_detection.detect_division_by_splitting(
        still_prev + [mother, neighbour],
        still_curr + [cont, neighbour_cont, newborn],
        tracks,
        {},
        [900],
        search_radius=30.0,
        z_scale=1.0,
    )

    assert n == 1
    assert newborn.parent_id == 9 and cont.parent_id == 9
    assert not neighbour.children_ids


def _flowing_field(seed: int = 1, shift: float = 9.0) -> tuple[np.ndarray, np.ndarray]:
    """60 markers at least 11 px apart; the left half of the field flows 9 px to the right."""
    rng = np.random.default_rng(seed)
    points: list[np.ndarray] = []
    while len(points) < 60:
        p = rng.uniform(10, 150, 2)
        if all(np.hypot(*(p - q)) >= 11 for q in points):
            points.append(p)
    before = np.array(points)
    after = before + np.where(before[:, 1:2] < 80, np.array([0.0, shift]), 0.0)
    masks = []
    for centres in (before, after):
        mask = np.zeros((170, 170), dtype=np.uint16)
        for i, c in enumerate(np.round(centres).astype(int)):
            _stamp(mask, (int(c[0]), int(c[1])), i + 1)
        masks.append(mask)
    return masks[0], masks[1]


def _link(tracker: NucleusTracker, masks) -> int:
    """Track two frames; return how many markers did not keep their own track."""
    for t, mask in enumerate(masks):
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)
    first = {n.label_id: n.track_id for n in tracker.timepoint_nuclei[0]}
    return sum(first[n.label_id] != n.track_id for n in tracker.timepoint_nuclei[1])


@pytest.mark.unit
def test_markers_in_a_flowing_patch_keep_their_tracks(tmp_path: Path):
    masks = _flowing_field()
    path = tmp_path / "m_T000_cp_masks.tif"
    tifffile.imwrite(path, masks[0])
    radius = estimate_search_radius([str(path)], sample_size=1)

    def tracker() -> NucleusTracker:
        return NucleusTracker(search_radius=radius, z_scale=1.0, dist_weight_in_cost=0.1, max_jump_factor=1.5)

    assert _link(tracker(), masks) == 0
    # The same field linked from the markers' own positions swaps neighbours in the patch.
    no_flow = tracker()
    no_flow._local_flow = lambda prev, curr: np.zeros((len(prev), 3))  # type: ignore[method-assign]
    assert _link(no_flow, masks) > 0


@pytest.mark.unit
def test_a_marker_stamp_is_not_the_nucleus_diameter():
    """The first frame's stamps must not become the jump limit (1.5 stamps) of every later link."""
    tracker = NucleusTracker(search_radius=30.0, z_scale=1.0)
    mask = _marker_frame()
    tracker.add_timepoint(0, extract_nuclei_from_mask(mask, 0), mask)
    tracker.track_timepoint(0)

    assert tracker.avg_diameter is None


@pytest.mark.unit
def test_markers_are_relinked_across_an_empty_frame():
    """An empty frame beside marker frames must not stop gap closing on the sliding-window path."""
    tracker = NucleusTracker(search_radius=30.0, z_scale=1.0, global_window=3, max_gap_length=2)
    frames = [_marker_frame(), np.zeros((200, 200), dtype=np.uint16), _marker_frame()]
    for t, mask in enumerate(frames):
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t), mask)
        tracker.track_timepoint(t)
    while len(tracker.window_timepoints) >= 2:
        tracker._optimize_window_and_commit_first()

    first = {n.label_id: n.track_id for n in tracker.timepoint_nuclei[0]}
    assert {n.label_id: n.track_id for n in tracker.timepoint_nuclei[2]} == first
