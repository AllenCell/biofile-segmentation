"""A direct frame-to-frame match must not leave a nucleus on the track gap closing gave it.

Traced on real frames (T205-T220): gap closing attached a nucleus at t0+2 to a track
that ended at t0, then the t0+1 -> t0+2 match linked the same nucleus to another track.
21 nuclei sat in two track lists and the short-track filter cut the shorter copy.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.cost_functions import _leave_tracks, release_prior_claim, solve_assignment, swap_if_better
from bfs2.tracking.nucleus_tracker import Nucleus


def _n(tp, tid, label=None):
    n = Nucleus(label_id=tp if label is None else label, mask=None, timepoint=tp, centroid=(1.0, 2.0, 3.0), area=10)
    n.track_id = tid
    return n


def _members(tracks):
    return [id(m) for ms in tracks.values() for m in ms]


@pytest.mark.unit
def test_track_born_inside_the_gap_is_folded_into_the_gap_closed_track():
    a0, a1 = _n(208, 7), _n(209, 7)
    reappeared = _n(211, 7)
    born = _n(210, 9)  # the t0 -> t0+1 match missed it, so it opened a fresh track
    tracks = {7: [a0, a1, reappeared], 9: [born]}

    release_prior_claim(born, reappeared, tracks)

    assert set(tracks) == {7}
    assert tracks[7] == [a0, a1, born]
    assert born.track_id == 7
    assert (born.parent_object_number, born.parent_image_number) == (a1.label_id, 209)


@pytest.mark.unit
def test_direct_match_wins_when_the_other_track_overlaps_in_time():
    gap = [_n(205, 4), _n(206, 4), _n(207, 4)]
    reappeared = _n(210, 4)
    continuous = [_n(tp, 29) for tp in range(205, 210)]
    tracks = {4: [*gap, reappeared], 29: list(continuous)}

    release_prior_claim(continuous[-1], reappeared, tracks)

    assert tracks[4] == gap
    assert tracks[29] == continuous, "the caller appends the matched nucleus"
    assert all(m.track_id == 29 for m in continuous)


@pytest.mark.unit
def test_a_parented_track_is_not_folded_into_another_cell():
    tail = _n(209, 7)
    reappeared = _n(211, 7)
    daughter = _n(210, 9)
    daughter.parent_id = 3
    tracks = {7: [tail, reappeared], 9: [daughter]}

    release_prior_claim(daughter, reappeared, tracks)

    assert tracks == {7: [tail], 9: [daughter]}


@pytest.mark.unit
def test_an_unclaimed_nucleus_is_left_alone():
    prev, curr = _n(209, 7), _n(210, None)
    tracks = {7: [prev]}

    release_prior_claim(prev, curr, tracks)

    assert tracks == {7: [prev]}


@pytest.mark.unit
def test_same_track_claim_is_removed_so_the_caller_appends_it_once():
    prev, curr = _n(209, 7), _n(210, 7)
    tracks = {7: [prev, curr]}

    release_prior_claim(prev, curr, tracks)

    assert tracks == {7: [prev]}


@pytest.mark.unit
def test_solve_assignment_leaves_every_nucleus_on_exactly_one_track():
    ended = _n(208, 4, label=1)
    reappeared = _n(210, 4, label=5)  # gap closing: T208 -> T210
    overlapping = [_n(tp, 29, label=2) for tp in (207, 208, 209)]
    tracks = {4: [_n(207, 4, label=1), ended, reappeared], 29: list(overlapping)}

    solve_assignment(np.array([[0.1]]), [overlapping[-1]], [reappeared], lambda p, c: True, tracks, {}, [100])

    members = _members(tracks)
    assert len(members) == len(set(members))
    assert reappeared.track_id == 29
    assert reappeared in tracks[29] and reappeared not in tracks[4]


@pytest.mark.unit
def test_a_division_daughter_is_released_from_its_gap_closing_track():
    parent = _n(213, 50, label=1)
    parent.area = 20
    first = _n(214, 50, label=2)
    gap_tail = _n(211, 184, label=3)
    gap_tail.area = 30  # the claiming track was far bigger than this daughter
    second = _n(214, 184, label=4)  # gap closing: T211 -> T214 claimed it first
    tracks = {50: [parent, first], 184: [gap_tail, second]}

    swap_if_better(
        np.array([[0.2, 0.3]]), [parent], [first, second], {0}, {0}, {0: 0}, lambda p, c: True, tracks, {}, [300]
    )

    members = _members(tracks)
    assert len(members) == len(set(members))
    assert tracks[184] == [gap_tail]
    assert second.parent_id == 50 and tracks[second.track_id] == [second]


@pytest.mark.unit
def test_a_swap_refused_on_plausibility_leaves_no_nucleus_on_two_tracks():
    """The mother's match, moved to a fresh track by a refused swap, is not copied onto another one.

    3500008245 S0 T12 -> T13: a nucleus overlapping the mother better than her match failed the
    plausibility gate after the match had already been moved to a track of its own, and the mother's
    row still named it. The next nucleus swapped through that row, took the match off the mother's
    track it had already left and gave it a second fresh track while it stayed in the first. The
    tracked mask holds one id per nucleus, so the export failed: "Tracked-mask/JSON mismatch at T13:
    missing IDs [1338]".
    """
    parent = _n(12, 7, label=1)
    matched = _n(13, 7, label=2)  # the assignment's link, too weak to be one daughter of a division
    refused = _n(13, None, label=3)  # overlaps the mother best, but fails the plausibility gate
    later = _n(13, None, label=4)
    tracks = {7: [parent, matched]}

    swap_if_better(
        np.array([[0.8, 0.1, 0.2]]),
        [parent],
        [matched, refused, later],
        {0},
        {0},
        {0: 0},
        lambda p, c: c is not refused,
        tracks,
        {},
        [20],
    )

    members = _members(tracks)
    assert len(members) == len(set(members))
    assert all(n.track_id == tid for tid, nuclei in tracks.items() for n in nuclei)
    assert tracks[matched.track_id] == [matched]
    assert tracks[7] == [parent, later]


@pytest.mark.unit
def test_leave_tracks_skips_an_id_that_names_no_track():
    nucleus = _n(13, 9)
    tracks = {7: [nucleus]}  # listed under its mother's id while its own id names no track

    _leave_tracks(nucleus, tracks, 7)

    assert tracks == {}


@pytest.mark.unit
def test_a_gap_closed_cell_that_kept_its_size_is_not_taken_as_a_daughter():
    """PhC-C2DL-PSC 01 T273: a neighbour missed at T272 and gap-closed from T271 (52 -> 62 px)
    was taken as the second daughter of a mother that simply continued, and its own track
    ended at T271."""
    parent = _n(272, 50, label=1)
    parent.area = 129
    first = _n(273, 50, label=2)
    first.area = 62
    gap_tail = _n(271, 184, label=3)
    gap_tail.area = 52
    second = _n(273, 184, label=4)  # gap closing: T271 -> T273
    second.area = 92
    tracks = {50: [parent, first], 184: [gap_tail, second]}

    swap_if_better(
        np.array([[0.16, 0.42]]), [parent], [first, second], {0}, {0}, {0: 0}, lambda p, c: True, tracks, {}, [300]
    )

    assert tracks == {50: [parent, first], 184: [gap_tail, second]}
    assert not parent.children_ids and first.parent_id is None and second.parent_id is None


def _cell(tp, tid, area, centroid, label):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.track_id = tid
    return n


def _division_frames(sister_area=111_000, sister_at=(100.0, 100.0, 160.0)):
    """The T189 -> T190 shape from AICS61: parent ends, two daughters appear beside it,
    and gap closing has already attached the T191 nucleus to the parent's track. Voxel
    counts are real-scale (939 um3 at 0.145 um isotropic ~= 308k voxels, an equivalent
    diameter of ~84 voxels), because the sister search is measured against that diameter."""
    early = _cell(188, 28, 308_000, (100.0, 100.0, 100.0), 1)
    tail = _cell(189, 28, 308_000, (100.0, 100.0, 100.0), 2)  # parent, last frame
    reappeared = _cell(191, 28, 110_000, (100.0, 100.0, 60.0), 3)  # gap-closed onto the parent
    daughter = _cell(190, 196, 107_000, (100.0, 100.0, 55.0), 4)  # 45 vox from the parent
    sister = _cell(190, 195, sister_area, sister_at, 5)
    tracks = {28: [early, tail, reappeared], 196: [daughter], 195: [sister]}
    return tracks, early, tail, reappeared, daughter, sister


@pytest.mark.unit
def test_a_daughter_is_not_folded_into_a_parent_that_divided():
    """Folding one daughter back in un-ends the parent, and recover_missed_divisions -- which
    keys on a track's last detection followed by two orphans -- then never sees the division.
    All three annotated misses in AICS61 T185-T201 were erased this way."""
    tracks, early, tail, reappeared, daughter, _sister = _division_frames()

    release_prior_claim(daughter, reappeared, tracks)

    assert tracks[28] == [early, tail], "the parent must keep ending at the division"
    assert tracks[196] == [daughter] and daughter.track_id == 196
    assert reappeared not in tracks[28], "the direct match still takes the T191 nucleus"


@pytest.mark.unit
def test_a_lone_newborn_is_still_folded_when_its_sister_does_not_conserve_volume():
    """A second newborn that cannot be the other daughter must not block an ordinary reunion."""
    tracks, early, tail, _r, daughter, _s = _division_frames(sister_area=300_000)

    release_prior_claim(daughter, _r, tracks)

    assert 196 not in tracks and tracks[28] == [early, tail, daughter]


@pytest.mark.unit
def test_a_newborn_far_from_the_parent_is_not_a_sister():
    tracks, early, tail, _r, daughter, _s = _division_frames(sister_at=(100.0, 100.0, 400.0))

    release_prior_claim(daughter, _r, tracks)

    assert 196 not in tracks and tracks[28] == [early, tail, daughter]


@pytest.mark.unit
def test_fold_into_a_written_frame_is_reported_as_a_mask_correction():
    """The fold reaches back into a frame whose tracked mask was already written."""
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=50.0)
    tail, reappeared, born = _n(1135, 30, label=129), _n(1138, 30, label=129), _n(1136, 39, label=129)
    later = _n(1137, 39, label=129)
    tracker.tracks = {30: [tail, reappeared], 39: [born, later]}
    tracker.timepoint_nuclei = {1135: [tail], 1136: [born]}
    mask = np.zeros((4, 4), np.uint16)
    mask[1, 1] = 129
    tracker.build_tracked_mask(1135, mask)
    written = tracker.build_tracked_mask(1136, mask)
    assert written[1, 1] == 39

    release_prior_claim(later, reappeared, tracker.tracks)  # the T1137 -> T1138 match

    assert born.track_id == 30
    assert tracker.tracked_mask_corrections() == {1136: {39: 30}}


@pytest.mark.unit
def test_mask_correction_clears_an_orphan_whose_label_is_now_taken():
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=50.0)
    kept, dropped = _n(4, 5, label=1), _n(4, 6, label=2)
    tracker.tracks = {5: [kept], 6: [dropped]}
    tracker.timepoint_nuclei = {4: [kept, dropped]}
    mask = np.array([[1, 2]], np.uint16)
    tracker.build_tracked_mask(4, mask)

    kept.track_id = 6  # renamed onto the id the dropped nucleus was written with
    tracker.tracks = {6: [kept]}

    assert tracker.tracked_mask_corrections() == {4: {5: 6, 6: 0}}
