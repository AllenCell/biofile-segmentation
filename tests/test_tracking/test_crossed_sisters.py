"""Two neighbours dividing in the same frame, with their daughters crossed.

AICS61 at T182: 71 (719 um3) was linked to 271 and 268 while its own second daughter 269
was left parentless, and 268 was the daughter of 88 (906 um3), which the tracker carried on
as a plain continuation into its other daughter. Positions below are those events' own
(voxel = 1 um here, so the geometry reads directly in um).
"""

from __future__ import annotations

import pytest

from bfs2.tracking.mitosis_detection import repair_crossed_sisters
from bfs2.tracking.nucleus_tracker import Nucleus


def _n(tid, tp, um3, at, parent=None, kids=()):
    n = Nucleus(label_id=tid * 1000 + tp, mask=None, timepoint=tp, centroid=at, area=int(um3))
    n.track_id, n.parent_id, n.children_ids, n.volume_um3 = tid, parent, list(kids), float(um3)
    return n


def _scene(claimer_drop=474.0):
    p71, p88 = (0.0, 0.0, 0.0), (0.0, -10.0, 0.0)
    return {
        71: [_n(71, 180, 740, p71), _n(71, 181, 719, p71, kids=[271, 268])],
        88: [_n(88, 181, 906, p88), _n(88, 182, claimer_drop, (0.0, -10.0, 3.8)), _n(88, 183, 480, (0.0, -10.0, 3.8))],
        271: [_n(271, 182, 413, (-4.0, 3.0, -3.0), parent=71), _n(271, 183, 420, (-4.0, 3.0, -3.0))],
        268: [_n(268, 182, 469, (0.0, -10.0, -3.8), parent=71), _n(268, 183, 480, (0.0, -10.0, -3.8))],
        269: [_n(269, 182, 378, (4.0, -3.0, 3.0)), _n(269, 183, 390, (4.0, -3.0, 3.0))],
    }


def _run(tracks):
    return repair_crossed_sisters(tracks, voxel_xy_um=1.0, voxel_z_um=1.0, next_track_id=900)


def _kids(tracks, tid):
    return sorted(k for n in tracks[tid] for k in n.children_ids)


@pytest.mark.unit
def test_crossed_sisters_are_given_back_to_their_own_parents():
    tracks = _scene()
    assert _run(tracks) == [(88, 900, 182)]
    assert _kids(tracks, 71) == [269, 271]
    assert _kids(tracks, 88) == [268, 900]
    assert tracks[269][0].parent_id == 71 and tracks[268][0].parent_id == 88 and tracks[900][0].parent_id == 88
    assert [n.timepoint for n in tracks[88]] == [181]


@pytest.mark.unit
def test_no_neighbour_to_claim_the_daughter_leaves_the_division_alone():
    """Without a neighbour that lost the stolen daughter's volume, 268 cannot be placed."""
    tracks = _scene(claimer_drop=880.0)
    assert _run(tracks) == []
    assert _kids(tracks, 71) == [268, 271]
    assert tracks[269][0].parent_id is None


@pytest.mark.unit
def test_detections_the_parent_kept_after_its_division_become_their_own_track():
    """71 had picked up a bead at T185-T186, after its daughters were born."""
    tracks = _scene()
    tracks[71].append(_n(71, 185, 336, (6.0, -2.0, -3.0)))
    assert _run(tracks) == [(88, 900, 182), (71, 901, 182)]
    assert [n.timepoint for n in tracks[71]] == [180, 181]
    assert [n.timepoint for n in tracks[901]] == [185] and tracks[901][0].parent_id is None


def _rival(keep_z=8.0):
    """A second division at T181, 50 -> {251, 252}, whose daughter 251 also pairs with orphan 269.

    251 + 269 centre 0.5 um from 50 (``keep_z=8``) against 0 um for 271 + 269 around 71, and
    252 is the volume neighbour 60 lost at T182, just as 268 is 88's. ``keep_z=9`` makes the
    two pairs centre equally well.
    """
    p50 = (8.0, -6.0, 6.0)
    return {
        50: [_n(50, 180, 740, p50), _n(50, 181, 719, p50, kids=[251, 252])],
        60: [_n(60, 181, 906, (8.0, 4.0, 6.0)), _n(60, 182, 474, (8.0, 4.0, 9.8)), _n(60, 183, 480, (8.0, 4.0, 9.8))],
        251: [_n(251, 182, 413, (12.0, -9.0, keep_z), parent=50), _n(251, 183, 420, (12.0, -9.0, keep_z))],
        252: [_n(252, 182, 469, (8.0, 4.0, 2.2), parent=50), _n(252, 183, 480, (8.0, 4.0, 2.2))],
    }


def _claimants(tracks, child):
    return sorted(tid for tid, ns in tracks.items() for n in ns if child in n.children_ids)


@pytest.mark.unit
@pytest.mark.parametrize("rival_first", [False, True])
def test_an_orphan_two_parents_want_goes_to_the_parent_its_pair_centres_on(rival_first):
    """One orphan, two parents: the closer-centred pair wins, whichever parent is visited first."""
    tracks = {**_rival(), **_scene()} if rival_first else {**_scene(), **_rival()}
    moves = _run(tracks)
    assert _claimants(tracks, 269) == [71] and tracks[269][0].parent_id == 71
    assert moves == [(88, 900, 182)]
    assert _kids(tracks, 71) == [269, 271] and _kids(tracks, 88) == [268, 900]
    assert _kids(tracks, 50) == [251, 252] and [n.timepoint for n in tracks[60]] == [181, 182, 183]


def _stolen(keep_um3=336.0):
    """Liberali T264 (gold division of 59): 59 halved into its own continuation while 40, which
    kept its size (336 of 384 um3), took 59's second daughter 71. Positions are the run's, in um."""
    return {
        40: [_n(40, 262, 375, (36, 55, 35)), _n(40, 263, 384, (38, 56, 36), kids=[70, 71])],
        59: [_n(59, 262, 264, (38, 64, 33)), _n(59, 263, 334, (38, 64, 33)), _n(59, 264, 132, (42, 70, 32))],
        70: [_n(70, 264, keep_um3, (40, 59, 38), parent=40), _n(70, 265, 416, (40, 59, 37))],
        71: [_n(71, 264, 188, (36, 58, 34), parent=40), _n(71, 265, 138, (34, 58, 33))],
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "reclaim, keep_um3, repaired", [(False, 336.0, False), (True, 336.0, True), (True, 192.0, False)]
)
def test_a_neighbour_that_kept_its_size_gives_back_the_daughter_it_took(reclaim, keep_um3, repaired):
    """With the repair, 40 continues as 70 and 59 divides into 71 + its split continuation, so no
    daughter keeps 59's id. Off, or when 40's other daughter is half of it (40 really divided),
    nothing moves."""
    tracks = _stolen(keep_um3)
    moves = repair_crossed_sisters(
        tracks, voxel_xy_um=1.0, voxel_z_um=1.0, next_track_id=900, reclaim_from_continuing=reclaim
    )
    if not repaired:
        assert moves == [] and _kids(tracks, 40) == [70, 71] and [n.timepoint for n in tracks[59]] == [262, 263, 264]
        return
    assert moves == [(59, 900, 264), (70, 40, 264)]
    assert 70 not in tracks and [n.timepoint for n in tracks[40]] == [262, 263, 264, 265]
    assert all(n.track_id == 40 for n in tracks[40]) and _kids(tracks, 40) == []
    assert [n.timepoint for n in tracks[59]] == [262, 263] and _kids(tracks, 59) == [71, 900]
    assert tracks[71][0].parent_id == 59 and tracks[900][0].parent_id == 59


@pytest.mark.unit
@pytest.mark.parametrize("rival_first", [False, True])
def test_an_orphan_two_parents_want_equally_is_left_alone(rival_first):
    """Nothing but the track numbering could choose between them, so neither division moves."""
    tracks = {**_rival(keep_z=9.0), **_scene()} if rival_first else {**_scene(), **_rival(keep_z=9.0)}
    moves = _run(tracks)
    assert _claimants(tracks, 269) == [] and tracks[269][0].parent_id is None
    assert moves == []
    assert _kids(tracks, 71) == [268, 271] and _kids(tracks, 50) == [251, 252]


def _stolen_a_frame_late():
    """The T264 scene with 59's drop one frame early: 59 halved at T263, but its daughter 71 only
    separated from neighbour 40 at T264 (Liberali T217-T218 and T229 had this one-frame offset),
    so at 71's birth frame 59 shows no drop at all."""
    tracks = _stolen()
    tracks[59] = [_n(59, 262, 334, (38, 64, 33)), _n(59, 263, 132, (42, 70, 32)), _n(59, 264, 132, (42, 70, 32))]
    return tracks


def _reclaim(tracks, lag):
    return repair_crossed_sisters(
        tracks, voxel_xy_um=1.0, voxel_z_um=1.0, next_track_id=900, reclaim_from_continuing=True, lag_frames=lag
    )


@pytest.mark.unit
@pytest.mark.parametrize("lag, repaired", [(0, False), (1, True)])
def test_a_daughter_stolen_a_frame_after_her_mother_halved_is_given_back_with_a_lag(lag, repaired):
    tracks = _stolen_a_frame_late()
    moves = _reclaim(tracks, lag)
    if not repaired:
        assert moves == [] and _kids(tracks, 40) == [70, 71]
        return
    assert moves == [(59, 900, 264), (70, 40, 264)]
    assert _kids(tracks, 40) == [] and _kids(tracks, 59) == [71, 900]
    assert tracks[71][0].parent_id == 59 and tracks[900][0].parent_id == 59


@pytest.mark.unit
def test_the_lag_keeps_the_repairs_the_birth_frame_test_already_makes():
    """T264 (drop at the birth frame) and AICS61 T182 (crossed sisters) repair as with lag 0."""
    tracks = _stolen()
    assert _reclaim(tracks, 1) == [(59, 900, 264), (70, 40, 264)]
    tracks = _scene()
    assert repair_crossed_sisters(tracks, voxel_xy_um=1.0, voxel_z_um=1.0, next_track_id=900, lag_frames=1) == [
        (88, 900, 182)
    ]
    assert _kids(tracks, 71) == [269, 271] and _kids(tracks, 88) == [268, 900]


@pytest.mark.unit
def test_a_negative_lag_is_read_as_zero():
    """Not an empty lag window that finds no claimer: the birth-frame repair still runs."""
    assert _reclaim(_stolen(), -1) == [(59, 900, 264), (70, 40, 264)]


@pytest.mark.unit
def test_with_a_lag_a_thief_whose_continuation_grew_past_it_keeps_its_division():
    """A continuation at 1.4x the "thief" (median of its first frames) is not one that kept its size."""
    tracks = _stolen_a_frame_late()
    tracks[70] = [_n(70, 264, 520, (40, 59, 38), parent=40), _n(70, 265, 540, (40, 59, 37))]
    assert _reclaim(tracks, 1) == [] and _kids(tracks, 40) == [70, 71]


@pytest.mark.unit
def test_a_track_split_by_an_earlier_repair_is_found_under_its_new_id():
    from bfs2.tracking.mitosis_detection import _moved_id

    moves = [(5, 9, 10), (9, 12, 20)]
    assert [_moved_id(5, t, moves) for t in (9, 10, 19, 20, 30)] == [5, 9, 9, 12, 12]
    assert _moved_id(7, 30, moves) == 7
