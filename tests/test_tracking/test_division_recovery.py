"""A division where the parent track just ENDS and both daughters are brand new.

The third topology. `detect_mitosis_by_volume` needs a condensed parent and
`detect_division_by_splitting` needs one daughter to have kept the parent's track
id; when the matcher issues two fresh ids and ends the parent, neither can fire.

Every case here is taken from the hand-annotated lattice H2B series
(`testing/ANNOTATE_FINAL_v4.csv`), where 19 confirmed divisions carried no lineage
link at all -- a miss rate near 21% against the 73 that were recorded.

The negatives matter as much as the positives. Pairing on "the two largest nearby
objects" instead of on newly-born tracks picked a passing interphase neighbour as a
daughter in 11 of those 20 cases, so `test_a_passing_interphase_neighbour_is_not_a
_daughter` is the regression guard for the rule that actually distinguishes them.
"""

from __future__ import annotations

import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus

VOX = 0.14499219272808386


def _nuc(label, tp, centroid, volume_um3, track_id):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=int(volume_um3 / 0.003048))
    n.volume_um3 = float(volume_um3)
    n.track_id = track_id
    return n


def _run(tracks, **kw):
    return mitosis_detection.recover_missed_divisions(tracks, voxel_xy_um=VOX, voxel_z_um=VOX, **kw)


def _division(parent_vol=1369.0, va=646.0, vb=579.0, sep_vox=114.0, dist_vox=57.0, end=160):
    """The T160 case: parent 206 (1369 um3) -> 216 (646) + 215 (579) at T161.

    Daughters are placed symmetrically about the parent so each sits `dist_vox`
    away and they are `sep_vox` apart; at 0.145 um voxels that is 8.3 and 16.5 um,
    inside the measured 6.9-9.9 and 12.2-18.7 um bands.
    """
    parent = _nuc(31, end, (100.0, 500.0, 500.0), parent_vol, 206)
    earlier = _nuc(31, end - 1, (100.0, 500.0, 500.0), parent_vol, 206)
    half = sep_vox / 2.0
    a = _nuc(44, end + 1, (100.0, 500.0 + half, 500.0), va, 216)
    b = _nuc(45, end + 1, (100.0, 500.0 - half, 500.0), vb, 215)
    # a filler track so the movie does not end at the division
    tail = _nuc(99, end + 2, (300.0, 100.0, 100.0), 800.0, 900)
    return {206: [earlier, parent], 216: [a], 215: [b], 900: [tail]}, parent, a, b


@pytest.mark.unit
def test_the_real_t160_division_is_recovered():
    """Parent 206 ends at T160; 215 and 216 appear at T161 with no parent."""
    tracks, parent, a, b = _division()

    assert _run(tracks) == 1
    assert a.parent_id == 206 and b.parent_id == 206
    assert sorted(parent.children_ids) == [215, 216]
    assert a.parent_object_number == parent.label_id
    assert a.parent_image_number == parent.timepoint
    # Pure linking: no track is created, deleted or renumbered.
    assert set(tracks) == {206, 215, 216, 900}
    assert [n.track_id for n in tracks[206]] == [206, 206]


@pytest.mark.unit
def test_a_passing_interphase_neighbour_is_not_a_daughter():
    """The pairing bug: scoring "two largest nearby" picked a long-lived neighbour.

    Track 13 is a correctly tracked interphase nucleus that happens to sit near the
    division. It is larger than either daughter and close enough to qualify on
    geometry alone -- only its age rules it out.
    """
    tracks, parent, a, _b = _division()
    del tracks[215]  # the real second daughter is missing this time
    neighbour = [_nuc(70, t, (100.0, 500.0 - 57.0, 500.0), 900.0, 13) for t in range(150, 163)]
    tracks[13] = neighbour

    assert _run(tracks) == 0, "a pre-existing track must never be taken as a newborn daughter"
    assert all(n.parent_id is None for n in neighbour)
    assert not parent.children_ids
    assert a.parent_id is None


@pytest.mark.unit
def test_a_daughter_that_already_has_a_parent_is_left_alone():
    """An object already linked into a lineage is not available to a second parent."""
    tracks, parent, a, _b = _division()
    a.parent_id = 777

    assert _run(tracks) == 0
    assert not parent.children_ids


@pytest.mark.unit
def test_a_parent_that_already_divided_is_left_alone():
    """Recovery fills gaps; it never second-guesses a division already recorded."""
    tracks, parent, _a, _b = _division()
    parent.children_ids = [401, 402]

    assert _run(tracks) == 0
    assert parent.children_ids == [401, 402]


@pytest.mark.unit
def test_volume_must_be_conserved_across_the_division():
    """Two unrelated newborns do not sum back to the parent, and material does not
    vanish across one frame. 0.35x here against the measured 0.62-1.10 band."""
    tracks, parent, _a, _b = _division(va=250.0, vb=230.0)

    assert _run(tracks) == 0
    assert not parent.children_ids


@pytest.mark.unit
def test_two_unequal_objects_are_not_a_daughter_pair():
    """Sister nuclei are near-equal; the measured ratio never exceeded 1.35."""
    tracks, parent, _a, _b = _division(parent_vol=1200.0, va=900.0, vb=300.0)

    assert _run(tracks) == 0
    assert not parent.children_ids


@pytest.mark.unit
def test_daughters_too_far_apart_are_not_a_pair():
    """A 41 um separation is two different cells, not one anaphase pair."""
    tracks, parent, _a, _b = _division(sep_vox=280.0, dist_vox=140.0)

    assert _run(tracks) == 0
    assert not parent.children_ids


@pytest.mark.unit
def test_a_single_newborn_is_not_a_division():
    """One newborn is a relabel or a fragment; a division produces two."""
    tracks, parent, _a, _b = _division()
    del tracks[215]

    assert _run(tracks) == 0
    assert not parent.children_ids


@pytest.mark.unit
def test_a_track_ending_on_the_last_frame_is_not_a_vanished_parent():
    """It ran out of movie, so nothing can be concluded about what came next.

    Dropping the filler track does NOT exercise this: the daughters still sit one
    frame past the parent, so that parent genuinely vanished mid-movie and linking
    it is correct. The guard only fires for a track whose own last detection is the
    final frame, which is the case built here.
    """
    end = 160
    parent_prev = _nuc(31, end - 1, (100.0, 500.0, 500.0), 1369.0, 206)
    parent = _nuc(31, end, (100.0, 500.0, 500.0), 1369.0, 206)
    # Two unparented newborns on that same final frame. They cannot be daughters:
    # there is no frame after this one for a division to have resolved into.
    a = _nuc(44, end, (100.0, 557.0, 500.0), 646.0, 216)
    b = _nuc(45, end, (100.0, 443.0, 500.0), 579.0, 215)
    tracks = {206: [parent_prev, parent], 216: [a], 215: [b]}

    assert _run(tracks) == 0
    assert not parent.children_ids
    assert a.parent_id is None and b.parent_id is None


@pytest.mark.unit
def test_one_newborn_cannot_be_claimed_by_two_parents():
    """Two parents ending at the same frame must not both adopt the same daughter."""
    tracks, _parent, _a, _b = _division()
    rival_prev = _nuc(60, 159, (100.0, 500.0, 500.0), 1369.0, 300)
    rival = _nuc(60, 160, (100.0, 500.0, 500.0), 1369.0, 300)
    tracks[300] = [rival_prev, rival]

    assert _run(tracks) == 1, "exactly one parent may adopt the pair"
    claimed = [t for t in (206, 300) if _track_children(tracks, t)]
    assert len(claimed) == 1


def _track_children(tracks, tid):
    return [c for n in tracks[tid] for c in (getattr(n, "children_ids", None) or [])]


@pytest.mark.unit
def test_an_empty_or_degenerate_track_set_is_a_no_op():
    """Never raise on the shapes a real run produces at its edges."""
    assert mitosis_detection.recover_missed_divisions({}, voxel_xy_um=VOX) == 0
    assert mitosis_detection.recover_missed_divisions({1: []}, voxel_xy_um=VOX) == 0
    tracks, _p, _a, _b = _division()
    # a non-physical voxel size must disable the pass, not divide by it
    assert mitosis_detection.recover_missed_divisions(tracks, voxel_xy_um=0.0) == 0
    assert mitosis_detection.recover_missed_divisions(tracks, voxel_xy_um=float("nan")) == 0


@pytest.mark.unit
def test_a_zero_volume_parent_cannot_conserve_anything():
    """volume_um3 is absent or zero when the caller supplied no voxel size."""
    tracks, parent, _a, _b = _division()
    for n in tracks[206]:
        n.volume_um3 = 0.0

    assert _run(tracks) == 0
    assert not parent.children_ids
