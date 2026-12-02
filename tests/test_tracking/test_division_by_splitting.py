"""A division the matcher records as "continuation + new track" must be rewired.

Every case here is taken from the hand-annotated lattice H2B series
(`testing/parentless_tracks.xlsx`), where 42 confirmed divisions all shared one
signature: one daughter KEPT the parent's track id and the other appeared as a
brand-new parentless track. `detect_mitosis_by_volume` rejects all 42 -- its
percentile gate blocks 74%, its condensation gate 52%, and its combined-volume
gate 79% -- because those gates measure against the parent's interphase PEAK,
while the daughters sum to a median of 0.62x that peak.
"""

from __future__ import annotations

import pytest

from bfs2.tracking import mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus


def _nuc(label, tp, centroid, area, track_id, um3_per_vox=0.003048):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.volume_um3 = area * um3_per_vox
    n.track_id = track_id
    return n


def _run(prev, curr, tracks, next_id=900, **kw):
    container = [next_id]
    n = mitosis_detection.detect_division_by_splitting(
        prev,
        curr,
        tracks,
        {},
        container,
        search_radius=kw.pop("search_radius", 70.0),
        z_scale=kw.pop("z_scale", 1.0),
        **kw,
    )
    return n, container[0]


@pytest.mark.unit
def test_the_real_t0104_division_is_rewired():
    """Track 147 <- parent 30: 661 um3 splits into 381 + 383 (annotated T0104)."""
    parent = _nuc(31, 103, (143.0, 300.0, 568.0), 216_995, 30)  # 661 um3
    cont = _nuc(31, 104, (140.0, 297.0, 565.0), 124_900, 30)  # 381 um3, kept parent id
    newborn = _nuc(44, 104, (146.0, 305.0, 572.0), 125_800, 147)  # 383 um3, new track
    tracks = {30: [parent, cont], 147: [newborn]}

    n, next_id = _run([parent], [cont, newborn], tracks)

    assert n == 1
    assert cont.track_id != 30, "the continuation must stop carrying the parent's id"
    assert cont.parent_id == 30 and newborn.parent_id == 30
    assert sorted(parent.children_ids) == sorted([cont.track_id, newborn.track_id])
    # The parent track keeps its own history -- it must END at t-1, not vanish,
    # or the lineage the daughters point back to would be deleted.
    assert tracks[30] == [parent], "the parent track must end at the division, keeping its history"
    assert cont not in tracks[30]
    assert next_id == 901


@pytest.mark.unit
def test_an_over_merged_blob_coming_apart_is_not_a_division():
    """A 2362 um3 'parent' is two or more fused nuclei, not one dividing cell.

    Annotated merge-then-split parents had a median volume of 2362 um3 against
    822 for real divisions; the ceiling is what separates them.
    """
    parent = _nuc(1, 10, (100.0, 100.0, 100.0), 775_000, 5)  # 2362 um3
    cont = _nuc(1, 11, (98.0, 98.0, 98.0), 400_000, 5)
    newborn = _nuc(2, 11, (104.0, 104.0, 104.0), 370_000, 77)
    tracks = {5: [parent, cont], 77: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 0
    assert cont.track_id == 5, "the continuation must be left alone"
    assert not parent.children_ids


@pytest.mark.unit
def test_a_continuing_track_that_merely_shrinks_is_not_a_division():
    """Without a matching new object the parent just lost volume."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), 250_000, 3)
    cont = _nuc(1, 11, (50.0, 50.0, 50.0), 150_000, 3)
    tracks = {3: [parent, cont]}

    n, _ = _run([parent], [cont], tracks)

    assert n == 0
    assert cont.track_id == 3


@pytest.mark.unit
def test_volume_must_be_conserved_across_the_split():
    """A new object far too small to account for the parent's loss is not a daughter.

    The mother sits 15 px (0.4 radii) off the daughters' midpoint: a textbook-centred pair
    is accepted on its geometry alone (see test_textbook_geometry_*), which is not what
    this test is about.
    """
    parent = _nuc(1, 10, (50.0, 50.0 + 10.6, 50.0 - 10.6), 250_000, 3)
    cont = _nuc(1, 11, (30.0, 30.0, 30.0), 100_000, 3)  # lost 150k
    newborn = _nuc(2, 11, (70.0, 70.0, 70.0), 5_000, 88)  # only 5k appeared
    tracks = {3: [parent, cont], 88: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 0


@pytest.mark.unit
def test_a_distant_new_object_is_not_a_daughter():
    """Separation is gated by the tracker's own search radius."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), 250_000, 3)
    cont = _nuc(1, 11, (50.0, 50.0, 50.0), 130_000, 3)
    newborn = _nuc(2, 11, (400.0, 400.0, 400.0), 125_000, 99)
    tracks = {3: [parent, cont], 99: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks, search_radius=20.0)

    assert n == 0
    assert cont.track_id == 3


@pytest.mark.unit
def test_one_parent_cannot_be_claimed_by_two_newborns():
    """A parent divides once per frame; the nearer newborn wins."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), 250_000, 3)
    cont = _nuc(1, 11, (40.0, 40.0, 40.0), 125_000, 3)
    near = _nuc(2, 11, (58.0, 58.0, 58.0), 120_000, 50)
    far = _nuc(3, 11, (75.0, 75.0, 75.0), 120_000, 51)
    tracks = {3: [parent, cont], 50: [near], 51: [far]}

    n, _ = _run([parent], [cont, near, far], tracks)

    assert n == 1
    assert near.parent_id == 3
    assert far.parent_id is None, "the second newborn must not re-claim the same parent"


@pytest.mark.unit
def test_a_parent_that_already_divided_is_left_alone():
    """detect_mitosis_by_volume runs first; its result must not be re-litigated."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), 250_000, 3)
    parent.children_ids = [70, 71]
    cont = _nuc(1, 11, (40.0, 40.0, 40.0), 125_000, 3)
    newborn = _nuc(2, 11, (60.0, 60.0, 60.0), 120_000, 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 0


def _population(n, um3, tp=10, start_label=200, start_track=800):
    """`n` ordinary nuclei of about `um3`, so the frame has a real median to measure against.

    The sizes differ by a few voxels: identical voxel counts are what stamped marker
    detections look like (``detections_are_markers``), which are judged on geometry alone.
    """
    return [
        _nuc(start_label + i, tp, (500.0 + 40.0 * i, 500.0, 500.0), int(um3 / 0.003048) + i, start_track + i)
        for i in range(n)
    ]


@pytest.mark.unit
def test_a_1606_um3_parent_divides_when_the_frame_median_says_it_is_one_nucleus():
    """The reviewed T160 case. A fixed 1400 um3 ceiling rejected a confirmed division
    whose parent measured 1606. Against a ~1000 um3 frame median that parent is 1.6x
    typical -- one large nucleus, not two fused ones -- and 1.75x median admits it."""
    pop = _population(8, 1000.0)
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(1606 / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(700 / 0.003048), 3)
    newborn = _nuc(2, 11, (58.0, 58.0, 58.0), int(720 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run(pop + [parent], [cont, newborn], tracks)

    assert n == 1, "1606 um3 against a 1000 um3 median is 1.6x -- inside the 1.75x ceiling"
    assert cont.parent_id == 3 and newborn.parent_id == 3


@pytest.mark.unit
def test_a_two_nucleus_merge_is_still_refused_against_the_same_median():
    """The ceiling must still do its job. 2.0x the frame median is the signature of two
    fused nuclei, and p99 of all objects on the reviewed series is 1.95x."""
    pop = _population(8, 1000.0)
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(2100 / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(1000 / 0.003048), 3)
    newborn = _nuc(2, 11, (58.0, 58.0, 58.0), int(1020 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run(pop + [parent], [cont, newborn], tracks)

    assert n == 0, "2.1x the frame median is an over-merge coming apart, not a division"


@pytest.mark.unit
def test_the_ratio_ceiling_needs_a_population_and_cannot_lift_itself():
    """The bug the first version shipped: with one object in the frame the median IS that
    object, so `max(absolute, ratio*median)` let a 2362 um3 blob raise its own ceiling to
    4133 and admit itself. Below the population floor the absolute ceiling must apply."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(2362 / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(1150 / 0.003048), 3)
    newborn = _nuc(2, 11, (58.0, 58.0, 58.0), int(1150 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 0, "a lone object must not become its own population"


@pytest.mark.unit
@pytest.mark.parametrize("drop", [0.24, 0.21])
def test_a_division_whose_parent_barely_shrinks_is_still_rewired(drop):
    """Two reviewed cases sat just under the old 0.25 floor, at 0.24 (track 48 -> 181) and
    0.21 (track 50 -> 227). Conservation still has to hold, so a newborn must account for
    what the parent lost -- the floor alone was rejecting real anaphase."""
    pop = _population(8, 1000.0)
    pv = 950.0
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(pv / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(pv * (1 - drop) / 0.003048), 3)
    newborn = _nuc(2, 11, (58.0, 58.0, 58.0), int(pv * 0.42 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run(pop + [parent], [cont, newborn], tracks)

    assert n == 1, f"a {drop:.2f} drop with the volume conserved is a division"


@pytest.mark.unit
def test_a_continuing_track_that_shrinks_with_no_newborn_is_not_a_division():
    """Lowering the floor to 0.20 must not turn ordinary shrinkage into mitosis: with no
    newborn accounting for the lost volume there is nothing to pair the parent with."""
    pop = _population(8, 1000.0)
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(950 / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(950 * 0.78 / 0.003048), 3)
    tracks = {3: [parent, cont]}

    n, _ = _run(pop + [parent], [cont], tracks)

    assert n == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("parent_um3", "cont_um3", "newborn_um3"),
    [
        # T191: apoptotic debris (track 282, 480 um3) shedding a 74 um3 piece. Rewiring it
        # ended the debris track at T190 and handed the rest of the object to short
        # "daughter" tracks that the filter then deleted (and, in an earlier run, left
        # dangling children_ids behind).
        (480.0, 272.0, 73.6),
        # T205: long-lived debris (track 60, ~313 um3 for 105 frames) shedding a 65 um3
        # piece; the rewire split it into 60 + a single-child relabel 349.
        (419.5, 264.6, 64.8),
    ],
)
def test_debris_shedding_a_small_piece_is_not_a_division(parent_um3, cont_um3, newborn_um3):
    """Conservation and the drop both pass for a piece breaking off; only the balance
    between the two 'daughters' says it is not mitosis. Real daughters are near-equal."""
    pop = _population(8, 880.0)
    parent = _nuc(1, 10, (600.0, 522.0, 438.0), int(parent_um3 / 0.003048), 3)
    cont = _nuc(1, 11, (584.0, 511.0, 438.0), int(cont_um3 / 0.003048), 3)
    newborn = _nuc(2, 11, (598.0, 557.0, 386.0), int(newborn_um3 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run(pop + [parent], [cont, newborn], tracks)

    assert n == 0
    assert cont.track_id == 3, "the debris must keep its own track id"
    assert not parent.children_ids and newborn.parent_id is None


@pytest.mark.unit
def test_the_least_balanced_real_division_is_still_rewired():
    """The most unequal division that survives on the reviewed series (T278: 1110 um3
    -> 743 + 404, balance 0.54) must stay above the balance floor."""
    pop = _population(8, 900.0)
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), int(1110 / 0.003048), 3)
    cont = _nuc(1, 11, (45.0, 45.0, 45.0), int(743 / 0.003048), 3)
    newborn = _nuc(2, 11, (58.0, 58.0, 58.0), int(404 / 0.003048), 72)
    tracks = {3: [parent, cont], 72: [newborn]}

    n, _ = _run(pop + [parent], [cont, newborn], tracks)

    assert n == 1


@pytest.mark.unit
def test_a_mother_that_condensed_before_anaphase_is_measured_against_its_peak():
    """Fluo-N3DH-CE: the mother compacts in its last frame, so its daughters sum to far more.

    Against the last frame alone the continuation GREW (drop -0.4) and the pair holds 2.7x the
    parent; against the mother's volume two frames earlier both gates pass.
    """
    peak = _nuc(1, 8, (100.0, 100.0, 100.0), 9_000, 5)
    parent = _nuc(1, 9, (100.0, 100.0, 100.0), 4_000, 5)  # condensed
    cont = _nuc(1, 10, (100.0, 100.0, 96.0), 5_600, 5)
    newborn = _nuc(2, 10, (100.0, 100.0, 104.0), 5_200, 77)
    tracks = {5: [peak, parent, cont], 77: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)
    assert n == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5

    # The same frame without the earlier, larger volume in the track is still refused.
    parent2 = _nuc(1, 9, (100.0, 100.0, 100.0), 4_000, 6)
    cont2 = _nuc(1, 10, (100.0, 100.0, 96.0), 5_600, 6)
    newborn2 = _nuc(2, 10, (100.0, 100.0, 104.0), 5_200, 78)
    n2, _ = _run([parent2], [cont2, newborn2], {6: [parent2, cont2], 78: [newborn2]})
    assert n2 == 0


@pytest.mark.unit
def test_a_neighbour_paired_with_a_daughter_off_to_one_side_is_not_a_division():
    """Fluo-N3DH-CE: a shrinking neighbour + another mother's daughter 10 um away.

    Every volume gate passes, but the pair's midpoint sits ~1.5 parent radii from the
    "parent"; a real mother's daughters leave on either side of it.
    """
    parent = _nuc(1, 9, (100.0, 100.0, 100.0), 10_000, 5)  # radius ~13.4 px
    cont = _nuc(1, 10, (100.0, 100.0, 101.0), 6_500, 5)
    newborn = _nuc(2, 10, (100.0, 100.0, 140.0), 5_500, 77)  # midpoint 20.5 px off
    tracks = {5: [parent, cont], 77: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)
    assert n == 0
    assert cont.track_id == 5 and newborn.parent_id is None


def _stolen_daughter_frame(relink_gap):
    """Mother M keeps one daughter; neighbour N took the other; N's own next is left newborn.

    Fluo-N3DH-CE 02 T121: one-to-one assignment cannot give M two nuclei, so the daughter
    sitting nearer N than N's own next detection went to N, and that detection became a
    parentless newborn with no dividing cell beside it.
    """
    mother = _nuc(1, 9, (100.0, 100.0, 100.0), 200_000, 1)
    neighbour = _nuc(2, 9, (100.0, 100.0, 160.0), 180_000, 2)
    kept = _nuc(1, 10, (100.0, 100.0, 85.0), 110_000, 1)  # M's continuation
    stolen = _nuc(2, 10, (100.0, 100.0, 118.0), 100_000, 2)  # M's daughter, linked to N
    newborn = _nuc(3, 10, (100.0, 100.0, 165.0), 180_000, 40)  # N's own next detection
    tracks = {1: [mother, kept], 2: [neighbour, stolen], 40: [newborn]}
    costs = {(id(neighbour), id(stolen)): 0.30, (id(neighbour), id(newborn)): 0.30 + relink_gap}

    def link_cost(prev_n, curr_n):
        return costs.get((id(prev_n), id(curr_n)))

    return (mother, neighbour, kept, stolen, newborn), tracks, link_cost


@pytest.mark.unit
def test_a_daughter_taken_by_a_neighbour_is_given_back_to_its_mother():
    """The newborn continues the neighbour and the nucleus the neighbour held is M's daughter."""
    (mother, neighbour, kept, stolen, newborn), tracks, link_cost = _stolen_daughter_frame(relink_gap=0.05)

    n, _ = _run([mother, neighbour], [kept, stolen, newborn], tracks, link_cost=link_cost)

    assert n == 1
    assert newborn.track_id == 2 and tracks[2] == [neighbour, newborn], "the newborn must continue the neighbour"
    assert newborn.parent_id is None and newborn.parent_object_number == neighbour.label_id
    assert stolen.parent_id == 1 and kept.parent_id == 1
    assert sorted(mother.children_ids) == sorted([kept.track_id, stolen.track_id])
    assert tracks[stolen.track_id] == [stolen] and tracks[1] == [mother]
    assert all(len({m.timepoint for m in ns}) == len(ns) for ns in tracks.values()), "one nucleus per track per frame"


@pytest.mark.unit
def test_a_neighbour_keeps_its_link_when_the_newborn_is_a_clearly_worse_match():
    """The relink only breaks a near-tie; a clear preference of the assignment step stands."""
    (mother, neighbour, kept, stolen, newborn), tracks, link_cost = _stolen_daughter_frame(relink_gap=0.30)

    n, _ = _run([mother, neighbour], [kept, stolen, newborn], tracks, link_cost=link_cost)

    assert n == 0
    assert stolen.track_id == 2 and newborn.track_id == 40
    assert not mother.children_ids


@pytest.mark.unit
def test_a_daughter_the_assignment_step_would_never_link_is_not_relinked():
    """A link the assignment step refuses (cost None) cannot be used to free a daughter."""
    (mother, neighbour, kept, stolen, newborn), tracks, _ = _stolen_daughter_frame(relink_gap=0.0)

    n, _ = _run([mother, neighbour], [kept, stolen, newborn], tracks, link_cost=lambda p, c: None)

    assert n == 0
    assert newborn.track_id == 40


def _chain_frame(step_gap):
    """M's daughter is held by N1, N1's own next by N2, and N2's own next is the newborn.

    BF-C2DL-HSC 01 T1623: two sisters circling a dividing cell. Neither neighbour can take the
    newborn directly, so freeing the daughter takes moving both neighbours one link along.
    """
    mother = _nuc(1, 9, (100.0, 100.0, 100.0), 200_000, 1)
    n1 = _nuc(2, 9, (100.0, 100.0, 160.0), 180_000, 2)
    n2 = _nuc(3, 9, (100.0, 100.0, 220.0), 180_000, 3)
    kept = _nuc(1, 10, (100.0, 100.0, 85.0), 110_000, 1)  # M's continuation
    stolen = _nuc(2, 10, (100.0, 100.0, 118.0), 100_000, 2)  # M's daughter, linked to N1
    n1_next = _nuc(3, 10, (100.0, 100.0, 165.0), 180_000, 3)  # N1's own next, linked to N2
    newborn = _nuc(4, 10, (100.0, 100.0, 225.0), 180_000, 40)  # N2's own next
    tracks = {1: [mother, kept], 2: [n1, stolen], 3: [n2, n1_next], 40: [newborn]}
    costs = {
        (id(n1), id(stolen)): 0.30,
        (id(n1), id(n1_next)): 0.30 + step_gap,
        (id(n2), id(n1_next)): 0.20,
        (id(n2), id(newborn)): 0.20 + step_gap,
    }

    def link_cost(prev_n, curr_n):
        return costs.get((id(prev_n), id(curr_n)))

    return (mother, n1, n2, kept, stolen, n1_next, newborn), tracks, link_cost


@pytest.mark.unit
def test_a_daughter_freed_by_moving_two_neighbours_along_is_given_back_to_its_mother():
    """Each neighbour takes its own next nucleus back, and the freed nucleus is M's daughter."""
    (mother, n1, n2, kept, stolen, n1_next, newborn), tracks, link_cost = _chain_frame(step_gap=0.04)

    n, _ = _run([mother, n1, n2], [kept, stolen, n1_next, newborn], tracks, link_cost=link_cost)

    assert n == 1
    assert tracks[3] == [n2, newborn] and newborn.parent_object_number == n2.label_id
    assert tracks[2] == [n1, n1_next] and n1_next.parent_object_number == n1.label_id
    assert stolen.parent_id == 1 and kept.parent_id == 1
    assert sorted(mother.children_ids) == sorted([kept.track_id, stolen.track_id])
    assert tracks[stolen.track_id] == [stolen] and tracks[1] == [mother]
    assert all(len({m.timepoint for m in ns}) == len(ns) for ns in tracks.values()), "one nucleus per track per frame"


@pytest.mark.unit
def test_a_chain_of_links_is_held_to_the_margin_in_total():
    """Two moves each inside the single-relink margin, together outside it: nothing changes."""
    (mother, n1, n2, kept, stolen, n1_next, newborn), tracks, link_cost = _chain_frame(step_gap=0.06)

    n, _ = _run([mother, n1, n2], [kept, stolen, n1_next, newborn], tracks, link_cost=link_cost)

    assert n == 0
    assert stolen.track_id == 2 and n1_next.track_id == 3 and newborn.track_id == 40
    assert not mother.children_ids


@pytest.mark.unit
def test_a_continuation_that_stayed_put_beside_a_newborn_is_not_a_division():
    """The mother must lie BETWEEN its daughters, not at one end of the pair.

    Centred within one radius (midpoint 15 px off, radius ~36) and every volume gate
    passes, but the "continuation" sits exactly where the parent was.
    """
    parent = _nuc(1, 9, (100.0, 100.0, 100.0), 200_000, 5)
    cont = _nuc(1, 10, (100.0, 100.0, 100.0), 110_000, 5)
    newborn = _nuc(2, 10, (100.0, 100.0, 130.0), 100_000, 77)
    tracks = {5: [parent, cont], 77: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 0
    assert cont.track_id == 5 and newborn.parent_id is None


@pytest.mark.unit
def test_an_asymmetric_division_inside_the_measured_sister_ratio_is_rewired():
    """Sisters 2.05x apart: above the old 2.0 cut, below the 2.09 measured p99 on Fluo-N3DH-CE."""
    parent = _nuc(1, 9, (100.0, 100.0, 100.0), 200_000, 5)
    cont = _nuc(1, 10, (100.0, 100.0, 88.0), 140_000, 5)
    newborn = _nuc(2, 10, (100.0, 100.0, 112.0), 68_300, 77)
    tracks = {5: [parent, cont], 77: [newborn]}

    n, _ = _run([parent], [cont, newborn], tracks)

    assert n == 1
    assert cont.parent_id == 5 and newborn.parent_id == 5


def _continuing_population(losses, um3=120.0, earlier=None):
    """Nuclei that continue from T10 to T11 losing ``losses[i]`` of their volume: the frame's own noise.

    Each track also has two earlier links (T8->T9->T10) losing ``earlier`` (default: ``losses``),
    so the noise floor sees the 20 losses a p95 needs.
    """
    earlier = losses if earlier is None else earlier
    prev, curr, tracks = [], [], {}
    for i, loss in enumerate(losses):
        x = 500.0 + 40.0 * i
        size = um3 / (1 - earlier[i]) ** 2
        history = [
            _nuc(200 + i, t, (x, 500.0, 500.0), int(size * (1 - earlier[i]) ** k / 0.003048), 800 + i)
            for k, t in enumerate((8, 9))
        ]
        a = _nuc(200 + i, 10, (x, 500.0, 500.0), int(um3 / 0.003048), 800 + i)
        b = _nuc(200 + i, 11, (x, 500.0, 501.0), int(um3 * (1 - loss) / 0.003048), 800 + i)
        prev.append(a)
        curr.append(b)
        tracks[800 + i] = [*history, a, b]
    return prev, curr, tracks


def _sim_division(parent_um3, cont_um3, newborn_um3):
    """Fluo-N3DH-SIM+ geometry: daughters either side of the mother, centred on it."""
    parent = _nuc(1, 10, (100.0, 100.0, 100.0), int(parent_um3 / 0.003048), 3)
    cont = _nuc(1, 11, (100.0, 100.0, 85.0), int(cont_um3 / 0.003048), 3)
    newborn = _nuc(2, 11, (100.0, 100.0, 118.0), int(newborn_um3 / 0.003048), 77)
    return parent, cont, newborn


QUIET = [0.01, -0.01, 0.005, 0.0, 0.012, -0.004, 0.008, 0.002]  # Fluo-N3DH-SIM+ per-frame noise
NOISY = [0.25, 0.3, -0.1, 0.22, 0.05, 0.28, -0.2, 0.26]  # a frame that loses >0.2 routinely


@pytest.mark.unit
def test_daughters_summing_past_the_strict_ceiling_divide_when_nothing_else_explains_them():
    """CTC Fluo-N3DH-SIM+ 02 GT track 25 at T22: a 94.6 um3 mother, daughters 72.1 + 82.8.

    The pair holds 1.64x the mother, over the strict 1.40 ceiling. The simulator draws a
    daughter's size independently of its mother's, and a daughter no larger than its mother
    still bounds the sum at 2x.
    """
    prev, curr, tracks = _continuing_population(QUIET)
    parent, cont, newborn = _sim_division(94.6, 72.1, 82.8)
    tracks.update({3: [parent, cont], 77: [newborn]})

    n, _ = _run(prev + [parent], curr + [cont, newborn], tracks)

    assert n == 1
    assert cont.parent_id == 3 and newborn.parent_id == 3


@pytest.mark.unit
def test_a_continuing_daughter_that_lost_less_than_drop_min_divides_in_a_quiet_frame():
    """CTC Fluo-N3DH-SIM+ 02 GT track 12 at T9: the kept daughter holds 82% of the 93 um3 mother.

    An 18% loss is under the 0.20 floor measured on lattice data, but this frame's other
    nuclei change by about 1%, so 18% is not noise.
    """
    prev, curr, tracks = _continuing_population(QUIET)
    parent, cont, newborn = _sim_division(93.0, 76.3, 83.2)
    tracks.update({3: [parent, cont], 77: [newborn]})

    n, _ = _run(prev + [parent], curr + [cont, newborn], tracks)

    assert n == 1
    assert cont.parent_id == 3 and newborn.parent_id == 3


@pytest.mark.unit
def test_a_few_cell_frame_that_looks_quiet_borrows_the_noise_of_the_frames_before_it():
    """CTC DIC-C2DH-HeLa 01 T58: 13 cells, none losing much in that one frame (floor 0.08), while
    the sequence's links lose >20% in 3.7% of cases (p95 0.16-0.18). A cell entering beside a
    mother that kept 90% of her peak was rewired into her daughter under the quiet gates."""
    prev, curr, tracks = _continuing_population(QUIET, earlier=NOISY)
    parent, cont, newborn = _sim_division(93.0, 76.3, 83.2)
    tracks.update({3: [parent, cont], 77: [newborn]})

    n, _ = _run(prev + [parent], curr + [cont, newborn], tracks)

    assert n == 0
    assert cont.track_id == 3 and newborn.parent_id is None


@pytest.mark.unit
def test_a_series_too_short_for_a_noise_estimate_has_no_quiet_gates():
    prev, curr, tracks = _continuing_population(QUIET)
    for track in tracks.values():
        del track[:2]
    parent, cont, newborn = _sim_division(93.0, 76.3, 83.2)
    tracks.update({3: [parent, cont], 77: [newborn]})

    n, _ = _run(prev + [parent], curr + [cont, newborn], tracks)

    assert n == 0


@pytest.mark.unit
def test_the_same_small_loss_is_not_a_division_in_a_noisy_frame():
    """Where continuing nuclei routinely lose 20-30%, an 18% loss says nothing: the floor stays 0.20."""
    prev, curr, tracks = _continuing_population(NOISY)
    parent, cont, newborn = _sim_division(93.0, 76.3, 83.2)
    tracks.update({3: [parent, cont], 77: [newborn]})

    n, _ = _run(prev + [parent], curr + [cont, newborn], tracks)

    assert n == 0
    assert cont.track_id == 3 and newborn.parent_id is None


@pytest.mark.unit
def test_a_strict_division_is_not_taken_over_by_a_better_centred_fallback_one():
    """Fluo-N3DH-CE 01/02: applied globally, the 2.0 ceiling let a continuing neighbour claim
    another mother's daughter 8 times. The fallback gates only see what no strict division claimed."""
    prev, curr, tracks = _continuing_population(QUIET)
    newborn = _nuc(9, 11, (100.0, 100.0, 118.0), int(80 / 0.003048), 77)
    # The real mother: conserves volume (1.0x), daughter pair centred 6 px off.
    mother = _nuc(1, 10, (100.0, 100.0, 106.0), int(160 / 0.003048), 3)
    kept = _nuc(1, 11, (100.0, 100.0, 82.0), int(80 / 0.003048), 3)
    # A neighbour that shrank 24%, with the newborn and its own continuation exactly either
    # side of it (centring 0), holding 1.61x its volume.
    neighbour = _nuc(2, 10, (100.0, 90.0, 118.0), int(94 / 0.003048), 4)
    shrunk = _nuc(2, 11, (100.0, 80.0, 118.0), int(94 * 0.76 / 0.003048), 4)
    tracks.update({3: [mother, kept], 4: [neighbour, shrunk], 77: [newborn]})

    n, _ = _run(prev + [mother, neighbour], curr + [kept, shrunk, newborn], tracks)

    assert n == 1
    assert newborn.parent_id == 3 and kept.parent_id == 3
    assert shrunk.track_id == 4, "the neighbour keeps its own track"
