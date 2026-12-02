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
    """A new object far too small to account for the parent's loss is not a daughter."""
    parent = _nuc(1, 10, (50.0, 50.0, 50.0), 250_000, 3)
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
    """`n` ordinary nuclei of `um3`, so the frame has a real median to measure against."""
    return [
        _nuc(start_label + i, tp, (500.0 + 40.0 * i, 500.0, 500.0), int(um3 / 0.003048), start_track + i)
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
