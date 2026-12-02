"""Rejoining the pieces a prophase nucleus shatters into.

Annotated on the AICS61 lattice series: a nucleus of 2129 um3 is segmented at the next
frame as 1051 um3 plus a 144 um3 piece; the piece becomes a 1-frame track, the
min_track_length gate deletes it, and the nucleus silently loses half its volume. A real
division must not be collapsed the same way: its daughters conserve the parent's volume.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.fragment_rejoin import (
    FragmentRejoiner,
    absorb_specks,
    plan_fragment_rejoins,
    rejoin_fragments,
)

VOXEL = 1.0


def _track(tid, start, volumes, label=None):
    return [
        {"timepoint": start + i, "label_id": label or tid, "volume_um3": v, "centroid": [5.0, 5.0, 5.0]}
        for i, v in enumerate(volumes)
    ]


def _population(extra=None):
    tracks = {str(10 + i): _track(10 + i, 100, [800] * 12) for i in range(5)}
    tracks.update(extra or {})
    return tracks


@pytest.mark.unit
def test_plan_flags_a_nucleus_that_suddenly_loses_half_its_volume():
    tracks = _population({"1": _track(1, 100, [2100] * 6 + [1050] * 6)})

    plan = plan_fragment_rejoins(tracks)

    assert 106 in plan and 1 in plan[106]


@pytest.mark.unit
def test_plan_ignores_a_nucleus_that_merely_shrinks_a_little():
    tracks = _population({"1": _track(1, 100, [2100] * 6 + [1900] * 6)})

    assert plan_fragment_rejoins(tracks) == {}


@pytest.mark.unit
def test_plan_ignores_a_young_track():
    """The anchor must have a history, or a flickering piece could swallow its neighbours."""
    tracks = _population({"1": _track(1, 100, [2100, 1050])})

    assert plan_fragment_rejoins(tracks) == {}


@pytest.mark.unit
def test_plan_ignores_a_drop_across_a_gap():
    tracks = _population()
    dets = _track(1, 100, [2100] * 6)
    dets.append({"timepoint": 108, "label_id": 1, "volume_um3": 1050, "centroid": [5.0, 5.0, 5.0]})
    tracks["1"] = dets

    assert plan_fragment_rejoins(tracks) == {}


def _shatter():
    """Previous frame: one nucleus. Current frame: a survivor plus a small shard."""
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7  # 432 voxels
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:14] = 7  # survivor, 288 voxels
    current[1:5, 2:8, 16:18] = 9  # shard, 48 voxels, inside the old footprint
    return previous, current


@pytest.mark.unit
def test_shards_are_merged_back_into_the_survivor():
    previous, current = _shatter()

    out, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 432.0}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )

    assert (merged, skipped) == (1, 0)
    assert 9 not in np.unique(out), "the shard now carries the survivor's label"
    assert int((out == 7).sum()) == 288 + 48


@pytest.mark.unit
def test_a_division_is_not_collapsed():
    """Two daughters conserve the parent's volume, so the pieces must be left alone."""
    previous, current = _shatter()
    current[1:5, 2:8, 14:20] = 9  # the second object is now nearly half the parent

    out, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 432.0}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )

    assert (merged, skipped) == (0, 1)
    assert set(np.unique(out)) == {0, 7, 9}


@pytest.mark.unit
def test_a_shard_outside_the_previous_nucleus_is_left_alone():
    previous, current = _shatter()
    previous[1:5, 2:8, 15:20] = 0  # the shard's ground is no longer part of the nucleus

    _, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 300.0}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )

    assert (merged, skipped) == (0, 1)


@pytest.mark.unit
def test_a_neighbouring_nucleus_is_never_absorbed():
    previous, current = _shatter()
    current[1:5, 2:8, 16:18] = 9
    # the "shard" is a full-sized nucleus: above the piece ceiling
    out, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 432.0}, voxel_volume_um3=VOXEL, median_volume_um3=40.0
    )

    assert (merged, skipped) == (0, 1)
    assert 9 in np.unique(out)


@pytest.mark.unit
def test_every_refusal_says_which_guard_stopped_it(caplog):
    """A planned rejoin that does not happen has to say why.

    On a 200-frame lattice run this gate planned 322 rejoins, applied 6, and skipped 316
    leaving nothing in the log but the final tally -- so a reviewer asking "why was that
    shard not joined?" had no way to find out. Worse, "no shard qualified" is an aggregate
    of four separate rejections, so even the count did not say which guard was working.
    """
    import logging

    previous, current = _shatter()

    def refusal(mask, prev, **kwargs):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="bfs2.tracking.fragment_rejoin"):
            _, merged, skipped = rejoin_fragments(mask, prev, {7}, voxel_volume_um3=VOXEL, timepoint=108, **kwargs)
        assert (merged, skipped) == (0, 1)
        lines = [r.getMessage() for r in caplog.records]
        assert len(lines) == 1, f"expected exactly one refusal line, got {lines}"
        assert "T108" in lines[0] and "label 7" in lines[0], lines[0]
        return lines[0]

    division = current.copy()
    division[1:5, 2:8, 14:20] = 9  # daughters conserve the parent's volume
    assert "division, not a shatter" in refusal(
        division, previous, previous_volume_um3={7: 432.0}, median_volume_um3=400.0
    )

    # a full-sized neighbour, above the piece ceiling
    assert "piece ceiling" in refusal(current.copy(), previous, previous_volume_um3={7: 432.0}, median_volume_um3=40.0)

    # A shard STRADDLING the old footprint: enumerated as a candidate because part of it
    # overlaps, but only a third of its own volume lies inside. Moving a shard entirely
    # outside does NOT reach this guard -- candidates are drawn from voxels under the anchor,
    # so it is never a candidate and the refusal is "the nucleus holds no other object".
    straddling = current.copy()
    straddling[1:5, 2:8, 16:18] = 0  # drop the original shard
    straddling[1:5, 2:8, 18:24] = 9  # 144 um3, of which only 48 lies inside the old nucleus
    assert "below the 50% floor" in refusal(
        straddling, previous, previous_volume_um3={7: 432.0}, median_volume_um3=400.0
    )


def _speck():
    """A nucleus that kept its volume, with a speck ATTACHED to it.

    Deliberately not ``_shatter()``: that fixture leaves a two-voxel gap between survivor
    and shard, so the speck touches nothing. ``rejoin_fragments`` tolerates that (an empty
    contact set reads as uncontested and it merges anyway); ``absorb_specks`` will not
    absorb an object on geometry alone, and the real T168 shard touches its nucleus over
    14,600 voxels.
    """
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7  # 432 voxels
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:14] = 7  # survivor, 288 voxels
    current[1:5, 2:8, 14:16] = 9  # speck, 48 voxels, abutting and inside the old footprint
    return previous, current


@pytest.mark.unit
def test_a_speck_inside_one_nucleus_is_absorbed():
    """The shape the rejoin gate cannot express, and the reviewer's T167/T168 case.

    Track 122 KEPT its volume (857 -> 814 um3) while a 110 um3 speck appeared beside it,
    98% inside its own previous footprint and touching it 14600 voxels to 4. No volume drop
    means the planner never names the survivor, and the union test reads the pair at 101%
    of the anchor and calls it a division -- so nothing could reach it.
    """
    previous, current = _speck()

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 1
    assert 9 not in np.unique(out), "the speck now carries the nucleus's label"
    assert int((out == 7).sum()) == 288 + 48


@pytest.mark.unit
def test_a_daughter_sized_object_is_never_absorbed():
    """The guard that matters. Anaphase daughters measured 326-548 um3 on this series --
    0.36-0.60x the frame median -- so the 0.25x ceiling has to exclude them by construction.
    Deleting a daughter teaches the segmentation model to erase them."""
    previous, current = _speck()
    current[1:5, 2:8, 14:20] = 9  # 144 vox = 0.36x a 400 um3 median: in the daughter band

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 0
    assert 9 in np.unique(out)


def _bead():
    """A fiducial bead resting on a nucleus that shed nothing.

    Geometrically identical to ``_speck()`` as far as every shape gate can tell: small,
    abutting, and wholly inside the nucleus's previous-frame footprint. The difference is
    provenance, and provenance shows up only in volume -- putting this speck back restores
    the previous nucleus exactly (384 + 48 = 432), so the nucleus lost nothing and the
    speck was never part of it.

    A reviewer found 8 such beads absorbed into nuclei on the AICS61 series.
    """
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7  # 432 voxels
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:18] = 7  # 384 voxels -- the nucleus is intact
    current[1:5, 2:8, 18:20] = 9  # 48 voxels, abutting and inside the old footprint
    return previous, current


@pytest.mark.unit
def test_a_bead_on_a_nucleus_that_shed_nothing_is_not_absorbed():
    """Every shape gate passes here; only the volume history says no."""
    previous, current = _bead()

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 0
    assert 9 in np.unique(out), "the bead keeps its own label"
    assert int((out == 7).sum()) == 384, "the nucleus is untouched"


@pytest.mark.unit
def test_the_shrink_guard_is_measured_on_the_REUNITED_object():
    """Regression guard for an analytical error, not for a code path.

    Measuring the nucleus against its neighbour alone -- ``anchor_then - winner_now`` --
    looks reasonable and is nearly free to satisfy: when the nucleus holds steady that
    difference IS the speck's own size, so it clears any threshold below 1.0 and every
    bead is absorbed. The quantity that separates them is the reunited object,
    ``anchor_then - (winner_now + size)``: put the speck back and the nucleus must still
    be smaller than it was.
    """
    anchor_then, winner_now, size = 432, 384, 48  # the _bead() fixture
    assert anchor_then - winner_now >= 0.5 * size, "the naive form would have absorbed it"
    assert anchor_then - winner_now - size < 0.5 * size, "the shipped form refuses it"

    survivor, speck = 288, 48  # the _speck() fixture, a genuine shard
    assert anchor_then - survivor - speck >= 0.5 * speck, "a real shard still absorbs"


@pytest.mark.unit
def test_a_nucleus_that_shed_just_enough_still_absorbs_its_shard():
    """The threshold itself: the nucleus must have lost half the shard's volume on top
    of the shard. 432 -> 360 leaves exactly 24 voxels of loss against a 48-voxel shard."""
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7  # 432
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:17] = 7  # 360
    current[1:5, 2:8, 17:19] = 9  # 48, abutting, inside the old footprint

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 1
    assert 9 not in np.unique(out)
    assert int((out == 7).sum()) == 360 + 48


@pytest.mark.unit
def test_a_speck_touching_two_objects_almost_equally_is_left_alone():
    """A speck between two nuclei belongs to neither on this evidence."""
    previous, current = _speck()
    current[1:5, 2:8, 16:20] = 11  # a second object hard against the speck's other side

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 0, "a near-tie in contact is not evidence of attachment"
    assert 9 in np.unique(out)


@pytest.mark.unit
def test_a_zero_dilation_absorbs_nothing_rather_than_dilating_to_convergence():
    """scipy reads ``iterations < 1`` as "repeat until the result stops changing".

    So a zero dilation would not switch the contact test off -- it would grow the
    neighbourhood until it converged, measure contact against whatever it swallowed, and
    absorb on that. Zero means no neighbourhood, so attachment cannot be shown.
    """
    previous, current = _speck()

    out, absorbed = absorb_specks(
        current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0, contact_dilation=0
    )

    assert absorbed == 0
    assert np.array_equal(out, current)
    with pytest.raises(ValueError, match="contact_dilation"):
        absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0, contact_dilation=-1)


@pytest.mark.unit
def test_a_non_finite_median_disables_the_pass_rather_than_its_ceiling():
    """NaN is not caught by a ``<= 0`` test: every comparison against it is False.

    So a NaN median would leave the size ceiling rejecting NOTHING -- and that ceiling is the
    one guard keeping anaphase daughters out. A blank CSV cell read back through pandas is
    exactly this value, and the same bug reached the split planner that way.
    """
    previous, current = _speck()
    current[1:5, 2:8, 14:20] = 9  # daughter-sized: only the ceiling stands between it and absorption

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=float("nan"))
    assert absorbed == 0 and np.array_equal(out, current)

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=float("nan"), median_volume_um3=400.0)
    assert absorbed == 0 and np.array_equal(out, current)

    _, merged, skipped = rejoin_fragments(
        current,
        previous,
        {7},
        previous_volume_um3={7: 432.0},
        voxel_volume_um3=VOXEL,
        median_volume_um3=float("nan"),
    )
    assert (merged, skipped) == (0, 1), "the rejoin ceiling has the same hole"


@pytest.mark.unit
def test_a_speck_outside_the_previous_nucleus_is_left_alone():
    """An object entering the field is not a piece of the nucleus it happens to abut."""
    previous, current = _speck()
    previous[1:5, 2:8, 13:20] = 0  # the speck's ground is no longer part of the nucleus

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 0
    assert 9 in np.unique(out)


@pytest.mark.unit
def test_rejoiner_needs_a_previous_frame():
    previous, current = _shatter()
    rejoiner = FragmentRejoiner(
        {108: {7}}, previous_volumes={107: {7: 432.0}}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )

    out = rejoiner.apply(current, 108)
    assert np.array_equal(out, current)
    assert rejoiner.summary() == {
        "planned_timepoints": 1,
        "shards_merged": 0,
        "skipped": 1,
        "specks_absorbed": 0,
        "split_nuclei_rejoined": 0,
    }

    rejoiner = FragmentRejoiner(
        {108: {7}}, previous_volumes={107: {7: 432.0}}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )
    rejoiner.apply(previous, 107)
    out = rejoiner.apply(current, 108)
    assert rejoiner.summary()["shards_merged"] == 1
    assert int((out == 7).sum()) == 336


@pytest.mark.unit
def test_a_shard_is_merged_into_the_object_it_touches_most():
    """A shard where several nuclei meet belongs to the one it is attached to.

    Measured on the lattice series: a genuine shard touched its survivor over 5631
    voxels against 1499 for the next object. Here the shard is attached to a second
    nucleus that is itself a piece of the same anchor, so the survivor has no claim.
    """
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:8] = 7  # survivor, far from the shard
    current[1:5, 2:8, 8:15] = 8  # a second NUCLEUS (168 voxels, above the piece ceiling)
    current[1:5, 2:8, 16:18] = 9  # the shard, touching 8, not 7

    _, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 432.0}, voxel_volume_um3=VOXEL, median_volume_um3=320.0
    )

    assert (merged, skipped) == (0, 1), "the shard is attached to 8, so 7 must not claim it"


@pytest.mark.unit
def test_contact_guard_still_allows_a_plain_shatter():
    previous, current = _shatter()

    _, merged, _ = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 432.0}, voxel_volume_um3=VOXEL, median_volume_um3=400.0
    )

    assert merged == 1


@pytest.mark.unit
def test_a_shard_touching_two_nuclei_almost_equally_is_refused():
    """A near-tie between two pieces of the same nucleus is a coin flip, so refuse.

    Measured on the lattice series: genuine shards led their runner-up by 2.01x
    (617/307) and 3.76x (5631/1499), or touched nothing else at all. Picking the
    front-runner in a tie corrupts a real nucleus whenever it loses, so the margin
    must refuse it. Only rivals that belong to the same anchor can create such a tie
    -- see ``test_a_neighbour_outside_the_anchor_does_not_veto_a_merge``.
    """
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:20] = 7
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:10] = 7  # survivor, 192 voxels
    current[1:5, 2:8, 12:20] = 8  # a second NUCLEUS, 192 voxels, above the piece ceiling
    current[1:5, 2:8, 10:12] = 9  # the shard, sandwiched -- touches 7 and 8 equally

    kwargs = {"previous_volume_um3": {7: 432.0}, "voxel_volume_um3": VOXEL, "median_volume_um3": 200.0}
    _, merged, skipped = rejoin_fragments(current, previous, {7}, **kwargs)
    assert (merged, skipped) == (0, 1), "a 1.0x contact ratio must not count as attached"

    # Without the margin the shard WOULD be absorbed: the tie-break makes the survivor
    # the front-runner. This is what the constant is protecting against.
    _, merged_no_margin, _ = rejoin_fragments(current, previous, {7}, contact_margin=1.0, **kwargs)
    assert merged_no_margin == 1


@pytest.mark.unit
def test_a_neighbour_outside_the_anchor_does_not_veto_a_merge():
    """Only the shattered nucleus's OWN pieces compete for its shards.

    T286 on the lattice series: a prometaphase nucleus tracked as one object (T285
    label 83) is segmented at the next frame as three lobes, and the shard touched
    three objects almost equally -- 2948 / 2805 / 2189, an apparent three-way tie.
    But two of those are not lobes of it at all: one is an unrelated neighbour (0% of
    it inside the anchor) and the other is a neighbouring interphase nucleus that
    segmentation merged into its own label (7% inside). Letting them vote blocked a
    merge they had no stake in and left the nucleus split across two tracks.
    """
    previous = np.zeros((6, 10, 24), dtype=np.uint16)
    previous[1:5, 2:8, 2:14] = 7  # the anchor: one nucleus, 288 voxels
    current = np.zeros((6, 10, 24), dtype=np.uint16)
    current[1:5, 2:8, 2:9] = 7  # survivor, 168 voxels, wholly inside the anchor
    current[1:5, 2:8, 10:12] = 9  # the shard, 48 voxels, wholly inside the anchor
    current[1:5, 2:8, 12:22] = 8  # a NEIGHBOUR: 240 voxels, only 20% inside the anchor

    # The neighbour is in fact the shard's largest contact (48 voxels against the
    # survivor's 24), so before this rule the survivor lost the contact test outright.
    _, merged, skipped = rejoin_fragments(
        current, previous, {7}, previous_volume_um3={7: 288.0}, voxel_volume_um3=VOXEL, median_volume_um3=200.0
    )

    assert (merged, skipped) == (1, 0), "a nucleus that merely abuts the shard must not veto the merge"


@pytest.mark.unit
def test_a_second_speck_sees_the_material_the_first_one_returned():
    """The host-shrink guard must measure the winner at its CURRENT extent.

    Speck 3 lies outside nucleus 7's bounding box and is absorbed first. Measured against the
    stale box, 7 still looks 48 voxels short when speck 9 is tested -- speck 3's volume counted
    as lost a second time -- and the bead passes. Put everything back and the nucleus is
    exactly its previous size (240 + 48 + 48 = 336), so speck 9 was never part of it.
    """
    previous = np.zeros((6, 10, 30), dtype=np.uint16)
    previous[1:5, 2:8, 6:20] = 7  # 336 voxels
    current = np.zeros((6, 10, 30), dtype=np.uint16)
    current[1:5, 2:8, 6:8] = 3  # a genuine shard, 48 voxels, outside 7's current box
    current[1:5, 2:8, 8:18] = 7  # 240 voxels
    current[1:5, 2:8, 18:20] = 9  # a bead, 48 voxels

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 1
    assert 3 not in np.unique(out)
    assert 9 in np.unique(out), "the bead keeps its own label"


@pytest.mark.unit
def test_which_of_two_specks_is_absorbed_does_not_depend_on_their_labels():
    """The fixture above with the specks' labels swapped: the same speck is taken back.

    Absorbing one speck grows the host, so the second no longer finds the loss it needs.
    Visited in label order, the swap made the bead on the right the one absorbed.
    """
    previous = np.zeros((6, 10, 30), dtype=np.uint16)
    previous[1:5, 2:8, 6:20] = 7
    current = np.zeros((6, 10, 30), dtype=np.uint16)
    current[1:5, 2:8, 6:8] = 9  # the shard, now numbered after the bead
    current[1:5, 2:8, 8:18] = 7
    current[1:5, 2:8, 18:20] = 3  # the bead

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 1
    assert 9 not in np.unique(out)
    assert 3 in np.unique(out), "the bead keeps its own label"


@pytest.mark.parametrize("left, right", [(7, 8), (8, 7)])
@pytest.mark.unit
def test_a_shard_two_survivors_could_take_goes_to_the_same_one_whatever_their_labels(left, right):
    """Two planned survivors of one nucleus and a shard that touches neither: the first
    survivor visited takes it, so the visit must follow the frame, not the numbering."""
    previous = np.zeros((6, 10, 30), dtype=np.uint16)
    previous[1:5, 2:8, 2:26] = 5  # 576 voxels
    current = np.zeros((6, 10, 30), dtype=np.uint16)
    current[1:5, 2:8, 2:9] = left  # survivor, 168 voxels
    current[1:5, 2:8, 12:19] = right  # survivor, 168 voxels
    current[1:5, 2:8, 22:25] = 9  # shard, 72 voxels, clear of both

    out, merged, _ = rejoin_fragments(
        current,
        previous,
        {7, 8},
        previous_volume_um3={5: 576.0},
        voxel_volume_um3=VOXEL,
        median_volume_um3=300.0,  # piece ceiling 150: the survivors are nuclei, the shard is not
    )

    assert merged == 1
    assert (out[1:5, 2:8, 22:25] == left).all(), "the shard joins the survivor that comes first in the frame"


def _straddling():
    """Two nuclei side by side, and in the next frame an object lying half over each."""
    previous = np.zeros((6, 10, 30), dtype=np.uint16)
    previous[1:5, 2:8, 2:12] = 4
    previous[1:5, 2:8, 12:22] = 6
    current = np.zeros((6, 10, 30), dtype=np.uint16)
    current[1:5, 2:8, 7:17] = 7  # 240 voxels, 120 over each nucleus
    return previous, current


@pytest.mark.unit
def test_a_survivor_lying_equally_over_two_nuclei_is_not_rejoined(caplog):
    """Which nucleus it came from would be decided by which one has the smaller label."""
    previous, current = _straddling()
    current[1:5, 2:8, 18:20] = 9  # a shard inside nucleus 6

    with caplog.at_level("INFO", logger="bfs2.tracking.fragment_rejoin"):
        out, merged, skipped = rejoin_fragments(
            current,
            previous,
            {7},
            previous_volume_um3={4: 240.0, 6: 240.0},
            voxel_volume_um3=VOXEL,
            median_volume_um3=400.0,
        )

    assert (merged, skipped) == (0, 1)
    assert "equally over two nuclei" in caplog.text


@pytest.mark.unit
def test_a_speck_whose_host_lies_equally_over_two_nuclei_is_not_absorbed():
    previous, current = _straddling()
    current[1:5, 2:8, 4:6] = 9  # a speck wholly inside nucleus 4, touching the straddler

    out, absorbed = absorb_specks(current, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)

    assert absorbed == 0
    assert 9 in np.unique(out)


def _old_apply(state: dict, mask: np.ndarray, timepoint: int, plan, volumes) -> np.ndarray:
    """FragmentRejoiner.apply before it shared its find_objects index (no unions)."""
    previous = state.get("previous")
    wanted = plan.get(timepoint)
    if wanted and previous is not None:
        mask, _merged, _skipped = rejoin_fragments(
            mask,
            previous,
            wanted,
            previous_volume_um3=volumes.get(timepoint - 1, {}),
            voxel_volume_um3=VOXEL,
            median_volume_um3=400.0,
            timepoint=timepoint,
        )
    if previous is not None:
        mask, _absorbed = absorb_specks(mask, previous, voxel_volume_um3=VOXEL, median_volume_um3=400.0)
    state["previous"] = mask
    return mask


@pytest.mark.unit
def test_rejoiner_sharing_its_index_across_steps_and_frames_gives_the_same_masks(monkeypatch):
    """Planned and unplanned frames, a rejoin that changes the mask and specks that are absorbed."""
    from scipy import ndimage as ndi

    previous, current = _shatter()
    _, speck = _speck()
    frames = [previous, current, previous.copy(), speck, previous.copy(), current.copy()]
    plan = {101: {7}, 102: {7}, 105: {7}}
    volumes = {t: {7: 432.0} for t in range(99, 106)}
    rejoiner = FragmentRejoiner(plan, previous_volumes=volumes, voxel_volume_um3=VOXEL, median_volume_um3=400.0)
    state: dict = {}
    calls = []
    real = ndi.find_objects
    monkeypatch.setattr(ndi, "find_objects", lambda *a, **k: calls.append(1) or real(*a, **k))
    new = [rejoiner.apply(f.copy(), 100 + t) for t, f in enumerate(frames)]
    n_new, calls[:] = len(calls), []
    old = [_old_apply(state, f.copy(), 100 + t, plan, volumes) for t, f in enumerate(frames)]
    for a, b in zip(new, old, strict=True):
        np.testing.assert_array_equal(a, b)
    assert rejoiner.summary()["shards_merged"] >= 1 and rejoiner.summary()["specks_absorbed"] >= 1
    assert n_new < len(calls), f"{n_new} find_objects calls against {len(calls)}"
