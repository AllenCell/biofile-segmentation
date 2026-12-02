"""Splitting a merged nucleus back into the nuclei the tracker saw the frame before.

Confirmed in napari on the AICS61 lattice series: two nuclei tracked separately for
58-115 frames fuse for 1-2 frames, and the tracker then records a division of the
merged object, losing one nucleus's identity. A mitotic nucleus flickering between
whole and pieces looks the same from volume alone and must NOT be split.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.merge_split import MergeSplitter, plan_merge_splits, split_label_by_seeds


def _track(tid, start, volumes, label_ids=None, centroid=(10.0, 10.0, 10.0)):
    return [
        {
            "timepoint": start + i,
            "label_id": (label_ids[i] if label_ids else tid),
            "volume_um3": v,
            "centroid": list(centroid),
        }
        for i, v in enumerate(volumes)
    ]


def _two_nuclei_then_merge():
    """Tracks 1 and 2 run separately for 8 frames, then fuse into one object at T108."""
    a = _track(1, 100, [800] * 8, centroid=(10.0, 10.0, 8.0))
    b = _track(2, 100, [800] * 8, centroid=(10.0, 10.0, 14.0))
    merged = [{"timepoint": 108, "label_id": 1, "volume_um3": 1600, "centroid": [10.0, 10.0, 11.0]}]
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 9, centroid=(40.0, 40.0, 40.0)) for i in range(4)}
    return {"1": a + merged, "2": b, **bystanders}


@pytest.mark.unit
def test_plan_flags_a_merge_between_two_established_nuclei():
    plan = plan_merge_splits(_two_nuclei_then_merge(), voxel_um=1.0)

    assert set(plan) == {108}
    assert plan[108] == {1: [1, 2]} or plan[108] == {1: [2, 1]}


@pytest.mark.unit
def test_a_track_that_merges_twice_gets_two_events():
    """plan_merge_splits used to `break` after a track's first event -- "one merge event per
    track is enough". A nucleus can merge more than once: on the AICS61 series T174 and T271
    were confirmed two-nucleus merges on tracks whose FIRST event had already been planned,
    and neither was ever split. Verified failing on the pre-fix tree.
    """
    volumes = [800] * 8 + [1600] + [800] * 11 + [1600] + [800] * 3  # merged at T108 and T120
    a = _track(1, 100, volumes, centroid=(10.0, 10.0, 8.0))
    for d in a:
        if d["volume_um3"] == 1600:
            d["centroid"] = [10.0, 10.0, 11.0]
    b = _track(2, 100, [800] * 8, centroid=(10.0, 10.0, 14.0))  # partner of the first merge
    c = _track(3, 110, [800] * 10, centroid=(10.0, 10.0, 14.0))  # partner of the second
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 24, centroid=(40.0, 40.0, 40.0)) for i in range(4)}

    plan = plan_merge_splits({"1": a, "2": b, "3": c, **bystanders}, voxel_um=1.0)

    assert 108 in plan and 120 in plan, "both merges on the same track must be planned"
    assert sorted(plan[108][1]) == [1, 2]
    assert sorted(plan[120][1]) == [1, 3]


@pytest.mark.unit
def test_sustained_merge_frames_do_not_retrigger_as_fresh_events():
    """A merge that lasts several frames is ONE event plus carry-forward frames, never a new
    event per frame: the 1.6x-own-baseline test passes again at t+1 while the pre-merge
    volumes are still inside the 3-frame baseline window, so the loop must resume after the
    carry-forward window rather than at t+1.
    """
    a = _track(1, 100, [800] * 8 + [1600] * 4 + [800] * 12, centroid=(10.0, 10.0, 8.0))
    for d in a:
        if d["volume_um3"] == 1600:
            d["centroid"] = [10.0, 10.0, 11.0]
    b = _track(2, 100, [800] * 8, centroid=(10.0, 10.0, 14.0))
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 24, centroid=(40.0, 40.0, 40.0)) for i in range(4)}
    tracks = {"1": a, "2": b, **bystanders}

    plan = plan_merge_splits(tracks, voxel_um=1.0)

    assert sorted(plan) == [108, 109, 110, 111], "the event plus three carry-forward frames"
    assert plan[108][1], "T108 is the event, with its predecessors named"
    for tp in (109, 110, 111):
        assert plan[tp] == {1: []}, f"T{tp} must carry forward, not re-trigger as a fresh event"


@pytest.mark.unit
def test_the_cut_follows_the_pieces_own_shape_not_the_previous_frames_seeds():
    """The boundary complaint, and the fix.

    The first flood is seeded by the PREVIOUS frame's nuclei; where those sit off-centre the
    ridge runs flat through both lobes and shaves a sliver off one. Twelve of sixteen approved
    splits in a 200-frame lattice review carried exactly that caveat -- "correct decision, but
    the boundary takes a sliver of the neighbour", "straight line cut ... nuclei are convex
    smooth ellipsoids". Re-fitting each ellipsoid to the piece just made and flooding again
    moves the ridge onto the shape the two nuclei actually have.
    """
    import numpy as np
    from scipy import ndimage as ndi

    from bfs2.tracking.merge_split import split_label_by_seeds

    shape = (32, 40, 44)
    zz, yy, xx = np.indices(shape)
    left = (zz - 16) ** 2 + (yy - 20) ** 2 + (xx - 15) ** 2 <= 9**2
    right = (zz - 16) ** 2 + (yy - 20) ** 2 + (xx - 29) ** 2 <= 9**2
    mask = np.where(left | right, 7, 0).astype(np.int32)
    # Equal spheres, so the true boundary is the plane midway between their centres.
    truth = np.where(left | right, np.where(xx <= 22, 1, 2), 0)

    # The previous frame's nuclei, both displaced along x: the seeded cut inherits the bias.
    previous = np.where(
        (zz - 16) ** 2 + (yy - 20) ** 2 + (xx - 19) ** 2 <= 8**2,
        1,
        np.where((zz - 16) ** 2 + (yy - 20) ** 2 + (xx - 32) ** 2 <= 8**2, 2, 0),
    ).astype(np.int32)

    def agreement(out, ids):
        got = np.zeros(shape, np.int32)
        got[out == ids[0]] = 1
        got[out == ids[1]] = 2
        inside = truth > 0
        return float((got[inside] == truth[inside]).mean())

    seeded, seeded_ids = split_label_by_seeds(mask.copy(), 7, previous, [1, 2], next_id=100, refit_iterations=0)
    refit, refit_ids = split_label_by_seeds(mask.copy(), 7, previous, [1, 2], next_id=100)

    assert len(seeded_ids) == 2 and len(refit_ids) == 2, "the fixture must produce two pieces both ways"
    assert agreement(refit, refit_ids) > agreement(seeded, seeded_ids), (
        f"the refit must move the cut toward the nuclei's own shape: "
        f"{agreement(seeded, seeded_ids):.3f} seeded vs {agreement(refit, refit_ids):.3f} refit"
    )
    for piece_id in refit_ids:
        assert ndi.label(refit == piece_id)[1] == 1, (
            "a refit piece must stay ONE connected component -- a plain Mahalanobis argmin "
            "scores the same solidity but broke a reviewed piece into seven fragments"
        )


@pytest.mark.unit
def test_a_dip_and_rebound_is_not_planned_as_a_merge():
    """A chronically large nucleus that dips for two frames clears BOTH trigger ratios the
    moment it returns to its usual size -- the 3-frame baseline measured the dip. On the
    AICS61 series every reviewer-confirmed false split had exactly this shape (0.87, 1.01
    and 1.24x its own lifetime median, against 1.57-2.68x for every confirmed split), and
    12 of 13 bad frames in a 200-frame run came from three of them. Judging the frame
    against the track's OWN median is what tells the two apart.
    """
    big = _track(1, 100, [1600] * 6 + [700, 700] + [1600] * 16, centroid=(10.0, 10.0, 8.0))
    for d in big:
        if d["volume_um3"] == 1600:
            d["centroid"] = [10.0, 10.0, 11.0]
    partner = _track(2, 100, [800] * 8, centroid=(10.0, 10.0, 14.0))
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 24, centroid=(40.0, 40.0, 40.0)) for i in range(4)}
    tracks = {"1": big, "2": partner, **bystanders}

    # Without the guard the fixture triggers, so the assertion below cannot pass by accident.
    assert 108 in plan_merge_splits(tracks, voxel_um=1.0, own_median_ratio=0.0)

    assert plan_merge_splits(tracks, voxel_um=1.0) == {}, "a return to the nucleus's usual size is not a fusion"


@pytest.mark.unit
def test_a_fusing_nucleus_seeds_on_its_typical_size_not_its_last_frame():
    """A nucleus loses mask to the merge as it fuses, so the frame before the merge is
    exactly where it looks smallest -- and that was the frame the debris floor judged it on.
    On the AICS61 series T277's partner, a 42-frame track with a 762 um3 median, was down to
    317 um3 (0.35x the frame median) at t-1 and was thrown out as debris, although it covers
    76% of itself inside the merged object; the merge went unsplit and the track fragmented.
    """
    a = _track(1, 100, [800] * 8 + [1600] + [800] * 8, centroid=(10.0, 10.0, 8.0))
    a[8]["centroid"] = [10.0, 10.0, 11.0]
    # the partner shrinks to a third of a nucleus in the frame it fuses
    shrinking = _track(2, 100, [800] * 7 + [300], centroid=(10.0, 10.0, 14.0))
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 24, centroid=(40.0, 40.0, 40.0)) for i in range(4)}

    plan = plan_merge_splits({"1": a, "2": shrinking, **bystanders}, voxel_um=1.0)

    assert 108 in plan, "the merge must still be planned"
    assert 2 in plan[108][1], "the shrinking partner is a nucleus by its history, not debris by one frame"


@pytest.mark.unit
def test_plan_ignores_pieces_without_their_own_history():
    """A mitotic nucleus flickering into pieces: the pieces are 2 frames old."""
    tracks = _two_nuclei_then_merge()
    tracks["2"] = _track(2, 106, [800, 800])  # only 2 frames before the merge
    tracks["1"] = _track(1, 106, [800, 800]) + [
        {"timepoint": 108, "label_id": 1, "volume_um3": 1600, "centroid": [10.0, 10.0, 11.0]}
    ]

    assert plan_merge_splits(tracks, voxel_um=1.0) == {}


@pytest.mark.unit
def test_a_newly_appeared_but_long_lived_nucleus_can_still_seed_a_split():
    """``min_history`` means the track LIVES that long, not that it has already run that long.

    A nucleus entering the field and merging on its second frame has one frame of history
    and a hundred frames of life. Judging it on the former threw away real merges: measured
    over a 200-frame lattice run, five of sixteen planned merges lost their true partner
    this way -- one of them a 60-frame track covering 96% of the merged object.

    The guard above still holds, because a one- or two-frame over-segmentation blip has a
    short track however it is counted. That test and this one are the two halves of the
    rule, and only the pair of them pins it.
    """
    tracks = _two_nuclei_then_merge()
    # Appears one frame before the merge, then lives another 90 frames: history 1, life 91.
    tracks["2"] = _track(2, 107, [800] * 91, centroid=(10.0, 10.0, 14.0))

    plan = plan_merge_splits(tracks, voxel_um=1.0)

    assert 108 in plan, "a long-lived nucleus must seed a split even on its second frame"
    assert sorted(plan[108][1]) == [1, 2]


@pytest.mark.unit
def test_plan_ignores_a_nucleus_that_merely_grows():
    tracks = _two_nuclei_then_merge()
    tracks["1"][-1]["volume_um3"] = 1000  # 1.25x its own history: growth, not a merge

    assert plan_merge_splits(tracks, voxel_um=1.0) == {}


@pytest.mark.unit
def test_plan_carries_a_lasting_merge_forward_with_no_predecessors():
    tracks = _two_nuclei_then_merge()
    tracks["1"] += [{"timepoint": 109, "label_id": 1, "volume_um3": 1560, "centroid": [10.0, 10.0, 11.0]}]

    plan = plan_merge_splits(tracks, voxel_um=1.0)

    assert plan[109] == {1: []}, "an empty list means: seed from the pieces made last frame"


def _frames():
    """Previous frame: two touching cuboids. Current frame: one object over both."""
    previous = np.zeros((8, 8, 20), dtype=np.uint16)
    previous[2:6, 2:6, 3:9] = 1
    previous[2:6, 2:6, 11:17] = 2
    current = np.zeros((8, 8, 20), dtype=np.uint16)
    current[2:6, 2:6, 3:17] = 7
    return previous, current


@pytest.mark.unit
def test_split_divides_the_merged_object_between_its_two_seeds():
    previous, current = _frames()

    out, new_ids = split_label_by_seeds(current, 7, previous, [1, 2], next_id=50)

    assert new_ids == [50, 51]
    assert 7 not in np.unique(out), "the merged label is replaced by its pieces"
    assert int((out == 50).sum()) == pytest.approx(int((out == 51).sum()), rel=0.25)
    # each piece must hold the seed it came from
    assert int(((out == 50) & (previous == 1)).sum()) > int(((out == 50) & (previous == 2)).sum())
    assert int(((out == 51) & (previous == 2)).sum()) > int(((out == 51) & (previous == 1)).sum())


@pytest.mark.unit
def test_split_refuses_when_only_one_seed_covers_the_object():
    previous, current = _frames()
    previous[previous == 2] = 0  # nucleus 2 was never there

    out, new_ids = split_label_by_seeds(current, 7, previous, [1, 2], next_id=50)

    assert new_ids == []
    assert np.array_equal(out, current)


@pytest.mark.unit
def test_split_refuses_a_seed_that_barely_overlaps():
    previous, current = _frames()
    previous[2:6, 2:6, 11:17] = 0
    previous[2:6, 2:6, 17:20] = 2  # 2 sits almost entirely outside the merged object

    _, new_ids = split_label_by_seeds(current, 7, previous, [1, 2], next_id=50)

    assert new_ids == []


@pytest.mark.unit
def test_splitter_carries_pieces_forward_to_the_next_frame():
    previous, current = _frames()
    splitter = MergeSplitter({108: {7: [1, 2]}, 109: {7: []}})

    splitter.apply(previous, 107)
    first = splitter.apply(current.copy(), 108)
    second = splitter.apply(current.copy(), 109)

    assert len([x for x in np.unique(first) if x]) == 2, "frame 108 split into two pieces"
    assert len([x for x in np.unique(second) if x]) == 2, "frame 109 split again, seeded by those pieces"
    assert 7 not in np.unique(second), "the merged label is gone in both frames"
    assert splitter.summary()["labels_split"] == 2


@pytest.mark.unit
def test_splitter_skips_when_it_has_no_previous_frame():
    _, current = _frames()
    splitter = MergeSplitter({108: {7: [1, 2]}})

    out = splitter.apply(current, 108)

    assert np.array_equal(out, current)
    assert splitter.summary() == {
        "planned_timepoints": 1,
        "labels_split": 0,
        "split_from_next_frame": 0,
        "split_backward": 0,
        "skipped": 1,
    }


@pytest.mark.unit
def test_carry_forward_is_capped():
    """A nucleus that is simply large never drops back under its pre-merge baseline.

    Without a cap the carry-forward flagged 149 of 200 timepoints on the lattice
    series, one track running from T137 to past T160.
    """
    tracks = _two_nuclei_then_merge()
    tracks["1"] += [
        {"timepoint": 109 + k, "label_id": 1, "volume_um3": 1600, "centroid": [10.0, 10.0, 11.0]} for k in range(10)
    ]
    # ...and then the nucleus goes on living at its own size. Without these frames the merge
    # IS the track's median volume, and SPLIT_MIN_OWN_MEDIAN_RATIO refuses the event outright
    # -- the documented limit of that guard, not what this test is about.
    tracks["1"] += [
        {"timepoint": 119 + k, "label_id": 1, "volume_um3": 800, "centroid": [10.0, 10.0, 8.0]} for k in range(14)
    ]

    plan = plan_merge_splits(tracks, voxel_um=1.0, max_sustain_frames=3)

    assert sorted(plan) == [108, 109, 110, 111], "the first merged frame plus 3 carried forward"
    assert plan[108] and all(not preds for tp in (109, 110, 111) for preds in plan[tp].values())


@pytest.mark.unit
def test_split_refuses_to_shave_a_sliver_off_the_object():
    """Every piece must reach the floor, or the object stays merged.

    Over 13 splits on the lattice series the smallest piece of a real split was
    0.78-1.60x the frame median, while one bad split took a 211 um3 sliver (0.21x)
    off a 1514 um3 object.
    """
    previous = np.zeros((8, 8, 20), dtype=np.uint16)
    previous[2:6, 2:6, 3:17] = 1  # the nucleus
    previous[2:6, 2:3, 17:19] = 2  # a sliver beside it
    current = np.zeros((8, 8, 20), dtype=np.uint16)
    current[2:6, 2:6, 3:19] = 7

    _, unguarded = split_label_by_seeds(current, 7, previous, [1, 2], next_id=50)
    _, guarded = split_label_by_seeds(current, 7, previous, [1, 2], next_id=50, min_piece_voxels=64)

    assert len(unguarded) == 2, "without the floor the sliver becomes its own object"
    assert guarded == []


@pytest.mark.unit
def test_a_piece_is_judged_against_its_own_seed_when_that_seed_is_credible():
    """A nucleus fusing into its neighbour is smallest in the very frame that seeds the split.

    T277's partner -- a 42-frame track whose own median is 762 um3 -- was down to 317 um3 and
    produced a 254 um3 piece, refused by a 359 um3 population floor although that piece is 80%
    of the seed it came from. The relaxation is earned by the SEED, never by the piece: piece
    size cannot separate the two cases (the sliver above is 0.20x the frame median and this one
    0.29x) while the seeds differ sevenfold, 0.05x against 0.35x.
    """

    def split(seed_start):
        previous = np.zeros((8, 8, 20), dtype=np.uint16)
        previous[2:6, 2:6, 3:17] = 1
        previous[2:6, 2:6, seed_start:19] = 2
        current = np.zeros((8, 8, 20), dtype=np.uint16)
        current[2:6, 2:6, 3:19] = 7
        # min_piece_voxels=64 encodes a 160-voxel median at SPLIT_MIN_PIECE_FRACTION 0.4,
        # so the relaxation needs a seed of at least 0.25 x 160 = 40 voxels.
        return split_label_by_seeds(current, 7, previous, [1, 2], next_id=50, min_piece_voxels=64)[1]

    assert split(16) == [50, 51], "a 48-voxel seed (0.30x median) earns a floor of its own, 19"
    assert split(17) == [], "a 32-voxel seed (0.20x median) does not, so the 64-voxel floor holds"


@pytest.mark.unit
def test_the_seeded_cut_is_kept_when_the_refit_would_breach_a_floor(monkeypatch, caplog):
    """The floor runs BEFORE the refit, so the refit must not quietly undo it.

    That ordering is deliberate -- run the other way round, the refit rebalanced an 8-voxel
    sliver seed into two pieces that both cleared the floor, which is the false split the
    floor exists to refuse. But the refit moves 2-5% of an object's voxels, so a piece
    sitting just above its floor can dip under it and ship anyway. The split still stands;
    only the cosmetic improvement is declined.

    The condition is injected rather than built from geometry: the refit BALANCES pieces, so
    it shrinks the larger one (measured 3524 -> 3158) while the smaller grows (2401 -> 2767),
    and the minimum piece size therefore RISES. Any floor low enough for the seeded cut to
    pass is comfortably cleared by the refit, so a geometric fixture would exercise the
    watershed rather than this guard.
    """
    import logging

    from bfs2.tracking import merge_split as ms

    previous = np.zeros((8, 8, 20), dtype=np.uint16)
    previous[2:6, 2:6, 3:17] = 1
    previous[2:6, 2:6, 16:19] = 2  # 48 voxels: earns a floor of its own, 19
    current = np.zeros((8, 8, 20), dtype=np.uint16)
    current[2:6, 2:6, 3:19] = 7

    seeded, seeded_ids = ms.split_label_by_seeds(
        current.copy(), 7, previous, [1, 2], next_id=50, min_piece_voxels=64, refit_iterations=0
    )
    assert len(seeded_ids) == 2, "the fixture must pass the floor on its seeded geometry"

    def starve_the_second_piece(object_box, pieces, count, *, iterations):
        out = pieces.copy()
        second = np.argwhere(out == 2)
        out[tuple(second[1:].T)] = 1  # leave piece 2 a single voxel, far below its floor
        return out

    monkeypatch.setattr(ms, "_refit_pieces", starve_the_second_piece)
    with caplog.at_level(logging.INFO, logger="bfs2.tracking.merge_split"):
        kept, kept_ids = ms.split_label_by_seeds(
            current.copy(), 7, previous, [1, 2], next_id=50, min_piece_voxels=64, timepoint=108
        )

    assert kept_ids == seeded_ids, "the split still stands"
    for piece in seeded_ids:
        assert int((kept == piece).sum()) == int((seeded == piece).sum()), "the seeded geometry is kept"
    assert any("keeping the seeded cut" in r.getMessage() for r in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


@pytest.mark.unit
def test_splitter_passes_the_piece_floor_through():
    previous, current = _frames()
    splitter = MergeSplitter({108: {7: [1, 2]}}, min_piece_voxels=10**6)

    splitter.apply(previous, 107)
    out = splitter.apply(current.copy(), 108)

    assert np.array_equal(out, current)
    assert splitter.summary()["labels_split"] == 0


@pytest.mark.unit
def test_a_split_that_would_leave_part_of_the_object_behind_is_refused():
    """Watershed labels nothing in a component that holds no marker.

    Those voxels keep the ORIGINAL label, so without the coverage guard the "split"
    emits two new ids PLUS a leftover still carrying the old one -- a third object, and
    a spurious short track downstream. Refuse the split instead.
    """
    previous = np.zeros((6, 12, 24), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1
    previous[1:5, 6:10, 2:10] = 2

    mask = np.zeros((6, 12, 24), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7  # the merged block, holding both seeds
    mask[1:5, 2:10, 16:20] = 7  # a DISCONNECTED island of the same label, no seed in it

    out, new_ids = split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100, min_piece_voxels=0)

    assert new_ids == [], "the island has no marker, so the object must be left merged"
    assert np.array_equal(out, mask), "a refused split must not modify the mask at all"


@pytest.mark.unit
def test_a_negligible_unassigned_speck_is_absorbed_instead_of_losing_the_split():
    """Refusing on ANY leftover threw away correct splits over dust.

    Measured on a 200-frame lattice run: a 1,172,008-voxel object left 48 voxels unassigned
    -- 0.004%, two detached flecks of 40 and 8 voxels -- and the entire 3-way split was
    refused for it. The island in the test above is 33% of its object, four orders of
    magnitude larger, and must still refuse; these two tests pin the threshold from both
    sides. The speck is absorbed into the nearest piece rather than left alone, because
    leaving it would keep the ORIGINAL label on those voxels -- the third object the guard
    exists to prevent in the first place.
    """
    previous = np.zeros((6, 12, 40), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1
    previous[1:5, 6:10, 2:10] = 2

    mask = np.zeros((6, 12, 40), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7  # the merged block: 256 voxels, holding both seeds
    mask[2, 6, 30] = 7  # one detached voxel, 0.4% of the object

    out, new_ids = split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100, min_piece_voxels=0)

    assert len(new_ids) == 2, "a single stray voxel must not cost the whole split"
    assert 7 not in set(np.unique(out)), "no voxel may keep the original label -- that is the third object"


@pytest.mark.unit
def test_a_seed_the_plan_could_not_name_is_recovered_from_the_mask():
    """The plan reads TRACKS; the applier reads MASKS.

    A nucleus that appears at t-1 and merges at t lives one or two frames, so
    ``min_track_length`` drops it from tracking_data.json and the planner can never name
    it: the merge hides its own evidence. Four planned merges on a 200-frame lattice run
    lost their partner exactly this way, each a nucleus-sized object covering 62-87% of
    the merged mask.

    Size is the only thing vouching for a recovered seed, since it has no track -- so a
    fragment must not be able to cut a real nucleus.
    """
    previous = np.zeros((6, 12, 24), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1  # named by the plan
    previous[1:5, 6:10, 2:10] = 2  # a real nucleus the plan cannot name: 128 voxels
    previous[1:5, 2:4, 8:10] = 3  # a fragment inside the object: 16 voxels, must be ignored

    mask = np.zeros((6, 12, 24), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7

    without = split_label_by_seeds(mask, 7, previous, [1], next_id=100)[1]
    recovered = split_label_by_seeds(mask, 7, previous, [1], next_id=100, min_seed_voxels=64)[1]

    assert without == [], "one named seed cannot divide an object in two"
    assert len(recovered) == 2, "the unnamed nucleus must be recovered, and the 16-voxel fragment ignored"


@pytest.mark.unit
def test_the_cut_surface_planarity_is_reported():
    """The interface is made by the algorithm, so unlike a nucleus boundary it carries no
    biology: a mitotic nucleus is legitimately rough, but the surface BETWEEN two pieces
    should be smooth where two ellipsoids meet.

    Diagnostic only. On a real run the sites a reviewer marked "maybe ok" had FLATTER
    interfaces than the ones they approved, so this must never become a refusal criterion.
    """
    from bfs2.tracking.merge_split import _interface_roughness

    flat_a = np.zeros((12, 24, 24), dtype=bool)
    flat_b = np.zeros((12, 24, 24), dtype=bool)
    flat_a[2:10, 4:20, 4:12] = True
    flat_b[2:10, 4:20, 12:20] = True

    jagged_a = np.zeros((12, 24, 24), dtype=bool)
    jagged_b = np.zeros((12, 24, 24), dtype=bool)
    for row in range(4, 20):
        edge = 12 + (3 if row % 2 else -3)
        jagged_a[2:10, row, 4:edge] = True
        jagged_b[2:10, row, edge:20] = True

    flat = _interface_roughness(flat_a, flat_b)
    jagged = _interface_roughness(jagged_a, jagged_b)

    assert flat == pytest.approx(0.0, abs=1e-6), "a planar cut deviates from its own plane by nothing"
    assert jagged > 1.0, "a zig-zag interface must score far above a planar one"
    assert _interface_roughness(flat_a, np.zeros_like(flat_b)) is None, (
        "objects that share no face must return None rather than crash the run"
    )


@pytest.mark.unit
def test_a_split_whose_seeds_are_gone_reports_which_seed_and_why(caplog):
    """Ten planned splits vanished over a 200-frame run leaving no log line at all.

    The plan is keyed on PASS-1 label ids, but by the time it is applied the bead filter,
    the rejoiner and earlier splits have all rewritten this frame's labels -- so a planned
    seed can simply not exist any more. Reporting a bare "skipped" would not help: "absent
    from the previous mask" and "below the coverage floor" have different causes and
    different fixes, so the per-seed evidence IS the diagnosis.
    """
    import logging

    current = np.zeros((6, 20, 20), dtype=np.int32)
    current[1:5, 4:16, 4:16] = 7
    previous = np.zeros((6, 20, 20), dtype=np.int32)
    previous[1:5, 4:16, 4:9] = 3  # seed 3 covers the object; seed 4 never existed

    with caplog.at_level(logging.INFO, logger="bfs2.tracking.merge_split"):
        out, new_ids = split_label_by_seeds(current, 7, previous, [3, 4], next_id=50, timepoint=123)

    assert new_ids == [], "one usable seed cannot divide an object in two"
    assert np.array_equal(out, current), "a refused split must leave the mask untouched"
    assert "T123" in caplog.text, "the frame must be named or the site cannot be reviewed"
    assert "only 1 of 2 planned seed(s)" in caplog.text
    assert "4: absent from the previous mask" in caplog.text


@pytest.mark.unit
def test_a_planned_label_missing_from_the_frame_says_so(caplog):
    """The other silent path: the plan names a label this frame no longer carries, because
    an earlier corrective pass removed or renumbered it. Silence there reads exactly like a
    split that was never planned, which is what kept this class invisible for so long."""
    import logging

    current = np.zeros((6, 20, 20), dtype=np.int32)
    current[1:5, 4:16, 4:16] = 7
    previous = np.zeros((6, 20, 20), dtype=np.int32)
    previous[1:5, 4:16, 4:9] = 3

    with caplog.at_level(logging.INFO, logger="bfs2.tracking.merge_split"):
        _out, new_ids = split_label_by_seeds(current, 99, previous, [3, 4], next_id=50, timepoint=124)

    assert new_ids == []
    assert "T124" in caplog.text
    assert "absent from this frame's mask" in caplog.text


@pytest.mark.unit
def test_a_refused_split_names_the_frame_it_refused(caplog):
    """A refusal nobody can navigate to cannot be reviewed.

    These lines said only ``label 7: refusing the split``. Attributing them to a frame
    then meant guessing from log position, which is unreliable: the applier runs at the
    mask-load hook, not in step with the tracking line, so the inferred timepoints came
    out wrong and a whole annotation list had to be thrown away.
    """
    previous = np.zeros((6, 12, 24), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1
    previous[1:5, 6:10, 2:10] = 2
    mask = np.zeros((6, 12, 24), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7
    mask[1:5, 2:10, 16:20] = 7  # disconnected island: forces the coverage refusal

    with caplog.at_level("INFO"):
        split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100, timepoint=213)
    assert "T213" in caplog.text, "the coverage refusal must name its frame"

    caplog.clear()
    with caplog.at_level("INFO"):
        split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100, min_piece_voxels=10**6, timepoint=254)
    assert "T254" in caplog.text, "the piece-floor refusal must name its frame"


@pytest.mark.unit
def test_the_timepoint_is_optional_so_existing_callers_still_work(caplog):
    """Keyword-only with a default: every caller that predates it keeps working."""
    previous = np.zeros((6, 12, 24), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1
    previous[1:5, 6:10, 2:10] = 2
    mask = np.zeros((6, 12, 24), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7
    mask[1:5, 2:10, 16:20] = 7

    with caplog.at_level("INFO"):
        _, new_ids = split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100)

    assert new_ids == []
    assert "T?" in caplog.text, "an unnamed frame is reported as T?, never as a wrong number"


@pytest.mark.unit
def test_a_fully_covered_object_still_splits():
    """The coverage guard must not refuse an ordinary split."""
    previous = np.zeros((6, 12, 24), dtype=np.uint16)
    previous[1:5, 2:6, 2:10] = 1
    previous[1:5, 6:10, 2:10] = 2

    mask = np.zeros((6, 12, 24), dtype=np.uint16)
    mask[1:5, 2:10, 2:10] = 7

    _, new_ids = split_label_by_seeds(mask, 7, previous, [1, 2], next_id=100, min_piece_voxels=0)

    assert len(new_ids) == 2


# --- Next-frame seeds: a merge the previous frame cannot divide, divided by the frame after it ---


def _merge_then_separate(merged_volume=1600.0, b_after=800.0):
    """Tracks 1 and 2 separate for T100-T107, fused into label 1 at T108, separate again at T109."""
    a = _track(1, 100, [800] * 8, centroid=(10.0, 10.0, 8.0))
    a.append({"timepoint": 108, "label_id": 1, "volume_um3": merged_volume, "centroid": [10.0, 10.0, 11.0]})
    a.append({"timepoint": 109, "label_id": 1, "volume_um3": 800.0, "centroid": [10.0, 10.0, 8.0]})
    a += _track(1, 110, [800] * 4, centroid=(10.0, 10.0, 8.0))
    b = _track(2, 100, [800] * 8, centroid=(10.0, 10.0, 14.0))
    b.append({"timepoint": 109, "label_id": 2, "volume_um3": b_after, "centroid": [10.0, 10.0, 14.0]})
    b += _track(2, 110, [800] * 4, centroid=(10.0, 10.0, 14.0))
    bystanders = {str(10 + i): _track(10 + i, 100, [800] * 14, centroid=(40.0, 40.0, 40.0)) for i in range(4)}
    return {"1": a, "2": b, **bystanders}


@pytest.mark.unit
def test_next_frame_seeds_are_planned_when_the_merge_conserves_their_volume():
    from bfs2.tracking.merge_split import plan_next_frame_seeds

    tracks = _merge_then_separate()
    plan = plan_merge_splits(tracks, voxel_um=1.0)
    assert 1 in plan.get(108, {})

    assert plan_next_frame_seeds(tracks, plan, voxel_um=1.0) == {108: {1: [1, 2]}}


@pytest.mark.unit
def test_next_frame_seeds_are_refused_when_the_merge_is_too_small_for_both():
    from bfs2.tracking.merge_split import plan_next_frame_seeds

    tracks = _merge_then_separate(merged_volume=1300.0)  # 0.81x of 800 + 800
    plan = plan_merge_splits(tracks, voxel_um=1.0)
    assert 1 in plan.get(108, {}), "the merge itself is still planned"

    assert plan_next_frame_seeds(tracks, plan, voxel_um=1.0) == {}


@pytest.mark.unit
def test_a_successor_still_oversized_in_the_next_frame_cannot_seed():
    from bfs2.tracking.merge_split import plan_next_frame_seeds

    tracks = _merge_then_separate(b_after=1600.0)  # 2 is itself a merge at T109
    plan = plan_merge_splits(tracks, voxel_um=1.0)

    assert plan_next_frame_seeds(tracks, plan, voxel_um=1.0) == {}


def _fused_before_separate_after():
    """The previous frame already fused (only label 1, over both nuclei); the next frame has 3 and 4 apart."""
    previous, current = _frames()
    previous[previous == 2] = 1
    following = np.zeros_like(current)
    following[2:6, 2:6, 3:9] = 3
    following[2:6, 2:6, 11:17] = 4
    return previous, current, following


@pytest.mark.unit
def test_splitter_falls_back_to_the_next_frame_when_the_previous_one_cannot_divide():
    previous, current, following = _fused_before_separate_after()
    splitter = MergeSplitter({108: {7: [1, 2]}}, next_seeds={108: {7: [3, 4]}})

    splitter.apply(previous, 107)
    out = splitter.apply(current.copy(), 108, next_frame=lambda: following)

    assert 7 not in np.unique(out) and len([x for x in np.unique(out) if x]) == 2
    piece_left = out[2, 2, 3]
    left, right = out == piece_left, (out > 0) & (out != piece_left)
    assert (left[following == 3]).all() and not (left[following == 4]).any(), "each piece holds its own seed"
    assert (right[following == 4]).all() and not (right[following == 3]).any()
    assert splitter.summary() == {
        "planned_timepoints": 1,
        "labels_split": 1,
        "split_from_next_frame": 1,
        "split_backward": 0,
        "skipped": 0,
    }


@pytest.mark.unit
def test_without_the_next_frame_the_merge_stays_and_says_so(caplog):
    previous, current, _ = _fused_before_separate_after()
    splitter = MergeSplitter({108: {7: [1, 2]}}, next_seeds={108: {7: [3, 4]}})
    splitter.apply(previous, 107)

    with caplog.at_level("INFO", logger="bfs2.tracking.merge_split"):
        out = splitter.apply(current.copy(), 108)

    assert np.array_equal(out, current)
    assert splitter.summary()["skipped"] == 1
    assert "next-frame split(s) not tried, no usable next mask" in caplog.text


@pytest.mark.unit
def test_the_next_frame_is_read_only_when_a_fallback_needs_it():
    previous, current = _frames()
    calls = []
    splitter = MergeSplitter({108: {7: [1, 2]}}, next_seeds={108: {7: [3, 4]}})
    splitter.apply(previous, 107)

    splitter.apply(current.copy(), 108, next_frame=lambda: calls.append(1))

    assert calls == [], "the previous frame divided it, so the next frame was never read"


@pytest.mark.unit
def test_clean_cut_tidies_only_the_new_pieces(monkeypatch):
    import bfs2.segmentation.plane_bleed as pb

    seen = []

    def fake(mask, use_gpu=True, only_labels=None):
        seen.append(sorted(only_labels))
        return mask, pb.PlaneBleedAudit()

    monkeypatch.setattr(pb, "fix_plane_bleed", fake)
    previous, current = _frames()
    splitter = MergeSplitter({108: {7: [1, 2]}}, clean_cut=True)
    splitter.apply(previous, 107)

    splitter.apply(current.copy(), 108)

    assert seen == [[8, 9]], "only the two pieces the split made"


@pytest.mark.unit
def test_clean_cut_stays_on_the_cpu_when_tracking_does(monkeypatch):
    import bfs2.segmentation.plane_bleed as pb

    seen = []

    def fake(mask, use_gpu=True, only_labels=None):
        seen.append(use_gpu)
        return mask, pb.PlaneBleedAudit()

    monkeypatch.setattr(pb, "fix_plane_bleed", fake)
    previous, current = _frames()
    splitter = MergeSplitter({108: {7: [1, 2]}}, clean_cut=True, use_gpu=False)
    splitter.apply(previous, 107)

    splitter.apply(current.copy(), 108)

    assert seen == [False]


@pytest.mark.unit
def test_a_disabled_own_median_guard_does_not_block_next_frame_seeds():
    """track_merge_split_min_own_median = 0 means "disabled"; here it is an upper bound, so 0 must lift it."""
    from bfs2.tracking.merge_split import plan_next_frame_seeds

    tracks = _merge_then_separate(b_after=1600.0)  # oversized at T109: refused while the guard is on
    plan = plan_merge_splits(tracks, voxel_um=1.0)

    assert plan_next_frame_seeds(tracks, plan, voxel_um=1.0, own_median_ratio=0.0) == {108: {1: [1, 2]}}
