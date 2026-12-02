"""Beads are removed by being long-lived and stationary, not by a bright+small run.

An earlier revision claimed "only duration separates them". A full-series annotation
disproved it: confirmed anaphase nuclei were bright and small for 6 consecutive frames
(tracks 288, 247), 4 (450) and 3 (291, 351), so the >=3-frame run rule deleted eight
real nuclei, six of them mitotic.

Measured over 15 confirmed beads and 8 confirmed non-beads, NOTHING separates them per
detection: brightness overlaps completely (the brightest object of all is an anaphase
nucleus), as do z position, volume stability and motion. Only the track as a whole does
-- a fiducial marker persists and does not move.

The knob tests below pass min_track_frames=1 deliberately: they exercise the run and
fraction rules, and the duration floor has its own tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.bead_filter import BeadRemover, bead_like_labels, drop_labels, plan_bead_removals


def _track(start, labels):
    return [{"timepoint": start + i, "label_id": label} for i, label in enumerate(labels)]


@pytest.mark.unit
def test_a_multi_frame_bright_small_run_is_dropped():
    tracks = {"1": _track(100, [11, 12, 13, 14])}
    bead_like = {100: {11}, 101: {12}, 102: {13}, 103: {14}}

    assert plan_bead_removals(tracks, bead_like, min_track_frames=1) == {100: {11}, 101: {12}, 102: {13}, 103: {14}}


@pytest.mark.unit
def test_a_two_frame_flash_is_left_alone():
    """An anaphase daughter is bright and small for at most 2 frames."""
    tracks = {"1": _track(100, [11, 12, 13, 14])}
    bead_like = {101: {12}, 102: {13}}

    # Only the run rule may refuse this: the duration, fraction and fiducial rules are off.
    assert plan_bead_removals(tracks, bead_like, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0) == {}
    assert plan_bead_removals(
        tracks, bead_like, min_run=2, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0
    ) == {101: {12}, 102: {13}}


@pytest.mark.unit
def test_a_run_broken_by_a_normal_frame_does_not_accumulate():
    tracks = {"1": _track(100, [11, 12, 13, 14, 15, 16])}
    bead_like = {100: {11}, 101: {12}, 103: {14}, 104: {15}}  # two runs of 2

    assert plan_bead_removals(tracks, bead_like, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0) == {}
    bead_like[102] = {13}  # the same frames as one unbroken run of 5
    assert len(plan_bead_removals(tracks, bead_like, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0)) == 5


@pytest.mark.unit
def test_a_gap_in_the_track_breaks_the_run():
    dets = _track(100, [11, 12])
    dets.append({"timepoint": 105, "label_id": 15})  # reappears after a gap
    bead_like = {100: {11}, 101: {12}, 105: {15}}

    assert (
        plan_bead_removals({"1": dets}, bead_like, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0) == {}
    )
    dets[-1] = {"timepoint": 102, "label_id": 15}  # no gap: a run of 3
    assert plan_bead_removals(
        {"1": dets}, {**bead_like, 102: {15}}, min_track_frames=1, min_track_fraction=0.0, keep_fiducials=0
    ) == {100: {11}, 101: {12}, 102: {15}}


@pytest.mark.unit
def test_an_out_of_range_label_id_is_ignored_rather_than_cast():
    """Building the membership test by casting ids to the mask dtype aborts the run.

    numpy raises OverflowError for a value the dtype cannot hold (65536 against uint16),
    so one stray id would kill the whole tracking pass. Such a label cannot be present in
    the mask anyway, so it must be filtered out, leaving the frame untouched.
    """
    mask = np.zeros((2, 6, 6), dtype=np.uint16)
    mask[0, 1:3, 1:3] = 5
    background = int((mask == 0).sum())

    out, removed = drop_labels(mask, {65536})

    assert removed == 0
    assert int((out == 0).sum()) == background, "a wrapped label id erased the background"
    assert (out == 5).any(), "a wrapped label id destroyed a real object"


@pytest.mark.unit
def test_drop_labels_skips_unrepresentable_ids_but_still_removes_the_rest():
    mask = np.zeros((2, 6, 6), dtype=np.uint16)
    mask[0, 1:3, 1:3] = 5
    mask[1, 3:5, 3:5] = 9

    out, removed = drop_labels(mask, {5, 70000})

    assert removed == 1, "only the representable label is removable"
    assert not (out == 5).any()
    assert (out == 9).any(), "an unrelated object was removed"


@pytest.mark.unit
def test_min_run_is_configurable():
    tracks = {"1": _track(100, [11, 12])}
    bead_like = {100: {11}, 101: {12}}

    assert plan_bead_removals(tracks, bead_like, min_run=2, min_track_frames=1) == {100: {11}, 101: {12}}


def _frame():
    masks = np.zeros((4, 8, 8), dtype=np.uint16)
    image = np.full((4, 8, 8), 5000, dtype=np.uint16)
    masks[1:3, 1:3, 1:3] = 1  # small
    image[1:3, 1:3, 1:3] = 54000  # and bright: a bead
    masks[1:3, 4:8, 4:8] = 2  # large
    image[1:3, 4:8, 4:8] = 54000  # and bright: a mitotic nucleus, not a bead
    masks[0:1, 0:2, 6:8] = 3  # small
    image[0:1, 0:2, 6:8] = 12000  # but dim: ordinary debris
    return masks, image


@pytest.mark.unit
def test_bead_like_needs_bright_and_small_together():
    masks, image = _frame()

    found = bead_like_labels(masks, image, voxel_volume_um3=1.0, min_intensity=48000, max_volume_um3=16)

    assert found == {1}


@pytest.mark.unit
def test_bead_like_is_disabled_at_zero_intensity():
    masks, image = _frame()

    assert bead_like_labels(masks, image, voxel_volume_um3=1.0, min_intensity=0) == set()


@pytest.mark.unit
def test_drop_labels_only_touches_the_named_objects():
    masks, _ = _frame()

    out, removed = drop_labels(masks, {1, 99})

    assert removed == 1, "a label that is not in this frame is not counted"
    assert set(np.unique(out)) == {0, 2, 3}


@pytest.mark.unit
def test_remover_reports_what_it_removed():
    masks, _ = _frame()
    remover = BeadRemover({107: {1}})

    unchanged = remover.apply(masks, 106)
    changed = remover.apply(masks, 107)

    assert np.array_equal(unchanged, masks)
    assert 1 not in np.unique(changed)
    assert remover.summary() == {"planned_timepoints": 1, "detections_removed": 1}


@pytest.mark.unit
def test_a_nucleus_with_a_bead_inside_it_is_not_deleted():
    """A long nucleus track that looks bead-like for a few frames must survive.

    On the lattice series the run rule alone would have dropped 31 detections from an
    813 um3 track and 14 from an 848 um3 one. Removing those detections removes a real
    nucleus for those frames, which is worse than leaving a bead in.
    """
    tracks = {"1": _track(100, list(range(11, 31)))}  # 20 frames
    bead_like = {102: {13}, 103: {14}, 104: {15}, 105: {16}}  # bead-like in 4 of 20

    # Only the fraction rule may refuse this: the run of 4 passes min_run, and the
    # duration and fiducial rules are off.
    assert plan_bead_removals(tracks, bead_like, min_track_frames=1, keep_fiducials=0) == {}
    assert len(plan_bead_removals(tracks, bead_like, min_track_frames=1, min_track_fraction=0.2, keep_fiducials=0)) == 4


@pytest.mark.unit
def test_a_track_that_is_bead_like_throughout_is_dropped():
    tracks = {"1": _track(100, [11, 12, 13, 14, 15])}
    bead_like = {100 + i: {11 + i} for i in range(5)}

    drops = plan_bead_removals(tracks, bead_like, min_track_frames=1)

    assert drops == {100 + i: {11 + i} for i in range(5)}


@pytest.mark.unit
def test_track_fraction_is_configurable():
    tracks = {"1": _track(100, [11, 12, 13, 14, 15, 16])}
    bead_like = {100: {11}, 101: {12}, 102: {13}}  # half the track

    assert plan_bead_removals(tracks, bead_like, min_track_fraction=0.5, min_track_frames=1) == {
        100: {11},
        101: {12},
        102: {13},
    }
    assert plan_bead_removals(tracks, bead_like, min_track_fraction=0.9, min_track_frames=1) == {}


@pytest.mark.unit
def test_an_anaphase_daughter_that_stays_bright_for_six_frames_survives():
    """The premise that daughters are bright+small for at most 2 frames was WRONG.

    On the annotated series, tracks 288 and 247 were bright and small for 6 consecutive
    frames, 450 for 4, 291 and 351 for 3 -- all confirmed anaphase mitotic nuclei. The
    run rule alone deleted them. A short-lived track is never a fiducial bead.
    """
    tracks = {"1": _track(100, list(range(11, 17)))}  # 6 frames, every one bead-like
    bead_like = {100 + i: {11 + i} for i in range(6)}

    assert plan_bead_removals(tracks, bead_like) == {}, "a 6-frame track must not be called a bead"


@pytest.mark.unit
def test_a_long_stationary_bright_track_is_still_dropped():
    """A real bead: 40 frames, no motion, bead-like throughout.

    ``keep_fiducials=0`` restores the original contract -- erase every bead. By DEFAULT
    this same track is now retained instead, because it is the ideal drift reference;
    see the test below.
    """
    dets = [
        {"timepoint": 100 + i, "label_id": 11 + i, "volume_um3": 200.0, "centroid": [5.0, 5.0, 5.0]} for i in range(40)
    ]
    bead_like = {100 + i: {11 + i} for i in range(40)}

    drops = plan_bead_removals({"1": dets}, bead_like, voxel_um=1.0, keep_fiducials=0)

    assert len(drops) == 40


@pytest.mark.unit
def test_the_best_beads_are_KEPT_as_drift_fiducials():
    """Erasing every bead destroys the reference stage-drift correction depends on.

    Downstream drift correction needs markers that do not move, so the filter keeps the
    best few instead of deleting all of them. This track is the ideal case: full length,
    motionless, and nowhere near a nucleus.
    """
    dets = [
        {"timepoint": 100 + i, "label_id": 11 + i, "volume_um3": 200.0, "centroid": [5.0, 5.0, 5.0]} for i in range(40)
    ]
    bead_like = {100 + i: {11 + i} for i in range(40)}

    kept: list = []
    drops = plan_bead_removals({"1": dets}, bead_like, voxel_um=1.0, fiducials_out=kept)

    assert kept == ["1"], "the one clean bead must be retained as a fiducial"
    assert drops == {}, "a retained fiducial must not have any detection erased"


@pytest.mark.unit
def test_a_drifting_bead_is_still_kept_as_a_fiducial():
    """The limit is on DRIFT, not on movement: the stage itself moves, and that is the signal.

    Measured on the lattice series, the fiducials peak at 2.51-2.77 um per frame (17-19
    voxels) while averaging only 0.46-0.50 um. A limit set near the mean would delete
    every marker on a drifting stage -- the exact failure this guards against.
    """
    dets = [
        {"timepoint": 100 + i, "label_id": 11 + i, "volume_um3": 200.0, "centroid": [5.0, 5.0 + 2.5 * i, 5.0]}
        for i in range(40)
    ]
    bead_like = {100 + i: {11 + i} for i in range(40)}

    kept: list = []
    plan_bead_removals(
        {"1": dets}, bead_like, voxel_um=1.0, max_motion_um=5.0, fiducial_max_drift_um=3.0, fiducials_out=kept
    )

    assert kept == ["1"], "a bead drifting 2.5 um/frame with the stage is still a fiducial"


@pytest.mark.unit
def test_a_bead_that_ends_up_inside_a_nucleus_is_not_a_fiducial():
    """A phagocytosed bead travels with the cell, so it is worse than useless as a marker.

    On the lattice series the three beads that were taken up came within 7.8-8.6 um of a
    nucleus, while every full-length fiducial stayed at least 14.9 um away.
    """
    bead = [
        {"timepoint": 100 + i, "label_id": 11 + i, "volume_um3": 200.0, "centroid": [5.0, 5.0, 5.0]} for i in range(40)
    ]
    nucleus = [
        {"timepoint": 100 + i, "label_id": 900 + i, "volume_um3": 900.0, "centroid": [5.0, 9.0, 5.0]} for i in range(40)
    ]
    bead_like = {100 + i: {11 + i} for i in range(40)}

    kept: list = []
    drops = plan_bead_removals(
        {"1": bead, "2": nucleus}, bead_like, voxel_um=1.0, fiducial_min_nucleus_dist_um=10.0, fiducials_out=kept
    )

    assert kept == [], "a bead 4 um from a nucleus must not be trusted as a drift reference"
    assert len(drops) == 40, "and it is still erased, as before"


@pytest.mark.unit
def test_a_long_track_that_MOVES_is_not_a_bead():
    """A fiducial marker is fixed. A nucleus drifting 3 um/frame is not one.

    Rejected by the IDENTIFICATION cap (``max_motion_um``, applied to the mean step), so
    it never reaches fiducial selection at all -- the two thresholds are independent.
    """
    dets = [
        {"timepoint": 100 + i, "label_id": 11 + i, "volume_um3": 200.0, "centroid": [5.0, 5.0, 5.0 + 3.0 * i]}
        for i in range(40)
    ]
    bead_like = {100 + i: {11 + i} for i in range(40)}

    assert plan_bead_removals({"1": dets}, bead_like, voxel_um=1.0) == {}


# --- candidate-only measurement -------------------------------------------------------


def _cand_track(start, n, label, area, centroid=(10.0, 50.0, 50.0), step=0.0):
    return [
        {
            "timepoint": start + i,
            "label_id": label,
            "area": area,
            "centroid": [centroid[0], centroid[1], centroid[2] + step * i],
        }
        for i in range(n)
    ]


@pytest.mark.unit
def test_candidates_are_exactly_the_tracks_the_plan_could_drop():
    """Every track rule in plan_bead_removals is a necessary condition readable from the
    tracks, so a track failing one can never be dropped and need not be measured."""
    from bfs2.tracking.bead_filter import bead_candidate_labels

    tracks = {
        1: _cand_track(0, 40, 7, area=100),  # long, still, small -> candidate
        2: _cand_track(0, 10, 8, area=100),  # too short
        3: _cand_track(0, 40, 9, area=10_000),  # too big to ever be bead-like
        4: _cand_track(0, 40, 11, area=100, step=50.0),  # moves like a nucleus
    }
    cands = bead_candidate_labels(tracks, 1.0, max_volume_um3=600.0, min_track_frames=35, max_motion_um=2.0)

    assert set(cands) == set(range(40))
    assert all(set(c) == {7} for c in cands.values())


def _write_strips(path, arr, rows):
    import tifffile

    tifffile.imwrite(path, arr, rowsperstrip=rows, photometric="minisblack")


@pytest.mark.unit
def test_windowed_measurement_equals_the_full_volume_one(tmp_path):
    """Only the strips covering each candidate's box are decoded; the percentile must come
    from exactly the same voxels as the full-volume measurement."""
    from bfs2.tracking.bead_filter import _bead_like_in_window

    rng = np.random.default_rng(0)
    masks = np.zeros((30, 160, 120), dtype=np.uint16)
    image = rng.integers(1000, 5000, size=masks.shape, dtype=np.uint16)
    masks[8:14, 20:28, 30:38] = 2  # bright bead
    image[8:14, 20:28, 30:38] = 60000
    masks[15:21, 100:108, 60:68] = 3  # dim small object
    masks[2:28, 60:95, 10:110] = 4  # big nucleus, never a candidate
    _write_strips(tmp_path / "m.tif", masks, rows=37)
    _write_strips(tmp_path / "i.tif", image, rows=37)

    def c(label):
        zz, yy, xx = np.nonzero(masks == label)
        return ((zz.mean(), yy.mean(), xx.mean()), int(zz.size))

    cands = {2: c(2), 3: c(3)}
    got = _bead_like_in_window(
        tmp_path / "m.tif", tmp_path / "i.tif", cands, 1.0, min_intensity=50000, max_volume_um3=600
    )
    full = bead_like_labels(masks, image, 1.0, min_intensity=50000, max_volume_um3=600) & set(cands)

    assert got == full == {2}


@pytest.mark.unit
def test_a_label_reaching_past_its_box_falls_back_to_the_full_volume(tmp_path):
    """A thin label far longer than its volume implies escapes the box; counting its voxels
    catches that, and the frame is measured the old way instead of on a truncated label."""
    from bfs2.tracking.bead_filter import _bead_like_in_window

    masks = np.zeros((20, 40, 400), dtype=np.uint16)
    image = np.full(masks.shape, 1000, dtype=np.uint16)
    masks[10, 20, 0:390] = 5  # 390 voxels in a line: a ~5-voxel sphere, 390 long
    image[10, 20, 300:390] = 60000  # bright only far from its centroid
    _write_strips(tmp_path / "m.tif", masks, rows=8)
    _write_strips(tmp_path / "i.tif", image, rows=8)
    cands = {5: ((10.0, 20.0, 194.5), 390)}

    got = _bead_like_in_window(
        tmp_path / "m.tif", tmp_path / "i.tif", cands, 1.0, min_intensity=50000, max_volume_um3=600
    )

    assert got == bead_like_labels(masks, image, 1.0, min_intensity=50000, max_volume_um3=600) & {5}
