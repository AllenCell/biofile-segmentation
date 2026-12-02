"""Frame-to-frame structure tracking: unique ids, splits and merges, specks, gap closing, outputs, motility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.segmentation.structure_tracking import track_structure_series

pytestmark = pytest.mark.unit


def _series(tmp_path, frames):
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for t, frame in enumerate(frames, start=1):
        p = tmp_path / f"S0_C1_T{t:04d}_nellie_organelle_masks.tif"
        tifffile.imwrite(p, np.asarray(frame, np.uint16))
        paths.append(p)
    return paths


def _frame(*objects):
    """1x4x16 frame; each object is (label, x0, x1) on row 1."""
    f = np.zeros((1, 4, 16), np.uint16)
    for label, x0, x1 in objects:
        f[0, 1, x0:x1] = label
    return f


def _track(tmp_path, frames, **kw):
    paths = _series(tmp_path, frames)
    kw.setdefault("voxel_xy_um", 1.0)
    kw.setdefault("voxel_z_um", 1.0)
    kw.setdefault("frame_interval_min", 1.0)
    kw.setdefault("min_volume_um3", 0.0)
    kw.setdefault("scene_id", "S0")
    out = track_structure_series(paths, tmp_path / "tracked" / "S0_C1", **kw)
    events = pd.read_csv(out["events"][0], dtype={"merged_track_ids": "string"})
    return paths, out, events.set_index(["timepoint", "object_id"])


def test_overlapping_object_keeps_its_track_across_relabelling(tmp_path):
    """Frame-local labels differ; the track id persists and the predecessor is recorded."""
    _, out, ev = _track(tmp_path, [_frame((1, 0, 4), (2, 6, 10)), _frame((5, 1, 5), (3, 7, 11))])

    t1, t2 = (tifffile.imread(p) for p in out["tracks"])
    assert t1[0, 1, 0] == t2[0, 1, 1] and t1[0, 1, 6] == t2[0, 1, 7]
    assert ev.loc[(2, 5), "event"] == "continue"
    assert (ev.loc[(2, 5), "prev_timepoint"], ev.loc[(2, 5), "prev_object_id"]) == (1, 1)


def test_split_piece_starts_its_own_track_naming_the_parent(tmp_path):
    """The larger piece continues the track; the smaller one gets a new id whose parent is the old track."""
    _, _, ev = _track(tmp_path, [_frame((1, 0, 10)), _frame((1, 0, 6), (2, 7, 10))])

    assert ev.loc[(2, 1), "event"] == "continue" and ev.loc[(2, 1), "track_id"] == 1
    assert ev.loc[(2, 2), "event"] == "split" and ev.loc[(2, 2), "track_id"] == 2
    assert ev.loc[(2, 2), "prev_object_id"] == 1 and ev.loc[(2, 2), "parent_track_id"] == 1
    assert ev.loc[(2, 1), "parent_track_id"] == 0


def test_separate_instances_never_share_a_track_id(tmp_path):
    """The reported bug: closely spaced pieces of one earlier object came out with the same tracked label.

    One object splits into three; every instance of every frame must carry its own id, in the table and
    in the tracked mask, whichever piece overlaps most.
    """
    frames = [
        _frame((1, 0, 12)),
        _frame((4, 0, 3), (5, 4, 10), (6, 11, 12)),
        _frame((1, 0, 3), (2, 4, 10), (3, 11, 12)),
    ]
    paths, out, ev = _track(tmp_path, frames)

    for t, tracked in enumerate(out["tracks"], start=1):
        per_frame = ev.xs(t, level="timepoint")["track_id"]
        assert per_frame.is_unique, f"T{t}: {per_frame.to_dict()}"
        instances = tifffile.imread(paths[t - 1])
        labels = tifffile.imread(tracked)
        for obj in np.unique(instances[instances > 0]):
            assert np.unique(labels[instances == obj]).size == 1
        assert np.unique(labels[labels > 0]).size == np.unique(instances[instances > 0]).size
    assert ev.loc[(2, 5), "track_id"] == 1, "the largest piece continues"


def test_merge_keeps_the_larger_lineage_and_lists_the_other(tmp_path):
    _, _, ev = _track(tmp_path, [_frame((1, 0, 6), (2, 7, 10)), _frame((1, 0, 10))])

    row = ev.loc[(2, 1)]
    assert row["event"] == "continue" and row["track_id"] == 1 and row["prev_object_id"] == 1
    assert row["merged_track_ids"] == "2"


def test_a_split_piece_that_absorbs_a_neighbour_is_a_new_track_listing_the_merge(tmp_path):
    """A (0-9) splits into 0-5 and 7-11, and B (10-13) merges into the smaller piece, which A overlaps most."""
    frames = [_frame((1, 0, 10), (2, 10, 13)), _frame((1, 0, 6), (2, 7, 12))]
    _, _, ev = _track(tmp_path, frames)

    assert ev.loc[(2, 1), "track_id"] == 1 and ev.loc[(2, 1), "event"] == "continue"
    piece = ev.loc[(2, 2)]
    assert piece["event"] == "split" and piece["track_id"] == 3 and piece["parent_track_id"] == 1
    assert piece["merged_track_ids"] == "2"


def test_lineage_id_is_the_root_of_a_chain_of_splits(tmp_path):
    """A piece of a piece still belongs to the original organelle; an object that appears is its own lineage."""
    frames = [
        _frame((1, 0, 12)),
        _frame((1, 0, 7), (2, 8, 12)),  # 2 splits off track 1 -> track 2
        _frame((1, 0, 7), (2, 8, 10), (3, 11, 12), (4, 14, 16)),  # 3 splits off track 2; 4 appears
    ]
    _, out, ev = _track(tmp_path, frames)

    assert ev.loc[(3, 3), "track_id"] == 3 and ev.loc[(3, 3), "parent_track_id"] == 2
    assert [ev.loc[k, "lineage_id"] for k in [(1, 1), (2, 2), (3, 2), (3, 3)]] == [1, 1, 1, 1]
    assert ev.loc[(3, 4), "event"] == "appear" and ev.loc[(3, 4), "lineage_id"] == ev.loc[(3, 4), "track_id"]
    lut = pd.read_csv(out["lut"][0]).set_index(["timepoint", "object_id"])
    assert (lut["lineage_id"] == ev["lineage_id"].reindex(lut.index)).all()


def test_split_then_remerge_keeps_the_lineage_in_the_events(tmp_path):
    """A piece that splits off and rejoins is its own short track, recoverable from parent and merge columns."""
    frames = [_frame((1, 0, 10)), _frame((1, 0, 6), (2, 7, 10)), _frame((1, 0, 10))]
    _, _, ev = _track(tmp_path, frames)

    assert [ev.loc[(t, 1), "track_id"] for t in (1, 2, 3)] == [1, 1, 1]
    assert ev.loc[(2, 2), "track_id"] == 2 and ev.loc[(2, 2), "parent_track_id"] == 1
    assert ev.loc[(3, 1), "merged_track_ids"] == "2"


def test_objects_below_min_volume_are_not_tracked(tmp_path):
    """A 1-voxel speck gets track id 0, no events row, and cannot link anything."""
    _, out, ev = _track(tmp_path, [_frame((1, 0, 4), (2, 10, 11))], min_volume_um3=2.0)

    assert list(ev.index) == [(1, 1)]
    tracks = tifffile.imread(out["tracks"][0])
    assert tracks[0, 1, 10] == 0 and tracks[0, 1, 0] == 1


def test_non_overlapping_object_links_by_distance_within_limit(tmp_path):
    """Moved 0.5 um (no overlap): linked. Jumped 5 um: a new track appears."""
    _, _, ev = _track(
        tmp_path,
        [_frame((1, 0, 1), (2, 10, 11)), _frame((1, 1, 2), (2, 5, 6))],
        voxel_xy_um=0.5,
        max_speed_um_min=1.0,  # x 1 min per frame = 1 um per frame
    )

    assert ev.loc[(2, 1), "event"] == "continue" and ev.loc[(2, 1), "track_id"] == 1
    assert ev.loc[(2, 2), "event"] == "appear" and ev.loc[(2, 2), "track_id"] == 3


def test_one_frame_dropout_is_gap_closed(tmp_path):
    """An object missing for one frame keeps its track when it reappears nearby."""
    frames = [_frame((1, 0, 3), (2, 8, 11)), _frame((1, 0, 3)), _frame((1, 0, 3), (4, 8, 11))]
    _, _, ev = _track(tmp_path, frames)

    row = ev.loc[(3, 4)]
    assert row["event"] == "continue" and row["gap"] == 1 and row["track_id"] == 2
    assert (row["prev_timepoint"], row["prev_object_id"]) == (1, 2)


def test_tracks_are_written_zstd_and_ordered_by_timepoint(tmp_path):
    paths = _series(tmp_path, [_frame((1, 0, 4)), _frame((1, 0, 4))])

    out = track_structure_series(
        list(reversed(paths)),
        tmp_path / "tracked" / "S0_C1",
        scene_id="S0",
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        frame_interval_min=1.0,
    )

    assert [p.name for p in out["tracks"]] == [p.name.replace("_masks", "_tracked") for p in paths]
    assert {p.parent for p in out["tracks"]} == {tmp_path / "tracked" / "S0_C1"}
    with tifffile.TiffFile(out["tracks"][0]) as tif:
        assert tif.pages[0].compression == tifffile.COMPRESSION.ZSTD


def test_empty_series_writes_nothing(tmp_path):
    out = track_structure_series(
        [], tmp_path / "t", scene_id="S0", voxel_xy_um=1.0, voxel_z_um=1.0, frame_interval_min=1.0
    )

    assert out == {"tracks": [], "lut": [], "events": []}


def test_one_to_one_marks_steps_without_splits_or_merges(tmp_path):
    frames = [_frame((1, 0, 4), (2, 6, 14)), _frame((1, 0, 4), (2, 6, 9), (3, 11, 14))]
    _, _, ev = _track(tmp_path, frames)

    assert bool(ev.loc[(2, 1), "one_to_one"]) is True
    assert bool(ev.loc[(2, 2), "one_to_one"]) is False and bool(ev.loc[(2, 3), "one_to_one"]) is False


def test_yx_masks_track_including_gap_closing(tmp_path):
    """2-D masks: centroids are (y, x), so the empty placeholders must be too."""
    frames = [f[0] for f in (_frame((1, 0, 3), (2, 8, 11)), _frame((1, 0, 3)), _frame((1, 0, 3), (4, 8, 11)))]
    _, _, ev = _track(tmp_path, frames)

    assert ev.loc[(3, 4), "gap"] == 1 and ev.loc[(3, 4), "track_id"] == 2


# --------------------------------------------------------------------------
# Physical tuning: speed in um/min, gap length, minimum overlap
# --------------------------------------------------------------------------

_MOVED = [_frame((1, 0, 1)), _frame((1, 3, 4))]  # a 1-voxel object that moved 3 um with no overlap


@pytest.mark.parametrize(("interval_min", "linked"), [(1.0, False), (2.0, True)])
def test_max_speed_is_converted_to_distance_with_the_frame_interval(tmp_path, interval_min, linked):
    """2 um/min allows 2 um per 1-min frame (the 3 um move fails) and 4 um per 2-min frame (it links)."""
    _, _, ev = _track(tmp_path, _MOVED, max_speed_um_min=2.0, frame_interval_min=interval_min)

    assert (ev.loc[(2, 1), "event"] == "continue") is linked


@pytest.mark.parametrize("missing", ["frame_interval_min", "voxel_xy_um"])
def test_tracking_refuses_to_run_without_physical_units(tmp_path, missing):
    with pytest.raises(ValueError, match=missing):
        _track(tmp_path, _MOVED, **{missing: None})


def test_max_gap_two_closes_a_two_frame_dropout_and_scales_the_distance(tmp_path):
    """Gone for two frames: linked only with max_gap >= 2, and the allowed distance grows with the gap."""
    frames = [_frame((1, 0, 2), (2, 8, 10)), _frame((1, 0, 2)), _frame((1, 0, 2)), _frame((1, 0, 2), (4, 10, 12))]

    _, _, ev1 = _track(tmp_path / "g1", frames, max_gap=1, max_speed_um_min=1.0)
    _, _, ev2 = _track(tmp_path / "g2", frames, max_gap=2, max_speed_um_min=1.0)  # 2 um in 3 frames: ok

    assert ev1.loc[(4, 4), "event"] == "appear"
    row = ev2.loc[(4, 4)]
    assert row["event"] == "continue" and row["gap"] == 2 and row["track_id"] == 2
    assert (row["prev_timepoint"], row["prev_object_id"]) == (1, 2)


def test_max_gap_zero_disables_gap_closing(tmp_path):
    frames = [_frame((1, 0, 3), (2, 8, 11)), _frame((1, 0, 3)), _frame((1, 0, 3), (4, 8, 11))]

    _, _, ev = _track(tmp_path, frames, max_gap=0)

    assert ev.loc[(3, 4), "event"] == "appear"


def test_min_overlap_fraction_ignores_a_sliver_of_contact(tmp_path):
    """1 voxel of a 10-voxel object touching the next frame's object is not a link at 20%."""
    frames = [_frame((1, 0, 10)), _frame((1, 9, 16))]

    _, _, loose = _track(tmp_path / "a", frames, min_overlap_frac=0.0, max_speed_um_min=0.1)
    _, _, strict = _track(tmp_path / "b", frames, min_overlap_frac=0.2, max_speed_um_min=0.1)

    assert loose.loc[(2, 1), "event"] == "continue"
    assert strict.loc[(2, 1), "event"] == "appear"


# --------------------------------------------------------------------------
# Outputs shaped like nuclei tracking, and motility in um/min
# --------------------------------------------------------------------------


def test_lut_matches_the_nuclei_tracking_lookup_table(tmp_path):
    """object_id_to_track_id.csv has the nuclei columns: how tracks join features measured on the instance masks."""
    _, out, ev = _track(tmp_path, [_frame((1, 0, 10)), _frame((1, 0, 6), (2, 7, 10))], scene_id="plate_S0")

    lut = pd.read_csv(out["lut"][0])
    assert out["lut"][0].name == "object_id_to_track_id.csv"
    assert list(lut.columns) == ["scene_id", "timepoint", "object_id", "track_id", "parent_id", "lineage_id"]
    assert set(lut["scene_id"]) == {"plate_S0"}
    assert list(zip(lut["timepoint"], lut["object_id"], lut["track_id"], strict=True)) == [
        (1, 1, 1),
        (2, 1, 1),
        (2, 2, 2),
    ]
    assert list(lut["parent_id"]) == [0, 0, 1], "a split piece names its parent track, like a nuclei daughter"
    assert list(lut["lineage_id"]) == [1, 1, 1]


def test_motility_is_in_um_per_min_against_each_objects_predecessor(tmp_path):
    """x moves 0 -> 1 -> 3 -> 2 um at 0.5 min per frame: 2, 4, 2 um/min; the last step reverses."""
    frames = [_frame((1, x, x + 1)) for x in (0, 1, 3, 2)]
    _, _, ev = _track(tmp_path, frames, frame_interval_min=0.5, max_speed_um_min=10.0)

    speed = [ev.loc[(t, 1), "speed_um_per_min"] for t in (2, 3, 4)]
    assert np.isnan(ev.loc[(1, 1), "speed_um_per_min"])
    assert speed == pytest.approx([2.0, 4.0, 2.0])
    assert [ev.loc[(t, 1), "acceleration_um_per_min2"] for t in (3, 4)] == pytest.approx([4.0, -4.0])
    assert [ev.loc[(t, 1), "directionality"] for t in (3, 4)] == pytest.approx([1.0, -1.0])


def test_motility_is_not_reported_across_a_split(tmp_path):
    """Split pieces jump by their offset from the parent centroid, not by moving."""
    _, _, ev = _track(tmp_path, [_frame((1, 0, 10)), _frame((1, 0, 6), (2, 7, 10))])

    assert ev.loc[[(2, 1), (2, 2)], "speed_um_per_min"].isna().all()


def test_structure_tracked_dir_mirrors_nuclei_tracking_layout(tmp_path):
    from bfs2.segmentation.structure_segmentation import structure_tracked_dir

    masks = tmp_path / "proj" / "segmented" / "Raw_Crop_nellie_organelle" / "S0"
    assert (
        structure_tracked_dir(masks, 1) == tmp_path / "proj" / "tracked" / "Raw_Crop_nellie_organelle_tracked" / "S0_C1"
    )
    assert (
        structure_tracked_dir(masks.parent, 2)
        == masks.parent.parent.parent / "tracked" / "Raw_Crop_nellie_organelle_tracked" / "C2"
    )
    with pytest.raises(ValueError, match="segmented"):
        structure_tracked_dir(tmp_path / "elsewhere" / "S0", 1)


def test_nuclei_track_readers_skip_structure_tracking_folders(tmp_path):
    """Structure LUTs share (scene_id, timepoint, object_id) with nuclei ones: unioned in, nuclei rows get organelle ids."""
    from bfs2.analytics.track_data import discover_sources
    from bfs2.analytics.track_diagnostics_io import _scene_tracked_dir

    root = tmp_path / "proj"
    nuclei = root / "tracked" / "Raw_3d_flows_tracked" / "plate_S0"
    organelle = root / "tracked" / "Raw_Crop_nellie_organelle_tracked" / "plate_S0_C1"
    for d, n in ((nuclei, 1), (organelle, 3)):
        d.mkdir(parents=True)
        (d / "object_id_to_track_id.csv").write_text("scene_id,timepoint,object_id,track_id,parent_id\n")
        for t in range(n):
            (d / f"plate_S0_T{t:04d}_tracked.tif").write_bytes(b"x")
    (root / "features").mkdir()
    (root / "features" / "Raw_features.csv").write_text("scene_id,timepoint,object_id\n")

    sources = discover_sources(root)

    assert [Path(p).parent for p in sources.lut_globs] == [nuclei]
    assert _scene_tracked_dir(root, "plate_S0") == nuclei, "not the fuller organelle folder"


def test_max_speed_zero_links_by_overlap_only(tmp_path):
    """0 um/min disables distance linking instead of falling back to the default speed."""
    from bfs2.segmentation.structure_segmentation import _nellie_kwargs_from_params

    assert _nellie_kwargs_from_params({"seg_nellie_track_max_speed_um_min": "0"})["track_max_speed_um_min"] == 0.0
    assert _nellie_kwargs_from_params({})["track_max_speed_um_min"] == 15.0

    _, _, ev = _track(tmp_path, _MOVED, max_speed_um_min=0.0)

    assert ev.loc[(2, 1), "event"] == "appear"


def test_classification_lists_only_folders_that_hold_structure_masks(tmp_path):
    """An empty or unrelated segmented folder is not offered as structure masks."""
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app.pages.classification import scan_mask_directories

    seg = tmp_path / "segmented"
    (seg / "Raw_Crop_nellie_organelle" / "S0").mkdir(parents=True)
    (seg / "Raw_Crop_nellie_organelle" / "S0" / "S0_C1_T0001_nellie_organelle_masks.tif").write_bytes(b"x")
    (seg / "empty_folder" / "S0").mkdir(parents=True)
    (seg / "notes").mkdir()
    (seg / "notes" / "readme.tif").write_bytes(b"x")

    listed = [path for _, path in scan_mask_directories(tmp_path) if path.startswith("segmented/")]

    assert listed == ["segmented/Raw_Crop_nellie_organelle"]
