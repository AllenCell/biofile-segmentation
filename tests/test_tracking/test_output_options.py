"""Tracking output options: tracked-mask toggle (default on) + geff default-on."""

from __future__ import annotations

import pytest

from bfs2.types.requests import TrackingRequest


@pytest.mark.unit
def test_tracked_masks_on_by_default_geff_on_by_default(tmp_path):
    r = TrackingRequest(output_dir=tmp_path)
    assert r.save_tracked_masks is True  # masks written by default
    assert r.export_geff is True  # geff exported by default


@pytest.mark.unit
def test_tracked_masks_can_be_disabled_for_fast_iteration(tmp_path):
    r = TrackingRequest(output_dir=tmp_path, save_tracked_masks=False)
    assert r.save_tracked_masks is False


@pytest.mark.unit
def test_orchestrator_coerces_save_tracked_masks_string_values():
    # the CSV/UI deliver strings; exercise the orchestrator's actual coercion helper
    from bfs2.tracking.orchestrator import _coerce_bool

    for raw, expected in [
        ("False", False),
        ("false", False),
        ("0", False),
        ("True", True),
        (True, True),
        (False, False),
    ]:
        assert _coerce_bool(raw) is expected
    # missing/blank falls back to the provided default
    assert _coerce_bool("", default=True) is True
    assert _coerce_bool(None, default=True) is True


@pytest.mark.unit
def test_debug_mask_export_forces_tracked_mask_writing():
    # _save_debug_masks reads *_tracked.tif, so requesting merged/mitosis debug masks
    # must force save_tracked_masks on even if it was explicitly disabled.
    from bfs2.tracking.orchestrator import _resolve_mask_flags

    # default: tracked on, debug off
    assert _resolve_mask_flags({}) == (True, False, False)
    # merged requested while tracked explicitly off -> tracked forced back on
    assert _resolve_mask_flags({"save_tracked_masks": False, "save_merged_masks": True}) == (True, True, False)
    # mitosis requested (string, from CSV) likewise forces tracked on
    assert _resolve_mask_flags({"save_tracked_masks": "False", "save_mitosis_masks": "true"}) == (True, False, True)
    # no debug export -> an explicit disable is respected
    assert _resolve_mask_flags({"save_tracked_masks": False}) == (False, False, False)


def _write_synthetic_masks(tmp_path, n_frames=3):
    """Write n_frames tiny 3D *_cp_masks.tif with two stable blobs; return file_list."""
    import numpy as np
    import tifffile

    def frame():
        m = np.zeros((4, 32, 32), np.uint16)
        m[1:3, 5:9, 5:9] = 1
        m[1:3, 20:24, 20:24] = 2
        return m

    file_list = []
    for t in range(n_frames):
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, frame())
        file_list.append((str(p), t))
    return file_list


@pytest.mark.integration
def test_async_writer_writes_tracked_masks_when_enabled(tmp_path):
    # Drives the real per-timepoint AsyncTiffWriter path (setup, submit, drain) end to end.
    pytest.importorskip("tifffile")
    from bfs2.tracking.orchestrator import process_position_group

    file_list = _write_synthetic_masks(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "mask_writer_workers": 2,
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    written = sorted(p.name for p in out.rglob("*_tracked.tif*"))
    assert written == ["S0_T000_tracked.tif", "S0_T001_tracked.tif", "S0_T002_tracked.tif"]


@pytest.mark.integration
def test_disabling_tracked_masks_writes_none(tmp_path):
    # save_tracked_masks=False must skip the writer entirely (no *_tracked.tif on disk).
    pytest.importorskip("tifffile")
    from bfs2.tracking.orchestrator import process_position_group

    file_list = _write_synthetic_masks(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": False,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    assert list(out.rglob("*_tracked.tif*")) == []


@pytest.mark.integration
def test_async_writer_failure_is_handled_at_batch_level(tmp_path, monkeypatch, caplog):
    # AsyncTiffWriter.write re-raises a prior background error on the next call; a single
    # failure must surface once as a writer-level error and stop further submits — not
    # repeat as a per-timepoint warning for every remaining frame.
    pytest.importorskip("tifffile")
    import logging

    from bfs2.tracking import orchestrator
    from bfs2.tracking.orchestrator import process_position_group
    from bfs2.utils.tiff_writer import AsyncTiffWriter

    def _boom(self, path, data, **kwargs):
        raise RuntimeError("simulated disk failure")

    monkeypatch.setattr(AsyncTiffWriter, "write", _boom)

    file_list = _write_synthetic_masks(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "save_merged_masks": True,  # forces tracked-mask writing; must be skipped on failure
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
    }
    with caplog.at_level(logging.WARNING, logger=orchestrator.__name__):
        with pytest.raises(RuntimeError, match="tracked-mask series is incomplete"):
            process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)

    assert list(out.rglob("*_tracked.tif*")) == []
    writer_errors = [r for r in caplog.records if "tracked-mask writer failed" in r.message]
    assert len(writer_errors) == 1
    # An incomplete mask series must not be published as a successful final export.
    assert list(out.rglob("tracking_data.json")) == []
    assert list(out.rglob("tracking_mask_consistency.json")) == []


@pytest.mark.integration
def test_frames_committed_by_the_window_flush_keep_their_in_memory_corrections(tmp_path):
    """The final window is committed after the loop, and that path re-read each mask from
    disk -- the RAW segmentation -- while tracking_data.json describes the CORRECTED one. A
    shard merged into its nucleus in memory kept its own label in the raw file, a label the
    tracker never saw, so it was written as background in the last frames' tracked masks.
    The tracker still holds the corrected mask it tracked on; the flush must write that."""
    pytest.importorskip("tifffile")
    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    file_list = []
    for t in range(3):
        m = np.zeros((4, 32, 32), np.uint16)
        m[1:3, 5:12, 5:12] = 1
        m[1:3, 20:24, 20:24] = 2
        if t == 2:
            m[1:3, 12:14, 5:12] = 3  # a shard touching nucleus 1, merged into it in memory
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m)
        file_list.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "global_window": 6,  # longer than the series: every frame is committed by the flush
        "mask_writer_workers": 1,
        "fragment_union_max_um3": 1e9,
    }
    process_position_group(
        position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params, fragment_targets={2: {3}}
    )
    last = tifffile.imread(next(out.rglob("S0_T002_tracked.tif*")))
    nucleus_track = int(last[1, 8, 8])
    assert nucleus_track > 0
    assert (last[1:3, 12:14, 5:12] == nucleus_track).all(), "the shard merged in memory was written as raw"


@pytest.mark.integration
def test_statistics_csvs_carry_the_compacted_track_ids(tmp_path):
    # track_compact_ids renumbers tracking_data.json and the tracked masks; the
    # statistics CSVs must carry the same ids, or every join on track_id is wrong.
    pytest.importorskip("tifffile")
    import json

    import numpy as np
    import pandas as pd
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    file_list = []
    for t in range(3):
        m = np.zeros((4, 32, 32), np.uint16)
        m[1:3, 5:9, 5:9] = 1
        if t == 0:  # a one-frame track: removed by the length filter, leaving a hole at id 2
            m[1:3, 12:16, 12:16] = 2
        m[1:3, 20:24, 20:24] = 3
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        file_list.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "track_min_length": 2,
        "track_compact_ids": True,
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)

    json_ids = {int(k) for k in json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]}
    assert json_ids == {1, 2}
    csv_ids = set(pd.read_csv(next(out.rglob("tracking_statistics.csv")))["track_id"].astype(int))
    assert csv_ids == json_ids


@pytest.mark.integration
def test_a_track_split_by_a_hidden_division_moves_its_written_labels(tmp_path):
    # The hidden-division edit splits a track after its masks are on disk; the later frames'
    # label must follow the new track id or the masks and tracking_data.json disagree.
    pytest.importorskip("tifffile")
    import json

    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    file_list = []
    for t in range(4):
        m = np.zeros((4, 32, 32), np.uint16)
        m[1:3, 5:9, 5:9] = 1
        if t >= 2:
            m[1:3, 20:24, 20:24] = 2
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        file_list.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "mask_writer_workers": 1,
        "_bead_hidden_lineage": [{"kind": "division", "t": 2, "parent": 1, "free": 2, "fused": 1}],
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]
    owner = {(int(d["timepoint"]), int(d["label_id"])): int(t) for t, v in tracks.items() for d in v}
    parent, daughter, free = owner[(1, 1)], owner[(2, 1)], owner[(2, 2)]
    assert len({parent, daughter, free}) == 3
    assert {int(d["parent_id"]) for d in tracks[str(daughter)] if d.get("parent_id")} == {parent}
    assert {int(d["parent_id"]) for d in tracks[str(free)] if d.get("parent_id")} == {parent}
    for t in range(4):
        written = tifffile.imread(next(out.rglob(f"S0_T{t:03d}_tracked.tif*")))
        assert int(written[1, 6, 6]) == (parent if t < 2 else daughter)


@pytest.mark.integration
def test_a_bead_handoff_gives_the_nucleus_and_the_bead_their_own_written_labels(tmp_path):
    # A handoff moves two labels in one frame -- the bead off the nucleus's track, the nucleus
    # onto it -- so the written masks need {nucleus track: bead track, new track: nucleus track}.
    # The per-frame corrections already hold exactly that; composing them onto the deferred
    # move as well sent both objects to the bead's id and left the nucleus's track without pixels.
    pytest.importorskip("tifffile")
    import json

    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    file_list = []
    for t in range(4):
        m = np.zeros((4, 32, 96), np.uint16)
        if t < 2:
            m[1:3, 5:11, 5:11] = 1
        else:
            m[1:3, 6:9, 6:9] = 1  # the bead the tracker followed, where the nucleus was
            m[1:3, 5:11, 70:76] = 2  # the nucleus, beyond the search radius
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        file_list.append((str(p), t))
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "mask_writer_workers": 1,
        "_bead_hidden_lineage": [{"kind": "handoff", "t": 2, "bead": 1, "nucleus": 2}],
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]
    owner = {(int(d["timepoint"]), int(d["label_id"])): int(t) for t, v in tracks.items() for d in v}
    nucleus, bead = owner[(0, 1)], owner[(2, 1)]
    assert owner[(2, 2)] == owner[(3, 2)] == nucleus != bead  # the handoff was applied
    for t in range(4):
        written = tifffile.imread(next(out.rglob(f"S0_T{t:03d}_tracked.tif*")))
        if t < 2:
            assert int(written[1, 7, 7]) == nucleus
        else:
            assert (int(written[1, 7, 72]), int(written[1, 7, 7])) == (nucleus, bead), t


def _merge_hidden_masks(tmp_path):
    """Nucleus 2 is fused into the larger nucleus 1's label at T2 and re-emerges at T3."""
    import numpy as np
    import tifffile

    file_list = []
    for t in range(5):
        m = np.zeros((4, 32, 32), np.uint16)
        m[1:3, 5:11, 5:11] = 1
        m[1:3, 6:9, 13:16] = 1 if t == 2 else 2
        p = tmp_path / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        file_list.append((str(p), t))
    return file_list


@pytest.mark.integration
@pytest.mark.parametrize("planning_pass", [False, True])
def test_a_nucleus_reemerging_from_a_merge_keeps_its_id_in_the_masks(tmp_path, planning_pass):
    pytest.importorskip("tifffile")
    import json

    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    file_list = _merge_hidden_masks(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "gap_closing": False,
        "min_track_length": 1,
        "track_merge_continuations": True,
        "mask_writer_workers": 1,
        "_planning_pass": planning_pass,
    }
    process_position_group(position_key=("S0", "C0"), file_list=file_list, output_dir=out, params=params)
    tracks = json.loads(next(out.rglob("tracking_data.json")).read_text())["tracks"]
    owner = {(int(d["timepoint"]), int(d["label_id"])): int(t) for t, v in tracks.items() for d in v}
    assert (owner[(1, 2)] == owner[(3, 2)]) is not planning_pass
    for t in (3, 4):
        written = tifffile.imread(next(out.rglob(f"S0_T{t:03d}_tracked.tif*")))
        assert int(written[1, 7, 14]) == owner[(t, 2)]


@pytest.mark.unit
def test_corrected_masks_go_beside_the_segmentation_folder_never_over_it():
    from pathlib import Path

    from bfs2.tracking.orchestrator import corrected_mask_path

    src = Path("/p/segmented/Crop_3d_flows/fused_S0/fused_S0_C0_T0007_cp_masks.tif")
    assert corrected_mask_path(src) == Path(
        "/p/segmented/Crop_3d_flows_corrected/fused_S0/fused_S0_C0_T0007_cp_masks.tif"
    )


@pytest.mark.integration
def test_tracking_writes_the_corrected_masks_including_a_next_frame_split(tmp_path):
    """T1 and T2 hold one fused object, so the frame before T2 cannot divide it; T3 has the two nuclei apart and
    divides it instead. The corrected masks are written beside the segmentation folder, the originals untouched."""
    import numpy as np
    import tifffile

    from bfs2.tracking.orchestrator import process_position_group

    seg = tmp_path / "segmented" / "Crop_3d_flows" / "S0"
    seg.mkdir(parents=True)
    frames = []
    for t in range(4):
        m = np.zeros((4, 24, 40), np.uint16)
        if t in (0, 3):
            m[1:3, 8:16, 6:16] = 1 if t == 0 else 3
            m[1:3, 8:16, 16:26] = 2 if t == 0 else 4
        else:
            m[1:3, 8:16, 6:26] = 5 if t == 1 else 7
        p = seg / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        frames.append((str(p), t))
    out = tmp_path / "tracked"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
        "track_write_corrected_masks": True,
        "_merge_split_next_seeds": {2: {7: [3, 4]}},
    }
    process_position_group(
        position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params, split_targets={2: {7: [1, 2]}}
    )

    corrected = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0"
    assert sorted(p.name for p in corrected.glob("*.tif")) == [f"S0_T{t:03d}_cp_masks.tif" for t in range(4)]
    t2 = tifffile.imread(corrected / "S0_T002_cp_masks.tif")
    assert 7 not in np.unique(t2) and len([x for x in np.unique(t2) if x]) == 2, "T2 split by T3's nuclei"
    assert np.array_equal(tifffile.imread(corrected / "S0_T001_cp_masks.tif"), tifffile.imread(frames[1][0]))
    assert 7 in np.unique(tifffile.imread(frames[2][0])), "the Cellpose masks are never rewritten"


def _two_frame_series(tmp_path):
    import numpy as np
    import tifffile

    seg = tmp_path / "segmented" / "Crop_3d_flows" / "S0"
    seg.mkdir(parents=True)
    frames = []
    for t in range(2):
        m = np.zeros((4, 24, 40), np.uint16)
        m[1:3, 8:16, 6:16] = 1
        p = seg / f"S0_T{t:03d}_cp_masks.tif"
        tifffile.imwrite(p, m, photometric="minisblack")
        frames.append((str(p), t))
    out = tmp_path / "tracked"
    out.mkdir()
    params = {
        "use_gpu": False,
        "write_outputs": True,
        "save_tracked_masks": True,
        "search_radius": 30.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        "tracking_method": "overlap",
    }
    return frames, out, params


@pytest.mark.integration
def test_a_false_string_from_a_csv_does_not_turn_on_corrected_mask_writing(tmp_path):
    from bfs2.tracking.orchestrator import process_position_group

    frames, out, params = _two_frame_series(tmp_path)
    params["track_write_corrected_masks"] = "false"
    process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                           split_targets={1: {}})  # fmt: skip
    assert not (tmp_path / "segmented" / "Crop_3d_flows_corrected").exists()


@pytest.mark.integration
def test_a_failed_corrected_mask_write_keeps_the_frame_and_marks_the_folder_incomplete(tmp_path, monkeypatch):
    from bfs2.tracking import orchestrator
    from bfs2.utils.tiff_writer import AsyncTiffWriter

    real_write = AsyncTiffWriter.write

    def write(self, path, *args, **kwargs):
        if "Crop_3d_flows_corrected" in str(path):  # not "_corrected": the pytest folder name has it
            raise OSError("disk full")
        return real_write(self, path, *args, **kwargs)

    monkeypatch.setattr(AsyncTiffWriter, "write", write)
    frames, out, params = _two_frame_series(tmp_path)
    params["track_write_corrected_masks"] = True
    orchestrator.process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                                        split_targets={1: {}})  # fmt: skip
    assert len(list(out.rglob("S0_T*_tracked.tif*"))) == 2, "every frame is still tracked and written"
    marker = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0" / "INCOMPLETE.txt"
    assert "disk full" in marker.read_text(encoding="utf-8")


@pytest.mark.integration
def test_a_complete_corrected_mask_rerun_clears_an_earlier_incomplete_marker(tmp_path):
    from bfs2.tracking.orchestrator import process_position_group

    frames, out, params = _two_frame_series(tmp_path)
    marker = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0" / "INCOMPLETE.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("an earlier run failed\n", encoding="utf-8")
    params["track_write_corrected_masks"] = True
    process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                           split_targets={1: {}})  # fmt: skip
    assert len(list(marker.parent.glob("S0_T*"))) == 2, "both corrected frames were written"
    assert not marker.exists()


@pytest.mark.integration
def test_the_merge_splitter_follows_the_tracking_gpu_setting(tmp_path, monkeypatch):
    from bfs2.tracking import merge_split
    from bfs2.tracking.orchestrator import process_position_group

    seen = {}
    real_init = merge_split.MergeSplitter.__init__

    def init(self, *args, **kwargs):
        seen.update(kwargs)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(merge_split.MergeSplitter, "__init__", init)
    frames, out, params = _two_frame_series(tmp_path)
    process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                           split_targets={1: {}})  # fmt: skip
    assert seen.get("use_gpu") is False, "a CPU tracking run keeps the clean cut on the CPU"


@pytest.mark.integration
def test_a_frame_that_fails_to_load_keeps_the_corrected_folder_marked_incomplete(tmp_path):
    from pathlib import Path

    from bfs2.tracking.orchestrator import process_position_group

    frames, out, params = _two_frame_series(tmp_path)
    Path(frames[1][0]).write_bytes(b"not a tiff")
    marker = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0" / "INCOMPLETE.txt"
    params["track_write_corrected_masks"] = True
    process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                           split_targets={1: {}})  # fmt: skip
    assert "T1: frame failed before export" in marker.read_text(encoding="utf-8")


@pytest.mark.integration
def test_a_frame_that_fails_after_its_corrected_export_does_not_mark_the_folder(tmp_path, monkeypatch):
    from bfs2.tracking import orchestrator

    real = orchestrator.extract_nuclei_from_sparse

    def extract(sparse, timepoint, *args, **kwargs):
        if timepoint == 1:
            raise RuntimeError("tracking failed after export")
        return real(sparse, timepoint, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "extract_nuclei_from_sparse", extract)
    frames, out, params = _two_frame_series(tmp_path)
    params["track_write_corrected_masks"] = True
    orchestrator.process_position_group(position_key=("S0", "C0"), file_list=frames, output_dir=out, params=params,
                                        split_targets={1: {}})  # fmt: skip
    folder = tmp_path / "segmented" / "Crop_3d_flows_corrected" / "S0"
    assert len(list(folder.glob("S0_T*"))) == 2, "both corrected frames were written"
    assert not (folder / "INCOMPLETE.txt").exists()
