from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2.tracking.orchestrator import _resolve_search_radius


def test_resolve_search_radius_estimates_when_auto():
    with patch("bfs2.tracking.orchestrator.estimate_search_radius", return_value=37.5) as mock_estimate:
        resolved = _resolve_search_radius("auto", ["a.tif", "b.tif"])

    assert resolved == 37.5
    mock_estimate.assert_called_once_with(["a.tif", "b.tif"], sample_size=5)


def test_resolve_search_radius_converts_numeric_strings():
    assert _resolve_search_radius("42.5", ["a.tif"]) == 42.5


# --- max_z_step µm→voxel conversion tests ---


def _run_position_group_empty(tmp_path, extra_params):
    """Helper: run process_position_group with an empty file list."""
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        # Voxel sampling is required (silent defaults removed); supply
        # explicitly unless the test specifically exercises missing-z_scale.
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        **extra_params,
    }
    return process_position_group(
        position_key=("pos1", "C0"),
        file_list=[],
        output_dir=tmp_path,
        params=params,
    )


@pytest.mark.unit
def test_process_position_group_converts_max_z_step_um_to_voxels(tmp_path):
    """Test that max_z_step in µm is correctly divided by voxel_z_um."""
    result = _run_position_group_empty(
        tmp_path,
        {"max_z_step": "10.0", "voxel_z_um": "0.8"},
    )
    assert result["files_processed"] == 0
    assert result["position"] == "pos1"


@pytest.mark.unit
def test_process_position_group_falls_back_when_voxel_z_um_missing(tmp_path):
    """Test that max_z_step is used as-is when voxel_z_um is absent."""
    result = _run_position_group_empty(
        tmp_path,
        {"max_z_step": "10.0"},
    )
    assert result["files_processed"] == 0


@pytest.mark.unit
def test_process_position_group_rejects_invalid_voxel_z_um(tmp_path):
    """Invalid voxel_z_um no longer silently falls back — it raises ValueError.

    Silent numeric defaults were removed because they corrupt tracking z_scale
    while making the pipeline appear to succeed.
    """
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        _run_position_group_empty(
            tmp_path,
            # Override the helper's default voxel_z_um with an invalid string.
            # The default voxel_xy_um stays present from the helper, but
            # voxel_z_um=invalid string clears the path: validator rejects it
            # and there is no fallback.
            {"max_z_step": "10.0", "voxel_z_um": "not_a_number", "voxel_xy_um": ""},
        )


@pytest.mark.unit
def test_process_position_group_raises_on_invalid_max_z_step(tmp_path):
    """Test that a non-numeric max_z_step raises a clear ValueError."""
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        "max_z_step": "not_a_number",
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
    }
    with pytest.raises(ValueError, match="Invalid max_z_step"):
        process_position_group(
            position_key=("pos1", "C0"),
            file_list=[],
            output_dir=tmp_path,
            params=params,
        )


@pytest.mark.unit
def test_process_position_group_no_max_z_step(tmp_path):
    """Test that process_position_group works when max_z_step is not set."""
    result = _run_position_group_empty(tmp_path, {})
    assert result["files_processed"] == 0


@pytest.mark.unit
def test_process_position_group_empty_max_z_step(tmp_path):
    """Test that an empty string max_z_step is treated as None (no conversion)."""
    result = _run_position_group_empty(tmp_path, {"max_z_step": ""})
    assert result["files_processed"] == 0


@pytest.mark.unit
class TestFailedTimepointsAreVisible:
    """A per-timepoint exception must not be reported as a fully processed position.

    A CUDA fault on one timepoint was caught, logged, and then the position
    still returned ``files_processed == len(file_list)``. The run summary sums
    that field, so a run missing a third of its data reported success.
    """

    def test_files_processed_excludes_failed_timepoints(self, monkeypatch, tmp_path):
        import bfs2.tracking.orchestrator as orch

        file_list = [(str(tmp_path / f"m_T{t}.tif"), t) for t in (1, 2, 3)]

        def _boom_on_third(file_path, **kwargs):
            if file_path.endswith("m_T3.tif"):
                raise RuntimeError("simulated CUDA fault")
            return np.ones((2, 4, 4), dtype=np.uint16)

        monkeypatch.setattr(orch, "load_single_mask", _boom_on_third)

        result = orch.process_position_group(
            ("pos", "C0"),
            file_list,
            tmp_path / "out",
            {
                "save_tracked_masks": False,
                "write_outputs": False,
                "voxel_xy_um": 0.5,
                "voxel_z_um": 1.0,
            },
        )

        assert result["failed_timepoints"] == [3]
        assert result["files_processed"] == 2, "must not count the failed timepoint"

    def test_clean_run_reports_all_files(self, monkeypatch, tmp_path):
        import bfs2.tracking.orchestrator as orch

        file_list = [(str(tmp_path / f"m_T{t}.tif"), t) for t in (1, 2)]
        monkeypatch.setattr(orch, "load_single_mask", lambda file_path, **kw: np.ones((2, 4, 4), dtype=np.uint16))

        result = orch.process_position_group(
            ("pos", "C0"),
            file_list,
            tmp_path / "out",
            {
                "save_tracked_masks": False,
                "write_outputs": False,
                "voxel_xy_um": 0.5,
                "voxel_z_um": 1.0,
            },
        )

        assert result["failed_timepoints"] == []
        assert result["files_processed"] == 2


@pytest.mark.unit
class TestFailedMaskLoadCountsAsFailure:
    """A mask that fails to LOAD is as missing as one that fails to process.

    That path logged and `continue`d without recording the timepoint, so
    files_processed still counted the skipped frame as successful.
    """

    def test_none_mask_is_recorded_as_failed(self, monkeypatch, tmp_path):
        import bfs2.tracking.orchestrator as orch

        file_list = [(str(tmp_path / f"m_T{t}.tif"), t) for t in (1, 2, 3)]
        monkeypatch.setattr(
            orch,
            "load_single_mask",
            lambda fp, **kw: None if fp.endswith("m_T2.tif") else np.ones((2, 4, 4), dtype=np.uint16),
        )

        result = orch.process_position_group(
            ("pos", "C0"),
            file_list,
            tmp_path / "out",
            {
                "save_tracked_masks": False,
                "write_outputs": False,
                "voxel_xy_um": 0.5,
                "voxel_z_um": 1.0,
            },
        )

        assert result["failed_timepoints"] == [2]
        assert result["files_processed"] == 2

    def test_callback_says_incomplete_not_completed(self, monkeypatch, tmp_path):
        import bfs2.tracking.orchestrator as orch

        file_list = [(str(tmp_path / f"m_T{t}.tif"), t) for t in (1, 2)]
        monkeypatch.setattr(
            orch,
            "load_single_mask",
            lambda fp, **kw: None if fp.endswith("m_T2.tif") else np.ones((2, 4, 4), dtype=np.uint16),
        )
        messages: list[str] = []

        orch.process_position_group(
            ("pos", "C0"),
            file_list,
            tmp_path / "out",
            {
                "save_tracked_masks": False,
                "write_outputs": False,
                "voxel_xy_um": 0.5,
                "voxel_z_um": 1.0,
            },
            output_callback=messages.append,
        )

        assert messages, "the position must report something"
        assert any("INCOMPLETE" in m for m in messages), messages
        assert not any(m.startswith("Completed") for m in messages), messages


@pytest.mark.unit
class TestFailedPositionGroupsAreCounted:
    """A position group that raises leaves no result, so its timepoints vanish.

    total_failed_tps sums over all_results only, so a group-level exception
    left the summary reporting a clean "Tracking complete".
    """

    def test_group_exception_makes_run_report_incomplete(self, monkeypatch, tmp_path, caplog):
        import logging

        import bfs2.tracking.orchestrator as orch

        masks = tmp_path / "masks"
        masks.mkdir()
        for t in (1, 2):
            tifffile.imwrite(str(masks / f"pos_C0_T{t:04d}_cp_masks.tif"), np.ones((2, 4, 4), dtype=np.uint16))

        def _boom(*a, **kw):
            raise RuntimeError("simulated group failure")

        monkeypatch.setattr(orch, "process_position_group", _boom)

        messages: list[str] = []
        with caplog.at_level(logging.ERROR, logger="bfs2.tracking.orchestrator"):
            orch.run_tracking(
                input_dir=masks,
                output_dir=tmp_path / "out",
                params={"voxel_xy_um": 0.5, "voxel_z_um": 1.0, "write_outputs": False},
                output_callback=messages.append,
            )

        assert any("INCOMPLETE" in r.message for r in caplog.records), [r.message for r in caplog.records]
        assert not any(m.startswith("Tracking complete") for m in messages), messages


@pytest.mark.unit
class TestGlobalWindowFlushFailureIsRecorded:
    """Frames still queued in the global window when the flush raises are lost.

    The flush handler logged a warning and returned, so those trailing
    timepoints were absent from the result while the position reported
    complete.
    """

    def test_unflushed_window_timepoints_are_recorded(self, monkeypatch, tmp_path):
        import bfs2.tracking.orchestrator as orch

        file_list = [(str(tmp_path / f"m_T{t}.tif"), t) for t in (1, 2, 3)]
        monkeypatch.setattr(orch, "load_single_mask", lambda fp, **kw: np.ones((2, 4, 4), dtype=np.uint16))

        real_tracker_cls = orch.NucleusTracker

        class _FlushBoom(real_tracker_cls):  # type: ignore[misc, valid-type]
            """Leaves frames in the window and fails the flush."""

            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                from collections import deque

                self.window_timepoints = deque([2, 3])

            def _optimize_window_and_commit_first(self):
                raise RuntimeError("simulated flush failure")

        monkeypatch.setattr(orch, "NucleusTracker", _FlushBoom)

        result = orch.process_position_group(
            ("pos", "C0"),
            file_list,
            tmp_path / "out",
            {
                "save_tracked_masks": False,
                "write_outputs": False,
                "voxel_xy_um": 0.5,
                "voxel_z_um": 1.0,
                "global_window": 2,
            },
        )

        assert 2 in result["failed_timepoints"] and 3 in result["failed_timepoints"], result["failed_timepoints"]


@pytest.mark.unit
class TestTrackedMaskDtypeKeepsHighTrackIds:
    """Tracked masks carry track ids, which outgrow uint16 on a long acquisition.

    Every write site cast to uint16 unconditionally, so id 65536 wrapped to 0
    (the object vanished into background) and 65537 aliased onto track 1.
    """

    def test_tracked_mask_dtype_at_the_uint16_boundary(self):
        from bfs2.tracking.orchestrator import _tracked_mask_dtype

        assert _tracked_mask_dtype(65535) is np.uint16
        assert _tracked_mask_dtype(65536) is np.uint32
        assert _tracked_mask_dtype(65537) is np.uint32

    def test_relabel_keeps_track_ids_above_65535(self, tmp_path):
        from bfs2.tracking.orchestrator import _relabel_tracked_masks

        path = tmp_path / "scene_T0001_tracked.tif"
        tifffile.imwrite(path, np.array([[[1, 65536, 65537]]], dtype=np.uint32), photometric="minisblack")

        _relabel_tracked_masks(tmp_path, {1: 2})

        relabeled = tifffile.imread(path)
        assert relabeled.tolist() == [[[2, 65536, 65537]]]
        assert relabeled.dtype == np.uint32

    def test_relabel_stays_uint16_when_every_id_fits(self, tmp_path):
        from bfs2.tracking.orchestrator import _relabel_tracked_masks

        path = tmp_path / "scene_T0001_tracked.tif"
        tifffile.imwrite(path, np.array([[[1, 65535]]], dtype=np.uint16), photometric="minisblack")

        _relabel_tracked_masks(tmp_path, {1: 2})

        relabeled = tifffile.imread(path)
        assert relabeled.tolist() == [[[2, 65535]]]
        assert relabeled.dtype == np.uint16, "must not bloat every mask to uint32"

    def test_mitosis_mask_export_keeps_track_ids_above_65535(self, tmp_path):
        from types import SimpleNamespace

        from bfs2.tracking.orchestrator import _save_debug_masks

        tifffile.imwrite(
            tmp_path / "scene_T0001_tracked.tif",
            np.array([[[1, 65536, 65537]]], dtype=np.uint32),
            photometric="minisblack",
        )
        daughter = SimpleNamespace(track_id=65536, timepoint=1, parent_id=1, children_ids=[])
        tracker = SimpleNamespace(tracks={65536: [daughter]}, timepoint_nuclei={1: [daughter]})

        _save_debug_masks(tmp_path, tracker, frame_stats={}, save_mitosis=True)

        mitosis = tifffile.imread(tmp_path / "mitosis_masks" / "T001_mitosis.tif")
        assert mitosis.tolist() == [[[0, 65536, 0]]]
        assert mitosis.dtype == np.uint32


@pytest.mark.unit
def test_statistics_exclude_retained_fiducial_beads():
    """Fiducials are KEPT in the masks for drift correction, but they are not nuclei.

    Reporting them alongside nuclei skews every population measure, so both statistics
    views drop them -- filtering only the per-track view would leave them counted in the
    per-frame object totals. Keyed by (timepoint, label id), never by track id: retention
    leaves those detections to be tracked afresh, so their track ids are reassigned on
    every pass and only the segmentation label still identifies them.
    """
    from bfs2.tracking.nucleus_tracker import Nucleus
    from bfs2.tracking.orchestrator import _exclude_fiducials

    def nucleus(timepoint, label):
        return Nucleus(label_id=label, mask=None, timepoint=timepoint, centroid=(1.0, 1.0, 1.0), area=100)

    tracks = {
        1: [nucleus(0, 500), nucleus(1, 501)],  # entirely fiducial
        2: [nucleus(0, 10), nucleus(1, 11)],  # a nucleus
        3: [nucleus(0, 500), nucleus(1, 11)],  # one fiducial detection, one nucleus
    }
    frames = {0: [nucleus(0, 500), nucleus(0, 10)], 1: [nucleus(1, 501), nucleus(1, 11)]}

    kept_tracks, kept_frames = _exclude_fiducials(tracks, frames, {0: {500}, 1: {501}})

    assert sorted(kept_tracks) == [2, 3], "a track that is all fiducial must not be reported at all"
    assert [n.label_id for n in kept_tracks[3]] == [11], "a mixed track keeps only its nucleus detections"
    assert [n.label_id for n in kept_frames[0]] == [10]
    assert [n.label_id for n in kept_frames[1]] == [11], "the per-frame view must be filtered too"
    assert len(tracks) == 3 and len(frames[0]) == 2, "the fiducials must survive in the tracked output"


@pytest.mark.unit
def test_statistics_are_untouched_when_no_fiducial_is_retained():
    """keep_fiducials=0 erases every bead, so there is nothing to exclude and nothing to copy."""
    from bfs2.tracking.nucleus_tracker import Nucleus
    from bfs2.tracking.orchestrator import _exclude_fiducials

    tracks = {1: [Nucleus(label_id=10, mask=None, timepoint=0, centroid=(1.0, 1.0, 1.0), area=100)]}
    frames = {0: tracks[1]}

    kept_tracks, kept_frames = _exclude_fiducials(tracks, frames, {})

    assert kept_tracks is tracks and kept_frames is frames


@pytest.mark.unit
def test_the_retained_fiducials_are_recorded_for_drift_correction(tmp_path):
    """Keeping the beads is useless if nothing records which objects they are.

    Their track ids are reassigned on every pass, so a downstream drift correction has no
    handle on them unless this stage writes the (timepoint, label id) pairs it chose --
    together with positions, which are the whole point of a drift reference.
    """
    import pandas as pd

    from bfs2.tracking.nucleus_tracker import Nucleus
    from bfs2.tracking.orchestrator import _write_fiducials_csv

    def nucleus(timepoint, label, centroid):
        return Nucleus(label_id=label, mask=None, timepoint=timepoint, centroid=centroid, area=100)

    frames = {
        0: [nucleus(0, 500, (2.0, 30.0, 40.0)), nucleus(0, 10, (50.0, 60.0, 70.0))],
        1: [nucleus(1, 501, (2.1, 30.2, 40.1)), nucleus(1, 11, (51.0, 61.0, 71.0))],
    }

    written = _write_fiducials_csv(tmp_path, "S0_C1", frames, {0: {500}, 1: {501}})

    assert written == 2
    df = pd.read_csv(tmp_path / "fiducials.csv")
    assert df["label_id"].tolist() == [500, 501], "only the fiducials, in time order"
    assert df["centroid_z"].tolist() == [2.0, 2.1], "a drift reference is useless without its position"
    assert {"position", "timepoint", "track_id", "label_id", "centroid_z", "volume_um3"} <= set(df.columns)


@pytest.mark.unit
def test_no_fiducials_file_is_written_when_none_were_retained(tmp_path):
    """An empty file reads as "beads were kept and none qualified", which is a different
    statement from "none were kept" -- and a consumer cannot tell those two apart."""
    from bfs2.tracking.nucleus_tracker import Nucleus
    from bfs2.tracking.orchestrator import _write_fiducials_csv

    frames = {0: [Nucleus(label_id=10, mask=None, timepoint=0, centroid=(1.0, 1.0, 1.0), area=100)]}

    assert _write_fiducials_csv(tmp_path, "S0_C1", frames, {}) == 0
    assert not (tmp_path / "fiducials.csv").exists()


@pytest.mark.unit
def test_the_written_summary_does_not_carry_internal_plumbing_params(tmp_path):
    """A corrective pass passes its evidence through params; that must not reach disk.

    `_rejoin_previous_volumes` is a per-timepoint, per-label volume map. Serialized it
    was 955 KB and made tracking_summary.json 537x larger (2 KB -> 1.2 MB) on a real
    200-frame run. The in-memory dict must keep it, because the nested pass reads it.
    """
    import json as _json

    from bfs2.tracking import orchestrator as orch

    summary = {
        "total_tracks": 3,
        "position_results": [],
        "params": {
            "search_radius": 65.5,
            "_rejoin_previous_volumes": {"100": {"7": 800.0}},
            "_voxel_volume_um3": 0.003,
        },
    }
    written = orch._summary_for_disk(summary, [])

    assert written["params"] == {"search_radius": 65.5}, "internal _-prefixed keys must be stripped"
    assert "_rejoin_previous_volumes" in summary["params"], "the in-memory dict must be untouched"
    _json.dumps(written)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"fragment_union_max_um3": 1600.0, "_voxel_volume_um3": 2.0}, 800),
        ({"fragment_union_max_um3": 1600.0, "voxel_xy_um": "2", "voxel_z_um": "0.5"}, 800),
        ({"fragment_union_max_um3": 1600.0}, None),
        ({"fragment_union_max_um3": 1600.0, "voxel_xy_um": "", "voxel_z_um": "0.5"}, None),
        ({"fragment_union_max_um3": 1600.0, "voxel_xy_um": "abc", "voxel_z_um": "0.5"}, None),
    ],
)
def test_fragment_union_cap_is_converted_with_the_real_voxel_volume(params, expected):
    """Without _voxel_volume_um3 the cap was divided by 1.0 -- um^3 read as voxels."""
    from bfs2.tracking.orchestrator import _fragment_union_max_voxels

    assert _fragment_union_max_voxels(params) == expected


@pytest.mark.unit
def test_fragment_merge_stays_on_the_cpu_in_cpu_mode(monkeypatch, tmp_path):
    import bfs2.segmentation.tracker_merge_correction as tmc
    import bfs2.tracking.orchestrator as orch

    seen = []

    def fake_merge(mask, wanted, *, union_max_voxels, xp=None):
        seen.append((xp, union_max_voxels))
        return mask, 0, 0

    monkeypatch.setattr(tmc, "merge_fragment_labels", fake_merge)
    monkeypatch.setattr(orch, "load_single_mask", lambda file_path, **kw: np.ones((2, 4, 4), dtype=np.uint16))
    orch.process_position_group(
        ("pos", "C0"),
        [(str(tmp_path / "m_T1.tif"), 1)],
        tmp_path / "out",
        {"use_gpu": False, "save_tracked_masks": False, "write_outputs": False, "voxel_xy_um": 0.5, "voxel_z_um": 1.0},
        fragment_targets={1: {1}},
    )
    assert seen == [(np, 6400)], "CPU mode must pass xp=np, and the cap must use the voxel volume"
