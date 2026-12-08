"""Skip-if-exists for tracking is decided per position, not for the whole stage.

The Track page and ``bfs batch`` used to skip tracking altogether when ANY ``tracking_data.json``
existed under the output folder. A project with some positions tracked (a run that was stopped, or
positions added later) then tracked none of the others, and a pipeline run went on as if the stage
were complete. ``run_tracking`` itself never read ``skip_existing``. Now a position that already has
its output is left as it is and the rest are tracked.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.api import run_tracking, tracking_skip_status
from bfs2.tracking.file_utils import (
    TRACKED_POSITION_FILES,
    TRACKING_IN_PROGRESS_FILE,
    mark_tracking_finished,
    mark_tracking_started,
    position_is_tracked,
    position_output_dir,
    split_tracked_groups,
)
from bfs2.types import TrackingRequest, TrackingResult

pytestmark = pytest.mark.unit


def _masks(masks_dir: Path, positions: list[str], channel: int = 1, frames: int = 2) -> None:
    """Empty mask files named as segmentation names them, one scene folder per position."""
    for position in positions:
        scene = masks_dir / position
        scene.mkdir(parents=True, exist_ok=True)
        for frame in range(1, frames + 1):
            (scene / f"{position}_C{channel}_T{frame:04d}_cp_masks.tif").touch()


def _mark_tracked(folder: Path, files: tuple[str, ...] = TRACKED_POSITION_FILES) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        (folder / name).write_text("{}", encoding="utf-8")


def _request(masks_dir: Path, output_dir: Path, **kwargs) -> TrackingRequest:
    return TrackingRequest(masks_dir=masks_dir, output_dir=output_dir, search_radius=50.0, use_gpu=False, **kwargs)


def _tracked_by(mock_track) -> list[tuple[str, str]]:
    return sorted(call.kwargs["position_key"] for call in mock_track.call_args_list)


# ---- the folder rule and the completeness rule --------------------------------------------------


@pytest.mark.parametrize(
    "output_name,single_channel,expected",
    [
        ("nuc_tracked", True, "nuc_tracked/plate_S0"),
        ("nuc_tracked", False, "nuc_tracked/plate_S0_C1"),
        ("plate_S0_tracked", True, "plate_S0_tracked"),  # the folder already names its scene
        ("plate_S0_tracked", False, "plate_S0_tracked"),
    ],
)
def test_position_output_dir_names_the_folder_a_position_is_written_to(tmp_path, output_name, single_channel, expected):
    assert position_output_dir(tmp_path / output_name, "plate_S0", "C1", single_channel) == tmp_path / expected


@pytest.mark.parametrize(
    "output_name,single_channel",
    [("nuc_tracked", True), ("nuc_tracked", False), ("plate_S0_tracked", True), ("plate_S0_tracked", False)],
)
def test_the_tracker_writes_where_position_output_dir_says(tmp_path, output_name, single_channel):
    """The skip check must look in the folder the tracker writes to, in every layout."""
    from bfs2.tracking.orchestrator import process_position_group

    result = process_position_group(
        position_key=("plate_S0", "C1"),
        file_list=[],
        output_dir=tmp_path / output_name,
        params={
            "use_gpu": False,
            "write_outputs": False,
            "search_radius": 20.0,
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
            "single_channel": single_channel,
        },
    )
    expected = position_output_dir(tmp_path / output_name, "plate_S0", "C1", single_channel)
    assert Path(result["position_output_dir"]) == expected


def test_a_position_is_tracked_only_with_its_tracks_and_its_label_table(tmp_path):
    assert not position_is_tracked(tmp_path / "missing")
    # The table alone, or tracks without their table: a position cut off while it was saved.
    _mark_tracked(tmp_path / "table_only", ("object_id_to_track_id.csv",))
    assert not position_is_tracked(tmp_path / "table_only")
    cut_off = tmp_path / "cut_off"
    cut_off.mkdir()
    (cut_off / "tracking_data.json").write_text(
        json.dumps({"tracks": {"1": [{"timepoint": 1, "label_id": 1}]}, "next_track_id": 2}), encoding="utf-8"
    )
    assert not position_is_tracked(cut_off)
    _mark_tracked(tmp_path / "done")
    assert position_is_tracked(tmp_path / "done")


def test_a_position_without_tracks_is_tracked_though_it_has_no_label_table(tmp_path):
    """The tracker writes no label table for a position without objects (an empty field of view).

    Asking for the table there would track that position again on every run, and a project that
    holds one would never be skipped as a whole.
    """
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    NucleusTracker(search_radius=20.0).save_tracking_data(str(tmp_path), "empty_S0")  # what the tracker itself writes
    empty = tmp_path / "empty_S0"
    assert (empty / "tracking_data.json").is_file() and not (empty / "object_id_to_track_id.csv").exists()
    assert position_is_tracked(empty)

    for name, text in (("truncated", '{"tracks": {'), ("not_tracks", "[]"), ("no_key", "{}")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "tracking_data.json").write_text(text, encoding="utf-8")
        assert not position_is_tracked(folder), name
    large = tmp_path / "large"
    large.mkdir()
    (large / "tracking_data.json").write_text('{"tracks": {}, "pad": "' + "x" * 5000 + '"}', encoding="utf-8")
    assert not position_is_tracked(large)  # too large to be a file without tracks: not read


def test_a_position_still_marked_in_progress_is_not_tracked(tmp_path):
    """Pass 1 of a corrective run writes both files; only the marker says the position is not finished."""
    folder = tmp_path / "p_S0"
    mark_tracking_started(folder)  # creates the folder
    assert (folder / TRACKING_IN_PROGRESS_FILE).is_file()
    _mark_tracked(folder)
    assert not position_is_tracked(folder)
    mark_tracking_finished(folder)
    assert position_is_tracked(folder)
    mark_tracking_finished(folder)  # nothing to remove is not an error


def test_split_tracked_groups_keeps_the_pending_groups_in_order(tmp_path):
    groups = {(f"p_S{i}", "C1"): [(f"p_S{i}_C1_T0001_cp_masks.tif", 1)] for i in range(4)}
    _mark_tracked(tmp_path / "p_S1")
    _mark_tracked(tmp_path / "p_S3")
    tracked, pending = split_tracked_groups(groups, tmp_path, single_channel=True)
    assert tracked == [("p_S1", "C1"), ("p_S3", "C1")]
    assert list(pending) == [("p_S0", "C1"), ("p_S2", "C1")]
    assert pending[("p_S0", "C1")] is groups[("p_S0", "C1")]


# ---- tracking_skip_status: what a caller asks before it starts a run -----------------------------


def test_status_separates_tracked_positions_from_pending_ones(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1", "p_S2"])
    _mark_tracked(out / "p_S1")
    tracked, pending = tracking_skip_status(masks, out)
    assert tracked == [("p_S1", "C1")]
    assert pending == [("p_S0", "C1"), ("p_S2", "C1")]


def test_status_reads_only_the_channel_and_the_scenes_the_run_would_track(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1", "p_S2"], channel=1)
    _masks(masks, ["p_S0", "p_S1", "p_S2"], channel=0)  # cell masks beside the nuclei masks
    _mark_tracked(out / "p_S0")
    # One channel after the filter, so the folders carry no channel suffix: p_S0, not p_S0_C1.
    assert tracking_skip_status(masks, out, nuclei_channel_index=1) == (
        [("p_S0", "C1")],
        [("p_S1", "C1"), ("p_S2", "C1")],
    )
    # The file list selects S0 and S2: S1 is neither tracked nor pending.
    assert tracking_skip_status(masks, out, nuclei_channel_index=1, selected_scene_keys=["p_S0", "p_S2"]) == (
        [("p_S0", "C1")],
        [("p_S2", "C1")],
    )
    # Without the filter both channels are tracked, each into <position>_<channel>: none of those exist.
    tracked, pending = tracking_skip_status(masks, out)
    assert tracked == [] and len(pending) == 6


def test_status_with_no_masks_to_track_from_reports_the_existing_output(tmp_path):
    """Masks deleted after tracking: existing output is all there is, and it skips the stage as before."""
    out = tmp_path / "tracked" / "nuc_tracked"
    assert tracking_skip_status(tmp_path / "segmented" / "gone", out) == ([], [])
    (out / "p_S0").mkdir(parents=True)
    (out / "p_S0" / "tracking_data.json").write_text("{}", encoding="utf-8")
    assert tracking_skip_status(tmp_path / "segmented" / "gone", out) == ([("p_S0", "")], [])
    # A position that was stopped part-way is not finished output, with or without its masks: it
    # is pending, so the stage is not skipped and the run that follows reports the missing masks.
    mark_tracking_started(out / "p_S1")
    (out / "p_S1" / "tracking_data.json").write_text("{}", encoding="utf-8")
    mark_tracking_started(out / "p_S2")  # stopped before it wrote anything
    assert tracking_skip_status(tmp_path / "segmented" / "gone", out) == (
        [("p_S0", "")],
        [("p_S1", ""), ("p_S2", "")],
    )
    result = run_tracking(_request(tmp_path / "segmented" / "gone", out, skip_existing=True))
    assert not result.success and "Masks directory not found" in result.error_message
    # With a file-list selection only its positions count: an unselected one stopped part-way is
    # not this run's, and several channels' folders (<position>_<channel>) belong to their position.
    assert tracking_skip_status(tmp_path / "segmented" / "gone", out, selected_scene_keys=["p_S0"]) == (
        [("p_S0", "")],
        [],
    )
    _tracked_two_channels = out / "p_S3_C1"
    _tracked_two_channels.mkdir()
    (_tracked_two_channels / "tracking_data.json").write_text("{}", encoding="utf-8")
    assert tracking_skip_status(tmp_path / "segmented" / "gone", out, selected_scene_keys=["p_S3", "p_S2"]) == (
        [("p_S3_C1", "")],
        [("p_S2", "")],
    )


def test_status_with_no_masks_counts_an_output_folder_that_names_its_scene(tmp_path):
    """``tracked/p_S0_tracked`` is itself the position's folder (``position_output_dir``), whatever is selected."""
    out = tmp_path / "tracked" / "p_S0_tracked"
    out.mkdir(parents=True)
    (out / "tracking_data.json").write_text("{}", encoding="utf-8")
    gone = tmp_path / "segmented" / "gone"
    assert tracking_skip_status(gone, out, selected_scene_keys=["p_S0"]) == ([("p_S0_tracked", "")], [])
    mark_tracking_started(out)
    assert tracking_skip_status(gone, out, selected_scene_keys=["p_S0"]) == ([], [("p_S0_tracked", "")])


def test_status_for_a_selection_that_matches_no_masks_reports_nothing(tmp_path):
    """Other positions' output says nothing about the selected ones: no skip, and run_tracking reports the mismatch."""
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0"])
    _mark_tracked(out / "p_S0")
    assert tracking_skip_status(masks, out, selected_scene_keys=["other_S9"]) == ([], [])
    result = run_tracking(_request(masks, out, skip_existing=True, selected_scene_keys=["other_S9"]))
    assert not result.success and "No mask files match the filelist 'selected' scene set" in result.error_message


# ---- run_tracking ------------------------------------------------------------------------------


def test_run_tracking_tracks_only_the_positions_without_output(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1", "p_S2"])
    _mark_tracked(out / "p_S1")
    said: list[str] = []
    with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
        mock_track.return_value = {"stats": {"total_tracks": 7}}
        result = run_tracking(_request(masks, out, skip_existing=True), output_callback=said.append)
    assert result.success, result.error_message
    assert _tracked_by(mock_track) == [("p_S0", "C1"), ("p_S2", "C1")]
    assert result.num_tracks == 14
    assert result.summary_metrics["groups_processed"] == 2
    assert result.summary_metrics["groups_skipped"] == 1
    assert any("1 position(s) already have tracking output" in line for line in said)
    assert (out / "p_S1" / "tracking_data.json").read_text(encoding="utf-8") == "{}"  # left as it was


def test_run_tracking_agrees_with_the_status_a_caller_reads_first(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1", "p_S2", "p_S3"])
    _mark_tracked(out / "p_S0")
    _mark_tracked(out / "p_S3")
    _tracked, pending = tracking_skip_status(masks, out, nuclei_channel_index=1, selected_scene_keys=["p_S0", "p_S1"])
    with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
        mock_track.return_value = {"stats": {"total_tracks": 1}}
        request = _request(masks, out, skip_existing=True, nuclei_channel_index=1, selected_scene_keys=["p_S0", "p_S1"])
        assert run_tracking(request).success
    assert _tracked_by(mock_track) == sorted(pending) == [("p_S1", "C1")]


def test_run_tracking_with_every_position_tracked_tracks_nothing_and_succeeds(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1"])
    _mark_tracked(out / "p_S0")
    _mark_tracked(out / "p_S1")
    ticks: list[tuple] = []
    with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
        result = run_tracking(_request(masks, out, skip_existing=True), progress_callback=lambda *a: ticks.append(a))
    assert isinstance(result, TrackingResult) and result.success, result.error_message
    mock_track.assert_not_called()
    assert result.num_tracks == 0
    assert result.summary_metrics["groups_processed"] == 0
    assert result.summary_metrics["groups_skipped"] == 2
    assert not [tick for tick in ticks if tick[2] == 0]  # no progress tick over zero groups


def test_skipping_a_channel_does_not_rename_the_folders_of_the_other(tmp_path):
    """Two channels write to <position>_<channel>. With one of them skipped the other must still do so."""
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0"], channel=1)
    _masks(masks, ["p_S0"], channel=2)
    _mark_tracked(out / "p_S0_C2")
    with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
        mock_track.return_value = {"stats": {"total_tracks": 1}}
        assert run_tracking(_request(masks, out, skip_existing=True)).success
    assert _tracked_by(mock_track) == [("p_S0", "C1")]
    assert mock_track.call_args.kwargs["params"]["single_channel"] is False


def test_without_skip_if_exists_every_position_is_tracked_as_before(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1"])
    _mark_tracked(out / "p_S0")
    with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
        mock_track.return_value = {"stats": {"total_tracks": 3}}
        result = run_tracking(_request(masks, out))
    assert result.success, result.error_message
    assert _tracked_by(mock_track) == [("p_S0", "C1"), ("p_S1", "C1")]
    assert "groups_skipped" not in result.summary_metrics  # a run without skips records what it always did


# ---- a position stopped part-way ---------------------------------------------------------------


def _writes_its_files(
    out: Path,
    seen: list,
    fail: tuple[str, ...] = (),
    failed_timepoints: tuple[str, ...] = (),
    unsaved: tuple[str, ...] = (),
):
    """A stand-in for the tracker: records whether the marker stood while it ran, and writes its two files."""

    def _track(*, position_key, **_kwargs):
        position = position_key[0]
        seen.append((position, (out / position / TRACKING_IN_PROGRESS_FILE).is_file()))
        _mark_tracked(out / position)  # as pass 1 of a corrective run does, before the position is finished
        if position in fail:
            raise RuntimeError("stopped in the second pass")
        return {
            "stats": {"total_tracks": 5},
            "failed_timepoints": [3] if position in failed_timepoints else [],
            "tracking_data_error": "No space left on device" if position in unsaved else None,
        }

    return _track


def test_run_tracking_marks_a_position_while_it_tracks_it_and_clears_the_mark_when_it_finishes(tmp_path):
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1"])
    seen: list = []
    with patch("bfs2.tracking.orchestrator.process_position_group", side_effect=_writes_its_files(out, seen)):
        assert run_tracking(_request(masks, out)).success
    assert sorted(seen) == [("p_S0", True), ("p_S1", True)]  # the marker stood during each position
    for position in ("p_S0", "p_S1"):
        assert sorted(f.name for f in (out / position).iterdir()) == sorted(
            TRACKED_POSITION_FILES
        )  # no file left behind
        assert position_is_tracked(out / position)


def test_a_position_that_stopped_part_way_keeps_its_mark_and_is_tracked_again(tmp_path):
    """Its files from the first pass are there; without the marker the next run would skip it for good."""
    masks, out = tmp_path / "segmented" / "nuc", tmp_path / "tracked" / "nuc_tracked"
    _masks(masks, ["p_S0", "p_S1", "p_S2", "p_S3"])
    seen: list = []
    stand_in = _writes_its_files(out, seen, fail=("p_S1",), failed_timepoints=("p_S2",), unsaved=("p_S3",))
    with patch("bfs2.tracking.orchestrator.process_position_group", side_effect=stand_in):
        first = run_tracking(_request(masks, out))
    # The one that raised and the one that could not save its tracks fail the run; the tracker only
    # warns about a failed save, so without this the run would report success with nothing saved.
    assert not first.success and "2/4 tracking groups failed" in first.error_message
    assert "p_S3/C1: its tracks could not be saved: No space left on device" in first.error_message
    assert position_is_tracked(out / "p_S0")
    stopped = ("p_S1", "p_S2", "p_S3")  # one raised, one has failed timepoints, one could not save its tracks
    for position in stopped:
        assert all((out / position / name).is_file() for name in TRACKED_POSITION_FILES)
        assert (out / position / TRACKING_IN_PROGRESS_FILE).is_file()
        assert not position_is_tracked(out / position)
    assert tracking_skip_status(masks, out) == ([("p_S0", "C1")], [(position, "C1") for position in stopped])

    with patch("bfs2.tracking.orchestrator.process_position_group", side_effect=_writes_its_files(out, [])) as again:
        second = run_tracking(_request(masks, out, skip_existing=True))
    assert second.success, second.error_message
    assert _tracked_by(again) == [(position, "C1") for position in stopped]
    assert all(position_is_tracked(out / position) for position in ("p_S0", *stopped))


def test_the_tracker_reports_a_failed_save_of_its_tracks(tmp_path, monkeypatch):
    """The save is allowed to fail with a warning; the result must say so, or the marker would be cleared."""
    from bfs2.tracking import orchestrator

    def _run() -> dict:
        return orchestrator.process_position_group(
            position_key=("plate_S0", "C1"),
            file_list=[],
            output_dir=tmp_path / "nuc_tracked",
            params={"use_gpu": False, "search_radius": 20.0, "voxel_xy_um": "0.16", "voxel_z_um": "0.5"},
        )

    assert _run()["tracking_data_error"] is None
    assert position_is_tracked(tmp_path / "nuc_tracked" / "plate_S0_C1")  # no tracks, saved

    def _disk_full(self, *_args, **_kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(orchestrator.NucleusTracker, "save_tracking_data", _disk_full)
    assert _run()["tracking_data_error"] == "No space left on device"
