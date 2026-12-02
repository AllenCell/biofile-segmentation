"""The Claude assistant's state and tools: proposals, validation, trial datasets, jobs and outputs."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp")
tifffile = pytest.importorskip("tifffile")

from bfs2.config.param_resolution import PARAM_DEPENDENCIES
from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import (
    JOB_STAGES,
    AssistantTools,
    ParamChange,
    coerce_param_value,
    listed_options,
    param_kind,
)
from bfs2.ui.streamlit_app import background_jobs, stage_jobs
from tests.test_ui.conftest import JOB_WAIT_SECONDS

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_host_probes")]


@pytest.fixture
def project(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    yield tmp_path, csv
    with background_jobs._registry_lock:
        for key in [k for k in background_jobs._registry if k.endswith(str(tmp_path.resolve()))]:
            del background_jobs._registry[key]


@pytest.fixture
def tools(project):
    root, csv = project
    session = AssistantSession(root, csv)
    session.set_auto_apply(False)  # proposals stay pending; test_auto_apply_* switch it on
    return AssistantTools(session, request_id=lambda: "req1")


def _change(name, value, reason="Because.", evidence="bfs_inspect_data: field"):
    return ParamChange(name=name, value=value, reason=reason, evidence=evidence)


def _wait(job, seconds=JOB_WAIT_SECONDS):
    deadline = time.monotonic() + seconds
    while job.is_active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not job.is_active, f"{job.stage} job still {job.status} after {seconds}s: {job.current}"


def _finished(report):
    """A tool's report once its job has finished; a job still running fails here, not on a missing key."""
    assert report.get("status") not in (None, "running"), report
    return report


# ---------------------------------------------------------------- validation
def test_param_kind_reads_the_registry_default():
    assert [param_kind(v) for v in ("True", "false", "30", "0.5", "sum", "")] == [
        "bool",
        "bool",
        "int",
        "float",
        "str",
        "str",
    ]


def test_coerce_param_value_keeps_the_registry_bool_casing_and_rejects_bad_types():
    assert coerce_param_value("seg_skip_if_exists", "yes")[0] in ("True", "true")
    assert coerce_param_value("voxel_xy_um", 0.1625) == ("0.1625", None)
    with pytest.raises(ValueError, match="Unknown parameter"):
        coerce_param_value("not_a_param", 1)
    with pytest.raises(ValueError, match="true/false"):
        coerce_param_value("seg_skip_if_exists", "maybe")


def test_whole_number_defaults_accept_decimals_with_a_note_and_lists():
    # seg_flow_smooth_radius defaults to "0" but is read as a float: refusing 1.5 would block Claude.
    value, note = coerce_param_value("seg_flow_smooth_radius", 1.5)
    assert value == "1.5" and "whole number" in note
    assert coerce_param_value("seg_flow_smooth_radius", 7.0) == ("7", None)
    assert coerce_param_value("cp_texture_scales", "3,5") == ("3,5", None)
    with pytest.raises(ValueError, match="takes a number"):
        coerce_param_value("seg_flow_smooth_radius", "seven")


def test_coerce_param_value_checks_float_settings():
    name = next(k for k, row in tools_mod._REGISTRY.items() if param_kind(row["Value"]) == "float")
    with pytest.raises(ValueError, match="takes a number"):
        coerce_param_value(name, "big")


def test_calibration_and_channel_settings_must_be_numbers():
    for bad in ("abc", "-1", "0"):
        with pytest.raises(ValueError, match="positive number"):
            coerce_param_value("voxel_z_um", bad)
    with pytest.raises(ValueError, match="positive number"):
        coerce_param_value("anisotropy_ratio", "-1")
    assert coerce_param_value("voxel_z_um", "") == ("", None)
    assert coerce_param_value("nuclei_channel_index", 1.0) == ("1", None)
    with pytest.raises(ValueError, match="0 or more"):
        coerce_param_value("nuclei_channel_index", "-1")


def test_listed_choices_are_enforced_in_both_notations(monkeypatch):
    assert coerce_param_value("seg_nuclei_method", "2d_stitched") == ("2d_stitched", None)
    with pytest.raises(ValueError, match="one of 2d_stitched, 3d_flows"):
        coerce_param_value("seg_nuclei_method", "3dflows")
    monkeypatch.setitem(
        tools_mod._REGISTRY,
        "demo_mode",
        {"Parameter": "demo_mode", "Value": "sum", "Stage": "segment", "Description": "Merge: sum | max | mean"},
    )
    assert coerce_param_value("demo_mode", "max") == ("max", None)
    with pytest.raises(ValueError, match="one of sum, max, mean"):
        coerce_param_value("demo_mode", "median")
    # Prose after a colon is not a list of choices, and a list without the default is not trusted.
    assert listed_options("Z/XY anisotropy ratio", "") == []
    assert listed_options("Layers: Folder, Position", "x") == []


# ---------------------------------------------------------------- proposals
def test_propose_records_pending_changes_without_touching_the_csv(tools):
    before = load_params_csv(tools.session.params_csv)
    out = tools.bfs_propose_params([_change("voxel_xy_um", 0.1625), _change("voxel_z_um", "0.5")])
    assert out["ok"] and out["status"].startswith("awaiting")
    assert load_params_csv(tools.session.params_csv) == before
    pending = tools.session.pending_proposals()
    assert [(p.name, p.value, p.request_id) for p in pending] == [
        ("voxel_xy_um", "0.1625", "req1"),
        ("voxel_z_um", "0.5", "req1"),
        # Derived as Load Data derives it, and reported so the user sees it.
        ("anisotropy_ratio", str(0.5 / 0.1625), "req1"),
    ]
    assert [d["name"] for d in out["derived"]] == ["anisotropy_ratio"]


def test_propose_is_all_or_nothing_and_names_every_problem(tools):
    out = tools.bfs_propose_params(
        [_change("voxel_xy_um", 0.2), _change("nope", 1), _change("voxel_z_um", 1, evidence=" ")]
    )
    assert not out["ok"]
    assert "nope" in out["error"] and "reason and evidence" in out["error"]
    assert tools.session.pending_proposals() == []
    assert not tools.bfs_propose_params([])["ok"]


def test_a_newer_proposal_supersedes_the_pending_one(tools):
    tools.bfs_propose_params([_change("voxel_xy_um", 0.2)])
    tools.bfs_propose_params([_change("voxel_xy_um", 0.3)])
    assert [p.value for p in tools.session.pending_proposals()] == ["0.3"]


def test_auto_apply_writes_the_csv_and_logs_the_evidence(tools):
    session = tools.session
    session.set_auto_apply(True)
    out = tools.bfs_propose_params([_change("voxel_xy_um", 0.1625)])
    assert out["status"] == "applied"
    assert load_params_csv(session.params_csv)["voxel_xy_um"] == "0.1625"
    assert session.pending_proposals() == [] and session.params_revision == 1
    record = json.loads((session.state_dir / "changes.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (
        record["name"] == "voxel_xy_um"
        and record["by"] == "auto-apply"
        and record["evidence"].startswith("bfs_inspect_data")
    )


def test_user_decisions_are_logged_and_cleared(tools):
    tools.bfs_propose_params([_change("voxel_xy_um", 0.2), _change("voxel_z_um", 0.5)])
    first, second, _derived_ratio = tools.session.pending_proposals()
    assert [p.name for p in tools.session.take_proposals([first.id], "rejected")] == ["voxel_xy_um"]
    assert [p.id for p in tools.session.pending_proposals()] == [second.id, _derived_ratio.id]
    assert tools.session.take_proposals(["missing"], "applied") == []
    assert '"status": "rejected"' in (tools.session.state_dir / "changes.jsonl").read_text(encoding="utf-8")


# ---------------------------------------------------------------- session
def test_session_state_survives_a_restart_and_marks_interrupted_requests_failed(project):
    root, csv = project
    session = AssistantSession(root, csv)
    session.set_auto_apply(False)
    session.set_choices(model="sonnet", effort="high")
    done = session.submit_request("first", model=None, effort=None)
    session.claim_next_request()
    session.answer_request(done["id"], "answer")
    session.submit_request("second", model=None, effort=None)
    session.claim_next_request()
    session.remember_claude_session("abc")
    session.propose(
        [{"name": "voxel_xy_um", "stage": "metadata", "value": "0.2", "reason": "r", "evidence": "e"}], request_id=None
    )

    reborn = AssistantSession(root, csv)
    statuses = [r["status"] for r in reborn.snapshot()["requests"]]
    assert statuses == ["answered", "failed"]
    assert "stopped before Claude finished" in reborn.snapshot()["requests"][-1]["error"]
    assert (reborn.claude_session_id, reborn.model, reborn.effort) == ("abc", "sonnet", "high")
    assert [p.name for p in reborn.pending_proposals()] == ["voxel_xy_um"]
    reborn.new_conversation()
    assert reborn.claude_session_id is None


def test_submit_request_validates_and_limits_the_queue(project):
    session = AssistantSession(*project)
    with pytest.raises(ValueError, match="Type a question"):
        session.submit_request("  ", model=None, effort=None)
    with pytest.raises(ValueError, match="under 4000"):
        session.submit_request("x" * 4001, model=None, effort=None)
    for i in range(10):
        session.submit_request(f"q{i}", model=None, effort=None)
    with pytest.raises(ValueError, match="already waiting"):
        session.submit_request("one more", model=None, effort=None)
    assert session.busy()


def test_notes_and_navigation(project):
    session = AssistantSession(*project)
    request = session.submit_request("q", model=None, effort=None)
    for i in range(70):
        session.note_request(request["id"], f"note {i}")
    session.note_request("unknown", "ignored")
    assert session.snapshot()["requests"][0]["notes"][-1] == "note 69"
    assert len(session.snapshot()["requests"][0]["notes"]) == 60
    session.fail_request("unknown", "ignored")
    session.request_navigation("segmentation")
    assert session.take_navigation() == "segmentation" and session.take_navigation() is None


def test_finished_history_is_capped(project):
    session = AssistantSession(*project)
    for i in range(35):
        request = session.submit_request(f"q{i}", model=None, effort=None)
        session.claim_next_request()
        session.answer_request(request["id"], "a")
    assert len(session.snapshot()["requests"]) <= 31


# ---------------------------------------------------------------- inspect and look up
def test_status_reports_input_outputs_and_jobs(tools):
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2", "nuclei_channel_index": "1"})
    (tools.project_root / "preprocessed").mkdir()
    tifffile.imwrite(tools.project_root / "preprocessed" / "a.tif", np.zeros((2, 2), np.uint8))
    out = tools.bfs_status()
    assert out["ok"] and out["input"]["raw"] == "D:/data/a.nd2" and out["input"]["nuclei_channel_index"] == "1"
    assert "preprocessing" in out["stages_with_outputs"]
    assert "segment" in out["pipeline_stages_enabled"]
    assert "file_list" not in out, "a single-path project reads no file list"


def _use_file_list(tools, source):
    update_params_in_csv(tools.session.params_csv, {"input_mode": "CSV File of Paths", "file_list_csv": str(source)})


def test_status_shows_the_scenes_and_timepoints_the_file_list_runs_and_the_lists_beside_it(tools):
    # The shape `bfs recipes prepare` writes: a one-row test list beside the full list.
    lists = tools.project_root / "paths_csv"
    lists.mkdir()
    (lists / "file_list.csv").write_text(
        "path,selected,tp_start,tp_end,scene\ns3://bucket/plate/x.nd2,True,1,30,0\n", encoding="utf-8"
    )
    full = "".join(f"s3://bucket/plate/x.nd2,True,,,{i}\n" for i in range(25))
    (lists / "file_list_full.csv").write_text("path,selected,tp_start,tp_end,scene\n" + full, encoding="utf-8")
    (lists / "notes.csv").write_text("a,b\n1,2\n", encoding="utf-8")  # no path column: not a file list
    _use_file_list(tools, lists / "file_list.csv")
    summary = tools.bfs_status()["file_list"]
    assert summary["rows"] == 1 and summary["selected"] == 1
    assert summary["first_selected_rows"] == [{"file": "x.nd2", "scene": "0", "tp_start": "1", "tp_end": "30"}]
    assert summary["other_lists"] == [{"name": "file_list_full.csv", "rows": 25}]


def test_status_shows_only_selected_rows_capped_and_reads_scene_index(tools):
    rows = "".join(f"D:\\data\\plate\\well{i}.czi,{i > 0},{i}\n" for i in range(23))
    source = tools.project_root / "files.csv"
    source.write_text("path,selected,scene_index\n" + rows, encoding="utf-8")
    _use_file_list(tools, source)
    summary = tools.bfs_status()["file_list"]
    assert summary["rows"] == 23 and summary["selected"] == 22
    shown = summary["first_selected_rows"]
    assert len(shown) == 10
    assert shown[0] == {"file": "well1.czi", "scene": "1", "tp_start": "", "tp_end": ""}, "blank = every timepoint"
    assert summary["other_lists"] == []


def test_status_reports_an_unreadable_file_list_instead_of_failing(tools):
    _use_file_list(tools, tools.project_root / "paths_csv" / "missing.csv")
    out = tools.bfs_status()
    assert out["ok"] and "missing.csv" in out["file_list"]["error"]
    (tools.project_root / "bad.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    _use_file_list(tools, tools.project_root / "bad.csv")
    assert "path column" in tools.bfs_status()["file_list"]["error"]


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root ignores them")
def test_status_reports_a_file_list_behind_an_untraversable_folder_instead_of_failing(tools):
    locked = tools.project_root / "locked"
    locked.mkdir()
    (locked / "file_list.csv").write_text("path\nx.nd2\n", encoding="utf-8")
    _use_file_list(tools, locked / "file_list.csv")
    # Path.is_file() raises PermissionError under a folder it may not traverse (3.13; 3.14 returns False).
    locked.chmod(0)
    try:
        out = tools.bfs_status()
    finally:
        locked.chmod(0o700)
    assert out["ok"] and str(locked / "file_list.csv") in out["file_list"]["error"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX-only")
def test_status_skips_a_named_pipe_beside_the_file_list_instead_of_blocking_on_it(tools):
    lists = tools.project_root / "paths_csv"
    lists.mkdir()
    (lists / "file_list.csv").write_text("path\nx.nd2\n", encoding="utf-8")
    pipe = lists / "pipe.csv"
    os.mkfifo(pipe)  # opening it to read blocks until something opens it to write
    out: list[dict] = []
    reader = threading.Thread(
        target=lambda: out.append(tools_mod.file_list_summary(str(lists / "file_list.csv"))), daemon=True
    )
    reader.start()
    reader.join(10)
    if reader.is_alive():
        with contextlib.suppress(OSError):  # release the blocked open so the thread can end
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        pytest.fail("file_list_summary blocked opening a named pipe beside the file list")
    assert out[0]["other_lists"] == []


def test_status_counts_a_sibling_list_in_records_as_the_active_list_is_counted(tools):
    lists = tools.project_root / "paths_csv"
    lists.mkdir()
    (lists / "file_list.csv").write_text("path\nx.nd2\n", encoding="utf-8")
    full = lists / "file_list_full.csv"
    full.write_text('path,note\nx.nd2,"two\nlines"\n   \n,\n', encoding="utf-8")
    _use_file_list(tools, lists / "file_list.csv")
    rows = len(pd.read_csv(full, dtype=str, keep_default_na=False))
    assert rows == 2, "a quoted newline ends no record and a blank line is no row; an all-empty one is"
    assert tools.bfs_status()["file_list"]["other_lists"] == [{"name": "file_list_full.csv", "rows": rows}]


def test_status_does_not_list_the_active_file_list_again_under_another_name(tools):
    lists = tools.project_root / "paths_csv"
    lists.mkdir()
    (lists / "file_list.csv").write_text("path\nx.nd2\n", encoding="utf-8")
    # A second name for the same file, as a differently cased spelling is on a case-insensitive volume.
    (lists / "alias.csv").hardlink_to(lists / "file_list.csv")
    _use_file_list(tools, lists / "file_list.csv")
    assert tools.bfs_status()["file_list"]["other_lists"] == []


def test_status_previews_the_column_the_run_reads_when_a_list_names_file_path_and_File_Path(tools):
    source = tools.project_root / "files.csv"
    source.write_text("file_path,File Path\nD:/a.nd2,D:/b.nd2\n", encoding="utf-8")
    _use_file_list(tools, source)
    # The run renames 'File Path' to 'path', and `bfs batch` reads 'path' before 'file_path'.
    assert pd.read_csv(tools._dataset_csv(name="t"), dtype=str)["path"][0] == "D:/b.nd2"
    assert tools.bfs_status()["file_list"]["first_selected_rows"][0]["file"] == "b.nd2"
    assert tools._first_input() == "D:/b.nd2"


def test_status_previews_a_url_by_its_file_name_never_its_query(tools):
    source = tools.project_root / "files.csv"
    urls = [
        "https://host/bucket/x.nd2?X-Amz-Signature=secret#part",
        " https://host/bucket/y.nd2?X-Amz-Signature=secret",  # a stray space before the scheme
        "https://[host/bucket/z.nd2?X-Amz-Signature=secret",  # urlsplit raises on the unmatched '['
        "/data/sample.nd2 ",  # a local name keeps its spaces: they can name a different file
    ]
    source.write_text("path\n" + "\n".join(urls) + "\n", encoding="utf-8")
    _use_file_list(tools, source)
    out = tools.bfs_status()
    assert out["ok"], out
    files = [row["file"] for row in out["file_list"]["first_selected_rows"]]
    assert files == ["x.nd2", "y.nd2", "z.nd2", "sample.nd2 "]
    assert "secret" not in json.dumps(out["file_list"])


def test_status_never_previews_a_urls_credentials_even_when_it_has_no_path(tools):
    source = tools.project_root / "files.csv"
    urls = [
        "https://user:password@example.com?signature=secret",
        "https://user:password@example.com/",
        "https://user:password@example.com#secret",
        "https://user:password@[example.com",  # urlsplit raises on the unmatched '['
        "https://user:password@example.com/bucket/w.nd2",
    ]
    source.write_text("path\n" + "\n".join(urls) + "\n", encoding="utf-8")
    _use_file_list(tools, source)
    out = tools.bfs_status()
    assert out["ok"], out
    files = [row["file"] for row in out["file_list"]["first_selected_rows"]]
    assert files == ["", "", "", "", "w.nd2"], "a URL with no path names no file"
    preview = json.dumps(out["file_list"])
    assert "password" not in preview and "secret" not in preview and "example.com" not in preview


def test_list_params_filters_and_reports_the_owning_page(tools):
    assert "segment" in tools.bfs_list_params()["stages"]
    rows = tools.bfs_list_params(names=["voxel_xy_um"])["params"]
    assert rows == [
        {
            "name": "voxel_xy_um",
            "stage": "metadata",
            "page": "load_data",
            "current": rows[0]["current"],
            "default": "",
            "type": "text",
            "description": "XY pixel size in micrometers",
            "depends": PARAM_DEPENDENCIES["voxel_xy_um"],
        }
    ]
    found = tools.bfs_list_params(stage="track", query="search radius", limit=2)
    assert found["params"] and all(r["page"] == "tracking" for r in found["params"])
    assert len(found["params"]) <= 2


def test_inspect_data_reports_metadata_and_the_anisotropy_it_computed(tools, monkeypatch, tmp_path):
    from bfs2.io import metadata_extractor

    image = tmp_path / "a.tif"
    tifffile.imwrite(image, np.zeros((3, 4, 4), np.uint16))
    meta = metadata_extractor.ImageMetadata(
        voxel_size_x_um=0.2,
        voxel_size_y_um=0.2,
        voxel_size_z_um=1.0,
        shape=(3, 4, 4),
        dims="ZYX",
        n_timepoints=1,
        n_channels=1,
        n_scenes=1,
        channel_names=["H2B"],
        scene_names=[],
        file_type="tiff",
    )
    monkeypatch.setattr(metadata_extractor, "extract_metadata", lambda path, scene=None: meta)
    out = tools.bfs_inspect_data(str(image))
    assert out["ok"] and out["channel_names"] == ["H2B"] and out["anisotropy_ratio_z_over_xy"] == 5.0
    listed = tools.bfs_inspect_data(str(tmp_path))
    assert listed["directory_file_count"] == 1
    assert not tools.bfs_inspect_data()["ok"]  # no path and no project input
    empty = tmp_path / "empty"
    empty.mkdir()
    assert tools.bfs_inspect_data(str(empty))["supported_files"] == []


def test_inspect_data_without_a_z_step_still_reports_the_rest(tools, monkeypatch, tmp_path):
    from bfs2.io import metadata_extractor

    image = tmp_path / "flat.tif"
    tifffile.imwrite(image, np.zeros((4, 4), np.uint16))
    meta = metadata_extractor.ImageMetadata(
        voxel_size_x_um=0.2,
        voxel_size_y_um=0.2,
        voxel_size_z_um=None,
        shape=(4, 4),
        dims="YX",
        n_timepoints=1,
        n_channels=1,
        n_scenes=1,
        channel_names=["H2B"],
        scene_names=[],
        file_type="tiff",
    )
    monkeypatch.setattr(metadata_extractor, "extract_metadata", lambda path, scene=None: meta)
    out = tools.bfs_inspect_data(str(image))
    assert out["ok"] and out["channel_names"] == ["H2B"]
    assert "anisotropy_ratio_z_over_xy" not in out


def test_make_file_list_writes_a_selectable_csv(tools, tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    for name in ("b.tif", "a.tif", "notes.txt"):
        (folder / name).write_bytes(b"x")
    out = tools.bfs_make_file_list(directory=str(folder), name="plate 1")
    frame = pd.read_csv(out["file_list_csv"])
    assert Path(out["file_list_csv"]).name == "plate_1.csv"
    assert [Path(p).name for p in frame["path"]] == ["a.tif", "b.tif"] and frame["selected"].all()
    assert not tools.bfs_make_file_list(paths=[str(folder / "missing.tif")])["ok"]
    assert not tools.bfs_make_file_list()["ok"]
    remote = ["s3://bucket/plate/a.nd2", "https://s3.us-west-2.amazonaws.com/bucket/b.nd2"]
    urls = tools.bfs_make_file_list(paths=remote, name="remote")
    assert urls["ok"] and list(pd.read_csv(urls["file_list_csv"])["path"]) == remote, "checked when BFS2 reads them"


def test_focus_page_queues_navigation(tools):
    assert tools.bfs_focus_page("segmentation")["ok"]
    assert tools.session.take_navigation() == "segmentation"


def _tab_that_answers(session, status, detail=""):
    """A BFS tab on another thread: takes the press as ``consume_assistant_updates`` does, then reports."""
    import threading

    taken = {}

    def run():
        while (press := session.take_press()) is None:
            time.sleep(0.01)
        taken.update(press)
        session.finish_press(press["id"], status, detail)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return taken, thread


def test_press_button_waits_for_the_tab_and_reports_the_click(tools):
    taken, thread = _tab_that_answers(tools.session, "pressed")
    result = tools.bfs_press_button("load_preview", scene=1)
    thread.join(5)
    assert result["ok"] and result["status"] == "pressed" and result["page"] == "load_data"
    assert taken["key"] == "load_preview_btn" and taken["scene"] == 1
    assert tools.session.take_navigation() == "load_data", "the watcher reruns the tab on a pending page"


def test_press_button_passes_on_a_button_the_page_did_not_draw(tools):
    _taken, thread = _tab_that_answers(tools.session, "not_shown", "no channel selected")
    result = tools.bfs_press_button("crop_all_files")
    thread.join(5)
    assert not result["ok"] and result["status"] == "not_shown" and result["detail"] == "no channel selected"


def test_press_button_without_a_bfs_tab_says_so_and_withdraws_the_click(tools, monkeypatch):
    monkeypatch.setattr(tools_mod, "PRESS_WAIT_SECONDS", 0.1)
    result = tools.bfs_press_button("load_preview")
    assert result["status"] == "no_tab" and not result["ok"]
    assert tools.session.take_press() is None, "a tab opened later must not click on its own"


def test_press_button_rejects_a_scene_it_cannot_use(tools):
    assert "load_preview only" in tools.bfs_press_button("calculate_crop", scene=1)["error"]
    assert "negative" in tools.bfs_press_button("load_preview", scene=-1)["error"]
    assert "Unknown button" in tools.bfs_press_button("save_everything")["error"]  # type: ignore[arg-type]
    assert tools.session.take_press() is None


def test_a_newer_press_replaces_one_no_tab_took(project):
    session = AssistantSession(*project)
    first = session.request_press("load_data", "load_preview_btn")
    second = session.request_press("load_data", "calc_crop_btn")
    assert session.press_result(first)["status"] == "replaced"
    assert not session.withdraw_press(first), "withdrawing an old press leaves the newer one queued"
    assert session.take_press()["id"] == second and session.take_press() is None
    assert session.finish_press(second, "pressed") and not session.finish_press(second, "not_shown")
    assert session.press_result(second)["status"] == "pressed", "the first outcome wins"


def test_press_button_timing_out_on_a_tab_that_took_it_settles_it(tools, monkeypatch):
    """The tab took the press but never drew the button: its late click must lose to the timeout."""
    import threading

    monkeypatch.setattr(tools_mod, "PRESS_WAIT_SECONDS", 0.3)
    taken = {}

    def tab_that_never_draws():
        while (press := tools.session.take_press()) is None:
            time.sleep(0.01)
        taken.update(press)

    thread = threading.Thread(target=tab_that_never_draws, daemon=True)
    thread.start()
    result = tools.bfs_press_button("load_preview")
    thread.join(5)
    assert result["status"] == "not_shown" and "did not draw" in result["detail"]
    assert not tools.session.finish_press(taken["id"], "pressed"), "a late click is refused"


def test_dataset_csv_single_path_with_trial_subset(tools):
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2", "input_mode": "Single Path"})
    frame = pd.read_csv(tools._dataset_csv(name="t", timepoints="2-3", scene="1"), dtype=str)
    assert frame.to_dict("records") == [{"path": "D:/data/a.nd2", "tp_start": "2", "tp_end": "3", "scene": "1"}]
    with pytest.raises(ValueError, match="timepoints must look like"):
        tools._dataset_csv(name="t", timepoints="first")


def test_dataset_csv_file_list_keeps_selected_rows_only(tools, tmp_path):
    listing = tmp_path / "list.csv"
    pd.DataFrame({"File Path": ["a.nd2", "b.nd2", "c.nd2"], "selected": ["TRUE", "FALSE", "True"]}).to_csv(
        listing, index=False
    )
    update_params_in_csv(tools.session.params_csv, {"input_mode": "CSV File of Paths", "file_list_csv": str(listing)})
    frame = pd.read_csv(tools._dataset_csv(name="t", max_files=1))
    assert list(frame["path"]) == ["a.nd2"]
    assert tools._first_input() == "a.nd2"


def test_dataset_csv_explains_a_missing_input(tools):
    with pytest.raises(ValueError, match="raw is empty"):
        tools._dataset_csv(name="t")
    update_params_in_csv(tools.session.params_csv, {"input_mode": "CSV File of Paths", "file_list_csv": ""})
    with pytest.raises(ValueError, match="does not point at a CSV"):
        tools._dataset_csv(name="t")


# ---------------------------------------------------------------- jobs
@pytest.fixture
def fake_batch(monkeypatch, tmp_path):
    script = tmp_path / "fake_bfs.py"
    script.write_text(
        "import sys, time, pathlib\nprint('batch', ' '.join(sys.argv[1:]), flush=True)\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "(out / 'preprocessed').mkdir(parents=True, exist_ok=True)\n"
        "(out / 'preprocessed' / 'a_C0_T0001.tif').write_bytes(b'x')\n"
        "print('segment done', flush=True)\n"
        "time.sleep(float(__import__('os').environ.get('FAKE_BFS_SLEEP', '0')))\n"
        "sys.exit(int(__import__('os').environ.get('FAKE_BFS_EXIT', '0')))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tools_mod, "_batch_command", lambda: [sys.executable, str(script)])
    # These tests are about the job, not the setup: the preflight gate has its own tests.
    monkeypatch.setattr(tools_mod.AssistantTools, "preflight_gate", lambda self, stages, output_dir=None: None)
    # Nor about the machine: the CPU sweep guard has its own tests, and CI has no GPU.
    monkeypatch.setattr(tools_mod, "cuda_available", lambda: True)
    return script


def test_run_pipeline_trial_runs_batch_into_a_trial_folder(tools, fake_batch):
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    tools.bfs_propose_params([_change("voxel_xy_um", 0.2)])
    out = tools.bfs_run_pipeline(
        ["segment", "preprocess"], max_files=1, timepoints="1-2", trial_name="first try", wait_seconds=JOB_WAIT_SECONDS
    )
    assert out["ok"] and out["trial"] and out["status"] == "completed", out
    assert out["stages"] == ["preprocess", "segment"]
    assert out["output_dir"].endswith(str(Path("assistant_trials") / "first_try"))
    assert "voxel_xy_um" in out["warning"]
    assert out["result"]["returncode"] == 0 and out["progress"] == "2/2"
    assert any("--stages preprocess,segment" in line for line in out["log_tail"])
    status = tools.bfs_job_status("run")
    assert status["status"] == "completed"
    assert tools.bfs_job_status()["jobs"][0]["job"] == "run"
    assert tools.bfs_job_status("tune")["status"] == "never started"


def test_a_trial_adds_the_stages_it_needs_and_never_reuses_a_folder(tools, fake_batch):
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    first = _finished(
        tools.bfs_run_pipeline(["track"], timepoints="1-2", trial_name="t", wait_seconds=JOB_WAIT_SECONDS)
    )
    assert first["stages"] == ["preprocess", "segment", "track"]
    assert first["added_stages"] == ["preprocess", "segment"]
    again = _finished(tools.bfs_run_pipeline(["segment"], trial_name="t", wait_seconds=JOB_WAIT_SECONDS))
    assert again["output_dir"] != first["output_dir"] and Path(again["output_dir"]).name.startswith("t_")
    # Into the project, a stage is added only while the project has no outputs for it.
    full = _finished(tools.bfs_run_pipeline(["track"], wait_seconds=JOB_WAIT_SECONDS))
    assert full["stages"] == ["preprocess", "segment", "track"] and not full["trial"]


def test_the_batch_command_goes_through_the_cuda_warmup_entry_point():
    command = tools_mod._batch_command()
    assert command[0] == sys.executable and "from bfs2.cli import main" in command[-1]


def test_run_pipeline_full_run_goes_into_the_project_and_reports_failure(tools, fake_batch, monkeypatch):
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    out = _finished(tools.bfs_run_pipeline(["track"], force=True, gpu=False, wait_seconds=JOB_WAIT_SECONDS))
    assert out["output_dir"] == str(tools.project_root) and not out["trial"]
    assert out["result"]["ok"] is False and out["result"]["returncode"] == 1
    assert "--force" in (tools.session.state_dir / Path(out["result"]["log"]).name).read_text(encoding="utf-8")
    assert not tools.bfs_run_pipeline([], wait_seconds=0)["ok"]


def test_run_pipeline_refuses_while_other_work_runs_and_can_be_stopped(tools, fake_batch, monkeypatch):
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    monkeypatch.setenv("FAKE_BFS_SLEEP", "30")
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    started = tools.bfs_run_pipeline(["segment"], wait_seconds=0)
    assert started["status"] == "running"
    refused = tools.bfs_run_pipeline(["segment"])
    assert not refused["ok"] and "still running" in refused["error"]
    deadline = time.monotonic() + 10
    while not tools._procs and time.monotonic() < deadline:
        time.sleep(0.05)
    assert tools.bfs_stop_job("run")["status"] == "stop requested"
    job = background_jobs.get_job(JOB_STAGES["run"], tools.project_root)
    _wait(job)
    assert job.status == "stopped"
    assert tools.bfs_stop_job("run")["status"] == "not running"
    assert tools.bfs_stop_job("tune")["status"] == "not running"


def test_a_trial_name_with_no_usable_characters_gets_a_timestamped_folder(tools, fake_batch):
    """ "!!!" sanitized to "", which named the assistant_trials folder itself as the trial's output."""
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    out = _finished(tools.bfs_run_pipeline(["segment"], trial_name="!!!", wait_seconds=JOB_WAIT_SECONDS))
    folder = Path(out["output_dir"])
    assert folder.parent == tools.project_root / "assistant_trials" and folder.name.startswith("trial_")


def _script_job(tools, stage: str) -> background_jobs.JobState:
    return background_jobs.JobState(key=f"test_{stage}", stage=stage, project_root=tools.project_root)


def test_a_stop_before_the_run_starts_starts_nothing(tools, monkeypatch):
    job = _script_job(tools, "early")
    job.request_stop()
    monkeypatch.setattr(tools_mod.subprocess, "Popen", lambda *a, **k: pytest.fail("started after a stop"))
    code = tools._run_subprocess(job, [sys.executable, "-c", "pass"], tools.project_root / "l.log", stages=["x"])
    assert code == -1


def test_a_stop_that_arrives_while_the_process_starts_still_ends_it(tools, monkeypatch):
    """stop() found no registered process yet and returned; the run then went on to its end."""
    job = _script_job(tools, "race")
    real_popen = tools_mod.subprocess.Popen

    def popen_then_stop(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        job.request_stop()  # the Stop button, between the start and the registration
        return proc

    monkeypatch.setattr(tools_mod.subprocess, "Popen", popen_then_stop)
    started = time.monotonic()
    argv = [sys.executable, "-c", "import time; time.sleep(30)"]
    code = tools._run_subprocess(job, argv, tools.project_root / "l.log", stages=["x"])
    assert code != 0 and time.monotonic() - started < 15


def test_every_assistant_job_has_a_sidebar_page():
    assert set(JOB_STAGES.values()) <= set(stage_jobs.JOB_PAGES)


def _fake_segment_runner(calls):
    def fake_stage_runner(params_csv, dataset_csv, stage, output_dir, gpu, *, timeout=None, command=("bfs",)):
        calls.append((command, sorted(p.name for p in (Path(output_dir) / "preprocessed").iterdir())))
        value = pd.read_csv(params_csv, header=None).set_index(0).loc["seg_nuclei_min_size", 1]
        mask = np.zeros((1, 8, 8), np.uint16)
        for i in range(int(value) // 10):
            mask[0, i, i] = i + 1
        (Path(output_dir) / "segmented").mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(Path(output_dir) / "segmented" / "x_cp_masks.tif", mask)
        return True, "ok"

    return fake_stage_runner


def test_tune_grid_preprocesses_the_subset_once_and_ranks_the_sweep(tools, monkeypatch, fake_batch):
    from bfs2.tuning import runner

    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    calls: list = []
    monkeypatch.setattr(runner, "_default_stage_runner", _fake_segment_runner(calls))
    out = tools.bfs_tune_grid("seg_nuclei_min_size=20,50", timepoints="1-2", wait_seconds=JOB_WAIT_SECONDS)
    assert out["status"] == "completed", out
    ranking = out["result"]["ranking"]
    assert [row["param.seg_nuclei_min_size"] for row in ranking] == ["50", "20"]
    assert ranking[0]["metric"] == 5.0
    # Every combination segments a copy of the one preprocessed subset, through this interpreter.
    assert [names for _cmd, names in calls] == [["a_C0_T0001.tif"], ["a_C0_T0001.tif"]]
    assert calls[0][0] == [sys.executable, str(fake_batch)]
    scratch = Path(out["result"]["scratch_dir"])
    assert (scratch / "ranking.csv").exists()
    prepared = (scratch / "preprocess_subset.log").read_text(encoding="utf-8")
    assert "--stages preprocess" in prepared
    dataset = pd.read_csv(tools.session.state_dir / "dataset_tune.csv", dtype=str)
    assert (dataset.loc[0, "tp_start"], dataset.loc[0, "tp_end"]) == ("1", "2")
    too_big = tools.bfs_tune_grid("seg_nuclei_min_size=1,2,3", max_combos=2)
    assert not too_big["ok"] and "3 combinations" in too_big["error"]
    # The cap is applied before the check, so a large max_combos cannot silently drop combinations.
    sixty = "seg_nuclei_min_size=" + ",".join(str(i) for i in range(60))
    capped = tools.bfs_tune_grid(sixty, max_combos=100)
    assert not capped["ok"] and "at most 48" in capped["error"]


def test_tune_grid_reports_a_failed_subset_and_stops_between_combinations(tools, monkeypatch, fake_batch):
    from bfs2.tuning import runner

    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    failed = _finished(tools.bfs_tune_grid("seg_nuclei_min_size=20", wait_seconds=JOB_WAIT_SECONDS))
    assert failed["result"]["ok"] is False and "subset failed" in failed["result"]["error"]
    monkeypatch.delenv("FAKE_BFS_EXIT")

    calls: list = []
    inner = _fake_segment_runner(calls)

    def stop_after_first(*args, **kwargs):
        result = inner(*args, **kwargs)
        tools.stop(JOB_STAGES["tune"])
        return result

    monkeypatch.setattr(runner, "_default_stage_runner", stop_after_first)
    out = tools.bfs_tune_grid("seg_nuclei_min_size=20,30,40", wait_seconds=JOB_WAIT_SECONDS)
    assert out["status"] == "stopped", out
    assert len(calls) == 1
    assert tools.bfs_stop_job("autotune")["status"] == "not running"


def test_a_cpu_sweep_runs_two_cases_states_the_measured_estimate_and_asks_before_more(tools, monkeypatch, fake_batch):
    """Without a GPU a sweep ran case after case until the router's hour was up: it is now bounded."""
    from bfs2.tuning import runner

    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    calls: list = []
    monkeypatch.setattr(runner, "_default_stage_runner", _fake_segment_runner(calls))
    monkeypatch.setattr(tools_mod, "cuda_available", lambda: False)
    grid = "seg_nuclei_min_size=20,30,40,50"
    out = _finished(tools.bfs_tune_grid(grid, wait_seconds=JOB_WAIT_SECONDS))
    assert len(calls) == tools_mod.CPU_SWEEP_MAX_COMBOS == 2 and len(out["result"]["ranking"]) == 2
    cpu = out["result"]["cpu"]
    assert cpu["cases_run"] == 2 and cpu["cases_left"] == 2 and "seconds_per_case" in cpu
    assert "estimated_minutes_for_the_rest" in cpu and "confirm_cpu=True" in out["result"]["note"]
    # A second unconfirmed CPU sweep for the same message is not started: the user decides.
    again = tools.bfs_tune_grid(grid, wait_seconds=JOB_WAIT_SECONDS)
    assert not again["ok"] and again["needs_confirmation"] and "per combination" in again["error"]
    assert len(calls) == 2
    confirmed = _finished(tools.bfs_tune_grid(grid, confirm_cpu=True, wait_seconds=JOB_WAIT_SECONDS))
    assert len(calls) == 6 and len(confirmed["result"]["ranking"]) == 4
    assert confirmed["result"]["cpu"]["cases_left"] == 0 and "note" not in confirmed["result"]


def test_gpu_false_counts_as_cpu_and_a_gpu_sweep_is_not_capped(tools, monkeypatch, fake_batch):
    from bfs2.tuning import runner

    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    calls: list = []
    monkeypatch.setattr(runner, "_default_stage_runner", _fake_segment_runner(calls))
    out = _finished(tools.bfs_tune_grid("seg_nuclei_min_size=20,30,40", wait_seconds=JOB_WAIT_SECONDS))
    assert len(calls) == 3 and "cpu" not in out["result"]
    _finished(tools.bfs_tune_grid("seg_nuclei_min_size=20,30,40", gpu=False, wait_seconds=JOB_WAIT_SECONDS))
    assert len(calls) == 5


def test_cuda_available_is_false_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert tools_mod.cuda_available() is False


def test_auto_tune_tracking_returns_estimates_with_unit_companions(tools, monkeypatch):
    tools.session.set_run_mode("background")  # these run Claude's own jobs
    from bfs2.tracking import auto_tuner

    update_params_in_csv(tools.session.params_csv, {"voxel_xy_um": "0.5", "anisotropy_ratio": "4"})
    (tools.project_root / "segmented").mkdir()
    seen = {}

    def fake_run(mask_dir, profile, run_dynamic, anisotropy_ratio, progress_callback):
        seen.update(mask_dir=mask_dir, anisotropy=anisotropy_ratio)
        progress_callback(1, 2, "halfway")
        return auto_tuner.TuningResult(
            parameters={
                "track_search_radius": auto_tuner.ParameterEstimate(
                    "track_search_radius", 12.0, auto_tuner.Confidence.HIGH, "spacing"
                ),
                "_internal": auto_tuner.ParameterEstimate("_internal", 1),
            },
            detected_profile="slow_moving",
            quality_score=0.8,
        )

    monkeypatch.setattr(auto_tuner, "run_auto_tuning", fake_run)
    out = tools.bfs_auto_tune_tracking(wait_seconds=JOB_WAIT_SECONDS)
    assert out["status"] == "completed", out
    result = out["result"]
    assert seen == {"mask_dir": tools.project_root / "segmented", "anisotropy": 4.0}
    assert result["detected_profile"] == "slow_moving" and result["quality_score"] == 0.8
    [estimate] = result["estimates"]
    assert estimate["name"] == "track_search_radius" and estimate["companion"] == {"track_search_radius_um": 6.0}
    missing = tools.bfs_auto_tune_tracking(mask_dir="nowhere")
    assert not missing["ok"] and "does not exist" in missing["error"]


# ---------------------------------------------------------------- check and summarize
def test_check_setup_reports_findings(tools, monkeypatch):
    from bfs2.tuning import analyze

    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    monkeypatch.setattr(
        analyze,
        "analyze_params",
        lambda csv, stages, dataset_csv, project_root: [
            analyze.Finding("ERROR", "missing-required", "x empty", "set x")
        ],
    )
    out = tools.bfs_check_setup(["segment"])
    assert out["findings"] == [
        {"severity": "ERROR", "category": "missing-required", "message": "x empty", "fix": "set x"}
    ]


def test_summarize_outputs_counts_objects_and_flags_empty_masks(tools):
    seg = tools.project_root / "segmented"
    seg.mkdir()
    mask = np.zeros((1, 6, 6), np.uint16)
    mask[0, 1, 1], mask[0, 3, 3] = 1, 2
    tifffile.imwrite(seg / "a_cp_masks.tif", mask)
    tifffile.imwrite(seg / "b_cp_masks.tif", np.zeros((1, 6, 6), np.uint16))
    out = tools.bfs_summarize_outputs()
    assert out["masks"] == 2 and out["segment_metrics"]["total_objects"] == 2.0
    assert out["feature_metrics"] is None
    assert any("0 objects" in f["message"] for f in out["findings"])
    assert not tools.bfs_summarize_outputs(str(tools.project_root / "nope"))["ok"]


def test_summarize_outputs_counts_the_tracked_masks_tracking_writes(tools):
    # Tracking writes tracked/<masks>_tracked/<scene>/*_tracked.tif, never under segmented/: counted there, a
    # finished tracking run read as "0 tracked masks" and Claude told the user its masks might be missing.
    scene = tools.project_root / "tracked" / "Raw_3d_flows_tracked" / "fused.ome_S0"
    scene.mkdir(parents=True)
    for t in (1, 2, 3):
        tifffile.imwrite(scene / f"fused.ome_S0_C0_T{t:04d}_tracked.tif", np.zeros((1, 4, 4), np.uint16))
    assert tools.bfs_summarize_outputs()["tracked_masks"] == 3


def _detections(times, parent=None, children_at=None, children=()):
    return [
        {
            "timepoint": t,
            "parent_id": parent if i == 0 else None,
            "children_ids": list(children) if t == children_at else [],
        }
        for i, t in enumerate(times)
    ]


def _write_tracking(scene, tracks):
    scene.mkdir(parents=True, exist_ok=True)
    (scene / "tracking_data.json").write_text(json.dumps({"tracks": tracks, "next_track_id": 99}), encoding="utf-8")


def test_summarize_outputs_counts_tracks_frames_and_divisions(tools):
    # Seen live: asked how many tracks a run made, Claude answered that its tools do not count tracks.
    _write_tracking(
        tools.project_root / "tracked" / "Raw_3d_flows_tracked" / "a_S0",
        {
            "1": _detections([1, 2, 3], children_at=3, children=(2, 3)),  # divides at t3
            "2": _detections([4], parent=1),  # its daughters
            "3": _detections([4], parent=1),
            "4": _detections([1, 2, 3, 4]),  # the only track present at every frame
            "5": _detections([1, 2, 4]),  # a gap at t3
        },
    )
    out = tools.bfs_summarize_outputs()
    assert out["tracking"] == [
        {
            "path": "tracked/Raw_3d_flows_tracked/a_S0/tracking_data.json",
            "tracks": 5,
            "frames": 4,
            "spanning_all_frames": 1,
            "with_parent": 2,
            "dividing": 1,
        }
    ]
    assert "tracking_note" not in out


def test_summarize_outputs_caps_the_tracking_files_it_parses_and_says_so(tools, monkeypatch):
    from bfs2.ui.assistant import results

    monkeypatch.setattr(results, "MAX_TRACKING_FILES", 2)
    tracked = tools.project_root / "tracked" / "Raw_tracked"
    _write_tracking(tracked / "a_S0", {"1": _detections([1, 2])})
    (tracked / "b_S1").mkdir(parents=True)
    (tracked / "b_S1" / "tracking_data.json").write_text("{not json", encoding="utf-8")
    _write_tracking(tracked / "c_S2", {"1": _detections([1])})
    out = tools.bfs_summarize_outputs()
    assert [e["path"].split("/")[2] for e in out["tracking"]] == ["a_S0", "b_S1"]
    assert out["tracking"][0]["tracks"] == 1 and out["tracking"][0]["spanning_all_frames"] == 1
    assert "error" in out["tracking"][1], "an unreadable file is reported, not dropped"
    assert out["tracking_note"].startswith("3 tracking_data.json files; counted the first 2")


def _write_plugin(root, plugin_id, manifest, tables=None):
    folder = root / "plugin_output" / plugin_id
    (folder / "tables").mkdir(parents=True)
    for name, frame in (tables or {}).items():
        frame.to_csv(folder / "tables" / name, index=False)
    (folder / "manifest.json").write_text(json.dumps({"plugin_id": plugin_id, **manifest}), encoding="utf-8")
    return folder


def _predictions():
    return pd.DataFrame(
        {
            "cell_id": [f"cell{i:02d}" for i in range(12)],  # text with 12 distinct values: not counted
            "timepoint": [1, 2] * 6,  # numbers: not counted
            "predicted_class": ["miRFP670nano3"] * 7 + ["EGFP"] * 4 + [None],
        }
    )


def test_summarize_outputs_reports_each_plugin_with_its_tables_and_population_split(tools, monkeypatch):
    # Seen live: Claude could not report the Cell Sorting Kinetics population split from its tables.
    root = tools.project_root
    tables = [{"path": f"tables/{n}"} for n in ("intensity_predictions.csv", "sorting_kinetics.csv")]
    _write_plugin(
        root,
        "cell_sorting_kinetics",
        {
            "success": True,
            "error_message": None,
            "summary": {"timepoints_analyzed": 2, "class_A": "EGFP"},
            "artifacts": {
                "tables": [
                    *tables,
                    {"path": "tables/gone.csv"},
                    {"path": "../../outside.csv"},
                    {"path": "tables/t.json"},
                ],
                "plots": [{"path": "plots/a.png"}],
            },
        },
        {
            "intensity_predictions.csv": _predictions(),
            "sorting_kinetics.csv": pd.DataFrame({"timepoint": [1, 2], "sorting_index": [0.1, 0.2]}),
        },
    )
    (root / "outside.csv").write_text("a\n1\n", encoding="utf-8")
    (root / "plugin_output" / "cell_sorting_kinetics" / "tables" / "t.json").write_text("{}", encoding="utf-8")
    big = {"n": 3, "per_lag": {str(i): i / 7 for i in range(400)}, "detail": "x" * 5000}
    failed_dir = _write_plugin(
        root,
        "failed_plugin",
        {
            "success": False,
            "error_message": "boom",
            "summary": big,
            "artifacts": {"tables": [{"path": "tables/e.csv"}]},
        },
    )
    (failed_dir / "tables" / "e.csv").write_text("", encoding="utf-8")
    (_write_plugin(root, "unreadable", {}) / "manifest.json").write_text("{", encoding="utf-8")
    sorting, failed, unreadable = tools.bfs_summarize_outputs()["plugins"]
    assert unreadable["manifest"] == "plugin_output/unreadable/manifest.json" and "error" in unreadable
    assert sorting["plugin_id"] == "cell_sorting_kinetics" and sorting["success"] is True
    assert sorting["error_message"] is None and sorting["summary"] == {"timepoints_analyzed": 2, "class_A": "EGFP"}
    assert sorting["manifest"] == "plugin_output/cell_sorting_kinetics/manifest.json"
    predictions, kinetics, gone, outside, not_a_table = sorting["tables"]
    assert predictions == {
        "path": "plugin_output/cell_sorting_kinetics/tables/intensity_predictions.csv",
        "rows": 12,
        "columns": 3,
        "value_counts": {"predicted_class": {"miRFP670nano3": 7, "EGFP": 4}},
        "missing_value_counts": {"predicted_class": 1},
    }
    assert kinetics["rows"] == 2 and kinetics["columns"] == 2 and kinetics["value_counts"] == {}
    assert "missing" in gone["error"]
    assert "outside" in outside["error"], "a table listed outside the plugin's folder is not read"
    assert "not a .csv" in not_a_table["note"]
    assert failed["success"] is False and failed["error_message"] == "boom"
    assert [t["path"] for t in failed["tables"]] == ["plugin_output/failed_plugin/tables/e.csv"]
    assert "error" in failed["tables"][0], "a table that cannot be read is reported, not dropped"
    assert failed["summary"] == {"n": 3, "omitted": ["per_lag", "detail"]}, "a long summary keeps what fits"

    from bfs2.ui.assistant import results

    monkeypatch.setattr(results, "MAX_PLUGIN_TABLES", 3)
    monkeypatch.setattr(results, "MAX_SUMMARY_TABLE_BYTES", 10)
    sorting = tools.bfs_summarize_outputs()["plugins"][0]
    assert len(sorting["tables"]) == 3 and sorting["tables_note"].startswith("5 tables; summarized the first 3")
    assert "bfs_read_table" in sorting["tables"][0]["note"], "a large table is left to bfs_read_table"


def test_summarize_outputs_reports_a_manifest_of_the_wrong_shape_and_summarizes_the_rest(tools):
    # Seen in review: a manifest holding [] parsed, then raised AttributeError and ended the whole summary.
    root = tools.project_root
    _write_plugin(root, "good", {"success": True})
    for name, text in (
        ("a_list", "[]"),
        ("b_artifacts", '{"artifacts": ["t.csv"]}'),
        ("c_tables", '{"artifacts": {"tables": "t.csv"}}'),
        ("d_entry", '{"artifacts": {"tables": ["t.csv"]}}'),
    ):
        (_write_plugin(root, name, {}) / "manifest.json").write_text(text, encoding="utf-8")
    out = tools.bfs_summarize_outputs()
    assert out["ok"] and out["tracking"] == [], out
    *bad, good = out["plugins"]
    assert good["plugin_id"] == "good" and good["success"] is True
    assert [p["manifest"].split("/")[1] for p in bad] == ["a_list", "b_artifacts", "c_tables", "d_entry"]
    assert "not a JSON object" in bad[0]["error"] and all("artifacts" in p["error"] for p in bad[1:])


def test_read_table_returns_rows_columns_first_rows_and_value_counts(tools):
    root = tools.project_root
    _write_plugin(root, "p", {"success": True}, {"predictions.csv": _predictions()})
    out = tools.bfs_read_table("plugin_output/p/tables/predictions.csv", max_rows=2)
    assert out["ok"] and out["path"] == "plugin_output/p/tables/predictions.csv"
    assert out["rows"] == 12 and out["n_columns"] == 3
    assert out["columns"] == ["cell_id", "timepoint", "predicted_class"]
    assert out["first_rows"] == [
        {"cell_id": "cell00", "timepoint": 1, "predicted_class": "miRFP670nano3"},
        {"cell_id": "cell01", "timepoint": 2, "predicted_class": "miRFP670nano3"},
    ]
    assert out["value_counts"] == {"predicted_class": {"miRFP670nano3": 7, "EGFP": 4}}
    assert out["missing_value_counts"] == {"predicted_class": 1}

    picked = tools.bfs_read_table(str(root / "plugin_output/p/tables/predictions.csv"), 1, ("cell_id",))
    assert picked["first_rows"] == [{"cell_id": "cell00"}] and picked["value_counts"] == {}
    assert picked["rows"] == 12 and picked["n_columns"] == 3, "the totals describe the whole table"
    unknown = tools.bfs_read_table("plugin_output/p/tables/predictions.csv", columns=("nope",))
    assert not unknown["ok"] and "cell_id" in unknown["error"], "the error lists the columns there are"


def test_read_table_returns_numbers_as_the_table_holds_them(tools):
    # to_json rounds to 10 decimals by default, and Claude quotes numbers exactly as a tool returns them.
    pd.DataFrame({"x": [1.234567890123, 0.1]}).to_csv(tools.project_root / "precise.csv", index=False)
    assert [r["x"] for r in tools.bfs_read_table("precise.csv")["first_rows"]] == [1.234567890123, 0.1]


def test_read_table_returns_floats_that_need_17_digits_exactly(tools):
    # to_json writes at most 15 significant digits, so 0.1 + 0.2 came back 0.3. Parquet, because the
    # CSV float parser is not round-trip exact before pandas 3.1.
    pytest.importorskip("pyarrow")
    pd.DataFrame(
        {
            "x": [0.1 + 0.2, float("nan")],
            "f32": pd.Series([0.1, 2.5], dtype="float32"),
            "nullable": pd.Series([0.1 + 0.2, None], dtype="Float64"),
            "t": pd.to_datetime(["2026-11-18 01:02:03", None]),
        }
    ).to_parquet(tools.project_root / "exact.parquet")
    first, second = tools.bfs_read_table("exact.parquet")["first_rows"]
    assert first["x"] == 0.30000000000000004 and json.dumps(first["x"]) == "0.30000000000000004"
    assert first["f32"] == 0.1, "a float32 reads as the shortest text that is that float32"
    assert first["nullable"] == 0.30000000000000004
    assert first["t"].startswith("2026-11-18T01:02:03"), "timestamps stay ISO 8601"
    assert second == {"x": None, "f32": 2.5, "nullable": None, "t": None}, "missing values stay null"


def test_read_table_reads_parquet_and_a_trials_table(tools, monkeypatch, tmp_path_factory):
    pytest.importorskip("pyarrow")
    trial = tools.project_root / "assistant_trials" / "t1" / "plugin_output" / "p" / "tables"
    trial.mkdir(parents=True)
    _predictions().to_parquet(trial / "predictions.parquet")
    (trial.parent / "manifest.json").write_text(
        json.dumps({"plugin_id": "p", "artifacts": {"tables": [{"path": "tables/predictions.parquet"}]}}),
        encoding="utf-8",
    )
    # Both tools read a relative output_dir under the project, wherever the server was started.
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    listed = tools.bfs_summarize_outputs("assistant_trials/t1")["plugins"][0]["tables"][0]["path"]
    out = tools.bfs_read_table(listed, 0, output_dir="assistant_trials/t1")
    assert out["ok"] and out["rows"] == 12 and out["first_rows"] == []
    assert out["path"] == "assistant_trials/t1/plugin_output/p/tables/predictions.parquet"
    assert out["value_counts"]["predicted_class"]["EGFP"] == 4


def test_read_table_bounds_a_wide_table_and_refuses_a_huge_one(tools, monkeypatch):
    from bfs2.ui.assistant import results

    wide = pd.DataFrame({f"f{i:03d}": [float(i)] * 60 for i in range(400)})
    wide.to_csv(tools.project_root / "wide.csv", index=False)
    out = tools.bfs_read_table("wide.csv", max_rows=500)
    assert out["n_columns"] == 400 and len(out["columns"]) == 300
    assert 0 < len(out["first_rows"]) < 60 and len(json.dumps(out["first_rows"])) <= results.MAX_ROWS_CHARS
    assert "first 300 of 400 columns" in out["note"] and "pass columns" in out["note"]
    monkeypatch.setattr(results, "MAX_TABLE_BYTES", 10)
    refused = tools.bfs_read_table("wide.csv")
    assert not refused["ok"] and "bfs_query_features" in refused["error"]


def test_a_long_plugin_summary_with_many_left_out_entries_stays_within_its_budget():
    from bfs2.ui.assistant import results

    summary = {"fits": "x" * 3000, **{f"entry_{i:04d}": "y" * 5000 for i in range(1000)}}
    bounded = results._bounded_summary(summary)
    assert bounded["fits"] == "x" * 3000
    assert bounded["omitted"][0] == "entry_0000"
    assert len(bounded["omitted"]) + bounded["omitted_more"] == 1000
    assert len(json.dumps(bounded)) <= results.MAX_PLUGIN_SUMMARY_CHARS


def test_value_counts_cover_at_most_max_counted_columns():
    from bfs2.ui.assistant import results

    frame = pd.DataFrame({f"c{i:02d}": ["a", "b"] for i in range(results.MAX_COUNTED_COLUMNS + 5)})
    counts, _, omitted = results.value_counts(frame)
    assert list(counts) == [f"c{i:02d}" for i in range(results.MAX_COUNTED_COLUMNS)] and omitted == []
    assert counts["c00"] == {"a": 1, "b": 1}


def test_value_counts_count_missing_values_apart_from_a_text_that_reads_missing(tools):
    # Seen in review: a null and a literal "<missing>" shared one key, so one count overwrote the other.
    from bfs2.ui.assistant import results

    pd.DataFrame({"label": ["<missing>", "<missing>", None, "a"]}).to_csv(tools.project_root / "nulls.csv", index=False)
    out = tools.bfs_read_table("nulls.csv", max_rows=0)
    assert out["value_counts"] == {"label": {"<missing>": 2, "a": 1}}
    assert out["missing_value_counts"] == {"label": 1}
    # None and NaN in one object column are two value_counts entries; both are missing.
    counts, missing, _ = results.value_counts(pd.DataFrame({"c": pd.Series(["a", None, float("nan")], dtype=object)}))
    assert counts == {"c": {"a": 1}} and missing == {"c": 2}


def test_read_table_leaves_out_counts_of_long_texts_and_names_them(tools):
    # One distinct value is low cardinality, but a million-character value must not become a key.
    pd.DataFrame({"note": ["x" * 5000] * 3, "label": ["a", "b", "a"]}).to_csv(
        tools.project_root / "long.csv", index=False
    )
    out = tools.bfs_read_table("long.csv", max_rows=0)
    assert out["value_counts"] == {"label": {"a": 2, "b": 1}} and out["value_counts_omitted"] == ["note"]
    assert "value_counts_omitted_more" not in out


def test_read_table_bounds_the_names_of_the_columns_it_leaves_uncounted(tools):
    # A column left out for its long texts does not count towards MAX_COUNTED_COLUMNS, so without a
    # budget a table of many such columns returned every one of their names.
    from bfs2.ui.assistant import results

    pd.DataFrame({f"note_{i:04d}": ["x" * 1100] for i in range(200)}).to_csv(
        tools.project_root / "notes.csv", index=False
    )
    out = tools.bfs_read_table("notes.csv", max_rows=0)
    assert out["value_counts"] == {} and out["value_counts_omitted"][0] == "note_0000"
    assert len(out["value_counts_omitted"]) + out["value_counts_omitted_more"] == 200
    assert len(json.dumps(out["value_counts_omitted"])) <= results.OMITTED_NAMES_CHARS


def test_read_table_refuses_anything_outside_the_project_or_not_a_table(tools, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "other.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    for call in (
        {"path": str(outside)},
        {"path": f"../{outside.parent.name}/{outside.name}"},
        {"path": outside.name, "output_dir": str(outside.parent)},
    ):
        out = tools.bfs_read_table(**call)
        assert not out["ok"] and "outside the project folder" in out["error"], call
    (tools.project_root / "notes.txt").write_text("a\n1\n", encoding="utf-8")
    assert "not a table" in tools.bfs_read_table("notes.txt")["error"]
    assert "does not exist" in tools.bfs_read_table("gone.csv")["error"]


def test_contrast_metrics_measure_clipping_per_step_and_channel(tmp_path):
    step = tmp_path / "preprocessed" / "Raw_Denoised" / "a_S0"
    step.mkdir(parents=True)
    nuclei = np.zeros((1, 10, 10), np.uint16)
    nuclei[0, 0, :5] = 65535  # 5% saturated
    nuclei[0, 1:, :] = 1000
    tifffile.imwrite(step / "a_S0_C0_T0001.tif", nuclei)
    tifffile.imwrite(step / "a_S0_C1_T0001.tif", np.full((1, 4, 4), 7, np.uint16))
    tifffile.imwrite(step / "notes.tif", np.zeros((2, 2), np.uint16))  # no channel tag: ignored
    report = tools_mod.contrast_metrics(tmp_path)
    c0 = report["Raw_Denoised"]["C0"]
    assert c0["saturated_fraction"] == 0.05 and c0["zero_fraction"] == 0.05
    assert c0["p50"] == 1000.0 and c0["files_measured"] == 1.0
    assert report["Raw_Denoised"]["C1"]["range_used_p1_to_p99_9"] == 0.0
    assert tools_mod.contrast_metrics(tmp_path / "nothing") == {}


def test_optimize_preprocessing_sweeps_the_subset_and_reports_contrast(tools, fake_batch, monkeypatch):
    update_params_in_csv(
        tools.session.params_csv, {"raw": "D:/data/a.nd2", "nuclei_channel_index": "0", "denoise_enabled": "True"}
    )
    monkeypatch.setattr(tools_mod, "contrast_metrics", lambda root: {"step": {"C0": {"saturated_fraction": 0.0}}})
    monkeypatch.setattr(
        tools_mod, "batch_norm_recast", lambda root, roles: {"const_ch0_out_max": "0.9"} if roles else {}
    )
    out = tools.bfs_optimize_preprocessing(grid="selfcal_black_k=2,4", timepoints="1-2", wait_seconds=JOB_WAIT_SECONDS)
    assert out["status"] == "completed", out
    result = out["result"]
    assert [c["overrides"] for c in result["combinations"]] == [{"selfcal_black_k": "2"}, {"selfcal_black_k": "4"}]
    assert all(c["ok"] and c["batch_norm_recast"] == {"const_ch0_out_max": "0.9"} for c in result["combinations"])
    assert result["denoise_method"] == "selfcal"
    scratch = Path(result["scratch_dir"])
    derived = pd.read_csv(scratch / "combo_001" / "params.csv", header=None).set_index(0)
    assert derived.loc["selfcal_black_k", 1] == "4"
    assert "--stages preprocess" in (scratch / "combo_000" / "preprocess.log").read_text(encoding="utf-8")
    baseline = _finished(tools.bfs_optimize_preprocessing(wait_seconds=JOB_WAIT_SECONDS))
    assert [c["overrides"] for c in baseline["result"]["combinations"]] == [{}]
    too_big = tools.bfs_optimize_preprocessing(grid="selfcal_black_k=1,2,3", max_combos=2)
    assert not too_big["ok"] and "3 combinations" in too_big["error"]


def test_optimize_preprocessing_reports_a_failed_combination(tools, fake_batch, monkeypatch):
    update_params_in_csv(tools.session.params_csv, {"raw": "D:/data/a.nd2"})
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    out = _finished(tools.bfs_optimize_preprocessing(wait_seconds=JOB_WAIT_SECONDS))
    [combo] = out["result"]["combinations"]
    assert out["result"]["ok"] is False and combo["ok"] is False and combo["log"].endswith("preprocess.log")


def test_batch_norm_recast_needs_channel_roles(tmp_path):
    assert tools_mod.batch_norm_recast(tmp_path, {}) == {}
    assert tools_mod.batch_norm_recast(tmp_path, {"nuclei": 0}) == {}


def test_contrast_metrics_sample_planes_and_ignore_a_c_tag_in_the_stem(tmp_path):
    step = tmp_path / "preprocessed" / "Denoised" / "plate_C1_well_S0"
    step.mkdir(parents=True)
    tifffile.imwrite(
        step / "plate_C1_well_S0_C0_T0001.tif", np.full((40, 4, 4), 5, np.uint16), photometric="minisblack"
    )
    report = tools_mod.contrast_metrics(tmp_path)
    assert list(report["Denoised"]) == ["C0"]
    assert report["Denoised"]["C0"]["planes_measured"] == 16.0


def test_undoing_two_changes_to_one_setting_restores_the_first_value(project):
    root, csv = project
    session = AssistantSession(root, csv)
    update_params_in_csv(csv, {"denoise_p_low": "1.0"})
    for value in ("2.0", "3.0"):
        session.propose(
            [{"name": "denoise_p_low", "stage": "denoise", "value": value, "reason": "r", "evidence": "e"}],
            request_id=None,
        )
    restored, skipped = session.undo_changes([c["id"] for c in session.applied_changes()])
    assert len(restored) == 2 and skipped == []
    assert load_params_csv(csv)["denoise_p_low"] == "1.0"


def test_applying_proposals_elsewhere_tells_every_tab_to_reload(project):
    root, csv = project
    session = AssistantSession(root, csv)
    session.set_auto_apply(False)
    session.propose(
        [{"name": "voxel_xy_um", "stage": "metadata", "value": "0.2", "reason": "r", "evidence": "e"}], request_id=None
    )
    revision = session.params_revision
    session.take_proposals([p.id for p in session.pending_proposals()], "applied", previous={})
    assert session.params_revision == revision + 1
    session.propose(
        [{"name": "voxel_z_um", "stage": "metadata", "value": "1", "reason": "r", "evidence": "e"}], request_id=None
    )
    session.take_proposals([p.id for p in session.pending_proposals()], "rejected")
    assert session.params_revision == revision + 1


def test_the_claude_window_does_not_repoint_claude_at_another_csv(tmp_path):
    from bfs2.ui.assistant import get_router

    imported = tmp_path / "imported.csv"
    router = get_router(tmp_path / "p", imported)  # the BFS tab loaded another params file
    assert get_router(tmp_path / "p").session.params_csv == imported  # the Claude window
    assert get_router(tmp_path / "q").session.params_csv == tmp_path / "q" / "configs" / "processing_parameters.csv"
    assert router is get_router(tmp_path / "p", None)


def test_remember_and_forget_round_trip_through_the_tools(tools):
    from bfs2.ui.assistant.notes import list_notes

    saved = tools.bfs_remember("Reuse the crop box from the local file list.", scope="project")
    assert saved["ok"] and saved["scope"] == "project"
    assert [(n.text, n.by) for n in list_notes(tools.project_root)] == [(saved["text"], "claude")]
    assert tools.bfs_forget(saved["note_id"]) == {"ok": True, "removed": saved["text"]}
    assert not tools.bfs_forget(saved["note_id"])["ok"]
    assert "at most 500" in tools.bfs_remember("x" * 600)["error"]
