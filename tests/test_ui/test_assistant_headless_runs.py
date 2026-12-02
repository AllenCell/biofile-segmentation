"""Claude's background runs in the app's stage tracking, and the project folder Claude writes to.

A run Claude started went through ``bfs batch`` on a background job, so the app never heard that a
stage finished: the sidebar said "0/2 done" while preprocessing sat finished on disk, the stage icons
and the stage count never moved, and a subset run went to ``assistant_trials/`` where the project's
stages could not see it at all. Runs now go into the project, publish each finished stage, and every
BFS tab marks it as a page run does.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("mcp")

from streamlit.testing.v1 import AppTest  # noqa: E402

from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv  # noqa: E402
from bfs2.ui import assistant  # noqa: E402
from bfs2.ui.assistant import tools as tools_mod  # noqa: E402
from bfs2.ui.assistant.session import AssistantSession  # noqa: E402
from bfs2.ui.assistant.tools import JOB_STAGES, AssistantTools  # noqa: E402
from bfs2.ui.streamlit_app import background_jobs, stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.stage_context import SKIP_IF_EXISTS_KEYS  # noqa: E402
from tests.test_ui.conftest import JOB_WAIT_SECONDS  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_host_probes")]

#: The BFS tab's script: ``app.main`` on a page that draws nothing heavy.
MAIN_APP = "from bfs2.ui.streamlit_app.app import main\nmain()"


@pytest.fixture(autouse=True)
def _last_project_file(tmp_path, monkeypatch):
    """Following Claude to a project saves it as the last one: never into the checkout's own file."""
    from bfs2.ui.streamlit_app import state

    path = tmp_path / ".last_project_root"
    monkeypatch.setattr(state, "_LAST_PROJECT_FILE", path)
    return path


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    csv = root / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    update_params_in_csv(csv, {"raw": "D:/data/a.nd2", "project_root": str(root)})
    yield root, csv
    with background_jobs._registry_lock:
        for key in [k for k in background_jobs._registry if str(tmp_path.resolve()) in k]:
            del background_jobs._registry[key]


@pytest.fixture
def tools(project):
    root, csv = project
    tools = AssistantTools(AssistantSession(root, csv), request_id=lambda: "req1")
    tools.session.set_run_mode("background")  # bfs_run_pipeline is Claude's own background run
    return tools


@pytest.fixture
def staged_batch(monkeypatch, tmp_path):
    """A ``bfs batch`` stand-in that prints the real ``Stage:`` headers and writes a TIFF per stage."""
    script = tmp_path / "staged_bfs.py"
    script.write_text(
        "import os, sys, time, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "stages = sys.argv[sys.argv.index('--stages') + 1].split(',')\n"
        "folders = {'preprocess': ('preprocessed', 'a_C0_T0001.tif'), 'segment': ('segmented', 'a_cp_masks.tif')}\n"
        "for stage in stages:\n"
        "    print('=' * 60); print(f'Stage: {stage} (1 files)', flush=True); print('=' * 60, flush=True)\n"
        "    if stage == os.environ.get('FAKE_FAIL_STAGE'):\n"
        "        print('    Error [' + stage + '] a: boom', flush=True); sys.exit(1)\n"
        "    if stage in folders:\n"
        "        (out / folders[stage][0]).mkdir(parents=True, exist_ok=True)\n"
        "        (out / folders[stage][0] / folders[stage][1]).write_bytes(b'x')\n"
        "    time.sleep(float(os.environ.get('FAKE_STAGE_SLEEP', '0')))\n"
        "    gate = os.environ.get('FAKE_STAGE_GATE')\n"
        "    deadline = time.monotonic() + 120\n"
        "    while gate and not (pathlib.Path(gate) / stage).exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
        "print('Batch Complete: 1/1 succeeded, 0 failed', flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tools_mod, "_batch_command", lambda: [sys.executable, str(script)])
    # These tests are about the run and the app's stages, not the setup: the preflight gate has its own tests.
    monkeypatch.setattr(tools_mod.AssistantTools, "preflight_gate", lambda self, stages, output_dir=None: None)
    return script


def _sync():
    """``assistant_sync``, imported per test so each test reports its own failure."""
    return importlib.import_module("bfs2.ui.streamlit_app.assistant_sync")


def _wait(job, seconds=JOB_WAIT_SECONDS):
    deadline = time.monotonic() + seconds
    while job.is_active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not job.is_active, f"{job.stage} still {job.status}: {job.current}"


def _run_job(tools) -> background_jobs.JobState:
    job = background_jobs.get_job(JOB_STAGES["run"], tools.project_root)
    assert job is not None
    _wait(job)
    return job


def _bfs_tab(root: Path, *, page: str = "settings") -> AppTest:
    """A BFS tab that opened ``root`` before Claude's run (its first-load disk scan already done)."""
    at = AppTest.from_string(MAIN_APP, default_timeout=60)
    at.session_state["project_root"] = str(root)
    at.session_state["_project_root_restored"] = True
    at.session_state["_stages_restored"] = True
    at.session_state["current_page"] = page
    return at


# ---------------------------------------------------------------- following bfs batch
def test_batch_stage_tracker_finishes_a_stage_when_the_next_starts_and_not_on_an_error():
    tracker = tools_mod.BatchStageTracker(["preprocess", "segment", "track"])
    assert tracker.feed("Stage: preprocess (2 files)") and tracker.label() == "[preprocess 1/3] "
    assert not tracker.feed("  [1/2] preprocess: a")
    tracker.feed("Stage: segment (2 files)")
    tracker.feed("    Error [segment] a (D:/a.nd2): out of memory")
    tracker.feed("Stage: track (2 files)")
    assert tracker.done == ["preprocess"] and tracker.current == "track"
    tracker.finish(1)
    assert tracker.done == ["preprocess"] and tracker.current is None
    clean = tools_mod.BatchStageTracker(["preprocess", "segment"])
    clean.feed("Stage: preprocess (1 files)")
    clean.finish(0)
    assert clean.done == ["preprocess", "segment"]


def test_a_subset_run_writes_into_the_project_and_publishes_each_finished_stage(tools, staged_batch):
    out = tools.bfs_run_pipeline(["segment"], max_files=1, timepoints="1-2", gpu=False, wait_seconds=JOB_WAIT_SECONDS)
    assert out["ok"] and out["status"] == "completed", out
    assert not out["trial"] and out["output_dir"] == str(tools.project_root)
    assert out["stages"] == ["preprocess", "segment"] and out["added_stages"] == ["preprocess"]
    job = _run_job(tools)
    assert job.details["project_run"] and job.details["stages_done"] == ["preprocess", "segment"]
    # The stand-in writes no readable masks, so QC fails it; the outcome is whatever the run log says.
    assert re.match(r"Project run (ok|qc_fail): preprocess, segment finished\. Batch Complete", job.result["notice"])
    assert (tools.project_root / "segmented" / "a_cp_masks.tif").is_file()
    assert not (tools.project_root / "assistant_trials").exists()


def test_a_run_cut_short_publishes_only_the_stages_that_finished(tools, staged_batch, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_STAGE", "segment")
    tools.bfs_run_pipeline(["preprocess", "segment"], wait_seconds=0)
    job = _run_job(tools)
    assert job.details["stages_done"] == ["preprocess"] and job.completed == 1
    assert job.result["notice"].startswith("Project run failed: preprocess finished.")
    # Listed as a failure, not with the green tick of a finished job.
    ((_page, message, kind),) = stage_jobs.sidebar_job_notices(tools.project_root)
    assert kind == "failed" and message.startswith("Claude's pipeline run finished at ")


def test_the_run_reports_its_current_stage_while_it_runs(tools, staged_batch, monkeypatch):
    monkeypatch.setenv("FAKE_STAGE_SLEEP", "1.5")
    tools.bfs_run_pipeline(["preprocess", "segment"], wait_seconds=0)
    job = background_jobs.get_job(JOB_STAGES["run"], tools.project_root)
    deadline = time.monotonic() + JOB_WAIT_SECONDS
    while job.details.get("stage") != "segment" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert job.details["stages_done"] == ["preprocess"] and job.completed == 1
    assert job.current.startswith("[segment 2/2] ")
    (page, message, kind) = stage_jobs.sidebar_job_notices(tools.project_root)[0]
    assert (page, kind) == ("home", "running") and "1/2 done, now segment" in message
    _wait(job)


def test_a_separate_trial_keeps_the_project_untouched(tools, staged_batch):
    out = tools.bfs_run_pipeline(
        ["segment"], timepoints="1-1", separate_trial=True, gpu=False, wait_seconds=JOB_WAIT_SECONDS
    )
    assert out["trial"] and Path(out["output_dir"]).parent == tools.project_root / "assistant_trials"
    job = _run_job(tools)
    assert not job.details["project_run"]
    assert job.result["notice"].startswith("Trial ")
    assert f": preprocess, segment finished in {out['output_dir']}." in job.result["notice"]
    assert not (tools.project_root / "preprocessed").exists()


def test_a_project_run_says_what_it_will_skip_or_overwrite(tools, staged_batch):
    root = tools.project_root
    for folder, name in (("preprocessed", "a_C0_T0001.tif"), ("segmented", "old_cp_masks.tif")):
        (root / folder).mkdir()
        (root / folder / name).write_bytes(b"x")
    (root / ".checkpoints" / "segment").mkdir(parents=True)
    (root / ".checkpoints" / "segment" / "a.done").write_text("{}", encoding="utf-8")
    out = tools.bfs_run_pipeline(["segment"], wait_seconds=0)
    # The masks would be replaced: nothing starts until Claude confirms with force=True.
    assert not out["ok"] and out["started"] is False and out["would_overwrite"] == ["segment"]
    assert background_jobs.get_job(JOB_STAGES["run"], root) is None
    (note,) = out["existing_outputs"]
    assert note.startswith("segment: ") and "1 file(s) checkpointed with the same settings are skipped" in note
    assert "files that run overwrite their outputs" in note
    replaced = tools.bfs_run_pipeline(["segment"], force=True, wait_seconds=0)
    # Segmentation exists, so preprocessing is not added.
    assert replaced["stages"] == ["segment"] and "added_stages" not in replaced
    assert "force=True clears its 1 checkpoint(s)" in replaced["existing_outputs"][0]
    _run_job(tools)
    # With skip-if-exists on, the masks are kept: nothing is replaced, so the run starts unconfirmed.
    update_params_in_csv(tools.session.params_csv, {"seg_skip_if_exists": "True"})
    kept = tools.bfs_run_pipeline(["segment"], wait_seconds=0)
    assert "would_overwrite" not in kept and kept["stages"] == ["segment"]
    assert "seg_skip_if_exists on, so outputs that exist are kept" in kept["existing_outputs"][0]
    _run_job(tools)


def test_stages_that_overwrite_names_only_stages_with_outputs_and_no_skip_setting(tmp_path):
    (tmp_path / "preprocessed").mkdir()
    (tmp_path / "preprocessed" / "a_C0_T0001.tif").write_bytes(b"x")
    stages = ["preprocess", "segment"]
    assert tools_mod.stages_that_overwrite(tmp_path, stages, {}) == ["preprocess"]
    assert tools_mod.stages_that_overwrite(tmp_path, stages, {"denoise_skip_if_exists": "True"}) == []


def test_a_subset_run_into_a_preprocessed_project_says_the_subset_cuts_only_preprocessing(tools, staged_batch):
    """``bfs batch`` segments every image in the scene's preprocessed folder, whatever the subset."""
    root = tools.project_root
    (root / "preprocessed").mkdir()
    (root / "preprocessed" / "a_C0_T0001.tif").write_bytes(b"x")
    out = tools.bfs_run_pipeline(["segment"], timepoints="1-2", wait_seconds=0)
    assert out["stages"] == ["segment"]
    scopes = [n for n in out.get("existing_outputs", []) if n.startswith("subset: ")]
    assert len(scopes) == 1, out
    scope = scopes[0]
    assert f"segment read every image already under {root / 'preprocessed'}" in scope
    assert "separate_trial=True" in scope
    _run_job(tools)
    # Without a subset there is nothing to warn about.
    whole = tools.bfs_run_pipeline(["segment"], force=True, wait_seconds=0)
    assert not [n for n in whole.get("existing_outputs", []) if n.startswith("subset: ")]
    _run_job(tools)
    assert tools_mod.subset_scope_note(root, ["preprocess"]) is None


def test_existing_output_notes_skip_keys_cover_every_skip_if_exists_param(tmp_path):
    assert {k for keys in tools_mod._SKIP_KEYS.values() for k in keys} == set(SKIP_IF_EXISTS_KEYS)
    assert tools_mod.existing_output_notes(tmp_path, ["preprocess", "segment"], force=False, params={}) == []


# ---------------------------------------------------------------- the app's stage list
def test_an_assistant_runs_finished_stages_reach_the_open_tab(tools, staged_batch):
    """The tab was open on another page all along: the run's stages still land, as a page run's would."""
    root = tools.project_root
    at = _bfs_tab(root)
    at.run()
    assert not at.exception, at.exception
    assert not at.session_state["stages_completed"]
    tools.bfs_run_pipeline(["segment"], timepoints="1-2", gpu=False, wait_seconds=JOB_WAIT_SECONDS)
    job = _run_job(tools)
    at.run()
    assert not at.exception, at.exception
    assert {"preprocessing", "segmentation"} <= set(at.session_state["stages_completed"])
    assert at.button(key="nav_segmentation").proto.icon == ":material/check_circle:"
    assert set(load_params_csv(tools.session.params_csv)["stages_completed"].split(",")) >= {
        "preprocessing",
        "segmentation",
    }
    # Applied once, by this script run: the Pipeline page's history has the run.
    assert job.acknowledged
    history = json.loads((root / ".bfs_history.json").read_text(encoding="utf-8"))
    assert history == [
        {"timestamp": history[0]["timestamp"], "stages": ["preprocess", "segment"], "status": "completed"}
    ]
    at.run()
    assert len(json.loads((root / ".bfs_history.json").read_text(encoding="utf-8"))) == 1


def test_a_trial_run_marks_no_project_stage_but_shows_its_folder(tools, staged_batch):
    root = tools.project_root
    at = _bfs_tab(root)
    at.run()
    out = tools.bfs_run_pipeline(["segment"], separate_trial=True, gpu=False, wait_seconds=JOB_WAIT_SECONDS)
    _run_job(tools)
    at.run()
    assert not at.exception, at.exception
    assert not at.session_state["stages_completed"]
    assert not (root / ".bfs_history.json").exists()
    # The stand-in writes no readable masks, so the trial fails QC: a warning, not a clean run's green box.
    assert background_jobs.get_job(JOB_STAGES["run"], root).result["outcome"] == "qc_fail"
    assert not [block for block in at.sidebar.success if "Trial" in block.value]
    (notice,) = [block.value for block in at.sidebar.warning if "Trial" in block.value]
    assert notice.startswith("Claude's pipeline run finished at ")
    assert f"Trial qc_fail: preprocess, segment finished in {out['output_dir']}." in notice


def test_the_sidebar_lists_a_running_assistant_job_and_reruns_when_a_stage_finishes(
    tools, staged_batch, monkeypatch, tmp_path
):
    # Each stage holds until the test releases it: a sleep raced the tab's first run, which on a loaded
    # runner outlasted the preprocess stage and so already saw it finished.
    gate = tmp_path / "stage_gate"
    gate.mkdir()
    monkeypatch.setenv("FAKE_STAGE_GATE", str(gate))
    root = tools.project_root
    at = _bfs_tab(root)
    tools.bfs_run_pipeline(["preprocess", "segment"], wait_seconds=0)
    job = background_jobs.get_job(JOB_STAGES["run"], root)
    try:
        deadline = time.monotonic() + JOB_WAIT_SECONDS
        while job.details.get("stage") is None and time.monotonic() < deadline:
            time.sleep(0.05)
        at.run()
        assert not at.exception, at.exception
        assert any("Claude's pipeline run is running in the background" in block.value for block in at.sidebar.info)
        seen = at.session_state[_sync()._SYNC_KEY]
        assert seen == _sync()._run_token(job), "the tab ran while preprocess was still running"
        (gate / "preprocess").touch()
        while job.details.get("stage") != "segment" and time.monotonic() < deadline:
            time.sleep(0.05)
        # The fragment's check: a finished stage since the last full run asks for an app rerun.
        assert _sync()._run_token(job) != seen
        at.run()
        assert "preprocessing" in at.session_state["stages_completed"]
    finally:
        (gate / "preprocess").touch()
        (gate / "segment").touch()
    _wait(job)


def test_complete_assistant_run_files_a_project_run_and_ignores_a_trial(tmp_path, monkeypatch):
    marked: list[str] = []
    monkeypatch.setattr(_sync(), "add_completed_stage", marked.append)
    trial = background_jobs.JobState(key="t", stage="assistant_run", project_root=tmp_path)
    trial.set_details(project_run=False, stages=["segment"], stages_done=["segment"])
    _sync().complete_assistant_run(trial)
    assert marked == [] and not (tmp_path / ".bfs_history.json").exists()
    run = background_jobs.JobState(key="p", stage="assistant_run", project_root=tmp_path, status="stopped")
    run.set_details(project_run=True, stages=["preprocess", "segment"], stages_done=["preprocess"])
    run.result = {"outcome": "stopped"}
    _sync().complete_assistant_run(run)
    assert marked == ["preprocessing"]
    assert json.loads((tmp_path / ".bfs_history.json").read_text(encoding="utf-8"))[0]["status"] == "stopped"
    run.result = {"outcome": "failed", "returncode": 2}
    run.status = "completed"
    assert _sync()._history_status(run) == "failed: returncode 2"


# ---------------------------------------------------------------- the project folder
@pytest.fixture
def scratch_tools(tmp_path, monkeypatch):
    """Claude on a BFS2 started without a project: the relative scratch folder, from the app's cwd."""
    monkeypatch.chdir(tmp_path)
    csv = Path("project") / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    update_params_in_csv(csv, {"raw": "D:/data/a.nd2", "voxel_xy_um": "0.2"})
    router = assistant.get_router("project", csv)
    router.session.set_run_mode("background")  # bfs_run_pipeline is Claude's own background run
    yield router.tools
    with assistant._lock:
        assistant._routers.clear()
        assistant._moved.clear()


def test_runs_wait_for_a_project_folder_when_bfs2_started_without_one(scratch_tools, tmp_path):
    assert scratch_tools.bfs_status()["project_is_default"] is True
    # A fresh session's AppState holds the scratch folder as an absolute path under the launch folder.
    absolute = AssistantTools(AssistantSession(tmp_path / "project", scratch_tools.session.params_csv))
    assert absolute.bfs_status()["project_is_default"] is True
    named = AssistantTools(AssistantSession(tmp_path / "experiment", scratch_tools.session.params_csv))
    assert named.bfs_status()["project_is_default"] is False
    refused = scratch_tools.bfs_run_pipeline(["preprocess"])
    assert not refused["ok"] and "bfs_set_project" in refused["error"]
    assert "bfs_set_project" in scratch_tools.bfs_tune_grid("seg_nuclei_min_size=10,20")["error"]
    assert "bfs_set_project" in scratch_tools.bfs_optimize_preprocessing()["error"]


def test_a_scratch_folder_that_already_holds_outputs_is_the_users_project(scratch_tools):
    """An install's ``project`` folder the user has been running in must not be abandoned for a new one."""
    seg = Path("project") / "segmented" / "Raw_cpsam" / "a_S0"
    seg.mkdir(parents=True)
    (seg / "a_C0_T0001_cp_masks.tif").write_bytes(b"x")
    assert scratch_tools.bfs_status()["project_is_default"] is False
    refused = scratch_tools.bfs_set_project(str(Path.cwd() / "elsewhere"))
    assert not refused["ok"] and "only the user changes it" in refused["error"]
    assert not Path("elsewhere").exists()


def test_set_project_moves_the_settings_and_the_conversation(scratch_tools, tmp_path):
    session = scratch_tools.session
    session.submit_request("Set up my data", model=None, effort=None)
    session.claude_session_id = "sess-1"
    target = tmp_path / "experiments" / "run1"
    out = scratch_tools.bfs_set_project(str(target))
    assert out["ok"] and out["created"] and out["settings"] == "carried over from the scratch folder"
    params = load_params_csv(target / "configs" / "processing_parameters.csv")
    assert params["voxel_xy_um"] == "0.2" and params["project_root"] == str(target)
    assert session.project_root == target and session.params_csv == target / "configs" / "processing_parameters.csv"
    assert json.loads((target / ".bfs_assistant" / "state.json").read_text(encoding="utf-8"))["requests"]
    assert not (Path("project") / ".bfs_assistant" / "state.json").exists()
    # Claude Code files its conversations by working folder: keep resuming from the old one.
    assert session.cli_workdir == (Path("project") / ".bfs_assistant" / "cli").resolve()
    assert assistant.get_router(target).tools is scratch_tools
    assert assistant.moved_project("project") == str(target)
    assert scratch_tools.bfs_status()["project_is_default"] is False
    again = scratch_tools.bfs_set_project(str(tmp_path / "other"))
    assert not again["ok"] and "only the user changes it" in again["error"]


def test_set_project_keeps_a_folders_own_parameters_and_refuses_bad_paths(scratch_tools, tmp_path):
    assert "absolute" in scratch_tools.bfs_set_project("relative/folder")["error"]
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    assert "is a file" in scratch_tools.bfs_set_project(str(tmp_path / "file.txt"))["error"]
    existing = tmp_path / "existing"
    ensure_default_params(existing / "configs" / "processing_parameters.csv")
    asked = scratch_tools.bfs_set_project(str(existing))
    assert not asked["ok"] and asked["needs_choice"], "a folder's own parameters are never kept or merged silently"
    assert asked["existing_params_csv"] == str(existing / "configs" / "processing_parameters.csv")
    assert {d["name"]: d["prepared"] for d in asked["differing_settings"]} == {
        "raw": "D:/data/a.nd2",
        "voxel_xy_um": "0.2",
    }
    assert "on_existing='keep'" in asked["error"] and "on_existing='merge'" in asked["error"]
    assert scratch_tools.session.project_root == Path("project") and assistant.moved_project("project") is None
    out = scratch_tools.bfs_set_project(str(existing), on_existing="keep")
    assert out["ok"] and not out["created"] and "kept" in out["settings"]
    assert load_params_csv(existing / "configs" / "processing_parameters.csv")["voxel_xy_um"] == ""


def test_the_prompt_tells_claude_to_ask_keep_or_merge():
    from bfs2.ui.assistant.router import SYSTEM_PROMPT

    assert "needs_choice" in SYSTEM_PROMPT and 'on_existing="keep"' in SYSTEM_PROMPT
    assert 'on_existing="merge"' in SYSTEM_PROMPT and "ask the user" in SYSTEM_PROMPT


def test_set_project_merges_the_prepared_settings_into_a_folders_parameters_when_asked(scratch_tools, tmp_path):
    existing = tmp_path / "existing"
    csv = existing / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    update_params_in_csv(csv, {"seg_nuclei_min_size": "5"})
    out = scratch_tools.bfs_set_project(str(existing), on_existing="merge")
    assert out["ok"] and sorted(out["merged_settings"]) == ["raw", "voxel_xy_um"] and "merged in" in out["settings"]
    params = load_params_csv(csv)
    assert (params["raw"], params["voxel_xy_um"], params["seg_nuclei_min_size"]) == ("D:/data/a.nd2", "0.2", "5")
    assert params["project_root"] == str(existing) and scratch_tools.session.params_csv == csv


def test_a_merge_brings_the_file_list_kept_in_the_folder_bfs2_started_on(scratch_tools, tmp_path):
    """Seen live: the merged project's file_list_csv still pointed into BFS2's default folder, which is
    left behind (and may be cleared) once the project moves."""
    listing = tmp_path / "project" / "paths_csv" / "file_list_1.csv"
    listing.parent.mkdir(parents=True)
    listing.write_text("path\nD:/data/a.nd2\n", encoding="utf-8")
    update_params_in_csv(scratch_tools.session.params_csv, {"file_list_csv": str(listing)})
    existing = tmp_path / "existing"
    csv = existing / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    out = scratch_tools.bfs_set_project(str(existing), on_existing="merge")
    assert out["ok"] and "file_list_csv" in out["merged_settings"], out
    carried = Path(load_params_csv(csv)["file_list_csv"])
    assert carried == existing / "paths_csv" / "file_list_1.csv" and carried.read_text(encoding="utf-8").startswith(
        "path"
    )


def test_a_merged_file_list_never_replaces_one_the_folder_keeps(scratch_tools, tmp_path):
    listing = tmp_path / "project" / "paths_csv" / "file_list_1.csv"
    listing.parent.mkdir(parents=True)
    listing.write_text("path\nD:/data/a.nd2\n", encoding="utf-8")
    update_params_in_csv(scratch_tools.session.params_csv, {"file_list_csv": str(listing)})
    existing = tmp_path / "existing"
    ensure_default_params(existing / "configs" / "processing_parameters.csv")
    theirs = existing / "paths_csv" / "file_list_1.csv"
    theirs.parent.mkdir(parents=True)
    theirs.write_text("path\nE:/theirs.nd2\n", encoding="utf-8")
    assert scratch_tools.bfs_set_project(str(existing), on_existing="merge")["ok"]
    carried = Path(load_params_csv(existing / "configs" / "processing_parameters.csv")["file_list_csv"])
    assert carried == existing / "paths_csv" / "file_list_1_1.csv" and "a.nd2" in carried.read_text(encoding="utf-8")
    assert "theirs.nd2" in theirs.read_text(encoding="utf-8"), "the folder's own list is kept"


def test_a_file_list_that_cannot_be_copied_still_finishes_the_merge_and_says_so(scratch_tools, tmp_path):
    listing = tmp_path / "project" / "paths_csv" / "file_list_1.csv"
    listing.parent.mkdir(parents=True)
    listing.write_text("path\nD:/data/a.nd2\n", encoding="utf-8")
    update_params_in_csv(scratch_tools.session.params_csv, {"file_list_csv": str(listing)})
    existing = tmp_path / "existing"
    ensure_default_params(existing / "configs" / "processing_parameters.csv")
    (existing / "paths_csv").write_text("not a folder", encoding="utf-8")
    out = scratch_tools.bfs_set_project(str(existing), on_existing="merge")
    assert out["ok"] and "could not be copied" in out["file_list_note"], out
    params = load_params_csv(existing / "configs" / "processing_parameters.csv")
    assert params["raw"] == "D:/data/a.nd2" and params["project_root"] == str(existing), "the rest is merged"


def test_a_refused_move_leaves_the_folders_parameters_unmerged(scratch_tools, tmp_path):
    existing = tmp_path / "existing"
    csv = existing / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    assistant.get_router(existing, csv)  # its own conversation is open in another tab
    refused = scratch_tools.bfs_set_project(str(existing), on_existing="merge")
    assert not refused["ok"] and "already open" in refused["error"]
    assert load_params_csv(csv)["voxel_xy_um"] == ""


def test_a_failed_copy_leaves_the_conversation_and_the_target_folder_as_they_were(scratch_tools, tmp_path, monkeypatch):
    from bfs2.ui.assistant import session as session_mod

    session = scratch_tools.session
    session.submit_request("Set up my data", model=None, effort=None)
    target = tmp_path / "existing"
    ensure_default_params(target / "configs" / "processing_parameters.csv")
    theirs = target / ".bfs_assistant" / "state.json"
    theirs.parent.mkdir(parents=True)
    theirs.write_text('{"requests": []}', encoding="utf-8")
    (session.state_dir / "dataset_run.csv").write_text("path\nD:/data/a.nd2\n", encoding="utf-8")
    real_copy, calls = session_mod.shutil.copy2, []

    def full_disk_on_the_second_file(source, dest):
        calls.append(dest)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return real_copy(source, dest)

    monkeypatch.setattr(session_mod.shutil, "copy2", full_disk_on_the_second_file)
    out = scratch_tools.bfs_set_project(str(target), on_existing="keep")
    assert not out["ok"] and "No space left on device" in out["error"]
    # Nothing moved: the session, the router registry and the tabs all stay on the scratch folder.
    assert session.project_root == Path("project") and session.state_dir == Path("project") / ".bfs_assistant"
    assert assistant.moved_project("project") is None
    assert assistant.get_router("project").tools is scratch_tools
    assert (Path("project") / ".bfs_assistant" / "state.json").is_file()
    # The folder's own conversation is back in place.
    assert theirs.read_text(encoding="utf-8") == '{"requests": []}'
    # The file this attempt did copy is gone too, so a retry copies everything afresh.
    assert len(calls) == 2 and sorted(p.name for p in theirs.parent.rglob("*")) == ["state.json"]


def test_a_file_the_os_will_not_delete_does_not_undo_a_finished_move(scratch_tools, tmp_path, monkeypatch):
    """Windows keeps an open file locked: removing the old copy is best effort once everything is copied."""
    old_dir = scratch_tools.session.state_dir.resolve()
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / "dataset_run.csv").write_text("path\n", encoding="utf-8")
    real_unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.name == "dataset_run.csv" and self.parent.resolve() == old_dir:
            raise PermissionError(13, "The process cannot access the file")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    target = tmp_path / "analysis"
    out = scratch_tools.bfs_set_project(str(target))
    assert out["ok"], out
    assert scratch_tools.session.project_root == target and assistant.moved_project("project") == str(target)
    assert assistant.get_router(target).tools is scratch_tools
    assert (target / ".bfs_assistant" / "dataset_run.csv").is_file()


def test_set_project_refuses_a_folder_inside_the_assistants_own_folder(scratch_tools):
    inside = scratch_tools.session.state_dir.resolve() / "nested"
    refused = scratch_tools.bfs_set_project(str(inside))
    assert not refused["ok"] and "assistant folder" in refused["error"]
    assert not inside.exists() and scratch_tools.session.project_root == Path("project")


def test_set_project_with_nothing_saved_starts_from_the_defaults(scratch_tools, tmp_path):
    scratch_tools.session.params_csv.unlink()
    out = scratch_tools.bfs_set_project(str(tmp_path / "fresh"))
    assert out["ok"] and out["settings"] == "the defaults: nothing had been saved in the scratch folder"
    assert load_params_csv(tmp_path / "fresh" / "configs" / "processing_parameters.csv")["project_root"] == str(
        tmp_path / "fresh"
    )


def test_set_project_refuses_a_folder_open_in_another_conversation(scratch_tools, tmp_path):
    other = tmp_path / "other"
    assistant.get_router(other, tmp_path / "x.csv")
    refused = scratch_tools.bfs_set_project(str(other))
    assert not refused["ok"] and "already open" in refused["error"]
    assert scratch_tools.session.project_root == Path("project")


def test_the_bfs_tab_follows_the_project_claude_set(scratch_tools, tmp_path, _last_project_file):
    at = AppTest.from_string(MAIN_APP, default_timeout=60)
    at.session_state["project_root"] = "project"
    at.session_state["_project_root_restored"] = True
    at.session_state["current_page"] = "settings"
    at.run()
    assert not at.exception, at.exception
    target = tmp_path / "analysis"
    assert scratch_tools.bfs_set_project(str(target))["ok"]
    assert _sync().assistant_work_changed("project")
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["project_root"] == str(target)
    assert at.text_input(key="sidebar_project_root").value == str(target)
    assert _last_project_file.read_text() == str(target), "the next start must open the project Claude set"
    # Followed once: a user who points this tab back at the scratch folder stays there.
    assert str(Path("project").resolve()) in at.session_state[_sync()._FOLLOWED_KEY]


def test_new_conversation_runs_claude_in_the_projects_own_folder(tmp_path):
    session = AssistantSession(tmp_path / "a", tmp_path / "a.csv")
    session.claude_session_id = "sess-1"
    session.relocate(tmp_path / "b", tmp_path / "b.csv")
    assert session.cli_workdir == (tmp_path / "a" / ".bfs_assistant" / "cli").resolve()
    assert AssistantSession(tmp_path / "b", tmp_path / "b.csv").cli_dir == session.cli_dir
    session.new_conversation()
    assert session.cli_workdir == tmp_path / "b" / ".bfs_assistant" / "cli"


SUMMARY_APP = """
from pathlib import Path
from bfs2.ui.streamlit_app.assistant_sync import render_assistant_run_summary
from bfs2.ui.streamlit_app.background_jobs import JobState

for outcome in ("ok", "qc_fail"):
    job = JobState(key=outcome, stage="assistant_run", project_root=Path("."), status="completed")
    job.result = {"outcome": outcome, "notice": f"Trial {outcome}: segment finished in /data/t."}
    render_assistant_run_summary(job)
render_assistant_run_summary(JobState(key="none", stage="assistant_run", project_root=Path(".")))
"""


def test_the_home_panel_summary_of_a_run_is_its_notice():
    at = AppTest.from_string(SUMMARY_APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    assert [s.value for s in at.success] == ["Trial ok: segment finished in /data/t."]
    assert [w.value for w in at.warning] == ["Trial qc_fail: segment finished in /data/t."]


WINDOW_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import open_claude_window_project
open_claude_window_project()
st.write(st.session_state.get("project_root"))
"""


def test_the_claude_window_follows_the_project_claude_set(scratch_tools, tmp_path):
    target = tmp_path / "analysis"
    assert scratch_tools.bfs_set_project(str(target))["ok"]
    at = AppTest.from_string(WINDOW_APP, default_timeout=30)
    at.query_params["view"] = "claude"
    at.query_params["project"] = str(Path("project").resolve())
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["project_root"] == str(target)
    assert at.query_params["project"] == [str(target)] or at.query_params["project"] == str(target)
