"""Workflow memory: fingerprints, run logs, recipes Claude may propose but only the user validates."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from bfs2 import recipes as memory
from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.recipes import (
    MemoryStore,
    RecipeRefused,
    compare_fingerprints,
    env_changes,
    fingerprint_from_metadata,
    measure_qc,
    qc_failures,
)
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import JOB_STAGES, AssistantTools
from bfs2.ui.streamlit_app import background_jobs
from tests.test_ui.conftest import JOB_WAIT_SECONDS, expanders

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_host_probes")]

TOL = memory.DEFAULT_CONFIG["match_tolerance"]


def _fp(**overrides):
    fp = {
        "file_type": "ome_tiff",
        "n_channels": 2,
        "channels": ["DAPI", "GFP"],
        "voxel_um": [0.29, 0.108, 0.108],
        "shape_zyx": [4, 32, 32],
        "interval_s": 60.0,
        "objective": None,
    }
    fp.update(overrides)
    return fp


# ---------------------------------------------------------------------- pure functions
def test_the_fingerprint_comes_from_metadata_only():
    meta = SimpleNamespace(
        dims="TCZYX",
        shape=(3, 2, 80, 2048, 1024),
        file_type="nd2",
        n_channels=2,
        channel_names=["640", "488"],
        voxel_size_z_um=0.29,
        voxel_size_y_um=0.108,
        voxel_size_x_um=0.108,
        time_interval_ms=30000.0,
        objective_mag=None,
        objective_na=None,
    )
    fp = fingerprint_from_metadata(meta)
    assert fp["shape_zyx"] == [80, 2048, 1024] and fp["interval_s"] == 30.0 and fp["objective"] is None
    assert (
        memory.describe_fingerprint(fp) == "2 ch (640, 488) | voxel 0.29x0.108x0.108 um | ZYX 80x2048x1024 | every 30 s"
    )


def test_matching_names_every_difference_and_refuses_another_channel_count():
    assert compare_fingerprints(_fp(), _fp(voxel_um=[0.3, 0.108, 0.108]), TOL)["confidence"] == "strong"
    weak = compare_fingerprints(_fp(), _fp(voxel_um=[1.0, 0.108, 0.108], channels=["C0", "C1"]), TOL)
    assert weak["confidence"] == "weak"
    assert any("Z step (um) 0.29 in the recipe, 1 here" in d for d in weak["differences"])
    assert any("channel names" in d for d in weak["differences"])
    assert compare_fingerprints(_fp(), _fp(n_channels=3), TOL)["confidence"] == "none"
    assert compare_fingerprints(_fp(objective="40x/1.2"), _fp(objective="20x/0.8"), TOL)["confidence"] == "none"
    one_sided = compare_fingerprints(_fp(), _fp(interval_s=None), TOL)
    assert one_sided["confidence"] == "weak" and "known on only one side" in one_sided["differences"][0]


def test_environment_changes_are_described_not_hidden(tmp_path):
    now = memory.current_env({})
    assert env_changes(now) == []
    older = {**now, "bfs_version": "0.0.1", "gpu": "RTX 4070"}
    changes = env_changes(older)
    assert f"BFS2 version: 0.0.1 when recorded, {now['bfs_version']} now" in changes
    assert any(c.startswith("GPU: RTX 4070 when recorded") for c in changes)
    warning = memory.env_warning(changes)
    assert "re-optimization" in warning and "0.0.1" in warning
    weights = tmp_path / "nuclei.pt"
    weights.write_bytes(b"a")
    recorded = memory.current_env({"seg_model_nuc": str(weights)})
    assert env_changes(recorded) == []
    weights.write_bytes(b"ab")
    assert any("has changed" in c for c in env_changes(recorded))
    weights.unlink()
    assert any("not found on this machine" in c for c in env_changes(recorded))


def test_qc_thresholds_apply_to_the_stages_that_ran():
    rules = {"segment": {"num_objects": {"min": 5, "max": 100}}}
    assert qc_failures({"segment": {"num_objects": 10.0}}, ["segment"], rules) == []
    assert "below the minimum" in qc_failures({"segment": {"num_objects": 2.0}}, ["segment"], rules)[0]
    assert "above the maximum" in qc_failures({"segment": {"num_objects": 200.0}}, ["segment"], rules)[0]
    assert "not measured" in qc_failures({}, ["preprocess", "segment"], rules)[0]
    assert qc_failures({}, ["preprocess"], rules) == []


def _mask(path: Path, objects: int) -> None:
    arr = np.zeros((2, 8, 8), dtype=np.uint16)
    for i in range(objects):
        arr[0, i, i] = i + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, arr)


def test_qc_reads_at_most_a_sample_of_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "QC_MASKS", 3)
    for i in range(7):
        _mask(tmp_path / "segmented" / f"s{i}_cp_masks.tif", objects=i)
    metrics = measure_qc(tmp_path, ["segment"])["segment"]
    # Evenly spaced: masks 0, 3 and 6.
    assert metrics == {"num_objects": 3.0, "zero_object_masks": 1.0, "masks_measured": 3.0, "masks_total": 7.0}


# ---------------------------------------------------------------------- store
def _run(store: MemoryStore, *, outcome="ok", fingerprint=None, recipe=None, objects=4.0, stamp=None):
    run_id = store.new_run_id()
    run = {
        "run_id": run_id,
        "finished_at": stamp or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stages": ["preprocess", "segment"],
        "returncode": 0 if outcome in ("ok", "qc_fail") else 1,
        "outcome": outcome,
        "fingerprint": _fp() if fingerprint is None else fingerprint,
        "env": memory.current_env({}),
        "qc": {"metrics": {"segment": {"num_objects": objects}}},
        "recipe": recipe,
    }
    store.record_run(run, "Parameter,Value,Stage,Description\nseg_nuclei_min_size,17,segment,d\n")
    return run_id


def test_only_an_ok_run_becomes_a_candidate(tmp_path):
    store = MemoryStore(tmp_path)
    for outcome in ("failed", "qc_fail", "stopped"):
        with pytest.raises(RecipeRefused, match="only a run whose outcome is 'ok'"):
            store.create_recipe(_run(store, outcome=outcome), "x")
    with pytest.raises(RecipeRefused, match="no dataset fingerprint"):
        store.create_recipe(_run(store, fingerprint={}), "x")
    recipe = store.create_recipe(_run(store), "Lumenoid 40x!", notes="z-attenuation above 60 slices")
    assert recipe["recipe_id"] == "lumenoid_40x" and recipe["status"] == "candidate"
    assert store.create_recipe(_run(store), "Lumenoid 40x!")["recipe_id"] == "lumenoid_40x_2"
    assert store.recipe_params("lumenoid_40x") == {"seg_nuclei_min_size": "17"}
    assert "lumenoid_40x | 2 ch (DAPI, GFP)" in (tmp_path / "index.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == memory.DEFAULT_CONFIG
    assert not list(tmp_path.rglob("*.tmp"))


def test_validation_needs_the_user_and_a_run_that_still_passes_qc(tmp_path):
    store = MemoryStore(tmp_path)
    recipe_id = store.create_recipe(_run(store, objects=4.0), "r")["recipe_id"]
    (tmp_path / "config.json").write_text(json.dumps({"qc": {"segment": {"num_objects": {"min": 10}}}}))
    with pytest.raises(RecipeRefused, match="below the minimum 10"):
        store.promote(recipe_id, approved_by="me")
    (tmp_path / "config.json").write_text(json.dumps({"qc": {"segment": {"num_objects": {"min": 1}}}}))
    validated = store.promote(recipe_id, approved_by="me@ws1")
    assert validated["status"] == "validated" and validated["approved_by"] == "me@ws1"
    with pytest.raises(RecipeRefused, match="only a candidate"):
        store.promote(recipe_id, approved_by="me")


def test_run_counts_come_from_the_run_log(tmp_path):
    store = MemoryStore(tmp_path)
    recipe_id = store.create_recipe(_run(store, stamp="2026-09-01T10:00:00"), "r")["recipe_id"]
    _run(store, recipe={"recipe_id": recipe_id, "modified_params": []}, stamp="2026-09-20T10:00:00")
    _run(store, outcome="failed", recipe={"recipe_id": recipe_id, "modified_params": []})
    _run(store, outcome="qc_fail", recipe={"recipe_id": recipe_id, "modified_params": []})
    # Changed settings are not this recipe any more: they do not count for or against it.
    _run(store, outcome="failed", recipe={"recipe_id": recipe_id, "modified_params": ["seg_nuclei_min_size"]})
    stats = store.validation(store.get_recipe(recipe_id))
    assert (stats["n_runs_ok"], stats["n_runs_failed"], stats["n_runs_qc_fail"]) == (2, 1, 1)
    assert stats["last_ok"] == "2026-09-20"


def test_matches_rank_strong_and_validated_first_and_skip_retired(tmp_path):
    store = MemoryStore(tmp_path)
    weak = store.create_recipe(_run(store, fingerprint=_fp(voxel_um=[1.0, 0.108, 0.108])), "weak")["recipe_id"]
    candidate = store.create_recipe(_run(store), "candidate")["recipe_id"]
    validated = store.create_recipe(_run(store), "validated")["recipe_id"]
    store.promote(validated, approved_by="me")
    retired = store.create_recipe(_run(store), "retired")["recipe_id"]
    store.retire(retired)
    store.create_recipe(_run(store, fingerprint=_fp(n_channels=3)), "other_data")
    found = store.match(_fp())
    assert [m["recipe_id"] for m in found] == [validated, candidate, weak]
    assert found[0]["confidence"] == "strong" and found[0]["warning"] is None
    assert found[2]["confidence"] == "weak" and found[2]["differences"]


def test_a_recipe_from_another_environment_carries_a_warning(tmp_path):
    store = MemoryStore(tmp_path)
    run_id = _run(store)
    path = next((tmp_path / "runs").rglob(f"{run_id}.json"))
    run = json.loads(path.read_text(encoding="utf-8"))
    run["env"]["bfs_version"] = "0.0.1"
    path.write_text(json.dumps(run), encoding="utf-8")
    store.create_recipe(run_id, "old")
    [found] = store.match(_fp())
    assert "BFS2 version: 0.0.1 when recorded" in found["warning"] and found["confidence"] == "strong"
    assert "environment changed" in store.index_lines()[0]


def test_known_bad_settings_are_kept_for_the_same_kind_of_data(tmp_path):
    store = MemoryStore(tmp_path)
    run_id = _run(store, outcome="failed")
    entry = store.add_known_bad(run_id, ["seg_nuclei_min_size"], "Merged every nucleus")
    assert entry["params"] == {"seg_nuclei_min_size": "17"}
    assert [e["reason"] for e in store.known_bad(_fp())] == ["Merged every nucleus"]
    assert store.known_bad(_fp(n_channels=4)) == []
    with pytest.raises(ValueError, match="not found"):
        store.add_known_bad(run_id, ["no_such_param"], "x")


def test_an_unreadable_recipe_file_is_skipped(tmp_path):
    store = MemoryStore(tmp_path)
    store.create_recipe(_run(store), "good")
    (tmp_path / "recipes" / "broken.json").write_text("{not json", encoding="utf-8")
    assert [r["recipe_id"] for r in store.recipes()] == ["good"]


def test_the_store_defaults_to_the_user_folder(monkeypatch):
    monkeypatch.delenv("BFS_MEMORY_DIR")
    assert memory.memory_root() == Path.home() / ".bfs" / "memory"


def test_a_recipe_leaves_the_input_channel_roles_calibration_and_crop_box_alone():
    names = memory.recipe_param_names()
    assert {"seg_nuclei_min_size", "denoise_method", "crop_enabled", "track_search_radius"} <= names
    assert not names & {
        "raw",
        "project_root",
        "nuclei_channel_index",
        "voxel_xy_um",
        "crop_z_min",
        "pipeline_run_segment",
    }


# ---------------------------------------------------------------------- tools
@pytest.fixture
def tools(tmp_path):
    project = tmp_path / "project"
    csv = project / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    image = tmp_path / "data" / "plate1.ome.tif"
    image.parent.mkdir()
    tifffile.imwrite(
        image,
        np.zeros((2, 2, 4, 32, 32), dtype=np.uint16),
        ome=True,
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.108,
            "PhysicalSizeY": 0.108,
            "PhysicalSizeZ": 0.29,
            "Channel": {"Name": ["DAPI", "GFP"]},
            "TimeIncrement": 60.0,
            "TimeIncrementUnit": "s",
        },
    )
    update_params_in_csv(csv, {"raw": str(image), "input_mode": "Single Path"})
    session = AssistantSession(project, csv)
    return AssistantTools(session)


@pytest.fixture
def fake_batch(monkeypatch, tmp_path):
    """bfs batch stand-in: writes a mask with FAKE_BFS_OBJECTS objects when segmenting, exits FAKE_BFS_EXIT."""
    script = tmp_path / "fake_bfs.py"
    script.write_text(
        "import os, sys, pathlib\nimport numpy as np, tifffile\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "stages = sys.argv[sys.argv.index('--stages') + 1].split(',')\n"
        "if 'segment' in stages:\n"
        "    mask = np.zeros((2, 8, 8), dtype=np.uint16)\n"
        "    for i in range(int(os.environ.get('FAKE_BFS_OBJECTS', '3'))):\n"
        "        mask[0, i, i] = i + 1\n"
        "    (out / 'segmented').mkdir(parents=True, exist_ok=True)\n"
        "    tifffile.imwrite(out / 'segmented' / 'plate1_S0_T0001_cp_masks.tif', mask)\n"
        "print('run id', os.environ.get('BFS_RUN_ID', ''), flush=True)\n"
        "code = int(os.environ.get('FAKE_BFS_EXIT', '0'))\n"
        "print('Error [segment] plate1: out of memory' if code else 'ok', flush=True)\n"
        "print(f'Batch Complete: {1 - code}/1 succeeded, {code} failed', flush=True)\n"
        "sys.exit(code)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tools_mod, "_batch_command", lambda: [sys.executable, str(script)])
    # These tests are about the run log, not the setup: the preflight gate has its own tests.
    monkeypatch.setattr(tools_mod.AssistantTools, "preflight_gate", lambda self, stages, output_dir=None: None)


def _run_trial(tools, name="t"):
    tools.session.set_run_mode("background")  # a trial is Claude's own run
    out = tools.bfs_run_pipeline(["segment"], max_files=1, trial_name=name, wait_seconds=JOB_WAIT_SECONDS)
    assert out["status"] == "completed", out
    return out["result"]


def test_every_run_is_logged_with_its_outcome(tools, fake_batch, monkeypatch):
    ok = _run_trial(tools)
    assert ok["outcome"] == "ok" and ok["qc_metrics"]["segment"]["num_objects"] == 3.0
    run = MemoryStore().get_run(ok["run_id"])
    assert run["fingerprint"]["channels"] == ["DAPI", "GFP"] and run["stages"] == ["preprocess", "segment"]
    assert run["summary_line"] == "Batch Complete: 1/1 succeeded, 0 failed"
    assert MemoryStore().run_params(ok["run_id"])["raw"].endswith("plate1.ome.tif")
    files = next(MemoryStore().root.glob(f"runs/*/{ok['run_id']}.files.csv"))
    assert "plate1.ome.tif" in files.read_text(encoding="utf-8"), "the file list it read, for bfs recipes export"
    monkeypatch.setenv("FAKE_BFS_OBJECTS", "0")
    empty = _run_trial(tools, "empty")
    assert empty["outcome"] == "qc_fail" and "below the minimum" in empty["qc_failures"][0]
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    failed = _run_trial(tools, "failed")
    assert failed["outcome"] == "failed"
    assert MemoryStore().get_run(failed["run_id"])["errors"] == ["Error [segment] plate1: out of memory"]


def test_a_run_whose_preprocessing_has_no_step_enabled_says_it_was_skipped(tools, fake_batch, monkeypatch):
    """Seen live: Claude read an all-off preprocessing as "processed no channels" and blamed it."""
    skipped = _run_trial(tools)
    assert skipped["preprocessing"]["skipped"] is True and skipped["preprocessing"]["steps_enabled"] == []
    assert "no preprocessing steps are enabled" in skipped["preprocessing"]["note"]
    update_params_in_csv(tools.session.params_csv, {"denoise_enabled": "True", "blackref_enabled": "True"})
    ran = _run_trial(tools, "denoised")
    assert ran["preprocessing"] == {"steps_enabled": ["black reference", "denoise"]}

    # A failed run must not hear that staging the raw images went as expected.
    update_params_in_csv(tools.session.params_csv, {"denoise_enabled": "False", "blackref_enabled": "False"})
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    failed = _run_trial(tools, "failed")
    assert failed["outcome"] == "failed" and failed["preprocessing"]["skipped"] is True
    assert "not a failure" not in failed["preprocessing"]["note"]
    assert "did not finish" in failed["preprocessing"]["note"]


def test_a_saved_recipe_is_found_applied_and_credited_in_a_fresh_session(tools, fake_batch):
    source = _run_trial(tools)
    refused = tools.bfs_propose_recipe("20000101-000000-nohost-0000", "x")
    assert not refused["ok"]
    saved = tools.bfs_propose_recipe(source["run_id"], "Plate lumenoids", notes="3D flows")
    assert saved["ok"] and saved["status"] == "candidate"
    recipe_id = saved["recipe_id"]
    MemoryStore().promote(recipe_id, approved_by="me")

    # A fresh project, as in a later session: the recipe is found and applied.
    later = AssistantTools(
        AssistantSession(tools.project_root.parent / "later", tools.project_root.parent / "later.csv")
    )
    ensure_default_params(later.session.params_csv)
    update_params_in_csv(later.session.params_csv, {"raw": load_params_csv(tools.session.params_csv)["raw"]})
    update_params_in_csv(later.session.params_csv, {"seg_nuclei_min_size": "99", "denoise_method": "dynamic"})
    found = later.bfs_find_recipe()
    assert found["ok"] and found["matches"][0]["recipe_id"] == recipe_id
    assert found["matches"][0]["confidence"] == "strong" and found["matches"][0]["status"] == "validated"
    detail = later.bfs_get_recipe(recipe_id)
    assert {c["name"] for c in detail["changes_to_current"]} == {"seg_nuclei_min_size", "denoise_method"}
    applied = later.bfs_apply_recipe(recipe_id)
    assert applied["ok"] and sorted(applied["changed"]) == ["denoise_method", "seg_nuclei_min_size"]
    params = load_params_csv(later.session.params_csv)
    assert params["denoise_method"] == "selfcal" and params["raw"].endswith("plate1.ome.tif")
    assert params["recipe_id"] == recipe_id, "recorded with the settings, for every later run"

    credited = _run_trial(later)
    assert credited["recipe"] == {"recipe_id": recipe_id, "modified_params": []}
    update_params_in_csv(later.session.params_csv, {"seg_nuclei_min_size": "25"})
    adjusted = _run_trial(later, "adjusted")
    assert adjusted["recipe"]["modified_params"] == ["seg_nuclei_min_size"]
    stats = MemoryStore().validation(MemoryStore().get_recipe(recipe_id))
    assert stats["n_runs_ok"] == 2, "its own run and the unmodified one; the adjusted run is not this recipe"


def test_a_run_of_a_recipe_whose_settings_file_is_gone_is_not_credited(tools, fake_batch):
    """With the recipe's CSV missing, every setting read as unchanged and the run counted as a use."""
    source = _run_trial(tools)
    recipe_id = tools.bfs_propose_recipe(source["run_id"], "lumenoid")["recipe_id"]
    MemoryStore().promote(recipe_id, approved_by="me")
    assert tools.bfs_apply_recipe(recipe_id)["ok"]
    (MemoryStore().root / "recipes" / f"{recipe_id}.csv").unlink()
    orphaned = _run_trial(tools, "orphaned")
    assert orphaned["recipe"] == {"recipe_id": recipe_id, "recipe_found": False}
    assert MemoryStore().get_run(orphaned["run_id"])["recipe"]["recipe_found"] is False
    assert MemoryStore().validation(MemoryStore().get_recipe(recipe_id))["n_runs_ok"] == 1, "only its own run"


def test_known_bad_settings_come_back_with_the_lookup(tools, fake_batch, monkeypatch):
    monkeypatch.setenv("FAKE_BFS_EXIT", "1")
    failed = _run_trial(tools)
    marked = tools.bfs_mark_known_bad(failed["run_id"], ["seg_nuclei_min_size"], "Out of memory at this size")
    assert marked["ok"]
    found = tools.bfs_find_recipe()
    assert found["matches"] == [] and "No saved recipe" in found["note"]
    assert found["known_bad"][0]["reason"] == "Out of memory at this size"


def test_the_prompt_carries_the_recipe_index(tools):
    from bfs2.ui.assistant.router import build_prompt

    request = {"text": "hello"}
    assert "Saved recipes: none yet" in build_prompt(request, tools.session)
    store = MemoryStore()
    store.create_recipe(_run(store), "lumenoid")
    prompt = build_prompt(request, tools.session)
    assert "- lumenoid | 2 ch (DAPI, GFP)" in prompt and "candidate" in prompt
    assert "Recipe these settings came from: none" in prompt


def test_bfs_get_recipe_hands_on_guidance_only_from_a_shipped_recipe(tools):
    store = MemoryStore()
    taught = memory.library_root() / "taught"
    taught.mkdir(parents=True)
    (taught / "params.csv").write_text(
        "Parameter,Value,Stage,Description\nseg_nuclei_min_size,17,segment,d\n", encoding="utf-8"
    )
    (taught / "recipe.json").write_text(
        json.dumps({"status": "draft", "guidance": ["Check the masks in XZ."]}), encoding="utf-8"
    )
    assert tools.bfs_get_recipe("taught")["recipe"]["guidance"] == ["Check the masks in XZ."]
    own_id = store.create_recipe(_run(store), "lumenoid")["recipe_id"]
    path = store.root / "recipes" / f"{own_id}.json"
    path.write_text(
        json.dumps(
            {**json.loads(path.read_text(encoding="utf-8")), "source": "shipped", "guidance": ["Hand-written."]}
        ),
        encoding="utf-8",
    )
    assert tools.bfs_get_recipe(own_id)["recipe"]["guidance"] == []


def test_the_memory_tools_are_registered():
    assert {
        "bfs_find_recipe",
        "bfs_get_recipe",
        "bfs_apply_recipe",
        "bfs_propose_recipe",
        "bfs_mark_known_bad",
    } <= set(AssistantTools.TOOL_NAMES)
    assert "bfs_promote_recipe" not in AssistantTools.TOOL_NAMES, "only the user validates a recipe"


def test_a_run_whose_log_cannot_be_written_still_reports(tools, fake_batch, monkeypatch):
    def unwritable(self, run, params_text, files_text=None):
        raise PermissionError("read-only share")

    monkeypatch.setattr(MemoryStore, "record_run", unwritable)
    result = _run_trial(tools)
    assert result["returncode"] == 0 and "not logged" in result["memory_error"]
    job = background_jobs.get_job(JOB_STAGES["run"], tools.project_root)
    assert job.status == "completed"


# ---------------------------------------------------------------------- Claude window
def test_the_user_validates_a_candidate_in_the_claude_window(tmp_path, monkeypatch):
    import getpass

    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(getpass, "getuser", lambda: "reviewer")

    from bfs2.ui import assistant
    from tests.test_ui.test_assistant_panel import PANEL_APP, StubRouter

    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    router = StubRouter(AssistantSession(tmp_path, csv))
    key = str(Path(tmp_path).resolve())
    assistant._routers[key] = router  # type: ignore[assignment]
    store = MemoryStore()
    good = store.create_recipe(_run(store), "good")["recipe_id"]
    weak = store.create_recipe(_run(store, objects=0.0), "weak")["recipe_id"]
    try:
        at = AppTest.from_string(PANEL_APP, default_timeout=30)
        at.query_params["view"] = "claude"
        at.query_params["project"] = str(tmp_path)
        at.run()
        assert not at.exception
        assert any(e.label == "Recipes (2, 2 to review)" for e in expanders(at))
        at.selectbox(key="assistant_recipe_choice").set_value(weak).run()
        at.button(key="assistant_recipe_validate").click().run()
        assert any("was not validated" in e.value and "below the minimum" in e.value for e in at.error)
        assert store.get_recipe(weak)["status"] == "candidate"
        at.selectbox(key="assistant_recipe_choice").set_value(good).run()
        at.button(key="assistant_recipe_validate").click().run()
        assert store.get_recipe(good)["status"] == "validated"
        assert store.get_recipe(good)["approved_by"] == "reviewer", "the user's name, never user@host"
        at.button(key="assistant_recipe_retire").click().run()
        assert store.get_recipe(good)["status"] == "retired"
        assert any(e.label == "Recipes (1, 1 to review)" for e in expanders(at))
    finally:
        assistant._routers.pop(key, None)


def test_the_batch_run_is_told_its_run_id_so_its_outputs_name_it(tools, fake_batch):
    result = _run_trial(tools)
    assert f"run id {result['run_id']}" in Path(result["log"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------------- Pipeline page presets
PRESET_APP = "from bfs2.ui.streamlit_app.pages.pipeline import render_presets\nrender_presets()\n"


def test_a_preset_is_applied_from_the_pipeline_page(tmp_path):
    from streamlit.testing.v1 import AppTest

    store = MemoryStore()
    recipe_id = store.create_recipe(_run(store), "proven")["recipe_id"]
    store.promote(recipe_id, approved_by="me")
    _run(store, recipe={"recipe_id": recipe_id, "modified_params": []})
    store.create_recipe(_run(store), "not_yet")  # a candidate is not a preset
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    update_params_in_csv(csv, {"raw": "/data/plate2.nd2", "seg_nuclei_min_size": "15"})
    at = AppTest.from_string(PRESET_APP, default_timeout=30)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params_project_root"] = str(tmp_path)
    at.session_state["params_csv_path"] = csv
    at.session_state["params"] = load_params_csv(csv)
    at.run()
    assert not at.exception
    assert [e.label for e in at.expander] == ["Presets (1)"]
    table = at.dataframe[0].value
    assert table.to_dict("records") == [{"Setting": "seg_nuclei_min_size", "Now": "15", "Preset": "17"}]
    at.button(key="pipeline_preset_apply").click().run()
    assert not at.exception
    params = load_params_csv(csv)
    assert params["seg_nuclei_min_size"] == "17" and params["recipe_id"] == recipe_id
    assert params["raw"] == "/data/plate2.nd2"
    assert at.session_state["params"]["recipe_id"] == recipe_id
    assert any("Applied proven: 1 setting(s) changed" in m.value for m in at.success)
    assert at.expander[0].label == f"Presets (1); settings from {recipe_id}"
