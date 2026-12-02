"""Presets and run provenance: recipes the user validated, run without the assistant, recorded in outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2 import recipes
from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.recipes import RECIPE_PARAM, RUN_ID_ENV, MemoryStore, run_provenance

pytestmark = pytest.mark.unit

FP = {
    "file_type": "ome_tiff",
    "n_channels": 2,
    "channels": ["DAPI", "GFP"],
    "voxel_um": [0.29, 0.108, 0.108],
    "shape_zyx": [4, 32, 32],
    "interval_s": 60.0,
    "objective": None,
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "memory"
    monkeypatch.setenv("BFS_MEMORY_DIR", str(root))
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    return MemoryStore(root)


def _run(store: MemoryStore, *, outcome="ok", recipe=None, min_size="250") -> str:
    run_id = store.new_run_id()
    params = f"Parameter,Value,Stage,Description\nseg_nuclei_min_size,{min_size},segment,d\ndenoise_method,dynamic,denoise,d\n"
    store.record_run(
        {
            "run_id": run_id,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stages": ["preprocess", "segment"],
            "returncode": 0 if outcome == "ok" else 1,
            "outcome": outcome,
            "fingerprint": FP,
            "env": recipes.current_env({}),
            "qc": {"metrics": {"segment": {"num_objects": 5.0}}},
            "recipe": recipe,
        },
        params,
    )
    return run_id


def _validated(store: MemoryStore, name="lumenoid", *, reruns=1, failures=0) -> str:
    recipe_id = store.create_recipe(_run(store), name, notes="H2B nuclei")["recipe_id"]
    store.promote(recipe_id, approved_by="me@ws1")
    for _ in range(reruns):
        _run(store, recipe={"recipe_id": recipe_id, "modified_params": []})
    for _ in range(failures):
        _run(store, outcome="failed", recipe={"recipe_id": recipe_id, "modified_params": []})
    return recipe_id


def _project_csv(tmp_path: Path) -> Path:
    csv = tmp_path / "project" / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    update_params_in_csv(csv, {"raw": "/data/plate2.nd2", "voxel_xy_um": "0.108", "seg_nuclei_min_size": "15"})
    return csv


# ---------------------------------------------------------------------- presets
def test_a_validated_recipe_becomes_a_preset_after_it_runs_cleanly_again(store):
    once = store.create_recipe(_run(store), "only_its_own_run")["recipe_id"]
    store.promote(once, approved_by="me")
    candidate = store.create_recipe(_run(store), "candidate")["recipe_id"]
    _run(store, recipe={"recipe_id": candidate, "modified_params": []})
    failing = _validated(store, "failing", failures=1)
    proven = _validated(store, "proven")
    assert [p["recipe_id"] for p in store.presets()] == [proven]
    (store.root / "config.json").write_text(json.dumps({"preset": {"min_runs_ok": 1, "max_runs_failed": 1}}))
    assert {p["recipe_id"] for p in store.presets()} == {once, failing, proven}


def test_applying_a_preset_sets_processing_settings_and_the_recipe_only(store, tmp_path):
    recipe_id = _validated(store)
    csv = _project_csv(tmp_path)
    changed = store.apply_to_params_csv(recipe_id, csv)
    params = load_params_csv(csv)
    assert changed == ["denoise_method", "seg_nuclei_min_size"]
    assert params["seg_nuclei_min_size"] == "250" and params[RECIPE_PARAM] == recipe_id
    assert params["raw"] == "/data/plate2.nd2" and params["voxel_xy_um"] == "0.108"
    assert list(csv.parent.glob("processing_parameters*.csv")) != [csv], "a backup is kept"
    store.retire(recipe_id)
    with pytest.raises(recipes.RecipeRefused, match="retired"):
        store.apply_to_params_csv(recipe_id, csv)


# ---------------------------------------------------------------------- provenance
def test_provenance_names_the_recipe_and_every_setting_changed_since(store, tmp_path, monkeypatch):
    recipe_id = _validated(store)
    csv = _project_csv(tmp_path)
    assert set(run_provenance(load_params_csv(csv))) == {"params_sha256"}
    store.apply_to_params_csv(recipe_id, csv)
    applied = run_provenance(load_params_csv(csv))
    assert applied["recipe_id"] == recipe_id and applied["recipe_modified_params"] == []
    assert len(applied["recipe_sha256"]) == 16
    update_params_in_csv(csv, {"seg_nuclei_min_size": "300"})
    monkeypatch.setenv(RUN_ID_ENV, "20260924-120000-ws1-abcd")
    edited = run_provenance(load_params_csv(csv))
    assert edited["recipe_modified_params"] == ["seg_nuclei_min_size"]
    assert edited["run_id"] == "20260924-120000-ws1-abcd"
    assert edited["params_sha256"] != applied["params_sha256"]
    assert run_provenance({RECIPE_PARAM: "gone"})["recipe_found"] is False


def test_the_omezarr_store_records_the_run_provenance(tmp_path):
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    position = tmp_path / "Raw" / "plate_S0"
    position.mkdir(parents=True)
    for t in (1, 2):
        tifffile.imwrite(position / f"plate_S0_C0_T{t:04d}.tif", np.ones((4, 16, 16), dtype=np.uint16) * t)
    provenance = {"params_sha256": "0123456789abcdef", "recipe_id": "lumenoid", "recipe_modified_params": []}
    summary = convert_folder(
        input_dir=str(tmp_path / "Raw"),
        output_dir=str(tmp_path / "ZarrOut"),
        workers=1,
        threads=1,
        compression_backend="blosc",
        zarr_format=3,
        run_provenance=provenance,
    )
    assert summary.get("status") != "failed", summary
    [store] = [p for p in (tmp_path / "ZarrOut").rglob("*.zarr") if (p / "zarr.json").exists()]
    attrs = dict(zarr.open_group(str(store), mode="r").attrs)
    assert attrs["ome"]["bfs"]["run"] == provenance


@patch("bfs2.postprocessing.omezarr_converter.convert_folder")
def test_postprocess_hands_the_provenance_to_every_conversion(mock_convert_folder, tmp_path):
    from bfs2.cli import BFS2CLI

    folder = tmp_path / "project" / "preprocessed" / "Raw" / "fileA_S0"
    folder.mkdir(parents=True)
    (folder / "img_C0_T0001.tif").touch()
    provenance = {"params_sha256": "x", "recipe_id": "lumenoid"}
    assert BFS2CLI()._do_postprocess(
        project_path=tmp_path / "project", selected_tiff_targets=["preprocessed"], run_provenance=provenance
    )
    assert [c.kwargs["run_provenance"] for c in mock_convert_folder.call_args_list] == [provenance]


def test_batch_postprocess_records_the_parameters_it_ran_with(tmp_path, store):
    from bfs2.cli import BFS2CLI

    recipe_id = _validated(store)
    csv = _project_csv(tmp_path)
    store.apply_to_params_csv(recipe_id, csv)
    captured: dict = {}
    cli = BFS2CLI()

    def fake_do_postprocess(**kwargs):
        captured.update(kwargs)
        return True

    cli._do_postprocess = fake_do_postprocess  # type: ignore[method-assign]
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stages=["postprocess"],
        params=load_params_csv(csv),
        gpu=False,
        verbose=False,
    )
    assert captured["run_provenance"]["recipe_id"] == recipe_id
    assert captured["run_provenance"]["recipe_modified_params"] == []


# ---------------------------------------------------------------------- CLI
def _bfs(*argv: str) -> None:
    import fire

    from bfs2.cli_entry import BFS2Console

    fire.Fire(BFS2Console(), command=list(argv))


def test_bfs_presets_lists_and_applies_through_the_console(store, tmp_path, capsys):
    _bfs("presets")
    assert "None yet" in capsys.readouterr().out
    recipe_id = _validated(store)
    _bfs("presets")
    out = capsys.readouterr().out
    assert f"{recipe_id}: 2 ch (DAPI, GFP)" in out and "2 run(s) ok" in out
    csv = _project_csv(tmp_path)
    _bfs("presets", "--apply", recipe_id, "--params-csv", str(csv))
    assert "2 setting(s) changed" in capsys.readouterr().out
    assert load_params_csv(csv)[RECIPE_PARAM] == recipe_id
    candidate = store.create_recipe(_run(store), "candidate")["recipe_id"]
    with pytest.raises(ValueError, match="not a preset"):
        _bfs("presets", "--apply", candidate, "--params-csv", str(csv))
    with pytest.raises(ValueError, match="needs --params-csv"):
        _bfs("presets", "--apply", recipe_id)


def test_a_recipe_whose_settings_file_is_gone_is_not_credited(store):
    """A missing recipe CSV read as no settings, so every run counted as an unchanged use of it."""
    recipe_id = _validated(store, reruns=0)
    (store.root / "recipes" / f"{recipe_id}.csv").unlink()
    with pytest.raises(ValueError, match="no parameters file"):
        store.recipe_params(recipe_id)
    assert run_provenance({RECIPE_PARAM: recipe_id}, store)["recipe_found"] is False
    _run(store, recipe={"recipe_id": recipe_id, "recipe_found": False})
    assert store.validation(store.get_recipe(recipe_id))["n_runs_ok"] == 1, "only its own run"
