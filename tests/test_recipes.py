"""Presets and run provenance: recipes the user validated, run without the assistant, recorded in outputs."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2 import recipes
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.recipes import LIBRARY_ENV, RECIPE_PARAM, RUN_ID_ENV, MemoryStore, run_provenance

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
    monkeypatch.setenv(LIBRARY_ENV, str(tmp_path / "library"))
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


@pytest.mark.parametrize(
    ("combine_time", "workers"),
    [(False, 1), (False, 2), (True, 1)],
    ids=["per-file", "per-file-parallel", "time-combined"],
)
def test_loose_files_record_the_run_provenance_too(tmp_path, combine_time, workers):
    """TIFFs directly in the input folder skip the position route; their stores carry the run record as well."""
    import zarr

    from bfs2.postprocessing.omezarr_converter import convert_folder

    raw = tmp_path / "Raw"
    raw.mkdir()
    for t in (1, 2):
        tifffile.imwrite(raw / f"plate_C0_T{t:04d}.tif", np.ones((4, 16, 16), dtype=np.uint16) * t)
    provenance = {"params_sha256": "0123456789abcdef", "recipe_id": "lumenoid", "recipe_modified_params": []}
    summary = convert_folder(
        input_dir=str(raw),
        output_dir=str(tmp_path / "ZarrOut"),
        preserve_structure=False,
        combine_time=combine_time,
        workers=workers,
        threads=1,
        compression_backend="blosc",
        zarr_format=3,
        run_provenance=provenance,
    )
    assert summary.get("status") != "failed", summary
    stores = [p for p in (tmp_path / "ZarrOut").rglob("*.zarr") if (p / "zarr.json").exists()]
    if combine_time:  # the per-timepoint stores are intermediates; the combined series is the output
        stores = [p for p in stores if "_T" not in p.name]
    assert stores
    for store in stores:
        assert dict(zarr.open_group(str(store), mode="r").attrs)["ome"]["bfs"]["run"] == provenance, store.name


def test_the_typed_postprocess_defaults_match_the_registry():
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.parameter_schema import PostprocessParameters

    registry = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    assert str(PostprocessParameters().post_z_chunk) == registry["post_z_chunk"]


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


# ---------------------------------------------------------------------- shipped recipes
S3 = "s3://example-bucket/plates/plate1.nd2"


def _url_run(store: MemoryStore, *, inputs=(S3,), extra: str = "", trial: bool = False) -> str:
    """A logged run that read ``inputs`` and holds dataset settings beside the processing ones."""
    run_id = store.new_run_id()
    params = (
        "Parameter,Value,Stage,Description\nseg_nuclei_min_size,250,segment,d\ndenoise_method,dynamic,denoise,d\n"
        "nuclei_channel_index,1,io,d\nvoxel_xy_um,0.108,metadata,d\nproject_root,/home/me/proj,io,d\n" + extra
    )
    store.record_run(
        {
            "run_id": run_id,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stages": ["preprocess", "segment"],
            "returncode": 0,
            "outcome": "ok",
            "trial": trial,
            "fingerprint": FP,
            "env": recipes.current_env({}),
            "qc": {"metrics": {"segment": {"num_objects": 5.0}}},
        },
        params,
        "path,selected\n" + "".join(f"{p},True\n" for p in inputs),
    )
    return run_id


def _validated_url_recipe(store: MemoryStore, **kwargs) -> str:
    recipe_id = store.create_recipe(_url_run(store, **kwargs), "plate lumenoids")["recipe_id"]
    store.promote(recipe_id, approved_by="me@ws1")
    return recipe_id


def test_an_exported_recipe_ships_its_settings_dataset_and_evidence(store, tmp_path):
    plugin_rows = (
        "plugin_cell_sorting_kinetics_neighbor_distance,30,plugins,d\n"
        "plugin_cell_sorting_kinetics_classification_file,/home/me/proj/predictions.csv,plugins,d\n"
    )
    recipe_id = _validated_url_recipe(store, extra=plugin_rows)
    _run(store, recipe={"recipe_id": recipe_id, "modified_params": []})
    folder = store.export(recipe_id, "lumenoid-example")
    shipped = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    assert shipped["status"] == "validated" and shipped["revision"] == 1 and shipped["exported_from"] == recipe_id
    assert shipped["dataset"]["uris"] == [S3] and shipped["validation"]["n_runs_ok"] == 2
    assert shipped["expected"]["qc"] == {"segment": {"num_objects": 5.0}}
    assert load_params_csv(folder / "params.csv") == {
        "denoise_method": "dynamic",
        "seg_nuclei_min_size": "250",
        "plugin_cell_sorting_kinetics_neighbor_distance": "30",
    }
    example = load_params_csv(folder / "example_params.csv")
    assert example == {"nuclei_channel_index": "1", "voxel_xy_um": "0.108"}, (
        "no project path, no method setting, and not the plugin's input file of the project it ran in"
    )
    assert store.export(recipe_id, "lumenoid-example") == folder
    assert json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["revision"] == 2


def test_an_export_that_would_not_run_elsewhere_is_refused(store):
    candidate = store.create_recipe(_url_run(store), "not yet")["recipe_id"]
    with pytest.raises(recipes.RecipeRefused, match="validate it"):
        store.export(candidate, "x")
    local = _validated_url_recipe(store, inputs=("/data/plate1.nd2",))
    with pytest.raises(recipes.RecipeRefused, match="cannot be read on another machine"):
        store.export(local, "x")
    relative = _validated_url_recipe(store, inputs=("data/plate1.nd2",))
    with pytest.raises(recipes.RecipeRefused, match="cannot be read on another machine"):
        store.export(relative, "x")
    no_inputs = _validated_url_recipe(store, inputs=())  # a file list with only its header
    with pytest.raises(recipes.RecipeRefused, match="empty file list"):
        store.export(no_inputs, "x")
    blackref = _validated_url_recipe(store, extra="br_path,D:\\refs\\dark.tif,preprocessing,d\n")
    with pytest.raises(recipes.RecipeRefused, match="br_path"):
        store.export(blackref, "x")
    assert (store.export(blackref, "x", drop=["br_path"]) / "recipe.json").is_file()
    assert not (store.library / "y").exists()


MODEL_URL = f"https://example-bucket.s3.amazonaws.com/models/H2B_3D_compare_cpdino#sha256={'6' * 64}"
# A Google Cloud Storage V4 signed URL's query and an Azure SAS token: both grant access through the URL.
GCS_V4_SIGNING = (
    "X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=reader%40example.iam.gserviceaccount.com%2F20261118"
    "%2Fauto%2Fstorage%2Fgoog4_request&X-Goog-Date=20261118T000000Z&X-Goog-Expires=900"
    "&X-Goog-SignedHeaders=host&X-Goog-Signature=0a1b2c"
)
AZURE_SAS = "sv=2022-11-02&se=2026-12-01T00%3A00%3A00Z&sr=b&sp=r&sig=c2lnbmF0dXJl%3D"


def test_an_export_ships_a_model_url_and_prepare_hands_it_to_the_reader(store, tmp_path):
    """The recipes' custom Cellpose weights reach a reader as a URL segmentation downloads."""
    models = f"seg_model_nuc,{MODEL_URL},segment,d\nseg_model_cyto,cpdino,segment,d\n"
    folder = store.export(_validated_url_recipe(store, extra=models), "lumenoid-example")
    assert load_params_csv(folder / "params.csv")["seg_model_nuc"] == MODEL_URL
    made = store.prepare_project("lumenoid-example", tmp_path / "reader")
    params = load_params_csv(Path(made["params_csv"]))
    assert params["seg_model_nuc"] == MODEL_URL and params["seg_model_cyto"] == "cpdino"


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("models/segmentation_models/nuclei/H2B.pth", "names a weights file on this machine"),
        ("https://example-bucket.s3.amazonaws.com/models/H2B?X-Amz-Signature=abc", "presigned"),
        ("https://example.org/models/H2B#sha256=abc", "64 hex"),
        ("gs://example-bucket/models/H2B", "scheme"),
        ("H2B_finetuned", "not a Cellpose built-in"),
        ("https://reader:pw@example.org/models/H2B", "user name or password"),
        ("https:///models/H2B", "names no host"),
        (f"https://storage.googleapis.com/example-bucket/models/H2B?{GCS_V4_SIGNING}", "presigned"),
        (f"https://example.blob.core.windows.net/models/H2B?{AZURE_SAS}", "presigned"),
    ],
)
def test_an_export_refuses_a_model_setting_a_reader_cannot_load(store, value, match):
    recipe_id = _validated_url_recipe(store, extra=f"seg_model_nuc,{value},segment,d\n")
    with pytest.raises(recipes.RecipeRefused, match=match):
        store.export(recipe_id, "x")
    assert not (store.library / "x").exists()


@pytest.mark.parametrize(
    ("value", "loads"),
    [
        ("", True),
        ("cpsam", True),
        ("cpdino-vitb", True),
        (MODEL_URL, True),
        ("s3://example-bucket/models/cpsam_20250930_083829", True),
        ("/models/H2B.pth", False),
        ("C:\\models\\H2B.pth", False),
        ("H2B.pth", False),
        ("nuclei/H2B", False),
        ("H2B_finetuned", False),  # an extensionless weights file, not a built-in
        ("nuclei", False),  # a Cellpose 3 name; Cellpose 4 would substitute its default
        ("https://reader:pw@example.org/models/H2B", False),
        ("https://example.org/models/H2B?version=2", True),
    ],
)
def test_a_model_setting_loads_elsewhere_only_as_a_built_in_name_or_a_weights_url(value, loads):
    assert (recipes.model_setting_problem(value) is None) is loads


def test_a_shipped_recipe_is_found_applied_and_read_only(store, tmp_path):
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    other = MemoryStore(tmp_path / "another_workstation", library=store.library)
    shipped = other.get_recipe("lumenoid-example")
    assert shipped["source"] == "shipped" and [r["recipe_id"] for r in other.recipes()] == ["lumenoid-example"]
    [match] = other.match(FP)
    assert match["source"] == "shipped" and match["status"] == "validated" and match["confidence"] == "strong"
    assert [p["recipe_id"] for p in other.presets()] == [], "one run: below the preset rule"
    csv = _project_csv(tmp_path)
    assert other.apply_to_params_csv("lumenoid-example", csv) == ["denoise_method", "seg_nuclei_min_size"]
    assert run_provenance(load_params_csv(csv), other)["recipe_modified_params"] == []
    _run(other, recipe={"recipe_id": "lumenoid-example", "modified_params": []})
    assert other.validation(shipped)["n_runs_ok"] == 2, "the author's run plus this workstation's"
    assert [p["recipe_id"] for p in other.presets()] == ["lumenoid-example"]
    with pytest.raises(recipes.RecipeRefused, match="read-only"):
        other.promote("lumenoid-example", approved_by="me")
    with pytest.raises(recipes.RecipeRefused, match="read-only"):
        other.retire("lumenoid-example")
    assert (folder / "recipe.json").is_file()


def test_prepare_makes_a_runnable_project_from_a_shipped_recipe(store, tmp_path):
    store.export(_validated_url_recipe(store), "lumenoid-example")
    project = tmp_path / "reader" / "lumenoid"
    made = store.prepare_project("lumenoid-example", project)
    params = load_params_csv(Path(made["params_csv"]))
    assert params["seg_nuclei_min_size"] == "250" and params["nuclei_channel_index"] == "1"
    assert params["project_root"] == str(project.resolve()) and params["recipe_id"] == "lumenoid-example"
    assert params["input_mode"] == "CSV File of Paths" and params["file_list_csv"] == made["file_list_csv"]
    assert S3 in Path(made["file_list_csv"]).read_text(encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="already exists"):
        store.prepare_project("lumenoid-example", project)
    assert store.prepare_project("lumenoid-example", project, force=True)["status"] == "validated"
    own = _validated(store, "mine")
    with pytest.raises(recipes.RecipeRefused, match="not a shipped recipe"):
        store.prepare_project(own, tmp_path / "other")


def test_prepare_writes_the_one_scene_and_the_full_file_list(store, tmp_path):
    """The settings name the one-scene list (the test run); the full list sits beside it for the real run."""
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    first_export = (folder / recipes.FULL_FILE_LIST).read_text(encoding="utf-8")
    assert first_export == (folder / "file_list.csv").read_text(encoding="utf-8"), "a first export seeds the full list"
    curated = f"path,selected\n{S3},True\ns3://example-bucket/plates/more.nd2,True\n"
    (folder / recipes.FULL_FILE_LIST).write_text(curated, encoding="utf-8")
    store.export(_validated_url_recipe(store), "lumenoid-example")
    assert (folder / recipes.FULL_FILE_LIST).read_text(encoding="utf-8") == curated, "a re-export keeps it"
    every_scene = "path,selected,scene\n" + "".join(f"{S3},True,{s}\n" for s in range(3))
    (folder / recipes.FULL_FILE_LIST).write_text(every_scene, encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="does not hold"):
        store.export(_validated_url_recipe(store), "lumenoid-example")  # the run read every scene, not three
    stale = "path,selected,scene\ns3://example-bucket/plates/older.nd2,True,0\n"
    (folder / recipes.FULL_FILE_LIST).write_text(stale, encoding="utf-8")
    params_before = (folder / "params.csv").read_text(encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match=f"does not hold .*{S3}"):
        store.export(_validated_url_recipe(store), "lumenoid-example")
    assert (folder / recipes.FULL_FILE_LIST).read_text(encoding="utf-8") == stale, "a refused export writes nothing"
    assert (folder / "params.csv").read_text(encoding="utf-8") == params_before
    (folder / recipes.FULL_FILE_LIST).write_text(every_scene, encoding="utf-8")
    made = store.prepare_project("lumenoid-example", tmp_path / "p")
    assert Path(made["file_list_full_csv"]).read_text(encoding="utf-8") == every_scene
    assert load_params_csv(Path(made["params_csv"]))["file_list_csv"] == made["file_list_csv"]
    assert store.example_inputs("lumenoid-example", full=True) == [S3]
    Path(made["params_csv"]).unlink()
    Path(made["file_list_csv"]).unlink()
    with pytest.raises(recipes.RecipeRefused, match="file_list_full.csv already exists"):
        store.prepare_project("lumenoid-example", tmp_path / "p")
    (folder / recipes.FULL_FILE_LIST).unlink()
    assert store.prepare_project("lumenoid-example", tmp_path / "q")["file_list_full_csv"] is None
    with pytest.raises(recipes.RecipeRefused, match="ships no file_list_full.csv"):
        store.example_inputs("lumenoid-example", full=True)


def _add_example(folder: Path, examples: list[dict]) -> None:
    descriptor = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    descriptor["dataset"]["examples"] = examples
    (folder / "recipe.json").write_text(json.dumps(descriptor), encoding="utf-8")


def test_a_named_example_is_prepared_as_its_own_project_with_its_overrides(store, tmp_path):
    """Another dataset with another channel order runs the same settings from its own project."""
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    other = "s3://example-bucket/plates/other.nd2"
    (folder / "file_list_other.csv").write_text(f"path,scene\n{other},0\n{other},1\n", encoding="utf-8")
    (folder / "example_params_other.csv").write_text(
        "Parameter,Value,Stage,Description\nnuclei_channel_index,3,io,d\nvoxel_z_um,0.5,metadata,d\n", encoding="utf-8"
    )
    _add_example(
        folder,
        [
            {"name": "same-settings", "file_list": "file_list.csv", "description": "the test scene again"},
            {
                "name": "other",
                "file_list": "file_list_other.csv",
                "settings": "example_params_other.csv",
                "stages": ["preprocess"],
                "description": "another plate",
            },
        ],
    )
    project = tmp_path / "p"
    made = store.prepare_project("lumenoid-example", project)
    same, ex = made["examples"]
    assert (
        Path(same["params_csv"])
        == project.resolve() / "examples" / "same-settings" / "configs" / "processing_parameters.csv"
    )
    assert same["stages"] == store.shipped("lumenoid-example")["stages"], "an example without stages runs the recipe's"
    params = load_params_csv(Path(ex["params_csv"]))
    main = load_params_csv(Path(made["params_csv"]))
    assert params["nuclei_channel_index"] == "3" and params["voxel_z_um"] == "0.5", "the overrides apply"
    assert main["nuclei_channel_index"] == "1", "and only to that example"
    assert params["seg_nuclei_min_size"] == main["seg_nuclei_min_size"] == "250", "the recipe's settings still apply"
    assert params["file_list_csv"] == ex["file_list_csv"] and params["project_root"] == str(
        Path(ex["params_csv"]).parents[1]
    )
    assert Path(ex["file_list_csv"]).read_text(encoding="utf-8").count(other) == 2 and ex["stages"] == ["preprocess"]
    for made_example in (same, ex):
        ticks = load_params_csv(Path(made_example["params_csv"]))
        assert [s for s in PIPELINE_STAGES if ticks[f"pipeline_run_{s}"] == "True"] == made_example["stages"], (
            "Run Pipeline runs the example's own stages, else the recipe's"
        )
    assert store.example_inputs("lumenoid-example", example="other") == [other]
    with pytest.raises(recipes.RecipeRefused, match="already exists"):
        store.prepare_project("lumenoid-example", project)
    with pytest.raises(recipes.RecipeRefused, match="no example 'missing'"):
        store.example_inputs("lumenoid-example", example="missing")


@pytest.mark.parametrize(
    "full, test, covered",
    [
        (
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "120"},
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "30"},
            True,
        ),
        (
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "20"},
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "30"},
            False,
        ),
        ({"path": S3, "scene": "0"}, {"path": S3, "scene": "1"}, False),
        ({"path": S3, "scene": "0", "selected": "True"}, {"path": S3, "selected": "True"}, False),
        ({"path": S3, "selected": "True"}, {"path": S3, "selected": "True"}, True),
        # A full row naming no scene reads every scene, so it holds the test's scene 0; its frames still count.
        (
            {"path": S3, "tp_start": "1", "tp_end": "120"},
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "30"},
            True,
        ),
        ({"path": S3, "scene": "", "scene_index": ""}, {"path": S3, "scene_index": "0"}, True),
        (
            {"path": S3, "scene": "", "tp_start": "1", "tp_end": "20"},
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "30"},
            False,
        ),
        ({"path": S3, "tp_start": "50", "tp_end": ""}, {"path": S3, "tp_start": "1", "tp_end": "30"}, False),
        ({"path": S3, "tp_start": "", "tp_end": "30"}, {"path": S3, "tp_start": "1", "tp_end": "40"}, False),
        (
            {"path": S3, "scene": "0", "tp_start": "", "tp_end": ""},
            {"path": S3, "scene": "0", "tp_start": "1", "tp_end": "5"},
            True,
        ),
        ({"path": S3, "scene": "0", "tp_start": "1", "tp_end": "9"}, {"path": S3, "scene": "0"}, False),
    ],
)
def test_a_full_list_row_covers_a_test_row_of_the_same_scene_and_frames_inside_it(full, test, covered):
    assert recipes.row_covers(full, test) is covered


def test_prepare_refuses_an_example_whose_settings_file_holds_no_settings(store, tmp_path):
    """Its overrides (channel order, calibration) would silently fall back to the recipe's own."""
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    (folder / "example_params_other.csv").write_text("", encoding="utf-8")
    _add_example(
        folder,
        [{"name": "other", "file_list": "file_list.csv", "settings": "example_params_other.csv", "description": "d"}],
    )
    project = tmp_path / "p"
    (project / "configs").mkdir(parents=True)
    (project / "configs" / "processing_parameters.csv").write_text("kept\n", encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="example other: no settings in example_params_other.csv"):
        store.prepare_project("lumenoid-example", project, force=True)
    assert (project / "configs" / "processing_parameters.csv").read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize("stages", [1, "preprocess", ["preprocess", "segmentation"]])
def test_prepare_refuses_an_example_whose_stages_are_not_stage_names_before_changing_a_file(store, tmp_path, stages):
    """Its Pipeline page would tick no stage, or the write would fail after the project files were removed."""
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    _add_example(folder, [{"name": "other", "file_list": "file_list.csv", "stages": stages, "description": "d"}])
    project = tmp_path / "p"
    (project / "configs").mkdir(parents=True)
    (project / "configs" / "processing_parameters.csv").write_text("kept\n", encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="example other: stages"):
        store.prepare_project("lumenoid-example", project, force=True)
    assert (project / "configs" / "processing_parameters.csv").read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize(
    "example, problem",
    [
        ({"name": "Bad Name", "file_list": "file_list.csv"}, "not a unique lowercase id"),
        ({"name": "x", "file_list": "../file_list.csv"}, "not a file"),
        ({"name": "x", "file_list": "absent.csv"}, "not a file"),
        ({"name": "x", "file_list": "file_list.csv", "settings": "absent.csv"}, "not a file"),
    ],
)
def test_a_named_example_must_name_files_in_its_recipe_folder(store, example, problem):
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    _add_example(folder, [example])
    with pytest.raises(recipes.RecipeRefused, match=problem):
        store.shipped_examples("lumenoid-example")
    _add_example(folder, [{"name": "x", "file_list": "file_list.csv"}] * 2)
    with pytest.raises(recipes.RecipeRefused, match="not a unique lowercase id"):
        store.shipped_examples("lumenoid-example")


@pytest.mark.parametrize("broken", ["missing", "empty"])
def test_prepare_with_force_keeps_the_project_when_the_recipe_has_no_settings(store, tmp_path, broken):
    """force used to delete the project's files before reading the recipe, so a recipe with a missing
    or empty params.csv left the user with no parameters file at all."""
    store.export(_validated_url_recipe(store), "lumenoid-example")
    made = store.prepare_project("lumenoid-example", tmp_path / "p")
    before = Path(made["params_csv"]).read_text(encoding="utf-8")
    shipped = store.library / "lumenoid-example" / "params.csv"
    if broken == "missing":
        shipped.unlink()
    else:
        shipped.write_text("Parameter,Value,Stage,Description\n", encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="ships no settings"):
        store.prepare_project("lumenoid-example", tmp_path / "p", force=True)
    assert Path(made["params_csv"]).read_text(encoding="utf-8") == before
    assert Path(made["file_list_csv"]).is_file()


def test_bfs_recipes_lists_prepares_and_exports_through_the_console(store, tmp_path, capsys):
    recipe_id = _validated_url_recipe(store)
    _bfs("recipes", "export", recipe_id, "--as-id", "lumenoid-example")
    assert "Exported" in capsys.readouterr().out
    _bfs("recipes", "list")
    out = capsys.readouterr().out
    assert "lumenoid-example [validated, revision 1]" in out and f"Example data: {S3}" in out
    assert "Full example: 1 scene row(s) in 1 file(s), file_list_full.csv" in out
    _bfs("recipes", "prepare", "lumenoid-example", str(tmp_path / "p"))
    out = capsys.readouterr().out
    assert "Test it on one scene:" in out and "Then run every scene:" in out and "file_list_full.csv" in out
    assert (tmp_path / "p" / "paths_csv" / "file_list.csv").is_file()


def test_bfs_assistant_mcp_serves_one_projects_tools_over_stdio(tmp_path, monkeypatch):
    from bfs2.ui.assistant import server

    with pytest.raises(ValueError, match="No parameters file"):
        _bfs("assistant_mcp", "--project", str(tmp_path / "empty"))
    csv = _project_csv(tmp_path)
    served = {}

    class FakeServer:
        def run(self, transport):
            served["transport"] = transport

    def fake_create_server(tools):
        served["tools"] = tools
        return FakeServer()

    monkeypatch.setattr(server, "create_server", fake_create_server)
    _bfs("assistant_mcp", "--project", str(csv.parents[1]))
    assert served["transport"] == "stdio" and served["tools"].session.params_csv == csv


# ---------------------------------------------------------------------- the shipped library itself
def test_every_shipped_recipe_can_be_prepared_and_read_elsewhere(tmp_path, monkeypatch):
    """The library in the repo: statuses, settings, URL-only inputs and the guide each one serves."""
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.stages import PIPELINE_STAGES

    monkeypatch.delenv(LIBRARY_ENV, raising=False)
    repo = Path(__file__).resolve().parents[1]
    store = MemoryStore(tmp_path / "memory")
    shipped = store.shipped_recipes()
    assert shipped, "the library is packaged with bfs2"
    registered = {p["Parameter"] for p in DEFAULT_PARAMS}
    for recipe in shipped:
        rid = recipe["recipe_id"]
        assert recipe["status"] in recipes.SHIPPED_STATUSES, rid
        assert (repo / recipe["doc"]).is_file(), f"{rid}: guide {recipe['doc']} is missing"
        assert all(recipes.is_recipe_param(n) for n in store.recipe_params(rid)), (
            f"{rid}: params.csv holds non-recipe settings"
        )
        uris = recipe["dataset"]["uris"]
        assert uris and not any(recipes.is_local_path(u) for u in uris), rid
        settings = store.recipe_params(rid)
        for name in recipes.MODEL_PARAMS:
            problem = recipes.model_setting_problem(settings.get(name, ""))
            assert problem is None, f"{rid}: {name} {problem}"
        assert isinstance(recipe["guidance"], list), f"{rid}: guidance is a list of sentences"
        for entry in recipe["guidance"]:
            assert isinstance(entry, str) and entry.strip(), f"{rid}: empty guidance entry {entry!r}"
            assert recipes.guidance_problem(entry) is None, f"{rid}: {entry!r} {recipes.guidance_problem(entry)}"
        project = store.prepare_project(rid, tmp_path / rid)
        assert load_params_csv(Path(project["params_csv"]))["recipe_id"] == rid
        # A reader tests on file_list.csv, then runs file_list_full.csv: same columns, and the test scene and
        # frames inside it (the test may stop early: 30 of a scene's 120 frames).
        test_rows = _csv_rows(Path(project["file_list_csv"]))
        full_rows = _csv_rows(Path(project["file_list_full_csv"]))
        assert full_rows and list(full_rows[0]) == list(test_rows[0]), f"{rid}: the two lists' columns differ"
        assert all(any(recipes.row_covers(f, t) for f in full_rows) for t in test_rows), (
            f"{rid}: a test row is not in the full list"
        )
        scenes = [(r["path"], r.get("scene", "")) for r in full_rows]
        assert len(set(scenes)) == len(scenes), f"{rid}: the full list names a scene twice"
        full_inputs = store.example_inputs(rid, full=True)
        assert all(recipes._FETCHABLE.match(u) for u in full_inputs), f"{rid}: the full list names a local file"
        assert set(uris) <= set(full_inputs), f"{rid}: dataset.uris names a file the full list lacks"
        for example, made in zip(store.shipped_examples(rid), project["examples"], strict=True):
            where = f"{rid} example {example['name']}"
            assert example.get("description", "").strip(), f"{where}: no description"
            inputs = store.example_inputs(rid, example=example["name"])
            assert inputs and all(recipes._FETCHABLE.match(u) for u in inputs), f"{where}: a local or empty file list"
            overrides = load_params_csv(store.library / rid / example["settings"]) if example.get("settings") else {}
            assert set(overrides) <= registered, f"{where}: unregistered settings {set(overrides) - registered}"
            assert not set(overrides) & recipes.PROJECT_PARAMS, f"{where}: settings name this machine's project"
            assert not any(recipes.is_local_path(v) for v in overrides.values()), f"{where}: a local path in settings"
            assert set(made["stages"]) <= set(PIPELINE_STAGES), f"{where}: unknown stage"


def _csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_zeiss_guide_names_every_plugin_input_its_prepared_project_leaves_unset(tmp_path, monkeypatch):
    """The recipe leaves the thickness plugin's labels path unset and its voxel sizes at 0.0, so its plugins
    stage refuses to run until the reader sets them; the guide must name each one before its batch commands."""
    from bfs2.cli import _extract_plugin_params
    from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

    monkeypatch.delenv(LIBRARY_ENV, raising=False)
    rid = "zeiss-20x-labelfree-epithelium"
    store = MemoryStore(tmp_path / "memory")
    project = store.prepare_project(rid, tmp_path / rid)
    params = load_params_csv(Path(project["params_csv"]))
    plugin = discover_all_plugins(builtin_plugins_dir())[params["plugin_selected"]]
    values = _extract_plugin_params(plugin, params, tmp_path / rid)  # what `bfs batch --stages plugins` hands it
    unset = [k for k, v in values.items() if v == "" or (not isinstance(v, bool) and v == 0)]
    assert plugin.validate_inputs(values, {}) is not None, "the prepared project runs the plugin as it is"
    supplied = {k: "masks" if isinstance(values[k], str) else 1.0 for k in unset}
    assert plugin.validate_inputs({**values, **supplied}, {}) is None, "the plugin needs more than these"

    guide = (Path(__file__).resolve().parents[1] / store.shipped(rid)["doc"]).read_text(encoding="utf-8")
    prepare = guide.index(f"bfs recipes prepare {rid}")
    before_the_commands = guide[guide.rindex("\n## ", 0, prepare) : prepare]
    missing = [plugin.csv_key(k) for k in unset if plugin.csv_key(k) not in before_the_commands]
    assert not missing, f"the guide runs the plugins stage without saying to set {missing}"


def test_bfs_recipes_drafts_a_guide_and_checks_its_inputs(store, tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    starter = tmp_path / "starter.csv"
    starter.write_text(
        "Parameter,Value,Stage,Description\nseg_nuclei_min_size,120,segment,d\nnuclei_channel_index,,io,d\n",
        encoding="utf-8",
    )
    with pytest.raises(recipes.RecipeRefused, match="URLs"):
        _bfs("recipes", "draft", "lls-seg-track", "--uris", "/data/lls.czi", "--starter", str(starter))
    with pytest.raises(recipes.RecipeRefused, match="URLs"):
        _bfs("recipes", "draft", "lls-seg-track", "--uris", "file:///data/lls.czi", "--starter", str(starter))
    _bfs("recipes", "draft", "lls-seg-track", "--uris", f"{S3},https://host/b.czi", "--starter", str(starter))
    drafted = store.get_recipe("lls-seg-track")
    assert drafted["status"] == "draft" and drafted["dataset"]["uris"] == [S3, "https://host/b.czi"]
    assert store.recipe_params("lls-seg-track") == {"seg_nuclei_min_size": "120"}, "channel roles stay per dataset"
    with pytest.raises(recipes.RecipeRefused, match="already exists"):
        _bfs("recipes", "draft", "lls-seg-track", "--uris", S3, "--starter", str(starter))
    capsys.readouterr()

    def fake_metadata(uri):
        if uri.startswith("https"):
            raise PermissionError("Forbidden")
        return SimpleNamespace(
            file_type="nd2",
            n_channels=2,
            channel_names=["DAPI", "GFP"],
            voxel_size_x_um=0.108,
            voxel_size_y_um=0.108,
            voxel_size_z_um=0.29,
            shape=(5, 1, 2, 4, 32, 32),
            dims="TSCZYX",
            n_timepoints=5,
            n_scenes=1,
            time_interval_ms=60000.0,
            objective_mag=None,
        )

    monkeypatch.setattr("bfs2.io.metadata_extractor.extract_metadata", fake_metadata)
    from bfs2.cli import RecipeCommands

    assert RecipeCommands().check("lls-seg-track") == 1
    out = capsys.readouterr().out
    assert f"ok {S3}" in out and "5 timepoint(s), 1 scene(s)" in out and "channels ['DAPI', 'GFP']" in out
    assert "FAILED https://host/b.czi" in out and "PermissionError: Forbidden" in out and "AWS credentials" in out
    folder = store.library / "lls-seg-track"
    assert (folder / recipes.FULL_FILE_LIST).read_text(encoding="utf-8") == (folder / "file_list.csv").read_text(
        encoding="utf-8"
    ), "a draft's full list starts as its inputs"
    (folder / recipes.FULL_FILE_LIST).write_text(f"path,scene\n{S3},0\n{S3},1\ns3://bucket/c.nd2,0\n", encoding="utf-8")
    assert RecipeCommands().check("lls-seg-track", full=True) == 0
    out = capsys.readouterr().out
    assert out.count(f"ok {S3}") == 1 and "ok s3://bucket/c.nd2" in out and "https://host/b.czi" not in out
    (folder / "file_list_fig5.csv").write_text("path,scene\ns3://bucket/fig5.czi,0\n", encoding="utf-8")
    _add_example(folder, [{"name": "fig5", "file_list": "file_list_fig5.csv", "description": "the Figure 5 series"}])
    assert RecipeCommands().check("lls-seg-track", example="fig5") == 0
    assert capsys.readouterr().out.count("  ok ") == 1
    RecipeCommands().list()
    assert "Example fig5: 1 file(s). the Figure 5 series" in capsys.readouterr().out
    RecipeCommands().prepare("lls-seg-track", str(store.root.parent / "proj"))
    out = capsys.readouterr().out
    assert (
        "Example fig5: the Figure 5 series" in out
        and str(Path("examples", "fig5", "paths_csv", "file_list.csv")) in out
    )


def test_the_authors_machine_does_not_count_the_shipped_evidence_twice(store):
    """The exported counts include the source run, which is also in the author's own run log."""
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    assert json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["validation"]["n_runs_ok"] == 1
    shipped = store.shipped("lumenoid-example")
    assert store.validation(shipped)["n_runs_ok"] == 1
    assert "lumenoid-example" not in {p["recipe_id"] for p in store.presets()}, "one run is below the preset rule"
    _run(store, recipe={"recipe_id": "lumenoid-example", "modified_params": []})
    assert store.validation(shipped)["n_runs_ok"] == 2


def test_export_drops_named_settings_from_both_parts_and_refuses_trials(store, capsys):
    blocked = _validated_url_recipe(
        store, extra="br_path,D:\\refs\\dark.tif,preprocessing,d\ncp3_env_path,C:\\envs\\bfs2-cp3,denoise,d\n"
    )
    _bfs("recipes", "export", blocked, "--as-id", "x", "--drop", "br_path,cp3_env_path")
    shipped = store.library / "x"
    assert "cp3_env_path" not in load_params_csv(shipped / "params.csv")
    assert "br_path" not in load_params_csv(shipped / "example_params.csv")
    trial = store.create_recipe(_url_run(store, trial=True), "trial only")["recipe_id"]
    store.promote(trial, approved_by="me")
    with pytest.raises(recipes.RecipeRefused, match="trial on a subset"):
        store.export(trial, "y")


@pytest.mark.parametrize(
    ("value", "local"),
    [
        ("/data/a.nd2", True),
        ("C:\\data\\a.nd2", True),
        ("C:/data/a.nd2", True),
        ("C://data/a.nd2", True),
        ("file:///C:/data/a.nd2", True),
        ("\\\\server\\share\\a.nd2", True),
        ("~/a.nd2", True),
        ("s3://bucket/a.nd2", False),
        ("https://host/a.nd2", False),
        ("cpsam", False),
        ("", False),
    ],
)
def test_is_local_path_names_every_form_of_a_path_on_this_machine(value, local):
    assert recipes.is_local_path(value) is local


# ---------------------------------------------------------------------- guidance shipped with a recipe
def test_export_ships_the_projects_notes_as_guidance_and_never_the_notes_for_all_projects(store, tmp_path, capsys):
    from bfs2.ui.assistant.notes import MAX_NOTE_CHARS, add_note

    assert recipes.MAX_GUIDANCE_CHARS == MAX_NOTE_CHARS, "an entry is copied from a note, so it holds one"
    project = tmp_path / "project"
    add_note(project, "Nuclei touch after T40: check the masks in XZ there.", "project", by="claude")
    add_note(project, "Reply in short bullet points.", "all_projects", by="user")
    recipe_id = _validated_url_recipe(store)
    _bfs("recipes", "export", recipe_id, "--as-id", "lumenoid-example", "--notes-from", str(project))
    assert "Exported" in capsys.readouterr().out
    shipped = json.loads((store.library / "lumenoid-example" / "recipe.json").read_text(encoding="utf-8"))
    assert shipped["guidance"] == ["Nuclei touch after T40: check the masks in XZ there."]
    [match] = MemoryStore(tmp_path / "another_workstation", library=store.library).match(FP)
    assert match["guidance"] == shipped["guidance"], "bfs_find_recipe hands the guidance on"
    with pytest.raises(recipes.RecipeRefused, match="No project notes at"):
        store.export(recipe_id, "lumenoid-example", notes_from=tmp_path / "not_a_project")


def test_a_users_own_recipe_hands_on_no_guidance_even_when_edited_to_hold_some(store):
    recipe_id = _validated(store)
    path = store.root / "recipes" / f"{recipe_id}.json"
    own = json.loads(path.read_text(encoding="utf-8"))
    edited = {**own, "source": "shipped", "guidance": ["Hand-written, never reviewed."]}
    path.write_text(json.dumps(edited), encoding="utf-8")
    [match] = store.match(FP)
    assert match["source"] == "own" and match["guidance"] == [], "the folder decides, not the file's claim"
    assert store.get_recipe(recipe_id)["source"] == "own"
    assert recipes.shipped_guidance(store.get_recipe(recipe_id)) == []
    assert store.retire(recipe_id)["status"] == "retired", "still the user's own: not refused as read-only"


def test_a_re_export_keeps_hand_edited_guidance_and_drops_repeats_whatever_their_case(store, tmp_path):
    from bfs2.ui.assistant.notes import add_note

    project = tmp_path / "project"
    add_note(project, "Check the masks in XZ: the bottom slices merge.", "project", by="claude")
    recipe_id = _validated_url_recipe(store)
    descriptor = store.export(recipe_id, "lumenoid-example", notes_from=project) / "recipe.json"
    edited = json.loads(descriptor.read_text(encoding="utf-8"))
    edited["guidance"] = ["check the masks in xz: the bottom slices merge.", "Expect about 120 nuclei per field."]
    descriptor.write_text(json.dumps(edited), encoding="utf-8")
    add_note(project, "Tracking needs every timepoint of a scene.", "project", by="user")
    store.export(recipe_id, "lumenoid-example", notes_from=project)
    assert json.loads(descriptor.read_text(encoding="utf-8"))["guidance"] == [
        "check the masks in xz: the bottom slices merge.",
        "Expect about 120 nuclei per field.",
        "Tracking needs every timepoint of a scene.",
    ]
    store.export(recipe_id, "lumenoid-example")
    shipped = json.loads(descriptor.read_text(encoding="utf-8"))
    assert len(shipped["guidance"]) == 3 and shipped["revision"] == 3, "no --notes-from keeps what shipped"


def test_export_refuses_guidance_that_names_a_local_path_or_runs_too_long(store, tmp_path):
    from bfs2.ui.assistant.notes import add_note, remove_note

    project = tmp_path / "project"
    note = add_note(project, "The dark frame is (D:\\refs\\dark.tif), on this workstation.", "project", by="claude")
    recipe_id = _validated_url_recipe(store)
    with pytest.raises(recipes.RecipeRefused, match=rf"Project note {note.note_id} names 'D:.*Claude window"):
        store.export(recipe_id, "lumenoid-example", notes_from=project)
    assert not (store.library / "lumenoid-example").exists(), "a refused export writes nothing"
    remove_note(project, note.note_id)
    descriptor = store.export(recipe_id, "lumenoid-example", notes_from=project) / "recipe.json"
    edited = json.loads(descriptor.read_text(encoding="utf-8"))
    edited["guidance"] = ["x" * 501]
    descriptor.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(recipes.RecipeRefused, match="Guidance entry 1 of .* is 501 characters, over the limit of 500"):
        store.export(recipe_id, "lumenoid-example")


@pytest.mark.parametrize(
    ("entry", "names"),
    [
        ("The dark frame is (D:\\refs\\dark.tif).", "D:\\refs\\dark.tif"),
        ("Inputs were copied to `/data/plate1.nd2` first.", "/data/plate1.nd2"),
        ("Models live in ~/models on the GPU box.", "~/models"),
        ("Read from \\\\server\\share\\plates, not S3.", "\\\\server\\share\\plates"),
        ("Opened file:///C:/data/a.nd2 to check.", "file:///C:/data/a.nd2"),
        ("Start from [the input](/data/x.nd2), not a copy.", "/data/x.nd2"),
        ("Set br_path=D:\\refs\\dark.tif for this camera.", "D:\\refs\\dark.tif"),
        ("The input was raw:/home/alice/images.nd2 on this box.", "/home/alice/images.nd2"),
        ("The input was raw:path:/home/alice/images.nd2 on this box.", "/home/alice/images.nd2"),
        ("Inputs: src:https://host/a.nd2 and src:s3://bucket/a.nd2, at a 1:2 ratio.", None),
        ("Nuclei are ~8 um across; nuclei / cells split in the parameters file: see s3://bucket/a.nd2.", None),
    ],
)
def test_guidance_names_a_local_path_only_when_a_word_is_one(entry, names):
    problem = recipes.guidance_problem(entry)
    assert (problem is None) if names is None else (problem == f"names {names!r}, a path on this machine")


def test_a_draft_ships_no_guidance_and_its_index_line_names_it(store, tmp_path):
    starter = tmp_path / "starter.csv"
    starter.write_text("Parameter,Value,Stage,Description\nseg_nuclei_min_size,120,segment,d\n", encoding="utf-8")
    folder = store.draft(
        "lls-seg-track", [S3], starter, name="Lattice light-sheet tracking", doc="docs/x.md", stages=["segment"]
    )
    assert json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["guidance"] == []
    [line] = store.index_lines()
    assert line.startswith("lls-seg-track | Lattice light-sheet tracking (no data fingerprint"), line
    assert "None ch" not in line


def test_a_plugin_input_file_is_not_a_recipe_setting():
    """A plugin's ``*_file`` / ``*_path`` settings name files of the project the run happened in; carrying
    them would make the next project read the previous project's predictions, centroids or labels."""
    assert recipes.is_recipe_param("plugin_cell_sorting_kinetics_neighbor_distance")
    assert recipes.is_recipe_param("plugin_selected")
    for name in (
        "plugin_cell_sorting_kinetics_classification_file",
        "plugin_cell_sorting_kinetics_features_file",
        "plugin_spheroid_thickness_metrics_labels_path",
    ):
        assert not recipes.is_recipe_param(name), name


def test_a_draft_keeps_the_plugin_stage_settings_and_prepare_passes_them_on(store, tmp_path):
    """A plugin recipe runs nothing without ``plugin_selected`` and the plugin's own ``plugin_<id>_<key>`` rows,
    which plugins register themselves rather than the parameter registry."""
    starter = tmp_path / "starter.csv"
    starter.write_text(
        "Parameter,Value,Stage,Description\n"
        "plugin_selected,Spheroid Thickness Metrics,plugins,d\n"
        "plugin_spheroid_thickness_metrics_phi_bins,360,plugins,d\n"
        "seg_nuclei_min_size,120,segment,d\n"
        "nuclei_channel_index,1,io,d\n",
        encoding="utf-8",
    )
    store.draft(
        "3d-spheroid-thickness-pipeline", [S3], starter, name="n", doc="docs/x.md", stages=["segment", "plugins"]
    )
    assert store.recipe_params("3d-spheroid-thickness-pipeline") == {
        "plugin_selected": "Spheroid Thickness Metrics",
        "plugin_spheroid_thickness_metrics_phi_bins": "360",
        "seg_nuclei_min_size": "120",
    }
    project = store.prepare_project("3d-spheroid-thickness-pipeline", tmp_path / "project")
    params = load_params_csv(Path(project["params_csv"]))
    assert params["plugin_selected"] == "Spheroid Thickness Metrics"
    assert params["plugin_spheroid_thickness_metrics_phi_bins"] == "360"


def test_prepare_ticks_the_recipes_stages_on_the_pipeline_page(store, tmp_path):
    """Run Pipeline runs the stages the ``pipeline_run_<stage>`` rows tick. Prepare left them at the registry
    defaults, or at whatever the example's run saved, so a plugin recipe ran tracking and never its plugin."""
    starter = tmp_path / "starter.csv"
    starter.write_text("Parameter,Value,Stage,Description\nseg_nuclei_min_size,120,segment,d\n", encoding="utf-8")
    stages = ["preprocess", "segment", "features", "plugins", "postprocess"]
    folder = store.draft("spheroids", [S3], starter, name="n", doc="docs/x.md", stages=stages)
    # A shipped example keeps its run's ticks, which `bfs batch --stages` never changed from the defaults.
    (folder / "example_params.csv").write_text(
        "Parameter,Value,Stage,Description\npipeline_run_track,True,pipeline,d\npipeline_run_plugins,False,pipeline,d\n",
        encoding="utf-8",
    )
    params = load_params_csv(Path(store.prepare_project("spheroids", tmp_path / "p")["params_csv"]))
    assert {s: params[f"pipeline_run_{s}"] for s in PIPELINE_STAGES} == {s: str(s in stages) for s in PIPELINE_STAGES}

    store.draft("no-stages", [S3], starter, name="n", doc="docs/x.md", stages=[])
    left = load_params_csv(Path(store.prepare_project("no-stages", tmp_path / "q")["params_csv"]))
    defaults = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    assert {s: left[f"pipeline_run_{s}"] for s in PIPELINE_STAGES} == {
        s: defaults[f"pipeline_run_{s}"] for s in PIPELINE_STAGES
    }, "a recipe that lists no stages leaves the ticks alone"


def test_a_shipped_recipe_is_prepared_even_when_an_own_recipe_has_its_id(store, tmp_path):
    store.export(_validated_url_recipe(store), "lumenoid-example")
    (store.root / "recipes" / "lumenoid-example.json").write_text(
        json.dumps({"recipe_id": "lumenoid-example", "status": "candidate"}), encoding="utf-8"
    )
    assert store.get_recipe("lumenoid-example")["status"] == "candidate", "the user's own recipe takes precedence"
    made = store.prepare_project("lumenoid-example", tmp_path / "p")
    assert made["status"] == "validated" and S3 in Path(made["file_list_csv"]).read_text(encoding="utf-8")


@pytest.mark.integration
def test_bfs_assistant_mcp_keeps_stdout_for_json_rpc_when_a_tool_fails_and_logs(tmp_path):
    """The stdio transport is the only writer of stdout: a failing tool's log line goes to stderr."""
    import subprocess
    import sys

    pytest.importorskip("mcp")
    csv = _project_csv(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-m", "bfs2.cli", "assistant_mcp", "--project", str(csv.parents[1])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "bfs_inspect_data", "arguments": {"path": str(tmp_path / "missing.nd2")}},
        },
    ]
    assert proc.stdin is not None and proc.stdout is not None
    for message in requests:
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
    lines = [proc.stdout.readline(), proc.stdout.readline()]
    proc.stdin.close()
    _out, err = proc.communicate(timeout=60)
    replies = [json.loads(line) for line in lines]
    assert [r["id"] for r in replies] == [1, 2]
    assert "Assistant tool bfs_inspect_data failed" in err


def test_a_memory_file_write_survives_a_destination_briefly_held_open_on_windows(tmp_path, monkeypatch):
    """Windows fails os.replace with WinError 5 while another handle (a reader, a virus scanner) holds
    the destination; promote() then failed mid-way on CI. The write retries through atomic_replace."""
    import os as _os

    from bfs2.utils import path_utils

    target = tmp_path / "index.md"
    target.write_text("old", encoding="utf-8")
    real_replace = _os.replace
    calls = {"n": 0}

    def held_once(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(13, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(path_utils.os, "name", "nt")
    monkeypatch.setattr(path_utils, "win_safe_path", str)
    monkeypatch.setattr(path_utils.os, "replace", held_once)
    monkeypatch.setattr(path_utils.time, "sleep", lambda _s: None)
    recipes._atomic_write(target, "new")
    assert target.read_text(encoding="utf-8") == "new" and calls["n"] == 2
    assert not list(tmp_path.glob(".index.md.*.tmp")), "no temp file left behind"


# ---------------------------------------------------------------- no host names in run ids or exports
def test_a_run_id_carries_a_tag_of_the_host_not_its_name(store, monkeypatch):
    monkeypatch.setattr(recipes.socket, "gethostname", lambda: "LAB-WS-0426")
    run_id = store.new_run_id()
    assert "LAB-WS-0426" not in run_id
    assert run_id.split("-")[2] == recipes.host_tag("LAB-WS-0426") and len(recipes.host_tag()) == 8
    assert "LAB-WS-0426" not in recipes.public_run_id(run_id)


def test_public_run_id_replaces_an_old_host_name_with_its_tag():
    tag = recipes.host_tag("LAB-WS-0426")
    assert recipes.public_run_id("20261029-014346-LAB-WS-0426-6bfc") == f"20261029-014346-{tag}-6bfc"
    assert recipes.public_run_id("not a run id") == "not a run id"
    # A host named like a tag is hashed too: the machine part is never published as it is.
    assert recipes.public_run_id("20261029-012139-deadbeef-242e") == (
        f"20261029-012139-{recipes.host_tag('deadbeef')}-242e"
    )
    assert recipes.public_approver("me@ws1") == "me" and recipes.public_approver(None) is None


def test_an_export_ships_no_host_name_and_still_counts_the_authors_runs_once(store, monkeypatch):
    """Runs logged before the tag carry the host name: the export publishes their tagged ids, and the author's
    machine, whose log still holds the old ids, does not count them a second time."""
    old = iter(f"20261029-0143{i:02d}-LABWS0426-{i:04x}" for i in range(10))
    monkeypatch.setattr(recipes.MemoryStore, "new_run_id", staticmethod(lambda: next(old)))
    folder = store.export(_validated_url_recipe(store), "lumenoid-example")
    text = (folder / "recipe.json").read_text(encoding="utf-8")
    assert "LABWS0426" not in text and "ws1" not in text
    shipped = json.loads(text)
    assert shipped["approved_by"] == "me"
    assert shipped["source_run"] == f"20261029-014300-{recipes.host_tag('LABWS0426')}-0000"
    assert store.validation(store.shipped("lumenoid-example"))["n_runs_ok"] == 1


def test_a_library_exported_before_the_tag_still_counts_the_authors_runs_once(store, monkeypatch):
    """Its evidence_runs hold the raw, host-named ids: those match the author's log as they are."""
    old = iter(f"20261029-0143{i:02d}-LABWS0426-{i:04x}" for i in range(10))
    monkeypatch.setattr(recipes.MemoryStore, "new_run_id", staticmethod(lambda: next(old)))
    recipe_id = _validated_url_recipe(store)
    _run(store, recipe={"recipe_id": recipe_id, "modified_params": []})  # a run of the recipe, under its own id
    folder = store.export(recipe_id, recipe_id)
    descriptor = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    assert descriptor["validation"]["n_runs_ok"] == 2
    descriptor["evidence_runs"] = sorted(r["run_id"] for r in store.runs())  # as an older export wrote them
    (folder / "recipe.json").write_text(json.dumps(descriptor, indent=1) + "\n", encoding="utf-8")
    assert store.validation(store.shipped(recipe_id))["n_runs_ok"] == 2, "the rerun was counted a second time"


def test_no_shipped_recipe_names_a_host():
    for path in sorted((Path(recipes.__file__).parent / "recipe_library").glob("*/recipe.json")):
        shipped = json.loads(path.read_text(encoding="utf-8"))
        assert "@" not in str(shipped.get("approved_by") or ""), path
        for run_id in [shipped.get("source_run"), *(shipped.get("evidence_runs") or [])]:
            if run_id:
                assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}-[0-9a-f]{4}", run_id), (
                    f"{path}: {run_id} holds a host name"
                )
