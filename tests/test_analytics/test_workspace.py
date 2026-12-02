"""Unit tests for Data Viewer workspaces (bfs2.analytics.workspace)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.analytics.workspace import (
    WORKSPACE_FILENAME,
    WORKSPACE_VERSION,
    BatchOverride,
    ProjectEntry,
    ViewerWorkspace,
    comparison_name,
    comparison_workspace,
    default_display_names,
    list_workspaces,
    project_entries,
    unique_dataset_ids,
    workspaces_home,
)

pytestmark = pytest.mark.unit


def _workspace(tmp_path: Path, **kwargs) -> ViewerWorkspace:
    projects = [
        ProjectEntry(root=tmp_path / "proj_a", dataset_id="A", display_name="L3.15", chain="BROffsetCorrected_Crop"),
        ProjectEntry(root=tmp_path / "proj_b", dataset_id="B", source_type="zarr", image_dirs=("img",)),
    ]
    return ViewerWorkspace(name="laser set", projects=projects, **kwargs)


def test_project_entry_coerces_root_and_labels_with_display_name_or_id():
    entry = ProjectEntry(root="C:/data/p", dataset_id="p1", image_dirs=["x"])  # type: ignore[arg-type]
    assert isinstance(entry.root, Path)
    assert entry.image_dirs == ("x",)
    assert entry.label == "p1"
    assert ProjectEntry(root=Path("p"), dataset_id="p1", display_name="Plate 1").label == "Plate 1"


@pytest.mark.parametrize("bad", ["", " p", "p ", "a::b"])
def test_project_entry_rejects_unusable_dataset_ids(bad):
    with pytest.raises(ValueError, match="dataset_id"):
        ProjectEntry(root=Path("p"), dataset_id=bad)


def test_project_entry_rejects_unknown_source_type():
    with pytest.raises(ValueError, match="source_type"):
        ProjectEntry(root=Path("p"), dataset_id="p", source_type="nd2")


def test_project_entry_round_trips_through_dict(tmp_path):
    entry = ProjectEntry(
        root=tmp_path / "p",  # absolute on every platform (Path("C:/data/p") is relative on POSIX)
        dataset_id="p",
        display_name="P",
        chain="Raw_Crop",
        predictions_name="classifier_predictions/rf",
        source_type="zarr",
        image_dirs=("a", "b"),
        mask_dirs=("m",),
    )
    assert ProjectEntry.from_dict(json.loads(json.dumps(entry.to_dict()))) == entry


def test_batch_override_only_accepts_metadata_columns():
    with pytest.raises(ValueError, match="Metadata_"):
        BatchOverride(dataset_id="A", column="Operator", value="x")
    with pytest.raises(ValueError, match="provenance"):
        BatchOverride(dataset_id="A", column="Metadata__source_Well", value="x")
    ov = BatchOverride(dataset_id="A", column="Metadata_Operator", value=None, scene_id="S0")
    assert BatchOverride.from_dict(ov.to_dict()) == ov


def test_workspace_rejects_duplicate_dataset_ids(tmp_path):
    entry = ProjectEntry(root=tmp_path, dataset_id="A")
    with pytest.raises(ValueError, match="repeats dataset_id"):
        ViewerWorkspace(name="w", projects=[entry, entry])


def test_workspace_rejects_overrides_for_unknown_datasets(tmp_path):
    with pytest.raises(ValueError, match="not in workspace"):
        _workspace(tmp_path, batch_overrides=[BatchOverride(dataset_id="Z", column="Metadata_Batch", value="1")])


@pytest.mark.parametrize("name", ["", ".hidden", "a/b", "a\\b", "trailing.", "x" * 101, "C:"])
def test_workspace_rejects_names_that_are_not_folder_names(tmp_path, name):
    with pytest.raises(ValueError, match="Workspace name"):
        ViewerWorkspace(name=name, projects=[])


def test_workspace_save_and_load_round_trip(tmp_path):
    ws = _workspace(tmp_path, chain="BROffsetCorrected_Crop", batch_columns=["Metadata_Instrument"])
    ws = ws.with_override("A", "Metadata_Operator", "Dérek")
    home = tmp_path / "workspaces" / ws.name
    path = ws.save(home)
    assert path == home / WORKSPACE_FILENAME
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert "Dérek" in raw.decode("utf-8")
    assert json.loads(raw)["version"] == WORKSPACE_VERSION
    assert ViewerWorkspace.load(path) == ws
    assert ViewerWorkspace.load(home) == ws
    assert ViewerWorkspace.load(ws.name, root=tmp_path / "workspaces") == ws
    assert not list(home.glob("*.tmp"))


def test_workspace_batch_mode_round_trips_and_is_none_in_an_older_file(tmp_path):
    # Without the field, a comparison saved in "One project = one batch" reopened in auto mode.
    ws = _workspace(tmp_path, batch_mode="project")
    path = ws.save(tmp_path / "ws" / ws.name)
    assert json.loads(path.read_text(encoding="utf-8"))["batch_mode"] == "project"
    assert ViewerWorkspace.load(path).batch_mode == "project"
    older = json.loads(path.read_text(encoding="utf-8"))
    del older["batch_mode"]
    assert ViewerWorkspace.from_dict(older).batch_mode is None
    assert _workspace(tmp_path).batch_mode is None


def test_workspace_load_reads_an_existing_json_file_before_a_same_named_saved_workspace(tmp_path, monkeypatch):
    store = tmp_path / "ws"
    saved = ViewerWorkspace(name="plate.json", projects=_workspace(tmp_path).projects)
    saved.save(store / saved.name)
    cwd = tmp_path / "cwd"
    exported = ViewerWorkspace(name="exported", projects=saved.projects[:1])
    exported.save(cwd / "copy")
    (cwd / "copy" / WORKSPACE_FILENAME).replace(cwd / "plate.json")
    monkeypatch.chdir(cwd)
    # The JSON file the caller named exists, so it is what loads; the saved workspace is not read in its place.
    assert ViewerWorkspace.load("plate.json", root=store) == exported
    assert ViewerWorkspace.load(Path("plate.json"), root=store) == exported
    assert ViewerWorkspace.load(cwd / "plate.json", root=store) == exported
    (cwd / "plate.json").unlink()
    assert ViewerWorkspace.load("plate.json", root=store) == saved  # no such file: the saved name


def test_workspace_saves_a_relative_root_as_absolute_so_it_opens_from_any_cwd(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    ws = ViewerWorkspace(name="rel", projects=[ProjectEntry(root=Path("sub") / ".." / "plate1", dataset_id="p")])
    path = ws.save(tmp_path / "ws" / "rel")
    assert json.loads(path.read_text(encoding="utf-8"))["projects"][0]["root"] == (work / "plate1").as_posix()
    monkeypatch.chdir(tmp_path)
    assert ViewerWorkspace.load(path).projects[0].root == work / "plate1"


def test_workspace_saved_with_a_relative_root_still_opens_and_is_pinned_on_resave(tmp_path, monkeypatch):
    path = tmp_path / "ws" / WORKSPACE_FILENAME
    path.parent.mkdir()
    old = {"version": WORKSPACE_VERSION, "name": "old", "projects": [{"root": "plate1", "dataset_id": "p"}]}
    path.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    ws = ViewerWorkspace.load(path)
    assert ws.projects[0].root == Path("plate1")  # read as written, so it still opens against the cwd
    ws.save(path.parent)
    monkeypatch.chdir(path.parent)
    assert ViewerWorkspace.load(path).projects[0].root == tmp_path / "plate1"


def test_workspace_save_refuses_a_project_folder(tmp_path):
    ws = _workspace(tmp_path)
    with pytest.raises(ValueError, match="inside project"):
        ws.save(tmp_path / "proj_a" / ".data_viewer")
    assert not (tmp_path / "proj_a").exists()


def test_workspace_default_home_is_under_user_bfs2_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    ws = _workspace(tmp_path)
    assert workspaces_home() == tmp_path / "home" / ".bfs2" / "data_viewer" / "workspaces"
    assert ws.home() == workspaces_home() / "laser set"
    saved = ws.save()
    assert saved == workspaces_home() / "laser set" / WORKSPACE_FILENAME
    assert list_workspaces() == ["laser set"]
    assert ViewerWorkspace.load("laser set") == ws


def test_workspace_load_missing_names_existing_workspaces(tmp_path):
    _workspace(tmp_path).save(tmp_path / "ws" / "laser set")
    with pytest.raises(FileNotFoundError, match="laser set"):
        ViewerWorkspace.load("other", root=tmp_path / "ws")


def test_workspace_load_by_name_reads_the_store_not_a_same_named_folder_in_the_cwd(tmp_path, monkeypatch):
    store = tmp_path / "ws"
    ws = _workspace(tmp_path)
    ws.save(store / ws.name)
    dotted = ViewerWorkspace(name="plate.json", projects=ws.projects)
    dotted.save(store / dotted.name)
    cwd = tmp_path / "cwd"
    (cwd / ws.name).mkdir(parents=True)  # e.g. a project folder named like the workspace
    monkeypatch.chdir(cwd)
    assert ViewerWorkspace.load(ws.name, root=store) == ws
    assert ViewerWorkspace.load(dotted.name, root=store) == dotted  # a valid name, not a path


def test_workspace_load_rejects_unknown_version(tmp_path):
    path = tmp_path / "workspace.json"
    path.write_text(json.dumps({"version": 99, "name": "w", "projects": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version 99"):
        ViewerWorkspace.load(path)


def test_list_workspaces_ignores_folders_without_a_workspace_file(tmp_path):
    assert list_workspaces(tmp_path / "missing") == []
    (tmp_path / "stray").mkdir()
    _workspace(tmp_path).save(tmp_path / "laser set")
    assert list_workspaces(tmp_path) == ["laser set"]


def test_with_override_replaces_the_same_key_and_keeps_others(tmp_path):
    ws = _workspace(tmp_path)
    ws = ws.with_override("A", "Metadata_Batch", "1")
    ws = ws.with_override("A", "Metadata_Batch", "1", scene_id="S0")
    ws = ws.with_override("A", "Metadata_Batch", "2")
    assert [(o.scene_id, o.value) for o in ws.batch_overrides] == [("S0", "1"), (None, "2")]


def test_with_override_treats_a_blank_scene_id_as_every_scene(tmp_path):
    ws = _workspace(tmp_path).with_override("A", "Metadata_Batch", "1", scene_id="")
    ws = ws.with_override("A", "Metadata_Batch", "2")
    assert [(o.scene_id, o.value) for o in ws.batch_overrides] == [(None, "2")]
    blank = _workspace(tmp_path).with_override("A", "Metadata_Batch", "1", scene_id=" ")
    assert blank.overrides_frame()["scene_id"].isna().all()  # the harvester's "every scene" row


def test_overrides_frame_matches_the_harvester_contract(tmp_path):
    ws = _workspace(tmp_path).with_override("B", "Metadata_Operator", None, scene_id="S3")
    frame = ws.overrides_frame()
    assert list(frame.columns) == ["dataset_id", "scene_id", "column", "value"]
    assert frame.iloc[0]["scene_id"] == "S3"
    assert frame["value"].isna().all()
    assert all(str(t) == "string" for t in frame.dtypes)
    assert list(_workspace(tmp_path).overrides_frame().columns) == ["dataset_id", "scene_id", "column", "value"]


def test_project_lookup_by_dataset_id(tmp_path):
    ws = _workspace(tmp_path)
    assert ws.project("B").source_type == "zarr"
    with pytest.raises(KeyError, match="Z"):
        ws.project("Z")


def test_unique_dataset_ids_suffixes_repeated_folder_names():
    roots = ["C:/a/plate", "C:/b/plate", "C:/c/other", "C:/d/plate_2", "C:/e/x::y"]
    assert unique_dataset_ids(roots) == ["plate", "plate_2", "other", "plate_2_2", "x_y"]


def test_default_display_names_strip_the_shared_prefix_at_a_token_boundary():
    ids = [
        "Project_3.13_single tp_3.15%_488_40.7%_640",
        "Project_3.13_single tp_25%_488_40.6%_640",
    ]
    assert default_display_names(ids) == ["3.15%_488_40.7%_640", "25%_488_40.6%_640"]
    assert default_display_names(["plate1", "plate2"]) == ["plate1", "plate2"]
    assert default_display_names(["only"]) == ["only"]
    assert default_display_names(["a_", "a_b"]) == ["a_", "a_b"]


def test_project_entries_builds_unique_ids_short_names_and_shared_chain(tmp_path):
    entries = project_entries([tmp_path / "exp_L1", tmp_path / "exp_L2"], chain="Raw_Crop")
    assert [e.dataset_id for e in entries] == ["exp_L1", "exp_L2"]
    assert [e.label for e in entries] == ["L1", "L2"]
    assert {e.chain for e in entries} == {"Raw_Crop"}
    single = project_entries([tmp_path / "solo"])
    assert single[0].display_name == "" and single[0].label == "solo"


def test_comparison_name_is_the_same_for_the_same_set_in_any_order(tmp_path):
    a, b, c = tmp_path / "exp_L1", tmp_path / "exp_L2", tmp_path / "exp_L3"
    name = comparison_name([a, b])
    assert name.startswith("compare-") and len(name) == len("compare-") + 10
    assert comparison_name([b, a, a]) == name
    assert comparison_name([str(a), str(b)]) == name
    assert comparison_name([a, c]) != name


def test_comparison_workspace_names_its_projects_like_project_entries(tmp_path):
    ws = comparison_workspace([tmp_path / "exp_L1", tmp_path / "exp_L2"], chain="Raw_Crop")
    assert ws.name == comparison_name([tmp_path / "exp_L1", tmp_path / "exp_L2"])
    assert [p.label for p in ws.projects] == ["L1", "L2"] and ws.chain == "Raw_Crop"
    assert ws.home() == workspaces_home() / ws.name
