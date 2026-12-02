"""Choosing a project folder when BFS2 starts without one, and moving the assistant into it."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mcp")

from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui import assistant
from bfs2.ui.assistant.project import (
    PARAMS_RELPATH,
    back_up_assistant_state,
    check_project_folder,
    create_project,
    default_project_root,
    is_default_project_root,
    prepared_differences,
    project_folder_for_data,
    project_unchosen,
)
from bfs2.ui.assistant.router import project_line
from bfs2.ui.assistant.session import AssistantSession

pytestmark = pytest.mark.unit


def test_the_default_folder_and_blank_roots_count_as_no_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert default_project_root() == tmp_path / "project"
    for root in ("", "  ", "project", str(tmp_path / "project"), None):
        assert is_default_project_root(root)
    assert not is_default_project_root(tmp_path / "exp_BFS")


def test_a_project_folder_goes_next_to_the_data_and_is_named_after_it(tmp_path):
    assert project_folder_for_data(str(tmp_path / "exp 1.nd2")) == tmp_path / "exp_1_BFS"
    folder = tmp_path / "plate3"
    folder.mkdir()
    assert project_folder_for_data(str(folder)) == tmp_path / "plate3_BFS"
    # A TIFF is read as its folder: the project must not land inside the folder BFS2 scans.
    assert project_folder_for_data(str(folder / "a.ome.tif")) == tmp_path / "plate3_BFS"
    with pytest.raises(ValueError, match="is a URL"):
        project_folder_for_data("s3://bucket/exp.zarr")


def test_check_project_folder_never_takes_someone_elses_work(tmp_path):
    params = {"input_mode": "Single Path", "raw": "D:/data/a.nd2"}
    assert check_project_folder(tmp_path / "absent", params).kind == "new"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert check_project_folder(empty, params).kind == "new"
    a_file = tmp_path / "file.txt"
    a_file.write_text("x")
    assert check_project_folder(a_file, params).kind == "not_a_project"
    other = tmp_path / "other"
    (other / "notes.txt").parent.mkdir()
    (other / "notes.txt").write_text("x")
    assert check_project_folder(other, params).kind == "not_a_project"
    project = tmp_path / "proj"
    ensure_default_params(project / PARAMS_RELPATH)
    update_params_in_csv(project / PARAMS_RELPATH, {"raw": "D:/data/b.nd2"})
    assert check_project_folder(project, params).kind == "other_project"
    update_params_in_csv(project / PARAMS_RELPATH, {"raw": "D:/data/a.nd2"})
    assert check_project_folder(project, params).kind == "same"


def test_create_project_carries_the_settings_and_file_list(tmp_path):
    old = tmp_path / "project"
    csv = old / PARAMS_RELPATH
    ensure_default_params(csv)
    listing = old / "paths_csv" / "assistant.csv"
    listing.parent.mkdir(parents=True)
    listing.write_text("path\nD:/a.nd2\n")
    update_params_in_csv(csv, {"nuclei_channel_index": "1", "file_list_csv": str(listing)})

    target = tmp_path / "exp_BFS"
    new_csv = create_project(target, csv)
    params = load_params_csv(new_csv)
    assert params["project_root"] == str(target) and params["nuclei_channel_index"] == "1"
    assert params["file_list_csv"] == str(target / "paths_csv" / "assistant.csv")
    assert Path(params["file_list_csv"]).read_text() == "path\nD:/a.nd2\n"
    # The conversation moves with AssistantSession.relocate, which can roll a failed copy back.
    assert not (target / ".bfs_assistant").exists()


def test_create_project_without_a_settings_file_starts_from_the_defaults(tmp_path):
    csv = create_project(tmp_path / "new", tmp_path / "missing" / PARAMS_RELPATH)
    assert load_params_csv(csv)["project_root"] == str(tmp_path / "new")


def test_the_session_moves_its_state_and_keeps_the_folders_earlier_conversation(tmp_path):
    csv = tmp_path / "a" / PARAMS_RELPATH
    ensure_default_params(csv)
    session = AssistantSession(tmp_path / "a", csv)
    session.submit_request("hello", model=None, effort=None)
    theirs = tmp_path / "b" / ".bfs_assistant" / "state.json"
    theirs.parent.mkdir(parents=True)
    theirs.write_text('{"requests": ["its own"]}', encoding="utf-8")
    revision = session.params_revision
    backup = session.relocate(tmp_path / "b", tmp_path / "b" / PARAMS_RELPATH)
    assert session.project_root == tmp_path / "b" and session.state_dir == tmp_path / "b" / ".bfs_assistant"
    assert session.params_revision == revision + 1
    assert backup is not None and backup.name.endswith(".json.bak")
    assert backup.read_text(encoding="utf-8") == '{"requests": ["its own"]}'
    assert "hello" in theirs.read_text(encoding="utf-8")
    assert session.relocate(tmp_path / "b", tmp_path / "b" / PARAMS_RELPATH) is None  # already there


def test_a_moved_router_serves_the_new_folder_and_tabs_on_the_old_one_follow(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant, "_routers", {})
    monkeypatch.setattr(assistant, "_moved", {})
    old_csv = tmp_path / "a" / PARAMS_RELPATH
    ensure_default_params(old_csv)
    router = assistant.get_router(tmp_path / "a", old_csv)
    new_csv = tmp_path / "b" / PARAMS_RELPATH
    assistant.move_router(
        tmp_path / "a", tmp_path / "b", relocate=lambda: router.session.relocate(tmp_path / "b", new_csv)
    )
    assert assistant.get_router(tmp_path / "b") is router
    assert router.session.params_csv == new_csv
    # A tab still on the old folder is sent to the new one instead of pointing Claude back.
    assert assistant.moved_project(tmp_path / "a") == str(tmp_path / "b")
    assert assistant.moved_project(tmp_path / "unknown") is None


def test_project_unchosen_is_the_default_folder_without_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert project_unchosen(tmp_path / "project") and project_unchosen("project")
    assert not project_unchosen(tmp_path / "exp_BFS")
    masks = tmp_path / "project" / "segmented" / "Raw_cpsam" / "a_S0"
    masks.mkdir(parents=True)
    (masks / "a_C0_T0001_cp_masks.tif").write_bytes(b"x")
    assert not project_unchosen(tmp_path / "project"), "a default folder with outputs is the user's project"


def test_prepared_differences_lists_only_prepared_settings_the_folder_holds_differently():
    from bfs2.config._default_params import DEFAULT_PARAMS

    defaults = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    prepared = {**defaults, "raw": "D:/a.nd2", "voxel_xy_um": "0.2", "project_root": "/scratch"}
    existing = {**defaults, "raw": "D:/a.nd2", "seg_nuclei_min_size": "5", "project_root": "/proj"}
    assert prepared_differences(prepared, existing) == [{"name": "voxel_xy_um", "folder": "", "prepared": "0.2"}]
    assert prepared_differences(defaults, existing) == [], "a setting left at its default was not prepared"


def test_the_prompt_says_when_no_project_is_chosen(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "no project chosen yet" in project_line(tmp_path / "project")
    assert project_line(tmp_path / "exp_BFS") == f"BFS2 project folder: {tmp_path / 'exp_BFS'}"


def test_back_up_assistant_state_keeps_every_earlier_copy(tmp_path):
    assert back_up_assistant_state(tmp_path, ".bfs_assistant") is None
    state = tmp_path / ".bfs_assistant" / "state.json"
    state.parent.mkdir()
    state.write_text("first", encoding="utf-8")
    one = back_up_assistant_state(tmp_path, ".bfs_assistant")
    state.write_text("second", encoding="utf-8")
    two = back_up_assistant_state(tmp_path, ".bfs_assistant")
    assert one != two and one.read_text(encoding="utf-8") == "first" and two.read_text(encoding="utf-8") == "second"
    assert state.read_text(encoding="utf-8") == "second"


def test_back_up_assistant_state_never_replaces_a_backup_taken_the_same_second(tmp_path, monkeypatch):
    from bfs2.ui.assistant import project

    monkeypatch.setattr(project.time, "strftime", lambda _fmt: "20261008_120000")
    state = tmp_path / ".bfs_assistant" / "state.json"
    state.parent.mkdir()
    state.write_text("now", encoding="utf-8")
    taken = state.with_name("state.20261008_120000.json.bak")
    taken.write_text("earlier", encoding="utf-8")
    # Another session's backup lands after any look-before-copy check would have run.
    monkeypatch.setattr(Path, "exists", lambda self: False)
    backup = back_up_assistant_state(tmp_path, ".bfs_assistant")
    monkeypatch.undo()
    assert backup == state.with_name("state.20261008_120000_1.json.bak")
    assert taken.read_text(encoding="utf-8") == "earlier" and backup.read_text(encoding="utf-8") == "now"
