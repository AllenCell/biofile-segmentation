"""Opening another project folder must not hand it the previous project's file list.

Reported from a real session: with ``organoid_W1-P11`` open, the user typed a new folder,
``AICS61_H2B_lattice_T100-T119``, into the sidebar's Project Root. The new project's CSV came up
with every setting at its default except ``file_list_csv``, which named
``organoid_W1-P11/paths_csv/file_list_20261027_164949.csv`` -- the organoid's own input, which
``bfs`` headless runs read ahead of ``raw``. ``open_project`` wrote whatever file list was open
into the folder it opened, new or existing.

The open list only travels when no project had been chosen yet (data loaded in BFS2's default
folder, the project picked after), the same rule Claude's ``bfs_set_project`` follows, and it is
copied into the new project so the project never points into another folder.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui.assistant.project import PARAMS_RELPATH, create_project

pytestmark = pytest.mark.unit

LIST_BODY = "path,scene_index,selected\n/data/W1-P11/fused.ome.zarr,0,True\n"


def _project_with_list(root: Path, name: str = "file_list_20261027_164949.csv") -> Path:
    """A project folder whose Load Data saved a file list into its ``paths_csv/``; returns the list."""
    ensure_default_params(root / PARAMS_RELPATH)
    listing = root / "paths_csv" / name
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(LIST_BODY, encoding="utf-8")
    update_params_in_csv(root / PARAMS_RELPATH, {"project_root": str(root), "raw": "/data/W1-P11/fused.ome.zarr"})
    return listing


def _open(monkeypatch, tmp_path: Path, previous_root: Path, file_list: Path | None, project_root: Path) -> dict:
    """Run the real ``open_project`` from ``previous_root`` (file list ``file_list`` open) to ``project_root``."""
    from bfs2.ui.streamlit_app import params, project_switch, state

    old_csv = previous_root / PARAMS_RELPATH
    session: dict = {
        "project_root": str(previous_root),
        "csv_filepath": str(file_list) if file_list else None,
        "params_csv_path": old_csv,
        "params_project_root": str(previous_root),
        "params": load_params_csv(old_csv) if old_csv.is_file() else {},
    }
    fake_st = MagicMock(session_state=session)
    for module in (params, project_switch, state):
        monkeypatch.setattr(module, "st", fake_st)
    monkeypatch.setattr(state, "_LAST_PROJECT_FILE", tmp_path / ".last_project_root")
    project_switch.open_project(str(project_root))
    return session


def test_a_new_folder_opened_from_a_project_starts_from_the_defaults_without_its_file_list(tmp_path, monkeypatch):
    """The session's exact sequence: a real project open, a new folder typed into Project Root."""
    organoid = tmp_path / "organoid_W1-P11"
    listing = _project_with_list(organoid)
    lattice = tmp_path / "AICS61_H2B_lattice_T100-T119"

    _open(monkeypatch, tmp_path, organoid, listing, lattice)

    saved = load_params_csv(lattice / PARAMS_RELPATH)
    assert saved["file_list_csv"] == "", (
        f"The new project was handed the previous project's file list {saved['file_list_csv']}; "
        "headless runs read file_list_csv ahead of raw, so it would process the organoid data."
    )
    inherited = {
        row["Parameter"]: saved[row["Parameter"]]
        for row in DEFAULT_PARAMS
        if row["Parameter"] != "project_root" and saved.get(row["Parameter"], "") != str(row["Value"])
    }
    assert inherited == {}, f"A new folder starts from the registry defaults; it inherited {inherited}"
    assert saved["project_root"] == str(lattice)
    assert not (lattice / "paths_csv").exists()


def test_opening_an_existing_project_keeps_its_own_file_list(tmp_path, monkeypatch):
    project_a = tmp_path / "plate_A"
    listing_a = _project_with_list(project_a, "file_list_a.csv")
    project_b = tmp_path / "plate_B"
    listing_b = _project_with_list(project_b, "file_list_b.csv")
    update_params_in_csv(project_b / PARAMS_RELPATH, {"file_list_csv": str(listing_b)})

    _open(monkeypatch, tmp_path, project_a, listing_a, project_b)

    assert load_params_csv(project_b / PARAMS_RELPATH)["file_list_csv"] == str(listing_b)


def test_an_existing_project_opened_from_the_default_folder_keeps_its_own_file_list(tmp_path, monkeypatch):
    """A folder with a parameters file opens as saved, even when the list open came from the default folder."""
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "project"
    listing = _project_with_list(scratch, "file_paths_scratch.csv")
    plate = tmp_path / "plate_B"
    own = _project_with_list(plate, "file_list_b.csv")
    update_params_in_csv(plate / PARAMS_RELPATH, {"file_list_csv": str(own)})

    _open(monkeypatch, tmp_path, scratch, listing, plate)

    assert load_params_csv(plate / PARAMS_RELPATH)["file_list_csv"] == str(own)
    assert not (plate / "paths_csv" / "file_paths_scratch.csv").exists()


def test_a_file_list_loaded_before_any_project_was_chosen_moves_into_the_new_project(tmp_path, monkeypatch):
    """PR #633's case still holds: data loaded in the default folder, then the project picked."""
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "project"
    listing = _project_with_list(scratch, "file_paths_20260805.csv")
    target = tmp_path / "exp_BFS"

    _open(monkeypatch, tmp_path, scratch, listing, target)

    carried = load_params_csv(target / PARAMS_RELPATH)["file_list_csv"]
    assert carried == str(target / "paths_csv" / "file_paths_20260805.csv")
    assert Path(carried).read_text(encoding="utf-8") == LIST_BODY


def test_following_claude_into_the_project_it_created_keeps_the_copied_file_list(tmp_path, monkeypatch):
    """``bfs_set_project`` copies the list into the new project; the tab that follows must not undo it."""
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "project"
    listing = _project_with_list(scratch, "assistant.csv")
    update_params_in_csv(scratch / PARAMS_RELPATH, {"file_list_csv": str(listing)})
    target = tmp_path / "exp_BFS"
    create_project(target, scratch / PARAMS_RELPATH)

    _open(monkeypatch, tmp_path, scratch, listing, target)

    assert load_params_csv(target / PARAMS_RELPATH)["file_list_csv"] == str(target / "paths_csv" / "assistant.csv")


def test_file_list_to_carry_keeps_a_list_outside_the_default_folder_and_drops_a_missing_one(tmp_path, monkeypatch):
    from bfs2.ui.streamlit_app.project_switch import file_list_to_carry

    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "project"
    scratch.mkdir()
    external = tmp_path / "lists" / "plate1.csv"
    external.parent.mkdir()
    external.write_text(LIST_BODY, encoding="utf-8")
    target = tmp_path / "exp_BFS"

    assert file_list_to_carry(str(external), str(scratch), str(target)) == str(external)
    assert file_list_to_carry("project/paths_csv/gone.csv", "project", str(target)) is None
    assert file_list_to_carry(None, str(scratch), str(target)) is None
    assert file_list_to_carry("", str(scratch), str(target)) is None
    assert not target.exists(), "deciding not to carry must not create the folder"
