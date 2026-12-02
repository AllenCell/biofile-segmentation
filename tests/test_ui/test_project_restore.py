"""Opening BFS2 must reopen the last project with its own settings and write no stray parameter CSVs.

The widget sync used to copy the CSV's project_root row into the session, so a fresh CSV (empty
row) or a copied or moved project (a row naming the old folder) switched the app to another
folder on startup and wrote a defaults CSV there, beside the user's real settings.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, migrate_params_csv, update_params_in_csv
from bfs2.ui.streamlit_app import state

pytestmark = pytest.mark.integration

APP = "from bfs2.ui.streamlit_app.app import main\nmain()\n"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    last = tmp_path / ".last_project_root"
    monkeypatch.setattr(state, "_LAST_PROJECT_FILE", last)
    # AppState's default project is cwd/"project", evaluated at import; point it here too.
    monkeypatch.setattr(state._DEFAULT_STATE, "project_root", tmp_path / "project")
    logging.getLogger("bfs2.widget_sync").setLevel(logging.WARNING)
    return tmp_path, last


def _project(root: Path, csv_project_root: str | None) -> Path:
    root.mkdir(parents=True)
    if csv_project_root is not None:
        csv = root / "configs" / "processing_parameters.csv"
        ensure_default_params(csv)
        update_params_in_csv(csv, {"project_root": csv_project_root, "raw": "D:/real/data.nd2"})
    return root


def _open(last: Path, project: Path | str) -> AppTest:
    last.write_text(str(project))
    at = AppTest.from_string(APP, default_timeout=60)
    at.run()
    at.run()  # any click reruns the script
    assert not at.exception
    return at


def _csvs(base: Path) -> set[Path]:
    return set(base.rglob("processing_parameters*.csv"))


@pytest.mark.parametrize("row", ["", "old_location", None], ids=["empty-row", "moved-project", "own-folder"])
def test_the_last_project_reopens_with_its_settings_whatever_its_csv_row_says(workspace, row):
    base, last = workspace
    project = base / "projA"
    csv_row = str(project) if row is None else (str(base / row) if row else "")
    _project(project, csv_row)
    before = _csvs(base)
    at = _open(last, project)
    assert str(at.session_state["project_root"]) == str(project)
    assert at.session_state["params"]["raw"] == "D:/real/data.nd2"
    assert _csvs(base) == before, "opening the project wrote a parameter CSV"
    assert not (base / "old_location").exists() and not (base / "configs").exists()
    # The row is corrected to the folder the CSV lives in.
    assert (project / "configs" / "processing_parameters.csv").read_text().count(f"project_root,{project},") == 1


def test_a_new_project_folder_gets_exactly_one_csv(workspace):
    base, last = workspace
    project = _project(base / "projD", None)
    at = _open(last, project)
    assert str(at.session_state["project_root"]) == str(project)
    assert sorted(p.relative_to(base) for p in _csvs(base)) == [Path("projD/configs/processing_parameters.csv")]


def test_a_missing_last_project_is_named_and_nothing_is_written(workspace):
    base, last = workspace
    at = _open(last, base / "unplugged" / "proj")
    assert any("The last project folder was not found" in w.value for w in at.warning)
    assert _csvs(base) == set() and not (base / "project").exists()


def test_reopening_an_unchanged_project_leaves_its_csv_untouched(workspace):
    base, last = workspace
    project = _project(base / "projA", None)
    _open(last, project)
    csv = project / "configs" / "processing_parameters.csv"
    stamp, files = csv.stat().st_mtime_ns, _csvs(base)
    _open(last, project)
    assert csv.stat().st_mtime_ns == stamp and _csvs(base) == files


def test_a_project_whose_csv_is_malformed_still_opens(workspace):
    """The project_root sync cannot rewrite a CSV without the Parameter/Value header; the project opens anyway."""
    base, last = workspace
    project = base / "projM"
    csv = project / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("name,setting\nraw,D:/real/data.nd2\n", encoding="utf-8")
    at = _open(last, project)
    assert str(at.session_state["project_root"]) == str(project)
    assert csv.read_text(encoding="utf-8") == "name,setting\nraw,D:/real/data.nd2\n", "the unreadable CSV was rewritten"


def test_migration_ignores_row_order_and_writes_no_dated_copy(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    update_params_in_csv(csv, {"not_registered_yet": "1"})  # appended out of stage order
    migrate_params_csv(csv)
    stamp = csv.stat().st_mtime_ns
    assert migrate_params_csv(csv) == (0, 0, 0)
    assert csv.stat().st_mtime_ns == stamp
    assert sorted(p.name for p in csv.parent.iterdir()) == ["processing_parameters.csv"]


def test_a_fresh_install_opens_on_the_default_project_without_writing(workspace):
    """No saved project at all: the default project is shown as text and nothing is written."""
    base, _last = workspace
    at = AppTest.from_string(APP, default_timeout=60)
    at.run()
    at.run()
    assert not at.exception
    assert at.session_state["project_root"] == str(base / "project")
    assert at.text_input(key="sidebar_project_root").value == str(base / "project")
    assert _csvs(base) == set() and not (base / "project").exists()
