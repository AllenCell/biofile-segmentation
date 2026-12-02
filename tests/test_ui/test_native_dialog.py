"""Native folder/file dialogs that start in the project's folders, and the imports they feed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from bfs2.ui.streamlit_app import native_dialog

# --- when the dialog is offered --------------------------------------------------------


@pytest.fixture
def desktop_launch(monkeypatch):
    """What the desktop launchers set; without it no dialog is offered."""
    monkeypatch.setenv(native_dialog.NATIVE_DIALOGS_ENV, "1")


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "0", ""])
def test_no_desktop_launcher_flag_means_no_native_dialog(monkeypatch, value):
    monkeypatch.setattr(native_dialog.sys, "platform", "win32")
    monkeypatch.setattr(native_dialog, "_tk_loads", lambda: True)
    if value is None:
        monkeypatch.delenv(native_dialog.NATIVE_DIALOGS_ENV, raising=False)
    else:
        monkeypatch.setenv(native_dialog.NATIVE_DIALOGS_ENV, value)
    assert not native_dialog.native_dialogs_available(None)


@pytest.mark.unit
def test_a_remote_browser_gets_no_native_dialog(desktop_launch, monkeypatch):
    monkeypatch.setattr(native_dialog.sys, "platform", "win32")
    assert not native_dialog.native_dialogs_available("10.0.0.5")


@pytest.mark.unit
def test_no_tkinter_means_no_native_dialog(desktop_launch, monkeypatch):
    monkeypatch.setattr(native_dialog.sys, "platform", "win32")
    monkeypatch.setattr(native_dialog, "_tk_loads", lambda: False)
    assert not native_dialog.native_dialogs_available(None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("win32", {}, True),
        ("darwin", {}, True),
        ("linux", {}, False),  # a container or SSH session with no display
        ("linux", {"DISPLAY": ":0"}, True),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, False),  # Tk needs X11; no XWayland, no dialog
        ("linux", {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, True),
    ],
)
def test_a_local_browser_gets_the_dialog_where_a_display_exists(desktop_launch, monkeypatch, platform, env, expected):
    monkeypatch.setattr(native_dialog.sys, "platform", platform)
    monkeypatch.setattr(native_dialog, "_tk_loads", lambda: True)
    for var in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    assert native_dialog.native_dialogs_available(None) is expected


# --- where it starts -------------------------------------------------------------------


@pytest.mark.unit
def test_the_dialog_starts_in_the_first_existing_folder(tmp_path: Path):
    project = tmp_path / "project"
    (project / "paths_csv").mkdir(parents=True)
    assert native_dialog.start_folder(project / "paths_csv", project) == project / "paths_csv"


@pytest.mark.unit
def test_a_missing_folder_starts_at_its_nearest_existing_parent(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    assert native_dialog.start_folder(None, "", project / "configs" / "deeper") == project


@pytest.mark.unit
def test_nothing_usable_starts_at_home(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(native_dialog.Path, "home", classmethod(lambda cls: tmp_path))
    assert native_dialog.start_folder(None, "") == tmp_path


# --- running it ------------------------------------------------------------------------


def _fake_run(monkeypatch, *, stdout: str = "", returncode: int = 0, raises: Exception | None = None):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="boom")

    monkeypatch.setattr(native_dialog.subprocess, "run", fake_run)
    return calls


@pytest.mark.unit
def test_a_chosen_folder_comes_back_as_a_path(monkeypatch, tmp_path: Path):
    calls = _fake_run(monkeypatch, stdout=json.dumps({"path": str(tmp_path)}))

    assert native_dialog.pick_folder(tmp_path, "Choose") == tmp_path
    spec = json.loads(calls[0][-1])
    assert calls[0][0] == sys.executable
    assert spec == {"kind": "folder", "initial": str(tmp_path), "title": "Choose"}


@pytest.mark.unit
def test_a_file_dialog_passes_its_start_folder_and_file_types(monkeypatch, tmp_path: Path):
    chosen = tmp_path / "file_list.csv"
    calls = _fake_run(monkeypatch, stdout=json.dumps({"path": str(chosen)}))

    assert native_dialog.pick_file(tmp_path, "Pick") == chosen
    spec = json.loads(calls[0][-1])
    assert spec["kind"] == "file" and spec["initial"] == str(tmp_path)
    assert spec["filetypes"] == [["CSV files", "*.csv"]]


@pytest.mark.unit
@pytest.mark.parametrize(
    "fake",
    [
        {"stdout": json.dumps({"path": ""})},  # cancelled
        {"stdout": "", "returncode": 1},  # tkinter failed to start
        {"stdout": "not json"},
        {"raises": subprocess.TimeoutExpired("python", 1)},
        {"raises": OSError("no python")},
    ],
)
def test_a_cancelled_or_failed_dialog_returns_none(monkeypatch, tmp_path: Path, fake):
    _fake_run(monkeypatch, **fake)
    assert native_dialog.pick_folder(tmp_path, "Choose") is None


@pytest.mark.unit
def test_the_dialog_script_is_valid_python():
    compile(native_dialog._DIALOG_SCRIPT, "<dialog>", "exec")


# --- what the dialogs feed -------------------------------------------------------------


@pytest.mark.unit
def test_a_chosen_parameters_csv_becomes_the_projects(monkeypatch, tmp_path: Path):
    from bfs2.ui.streamlit_app import app

    saved: dict = {}
    monkeypatch.setattr(
        "bfs2.ui.streamlit_app.params.save_params_csv", lambda path, rows: saved.update(path=path, rows=rows)
    )
    monkeypatch.setattr(app, "load_params_csv", lambda path: saved.update(loaded=path))
    monkeypatch.setattr(app, "set_state", lambda key, value: saved.update({key: value}))
    monkeypatch.setattr(app, "restore_completed_stages_from_disk", lambda root: saved.update(restored=root))
    monkeypatch.setattr(app, "set_param", lambda name, value, save=True: saved.update({f"param_{name}": value}))
    configs = tmp_path / "configs"

    ok = app._import_params_csv(pd.DataFrame({"Parameter": ["tp_range"], "Value": ["1-4"]}), configs, configs / "p.csv")

    assert ok and configs.is_dir()
    assert saved["path"] == configs / "p.csv" and saved["loaded"] == str(configs / "p.csv")
    assert saved["rows"] == [{"Parameter": "tp_range", "Value": "1-4"}]
    assert saved["restored"] == tmp_path, "the completed stages must come from this project's outputs"
    assert saved["param_project_root"] == str(tmp_path), "the imported file's project_root names another project"


@pytest.mark.unit
def test_a_csv_without_parameter_columns_is_refused(monkeypatch, tmp_path: Path):
    from bfs2.ui.streamlit_app import app

    errors: list[str] = []
    monkeypatch.setattr(app.st, "error", errors.append)

    assert not app._import_params_csv(pd.DataFrame({"path": ["a.nd2"]}), tmp_path / "configs", tmp_path / "p.csv")
    assert errors and "Parameter" in errors[0]
    assert not (tmp_path / "configs").exists()


@pytest.mark.unit
def test_a_file_list_from_elsewhere_is_normalized_and_saved_into_paths_csv(monkeypatch, tmp_path: Path):
    from bfs2.ui.streamlit_app.pages import load_data

    loaded: list[Path] = []
    monkeypatch.setattr(load_data, "_load_file_list_csv_into_state", lambda path, show_feedback: loaded.append(path))
    paths_csv = tmp_path / "project" / "paths_csv"

    count, saved = load_data._import_file_list_df(pd.DataFrame({"File Path": [str(tmp_path / "x.nd2")]}), paths_csv)

    assert count == 1 and saved.parent == paths_csv and loaded == [saved]
    table = pd.read_csv(saved)
    assert {"path", "selected", "scenes", "valid"} <= set(table.columns)
    assert not bool(table["valid"][0])  # x.nd2 does not exist


@pytest.mark.unit
def test_a_deselected_file_stays_deselected(monkeypatch, tmp_path: Path):
    """astype(bool) read the string "False" as True and re-selected the file."""
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(load_data, "_load_file_list_csv_into_state", lambda path, show_feedback: None)
    table = pd.DataFrame({"path": ["a.nd2", "b.nd2"], "selected": ["False", None]}, dtype=object)

    _, saved = load_data._import_file_list_df(table, tmp_path / "paths_csv")

    assert pd.read_csv(saved)["selected"].tolist() == [False, False]


@pytest.mark.unit
def test_a_file_list_without_a_path_column_is_refused(tmp_path: Path):
    from bfs2.ui.streamlit_app.pages import load_data

    with pytest.raises(ValueError, match="path"):
        load_data._import_file_list_df(pd.DataFrame({"name": ["x"]}), tmp_path / "paths_csv")
    assert not (tmp_path / "paths_csv").exists()


@pytest.mark.unit
def test_an_import_reruns_with_every_widget_reading_the_new_parameters(monkeypatch):
    from bfs2.ui.streamlit_app import app

    calls: list[str] = []
    monkeypatch.setattr(app.st, "toast", lambda message, icon=None: calls.append(f"toast:{message}"))
    monkeypatch.setattr(app, "get_params", lambda: {"tp_range": "1-4"})
    monkeypatch.setattr(app, "sync_widget_state_from_params", lambda params: calls.append(f"sync:{params}"))
    monkeypatch.setattr(app.st, "rerun", lambda: calls.append("rerun"))

    app._after_params_import("Parameters imported!")

    assert calls == ["toast:Parameters imported!", "sync:{'tp_range': '1-4'}", "rerun"]


@pytest.mark.unit
def test_tk_must_actually_load_not_just_be_present(monkeypatch):
    real_import = native_dialog.importlib.import_module

    def broken_tk(name, *args):
        if name == "_tkinter":
            raise ImportError("DLL load failed while importing _tkinter")
        return real_import(name, *args)

    monkeypatch.setattr(native_dialog.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(native_dialog.importlib, "import_module", broken_tk)
    assert not native_dialog._tk_loads.__wrapped__()
    monkeypatch.setattr(native_dialog.importlib.util, "find_spec", lambda name: None)
    assert not native_dialog._tk_loads.__wrapped__()


@pytest.mark.unit
def test_parameter_values_are_imported_as_written(tmp_path: Path):
    """A Value column of numbers with a blank cell parsed as floats, saving 1 back as 1.0."""
    from bfs2.ui.streamlit_app import app

    csv = tmp_path / "p.csv"
    csv.write_text(
        "Parameter,Value,Stage,Description\ngpu_workers,2,a,\ncrop_z_min,,b,\nlf_overlap,0.25,c,\n", encoding="utf-8"
    )

    table = app._read_params_table(csv)

    assert table["Value"].tolist() == ["2", "", "0.25"]


@pytest.mark.unit
def test_two_imports_in_the_same_second_never_overwrite_each_other(monkeypatch, tmp_path: Path):
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(load_data, "_load_file_list_csv_into_state", lambda path, show_feedback: None)

    class _Frozen(load_data.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 9, 12, 0, 0)

    monkeypatch.setattr(load_data, "datetime", _Frozen)
    paths_csv = tmp_path / "paths_csv"
    _, first = load_data._import_file_list_df(pd.DataFrame({"path": ["a.nd2"]}), paths_csv)
    _, second = load_data._import_file_list_df(pd.DataFrame({"path": ["b.nd2"]}), paths_csv)

    assert first != second
    assert pd.read_csv(first)["path"].tolist() == ["a.nd2"]
    assert pd.read_csv(second)["path"].tolist() == ["b.nd2"]


@pytest.mark.unit
def test_loading_a_file_list_gives_the_table_a_fresh_editor(monkeypatch, tmp_path: Path):
    """A keyed data editor re-applied an edit from the previous list to the new one by row position."""
    from bfs2.ui.streamlit_app.pages import load_data

    bumps: list[int] = []
    monkeypatch.setattr(load_data, "_bump_file_table_version", lambda: bumps.append(1))
    for name in ("set_state", "set_param"):
        monkeypatch.setattr(load_data, name, lambda *a, **k: None)
    monkeypatch.setattr(load_data, "get_state", lambda key, default=None: default)
    monkeypatch.setattr(load_data, "clear_file_caches", lambda: None)
    monkeypatch.setattr(load_data, "clear_dataset_state", lambda: None)
    csv = tmp_path / "list.csv"
    pd.DataFrame({"path": ["a.nd2"], "scene_index": [0]}).to_csv(csv, index=False)

    assert load_data._load_file_list_csv_into_state(csv)
    assert bumps == [1]
