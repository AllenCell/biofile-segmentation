"""The Views menu's Import (F24): an uploaded view-config file goes into the project's preset store.

The upload's file name comes from the browser, so a crafted request can set it to anything; it may
name the imported preset (a bare config is named after its file's stem) but is never used as a path.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import tempfile
from pathlib import Path

import pytest

from bfs2.analytics.presets import load_presets
from bfs2.ui.dashboard.context import DashboardConfig

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS),
    reason="dash/dmc/ag-grid not installed (analytics extra)",
)
CONFIG = {"filters": {"chart_type": "box"}, "layout": []}


def _import_callback(root: Path):
    """The Import callback of a viewer built for ``root``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    from bfs2.ui.dashboard.app import build_dash_app
    from tests.test_ui.test_dashboard_split import _store

    build_dash_app(_store(root), DashboardConfig(project_root=str(root), session_id="s"))
    entry = next(
        e
        for e in reversed(list(GLOBAL_CALLBACK_MAP.values()))
        if any(i.get("id") == "dv-preset-import" for i in e.get("inputs", []))
    )
    return entry["callback"].__wrapped__


def _upload(config: dict) -> str:
    return "data:application/json;base64," + base64.b64encode(json.dumps(config).encode("utf-8")).decode("ascii")


@pytest.mark.unit
@pytest.mark.parametrize("name", ["view.json", "my view (2).json", "nullable.json"])
def test_a_plain_upload_name_is_kept(name):
    from bfs2.ui.dashboard.view_config import _upload_file_name

    assert _upload_file_name(name) == name


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [None, "", ".", "..", "../x.json", "..\\x.json", "C:x.json", "C:\\x.json", "/abs/x.json", "CON", "NUL.json", "x:y"],
)
def test_an_upload_name_with_a_path_or_a_device_is_replaced(name):
    from bfs2.ui.dashboard.view_config import _upload_file_name

    assert _upload_file_name(name) == "imported_view.json"


@needs_dash
@pytest.mark.unit
@pytest.mark.parametrize("name", ["../victim.json", "..\\victim.json", "C:victim.json", "<absolute>"])
def test_import_never_uses_the_uploaded_file_name_as_a_path(tmp_path, monkeypatch, name):
    """Regression: the upload was written to ``<temp>/<file name>`` and deleted after the import, so a
    crafted name ('../x', '..\\x', 'C:x', an absolute path) overwrote, then deleted, a file outside the
    temp folder, and a plain one clobbered a file of that name in the shared temp folder."""
    from bfs2.ui.dashboard import view_config

    project = tmp_path / "project"
    project.mkdir()
    import_cb = _import_callback(project)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))  # what tempfile.gettempdir() returns
    victim = tmp_path / "victim.json"
    victim.write_text("keep", encoding="utf-8")
    name = str(victim) if name == "<absolute>" else name
    seen: list[Path] = []
    real_import = view_config.import_preset

    def recording_import(root, path):
        seen.append(Path(path))
        return real_import(root, path)

    monkeypatch.setattr(view_config, "import_preset", recording_import)
    _options, selected = import_cb(_upload(CONFIG), name)
    assert victim.read_text(encoding="utf-8") == "keep"
    (written,) = seen
    assert written.parent.parent == temp and written.name == "imported_view.json"  # a fresh folder of its own
    assert not written.parent.exists()  # removed with the file
    assert selected == "imported_view" and load_presets(project)["imported_view"] == CONFIG


@needs_dash
@pytest.mark.unit
def test_import_names_a_bare_config_after_the_uploaded_file(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    import_cb = _import_callback(project)
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    (temp / "plate view.json").write_text("someone else's file", encoding="utf-8")
    _options, selected = import_cb(_upload(CONFIG), "plate view.json")
    assert selected == "plate view" and load_presets(project)["plate view"] == CONFIG
    assert (temp / "plate view.json").read_text(encoding="utf-8") == "someone else's file"
    assert [p.name for p in temp.iterdir()] == ["plate view.json"]  # nothing left behind
