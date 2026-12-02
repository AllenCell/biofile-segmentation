"""Load Data's Single Path box: a file-list CSV typed there is cleared, with the reason shown."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv

pytestmark = pytest.mark.integration

APP = """
import streamlit as st
from bfs2.ui.streamlit_app.pages.load_data import render_single_path_mode
from bfs2.ui.streamlit_app.params import get_params
render_single_path_mode(get_params())
"""


@pytest.fixture
def at(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    app = AppTest.from_string(APP, default_timeout=30)
    app.session_state["project_root"] = str(tmp_path)
    app.session_state["params_csv_path"] = csv
    app.session_state["params_project_root"] = str(tmp_path)
    app.session_state["params"] = load_params_csv(csv)
    return app


def _csv_warnings(app):
    return [w.value for w in app.warning if "is a CSV file" in w.value]


def test_a_saved_file_list_path_is_cleared_with_the_reason(at):
    at.session_state["params"]["raw"] = "/data/plate_list.csv"
    at.run()
    assert not at.exception
    assert at.text_input(key="raw_path_input").value == ""
    assert _csv_warnings(at) == [
        "The path 'plate_list.csv' is a CSV file. Switch to 'CSV File of Paths' mode to process file lists."
    ]


def test_a_file_list_typed_into_the_box_says_why_the_box_emptied(at, monkeypatch):
    from bfs2.ui.streamlit_app.pages import load_data

    raw_writes = []
    real_set_param = load_data.set_param

    def recording_set_param(name, value, *args, **kwargs):
        if name == "raw":
            raw_writes.append(value)
        return real_set_param(name, value, *args, **kwargs)

    monkeypatch.setattr(load_data, "set_param", recording_set_param)
    at.run()
    assert not _csv_warnings(at) and any("Enter a path" in i.value for i in at.info)
    at.text_input(key="raw_path_input").set_value("/data/plate_list.csv").run()
    assert not at.exception
    assert at.text_input(key="raw_path_input").value == ""
    # Flaky on Windows CI only: the edit callback saves the typed path, yet the page draws no warning.
    # CI showed raw writes == ["/data/plate_list.csv"], so the params were replaced before the render.
    # The paused flag is set only by a reload from disk, and this harness never clears it.
    state = at.session_state
    assert _csv_warnings(at), (
        f"the box empties, so the page must say why; raw writes: {raw_writes!r}, "
        f"reloaded from disk: {state['_widget_callbacks_paused'] if '_widget_callbacks_paused' in state else False}, "
        f"project_root={state['project_root']!r} vs params_project_root={state['params_project_root']!r}, "
        f"raw on disk={load_params_csv(state['params_csv_path']).get('raw')!r}"
    )


def test_an_image_path_is_kept(at, tmp_path):
    image = str(tmp_path / "missing.nd2")
    at.session_state["params"]["raw"] = image
    at.run()
    assert at.text_input(key="raw_path_input").value == image and not _csv_warnings(at)
