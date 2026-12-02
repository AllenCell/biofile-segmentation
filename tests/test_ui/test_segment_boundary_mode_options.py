"""The Segment page must offer every boundary mode the orchestrator acts on.

It offered none/shave/reassign only, and ``sm.selectbox`` resets a saved value that is not
among its options to the default -- so a project saved with ``seg_boundary_mode=expand_cells``
showed "No boundary adjustment" and was written back as "none" on the next run.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from bfs2.types.requests import BOUNDARY_MODES

LABEL = "Nuclei Boundary Handling"


def _app():
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import segment

    segment.render_input_model_settings(st.session_state["params"])


def _boundary_box(boundary_mode: str, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_function(_app, default_timeout=120)
    at.session_state["params"] = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "True",
        "seg_boundary_mode": boundary_mode,
    }
    at.run()
    assert not at.exception, at.exception
    return next(box for box in at.selectbox if box.label == LABEL)


@pytest.mark.unit
def test_segment_page_boundary_mode_keeps_a_saved_expand_cells(tmp_path, monkeypatch):
    box = _boundary_box("expand_cells", tmp_path, monkeypatch)

    assert box.value == "expand_cells"


@pytest.mark.unit
def test_segment_page_boundary_mode_offers_every_orchestrator_mode(tmp_path, monkeypatch):
    box = _boundary_box("none", tmp_path, monkeypatch)

    assert len(box.options) == len(BOUNDARY_MODES)
    for mode in BOUNDARY_MODES:
        assert box.set_value(mode).value == mode
