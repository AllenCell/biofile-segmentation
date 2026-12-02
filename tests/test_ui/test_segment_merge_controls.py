"""The merge-fragment controls must render whenever nuclei are segmented.

The orchestrator applies ``seg_merge_fragments`` to nuclei masks whether or not
cytoplasm runs (``_merge_nuclei`` before return), so hiding the controls in the
dual-mode harmonization block left nuclei-only runs with no way to configure it.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest


def _app():
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import segment

    segment.render_input_model_settings(st.session_state["params"])


@pytest.mark.unit
@pytest.mark.parametrize("run_cyto", [False, True])
def test_render_input_model_settings_shows_merge_controls_when_nuclei_run(tmp_path, monkeypatch, run_cyto):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_function(_app, default_timeout=120)
    at.session_state["params"] = {"seg_run_nuclei": "True", "seg_run_cyto": str(run_cyto)}
    at.run()

    assert not at.exception, at.exception
    labels = [cb.label for cb in at.checkbox]
    assert labels.count("Merge over-segmented fragments") == 1
    number_labels = [n.label for n in at.number_input]
    assert "Drop objects below (um^3)" in number_labels
    assert "Merge pairs summing below (um^3)" in number_labels


@pytest.mark.unit
@pytest.mark.parametrize("enabled", [False, True])
def test_membrane_folder_input_follows_the_mitotic_correction_checkbox(tmp_path, monkeypatch, enabled):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_function(_app, default_timeout=120)
    at.session_state["params"] = {"seg_run_nuclei": "True", "seg_mitotic_correction": str(enabled)}
    at.run()

    assert not at.exception, at.exception
    labels = [t.label for t in at.text_input]
    assert ("Membrane folder for mitotic correction (optional)" in labels) is enabled
