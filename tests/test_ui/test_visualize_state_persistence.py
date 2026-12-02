"""Visualize keeps its last preview / figure across the size-control rerun without ever showing a stale one."""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.ui.streamlit_app.pages import visualize


@pytest.mark.unit
def test_preview_signature_changes_when_the_source_file_is_rewritten(tmp_path):
    """Test that a preview stashed for a file is not redrawn after the file changed on disk."""
    source = tmp_path / "slice.tif"
    source.write_bytes(b"one")
    before = visualize._preview_signature(str(source), 0, 0, 0, False)
    os.utime(source, ns=(1_000_000_000, 2_000_000_000))
    assert visualize._preview_signature(str(source), 0, 0, 0, False) != before


@pytest.mark.unit
def test_figure_signature_changes_with_the_type_project_and_every_option(tmp_path):
    """Test that the stashed figure is hidden as soon as any option it was built from changes."""
    params = {"fig_width": 8.0, "fig_dpi": 300, "count_group": "none"}
    base = visualize._figure_signature("Cell Count Over Time", params, tmp_path)
    assert base == visualize._figure_signature("Cell Count Over Time", dict(params), tmp_path)
    assert base != visualize._figure_signature("Track Statistics", params, tmp_path)
    assert base != visualize._figure_signature("Cell Count Over Time", params, tmp_path / "other")
    for key, value in [("fig_width", 9.0), ("fig_dpi", 150), ("count_group", "scene"), ("count_error", False)]:
        assert base != visualize._figure_signature("Cell Count Over Time", {**params, key: value}, tmp_path)


@pytest.mark.unit
def test_generate_figure_drops_the_previous_figure_so_a_failure_cannot_redraw_it(tmp_path):
    """Test that a failed generation leaves no stashed figure behind for the next rerun to show."""
    pytest.importorskip("matplotlib")
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")

    def script(root):
        from pathlib import Path

        import streamlit as st

        from bfs2.ui.streamlit_app.pages import visualize

        st.session_state["viz_figure_last"] = {"signature": "old", "fig": None, "saved_to": Path("old.png")}
        visualize.generate_figure("Cell Count Over Time", {}, Path(root))

    at = AppTest.from_function(script, args=(str(blocker),), default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.error, "the failure is reported"
    assert "viz_figure_last" not in at.session_state


@pytest.mark.unit
@pytest.mark.parametrize("analysis_dir", ["features", "tracked"])
def test_figure_signature_changes_when_the_analysis_outputs_are_rewritten(tmp_path, analysis_dir):
    """Test that a stashed figure is hidden once features or tracking rewrite the files it was drawn from."""
    outputs = tmp_path / analysis_dir
    outputs.mkdir()
    table = outputs / "table.csv"
    table.write_text("a", encoding="utf-8")
    later = time.time_ns() + 10_000_000_000  # after the directory's own mtime, which the token also reads
    os.utime(table, ns=(later, later))
    before = visualize._figure_signature("Cell Count Over Time", {}, tmp_path)
    assert before == visualize._figure_signature("Cell Count Over Time", {}, tmp_path)
    os.utime(table, ns=(later + 10_000_000_000, later + 10_000_000_000))
    assert visualize._figure_signature("Cell Count Over Time", {}, tmp_path) != before


@pytest.mark.unit
def test_show_generated_figure_still_shows_the_saved_figure_when_the_theme_lookup_raises():
    """Test that an unavailable browser theme falls back to the light figure instead of aborting the render."""
    pytest.importorskip("matplotlib")

    def script():
        from pathlib import Path
        from unittest import mock

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import streamlit as st

        from bfs2.ui.streamlit_app.pages import visualize

        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        with mock.patch.object(
            type(st.context), "theme", new_callable=mock.PropertyMock, side_effect=RuntimeError("no theme")
        ):
            visualize._show_generated_figure(fig, Path("figure.png"))

    at = AppTest.from_function(script, default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Figure saved to" in success.value for success in at.success)
