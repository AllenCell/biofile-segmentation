"""Visualize-page CSV reads go through ``get_param``, not raw ``params.get``.

The figure/export helpers used to read the CSV with ``int(params.get(...))`` and
``str(params.get(...)).lower() == "true"``. A cleared cell in
``processing_parameters.csv`` reads as ``""`` (not missing), so ``int("")``
raised and killed the page, and a typo in a boolean cell silently became
``False`` instead of falling back to the documented default.
"""

from __future__ import annotations

import pytest

import bfs2.ui.streamlit_app.pages.visualize as viz


@pytest.mark.unit
def test_setup_figure_empty_csv_cells_fall_back_to_defaults():
    """Test that setup_figure uses defaults when CSV cells are blank."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    params = {
        "fig_width": "",
        "fig_height": "",
        "fig_dpi": "",
        "fig_style": "",
        "fig_fontsize": "",
    }

    # rc_context: setup_figure mutates the global rcParams (font.size) and calls
    # plt.style.use, neither of which closing the figure undoes.
    with matplotlib.rc_context():
        fig, _ax = viz.setup_figure(params)
        try:
            assert fig.get_figwidth() == pytest.approx(8.0)
            assert fig.get_figheight() == pytest.approx(6.0)
            assert fig.dpi == pytest.approx(300)
            assert matplotlib.rcParams["font.size"] == pytest.approx(12)
        finally:
            matplotlib.pyplot.close(fig)


@pytest.mark.unit
def test_setup_figure_accepts_float_strings_for_int_params():
    """Test that setup_figure parses '300.0' from a spreadsheet round-trip."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    with matplotlib.rc_context():
        fig, _ax = viz.setup_figure({"fig_dpi": "150.0", "fig_fontsize": "10.0"})
        try:
            assert fig.dpi == pytest.approx(150)
            # "10.0" must survive the int conversion get_param does for int defaults
            assert matplotlib.rcParams["font.size"] == pytest.approx(10)
        finally:
            matplotlib.pyplot.close(fig)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected_in_message"),
    [("0", "montage_cols is 0"), ("0.5", "montage_cols is 0"), ("-2", "montage_cols is -2")],
)
def test_export_montage_rejects_non_positive_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path, value: str, expected_in_message: str
):
    """Test that export_montage reports a bad montage_cols instead of crashing.

    ``get_param`` truncates ("0.5" -> 0), so an unguarded value reaches the grid
    math and raises ZeroDivisionError on ``(n_panels + n_cols - 1) // n_cols``.
    """
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    viz.export_montage(tmp_path / "out.png", {"montage_cols": value}, tmp_path)

    assert len(errors) == 1, f"Expected exactly one st.error call; got {errors}."
    assert expected_in_message in errors[0], f"Error must name montage_cols and its actual value; got {errors[0]!r}."
    assert "1 or greater" in errors[0], f"Error must state the valid range for montage_cols; got {errors[0]!r}."


@pytest.mark.unit
def test_export_montage_rejects_negative_spacing(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a negative montage_spacing is reported, not used as a size."""
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    viz.export_montage(tmp_path / "out.png", {"montage_spacing": "-5"}, tmp_path)

    assert len(errors) == 1, f"Expected exactly one st.error call; got {errors}."
    assert "montage_spacing is -5" in errors[0] and "0 or greater" in errors[0], (
        f"Error must name montage_spacing, its value, and valid range; got {errors[0]!r}."
    )


@pytest.mark.unit
@pytest.mark.parametrize("value", ["0", "0.5", "-1"])
def test_export_timepoint_series_rejects_non_positive_step(monkeypatch: pytest.MonkeyPatch, tmp_path, value: str):
    """Test that a series_step below 1 is reported instead of reaching range()."""
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    viz.export_timepoint_series(tmp_path / "out.tif", {"series_step": value}, tmp_path)

    assert len(errors) == 1, f"Expected exactly one st.error call; got {errors}."
    assert "series_step is" in errors[0] and "1 or greater" in errors[0], (
        f"Error must name series_step, its value, and valid range; got {errors[0]!r}."
    )


@pytest.mark.unit
def test_export_timepoint_series_rejects_negative_frame_count(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a negative series_num is reported, not treated as 'all frames'."""
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    viz.export_timepoint_series(tmp_path / "out.tif", {"series_num": "-3"}, tmp_path)

    assert len(errors) == 1, f"Expected exactly one st.error call; got {errors}."
    assert "series_num is -3" in errors[0] and "0 or greater" in errors[0], (
        f"Error must name series_num, its value, and valid range; got {errors[0]!r}."
    )
