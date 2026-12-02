"""Unit tests for chart rendering (bfs2.analytics.explore.render).

kaleido and matplotlib are optional: each test controls which of them the
module can import (``sys.modules[name] = None`` hides one), and kaleido's
Chrome failures are simulated by replacing ``plotly.io.to_image``.
"""

from __future__ import annotations

import json
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest

plotly = pytest.importorskip("plotly")
go = pytest.importorskip("plotly.graph_objects")
pio = pytest.importorskip("plotly.io")
# Bind plotly's own kaleido reference now, so a test that hides kaleido cannot
# leave plotly believing it is missing for the rest of the session.
plotly_kaleido = pytest.importorskip("plotly.io._kaleido")

from bfs2.analytics import figure_export  # noqa: E402
from bfs2.analytics.explore import render  # noqa: E402
from bfs2.analytics.explore.render import (  # noqa: E402
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_WIDTH,
    MIN_IMAGE_SIDE,
    RenderedFigure,
    clamp_image_size,
    figure_summary,
    render_figure,
    render_html,
    render_image,
)
from bfs2.analytics.figure_export import FigureExportUnavailable  # noqa: E402
from bfs2.analytics.track_plots import ChartSpec, build_figure, short_axis_label  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
LONG = "gpu_volume_um3_C0_nuclei_BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
# Copies of plotly/io/_kaleido.py's PLOTLY_GET_CHROME_ERROR_MSG (kaleido 1.x cannot find Chrome) and
# KALEIDO_REQUIRED_MSG (kaleido older than 1.0). plotly 5, inside the declared plotly>=5.0, has
# neither constant, so reading them from plotly would fail this module's collection there.
PLOTLY_CHROME_MSG = (
    "\n\nKaleido requires Google Chrome to be installed.\n\nEither download and install Chrome "
    "yourself following Google's instructions for your operating system,\nor install it from "
    "your terminal by running:\n\n    $ plotly_get_chrome\n\n"
)
PLOTLY_KALEIDO_REQUIRED_MSG = (
    "\nImage export requires the Kaleido package, v1.0.0 or greater,\nwhich can be installed "
    'using pip:\n\n    $ pip install --upgrade "kaleido>=1"\n'
)
# plotly 6 writes numpy arrays as base64 typed arrays ({"dtype", "bdata"}); plotly 5 writes JSON lists.
_PLOTLY_TYPED_ARRAYS = int(plotly.__version__.split(".")[0]) >= 6
_needs_typed_arrays = pytest.mark.skipif(not _PLOTLY_TYPED_ARRAYS, reason="plotly<6 writes no typed arrays")


def _png_size(png: bytes) -> tuple[int, int]:
    """Width and height from a PNG's IHDR chunk."""
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    volume = rng.normal(500.0, 50.0, 60)
    volume[[3, 40]] = np.nan
    return pd.DataFrame(
        {
            "track_id": np.repeat(np.arange(6), 10),
            "timepoint": np.tile(np.arange(10), 6),
            LONG: volume,
            "predicted_class": ["interphase"] * 30 + ["mitotic"] * 20 + [None] * 10,
        }
    )


@pytest.fixture
def no_kaleido(monkeypatch):
    """kaleido is not importable."""
    monkeypatch.setitem(sys.modules, "kaleido", None)


@pytest.fixture
def no_matplotlib(monkeypatch):
    """matplotlib is not importable."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)


@pytest.fixture
def fake_to_image(monkeypatch):
    """kaleido "installed" (CI has none); plotly.io.to_image answers with whatever the test sets.

    ``calls`` records each (figure, kwargs); ``result`` is returned, or raised
    when it is an exception.
    """
    monkeypatch.setitem(sys.modules, "kaleido", types.ModuleType("kaleido"))
    state = types.SimpleNamespace(calls=[], result=PNG_MAGIC + b"fake")

    def _to_image(fig, **kwargs):
        state.calls.append((fig, kwargs))
        if isinstance(state.result, BaseException):
            raise state.result
        return state.result

    monkeypatch.setattr(pio, "to_image", _to_image)
    return state


def _figure(frame: pd.DataFrame, chart_type: str, **spec_kwargs):
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y=LONG, color_by="predicted_class", **spec_kwargs)
    return build_figure(frame, spec)


# --- clamp_image_size ------------------------------------------------------------


@pytest.mark.unit
def test_clamp_image_size_caps_large_and_floors_small_requests():
    """Test that clamp_image_size keeps requests inside the model-sized bounds."""
    assert clamp_image_size(5000, 5000) == (MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT)
    assert clamp_image_size(10, -3) == (MIN_IMAGE_SIDE, MIN_IMAGE_SIDE)
    assert clamp_image_size(900, 520) == (900, 520)


# --- render_figure -----------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "line+markers", "histogram", "box", "violin", "bar"])
def test_render_figure_without_kaleido_draws_matplotlib_png(frame, no_kaleido, chart_type):
    """Test that render_figure falls back to a matplotlib PNG of the requested size when kaleido is missing."""
    pytest.importorskip("matplotlib")

    result = render_figure(_figure(frame, chart_type), width=900, height=520)

    assert result.backend == "matplotlib"
    assert result.png is not None and result.png.startswith(PNG_MAGIC)
    assert _png_size(result.png) == (900, 520)
    assert "pip install kaleido" in result.reason
    assert "matplotlib fallback" in result.reason


@pytest.mark.unit
def test_render_figure_without_kaleido_draws_binned_box_and_colour_mapped_traces(frame, no_kaleido):
    """Test that the fallback draws a binned-X box and per-point class colours (hex and rgb())."""
    pytest.importorskip("matplotlib")
    color_map = {"interphase": "#1f77b4", "mitotic": "rgb(214, 39, 40)"}

    binned = render_figure(_figure(frame, "box", x_bin={"mode": "percentile", "value": 3}))
    coloured = render_figure(_figure(frame, "scatter", color_map=color_map))

    assert binned.backend == "matplotlib" and binned.png.startswith(PNG_MAGIC)
    assert coloured.backend == "matplotlib" and coloured.png.startswith(PNG_MAGIC)


@pytest.mark.unit
def test_render_figure_without_any_backend_returns_no_image_and_both_reasons(frame, no_kaleido, no_matplotlib):
    """Test that render_figure returns png=None with an actionable reason when neither backend exists."""
    result = render_figure(_figure(frame, "box"))

    assert result.png is None
    assert result.backend is None
    assert "pip install kaleido" in result.reason
    assert "matplotlib is not installed" in result.reason


@pytest.mark.unit
def test_render_figure_falls_back_when_chrome_is_missing(frame, fake_to_image):
    """Test that plotly's Chrome-missing RuntimeError leads to the matplotlib fallback with the Chrome hint."""
    pytest.importorskip("matplotlib")
    fake_to_image.result = RuntimeError(PLOTLY_CHROME_MSG)

    result = render_figure(_figure(frame, "box"))

    assert result.backend == "matplotlib"
    assert result.png.startswith(PNG_MAGIC)
    assert "plotly_get_chrome" in result.reason
    assert "Google Chrome" in result.reason


@pytest.mark.unit
def test_render_figure_with_kaleido_clamps_size_and_shortens_axis_titles(frame, fake_to_image):
    """Test that the kaleido path gets a clamped size and a short Y title while the caller's figure is untouched."""
    fig = _figure(frame, "box")
    # The chart builders shorten their own axis titles now; restore the full name so the
    # render path's shortening (for figures built elsewhere) is what this exercises.
    assert fig.layout.yaxis.title.text == short_axis_label(LONG)
    fig.update_yaxes(title_text=LONG)

    result = render_figure(fig, width=5000, height=5000)

    assert result == RenderedFigure(
        png=PNG_MAGIC + b"fake", backend="kaleido", reason="", width=MAX_IMAGE_WIDTH, height=MAX_IMAGE_HEIGHT
    )
    rendered, kwargs = fake_to_image.calls[0]
    assert (kwargs["width"], kwargs["height"], kwargs["format"]) == (MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT, "png")
    assert rendered.layout.yaxis.title.text == short_axis_label(LONG)
    assert len(rendered.layout.yaxis.title.text) < len(LONG)
    assert fig.layout.yaxis.title.text == LONG


@pytest.mark.unit
@_needs_typed_arrays
def test_render_figure_accepts_a_json_figure_dict_with_typed_arrays(frame, no_kaleido):
    """Test that a Dash-style figure dict (base64 typed arrays) renders and is not modified."""
    pytest.importorskip("matplotlib")
    fig_dict = json.loads(pio.to_json(_figure(frame, "scatter")))
    before = json.dumps(fig_dict, sort_keys=True)
    assert any("bdata" in str(trace.get("y")) for trace in fig_dict["data"])

    result = render_figure(fig_dict)

    assert result.backend == "matplotlib"
    assert result.png.startswith(PNG_MAGIC)
    assert json.dumps(fig_dict, sort_keys=True) == before


@pytest.mark.unit
@_needs_typed_arrays
def test_numeric_decodes_plotly_typed_array_spec():
    """Test that the base64 typed-array form decodes to the original values."""
    values = np.array([1.5, -2.0, 3.25])
    spec = json.loads(pio.to_json(go.Figure(go.Scatter(x=[0, 1, 2], y=values))))["data"][0]["y"]

    assert isinstance(spec, dict) and "bdata" in spec
    np.testing.assert_array_equal(render._numeric(spec), values)


@pytest.mark.unit
def test_numeric_turns_none_and_text_into_nan():
    """Test that missing and non-numeric entries become NaN."""
    np.testing.assert_array_equal(render._numeric([1, None, "x", "2.5"]), [1.0, np.nan, np.nan, 2.5])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("figure", "fragment"),
    [
        (lambda: go.Figure(go.Scatter3d(x=[1, 2], y=[1, 2], z=[1, 2])), "not scatter3d"),
        (lambda: go.Figure(go.Scatter(x=[0, 1], y=[0.4, 0.6], stackgroup="one")), "stacked area"),
        (lambda: go.Figure(go.Scatter(x=[0, 1], y=[1, 2], yaxis="y2")), "single-panel"),
        (lambda: go.Figure(go.Bar(x=[1, 2], y=["a", "b"], orientation="h")), "vertical charts only"),
        (lambda: go.Figure(go.Scatter(x=["a", "b"], y=["c", "d"])), "numeric values only"),
        (lambda: go.Figure(), "no data traces"),
    ],
)
def test_render_figure_reports_what_the_fallback_cannot_draw(no_kaleido, figure, fragment):
    """Test that unsupported figures give png=None and say why instead of a wrong drawing."""
    pytest.importorskip("matplotlib")

    result = render_figure(figure())

    assert result.png is None
    assert result.backend is None
    assert fragment in result.reason


def _mpl_axes():
    figure_mod = pytest.importorskip("matplotlib.figure")
    return figure_mod.Figure().add_subplot()


@pytest.mark.unit
@pytest.mark.parametrize("hidden", [False, "legendonly"])
def test_render_figure_fallback_skips_hidden_traces(no_kaleido, monkeypatch, hidden):
    """Test that a hidden trace is neither drawn nor able to block the fallback.

    Regression: every trace went to the drawer, so a hidden scatter3d made the whole figure
    "not scatter3d" and a hidden scatter's data was drawn although Plotly shows none of it.
    """
    pytest.importorskip("matplotlib")
    blocked = go.Figure([go.Scatter3d(x=[1], y=[1], z=[1], visible=hidden), go.Scatter(x=[0, 1], y=[1, 2])])
    assert render_figure(blocked).backend == "matplotlib"

    drawn: list[list[str]] = []
    real = render._draw_scatter

    def _spy(ax, fig, traces):
        drawn.append([t.name for t in traces])
        real(ax, fig, traces)

    monkeypatch.setattr(render, "_draw_scatter", _spy)
    shown = go.Scatter(x=[0, 1], y=[3, 4], name="shown")
    result = render_figure(go.Figure([go.Scatter(x=[0, 1], y=[1, 2], name="hidden", visible=hidden), shown]))
    assert result.backend == "matplotlib"
    assert drawn == [["shown"]]


@pytest.mark.unit
def test_render_figure_fallback_refuses_a_normalized_histogram(no_kaleido):
    """Test that histnorm is refused rather than drawn as raw counts under a probability axis title."""
    pytest.importorskip("matplotlib")
    result = render_figure(go.Figure(go.Histogram(x=[1, 2, 2, 3], histnorm="probability")))
    assert result.png is None
    assert "histnorm='probability'" in result.reason
    assert render_figure(go.Figure(go.Histogram(x=[1, 2, 2, 3]))).backend == "matplotlib"


@pytest.mark.unit
@pytest.mark.parametrize(("connectgaps", "n_points"), [(None, 3), (False, 3), (True, 2)])
def test_draw_scatter_keeps_a_gap_at_a_missing_point(connectgaps, n_points):
    """Test that a missing y breaks the line unless connectgaps (Plotly's default leaves the gap)."""
    ax = _mpl_axes()
    fig = go.Figure(go.Scatter(x=[0, 1, 2], y=[1, None, 3], mode="lines", connectgaps=connectgaps))
    render._draw_scatter(ax, fig, list(fig.data))
    (line,) = ax.lines
    assert len(line.get_ydata()) == n_points
    assert np.isnan(np.asarray(line.get_ydata(), dtype=float)).sum() == (1 if n_points == 3 else 0)


@pytest.mark.unit
def test_draw_bar_relative_mode_stacks_negative_bars_down_from_zero():
    """Test that relative bars keep separate positive and negative baselines, and stack mode does not."""
    traces = [go.Bar(x=["a"], y=[10]), go.Bar(x=["a"], y=[-3]), go.Bar(x=["a"], y=[2]), go.Bar(x=["a"], y=[-1])]
    ax = _mpl_axes()
    fig = go.Figure(traces, layout={"barmode": "relative"})
    render._draw_bar(ax, fig, list(fig.data))
    spans = [(p.get_y(), p.get_y() + p.get_height()) for p in ax.patches]
    assert spans == [(0, 10), (0, -3), (10, 12), (-3, -4)]

    ax = _mpl_axes()
    fig = go.Figure(traces, layout={"barmode": "stack"})
    render._draw_bar(ax, fig, list(fig.data))
    assert [(p.get_y(), p.get_y() + p.get_height()) for p in ax.patches] == [(0, 10), (10, 7), (7, 9), (9, 8)]


@pytest.mark.unit
def test_rendered_figure_to_dict_leaves_out_the_png_bytes():
    """Test that to_dict is JSON-safe and reports the PNG size instead of its bytes."""
    as_dict = RenderedFigure(png=b"12345", backend="matplotlib", reason="r", width=900, height=520).to_dict()

    assert as_dict == {
        "image": True,
        "backend": "matplotlib",
        "reason": "r",
        "width": 900,
        "height": 520,
        "png_bytes": 5,
    }
    assert json.dumps(as_dict)


@pytest.mark.unit
def test_mpl_color_parses_plotly_colour_strings():
    """Test that hex, named, rgb() and rgba() colours convert and junk is refused."""
    pytest.importorskip("matplotlib")

    assert render._mpl_color("#1f77b4") == "#1f77b4"
    assert render._mpl_color("red") == "red"
    assert render._mpl_color("rgb(255, 0, 51)") == (1.0, 0.0, 0.2)
    assert render._mpl_color("rgba(0, 255, 0, 0.5)") == (0.0, 1.0, 0.0, 0.5)
    assert render._mpl_color("rgb(1, 2)") is None
    assert render._mpl_color("not-a-colour") is None
    assert render._mpl_color(None) is None


# --- render_image ----------------------------------------------------------------


@pytest.mark.unit
def test_render_image_without_kaleido_says_how_to_install_it(no_kaleido):
    """Test that a missing kaleido raises FigureExportUnavailable naming pip install kaleido."""
    with pytest.raises(FigureExportUnavailable, match="pip install kaleido") as excinfo:
        render_image(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])))

    assert isinstance(excinfo.value, RuntimeError)
    assert "HTML export works" in str(excinfo.value)


@pytest.mark.unit
def test_render_image_without_chrome_points_at_plotly_get_chrome(fake_to_image):
    """Test that plotly's Chrome-missing error becomes an actionable FigureExportUnavailable."""
    fake_to_image.result = RuntimeError(PLOTLY_CHROME_MSG)

    with pytest.raises(FigureExportUnavailable, match="plotly_get_chrome") as excinfo:
        render_image(go.Figure(), "svg")

    assert str(excinfo.value).startswith("SVG export needs Google Chrome")
    assert "HTML export works" in str(excinfo.value)


@pytest.mark.unit
def test_render_image_names_a_chrome_that_failed_to_start(fake_to_image):
    """Test that choreographer's BrowserFailedError is reported with its own text."""

    class BrowserFailedError(RuntimeError):
        pass

    fake_to_image.result = BrowserFailedError("The browser seemed to close immediately.\nmore detail")

    with pytest.raises(FigureExportUnavailable, match="failed to start") as excinfo:
        render_image(go.Figure())

    assert "BrowserFailedError: The browser seemed to close immediately." in str(excinfo.value)
    assert "more detail" not in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize(("plotly_version", "upgrade"), [("6.3.0", '"kaleido>=1"'), ("5.24.1", '"plotly>=6.1"')])
def test_render_image_with_old_kaleido_says_to_upgrade(fake_to_image, monkeypatch, plotly_version, upgrade):
    """Test that plotly's 'needs kaleido' error names the upgrade the installed plotly needs."""
    # The installed plotly decides the instruction, so the test states which one it simulates.
    versions = {"plotly": plotly_version, "kaleido": "0.2.1"}
    monkeypatch.setattr(figure_export, "_dist_version", versions.__getitem__)
    fake_to_image.result = RuntimeError(PLOTLY_KALEIDO_REQUIRED_MSG)

    with pytest.raises(FigureExportUnavailable, match=re.escape(f"pip install --upgrade {upgrade}")):
        render_image(go.Figure())


@pytest.mark.unit
@pytest.mark.parametrize("error", [RuntimeError("plotly.js exploded"), ValueError("bad figure")])
def test_render_image_lets_other_errors_through(fake_to_image, error):
    """Test that errors that are not a kaleido setup problem propagate unchanged."""
    fake_to_image.result = error

    with pytest.raises(type(error), match=str(error)) as excinfo:
        render_image(go.Figure())

    assert not isinstance(excinfo.value, FigureExportUnavailable)


@pytest.mark.unit
def test_render_image_normalizes_the_format_and_passes_the_size(fake_to_image):
    """Test that '.SVG' is accepted as svg and width/height/scale reach plotly."""
    render_image(go.Figure(), ".SVG", width=640, height=480, scale=2)

    _, kwargs = fake_to_image.calls[0]
    assert kwargs == {"format": "svg", "width": 640, "height": 480, "scale": 2}


class ChromeNotFoundError(RuntimeError):
    """Stand-in for choreographer's error of the same name (matched by class name)."""


class BrowserClosedError(RuntimeError):
    """Stand-in for choreographer's error of the same name (matched by class name)."""


@pytest.mark.unit
def test_render_image_raises_the_class_the_viewer_export_callbacks_catch(no_kaleido):
    """Test that render_image raises figure_export.FigureExportUnavailable, the class the viewer's handlers catch.

    Regression: render.py defined its own FigureExportUnavailable, so a handler written as
    ``except figure_export.FigureExportUnavailable`` let render_image's error through.
    """
    with pytest.raises(figure_export.FigureExportUnavailable):
        render_image(go.Figure())


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(PLOTLY_CHROME_MSG),
        RuntimeError("Kaleido requires Google Chrome to be installed."),
        ChromeNotFoundError("No browser found"),
        BrowserClosedError("The browser closed while rendering."),
        RuntimeError(PLOTLY_KALEIDO_REQUIRED_MSG),
    ],
    ids=["plotly-chrome-msg", "short-chrome-msg", "chrome-not-found", "browser-closed", "old-kaleido"],
)
def test_render_image_and_the_viewer_file_export_report_one_message(fake_to_image, monkeypatch, tmp_path, error):
    """Test that the assistant's renderer and the viewer's file export classify a kaleido failure alike.

    Regression: each module had its own classifier, and they disagreed: a Chrome-missing message
    without ``plotly_get_chrome`` and a Chrome that closed while rendering escaped
    export_figure_image as a bare RuntimeError while render_image reported them.
    """
    fake_to_image.result = error

    def _write_image(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(go.Figure, "write_image", _write_image)

    with pytest.raises(figure_export.FigureExportUnavailable) as from_render:
        render_image(go.Figure(), "png")
    with pytest.raises(figure_export.FigureExportUnavailable) as from_export:
        figure_export.export_figure_image(go.Figure(), tmp_path, "img", fmt="png")

    assert str(from_render.value) == str(from_export.value)
    assert "HTML export works" in str(from_render.value)


@pytest.mark.unit
def test_render_image_rejects_unknown_formats():
    """Test that formats other than png/svg raise a ValueError naming the valid ones."""
    with pytest.raises(ValueError, match="'png' or 'svg'"):
        render_image(go.Figure(), "jpg")


# --- render_html -----------------------------------------------------------------


@pytest.mark.unit
def test_render_html_inline_embeds_plotly_js():
    """Test that the default HTML loads no script from the CDN and still draws the figure."""
    html = render_html(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])))

    assert 'src="https://cdn.plot.ly' not in html
    assert "Plotly.newPlot" in html
    assert len(html) > 1_000_000  # plotly.js itself is inside


@pytest.mark.unit
def test_render_html_cdn_links_plotly_js_and_accepts_a_dict():
    """Test that plotlyjs='cdn' writes a small file linking cdn.plot.ly, from a figure dict."""
    html = render_html(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])).to_dict(), plotlyjs="cdn")

    assert 'src="https://cdn.plot.ly' in html
    assert len(html) < 100_000


@pytest.mark.unit
def test_render_html_rejects_an_unknown_plotlyjs_mode():
    """Test that plotlyjs must be inline or cdn."""
    with pytest.raises(ValueError, match="'inline'"):
        render_html(go.Figure(), plotlyjs="directory")


@pytest.mark.unit
def test_module_docstring_names_the_export_path_the_viewer_uses():
    """Test that the docstring names the figure_export functions the viewer's export buttons call."""
    from pathlib import Path

    import bfs2

    source = (Path(bfs2.__file__).parent / "ui" / "dashboard" / "export_callbacks.py").read_text(encoding="utf-8")
    imported = source.split("from bfs2.analytics.figure_export import (", 1)[1].split(")", 1)[0]
    assert "export_figure_image" in imported and "export_figure_html" in imported
    assert "render_image" not in source and "render_html" not in source
    doc = " ".join((render.__doc__ or "").split())
    assert "export buttons do not come through here" in doc
    for name in ("export_figure_image", "export_figure_html", "require_kaleido", "unavailable_message"):
        assert f":func:`~bfs2.analytics.figure_export.{name}`" in doc


# --- figure_summary --------------------------------------------------------------


@pytest.mark.unit
def test_figure_summary_groups_match_pandas(frame):
    """Test that per-class n, missing, median and quartiles equal a pandas groupby, largest first."""
    summary = figure_summary(frame, ChartSpec(chart_type="box", y=LONG, color_by="predicted_class"))

    assert (summary.value_column, summary.group_column, summary.rows) == (LONG, "predicted_class", 60)
    assert [g.group for g in summary.groups] == ["interphase", "mitotic", "(missing)"]
    grouped = frame.groupby(frame["predicted_class"].fillna("(missing)"))[LONG]
    for g in summary.groups:
        values = grouped.get_group(g.group)
        assert g.n == len(values)
        assert g.n_missing == int(values.isna().sum())
        assert g.median == pytest.approx(values.median())
        assert g.p25 == pytest.approx(values.quantile(0.25))
        assert g.p75 == pytest.approx(values.quantile(0.75))
    assert [g.n_missing for g in summary.groups] == [1, 1, 0]
    assert summary.axes == ()


@pytest.mark.unit
def test_figure_summary_scatter_reports_axis_ranges(frame):
    """Test that a scatter summary gives min/median/max of x and every y column, matching pandas."""
    summary = figure_summary(
        frame, ChartSpec(chart_type="scatter", x="timepoint", y=LONG, color_by="(none)", y_extra=("track_id",))
    )

    assert [(a.axis, a.column) for a in summary.axes] == [("x", "timepoint"), ("y", LONG), ("y", "track_id")]
    volume = summary.axes[1]
    assert volume.n == int(frame[LONG].notna().sum())
    assert (volume.min, volume.median, volume.max) == pytest.approx(
        (frame[LONG].min(), frame[LONG].median(), frame[LONG].max())
    )
    assert summary.group_column is None
    assert [(g.group, g.n) for g in summary.groups] == [("all", 60)]


@pytest.mark.unit
def test_figure_summary_caps_groups_and_says_so(frame):
    """Test that only max_groups groups are listed while groups_total and to_dict report the rest."""
    summary = figure_summary(frame, ChartSpec(chart_type="box", y=LONG, color_by="track_id"), max_groups=2)

    assert len(summary.groups) == 2
    assert summary.groups_total == 6
    as_dict = summary.to_dict()
    assert as_dict["groups_truncated"] is True
    assert json.dumps(as_dict)


@pytest.mark.unit
def test_figure_summary_stacked_area_uses_fraction_by_category():
    """Test that a class-proportion frame is summarized as fraction per category."""
    proportions = pd.DataFrame({"x": [0, 0, 1, 1], "category": ["a", "b", "a", "b"], "fraction": [0.2, 0.8, 0.4, 0.6]})

    summary = figure_summary(proportions, ChartSpec(chart_type="stacked_area", x="timepoint", y=""))

    assert (summary.value_column, summary.group_column) == ("fraction", "category")
    assert {g.group: g.median for g in summary.groups} == pytest.approx({"a": 0.3, "b": 0.7})


@pytest.mark.unit
def test_figure_summary_handles_an_unknown_y_and_an_empty_frame(frame):
    """Test that a Y missing from the frame or an empty frame yields no groups, not an error."""
    unknown = figure_summary(frame, ChartSpec(chart_type="histogram", y="no_such_column"))
    empty = figure_summary(frame.iloc[0:0], ChartSpec(chart_type="scatter", x="timepoint", y=LONG))

    assert unknown.value_column is None and unknown.groups == ()
    assert empty.rows == 0 and empty.groups == ()
    assert [(a.column, a.n, a.min) for a in empty.axes] == [("timepoint", 0, None), (LONG, 0, None)]


# --- real kaleido ------------------------------------------------------------------


@pytest.mark.integration
def test_render_figure_with_real_kaleido_returns_a_png(frame):
    """Test a real kaleido render; skipped without kaleido or without a Chrome it can start."""
    pytest.importorskip("kaleido")

    result = render_figure(_figure(frame, "box"), width=640, height=400)

    if result.backend != "kaleido":
        pytest.skip(f"kaleido cannot render here: {result.reason}")
    assert result.png.startswith(PNG_MAGIC)
    assert _png_size(result.png) == (640, 400)
