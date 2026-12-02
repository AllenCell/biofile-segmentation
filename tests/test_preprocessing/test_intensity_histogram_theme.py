"""Theme-aware intensity histogram figures: readable on the light and dark app themes, unchanged by default."""

from __future__ import annotations

import io

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from bfs2.preprocessing import intensity_analysis as ia  # noqa: E402

THEMES = ("light", "dark")
MIN_TEXT_CONTRAST = 4.5
MIN_MARK_CONTRAST = 3.0

# Line colours the builders have always drawn, in draw order.
LEGACY_LINE_COLORS = {
    "intensity": ["orange", "red", "darkred", "green", "blue"],
    "output": ["purple", "blue", "orange", "red", "green", "darkgreen"],
    "float": ["purple", "blue", "orange", "darkorange", "red", "green", "darkgreen"],
}


def _luminance(color) -> float:
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(a, b) -> float:
    """WCAG 2.x contrast ratio between two colours."""
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _uint16_stats() -> dict:
    centers = np.linspace(0, 6000, 60)
    counts = (1000 * np.exp(-centers / 1500) + 5).astype(int)
    return {
        "channel": 0,
        "histogram": {"counts": counts.tolist(), "bin_centers": centers.tolist()},
        "overall": {"min": 0, "max": 6000, "p99_max": 3000, "p99.9_max": 4000},
        "recommendations": {"recommended": 6000},
    }


def _float_stats() -> dict:
    rng = np.random.default_rng(0)
    return ia.compute_float_stats(rng.gamma(2.0, 0.1, size=(4, 64, 64)).astype(np.float32))


def _build(kind: str, **kwargs):
    """Return ``(fig, ax)`` from the builder named ``kind``."""
    if kind == "intensity":
        fig = ia.create_intensity_histogram_figure(_uint16_stats(), 4000, "Ch", **kwargs)
    elif kind == "output":
        fig, _ = ia.create_output_histogram_figure(_uint16_stats(), 100, 5000, "Ch", **kwargs)
    else:
        fig, _ = ia.create_float_histogram_figure(_float_stats(), 0.05, 1.2, "Ch", **kwargs)
    return fig, fig.axes[0]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.unit
@pytest.mark.parametrize("theme", THEMES)
def test_theme_text_colors_meet_wcag_aa_on_their_page_background(theme):
    """The published text colour is readable against the page background it is drawn on."""
    assert contrast_ratio(ia.THEME_TEXT[theme], ia.THEME_BACKGROUND[theme]) >= MIN_TEXT_CONTRAST


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
@pytest.mark.parametrize("theme", THEMES)
def test_histogram_figure_text_is_readable_on_the_page_background(kind, theme):
    """Title, axis labels, ticks and legend text keep AA contrast against the theme's page background."""
    fig, ax = _build(kind, theme=theme)
    background = fig.get_facecolor()[:3]

    colors = {
        "title": ax.title.get_color(),
        "xlabel": ax.xaxis.label.get_color(),
        "ylabel": ax.yaxis.label.get_color(),
        "xticks": ax.xaxis.get_tick_params(which="major")["labelcolor"],
        "yticks": ax.yaxis.get_tick_params(which="major")["labelcolor"],
    }
    colors.update({f"legend[{i}]": t.get_color() for i, t in enumerate(ax.get_legend().get_texts())})

    for name, color in colors.items():
        assert contrast_ratio(color, background) >= MIN_TEXT_CONTRAST, f"{name}={color} on {background}"


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
@pytest.mark.parametrize("theme", THEMES)
def test_histogram_figure_is_filled_with_the_page_background(kind, theme):
    """The figure and axes are opaque in the page colour, so they blend in and stay legible if the theme flips."""
    fig, ax = _build(kind, theme=theme)
    background = to_rgb(ia.THEME_BACKGROUND[theme])

    assert fig.get_facecolor() == background + (1.0,)
    assert ax.get_facecolor() == background + (1.0,)


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
def test_dark_theme_marker_colors_stay_visible_on_the_dark_page(kind):
    """Lines and bars use colours with at least 3:1 contrast against the dark background."""
    fig, ax = _build(kind, theme="dark")
    background = ia.THEME_BACKGROUND["dark"]

    drawn = [line.get_color() for line in ax.lines] + [bar.get_facecolor()[:3] for bar in ax.patches]
    assert drawn
    for color in drawn:
        assert contrast_ratio(color, background) >= MIN_MARK_CONTRAST, f"{color} on {background}"


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
def test_light_theme_keeps_the_legacy_marker_colors(kind):
    """Only the dark theme recolours the markers; the light theme keeps today's series colours."""
    fig, ax = _build(kind, theme="light")

    assert [line.get_color() for line in ax.lines] == LEGACY_LINE_COLORS[kind]


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
def test_theme_none_reproduces_the_legacy_figure(kind):
    """``theme=None`` draws exactly what the builders drew before the keyword existed."""
    fig, ax = _build(kind, theme=None)

    assert fig.get_facecolor() == to_rgb(rcParams["figure.facecolor"]) + (1.0,)
    assert ax.get_facecolor() == to_rgb(rcParams["axes.facecolor"]) + (1.0,)
    assert ax.title.get_color() == rcParams["text.color"]
    assert ax.xaxis.get_major_ticks()[0].label1.get_color() == rcParams["xtick.color"]
    assert [line.get_color() for line in ax.lines] == LEGACY_LINE_COLORS[kind]
    assert not ax.xaxis.get_gridlines()[0].get_visible()

    default_fig, _ = _build(kind)
    buffers = []
    for candidate in (fig, default_fig):
        buffer = io.BytesIO()
        candidate.savefig(buffer, format="png", dpi=60)
        buffers.append(buffer.getvalue())
    assert buffers[0] == buffers[1]


@pytest.mark.unit
@pytest.mark.parametrize("theme", THEMES)
def test_empty_histogram_message_is_themed(theme):
    """The 'no data' placeholder also takes the theme's text colour."""
    fig = ia.create_intensity_histogram_figure({"error": "boom"}, theme=theme)
    _, pixel_stats = ia.create_float_histogram_figure({}, theme=theme)
    ax = fig.axes[0]

    assert pixel_stats == {}
    assert contrast_ratio(ax.texts[0].get_color(), fig.get_facecolor()[:3]) >= MIN_TEXT_CONTRAST
    assert fig.get_facecolor()[:3] == to_rgb(ia.THEME_BACKGROUND[theme])


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["intensity", "output", "float"])
def test_unknown_theme_raises_naming_the_valid_ones(kind):
    """A theme other than light/dark is an error, not a silent fall-through to the legacy look."""
    with pytest.raises(ValueError, match="light, dark"):
        _build(kind, theme="sepia")
