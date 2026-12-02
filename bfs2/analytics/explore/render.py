"""Render Plotly figures to PNG/SVG images and self-contained HTML.

The Data Viewer's PNG/SVG/HTML export buttons do not come through here: they
write files with :func:`~bfs2.analytics.figure_export.export_figure_image` and
:func:`~bfs2.analytics.figure_export.export_figure_html`.
:mod:`bfs2.analytics.figure_export` is the one source of the kaleido and Chrome
checks (:func:`~bfs2.analytics.figure_export.require_kaleido`,
:func:`~bfs2.analytics.figure_export.unavailable_message`) and of
:class:`~bfs2.analytics.figure_export.FigureExportUnavailable`, which this
module reuses, so both paths fail with one exception and one message.

This module returns images in memory:

* :func:`render_image` produces the exact Plotly look as PNG/SVG bytes through
  kaleido and raises ``FigureExportUnavailable`` with an actionable message when
  it cannot (kaleido missing or too old, Chrome missing or not starting).
  :func:`render_html` returns a complete HTML document that embeds plotly.js by
  default, so it opens offline and prints from any browser.
* **The assistant** (an image returned by an MCP tool). :func:`render_figure`
  clamps the size to what a model should be sent, shortens long axis titles,
  and never raises for a missing backend: it tries kaleido, then a simplified
  matplotlib drawing of the same traces, and otherwise returns no image plus
  the reason, so the tool can still return the numbers from
  :func:`figure_summary`.

Nothing here downloads Chrome. kaleido 1.x needs a Chrome install, and this
module only tells the user how to get one.

plotly, kaleido and matplotlib are imported lazily. matplotlib is drawn through
its object-oriented API (``Figure`` + ``FigureCanvasAgg``), never ``pyplot``, so
rendering on an MCP worker thread does not touch global backend state.
"""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

# NumPy and pandas, not get_array_module(): matplotlib and the summary
# statistics need host arrays.
import numpy as np
import pandas as pd

from bfs2.analytics.figure_export import FigureExportUnavailable, require_kaleido, unavailable_message
from bfs2.analytics.track_plots import _normalize_color_by, short_axis_label

if TYPE_CHECKING:
    from bfs2.analytics.track_plots import ChartSpec

__all__ = [
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "MAX_IMAGE_HEIGHT",
    "MAX_IMAGE_WIDTH",
    "MAX_SUMMARY_GROUPS",
    "MIN_IMAGE_SIDE",
    "AxisRange",
    "FigureSummary",
    "GroupStats",
    "RenderedFigure",
    "clamp_image_size",
    "figure_summary",
    "render_figure",
    "render_html",
    "render_image",
]

# 900x520 is about 625 image tokens; 1200x800 (about 1300) is the most a chart
# needs to stay legible, so larger requests are clamped rather than sent.
DEFAULT_IMAGE_WIDTH = 900
DEFAULT_IMAGE_HEIGHT = 520
MAX_IMAGE_WIDTH = 1200
MAX_IMAGE_HEIGHT = 800
MIN_IMAGE_SIDE = 200

# Groups listed by figure_summary (largest first); groups_total gives the rest.
MAX_SUMMARY_GROUPS = 20

_IMAGE_FORMATS = ("png", "svg")
_MAX_LEGEND_ENTRIES = 20
_MISSING_LABEL = "(missing)"
_UNMAPPED_COLOR = "#9aa0a8"


@dataclass(frozen=True)
class RenderedFigure:
    """A PNG rendered for a model, or the reason there is none.

    ``backend`` is ``"kaleido"`` (the Data Viewer's own look), ``"matplotlib"``
    (a simplified drawing of the same traces, without annotations or shapes) or
    ``None`` when no image could be made. ``reason`` is empty for a kaleido
    render and otherwise says why kaleido was not used, in words a user can act
    on. ``width``/``height`` are the clamped pixel size that was requested.
    """

    png: bytes | None
    backend: Literal["kaleido", "matplotlib"] | None
    reason: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe description for a tool result (the PNG bytes are left out)."""
        return {
            "image": self.png is not None,
            "backend": self.backend,
            "reason": self.reason,
            "width": self.width,
            "height": self.height,
            "png_bytes": len(self.png) if self.png is not None else 0,
        }


@dataclass(frozen=True)
class GroupStats:
    """The plotted value in one group: ``n`` rows, ``n_missing`` of them without a numeric value."""

    group: str
    n: int
    n_missing: int
    median: float | None
    p25: float | None
    p75: float | None


@dataclass(frozen=True)
class AxisRange:
    """Range of one plotted column: ``n`` numeric values and their min, median and max."""

    axis: str
    column: str
    n: int
    min: float | None
    median: float | None
    max: float | None


@dataclass(frozen=True)
class FigureSummary:
    """The numbers behind a chart, returned next to (or instead of) its image."""

    chart_type: str
    rows: int
    value_column: str | None
    group_column: str | None
    groups: tuple[GroupStats, ...]
    groups_total: int
    axes: tuple[AxisRange, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; ``groups_truncated`` says whether groups were left out."""
        return {
            "chart_type": self.chart_type,
            "rows": self.rows,
            "value_column": self.value_column,
            "group_column": self.group_column,
            "groups": [asdict(g) for g in self.groups],
            "groups_total": self.groups_total,
            "groups_truncated": self.groups_total > len(self.groups),
            "axes": [asdict(a) for a in self.axes],
        }


# --- sizes --------------------------------------------------------------------


def clamp_image_size(width: int, height: int) -> tuple[int, int]:
    """Clamp a requested size to at least ``MIN_IMAGE_SIDE`` and at most ``MAX_IMAGE_WIDTH`` x ``MAX_IMAGE_HEIGHT``."""
    return (
        min(max(int(width), MIN_IMAGE_SIDE), MAX_IMAGE_WIDTH),
        min(max(int(height), MIN_IMAGE_SIDE), MAX_IMAGE_HEIGHT),
    )


# --- exports: kaleido or an actionable error -----------------------------------


def _as_figure(fig: Any, *, copy: bool) -> Any:
    """A Plotly Figure for a Figure or figure dict; ``copy`` guarantees the caller's object is untouched."""
    import plotly.graph_objects as go

    if isinstance(fig, go.Figure) and not copy:
        return fig
    return go.Figure(fig)


def render_image(
    fig: Any,
    fmt: str = "png",
    *,
    width: int | None = None,
    height: int | None = None,
    scale: float | None = None,
) -> bytes:
    """Render ``fig`` (a Plotly Figure or figure dict) to PNG or SVG bytes with kaleido.

    ``width``/``height`` default to the figure's layout size, then plotly's
    default. Raises :class:`~bfs2.analytics.figure_export.FigureExportUnavailable`
    (the class the Data Viewer's export callbacks catch) when kaleido is not
    installed, is too old for the installed plotly, or cannot find or start
    Chrome; the message says how to fix it and that HTML export still works.
    Any other error (an invalid figure, a plotly.js error) propagates. Never
    downloads Chrome.
    """
    image_format = fmt.lower().lstrip(".")
    if image_format not in _IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format {fmt!r}. Use 'png' or 'svg', or render_html for HTML.")
    require_kaleido(image_format.upper())
    import plotly.io as pio

    try:
        image: bytes = pio.to_image(fig, format=image_format, width=width, height=height, scale=scale)
    except (RuntimeError, ValueError) as exc:
        message = unavailable_message(exc, image_format.upper())
        if message is None:
            raise
        raise FigureExportUnavailable(message) from exc
    return image


def render_html(fig: Any, *, plotlyjs: Literal["inline", "cdn"] = "inline") -> str:
    """Render ``fig`` (a Plotly Figure or figure dict) to a complete HTML document.

    ``"inline"`` (the default) embeds plotly.js (about 4.8 MB), so the file
    opens offline and prints from any browser. ``"cdn"`` loads plotly.js from
    cdn.plot.ly instead: a small file that renders blank without internet.
    """
    if plotlyjs not in ("inline", "cdn"):
        raise ValueError(f"plotlyjs must be 'inline' (offline-safe) or 'cdn', not {plotlyjs!r}.")
    include: bool | str = True if plotlyjs == "inline" else "cdn"
    html: str = _as_figure(fig, copy=False).to_html(include_plotlyjs=include, full_html=True)
    return html


# --- the assistant's image: kaleido, then matplotlib, else a reason -------------


def _shorten_axis_titles(fig: Any) -> None:
    """Shorten every 2-D axis title in place, so a long column name is not clipped."""

    def _shorten(axis: Any) -> None:
        if axis.title.text:
            axis.title.text = short_axis_label(str(axis.title.text))

    fig.for_each_xaxis(_shorten)
    fig.for_each_yaxis(_shorten)


def render_figure(
    fig: Any,
    *,
    width: int = DEFAULT_IMAGE_WIDTH,
    height: int = DEFAULT_IMAGE_HEIGHT,
) -> RenderedFigure:
    """Render ``fig`` to a PNG sized for a model, falling back when kaleido cannot run.

    The size is clamped with :func:`clamp_image_size` and long axis titles are
    shortened with :func:`~bfs2.analytics.track_plots.short_axis_label`; the
    caller's figure is not modified. kaleido is tried first. When it is
    unavailable, scatter, line, histogram, box, violin and bar charts are drawn
    with matplotlib from the same traces (simplified: no annotations or shapes).
    When neither works the result has ``png=None`` and a ``reason``; this never
    raises for a missing backend.
    """
    w, h = clamp_image_size(width, height)
    figure = _as_figure(fig, copy=True)
    _shorten_axis_titles(figure)
    try:
        png = render_image(figure, "png", width=w, height=h, scale=1)
    except FigureExportUnavailable as exc:
        kaleido_reason = str(exc)
    else:
        return RenderedFigure(png=png, backend="kaleido", reason="", width=w, height=h)
    try:
        png = _render_with_matplotlib(figure, w, h)
    except _FallbackUnavailable as exc:
        reason = f"{kaleido_reason} The matplotlib fallback could not draw it either: {exc}"
        return RenderedFigure(png=None, backend=None, reason=reason, width=w, height=h)
    reason = f"{kaleido_reason} Drawn with the simplified matplotlib fallback instead (no annotations or shapes)."
    return RenderedFigure(png=png, backend="matplotlib", reason=reason, width=w, height=h)


class _FallbackUnavailable(Exception):
    """The matplotlib fallback cannot draw this figure; the message says why."""


_SCATTER_TYPES = frozenset({"scatter", "scattergl"})
_DISTRIBUTION_TYPES = frozenset({"box", "violin"})

_RGB_RE = re.compile(r"rgba?\(([^)]*)\)", re.IGNORECASE)


def _as_array(values: Any) -> np.ndarray:
    """A 1-D array of a trace's data: a list, an ndarray, or plotly's base64 typed-array dict."""
    if values is None:
        return np.empty(0, dtype=object)
    if isinstance(values, dict) and "bdata" in values and "dtype" in values:
        # Figures that went through JSON (Dash) carry numeric arrays this way.
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=np.dtype(values["dtype"])).ravel()
    return np.asarray(values).ravel()


def _numeric(values: Any) -> np.ndarray:
    """Trace data as float64, with NaN for anything that is not a number."""
    arr = _as_array(values)
    if arr.dtype.kind in "biuf":
        return arr.astype(float)
    return pd.to_numeric(pd.Series(arr, dtype=object), errors="coerce").to_numpy(dtype=float)


def _is_missing(value: Any) -> bool:
    return value is None or value is pd.NA or value is pd.NaT or (isinstance(value, float) and value != value)


def _label_of(value: Any) -> str:
    """Text for a category value: ``(missing)`` for null, ``3`` rather than ``3.0``."""
    if _is_missing(value):
        return _MISSING_LABEL
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _labels(values: Any) -> list[str]:
    return [_label_of(v) for v in _as_array(values).tolist()]


def _require_numeric(values: Any, numbers: np.ndarray, what: str) -> None:
    """Refuse data that has values but no numeric ones (drawing them would show an empty chart)."""
    if np.isnan(numbers).all() and any(not _is_missing(v) for v in _as_array(values).tolist()):
        raise _FallbackUnavailable(f"it draws {what} of numeric values only.")


def _mpl_color(value: Any) -> Any:
    """A matplotlib colour for a Plotly colour string, or ``None`` (use the default cycle)."""
    if not isinstance(value, str):
        return None
    match = _RGB_RE.fullmatch(value.strip())
    if match:
        try:
            parts = [float(p) for p in match.group(1).split(",")]
        except ValueError:
            return None
        if len(parts) not in (3, 4):
            return None
        rgb = tuple(min(max(c / 255.0, 0.0), 1.0) for c in parts[:3])
        return (*rgb, min(max(parts[3], 0.0), 1.0)) if len(parts) == 4 else rgb
    from matplotlib.colors import is_color_like

    return value if is_color_like(value) else None


def _trace_color(trace: Any) -> Any:
    """The single colour of a trace (marker, then line), or ``None``."""
    for part in ("marker", "line"):
        color = _mpl_color(getattr(getattr(trace, part, None), "color", None))
        if color is not None:
            return color
    return None


class _LegendLabels:
    """Matplotlib labels that give each named trace one legend entry, up to a cap."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def label(self, trace: Any) -> str:
        name = str(trace.name) if trace.name else ""
        if not name or trace.showlegend is False or name in self._seen or len(self._seen) >= _MAX_LEGEND_ENTRIES:
            return "_nolegend_"
        self._seen.add(name)
        return name


def _set_category_ticks(ax: Any, labels: list[str]) -> None:
    ax.set_xticks(range(len(labels)), labels)
    if len(labels) > 8 or any(len(label) > 10 for label in labels):
        ax.tick_params(axis="x", labelrotation=45)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")


def _marker_style(trace: Any, keep: np.ndarray, fallback: Any) -> dict[str, Any]:
    """``ax.scatter`` colour keywords for a trace: per-point colours, a numeric colour scale, or one colour."""
    single: dict[str, Any] = {"color": fallback} if fallback is not None else {}
    color = getattr(getattr(trace, "marker", None), "color", None)
    if color is None or isinstance(color, str) or not keep.any():
        return single
    arr = _as_array(color)
    if len(arr) != len(keep):
        return single
    arr = arr[keep]
    numbers = _numeric(arr)
    if not np.isnan(numbers).any():
        return {"c": numbers, "cmap": "viridis"}
    return {"color": [_mpl_color(c) or _UNMAPPED_COLOR for c in arr.tolist()]}


def _marker_area(trace: Any) -> float:
    """Matplotlib marker area (pt^2) for a Plotly marker diameter in px (at 100 dpi, 1 px = 0.72 pt)."""
    size = getattr(getattr(trace, "marker", None), "size", None)
    diameter = float(size) if isinstance(size, int | float) else 6.0
    return (diameter * 0.72) ** 2


def _draw_scatter(ax: Any, fig: Any, traces: list[Any]) -> None:
    legend = _LegendLabels()
    for trace in traces:
        y = _numeric(trace.y)
        x = _numeric(trace.x) if trace.x is not None else np.arange(len(y), dtype=float)
        if len(x) != len(y):
            raise _FallbackUnavailable("a trace has x and y of different lengths.")
        _require_numeric(trace.y, y, "scatter and line charts")
        if trace.x is not None:
            _require_numeric(trace.x, x, "scatter and line charts")
        keep = ~(np.isnan(x) | np.isnan(y))
        # Plotly's default mode: lines+markers below 20 points, lines above.
        mode = trace.mode or ("lines+markers" if len(y) < 20 else "lines")
        label = legend.label(trace)
        color = _trace_color(trace)
        alpha = trace.opacity if isinstance(trace.opacity, int | float) else None
        if "lines" in mode:
            line_color = _mpl_color(trace.line.color) or color
            # Plotly leaves a gap at a missing point unless connectgaps; matplotlib breaks a line at NaN.
            lx, ly = (x[keep], y[keep]) if trace.connectgaps else (x, y)
            (line,) = ax.plot(lx, ly, color=line_color, linewidth=1.2, alpha=alpha, label=label)
            label = "_nolegend_"
            color = color if color is not None else line.get_color()
        if "markers" in mode:
            style = _marker_style(trace, keep, color)
            points = ax.scatter(x[keep], y[keep], s=_marker_area(trace), alpha=alpha, label=label, **style)
            if "c" in style:
                ax.figure.colorbar(points, ax=ax)


def _category_order(fig: Any) -> list[str]:
    axis = fig.layout.xaxis
    if axis.categoryorder == "array" and axis.categoryarray is not None:
        return _labels(axis.categoryarray)
    return []


def _draw_distribution(ax: Any, fig: Any, traces: list[Any]) -> None:
    several = len(traces) > 1
    groups: list[tuple[str, str, np.ndarray, Any]] = []  # (category, tick label, values, colour)
    for trace in traces:
        values = _numeric(trace.y)
        _require_numeric(trace.y, values, "box and violin plots")
        color = _trace_color(trace)
        name = str(trace.name) if trace.name else ""
        categories = _as_array(trace.x)
        if len(categories) == 0:
            groups.append((name, name or "all", values, color))
            continue
        labels = np.array(_labels(categories), dtype=object)
        if len(labels) != len(values):
            raise _FallbackUnavailable("a trace has x and y of different lengths.")
        for category in dict.fromkeys(labels.tolist()):
            tick = category if not several or name in ("", category) else f"{category} | {name}"
            groups.append((category, tick, values[labels == category], color))
    order = _category_order(fig)
    if order:
        rank = {category: i for i, category in enumerate(order)}
        groups.sort(key=lambda g: rank.get(g[0], len(rank)))
    data = [g[2][~np.isnan(g[2])] for g in groups]
    drawn = [i for i, d in enumerate(data) if len(d)]
    if all(trace.type == "violin" for trace in traces):
        # A violin needs spread; a constant group is drawn as its points.
        spread = [i for i in drawn if np.unique(data[i]).size > 1]
        if spread:
            parts = ax.violinplot([data[i] for i in spread], positions=spread, showmedians=True)
            for body, i in zip(parts["bodies"], spread, strict=True):
                if groups[i][3] is not None:
                    body.set_facecolor(groups[i][3])
        for i in drawn:
            if i not in spread:
                ax.scatter([i] * len(data[i]), data[i], color=groups[i][3], s=12)
    elif drawn:
        boxes = ax.boxplot([data[i] for i in drawn], positions=drawn, widths=0.6, patch_artist=True)
        for patch, i in zip(boxes["boxes"], drawn, strict=True):
            patch.set_facecolor(groups[i][3] if groups[i][3] is not None else "#4c78a8")
            patch.set_alpha(0.7)
    _set_category_ticks(ax, [g[1] for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)


def _draw_histogram(ax: Any, fig: Any, traces: list[Any]) -> None:
    legend = _LegendLabels()
    data: list[np.ndarray] = []
    labels: list[str] = []
    colors: list[Any] = []
    for trace in traces:
        if trace.histnorm:
            raise _FallbackUnavailable(f"it draws histogram counts only, not histnorm={trace.histnorm!r}.")
        values = _numeric(trace.x)
        _require_numeric(trace.x, values, "histograms")
        data.append(values[~np.isnan(values)])
        labels.append(legend.label(trace))
        colors.append(_trace_color(trace))
    pooled = np.concatenate(data)
    if pooled.size == 0:
        return
    nbins = traces[0].nbinsx
    edges = np.histogram_bin_edges(pooled, bins=int(nbins) if nbins else "auto")
    color_kw: dict[str, Any] = {"color": colors} if all(c is not None for c in colors) else {}
    if fig.layout.barmode == "overlay":
        for values, label, color in zip(data, labels, colors, strict=True):
            ax.hist(values, bins=edges, alpha=0.5, label=label, color=color)
    else:
        stacked = fig.layout.barmode in ("stack", "relative")
        ax.hist(data, bins=edges, stacked=stacked, label=labels, **color_kw)


def _draw_bar(ax: Any, fig: Any, traces: list[Any]) -> None:
    legend = _LegendLabels()
    bars: list[tuple[list[str], np.ndarray, Any]] = []
    categories: dict[str, None] = {}
    for trace in traces:
        heights = _numeric(trace.y)
        _require_numeric(trace.y, heights, "bar charts")
        xs = _labels(trace.x) if trace.x is not None else [str(i) for i in range(len(heights))]
        if len(xs) != len(heights):
            raise _FallbackUnavailable("a trace has x and y of different lengths.")
        bars.append((xs, heights, trace))
        categories.update(dict.fromkeys(xs))
    names = list(categories)
    as_numbers = pd.to_numeric(pd.Series(names, dtype=object), errors="coerce")
    if not as_numbers.isna().any():
        # A numeric x (timepoints) sits on a linear axis in Plotly: keep that order.
        names = [name for _, name in sorted(zip(as_numbers.tolist(), names, strict=True))]
    index = {name: i for i, name in enumerate(names)}
    mode = fig.layout.barmode or "group"
    placed = [
        (np.array([index[x] for x in xs], dtype=int)[~np.isnan(heights)], heights[~np.isnan(heights)], trace)
        for xs, heights, trace in bars
    ]
    # Grouped bars share their category's slot with the other traces that have a
    # bar there, so a category drawn by one trace (colour == x) stays centred.
    sharing: dict[int, list[int]] = {}
    for i, (positions, _, _) in enumerate(placed):
        for position in positions.tolist():
            sharing.setdefault(position, []).append(i)
    bottoms = np.zeros(len(names))
    negative_bottoms = np.zeros(len(names))  # relative mode: negative bars stack down from zero
    for i, (positions, heights, trace) in enumerate(placed):
        style: dict[str, Any] = {"label": legend.label(trace)}
        color = _trace_color(trace)
        if color is not None:
            style["color"] = color
        if mode == "relative":
            below = heights < 0
            base = np.where(below, negative_bottoms[positions], bottoms[positions])
            ax.bar(positions, heights, 0.8, bottom=base, **style)
            np.add.at(bottoms, positions, np.where(below, 0.0, heights))
            np.add.at(negative_bottoms, positions, np.where(below, heights, 0.0))
        elif mode == "stack":
            ax.bar(positions, heights, 0.8, bottom=bottoms[positions], **style)
            np.add.at(bottoms, positions, heights)
        elif mode == "group":
            slots = [len(sharing[p]) for p in positions.tolist()]
            widths = np.array([0.8 / n for n in slots])
            ranks = np.array([sharing[p].index(i) for p in positions.tolist()])
            ax.bar(positions - 0.4 + widths * (ranks + 0.5), heights, widths, **style)
        else:
            ax.bar(positions, heights, 0.8, alpha=0.6, **style)
    _set_category_ticks(ax, names)


def _fallback_drawer(traces: list[Any]) -> Callable[[Any, Any, list[Any]], None]:
    """The matplotlib drawer for these traces, or :class:`_FallbackUnavailable` saying why there is none."""
    if not traces:
        raise _FallbackUnavailable("the figure has no data traces.")
    for trace in traces:
        if (getattr(trace, "xaxis", None) or "x") != "x" or (getattr(trace, "yaxis", None) or "y") != "y":
            raise _FallbackUnavailable(
                "it draws single-panel charts only, and this one has subplots or a second y axis."
            )
        if getattr(trace, "orientation", None) == "h":
            raise _FallbackUnavailable("it draws vertical charts only.")
        if getattr(trace, "stackgroup", None):
            raise _FallbackUnavailable("it does not draw stacked area charts.")
    types = {str(trace.type) for trace in traces}
    if types <= _SCATTER_TYPES:
        return _draw_scatter
    if types <= _DISTRIBUTION_TYPES:
        return _draw_distribution
    if types == {"histogram"}:
        return _draw_histogram
    if types == {"bar"}:
        return _draw_bar
    raise _FallbackUnavailable(
        f"it draws scatter, line, histogram, box, violin and bar charts, not {', '.join(sorted(types))}."
    )


def _decorate_axes(ax: Any, fig: Any) -> None:
    layout = fig.layout
    if layout.title.text:
        ax.set_title(str(layout.title.text))
    if layout.xaxis.title.text:
        ax.set_xlabel(str(layout.xaxis.title.text))
    if layout.yaxis.title.text:
        ax.set_ylabel(str(layout.yaxis.title.text))
    if layout.xaxis.type == "log":
        ax.set_xscale("log")
    if layout.yaxis.type == "log":
        ax.set_yscale("log")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        title = layout.legend.title.text
        ax.legend(title=short_axis_label(str(title)) if title else None, fontsize="small", title_fontsize="small")


def _render_with_matplotlib(fig: Any, width: int, height: int) -> bytes:
    """A simplified PNG of ``fig``'s traces, or :class:`_FallbackUnavailable` saying why not."""
    try:
        import matplotlib  # noqa: F401  (not a declared dependency: probe the package first)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise _FallbackUnavailable("matplotlib is not installed (`pip install matplotlib`).") from exc
    # Plotly draws no data for a hidden or legend-only trace, so neither does the fallback.
    traces = [trace for trace in fig.data if trace.visible not in (False, "legendonly")]
    draw = _fallback_drawer(traces)
    canvas_figure = Figure(figsize=(width / 100, height / 100), dpi=100, layout="constrained")
    ax = canvas_figure.add_subplot()
    draw(ax, fig, traces)
    _decorate_axes(ax, fig)
    buffer = io.BytesIO()
    FigureCanvasAgg(canvas_figure).print_png(buffer)
    return buffer.getvalue()


# --- numbers for the text half of a tool result --------------------------------

_POINT_CHARTS = frozenset({"scatter", "line", "line+markers", "trellis", "scatter3d"})


def _group_stats(label: str, values: pd.Series) -> GroupStats:
    clean = values.dropna()

    def _quantile(q: float) -> float | None:
        return float(clean.quantile(q)) if len(clean) else None

    return GroupStats(
        group=label,
        n=len(values),
        n_missing=len(values) - len(clean),
        median=_quantile(0.5),
        p25=_quantile(0.25),
        p75=_quantile(0.75),
    )


def _axis_range(df: pd.DataFrame, axis: str, column: str) -> AxisRange:
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return AxisRange(axis=axis, column=column, n=0, min=None, median=None, max=None)
    return AxisRange(
        axis=axis,
        column=column,
        n=len(values),
        min=float(values.min()),
        median=float(values.median()),
        max=float(values.max()),
    )


def figure_summary(df: pd.DataFrame, spec: ChartSpec, *, max_groups: int = MAX_SUMMARY_GROUPS) -> FigureSummary:
    """Return the numbers behind the chart ``spec`` draws from ``df``.

    Per group (the colour column, or ``category`` for ``stacked_area``; a single
    group ``all`` without one): rows, rows without a numeric value, and the
    median, p25 and p75 of the plotted value (``spec.y``; ``fraction`` for
    ``stacked_area``). Missing group values form the group ``(missing)``. The
    ``max_groups`` largest groups are kept and ``groups_total`` counts them all.
    Point charts (scatter, line, trellis, scatter3d) also get the n, min, median
    and max of each plotted column (x, then every y). Values are in the table's
    units: a binned axis is summarized unbinned and a time axis in frames.
    """
    if spec.chart_type == "stacked_area":
        value_column: str | None = "fraction"
        group_column: str | None = "category"
    else:
        value_column = spec.y
        group_column = _normalize_color_by(spec.color_by)
    if value_column not in df.columns:
        value_column = None
    if group_column not in df.columns or group_column == value_column:
        group_column = None

    stats: list[GroupStats] = []
    if value_column is not None and len(df):
        values = pd.to_numeric(df[value_column], errors="coerce")
        if group_column is None:
            stats = [_group_stats("all", values)]
        else:
            stats = [
                _group_stats(_label_of(key), part)
                for key, part in values.groupby(df[group_column], dropna=False, sort=False)
            ]
        stats.sort(key=lambda g: (-g.n, g.group))

    axes: tuple[AxisRange, ...] = ()
    if spec.chart_type in _POINT_CHARTS:
        plotted = dict.fromkeys([("x", spec.x), *(("y", c) for c in (spec.y, *spec.y_extra))])
        axes = tuple(_axis_range(df, axis, column) for axis, column in plotted if column and column in df.columns)

    return FigureSummary(
        chart_type=spec.chart_type,
        rows=len(df),
        value_column=value_column,
        group_column=group_column,
        groups=tuple(stats[:max_groups]),
        groups_total=len(stats),
        axes=axes,
    )
