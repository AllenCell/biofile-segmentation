"""Plotly figures for the Data Viewer's embedding panel (PCA / UMAP / PaCMAP / t-SNE).

Pure Plotly, no Dash, so every builder unit-tests directly. The panel callbacks
(``bfs2/ui/dashboard/embedding_panel.py``) own the data access and the caching.

Selection contract
    :func:`build_embedding_figure` returns ``(fig, slices)``. Each trace draws a
    contiguous run of :attr:`EmbeddingSlices.order`, so a lasso or box selection
    maps back to frame rows through ``curveNumber`` and ``pointIndex`` alone
    (:func:`selection_to_rows`). Keep ``slices`` server-side, keyed by the figure
    revision; nothing about the mapping depends on ``customdata`` reaching the
    browser event.

customdata contract
    Every selectable trace carries ``customdata`` as Python lists (never numpy:
    Dash 4.5 / plotly 7.1 drop numpy customdata from ``clickData`` and
    ``selectedData``). Each row is ``[track_id, timepoint, object_id]`` with
    ``None`` for a missing value, so ``customdata[0]`` / ``customdata[1]`` keep
    the track/timepoint positions that ``selection_to_track_ids`` and
    ``click_to_track_and_timepoint`` already read for the other charts. Entries
    past index 2, where a trace has them, are that trace's hover text.

Payload size
    The scene goes into per-point ``text`` only when a trace spans several
    scenes, and then as a compact label (:func:`compact_scene_labels`); a trace
    holding one scene writes it once into its hover template. Coordinates and
    numeric colours are float32 numpy (base64 in the JSON). A 117k-point plate
    map stays under 6 MB.

Column labels come from a ``label_fn`` parameter (identity by default) so the
feature-semantics module can supply short, readable names.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from bfs2.analytics.track_plots import _apply_theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

__all__ = [
    "KNOWN_FEATURE_CATEGORIES",
    "NONE_LABEL",
    "EmbeddingSlices",
    "build_category_contribution_figure",
    "build_embedding_figure",
    "build_loadings_figure",
    "build_scree_figure",
    "category_color_map",
    "category_contributions",
    "compact_scene_labels",
    "embedding_axis_titles",
    "selection_to_rows",
    "variance_caption",
]

# Key columns of an embedding frame (the store's merged-table names).
TRACK_COL = "track_id"
TIME_COL = "timepoint"
OBJECT_COL = "object_id"
SCENE_COL = "scene_key"

# Legend/hover label for a missing colour value (NaN class, NaN feature value).
NONE_LABEL = "(none)"
_NONE_COLOR = "#9aa0a8"
_FILTERED_OUT_COLOR = "#8b93a1"
_FILTERED_OUT_OPACITY = 0.15
_BASE_OPACITY = 0.75
# With a highlight active the rest of the map fades so the selection reads.
_FADED_OPACITY = 0.2
_HIGHLIGHT_OUTLINE = "#f5f7fa"
_NUMERIC_COLORSCALE = "Viridis"
_SURFACE = "#161a23"  # track_plots._PLOT_BG: the gap between stacked bar segments

_METHOD_LABELS = {"pca": "PC", "umap": "UMAP", "pacmap": "PaCMAP", "tsne": "t-SNE"}

# Fixed colour slots for the feature-taxonomy categories, so a category keeps its
# colour across the loadings and contribution figures and across feature sets.
KNOWN_FEATURE_CATEGORIES = (
    "Intensity",
    "Texture",
    "Zernike",
    "Size",
    "Shape",
    "Neighbors",
    "Granularity",
    "Radial",
    "Colocalization",
    "Embedding",
    "Motility",
    "Position",
)

Role = Literal["filtered_out", "group", "highlight"]


@dataclass(frozen=True)
class EmbeddingSlices:
    """Which frame rows each trace of an embedding figure draws.

    ``order`` holds frame row POSITIONS (``frame.iloc``), concatenated in trace
    order; trace ``i`` of ``fig.data`` draws ``order[bounds[i][0]:bounds[i][1]]``,
    so its point ``k`` is row ``order[bounds[i][0] + k]``. ``roles[i]`` is
    ``"filtered_out"`` (the grey layer, never mapped by a selection),
    ``"group"`` (one colour group) or ``"highlight"`` (the selected-track layer,
    which repeats rows already drawn by a group trace).
    """

    order: np.ndarray
    bounds: tuple[tuple[int, int], ...]
    roles: tuple[Role, ...]
    n_rows: int

    def rows_for_trace(self, curve: int) -> np.ndarray:
        """Frame row positions drawn by trace ``curve`` (empty when out of range)."""
        if not 0 <= curve < len(self.bounds):
            return np.empty(0, dtype=np.int64)
        start, stop = self.bounds[curve]
        return self.order[start:stop]


def selection_to_rows(selected_data: Mapping | None, slices: EmbeddingSlices | None) -> np.ndarray:
    """Map a Dash ``selectedData`` / ``clickData`` payload to sorted, unique frame rows.

    Uses each point's ``curveNumber`` and ``pointIndex`` (``pointNumber`` as a
    fallback) and ignores the grey filtered-out layer, points from a stale
    figure whose trace or index no longer exists, and malformed entries. Returns
    an empty int64 array for ``None`` / empty payloads.
    """
    empty = np.empty(0, dtype=np.int64)
    if not selected_data or slices is None:
        return empty
    points = selected_data.get("points") or []
    rows: list[int] = []
    for pt in points:
        if not isinstance(pt, Mapping):
            continue
        curve = pt.get("curveNumber")
        index = pt.get("pointIndex", pt.get("pointNumber"))
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (curve, index)):
            continue
        if not 0 <= curve < len(slices.bounds) or slices.roles[curve] == "filtered_out":
            continue
        start, stop = slices.bounds[curve]
        if 0 <= index < stop - start:
            rows.append(start + index)
    if not rows:
        return empty
    return np.unique(slices.order[np.asarray(rows, dtype=np.int64)]).astype(np.int64, copy=False)


def embedding_axis_titles(method: str, explained_variance_ratio: Sequence[float] | None = None) -> tuple[str, str]:
    """Axis titles for a 2-D embedding: ``('PC1 (8.1%)', 'PC2 (6.3%)')`` or ``('UMAP 1', 'UMAP 2')``.

    PCA titles carry the explained-variance percentage when it is known.
    """
    key = str(method).lower()
    if key == "pca":
        evr = list(explained_variance_ratio or [])
        titles = []
        for i in (0, 1):
            if i < len(evr) and np.isfinite(evr[i]):
                titles.append(f"PC{i + 1} ({100.0 * float(evr[i]):.1f}%)")
            else:
                titles.append(f"PC{i + 1}")
        return titles[0], titles[1]
    name = _METHOD_LABELS.get(key, str(method))
    return f"{name} 1", f"{name} 2"


def compact_scene_labels(values: Sequence[str]) -> dict[str, str]:
    """Short hover label for each scene: the ``_``-separated tokens EVERY scene shares are dropped.

    On a plate whose barcode, date and scene token never vary,
    ``284_3500008816_20260624_F3_284_S0`` becomes ``284_F3_284`` and
    ``3500008816_20260624_B10_71_S0`` becomes ``B10_71``. The scene key costs
    ~30 bytes per point in the figure JSON, so this is what keeps a 117k-point
    plate map under 6 MB. When dropping would leave a label empty or make two
    scenes read the same, every scene keeps its full name. Returns
    ``{value: label}``.
    """
    unique = list(dict.fromkeys(str(v) for v in values))
    if len(unique) < 2:
        return {v: v for v in unique}
    tokens = [v.split("_") for v in unique]
    shared = set.intersection(*(set(t) for t in tokens))
    labels = {v: "_".join(tok for tok in t if tok not in shared) for v, t in zip(unique, tokens, strict=True)}
    if not shared or "" in labels.values() or len(set(labels.values())) < len(unique):
        return {v: v for v in unique}
    return labels


def _natural_key(text: str) -> tuple:
    """Sort key putting ``S2`` before ``S10``."""
    parts = re.split(r"(\d+)", text)
    return tuple(int(p) if i % 2 else p.lower() for i, p in enumerate(parts))


def _palette() -> list[str]:
    import plotly.colors as pc

    return list(pc.qualitative.Plotly) + list(pc.qualitative.Light24)


def _python_values(series: pd.Series) -> list:
    """Column values as plain Python scalars with ``None`` for missing ones.

    Integral floats (a track id column holding NaN) come back as ``int`` so the
    JSON stays compact and the hover reads ``12`` rather than ``12.0``.
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        missing = ~np.isfinite(arr)
        present = arr[~missing]
        if np.array_equal(present, np.trunc(present)):
            values = np.where(missing, 0, arr).astype(np.int64).tolist()
        else:
            values = arr.tolist()
        for i in np.flatnonzero(missing):
            values[i] = None
        return values
    return [None if pd.isna(v) else v for v in series.astype(object).tolist()]


def _mask(values, n: int, default: bool) -> np.ndarray:
    """One boolean per row; missing entries (None / NaN / pd.NA) count as False."""
    if values is None:
        return np.full(n, default, dtype=bool)
    arr = np.asarray(values)
    if arr.dtype != bool:
        obj = arr.astype(object)
        arr = np.where(pd.isna(obj), False, obj).astype(bool)
    arr = arr.ravel()
    if arr.size != n:
        raise ValueError(f"Mask has {arr.size} entries but the frame has {n} rows; pass one boolean per row.")
    return arr


def _escape(text: str) -> str:
    """Make a literal safe inside a Plotly hover template."""
    return html.escape(str(text)).replace("%{", "%&#123;")


def _identity(name: str) -> str:
    return name


def _message_figure(message: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 14})
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    return _apply_theme(fig)


@dataclass
class _ColorGroups:
    """Legend groups of an embedding map: ``codes[i]`` is row i's 1-based group."""

    names: list[str]
    codes: np.ndarray
    colors: dict[str, str]
    values: np.ndarray | None = None  # numeric colour column (float64), else None
    coloraxis: dict | None = None


def _color_groups(
    frame: pd.DataFrame,
    color: str | None,
    color_kind: str,
    color_map: Mapping[str, str] | None,
    label: Callable[[str], str],
) -> _ColorGroups:
    n = len(frame)
    if color is None:
        return _ColorGroups(["objects"], np.ones(n, dtype=np.int64), {"objects": _palette()[0]})
    column = frame[color]
    numeric = color_kind == "numeric" or (
        color_kind == "auto" and pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    )
    if numeric:
        values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        finite = np.isfinite(values)
        coloraxis: dict = {"colorscale": _NUMERIC_COLORSCALE, "colorbar": {"title": {"text": label(color)}}}
        if finite.any():
            lo, hi = np.percentile(values[finite], [1.0, 99.0])
            if hi > lo:
                coloraxis.update(cmin=float(lo), cmax=float(hi))
        names = [label(color)] + ([] if finite.all() else [NONE_LABEL])
        colors = {names[0]: "", NONE_LABEL: _NONE_COLOR}
        return _ColorGroups(names, np.where(finite, 1, 2).astype(np.int64), colors, values, coloraxis)
    text_values = [NONE_LABEL if v is None else str(v) for v in _python_values(column)]
    present = set(text_values)
    mapped = [k for k in (color_map or {}) if k in present and k != NONE_LABEL]
    rest = sorted(present - set(mapped) - {NONE_LABEL}, key=_natural_key)
    names = mapped + rest + ([NONE_LABEL] if NONE_LABEL in present else [])
    palette = _palette()
    colors = {name: (color_map or {}).get(name) or palette[i % len(palette)] for i, name in enumerate(mapped + rest)}
    colors[NONE_LABEL] = _NONE_COLOR
    rank = {name: i + 1 for i, name in enumerate(names)}
    codes = np.fromiter((rank[v] for v in text_values), dtype=np.int64, count=n)
    return _ColorGroups(names, codes, colors)


def _numeric_colors(values: np.ndarray, coloraxis: Mapping) -> list[str]:
    """Per-point colour strings sampled from the colour axis (missing values grey)."""
    import plotly.colors as pc

    finite = np.isfinite(values)
    lo = coloraxis.get("cmin", float(np.min(values[finite])) if finite.any() else 0.0)
    hi = coloraxis.get("cmax", float(np.max(values[finite])) if finite.any() else 1.0)
    span = hi - lo if hi > lo else 1.0
    fractions = np.clip((np.where(finite, values, lo) - lo) / span, 0.0, 1.0)
    sampled = pc.sample_colorscale(pc.get_colorscale(coloraxis["colorscale"]), fractions.tolist())
    return [c if ok else _NONE_COLOR for c, ok in zip(sampled, finite, strict=True)]


def build_embedding_figure(
    frame: pd.DataFrame,
    *,
    x: str = "x",
    y: str = "y",
    color: str | None = None,
    color_kind: Literal["auto", "categorical", "numeric"] = "auto",
    color_map: Mapping[str, str] | None = None,
    in_filter: Sequence[bool] | np.ndarray | pd.Series | None = None,
    highlight_mask: Sequence[bool] | np.ndarray | pd.Series | None = None,
    hide_filtered: bool = False,
    marker_size: float = 4.0,
    axis_titles: tuple[str, str] = ("Dim 1", "Dim 2"),
    label_fn: Callable[[str], str] | None = None,
    empty_message: str = "No objects to show",
    max_legend_categories: int = 30,
) -> tuple[go.Figure, EmbeddingSlices]:
    """Build the WebGL embedding map and the row mapping for its selections.

    ``frame`` holds one row per embedded object with coordinates in ``x`` / ``y``
    and, when available, ``track_id``, ``timepoint``, ``object_id``,
    ``scene_key`` and the ``color`` column. ``in_filter`` and ``highlight_mask``
    carry one boolean per row (a missing entry counts as False).

    Traces, in order: the grey filtered-out layer (rows where ``in_filter`` is
    False; omitted when there are none or ``hide_filtered``), then one trace per
    colour group (categorical: ``color_map`` order, then natural order,
    ``(none)`` last; more than ``max_legend_categories`` groups share one
    legend-less trace; numeric: one trace on a colour axis clipped to p1-p99
    plus a grey ``(none)`` trace for missing values), then the highlight layer
    (rows where ``highlight_mask`` is True and the row passes the filter), drawn
    on top while everything else fades.

    Colour groups are taken from every row, filtered or not, so a filter change
    never repaints the groups that remain.
    """
    import plotly.graph_objects as go

    label = label_fn or _identity
    n = len(frame)
    inside = _mask(in_filter, n, default=True)
    highlight = _mask(highlight_mask, n, default=False) & inside
    no_slices = EmbeddingSlices(np.empty(0, dtype=np.int64), (), (), n)
    if n == 0:
        return _message_figure(empty_message), no_slices
    if hide_filtered and not inside.any():
        return _message_figure(f"All {n:,} objects are filtered out"), no_slices

    xs = frame[x].to_numpy(dtype=np.float32)
    ys = frame[y].to_numpy(dtype=np.float32)
    color = color if color in frame.columns else None
    groups = _color_groups(frame, color, color_kind, color_map, label)
    numeric = groups.values is not None
    # Past max_legend_categories the legend is hidden, so the groups share ONE
    # trace coloured through a stepped colorscale: plotly re-styles every trace on
    # each lasso move, and 263 scene traces took 5.8 s to box-select at 117k.
    merged = color is not None and not numeric and len(groups.names) > max_legend_categories
    codes = np.where(inside, groups.codes, 0)
    trace_codes = np.minimum(codes, 1) if merged else codes
    order = np.argsort(codes, kind="stable")
    if hide_filtered:
        order = order[codes[order] > 0]

    keys = [
        list(row)
        for row in zip(
            *(
                _python_values(frame[col]) if col in frame.columns else [None] * n
                for col in (TRACK_COL, TIME_COL, OBJECT_COL)
            ),
            strict=True,
        )
    ]
    # Full scene names, plus the compact per-point labels the hover uses when one
    # trace spans several scenes.
    scenes: list[str] = []
    scene_labels: list[str] = []
    if SCENE_COL in frame.columns:
        scenes = [NONE_LABEL if v is None else str(v) for v in _python_values(frame[SCENE_COL])]
        short = compact_scene_labels(scenes)
        scene_labels = [short[s] for s in scenes]
    has_track = TRACK_COL in frame.columns and bool(frame[TRACK_COL].notna().any())
    color_label = _escape(label(color)) if color is not None else ""

    def scene_hover(rows: np.ndarray) -> tuple[str, list[str] | None]:
        """Hover scene part for a trace: one literal when its rows share a scene, else ``%{text}``."""
        if not scenes:
            return "", None
        names = {scenes[i] for i in rows}
        if len(names) == 1:
            return _escape(names.pop()), None
        return "%{text}", [scene_labels[i] for i in rows]

    def hovertemplate(scene_part: str, value: str | None) -> str:
        head = [scene_part] if scene_part else []
        if TIME_COL in frame.columns:
            head.append("t %{customdata[1]}")
        if OBJECT_COL in frame.columns:
            head.append("object %{customdata[2]}")
        if has_track:
            head.append("track %{customdata[0]}")
        lines = [" · ".join(head)] if head else []
        if value is not None and color is not None:
            lines.append(f"{color_label}: {value}")
        return "<br>".join(lines) + "<extra></extra>"

    show_groups = color is not None and not numeric and not merged
    fading = bool(highlight.any())
    # Traces are passed as dicts: go.Figure validates them once, where trace
    # objects would be validated and then deep-copied (0.68 s -> 0.37 s at 117k).
    traces: list[dict] = []
    bounds: list[tuple[int, int]] = []
    roles: list[Role] = []
    sorted_codes = trace_codes[order]
    starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    stops = np.r_[starts[1:], order.size]
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        rows = order[start:stop]
        code = int(sorted_codes[start])
        bounds.append((start, stop))
        trace: dict = {"type": "scattergl", "x": xs[rows], "y": ys[rows], "mode": "markers"}
        if code == 0:
            roles.append("filtered_out")
            trace.update(
                name="Filtered out",
                uid="filtered-out",
                marker={"color": _FILTERED_OUT_COLOR, "size": marker_size, "opacity": _FILTERED_OUT_OPACITY},
                hoverinfo="skip",
            )
            traces.append(trace)
            continue
        roles.append("group")
        marker: dict = {"size": marker_size, "opacity": _FADED_OPACITY if fading else _BASE_OPACITY}
        scene_part, scene_text = scene_hover(rows)
        customdata = [keys[i] for i in rows.tolist()]
        if merged:
            name = label(str(color))
            m = len(groups.names)
            marker.update(
                color=codes[rows].astype(np.float32),
                colorscale=[[step / m, groups.colors[g]] for k, g in enumerate(groups.names) for step in (k, k + 1)],
                cmin=0.5,
                cmax=m + 0.5,
                showscale=False,
            )
            if color == SCENE_COL:
                value = scene_part
            else:
                # Positions past 2 are this trace's hover text, not part of the key contract.
                customdata = [[*row, groups.names[c - 1]] for row, c in zip(customdata, codes[rows], strict=True)]
                value = "%{customdata[3]}"
        elif numeric and code == 1 and groups.values is not None:
            name = groups.names[0]
            marker.update(color=groups.values[rows].astype(np.float32), coloraxis="coloraxis")
            value = "%{marker.color:.4g}"
        else:
            name = groups.names[code - 1]
            marker["color"] = groups.colors[name]
            value = _escape(name)
        trace.update(
            name=name,
            uid=f"group:{name}",
            marker=marker,
            customdata=customdata,
            hovertemplate=hovertemplate(scene_part, value),
            showlegend=show_groups or (numeric and name == NONE_LABEL),
        )
        if scene_text is not None:
            trace["text"] = scene_text
        traces.append(trace)

    if fading:
        # A highlighted point keeps its own colour; it may come from any group, so
        # its scene label and colour value ride in customdata[3] / customdata[4].
        rows = np.flatnonzero(highlight)
        if numeric and groups.values is not None and groups.coloraxis is not None:
            values = groups.values[rows]
            point_colors = _numeric_colors(values, groups.coloraxis)
            value_text = [f"{v:.4g}" if np.isfinite(v) else NONE_LABEL for v in values]
        else:
            value_text = [groups.names[c - 1] for c in groups.codes[rows]]
            point_colors = [groups.colors[g] for g in value_text]
        traces.append(
            {
                "type": "scattergl",
                "x": xs[rows],
                "y": ys[rows],
                "mode": "markers",
                "name": "Selected",
                "uid": "highlight",
                "marker": {
                    "size": marker_size + 3,
                    "opacity": 1.0,
                    "color": point_colors,
                    "line": {"color": _HIGHLIGHT_OUTLINE, "width": 1},
                },
                "customdata": [
                    [*keys[i], scene_labels[i] if scene_labels else None, v]
                    for i, v in zip(rows.tolist(), value_text, strict=True)
                ],
                "hovertemplate": hovertemplate("%{customdata[3]}" if scenes else "", "%{customdata[4]}"),
            }
        )
        bounds.append((int(order.size), int(order.size + rows.size)))
        roles.append("highlight")
        order = np.concatenate([order, rows])

    fig = go.Figure(data=traces)
    fig.update_layout(
        dragmode="lasso",
        hovermode="closest",
        xaxis={"title": {"text": axis_titles[0]}},
        yaxis={"title": {"text": axis_titles[1]}},
        legend={"itemsizing": "constant", "title": {"text": label(color) if show_groups else ""}},
    )
    if groups.coloraxis is not None:
        # The colorbar takes the right edge, so the legend moves above the plot.
        fig.update_layout(
            coloraxis=groups.coloraxis, legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"}
        )
    _apply_theme(fig)
    return fig, EmbeddingSlices(order.astype(np.int64, copy=False), tuple(bounds), tuple(roles), n)


def variance_caption(explained_variance_ratio: Sequence[float]) -> str:
    """``'PC1+PC2 = 14.4% of variance'`` (empty string when nothing is known)."""
    evr = _clean_ratio(explained_variance_ratio)
    if evr.size == 0:
        return ""
    if evr.size == 1:
        return f"PC1 = {100.0 * evr[0]:.1f}% of variance"
    return f"PC1+PC2 = {100.0 * (evr[0] + evr[1]):.1f}% of variance"


def _clean_ratio(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64).ravel()
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)


def build_scree_figure(explained_variance_ratio: Sequence[float], max_components: int = 20):
    """Explained-variance bars for the first ``max_components`` PCs plus the cumulative line.

    Both series share one percentage axis. The title is :func:`variance_caption`.
    """
    import plotly.graph_objects as go

    evr = _clean_ratio(explained_variance_ratio)[: max(int(max_components), 0)]
    if evr.size == 0:
        return _message_figure("No explained-variance values: run PCA first")
    pcs = [f"PC{i + 1}" for i in range(evr.size)]
    percent = 100.0 * evr
    cumulative = np.cumsum(percent)
    fig = go.Figure(
        [
            go.Bar(
                x=pcs,
                y=percent,
                name="Per component",
                marker={"color": _palette()[0], "line": {"color": _SURFACE, "width": 2}},
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
            ),
            go.Scatter(
                x=pcs,
                y=cumulative,
                name="Cumulative",
                mode="lines+markers",
                line={"color": _palette()[1], "width": 2},
                marker={"size": 8},
                hovertemplate="PC1-%{x}: %{y:.1f}%<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        title={"text": variance_caption(explained_variance_ratio)},
        xaxis={"title": {"text": "Principal component"}},
        yaxis={"title": {"text": "Explained variance (%)"}, "rangemode": "tozero"},
        legend={"orientation": "h", "y": -0.2},
        bargap=0.25,
    )
    return _apply_theme(fig)


def category_color_map(categories: Sequence[str]) -> dict[str, str]:
    """Stable colour per feature category.

    Categories in :data:`KNOWN_FEATURE_CATEGORIES` keep a fixed slot whatever
    else is present; others follow in natural order; ``Other`` is grey.
    """
    palette = _palette()
    slots = {name: i for i, name in enumerate(KNOWN_FEATURE_CATEGORIES)}
    unknown = sorted({str(c) for c in categories} - set(slots) - {"Other"}, key=_natural_key)
    for name in unknown:
        slots[name] = len(slots)
    colors = {str(c): palette[slots[str(c)] % len(palette)] for c in categories if str(c) != "Other"}
    if "Other" in {str(c) for c in categories}:
        colors["Other"] = _NONE_COLOR
    return colors


def _components_matrix(components, features: Sequence[str], categories: Sequence[str]) -> np.ndarray:
    matrix = np.atleast_2d(np.asarray(components, dtype=np.float64))
    if matrix.shape[1] != len(features) or len(features) != len(categories):
        raise ValueError(
            f"components has {matrix.shape[1]} feature columns, features has {len(features)} names and "
            f"categories has {len(categories)} entries; pass one name and one category per component column."
        )
    return matrix


def build_loadings_figure(
    components,
    features: Sequence[str],
    categories: Sequence[str],
    pc: int = 1,
    top_k: int = 12,
    label_fn: Callable[[str], str] | None = None,
    category_colors: Mapping[str, str] | None = None,
):
    """Signed loadings of the ``top_k`` features with the largest |loading| on PC ``pc``.

    ``components`` is ``(n_components, n_features)`` (sklearn ``components_``).
    Bars are horizontal, largest |loading| on top, coloured by category with
    one legend entry per category. Tick labels go through ``label_fn``; the hover
    keeps the full column name.
    """
    import plotly.graph_objects as go

    label = label_fn or (lambda name: name)
    matrix = _components_matrix(components, features, categories)
    if not 1 <= pc <= matrix.shape[0]:
        return _message_figure(f"PC{pc} is not available: the PCA kept {matrix.shape[0]} components")
    if matrix.shape[1] == 0:
        return _message_figure("No features were kept for the embedding")
    loadings = matrix[pc - 1]
    top = np.argsort(-np.abs(np.nan_to_num(loadings)), kind="stable")[: max(int(top_k), 1)]
    colors = dict(category_colors) if category_colors else category_color_map(categories)
    names = [str(features[i]) for i in top]
    by_category: dict[str, list[int]] = {}
    for i in top:
        by_category.setdefault(str(categories[i]), []).append(int(i))
    traces = [
        go.Bar(
            x=loadings[idx],
            y=[str(features[i]) for i in idx],
            orientation="h",
            name=cat,
            marker={"color": colors.get(cat, _NONE_COLOR), "line": {"color": _SURFACE, "width": 1}},
            customdata=[[cat] for _ in idx],
            hovertemplate="%{y}<br>%{customdata[0]}: %{x:.3f}<extra></extra>",
        )
        for cat, idx in by_category.items()
    ]
    fig = go.Figure(traces)
    fig.update_layout(
        barmode="relative",
        xaxis={"title": {"text": f"PC{pc} loading"}, "zeroline": True},
        yaxis={
            "categoryorder": "array",
            "categoryarray": names,
            "tickmode": "array",
            "tickvals": names,
            "ticktext": [label(name) for name in names],
            "autorange": "reversed",
        },
        legend={"title": {"text": "Category"}},
    )
    return _apply_theme(fig)


def category_contributions(components, categories: Sequence[str], pcs: Sequence[int] = (1, 2)) -> pd.DataFrame:
    """Share of each PC's squared loadings per category (each column sums to 1).

    Rows are categories in first-appearance order, columns ``PC<k>`` for every
    requested ``k`` that exists. A PC whose loadings are all zero gets zeros.
    """
    matrix = np.atleast_2d(np.asarray(components, dtype=np.float64))
    if matrix.shape[1] != len(categories):
        raise ValueError(
            f"components has {matrix.shape[1]} feature columns but categories has {len(categories)} entries."
        )
    cats = pd.Index([str(c) for c in categories])
    order = list(dict.fromkeys(cats))
    out = {}
    for pc in pcs:
        if not 1 <= pc <= matrix.shape[0]:
            continue
        squared = pd.Series(np.nan_to_num(matrix[pc - 1]) ** 2, index=cats)
        per_category = squared.groupby(level=0, sort=False).sum().reindex(order)
        total = float(per_category.sum())
        out[f"PC{pc}"] = per_category / total if total > 0 else per_category * 0.0
    return pd.DataFrame(out, index=pd.Index(order, name="category"))


def build_category_contribution_figure(
    components,
    categories: Sequence[str],
    pcs: Sequence[int] = (1, 2),
    category_colors: Mapping[str, str] | None = None,
):
    """Stacked bars: what share of each PC's loadings each feature category carries.

    Answers "what drives PC1". One segment per category, coloured like the
    loadings figure.
    """
    import plotly.graph_objects as go

    shares = category_contributions(components, categories, pcs)
    if shares.empty or shares.shape[1] == 0:
        return _message_figure("No principal components to summarise")
    colors = dict(category_colors) if category_colors else category_color_map(categories)
    fig = go.Figure(
        [
            go.Bar(
                x=list(shares.columns),
                y=100.0 * shares.loc[cat].to_numpy(),
                name=cat,
                marker={"color": colors.get(cat, _NONE_COLOR), "line": {"color": _SURFACE, "width": 2}},
                hovertemplate=f"{_escape(cat)}: %{{y:.1f}}% of %{{x}}<extra></extra>",
            )
            for cat in shares.index
        ]
    )
    fig.update_layout(
        barmode="stack",
        yaxis={"title": {"text": "Share of squared loadings (%)"}, "range": [0, 100]},
        legend={"title": {"text": "Category"}},
    )
    return _apply_theme(fig)
