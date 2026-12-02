"""Plate-map figure for the Data Viewer: one heatmap tile per well, or per scene.

:func:`build_plate_map` turns a per-group summary (one row per well or scene,
with a statistic such as objects per well or median volume) into a Plotly
heatmap. When the groups are wells (``Metadata_Well``: ``A1``/``A01``), the
tiles sit at their plate positions on the smallest standard plate that holds
them (6 to 1536 wells). Any other grouping, scene keys included, falls back to
a natural-ordered square grid labelled "Scene grid (no well metadata)". Every
tile carries its group value as ``customdata`` so a click maps back to the
scene or well to filter on.

All functions are pure (no Dash or store state) so they unit-test directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil, sqrt

from ..io.plate_metadata import normalize_well
from .track_plots import _apply_theme, _empty_figure, _natural_key, short_axis_label

__all__ = [
    "PLATE_FORMATS",
    "SCENE_GRID_LABEL",
    "TileLayout",
    "build_plate_map",
    "parse_well",
    "plate_geometry",
    "scene_grid",
]

# Standard plate formats as (rows, columns), smallest first: 6, 12, 24, 48, 96,
# 384 and 1536 wells.
PLATE_FORMATS: tuple[tuple[int, int], ...] = ((2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (16, 24), (32, 48))

SCENE_GRID_LABEL = "Scene grid (no well metadata)"

# normalize_well output: row letters, then a column of at least two digits.
_NORMALIZED_WELL = re.compile(r"^([A-Z]{1,2})(\d{2,3})$")

# Longest group name drawn inside a scene-grid tile (the hover keeps it whole).
_TILE_LABEL_LEN = 14


@dataclass(frozen=True)
class TileLayout:
    """Where each group sits on the map.

    ``positions`` maps each group value to its ``(row, col)`` tile, 0-based,
    row 0 at the top. ``row_labels``/``col_labels`` name the rows and columns
    (``A``.. and ``1``.. on a plate). ``is_plate`` is False for the scene grid.
    """

    n_rows: int
    n_cols: int
    positions: dict
    row_labels: tuple[str, ...]
    col_labels: tuple[str, ...]
    label: str
    is_plate: bool


def _row_letters(index: int) -> str:
    """Plate row name for 0-based ``index``: ``A``..``Z``, then ``AA``.. (1536-well rows)."""
    letters = ""
    n = index + 1
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def parse_well(well: object) -> tuple[int, int] | None:
    """Return the 0-based ``(row, col)`` of a well name, or ``None`` if it is not one.

    Accepts any spelling :func:`bfs2.io.plate_metadata.normalize_well` accepts
    (``A1``, ``a01``, ``H12``, ``P24``, ``AF48``). Column 0 is not a well, which
    keeps scene keys such as ``S0`` from reading as plate positions.
    """
    m = _NORMALIZED_WELL.match(normalize_well(well))
    if not m:
        return None
    letters, digits = m.groups()
    row = 0
    for ch in letters:
        row = row * 26 + (ord(ch) - 64)
    col = int(digits)
    if col < 1:
        return None
    return row - 1, col - 1


def plate_geometry(wells) -> TileLayout | None:
    """Lay ``wells`` out on the smallest standard plate (:data:`PLATE_FORMATS`) holding them.

    Returns ``None`` when there are no wells, when any value is not a well name,
    or when two values name the same well (``A1`` and ``A01``), since the map
    could then not show every group. Wells beyond a 1536-well plate get a grid
    sized to the data.
    """
    groups = list(dict.fromkeys(wells))
    parsed = {g: parse_well(g) for g in groups}
    if not parsed or any(p is None for p in parsed.values()):
        return None
    positions = {g: p for g, p in parsed.items() if p is not None}
    if len(set(positions.values())) < len(positions):
        return None
    max_row = max(r for r, _ in positions.values()) + 1
    max_col = max(c for _, c in positions.values()) + 1
    n_rows, n_cols = next(
        ((r, c) for r, c in PLATE_FORMATS if max_row <= r and max_col <= c),
        (max_row, max_col),
    )
    return TileLayout(
        n_rows=n_rows,
        n_cols=n_cols,
        positions=positions,
        row_labels=tuple(_row_letters(r) for r in range(n_rows)),
        col_labels=tuple(str(c + 1) for c in range(n_cols)),
        label=f"{n_rows * n_cols}-well plate",
        is_plate=True,
    )


def scene_grid(groups) -> TileLayout:
    """Lay ``groups`` out row by row in natural order (``S2`` before ``S10``), ceil(sqrt(n)) columns wide."""
    ordered = sorted(dict.fromkeys(groups), key=_natural_key)
    n_cols = max(1, ceil(sqrt(len(ordered))))
    n_rows = max(1, ceil(len(ordered) / n_cols))
    return TileLayout(
        n_rows=n_rows,
        n_cols=n_cols,
        positions={g: divmod(i, n_cols) for i, g in enumerate(ordered)},
        row_labels=tuple(str(r + 1) for r in range(n_rows)),
        col_labels=tuple(str(c + 1) for c in range(n_cols)),
        label=SCENE_GRID_LABEL,
        is_plate=False,
    )


def build_plate_map(df, group_col: str, stat_col: str, title: str = ""):
    """Heatmap of one statistic per group, laid out as a plate (or a scene grid).

    ``df`` holds one row per group: ``group_col`` (a well column such as
    ``Metadata_Well``, or ``scene_key``) and the numeric ``stat_col``. Groups
    are placed by :func:`plate_geometry` when ``group_col`` names a well column
    and every value parses as a well, otherwise by :func:`scene_grid`. Each tile's
    ``customdata`` is its group value (``None`` on empty wells) for
    click-to-filter. Rows with no group value cannot be placed; the subtitle
    counts them. An empty ``df`` returns a themed figure saying why.

    Raises ``ValueError`` when a column is missing, ``stat_col`` is not numeric,
    or a group appears on more than one row (aggregate per group first).
    """
    import pandas as pd
    import plotly.graph_objects as go

    if df is None or len(df) == 0:
        return _empty_figure(
            "No per-well values to map: the summary has no rows for this selection.<br>Check the scene and the filters."
        )
    missing = [c for c in (group_col, stat_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"build_plate_map needs columns {group_col!r} and {stat_col!r}; the frame lacks {missing}. "
            f"Available columns: {list(df.columns)}."
        )
    if not pd.api.types.is_numeric_dtype(df[stat_col]):
        raise ValueError(
            f"Plate map statistic {stat_col!r} must be numeric, got dtype {df[stat_col].dtype}. "
            "Pass a count, median or fraction column."
        )
    placed = df[df[group_col].notna()]
    duplicated = placed[group_col][placed[group_col].duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(
            f"build_plate_map needs one row per {group_col!r}; {duplicated[:5]} appear more than once. "
            "Aggregate per group first (one statistic per well or scene)."
        )
    groups = placed[group_col].tolist()
    layout = plate_geometry(groups) if "well" in group_col.lower() else None
    if layout is None:
        layout = scene_grid(groups)

    z: list[list[float | None]] = [[None] * layout.n_cols for _ in range(layout.n_rows)]
    customdata: list[list[object]] = [[None] * layout.n_cols for _ in range(layout.n_rows)]
    text: list[list[str]] = [[""] * layout.n_cols for _ in range(layout.n_rows)]
    for group, value in zip(groups, placed[stat_col].tolist(), strict=True):
        row, col = layout.positions[group]
        z[row][col] = None if pd.isna(value) else float(value)
        customdata[row][col] = group
        text[row][col] = short_axis_label(str(group), _TILE_LABEL_LEN)

    stat_label = short_axis_label(stat_col)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(layout.col_labels),
            y=list(layout.row_labels),
            customdata=customdata,
            text=text,
            # Scene names label their tiles; a plate's position is its row/column.
            texttemplate=None if layout.is_plate else "%{text}",
            hovertemplate=f"%{{customdata}}<br>{stat_label}=%{{z:.4g}}<extra></extra>",
            hoverongaps=False,
            colorscale="Viridis",
            colorbar={"title": {"text": stat_label}},
            xgap=2,
            ygap=2,
        )
    )
    subtitle = layout.label
    unplaced = len(df) - len(placed)
    if unplaced:
        subtitle += (
            f" · {unplaced} group{'s' if unplaced != 1 else ''} without a {short_axis_label(group_col)} not shown"
        )
    fig.update_layout(title={"text": f"{title}<br><sup>{subtitle}</sup>" if title else subtitle})
    _apply_theme(fig)
    fig.update_xaxes(type="category", showgrid=False, zeroline=False, side="top", showticklabels=layout.is_plate)
    fig.update_yaxes(
        type="category",
        showgrid=False,
        zeroline=False,
        autorange="reversed",
        scaleanchor="x",
        showticklabels=layout.is_plate,
    )
    return fig


# --------------------------------------------------------------------------
# Plate-map panel helpers: robust z, colour range, annotated heatmap
# --------------------------------------------------------------------------

# MAD -> SD for normally distributed values, and mean absolute deviation -> SD for
# the fallback used when the MAD is zero (most wells tie): Iglewicz & Hoaglin.
ROBUST_Z_SCALE = 1.4826
MEAN_AD_SCALE = 1.2533

# Tile outlines: an outlier above / below the plate, and the selected tile.
OUTLIER_HIGH_COLOR = "#ff6b6b"
OUTLIER_LOW_COLOR = "#4dabf7"
SELECTED_COLOR = "#ffffff"
# Positions on the grid with no data (an empty well).
EMPTY_TILE_COLOR = "#232836"

# Colour-range modes: the data's min-max, or the 2nd-98th percentile so one
# extreme well does not flatten every other tile into one colour.
COLOR_RANGE_MODES = ("full", "robust")


def _finite_or_none(value: object) -> float | None:
    """``value`` as a finite float, or ``None`` (missing, NaN, infinite or not a number)."""
    from math import isfinite

    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def robust_z(values) -> list[float | None]:
    """Robust z-score of each value across the plate: ``(v - median) / (1.4826 * MAD)``.

    Missing or non-finite values get ``None``, as does every value when fewer than
    three are finite (the median and MAD of two wells mean nothing). When the MAD is
    zero (most wells tie) the scale falls back to 1.2533 x the mean absolute
    deviation, so the few wells that differ still score; when every value is equal,
    every score is 0.
    """
    from math import fsum
    from statistics import median

    vals = [_finite_or_none(v) for v in values]
    finite = [v for v in vals if v is not None]
    if len(finite) < 3:
        return [None] * len(vals)
    med = median(finite)
    deviations = [abs(v - med) for v in finite]
    scale = ROBUST_Z_SCALE * median(deviations)
    if scale == 0:
        scale = MEAN_AD_SCALE * fsum(deviations) / len(deviations)
    if scale == 0:
        return [None if v is None else 0.0 for v in vals]
    return [None if v is None else (v - med) / scale for v in vals]


def color_range(values, mode: str = "full") -> tuple[float, float] | None:
    """``(zmin, zmax)`` for the plate's colour scale, or ``None`` to let Plotly span the data.

    ``mode="full"`` always returns ``None``. ``mode="robust"`` clips the scale to the
    2nd-98th percentile of the finite values (``None`` when there are fewer than two
    values or the two percentiles coincide).
    """
    from statistics import quantiles

    if mode not in COLOR_RANGE_MODES:
        raise ValueError(f"Unknown colour range mode {mode!r}. Use one of: {', '.join(COLOR_RANGE_MODES)}.")
    if mode == "full":
        return None
    finite = [v for v in (_finite_or_none(x) for x in values) if v is not None]
    if len(finite) < 2:
        return None
    cuts = quantiles(finite, n=50, method="inclusive")
    lo, hi = cuts[0], cuts[-1]
    return (lo, hi) if hi > lo else None


def hover_number(value: object) -> str:
    """Text for one number on a tile's hover: integers with thousands separators, others to 4 significant digits."""
    if isinstance(value, str):
        return value
    number = _finite_or_none(value)
    if number is None:
        return "–"
    if number.is_integer() and abs(number) < 1e15:
        return f"{int(number):,}"
    return f"{number:.4g}"


def _tile_rect(row: int, col: int, color: str, width: float) -> dict:
    """An outline around tile ``(row, col)``.

    A category axis places category i at coordinate i. The half-integer edges never
    equal a category name, which matters because plate columns are named "1".."24"
    and Plotly reads a coordinate that equals a name as that category.
    """
    return {
        "type": "rect",
        "xref": "x",
        "yref": "y",
        "x0": col - 0.5,
        "x1": col + 0.5,
        "y0": row - 0.5,
        "y1": row + 0.5,
        "line": {"color": color, "width": width},
        "fillcolor": "rgba(0,0,0,0)",
        "layer": "above",
    }


def build_plate_heatmap(
    df,
    group_col: str,
    stat_col: str,
    *,
    title: str = "",
    stat_label: str | None = None,
    hover: tuple[tuple[str, str], ...] = (),
    z_col: str | None = None,
    z_threshold: float | None = None,
    selected: object = None,
    colorscale: str = "Viridis",
    reverse_scale: bool = False,
    zrange: tuple[float, float] | None = None,
):
    """:func:`build_plate_map` plus per-tile hover details, outlier outlines and a selected tile.

    ``hover`` lists ``(column, label)`` pairs shown on each tile's hover, such as
    ``("n_objects", "objects")``. ``z_col`` holds each group's robust z
    (:func:`robust_z`). It is shown on hover, and with ``z_threshold`` every tile
    with ``|z| >= z_threshold`` is outlined, red above the plate and blue below.
    ``selected`` (a group value) gets a white outline. ``stat_label`` names the
    statistic on hover and on the colour bar. ``colorscale``, ``reverse_scale`` and
    ``zrange`` (``(zmin, zmax)``, e.g. from :func:`color_range`) set the colour scale.

    The statistic is the figure's second trace; the first is a flat heatmap of every
    grid position, drawn underneath so empty wells show as wells. Each tile's
    ``customdata`` is a list: the group value first (``None`` on an empty
    well), then the hover values as text, then the robust z as text. All of it is
    plain Python lists, never numpy arrays. ``dcc.Graph`` does not pass a heatmap's
    customdata on to ``clickData`` (a heatmap point number is a ``[row, col]`` pair),
    so map a click back to its group with :func:`tile_lookup` and the point's x/y.
    """
    fig = build_plate_map(df, group_col, stat_col, title)
    if not fig.data:
        return fig
    trace = fig.data[0]
    width = 1 + len(hover) + (1 if z_col else 0)
    records = {rec[group_col]: rec for rec in df.to_dict("records") if rec[group_col] is not None}

    cells: list[list[list[object]]] = []
    outlines: list[dict] = []
    selected_outline: list[dict] = []
    n_outliers = 0
    for r, row in enumerate(trace.customdata):
        out_row: list[list[object]] = []
        for c, group in enumerate(row):
            rec = records.get(group) if group is not None else None
            if rec is None:
                out_row.append([None] * width)
                continue
            cell: list[object] = [group, *(hover_number(rec.get(col)) for col, _ in hover)]
            if z_col:
                z = _finite_or_none(rec.get(z_col))
                cell.append("–" if z is None else f"{z:+.2f}")
                if z is not None and z_threshold and abs(z) >= z_threshold:
                    n_outliers += 1
                    outlines.append(_tile_rect(r, c, OUTLIER_HIGH_COLOR if z > 0 else OUTLIER_LOW_COLOR, 2))
            if selected is not None and group == selected:
                selected_outline.append(_tile_rect(r, c, SELECTED_COLOR, 3.5))
            out_row.append(cell)
        cells.append(out_row)

    label = stat_label or short_axis_label(stat_col)
    lines = [f"<b>%{{customdata[0]}}</b><br>{label} = %{{z:.4~g}}"]
    lines.extend(f"{name} = %{{customdata[{i}]}}" for i, (_, name) in enumerate(hover, start=1))
    if z_col:
        lines.append(f"robust z = %{{customdata[{width - 1}]}}")
    update: dict = {
        "customdata": cells,
        "hovertemplate": "<br>".join(lines) + "<extra></extra>",
        "colorscale": colorscale,
        "reversescale": bool(reverse_scale),
        "colorbar": {"title": {"text": short_axis_label(label)}},
    }
    if zrange is not None:
        update.update(zmin=float(zrange[0]), zmax=float(zrange[1]), zauto=False)
    trace.update(**update)

    if z_col and z_threshold:
        note = f" · {n_outliers} outlier{'s' if n_outliers != 1 else ''} outlined (|robust z| ≥ {z_threshold:g})"
        text = fig.layout.title.text or ""
        text = text.replace("</sup>", note + "</sup>") if "</sup>" in text else text + note
        fig.update_layout(title={"text": text})
    # The selected outline goes last so it is drawn over an outlier's outline.
    fig.update_layout(shapes=[*outlines, *selected_outline])
    # Every position of the grid as a faint tile underneath, so empty wells read as
    # wells rather than as background. No hover, so it never takes a click either.
    import plotly.graph_objects as go

    n_rows, n_cols = len(trace.y), len(trace.x)
    empty = go.Heatmap(
        z=[[0] * n_cols for _ in range(n_rows)],
        x=list(trace.x),
        y=list(trace.y),
        colorscale=[[0, EMPTY_TILE_COLOR], [1, EMPTY_TILE_COLOR]],
        showscale=False,
        hoverinfo="skip",
        xgap=trace.xgap,
        ygap=trace.ygap,
        name="empty wells",
    )
    fig.add_trace(empty)
    # Plotly draws traces in order, so the grid goes first (a figure's data may only be permuted).
    fig.data = (fig.data[1], fig.data[0])
    return fig


def tile_key(row_label: object, col_label: object) -> str:
    """Key of the tile at row ``row_label``, column ``col_label`` (a click's ``y`` and ``x``)."""
    return f"{row_label}|{col_label}"


def tile_lookup(fig) -> dict[str, object]:
    """``{tile_key(row, col): group}`` for every placed tile of a plate-map figure.

    A click on a heatmap reaches Dash as its ``x`` (column label) and ``y`` (row
    label) only, so this is how a click finds the well or scene it hit. Works on
    figures from :func:`build_plate_map` and :func:`build_plate_heatmap`; any other
    figure gives ``{}``.
    """
    trace = next((t for t in fig.data if t.type == "heatmap" and t.customdata is not None), None)
    if trace is None:
        return {}
    out: dict[str, object] = {}
    for r, row in enumerate(trace.customdata):
        for c, cell in enumerate(row):
            group = cell[0] if isinstance(cell, (list, tuple)) else cell
            if group is not None:
                out[tile_key(trace.y[r], trace.x[c])] = group
    return out
