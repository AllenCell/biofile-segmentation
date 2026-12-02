"""Equivalence + unit tests for the fast trace builders (bfs2.analytics.fast_traces).

The fast builders must draw the same picture as the track_plots originals and map
every click / selection back to the same track. :func:`flatten` reduces a figure to
what a viewer sees and what a click returns -- per track: the ordered points (x, y,
z, customdata row, marker colour), the line colour, mode, marker size, hover
template, subplot -- resolving Plotly's default colorway colours by trace index and
decoding the fast builders' numeric marker colours through their colorscale. Old
and new figures must flatten to the same thing, with identical layouts and legends.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from bfs2.analytics import fast_traces as ft
from bfs2.analytics import track_plots as tp
from bfs2.analytics.track_plots import ChartSpec, add_fit_overlay, selection_to_track_ids

CMAP = {"G1": "#636EFA", "S": "#EF553B", "M": "#00CC96"}
_COLORWAY = tuple(pio.templates["plotly_dark"].layout.colorway)


# --------------------------------------------------------------------- helpers


def old_vs_new(df, spec):
    """Build ``spec`` through ``track_plots.build_figure`` with the original and the fast dispatch."""
    old = tp.build_figure(df, spec)
    saved = dict(tp._DISPATCH)
    try:
        tp._DISPATCH.update(ft.FAST_DISPATCH)
        new = tp.build_figure(df, spec)
    finally:
        tp._DISPATCH.clear()
        tp._DISPATCH.update(saved)
    return old, new


def _scalar(v):
    return v.item() if isinstance(v, np.generic) else v


def _coord(v):
    """A plotted coordinate: missing (None / NaN, i.e. a gap) normalizes to None."""
    v = _scalar(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def _cell(v):
    """A customdata value, NaN-safe for equality but type-preserving otherwise."""
    v = _scalar(v)
    if v is pd.NA:
        return "<NA>"
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    return v


def _point_colours(tr, default: str, n: int) -> list:
    """Each point's rendered marker colour: string list, numeric codes via colorscale, scalar, or default."""
    color = tr.marker.color if "marker" in tr else None
    if color is None:
        return [default] * n
    if isinstance(color, str):
        return [color] * n
    values = list(color)
    if values and all(isinstance(_scalar(c), str) for c in values):
        return values
    scale = tr.marker.colorscale
    return [scale[int(c)][1] for c in values]


def _trace_axes(tr) -> tuple:
    if isinstance(tr, go.Scatter3d):
        return (tr.scene or "scene",)
    return (tr.xaxis or "x", tr.yaxis or "y")


def flatten(fig) -> dict:
    """Reduce ``fig`` to per-track drawn runs plus the grey overlay (see module docstring)."""
    tracks: dict = {}
    other = []
    for idx, tr in enumerate(fig.data):
        xs = tr.x
        if xs is None or all(_coord(v) is None for v in xs):
            continue  # zero-point legend proxy (compared by legend_entries)
        default = _COLORWAY[idx % len(_COLORWAY)]
        mode = tr.mode or ""
        line_colour = (tr.line.color or default) if "lines" in mode else None
        n = len(xs)
        cols = [list(xs), list(tr.y)]
        if isinstance(tr, go.Scatter3d):
            cols.append(list(tr.z))
        coords = [tuple(_coord(v) for v in pt) for pt in zip(*cols, strict=True)]
        colours = _point_colours(tr, default, n)
        cd = [tuple(_cell(c) for c in row) for row in tr.customdata] if tr.customdata is not None else [None] * n
        props = {
            "mode": mode,
            "line": line_colour,
            "line_width": tr.line.width if "lines" in mode else None,
            "marker_size": tr.marker.size,
            "hovertemplate": tr.hovertemplate,
            "hoverinfo": tr.hoverinfo,
            "legendgroup": tr.legendgroup,
            "opacity": tr.opacity,
            "axes": _trace_axes(tr),
        }
        if tr.name == "unselected":
            other.append({**props, "name": tr.name, "points": list(zip(coords, colours, strict=True))})
            continue
        run: list = []
        runs = []
        for c, row, colour in zip(coords, cd, colours, strict=True):
            is_gap = row is not None and all(v is None for v in row) and c[1] is None
            if is_gap:
                runs.append(run)
                run = []
            else:
                run.append((c, row, colour))
        runs.append(run)
        for points in runs:
            if not points:
                continue
            tids = {p[1][0] for p in points} if points[0][1] is not None else set()
            key = ("track", tids.pop(), *props["axes"]) if len(tids) == 1 else ("trace", tr.name, *props["axes"])
            tracks.setdefault(key, []).append({**props, "points": points})
    return {"tracks": tracks, "other": other}


def legend_entries(fig) -> list:
    """Visible legend entries in order: (name, group, mode, line colour, marker colour)."""
    out = []
    for idx, tr in enumerate(fig.data):
        if not tr.showlegend:
            continue
        default = _COLORWAY[idx % len(_COLORWAY)]
        mode = tr.mode or ""
        marker = tr.marker.color if isinstance(tr.marker.color, str) else default
        out.append((tr.name, tr.legendgroup, mode, (tr.line.color or default) if "lines" in mode else None, marker))
    return out


def assert_same(df, spec):
    old, new = old_vs_new(df, spec)
    fo, fn = flatten(old), flatten(new)
    assert fn["tracks"] == fo["tracks"]
    assert fn["other"] == fo["other"]
    assert legend_entries(new) == legend_entries(old)
    assert new.layout.to_plotly_json() == old.layout.to_plotly_json()
    return old, new


def trace_outline(fig) -> list:
    """Per trace: (renderer family, name, legendgroup, showlegend, mode, axes) -- the 2-D trace list."""
    return [
        ("3d" if isinstance(t, go.Scatter3d) else "2d", t.name, t.legendgroup, t.showlegend, t.mode, _trace_axes(t))
        for t in fig.data
    ]


def _series_frame(n_tracks: int = 13, n_tp: int = 6, seed: int = 0) -> pd.DataFrame:
    """Per-(track, timepoint) rows, shuffled so tracks interleave and rows are out of time order."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_tracks):
        tid = 100 + 7 * k
        for t in rng.permutation(n_tp):
            rows.append(
                {
                    "track_id": tid,
                    "timepoint": int(t),
                    "volume": float(rng.normal(100, 10)),
                    "intensity": float(rng.normal(5, 1)),
                    "predicted_class": str(rng.choice(list(CMAP))),
                    "object_id": int(1000 * k + t),
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def _frame_3d(n_tracks: int = 13, n_tp: int = 5, seed: int = 1) -> pd.DataFrame:
    df = _series_frame(n_tracks, n_tp, seed)
    rng = np.random.default_rng(seed)
    df["centroid_x"] = rng.uniform(0, 100, len(df))
    df["centroid_y"] = rng.uniform(0, 100, len(df))
    df["centroid_z"] = rng.uniform(0, 30, len(df))
    return df[["track_id", "timepoint", "centroid_x", "centroid_y", "centroid_z", "predicted_class"]]


def _messy(df: pd.DataFrame) -> pd.DataFrame:
    """Unmapped + missing classes, a missing Y, a missing X, a tied X and a row with no track id."""
    df = df.copy()
    df.loc[0, "predicted_class"] = "unknown"
    df.loc[1, "predicted_class"] = None
    df.loc[2, "volume"] = np.nan
    df["timepoint"] = df["timepoint"].astype(float)
    df.loc[3, "timepoint"] = np.nan
    tid = df.loc[4, "track_id"]
    df.loc[5, "track_id"] = tid
    df.loc[5, "timepoint"] = df.loc[4, "timepoint"]
    df["track_id"] = df["track_id"].astype("Int64")
    df.loc[6, "track_id"] = pd.NA
    return df


# ------------------------------------------------------- equivalence: 2-D charts


LINE_VARIANTS = {
    "class_colour": {"color_by": "predicted_class", "color_map": CMAP},
    "no_colour": {},
    "colour_without_map": {"color_by": "predicted_class"},
    "multi_y": {"y_extra": ("intensity",), "color_by": "predicted_class", "color_map": CMAP},
    "dual_axis": {"y_extra": ("intensity",), "dual_axis": True},
    "minutes": {"x_time_interval_min": 2.5, "color_by": "predicted_class", "color_map": CMAP},
    "hours": {"x_time_interval_min": 30.0, "x_time_unit": "hours"},
    "marker_size": {"marker_size": 11, "color_by": "predicted_class", "color_map": CMAP},
}


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers"])
@pytest.mark.parametrize("variant", sorted(LINE_VARIANTS))
def test_build_line_draws_every_track_like_the_original(chart_type, variant):
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", **LINE_VARIANTS[variant])
    old, new = assert_same(_series_frame(), spec)
    # Same trace list as the original (one per track, same names and legend
    # entries), so the stacking order of overlapping tracks is unchanged too.
    assert trace_outline(new) == trace_outline(old)


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers"])
def test_build_line_handles_missing_and_tied_values_like_the_original(chart_type):
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    assert_same(_messy(_series_frame()), spec)


@pytest.mark.unit
def test_build_line_without_track_column_matches_original():
    df = _series_frame().drop(columns=["track_id"])
    assert_same(df, ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP))


@pytest.mark.unit
@pytest.mark.parametrize("n_tracks", [1, 10, 25])
def test_build_scatter3d_draws_one_trace_per_colorway_slot(n_tracks):
    _, new = assert_same(_frame_3d(n_tracks=n_tracks), ChartSpec(chart_type="scatter3d"))
    assert len(new.data) == min(n_tracks, len(_COLORWAY))


@pytest.mark.unit
def test_grouped_trajectories_never_connect_two_tracks():
    fig = ft.build_scatter3d(_frame_3d(n_tracks=30), ChartSpec(chart_type="scatter3d"))
    for tr in fig.data:
        segment: set = set()
        for x, y, z, row in zip(tr.x, tr.y, tr.z, tr.customdata, strict=True):
            if math.isnan(y):
                assert math.isnan(x) and math.isnan(z) and all(v is None for v in row)
                segment = set()
                continue
            segment.add(row[0])
            assert len(segment) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "variant",
    [
        {"color_by": "predicted_class", "color_map": CMAP},
        {},
        {"y_extra": ("intensity",), "dual_axis": True},
        {"x_time_interval_min": 4.0},
    ],
)
def test_build_scatter_matches_original(variant):
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", **variant)
    assert_same(_series_frame(), spec)
    assert_same(_messy(_series_frame()), spec)


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "trellis"])
def test_object_keys_ride_in_customdata_like_the_original(chart_type):
    # P1-13: [track, t, class, y, scene, object] as JSON lists (an object array is never
    # base64-encoded, so selectedData keeps it).
    df = _series_frame()
    df["scene_key"] = np.where(df["track_id"] % 2 == 0, "S0", "S1")
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    _old, new = assert_same(df, spec)
    payload = json.loads(pio.to_json(new))
    rows = [row for trace in payload["data"] if trace.get("customdata") for row in trace["customdata"]]
    assert rows and all(isinstance(row, list) and len(row) == 6 for row in rows)
    expected = {(s, int(o)) for s, o in df[["scene_key", "object_id"]].to_numpy()}
    assert {(row[tp.CUSTOMDATA_SCENE_SLOT], row[tp.CUSTOMDATA_OBJECT_SLOT]) for row in rows} == expected


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "trellis"])
def test_a_comparisons_composite_scene_rides_in_customdata_like_the_original(chart_type):
    # A multi-project frame carries dataset_id: the scene slot is <dataset_id>::<scene_key>.
    df = _series_frame()
    df["scene_key"] = "S0"
    df["dataset_id"] = np.where(df["track_id"] % 2 == 0, "L3", "L25")
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    _old, new = assert_same(df, spec)
    payload = json.loads(pio.to_json(new))
    scenes = {row[tp.CUSTOMDATA_SCENE_SLOT] for tr in payload["data"] for row in tr.get("customdata") or []}
    assert scenes == {"L3::S0", "L25::S0"}


@pytest.mark.unit
def test_untracked_3d_object_keys_ride_in_customdata_like_the_original():
    df = _frame_3d().drop(columns="track_id")
    df["object_id"] = np.arange(len(df))
    df["scene_key"] = "S2"
    for frame in (df, df.assign(dataset_id="L3")):
        _old, new = assert_same(frame, ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=CMAP))
        payload = json.loads(pio.to_json(new))
        rows = [row for tr in payload["data"] for row in tr.get("customdata") or []]
        assert len(rows) == len(frame) and {len(r) for r in rows} == {6}
        assert {r[tp.CUSTOMDATA_OBJECT_SLOT] for r in rows} == set(range(len(frame)))
    assert {r[tp.CUSTOMDATA_SCENE_SLOT] for r in rows} == {"L3::S2"}


@pytest.mark.unit
def test_untracked_line_falls_back_to_scatter_like_the_original():
    df = _series_frame()
    df["track_id"] = pd.array([pd.NA] * len(df), dtype="Int64")
    assert_same(df, ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP))


TRELLIS_VARIANTS = {
    "by_track": {"facet_by": "track_id", "color_by": "predicted_class", "color_map": CMAP},
    "by_class": {"facet_by": "predicted_class", "color_by": "predicted_class", "color_map": CMAP},
    "capped": {"facet_by": "track_id", "max_facets": 5},
    "fill_height": {"facet_by": "track_id", "fill_height": True, "trellis_cols": 4},
    "default_facet": {},
    "missing_facet_column": {"facet_by": "no_such_column"},
    "minutes": {"facet_by": "predicted_class", "x_time_interval_min": 3.0},
}


@pytest.mark.unit
@pytest.mark.parametrize("variant", sorted(TRELLIS_VARIANTS))
def test_build_trellis_matches_original(variant):
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", **TRELLIS_VARIANTS[variant])
    assert_same(_series_frame(n_tracks=24), spec)


@pytest.mark.unit
def test_build_trellis_nan_facets_and_messy_rows_match_original():
    spec = ChartSpec(
        chart_type="trellis",
        x="timepoint",
        y="volume",
        facet_by="predicted_class",
        color_by="predicted_class",
        color_map=CMAP,
    )
    assert_same(_messy(_series_frame(n_tracks=24)), spec)


@pytest.mark.unit
def test_build_trellis_keeps_the_original_trace_list():
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", facet_by="predicted_class")
    old, new = assert_same(_series_frame(n_tracks=40, n_tp=4), spec)
    assert trace_outline(new) == trace_outline(old)


# ------------------------------------------------------- equivalence: 3-D scatter


@pytest.mark.unit
@pytest.mark.parametrize(
    "variant",
    [
        {"color_by": "predicted_class", "color_map": CMAP},
        {},
        {"anim_timepoint": 2, "color_by": "predicted_class", "color_map": CMAP},
        {"anim_timepoint": 99, "color_by": "predicted_class", "color_map": CMAP},
        {"marker_size": 9},
    ],
)
def test_build_scatter3d_trajectories_match_original(variant):
    assert_same(_frame_3d(), ChartSpec(chart_type="scatter3d", x="timepoint", y="volume", **variant))


@pytest.mark.unit
def test_build_scatter3d_mean_mode_matches_original():
    mean = (
        _frame_3d()
        .groupby("track_id", as_index=False)
        .agg(
            centroid_x=("centroid_x", "mean"),
            centroid_y=("centroid_y", "mean"),
            centroid_z=("centroid_z", "mean"),
            predicted_class=("predicted_class", "first"),
        )
    )
    assert_same(mean, ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=CMAP))


@pytest.mark.unit
def test_build_scatter3d_trajectory_cap_matches_original(monkeypatch):
    monkeypatch.setattr(tp, "_MAX_3D_TRAJECTORY_TRACKS", 4)
    old, new = assert_same(
        _frame_3d(n_tracks=13), ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=CMAP)
    )
    assert [a.text for a in new.layout.annotations] == ["Showing 4 of 13 tracks — select fewer to see all"]


@pytest.mark.unit
def test_build_scatter3d_grey_trajectory_overlay_matches_original(monkeypatch):
    monkeypatch.setattr(tp, "_MAX_UNSELECTED_3D_POINTS", 12)
    full = _frame_3d(n_tracks=13)
    chosen = full["track_id"].unique()[:3]
    sel = full[full["track_id"].isin(chosen)]
    unsel = full[~full["track_id"].isin(chosen)]
    spec = ChartSpec(
        chart_type="scatter3d", color_by="predicted_class", color_map=CMAP, unselected_df=unsel, unselected_opacity=0.45
    )
    _, new = assert_same(sel, spec)
    assert isinstance(new.data[0], go.Scatter3d) and new.data[0].name == "unselected"


@pytest.mark.unit
def test_build_scatter3d_grey_mean_overlay_matches_original(monkeypatch):
    monkeypatch.setattr(tp, "_MAX_UNSELECTED_3D_POINTS", 5)
    full = _frame_3d(n_tracks=13)
    mean = full.drop(columns=["timepoint"]).groupby("track_id", as_index=False).first()
    spec = ChartSpec(chart_type="scatter3d", unselected_df=mean.iloc[3:])
    assert_same(mean.iloc[:3], spec)


@pytest.mark.unit
@pytest.mark.parametrize("n_tracks", [5, 30])
def test_build_scatter3d_colour_by_track_legend_rule_matches_original(n_tracks):
    df = _frame_3d(n_tracks=n_tracks)
    cmap = {str(t): _COLORWAY[i % len(_COLORWAY)] for i, t in enumerate(df["track_id"].unique())}
    assert_same(df, ChartSpec(chart_type="scatter3d", color_by="track_id", color_map=cmap))


@pytest.mark.unit
def test_build_scatter3d_without_centroids_returns_the_same_empty_figure():
    df = pd.DataFrame({"track_id": [1, 2], "volume": [1.0, 2.0]})
    old, new = old_vs_new(df, ChartSpec(chart_type="scatter3d", x="timepoint", y="volume"))
    assert new.to_plotly_json() == old.to_plotly_json()


# --------------------------------------------- what Dash receives and sends back


def _click(tr, i: int) -> dict:
    """The clickData/selectedData payload Plotly emits for point ``i`` of ``tr``."""
    pt = {
        "curveNumber": 0,
        "pointNumber": i,
        "x": _scalar(tr.x[i]),
        "y": _scalar(tr.y[i]),
        "customdata": list(tr.customdata[i]),
    }
    if isinstance(tr, go.Scatter3d):
        pt["z"] = _scalar(tr.z[i])
    return {"points": [pt]}


def _clicks(fig) -> dict:
    """Every non-gap point's payload, keyed by (track_id, timepoint, plotted y)."""
    out = {}
    for tr in fig.data:
        if tr.customdata is None:
            continue
        for i, row in enumerate(tr.customdata):
            if all(v is None for v in row):
                continue
            out[(row[0], row[1], _coord(tr.y[i]))] = _click(tr, i)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers", "scatter", "trellis", "scatter3d"])
def test_every_click_maps_to_the_same_track_timepoint_and_xy(chart_type):
    selection = pytest.importorskip("bfs2.ui.dashboard.selection")
    fit_panel = pytest.importorskip("bfs2.ui.dashboard.fit_panel")
    context_menu = pytest.importorskip("bfs2.ui.dashboard.context_menu")
    df = _frame_3d() if chart_type == "scatter3d" else _series_frame()
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    old, new = old_vs_new(df, spec)
    old_clicks, new_clicks = _clicks(old), _clicks(new)
    assert new_clicks.keys() == old_clicks.keys() and new_clicks
    for key, payload in new_clicks.items():
        before = old_clicks[key]
        assert selection_to_track_ids(payload) == selection_to_track_ids(before) == [key[0]]
        assert selection.click_to_track_and_timepoint(payload, "timepoint") == selection.click_to_track_and_timepoint(
            before, "timepoint"
        )
        assert selection.build_dblclick_highlight(payload, "timepoint") == selection.build_dblclick_highlight(
            before, "timepoint"
        )
        assert fit_panel.selection_xy(payload, "timepoint", "volume") == fit_panel.selection_xy(
            before, "timepoint", "volume"
        )
        assert context_menu.metadata_pairs(payload["points"][0]["customdata"]) == context_menu.metadata_pairs(
            before["points"][0]["customdata"]
        )
        if chart_type == "scatter3d":
            assert selection.scatter3d_click_to_track(payload) == selection.scatter3d_click_to_track(before) == key[0]


@pytest.mark.unit
def test_box_selection_over_grouped_traces_returns_the_same_track_ids():
    old, new = old_vs_new(_series_frame(), ChartSpec(chart_type="line+markers", x="timepoint", y="volume"))

    def lasso(fig):
        points = []
        for tr in fig.data:
            for i, x in enumerate(tr.x):
                if _coord(x) is not None and 1 <= x <= 3:
                    points.append({"x": _scalar(x), "y": _scalar(tr.y[i]), "customdata": list(tr.customdata[i])})
        return {"points": points}

    assert selection_to_track_ids(lasso(new)) == selection_to_track_ids(lasso(old))


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "trellis", "scatter3d"])
def test_serialized_customdata_rows_match_the_original_json(chart_type):
    df = _frame_3d() if chart_type == "scatter3d" else _messy(_series_frame())
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    old, new = old_vs_new(df, spec)

    def rows(fig):
        payload = json.loads(pio.to_json(fig))
        out = [
            tuple(r) for tr in payload["data"] for r in (tr.get("customdata") or []) if any(v is not None for v in r)
        ]
        return sorted(out, key=repr)

    assert rows(new) == rows(old)


# ------------------------------------------------------------ renderer + overlays


@pytest.mark.unit
def test_webgl_only_above_the_point_threshold(monkeypatch):
    df = _series_frame()  # 78 rows
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume")
    assert all(type(t) is go.Scatter for t in ft.build_line(df, spec).data)
    monkeypatch.setattr(ft, "WEBGL_MIN_POINTS", len(df) - 1)
    assert all(type(t) is go.Scattergl for t in ft.build_line(df, spec).data)
    assert all(type(t) is go.Scattergl for t in ft.build_scatter(df, spec).data)
    trellis = ft.build_trellis(df, ChartSpec(chart_type="trellis", x="timepoint", y="volume"))
    assert all(type(t) is go.Scattergl for t in trellis.data)
    # The same figure still flattens to the original's tracks.
    assert_same(df, spec)


@pytest.mark.unit
def test_promote_overlays_to_webgl_puts_fit_and_highlight_above_webgl_data(monkeypatch):
    monkeypatch.setattr(ft, "WEBGL_MIN_POINTS", 10)
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=CMAP)
    fig = tp._apply_theme(ft.build_line(_series_frame(), spec))
    add_fit_overlay(fig, [0, 5], [90, 110], "linear fit")
    fig.add_trace(
        go.Scatter(
            x=[2],
            y=[100],
            mode="markers",
            marker={"symbol": "diamond-open", "size": 16},
            name="dblclick-highlight",
            hoverinfo="skip",
        )
    )
    n_proxies = sum(type(t) is go.Scatter and t.x == (None,) for t in fig.data)

    ft.promote_overlays_to_webgl(fig)

    assert [t.name for t in fig.data[-2:]] == ["linear fit", "dblclick-highlight"]
    assert all(type(t) is go.Scattergl for t in fig.data[-2:])
    assert fig.data[-2].line.dash == "dash" and fig.data[-2].customdata is None and fig.data[-2].showlegend
    assert fig.data[-1].marker.symbol == "diamond-open"
    assert sum(type(t) is go.Scatter for t in fig.data) == n_proxies  # legend proxies stay SVG


@pytest.mark.unit
def test_promote_overlays_to_webgl_leaves_svg_figures_alone():
    fig = ft.build_line(_series_frame(), ChartSpec(chart_type="line", x="timepoint", y="volume"))
    add_fit_overlay(fig, [0, 5], [90, 110], "linear fit")
    before = pio.to_json(fig)
    assert ft.promote_overlays_to_webgl(fig) is fig
    assert pio.to_json(fig) == before


@pytest.mark.unit
def test_fast_dispatch_covers_the_per_point_chart_types():
    assert set(ft.FAST_DISPATCH) == {"scatter", "line", "line+markers", "trellis", "scatter3d"}
    assert set(ft.FAST_DISPATCH) <= set(tp._DISPATCH)


# --------------------------------------------------------------- helper units


@pytest.mark.unit
@pytest.mark.parametrize(
    "values",
    [
        [3, 1, 2, 1, 3, 1, 0, 2, 2, 1] * 7,
        [2.0, np.nan, 1.0, 1.0, np.nan, 0.5, 2.0, 1.0] * 9,
        pd.array([2, None, 1, 1, 3, None, 1] * 8, dtype="Int64"),
        pd.array([0.5, None, 0.5, 0.25] * 15, dtype="Float64"),
        ["b", "a", None, "b", "a", "c"] * 6,
    ],
    ids=["int_ties", "float_nan_ties", "Int64", "Float64", "strings"],
)
def test_run_order_reproduces_sort_values(values):
    df = pd.DataFrame({"k": values})
    run = np.arange(len(df))[::-1].copy()  # reversed so ties are not in row order
    expected = df.iloc[run].reset_index(drop=True).sort_values("k").index.to_numpy()
    got = ft._run_order(run, df["k"], ft._sort_key(df["k"]))
    np.testing.assert_array_equal(got, run[expected])


@pytest.mark.unit
def test_track_runs_follow_groupby_order_and_drop_missing_tracks():
    df = _messy(_series_frame())
    runs = ft._track_runs(df, "track_id", "timepoint")
    expected = [g.sort_values("timepoint").index.to_numpy() for _, g in df.groupby("track_id", sort=False)]
    assert len(runs) == len(expected)
    for got, want in zip(runs, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert [len(r) for r in ft._track_runs(df, "track_id", "timepoint", limit=2)] == [len(e) for e in expected[:2]]
    np.testing.assert_array_equal(
        ft._track_runs(df, None, "timepoint")[0], df.sort_values("timepoint").index.to_numpy()
    )


@pytest.mark.unit
def test_join_runs_and_take_insert_gaps_between_tracks():
    order = ft._join_runs([np.array([2, 0]), np.array([1])])
    np.testing.assert_array_equal(order, [2, 0, -1, 1])
    np.testing.assert_array_equal(ft._join_runs([np.array([3])], trailing_gap=True), [3, -1])
    taken = ft._take(np.array([10.0, 11.0, 12.0]), order, np.nan)
    assert taken[:2].tolist() == [12.0, 10.0] and math.isnan(taken[2]) and taken[3] == 11.0
    assert ft._take(np.array(["a", "b"], dtype=object), np.array([1, -1]), None).tolist() == ["b", None]


@pytest.mark.unit
def test_colour_groups_follow_the_old_trace_index():
    groups = ft._colour_groups(13, 0, 10)
    assert groups[0] == (0, [0, 10]) and groups[2] == (2, [2, 12]) and groups[9] == (9, [9])
    # A second Y column starts at old trace index 13 -> slot 3, holding its run 0.
    assert ft._colour_groups(13, 13, 10)[0] == (3, [0, 10])


@pytest.mark.unit
def test_point_colours_decode_to_the_original_marker_colours():
    series = pd.Series(["G1", "S", None, "unknown", "M", "G1", np.nan])
    colours = ft._PointColours(series, CMAP)
    props = colours.marker_props(np.arange(len(series)))
    decoded = [props["colorscale"][int(c)][1] for c in props["color"]]
    expected = [CMAP.get(str(v), tp._UNMAPPED_MARKER_COLOR) for v in series.tolist()]
    assert decoded == expected
    assert props["cmin"] == 0 and props["cmax"] == len(colours.palette) - 1
    single = ft._PointColours(pd.Series(["S", "S"]), CMAP).marker_props(np.arange(2))
    assert single["colorscale"] == [[0.0, CMAP["S"]], [1.0, CMAP["S"]]] and list(single["color"]) == [0, 0]
    assert ft._PointColours(pd.Series([], dtype=object), CMAP).marker_props(np.arange(0)) == {"color": []}
    assert ft._point_colours(pd.DataFrame({"c": ["S"]}), "c", {}) is None


@pytest.mark.unit
def test_gap_values_keep_exact_values_and_choose_the_gap():
    values, gap = ft._gap_values(pd.Series([1, 2, 3]))
    assert values.dtype == np.float64 and math.isnan(gap)
    values, _ = ft._gap_values(pd.Series([0.1, 2.5], dtype="float32"))
    assert values.dtype == np.float64 and values[0] == np.float32(0.1)
    values, gap = ft._gap_values(pd.Series([2**60, 1]))
    assert values.dtype == object and gap is None and values[0] == 2**60
    values, gap = ft._gap_values(pd.Series(["a", "b"]))
    assert values.tolist() == ["a", "b"] and gap is None
    values, gap = ft._gap_values(pd.Series([True, False]))
    assert values.tolist() == [True, False] and gap is None
    values, _ = ft._gap_values(pd.Series(pd.array([1, None], dtype="Int64")))
    assert values[0] == 1.0 and math.isnan(values[1])


@pytest.mark.unit
def test_values_keep_numpy_numeric_dtypes():
    assert ft._values(pd.Series([3, 1], dtype="int64")).dtype == np.int64
    assert ft._values(pd.Series([0.5])).dtype == np.float64
    nullable = ft._values(pd.Series(pd.array([2, None], dtype="Int64")))
    assert nullable[0] == 2.0 and math.isnan(nullable[1])
    assert ft._values(pd.Series(["a"])).tolist() == ["a"]
