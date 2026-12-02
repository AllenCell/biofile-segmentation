"""The Data Viewer's render path: aggregated distributions, fast traces, panel axes, ordering.

- histogram/box/violin come from ``store.get_distribution_aggregate`` +
  ``dist_agg.build_distribution_figure`` (KB instead of every row) in the main chart
  and in every extra panel, with the same bins, quartiles and whiskers as the rows;
- the per-track chart types draw through ``fast_traces.FAST_DISPATCH``;
- extra panels resolve their axes for the view mode at render time;
- every per-panel render waits for an in-flight grid update (the mode-switch race);
- menus re-read the store's traits after a classifier rebuild swaps the store.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
import pytest
from plotly.utils import PlotlyJSONEncoder

from bfs2.analytics import fast_traces as ft
from bfs2.analytics import track_plots as tp
from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.dist_agg import BOX_OUTLIER_CAP, VIOLIN_SAMPLE_SIZE, build_distribution_figure
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources, list_prediction_sources
from bfs2.analytics.track_plots import ChartSpec, build_figure
from bfs2.ui.dashboard.chart_spec import chart_figure, query_distribution_aggregate, query_for_spec
from bfs2.ui.dashboard.context import make_color_map
from bfs2.ui.dashboard.mode_state import mode_axis_context
from bfs2.ui.dashboard.panel_render import (
    PANEL_INPUT_FANOUT_JS,
    PANEL_INPUT_TYPE,
    panel_input_seed,
    resolve_panel_axes,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C0"
CLASSES = ("G1", "S", "M")


# ------------------------------------------------------------------ fixtures
def _write_project(root: Path, *, n_tracks: int = 240, n_tp: int = 25, classified: bool = True) -> Path:
    """One tracked scene of ``n_tracks * n_tp`` objects plus a small second scene.

    Two classifier runs (so a ``class__<run>`` column exists), objects with no
    prediction (a NULL class), untracked objects (a NULL track id), NULL and
    repeated feature values, and a class large enough to sample the violin.
    """
    rng = np.random.default_rng(7)
    n = n_tracks * n_tp
    tp_ = np.tile(np.arange(n_tp), n_tracks)
    obj = np.repeat(np.arange(1, n_tracks + 1), n_tp)
    vol = np.round(rng.lognormal(6.0, 0.7, n), 2)
    vol[::97] = np.nan
    vol[5::50] = 400.0
    feats = pd.DataFrame(
        {
            "scene_id": ["S0"] * n + ["S1"] * 20,
            "timepoint": np.concatenate([tp_, np.zeros(20, dtype=int)]),
            "object_id": np.concatenate([obj, np.arange(1, 21)]),
            VOL: np.concatenate([vol, np.full(20, 9999.0)]),
            FEAT: np.concatenate([rng.normal(100.0, 15.0, n), np.zeros(20)]),
        }
    )
    (root / "features").mkdir(parents=True, exist_ok=True)
    feats.to_parquet(root / "features" / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    tracked = obj % 9 != 0
    pd.DataFrame(
        {
            "scene_id": "Position_S0",
            "timepoint": tp_[tracked],
            "object_id": obj[tracked],
            "track_id": obj[tracked] + 1000,
            "parent_id": -1,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    if classified:
        weights = (0.8, 0.12, 0.08)
        for run in ("rf_old", "rf_new"):
            cls = rng.choice(CLASSES, size=n, p=weights)
            has = obj % 13 != 0  # no prediction -> NULL class
            out = root / "classifier_predictions" / run
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "scene_id": "S0",
                    "timepoint": tp_[has],
                    "object_id": obj[has],
                    "predicted_class": cls[has],
                    "confidence": 0.9,
                }
            ).to_csv(out / "predictions.csv", index=False)
            time.sleep(0.05)
    return root


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = _write_project(tmp_path_factory.mktemp("render_path"))
    # The older run merged beside the primary as a class__<run> comparison column.
    extra = [name for name, _path in list_prediction_sources(root) if "rf_old" in name]
    st = TrackDataStore(discover_sources(root, extra_predictions_names=extra))
    yield st
    st.close()


def _class_run_column(store) -> str:
    return next(c for c in store.all_columns() if c.startswith("class__"))


def _spec(chart_type: str, color_by: str | None, **kw) -> ChartSpec:
    return ChartSpec(chart_type=chart_type, x=kw.pop("x", "timepoint"), y=VOL, color_by=color_by, **kw)


# ---------------------------------------------------------------- references
def _finite(values) -> list[float]:
    return sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))


def _hazen(v: list[float], p: float) -> float:
    """plotly.js' default ``linear`` quartile method (Hazen) over sorted values."""
    h = p * len(v) - 0.5
    if h <= 0:
        return v[0]
    if h >= len(v) - 1:
        return v[-1]
    lo = math.floor(h)
    return v[lo] + (h - lo) * (v[lo + 1] - v[lo])


def _box_stats(values) -> dict:
    """plotly.js box statistics: Hazen quartiles, fences at the data within 1.5 IQR."""
    v = _finite(values)
    q1, med, q3 = _hazen(v, 0.25), _hazen(v, 0.5), _hazen(v, 0.75)
    iqr = q3 - q1
    lo = min(x for x in v if x >= q1 - 1.5 * iqr)
    hi = max(x for x in v if x <= q3 + 1.5 * iqr)
    return {"q1": q1, "median": med, "q3": q3, "lowerfence": min(lo, q1), "upperfence": max(hi, q3)}


def _bin_counts(xs, weights, xbins) -> dict[int, int]:
    counts: dict[int, int] = {}
    for x, w in zip(xs, weights, strict=True):
        if x is None or not math.isfinite(float(x)):
            continue
        e = math.floor((float(x) - xbins.start) / xbins.size + 1e-9)
        counts[e] = counts.get(e, 0) + int(w)
    return {e: c for e, c in counts.items() if c}


def _fig_json(fig) -> str:
    return pio.to_json(fig, validate=False)


def _data_json(fig) -> str:
    """The traces alone (the main chart adds its own layout: uirevision, the fit card's state)."""
    return json.dumps([t.to_plotly_json() for t in fig.data], cls=PlotlyJSONEncoder, sort_keys=True)


# ------------------------------------------------- aggregated distributions
@pytest.mark.unit
@pytest.mark.parametrize("color", ["predicted_class", None, "class_run"])
def test_aggregated_histogram_has_the_raw_bins_and_counts(store, color):
    color = _class_run_column(store) if color == "class_run" else color
    spec = _spec("histogram", color)
    fspec = FilterSpec(scene="S0")
    fig, df, agg = chart_figure(store, spec, "S0", None, fspec)
    raw = build_figure(query_for_spec(store, spec, "S0", None, filter_spec=fspec), spec)
    assert df is None and agg is not None and agg.bins is not None
    # Same traces (one per colour group, same names and colours), same counts per bin.
    assert [t.name for t in fig.data] == [t.name for t in raw.data]
    assert [t.marker.color for t in fig.data] == [t.marker.color for t in raw.data]
    for agg_trace, raw_trace in zip(fig.data, raw.data, strict=True):
        assert agg_trace.histfunc == "sum"
        expected = _bin_counts(raw_trace.x, [1] * len(raw_trace.x), agg.bins)
        assert _bin_counts(agg_trace.x, agg_trace.y, agg.bins) == expected
    assert fig.layout.legend.title.text == raw.layout.legend.title.text


@pytest.mark.unit
@pytest.mark.parametrize("color", ["predicted_class", None, "class_run"])
def test_aggregated_box_has_the_raw_quartiles_whiskers_and_outliers(store, color):
    color = _class_run_column(store) if color == "class_run" else color
    spec = _spec("box", color)
    fspec = FilterSpec(scene="S0")
    fig, _df, agg = chart_figure(store, spec, "S0", None, fspec)
    raw = build_figure(query_for_spec(store, spec, "S0", None, filter_spec=fspec), spec)
    assert agg is not None and [t.name for t in fig.data] == [t.name for t in raw.data]
    for agg_trace, raw_trace in zip(fig.data, raw.data, strict=True):
        ref = _box_stats(raw_trace.y)
        for stat, value in ref.items():
            assert getattr(agg_trace, stat)[0] == pytest.approx(value, rel=1e-12), (raw_trace.name, stat)
        outliers = [x for x in _finite(raw_trace.y) if x < ref["lowerfence"] or x > ref["upperfence"]]
        assert len(outliers) <= BOX_OUTLIER_CAP
        assert sorted(agg_trace.y[0]) == pytest.approx(outliers)


@pytest.mark.unit
def test_aggregated_violin_keeps_small_groups_raw_and_samples_large_ones_exactly(store):
    spec = _spec("violin", "predicted_class")
    fspec = FilterSpec(scene="S0")
    fig, _df, agg = chart_figure(store, spec, "S0", None, fspec)
    raw = build_figure(query_for_spec(store, spec, "S0", None, filter_spec=fspec), spec)
    assert agg is not None
    sampled = 0
    for agg_trace, raw_trace in zip(fig.data, raw.data, strict=True):
        full = _finite(raw_trace.y)
        if len(full) > VIOLIN_SAMPLE_SIZE:
            sampled += 1
            sample = _finite(agg_trace.y)
            assert len(sample) == VIOLIN_SAMPLE_SIZE
            # The sample's own Hazen quartiles ARE the full group's.
            for p in (0.25, 0.5, 0.75):
                assert _hazen(sample, p) == pytest.approx(_hazen(full, p), rel=1e-12)
            assert (sample[0], sample[-1]) == (full[0], full[-1])
        else:
            assert _finite(agg_trace.y) == full
    assert sampled == 1  # G1 holds ~80% of the ~5,500 rows


@pytest.mark.unit
def test_aggregated_figure_is_a_fraction_of_the_raw_payload(store):
    spec = _spec("box", "predicted_class")
    fig, _df, _agg = chart_figure(store, spec, "S0", None, FilterSpec(scene="S0"))
    raw = build_figure(query_for_spec(store, spec, "S0", None, filter_spec=FilterSpec(scene="S0")), spec)
    assert len(_fig_json(fig)) * 5 < len(_fig_json(raw))


@pytest.mark.unit
def test_aggregate_counts_the_tracks_the_raw_badge_counted(store):
    spec = _spec("histogram", "predicted_class")
    fspec = FilterSpec(scene="S0", classes=("S", "M"))
    _fig, _df, agg = chart_figure(store, spec, "S0", None, fspec)
    raw = query_for_spec(store, spec, "S0", None, filter_spec=fspec)
    assert agg.n_tracks == raw["track_id"].nunique() > 0
    # A track selection narrows the aggregate exactly like the rows.
    ids = sorted(int(t) for t in raw["track_id"].dropna().unique())[:5]
    _fig, _df, picked = chart_figure(store, spec, "S0", ids, fspec)
    assert picked.n_tracks == 5


@pytest.mark.unit
def test_query_distribution_aggregate_keeps_the_raw_path_where_rows_are_needed(store):
    fspec = FilterSpec(scene="S0")
    binned = _spec("histogram", None, y_bin={"mode": "percentile", "value": 4})
    self_colored = ChartSpec(chart_type="box", x="timepoint", y=VOL, color_by=VOL)
    grouped = _spec("box", "predicted_class", x="predicted_class")
    stale = _spec("histogram", "class__no_such_run")
    for spec in (binned, self_colored, grouped, stale, _spec("line", None)):
        assert query_distribution_aggregate(store, spec, "S0", None, fspec) is None, spec.chart_type
    # The stale colour degrades to an uncoloured chart with a note, as before.
    fig, df, agg = chart_figure(store, stale, "S0", None, fspec)
    assert agg is None and df is not None and len(fig.data) == 1


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["histogram", "box", "violin"])
@pytest.mark.parametrize("y", [[], None])
def test_distribution_chart_without_a_y_asks_for_one(store, chart_type, y):
    # Regression: a histogram/box/violin whose Y was cleared (the main chart honours an
    # explicit empty Y from its right-click menu) raised "Invalid column name(s) ['']"
    # in the store, so the chart callback answered HTTP 500. Every other type says
    # "Select a Y feature."; these now do too.
    from bfs2.ui.dashboard.chart_spec import build_chart_spec

    spec = build_chart_spec(chart_type, None if chart_type == "histogram" else "scene_key", y, None, None, {})
    fig, _df, agg = chart_figure(store, spec, "S0", None, FilterSpec(scene="S0"))
    assert agg is None and [a.text for a in fig.layout.annotations] == ["Select a Y feature."]


@pytest.mark.unit
def test_raw_distribution_rows_carry_the_colour_column(store):
    # The raw path groups by the same colour column the aggregate does. Before, a
    # colour outside predicted_class / track_id / scene_key was dropped with a note.
    column = _class_run_column(store)
    spec = _spec("box", column, x=column)  # grouped by its own colour: the raw path
    df = query_for_spec(store, spec, "S0", None, filter_spec=FilterSpec(scene="S0"))
    assert column in df.columns
    fig = build_figure(df, spec)
    assert {"G1", "S", "M"} <= set(fig.data[0].x)


# ------------------------------------------------------------- fast traces
def _line_frame(n_tracks: int = 30, n_tp: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "track_id": np.repeat(np.arange(n_tracks), n_tp),
            "timepoint": np.tile(np.arange(n_tp), n_tracks),
            "object_id": np.arange(n_tracks * n_tp),
            "predicted_class": rng.choice(CLASSES, n_tracks * n_tp),
            VOL: rng.normal(500, 50, n_tracks * n_tp),
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "line+markers", "trellis"])
def test_build_figure_fast_uses_the_fast_dispatch(chart_type):
    df = _line_frame()
    cmap = make_color_map(CLASSES)
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y=VOL, color_by="predicted_class", color_map=cmap)
    saved = dict(tp._DISPATCH)
    try:
        tp._DISPATCH.update(ft.FAST_DISPATCH)
        expected = tp.build_figure(df, spec)
    finally:
        tp._DISPATCH.clear()
        tp._DISPATCH.update(saved)
    assert _fig_json(tp.build_figure(df, spec, fast=True)) == _fig_json(expected)
    # Without the flag the reference builders still draw (fast_traces' own tests
    # compare against them): per-point colour strings, not colour codes.
    plain = tp.build_figure(df, spec)
    assert isinstance(plain.data[0].marker.color[0], str)
    assert not isinstance(tp.build_figure(df, spec, fast=True).data[0].marker.color[0], str)


@pytest.mark.unit
def test_build_figure_fast_leaves_types_without_a_fast_builder_alone():
    df = _line_frame()
    for chart_type in ("histogram", "bar", "box"):
        spec = ChartSpec(chart_type=chart_type, x="predicted_class", y=VOL)
        assert _fig_json(tp.build_figure(df, spec, fast=True)) == _fig_json(tp.build_figure(df, spec))


@pytest.mark.unit
def test_chart_figure_draws_rows_with_the_fast_builders_and_webgl(store, monkeypatch):
    monkeypatch.setattr(ft, "WEBGL_MIN_POINTS", 100)
    spec = _spec("line", "predicted_class")
    fspec = FilterSpec(scene="S0")
    fig, df, agg = chart_figure(store, spec, "S0", None, fspec, max_tracks=20)
    assert agg is None and df["track_id"].nunique() == 20
    assert _fig_json(fig) == _fig_json(build_figure(df, spec, fast=True))
    assert {type(t).__name__ for t in fig.data if t.x is not None and len(t.x)} == {"Scattergl"}


# ------------------------------------------------------- panel axes (pure)
def _plate_traits() -> DatasetTraits:
    return DatasetTraits(
        n_objects=6,
        n_scenes=3,
        max_timepoints=1,
        tracked_scenes=0,
        n_tracks=0,
        has_lineage=False,
        has_predictions=True,
        has_confidence=True,
        is_3d=True,
        size_col=VOL,
        well_col=None,
        group_cols=("scene_key",),
        class_cols=("predicted_class",),
    )


@pytest.mark.unit
def test_resolve_panel_axes_applies_the_mode_rules_per_type():
    actx = mode_axis_context("plate", _plate_traits(), [VOL, FEAT], y=VOL)
    args = {"x": FEAT, "y": [VOL], "color_by": "scene_key", "facet_by": "track_id", "cap": 50}
    bar = resolve_panel_axes("bar", args, actx)
    # A plate bar gets the group column as X (and a colour equal to X is cleared);
    # a track facet is cleared outside tracking; other arguments pass through.
    assert (bar["x"], bar["color_by"], bar["facet_by"], bar["cap"]) == ("scene_key", None, None, 50)
    assert resolve_panel_axes("scatter", args, actx)["x"] == FEAT
    assert resolve_panel_axes("lineage", args, actx) == args
    assert args["x"] == FEAT  # the input is not mutated


# ------------------------------------------------- callbacks (needs Dash)
def _build(store, root):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


def _entry(output: str):
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if output in k)
    return key, GLOBAL_CALLBACK_MAP[key]


def _call(fn, trigger: str, *args, **kwargs):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": 1}]))
    try:
        return fn(*args, **kwargs)
    finally:
        context_value.reset(token)


def _filter(scene="S0", **over) -> dict:
    from bfs2.ui.dashboard.filter_state import FilterState

    return FilterState.from_controls(scene=scene, conf=[0.0, 1.0], qc_mode="exclude", **over).to_store()


class _Proxy:
    """The launcher's _StoreProxy shape: forwards to a swappable ``_store``."""

    def __init__(self, inner):
        self._store = inner

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_store"), name)


def _chart_kwargs(**over) -> dict:
    base = {
        "filter_data": _filter(),
        "chart_type": "histogram",
        "x": "timepoint",
        "y": [VOL],
        "color_by": "predicted_class",
        "facet_by": "(none)",
        "max_tracks": 50,
        "marker_size": 6,
        "trellis_cols": None,
        "fits": [],
        "anim_tp": None,
        "three_d_mode": "trajectory",
        "show_unselected": False,
        "unselected_opacity": 0.3,
        "x_units": "frames",
        "interval_min": None,
        "panels": [{"id": "panel-chart", "type": "chart"}],
        "_store_rev": 0,
        "maximized": None,
        "dblclick_highlight": None,
        "primary_classifier": None,
    }
    base.update(over)
    return base


@pytest.mark.unit
@needs_dash
@pytest.mark.parametrize("chart_type", ["histogram", "box", "violin"])
def test_main_chart_draws_distributions_from_the_aggregate(store, tmp_path, chart_type):
    _build(store, tmp_path)
    key, entry = _entry("dv-chart.figure")
    fig, badge, _context = _call(
        entry["callback"].__wrapped__, "dv-chart-type.value", **_chart_kwargs(chart_type=chart_type)
    )
    cmap = make_color_map(store.category_values("predicted_class"))
    spec = _spec(chart_type, "predicted_class", color_map=cmap)
    agg = store.get_distribution_aggregate(
        VOL, chart_type, color_by="predicted_class", scene="S0", spec=FilterSpec(scene="S0")
    )
    expected = build_distribution_figure(agg, spec)
    assert _data_json(fig) == _data_json(expected)
    assert badge.startswith(f"Showing {agg.n_tracks} of")


@pytest.mark.unit
@needs_dash
def test_main_chart_lifts_the_highlight_above_webgl_data(store, tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "WEBGL_MIN_POINTS", 100)
    _build(store, tmp_path)
    _key, entry = _entry("dv-chart.figure")
    df = store.get_track_timeseries([1001], [VOL], scene="S0")
    highlight = {"track_id": 1001, "timepoint": int(df["timepoint"].iloc[3])}
    fig, _badge, _ctx = _call(
        entry["callback"].__wrapped__,
        "dv-dblclick-highlight.data",
        **_chart_kwargs(chart_type="line", dblclick_highlight=highlight),
    )
    assert type(fig.data[0]).__name__ == "Scattergl"
    assert fig.data[-1].name == "dblclick-highlight" and type(fig.data[-1]).__name__ == "Scattergl"


@pytest.mark.unit
@needs_dash
def test_main_chart_keeps_its_figure_while_the_type_select_is_empty(store, tmp_path):
    # Regression: a mode switch swaps the type Select's options and the Select
    # reports value None for a moment; the chart answered HTTP 500 ("Unknown
    # chart_type 'None'") on some lattice Tracking -> Single switches.
    from dash import no_update

    _build(store, tmp_path)
    _key, entry = _entry("dv-chart.figure")
    out = _call(entry["callback"].__wrapped__, "dv-chart-type.value", **_chart_kwargs(chart_type=None))
    assert out == (no_update, no_update, no_update)


@pytest.mark.unit
@needs_dash
def test_main_chart_draws_the_main_chart_only_types_past_the_empty_type_guard(store, tmp_path):
    # Regression (wiring merge): the empty-type guard kept only CHART_TYPES, so the
    # population line (a main-chart type outside CHART_TYPES) never drew.
    from dash import no_update

    from bfs2.analytics.track_plots import POPULATION_CHART_TYPE

    _build(store, tmp_path)
    _key, entry = _entry("dv-chart.figure")
    fig, badge, context = _call(
        entry["callback"].__wrapped__, "dv-chart-type.value", **_chart_kwargs(chart_type=POPULATION_CHART_TYPE)
    )
    assert fig is not no_update and badge.startswith("Population over")
    assert context["chart_type"] == POPULATION_CHART_TYPE


@pytest.mark.unit
@needs_dash
def test_extra_panels_draw_distributions_from_the_aggregate(store, tmp_path):
    from tests.test_ui.test_dashboard_panel_render import _render, _shared

    _build(store, tmp_path)
    shared = _shared(y=[VOL], color_by="predicted_class")
    fig, key, _report = _render(_filter(), shared, {"id": "panel-1", "type": "violin"})
    agg = store.get_distribution_aggregate(
        VOL, "violin", color_by="predicted_class", scene="S0", spec=FilterSpec(scene="S0")
    )
    cmap = make_color_map(store.category_values("predicted_class"))
    expected = build_distribution_figure(agg, _spec("violin", "predicted_class", color_map=cmap))
    assert _data_json(fig) == _data_json(expected)
    assert key


def _plate_project(root: Path, *, classified: bool = True, n_scenes: int = 3) -> Path:
    """``n_scenes`` scenes of two objects at one timepoint, no tracking: a plate."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    scenes = [f"S{i // 2}" for i in range(2 * n_scenes)]
    n = len(scenes)
    pd.DataFrame(
        {
            "scene_id": scenes,
            "timepoint": [0] * n,
            "object_id": [1, 2] * n_scenes,
            VOL: [10.0 * (i + 1) for i in range(n)],
            FEAT: [float(i + 1) for i in range(n)],
        }
    ).to_parquet(feat / "features.parquet")
    if classified:
        cls = root / "classifier_predictions" / "m1"
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": scenes,
                "timepoint": [0] * n,
                "object_id": [1, 2] * n_scenes,
                "predicted_class": (["G1", "M", "S"] * n)[:n],
                "confidence": 0.9,
            }
        ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.mark.unit
@needs_dash
def test_extra_panel_resolves_its_axes_for_the_view_mode(tmp_path):
    # Regression: an extra bar panel on a plate kept the rail's continuous X (the main
    # chart resolved it at render, the panels did not) and drew one bar per value.
    from tests.test_ui.test_dashboard_panel_render import _render, _shared

    app = _build(TrackDataStore(discover_sources(_plate_project(tmp_path))), tmp_path)
    panel = {"id": "panel-1", "type": "bar"}
    fig, _key, _report = _render(_filter(), _shared(x=FEAT, y=[VOL]), panel, mode_data={"mode": "plate"})
    expected = app._bfs_panel_figure(
        "bar", "S0", "scene_key", [VOL], None, None, FilterSpec(scene="S0"), [], 50, 6, None
    )
    assert fig.layout.xaxis.title.text == expected.layout.xaxis.title.text == "scene_key"
    assert _fig_json(fig) == _fig_json(expected)


@pytest.mark.unit
@needs_dash
def test_every_panel_render_takes_only_per_panel_inputs(store, tmp_path):
    # Regression for the mode-switch race: a render queued behind Dash's 12-request
    # limit ran after the grid removed its panel and raised "A nonexistent object was
    # used in an Input ... dv-panel-cfg MATCH [panel-10]", because its global Inputs
    # (dv-filter-state, dv-panel-shared) still existed. Dash skips a callback whose
    # Inputs are ALL missing, so every Input of a per-panel render must be per-panel.
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(store, tmp_path)
    for output in ('"type":"dv-panel-graph"}.figure', '"type":"dv-panel-table"}.rowData'):
        _key, entry = _entry(output)
        inputs = [json.loads(d["id"]) if d["id"].startswith("{") else d["id"] for d in entry["inputs"]]
        assert all(isinstance(i, dict) and i["panel"] == ["MATCH"] for i in inputs), (output, inputs)
        assert {"type": PANEL_INPUT_TYPE, "panel": ["MATCH"]} in inputs
    # The one fan-out that fills those stores takes the filter and display states.
    fanout = GLOBAL_CALLBACK_MAP['{"panel":["ALL"],"type":"dv-panel-in"}.data']
    assert {f"{d['id']}.{d['property']}" for d in fanout["inputs"]} == {"dv-filter-state.data", "dv-panel-shared.data"}


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the clientside JS")
def test_panel_input_fanout_writes_what_each_panel_kind_reads(tmp_path):
    script = tmp_path / "fanout.js"
    script.write_text(
        "var window = {dash_clientside: {no_update: {nu: 1}}};\n"
        f"var fan = {PANEL_INPUT_FANOUT_JS};\n"
        "var nu = window.dash_clientside.no_update;\n"
        "var f = {version: 1, scene: 'S0'};\n"
        "var s = {x: 'timepoint', y: ['v'], store_rev: 0};\n"
        "var ids = [{panel: 'p1'}, {panel: 'p2'}];\n"
        "var graph = {kind: 'graph', filter: f, shared: s};\n"
        "var table = {kind: 'table', filter: f, y: ['v'], store_rev: 0};\n"
        "var out = {\n"
        "  first: fan(f, s, ids, [{kind: 'graph'}, {kind: 'table'}]),\n"
        "  unchanged: fan(f, {store_rev: 0, y: ['v'], x: 'timepoint'}, ids, [graph, table]).map(function(v) {"
        " return v === nu; }),\n"
        "  x_change: fan(f, {x: 'area', y: ['v'], store_rev: 0}, ids, [graph, table]).map(function(v) {"
        " return v === nu ? 'nu' : v.shared.x; }),\n"
        "  waits: fan(null, s, ids, [{kind: 'graph'}, {kind: 'table'}]).map(function(v) { return v === nu; }),\n"
        "};\n"
        "console.log(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    result = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    f, s = {"version": 1, "scene": "S0"}, {"x": "timepoint", "y": ["v"], "store_rev": 0}
    assert result["first"] == [
        {"kind": "graph", "filter": f, "shared": s},
        {"kind": "table", "filter": f, "y": ["v"], "store_rev": 0},
    ]
    assert result["unchanged"] == [True, True]  # key order does not count as a change
    assert result["x_change"] == ["area", "nu"]  # an X change sends the table nothing
    assert result["waits"] == [True, True]


@pytest.mark.unit
@needs_dash
def test_new_panels_carry_an_input_store_seeded_with_their_kind(store, tmp_path):
    from tests.test_ui.test_dashboard_app import _find_deep

    app = _build(store, tmp_path)
    for ptype, kind in (("line", "graph"), ("lineage", "graph"), ("table", "table")):
        wrapper = app._bfs_panel_wrapper({"id": "panel-9", "type": ptype})
        assert _find_deep(wrapper, {"type": PANEL_INPUT_TYPE, "panel": "panel-9"}).data == panel_input_seed(kind)


@pytest.mark.unit
@needs_dash
def test_menus_follow_the_store_after_a_classifier_rebuild(tmp_path):
    # Regression: the Add-panel menu, the add guard and the rail axis rules read the
    # launch-time traits, so after a classifier rebuild swapped the store stacked_area
    # stayed disabled (and refused) on a plate that now has a class column.
    from dash import no_update

    from bfs2.ui.dashboard.panels import default_unified_panels

    proxy = _Proxy(TrackDataStore(discover_sources(_plate_project(tmp_path / "a", classified=False))))
    _build(proxy, tmp_path / "a")
    _key, menu = _entry('dv-palette-add"}.style')
    ids = [{"type": "dv-palette-add", "ptype": "stacked_area"}]
    plate = {"mode": "plate"}
    _styles, disabled, _labels = _call(menu["callback"].__wrapped__, "dv-mode-resolved.data", plate, 0, ids)
    assert disabled == [True]

    proxy._store = TrackDataStore(discover_sources(_plate_project(tmp_path / "b")))
    _styles, disabled, labels = _call(menu["callback"].__wrapped__, "dv-store-rev.data", plate, 1, ids)
    assert disabled == [False] and labels == ["stacked_area"]

    _key, add = _entry("dv-panel-seq.data")
    trig = json.dumps({"ptype": "stacked_area", "type": "dv-palette-add"}, separators=(",", ":")) + ".n_clicks"
    panels = default_unified_panels(include_lineage=False)
    new_panels, seq = _call(
        add["callback"].__wrapped__, trig, [1], panels, 0, [], FEAT, [VOL], "(none)", _filter(), plate
    )
    assert new_panels is not no_update and new_panels[-1]["type"] == "stacked_area" and seq == 1

    # The rail's stacked_area colour comes from the NEW store's class column.
    _key, axes = _entry("dv-x-scatter-memory.data")
    fn = axes["callback"].__wrapped__
    out = _call(fn, "dv-chart-type.value", "stacked_area", "scene_key", [VOL], "(none)", "(none)", None, plate)
    assert out[1] == "predicted_class"


@pytest.mark.unit
@needs_dash
def test_mode_select_refreshes_options_and_subtitle_on_a_store_rebuild(tmp_path):
    from dash import no_update

    proxy = _Proxy(TrackDataStore(discover_sources(_plate_project(tmp_path / "a"))))
    _build(proxy, tmp_path / "a")
    _key, entry = _entry("dv-mode-subtitle.children")
    proxy._store = TrackDataStore(discover_sources(_plate_project(tmp_path / "b", n_scenes=4)))
    data, subtitle, options = _call(entry["callback"].__wrapped__, "dv-store-rev.data", "auto", 1, {"mode": "plate"})
    # The mode is kept (a new dv-mode-resolved would re-apply the default view).
    assert data is no_update
    assert subtitle == "Plate / endpoint · 3D · 4 scenes · 8 objects"
    assert options[0]["value"] == "auto" and len(options) > 1


@pytest.mark.unit
@needs_dash
def test_context_menu_reads_the_resolved_scene(store, tmp_path):
    # C5: the menu's axis context is judged on the FilterState's scene, not the raw picker.
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(store, tmp_path)
    menus = [entry for key, entry in GLOBAL_CALLBACK_MAP.items() if "dv-ctx-color.data" in key]
    assert len(menus) == 2  # populate on open, apply an edit
    for entry in menus:
        states = {f"{s['id']}.{s['property']}" for s in entry["state"]}
        assert "dv-filter-state.data" in states and "dv-scene.value" not in states
    _key, entry = _entry("dv-ctx-type.value")
    panels = [{"id": "panel-chart", "type": "chart"}, {"id": "panel-1", "type": "box"}]
    ids = [{"type": "dv-ctx-field", "field": f} for f in ("x", "y")]
    fn = entry["callback"].__wrapped__
    out = _call(fn, "dv-ctx-panel.data", "panel-1", None, panels, "timepoint", [VOL], "(none)", "line", _filter(), ids)
    assert out[0] == "box"
