"""The Data Viewer's curve-fit card (P2-04): settings, points, fits, overlays, results, export.

The fits come from :mod:`bfs2.analytics.curve_fits`; these tests pin what the card
adds on top: which points are fitted (selection or every filtered object, reduced
per X, pooled or per Color-by group), the context guard that clears a fit once
the view changes, how fits are drawn (best solid, bands, secondary axis for
counts), the table, the status line, the residuals and the export. The first
section ports the old ``tests/test_regression.py`` cases to the engine the card
now uses (a 2-point line is no fit, and the exponential is nonlinear least
squares on every point).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.curve_fits import CurveFit, fit_curve
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard import fit_panel as fp
from bfs2.ui.dashboard.chart_spec import x_units_to_chart
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

# GitHub-hosted runners (the public mirror) are shared 2-4 core VMs where these fits take up to
# 1.5x their CPU budget, so the budgets are tripled there: about twice the slowest hosted run seen.
_CPU_BUDGET_SCALE = 3.0 if os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted" else 1.0

COLORS = {"G1": "#111111", "S": "#222222", "M": "#333333"}


def _ctx(**overrides) -> dict:
    base = fp.fit_context("S0", "scatter", "area", ["volume"], "k", 0, color_by="predicted_class")
    base.update(overrides)
    return base


def _settings(**overrides) -> dict:
    kw = {"models": ["linear"], "points": "selection", "aggregate": "none", "group": "pooled"}
    kw.update(overrides)
    return fp.fit_settings(**kw)


def _hill(x, bottom, top, ec50, hill):
    return bottom + (top - bottom) / (1.0 + (ec50 / np.asarray(x, dtype=float)) ** hill)


def _selection(n=60, *, groups=("G1", "S", "M"), seed=0, context=None) -> dict:
    """A retained selection of three classes of 4PL-shaped points (EC50 5, 8, 12)."""
    rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for i, g in enumerate(groups):
        x = np.geomspace(0.1, 100, n // len(groups))
        y = _hill(x, 10, 100, (5, 8, 12)[i % 3], 1.5) + rng.normal(0, 2, x.size)
        xs += x.tolist()
        ys += y.tolist()
        gs += [g] * x.size
    return {"xs": xs, "ys": ys, "frames": [None] * len(xs), "groups": gs, "context": context or _ctx()}


def _fit(settings=None, retained=None, chart=None, store=None, **kw) -> list[dict]:
    return fp.fit_request(
        store, lambda col: dict(COLORS), settings or _settings(), retained or _selection(), chart or _ctx(), **kw
    )


class _FakeStore:
    """``get_object_rows`` over an in-memory frame (scene and spec are recorded, not applied)."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame
        self.calls: list[dict] = []

    def get_object_rows(self, columns, scene=None, spec=None, limit=20_000):
        self.calls.append({"columns": list(columns), "scene": scene, "spec": spec, "limit": limit})
        return self.frame[list(dict.fromkeys(["track_id", "timepoint", "object_id", *columns]))].head(limit)


def _growth_frame(rate=0.1, frames=30, n0=20, seed=0) -> pd.DataFrame:
    """Objects whose count per timepoint grows as n0*exp(rate*t), with a class column."""
    rng = np.random.default_rng(seed)
    rows = []
    oid = 0
    for t in range(frames):
        for _ in range(int(round(n0 * math.exp(rate * t)))):
            oid += 1
            rows.append((None, t, oid, float(rng.normal(800, 50)), "G1" if oid % 2 else "S"))
    return pd.DataFrame(rows, columns=["track_id", "timepoint", "object_id", "volume", "predicted_class"])


# ===================================================== ported from tests/test_regression.py
@pytest.mark.unit
def test_fit_curve_linear_perfect_line_recovers_coefficients():
    fit = fit_curve("linear", [0, 1, 2, 3, 4], [1.0, 3.0, 5.0, 7.0, 9.0])  # y = 2x + 1
    assert fit.ok and fit.n == 5
    assert fit.params["slope"] == pytest.approx(2.0)
    assert fit.params["intercept"] == pytest.approx(1.0)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.rmse == pytest.approx(0.0, abs=1e-9)
    # The overlay curve spans the fitted x range in order and lies on the line.
    assert fit.x_curve[0] == 0.0 and fit.x_curve[-1] == 4.0 and fit.x_curve == sorted(fit.x_curve)
    assert fit.y_curve == pytest.approx([2 * x + 1 for x in fit.x_curve])


@pytest.mark.unit
def test_fit_curve_linear_recovers_negative_slope():
    fit = fit_curve("linear", [0, 1, 2, 3], [10.0, 7.0, 4.0, 1.0])  # y = -3x + 10
    assert fit.params["slope"] == pytest.approx(-3.0)
    assert fit.params["intercept"] == pytest.approx(10.0)
    assert fit.r2 == pytest.approx(1.0)


@pytest.mark.unit
def test_fit_curve_exponential_perfect_curve_recovers_a_and_k():
    a, k = 2.5, 0.4
    x = np.arange(6, dtype=float)
    fit = fit_curve("exponential", x, a * np.exp(k * x))
    assert fit.ok and fit.n == 6
    # The exponential is anchored at the first x (x0 = 0 here), so a is y(0).
    assert fit.derived["x0"] == 0.0
    assert fit.params["a"] == pytest.approx(a, rel=1e-6)
    assert fit.params["k"] == pytest.approx(k, rel=1e-6)
    assert fit.r2 == pytest.approx(1.0, abs=1e-6)
    assert fit.y_curve == pytest.approx((a * np.exp(k * np.asarray(fit.x_curve))).tolist(), rel=1e-6)
    assert fit.derived["doubling_time"] == pytest.approx(math.log(2) / k, rel=1e-6)


@pytest.mark.unit
def test_fit_curve_exponential_r2_on_original_scale_for_noisy_data():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 4, 30)
    y = 1.5 * np.exp(0.5 * x) * (1.0 + rng.normal(0, 0.05, x.size))
    fit = fit_curve("exponential", x, y)
    assert fit.ok and 0.9 < fit.r2 <= 1.0


@pytest.mark.unit
@pytest.mark.parametrize("n", [1, 2])
def test_fit_curve_linear_on_two_points_or_fewer_is_no_fit(n):
    # A line through 2 points has no residual degree of freedom (no R², no CI).
    fit = fit_curve("linear", [0.0, 1.0][:n], [1.0, 2.0][:n])
    assert not fit.ok
    assert fit.message.startswith("Linear needs at least 3 points") and f"got {n}" in fit.message


@pytest.mark.unit
def test_fit_curve_linear_all_equal_x_is_no_fit():
    fit = fit_curve("linear", [3.0, 3.0, 3.0], [1.0, 2.0, 3.0])
    assert not fit.ok and "distinct x values" in fit.message
    assert fit.params == {}


@pytest.mark.unit
def test_fit_curve_exponential_fits_every_point_including_non_positive_y():
    # Regression: the old log-linear fit dropped y <= 0 silently (16 of 50 points)
    # and returned k = -0.051 for a true -0.080. NLS uses every point.
    rng = np.random.default_rng(3)
    x = np.linspace(0, 49, 50)
    y = np.exp(-0.08 * x) + rng.normal(0, 0.03, x.size)
    assert (y <= 0).sum() > 0
    fit = fit_curve("exponential", x, y)
    assert fit.ok and fit.n == 50 and fit.excluded == []
    assert fit.params["k"] == pytest.approx(-0.08, rel=0.05)
    assert "half_time" in fit.derived


@pytest.mark.unit
def test_fit_curve_exponential_on_two_points_is_no_fit():
    fit = fit_curve("exponential", [0.0, 1.0], [5.0, 1.0])
    assert not fit.ok and fit.model == "exponential"
    assert fit.message.startswith("Exponential needs at least 3 points")


@pytest.mark.unit
def test_fit_curve_exponential_all_equal_x_is_no_fit():
    fit = fit_curve("exponential", [2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert not fit.ok and "distinct x values" in fit.message


@pytest.mark.unit
def test_slope_unit_from_x_and_y_units():
    # A volume-vs-time fit with x in min and y in um^3 reports the slope as um^3/min.
    assert fp.slope_unit("um^3", "min") == "um^3/min"
    assert fp.param_unit("slope", "linear", "um^3", "min") == "um^3/min"
    assert fp.param_unit("intercept", "linear", "um^3", "min") == "um^3"
    _, hours = x_units_to_chart("hours")
    assert fp.param_unit("slope", "linear", "um^3", hours) == "um^3/h"


@pytest.mark.unit
def test_slope_unit_without_an_x_unit_says_per_x_unit():
    # Regression: a volume-vs-intensity slope was labelled the bare "um^3".
    assert fp.slope_unit("um^3", None) == "um^3 per x unit"
    assert fp.slope_unit(None, "min") == "1/min"
    assert fp.slope_unit(None, None) == ""
    assert fp.param_unit("slope", "linear", None, None) == ""


@pytest.mark.unit
def test_param_unit_rates_times_and_levels():
    assert fp.param_unit("k", "exponential", "um^3", "min") == "1/min"
    assert fp.param_unit("doubling_time", "exponential", "um^3", "min") == "min"
    assert fp.param_unit("a", "exponential", "um^3", "min") == "um^3"
    assert fp.param_unit("ec50", "hill4", None, None) == ""
    assert fp.param_unit("mu", "gompertz", "objects", "h") == "objects/h"
    assert fp.param_unit("slope", "boltzmann", "um^3", "min") == "min"
    assert fp.param_unit("hill", "hill4", "um^3", "min") == ""


@pytest.mark.unit
def test_fit_curve_drops_non_finite_pairs():
    fit = fit_curve("linear", [0, 1, 2, math.nan, 3], [1.0, 3.0, 5.0, 10.0, 7.0])
    assert fit.n == 4 and fit.excluded == [3]
    assert fit.params["slope"] == pytest.approx(2.0)
    assert fit.r2 == pytest.approx(1.0)


# ===================================================== selection payloads
@pytest.mark.unit
def test_selection_groups_align_with_selection_xy_and_skip_the_fit_points():
    selected = {
        "points": [
            {"x": 1, "y": 2, "customdata": [100, 0, "G1", 2]},
            {"x": "a", "y": 3, "customdata": [100, 1, "S", 3]},  # non-numeric x: dropped
            {"x": 2, "y": 3, "customdata": [None, None, fp.FIT_POINT_TAG, None]},  # a fit's own marker
            {"x": 3, "y": 4, "customdata": [200, 1, None, 4]},
            {"x": 4, "y": 5},
        ]
    }
    xs, ys = fp.selection_xy(selected, "area", "volume")
    assert xs == [1.0, 3.0, 4.0] and ys == [2.0, 4.0, 5.0]
    assert fp._selection_groups(selected) == ["G1", None, None]
    assert fp._selection_frames(selected) == [0.0, 1.0, None]
    assert fp._selection_groups(None) == []


# ===================================================== context guard
@pytest.mark.unit
def test_fit_context_carries_the_color_column():
    ctx = fp.fit_context("S0", "line", "timepoint", "volume", "k", 3, color_by="predicted_class")
    assert ctx["color"] == "predicted_class" and ctx["y"] == ["volume"] and ctx["store_rev"] == 3
    assert fp.fit_context("S0", "line", "timepoint", "volume", "k")["color"] is None


@pytest.mark.unit
def test_fit_context_change_color_stales_only_grouped_fits():
    pooled = {**_ctx(), "group_by": None}
    grouped = {**_ctx(), "group_by": "predicted_class"}
    recoloured = _ctx(color="scene_key")
    assert fp.fit_context_change(pooled, recoloured) is None
    assert fp.fit_context_change(grouped, recoloured) == "Color by changed"
    assert fp.fit_context_change(grouped, _ctx()) is None
    # A view change is still named first.
    assert fp.fit_context_change(grouped, _ctx(y=["area"], color=None)) == "Y changed"


@pytest.mark.unit
def test_fit_filter_key_remembers_the_filters_without_the_track_selection():
    spec = build_filter_spec("S0", [100, 200], ["M"], None, None, None)
    key = fp.fit_filter_key(spec)
    remembered = fp.filter_spec_for_key(key)
    assert remembered is not None and remembered.track_ids == () and remembered.classes == ("M",)
    assert fp.filter_spec_for_key("no-such-key") is None
    assert fp.filter_spec_for_key("") is None


@pytest.mark.unit
def test_fit_view_problem_needs_a_numeric_x_and_one_y():
    assert fp.fit_view_problem(_ctx()) is None
    assert "numeric X axis" in fp.fit_view_problem(_ctx(chart_type="box"))
    assert "numeric X axis" in fp.fit_view_problem(None)
    assert "one Y feature" in fp.fit_view_problem(_ctx(y=["volume", "area"]))


# ===================================================== settings, options, points
@pytest.mark.unit
def test_fit_settings_normalises_unknown_values():
    s = fp.fit_settings("nope", ["hill4", "bogus", "hill4", "lowess"], "x", "y", "z", 1, 0, "q", "abc")
    assert s == {
        "mode": fp.SELECTION_MODE,
        "models": ["hill4", "lowess"],
        "points": "selection",
        "aggregate": "none",
        "group": "pooled",
        "robust": True,
        "exclude_outliers": False,
        "ci_method": "wald",
        "confidence": 0.95,
        # The Dose-response and Time course choices (test_fit_panel_modes.py) at their defaults.
        "dose_column": None,
        "dose_group": None,
        "dose_readout": "median",
        "dose_normalization": "none",
        "vehicle_asymptote": True,
        "tc_unit": "frame",
        "tc_readout": "count",
        "tc_group": "none",
        "tc_min_points": fp.TRACK_MIN_POINTS,
    }
    assert fp.fit_settings(confidence=2)["confidence"] == 0.999
    assert fp.fit_settings(confidence=0.1)["confidence"] == 0.5
    json.dumps(s)  # it travels in the store


@pytest.mark.unit
def test_fit_settings_survive_a_hand_edited_preset():
    """Regression: a hand-edited fit block was promised to fall back to the defaults, but int(inf)
    raised OverflowError (a 500 on loading the preset), a list Histogram choice was unhashable, a
    number of models was not iterable, and a NaN confidence passed through to FitOptions, which
    refuses it at Fit."""
    block = json.loads(
        '{"mode": "time_course", "tc_min_points": 1e999, "confidence": NaN, "track_param": ["linear:slope"], '
        '"models": 5}'
    )
    values = dict(zip((k for k, _c, _p in fp.FIT_CONTROLS), fp.fit_controls_from_settings(block), strict=True))
    assert values["tc_min_points"] == fp.TRACK_MIN_POINTS and values["confidence"] == 0.95
    assert values["track_param"] == fp.TRACK_PARAMS[0][0] and values["models"] == list(fp.GROWTH_FIT_MODELS)
    assert fp.fit_settings(models=["linear", {"x": 1}])["models"] == ["linear"]
    fp.fit_options(fp.fit_settings(confidence=float("nan")), 1)  # a valid FitOptions


@pytest.mark.unit
def test_fit_options_caps_bootstrap_and_curve_points():
    s = fp.fit_settings(ci_method="bootstrap", robust=True, exclude_outliers=True, confidence=0.9)
    few = fp.fit_options(s, 3)
    assert few.ci_method == "bootstrap" and few.robust and few.exclude_outliers and few.confidence == 0.9
    assert few.n_curve == fp.CURVE_POINTS
    many = fp.fit_options(s, fp.BOOTSTRAP_MAX_FITS + 1)
    assert many.ci_method == "wald" and many.n_curve == fp.CURVE_POINTS_MANY


@pytest.mark.unit
def test_selection_frame_rescales_timepoint_frames_to_the_current_units():
    retained = {"xs": [0.0, 1.0, 2.0], "ys": [5.0, 6.0, 7.0], "frames": [0.0, 1.0, 2.0], "groups": ["a", "b", "a"]}
    minutes = fp.selection_frame(retained, "timepoint", 10.0)
    assert minutes["x"].tolist() == [0.0, 10.0, 20.0] and minutes["group"].tolist() == ["a", "b", "a"]
    # Another X keeps the plotted x; a selection without groups gets None groups.
    other = fp.selection_frame({"xs": [1.0, 2.0], "ys": [3.0, 4.0]}, "area", 10.0)
    assert other["x"].tolist() == [1.0, 2.0] and other["group"].tolist() == [None, None]
    assert len(fp.selection_frame(None, "area")) == 0


@pytest.mark.unit
def test_aggregate_points_count_median_and_mean_per_group_and_x():
    frame = pd.DataFrame(
        {"x": [0, 0, 1, 1, 1, "bad"], "y": [1.0, 3.0, 2.0, 4.0, np.nan, 9.0], "group": ["a", "a", "a", "b", "b", "a"]}
    )
    assert fp.aggregate_points(frame, "none") is frame
    count = fp.aggregate_points(frame, "count")
    assert count.to_dict("records") == [
        {"x": 0.0, "y": 2, "group": "a"},
        {"x": 1.0, "y": 1, "group": "a"},
        {"x": 1.0, "y": 2, "group": "b"},
    ]
    assert fp.aggregate_points(frame, "median")["y"].tolist() == [2.0, 2.0, 4.0]
    assert fp.aggregate_points(frame, "mean")["y"].tolist() == [2.0, 2.0, 4.0]
    pooled = fp.aggregate_points(frame.assign(group=None), "count")
    assert pooled["y"].tolist() == [2, 3] and pooled["group"].isna().all()
    with pytest.raises(ValueError, match="Unknown aggregate"):
        fp.aggregate_points(frame, "sum")


@pytest.mark.unit
def test_store_frame_reads_every_filtered_object_and_scales_time():
    store = _FakeStore(_growth_frame(frames=5))
    spec = build_filter_spec("S0", None, None, None, None, None)
    frame, truncated = fp.store_frame(store, "S0", spec, "timepoint", "volume", "predicted_class", scale=0.5)
    assert not truncated and len(frame) == len(store.frame)
    assert frame["x"].max() == 2.0  # frame 4 at 0.5 h per frame
    assert set(frame["group"]) == {"G1", "S"}
    assert store.calls[0]["scene"] == "S0" and store.calls[0]["spec"] is spec
    capped, truncated = fp.store_frame(store, "S0", spec, "timepoint", "volume", None, limit=10)
    assert truncated and len(capped) == 10 and capped["group"].isna().all()


@pytest.mark.unit
def test_model_select_data_offers_every_model_grouped_by_family():
    from bfs2.analytics.curve_fits import MODELS

    data = fp.model_select_data()
    assert [g["group"] for g in data] == ["General", "Dose-response", "Growth", "Smoother"]
    offered = [item["value"] for g in data for item in g["items"]]
    assert sorted(offered) == sorted(MODELS)
    for name in ("linear", "exponential", "hill4", "hill3", "log_linear", "poly2", "poly3", "power"):
        assert name in offered
    for name in ("michaelis_menten", "gompertz", "logistic_growth", "boltzmann", "lowess"):
        assert name in offered
    assert set(fp.DEFAULT_FIT_MODELS) <= set(offered)


# ===================================================== fit_request
@pytest.mark.unit
def test_fit_request_fits_one_curve_per_colour_group_in_the_chart_colours():
    # Regression: the old fit pooled every class into one orange line.
    entries = _fit(_settings(models=["hill4"], group="color"))
    assert [e["group"] for e in entries] == ["G1", "M", "S"]
    assert [e["context"]["line_color"] for e in entries] == [COLORS["G1"], COLORS["M"], COLORS["S"]]
    for entry, ec50 in zip(entries, (5, 12, 8), strict=True):
        assert entry["ok"] and entry["best"]
        assert entry["derived"]["ec50"] == pytest.approx(ec50, rel=0.25)
        assert 0 < entry["params"]["bottom"] < entry["params"]["top"] < 120
        assert entry["context"]["group_by"] == "predicted_class"


@pytest.mark.unit
def test_fit_request_pooled_fits_every_model_once_in_model_colours():
    entries = _fit(_settings(models=["linear", "poly2"]))
    assert [(e["group"], e["model"]) for e in entries] == [(None, "linear"), (None, "poly2")]
    assert [e["context"]["line_color"] for e in entries] == list(fp.POOLED_COLORS[:2])
    assert sum(e["best"] for e in entries) == 1
    ctx = entries[0]["context"]
    assert ctx["group_by"] is None and ctx["source"] == "selected points" and ctx["n_points"] == 60
    assert ctx["request"]["models"] == ["linear", "poly2"] and ctx["y_unit"] is None


@pytest.mark.unit
def test_fit_request_refuses_with_a_message_naming_what_to_change():
    def err(**kw):
        out = _fit(**kw)
        assert len(out) == 1 and "error" in out[0]
        return out[0]["error"]

    assert "at least one model" in err(settings=_settings(models=[]))
    assert "numeric X axis" in err(chart=_ctx(chart_type="box"))
    assert "one Y feature" in err(chart=_ctx(y=["volume", "area"]))
    assert err(retained={"xs": [], "ys": []}).startswith("Box/lasso-select points first")
    assert "another view (Y changed)" in err(chart=_ctx(y=["area"]))
    recoloured = _selection(context=_ctx(color="scene_key"))
    assert "Color by changed" in err(settings=_settings(group="color"), retained=recoloured)
    assert "needs a Color by column" in err(settings=_settings(group="color"), chart=_ctx(color=None))
    assert "plate map" in err(settings=_settings(mode=fp.DOSE_RESPONSE_MODE))
    many = _selection(n=fp.MAX_FIT_GROUPS * 3 + 3, groups=[f"g{i}" for i in range(fp.MAX_FIT_GROUPS + 1)])
    assert f"at most {fp.MAX_FIT_GROUPS}" in err(settings=_settings(group="color"), retained=many)


@pytest.mark.unit
def test_fit_request_counts_every_filtered_object_per_frame_for_growth():
    # Gate: exponential growth of objects per frame. Every object counts, not
    # only the tracks the chart plots, and minutes follow the X-units toggle.
    store = _FakeStore(_growth_frame(rate=0.1, frames=30))
    spec = build_filter_spec("S0", None, None, None, None, None)
    chart = fp.fit_context("S0", "line", "timepoint", ["volume"], fp.fit_filter_key(spec), 0)
    settings = _settings(models=["exponential", "linear"], points="all", aggregate="count")
    entries = fp.fit_request(store, None, settings, None, chart, x_units="minutes", interval_min=5.0)
    exp = next(e for e in entries if e["model"] == "exponential")
    assert exp["ok"] and exp["best"] and exp["n"] == 30
    assert exp["params"]["k"] == pytest.approx(0.1 / 5.0, rel=0.03)  # per minute
    assert exp["derived"]["doubling_time"] == pytest.approx(5.0 * math.log(2) / 0.1, rel=0.03)
    ctx = exp["context"]
    assert ctx["x_unit"] == "min" and ctx["y_unit"] == "objects" and ctx["aggregate"] == "count"
    assert ctx["source"] == "filtered objects" and ctx["n_points"] == len(store.frame)
    assert len(exp["x_used"]) == 30  # aggregated fits keep their (few) points for the overlay
    assert store.calls[0]["spec"] == fp.filter_spec_for_key(chart["filters"])


@pytest.mark.unit
def test_fit_request_all_objects_waits_for_known_filters():
    out = fp.fit_request(_FakeStore(_growth_frame()), None, _settings(points="all"), None, _ctx(filters="unseen"))
    assert "filters are not known yet" in out[0]["error"]


@pytest.mark.unit
def test_fit_request_exponential_uses_every_selected_point():
    # Regression: the old exponential silently dropped the non-positive y of a selection.
    rng = np.random.default_rng(3)
    x = np.linspace(0, 49, 50)
    y = np.exp(-0.08 * x) + rng.normal(0, 0.03, x.size)
    retained = {"xs": x.tolist(), "ys": y.tolist(), "context": _ctx()}
    (entry,) = _fit(_settings(models=["exponential"]), retained)
    assert entry["n"] == 50 and entry["params"]["k"] == pytest.approx(-0.08, rel=0.05)


@pytest.mark.unit
def test_fit_entries_are_slim_and_resolve_to_the_full_fits():
    entries = _fit(_settings(models=["linear", "lowess"]))
    for entry in entries:
        assert not {"cov", "excluded", "x_used", "y_used", "residuals"} & set(entry)
        assert all(v == float(f"{v:.6g}") for v in entry["y_curve"])  # rounded for the store
        json.dumps(entry)
        CurveFit.from_dict(entry)  # still a CurveFit payload
    full = fp.fit_run(entries[0]["context"]["run"])
    assert full is not None and len(full) == 2
    assert len(full[entries[0]["context"]["index"]].x_used) == 60
    assert fp.fit_run("gone") is None and fp.fit_run(None) is None


@pytest.mark.unit
def test_fit_runs_are_bounded():
    first = _fit()[0]["context"]["run"]
    for _ in range(fp._FIT_RUNS_MAX):
        _fit()
    assert fp.fit_run(first) is None


@pytest.mark.unit
def test_96_groups_of_4pl_fit_within_the_cpu_budget_server_side():
    # Gate: 96 groups of 4PL < 1 s server-side (0.38 s on the dev box). Asserted on CPU time,
    # best of 3, because xdist load inflates the wall time; the CPU time reached 1.0 s at
    # -n 32 with hyper-threaded siblings busy, and 2.5 s still fails a 10x regression (3.8 s).
    groups = [f"well{i:02d}" for i in range(96)]
    rng = np.random.default_rng(0)
    xs, ys, gs = [], [], []
    doses = np.geomspace(0.01, 100, 9)
    for g in groups:
        ec50 = 10 ** rng.uniform(-1, 1)
        for _ in range(3):
            xs += doses.tolist()
            ys += (_hill(doses, 10, 100, ec50, 1.2) + rng.normal(0, 4, doses.size)).tolist()
            gs += [g] * doses.size
    retained = {"xs": xs, "ys": ys, "groups": gs, "context": _ctx()}
    cpu = math.inf
    for _ in range(3):
        wall0, cpu0 = time.perf_counter(), time.process_time()
        entries = _fit(_settings(models=["hill4"], group="color"), retained)
        cpu, wall = min(cpu, time.process_time() - cpu0), time.perf_counter() - wall0
    assert len(entries) == 96 and all(e["ok"] for e in entries)
    assert cpu < 2.5 * _CPU_BUDGET_SCALE, f"96 groups of 4PL took {cpu:.2f} s of CPU"
    # The reported duration is the fit's own wall time in seconds: inside the call's.
    assert 0 <= entries[0]["context"]["seconds"] <= wall + 0.001
    assert len(entries[0]["x_curve"]) == fp.CURVE_POINTS_MANY  # many fits draw coarser curves


# ===================================================== drawing
def _entry(model="linear", group=None, ok=True, best=False, **context) -> dict:
    return {
        "model": model,
        "group": group,
        "ok": ok,
        "best": best,
        "n": 10,
        "r2": 0.9,
        "params": {"intercept": 1.0, "slope": 2.0},
        "ci_low": {"intercept": 0.5, "slope": 1.5},
        "ci_high": {"intercept": 1.5, "slope": 2.5},
        "flags": [],
        "x_curve": [0.0, 1.0, 2.0],
        "y_curve": [1.0, 3.0, 5.0],
        "band_low": [0.5, 2.5, 4.5],
        "band_high": [1.5, 3.5, 5.5],
        "context": {**_ctx(), "line_color": "#123456", "y_span": [0.0, 6.0], **context},
    }


@pytest.mark.unit
def test_style_fit_entries_draws_the_best_solid_and_hides_or_dashes_the_rest():
    entries = [
        _entry("linear", "G1", best=True),
        _entry("poly2", "G1"),
        _entry("lowess", "G1"),
        _entry("hill4", "G1", ok=False),
        {"error": "x", "context": _ctx()},
    ]
    best_only = fp.style_fit_entries(entries)
    assert [e.get("context", {}).get("draw") for e in best_only[:4]] == ["solid", "", "dot", ""]
    assert [e["context"]["band"] for e in best_only[:4]] == [True, False, False, False]
    assert best_only[4] == entries[4]
    every = fp.style_fit_entries(entries, best_only=False, bands=False)
    assert [e["context"]["draw"] for e in every[:4]] == ["solid", "dash", "dot", ""]
    assert not any(e["context"]["band"] for e in every[:4])


@pytest.mark.unit
def test_style_fit_entries_draws_a_group_without_a_ranked_best():
    # A single line through 3 points is a fit but too few points to rank: still drawn.
    (styled,) = fp.style_fit_entries([_entry("linear", None)])
    assert styled["context"]["draw"] == "dash" and styled["context"]["band"]


def _figure():
    import plotly.graph_objects as go

    return go.Figure(go.Scatter(x=[0, 1, 2], y=[1, 3, 5], mode="markers", name="volume"))


@pytest.mark.unit
def test_overlay_draws_each_fit_in_its_colour_with_a_band():
    fig = _figure()
    fits = fp.style_fit_entries(
        [_entry("linear", "G1", best=True), _entry("linear", "S", best=True, line_color="#abcdef")]
    )
    fp._overlay_fits(fig, fits, _ctx())
    lines = [t for t in fig.data if t.name.startswith("fit · ")]
    bands = [t for t in fig.data if t.name.startswith("fit band · ")]
    assert [t.line.color for t in lines] == ["#123456", "#abcdef"]
    assert all(t.line.dash == "solid" for t in lines)
    assert [t.fillcolor for t in bands] == ["rgba(18,52,86,0.15)", "rgba(171,205,239,0.15)"]
    assert all(t.hoverinfo == "skip" and t.customdata is None for t in [*lines, *bands])
    # Short legend names (the chart's own legend shares the space); the headline is in the box.
    assert [t.name for t in lines] == ["fit · Linear · G1", "fit · Linear · S"]
    assert all(t.showlegend for t in lines)
    assert "Linear · G1 · slope 2 [1.5–2.5]" in fig.layout.annotations[0].text


@pytest.mark.unit
def test_overlay_on_a_webgl_chart_draws_the_curves_in_webgl_on_top():
    import plotly.graph_objects as go

    fig = go.Figure(go.Scattergl(x=[0, 1, 2], y=[1, 3, 5], mode="markers", name="volume"))
    fp._overlay_fits(fig, fp.style_fit_entries([_entry(best=True)]), _ctx())
    overlays = [t for t in fig.data if (t.name or "").startswith("fit")]
    assert overlays and all(isinstance(t, go.Scattergl) for t in overlays)
    assert fig.data[0].name == "volume"  # the data stays first, the curves draw over it


@pytest.mark.unit
def test_overlay_leaves_the_legend_to_the_chart_when_many_fits_are_drawn():
    many = fp.style_fit_entries([_entry(group=f"g{i}", best=True) for i in range(fp.LEGEND_MAX_FITS + 1)])
    fig = _figure()
    fp._overlay_fits(fig, many, _ctx())
    assert not any(t.showlegend for t in fig.data if t.name.startswith("fit · "))
    poly = fp._legend_name({"model": "poly2", "group": None})
    assert poly == "fit · Poly2" and fp._legend_name({"model": "hill4", "group": "M"}) == "fit · 4PL · M"


@pytest.mark.unit
def test_overlay_skips_fits_made_on_another_view():
    # Gate: no stale fits after a Y change.
    fig = _figure()
    fp._overlay_fits(fig, fp.style_fit_entries([_entry(best=True)]), _ctx(y=["area"]))
    assert len(fig.data) == 1 and not fig.layout.annotations


@pytest.mark.unit
def test_overlay_puts_a_count_fit_on_a_secondary_axis_with_tagged_points():
    entry = _entry("exponential", None, best=True, aggregate="count", x="timepoint", run="r1")
    entry.update(params={"a": 2.0, "k": 0.1}, x_used=[0.0, 1.0, 2.0], y_used=[2.0, 2.2, 2.4])
    fig = _figure()
    fp._overlay_fits(fig, fp.style_fit_entries([entry]), _ctx(x="timepoint"))
    overlays = fig.data[1:]
    assert {t.yaxis for t in overlays} == {"y2"}
    points = next(t for t in overlays if t.name.startswith("fit points"))
    assert points.customdata[0][2] == fp.FIT_POINT_TAG
    assert fig.layout.yaxis2.overlaying == "y" and fig.layout.yaxis2.title.text == "objects per timepoint"


@pytest.mark.unit
def test_overlay_gives_a_count_fit_its_own_axis_beside_a_dual_axis_chart():
    """Regression: a count fit went onto y2 even when a two-Y chart's second feature held it: the
    overlay retitled that axis "objects per timepoint" and drew the counts on the feature's scale."""
    import plotly.graph_objects as go

    fig = go.Figure(
        [
            go.Scatter(x=[0, 1, 2], y=[1, 3, 5], name="volume"),
            go.Scatter(x=[0, 1, 2], y=[50, 70, 90], name="area", yaxis="y2"),
        ]
    )
    fig.update_layout(yaxis2={"title": "area", "overlaying": "y", "side": "right"})
    # A count per frame (Time course) does not use Y, so it stays current when a second Y is added.
    entry = _entry(
        "exponential", None, best=True, aggregate="count", x="timepoint", mode=fp.TIME_COURSE_MODE, uses_y=False
    )
    entry.update(params={"a": 2.0, "k": 0.1})
    chart = _ctx(x="timepoint", chart_type="line", y=["volume", "area"])
    fp._overlay_fits(fig, fp.style_fit_entries([entry]), chart)
    curve = next(t for t in fig.data if t.name.startswith("fit · "))
    assert curve.yaxis == "y3" and fig.layout.yaxis2.title.text == "area"
    assert fig.layout.yaxis3.title.text == "objects per timepoint" and fig.layout.yaxis3.overlaying == "y"
    assert fig.layout.xaxis.domain[1] < fig.layout.yaxis3.position


@pytest.mark.unit
def test_trellis_charts_refuse_curve_fits():
    """Regression: a trellis was a fit chart, but its panels are subplots (x2/y2, ...) and the overlay
    draws on x/y, so a fit of points lassoed in panel 3 was drawn in panel 1, and a count fit's
    secondary axis took over panel 2's y axis (overlaying it onto panel 1)."""
    trellis = _ctx(chart_type="trellis")
    assert "one plot" in fp.fit_view_problem(trellis)
    out = _fit(retained=_selection(context=trellis), chart=trellis)
    assert len(out) == 1 and "switch the chart to scatter or line" in out[0]["error"]


@pytest.mark.unit
def test_overlay_annotates_at_most_two_fits():
    two = fp.style_fit_entries([_entry(group="a", best=True), _entry(group="b", best=True)])
    fig = _figure()
    fp._overlay_fits(fig, two, _ctx())
    (note,) = fig.layout.annotations
    assert note.name == "fit-stats" and note.text.count("<b>") == 2 and "y = intercept + slope*x" in note.text
    fig = _figure()
    fp._overlay_fits(fig, fp.style_fit_entries([*two, _entry(group="c", best=True)]), _ctx())
    assert not fig.layout.annotations


@pytest.mark.unit
def test_overlay_clips_a_runaway_band_to_the_data_range():
    entry = _entry(best=True)
    entry.update(band_low=[-1e9, 2.5, 4.5], band_high=[1e9, 3.5, 5.5])
    fig = _figure()
    fp._overlay_fits(fig, fp.style_fit_entries([entry]), _ctx())
    band = next(t for t in fig.data if t.name.startswith("fit band"))
    # y_span [0, 6] plus 10% either side, so the band cannot stretch the Y axis.
    assert max(band.y) == pytest.approx(6.6) and min(band.y) == pytest.approx(-0.6)


# ===================================================== table, status, residuals
@pytest.mark.unit
def test_fit_table_rows_explain_flags_and_mark_the_best():
    entries = fp.style_fit_entries(_fit(_settings(models=["hill4", "linear"], group="color")))
    rows = fp.fit_table_rows([*entries, {"error": "x"}])
    assert len(rows) == 6
    best = [r for r in rows if r["best"]]
    assert {r["group"] for r in best} == {"G1", "S", "M"} and all(r["model"] == "hill4" for r in best)
    assert best[0]["key"].startswith("EC50 ") and "log_ec50" in best[0]["params"]
    entry = _entry()
    entry["flags"] = ["param_at_bound:hill", "no_dose_effect"]
    code, sentence = fp.fit_table_rows([entry])[0]["flags"][0]
    assert code == "param_at_bound:hill" and "'hill'" in sentence


@pytest.mark.unit
def test_fit_status_text_hint_error_summary_and_previous_fits():
    assert fp.fit_status_text([]) == fp._HINT
    assert fp.fit_status_text([{"error": "No points."}]) == "No points."
    entries = fp.style_fit_entries(_fit(_settings(models=["hill4", "linear"], group="color")))
    text = fp.fit_status_text(entries)
    assert text.startswith("Fitted 2 model(s) to 60 selected points in 3 group(s)")
    assert "Best by AICc: G1: 4PL (Hill), M: 4PL (Hill), S: 4PL (Hill)." in text
    # Regression: an error on a later Fit used to leave the old status in place.
    later = fp.fit_status_text([*entries, {"error": "Pick at least one model, then fit."}])
    assert later == "Pick at least one model, then fit. The previous fits stay drawn."


@pytest.mark.unit
def test_residual_figure_has_a_trace_per_drawn_fit_and_a_zero_line():
    entries = fp.style_fit_entries(_fit(_settings(models=["hill4", "linear"], group="color")))
    fig = fp.residual_figure(entries)
    assert len(fig.data) == 3 and {t.marker.color for t in fig.data} == set(COLORS.values())
    assert len(fig.data[0].x) == 20 and fig.layout.shapes[0].y0 == 0
    forgotten = [{**e, "context": {**e["context"], "run": "gone"}} for e in entries]
    assert "no longer in memory" in fp.residual_figure(forgotten).layout.annotations[0].text


@pytest.mark.unit
def test_export_fit_entries_writes_the_files_and_returns_the_zip(tmp_path):
    entries = fp.style_fit_entries(_fit(_settings(models=["hill4", "linear"], group="color")))
    export, out_dir = fp.export_fit_entries(entries, str(tmp_path))
    assert Path(out_dir).parent == tmp_path / "visualizations" / "exports"
    names = {p.name for p in Path(out_dir).iterdir()}
    assert {"README.txt", "fits.csv", "points.csv", "prism_xy.csv", "settings.json"} <= names
    fits_csv = pd.read_csv(Path(out_dir) / "fits.csv")
    assert len(fits_csv) == 6 and set(fits_csv["group"]) == {"G1", "S", "M"}
    assert len(pd.read_csv(Path(out_dir) / "points.csv")) == 60
    settings = json.loads((Path(out_dir) / "settings.json").read_text(encoding="utf-8"))["settings"]
    assert settings["models"] == ["hill4", "linear"] and settings["group_by"] == "predicted_class"
    with zipfile.ZipFile(BytesIO(export.zip_bytes())) as archive:
        assert set(archive.namelist()) == names
    assert b"\r\n" not in (Path(out_dir) / "fits.csv").read_bytes()


@pytest.mark.unit
def test_export_readme_names_the_ci_method_that_ran(tmp_path):
    """Regression: above BOOTSTRAP_MAX_FITS fits the card fits Wald CIs, but the export wrote the
    request's ci_method, so the README described bootstrap percentile intervals that never ran."""
    groups = [f"g{i:02d}" for i in range(fp.BOOTSTRAP_MAX_FITS + 1)]
    entries = _fit(
        _settings(models=["linear"], group="color", ci_method="bootstrap"), _selection(4 * len(groups), groups=groups)
    )
    assert entries[0]["context"]["bootstrap_capped"]
    readme = fp.export_fit_entries(entries, str(tmp_path))[0].files["README.txt"].decode("utf-8")
    assert "Wald intervals" in readme and "bootstrap percentile" not in readme
    few = _fit(_settings(models=["linear"], ci_method="bootstrap"))  # one fit: bootstrap ran
    readme = fp.export_fit_entries(few, str(tmp_path))[0].files["README.txt"].decode("utf-8")
    assert "bootstrap percentile" in readme


@pytest.mark.unit
def test_export_fit_entries_refuses_nothing_and_survives_a_forgotten_run(tmp_path):
    with pytest.raises(ValueError, match="no fits to export"):
        fp.export_fit_entries([{"error": "x"}], str(tmp_path))
    entries = _fit(_settings(models=["linear"]))
    forgotten = [{**e, "context": {**e["context"], "run": "gone"}} for e in entries]
    export, _ = fp.export_fit_entries(forgotten, str(tmp_path))
    assert b"results only" in export.files["settings.json"]


# ===================================================== callbacks
def _write_project(root: Path) -> None:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 40
    pd.DataFrame(
        {
            "scene_id": ["S0"] * n,
            "timepoint": [0] * n,
            "object_id": list(range(1, n + 1)),
            "volume": rng.uniform(100, 900, n),
            "area": rng.uniform(1, 9, n),
        }
    ).to_parquet(feat / "features.parquet")
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * n,
            "timepoint": [0] * n,
            "object_id": list(range(1, n + 1)),
            "predicted_class": [("G1", "S", "M")[i % 3] for i in range(n)],
            "confidence": [0.9] * n,
        }
    ).to_csv(cls / "predictions.csv", index=False)


def _build(tmp_path: Path):
    from bfs2.ui.dashboard.app import build_dash_app

    _write_project(tmp_path)
    return build_dash_app(TrackDataStore(discover_sources(tmp_path)), DashboardConfig(project_root=str(tmp_path)))


def _no_update():
    from dash import no_update

    return no_update


def _callback(output: str, *, duplicate: bool = False):
    """The server callback writing ``output`` (its ``allow_duplicate`` twin when ``duplicate``)."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in GLOBAL_CALLBACK_MAP.items():
        if "callback" not in entry:
            continue
        single = key.startswith(f"{output}@") if duplicate else key == output
        if single or (not duplicate and key.startswith("..") and f"..{output}.." in key):
            return entry["callback"].__wrapped__
    raise LookupError(output)


def _call(fn, trigger: str, **kwargs):
    """Call a callback with ``ctx.triggered`` set; parameters not named are ``None``."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    params = inspect.signature(fn).parameters
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": None}]))
    try:
        return fn(**{name: kwargs.get(name) for name in params})
    finally:
        context_value.reset(token)


def _find(node, comp_id):
    if getattr(node, "id", None) == comp_id:
        return node
    children = getattr(node, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and not isinstance(child, str):
            found = _find(child, comp_id)
            if found is not None:
                return found
    return None


@pytest.mark.unit
@needs_dash
def test_card_layout_has_the_mode_control_model_select_and_fit_button(tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context

    _write_project(tmp_path)
    vctx = build_viewer_context(TrackDataStore(discover_sources(tmp_path)), DashboardConfig(project_root=str(tmp_path)))
    (card,) = fp.components(vctx)
    mode = _find(card, "dv-fit-mode")
    assert mode.value == fp.SELECTION_MODE
    # No dose column in this project yet: the store-rev refresh enables the mode when one appears.
    assert {"value": fp.DOSE_RESPONSE_MODE, "label": "Dose-response", "disabled": True} in mode.data
    assert _find(card, "dv-fit-models").value == list(fp.DEFAULT_FIT_MODELS)
    assert _find(card, "dv-fit-run").children == "Fit"
    for cid in ("dv-fit-points", "dv-fit-group", "dv-fit-aggregate", "dv-fit-residuals", "dv-fit-download"):
        assert _find(card, cid) is not None, cid


@pytest.mark.unit
@needs_dash
def test_run_callback_fits_restyles_refits_on_units_and_clears(tmp_path):
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    selection = _selection()
    common = {
        "models": ["hill4", "linear"],
        "points": "selection",
        "group": "color",
        "aggregate": "none",
        "retained": selection,
        "chart_ctx": _ctx(),
        "best_only": True,
        "bands": True,
    }
    fits = _call(run, "dv-fit-run.n_clicks", **common)
    assert len(fits) == 6 and {f["context"]["draw"] for f in fits} == {"solid", ""}
    every = _call(run, "dv-fit-best.checked", **{**common, "fits": fits, "best_only": False})
    assert {f["context"]["draw"] for f in every} == {"solid", "dash"}
    # Units only refit a timepoint X; here X is area, so nothing to do.
    assert _call(run, "dv-x-units.value", **{**common, "fits": fits, "x_units": "minutes"}) is _no_update()
    assert _call(run, "dv-fit-clear.n_clicks", fits=fits) == []


@pytest.mark.unit
@needs_dash
def test_run_callback_refits_a_timepoint_fit_in_the_new_units(tmp_path):
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    chart = _ctx(x="timepoint", chart_type="line")
    frames = [float(t) for t in range(10) for _ in range(2)]
    retained = {"xs": frames, "ys": [2.0 * f + 1 for f in frames], "frames": frames, "context": chart}
    common = {"models": ["linear"], "retained": retained, "chart_ctx": chart, "x_units": "frames", "interval_min": 5.0}
    fits = _call(run, "dv-fit-run.n_clicks", **common)
    assert fits[0]["params"]["slope"] == pytest.approx(2.0)
    minutes = _call(run, "dv-x-units.value", **{**common, "fits": fits, "x_units": "minutes"})
    assert minutes[0]["params"]["slope"] == pytest.approx(0.4) and minutes[0]["context"]["x_unit"] == "min"


def _timepoint_selection(slope: float, chart: dict) -> dict:
    frames = [float(t) for t in range(10) for _ in range(2)]
    return {"xs": frames, "ys": [slope * f + 1 for f in frames], "frames": frames, "context": chart}


@pytest.mark.unit
@needs_dash
def test_units_refit_refits_the_selection_that_was_fitted(tmp_path):
    """Regression: a Frames/Minutes toggle refit the CURRENT retained selection, so a lasso made after
    the fit (without pressing Fit) silently replaced the drawn fit with a fit of other points."""
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    chart = _ctx(x="timepoint", chart_type="line")
    common = {"models": ["linear"], "chart_ctx": chart, "x_units": "frames", "interval_min": 5.0}
    fits = _call(run, "dv-fit-run.n_clicks", retained=_timepoint_selection(2.0, chart), **common)
    newer = _timepoint_selection(9.0, chart)  # lassoed afterwards, never fitted
    minutes = _call(run, "dv-x-units.value", **{**common, "fits": fits, "retained": newer, "x_units": "minutes"})
    assert minutes[0]["params"]["slope"] == pytest.approx(2.0 / 5.0)
    # Fit itself takes the newer selection.
    assert _call(run, "dv-fit-run.n_clicks", retained=newer, **common)[0]["params"]["slope"] == pytest.approx(9.0)


@pytest.mark.unit
@needs_dash
def test_units_refit_refuses_when_the_fitted_selection_was_evicted(tmp_path):
    """Regression (W5-13): once newer Selection fits evicted a run's selection from memory, a units
    refit fell back to the CURRENT selection, so a lasso made since without pressing Fit replaced the
    drawn fit with a fit of other points. It must ask for Fit instead and drop the old-unit fit."""
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    chart = _ctx(x="timepoint", chart_type="line")
    common = {"models": ["linear"], "chart_ctx": chart, "x_units": "frames", "interval_min": 5.0}
    fits = _call(run, "dv-fit-run.n_clicks", retained=_timepoint_selection(2.0, chart), **common)
    for _ in range(fp._FIT_RUNS_MAX):  # other Selection fits (any tab) push this run's selection out
        _call(run, "dv-fit-run.n_clicks", retained=_timepoint_selection(3.0, chart), **common)
    assert fits[0]["context"]["run"] not in fp._FIT_SELECTIONS
    newer = _timepoint_selection(9.0, chart)  # lassoed afterwards, never fitted
    minutes = _call(run, "dv-x-units.value", **{**common, "fits": fits, "retained": newer, "x_units": "minutes"})
    (refused,) = minutes
    assert "press Fit" in refused["error"] and "params" not in refused
    # Fit itself still takes the current selection.
    assert _call(run, "dv-fit-run.n_clicks", retained=newer, **common)[0]["params"]["slope"] == pytest.approx(9.0)


@pytest.mark.unit
@needs_dash
def test_interval_edit_does_not_refit_a_fit_in_frames(tmp_path):
    """Regression: every keystroke in the interval box refit the stored request even in Frames, where
    the interval is not used (a per-track run refit every track for an identical result)."""
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    chart = _ctx(x="timepoint", chart_type="line")
    common = {"models": ["linear"], "retained": _timepoint_selection(2.0, chart), "chart_ctx": chart}
    fits = _call(run, "dv-fit-run.n_clicks", x_units="frames", interval_min=5.0, **common)
    assert _call(run, "dv-interval-min.value", fits=fits, x_units="frames", interval_min=7.0, **common) is _no_update()
    minutes = _call(run, "dv-interval-min.value", fits=fits, x_units="minutes", interval_min=7.0, **common)
    assert minutes[0]["params"]["slope"] == pytest.approx(2.0 / 7.0)


@pytest.mark.unit
@needs_dash
def test_run_callback_keeps_previous_fits_when_a_fit_is_refused(tmp_path):
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    fits = _call(run, "dv-fit-run.n_clicks", models=["linear"], retained=_selection(), chart_ctx=_ctx())
    refused = _call(run, "dv-fit-run.n_clicks", models=[], retained=_selection(), chart_ctx=_ctx(), fits=fits)
    assert refused[:-1] == fits and "at least one model" in refused[-1]["error"]
    assert fp.fit_status_text(refused).endswith("The previous fits stay drawn.")


@pytest.mark.unit
@needs_dash
def test_y_change_clears_the_fits_and_the_status_says_why(tmp_path):
    # Gate: no stale fits after a Y change.
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    fits = _call(run, "dv-fit-run.n_clicks", models=["linear"], retained=_selection(), chart_ctx=_ctx())
    clear = _callback("dv-fit-store.data", duplicate=True)
    cleared = _call(clear, "dv-chart-context.data", chart_ctx=_ctx(y=["area"]), fits=fits)
    assert cleared == [{"error": "Fit cleared: Y changed. Press Fit to fit this view.", "stale": True}]
    status, table, _fig, style, _hist, _hist_style = _call(
        _callback("dv-fit-status.children"), "dv-fit-store.data", fits=cleared
    )
    assert status.startswith("Fit cleared: Y changed") and table == [] and style == {"display": "none"}


@pytest.mark.unit
@needs_dash
def test_box_chart_fit_answers_with_an_error_and_draws_nothing(tmp_path):
    _build(tmp_path)
    run = _callback("dv-fit-store.data")
    out = _call(run, "dv-fit-run.n_clicks", models=["linear"], retained=_selection(), chart_ctx=_ctx(chart_type="box"))
    assert len(out) == 1 and "numeric X axis" in out[0]["error"]
    fig = _figure()
    fp._overlay_fits(fig, out, _ctx(chart_type="box"))
    assert len(fig.data) == 1


@pytest.mark.unit
@needs_dash
def test_render_callback_shows_the_table_and_the_residuals(tmp_path):
    _build(tmp_path)
    fits = fp.style_fit_entries(_fit(_settings(models=["hill4", "linear"], group="color")))
    render = _callback("dv-fit-status.children")
    status, table, fig, style, _hist, hist_style = _call(render, "dv-fit-store.data", fits=fits, show_residuals=True)
    assert status.startswith("Fitted 2 model(s)") and style == {"display": "block"}
    assert len(fig.data) == 3 and table and hist_style == {"display": "none"}
    _status, _table, hidden_fig, hidden, *_hist = _call(render, "dv-fit-store.data", fits=fits, show_residuals=False)
    assert hidden == {"display": "none"} and hidden_fig is _no_update()


@pytest.mark.unit
@needs_dash
def test_export_callback_downloads_the_zip_and_names_the_folder(tmp_path):
    _build(tmp_path)
    export = _callback("dv-fit-download.data")
    fits = fp.style_fit_entries(_fit(_settings(models=["linear"])))
    download, status = _call(export, "dv-fit-export.n_clicks", fits=fits)
    assert download["filename"].startswith("curve_fits_") and download["filename"].endswith(".zip")
    assert status.startswith("Wrote ") and str(tmp_path / "visualizations" / "exports") in status
    nothing, message = _call(export, "dv-fit-export.n_clicks", fits=[])
    assert nothing is _no_update() and "no fits to export" in message


@pytest.mark.unit
@needs_dash
def test_retain_callback_keeps_the_points_groups_and_view(tmp_path):
    _build(tmp_path)
    retain = _callback("dv-fit-selection.data")
    selected = {
        "points": [
            {"x": 1, "y": 2, "customdata": [None, 0, "G1", 2]},
            {"x": 2, "y": 3, "customdata": [None, 0, "S", 3]},
        ]
    }
    kept = _call(retain, "dv-chart.selectedData", selected=selected, chart_ctx=_ctx())
    assert kept == {"xs": [1.0, 2.0], "ys": [2.0, 3.0], "frames": [0.0, 0.0], "groups": ["G1", "S"], "context": _ctx()}
    assert _call(retain, "dv-chart.selectedData", selected=None) is _no_update()
