"""The curve-fit card's Dose-response and Time course modes, saved fit settings and the population line.

Dose-response (P2-06, fit-card half): per-well readouts over every scene of a store with a
plate map, constant/4PL/3PL per compound through ``run_dose_response``, EC50/IC50 with CI.
Time course (P2-09): growth models on per-frame aggregates and one model per track. Results
and settings (P2-08): the per-track table and histogram, the CSV and zip exports, fit
settings in saved views. The population line chart (P1-14) is exposed in the timelapse
modes and drawn by the main chart.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import time
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import plate_map
from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.analytics.track_plots import POPULATION_CHART_TYPE, ChartSpec
from bfs2.ui.dashboard import fit_panel as fp
from bfs2.ui.dashboard.context import make_color_map_fn

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

# GitHub-hosted runners (the public mirror) are shared 2-4 core VMs where these fits take up to
# 1.5x their CPU budget, so the budgets are tripled there: about twice the slowest hosted run seen.
_CPU_BUDGET_SCALE = 3.0 if os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted" else 1.0

VOLUME = "gpu_volume_um3_C0"
TRUTH = {"cmpdA": 0.5, "cmpdB": 5.0}


def _hill(dose, bottom=100.0, top=900.0, ec50=1.0, hill=1.2):
    return bottom + (top - bottom) / (1.0 + (ec50 / dose) ** hill)


# ===================================================== fixtures
def _plate_project(
    root: Path, truth=None, *, falling: bool = False, n_doses: int = 8, objects: int = 12, vehicle: int = 2
) -> Path:
    """One scene per well, each compound a 3-fold dilution series, objects on a 4PL of the dose."""
    truth = truth or TRUTH
    rng = np.random.default_rng(0)
    feats, rows = [], []
    scene = 0
    for compound, ec50 in truth.items():
        doses = [10.0 / 3**k for k in range(n_doses)] + [0.0] * vehicle
        for dose in doses:
            sid = f"P1_S{scene}"
            level = 500.0 if dose == 0 else _hill(dose, ec50=ec50, hill=-1.2 if falling else 1.2)
            if dose == 0:
                level = 900.0 if falling else 100.0
            for obj in range(objects):
                feats.append({"scene_id": sid, "timepoint": 0, "object_id": obj + 1, VOLUME: level + rng.normal(0, 2)})
            rows.append(
                {
                    "scene_id": sid,
                    "Metadata_Plate": "P1",
                    "Metadata_Well": f"{'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[scene // 48]}{scene % 48 + 1:02d}",
                    "Metadata_Compound": compound,
                    "Metadata_Concentration": f"{dose:.6g}",
                    "Metadata_ConcentrationUnit": "uM",
                }
            )
            scene += 1
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feats).to_parquet(feat / "features.parquet")
    plate_map.write_plate_map(plate_map.plate_map_path(root), pd.DataFrame(rows).astype("string"))
    return root


def _plate_store(root: Path, **kw) -> TrackDataStore:
    return TrackDataStore(discover_sources(_plate_project(root, **kw)))


def _growth_project(root: Path, *, rate: float = 0.15, frames: int = 12, tracked: bool = True, scenes=("S0",)) -> Path:
    """Objects per frame grow as 20*exp(rate*t); every object is its own track's member (track = slot)."""
    rng = np.random.default_rng(1)
    feats, links = [], []
    for scene in scenes:
        for t in range(frames):
            n = int(round(20 * math.exp(rate * t)))
            for slot in range(n):
                volume = 500.0 + 25.0 * t + rng.normal(0, 3) + slot * 0.01
                feats.append(
                    {"scene_id": scene, "timepoint": t, "object_id": slot + 1, VOLUME: volume, "cls": "AB"[slot % 2]}
                )
                links.append(
                    {"scene_id": f"Position_{scene}", "timepoint": t, "object_id": slot + 1, "track_id": slot + 1}
                )
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feats).to_parquet(feat / "features.parquet")
    if tracked:
        for scene in scenes:
            trk = root / "tracked" / f"Position_{scene}"
            trk.mkdir(parents=True, exist_ok=True)
            part = pd.DataFrame([r for r in links if r["scene_id"] == f"Position_{scene}"]).assign(parent_id=-1)
            part.to_csv(trk / "object_id_to_track_id.csv", index=False)
    return root


def _growth_store(root: Path, **kw) -> TrackDataStore:
    return TrackDataStore(discover_sources(_growth_project(root, **kw)))


def _ctx(spec: FilterSpec, chart_type="box", x="Metadata_Concentration", y=(VOLUME,), color=None, rev=0) -> dict:
    return fp.fit_context(spec.scene, chart_type, x, list(y), fp.fit_filter_key(spec), rev, color_by=color)


def _dose_settings(**kw) -> dict:
    base = {"dose_column": "Metadata_Concentration", "dose_group": "Metadata_Compound"}
    base.update(kw)
    models = base.pop("models", list(fp.DOSE_FIT_MODELS))
    return fp.fit_settings(fp.DOSE_RESPONSE_MODE, models, **base)


def _tc_settings(models=None, **kw) -> dict:
    return fp.fit_settings(fp.TIME_COURSE_MODE, list(models or fp.GROWTH_FIT_MODELS), **kw)


# ===================================================== settings and the mode default
@pytest.mark.unit
def test_fit_settings_carries_the_dose_and_time_course_choices():
    s = fp.fit_settings(
        "time_course",
        ["exponential"],
        dose_column="(none)",
        dose_group="Metadata_Compound",
        dose_readout="bogus",
        dose_normalization="percent_of_vehicle",
        vehicle_asymptote=None,
        tc_unit="track",
        tc_readout="median",
        tc_group="nope",
        tc_min_points="2",
    )
    assert s["mode"] == fp.TIME_COURSE_MODE and s["dose_column"] is None and s["dose_group"] == "Metadata_Compound"
    assert s["dose_readout"] == "median" and s["dose_normalization"] == "percent_of_vehicle"
    assert s["vehicle_asymptote"] is True and s["tc_unit"] == "track" and s["tc_readout"] == "median"
    assert s["tc_group"] == "none" and s["tc_min_points"] == 3  # at least 3 points per track
    assert fp.fit_settings(tc_min_points="x")["tc_min_points"] == fp.TRACK_MIN_POINTS
    json.dumps(s)


@pytest.mark.unit
def test_fit_settings_round_trip_through_the_controls():
    values = {key: None for key, _cid, _prop in fp.FIT_CONTROLS}
    values.update(mode="dose_response", models=["hill4"], dose_column="Metadata_Concentration", bands=False)
    saved = fp.fit_settings_from_controls(values)
    assert saved["mode"] == "dose_response" and saved["bands"] is False and saved["best_only"] is True
    assert saved["track_param"] == fp.TRACK_PARAMS[0][0] and saved["dose_group"] is None
    restored = fp.fit_controls_from_settings(saved)
    assert len(restored) == len(fp.FIT_CONTROLS)
    by_key = dict(zip((k for k, _c, _p in fp.FIT_CONTROLS), restored, strict=True))
    assert by_key["models"] == ["hill4"] and by_key["dose_group"] == "(none)" and by_key["bands"] is False
    # An empty model list restores the mode's defaults; nothing saved restores nothing.
    empty = dict(
        zip((k for k, _c, _p in fp.FIT_CONTROLS), fp.fit_controls_from_settings({"mode": "time_course"}), strict=True)
    )
    assert empty["models"] == list(fp.GROWTH_FIT_MODELS)
    assert fp.fit_controls_from_settings(None) is None and fp.fit_controls_from_settings({}) is None


@pytest.mark.unit
def test_fit_view_kind_dose_time_and_other():
    doses = ["Metadata_Concentration"]
    assert fp.fit_view_kind("dose_response", "x", doses, False) == "dose"
    assert fp.fit_view_kind("box", "Metadata_Concentration", doses, False) == "dose"
    assert fp.fit_view_kind("dose_response", "x", [], False) == "other"  # no dose column: nothing to fit
    assert fp.fit_view_kind("line", "timepoint", doses, True) == "time"
    assert fp.fit_view_kind(POPULATION_CHART_TYPE, "timepoint", [], True) == "time"
    assert fp.fit_view_kind("line", "timepoint", [], False) == "other"
    assert fp.fit_view_kind("scatter", "area", [], True) == "other"


@pytest.mark.unit
def test_auto_fit_mode_follows_the_chart_until_the_user_picks_a_mode():
    mode, state = fp.auto_fit_mode("dose", fp.SELECTION_MODE, None)
    assert mode == fp.DOSE_RESPONSE_MODE and state == {"kind": "dose", "mode": fp.DOSE_RESPONSE_MODE}
    # Same kind again (a filter re-render): nothing changes.
    assert fp.auto_fit_mode("dose", fp.DOSE_RESPONSE_MODE, state) == (None, state)
    # The chart moves to a view over time: Time course.
    mode, state = fp.auto_fit_mode("time", fp.DOSE_RESPONSE_MODE, state)
    assert mode == fp.TIME_COURSE_MODE
    # The user picks Selection by hand; the next view change keeps it and records it.
    mode, state = fp.auto_fit_mode("other", fp.SELECTION_MODE, state)
    assert mode is None and state == {"kind": "other", "mode": fp.SELECTION_MODE}
    mode, _state = fp.auto_fit_mode("dose", fp.SELECTION_MODE, state)
    assert mode == fp.DOSE_RESPONSE_MODE
    # A first view whose mode already matches only records the kind.
    assert fp.auto_fit_mode("other", fp.SELECTION_MODE, None) == (None, {"kind": "other", "mode": "selection"})


@pytest.mark.unit
def test_models_for_mode_swaps_untouched_defaults_only():
    assert fp.models_for_mode(fp.DOSE_RESPONSE_MODE, list(fp.DEFAULT_FIT_MODELS)) == list(fp.DOSE_FIT_MODELS)
    assert fp.models_for_mode(fp.TIME_COURSE_MODE, []) == list(fp.GROWTH_FIT_MODELS)
    assert fp.models_for_mode(fp.SELECTION_MODE, list(fp.GROWTH_FIT_MODELS)) == list(fp.DEFAULT_FIT_MODELS)
    assert fp.models_for_mode(fp.DOSE_RESPONSE_MODE, list(fp.DOSE_FIT_MODELS)) is None  # already there
    assert fp.models_for_mode(fp.DOSE_RESPONSE_MODE, ["hill5", "linear"]) is None  # hand-built: kept


@pytest.mark.unit
def test_fit_mode_options_disable_what_the_data_cannot_feed():
    opts = {o["value"]: o for o in fp.fit_mode_options(False, True)}
    assert opts[fp.DOSE_RESPONSE_MODE]["disabled"] and not opts[fp.TIME_COURSE_MODE]["disabled"]
    opts = {o["value"]: o for o in fp.fit_mode_options(True, False)}
    assert not opts[fp.DOSE_RESPONSE_MODE]["disabled"] and opts[fp.TIME_COURSE_MODE]["disabled"]


@pytest.mark.unit
def test_fit_row_styles_show_the_rows_of_the_mode():
    sel, dose, time_, frame, track = fp.fit_row_styles(fp.DOSE_RESPONSE_MODE, "frame")
    assert dose == {"display": "block"} and sel == time_ == {"display": "none"}
    sel, dose, time_, frame, track = fp.fit_row_styles(fp.TIME_COURSE_MODE, "track")
    assert time_ == {"display": "block"} and frame == {"display": "none"} and track == {"display": "block"}
    assert fp.fit_row_styles("bogus", None)[0] == {"display": "block"}


# ===================================================== context guard and drawing
@pytest.mark.unit
def test_dose_fit_survives_scene_and_chart_changes_but_not_filters():
    old = {**_ctx(FilterSpec(scene="S0")), "mode": fp.DOSE_RESPONSE_MODE, "scene_free": True, "uses_y": True}
    assert fp.fit_context_change(old, _ctx(FilterSpec(scene="S3"), chart_type="dose_response", x="dose")) is None
    assert fp.fit_context_change(old, _ctx(FilterSpec(scene="S3", classes=("M",)))) == "filters changed"
    assert fp.fit_context_change(old, _ctx(FilterSpec(scene="S0"), y=("area",))) == "Y changed"
    assert fp.fit_context_change({**old, "uses_y": False}, _ctx(FilterSpec(scene="S0"), y=("area",))) is None
    assert fp.fit_context_change(old, _ctx(FilterSpec(scene="S0"), rev=2)) == "classifier changed"
    # Unknown filter keys are never assumed equal.
    assert fp.fit_context_change({**old, "filters": "gone"}, _ctx(FilterSpec(scene="S1"))) == "filters changed"


@pytest.mark.unit
def test_time_course_fit_ignores_the_chart_type_but_not_the_scene():
    spec = FilterSpec(scene="S0")
    old = {**_ctx(spec, "line", "timepoint"), "mode": fp.TIME_COURSE_MODE, "uses_y": False}
    assert fp.fit_context_change(old, _ctx(spec, POPULATION_CHART_TYPE, "timepoint", y=("area",))) is None
    assert fp.fit_context_change(old, _ctx(FilterSpec(scene="S1"), "line", "timepoint")) == "scene changed"
    scene_free = {**old, "scene_free": True}
    assert fp.fit_context_change(scene_free, _ctx(FilterSpec(scene="S1"), "line", "timepoint")) is None


def _figure():
    import plotly.graph_objects as go

    return go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))


def _entry(mode, **context) -> dict:
    ctx = {**_ctx(FilterSpec(scene="S0"), "line", "timepoint"), "mode": mode, "line_color": "#123456", **context}
    return {
        "model": "linear",
        "group": None,
        "ok": True,
        "best": True,
        "params": {"intercept": 0.0, "slope": 1.0},
        "x_curve": [1.0, 2.0],
        "y_curve": [1.0, 2.0],
        "x_used": [1.0, 2.0],
        "y_used": [1.0, 2.0],
        "context": {**ctx, "draw": "solid", "band": False},
    }


@pytest.mark.unit
def test_overlay_draws_a_dose_fit_only_on_a_dose_response_chart():
    entry = _entry(fp.DOSE_RESPONSE_MODE, scene_free=True, x="Metadata_Concentration")  # x: the fit's dose column
    on_box = _figure()
    fp._overlay_fits(on_box, [entry], _ctx(FilterSpec(scene="S0"), "box", "Metadata_Concentration"))
    assert len(on_box.data) == 1
    on_dose = _figure()
    dose_ctx = _ctx(FilterSpec(scene="S0"), fp.DOSE_CHART_TYPE, "Metadata_Concentration")
    fp._overlay_fits(on_dose, [entry], dose_ctx)
    assert len(on_dose.data) == 2
    assert fp.dose_fits_for_chart([entry], dose_ctx) == [entry]
    assert fp.dose_fits_for_chart([entry], _ctx(FilterSpec(scene="S0"))) == []


@pytest.mark.unit
def test_overlay_draws_a_time_course_fit_on_charts_over_time():
    spec = FilterSpec(scene="S0")
    count = _entry(fp.TIME_COURSE_MODE, aggregate="count", uses_y=False)
    scatter = _figure()
    fp._overlay_fits(scatter, [count], _ctx(spec, "scatter", "area"))
    assert len(scatter.data) == 1
    line = _figure()
    fp._overlay_fits(line, [count], _ctx(spec, "line", "timepoint"))
    assert [t.yaxis for t in line.data[1:]] == ["y2", "y2"]  # its points and its curve
    # On the population chart the counts sit on the left axis when there is no Y,
    # and the chart's own markers stand in for the fitted points.
    population = _figure()
    fp._overlay_fits(population, [count], _ctx(spec, POPULATION_CHART_TYPE, "timepoint", y=()))
    assert len(population.data) == 2 and population.data[1].yaxis in (None, "y")
    with_y = _figure()  # beside a median Y the population chart draws its objects per frame on y2
    with_y.add_scatter(x=[0, 1], y=[20, 30], name="objects", yaxis="y2")
    fp._overlay_fits(with_y, [count], _ctx(spec, POPULATION_CHART_TYPE, "timepoint"))
    # The population chart draws its own objects-per-frame axis; the overlay leaves it alone.
    assert with_y.data[2].yaxis == "y2" and "yaxis2" not in with_y.layout.to_plotly_json()
    # A Y without a finite median draws no y2 (counts on the left axis): the curve follows.
    no_median = _figure()
    fp._overlay_fits(no_median, [count], _ctx(spec, POPULATION_CHART_TYPE, "timepoint"))
    assert no_median.data[1].yaxis in (None, "y")


@pytest.mark.unit
def test_selection_fit_on_the_population_chart_points_to_time_course():
    out = fp.fit_request(
        None,
        None,
        fp.fit_settings(models=["linear"]),
        None,
        _ctx(FilterSpec(scene="S0"), POPULATION_CHART_TYPE, "timepoint"),
    )
    assert "Time course" in out[0]["error"]


@pytest.mark.unit
def test_falling_hill_reads_as_ic50():
    entry = {
        "model": "hill4",
        "params": {"bottom": 0.0, "top": 100.0, "hill": -1.5},
        "derived": {"ec50": 2.0, "ec50_ci_low": 1.5, "ec50_ci_high": 2.5},
    }
    assert fp.fit_label({**entry, "context": {"x_unit": "uM"}}).endswith("IC50 2 [1.5–2.5] uM")
    rising = {**entry, "params": {"bottom": 0.0, "top": 100.0, "hill": 1.5}}
    assert "EC50 2" in fp.fit_label(rising)
    hill3 = {"model": "hill3", "params": {"bottom": 0.0, "top": 1.0}, "derived": {"hill": -1.0, "ec50": 3.0}}
    assert "IC50 3" in fp.fit_label(hill3)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "params", "derived", "kind"),
    [
        # A 5PL keeps bottom/top as fitted: a positive slope with bottom > top falls.
        ("hill5", {"bottom": 100.0, "top": 0.0, "hill": 1.2, "s": 0.8}, {}, "IC50"),
        ("hill5", {"bottom": 0.0, "top": 100.0, "hill": 1.2, "s": 0.8}, {}, "EC50"),
        # A fixed slope (3PL's ±1, or a 4PL with the slope held) cannot flip the plateaus.
        ("hill3", {"bottom": 100.0, "top": 0.0}, {"hill": 1.0}, "IC50"),
        ("hill4", {"bottom": 100.0, "top": 0.0, "hill": 1.0}, {}, "IC50"),
        # A negative slope with bottom > top rises.
        ("hill4", {"bottom": 100.0, "top": 0.0, "hill": -1.0}, {}, "EC50"),
    ],
)
def test_ec50_label_follows_the_curve_direction_not_the_slope_alone(model, params, derived, kind):
    """The label uses ``curve_fit_export._ec50_kind`` (sign of hill x (top - bottom)), as the export does.

    It read the Hill slope's sign alone, so a 5PL or a fixed-slope fit with bottom > top was
    labelled EC50 in the card while the results table and the report said IC50.
    """
    from bfs2.analytics.curve_fit_export import _ec50_kind
    from bfs2.analytics.curve_fits import CurveFit

    entry = {"model": model, "params": params, "derived": {**derived, "ec50": 2.0}}
    assert _ec50_kind(CurveFit.from_dict(entry)) == kind
    assert f"{kind} 2" in fp.fit_label(entry)


# ===================================================== dose-response
@pytest.mark.unit
def test_dose_columns_and_groups_come_from_the_plate_map(tmp_path):
    store = _plate_store(tmp_path)
    assert fp.dose_columns(store) == ["Metadata_Concentration"]
    assert fp.dose_columns(store) == ["Metadata_Concentration"]  # cached per store
    groups = fp.dose_group_columns(store, exclude=("Metadata_Concentration",))
    assert groups[0] == "Metadata_Compound" and "Metadata_ConcentrationUnit" not in groups
    assert fp.dose_select_data(["a"]) == [{"value": "a", "label": "a"}]
    assert fp.dose_group_select_data(["g"])[0] == {"value": "(none)", "label": "(one curve)"}


@pytest.mark.unit
def test_dose_group_choice_prefers_a_newly_available_compound_column():
    groups = ["Metadata_Compound", "Metadata_Plate"]
    # First read (the layout's "(one curve)" placeholder) and a plate map that adds compounds.
    assert fp.dose_group_choice("(none)", fp.dose_group_select_data([]), groups) == "Metadata_Compound"
    assert fp.dose_group_choice(None, None, groups) == "Metadata_Compound"
    # Afterwards the user's pick stands, and a vanished column falls back to one curve.
    before = fp.dose_group_select_data(groups)
    assert fp.dose_group_choice("(none)", before, groups) == "(none)"
    assert fp.dose_group_choice("Metadata_Plate", before, groups) == "Metadata_Plate"
    assert fp.dose_group_choice("Metadata_Gone", before, groups) == "(none)"
    assert fp.dose_group_choice("(none)", None, ["Metadata_Plate"]) == "(none)"


@pytest.mark.unit
def test_dose_request_maps_the_settings_and_refuses_with_a_fix(tmp_path):
    ctx = _ctx(FilterSpec(scene="S0"))
    request = fp.dose_request(_dose_settings(robust=True, vehicle_asymptote=False), ctx, str(tmp_path))
    assert request.feature == VOLUME and request.dose_column == "Metadata_Concentration"
    assert request.group_column == "Metadata_Compound" and request.readout == "median"
    assert request.models == fp.DOSE_FIT_MODELS and request.robust and not request.include_zero_dose
    assert request.write_outputs is False and request.output_dir.is_absolute()
    count = fp.dose_request(_dose_settings(dose_readout="count", dose_group="(none)"), {**ctx, "y": []}, None)
    assert count.feature == "" and count.group_column is None
    with pytest.raises(ValueError, match="dose column"):
        fp.dose_request(_dose_settings(dose_column=None), ctx, None)
    with pytest.raises(ValueError, match="single Y"):
        fp.dose_request(_dose_settings(), {**ctx, "y": [VOLUME, "area"]}, None)
    with pytest.raises(ValueError, match="model"):
        fp.dose_request(_dose_settings(models=[]), ctx, None)


@pytest.mark.unit
def test_dose_response_fit_recovers_each_compounds_ec50(tmp_path):
    # Gate: a 4PL per compound returns EC50 within 10% of the generating value.
    store = _plate_store(tmp_path)
    entries = fp.fit_request(
        store,
        make_color_map_fn(store),
        _dose_settings(),
        None,
        _ctx(FilterSpec(scene="S0")),
        project_root=str(tmp_path),
    )
    assert not any(e.get("error") for e in entries)
    assert {e["group"] for e in entries} == set(TRUTH) and len(entries) == 6
    for compound, ec50 in TRUTH.items():
        (fit,) = [e for e in entries if e["group"] == compound and e["model"] == "hill4"]
        assert fit["ok"] and abs(fit["derived"]["ec50"] - ec50) / ec50 < 0.10
        assert fit["derived"]["ec50_ci_low"] < fit["derived"]["ec50"] < fit["derived"]["ec50_ci_high"]
    context = entries[0]["context"]
    assert context["mode"] == fp.DOSE_RESPONSE_MODE and context["scene_free"] and context["x_unit"] == "uM"
    assert context["n_points"] == 2 * 10 and context["source"] == "wells"
    best = [e for e in entries if e["best"]]
    assert {e["model"] for e in best} <= {"hill4", "hill3"}
    label = fp.fit_label(next(e for e in entries if e["group"] == "cmpdA" and e["model"] == "hill4"))
    assert "EC50 0.49" in label or "EC50 0.5" in label
    assert label.endswith("uM")
    status = fp.fit_status_text(entries)
    assert "20 wells of every scene" in status and "dose_response chart" in status
    # The table rows carry the flags and the CI; the fits are drawn on the dose chart only.
    rows = fp.fit_table_rows(entries)
    assert len(rows) == 6 and any(r["key"].startswith("EC50") for r in rows)
    dose_ctx = _ctx(FilterSpec(scene="S2"), fp.DOSE_CHART_TYPE, "Metadata_Concentration")
    assert len(fp.dose_fits_for_chart(fp.style_fit_entries(entries), dose_ctx)) == 2


@pytest.mark.unit
def test_dose_response_fit_labels_a_falling_response_ic50(tmp_path):
    store = _plate_store(tmp_path, falling=True)
    entries = fp.fit_request(
        store, None, _dose_settings(models=["hill4"]), None, _ctx(FilterSpec(scene="S0")), project_root=str(tmp_path)
    )
    for compound, ec50 in TRUTH.items():
        (fit,) = [e for e in entries if e["group"] == compound]
        assert fit["params"]["hill"] < 0 and abs(fit["derived"]["ec50"] - ec50) / ec50 < 0.10
        assert "IC50" in fp.fit_label(fit)


@pytest.mark.unit
def test_dose_response_fit_refusals(tmp_path):
    store = _plate_store(tmp_path)
    unknown = {**_ctx(FilterSpec(scene="S0")), "filters": "never-seen"}
    out = fp.fit_request(store, None, _dose_settings(), None, unknown, project_root=str(tmp_path))
    assert "filters are not known" in out[0]["error"]
    missing = fp.fit_request(
        store, None, _dose_settings(dose_column="Metadata_Dose"), None, _ctx(FilterSpec()), project_root=str(tmp_path)
    )
    assert missing[0]["error"].startswith("Dose-response fit failed:") and "Metadata_Dose" in missing[0]["error"]


@pytest.mark.unit
def test_dose_fit_is_drawn_only_on_a_dose_chart_of_its_dose_column_and_readout(tmp_path):
    """Regression: every dose fit was drawn on the dose_response chart, which plots the median Y per
    well against its own dose column, so a % of vehicle curve (0-100) or an objects-per-well curve
    landed on the raw median axis, and a fit of another dose column on this column's doses."""
    store = _plate_store(tmp_path)
    ctx = _ctx(FilterSpec(scene="S0"))
    dose_chart = {
        **_ctx(FilterSpec(), fp.DOSE_CHART_TYPE, "Metadata_Concentration"),
        "dose": {"dose_column": "Metadata_Concentration", "readout": "median"},
    }

    def fit(**kw):
        settings = _dose_settings(models=["hill4"], **kw)
        return fp.style_fit_entries(fp.fit_request(store, None, settings, None, ctx, project_root=str(tmp_path)))

    def drawn(entries, chart):
        fig = _figure()
        fp._overlay_fits(fig, entries, chart)
        return len(fig.data) - 1

    median = fit()
    assert len(fp.dose_fits_for_chart(median, dose_chart)) == 2 and drawn(median, dose_chart) > 0
    for other in (fit(dose_normalization="percent_of_vehicle"), fit(dose_readout="count"), fit(dose_readout="mean")):
        assert not any(e.get("error") for e in other)
        assert fp.dose_fits_for_chart(other, dose_chart) == [] and drawn(other, dose_chart) == 0
        assert "not drawn on it" in fp.fit_status_text(other)
    # A dose_response chart over another dose column draws none of them either.
    elsewhere = {**dose_chart, "x": "Metadata_Dose"}
    assert fp.dose_fits_for_chart(median, elsewhere) == [] and drawn(median, elsewhere) == 0


@pytest.mark.unit
@needs_dash
def test_dose_columns_are_reread_when_the_proxy_swaps_in_a_store_at_the_same_address():
    """Regression: the cache was keyed on id() of the backing store, and CPython can hand a rebuilt
    store the address of the one a plate-map save freed, so the card kept the old store's dose
    columns (Dose-response stayed disabled after the doses were added)."""
    from bfs2.ui.dashboard.launch import _StoreProxy

    class Backing:
        def __init__(self, values):
            self.values = values

        def all_columns(self):
            return ["Metadata_Concentration", "Metadata_Compound"]

        def category_values(self, column):
            return list(self.values.get(column, []))

        def close(self):
            pass

    backing = Backing({"Metadata_Concentration": ["a", "b"]})
    proxy = _StoreProxy(backing)
    assert fp.dose_columns(proxy) == []
    # The rebuilt store lands where the freed one was: same id, same columns, doses now.
    backing.values = {"Metadata_Concentration": ["0", "1", "10"]}
    proxy.swap(backing)
    assert fp.dose_columns(proxy) == ["Metadata_Concentration"]


@pytest.mark.unit
def test_dose_response_96_compounds_fit_within_the_cpu_budget(tmp_path):
    # Gate: 96 groups fit < 1 s server-side (0.54 s wall alone). Asserted on CPU time, not wall
    # time: under xdist the wall time doubles (1.06 s at -n 8, 1.45 s at -n 32) while the CPU time
    # of the single-threaded fit stays 0.5 s alone and <= 1.2 s with hyper-threaded siblings
    # busy. 2.5 s still fails a 10x regression (5 s).
    truth = {f"c{i:02d}": 0.1 * 1.05**i for i in range(96)}
    store = _plate_store(tmp_path, truth=truth, n_doses=6, objects=3, vehicle=1)
    ctx = _ctx(FilterSpec())
    fp.fit_request(
        store, None, _dose_settings(models=["hill4"]), None, ctx, project_root=str(tmp_path)
    )  # warm the store
    cpu = math.inf
    for _ in range(3):
        t0 = time.process_time()
        entries = fp.fit_request(store, None, _dose_settings(models=["hill4"]), None, ctx, project_root=str(tmp_path))
        cpu = min(cpu, time.process_time() - t0)
    assert len(entries) == 96 and all(e["ok"] for e in entries)
    assert cpu < 2.5 * _CPU_BUDGET_SCALE, f"96 dose-response groups took {cpu:.2f} s of CPU"


@pytest.mark.unit
def test_dose_export_writes_the_wells_and_the_csv_names_the_unit(tmp_path):
    store = _plate_store(tmp_path)
    entries = fp.fit_request(
        store, None, _dose_settings(), None, _ctx(FilterSpec(scene="S0")), project_root=str(tmp_path)
    )
    export, out_dir = fp.export_fit_entries(entries, str(tmp_path))
    names = zipfile.ZipFile(BytesIO(export.zip_bytes())).namelist()
    assert {"README.txt", "fits.csv", "wells.csv", "prism_xy.csv", "settings.json"} <= set(names)
    assert Path(out_dir).parent == tmp_path / "visualizations" / "exports"
    fits_csv = pd.read_csv(BytesIO(export.files["fits.csv"]))
    assert set(fits_csv["group"]) == set(TRUTH) and "ec50_ci_low" in fits_csv.columns
    text, name = fp.export_fit_results_csv(entries)
    table = pd.read_csv(BytesIO(text.encode()))
    assert name.endswith("_fits.csv") and len(table) == 6 and (table["dose_unit"] == "uM").all()
    assert "\r\n" not in text
    with pytest.raises(ValueError, match="no fits"):
        fp.export_fit_results_csv([{"error": "x"}])


# ===================================================== time course
@pytest.mark.unit
def test_population_frame_counts_or_summarises_per_frame(tmp_path):
    store = _growth_store(tmp_path, tracked=False)
    frame, n = fp.population_frame(store, FilterSpec(scene="S0"), "count", None, None, scale=0.5)
    assert frame["x"].tolist()[:3] == [0.0, 0.5, 1.0] and frame["y"].tolist()[0] == 20
    assert n == sum(int(round(20 * math.exp(0.15 * t))) for t in range(12))
    median, _n = fp.population_frame(store, FilterSpec(scene="S0"), "median", VOLUME, "cls")
    assert set(median["group"]) == {"A", "B"} and median["y"].between(450, 900).all()
    with pytest.raises(ValueError, match="at most 1"):
        fp.population_frame(store, FilterSpec(scene="S0"), "count", None, "cls", max_groups=1)


@pytest.mark.unit
def test_time_course_fit_recovers_the_growth_rate_in_hours(tmp_path):
    # Gate (synthetic twin of proj_dmc3): exponential growth of objects per frame.
    store = _growth_store(tmp_path, tracked=False)
    ctx = _ctx(FilterSpec(scene="S0"), "line", "timepoint")
    entries = fp.fit_request(store, None, _tc_settings(), None, ctx, x_units="hours", interval_min=30.0)
    by_model = {e["model"]: e for e in entries}
    assert set(by_model) == set(fp.GROWTH_FIT_MODELS)
    expo = by_model["exponential"]
    assert expo["params"]["k"] == pytest.approx(0.15 * 2, rel=0.05)  # per hour: 2 frames per hour
    assert expo["derived"]["doubling_time"] == pytest.approx(math.log(2) / 0.3, rel=0.05)
    assert "h" in fp.fit_label(expo) and expo["context"]["x_unit"] == "h"
    assert expo["context"]["aggregate"] == "count" and expo["context"]["uses_y"] is False
    assert len(expo["x_used"]) == 12  # per-frame points travel with the fit for the overlay
    assert "counted per frame" in fp.fit_status_text(entries)
    frames = fp.fit_request(store, None, _tc_settings(["exponential"]), None, ctx)
    assert frames[0]["context"]["x_unit"] == "frame"


@pytest.mark.unit
def test_time_course_groups_by_colour_or_scene(tmp_path):
    store = _growth_store(tmp_path, tracked=False, scenes=("S0", "S1"))
    ctx = _ctx(FilterSpec(scene="S0"), "line", "timepoint", color="cls")
    by_color = fp.fit_request(
        store, make_color_map_fn(store), _tc_settings(["exponential"], tc_group="color"), None, ctx
    )
    assert {e["group"] for e in by_color} == {"A", "B"} and by_color[0]["context"]["group_by"] == "cls"
    by_scene = fp.fit_request(store, None, _tc_settings(["exponential"], tc_group="scene"), None, ctx)
    assert {e["group"] for e in by_scene} == {"S0", "S1"} and by_scene[0]["context"]["scene_free"]
    no_color = fp.fit_request(store, None, _tc_settings(tc_group="color"), None, {**ctx, "color": None})
    assert "Color by" in no_color[0]["error"]
    median_two_y = fp.fit_request(store, None, _tc_settings(tc_readout="median"), None, {**ctx, "y": []})
    assert "single Y" in median_two_y[0]["error"]
    nothing = fp.fit_request(
        store, None, _tc_settings(models=["linear"]), None, _ctx(FilterSpec(scene="S9"), "line", "timepoint")
    )
    assert "No objects" in nothing[0]["error"]


@pytest.mark.unit
def test_per_track_fits_keep_tracks_with_enough_points(tmp_path):
    # Gate (synthetic twin of proj_dmc3): per-track slopes as a table and a histogram.
    store = _growth_store(tmp_path)
    ctx = _ctx(FilterSpec(scene="S0"), "line", "timepoint")
    settings = _tc_settings(["linear", "exponential"], tc_unit="track", tc_min_points=6)
    t0 = time.process_time()  # CPU, not wall: 0.1 s alone, and xdist load cannot inflate it 7x
    entries = fp.fit_request(store, None, settings, None, ctx, x_units="hours", interval_min=30.0)
    assert time.process_time() - t0 < 0.75 * _CPU_BUDGET_SCALE
    (entry,) = entries
    summary = entry["track_fits"]
    # Track k exists from the frame its slot first appears; tracks need 6 of 12 frames.
    counts = [sum(1 for t in range(12) if int(round(20 * math.exp(0.15 * t))) > slot) for slot in range(200)]
    assert summary["n_tracks"] == sum(1 for c in counts if c >= 6)
    assert summary["n_skipped"] == sum(1 for c in counts if 0 < c < 6)
    assert summary["medians"]["linear:slope"] == pytest.approx(50.0, rel=0.05)  # 25 per frame = 50 per hour
    full = fp.fit_run(entry["context"]["run"])
    assert len(full) == 2 * summary["n_tracks"]
    rows = fp.track_fit_rows(full, entry["context"], limit=5)
    assert [r["track"] for r in rows][:2] == ["1", "1"] and len(rows) == 5
    assert "um^3/h" in next(r["key"] for r in rows if r["model"] == "linear")
    fig = fp.track_histogram_figure(full, "linear:slope", entry["context"])
    assert len(fig.data) == 1 and "um^3/h" in fig.layout.title.text
    assert sum(1 for _ in fp.track_param_values(full, "exponential:doubling_time")) > 0
    assert fp.track_param_values(full, "linear:r2")
    status = fp.fit_status_text(entries)
    assert "tracks with at least 6 points" in status and "Median per track: Linear slope 50" in status
    # The table skips the summary entry; nothing is drawn on the chart.
    assert fp.fit_table_rows(entries) == []
    fig_chart = _figure()
    fp._overlay_fits(fig_chart, fp.style_fit_entries(entries), ctx)
    assert len(fig_chart.data) == 1
    export, _out = fp.export_fit_entries(entries, str(tmp_path))
    fits_csv = pd.read_csv(BytesIO(export.files["fits.csv"]))
    assert len(fits_csv) == 2 * summary["n_tracks"]
    text, _name = fp.export_fit_results_csv(entries)
    assert text.count("\n") == 2 * summary["n_tracks"] + 1


@pytest.mark.unit
def test_per_track_fits_refusals(tmp_path):
    untracked = _growth_store(tmp_path / "u", tracked=False)
    ctx = _ctx(FilterSpec(scene="S0"), "line", "timepoint")
    out = fp.fit_request(untracked, None, _tc_settings(["linear"], tc_unit="track"), None, ctx)
    assert "need tracking results" in out[0]["error"]
    tracked = _growth_store(tmp_path / "t", frames=3)
    out = fp.fit_request(tracked, None, _tc_settings(["linear"], tc_unit="track"), None, ctx)
    assert "lower Min points" in out[0]["error"]
    out = fp.fit_request(tracked, None, _tc_settings(["linear"], tc_unit="track"), None, {**ctx, "y": []})
    assert "single Y" in out[0]["error"]
    # A forgotten run cannot be exported.
    entry = {"track_fits": {}, "context": {"run": "forgotten"}}
    with pytest.raises(ValueError, match="no longer in memory"):
        fp.export_fit_entries([entry], str(tmp_path))
    with pytest.raises(ValueError, match="no longer in memory"):
        fp.export_fit_results_csv([entry])


@pytest.mark.unit
def test_track_frame_prefixes_the_scene_across_scenes(tmp_path):
    store = _growth_store(tmp_path, frames=3, scenes=("S0", "S1"))
    one, _ = fp.track_frame(store, FilterSpec(scene="S1"), VOLUME)
    assert set(one["track"]) == {str(i) for i in range(1, int(round(20 * math.exp(0.3))) + 1)}
    every, truncated = fp.track_frame(store, FilterSpec(), VOLUME, limit=10)
    assert truncated and len(every) == 10 and every["track"].str.contains(":").all()


def _comparison_store(root: Path, **kw):
    """Two projects that both have scene S0 and track ids from 1, growing at 0.15 and 0.30 per frame."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    a = _growth_project(root / "a", rate=0.15, **kw)
    b = _growth_project(root / "b", rate=0.30, **kw)
    return MultiProjectDataStore([ProjectEntry(root=a, dataset_id="A"), ProjectEntry(root=b, dataset_id="B")])


def _tracks_with(rate: float, frames: int, min_points: int) -> int:
    counts = [sum(1 for t in range(frames) if round(20 * math.exp(rate * t)) > slot) for slot in range(400)]
    return sum(1 for c in counts if c >= min_points)


@pytest.mark.unit
def test_comparison_per_track_fits_keep_each_projects_tracks_apart(tmp_path):
    """Regression: across scenes a track was keyed ``<scene>:<id>``, and both projects of a comparison
    have an S0 with a track 1, so their points were fitted as one track (two objects per frame)."""
    store = _comparison_store(tmp_path, frames=6)
    frame, _ = fp.track_frame(store, FilterSpec(), VOLUME)
    first = frame[frame["track"] == "A::S0:1"]
    assert sorted(first["x"]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert (frame.groupby(["track", "x"]).size() == 1).all()  # one object per track and frame
    (entry,) = fp.fit_request(
        store, None, _tc_settings(["linear"], tc_unit="track"), None, _ctx(FilterSpec(), "line", "timepoint")
    )
    assert entry["track_fits"]["n_tracks"] == _tracks_with(0.15, 6, 4) + _tracks_with(0.30, 6, 4)
    rows = fp.track_fit_rows(fp.fit_run(entry["context"]["run"]), entry["context"], limit=2)
    assert [r["track"] for r in rows] == ["A::S0:1", "A::S0:2"]


@pytest.mark.unit
def test_comparison_time_course_by_scene_keeps_each_projects_scenes_apart(tmp_path):
    """Regression: grouping by scene used ``scene_key``, which repeats across the projects of a
    comparison, so both projects' S0 were pooled into one curve (k between their two rates)."""
    store = _comparison_store(tmp_path, tracked=False, frames=8)
    ctx = _ctx(FilterSpec(), "line", "timepoint")
    entries = fp.fit_request(store, None, _tc_settings(["exponential"], tc_group="scene"), None, ctx)
    by_group = {e["group"]: e for e in entries}
    assert set(by_group) == {"A::S0", "B::S0"}
    assert by_group["A::S0"]["params"]["k"] == pytest.approx(0.15, rel=0.05)
    assert by_group["B::S0"]["params"]["k"] == pytest.approx(0.30, rel=0.05)
    only_b, n = fp.population_frame(store, FilterSpec(datasets=("B",)), "count", None, "scene_key")
    assert set(only_b["group"]) == {"B::S0"} and n == sum(round(20 * math.exp(0.3 * t)) for t in range(8))


@pytest.mark.unit
def test_comparison_time_course_by_scene_takes_the_size_outlier_median_over_the_whole_selection(tmp_path):
    """Regression (W5-12): split by project, each project's run took the size-outlier median over that
    project alone, while the population chart takes it over every selected project. With B's objects
    4x A's, "below median / 1.5" flags all of A on the chart, yet the fit kept A's scene, so the fit
    counted objects the chart hides."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.store_filters import QCPredicate
    from bfs2.analytics.viewer_kpis import population_timecourse
    from bfs2.analytics.workspace import ProjectEntry

    a = _growth_project(tmp_path / "a", rate=0.15, tracked=False, frames=8)
    b = _growth_project(tmp_path / "b", rate=0.30, tracked=False, frames=8)
    b_features = b / "features" / "features.parquet"
    feats = pd.read_parquet(b_features)
    feats.assign(**{VOLUME: feats[VOLUME] * 4.0}).to_parquet(b_features)
    store = MultiProjectDataStore([ProjectEntry(root=a, dataset_id="A"), ProjectEntry(root=b, dataset_id="B")])
    spec = FilterSpec(qc=(QCPredicate("size_outlier", "exclude", factor=1.5, direction="below", column=VOLUME),))
    chart = population_timecourse(store.run_filtered(spec), None, "scene_key")
    frame, n = fp.population_frame(store, spec, "count", None, "scene_key")
    assert n == int(chart["n"].sum()) == sum(round(20 * math.exp(0.3 * t)) for t in range(8))
    assert set(frame["group"]) == {"B::S0"}
    # The fit reports the objects the chart draws.
    ctx = _ctx(spec, "line", "timepoint")
    (entry,) = fp.fit_request(store, None, _tc_settings(["exponential"], tc_group="scene"), None, ctx)
    assert entry["group"] == "B::S0" and entry["context"]["n_points"] == n


@pytest.mark.unit
def test_per_track_fits_honour_the_ci_method_and_say_when_it_is_capped(tmp_path, monkeypatch):
    """Regression: per-track fits built their own FitOptions without ``ci_method``, so Bootstrap CI ran
    Wald silently even for a handful of tracks, while the export README said bootstrap."""
    from bfs2.analytics import curve_fits

    seen = []
    real = curve_fits.fit_groups

    def spy(*args, options=None, **kw):
        seen.append(options.ci_method)
        return real(*args, options=replace(options, ci_method="wald"), **kw)  # Wald keeps the test fast

    monkeypatch.setattr(curve_fits, "fit_groups", spy)
    store = _growth_store(tmp_path, frames=6)
    ctx = _ctx(FilterSpec(scene="S0"), "line", "timepoint")
    assert _tracks_with(0.15, 6, 6) * 1 <= fp.BOOTSTRAP_MAX_FITS < _tracks_with(0.15, 6, 6) * 2
    few = _tc_settings(["linear"], tc_unit="track", tc_min_points=6, ci_method="bootstrap")
    (entry,) = fp.fit_request(store, None, few, None, ctx)
    assert seen == ["bootstrap"] and not entry["context"]["bootstrap_capped"]
    many = _tc_settings(["linear", "exponential"], tc_unit="track", tc_min_points=6, ci_method="bootstrap")
    (capped,) = fp.fit_request(store, None, many, None, ctx)
    assert seen[-1] == "wald" and capped["context"]["bootstrap_capped"]
    assert f"Wald CIs: bootstrap is limited to {fp.BOOTSTRAP_MAX_FITS} fits." in fp.fit_status_text([capped])
    export, _ = fp.export_fit_entries([capped], str(tmp_path))
    readme = export.files["README.txt"].decode("utf-8")
    assert "Wald intervals" in readme and "bootstrap percentile" not in readme


@pytest.mark.unit
def test_all_filtered_objects_coloured_by_track_group_like_a_selection(tmp_path):
    """Regression: with untracked rows the track_id column is a nullable integer that was read as
    floats, so "All filtered objects" groups read ``1.0`` where a selection's read ``1``."""
    root = _growth_project(tmp_path, frames=6)
    links = root / "tracked" / "Position_S0" / "object_id_to_track_id.csv"
    lut = pd.read_csv(links)
    lut[lut["object_id"] <= 3].to_csv(links, index=False, lineterminator="\n")
    store = TrackDataStore(discover_sources(root))
    ctx = _ctx(FilterSpec(scene="S0"), "scatter", "timepoint", color="track_id")
    settings = fp.fit_settings(models=["linear"], points="all", group="color")
    entries = fp.fit_request(store, make_color_map_fn(store), settings, None, ctx)
    assert {e["group"] for e in entries} == {"1", "2", "3", "(missing)"}
    counted = fp.fit_request(store, None, {**settings, "aggregate": "count"}, None, ctx)
    assert {e["group"] for e in counted} == {"1", "2", "3", "(missing)"}


@pytest.mark.unit
def test_track_histogram_without_values_says_what_to_fit():
    fig = fp.track_histogram_figure([], "exponential:k")
    assert "Exponential" in fig.layout.annotations[0].text and not fig.data


# ===================================================== population chart
@pytest.mark.unit
def test_population_chart_is_offered_in_the_timelapse_modes_only():
    from dataclasses import replace

    from bfs2.ui.dashboard.modes import MODE_SPECS, AxisContext, allowed_chart_types, allowed_panel_types, resolve_axes

    traits = DatasetTraits(
        n_objects=10,
        n_scenes=1,
        max_timepoints=30,
        tracked_scenes=0,
        n_tracks=0,
        has_lineage=False,
        has_predictions=False,
        has_confidence=False,
        is_3d=True,
        size_col=VOLUME,
        well_col=None,
        group_cols=("scene_key",),
    )
    for mode in ("timelapse", "tracking"):
        assert POPULATION_CHART_TYPE in [o["value"] for o in allowed_chart_types(MODE_SPECS[mode], traits)]
        assert POPULATION_CHART_TYPE not in [o["value"] for o in allowed_panel_types(MODE_SPECS[mode], traits)]
    for mode in ("plate", "single"):
        assert POPULATION_CHART_TYPE not in MODE_SPECS[mode].chart_types
    one_frame = replace(traits, max_timepoints=1)
    assert POPULATION_CHART_TYPE not in [o["value"] for o in allowed_chart_types(MODE_SPECS["timelapse"], one_frame)]
    axes = resolve_axes(POPULATION_CHART_TYPE, "area", None, None, AxisContext(mode="timelapse", max_timepoints=30))
    assert axes.x == "timepoint"


@pytest.mark.unit
def test_population_figure_reads_every_filtered_object(tmp_path):
    from bfs2.ui.dashboard.chart_callbacks import POPULATION_MAX_GROUPS, population_badge_text, population_figure

    store = _growth_store(tmp_path, tracked=False)
    spec = ChartSpec(chart_type=POPULATION_CHART_TYPE, x="timepoint", y=VOLUME, color_map={"A": "#ff0000"})
    fig, badge = population_figure(store, spec, FilterSpec(scene="S0"), "cls")
    total = sum(int(round(20 * math.exp(0.15 * t))) for t in range(12))
    assert badge == f"Population over 12 frames · {total:,} objects"
    medians = [t for t in fig.data if t.name in ("A", "B")]
    assert len(medians) == 2 and medians[0].line.color == "#ff0000"
    counts, _ = population_figure(
        store, ChartSpec(chart_type=POPULATION_CHART_TYPE, y=""), FilterSpec(scene="S0"), "track_id"
    )
    assert [t.name for t in counts.data] == ["objects per frame"]
    assert POPULATION_MAX_GROUPS == 12
    assert population_badge_text(pd.DataFrame()) == "No objects in the filtered timepoints"


@pytest.mark.unit
def test_population_figure_notes_the_groups_it_left_out(tmp_path):
    from bfs2.ui.dashboard import chart_callbacks

    store = _growth_store(tmp_path, tracked=False, frames=2)
    spec = ChartSpec(chart_type=POPULATION_CHART_TYPE, x="timepoint", y=VOLUME)
    original = chart_callbacks.POPULATION_MAX_GROUPS
    chart_callbacks.POPULATION_MAX_GROUPS = 1
    try:
        fig, _badge = chart_callbacks.population_figure(store, spec, FilterSpec(scene="S0"), "cls")
    finally:
        chart_callbacks.POPULATION_MAX_GROUPS = original
    assert any("largest of 2" in (a.text or "") for a in fig.layout.annotations)


# ===================================================== saved views
@pytest.mark.unit
def test_view_config_keeps_the_fit_settings():
    from bfs2.ui.dashboard.view_config import FIT_SETTINGS_KEY, fit_settings_from_view_config, serialize_view_config

    fit = fp.fit_settings_from_controls({"mode": "dose_response", "models": ["hill4"]})
    config = serialize_view_config([], [], {"scene": "S0"}, fit=fit)
    assert config[FIT_SETTINGS_KEY] == fit and fit_settings_from_view_config(config) == fit
    assert FIT_SETTINGS_KEY not in serialize_view_config([], [], {"scene": "S0"})
    assert fit_settings_from_view_config({"filters": {}}) is None and fit_settings_from_view_config(None) is None


@pytest.mark.unit
def test_saved_fit_block_reads_the_loaded_preset_or_the_mode_default(tmp_path):
    from bfs2.analytics.presets import save_preset

    fit = fp.fit_settings_from_controls({"mode": "time_course", "models": ["exponential"], "tc_unit": "track"})
    save_preset(tmp_path, "mine", {"filters": {"chart_type": "line", "x": "timepoint"}, "fit": fit})
    save_preset(
        tmp_path, "__default__:tracking", {"filters": {"chart_type": "box"}, "fit": {**fit, "mode": "selection"}}
    )
    block = fp._saved_fit_block(str(tmp_path), "dv-preset-load", "mine", None, "tracking")
    assert block["mode"] == "time_course" and block["__chart_type"] == "line" and block["__x"] == "timepoint"
    boot = fp._saved_fit_block(str(tmp_path), "dv-bootstrap", None, None, "tracking")
    assert boot["mode"] == "selection"
    assert fp._saved_fit_block(str(tmp_path), "dv-mode-resolved", None, {"mode": "plate"}, "tracking") is None
    assert fp._saved_fit_block(str(tmp_path), "dv-preset-load", None, None, "tracking") is None


# ===================================================== callbacks
def _no_update():
    from dash import no_update

    return no_update


def _callback(output: str, *, duplicate: bool = False, input_id: str | None = None):
    """The server callback writing ``output`` (an ``allow_duplicate`` twin, or the one with ``input_id``)."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in reversed(list(GLOBAL_CALLBACK_MAP.items())):
        if "callback" not in entry:
            continue
        if input_id is not None and input_id not in [f"{i['id']}.{i['property']}" for i in entry["inputs"]]:
            continue
        single = key.startswith(f"{output}@") if duplicate else key == output
        if single or (key.startswith("..") and (f"..{output}.." in key or f"..{output}@" in key)):
            return entry["callback"].__wrapped__
    raise LookupError(output)


def _call(fn, trigger: str, *args, **kwargs):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": None}]))
    try:
        if args:
            return fn(*args)
        params = inspect.signature(fn).parameters
        return fn(
            **{
                name: kwargs.get(name)
                for name in params
                if name in kwargs or params[name].default is inspect.Parameter.empty
            }
        )
    finally:
        context_value.reset(token)


def _build(store: TrackDataStore, root: Path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    return build_dash_app(store, DashboardConfig(project_root=str(root)))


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
def test_card_layout_has_the_mode_rows_and_stores(tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.context import DashboardConfig

    vctx = build_viewer_context(_growth_store(tmp_path), DashboardConfig(project_root=str(tmp_path)))
    (card,) = fp.components(vctx)
    mode = _find(card, "dv-fit-mode")
    assert [o["value"] for o in mode.data] == list(fp.FIT_MODES)
    assert {o["value"]: o.get("disabled") for o in mode.data}[fp.TIME_COURSE_MODE] is False
    for _key, cid, _prop in fp.FIT_CONTROLS:
        assert _find(card, cid) is not None, cid
    for cid in ("dv-fit-dose-row", "dv-fit-time-row", "dv-fit-export-csv", "dv-fit-track-hist", "dv-fit-auto"):
        assert _find(card, cid) is not None, cid
    assert _find(card, "dv-fit-settings").data["models"] == list(fp.DEFAULT_FIT_MODELS)


@pytest.mark.unit
@needs_dash
def test_refresh_offers_dose_mode_with_the_plate_map_columns(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    refresh = _callback("dv-fit-dose-column.data")
    data, dose, groups, group, modes = _call(
        refresh, "dv-store-rev.data", 0, None, "(none)", fp.dose_group_select_data([])
    )
    assert dose == "Metadata_Concentration" and group == "Metadata_Compound"
    assert data == [{"value": "Metadata_Concentration", "label": "Metadata_Concentration"}]
    assert groups[0]["value"] == "(none)" and not {o["value"]: o.get("disabled") for o in modes}[fp.DOSE_RESPONSE_MODE]
    # A user's group choice survives a rebuild.
    assert _call(refresh, "dv-store-rev.data", 1, dose, "(none)", groups)[3] == "(none)"


@pytest.mark.unit
@needs_dash
def test_follow_chart_opens_dose_response_on_a_dose_view(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    follow = _callback("dv-fit-mode.value", duplicate=True, input_id="dv-chart-context.data")
    ctx = _ctx(FilterSpec(scene="S0"), fp.DOSE_CHART_TYPE, "Metadata_Concentration")
    mode, models, state = _call(follow, "dv-chart-context.data", ctx, fp.SELECTION_MODE, None)
    assert mode == fp.DOSE_RESPONSE_MODE and models == list(fp.DOSE_FIT_MODELS)
    again = _call(follow, "dv-chart-context.data", ctx, mode, state)
    assert again == (_no_update(), _no_update(), _no_update())


@pytest.mark.unit
@needs_dash
def test_run_callback_fits_dose_and_time_course_modes(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    run = _callback("dv-fit-store.data")
    ctx = _ctx(FilterSpec(scene="S0"))
    fits = _call(
        run,
        "dv-fit-run.n_clicks",
        mode=fp.DOSE_RESPONSE_MODE,
        models=list(fp.DOSE_FIT_MODELS),
        chart_ctx=ctx,
        dose_column="Metadata_Concentration",
        dose_group="Metadata_Compound",
        dose_readout="median",
    )
    assert len(fits) == 6 and {f["context"]["draw"] for f in fits} == {"solid", ""}
    # A units toggle never refits a dose-response fit.
    assert (
        _call(run, "dv-x-units.value", fits=fits, chart_ctx={**ctx, "x": "timepoint"}, x_units="hours") is _no_update()
    )


@pytest.mark.unit
@needs_dash
def test_run_callback_refits_a_time_course_in_new_units_on_any_chart(tmp_path):
    _build(_growth_store(tmp_path, tracked=False), tmp_path)
    run = _callback("dv-fit-store.data")
    ctx = _ctx(FilterSpec(scene="S0"), "scatter", "area")
    common = {
        "mode": fp.TIME_COURSE_MODE,
        "models": ["exponential"],
        "chart_ctx": ctx,
        "tc_unit": "frame",
        "interval_min": 30.0,
    }
    fits = _call(run, "dv-fit-run.n_clicks", x_units="frames", **common)
    assert fits[0]["context"]["x_unit"] == "frame"
    hours = _call(run, "dv-x-units.value", fits=fits, x_units="hours", **common)
    assert hours[0]["context"]["x_unit"] == "h" and hours[0]["params"]["k"] == pytest.approx(2 * fits[0]["params"]["k"])


@pytest.mark.unit
@needs_dash
def test_render_callback_shows_the_per_track_table_and_histogram(tmp_path):
    _build(_growth_store(tmp_path), tmp_path)
    render = _callback("dv-fit-status.children")
    entries = fp.fit_request(
        _growth_store(tmp_path / "g"),
        None,
        _tc_settings(["linear"], tc_unit="track"),
        None,
        _ctx(FilterSpec(scene="S0"), "line", "timepoint"),
    )
    status, table, residuals, residual_style, hist, hist_style = _call(
        render, "dv-fit-store.data", fits=entries, show_residuals=True, track_param="linear:slope", mode="time_course"
    )
    assert status.startswith("Fitted 1 model(s) to") and table and hist_style == {"display": "block"}
    assert residuals is _no_update() and residual_style == {"display": "none"} and len(hist.data) == 1
    hint, empty, *_rest = _call(render, "dv-fit-store.data", fits=[], mode=fp.DOSE_RESPONSE_MODE)
    assert hint.startswith("Dose-response fits") and empty == []


@pytest.mark.unit
@needs_dash
def test_export_callback_csv_and_zip(tmp_path):
    _build(_growth_store(tmp_path, tracked=False), tmp_path)
    export = _callback("dv-fit-download.data")
    entries = fp.style_fit_entries(
        fp.fit_request(
            _growth_store(tmp_path / "g", tracked=False),
            None,
            _tc_settings(["linear", "exponential"]),
            None,
            _ctx(FilterSpec(scene="S0"), "line", "timepoint"),
        )
    )
    download, status = _call(export, "dv-fit-export-csv.n_clicks", fits=entries)
    assert download["filename"].endswith("_fits.csv") and status.startswith("Downloaded")
    assert download["content"].count("\n") == 3
    zipped, written = _call(export, "dv-fit-export.n_clicks", fits=entries)
    assert zipped["filename"].endswith(".zip") and written.startswith("Wrote ")


@pytest.mark.unit
@needs_dash
def test_settings_store_and_preset_restore_round_trip(tmp_path):
    # Gate: presets restore the fit settings.
    from bfs2.analytics.presets import load_presets
    from bfs2.ui.dashboard.view_config import PRESET_CONTROL_IDS

    _build(_plate_store(tmp_path), tmp_path)
    collect = _callback("dv-fit-settings.data")
    values = [None] * len(fp.FIT_CONTROLS)
    keys = [k for k, _c, _p in fp.FIT_CONTROLS]
    values[keys.index("mode")] = fp.DOSE_RESPONSE_MODE
    values[keys.index("models")] = ["hill4", "hill3"]
    values[keys.index("dose_column")] = "Metadata_Concentration"
    values[keys.index("dose_normalization")] = "percent_of_vehicle"
    values[keys.index("bands")] = False
    settings = _call(collect, "dv-fit-mode.value", *values)
    assert settings["mode"] == fp.DOSE_RESPONSE_MODE and settings["bands"] is False
    # Save a preset with the fit settings (the last State of the save callback).
    from dash._callback import GLOBAL_CALLBACK_MAP

    save = next(
        e["callback"].__wrapped__
        for e in GLOBAL_CALLBACK_MAP.values()
        if "callback" in e and any(f"{i['id']}.{i['property']}" == "dv-preset-save.n_clicks" for i in e["inputs"])
    )
    controls = dict.fromkeys(PRESET_CONTROL_IDS)
    controls.update(chart_type="box", x="Metadata_Concentration")
    _call(
        save,
        "dv-preset-save.n_clicks",
        1,
        0,
        "dose view",
        None,
        None,
        None,
        [],
        [],
        [],
        [],
        *controls.values(),
        None,
        settings,
    )
    saved = load_presets(str(tmp_path))["dose view"]
    assert saved["fit"]["models"] == ["hill4", "hill3"] and saved["fit"]["dose_normalization"] == "percent_of_vehicle"
    restore = _callback("dv-fit-mode.value", duplicate=True, input_id="dv-preset-load.n_clicks")
    out = _call(restore, "dv-preset-load.n_clicks", 1, None, None, None, "dose view")
    restored = dict(zip(keys, out[:-1], strict=True))
    assert restored["mode"] == fp.DOSE_RESPONSE_MODE and restored["models"] == ["hill4", "hill3"]
    assert restored["dose_normalization"] == "percent_of_vehicle" and restored["bands"] is False
    assert out[-1] == {"kind": "dose", "mode": fp.DOSE_RESPONSE_MODE}
    # A preset without fit settings leaves the card alone.
    _call(
        save, "dv-preset-save.n_clicks", 1, 0, "plain", None, None, None, [], [], [], [], *controls.values(), None, None
    )
    untouched = _call(restore, "dv-preset-load.n_clicks", 1, None, None, None, "plain")
    assert all(v is _no_update() for v in untouched)


@pytest.mark.unit
@needs_dash
def test_a_view_the_assistant_applies_restores_its_fit_settings(tmp_path):
    """Regression: only a preset Load, the launch and a mode switch restored the fit card, so an
    assistant's apply_view (Claude loading a saved view, or undoing to "Before Claude") left it as it was."""
    _build(_plate_store(tmp_path), tmp_path)
    keys = [k for k, _c, _p in fp.FIT_CONTROLS]
    restore = _callback("dv-fit-mode.value", duplicate=True, input_id="dv-assistant-applied.data")
    fit = fp.fit_settings_from_controls({"mode": fp.DOSE_RESPONSE_MODE, "models": ["hill4"], "bands": False})
    config = {"filters": {"chart_type": "box", "x": "Metadata_Concentration"}, "fit": fit}
    out = _call(restore, "dv-assistant-applied.data", None, None, None, {"seq": 3, "config": config}, None)
    restored = dict(zip(keys, out[:-1], strict=True))
    assert restored["mode"] == fp.DOSE_RESPONSE_MODE and restored["models"] == ["hill4"] and restored["bands"] is False
    assert out[-1] == {"kind": "dose", "mode": fp.DOSE_RESPONSE_MODE}
    plain = _call(restore, "dv-assistant-applied.data", None, None, None, {"seq": 4, "config": {"filters": {}}}, None)
    assert all(v is _no_update() for v in plain)
