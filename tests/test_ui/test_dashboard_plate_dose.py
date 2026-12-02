"""The plate view and dose-response wiring of the Data Viewer.

Covers the plate-map panel as a panel type (the per-panel settings kept in the panel
model, saved with a view and restored by a load), the plate-map editor in the rail's
Data section (a save rebuilds the store, so the per-scene metadata join picks the
sidecar up), a tile click setting the scene, napari disabled on "All scenes", the
``dose_response`` main chart and the plate default view for dose data, the quartile
box above 50k values, and the untracked 3-D scatter.
"""

from __future__ import annotations

import importlib.util
import inspect
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.plate_map import plate_map_path, template_from_scenes, write_plate_map
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.analytics.track_plots import DOSE_RESPONSE_CHART, ChartSpec, build_dose_response, dose_level_summary
from bfs2.ui.dashboard import chart_spec, plate_map_panel
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.modes import (
    ALL_SCENES,
    MODE_SPECS,
    allowed_chart_types,
    default_view_config,
    dose_column,
    sanitize_view_config,
)
from bfs2.ui.dashboard.panels import PANEL_TYPES, normalize_panel
from bfs2.ui.dashboard.rail import napari_disabled, scene_from_plate_selection
from bfs2.ui.dashboard.view_config import panels_from_view_config, serialize_view_config

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C0"
SCENES = [f"P1_S{i}" for i in range(6)]
# S0..S3: a 4-point dilution series of one compound; S4: vehicle; S5: positive control.
DOSES = ["10", "1", "0.1", "0.01"]


# ------------------------------------------------------------------ fixtures
def _write_plate(root: Path, *, n_obj: int = 4) -> None:
    """Six untracked scenes of one timepoint with centroids: a plate; volumes rise with the scene index."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, scene in enumerate(SCENES):
        for obj in range(n_obj):
            rows.append(
                {
                    "scene_id": scene,
                    "timepoint": 0,
                    "object_id": obj + 1,
                    VOL: 100.0 * (s + 1) + obj,
                    FEAT: float(obj),
                    "gpu_centroid_x_um": float(obj),
                    "gpu_centroid_y_um": float(s),
                    "gpu_centroid_z_um": 1.0,
                }
            )
    pd.DataFrame(rows).to_parquet(feat / "features.parquet")


def _write_dose_map(root: Path) -> None:
    """The plate map the editor writes: a 4-point series of one compound, a vehicle and a positive control."""
    frame = template_from_scenes(SCENES).assign(
        Metadata_Compound=["Stauro"] * 4 + ["DMSO", "Noco"],
        Metadata_Concentration=[*DOSES, "0", "0.5"],
        Metadata_ConcentrationUnit=["uM"] * 6,
        Metadata_control_type=["trt"] * 4 + ["vehicle", "poscon"],
    )
    write_plate_map(plate_map_path(root), frame, known_scenes=SCENES)


def _store(root: Path, *, dosed: bool = False) -> TrackDataStore:
    _write_plate(root)
    if dosed:
        _write_dose_map(root)
    return TrackDataStore(discover_sources(root))


def _traits(**overrides) -> DatasetTraits:
    base = {
        "n_objects": 24,
        "n_scenes": 6,
        "max_timepoints": 1,
        "tracked_scenes": 0,
        "n_tracks": 0,
        "has_lineage": False,
        "has_predictions": False,
        "has_confidence": False,
        "is_3d": True,
        "size_col": VOL,
        "well_col": None,
        "group_cols": ("scene_key",),
    }
    base.update(overrides)
    return DatasetTraits(**base)


DOSE_TRAITS = _traits(group_cols=("Metadata_Compound", "Metadata_Concentration", "scene_key"))


def _build(store, root: Path):
    from bfs2.ui.dashboard.app import build_dash_app

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


def _callback(*, output: str | None = None, input_id: str | None = None):
    """The global server callback whose output key contains ``output`` or whose inputs include ``input_id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in reversed(list(GLOBAL_CALLBACK_MAP.items())):
        if "callback" not in entry:
            continue
        if output is not None and output not in key:
            continue
        if input_id is not None and not any(f"{i['id']}.{i['property']}" == input_id for i in entry["inputs"]):
            continue
        return key, entry["callback"].__wrapped__
    raise LookupError(output or input_id)


def _outputs(key: str) -> list[str]:
    return [part.split("@")[0] for part in key.strip(".").split("...")]


def _call(fn, trigger: str, *args, **kwargs):
    """Call a callback closure with ``ctx.triggered`` set to ``trigger``; unnamed keyword parameters are None."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    if kwargs:
        kwargs = {name: kwargs.get(name) for name in inspect.signature(fn).parameters}
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": 1}]))
    try:
        return fn(*args, **kwargs)
    finally:
        context_value.reset(token)


# ------------------------------------------------------------------ rail helpers
@pytest.mark.unit
def test_napari_disabled_only_on_all_scenes():
    assert napari_disabled(ALL_SCENES) is True
    assert napari_disabled("S3") is False
    assert napari_disabled(None) is False


@pytest.mark.unit
def test_scene_from_plate_selection_picks_the_tile_scene_or_goes_back_to_all():
    options = [ALL_SCENES, "S0", "S7"]
    assert scene_from_plate_selection({"scene": "S7", "scenes": ["S7"]}, options) == "S7"
    assert scene_from_plate_selection({"scene": "S9"}, options) is None  # not a picker option
    assert scene_from_plate_selection(None, options) == ALL_SCENES
    assert scene_from_plate_selection(None, ["S0", "S7"]) is None  # a mode without "All scenes"


# ------------------------------------------------------------------ modes
@pytest.mark.unit
def test_dose_column_is_a_dose_named_metadata_grouping_column_never_its_unit():
    assert dose_column(DOSE_TRAITS) == "Metadata_Concentration"
    assert dose_column(_traits(group_cols=("Metadata_ConcentrationUnit", "Metadata_Dose"))) == "Metadata_Dose"
    assert dose_column(_traits()) is None


@pytest.mark.unit
def test_dose_response_is_a_plate_chart_type_disabled_without_doses():
    plate = {o["value"]: o for o in allowed_chart_types(MODE_SPECS["plate"], _traits())}
    assert plate[DOSE_RESPONSE_CHART]["disabled"] is True
    assert "plate map with concentrations" in plate[DOSE_RESPONSE_CHART]["label"]
    enabled = {o["value"]: o for o in allowed_chart_types(MODE_SPECS["plate"], DOSE_TRAITS)}
    assert not enabled[DOSE_RESPONSE_CHART].get("disabled")
    for mode in ("tracking", "timelapse", "single"):
        assert DOSE_RESPONSE_CHART not in [o["value"] for o in allowed_chart_types(MODE_SPECS[mode], DOSE_TRAITS)]
    assert DOSE_RESPONSE_CHART not in MODE_SPECS["plate"].panel_types  # a primary chart only


@pytest.mark.unit
def test_plate_default_with_doses_is_the_dose_response_chart_beside_a_plate_map():
    cfg = default_view_config(
        MODE_SPECS["plate"], DOSE_TRAITS, numeric_cols=(VOL, FEAT), registered_panel_types=PANEL_TYPES, all_scenes=True
    )
    filters = cfg["filters"]
    assert (filters["chart_type"], filters["color_by"], filters["y"], filters["scene"]) == (
        DOSE_RESPONSE_CHART,
        "Metadata_Compound",
        [VOL],
        ALL_SCENES,
    )
    assert [(i["i"], i["type"]) for i in cfg["layout"]] == [("panel-chart", "chart"), ("panel-default-1", "plate_map")]
    assert cfg["layout"][1]["plate_map"] == {"statistic": "median", "feature": VOL}
    # The plate map's settings survive the sanitizer and come back on the panel model.
    sanitized, notes = sanitize_view_config(cfg, MODE_SPECS["plate"], DOSE_TRAITS, registered_panel_types=PANEL_TYPES)
    assert not notes
    assert panels_from_view_config(sanitized)[1]["plate_map"] == {"statistic": "median", "feature": VOL}
    # Without a registered plate map the chart stands alone; without doses the box default is unchanged.
    alone = default_view_config(MODE_SPECS["plate"], DOSE_TRAITS, registered_panel_types=("box", "table"))
    assert [i["type"] for i in alone["layout"]] == ["chart"]
    assert default_view_config(MODE_SPECS["plate"], _traits())["filters"]["chart_type"] == "box"


# ------------------------------------------------------------------ panel model and presets
@pytest.mark.unit
def test_plate_map_is_a_registered_panel_type_and_keeps_its_settings():
    assert "plate_map" in PANEL_TYPES
    entry = normalize_panel({"id": "p1", "type": "plate_map", "plate_map": {"statistic": "mean"}})
    assert entry["plate_map"] == {"statistic": "mean"}
    assert "plate_map" not in normalize_panel({"id": "p2", "type": "box"})


@pytest.mark.unit
def test_view_config_round_trips_the_plate_map_settings():
    panels = [
        {"id": "panel-chart", "type": "chart"},
        {"id": "p1", "type": "plate_map", "plate_map": {"statistic": "mean", "feature": VOL}},
        {"id": "p2", "type": "box"},
    ]
    cfg = serialize_view_config(panels, [], {})
    assert cfg["layout"][1]["plate_map"] == {"statistic": "mean", "feature": VOL}
    assert "plate_map" not in cfg["layout"][2]
    restored = panels_from_view_config(cfg)
    assert restored[1]["plate_map"] == {"statistic": "mean", "feature": VOL}
    assert "plate_map" not in restored[2]
    # Only a plate-map item restores one.
    cfg["layout"][2]["plate_map"] = {"statistic": "count"}
    assert "plate_map" not in panels_from_view_config(cfg)[2]


@pytest.mark.unit
def test_config_is_stale_compares_only_the_settings_the_model_names():
    live = plate_map_panel.PlateMapSettings(statistic="median", feature=VOL, class_col="predicted_class").to_dict()
    assert not plate_map_panel.config_is_stale(None, live)
    assert not plate_map_panel.config_is_stale({"statistic": "median", "feature": VOL}, live)
    assert plate_map_panel.config_is_stale({"statistic": "mean"}, live)
    assert plate_map_panel.config_is_stale({**live, "reverse": True}, live)


@pytest.mark.unit
def test_stale_panel_ids_and_sync_panel_configs():
    ids = [{"type": "pmp-config", "panel": "p1"}, {"type": "pmp-config", "panel": "p2"}]
    live = [{"statistic": "count"}, {"statistic": "mean"}]
    panels = [
        {"id": "panel-chart", "type": "chart"},
        {"id": "p1", "type": "plate_map", "plate_map": {"statistic": "mean"}},
        {"id": "p2", "type": "plate_map"},
        {"id": "p3", "type": "plate_map", "plate_map": {"statistic": "mean"}},  # not mounted
    ]
    assert plate_map_panel.stale_panel_ids(panels, ids, live) == {"p1"}
    synced = plate_map_panel.sync_panel_configs(panels, ids, live)
    assert synced is not None
    assert [p.get("plate_map") for p in synced] == [
        None,
        {"statistic": "count"},
        {"statistic": "mean"},
        {"statistic": "mean"},
    ]
    assert plate_map_panel.sync_panel_configs(synced, ids, live) is None
    assert plate_map_panel.stale_panel_ids(synced, ids, live) == set()


@pytest.mark.unit
def test_store_has_predictions_asks_a_store_method_not_the_property():
    class _Traits:
        has_predictions = True

    class _Store:
        @property
        def has_predictions(self):  # pragma: no cover - must not be read
            raise AssertionError("read the property")

        def dataset_traits(self):
            return _Traits()

    class _Plain:
        has_predictions = True

    assert plate_map_panel.store_has_predictions(_Store()) is True
    assert plate_map_panel.store_has_predictions(_Plain()) is True
    assert plate_map_panel.store_has_predictions(object()) is False


@pytest.mark.unit
@needs_dash
def test_viewer_panel_context_reads_the_filter_state_store(tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.filter_state import FILTER_STATE_ID, FilterState

    vctx = build_viewer_context(_store(tmp_path), DashboardConfig(project_root=str(tmp_path)))
    pctx = plate_map_panel.viewer_panel_context(vctx)
    assert pctx.store is vctx.store
    assert [(name, dep.component_id) for name, dep in pctx.filter_inputs] == [
        ("filter_state", FILTER_STATE_ID),
        ("store_rev", "dv-store-rev"),
    ]
    assert pctx.filter_spec_fn({"filter_state": None}) == FilterSpec()
    state = FilterState.from_controls(scene="S2", conf=[0.0, 1.0], qc_mode="exclude").to_store()
    assert pctx.filter_spec_fn({"filter_state": state}).scene == "S2"
    # The map drops the scene itself; a context naming its own inputs passes through.
    assert plate_map_panel.viewer_panel_context(pctx) is pctx


# ------------------------------------------------------------------ figure
def _wells() -> pd.DataFrame:
    rows = [{"dose": d, "role": "treated", "value": 10.0 * d + r, "g": "A"} for d in (0.1, 1.0, 10.0) for r in (0, 2)]
    rows += [
        {"dose": 0.0, "role": "vehicle", "value": 5.0, "g": "DMSO"},
        {"dose": float("nan"), "role": "poscon", "value": 1.0, "g": "N"},
    ]
    rows += [{"dose": float("nan"), "role": "undosed", "value": 99.0, "g": None}]
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_dose_level_summary_is_mean_and_sd_per_dose():
    levels = dose_level_summary(_wells()[lambda f: f["role"] == "treated"])
    assert [(d, m, round(s, 6), n) for d, m, s, n in levels] == [
        (0.1, 2.0, round(2**0.5, 6), 2),
        (1.0, 11.0, round(2**0.5, 6), 2),
        (10.0, 101.0, round(2**0.5, 6), 2),
    ]


@pytest.mark.unit
def test_build_dose_response_log_axis_vehicle_left_and_poscon_right():
    from bfs2.analytics.dose_response import dose_axis

    wells = _wells()
    axis = dose_axis(wells.loc[wells["role"].isin(["treated", "vehicle"]), "dose"], "uM")
    fig = build_dose_response(wells, axis, group="g", color_map={"A": "#123456"}, y_title="Median volume per well")
    layout = fig.layout
    assert layout.xaxis.type == "log"
    ticks = dict(zip(layout.xaxis.ticktext, layout.xaxis.tickvals, strict=True))
    assert ticks["vehicle"] < 0.1 < 10.0 < ticks["poscon"]
    names = [t.name for t in fig.data]
    assert names == ["A", "A mean ± SD", "vehicle", "positive control"]
    assert fig.data[0].marker.color == "#123456"
    assert list(fig.data[1].error_y.array) == pytest.approx([2**0.5] * 3)
    assert 99.0 not in [y for t in fig.data for y in (t.y or [])]  # undosed wells are left out
    assert layout.yaxis.title.text == "Median volume per well"


@pytest.mark.unit
def test_build_dose_response_without_a_treated_well_says_so():
    from bfs2.analytics.dose_response import dose_axis

    wells = _wells()[lambda f: f["role"] != "treated"]
    fig = build_dose_response(wells, dose_axis([0.0, 1.0]), group="g")
    assert "No well has a dose above 0" in fig.layout.annotations[0].text


# ------------------------------------------------------------------ quartile box
@pytest.mark.unit
def test_use_quartile_box_threshold():
    assert chart_spec.use_quartile_box("box", chart_spec.QUARTILE_BOX_MIN_ROWS + 1)
    assert chart_spec.use_quartile_box("violin", 10**6)
    assert not chart_spec.use_quartile_box("box", chart_spec.QUARTILE_BOX_MIN_ROWS)
    assert not chart_spec.use_quartile_box("histogram", 10**6)


@pytest.mark.unit
def test_quartile_box_frame_above_the_threshold(tmp_path, monkeypatch):
    store = _store(tmp_path)
    spec = ChartSpec(chart_type="box", x="scene_key", y=VOL)
    assert chart_spec.quartile_box_frame(store, spec, None, None, None) is None  # 24 values: raw
    monkeypatch.setattr(chart_spec, "QUARTILE_BOX_MIN_ROWS", 3)
    summary = chart_spec.quartile_box_frame(store, spec, None, None, None)
    assert summary is not None and len(summary) == 6
    first = summary.set_index("scene_key").loc["S0"]
    assert (first["median"], first["q1"], first["q3"]) == (101.5, 100.75, 102.25)
    # Narrowed by scene and filters like the raw query.
    one = chart_spec.quartile_box_frame(store, spec, "S2", None, FilterSpec())
    assert one is not None and one["scene_key"].tolist() == ["S2"]
    # A store without filtered relations, or an X with too many groups, keeps the raw values.
    assert chart_spec.quartile_box_frame(object(), spec, None, None, None) is None
    monkeypatch.setattr(chart_spec, "MAX_QUARTILE_GROUPS", 3)
    assert chart_spec.quartile_box_frame(store, spec, None, None, None) is None


@pytest.mark.unit
def test_quartile_box_frame_counts_a_y_column_whose_name_holds_a_quote(tmp_path, monkeypatch):
    # Regression: the NOT NULL count quoted spec.y without doubling its '"', so a feature such as
    # 'ratio "raw"' broke the box chart's SQL instead of summarising it.
    _write_plate(tmp_path)
    feat = tmp_path / "features" / "features.parquet"
    frame = pd.read_parquet(feat)
    frame['ratio "raw"'] = frame[VOL]
    frame.to_parquet(feat)
    store = TrackDataStore(discover_sources(tmp_path))
    monkeypatch.setattr(chart_spec, "QUARTILE_BOX_MIN_ROWS", 3)
    summary = chart_spec.quartile_box_frame(
        store, ChartSpec(chart_type="box", x="scene_key", y='ratio "raw"'), None, None, None
    )
    assert summary is not None and len(summary) == 6
    assert summary.set_index("scene_key").loc["S0", "median"] == 101.5


@pytest.mark.unit
def test_query_for_spec_box_carries_its_grouping_columns(tmp_path):
    # Regression: the box/violin frame carried only scene_key/track_id/predicted_class, so a box
    # grouped by a plate-map column (Metadata_Compound) silently grouped by its colour instead.
    store = _store(tmp_path, dosed=True)
    spec = ChartSpec(chart_type="box", x="Metadata_Compound", y=VOL, color_by="Metadata_control_type")
    frame = chart_spec.query_for_spec(store, spec, None, None, filter_spec=FilterSpec())
    assert {"Metadata_Compound", "Metadata_control_type"} <= set(frame.columns)


# ------------------------------------------------------------------ dose chart from the store
@pytest.mark.unit
def test_dose_response_view_plots_per_scene_medians_from_the_plate_map(tmp_path):
    from bfs2.ui.dashboard.chart_callbacks import dose_response_view

    store = _store(tmp_path, dosed=True)
    fig, badge, context = dose_response_view(store, FilterSpec(scene="P1_S0"), [VOL], None, str(tmp_path))
    treated = next(t for t in fig.data if t.name == "Stauro")
    got = dict(zip(treated.x, treated.y, strict=True))
    assert got == {10.0: 101.5, 1.0: 201.5, 0.1: 301.5, 0.01: 401.5}  # medians of every scene, not just S0
    assert fig.layout.xaxis.type == "log" and "vehicle" in fig.layout.xaxis.ticktext
    assert badge.startswith("6 scenes (no well metadata)")
    assert context == {
        "dose_column": "Metadata_Concentration",
        "group_column": "Metadata_Compound",
        "unit": "uM",
        "readout": "median",
        "feature": VOL,
        "aggregation_level": "site",
    }


@pytest.mark.unit
def test_dose_response_view_without_doses_explains_and_carries_no_context(tmp_path):
    from bfs2.ui.dashboard.chart_callbacks import dose_response_view

    fig, badge, context = dose_response_view(_store(tmp_path), None, VOL, None)
    assert "No dose column" in fig.layout.annotations[0].text
    assert badge == "Dose-response: nothing to plot" and context == {}


# ------------------------------------------------------------------ callbacks
def _chart_kwargs(**over):
    from bfs2.ui.dashboard.filter_state import FilterState

    base = {
        "filter_data": FilterState.from_controls(scene=ALL_SCENES, conf=[0.0, 1.0], qc_mode="exclude").to_store(),
        "chart_type": "scatter",
        "x": FEAT,
        "y": [VOL],
        "color_by": "(none)",
        "facet_by": "(none)",
        "max_tracks": 50,
        "marker_size": 6,
        "fits": [],
        "three_d_mode": "trajectory",
        "x_units": "frames",
        "_store_rev": 0,
    }
    base.update(over)
    return base


@pytest.mark.unit
@needs_dash
def test_main_chart_dose_response_path_publishes_a_scene_free_context(tmp_path):
    _build(_store(tmp_path, dosed=True), tmp_path)
    key, fn = _callback(output="dv-chart.figure")
    out = _call(fn, "dv-chart-type.value", **_chart_kwargs(chart_type=DOSE_RESPONSE_CHART))
    names = _outputs(key)
    fig, badge, context = (
        out[names.index(n)] for n in ("dv-chart.figure", "dv-track-count.children", "dv-chart-context.data")
    )
    assert fig.layout.xaxis.type == "log" and badge.startswith("6 scenes")
    assert context["chart_type"] == DOSE_RESPONSE_CHART and context["scene"] is None
    assert context["x"] == "Metadata_Concentration" and context["color"] == "Metadata_Compound"
    assert context["dose"]["readout"] == "median"
    # The scene pick does not change the context (a fit stays valid across scenes).
    from bfs2.ui.dashboard.filter_state import FilterState

    other = _chart_kwargs(chart_type=DOSE_RESPONSE_CHART)
    other["filter_data"] = FilterState.from_controls(scene="S3", conf=[0.0, 1.0], qc_mode="exclude").to_store()
    assert _call(fn, "dv-filter-state.data", **other)[names.index("dv-chart-context.data")] == context


@pytest.mark.unit
@needs_dash
@pytest.mark.parametrize("mode", ["mean", "trajectory", "time"])
def test_untracked_scatter3d_draws_objects_in_every_3d_mode(tmp_path, mode):
    # Regression: the "mean" mode averaged tracks, so an untracked plate drew nothing ("Showing 0 of 0 tracks").
    _build(_store(tmp_path), tmp_path)
    key, fn = _callback(output="dv-chart.figure")
    out = _call(fn, "dv-chart-type.value", **_chart_kwargs(chart_type="scatter3d", three_d_mode=mode, anim_tp=0))
    names = _outputs(key)
    fig, badge = out[names.index("dv-chart.figure")], out[names.index("dv-track-count.children")]
    assert sum(0 if t.x is None else len(t.x) for t in fig.data) == 24
    assert badge == "Showing 24 objects (no tracking results)"


@pytest.mark.unit
@needs_dash
def test_plate_map_save_rebuilds_the_store_and_bumps_the_store_rev(tmp_path):
    from dash import no_update

    from bfs2.ui.dashboard.launch import _StoreProxy

    proxy = _StoreProxy(_store(tmp_path))
    _build(proxy, tmp_path)
    assert "Metadata_Concentration" not in proxy.all_columns()
    _key, fn = _callback(input_id="dv-pme-rev.data")
    _write_dose_map(tmp_path)
    # The States after the store rev are the X / Y / Color / Facet / class pickers, then the filter state.
    picks = ("timepoint", [VOL], "(none)", "(none)", [], None)
    assert _call(fn, "dv-pme-rev.data", 1, None, [], 4, *picks)[0] == 5
    assert {"Metadata_Concentration", "Metadata_Compound"} <= set(proxy.all_columns())
    # A store that cannot be swapped is left alone.
    _build(_store(tmp_path / "plain"), tmp_path / "plain")
    _key, fn = _callback(input_id="dv-pme-rev.data")
    assert all(out is no_update for out in _call(fn, "dv-pme-rev.data", 1, None, [], 4, *picks))


@pytest.mark.unit
@needs_dash
def test_views_and_mode_defaults_see_a_plate_map_saved_this_session(tmp_path):
    # Regression (wiring merge): the mode default and a loaded view were sanitized with
    # the launch-time traits and columns, so after a plate-map save a dose_response view
    # came back as a box until the next launch.
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.launch import _StoreProxy
    from bfs2.ui.dashboard.view_config import _LOAD_ORDER, mode_default_view_config, view_config_outputs

    proxy = _StoreProxy(_store(tmp_path))
    vctx = build_viewer_context(proxy, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert mode_default_view_config(vctx, "plate")["filters"]["chart_type"] == "box"
    _write_dose_map(tmp_path)
    proxy.swap(TrackDataStore(discover_sources(tmp_path)))
    default = mode_default_view_config(vctx, "plate")
    assert default["filters"]["chart_type"] == DOSE_RESPONSE_CHART
    values = dict(zip(_LOAD_ORDER, view_config_outputs(vctx, default, mode="plate"), strict=False))
    assert values["chart_type"] == DOSE_RESPONSE_CHART


@pytest.mark.unit
@needs_dash
def test_tile_click_sets_the_scene_and_napari_follows_it(tmp_path):
    from dash import no_update

    _build(_store(tmp_path), tmp_path)
    _key, scene_fn = _callback(input_id=f"{plate_map_panel.SELECTED_STORE_ID}.data")
    options = [{"value": ALL_SCENES, "label": "All"}, {"value": "S0", "label": "S0"}, {"value": "S4", "label": "S4"}]
    assert _call(scene_fn, "pmp-selected-scene.data", {"scene": "S4", "scenes": ["S4"]}, options) == "S4"
    assert _call(scene_fn, "pmp-selected-scene.data", None, options) == ALL_SCENES
    assert _call(scene_fn, "pmp-selected-scene.data", None, options[1:]) is no_update
    _key, napari_fn = _callback(output="dv-napari-btn.disabled")
    all_scenes = FilterState.from_controls(scene=ALL_SCENES).to_store()
    assert _call(napari_fn, "dv-filter-state.data", all_scenes)[::2] == (True, {})
    s0 = FilterState.from_controls(scene="S0").to_store()
    assert _call(napari_fn, "dv-filter-state.data", s0)[::2] == (False, {"display": "none"})


@pytest.mark.unit
@needs_dash
def test_plate_map_sync_and_grid_rebuild_of_a_loaded_settings(tmp_path):
    from dash import no_update

    _build(_store(tmp_path), tmp_path)
    _key, sync = _callback(output="dv-panels.data", input_id='{"panel":["ALL"],"type":"pmp-config"}.data')
    ids = [{"type": "pmp-config", "panel": "p1"}]
    panels = [{"id": "panel-chart", "type": "chart"}, {"id": "p1", "type": "plate_map"}]
    synced = _call(sync, "pmp-config", [{"statistic": "mean"}], ids, panels)
    assert synced[1]["plate_map"] == {"statistic": "mean"}
    assert _call(sync, "pmp-config", [{"statistic": "mean"}], ids, synced) is no_update

    from dash import Patch

    from bfs2.ui.dashboard.context import PRIMARY_PANEL_IDS
    from bfs2.ui.dashboard.panel_render import grid_item_types

    key, grid = _callback(output="dv-grid.items")
    loaded = [
        {"id": "panel-chart", "type": "chart"},
        {"id": "p1", "type": "plate_map", "plate_map": {"statistic": "count"}},
    ]
    mounted = ["panel-chart", "p1"]
    args = (loaded, None, [], mounted, grid_item_types(loaded, PRIMARY_PANEL_IDS), [], [], None)
    items = _outputs(key).index("dv-grid.items")
    # The kept plate map shows "mean" but the loaded view says "count": it is rebuilt from the view.
    assert isinstance(_call(grid, "dv-panels.data", *args, [{"statistic": "mean"}], ids)[items], Patch)
    assert _call(grid, "dv-panels.data", *args, [{"statistic": "count"}], ids)[items] is no_update


@pytest.mark.unit
@needs_dash
def test_plate_modules_bind_only_ids_in_the_layout(tmp_path):
    """The plate map's and the editor's callbacks (registered on the app) bind fixed ids that exist."""
    import json

    from dash.development.base_component import Component

    app = _build(_store(tmp_path), tmp_path)
    ids: set[str] = set()

    def walk(node):
        if isinstance(node, (list, tuple)):
            for child in node:
                walk(child)
            return
        if not isinstance(node, Component):
            return
        cid = getattr(node, "id", None)
        if isinstance(cid, str):
            ids.add(cid)
        for prop in node._prop_names:
            value = getattr(node, prop, None)
            if isinstance(value, (Component, list, tuple)):
                walk(value)

    walk(app.layout)
    fixed = {
        dep["id"]
        for spec in app._callback_list
        for dep in (*spec["inputs"], *spec["state"])
        if not str(dep["id"]).startswith("{")
    }
    assert fixed and fixed <= ids, sorted(fixed - ids)
    assert {"dv-filter-state", "dv-store-rev", plate_map_panel.SELECTED_STORE_ID, "dv-pme-rev"} <= fixed | ids
    assert json.dumps(sorted(fixed))  # every id is a plain string


@pytest.mark.unit
@needs_dash
def test_editor_sits_in_the_rail_data_section(tmp_path):
    from bfs2.ui.dashboard import rail
    from bfs2.ui.dashboard.app import build_viewer_context

    vctx = build_viewer_context(_store(tmp_path), DashboardConfig(project_root=str(tmp_path)))

    def editor_wrapper(node):
        """The Div whose children are the editor's components (button first)."""
        from dash.development.base_component import Component

        if isinstance(node, (list, tuple)):
            return next((w for w in (editor_wrapper(c) for c in node) if w is not None), None)
        if not isinstance(node, Component):
            return None
        kids = getattr(node, "children", None)
        if isinstance(kids, list) and kids and getattr(kids[0], "id", None) == "dv-pme-open":
            return node
        for prop in node._prop_names:
            value = getattr(node, prop, None)
            if isinstance(value, (Component, list, tuple)):
                found = editor_wrapper(value)
                if found is not None:
                    return found
        return None

    navbar = rail.components(vctx)[0]
    wrapper = editor_wrapper(navbar)
    assert [getattr(c, "id", None) for c in wrapper.children] == [
        "dv-pme-open",
        "dv-pme-modal",
        "dv-pme-rev",
        "dv-pme-download",
    ]
    assert wrapper.style == {} and "dv-napari-hint" in str(navbar)
    # A gated field, so a view-mode switch shows or hides it (rail_visibility).
    assert wrapper.id == {"type": rail.DV_MODAL, "key": "plate_map_editor"}

    class _Merged:
        """The store, reporting two projects (a comparison)."""

        def __init__(self, store):
            self._store = store

        def __getattr__(self, name):
            return getattr(self._store, name)

        def dataset_traits(self):
            return replace(self._store.dataset_traits(), n_datasets=2)

    merged = rail.components(replace(vctx, store=_Merged(vctx.store)))[0]
    assert editor_wrapper(merged).style == {"display": "none"}  # one project at a time
    tracking = rail.components(replace(vctx, view_mode=replace(vctx.view_mode, mode="tracking")))[0]
    assert editor_wrapper(tracking).style == {"display": "none"}  # a tracked movie has no plate map
