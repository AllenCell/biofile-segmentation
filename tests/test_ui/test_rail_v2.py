"""Rail v2 (P1-07): accordion sections, mode-gated fields, scene / classifier / timepoint pickers."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.analytics.track_plots import ChartSpec
from bfs2.ui.dashboard.chart_spec import filtered_track_ids, query_for_spec
from bfs2.ui.dashboard.context import NONE_OPTION, DashboardConfig, _normalize_dropdown
from bfs2.ui.dashboard.modes import ALL_SCENES, MODE_SPECS, RAIL_KEYS
from bfs2.ui.dashboard.rail import (
    DV_MODAL,
    DV_RAIL_SECTION,
    PLATE_MAP_EDITOR_MODES,
    RAIL_ACCORDION_ID,
    RAIL_OWN_KEYS,
    RAIL_SECTIONS,
    classifier_full_path,
    classifier_select_options,
    control_options,
    qc_badge,
    rail_mode_spec,
    rail_refresh,
    rail_visibility,
    scene_options,
    section_visibility,
    short_classifier_label,
    timepoint_slider_props,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

pytestmark = pytest.mark.unit

VOL = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C0"
RUN_NEW = "random_forest_classifier_20260414_133003"
RUN_OLD = "random_forest_classifier_20260329_215617"

# Every control id the rail had before v2; other modules bind them as Inputs/States.
RAIL_V1_IDS = {
    "dv-navbar",
    "dv-navbar-width",
    "dv-navbar-px",
    "dv-rail-resizer",
    "dv-scene",
    "dv-max-tracks",
    "dv-tracks",
    "dv-classifier",
    "dv-compare-classifiers",
    "dv-classifier-status",
    "dv-chart-type",
    "dv-x",
    "dv-y",
    "dv-color",
    "dv-facet",
    "dv-marker-size",
    "dv-trellis-cols",
    "dv-interval-min",
    "dv-x-units",
    "dv-nn-k",
    "dv-nn-add",
    "dv-3d-mode",
    "dv-3d-timepoint",
    "dv-3d-play",
    "dv-3d-show-unselected",
    "dv-3d-unselected-opacity",
    "dv-zone-x",
    "dv-zone-y",
    "dv-zone-z",
    "dv-zone-select",
    "dv-class-filter",
    "dv-conf-filter",
    "dv-tp-filter",
    "dv-cat-filter-col",
    "dv-cat-filter-vals",
    "dv-outlier-direction",
    "dv-outlier-factor",
    "dv-min-track-length",
    "dv-qc-mode",
    "dv-export-outliers-btn",
    "dv-export-outliers-status",
    "dv-reset-filters",
    "dv-napari-btn",
    "dv-export-btn",
    "dv-export-png-btn",
    "dv-export-svg-btn",
    "dv-export-status",
    "dv-mp4-btn",
    "dv-mp4-fps",
    "dv-mp4-status",
}
TRACKING_IDS = ("dv-max-tracks", "dv-tracks", "dv-trellis-cols", "dv-min-track-length", "dv-mp4-btn", "dv-3d-mode")


# ----------------------------------------------------------------- fixtures
def _write_predictions(root: Path, run: str, rows: pd.DataFrame, classes: list[str]) -> None:
    run_dir = root / "classifier_predictions" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    out = rows[["scene_id", "timepoint", "object_id"]].copy()
    out["predicted_class"] = classes
    out["confidence"] = 0.8
    out.to_csv(run_dir / "predictions.csv", index=False)


def _plate_root(root: Path, *, runs: tuple[str, ...] = (RUN_NEW,)) -> Path:
    """Three scenes (S0, S2, S10), one timepoint, no tracking; one classifier run per ``runs``."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(
        {
            "scene_id": ["S10", "S10", "S2", "S0", "S0", "S0"],
            "timepoint": [0] * 6,
            "object_id": [1, 2, 1, 1, 2, 3],
            VOL: [10.0, 12.0, 11.0, 13.0, 30.0, 9.0],
            FEAT: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    rows.to_parquet(feat / "features.parquet")
    for n, run in enumerate(runs):
        _write_predictions(root, run, rows, ["A", "B", "A", "B", "A", "C" if n else "B"])
        stamp = 1_700_000_000 + 1000 * (len(runs) - n)  # the first run is the newest
        os.utime(root / "classifier_predictions" / run / "predictions.csv", (stamp, stamp))
    return root


def _tracked_root(root: Path) -> Path:
    """One scene, three timepoints, two tracks, no classifier."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 6,
            "timepoint": [0, 1, 2, 0, 1, 2],
            "object_id": [1, 1, 1, 2, 2, 2],
            VOL: [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            FEAT: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 6,
            "timepoint": [0, 1, 2, 0, 1, 2],
            "object_id": [1, 1, 1, 2, 2, 2],
            "track_id": [100, 100, 100, 200, 200, 200],
            "parent_id": [-1] * 6,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return root


def _store(root: Path, **kw) -> TrackDataStore:
    return TrackDataStore(discover_sources(root, **kw))


def _traits(**kw) -> DatasetTraits:
    base = {
        "n_objects": 100,
        "n_scenes": 25,
        "max_timepoints": 1,
        "tracked_scenes": 0,
        "n_tracks": 0,
        "has_lineage": False,
        "has_predictions": True,
        "has_confidence": True,
        "is_3d": True,
        "size_col": VOL,
        "well_col": None,
        "group_cols": ("scene_key",),
        "class_cols": ("predicted_class",),
    }
    base.update(kw)
    return DatasetTraits(**base)


def _app(root: Path, **kw):
    from bfs2.ui.dashboard.app import build_dash_app

    return build_dash_app(_store(root, **kw), DashboardConfig(project_root=str(root), session_id="s"))


def _walk(node):
    """Every component in a layout tree, through every prop that holds components."""
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            yield from _walk(child)
        return
    if not isinstance(node, Component):
        return
    yield node
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            yield from _walk(value)


def _key(cid) -> str:
    return json.dumps(cid, sort_keys=True) if isinstance(cid, dict) else str(cid)


def _by_id(layout) -> dict:
    return {_key(c.id): c for c in _walk(layout) if getattr(c, "id", None) is not None}


def _path_to(node, comp_id) -> list:
    """The components from ``node`` down to the one with ``comp_id``, through every component prop."""
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            sub = _path_to(child, comp_id)
            if sub:
                return sub
        return []
    if not isinstance(node, Component):
        return []
    if getattr(node, "id", None) == comp_id:
        return [node]
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            sub = _path_to(value, comp_id)
            if sub:
                return [node, *sub]
    return []


def _is_hidden(layout, comp_id) -> bool:
    path = _path_to(layout, comp_id)
    assert path, f"{comp_id} not in layout"
    return any((getattr(n, "style", None) or {}).get("display") == "none" for n in path)


def _section_of(layout, comp_id) -> str:
    for node in _path_to(layout, comp_id):
        cid = getattr(node, "id", None)
        if isinstance(cid, dict) and cid.get("type") == DV_RAIL_SECTION:
            return cid["key"]
    raise AssertionError(f"{comp_id} is in no rail section")


# --------------------------------------------------------- classifier labels
def test_short_classifier_label_turns_the_run_stamp_into_a_date():
    assert short_classifier_label(f"classifier_predictions/{RUN_NEW}") == "random_forest_classifier · 2026-04-14 13:30"
    assert short_classifier_label(f"classifier_predictions\\{RUN_NEW}") == "random_forest_classifier · 2026-04-14 13:30"
    assert short_classifier_label("runs/svm_20260102") == "svm · 2026-01-02"


def test_short_classifier_label_dates_an_unstamped_run_from_its_mtime():
    assert short_classifier_label("classifier_predictions/rf_v2") == "rf_v2"
    label = short_classifier_label("classifier_predictions/rf_v2", mtime=1_700_000_000)
    assert label.startswith("rf_v2 · 2023-11-1")
    # An impossible stamp is not a date.
    assert short_classifier_label("rf_20261399_999999") == "rf_20261399_999999"


def test_classifier_select_options_keep_the_run_name_as_value(tmp_path):
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD, "rf_plain"))
    from bfs2.ui.dashboard.rail import classifier_options

    opts = classifier_select_options(classifier_options(str(root)), str(root))
    by_value = {o["value"]: o["label"] for o in opts}
    assert by_value[f"classifier_predictions/{RUN_NEW}"] == "random_forest_classifier · 2026-04-14 13:30"
    assert by_value[f"classifier_predictions/{RUN_OLD}"] == "random_forest_classifier · 2026-03-29 21:56"
    assert by_value["classifier_predictions/rf_plain"].startswith("rf_plain · ")


def test_classifier_select_options_colliding_labels_keep_their_names():
    names = ["a/rf_20260414_133003", "b/rf_20260414_133059"]
    opts = classifier_select_options([{"value": n} for n in names], None)
    assert [o["label"] for o in opts] == names


def test_classifier_full_path_joins_the_project_root():
    assert classifier_full_path(None, "/p") == ""
    assert classifier_full_path("classifier_predictions/run", "/p") == os.path.normpath("/p/classifier_predictions/run")


# --------------------------------------------------------------- scene picker
def test_scene_options_natural_order_with_all_scenes_first():
    opts = scene_options(["S10", "S2", "S0", "S1"], allow_all=True)
    assert [o["value"] for o in opts] == [ALL_SCENES, "S0", "S1", "S2", "S10"]
    assert opts[0]["label"] == "All scenes (4)"


def test_scene_options_no_all_for_one_scene_or_a_mode_without_it():
    assert [o["value"] for o in scene_options(["S0"], allow_all=True)] == ["S0"]
    assert [o["value"] for o in scene_options(["S1", "S0"], allow_all=False)] == ["S0", "S1"]


def test_scene_options_label_composite_scenes_by_project():
    scenes = ["L25::S0", "L3.15::S10", "L3.15::S2"]
    labels = {"L3.15::S2": "3.15% :: S2", "L3.15::S10": "3.15% :: S10"}
    opts = scene_options(scenes, allow_all=True, labels=labels)
    assert opts[0] == {"label": "All scenes (3)", "value": ALL_SCENES}
    assert opts[1:] == [
        {"label": "3.15% :: S2", "value": "L3.15::S2"},
        {"label": "3.15% :: S10", "value": "L3.15::S10"},
        {"label": "L25::S0", "value": "L25::S0"},
    ]


def test_all_scenes_means_no_scene_filter():
    assert _normalize_dropdown(ALL_SCENES) is None
    assert _normalize_dropdown("S0") == "S0"


def test_query_for_spec_on_all_scenes_reads_every_scene(tmp_path):
    """Regression: the raw "__all__" value used to filter on a scene that does not exist."""
    store = _store(_plate_root(tmp_path))
    spec = ChartSpec(chart_type="histogram", x=None, y=VOL)
    assert len(query_for_spec(store, spec, ALL_SCENES, None)) == 6
    assert len(query_for_spec(store, spec, "S0", None)) == 3
    scatter = ChartSpec(chart_type="scatter", x=FEAT, y=VOL)
    assert len(query_for_spec(store, scatter, ALL_SCENES, None)) == 6


def test_filtered_track_ids_on_all_scenes_reads_every_scene(tmp_path):
    store = _store(_tracked_root(tmp_path))
    assert filtered_track_ids(store, ALL_SCENES) == [100, 200]


# --------------------------------------------------------- timepoint slider
def test_timepoint_slider_props_whole_frames_and_no_minimum_range():
    props = timepoint_slider_props(0, 29)
    assert props["step"] == 1 and props["minRange"] == 0
    assert (props["min"], props["max"], props["value"]) == (0, 29, [0, 29])
    assert all(isinstance(v, int) for v in props["value"])


def test_timepoint_slider_props_single_timepoint_is_well_defined():
    props = timepoint_slider_props(3, 3)
    assert (props["min"], props["max"], props["value"]) == (3, 4, [3, 3])


# --------------------------------------------------------------- visibility
def test_rail_visibility_plate_hides_track_time_and_3d_fields():
    traits = _traits()
    vis = rail_visibility(rail_mode_spec(traits), traits, n_classifier_runs=3, has_primary=True)
    assert set(vis) == set(RAIL_KEYS) | set(RAIL_OWN_KEYS)
    assert vis["datasets"] is False  # one project: no Projects selector
    for key in ("max_tracks", "tracks", "trellis_cols", "min_track_length", "mp4", "tp_filter", "3d_mode", "zone"):
        assert vis[key] is False, key
    for key in ("scene", "class", "confidence", "outlier", "classifier", "compare"):
        assert vis[key] is True, key


def test_rail_visibility_tracking_shows_the_track_fields():
    traits = _traits(
        n_scenes=1, max_timepoints=30, tracked_scenes=1, n_tracks=393, has_predictions=False, has_confidence=False
    )
    spec = rail_mode_spec(traits)
    assert spec.mode == "tracking"
    vis = rail_visibility(spec, traits, n_classifier_runs=0, has_primary=False)
    for key in ("max_tracks", "tracks", "trellis_cols", "min_track_length", "mp4", "tp_filter", "3d_mode", "zone"):
        assert vis[key] is True, key
    assert not (vis["class"] or vis["confidence"] or vis["classifier"] or vis["compare"])


def test_plate_map_editor_shows_where_a_plate_map_describes_the_data():
    # Plate / endpoint, single sample and untracked timelapse; never tracking mode
    # (it showed there) and never a comparison of several projects.
    traits = _traits()
    shown = {
        mode: rail_visibility(MODE_SPECS[mode], traits, n_classifier_runs=0, has_primary=False)["plate_map_editor"]
        for mode in MODE_SPECS
    }
    assert shown == {"tracking": False, "timelapse": True, "plate": True, "single": True}
    assert set(PLATE_MAP_EDITOR_MODES) == {m for m, on in shown.items() if on}
    merged = replace(traits, n_datasets=2)
    for mode in PLATE_MAP_EDITOR_MODES:
        assert not rail_visibility(MODE_SPECS[mode], merged, n_classifier_runs=0, has_primary=False)["plate_map_editor"]


def test_rail_visibility_classifier_needs_a_run_and_compare_a_second():
    traits = _traits()
    spec = MODE_SPECS["plate"]
    one = rail_visibility(spec, traits, n_classifier_runs=1, has_primary=True)
    assert one["classifier"] and not one["compare"]
    none = rail_visibility(spec, traits, n_classifier_runs=0, has_primary=False)
    assert not none["classifier"]


def test_section_visibility_hides_sections_with_no_visible_field():
    traits = _traits()
    vis = rail_visibility(rail_mode_spec(traits), traits, n_classifier_runs=0, has_primary=False)
    sections = section_visibility(vis)
    assert sections == {
        "projects": False,
        "data": True,
        "filters": True,
        "qc": True,
        "chart": True,
        "tracks": False,
        "classifier": False,
        "advanced": True,
    }


def test_rail_sections_put_filters_before_chart_and_cover_every_rail_key():
    keys = [s.key for s in RAIL_SECTIONS]
    assert keys.index("filters") < keys.index("chart")
    # Projects (hidden for one project) heads the rail, then Data and Filters.
    assert keys[:3] == ["projects", "data", "filters"]
    gated = [k for s in RAIL_SECTIONS for k in s.gated_keys]
    assert len(gated) == len(set(gated))
    assert set(gated) == (set(RAIL_KEYS) - {"kpi_settings"}) | set(RAIL_OWN_KEYS)
    assert {s.key for s in RAIL_SECTIONS if not s.opened} == {"qc", "advanced"}


# ------------------------------------------------------------ QC badge, options
def test_qc_badge_reports_whether_a_rule_is_active():
    assert qc_badge("off", 1, "exclude") == ("off", "gray")
    assert qc_badge(None, None, None) == ("off", "gray")
    assert qc_badge("above", 1, "exclude") == ("hiding flagged", "orange")
    assert qc_badge("off", 3, "exclude") == ("hiding flagged", "orange")
    assert qc_badge("both", 1, "show_only") == ("only flagged", "orange")
    assert qc_badge("off", "x", "exclude") == ("off", "gray")


def test_control_options_offer_track_id_and_none_for_colour_and_facet():
    opts = control_options([VOL], ["predicted_class"], ["scene_key", VOL], ["A", "B"])
    values = {cid: [o["value"] for o in data] for cid, data in opts.items()}
    assert values["dv-color"] == values["dv-facet"] == [NONE_OPTION, "track_id", "predicted_class"]
    assert values["dv-x"] == ["scene_key", VOL]
    assert values["dv-y"] == [VOL]
    assert "dv-add-numfilter" not in values  # feature filter rows are added from the feature browser
    assert values["dv-class-filter"] == ["A", "B"]
    assert values["dv-cat-filter-col"] == [NONE_OPTION, "predicted_class"]


def test_control_options_offer_the_dataset_colour_first_for_several_projects():
    opts = control_options([VOL], ["scene_key", "dataset_id", "dataset_name"], ["scene_key", VOL], [])
    assert opts["dv-color"][:3] == [
        {"label": NONE_OPTION, "value": NONE_OPTION},
        {"label": "Dataset", "value": "dataset_name"},
        {"label": "track_id", "value": "track_id"},
    ]
    assert opts["dv-facet"][1] == {"label": "Dataset", "value": "dataset_name"}


# -------------------------------------------------------------------- traits
def test_rail_mode_spec_follows_the_resolved_mode_else_the_data(tmp_path):
    plate = _store(_plate_root(tmp_path / "p")).dataset_traits()
    assert (plate.n_scenes, plate.max_timepoints, plate.tracked_scenes) == (3, 1, 0)
    assert plate.has_predictions and plate.has_confidence and plate.size_col == VOL
    assert rail_mode_spec(plate).mode == "plate"
    # The header's resolved mode (--mode, the saved choice, the mode Select) wins.
    assert rail_mode_spec(plate, "single").mode == "single"
    tracked = _store(_tracked_root(tmp_path / "t")).dataset_traits()
    assert (tracked.n_scenes, tracked.max_timepoints, tracked.tracked_scenes, tracked.n_tracks) == (1, 3, 1, 2)
    assert not tracked.has_predictions
    assert rail_mode_spec(tracked).mode == "tracking"


class _MethodsOnlyStore:
    """Forwards to a store but refuses properties, which the viewer's store proxy evaluates unlocked."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if isinstance(getattr(type(self._inner), name, None), (property, functools.cached_property)):
            raise AssertionError(f"read the store property {name!r}, which the proxy runs outside its lock")
        return getattr(self._inner, name)


@needs_dash
def test_rail_refresh_queries_only_through_store_methods(tmp_path):
    """Regression: reading ``store.has_predictions`` after a rebuild raced the chart's query (HTTP 500)."""
    from bfs2.ui.dashboard.app import build_viewer_context

    for root in (_plate_root(tmp_path / "p"), _tracked_root(tmp_path / "t")):
        vctx = build_viewer_context(_store(root), DashboardConfig(project_root=str(root), session_id="s"))
        guarded = replace(vctx, store=_MethodsOnlyStore(vctx.store))
        assert rail_refresh(guarded, ["class"], ["classifier"]) == rail_refresh(vctx, ["class"], ["classifier"])


# -------------------------------------------------------------------- layout
@needs_dash
def test_rail_keeps_every_v1_control_id(tmp_path):
    ids = _by_id(_app(_tracked_root(tmp_path)).layout)
    assert RAIL_V1_IDS <= set(ids)


@needs_dash
def test_rail_sections_render_in_order_with_qc_and_advanced_collapsed(tmp_path):
    layout = _app(_plate_root(tmp_path)).layout
    accordion = _by_id(layout)[RAIL_ACCORDION_ID]
    assert [item.value for item in accordion.children] == [s.key for s in RAIL_SECTIONS]
    assert accordion.multiple is True
    assert accordion.value == ["projects", "data", "filters", "chart", "tracks", "classifier"]
    assert _section_of(layout, "dv-class-filter") == "filters"
    assert _section_of(layout, "dv-tp-filter") == "filters"
    assert _section_of(layout, "dv-outlier-direction") == "qc"
    assert _section_of(layout, "dv-chart-type") == "chart"
    assert _section_of(layout, "dv-max-tracks") == "tracks"
    assert _section_of(layout, "dv-classifier") == "classifier"
    assert _section_of(layout, "dv-navbar-width") == "advanced"


@needs_dash
def test_plate_rail_hides_every_tracking_and_timepoint_control(tmp_path):
    layout = _app(_plate_root(tmp_path)).layout
    for cid in (*TRACKING_IDS, "dv-tp-filter", "dv-interval-min", "dv-x-units", "dv-3d-timepoint", "dv-nn-k"):
        assert _is_hidden(layout, cid), cid
    for cid in ("dv-scene", "dv-class-filter", "dv-conf-filter", "dv-outlier-direction", "dv-chart-type"):
        assert not _is_hidden(layout, cid), cid
    ids = _by_id(layout)
    assert ids[_key({"type": DV_RAIL_SECTION, "key": "tracks"})].style == {"display": "none"}


@needs_dash
def test_tracked_rail_shows_the_tracking_controls(tmp_path):
    layout = _app(_tracked_root(tmp_path)).layout
    for cid in (*TRACKING_IDS, "dv-tp-filter", "dv-interval-min", "dv-x-units"):
        assert not _is_hidden(layout, cid), cid
    # No classifier run: the class / confidence filters and the Classifier section hide.
    for cid in ("dv-class-filter", "dv-conf-filter", "dv-classifier", "dv-compare-classifiers"):
        assert _is_hidden(layout, cid), cid
    ids = _by_id(layout)
    assert ids[_key({"type": DV_RAIL_SECTION, "key": "classifier"})].style == {"display": "none"}


@needs_dash
def test_plate_scene_picker_is_natural_with_all_scenes(tmp_path):
    layout = _app(_plate_root(tmp_path)).layout
    scene = _by_id(layout)["dv-scene"]
    assert [o["value"] for o in scene.data] == [ALL_SCENES, "S0", "S2", "S10"]
    assert scene.value == "S0"


@needs_dash
def test_tracked_timepoint_filter_is_an_integer_slider(tmp_path):
    """Regression: the timepoint RangeSlider stepped span/100 with Mantine's 10-unit minimum range."""
    tp = _by_id(_app(_tracked_root(tmp_path)).layout)["dv-tp-filter"]
    assert (tp.min, tp.max, tp.step, tp.minRange, tp.value) == (0, 2, 1, 0, [0, 2])


@needs_dash
def test_classifier_picker_shows_short_labels_and_the_path_tooltip(tmp_path):
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    ids = _by_id(_app(root).layout)
    labels = [o["label"] for o in ids["dv-classifier"].data]
    assert labels == ["random_forest_classifier · 2026-04-14 13:30", "random_forest_classifier · 2026-03-29 21:56"]
    assert ids["dv-classifier"].value == f"classifier_predictions/{RUN_NEW}"
    assert ids["dv-classifier-tooltip"].label == os.path.normpath(str(root / "classifier_predictions" / RUN_NEW))
    assert ids["dv-compare-classifiers"].data == ids["dv-classifier"].data


@needs_dash
def test_rail_pickers_that_always_hold_a_value_cannot_be_deselected(tmp_path):
    """FU-19: Mantine deselects a Select when its picked option is clicked again (``allowDeselect`` is on
    by default). The chart type then went empty and the chart froze; the scene went to every scene in a
    mode that shows one, and the classifier rebuilt the store on the newest run behind a blank picker."""
    ids = _by_id(_app(_plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))).layout)
    for cid in ("dv-chart-type", "dv-scene", "dv-x", "dv-color", "dv-facet", "dv-classifier"):
        assert ids[cid].clearable is False and getattr(ids[cid], "allowDeselect", None) is False, cid


@needs_dash
def test_every_gated_wrapper_key_is_a_rail_key(tmp_path):
    ids = _by_id(_app(_tracked_root(tmp_path)).layout)
    keys = {json.loads(k)["key"] for k in ids if k.startswith("{") and json.loads(k).get("type") == DV_MODAL}
    assert keys == (set(RAIL_KEYS) - {"kpi_settings"}) | set(RAIL_OWN_KEYS)


# ------------------------------------------------------------------- refresh
@needs_dash
def test_rail_refresh_follows_a_store_rebuild(tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.launch import _StoreProxy

    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy = _StoreProxy(_store(root))
    vctx = build_viewer_context(proxy, DashboardConfig(project_root=str(root), session_id="s"))
    modal_keys = ["class", "tracks", "scene"]
    section_keys = ["tracks", "classifier", "filters"]

    out = rail_refresh(vctx, modal_keys, section_keys)
    modal, sections, scenes, x, _y, color, _facet, classes, cat_col = out
    assert modal == [{}, {"display": "none"}, {}]
    assert sections == [{"display": "none"}, {}, {}]
    assert [o["value"] for o in scenes] == [ALL_SCENES, "S0", "S2", "S10"]
    assert [o["value"] for o in classes] == ["A", "B"]
    assert not any(o["value"].startswith("class__") for o in color)

    # Comparing the older run merges its class__<run> column; the pickers offer it.
    proxy.swap(_store(root, extra_predictions_names=[f"classifier_predictions/{RUN_OLD}"]))
    out = rail_refresh(vctx, modal_keys, section_keys)
    color, cat_col = out[5], out[8]
    assert any(o["value"].startswith("class__") for o in color)
    assert any(o["value"].startswith("class__") for o in cat_col)
    assert any(o["value"].startswith("class__") for o in out[3])

    # The header's mode decides: Single sample hides the scene picker and offers no "All scenes".
    modal, _sections, scenes = rail_refresh(vctx, modal_keys, section_keys, "single")[:3]
    assert modal[2] == {"display": "none"}
    assert [o["value"] for o in scenes] == ["S0", "S2", "S10"]


# ---------------------------------------------------------------- comparisons
CHAIN = "BROffsetCorrected_Crop"


def _compare_root(root: Path, offset: float, *, run: str | None = None) -> Path:
    """One project of a comparison: two scenes of three objects on ``CHAIN``, optionally one classifier run."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(
        [
            {
                "scene_id": f"plate_{scene}",
                "timepoint": 0,
                "object_id": obj,
                f"gpu_int_mean_C0_nuclei_{CHAIN}": offset + obj,
                f"gpu_volume_um3_C0_nuclei_{CHAIN}": 100.0 + obj,
            }
            for scene in ("S0", "S1")
            for obj in (1, 2, 3)
        ]
    )
    rows.to_parquet(feat / f"{CHAIN}_features.parquet", index=False)
    if run:
        _write_predictions(root, run, rows, ["A", "B"] * 3)
    return root


def test_rail_visibility_hides_the_classifier_pickers_in_a_comparison():
    """A comparison reads each project's own run; the pickers switch one project's run, so they never show."""
    merged = replace(_traits(), n_datasets=2)
    for mode, spec in MODE_SPECS.items():
        vis = rail_visibility(spec, merged, n_classifier_runs=2, has_primary=True)
        assert not (vis["classifier"] or vis["compare"]), mode
        assert section_visibility(vis)["classifier"] is False, mode


@needs_dash
def test_a_comparison_viewer_hides_the_classifier_section(tmp_path):
    """Regression: a comparison whose first project had a classifier run showed the Classifier picker
    with no options at all, its value a run the workspace folder does not have, and a tooltip path
    inside the workspace folder."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy

    a = _compare_root(tmp_path / "A", 10.0, run=RUN_NEW)
    b = _compare_root(tmp_path / "B", 50.0)
    store = MultiProjectDataStore(project_entries([a, b]))
    try:
        assert store.sources.predictions_name == f"classifier_predictions/{RUN_NEW}"
        cfg = DashboardConfig(project_root=str(tmp_path / "home"), session_id="s", project_roots=[str(a), str(b)])
        layout = build_dash_app(_StoreProxy(store), cfg).layout
    finally:
        store.close()
    assert _is_hidden(layout, "dv-classifier")
    assert _is_hidden(layout, "dv-compare-classifiers")
    assert _by_id(layout)[_key({"type": DV_RAIL_SECTION, "key": "classifier"})].style == {"display": "none"}
    # The class filter still reads the merged predictions.
    assert not _is_hidden(layout, "dv-class-filter")


# ------------------------------------------------------ pickers after a rebuild
def _sid(cid) -> str:
    """A component id as Dash writes it in a callback key."""
    return json.dumps(cid, sort_keys=True, separators=(",", ":")) if isinstance(cid, dict) else str(cid)


def _page(layout) -> dict:
    """Every ``"<id>.<prop>"`` value of the layout: the page state the callbacks below read."""
    page = {}
    for comp in _walk(layout):
        cid = getattr(comp, "id", None)
        if cid is not None:
            for prop in comp._prop_names:
                page[f"{_sid(cid)}.{prop}"] = getattr(comp, prop, None)
    return page


def _callback_entry(output_part: str, input_id) -> dict:
    """The registered callback whose output key holds ``output_part`` and that takes ``input_id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in GLOBAL_CALLBACK_MAP.items():
        if output_part in key and _sid(input_id) in [_sid(d["id"]) for d in entry["inputs"]]:
            return {"key": key, **entry}
    raise LookupError(f"no callback writes {output_part} from {input_id}")


def _outputs(key: str) -> list[tuple[str, str]]:
    """``(id, prop)`` of each output in a callback key (``..a.p...b.q@hash..``)."""
    parts = key[2:-2].split("...") if key.startswith("..") else [key]
    return [(cid, prop.split("@")[0]) for cid, _, prop in (part.rpartition(".") for part in parts)]


def _run(entry: dict, page: dict, trigger: str) -> None:
    """Run a registered callback on ``page`` as Dash does after ``trigger`` changed, and apply its outputs.

    Inputs and States are read from ``page`` in the callback's order; a wildcard output
    gets a few concrete ids. Every output that is not ``no_update`` is written back.
    """
    from dash import no_update
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    outputs = _outputs(entry["key"])
    wildcard = [cid.startswith("{") and '["ALL"]' in cid for cid, _prop in outputs]
    outputs_list = [
        [{"id": {**json.loads(cid), "key": k}, "property": prop} for k in ("class", "classifier")]
        if wild
        else {"id": json.loads(cid) if cid.startswith("{") else cid, "property": prop}
        for (cid, prop), wild in zip(outputs, wildcard, strict=True)
    ]
    args = [page.get(f"{_sid(d['id'])}.{d['property']}") for d in [*entry["inputs"], *entry.get("state", [])]]
    token = context_value.set(
        AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": None}], outputs_list=outputs_list)
    )
    try:
        result = entry["callback"].__wrapped__(*args)
    finally:
        context_value.reset(token)
    result = result if len(outputs) > 1 else [result]
    for (cid, prop), wild, value in zip(outputs, wildcard, result, strict=True):
        if value is not no_update and not wild:
            page[f"{cid}.{prop}"] = value


def _refresh(page: dict) -> None:
    """The rail's visibility callback, run after a store rebuild."""
    _run(_callback_entry("dv-rail-section", "dv-store-rev"), page, "dv-store-rev.data")


def _draw_chart(page: dict, chart_type: str) -> None:
    """Draw the main chart from ``page`` (raises when it reads a column the store does not have)."""
    from bfs2.ui.dashboard.filter_state import FilterState

    page["dv-chart-type.value"] = chart_type
    page["dv-filter-state.data"] = FilterState.from_controls(scene=ALL_SCENES).to_store()
    _run(_callback_entry("dv-chart.figure", "dv-filter-state"), page, "dv-filter-state.data")


def _select_classifier(page: dict, primary: str, compare: list[str]) -> None:
    page["dv-classifier.value"] = primary
    page["dv-compare-classifiers.value"] = compare
    _run(_callback_entry("dv-classifier-status", "dv-classifier"), page, "dv-compare-classifiers.value")


def _viewer(root: Path, **kw):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy

    proxy = _StoreProxy(_store(root, **kw))
    app = build_dash_app(proxy, DashboardConfig(project_root=str(root), session_id="s"))
    return proxy, _page(app.layout)


@needs_dash
def test_dropping_a_compared_run_resets_the_pickers_naming_its_columns(tmp_path):
    """Regression: Color / Facet / X / Y on a compared run's ``class__`` / ``conf__`` column kept the
    column after the run was dropped from the comparison, and the main chart answered HTTP 500
    ("Invalid column name(s)") on every redraw until the picker was changed by hand.

    The chart is drawn straight after the rebuild's response, before the visibility callback: the
    store-rev bump fires both, and Dash does not hold a view back for an ``allow_duplicate`` writer.
    """
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    _refresh(page)
    class_col = next(c for c in proxy.all_columns() if c.startswith("class__"))
    conf_col = next(c for c in proxy.all_columns() if c.startswith("conf__"))
    assert class_col in [o["value"] for o in page["dv-color.data"]]
    page.update({"dv-color.value": class_col, "dv-facet.value": class_col, "dv-y.value": [VOL, conf_col]})
    page.update({"dv-x.value": conf_col})
    _draw_chart(page, "scatter")

    _select_classifier(page, primary, [])
    _draw_chart(page, "scatter")
    assert page["dv-color.value"] == page["dv-facet.value"] == NONE_OPTION
    assert page["dv-y.value"] == [VOL]
    assert page["dv-x.value"] == "timepoint"
    # Picks the rebuilt store still has are left alone.
    page.update({"dv-color.value": "predicted_class", "dv-y.value": [VOL, FEAT], "dv-class-filter.value": ["A"]})
    _select_classifier(page, primary, [other])
    assert (page["dv-color.value"], page["dv-y.value"]) == ("predicted_class", [VOL, FEAT])
    assert page["dv-class-filter.value"] == ["A"]


@needs_dash
def test_switching_the_primary_run_drops_class_chips_the_new_run_lacks(tmp_path):
    """Regression: a class chip of the old run (here "C") stayed selected after a switch to a run without
    that class, so every view filtered to a class no object has and drew nothing."""
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))  # only RUN_OLD labels an object "C"
    old, new = (f"classifier_predictions/{run}" for run in (RUN_OLD, RUN_NEW))
    _proxy, page = _viewer(root, predictions_name=old)
    assert [o["value"] for o in page["dv-class-filter.data"]] == ["A", "B", "C"]
    page["dv-class-filter.value"] = ["A", "C"]
    _select_classifier(page, new, [])
    assert page["dv-class-filter.value"] == ["A"]
    _refresh(page)
    assert [o["value"] for o in page["dv-class-filter.data"]] == ["A", "B"]


@needs_dash
def test_a_plate_map_save_that_drops_a_column_resets_the_pickers_on_it(tmp_path):
    """Regression: a plate-map save that removed the ``Metadata_*`` column the bar chart grouped and
    coloured by left X and Color on it, and the chart answered HTTP 500 on every redraw."""
    from bfs2.analytics.plate_map import plate_map_path, template_from_scenes, write_plate_map
    from bfs2.ui.dashboard.plate_map_editor import REV_STORE_ID

    root = _plate_root(tmp_path)
    scenes = ["S0", "S2", "S10"]
    frame = template_from_scenes(scenes).assign(Metadata_Compound=["A", "B", "C"])
    write_plate_map(plate_map_path(root), frame, known_scenes=scenes)
    proxy, page = _viewer(root)
    assert "Metadata_Compound" in proxy.all_columns()
    page.update({"dv-x.value": "Metadata_Compound", "dv-color.value": "Metadata_Compound"})
    _draw_chart(page, "bar")

    frame = template_from_scenes(scenes).assign(Metadata_Treatment=["x", "y", "z"])
    write_plate_map(plate_map_path(root), frame, known_scenes=scenes)
    page[f"{REV_STORE_ID}.data"] = 1
    _run(_callback_entry("dv-store-rev.data", REV_STORE_ID), page, f"{REV_STORE_ID}.data")
    assert "Metadata_Compound" not in proxy.all_columns()
    _draw_chart(page, "bar")
    assert page["dv-x.value"] in proxy.all_columns()
    assert page["dv-color.value"] == NONE_OPTION


def _dropped_notes(fig) -> list[str]:
    from bfs2.ui.dashboard.panel_render import DROPPED_NOTICE_NAME

    return [a.text for a in fig.layout.annotations if a.name == DROPPED_NOTICE_NAME]


_OWN_AXES = {"x": "Metadata_Compound", "color_by": "Metadata_Compound"}
_NOTE = ["Not in the data any more: Metadata_Compound"]


def _compound_viewer(root: Path):
    """A plate viewer whose plate map has ``Metadata_Compound``, and a function that saves one without it."""
    from bfs2.analytics.plate_map import plate_map_path, template_from_scenes, write_plate_map
    from bfs2.ui.dashboard.plate_map_editor import REV_STORE_ID

    scenes = ["S0", "S2", "S10"]
    compound = template_from_scenes(scenes).assign(Metadata_Compound=["A", "B", "C"])
    write_plate_map(plate_map_path(root), compound, known_scenes=scenes)
    proxy, page = _viewer(root)

    def drop_compound() -> None:
        treatment = template_from_scenes(scenes).assign(Metadata_Treatment=["x", "y", "z"])
        write_plate_map(plate_map_path(root), treatment, known_scenes=scenes)
        page[f"{REV_STORE_ID}.data"] = 1
        _run(_callback_entry("dv-store-rev.data", REV_STORE_ID), page, f"{REV_STORE_ID}.data")
        assert "Metadata_Compound" not in proxy.all_columns()

    return page, drop_compound


@needs_dash
def test_an_extra_panel_of_its_own_on_a_column_a_plate_map_save_dropped_falls_back_with_a_note(tmp_path):
    """Regression (RV-rail-06): an extra panel's own X / Color (the plate default view's stacked area
    groups by ``Metadata_Compound``) kept the column a plate-map save removed, and the panel answered
    HTTP 500 ("Invalid column name(s)") on every redraw."""
    from bfs2.ui.dashboard.filter_state import FilterState
    from tests.test_ui.test_dashboard_app import _registered_callback

    _page, drop_compound = _compound_viewer(_plate_root(tmp_path))
    render = _registered_callback('"type":"dv-panel-graph"', ".figure")
    shared = {"x": "timepoint", "y": [VOL], "color_by": "predicted_class", "facet_by": None, "store_rev": 0}

    def draw_panel(panel):
        filter_data = FilterState.from_controls(scene=ALL_SCENES).to_store()
        fig, _key, _report = render(
            panel_in={"kind": "graph", "filter": filter_data, "shared": shared},
            panel=panel,
            _graph_id=None,
            rendered=None,
            lineage_click=None,
            primary_classifier=None,
            mode_data={"mode": "plate"},
        )
        return fig

    stacked_area = {"id": "panel-3", "type": "stacked_area", **_OWN_AXES}
    scatter = {"id": "panel-4", "type": "scatter", "x": VOL, "y": [FEAT, "Metadata_Compound"]}
    before = [draw_panel(stacked_area), draw_panel(scatter)]

    drop_compound()
    shared["store_rev"] = 1
    stacked = draw_panel(stacked_area)  # raised "Invalid column name(s)" before
    # The stacked area now stacks the rail's colour, the class column the store still has.
    assert {t.name for t in stacked.data} <= {"A", "B", "C"}
    assert _dropped_notes(stacked) == _NOTE and [_dropped_notes(f) for f in before] == [[], []]
    # A Y list keeps the features the store still has.
    drawn = draw_panel(scatter)
    assert _dropped_notes(drawn) == _NOTE and drawn.layout.yaxis.title.text == FEAT


@needs_dash
def test_the_main_chart_override_on_a_column_a_plate_map_save_dropped_falls_back_with_a_note(tmp_path):
    """Regression (RV-rail-06): the main chart's own right-click override kept a column a plate-map save
    removed (the rail's pickers are reset, its override was not), and every redraw answered HTTP 500."""
    page, drop_compound = _compound_viewer(_plate_root(tmp_path))
    page["dv-primary-panels.data"] = [{"id": "panel-chart", "type": "bar", **_OWN_AXES}]
    _draw_chart(page, "bar")
    before = page["dv-chart.figure"]

    drop_compound()
    _draw_chart(page, "bar")  # raised "Invalid column name(s)" before
    assert _dropped_notes(page["dv-chart.figure"]) == _NOTE and _dropped_notes(before) == []


_NUMERIC_SPEC = f"{_sid({'type': 'dvfr-spec', 'pid': 'dvfr'})}.data"
_CATEGORICAL_SPEC = f"{_sid({'type': 'dvfr-cspec', 'pid': 'dvfr'})}.data"
_ROWS_RESTORE = f"{_sid({'type': 'dvfr-restore', 'pid': 'dvfr'})}.data"
_FILTERS_DROPPED = "dv-filters-dropped.children"


def _draw_collected(page: dict, chart_type: str = "scatter") -> None:
    """Collect the filter state from the page's controls, then draw the main chart and the chip row with it."""
    page["dv-chart-type.value"] = chart_type
    _run(_callback_entry("dv-filter-state.data", "dv-scene"), page, "dv-scene.value")
    _run(_callback_entry("dv-chart.figure", "dv-filter-state"), page, "dv-filter-state.data")
    _run(_callback_entry("dv-filter-chips.children", "dv-filter-state"), page, "dv-filter-state.data")


@needs_dash
def test_dropping_a_compared_run_removes_the_filter_rows_on_its_columns(tmp_path):
    """Regression (RV-rail-07): a feature row on a compared run's ``conf__`` column and a category row on
    its ``class__`` column outlived the run, and every view raised "Invalid column name(s)" until the
    rows were removed by hand. They are removed with the run, with a note in the rail."""
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    class_col = next(c for c in proxy.all_columns() if c.startswith("class__"))
    conf_col = next(c for c in proxy.all_columns() if c.startswith("conf__"))
    kept = {"column": VOL, "lo": 11.0, "hi": None, "mode": "value", "include_missing": False, "invert": False}
    page[_NUMERIC_SPEC] = [kept, {**kept, "column": conf_col, "lo": 0.5}]
    page[_CATEGORICAL_SPEC] = [{"column": class_col, "values": ["A"], "exclude": False}]
    _draw_collected(page)

    _select_classifier(page, primary, [])
    _draw_collected(page)  # raised "Invalid column name(s)" before
    assert page[_NUMERIC_SPEC] == [kept] and page[_CATEGORICAL_SPEC] == []
    assert page[_ROWS_RESTORE] == [kept]
    assert page[_FILTERS_DROPPED] == (
        f"Removed the filters on {conf_col}, {class_col}: the data no longer has those columns."
    )
    assert [r["column"] for r in page["dv-filter-state.data"]["numeric"]] == [VOL]
    # A rebuild that drops nothing filtered on leaves the rows alone and clears the note.
    _select_classifier(page, other, [])
    assert page[_NUMERIC_SPEC] == [kept] and page[_FILTERS_DROPPED] == ""


@needs_dash
def test_a_plate_map_save_removes_a_category_row_on_the_column_it_dropped(tmp_path):
    """Regression (RV-rail-07): a category row on a ``Metadata_*`` column outlived the plate-map save that
    removed the column, and every view raised "Invalid column name(s)"."""
    page, drop_compound = _compound_viewer(_plate_root(tmp_path))
    page[_CATEGORICAL_SPEC] = [{"column": "Metadata_Compound", "values": ["A"], "exclude": True}]
    _draw_collected(page, "bar")

    drop_compound()
    _draw_collected(page, "bar")  # raised "Invalid column name(s)" before
    assert page[_CATEGORICAL_SPEC] == [] and page[_ROWS_RESTORE] == []
    assert "Metadata_Compound" in page[_FILTERS_DROPPED]
    assert page["dv-filter-state.data"]["categorical"] == []


def test_the_dropped_filters_note_is_the_rail_note_id():
    from bfs2.ui.dashboard.rail import FILTERS_DROPPED_ID

    assert f"{FILTERS_DROPPED_ID}.children" == _FILTERS_DROPPED


def test_stale_filter_rows_keeps_the_rows_whose_column_holds():
    from bfs2.ui.dashboard.filter_state import FilterState
    from bfs2.ui.dashboard.rail import dropped_filters_text, stale_filter_rows

    vol = {"column": VOL, "lo": 1.0, "hi": None, "mode": "value", "include_missing": False, "invert": False}
    cat = {"column": "Metadata_Well", "values": ["A1"], "exclude": False}
    state = FilterState.from_controls(
        scene="S0",
        numeric=[vol, {**vol, "column": "conf__gone"}],
        categorical=[cat, {"column": "class__gone", "values": ["A"], "exclude": True}],
    ).to_store()
    columns = ["scene_key", VOL, "Metadata_Well"]
    assert stale_filter_rows(state, columns) == ([vol, cat], [vol], [cat], ["conf__gone", "class__gone"])
    # Nothing dropped, or no filter state yet: nothing to rebuild.
    assert stale_filter_rows(state, [*columns, "conf__gone", "class__gone"]) == ([], [], [], [])
    assert stale_filter_rows(None, columns) == ([], [], [], [])
    assert dropped_filters_text([]) == ""
    assert (
        dropped_filters_text(["conf__gone"]) == "Removed the filters on conf__gone: the data no longer has that column."
    )


@needs_dash
def test_the_colour_browser_lists_the_columns_of_the_rebuilt_store(tmp_path):
    """Regression: the Color "Browse" list was fixed at launch, so it never offered a compared run's
    ``class__`` column and, once the run was dropped, still offered a column whose pick broke the chart."""
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    config = _sid({"type": "dvfb-config", "pid": "dv-color-browse"}) + ".data"
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    _refresh(page)
    class_col = next(c for c in proxy.all_columns() if c.startswith("class__"))
    assert class_col in page[config]["columns"]
    assert page[config]["columns"] == [o["value"] for o in page["dv-color.data"] if o["value"] != NONE_OPTION]
    _select_classifier(page, primary, [])
    _refresh(page)
    assert class_col not in page[config]["columns"]


@needs_dash
def test_a_rebuild_that_could_not_swap_leaves_the_pickers_alone(tmp_path):
    """A store the rail cannot rebuild (no ``swap``) still bumps the classifier status, and no picker moves."""
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.plate_map_editor import REV_STORE_ID

    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    page = _page(build_dash_app(_store(root), DashboardConfig(project_root=str(root), session_id="s")).layout)
    page.update({"dv-color.value": "class__gone", "dv-x.value": "gone"})
    _select_classifier(page, f"classifier_predictions/{RUN_OLD}", [])
    assert page["dv-store-rev.data"] == 1
    assert (page["dv-color.value"], page["dv-x.value"]) == ("class__gone", "gone")
    page[f"{REV_STORE_ID}.data"] = 1
    before = dict(page)
    _run(_callback_entry("dv-store-rev.data", REV_STORE_ID), page, f"{REV_STORE_ID}.data")
    assert page == before


def _heartbeat(page: dict) -> None:
    """One beat of the heartbeat's store-swap refresh (projects_rail)."""
    page["dv-heartbeat.n_intervals"] = (page.get("dv-heartbeat.n_intervals") or 0) + 1
    _run(_callback_entry("dv-store-gen.data", "dv-heartbeat"), page, "dv-heartbeat.n_intervals")


@needs_dash
def test_a_launcher_reload_that_drops_a_column_resets_the_pickers_and_filter_rows(tmp_path):
    """Regression (FU-17): "Update Data Viewer" after the plate map was edited outside the viewer swapped in
    a store without ``Metadata_Compound``. The heartbeat bumped dv-store-rev but left X, Color and a
    category row on the column, so every view answered HTTP 500 ("Invalid column name(s)")."""
    from bfs2.analytics.plate_map import plate_map_path, template_from_scenes, write_plate_map
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy, apply_dashboard_command

    root = _plate_root(tmp_path)
    scenes = ["S0", "S2", "S10"]
    compound = template_from_scenes(scenes).assign(Metadata_Compound=["A", "B", "C"])
    write_plate_map(plate_map_path(root), compound, known_scenes=scenes)
    cfg = DashboardConfig(project_root=str(root), session_id="s")
    proxy = _StoreProxy(_store(root))
    page = _page(build_dash_app(proxy, cfg).layout)
    page.update({"dv-x.value": "Metadata_Compound", "dv-color.value": "Metadata_Compound"})
    page[_CATEGORICAL_SPEC] = [{"column": "Metadata_Compound", "values": ["A"], "exclude": True}]
    _draw_collected(page, "bar")
    _heartbeat(page)  # nothing swapped: nothing moves
    assert (page["dv-color.value"], page["dv-store-rev.data"]) == ("Metadata_Compound", 0)

    treatment = template_from_scenes(scenes).assign(Metadata_Treatment=["x", "y", "z"])
    write_plate_map(plate_map_path(root), treatment, known_scenes=scenes)
    apply_dashboard_command(cfg, proxy, {"project_root": str(root)})
    assert "Metadata_Compound" not in proxy.all_columns()
    _heartbeat(page)
    _draw_collected(page, "bar")  # raised "Invalid column name(s)" before
    assert page["dv-store-rev.data"] == 1 and page["dv-store-gen.data"] == proxy.generation
    assert page["dv-x.value"] in proxy.all_columns() and page["dv-color.value"] == NONE_OPTION
    assert page[_CATEGORICAL_SPEC] == [] and page["dv-filter-state.data"]["categorical"] == []
    assert "Metadata_Compound" in page[_FILTERS_DROPPED]


@needs_dash
def test_the_heartbeat_after_the_rails_own_rebuild_keeps_its_note(tmp_path):
    """The heartbeat also sees the rail's own swaps; a refresh that removes nothing leaves the note the
    classifier switch wrote about the rows it removed."""
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    conf_col = next(c for c in proxy.all_columns() if c.startswith("conf__"))
    row = {"column": conf_col, "lo": 0.5, "hi": None, "mode": "value", "include_missing": False, "invert": False}
    page[_NUMERIC_SPEC] = [row]
    _draw_collected(page)
    _select_classifier(page, primary, [])
    _draw_collected(page)
    note = page[_FILTERS_DROPPED]
    assert conf_col in note
    _heartbeat(page)
    assert page["dv-store-gen.data"] == proxy.generation and page[_FILTERS_DROPPED] == note


@needs_dash
def test_the_heartbeat_does_not_refresh_the_rails_own_rebuild_again(tmp_path):
    """Regression (dv-final-7 live check): a plate-map save or a classifier switch swaps the store and bumps
    dv-store-rev, and the next heartbeat took that swap for one made outside the viewer and bumped it again,
    up to 4 s later. Every view re-queried twice, and that second bump is a view change: since the drop clear
    runs on one (W7-10), it cleared a panel's dropped column and redrew the panel without the note the save
    had just drawn. The rail's rebuild now records the store generation it swapped in."""
    proxy, page = _viewer(_plate_root(tmp_path / "runs", runs=(RUN_NEW, RUN_OLD)))
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    assert (page["dv-store-rev.data"], page["dv-store-gen.data"]) == (1, proxy.generation)
    _heartbeat(page)
    assert page["dv-store-rev.data"] == 1
    _select_classifier(page, primary, [other])  # the store reads these runs already: nothing swapped
    assert (page["dv-store-rev.data"], page["dv-store-gen.data"]) == (2, proxy.generation)

    page, drop_compound = _compound_viewer(_plate_root(tmp_path / "plate"))
    drop_compound()
    assert page["dv-store-rev.data"] == 1
    _heartbeat(page)
    assert page["dv-store-rev.data"] == 1


def _page_load(page: dict) -> None:
    """Run the callbacks a page load fires from the classifier picker's never-changing ``id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in list(GLOBAL_CALLBACK_MAP.items()):
        if any(d["id"] == "dv-classifier" and d["property"] == "id" for d in entry["inputs"]):
            _run({"key": key, **entry}, page, "dv-classifier.id")


@needs_dash
def test_a_page_reload_shows_the_classifier_runs_the_store_reads(tmp_path):
    """Regression (FU-22): a page reload gets the layout built at launch, so after a classifier switch the
    picker showed the launch run while the store read the picked one (and a saved view recorded the
    launch run). The page load now shows the store's runs, and the switch it fires rebuilds nothing."""
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy

    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    new, old = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    proxy = _StoreProxy(_store(root))
    app = build_dash_app(proxy, DashboardConfig(project_root=str(root), session_id="s"))
    page = _page(app.layout)
    _page_load(page)  # the store reads the launch runs: nothing changes
    assert (page["dv-classifier.value"], page["dv-compare-classifiers.value"]) == (new, [])
    _select_classifier(page, old, [new])
    generation = proxy.generation

    reloaded = _page(app.layout)
    assert reloaded["dv-classifier.value"] == new  # the layout still holds the launch run
    _page_load(reloaded)
    assert (reloaded["dv-classifier.value"], reloaded["dv-compare-classifiers.value"]) == (old, [new])
    _run(_callback_entry("dv-classifier-status", "dv-classifier"), reloaded, "dv-classifier.value")
    assert proxy.generation == generation
    assert reloaded["dv-classifier-status.children"] == f"Classifier: {old} (+1 compared)"


@needs_dash
def test_picking_the_runs_the_store_already_reads_rebuilds_nothing(tmp_path):
    """The classifier switch fired by a page load's picker update finds the store reading those runs and
    keeps it (a rebuild re-reads every table); the status, the store revision and the resets still run."""
    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    new, old = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    generation = proxy.generation
    page["dv-color.value"] = "class__gone"
    _select_classifier(page, new, [])
    assert proxy.generation == generation
    assert (page["dv-store-rev.data"], page["dv-classifier-status.children"]) == (1, f"Classifier: {new}")
    assert page["dv-color.value"] == NONE_OPTION
    _select_classifier(page, new, [old])
    assert proxy.generation == generation + 1


@needs_dash
def test_a_page_load_leaves_a_comparisons_classifier_pickers_alone(tmp_path):
    """A comparison keeps each project's own run; its hidden pickers are never seeded (their switch would
    rebuild one project's store over the comparison)."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy

    a = _compare_root(tmp_path / "A", 10.0, run=RUN_NEW)
    b = _compare_root(tmp_path / "B", 50.0)
    store = MultiProjectDataStore(project_entries([a, b]))
    try:
        cfg = DashboardConfig(project_root=str(tmp_path / "home"), session_id="s", project_roots=[str(a), str(b)])
        page = _page(build_dash_app(_StoreProxy(store), cfg).layout)
        page["dv-classifier.value"] = None
        _page_load(page)
    finally:
        store.close()
    assert page["dv-classifier.value"] is None


def test_store_holds_runs_and_classifier_picks_from_store():
    from types import SimpleNamespace

    from bfs2.ui.dashboard.rail import classifier_picks_from_store, store_holds_runs

    runs = SimpleNamespace(
        predictions_name="p", extra_predictions=(SimpleNamespace(name="e1"), SimpleNamespace(name="e2"))
    )
    assert store_holds_runs(runs, "p", ["e1", "e2"])
    assert not store_holds_runs(runs, "p", ["e1"])
    assert not store_holds_runs(runs, "q", ["e1", "e2"])
    assert not store_holds_runs(None, "p", [])
    none = SimpleNamespace(predictions_name=None, extra_predictions=())
    assert not store_holds_runs(none, NONE_OPTION, [])  # a store without a run is rebuilt as before

    assert classifier_picks_from_store(runs, "p", ["e1", "e2"]) == (None, None)
    assert classifier_picks_from_store(runs, "q", None) == ("p", ["e1", "e2"])
    assert classifier_picks_from_store(runs, "p", ["e2"]) == (None, ["e1", "e2"])
    assert classifier_picks_from_store(none, "p", ["e1"]) == (None, [])
    assert classifier_picks_from_store(None, "p", ["e1"]) == (None, None)


def test_clear_dropped_columns_clears_only_what_the_store_lacks():
    from bfs2.ui.dashboard.panels import PANEL_CLASSIFIER_DEFAULT, clear_dropped_columns

    columns = ["timepoint", VOL, FEAT, "predicted_class"]
    clf = PANEL_CLASSIFIER_DEFAULT
    kept = {"id": "p1", "type": "scatter", "x": VOL, "y": [VOL, FEAT], "color_by": NONE_OPTION, "classifier": clf}
    assert clear_dropped_columns([kept], columns) is None
    gone = {"id": "p2", "type": "bar", "x": "Metadata_A", "y": [FEAT, "conf__r"], "color_by": "Metadata_A"}
    gone["classifier"] = "classifier_predictions/r"
    assert clear_dropped_columns([kept, gone], columns) == [kept, {**gone, "x": None, "y": [FEAT], "color_by": None}]
    # A Y with no feature left follows the rail; ids limit it to those panels.
    assert clear_dropped_columns([{"id": "p3", "y": "gone"}], columns) == [{"id": "p3", "y": None}]
    assert clear_dropped_columns([kept, gone], columns, ids=["p1"]) is None
    # A "Color by classifier" run whose class column is gone goes back to the default, its colour to the rail.
    out = clear_dropped_columns([{**gone, "x": VOL, "y": [FEAT], "color_by": VOL}], columns, classifiers=True)
    assert out == [{**gone, "x": VOL, "y": [FEAT], "color_by": None, "classifier": clf}]
    # The primary run colours by predicted_class, which the store has.
    primary = {"id": "p4", "classifier": "classifier_predictions/p", "color_by": VOL}
    assert clear_dropped_columns([primary], columns, primary_classifier=primary["classifier"], classifiers=True) is None


def _named_entry(name: str) -> dict:
    """The registered callback whose function is ``name`` (for one whose trigger moved)."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in GLOBAL_CALLBACK_MAP.items():
        if getattr(getattr(entry.get("callback"), "__wrapped__", None), "__name__", None) == name:
            return {"key": key, **entry}
    raise LookupError(f"no callback named {name}")


def _view_change(page: dict, reports: dict) -> list[dict]:
    """A filter change as the drop clear sees it: each panel's report (``{id: report}``) read as State."""
    from bfs2.ui.dashboard.filter_state import FilterState
    from bfs2.ui.dashboard.panel_render import PANEL_DROPPED_TYPE

    pattern = _sid({"type": PANEL_DROPPED_TYPE, "panel": ["ALL"]})
    page[f"{pattern}.data"] = list(reports.values())
    page[f"{pattern}.id"] = [{"type": PANEL_DROPPED_TYPE, "panel": pid} for pid in reports]
    page["dv-filter-state.data"] = FilterState.from_controls(scene="S0").to_store()
    _run(_named_entry("_clear_dropped_panel_columns"), page, "dv-filter-state.data")
    return page["dv-panels.data"]


@needs_dash
def test_a_panels_own_column_a_rebuild_dropped_is_cleared_from_its_config_once_noted(tmp_path):
    """Regression (FU-18): an extra panel's own config naming a column a plate-map save removed kept the name.
    Its figure fell back with a note, but the note stayed until the panel was edited and a saved view kept
    the name. The render notes and reports the columns; the figure on screen keeps its note until the view
    changes, the next figure is drawn without it, and that change clears the noted name from the config."""
    from dash import no_update

    from bfs2.ui.dashboard.filter_state import FilterState
    from tests.test_ui.test_dashboard_app import _registered_callback

    page, drop_compound = _compound_viewer(_plate_root(tmp_path))
    render = _registered_callback('"type":"dv-panel-graph"', ".figure")
    shared = {"x": "timepoint", "y": [VOL], "color_by": "predicted_class", "facet_by": None, "store_rev": 0}
    filter_data = FilterState.from_controls(scene=ALL_SCENES).to_store()
    stacked = {"id": "panel-3", "type": "stacked_area", **_OWN_AXES}
    page["dv-panels.data"] = [*page["dv-panels.data"], stacked]

    def draw(panel, rendered=None, report=None):
        return render(
            panel_in={"kind": "graph", "filter": filter_data, "shared": shared},
            panel=panel,
            _graph_id=None,
            rendered=rendered,
            lineage_click=None,
            primary_classifier=None,
            mode_data={"mode": "plate"},
            report=report,
        )

    assert draw(stacked)[2] is no_update  # nothing dropped, nothing reported
    drop_compound()
    shared["store_rev"] = 1
    fig, key, report = draw(stacked)
    assert _dropped_notes(fig) == _NOTE and report == {"key": key, "dropped": ["Metadata_Compound"]}
    # Redrawn for the same view, the figure on screen stays, note and all.
    assert draw(stacked, rendered=key, report=report) == (no_update, no_update, no_update)
    # The view changes: the next figure is drawn without the note even before the clear lands...
    shared["store_rev"] = 2
    fig, key, out = draw(stacked, rendered=key, report=report)
    assert _dropped_notes(fig) == [] and out is no_update
    # ...and the clear that change runs takes the noted name out of the panel's config.
    cleared = next(p for p in _view_change(page, {"panel-3": report}) if p["id"] == "panel-3")
    assert (cleared["x"], cleared["color_by"]) == (None, None)
    # The cleared config draws the same figure and retires the report; nothing is left to clear.
    assert draw(cleared, rendered=key, report=report) == (no_update, no_update, None)
    panels = page["dv-panels.data"]
    assert _view_change(page, {"panel-3": report}) is panels
    assert _view_change(page, {"panel-3": None}) is panels


@needs_dash
def test_the_drop_clear_resets_a_panel_classifier_on_a_compared_run_that_left(tmp_path):
    """Regression (W7-11): a panel's "Color by classifier" naming a compared run kept the run after it left
    the comparison. Its figure noted the run's class column, but the clear ran without the primary run and
    without classifier cleanup, so the override stayed and every later render went back to the note."""
    from bfs2.ui.dashboard.filter_state import FilterState
    from bfs2.ui.dashboard.panels import PANEL_CLASSIFIER_DEFAULT
    from tests.test_ui.test_dashboard_app import _registered_callback

    root = _plate_root(tmp_path, runs=(RUN_NEW, RUN_OLD))
    proxy, page = _viewer(root)
    primary, other = (f"classifier_predictions/{run}" for run in (RUN_NEW, RUN_OLD))
    _select_classifier(page, primary, [other])
    class_col = next(c for c in proxy.all_columns() if c.startswith("class__"))
    scatter = {"id": "panel-3", "type": "scatter", "x": VOL, "y": [FEAT], "color_by": None, "classifier": other}
    page["dv-panels.data"] = [*page["dv-panels.data"], scatter]
    _select_classifier(page, primary, [])  # the compared run leaves; its class column goes
    assert class_col not in proxy.all_columns()
    shared = {"x": "timepoint", "y": [VOL], "color_by": None, "facet_by": None, "store_rev": 1}
    _fig, _key, report = _registered_callback('"type":"dv-panel-graph"', ".figure")(
        panel_in={"kind": "graph", "filter": FilterState.from_controls(scene=ALL_SCENES).to_store(), "shared": shared},
        panel=scatter,
        _graph_id=None,
        rendered=None,
        lineage_click=None,
        primary_classifier=primary,
        mode_data={"mode": "plate"},
    )
    assert report["dropped"] == [class_col]
    cleared = next(p for p in _view_change(page, {"panel-3": report}) if p["id"] == "panel-3")
    assert cleared == {**scatter, "classifier": PANEL_CLASSIFIER_DEFAULT, "color_by": None}


@needs_dash
def test_the_drop_clear_clears_only_the_columns_a_panel_noted(tmp_path):
    """A column the panel's config names that went missing after its note (a second rebuild, a loaded view)
    stays until the panel's next render notes it: clearing it first would drop the panel's note for it."""
    page, drop_compound = _compound_viewer(_plate_root(tmp_path))
    drop_compound()
    scatter = {"id": "panel-3", "type": "scatter", "x": "Metadata_Compound", "y": [VOL, "Metadata_Later"]}
    page["dv-panels.data"] = [*page["dv-panels.data"], {**scatter, "color_by": "Metadata_Later"}]
    noted = {"panel-3": {"key": "k1", "dropped": ["Metadata_Compound"]}}
    cleared = next(p for p in _view_change(page, noted) if p["id"] == "panel-3")
    assert (cleared["x"], cleared["y"], cleared["color_by"]) == (None, [VOL, "Metadata_Later"], "Metadata_Later")
    noted = {"panel-3": {"key": "k2", "dropped": ["Metadata_Later"]}}
    cleared = next(p for p in _view_change(page, noted) if p["id"] == "panel-3")
    assert (cleared["x"], cleared["y"], cleared["color_by"]) == (None, [VOL], None)


@pytest.mark.unit
@needs_dash
def test_the_panel_model_is_on_no_declared_callback_loop(tmp_path):
    """Regression (W7-10): dv-panels -> each panel's dv-panel-cfg (the clientside fan-out) -> its render ->
    its dv-panel-dropped report -> the drop clear -> dv-panels was a declared loop across callbacks, which
    Dash does not support. Dash's own check missed it: ``allow_duplicate`` gives each such output its own
    ``@<hash>`` node. Read with that suffix stripped, pattern ids by type, and a callback's own Input ->
    Output edge left out (Dash allows that one)."""
    from collections import deque

    from tests.test_ui.test_dashboard_split import _build_and_capture

    def node(cid, prop) -> tuple[str, str]:
        cid = json.loads(cid) if isinstance(cid, str) and cid.startswith("{") else cid
        return (f"type={cid['type']}" if isinstance(cid, dict) else str(cid)), prop.split("@")[0]

    _app, specs = _build_and_capture(tmp_path)
    edges: dict[tuple[str, str], set] = {}
    for spec in specs:
        outs = {node(cid, prop) for cid, prop in _outputs(spec["output"])}
        for dep in spec["inputs"]:
            src = node(dep["id"], dep["property"])
            edges.setdefault(src, set()).update(outs - {src})
    start = ("dv-panels", "data")
    parent: dict = {start: None}
    todo = deque([start])
    while todo:
        cur = todo.popleft()
        for nxt in edges.get(cur, ()):
            if nxt == start:
                loop = [cur]
                while parent[loop[-1]] is not None:
                    loop.append(parent[loop[-1]])
                raise AssertionError(f"dv-panels feeds back into itself: {[*reversed(loop), start]}")
            if nxt not in parent:
                parent[nxt] = cur
                todo.append(nxt)


@needs_dash
def test_a_saved_view_does_not_keep_a_column_the_store_dropped(tmp_path):
    """Regression (FU-18): the main chart's own override and an extra panel's Y still named a column a
    plate-map save removed, and Set as default wrote the name into the view, which then opened with the
    note again."""
    from bfs2.analytics.presets import load_presets
    from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID
    from bfs2.ui.dashboard.modes import is_default_preset_name

    root = _plate_root(tmp_path)
    page, drop_compound = _compound_viewer(root)
    scatter = {"id": "panel-3", "type": "scatter", "x": VOL, "y": [FEAT, "Metadata_Compound"]}
    page["dv-panels.data"] = [{"id": PRIMARY_CHART_PANEL_ID, "type": "bar", **_OWN_AXES}, scatter]
    drop_compound()
    page["dv-set-default.n_clicks"] = 1
    _run(_callback_entry("dv-set-default.n_clicks", "dv-set-default"), page, "dv-set-default.n_clicks")
    saved = next(v for k, v in load_presets(root).items() if is_default_preset_name(k))
    items = {item["i"]: item for item in saved["layout"]}
    assert (items[PRIMARY_CHART_PANEL_ID]["cfg_x"], items[PRIMARY_CHART_PANEL_ID]["cfg_color_by"]) == (None, None)
    assert (items["panel-3"]["cfg_x"], items["panel-3"]["cfg_y"]) == (VOL, [FEAT])
    assert "Metadata_Compound" not in json.dumps(saved["layout"])


def test_serialize_view_config_saves_a_dropped_column_cleared():
    from bfs2.ui.dashboard.panels import PANEL_CLASSIFIER_DEFAULT
    from bfs2.ui.dashboard.view_config import serialize_view_config

    panel = {"id": "panel-3", "type": "scatter", "x": "Metadata_A", "y": [VOL, "Metadata_A"], "color_by": VOL}
    panel["classifier"] = "classifier_predictions/gone"
    controls = {"primary_classifier": "classifier_predictions/p"}
    item = serialize_view_config([panel], [], controls, columns=[VOL, "timepoint"])["layout"][0]
    assert (item["cfg_x"], item["cfg_y"], item["cfg_color_by"]) == (None, [VOL], None)
    assert item["cfg_classifier"] == PANEL_CLASSIFIER_DEFAULT
    # Without the store's columns the panel is saved as it is.
    assert serialize_view_config([panel], [], controls)["layout"][0]["cfg_x"] == "Metadata_A"


def test_stale_picks_resets_only_what_the_rebuilt_store_dropped():
    from bfs2.ui.dashboard.rail import stale_picks

    options = control_options([VOL, FEAT], ["predicted_class"], ["scene_key", "timepoint", VOL, FEAT], ["A", "B"])
    columns = ["scene_key", "timepoint", "track_id", "predicted_class", VOL, FEAT]
    kept = {
        "dv-x": FEAT,
        "dv-y": [VOL, FEAT],
        "dv-color": "track_id",
        "dv-facet": NONE_OPTION,
        "dv-class-filter": ["A"],
    }
    assert stale_picks(kept, columns, options) == {}
    assert stale_picks({"dv-x": None, "dv-y": None, "dv-color": None, "dv-class-filter": None}, columns, options) == {}
    dropped = {
        "dv-x": "conf__run",
        "dv-y": ["conf__run", FEAT],
        "dv-color": "class__run",
        "dv-facet": "Metadata_Gone",
        "dv-class-filter": ["A", "C"],
    }
    assert stale_picks(dropped, columns, options) == {
        "dv-x": "timepoint",
        "dv-y": [FEAT],
        "dv-color": NONE_OPTION,
        "dv-facet": NONE_OPTION,
        "dv-class-filter": ["A"],
    }
    # A Y that loses every feature falls back to the default feature; a lone string Y is a list of one.
    assert stale_picks({"dv-y": "conf__run"}, columns, options) == {"dv-y": [VOL]}
    # Without a timepoint column X falls back to the first column.
    assert stale_picks({"dv-x": "gone"}, ["scene_key", VOL], options) == {"dv-x": "scene_key"}


def test_store_control_options_read_the_class_values_only_with_predictions(tmp_path):
    from bfs2.ui.dashboard.rail import store_control_options

    store = _store(_plate_root(tmp_path))
    with_classes = store_control_options(store, True)
    assert [o["value"] for o in with_classes["dv-class-filter"]] == ["A", "B"]
    assert [o["value"] for o in with_classes["dv-y"]] == store.numeric_feature_columns()
    assert store_control_options(store, False)["dv-class-filter"] == []


def test_colour_browse_columns_are_the_colour_options():
    from bfs2.ui.dashboard.rail import color_browse_columns

    options = control_options([VOL], ["predicted_class"], ["scene_key", VOL], [])
    assert color_browse_columns(options) == ["track_id", "predicted_class"]
