"""Data Viewer presets, track counts and the regression-fit context guard.

Covers three fixes in the Data Viewer (``bfs2.ui.dashboard``):

- the "Max tracks to plot" cap takes the first N of the FILTERED tracks, and the
  badge counts matching tracks (``filtered_track_ids``, ``track_count_text``);
- a view preset saves and restores the whole view (time units and interval,
  classifier runs, 3D mode/timepoint, lineage view, the main chart's right-click
  overrides), clears numeric filter rows it does not carry, and resets the QC
  block of a view saved before ``FILTERS_VERSION`` 2 with a visible notice;
- a drawn fit belongs to the view it was made on and is cleared once the scene,
  chart type, X, Y or filters change.
"""

from __future__ import annotations

import importlib.util
import inspect
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.presets import save_preset
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources, list_prediction_sources
from bfs2.ui.dashboard import view_config
from bfs2.ui.dashboard.app import build_dash_app
from bfs2.ui.dashboard.chart_spec import build_chart_spec, filtered_track_ids, query_for_spec
from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID, DashboardConfig
from bfs2.ui.dashboard.filter_spec_builder import QC_FILTER_DEFAULTS, build_filter_spec
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.fit_panel import (
    clear_stale_fits,
    fit_context,
    fit_context_change,
    fit_filter_key,
    fit_selection_problem,
    fits_for_context,
)
from bfs2.ui.dashboard.kpi_row import track_count_text
from bfs2.ui.dashboard.lineage_panel import LINEAGE_VIEW_FULL_TREE
from bfs2.ui.dashboard.panels import NO_BIN, merge_panels_with_primaries
from bfs2.ui.dashboard.view_config import (
    DEFAULT_PRESET_NAME,
    FILTERS_VERSION,
    FILTERS_VERSION_KEY,
    PRESET_CONTROL_IDS,
    PRESET_CONTROL_KEYS,
    QC_PRESET_KEYS,
    clamp_timepoint,
    filters_from_view_config,
    migrate_view_config_filters,
    qc_reset_notice,
    resolve_classifier_restore,
    serialize_view_config,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")


# ------------------------------------------------------------------ fixtures
def _write_tracked_project(root: Path, volume_col: str = "volume") -> None:
    """Scene S0: tracks 100/200/300 (volume ~10/~20/~30) over two timepoints, plus
    object 4 at timepoint 0 (volume 40) that no track claims.

    ``volume_col`` names the volume column; only a ``gpu_volume_um3*`` name is a size
    column, so only then does the project have the outlier rule and its QC controls.
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 7,
            "timepoint": [0, 1, 0, 1, 0, 1, 0],
            "object_id": [1, 1, 2, 2, 3, 3, 4],
            volume_col: [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0],
            "area": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 6,
            "timepoint": [0, 1, 0, 1, 0, 1],
            "object_id": [1, 1, 2, 2, 3, 3],
            "track_id": [100, 100, 200, 200, 300, 300],
            "parent_id": [-1] * 6,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)


def _make_store(root: Path, volume_col: str = "volume") -> TrackDataStore:
    _write_tracked_project(root, volume_col)
    return TrackDataStore(discover_sources(root))


# A size column: a loaded view's QC outlier settings apply only where the outlier
# rule exists (a hidden control is dropped from a loaded view, see sanitize_view_config).
SIZE_COL = "gpu_volume_um3_C0"


def _make_store_two_classifiers(root: Path) -> TrackDataStore:
    """The tracked project plus two classifier runs (rf_old, then the newer rf_new)."""
    _write_tracked_project(root)
    for run in ("rf_old", "rf_new"):
        cls = root / "classifier_predictions" / run
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 7,
                "timepoint": [0, 1, 0, 1, 0, 1, 0],
                "object_id": [1, 1, 2, 2, 3, 3, 4],
                "predicted_class": ["G1", "S", "G1", "M", "S", "S", "M"],
                "confidence": [0.9, 0.8, 0.7, 0.95, 0.6, 0.5, 0.4],
            }
        ).to_csv(cls / "predictions.csv", index=False)
        time.sleep(0.05)
    return TrackDataStore(discover_sources(root))


def _volume_spec(lo: float, hi: float = 100.0) -> FilterSpec:
    return build_filter_spec("S0", None, None, None, [("volume", lo, hi)], None)


# ------------------------------------------------------ callback test harness
def _find_deep(node, comp_id):
    """Find a component by id, descending into ``children`` and grid ``items``."""
    if getattr(node, "id", None) == comp_id:
        return node
    children = getattr(node, "children", None)
    branches = list(children) if isinstance(children, (list, tuple)) else ([children] if children is not None else [])
    branches.extend(getattr(node, "items", None) or [])
    for child in branches:
        found = _find_deep(child, comp_id)
        if found is not None:
            return found
    return None


def _callback_entry(*, output: str | None = None, input_id: str | None = None):
    """The server callback whose output key contains ``output`` or whose inputs include ``input_id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in GLOBAL_CALLBACK_MAP.items():
        if "callback" not in entry:  # a clientside callback
            continue
        if output is not None and output in key:
            return key, entry
        if input_id is not None and any(f"{i['id']}.{i['property']}" == input_id for i in entry["inputs"]):
            return key, entry
    raise LookupError(output or input_id)


def _output_index(key: str, prop_id: str) -> int:
    """Position of ``prop_id`` (``"<id>.<prop>"``) among a multi-output callback's outputs."""
    outputs = [part.split("@")[0] for part in key.strip(".").split("...")]
    return outputs.index(prop_id)


def _call(fn, trigger: str, *args, **kwargs):
    """Call a callback closure with ``ctx.triggered`` set to ``trigger``, outside a request.

    Positional ``args`` are trimmed to what ``fn`` accepts, and parameters it takes
    but the test does not name are passed as ``None``, so a test keeps working when
    a callback gains an Input or State it does not care about.
    """
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values()):
        call_args = list(args)
    else:
        call_args = list(args[: len(params)])
    if kwargs:
        call_args = []
        kwargs = {name: kwargs.get(name) for name in params}
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": None}]))
    try:
        return fn(*call_args, **kwargs)
    finally:
        context_value.reset(token)


def _build(store, root: Path):
    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


def _chart_kwargs(**overrides) -> dict:
    base = {
        "scene": "S0",
        "chart_type": "line",
        "x": "timepoint",
        "y": ["volume"],
        "color_by": "(none)",
        "facet_by": "(none)",
        "tracks": [],
        "max_tracks": 50,
        "classes": [],
        "tp_range": None,
        "num_vals": [],
        "conf": [0.0, 1.0],
        "marker_size": 6,
        "trellis_cols": 6,
        "cat_col": "(none)",
        "cat_vals": [],
        "fits": [],
        "outlier_factor": None,
        "outlier_direction": "above",
        "min_track_length": None,
        "qc_mode": "exclude",
        "three_d_mode": "trajectory",
        "show_unselected": False,
        "unselected_opacity": 0.3,
        "x_units": "frames",
        "interval_min": 1.0,
        "panels": None,
        "panel_classifier": None,
        "_store_rev": 0,
        "num_ids": [],
    }
    base.update(overrides)
    # The chart reads the rail filters from the one collected dv-filter-state store.
    base["filter_data"] = FilterState.from_controls(
        **{k: base[k] for k in inspect.signature(FilterState.from_controls).parameters if k in base}
    ).to_store()
    return base


def _volume_filter(lo: float, hi: float = 100.0) -> dict:
    """A feature filter row on volume, as the rows publish it (the filter state's ``numeric``)."""
    return {"numeric": [{"column": "volume", "lo": lo, "hi": hi, "mode": "value"}]}


# ======================================================= Max tracks after filter
@pytest.mark.unit
def test_max_tracks_cap_takes_the_first_filtered_tracks(tmp_path):
    # Regression: the cap used to take the first N ids of the UNFILTERED scene, so
    # with volume >= 25 and a cap of 1 it picked track 100, which the filter then
    # removed, and the chart was empty although track 300 matched.
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None, filter_spec=_volume_spec(25.0), max_tracks=1)
    assert set(df["track_id"]) == {300}


@pytest.mark.unit
def test_max_tracks_cap_counts_only_tracks_that_pass(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None, filter_spec=_volume_spec(15.0), max_tracks=2)
    assert set(df["track_id"]) == {200, 300}


@pytest.mark.unit
def test_query_for_spec_tracked_scene_filtered_empty_never_shows_untracked_objects(tmp_path):
    # Object 4 (volume 40) belongs to no track. When the filters remove every
    # track, the chart stays empty instead of falling back to untracked objects.
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None, filter_spec=_volume_spec(35.0), max_tracks=5)
    assert df.empty


@pytest.mark.unit
def test_filtered_track_ids_applies_the_filter_and_sorts(tmp_path):
    store = _make_store(tmp_path)
    assert filtered_track_ids(store, "S0", _volume_spec(15.0)) == [200, 300]
    # Untracked object 4 passes volume >= 35 but has no track id.
    assert filtered_track_ids(store, "S0", _volume_spec(35.0)) == []


@pytest.mark.unit
def test_filtered_track_ids_without_filters_is_the_scene_track_list(tmp_path):
    store = _make_store(tmp_path)
    assert filtered_track_ids(store, "S0", None) == [100, 200, 300]
    assert filtered_track_ids(store, "S0", FilterSpec(scene="S0")) == [100, 200, 300]


@pytest.mark.unit
def test_filtered_track_ids_honours_an_explicit_track_selection(tmp_path):
    store = _make_store(tmp_path)
    spec = build_filter_spec("S0", [100, 300], None, None, [("volume", 15.0, 100.0)], None)
    assert filtered_track_ids(store, "S0", spec) == [300]


# ------------------------------------------------------------- badge text
@pytest.mark.unit
def test_track_count_text_names_matching_and_scene_totals():
    text = track_count_text(5, 52, scene_total=393)
    assert text.startswith("Showing 5 of 52 matching tracks (393 in scene)")
    # The cap is why only 5 of 52 show, so the hint stays.
    assert "Max tracks to plot" in text


@pytest.mark.unit
def test_track_count_text_no_cap_hint_when_filters_explain_the_drop():
    assert track_count_text(52, 52, scene_total=393) == "Showing 52 of 52 matching tracks (393 in scene)"


@pytest.mark.unit
def test_track_count_text_unfiltered_keeps_the_plain_form():
    assert track_count_text(393, 393, scene_total=393) == "Showing 393 of 393 tracks"
    assert track_count_text(50, 393, scene_total=393).startswith("Showing 50 of 393 tracks —")


@pytest.mark.unit
def test_track_count_text_explicit_selection_never_nags():
    assert track_count_text(2, 52, explicit_selection=True, scene_total=393) == (
        "Showing 2 of 52 matching tracks (393 in scene)"
    )


@pytest.mark.unit
@needs_dash
def test_chart_badge_counts_filtered_tracks(tmp_path):
    # Regression: the badge numerator came from the cap over unfiltered ids and the
    # denominator was the whole scene ("Showing 0 of 3 tracks — raise ...").
    store = _make_store(tmp_path)
    _build(store, tmp_path)
    key, entry = _callback_entry(output="dv-track-count.children")
    fn = entry["callback"].__wrapped__
    out = _call(fn, "dv-scene.value", **_chart_kwargs(max_tracks=1, **_volume_filter(15.0)))
    badge = out[_output_index(key, "dv-track-count.children")]
    assert badge.startswith("Showing 1 of 2 matching tracks (3 in scene)")
    out = _call(fn, "dv-scene.value", **_chart_kwargs(max_tracks=50, **_volume_filter(25.0)))
    assert out[_output_index(key, "dv-track-count.children")] == "Showing 1 of 1 matching tracks (3 in scene)"
    out = _call(fn, "dv-scene.value", **_chart_kwargs(max_tracks=50))
    assert out[_output_index(key, "dv-track-count.children")] == "Showing 3 of 3 tracks"


def _make_two_scene_store(root: Path) -> TrackDataStore:
    """Scenes S0 and S1, each with tracks 1 and 2 over two timepoints (track ids repeat per scene)."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4 + ["S1"] * 4,
            "timepoint": [0, 1, 0, 1] * 2,
            "object_id": [1, 1, 2, 2] * 2,
            "volume": [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0],
            "centroid_x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "centroid_y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "centroid_z": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    ).to_parquet(feat / "features.parquet")
    for scene in ("S0", "S1"):
        trk = root / "tracked" / f"Position_{scene}"
        trk.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": [f"Position_{scene}"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "track_id": [1, 1, 2, 2],
                "parent_id": [-1] * 4,
            }
        ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
def test_track_count_counts_each_scenes_tracks_on_all_scenes(tmp_path):
    # Follow-up 1: track ids are numbered per scene, so All scenes holds four tracks, not two ids.
    from bfs2.ui.dashboard.modes import ALL_SCENES

    store = _make_two_scene_store(tmp_path)
    assert store.track_count() == 4
    assert store.track_count(spec=replace(_volume_spec(25.0), scene=None)) == 2  # S1's two tracks
    assert store.track_count(spec=replace(_volume_spec(15.0), scene=None)) == 3
    assert store.track_count(spec=FilterSpec(scenes=("S0", "S1"))) == 4
    # One scene counts its ids, as track_ids and filtered_track_ids list them.
    assert store.track_count("S0") == len(store.track_ids("S0")) == 2
    s0_filter = _volume_spec(15.0)
    assert store.track_count("S0", spec=s0_filter) == len(filtered_track_ids(store, "S0", s0_filter)) == 1
    # The id list the "Max tracks" cap slices still names each id once.
    assert filtered_track_ids(store, ALL_SCENES) == store.track_ids() == [1, 2]


@pytest.mark.unit
@needs_dash
@pytest.mark.parametrize("chart_type", ["scatter3d", "line", "histogram"])
def test_chart_badge_counts_each_scenes_tracks_on_all_scenes(tmp_path, chart_type):
    """Follow-up 1: on All scenes the badge counted track ids, so two scenes' tracks 1 and 2
    read "Showing 2 of 2 tracks" while four tracks were drawn; one scene keeps its count."""
    from bfs2.ui.dashboard.modes import ALL_SCENES

    _build(_make_two_scene_store(tmp_path), tmp_path)
    key, entry = _callback_entry(output="dv-track-count.children")
    fn = entry["callback"].__wrapped__
    kwargs = {"chart_type": chart_type, "three_d_mode": "trajectory"}
    out = _call(fn, "dv-scene.value", **_chart_kwargs(scene=ALL_SCENES, **kwargs))
    assert out[_output_index(key, "dv-track-count.children")] == "Showing 4 of 4 tracks"
    out = _call(fn, "dv-scene.value", **_chart_kwargs(scene=ALL_SCENES, **kwargs, **_volume_filter(25.0)))
    assert out[_output_index(key, "dv-track-count.children")] == "Showing 2 of 2 matching tracks (4 in scene)"
    out = _call(fn, "dv-scene.value", **_chart_kwargs(scene="S1", **kwargs))
    assert out[_output_index(key, "dv-track-count.children")] == "Showing 2 of 2 tracks"


# ================================================================= presets
@pytest.mark.unit
def test_preset_keys_cover_the_whole_view():
    for key in (
        "x_units",
        "interval_min",
        "primary_classifier",
        "compare_classifiers",
        "three_d_mode",
        "three_d_timepoint",
        "lineage_view",
    ):
        assert key in PRESET_CONTROL_KEYS
    assert tuple(PRESET_CONTROL_IDS) == PRESET_CONTROL_KEYS
    # One source of truth for the QC block: the keys ARE the rail's QC defaults.
    assert QC_PRESET_KEYS == tuple(QC_FILTER_DEFAULTS)
    assert set(QC_PRESET_KEYS) <= set(PRESET_CONTROL_KEYS)
    assert not hasattr(view_config, "QC_CONTROL_DEFAULTS")


@pytest.mark.unit
@needs_dash
def test_every_preset_control_id_is_in_the_layout(tmp_path):
    app = _build(_make_store(tmp_path), tmp_path)
    missing = [cid for cid in PRESET_CONTROL_IDS.values() if _find_deep(app.layout, cid) is None]
    assert missing == []
    assert _find_deep(app.layout, "dv-preset-notice").hide is True
    # One notice: the QC reset is explained in dv-preset-notice, not a rail text.
    assert _find_deep(app.layout, "dv-qc-notice") is None
    assert _find_deep(app.layout, "dv-chart-context") is not None


@pytest.mark.unit
def test_serialize_view_config_stamps_the_filters_version():
    cfg = serialize_view_config([], [], {"scene": "S0"})
    assert cfg[FILTERS_VERSION_KEY] == FILTERS_VERSION == 2


@pytest.mark.unit
def test_merge_panels_with_primaries_restores_the_main_chart_overrides():
    # Regression: only the primary's classifier survived a load; its right-click
    # chart type, axes, colour and binning were dropped.
    saved = [
        {
            "id": PRIMARY_CHART_PANEL_ID,
            "type": "box",
            "x": "predicted_class",
            "y": ["area"],
            "color_by": "scene_key",
            "x_bin": {"mode": "percentile", "value": 4},
            "y_bin": dict(NO_BIN),
            "classifier": "run_z",
        },
        {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "box", "x": "area"},
    ]
    chart, lineage = merge_panels_with_primaries([], saved)[:2]
    assert chart["id"] == PRIMARY_CHART_PANEL_ID
    assert (chart["type"], chart["x"], chart["y"], chart["color_by"]) == (
        "box",
        "predicted_class",
        ["area"],
        "scene_key",
    )
    assert chart["x_bin"] == {"mode": "percentile", "value": 4}
    assert "y_bin" not in chart  # unbinned follows the default
    assert chart["classifier"] == "run_z"
    assert lineage == {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"}


@pytest.mark.unit
def test_merge_panels_with_primaries_unset_fields_keep_following_the_rail():
    saved = [{"id": PRIMARY_CHART_PANEL_ID, "type": "chart", "x": None, "y": None, "color_by": None}]
    chart = merge_panels_with_primaries([], saved)[0]
    assert chart == {"id": PRIMARY_CHART_PANEL_ID, "type": "chart"}
    # An explicit Y clear ([]) is an override, not "unset".
    cleared = merge_panels_with_primaries([], [{"id": PRIMARY_CHART_PANEL_ID, "y": []}])[0]
    assert cleared["y"] == []


@pytest.mark.unit
def test_migrate_view_config_filters_resets_a_versionless_qc_block():
    config = {"filters": {"scene": "S0", "qc_mode": "exclude", "outlier_factor": 4.0}}
    migrated, note = migrate_view_config_filters(config)
    assert note is not None
    out = filters_from_view_config(migrated)
    assert {k: out[k] for k in QC_PRESET_KEYS} == QC_FILTER_DEFAULTS
    assert out["scene"] == "S0"
    assert migrated[FILTERS_VERSION_KEY] == FILTERS_VERSION


@pytest.mark.unit
def test_migrate_view_config_filters_keeps_current_views_and_views_without_qc():
    current = {FILTERS_VERSION_KEY: 2, "filters": {"qc_mode": "show_only"}}
    assert migrate_view_config_filters(current) == (current, None)
    no_qc = {"filters": {"scene": "S0"}}
    assert migrate_view_config_filters(no_qc) == (no_qc, None)
    # A version that is not a number counts as no version at all.
    junk = {FILTERS_VERSION_KEY: "junk", "filters": {"qc_mode": "show_only"}}
    assert migrate_view_config_filters(junk)[1] is not None


@pytest.mark.unit
def test_qc_reset_notice_names_the_view_and_the_reset_controls():
    _, note = migrate_view_config_filters({"filters": {"qc_mode": "show_only"}})
    text = qc_reset_notice("Preset “old”", note)
    assert text.startswith("Preset “old” was saved by an older Data Viewer")
    assert "outlier rule off" in text and "min track length 1" in text and "Hide flagged" in text
    assert "QC mode" in text


@pytest.mark.unit
def test_resolve_classifier_restore_changes_only_what_differs():
    valid = ["rf_new", "rf_old", "rf_x"]
    # Same primary, same compare set (order aside): leave both alone.
    assert resolve_classifier_restore("rf_new", ["rf_old"], "rf_new", ["rf_old"], valid) == (None, None)
    assert resolve_classifier_restore("rf_new", ["rf_x", "rf_old"], "rf_new", ["rf_old", "rf_x"], valid) == (
        None,
        None,
    )
    # A different, existing primary; a compare set cleared to [].
    assert resolve_classifier_restore("rf_old", [], "rf_new", ["rf_x"], valid) == ("rf_old", [])
    # A run the project no longer has is never set; missing runs drop from the set.
    assert resolve_classifier_restore("gone", ["gone", "rf_x"], "rf_new", [], valid) == (None, ["rf_x"])
    # A view saved without the keys changes nothing.
    assert resolve_classifier_restore(None, None, "rf_new", ["rf_old"], valid) == (None, None)


@pytest.mark.unit
def test_clamp_timepoint_rounds_and_clamps():
    assert clamp_timepoint(3.6, 0, 10) == 4
    assert clamp_timepoint(-2, 0, 10) == 0
    assert clamp_timepoint(99, 0, 10) == 10
    assert clamp_timepoint("x", 0, 10) is None
    assert clamp_timepoint(None, 0, 10) is None


# The filter rows' restore store and published predicate stores, as callback-map output keys.
_ROWS_RESTORE = '{"pid":"dvfr","type":"dvfr-restore"}.data'
_ROWS_SPEC = '{"pid":"dvfr","type":"dvfr-spec"}.data'
_ROWS_CSPEC = '{"pid":"dvfr","type":"dvfr-cspec"}.data'


def _load_outputs(tmp_path, store, config, *, current_classifier=None, current_compare=None):
    """Save ``config`` as preset "p", load it through the Load callback, return {prop_id: value}."""
    _build(store, tmp_path)
    save_preset(str(tmp_path), "p", config)
    key, entry = _callback_entry(input_id="dv-preset-load.n_clicks")
    out = _call(entry["callback"].__wrapped__, "dv-preset-load.n_clicks", 1, "p", current_classifier, current_compare)
    outputs = [part.split("@")[0] for part in key.strip(".").split("...")]
    return dict(zip(outputs, out, strict=True))


@pytest.mark.unit
@needs_dash
def test_loading_a_preset_without_numeric_filters_clears_the_rows(tmp_path):
    # Regression: the numeric restore was no_update when the preset had no numeric
    # filters, so rows added since stayed and kept filtering the loaded view.
    from dash import no_update

    out = _load_outputs(tmp_path, _make_store(tmp_path), serialize_view_config([], [], {"scene": "S0"}))
    assert out[_ROWS_RESTORE] == []
    assert out[_ROWS_RESTORE] is not no_update
    # The rows' published predicates are cleared in the same response.
    assert out[_ROWS_SPEC] == [] and out[_ROWS_CSPEC] == []


@pytest.mark.unit
@needs_dash
def test_preset_round_trips_the_view_settings(tmp_path):
    # Regression: x-units, interval, 3D mode/timepoint and the lineage view were
    # not saved, so a loaded preset kept whatever the session showed.
    controls = {
        "scene": "S0",
        "x_units": "minutes",
        "interval_min": 2.5,
        "three_d_mode": "time",
        "three_d_timepoint": 1,
        "lineage_view": LINEAGE_VIEW_FULL_TREE,
    }
    out = _load_outputs(tmp_path, _make_store(tmp_path), serialize_view_config([], [], controls))
    assert out["dv-x-units.value"] == "minutes"
    assert out["dv-interval-min.value"] == 2.5
    assert out["dv-3d-mode.value"] == "time"
    assert out["dv-3d-timepoint.value"] == 1
    assert out["dv-lineage-view.value"] == LINEAGE_VIEW_FULL_TREE
    assert out["dv-preset-notice.hide"] is True


@pytest.mark.unit
@needs_dash
def test_preset_3d_timepoint_is_clamped_to_the_project(tmp_path):
    controls = {"three_d_timepoint": 999}
    out = _load_outputs(tmp_path, _make_store(tmp_path), serialize_view_config([], [], controls))
    assert out["dv-3d-timepoint.value"] == 1  # the fixture's last timepoint


@pytest.mark.unit
@needs_dash
def test_preset_restores_the_main_chart_overrides(tmp_path):
    panels = [
        {"id": PRIMARY_CHART_PANEL_ID, "type": "scatter", "x": "area", "y": ["volume"], "color_by": None},
        {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"},
    ]
    out = _load_outputs(tmp_path, _make_store(tmp_path), serialize_view_config(panels, [], {"scene": "S0"}))
    chart = out["dv-panels.data"][0]
    assert (chart["id"], chart["type"], chart["x"], chart["y"]) == (
        PRIMARY_CHART_PANEL_ID,
        "scatter",
        "area",
        ["volume"],
    )


@pytest.mark.unit
@needs_dash
def test_versionless_preset_loads_with_the_qc_block_reset_and_a_notice(tmp_path):
    # Regression (D1): an old preset's QC values meant the inverse of their labels;
    # loading restored them verbatim and said nothing.
    legacy = {
        "layout": [],
        "filters": {"scene": "S0", "qc_mode": "exclude", "outlier_factor": 4.0, "min_track_length": 3},
    }
    out = _load_outputs(tmp_path, _make_store(tmp_path, SIZE_COL), legacy)
    assert out["dv-min-track-length.value"] != 3
    for key, value in QC_FILTER_DEFAULTS.items():
        assert out[f"{PRESET_CONTROL_IDS[key]}.value"] == value
    assert out["dv-preset-notice.hide"] is False
    assert out["dv-preset-notice.children"].startswith("Preset “p” was saved by an older Data Viewer")
    assert out["dv-scene.value"] == "S0"


@pytest.mark.unit
@needs_dash
def test_pre_fix_preset_loads_with_the_new_qc_defaults_not_the_old_ones(tmp_path):
    # Regression (merge of the preset and filter-semantics fixes): the preset
    # package reset a legacy QC block to the PRE-fix defaults (rule "above",
    # "Show only flagged"), which re-applied the inverted behaviour on load. An
    # unversioned view carrying the old values must open with QC_FILTER_DEFAULTS.
    legacy = {
        "layout": [],
        "filters": {
            "scene": "S0",
            "outlier_factor": 4.0,
            "outlier_direction": "above",
            "min_track_length": 3,
            "qc_mode": "show_only",
        },
    }
    out = _load_outputs(tmp_path, _make_store(tmp_path, SIZE_COL), legacy)
    assert out["dv-outlier-direction.value"] == "off"
    assert out["dv-qc-mode.value"] == "exclude"
    assert out["dv-outlier-factor.value"] == 2.5
    assert out["dv-min-track-length.value"] == 1
    assert out["dv-preset-notice.hide"] is False
    notice = out["dv-preset-notice.children"]
    assert notice.startswith("Preset “p” was saved by an older Data Viewer")
    assert "outlier rule off" in notice and "Hide flagged" in notice
    assert not any("dv-qc-notice" in prop for prop in out)


@pytest.mark.unit
@needs_dash
def test_version_2_preset_loads_its_qc_values_as_saved(tmp_path):
    controls = {
        "scene": "S0",
        "outlier_factor": 4.0,
        "outlier_direction": "above",
        "min_track_length": 2,
        "qc_mode": "show_only",
    }
    config = serialize_view_config([], [], controls)
    assert config[FILTERS_VERSION_KEY] == 2
    out = _load_outputs(tmp_path, _make_store(tmp_path, SIZE_COL), config)
    assert out["dv-outlier-factor.value"] == 4.0
    assert out["dv-outlier-direction.value"] == "above"
    assert out["dv-min-track-length.value"] == 2
    assert out["dv-qc-mode.value"] == "show_only"
    assert out["dv-preset-notice.hide"] is True
    assert out["dv-preset-notice.children"] == ""


@pytest.mark.unit
@needs_dash
def test_preset_restores_classifier_runs_only_when_they_change(tmp_path):
    store = _make_store_two_classifiers(tmp_path)
    names = [name for name, _path in list_prediction_sources(tmp_path)]
    newest, older = names[0], names[1]
    controls = {"primary_classifier": older, "compare_classifiers": [newest]}
    out = _load_outputs(
        tmp_path,
        store,
        serialize_view_config([], [], controls),
        current_classifier=newest,
        current_compare=[],
    )
    assert out["dv-classifier.value"] == older
    assert out["dv-compare-classifiers.value"] == [newest]
    # Loading the same selection again sets neither (each set rebuilds the store).
    from dash import no_update

    out = _load_outputs(
        tmp_path,
        store,
        serialize_view_config([], [], controls),
        current_classifier=older,
        current_compare=[newest],
    )
    assert out["dv-classifier.value"] is no_update
    assert out["dv-compare-classifiers.value"] is no_update


@pytest.mark.unit
@needs_dash
def test_save_preset_callback_captures_the_new_controls(tmp_path):
    from bfs2.analytics.presets import load_presets

    _build(_make_store(tmp_path), tmp_path)
    key, entry = _callback_entry(input_id="dv-preset-save.n_clicks")
    values = dict.fromkeys(PRESET_CONTROL_KEYS)
    values.update(
        scene="S0",
        x_units="hours",
        interval_min=5.0,
        three_d_mode="mean",
        three_d_timepoint=1,
        lineage_view=LINEAGE_VIEW_FULL_TREE,
        primary_classifier="rf_new",
        compare_classifiers=["rf_old"],
    )
    fn = entry["callback"].__wrapped__
    _call(fn, "dv-preset-save.n_clicks", 1, 0, "mine", None, None, None, [], [], [], [], *values.values())
    saved = load_presets(str(tmp_path))["mine"]
    assert saved[FILTERS_VERSION_KEY] == 2
    assert saved["filters"]["x_units"] == "hours"
    assert saved["filters"]["interval_min"] == 5.0
    assert saved["filters"]["three_d_mode"] == "mean"
    assert saved["filters"]["lineage_view"] == LINEAGE_VIEW_FULL_TREE
    assert saved["filters"]["primary_classifier"] == "rf_new"
    assert saved["filters"]["compare_classifiers"] == ["rf_old"]


@pytest.mark.unit
@needs_dash
def test_default_on_launch_keeps_numeric_rows_and_flags_a_legacy_default(tmp_path):
    from dash import no_update

    _build(_make_store(tmp_path), tmp_path)
    save_preset(str(tmp_path), DEFAULT_PRESET_NAME, {"layout": [], "filters": {"qc_mode": "show_only"}})
    key, entry = _callback_entry(input_id="dv-bootstrap.n_intervals")
    out = _call(entry["callback"].__wrapped__, "dv-bootstrap.n_intervals", 1, None, None)
    outputs = dict(zip([p.split("@")[0] for p in key.strip(".").split("...")], out, strict=True))
    assert outputs[_ROWS_RESTORE] is no_update
    assert outputs["dv-qc-mode.value"] == QC_FILTER_DEFAULTS["qc_mode"]
    assert outputs["dv-preset-notice.children"].startswith("The saved default view")
    assert outputs["dv-preset-notice.hide"] is False


@pytest.mark.unit
@needs_dash
def test_grid_rebuild_keeps_the_lineage_view(tmp_path):
    # Regression: loading a preset sets dv-panels, the grid rebuilds every panel,
    # and the rebuilt lineage panel came back as Parent -> daughters, discarding
    # the view the preset (or the user) had just set.
    _build(_make_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(output="dv-grid.items")
    panels = merge_panels_with_primaries([])
    items, _layout, _ids, _types, _parked = _call(
        entry["callback"].__wrapped__,
        "dv-panels.data",
        panels=panels,
        maximized=None,
        current_layout=[],
        mounted_ids=[],
        lineage_view=LINEAGE_VIEW_FULL_TREE,
    )
    lineage = next(item for item in items if item.id == PRIMARY_LINEAGE_PANEL_ID)
    assert _find_deep(lineage, "dv-lineage-view").value == LINEAGE_VIEW_FULL_TREE


# ========================================================== fit context guard
def _ctx(**overrides) -> dict:
    base = {
        "scene": "S0",
        "chart_type": "scatter",
        "x": "area",
        "y": ["volume"],
        "filters": "k",
        "store_rev": 0,
        "color": None,
    }
    base.update(overrides)
    return base


@pytest.mark.unit
def test_fit_filter_key_ignores_the_track_selection_but_not_filters():
    plain = fit_filter_key(build_filter_spec("S0", None, None, None, None, None))
    lassoed = fit_filter_key(build_filter_spec("S0", [100, 200], None, None, None, None))
    picked = fit_filter_key(build_filter_spec("S0", None, None, None, None, None, object_keys=[("S0", 0, 7)]))
    classed = fit_filter_key(build_filter_spec("S0", None, ["M"], None, None, None))
    assert plain == lassoed == picked
    assert plain != classed
    assert fit_filter_key(None) == ""


@pytest.mark.unit
def test_fit_context_normalises_y_to_a_list():
    ctx = fit_context("S0", "line", "timepoint", "volume", "k", None)
    assert ctx == {
        "scene": "S0",
        "chart_type": "line",
        "x": "timepoint",
        "y": ["volume"],
        "filters": "k",
        "store_rev": 0,
        "color": None,
    }
    assert fit_context("S0", "line", "timepoint", ["volume", "", "area"], "k", 2)["y"] == ["volume", "area"]


@pytest.mark.unit
def test_fit_context_change_names_the_first_difference():
    assert fit_context_change(_ctx(), _ctx()) is None
    assert fit_context_change(_ctx(), _ctx(y=["intensity"])) == "Y changed"
    assert fit_context_change(_ctx(), _ctx(scene="S9")) == "scene changed"
    assert fit_context_change(_ctx(), _ctx(chart_type="box")) == "chart type changed"
    assert fit_context_change(_ctx(), _ctx(filters="other")) == "filters changed"
    assert fit_context_change(_ctx(), _ctx(store_rev=1)) == "classifier changed"
    assert fit_context_change(None, _ctx()) == "view changed"


@pytest.mark.unit
def test_fits_for_context_keeps_only_this_view():
    here = {"model": "linear", "y_fit": [1], "context": _ctx()}
    there = {"model": "exponential", "y_fit": [1], "context": _ctx(y=["intensity"])}
    unstamped = {"model": "linear", "y_fit": [1]}
    assert fits_for_context([here, there, unstamped], _ctx()) == [here]


@pytest.mark.unit
def test_clear_stale_fits_replaces_a_stale_fit_with_a_notice():
    fits = [{"model": "linear", "y_fit": [1], "context": _ctx()}]
    assert clear_stale_fits(fits, _ctx()) is None
    cleared = clear_stale_fits(fits, _ctx(y=["intensity"]))
    assert cleared == [{"error": "Fit cleared: Y changed. Press Fit to fit this view.", "stale": True}]
    # The notice itself is never "stale" again, so a later change leaves it alone.
    assert clear_stale_fits(cleared, _ctx(scene="S9")) is None


@pytest.mark.unit
def test_clear_stale_fits_keeps_fits_of_this_view_and_drops_old_errors():
    here = {"model": "linear", "y_fit": [1], "context": _ctx()}
    old_error = {"model": "exponential", "error": "Curve fits need a numeric X axis", "context": _ctx(chart_type="box")}
    assert clear_stale_fits([here, old_error], _ctx()) == [here]
    assert clear_stale_fits([old_error], _ctx()) == []
    unstamped_error = {"model": "linear", "error": "Box/lasso-select points first"}
    assert clear_stale_fits([unstamped_error], _ctx()) is None


@pytest.mark.unit
def test_fit_selection_problem_guards_chart_type_and_view():
    selection = {"xs": [1.0, 2.0], "ys": [3.0, 4.0], "context": _ctx()}
    assert fit_selection_problem(_ctx(), selection) is None
    assert "numeric X axis" in fit_selection_problem(_ctx(chart_type="box"), selection)
    assert "numeric X axis" in fit_selection_problem(None, selection)
    stale = fit_selection_problem(_ctx(y=["intensity"]), selection)
    assert stale.startswith("The selected points belong to another view (Y changed)")
    # An empty selection is left to the fitter's own "select points first" message.
    assert fit_selection_problem(_ctx(), {"xs": [], "ys": []}) is None


@pytest.mark.unit
@needs_dash
def test_chart_does_not_draw_a_fit_made_on_another_y(tmp_path):
    # Regression: a fit stayed drawn after Y changed (a volume fit stretched an
    # intensity axis to 0-886) because the overlay ignored what it was fit on.
    store = _make_store(tmp_path)
    _build(store, tmp_path)
    key, entry = _callback_entry(output="dv-track-count.children")
    fn = entry["callback"].__wrapped__
    fit = {"model": "linear", "ok": True, "x_curve": [0.0, 1.0], "y_curve": [10.0, 11.0], "r2": 0.9}
    drawn = {"draw": "solid", "line_color": "#f5a623"}
    stale = {**fit, "context": {**_ctx(chart_type="line", x="timepoint", y=["area"]), **drawn}}
    out = _call(fn, "dv-y.value", **_chart_kwargs(fits=[stale]))
    assert not any("fit" in str(t.name or "") for t in out[0].data)
    # The same fit stamped with this chart's own context IS drawn.
    here = {**fit, "context": {**out[_output_index(key, "dv-chart-context.data")], **drawn}}
    out = _call(fn, "dv-fit-store.data", **_chart_kwargs(fits=[here]))
    assert any("fit" in str(t.name or "") for t in out[0].data)


@pytest.mark.unit
@needs_dash
def test_fit_callback_refuses_a_box_chart_and_a_stale_selection(tmp_path):
    # Regression: on a box chart "Fit linear" re-fit the old scatter selection,
    # drew it on the categorical axis and reported success.
    _build(_make_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(input_id="dv-fit-run.n_clicks")
    fn = entry["callback"].__wrapped__
    selection = {"xs": [1.0, 2.0, 3.0], "ys": [2.0, 4.0, 6.0], "frames": [], "context": _ctx()}
    common = {"x_units": "frames", "interval_min": 1.0, "retained": selection, "fits": [], "models": ["linear"]}
    box = _call(fn, "dv-fit-run.n_clicks", **common, chart_ctx=_ctx(chart_type="box"))
    assert len(box) == 1 and "numeric X axis" in box[0]["error"]
    moved = _call(fn, "dv-fit-run.n_clicks", **common, chart_ctx=_ctx(y=["intensity"]))
    assert "another view (Y changed)" in moved[0]["error"]
    ok = _call(fn, "dv-fit-run.n_clicks", **common, chart_ctx=_ctx())
    assert ok[0]["model"] == "linear" and "error" not in ok[0]
    assert ok[0]["context"].items() >= _ctx().items()


@pytest.mark.unit
@needs_dash
def test_fit_callback_drops_the_cleared_notice_on_a_new_fit(tmp_path):
    _build(_make_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(input_id="dv-fit-run.n_clicks")
    fn = entry["callback"].__wrapped__
    notice = {"error": "Fit cleared: Y changed. Press Fit to fit this view.", "stale": True}
    empty = _call(
        fn,
        "dv-fit-run.n_clicks",
        x_units="frames",
        interval_min=1.0,
        retained={"xs": [], "ys": []},
        fits=[notice],
        models=["linear"],
        chart_ctx=_ctx(),
    )
    # The fitter's own message replaces the notice instead of hiding behind it.
    assert len(empty) == 1 and empty[0]["error"].startswith("Box/lasso-select points first")


@pytest.mark.unit
@needs_dash
def test_clear_stale_fits_callback_and_selection_stamp(tmp_path):
    from dash import no_update

    _build(_make_store(tmp_path), tmp_path)
    _key, clear_entry = _callback_entry(input_id="dv-chart-context.data")
    clear = clear_entry["callback"].__wrapped__
    fits = [{"model": "linear", "y_fit": [1], "context": _ctx()}]
    assert _call(clear, "dv-chart-context.data", chart_ctx=_ctx(), fits=fits) is no_update
    cleared = _call(clear, "dv-chart-context.data", chart_ctx=_ctx(scene="S9"), fits=fits)
    assert cleared[0]["error"].startswith("Fit cleared: scene changed")

    _key, retain_entry = _callback_entry(output="dv-fit-selection.data")
    retain = retain_entry["callback"].__wrapped__
    selected = {"points": [{"x": 1, "y": 2, "customdata": [100, 0]}, {"x": 2, "y": 3, "customdata": [100, 1]}]}
    kept = _call(retain, "dv-chart.selectedData", selected=selected, x_field="area", y=["volume"], chart_ctx=_ctx())
    assert kept["context"] == _ctx()
