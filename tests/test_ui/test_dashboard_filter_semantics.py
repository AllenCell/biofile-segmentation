"""Data Viewer filter semantics: QC controls, outlier switch, confidence, numeric bounds.

The rail's default state must keep every row: the size-outlier rule is off until
the user picks a direction, the QC mode hides flagged rows, the confidence filter
only applies when narrowed (both bounds), and a numeric filter left at the
column's full range adds no clause, so NULL rows are not silently dropped. Saved
views carry ``filters_version``; an older view's QC block, which was applied with
the opposite polarity, is reset on load with a notice.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.presets import save_preset
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard.app import build_dash_app
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_spec_builder import QC_FILTER_DEFAULTS, build_filter_spec, qc_mode_to_invert
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.view_config import (
    FILTERS_VERSION,
    filters_from_view_config,
    migrate_view_config_filters,
    serialize_view_config,
)

_HAS_DASH = all(
    importlib.util.find_spec(m) is not None
    for m in ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C1_nuclei"
AREA = "gpu_area_um2_C1_nuclei"


# --------------------------------------------------------------------- fixtures
def _write_features(root: Path, frame: pd.DataFrame) -> None:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(feat / "features.parquet")


def _write_lut(root: Path, timepoints: list[int], object_ids: list[int], track_ids: list[int]) -> None:
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * len(object_ids),
            "timepoint": timepoints,
            "object_id": object_ids,
            "track_id": track_ids,
            "parent_id": [-1] * len(object_ids),
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)


def _write_predictions(root: Path, timepoints: list[int], object_ids: list[int], confidence: list[float]) -> None:
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * len(object_ids),
            "timepoint": timepoints,
            "object_id": object_ids,
            "predicted_class": ["G1"] * len(object_ids),
            "confidence": confidence,
        }
    ).to_csv(cls / "predictions.csv", index=False)


def _make_tracked_store(root: Path, *, with_predictions: bool = True) -> TrackDataStore:
    """10 objects in S0: tracks 100/200 (3 timepoints), 300 (1 timepoint), NULL volumes.

    Volumes: 10, 11, 12, 20, 21, 500, 15, None, None, 13 -> non-null median 14,
    so 2.5 x median = 35 flags only the 500 row (object 6). Objects 8 and 9 have
    a NULL volume; objects 9 and 10 are untracked (no LUT row).
    Confidence 0.9 everywhere except 0.4 on objects 1 and 2.
    """
    tps = [0, 1, 2, 0, 1, 2, 0, 1, 0, 1]
    oids = list(range(1, 11))
    _write_features(
        root,
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 10,
                "timepoint": tps,
                "object_id": oids,
                VOL: [10.0, 11.0, 12.0, 20.0, 21.0, 500.0, 15.0, None, None, 13.0],
                "area": [1.0] * 10,
            }
        ),
    )
    _write_lut(root, tps[:8], oids[:8], [100, 100, 100, 200, 200, 200, 300, 400])
    if with_predictions:
        _write_predictions(root, tps, oids, [0.4, 0.4] + [0.9] * 8)
    return TrackDataStore(discover_sources(root))


def _make_untracked_store(root: Path) -> TrackDataStore:
    _write_features(
        root,
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 3,
                "timepoint": [0, 0, 0],
                "object_id": [1, 2, 3],
                VOL: [10.0, 20.0, 30.0],
            }
        ),
    )
    _write_predictions(root, [0, 0, 0], [1, 2, 3], [0.9, 0.8, 0.7])
    return TrackDataStore(discover_sources(root))


def _make_2d_store(root: Path) -> TrackDataStore:
    _write_features(
        root,
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 5,
                "timepoint": [0] * 5,
                "object_id": [1, 2, 3, 4, 5],
                AREA: [10.0, 12.0, 11.0, 110.0, 9.0],
            }
        ),
    )
    return TrackDataStore(discover_sources(root))


# ---------------------------------------------------------------- layout tools
def _find(node, comp_id):
    path = _path_to(node, comp_id)
    return path[-1] if path else None


def _path_to(node, comp_id) -> list:
    """Return the list of layout nodes from ``node`` down to the component ``comp_id``."""
    if getattr(node, "id", None) == comp_id:
        return [node]
    children = getattr(node, "children", None)
    if children is None:
        return []
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        sub = _path_to(child, comp_id)
        if sub:
            return [node, *sub]
    return []


def _is_hidden(layout, comp_id) -> bool:
    path = _path_to(layout, comp_id)
    assert path, f"{comp_id} not in layout"
    return any((getattr(n, "style", None) or {}).get("display") == "none" for n in path)


def _callback_by_input(input_id: str):
    """Return the inner closure of the registered callback triggered by ``input_id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for entry in GLOBAL_CALLBACK_MAP.values():
        if any(i.get("id") == input_id for i in entry.get("inputs", [])) and "callback" in entry:
            if len(entry["inputs"]) == 1:
                return entry["callback"].__wrapped__
    raise AssertionError(f"no single-input callback for {input_id}")


def _kpi_callback():
    from dash._callback import GLOBAL_CALLBACK_MAP

    return GLOBAL_CALLBACK_MAP["dv-kpis.children"]["callback"].__wrapped__


def kpi_value(node, key: str):
    """The value text of the ``key`` KPI card in the KPI strip's children (``None`` when absent)."""
    if isinstance(node, (list, tuple)):
        return next((v for v in (kpi_value(n, key) for n in node) if v is not None), None)
    if getattr(node, "id", None) == {"type": "dv-kpi-value", "key": key}:
        return node.children
    children = getattr(node, "children", None)
    return None if children is None or isinstance(children, str) else kpi_value(children, key)


def _defaults(layout) -> dict:
    """The rail's filter control values as the viewer opens."""
    return {
        "scene": _find(layout, "dv-scene").value,
        "tp": _find(layout, "dv-tp-filter").value,
        "conf": _find(layout, "dv-conf-filter").value,
        "outlier_factor": _find(layout, "dv-outlier-factor").value,
        "outlier_direction": _find(layout, "dv-outlier-direction").value,
        "min_track_length": _find(layout, "dv-min-track-length").value,
        "qc_mode": _find(layout, "dv-qc-mode").value,
    }


def _kpi_objects(layout, num_filters: list | None = None, **overrides) -> int:
    """Run the KPI callback with the rail defaults (plus overrides); return the Objects count.

    ``num_filters`` are feature filter rows' published predicates.
    """
    v = {**_defaults(layout), **overrides}
    state = FilterState.from_controls(
        scene=v["scene"],
        tp_range=v["tp"],
        conf=v["conf"],
        numeric=num_filters or [],
        outlier_factor=v["outlier_factor"],
        outlier_direction=v["outlier_direction"],
        min_track_length=v["min_track_length"],
        qc_mode=v["qc_mode"],
    )
    value = kpi_value(_kpi_callback()(state.to_store(), [], None), "objects")
    assert value is not None, "no Objects KPI card"
    return int(str(value).replace(",", ""))


def _build(store: TrackDataStore, root: Path):
    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


# ------------------------------------------------------------- pure mapping
@pytest.mark.unit
def test_outlier_rule_off_adds_no_clause():
    spec = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.5, outlier_direction="off")
    assert spec.outlier_factor is None
    assert spec.outlier_col is None
    on = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.5, outlier_direction="below")
    assert on.outlier_factor == 2.5
    assert on.outlier_direction == "below"


@pytest.mark.unit
def test_confidence_range_maps_both_bounds():
    assert build_filter_spec("S0", None, None, None, None, [0.0, 0.6]).confidence_range == (0.0, 0.6)
    assert build_filter_spec("S0", None, None, None, None, [0.3, 1.0]).confidence_range == (0.3, 1.0)
    assert build_filter_spec("S0", None, None, None, None, [0.0, 1.0]).confidence_range is None
    assert build_filter_spec("S0", None, None, None, None, None).confidence_range is None


@pytest.mark.unit
def test_full_range_numeric_filter_adds_no_clause():
    bounds = {"vol": (1.0, 9.0)}
    full = build_filter_spec("S0", None, None, None, [("vol", 1.0, 9.0)], None, numeric_bounds=bounds)
    assert full.numeric_ranges == ()
    # Within half a slider step (span 8 -> step 0.08) of both ends still counts as full.
    near = build_filter_spec("S0", None, None, None, [("vol", 1.03, 8.97)], None, numeric_bounds=bounds)
    assert near.numeric_ranges == ()
    narrowed = build_filter_spec("S0", None, None, None, [("vol", 2.0, 9.0)], None, numeric_bounds=bounds)
    assert narrowed.numeric_ranges == (("vol", 2.0, 9.0),)
    # An all-NULL column has bounds (0, 0); its slider spans [0, 1] and adds nothing.
    empty = build_filter_spec("S0", None, None, None, [("x", 0.0, 1.0)], None, numeric_bounds={"x": (0.0, 0.0)})
    assert empty.numeric_ranges == ()
    # Without known bounds the window is applied as given.
    unknown = build_filter_spec("S0", None, None, None, [("vol", 1.0, 9.0)], None)
    assert unknown.numeric_ranges == (("vol", 1.0, 9.0),)


@pytest.mark.unit
def test_serialize_view_config_writes_filters_version():
    cfg = serialize_view_config([{"id": "p1", "type": "scatter"}], None, {"qc_mode": "exclude"})
    assert cfg["filters_version"] == FILTERS_VERSION == 2
    # The version sits beside the filters block, never inside the control values.
    assert "filters_version" not in filters_from_view_config(cfg)


@pytest.mark.unit
def test_versionless_preset_resets_qc_block():
    old = {
        "layout": [{"i": "p1", "type": "scatter"}],
        "filters": {
            "scene": "S1",
            "outlier_factor": 4.0,
            "outlier_direction": "above",
            "min_track_length": 5,
            "qc_mode": "show_only",
        },
    }
    migrated, note = migrate_view_config_filters(old)
    filters = filters_from_view_config(migrated)
    assert filters["scene"] == "S1"
    for key, value in QC_FILTER_DEFAULTS.items():
        assert filters[key] == value
    assert migrated["filters_version"] == 2
    assert note and "QC" in note
    # The stored preset dict is not mutated.
    assert old["filters"]["qc_mode"] == "show_only"
    assert "filters_version" not in old


@pytest.mark.unit
def test_versionless_flat_preset_resets_qc_block():
    old = {"scene": "S0", "qc_mode": "show_only", "outlier_direction": "above"}
    migrated, note = migrate_view_config_filters(old)
    filters = filters_from_view_config(migrated)
    assert filters["scene"] == "S0"
    assert filters["qc_mode"] == "exclude"
    assert filters["outlier_direction"] == "off"
    assert note


@pytest.mark.unit
def test_versioned_or_qc_free_preset_is_left_alone():
    current = {"layout": [], "filters": {"qc_mode": "show_only"}, "filters_version": 2}
    assert migrate_view_config_filters(current) == (current, None)
    builtin = {"layout": [{"i": "p", "type": "line"}], "filters": {}}
    migrated, note = migrate_view_config_filters(builtin)
    assert note is None
    assert filters_from_view_config(migrated) == {}


@pytest.mark.unit
def test_versionless_preset_already_at_defaults_has_no_note():
    old = {"filters": {"qc_mode": "exclude", "min_track_length": 1}}
    _, note = migrate_view_config_filters(old)
    assert note is None


# ------------------------------------------------------------------- layout
@pytest.mark.unit
@needs_dash
def test_qc_controls_default_to_rule_off_and_hide_flagged(tmp_path):
    layout = _build(_make_tracked_store(tmp_path), tmp_path).layout
    direction = _find(layout, "dv-outlier-direction")
    assert direction.value == "off"
    assert [o["value"] for o in direction.data] == ["off", "above", "below", "both"]
    qc = _find(layout, "dv-qc-mode")
    assert qc.value == "exclude"
    assert {o["value"]: o["label"] for o in qc.data} == {
        "exclude": "Hide flagged",
        "show_only": "Show only flagged",
    }
    assert qc_mode_to_invert(qc.value) is False


@pytest.mark.unit
@needs_dash
def test_default_filter_spec_keeps_null_size_rows(tmp_path):
    """The rail as it opens keeps all 10 objects, NULL volumes and the outlier included."""
    layout = _build(_make_tracked_store(tmp_path), tmp_path).layout
    assert _kpi_objects(layout) == 10
    # Switching the QC mode with the rule off changes nothing either.
    assert _kpi_objects(layout, qc_mode="show_only") == 10


@pytest.mark.unit
@needs_dash
def test_kpis_follow_outlier_rule_in_both_modes(tmp_path):
    layout = _build(_make_tracked_store(tmp_path), tmp_path).layout
    assert _kpi_objects(layout, outlier_direction="above") == 9
    assert _kpi_objects(layout, outlier_direction="above", qc_mode="show_only") == 1


@pytest.mark.unit
@needs_dash
def test_kpis_min_track_length_drops_short_tracks_in_default_mode(tmp_path):
    layout = _build(_make_tracked_store(tmp_path), tmp_path).layout
    # Tracks 300 and 400 have one timepoint each (objects 7, 8); untracked 9, 10 stay.
    assert _kpi_objects(layout, min_track_length=2) == 8
    assert _kpi_objects(layout, min_track_length=2, qc_mode="show_only") == 2


@pytest.mark.unit
@needs_dash
def test_kpis_confidence_upper_bound_applied(tmp_path):
    layout = _build(_make_tracked_store(tmp_path), tmp_path).layout
    assert _kpi_objects(layout, conf=[0.0, 0.6]) == 2
    assert _kpi_objects(layout, conf=[0.5, 1.0]) == 8


@pytest.mark.unit
@needs_dash
def test_kpis_full_range_numeric_filter_keeps_null_rows(tmp_path):
    store = _make_tracked_store(tmp_path)
    layout = _build(store, tmp_path).layout
    from bfs2.ui.dashboard import filter_rows as fr

    lo, hi = store.column_range(VOL)
    # A row typed to the column's full range stays untouched and publishes no predicate.
    row = fr.new_row_state(VOL, fr.column_facts(store._con, VOL))
    full = fr.apply_row_event(fr.apply_row_event(row, "min", lo), "max", hi)
    assert fr.row_predicate(full) is None
    assert _kpi_objects(layout, num_filters=[]) == 10
    # Narrowed, the NULL-volume rows (and those outside the window) drop out.
    narrowed = fr.row_predicate(fr.apply_row_event(row, "max", 20.0))
    assert _kpi_objects(layout, num_filters=[narrowed]) == 6


@pytest.mark.unit
@needs_dash
def test_min_track_length_hidden_on_untracked_project(tmp_path):
    untracked = _build(_make_untracked_store(tmp_path / "u"), tmp_path / "u").layout
    assert _is_hidden(untracked, "dv-min-track-length")
    tracked = _build(_make_tracked_store(tmp_path / "t"), tmp_path / "t").layout
    assert not _is_hidden(tracked, "dv-min-track-length")


@pytest.mark.unit
@needs_dash
def test_confidence_control_hidden_when_column_all_null(tmp_path):
    no_conf = _build(_make_tracked_store(tmp_path / "a", with_predictions=False), tmp_path / "a").layout
    assert _is_hidden(no_conf, "dv-conf-filter")
    with_conf = _build(_make_tracked_store(tmp_path / "b"), tmp_path / "b").layout
    assert not _is_hidden(with_conf, "dv-conf-filter")


@pytest.mark.unit
@needs_dash
def test_hidden_confidence_control_is_never_applied(tmp_path):
    """A restored confidence window on an all-NULL column must not empty the views."""
    layout = _build(_make_tracked_store(tmp_path, with_predictions=False), tmp_path).layout
    assert _kpi_objects(layout, conf=[0.9, 1.0]) == 10


@pytest.mark.unit
@needs_dash
def test_outlier_controls_shown_for_2d_area_column(tmp_path):
    layout = _build(_make_2d_store(tmp_path), tmp_path).layout
    assert not _is_hidden(layout, "dv-outlier-direction")
    assert not _is_hidden(layout, "dv-outlier-factor")
    # The field label (the Stack's first child) names the size the factor applies to.
    label = _path_to(layout, "dv-outlier-factor")[-2].children[0].children
    assert "median area" in label
    assert _kpi_objects(layout) == 5
    assert _kpi_objects(layout, outlier_direction="above", qc_mode="show_only") == 1


@pytest.mark.unit
@needs_dash
def test_reset_filters_restores_qc_defaults(tmp_path):
    _build(_make_tracked_store(tmp_path), tmp_path)
    out = _callback_by_input("dv-reset-filters")(1)
    # The QC block, then the object selection and the filter rows (restore + both predicate lists).
    assert tuple(out[5:10]) == (2.5, "off", 1, "off", "exclude")
    assert tuple(out[10:]) == (None, [], [], [])


@pytest.mark.unit
@needs_dash
def test_load_versionless_preset_resets_qc_and_shows_notice(tmp_path):
    _build(_make_tracked_store(tmp_path), tmp_path)
    save_preset(
        tmp_path,
        "old",
        {"layout": [], "filters": {"outlier_factor": 3.0, "outlier_direction": "above", "qc_mode": "show_only"}},
    )
    save_preset(tmp_path, "new", {"layout": [], "filters": {"qc_mode": "show_only"}, "filters_version": 2})
    load = _callback_by_input("dv-preset-load")
    # Load also reads the current primary and compare classifier runs.
    old = load(1, "old", None, None)
    # Scalars follow _LOAD_ORDER: ..., outlier_factor, outlier_direction, min_track_length, qc_edge, qc_mode.
    assert tuple(old[14:19]) == (2.5, "off", 1, "off", "exclude")
    # The last two outputs are the dv-preset-notice text and its hide flag.
    assert "QC" in old[-2]
    assert old[-1] is False
    new = load(1, "new", None, None)
    assert new[18] == "show_only"
    assert new[-2] == ""
    assert new[-1] is True


@pytest.mark.unit
@needs_dash
def test_export_outliers_needs_the_rule_on(tmp_path):
    _build(_make_2d_store(tmp_path), tmp_path)
    export = _callback_by_input("dv-export-outliers-btn")
    state = FilterState(scenes=("S0",)).to_store()
    assert export(1, state, 2.5, "off", 1)[0].startswith("Nothing to export")
    status = export(1, state, 2.5, "above", 1)[0]
    assert status.startswith("Wrote ")
    written = pd.read_csv(status.removeprefix("Wrote ").strip())
    assert list(written["object_id"]) == [4]
