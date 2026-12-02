"""The KPI strip (P1-11): per-mode cards over the filter state, its settings, the honest interval, table counts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_state import FilterState
from tests.test_ui.test_dashboard_app import _make_store, _registered_callback
from tests.test_ui.test_dashboard_filter_semantics import kpi_value

_HAS_DASH = all(
    importlib.util.find_spec(m) is not None
    for m in ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
)
_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C0"


def _plate_store(root: Path, n_scenes: int = 5) -> TrackDataStore:
    """An untracked single-timepoint plate: ``n_scenes`` scenes of 2-4 classified objects."""
    rows, preds = [], []
    for s in range(n_scenes):
        for k in range(2 + s % 3):
            rows.append({"scene_id": f"S{s}", "timepoint": 0, "object_id": k + 1, VOL: 100.0 + 10 * s + k})
            preds.append(
                {"scene_id": f"S{s}", "timepoint": 0, "object_id": k + 1, "predicted_class": "G1" if k else "M"}
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    (root / "classifier_predictions" / "m1").mkdir(parents=True)
    pd.DataFrame(preds).to_csv(root / "classifier_predictions" / "m1" / "predictions.csv", index=False)
    return TrackDataStore(discover_sources(root))


def _build(store, root: Path, mode: str = ""):
    from bfs2.ui.dashboard.app import build_dash_app

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s", mode=mode))


def _keys(node) -> list[str]:
    """The KPI card keys in the strip's children, in order."""
    if isinstance(node, (list, tuple)):
        return [k for n in node for k in _keys(n)]
    cid = getattr(node, "id", None)
    if isinstance(cid, dict) and cid.get("type") == "dv-kpi-card":
        return [cid["key"]]
    children = getattr(node, "children", None)
    return [] if children is None or isinstance(children, str) else _keys(children)


def _texts(node) -> list[str]:
    if isinstance(node, (list, tuple)):
        return [t for n in node for t in _texts(n)]
    if isinstance(node, str):
        return [node]
    children = getattr(node, "children", None)
    return [] if children is None else _texts(children)


def _interval_csv(root: Path, value: str) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"Parameter": "frame_interval_min", "Value": value, "Stage": "load", "Description": "interval"}]
    ).to_csv(root / "configs" / "processing_parameters.csv", index=False)


# ---------------------------------------------------------------- pure helpers
@pytest.mark.unit
def test_kpi_interval_min_never_turns_the_unrecorded_fallback_into_a_cadence():
    from bfs2.ui.dashboard.kpi_row import kpi_interval_min

    assert kpi_interval_min(None, 1.0) is None  # the rail's placeholder, nothing recorded
    assert kpi_interval_min(None, None) is None
    assert kpi_interval_min(None, "abc") is None
    assert kpi_interval_min(None, 0) is None
    assert kpi_interval_min(None, 5) == 5.0  # typed by the user
    assert kpi_interval_min(5.0, 5.0) == 5.0
    assert kpi_interval_min(5.0, None) == 5.0
    assert kpi_interval_min(5.0, 1.0) == 1.0  # a recorded project lets the user pick 1 min


@pytest.mark.unit
def test_read_recorded_interval_min_returns_none_for_blank_or_bad_values(tmp_path):
    from bfs2.ui.dashboard.kpi_row import read_recorded_interval_min

    assert read_recorded_interval_min(None) is None
    assert read_recorded_interval_min(str(tmp_path)) is None  # no CSV
    for raw, expected in (("", None), ("abc", None), ("-2", None), ("0", None), ("5", 5.0), ("2.5", 2.5)):
        _interval_csv(tmp_path, raw)
        assert read_recorded_interval_min(str(tmp_path)) == expected, raw


@pytest.mark.unit
def test_interval_text_and_scope_caption():
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.ui.dashboard.kpi_row import interval_text, kpi_scope_text

    assert interval_text(None) == "Δt not recorded"
    assert interval_text(5.0) == "Δt 5 min/frame"
    assert kpi_scope_text("Plate", FilterSpec(), 25) == "Plate KPIs · all 25 scenes"
    assert kpi_scope_text("Single", FilterSpec(), 1) == "Single KPIs · 1 scene"
    assert kpi_scope_text("Tracking", FilterSpec(scene="S0"), 3) == "Tracking KPIs · scene S0"
    assert kpi_scope_text("Plate", FilterSpec(scenes=("S0", "S1"), datasets=("a",)), 9) == (
        "Plate KPIs · 2 of 9 scenes · 1 project"
    )


@pytest.mark.unit
def test_cards_for_mode_keeps_the_mode_order_and_defaults_to_all():
    from bfs2.analytics.viewer_kpis import MODE_KPI_KEYS
    from bfs2.ui.dashboard.kpi_row import cards_for_mode

    assert cards_for_mode("plate") == list(MODE_KPI_KEYS["plate"])
    assert cards_for_mode("plate", {"plate": ["z_prime", "objects"]}) == ["objects", "z_prime"]
    assert cards_for_mode("plate", {"tracking": ["objects"]}) == list(MODE_KPI_KEYS["plate"])
    assert cards_for_mode("plate", {"plate": []}) == []
    assert "tracks" not in cards_for_mode("plate") and "tracks" in cards_for_mode("tracking")
    assert cards_for_mode("nope") == []


@pytest.mark.unit
def test_kpi_settings_payload_round_trips_through_kpi_settings():
    from bfs2.analytics.viewer_kpis import AUTO_NEG_P99, MODE_KPI_KEYS
    from bfs2.ui.dashboard.kpi_row import SCENE_CONTROL, kpi_settings_from_store, kpi_settings_payload

    every = list(MODE_KPI_KEYS["plate"])
    assert kpi_settings_payload({}, "plate", every)["cards"] == {}  # all cards = the default, not stored
    payload = kpi_settings_payload(
        {"cards": {"single": ["objects"]}},
        "plate",
        ["objects", "positive_pct"],
        marker=VOL,
        threshold="",
        auto_threshold=True,
        above="below",
        control_col=SCENE_CONTROL,
        negative=["S0", "S1"],
        positive=["S4"],
        z_metric="positive_pct",
        focus_class="",
    )
    assert payload["cards"] == {"single": ["objects"], "plate": ["objects", "positive_pct"]}
    settings, cards = kpi_settings_from_store(json.loads(json.dumps(payload)))
    assert cards == payload["cards"]
    assert settings.marker == VOL and settings.threshold == AUTO_NEG_P99 and settings.above is False
    assert settings.controls is not None and settings.controls.column is None
    assert settings.controls.negative == ("S0", "S1") and settings.controls.positive == ("S4",)
    assert settings.z_metric == "positive_pct" and settings.focus_class is None
    numeric = kpi_settings_payload({}, "single", None, marker=VOL, threshold=12.5, z_metric="bogus")
    assert numeric["settings"]["threshold"] == 12.5 and numeric["settings"]["z_metric"] == "median_y"
    assert numeric["settings"]["controls"] is None


@pytest.mark.unit
def test_kpi_settings_from_store_falls_back_on_bad_values():
    from bfs2.ui.dashboard.kpi_row import kpi_settings_from_store

    settings, cards = kpi_settings_from_store({"settings": {"threshold": "nan-ish"}, "cards": {"plate": "objects"}})
    assert settings.threshold is None and cards == {}
    assert kpi_settings_from_store(None)[1] == {}


@pytest.mark.unit
def test_table_rows_text_names_the_cap():
    from bfs2.ui.dashboard.table_panel import table_rows_text

    assert table_rows_text(338, 338) == "338 objects"
    assert table_rows_text(1, 1) == "1 object"
    assert table_rows_text(500, 4962) == "first 500 of 4,962 objects"
    assert table_rows_text(0, 0) == "0 objects"


@pytest.mark.unit
@_dash
def test_kpi_card_and_strip_render_tones_tooltips_and_the_interval_badge():
    from bfs2.analytics.viewer_kpis import KpiCard
    from bfs2.ui.dashboard.kpi_row import kpi_card, kpi_strip

    plain = kpi_card(KpiCard("objects", "Objects", "289", sub="of 338 · 49 hidden by QC"))
    assert plain.id == {"type": "dv-kpi-card", "key": "objects"}
    warn = kpi_card(KpiCard("objects_per_group", "Objects / scene", "392.6", tone="warn", tooltip="CV"))
    assert warn.label == "CV" and "yellow" in warn.children.style["borderLeft"]
    strip = kpi_strip([KpiCard("objects", "Objects", "4")], "Tracking KPIs · scene S0", "Δt not recorded")
    assert "Δt not recorded" in _texts(strip) and _keys(strip) == ["objects"]
    assert "Δt" not in " ".join(_texts(kpi_strip([], "Plate KPIs · all 5 scenes")))


# ---------------------------------------------------------------- callbacks on a built app
@pytest.mark.unit
@_dash
def test_plate_kpis_show_plate_cards_and_no_tracking_cards(tmp_path):
    store = _plate_store(tmp_path)
    _build(store, tmp_path)
    kpis = _registered_callback("dv-kpis.children")
    strip = kpis(FilterState().to_store(), [VOL], 0, {"mode": "plate"}, {}, None)
    keys = _keys(strip)
    assert keys[0] == "objects" and "groups" in keys and "objects_per_group" in keys
    assert not {"tracks", "divisions", "mean_track_length", "timepoints"} & set(keys)
    n_objects = sum(2 + s % 3 for s in range(5))
    assert kpi_value(strip, "objects") == f"{n_objects:,}"
    assert kpi_value(strip, "groups") == "5"
    texts = " ".join(_texts(strip))
    assert "Plate KPIs · all 5 scenes" in texts and "Δt" not in texts
    # A class filter: the Objects sub-line says how many the filters hide.
    narrowed = kpis(FilterState(classes=("M",)).to_store(), [VOL], 0, {"mode": "plate"}, {}, None)
    assert kpi_value(narrowed, "objects") == "5"
    assert f"of {n_objects} · {n_objects - 5} hidden by filters" in " ".join(_texts(narrowed))


@pytest.mark.unit
@_dash
def test_plate_kpis_respect_the_chosen_cards(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    kpis = _registered_callback("dv-kpis.children")
    strip = kpis(FilterState().to_store(), [VOL], 0, {"mode": "plate"}, {"cards": {"plate": ["objects", "groups"]}}, 1)
    assert _keys(strip) == ["objects", "groups"]


@pytest.mark.unit
@_dash
def test_tracking_kpis_say_the_interval_is_not_recorded_until_one_is(tmp_path):
    _build(_make_store(tmp_path), tmp_path)
    kpis = _registered_callback("dv-kpis.children")
    state = FilterState(scenes=("S0",)).to_store()
    strip = kpis(state, ["volume"], 0, {"mode": "tracking"}, {}, 1.0)
    assert _keys(strip)[:2] == ["objects", "tracks"] and kpi_value(strip, "tracks") == "2"
    assert "Δt not recorded" in _texts(strip)
    assert kpi_value(strip, "mean_track_length") == "2 frames"  # per frame, no fabricated minutes
    typed = kpis(state, ["volume"], 0, {"mode": "tracking"}, {}, 5)
    assert "Δt 5 min/frame" in _texts(typed)
    assert kpi_value(typed, "mean_track_length") == "5.0 min"


@pytest.mark.unit
@_dash
def test_kpi_strip_is_the_top_row_with_its_settings_and_the_recorded_interval(tmp_path):
    from tests.test_ui.test_dashboard_app import _find_component

    _interval_csv(tmp_path, "5")
    app = _build(_make_store(tmp_path), tmp_path, mode="tracking")
    assert _find_component(app.layout, "dv-kpi-settings").data == {}
    assert [o["value"] for o in _find_component(app.layout, "dv-kpi-cards").data][:2] == ["objects", "tracks"]
    kpis = _registered_callback("dv-kpis.children")
    strip = kpis(FilterState(scenes=("S0",)).to_store(), ["volume"], 0, None, None, 5.0)
    assert "Δt 5 min/frame" in _texts(strip)


@pytest.mark.unit
@_dash
def test_kpi_settings_collector_saves_and_skips_unchanged(tmp_path):
    from dash import no_update

    from bfs2.analytics.presets import load_viewer_settings

    _build(_plate_store(tmp_path), tmp_path)
    collect = _registered_callback("dv-kpi-settings.data")
    args = {
        "cards": ["objects", "groups"],
        "marker": VOL,
        "threshold": 120,
        "auto": False,
        "above": "above",
        "control_col": "__scenes__",
        "negative": ["S0"],
        "positive": ["S4"],
        "z_metric": "positive_pct",
        "focus": None,
        "mode_data": {"mode": "plate"},
    }
    payload = collect(current={}, **args)
    assert payload["cards"] == {"plate": ["objects", "groups"]}
    assert load_viewer_settings(tmp_path)["kpi"] == payload
    assert collect(current=payload, **args) is no_update


@pytest.mark.unit
@_dash
def test_kpi_chooser_follows_the_mode_and_the_control_column(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    cards = _registered_callback("dv-kpi-cards.data")
    options, value, style = cards({"mode": "single", "visible": {"kpi_settings": False}}, {})
    assert [o["value"] for o in options] == value and "low_confidence" in value
    assert style == {"display": "none"}
    controls = _registered_callback("dv-kpi-neg.data")
    neg_opts, _pos_opts, neg, pos = controls("predicted_class", ["M", "S3"], ["G1"])
    assert {o["value"] for o in neg_opts} == {"G1", "M"} and neg == ["M"] and pos == ["G1"]
    scene_opts, _, kept, _ = controls("__scenes__", ["S3"], [])
    assert [o["value"] for o in scene_opts] == [f"S{i}" for i in range(5)] and kept == ["S3"]


@pytest.mark.unit
@_dash
def test_table_panel_says_first_n_of_the_exact_total(tmp_path, monkeypatch):
    from bfs2.ui.dashboard import table_panel

    _build(_plate_store(tmp_path, n_scenes=8), tmp_path)
    monkeypatch.setattr(table_panel, "DEFAULT_MAX_OBJECTS", 5)
    render = _registered_callback('"type":"dv-panel-table"', ".rowData")
    panel_in = {"kind": "table", "filter": FilterState().to_store(), "y": [VOL], "store_rev": 0}
    _cols, rows, _key, count = render(panel_in=panel_in, _table_id=None, rendered=None)
    total = sum(2 + s % 3 for s in range(8))
    assert len(rows) == 5 and count == f"first 5 of {total} objects"


# ---------------------------------------------------------------- a saved view's KPI settings
SAVED_KPI = {
    "cards": {"plate": ["objects", "groups"], "single": ["objects"]},
    "settings": {
        "marker": VOL,
        "threshold": 120.0,
        "above": False,
        "controls": {"negative": ["S0", "S9"], "positive": ["S4"], "column": None},
        "z_metric": "positive_pct",
        "focus_class": "M",
    },
}


@pytest.mark.unit
def test_kpi_restore_values_show_a_saved_payload_and_drop_what_the_project_lacks():
    from bfs2.analytics.viewer_kpis import MODE_KPI_KEYS
    from bfs2.ui.dashboard.kpi_row import KPI_CONTROLS, kpi_restore_values, kpi_settings_payload

    scenes = [f"S{i}" for i in range(5)]
    values, payload = kpi_restore_values(
        SAVED_KPI,
        "plate",
        numeric=[VOL],
        categorical=["predicted_class"],
        options_for=lambda col: scenes,
        classes=["G1", "M"],
    )
    assert len(values) == len(KPI_CONTROLS)
    assert values == [
        ["objects", "groups"],
        VOL,
        120.0,
        False,
        "below",
        "__scenes__",
        ["S0"],
        ["S4"],
        "positive_pct",
        "M",
    ]
    # The payload is what the settings collector makes of those values, so it writes nothing next.
    cards, marker, threshold, auto, above, column, negative, positive, z_metric, focus = values
    again = kpi_settings_payload(
        payload,
        "plate",
        cards,
        marker=marker,
        threshold=threshold,
        auto_threshold=auto,
        above=above,
        control_col=column,
        negative=negative,
        positive=positive,
        z_metric=z_metric,
        focus_class=focus,
    )
    assert again == payload and payload["cards"]["single"] == ["objects"]  # other modes' choices kept
    other = {**SAVED_KPI, "settings": {**SAVED_KPI["settings"], "marker": "gone", "focus_class": "X"}}
    other["settings"]["controls"] = {"negative": ["a"], "positive": [], "column": "Metadata_Gone"}
    values, _ = kpi_restore_values(
        other, "plate", numeric=[VOL], categorical=[], options_for=lambda col: scenes, classes=[]
    )
    assert values[1] is None and values[5] == "__scenes__" and values[6] == [] and values[9] is None
    auto, _ = kpi_restore_values(
        {"settings": {"threshold": "auto_neg_p99"}},
        "plate",
        numeric=[],
        categorical=[],
        options_for=lambda c: [],
        classes=[],
    )
    assert auto[2] == "" and auto[3] is True
    assert auto[0] == list(MODE_KPI_KEYS["plate"])  # no choice saved for the mode: every card


def _kpi_restore():
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if "dv-kpi-marker.value@" in k and "dv-kpi-settings.data@" in k)
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _triggered(fn, prop_id: str, *args):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": None}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@pytest.mark.unit
@_dash
def test_a_loaded_preset_restores_the_kpi_settings_and_saves_them(tmp_path):
    """Regression: a preset never carried the KPI strip's settings, so loading one left the cards, the
    marker and the controls as they were."""
    from bfs2.analytics.presets import load_viewer_settings, save_preset

    _build(_plate_store(tmp_path), tmp_path)
    save_preset(tmp_path, "assay", {"filters": {}, "kpi": SAVED_KPI})
    save_preset(tmp_path, "plain", {"filters": {}})
    restore = _kpi_restore()
    out = _triggered(restore, "dv-preset-load.n_clicks", 1, None, {}, "assay", {"mode": "plate"})
    assert out[0] == ["objects", "groups"] and out[1] == VOL and out[6] == ["S0"] and out[9] == "M"
    assert out[-1]["settings"]["marker"] == VOL and load_viewer_settings(tmp_path)["kpi"] == out[-1]
    untouched = _triggered(restore, "dv-preset-load.n_clicks", 2, None, {}, "plain", {"mode": "plate"})
    assert all(v is _no_update() for v in untouched)


@pytest.mark.unit
@_dash
def test_the_kpi_settings_follow_a_view_the_assistant_applies_and_the_launch_default(tmp_path):
    from bfs2.analytics.presets import save_preset

    _build(_plate_store(tmp_path), tmp_path)
    restore = _kpi_restore()
    applied = {"seq": 4, "config": {"filters": {}, "kpi": SAVED_KPI}}
    out = _triggered(restore, "dv-assistant-applied.data", None, None, applied, None, {"mode": "plate"})
    assert out[1] == VOL and out[4] == "below"
    save_preset(tmp_path, "__default__:plate", {"filters": {}, "kpi": SAVED_KPI})
    boot = _triggered(restore, "dv-bootstrap.n_intervals", None, 1, {}, None, None)
    assert boot[0] == ["objects", "groups"] and boot[8] == "positive_pct"


def _no_update():
    from dash import no_update

    return no_update
