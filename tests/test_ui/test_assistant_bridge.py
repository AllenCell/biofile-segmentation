"""The viewer side of the assistant bridge (P4-06) and the IPC files it shares with the assistant.

The Data Viewer publishes its view to ``view_state.json`` and applies the assistant's
``view_command.json`` through one callback (``bfs2/ui/dashboard/assistant_bridge.py``); the files and
their seq/ack rules live in ``bfs2/visualization/ipc.py``.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

from bfs2.ui.dashboard import assistant_bridge as B
from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID, DashboardConfig
from bfs2.visualization import ipc

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS),
    reason="dash/dmc/ag-grid not installed (analytics extra)",
)
SESSION = "s"


def _beat(root: Path, session: str, *, age: float = 0.0, port: int | None = None) -> None:
    folder = root / ".napari_ipc" / session
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"pid": 1, "last_seen": time.time() - age, **({"port": port} if port else {})}
    (folder / "dashboard_heartbeat.json").write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------------------- ipc
@pytest.mark.unit
def test_live_dashboards_lists_fresh_heartbeats_newest_first(tmp_path):
    _beat(tmp_path, "old", age=3.0, port=8100)
    _beat(tmp_path, "new", age=0.5)
    _beat(tmp_path, "dead", age=60.0)
    (tmp_path / ".napari_ipc" / "broken").mkdir()
    (tmp_path / ".napari_ipc" / "broken" / "dashboard_heartbeat.json").write_text("{", encoding="utf-8")
    live = ipc.live_dashboards(tmp_path)
    assert [s.session_id for s in live] == ["new", "old"]
    assert live[1].port == 8100 and live[0].port is None


@pytest.mark.unit
def test_live_dashboards_and_readers_create_nothing(tmp_path):
    assert ipc.live_dashboards(tmp_path) == []
    assert ipc.read_view_state(tmp_path, "x") is None
    assert ipc.read_view_command(tmp_path, "x") is None
    assert ipc.read_view_ack(tmp_path, "x") is None
    assert ipc.read_view_schema(tmp_path, "x") is None
    assert not (tmp_path / ".napari_ipc").exists()


@pytest.mark.unit
def test_view_state_and_schema_round_trip_with_a_timestamp(tmp_path):
    assert ipc.write_view_state(tmp_path, SESSION, {"config": {"filters": {"scene": "S1"}}, "updated": 5.0})
    assert ipc.write_view_schema(tmp_path, SESSION, {"columns": ["a"]})
    state = ipc.read_view_state(tmp_path, SESSION)
    assert state["config"] == {"filters": {"scene": "S1"}} and state["updated"] == 5.0 and state["ts"] > 0
    assert ipc.read_view_schema(tmp_path, SESSION)["columns"] == ["a"]


@pytest.mark.unit
def test_a_failed_state_write_is_reported_not_raised(tmp_path):
    (tmp_path / ".napari_ipc").write_text("a file where the folder should be", encoding="utf-8")
    assert ipc.write_view_state(tmp_path, SESSION, {"config": {}}) is False
    assert ipc.write_view_ack(tmp_path, SESSION, 1, status="applied") is False


@pytest.mark.unit
def test_view_commands_carry_a_monotonic_seq_and_refuse_unknown_actions(tmp_path):
    first = ipc.write_view_command(tmp_path, SESSION, action="set_filters", config={"filters": {"x": "a"}})
    second = ipc.write_view_command(tmp_path, SESSION, action="select_objects", tracks=[3, "4"], preset="Claude: v")
    assert second == first + 1
    command = ipc.read_view_command(tmp_path, SESSION)
    assert command["action"] == "select_objects" and command["tracks"] == [3, 4] and command["preset"] == "Claude: v"
    with pytest.raises(ValueError, match="Unknown view action"):
        ipc.write_view_command(tmp_path, SESSION, action="delete_everything")
    assert ipc.read_view_command(tmp_path, SESSION)["seq"] == second


@pytest.mark.unit
def test_wait_for_view_ack_returns_once_the_viewer_acknowledges(tmp_path):
    seq = ipc.write_view_command(tmp_path, SESSION, action="set_filters", config={})
    timer = threading.Timer(0.2, lambda: ipc.write_view_ack(tmp_path, SESSION, seq, status="applied", detail="ok"))
    timer.start()
    ack = ipc.wait_for_view_ack(tmp_path, SESSION, seq, timeout=5.0, poll_secs=0.02)
    timer.join()
    assert ack["seq"] == seq and ack["status"] == "applied"


@pytest.mark.unit
def test_wait_for_view_ack_ignores_an_older_ack_and_times_out(tmp_path):
    ipc.write_view_ack(tmp_path, SESSION, 1, status="applied")
    started = time.monotonic()
    assert ipc.wait_for_view_ack(tmp_path, SESSION, 2, timeout=0.2, poll_secs=0.02) is None
    assert time.monotonic() - started >= 0.2


# ---------------------------------------------------------------------------------------- pure bridge helpers
@pytest.mark.unit
def test_bridge_is_enabled_only_with_a_project_and_a_session():
    assert B.bridge_enabled(DashboardConfig(project_root="p", session_id="s"))
    assert not B.bridge_enabled(DashboardConfig(project_root="p"))
    assert not B.bridge_enabled(DashboardConfig(session_id="s"))


@pytest.mark.unit
def test_view_digest_ignores_key_order_and_follows_the_view():
    a = {"filters": {"scene": "S0", "x": "t"}, "layout": []}
    b = {"layout": [], "filters": {"x": "t", "scene": "S0"}}
    assert B.view_digest(a) == B.view_digest(b)
    assert B.view_digest(a) != B.view_digest({**a, "filters": {"scene": "S1", "x": "t"}})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("command", "last_seq", "ack", "age", "due"),
    [
        ({"seq": 2, "action": "set_filters"}, 1, None, 1.0, True),
        ({"seq": 2, "action": "set_filters"}, 2, None, 1.0, False),  # this tab took it
        ({"seq": 2, "action": "set_filters"}, 1, {"seq": 2}, 1.0, False),  # another tab applied it
        ({"seq": 2, "action": "set_filters"}, 1, {"seq": 1}, 1.0, True),
        ({"seq": 2, "action": "set_filters"}, 1, None, 31.0, False),  # older than the TTL
        ({"seq": 2, "action": "rm_rf"}, 1, None, 1.0, False),
        ({"seq": "x", "action": "set_filters"}, 1, None, 1.0, False),
        (None, 0, None, 1.0, False),
    ],
)
def test_command_is_due(command, last_seq, ack, age, due):
    now = 1000.0
    if isinstance(command, dict):
        command = {**command, "ts": now - age}
    assert B.command_is_due(command, last_seq=last_seq, ack=ack, now=now, ttl=ipc.VIEW_COMMAND_TTL_S) is due


@pytest.mark.unit
@pytest.mark.parametrize(("command", "seq"), [({"seq": 4}, 4), ({"seq": "x"}, 0), ({}, 0), (None, 0), ([1], 0)])
def test_command_seq_reads_a_malformed_command_as_none(command, seq):
    assert B.command_seq(command) == seq


# ---------------------------------------------------------------------------------------- with a store
@pytest.fixture
def vctx(tmp_path):
    from tests.test_ui.test_dashboard_split import _context

    return _context(tmp_path)


@needs_dash
@pytest.mark.unit
def test_viewer_schema_lists_what_the_controls_offer(vctx):
    schema = B.viewer_schema(vctx)
    assert schema["columns"] == vctx.all_cols and schema["numeric"] == vctx.numeric_cols
    assert schema["scenes"] == ["S0"] and schema["classes"] == ["G1", "M", "S"]
    assert "box" in schema["chart_types"] and {"table", "lineage"} <= set(schema["panel_types"])
    assert schema["timepoints"] == [0, 1] and schema["tracked"] and schema["has_predictions"]
    json.dumps(schema)


def _outputs(vctx, command, **kw):
    from bfs2.ui.dashboard.view_config import _LOAD_ORDER

    args = {
        "current_classifier": vctx.active_primary,
        "current_compare": [],
        "panels": vctx.default_panels,
        "grid_layout": [],
        "rail": {"type": "scatter", "x": "timepoint", "y": ["gpu_volume_um3_C0"], "color_by": None, "scene": "S0"},
    }
    args.update(kw)
    out = B.command_outputs(vctx, command, **args)
    assert len(out) == len(_LOAD_ORDER) + 8
    # (pending category values, the filter rows' restore list, panels, layout, notice, hide);
    # the rows' two published predicate lists (out[-6:-4]) follow the restore list.
    return dict(zip(_LOAD_ORDER, out, strict=False)), (out[-8], out[-7], *out[-4:])


@needs_dash
@pytest.mark.unit
def test_set_filters_changes_only_the_named_controls(vctx):
    from dash import no_update

    values, (cat, numeric, panels, layout, notice, hide) = _outputs(
        vctx, {"seq": 1, "action": "set_filters", "config": {"filters": {"class_filter": ["M"]}}}
    )
    assert values["class_filter"] == ["M"]
    assert all(v is no_update for k, v in values.items() if k != "class_filter")
    assert numeric is no_update and panels is no_update and layout is no_update
    assert notice is no_update and hide is no_update  # a partial change leaves a shown notice alone


@needs_dash
@pytest.mark.unit
def test_a_chart_change_makes_the_main_chart_follow_the_rail(vctx):
    overridden = [{**vctx.default_panels[0], "x": "gpu_int_mean_C0", "type": "scatter"}, vctx.default_panels[1]]
    values, (_c, _n, panels, _l, _t, _h) = _outputs(
        vctx,
        {"seq": 1, "action": "set_filters", "config": {"filters": {"chart_type": "histogram"}}},
        panels=overridden,
    )
    assert values["chart_type"] == "histogram"
    main = next(p for p in panels if p["id"] == PRIMARY_CHART_PANEL_ID)
    assert main["type"] == "chart" and main["x"] is None


@needs_dash
@pytest.mark.unit
def test_a_chart_change_pins_nothing_on_a_main_chart_that_follows_the_rail(vctx):
    """Regression: re-pinning like "Follow rail" held the main chart on x=predicted_class while the rail
    X was about to move, so the main chart stopped following the rail (seen live on the plate)."""
    from dash import no_update

    values, (_c, _n, panels, layout, _t, _h) = _outputs(
        vctx, {"seq": 1, "action": "set_filters", "config": {"filters": {"chart_type": "box"}}}
    )
    assert values["chart_type"] == "box"
    assert panels is no_update and layout is no_update


@pytest.mark.unit
def test_clear_main_chart_overrides_unsets_only_the_main_charts_axes():
    panels = [
        {
            "id": PRIMARY_CHART_PANEL_ID,
            "type": "scatter",
            "x": "a",
            "y": ["b"],
            "color_by": None,
            "x_bin": {"mode": "n"},
        },
        {"id": "panel-3", "type": "box", "x": "c"},
    ]
    cleared = B.clear_main_chart_overrides(panels)
    assert cleared[0] == {
        "id": PRIMARY_CHART_PANEL_ID,
        "type": "chart",
        "x": None,
        "y": None,
        "color_by": None,
        "x_bin": {"mode": "n"},
    }
    assert cleared[1] == panels[1] and panels[0]["x"] == "a"  # other panels and the input untouched
    assert B.clear_main_chart_overrides([{"id": PRIMARY_CHART_PANEL_ID, "type": "chart"}]) is None
    assert B.clear_main_chart_overrides([{"id": "panel-3", "type": "box", "x": "c"}]) is None


@needs_dash
@pytest.mark.unit
def test_apply_view_keeps_the_configs_own_overrides(vctx):
    config = {
        "filters_version": 2,
        "filters": {"chart_type": "box"},
        "layout": [
            {"i": PRIMARY_CHART_PANEL_ID, "type": "scatter", "x": 0, "y": 0, "w": 12, "h": 12, "cfg_x": "timepoint"}
        ],
    }
    values, (_c, numeric, panels, layout, _t, hide) = _outputs(
        vctx, {"seq": 1, "action": "apply_view", "config": config}
    )
    assert values["chart_type"] == "box"
    main = next(p for p in panels if p["id"] == PRIMARY_CHART_PANEL_ID)
    assert main["type"] == "scatter" and main["x"] == "timepoint"  # a restored view keeps its overrides
    assert numeric == [] and hide is True  # a whole view clears leftover filter rows and the notice


@needs_dash
@pytest.mark.unit
def test_add_panel_appends_the_panels_and_leaves_the_geometry_to_the_grid(vctx):
    from dash import no_update

    command = {
        "seq": 7,
        "action": "add_panel",
        "config": {"filters": {"scene": "S0"}},
        "panels": [{"type": "box", "y": "gpu_volume_um3_C0", "x": "predicted_class"}, {"type": "table"}],
    }
    values, (_c, _n, panels, layout, _t, _h) = _outputs(vctx, command)
    assert values["scene"] == "S0"
    ids = [p["id"] for p in panels]
    assert ids[-2:] == ["panel-claude-7-1", "panel-claude-7-2"] and len(ids) == 4
    box = panels[-2]
    assert box["type"] == "box" and box["y"] == ["gpu_volume_um3_C0"] and box["x"] == "predicted_class"
    # Regression: writing the tiled geometry with the new panels raced the grid component, which
    # wrote the old geometry back; the poll tiles once the grid has mounted them (tile_due).
    assert layout is no_update


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pending", "mounted", "due"),
    [
        (True, ["panel-chart", "panel-3"], True),
        (True, ["panel-chart"], False),  # the grid has not mounted the new panel yet
        (None, ["panel-chart", "panel-3"], False),
    ],
)
def test_tile_due_waits_for_the_grid_to_mount_the_new_panels(pending, mounted, due):
    panels = [{"id": "panel-chart", "type": "chart"}, {"id": "panel-3", "type": "table"}]
    assert B.tile_due(pending, mounted, panels) is due


@needs_dash
@pytest.mark.unit
def test_add_panel_refuses_an_unknown_type(vctx):
    with pytest.raises(ValueError, match="Unknown panel type"):
        _outputs(vctx, {"seq": 1, "action": "add_panel", "panels": [{"type": "pie"}]})


@needs_dash
@pytest.mark.unit
def test_commands_follow_the_headers_view_mode(vctx):
    """The header's view mode adapts a command like a loaded preset, and gates added panels like the menu."""
    command = {"seq": 3, "action": "add_panel", "panels": [{"type": "line"}]}
    _values, (_c, _n, panels, _l, _t, _h) = _outputs(vctx, command)
    assert vctx.view_mode.mode == "tracking" and panels[-1]["type"] == "line"
    with pytest.raises(ValueError, match="plate view does not offer a line panel"):
        _outputs(vctx, command, mode="plate")
    # A whole view loaded in plate mode swaps the line chart the plate does not offer for its default.
    view = {"seq": 4, "action": "apply_view", "config": {"filters": {"chart_type": "line"}}}
    assert _outputs(vctx, view)[0]["chart_type"] == "line"
    assert _outputs(vctx, view, mode="plate")[0]["chart_type"] == "box"


@needs_dash
@pytest.mark.unit
def test_select_objects_sets_the_track_selection(vctx):
    values, _rest = _outputs(vctx, {"seq": 1, "action": "select_objects", "tracks": [100, "200"]})
    assert values["tracks"] == [100, 200]


# ---------------------------------------------------------------------------------------- the callbacks
def _registered(output_parts):
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in reversed(list(GLOBAL_CALLBACK_MAP)) if all(part in k for part in output_parts))
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__, GLOBAL_CALLBACK_MAP[key]


@pytest.fixture
def built(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from tests.test_ui.test_dashboard_split import _store

    app = build_dash_app(_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id=SESSION))
    sync, _ = _registered(["dv-assistant-published.data", "dv-assistant-command.data"])
    apply, spec = _registered(["dv-preset-select.data@", '"type":"dvfr-restore"}.data@'])
    return tmp_path, app, sync, apply, spec


def _n_outputs(spec) -> int:
    """How many outputs a registered callback has."""
    outputs = spec["output"]
    return len(outputs) if isinstance(outputs, list) else 1


PANELS = [{"id": "panel-chart", "type": "chart"}, {"id": "panel-lineage", "type": "lineage"}]


def _sync_args(*, seq=0, published=None, tile=None, mounted=("panel-chart", "panel-lineage")):
    """The poll's Input and its States before the preset controls: seq, digest, the tile flag, the
    grid's mounted ids, panels, geometry, the feature and category filter rows' predicates and the
    panel classifiers."""
    numeric = [{"column": "gpu_int_mean_C0", "lo": 1.0, "hi": 2.0, "mode": "value"}]
    return (7, seq, published, tile, list(mounted), PANELS, [], numeric, [], [], [])


def _controls(scene="S0"):
    from bfs2.ui.dashboard.view_config import PRESET_CONTROL_KEYS

    values = dict.fromkeys(PRESET_CONTROL_KEYS)
    values.update({"scene": scene, "chart_type": "scatter", "x": "timepoint", "y": ["gpu_volume_um3_C0"]})
    return [values[k] for k in PRESET_CONTROL_KEYS]


@needs_dash
@pytest.mark.unit
def test_the_bridge_writes_the_schema_at_launch(built):
    root, *_ = built
    schema = ipc.read_view_schema(root, SESSION)
    assert schema["scenes"] == ["S0"] and "gpu_volume_um3_C0" in schema["numeric"]


@needs_dash
@pytest.mark.unit
def test_sync_publishes_the_view_only_when_it_changed(built):
    from dash import no_update

    root, _app, sync, _apply, _spec = built
    digest, command, seq, split, tile = sync(*_sync_args(), *_controls())
    assert command is no_update and seq is no_update and split is no_update and tile is no_update
    state = ipc.read_view_state(root, SESSION)
    assert state["digest"] == digest and state["session_id"] == SESSION
    assert state["config"]["filters"]["scene"] == "S0"
    assert state["config"]["filters"]["numeric_filters"] == {"gpu_int_mean_C0": [1.0, 2.0]}
    assert [i["i"] for i in state["config"]["layout"]] == ["panel-chart", "panel-lineage"]
    assert sync(*_sync_args(published=digest), *_controls())[0] is no_update
    assert ipc.read_view_state(root, SESSION)["ts"] == state["ts"]  # nothing rewritten
    changed, *_rest = sync(*_sync_args(published=digest), *_controls(scene="S1"))
    assert changed != digest and ipc.read_view_state(root, SESSION)["config"]["filters"]["scene"] == "S1"


@needs_dash
@pytest.mark.unit
def test_sync_hands_a_due_command_over_once(built):
    from dash import no_update

    root, _app, sync, _apply, _spec = built
    seq = ipc.write_view_command(root, SESSION, action="set_filters", config={"filters": {"chart_type": "box"}})
    _p, command, new_seq, _split, _tile = sync(*_sync_args(), *_controls())
    assert command["seq"] == seq and command["action"] == "set_filters" and new_seq == seq
    _p, again, same, _split, _tile = sync(*_sync_args(seq=seq), *_controls())
    assert again is no_update and same is no_update


@needs_dash
@pytest.mark.unit
def test_sync_presses_even_split_once_the_added_panels_are_mounted(built):
    from dash import no_update

    _root, _app, sync, _apply, _spec = built
    *_head, split, tile = sync(*_sync_args(tile=True, mounted=["panel-chart"]), *_controls())
    assert split is no_update and tile is no_update  # still mounting: wait for the next tick
    *_head, split, tile = sync(*_sync_args(tile=True), *_controls())
    assert split == 7 and tile is None  # the tick's n_intervals presses Even split, once


@needs_dash
@pytest.mark.unit
def test_sync_ignores_a_malformed_command_file(built):
    from dash import no_update

    root, _app, sync, _apply, _spec = built
    bad = {"seq": "x", "action": "set_filters"}
    (root / ".napari_ipc" / SESSION / "view_command.json").write_text(json.dumps(bad), encoding="utf-8")
    _p, command, seq, _split, _tile = sync(*_sync_args(), *_controls())
    assert command is no_update and seq is no_update


@needs_dash
@pytest.mark.unit
def test_sync_skips_a_stale_command_but_moves_past_it(built):
    from dash import no_update

    root, _app, sync, _apply, _spec = built
    seq = ipc.write_view_command(root, SESSION, action="set_filters", config={})
    path = root / ".napari_ipc" / SESSION / "view_command.json"
    stale = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**stale, "ts": time.time() - 3600}), encoding="utf-8")
    _p, command, new_seq, _split, _tile = sync(*_sync_args(), *_controls())
    assert command is no_update and new_seq == seq


@needs_dash
@pytest.mark.unit
def test_apply_returns_every_output_and_acknowledges(built):
    from dash import no_update

    from bfs2.analytics.presets import save_preset

    root, _app, _sync, apply, spec = built
    save_preset(root, "Claude: boxes", {"filters": {"chart_type": "box"}})
    # A per-mode saved default is no entry of the Views list, as in the header's own refresh.
    save_preset(root, "__default__:plate", {"filters": {"chart_type": "bar"}})
    command = {
        "seq": 4,
        "action": "set_filters",
        "config": {"filters": {"chart_type": "box"}},
        "preset": "Claude: boxes",
        "ts": time.time(),
    }
    out = apply(command, None, [], None, [], "scatter", "timepoint", ["gpu_volume_um3_C0"], None, "S0")
    assert len(out) == _n_outputs(spec)
    assert "box" in out
    assert out[-6] == [{"label": "Claude: boxes", "value": "Claude: boxes"}] and out[-5] == "Claude: boxes"
    assert out[-4] is no_update  # only added panels are tiled afterwards
    assert out[-3:-1] == (no_update, no_update)  # the header's view mode is left alone
    assert out[-1] is no_update  # no fit or KPI settings for their restores
    ack = ipc.read_view_ack(root, SESSION)
    assert ack["seq"] == 4 and ack["status"] == "applied" and "set_filters" in ack["detail"]


@needs_dash
@pytest.mark.unit
def test_apply_reports_a_bad_command_as_failed(built):
    from dash import no_update

    root, _app, _sync, apply, _spec = built
    command = {"seq": 5, "action": "add_panel", "panels": [{"type": "pie"}], "ts": time.time()}
    out = apply(command, None, [], None, [], "scatter", "timepoint", [], None, "S0")
    assert all(v is no_update for v in out)
    ack = ipc.read_view_ack(root, SESSION)
    assert ack["seq"] == 5 and ack["status"] == "failed" and "pie" in ack["detail"]


@needs_dash
@pytest.mark.unit
def test_apply_outputs_match_what_view_config_outputs_returns(built, vctx):
    """view_config_outputs is owned elsewhere: a new output there must be added to the bridge's list too."""
    _root, _app, _sync, _apply, spec = built
    produced = B.command_outputs(
        vctx,
        {"seq": 1, "action": "set_filters", "config": {}},
        current_classifier=None,
        current_compare=None,
        panels=None,
        grid_layout=None,
        rail={},
    )
    # + the preset list, its value, the tile flag, the header's mode Select, the set_mode it waits on
    # and the applied settings the fit and KPI restores read
    assert _n_outputs(spec) == len(produced) + 6


@needs_dash
@pytest.mark.unit
def test_apply_flags_added_panels_for_tiling(built):
    root, _app, _sync, apply, _spec = built
    command = {"seq": 6, "action": "add_panel", "panels": [{"type": "table"}], "ts": time.time()}
    out = apply(command, None, [], PANELS, [], "scatter", "timepoint", [], None, "S0")
    assert out[-4] is True and ipc.read_view_ack(root, SESSION)["status"] == "applied"


@needs_dash
@pytest.mark.unit
def test_every_id_the_bridge_writes_is_in_the_layout(built):
    """An Output to an id another module renamed fails only at run time ("nonexistent object")."""
    from tests.test_ui.test_dashboard_split import _layout_ids, _norm_id

    _root, app, _sync, _apply, _spec = built
    ids = _layout_ids(app.layout, set())
    for parts in (["dv-assistant-published.data"], ["dv-preset-select.data@", '"type":"dvfr-restore"}.data@']):
        _fn, spec = _registered(parts)
        for output in spec["output"]:
            assert _norm_id(output.component_id) in ids, output


@needs_dash
@pytest.mark.unit
def test_a_viewer_without_a_session_publishes_nothing(tmp_path):
    from dash import no_update

    from bfs2.ui.dashboard.app import build_dash_app
    from tests.test_ui.test_dashboard_split import _store

    build_dash_app(_store(tmp_path), DashboardConfig(project_root=str(tmp_path)))
    sync, _ = _registered(["dv-assistant-published.data", "dv-assistant-command.data"])
    assert sync(*_sync_args(), *_controls()) == (no_update,) * 5
    assert not (tmp_path / ".napari_ipc").exists()
    vctx_cfg = DashboardConfig(project_root=str(tmp_path))
    poll = B.components(type("V", (), {"cfg": vctx_cfg})())[0]
    assert poll.id == B.POLL_ID and poll.disabled is True


# ---------------------------------------------------------------------------------------- view mode
@needs_dash
@pytest.mark.unit
def test_mode_command_target_resolves_auto_and_refuses_what_the_data_cannot_show(vctx):
    from dataclasses import replace

    assert B.mode_command_target({"mode": "plate"}, vctx.traits) == ("plate", "plate")
    assert B.mode_command_target({"mode": " Single "}, vctx.traits) == ("single", "single")
    assert B.mode_command_target({"mode": "auto"}, vctx.traits) == ("auto", "tracking")
    with pytest.raises(ValueError, match="Unknown view mode 'pie'"):
        B.mode_command_target({"mode": "pie"}, vctx.traits)
    untracked = replace(vctx.traits, tracked_scenes=0)
    with pytest.raises(ValueError, match="tracking view mode cannot show this data: no tracking results"):
        B.mode_command_target({"mode": "tracking"}, untracked)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("wait", "current", "ack", "age", "status"),
    [
        (None, "plate", None, 5.0, None),  # nothing waits
        ({"seq": 3, "mode": "plate"}, "plate", None, 0.2, None),  # shown, its default view may still land
        ({"seq": 3, "mode": "plate"}, "plate", None, B.MODE_SETTLE_S + 0.1, "applied"),
        ({"seq": 3, "mode": "plate"}, "plate", {"seq": 3}, 5.0, None),  # already acknowledged
        ({"seq": 3, "mode": "plate"}, "tracking", {"seq": 2}, 3.0, None),  # the header has not switched yet
        ({"seq": 3, "mode": "plate"}, "tracking", None, B.MODE_TIMEOUT_S + 1, "failed"),
        ({"seq": "x", "mode": "plate"}, "plate", None, 5.0, None),  # malformed
    ],
)
def test_mode_ack_due(wait, current, ack, age, status):
    now = 1000.0
    if isinstance(wait, dict):
        wait = {**wait, "ts": now - age}
    assert B.mode_ack_due(wait, current, ack, now) == status


@needs_dash
@pytest.mark.unit
def test_the_schema_lists_the_view_modes_the_data_can_fill(vctx):
    modes = B.viewer_schema(vctx)["view_modes"]
    assert modes == {"tracking": None, "timelapse": None, "plate": None, "single": None}


@needs_dash
@pytest.mark.unit
def test_sync_publishes_the_headers_view_mode_and_dims(built):
    root, _app, sync, _apply, _spec = built
    sync(*_sync_args(), *_controls(), None, {"mode": "plate", "dims": "2d"})
    config = ipc.read_view_state(root, SESSION)["config"]
    assert config["mode"] == "plate" and config["dims"] == "2d"


@needs_dash
@pytest.mark.unit
def test_set_mode_switches_the_header_and_is_acknowledged_once_the_mode_settled(built):
    from dash import no_update

    root, _app, sync, apply, spec = built
    command = {"seq": 9, "action": "set_mode", "mode": "plate", "ts": time.time()}
    out = apply(command, None, [], PANELS, [], "scatter", "timepoint", [], None, None)
    assert len(out) == _n_outputs(spec)
    assert all(v is no_update for v in (*out[:-3], out[-1])) and out[-3] == "plate"
    wait = out[-2]
    assert wait["seq"] == 9 and wait["mode"] == "plate"
    assert ipc.read_view_ack(root, SESSION) is None  # not until the header shows the mode
    sync(*_sync_args(), *_controls(), wait, {"mode": "plate", "dims": "3d"})
    assert ipc.read_view_ack(root, SESSION) is None  # its default view may still be landing
    settled = {**wait, "ts": time.time() - B.MODE_SETTLE_S - 0.1}
    sync(*_sync_args(), *_controls(), settled, {"mode": "plate", "dims": "3d"})
    ack = ipc.read_view_ack(root, SESSION)
    assert ack["seq"] == 9 and ack["status"] == "applied" and "plate" in ack["detail"]


@needs_dash
@pytest.mark.unit
def test_a_set_mode_the_viewer_cannot_show_fails_at_once(built):
    from dash import no_update

    root, _app, _sync, apply, _spec = built
    out = apply({"seq": 2, "action": "set_mode", "mode": "nope", "ts": time.time()}, *([None] * 10))
    assert all(v is no_update for v in out)
    assert ipc.read_view_ack(root, SESSION)["status"] == "failed"


@needs_dash
@pytest.mark.unit
def test_apply_reads_the_scene_from_the_filter_state(built, monkeypatch):
    """C5: "All scenes" in the rail is no scene for the panels the bridge adds, as for every view."""
    _root, _app, _sync, apply, _spec = built
    seen: list = []
    real = B.command_outputs

    def spy(vctx, command, **kw):
        seen.append(kw["rail"]["scene"])
        return real(vctx, command, **kw)

    monkeypatch.setattr(B, "command_outputs", spy)
    command = {"seq": 6, "action": "add_panel", "panels": [{"type": "table"}], "ts": time.time()}
    apply(command, None, [], PANELS, [], "scatter", "timepoint", [], None, {"scene": "__all__"})
    apply({**command, "seq": 7}, None, [], PANELS, [], "scatter", "timepoint", [], None, {"scene": "S0"})
    assert seen == [None, "S0"]


# ---------------------------------------------------------------------------------------- Ask Claude
def _kpi_card(label: str, value: str) -> dict:
    """A KPI card as the browser sends ``dv-kpis.children`` back: nested ``{"props": ...}`` dicts."""
    icon = {"props": {"icon": "tabler:circles", "width": 18}, "type": "DashIconify"}
    head = {"props": {"children": [icon, {"props": {"children": label}, "type": "Text"}]}, "type": "Group"}
    body = {"props": {"children": [head, {"props": {"children": value}, "type": "Text"}]}, "type": "Stack"}
    return {"props": {"children": body, "withBorder": True}, "type": "Card"}


@pytest.mark.unit
def test_kpi_lines_read_what_the_cards_show():
    assert B.kpi_lines([_kpi_card("Objects", "9,815"), _kpi_card("Median Y", "-")]) == [
        "Objects: 9,815",
        "Median Y: -",
    ]
    assert B.kpi_lines(None) == [] and B.kpi_lines(_kpi_card("Tracks", "3")) == ["Tracks: 3"]
    assert B.component_texts({"props": {"children": [1, True, " ", {"props": {}}]}}) == ["1"]


@needs_dash
@pytest.mark.unit
def test_kpi_lines_also_read_server_built_components():
    import dash_mantine_components as dmc

    card = dmc.Card(dmc.Stack([dmc.Text("Objects"), dmc.Text("12")]))
    assert B.kpi_lines([card]) == ["Objects: 12"]


@pytest.mark.unit
def test_narrowing_spec_drops_a_timepoint_window_over_the_whole_project():
    from bfs2.analytics.store_filters import FilterSpec

    full = FilterSpec(scene="S1", timepoint_range=(1.0, 1.0))
    assert B.narrowing_spec(full, 1, 1) == FilterSpec(scene="S1")
    part = FilterSpec(timepoint_range=(2.0, 5.0))
    assert B.narrowing_spec(part, 0, 10) is part
    assert B.narrowing_spec(FilterSpec(), 0, 10) == FilterSpec()
    assert B.narrowing_spec(full, None, "x") is full  # an unknown range: keep what the user set


@pytest.mark.unit
def test_build_ask_describes_the_view(tmp_path):
    from bfs2.analytics.store_filters import FilterSpec

    config = {
        "layout": [
            {"i": "panel-chart", "type": "chart", "cfg_x": "scene_key", "cfg_y": None},
            {"i": "panel-3", "type": "table", "cfg_color_by": "(none)"},
        ],
        "filters": {"chart_type": "box", "x": "timepoint", "y": ["vol"], "color_by": "(none)"},
        "mode": "plate",
    }
    figure = {"data": [{"type": "box", "y": [1, 2]}], "layout": {}}
    common = {"now": 5.0, "cfg": DashboardConfig(project_root=str(tmp_path), session_id="s"), "kpis": ["Objects: 4"]}
    ask = B.build_ask(
        ask_id="ask-1",
        question="  why?  ",
        config=config,
        mode_data={"mode": "plate", "dims": "3d", "label": "Plate / endpoint"},
        scene=None,
        filter_spec=FilterSpec(classes=("M",)),
        figures=[("panel-chart", "Main chart", figure)],
        **common,
    )
    assert ask.question == "why?" and ask.status == "rendering" and ask.mode_label == "Plate / endpoint"
    assert ask.chart == {"type": "box", "x": "scene_key", "y": ["vol"]}  # the main chart's own X wins
    assert ask.panels == ({"id": "panel-chart", "type": "chart", "x": "scene_key"}, {"id": "panel-3", "type": "table"})
    assert ask.filters == ("classes: [M]",) and ask.figures[0].summary["n_traces"] == 1
    plain = B.build_ask(
        ask_id="a", question="", config={}, mode_data=None, scene="S1", filter_spec=None, figures=[], **common
    )
    assert plain.status == "ready" and plain.mode is None and plain.scene == "S1" and plain.chart == {}


@pytest.mark.unit
def test_figures_to_send_take_the_main_chart_then_the_panels_in_grid_order():
    fig = {"data": []}
    panels = [{"id": "panel-chart"}, {"id": "p5", "type": "box"}, {"id": "p4", "type": "histogram"}]
    ids = [{"type": "dv-panel-graph", "panel": p} for p in ("p4", "p5", "gone")]
    found = B._figures_to_send(fig, [fig, fig, fig], ids, panels)
    assert [(pid, title) for pid, title, _ in found] == [
        ("panel-chart", "Main chart"),
        ("p5", "box panel"),
        ("p4", "histogram panel"),
        ("gone", "chart panel"),
    ]
    many = B._figures_to_send(None, [fig] * 9, [{"panel": str(n)} for n in range(9)], [])
    assert len(many) == B.MAX_ASK_FIGURES
    assert B._figures_to_send(None, None, None, None) == []


@pytest.mark.unit
def test_the_status_says_where_the_answer_appears_or_how_to_ask_without_bfs2(tmp_path):
    sent = B.ask_status_text(listening=True, project_root=str(tmp_path), ask_id="ask-1", n_charts=2)
    assert sent.startswith("Sent with 2 chart(s)") and "Claude panel" in sent
    saved = B.ask_status_text(listening=False, project_root=str(tmp_path), ask_id="ask-1", n_charts=0)
    assert "BFS2 is not open on this project" in saved and "bfs assistant_mcp --project" in saved


@pytest.fixture
def asked(built, monkeypatch):
    """The Ask Claude callback, with the chart rendering captured instead of run on a thread."""
    from bfs2.ui.assistant import viewer_inbox

    rendered = threading.Event()
    calls: list = []

    def fake_finish(root, ask, figures):
        calls.append((root, ask, figures))
        rendered.set()

    monkeypatch.setattr(viewer_inbox, "finish_ask", fake_finish)
    ask_cb, spec = _registered([f"{B.ASK_STATUS_ID}.children", f"{B.ASK_QUESTION_ID}.value"])
    return (*built, ask_cb, spec, rendered, calls)


def _ask_args(*, question="Why so few?", images=True, chart=None):
    kpis = [_kpi_card("Objects", "4")]
    mode = {"mode": "tracking", "dims": "3d", "label": "Tracking timelapse"}
    head = (1, question, images, {"scene": "S0", "classes": ["M"]}, mode, kpis, chart, [], [])
    return (*head, *_sync_args()[5:], *_controls())


@needs_dash
@pytest.mark.unit
def test_ask_claude_writes_the_view_to_the_inbox(asked):
    from bfs2.ui.assistant import viewer_inbox

    root, _app, _sync, _apply, _spec, ask_cb, _aspec, rendered, calls = asked
    viewer_inbox.touch_listener(root)
    chart = {"data": [{"type": "scatter", "x": [0, 1], "y": [1, 2]}], "layout": {"title": {"text": "Main"}}}
    status, cleared, sent, poll_off = ask_cb(*_ask_args(chart=chart))
    assert status.startswith("Sent with 1 chart(s)") and cleared == ""
    assert rendered.wait(2)
    (ask_id,) = viewer_inbox.available_asks(root)
    ask = viewer_inbox.read_ask(root, ask_id)
    assert ask.question == "Why so few?" and ask.status == "rendering" and ask.session_id == SESSION
    assert ask.mode == "tracking" and ask.dims == "3d" and ask.scene == "S0"
    assert "scene: S0" in ask.filters and "classes: [M]" in ask.filters
    assert ask.kpis == ("Objects: 4",) and ask.chart["type"] == "scatter"
    assert ask.view_config["mode"] == "tracking" and ask.view_config["filters"]["scene"] == "S0"
    assert [f.panel for f in ask.figures] == ["panel-chart"] and ask.figures[0].summary["title"] == "Main"
    ((_root, passed, figures),) = calls
    assert passed.id == ask_id and figures == [chart]
    assert sent["id"] == ask_id and poll_off is False  # the box now waits for what BFS2 does with it


@needs_dash
@pytest.mark.unit
def test_ask_claude_without_images_or_bfs2_says_how_to_ask_from_a_terminal(asked):
    from bfs2.ui.assistant import viewer_inbox

    root, *_rest, ask_cb, _aspec, _rendered, calls = asked
    chart = {"data": [{"type": "scatter", "x": [0], "y": [1]}]}
    status, *_ = ask_cb(*_ask_args(question="", images=False, chart=chart))
    assert "BFS2 is not open on this project" in status and "assistant_mcp" in status
    (ask_id,) = viewer_inbox.available_asks(root)
    ask = viewer_inbox.read_ask(root, ask_id)
    assert ask.status == "ready" and ask.figures == () and not calls  # nothing to render
    assert [a.id for a in viewer_inbox.pending_asks(root)] == [ask_id]


@needs_dash
@pytest.mark.unit
def test_a_question_sent_from_the_viewer_reaches_claude_with_its_chart(built, monkeypatch):
    """End to end: the callback writes the question signed and "rendering", the render thread rewrites
    it "ready" with the PNG (signed again), and BFS2's side submits it with that chart attached."""
    from bfs2.ui.assistant import viewer_inbox

    root, *_rest = built
    png = b"\x89PNG\r\n\x1a\nchart"
    real_finish = viewer_inbox.finish_ask
    finished = threading.Event()

    def finish(project_root, ask, figures):
        drawn = type("Drawn", (), {"png": png, "backend": "kaleido", "reason": ""})
        real_finish(project_root, ask, figures, render=lambda figure, *, width, height: drawn)
        finished.set()

    monkeypatch.setattr(viewer_inbox, "finish_ask", finish)
    ask_cb, _spec = _registered([f"{B.ASK_STATUS_ID}.children", f"{B.ASK_QUESTION_ID}.value"])
    chart = {"data": [{"type": "scatter", "x": [0, 1], "y": [1, 2]}], "layout": {}}
    ask_cb(*_ask_args(chart=chart))
    assert finished.wait(5)
    (ask_id,) = viewer_inbox.available_asks(root)
    request = json.loads((viewer_inbox.ask_folder(root, ask_id) / "request.json").read_text(encoding="utf-8"))
    assert request["status"] == "ready" and len(request["auth"]) == 64

    attached: list = []
    session = type("Session", (), {"project_root": root, "model": None, "effort": None, "run_mode": None})()
    session.attach_figure = lambda rid, data, caption="": attached.append((rid, data, caption))
    submitted: list[str] = []
    router = type("Router", (), {"session": session})()
    router.submit = lambda text, **_kw: submitted.append(text) or {"id": "req1"}
    assert viewer_inbox.deliver_pending_asks(router) == [{"ask": ask_id, "status": "submitted", "request_id": "req1"}]
    assert "Why so few?" in submitted[0] and attached == [("req1", png, "Your view: Main chart")]


@pytest.mark.unit
def test_the_status_says_what_bfs2_did_with_the_question():
    from bfs2.ui.assistant import viewer_inbox

    assert B.ask_result_text(None) is None and B.ask_result_text({"status": "pending?"}) is None
    assert "Claude has the question" in B.ask_result_text({"status": "submitted", "request_id": "r1"})
    failed = B.ask_result_text({"status": "failed", "error": "Claude Code is not signed in."})
    assert failed == "Claude could not take the question: Claude Code is not signed in."
    refused = B.ask_result_text({"status": "refused", "error": viewer_inbox.NOT_YOURS})
    assert refused.startswith("BFS2 refused the question") and viewer_inbox.NOT_YOURS in refused


@needs_dash
@pytest.mark.unit
def test_the_box_shows_a_question_bfs2_refused(asked):
    """Regression: after Send the box said "Sent" and never changed, so a question BFS2 refused (a viewer
    run as another user signs with another key) showed nowhere in the viewer, only in BFS2's log."""
    from dash import no_update

    from bfs2.ui.assistant import viewer_inbox

    root, *_rest, ask_cb, _aspec, _rendered, _calls = asked
    poll_cb, poll_spec = _registered([f"{B.ASK_STATUS_ID}.children@", f"{B.ASK_POLL_ID}.disabled@"])
    assert [i["id"] for i in poll_spec["inputs"]] == [B.ASK_POLL_ID]
    viewer_inbox.touch_listener(root)
    _status, _cleared, sent, poll_off = ask_cb(*_ask_args(images=False))
    (ask_id,) = viewer_inbox.available_asks(root)
    assert sent["id"] == ask_id and poll_off is False
    assert poll_cb(1, sent) == (no_update, no_update)  # BFS2 has not taken it yet: keep waiting
    viewer_inbox.record_result(root, ask_id, status="refused", error=viewer_inbox.NOT_YOURS)
    text, poll_off = poll_cb(2, sent)
    assert text.startswith("BFS2 refused the question") and viewer_inbox.NOT_YOURS in text and poll_off is True
    assert poll_cb(3, None) == (no_update, True)
    # A question nothing takes within ASK_MAX_AGE_S never will be: stop polling for it.
    stale = {"id": "ask-20200101-000000-aaaaaa", "ts": time.time() - viewer_inbox.ASK_MAX_AGE_S - 5}
    assert poll_cb(4, stale) == (no_update, True)
    assert poll_cb(5, {"id": "../x", "ts": time.time()}) == (no_update, True)  # never a path
    assert poll_cb(6, {"id": ask_id, "ts": "garbled"}) == (no_update, True)


@needs_dash
@pytest.mark.unit
def test_ask_claude_reports_a_failure_in_the_box(asked, monkeypatch):
    from dash import no_update

    from bfs2.ui.assistant import viewer_inbox

    *_rest, ask_cb, _aspec, _rendered, _calls = asked

    def full_disk(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(viewer_inbox, "write_ask", full_disk)
    status, question, sent, poll_off = ask_cb(*_ask_args())
    assert status == "Could not send the question: disk full" and question is no_update
    assert sent is no_update and poll_off is no_update  # nothing to wait for
    assert ask_cb(0, *_ask_args()[1:]) == (no_update,) * 4  # no click, nothing sent


@needs_dash
@pytest.mark.unit
def test_the_ask_button_is_in_the_header_and_every_id_it_uses_is_in_the_layout(asked):
    from tests.test_ui.test_dashboard_split import _layout_ids

    _root, app, _sync, _apply, _spec, _ask_cb, spec, *_rest = asked
    ids = _layout_ids(app.layout, set())
    assert {B.ASK_BUTTON_ID, B.ASK_MENU_ID, B.ASK_SEND_ID, B.MODE_WAIT_ID, "dv-mode"} <= ids
    for dep in (*spec["output"], *spec["state"], *spec["inputs"]):
        cid = dep.component_id if hasattr(dep, "component_id") else dep["id"]
        if isinstance(cid, str) and not cid.startswith("{"):
            assert cid in ids, cid


@needs_dash
@pytest.mark.unit
def test_a_viewer_without_a_project_cannot_ask(tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context
    from tests.test_ui.test_dashboard_split import _store

    vctx = build_viewer_context(_store(tmp_path), DashboardConfig())
    send = next(c for c in _walk(B.ask_button(vctx)) if getattr(c, "id", None) == B.ASK_SEND_ID)
    assert send.disabled is True


def _walk(node):
    """Every component under ``node``, depth first."""
    yield node
    children = getattr(node, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and hasattr(child, "children"):
            yield from _walk(child)


# ---------------------------------------------------------------------------------------- the live store
def _swapped_app(tmp_path, before: dict, after: dict):
    """A built viewer over a store proxy serving ``_store(**before)``; returns the swap to ``_store(**after)``."""
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy
    from tests.test_ui.test_dashboard_split import _store

    root = tmp_path / "before"
    proxy = _StoreProxy(_store(root, **before))
    build_dash_app(proxy, DashboardConfig(project_root=str(root), session_id=SESSION))
    sync, _ = _registered(["dv-assistant-published.data", "dv-assistant-command.data"])
    apply, spec = _registered(["dv-preset-select.data@", '"type":"dvfr-restore"}.data@'])
    return root, sync, apply, spec, lambda: proxy.swap(_store(tmp_path / "after", **after))


@needs_dash
@pytest.mark.unit
def test_the_schema_follows_a_classifier_run_picked_after_launch(tmp_path):
    """Regression: the schema kept the launch's has_predictions and columns, and was written only on a
    tab's first publish, so after a run was picked the assistant refused class filters on its classes."""
    root, sync, _apply, _spec, swap = _swapped_app(tmp_path, {"classified": False}, {})
    assert ipc.read_view_schema(root, SESSION)["has_predictions"] is False
    digest, *_ = sync(*_sync_args(), *_controls())
    swap()
    sync(*_sync_args(published=digest), *_controls())
    schema = ipc.read_view_schema(root, SESSION)
    assert schema["has_predictions"] is True and schema["classes"] == ["G1", "M", "S"]
    assert "predicted_class" in schema["categorical"]


@needs_dash
@pytest.mark.unit
def test_set_mode_judges_the_mode_on_the_stores_traits(tmp_path):
    """Regression: set_mode checked the launch's traits, so a mode the swapped store can fill was refused."""
    root, _sync, apply, _spec, swap = _swapped_app(tmp_path, {"tracked": False}, {"tracked": True})
    swap()
    out = apply({"seq": 3, "action": "set_mode", "mode": "tracking", "ts": time.time()}, *([None] * 10))
    assert out[-3] == "tracking" and out[-2]["mode"] == "tracking"
    assert ipc.read_view_ack(root, SESSION) is None  # not failed: waits for the header


@needs_dash
@pytest.mark.unit
def test_add_panel_offers_what_the_stores_traits_enable(tmp_path):
    """Regression: the bridge gated added panels on the launch's traits, so a stacked area a classifier
    run picked in the session enables was refused as "not offered on this data"."""
    root, _sync, apply, _spec, swap = _swapped_app(tmp_path, {"classified": False}, {})
    swap()
    command = {"seq": 4, "action": "add_panel", "panels": [{"type": "stacked_area"}], "ts": time.time()}
    out = apply(command, None, [], PANELS, [], "scatter", "timepoint", [], None, {"scene": "S0"})
    assert ipc.read_view_ack(root, SESSION)["status"] == "applied"
    panels = next(v for v in out if isinstance(v, list) and v and isinstance(v[0], dict) and "type" in v[0])
    assert panels[-1]["type"] == "stacked_area"


# ---------------------------------------------------------------------------------------- what is published
@pytest.mark.unit
def test_selection_summary_counts_and_samples_the_object_selection():
    keys = [["S1", 0, i] for i in range(30)] + [["S2", 0, 1]]
    out = B.selection_summary({"keys": keys, "source": "embedding", "label": "box"}, limit=3)
    assert out == {
        "n_objects": 31,
        "source": "embedding",
        "label": "box",
        "n_scenes": 2,
        "keys": [["S1", 0, 0], ["S1", 0, 1], ["S1", 0, 2]],
    }
    assert B.selection_summary(None) is None and B.selection_summary({"keys": []}) is None


@needs_dash
@pytest.mark.unit
def test_sync_publishes_the_selection_and_the_saved_settings(built):
    """The published view carries the object selection and what a preset saves beside the controls:
    the fit card's and the KPI strip's settings and each embedding panel's."""
    root, _app, sync, _apply, _spec = built
    panels = [*PANELS, {"id": "panel-3", "type": "embedding"}]
    args = list(_sync_args())
    args[5] = panels
    fit = {"mode": "selection", "models": ["linear"]}
    kpi = {"cards": {"tracking": ["objects"]}, "settings": {"marker": None}}
    embed = [{"method": "umap", "n_neighbors": 30}]
    embed_ids = [{"type": "dv-embed-config", "panel": "panel-3"}]
    selection = {"keys": [["S0", 0, 1], ["S0", 1, 2]], "source": "chart", "label": "2 objects"}
    digest, *_ = sync(*args, *_controls(), None, None, fit, kpi, embed, embed_ids, selection)
    state = ipc.read_view_state(root, SESSION)
    assert state["selection"]["n_objects"] == 2 and state["selection"]["source"] == "chart"
    config = state["config"]
    assert config["fit"] == fit and config["kpi"] == kpi
    item = next(i for i in config["layout"] if i["i"] == "panel-3")
    assert item["embedding"]["method"] == "umap" and item["embedding"]["n_neighbors"] == 30
    # A new selection alone is a change to publish.
    changed, *_ = sync(*args, *_controls(), None, None, fit, kpi, embed, embed_ids, None)
    assert changed != digest and ipc.read_view_state(root, SESSION)["selection"] is None


@needs_dash
@pytest.mark.unit
def test_sync_publishes_a_panel_axis_the_store_dropped_cleared_as_the_preset_save_does(built):
    """The assistant saves presets from the published view, so a dropped column must not ride along."""
    root, _app, sync, _apply, _spec = built
    args = list(_sync_args())
    args[5] = [*PANELS, {"id": "panel-3", "type": "scatter", "x": "gone_col", "y": ["gone_col", "gpu_volume_um3_C0"]}]
    sync(*args, *_controls())
    item = next(i for i in ipc.read_view_state(root, SESSION)["config"]["layout"] if i["i"] == "panel-3")
    assert item["cfg_x"] is None and item["cfg_y"] == ["gpu_volume_um3_C0"]


@pytest.mark.unit
def test_applied_settings_only_for_a_config_with_fit_or_kpi_settings():
    view = {"filters": {"chart_type": "box"}, "fit": {"mode": "dose_response"}}
    assert B.applied_settings({"seq": 5, "config": view}) == {"seq": 5, "config": view}
    assert B.applied_settings({"seq": 5, "config": {"kpi": {"cards": {}}, "filters": {}}})["seq"] == 5
    assert B.applied_settings({"seq": 6, "config": {"filters": {"chart_type": "box"}}}) is None
    assert B.applied_settings({"seq": 7, "action": "select_objects", "tracks": [1]}) is None


@needs_dash
@pytest.mark.unit
def test_apply_hands_a_views_fit_and_kpi_settings_to_their_restores(built):
    """An apply_view whose config carries fit settings writes them where the fit card's restore reads
    them (before, only a preset Load restored the fit card)."""
    from dash import no_update

    _root, _app, _sync, apply, _spec = built
    view = {"filters_version": 2, "filters": {"chart_type": "box"}, "fit": {"mode": "dose_response"}}
    command = {"seq": 8, "action": "apply_view", "config": view, "ts": time.time()}
    out = apply(command, None, [], PANELS, [], "scatter", "timepoint", [], None, {"scene": "S0"})
    assert out[-1] == {"seq": 8, "config": view}
    plain = {**command, "seq": 9, "config": {"filters": {"chart_type": "box"}}}
    assert apply(plain, None, [], PANELS, [], "scatter", "timepoint", [], None, {"scene": "S0"})[-1] is no_update


# ---------------------------------------------------------------------------------------- Ask in a comparison
@pytest.mark.unit
def test_ask_unavailable_reason_names_the_comparison_and_the_missing_folder(tmp_path):
    assert B.ask_unavailable_reason(DashboardConfig(project_root=str(tmp_path))) is None
    assert "without a project folder" in B.ask_unavailable_reason(DashboardConfig())
    compared = DashboardConfig(project_root=str(tmp_path), project_roots=["a", "b", "c"])
    reason = B.ask_unavailable_reason(compared)
    assert "compares 3 projects" in reason and "one project's Data Viewer" in reason


@needs_dash
@pytest.mark.unit
def test_ask_claude_in_a_comparison_window_says_why_and_writes_nothing(tmp_path, monkeypatch):
    """Regression: a comparison window wrote the question into its workspace folder, where no BFS2
    window listens, and the box told the user to open BFS2 "on this project" (the workspace folder)."""
    from dash import no_update

    from bfs2.ui.assistant import viewer_inbox
    from bfs2.ui.dashboard.app import build_dash_app, build_viewer_context
    from tests.test_ui.test_dashboard_split import _store

    calls: list = []
    monkeypatch.setattr(viewer_inbox, "finish_ask", lambda *args: calls.append(args))
    cfg = DashboardConfig(project_root=str(tmp_path), session_id=SESSION)
    build_dash_app(_store(tmp_path), cfg)
    ask_cb, _ = _registered([f"{B.ASK_STATUS_ID}.children", f"{B.ASK_QUESTION_ID}.value"])
    cfg.project_roots = ["p1", "p2"]  # an "Update comparison" turns the window into a comparison in place
    status, question, sent, poll_off = ask_cb(*_ask_args())
    assert "compares 2 projects" in status and question is no_update
    assert sent is no_update and poll_off is no_update
    assert viewer_inbox.available_asks(tmp_path) == [] and not calls
    # A window launched as a comparison says so before anything is typed.
    vctx = build_viewer_context(_store(tmp_path / "b"), cfg)
    components = list(_walk(B.ask_button(vctx)))
    send = next(c for c in components if getattr(c, "id", None) == B.ASK_SEND_ID)
    note = next(c for c in components if getattr(c, "id", None) == B.ASK_STATUS_ID)
    assert send.disabled is True and "compares 2 projects" in note.children
