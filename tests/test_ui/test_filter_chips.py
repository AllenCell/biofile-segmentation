"""Active-filter chips, undo/redo of filter states and saved filter sets (P1-10).

The pure helpers are checked directly; the callbacks through a built app over a small
tracked + classified store (``tests.test_ui.test_dashboard_app._make_store``).
"""

from __future__ import annotations

import json

import pytest

from bfs2.ui.dashboard import filter_chips as fc
from bfs2.ui.dashboard.filter_chips import (
    KEEP,
    WRITES,
    Chip,
    apply_filter_set,
    chips_for,
    control_writes,
    count_text,
    delete_filter_set,
    filter_set_payload,
    filter_sets_path,
    history_buttons,
    history_push,
    history_step,
    load_filter_sets,
    save_filter_set,
)
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.modes import ALL_SCENES
from tests.test_ui.test_dashboard_app import _HAS_DASH, _call_with_trigger, _make_store, _registered_callback

pytestmark = pytest.mark.unit
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

TP_FULL = (0, 9)
_WRITE_KEYS = [key for key, _cid, _prop in WRITES]


def _state(**controls) -> FilterState:
    return FilterState.from_controls(**controls)


def _writes(target, current) -> dict:
    return dict(zip(_WRITE_KEYS, control_writes(target, current, tp_full=TP_FULL), strict=True))


# -------------------------------------------------------------------- chips
def test_chips_for_names_every_active_clause_with_its_impact_key():
    state = _state(
        scene="S1",
        tracks=["7"],
        classes=["apoptotic"],
        tp_range=[2, 5],
        conf=[0.5, 1.0],
        numeric=[
            {"column": "vol", "lo": 10.0, "hi": None},
            {"column": "mean", "lo": 25.0, "hi": 75.0, "mode": "percentile", "invert": True, "include_missing": True},
        ],
        categorical=[{"column": "well", "values": ["A1", "B2", "C3", "D4"], "exclude": True}],
        object_keys={"keys": [["S1", 0, 1]], "label": "lasso"},
        outlier_direction="above",
        min_track_length=4,
    )
    chips = chips_for(state, {"vol": "Volume · µm³"}, tp_full=TP_FULL, scene_removable=True)
    by_key = {c.key: c.label for c in chips}
    assert list(by_key) == [
        "scene",
        "track_ids",
        "classes",
        "timepoint",
        "confidence",
        "numeric:vol",
        "numeric:mean",
        "categorical:well",
        "object_keys",
        "qc:size_outlier",
        "qc:short_track",
    ]
    assert by_key["scene"] == "Scene: S1"
    assert by_key["numeric:vol"] == "Volume · µm³: ≥ 10"
    assert by_key["numeric:mean"] == "mean: not p25 – p75 (+missing)"
    assert by_key["categorical:well"] == "well: not A1, B2, C3 +1"
    assert by_key["object_keys"] == "Selection: 1 object · lasso"
    assert by_key["qc:short_track"] == "Hiding short tracks (< 4 frames)"
    assert all(isinstance(c, Chip) and c.removable for c in chips)


def test_chips_for_skips_controls_at_their_defaults():
    # A full timepoint window, confidence [0, 1], untouched rows and the QC rules off are no clause.
    state = _state(scene="S1", tp_range=[0, 9], conf=[0.0, 1.0], numeric=[{"column": "v"}], outlier_direction="off")
    assert chips_for(state, tp_full=TP_FULL) == []  # the scene chip needs a picker offering "All scenes"
    assert chips_for(FilterState(), tp_full=TP_FULL) == []


def test_chips_for_qc_only_mode_several_scenes_and_repeated_category_rows():
    cats = [{"column": "c", "values": ["a"]}, {"column": "c", "values": ["b"]}]
    state = _state(scene=["S1", "S2"], categorical=cats, qc_edge="on", min_track_length=3, qc_mode="show_only")
    keys = [c.key for c in chips_for(state, tp_full=TP_FULL)]
    assert keys == ["scenes", "categorical:c", "categorical:c#2", "qc:only"]
    only = chips_for(state, tp_full=TP_FULL)[-1].label
    assert only == "Only flagged: short tracks, edge objects"


def test_count_text_reads_n_of_m_and_what_is_hidden():
    assert count_text(9815, 9815) == "9,815 of 9,815 objects"
    assert count_text(178, 9815) == "178 of 9,815 objects · 9,637 hidden"


# ------------------------------------------------------------------- writes
def test_control_writes_touch_only_the_controls_that_change():
    current = _state(scene="S0", classes=["a"], tp_range=[0, 9], conf=[0.0, 1.0], qc_mode="exclude")
    out = _writes(current.without("classes"), current)
    assert out["classes"] == []
    assert all(v is KEEP for k, v in out.items() if k != "classes")


def test_control_writes_rebuild_the_rows_with_the_predicates_they_publish():
    row = {"column": "vol", "lo": 1.0, "hi": None, "mode": "value", "include_missing": False, "invert": False}
    cat = {"column": "c", "values": ["x"], "exclude": False}
    out = _writes(_state(numeric=[row], categorical=[cat]), _state())
    assert out["restore"] == [row, cat] and out["numeric"] == [row] and out["categorical"] == [cat]
    # Removing one row rewrites the whole list (the restore rebuilds both kinds).
    out = _writes(_state(categorical=[cat]), _state(numeric=[row], categorical=[cat]))
    assert out["restore"] == [cat] and out["numeric"] == [] and out["categorical"] == [cat]


def test_control_writes_clear_values_and_fill_defaults():
    sel = {"keys": [["S0", 0, 1]], "source": "chart", "label": None}
    out = _writes(_state(scene=ALL_SCENES), _state(scene="S1", object_keys=sel, tp_range=[2, 3], conf=[0.4, 1.0]))
    assert out["scene"] == ALL_SCENES  # every scene
    assert out["object_keys"] is None  # None is written, not skipped
    assert out["tp_range"] == [0, 9] and out["conf"] == [0.0, 1.0]
    # Without a current state every control is written, unset QC controls at their defaults.
    fresh = _writes(FilterState(), None)
    assert fresh["qc_mode"] == "exclude" and fresh["qc_edge"] == "off" and fresh["min_track_length"] == 1
    assert repr(KEEP) == "KEEP"


# ------------------------------------------------------------------ history
def test_history_push_appends_dedupes_and_caps():
    h = history_push(None, {"n": 1})
    assert h == {"stack": [{"n": 1}], "pos": 0}
    assert history_push(h, {"n": 1}) is None  # the state undo/redo just wrote
    for n in range(2, 8):
        h = history_push(h, {"n": n}, limit=5)
    assert [s["n"] for s in h["stack"]] == [3, 4, 5, 6, 7] and h["pos"] == 4


def test_history_step_walks_and_a_new_change_drops_redo():
    h = None
    for n in range(4):
        h = history_push(h, {"n": n})
    h, back = history_step(h, -1)
    h, back = history_step(h, -1)
    assert back == {"n": 1} and history_buttons(h) == (False, False)
    h, fwd = history_step(h, 1)
    assert fwd == {"n": 2}
    h = history_push(h, {"n": 9})
    assert [s["n"] for s in h["stack"]] == [0, 1, 2, 9] and history_buttons(h) == (False, True)
    assert history_step(h, 1) is None
    assert history_step({"stack": [{"n": 0}], "pos": 0}, -1) is None
    assert history_step(None, -1) is None
    assert history_buttons(None) == (True, True)


# ------------------------------------------------------------- filter sets
def test_filter_sets_round_trip_and_tolerate_a_missing_or_corrupt_file(tmp_path):
    assert load_filter_sets(tmp_path) == {} and load_filter_sets(None) == {}
    state = _state(scene="S3", tracks=["1"], classes=["a"], numeric=[{"column": "v", "lo": 1.0}])
    with pytest.raises(ValueError):
        save_filter_set(tmp_path, "bright / a", state)  # the callback reports it as a status line
    name = save_filter_set(tmp_path, "  bright a ", state)
    assert name == "bright a"
    path = filter_sets_path(tmp_path)
    assert path == tmp_path / ".data_viewer" / "filter_sets.json" and path.exists()
    assert b"\r\n" not in path.read_bytes()
    saved = load_filter_sets(tmp_path)[name]
    assert saved == filter_set_payload(state)
    assert "scene" not in saved and "tracks" not in saved and "object_keys" not in saved
    assert delete_filter_set(tmp_path, name) is True and load_filter_sets(tmp_path) == {}
    assert delete_filter_set(tmp_path, name) is False
    path.write_text("{not json", encoding="utf-8")
    assert load_filter_sets(tmp_path) == {}
    path.write_text(json.dumps({"sets": {"x": 3, "y": {"classes": []}}}), encoding="utf-8")
    assert load_filter_sets(tmp_path) == {"y": {"classes": []}}


def test_drop_unknown_columns_keeps_rows_on_known_columns_and_names_the_rest():
    state = _state(
        classes=["a"],
        numeric=[{"column": "vol", "lo": 1.0}, {"column": "gone", "hi": 2.0}],
        categorical=[{"column": "well", "values": ["A1"]}, {"column": "gone", "values": ["x"]}],
    )
    kept, missing = fc.drop_unknown_columns(state, ["vol", "well"])
    assert [r.column for r in kept.numeric] == ["vol"] and [r.column for r in kept.categorical] == ["well"]
    assert missing == ["gone"] and kept.classes == ("a",)
    assert fc.drop_unknown_columns(state, ["vol", "well", "gone"]) == (state, [])


def test_load_filter_sets_reads_a_sets_entry_that_is_not_a_mapping_as_none(tmp_path):
    path = filter_sets_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"version": 1, "sets": ["bright"]}), encoding="utf-8")
    assert load_filter_sets(tmp_path) == {}


def test_save_and_delete_refuse_to_overwrite_an_unreadable_filter_sets_file(tmp_path):
    """A file the viewer cannot read is reported, never replaced by the one set being saved.

    Reading an unreadable file as "no sets" made the next Save write a file holding only
    the new set: every set saved before was gone, and the status line said "Saved".
    """
    save_filter_set(tmp_path, "kept", _state(classes=["a"]))
    path = filter_sets_path(tmp_path)
    broken = path.read_text(encoding="utf-8")[:-2]  # cut short, e.g. edited by hand
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match="filter_sets.json"):
        save_filter_set(tmp_path, "new", _state(classes=["b"]))
    with pytest.raises(ValueError, match="filter_sets.json"):
        delete_filter_set(tmp_path, "kept")
    assert path.read_text(encoding="utf-8") == broken
    path.write_text(json.dumps({"sets": "kept"}), encoding="utf-8")
    with pytest.raises(ValueError, match="filter_sets.json"):
        save_filter_set(tmp_path, "new", _state(classes=["b"]))


def test_filter_set_with_unknown_column_is_skipped_with_note():
    saved = filter_set_payload(
        _state(
            classes=["apoptotic", "mitotic"],
            numeric=[{"column": "vol", "lo": 1.0}, {"column": "gone", "hi": 2.0}],
            categorical=[{"column": "missing_col", "values": ["x"]}],
            min_track_length=3,
        )
    )
    current = _state(scene="S1", tracks=["4"], object_keys={"keys": [["S1", 0, 2]]})
    target, notes = apply_filter_set(current, saved, columns=["vol"], class_values=["apoptotic"])
    assert [r.column for r in target.numeric] == ["vol"] and target.categorical == ()
    assert target.classes == ("apoptotic",) and target.min_track_length == 3
    # The scene and the selections stay those of the view it is applied in.
    assert target.scene == "S1" and target.tracks == ("4",) and target.object_keys == (("S1", 0, 2),)
    assert len(notes) == 2 and "gone" in notes[0] and "missing_col" in notes[0] and "mitotic" in notes[1]
    # A project without predictions skips every class.
    no_classes, notes = apply_filter_set(FilterState(), saved, columns=["vol", "gone"], class_values=[])
    assert no_classes.classes == () and "apoptotic" in notes[-1]


def test_a_hand_edited_filter_set_version_applies_instead_of_raising(tmp_path):
    """REV-12: ``"version": "2.0"`` in filter_sets.json raised ValueError in the Apply callback."""
    save_filter_set(tmp_path, "edited", _state(classes=["G1"], numeric=[{"column": "vol", "lo": 1.0}]))
    path = filter_sets_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sets"]["edited"]["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8")
    target, notes = apply_filter_set(
        _state(scene="S1"), load_filter_sets(tmp_path)["edited"], columns=["vol"], class_values=["G1"]
    )
    assert target.classes == ("G1",) and [r.column for r in target.numeric] == ["vol"] and notes == []
    assert target.scene == "S1"


# ---------------------------------------------------------------- layout
@needs_dash
def test_chip_component_builds_with_and_without_an_impact():
    from tests.test_ui.test_dashboard_split import _layout_ids

    with_impact = fc._chip_component(Chip("classes", "Class: a"), 1234)
    assert with_impact.title.startswith("Class: a: removes 1,234")
    badge = with_impact.children
    assert badge.children == "Class: a  −1,234"
    assert '{"key":"classes","type":"dv-chip-x"}' in _layout_ids(with_impact, set())
    plain = fc._chip_component(Chip("scene", "Scene: S1", removable=False), None)
    assert plain.children.children == "Scene: S1" and plain.children.rightSection is None


@needs_dash
def test_components_mount_the_chip_row_history_and_filter_sets(tmp_path):
    from tests.test_ui.test_dashboard_split import _context, _layout_ids

    save_filter_set(tmp_path, "kept", FilterState())
    vctx = _context(tmp_path)
    [bar] = fc.components(vctx)
    ids = _layout_ids(bar, set())
    for cid in (fc.CHIPS_ID, fc.COUNT_ID, fc.HISTORY_ID, fc.UNDO_ID, fc.REDO_ID, fc.SETS_SELECT_ID, fc.SETS_SAVE_ID):
        assert cid in ids


@needs_dash
def test_filter_sets_popover_stays_mounted_so_it_works_when_reopened(tmp_path):
    """Live (DMC 3): an unmounting dropdown reopened with Save dead and the name and status blank."""
    import dash_mantine_components as dmc

    from tests.test_ui.test_dashboard_split import _context

    [bar] = fc.components(_context(tmp_path))
    found: list = []

    def walk(node):
        if isinstance(node, dmc.Popover) and getattr(node, "id", None) == "dv-filtersets-popover":
            found.append(node)
        children = getattr(node, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if child is not None and not isinstance(child, str):
                walk(child)

    walk(bar)
    assert len(found) == 1 and getattr(found[0], "keepMounted", None) is True


# -------------------------------------------------------------- callbacks
def _build(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    return build_dash_app(_make_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))


@needs_dash
def test_chip_row_counts_and_names_the_clauses(tmp_path):
    from dash import no_update

    _build(tmp_path)
    render = _registered_callback(f"{fc.CHIPS_ID}.children")
    state = _state(scene="S0", tp_range=[0, 0], numeric=[{"column": "volume", "lo": 15.0}])
    chips, count = render(state.to_store(), 0, [{"value": ALL_SCENES}, {"value": "S0"}])
    assert count == "1 of 4 objects · 3 hidden"
    labels = [c.children.children for c in chips]
    # Leave-one-out: the timepoint window alone removes 1 (S0 t1 volume 21), the volume row 1.
    assert labels == ["Scene: S0  −0", "Timepoints: 0 – 0  −1", "volume: ≥ 15  −1"]
    assert render(None, 0, []) == (no_update, no_update)


@needs_dash
def test_chip_x_clears_its_clause_and_ignores_a_mounting_chip(tmp_path):
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(tmp_path)
    remove = next(
        entry["callback"].__wrapped__
        for entry in reversed(list(GLOBAL_CALLBACK_MAP.values()))
        if any(fc.CHIP_X in str(i.get("id")) for i in entry.get("inputs", []))
    )
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    def click(value):
        key = json.dumps({"key": "classes", "type": fc.CHIP_X}, sort_keys=True, separators=(",", ":"))
        token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": f"{key}.n_clicks", "value": value}]))
        try:
            return remove([value], state.to_store())
        finally:
            context_value.reset(token)

    state = _state(scene="S0", classes=["G1"], tracks=["100"])
    values = dict(zip(_WRITE_KEYS, click(1), strict=True))
    assert values["classes"] == [] and values["tracks"] is no_update
    # A chip mounting reports no click: nothing is written.
    assert all(v is no_update for v in click(None))


@needs_dash
def test_history_callback_pushes_then_undoes_and_redoes(tmp_path):
    from dash import no_update

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    first, second = _state(scene="S0").to_store(), _state(scene="S0", classes=["G1"]).to_store()
    h, undo_off, redo_off, *writes = _call_with_trigger(
        history, f"{fc.FILTER_STATE_ID}.data", filter_data=first, _undo=0, _redo=0, history=None
    )
    assert h == {"stack": [first], "pos": 0} and (undo_off, redo_off) == (True, True)
    assert all(w is no_update for w in writes)
    h, undo_off, _, *_ = _call_with_trigger(
        history, f"{fc.FILTER_STATE_ID}.data", filter_data=second, _undo=0, _redo=0, history=h
    )
    assert len(h["stack"]) == 2 and undo_off is False
    h, undo_off, redo_off, *writes = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=second, _undo=1, _redo=0, history=h
    )
    assert h["pos"] == 0 and (undo_off, redo_off) == (True, False)
    assert dict(zip(_WRITE_KEYS, writes, strict=True))["classes"] == []
    # The state the undo wrote comes back through the collector: no new entry.
    same = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=first, _undo=1, _redo=0, history=h)
    assert same[0] is no_update
    h, *_rest = _call_with_trigger(history, f"{fc.REDO_ID}.n_clicks", filter_data=first, _undo=1, _redo=1, history=h)
    assert h["pos"] == 1
    # At the end, redo does nothing.
    end = _call_with_trigger(history, f"{fc.REDO_ID}.n_clicks", filter_data=second, _undo=1, _redo=2, history=h)
    assert end[0] is no_update


@needs_dash
def test_filter_set_callback_saves_lists_applies_and_deletes(tmp_path):
    from dash import no_update

    _build(tmp_path)
    sets = _registered_callback(f"{fc.SETS_SELECT_ID}.data")
    state = _state(scene="S0", classes=["G1"], numeric=[{"column": "volume", "lo": 15.0}])
    common = {"_open": 0, "_save": 0, "_apply": 0, "_delete": 0}

    def call(trigger, **kw):
        return _call_with_trigger(sets, f"{trigger}.n_clicks", **{**common, **kw})

    out = call(fc.SETS_SAVE_ID, name="", selected=None, filter_data=state.to_store())
    assert out[2].startswith("Type a name")
    out = call(fc.SETS_SAVE_ID, name="a/b", selected=None, filter_data=state.to_store())
    assert out[2].startswith("Could not save the filter set")
    out = call(fc.SETS_SAVE_ID, name="big G1", selected=None, filter_data=state.to_store())
    assert out[0] == [{"label": "big G1", "value": "big G1"}] and out[1] == "big G1" and "Saved" in out[2]
    assert call(fc.SETS_OPEN_ID, name=None, selected=None, filter_data=None)[0] == out[0]
    assert call(fc.SETS_APPLY_ID, name=None, selected=None, filter_data=None)[2].startswith("Pick")
    applied = call(fc.SETS_APPLY_ID, name=None, selected="big G1", filter_data=_state(scene="S0").to_store())
    writes = dict(zip(_WRITE_KEYS, applied[3:], strict=True))
    assert writes["classes"] == ["G1"] and writes["numeric"][0]["column"] == "volume"
    assert writes["scene"] is no_update and applied[2] == "Applied “big G1”."
    gone = call(fc.SETS_APPLY_ID, name=None, selected="nope", filter_data=None)
    assert "no longer saved" in gone[2]
    deleted = call(fc.SETS_DELETE_ID, name=None, selected="big G1", filter_data=None)
    assert deleted[0] == [] and deleted[1] is None and load_filter_sets(tmp_path) == {}


@needs_dash
def test_filter_set_callback_reports_a_file_it_cannot_delete_from(tmp_path):
    _build(tmp_path)
    sets = _registered_callback(f"{fc.SETS_SELECT_ID}.data")
    common = {"_open": 0, "_save": 0, "_apply": 0, "name": None, "filter_data": None}
    save_filter_set(tmp_path, "kept", _state(classes=["G1"]))
    path = filter_sets_path(tmp_path)
    path.write_text(path.read_text(encoding="utf-8")[:-2], encoding="utf-8")
    out = _call_with_trigger(sets, f"{fc.SETS_DELETE_ID}.n_clicks", _delete=1, selected="kept", **common)
    assert out[2].startswith("Could not delete") and "filter_sets.json" in out[2]
    # A set deleted elsewhere (another tab) is reported as such, not as deleted.
    path.unlink()
    out = _call_with_trigger(sets, f"{fc.SETS_DELETE_ID}.n_clicks", _delete=1, selected="kept", **common)
    assert "no longer saved" in out[2]


@needs_dash
def test_undo_leaves_out_rows_on_columns_the_swapped_store_no_longer_has(tmp_path):
    """A store swap (a dropped comparison classifier or project) can remove a column.

    Undo back past it rebuilt the rows and published predicates on the missing column,
    so the rows callback and every view queried a column the store no longer has.
    """
    from dash import no_update

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    older = _state(
        scene="S0",
        numeric=[{"column": "volume", "lo": 15.0}, {"column": "conf__gone", "lo": 0.5}],
        categorical=[{"column": "class__gone", "values": ["G1"]}],
    ).to_store()
    current = _state(scene="S0").to_store()
    h = {"stack": [older, current], "pos": 1}
    _h, _undo_off, _redo_off, *writes = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=current, _undo=1, _redo=0, history=h
    )
    values = dict(zip(_WRITE_KEYS, writes, strict=True))
    assert [p["column"] for p in values["numeric"]] == ["volume"]
    assert values["categorical"] == [] and [p["column"] for p in values["restore"]] == ["volume"]
    assert values["scene"] is no_update


@needs_dash
def test_undo_records_the_dropped_columns_so_redo_survives_the_echo(tmp_path):
    """W2-67: an undo that left out a dropped column's row kept the original entry.

    Only a scene adjustment rewrote the restored step, so the collector's echo of the
    cleaned state no longer matched it, was pushed as a new edit and dropped every
    Redo entry.
    """
    from dash import no_update

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    older = _state(scene="S0", numeric=[{"column": "volume", "lo": 15.0}, {"column": "conf__gone", "lo": 0.5}])
    middle = _state(scene="S0", numeric=[{"column": "volume", "lo": 15.0}]).to_store()
    current = _state(scene="S0").to_store()
    h = {"stack": [older.to_store(), middle, current], "pos": 2}
    h, *_ = _call_with_trigger(history, f"{fc.UNDO_ID}.n_clicks", filter_data=current, _undo=1, _redo=0, history=h)
    h, _undo_off, redo_off, *_ = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=middle, _undo=2, _redo=0, history=h
    )
    cleaned = fc.drop_unknown_columns(older, ["volume"])[0].to_store()
    assert h["pos"] == 0 and h["stack"][0] == cleaned and redo_off is False
    # The controls now hold the cleaned state: its echo is no new entry, and Redo still works.
    echo = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=cleaned, _undo=2, _redo=0, history=h)
    assert echo[0] is no_update
    h, *_ = _call_with_trigger(history, f"{fc.REDO_ID}.n_clicks", filter_data=cleaned, _undo=2, _redo=1, history=h)
    assert h["pos"] == 1 and len(h["stack"]) == 3


_TRACKING_SCENES = [{"label": "S0", "value": "S0"}, {"label": "S1", "value": "S1"}]


def test_with_offered_scene_keeps_the_picker_on_a_scene_it_offers():
    all_scenes = _state(classes=["G1"])
    # The picker offers "All scenes" (plate mode) or the scene: nothing changes.
    plate = [{"label": "All scenes (2)", "value": ALL_SCENES}, *_TRACKING_SCENES]
    assert fc.with_offered_scene(all_scenes, _state(scene="S1"), plate) is all_scenes
    assert fc.with_offered_scene(_state(scene="S1"), None, _TRACKING_SCENES) == _state(scene="S1")
    # One scene at a time (tracking/single): the current scene stays, else the first.
    assert fc.with_offered_scene(all_scenes, _state(scene="S1"), _TRACKING_SCENES).scenes == ("S1",)
    assert fc.with_offered_scene(all_scenes, _state(), _TRACKING_SCENES).scenes == ("S0",)
    assert fc.with_offered_scene(all_scenes, None, _TRACKING_SCENES) == _state(scene="S0", classes=["G1"])
    # A scene the picker no longer has (a project dropped from a comparison) goes back to "All scenes".
    assert fc.with_offered_scene(_state(scene="S9"), _state(), plate).scenes == ()
    # Unknown options or several scenes: unchanged.
    assert fc.with_offered_scene(all_scenes, None, None) is all_scenes
    several = _state(scene=["S0", "S9"])
    assert fc.with_offered_scene(several, None, _TRACKING_SCENES) is several


@needs_dash
def test_undo_across_a_mode_switch_leaves_the_scene_picker_on_an_offered_scene(tmp_path):
    """REV-13: undo back to a state recorded in plate mode ("All scenes") after a switch to tracking.

    The write put "All scenes" in a picker that no longer offers it, and every view pooled
    the scenes' tracks. The scene now stays the current one; the step is recorded as
    restored, so the collector's echo adds no entry and Redo still reaches the later state.
    """
    from dash import no_update

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    plate = _state(classes=["G1"]).to_store()  # "All scenes"
    switched = _state(scene="S1", classes=["G1"]).to_store()
    later = _state(scene="S1").to_store()
    h = {"stack": [plate, switched, later], "pos": 2}
    common = {"_redo": 0, "scene_options": _TRACKING_SCENES}
    h, _undo_off, _redo_off, *writes = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=later, _undo=1, history=h, **common
    )
    assert dict(zip(_WRITE_KEYS, writes, strict=True))["classes"] == ["G1"]
    h, _undo_off, redo_off, *writes = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=switched, _undo=2, history=h, **common
    )
    values = dict(zip(_WRITE_KEYS, writes, strict=True))
    assert values["scene"] is no_update  # stays S1: never "All scenes"
    assert h["pos"] == 0 and h["stack"][0] == switched and redo_off is False
    echo = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=switched, _undo=2, history=h, **common)
    assert echo[0] is no_update
    h, *_ = _call_with_trigger(history, f"{fc.REDO_ID}.n_clicks", filter_data=switched, _undo=2, history=h, **common)
    assert h["pos"] == 1


@needs_dash
def test_undo_across_a_scene_change_keeps_the_tracks_it_restores(tmp_path):
    """FU-23: an undo back to another scene's track selection wrote the scene and the tracks together,
    then the scene picker's change cleared the tracks (selection._clear_tracks_on_scene_change: they
    belong to the old scene), so the selection was lost and the cleared state, pushed as a new entry,
    dropped every Redo step. The tracks are put back once the filter state reaches the scene."""
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    clear_tracks = next(
        entry["callback"].__wrapped__
        for key, entry in GLOBAL_CALLBACK_MAP.items()
        if "dv-tracks.value" in key and [i["id"] for i in entry["inputs"]] == ["dv-scene"]
    )
    picked = _state(scene="S0", tracks=["100"]).to_store()
    other = _state(scene="S1").to_store()
    h = {"stack": [picked, other], "pos": 1}
    common = {"_redo": 0, "scene_options": _TRACKING_SCENES}

    h, _undo_off, _redo_off, *writes = _call_with_trigger(
        history, f"{fc.UNDO_ID}.n_clicks", filter_data=other, _undo=1, history=h, **common
    )
    page = {k: v for k, v in zip(_WRITE_KEYS, writes, strict=True) if v is not no_update}
    assert (page["scene"], page["tracks"]) == ("S0", ["100"])
    # The scene changed: the picker clears the tracks (and the embedding's claim on them, W5-14),
    # and the collector reports that state.
    page["tracks"], _keys, embed_tracks = clear_tracks("S0", None)
    assert embed_tracks is None
    cleared = _state(scene=page["scene"], tracks=page["tracks"]).to_store()
    h, _undo_off, redo_off, *writes = _call_with_trigger(
        history, f"{fc.FILTER_STATE_ID}.data", filter_data=cleared, _undo=1, history=h, **common
    )
    values = dict(zip(_WRITE_KEYS, writes, strict=True))
    assert values["tracks"] == ["100"] and values["scene"] is no_update
    assert h["pos"] == 0 and h["stack"] == [picked, other] and redo_off is False
    # The restored selection comes back through the collector: no new entry, and Redo still works.
    echo = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=picked, _undo=1, history=h, **common)
    assert echo[0] is no_update
    h, *_ = _call_with_trigger(history, f"{fc.REDO_ID}.n_clicks", filter_data=picked, _undo=1, _redo=1, history=h)
    assert h["pos"] == 1


def test_pending_tracks_are_kept_only_across_a_scene_change_and_resumed_once():
    h = {"stack": [], "pos": 0}
    s0, s1 = _state(scene="S0"), _state(scene="S1")
    with_tracks = _state(scene="S0", tracks=["100", "200"])
    pending = fc.pending_tracks(h, with_tracks, s1)
    assert pending[fc.PENDING_TRACKS] == {"scene": "S0", "tracks": ["100", "200"]} and h == {"stack": [], "pos": 0}
    # Same scene, no tracks to restore, or no collected state yet: nothing is kept (an old entry is dropped).
    assert fc.pending_tracks(pending, with_tracks, s0) == h
    assert fc.pending_tracks(h, s0, s1) == h and fc.pending_tracks(h, with_tracks, None) == h
    # The cleared state of that scene gets the tracks back; anything else just drops the entry.
    assert fc.resume_tracks(pending, s0) == (h, with_tracks)
    for state in (s1, with_tracks, None):
        assert fc.resume_tracks(pending, state) == (h, None)
    assert fc.resume_tracks(h, s0) == (h, None) and fc.resume_tracks(None, s0) == (None, None)


@needs_dash
def test_a_scene_change_by_hand_still_clears_the_tracks(tmp_path):
    """The pending tracks of an undo are put back only into the scene it restored, and only once."""
    from dash import no_update

    _build(tmp_path)
    history = _registered_callback(f"{fc.HISTORY_ID}.data")
    picked = _state(scene="S0", tracks=["100"]).to_store()
    h = {"stack": [picked], "pos": 0, fc.PENDING_TRACKS: {"scene": "S0", "tracks": ["100"]}}
    # The collector reports another scene first (the user switched again): nothing is put back.
    moved = _state(scene="S1").to_store()
    out = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=moved, _undo=0, _redo=0, history=h)
    assert out[0] == {"stack": [picked, moved], "pos": 1} and all(w is no_update for w in out[3:])
    # A state that already holds tracks is left as it is, and the pending entry is dropped.
    out = _call_with_trigger(history, f"{fc.FILTER_STATE_ID}.data", filter_data=picked, _undo=0, _redo=0, history=h)
    assert out[0] == {"stack": [picked], "pos": 0} and all(w is no_update for w in out[3:])
