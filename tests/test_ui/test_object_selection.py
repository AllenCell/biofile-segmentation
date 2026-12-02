"""Object-level selection (P1-13): box/lasso -> dv-object-keys, and napari focus by object id.

The 2-D chart builders carry each point's scene and object id in its customdata; a box
or lasso on the main chart, an extra panel or an embedding panel writes the selected
objects' ``(scene, timepoint, object_id)`` keys into ``dv-object-keys``. A single
untracked object is sent to napari by its label, and with "All scenes" active the
napari push is refused with a message.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.analytics.track_plots import (
    CUSTOMDATA_OBJECT_SLOT,
    CUSTOMDATA_SCENE_SLOT,
    ChartSpec,
    build_figure,
)
from bfs2.ui.dashboard import selection as sel
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_state import OBJECT_KEYS_ID, FilterState
from bfs2.ui.dashboard.modes import ALL_SCENES

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS), reason="dash/dmc not installed"
)

SESSION = "sel"
PANEL_SELECTED = '{"panel":["ALL"],"type":"dv-panel-graph"}.selectedData'
VOLUME = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C0"


def _cd(timepoint, scene, object_id, track=None):
    """A 2-D customdata row: [track, timepoint, class, y, scene, object]."""
    return [track, timepoint, None, 1.0, scene, object_id]


def _box(*rows):
    return {"points": [{"customdata": r} for r in rows], "range": {"x": [0, 1], "y": [0, 1]}}


# --------------------------------------------------------------------------------------- pure helpers
@pytest.mark.unit
def test_point_object_key_reads_the_scene_timepoint_and_object_slots():
    assert (CUSTOMDATA_SCENE_SLOT, CUSTOMDATA_OBJECT_SLOT) == (4, 5)
    assert sel.point_object_key({"customdata": _cd(1, "S3", 12)}) == ("S3", 1, 12)
    # Floats from JSON come back as ints; a missing scene takes the view's one scene.
    assert sel.point_object_key({"customdata": _cd(2.0, None, 7.0)}, "S1") == ("S1", 2, 7)


@pytest.mark.unit
@pytest.mark.parametrize(
    "point",
    [
        {"customdata": [5, 1, None, 1.0]},  # a builder row without the object slots
        {"customdata": _cd(1, None, 12)},  # no scene, and no default scene
        {"customdata": _cd(None, "S0", 12)},  # no timepoint
        {"customdata": _cd(1, "S0", None)},  # no object id
        {"customdata": 5},  # a bare legacy track id
        {},
        None,
    ],
)
def test_point_object_key_is_none_without_a_full_key(point):
    assert sel.point_object_key(point) is None


@pytest.mark.unit
def test_selection_to_object_keys_dedupes_in_selection_order():
    # A multi-Y chart draws the same object once per feature trace.
    selected = _box(_cd(1, "S1", 9), _cd(1, "S0", 4), _cd(1, "S1", 9), [1, 1, None, 2.0])
    assert sel.selection_to_object_keys(selected) == [["S1", 1, 9], ["S0", 1, 4]]
    assert sel.selection_to_object_keys(None) == [] and sel.selection_to_object_keys({}) == []


@pytest.mark.unit
def test_is_box_or_lasso_tells_a_drawn_selection_from_a_click():
    assert sel.is_box_or_lasso(_box(_cd(1, "S0", 1)))
    assert sel.is_box_or_lasso({"points": [], "lassoPoints": {"x": [0, 1, 1], "y": [0, 0, 1]}})
    # A click in event+select mode reports selectedData with one point and no range.
    assert not sel.is_box_or_lasso({"points": [{"customdata": _cd(1, "S0", 1)}]})
    assert not sel.is_box_or_lasso(None)


@pytest.mark.unit
def test_object_keys_payload_follows_the_contract_and_caps():
    payload = sel.object_keys_payload([("S0", 1, 2)], "panel-3")
    assert payload == {"keys": [["S0", 1, 2]], "source": "panel-3", "label": "1 object"}
    keys = [["S0", 1, i] for i in range(12)]
    capped = sel.object_keys_payload(keys, "chart", limit=5)
    assert capped["keys"] == keys[:5] and capped["label"] == "5 of 12 objects (capped)"
    assert sel.object_keys_payload([], "chart") is None
    # A sender that capped its keys already (the embedding panel) passes the selection's size.
    sent = sel.object_keys_payload(keys[:5], "embedding", total=12)
    assert sent["keys"] == keys[:5] and sent["label"] == "5 of 12 objects (capped)"
    assert sel.object_keys_payload(keys[:5], "embedding", total=3)["label"] == "5 objects"
    assert sel.capped_notice(12, limit=5).startswith("Selected 12 objects; the object selection keeps the first 5")
    assert sel.capped_notice(5, limit=5) is None
    assert sel.OBJECT_KEYS_MAX == 10_000


@pytest.mark.unit
def test_embedding_object_keys_follow_its_key_columns():
    payload = {
        "key_columns": ["dataset_id", "scene_key", "timepoint", "object_id"],
        "object_keys": [["d1", "S2", 1, 5], ["d1", "S2", 1.0, 5.0], ["d1", None, 1, 6], ["d1", "S0", 1]],
    }
    # dataset_id makes the scene composite: a scene key is only unique within its project
    # (regression: the dataset was dropped, so a comparison's key matched every project).
    assert sel.embedding_object_keys(payload) == [["d1::S2", 1, 5]]
    single = {"key_columns": ["scene_key", "timepoint", "object_id"], "object_keys": [["S2", 1, 5]]}
    assert sel.embedding_object_keys(single) == [["S2", 1, 5]]
    # A track or site selection publishes no object keys.
    assert sel.embedding_object_keys({"key_columns": [], "object_keys": [], "track_ids": [3]}) == []
    assert sel.embedding_object_keys(None) == []


@pytest.mark.unit
def test_embedding_selection_track_ids_only_for_the_rail_scene():
    payload = {"track_ids": [7, 3, 3], "scenes": ["S1"]}
    assert sel.embedding_selection_track_ids(payload, "S1", ["S0", "S1"]) == ["3", "7"]
    # Track ids are per scene: never applied to a different or to every scene.
    assert sel.embedding_selection_track_ids(payload, "S0", ["S0", "S1"]) == []
    assert sel.embedding_selection_track_ids(payload, None, ["S0", "S1"]) == []
    assert sel.embedding_selection_track_ids({"track_ids": [1], "scenes": ["S0", "S1"]}, "S0", ["S0", "S1"]) == []
    # A single-scene project has nothing to confuse.
    assert sel.embedding_selection_track_ids({"track_ids": [1], "scenes": ["S0"]}, None, ["S0"]) == ["1"]
    assert sel.embedding_selection_track_ids({"track_ids": [], "scenes": ["S0"]}, "S0", ["S0"]) == []


@pytest.mark.unit
def test_releases_embedding_tracks_only_while_dv_tracks_still_holds_them():
    assert sel.releases_embedding_tracks(["5", "2"], ["2", "5"]) is True
    assert sel.releases_embedding_tracks([5, 2], ["2", "5"]) is True
    # Another control picked tracks since (a click, a zone, a reset): not the embedding's to clear.
    assert sel.releases_embedding_tracks(["9"], ["2", "5"]) is False
    assert sel.releases_embedding_tracks([], ["2", "5"]) is False
    # The embedding set none.
    assert sel.releases_embedding_tracks(["2"], None) is False
    assert sel.releases_embedding_tracks(["2"], []) is False
    assert sel.releases_embedding_tracks(None, ["2"]) is False


@pytest.mark.unit
def test_selection_in_scene_needs_one_key_in_the_picked_scene():
    keys = {"keys": [["S0", 1, 2], ["S0", 1, 3]], "source": "chart", "label": "2 objects"}
    assert sel.selection_in_scene(keys, "S0") is True
    assert sel.selection_in_scene(keys, "Position_S0") is True  # compared as the store normalizes
    assert sel.selection_in_scene(keys, "S1") is False
    assert sel.selection_in_scene(keys, None) is True  # All scenes keeps every key
    assert sel.selection_in_scene(None, "S1") is True  # no selection: nothing to clear
    assert sel.selection_in_scene({"keys": [], "source": "chart"}, "S1") is False
    assert sel.selection_in_scene({"keys": [None, [], ["S1", 0, 1]]}, "S1") is True
    # An All-scenes lasso over two scenes still shows its objects in either one.
    assert sel.selection_in_scene({"keys": [["S0", 1, 2], ["S1", 1, 4]]}, "S1") is True
    # A comparison: the project counts when both values carry one.
    composite = {"keys": [["p1::S0", 1, 2]]}
    assert sel.selection_in_scene(composite, "p1::S0") is True
    assert sel.selection_in_scene(composite, "p2::S0") is False
    assert sel.selection_in_scene({"keys": [["S0", 1, 2]]}, "p2::S0") is True


@pytest.mark.unit
def test_napari_needs_one_scene():
    scenes = ["S0", "S1"]
    assert sel.napari_push_scene("S1", scenes) == "S1"
    assert sel.napari_push_scene(None, ["S0"]) == "S0"
    assert sel.napari_push_scene(None, scenes) is None
    assert sel.napari_scene_refusal("S1", scenes) is None
    assert "All scenes is active" in sel.napari_scene_refusal(None, scenes)
    assert sel.napari_button_props(None, scenes) == (True, sel.NAPARI_BUTTON_ALL_SCENES_LABEL)
    assert sel.napari_button_props("S0", scenes) == (False, sel.NAPARI_BUTTON_LABEL)
    # Before the filter state exists the button stays as built.
    assert sel.napari_button_props(None, scenes, state_ready=False) == (False, sel.NAPARI_BUTTON_LABEL)


@pytest.mark.unit
def test_napari_push_scene_takes_the_points_scene_under_all_scenes_and_never_all():
    scenes = ["L3::S0", "L3::S1", "L25::S0"]
    # The rail's scene wins; under All scenes the one scene the points name is opened.
    assert sel.napari_push_scene("L3::S1", scenes, ["L3::S1"]) == "L3::S1"
    assert sel.napari_push_scene(None, scenes, ["L25::S0"]) == "L25::S0"
    assert sel.napari_push_scene(ALL_SCENES, scenes, ["L25::S0", None]) == "L25::S0"
    # Points over several scenes, or none, give no scene: refused with the notice.
    assert sel.napari_push_scene(None, scenes, ["L3::S0", "L25::S0"]) is None
    assert sel.napari_push_scene(None, scenes, [None]) is None
    assert "All scenes is active" in sel.napari_scene_refusal(None, scenes, ["L3::S0", "L25::S0"])
    assert sel.napari_scene_refusal(None, scenes, ["L3::S0"]) is None
    # The picker's "All scenes" value is never a scene to push, whichever side it comes from.
    for rail, named in ((ALL_SCENES, []), (ALL_SCENES, [ALL_SCENES]), (None, [ALL_SCENES, ""])):
        assert sel.napari_push_scene(rail, scenes, named) is None
    assert sel.napari_push_scene(ALL_SCENES, ["S0"], [ALL_SCENES]) == "S0"


@pytest.mark.unit
def test_point_scene_reads_the_scene_slot():
    assert sel.point_scene({"customdata": _cd(1, "L3::S2", 9)}) == "L3::S2"
    assert sel.point_scene({"customdata": _cd(1, None, 9)}) is None
    assert sel.point_scene({"customdata": [5, 1]}) is None
    assert sel.point_scene(None) is None


@pytest.mark.unit
def test_click_object_focus_reads_the_clicked_point():
    click = {"points": [{"customdata": _cd(1, "S2", 44)}]}
    assert sel.click_object_focus(click) == {"scene": "S2", "timepoint": 1, "object_id": 44}
    assert sel.click_object_focus({"points": [{"customdata": [5, 1, None, 1.0]}]}) is None
    assert sel.click_object_focus(None) is None


# ------------------------------------------------------------------------------ the store, end to end
def _plate(root: Path) -> TrackDataStore:
    """An untracked two-scene single-timepoint plate: 3 objects in S0, 4 in S1."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 3 + ["S1"] * 4,
            "timepoint": [1] * 7,
            "object_id": [1, 2, 3, 1, 2, 3, 4],
            VOLUME: [10.0, 20.0, 30.0, 15.0, 25.0, 35.0, 45.0],
            FEAT: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    ).to_parquet(feat / "features.parquet")
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
def test_a_box_on_the_all_scenes_scatter_maps_to_the_stores_objects(tmp_path):
    """The chart's customdata carries every point's real key, across scenes (All scenes)."""
    from bfs2.ui.dashboard.chart_spec import query_for_spec

    store = _plate(tmp_path)
    spec = ChartSpec(chart_type="scatter", x=FEAT, y=VOLUME)
    df = query_for_spec(store, spec, ALL_SCENES, None, filter_spec=FilterSpec())
    fig = build_figure(df, spec)
    rows = [row for trace in fig.data if trace.customdata is not None for row in trace.customdata]
    # A box around the points with volume >= 25 (selectedData as the browser sends it).
    picked = _box(*[list(r) for r in rows if r[3] >= 25.0])
    keys = sel.selection_to_object_keys(picked)
    expected = store.get_object_rows([VOLUME, "scene_key"], spec=FilterSpec())
    expected = expected[expected[VOLUME] >= 25.0]
    assert sorted(map(tuple, keys)) == sorted(
        (str(s), int(t), int(o)) for s, t, o in expected[["scene_key", "timepoint", "object_id"]].to_numpy()
    )
    assert {k[0] for k in keys} == {"S0", "S1"}


# -------------------------------------------------------------------------------------- the callbacks
def _registered(output_part: str, input_key: str):
    """The latest registered callback writing ``output_part`` whose Inputs include ``input_key``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key in reversed(list(GLOBAL_CALLBACK_MAP)):
        entry = GLOBAL_CALLBACK_MAP[key]
        inputs = [f"{d['id']}.{d['property']}" for d in entry["inputs"]]
        if output_part in key and input_key in inputs:
            return entry["callback"].__wrapped__
    raise LookupError(f"no callback writes {output_part} from {input_key}")


def _dash_call(output_part: str, input_key: str, values: dict) -> dict:
    """Run the latest callback writing ``output_part`` from ``input_key`` as Dash does.

    Every Input and State is read from ``values`` by ``"id.prop"`` (``None`` when absent)
    and the outputs come back by ``"id.prop"``, so the call does not depend on how many
    States the callback declares.
    """
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key in reversed(list(GLOBAL_CALLBACK_MAP)):
        entry = GLOBAL_CALLBACK_MAP[key]
        inputs = [f"{d['id']}.{d['property']}" for d in entry["inputs"]]
        deps = [*inputs, *(f"{d['id']}.{d['property']}" for d in entry["state"])]
        if output_part in key and input_key in inputs:
            out = entry["callback"].__wrapped__(*(values.get(d) for d in deps))
            if not key.startswith(".."):
                return {key.split("@")[0]: out}
            names = [part.split("@")[0] for part in key.strip(".").split("...")]
            return dict(zip(names, out, strict=True))
    raise LookupError(f"no callback writes {output_part} from {input_key}")


def _with_trigger(fn, prop_id: str, value, *args):
    """Call a callback closure with ``ctx.triggered`` set to ``prop_id`` (outside a request)."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


def _state(scene) -> dict:
    return FilterState.from_controls(scene=scene).to_store()


@pytest.fixture
def plate_app(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.visualization import ipc

    root = tmp_path / "plate"
    app = build_dash_app(_plate(root), DashboardConfig(project_root=str(root), session_id=SESSION))
    # A live napari window, so a push writes a command instead of launching napari.
    ipc.write_heartbeat(root, SESSION, "napari")
    return root, app


def _napari_command(root: Path) -> dict | None:
    from bfs2.visualization import ipc

    return ipc.read_command(root, SESSION, "napari")


@needs_dash
@pytest.mark.unit
def test_a_chart_box_writes_object_keys_and_a_click_does_not(plate_app):
    from dash import no_update

    _root, _app = plate_app
    fn = _registered(f"{OBJECT_KEYS_ID}.data@", "dv-chart.selectedData")
    selected = _box(_cd(1, "S1", 2), _cd(1, "S0", 3))
    payload, children, hide = fn(selected, _state(ALL_SCENES))
    assert payload == {"keys": [["S1", 1, 2], ["S0", 1, 3]], "source": "chart", "label": "2 objects"}
    assert children is no_update and hide is no_update
    click = {"points": [{"customdata": _cd(1, "S1", 2)}]}
    assert fn(click, _state(ALL_SCENES)) == (no_update, no_update, no_update)


@needs_dash
@pytest.mark.unit
def test_a_capped_selection_says_so(plate_app, monkeypatch):
    monkeypatch.setattr(sel, "OBJECT_KEYS_MAX", 1)
    monkeypatch.setattr(sel.object_keys_payload, "__defaults__", (1, None))
    monkeypatch.setattr(sel.capped_notice, "__defaults__", (1,))
    fn = _registered(f"{OBJECT_KEYS_ID}.data@", "dv-chart.selectedData")
    payload, children, hide = fn(_box(_cd(1, "S1", 2), _cd(1, "S0", 3)), _state("S1"))
    assert payload["keys"] == [["S1", 1, 2]] and payload["label"] == "1 of 2 objects (capped)"
    assert children.startswith("Selected 2 objects") and hide is False


@needs_dash
@pytest.mark.unit
def test_a_panel_box_writes_object_keys_with_the_panel_as_source(plate_app):
    fn = _registered(f"{OBJECT_KEYS_ID}.data@", PANEL_SELECTED)
    selected = _box(_cd(1, None, 4))
    prop = json.dumps({"panel": "panel-3", "type": "dv-panel-graph"}, separators=(",", ":")) + ".selectedData"
    payload, _children, _hide = _with_trigger(fn, prop, selected, [selected], _state("S1"))
    # A point without a scene is in the one scene the rail shows.
    assert payload == {"keys": [["S1", 1, 4]], "source": "panel-3", "label": "1 object"}


def _embedding_payload(tracks=(), scenes=("S1",)):
    return {
        "source": "embedding",
        "panel": "panel-4",
        "unit": "object",
        "n": 2,
        "key_columns": ["scene_key", "timepoint", "object_id"],
        "object_keys": [["S1", 1, 2], ["S1", 1, 4]],
        "track_ids": list(tracks),
        "scenes": list(scenes),
    }


@needs_dash
@pytest.mark.unit
def test_an_embedding_selection_writes_keys_and_its_clear_removes_them(plate_app):
    from dash import no_update

    fn = _registered(f"{OBJECT_KEYS_ID}.data@", "dv-embed-selection.data")
    payload, tracks, _children, _hide, owned = fn(_embedding_payload(), None, _state("S1"), [], None)
    assert payload == {"keys": [["S1", 1, 2], ["S1", 1, 4]], "source": "embedding", "label": "2 objects"}
    assert tracks is no_update and owned is no_update  # untracked objects
    # Tracks of the scene the rail shows go to dv-tracks; tracks of another scene do not.
    assert fn(_embedding_payload(tracks=[5, 2]), None, _state("S1"), [], None)[1] == ["2", "5"]
    assert fn(_embedding_payload(tracks=[5]), None, _state("S0"), [], None)[1] is no_update
    # The panel's Clear (None) removes only a selection the embedding wrote.
    assert fn(None, {"keys": [], "source": "embedding"}, _state("S1"), [], None)[0] is None
    assert fn(None, {"keys": [], "source": "chart"}, _state("S1"), [], None)[0] is no_update


@needs_dash
@pytest.mark.unit
def test_an_embedding_clear_releases_the_tracks_it_set_and_no_others(plate_app):
    """W2-65: the embedding's Clear removed its object keys but left its tracks in dv-tracks.

    A selection in the rail's scene writes its objects AND their tracks; after Clear every
    chart stayed filtered to those tracks. Tracks another control has set since stay.
    """
    from dash import no_update

    def embed(payload, keys, tracks, owned):
        values = {
            "dv-embed-selection.data": payload,
            "dv-object-keys.data": keys,
            "dv-filter-state.data": _state("S1"),
            "dv-tracks.value": tracks,
            "dv-embed-tracks.data": owned,
        }
        return _dash_call(f"{OBJECT_KEYS_ID}.data@", "dv-embed-selection.data", values)

    selected = embed(_embedding_payload(tracks=[5, 2]), None, [], None)
    keys, tracks = selected["dv-object-keys.data"], selected["dv-tracks.value"]
    owned = selected.get("dv-embed-tracks.data")
    assert tracks == ["2", "5"]
    cleared = embed(None, keys, tracks, owned)
    assert cleared["dv-object-keys.data"] is None and cleared["dv-tracks.value"] == []
    assert owned == ["2", "5"] and cleared["dv-embed-tracks.data"] is None
    # A click isolated track 9 after the embedding selection: Clear leaves it selected.
    kept = embed(None, keys, ["9"], owned)
    assert kept["dv-object-keys.data"] is None and kept["dv-tracks.value"] is no_update
    # A Clear with nothing recorded changes none of them.
    idle = embed(None, None, ["9"], None)
    assert all(v is no_update for v in idle.values())


@needs_dash
@pytest.mark.unit
def test_a_scene_change_drops_an_object_selection_with_nothing_in_the_new_scene(plate_app):
    """W2-66: a lasso's object keys survived a scene change and the plots went empty.

    The store ANDs ``scene_key = <new scene>`` with the keys, which all name the old
    scene. A selection that still has objects in the new scene (an undo back to its
    scene, an All-scenes lasso) is kept.
    """
    from dash import no_update

    def change(scene, keys):
        values = {"dv-scene.value": scene, "dv-object-keys.data": keys}
        return _dash_call("dv-tracks.value@", "dv-scene.value", values)

    in_s0 = {"keys": [["S0", 1, 2]], "source": "chart", "label": "1 object"}
    cleared = {"dv-tracks.value": [], "dv-embed-tracks.data": None}
    assert change("S1", in_s0) == {**cleared, "dv-object-keys.data": None}
    assert change("S0", in_s0) == {**cleared, "dv-object-keys.data": no_update}
    assert change(ALL_SCENES, in_s0) == {**cleared, "dv-object-keys.data": no_update}
    assert change("S1", None) == {**cleared, "dv-object-keys.data": no_update}


@needs_dash
@pytest.mark.unit
def test_a_scene_change_drops_the_embeddings_claim_on_its_tracks(plate_app):
    """W5-14: track 2 picked through an embedding in S0 stayed recorded as the embedding's
    after a switch to S1, so its Clear removed track 2 the user then clicked in S1."""
    from dash import no_update

    def embed(payload, keys, tracks, owned, scene):
        values = {
            "dv-embed-selection.data": payload,
            "dv-object-keys.data": keys,
            "dv-filter-state.data": _state(scene),
            "dv-tracks.value": tracks,
            "dv-embed-tracks.data": owned,
        }
        return _dash_call(f"{OBJECT_KEYS_ID}.data@", "dv-embed-selection.data", values)

    payload = {**_embedding_payload(tracks=[2], scenes=("S0",)), "object_keys": [["S0", 1, 2]]}
    selected = embed(payload, None, [], None, "S0")
    keys, owned = selected["dv-object-keys.data"], selected["dv-embed-tracks.data"]
    assert selected["dv-tracks.value"] == owned == ["2"]
    values = {"dv-scene.value": "S1", "dv-object-keys.data": keys}
    switched = _dash_call("dv-tracks.value@", "dv-scene.value", values)
    keys = switched["dv-object-keys.data"]
    owned = switched.get("dv-embed-tracks.data", owned)
    assert switched["dv-tracks.value"] == [] and keys is None and owned is None
    # Track 2 clicked in S1, then the embedding's Clear: the S1 selection stays.
    cleared = embed(None, keys, ["2"], owned, "S1")
    assert cleared["dv-tracks.value"] is no_update


@needs_dash
@pytest.mark.unit
def test_a_capped_embedding_selection_keeps_its_whole_count(plate_app):
    # The embedding panel sends at most OBJECT_KEYS_MAX keys and n_keys for the rest, so the
    # chip and the notice still count every object drawn round.
    fn = _registered(f"{OBJECT_KEYS_ID}.data@", "dv-embed-selection.data")
    payload, _tracks, children, hide, _owned = fn(
        {**_embedding_payload(), "n": 69_438, "n_keys": 69_438}, None, _state("S1"), [], None
    )
    assert payload["keys"] == [["S1", 1, 2], ["S1", 1, 4]]
    assert payload["label"] == "2 of 69,438 objects (capped)"
    assert children.startswith("Selected 69,438 objects") and hide is False


@needs_dash
@pytest.mark.unit
def test_the_napari_button_is_disabled_on_all_scenes(plate_app):
    fn = _registered("dv-napari-btn.disabled", "dv-filter-state.data")
    assert fn(_state(ALL_SCENES)) == (True, sel.NAPARI_BUTTON_ALL_SCENES_LABEL, {})
    assert fn(_state("S0")) == (False, sel.NAPARI_BUTTON_LABEL, {"display": "none"})
    assert fn(None) == (False, sel.NAPARI_BUTTON_LABEL, {"display": "none"})


@needs_dash
@pytest.mark.unit
def test_the_napari_button_has_one_writer(plate_app):
    # Regression (wiring merge): the plate-dose rail and the selection module each wrote
    # dv-napari-btn.disabled, a duplicate Dash output; the selection callback owns it now.
    from dash._callback import GLOBAL_CALLBACK_MAP

    writers = [k for k in GLOBAL_CALLBACK_MAP if "dv-napari-btn.disabled" in k]
    assert len(writers) == 1 and "dv-napari-hint.style" in writers[0]


@needs_dash
@pytest.mark.unit
def test_the_napari_button_focuses_one_untracked_object_by_its_label(plate_app):
    root, _app = plate_app
    fn = _registered("dv-napari-btn.n_clicks", "dv-napari-btn.n_clicks")
    out = fn(1, {"points": [{"customdata": _cd(1, "S1", 3)}]}, _state("S1"))
    assert out[0] == 0
    command = _napari_command(root)
    assert command["track_ids"] == [] and command["object_id"] == 3
    assert (command["position"], command["timepoint"], command["zoom"]) == ("S1", 1, True)


@needs_dash
@pytest.mark.unit
def test_the_napari_button_refuses_a_selection_over_several_scenes_under_all_scenes(plate_app):
    root, _app = plate_app
    fn = _registered("dv-napari-btn.n_clicks", "dv-napari-btn.n_clicks")
    selected = {"points": [{"customdata": _cd(1, "S1", 3)}, {"customdata": _cd(1, "S0", 2)}]}
    _zero, children, hide = fn(1, selected, _state(ALL_SCENES))
    assert "All scenes is active" in children and hide is False
    assert _napari_command(root) is None
    # One object of one scene names its scene: that scene is opened, never the All value.
    fn(1, {"points": [{"customdata": _cd(1, "S1", 3)}]}, _state(ALL_SCENES))
    command = _napari_command(root)
    assert (command["position"], command["object_id"]) == ("S1", 3)


@needs_dash
@pytest.mark.unit
def test_a_double_click_on_an_untracked_point_focuses_its_label(plate_app):
    from dash import no_update

    root, _app = plate_app
    fn = _registered("dv-napari-dblclick-sink.data", "dv-napari-dblclick.data")
    click = {"points": [{"customdata": _cd(1, "S1", 4)}]}
    out = fn({"panel": "panel-chart", "n": 1}, click, VOLUME, [], [], _state("S1"))
    assert out == (no_update, no_update, no_update, no_update)
    command = _napari_command(root)
    assert (command["position"], command["object_id"], command["timepoint"]) == ("S1", 4, 1)
    assert command["track_ids"] == [] and command["select_cell"] is True


@needs_dash
@pytest.mark.unit
def test_a_double_click_on_all_scenes_opens_the_points_scene(plate_app):
    # Regression: under All scenes the double-click was refused although the point names
    # its scene; in a comparison that dropped every double-click push.
    from dash import no_update

    root, _app = plate_app
    fn = _registered("dv-napari-dblclick-sink.data", "dv-napari-dblclick.data")
    click = {"points": [{"customdata": _cd(1, "S1", 4)}]}
    out = fn({"panel": "panel-chart", "n": 1}, click, VOLUME, [], [], _state(ALL_SCENES))
    assert out == (no_update, no_update, no_update, no_update)
    command = _napari_command(root)
    assert (command["position"], command["object_id"], command["timepoint"]) == ("S1", 4, 1)


@needs_dash
@pytest.mark.unit
def test_a_double_click_without_a_scene_on_all_scenes_is_refused(plate_app):
    root, _app = plate_app
    fn = _registered("dv-napari-dblclick-sink.data", "dv-napari-dblclick.data")
    # A tracked point whose chart carries no scene (the 3-D track centroids): no scene to open.
    click = {"points": [{"customdata": [7, 1]}]}
    _sink, _highlight, children, hide = fn({"panel": "panel-chart", "n": 1}, click, VOLUME, [], [], _state(ALL_SCENES))
    assert "All scenes is active" in children and hide is False
    assert _napari_command(root) is None


@needs_dash
@pytest.mark.unit
def test_the_layout_holds_the_object_keys_store_and_the_notice(plate_app):
    from tests.test_ui.test_dashboard_split import _layout_ids

    _root, app = plate_app
    ids = _layout_ids(app.layout, set())
    assert {OBJECT_KEYS_ID, sel.NOTICE_ID, sel.EMBED_TRACKS_ID, "dv-embed-selection", "dv-embed-focus"} <= ids
