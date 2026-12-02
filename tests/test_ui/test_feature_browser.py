"""Feature browser: grouped, searchable picker over a project's feature columns.

The column names are the real ones from the 25-scene plate (gpu_ with the shared image
chain, cp_ without one, 90 Zernike moments per channel and compartment), so the
grouping, labels and search are checked against what users actually browse.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from bfs2.ui.dashboard import feature_browser as fb

pytestmark = pytest.mark.unit

_HAS_DASH = all(
    importlib.util.find_spec(m) is not None for m in ("dash", "dash_mantine_components", "dash_iconify", "plotly")
)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/iconify not installed (analytics extra)")

CHAIN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
GPU_MEAN_C1 = f"gpu_int_mean_C1_nuclei_{CHAIN}"
CP_MEAN_C1 = "cp_Intensity_MeanIntensity_C1_nuclei"
GPU_VOL_C0 = f"gpu_volume_um3_C0_nuclei_{CHAIN}"
ZERNIKE = [
    f"cp_Zernike_{n}_{m}_{ax}_C0_nuclei" for n in range(10) for m in range(n % 2, n + 1, 2) for ax in ("XY", "XZ")
]
COLUMNS = [
    GPU_VOL_C0,
    f"gpu_int_mean_C0_nuclei_{CHAIN}",
    GPU_MEAN_C1,
    f"gpu_volume_um3_C0_cell_{CHAIN}",
    "cp_Intensity_MeanIntensity_C0_nuclei",
    CP_MEAN_C1,
    "cp_Intensity_MeanIntensityEdge_C1_nuclei",
    "cp_Volume_um3_C0_nuclei",
    "cp_Solidity_C0_nuclei",
    "cp_NumberOfNeighbors_C0_nuclei",
    *ZERNIKE,
    "confidence",
]


@pytest.fixture
def index():
    return fb.build_index(COLUMNS)


# --------------------------------------------------------------------------- ids and labels


def test_fb_id_keeps_pattern_wildcards_unchanged():
    match = object()
    assert fb.fb_id("value", match)["pid"] is match
    assert fb.fb_id("item", "p", col="c") == {"type": "dvfb-item", "pid": "p", "col": "c"}


def test_display_labels_drop_the_image_chain():
    labels = fb.display_labels(COLUMNS)
    assert labels[GPU_VOL_C0].startswith("Volume · µm³ · C0 nuclei")
    assert all(CHAIN not in label for label in labels.values())


def test_display_labels_disambiguate_a_case_only_clash_by_source():
    labels = fb.display_labels(COLUMNS)
    assert labels[GPU_MEAN_C1] == "Mean intensity · C1 nuclei · GPU"
    assert labels[CP_MEAN_C1] == "Mean Intensity · C1 nuclei · CP"
    assert labels["cp_Intensity_MeanIntensityEdge_C1_nuclei"] == "Mean Intensity Edge · C1 nuclei"


# --------------------------------------------------------------------------- index and listing


def test_build_index_groups_compartment_channel_family(index):
    assert index.by_column[GPU_MEAN_C1].path == ("Nuclei", "C1", "Intensity")
    assert index.by_column["cp_Solidity_C0_nuclei"].path[:3] == ("Nuclei", "C0", "Morphology")
    assert index.by_column["confidence"].path == ("Classifier",)
    assert list(index.tree.children) == ["Nuclei", "Cell", "Classifier"]
    assert index.tree.count == len(COLUMNS)


def test_build_index_splits_a_large_family_into_sub_families(index):
    morphology = index.node(("Nuclei", "C0", "Morphology"))
    assert list(morphology.children) == ["Zernike", "General"]
    assert morphology.children["Zernike"].count == len(ZERNIKE)
    assert index.by_column[GPU_VOL_C0].path == ("Nuclei", "C0", "Morphology", "General")


def test_build_index_leaf_label_drops_the_location(index):
    entry = index.by_column[GPU_MEAN_C1]
    assert entry.leaf_label == "Mean intensity · GPU"


def test_browse_view_root_lists_top_groups_with_counts(index):
    view = fb.browse_view(index)
    assert view.path == ()
    assert [(name, count) for name, _, count in view.groups] == [
        ("Nuclei", len(COLUMNS) - 2),
        ("Cell", 1),
        ("Classifier", 1),
    ]
    assert fb.count_text(view) == f"{len(COLUMNS):,} features"
    assert fb.first_pick(view) is None


def test_browse_view_descends_levels_with_a_single_child(index):
    view = fb.browse_view(index, path=["Cell"])
    assert view.path == ("Cell", "C0", "Morphology")
    assert [e.column for e in view.items] == [f"gpu_volume_um3_C0_cell_{CHAIN}"]


def test_browse_view_ignores_an_unknown_path_part(index):
    view = fb.browse_view(index, path=["Nuclei", "C9"])
    assert view.path == ("Nuclei",)
    assert index.node(("Nuclei", "C9")) is None


def test_browse_view_search_finds_gpu_and_cp_mean_intensity(index):
    view = fb.browse_view(index, query="nuc mean C1")
    columns = [e.column for e in view.items]
    assert columns[:2] == [GPU_MEAN_C1, CP_MEAN_C1]
    assert view.searching
    assert fb.first_pick(view) == GPU_MEAN_C1
    assert fb.count_text(view) == "3 matches"


def test_browse_view_search_is_scoped_to_the_path(index):
    everywhere = fb.browse_view(index, query="mean")
    in_c0 = fb.browse_view(index, query="mean", path=["Nuclei", "C0"])
    assert {e.column for e in in_c0.items} < {e.column for e in everywhere.items}
    assert all(e.path[:2] == ("Nuclei", "C0") for e in in_c0.items)


def test_browse_view_caps_items_and_reports_the_total(index):
    view = fb.browse_view(index, query="zernike", limit=10)
    assert len(view.items) == 10 and view.total == len(ZERNIKE)
    assert fb.count_text(view) == f"Showing 10 of {len(ZERNIKE)} matches — type to narrow"
    leaf = fb.browse_view(index, path=["Nuclei", "C0", "Morphology", "Zernike"], limit=5)
    assert fb.count_text(leaf) == f"Showing 5 of {len(ZERNIKE)} features — type to narrow"


def test_count_text_single_match_and_single_feature(index):
    assert fb.count_text(fb.browse_view(index, query=GPU_MEAN_C1)) == "1 match"
    assert fb.count_text(fb.browse_view(index, path=["Classifier"])) == "1 feature"


def test_browse_view_favourites_and_recent_keep_memory_order(index):
    memory = {"fav": [CP_MEAN_C1, "gone_column", GPU_MEAN_C1], "recent": [GPU_VOL_C0]}
    fav = fb.browse_view(index, scope="fav", memory=memory)
    assert [e.column for e in fav.items] == [CP_MEAN_C1, GPU_MEAN_C1]
    searched = fb.browse_view(index, scope="fav", memory=memory, query="CP")
    assert [e.column for e in searched.items] == [CP_MEAN_C1]
    assert [e.column for e in fb.browse_view(index, scope="recent", memory=memory).items] == [GPU_VOL_C0]


# --------------------------------------------------------------------------- memory and selection


def test_update_recent_moves_to_front_dedupes_and_caps():
    memory = {"recent": ["a", "b", "c"], "fav": ["x"]}
    assert fb.update_recent(memory, "b")["recent"] == ["b", "a", "c"]
    assert fb.update_recent(memory, "z", limit=2) == {"fav": ["x"], "recent": ["z", "a"]}
    assert fb.update_recent(None, "a") == {"fav": [], "recent": ["a"]}


def test_toggle_favourite_adds_then_removes():
    once = fb.toggle_favourite({"fav": ["a"]}, "b")
    assert once["fav"] == ["a", "b"]
    assert fb.toggle_favourite(once, "a")["fav"] == ["b"]


def test_toggle_multi_adds_and_removes_columns():
    assert fb.toggle_multi(None, "a") == ["a"]
    assert fb.toggle_multi(["a", "b"], "a") == ["b"]
    assert fb.toggle_multi("a", "b") == ["a", "b"]


def test_picked_event_is_new_even_for_the_same_column():
    first = fb.picked_event(None, "a")
    assert first == {"column": "a", "n": 1}
    assert fb.picked_event(first, "a") == {"column": "a", "n": 2}


def test_trigger_text_for_single_and_multi(index):
    assert fb.trigger_text(None, index, multi=False, placeholder="Pick") == ("Pick", "")
    assert fb.trigger_text(GPU_MEAN_C1, index, multi=False, placeholder="Pick") == (
        "Mean intensity · C1 nuclei · GPU",
        GPU_MEAN_C1,
    )
    assert fb.trigger_text("unknown_col", index, multi=False, placeholder="Pick") == ("unknown_col", "unknown_col")
    assert fb.trigger_text([], index, multi=True, placeholder="Pick") == ("Pick", "")
    assert fb.trigger_text([CP_MEAN_C1], index, multi=True, placeholder="Pick")[0] == "Mean Intensity · C1 nuclei · CP"
    text, tip = fb.trigger_text(ZERNIKE[:25], index, multi=True, placeholder="Pick")
    assert text == "25 features selected" and tip.endswith("... and 5 more")


# --------------------------------------------------------------------------- wiring


class _FakeStore:
    def numeric_feature_columns(self):
        return [*COLUMNS, "cp_NeighborLabelIDs_C0_nuclei"]

    def all_columns(self):
        return ["scene_id", "object_id", *self.numeric_feature_columns(), "predicted_class"]


def test_wiring_from_ctx_resolves_column_sources():
    wiring = fb.wiring_from_ctx(SimpleNamespace(store=_FakeStore()))
    numeric = wiring.columns("numeric")
    assert "cp_NeighborLabelIDs_C0_nuclei" not in numeric and GPU_MEAN_C1 in numeric
    profile = wiring.columns("profile")
    assert "confidence" not in profile and GPU_MEAN_C1 in profile
    assert "scene_id" in wiring.columns("all")
    assert "confidence" not in wiring.columns("measurement")
    assert wiring.browse_targets == ()


def test_wiring_without_a_store_lists_nothing():
    assert fb.wiring_from_ctx(SimpleNamespace()).columns("numeric") == []


# --------------------------------------------------------------------------- components and callbacks


def _find(component, comp_id):
    if getattr(component, "id", None) == comp_id:
        return component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and hasattr(child, "to_plotly_json"):
            found = _find(child, comp_id)
            if found is not None:
                return found
    return None


@needs_dash
def test_feature_browser_component_ids_are_stable_and_namespaced():
    root = fb.feature_browser("p1", label="Y", multi=True, value="a", source="profile")
    assert root.id == {"type": "dvfb-root", "pid": "p1"}
    for kind in ("value", "picked", "memory", "path", "config", "popover", "search", "scope", "results"):
        assert _find(root, fb.fb_id(kind, "p1")) is not None, kind
    assert _find(root, fb.fb_id("value", "p1")).data == ["a"]
    config = _find(root, fb.fb_id("config", "p1")).data
    assert config["multi"] is True and config["source"] == "profile"
    assert _find(root, fb.fb_id("select-shown", "p1")) is not None
    action = fb.feature_browser("p2", show_value=False, button_text="Add")
    assert _find(action, fb.fb_id("select-shown", "p2")) is None
    assert _find(action, fb.fb_id("trigger", "p2")).children == "Add"


@needs_dash
def test_feature_browser_stores_start_non_null_and_the_trigger_shows_the_selection():
    # A dcc.Store mounted with data=None reports a change at page load, which ran the
    # instance's callbacks for nothing; nothing picked is "" ([] when multi) and no event {}.
    single = fb.feature_browser("p3")
    assert _find(single, fb.fb_id("value", "p3")).data == ""
    assert _find(single, fb.fb_id("picked", "p3")).data == {}
    assert _find(single, fb.fb_id("memory", "p3")).data == {}
    assert _find(single, fb.fb_id("trigger", "p3")).children == "Choose a feature"
    assert _find(fb.feature_browser("p4", multi=True), fb.fb_id("value", "p4")).data == []
    # A preset value is shown from the start (the trigger callback only follows later changes).
    chosen = fb.feature_browser("p5", value=GPU_MEAN_C1)
    assert _find(chosen, fb.fb_id("trigger", "p5")).children == "Mean intensity · C1 nuclei"
    assert _find(chosen, fb.fb_id("trigger-wrap", "p5")).title == GPU_MEAN_C1
    assert fb.picked_event({}, "a") == {"column": "a", "n": 1}


@needs_dash
def test_feature_browser_rejects_an_unknown_source():
    with pytest.raises(ValueError, match="Unknown feature source"):
        fb.feature_browser("p", source="everything")


@needs_dash
def test_components_build_one_button_per_browse_target():
    from dash import Output

    ctx = SimpleNamespace(store=_FakeStore(), browse_targets={"x-browse": Output("x", "value")})
    built = fb.components(ctx)
    assert [c.id for c in built] == [{"type": "dvfb-root", "pid": "x-browse"}]
    assert fb.components(SimpleNamespace(store=_FakeStore())) == []


def _app_with_browser():
    from dash import Dash, Output

    app = Dash(__name__)
    ctx = SimpleNamespace(store=_FakeStore(), browse_targets={"y-browse": Output("y", "value")})
    fb.register(app, ctx)
    return app


def _callback(app, *parts):
    # The browser registers on Dash's global registry, like every dashboard module.
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if all(p in k for p in parts))
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _call(fn, trigger_id, prop, value, *args):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    prop_id = f"{json.dumps(trigger_id, sort_keys=True) if isinstance(trigger_id, dict) else trigger_id}.{prop}"
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@needs_dash
def test_register_is_idempotent_per_app():
    from dash import Output
    from dash._callback import GLOBAL_CALLBACK_LIST, GLOBAL_CALLBACK_MAP

    n0 = len(GLOBAL_CALLBACK_LIST)
    app = _app_with_browser()
    n = len(GLOBAL_CALLBACK_LIST)
    assert n > n0 and any('"dvfb-results"' in k for k in GLOBAL_CALLBACK_MAP)
    fb.register(app, SimpleNamespace(store=_FakeStore()))
    assert len(GLOBAL_CALLBACK_LIST) == n
    # The same target again adds nothing; a new one is wired on the next call.
    targets = {"y-browse": Output("y", "value"), "z-browse": (Output("z", "value"), "append")}
    fb.register(app, SimpleNamespace(store=_FakeStore(), browse_targets=targets))
    assert len(GLOBAL_CALLBACK_LIST) == n + 1


@needs_dash
def test_render_callback_lists_nothing_while_closed_and_groups_when_open():
    app = _app_with_browser()
    render = _callback(app, '"dvfb-results"')
    config = {"source": "numeric", "multi": False, "show_value": True, "max_items": 50}
    root = fb.fb_id("root", "p")
    assert render("", "all", [], None, None, False, config, root) == ([], [], "")
    results, crumbs, count = render("", "all", [], None, None, True, config, root)
    assert count == f"{len(COLUMNS):,} features"
    group_ids = [r.children.id for r in results]
    assert group_ids[0]["type"] == "dvfb-group" and json.loads(group_ids[0]["path"]) == ["Nuclei"]
    assert crumbs  # breadcrumb row
    results, _, count = render("nuc mean C1", "all", [], {"fav": [GPU_MEAN_C1]}, GPU_MEAN_C1, True, config, root)
    assert count == "3 matches"
    first = results[0]
    assert first.to_plotly_json()["props"]["data-fb-col"] == GPU_MEAN_C1
    navlink = first.children[0].children
    assert navlink.active is True
    star = first.children[1]
    assert star.color == "yellow"
    # inside a group: breadcrumbs per level, location-free labels, and an action
    # browser (show_value False) never marks its last pick as selected
    action = {**config, "show_value": False}
    results, crumbs, _ = render("", "all", ["Nuclei", "C1", "Intensity"], None, GPU_MEAN_C1, True, action, root)
    crumb_ids = [c.id for c in crumbs[0].children if getattr(c, "id", None)]
    assert [json.loads(i["path"]) for i in crumb_ids][-1] == ["Nuclei", "C1", "Intensity"]
    navlink = results[0].children[0].children
    assert navlink.label == "Mean intensity · GPU" and navlink.active is False


@needs_dash
def test_render_callback_reports_no_match():
    app = _app_with_browser()
    render = _callback(app, '"dvfb-results"')
    results, crumbs, count = render("zzzz", "fav", [], None, None, True, {"source": "numeric"}, fb.fb_id("root", "p"))
    assert results[0].children == "No features match." and crumbs == [] and count == "0 matches"


@needs_dash
def test_navigate_callback_follows_groups_and_crumbs():
    from dash import no_update

    app = _app_with_browser()
    nav = _callback(app, '"dvfb-path"')
    gid = fb.fb_id("group", "p", path=json.dumps(["Nuclei", "C1"]))
    assert _call(nav, gid, "n_clicks", 1, [1], []) == ["Nuclei", "C1"]
    assert _call(nav, gid, "n_clicks", None, [None], []) is no_update


@needs_dash
def test_pick_callback_single_star_submit_and_multi():
    from dash import no_update

    app = _app_with_browser()
    pick = _callback(app, '"dvfb-value"}.data', '"dvfb-picked"')
    single = {"source": "numeric", "multi": False}
    item = fb.fb_id("item", "p", col=CP_MEAN_C1)
    value, picked, memory, opened, search = _call(
        pick, item, "n_clicks", 1, [1], [], None, "q", "all", [], None, None, None, single
    )
    assert (value, opened, search) == (CP_MEAN_C1, False, "")
    assert picked == {"column": CP_MEAN_C1, "n": 1} and memory["recent"] == [CP_MEAN_C1]

    star = fb.fb_id("star", "p", col=CP_MEAN_C1)
    out = _call(pick, star, "n_clicks", 1, [], [1], None, "", "all", [], None, None, None, single)
    assert out[2]["fav"] == [CP_MEAN_C1] and out[0] is no_update

    submit = fb.fb_id("search", "p")
    out = _call(pick, submit, "n_submit", 1, [], [], 1, "nuc mean C1", "all", [], None, None, None, single)
    assert out[0] == GPU_MEAN_C1
    out = _call(pick, submit, "n_submit", 2, [], [], 2, "", "all", [], None, None, None, single)
    assert out == (no_update,) * 5  # only groups listed: nothing to pick

    multi = {"source": "numeric", "multi": True}
    out = _call(pick, item, "n_clicks", 1, [1], [], None, "", "all", [], [GPU_MEAN_C1], None, None, multi)
    assert out[0] == [GPU_MEAN_C1, CP_MEAN_C1] and out[3] is no_update

    assert (
        _call(pick, item, "n_clicks", None, [None], [], None, "", "all", [], None, None, None, single)
        == (no_update,) * 5
    )


@needs_dash
def test_multi_actions_select_shown_clear_and_done():
    from dash import no_update

    app = _app_with_browser()
    actions = _callback(app, '"dvfb-value"}.data@', '"dvfb-popover"}.opened@')
    cfg = {"source": "numeric", "multi": True}
    shown = fb.fb_id("select-shown", "p")
    value, opened = _call(actions, shown, "n_clicks", 1, 1, None, None, "nuc mean C1", "all", [], ["x"], None, cfg)
    assert value == ["x", GPU_MEAN_C1, CP_MEAN_C1, "cp_Intensity_MeanIntensityEdge_C1_nuclei"] and opened is no_update
    assert _call(actions, fb.fb_id("clear", "p"), "n_clicks", 1, None, 1, None, "", "all", [], ["x"], None, cfg) == (
        [],
        no_update,
    )
    assert _call(actions, fb.fb_id("done", "p"), "n_clicks", 1, None, None, 1, "", "all", [], [], None, cfg) == (
        no_update,
        False,
    )
    assert _call(actions, shown, "n_clicks", None, None, None, None, "", "all", [], [], None, cfg) == (
        no_update,
        no_update,
    )


@needs_dash
def test_trigger_callback_shows_the_selection():
    from dash import no_update

    app = _app_with_browser()
    trigger = _callback(app, '"dvfb-trigger"}.children')
    cfg = {"source": "numeric", "multi": False, "show_value": True, "placeholder": "Pick"}
    assert trigger(GPU_MEAN_C1, cfg) == ("Mean intensity · C1 nuclei · GPU", GPU_MEAN_C1)
    assert trigger(None, {**cfg, "show_value": False}) == (no_update, no_update)


@needs_dash
def test_browse_target_receives_the_picked_column():
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _app_with_browser()
    key = next(k for k in reversed(GLOBAL_CALLBACK_MAP) if k.startswith("y.value"))
    to_target = GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__
    assert to_target({"column": GPU_MEAN_C1, "n": 1}) == GPU_MEAN_C1
    assert to_target(None) is no_update


@needs_dash
def test_append_target_adds_the_pick_to_a_multi_select_once():
    from dash import no_update

    assert fb.append_pick(["a"], {"column": "b", "n": 1}) == ["a", "b"]
    assert fb.append_pick(["a", "b"], {"column": "b", "n": 2}) == ["a", "b"]
    assert fb.append_pick(None, {"column": "b", "n": 1}) == ["b"]
    assert fb.append_pick("a", {"column": "b", "n": 1}) == ["a", "b"]
    assert fb.append_pick(["a"], None) is no_update
    assert fb.append_pick_callback({"column": "c", "n": 1}, ["a"]) == ["a", "c"]


# A minimal DOM for the keyboard handler: elements with attributes, a parent chain and
# the attribute selectors (``[name]`` / ``[name="value"]``) it queries.
_FAKE_DOM_JS = """
function El(tag, attrs, parent) {
    this.tagName = tag; this.attrs = attrs || {}; this.parent = parent || null; this.children = [];
    this.style = {}; this.clicks = 0; this.type = this.attrs.type || (tag === 'INPUT' ? 'text' : undefined);
    if (parent) { parent.children.push(this); }
}
El.prototype.getAttribute = function (k) { return k in this.attrs ? this.attrs[k] : null; };
El.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
El.prototype.matches = function (sel) {
    const body = sel.slice(1, -1).split('=');
    const name = body[0];
    return name in this.attrs && (body.length === 1 || JSON.stringify(this.attrs[name]) === body[1]);
};
El.prototype.closest = function (sel) {
    let e = this;
    while (e) { if (e.matches(sel)) { return e; } e = e.parent; }
    return null;
};
El.prototype.querySelectorAll = function (sel) {
    const out = [];
    (function walk(n) { n.children.forEach(function (c) { if (c.matches(sel)) { out.push(c); } walk(c); }); })(this);
    return out;
};
El.prototype.querySelector = function (sel) { return this.querySelectorAll(sel)[0] || null; };
El.prototype.click = function () { this.clicks += 1; };
const handlers = [];
var document = {addEventListener: function (_type, fn) { handlers.push(fn); }, querySelector: function () { return null; }};
var window = {dash_clientside: {no_update: {nu: 1}}};
function setTimeout() {}
"""

_KEYS_SCENARIO_JS = """
install([], {pid: 'p'});
const panel = new El('DIV', {'data-fb-panel': 'p'});
const search = new El('INPUT', {}, panel);
const scope = new El('INPUT', {type: 'radio'}, panel);
const row = new El('DIV', {'data-fb-item': 'item'}, panel);
const pick = new El('A', {'data-fb-pick': '1'}, row);
const star = new El('BUTTON', {}, row);
const done = new El('BUTTON', {}, panel);
function press(key, target) {
    const ev = {key: key, target: target, prevented: false};
    ev.preventDefault = function () { ev.prevented = true; };
    ev.stopPropagation = function () {};
    handlers.forEach(function (h) { h(ev); });
    return ev.prevented;
}
const out = {};
out.done = [press('Enter', done), pick.clicks];
out.star = [press('Enter', star), pick.clicks];
out.result = [press('Enter', pick), pick.clicks];
out.scope_arrow = press('ArrowDown', scope);
out.search = [press('Enter', search), pick.clicks];
out.search_arrow = press('ArrowDown', search);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the clientside JS")
def test_keyboard_enter_on_a_button_is_left_to_the_button(tmp_path):
    """W2-63: Enter on Done or Clear (or a star) clicked the highlighted result instead.

    The capture-phase handler took every Enter inside the panel, so in a multi-select
    picker Enter on Done toggled a feature rather than closing the picker. Only the
    search box drives the highlight; every other control keeps its own keys.
    """
    script = tmp_path / "keys.js"
    script.write_text(
        f"{_FAKE_DOM_JS}\nconst install = {fb._KEYBOARD_JS};\n{_KEYS_SCENARIO_JS}",
        encoding="utf-8",
    )
    result = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    assert result == {
        "done": [False, 0],
        "star": [False, 0],
        "result": [False, 0],  # a focused result is clicked by the browser itself
        "scope_arrow": False,
        "search": [True, 1],
        "search_arrow": True,
    }
