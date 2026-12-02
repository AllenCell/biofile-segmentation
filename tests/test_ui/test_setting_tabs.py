"""Every setting on a tabbed page maps to the tab that draws it, read from the pages' own source.

A setting Claude changed on a tab the page was not showing changed out of the user's sight (a
label-free setting while Preprocessing showed Black Reference). The map is derived from the page
modules' AST, so these tests check it against the pages rather than against a hand-written list.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.ui.streamlit_app import setting_tabs
from bfs2.ui.streamlit_app.setting_tabs import (
    TABBED_PAGES,
    SettingTab,
    page_tabs,
    setting_tab,
    setting_tab_map,
    tab_for_changes,
)

pytestmark = pytest.mark.unit

PAGES_DIR = Path(setting_tabs.__file__).resolve().parent / "pages"
REGISTERED = {row["Parameter"] for row in DEFAULT_PARAMS}


def test_every_tab_set_on_every_page_is_keyed_so_a_tab_can_be_opened():
    for page_file in sorted(PAGES_DIR.glob("*.py")):
        for call in ast.walk(ast.parse(page_file.read_text(encoding="utf-8"))):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "tabs":
                keywords = {k.arg: k.value for k in call.keywords}
                assert "key" in keywords, f"{page_file.name}:{call.lineno} st.tabs has no key: no tab can be opened"
                on_change = keywords.get("on_change")
                assert isinstance(on_change, ast.Constant) and on_change.value == "rerun", page_file.name
    assert {page for page, _labels in page_tabs().values()} == set(TABBED_PAGES.values())


def _helpers_called(module, nodes) -> set[str]:
    """Functions of ``module`` the calls in ``nodes`` reach, following calls between its functions."""
    found: set[str] = set()
    stack = [c.func.id for c in nodes if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
    while stack:
        name = stack.pop()
        if name in module.functions and name not in found:
            found.add(name)
            stack += [
                c.func.id
                for c in ast.walk(module.functions[name])
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            ]
    return found


def _drawn_only_outside_tabs(module, owners) -> set[str]:
    """Helpers a tab-owning page function calls above or below its tabs and never from inside them
    (the Track page's Dataset section, for example)."""
    inside: list[ast.AST] = []
    outside: list[ast.AST] = []
    for name, blocks in owners.items():
        in_tabs = {id(n) for block in blocks for n in ast.walk(block)}
        for node in ast.walk(module.functions[name]):
            (inside if id(node) in in_tabs else outside).append(node)
    return _helpers_called(module, outside) - _helpers_called(module, inside) - set(owners)


def test_every_tabbed_widget_key_maps_to_a_real_tab_of_its_page():
    """Each registered ``sm`` widget in a tabbed page module maps to one of that page's tab labels,
    unless the page function draws it outside its tabs (above or below them, itself or through a
    helper only called there)."""
    labels_by_page = {page: set(labels) for page, labels in page_tabs().values()}
    checked = 0
    for stem in TABBED_PAGES:
        module = setting_tabs._module((PAGES_DIR / f"{stem}.py").resolve())
        assert module is not None
        owners = {func.name: blocks for _key, _labels, blocks, func in setting_tabs._tab_blocks(module)}
        untabbed = _drawn_only_outside_tabs(module, owners)
        for name, func in module.functions.items():
            if name in untabbed:
                continue
            loops = setting_tabs._loop_values(module, func)
            inside = {id(n) for blocks in owners.get(name, []) for n in ast.walk(blocks)}
            for call in (n for n in ast.walk(func) if isinstance(n, ast.Call)):
                for key in setting_tabs._widget_settings(call, loops) or []:
                    if key not in REGISTERED or (name in owners and id(call) not in inside):
                        continue
                    tab = setting_tab(key)
                    assert tab is not None, f"{stem}.{name} draws {key} but no tab maps it"
                    assert tab.label in labels_by_page[tab.page], (key, tab)
                    checked += 1
    assert checked > 300, "the walk found the pages' widgets"


@pytest.mark.parametrize(
    ("setting", "page", "label"),
    [
        ("label_free_enabled", "preprocessing", "Label-Free Prediction"),
        ("lf_nuclei_channel_index", "preprocessing", "Label-Free Prediction"),  # saved by that tab
        ("denoise_method", "preprocessing", "Denoise"),
        ("const_ch0_raw_max", "preprocessing", "Denoise"),  # an f-string key
        ("pipeline_run_segment", "pipeline", "Pipeline Steps"),  # a loop over the steps
        ("pipeline_use_gpu", "pipeline", "Run Pipeline"),
        ("pipeline_selected_scenes", "pipeline", "Data Selection"),  # an st.multiselect that saves itself
        ("track_search_radius_um", "tracking", "Linking"),
    ],
)
def test_known_settings_map_to_the_tab_that_draws_them(setting, page, label):
    tab = setting_tab(setting)
    assert tab is not None and (tab.page, tab.label) == (page, label)
    assert tab.tabs_key in page_tabs() and label in page_tabs()[tab.tabs_key][1]


def test_the_track_pages_dataset_section_opens_the_track_page_without_a_tab():
    """The bead switch sits in the Dataset section above the Track page's tabs (#815): Claude opens the
    page and leaves the tab alone, and the walk does not mistake the section for part of a tab."""
    from bfs2.ui.assistant.tools import setting_view

    module = setting_tabs._module((PAGES_DIR / "track.py").resolve())
    owners = {func.name: blocks for _key, _labels, blocks, func in setting_tabs._tab_blocks(module)}
    assert {"render_dataset_section", "_render_bead_switch"} <= _drawn_only_outside_tabs(module, owners)
    assert "render_linking_tab" not in _drawn_only_outside_tabs(module, owners)
    assert setting_tab("track_bead_filter") is None
    assert setting_view("track_bead_filter") == ("tracking", None)
    assert setting_view("track_search_radius_um") == ("tracking", ("track_tab", "Linking"))


def test_the_owning_page_wins_over_a_tab_on_another_page():
    from bfs2.ui.assistant.tools import setting_view

    assert setting_tab("raw") == SettingTab("pipeline", "pipeline_tab", "Data Selection")
    assert setting_view("raw") == ("load_data", None), "Load Data owns the input; it has no tabs"
    assert setting_view("label_free_enabled") == ("preprocessing", ("preprocessing_tab", "Label-Free Prediction"))
    assert setting_view("not_a_setting") == (None, None)


def test_tab_for_changes_opens_the_tab_holding_most_of_them():
    changed = {"denoise_method", "denoise_enabled", "label_free_enabled", "seg_nuclei_min_size"}
    assert tab_for_changes(changed, "preprocessing").label == "Denoise"
    assert tab_for_changes({"label_free_enabled"}, "preprocessing").label == "Label-Free Prediction"
    assert tab_for_changes({"label_free_enabled"}, "segmentation") is None
    assert len(setting_tab_map()) > 400


# ---------------------------------------------------------------- applying settings one tab at a time
def test_propose_opens_each_settings_page_and_tab_before_applying_it(tmp_path):
    pytest.importorskip("mcp")
    from bfs2.config.params_io import ensure_default_params, load_params_csv
    from bfs2.ui.assistant.session import AssistantSession
    from bfs2.ui.assistant.tools import AssistantTools, ParamChange

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    tools = AssistantTools(session, request_id=lambda: None)
    seen: list[tuple] = []
    drawn: list[tuple] = []
    stop = threading.Event()

    landed_while_drawing: list[str] = []

    def bfs_tab() -> None:
        """A BFS tab: its watcher polls every 50 ms and reruns the app when Claude opened a page or
        saved settings; a run takes the page and tab, reloads the CSV, then spends 300 ms drawing it."""
        showing = None
        last_revision = -1
        while not stop.is_set():
            session.mark_tab_polled()
            if not session.navigation_waiting() and session.params_revision == last_revision:
                time.sleep(0.05)
                continue
            page, tab = session.take_navigation_with_tab()
            revision = last_revision = session.params_revision
            params = load_params_csv(csv)
            if page:
                showing = (page, tab)
                seen.append((page, tab, params["label_free_enabled"], params["seg_nuclei_min_size"]))
            drawn.append((showing, params["label_free_enabled"]))
            time.sleep(0.3)  # drawing the page's widgets with ``params``
            if load_params_csv(csv) != params:
                # Written while the page drew: its widgets mounted with the old values.
                landed_while_drawing.append(str(showing))
            session.mark_tab_drawn(revision)

    def claude_window() -> None:
        """The Claude window polls far more often, and must not count as the BFS tab drawing a change."""
        while not stop.is_set():
            session.mark_tab_polled()
            time.sleep(0.01)

    session.mark_tab_polled()
    thread = threading.Thread(target=bfs_tab, daemon=True)
    window = threading.Thread(target=claude_window, daemon=True)
    window.start()
    thread.start()
    try:
        out = tools.bfs_propose_params(
            [
                ParamChange(name="seg_nuclei_min_size", value=40, reason="r", evidence="user"),
                ParamChange(name="label_free_enabled", value=True, reason="r", evidence="user"),
            ]
        )
    finally:
        stop.set()
        thread.join(5)
        window.join(5)
    assert out["ok"], out
    pages = [(page, tab) for page, tab, _lf, _size in seen]
    assert pages[:2] == [
        ("preprocessing", ("preprocessing_tab", "Label-Free Prediction")),
        ("segmentation", ("segment_tab", "Input & Model")),
    ], "pipeline order, one tab at a time"
    first, second = seen[0], seen[1]
    assert first[2].lower() != "true" and first[3] != "40", "the tab opens before the change lands"
    assert second[2].lower() == "true" and second[3] != "40", "one tab's change lands before the next tab opens"
    assert load_params_csv(csv)["seg_nuclei_min_size"] == "40"
    label_free_tab = ("preprocessing", ("preprocessing_tab", "Label-Free Prediction"))
    assert (label_free_tab, "True") in drawn, "the BFS tab drew the label-free change on its own tab"
    assert not landed_while_drawing, "a change landed while the tab was still drawing the page it opened"


def test_a_setting_the_bfs_tab_writes_back_is_applied_again_and_reported(tmp_path):
    """Seen live: a page's widget resent the value it showed before Claude's change, a second after the
    tool had reported it applied, and the saved input went back to the old one."""
    pytest.importorskip("mcp")
    from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
    from bfs2.ui.assistant.session import AssistantSession
    from bfs2.ui.assistant.tools import AssistantTools, ParamChange

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    tools = AssistantTools(session, request_id=lambda: None)
    stop = threading.Event()
    echoes: list[str] = []

    def bfs_tab() -> None:
        """Reruns on each change; the first rerun after Claude's change resends the old widget value."""
        last_revision = -1
        shown = load_params_csv(csv)["seg_nuclei_min_size"]
        while not stop.is_set():
            session.mark_tab_polled()
            if not session.navigation_waiting() and session.params_revision == last_revision:
                time.sleep(0.05)
                continue
            session.take_navigation_with_tab()
            revision = last_revision = session.params_revision
            saved = load_params_csv(csv)["seg_nuclei_min_size"]
            if saved != shown and not echoes:
                echoes.append(shown)  # the widget's on_change writes what the page showed
                update_params_in_csv(csv, {"seg_nuclei_min_size": shown})
                saved = shown
            shown = saved
            time.sleep(0.05)
            session.mark_tab_drawn(revision)

    session.mark_tab_polled()
    thread = threading.Thread(target=bfs_tab, daemon=True)
    thread.start()
    try:
        out = tools.bfs_propose_params([ParamChange(name="seg_nuclei_min_size", value=40, reason="r", evidence="u")])
    finally:
        stop.set()
        thread.join(5)
    assert echoes, "the fake tab wrote the old value back"
    assert load_params_csv(csv)["seg_nuclei_min_size"] == "40", "the change holds"
    assert out["reapplied"] == ["seg_nuclei_min_size"] and "not_kept" not in out, out


def test_a_recipe_is_applied_one_page_and_tab_at_a_time_in_pipeline_order(tmp_path, monkeypatch):
    """Seen live: applying a recipe changed every page's settings at once, and only the page the BFS tab
    happened to show opened. It now goes the way bfs_propose_params does, group by group."""
    pytest.importorskip("mcp")
    from bfs2 import recipes
    from bfs2.config.params_io import ensure_default_params, load_params_csv
    from bfs2.recipes import MemoryStore
    from bfs2.ui.assistant.session import AssistantSession
    from bfs2.ui.assistant.tools import AssistantTools

    # The environment record's GPU and git probes (no_host_probes stubs Popen, which mcp's import breaks on).
    monkeypatch.setattr(recipes, "_gpu_name", lambda: "Test GPU")
    monkeypatch.setattr(recipes, "_git_commit", lambda: "0000000")
    store = MemoryStore()
    run_id = store.new_run_id()
    fingerprint = {"file_type": "ome_tiff", "n_channels": 1, "channels": ["DAPI"], "voxel_um": [1.0, 0.2, 0.2]}
    store.record_run(
        {
            "run_id": run_id,
            "finished_at": "2026-10-08T10:00:00",
            "stages": ["segment"],
            "returncode": 0,
            "outcome": "ok",
            "fingerprint": fingerprint,
            "env": recipes.current_env({}),
            "qc": {"metrics": {"segment": {"num_objects": 4.0}}},
            "recipe": None,
        },
        # Alphabetical order (feat, label, seg, zatt) is not pipeline order.
        "Parameter,Value,Stage,Description\n"
        "feat_cp_enabled,True,features,d\nlabel_free_enabled,True,preprocessing,d\n"
        "seg_nuclei_min_size,40,segment,d\nzatt_enabled,True,preprocessing,d\n",
    )
    recipe_id = store.create_recipe(run_id, "lumenoid")["recipe_id"]

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    tools = AssistantTools(session, request_id=lambda: None)
    opened: list[tuple] = []
    stop = threading.Event()
    watched = ("zatt_enabled", "label_free_enabled", "seg_nuclei_min_size", "feat_cp_enabled")

    def bfs_tab() -> None:
        last_revision = -1
        while not stop.is_set():
            session.mark_tab_polled()
            if not session.navigation_waiting() and session.params_revision == last_revision:
                time.sleep(0.02)
                continue
            page, tab = session.take_navigation_with_tab()
            revision = last_revision = session.params_revision
            if page:
                params = load_params_csv(csv)
                opened.append((page, tab[1] if tab else None, tuple(params[k] for k in watched)))
            time.sleep(0.05)
            session.mark_tab_drawn(revision)

    session.mark_tab_polled()
    thread = threading.Thread(target=bfs_tab, daemon=True)
    thread.start()
    try:
        out = tools.bfs_apply_recipe(recipe_id)
    finally:
        stop.set()
        thread.join(5)
    assert out["ok"], out
    expected = [
        ("preprocessing", "Z-Attenuation", ["zatt_enabled"]),
        ("preprocessing", "Label-Free Prediction", ["label_free_enabled"]),
        ("segmentation", "Input & Model", ["seg_nuclei_min_size"]),
        ("features", "Measurements", ["feat_cp_enabled"]),
    ]
    assert [(g["page"], g["tab"], g["settings"]) for g in out["groups"]] == expected
    assert [(page, tab) for page, tab, _values in opened] == [(p, t) for p, t, _s in expected], (
        "each page and tab opens once, in pipeline order; none for the recipe_id bookkeeping"
    )
    for index, (_page, _tab, values) in enumerate(opened):
        changed = [value != load_params_csv(csv).get(name) for name, value in zip(watched, values, strict=True)]
        assert changed == [i >= index for i in range(len(watched))], "earlier groups landed, this one not yet"
    params = load_params_csv(csv)
    assert (params["seg_nuclei_min_size"], params["recipe_id"]) == ("40", recipe_id)
