"""Claude sets the widgets that hold screen state (which file-list row Load Data inspects, preview pickers)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui import assistant
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import AssistantTools, _widget_value
from bfs2.ui.streamlit_app.widget_catalog import find_widget, page_widgets


@pytest.fixture
def project(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    return tmp_path, csv


class _Router:
    def __init__(self, session: AssistantSession) -> None:
        self.session = session


@pytest.fixture
def routed(project):
    root, csv = project
    session = AssistantSession(root, csv)
    key = str(root.resolve())
    assistant._routers[key] = _Router(session)  # type: ignore[assignment]
    yield session, root, csv
    assistant._routers.pop(key, None)


def _app(source: str, root, csv) -> AppTest:
    at = AppTest.from_string(source, default_timeout=60)
    at.session_state["project_root"] = str(root)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(root)
    at.session_state["params"] = load_params_csv(csv)
    return at


def _settle(at: AppTest, session: AssistantSession, press_id: str, runs: int = 6) -> dict:
    """Run the tab until it settles the press (a widget press takes a few short reruns)."""
    for _ in range(runs):
        at.run()
        assert not at.exception, at.exception
        if (result := session.press_result(press_id)) is not None:
            return result
    raise AssertionError("the tab never settled the press")


def _call_while_tab_runs(at: AppTest, tool, *args, **kwargs) -> dict:
    """Call a tool that waits for the BFS tab; this AppTest tab runs only when told, so drive it alongside."""
    out: dict = {}
    thread = threading.Thread(target=lambda: out.update(tool(*args, **kwargs)))
    thread.start()
    deadline = time.monotonic() + 20
    while thread.is_alive() and time.monotonic() < deadline:
        at.run()
        assert not at.exception, at.exception
        time.sleep(0.05)
    thread.join(1)
    return out


# ---------------------------------------------------------------- the catalog
@pytest.mark.unit
def test_the_catalog_lists_screen_state_widgets_and_not_settings_widgets():
    inspect = find_widget("load_data", "inspect_sel")
    assert inspect is not None and inspect.kind == "selectbox" and inspect.label == "Inspect"
    keys = {w.key for w in page_widgets()}
    assert "preview_scene" in keys and "preview_tp" in keys
    assert "label_free_enabled" not in keys, "sm.* widgets save settings: bfs_propose_params changes those"
    layout = find_widget("load_data", "tiff_layout_select_abc123")
    assert layout is not None and layout.key == "re:^tiff_layout_select_.*$", "an f-string key becomes a pattern"
    assert find_widget("segmentation", "inspect_sel") is None, "a widget belongs to its page"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [
        ("checkbox", "yes", True),
        ("toggle", False, False),
        ("number_input", "3", 3),
        ("number_input", "2.5", 2.5),
        ("slider", [1, 4], (1, 4)),
        ("text_input", 5, "5"),
        ("multiselect", "a", ["a"]),
        ("selectbox", 2, 2),
    ],
)
def test_widget_values_take_the_type_their_widget_holds(kind, value, expected):
    assert _widget_value(kind, value) == expected


@pytest.mark.unit
def test_a_value_its_widget_cannot_hold_is_refused():
    with pytest.raises(ValueError, match="not true or false"):
        _widget_value("checkbox", "maybe")
    with pytest.raises(TypeError, match="not a number"):
        _widget_value("number_input", True)


# ---------------------------------------------------------------- the tool's refusals
@pytest.fixture
def tools(project):
    root, csv = project
    return AssistantTools(AssistantSession(root, csv), request_id=lambda: None)


@pytest.mark.unit
def test_set_widgets_refuses_what_it_cannot_set_and_queues_nothing(tools):
    out = tools.bfs_set_widgets("load_data", {"nope": 1})
    assert not out["ok"] and "inspect_sel" in out["error"], "names the page's widgets"
    assert "bfs_propose_params" in tools.bfs_set_widgets("load_data", {"preview_z": 3})["error"], (
        "drawn raw, saved all the same"
    )
    assert "is a checkbox" in tools.bfs_set_widgets("load_data", {"prev_ch_0": "maybe"})["error"]
    assert (
        "starts a run"
        in tools.bfs_set_widgets("segmentation", {"seg_gpu_devices_select": [0]}, "run_segmentation")["error"]
    )
    assert "not load_data" in tools.bfs_set_widgets("load_data", {"inspect_sel": 1}, "run_tracking")["error"]
    assert "empty" in tools.bfs_set_widgets("load_data", {})["error"]
    assert tools.session.take_press() is None


@pytest.mark.unit
def test_list_widgets_shows_the_values_the_tab_last_drew(tools):
    before = tools.bfs_list_widgets("load_data")
    assert before["ok"] and "not drawn this page" in before["note"]
    assert any(w["key"] == "inspect_sel" and "value" not in w for w in before["widgets"])
    tools.session.set_page_widgets("load_data", {"inspect_sel": 1, "tiff_layout_select_d1": "single_scene"})
    after = {w["key"]: w for w in tools.bfs_list_widgets("load_data")["widgets"]}
    assert after["inspect_sel"]["value"] == 1
    assert after["tiff_layout_select_d1"]["value"] == "single_scene", "a pattern lists the keys the page drew"
    assert after["preview_scene"]["shown"] is False


# ---------------------------------------------------------------- the page changes a widget saves
@pytest.mark.unit
def test_settings_a_page_saves_are_listed_with_undo_when_auto_apply_is_on(project):
    root, csv = project
    session = AssistantSession(root, csv)
    before = session.current_params()
    start = time.time()
    update_params_in_csv(csv, {"voxel_xy_um": "0.42"})
    outcome = session.record_page_changes(before, stages={"voxel_xy_um": "metadata"}, reason="r", since=start)
    assert outcome == {"applied": ["voxel_xy_um"], "needs_approval": []}
    change = session.applied_changes()[0]
    assert (change["name"], change["new"], change["by"]) == ("voxel_xy_um", "0.42", "page")
    session.undo_changes([change["id"]])
    assert load_params_csv(csv)["voxel_xy_um"] == before["voxel_xy_um"]


@pytest.mark.unit
def test_settings_a_page_saves_wait_for_approval_when_auto_apply_is_off(project):
    root, csv = project
    session = AssistantSession(root, csv)
    session.set_auto_apply(False)
    before = session.current_params()
    revision = session.params_revision
    update_params_in_csv(csv, {"voxel_xy_um": "0.42"})
    outcome = session.record_page_changes(before, stages={}, reason="r", since=time.time())
    assert outcome == {"applied": [], "needs_approval": ["voxel_xy_um"]}
    assert load_params_csv(csv)["voxel_xy_um"] == before["voxel_xy_um"], "put back until the user approves"
    assert [p.value for p in session.pending_proposals()] == ["0.42"]
    assert session.params_revision == revision + 1, "every tab reloads the restored value"


@pytest.mark.unit
def test_a_setting_claude_changed_meanwhile_is_not_counted_as_the_pages(project):
    root, csv = project
    session = AssistantSession(root, csv)
    before = session.current_params()
    start = time.time()
    session.propose(
        [{"name": "voxel_xy_um", "stage": "segmentation", "value": "0.17", "reason": "r", "evidence": "e"}],
        request_id=None,
    )
    assert session.record_page_changes(before, stages={}, reason="r", since=start)["applied"] == []


# ---------------------------------------------------------------- the tab sets widgets like the user
WIDGET_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press, pressed_by_assistant
from bfs2.ui.streamlit_app.params import set_param

consume_assistant_updates()
st.session_state.setdefault("saved", [])
st.session_state.setdefault("clicks", [])

def remember():
    st.session_state["saved"].append(st.session_state["crop_roi_channel"])
    set_param("crop_roi_channel", str(st.session_state["crop_roi_channel"]))

st.selectbox("ROI Detection Channel", [0, 1, 2], key="crop_roi_channel", on_change=remember)
st.number_input("Crop Timepoint", 0, 10, key="crop_tp_single")
st.checkbox("Off", key="nd2_reader_select", disabled=True)
if st.button("Load Preview", key="load_preview_btn") or pressed_by_assistant("load_preview_btn"):
    st.session_state["clicks"].append((st.session_state["crop_roi_channel"], st.session_state["crop_tp_single"]))
finish_assistant_press()
"""


@pytest.mark.integration
def test_claude_sets_a_widget_runs_its_on_change_and_then_clicks(routed):
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.run()
    press_id = session.request_press(
        "load_data", "load_preview_btn", values={"crop_roi_channel": 2, "crop_tp_single": 4}
    )
    result = _settle(at, session, press_id)
    assert result["status"] == "pressed"
    assert result["widgets"] == {"crop_roi_channel": {"status": "set"}, "crop_tp_single": {"status": "set"}}
    assert at.session_state["saved"] == [2], "the widget's own on_change ran once, as for the user"
    assert at.session_state["clicks"] == [(2, 4)], "the click came after the values were in place"
    at.run()
    assert at.session_state["clicks"] == [(2, 4)], "one click, not one per rerun"
    assert load_params_csv(csv)["crop_roi_channel"] == "2"
    change = next(c for c in session.applied_changes() if c["name"] == "crop_roi_channel")
    assert change["by"] == "page", "what the page saved is listed with Undo"


@pytest.mark.integration
def test_a_value_the_widget_does_not_offer_is_rejected_and_the_old_one_restored(routed):
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.session_state["crop_roi_channel"] = 1
    at.run()
    press_id = session.request_press("load_data", None, values={"crop_roi_channel": 7, "nd2_reader_select": True})
    result = _settle(at, session, press_id)
    assert result["status"] == "failed"
    assert result["widgets"]["crop_roi_channel"]["status"] == "rejected"
    assert result["widgets"]["nd2_reader_select"]["status"] == "disabled"
    assert at.selectbox(key="crop_roi_channel").value == 1, "the user's value is back"
    assert at.session_state["saved"] == [], "an invalid value never reaches on_change"


@pytest.mark.integration
def test_a_value_set_where_its_on_change_cannot_run_still_holds(routed, monkeypatch):
    """On a Streamlit whose widget records moved, the value stays set; only its on_change is skipped."""
    from bfs2.ui.streamlit_app import widget_driver

    monkeypatch.setattr(widget_driver, "_metadata", lambda key: (False, None))
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.run()
    press_id = session.request_press("load_data", None, values={"crop_roi_channel": 2})
    result = _settle(at, session, press_id)
    assert result["status"] == "set"
    assert result["widgets"]["crop_roi_channel"]["status"] == "unverified"
    at.run()
    assert at.selectbox(key="crop_roi_channel").value == 2, "the value Claude set is kept"
    assert at.session_state["saved"] == []


@pytest.mark.integration
def test_a_widget_press_claude_stopped_waiting_for_is_never_applied_late(routed):
    """The tool settles a press the page did not draw in time (a slow remote file): when the page
    finally draws, the tab must not set the values, or Claude's retry would apply them twice."""
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.run()
    press_id = session.request_press("load_data", None, values={"crop_roi_channel": 2})
    taken = session.take_press()  # the tab took it and is still opening the page
    at.session_state["_assistant_press"] = {**taken, "step": "set"}
    session.finish_press(press_id, "not_shown", "timed out")
    at.run()
    assert at.selectbox(key="crop_roi_channel").value == 0 and at.session_state["saved"] == []
    assert "_assistant_press" not in at.session_state
    assert session.press_result(press_id)["status"] == "not_shown", "Claude's outcome stands"


@pytest.mark.unit
def test_progress_bookkeeping_a_page_writes_is_not_listed_as_a_setting(project):
    """Save & Mark Complete writes stages_completed: no Undo for it, and never held for approval."""
    root, csv = project
    session = AssistantSession(root, csv)
    session.set_auto_apply(False)
    before = session.current_params()
    update_params_in_csv(csv, {"stages_completed": "load_data"})
    assert session.record_page_changes(before, stages={}, reason="r", since=time.time()) == {
        "applied": [],
        "needs_approval": [],
    }
    assert load_params_csv(csv)["stages_completed"] == "load_data", "the stage stays marked"


@pytest.mark.unit
def test_a_key_pattern_allows_an_empty_placeholder():
    """f"{key_prefix}scene_sel_all" is drawn as plain scene_sel_all when there is no prefix."""
    from bfs2.ui.assistant.tools import BUTTONS, _button_key

    assert _button_key("select_all_scenes", BUTTONS["select_all_scenes"][1], "scene_sel_all") == ("scene_sel_all", None)
    assert _button_key("select_all_scenes", BUTTONS["select_all_scenes"][1], "csv_scene_sel_all")[1] is None


@pytest.mark.unit
def test_a_key_two_patterns_match_belongs_to_the_more_specific_one(tools):
    """scene_sel_all matches the scene checkbox re:^.*scene_sel_.*$ too; it is the Select All button."""
    assert find_widget("load_data", "scene_sel_all").kind == "button"
    assert find_widget("load_data", "scene_sel_3").kind == "checkbox"
    assert (
        "bfs_press_button('select_all_scenes')" in tools.bfs_set_widgets("load_data", {"scene_sel_all": True})["error"]
    )
    tools.session.set_page_widgets("load_data", {"scene_sel_all": False, "scene_sel_0": True})
    listed = [w["key"] for w in tools.bfs_list_widgets("load_data")["widgets"]]
    assert listed.count("scene_sel_all") == 1 and listed.count("scene_sel_0") == 1


FAILING_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press

consume_assistant_updates()

def broken():
    raise OSError("the params CSV is locked")

st.selectbox("ROI Detection Channel", [0, 1, 2], key="crop_roi_channel", on_change=broken)
st.number_input("Crop Timepoint", 0, 10, key="crop_tp_single")
finish_assistant_press()
"""


@pytest.mark.integration
def test_a_widget_whose_on_change_fails_is_reported_and_the_page_keeps_working(routed):
    """An on_change that raises must not stick the press and fail every rerun of the user's tab."""
    session, root, csv = routed
    at = _app(FAILING_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.run()
    press_id = session.request_press("load_data", None, values={"crop_roi_channel": 2, "crop_tp_single": 3})
    result = _settle(at, session, press_id)
    assert result["status"] == "failed"
    assert result["widgets"]["crop_roi_channel"]["status"] == "failed"
    assert "params CSV is locked" in result["widgets"]["crop_roi_channel"]["detail"]
    assert result["widgets"]["crop_tp_single"]["status"] == "set", "the other widget is still set"
    at.run()
    assert not at.exception and "_assistant_press" not in at.session_state
    assert at.selectbox(key="crop_roi_channel").value == 0, "a value whose on_change failed was never saved: put back"
    assert at.number_input(key="crop_tp_single").value == 3


@pytest.mark.integration
def test_widgets_on_a_page_that_is_not_open_wait_for_it_to_draw(routed):
    """A widget's on_change is only known once its page drew: the tab opens the page first."""
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "home"
    at.run()
    press_id = session.request_press("load_data", None, values={"crop_roi_channel": 1})
    result = _settle(at, session, press_id)
    assert result["status"] == "set" and result["widgets"] == {"crop_roi_channel": {"status": "set"}}
    assert at.session_state["saved"] == [1] and at.session_state["current_page"] == "load_data"


@pytest.mark.integration
def test_the_tab_tells_claude_which_widgets_it_drew(routed):
    session, root, csv = routed
    at = _app(WIDGET_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.run()
    drawn = session.page_widgets("load_data")
    assert drawn == {
        "crop_roi_channel": 0,
        "crop_tp_single": 0,
        "nd2_reader_select": False,
        "load_preview_btn": False,  # a keyed button: Claude learns which buttons the page drew
    }


# ---------------------------------------------------------------- the reported case: step through file-list rows
FILE_TABLE_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press
from bfs2.ui.streamlit_app.pages.load_data import render_file_table
from bfs2.ui.streamlit_app.params import get_params
from bfs2.ui.streamlit_app.state import get_state

consume_assistant_updates()
render_file_table(get_state("dataset_paths"), get_params())
finish_assistant_press()
"""


@pytest.mark.integration
def test_claude_steps_the_inspector_through_file_list_rows(routed, tmp_path, monkeypatch):
    """Seen live: Claude could only change the preview's scene, which counts scenes inside the open
    file, so "scene 1" of a one-scene file failed and it could not move to the next row."""
    tifffile = pytest.importorskip("tifffile")
    from bfs2.ui.streamlit_app.pages import load_data

    session, root, csv = routed
    files = []
    for i in range(3):
        path = tmp_path / f"well{i}.tif"
        tifffile.imwrite(path, np.full((2, 8, 8), i, dtype=np.uint16))
        files.append(str(path))
    previews: list[str] = []
    monkeypatch.setattr(load_data, "render_image_preview", lambda path, params, meta: previews.append(path))
    at = _app(FILE_TABLE_APP, root, csv)
    at.session_state["current_page"] = "load_data"
    at.session_state["dataset_paths"] = pd.DataFrame({"path": files, "selected": True, "valid": True})
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox(key="inspect_sel").value == 0
    tools = AssistantTools(session, request_id=lambda: None)
    for row in (1, 2):
        out = _call_while_tab_runs(at, tools.bfs_set_widgets, "load_data", {"inspect_sel": row})
        assert out["ok"] and out["widgets"] == {"inspect_sel": {"status": "set", "shows": f"well{row}.tif"}}, out
        assert at.session_state["csv_selected_path"] == files[row]
        assert previews[-1] == files[row], "the inspector shows that row's file"


# ---------------------------------------------------------------- the rest of the buttons
@pytest.mark.unit
def test_a_button_keyed_by_its_channel_takes_the_exact_key():
    from bfs2.ui.assistant.tools import BUTTONS, _button_key

    assert _button_key("load_preview", BUTTONS["load_preview"][1], None) == ("load_preview_btn", None)
    assert "leave key out" in _button_key("load_preview", "load_preview_btn", "other")[1]
    pattern = BUTTONS["apply_raw_max_p99"][1]
    assert pattern == "re:^apply_input_p99_ch.*$"
    assert "bfs_list_widgets" in _button_key("apply_raw_max_p99", pattern, None)[1]
    assert "is not a key" in _button_key("apply_raw_max_p99", pattern, "apply_input_max_ch0")[1]
    assert _button_key("apply_raw_max_p99", pattern, "apply_input_p99_ch1") == ("apply_input_p99_ch1", None)


@pytest.mark.unit
def test_destructive_and_desktop_buttons_stay_the_users():
    from bfs2.ui.assistant.tools import BUTTONS

    keys = {key for _page, key in BUTTONS.values()}
    for key in ("btn_copy_network", "open_preview_btn", "cls_launch_reviewer", "cls_import_model", "load_csv_btn"):
        assert key not in keys
    assert not any(k.startswith(("re:^cls_remove_", "re:^viz_remove_")) for k in keys), "deleting a class is the user's"


@pytest.mark.unit
def test_press_and_set_refuse_a_button_they_cannot_use_and_queue_nothing(tools):
    assert "bfs_list_widgets" in tools.bfs_press_button("apply_raw_max_p99")["error"]
    assert "bfs_press_button('load_preview')" in tools.bfs_set_widgets("load_data", {"load_preview_btn": True})["error"]
    assert "the user" in tools.bfs_set_widgets("load_data", {"open_preview_btn": True})["error"]
    assert tools.session.take_press() is None


@pytest.mark.unit
def test_list_widgets_names_the_buttons_claude_presses_with_their_real_keys(tools):
    tools.session.set_page_widgets("preprocessing", {"apply_input_p99_ch1": False})
    buttons = {w["key"]: w for w in tools.bfs_list_widgets("preprocessing")["widgets"] if w["kind"] == "button"}
    assert (
        buttons["apply_input_p99_ch1"]["press_with"] == "apply_raw_max_p99" and buttons["apply_input_p99_ch1"]["shown"]
    )
    assert buttons["run_preproc_btn"]["press_with"] == "run_preprocessing", "run_bar's buttons are listed too"
    assert "scan_project_preproc" in buttons


@pytest.mark.unit
def test_a_settings_button_press_waits_for_what_the_page_saved(tools, monkeypatch):
    """The click is recorded before its handler runs; what the button saved arrives at the end of
    that run (slow handlers: crop all files, scan a directory), so the tool waits for it."""
    monkeypatch.setattr(tools_mod, "SETTINGS_WAIT_SECONDS", 5.0)
    session = tools.session

    def tab(delay: float) -> None:
        while (press := session.take_press()) is None:
            time.sleep(0.02)
        session.finish_press(press["id"], "pressed")
        time.sleep(delay)  # the handler is still running
        session.add_press_settings(press["id"], {"applied": ["crop_x_min"], "needs_approval": []})

    thread = threading.Thread(target=tab, args=(0.6,), daemon=True)
    thread.start()
    out = tools.bfs_press_button("crop_all_listed_files")
    thread.join(5)
    assert out["status"] == "pressed" and out["settings"] == {"applied": ["crop_x_min"], "needs_approval": []}

    monkeypatch.setattr(tools_mod, "SETTINGS_WAIT_SECONDS", 0.3)
    thread = threading.Thread(target=tab, args=(3.0,), daemon=True)
    thread.start()
    out = tools.bfs_press_button("crop_all_listed_files")
    thread.join(5)
    assert "settings" not in out and "still working" in out["settings_note"], "a slow page is said so"


APPLY_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press, pressed_by_assistant
from bfs2.ui.streamlit_app.params import set_param
from bfs2.ui.streamlit_app.script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun

consume_assistant_updates()
try:
    for ch in (0, 1):
        if st.button("P99x2", key=f"apply_input_p99_ch{ch}") or pressed_by_assistant(f"apply_input_p99_ch{ch}"):
            set_param(f"const_ch{ch}_raw_max", "12345")
            st.rerun()
except SCRIPT_CONTROL_EXCEPTIONS as exc:
    if not is_rerun(exc):
        finish_assistant_press()
    raise
else:
    finish_assistant_press()
"""


@pytest.mark.integration
@pytest.mark.parametrize("auto_apply", [True, False])
def test_a_button_that_saves_a_setting_lists_it_with_undo_or_waits_for_approval(routed, auto_apply):
    """The Apply buttons save a setting and rerun at once, before the run that clicked them finishes."""
    session, root, csv = routed
    session.set_auto_apply(auto_apply)
    before = load_params_csv(csv)["const_ch1_raw_max"]
    at = _app(APPLY_APP, root, csv)
    at.session_state["current_page"] = "preprocessing"
    at.run()
    tools = AssistantTools(session, request_id=lambda: None)
    out = _call_while_tab_runs(at, tools.bfs_press_button, "apply_raw_max_p99", key="apply_input_p99_ch1")
    assert out["ok"] and out["status"] == "pressed", out
    expected = ["const_ch1_raw_max"]
    assert out["settings"] == (
        {"applied": expected, "needs_approval": []} if auto_apply else {"applied": [], "needs_approval": expected}
    ), "the tool waits for the page to say what the button saved"
    at.run()
    saved = load_params_csv(csv)
    assert saved["const_ch0_raw_max"] == before, "only the channel named was pressed"
    if auto_apply:
        assert saved["const_ch1_raw_max"] == "12345"
        change = next(c for c in session.applied_changes() if c["name"] == "const_ch1_raw_max")
        assert change["by"] == "page" and change["new"] == "12345", "listed on its page with Undo"
    else:
        assert saved["const_ch1_raw_max"] == before, "put back until the user approves it on Home"
        assert [(p.name, p.value) for p in session.pending_proposals()] == [("const_ch1_raw_max", "12345")]


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    monkeypatch.setattr(tools_mod, "PRESS_WAIT_SECONDS", 20.0)
