"""The seams later assistant themes build on: tools composed from mixins, the Data Viewer's open
button only a tool presses, and what the Claude panel shows under a reply (figures, unchecked numbers)."""

from __future__ import annotations

import ast
import asyncio
import base64
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("mcp")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv
from bfs2.ui import assistant
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.analysis_guide import GuideTools
from bfs2.ui.assistant.batch_tools import BatchTools
from bfs2.ui.assistant.data_tools import DataTools
from bfs2.ui.assistant.plot_tools import PlotTools
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tool_base import ToolMixin
from bfs2.ui.assistant.tools import BUTTONS, TOOL_BUTTONS, AssistantTools
from bfs2.ui.assistant.viewer_tools import ViewerTools
from bfs2.ui.streamlit_app import assistant_panel, background_jobs
from bfs2.ui.streamlit_app.assistant_panel import EXAMPLE_PROMPTS
from tests.test_ui.test_assistant_buttons import bound_button_keys
from tests.test_ui.test_assistant_panel import PANEL_APP, StubRouter

ASSISTANT_DIR = Path(tools_mod.__file__).resolve().parent
APP_DIR = ASSISTANT_DIR.parent / "streamlit_app"
MIXINS = (DataTools, PlotTools, ViewerTools, BatchTools, GuideTools)
#: The module that draws each TOOL_BUTTONS button.
TOOL_BUTTON_MODULES = {"open_data_viewer": APP_DIR / "pages" / "data_viewer_panel.py"}
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


# ---------------------------------------------------------------- composition
@pytest.mark.unit
def test_tool_names_compose_from_mixins():
    assert AssistantTools.TOOL_NAMES[: len(AssistantTools.CORE_TOOL_NAMES)] == AssistantTools.CORE_TOOL_NAMES
    assert set(AssistantTools.TOOL_NAMES) == set(AssistantTools.CORE_TOOL_NAMES).union(*(m.TOOL_NAMES for m in MIXINS))
    assert len(set(AssistantTools.TOOL_NAMES)) == len(AssistantTools.TOOL_NAMES), "a tool name is listed twice"
    for mixin in MIXINS:
        assert issubclass(AssistantTools, mixin) and issubclass(mixin, ToolMixin)
        for name in mixin.TOOL_NAMES:
            assert name in vars(mixin), f"{mixin.__name__} lists {name} but does not define it"
    for name in AssistantTools.CORE_TOOL_NAMES:
        assert name in vars(AssistantTools), f"{name} is a core tool but is not defined in tools.py"


@pytest.mark.unit
def test_server_registers_every_composed_tool_with_a_strict_schema(tmp_path):
    from bfs2.ui.assistant.server import create_server

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    server = create_server(AssistantTools(AssistantSession(tmp_path, csv)))
    listed = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(listed) == set(AssistantTools.TOOL_NAMES)
    assert all(tool.input_schema.get("additionalProperties") is False for tool in listed.values())


@pytest.mark.unit
@pytest.mark.parametrize("module", ["data_tools", "plot_tools", "viewer_tools", "batch_tools", "analysis_guide"])
def test_a_mixin_never_imports_the_module_that_composes_it(module):
    """tools.py imports every mixin at its top; a mixin importing tools.py back would fail to import."""
    tree = ast.parse((ASSISTANT_DIR / f"{module}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ("tools", "bfs2.ui.assistant.tools"), f"{module} imports tools"
        if isinstance(node, ast.Import):
            assert all(alias.name != "bfs2.ui.assistant.tools" for alias in node.names), f"{module} imports tools"


@pytest.mark.unit
def test_the_shared_base_never_imports_tools_either():
    tree = ast.parse((ASSISTANT_DIR / "tool_base.py").read_text(encoding="utf-8"))
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "tools" not in modules and "bfs2.ui.assistant.tools" not in modules


# ---------------------------------------------------------------- the Data Viewer's open button
@pytest.mark.unit
def test_tool_buttons_are_not_pressable_with_bfs_press_button():
    assert set(TOOL_BUTTONS).isdisjoint(BUTTONS)
    assert set(TOOL_BUTTONS).isdisjoint(tools_mod.Button.__args__)  # type: ignore[attr-defined]
    assert set(TOOL_BUTTON_MODULES) == set(TOOL_BUTTONS)


@pytest.mark.unit
def test_open_data_viewer_direct_press_is_refused(tmp_path):
    from mcp.server.mcpserver.exceptions import ToolError

    from bfs2.ui.assistant.server import create_server

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    server = create_server(AssistantTools(session))
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("bfs_press_button", {"button": "open_data_viewer"}))
    assert not session.press_waiting(), "nothing reached the tab"


@pytest.mark.unit
@pytest.mark.parametrize("button", sorted(TOOL_BUTTONS))
def test_button_binding_in_page_source(button):
    key = TOOL_BUTTONS[button].key
    tree = ast.parse(TOOL_BUTTON_MODULES[button].read_text(encoding="utf-8"))
    assert key in bound_button_keys(tree), f"{button}: no button with key {key!r} reads the press"


@pytest.mark.unit
def test_the_data_viewer_launcher_is_drawn_on_the_tab_its_press_opens():
    page, _key, tab, _when = TOOL_BUTTONS["open_data_viewer"]
    assert page == "visualization" and tab is not None
    tree = ast.parse((APP_DIR / "pages" / "visualize.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    tabs = next(
        node
        for node in ast.walk(functions["render_visualize_page"])
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "st.tabs"
    )
    assert ast.unparse(next(k.value for k in tabs.keywords if k.arg == "key")) == repr(tab[0])
    labels = [element.value for element in tabs.args[0].elts]  # type: ignore[attr-defined]
    assert labels[0] == tab[1]
    napari_tab = functions["render_napari_tab"]
    assert any(
        isinstance(node, ast.Call) and ast.unparse(node.func) == "render_data_viewer_launcher"
        for node in ast.walk(napari_tab)
    ), f"the launcher moved out of the {tab[1]} tab"


@pytest.fixture
def project(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    yield tmp_path, csv
    with background_jobs._registry_lock:
        background_jobs._pipeline_runs.pop(str(tmp_path.resolve()), None)


@pytest.mark.unit
def test_press_tool_button_queues_the_pattern_and_reports_the_click(project):
    root, csv = project
    tools = AssistantTools(AssistantSession(root, csv))
    session = tools.session
    out: dict = {}
    worker = threading.Thread(target=lambda: out.update(tools.press_tool_button("open_data_viewer")))
    worker.start()
    deadline = time.monotonic() + 5
    while (press := session.take_press()) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert press is not None
    assert (press["page"], press["key"], press["tab"]) == (
        "visualization",
        "re:^dv_open_.*$",
        TOOL_BUTTONS["open_data_viewer"].tab,
    )
    assert "viz_enable_data_viewer" in press["hint"]
    session.finish_press(press["id"], "pressed")
    worker.join(5)
    assert out["ok"] is True and out["status"] == "pressed" and out["button"] == "open_data_viewer"


@pytest.mark.unit
def test_press_tool_button_refused_while_a_pipeline_page_run_is_in_flight(project):
    root, csv = project
    tools = AssistantTools(AssistantSession(root, csv))
    background_jobs.record_pipeline_run(root, stages=["segment", "track"])
    background_jobs.record_pipeline_run(root, current="segment")
    out = tools.press_tool_button("open_data_viewer")
    assert out["status"] == "refused" and "Pipeline-page run" in out["detail"]
    assert not tools.session.press_waiting()


@pytest.mark.unit
def test_press_tool_button_without_a_tab_says_so(project, monkeypatch):
    root, csv = project
    monkeypatch.setattr(tools_mod, "PRESS_WAIT_SECONDS", 0.2)
    out = AssistantTools(AssistantSession(root, csv)).press_tool_button("open_data_viewer")
    assert out["ok"] is False and out["status"] == "no_tab"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pressed", "key", "names"),
    [
        ("load_preview_btn", "load_preview_btn", True),
        ("load_preview_btn", "load_preview_btn2", False),
        ("re:^dv_open_.*$", "dv_open_3f2a", True),
        ("re:^dv_open_.*$", "dv_stop_3f2a", False),
        (None, "load_preview_btn", False),
    ],
)
def test_press_names_matches_an_exact_key_or_a_tool_buttons_pattern(pressed, key, names):
    assert assistant_panel._press_names(pressed, key) is names


LAUNCHER_APP = """
from pathlib import Path

import streamlit as st

from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press
from bfs2.ui.streamlit_app.pages.data_viewer_panel import render_data_viewer_launcher

consume_assistant_updates()
if st.session_state.get("current_page") == "visualization":
    render_data_viewer_launcher([], [], "tif", Path(st.session_state["project_root"]), {}, "sess42")
finish_assistant_press()
"""


@pytest.fixture
def launcher(project, monkeypatch):
    """The real launcher, with a Data Viewer reported alive so a click sends it an update, not a window."""
    from bfs2.visualization import ipc

    root, csv = project
    (root / "features").mkdir()
    (root / "features" / "features.csv").write_text("object_id,scene_id\n1,S0\n", encoding="utf-8")
    sent: list[dict] = []
    monkeypatch.setattr(ipc, "is_alive", lambda *args, **kwargs: True)
    monkeypatch.setattr(ipc, "dashboard_port", lambda *args, **kwargs: 8050)
    monkeypatch.setattr(ipc, "write_dashboard_command", lambda *args, **kwargs: sent.append(kwargs))
    router = StubRouter(AssistantSession(root, csv))
    key = str(root.resolve())
    assistant._routers[key] = router  # type: ignore[assignment]
    at = AppTest.from_string(LAUNCHER_APP, default_timeout=30)
    at.session_state["project_root"] = str(root)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(root)
    at.session_state["params"] = load_params_csv(csv)
    yield at, router.session, sent
    assistant._routers.pop(key, None)


@pytest.mark.integration
def test_claudes_press_clicks_the_data_viewer_button_of_this_tab(launcher):
    at, session, sent = launcher
    at.session_state["current_page"] = "home"
    button = TOOL_BUTTONS["open_data_viewer"]
    press_id = session.request_press(button.page, button.key, tab=button.tab, hint=button.shown_when)
    at.run()
    assert not at.exception
    assert at.session_state["current_page"] == "visualization"
    assert at.session_state["visualize_tab"] == "Napari Viewer", "the press opens the tab drawing the button"
    assert session.press_result(press_id)["status"] == "pressed"
    assert [command["action"] for command in sent] == ["set_sources"], "the running viewer was updated once"
    at.run()
    assert len(sent) == 1, "one click, not one per rerun"


@pytest.mark.integration
def test_a_data_viewer_press_on_a_page_without_the_launcher_is_not_shown(launcher):
    at, session, sent = launcher
    (Path(at.session_state["project_root"]) / "features" / "features.csv").unlink()
    button = TOOL_BUTTONS["open_data_viewer"]
    press_id = session.request_press(button.page, button.key, tab=button.tab, hint=button.shown_when)
    at.run()
    result = session.press_result(press_id)
    assert result["status"] == "not_shown" and "viz_enable_data_viewer" in result["detail"]
    assert sent == []


# ---------------------------------------------------------------- what the panel shows under a reply
@pytest.fixture
def window(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    router = StubRouter(AssistantSession(tmp_path, csv))
    key = str(tmp_path.resolve())
    assistant._routers[key] = router  # type: ignore[assignment]
    at = AppTest.from_string(PANEL_APP, default_timeout=30)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(tmp_path)
    at.session_state["params"] = load_params_csv(csv)
    yield at, router.session
    assistant._routers.pop(key, None)


def _claude_window(at: AppTest) -> AppTest:
    """The whole conversation (Home shows only the latest exchange)."""
    at.query_params["view"] = "claude"
    at.query_params["project"] = at.session_state["project_root"]
    return at


def _answered(session: AssistantSession, answer: str = "Volumes are larger in apoptotic nuclei.") -> str:
    request = session.submit_request("Plot volume by class", model=None, effort=None)
    session.claim_next_request()
    session.answer_request(request["id"], answer)
    return request["id"]


@pytest.mark.integration
def test_render_request_shows_figures(window):
    at, session = window
    request_id = _answered(session)
    session.attach_figure(request_id, PNG, "Volume by class")
    _claude_window(at).run()
    assert not at.exception
    images = at.get("image")
    assert len(images) == 1 and list(images[0].captions) == ["Volume by class"]


@pytest.mark.integration
def test_a_figure_no_longer_on_disk_is_said_not_drawn(window):
    at, session = window
    request_id = _answered(session)
    entry = session.attach_figure(request_id, PNG, "Volume by class")
    session.figure_path(entry).unlink()
    _claude_window(at).run()
    assert not at.exception
    assert not at.get("image")
    assert any("no longer on disk" in caption.value for caption in at.caption)


@pytest.mark.integration
def test_grounding_warning_rendered_when_ungrounded(window):
    at, session = window
    grounded = _answered(session, "9815 objects.")
    session.record_grounding(grounded, checked=1, ungrounded=[])
    ungrounded = _answered(session, "Apoptotic nuclei are 1.7x larger.")
    session.record_grounding(ungrounded, checked=2, ungrounded=["1.7x"])
    _claude_window(at).run()
    assert not at.exception
    warnings = [c.value for c in at.caption if "Not found in any tool result" in c.value]
    assert warnings == ["Not found in any tool result: 1.7x. Ask Claude where they come from."]


@pytest.mark.integration
def test_many_ungrounded_numbers_are_counted_not_all_listed(window):
    at, session = window
    request_id = _answered(session)
    session.record_grounding(request_id, checked=12, ungrounded=[str(n) for n in range(12)])
    _claude_window(at).run()
    warning = next(c.value for c in at.caption if "Not found in any tool result" in c.value)
    assert "0, 1, 2, 3, 4, 5, 6, 7 and 4 more" in warning


@pytest.mark.integration
@pytest.mark.parametrize("label", ["Check my results", "Compare projects for batch effects"])
def test_the_analysis_examples_fill_the_prompt(window, label):
    at, _session = window
    at.run()
    assert not at.exception
    at.button(key=f"assistant_example_{label}").click().run()
    assert at.text_area(key="assistant_prompt").value == dict(EXAMPLE_PROMPTS)[label]
