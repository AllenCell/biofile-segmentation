"""The Claude assistant's design refresh: status badges, the reading column, the conversation pane and button hierarchy."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("mcp")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv
from bfs2.ui import assistant
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.streamlit_app import assistant_layout, assistant_panel, ui_kit
from tests.test_ui.conftest import expanders
from tests.test_ui.test_assistant_panel import PANEL_APP, StubRouter

PANEL_SOURCE = Path(assistant_panel.__file__).read_text(encoding="utf-8")


def _function(name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.walk(ast.parse(PANEL_SOURCE)) if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _call_lines(function: str, callee: str) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(_function(function))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == callee
    )


@pytest.fixture
def setup(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    router = StubRouter(AssistantSession(tmp_path, csv))
    router.session.set_auto_apply(False)
    key = str(Path(tmp_path).resolve())
    assistant._routers[key] = router  # type: ignore[assignment]
    at = AppTest.from_string(PANEL_APP, default_timeout=30)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(tmp_path)
    at.session_state["params"] = load_params_csv(csv)
    yield at, router
    assistant._routers.pop(key, None)


def _propose(router, name="voxel_xy_um", value="0.1625"):
    router.session.propose(
        [
            {
                "name": name,
                "stage": "metadata",
                "value": value,
                "reason": "From the file.",
                "evidence": "bfs_inspect_data",
            }
        ],
        request_id=None,
    )


def _open_window(at, tmp_path_project):
    at.query_params["view"] = "claude"
    at.query_params["project"] = str(tmp_path_project)
    at.run()
    assert not at.exception


def _badges(at) -> list[str]:
    return [md.value for md in at.markdown if re.match(r":\w+-badge\[", md.value)]


# ------------------------------------------------------------------ badge mapping
@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "text", "kind"),
    [
        ("queued", "Queued", "neutral"),
        ("routing", "Working", "running"),
        ("answered", "Answered", "success"),
        ("failed", "Failed", "error"),
    ],
)
def test_request_badge_maps_each_request_status_to_text_and_kind(status, text, kind):
    assert assistant_panel._request_badge(status) == (text, kind)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "text", "kind"),
    [
        ("running", "Running", "running"),
        ("completed", "Done", "success"),
        ("failed", "Failed", "error"),
        ("stopped", "Stopped", "warning"),
    ],
)
def test_job_badge_maps_each_job_status_to_text_and_kind(status, text, kind):
    assert assistant_panel._job_badge(status) == (text, kind)


@pytest.mark.unit
def test_badge_helpers_only_return_kinds_ui_kit_accepts_and_fall_back_to_neutral():
    valid = set(ui_kit._BADGES)
    mapped = {**assistant_panel._REQUEST_BADGES, **assistant_panel._JOB_BADGES}.values()
    assert {kind for _text, kind in mapped} <= valid
    assert assistant_panel._request_badge("cancelled") == ("Cancelled", "neutral")
    assert assistant_panel._job_badge("paused") == ("Paused", "neutral")


# ------------------------------------------------------------------ layout helpers
@pytest.mark.unit
def test_chat_pane_rejects_an_unknown_place():
    with pytest.raises(ValueError, match="Unknown chat pane 'sidebar'"):
        with assistant_layout.chat_pane("sidebar"):  # type: ignore[arg-type]
            pass


@pytest.mark.unit
def test_css_scopes_the_reading_width_and_sizes_the_pane_in_vh_not_px():
    css = assistant_layout._CSS
    assert f"max-width: {assistant_layout.READING_WIDTH_PX}px" in css
    assert "st-key-claude_reading" in css and "stMainBlockContainer" not in css and "block-container" not in css
    assert f"height: {assistant_layout.CHAT_PANE_VH['window']}vh" in css
    assert f"max-height: {assistant_layout.CHAT_PANE_VH['home']}vh" in css
    # A pane that opens on the newest message needs the reversed axis and an explicit main-start alignment:
    # the theme's `justify-content: start` would pin the content to the top and leave the overflow unscrollable.
    assert "column-reverse" in css and "justify-content: flex-start" in css
    assert not re.search(r"(?<!max-)height:\s*\d+px", css)


@pytest.mark.unit
def test_sidebar_badges_take_their_text_colour_from_the_theme_not_a_local_override():
    """The sidebar's status text tokens now live in the theme (test_theme_config checks their contrast), so
    the assistant layout must not carry its own copy of the colours."""
    assert not hasattr(assistant_layout, "SIDEBAR_BADGE_TEXT")
    assert not hasattr(assistant_layout, "sidebar_badge")
    assert "stMarkdownBadge" not in assistant_layout._CSS
    assert _call_lines("render_assistant_watcher", "status_badge")
    assert "sidebar_badge" not in PANEL_SOURCE


# ------------------------------------------------------------------ page structure
@pytest.mark.unit
def test_window_orders_conversation_then_proposals_then_prompt_then_controls():
    lines = [
        _call_lines("render_claude_window", "chat_pane")[0],
        _call_lines("render_claude_window", "_render_proposals")[0],
        _call_lines("render_claude_window", "st.text_area")[0],
        _call_lines("render_claude_window", "_render_controls")[0],
    ]
    assert lines == sorted(lines)


@pytest.mark.unit
def test_window_and_home_use_the_shared_header_sections_and_panes():
    assert _call_lines("render_claude_window", "page_header")
    assert not _call_lines("render_claude_window", "st.title")
    assert _call_lines("render_claude_window", "reading_column")
    assert _call_lines("render_assistant_panel", "chat_pane")
    assert _call_lines("render_assistant_panel", "section")
    assert not _call_lines("render_assistant_panel", "title_col.subheader")
    assert not _call_lines("render_assistant_watcher", "st.subheader")


@pytest.mark.unit
def test_assistant_panel_never_injects_the_global_css_or_writes_css_inline():
    assert "inject_global_css" not in PANEL_SOURCE and "<style>" not in PANEL_SOURCE


# ------------------------------------------------------------------ rendered behaviour
def test_the_window_shows_a_state_badge_on_every_request_and_a_titled_header(setup):
    at, router = setup
    session = router.session
    failed = session.submit_request("one", model=None, effort=None)
    session.claim_next_request()
    session.fail_request(failed["id"], "boom")
    done = session.submit_request("two", model=None, effort=None)
    session.claim_next_request()
    session.answer_request(done["id"], "fine")
    session.submit_request("three", model=None, effort=None)
    session.claim_next_request()
    session.submit_request("four", model=None, effort=None)
    _open_window(at, session.project_root)
    badges = _badges(at)
    assert any(b.startswith(":red-badge[") and b.endswith("Failed]") for b in badges)
    assert any(b.startswith(":green-badge[") and b.endswith("Answered]") for b in badges)
    assert any(b.startswith(":violet-badge[") and b.endswith("Working]") for b in badges)
    assert any(b.startswith(":gray-badge[") and b.endswith("Queued]") for b in badges)
    assert [t.value for t in at.title] == ["Claude for BFS2"]
    assert any(c.value.startswith("Project: ") and "Uses your local Claude Code." in c.value for c in at.caption)


def test_an_empty_window_says_so(setup):
    at, router = setup
    _open_window(at, router.session.project_root)
    assert any(c.value.startswith("No messages yet.") for c in at.caption)


def test_only_send_is_primary_in_the_prompt_row(setup):
    at, router = setup
    _open_window(at, router.session.project_root)
    kinds = {key: at.button(key=key).proto.type for key in ("assistant_send", "assistant_check", "assistant_new")}
    assert kinds == {"assistant_send": "primary", "assistant_check": "secondary", "assistant_new": "secondary"}
    router.session.submit_request("go", model=None, effort=None)
    at.run()
    assert at.button(key="assistant_stop").proto.type == "secondary"


def test_apply_and_undo_are_primary_and_reject_and_keep_are_secondary(setup):
    at, router = setup
    _propose(router)
    router.session.set_auto_apply(True)
    _propose(router, "voxel_z_um", "0.5")
    router.session.set_auto_apply(False)
    _open_window(at, router.session.project_root)
    assert at.button(key="assistant_apply").proto.type == "primary"
    assert at.button(key="assistant_reject").proto.type == "secondary"
    assert any("orange-badge" in b and b.endswith("Waiting for you]") for b in _badges(at))
    undo = next(b for b in at.button if b.key.startswith("window_changes_") and b.key.endswith("_undo"))
    keep = next(b for b in at.button if b.key.startswith("window_changes_") and b.key.endswith("_keep"))
    assert (undo.proto.type, keep.proto.type) == ("primary", "secondary")
    assert undo.proto.disabled, (
        "with no row ticked Undo is disabled, not demoted: ui_kit styles a disabled primary legibly"
    )


def test_secondary_blocks_are_consistent_expanders_at_the_bottom(setup):
    at, router = setup
    _open_window(at, router.session.project_root)
    labels = [s.label for s in expanders(at)]
    assert labels[-2:] == ["Notes Claude keeps (0)", "Report a problem"]
    assert any(label.startswith("Recipes (") for label in labels)


def test_the_sidebar_shows_badges_not_info_or_warning_boxes(setup):
    at, router = setup
    at.session_state["current_page"] = "segmentation"
    request = router.session.submit_request("go", model=None, effort=None)
    router.session.claim_next_request()
    at.run()
    assert not at.exception
    assert not at.info and not at.warning
    assert any(b.startswith(":violet-badge[") and b.endswith("Claude is working]") for b in _badges(at))
    router.session.answer_request(request["id"], "Done.")
    _propose(router)
    at.run()
    badges = _badges(at)
    assert any(b.startswith(":green-badge[") and b.endswith("Answered]") for b in badges)
    assert any(b.startswith(":orange-badge[") and "1 change(s) wait on Home" in b for b in badges)
    assert not at.warning


def test_a_failed_request_is_named_in_the_sidebar(setup):
    at, router = setup
    at.session_state["current_page"] = "segmentation"
    request = router.session.submit_request("go", model=None, effort=None)
    router.session.claim_next_request()
    router.session.fail_request(request["id"], "boom")
    at.run()
    assert any(b.startswith(":red-badge[") and b.endswith("Request failed]") for b in _badges(at))
