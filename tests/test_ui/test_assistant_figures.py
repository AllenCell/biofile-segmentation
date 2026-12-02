"""Figures a tool shows Claude: kept with the request, shown under the reply, dropped with it."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp.types import CallToolResult, ImageContent, TextContent

from bfs2.config.params_io import ensure_default_params
from bfs2.ui.assistant import session as session_mod
from bfs2.ui.assistant.session import FIGURES_DIRNAME, STATE_DIRNAME, AssistantSession
from bfs2.ui.assistant.tool_base import (
    MAX_FIGURE_BYTES,
    ToolMixin,
    content_result,
    structured_content_errors,
)
from bfs2.ui.assistant.tools import AssistantTools

#: A 1x1 PNG.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


@pytest.fixture
def session(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    return AssistantSession(tmp_path, csv)


def _answered(session: AssistantSession, text: str = "Plot it", answer: str = "Done.") -> str:
    request = session.submit_request(text, model=None, effort=None)
    session.claim_next_request()
    session.answer_request(request["id"], answer)
    return request["id"]


def _figure_folder(session: AssistantSession, request_id: str) -> Path:
    return session.state_dir / FIGURES_DIRNAME / request_id


# ---------------------------------------------------------------- the session keeps figures with requests
@pytest.mark.unit
def test_attach_figure_persists_with_request_and_survives_reload(session, tmp_path):
    request = session.submit_request("Plot volume by class", model=None, effort=None)
    session.claim_next_request()
    entry = session.attach_figure(request["id"], PNG, "Volume by class")
    session.answer_request(request["id"], "Here it is.")

    assert entry["file"] == f"{FIGURES_DIRNAME}/{request['id']}/fig_1.png" and entry["caption"] == "Volume by class"
    assert session.figure_path(entry).read_bytes() == PNG
    second = session.attach_figure(request["id"], PNG + b"2", "")
    assert second["file"].endswith("fig_2.png"), "a second figure never replaces the first"

    reloaded = AssistantSession(tmp_path, session.params_csv)
    kept = reloaded.snapshot()["requests"][-1]
    assert [f["file"] for f in kept["figures"]] == [entry["file"], second["file"]]
    assert kept["answer"] == "Here it is.", "answering keeps the figures attached while Claude worked"
    assert reloaded.figure_path(kept["figures"][0]).read_bytes() == PNG


@pytest.mark.unit
def test_attach_figure_to_a_request_that_is_not_kept_raises(session):
    with pytest.raises(KeyError):
        session.attach_figure("nope", PNG)
    assert not (session.state_dir / FIGURES_DIRNAME).exists()


@pytest.mark.unit
def test_dropped_request_deletes_its_figure_folder(session, monkeypatch):
    monkeypatch.setattr(session_mod, "KEEP_FINISHED", 2)
    first = _answered(session, "one")
    session.attach_figure(first, PNG)
    second = _answered(session, "two")
    session.attach_figure(second, PNG)
    orphan = session.state_dir / FIGURES_DIRNAME / "left_by_a_restart"
    orphan.mkdir(parents=True)
    assert _figure_folder(session, first).is_dir()

    _answered(session, "three")
    assert _figure_folder(session, first).is_dir(), "still kept: three finished requests are pruned on the next"
    session.submit_request("four", model=None, effort=None)

    assert [r["text"] for r in session.snapshot()["requests"]] == ["two", "three", "four"]
    assert not _figure_folder(session, first).exists(), "its request is gone, so is its figure"
    assert _figure_folder(session, second).is_dir()
    assert not orphan.exists(), "a folder no kept request owns is removed too"


@pytest.mark.unit
def test_figures_move_with_the_conversation(session, tmp_path):
    request_id = _answered(session)
    entry = session.attach_figure(request_id, PNG)
    new_root = tmp_path / "moved"
    new_csv = new_root / "configs" / "processing_parameters.csv"
    ensure_default_params(new_csv)

    session.relocate(new_root, new_csv)

    path = session.figure_path(entry)
    assert path.is_relative_to(new_root / STATE_DIRNAME) and path.read_bytes() == PNG


@pytest.mark.unit
def test_record_grounding_keeps_the_check_and_ignores_unknown_requests(session):
    request_id = _answered(session)
    session.record_grounding(request_id, checked=3, ungrounded=["1.7x"])
    session.record_grounding("gone", checked=1, ungrounded=["2"])
    assert session.snapshot()["requests"][-1]["grounding"] == {"checked": 3, "ungrounded": ["1.7x"]}


# ---------------------------------------------------------------- results that carry an image
def _texts(result: CallToolResult) -> list[dict]:
    return [json.loads(block.text) for block in result.content if isinstance(block, TextContent)]


@pytest.mark.unit
def test_content_result_carries_the_payload_and_the_image():
    text_only = content_result({"ok": True, "n": 3})
    assert _texts(text_only) == [{"ok": True, "n": 3}] and len(text_only.content) == 1
    with_image = content_result({"ok": True}, PNG)
    image = with_image.content[1]
    assert isinstance(image, ImageContent) and image.mime_type == "image/png"
    assert base64.b64decode(image.data) == PNG


@pytest.mark.unit
def test_content_result_refuses_an_image_claude_cannot_take():
    with pytest.raises(ValueError, match="Render it smaller"):
        content_result({"ok": True}, b"x" * (MAX_FIGURE_BYTES + 1))


@pytest.mark.unit
def test_structured_content_errors_returns_the_failure_as_text():
    @structured_content_errors
    def broken() -> CallToolResult:
        raise RuntimeError("no render backend")

    result = broken()
    assert _texts(result) == [{"ok": False, "error": "RuntimeError: no render backend"}]
    assert not result.is_error, "an ok:false result is data Claude corrects, like structured_errors'"


class _Host(ToolMixin):
    def __init__(self, session: AssistantSession, request_id: str | None) -> None:
        self.session = session
        self.request_id = lambda: request_id


@pytest.mark.unit
def test_figure_reply_shows_the_image_under_the_running_request(session):
    request = session.submit_request("Plot it", model=None, effort=None)
    session.claim_next_request()
    result = _Host(session, request["id"]).figure_reply({"ok": True, "rows": 3}, PNG, caption="Volume")

    payload = _texts(result)[0]
    assert payload["ok"] and payload["rows"] == 3 and payload["figure"]["shown_to_user"] is True
    assert Path(payload["figure"]["file"]).read_bytes() == PNG
    assert isinstance(result.content[1], ImageContent)
    figures = session.snapshot()["requests"][-1]["figures"]
    assert [f["caption"] for f in figures] == ["Volume"]


@pytest.mark.unit
def test_figure_reply_says_when_the_user_does_not_see_it(session):
    request = session.submit_request("Plot it", model=None, effort=None)
    session.claim_next_request()

    hidden = _texts(_Host(session, request["id"]).figure_reply({"ok": True}, PNG, show_user=False))[0]
    outside = _texts(_Host(session, None).figure_reply({"ok": True}, PNG))[0]
    no_image = _Host(session, request["id"]).figure_reply({"ok": True, "note": "no backend"}, None)

    assert hidden["figure"] == {"shown_to_user": False} and outside["figure"] == {"shown_to_user": False}
    assert _texts(no_image) == [{"ok": True, "note": "no backend"}] and len(no_image.content) == 1
    assert "figures" not in session.snapshot()["requests"][-1]


@pytest.mark.unit
def test_an_image_too_large_is_refused_before_it_is_kept(session):
    request = session.submit_request("Plot it", model=None, effort=None)
    session.claim_next_request()
    with pytest.raises(ValueError):
        _Host(session, request["id"]).figure_reply({"ok": True}, b"x" * (MAX_FIGURE_BYTES + 1))
    assert "figures" not in session.snapshot()["requests"][-1]
    assert not _figure_folder(session, request["id"]).exists()


class _FigureTools(AssistantTools):
    @structured_content_errors
    def bfs_fake_plot(self, width: int = 900) -> CallToolResult:
        """Draw a chart."""
        if width > 1200:
            raise ValueError("width is at most 1200")
        return self.figure_reply({"ok": True, "width": width}, PNG, caption="Fake chart")


@pytest.mark.unit
def test_an_image_tool_reaches_claude_through_the_mcp_server(session, monkeypatch):
    """The transport: a tool returning a CallToolResult keeps its image block and the strict schema."""
    from mcp.server.mcpserver.exceptions import ToolError

    from bfs2.ui.assistant.server import create_server

    monkeypatch.setattr(AssistantTools, "TOOL_NAMES", (*AssistantTools.TOOL_NAMES, "bfs_fake_plot"))
    request = session.submit_request("Plot it", model=None, effort=None)
    session.claim_next_request()
    server = create_server(_FigureTools(session, request_id=lambda: request["id"]))

    tool = next(t for t in asyncio.run(server.list_tools()) if t.name == "bfs_fake_plot")
    assert tool.input_schema.get("additionalProperties") is False
    result = asyncio.run(server.call_tool("bfs_fake_plot", {"width": 600}))
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    assert base64.b64decode(result.content[1].data) == PNG
    assert session.snapshot()["requests"][-1]["figures"][0]["caption"] == "Fake chart"

    refused = asyncio.run(server.call_tool("bfs_fake_plot", {"width": 5000}))
    assert _texts(refused) == [{"ok": False, "error": "ValueError: width is at most 1200"}]
    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        asyncio.run(server.call_tool("bfs_fake_plot", {"height": 10}))
