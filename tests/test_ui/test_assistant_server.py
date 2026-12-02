"""The MCP server in front of the assistant's tools."""

from __future__ import annotations

import asyncio

import pytest

from bfs2.config.params_io import ensure_default_params
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import AssistantTools

pytest.importorskip("mcp")

pytestmark = pytest.mark.unit


@pytest.fixture
def server(tmp_path):
    from bfs2.ui.assistant.server import create_server

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    return create_server(AssistantTools(AssistantSession(tmp_path, csv), request_id=lambda: None))


def test_a_tool_called_with_an_argument_it_does_not_take_is_refused_not_run(server, tmp_path):
    """Seen live: Claude called bfs_set_project(path=<the folder the user named>) without loading its
    schema. The unknown name was dropped, the tool ran with no project_root, and the project went
    to a new folder next to the data while the result said ok."""
    named = tmp_path / "lab_project"
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="Extra inputs are not permitted") as refused:
        asyncio.run(server.call_tool("bfs_set_project", {"path": str(named)}))
    assert "path" in str(refused.value), "the error names the argument, so Claude can correct the call"
    assert not named.exists() and not (tmp_path.parent / f"{tmp_path.name}_BFS").exists(), "nothing was created"


def test_every_tool_publishes_that_it_takes_no_other_arguments(server):
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(tools) == set(AssistantTools.TOOL_NAMES)
    for name, tool in tools.items():
        assert tool.input_schema.get("additionalProperties") is False, name
    assert {"project_root", "data_path", "on_existing"} <= set(tools["bfs_set_project"].input_schema["properties"])
