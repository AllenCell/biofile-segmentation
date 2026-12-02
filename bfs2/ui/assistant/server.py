"""The MCP server that exposes one project's ``bfs_*`` tools to the Claude Code CLI."""

from __future__ import annotations

from typing import Any, cast

from mcp.server import MCPServer
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase
from pydantic import ConfigDict

from .tools import AssistantTools

INSTRUCTIONS = (
    "Tools for setting up and running a BFS2 bioimage analysis project. Quote only figures the tools return; "
    "parameter changes are proposals the user approves in the app; runs use the saved parameters."
)


def create_server(tools: AssistantTools) -> MCPServer[Any]:
    server: MCPServer[Any] = MCPServer("BFS2", instructions=INSTRUCTIONS, log_level="WARNING")
    for name in AssistantTools.TOOL_NAMES:
        server.add_tool(getattr(tools, name), name=name)
        _refuse_unknown_arguments(server, name)
    return server


def _refuse_unknown_arguments(server: MCPServer[Any], name: str) -> None:
    """Make the tool reject an argument it does not take, instead of dropping it.

    MCP's argument model ignores unknown names by default. Claude may call a tool whose schema
    it has not loaded and guess a name: bfs_set_project(path=...) then ran with no project_root
    and created a folder next to the data instead of the one the user named, and reported success.
    """
    tool = server._tool_manager.get_tool(name)
    if tool is None:  # pragma: no cover - add_tool just registered it
        return
    base = tool.fn_metadata.arg_model
    strict = cast(
        type[ArgModelBase],
        type(base.__name__, (base,), {"model_config": ConfigDict(**base.model_config, extra="forbid")}),
    )
    tool.fn_metadata.arg_model = strict
    tool.parameters = strict.model_json_schema(by_alias=True)
