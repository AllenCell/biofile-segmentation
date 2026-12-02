"""The MCP server that exposes one project's ``bfs_*`` tools to the Claude Code CLI."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from .tools import AssistantTools

INSTRUCTIONS = (
    "Tools for setting up and running a BFS2 bioimage analysis project. Quote only figures the tools return; "
    "parameter changes are proposals the user approves in the app; runs use the saved parameters."
)


def create_server(tools: AssistantTools) -> MCPServer[Any]:
    server: MCPServer[Any] = MCPServer("BFS2", instructions=INSTRUCTIONS, log_level="WARNING")
    for name in AssistantTools.TOOL_NAMES:
        server.add_tool(getattr(tools, name), name=name)
    return server
