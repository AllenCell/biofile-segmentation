"""Stand-in for the Claude Code CLI in tests: same flags, the real MCP endpoint, scripted behaviour.

``auth status --json`` answers with ``BFS_TEST_AUTH_JSON``. A ``-p`` run appends its argv to
``BFS_TEST_ARGV_LOG``, then, depending on the prompt: refuses the sign-in (``REJECT``), reports a
lost conversation for ``--resume gone``, answers the one-turn sign-in check, hangs after one event
(``HANG``), names its model and then fails without a result (``INIT_THEN_FAIL``), ends its reply on a
question (``ASK_ME``), saves a note with bfs_remember (``REMEMBER_THIS``), or connects to the
loopback endpoint with the bearer token from ``--mcp-config``, calls bfs_status,
bfs_propose_params and bfs_focus_page, and streams Claude-style JSON events.
"""

import asyncio
import json
import os
import sys
import time

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


def _emit(event: dict) -> None:
    print(json.dumps(event), flush=True)


def main() -> None:
    args = sys.argv[1:]
    if args[:2] == ["auth", "status"]:
        print(os.environ.get("BFS_TEST_AUTH_JSON", '{"loggedIn": true, "authMethod": "claude.ai"}'))
        return
    log = os.environ.get("BFS_TEST_ARGV_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(args) + "\n")
    sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    prompt = sys.stdin.read()
    prompt_log = os.environ.get("BFS_TEST_PROMPT_LOG")
    if prompt_log:
        with open(prompt_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(prompt) + "\n")
    model = args[args.index("--model") + 1] if "--model" in args else "default"
    usage = {
        "claude-haiku-4-5-20251001": {"inputTokens": 900, "outputTokens": 9},
        f"claude-{model}-test": {"inputTokens": 2, "outputTokens": 4, "cacheReadInputTokens": 27845},
    }
    if "REJECT" in prompt:
        _emit(
            {
                "type": "result",
                "is_error": True,
                "api_error_status": 401,
                "result": 'Failed to authenticate. API Error: 401 {"error":{"message":"OAuth access token is invalid."}}',
            }
        )
        sys.exit(1)
    if "--resume" in args and args[args.index("--resume") + 1] == "gone":
        _emit({"type": "result", "is_error": True, "result": "No conversation found with session ID: gone"})
        sys.exit(1)
    if args[args.index("--max-turns") + 1] == "1":
        print(json.dumps({"type": "result", "is_error": False, "result": "OK", "modelUsage": usage}))
        return
    if "HANG" in prompt:
        _emit({"type": "assistant", "message": {"content": [{"type": "text", "text": "Working on it."}]}})
        time.sleep(120)
        return
    if "INIT_THEN_FAIL" in prompt:
        # The real CLI names the model its alias resolved to before answering.
        _emit({"type": "system", "subtype": "init", "session_id": "sess-init", "model": "claude-sonnet-5-5"})
        print("API Error: 529 overloaded", file=sys.stderr, flush=True)
        sys.exit(1)
    if "SILENT" in prompt:
        _emit({"type": "result", "is_error": False, "result": "", "session_id": "sess-silent"})
        return
    session_id = args[args.index("--resume") + 1] if "--resume" in args else "sess-1"
    if "ASK_ME" in prompt:
        _emit(
            {"type": "result", "is_error": False, "session_id": session_id, "result": "Which microscope did you use?"}
        )
        return
    with open(args[args.index("--mcp-config") + 1], encoding="utf-8") as handle:
        server = json.load(handle)["mcpServers"]["bfs"]
    if "REMEMBER_THIS" in prompt:

        async def remember() -> None:
            http = httpx2.AsyncClient(headers=server["headers"], timeout=60)
            async with Client(streamable_http_client(server["url"], http_client=http)) as client:
                note = {"note": "Nuclei are always channel 1.", "scope": "all_projects"}
                saved = await client.call_tool("bfs_remember", note)
                assert saved.structured_content["ok"], saved.structured_content

        asyncio.run(remember())
        _emit({"type": "result", "is_error": False, "session_id": session_id, "result": "Saved a note."})
        return
    allowed = args[args.index("--allowedTools") + 1].split(",")
    assert "mcp__bfs__bfs_propose_params" in allowed and "Bash" not in allowed

    async def run() -> None:
        http = httpx2.AsyncClient(headers=server["headers"], timeout=60)
        async with Client(streamable_http_client(server["url"], http_client=http)) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert "bfs_run_pipeline" in names
            _emit(
                {
                    "type": "assistant",
                    "message": {"content": [{"type": "tool_use", "name": "mcp__bfs__bfs_status", "input": {}}]},
                }
            )
            status = await client.call_tool("bfs_status", {})
            assert status.structured_content["ok"], status.structured_content
            change = {
                "name": "voxel_xy_um",
                "value": 0.1625,
                "reason": "From the file.",
                "evidence": "bfs_inspect_data: voxel_size_x_um",
            }
            _emit(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "name": "mcp__bfs__bfs_propose_params", "input": {"changes": [change]}}
                        ]
                    },
                }
            )
            proposed = await client.call_tool("bfs_propose_params", {"changes": [change]})
            assert proposed.structured_content["ok"], proposed.structured_content
            await client.call_tool("bfs_focus_page", {"page": "load_data"})
            _emit({"type": "assistant", "message": {"content": [{"type": "text", "text": "Proposed the pixel size."}]}})

    asyncio.run(run())
    _emit(
        {
            "type": "result",
            "is_error": False,
            "num_turns": 4,
            "duration_ms": 2100,
            "total_cost_usd": 0.01,
            "session_id": session_id,
            "modelUsage": usage,
            "result": "I proposed voxel_xy_um = 0.1625 from the file metadata. Apply it on Home.",
        }
    )


if __name__ == "__main__":
    main()
