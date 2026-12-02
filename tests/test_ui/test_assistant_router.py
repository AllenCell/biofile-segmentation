"""The router runs the Claude Code CLI against the loopback MCP endpoint (a scripted stand-in CLI here)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("uvicorn")

from bfs2.config.params_io import ensure_default_params, load_params_csv
from bfs2.ui.assistant import get_router
from bfs2.ui.assistant.router import (
    BLOCKED_TOOLS,
    AssistantRouter,
    answering_model,
    auth_failure,
    describe_tool_call,
    split_command,
)
from bfs2.ui.assistant.session import AssistantSession

pytestmark = pytest.mark.integration

FAKE_CLI = Path(__file__).resolve().parents[1] / "fixtures" / "fake_claude_cli.py"


@pytest.fixture
def router(tmp_path, monkeypatch):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    monkeypatch.setenv("BFS_TEST_ARGV_LOG", str(tmp_path / "argv.jsonl"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BFS_ASSISTANT_MODE", raising=False)
    session = AssistantSession(tmp_path, csv)
    session.set_auto_apply(False)  # the fake CLI's proposal stays pending, so the test can read it
    made = AssistantRouter(session, command=[sys.executable, str(FAKE_CLI)], timeout_seconds=120)
    yield made
    made.close()


def _argv(router) -> list[list[str]]:
    log = router.session.project_root / "argv.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _wait(router, seconds=60):
    deadline = time.monotonic() + seconds
    while router.session.busy() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not router.session.busy()
    return router.session.snapshot()["requests"][-1]


def test_a_message_runs_the_cli_with_only_the_bfs_tools_and_streams_progress(router):
    router.submit("Set up my data", model="sonnet", effort="high")
    request = _wait(router)
    assert request["status"] == "answered", request
    assert request["answer"].startswith("I proposed voxel_xy_um")
    assert "Tool: bfs_status()" in request["notes"]
    assert any(note.startswith("Tool: bfs_propose_params(changes=") for note in request["notes"])
    assert "Proposed the pixel size." in request["notes"]
    assert request["summary"]["model"] == "claude-sonnet-test" and request["summary"]["num_turns"] == 4

    [args] = _argv(router)
    assert args[args.index("--model") + 1] == "sonnet" and args[args.index("--effort") + 1] == "high"
    assert "--resume" not in args and "--strict-mcp-config" in args and "--bare" not in args
    assert args[args.index("--disallowedTools") + 1] == ",".join(BLOCKED_TOOLS)
    assert args[args.index("--permission-mode") + 1] == "dontAsk"
    assert "--append-system-prompt-file" in args and args[args.index("--output-format") + 1] == "stream-json"

    # Claude's tool calls reached the session: a proposal (not a CSV write) and a page to open.
    [proposal] = router.session.pending_proposals()
    assert (proposal.name, proposal.value, proposal.request_id) == ("voxel_xy_um", "0.1625", request["id"])
    assert load_params_csv(router.session.params_csv).get("voxel_xy_um", "") == ""
    assert router.session.take_navigation() == "load_data"
    assert router.session.claude_session_id == "sess-1"
    assert not list((router.session.state_dir / "cli").glob("*.mcp.json")), "the per-request MCP config must be deleted"


def test_a_follow_up_resumes_the_conversation_and_new_chat_forgets_it(router):
    router.submit("first")
    _wait(router)
    router.submit("second")
    _wait(router)
    router.session.new_conversation()
    router.submit("third")
    _wait(router)
    runs = _argv(router)
    assert "--resume" not in runs[0]
    assert runs[1][runs[1].index("--resume") + 1] == "sess-1"
    assert "--resume" not in runs[2]


def test_a_lost_conversation_starts_a_new_one(router):
    router.session.remember_claude_session("gone")
    router.submit("hello")
    request = _wait(router)
    assert request["status"] == "answered"
    assert "Previous conversation not found; starting a new one." in request["notes"]
    first, second = _argv(router)
    assert first[first.index("--resume") + 1] == "gone" and "--resume" not in second
    assert router.session.claude_session_id == "sess-1"


def test_a_refused_sign_in_is_named_and_locks_the_box_until_a_check_passes(router):
    router.submit("REJECT please")
    request = _wait(router)
    assert request["status"] == "failed" and "OAuth access token is invalid" in request["error"]
    assert router.describe()["usable"] is False and router.describe()["signed_in"] is False
    with pytest.raises(ValueError, match="rejected Claude Code's sign-in"):
        router.submit("again")
    check = router.verify(model="haiku")
    assert check["ok"] and check["model"] == "claude-haiku-test"
    assert router.describe()["usable"] is True
    verify_args = _argv(router)[-1]
    assert verify_args[verify_args.index("--max-turns") + 1] == "1" and "--mcp-config" not in verify_args


def test_an_empty_reply_is_reported_not_shown_as_an_answer(router):
    router.submit("SILENT")
    request = _wait(router)
    assert request["status"] == "failed" and "without a reply" in request["error"]


def test_model_and_effort_cannot_smuggle_a_flag(router):
    with pytest.raises(ValueError, match="Unknown model"):
        router.submit("hi", model="--dangerously-skip-permissions")
    with pytest.raises(ValueError, match="Unknown effort"):
        router.submit("hi", effort="--bare")
    with pytest.raises(ValueError, match="Unknown model"):
        router.verify(model="-x")
    assert _argv(router) == []


def test_the_child_does_not_inherit_a_parent_claude_session(router, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "parent")
    env = router._child_env()
    assert not {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID"} & env.keys()


def test_an_api_key_switches_to_bare_mode(router, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    router.submit("hello")
    _wait(router)
    args = _argv(router)[0]
    assert "--bare" in args and "--settings" not in args
    assert "ANTHROPIC_API_KEY" in router.describe()["hint"]


def test_a_signed_out_cli_is_refused_before_queueing(router, monkeypatch):
    monkeypatch.setenv("BFS_TEST_AUTH_JSON", '{"loggedIn": false}')
    router._probe_auth()
    assert router.describe()["usable"] is False
    with pytest.raises(ValueError, match="not signed in"):
        router.submit("hello")
    assert router.session.snapshot()["requests"] == []


def test_missing_cli_and_off_mode_are_explained(router, tmp_path):
    missing = AssistantRouter(router.session, command=["definitely-not-claude-xyz"])
    assert missing.describe()["cli_found"] is False and "was not found" in missing.describe()["hint"]
    with pytest.raises(ValueError, match="not on PATH"):
        missing.submit("hi")
    with pytest.raises(ValueError, match="not on PATH"):
        missing.verify()
    off = AssistantRouter(router.session, mode="off")
    assert "switched off" in off.describe()["hint"] and off.describe()["usable"] is False
    with pytest.raises(ValueError, match="switched off"):
        off.submit("hi")
    with pytest.raises(ValueError, match="BFS_ASSISTANT_MODE"):
        AssistantRouter(router.session, mode="inbox")  # type: ignore[arg-type]


def test_the_endpoint_refuses_requests_without_the_bearer_token(router):
    import httpx

    url = router.endpoint.start()
    response = httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=10)
    assert response.status_code == 401


def test_get_router_keeps_one_router_per_project(tmp_path):
    first = get_router(tmp_path, tmp_path / "a.csv")
    again = get_router(tmp_path, tmp_path / "b.csv")
    assert first is again and again.session.params_csv == tmp_path / "b.csv"


def test_helpers():
    usage = {
        "small": {"inputTokens": 900, "outputTokens": 50},
        "big": {"inputTokens": 2, "cacheReadInputTokens": 30000},
    }
    assert answering_model(usage) == "big" and answering_model({}) is None
    assert auth_failure({"api_error_status": 401}, "whatever") == "whatever"
    assert auth_failure(None, 'authentication_error "message": "Invalid bearer" y') == "Invalid bearer"
    assert auth_failure(None, "fine") is None
    assert auth_failure({"api_error_status": 500}, "server busy") is None
    assert describe_tool_call("mcp__bfs__bfs_status", {}) == "bfs_status()"
    long = describe_tool_call("mcp__bfs__bfs_inspect_data", {"path": "x" * 100, "scene": 2})
    assert long.startswith("bfs_inspect_data(path=" + "x" * 80 + "...") and long.endswith("scene=2)")


def test_the_command_resolves_like_which_and_keeps_windows_paths(router, monkeypatch):
    import shutil

    from bfs2.ui.assistant import router as router_mod

    assert router._argv()[0] == shutil.which(sys.executable)
    missing = AssistantRouter(router.session, command=["no-such-claude", "--flag"])
    assert missing._argv() == ["no-such-claude", "--flag"]
    assert split_command("npx claude") == ["npx", "claude"]
    monkeypatch.setattr(router_mod.os, "name", "nt")
    assert split_command(r'"C:\Program Files\Claude\claude.exe" --model opus') == [
        r"C:\Program Files\Claude\claude.exe",
        "--model",
        "opus",
    ]
    assert split_command(r"C:\Users\me\.local\bin\claude.exe") == [r"C:\Users\me\.local\bin\claude.exe"]


def test_a_failure_while_streaming_does_not_leave_claude_running(router, monkeypatch):
    """An exception reading the CLI's output used to skip the wait, leaving it running until the timeout."""
    import subprocess

    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        return proc

    def broken_stream(request_id, event):
        raise RuntimeError("stream broke")

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    monkeypatch.setattr(router, "_note_event", broken_stream)
    request = router.session.submit_request("HANG after one event", model=None, effort=None)
    config = router._workdir() / "hang.mcp.json"
    config.write_text("{}", encoding="utf-8")
    try:
        with pytest.raises(RuntimeError, match="stream broke"):
            router._invoke(request, config, resume=None)
        assert len(started) == 1 and started[0].poll() is not None
    finally:
        for proc in started:
            proc.kill()
