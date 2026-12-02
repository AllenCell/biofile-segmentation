"""The router runs the Claude Code CLI against the loopback MCP endpoint (a scripted stand-in CLI here)."""

from __future__ import annotations

import json
import socket
import subprocess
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
    model_display_name,
    split_command,
    unavailable_hint,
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
    assert "--disable-slash-commands" in args, "the user's personal Claude Code skills stay out of the assistant"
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
    assert "--disable-slash-commands" in verify_args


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


def test_the_endpoint_outlasts_the_clis_idle_connection_pool(router):
    """The CLI's fetch (Bun) keeps an idle socket pooled for 5 minutes and reuses it. A server that
    closes it first races the next tool call, which then fails with ECONNRESET without running."""
    router.endpoint.start()
    assert router.endpoint.server.config.timeout_keep_alive > 300


@pytest.mark.slow
def test_a_connection_idle_past_uvicorns_default_keep_alive_still_serves_the_next_call(router):
    url = router.endpoint.start()
    port = int(url.rsplit(":", 1)[1].split("/")[0])
    request = f"GET /missing HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {router.endpoint.token}\r\n\r\n"

    def status_line(conn: socket.socket) -> bytes:
        reply = b""
        while b"\r\n\r\n" not in reply:
            chunk = conn.recv(65536)
            if not chunk:
                return b"closed by the server"
            reply += chunk
        head, _, body = reply.partition(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length")
        )
        while len(body) < length:
            chunk = conn.recv(65536)
            if not chunk:
                return b"closed by the server"
            body += chunk
        return head.split(b"\r\n")[0]

    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn:
        conn.sendall(request.encode())
        assert status_line(conn) == b"HTTP/1.1 404 Not Found"
        time.sleep(6)  # past uvicorn's 5 s default: a reuse that lands as the server closes gets ECONNRESET
        conn.sendall(request.encode())
        assert status_line(conn) == b"HTTP/1.1 404 Not Found"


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


DLL_ERROR = "DLL load failed while importing _win32sysloader: The specified module could not be found."


def _break_mcp_import(monkeypatch, error: ImportError) -> None:
    """Make importing the MCP server fail the way mcp does when pywin32 cannot load (Windows 3.14t)."""
    import builtins

    import bfs2.ui.assistant as package

    real_import = builtins.__import__

    def failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and (name == "mcp" or name.startswith("mcp.")):
            raise error
        return real_import(name, globals, locals, fromlist, level)

    # Forget the already-imported server module, so the next import re-runs its `from mcp.server import ...`.
    monkeypatch.delitem(sys.modules, "bfs2.ui.assistant.server", raising=False)
    monkeypatch.delattr(package, "server", raising=False)
    monkeypatch.setattr(builtins, "__import__", failing_import)


def _free_threaded(monkeypatch) -> None:
    import sysconfig

    real = sysconfig.get_config_var
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: 1 if name == "Py_GIL_DISABLED" else real(name))


def test_an_mcp_that_cannot_load_makes_the_assistant_unavailable_instead_of_failing_the_send(
    router, monkeypatch, caplog
):
    """On Windows 3.14t, mcp's pywin32 import fails; the first message used to die with that traceback."""
    _free_threaded(monkeypatch)
    _break_mcp_import(monkeypatch, ImportError(DLL_ERROR, name="_win32sysloader"))
    with caplog.at_level("WARNING", logger="bfs2.ui.assistant.router"):
        with pytest.raises(ValueError, match="needs pywin32"):
            router.submit("Set up my data")
        assert router.session.snapshot()["requests"] == []
        info = router.describe()
        with pytest.raises(ValueError, match="needs pywin32"):
            router.verify()
    assert info["available"] is False and info["usable"] is False and info["cli_found"] is True
    assert "needs pywin32" in info["hint"] and "free-threaded Python" in info["hint"] and "3.13" in info["hint"]
    # Logged once with the original traceback, however often the page asks.
    [record] = [r for r in caplog.records if r.levelname == "WARNING"]
    assert record.exc_info is not None and DLL_ERROR in str(record.exc_info[1])
    assert _argv(router) == []


def test_concurrent_unavailable_checks_import_the_server_once(router, monkeypatch, caplog):
    """Two tabs asking at once must not both run a failing import and log two tracebacks."""
    import builtins
    import threading

    _break_mcp_import(monkeypatch, ImportError(DLL_ERROR, name="_win32sysloader"))
    failing_import = builtins.__import__
    attempts = []

    def slow_failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and (name == "mcp" or name.startswith("mcp.")):
            attempts.append(name)
            time.sleep(0.3)  # long enough for every other thread to reach the check
        return failing_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", slow_failing_import)
    start = threading.Barrier(4)
    results: list[str | None] = []

    def ask() -> None:
        start.wait()
        results.append(router.unavailable())

    threads = [threading.Thread(target=ask) for _ in range(4)]
    with caplog.at_level("WARNING", logger="bfs2.ui.assistant.router"):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    assert len(attempts) == 1
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
    assert len(results) == 4 and all(r is not None and "needs pywin32" in r for r in results)


def test_the_unavailable_hint_names_pywin32_only_when_it_failed(monkeypatch):
    assert "needs pywin32, which failed to load (" in unavailable_hint(ImportError(DLL_ERROR))
    other = unavailable_hint(ImportError("No module named 'mcp'", name="mcp"))
    assert other.startswith("The Claude assistant could not load its MCP server") and "pywin32" not in other
    _free_threaded(monkeypatch)
    hint = unavailable_hint(ImportError(DLL_ERROR))
    assert f"({sys.version_info.major}.{sys.version_info.minor}t)" in hint and "current installer" in hint


def test_the_unavailable_hint_ignores_a_directory_named_win32():
    """Only the failing module and file names count, not where BFS2 happens to be installed."""
    code = compile("raise ImportError(\"No module named 'mcp'\", name='mcp')", r"C:\win32\BFS\bfs2\server.py", "exec")
    try:
        exec(code)
    except ImportError as exc:
        hint = unavailable_hint(exc)
    assert hint.startswith("The Claude assistant could not load its MCP server") and "pywin32" not in hint


def test_a_missing_cli_says_to_restart_bfs2_and_links_the_setup_page(router):
    hint = AssistantRouter(router.session, command=["definitely-not-claude-xyz"]).describe()["hint"]
    assert "https://code.claude.com/docs/en/setup" in hint and "claude auth login" in hint
    assert "restart BFS2 (close its window and its console)" in hint and "reload this page" not in hint


def test_model_display_name():
    assert model_display_name("claude-sonnet-5-5") == "Sonnet 5.5"
    assert model_display_name("claude-opus-5-5") == "Opus 5.5"
    assert model_display_name("claude-haiku-4-5-20251001") == "Haiku 4.5"
    assert model_display_name("claude-sonnet-4-20250514") == "Sonnet 4"
    assert model_display_name("claude-opus-5-5[1m]") == "Opus 5.5"
    assert model_display_name("claude-sonnet-test") == "claude-sonnet-test"
    assert model_display_name("gpt-x") == "gpt-x"


def test_a_run_that_fails_before_its_result_still_records_the_model_it_resolved_to(router):
    router.submit("INIT_THEN_FAIL", model="sonnet")
    request = _wait(router)
    assert request["status"] == "failed" and "overloaded" in request["error"]
    assert request["summary"]["model"] == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (subprocess.TimeoutExpired(["claude"], 1), "did not finish within"),
        (RuntimeError("worker crashed"), "worker crashed"),
    ],
    ids=["timeout", "worker-exception"],
)
def test_a_run_that_times_out_or_crashes_after_init_still_records_its_model(router, monkeypatch, error, message):
    """The timeout and worker-exception paths end a run without a result, like a failure does."""

    def finish(_request, _outcome):
        raise error

    monkeypatch.setattr(router, "_finish", finish)
    router.submit("INIT_THEN_FAIL", model="sonnet")
    request = _wait(router)
    assert request["status"] == "failed" and message in request["error"]
    assert request["summary"]["model"] == "claude-sonnet-5-5"


def test_the_child_keeps_no_memory_or_instructions_of_its_own(router, monkeypatch):
    """Claude Code's auto-memory (a per-machine folder) and CLAUDE.md files must not reach the assistant.

    A live run before this answered "yes" to both: its instructions described a file-based memory at
    ~/.claude/projects/<cwd>/memory and carried the user's own ~/.claude/CLAUDE.md.
    """
    monkeypatch.setenv("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "0")
    env = router._child_env()
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"


def test_a_note_claude_saves_is_recorded_under_its_reply(router):
    router.submit("REMEMBER_THIS please")
    request = _wait(router)
    assert request["status"] == "answered", request
    [saved] = request["memory"]["saved"]
    assert (saved["scope"], saved["text"]) == ("all_projects", "Nuclei are always channel 1.")
    assert request["memory"]["removed"] == []
    router.submit("Thanks")
    assert "memory" not in _wait(router), "a reply that saved nothing records nothing"


def test_a_reply_that_moved_the_project_lists_only_the_notes_it_saved(router, tmp_path, monkeypatch):
    """bfs_set_project moved the conversation into a folder that already held notes: those are not
    "saved" by this reply (each would get a Forget button), and the scratch folder's are not "removed"."""
    from bfs2.ui.assistant import router as router_mod
    from bfs2.ui.assistant.notes import add_note, list_notes

    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path / "memory"))
    add_note(router.session.project_root, "Scratch folder note.", scope="project", by="claude")
    target = tmp_path / "lab"
    target_csv = target / "configs" / "processing_parameters.csv"
    ensure_default_params(target_csv)
    # Written in the same second the request starts: its timestamp alone cannot tell it apart.
    add_note(target, "The lab folder's own older note.", scope="project", by="user")

    def move_and_remember(request, config_path, *, resume):
        router.session.relocate(target, target_csv)
        assert router.tools.bfs_remember("Saved after the move.", "project")["ok"]
        return router_mod.CliOutcome({"result": "Moved."}, 0, "", "Moved.", False)

    monkeypatch.setattr(router, "_invoke", move_and_remember)
    router.submit("Use the lab folder")
    request = _wait(router)
    assert [n["text"] for n in request["memory"]["saved"]] == ["Saved after the move."], request["memory"]
    assert request["memory"]["removed"] == []
    assert {n.text for n in list_notes(target)} >= {"The lab folder's own older note.", "Saved after the move."}


def test_answering_claudes_question_sends_the_learning_instruction(router, monkeypatch):
    log = router.session.project_root / "prompts.jsonl"
    monkeypatch.setenv("BFS_TEST_PROMPT_LOG", str(log))
    router.submit("ASK_ME before you set the voxel size")
    assert _wait(router)["answer"] == "Which microscope did you use?"
    router.submit("The lattice light-sheet, 0.145 um isotropic.")
    _wait(router)
    first, second = (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
    assert "Learning from the user" not in first
    assert "this message answers your question 'Which microscope did you use?'" in second
    assert second.index("Learning from the user") < second.index("The user wrote:")


def test_the_prompt_carries_a_recipes_guidance_after_the_notes_only_when_it_has_some(router, tmp_path, monkeypatch):
    from bfs2.config.params_io import update_params_in_csv
    from bfs2.ui.assistant.router import MAX_GUIDANCE_PROMPT_CHARS, build_prompt

    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path / "memory"))
    library = tmp_path / "library"
    monkeypatch.setenv("BFS_RECIPE_LIBRARY", str(library))
    lessons = ["Check the masks in XZ."] + [f"Lesson {i}: " + "x" * 480 for i in range(10)]
    for recipe_id, guidance in (("plain", []), ("taught", lessons)):
        (library / recipe_id).mkdir(parents=True)
        descriptor = {"name": recipe_id, "status": "draft", "guidance": guidance}
        (library / recipe_id / "recipe.json").write_text(json.dumps(descriptor), encoding="utf-8")
    own = tmp_path / "memory" / "recipes" / "own.json"  # a user's own recipe, edited to hold guidance
    own.parent.mkdir(parents=True)
    own.write_text(
        json.dumps({"recipe_id": "own", "status": "candidate", "source": "shipped", "guidance": lessons}),
        encoding="utf-8",
    )
    request = {"id": "r1", "text": "hello"}

    def prompt_for(recipe_id: str) -> str:
        update_params_in_csv(router.session.params_csv, {"recipe_id": recipe_id})
        return build_prompt(request, router.session)

    for recipe_id in ("", "plain", "gone", "own"):
        prompt = prompt_for(recipe_id)
        assert "Guidance for" not in prompt and f"came from: {recipe_id or 'none'}" in prompt, recipe_id
    prompt = prompt_for("taught")
    start = prompt.index("Guidance for taught")
    assert prompt.index("Notes from earlier sessions") < start < prompt.index("The user wrote:")
    block = prompt[start : prompt.index("The user wrote:")]
    assert "- Check the masks in XZ." in block and "Lesson 5:" in block and "Lesson 6:" not in block
    assert "4 more left out for length" in block and len(block) < MAX_GUIDANCE_PROMPT_CHARS + 300


def test_notes_that_cannot_be_read_do_not_fail_the_reply(router, monkeypatch, caplog):
    from bfs2.ui.assistant import router as router_mod

    def unreadable(_root):
        raise OSError("share offline")

    monkeypatch.setattr(router_mod, "list_notes", unreadable)
    with caplog.at_level("WARNING", logger="bfs2.ui.assistant.router"):
        router.submit("REMEMBER_THIS please")
        request = _wait(router)
    assert request["status"] == "answered" and "memory" not in request
    assert "share offline" in caplog.text


# ---------------------------------------------------------------- request time limit
@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (None, 360 * 60.0),
        ("", 360 * 60.0),
        ("90", 90 * 60.0),
        ("0", None),
        ("off", None),
        ("None", None),
        ("-5", None),
        ("soon", 360 * 60.0),  # a typo keeps the default rather than removing the limit
        ("nan", 360 * 60.0),  # parses as a float, but is not a limit: the default
        ("inf", None),
    ],
)
def test_the_request_time_limit_comes_from_the_environment(monkeypatch, env, expected):
    from bfs2.ui.assistant.router import request_timeout_seconds

    if env is None:
        monkeypatch.delenv("BFS_ASSISTANT_TIMEOUT_MINUTES", raising=False)
    else:
        monkeypatch.setenv("BFS_ASSISTANT_TIMEOUT_MINUTES", env)
    assert request_timeout_seconds() == expected


def test_an_explicit_time_limit_wins_and_zero_means_none(monkeypatch):
    from bfs2.ui.assistant.router import request_timeout_seconds

    monkeypatch.setenv("BFS_ASSISTANT_TIMEOUT_MINUTES", "off")
    assert request_timeout_seconds(120) == 120.0
    assert request_timeout_seconds(0) is None


def test_the_default_limit_outlasts_an_hour_long_run(tmp_path, monkeypatch):
    # The old 3600 s ended a request while Claude watched a 2.5 h lattice segmentation it had started.
    monkeypatch.delenv("BFS_ASSISTANT_TIMEOUT_MINUTES", raising=False)
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    made = AssistantRouter(AssistantSession(tmp_path, csv), command=[sys.executable, str(FAKE_CLI)])
    try:
        assert made.timeout_seconds is not None and made.timeout_seconds >= 6 * 3600
    finally:
        made.close()


def test_a_request_runs_with_no_time_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("BFS_ASSISTANT_TIMEOUT_MINUTES", "off")
    monkeypatch.setenv("BFS_TEST_ARGV_LOG", str(tmp_path / "argv.jsonl"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BFS_ASSISTANT_MODE", raising=False)
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    made = AssistantRouter(session, command=[sys.executable, str(FAKE_CLI)])
    try:
        assert made.timeout_seconds is None
        made.submit("hello")
        request = _wait(made)
        assert request["status"] == "answered"
    finally:
        made.close()
