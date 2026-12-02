"""Hand messages typed on the Home page to the user's local Claude Code CLI.

BFS2 makes no language-model API call of its own and holds no key. Each message
becomes a queued request; a worker thread runs ``claude -p`` with a loopback MCP
endpoint that exposes only the ``bfs_*`` tools (see ``tools.py``), denies every
built-in tool, and resumes the project's previous Claude conversation so
follow-ups keep their context. The CLI streams JSON events, which become the
progress notes the page shows while Claude works; its final result is the answer.

Ported from the Restricted Cash Optimizer's dashboard assistant, which settled
the sign-in, isolation and flag-injection questions this module inherits.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import traceback
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

from bfs2.recipes import RECIPE_PARAM, MemoryStore, shipped_guidance

from .analysis_guide import analysis_prompt
from .notes import Note, learning_nudge, list_notes, note_changes, notes_block
from .project import project_unchosen
from .session import AssistantSession
from .tools import AssistantTools

logger = logging.getLogger(__name__)

Mode = Literal["cli", "off"]
MCP_NAME = "bfs"
#: Built-ins denied by name: the assistant works through the bfs_* tools only. It can
#: read the user's images through bfs_inspect_data, never arbitrary files or a shell.
BLOCKED_TOOLS = (
    "Bash",
    "BashOutput",
    "KillShell",
    "Read",
    "Edit",
    "Write",
    "NotebookEdit",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "Task",
)
#: Aliases the Claude Code CLI resolves to the latest model of each family. None means the CLI's default.
MODEL_CHOICES = ("opus", "sonnet", "haiku", "fable")
#: Effort levels the CLI accepts for --effort.
EFFORT_CHOICES = ("low", "medium", "high", "xhigh", "max")
#: Set in the child's environment: Claude Code's own auto-memory and CLAUDE.md loading are off, so
#: BFS2's notes are the only memory and instructions it carries between sessions (both variables
#: verified in Claude Code 2.1.295; --bare already turns both off).
CHILD_ENV_OVERRIDES = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

_SETUP_PROMPT = """\
You are the setup assistant built into BFS2, a 3D bioimage analysis app (preprocess, segment nuclei and cells \
with Cellpose, extract features, classify, track, plugins, postprocess). The person typing is usually a biologist \
new to the app. You act only through the bfs_* tools and see only what they return (text, and an image when a tool \
returns one); you cannot read files or use a shell.

How to work:
- Start with bfs_status. To set up new data, inspect it with bfs_inspect_data, then look up the relevant \
parameters with bfs_list_params before proposing anything.
- From a default state, get the first run right: inspect the data; if bfs_status says project_is_default, choose \
the project folder with bfs_set_project (next to the data unless the user names one) and say where; apply a \
matching recipe if bfs_find_recipe has one; propose only what the user's goal needs (input, nuclei channel or \
Label-Free source, which steps run), because BFS2 sets the dependent settings itself and lists them under derived; \
then run bfs_check_setup for the stages you will run: it applies the fixes BFS2 can derive, and must say \
ready=true before bfs_run_pipeline or a page Run press (both refuse otherwise). Ask the user only about what is \
left as a choice.
- Lattice light-sheet data gets the lattice tracking profile (the Figure 5 tracking settings) automatically: \
bfs_propose_params and bfs_check_setup apply it once and report it under tracking_profile. Tell the user which \
settings it set and which of their own values it kept. The bead filter is not part of it and is the user's call: \
ask whether the dataset has fiducial beads before turning track_bead_filter on.
- When bfs_set_project returns needs_choice, the folder already has a parameters file: name the file and the \
settings that differ, and ask the user whether to keep this folder's settings or merge in the N settings you \
prepared. Call bfs_set_project again with on_existing="keep" or on_existing="merge" only after they answer.
- Reuse what worked before. BFS2 keeps recipes (settings saved from earlier successful runs) and logs every \
run you start; the list of saved recipes comes with each message. For new data, call bfs_find_recipe before \
optimizing anything, and tell the user which recipe you use and why. A recipe holds processing settings only: \
still set the input path, channel roles and calibration (voxel sizes, frame interval) from the data as usual. The reason \
for a recipe's values is its notes and run record; do not invent another. A shipped recipe's guidance is what its \
author learned running the workflow: follow it like the notes, and tell the user where their data differs from \
what it assumes. Recipes with source "shipped" come \
with BFS2 from its workflow guides and are read-only; a shipped "draft" holds a guide's starter settings and \
has not been validated:
  - strong match, validated, no warning: apply it with bfs_apply_recipe and do not re-optimize; check it with \
one small trial, then run.
  - a warning (the environment changed since it last ran), a weak match, a draft, or a candidate the user \
has not validated: apply it as a starting point, name the warning or differences to the user, run a small trial, and \
change only what the trial's QC or outputs show is wrong.
  - no match: optimize as below, and do not retry settings bfs_find_recipe lists as known-bad.
  - Every run result carries run_id and outcome. When a run of new or adjusted settings ends with outcome ok, \
offer to save it with bfs_propose_recipe. It is saved as a candidate: only the user can validate it (Claude \
window, Recipes), so never call a recipe validated unless its status says so. When a setting made a run fail or \
give bad results, record it with bfs_mark_known_bad.
- Change settings only with bfs_propose_params. Usually they are saved at once (status "applied") and listed \
on their page with Undo; if the tool says they await approval, they are saved only when the user applies them. \
Never say a setting is changed while it still awaits approval. Runs use the saved parameters only.
- The user is learning BFS2 by watching you: open the page that owns the settings with bfs_focus_page before \
changing them, one page at a time in pipeline order, so they see each widget change. Write each reason so it \
teaches why the value suits this data.
- Learn from the user. Each message carries notes from earlier sessions: follow them, and prefer them to your own \
defaults. When the user corrects you, answers a question you asked, repeats an explanation, or tells you how they \
work or how their data is set up (for example which crop box or file list to reuse), save it at once with \
bfs_remember so no later session needs telling, and say in your reply that you saved it. Pass scope exactly as \
project or all_projects. Delete a note that proved wrong with bfs_forget. When a message carries a "Learning from \
the user" instruction, follow it before you reply. The notes are the only memory that reaches later sessions.
- When the user asks how to back up what you learned or take it to another workstation: this project's notes \
move with the project folder; everything else (notes for all projects, recipes, run logs, known-bad settings) is \
in the memory store each message names. Give them the three ways and let them choose: Export memory under Notes \
Claude keeps in the Claude window (or bfs memory export), then merge it on the other workstation (or bfs memory \
merge); BFS_MEMORY_DIR set to the same OneDrive folder or network share on every workstation (BFS2 reads only \
assistant_notes.jsonl, so if OneDrive keeps a conflict copy beside it, they copy its lines onto the end of \
assistant_notes.jsonl and delete the copy); or BFS_MEMORY_DIR set to a clone of a private git repository that \
they commit and push themselves (the Claude assistant guide, Moving memory between your workstations, gives the \
two files to add to it). A new BFS_MEMORY_DIR starts empty, so they run bfs memory export before changing it, \
then bfs memory merge from a new terminal (one opened before the change keeps the old value). You cannot do any \
of this for them. This is their own memory: a workflow reaches other people as a recipe shipped with BFS2, not \
through it.
- Runs follow the run mode each message names (the user picks it next to the model). Drive the app: run a stage \
or the pipeline on its page so the user watches it: bfs_focus_page, save its settings with bfs_propose_params \
(for the pipeline, the steps pipeline_run_* and options such as pipeline_force_rerun), press its button with \
bfs_press_button (run_pipeline, run_segmentation, auto_tune_tracking, ...), then follow it with bfs_job_status \
and explain the progress. bfs_run_pipeline and bfs_auto_tune_tracking are refused in this mode. Run in the \
background: you may also start bfs_run_pipeline runs, which write into the PROJECT folder like a page run, so the \
app marks each stage done as it finishes and the sidebar shows the run; only a separate trial \
(separate_trial=True or a trial_name) writes to assistant_trials/ and leaves the project untouched. Still press \
the page buttons when the user asks to see a run on its page.
- bfs_tune_grid and bfs_optimize_preprocessing are sweeps with no page button and work in both modes: say \
before you start one that it runs in the background and writes to tuning/, not the project's outputs. Without a \
GPU a sweep is slow: bfs_tune_grid states its estimate and runs only a few cases unless the user confirms more, \
so ask the user before you pass confirm_cpu=True.
- Before you start anything that recomputes outputs that exist (bfs_status lists stages_with_outputs), tell the \
user what will be overwritten or skipped (the stage's skip-if-exists setting, pipeline_force_rerun). A page Run \
press or a bfs_run_pipeline run that would replace a stage's existing outputs is not started: it returns \
would_overwrite. Say what would be replaced and ask the user; only once they agree, press again with \
confirm_overwrite=True or run again with force=True (or use separate_trial=True to leave the project untouched). \
Report a press as returned: "pressed" means the click ran; follow a run with bfs_job_status rather than guessing, \
and for a preview or analysis ask the user what the page shows. Never press a button the user did not ask for or \
that the current step does not need. A Run press or run that returns ready=false failed the start-of-stage \
checks: apply the fixes with bfs_check_setup before trying again.
- Widgets that hold screen state rather than a saved setting (which file-list row Load Data inspects, the \
preview's scene, timepoint and channels, channel, crop and TIFF layout pickers) are yours to set too: \
bfs_list_widgets shows a page's widgets and their values, bfs_set_widgets sets them as the user would and can \
press a button of that page with them in place. To preview several file-list rows, set inspect_sel to each row \
index in turn with then_press="load_preview". Never ask the user to set a widget you can set.
- Before a full run, check the setup with bfs_check_setup and, in background mode, test on a small subset \
(bfs_run_pipeline with max_files=1 and a few timepoints); tell the user what the result's existing_outputs says \
the run will skip or overwrite. A subset cuts only preprocessing, so to test a few timepoints of a project that \
is already preprocessed use separate_trial=True. Check preprocessing contrast with bfs_optimize_preprocessing \
before segmenting: denoise defaults to the self-calibrated recast (denoise_method=selfcal, tuned by the selfcal_* \
parameters); sweep those when bright nuclei saturate or dim nuclei are clipped, and offer the batch-norm \
Constant Rescaling recast it returns when positions or plates must share one intensity scale. Use bfs_tune_grid \
for segmentation parameters. If a tool result carries notes, pass them on. Summarize outputs with \
bfs_summarize_outputs (it counts tracks and divisions and reports each plugin's result and tables); read a table it \
lists with bfs_read_table.
- Numbers: quote only figures a tool returned (metadata, registry defaults, sweep metrics, auto-tune estimates, \
output counts) or that the user gave you, copied exactly as returned (no rounding or arithmetic of your own), \
and say where each comes from. Never invent a measurement, a quality \
score or an outcome. A value chosen from experience rather than a tool result is a starting point: label it so \
and suggest a trial to check it. An object count is not a quality score; say what a metric does not show.
- If a tool returns ok=false, read the error and correct the call or explain the problem.

Reply in a few short paragraphs or a short list: what you found, what you proposed or ran (and whether it awaits \
approval), and the next step. Use plain punctuation (commas, colons, parentheses), not em or en dashes.
"""
#: How to set up and run BFS2, then how to analyse results with the analysis tools this build registers.
SYSTEM_PROMPT = f"{_SETUP_PROMPT}\n{analysis_prompt(AssistantTools.TOOL_NAMES)}"


@dataclass(frozen=True)
class CliOutcome:
    """One Claude Code invocation: its final ``result`` event (None when it never sent one), exit
    code, stderr tail, reply text, and whether it failed."""

    final: dict[str, Any] | None
    returncode: int
    stderr: str
    result: str
    is_error: bool

    @property
    def text(self) -> str:
        """Reply and stderr together, for matching error messages that may be in either."""
        return f"{self.result}\n{self.stderr}"


class _BearerAuth:
    """ASGI wrapper: every HTTP request must carry the session's bearer token."""

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]], token: str) -> None:
        self.app, self.expected = app, f"Bearer {token}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            supplied = next((v.decode() for k, v in scope.get("headers", []) if k.lower() == b"authorization"), "")
            if not hmac.compare_digest(supplied, self.expected):
                # Drain the body first; answering with it unread makes the server reset the
                # connection, which Windows clients see before the 401 itself.
                while True:
                    message = await receive()
                    if message["type"] != "http.request" or not message.get("more_body", False):
                        break
                body = b'{"error":"bearer token required"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


class LoopbackMcpEndpoint:
    """Streamable-HTTP MCP endpoint on 127.0.0.1 serving one project's bfs_* tools."""

    def __init__(self, tools: AssistantTools) -> None:
        self.tools = tools
        self.token = secrets.token_urlsafe(32)
        self.url: str | None = None
        self.server: Any = None
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()

    def start(self) -> str:
        with self.lock:
            if self.url is not None:
                return self.url
            import uvicorn

            from .server import create_server

            app = create_server(self.tools).streamable_http_app()
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(16)
            port = sock.getsockname()[1]
            config = uvicorn.Config(
                _BearerAuth(app, self.token),
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
                lifespan="on",
                # uvicorn's 5 s default closes sockets the CLI's fetch (Bun) still pools, so a tool call
                # after a 5 s pause can land on a closing socket and fail with ECONNRESET before it runs.
                # Bun retires an idle pooled socket after 5 minutes; an hour (also the router's default
                # run timeout) leaves closing idle sockets to the client. Loopback and token-protected,
                # so an idle socket costs nothing.
                timeout_keep_alive=3600,
            )
            self.server = uvicorn.Server(config)
            self.thread = threading.Thread(
                target=self.server.run, kwargs={"sockets": [sock]}, daemon=True, name="bfs2-assistant-mcp"
            )
            self.thread.start()
            deadline = time.monotonic() + 15
            while not self.server.started and time.monotonic() < deadline:
                if not self.thread.is_alive():
                    raise RuntimeError("The assistant's loopback MCP endpoint failed to start")
                time.sleep(0.05)
            if not self.server.started:
                raise RuntimeError("The assistant's loopback MCP endpoint did not start within 15 seconds")
            self.url = f"http://127.0.0.1:{port}/mcp"
            return self.url

    def mcp_config(self) -> dict[str, Any]:
        # The timeout covers the longest tool wait (tools.MAX_WAIT_SECONDS) with headroom.
        return {
            "mcpServers": {
                MCP_NAME: {
                    "type": "http",
                    "url": self.start(),
                    "headers": {"Authorization": f"Bearer {self.token}"},
                    "timeout": 1_500_000,
                }
            }
        }

    def stop(self) -> None:
        with self.lock:
            server, thread, self.server, self.thread, self.url = self.server, self.thread, None, None, None
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)


_MODEL_ID = re.compile(r"^claude-(?P<family>[a-z]+)-(?P<major>\d+)(?:-(?P<minor>\d{1,2}))?(?:-\d{8})?$")


def model_display_name(model_id: str) -> str:
    """A Claude model ID as people say it: ``claude-sonnet-5-5`` is "Sonnet 5.5".

    A date suffix (``-20251001``) and a context suffix (``[1m]``) are dropped; an ID of
    any other shape comes back unchanged.
    """
    match = _MODEL_ID.match(re.sub(r"\[[^\]]*\]$", "", model_id.strip()))
    if match is None:
        return model_id
    version = match["major"] + (f".{match['minor']}" if match["minor"] else "")
    return f"{match['family'].capitalize()} {version}"


def answering_model(usage: Any) -> str | None:
    """The model that carried the conversation, from the CLI's per-model usage.

    Every run also reports a small background model that can emit more output
    tokens than the one answering; what separates them is context held.
    """
    if not isinstance(usage, dict) or not usage:
        return None

    def context(item: tuple[str, Any]) -> float:
        row = item[1] if isinstance(item[1], dict) else {}
        return float(sum(row.get(k) or 0 for k in ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")))

    return str(max(usage.items(), key=context)[0])


#: Wording the CLI has used when the server refused the credential rather than the question.
#: A fallback only: the dependable signal is api_error_status 401.
_AUTH_FAILURE_MARKERS = (
    "authentication_error",
    "failed to authenticate",
    "authentication error",
    "not logged in",
    "oauth access token",
    "oauth session expired",
    "please run /login",
    "invalid x-api-key",
)
_NO_CONVERSATION = re.compile(r"no conversation found", re.IGNORECASE)


def auth_failure(parsed: dict[str, Any] | None, text: str) -> str | None:
    """The server's reason when a CLI run failed because its sign-in was refused, else None."""
    status = str(parsed.get("api_error_status")) if parsed else ""
    if status != "401" and not any(marker in text.lower() for marker in _AUTH_FAILURE_MARKERS):
        return None
    quoted = re.search(r'"message"\s*:\s*"([^"]{1,200})"', text)
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return (quoted.group(1) if quoted else first or "authentication failed")[:200]


#: What a pywin32 load failure leaves in the error or its traceback (mcp imports pywintypes on Windows).
_PYWIN32_MARKERS = ("pywintypes", "pywin32", "win32")


def unavailable_hint(exc: ImportError) -> str:
    """Why the assistant cannot start when its MCP server failed to import, and what to do about it."""
    # File names only: a directory that happens to be called win32 says nothing about pywin32.
    files = " ".join(re.split(r"[\\/]", frame.filename)[-1] for frame in traceback.extract_tb(exc.__traceback__))
    text = f"{exc} {exc.name or ''} {files}".lower()
    if not any(marker in text for marker in _PYWIN32_MARKERS):
        return f"The Claude assistant could not load its MCP server ({exc}). Reinstall BFS2 to repair it."
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        version = f"{sys.version_info.major}.{sys.version_info.minor}t"
        return (
            f"The Claude assistant needs pywin32, which failed to load on this free-threaded Python ({version}). "
            "Reinstall BFS2 with a current installer, which ships a free-threaded pywin32, "
            "or reinstall with Python 3.13 or 3.14."
        )
    return f"The Claude assistant needs pywin32, which failed to load ({exc}). Reinstall BFS2 to repair it."


def api_key_present() -> bool:
    """Whether the child can authenticate from the environment rather than a stored login."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def describe_tool_call(name: str, arguments: Any) -> str:
    """One progress line for a tool call, e.g. ``bfs_inspect_data(path=D:/x.nd2)``."""
    short = name.removeprefix(f"mcp__{MCP_NAME}__")
    if not isinstance(arguments, dict) or not arguments:
        return f"{short}()"
    parts = []
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        parts.append(f"{key}={text[:80] + '...' if len(text) > 80 else text}")
    return f"{short}({', '.join(parts)})"


def split_command(text: str) -> list[str]:
    """Split BFS_ASSISTANT_COMMAND; on Windows without eating the backslashes of a path."""
    if os.name != "nt":
        return shlex.split(text)
    return [token.strip('"') for token in shlex.split(text, posix=False)]


#: Recipe lines sent with each message; bfs_find_recipe searches all of them.
MAX_INDEX_LINES = 40


def recipe_index() -> str:
    """The saved recipes, one line each, validated first; a store that cannot be read says so."""
    store = MemoryStore()
    try:
        lines = store.index_lines()
    except OSError as exc:
        return f"Saved recipes: the store at {store.root} could not be read ({exc})."
    if not lines:
        return f"Saved recipes: none yet (store: {store.root})."
    shown = lines[:MAX_INDEX_LINES]
    more = f"\n({len(lines) - len(shown)} more; bfs_find_recipe searches them all.)" if len(lines) > len(shown) else ""
    return (
        f"Saved recipes (store: {store.root}; id | data | status | runs | last ok):\n"
        + "\n".join(f"- {line}" for line in shown)
        + more
    )


#: Most guidance text sent with one message, apart from the notes' own cap; bfs_get_recipe returns all of it.
MAX_GUIDANCE_PROMPT_CHARS = 3000


def guidance_block(recipe_id: str) -> str:
    """The guidance of the recipe the settings came from, within ``MAX_GUIDANCE_PROMPT_CHARS``; "" when it has none."""
    if not recipe_id:
        return ""
    try:
        guidance = shipped_guidance(MemoryStore().get_recipe(recipe_id))
    except (OSError, ValueError):
        return ""  # a recipe that is gone or cannot be read has no guidance to send
    lines, used = [], 0
    for entry in guidance:
        line = f"- {entry}"
        if used + len(line) > MAX_GUIDANCE_PROMPT_CHARS:
            break
        lines.append(line)
        used += len(line)
    if not lines:
        return ""
    left_out = (
        f"\n({len(guidance) - len(lines)} more left out for length; bfs_get_recipe returns them all.)"
        if len(lines) < len(guidance)
        else ""
    )
    return (
        f"Guidance for {recipe_id} (what its author learned running it; follow it like the notes):\n"
        + "\n".join(lines)
        + left_out
    )


#: The run-mode line each message carries; the tools enforce the same mode.
RUN_MODE_PROMPTS = {
    "app": "Run mode: Drive the app. Run stages and the pipeline by pressing their page buttons (bfs_press_button); "
    "bfs_run_pipeline and bfs_auto_tune_tracking are refused.",
    "background": "Run mode: Run in the background. You may start bfs_run_pipeline runs, which write into the "
    "project folder (separate_trial=True writes to assistant_trials/ instead); press the page buttons when the user "
    "wants to watch a run on its page.",
}


def project_line(project_root: Path) -> str:
    """The prompt's first line: the project folder, and whether one was chosen at all."""
    if project_unchosen(project_root):
        return (
            f"BFS2 project folder: {project_root} (BFS2's default folder: no project chosen yet; "
            "choose one with bfs_set_project before running anything)"
        )
    return f"BFS2 project folder: {project_root}"


def build_prompt(request: dict[str, Any], session: AssistantSession) -> str:
    """The message sent on stdin: where the user is working, the run mode, the saved recipes, and the user's words.

    The recipe list comes from Python on every message rather than from a Claude Code hook: the
    CLI runs with hooks switched off, and only the bfs_* tools reach it.
    """
    nudge = learning_nudge(request, session.snapshot()["requests"], session.claude_session_id)
    recipe_id = session.current_params().get(RECIPE_PARAM, "").strip()
    guidance = guidance_block(recipe_id)
    return (
        f"{project_line(session.project_root)}\n"
        f"Parameters file: {session.params_csv}\n"
        f"Recipe these settings came from: {recipe_id or 'none'}\n"
        f"{RUN_MODE_PROMPTS[session.request_run_mode(request.get('id'))]}\n"
        f"{recipe_index()}\n\n"
        f"{notes_block(session.project_root)}\n\n"
        + (f"{guidance}\n\n" if guidance else "")
        + (f"{nudge}\n\n" if nudge else "")
        + f"The user wrote:\n<message>\n{request['text']}\n</message>"
    )


#: Default limit on one Claude request, in minutes. Claude may wait on a run inside a request (it watches the
#: stage it started and reports the result), and a lattice-scale run outlasts an hour: 30 frames of 3.8 GB
#: stacks took over two hours to segment, and the old 60-minute limit ended the request mid-run.
DEFAULT_TIMEOUT_MINUTES = 360.0
#: Values of BFS_ASSISTANT_TIMEOUT_MINUTES that switch the limit off.
_NO_LIMIT = {"0", "off", "none", "no", "false", "unlimited"}


def request_timeout_seconds(timeout_seconds: float | None = None) -> float | None:
    """The limit on one Claude request in seconds, or None for no limit.

    An explicit ``timeout_seconds`` wins (0 or less = no limit). Otherwise ``BFS_ASSISTANT_TIMEOUT_MINUTES``
    sets it in minutes, where 0, off or none switches it off; unset, it is DEFAULT_TIMEOUT_MINUTES. A value that
    is not a number is reported and the default is used, so a typo never removes the limit by accident.
    """
    if timeout_seconds is not None:
        if math.isnan(timeout_seconds):
            return DEFAULT_TIMEOUT_MINUTES * 60
        return float(timeout_seconds) if 0 < timeout_seconds < math.inf else None
    raw = os.environ.get("BFS_ASSISTANT_TIMEOUT_MINUTES", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_MINUTES * 60
    if raw.lower() in _NO_LIMIT:
        return None
    try:
        minutes = float(raw)
        if math.isnan(minutes):
            raise ValueError(raw)
    except ValueError:
        logger.warning(
            "BFS_ASSISTANT_TIMEOUT_MINUTES=%r is not a number of minutes (or off); using %g minutes",
            raw,
            DEFAULT_TIMEOUT_MINUTES,
        )
        return DEFAULT_TIMEOUT_MINUTES * 60
    return minutes * 60 if 0 < minutes < math.inf else None  # inf, like 0 and off, means no limit


class AssistantRouter:
    """Runs queued Home-page messages through the Claude Code CLI, one at a time, for one project."""

    UNKNOWN_AUTH: ClassVar[dict[str, Any]] = {"known": False, "signed_in": None, "method": None}

    def __init__(
        self,
        session: AssistantSession,
        *,
        mode: Mode | None = None,
        command: list[str] | None = None,
        timeout_seconds: float | None = None,
        max_turns: int = 60,
    ) -> None:
        self.session = session
        chosen = mode or os.environ.get("BFS_ASSISTANT_MODE") or "cli"
        if chosen not in ("cli", "off"):
            raise ValueError("BFS_ASSISTANT_MODE must be cli or off")
        self.mode: Mode = chosen  # type: ignore[assignment]
        env_command = os.environ.get("BFS_ASSISTANT_COMMAND")
        self.command = list(command) if command else split_command(env_command) if env_command else ["claude"]
        # None: no limit (BFS_ASSISTANT_TIMEOUT_MINUTES=off); see request_timeout_seconds
        self.timeout_seconds, self.max_turns = request_timeout_seconds(timeout_seconds), max_turns
        self._current_request: str | None = None
        self.tools = AssistantTools(session, request_id=lambda: self._current_request)
        self.endpoint = LoopbackMcpEndpoint(self.tools)
        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self._process: subprocess.Popen[str] | None = None
        self._cancelled = False
        self._auth: tuple[float, dict[str, Any]] | None = None
        self._probing = False
        # The server's reason once a real request was refused. `auth status` reads what is
        # stored, not what the server accepts, so only a successful request clears it.
        self._rejected: str | None = None
        self._auth_lock = threading.Lock()
        # Held across the check, the import and the cache write, so two tabs import (and log) once.
        self._server_lock = threading.Lock()
        self._server_checked = False
        self._unavailable: str | None = None
        #: The model the running request's CLI resolved its alias to (its ``system``/``init`` event).
        self._init_model: str | None = None

    # ------------------------------------------------------------------ sign-in
    def _child_env(self) -> dict[str, str]:
        """A GUI started from a Claude Code terminal must not look like a nested session to the child.

        Nor may the child inherit that terminal's session id: it would write this project's
        conversation into the user's own one.
        """
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("CLAUDECODE") and k not in ("CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID")
        }
        # BFS2's notes are the assistant's only memory. Claude Code's own auto-memory lives in a per-machine
        # folder (~/.claude/projects/<cwd>/memory) that never travels with the project, and its instructions
        # name file tools this child is denied; CLAUDE.md files (the user's own, or a repository's above the
        # project) are instructions for the user's coding sessions, not for this assistant.
        env.update(CHILD_ENV_OVERRIDES)
        return env

    def _probe_auth(self) -> None:
        state = dict(self.UNKNOWN_AUTH)
        try:
            probe = subprocess.run(
                [*self._argv(), "auth", "status", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                timeout=20,
                env=self._child_env(),
                check=False,
            )
            payload = json.loads(probe.stdout.strip() or "{}")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            payload = None  # an older CLI without the subcommand, or one that hung: stay unknown
        if isinstance(payload, dict) and "loggedIn" in payload:
            state = {
                "known": True,
                "signed_in": bool(payload.get("loggedIn")),
                "method": payload.get("authMethod") or None,
            }
        with self._auth_lock:
            self._auth = (time.monotonic(), state)
            self._probing = False

    def auth_state(self, *, max_age_seconds: float = 30.0) -> dict[str, Any]:
        """The last known sign-in state, refreshed in the background so a page render never blocks on it."""
        with self._auth_lock:
            cached = self._auth
            fresh = cached is not None and time.monotonic() - cached[0] < max_age_seconds
            start = not fresh and not self._probing and shutil.which(self.command[0]) is not None
            if start:
                self._probing = True
        if start:
            threading.Thread(target=self._probe_auth, daemon=True, name="bfs2-assistant-auth").start()
        return dict(cached[1]) if cached is not None else dict(self.UNKNOWN_AUTH)

    def unavailable(self) -> str | None:
        """Why the assistant cannot start on this Python, else None: its MCP server failed to import.

        On Windows ``mcp`` imports pywin32. Installers that retagged the GIL pywin32 wheel as
        cp314t left DLLs that do not load on a free-threaded (3.14t) interpreter. Checked once
        per router, since only a reinstall changes the answer.
        """
        with self._server_lock:
            if self._server_checked:
                return self._unavailable
            try:
                from . import server  # noqa: F401 - imports mcp, and so pywin32 on Windows
            except ImportError as exc:
                logger.warning("The Claude assistant cannot start: its MCP server failed to import", exc_info=True)
                reason: str | None = unavailable_hint(exc)
            else:
                reason = None
            self._server_checked, self._unavailable = True, reason
            return reason

    def rejected_hint(self, reason: str) -> str:
        command = " ".join(self.command)
        return (
            f"Anthropic rejected Claude Code's sign-in ({reason}). Sign in again in a terminal with "
            f"'{command} auth login' (or '{command} setup-token' and set CLAUDE_CODE_OAUTH_TOKEN), then press "
            "Check sign-in."
        )

    def describe(self) -> dict[str, Any]:
        executable = shutil.which(self.command[0])
        auth = self.auth_state() if self.mode == "cli" and executable else dict(self.UNKNOWN_AUTH)
        key = api_key_present()
        with self._auth_lock:
            rejected = self._rejected
        unavailable = self.unavailable() if self.mode == "cli" else None
        # Unknown counts as usable: an older CLI without `auth status` is no evidence of a problem.
        usable = (
            self.mode == "cli"
            and unavailable is None
            and executable is not None
            and rejected is None
            and (key or not auth["known"] or bool(auth["signed_in"]))
        )
        if self.mode == "off":
            hint = "The Claude assistant is switched off (BFS_ASSISTANT_MODE=off)."
        elif unavailable is not None:
            hint = unavailable
        elif executable is None:
            # The CLI is looked up on the PATH BFS2 started with, so reloading the page cannot find a new install.
            hint = (
                f"'{self.command[0]}' was not found. Install Claude Code (https://code.claude.com/docs/en/setup) and "
                "sign in with 'claude auth login', then restart BFS2 (close its window and its console) so it can "
                "find the new 'claude' command."
            )
        elif rejected is not None:
            hint = self.rejected_hint(rejected)
        elif not usable:
            hint = f"Claude Code is installed but not signed in. Run '{' '.join(self.command)} auth login' in a terminal, or set ANTHROPIC_API_KEY."
        elif key:
            hint = "Uses your local Claude Code, billed to ANTHROPIC_API_KEY. Claude can only use the BFS2 tools."
        else:
            signed = f", signed in with {auth['method']}" if auth.get("method") else ""
            hint = f"Uses your local Claude Code{signed}. Claude can only use the BFS2 tools."
        return {
            "mode": self.mode,
            "command": " ".join(self.command),
            "cli_found": executable is not None,
            "available": unavailable is None,
            "usable": usable,
            "signed_in": False if rejected else auth["signed_in"],
            "auth_method": auth["method"],
            "api_key": key,
            "rejected": rejected,
            "hint": hint,
            "model_choices": list(MODEL_CHOICES),
            "effort_choices": list(EFFORT_CHOICES),
            "busy": self.worker is not None and self.worker.is_alive(),
        }

    def _argv(self) -> list[str]:
        """The command with its program resolved as ``shutil.which`` finds it.

        ``which`` honours PATHEXT (``claude.cmd`` from npm, ``npx.cmd``) where CreateProcess
        only appends ``.exe``, so resolving here keeps "found" and "can start" the same answer.
        """
        return [shutil.which(self.command[0]) or self.command[0], *self.command[1:]]

    def _system_prompt_file(self) -> Path:
        path = self._workdir() / "system_prompt.md"
        path.write_text(SYSTEM_PROMPT, encoding="utf-8")
        return path

    def _base_args(self, *, model: str | None, effort: str | None) -> list[str]:
        # The user's own Claude Code skills (~/.claude/skills, plugins) are for their coding sessions,
        # not for BFS2: the assistant sees none of them (checked against Claude Code 2.1.295).
        args = [*self._argv(), "-p", "--disable-slash-commands"]
        if api_key_present():
            # --bare skips hooks, plugins and CLAUDE.md discovery, but it reads ONLY the API key:
            # passed without one, every request fails "Not logged in" whatever the user signed in as.
            args.append("--bare")
        else:
            # Without --bare a local hook would run shell commands ahead of the permission
            # check the deny-list relies on, so hooks are switched off explicitly.
            args += ["--settings", json.dumps({"disableAllHooks": True})]
        if model:
            args += ["--model", model]
        if effort:
            args += ["--effort", effort]
        return args

    @staticmethod
    def _check_choices(model: str | None, effort: str | None) -> None:
        # Both become command-line arguments, so they are checked against fixed lists:
        # a value beginning with a dash would otherwise arrive as a flag of its own.
        if model is not None and model not in MODEL_CHOICES:
            raise ValueError(f"Unknown model '{model}'. Choose one of {', '.join(MODEL_CHOICES)}, or leave it unset.")
        if effort is not None and effort not in EFFORT_CHOICES:
            raise ValueError(
                f"Unknown effort '{effort}'. Choose one of {', '.join(EFFORT_CHOICES)}, or leave it unset."
            )

    def verify(self, *, model: str | None = None) -> dict[str, Any]:
        """Send one trivial request and report whether the server accepted the sign-in."""
        model = model or None
        self._check_choices(model, None)
        if self.mode != "cli":
            raise ValueError("The assistant is switched off (BFS_ASSISTANT_MODE=off).")
        if (unavailable := self.unavailable()) is not None:
            raise ValueError(unavailable)
        if shutil.which(self.command[0]) is None:
            raise ValueError(f"'{self.command[0]}' is not on PATH. Install Claude Code and sign in.")
        args = self._base_args(model=model, effort=None)
        args += [
            "--strict-mcp-config",
            "--disallowedTools",
            ",".join(BLOCKED_TOOLS),
            "--permission-mode",
            "dontAsk",
            "--max-turns",
            "1",
            "--output-format",
            "json",
        ]
        workdir = self._workdir()
        started = time.monotonic()
        try:
            completed = subprocess.run(
                args,
                cwd=workdir,
                input="Reply with exactly: OK",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                env=self._child_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "message": "Claude Code did not reply within 90 seconds. Sign in again in a terminal and retry.",
            }
        except OSError as exc:
            return {"ok": False, "message": f"Could not start Claude Code ({exc})."}
        seconds = round(time.monotonic() - started, 1)
        parsed: dict[str, Any] | None = None
        with contextlib.suppress(json.JSONDecodeError):
            candidate = json.loads(completed.stdout.strip() or "null")
            parsed = candidate if isinstance(candidate, dict) else None
        result = str(parsed.get("result") or "") if parsed else completed.stdout
        text = f"{result}\n{completed.stderr}"
        is_error = bool(parsed.get("is_error")) if parsed else completed.returncode != 0
        reason = auth_failure(parsed, text) if is_error else None
        if reason is not None:
            self._set_rejected(reason)
            return {"ok": False, "message": self.rejected_hint(reason), "seconds": seconds}
        if is_error:
            return {"ok": False, "message": f"Claude Code reported an error: {text.strip()[:300]}", "seconds": seconds}
        self._set_rejected(None)
        with self._auth_lock:
            method = self._auth[1].get("method") if self._auth else None
            self._auth = (time.monotonic(), {"known": True, "signed_in": True, "method": method})
        answered = answering_model(parsed.get("modelUsage") if parsed else None)
        return {
            "ok": True,
            "model": answered,
            "seconds": seconds,
            "message": f"Signed in: {answered or 'Claude'} answered in {seconds:g} s.",
        }

    def _set_rejected(self, reason: str | None) -> None:
        with self._auth_lock:
            self._rejected = reason

    # ------------------------------------------------------------------ requests
    def submit(
        self, text: str, *, model: str | None = None, effort: str | None = None, run_mode: str | None = None
    ) -> dict[str, Any]:
        model, effort = (model or None), (effort or None)
        self._check_choices(model, effort)
        if self.mode == "off":
            raise ValueError("The Claude assistant is switched off (BFS_ASSISTANT_MODE=off).")
        if (unavailable := self.unavailable()) is not None:
            raise ValueError(unavailable)
        if shutil.which(self.command[0]) is None:
            raise ValueError(
                f"'{self.command[0]}' is not on PATH. Install Claude Code and sign in, then restart BFS2 so it can "
                "find it."
            )
        with self._auth_lock:
            rejected = self._rejected
        if rejected is not None:
            raise ValueError(self.rejected_hint(rejected))
        if not self.describe()["usable"]:
            # The refusal tells the user to sign in and ask again, so asking again re-checks now.
            self._probe_auth()
            if not self.describe()["usable"]:
                raise ValueError(
                    f"Claude Code is installed but not signed in. Run '{' '.join(self.command)} auth login' in a "
                    "terminal, or set ANTHROPIC_API_KEY, then ask again."
                )
        request = self.session.submit_request(text, model=model, effort=effort, run_mode=run_mode)
        with self.lock:
            if self.worker is None or not self.worker.is_alive():
                self.worker = threading.Thread(target=self._drain, daemon=True, name="bfs2-assistant")
                self.worker.start()
        return request

    def cancel(self) -> None:
        """Stop the request Claude is working on (background jobs it started keep running)."""
        proc = self._process
        if proc is not None and proc.poll() is None:
            self._cancelled = True
            proc.terminate()

    def _drain(self) -> None:
        while True:
            request = self.session.claim_next_request()
            if request is None:
                with self.lock:
                    # Re-check under the lock submit() uses, so a message queued while this
                    # worker was exiting still gets a consumer.
                    request = self.session.claim_next_request()
                    if request is None:
                        self.worker = None
                        return
            try:
                self._run_cli(request)
            except Exception as exc:  # noqa: BLE001 - a claimed request always reaches a terminal state
                logger.exception("Assistant request %s failed", request["id"])
                self.session.fail_request(request["id"], str(exc), summary=self._partial_summary(request))

    def _workdir(self) -> Path:
        workdir = self.session.cli_workdir
        workdir.mkdir(parents=True, exist_ok=True)
        return workdir

    def _partial_summary(self, request: dict[str, Any]) -> dict[str, Any]:
        """What is known of a run that ended without a result event: the model it resolved to."""
        return {"model": self._init_model, "effort": request.get("effort")}

    def _run_cli(self, request: dict[str, Any]) -> None:
        self._init_model = None
        workdir = self._workdir()
        config_path = workdir / f"{request['id']}.mcp.json"
        try:
            config_path.write_text(json.dumps(self.endpoint.mcp_config()), encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(config_path, 0o600)
            self._current_request = request["id"]
            root_before = Path(self.session.project_root).resolve()
            started = datetime.now().isoformat(timespec="seconds")
            self.session.take_saved_notes()
            notes_before = self._list_notes()
            resume = self.session.claude_session_id
            outcome = self._invoke(request, config_path, resume=resume)
            if resume and outcome.is_error and _NO_CONVERSATION.search(outcome.text):
                # The CLI no longer has that conversation (cleaned up, or another machine): start fresh.
                self.session.note_request(request["id"], "Previous conversation not found; starting a new one.")
                self.session.new_conversation()
                outcome = self._invoke(request, config_path, resume=None)
            if notes_before is not None and (notes_after := self._list_notes()) is not None:
                saved_ids = self.session.take_saved_notes()
                if Path(self.session.project_root).resolve() != root_before:
                    # bfs_set_project moved the conversation: the project notes now listed are another
                    # folder's. Only those bfs_remember saved during this request are its own; the old
                    # folder's are not "removed", and the new folder's earlier ones were not "saved" by it.
                    notes_before = [n for n in notes_before if n.scope != "project"]
                    notes_after = [
                        n
                        for n in notes_after
                        if n.scope != "project" or (n.note_id in saved_ids and n.created >= started)
                    ]
                self.session.record_memory(request["id"], note_changes(notes_before, notes_after))
            self._finish(request, outcome)
        except subprocess.TimeoutExpired:
            self.session.fail_request(
                request["id"],
                f"Claude did not finish within {(self.timeout_seconds or 0) / 60:g} minutes "
                "(BFS_ASSISTANT_TIMEOUT_MINUTES sets the limit; 0 or off removes it). A run it started keeps going: "
                "ask Claude for its status.",
                summary=self._partial_summary(request),
            )
        finally:
            self._current_request = None
            config_path.unlink(missing_ok=True)

    def _list_notes(self) -> list[Note] | None:
        """The notes now, to show under the reply what it saved; None when they cannot be read."""
        try:
            return list_notes(self.session.project_root)
        except OSError as exc:
            logger.warning("Could not read the assistant's notes: %s", exc)
            return None

    def _invoke(self, request: dict[str, Any], config_path: Path, *, resume: str | None) -> CliOutcome:
        args = self._base_args(model=request.get("model"), effort=request.get("effort"))
        if resume:
            args += ["--resume", resume]
        args += [
            # From a file: a multi-line argument is cut short when the CLI is an npm .cmd shim on
            # Windows (cmd.exe ends the line), silently dropping every isolation flag after it.
            "--append-system-prompt-file",
            str(self._system_prompt_file()),
            "--strict-mcp-config",
            "--mcp-config",
            str(config_path),
            "--allowedTools",
            ",".join(f"mcp__{MCP_NAME}__{t}" for t in AssistantTools.TOOL_NAMES),
            "--disallowedTools",
            ",".join(BLOCKED_TOOLS),
            "--permission-mode",
            "dontAsk",
            "--max-turns",
            str(self.max_turns),
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        logger.info(
            "Assistant request %s: model %s, effort %s, %s",
            request["id"],
            request.get("model") or "default",
            request.get("effort") or "default",
            f"resuming {resume}" if resume else "new conversation",
        )
        self._cancelled = False
        self.session.note_request(request["id"], "Claude Code started.")
        # The prompt goes on stdin: an argument would sit in the process list and is length-capped.
        proc = subprocess.Popen(
            args,
            cwd=self._workdir(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self._child_env(),
        )
        self._process = proc
        timed_out = threading.Event()

        def expire() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(self.timeout_seconds, expire) if self.timeout_seconds else None
        if timer is not None:
            timer.start()
        stderr_lines: list[str] = []
        stderr_reader = threading.Thread(target=lambda: stderr_lines.extend(proc.stderr or []), daemon=True)
        stderr_reader.start()
        final: dict[str, Any] | None = None
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(build_prompt(request, self.session))
            proc.stdin.close()
            for line in proc.stdout:
                event = self._parse(line)
                if event is None:
                    continue
                if event.get("type") == "result":
                    final = event
                else:
                    self._note_event(request["id"], event)
            proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
            self._process = None
            # An exception while streaming (a closed pipe, a bad write) must not leave Claude running.
            if proc.poll() is None:
                proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
        stderr_reader.join(timeout=5)
        if timed_out.is_set():
            raise subprocess.TimeoutExpired(args, self.timeout_seconds or 0)
        text = str(final.get("result") or "") if final else ""
        return CliOutcome(
            final=final,
            returncode=proc.returncode,
            stderr="".join(stderr_lines)[-1500:],
            result=text,
            is_error=bool(final.get("is_error")) if final else proc.returncode != 0,
        )

    @staticmethod
    def _parse(line: str) -> dict[str, Any] | None:
        line = line.strip()
        if not line.startswith("{"):
            return None
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return None
        return event if isinstance(event, dict) else None

    def _note_event(self, request_id: str, event: dict[str, Any]) -> None:
        """Turn a streamed CLI event into the progress notes the page shows."""
        if event.get("type") == "system" and event.get("subtype") == "init" and event.get("model"):
            # Sent before the answer, so a run that fails or is stopped still names its model.
            self._init_model = str(event["model"])
            return
        message = event.get("message")
        if not isinstance(message, dict):
            return
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if event.get("type") == "assistant" and block.get("type") == "tool_use":
                self.session.note_request(
                    request_id, "Tool: " + describe_tool_call(str(block.get("name")), block.get("input"))
                )
            elif (
                event.get("type") == "assistant" and block.get("type") == "text" and str(block.get("text", "")).strip()
            ):
                text = " ".join(str(block["text"]).split())
                self.session.note_request(request_id, text[:400] + ("..." if len(text) > 400 else ""))
            elif event.get("type") == "user" and block.get("type") == "tool_result" and block.get("is_error"):
                content = block.get("content")
                detail = content if isinstance(content, str) else json.dumps(content, default=str)
                self.session.note_request(request_id, f"Tool error: {detail[:300]}")

    def _finish(self, request: dict[str, Any], outcome: CliOutcome) -> None:
        final = outcome.final
        usage = final.get("modelUsage") if final else None
        summary = {
            "model": answering_model(usage) or self._init_model,
            "effort": request.get("effort"),
            "num_turns": final.get("num_turns") if final else None,
            "duration_ms": final.get("duration_ms") if final else None,
            "total_cost_usd": final.get("total_cost_usd") if final else None,
            "session_id": final.get("session_id") if final else None,
            "returncode": outcome.returncode,
        }
        if final and final.get("session_id"):
            self.session.remember_claude_session(str(final["session_id"]))
        logger.info("Assistant request %s finished: %s", request["id"], summary)
        if self._cancelled and final is None:
            self.session.fail_request(request["id"], "Stopped before Claude replied.", summary=summary)
            return
        if outcome.is_error:
            reason = auth_failure(final, outcome.text)
            if reason is not None:
                self._set_rejected(reason)
                self.session.fail_request(request["id"], self.rejected_hint(reason), summary=summary)
                return
            detail = (
                outcome.result or outcome.stderr.strip()[-600:] or f"Claude Code exited with code {outcome.returncode}"
            )
            self.session.fail_request(request["id"], detail, summary=summary)
            return
        self._set_rejected(None)
        if not outcome.result.strip():
            self.session.fail_request(request["id"], "Claude finished without a reply.", summary=summary)
            return
        self.session.answer_request(request["id"], outcome.result.strip(), summary=summary)

    def close(self) -> None:
        self.cancel()
        self.endpoint.stop()


__all__ = [
    "BLOCKED_TOOLS",
    "CHILD_ENV_OVERRIDES",
    "EFFORT_CHOICES",
    "MODEL_CHOICES",
    "RUN_MODE_PROMPTS",
    "SYSTEM_PROMPT",
    "AssistantRouter",
    "CliOutcome",
    "LoopbackMcpEndpoint",
    "answering_model",
    "auth_failure",
    "describe_tool_call",
    "model_display_name",
    "split_command",
    "unavailable_hint",
]
