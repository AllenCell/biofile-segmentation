"""Conversation, proposal and navigation state for one project's Claude assistant.

Shared between three threads that never touch Streamlit: the router's worker
(which runs the Claude Code CLI), the loopback MCP server (whose tools Claude
calls), and the page, which polls :meth:`AssistantSession.snapshot` and applies
what the user approves. Every mutation bumps ``revision`` so the page can tell
something changed without diffing.

Parameter changes Claude wants are *proposals* until the user applies them on
Home (or has switched on auto-apply): nothing here writes the parameters CSV
except :meth:`AssistantSession.apply_to_csv`, which records each write with
Claude's reason and evidence in ``.bfs_assistant/changes.jsonl``.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from bfs2.config.params_io import load_params_csv, update_params_in_csv

logger = logging.getLogger(__name__)

#: Finished requests kept in memory and on disk; older ones drop off the panel.
KEEP_FINISHED = 30
#: Queued (not yet started) requests allowed at once.
MAX_WAITING = 10
#: Progress notes kept per request (tool calls, narration).
MAX_NOTES = 60
#: Applied changes kept for the page banners and Undo.
MAX_APPLIED = 200

STATE_DIRNAME = ".bfs_assistant"
#: Figures a tool showed under a reply, one folder per request in the state folder; a folder goes when its
#: request drops off the kept history.
FIGURES_DIRNAME = "figures"

#: Written by the pages as progress bookkeeping ("Save & Mark Complete"), never a setting to list,
#: undo or hold for approval (:meth:`AssistantSession.record_page_changes`).
PAGE_BOOKKEEPING_KEYS = frozenset({"stages_completed"})

#: How Claude runs stages, chosen by the user next to the model picker: "app" presses the page
#: buttons so the run happens where the user watches; "background" may also start its own jobs.
RUN_MODES = ("app", "background")
DEFAULT_RUN_MODE = "app"


def _inside(path: Path, folder: Path | None) -> bool:
    """True when ``path`` is ``folder`` or lies under it."""
    if folder is None:
        return False
    resolved, base = path.resolve(), folder.resolve()
    return resolved == base or base in resolved.parents


@dataclass
class Proposal:
    id: str
    request_id: str | None
    name: str
    stage: str
    current: str
    value: str
    reason: str
    evidence: str
    status: str = "pending"  # pending | applied | rejected | superseded
    created_at: float = field(default_factory=time.time)


class AssistantSession:
    """Thread-safe state for the assistant of one project."""

    def __init__(self, project_root: Path | str, params_csv: Path | str) -> None:
        self.project_root = Path(project_root)
        self.params_csv = Path(params_csv)
        self.state_dir = self.project_root / STATE_DIRNAME
        self._lock = threading.RLock()
        self._requests: list[dict[str, Any]] = []
        self._proposals: list[Proposal] = []
        self._navigation: str | None = None
        self._navigation_tab: tuple[str, str] | None = None
        #: When a BFS tab last read Claude's updates (``time.monotonic``; 0 = never).
        self._tab_polled_at = 0.0
        #: BFS-tab script runs that finished drawing, the newest params_revision one of them drew,
        #: and how many had finished when the pending page change was taken.
        self._runs_drawn = 0
        #: Notes bfs_remember saved during the running request, by id.
        self._saved_note_ids: set[str] = set()
        self._drawn_revision = 0
        self._navigation_taken_at = 0
        #: A button click Claude asked for, until a BFS tab takes it, and each click's outcome by id.
        self._press: dict[str, Any] | None = None
        self._press_results: dict[str, dict[str, Any]] = {}
        #: The keyed widgets the BFS tab last drew on each page, with their values, for bfs_list_widgets.
        self._page_widgets: dict[str, dict[str, Any]] = {}
        self.claude_session_id: str | None = None
        #: Where Claude Code runs once :meth:`relocate` moved the project mid-conversation: the CLI
        #: files its conversations by working folder, so ``--resume`` only finds one from there.
        self.cli_dir: str | None = None
        #: On by default: the user watches Claude change each page, with a banner and Undo there.
        self.auto_apply = True
        #: Changes written to the params CSV (by auto-apply or the user's Apply), newest last, for the
        #: page banners and Undo.
        self._applied: list[dict[str, Any]] = []
        #: The Home page's model and effort choices, kept across page reloads (None = CLI default).
        self.model: str | None = None
        self.effort: str | None = None
        self.run_mode = DEFAULT_RUN_MODE
        self.revision = 0
        #: Bumped whenever this module wrote the parameters CSV, so the page reloads its params dict.
        self.params_revision = 0
        self._load()

    # ------------------------------------------------------------------ persistence
    @property
    def _state_file(self) -> Path:
        return self.state_dir / "state.json"

    def _load(self) -> None:
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable assistant state %s: %s", self._state_file, exc)
            return
        try:
            self._restore(data)
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            # A state file from another version must not keep Home from opening: start clean.
            logger.warning("Ignoring assistant state %s it cannot use: %s", self._state_file, exc)
            self._requests, self._proposals, self._applied, self.claude_session_id = [], [], [], None

    def _restore(self, data: dict[str, Any]) -> None:
        self.claude_session_id = data.get("claude_session_id") or None
        self.cli_dir = data.get("cli_dir") or None
        self.auto_apply = bool(data.get("auto_apply", True))
        self._applied = [dict(c) for c in data.get("applied", [])]
        self.model = data.get("model") or None
        self.effort = data.get("effort") or None
        self.run_mode = data.get("run_mode") if data.get("run_mode") in RUN_MODES else DEFAULT_RUN_MODE
        # A request the previous process was running died with it.
        for request in data.get("requests", []):
            if request.get("status") in ("queued", "routing"):
                request["status"] = "failed"
                request["error"] = "The app stopped before Claude finished this request. Ask again."
            self._requests.append(request)
        known = {f.name for f in Proposal.__dataclass_fields__.values()}
        self._proposals = [Proposal(**{k: v for k, v in p.items() if k in known}) for p in data.get("proposals", [])]

    def _save(self) -> None:
        """Persist under the lock; a failure is logged, never raised into a tool call."""
        payload = {
            "claude_session_id": self.claude_session_id,
            "cli_dir": self.cli_dir,
            "auto_apply": self.auto_apply,
            "model": self.model,
            "effort": self.effort,
            "run_mode": self.run_mode,
            "requests": self._requests[-KEEP_FINISHED:],
            "proposals": [asdict(p) for p in self._proposals if p.status == "pending"][-200:],
            "applied": self._applied[-MAX_APPLIED:],
        }
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
            tmp.replace(self._state_file)
        except OSError as exc:
            logger.warning("Could not save assistant state to %s: %s", self._state_file, exc)

    def _changed(self) -> None:
        self.revision += 1
        self._save()

    @property
    def cli_workdir(self) -> Path:
        """The folder Claude Code runs in for this conversation."""
        return Path(self.cli_dir) if self.cli_dir else self.state_dir / "cli"

    def relocate(self, project_root: Path | str, params_csv: Path | str) -> Path | None:
        """Move this assistant to another project folder (``bfs_set_project``); return the backup of the
        folder's own assistant state, if it had one.

        The conversation, proposals and every file under the old ``.bfs_assistant`` go with it, and
        the old copy is removed so a later session on the scratch folder does not resume this
        conversation. A conversation the new folder already held is kept beside it as
        ``state.<time>.json.bak``; files it already holds (its notes, run logs) are kept as they are.
        Claude Code's own folder stays where it is while this conversation lasts (see ``cli_dir``).
        BFS tabs follow the move through ``bfs2.ui.assistant.moved_project``.
        """
        from .project import back_up_assistant_state

        with self._lock:
            old_dir = self.state_dir
            cli_dir = self.cli_dir
            if self.claude_session_id and not cli_dir:
                cli_dir = str((old_dir / "cli").resolve())
            pinned = Path(cli_dir).resolve() if cli_dir else None
            new_root = Path(project_root)
            new_dir = new_root / STATE_DIRNAME
            moving = old_dir.resolve() != new_dir.resolve()
            kept: Path | None = None
            if moving:
                # Copy everything before the session switches folders: a failed copy (permissions, a
                # full disk) raises with the session, and the folder's own conversation, as they were.
                theirs = new_dir / "state.json"
                # Reserved exclusively, so two sessions moving in at once never share one backup.
                kept = back_up_assistant_state(new_root, STATE_DIRNAME)
                if kept is not None:
                    theirs.unlink()
                copied: list[Path] = []
                try:
                    for source in old_dir.rglob("*") if old_dir.is_dir() else ():
                        dest = new_dir / source.relative_to(old_dir)
                        if source.is_file() and not dest.exists() and not _inside(source, pinned):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(source, dest)
                            copied.append(dest)
                except OSError:
                    # A retry must copy every file afresh, so none of this attempt's copies stay behind.
                    for dest in copied:
                        dest.unlink(missing_ok=True)
                    if kept is not None:
                        kept.replace(theirs)
                    raise
            self.cli_dir = cli_dir
            self.project_root = new_root
            self.params_csv = Path(params_csv)
            self.state_dir = new_dir
            if moving:
                # Best effort: everything is already in the new folder, so a file the OS will not let go
                # of (Windows keeps open files locked) must not undo a finished move.
                for child in list(old_dir.iterdir()) if old_dir.is_dir() else ():
                    if pinned is not None and (child.resolve() == pinned or _inside(pinned, child)):
                        continue
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                        continue
                    try:
                        child.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Could not remove %s after moving the assistant: %s", child, exc)
            self.params_revision += 1
            self._changed()
            return kept

    # ------------------------------------------------------------------ requests
    def submit_request(
        self, text: str, *, model: str | None, effort: str | None, run_mode: str | None = None
    ) -> dict[str, Any]:
        """Queue a message; ``run_mode`` (default: the session's) is the one Claude's tools enforce for it."""
        text = text.strip()
        run_mode = run_mode or self.run_mode
        if run_mode not in RUN_MODES:
            raise ValueError(f"Unknown run mode '{run_mode}'. Choose one of {', '.join(RUN_MODES)}.")
        if not text:
            raise ValueError("Type a question or instruction for Claude first.")
        if len(text) > 4000:
            raise ValueError(f"The message is {len(text)} characters; keep it under 4000.")
        with self._lock:
            waiting = sum(1 for r in self._requests if r["status"] == "queued")
            if waiting >= MAX_WAITING:
                raise ValueError(f"{waiting} messages are already waiting for Claude; wait for them to finish.")
            request = {
                "id": uuid.uuid4().hex[:10],
                "text": text,
                "status": "queued",
                "model": model,
                "effort": effort,
                "run_mode": run_mode,
                "created_at": time.time(),
                "notes": [],
                "answer": None,
                "error": None,
                "summary": None,
            }
            self._requests.append(request)
            finished = [r for r in self._requests if r["status"] in ("answered", "failed")]
            if len(finished) > KEEP_FINISHED:
                drop = {r["id"] for r in finished[: len(finished) - KEEP_FINISHED]}
                self._requests = [r for r in self._requests if r["id"] not in drop]
            self._prune_figures()
            self._changed()
            return dict(request)

    def _prune_figures(self) -> None:
        """Delete the figure folders of requests no longer kept (also those a restart left behind:
        ``_save`` keeps only the newest ``KEEP_FINISHED`` requests)."""
        root = self.state_dir / FIGURES_DIRNAME
        if not root.is_dir():
            return
        kept = {r["id"] for r in self._requests}
        for folder in root.iterdir():
            if folder.is_dir() and folder.name not in kept:
                shutil.rmtree(folder, ignore_errors=True)

    def attach_figure(self, request_id: str, png: bytes, caption: str = "") -> dict[str, Any]:
        """Keep a PNG a tool showed Claude with request ``request_id``, to show under its reply.

        Returns the entry added to ``request["figures"]``: ``file`` (relative to the state folder, so it
        moves with :meth:`relocate`; resolve it with :meth:`figure_path`), ``caption`` and ``at``.
        Raises KeyError for a request that is not kept.
        """
        with self._lock:
            request = self._find(request_id)
            figures = list(request.get("figures") or [])
            folder = self.state_dir / FIGURES_DIRNAME / request_id
            folder.mkdir(parents=True, exist_ok=True)
            name = f"fig_{len(figures) + 1}.png"
            (folder / name).write_bytes(png)
            entry = {"file": f"{FIGURES_DIRNAME}/{request_id}/{name}", "caption": caption, "at": time.time()}
            request["figures"] = [*figures, entry]
            self._changed()
            return dict(entry)

    def figure_path(self, figure: dict[str, Any]) -> Path:
        """Where a figure entry of ``request["figures"]`` is on disk."""
        return self.state_dir / str(figure["file"])

    def record_grounding(self, request_id: str, *, checked: int, ungrounded: list[str]) -> None:
        """Keep the result of checking a reply's numbers against the tool results: ``checked`` numbers
        looked up, and the ones no tool returned, which the panel flags under the reply."""
        with self._lock:
            try:
                request = self._find(request_id)
            except KeyError:
                return
            request["grounding"] = {"checked": checked, "ungrounded": list(ungrounded)}
            self._changed()

    def claim_next_request(self) -> dict[str, Any] | None:
        with self._lock:
            for request in self._requests:
                if request["status"] == "queued":
                    request["status"] = "routing"
                    request["started_at"] = time.time()
                    self._changed()
                    return dict(request)
            return None

    def _find(self, request_id: str) -> dict[str, Any]:
        for request in self._requests:
            if request["id"] == request_id:
                return request
        raise KeyError(f"Unknown request {request_id}")

    def note_request(self, request_id: str, text: str) -> None:
        with self._lock:
            try:
                request = self._find(request_id)
            except KeyError:
                return
            request["notes"] = [*request["notes"], text][-MAX_NOTES:]
            # Notes arrive many per second while a tool loop runs: bump the revision, skip the disk write.
            self.revision += 1

    def answer_request(self, request_id: str, answer: str, summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            request = self._find(request_id)
            request.update(status="answered", answer=answer, summary=summary, finished_at=time.time())
            self._changed()

    def fail_request(self, request_id: str, error: str, summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            try:
                request = self._find(request_id)
            except KeyError:
                return
            request.update(status="failed", error=error, summary=summary, finished_at=time.time())
            self._changed()

    def note_saved(self, note_id: str) -> None:
        """bfs_remember saved (or found) ``note_id`` during the request that is running."""
        with self._lock:
            self._saved_note_ids.add(note_id)

    def take_saved_notes(self) -> set[str]:
        """The note ids bfs_remember returned since the last call (the router clears them per request)."""
        with self._lock:
            taken, self._saved_note_ids = self._saved_note_ids, set()
            return taken

    def record_memory(self, request_id: str, changes: dict[str, list[dict[str, str]]]) -> None:
        """Keep the notes a request saved and removed (``notes.note_changes``), shown under its reply."""
        if not any(changes.values()):
            return
        with self._lock:
            try:
                request = self._find(request_id)
            except KeyError:
                return
            request["memory"] = changes
            self._changed()

    def set_feedback(self, request_id: str, value: str | None) -> None:
        """The user's verdict on a reply: ``up``, ``down`` or None (cleared). A ``down`` makes the
        next message ask Claude to record the lesson (``notes.learning_nudge``)."""
        if value not in ("up", "down", None):
            raise ValueError("feedback must be up, down or None")
        with self._lock:
            try:
                request = self._find(request_id)
            except KeyError:
                return
            if request.get("feedback") != value:
                request["feedback"] = value
                self._changed()

    def remember_claude_session(self, session_id: str | None) -> None:
        with self._lock:
            if session_id and session_id != self.claude_session_id:
                self.claude_session_id = session_id
                self._changed()

    def new_conversation(self) -> None:
        """Forget the Claude conversation; pending proposals and history stay for review."""
        with self._lock:
            self.claude_session_id = None
            self.cli_dir = None
            self._changed()

    def request_run_mode(self, request_id: str | None) -> str:
        """The run mode a request was sent with; the session's for a call outside a request."""
        with self._lock:
            if request_id is not None:
                for request in self._requests:
                    if request["id"] == request_id and request.get("run_mode") in RUN_MODES:
                        return str(request["run_mode"])
            return self.run_mode

    def busy(self) -> bool:
        with self._lock:
            return any(r["status"] in ("queued", "routing") for r in self._requests)

    # ------------------------------------------------------------------ proposals
    def current_params(self) -> dict[str, str]:
        return load_params_csv(self.params_csv) if self.params_csv.exists() else {}

    def propose(self, changes: list[dict[str, str]], *, request_id: str | None) -> list[Proposal]:
        """Record validated changes (dicts with name/stage/value/reason/evidence) as proposals.

        A newer proposal for the same parameter supersedes a pending older one.
        With auto-apply on, the changes are written immediately.
        """
        params = self.current_params()
        with self._lock:
            created: list[Proposal] = []
            names = {c["name"] for c in changes}
            for old in self._proposals:
                if old.status == "pending" and old.name in names:
                    old.status = "superseded"
            for change in changes:
                created.append(
                    Proposal(
                        id=uuid.uuid4().hex[:8],
                        request_id=request_id,
                        name=change["name"],
                        stage=change["stage"],
                        current=params.get(change["name"], ""),
                        value=change["value"],
                        reason=change["reason"],
                        evidence=change["evidence"],
                    )
                )
            self._proposals = [p for p in [*self._proposals, *created] if p.status == "pending"][-200:]
            if self.auto_apply:
                self.apply_to_csv([p.id for p in created], by="auto-apply")
            self._changed()
            return created

    def pending_proposals(self) -> list[Proposal]:
        with self._lock:
            return [p for p in self._proposals if p.status == "pending"]

    def take_proposals(self, ids: list[str], status: str, *, previous: dict[str, str] | None = None) -> list[Proposal]:
        """Mark pending proposals ``applied`` or ``rejected`` and return them (the page writes the params).

        ``previous`` holds the values the page's write replaced, for Undo.
        """
        with self._lock:
            taken = [p for p in self._proposals if p.id in set(ids) and p.status == "pending"]
            for p in taken:
                p.status = status
            self._log_changes(taken, status=status, by="user")
            if status == "applied" and taken:
                self._record_applied(taken, previous or {}, by="user")
                # The page wrote the CSV: every other BFS tab must reload it, or its stale widgets
                # would be saved back over the applied values.
                self.params_revision += 1
            self._proposals = [p for p in self._proposals if p.status == "pending"]
            self._changed()
            return taken

    def apply_to_csv(self, ids: list[str], *, by: str) -> list[Proposal]:
        """Write pending proposals straight to the parameters CSV (auto-apply path, no Streamlit)."""
        with self._lock:
            taken = [p for p in self._proposals if p.id in set(ids) and p.status == "pending"]
            if not taken:
                return []
            previous = self.current_params()
            update_params_in_csv(self.params_csv, {p.name: p.value for p in taken}, backup=True)
            for p in taken:
                p.status = "applied"
            self._log_changes(taken, status="applied", by=by)
            self._record_applied(taken, previous, by=by)
            self._proposals = [p for p in self._proposals if p.status == "pending"]
            self.params_revision += 1
            self._changed()
            return taken

    def _record_applied(self, proposals: list[Proposal], previous: dict[str, str], *, by: str) -> None:
        for p in proposals:
            self._applied.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "stage": p.stage,
                    "old": previous.get(p.name, p.current),
                    "new": p.value,
                    "reason": p.reason,
                    "evidence": p.evidence,
                    "by": by,
                    "at": time.time(),
                    "undone": False,
                    "dismissed": False,
                }
            )
        self._applied = self._applied[-MAX_APPLIED:]

    def applied_changes(self, *, stages: set[str] | None = None, visible_only: bool = True) -> list[dict[str, Any]]:
        """Applied changes, newest first; ``stages`` limits them to registry stages (one page's settings)."""
        with self._lock:
            rows = [
                dict(c)
                for c in reversed(self._applied)
                if (stages is None or c["stage"] in stages) and not (visible_only and (c["undone"] or c["dismissed"]))
            ]
        return rows

    def undo_changes(self, ids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
        """Restore the values the chosen changes replaced.

        A change whose setting was edited since (the saved value is no longer the one Claude set)
        is left alone and named in the second return value.
        """
        with self._lock:
            # Newest first, each against the value the undos before it leave: undoing Claude's
            # 1 -> 2 and 2 -> 3 together restores 1.
            values = dict(self.current_params())
            wanted = set(ids)
            restored: list[dict[str, Any]] = []
            skipped: list[str] = []
            for change in reversed(self._applied):
                if change["id"] not in wanted or change["undone"]:
                    continue
                if values.get(change["name"], "") != change["new"]:
                    skipped.append(change["name"])
                    continue
                values[change["name"]] = change["old"]
                restored.append(change)
            if restored:
                update_params_in_csv(self.params_csv, {c["name"]: values[c["name"]] for c in restored}, backup=True)
                for change in restored:
                    change["undone"] = True
                self._log_undo(restored)
                self.params_revision += 1
            self._changed()
            return [dict(c) for c in restored], skipped

    def dismiss_changes(self, ids: list[str]) -> None:
        with self._lock:
            for change in self._applied:
                if change["id"] in set(ids):
                    change["dismissed"] = True
            self._changed()

    def _log_undo(self, changes: list[dict[str, Any]]) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.state_dir / "changes.jsonl", "a", encoding="utf-8") as handle:
                for c in changes:
                    record = {
                        "at": datetime.now().isoformat(timespec="seconds"),
                        "status": "undone",
                        "by": "user",
                        "name": c["name"],
                        "value": c["old"],
                        "replaced": c["new"],
                        "id": c["id"],
                    }
                    handle.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.warning("Could not append to the assistant change log: %s", exc)

    def _log_changes(self, proposals: list[Proposal], *, status: str, by: str) -> None:
        if not proposals:
            return
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.state_dir / "changes.jsonl", "a", encoding="utf-8") as handle:
                for p in proposals:
                    record = {
                        "at": datetime.now().isoformat(timespec="seconds"),
                        "status": status,
                        "by": by,
                        **asdict(p),
                    }
                    handle.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.warning("Could not append to the assistant change log: %s", exc)

    # ------------------------------------------------------------------ navigation
    def request_navigation(self, page: str, tab: tuple[str, str] | None = None) -> None:
        """Ask the BFS tab to open ``page`` (and ``tab``: its ``st.tabs`` key and label)."""
        with self._lock:
            self._navigation = page
            self._navigation_tab = tab
            self.revision += 1

    def take_navigation(self) -> str | None:
        return self.take_navigation_with_tab()[0]

    def take_navigation_with_tab(self) -> tuple[str | None, tuple[str, str] | None]:
        with self._lock:
            page, tab = self._navigation, self._navigation_tab
            if page is not None:
                self._navigation_taken_at = self._runs_drawn
            self._navigation, self._navigation_tab = None, None
            return page, tab

    def navigation_waiting(self) -> bool:
        """True while a page Claude opened waits for a BFS tab to take it."""
        with self._lock:
            return self._navigation is not None

    def mark_tab_polled(self) -> None:
        """A BFS tab looked for Claude's updates just now (each script run, and its 2 s watcher)."""
        with self._lock:
            self._tab_polled_at = time.monotonic()

    def mark_tab_drawn(self, revision: int) -> None:
        """A BFS tab's script run finished drawing its page, with the settings as of ``revision``."""
        with self._lock:
            self._runs_drawn += 1
            self._drawn_revision = max(self._drawn_revision, revision)

    def drawn_revision(self) -> int:
        """The newest ``params_revision`` a BFS tab finished drawing (the Claude window never counts)."""
        with self._lock:
            return self._drawn_revision

    def opened_page_drawn(self) -> bool:
        """True once the BFS tab finished drawing the page it last took from ``request_navigation``."""
        with self._lock:
            return self._runs_drawn > self._navigation_taken_at

    def tab_listening(self, within: float = 6.0) -> bool:
        """True when a BFS tab polled within ``within`` seconds, so a page Claude opens is shown."""
        with self._lock:
            return self._tab_polled_at > 0 and time.monotonic() - self._tab_polled_at < within

    # ------------------------------------------------------------------ button presses
    def request_press(
        self,
        page: str,
        key: str | None,
        *,
        scene: int | None = None,
        tab: tuple[str, str] | None = None,
        hint: str = "",
        values: dict[str, Any] | None = None,
        track_settings: bool = False,
    ) -> str:
        """Queue a click on the button with widget ``key``; the BFS tab opens ``page`` to draw it.

        ``tab`` is ``(tabs widget key, tab label)`` when the button sits on a tab the page must show;
        ``hint`` says when the page draws the button, for the not_shown report. ``values`` (widget
        key -> value) are set on the page first, as the user would set them; with ``key`` None
        nothing is clicked. ``track_settings`` (a button that saves settings itself) and ``values``
        make the tab list what the page saved (:meth:`record_page_changes`).
        Only the latest request waits: an earlier one still queued is reported as replaced.
        """
        with self._lock:
            if self._press is not None:
                self._press_results[self._press["id"]] = {"status": "replaced", "detail": "A newer press replaced it."}
            press_id = uuid.uuid4().hex[:12]
            self._press = {"id": press_id, "page": page, "key": key, "scene": scene, "tab": tab, "hint": hint}
            if values:
                self._press["values"] = dict(values)
            if track_settings:
                self._press["track_settings"] = True
            self._navigation = page
            self.revision += 1
            return press_id

    def take_press(self) -> dict[str, Any] | None:
        with self._lock:
            press, self._press = self._press, None
            return press

    def press_waiting(self) -> bool:
        """True while a press waits for a BFS tab to take it (a tab blocked on a job reruns for it)."""
        with self._lock:
            return self._press is not None

    def withdraw_press(self, press_id: str) -> bool:
        """Drop press ``press_id`` if no tab took it yet; a newer press stays queued."""
        with self._lock:
            if self._press is None or self._press["id"] != press_id:
                return False
            self._press = None
            return True

    def finish_press(
        self,
        press_id: str,
        status: str,
        detail: str = "",
        *,
        widgets: dict[str, dict[str, Any]] | None = None,
        settings: dict[str, list[str]] | None = None,
    ) -> bool:
        """Record a press's outcome (``pressed``, ``set``, ``not_shown``, ``failed``...) unless one is recorded.

        ``widgets`` holds each requested widget's own outcome, ``settings`` what the page saved
        (:meth:`record_page_changes`). The first outcome wins, so a tab's click and Claude's
        timeout cannot both be reported: False means another outcome came first and this one did
        not happen.
        """
        with self._lock:
            if press_id in self._press_results:
                return False
            self._press_results[press_id] = {"status": status, "detail": detail}
            if widgets:
                self._press_results[press_id]["widgets"] = widgets
            if settings is not None:
                self._press_results[press_id]["settings"] = settings
            return True

    def press_result(self, press_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._press_results.get(press_id)

    def add_press_settings(self, press_id: str, settings: dict[str, list[str]]) -> None:
        """Add the settings a press's page saved (see :meth:`record_page_changes`) to its outcome,
        empty lists included: they say the page finished saving."""
        with self._lock:
            result = self._press_results.get(press_id)
            if result is not None:
                result["settings"] = settings

    def record_page_changes(
        self,
        before: dict[str, str],
        *,
        stages: dict[str, str],
        reason: str,
        since: float,
        request_id: str | None = None,
    ) -> dict[str, list[str]]:
        """List the settings a page saved itself while Claude drove it, like Claude's own changes.

        A widget's ``on_change`` or a button can save settings; those never went through
        :meth:`propose`. With auto-apply on they are recorded as applied, with Undo. With it off
        they are put back and become pending proposals, so the user approves them as any other.
        ``before`` is the saved settings when the press started; a setting Claude itself changed
        since ``since`` (``propose`` from another thread) is not the page's doing and is left out.
        """
        after = self.current_params()
        with self._lock:
            recent = {c["name"] for c in self._applied if c["at"] >= since}
            recent |= {p.name for p in self._proposals if p.created_at >= since}
            changed = {
                k: v
                for k, v in after.items()
                if before.get(k, "") != v and k not in recent and k not in PAGE_BOOKKEEPING_KEYS
            }
            if not changed:
                return {"applied": [], "needs_approval": []}
            proposals = [
                Proposal(
                    id=uuid.uuid4().hex[:8],
                    request_id=request_id,
                    name=name,
                    stage=stages.get(name, ""),
                    current=before.get(name, ""),
                    value=value,
                    reason=reason,
                    evidence="saved by the page",
                )
                for name, value in changed.items()
            ]
            names = sorted(changed)
            if self.auto_apply:
                for p in proposals:
                    p.status = "applied"
                self._log_changes(proposals, status="applied", by="page")
                self._record_applied(proposals, before, by="page")
                outcome = {"applied": names, "needs_approval": []}
            else:
                update_params_in_csv(self.params_csv, {n: before.get(n, "") for n in changed}, backup=True)
                for old in self._proposals:
                    if old.status == "pending" and old.name in changed:
                        old.status = "superseded"
                self._log_changes(proposals, status="pending", by="page")
                self._proposals = [p for p in [*self._proposals, *proposals] if p.status == "pending"][-200:]
                outcome = {"applied": [], "needs_approval": names}
            # The page wrote the CSV (and with auto-apply off, so did this): every BFS tab reloads it.
            self.params_revision += 1
            self._changed()
            return outcome

    def set_page_widgets(self, page: str, values: dict[str, Any]) -> None:
        """The keyed widgets the BFS tab just drew on ``page`` and their values."""
        with self._lock:
            self._page_widgets[page] = dict(values)

    def page_widgets(self, page: str) -> dict[str, Any] | None:
        """What :meth:`set_page_widgets` last recorded for ``page``; None if the tab never drew it."""
        with self._lock:
            values = self._page_widgets.get(page)
            return None if values is None else dict(values)

    # ------------------------------------------------------------------ page view
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "revision": self.revision,
                "params_revision": self.params_revision,
                "requests": [dict(r) for r in self._requests],
                "proposals": [asdict(p) for p in self._proposals if p.status == "pending"],
                "claude_session_id": self.claude_session_id,
                "auto_apply": self.auto_apply,
                "run_mode": self.run_mode,
                "navigation": self._navigation,
            }

    def set_choices(self, *, model: str | None, effort: str | None) -> None:
        with self._lock:
            if (self.model, self.effort) != (model or None, effort or None):
                self.model, self.effort = model or None, effort or None
                self._changed()

    def set_run_mode(self, run_mode: str) -> None:
        if run_mode not in RUN_MODES:
            raise ValueError(f"Unknown run mode '{run_mode}'. Choose one of {', '.join(RUN_MODES)}.")
        with self._lock:
            if self.run_mode != run_mode:
                self.run_mode = run_mode
                self._changed()

    def set_auto_apply(self, enabled: bool) -> None:
        with self._lock:
            if self.auto_apply != enabled:
                self.auto_apply = enabled
                self._changed()


__all__ = [
    "DEFAULT_RUN_MODE",
    "FIGURES_DIRNAME",
    "KEEP_FINISHED",
    "MAX_WAITING",
    "RUN_MODES",
    "STATE_DIRNAME",
    "AssistantSession",
    "Proposal",
]
