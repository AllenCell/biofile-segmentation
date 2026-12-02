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
        #: A button click Claude asked for, until a BFS tab takes it, and each click's outcome by id.
        self._press: dict[str, Any] | None = None
        self._press_results: dict[str, dict[str, str]] = {}
        self.claude_session_id: str | None = None
        #: On by default: the user watches Claude change each page, with a banner and Undo there.
        self.auto_apply = True
        #: Changes written to the params CSV (by auto-apply or the user's Apply), newest last, for the
        #: page banners and Undo.
        self._applied: list[dict[str, Any]] = []
        #: The Home page's model and effort choices, kept across page reloads (None = CLI default).
        self.model: str | None = None
        self.effort: str | None = None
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
        self.auto_apply = bool(data.get("auto_apply", True))
        self._applied = [dict(c) for c in data.get("applied", [])]
        self.model = data.get("model") or None
        self.effort = data.get("effort") or None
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
            "auto_apply": self.auto_apply,
            "model": self.model,
            "effort": self.effort,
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

    # ------------------------------------------------------------------ requests
    def submit_request(self, text: str, *, model: str | None, effort: str | None) -> dict[str, Any]:
        text = text.strip()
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
            self._changed()
            return dict(request)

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

    def remember_claude_session(self, session_id: str | None) -> None:
        with self._lock:
            if session_id and session_id != self.claude_session_id:
                self.claude_session_id = session_id
                self._changed()

    def new_conversation(self) -> None:
        """Forget the Claude conversation; pending proposals and history stay for review."""
        with self._lock:
            self.claude_session_id = None
            self._changed()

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
    def request_navigation(self, page: str) -> None:
        with self._lock:
            self._navigation = page
            self.revision += 1

    def take_navigation(self) -> str | None:
        with self._lock:
            page, self._navigation = self._navigation, None
            return page

    # ------------------------------------------------------------------ button presses
    def request_press(self, page: str, key: str, *, scene: int | None = None) -> str:
        """Queue a click on the button with widget ``key``; the BFS tab opens ``page`` to draw it.

        Only the latest request waits: an earlier one still queued is reported as replaced.
        """
        with self._lock:
            if self._press is not None:
                self._press_results[self._press["id"]] = {"status": "replaced", "detail": "A newer press replaced it."}
            press_id = uuid.uuid4().hex[:12]
            self._press = {"id": press_id, "page": page, "key": key, "scene": scene}
            self._navigation = page
            self.revision += 1
            return press_id

    def take_press(self) -> dict[str, Any] | None:
        with self._lock:
            press, self._press = self._press, None
            return press

    def withdraw_press(self, press_id: str) -> bool:
        """Drop press ``press_id`` if no tab took it yet; a newer press stays queued."""
        with self._lock:
            if self._press is None or self._press["id"] != press_id:
                return False
            self._press = None
            return True

    def finish_press(self, press_id: str, status: str, detail: str = "") -> bool:
        """Record a press's outcome (``pressed``, ``not_shown``, ``failed``...) unless one is recorded.

        The first outcome wins, so a tab's click and Claude's timeout cannot both be reported:
        False means another outcome came first and this one did not happen.
        """
        with self._lock:
            if press_id in self._press_results:
                return False
            self._press_results[press_id] = {"status": status, "detail": detail}
            return True

    def press_result(self, press_id: str) -> dict[str, str] | None:
        with self._lock:
            return self._press_results.get(press_id)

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
                "navigation": self._navigation,
            }

    def set_choices(self, *, model: str | None, effort: str | None) -> None:
        with self._lock:
            if (self.model, self.effort) != (model or None, effort or None):
                self.model, self.effort = model or None, effort or None
                self._changed()

    def set_auto_apply(self, enabled: bool) -> None:
        with self._lock:
            if self.auto_apply != enabled:
                self.auto_apply = enabled
                self._changed()


__all__ = ["KEEP_FINISHED", "MAX_WAITING", "STATE_DIRNAME", "AssistantSession", "Proposal"]
