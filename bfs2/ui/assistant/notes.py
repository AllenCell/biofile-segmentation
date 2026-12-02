"""Notes the Claude assistant keeps between sessions, so the user does not re-explain things.

Two files of JSON lines: one in the project (``.bfs_assistant/notes.jsonl``) for facts about
this project's data, and one in the recipe memory root (``assistant_notes.jsonl``) for how the
user works, shared by every project. Claude adds and removes notes through its tools; the user
does the same in the Claude window. Every message to Claude carries the notes (see
``router.build_prompt``), newest first, capped so they never crowd out the conversation.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from bfs2.recipes import memory_root

from .session import STATE_DIRNAME

Scope = Literal["project", "all_projects"]
SCOPES: tuple[Scope, ...] = ("project", "all_projects")

#: Longest single note; a note is one self-contained sentence or two, not a transcript.
MAX_NOTE_CHARS = 500
#: Most note text sent with one message; older notes beyond it are left out (and counted).
MAX_PROMPT_CHARS = 6000

_lock = threading.Lock()


@dataclass
class Note:
    note_id: str
    text: str
    scope: Scope
    created: str
    by: str


def notes_path(project_root: Path | str, scope: Scope) -> Path:
    if scope == "project":
        return Path(project_root) / STATE_DIRNAME / "notes.jsonl"
    return memory_root() / "assistant_notes.jsonl"


def list_notes(project_root: Path | str) -> list[Note]:
    """Every note for this project, both scopes, newest first."""
    notes: list[Note] = []
    for scope in SCOPES:
        notes += _read(notes_path(project_root, scope), scope)
    return sorted(notes, key=lambda n: n.created, reverse=True)


def add_note(project_root: Path | str, text: str, scope: Scope, *, by: str) -> Note:
    """Save a note; the same text in the same scope is returned, not saved twice."""
    text = " ".join(text.split())
    if not text:
        raise ValueError("A note needs text.")
    if len(text) > MAX_NOTE_CHARS:
        raise ValueError(f"A note is at most {MAX_NOTE_CHARS} characters (this one is {len(text)}); shorten it.")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}")
    path = notes_path(project_root, scope)
    with _lock:
        for existing in _read(path, scope):
            if existing.text.casefold() == text.casefold():
                return existing
        note = Note(uuid.uuid4().hex[:8], text, scope, datetime.now().isoformat(timespec="seconds"), by)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({k: v for k, v in asdict(note).items() if k != "scope"}) + "\n")
    return note


def remove_note(project_root: Path | str, note_id: str) -> Note:
    """Delete the note with ``note_id`` from whichever scope holds it."""
    with _lock:
        for scope in SCOPES:
            path = notes_path(project_root, scope)
            notes = _read(path, scope)
            kept = [n for n in notes if n.note_id != note_id]
            if len(kept) != len(notes):
                removed = next(n for n in notes if n.note_id == note_id)
                path.write_text(
                    "".join(json.dumps({k: v for k, v in asdict(n).items() if k != "scope"}) + "\n" for n in kept),
                    encoding="utf-8",
                )
                return removed
    raise ValueError(f"No note {note_id!r}; the notes sent with the message list each id.")


def notes_block(project_root: Path | str) -> str:
    """The notes as sent with each message, newest first, within ``MAX_PROMPT_CHARS``."""
    try:
        notes = list_notes(project_root)
    except OSError as exc:
        return f"Notes from earlier sessions: could not be read ({exc})."
    if not notes:
        return "Notes from earlier sessions: none yet."
    lines, used = [], 0
    for note in notes:
        line = f"- [{note.note_id}, {note.scope.replace('_', ' ')}] {note.text}"
        if used + len(line) > MAX_PROMPT_CHARS:
            break
        lines.append(line)
        used += len(line)
    left_out = f"\n({len(notes) - len(lines)} older notes left out for length.)" if len(lines) < len(notes) else ""
    return "Notes from earlier sessions (follow them; id and scope in brackets):\n" + "\n".join(lines) + left_out


def _read(path: Path, scope: Scope) -> list[Note]:
    if not path.exists():
        return []
    notes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            notes.append(Note(data["note_id"], data["text"], scope, data["created"], data.get("by", "")))
        except (ValueError, KeyError, TypeError):
            continue  # a hand-edited line that no longer parses is skipped, not fatal
    return notes


__all__ = ["MAX_NOTE_CHARS", "SCOPES", "Note", "add_note", "list_notes", "notes_block", "notes_path", "remove_note"]
