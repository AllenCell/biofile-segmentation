"""Notes the Claude assistant keeps between sessions, so the user does not re-explain things.

Two files of JSON lines: one in the project (``.bfs_assistant/notes.jsonl``) for facts about
this project's data, and one in the recipe memory root (``assistant_notes.jsonl``) for how the
user works, shared by every project. Claude adds and removes notes through its tools; the user
does the same in the Claude window. Every message to Claude carries the notes (see
``router.build_prompt``), capped so they never crowd out the conversation.

Both files are append-only: a deletion is a tombstone line, never a rewrite, so two
workstations sharing one memory folder (``BFS_MEMORY_DIR`` on a synced drive or a network
share) can both write without losing each other's notes. The reader folds the lines back
into notes, skips any it cannot parse, and keeps one note per text.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from bfs2.recipes import memory_root

from .session import STATE_DIRNAME

Scope = Literal["project", "all_projects"]
SCOPES: tuple[Scope, ...] = ("project", "all_projects")

#: Longest single note; a note is one self-contained sentence or two, not a transcript.
MAX_NOTE_CHARS = 500
#: Most note text sent with one message; notes beyond it are left out (and counted).
MAX_PROMPT_CHARS = 6000
#: Longest excerpt of an earlier exchange quoted in a learning instruction.
MAX_QUOTE_CHARS = 300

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
        notes += read_notes(notes_path(project_root, scope), scope)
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
        for existing in read_notes(path, scope):
            if existing.text.casefold() == text.casefold():
                return existing
        note = Note(uuid.uuid4().hex[:8], text, scope, datetime.now().isoformat(timespec="seconds"), by)
        _append(path, [_record(note)])
    return note


def remove_note(project_root: Path | str, note_id: str) -> Note:
    """Delete the note with ``note_id`` from whichever scope holds it (by appending a tombstone)."""
    with _lock:
        for scope in SCOPES:
            path = notes_path(project_root, scope)
            removed = next((n for n in read_notes(path, scope) if n.note_id == note_id), None)
            if removed is not None:
                # Every copy of the text goes: two workstations saving it at once wrote two ids, and the reader
                # shows one, so deleting only that one would bring the other back.
                ids = {note_id} | {i for i, text in _id_texts(path).items() if text == removed.text.casefold()}
                deleted = datetime.now().isoformat(timespec="seconds")
                _append(path, [{"note_id": i, "deleted": deleted} for i in sorted(ids)])
                return removed
    raise ValueError(f"No note {note_id!r}; the notes sent with the message list each id.")


def merge_notes(path: Path, scope: Scope, incoming: Iterable[Note]) -> tuple[list[Note], list[Note]]:
    """Append ``incoming`` notes to the file at ``path``; nothing already there changes.

    Returns (added, skipped). A note is skipped when the same text is already there, when its id was
    deleted here (an import never revives a note the user deleted on this workstation), or when its
    text is empty or too long. An added note keeps its id, date and author unless the id is taken.
    """
    added: list[Note] = []
    skipped: list[Note] = []
    with _lock:
        existing = read_notes(path, scope)
        texts = {n.text.casefold() for n in existing}
        ids = set(_id_texts(path))
        deleted = ids - {n.note_id for n in existing}
        for note in incoming:
            text = " ".join(note.text.split())
            if not text or len(text) > MAX_NOTE_CHARS or text.casefold() in texts or note.note_id in deleted:
                skipped.append(note)
                continue
            note_id = note.note_id if note.note_id not in ids else uuid.uuid4().hex[:8]
            kept = Note(note_id, text, scope, note.created, note.by)
            added.append(kept)
            texts.add(text.casefold())
            ids.add(note_id)
        if added:
            _append(path, [_record(n) for n in added])
    return added, skipped


def note_changes(before: Iterable[Note], after: Iterable[Note]) -> dict[str, list[dict[str, str]]]:
    """Notes saved and removed between two listings, as the reply shows them: id, scope, text."""
    old = {n.note_id: n for n in before}
    new = {n.note_id: n for n in after}

    def rows(ids: Iterable[str], source: dict[str, Note]) -> list[dict[str, str]]:
        return [{"note_id": i, "scope": source[i].scope, "text": source[i].text} for i in sorted(ids)]

    return {"saved": rows(new.keys() - old.keys(), new), "removed": rows(old.keys() - new.keys(), old)}


def prompt_order(notes: Iterable[Note]) -> list[Note]:
    """The order notes are sent in, and so which ones are left out when they exceed the cap.

    Notes the user wrote come first (they are explicit instructions), then Claude's; newest first
    within each. Deterministic, so the same notes always reach Claude.
    """
    newest = sorted(notes, key=lambda n: (n.created, n.note_id), reverse=True)
    return sorted(newest, key=lambda n: n.by != "user")


def notes_block(project_root: Path | str) -> str:
    """The notes as sent with each message, within ``MAX_PROMPT_CHARS`` (see :func:`prompt_order`)."""
    try:
        notes = prompt_order(list_notes(project_root))
    except OSError as exc:
        return f"Notes from earlier sessions: could not be read ({exc})."
    if not notes:
        return "Notes from earlier sessions: none yet."
    lines, used = [], 0
    for note in notes:
        # The scope as bfs_remember spells it: a note listed as "all projects" was copied back with the space.
        line = f"- [{note.note_id}, {note.scope}] {note.text}"
        if used + len(line) > MAX_PROMPT_CHARS:
            break
        lines.append(line)
        used += len(line)
    left_out = (
        f"\n({len(notes) - len(lines)} older notes left out for length, the user's own kept first; the user sees "
        "all of them in the Claude window.)"
        if len(lines) < len(notes)
        else ""
    )
    return "Notes from earlier sessions (follow them; id and scope in brackets):\n" + "\n".join(lines) + left_out


# ------------------------------------------------------------------ learning from the conversation
#: A message that corrects the previous reply: it opens by saying the reply was wrong.
_CORRECTION = re.compile(
    r"^\s*(no\b|nope\b|not\s+quite\b|wrong\b|that'?s\s+(not|wrong)\b|that\s+is\s+(not|wrong)\b|actually\b|"
    r"i\s+(meant|said|told\s+you)\b|instead\b)",
    re.IGNORECASE,
)
#: A sentence ending in a question mark (not a URL's "?a=b").
_QUESTION = re.compile(r"[^.!?\n]*\?(?=[\s*_)\]]|$)")


def asked_question(answer: str) -> str | None:
    """The questions a reply put to the user (the last two, quoted), else None.

    A question is a sentence ending in "?" followed by a space, an end of line or closing markup,
    outside code: a URL's query string (``?a=b``) is not one. Claude's replies put questions
    anywhere (first, in a numbered list, before "I won't change anything until you answer"), so
    any question counts.
    """
    prose = re.sub(r"```.*?```|`[^`]*`", " ", answer or "", flags=re.DOTALL)
    questions = [q.strip(" *_#>-\t") for q in _QUESTION.findall(prose)]
    questions = [q for q in questions if len(q) > 1]
    return _quote(" ".join(questions[-2:])) if questions else None


def is_correction(text: str) -> bool:
    """True when a message opens by saying the previous reply was wrong ("No, ...", "Actually ...")."""
    return bool(_CORRECTION.match(text or ""))


def learning_nudge(request: dict[str, Any], requests: list[dict[str, Any]], conversation: str | None) -> str:
    """An instruction added to ``request`` when it resolves something Claude should not ask again.

    ``requests`` is the session's history and ``conversation`` the Claude conversation the request
    continues (None for a new one). The rule looks at the reply just before this message only:

    * the user gave it a thumbs-down: record what went wrong (the reply is quoted, so this works in
      a new conversation too);
    * in the same conversation, it ended on a question (:func:`asked_question`) or this message
      corrects it (:func:`is_correction`): save the resolved fact or preference.

    Returns "" when none applies.
    """
    ids = [r.get("id") for r in requests]
    index = ids.index(request.get("id")) if request.get("id") in ids else len(requests)
    previous = next((r for r in reversed(requests[:index]) if r.get("status") == "answered"), None)
    if previous is None:
        return ""
    save = (
        "Before you reply, save the resolved fact or preference with bfs_remember (scope project for this "
        "project's data, all_projects for how the user works) unless a note above already says it, and name the "
        "note in your reply. Skip it only when the answer applies to this one request and nothing later."
    )
    if previous.get("feedback") == "down":
        return (
            "Learning from the user: the user marked your earlier reply as unhelpful. It answered "
            f"{_quote(previous.get('text', ''))!r} with {_quote(previous.get('answer') or '')!r}. Find out what was "
            "wrong (this message may say), correct it, then record the lesson with bfs_remember so no later "
            "session repeats it, and name the note in your reply."
        )
    same_conversation = conversation is not None and (previous.get("summary") or {}).get("session_id") == conversation
    if not same_conversation:
        return ""
    question = asked_question(previous.get("answer") or "")
    if question:
        return f"Learning from the user: this message answers your question {question!r}. {save}"
    if is_correction(request.get("text", "")):
        return f"Learning from the user: this message corrects your previous reply. {save}"
    return ""


# ------------------------------------------------------------------ files
def read_notes(path: Path, scope: Scope) -> list[Note]:
    """The notes in one file: tombstoned ones dropped, one per text (the first saved), unparsable lines skipped."""
    if not path.exists():
        return []
    notes: dict[str, Note] = {}
    deleted: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            if data.get("deleted"):
                deleted.add(str(data["note_id"]))
                continue
            note = Note(data["note_id"], data["text"], scope, data["created"], data.get("by", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue  # a hand-edited or torn line that no longer parses is skipped, not fatal
        notes.setdefault(note.note_id, note)
    seen: set[str] = set()
    kept = []
    for note in notes.values():
        if note.note_id in deleted or note.text.casefold() in seen:
            continue  # two workstations saving the same text at once keep one copy
        seen.add(note.text.casefold())
        kept.append(note)
    return kept


def _record(note: Note) -> dict[str, str]:
    return {k: v for k, v in asdict(note).items() if k != "scope"}


def _append(path: Path, records: list[dict[str, str]]) -> None:
    """Append whole lines in one write; first end a torn last line, so the new ones stay readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r) + "\n" for r in records).encode("utf-8")
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as reader:
            reader.seek(-1, 2)
            if reader.read(1) != b"\n":
                payload = b"\n" + payload
    if sys.platform == "win32":
        _append_atomic_windows(path, payload)
    else:
        with open(path, "ab") as handle:  # O_APPEND: each write lands whole at the end
            handle.write(payload)


if sys.platform == "win32":  # pragma: no cover - exercised by the Windows CI job
    import ctypes
    import ctypes.wintypes as _wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = _wt.HANDLE
    _k32.CreateFileW.argtypes = [_wt.LPCWSTR, _wt.DWORD, _wt.DWORD, ctypes.c_void_p, _wt.DWORD, _wt.DWORD, _wt.HANDLE]
    _k32.WriteFile.argtypes = [_wt.HANDLE, ctypes.c_char_p, _wt.DWORD, ctypes.POINTER(_wt.DWORD), ctypes.c_void_p]
    _k32.CloseHandle.argtypes = [_wt.HANDLE]
    _FILE_APPEND_DATA, _SYNCHRONIZE = 0x0004, 0x00100000
    _SHARE_ALL, _OPEN_ALWAYS, _FILE_ATTRIBUTE_NORMAL = 0x7, 4, 0x80
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    def _append_atomic_windows(path: Path, payload: bytes) -> None:
        """Append through a handle holding FILE_APPEND_DATA but not FILE_WRITE_DATA.

        The C runtime only emulates O_APPEND on Windows: Python's "ab" seeks to the end and then writes,
        so two workstations appending to one shared notes file overwrite each other's lines (reproduced:
        notes lost within 300 appends from each of two processes). Without FILE_WRITE_DATA, every write
        lands at the end of the file, wherever the other writer left it.
        """
        handle = _k32.CreateFileW(
            str(path), _FILE_APPEND_DATA | _SYNCHRONIZE, _SHARE_ALL, None, _OPEN_ALWAYS, _FILE_ATTRIBUTE_NORMAL, None
        )
        if not handle or handle == _INVALID_HANDLE:
            raise OSError(ctypes.get_last_error(), f"CreateFileW({path}) failed")
        try:
            done = _wt.DWORD()
            if not _k32.WriteFile(handle, payload, len(payload), ctypes.byref(done), None) or done.value != len(
                payload
            ):
                raise OSError(ctypes.get_last_error(), f"WriteFile({path}) wrote {done.value} of {len(payload)}")
        finally:
            _k32.CloseHandle(handle)


def _id_texts(path: Path) -> dict[str, str]:
    """Every id ever written to a notes file, deleted ones included, with its casefolded text ("" if none)."""
    if not path.exists():
        return {}
    ids: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            data = json.loads(line)
            note_id = str(data["note_id"])
            text = str(data.get("text") or "").casefold()
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if text or note_id not in ids:
            ids[note_id] = text
    return ids


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_QUOTE_CHARS else text[: MAX_QUOTE_CHARS - 3] + "..."


__all__ = [
    "MAX_NOTE_CHARS",
    "MAX_PROMPT_CHARS",
    "SCOPES",
    "Note",
    "add_note",
    "asked_question",
    "is_correction",
    "learning_nudge",
    "list_notes",
    "merge_notes",
    "note_changes",
    "notes_block",
    "notes_path",
    "prompt_order",
    "read_notes",
    "remove_note",
]
