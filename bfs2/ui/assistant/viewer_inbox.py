"""Questions the Data Viewer sends to the in-app assistant ("Ask Claude about this view").

The viewer (``bfs2/ui/dashboard/assistant_bridge.py``) and BFS2's Streamlit app run in different
processes, so they talk through files under ``<project>/.bfs_assistant/viewer_inbox/``:

- ``<ask id>/request.json`` is one question: the user's words and the view they were looking at
  (:class:`ViewerAsk`: the view mode and dims, the scene and filters as FilterSpec text, the main
  chart, the panels, the KPI cards, the saved view config) plus ``fig_<n>.png`` for each chart that
  could be rendered. The viewer writes it with ``status`` ``"rendering"`` at once and renders the
  charts on a thread (kaleido takes about 1.7 s a chart), then rewrites it as ``"ready"``. Every
  write goes to a temporary file first, so a reader never sees half a file. Every write is also
  signed (``auth``: an HMAC over the request and each PNG it names, with a key kept in the user's
  home folder, :func:`ask_key_path`), because a project folder on a shared drive can be written by
  anyone: BFS2 submits only the questions this user's own Data Viewer wrote.
- ``<ask id>/claimed.json`` is created with ``O_EXCL`` by the one Streamlit tab that takes the
  question (:func:`claim_ask`), so two BFS tabs never submit it twice, and ``result.json`` says what
  became of it (the assistant request id, or why it failed).
- ``listener.json`` is the Streamlit side's heartbeat (:func:`touch_listener`), written by every BFS
  tab and the Claude window every two seconds. The viewer reads it (:func:`listener_alive`) to tell
  the user whether anything will pick the question up, and otherwise how to ask from a terminal.

:func:`deliver_pending_asks` is the Streamlit side: it submits each ready question to the project's
router and attaches the charts to the new request, so they show under Claude's reply. Claude sees the
images through ``bfs_viewer_state(request=<ask id>)``. Nothing here imports Streamlit or Dash.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ASK_MAX_AGE_S",
    "INBOX_DIRNAME",
    "LISTENER_STALE_S",
    "AskFigure",
    "ViewerAsk",
    "ask_folder",
    "ask_key_path",
    "ask_prompt",
    "ask_summary",
    "available_asks",
    "claim_ask",
    "cli_hint",
    "deliver_pending_asks",
    "figure_digest",
    "filter_spec_lines",
    "finish_ask",
    "inbox_dir",
    "listener_alive",
    "new_ask_id",
    "pending_asks",
    "prune_asks",
    "read_ask",
    "read_result",
    "record_result",
    "touch_listener",
    "verified_images",
    "write_ask",
]

#: The inbox folder under the assistant's state folder (``<project>/.bfs_assistant``).
INBOX_DIRNAME = "viewer_inbox"
_STATE_DIRNAME = ".bfs_assistant"
REQUEST_FILE = "request.json"
CLAIM_FILE = "claimed.json"
RESULT_FILE = "result.json"
LISTENER_FILE = "listener.json"
#: Seconds after its last heartbeat a Streamlit listener counts as gone (it beats every 2 s).
LISTENER_STALE_S = 10.0
#: A question older than this is not submitted any more: a BFS2 app opened an hour later must not
#: answer a question the user has forgotten about.
ASK_MAX_AGE_S = 15 * 60.0
#: A question still "rendering" after this long is taken without the charts that did not finish
#: (the viewer that rendered them was closed).
RENDER_TIMEOUT_S = 120.0
#: The longest question the viewer accepts, and the most charts it attaches.
MAX_QUESTION_CHARS = 1500
MAX_FIGURES = 4
#: The largest chart PNG read from an ask folder, the Claude API's image limit (``tool_base.MAX_FIGURE_BYTES``).
#: A 900x520 chart is far smaller; the cap bounds what an unsigned request can make BFS2 read.
MAX_PNG_BYTES = 5 * 1024 * 1024
#: The largest JSON file read from the inbox; a request is a few kB (its view config included).
MAX_JSON_BYTES = 1024 * 1024
#: The assistant refuses a message over 4000 characters (``AssistantSession.submit_request``).
MAX_PROMPT_CHARS = 3900
#: Asks kept on disk; older ones are deleted by :func:`prune_asks`.
KEEP_ASKS = 20
_MAX_LINES = 12
_MAX_TRACES = 12

STATUS_RENDERING = "rendering"
STATUS_READY = "ready"
STATUS_REFUSED = "refused"

#: Length of the user's signing key (:func:`ask_key_path`).
KEY_BYTES = 32
#: What :func:`deliver_pending_asks` records for a question whose ``auth`` does not check out (the
#: viewer's Ask Claude box and BFS2's Claude panel show it).
NOT_YOURS = (
    "The request was not written by this user's Data Viewer and was ignored. BFS2 takes a question only "
    "from a Data Viewer run by the same user account, which signs it with that user's key "
    "(~/.bfs2/assistant/viewer_inbox.key)."
)


def inbox_dir(project_root: str | Path) -> Path:
    """``<project>/.bfs_assistant/viewer_inbox`` (not created here)."""
    return Path(project_root) / _STATE_DIRNAME / INBOX_DIRNAME


def ask_folder(project_root: str | Path, ask_id: str) -> Path:
    """The folder of one question; ``ask_id`` must be a plain name (no path separators).

    Windows rules on every OS: ``a\\b`` is one legal POSIX file name, but the project folder
    may be shared with a Windows machine that would read it as a path.
    """
    if not ask_id or PureWindowsPath(ask_id).name != ask_id or ask_id in (".", ".."):
        raise ValueError(f"Not an Ask Claude request id: {ask_id!r}.")
    return inbox_dir(project_root) / ask_id


def new_ask_id(now: float | None = None) -> str:
    """A sortable, unique id: ``ask-<yyyymmdd-hhmmss>-<6 hex>``."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() if now is None else now))
    return f"ask-{stamp}-{uuid.uuid4().hex[:6]}"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` to ``path`` through a temporary file in the same folder, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(payload, default=str), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _read_regular(path: Path, limit: int) -> bytes:
    """The bytes of ``path`` when it is a regular file of at most ``limit`` bytes.

    Anyone who can write the project folder can put anything at an inbox path, and this runs before
    any signature is checked. So the file is opened without blocking where the OS has ``O_NONBLOCK``
    (opening a FIFO for reading otherwise waits for a writer forever), its type and size are checked
    on the open descriptor, and only the bytes that size covers are read.

    Raises:
        OSError: it cannot be opened (FileNotFoundError when it is not there).
        ValueError: it is not a regular file, or it holds more than ``limit`` bytes.
    """
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with open(fd, "rb") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path.name} is not a regular file")
        if info.st_size > limit:
            raise ValueError(f"{path.name} is larger than {limit} bytes")
        return handle.read(info.st_size)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(_read_regular(path, MAX_JSON_BYTES).decode("utf-8"))
    except (OSError, ValueError, RecursionError):  # RecursionError: JSON nested too deep to parse
        return None
    return data if isinstance(data, dict) else None


def _same_folder(a: str | Path, b: str | Path) -> bool:
    """Whether ``a`` and ``b`` name one folder, however spelled (the viewer writes ``C:/p``, BFS2 has
    ``C:\\p``; a symlink and its target). False for a path that cannot be one (a NUL in it)."""
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError):
        return False


# --------------------------------------------------------------------------- the user's signing key


def ask_key_path() -> Path:
    """``~/.bfs2/assistant/viewer_inbox.key``: the key that signs this user's questions.

    In the user's home folder, never the project's: anyone who can write the project folder could
    otherwise read it and sign a question of their own.
    """
    return Path.home() / ".bfs2" / "assistant" / "viewer_inbox.key"


def _read_key() -> bytes | None:
    """The signing key, or None when there is none (or it is not :data:`KEY_BYTES` long)."""
    try:
        key = ask_key_path().read_bytes()
    except OSError:
        return None
    return key if len(key) == KEY_BYTES else None


def _user_key() -> bytes:
    """The signing key, made on first use: random bytes, owner-only on POSIX, put in place whole.

    A key another process put there first is kept and used: two Data Viewers signing their first
    question at once would otherwise each replace the other's key, and the first question would then
    fail the check.
    """
    key = _read_key()
    if key is not None:
        return key
    path = ask_key_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = secrets.token_bytes(KEY_BYTES)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    # O_BINARY: Windows opens a descriptor in text mode, which would turn a 0x0A byte into two.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key)
    try:
        try:
            os.link(tmp, path)  # unlike os.replace, never replaces a file that is already there
        except FileExistsError:
            theirs = _read_key()
            if theirs is not None:
                return theirs
            os.replace(tmp, path)  # the file there is not a key (wrong length)
        except OSError:  # a file system without hard links
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return key


# --------------------------------------------------------------------------- the request


@dataclass(frozen=True)
class AskFigure:
    """One chart of the view: where it is (``panel``), what it shows, and its PNG when one was made.

    ``file`` is the PNG's name inside the ask folder, or ``""`` when no image was made (``reason``
    says why). ``summary`` is :func:`figure_digest` of the figure, which is there either way.
    """

    panel: str
    title: str
    file: str = ""
    backend: str | None = None
    reason: str = ""
    summary: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "summary": dict(self.summary)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AskFigure:
        return cls(
            panel=str(data.get("panel", "")),
            title=str(data.get("title", "")),
            file=str(data.get("file") or ""),
            backend=data.get("backend"),
            reason=str(data.get("reason") or ""),
            summary=dict(data.get("summary") or {}),
        )


@dataclass(frozen=True)
class ViewerAsk:
    """A question from the Data Viewer and the view it is about (one ``request.json``).

    ``auth`` is the signature :func:`write_ask` gave the file, read back with it; it says who wrote
    the file, not what was asked, so two asks that differ only there are equal.
    """

    id: str
    question: str
    created: float
    project_root: str
    session_id: str = ""
    status: str = STATUS_READY
    mode: str | None = None
    dims: str | None = None
    mode_label: str = ""
    scene: str | None = None
    filters: tuple[str, ...] = ()
    chart: Mapping[str, Any] = field(default_factory=dict)
    panels: tuple[Mapping[str, Any], ...] = ()
    kpis: tuple[str, ...] = ()
    figures: tuple[AskFigure, ...] = ()
    view_config: Mapping[str, Any] = field(default_factory=dict)
    auth: str = field(default="", compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "created": self.created,
            "project_root": self.project_root,
            "session_id": self.session_id,
            "status": self.status,
            "mode": self.mode,
            "dims": self.dims,
            "mode_label": self.mode_label,
            "scene": self.scene,
            "filters": list(self.filters),
            "chart": dict(self.chart),
            "panels": [dict(p) for p in self.panels],
            "kpis": list(self.kpis),
            "figures": [f.to_dict() for f in self.figures],
            "view_config": dict(self.view_config),
            "auth": self.auth,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ViewerAsk:
        return cls(
            id=str(data["id"]),
            question=str(data.get("question") or ""),
            created=float(data.get("created") or 0.0),
            project_root=str(data.get("project_root") or ""),
            session_id=str(data.get("session_id") or ""),
            status=str(data.get("status") or STATUS_READY),
            mode=data.get("mode"),
            dims=data.get("dims"),
            mode_label=str(data.get("mode_label") or ""),
            scene=data.get("scene"),
            filters=tuple(str(f) for f in data.get("filters") or ()),
            chart=dict(data.get("chart") or {}),
            panels=tuple(dict(p) for p in data.get("panels") or () if isinstance(p, Mapping)),
            kpis=tuple(str(k) for k in data.get("kpis") or ()),
            figures=tuple(AskFigure.from_dict(f) for f in data.get("figures") or () if isinstance(f, Mapping)),
            view_config=dict(data.get("view_config") or {}),
            auth=str(data.get("auth") or ""),
        )


def _figure_pngs(folder: Path, ask: ViewerAsk) -> list[tuple[AskFigure, bytes | None]]:
    """Each chart of ``ask`` that names a PNG, with its bytes: None when the file is missing, not a
    regular file, larger than :data:`MAX_PNG_BYTES` (no more than that is read, :func:`_read_regular`),
    or named with a path (``figure.file`` comes from request.json, so it gets :func:`write_ask`'s
    plain-name rule and is never read from outside ``folder``)."""
    found: list[tuple[AskFigure, bytes | None]] = []
    for figure in ask.figures:
        if not figure.file:
            continue
        png = None
        if PureWindowsPath(figure.file).name == figure.file:
            try:
                png = _read_regular(folder / figure.file, MAX_PNG_BYTES)
            except (OSError, ValueError):
                png = None
        found.append((figure, png))
    return found


def _ask_auth(key: bytes, ask: ViewerAsk, pngs: Sequence[bytes | None]) -> str:
    """HMAC-SHA256 of ``ask`` (canonical JSON of every field but ``auth``) and the sha256 of each PNG.

    A PNG that is not there is signed as absent, so adding one later fails the check as surely as
    swapping or deleting one.
    """
    fields = {k: v for k, v in ask.to_dict().items() if k != "auth"}
    text = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    mac = hmac.new(key, text.encode("ascii"), hashlib.sha256)
    for png in pngs:
        mac.update(b"\n" + (hashlib.sha256(png).hexdigest().encode("ascii") if png is not None else b"-"))
    return mac.hexdigest()


def write_ask(project_root: str | Path, ask: ViewerAsk, images: Mapping[str, bytes] | None = None) -> Path:
    """Write ``ask`` (and ``images``, PNG bytes by file name) into its folder, signed. Returns ``request.json``.

    The images are written before the request that names them, so a reader that sees a figure's
    ``file`` finds the PNG. ``auth`` is signed with this user's key (made on first use) over the
    request and every PNG it names, so each rewrite (``rendering``, then ``ready`` with the charts)
    carries a signature of its own.
    """
    folder = ask_folder(project_root, ask.id)
    folder.mkdir(parents=True, exist_ok=True)
    for name, png in (images or {}).items():
        if PureWindowsPath(name).name != name:  # Windows rules on every OS, like ask_folder
            raise ValueError(f"Not a plain file name: {name!r}.")
        tmp = folder / f".{name}.{uuid.uuid4().hex[:6]}.tmp"
        tmp.write_bytes(png)
        os.replace(tmp, folder / name)
    # Sign what a reader parses back (JSON types, from_dict's defaults), not the caller's objects.
    ask = ViewerAsk.from_dict(json.loads(json.dumps(ask.to_dict(), default=str)))
    auth = _ask_auth(_user_key(), ask, [png for _figure, png in _figure_pngs(folder, ask)])
    path = folder / REQUEST_FILE
    _write_json(path, {**ask.to_dict(), "auth": auth})
    return path


def verified_images(project_root: str | Path, ask: ViewerAsk) -> list[tuple[AskFigure, bytes]] | None:
    """The charts of ``ask`` with their PNG bytes when this user's Data Viewer wrote it, else None.

    ``ask.auth`` must match the signature :func:`write_ask` makes with this user's key, so a question
    planted in a shared project folder, edited, or with a chart swapped is refused. The signed
    ``ask.project_root`` must be ``project_root``: the key is the user's, not the project's, so a
    question copied from another project's inbox is signed too. Each PNG is read once: the bytes
    returned are the ones checked, so attach these rather than reading the file again.
    """
    key = _read_key()
    if key is None or not ask.auth or not ask.project_root or not _same_folder(ask.project_root, project_root):
        return None
    if sum(1 for figure in ask.figures if figure.file) > MAX_FIGURES:  # more than the viewer ever attaches
        return None
    pngs = _figure_pngs(ask_folder(project_root, ask.id), ask)
    try:
        expected = _ask_auth(key, ask, [png for _figure, png in pngs])
    except TypeError:  # e.g. ``"chart": [[1, 2], ["a", 3]]`` reads as a dict whose keys do not sort
        return None
    if not hmac.compare_digest(expected.encode("ascii"), ask.auth.encode("utf-8", "replace")):
        return None
    return [(figure, png) for figure, png in pngs if png is not None]


def read_ask(project_root: str | Path, ask_id: str) -> ViewerAsk | None:
    """The question ``ask_id``, or None when it is missing or unreadable.

    Also None for an ``ask_id`` that cannot name a folder (``a\\b`` is a legal POSIX folder name) and
    for a request whose own ``id`` is not ``ask_id``: the delivery loop reads, claims and refuses a
    question by that ``id``, so either would stop it or point it at another folder.
    """
    try:
        return _load_ask(ask_folder(project_root, ask_id), ask_id)
    except ValueError:
        return None


def _load_ask(folder: Path, ask_id: str) -> ViewerAsk | None:
    """The question in ``folder``, or None while there is none to read (not written yet, or it cannot
    be opened just now: the viewer may be replacing it).

    Raises:
        ValueError: a ``request.json`` that can never be read as question ``ask_id``: not a regular
            file, larger than :data:`MAX_JSON_BYTES`, not a request, or carrying another ``id``.
    """
    try:
        raw = _read_regular(folder / REQUEST_FILE, MAX_JSON_BYTES)
    except OSError:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError(type(data).__name__)
        ask = ViewerAsk.from_dict(data)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:  # Overflow: a 400-digit created
        raise ValueError(f"{REQUEST_FILE} is not a request ({type(exc).__name__})") from exc
    if ask.id != ask_id:
        raise ValueError(f"the id in {REQUEST_FILE} is not its folder's name")
    return ask


def _ready(ask: ViewerAsk, now: float) -> bool:
    return ask.status == STATUS_READY or now - ask.created >= RENDER_TIMEOUT_S


def _scan_inbox(project_root: str | Path, now: float, max_age: float) -> tuple[list[ViewerAsk], list[tuple[str, str]]]:
    """``(questions ready to submit, (id, why) of each unclaimed request that can never be read)``."""
    try:
        folders = [p for p in inbox_dir(project_root).iterdir() if p.is_dir()]
    except OSError:
        return [], []
    asks = []
    unreadable = []
    for folder in folders:
        if (folder / CLAIM_FILE).exists():
            continue
        try:
            ask_folder(project_root, folder.name)
        except ValueError:  # ``x\y``, a legal POSIX folder name that names no question
            continue
        try:
            ask = _load_ask(folder, folder.name)
        except ValueError as exc:
            unreadable.append((folder.name, str(exc)))
            continue
        if ask is None or now - ask.created > max_age or not _ready(ask, now):
            continue
        asks.append(ask)
    return sorted(asks, key=lambda a: (a.created, a.id)), unreadable


def pending_asks(
    project_root: str | Path, *, now: float | None = None, max_age: float = ASK_MAX_AGE_S
) -> list[ViewerAsk]:
    """Questions ready to submit, oldest first: unclaimed, no older than ``max_age`` seconds, and
    done rendering (or rendering for longer than :data:`RENDER_TIMEOUT_S`)."""
    return _scan_inbox(project_root, time.time() if now is None else now, max_age)[0]


def claim_ask(project_root: str | Path, ask_id: str, by: str) -> bool:
    """Take question ``ask_id`` for submitting; True for exactly one caller, whatever the process."""
    path = ask_folder(project_root, ask_id) / CLAIM_FILE
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    except OSError as exc:
        logger.info("Could not claim viewer question %s: %s", ask_id, exc)
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"by": by, "ts": time.time()}, handle)
    return True


def record_result(
    project_root: str | Path, ask_id: str, *, status: str, request_id: str | None = None, error: str = ""
) -> None:
    """Say what became of a claimed question (``submitted`` with the request id, or ``failed``)."""
    payload = {"status": status, "request_id": request_id, "error": error, "ts": time.time()}
    _write_json(ask_folder(project_root, ask_id) / RESULT_FILE, payload)


def read_result(project_root: str | Path, ask_id: str) -> dict[str, Any] | None:
    """What :func:`record_result` wrote for ``ask_id``, or None while the question waits."""
    return _read_json(ask_folder(project_root, ask_id) / RESULT_FILE)


def prune_asks(project_root: str | Path, keep: int = KEEP_ASKS) -> int:
    """Delete all but the newest ``keep`` question folders (ids sort by time). Returns how many went."""
    try:
        folders = sorted(p for p in inbox_dir(project_root).iterdir() if p.is_dir() and p.name.startswith("ask-"))
    except OSError:
        return 0
    stale = folders[: max(0, len(folders) - keep)]
    for folder in stale:
        shutil.rmtree(folder, ignore_errors=True)
    return len(stale)


# --------------------------------------------------------------------------- the listener heartbeat


def touch_listener(project_root: str | Path, *, pid: int | None = None, now: float | None = None) -> bool:
    """Record that a BFS2 tab is listening for questions on ``project_root``. False when it cannot write."""
    payload = {"pid": os.getpid() if pid is None else pid, "ts": time.time() if now is None else now}
    try:
        _write_json(inbox_dir(project_root) / LISTENER_FILE, payload)
    except OSError as exc:
        logger.info("Could not write the assistant listener heartbeat: %s", exc)
        return False
    return True


def listener_alive(project_root: str | Path, *, now: float | None = None, stale: float = LISTENER_STALE_S) -> bool:
    """True when a BFS2 tab or Claude window of this project beat within ``stale`` seconds."""
    beat = _read_json(inbox_dir(project_root) / LISTENER_FILE)
    try:
        ts = float((beat or {}).get("ts", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    return (time.time() if now is None else now) - ts <= stale


# --------------------------------------------------------------------------- describing the view


def _fmt(value: Any) -> str:
    """A value as short text: floats to 4 significant digits, sequences comma-joined (capped)."""
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        items = [_fmt(v) for v in value]
        shown = ", ".join(items[:_MAX_LINES])
        return f"[{shown}{', ...' if len(items) > _MAX_LINES else ''}]"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_text(value)
    return str(value)


def _dataclass_text(obj: Any) -> str:
    """``Name(field=value, ...)`` with only the fields that differ from their defaults."""
    parts = []
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        default = f.default if f.default is not dataclasses.MISSING else None
        if f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        if value == default:
            continue
        parts.append(f"{f.name}={_fmt(value)}")
    return f"{type(obj).__name__}({', '.join(parts)})"


def filter_spec_lines(spec: Any) -> list[str]:
    """One ``field: value`` line per FilterSpec field that narrows the view (pure).

    Works over the dataclass fields, so a field a later FilterSpec adds is described too. An empty
    spec gives ``[]``: nothing is filtered.
    """
    if spec is None or not dataclasses.is_dataclass(spec):
        return []
    lines = []
    for f in dataclasses.fields(spec):
        value = getattr(spec, f.name)
        if f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        else:
            default = None if f.default is dataclasses.MISSING else f.default
        if value == default or value in (None, (), "", []):
            continue
        # The class column and the outlier direction mean nothing without classes or an outlier rule.
        if f.name == "classes_column" or (f.name == "outlier_direction" and getattr(spec, "outlier_col", None) is None):
            continue
        lines.append(f"{f.name}: {_fmt(value)}")
    return lines


def _axis_title(layout: Mapping[str, Any], axis: str) -> str:
    title = (layout.get(axis) or {}).get("title")
    if isinstance(title, Mapping):
        title = title.get("text")
    return str(title or "")


def _n_points(trace: Mapping[str, Any]) -> int:
    for key in ("x", "y", "z", "values", "lowerfence"):
        values = trace.get(key)
        if isinstance(values, (list, tuple)):
            return len(values)
        if isinstance(values, Mapping) and "shape" in values:  # plotly's typed-array JSON
            shape = values.get("shape")
            try:
                return int(str(shape).split(",")[0])
            except ValueError:
                return 0
    return 0


def figure_digest(figure: Any) -> dict[str, Any]:
    """What a Plotly figure (dict or Figure) shows, as JSON: title, axis titles and the traces (pure).

    The text half of a chart sent to Claude, there whether or not a PNG could be rendered.
    """
    if hasattr(figure, "to_plotly_json"):
        figure = figure.to_plotly_json()
    if not isinstance(figure, Mapping):
        return {}
    layout = figure.get("layout") or {}
    title = layout.get("title")
    if isinstance(title, Mapping):
        title = title.get("text")
    traces = [t for t in figure.get("data") or [] if isinstance(t, Mapping)]
    shown = [
        {"type": str(t.get("type") or "scatter"), "name": str(t.get("name") or ""), "points": _n_points(t)}
        for t in traces[:_MAX_TRACES]
    ]
    digest: dict[str, Any] = {
        "title": str(title or ""),
        "x_title": _axis_title(layout, "xaxis"),
        "y_title": _axis_title(layout, "yaxis"),
        "traces": shown,
        "n_traces": len(traces),
    }
    if not traces:
        annotations = [a.get("text") for a in layout.get("annotations") or [] if isinstance(a, Mapping)]
        if annotations:
            digest["message"] = str(annotations[0])
    return digest


def _chart_line(chart: Mapping[str, Any]) -> str:
    ys = chart.get("y")
    y = ", ".join(ys) if isinstance(ys, (list, tuple)) else str(ys or "")
    parts = [str(chart.get("type") or "chart")]
    if y:
        parts.append(f"of {y}")
    if chart.get("x"):
        parts.append(f"against {chart['x']}")
    if chart.get("color_by") not in (None, "", "(none)"):
        parts.append(f"coloured by {chart['color_by']}")
    return " ".join(parts)


def _panel_line(panel: Mapping[str, Any]) -> str:
    extra = ", ".join(f"{k} {panel[k]}" for k in ("x", "y", "color_by") if panel.get(k))
    return f"{panel.get('type')}" + (f" ({extra})" if extra else "")


def ask_prompt(ask: ViewerAsk) -> str:
    """The message the assistant gets for ``ask``: the question, then the view, under 4000 characters."""
    question = ask.question.strip() or (
        "What does this view show? Point out anything that looks wrong or worth a closer look."
    )
    images = [f for f in ask.figures if f.file]
    mode = ask.mode_label or ask.mode or "unknown"
    lines = [
        f'[Asked from the Data Viewer: request "{ask.id}"]',
        question[:MAX_QUESTION_CHARS],
        "",
        "The view the user was looking at when they asked:",
        f"- View mode: {mode}" + (f", {ask.dims}" if ask.dims else ""),
        f"- Scene: {ask.scene or 'all scenes'}",
        f"- Main chart: {_chart_line(ask.chart)}",
        "- Filters (FilterSpec): " + ("; ".join(ask.filters[:_MAX_LINES]) if ask.filters else "none"),
    ]
    if ask.panels:
        lines.append("- Panels: " + "; ".join(_panel_line(p) for p in ask.panels[:_MAX_LINES]))
    if ask.kpis:
        lines.append("- KPI cards: " + "; ".join(ask.kpis[:_MAX_LINES]))
    if images:
        lines.append(
            f"- {len(images)} chart image(s) are attached ({', '.join(f.title or f.panel for f in images)}). "
            f'Call bfs_viewer_state(request="{ask.id}") to see them and the view in full.'
        )
    else:
        lines.append(
            f'- No chart image could be made; bfs_viewer_state(request="{ask.id}") returns the charts as text.'
        )
    lines.append("Use the bfs_* data tools for any number you report; the KPI values above are what the viewer showed.")
    text = "\n".join(lines)
    return text if len(text) <= MAX_PROMPT_CHARS else text[: MAX_PROMPT_CHARS - 4] + " ..."


def cli_hint(project_root: str | Path, ask_id: str) -> str:
    """How to ask the same question from a terminal when no BFS2 app is open on the project."""
    root = str(Path(project_root))
    return (
        "Start BFS2 on this project within 15 minutes and the question goes to its Claude panel. Or ask from "
        f'a terminal: run `claude mcp add bfs -- bfs assistant_mcp --project "{root}"` once, then in that folder '
        f"run `claude \"Answer the Data Viewer question {ask_id}: call bfs_viewer_state(request='{ask_id}')\"`."
    )


# --------------------------------------------------------------------------- the Streamlit side


def deliver_pending_asks(
    router: Any, *, by: str = "", now: float | None = None, on_error: Callable[[str], None] | None = None
) -> list[dict[str, Any]]:
    """Submit each ready question to ``router`` and attach its charts; returns what happened to each.

    ``router`` is an :class:`~bfs2.ui.assistant.router.AssistantRouter` (only ``submit`` and
    ``session`` are used). A question another tab claimed first is skipped. A refused submission (not
    signed in, too many waiting) is recorded as failed in the inbox and passed to ``on_error``. A
    question this user's Data Viewer did not write (:func:`verified_images` says no) is never
    submitted: it is claimed so no tab looks at it again, recorded as refused, passed to ``on_error``
    and left for :func:`prune_asks`. A ``request.json`` that can never be read (not a regular file,
    too large, not a request) is claimed and recorded as failed once, so no tab reads it again.
    """
    session = router.session
    root = Path(session.project_root)
    if not root.is_dir():
        # No project folder (a fresh install's default, a missing last project): no viewer
        # can be asking here, and the heartbeat must not create the folder.
        return []
    touch_listener(root)
    by = by or f"bfs2:{os.getpid()}"
    asks, unreadable = _scan_inbox(root, time.time() if now is None else now, ASK_MAX_AGE_S)
    for ask_id, reason in unreadable:
        if claim_ask(root, ask_id, by):
            error = f"BFS2 could not read the question: {reason}."
            logger.warning("Ignored Data Viewer question %s in %s: %s", ask_id, ask_folder(root, ask_id), error)
            record_result(root, ask_id, status="failed", error=error)
    outcomes: list[dict[str, Any]] = []
    for ask in asks:
        images = verified_images(root, ask)
        if not claim_ask(root, ask.id, by):
            continue
        if images is None:
            logger.warning("Ignored Data Viewer question %s in %s: %s", ask.id, ask_folder(root, ask.id), NOT_YOURS)
            record_result(root, ask.id, status=STATUS_REFUSED, error=NOT_YOURS)
            if on_error is not None:
                on_error(f"BFS2 did not send the Data Viewer question {ask.id} to Claude: {NOT_YOURS}")
            outcomes.append({"ask": ask.id, "status": STATUS_REFUSED, "error": NOT_YOURS})
            continue
        try:
            request = router.submit(
                ask_prompt(ask),
                model=getattr(session, "model", None),
                effort=getattr(session, "effort", None),
                run_mode=getattr(session, "run_mode", None),
            )
        except ValueError as exc:
            record_result(root, ask.id, status="failed", error=str(exc))
            if on_error is not None:
                on_error(f"Claude could not take the Data Viewer question: {exc}")
            outcomes.append({"ask": ask.id, "status": "failed", "error": str(exc)})
            continue
        for figure, png in images:
            try:
                session.attach_figure(request["id"], png, f"Your view: {figure.title or figure.panel}")
            except (KeyError, OSError) as exc:
                logger.info("Could not attach %s of %s to request %s: %s", figure.file, ask.id, request["id"], exc)
        record_result(root, ask.id, status="submitted", request_id=request["id"])
        outcomes.append({"ask": ask.id, "status": "submitted", "request_id": request["id"]})
    if outcomes:
        prune_asks(root)
    return outcomes


def ask_summary(project_root: str | Path, ask: ViewerAsk) -> dict[str, Any]:
    """The question and its view as a tool result (``bfs_viewer_state(request=...)``), images left out."""
    figures = []
    for figure in ask.figures:
        entry: dict[str, Any] = {"panel": figure.panel, "title": figure.title, "image": bool(figure.file)}
        if not figure.file and figure.reason:
            entry["no_image"] = figure.reason
        entry["shows"] = dict(figure.summary)
        figures.append(entry)
    return {
        "request": ask.id,
        "asked_seconds_ago": max(0, round(time.time() - ask.created)),
        "question": ask.question or "(none typed)",
        "view_mode": ask.mode,
        "dims": ask.dims,
        "scene": ask.scene or "all scenes",
        "chart": dict(ask.chart),
        "filters": list(ask.filters) or "none",
        "panels": [dict(p) for p in ask.panels],
        "kpis": list(ask.kpis),
        "figures": figures,
        "result": read_result(project_root, ask.id),
    }


def available_asks(project_root: str | Path, limit: int = 5) -> list[str]:
    """The newest question ids on disk, newest first (for an error naming what exists)."""
    try:
        names = sorted((p.name for p in inbox_dir(project_root).iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return []
    return names[:limit]


# --------------------------------------------------------------------------- the viewer side


def finish_ask(
    project_root: str | Path,
    ask: ViewerAsk,
    figures: Sequence[Any],
    *,
    render: Callable[..., Any] | None = None,
    width: int = 900,
    height: int = 520,
) -> ViewerAsk:
    """Render ``figures`` (one per ``ask.figures`` entry) to PNG and mark the question ready.

    Runs on a thread of the viewer. ``render`` defaults to
    :func:`~bfs2.analytics.explore.render.render_figure` (kaleido, then a matplotlib drawing); a chart
    it cannot draw, and an empty one, keeps its JSON summary and says why it has no image. The
    question is marked ready whatever fails, so it never waits for charts that will not come.
    """
    out: list[AskFigure] = []
    images: dict[str, bytes] = {}
    try:
        if render is None:
            from bfs2.analytics.explore.render import render_figure as render
        for n, (asked, figure) in enumerate(zip(ask.figures, figures, strict=False), start=1):
            entry = dataclasses.replace(asked, file="", backend=None)  # an image only once it is written
            if not entry.summary.get("n_traces"):
                out.append(dataclasses.replace(entry, reason="The chart is empty."))
                continue
            try:
                drawn = render(figure, width=width, height=height)
            except Exception as exc:  # noqa: BLE001 - a chart that fails keeps its summary
                out.append(dataclasses.replace(entry, reason=f"{type(exc).__name__}: {exc}"))
                continue
            if drawn.png is None:
                out.append(dataclasses.replace(entry, reason=drawn.reason))
                continue
            name = f"fig_{n}.png"
            images[name] = drawn.png
            out.append(dataclasses.replace(entry, file=name, backend=drawn.backend, reason=drawn.reason))
    except Exception as exc:  # noqa: BLE001 - e.g. plotly missing: the question still goes, without images
        logger.warning("Could not render the charts of viewer question %s: %s", ask.id, exc)
    out += [dataclasses.replace(f, file="", backend=None, reason="Not rendered.") for f in ask.figures[len(out) :]]
    done = dataclasses.replace(ask, figures=tuple(out), status=STATUS_READY)
    write_ask(project_root, done, images)
    return done
