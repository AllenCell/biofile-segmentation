"""Cellpose weights named by a URL: downloaded once, verified and cached.

``seg_model_nuc`` / ``seg_model_cyto`` may name an ``https://``, ``http://`` or ``s3://`` URL
(a presigned https URL included) instead of a built-in name or a file on this machine. The
file is downloaded once into Cellpose's own model cache (``$CELLPOSE_LOCAL_MODELS_PATH``,
else ``~/.cellpose/models``, the folder its built-in weights download to and the one the
Docker image keeps writable), under ``bfs2_url_models/<12 hex of the URL>/<file name>``, so
two URLs ending in the same file name cannot collide. Later runs reuse it without network.

A ``#sha256=<64 hex>`` fragment pins the file: a download, or a cached copy whose size or
modification time changed, that does not hash to it is refused. Without the fragment the computed sha256 is
logged at INFO, so every run records what it loaded.

URLs are never logged whole: a presigned URL carries credentials in its query string.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from bfs2.io.remote_file_utils import (
    _SIGNED_URL_LOG_FILTER,
    _SIGNING_QUERY_KEYS,
    _get_http_session,
    open_remote_binary,
    redact_url,
    url_for_display,
)
from bfs2.utils.path_utils import atomic_replace, win_safe_path

logger = logging.getLogger(__name__)

#: Schemes BFS2 downloads weights from.
FETCH_SCHEMES = ("https", "http", "s3")
CACHE_DIRNAME = "bfs2_url_models"
# Two characters at least, so a drive letter (C://data/x.pth) is not read as a scheme.
_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]+)://")
_SHA256 = re.compile(r"sha256=([0-9a-fA-F]{64})")
#: Query parameters that sign a presigned URL (the keys the log filter drops). A new signing
#: changes them, not the file.
_SIGNING_QUERY = re.compile(rf"^(?:{_SIGNING_QUERY_KEYS})$", re.IGNORECASE)
#: The fields of an Azure SAS (Microsoft's service, account and user delegation SAS references) that say
#: who may read the blob, how and until when. Renewing a SAS changes ``se`` and ``sig``, not the blob, so
#: on a URL carrying ``sig`` they leave the cache identity. Blob selectors (``snapshot``, ``versionid``)
#: stay, and so do the response-header overrides (``rscc`` to ``rsct``): ``rsce`` changes the bytes sent.
_AZURE_SAS_FIELDS = frozenset(
    "sv ss srt sp st se sip spr sr si ses sdd sig skoid sktid skt ske sks skv saoid suoid scid skdutid sduoid "
    "srh srq".split()
)
_CHUNK = 16 * 1024 * 1024
_HTTP_TIMEOUT_S = (15, 300)  # connect, and the longest wait for the next bytes
_CLAIM_STALE_S = 60.0  # how long a publisher waits for another's claim before failing, naming it (see _claim)
_CLAIM_POLL_S = 0.05
_lock = threading.Lock()
# Files this process already checked, by setting value, with their (size, mtime), so repeated
# resolutions stay silent.
_verified: dict[str, tuple[Path, tuple[int, int]]] = {}


class ModelURLError(ValueError):
    """A weights URL that cannot be used: malformed, unreachable, or not the file it pins."""


def is_model_url(value: str) -> bool:
    """True when a model setting names a URL (of any scheme) rather than a name or a path."""
    return bool(_SCHEME.match(str(value).strip()))


def is_presigned(value: str) -> bool:
    """True for a URL whose query string signs it; it expires and carries credentials."""
    return any(_SIGNING_QUERY.match(key) for key, _ in parse_qsl(urlsplit(str(value).strip()).query))


def _file_name(url_path: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", unquote(url_path.rpartition("/")[2]))
    return name if name.strip(".") else ""


def parse_model_url(value: str) -> tuple[str, str | None]:
    """``(download URL, pinned sha256 or None)`` for a model URL; refuses one BFS2 cannot use."""
    text = str(value).strip()
    shown = url_for_display(text)
    scheme = _SCHEME.match(text)
    if scheme is None or scheme.group(1).lower() not in FETCH_SCHEMES:
        raise ModelURLError(
            f"Cellpose weights URL {shown} uses a scheme BFS2 cannot download from. Use an https://, http:// "
            "or s3:// URL, a built-in model name, or a path to a weights file on this machine."
        )
    parts = urlsplit(text)
    if not parts.hostname:
        # Named without url_for_display, which returns a host-less URL whole, query and user info included.
        raise ModelURLError(
            f"Cellpose weights URL {parts.scheme}://{parts.path} names no host; give it after the scheme, as "
            "https://host/path/file or s3://bucket/key."
        )
    pinned = None
    if parts.fragment:
        found = _SHA256.fullmatch(parts.fragment)
        if found is None:
            raise ModelURLError(
                f"Cellpose weights URL {shown} ends in '#{parts.fragment}'. The only fragment BFS2 reads is "
                "#sha256=<the file's 64 hex digit sha256>, which pins the file; fix it or remove it."
            )
        pinned = found.group(1).lower()
    if not _file_name(parts.path):
        raise ModelURLError(f"Cellpose weights URL {shown} names no file; it must end in the weights file's name.")
    return urlunsplit(parts._replace(fragment="")), pinned


def model_cache_root() -> Path:
    """``bfs2_url_models`` in Cellpose's model cache, which honours ``CELLPOSE_LOCAL_MODELS_PATH``."""
    configured = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH", "").strip()
    base = Path(configured).expanduser() if configured else Path.home() / ".cellpose" / "models"
    return base.absolute() / CACHE_DIRNAME


def cached_model_path(value: str) -> Path:
    """Where the file a model URL names is cached: one folder per URL (without its pin or signature).

    An Azure SAS URL also leaves out the rest of its SAS, so a renewed SAS names the same file.
    """
    url, _ = parse_model_url(value)
    parts = urlsplit(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    azure_sas = any(k.lower() == "sig" for k, _ in pairs)
    query = urlencode(
        [(k, v) for k, v in pairs if not _SIGNING_QUERY.match(k) and not (azure_sas and k.lower() in _AZURE_SAS_FIELDS)]
    )
    host = parts.netloc.rpartition("@")[2].lower()
    identity = urlunsplit((parts.scheme.lower(), host, parts.path, query, ""))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return model_cache_root() / digest / _file_name(parts.path)


@contextlib.contextmanager
def _remote_chunks(url: str) -> Iterator[tuple[Iterator[bytes], int | None]]:
    """The file at ``url`` as chunks, with its size when the server states it."""
    if url.startswith("s3://"):
        with open_remote_binary(url, _CHUNK) as src:
            yield iter(lambda: src.read(_CHUNK), b""), getattr(src, "size", None)
        return
    # urllib3 logs each request line, and each retry from a logger of its own, query string included.
    for name in ("urllib3.connectionpool", "urllib3.util.retry"):
        urllib3_logger = logging.getLogger(name)
        if _SIGNED_URL_LOG_FILTER not in urllib3_logger.filters:
            urllib3_logger.addFilter(_SIGNED_URL_LOG_FILTER)
    # The session pool is keyed (and logged) by scheme and host, so it gets the URL without
    # user:password@; the request keeps them. GET, never HEAD: a presigned URL is signed for one method.
    with _get_http_session(url_for_display(url)).get(url, stream=True, timeout=_HTTP_TIMEOUT_S) as resp:
        resp.raise_for_status()
        length = resp.headers.get("Content-Length")
        encoded = resp.headers.get("Content-Encoding", "identity") not in ("", "identity")
        yield resp.iter_content(_CHUNK), int(length) if length and not encoded else None


def _unreachable(url: str, exc: BaseException) -> ModelURLError:
    shown = url_for_display(url)
    return ModelURLError(
        f"Could not download Cellpose weights from {shown} ({type(exc).__name__}: "
        f"{redact_url(str(exc), url, shown)}). Check the URL and this computer's network access; a private "
        "s3:// bucket needs AWS credentials. Once a file is cached BFS2 uses it without the network."
    )


def model_url_problem(value: str) -> str | None:
    """Why a model URL cannot load, checked without downloading it; None when it can.

    A malformed URL is refused; one already cached is accepted (its size and sha256 are checked
    when it loads); otherwise the URL must answer. Used by the start-of-stage checks.
    """
    try:
        url, _ = parse_model_url(value)
    except ValueError as exc:  # ModelURLError, or urlsplit refusing the text outright
        return str(exc)
    if cached_model_path(value).is_file():
        return None
    try:
        with _remote_chunks(url):
            pass
    except Exception as exc:  # noqa: BLE001 - every failure to answer is reported the same way
        return str(_unreachable(url, exc))
    return None


def _stamp(path: Path) -> tuple[int, int]:
    # Any rewrite of the file moves its mtime, so (size, mtime) catches a same-size replacement
    # for one stat, where rehashing would cost about a second per GB in every process.
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _record_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.source.json")


def _read_record(target: Path) -> dict[str, Any]:
    try:
        record = json.loads(_record_path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _write_record(target: Path, shown: str, sha: str) -> None:
    size, mtime_ns = _stamp(target)
    record = _record_path(target)
    tmp = record.with_name(f"{record.name}.{uuid.uuid4().hex[:8]}.tmp")
    body = {"url": shown, "size": size, "mtime_ns": mtime_ns, "sha256": sha}
    tmp.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    atomic_replace(tmp, record)


def _reuse(target: Path, shown: str, pinned: str | None) -> None:
    record = _read_record(target)
    sha = record.get("sha256")
    if (record.get("size"), record.get("mtime_ns")) != _stamp(target) or not sha or (pinned and sha != pinned):
        expected = pinned or sha
        sha = _sha256_file(target)
        if expected and sha != expected:
            raise ModelURLError(
                f"The cached copy of {shown} at {target} has sha256 {sha}, not {expected} "
                f"({'the URL pins it' if pinned else 'it had when downloaded'}): it changed on disk or is not the "
                "file the URL pins. Delete it and run again to download the file once more."
            )
        _write_record(target, shown, sha)
    logger.info(f"Using cached Cellpose weights {shown}: {target} (sha256 {sha})")


@contextlib.contextmanager
def _claim(target: Path) -> Iterator[None]:
    """Hold ``<target>.claim``, which one process at a time creates (``O_CREAT | O_EXCL``), until the block ends.

    Its holder keeps it to place one file (a hard link or a rename) and write that file's small
    record. A waiter still blocked after ``_CLAIM_STALE_S`` raises, naming the claim for the user to
    delete; it never removes the claim itself, because two waiters that both judged it abandoned
    would each remove it, the second removing the claim the first had just taken, and both would
    publish. The wait is timed on this computer's clock, never by the claim's mtime, which a shared
    cache may take from another computer's clock.
    """
    claim = target.with_name(f"{target.name}.claim")
    held = False
    waiting_since = time.monotonic()
    try:
        while not held:
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if time.monotonic() - waiting_since >= _CLAIM_STALE_S:
                    raise ModelURLError(
                        f"Waited {_CLAIM_STALE_S:.0f} s for {claim} to go before publishing {target}. Another "
                        "process may be publishing these weights, or may have died while doing so. If no BFS2 "
                        f"process is running, delete {claim} and run again."
                    ) from None
                time.sleep(_CLAIM_POLL_S)
                continue
            held = True
            os.close(fd)
        yield
    finally:
        if held:  # only the process whose O_EXCL create succeeded removes the claim
            claim.unlink(missing_ok=True)


def _publish(part: Path, target: Path, shown: str, sha: str) -> bool:
    """Move a verified download to ``target`` and record it; False when another process published there first.

    Every publisher holds the claim from placing its file until the file is recorded, whichever way
    it places it, so no other publisher can place or record a file there in between. Under the claim
    a hard link refuses an existing target, whoever put it there; a filesystem without hard links
    gets a rename instead, which would replace one, so it renames only onto a target that is still
    absent.
    """
    with _claim(target):
        try:
            os.link(win_safe_path(part), win_safe_path(target))
        except FileExistsError:
            return False
        except OSError:
            if target.exists():
                return False
            atomic_replace(part, target)
        _write_record(target, shown, sha)
    return True


def _download(url: str, pinned: str | None, target: Path) -> None:
    shown = url_for_display(url)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    digest = hashlib.sha256()
    received = 0
    size: int | None = None
    started = time.monotonic()
    try:
        try:
            with _remote_chunks(url) as (chunks, size), open(part, "wb") as dst:
                stated = f"{size / 1e9:.2f} GB" if size else "size not stated"
                logger.info(f"Downloading Cellpose weights {shown} ({stated}) to {target}; later runs reuse it")
                for chunk in chunks:
                    dst.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
        except Exception as exc:  # noqa: BLE001 - re-raised as one actionable error, URL redacted
            raise _unreachable(url, exc) from None
        if size is not None and received != size:
            raise ModelURLError(
                f"The download of {shown} ended after {received} of {size} bytes, so nothing was cached. "
                "Run again to retry; if it keeps stopping early, check the network or the server."
            )
        sha = digest.hexdigest()
        if pinned and sha != pinned:
            raise ModelURLError(
                f"{shown} downloaded with sha256 {sha}, but the URL pins {pinned}, so nothing was cached. The "
                "file at the URL is not the one the setting names (replaced, or still uploading): fix the URL "
                "or its #sha256."
            )
        published = _publish(part, target, shown, sha)
    finally:
        part.unlink(missing_ok=True)
    if not published:
        logger.info(f"Another process cached {shown} at {target} first; using its copy once it is checked")
        _reuse(target, shown, pinned)
        return
    elapsed = time.monotonic() - started
    logger.info(
        f"Downloaded {shown} ({received / 1e9:.2f} GB in {elapsed:.0f} s) to {target} "
        f"(sha256 {sha}{', as pinned' if pinned else ''})"
    )


def fetch_model_url(value: str) -> Path:
    """The local copy of the weights a model URL names, downloading and verifying it on first use.

    The download goes to a temporary name and is moved into place only once complete and
    verified, so a partial download is never used, and never over a copy another process
    published first (that copy is checked against the pin instead).

    Raises:
        ModelURLError: the URL is malformed, cannot be downloaded, does not match its pin, or
            cannot be cached (a filesystem error in the model cache, or a publication claim that
            outlasts the wait for it).
    """
    url, pinned = parse_model_url(value)
    target = cached_model_path(value)
    with _lock:
        try:
            known = _verified.get(value)
            if known is not None and known[0] == target and target.is_file() and _stamp(target) == known[1]:
                return target
            if target.is_file():
                _reuse(target, url_for_display(url), pinned)
            else:
                _download(url, pinned, target)
            _verified[value] = (target, _stamp(target))
        except OSError as exc:  # the network's errors are already ModelURLError; these are the cache's
            raise ModelURLError(
                f"Cannot cache Cellpose weights {url_for_display(url)} at {target}: {exc}. Check that the folder "
                "is writable and has space, or set CELLPOSE_LOCAL_MODELS_PATH to one that is."
            ) from exc
        return target
