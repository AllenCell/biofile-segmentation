"""A loopback HTTP relay that keeps libCZI's curl stream away from TLS on Linux.

pylibCZIrw's Linux wheels (6.1.0, the latest release) link libcurl against a
static OpenSSL 3.2.0 built without thread support: ``CRYPTO_THREAD_write_lock``
only tests a flag, and its "thread-local" storage is one table shared by every
thread. libCZI's curl stream opens a new TLS connection for almost every
subblock it reads (84 connections for 100 frame reads, counted with strace), so
any parallel read of an ``https://`` or ``s3://`` CZI runs TLS handshakes from
several threads at once inside that OpenSSL and corrupts the heap. The reads
die with ``malloc(): unaligned tcache chunk detected`` or a segfault inside
``SSL_CTX_new_ex``, usually within a minute. The Windows wheel uses Schannel,
and the macOS wheel uses the system libcurl, so neither is affected.

Plain HTTP never reaches OpenSSL, so on Linux libCZI reads
``http://127.0.0.1:<port>/<secret>/<source>`` from a relay that fetches the
real location with Python's own, thread-safe OpenSSL and keeps its connections
alive. The relay has to be a separate process: libCZI holds the GIL while it
opens a file over curl, so a server thread in the same process never gets to
answer and the open hangs. It exits when the parent's pipe closes.
"""

from __future__ import annotations

import base64
import http.server
import logging
import os
import secrets
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Upstream response headers libCZI's curl stream may read; hop-by-hop headers stay out.
_PASS_HEADERS = ("Content-Length", "Content-Range", "Content-Type", "Accept-Ranges", "ETag", "Last-Modified")
_CHUNK_BYTES = 1 << 20
_START_TIMEOUT_S = 60.0
_UPSTREAM_TIMEOUT_S = (30, 300)  # connect, read
_UPSTREAM_RETRIES = 5

_BOOTSTRAP = "import sys; sys.path.insert(0, sys.argv[1]); from bfs2.io.czi_http_relay import _serve; _serve()"
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[2])

_lock = threading.Lock()
_relay: _Relay | None = None
_prefixes: set[str] = set()  # the URL prefix of every relay this process started


def relay_needed() -> bool:
    """Whether remote CZI reads must go through the relay: only the Linux wheels bundle the unsafe OpenSSL."""
    return sys.platform.startswith("linux")


def relay_url(source: str) -> str:
    """The loopback URL libCZI should open for ``source`` (``s3://``, ``http://`` or ``https://``).

    Starts the relay process on first use, and again if it has exited or the
    environment its fetches depend on (AWS settings, proxies) has changed since it
    started. The URL carries no credentials: an ``s3://`` source is presigned inside
    the relay, per request, so it is re-signed there when its reuse window ends.
    """
    global _relay
    with _lock:
        if _relay is not None and _relay.alive() and _relay.env != _relay_env():
            _relay.stop()  # it would still sign and fetch with the old settings
        if _relay is None or not _relay.alive():
            _relay = _Relay.start()
            _prefixes.add(_relay.prefix)
        relay = _relay
    encoded = base64.urlsafe_b64encode(source.encode("utf-8")).decode("ascii")
    return relay.prefix + encoded


def is_stale(url: str) -> bool:
    """Whether ``url`` came from a relay that has since exited or been replaced, so it can never be read again."""
    with _lock:
        live = _relay.prefix if _relay is not None and _relay.alive() else None
        return any(url.startswith(prefix) for prefix in _prefixes) and not (live and url.startswith(live))


def _relay_env(environ: Mapping[str, str] | None = None) -> tuple[tuple[str, str], ...]:
    """The part of ``environ`` (default: this process's) a relay signs and fetches with.

    AWS settings, proxies, and the CA bundles requests reads (``REQUESTS_CA_BUNDLE``,
    ``CURL_CA_BUNDLE``), so correcting any of them reaches the next read without restarting BFS2.
    """
    names = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "curl_ca_bundle", "requests_ca_bundle")
    items = (os.environ if environ is None else environ).items()
    return tuple(sorted((k, v) for k, v in items if k.upper().startswith("AWS_") or k.lower() in names))


class _Relay:
    def __init__(self, proc: subprocess.Popen[str], port: int, secret: str, env: tuple[tuple[str, str], ...]) -> None:
        self.proc = proc
        self.port = port
        self.secret = secret
        self.env = env

    @property
    def prefix(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.secret}/"

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        """Close the relay's pipe, which ends it; a reader still on it gets a new URL on its next failed read."""
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    @classmethod
    def start(cls) -> _Relay:
        _bypass_proxy_for_loopback()
        child_env = dict(os.environ)  # one copy: what the child gets is exactly what it is compared against
        secret = secrets.token_urlsafe(24)
        # stderr is the parent's, so the relay's rare upstream errors land in the same console or log.
        proc = subprocess.Popen(
            [sys.executable, "-c", _BOOTSTRAP, _PACKAGE_ROOT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=child_env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        # The secret travels on stdin, not argv, so other users cannot read it from the process list.
        proc.stdin.write(secret + "\n")
        proc.stdin.flush()
        stdout = proc.stdout
        ready: list[str] = []
        reader = threading.Thread(target=lambda: ready.append(stdout.readline()), daemon=True)
        reader.start()
        reader.join(_START_TIMEOUT_S)
        line = ready[0] if ready else ""
        if not line.startswith("PORT "):
            proc.kill()
            proc.wait()
            raise RuntimeError(
                "The local relay that remote CZI reads need on Linux did not start "
                f"(it printed {line.strip()!r} within {_START_TIMEOUT_S:.0f} s); its errors are on stderr above."
            )
        port = int(line.split()[1])
        logger.info(f"[CZI] Remote CZI reads go through a loopback relay (port {port}, pid {proc.pid})")
        return cls(proc, port, secret, _relay_env(child_env))


def _bypass_proxy_for_loopback() -> None:
    """Keep curl from sending the loopback requests to a configured HTTP proxy, which cannot reach them."""
    if not any(os.environ.get(name) for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY")):
        return
    # Both spellings get the union: a client reads whichever it prefers, and one set alone must not
    # replace the other's hosts (curl and Python read the lowercase name first). A lone "*" already
    # bypasses every host, loopback included, but libcurl honours it only as the whole value: it is
    # written back as a bare "*", and an absent spelling is not created beside it, which would narrow it.
    # Windows environment names are case-insensitive: there the two spellings are one variable.
    names = ("NO_PROXY",) if os.name == "nt" else ("no_proxy", "NO_PROXY")
    values = {name: os.environ.get(name) for name in names}
    wildcard = {name for name, value in values.items() if value is not None and value.strip() == "*"}
    hosts: list[str] = []
    for name, value in values.items():
        if value is not None and name not in wildcard:
            hosts += [h.strip() for h in value.split(",") if h.strip() and h.strip() not in hosts]
    if "127.0.0.1" not in hosts:
        hosts.append("127.0.0.1")
    for name, value in values.items():
        if name in wildcard:
            os.environ[name] = "*"
        elif not (value is None and wildcard):
            os.environ[name] = ",".join(hosts)


def _decode_source(path: str, secret: str) -> str | None:
    """The source a relay request path names, or None when its secret is wrong or it is malformed."""
    head, _, encoded = path.lstrip("/").partition("/")
    if head != secret or not encoded:
        return None
    try:
        source = base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8")
    except (ValueError, UnicodeError):
        return None
    return source if source.startswith(("s3://", "http://", "https://")) else None


def _fetch(
    source: str,
    method: str,
    headers: dict[str, str],
    request: Callable[..., Any],
    presign: Callable[[str], str],
    expired: Callable[[str], bool],
    forget: Callable[[str, str], None],
) -> Any:
    """The upstream response for ``source``, re-signing an ``s3://`` source once if S3 says it expired.

    An ``s3://`` source is always fetched with GET: its presigned URL signs GET, and S3 refuses a
    HEAD on it. The relay sends a HEAD's headers without the body.
    """
    is_s3 = source.startswith("s3://")
    upstream_method = "GET" if is_s3 else method
    url = presign(source) if is_s3 else source
    response = request(upstream_method, url, headers=headers, stream=True, timeout=_UPSTREAM_TIMEOUT_S)
    if is_s3 and response.status_code in (400, 403) and expired(url):
        response.close()
        forget(source, url)  # only this signature: a concurrent request may already have replaced it
        response = request(upstream_method, presign(source), headers=headers, stream=True, timeout=_UPSTREAM_TIMEOUT_S)
    return response


def _upstream_session(backoff_s: float = 0.5) -> Any:
    """A session that retries what a kept-alive connection to S3 can hit: a dropped socket, or a 5xx.

    S3 closes idle connections, so a request on one fails with ``ConnectionError`` before any
    response; libCZI's own curl stream never met it because it reconnected for every read. Only
    GET and HEAD are retried, and both are idempotent. A status still failing after the retries
    is returned, not raised, and reaches libCZI as an error.
    """
    import requests
    from requests.adapters import HTTPAdapter, Retry

    retry = Retry(
        total=_UPSTREAM_RETRIES,
        backoff_factor=backoff_s,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _make_server(
    secret: str,
    new_session: Callable[[], Any],
    presign: Callable[[str], str],
    expired: Callable[[str], bool],
    forget: Callable[[str, str], None],
) -> http.server.ThreadingHTTPServer:
    """The relay's loopback server, not yet serving. ``_serve`` runs it in the relay process."""
    local = threading.local()

    def session() -> Any:
        # One session per relay thread: each serves one libCZI connection, so its
        # upstream connection stays alive across that reader's requests.
        if getattr(local, "session", None) is None:
            local.session = new_session()
        return local.session

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler's name
            pass  # request lines carry the source; never log them

        def _empty(self, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _relay(self, method: str) -> None:
            source = _decode_source(self.path, secret)
            if source is None:
                self._empty(404)
                return
            # identity: libCZI's curl never asked for compression, and a decoded body would not match
            # the Content-Length passed through. A body stored encoded is relayed as stored, as curl read it.
            headers = {"Accept-Encoding": "identity"}
            if self.headers.get("Range"):
                headers["Range"] = self.headers["Range"]
            try:
                response = _fetch(source, method, headers, session().request, presign, expired, forget)
            except Exception as exc:  # noqa: BLE001 - any upstream failure is a 502 to libCZI
                sys.stderr.write(f"CZI relay: upstream {method} failed: {type(exc).__name__}\n")
                self._empty(502)
                return
            try:
                if response.status_code >= 400:
                    # libCZI reads an error page as file bytes; an empty body makes it fail instead.
                    sys.stderr.write(f"CZI relay: upstream {method} answered {response.status_code}\n")
                    self._empty(response.status_code)
                    return
                self.send_response(response.status_code)
                # Headers the upstream's Connection header names are hop-local: they stay behind.
                hop_local = {token.strip().lower() for token in response.headers.get("Connection", "").split(",")}
                forwarded = [
                    name for name in _PASS_HEADERS if name in response.headers and name.lower() not in hop_local
                ]
                for name in forwarded:
                    self.send_header(name, response.headers[name])
                # A body without a forwarded length goes chunked: the terminal chunk is withheld when the
                # upstream read fails, so a body cut by an error cannot pass for a whole one. (A
                # close-delimited upstream that just stops early is not detectable from its EOF alone.)
                has_body = method == "GET" and response.status_code not in (204, 304)
                chunked = has_body and "Content-Length" not in forwarded
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if has_body:
                    for chunk in response.raw.stream(_CHUNK_BYTES, decode_content=False):
                        if not chunked:
                            self.wfile.write(chunk)
                        elif chunk:
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    if chunked:
                        self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # libCZI went away mid-body
            except Exception as exc:  # noqa: BLE001 - the status is sent; a short body makes libCZI fail the read
                sys.stderr.write(f"CZI relay: upstream {method} failed mid-body: {type(exc).__name__}\n")
                self.close_connection = True
            finally:
                response.close()

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's name
            self._relay("GET")

        def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's name
            self._relay("HEAD")

    return _Server(("127.0.0.1", 0), Handler)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # the default 5 makes a burst of reader connections wait on SYN retries


def _serve() -> None:  # pragma: no cover - the relay process; tests drive _make_server in-process
    """Relay process entry point: serve loopback requests until the parent closes stdin."""
    from bfs2.io.remote_file_utils import forget_presigned_url, presign_s3_url, presigned_url_expired

    secret = sys.stdin.readline().strip()
    server = _make_server(
        secret,
        _upstream_session,
        presign_s3_url,
        presigned_url_expired,
        lambda source, stale: forget_presigned_url(source, stale=stale),
    )
    threading.Thread(target=server.serve_forever, daemon=True, name="czi-relay").start()
    sys.stdout.write(f"PORT {server.server_address[1]}\n")
    sys.stdout.flush()
    sys.stdin.read()  # returns when the parent exits or closes the pipe
    os._exit(0)
