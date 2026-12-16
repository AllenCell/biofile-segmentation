"""The loopback relay that keeps libCZI's curl stream away from TLS on Linux.

pylibCZIrw's Linux wheels bundle an OpenSSL built without thread support, so parallel
reads of an https/s3 CZI corrupted the heap (``malloc(): unaligned tcache chunk
detected``). See :mod:`bfs2.io.czi_http_relay`.
"""

from __future__ import annotations

import base64
import gzip
import http.server
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import requests

from bfs2.io import czi_http_relay
from bfs2.io import remote_file_utils as rfu

_PAYLOAD = bytes(range(256)) * 64
_GZIPPED = gzip.compress(_PAYLOAD, mtime=0)  # fixed mtime: two compressions must give the same bytes


class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
    """A plain-HTTP stand-in for S3: serves ``/f.bin`` with Range support."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler's name
        pass

    # Requests still to refuse per path: /drop.bin closes the socket unanswered, /busy.bin answers 503.
    refusals: dict[str, int] = {}
    accept_encodings: list[str | None] = []

    def _send(self, include_body: bool) -> None:
        self.accept_encodings.append(self.headers.get("Accept-Encoding"))
        if self.path == "/gzip.bin":  # an object stored gzip-encoded, as S3 serves one
            body = _GZIPPED
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.refusals.get(self.path, 0) > 0:
            self.refusals[self.path] -= 1
            if self.path == "/drop.bin":
                self.close_connection = True  # what a kept-alive connection S3 has closed looks like
                return
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/chunked_cut.bin":  # chunked, then the upstream dies before the terminal chunk
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"%x\r\n%s\r\n" % (1000, _PAYLOAD[:1000]))
            self.close_connection = True
            return
        if self.path == "/nocontent.bin":  # 204: no body, and no length either
            self.send_response(204)
            self.end_headers()
            return
        if self.path == "/hoplength.bin":  # a Content-Length the upstream marks hop-local, then closes
            self.send_response(200)
            self.send_header("Content-Length", str(len(_PAYLOAD)))
            self.send_header("Connection", "Content-Length")
            self.end_headers()
            self.wfile.write(_PAYLOAD)
            return
        if self.path == "/hoplocal.bin":  # an ETag the upstream marks connection-specific
            self.send_response(200)
            self.send_header("Content-Length", str(len(_PAYLOAD)))
            self.send_header("ETag", '"local"')
            self.send_header("Last-Modified", "Wed, 18 Nov 2026 00:00:00 GMT")
            self.send_header("Connection", "ETag")
            self.end_headers()
            self.wfile.write(_PAYLOAD)
            return
        if self.path == "/nolength.bin":  # no Content-Length: the body ends when the connection does
            self.send_response(200)
            self.end_headers()
            self.wfile.write(_PAYLOAD)
            self.close_connection = True
            return
        if self.path == "/short.bin":  # promises the whole payload, sends half, hangs up
            self.send_response(200)
            self.send_header("Content-Length", str(len(_PAYLOAD)))
            self.end_headers()
            self.wfile.write(_PAYLOAD[: len(_PAYLOAD) // 2])
            self.close_connection = True
            return
        if self.path not in ("/f.bin", "/drop.bin", "/busy.bin"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = _PAYLOAD
        status = 200
        span = self.headers.get("Range")
        if span:
            first, _, last = span.removeprefix("bytes=").partition("-")
            start, end = int(first), min(int(last) if last else len(data) - 1, len(data) - 1)
            data = data[start : end + 1]
            status = 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(_PAYLOAD)}")
        self.end_headers()
        if include_body:
            self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self._send(True)

    def do_HEAD(self):  # noqa: N802
        self._send(False)


@pytest.fixture
def upstream():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


# The same server as _UpstreamHandler, for a test whose reader is libCZI: libCZI holds the GIL
# while it opens a file, so a server thread in the test process could never answer it.
_UPSTREAM_PROCESS = """
import http.server, sys
body = open(sys.argv[1], "rb").read()
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass
    def do_GET(self, include_body=True):
        data, status, span = body, 200, self.headers.get("Range")
        if span:
            first, _, last = span.removeprefix("bytes=").partition("-")
            start, end = int(first), min(int(last) if last else len(body) - 1, len(body) - 1)
            data, status = body[start : end + 1], 206
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.end_headers()
        if include_body:
            self.wfile.write(data)
    def do_HEAD(self):
        self.do_GET(include_body=False)
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print(server.server_address[1], flush=True)
server.serve_forever()
"""


@pytest.fixture
def upstream_process():
    procs: list[subprocess.Popen] = []

    def serve(path) -> str:
        proc = subprocess.Popen([sys.executable, "-c", _UPSTREAM_PROCESS, str(path)], stdout=subprocess.PIPE, text=True)
        procs.append(proc)
        stdout = proc.stdout
        assert stdout is not None
        port: list[str] = []
        reader = threading.Thread(target=lambda: port.append(stdout.readline()), daemon=True)
        reader.start()
        reader.join(60)  # never wait unbounded for a child to report (CI runners have hung on that)
        assert port and port[0].strip().isdigit(), f"upstream server did not start: {port}"
        return f"http://127.0.0.1:{int(port[0])}"

    yield serve
    for proc in procs:
        proc.kill()
        proc.wait()


@pytest.fixture(autouse=True)
def _no_proxy_env(monkeypatch):
    """Starting a relay writes no_proxy when a proxy is set; keep that out of the developer's env and later tests."""
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    # Register both spellings with monkeypatch, present or not, so whatever a relay start writes is undone.
    for name in ("no_proxy", "NO_PROXY"):
        original = os.environ.get(name)
        monkeypatch.setenv(name, original or "")
        if original is None:
            monkeypatch.delenv(name)


@pytest.fixture
def fresh_relay(monkeypatch):
    """No relay running when the test starts, and every relay it starts is stopped when it ends."""
    monkeypatch.setattr(czi_http_relay, "_relay", None)
    started: list[czi_http_relay._Relay] = []
    real_start = czi_http_relay._Relay.start

    def start() -> czi_http_relay._Relay:
        started.append(real_start())
        return started[-1]

    monkeypatch.setattr(czi_http_relay._Relay, "start", staticmethod(start))
    yield
    for relay in started:
        if relay.alive():
            relay.proc.kill()
            relay.proc.wait()


@pytest.fixture
def local_session():
    session = requests.Session()
    session.trust_env = False  # a developer's proxy settings must not route the loopback requests
    yield session
    session.close()


@pytest.fixture
def relay(upstream):
    """The relay's server run in-process, so its handler is covered and its retries need no backoff.

    ``s3://bucket/<name>`` presigns to the upstream's ``/<name>``. Returns the URL builder; its
    ``connections`` lists the client connections the relay accepted, so a test can tell a reused
    keep-alive connection from a fresh one.
    """

    def session():
        upstream_session = czi_http_relay._upstream_session(backoff_s=0)
        upstream_session.trust_env = False  # a developer's proxy must not take the fixture's upstream requests
        return upstream_session

    server = czi_http_relay._make_server(
        "s3cret",
        session,
        lambda source: f"{upstream}/{source.removeprefix('s3://bucket/')}",
        lambda _url: False,
        lambda _source, _stale: None,
    )
    accept = server.get_request
    connections: list[object] = []

    def counted_accept():
        request = accept()
        connections.append(request[1])
        return request

    server.get_request = counted_accept  # type: ignore[method-assign]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def url_for(source: str) -> str:
        encoded = base64.urlsafe_b64encode(source.encode()).decode()
        return f"http://127.0.0.1:{server.server_address[1]}/s3cret/{encoded}"

    url_for.connections = connections  # type: ignore[attr-defined]
    yield url_for
    server.shutdown()
    server.server_close()


@pytest.mark.unit
@pytest.mark.czi_relay
@pytest.mark.parametrize("path", ["s3://bucket/plate.czi", "https://host/plate.czi?sig=1", "http://host/plate.czi"])
def test_linux_never_hands_libczi_a_tls_url(monkeypatch, fresh_relay, path):
    """libCZI's Linux OpenSSL has no locks: every remote CZI must reach it as loopback HTTP."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: "https://bucket.s3.amazonaws.com/plate.czi?X-Amz-Signature=x")

    url = rfu.czi_stream_url(path)

    assert url.startswith("http://127.0.0.1:"), url
    assert "X-Amz-Signature" not in url  # the relay presigns; the URL libCZI holds carries no credentials


@pytest.mark.unit
@pytest.mark.czi_relay
@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_keep_the_direct_url(monkeypatch, platform):
    """Their wheels use Schannel and the system libcurl, both thread-safe."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(rfu, "presign_s3_url", lambda _u: "https://signed")

    assert rfu.czi_stream_url("s3://bucket/plate.czi") == "https://signed"
    assert rfu.czi_stream_url("https://host/a.czi") == "https://host/a.czi"
    assert rfu.czi_stream_url("/data/a.czi") == "/data/a.czi"


@pytest.mark.integration
def test_relay_serves_ranges_heads_and_whole_bodies(relay, upstream, local_session):
    url = relay(f"{upstream}/f.bin")

    part = local_session.get(url, headers={"Range": "bytes=10-19"}, timeout=30)
    assert part.status_code == 206
    assert part.content == _PAYLOAD[10:20]
    assert part.headers["Content-Range"] == f"bytes 10-19/{len(_PAYLOAD)}"

    whole = local_session.get(url, timeout=30)  # the same keep-alive connection
    assert whole.status_code == 200 and whole.content == _PAYLOAD

    head = local_session.head(url, timeout=30)
    assert head.status_code == 200
    assert int(head.headers["Content-Length"]) == len(_PAYLOAD)


@pytest.mark.integration
def test_relay_relays_a_body_without_a_length_to_the_end(relay, upstream, local_session):
    """Chunked framing: its terminal chunk is what tells a complete body from a cut one."""
    response = local_session.get(relay(f"{upstream}/nolength.bin"), timeout=30)

    assert response.status_code == 200 and response.content == _PAYLOAD
    assert response.headers.get("Transfer-Encoding") == "chunked"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("path", "status", "body"),
    [("/nocontent.bin", 204, b""), ("/hoplength.bin", 200, _PAYLOAD)],
    ids=["no-content", "hop-local-length"],  # a 16 KB payload in the id overflows Windows' env var limit
)
def test_relay_framing_follows_what_it_forwards(relay, upstream, local_session, path, status, body):
    """No framing for a 204; a length it drops means chunks. Either way the next request reads cleanly."""
    response = local_session.get(relay(f"{upstream}{path}"), timeout=30)
    after = local_session.get(relay(f"{upstream}/f.bin"), timeout=30)  # the same connection, still in step

    assert (response.status_code, response.content) == (status, body)
    if status == 204:
        assert "Transfer-Encoding" not in response.headers and "Content-Length" not in response.headers
    else:
        assert "Content-Length" not in response.headers and response.headers["Transfer-Encoding"] == "chunked"
    assert after.content == _PAYLOAD
    assert len(relay.connections) == 1  # the follow-up really ran on the first connection


@pytest.mark.integration
def test_relay_keeps_a_cut_chunked_body_detectable(relay, upstream, local_session):
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        local_session.get(relay(f"{upstream}/chunked_cut.bin"), timeout=30)


@pytest.mark.integration
def test_relay_drops_headers_the_upstream_marks_hop_local(relay, upstream, local_session):
    response = local_session.get(relay(f"{upstream}/hoplocal.bin"), timeout=30)

    assert response.content == _PAYLOAD
    assert "ETag" not in response.headers
    assert response.headers["Last-Modified"] == "Wed, 18 Nov 2026 00:00:00 GMT"


@pytest.mark.integration
def test_relay_presigns_an_s3_source(relay, local_session):
    response = local_session.get(relay("s3://bucket/f.bin"), headers={"Range": "bytes=0-3"}, timeout=30)

    assert response.status_code == 206 and response.content == _PAYLOAD[:4]


@pytest.mark.integration
def test_relay_turns_upstream_failures_into_empty_errors(relay, upstream, local_session):
    """libCZI reads an error page as file bytes, so the relay sends the status with no body."""
    missing = local_session.get(relay(f"{upstream}/missing.bin"), timeout=30)
    assert missing.status_code == 404 and missing.content == b""

    closed = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    dead = f"http://127.0.0.1:{closed.server_address[1]}/f.bin"
    closed.server_close()  # nothing listens there now
    unreachable = local_session.get(relay(dead), timeout=60)
    assert unreachable.status_code == 502 and unreachable.content == b""


@pytest.mark.integration
def test_relay_hangs_up_when_the_upstream_dies_mid_body(relay, upstream, local_session):
    """The status is already sent, so the only way to tell libCZI is a body shorter than promised."""
    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        local_session.get(relay(f"{upstream}/short.bin"), timeout=30)


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/drop.bin", "/busy.bin"])
def test_relay_retries_a_dropped_connection_and_a_busy_upstream(monkeypatch, relay, upstream, local_session, path):
    """S3 drops idle kept-alive connections and answers SlowDown 503s; a read must survive both."""
    monkeypatch.setitem(_UpstreamHandler.refusals, path, 2)

    response = local_session.get(relay(f"{upstream}{path}"), timeout=60)

    assert response.status_code == 200 and response.content == _PAYLOAD
    assert _UpstreamHandler.refusals[path] == 0


@pytest.mark.integration
def test_relay_passes_an_encoded_body_through_as_stored(monkeypatch, relay, upstream, local_session):
    """Decoding would send more bytes than the Content-Length it passed on and desync the kept-alive connection."""
    monkeypatch.setattr(_UpstreamHandler, "accept_encodings", [])
    url = relay(f"{upstream}/gzip.bin")

    stored = local_session.get(url, timeout=30)
    after = local_session.get(relay(f"{upstream}/f.bin"), timeout=30)  # the same connection, still in step

    assert stored.content == _GZIPPED
    assert after.content == _PAYLOAD
    assert len(relay.connections) == 1
    assert _UpstreamHandler.accept_encodings[0] == "identity"


@pytest.mark.unit
@pytest.mark.czi_relay
def test_linux_s3_path_errors_stay_actionable(monkeypatch):
    """The relay presigns per request, so a bad s3:// path must still fail in the caller with its own message."""
    monkeypatch.setattr(sys, "platform", "linux")

    with pytest.raises(ValueError, match="s3://"):
        rfu.czi_stream_url("s3://bucket-only")


@pytest.mark.integration
def test_a_url_from_a_relay_that_exited_is_stale(fresh_relay, upstream):
    old = czi_http_relay.relay_url(f"{upstream}/f.bin")
    assert not czi_http_relay.is_stale(old)
    assert czi_http_relay._relay is not None
    czi_http_relay._relay.proc.kill()
    czi_http_relay._relay.proc.wait()

    assert czi_http_relay.is_stale(old)
    new = czi_http_relay.relay_url(f"{upstream}/f.bin")
    assert czi_http_relay.is_stale(old) and not czi_http_relay.is_stale(new)
    assert not czi_http_relay.is_stale("http://127.0.0.1:8000/someone-elses.czi")


@pytest.mark.integration
def test_relay_refuses_a_request_without_its_secret(relay, upstream, local_session):
    forged = relay(f"{upstream}/f.bin").replace("/s3cret/", "/not-the-secret/")

    assert local_session.get(forged, timeout=30).status_code == 404


@pytest.mark.integration
def test_relay_exits_when_the_parent_closes_its_pipe(fresh_relay):
    relay = czi_http_relay._Relay.start()
    assert relay.alive()
    assert relay.proc.stdin is not None
    relay.proc.stdin.close()
    assert relay.proc.wait(timeout=30) == 0


@pytest.mark.integration
def test_a_dead_relay_is_restarted_on_the_next_url(fresh_relay, upstream, local_session):
    source = f"{upstream}/f.bin"
    czi_http_relay.relay_url(source)
    first = czi_http_relay._relay
    assert first is not None
    first.proc.kill()
    first.proc.wait()

    url = czi_http_relay.relay_url(source)

    assert czi_http_relay._relay is not first and czi_http_relay._relay.alive()
    assert local_session.get(url, timeout=30).content == _PAYLOAD


@pytest.mark.unit
def test_a_relay_that_does_not_start_is_an_error(monkeypatch):
    monkeypatch.setattr(czi_http_relay, "_BOOTSTRAP", "print('no port here')")

    with pytest.raises(RuntimeError, match="no port here"):
        czi_http_relay._Relay.start()


@pytest.mark.unit
@pytest.mark.parametrize("source", ["/etc/passwd", "file:///etc/passwd", "gs://bucket/a.czi"])
def test_relay_only_fetches_remote_sources(source):
    encoded = base64.urlsafe_b64encode(source.encode()).decode()

    assert czi_http_relay._decode_source(f"/s3cret/{encoded}", "s3cret") is None


@pytest.mark.unit
def test_decode_source_needs_the_secret_and_valid_base64():
    encoded = base64.urlsafe_b64encode(b"https://host/a.czi").decode()

    assert czi_http_relay._decode_source(f"/s3cret/{encoded}", "s3cret") == "https://host/a.czi"
    assert czi_http_relay._decode_source(f"/other/{encoded}", "s3cret") is None
    assert czi_http_relay._decode_source("/s3cret/abc", "s3cret") is None  # bad padding
    assert czi_http_relay._decode_source("/s3cret/_w==", "s3cret") is None  # not UTF-8
    assert czi_http_relay._decode_source("/s3cret/", "s3cret") is None


class _Response:
    def __init__(self, status: int) -> None:
        self.status_code = status
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _fetch_with(responses, *, expired=False, method="GET"):
    calls: dict[str, list] = {"request": [], "forget": []}
    signed = iter(["https://s3/one?X-Amz-Signature=1", "https://s3/two?X-Amz-Signature=2"])

    def request(method, url, **kwargs):
        calls["request"].append((method, url, kwargs["headers"]))
        return responses.pop(0)

    result = czi_http_relay._fetch(
        "s3://bucket/plate.czi",
        method,
        {"Range": "bytes=0-9"},
        request,
        lambda _source: next(signed),
        lambda _url: expired,
        lambda source, stale: calls["forget"].append((source, stale)),
    )
    return result, calls


@pytest.mark.unit
def test_fetch_presigns_an_s3_source_and_forwards_the_range():
    ok = _Response(206)
    result, calls = _fetch_with([ok])

    assert result is ok
    assert calls["request"] == [("GET", "https://s3/one?X-Amz-Signature=1", {"Range": "bytes=0-9"})]


@pytest.mark.unit
def test_fetch_resigns_once_when_s3_says_the_signature_expired():
    stale, fresh = _Response(403), _Response(206)
    result, calls = _fetch_with([stale, fresh], expired=True)

    assert result is fresh and stale.closed
    assert calls["forget"] == [("s3://bucket/plate.czi", "https://s3/one?X-Amz-Signature=1")]  # only the rejected one
    assert [url for _m, url, _h in calls["request"]] == [
        "https://s3/one?X-Amz-Signature=1",
        "https://s3/two?X-Amz-Signature=2",
    ]


@pytest.mark.unit
def test_fetch_heads_an_s3_source_with_the_get_it_was_signed_for():
    """S3 signs the method: a HEAD on a presigned GET URL is refused for a private object."""
    ok = _Response(200)
    result, calls = _fetch_with([ok], method="HEAD")

    assert result is ok
    assert [m for m, _url, _h in calls["request"]] == ["GET"]


@pytest.mark.unit
def test_forget_presigned_url_keeps_a_signature_that_already_replaced_the_rejected_one(monkeypatch):
    monkeypatch.setattr(rfu, "_presigned_urls", {"s3://b/k": ("https://new", 1e18)})

    rfu.forget_presigned_url("s3://b/k", stale="https://old")
    assert rfu._presigned_urls == {"s3://b/k": ("https://new", 1e18)}

    rfu.forget_presigned_url("s3://b/k", stale="https://new")
    assert rfu._presigned_urls == {}

    rfu._presigned_urls["s3://b/k"] = ("https://any", 1e18)
    rfu.forget_presigned_url("s3://b/k")  # without stale: always
    assert rfu._presigned_urls == {}


@pytest.mark.integration
def test_a_relay_is_replaced_when_the_aws_settings_change(monkeypatch, fresh_relay, upstream):
    """The relay signs with the environment it inherited; credentials set later must not be ignored."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    old_url = czi_http_relay.relay_url(f"{upstream}/f.bin")
    old = czi_http_relay._relay
    assert old is not None

    monkeypatch.setenv("AWS_PROFILE", "lab")
    new_url = czi_http_relay.relay_url(f"{upstream}/f.bin")

    assert czi_http_relay._relay is not old and not old.alive()
    assert ("AWS_PROFILE", "lab") in czi_http_relay._relay.env
    assert czi_http_relay.is_stale(old_url) and not czi_http_relay.is_stale(new_url)


@pytest.mark.unit
def test_fetch_does_not_retry_a_refusal_that_is_not_an_expiry():
    denied = _Response(403)
    result, calls = _fetch_with([denied], expired=False)

    assert result is denied and not denied.closed
    assert calls["forget"] == [] and len(calls["request"]) == 1


@pytest.mark.unit
def test_fetch_passes_an_https_source_through_unprobed():
    denied = _Response(403)
    seen = []

    result = czi_http_relay._fetch(
        "https://host/a.czi",
        "HEAD",
        {},
        lambda method, url, **_k: seen.append((method, url)) or denied,
        lambda _s: pytest.fail("an https source is not presigned"),
        lambda _u: pytest.fail("an https source is not probed for expiry"),
        lambda _s, _stale: pytest.fail("nothing to forget"),
    )

    assert result is denied and seen == [("HEAD", "https://host/a.czi")]


@pytest.mark.unit
@pytest.mark.parametrize("set_as", ["no_proxy", "NO_PROXY"])
def test_loopback_bypasses_a_configured_proxy_without_dropping_other_hosts(monkeypatch, set_as):
    """Python reads no_proxy before NO_PROXY, so writing 127.0.0.1 alone into one would hide the other's hosts."""
    monkeypatch.setenv("http_proxy", "http://proxy.corp:3128")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(set_as, "corp.local, minio.corp.local")

    czi_http_relay._bypass_proxy_for_loopback()

    assert os.environ["no_proxy"] == os.environ["NO_PROXY"] == "corp.local,minio.corp.local,127.0.0.1"
    assert requests.utils.should_bypass_proxies("http://minio.corp.local/b/k.czi", no_proxy=None)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows env names are case-insensitive: one variable")
@pytest.mark.unit
def test_a_lone_wildcard_no_proxy_is_left_whole(monkeypatch):
    """libcurl honours "*" only as the whole value; "*,127.0.0.1" would send every host to the proxy."""
    monkeypatch.setenv("all_proxy", "http://proxy.corp:3128")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "corp.local")

    czi_http_relay._bypass_proxy_for_loopback()

    assert os.environ["NO_PROXY"] == "*"
    assert os.environ["no_proxy"] == "corp.local,127.0.0.1"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows env names are case-insensitive: one variable")
@pytest.mark.unit
def test_a_lone_wildcard_is_not_narrowed_by_creating_the_other_spelling(monkeypatch):
    """curl and Python read no_proxy first: creating it as 127.0.0.1 would override NO_PROXY=*."""
    monkeypatch.setenv("all_proxy", "http://proxy.corp:3128")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.delenv("no_proxy", raising=False)

    czi_http_relay._bypass_proxy_for_loopback()

    assert os.environ["NO_PROXY"] == "*" and "no_proxy" not in os.environ


@pytest.mark.skipif(sys.platform == "win32", reason="Windows env names are case-insensitive: one variable")
@pytest.mark.unit
def test_a_padded_wildcard_is_written_as_the_bare_star_curl_needs(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://proxy.corp:3128")
    monkeypatch.setenv("no_proxy", " * ")
    monkeypatch.delenv("NO_PROXY", raising=False)

    czi_http_relay._bypass_proxy_for_loopback()

    assert os.environ["no_proxy"] == "*" and "NO_PROXY" not in os.environ


@pytest.mark.unit
@pytest.mark.parametrize("name", ["AWS_PROFILE", "HTTPS_PROXY", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_the_relay_environment_covers_what_its_fetches_read(name):
    assert czi_http_relay._relay_env({name: "x", "HOME": "/home/u"}) == ((name, "x"),)


@pytest.mark.unit
def test_no_proxy_is_left_alone_without_a_proxy(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)

    czi_http_relay._bypass_proxy_for_loopback()

    assert "no_proxy" not in os.environ and "NO_PROXY" not in os.environ


@pytest.mark.unit
@pytest.mark.czi_relay
@pytest.mark.parametrize(("platform", "needed"), [("linux", True), ("win32", False), ("darwin", False)])
def test_relay_needed_only_on_linux(monkeypatch, platform, needed):
    monkeypatch.setattr(sys, "platform", platform)

    assert czi_http_relay.relay_needed() is needed


@pytest.fixture
def real_czi_reader():
    """``bfs2.io.czi_reader`` imported afresh against the real libCZI; both of its bindings are put back after.

    Other test files import it against a fake ``_pylibCZIrw``, and that copy can outlive them in
    ``sys.modules`` and as the ``bfs2.io`` attribute.
    """
    pytest.importorskip("pylibCZIrw.czi", reason="pylibczirw writes and reads the CZI")
    import bfs2.io

    missing = object()
    bindings = ((sys.modules, "bfs2.io.czi_reader"), (vars(bfs2.io), "czi_reader"))
    saved = [mapping.pop(key, missing) for mapping, key in bindings]
    try:
        import bfs2.io.czi_reader as czi_reader

        yield czi_reader
    finally:
        for (mapping, key), value in zip(bindings, saved, strict=True):
            if value is missing:
                mapping.pop(key, None)
            else:
                mapping[key] = value


def _served_czi(monkeypatch, tmp_path, upstream_process, czi_reader):
    """A real CZI served over HTTP from a subprocess, read through ``czi_reader`` (``real_czi_reader``)."""
    import pylibCZIrw.czi as pyczi

    path = tmp_path / "served.czi"
    expected = np.random.default_rng(0).integers(0, 60000, (2, 6, 24, 40), dtype=np.uint16)
    with pyczi.create_czi(str(path)) as writer:
        for c in range(2):
            for z in range(6):
                writer.write(data=expected[c, z][..., None], plane={"T": 0, "C": c, "Z": z})
        writer.write_metadata(scale_x=0.5e-6, scale_y=0.5e-6, scale_z=2e-6)
    monkeypatch.setattr(czi_http_relay, "relay_needed", lambda: True)
    monkeypatch.setattr(czi_reader, "_remote_reader_pool", {})
    czi_reader.clear_czi_metadata_cache()
    return czi_reader, f"{upstream_process(path)}/served.czi", expected


@pytest.mark.integration
def test_czireader_reads_a_served_czi_through_the_relay_in_parallel(
    monkeypatch, fresh_relay, real_czi_reader, tmp_path, upstream_process
):
    """Real libCZI curl stream -> relay process -> HTTP server, with several reader threads."""
    czi_reader, url, expected = _served_czi(monkeypatch, tmp_path, upstream_process, real_czi_reader)

    with czi_reader.CZIReader(url) as reader:
        assert czi_http_relay._relay is not None
        assert reader._stream_url == czi_http_relay._relay.prefix + base64.urlsafe_b64encode(url.encode()).decode()
        stacks = reader.read_zstack_multichannel(t=0, channels=[0, 1], max_workers=4)

    np.testing.assert_array_equal(stacks[0], expected[0])
    np.testing.assert_array_equal(stacks[1], expected[1])


def _sigpipe_ignored_by_the_os() -> bool:
    """The kernel's view, which is what decides whether a write to a closed socket kills the process."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("SigIgn:"):
            return bool(int(line.split()[1], 16) & (1 << (signal.SIGPIPE - 1)))
    raise AssertionError("no SigIgn line in /proc/self/status")


_reads_proc = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the signal mask from /proc")


@pytest.mark.integration
@_reads_proc
def test_reading_a_remote_czi_leaves_sigpipe_ignored(
    monkeypatch, fresh_relay, real_czi_reader, tmp_path, upstream_process
):
    """libCZI's curl stream sets SIGPIPE to "terminate" on every open and read; BFS2 must put it back.

    Left alone, the next write to a socket whose reader has gone kills the process with no traceback.
    """
    czi_reader, url, _ = _served_czi(monkeypatch, tmp_path, upstream_process, real_czi_reader)
    assert _sigpipe_ignored_by_the_os()

    with czi_reader.CZIReader(url) as reader:
        assert _sigpipe_ignored_by_the_os(), "after the open and the metadata read"
        reader.read_zstack_multichannel(t=0, channels=[0, 1], max_workers=4)
        assert _sigpipe_ignored_by_the_os(), "after a parallel read"
        reader.get_xml_metadata()
        assert _sigpipe_ignored_by_the_os(), "after the metadata document"


@pytest.mark.unit
@_reads_proc
def test_ignore_sigpipe_again_restores_only_what_python_expects(monkeypatch, real_czi_reader):
    libc = real_czi_reader._libc()
    try:
        libc.signal(signal.SIGPIPE, int(signal.SIG_DFL))
        assert not _sigpipe_ignored_by_the_os()

        with monkeypatch.context() as chose_default:  # a program that asked for the default action keeps it
            chose_default.setattr(signal, "getsignal", lambda _signum: signal.SIG_DFL)
            real_czi_reader._ignore_sigpipe_again()
        assert not _sigpipe_ignored_by_the_os()

        real_czi_reader._ignore_sigpipe_again()
        assert _sigpipe_ignored_by_the_os()
    finally:
        libc.signal(signal.SIGPIPE, int(signal.SIG_IGN))


@pytest.mark.integration
def test_czireader_survives_its_relay_exiting(monkeypatch, fresh_relay, real_czi_reader, tmp_path, upstream_process):
    """A long-lived reader (the viewer, a conversion) must restart the relay, not fail every later read."""
    czi_reader, url, expected = _served_czi(monkeypatch, tmp_path, upstream_process, real_czi_reader)

    with czi_reader.CZIReader(url) as reader:
        np.testing.assert_array_equal(reader.read_zstack(t=0, c=0, max_workers=2), expected[0])
        first = czi_http_relay._relay
        assert first is not None
        first.proc.kill()
        first.proc.wait()

        np.testing.assert_array_equal(reader.read_zstack(t=0, c=1, max_workers=2), expected[1])

    assert czi_http_relay._relay is not first and czi_http_relay._relay.alive()


@pytest.mark.integration
def test_czireader_opens_on_a_new_relay_when_its_first_url_is_already_stale(
    monkeypatch, fresh_relay, real_czi_reader, tmp_path, upstream_process
):
    """Another open can replace the relay between the constructor resolving its URL and opening it."""
    czi_reader, url, expected = _served_czi(monkeypatch, tmp_path, upstream_process, real_czi_reader)
    resolve = czi_reader.czi_stream_url
    first_urls: list[str] = []

    def resolve_then_replace(path: str) -> str:
        stream_url = resolve(path)
        if not first_urls:  # another open, under changed AWS settings, replaces the relay this URL is on
            first_urls.append(stream_url)
            monkeypatch.setenv("AWS_PROFILE", "lab")
            czi_http_relay.relay_url(url)
        return stream_url

    monkeypatch.setattr(czi_reader, "czi_stream_url", resolve_then_replace)

    with czi_reader.CZIReader(url) as reader:
        assert czi_http_relay.is_stale(first_urls[0])
        assert reader._stream_url != first_urls[0]
        np.testing.assert_array_equal(reader.read_zstack(t=0, c=0, max_workers=2), expected[0])
