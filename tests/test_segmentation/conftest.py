"""Fixtures for Cellpose weights named by URL: a local server standing in for S3/https, and an empty cache."""

from __future__ import annotations

import functools
import hashlib
import http.server
import socket
import threading

import pytest

FAKE_WEIGHTS = bytes(range(256)) * 4096  # 1 MiB, not a multiple of the 16 MiB read size
FAKE_WEIGHTS_SHA256 = hashlib.sha256(FAKE_WEIGHTS).hexdigest()


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    """An empty Cellpose model cache (the folder URL weights land in) and no proxy in the way."""
    root = tmp_path / "cellpose_models"
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(root))
    for proxy in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(proxy, raising=False)
    return root / "bfs2_url_models"


class _Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - the base class's signature
        pass

    def do_GET(self):
        self.server.gets.append(self.path)  # type: ignore[attr-defined]
        self.server.auth.append(self.headers.get("Authorization"))  # type: ignore[attr-defined]
        if self.path.startswith("/short/"):
            # Promises 1000 bytes, sends 400, and closes: a connection dropped mid-download.
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 400)
            self.close_connection = True
            return
        super().do_GET()


class _Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # a probe that hangs up after the headers is expected, not an error


@pytest.fixture
def weights_server(tmp_path):
    """Serves ``models/H2B_3D_compare_cpdino`` (:data:`FAKE_WEIGHTS`) on 127.0.0.1; ``.gets`` records each GET
    and ``.auth`` its Authorization header.

    ``.url`` is that file's URL pinned with its sha256, ``.base`` the server root.
    """
    root = tmp_path / "www"
    (root / "models").mkdir(parents=True)
    (root / "models" / "H2B_3D_compare_cpdino").write_bytes(FAKE_WEIGHTS)
    httpd = _Server(("127.0.0.1", 0), functools.partial(_Handler, directory=str(root)))
    httpd.gets, httpd.auth = [], []  # type: ignore[attr-defined]
    httpd.weights, httpd.sha = FAKE_WEIGHTS, FAKE_WEIGHTS_SHA256  # type: ignore[attr-defined]
    httpd.base = f"http://127.0.0.1:{httpd.server_address[1]}"  # type: ignore[attr-defined]
    httpd.url = f"{httpd.base}/models/H2B_3D_compare_cpdino#sha256={FAKE_WEIGHTS_SHA256}"  # type: ignore[attr-defined]
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def unreachable_url():
    """A URL on a local port nothing listens on: refused at once, no network involved."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/models/w.pt"
