"""C11 — `bfs service` must bind loopback by default.

The REST service has no authentication, authorization or rate limiting, and its
endpoints run pipeline stages against host paths. Defaulting to ``0.0.0.0``
published all of that to the local network.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from bfs2.cli import BFS2CLI, _is_loopback_host

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_uvicorn(monkeypatch):
    """Stub uvicorn and capture the kwargs `service()` passes to `run`."""
    calls = []
    module = SimpleNamespace(run=lambda app, **kwargs: calls.append((app, kwargs)))
    monkeypatch.setitem(sys.modules, "uvicorn", module)
    return calls


# --------------------------------------------------------------------------
# _is_loopback_host
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.5.6.7", True),
        ("localhost", True),
        ("LocalHost", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.10", False),
        ("10.0.0.4", False),
        ("bfs.example.com", False),
        ("", False),
        ("   ", False),
        ("not an address", False),
    ],
)
def test_is_loopback_host(host, expected):
    """Test that only genuinely machine-local binds are treated as loopback."""
    assert _is_loopback_host(host) is expected


# --------------------------------------------------------------------------
# service()
# --------------------------------------------------------------------------


def test_service_defaults_to_loopback(fake_uvicorn, capsys):
    """Test that calling `bfs service` with no host binds 127.0.0.1."""
    BFS2CLI().service()

    _app, kwargs = fake_uvicorn[0]
    assert kwargs["host"] == "127.0.0.1"
    assert "WARNING" not in capsys.readouterr().out


def test_service_warns_when_binding_all_interfaces(fake_uvicorn, capsys):
    """Test that an explicit wildcard bind still works but is called out."""
    BFS2CLI().service(host="0.0.0.0")

    _app, kwargs = fake_uvicorn[0]
    assert kwargs["host"] == "0.0.0.0"
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "no authentication" in out


def test_the_warning_says_a_reverse_proxy_alone_is_not_the_remedy(fake_uvicorn, capsys):
    """Test that the guidance is network access control, not just "put a proxy on it".

    A proxy that terminates auth does not stop a client on the reachable network
    from connecting to the Uvicorn port directly and bypassing it, so the warning
    must ask for firewall / security-group rules restricting the port.
    """
    BFS2CLI().service(host="0.0.0.0")

    out = capsys.readouterr().out
    assert "does not block direct connections" in out
    assert "firewall or security-group rules" in out


def test_service_does_not_warn_for_an_explicit_loopback_bind(fake_uvicorn, capsys):
    """Test that the warning keys on reachability, not on passing --host."""
    BFS2CLI().service(host="localhost")

    assert "WARNING" not in capsys.readouterr().out


def test_service_warns_for_a_routable_address(fake_uvicorn, capsys):
    """Test that a LAN address warns too, not just the 0.0.0.0 wildcard."""
    BFS2CLI().service(host="192.168.1.10")

    assert "WARNING" in capsys.readouterr().out


def test_service_forwards_port_reload_and_workers(fake_uvicorn):
    """Test that the other options still reach uvicorn unchanged."""
    BFS2CLI().service(host="127.0.0.1", port=9001, reload=False, workers=3)

    _app, kwargs = fake_uvicorn[0]
    assert (kwargs["port"], kwargs["reload"], kwargs["workers"]) == (9001, False, 3)


def test_service_reload_forces_single_worker(fake_uvicorn):
    """Test the pre-existing reload/workers interaction is preserved."""
    BFS2CLI().service(reload=True, workers=8)

    _app, kwargs = fake_uvicorn[0]
    assert kwargs["workers"] == 1
