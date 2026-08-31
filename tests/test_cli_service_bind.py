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


def test_service_refuses_to_bind_all_interfaces_without_a_key(fake_uvicorn, capsys, monkeypatch):
    """Test that a wildcard bind is REFUSED, not merely warned about.

    This started as a warn-and-continue test. #605 added real authentication, so
    the binary question is now whether an unauthenticated public bind can happen
    at all -- and a warning cannot stop one. The bind is refused unless
    BFS_API_KEY is set.
    """
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        BFS2CLI().service(host="0.0.0.0")

    assert exc.value.code == 1
    assert not fake_uvicorn, "uvicorn must not start on a refused bind"
    assert "BFS_API_KEY" in capsys.readouterr().err


def test_a_wildcard_bind_is_allowed_once_a_key_is_configured(fake_uvicorn, monkeypatch):
    """Test that the gate is the credential, not the address.

    Refusing every non-loopback bind outright would make the service unusable
    behind a proxy; the point is that it must be authenticated first.
    """
    monkeypatch.setenv("BFS_API_KEY", "s3cret")
    BFS2CLI().service(host="0.0.0.0")

    _app, kwargs = fake_uvicorn[0]
    assert kwargs["host"] == "0.0.0.0"


def test_the_refusal_says_a_reverse_proxy_alone_is_not_the_remedy(fake_uvicorn, capsys, monkeypatch):
    """Test that the guidance is a credential plus network access control.

    A proxy that terminates auth does not stop a client on the reachable network
    from connecting to the Uvicorn port directly and bypassing it. That reasoning
    survives from #618; only the enforcement changed, so the docstring on
    ``BFS2CLI.service`` still carries the firewall / security-group guidance.
    """
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        BFS2CLI().service(host="0.0.0.0")

    import inspect

    doc = inspect.getdoc(BFS2CLI.service) or ""
    assert "does not stop a client" in doc
    assert "firewall or security-group rules" in doc


def test_service_does_not_warn_for_an_explicit_loopback_bind(fake_uvicorn, capsys):
    """Test that a loopback bind needs no credential and is not obstructed."""
    BFS2CLI().service(host="localhost")

    out = capsys.readouterr()
    assert "WARNING" not in out.out
    assert fake_uvicorn, "a loopback bind must still start"


def test_service_refuses_a_routable_address_without_a_key(fake_uvicorn, monkeypatch):
    """Test that a LAN address is refused too, not just the 0.0.0.0 wildcard."""
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        BFS2CLI().service(host="192.168.1.10")

    assert not fake_uvicorn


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
