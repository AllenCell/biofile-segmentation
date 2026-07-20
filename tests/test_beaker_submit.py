"""Tests for Beaker submit/status via the beaker-py client, and the shared client helper.

The ``beaker`` module is mocked via a fake injected into ``sys.modules`` so these
tests are hermetic — fast, offline, and independent of the installed beaker-py
version.
"""

from __future__ import annotations

import os
import sys
import types
from unittest.mock import MagicMock

import pytest

from bfs2.beaker.client import beaker_client
from bfs2.beaker.submit import _status_label, get_workload_status, submit_spec


@pytest.fixture
def fake_beaker(monkeypatch):
    """Inject a fake ``beaker`` module so function-local imports resolve to it."""
    mod = types.ModuleType("beaker")

    from_file_calls: list[str] = []

    class _FakeExperimentSpec:
        @staticmethod
        def from_file(path):
            from_file_calls.append(str(path))
            return {"_spec_from": str(path)}

    mod.BeakerExperimentSpec = _FakeExperimentSpec
    mod.Beaker = MagicMock(name="Beaker")
    mod._from_file_calls = from_file_calls
    monkeypatch.setitem(sys.modules, "beaker", mod)
    return mod


def _client_cm(client):
    """Wrap a mock client as a context manager for Beaker.from_env()."""
    cm = MagicMock()
    cm.__enter__.return_value = client
    cm.__exit__.return_value = False
    return cm


@pytest.mark.unit
class TestStatusLabel:
    def test_enum_like_uses_name(self):
        status = types.SimpleNamespace(name="running")
        assert _status_label(status) == "running"

    def test_none_is_unknown(self):
        assert _status_label(None) == "unknown"

    def test_plain_value_uses_str(self):
        assert _status_label("queued") == "queued"


@pytest.mark.unit
class TestSubmitSpec:
    def test_dry_run_parses_but_does_not_submit(self, fake_beaker):
        out: list[str] = []
        result = submit_spec("spec.yaml", dry_run=True, emit=out.append)

        assert result is None
        assert fake_beaker._from_file_calls == ["spec.yaml"]
        assert any("dry run" in line for line in out)

    def test_with_injected_client_creates_workload(self, fake_beaker):
        client = MagicMock()
        client.experiment.create.return_value = MagicMock(id="01WL")

        out: list[str] = []
        result = submit_spec("spec.yaml", client=client, emit=out.append)

        assert result == "01WL"
        client.experiment.create.assert_called_once_with(spec={"_spec_from": "spec.yaml"})
        assert any("01WL" in line for line in out)

    def test_from_env_path_sets_workspace(self, fake_beaker):
        client = MagicMock()
        client.experiment.create.return_value = MagicMock(id="01WS")
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        seen: dict[str, str | None] = {}
        client.experiment.create.side_effect = lambda spec: (
            seen.__setitem__("ws", os.environ.get("BEAKER_WORKSPACE")) or MagicMock(id="01WS")
        )

        result = submit_spec("spec.yaml", workspace="ai1/ws", emit=lambda _m: None)

        assert result == "01WS"
        assert seen["ws"] == "ai1/ws"


@pytest.mark.unit
class TestGetWorkloadStatus:
    def test_prints_workload_and_job_status(self):
        client = MagicMock()
        client.workload.get.return_value = MagicMock(status=types.SimpleNamespace(name="running"))
        client.workload.get_latest_job.return_value = MagicMock(status=types.SimpleNamespace(name="initializing"))

        out: list[str] = []
        result = get_workload_status("01ABC", client=client, emit=out.append)

        assert result == "running"
        client.workload.get.assert_called_once_with("01ABC")
        assert any("Status: running" in line for line in out)
        assert any("Latest job: initializing" in line for line in out)

    def test_no_job_omits_job_line(self):
        client = MagicMock()
        client.workload.get.return_value = MagicMock(status=types.SimpleNamespace(name="queued"))
        client.workload.get_latest_job.return_value = None

        out: list[str] = []
        result = get_workload_status("01ABC", client=client, emit=out.append)

        assert result == "queued"
        assert not any("Latest job" in line for line in out)

    def test_from_env_path_fetches_workload(self, fake_beaker):
        client = MagicMock()
        client.workload.get.return_value = MagicMock(status=types.SimpleNamespace(name="succeeded"))
        client.workload.get_latest_job.return_value = None
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        out: list[str] = []
        result = get_workload_status("01XYZ", workspace="ai1/ws", emit=out.append)

        assert result == "succeeded"
        client.workload.get.assert_called_once_with("01XYZ")


@pytest.mark.unit
class TestBeakerClient:
    def test_restores_absent_workspace(self, monkeypatch, fake_beaker):
        monkeypatch.delenv("BEAKER_WORKSPACE", raising=False)
        client = MagicMock()
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        with beaker_client("ai1/ws") as bk:
            assert bk is client
            assert os.environ["BEAKER_WORKSPACE"] == "ai1/ws"

        assert "BEAKER_WORKSPACE" not in os.environ

    def test_restores_prior_workspace(self, monkeypatch, fake_beaker):
        monkeypatch.setenv("BEAKER_WORKSPACE", "ai1/original")
        client = MagicMock()
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        with beaker_client("ai1/override"):
            assert os.environ["BEAKER_WORKSPACE"] == "ai1/override"

        assert os.environ["BEAKER_WORKSPACE"] == "ai1/original"

    def test_no_workspace_leaves_env_untouched(self, monkeypatch, fake_beaker):
        monkeypatch.delenv("BEAKER_WORKSPACE", raising=False)
        client = MagicMock()
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        with beaker_client():
            assert "BEAKER_WORKSPACE" not in os.environ

        assert "BEAKER_WORKSPACE" not in os.environ


@pytest.mark.unit
def test_cli_submit_delegates(monkeypatch):
    from bfs2.cli import BeakerCommands

    called: dict = {}
    monkeypatch.setattr(
        "bfs2.beaker.submit_spec",
        lambda spec, **kwargs: called.update({"spec": spec, **kwargs}),
    )

    BeakerCommands.submit("spec.yaml", workspace="ai1/ws", dry_run=True)

    assert called["spec"] == "spec.yaml"
    assert called["workspace"] == "ai1/ws"
    assert called["dry_run"] is True


@pytest.mark.unit
def test_cli_status_delegates(monkeypatch):
    from bfs2.cli import BeakerCommands

    called: dict = {}
    monkeypatch.setattr(
        "bfs2.beaker.get_workload_status",
        lambda wid, **kwargs: called.update({"wid": wid, **kwargs}) or "running",
    )

    BeakerCommands.status("01ABC", workspace="ai1/ws")

    assert called["wid"] == "01ABC"
    assert called["workspace"] == "ai1/ws"
