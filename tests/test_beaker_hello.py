"""Tests for the Beaker hello-world connectivity smoke test.

The ``beaker`` (beaker-py) client is mocked via a fake module injected into
``sys.modules`` so these tests are hermetic — fast, offline, and independent
of the installed beaker-py version.
"""

from __future__ import annotations

import enum
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

from bfs2.beaker.hello import (
    _drive_hello_experiment,
    _resolve_priority,
    build_hello_spec,
    run_hello_experiment,
)


class _FakePriority(enum.Enum):
    low = "low"
    normal = "normal"
    high = "high"
    urgent = "urgent"


@pytest.fixture
def fake_beaker(monkeypatch):
    """Inject a fake ``beaker`` module so function-local imports resolve to it."""
    mod = types.ModuleType("beaker")
    mod.BeakerJobPriority = _FakePriority

    new_calls: list[dict] = []

    class _FakeExperimentSpec:
        @staticmethod
        def new(**kwargs):
            new_calls.append(kwargs)
            return {"_spec": True, **kwargs}

    mod.BeakerExperimentSpec = _FakeExperimentSpec
    mod.Beaker = MagicMock(name="Beaker")
    mod._new_calls = new_calls  # exposed for assertions
    monkeypatch.setitem(sys.modules, "beaker", mod)
    return mod


@pytest.mark.unit
class TestResolvePriority:
    def test_maps_known_value(self, fake_beaker):
        assert _resolve_priority("low") is _FakePriority.low

    def test_is_case_insensitive(self, fake_beaker):
        assert _resolve_priority("LOW") is _FakePriority.low

    def test_invalid_raises(self, fake_beaker):
        with pytest.raises(ValueError, match="Invalid Beaker priority"):
            _resolve_priority("turbo")


@pytest.mark.unit
class TestBuildHelloSpec:
    def test_passes_expected_kwargs(self, fake_beaker):
        spec = build_hello_spec(
            beaker_image="user/img",
            cluster="ai1/octo-hub-aws-l40s",
            budget="ai1/my-budget",
            preemptible=True,
        )

        kwargs = fake_beaker._new_calls[-1]
        assert kwargs["beaker_image"] == "user/img"
        assert kwargs["cluster"] == "ai1/octo-hub-aws-l40s"
        assert kwargs["budget"] == "ai1/my-budget"
        assert kwargs["preemptible"] is True
        assert kwargs["priority"] is _FakePriority.low
        assert spec["_spec"] is True

    def test_omits_empty_cluster_and_budget(self, fake_beaker):
        build_hello_spec()

        kwargs = fake_beaker._new_calls[-1]
        assert "cluster" not in kwargs
        assert "budget" not in kwargs


@pytest.mark.unit
class TestDriveHelloExperiment:
    def test_streams_logs_and_returns_workload_id(self):
        beaker = MagicMock()
        beaker.experiment.create.return_value = MagicMock(id="01ABC")
        job = MagicMock()
        beaker.workload.get_latest_job.return_value = job
        log = MagicMock()
        log.message.decode.return_value = "hello there"
        beaker.job.logs.return_value = [log]

        out: list[str] = []
        wid = _drive_hello_experiment(beaker, object(), emit=out.append)

        assert wid == "01ABC"
        assert "hello there" in out
        beaker.job.logs.assert_called_once_with(job, follow=True)

    def test_waits_for_job_to_start(self, monkeypatch):
        beaker = MagicMock()
        beaker.experiment.create.return_value = MagicMock(id="01X")
        job = MagicMock()
        beaker.workload.get_latest_job.side_effect = [None, job]
        beaker.job.logs.return_value = []

        sleeps: list[float] = []
        monkeypatch.setattr("bfs2.beaker.hello.time.sleep", sleeps.append)

        out: list[str] = []
        _drive_hello_experiment(beaker, object(), poll_interval=0.5, emit=out.append)

        assert sleeps == [0.5]
        assert "waiting for job to start..." in out

    def test_raises_on_job_wait_timeout(self, monkeypatch):
        beaker = MagicMock()
        beaker.experiment.create.return_value = MagicMock(id="01X")
        beaker.workload.get_latest_job.return_value = None  # never attaches
        monkeypatch.setattr("bfs2.beaker.hello.time.sleep", lambda _s: None)

        with pytest.raises(TimeoutError, match="did not attach a job"):
            _drive_hello_experiment(beaker, object(), job_wait_timeout=0.0, emit=lambda _m: None)

    def test_no_follow_skips_log_stream(self):
        beaker = MagicMock()
        beaker.experiment.create.return_value = MagicMock(id="01X")
        beaker.workload.get_latest_job.return_value = MagicMock()

        _drive_hello_experiment(beaker, object(), follow_logs=False, emit=lambda _m: None)

        beaker.job.logs.assert_not_called()


@pytest.mark.unit
class TestRunHelloExperiment:
    def test_with_injected_client(self, monkeypatch):
        monkeypatch.setattr("bfs2.beaker.hello.build_hello_spec", lambda **_k: "SPEC")
        beaker = MagicMock()
        beaker.experiment.create.return_value = MagicMock(id="01ZZZ")
        beaker.workload.get_latest_job.return_value = MagicMock()
        beaker.job.logs.return_value = []

        wid = run_hello_experiment(client=beaker, follow_logs=False, emit=lambda _m: None)

        assert wid == "01ZZZ"
        beaker.experiment.create.assert_called_once_with(spec="SPEC")

    def test_from_env_sets_workspace_during_call_and_restores_after(self, monkeypatch, fake_beaker):
        monkeypatch.setattr("bfs2.beaker.hello.build_hello_spec", lambda **_k: "SPEC")
        monkeypatch.delenv("BEAKER_WORKSPACE", raising=False)

        seen: dict[str, str | None] = {}

        def capture_workspace(spec):
            # Record the env var while the client is "in use" to prove it was set.
            seen["workspace"] = os.environ.get("BEAKER_WORKSPACE")
            return MagicMock(id="01Q")

        client = MagicMock()
        client.experiment.create.side_effect = capture_workspace
        client.workload.get_latest_job.return_value = MagicMock()
        client.job.logs.return_value = []

        cm = MagicMock()
        cm.__enter__.return_value = client
        cm.__exit__.return_value = False
        fake_beaker.Beaker.from_env.return_value = cm

        run_hello_experiment(workspace="ai1/my-ws", follow_logs=False, emit=lambda _m: None)

        # Set during the call...
        assert seen["workspace"] == "ai1/my-ws"
        # ...and restored (removed) afterward since it was unset before.
        assert "BEAKER_WORKSPACE" not in os.environ

    def test_from_env_restores_prior_workspace_value(self, monkeypatch, fake_beaker):
        monkeypatch.setattr("bfs2.beaker.hello.build_hello_spec", lambda **_k: "SPEC")
        monkeypatch.setenv("BEAKER_WORKSPACE", "ai1/original-ws")

        client = MagicMock()
        client.experiment.create.return_value = MagicMock(id="01R")
        client.workload.get_latest_job.return_value = MagicMock()
        client.job.logs.return_value = []

        cm = MagicMock()
        cm.__enter__.return_value = client
        cm.__exit__.return_value = False
        fake_beaker.Beaker.from_env.return_value = cm

        run_hello_experiment(workspace="ai1/override-ws", follow_logs=False, emit=lambda _m: None)

        # A pre-existing value is restored (not popped) after the call.
        assert os.environ["BEAKER_WORKSPACE"] == "ai1/original-ws"


@pytest.mark.unit
def test_cli_hello_invokes_runner(monkeypatch, capsys):
    from bfs2.cli import BeakerCommands

    called: dict = {}

    def fake_run(**kwargs):
        called.update(kwargs)
        return "01CLI"

    monkeypatch.setattr("bfs2.beaker.run_hello_experiment", fake_run)

    BeakerCommands.hello(cluster="ai1/octo-hub-aws-l40s", budget="ai1/b", workspace="ai1/ws")

    assert called["cluster"] == "ai1/octo-hub-aws-l40s"
    assert called["budget"] == "ai1/b"
    assert "01CLI" in capsys.readouterr().out
