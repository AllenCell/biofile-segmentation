"""Tests for Beaker submit/status via the beaker-py client, and the shared client helper.

The ``beaker`` module is mocked via a fake injected into ``sys.modules`` so these
tests are hermetic — fast, offline, and independent of the installed beaker-py
version.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

from bfs2.beaker.client import beaker_client, workload_id
from bfs2.beaker.submit import _status_label, get_workload_status, submit_spec


@pytest.fixture
def fake_beaker(monkeypatch):
    """Inject a fake ``beaker`` module so function-local imports resolve to it."""
    mod = types.ModuleType("beaker")

    from_file_calls: list[str] = []

    class _FakeSpec(dict):
        tasks: list = []

    class _FakeExperimentSpec:
        @staticmethod
        def from_file(path):
            from_file_calls.append(str(path))
            return _FakeSpec(_spec_from=str(path))

    mod.BeakerExperimentSpec = _FakeExperimentSpec
    mod.BeakerDataSource = MagicMock(name="BeakerDataSource")
    mod.Beaker = MagicMock(name="Beaker")
    mod._from_file_calls = from_file_calls
    monkeypatch.setitem(sys.modules, "beaker", mod)
    return mod


def _workload(workload_id: str):
    """A created workload shaped like beaker-py's protobuf: the id is on ``.experiment``."""
    return types.SimpleNamespace(experiment=types.SimpleNamespace(id=workload_id))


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

    def test_workload_status_integer_becomes_enum_name(self):
        pytest.importorskip("beaker")
        assert _status_label(3) == "STATUS_INITIALIZING"

    def test_job_status_message_becomes_enum_name_not_a_dump(self):
        pytest.importorskip("beaker")
        job_status = types.SimpleNamespace(status=8, exit_code=0, message="")
        assert _status_label(job_status) == "STATUS_SUCCEEDED"

    def test_unknown_integer_falls_back_to_the_number(self):
        pytest.importorskip("beaker")
        assert _status_label(999) == "999"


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
        client.experiment.create.return_value = _workload("01WL")

        out: list[str] = []
        result = submit_spec("spec.yaml", client=client, emit=out.append)

        assert result == "01WL"
        client.experiment.create.assert_called_once_with(spec={"_spec_from": "spec.yaml"})
        assert any("01WL" in line for line in out)

    def test_from_env_path_sets_workspace(self, fake_beaker):
        client = MagicMock()
        client.experiment.create.return_value = MagicMock(id="01WS")
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        result = submit_spec("spec.yaml", workspace="ai1/ws", emit=lambda _m: None)

        assert result == "01WS"
        fake_beaker.Beaker.from_env.assert_called_once_with(default_workspace="ai1/ws", default_org="ai1")


@pytest.mark.unit
class TestGetWorkloadStatus:
    def test_real_shaped_status_prints_names_exit_code_and_message(self):
        pytest.importorskip("beaker")
        client = MagicMock()
        client.workload.get.return_value = types.SimpleNamespace(status=9)
        client.workload.get_latest_job.return_value = types.SimpleNamespace(
            status=types.SimpleNamespace(
                status=9, exit_code=1, message="Failed to start job", failed_scheduling_message=""
            )
        )

        out: list[str] = []
        result = get_workload_status("01ABC", client=client, emit=out.append)

        assert result == "STATUS_FAILED"
        assert out == [
            "Workload: 01ABC",
            "  Status: STATUS_FAILED",
            "  Latest job: STATUS_FAILED",
            "  Exit code: 1",
            "  Message: Failed to start job",
        ]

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
    def test_workspace_becomes_default_workspace_override(self, fake_beaker):
        client = MagicMock()
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        with beaker_client("ai1/ws") as bk:
            assert bk is client

        fake_beaker.Beaker.from_env.assert_called_once_with(default_workspace="ai1/ws", default_org="ai1")

    def test_workspace_without_org_prefix_sets_no_org(self, fake_beaker):
        fake_beaker.Beaker.from_env.return_value = _client_cm(MagicMock())

        with beaker_client("bare-name"):
            pass

        fake_beaker.Beaker.from_env.assert_called_once_with(default_workspace="bare-name")

    def test_no_workspace_leaves_config_default_untouched(self, fake_beaker):
        client = MagicMock()
        fake_beaker.Beaker.from_env.return_value = _client_cm(client)

        with beaker_client():
            pass

        fake_beaker.Beaker.from_env.assert_called_once_with()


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


@pytest.mark.unit
def test_submit_spec_sends_host_path_source_in_camel_case(tmp_path):
    """A YAML ``hostPath`` mount reaches Beaker as ``hostPath``, not ``host_path``."""
    pytest.importorskip("beaker")
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(
        "version: v2\n"
        "tasks:\n"
        "- name: t\n"
        "  image: {docker: ubuntu}\n"
        "  context: {priority: low}\n"
        "  result: {path: /results}\n"
        "  datasets:\n"
        "  - source: {hostPath: /workspacedata/ws}\n"
        "    mountPath: /data\n"
    )
    client = MagicMock()
    client.experiment.create.return_value = MagicMock(id="01HP")

    submit_spec(str(spec_file), client=client, emit=lambda _m: None)

    sent = client.experiment.create.call_args.kwargs["spec"].to_json()
    assert sent["tasks"][0]["datasets"][0]["source"] == {"hostPath": "/workspacedata/ws"}


@pytest.mark.unit
class TestWorkloadId:
    def test_reads_id_from_experiment(self):
        assert workload_id(_workload("01EXP")) == "01EXP"

    def test_falls_back_to_top_level_id(self):
        assert workload_id(types.SimpleNamespace(id="01TOP")) == "01TOP"

    def test_unrecognised_object_is_stringified(self):
        assert workload_id(types.SimpleNamespace(other=1)) == str(types.SimpleNamespace(other=1))
