"""Tests for the run_plugins() stage entrypoint in bfs2.api.

Covers:
- Happy path: plugin runs, manifest written, artifacts aggregated
- Plugin not found: failure recorded, success=False, run continues
- Plugin raises: failure recorded, run continues
- stop_on_error=True: first failure aborts the loop
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from bfs2.plugins.base import BFS2Plugin, PluginArtifact, PluginResult, PluginWidget


class _FakePlugin(BFS2Plugin):
    """In-process fake plugin used by tests. Writes one tables/csv artifact."""

    name = "Fake Plugin"
    version = "0.0.1"
    author = "test"

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        layout = self.output_layout(project_root)
        layout.ensure("tables")
        out = layout.tables / "metrics.csv"
        out.write_text("col\n1\n", encoding="utf-8")
        return PluginResult(
            success=True,
            output_paths={"csv": out},
            artifacts=[PluginArtifact(path=out, kind="tables", description="fake metrics")],
            summary={"rows": 1},
        )


class _RaisingPlugin(BFS2Plugin):
    name = "Raising Plugin"

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(self, params, project_root, input_images):  # noqa: ARG002
        raise RuntimeError("boom")


@pytest.mark.unit
def test_run_plugins_happy_path(tmp_path):
    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    fake = _FakePlugin()
    with patch("bfs2.plugins.discover_all_plugins", return_value={fake.name: fake}):
        req = PluginsRequest(output_dir=tmp_path, plugin_names=[fake.name])
        result = run_plugins(req)

    assert result.success is True
    assert result.plugins_run == [fake.name]
    assert result.plugins_failed == []
    assert len(result.manifests_written) == 1
    manifest = result.manifests_written[0]
    assert manifest.exists()
    assert manifest.name == "manifest.json"
    # artifact aggregation
    assert result.artifacts is not None
    assert any(k.startswith(f"{fake.plugin_id}/tables/") for k in result.artifacts.outputs)


@pytest.mark.unit
def test_run_plugins_unknown_plugin_records_failure(tmp_path):
    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    fake = _FakePlugin()
    with patch("bfs2.plugins.discover_all_plugins", return_value={fake.name: fake}):
        req = PluginsRequest(output_dir=tmp_path, plugin_names=["DoesNotExist", fake.name])
        result = run_plugins(req)

    assert result.success is False
    assert "DoesNotExist" in result.plugins_failed
    assert fake.name in result.plugins_run  # the second plugin still ran


@pytest.mark.unit
def test_run_plugins_plugin_raises_records_failure(tmp_path):
    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    raising = _RaisingPlugin()
    with patch("bfs2.plugins.discover_all_plugins", return_value={raising.name: raising}):
        req = PluginsRequest(output_dir=tmp_path, plugin_names=[raising.name])
        result = run_plugins(req)

    assert result.success is False
    assert raising.name in result.plugins_failed


@pytest.mark.unit
def test_run_plugins_stop_on_error_aborts(tmp_path):
    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    fake = _FakePlugin()
    with patch("bfs2.plugins.discover_all_plugins", return_value={fake.name: fake}):
        req = PluginsRequest(
            output_dir=tmp_path,
            plugin_names=["DoesNotExist", fake.name],
            stop_on_error=True,
        )
        result = run_plugins(req)

    assert result.success is False
    # second plugin should NOT have run because stop_on_error halted the loop
    assert fake.name not in result.plugins_run


@pytest.mark.unit
def test_run_plugins_no_discoverable_plugins(tmp_path):
    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    with patch("bfs2.plugins.discover_all_plugins", return_value={}):
        req = PluginsRequest(output_dir=tmp_path, plugin_names=["whatever"])
        result = run_plugins(req)

    assert result.success is False
    assert "No plugins discoverable" in (result.error_message or "")
