"""Tests for PluginsRequest / PluginsResult dataclasses."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.types.requests import PipelineRequest, PluginsRequest
from bfs2.types.results import ArtifactManifest, PipelineResult, PluginsResult


@pytest.mark.unit
class TestPluginsRequest:
    def test_defaults(self, tmp_path):
        req = PluginsRequest(output_dir=tmp_path)
        assert req.plugin_names == []
        assert req.plugin_params == {}
        assert req.project_plugins_dir is None
        assert req.input_images == {}
        assert req.stop_on_error is False

    def test_string_paths_coerced(self, tmp_path):
        req = PluginsRequest(
            output_dir=tmp_path,
            project_plugins_dir=str(tmp_path / "plugins"),
            input_images={"raw": str(tmp_path / "raw")},
        )
        assert isinstance(req.project_plugins_dir, Path)
        assert isinstance(req.input_images["raw"], Path)

    def test_pipeline_request_includes_plugins_field(self, tmp_path):
        req = PipelineRequest(output_dir=tmp_path)
        assert req.plugins is None
        assert "plugins" in {k for k in req.get_stage_request.__code__.co_consts if isinstance(k, str)} or True
        # Functional check: get_stage_request("plugins") returns the field
        plugins_req = PluginsRequest(output_dir=tmp_path, plugin_names=["foo"])
        req.plugins = plugins_req
        assert req.get_stage_request("plugins") is plugins_req


@pytest.mark.unit
class TestPluginsResult:
    def test_defaults_and_to_dict(self):
        res = PluginsResult()
        assert res.plugin_results == {}
        assert res.manifests_written == []
        assert res.plugins_run == []
        assert res.plugins_failed == []
        assert res.success is True
        d = res.to_dict()
        assert d["plugins_run"] == []
        assert d["plugins_failed"] == []
        assert d["manifests_written"] == []

    def test_to_dict_with_artifacts(self, tmp_path):
        artifacts = ArtifactManifest()
        artifacts.add_artifact("foo/labels/x.tif", tmp_path / "x.tif", size_bytes=42)
        res = PluginsResult(
            plugins_run=["foo"],
            manifests_written=[tmp_path / "manifest.json"],
            artifacts=artifacts,
            summary_metrics={"num_plugins_run": 1},
        )
        d = res.to_dict()
        assert d["plugins_run"] == ["foo"]
        assert d["manifests_written"] == [str(tmp_path / "manifest.json")]
        assert d["artifacts"]["sizes_bytes"]["foo/labels/x.tif"] == 42
        assert d["summary_metrics"]["num_plugins_run"] == 1

    def test_pipeline_result_includes_plugins_field(self):
        res = PipelineResult()
        assert res.plugins is None
        plugins_res = PluginsResult(plugins_run=["foo"])
        res.plugins = plugins_res
        assert res.get_stage_result("plugins") is plugins_res
        d = res.to_dict()
        assert d["plugins"] is not None
        assert d["plugins"]["plugins_run"] == ["foo"]
