"""Tests that BFS2Plugin exposes the canonical output layout."""

from __future__ import annotations

import pytest

from bfs2.plugins import BFS2Plugin, PluginResult, PluginWidget


class _AutoSlugPlugin(BFS2Plugin):
    name = "My Fancy Analysis"

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)


class _OverrideSlugPlugin(BFS2Plugin):
    name = "Spheroid Thickness Metrics"
    output_slug = "spheroid_thickness"

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)


@pytest.mark.unit
def test_output_layout_defaults_to_plugin_id(tmp_path):
    plugin = _AutoSlugPlugin()
    layout = plugin.output_layout(tmp_path)
    assert plugin.plugin_id == "my_fancy_analysis"
    assert layout.root == tmp_path / "plugin_output" / "my_fancy_analysis"


@pytest.mark.unit
def test_output_slug_overrides_plugin_id(tmp_path):
    plugin = _OverrideSlugPlugin()
    # plugin_id still auto-derives from name, but the directory uses the override.
    assert plugin.plugin_id == "spheroid_thickness_metrics"
    assert plugin.output_dir_name == "spheroid_thickness"
    layout = plugin.output_layout(tmp_path)
    assert layout.root == tmp_path / "plugin_output" / "spheroid_thickness"
