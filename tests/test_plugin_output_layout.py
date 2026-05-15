"""Tests for the PluginOutputLayout helper."""

from __future__ import annotations

import pytest

from bfs2.plugins import ARTIFACT_KINDS, PluginOutputLayout


@pytest.mark.unit
def test_plugin_output_layout_subfolder_paths(tmp_path):
    layout = PluginOutputLayout.for_plugin(tmp_path, "foo")
    assert layout.root == tmp_path / "plugin_output" / "foo"
    assert layout.images == layout.root / "images"
    assert layout.labels == layout.root / "labels"
    assert layout.tables == layout.root / "tables"
    assert layout.plots == layout.root / "plots"
    assert layout.arrays == layout.root / "arrays"
    assert layout.metadata == layout.root / "metadata"


@pytest.mark.unit
def test_plugin_output_layout_properties_do_not_create(tmp_path):
    """Accessing properties must NOT create any directories."""
    layout = PluginOutputLayout.for_plugin(tmp_path, "foo")
    _ = layout.images
    _ = layout.labels
    _ = layout.tables
    assert not layout.root.exists()


@pytest.mark.unit
def test_plugin_output_layout_ensure_creates_only_requested(tmp_path):
    layout = PluginOutputLayout.for_plugin(tmp_path, "foo")
    layout.ensure("labels", "tables")
    assert layout.root.is_dir()
    assert layout.labels.is_dir()
    assert layout.tables.is_dir()
    # Not requested, should not exist:
    assert not layout.images.exists()
    assert not layout.plots.exists()
    assert not layout.arrays.exists()
    assert not layout.metadata.exists()


@pytest.mark.unit
def test_plugin_output_layout_ensure_rejects_unknown_kind(tmp_path):
    layout = PluginOutputLayout.for_plugin(tmp_path, "foo")
    with pytest.raises(ValueError, match="Unknown artifact kind"):
        layout.ensure("bogus")  # type: ignore[arg-type]


@pytest.mark.unit
def test_artifact_kinds_is_exhaustive():
    expected = {"images", "labels", "tables", "plots", "arrays", "metadata"}
    assert set(ARTIFACT_KINDS) == expected


@pytest.mark.unit
def test_path_for_matches_property(tmp_path):
    layout = PluginOutputLayout.for_plugin(tmp_path, "foo")
    for kind in ARTIFACT_KINDS:
        assert layout.path_for(kind) == getattr(layout, kind)
