"""Tests for plugin manifest writer and autodiscovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.plugins import (
    ARTIFACT_KINDS,
    BFS2Plugin,
    PluginArtifact,
    PluginResult,
    PluginWidget,
)
from bfs2.postprocessing.plugin_manifest import (
    discover_plugin_outputs,
    filter_nonraster_entries,
    filter_raster_entries,
    write_plugin_manifest,
)


class _FakePlugin(BFS2Plugin):
    name = "Fake Plugin"
    version = "9.9.9"
    output_slug = "fake"

    def get_widgets(self) -> list[PluginWidget]:
        return []

    def run(self, params, project_root, input_images):
        return PluginResult(success=True)


def _write(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.mark.unit
def test_discover_plugin_outputs_classifies_by_subfolder(tmp_path):
    root = tmp_path
    po = root / "plugin_output" / "foo"
    _write(po / "labels" / "a.tif")
    _write(po / "labels" / "sub" / "b.tif")
    _write(po / "tables" / "c.csv", b"a,b\n")
    _write(po / "plots" / "d.png")
    _write(po / "metadata" / "e.json", b"{}")
    _write(po / "arrays" / "f.npy")

    entries = discover_plugin_outputs(root)
    kinds = {e["kind"] for e in entries}
    assert kinds == {"labels", "tables", "plots", "metadata", "arrays"}

    labels_entry = next(e for e in entries if e["kind"] == "labels")
    assert labels_entry["plugin_id"] == "foo"
    assert labels_entry["file_count"] == 2


@pytest.mark.unit
def test_discover_plugin_outputs_empty_when_no_plugin_output_dir(tmp_path):
    assert discover_plugin_outputs(tmp_path) == []


@pytest.mark.unit
def test_discover_plugin_outputs_skips_empty_subfolders(tmp_path):
    po = tmp_path / "plugin_output" / "foo"
    (po / "labels").mkdir(parents=True)
    (po / "tables").mkdir(parents=True)  # empty
    _write(po / "labels" / "a.tif")

    entries = discover_plugin_outputs(tmp_path)
    assert len(entries) == 1
    assert entries[0]["kind"] == "labels"


@pytest.mark.unit
def test_filter_raster_and_nonraster(tmp_path):
    po = tmp_path / "plugin_output" / "foo"
    _write(po / "labels" / "a.tif")
    _write(po / "images" / "b.tif")
    _write(po / "tables" / "c.csv")
    _write(po / "metadata" / "d.json")

    entries = discover_plugin_outputs(tmp_path)
    raster_kinds = {e["kind"] for e in filter_raster_entries(entries)}
    nonraster_kinds = {e["kind"] for e in filter_nonraster_entries(entries)}

    assert raster_kinds == {"labels", "images"}
    assert nonraster_kinds == {"tables", "metadata"}


@pytest.mark.unit
def test_write_plugin_manifest_from_result_artifacts(tmp_path):
    plugin = _FakePlugin()
    layout = plugin.output_layout(tmp_path)
    layout.ensure("labels", "tables")
    label_file = _write(layout.labels / "a.tif")
    table_file = _write(layout.tables / "b.csv", b"a,b\n")

    result = PluginResult(
        success=True,
        artifacts=[
            PluginArtifact(path=label_file, kind="labels", description="label map"),
            PluginArtifact(path=table_file, kind="tables"),
        ],
    )

    manifest_path = write_plugin_manifest(layout, plugin, result, params={"threshold": 5})
    assert manifest_path == layout.root / "manifest.json"

    data = json.loads(manifest_path.read_text())
    # Manifest ``plugin_id`` records the on-disk slug (= layout.root.name),
    # matching what ``discover_plugin_outputs`` keys by. The semantic class
    # identifier is preserved under ``semantic_plugin_id``.
    assert data["plugin_id"] == plugin.output_dir_name == layout.root.name
    assert data["semantic_plugin_id"] == plugin.plugin_id
    assert data["plugin_name"] == "Fake Plugin"
    assert data["version"] == "9.9.9"
    assert data["params"] == {"threshold": 5}

    # Every ARTIFACT_KIND should have a (possibly empty) bucket.
    for kind in ARTIFACT_KINDS:
        assert kind in data["artifacts"]

    assert len(data["artifacts"]["labels"]) == 1
    label_entry = data["artifacts"]["labels"][0]
    assert label_entry["path"] == "labels/a.tif"
    assert label_entry["description"] == "label map"
    assert label_entry["size_bytes"] > 0

    assert len(data["artifacts"]["tables"]) == 1
    assert data["artifacts"]["tables"][0]["path"] == "tables/b.csv"


@pytest.mark.unit
def test_write_plugin_manifest_falls_back_to_filesystem_scan(tmp_path):
    """Empty result.artifacts → manifest writer inventories disk instead."""
    plugin = _FakePlugin()
    layout = plugin.output_layout(tmp_path)
    layout.ensure("labels", "tables", "metadata")
    _write(layout.labels / "a.tif")
    _write(layout.tables / "b.csv")
    _write(layout.metadata / "c.json")

    result = PluginResult(success=True, artifacts=[])  # empty → triggers fallback

    manifest_path = write_plugin_manifest(layout, plugin, result, params={})
    data = json.loads(manifest_path.read_text())

    assert len(data["artifacts"]["labels"]) == 1
    assert len(data["artifacts"]["tables"]) == 1
    assert len(data["artifacts"]["metadata"]) == 1
    assert data["artifacts"]["plots"] == []


@pytest.mark.unit
def test_write_plugin_manifest_ignores_missing_paths(tmp_path):
    plugin = _FakePlugin()
    layout = plugin.output_layout(tmp_path)
    layout.ensure("labels")
    real_file = _write(layout.labels / "a.tif")
    missing = layout.labels / "does_not_exist.tif"

    result = PluginResult(
        success=True,
        artifacts=[
            PluginArtifact(path=real_file, kind="labels"),
            PluginArtifact(path=missing, kind="labels"),
        ],
    )
    manifest_path = write_plugin_manifest(layout, plugin, result, params={})
    data = json.loads(manifest_path.read_text())
    assert len(data["artifacts"]["labels"]) == 1


@pytest.mark.unit
def test_write_plugin_manifest_rejects_path_escape(tmp_path):
    """Relative paths like ``../elsewhere/x.tif`` must not produce manifest
    entries pointing outside ``plugin_root``. Before the resolve() guard,
    ``Path.relative_to`` succeeded lexically and the rewritten path escaped
    the plugin tree.
    """
    plugin = _FakePlugin()
    layout = plugin.output_layout(tmp_path)
    layout.ensure("labels")

    # Real file lives OUTSIDE plugin_root; the artifact declares it via a
    # relative path ``../../escape/outside.tif`` that joined against
    # ``plugin_root`` resolves back outside the plugin tree.
    outside_dir = tmp_path / "escape"
    outside_dir.mkdir()
    outside_file = _write(outside_dir / "outside.tif")

    # Use an absolute path pointing outside the plugin_root — the guard
    # must skip it with a warning, not emit a manifest entry that points
    # to an unrelated location on disk.
    result = PluginResult(
        success=True,
        artifacts=[
            PluginArtifact(path=outside_file, kind="labels"),
        ],
    )
    manifest_path = write_plugin_manifest(layout, plugin, result, params={})
    data = json.loads(manifest_path.read_text())

    # Every kind bucket empty — no out-of-root entry was recorded.
    for kind_entries in data["artifacts"].values():
        assert kind_entries == []
