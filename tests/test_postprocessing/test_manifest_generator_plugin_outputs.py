"""Tests that generate_manifest_from_project inventories plugin outputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.postprocessing.manifest_generator import (
    _collect_plugin_output_items,
    generate_manifest_from_project,
)

try:
    import yaml  # noqa: F401

    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False


def _write(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.mark.unit
def test_collect_plugin_output_items_emits_file_entries(tmp_path):
    po = tmp_path / "plugin_output" / "spheroid_thickness"
    _write(po / "labels" / "a_classification.tif")
    _write(po / "tables" / "metrics.csv", b"a,b\n")
    _write(po / "metadata" / "meta.json", b"{}")
    _write(po / "manifest.json", b"{}")

    items = _collect_plugin_output_items(tmp_path)

    by_group_kind = {(i["artifact_group"], i["relative_path"]) for i in items}
    assert ("spheroid_thickness", "plugin_output/spheroid_thickness/tables/metrics.csv") in by_group_kind
    assert ("spheroid_thickness", "plugin_output/spheroid_thickness/metadata/meta.json") in by_group_kind
    assert ("spheroid_thickness", "plugin_output/spheroid_thickness/manifest.json") in by_group_kind

    # Raster labels/ entries are handled by the zarr scan, not the file walk.
    raster_paths = [i["relative_path"] for i in items if i["relative_path"].endswith(".tif")]
    assert raster_paths == []

    # All items carry item_type=file for these non-zarr artifacts.
    for item in items:
        assert item["item_type"] == "file"


@pytest.mark.unit
def test_collect_plugin_output_items_includes_zarrs(tmp_path):
    # Simulate a zarr produced by postprocess from plugin_output/<slug>/labels/
    zarr_dir = tmp_path / "ZarrOut" / "plugin_output" / "foo" / "labels" / "a.zarr"
    _write(zarr_dir / ".zattrs", b"{}")
    _write(zarr_dir / "0" / "0", b"raw-bytes")

    items = _collect_plugin_output_items(tmp_path)
    zarr_items = [i for i in items if i.get("item_type") == "directory"]
    assert len(zarr_items) == 1
    assert zarr_items[0]["artifact_group"] == "foo"
    # relative_path should be re-based to project_root.
    assert zarr_items[0]["relative_path"].startswith("ZarrOut/plugin_output/foo/")


@pytest.mark.unit
@pytest.mark.skipif(not _YAML_AVAILABLE, reason="PyYAML not installed")
def test_generate_manifest_from_project_emits_plugin_manifest(tmp_path):
    po = tmp_path / "plugin_output" / "foo"
    _write(po / "tables" / "t.csv", b"a,b\n")
    _write(po / "plots" / "p.png")

    out_base = tmp_path / "manifests" / "project"
    manifests = generate_manifest_from_project(
        project_root=tmp_path,
        output_path=out_base,
        format="yaml",
        include_raw=False,
        include_masks=False,
        include_plugin_outputs=True,
    )

    assert "plugin" in manifests
    plugin_manifest_path = manifests["plugin"]
    assert plugin_manifest_path.exists()

    import yaml as _yaml

    data = _yaml.safe_load(plugin_manifest_path.read_text())
    assert "locations" in data
    # Each file entry carries artifact_group + item_type=file.
    for _name, loc in data["locations"].items():
        assert loc["artifact_group"] == "foo"
        assert loc["item_type"] == "file"


@pytest.mark.unit
@pytest.mark.skipif(not _YAML_AVAILABLE, reason="PyYAML not installed")
def test_generate_manifest_respects_include_plugin_outputs_flag(tmp_path):
    po = tmp_path / "plugin_output" / "foo"
    _write(po / "tables" / "t.csv")

    out_base = tmp_path / "manifests" / "project"
    manifests = generate_manifest_from_project(
        project_root=tmp_path,
        output_path=out_base,
        format="yaml",
        include_raw=False,
        include_masks=False,
        include_plugin_outputs=False,
    )
    assert "plugin" not in manifests
