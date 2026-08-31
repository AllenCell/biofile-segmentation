"""Tests for bfs2/postprocessing/manifest_generator.py module.

Tests the manifest generation and network copy functionality including:
- Zarr output scanning
- YAML/CSV manifest generation
- Network path handling
- Copy operations with progress callbacks
"""

import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

# =============================================================================
# Zarr Scanning Tests
# =============================================================================


@pytest.mark.unit
def test_scan_zarr_outputs_empty(temp_output_dir):
    """Test scanning empty directory."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True)
    assert result == []


@pytest.mark.unit
def test_scan_zarr_outputs_single(temp_output_dir):
    """Test scanning directory with single zarr."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    # Create fake zarr directory with some content
    # Use larger file size (100KB) to ensure size_mb > 0 after rounding
    zarr_dir = temp_output_dir / "test.zarr"
    zarr_dir.mkdir()
    (zarr_dir / "0").mkdir()
    (zarr_dir / "0" / "chunk.dat").write_bytes(b"x" * 100000)

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True)

    assert len(result) == 1
    assert result[0]["name"] == "test"
    assert result[0]["size_mb"] >= 0.09  # 100KB = ~0.1MB


@pytest.mark.unit
def test_scan_zarr_outputs_multiple(temp_output_dir):
    """Test scanning directory with multiple zarrs."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    # Create multiple fake zarr directories
    for name in ["pos_001", "pos_002", "pos_003"]:
        zarr_dir = temp_output_dir / f"{name}.zarr"
        zarr_dir.mkdir()
        (zarr_dir / "0").mkdir()
        (zarr_dir / "0" / "data.dat").write_bytes(b"x" * 1000)

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True)

    assert len(result) == 3
    names = [r["name"] for r in result]
    assert "pos_001" in names
    assert "pos_002" in names
    assert "pos_003" in names


@pytest.mark.unit
def test_scan_zarr_outputs_non_recursive(temp_output_dir):
    """Test non-recursive scanning."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    # Create zarr in root
    root_zarr = temp_output_dir / "root.zarr"
    root_zarr.mkdir()
    (root_zarr / "data.dat").write_bytes(b"x" * 100)

    # Create zarr in subdirectory
    subdir = temp_output_dir / "subdir"
    subdir.mkdir()
    sub_zarr = subdir / "nested.zarr"
    sub_zarr.mkdir()
    (sub_zarr / "data.dat").write_bytes(b"x" * 100)

    # Non-recursive should only find root
    result = scan_zarr_outputs(str(temp_output_dir), recursive=False)
    assert len(result) == 1
    assert result[0]["name"] == "root"


@pytest.mark.unit
def test_scan_zarr_outputs_recursive(temp_output_dir):
    """Test recursive scanning finds nested zarrs."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    # Create zarr in root
    root_zarr = temp_output_dir / "root.zarr"
    root_zarr.mkdir()
    (root_zarr / "data.dat").write_bytes(b"x" * 100)

    # Create zarr in subdirectory
    subdir = temp_output_dir / "subdir"
    subdir.mkdir()
    sub_zarr = subdir / "nested.zarr"
    sub_zarr.mkdir()
    (sub_zarr / "data.dat").write_bytes(b"x" * 100)

    # Recursive should find both
    result = scan_zarr_outputs(str(temp_output_dir), recursive=True)
    assert len(result) == 2


@pytest.mark.unit
def test_scan_zarr_outputs_skips_incomplete_staging_trees(temp_output_dir):
    """Test that an unpublished staging tree is not reported as an output.

    A conversion killed hard leaves ``.Position_S9.zarr.incomplete-<hex>/
    Position_S9.zarr`` behind. The dot prefix hides the staging directory itself
    but NOT the store nested inside it from the ``**/*.zarr`` glob, so the
    partial store was listed as a real output and would be manifested and
    copied to the network drive as finished data.
    """
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    published = temp_output_dir / "Position_S0.zarr"
    (published / "0").mkdir(parents=True)
    (published / "0" / "chunk.dat").write_bytes(b"x" * 100)

    staged = temp_output_dir / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr"
    (staged / "0").mkdir(parents=True)
    (staged / "0" / "chunk.dat").write_bytes(b"x" * 100)

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True, compute_size=False)

    assert [r["name"] for r in result] == ["Position_S0"]


@pytest.mark.unit
def test_scan_zarr_outputs_skips_staging_tree_used_as_the_scan_root(temp_output_dir):
    """Test that the staging check looks at the whole path, not just below the root.

    Pointing the scanner *at* a staging directory must not turn its unpublished
    store into a finished output just because the marker is above the scan root.
    """
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    root = temp_output_dir / ".Position_S9.zarr.incomplete-deadbeef"
    (root / "Position_S9.zarr" / "0").mkdir(parents=True)
    (root / "Position_S9.zarr" / "0" / "chunk.dat").write_bytes(b"x" * 100)

    assert scan_zarr_outputs(str(root), recursive=True, compute_size=False) == []


@pytest.mark.unit
def test_scan_zarr_outputs_compute_size_false_skips_walk(temp_output_dir):
    """compute_size=False sets size_mb=0 and avoids per-chunk stat walk.

    The page render path uses this to keep widget interactions snappy with
    pyramid OME-Zarr stores that contain tens of thousands of chunk files.
    """
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    zarr_dir = temp_output_dir / "fast.zarr"
    zarr_dir.mkdir()
    (zarr_dir / "0").mkdir()
    (zarr_dir / "0" / "chunk.dat").write_bytes(b"x" * 100000)

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True, compute_size=False)

    assert len(result) == 1
    assert result[0]["name"] == "fast"
    assert result[0]["size_mb"] == 0.0


@pytest.mark.unit
def test_scan_zarr_outputs_compute_size_true_default(temp_output_dir):
    """compute_size defaults to True so existing callers see real sizes."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    zarr_dir = temp_output_dir / "real.zarr"
    zarr_dir.mkdir()
    (zarr_dir / "0").mkdir()
    (zarr_dir / "0" / "chunk.dat").write_bytes(b"x" * 100000)

    result = scan_zarr_outputs(str(temp_output_dir), recursive=True)

    assert len(result) == 1
    assert result[0]["size_mb"] >= 0.09


@pytest.mark.unit
def test_compute_zarr_size_mb_walks_store(temp_output_dir):
    """compute_zarr_size_mb sums every chunk file under a zarr store."""
    from bfs2.postprocessing.manifest_generator import compute_zarr_size_mb

    zarr_dir = temp_output_dir / "sized.zarr"
    zarr_dir.mkdir()
    (zarr_dir / "0").mkdir()
    (zarr_dir / "0" / "a").write_bytes(b"x" * 500000)
    (zarr_dir / "0" / "b").write_bytes(b"y" * 600000)

    size = compute_zarr_size_mb(zarr_dir)

    assert size > 1.0  # ~1.05 MB total


@pytest.mark.unit
def test_compute_zarr_size_mb_missing_path_returns_zero(tmp_path):
    """compute_zarr_size_mb returns 0 for a non-existent path."""
    from bfs2.postprocessing.manifest_generator import compute_zarr_size_mb

    assert compute_zarr_size_mb(tmp_path / "does_not_exist") == 0.0


@pytest.mark.unit
def test_generate_manifest_csv_recomputes_missing_size(temp_output_dir):
    """CSV writer fills in size_mb for items that arrived with size_mb=0."""
    import csv

    from bfs2.postprocessing.manifest_generator import generate_manifest

    real_zarr = temp_output_dir / "real.zarr"
    real_zarr.mkdir()
    (real_zarr / "chunk").write_bytes(b"x" * 200000)

    zarr_items = [
        {
            "name": "real",
            "path": str(real_zarr),
            "relative_path": "real.zarr",
            "size_mb": 0,  # simulates compute_size=False from page render
            "item_type": "directory",
        },
    ]

    output_path = temp_output_dir / "manifest.csv"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="csv",
        add_timestamp=False,
    )

    with open(result, newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert float(rows[0]["size_mb"]) > 0.1


@pytest.mark.unit
def test_scan_zarr_outputs_sorted(temp_output_dir):
    """Test results are sorted by name."""
    from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

    # Create zarrs in non-alphabetical order
    for name in ["zebra", "apple", "mango"]:
        zarr_dir = temp_output_dir / f"{name}.zarr"
        zarr_dir.mkdir()
        (zarr_dir / "data.dat").write_bytes(b"x" * 100)

    result = scan_zarr_outputs(str(temp_output_dir))
    names = [r["name"] for r in result]

    assert names == ["apple", "mango", "zebra"]


# =============================================================================
# YAML Manifest Tests
# =============================================================================


@pytest.mark.unit
def test_generate_manifest_yaml_basic(temp_output_dir):
    """Test basic YAML manifest generation."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "pos_001", "path": "/data/pos_001.zarr", "relative_path": "pos_001.zarr", "size_mb": 100},
        {"name": "pos_002", "path": "/data/pos_002.zarr", "relative_path": "pos_002.zarr", "size_mb": 150},
    ]

    output_path = temp_output_dir / "manifest.yaml"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="yaml",
        manifest_name="test_manifest",
    )

    assert result.exists()
    assert result.suffix == ".yaml"

    # Verify content
    import yaml

    with open(result) as f:
        data = yaml.safe_load(f)

    assert data["name"] == "test_manifest"
    assert "locations" in data
    assert "pos_001" in data["locations"]
    assert "pos_002" in data["locations"]


@pytest.mark.unit
def test_generate_manifest_yaml_with_network_path(temp_output_dir):
    """Test YAML manifest with network base path."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "pos_001", "path": "/local/pos_001.zarr", "relative_path": "pos_001.zarr", "size_mb": 100},
    ]

    output_path = temp_output_dir / "manifest.yaml"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="yaml",
        network_base_path="//server/share/project",
    )

    import yaml

    with open(result) as f:
        data = yaml.safe_load(f)

    # Path should be network path
    assert data["locations"]["pos_001"]["path"].startswith("//server/share/project")


@pytest.mark.unit
def test_generate_manifest_yaml_with_parameters(temp_output_dir):
    """Test YAML manifest with custom parameters."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "pos_001", "path": "/data/pos_001.zarr", "relative_path": "pos_001.zarr", "size_mb": 100},
    ]

    params = {"xy_chunk": 1024, "z_chunk": 64, "clevel": 1}

    output_path = temp_output_dir / "manifest.yaml"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="yaml",
        parameters=params,
    )

    import yaml

    with open(result) as f:
        data = yaml.safe_load(f)

    assert data["metadata"]["parameters"]["xy_chunk"] == 1024
    assert data["metadata"]["parameters"]["z_chunk"] == 64


@pytest.mark.unit
def test_generate_manifest_yaml_workflow_name(temp_output_dir):
    """Test YAML manifest with custom workflow name."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "test", "path": "/data/test.zarr", "relative_path": "test.zarr", "size_mb": 50},
    ]

    output_path = temp_output_dir / "manifest.yaml"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="yaml",
        workflow_name="Custom Pipeline v2.0",
    )

    import yaml

    with open(result) as f:
        data = yaml.safe_load(f)

    assert data["workflow"] == "Custom Pipeline v2.0"


# =============================================================================
# CSV Manifest Tests
# =============================================================================


@pytest.mark.unit
def test_generate_manifest_csv_basic(temp_output_dir):
    """Test basic CSV manifest generation."""
    import csv

    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "pos_001", "path": "/data/pos_001.zarr", "relative_path": "pos_001.zarr", "size_mb": 100.5},
        {"name": "pos_002", "path": "/data/pos_002.zarr", "relative_path": "pos_002.zarr", "size_mb": 150.3},
    ]

    output_path = temp_output_dir / "manifest.csv"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="csv",
    )

    assert result.exists()
    assert result.suffix == ".csv"

    # Verify content
    with open(result, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["name"] == "pos_001"
    assert rows[1]["name"] == "pos_002"


@pytest.mark.unit
def test_generate_manifest_csv_with_network_path(temp_output_dir):
    """Test CSV manifest with network base path."""
    import csv

    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "pos_001", "path": "/local/pos_001.zarr", "relative_path": "pos_001.zarr", "size_mb": 100},
    ]

    output_path = temp_output_dir / "manifest.csv"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="csv",
        network_base_path="//server/share",
    )

    with open(result, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert rows[0]["path"].startswith("//server/share")


@pytest.mark.unit
def test_generate_manifest_invalid_format(temp_output_dir):
    """Test error on invalid manifest format."""
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [{"name": "test", "path": "/data/test.zarr", "relative_path": "test.zarr", "size_mb": 50}]

    with pytest.raises(ValueError, match="Unsupported format"):
        generate_manifest(
            zarr_items=zarr_items,
            output_path=str(temp_output_dir / "manifest.json"),
            format="json",  # Invalid
        )


# =============================================================================
# Network Copy Tests
# =============================================================================


@pytest.mark.unit
def test_copy_to_network_no_files(temp_output_dir):
    """Test copy with no files found."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=None,  # Should scan and find nothing
    )

    assert result["status"] == "no_files"


@pytest.mark.unit
def test_copy_to_network_basic(temp_output_dir):
    """Test basic network copy."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    # Create fake zarr
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "0").mkdir()
    (zarr_src / "0" / "data.dat").write_bytes(b"x" * 1000)

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.001},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
    )

    assert result["status"] == "completed"
    assert result["success"] == 1
    assert (network_dir / "test.zarr").exists()


@pytest.mark.unit
def test_copy_to_network_skip_existing(temp_output_dir):
    """Test copy skips existing files when overwrite=False."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"
    network_dir.mkdir()

    # Create source zarr
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "data.dat").write_bytes(b"source")

    # Create existing destination
    zarr_dst = network_dir / "test.zarr"
    zarr_dst.mkdir()
    (zarr_dst / "data.dat").write_bytes(b"existing")

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.001},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
        overwrite=False,
    )

    assert result["success"] == 1  # Counts as success (skipped)
    # Original content should be preserved
    assert (zarr_dst / "data.dat").read_bytes() == b"existing"


@pytest.mark.unit
def test_copy_to_network_overwrite(temp_output_dir):
    """Test copy overwrites when overwrite=True."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"
    network_dir.mkdir()

    # Create source zarr
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "data.dat").write_bytes(b"new content")

    # Create existing destination
    zarr_dst = network_dir / "test.zarr"
    zarr_dst.mkdir()
    (zarr_dst / "data.dat").write_bytes(b"old content")

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.001},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
        overwrite=True,
    )

    assert result["success"] == 1
    # Should have new content
    assert (zarr_dst / "data.dat").read_bytes() == b"new content"


@pytest.mark.unit
def test_copy_to_network_with_callbacks(temp_output_dir):
    """Test copy with progress and output callbacks."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    # Create source zarr
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "data.dat").write_bytes(b"x" * 1000)

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.001},
    ]

    progress_calls = []
    output_calls = []

    def progress_cb(current, total, message):
        progress_calls.append((current, total, message))

    def output_cb(message):
        output_calls.append(message)

    copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
        progress_callback=progress_cb,
        output_callback=output_cb,
    )

    assert len(progress_calls) > 0
    assert len(output_calls) > 0


@pytest.mark.unit
def test_copy_to_network_creates_directory(temp_output_dir):
    """Test copy creates network directory if not exists."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "nonexistent" / "network" / "path"

    # Create source zarr
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "data.dat").write_bytes(b"x" * 100)

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.001},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
    )

    assert result["status"] == "completed"
    assert network_dir.exists()


# =============================================================================
# Project Manifest Tests
# =============================================================================


@pytest.mark.unit
def test_generate_manifest_from_project_empty(temp_output_dir):
    """Test project manifest with no zarr outputs."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest_from_project

    result = generate_manifest_from_project(
        project_root=str(temp_output_dir),
        output_path=str(temp_output_dir / "manifest"),
        format="yaml",
    )

    assert result == {}  # No manifests generated


@pytest.mark.unit
def test_generate_manifest_from_project_with_images(temp_output_dir):
    """Test project manifest with image zarrs."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest_from_project

    # Create ZarrOut directory with zarr
    zarr_out = temp_output_dir / "ZarrOut"
    zarr_out.mkdir()
    test_zarr = zarr_out / "test.zarr"
    test_zarr.mkdir()
    (test_zarr / "data.dat").write_bytes(b"x" * 100)

    result = generate_manifest_from_project(
        project_root=str(temp_output_dir),
        output_path=str(temp_output_dir / "manifest"),
        format="yaml",
        include_raw=True,
        include_masks=False,
    )

    assert "image" in result
    assert result["image"].exists()


@pytest.mark.unit
def test_generate_manifest_from_project_with_masks(temp_output_dir):
    """Test project manifest with mask zarrs."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest_from_project

    # Create TRACK_zarr directory with zarr
    track_out = temp_output_dir / "TRACK_zarr"
    track_out.mkdir()
    test_zarr = track_out / "masks.zarr"
    test_zarr.mkdir()
    (test_zarr / "data.dat").write_bytes(b"x" * 100)

    result = generate_manifest_from_project(
        project_root=str(temp_output_dir),
        output_path=str(temp_output_dir / "manifest"),
        format="yaml",
        include_raw=False,
        include_masks=True,
    )

    assert "mask" in result
    assert result["mask"].exists()


# =============================================================================
# Path Normalization Tests
# =============================================================================


@pytest.mark.unit
def test_network_path_normalization(temp_output_dir):
    """Test that network paths use forward slashes."""
    pytest.importorskip("yaml")
    from bfs2.postprocessing.manifest_generator import generate_manifest

    zarr_items = [
        {"name": "test", "path": "C:\\local\\test.zarr", "relative_path": "subdir\\test.zarr", "size_mb": 50},
    ]

    output_path = temp_output_dir / "manifest.yaml"
    result = generate_manifest(
        zarr_items=zarr_items,
        output_path=str(output_path),
        format="yaml",
        network_base_path="//server/share",
    )

    import yaml

    with open(result) as f:
        data = yaml.safe_load(f)

    # Should use forward slashes
    path = data["locations"]["test"]["path"]
    assert "\\" not in path
    assert "/" in path


# =============================================================================
# Multithreaded Copy Tests
# =============================================================================


@pytest.mark.unit
def test_copy_file_worker():
    """Test single file copy worker function."""
    import tempfile

    from bfs2.postprocessing.manifest_generator import _copy_file_worker

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        src_file = tmpdir / "source.dat"
        dst_file = tmpdir / "dest" / "dest.dat"

        # Create source file with test data
        src_file.write_bytes(b"test data content")

        # Copy using worker
        result = _copy_file_worker((str(src_file), str(dst_file)))
        src_path, success, error = result

        assert success is True
        assert error == ""
        assert dst_file.exists()
        assert dst_file.read_bytes() == b"test data content"


@pytest.mark.unit
def test_parallel_copy_directory(temp_output_dir):
    """Test parallel directory copy function."""
    from bfs2.postprocessing.manifest_generator import _parallel_copy_directory

    src_dir = temp_output_dir / "source"
    dst_dir = temp_output_dir / "dest"
    src_dir.mkdir()

    # Create multiple test files
    for i in range(5):
        subdir = src_dir / f"subdir_{i}"
        subdir.mkdir()
        (subdir / f"file_{i}.dat").write_bytes(f"content_{i}".encode())

    # Also create a file at root
    (src_dir / "root.dat").write_bytes(b"root content")

    # Copy using parallel function
    files_copied, files_failed, failed_items = _parallel_copy_directory(src_dir, dst_dir, n_workers=4)

    assert files_copied == 6  # 5 subdir files + 1 root file
    assert files_failed == 0
    assert len(failed_items) == 0

    # Verify all files copied correctly
    assert (dst_dir / "root.dat").read_bytes() == b"root content"
    for i in range(5):
        assert (dst_dir / f"subdir_{i}" / f"file_{i}.dat").read_bytes() == f"content_{i}".encode()


@pytest.mark.unit
def test_copy_to_network_parallel_workers(temp_output_dir):
    """Test copy_to_network with custom n_workers."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    # Create fake zarr with multiple chunk files
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "0").mkdir()
    for i in range(10):
        (zarr_src / "0" / f"chunk_{i}.dat").write_bytes(b"x" * 1000)

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.01},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
        n_workers=4,  # Custom worker count
    )

    assert result["status"] == "completed"
    assert result["success"] == 1
    assert result["n_workers"] == 4
    assert "avg_speed_mbs" in result
    assert "avg_speed_mbps" in result

    # Verify all chunk files copied
    for i in range(10):
        assert (network_dir / "test.zarr" / "0" / f"chunk_{i}.dat").exists()


@pytest.mark.unit
def test_copy_to_network_transfer_stats(temp_output_dir):
    """Test that copy_to_network returns transfer statistics."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    # Create zarr with known size
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    (zarr_src / "data.dat").write_bytes(b"x" * 10000)  # 10KB

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.01},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
    )

    # Check transfer statistics are present
    assert "total_mb" in result
    assert "total_time_sec" in result
    assert "avg_speed_mbs" in result
    assert "avg_speed_mbps" in result
    assert result["total_mb"] >= 0
    assert result["total_time_sec"] >= 0


@pytest.mark.unit
def test_copy_to_network_many_workers(temp_output_dir):
    """Test copy_to_network with high worker count for 10Gbit simulation."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    source_dir = temp_output_dir / "source"
    source_dir.mkdir()
    network_dir = temp_output_dir / "network"

    # Create zarr with many small files (simulates zarr chunks)
    zarr_src = source_dir / "test.zarr"
    zarr_src.mkdir()
    for level in ["0", "1", "2"]:
        (zarr_src / level).mkdir()
        for i in range(20):
            (zarr_src / level / f"chunk_{i}.dat").write_bytes(b"x" * 500)

    zarr_items = [
        {"name": "test", "path": str(zarr_src), "relative_path": "test.zarr", "size_mb": 0.03},
    ]

    result = copy_to_network(
        source_dir=str(source_dir),
        network_path=str(network_dir),
        zarr_items=zarr_items,
        n_workers=16,  # High worker count for 10Gbit
    )

    assert result["status"] == "completed"
    assert result["success"] == 1
    assert result["n_workers"] == 16

    # Verify directory structure preserved
    for level in ["0", "1", "2"]:
        assert (network_dir / "test.zarr" / level).exists()
        for i in range(20):
            assert (network_dir / "test.zarr" / level / f"chunk_{i}.dat").exists()
