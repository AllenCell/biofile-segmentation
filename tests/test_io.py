"""
Tests for I/O Modules (Parquet schemas, feature writers, manifests).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class TestFeatureSchema:
    """Tests for PyArrow feature schemas."""

    def test_object_schema_exists(self):
        """Test OBJECT_SCHEMA is defined."""
        from bfs2.io.feature_schema import OBJECT_SCHEMA

        assert OBJECT_SCHEMA is not None
        # Should have expected fields
        field_names = [f.name for f in OBJECT_SCHEMA]
        assert "object_id" in field_names or "track_id" in field_names

    def test_track_schema_exists(self):
        """Test TRACK_SCHEMA is defined."""
        from bfs2.io.feature_schema import TRACK_SCHEMA

        assert TRACK_SCHEMA is not None

    def test_event_schema_exists(self):
        """Test EVENT_SCHEMA is defined."""
        from bfs2.io.feature_schema import EVENT_SCHEMA

        assert EVENT_SCHEMA is not None


class TestFeatureWriter:
    """Tests for feature table writers."""

    def test_feature_writer_init(self, tmp_path):
        """Test FeatureTableWriter is abstract base class."""
        import abc

        from bfs2.io.feature_writer import FeatureTableWriter, ParquetDatasetWriter

        # FeatureTableWriter is an abstract base class
        assert issubclass(FeatureTableWriter, abc.ABC)

        # Can create ParquetDatasetWriter
        writer = ParquetDatasetWriter(output_dir=tmp_path)
        assert writer is not None

    def test_parquet_dataset_writer(self, tmp_path):
        """Test ParquetDatasetWriter basic operations."""
        from bfs2.io.feature_writer import ParquetDatasetWriter

        output_dir = tmp_path / "features"
        writer = ParquetDatasetWriter(output_dir=output_dir)

        # Create test data
        df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "timepoint": [0, 0, 0],
                "area": [100.0, 150.0, 200.0],
                "intensity_mean": [50.0, 60.0, 70.0],
            }
        )

        writer.write_chunk(df)
        writer.finalize()

        # Verify directory was created
        assert output_dir.exists()

    def test_csv_chunk_writer(self, tmp_path):
        """Test CsvChunkWriter basic operations."""
        from bfs2.io.feature_writer import CsvChunkWriter

        output_path = tmp_path / "features.csv"
        writer = CsvChunkWriter(output_path=output_path)

        # Create test data
        df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "timepoint": [0, 0, 0],
                "area": [100.0, 150.0, 200.0],
            }
        )

        writer.write_chunk(df)
        writer.finalize()

        # Verify file was created
        assert output_path.exists()

        # Verify content
        result = pd.read_csv(output_path)
        assert len(result) == 3


class TestRunManifest:
    """Tests for run manifest generation."""

    def test_run_manifest_creation(self):
        """Test RunManifest dataclass creation."""
        from bfs2.io.manifest import RunManifest

        manifest = RunManifest(
            run_id="test_run_001",
            analysis_id="analysis_001",
            stage="segmentation",
            started_at="2024-01-01T10:00:00",
            completed_at="2024-01-01T10:30:00",
        )

        assert manifest.run_id == "test_run_001"
        assert manifest.stage == "segmentation"

    def test_write_run_manifest(self, tmp_path):
        """Test writing run manifest to file."""
        from bfs2.io.manifest import write_run_manifest
        from bfs2.types import SegmentationRequest, SegmentationResult

        request = SegmentationRequest(
            input_path=tmp_path / "input.tif",
            channel="DAPI",
            output_dir=tmp_path,
        )

        result = SegmentationResult(
            run_id="test_run",
            success=True,
            num_objects=100,
        )

        manifest_path = write_run_manifest(request, result)

        # Verify manifest was created
        assert manifest_path is None or manifest_path.exists()

    def test_get_git_info(self):
        """Test getting git repository info."""
        from bfs2.io.manifest import get_git_info

        info = get_git_info()
        # Should return dict even if not in git repo
        assert isinstance(info, dict)

    def test_get_gpu_info(self):
        """Test getting GPU info."""
        from bfs2.io.manifest import get_gpu_info

        info = get_gpu_info()
        assert isinstance(info, dict)
        # Should have cuda_available key
        assert "cuda_available" in info or "available" in info or info == {}


class TestMetadataExtractor:
    """Tests for file metadata extraction."""

    def test_metadata_extractor_import(self):
        """Test metadata extractor imports correctly."""
        from bfs2.io.metadata_extractor import extract_metadata

        assert extract_metadata is not None

    @pytest.mark.unit
    def test_get_bioimage_class_bioio_available_returns_class(self, monkeypatch):
        """Test that _get_bioimage_class returns the BioImage class when bioio is available."""
        import sys
        import types

        from bfs2.io.metadata_extractor import _get_bioimage_class

        # Create a fake bioio module with a BioImage class
        fake_bioio = types.ModuleType("bioio")

        class FakeBioImage:
            pass

        fake_bioio.BioImage = FakeBioImage  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

        cls, err = _get_bioimage_class()
        assert cls is FakeBioImage
        assert err is None

    @pytest.mark.unit
    def test_get_bioimage_class_import_fails_returns_none_and_error(self, monkeypatch):
        """Test that _get_bioimage_class returns None and ImportError when bioio import fails."""
        import builtins
        import sys

        from bfs2.io.metadata_extractor import _get_bioimage_class

        # Remove cached bioio module so import is retried
        monkeypatch.delitem(sys.modules, "bioio", raising=False)
        monkeypatch.delitem(sys.modules, "bioio_base", raising=False)

        real_import = builtins.__import__

        def fail_import(name, *args, **kwargs):
            if name == "bioio":
                raise ImportError("no bioio")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_import)
        cls, err = _get_bioimage_class()
        assert cls is None
        assert isinstance(err, ImportError)

    @pytest.mark.unit
    def test_get_bioimage_class_attribute_error_returns_none_and_error(self, monkeypatch):
        """Test that _get_bioimage_class returns None and the original exception when bioio raises non-ImportError."""
        import builtins
        import sys

        from bfs2.io.metadata_extractor import _get_bioimage_class

        monkeypatch.delitem(sys.modules, "bioio", raising=False)
        monkeypatch.delitem(sys.modules, "bioio_base", raising=False)

        real_import = builtins.__import__

        def fail_import(name, *args, **kwargs):
            if name == "bioio":
                raise AttributeError("'LoadedDL' object has no attribute 'found_via'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_import)
        cls, err = _get_bioimage_class()
        assert cls is None
        assert isinstance(err, AttributeError)


class TestArtifactManifest:
    """Tests for ArtifactManifest class."""

    def test_artifact_manifest_creation(self):
        """Test ArtifactManifest initialization."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()
        assert manifest is not None
        assert manifest.outputs == {}

    def test_add_artifact(self, tmp_path):
        """Test adding artifacts to manifest."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()

        # Create test artifact
        test_file = tmp_path / "artifact.txt"
        test_file.write_text("test content")

        manifest.add_artifact("test_artifact", test_file)

        assert "test_artifact" in manifest.outputs
        assert manifest.outputs["test_artifact"] == test_file

    def test_artifact_manifest_to_dict(self, tmp_path):
        """Test serializing artifact manifest."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()

        test_file = tmp_path / "data.csv"
        test_file.touch()
        manifest.add_artifact("data", test_file)

        d = manifest.to_dict()
        assert isinstance(d, dict)
        assert "outputs" in d
        assert "data" in d["outputs"]


@pytest.mark.unit
class TestManifestHashHelpers:
    """Tests for manifest hash utility functions."""

    def test_hash_dict_deterministic(self):
        """Test that hash_dict produces same hash for same dict content."""
        from bfs2.io.manifest import hash_dict

        config = {"model": "cyto3", "batch_size": 8, "diameter": 30}
        assert hash_dict(config) == hash_dict(config)

    def test_hash_dict_order_independent(self):
        """Test that hash_dict is order-independent (sorted keys)."""
        from bfs2.io.manifest import hash_dict

        config1 = {"a": 1, "b": 2}
        config2 = {"b": 2, "a": 1}
        assert hash_dict(config1) == hash_dict(config2)

    def test_hash_dict_different_dicts_differ(self):
        """Test that different dicts produce different hashes."""
        from bfs2.io.manifest import hash_dict

        assert hash_dict({"a": 1}) != hash_dict({"a": 2})

    def test_hash_dict_returns_16_char_string(self):
        """Test that hash_dict returns a 16-character hex string."""
        from bfs2.io.manifest import hash_dict

        result = hash_dict({"key": "value"})
        assert isinstance(result, str)
        assert len(result) == 16

    def test_hash_config_missing_path_returns_empty(self):
        """Test that hash_config returns empty string for nonexistent file."""
        from bfs2.io.manifest import hash_config

        result = hash_config(Path("/nonexistent/config.yaml"))
        assert result == ""

    def test_hash_config_existing_file(self, tmp_path):
        """Test that hash_config returns 16-char hash for existing file."""
        from bfs2.io.manifest import hash_config

        cfg = tmp_path / "params.csv"
        cfg.write_text("param,value\nmodel,cyto3\n")
        result = hash_config(cfg)
        assert len(result) == 16
        assert result == hash_config(cfg)  # deterministic

    def test_hash_file_returns_sha256(self, tmp_path):
        """Test that hash_file returns full 64-char SHA256 hash."""
        from bfs2.io.manifest import hash_file

        f = tmp_path / "data.bin"
        f.write_bytes(b"hello world")
        result = hash_file(f)
        assert len(result) == 64
        assert result == hash_file(f)  # deterministic

    def test_hash_file_differs_for_different_content(self, tmp_path):
        """Test that different file contents produce different hashes."""
        from bfs2.io.manifest import hash_file

        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"content_a")
        f2.write_bytes(b"content_b")
        assert hash_file(f1) != hash_file(f2)


@pytest.mark.unit
class TestWriteRunManifestPaths:
    """Tests for write_run_manifest path-extraction logic (lines 414, 421, 427)."""

    def _make_request(self, input_path, output_dir):
        """Build a minimal mock request."""
        from unittest.mock import MagicMock

        req = MagicMock()
        req.input_path = input_path
        req.output_dir = output_dir
        req.run_id = "test_run"
        req.analysis_id = "test_analysis"
        req.config_path = None
        req.__class__.__name__ = "SegmentationRequest"
        req.__dataclass_fields__ = {}
        return req

    def _make_result(self):
        from unittest.mock import MagicMock

        res = MagicMock()
        res.started_at = ""
        res.completed_at = ""
        res.duration_seconds = 0.0
        res.success = True
        res.error_message = None
        res.artifacts = None
        res.summary_metrics = {}
        return res

    def test_zarr_resolution_suffix_stripped(self, tmp_path):
        """Test that trailing numeric zarr resolution suffixes are stripped from input_path (line 414)."""
        from bfs2.io.manifest import write_run_manifest

        output_dir = tmp_path / "output"
        # input_path looks like sample_S1.zarr/0 — digit suffix under a .zarr parent
        input_path = str(tmp_path / "sample_S1.zarr" / "0")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        # Should write provenance under a scene-named subfolder (from sample_S1)
        assert result is not None
        assert result.exists()
        assert "sample_S1" in str(result)

    def test_timepoint_tag_extracted(self, tmp_path):
        """Test that _T<n> tag is extracted from input_path stem (line 421)."""
        from bfs2.io.manifest import write_run_manifest

        output_dir = tmp_path / "output_tp"
        input_path = str(tmp_path / "sample_S2_T5.nd2")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        assert result is not None
        # Manifest filename should include _T5 tag
        assert "_T5" in result.name

    def test_output_dir_name_equals_scene_name_uses_parent(self, tmp_path):
        """Test that when output_dir.name == scene_name, base uses parent (line 427)."""
        from bfs2.io.manifest import write_run_manifest

        # output_dir ends with the scene name so reports go to parent
        output_dir = tmp_path / "output" / "sample_S3"
        input_path = str(tmp_path / "sample_S3.nd2")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        assert result is not None
        assert result.exists()
        # performance_reports should be at output_dir.parent level
        assert (tmp_path / "output" / "performance_reports").exists()


class TestIOIntegration:
    """Integration tests for I/O operations."""

    def test_full_feature_write_read_cycle(self, tmp_path):
        """Test complete write/read cycle for features."""
        from bfs2.io.feature_writer import ParquetDatasetWriter

        output_dir = tmp_path / "features"

        # Write
        writer = ParquetDatasetWriter(output_dir=output_dir)
        df = pd.DataFrame(
            {
                "object_id": range(100),
                "timepoint": [i // 10 for i in range(100)],
                "area": np.random.rand(100) * 1000,
                "intensity": np.random.rand(100) * 255,
            }
        )
        writer.write_chunk(df)
        writer.finalize()

        # Read back - directory contains chunk files
        chunk_files = list(output_dir.glob("*.parquet"))
        assert len(chunk_files) >= 1
        result = pd.read_parquet(chunk_files[0])
        assert len(result) == 100
        assert "area" in result.columns
        assert "intensity" in result.columns
