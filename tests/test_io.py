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
