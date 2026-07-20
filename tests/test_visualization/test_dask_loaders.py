"""
Tests for Dask lazy loading functionality.

Validates TIFF metadata extraction, timepoint parsing, and file alignment logic.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

# Skip all tests in this module if dask is not available
dask = pytest.importorskip("dask", reason="dask not installed")

from bfs2.visualization.dask_loaders import (
    extract_timepoint,
    get_tiff_metadata,
    validate_file_alignment,
)


@pytest.mark.unit
class TestTimepointExtraction:
    """Test timepoint extraction from filenames."""

    def test_extract_timepoint_standard(self):
        """Test extraction from standard filename format."""
        assert extract_timepoint("data_T042.tif") == 42
        assert extract_timepoint("pos1_C2_T001.tif") == 1
        assert extract_timepoint("plate_T123_tracked.tif") == 123

    def test_extract_timepoint_case_insensitive(self):
        """Test case-insensitive matching."""
        assert extract_timepoint("data_t042.tif") == 42
        assert extract_timepoint("DATA_T042.TIF") == 42

    def test_extract_timepoint_no_pattern(self):
        """Test fallback when no timepoint pattern found."""
        assert extract_timepoint("no_timepoint.tif") == 0
        assert extract_timepoint("random_file.txt") == 0

    def test_extract_timepoint_full_path(self):
        """Test extraction from full file paths."""
        path = "/data/experiment/pos1_T025.tif"
        assert extract_timepoint(path) == 25


@pytest.mark.unit
class TestTiffMetadata:
    """Test TIFF metadata extraction."""

    def test_get_metadata_3d_stack(self):
        """Test metadata from 3D TIFF stack."""
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            # Create 3D test stack
            data = np.random.randint(0, 1000, (10, 100, 120), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            shape, dtype = get_tiff_metadata(tmp_path)
            assert shape == (10, 100, 120)
            assert dtype == np.uint16
        finally:
            os.unlink(tmp_path)

    def test_get_metadata_2d_image(self):
        """Test metadata from 2D TIFF image."""
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            # Create 2D test image
            data = np.random.randint(0, 1000, (100, 120), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            shape, dtype = get_tiff_metadata(tmp_path)
            assert shape == (100, 120)
            assert dtype == np.uint16
        finally:
            os.unlink(tmp_path)

    def test_get_metadata_fallback(self):
        """Test fallback when file unreadable."""
        shape, dtype = get_tiff_metadata("/nonexistent/file.tif")
        # Should return fallback dimensions
        assert shape == (101, 1400, 1640)
        assert dtype == np.uint16


@pytest.mark.unit
class TestFileAlignment:
    """Test alignment of raw and mask files."""

    def test_validate_alignment_perfect(self):
        """Test alignment with perfect timepoint match."""
        raw_files = [
            "pos1_T001.tif",
            "pos1_T002.tif",
            "pos1_T003.tif",
        ]
        mask_files = [
            "pos1_T001_tracked.tif",
            "pos1_T002_tracked.tif",
            "pos1_T003_tracked.tif",
        ]

        aligned_raw, aligned_masks = validate_file_alignment(raw_files, mask_files)

        assert len(aligned_raw) == 3
        assert len(aligned_masks) == 3
        assert aligned_raw == raw_files
        assert aligned_masks == mask_files

    def test_validate_alignment_partial(self):
        """Test alignment with partial timepoint overlap."""
        raw_files = [
            "pos1_T001.tif",
            "pos1_T002.tif",
            "pos1_T003.tif",
            "pos1_T004.tif",
        ]
        mask_files = [
            "pos1_T001_tracked.tif",
            "pos1_T003_tracked.tif",  # T002 missing
        ]

        aligned_raw, aligned_masks = validate_file_alignment(raw_files, mask_files)

        # Should only include T001 and T003
        assert len(aligned_raw) == 2
        assert len(aligned_masks) == 2
        assert "T001" in aligned_raw[0]
        assert "T003" in aligned_raw[1]

    def test_validate_alignment_no_overlap(self):
        """Test alignment with no common timepoints."""
        raw_files = ["pos1_T001.tif", "pos1_T002.tif"]
        mask_files = ["pos1_T010_tracked.tif", "pos1_T020_tracked.tif"]

        with pytest.raises(ValueError, match="No common timepoints"):
            validate_file_alignment(raw_files, mask_files)

    def test_validate_alignment_empty_lists(self):
        """Test alignment with empty file lists."""
        raw_files = ["pos1_T001.tif"]
        mask_files = []

        # Empty list causes min/max to fail on empty sequence
        with pytest.raises(ValueError):
            validate_file_alignment(raw_files, mask_files)


@pytest.mark.unit
class TestLazyStackCreation:
    """Test Dask lazy stack creation.

    Note: Full integration tests require actual TIFF files and are memory-intensive.
    These tests focus on the logic and error handling.
    """

    def test_create_lazy_stack_empty_list(self):
        """Test that empty file list returns None."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        result = create_lazy_stack([])
        assert result is None

    def test_create_lazy_stack_metadata_extraction(self):
        """Test that metadata is extracted before creating stack."""
        from bfs2.visualization.dask_loaders import create_lazy_stack

        # Create temporary test file
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            data = np.random.randint(0, 1000, (5, 50, 60), dtype=np.uint16)
            tifffile.imwrite(tmp.name, data)
            tmp_path = tmp.name

        try:
            # Test that it can at least start creating the stack
            # (actual computation would require compute() call)
            result = create_lazy_stack([tmp_path])
            assert result is not None
            assert hasattr(result, "shape")
            assert hasattr(result, "dtype")
            # Should be (T=1, Z=5, Y=50, X=60)
            assert result.shape[0] == 1  # One timepoint
            assert result.shape[1] == 5  # Z dimension
        finally:
            os.unlink(tmp_path)


@pytest.mark.unit
class TestUnusualShapeWarning:
    """Test that the unusual-shape warning is throttled to once per shape (F78)."""

    def setup_method(self):
        """Reset the module-level warned-shapes set before each test."""
        import bfs2.visualization.dask_loaders as dl

        dl._warned_unusual_shapes.clear()

    def test_warn_unusual_shape_once_first_call_warns(self, capsys):
        """Test that the first call for a shape emits the warning."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        emitted = _warn_unusual_shape_once((500, 100, 100))

        assert emitted is True
        captured = capsys.readouterr()
        assert "unusual shape" in captured.out
        assert "(500, 100, 100)" in captured.out

    def test_warn_unusual_shape_once_repeat_suppressed(self, capsys):
        """Test that two reads of the same shape warn only once."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        first = _warn_unusual_shape_once((500, 100, 100))
        capsys.readouterr()  # drop first warning output
        second = _warn_unusual_shape_once((500, 100, 100))

        assert first is True
        assert second is False
        captured = capsys.readouterr()
        assert captured.out == ""  # no second warning

    def test_warn_unusual_shape_once_distinct_shapes_each_warn(self, capsys):
        """Test that distinct shapes each get their own single warning."""
        from bfs2.visualization.dask_loaders import _warn_unusual_shape_once

        first = _warn_unusual_shape_once((500, 100, 100))
        second = _warn_unusual_shape_once((600, 100, 100))

        assert first is True
        assert second is True
        captured = capsys.readouterr()
        assert captured.out.count("unusual shape") == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
