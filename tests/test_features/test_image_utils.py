"""
Unit tests for bfs2.features.image_utils module.

Tests normalization, array conversion, and file path utilities.
"""

import pytest
import numpy as np

# Skip all tests in this module if required dependencies are not available
pytest.importorskip("scipy", reason="scipy not installed")

from bfs2.features.image_utils import (
    normalize,
    as_zyx_from_any,
    is_ome_tiff,
    is_plain_tiff,
    format_dir_path,
    _extract_timepoint_from_filename,
)


@pytest.mark.unit
class TestNormalize:
    """Test normalize() function with different modes."""

    def test_normalize_none(self):
        """Test 'none' mode preserves raw scale."""
        arr = np.array([10, 20, 30], dtype=np.uint16)
        result = normalize(arr, mode="none", p_low=1.0, p_high=99.0)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, [10.0, 20.0, 30.0])

    def test_normalize_minmax(self):
        """Test 'minmax' mode scales to [0, 1]."""
        arr = np.array([10, 20, 30], dtype=np.uint16)
        result = normalize(arr, mode="minmax", p_low=1.0, p_high=99.0)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, [0.0, 0.5, 1.0])

    def test_normalize_minmax_constant(self):
        """Test 'minmax' with constant array returns zeros."""
        arr = np.array([5, 5, 5], dtype=np.uint16)
        result = normalize(arr, mode="minmax", p_low=1.0, p_high=99.0)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, [0.0, 0.0, 0.0])

    def test_normalize_percentile(self):
        """Test 'percentile' mode."""
        arr = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        result = normalize(arr, mode="percentile", p_low=10.0, p_high=90.0)
        assert result.dtype == np.float32
        # 10th percentile = 10, 90th percentile = 90
        # Values should be scaled accordingly


@pytest.mark.unit
class TestAsZyxFromAny:
    """Test as_zyx_from_any() array conversion."""

    def test_2d_array(self):
        """Test 2D array gets singleton Z dimension."""
        arr = np.ones((100, 200), dtype=np.uint16)
        result = as_zyx_from_any(arr, "test.tif")
        assert result.shape == (1, 100, 200)

    def test_3d_array(self):
        """Test 3D array passes through unchanged."""
        arr = np.ones((10, 100, 200), dtype=np.uint16)
        result = as_zyx_from_any(arr, "test.tif")
        assert result.shape == (10, 100, 200)

    def test_4d_array_with_singletons(self):
        """Test 4D array with singleton leading dims."""
        arr = np.ones((1, 1, 10, 100, 200), dtype=np.uint16)
        result = as_zyx_from_any(arr, "test.tif")
        assert result.shape == (10, 100, 200)

    def test_4d_array_invalid(self):
        """Test 4D array with non-singleton leading dims raises error."""
        arr = np.ones((2, 3, 10, 100, 200), dtype=np.uint16)
        with pytest.raises(ValueError, match="leading dims"):
            as_zyx_from_any(arr, "test.tif")


@pytest.mark.unit
class TestFileTypeDetection:
    """Test TIFF type detection functions."""

    def test_is_ome_tiff(self):
        """Test OME-TIFF detection."""
        assert is_ome_tiff("data/image.ome.tif")
        assert is_ome_tiff("data/IMAGE.OME.TIFF")
        assert not is_ome_tiff("data/image.tif")
        assert not is_ome_tiff("data/image.nd2")

    def test_is_plain_tiff(self):
        """Test plain TIFF detection."""
        assert is_plain_tiff("data/image.tif")
        assert is_plain_tiff("data/IMAGE.TIFF")
        assert not is_plain_tiff("data/image.ome.tif")
        assert not is_plain_tiff("data/image.nd2")


@pytest.mark.unit
class TestFormatDirPath:
    """Test format_dir_path() pattern formatting."""

    def test_pattern_with_t(self):
        """Test pattern with {t} placeholder."""
        import os
        result = format_dir_path("/data", "volume_T{t:03d}.tif", t=5, c=None)
        expected = os.path.join("/data", "volume_T005.tif")
        assert result == expected

    def test_pattern_with_t_and_c(self):
        """Test pattern with {t} and {c} placeholders."""
        import os
        result = format_dir_path("/data", "T{t:03d}_C{c}.tif", t=5, c=2)
        expected = os.path.join("/data", "T005_C2.tif")
        assert result == expected

    def test_glob_with_timepoint_extraction(self, tmp_path):
        """Test glob mode extracts actual timepoints from filenames."""
        # Create files with non-sequential timepoints (T0 and T2, missing T1)
        for tp in [0, 2]:
            (tmp_path / f"data_T{tp}_tracked.tif").touch()

        # Should correctly find T0
        result = format_dir_path(str(tmp_path), "*_tracked.tif", t=0, c=None)
        assert "T0" in result

        # Should correctly find T2 (even though it's the second file)
        result = format_dir_path(str(tmp_path), "*_tracked.tif", t=2, c=None)
        assert "T2" in result

        # Should raise error for non-existent T1
        with pytest.raises(FileNotFoundError, match="Available timepoints.*0.*2"):
            format_dir_path(str(tmp_path), "*_tracked.tif", t=1, c=None)

    def test_glob_fallback_index_based(self, tmp_path):
        """Test glob mode falls back to index-based when no timepoint in filenames."""
        # Create files without timepoint patterns
        (tmp_path / "file_a.tif").touch()
        (tmp_path / "file_b.tif").touch()

        # Should use index-based access
        result = format_dir_path(str(tmp_path), "*.tif", t=0, c=None)
        assert "file_a.tif" in result

        result = format_dir_path(str(tmp_path), "*.tif", t=1, c=None)
        assert "file_b.tif" in result

        # Should raise error for out of range index
        with pytest.raises(FileNotFoundError, match="only 2 files found"):
            format_dir_path(str(tmp_path), "*.tif", t=2, c=None)


@pytest.mark.unit
class TestExtractTimepointFromFilename:
    """Test _extract_timepoint_from_filename() helper function."""

    def test_basic_patterns(self):
        """Test basic timepoint patterns."""
        assert _extract_timepoint_from_filename("data_T0_tracked.tif") == 0
        assert _extract_timepoint_from_filename("data_T2_tracked.tif") == 2
        assert _extract_timepoint_from_filename("data_T123.tif") == 123

    def test_padded_zeros(self):
        """Test timepoints with zero padding."""
        assert _extract_timepoint_from_filename("data_T00_tracked.tif") == 0
        assert _extract_timepoint_from_filename("data_T02_tracked.tif") == 2
        assert _extract_timepoint_from_filename("data_T0001.tif") == 1

    def test_case_insensitive(self):
        """Test case insensitive matching."""
        assert _extract_timepoint_from_filename("data_t5.tif") == 5
        assert _extract_timepoint_from_filename("DATA_T5.TIF") == 5

    def test_no_timepoint(self):
        """Test files without timepoint patterns."""
        assert _extract_timepoint_from_filename("no_timepoint.tif") is None
        assert _extract_timepoint_from_filename("file.tif") is None

    def test_avoid_partial_matches(self):
        """Test that partial matches (like ATTN) don't match."""
        # "ATTN" should not match T as a timepoint marker
        assert _extract_timepoint_from_filename("ATTN_file.tif") is None
        # But _T1 should match
        assert _extract_timepoint_from_filename("ATTN_T1_file.tif") == 1

    def test_at_start_of_filename(self):
        """Test T at start of filename."""
        assert _extract_timepoint_from_filename("T10_mask.tif") == 10

    def test_digit_before_t(self):
        """Test digit before T still matches."""
        assert _extract_timepoint_from_filename("1T2file.tif") == 2
        assert _extract_timepoint_from_filename("_T0_tracked.tif") == 0
