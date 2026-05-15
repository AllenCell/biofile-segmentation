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
