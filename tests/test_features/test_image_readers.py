"""
Unit tests for bfs2.features.image_readers and related helpers.

Tests per-channel TIFF detection, channel-aware file finding,
and RawReader/MaskReader loading behavior.
"""

import numpy as np
import pytest
import tifffile

from bfs2.features.image_utils import (
    _extract_channel_from_filename,
    detect_per_channel_files,
    find_channel_file_in_glob,
    load_plain_tiff_zyx,
)

# ---------------------------------------------------------------------------
# _extract_channel_from_filename
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExtractChannelFromFilename:
    """Test channel index extraction from filenames."""

    def test_basic_c0(self):
        assert _extract_channel_from_filename("data_C0_T0001.tif") == 0

    def test_basic_c1(self):
        assert _extract_channel_from_filename("data_C1_T0001.tif") == 1

    def test_padded_zeros(self):
        assert _extract_channel_from_filename("data_C00_T0001.tif") == 0

    def test_two_digit_channel(self):
        assert _extract_channel_from_filename("data_C12_T0001.tif") == 12

    def test_case_insensitive(self):
        assert _extract_channel_from_filename("data_c2_T0001.tif") == 2

    def test_no_channel(self):
        assert _extract_channel_from_filename("data_T0001.tif") is None

    def test_avoid_partial_match(self):
        """Letters preceding C should prevent match (e.g. 'ABC0')."""
        assert _extract_channel_from_filename("ABC0_T0001.tif") is None

    def test_channel_after_underscore(self):
        assert _extract_channel_from_filename("scene_S0_C3_T0001.tif") == 3


# ---------------------------------------------------------------------------
# detect_per_channel_files
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDetectPerChannelFiles:
    """Test detection of per-channel file sets in a directory."""

    def test_multi_channel_detected(self, tmp_path):
        """Two channel files for same timepoint → True."""
        _write_tiff(tmp_path / "data_C0_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        _write_tiff(tmp_path / "data_C1_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        assert detect_per_channel_files(str(tmp_path), "*.tif", 1) is True

    def test_single_channel_not_detected(self, tmp_path):
        """Only one channel file → False."""
        _write_tiff(tmp_path / "data_C0_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        assert detect_per_channel_files(str(tmp_path), "*.tif", 1) is False

    def test_no_channel_indicator(self, tmp_path):
        """Files without channel indicators → False."""
        _write_tiff(tmp_path / "data_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        assert detect_per_channel_files(str(tmp_path), "*.tif", 1) is False

    def test_wrong_timepoint_not_counted(self, tmp_path):
        """Channels at different timepoints don't count as multi-channel."""
        _write_tiff(tmp_path / "data_C0_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        _write_tiff(tmp_path / "data_C1_T0002.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        assert detect_per_channel_files(str(tmp_path), "*.tif", 1) is False


# ---------------------------------------------------------------------------
# find_channel_file_in_glob
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFindChannelFileInGlob:
    """Test channel-specific file finding from glob patterns."""

    def test_finds_correct_channel(self, tmp_path):
        c0 = tmp_path / "data_C0_T0001.tif"
        c1 = tmp_path / "data_C1_T0001.tif"
        _write_tiff(c0, np.zeros((3, 4, 4), dtype=np.uint16))
        _write_tiff(c1, np.zeros((3, 4, 4), dtype=np.uint16))

        result0 = find_channel_file_in_glob(str(tmp_path), "*.tif", 1, 0)
        result1 = find_channel_file_in_glob(str(tmp_path), "*.tif", 1, 1)
        assert result0 == str(c0)
        assert result1 == str(c1)

    def test_returns_none_for_missing_channel(self, tmp_path):
        _write_tiff(tmp_path / "data_C0_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        result = find_channel_file_in_glob(str(tmp_path), "*.tif", 1, 1)
        assert result is None

    def test_returns_none_for_missing_timepoint(self, tmp_path):
        _write_tiff(tmp_path / "data_C0_T0001.tif", np.zeros((3, 4, 4), dtype=np.uint16))
        result = find_channel_file_in_glob(str(tmp_path), "*.tif", 999, 0)
        assert result is None


# ---------------------------------------------------------------------------
# load_plain_tiff_zyx
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadPlainTiffZyx:
    """Test direct TIFF loading bypassing BioImage."""

    def test_3d_input(self, tmp_path):
        data = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
        path = tmp_path / "vol.tif"
        _write_tiff(path, data)
        result = load_plain_tiff_zyx(str(path))
        assert result.shape == (2, 3, 4)
        np.testing.assert_array_equal(result, data)

    def test_2d_input_gets_z_dim(self, tmp_path):
        data = np.arange(12, dtype=np.uint16).reshape(3, 4)
        path = tmp_path / "plane.tif"
        _write_tiff(path, data)
        result = load_plain_tiff_zyx(str(path))
        assert result.shape == (1, 3, 4)

    def test_4d_singleton_squeezed(self, tmp_path):
        data = np.arange(24, dtype=np.uint16).reshape(1, 2, 3, 4)
        path = tmp_path / "vol4d.tif"
        _write_tiff(path, data)
        result = load_plain_tiff_zyx(str(path))
        assert result.shape == (2, 3, 4)

    def test_5d_multiple_singletons_squeezed(self, tmp_path):
        data = np.arange(24, dtype=np.uint16).reshape(1, 1, 2, 3, 4)
        path = tmp_path / "vol5d.tif"
        _write_tiff(path, data)
        result = load_plain_tiff_zyx(str(path))
        assert result.shape == (2, 3, 4)


# ---------------------------------------------------------------------------
# RawReader integration tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRawReaderPerChannelDir:
    """Integration test: RawReader loads correct channel from per-channel TIFFs."""

    def test_loads_different_data_per_channel(self, tmp_path):
        """C0 and C1 files with different data must return different arrays."""
        from bfs2.features.image_readers import RawReader

        c0_data = np.full((2, 4, 4), 100, dtype=np.uint16)
        c1_data = np.full((2, 4, 4), 200, dtype=np.uint16)
        _write_tiff(tmp_path / "scene_C0_T0001.tif", c0_data)
        _write_tiff(tmp_path / "scene_C1_T0001.tif", c1_data)

        reader = RawReader(
            raw=str(tmp_path),
            raw_pattern="*.tif",
            norm="none",
            p_low=1.0,
            p_high=99.0,
        )

        img0 = reader.get_channel(t=1, channel=0)
        img1 = reader.get_channel(t=1, channel=1)

        np.testing.assert_array_almost_equal(img0, 100.0)
        np.testing.assert_array_almost_equal(img1, 200.0)


@pytest.mark.unit
class TestRawReaderSingleChannelDir:
    """Regression: single-channel dir still works (only C0 files)."""

    def test_single_channel_loads_c0(self, tmp_path):
        from bfs2.features.image_readers import RawReader

        data = np.full((2, 4, 4), 42, dtype=np.uint16)
        _write_tiff(tmp_path / "scene_T0001.tif", data)

        reader = RawReader(
            raw=str(tmp_path),
            raw_pattern="*.tif",
            norm="none",
            p_low=1.0,
            p_high=99.0,
        )

        img = reader.get_channel(t=1, channel=0)
        np.testing.assert_array_almost_equal(img, 42.0)


@pytest.mark.unit
class TestMaskReaderPlainTiff:
    """MaskReader loads plain TIFFs without BioImage XML warnings."""

    def test_loads_mask(self, tmp_path):
        from bfs2.features.image_readers import MaskReader

        mask = np.array([[[0, 1, 1], [2, 2, 0]]], dtype=np.int32)
        _write_tiff(tmp_path / "mask_T0001_cp_masks.tif", mask)

        reader = MaskReader(
            masks=str(tmp_path),
            mask_pattern="*_cp_masks*.tif",
        )
        result = reader.get(t=1)
        assert result.dtype == np.int32
        np.testing.assert_array_equal(result, mask)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_tiff(path, data: np.ndarray) -> None:
    """Write a numpy array as a plain TIFF file."""
    tifffile.imwrite(str(path), data)
