"""Tests for bfs2/tracking/file_utils.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.tracking.file_utils import (
    MaskStatistics,
    analyze_mask_population,
    estimate_search_radius,
    extract_timepoint_from_filename,
    find_mask_files,
    group_files_by_position_and_channel,
    load_single_mask,
    parse_filename,
    sort_files_by_timepoint,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_2d_mask(shape: tuple[int, int] = (64, 64), n_objects: int = 3) -> np.ndarray:
    """Create a simple 2D labeled mask with non-overlapping square objects."""
    mask = np.zeros(shape, dtype=np.uint16)
    size = 8
    for i in range(n_objects):
        r = 4 + i * (size + 4)
        c = 4 + i * (size + 4)
        if r + size < shape[0] and c + size < shape[1]:
            mask[r : r + size, c : c + size] = i + 1
    return mask


def _make_3d_mask(shape: tuple[int, int, int] = (8, 64, 64), n_objects: int = 2) -> np.ndarray:
    """Create a simple 3D labeled mask with non-overlapping box objects."""
    mask = np.zeros(shape, dtype=np.uint16)
    size_z, size_yx = 4, 10
    for i in range(n_objects):
        z0 = min(i * (size_z + 1), shape[0] - size_z)
        r = 4 + i * (size_yx + 4)
        c = 4 + i * (size_yx + 4)
        if r + size_yx < shape[1] and c + size_yx < shape[2]:
            mask[z0 : z0 + size_z, r : r + size_yx, c : c + size_yx] = i + 1
    return mask


def _save_mask(path: Path, mask: np.ndarray) -> None:
    tifffile.imwrite(str(path), mask)


# ---------------------------------------------------------------------------
# parse_filename
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParseFilename:
    def test_full_format_returns_all_fields(self):
        result = parse_filename("3500006851_B3_P0_C2_T001_cp_masks.tif")
        assert result is not None
        assert result["position"] == "P0"
        assert result["channel"] == "C2"
        assert result["timepoint"] == 1
        assert result["full_position"] == "3500006851_B3_P0"

    def test_full_format_lowercase_t(self):
        result = parse_filename("3500006851_B3_P0_C2_t005_cp_masks.tif")
        assert result is not None
        assert result["timepoint"] == 5

    def test_standard_format_without_position_channel(self):
        result = parse_filename("mydata_T005_cp_masks.tif")
        assert result is not None
        assert result["position"] == "P0"
        assert result["channel"] == "C0"
        assert result["timepoint"] == 5

    def test_scene_based_filename(self):
        result = parse_filename("experiment_S1_C1_T003_cp_masks.tif")
        assert result is not None
        assert result["position"] == "S1"
        assert result["channel"] == "C1"
        assert result["timepoint"] == 3

    def test_simple_numeric_fallback(self):
        result = parse_filename("mask_001.tif")
        assert result is not None
        assert result["timepoint"] == 1

    def test_invalid_filename_returns_none(self):
        result = parse_filename("no_tp.tif")
        assert result is None

    def test_without_extension(self):
        result = parse_filename("3500006851_B3_P0_C2_T010_cp_masks")
        assert result is not None
        assert result["timepoint"] == 10

    def test_position_only_no_scene(self):
        result = parse_filename("data_P2_T007_cp_masks.tif")
        assert result is not None
        assert result["position"] == "P2"
        assert result["timepoint"] == 7


# ---------------------------------------------------------------------------
# extract_timepoint_from_filename
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExtractTimepointFromFilename:
    def test_uppercase_t_pattern(self):
        assert extract_timepoint_from_filename("data_T001_cp_masks.tif") == 1

    def test_lowercase_t_pattern(self):
        assert extract_timepoint_from_filename("data_t042_cp_masks.tif") == 42

    def test_time_pattern(self):
        assert extract_timepoint_from_filename("data_time003_cp_masks.tif") == 3

    def test_three_digit_fallback(self):
        assert extract_timepoint_from_filename("data_005_cp_masks.tif") == 5

    def test_no_timepoint_returns_none(self):
        assert extract_timepoint_from_filename("notp.tif") is None

    def test_multi_digit_timepoint(self):
        assert extract_timepoint_from_filename("data_T0123_cp_masks.tif") == 123


# ---------------------------------------------------------------------------
# sort_files_by_timepoint
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSortFilesByTimepoint:
    def test_sorts_ascending(self):
        files = [
            "/data/mask_T003_cp_masks.tif",
            "/data/mask_T001_cp_masks.tif",
            "/data/mask_T002_cp_masks.tif",
        ]
        result = sort_files_by_timepoint(files)
        assert result == [
            "/data/mask_T001_cp_masks.tif",
            "/data/mask_T002_cp_masks.tif",
            "/data/mask_T003_cp_masks.tif",
        ]

    def test_mixed_patterns(self):
        files = [
            "/data/mask_t010_cp_masks.tif",
            "/data/mask_T002_cp_masks.tif",
        ]
        result = sort_files_by_timepoint(files)
        assert result[0].endswith("T002_cp_masks.tif")
        assert result[1].endswith("t010_cp_masks.tif")

    def test_empty_list(self):
        assert sort_files_by_timepoint([]) == []

    def test_unparseable_files_sort_to_front(self):
        files = ["/data/mask_T005.tif", "/data/notp.tif"]
        result = sort_files_by_timepoint(files)
        assert result[0] == "/data/notp.tif"


# ---------------------------------------------------------------------------
# group_files_by_position_and_channel
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGroupFilesByPositionAndChannel:
    def test_groups_same_position_channel(self):
        files = [
            "data_P0_C1_T002_cp_masks.tif",
            "data_P0_C1_T001_cp_masks.tif",
        ]
        grouped = group_files_by_position_and_channel(files)
        assert len(grouped) == 1
        key = list(grouped.keys())[0]
        assert key[1] == "C1"
        # Should be sorted by timepoint
        assert grouped[key][0][1] == 1
        assert grouped[key][1][1] == 2

    def test_multiple_positions_and_channels(self):
        files = [
            "exp_P0_C0_T001_cp_masks.tif",
            "exp_P0_C1_T001_cp_masks.tif",
            "exp_P1_C0_T001_cp_masks.tif",
        ]
        grouped = group_files_by_position_and_channel(files)
        assert len(grouped) == 3

    def test_unparseable_files_skipped(self):
        files = ["notp.tif", "exp_P0_C0_T001_cp_masks.tif"]
        grouped = group_files_by_position_and_channel(files)
        assert len(grouped) == 1


# ---------------------------------------------------------------------------
# load_single_mask
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadSingleMask:
    def test_loads_uint16_mask(self, tmp_path: Path):
        mask = _make_2d_mask()
        path = tmp_path / "mask.tif"
        _save_mask(path, mask)

        result = load_single_mask(str(path))
        assert result is not None
        assert result.dtype == np.uint16
        np.testing.assert_array_equal(result, mask)

    def test_converts_non_uint16_to_uint16(self, tmp_path: Path):
        mask = _make_2d_mask().astype(np.int32)
        path = tmp_path / "mask_int32.tif"
        _save_mask(path, mask)

        result = load_single_mask(str(path), debug_mode=True)
        assert result is not None
        assert result.dtype == np.uint16

    def test_nonexistent_file_returns_none(self, tmp_path: Path):
        result = load_single_mask(str(tmp_path / "does_not_exist.tif"))
        assert result is None

    def test_3d_mask(self, tmp_path: Path):
        mask = _make_3d_mask()
        path = tmp_path / "mask3d.tif"
        _save_mask(path, mask)

        result = load_single_mask(str(path))
        assert result is not None
        assert result.shape == mask.shape


# ---------------------------------------------------------------------------
# estimate_search_radius
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEstimateSearchRadius:
    def test_returns_float(self, tmp_path: Path):
        mask = _make_2d_mask(n_objects=3)
        paths = []
        for i in range(3):
            p = tmp_path / f"mask_T{i:03d}_cp_masks.tif"
            _save_mask(p, mask)
            paths.append(str(p))

        radius = estimate_search_radius(paths, sample_size=3)
        assert isinstance(radius, float)
        assert radius > 0

    def test_default_fallback_on_empty_list(self):
        radius = estimate_search_radius([])
        assert radius == 20.0

    def test_default_fallback_on_bad_files(self, tmp_path: Path):
        bad = tmp_path / "bad.tif"
        bad.write_text("not a tif")
        radius = estimate_search_radius([str(bad)])
        assert radius == 20.0

    def test_with_anisotropy_ratio(self, tmp_path: Path):
        mask = _make_3d_mask(n_objects=2)
        p = tmp_path / "mask3d_T001_cp_masks.tif"
        _save_mask(p, mask)

        radius = estimate_search_radius([str(p)], sample_size=1, anisotropy_ratio=3.0)
        assert isinstance(radius, float)
        assert radius > 0

    def test_sample_size_limits_files(self, tmp_path: Path):
        mask = _make_2d_mask(n_objects=2)
        paths = []
        for i in range(10):
            p = tmp_path / f"mask_T{i:03d}_cp_masks.tif"
            _save_mask(p, mask)
            paths.append(str(p))

        # sample_size=2 should only read 2 files
        radius = estimate_search_radius(paths, sample_size=2)
        assert isinstance(radius, float)
        assert radius > 0


# ---------------------------------------------------------------------------
# find_mask_files
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFindMaskFiles:
    def test_finds_mask_files(self, tmp_path: Path):
        for i in range(3):
            (tmp_path / f"data_T{i:03d}_cp_masks.tif").touch()
        (tmp_path / "other.txt").touch()

        result = find_mask_files(tmp_path)
        assert len(result) == 3

    def test_recursive_search(self, tmp_path: Path):
        sub = tmp_path / "scene_S0"
        sub.mkdir()
        (sub / "data_T001_cp_masks.tif").touch()
        (tmp_path / "data_T002_cp_masks.tif").touch()

        result = find_mask_files(tmp_path, recursive=True)
        assert len(result) == 2

    def test_non_recursive_search(self, tmp_path: Path):
        sub = tmp_path / "scene_S0"
        sub.mkdir()
        (sub / "data_T001_cp_masks.tif").touch()
        (tmp_path / "data_T002_cp_masks.tif").touch()

        result = find_mask_files(tmp_path, recursive=False)
        assert len(result) == 1

    def test_channel_filter_int(self, tmp_path: Path):
        (tmp_path / "data_C0_T001_cp_masks.tif").touch()
        (tmp_path / "data_C1_T001_cp_masks.tif").touch()
        (tmp_path / "data_C1_T002_cp_masks.tif").touch()

        result = find_mask_files(tmp_path, channel_filter=1)
        assert len(result) == 2

    def test_channel_filter_string(self, tmp_path: Path):
        (tmp_path / "data_C0_T001_cp_masks.tif").touch()
        (tmp_path / "data_C1_T001_cp_masks.tif").touch()

        result = find_mask_files(tmp_path, channel_filter="C1")
        assert len(result) == 1

    def test_nonexistent_directory_returns_empty(self, tmp_path: Path):
        result = find_mask_files(tmp_path / "nonexistent")
        assert result == []

    def test_file_path_returns_empty(self, tmp_path: Path):
        f = tmp_path / "file.txt"
        f.touch()
        result = find_mask_files(f)
        assert result == []

    def test_returns_sorted(self, tmp_path: Path):
        (tmp_path / "b_T002_cp_masks.tif").touch()
        (tmp_path / "a_T001_cp_masks.tif").touch()

        result = find_mask_files(tmp_path)
        assert result[0].name < result[1].name


# ---------------------------------------------------------------------------
# analyze_mask_population
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAnalyzeMaskPopulation:
    def test_returns_mask_statistics(self, tmp_path: Path):
        mask = _make_2d_mask(n_objects=3)
        paths = []
        for i in range(3):
            p = tmp_path / f"mask_T{i:03d}_cp_masks.tif"
            _save_mask(p, mask)
            paths.append(str(p))

        stats = analyze_mask_population(paths, sample_size=3)
        assert isinstance(stats, MaskStatistics)
        assert stats.sample_files == 3
        assert stats.total_objects > 0
        assert stats.median_diameter > 0
        assert stats.recommended_search_radius > 0

    def test_empty_list_returns_defaults(self):
        stats = analyze_mask_population([])
        assert stats.sample_files == 0
        assert stats.total_objects == 0

    def test_3d_masks(self, tmp_path: Path):
        mask = _make_3d_mask(n_objects=2)
        p = tmp_path / "mask3d_T001_cp_masks.tif"
        _save_mask(p, mask)

        stats = analyze_mask_population([str(p)], sample_size=1)
        assert stats.is_3d is True
        assert stats.median_z_extent > 0

    def test_with_anisotropy_ratio(self, tmp_path: Path):
        mask = _make_3d_mask(n_objects=2)
        p = tmp_path / "mask3d_T001_cp_masks.tif"
        _save_mask(p, mask)

        stats = analyze_mask_population([str(p)], sample_size=1, anisotropy_ratio=3.0)
        assert stats.estimated_anisotropy_ratio == 3.0

    def test_bad_files_returns_defaults(self, tmp_path: Path):
        bad = tmp_path / "bad.tif"
        bad.write_text("not a tif")
        stats = analyze_mask_population([str(bad)])
        assert stats.total_objects == 0

    def test_objects_per_frame(self, tmp_path: Path):
        mask = _make_2d_mask(n_objects=3)
        p = tmp_path / "mask_T001_cp_masks.tif"
        _save_mask(p, mask)

        stats = analyze_mask_population([str(p)], sample_size=1)
        assert stats.objects_per_frame == pytest.approx(3.0)

    def test_volume_percentiles_populated(self, tmp_path: Path):
        mask = _make_2d_mask(n_objects=3)
        p = tmp_path / "mask_T001_cp_masks.tif"
        _save_mask(p, mask)

        stats = analyze_mask_population([str(p)], sample_size=1)
        assert "50th" in stats.volume_percentiles
        assert stats.volume_percentiles["50th"] > 0


# ---------------------------------------------------------------------------
# MaskStatistics
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMaskStatistics:
    def test_default_values(self):
        stats = MaskStatistics()
        assert stats.sample_files == 0
        assert stats.total_objects == 0
        assert stats.recommended_search_radius == 20.0
        assert stats.recommended_max_gap_distance == 40.0
        assert stats.is_3d is False
        assert stats.mask_shape == ()
        assert stats.volume_percentiles == {}
        assert stats.estimated_anisotropy_ratio is None

    def test_custom_values(self):
        stats = MaskStatistics(
            sample_files=5,
            total_objects=100,
            median_diameter=12.5,
            is_3d=True,
            mask_shape=(10, 256, 256),
        )
        assert stats.sample_files == 5
        assert stats.total_objects == 100
        assert stats.median_diameter == 12.5
        assert stats.is_3d is True
        assert stats.mask_shape == (10, 256, 256)
