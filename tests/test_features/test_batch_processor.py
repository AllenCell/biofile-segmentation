"""Tests for bfs2.features.batch_processor module."""

import pandas as pd
import pytest

from bfs2.features.batch_processor import (
    _coalesce_duplicate_rows_by_keys,
    _normalize_gpu_devices,
    _sanitize_metric_list,
    parse_channels,
    parse_gpu_metrics,
)


class TestSanitizeMetricList:
    """Tests for _sanitize_metric_list function."""

    def test_empty_string_returns_fallback(self):
        """Test that empty string returns fallback value."""
        result = _sanitize_metric_list("", {"voxels", "int_mean"}, "voxels")
        assert result == "voxels"

    def test_none_returns_fallback(self):
        """Test that None returns fallback value."""
        result = _sanitize_metric_list(None, {"voxels", "int_mean"}, "voxels")
        assert result == "voxels"

    def test_valid_comma_separated(self):
        """Test valid comma-separated metrics."""
        result = _sanitize_metric_list("voxels,int_mean,centroid", {"voxels", "int_mean", "centroid", "bbox"}, "voxels")
        assert result == "voxels,int_mean,centroid"

    def test_filters_invalid_metrics(self):
        """Test that invalid metrics are filtered out."""
        result = _sanitize_metric_list("voxels,invalid,int_mean", {"voxels", "int_mean", "centroid"}, "voxels")
        assert result == "voxels,int_mean"

    def test_stringified_list_format(self):
        """Test handling of stringified list format."""
        result = _sanitize_metric_list("['voxels', 'int_mean']", {"voxels", "int_mean", "centroid"}, "voxels")
        assert result == "voxels,int_mean"

    def test_extra_whitespace(self):
        """Test handling of extra whitespace."""
        result = _sanitize_metric_list(" voxels , int_mean , centroid ", {"voxels", "int_mean", "centroid"}, "voxels")
        assert result == "voxels,int_mean,centroid"

    def test_extra_quotes_and_brackets(self):
        """Test removal of extra quotes and brackets."""
        result = _sanitize_metric_list("'voxels','int_mean'", {"voxels", "int_mean", "centroid"}, "voxels")
        assert result == "voxels,int_mean"

    def test_all_invalid_returns_fallback(self):
        """Test that all invalid metrics returns fallback."""
        result = _sanitize_metric_list("invalid1,invalid2", {"voxels", "int_mean"}, "voxels,int_mean")
        assert result == "voxels,int_mean"

    def test_malformed_list_returns_fallback(self):
        """Test that malformed list syntax returns fallback."""
        result = _sanitize_metric_list(
            "['voxels', 'int_mean'",  # Missing closing bracket
            {"voxels", "int_mean"},
            "voxels",
        )
        assert result == "voxels"


class TestCoalesceDuplicateRowsByKeys:
    """Tests for duplicate key row coalescing helper."""

    def test_coalesces_sparse_duplicate_rows(self):
        """Rows with same key should collapse using first non-null per column."""
        df = pd.DataFrame(
            [
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "10",
                    "cp_NumberOfNeighbors_C0_cell": 3.0,
                    "cp_PercentTouching_C0_cell": 0.25,
                    "cp_Intensity_MeanIntensity_C0_cell": None,
                },
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "10",
                    "cp_NumberOfNeighbors_C0_cell": None,
                    "cp_PercentTouching_C0_cell": None,
                    "cp_Intensity_MeanIntensity_C0_cell": 123.4,
                },
            ]
        )

        out = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(out) == 1
        row = out.iloc[0]
        assert row["cp_NumberOfNeighbors_C0_cell"] == 3.0
        assert row["cp_PercentTouching_C0_cell"] == 0.25
        assert row["cp_Intensity_MeanIntensity_C0_cell"] == 123.4

    def test_no_duplicates_keeps_shape(self):
        """Unique keys should be returned unchanged in row count."""
        df = pd.DataFrame(
            [
                {"scene_id": "S1", "timepoint": "1", "object_id": "1", "v": 1.0},
                {"scene_id": "S1", "timepoint": "1", "object_id": "2", "v": 2.0},
            ]
        )
        out = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(out) == 2

    def test_coalesces_four_way_cp_split_rows(self):
        """Four partial CP rows for one key should collapse to one complete row."""
        df = pd.DataFrame(
            [
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "1",
                    "gpu_int_mean_C0_nuclei": 10.0,
                    "cp_Intensity_MeanIntensity_C0_nuclei": 1.1,
                    "cp_NumberOfNeighbors_C0_nuclei": 2.0,
                },
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "1",
                    "gpu_int_mean_C0_nuclei": 10.0,
                    "cp_Intensity_MeanIntensity_C1_nuclei": 1.2,
                    "cp_NumberOfNeighbors_C1_nuclei": 3.0,
                },
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "1",
                    "gpu_int_mean_C0_nuclei": 10.0,
                    "cp_Intensity_MeanIntensity_C0_cell": 2.1,
                    "cp_NumberOfNeighbors_C0_cell": 4.0,
                },
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": "1",
                    "gpu_int_mean_C0_nuclei": 10.0,
                    "cp_Intensity_MeanIntensity_C1_cell": 2.2,
                    "cp_NumberOfNeighbors_C1_cell": 5.0,
                    "cp_PercentTouching_C1_cell": 0.25,
                },
            ]
        )

        out = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(out) == 1
        row = out.iloc[0]
        assert row["cp_Intensity_MeanIntensity_C0_nuclei"] == 1.1
        assert row["cp_Intensity_MeanIntensity_C1_nuclei"] == 1.2
        assert row["cp_Intensity_MeanIntensity_C0_cell"] == 2.1
        assert row["cp_Intensity_MeanIntensity_C1_cell"] == 2.2
        assert row["cp_NumberOfNeighbors_C0_nuclei"] == 2.0
        assert row["cp_NumberOfNeighbors_C1_nuclei"] == 3.0
        assert row["cp_NumberOfNeighbors_C0_cell"] == 4.0
        assert row["cp_NumberOfNeighbors_C1_cell"] == 5.0
        assert row["cp_PercentTouching_C1_cell"] == 0.25


class TestNormalizeGpuDevices:
    """Tests for GPU device normalization helper."""

    def test_none_uses_fallback(self):
        """None input should return single fallback device."""
        assert _normalize_gpu_devices(None, fallback=2) == [2]

    def test_deduplicates_and_filters_invalid_values(self):
        """Negative/invalid IDs are dropped; order-preserving dedupe is applied."""
        assert _normalize_gpu_devices([0, 1, 1, -1, "2", "x"], fallback=0) == [0, 1, 2]


@pytest.mark.unit
class TestParseChannels:
    """Tests for parse_channels function."""

    def test_single_channel(self):
        """Test parsing single channel."""
        assert parse_channels("0") == [0]
        assert parse_channels("2") == [2]

    def test_comma_separated_channels(self):
        """Test parsing comma-separated channels."""
        assert parse_channels("0,1,3") == [0, 1, 3]
        assert parse_channels("2,0,1") == [2, 0, 1]

    def test_channel_range(self):
        """Test parsing channel range."""
        assert parse_channels("0-2") == [0, 1, 2]
        assert parse_channels("1-4") == [1, 2, 3, 4]

    def test_reversed_range(self):
        """Test parsing reversed range (normalized)."""
        assert parse_channels("2-0") == [0, 1, 2]
        assert parse_channels("4-1") == [1, 2, 3, 4]

    def test_mixed_range_and_single(self):
        """Test mixing ranges and single channels."""
        assert parse_channels("0-2,5") == [0, 1, 2, 5]
        assert parse_channels("1,3-5,7") == [1, 3, 4, 5, 7]

    def test_removes_duplicates(self):
        """Test that duplicates are removed while preserving order."""
        assert parse_channels("0,1,0") == [0, 1]
        assert parse_channels("0-2,1") == [0, 1, 2]
        assert parse_channels("2-0,1") == [0, 1, 2]

    def test_whitespace_handling(self):
        """Test handling of whitespace."""
        assert parse_channels(" 0 , 1 , 2 ") == [0, 1, 2]
        assert parse_channels("0 - 2") == [0, 1, 2]

    def test_empty_parts_ignored(self):
        """Test that empty parts are ignored."""
        assert parse_channels("0,,1") == [0, 1]
        assert parse_channels(",0,1,") == [0, 1]

    def test_preserves_order(self):
        """Test that order is preserved for non-duplicates."""
        result = parse_channels("5,2,8,1")
        assert result == [5, 2, 8, 1]


@pytest.mark.unit
class TestParseGpuMetrics:
    """Tests for parse_gpu_metrics function."""

    def test_single_metric(self):
        """Test parsing single metric."""
        result = parse_gpu_metrics("voxels")
        assert result == ["voxels"]

    def test_comma_separated_metrics(self):
        """Test parsing comma-separated metrics."""
        result = parse_gpu_metrics("voxels,int_mean,centroid")
        assert result == ["voxels", "int_mean", "centroid"]

    def test_invalid_metric_raises_systemexit(self):
        """Test that invalid metrics raise SystemExit."""
        with pytest.raises(SystemExit):
            parse_gpu_metrics("voxels,invalid_metric,int_mean")

    def test_whitespace_handling(self):
        """Test handling of whitespace."""
        result = parse_gpu_metrics(" voxels , int_mean ")
        assert result == ["voxels", "int_mean"]

    def test_all_valid_metrics(self):
        """Test all valid GPU metrics."""
        valid_metrics = "voxels,int_mean,int_std,min,max,centroid,bbox"
        result = parse_gpu_metrics(valid_metrics)
        assert len(result) == 7
        assert result == ["voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"]

    def test_empty_string_returns_defaults(self):
        """Test empty string returns default metrics."""
        result = parse_gpu_metrics("")
        assert result == ["voxels", "int_mean"]

    def test_whitespace_only_returns_defaults(self):
        """Test whitespace-only string returns defaults."""
        result = parse_gpu_metrics("   ")
        assert result == ["voxels", "int_mean"]

    def test_preserves_order(self):
        """Test that metric order is preserved."""
        result = parse_gpu_metrics("centroid,voxels,int_mean")
        assert result == ["centroid", "voxels", "int_mean"]
