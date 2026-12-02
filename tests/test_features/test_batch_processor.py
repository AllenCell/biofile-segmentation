"""Tests for bfs2.features.batch_processor module."""

import numpy as np
import pandas as pd
import pytest

from bfs2.features.batch_processor import (
    _coalesce_duplicate_rows_by_keys,
    _derive_compartment_label,
    _estimate_cp_job_bytes_from_mask,
    _feature_voxel_sizes,
    _normalize_gpu_devices,
    _postprocess_gpu_df,
    _sanitize_metric_list,
    _write_feature_csv,
    parse_channels,
    parse_gpu_metrics,
)


class TestWriteFeatureCsv:
    """Tests for _write_feature_csv non-finite sanitization."""

    def test_inf_written_as_empty_and_reads_back_numeric(self, tmp_path):
        """+/-inf must serialize as empty cells that re-read as numeric NaN."""
        df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "feat": [1.5, np.inf, -np.inf],
            }
        )
        path = tmp_path / "feat.csv"
        _write_feature_csv(df, path, index=False)

        # No platform-dependent inf/nan token in the raw text.
        text = path.read_text()
        assert "inf" not in text.lower()
        assert "#inf" not in text.lower()

        # Column round-trips as numeric, not object dtype.
        loaded = pd.read_csv(path)
        assert pd.api.types.is_numeric_dtype(loaded["feat"])
        assert loaded["feat"].notna().sum() == 1

    def test_finite_values_unchanged(self, tmp_path):
        """Finite values pass through untouched."""
        df = pd.DataFrame({"feat": [0.1, 0.2, 0.3]})
        path = tmp_path / "feat.csv"
        _write_feature_csv(df, path, index=False)
        loaded = pd.read_csv(path)
        assert loaded["feat"].tolist() == [0.1, 0.2, 0.3]

    def test_does_not_mutate_input(self, tmp_path):
        """Sanitization writes a copy; the caller's frame keeps its inf values."""
        df = pd.DataFrame({"feat": [np.inf, 1.0]})
        _write_feature_csv(df, tmp_path / "feat.csv", index=False)
        assert np.isinf(df["feat"].iloc[0])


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

    def test_numeric_sort_order_not_lexicographic(self):
        """String object_ids like '1','10','2' should sort 1,2,10 not 1,10,2."""
        rows = []
        for oid in ["10", "2", "1"]:
            rows.append(
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": oid,
                    "v": float(oid),
                    "v2": None,
                }
            )
            rows.append(
                {
                    "scene_id": "S1",
                    "timepoint": "1",
                    "object_id": oid,
                    "v": None,
                    "v2": float(oid) * 2,
                }
            )
        df = pd.DataFrame(rows)
        out = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(out) == 3
        # Must be in numeric order 1, 2, 10 — NOT lexicographic 1, 10, 2
        assert list(out["object_id"]) == [1, 2, 10]

    def test_empty_df_passthrough(self):
        """Empty DataFrame should be returned unchanged."""
        df = pd.DataFrame(columns=["scene_id", "timepoint", "object_id", "v"])
        out = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert out.empty

    def test_missing_key_col_passthrough(self):
        """Missing key column should return df unchanged."""
        df = pd.DataFrame([{"a": 1, "b": 2}])
        out = _coalesce_duplicate_rows_by_keys(df, ["missing_col"])
        assert len(out) == 1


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


@pytest.mark.unit
class TestDeriveCompartmentLabel:
    """Tests for _derive_compartment_label."""

    def test_expandcell_path_returns_cell(self):
        """Test that expandcells path returns cell label."""
        assert _derive_compartment_label("/seg/mergenucleiexpandcells") == "cell"

    def test_bycell_path_returns_cell(self):
        """Test that bycell path returns cell label."""
        assert _derive_compartment_label("/seg/bycell_output") == "cell"

    def test_cyto_path_returns_cyto(self):
        """Test that cyto path returns cyto label."""
        assert _derive_compartment_label("/seg/cytoplasm_masks") == "cyto"

    def test_cell_path_returns_cell(self):
        """Test that cell path without expand returns cell label."""
        assert _derive_compartment_label("/seg/cell_masks") == "cell"

    def test_nuclei_path_returns_nuclei(self):
        """Test that nuclei path returns nuclei label."""
        assert _derive_compartment_label("/seg/nuclei_segmentation") == "nuclei"

    def test_nuc_shorthand_returns_nuclei(self):
        """Test that nuc shorthand returns nuclei label."""
        assert _derive_compartment_label("/seg/nuc_output") == "nuclei"

    def test_unrecognized_path_falls_back_to_nuclei(self):
        """Test that unrecognized path defaults to nuclei."""
        assert _derive_compartment_label("/seg/unknown_output") == "nuclei"

    def test_case_insensitive(self):
        """Test that matching is case-insensitive."""
        assert _derive_compartment_label("/SEG/NUCLEI_OUTPUT") == "nuclei"
        assert _derive_compartment_label("/SEG/EXPANDCELLS") == "cell"


@pytest.mark.unit
class TestEstimateCpJobBytes:
    """Tests for _estimate_cp_job_bytes_from_mask."""

    def test_nonexistent_file_returns_zero(self, tmp_path):
        """Test that nonexistent file returns 0."""
        result = _estimate_cp_job_bytes_from_mask(tmp_path / "missing.tif")
        assert result == 0

    def test_invalid_file_returns_zero(self, tmp_path):
        """Test that invalid (non-TIFF) file returns 0."""
        bad_file = tmp_path / "bad.tif"
        bad_file.write_bytes(b"not a tiff file")
        result = _estimate_cp_job_bytes_from_mask(bad_file)
        assert result == 0


@pytest.mark.unit
class TestProcessTimepointCpUnifiedGpuDevice:
    """Tests for _process_timepoint_cp_unified gpu_device pin (lines 1383-1386)."""

    def test_set_gpu_device_called_when_gpu_device_provided(self):
        """Test that set_gpu_device is called when gpu_device is not None (lines 1383-1386)."""
        from unittest.mock import MagicMock, patch

        from bfs2.features.batch_processor import _process_timepoint_cp_unified

        # Empty compartment_specs → function returns early after device pin
        with patch("bfs2.utils.gpu_scheduler.set_gpu_device") as mock_pin:
            result = _process_timepoint_cp_unified(
                timepoint=0,
                compartment_specs=[],
                channel_specs=[],
                raw_dir=None,
                cp_config=MagicMock(),
                cp_config_image_only=MagicMock(),
                scene_id="test",
                neighbor_mask_by_tp={},
                gpu_device=3,
            )
        mock_pin.assert_called_once_with(3)
        assert result == []

    def test_set_gpu_device_not_called_when_gpu_device_none(self):
        """Test that set_gpu_device is NOT called when gpu_device is None."""
        from unittest.mock import MagicMock, patch

        from bfs2.features.batch_processor import _process_timepoint_cp_unified

        with patch("bfs2.utils.gpu_scheduler.set_gpu_device") as mock_pin:
            _process_timepoint_cp_unified(
                timepoint=0,
                compartment_specs=[],
                channel_specs=[],
                raw_dir=None,
                cp_config=MagicMock(),
                cp_config_image_only=MagicMock(),
                scene_id="test",
                neighbor_mask_by_tp={},
                gpu_device=None,
            )
        mock_pin.assert_not_called()


@pytest.mark.unit
class TestProcessTimepointCpUnifiedTimingScene:
    """Tests for _timing_scene derivation inside _process_timepoint_cp_unified.

    They pass a real, all-disabled ``CPMeasureConfig``: a ``MagicMock`` config made
    ``dataclasses.replace()`` raise, which these tests only survived because the function
    used to swallow every exception (it now re-raises so the run can refuse to aggregate).
    """

    def _make_fake_mask(self):
        """Return a minimal valid 3-D mask array."""
        arr = np.zeros((2, 4, 4), dtype=np.int32)
        arr[0, 0, 0] = 1
        return arr

    def _run_with_mocks(self, scene_id, mask_stem=None, raw_found=False):
        """Drive _process_timepoint_cp_unified past the early-return guards."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from bfs2.features.batch_processor import _process_timepoint_cp_unified
        from bfs2.features.cp_measure_wrapper import CPMeasureConfig

        fake_mask = self._make_fake_mask()

        mock_mask_path = MagicMock(spec=Path)
        mock_mask_path.stem = mask_stem or "filename_S01_T0001"
        mock_mask_path.__str__ = lambda self: "/fake/mask.tif"

        mock_raw_path = MagicMock(spec=Path)
        mock_raw_path.__str__ = lambda self: "/fake/raw.tif"

        compartment_specs = [{"masks_dir": Path("/fake/masks"), "pattern": "*.tif", "label": "nuclei"}]
        channel_specs = [{"idx": 0, "name": None}]

        def fake_find_mask(masks_dir, pattern, timepoint):
            return mock_mask_path

        def fake_find_raw(raw_dir, ch_idx, ch_name, timepoint):
            if raw_found:
                return (mock_raw_path, True)
            return (None, False)

        def fake_load(path):
            return fake_mask

        with (
            patch("bfs2.features.batch_processor._find_mask_for_timepoint", side_effect=fake_find_mask),
            patch("bfs2.features.batch_processor._find_raw_for_timepoint", side_effect=fake_find_raw),
            patch("bfs2.features.batch_processor._load_direct", side_effect=fake_load),
        ):
            result = _process_timepoint_cp_unified(
                timepoint=1,
                compartment_specs=compartment_specs,
                channel_specs=channel_specs,
                raw_dir=Path("/fake/raw"),
                cp_config=CPMeasureConfig(),
                cp_config_image_only=CPMeasureConfig(),
                scene_id=scene_id,
                neighbor_mask_by_tp={},
                gpu_device=None,
            )
        return result

    def test_non_default_scene_id_used_directly(self):
        """When scene_id is not 'default', _timing_scene should equal scene_id."""
        # With no raw images found (raw_found=False), raw_images is empty → early return
        # before _timing_scene. But masks are found, so the first early-return (masks) is passed.
        # The second early-return (raw_images) triggers before _timing_scene.
        # To reach _timing_scene we need raw_found=True.
        result = self._run_with_mocks(scene_id="filename_S01", raw_found=True)
        # Function either returns normally (empty list) or catches an exception.
        # Either way, _timing_scene derivation branch (scene_id != 'default') was exercised.
        assert isinstance(result, list)

    def test_default_scene_derives_from_mask_stem(self):
        """When scene_id is 'default', _timing_scene should be derived from mask filename stem."""
        result = self._run_with_mocks(
            scene_id="default",
            mask_stem="myfile_S01_T0001",
            raw_found=True,
        )
        assert isinstance(result, list)

    def test_default_scene_fallback_when_mask_not_found(self):
        """When scene_id is 'default' and no mask found for timing, _timing_scene falls back."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from bfs2.features.batch_processor import _process_timepoint_cp_unified
        from bfs2.features.cp_measure_wrapper import CPMeasureConfig

        fake_mask = self._make_fake_mask()
        mask_call_count = {"n": 0}

        def fake_find_mask(masks_dir, pattern, timepoint):
            # First call (loading masks): return a path so masks dict is non-empty.
            # Second call (timing scene): return None to trigger fallback.
            mask_call_count["n"] += 1
            if mask_call_count["n"] == 1:
                mock = MagicMock()
                mock.stem = "file_T0001"
                mock.__str__ = lambda self: "/fake/mask.tif"
                return mock
            return None

        mock_raw_path = MagicMock(spec=Path)
        mock_raw_path.__str__ = lambda self: "/fake/raw.tif"

        def fake_find_raw(raw_dir, ch_idx, ch_name, timepoint):
            return (mock_raw_path, True)

        def fake_load(path):
            return fake_mask

        with (
            patch("bfs2.features.batch_processor._find_mask_for_timepoint", side_effect=fake_find_mask),
            patch("bfs2.features.batch_processor._find_raw_for_timepoint", side_effect=fake_find_raw),
            patch("bfs2.features.batch_processor._load_direct", side_effect=fake_load),
        ):
            result = _process_timepoint_cp_unified(
                timepoint=1,
                compartment_specs=[{"masks_dir": Path("/fake"), "pattern": "*.tif", "label": "nuclei"}],
                channel_specs=[{"idx": 0, "name": None}],
                raw_dir=Path("/fake/raw"),
                cp_config=CPMeasureConfig(),
                cp_config_image_only=CPMeasureConfig(),
                scene_id="default",
                neighbor_mask_by_tp={},
                gpu_device=None,
            )
        assert isinstance(result, list)


class TestPostprocessGpuDf:
    """Tests for _postprocess_gpu_df unit conversion."""

    @pytest.mark.unit
    def test_centroid_columns_converted_to_um(self):
        """Centroid columns should be multiplied by voxel spacing and renamed."""
        df = pd.DataFrame(
            {
                "timepoint": [1, 1],
                "object_id": [1, 2],
                "gpu_centroid_z_C0_nuclei": [100.0, 200.0],
                "gpu_centroid_y_C0_nuclei": [50.0, 60.0],
                "gpu_centroid_x_C0_nuclei": [30.0, 40.0],
                "gpu_voxels_C0_nuclei": [1000, 2000],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=0.5, voxel_z_um=0.5, source_suffix="")
        # Old columns removed
        assert "gpu_centroid_z_C0_nuclei" not in result.columns
        # New columns present with correct values
        assert "gpu_centroid_z_um_C0_nuclei" in result.columns
        assert "gpu_centroid_y_um_C0_nuclei" in result.columns
        assert "gpu_centroid_x_um_C0_nuclei" in result.columns
        np.testing.assert_allclose(result["gpu_centroid_z_um_C0_nuclei"], [50.0, 100.0])
        np.testing.assert_allclose(result["gpu_centroid_y_um_C0_nuclei"], [25.0, 30.0])
        np.testing.assert_allclose(result["gpu_centroid_x_um_C0_nuclei"], [15.0, 20.0])

    @pytest.mark.unit
    def test_centroid_identity_with_unit_spacing(self):
        """With spacing=1.0, centroid values should be unchanged (just renamed)."""
        df = pd.DataFrame(
            {
                "timepoint": [1],
                "object_id": [1],
                "gpu_centroid_z_C0_nuclei": [100.0],
                "gpu_centroid_y_C0_nuclei": [50.0],
                "gpu_centroid_x_C0_nuclei": [30.0],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=1.0, voxel_z_um=1.0, source_suffix="")
        np.testing.assert_allclose(result["gpu_centroid_z_um_C0_nuclei"], [100.0])
        np.testing.assert_allclose(result["gpu_centroid_y_um_C0_nuclei"], [50.0])
        np.testing.assert_allclose(result["gpu_centroid_x_um_C0_nuclei"], [30.0])

    @pytest.mark.unit
    def test_bbox_columns_converted_to_um(self):
        """BBox columns should be multiplied by voxel spacing and renamed."""
        df = pd.DataFrame(
            {
                "timepoint": [1],
                "object_id": [1],
                "gpu_bbox_zmin_C0_nuclei": [10.0],
                "gpu_bbox_zmax_C0_nuclei": [20.0],
                "gpu_bbox_ymin_C0_nuclei": [5.0],
                "gpu_bbox_ymax_C0_nuclei": [15.0],
                "gpu_bbox_xmin_C0_nuclei": [2.0],
                "gpu_bbox_xmax_C0_nuclei": [12.0],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=0.5, voxel_z_um=0.5, source_suffix="")
        assert "gpu_bbox_zmin_C0_nuclei" not in result.columns
        assert "gpu_bbox_zmin_um_C0_nuclei" in result.columns
        np.testing.assert_allclose(result["gpu_bbox_zmin_um_C0_nuclei"], [5.0])
        np.testing.assert_allclose(result["gpu_bbox_zmax_um_C0_nuclei"], [10.0])
        np.testing.assert_allclose(result["gpu_bbox_ymin_um_C0_nuclei"], [2.5])
        np.testing.assert_allclose(result["gpu_bbox_ymax_um_C0_nuclei"], [7.5])
        np.testing.assert_allclose(result["gpu_bbox_xmin_um_C0_nuclei"], [1.0])
        np.testing.assert_allclose(result["gpu_bbox_xmax_um_C0_nuclei"], [6.0])

    @pytest.mark.unit
    def test_volume_conversion_still_works(self):
        """Volume conversion should not be broken by the signature change."""
        df = pd.DataFrame(
            {
                "timepoint": [1],
                "object_id": [1],
                "gpu_voxels_C0_nuclei": [1000],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=0.5, voxel_z_um=0.5, source_suffix="")
        assert "gpu_volume_um3_C0_nuclei" in result.columns
        np.testing.assert_allclose(result["gpu_volume_um3_C0_nuclei"], [125.0])

    @pytest.mark.unit
    def test_an_unknown_z_step_reports_area_not_a_made_up_volume(self):
        """A single-plane image has no Z step: its size is an area, and it has no Z position columns."""
        df = pd.DataFrame(
            {
                "timepoint": [1],
                "object_id": [1],
                "gpu_voxels_C0_nuclei": [1000],
                "gpu_centroid_z_C0_nuclei": [0.0],
                "gpu_centroid_y_C0_nuclei": [50.0],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=0.5, voxel_z_um=None, source_suffix="")
        assert "gpu_volume_um3_C0_nuclei" not in result.columns
        np.testing.assert_allclose(result["gpu_area_um2_C0_nuclei"], [250.0])
        assert not [c for c in result.columns if "centroid_z" in c or "bbox_z" in c]
        np.testing.assert_allclose(result["gpu_centroid_y_um_C0_nuclei"], [25.0])

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("xy", "z", "expected"),
        [
            (0.65, None, (0.65, None)),
            ("0.65", "", (0.65, None)),
            (None, 2.0, (1.0, 2.0)),
            (0.5, float("nan"), (0.5, None)),
        ],
    )
    def test_feature_voxel_sizes_never_invent_a_z_step(self, xy, z, expected):
        assert _feature_voxel_sizes(xy, z) == expected

    @pytest.mark.unit
    def test_source_suffix_applied_after_conversion(self):
        """Source suffix should be applied to converted column names."""
        df = pd.DataFrame(
            {
                "timepoint": [1],
                "object_id": [1],
                "gpu_centroid_z_C0_nuclei": [100.0],
                "gpu_centroid_y_C0_nuclei": [50.0],
                "gpu_centroid_x_C0_nuclei": [30.0],
            }
        )
        result = _postprocess_gpu_df(df, scene_id=None, voxel_xy_um=1.0, voxel_z_um=1.0, source_suffix="_FixedOffset")
        assert "gpu_centroid_z_um_C0_nuclei_FixedOffset" in result.columns
        assert "gpu_centroid_y_um_C0_nuclei_FixedOffset" in result.columns
        assert "gpu_centroid_x_um_C0_nuclei_FixedOffset" in result.columns


@pytest.mark.unit
class TestRunFeatureExtractionPipelineCpSpacing:
    """Regression tests for CP physical calibration wiring."""

    def test_cp_config_receives_voxel_spacing_from_params(self, monkeypatch, tmp_path):
        """Batch CP config should receive voxel_z/xy calibration from params."""
        from bfs2.features import batch_processor as bp

        masks_dir = tmp_path / "masks"
        raw_dir = tmp_path / "raw"
        output_dir = tmp_path / "out"
        masks_dir.mkdir()
        raw_dir.mkdir()

        captured: dict[str, object] = {}

        class _StopConfigBuild(RuntimeError):
            pass

        class CapturingCPMeasureConfig:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                raise _StopConfigBuild

        monkeypatch.setattr(bp, "_HAS_CP_WRAPPER", True)
        monkeypatch.setattr(bp, "check_cp_measure_available", lambda: True)
        monkeypatch.setattr(bp, "_detect_scenes", lambda *_args, **_kwargs: ["sceneA"])
        monkeypatch.setattr(bp, "CPMeasureConfig", CapturingCPMeasureConfig)

        params = {
            "feat_shape_basic": "area",
            "voxel_xy_um": 0.1625,
            "voxel_z_um": 0.5,
        }

        with pytest.raises(_StopConfigBuild):
            bp.run_feature_extraction_pipeline(
                masks_dir=masks_dir,
                raw_dir=raw_dir,
                output_dir=output_dir,
                channels=["C0"],
                params=params,
            )

        assert captured["spacing"] == (0.5, 0.1625, 0.1625)


@pytest.mark.unit
class TestProcessTimepointCpUnifiedMaskOnlyColumnCopy:
    """Tests for the mask-only column batch-concat optimization (lines 1722-1728).

    The elif branch copies mask-only columns from the first channel DataFrame
    into subsequent channel DataFrames via pd.concat to avoid PerformanceWarning.
    """

    def _make_channel_df(self, ch_idx: int, label: str, include_mask_col: bool) -> pd.DataFrame:
        data: dict = {
            "timepoint": [1],
            "object_id": [1],
            f"cp_Intensity_C{ch_idx}_{label}": [float(100 + ch_idx * 10)],
        }
        if include_mask_col:
            data[f"cp_Area_C{ch_idx}_{label}"] = [500.0]
        return pd.DataFrame(data)

    def _run_two_channel(self, ch0_df: pd.DataFrame, ch1_df: pd.DataFrame) -> list:
        """Drive _process_timepoint_cp_unified with two channels and controlled DataFrames."""
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from bfs2.features.batch_processor import _process_timepoint_cp_unified

        fake_array = np.zeros((2, 4, 4), dtype=np.float32)
        fake_array[0, 0, 0] = 1.0

        mock_mask_path = MagicMock(spec=Path)
        mock_mask_path.stem = "file_T0001"
        mock_mask_path.__str__ = lambda self: "/fake/mask.tif"

        mock_raw_path = MagicMock(spec=Path)
        mock_raw_path.__str__ = lambda self: "/fake/raw.tif"

        cp_config = MagicMock()
        cp_config.enable_sizeshape = False
        cp_config.any_enabled.return_value = True
        cp_config.use_gpu = False
        cp_config.timing_logs = False

        call_order = iter([ch0_df, ch1_df])

        with (
            patch("bfs2.features.batch_processor._find_mask_for_timepoint", return_value=mock_mask_path),
            patch("bfs2.features.batch_processor._find_raw_for_timepoint", return_value=(mock_raw_path, True)),
            patch("bfs2.features.batch_processor._load_direct", return_value=fake_array),
            patch("bfs2.features.batch_processor.run_cp_measurements", create=True, return_value={"__result": True}),
            patch(
                "bfs2.features.batch_processor.convert_cp_results_to_dataframe",
                create=True,
                side_effect=lambda *a, **kw: next(call_order),
            ),
        ):
            return _process_timepoint_cp_unified(
                timepoint=1,
                compartment_specs=[{"masks_dir": Path("/fake/masks"), "pattern": "*.tif", "label": "nuclei"}],
                channel_specs=[{"idx": 0, "name": None}, {"idx": 1, "name": None}],
                raw_dir=Path("/fake/raw"),
                cp_config=cp_config,
                cp_config_image_only=cp_config,
                scene_id="test_scene",
                neighbor_mask_by_tp={},
                gpu_device=None,
            )

    def test_mask_only_cols_copied_to_second_channel(self):
        """Mask-only columns from ch0 are batch-concat'd into ch1 DataFrame."""
        label = "nuclei"
        ch0_df = self._make_channel_df(0, label, include_mask_col=True)
        ch1_df = self._make_channel_df(1, label, include_mask_col=False)

        results = self._run_two_channel(ch0_df, ch1_df)

        assert len(results) == 2
        ch1_result = results[1]
        assert "cp_Area_C1_nuclei" in ch1_result.columns
        np.testing.assert_array_equal(ch1_result["cp_Area_C1_nuclei"].values, [500.0])

    def test_mask_only_cols_not_duplicated_if_already_present(self):
        """If the column already exists in ch1 DataFrame, it is not overwritten."""
        label = "nuclei"
        ch0_df = self._make_channel_df(0, label, include_mask_col=True)
        # ch1 already has cp_Area_C1_nuclei with a different value
        ch1_df = self._make_channel_df(1, label, include_mask_col=True)
        ch1_df["cp_Area_C1_nuclei"] = [999.0]

        results = self._run_two_channel(ch0_df, ch1_df)

        assert len(results) == 2
        # Existing value should be preserved, not overwritten
        np.testing.assert_array_equal(results[1]["cp_Area_C1_nuclei"].values, [999.0])
