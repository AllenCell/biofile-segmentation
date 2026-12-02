"""Unit tests for bfs2.api module.

Tests cover:
- load_params_csv function
- run_preprocessing function
- run_segmentation function
- run_tracking function
- run_features function
- run_pipeline function
- Request/Result dataclass creation
"""

import csv
import tempfile
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import pytest

from bfs2.api import (
    _build_artifact_manifest,
    _build_summary_metrics,
    run_features,
    run_pipeline,
    run_preprocessing,
    run_segmentation,
    run_tracking,
)
from bfs2.types.requests import (
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)
from bfs2.types.results import (
    FeatureResult,
    PipelineResult,
    PreprocessResult,
    SegmentationResult,
    TrackingResult,
)
from bfs2.ui.streamlit_app.params import load_params_csv

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_params_csv(tmp_path: Path) -> Path:
    """Create sample parameters CSV."""
    csv_path = tmp_path / "params.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        writer.writerow(["input_path", "/path/to/input.nd2", "input", "Input file"])
        writer.writerow(["voxel_size_xy_um", "0.163", "input", "XY voxel size"])
        writer.writerow(["nuclei_seg_model", "/path/to/model.pth", "segmentation", "Model path"])
        writer.writerow(["enable_denoise", "True", "denoise", "Enable denoising"])
    return csv_path


@pytest.fixture
def empty_params_csv(tmp_path: Path) -> Path:
    """Create empty parameters CSV with headers only."""
    csv_path = tmp_path / "empty_params.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
    return csv_path


# ============================================================================
# load_params_csv Tests
# ============================================================================


class TestLoadParamsCSV:
    """Tests for load_params_csv function."""

    @pytest.mark.unit
    def test_load_params_csv_returns_dict(self, sample_params_csv):
        """Test that load_params_csv returns a dictionary."""
        params = load_params_csv(sample_params_csv)
        assert isinstance(params, dict)

    @pytest.mark.unit
    def test_load_params_csv_correct_values(self, sample_params_csv):
        """Test that values are correctly loaded."""
        params = load_params_csv(sample_params_csv)
        assert params["input_path"] == "/path/to/input.nd2"
        assert params["voxel_size_xy_um"] == "0.163"
        assert params["nuclei_seg_model"] == "/path/to/model.pth"
        assert params["enable_denoise"] == "True"

    @pytest.mark.unit
    def test_load_params_csv_nonexistent_file(self, tmp_path):
        """Test that nonexistent file returns empty dict."""
        params = load_params_csv(tmp_path / "nonexistent.csv")
        assert params == {}

    @pytest.mark.unit
    def test_load_params_csv_empty_file(self, empty_params_csv):
        """Test that empty file returns empty dict."""
        params = load_params_csv(empty_params_csv)
        assert params == {}

    @pytest.mark.unit
    def test_load_params_csv_strips_whitespace(self, tmp_path):
        """Test that whitespace is stripped from values."""
        csv_path = tmp_path / "whitespace.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["  param1  ", "  value1  ", "input", ""])

        params = load_params_csv(csv_path)
        assert "param1" in params
        assert params["param1"] == "value1"

    @pytest.mark.unit
    def test_load_params_csv_handles_na_values(self, tmp_path):
        """Test that NA values are handled correctly."""
        csv_path = tmp_path / "na_values.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value", "Stage", "Description"])
            writer.writerow(["param1", "", "input", ""])
            writer.writerow(["param2", "NA", "input", ""])  # Should not be treated as NaN

        params = load_params_csv(csv_path)
        assert params["param1"] == ""
        assert params["param2"] == "NA"


# ============================================================================
# Helper Function Tests
# ============================================================================


class TestHelperFunctions:
    """Tests for helper functions."""

    @pytest.mark.unit
    def test_build_artifact_manifest(self):
        """Test _build_artifact_manifest function."""
        outputs = {"file1": "/path/to/file1", "file2": "/path/to/file2"}
        manifest = _build_artifact_manifest(outputs)

        assert "outputs" in manifest
        assert manifest["outputs"] == outputs

    @pytest.mark.unit
    def test_build_summary_metrics_success(self):
        """Test _build_summary_metrics for successful run."""
        outputs = {"output1": "data1", "output2": "data2"}
        errors = []

        metrics = _build_summary_metrics(True, outputs, errors)

        assert metrics["success"] is True
        assert metrics["output_count"] == 2
        assert metrics["error_count"] == 0

    @pytest.mark.unit
    def test_build_summary_metrics_failure(self):
        """Test _build_summary_metrics for failed run."""
        outputs = {}
        errors = ["Error 1", "Error 2"]

        metrics = _build_summary_metrics(False, outputs, errors)

        assert metrics["success"] is False
        assert metrics["output_count"] == 0
        assert metrics["error_count"] == 2


# ============================================================================
# run_preprocessing Tests
# ============================================================================


class TestRunPreprocessing:
    """Tests for run_preprocessing function."""

    @pytest.mark.unit
    def test_run_preprocessing_with_request(self, tmp_path):
        """Test run_preprocessing with PreprocessRequest."""
        # Create a fake input file
        input_file = tmp_path / "input.nd2"
        input_file.touch()

        request = PreprocessRequest(
            input_path=input_file,
            output_dir=tmp_path,
            channels=["DAPI"],
            denoise=False,
            black_reference=False,
            z_attenuation=False,
        )

        # Mock the orchestrator
        with patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline") as mock_preproc:
            mock_preproc.return_value = {
                "success": True,
                "output_dir": tmp_path / "preprocessed",
                "channels_processed": ["DAPI"],
                "stages_run": ["none"],
            }

            result = run_preprocessing(request)

            assert isinstance(result, PreprocessResult)
            assert result.success is True
            assert result.channels_processed == ["DAPI"]

    @pytest.mark.unit
    def test_run_preprocessing_missing_input(self, tmp_path):
        """Test that missing input file results in error."""
        request = PreprocessRequest(
            input_path=tmp_path / "nonexistent.nd2",
            output_dir=tmp_path,
            channels=["DAPI"],
        )

        result = run_preprocessing(request)

        assert isinstance(result, PreprocessResult)
        assert result.success is False
        assert "not found" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_preprocessing_with_url_input(self, tmp_path):
        """Test preprocessing with URL input path (should skip existence check)."""
        request = PreprocessRequest(
            input_path="s3://bucket/file.nd2",
            output_dir=tmp_path,
            channels=["DAPI"],
            denoise=False,
            black_reference=False,
            z_attenuation=False,
        )

        # Mock the orchestrator to handle URL
        with patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline") as mock_preproc:
            mock_preproc.return_value = {
                "success": True,
                "output_dir": tmp_path / "preprocessed",
                "channels_processed": ["DAPI"],
                "stages_run": [],
            }

            result = run_preprocessing(request)

            assert isinstance(result, PreprocessResult)
            assert result.success is True


# ============================================================================
# run_segmentation Tests
# ============================================================================


class TestRunSegmentation:
    """Tests for run_segmentation function."""

    @pytest.mark.unit
    def test_run_segmentation_with_request(self, tmp_path):
        """Test run_segmentation with SegmentationRequest."""
        # Create fake input directory with tiff files
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()
        (input_dir / "image_t000.tif").touch()

        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            model_type="cyto3",
            use_gpu=False,
        )

        # Mock the orchestrator
        with patch("bfs2.segmentation.orchestrator.run_segmentation_pipeline") as mock_seg:
            mock_seg.return_value = {
                "total_objects": 100,
                "num_timepoints": 1,
                "objects_per_timepoint": {0: 100},
            }

            result = run_segmentation(request)

            assert isinstance(result, SegmentationResult)
            assert result.success is True
            assert result.num_objects == 100

    @pytest.mark.unit
    def test_run_segmentation_missing_input(self, tmp_path):
        """Test segmentation with missing input directory."""
        request = SegmentationRequest(
            input_path=tmp_path / "nonexistent",
            output_dir=tmp_path,
            channel="DAPI",
        )

        result = run_segmentation(request)

        assert isinstance(result, SegmentationResult)
        assert result.success is False
        assert "not found" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_segmentation_override_missing_file(self, tmp_path):
        """nuclei_input_override pointing at a non-existent file fails clearly."""
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()

        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            nuclei_input_override=tmp_path / "missing.tif",
        )

        result = run_segmentation(request)

        assert isinstance(result, SegmentationResult)
        assert result.success is False
        assert "override nuclei input file not found" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_segmentation_override_bad_extension(self, tmp_path):
        """nuclei_input_override with a non-TIFF suffix fails clearly."""
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()
        bad_override = tmp_path / "image.png"
        bad_override.touch()

        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            nuclei_input_override=bad_override,
        )

        result = run_segmentation(request)

        assert isinstance(result, SegmentationResult)
        assert result.success is False
        assert "invalid override nuclei input file type" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_segmentation_forwards_nellie_tuning_params(self, tmp_path):
        """Test that Nellie tuning request fields are forwarded to orchestrator params."""
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()
        (input_dir / "image_t000.tif").touch()

        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            seg_structure_enable=True,
            nellie_track=True,
            nellie_features=True,
            nellie_device="cpu",
            nellie_low_memory=True,
            nellie_max_chunk_voxels=123456,
            nellie_filter_remove_edges=True,
            nellie_filter_min_radius_um=0.4,
            nellie_filter_max_radius_um=1.8,
            nellie_filter_alpha_sq=0.7,
            nellie_filter_beta_sq=0.9,
            nellie_filter_frob_thresh=0.12,
            nellie_filter_frob_thresh_division=3.0,
            nellie_filter_max_threshold_samples=654321,
            nellie_label_threshold=0.33,
            nellie_label_otsu_thresh_intensity=True,
            nellie_label_chunk_z=7,
            nellie_label_flush_interval=2,
            nellie_label_min_radius_um=0.5,
            nellie_label_threshold_sampling_pixels=765432,
            nellie_label_histogram_nbins=128,
            nellie_network_min_radius_um=0.35,
            nellie_network_max_radius_um=1.7,
            use_gpu=False,
        )

        with patch("bfs2.segmentation.orchestrator.run_segmentation_pipeline") as mock_seg:
            mock_seg.return_value = {
                "total_objects": 1,
                "num_timepoints": 1,
                "objects_per_timepoint": {0: 1},
            }

            result = run_segmentation(request)

        assert result.success is True
        seg_params = mock_seg.call_args.kwargs["params"]
        assert seg_params["seg_nellie_track"] == "true"
        assert seg_params["seg_nellie_features"] == "true"
        assert seg_params["seg_nellie_device"] == "cpu"
        assert seg_params["seg_nellie_low_memory"] == "true"
        assert seg_params["seg_nellie_max_chunk_voxels"] == 123456
        assert seg_params["seg_nellie_filter_remove_edges"] == "true"
        assert seg_params["seg_nellie_filter_min_radius_um"] == 0.4
        assert seg_params["seg_nellie_filter_max_radius_um"] == 1.8
        assert seg_params["seg_nellie_filter_alpha_sq"] == 0.7
        assert seg_params["seg_nellie_filter_beta_sq"] == 0.9
        assert seg_params["seg_nellie_filter_frob_thresh"] == 0.12
        assert seg_params["seg_nellie_filter_frob_thresh_division"] == 3.0
        assert seg_params["seg_nellie_filter_max_threshold_samples"] == 654321
        assert seg_params["seg_nellie_label_threshold"] == 0.33
        assert seg_params["seg_nellie_label_otsu_thresh_intensity"] == "true"
        assert seg_params["seg_nellie_label_chunk_z"] == 7
        assert seg_params["seg_nellie_label_flush_interval"] == 2
        assert seg_params["seg_nellie_label_min_radius_um"] == 0.5
        assert seg_params["seg_nellie_label_threshold_sampling_pixels"] == 765432
        assert seg_params["seg_nellie_label_histogram_nbins"] == 128
        assert seg_params["seg_nellie_network_min_radius_um"] == 0.35
        assert seg_params["seg_nellie_network_max_radius_um"] == 1.7

    @pytest.mark.unit
    @pytest.mark.parametrize("extra", [{}, {"seg_memfix": "block"}], ids=["no-csv-row", "csv-row-differs"])
    def test_run_segmentation_forwards_seg_memfix_and_records_it(self, tmp_path, extra):
        """The request's seg_memfix fields override the CSV's (extra_params), and the result records them."""
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()
        (input_dir / "image_t000.tif").touch()
        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            use_gpu=False,
            memfix="pct,band",
            band_ram_gb=2.0,
            band_dir="ram",
            ooc_ram_gb=8.0,
            ooc_dir="/scratch",
            extra_params=extra,
        )

        def _pipeline(**kwargs):
            from bfs2.segmentation import memfix

            memfix.configure(kwargs["params"])  # what the orchestrator's entry points do
            return {"total_objects": 1, "num_timepoints": 1, "objects_per_timepoint": {0: 1}}

        with patch("bfs2.segmentation.orchestrator.run_segmentation_pipeline", side_effect=_pipeline) as mock_seg:
            result = run_segmentation(request)

        assert result.success is True
        seg_params = mock_seg.call_args.kwargs["params"]
        assert (seg_params["seg_memfix"], seg_params["seg_band_ram_gb"], seg_params["seg_band_dir"]) == (
            "pct,band",
            "2.0",
            "ram",
        )
        recorded = result.summary_metrics["seg_memfix"]
        assert recorded["tokens"] == ["band", "lean", "pct"] and recorded["source"] == "seg_memfix"
        assert (seg_params["seg_ooc_ram_gb"], seg_params["seg_ooc_dir"]) == ("8.0", "/scratch")
        assert recorded["settings"] == {
            "band_ram_gb": "2.0",
            "band_dir": "ram",
            "ooc_ram_gb": "8.0",
            "ooc_dir": "/scratch",
        }


# ============================================================================
# run_tracking Tests
# ============================================================================


class TestRunTracking:
    """Tests for run_tracking function."""

    @pytest.mark.unit
    def test_run_tracking_with_request(self, tmp_path):
        """Test run_tracking with TrackingRequest."""
        # Create fake masks directory with mask files
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t000_C1.tif").touch()
        (masks_dir / "mask_t001_C1.tif").touch()

        request = TrackingRequest(
            masks_dir=masks_dir,
            output_dir=tmp_path,
            search_radius=50.0,
            use_gpu=False,
        )

        # Mock the orchestrator
        with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
            with patch("bfs2.tracking.file_utils.find_mask_files") as mock_find:
                with patch("bfs2.tracking.file_utils.group_files_by_position_and_channel") as mock_group:
                    mock_find.return_value = [masks_dir / "mask_t000_C1.tif"]
                    mock_group.return_value = {("S0", "C1"): [(str(masks_dir / "mask_t000_C1.tif"), 0)]}
                    mock_track.return_value = {
                        "stats": {"total_tracks": 50},
                        "output_dir": tmp_path,
                    }

                    result = run_tracking(request)

                    assert isinstance(result, TrackingResult)
                    assert result.success is True
                    assert result.num_tracks == 50

    @pytest.mark.unit
    def test_run_tracking_passes_skip_existing_to_orchestrator(self, tmp_path):
        """Test tracking skip-existing flag is forwarded to orchestrator params."""
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t000_C1.tif").touch()

        request = TrackingRequest(
            masks_dir=masks_dir,
            output_dir=tmp_path,
            search_radius=50.0,
            use_gpu=False,
            skip_existing=True,
        )

        with patch("bfs2.tracking.orchestrator.process_position_group") as mock_track:
            with patch("bfs2.tracking.file_utils.find_mask_files") as mock_find:
                with patch("bfs2.tracking.file_utils.group_files_by_position_and_channel") as mock_group:
                    mock_find.return_value = [masks_dir / "mask_t000_C1.tif"]
                    mock_group.return_value = {("S0", "C1"): [(str(masks_dir / "mask_t000_C1.tif"), 0)]}
                    mock_track.return_value = {
                        "stats": {"total_tracks": 1},
                        "output_dir": tmp_path,
                    }

                    result = run_tracking(request)

                    assert result.success is True
                    assert mock_track.call_args.kwargs["params"]["track_skip_existing"] is True

    @pytest.mark.unit
    def test_run_tracking_fails_when_all_groups_fail(self, tmp_path):
        """Test tracking stage fails instead of returning zero-track success when all groups fail."""
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t000_C1.tif").touch()

        request = TrackingRequest(
            masks_dir=masks_dir,
            output_dir=tmp_path,
            search_radius=50.0,
            use_gpu=False,
        )

        with patch("bfs2.tracking.orchestrator.process_position_group", side_effect=RuntimeError("boom")):
            with patch("bfs2.tracking.file_utils.find_mask_files") as mock_find:
                with patch("bfs2.tracking.file_utils.group_files_by_position_and_channel") as mock_group:
                    mock_find.return_value = [masks_dir / "mask_t000_C1.tif"]
                    mock_group.return_value = {("S0", "C1"): [(str(masks_dir / "mask_t000_C1.tif"), 0)]}

                    result = run_tracking(request)

                    assert result.success is False
                    assert "all tracking groups failed" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_tracking_missing_input(self, tmp_path):
        """Test tracking with missing masks directory."""
        request = TrackingRequest(
            masks_dir=tmp_path / "nonexistent",
            output_dir=tmp_path,
        )

        result = run_tracking(request)

        assert isinstance(result, TrackingResult)
        assert result.success is False
        assert "not found" in result.error_message.lower()


# ============================================================================
# run_features Tests
# ============================================================================


class TestRunFeatures:
    """Tests for run_features function."""

    @pytest.mark.unit
    def test_run_features_with_request(self, tmp_path):
        """Test run_features with FeatureRequest."""
        # Create fake directories
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t000.tif").touch()

        raw_dir = tmp_path / "preprocessed"
        raw_dir.mkdir()
        (raw_dir / "image_t000.tif").touch()

        request = FeatureRequest(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=tmp_path,
            channels=["DAPI"],
            measurements=["intensity", "shape"],
            use_gpu=False,
        )

        # Mock the feature extractor
        with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline") as mock_feat:
            mock_feat.return_value = {
                "num_objects": 100,
                "num_features": 50,
                "feature_names": ["intensity_mean", "volume"],
            }

            result = run_features(request)

            assert isinstance(result, FeatureResult)
            assert result.success is True
            assert result.num_objects == 100
            assert result.num_features == 50

    @pytest.mark.unit
    def test_run_features_reports_no_table_when_the_pipeline_wrote_none(self, tmp_path):
        """A run that measured nothing must not report a features.csv an earlier run left behind.

        The batch runner took that file for this run's output and checkpointed the stage, and
        the opt-in batch metadata was harvested from it.
        """
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        raw_dir = tmp_path / "preprocessed"
        raw_dir.mkdir()
        earlier = tmp_path / "features" / "features.csv"
        earlier.parent.mkdir()
        earlier.write_text("object_id\n1\n", encoding="utf-8")
        request = FeatureRequest(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=tmp_path,
            channels=["DAPI"],
            use_gpu=False,
            write_batch_metadata=True,
        )

        with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline") as mock_feat:
            mock_feat.return_value = {"num_objects": 0, "num_features": 0, "feature_names": [], "output_path": None}
            result = run_features(request)

        assert result.success is True
        assert result.features_path == tmp_path / "features"
        assert not (tmp_path / "features" / "batch_metadata.csv").exists()

    @pytest.mark.unit
    def test_run_features_missing_input(self, tmp_path):
        """Test features with missing input directories."""
        request = FeatureRequest(
            masks_dir=tmp_path / "nonexistent_masks",
            raw_dir=tmp_path / "preprocessed",
            output_dir=tmp_path,
            channels=["DAPI"],
        )

        result = run_features(request)

        assert isinstance(result, FeatureResult)
        assert result.success is False
        assert "not found" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_features_invalid_cp_zernike_3d_mode_raises(self, tmp_path):
        """Invalid cp_zernike_3d_mode should raise ValueError with clear message."""
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        raw_dir = tmp_path / "preprocessed"
        raw_dir.mkdir()

        request = FeatureRequest(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=tmp_path,
            channels=["DAPI"],
            cp_zernike_3d_mode="invalid_mode",
        )

        with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline"):
            result = run_features(request)

        assert result.success is False
        assert "cp_zernike_3d_mode" in result.error_message.lower() or "invalid" in result.error_message.lower()

    @pytest.mark.unit
    def test_run_features_valid_cp_zernike_3d_mode_full3d(self, tmp_path):
        """Valid cp_zernike_3d_mode='full3d' should not raise an error."""
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        raw_dir = tmp_path / "preprocessed"
        raw_dir.mkdir()

        request = FeatureRequest(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=tmp_path,
            channels=["DAPI"],
            cp_zernike_3d_mode="full3d",
        )

        with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline") as mock_feat:
            mock_feat.return_value = {"num_objects": 0, "num_features": 0, "feature_names": []}
            result = run_features(request)

        assert result.success is True


# ============================================================================
# run_pipeline Tests
# ============================================================================


class TestRunPipeline:
    """Tests for run_pipeline function."""

    @pytest.mark.unit
    def test_run_pipeline_returns_result(self, tmp_path):
        """Test that run_pipeline returns PipelineResult."""
        input_file = tmp_path / "input.nd2"
        input_file.touch()

        preprocess_req = PreprocessRequest(
            input_path=input_file,
            output_dir=tmp_path,
            channels=["DAPI"],
            denoise=False,
            black_reference=False,
            z_attenuation=False,
        )

        request = PipelineRequest(
            input_path=input_file,
            output_dir=tmp_path,
            stages=["preprocess"],
            preprocess=preprocess_req,
        )

        # Mock the preprocessing
        with patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline") as mock_preproc:
            mock_preproc.return_value = {
                "success": True,
                "output_dir": tmp_path / "preprocessed",
                "channels_processed": ["DAPI"],
                "stages_run": [],
            }

            result = run_pipeline(request)

            assert isinstance(result, PipelineResult)
            assert result.success is True
            assert "preprocess" in result.stages_completed

    @pytest.mark.unit
    def test_run_pipeline_with_errors(self, tmp_path):
        """Test run_pipeline with stage failure."""
        input_file = tmp_path / "input.nd2"
        input_file.touch()

        preprocess_req = PreprocessRequest(
            input_path=input_file,
            output_dir=tmp_path,
            channels=["DAPI"],
        )

        request = PipelineRequest(
            input_path=input_file,
            output_dir=tmp_path,
            stages=["preprocess"],
            preprocess=preprocess_req,
            stop_on_error=True,
        )

        # Mock the preprocessing to fail
        with patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline") as mock_preproc:
            mock_preproc.side_effect = RuntimeError("Test error")

            result = run_pipeline(request)

            assert isinstance(result, PipelineResult)
            assert result.success is False
            assert result.error_message is not None


# ============================================================================
# Request/Result Dataclass Tests
# ============================================================================


class TestRequestDataclasses:
    """Tests for request dataclasses."""

    @pytest.mark.unit
    def test_preprocess_request_defaults(self, tmp_path):
        """Test PreprocessRequest default values."""
        request = PreprocessRequest(output_dir=tmp_path)

        # Check auto-generated IDs
        assert request.analysis_id.startswith("analysis_")
        assert request.run_id.startswith("run_")
        assert request.denoise is True
        assert request.black_reference is True
        assert request.z_attenuation is True

    @pytest.mark.unit
    def test_segmentation_request_creation(self, tmp_path):
        """Test SegmentationRequest creation."""
        request = SegmentationRequest(
            analysis_id="analysis_123",
            run_id="run_456",
            input_path=tmp_path / "preprocessed",
            output_dir=tmp_path,
            channel="DAPI",
            model_type="cyto3",
            use_gpu=True,
        )

        assert request.analysis_id == "analysis_123"
        assert request.run_id == "run_456"
        assert request.input_path == tmp_path / "preprocessed"
        assert request.channel == "DAPI"
        assert request.use_gpu is True

    @pytest.mark.unit
    def test_pipeline_request_creation(self, tmp_path):
        """Test PipelineRequest creation."""
        request = PipelineRequest(
            input_path=tmp_path / "input.nd2",
            output_dir=tmp_path,
            stages=["preprocess", "segment"],
        )

        assert request.input_path == tmp_path / "input.nd2"
        assert request.output_dir == tmp_path
        assert request.stages == ["preprocess", "segment"]
        assert request.stop_on_error is True


class TestResultDataclasses:
    """Tests for result dataclasses."""

    @pytest.mark.unit
    def test_preprocess_result_creation(self, tmp_path):
        """Test PreprocessResult creation."""
        result = PreprocessResult(
            analysis_id="test",
            run_id="run1",
            success=True,
            output_dir=tmp_path / "preprocessed",
            channels_processed=["DAPI", "GFP"],
        )

        assert result.success is True
        assert result.output_dir == tmp_path / "preprocessed"
        assert result.channels_processed == ["DAPI", "GFP"]

    @pytest.mark.unit
    def test_pipeline_result_creation(self):
        """Test PipelineResult creation."""
        preprocess_result = PreprocessResult(
            analysis_id="test",
            run_id="run1",
            success=True,
            channels_processed=["DAPI"],
        )

        result = PipelineResult(
            analysis_id="test",
            run_id="run1",
            success=True,
            stages_completed=["preprocess"],
            stages_failed=[],
            preprocess=preprocess_result,
        )

        assert result.success is True
        assert result.stages_completed == ["preprocess"]
        assert result.stages_failed == []
        assert result.preprocess is not None
