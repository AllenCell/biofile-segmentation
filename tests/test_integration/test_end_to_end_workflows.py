"""Integration-style workflow contract tests for current BFS2 APIs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.api import run_preprocessing, run_segmentation
from bfs2.types.requests import (
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)
from bfs2.types.results import (
    FeatureResult,
    PreprocessResult,
    SegmentationResult,
    TrackingResult,
)


@pytest.mark.integration
class TestRequestContracts:
    """Validate current request dataclass contracts used in workflows."""

    def test_request_creation_and_base_fields(self, tmp_path):
        """Each request type should expose run/analysis/output identity fields."""
        pre = PreprocessRequest(input_path=tmp_path / "input.nd2", output_dir=tmp_path)
        seg = SegmentationRequest(input_path=tmp_path / "preprocessed", output_dir=tmp_path, channel="DAPI")
        trk = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path, channel="DAPI")
        feat = FeatureRequest(
            masks_dir=tmp_path / "masks",
            raw_dir=tmp_path / "raw",
            output_dir=tmp_path,
            channels=["DAPI"],
        )

        for request in (pre, seg, trk, feat):
            assert hasattr(request, "analysis_id")
            assert hasattr(request, "run_id")
            assert hasattr(request, "output_dir")
            assert request.output_dir == tmp_path

    def test_pipeline_request_stage_mapping(self, tmp_path):
        """PipelineRequest should map stage names to the stage requests."""
        pre = PreprocessRequest(input_path=tmp_path / "input.nd2", output_dir=tmp_path)
        seg = SegmentationRequest(input_path=tmp_path / "preprocessed", output_dir=tmp_path, channel="DAPI")
        trk = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path, channel="DAPI")
        feat = FeatureRequest(masks_dir=tmp_path / "masks", raw_dir=tmp_path / "raw", output_dir=tmp_path)

        request = PipelineRequest(
            input_path=tmp_path / "input.nd2",
            output_dir=tmp_path,
            stages=["preprocess", "segment", "track", "features"],
            preprocess=pre,
            segmentation=seg,
            tracking=trk,
            features=feat,
        )

        assert request.get_stage_request("preprocess") is pre
        assert request.get_stage_request("segment") is seg
        assert request.get_stage_request("track") is trk
        assert request.get_stage_request("features") is feat

    def test_analysis_id_propagation_pattern(self, tmp_path):
        """Common workflow pattern should preserve shared analysis_id."""
        analysis_id = "analysis_shared"

        pre = PreprocessRequest(
            input_path=tmp_path / "input.nd2",
            output_dir=tmp_path,
            analysis_id=analysis_id,
        )
        seg = SegmentationRequest(
            input_path=tmp_path / "preprocessed",
            output_dir=tmp_path,
            channel="DAPI",
            analysis_id=pre.analysis_id,
        )
        trk = TrackingRequest(
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path,
            analysis_id=pre.analysis_id,
        )

        assert pre.analysis_id == analysis_id
        assert seg.analysis_id == analysis_id
        assert trk.analysis_id == analysis_id


@pytest.mark.integration
class TestResultContracts:
    """Validate current result dataclass contracts used by API responses."""

    def test_result_contract_fields_and_serialization(self, tmp_path):
        """Result dataclasses should serialize with expected base keys."""
        pre = PreprocessResult(success=True, output_dir=tmp_path / "preprocessed")
        seg = SegmentationResult(success=True, masks_dir=tmp_path / "masks", num_objects=5, num_timepoints=1)
        trk = TrackingResult(success=True, tracks_path=tmp_path / "tracks.json", num_tracks=2)
        feat = FeatureResult(success=True, features_path=tmp_path / "features.parquet", num_features=12)

        for result in (pre, seg, trk, feat):
            payload = result.to_dict()
            assert "success" in payload
            assert "error_message" in payload
            assert "run_id" in payload
            assert "analysis_id" in payload


@pytest.mark.integration
class TestWorkflowEntryPoints:
    """Integration tests for run_preprocessing and run_segmentation entrypoints."""

    @patch("bfs2.preprocessing.orchestrator.run_preprocessing_pipeline")
    def test_run_preprocessing_with_mocked_orchestrator(self, mock_preproc, tmp_path):
        """run_preprocessing should adapt orchestrator output into PreprocessResult."""
        input_file = tmp_path / "input.nd2"
        input_file.touch()

        mock_preproc.return_value = {
            "success": True,
            "output_dir": tmp_path / "preprocessed",
            "channels_processed": ["DAPI"],
            "stages_run": ["denoise"],
        }

        request = PreprocessRequest(
            input_path=input_file,
            output_dir=tmp_path,
            channels=["DAPI"],
            denoise=False,
            black_reference=False,
            z_attenuation=False,
        )

        result = run_preprocessing(request)
        assert isinstance(result, PreprocessResult)
        assert result.success is True
        assert result.channels_processed == ["DAPI"]
        assert mock_preproc.called

    @patch("bfs2.segmentation.orchestrator.run_segmentation_pipeline")
    def test_run_segmentation_with_mocked_orchestrator(self, mock_seg, tmp_path):
        """run_segmentation should adapt orchestrator output into SegmentationResult."""
        input_dir = tmp_path / "preprocessed"
        input_dir.mkdir()
        (input_dir / "image_t000.tif").touch()

        mock_seg.return_value = {
            "total_objects": 9,
            "num_timepoints": 1,
            "objects_per_timepoint": {0: 9},
        }

        request = SegmentationRequest(
            input_path=input_dir,
            output_dir=tmp_path,
            channel="DAPI",
            use_gpu=False,
        )

        result = run_segmentation(request)
        assert isinstance(result, SegmentationResult)
        assert result.success is True
        assert result.num_objects == 9
        assert result.num_timepoints == 1
        assert mock_seg.called

    def test_run_segmentation_missing_input_reports_error(self, tmp_path):
        """Missing segmentation input should fail with actionable error text."""
        request = SegmentationRequest(
            input_path=tmp_path / "missing_preprocessed",
            output_dir=tmp_path,
            channel="DAPI",
        )

        result = run_segmentation(request)
        assert isinstance(result, SegmentationResult)
        assert result.success is False
        assert result.error_message is not None
        assert "not found" in result.error_message.lower()
