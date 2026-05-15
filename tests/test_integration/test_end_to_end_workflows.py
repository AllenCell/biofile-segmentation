"""Integration tests for end-to-end BFS2 workflows."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bfs2.api import run_preprocessing, run_segmentation
from bfs2.types.requests import PreprocessRequest, SegmentationRequest
from bfs2.types.results import PreprocessResult, SegmentationResult


@pytest.mark.integration
class TestPreprocessingWorkflow:
    """Integration tests for preprocessing workflow."""

    @pytest.fixture
    def temp_dirs(self, tmp_path):
        """Create temporary directories for test."""
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        return input_dir, output_dir

    def test_preprocessing_request_creation(self):
        """Test creating a valid preprocessing request."""
        request = PreprocessRequest(
            input_path="/path/to/input.nd2",
            output_dir="/path/to/output",
            stages=["black_reference", "denoise"]
        )
        assert request.input_path == "/path/to/input.nd2"
        assert request.output_dir == "/path/to/output"
        assert "black_reference" in request.stages
        assert "denoise" in request.stages

    def test_preprocessing_request_defaults(self):
        """Test preprocessing request with default values."""
        request = PreprocessRequest(
            input_path="/path/to/input.nd2",
            output_dir="/path/to/output"
        )
        assert request.stages is not None  # Should have default stages
        assert request.analysis_id is not None  # Should have generated ID

    @patch("bfs2.api.run_preprocessing_orchestrator")
    def test_preprocessing_api_call(self, mock_orchestrator, temp_dirs):
        """Test preprocessing API call with mocked orchestrator."""
        input_dir, output_dir = temp_dirs

        # Create mock result
        mock_result = PreprocessResult(
            success=True,
            message="Preprocessing completed",
            output_dir=str(output_dir),
            manifest_path=str(output_dir / "manifest.json")
        )
        mock_orchestrator.return_value = mock_result

        request = PreprocessRequest(
            input_path=str(input_dir / "test.nd2"),
            output_dir=str(output_dir),
            stages=["black_reference"]
        )

        result = run_preprocessing(request)

        assert result.success is True
        assert mock_orchestrator.called

    def test_preprocessing_result_structure(self):
        """Test preprocessing result dataclass structure."""
        result = PreprocessResult(
            success=True,
            message="Test completed",
            output_dir="/path/to/output",
            manifest_path="/path/to/manifest.json",
            timing={"total": 10.5}
        )
        assert result.success is True
        assert result.message == "Test completed"
        assert result.timing["total"] == 10.5


@pytest.mark.integration
class TestSegmentationWorkflow:
    """Integration tests for segmentation workflow."""

    @pytest.fixture
    def temp_dirs(self, tmp_path):
        """Create temporary directories for test."""
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        return input_dir, output_dir

    def test_segmentation_request_creation(self):
        """Test creating a valid segmentation request."""
        request = SegmentationRequest(
            input_path="/path/to/input",
            output_dir="/path/to/output",
            channels=[0, 1],
            diameter=15.0
        )
        assert request.input_path == "/path/to/input"
        assert request.channels == [0, 1]
        assert request.diameter == 15.0

    def test_segmentation_request_validation(self):
        """Test segmentation request validation."""
        # Should accept valid channels
        request = SegmentationRequest(
            input_path="/path/to/input",
            output_dir="/path/to/output",
            channels=[0]
        )
        assert request.channels == [0]

    @patch("bfs2.api.run_segmentation_orchestrator")
    def test_segmentation_api_call(self, mock_orchestrator, temp_dirs):
        """Test segmentation API call with mocked orchestrator."""
        input_dir, output_dir = temp_dirs

        # Create mock result
        mock_result = SegmentationResult(
            success=True,
            message="Segmentation completed",
            output_dir=str(output_dir),
            manifest_path=str(output_dir / "manifest.json")
        )
        mock_orchestrator.return_value = mock_result

        request = SegmentationRequest(
            input_path=str(input_dir),
            output_dir=str(output_dir),
            channels=[0]
        )

        result = run_segmentation(request)

        assert result.success is True
        assert mock_orchestrator.called

    def test_segmentation_result_structure(self):
        """Test segmentation result dataclass structure."""
        result = SegmentationResult(
            success=True,
            message="Segmentation complete",
            output_dir="/path/to/output",
            manifest_path="/path/to/manifest.json",
            timing={"cellpose": 15.3, "merge_detection": 2.1}
        )
        assert result.success is True
        assert result.timing["cellpose"] == 15.3
        assert result.timing["merge_detection"] == 2.1


@pytest.mark.integration
class TestRequestResultContracts:
    """Test that request and result contracts are properly defined."""

    def test_all_requests_have_required_fields(self):
        """Test that all request types have required base fields."""
        from bfs2.types.requests import (
            PreprocessRequest,
            SegmentationRequest,
            TrackingRequest,
            FeatureRequest,
        )

        for RequestClass in [PreprocessRequest, SegmentationRequest, TrackingRequest, FeatureRequest]:
            request = RequestClass(
                input_path="/test/path",
                output_dir="/test/output"
            )
            # All requests should have these fields
            assert hasattr(request, "input_path")
            assert hasattr(request, "output_dir")
            assert hasattr(request, "analysis_id")
            assert hasattr(request, "run_id")

    def test_all_results_have_required_fields(self):
        """Test that all result types have required base fields."""
        from bfs2.types.results import (
            PreprocessResult,
            SegmentationResult,
            TrackingResult,
            FeatureResult,
        )

        for ResultClass in [PreprocessResult, SegmentationResult, TrackingResult, FeatureResult]:
            result = ResultClass(
                success=True,
                message="Test",
                output_dir="/test/output",
                manifest_path="/test/manifest.json"
            )
            # All results should have these fields
            assert hasattr(result, "success")
            assert hasattr(result, "message")
            assert hasattr(result, "output_dir")
            assert hasattr(result, "manifest_path")
            assert hasattr(result, "timing")

    def test_request_to_dict(self):
        """Test that requests can be converted to dict."""
        request = PreprocessRequest(
            input_path="/test/path",
            output_dir="/test/output"
        )
        request_dict = request.to_dict()
        assert isinstance(request_dict, dict)
        assert "input_path" in request_dict
        assert request_dict["input_path"] == "/test/path"

    def test_result_to_dict(self):
        """Test that results can be converted to dict."""
        result = PreprocessResult(
            success=True,
            message="Test",
            output_dir="/test/output",
            manifest_path="/test/manifest.json"
        )
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert "success" in result_dict
        assert result_dict["success"] is True


@pytest.mark.integration
class TestWorkflowSequencing:
    """Test that workflow stages can be sequenced properly."""

    def test_preprocessing_then_segmentation_sequence(self):
        """Test that preprocessing output can feed into segmentation."""
        # Create preprocessing request
        preproc_request = PreprocessRequest(
            input_path="/path/to/raw.nd2",
            output_dir="/path/to/preprocessed"
        )

        # Preprocessing output becomes segmentation input
        seg_request = SegmentationRequest(
            input_path=preproc_request.output_dir,  # Use preprocessing output
            output_dir="/path/to/segmented",
            channels=[0]
        )

        assert seg_request.input_path == preproc_request.output_dir

    def test_analysis_id_propagation(self):
        """Test that analysis_id can be propagated through workflow stages."""
        analysis_id = "exp_001"

        preproc_request = PreprocessRequest(
            input_path="/path/to/raw.nd2",
            output_dir="/path/to/preprocessed",
            analysis_id=analysis_id
        )

        seg_request = SegmentationRequest(
            input_path=preproc_request.output_dir,
            output_dir="/path/to/segmented",
            channels=[0],
            analysis_id=preproc_request.analysis_id  # Propagate ID
        )

        assert seg_request.analysis_id == analysis_id
        assert preproc_request.analysis_id == seg_request.analysis_id
