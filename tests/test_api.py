"""
Tests for BFS2 Public API Module.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestRequestTypes:
    """Tests for request dataclasses."""

    @pytest.mark.unit
    def test_segmentation_request_defaults(self, tmp_path):
        """Test SegmentationRequest default values."""
        from bfs2.types import SegmentationRequest

        request = SegmentationRequest(
            input_path=Path("test.nd2"),
            channel="DAPI",
            output_dir=tmp_path,
        )

        assert request.model_type == "cpsam"
        assert request.flow_threshold == 0.0
        assert request.cellprob_threshold == 0.0
        assert request.use_gpu is True
        assert request.use_3d is False  # Default seg_method is "2d_stitched"

    @pytest.mark.unit
    def test_tracking_request_defaults(self, tmp_path):
        """Test TrackingRequest default values."""
        from bfs2.types import TrackingRequest

        request = TrackingRequest(
            masks_dir=Path("masks"),
            output_dir=tmp_path,
        )

        assert request.search_radius == "auto"  # the registry's track_search_radius
        assert request.gap_frames == 2
        assert request.min_track_length == 1

    @pytest.mark.unit
    def test_feature_request_defaults(self, tmp_path):
        """Test FeatureRequest default values."""
        from bfs2.types import FeatureRequest

        request = FeatureRequest(
            masks_dir=Path("masks"),
            raw_dir=Path("raw"),
            output_dir=tmp_path,
        )

        assert request.output_format == "parquet"
        assert request.use_gpu is True

    @pytest.mark.unit
    def test_pipeline_request_stages(self, tmp_path):
        """Test PipelineRequest stage configuration."""
        from bfs2.types import PipelineRequest

        request = PipelineRequest(
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
            stages=["segment", "track", "features"],
        )

        assert "segment" in request.stages
        assert "track" in request.stages
        assert "features" in request.stages


class TestResultTypes:
    """Tests for result dataclasses."""

    def test_segmentation_result_success(self):
        """Test SegmentationResult with success."""
        from bfs2.types import SegmentationResult

        result = SegmentationResult(
            run_id="test_run",
            success=True,
            masks_dir=Path("masks"),
            num_objects=100,
            num_timepoints=10,
        )

        assert result.success
        assert result.num_objects == 100
        assert result.error_message is None

    def test_segmentation_result_failure(self):
        """Test SegmentationResult with failure."""
        from bfs2.types import SegmentationResult

        result = SegmentationResult(
            run_id="test_run",
            success=False,
            error_message="Test error",
        )

        assert not result.success
        assert result.error_message == "Test error"

    def test_result_to_dict(self):
        """Test result serialization to dict."""
        from bfs2.types import SegmentationResult

        result = SegmentationResult(
            run_id="test_run",
            success=True,
            num_objects=50,
        )

        d = result.to_dict()
        assert d["run_id"] == "test_run"
        assert d["success"] is True
        assert d["num_objects"] == 50


class TestProgressCallback:
    """Tests for progress callback handling."""

    def test_progress_callback_protocol(self):
        """Test that progress callbacks follow the protocol."""
        calls = []

        def callback(stage: str, current: int, total: int, message: str = ""):
            calls.append((stage, current, total, message))

        # Simulate progress updates
        callback("segmentation", 0, 10, "Starting")
        callback("segmentation", 5, 10, "Halfway")
        callback("segmentation", 10, 10, "Complete")

        assert len(calls) == 3
        assert calls[0] == ("segmentation", 0, 10, "Starting")
        assert calls[2] == ("segmentation", 10, 10, "Complete")


class TestExceptions:
    """Tests for custom exceptions."""

    def test_bfs2_error_base(self):
        """Test BFS2Error base exception."""
        from bfs2.exceptions import BFS2Error

        with pytest.raises(BFS2Error):
            raise BFS2Error("Test error")

    def test_segmentation_error(self):
        """Test SegmentationError exception."""
        from bfs2.exceptions import SegmentationError

        with pytest.raises(SegmentationError):
            raise SegmentationError("Segmentation failed")

    def test_tracking_error(self):
        """Test TrackingError exception."""
        from bfs2.exceptions import TrackingError

        with pytest.raises(TrackingError):
            raise TrackingError("Tracking failed")

    def test_configuration_error(self):
        """Test ConfigurationError exception."""
        from bfs2.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError):
            raise ConfigurationError("Invalid configuration")
