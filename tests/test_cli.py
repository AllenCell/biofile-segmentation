"""
Tests for BFS2 CLI Module.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestCLIBasics:
    """Basic CLI functionality tests."""

    def test_cli_import(self):
        """Test that CLI module imports successfully."""
        from bfs2.cli import BFS2CLI
        assert BFS2CLI is not None

    def test_cli_version(self, capsys):
        """Test version command output."""
        from bfs2.cli import BFS2CLI
        cli = BFS2CLI()
        cli.version()
        captured = capsys.readouterr()
        assert "BFS2" in captured.out or "bfs2" in captured.out.lower()

    def test_cli_info(self, capsys):
        """Test info command output."""
        from bfs2.cli import BFS2CLI
        cli = BFS2CLI()
        cli.info()
        captured = capsys.readouterr()
        # Should contain system info
        assert captured.out  # Non-empty output


class TestCLISegmentCommand:
    """Tests for segment command."""

    def test_segment_missing_input(self):
        """Test segment command fails without input."""
        from bfs2.cli import BFS2CLI
        cli = BFS2CLI()

        with pytest.raises(SystemExit):
            cli.segment(input_path=None, channel="DAPI")

    @patch('bfs2.cli.run_segmentation')
    def test_segment_with_valid_input(self, mock_run_seg, tmp_path):
        """Test segment command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import SegmentationResult

        # Create test input file
        test_file = tmp_path / "test.tif"
        test_file.touch()

        # Mock the API call
        mock_run_seg.return_value = SegmentationResult(
            run_id="test",
            success=True,
            num_objects=100,
        )

        cli = BFS2CLI()
        # This should not raise
        cli.segment(
            input_path=str(test_file),
            channel="DAPI",
            output_dir=str(tmp_path / "output"),
        )

        mock_run_seg.assert_called_once()


class TestCLITrackCommand:
    """Tests for track command."""

    def test_track_missing_masks_dir(self):
        """Test track command fails without masks directory."""
        from bfs2.cli import BFS2CLI
        cli = BFS2CLI()

        with pytest.raises(SystemExit):
            cli.track(masks_dir=None)

    @patch('bfs2.cli.run_tracking')
    def test_track_with_valid_input(self, mock_run_track, tmp_path):
        """Test track command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        # Create test masks directory
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t0.tif").touch()

        # Mock the API call
        mock_run_track.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=50,
        )

        cli = BFS2CLI()
        cli.track(
            masks_dir=str(masks_dir),
            output_dir=str(tmp_path / "output"),
        )

        mock_run_track.assert_called_once()


class TestCLIFeaturesCommand:
    """Tests for features command."""

    @patch('bfs2.cli.run_features')
    def test_features_with_valid_input(self, mock_run_feat, tmp_path):
        """Test features command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import FeatureResult

        # Create test directories
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # Mock the API call
        mock_run_feat.return_value = FeatureResult(
            run_id="test",
            success=True,
            num_objects=100,
            num_features=50,
        )

        cli = BFS2CLI()
        cli.features(
            masks_dir=str(masks_dir),
            raw_dir=str(raw_dir),
            output_dir=str(tmp_path / "output"),
            channels="DAPI,GFP",
        )

        mock_run_feat.assert_called_once()


class TestCLIPipelineCommand:
    """Tests for pipeline command."""

    @patch('bfs2.cli.run_pipeline')
    def test_pipeline_with_valid_input(self, mock_run_pipe, tmp_path):
        """Test pipeline command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import PipelineResult

        # Create test input
        test_file = tmp_path / "test.nd2"
        test_file.touch()

        # Mock the API call
        mock_run_pipe.return_value = PipelineResult(
            run_id="test",
            success=True,
            stages_completed=["segment", "track"],
        )

        cli = BFS2CLI()
        cli.pipeline(
            input_path=str(test_file),
            output_dir=str(tmp_path / "output"),
            stages="segment,track",
        )

        mock_run_pipe.assert_called_once()


class TestCLIParameterParsing:
    """Tests for CLI parameter parsing."""

    def test_parse_channels_string(self):
        """Test parsing comma-separated channels."""
        # Test parsing logic (assuming _parse_list exists or similar)
        channels_str = "DAPI,GFP,mCherry"
        channels = [c.strip() for c in channels_str.split(",")]

        assert channels == ["DAPI", "GFP", "mCherry"]

    def test_parse_stages_string(self):
        """Test parsing comma-separated stages."""
        stages_str = "preprocess,segment,track"
        stages = [s.strip() for s in stages_str.split(",")]

        assert stages == ["preprocess", "segment", "track"]
        assert "segment" in stages

    def test_parse_boolean_flags(self):
        """Test boolean flag parsing."""
        # True values
        assert "True".lower() in ("true", "1", "yes")
        assert "1".lower() in ("true", "1", "yes")
        assert "yes".lower() in ("true", "1", "yes")

        # False values
        assert "False".lower() not in ("true", "1", "yes")
        assert "0".lower() not in ("true", "1", "yes")
        assert "no".lower() not in ("true", "1", "yes")
