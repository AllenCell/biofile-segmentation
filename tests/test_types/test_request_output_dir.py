"""Tests for BaseRequest output_dir / project_root resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.types.requests import (
    BaseRequest,
    FeatureRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)


@pytest.mark.unit
class TestBaseRequestOutputDirResolution:
    """BaseRequest anchors relative output_dir against project_root."""

    def test_absolute_output_dir_passes_through(self, tmp_path):
        req = BaseRequest(output_dir=tmp_path)
        assert req.output_dir == tmp_path
        assert Path(req.output_dir).is_absolute()

    def test_relative_output_dir_without_project_root_raises(self):
        with pytest.raises(ValueError, match="output_dir=.*is relative"):
            BaseRequest(output_dir=Path("preprocessed"))

    def test_relative_output_dir_with_project_root_resolves(self, tmp_path):
        req = BaseRequest(output_dir=Path("preprocessed"), project_root=tmp_path)
        assert req.output_dir == (tmp_path / "preprocessed").resolve()
        assert Path(req.output_dir).is_absolute()

    def test_string_output_dir_is_converted_and_anchored(self, tmp_path):
        req = BaseRequest(output_dir="preprocessed", project_root=str(tmp_path))
        assert req.output_dir == (tmp_path / "preprocessed").resolve()

    def test_default_relative_output_dir_without_project_root_raises(self):
        # Default output_dir is Path("project") (relative); must fail closed
        # rather than silently resolving against CWD.
        with pytest.raises(ValueError, match="output_dir=.*is relative"):
            BaseRequest()

    def test_relative_project_root_raises(self):
        # A relative project_root would re-introduce the CWD-fallback bug this
        # PR is removing. Must fail closed even if output_dir is relative too
        # (we don't want the "anchor" itself to depend on CWD).
        with pytest.raises(ValueError, match="project_root=.*is relative"):
            BaseRequest(output_dir=Path("preprocessed"), project_root=Path("proj"))

    def test_relative_project_root_raises_even_with_absolute_output_dir(self, tmp_path):
        with pytest.raises(ValueError, match="project_root=.*is relative"):
            BaseRequest(output_dir=tmp_path, project_root=Path("proj"))

    def test_preprocess_request_enforces_absolute(self, tmp_path):
        req = PreprocessRequest(
            input_path=tmp_path / "in.nd2",
            output_dir=Path("preprocessed"),
            project_root=tmp_path,
        )
        assert Path(req.output_dir).is_absolute()
        assert req.output_dir == (tmp_path / "preprocessed").resolve()

    def test_segmentation_request_enforces_absolute(self, tmp_path):
        with pytest.raises(ValueError, match="output_dir=.*is relative"):
            SegmentationRequest(input_path=tmp_path / "in.nd2", output_dir=Path("masks"))

    def test_tracking_request_enforces_absolute(self, tmp_path):
        with pytest.raises(ValueError, match="output_dir=.*is relative"):
            TrackingRequest(masks_dir=tmp_path / "masks", output_dir=Path("tracks"))

    def test_feature_request_enforces_absolute(self, tmp_path):
        with pytest.raises(ValueError, match="output_dir=.*is relative"):
            FeatureRequest(
                masks_dir=tmp_path / "masks",
                raw_dir=tmp_path / "raw",
                output_dir=Path("features"),
            )
