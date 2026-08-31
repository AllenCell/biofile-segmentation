"""Tests that request dataclasses keep remote input URLs as strings.

Path(...) on "s3://bucket/x.nd2" yields "s3:/bucket/x.nd2", which no reader can
fetch and which the run manifest and pipeline log then record verbatim.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.types.requests import PipelineRequest, PreprocessRequest

REMOTE_URLS = [
    "s3://bucket/scene.nd2",
    "gs://bucket/scene.nd2",
    "https://host/scene.nd2",
]


@pytest.mark.unit
@pytest.mark.parametrize("url", REMOTE_URLS)
def test_pipeline_request_keeps_a_remote_input_path_as_a_string(url, tmp_path):
    """Test that PipelineRequest does not mangle a remote input_path into a Path."""
    req = PipelineRequest(input_path=url, output_dir=tmp_path)
    assert req.input_path == url
    assert isinstance(req.input_path, str)


@pytest.mark.unit
@pytest.mark.parametrize("url", REMOTE_URLS)
def test_preprocess_request_keeps_a_remote_input_path_as_a_string(url, tmp_path):
    """Test that PipelineRequest matches the guard PreprocessRequest already had."""
    req = PreprocessRequest(input_path=url, output_dir=tmp_path)
    assert req.input_path == url


@pytest.mark.unit
def test_pipeline_request_still_converts_a_local_input_path(tmp_path):
    """Test that the URL guard does not stop local strings becoming Paths."""
    req = PipelineRequest(input_path=str(tmp_path / "scene.nd2"), output_dir=tmp_path)
    assert req.input_path == Path(tmp_path / "scene.nd2")
