"""Tests for standalone single OME-TIFF/TIFF preprocess input (Issue #8).

A single .tif/.tiff/.ome.tif/.ome.tiff file passed to the standalone
preprocess entry is routed through the TIFF-directory handling, rather than
raising "Unsupported input type". The file itself is handed over (staging
stages that one file under its own stem), not its parent directory.
"""

from unittest.mock import patch

import pytest

from bfs2.preprocessing import orchestrator
from bfs2.preprocessing.orchestrator import _is_tiff_file, run_preprocessing_pipeline


@pytest.mark.unit
def test_is_tiff_file_recognizes_ome_tiff_variants():
    """_is_tiff_file accepts .tif/.tiff/.ome.tif/.ome.tiff (Issue #8)."""
    assert _is_tiff_file("scene.tif")
    assert _is_tiff_file("scene.tiff")
    assert _is_tiff_file("scene.ome.tif")
    assert _is_tiff_file("scene.ome.tiff")
    assert not _is_tiff_file("scene.nd2")
    assert not _is_tiff_file("paths.csv")
    assert not _is_tiff_file("/data/scene_dir")


@pytest.mark.unit
def test_run_preprocessing_pipeline_single_ometiff_routes_as_tiff_directory(tmp_path):
    """A single .ome.tif input is routed as TIFF input, not rejected (Issue #8)."""
    tiff_file = tmp_path / "scene.ome.tif"
    tiff_file.write_bytes(b"")  # content irrelevant; processing is mocked
    output_dir = tmp_path / "out"

    sentinel = {"success": True, "stages_run": ["mock"], "channels_processed": []}

    with patch.object(orchestrator, "_process_tiff_directory", return_value=sentinel) as mock_proc:
        result = run_preprocessing_pipeline(
            input_path=tiff_file,
            output_dir=output_dir,
            denoise=False,
        )

    # Must not fall through to the "Unsupported input type" ValueError handler.
    assert result is sentinel
    mock_proc.assert_called_once()
    # The file itself, not its folder: the folder may hold other TIFFs.
    assert mock_proc.call_args.kwargs["tiff_dir"] == tiff_file


@pytest.mark.unit
def test_run_preprocessing_pipeline_unsupported_input_still_rejected(tmp_path):
    """A non-CSV/raw/TIFF file still reports an unsupported-input error (Issue #8)."""
    bogus = tmp_path / "data.xyz"
    bogus.write_bytes(b"")
    output_dir = tmp_path / "out"

    result = run_preprocessing_pipeline(
        input_path=bogus,
        output_dir=output_dir,
        denoise=False,
    )

    assert result["success"] is False
    assert "Unsupported input type" in result["error"]
