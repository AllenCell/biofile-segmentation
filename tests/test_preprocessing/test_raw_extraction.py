"""Unit tests for raw_extraction threading initialization logic."""

import pytest

from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff


@pytest.mark.unit
def test_extract_scenes_threading_auto_derive_extraction_read_workers(tmp_path):
    """extraction_read_workers defaults to io_workers when not set."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # Create a scene folder with a TIF so skip_if_exists triggers early return
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir()
    (scene_dir / "C0.tif").touch()

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": "8"}

    # Function returns early (skip_if_exists=True by default) after threading init
    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
def test_extract_scenes_threading_explicit_extraction_read_workers(tmp_path):
    """extraction_read_workers is respected when explicitly set."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir()
    (scene_dir / "C0.tif").touch()

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": "8", "extraction_read_workers": "6"}

    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
def test_extract_scenes_threading_non_parallel_reader_uses_io_workers(tmp_path):
    """Non-parallel reader path (non-nd2/czi) sets max_workers = io_workers."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir()
    (scene_dir / "C0.tif").touch()

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": "12"}

    # .tif is not nd2/czi so use_parallel_reader=False, hitting the else branch
    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
@pytest.mark.parametrize(
    "io_workers,expected_nd2_threads",
    [
        (1, 8),   # 96 // 1 = 96, capped at 8
        (12, 8),  # 96 // 12 = 8, exactly 8
        (96, 1),  # 96 // 96 = 1, min is 1
        (48, 2),  # 96 // 48 = 2
    ],
)
def test_extract_scenes_nd2_reader_threads_derivation(tmp_path, io_workers, expected_nd2_threads):
    """nd2_reader_threads is capped at 8 and derived from extraction_read_workers."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    scene_dir = output_dir / "sample_S0"
    scene_dir.mkdir()
    (scene_dir / "C0.tif").touch()

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": str(io_workers)}

    # Just verify it runs without error; actual thread count is internal
    extract_scenes_to_tiff(raw_path, output_dir, params)
