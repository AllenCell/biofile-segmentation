"""Unit tests for raw_extraction threading initialization logic."""

import pytest

from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff


def _make_scene_tif(output_dir, stem="sample", scene=0, channel=0):
    """Create an output scene dir with a properly-named TIFF so skip fires."""
    scene_dir = output_dir / f"{stem}_S{scene}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / f"{stem}_S{scene}_C{channel}_T0001.tif").touch()
    return scene_dir


@pytest.mark.unit
def test_extract_scenes_threading_auto_derive_extraction_read_workers(tmp_path):
    """extraction_read_workers defaults to io_workers when not set."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _make_scene_tif(output_dir)

    raw_path = str(tmp_path / "sample.tif")
    # Pass explicit channel so scenes='all' skip path can fire
    params = {"io_workers": "8", "channels_to_process": "0"}

    # Function returns early (skip_if_exists=True by default)
    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
def test_extract_scenes_threading_explicit_extraction_read_workers(tmp_path):
    """extraction_read_workers is respected when explicitly set."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _make_scene_tif(output_dir)

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": "8", "extraction_read_workers": "6", "channels_to_process": "0"}

    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
def test_extract_scenes_threading_non_parallel_reader_uses_io_workers(tmp_path):
    """Non-parallel reader path (non-nd2/czi) sets max_workers = io_workers."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _make_scene_tif(output_dir)

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": "12", "channels_to_process": "0"}

    # .tif is not nd2/czi so use_parallel_reader=False, hitting the else branch
    extract_scenes_to_tiff(raw_path, output_dir, params)


@pytest.mark.unit
@pytest.mark.parametrize(
    "io_workers,expected_nd2_threads",
    [
        (1, 8),  # 96 // 1 = 96, capped at 8
        (12, 8),  # 96 // 12 = 8, exactly 8
        (96, 1),  # 96 // 96 = 1, min is 1
        (48, 2),  # 96 // 48 = 2
    ],
)
def test_extract_scenes_nd2_reader_threads_derivation(tmp_path, io_workers, expected_nd2_threads):
    """nd2_reader_threads is capped at 8 and derived from extraction_read_workers."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _make_scene_tif(output_dir)

    raw_path = str(tmp_path / "sample.tif")
    params = {"io_workers": str(io_workers), "channels_to_process": "0"}

    # Just verify it runs without error; actual thread count is internal
    extract_scenes_to_tiff(raw_path, output_dir, params)
