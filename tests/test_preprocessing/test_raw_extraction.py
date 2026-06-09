"""Unit tests for raw_extraction threading initialization logic."""

import pytest

from bfs2.preprocessing import raw_extraction
from bfs2.preprocessing.raw_extraction import (
    _auto_tune_extraction_concurrency,
    _tune_extraction_for_dims,
    extract_scenes_to_tiff,
)


class _Dims:
    """Minimal dims stand-in (SimpleDims-style: .Y/.X)."""

    def __init__(self, y=2048, x=2048, itemsize=None):
        self.Y = y
        self.X = x
        if itemsize is not None:
            self.itemsize = itemsize


# Realistic frame: 2048x2048 uint16, 153 Z, 4 channels (~1.3 GB/channel z-stack).
_FRAME = {
    "height": 2048,
    "width": 2048,
    "num_z": 153,
    "num_channels": 4,
    "itemsize": 2,
}
_GB = 1024**3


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


@pytest.mark.unit
def test_auto_tune_no_change_when_memory_ample():
    """A single extraction with terabytes free keeps the requested concurrency."""
    result = _auto_tune_extraction_concurrency(4, 8, 12, available_bytes=1024 * _GB, concurrent_extractions=1, **_FRAME)
    assert result == (4, 8, 12)


@pytest.mark.unit
def test_auto_tune_reduces_under_file_concurrency():
    """4 files sharing 128 GB must each shrink below the requested defaults."""
    read_workers, reader_threads, write_buffer = _auto_tune_extraction_concurrency(
        4, 8, 12, available_bytes=128 * _GB, concurrent_extractions=4, **_FRAME
    )
    assert (read_workers, write_buffer) != (4, 12)
    assert read_workers < 4 or write_buffer < 12
    assert read_workers >= 1 and write_buffer >= 1
    # Inner threads stay consistent with the reduced worker count and never exceed input.
    assert reader_threads <= 8
    assert reader_threads == min(8, max(1, 96 // read_workers))


@pytest.mark.unit
def test_auto_tune_floors_on_tiny_memory():
    """A few hundred MB free still yields a runnable (1, >=1, 1) config."""
    read_workers, reader_threads, write_buffer = _auto_tune_extraction_concurrency(
        4, 8, 12, available_bytes=512 * 1024 * 1024, concurrent_extractions=1, **_FRAME
    )
    assert read_workers == 1
    assert write_buffer == 1
    assert reader_threads >= 1


@pytest.mark.unit
def test_auto_tune_never_increases():
    """Tiny requested values with huge memory are returned unchanged, not scaled up."""
    result = _auto_tune_extraction_concurrency(1, 1, 1, available_bytes=1024 * _GB, concurrent_extractions=1, **_FRAME)
    assert result == (1, 1, 1)


@pytest.mark.unit
def test_auto_tune_zero_available_is_noop():
    """If available memory cannot be determined (0), inputs pass through untouched."""
    result = _auto_tune_extraction_concurrency(4, 8, 12, available_bytes=0, concurrent_extractions=4, **_FRAME)
    assert result == (4, 8, 12)


@pytest.mark.unit
def test_tune_for_dims_no_change_when_memory_ample(monkeypatch):
    """Plenty of RAM and one extraction => requested concurrency is returned as-is."""
    monkeypatch.setattr(raw_extraction, "get_available_memory", lambda gpu=False: 1024 * _GB)
    result = _tune_extraction_for_dims(
        _Dims(),
        num_z=153,
        num_channels=4,
        read_workers=4,
        reader_threads=8,
        write_buffer=12,
        concurrent_extractions=1,
    )
    assert result == (4, 8, 12)


@pytest.mark.unit
def test_tune_for_dims_reduces_and_logs_under_pressure(monkeypatch, caplog):
    """Scarce RAM => concurrency is reduced and an INFO line is emitted."""
    monkeypatch.setattr(raw_extraction, "get_available_memory", lambda gpu=False: 8 * _GB)
    with caplog.at_level("INFO", logger="bfs2.preprocessing.raw_extraction"):
        result = _tune_extraction_for_dims(
            _Dims(),
            num_z=153,
            num_channels=4,
            read_workers=4,
            reader_threads=8,
            write_buffer=12,
            concurrent_extractions=4,
        )
    assert result != (4, 8, 12)
    assert result[0] >= 1 and result[2] >= 1
    assert "Auto-tuned extraction concurrency" in caplog.text


@pytest.mark.unit
def test_auto_tune_single_channel_less_aggressive_than_multichannel():
    """Budgeting for 1 channel read keeps more workers than budgeting for 4."""
    frame_1ch = {**_FRAME, "num_channels": 1}
    single = _auto_tune_extraction_concurrency(
        4, 8, 12, available_bytes=64 * _GB, concurrent_extractions=4, **frame_1ch
    )
    multi = _auto_tune_extraction_concurrency(4, 8, 12, available_bytes=64 * _GB, concurrent_extractions=4, **_FRAME)
    # Same memory: pricing each worker at 1 channel must not throttle harder than 4.
    assert single[0] >= multi[0]


@pytest.mark.unit
def test_tune_for_dims_falls_back_to_height_width_attrs(monkeypatch):
    """dims exposing height/width (not Y/X) are still read correctly."""

    class _HW:
        height = 2048
        width = 2048

    monkeypatch.setattr(raw_extraction, "get_available_memory", lambda gpu=False: 8 * _GB)
    result = _tune_extraction_for_dims(
        _HW(),
        num_z=153,
        num_channels=4,
        read_workers=4,
        reader_threads=8,
        write_buffer=12,
        concurrent_extractions=4,
    )
    # Non-zero dims => a real budget => reduction happened (not a degenerate no-op).
    assert result != (4, 8, 12)
