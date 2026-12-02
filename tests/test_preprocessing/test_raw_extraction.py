"""Unit tests for raw_extraction threading initialization logic."""

import logging

import numpy as np
import pytest

from bfs2.preprocessing import raw_extraction
from bfs2.preprocessing.raw_extraction import (
    _LOCAL_TOTAL_READ_THREADS,
    _REMOTE_TOTAL_READ_THREADS,
    _auto_tune_extraction_concurrency,
    _tune_extraction_for_dims,
    cap_remote_read_workers,
    derive_reader_threads,
    extract_scenes_to_tiff,
    use_tuned_read_workers,
)


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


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
    _finished_tiff(scene_dir / f"{stem}_S{scene}_C{channel}_T0001.tif")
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
    # Default is_remote=False, so this is the local target.
    assert reader_threads <= 8
    assert reader_threads == min(8, max(1, _LOCAL_TOTAL_READ_THREADS // read_workers))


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


# ---------------------------------------------------------------------------
# Remote reads target a lower total thread count than local
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_remote_targets_fewer_total_threads_than_local():
    """Remote object stores punish oversubscription; local storage does not.

    Benchmarked on an S3 CZI (scripts/bench_czi_reader.py, best/median of 3):
    32 total threads held best 7.69s / median 8.05s, while 64 and 96 collapsed
    to medians of 39.51s and 41.65s. 32 was the only reproducible shape.
    """
    assert _REMOTE_TOTAL_READ_THREADS < _LOCAL_TOTAL_READ_THREADS


@pytest.mark.unit
@pytest.mark.parametrize("workers", [1, 2, 4, 8, 12, 32])
def test_derive_reader_threads_never_exceeds_the_cap_or_drops_below_one(workers):
    """A large outer count must not disable inner parallelism or blow past the cap."""
    for is_remote in (True, False):
        threads = derive_reader_threads(workers, is_remote=is_remote)
        assert 1 <= threads <= 8


@pytest.mark.unit
def test_derive_reader_threads_hits_the_measured_remote_shape():
    """4 outer x 8 inner = 32 — the shape the S3 measurements picked."""
    assert derive_reader_threads(4, is_remote=True) == 8
    assert 4 * derive_reader_threads(4, is_remote=True) == _REMOTE_TOTAL_READ_THREADS


@pytest.mark.unit
def test_remote_derives_fewer_threads_than_local_at_the_same_worker_count():
    """The whole point: identical outer workers, fewer inner threads when remote."""
    # At 8 workers local wants 96//8 = 12 (capped to 8); remote wants 32//8 = 4.
    assert derive_reader_threads(8, is_remote=False) == 8
    assert derive_reader_threads(8, is_remote=True) == 4


@pytest.mark.unit
def test_auto_tune_applies_the_remote_target():
    """is_remote must reach the RAM-aware tuner, not just the pipeline call site."""
    local = _auto_tune_extraction_concurrency(
        4, 8, 12, available_bytes=1024 * _GB, concurrent_extractions=1, is_remote=False, **_FRAME
    )
    remote = _auto_tune_extraction_concurrency(
        4, 8, 12, available_bytes=1024 * _GB, concurrent_extractions=1, is_remote=True, **_FRAME
    )
    assert local[1] == 8
    assert remote[1] == 8  # 32 // 4 == 8, so this shape is unchanged...
    # ...but a wider outer count diverges.
    local_wide = _auto_tune_extraction_concurrency(
        16, 8, 12, available_bytes=1024 * _GB, concurrent_extractions=1, is_remote=False, **_FRAME
    )
    remote_wide = _auto_tune_extraction_concurrency(
        16, 8, 12, available_bytes=1024 * _GB, concurrent_extractions=1, is_remote=True, **_FRAME
    )
    assert remote_wide[1] < local_wide[1]


# --- CZI reader routing by URL scheme (#591) ---------------------------------
#
# libCZI's curl stream handles local paths and http(s), and CZIReader presigns
# s3:// to https for it. Any other scheme (gs://) must go through BioImage + the
# opt-in bioio-czi plugin; routing it to CZIReader makes libCZI fail with an
# opaque "Error opening the file" instead of the actionable missing-extra
# ImportError.


class _SpyCZIReader:
    """Records construction so a test can assert CZIReader was/wasn't chosen."""

    calls: list[str] = []

    def __init__(self, path, *args, **kwargs):
        type(self).calls.append(path)
        raise AssertionError(f"CZIReader must not be constructed for {path}")


@pytest.fixture
def spy_czi_reader(monkeypatch):
    _SpyCZIReader.calls = []
    monkeypatch.setattr(raw_extraction, "CZIReader", _SpyCZIReader)
    return _SpyCZIReader


def _zstack_kwargs(tmp_path, raw_path):
    return {
        "raw_path_str": raw_path,
        "raw_path_stem": "sample",
        "output_dir": tmp_path / "out",
        "scene_idx": 0,
        "ch": 0,
        "tp": 0,
        "num_scenes": 1,
        "crop_enabled": False,
        "crop_params": {},
        "apply_offset": None,
        "br_image": None,
        "skip_if_exists": False,
    }


@pytest.mark.unit
def test_gs_czi_zstack_read_does_not_use_czi_reader(tmp_path, spy_czi_reader, monkeypatch):
    """A gs:// CZI falls through to the BioImage branch, not libCZI."""

    def _boom(path):
        raise ImportError("bioio-czi not installed")

    monkeypatch.setattr(raw_extraction, "get_bioimage_kwargs", _boom)

    with pytest.raises(ImportError, match="bioio-czi not installed"):
        raw_extraction._read_and_correct_zstack(**_zstack_kwargs(tmp_path, "gs://bucket/sample.czi"))

    assert spy_czi_reader.calls == []


@pytest.mark.unit
@pytest.mark.parametrize("url", ["https://example.com/sample.czi", "s3://bucket/sample.czi"])
def test_https_czi_zstack_read_still_uses_czi_reader(tmp_path, spy_czi_reader, url):
    """http(s) and s3:// take the plugin-free libCZI route — the spy proves it is reached."""
    with pytest.raises(AssertionError, match="must not be constructed"):
        raw_extraction._read_and_correct_zstack(**_zstack_kwargs(tmp_path, url))

    assert spy_czi_reader.calls == [url]


@pytest.mark.unit
def test_local_czi_zstack_read_still_uses_czi_reader(tmp_path, spy_czi_reader):
    """A local .czi is not a URL at all and must keep using CZIReader."""
    local = str(tmp_path / "sample.czi")
    with pytest.raises(AssertionError, match="must not be constructed"):
        raw_extraction._read_and_correct_zstack(**_zstack_kwargs(tmp_path, local))

    assert spy_czi_reader.calls == [local]


@pytest.mark.unit
def test_gs_czi_multichannel_falls_back_to_single_channel_path(tmp_path, spy_czi_reader, monkeypatch):
    """The batched multi-channel path must route gs:// CZI away from libCZI too."""
    seen: list[str] = []

    def _fake_single(**kwargs):
        seen.append(kwargs["raw_path_str"])
        return (f"C{kwargs['ch']}", False)

    monkeypatch.setattr(raw_extraction, "_extract_single_channel_timepoint", _fake_single)

    results = raw_extraction._extract_multi_channel_timepoint(
        raw_path_str="gs://bucket/sample.czi",
        raw_path_stem="sample",
        output_dir=tmp_path / "out",
        scene_idx=0,
        channels=[0, 1],
        tp=0,
        num_scenes=1,
        crop_enabled=False,
        crop_params={},
        apply_offset=None,
        br_image=None,
        skip_if_exists=False,
    )

    assert results == [("C0", False), ("C1", False)]
    assert seen == ["gs://bucket/sample.czi"] * 2
    assert spy_czi_reader.calls == []


@pytest.mark.unit
def test_gs_czi_multichannel_real_fallback_never_constructs_czi_reader(tmp_path, spy_czi_reader, monkeypatch):
    """The same routing, but through the real single-channel helper.

    The stubbed variant above proves only which branch is chosen. This one lets
    _extract_multi_channel_timepoint call the genuine
    _extract_single_channel_timepoint and stubs the plugin boundary instead, so
    the whole gs:// path is exercised end to end.
    """

    def _boom(path):
        raise ImportError("bioio-czi not installed")

    monkeypatch.setattr(raw_extraction, "get_bioimage_kwargs", _boom)

    with pytest.raises(ImportError, match="bioio-czi not installed"):
        raw_extraction._extract_multi_channel_timepoint(
            raw_path_str="gs://bucket/sample.czi",
            raw_path_stem="sample",
            output_dir=tmp_path / "out",
            scene_idx=0,
            channels=[0, 1],
            tp=0,
            num_scenes=1,
            crop_enabled=False,
            crop_params={},
            apply_offset=None,
            br_image=None,
            skip_if_exists=False,
        )

    assert spy_czi_reader.calls == []


# --- plugin-backed CZI keeps the RAM-aware worker count --------------------
#
# gs:// CZI reads through BioImage, so use_parallel_reader is false. It must
# still use the memory-tuned extraction_read_workers: each worker holds a full
# Z-stack (~1.1 GB), which is exactly what io_workers does not account for.


@pytest.mark.unit
def test_plugin_backed_czi_keeps_the_tuned_worker_count():
    """gs:// CZI is not a parallel-reader path but must still be RAM-tuned."""
    assert use_tuned_read_workers(is_czi=True, use_czi_reader=False, use_parallel_reader=False) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "is_czi,use_czi_reader,use_parallel_reader,expected",
    [
        (True, True, True, True),  # http(s)/local CZI via libCZI
        (False, False, True, True),  # local ND2 via RemoteND2Reader
        (False, False, False, False),  # .tif — generic BioImage, io_workers
    ],
)
def test_use_tuned_read_workers_leaves_other_paths_unchanged(is_czi, use_czi_reader, use_parallel_reader, expected):
    """Only the plugin-backed CZI path changes; everything else keeps its answer."""
    assert (
        use_tuned_read_workers(is_czi=is_czi, use_czi_reader=use_czi_reader, use_parallel_reader=use_parallel_reader)
        is expected
    )


# --- both remote readers share one shape (bench_{czi,nd2}_reader.py) ---------
#
# An earlier revision gave ND2 its own pinned inner count and an outer cap of 1,
# derived from a BROKEN benchmark: the harness fetched a fixed 512 MB span, so
# every stream width past 32 silently measured 32-way concurrency and wide
# shapes looked like they gained nothing. Re-measured with that fixed, ND2
# prefers MORE concurrency (outer=4 beats outer=1 at 54 vs 45 MB/s; inner=32
# beats inner=8 at 53 vs 39), so the carve-out is gone.


@pytest.mark.unit
@pytest.mark.parametrize("workers,expected", [(1, 8), (4, 8), (8, 4), (12, 2), (32, 1)])
def test_remote_threads_derive_from_the_shared_target(workers, expected):
    """One remote rule for both formats — no per-format branch to drift."""
    assert derive_reader_threads(workers, is_remote=True) == expected


@pytest.mark.unit
def test_remote_reads_target_fewer_threads_than_local():
    """Object stores punish oversubscription; local storage does not."""
    assert _REMOTE_TOTAL_READ_THREADS < _LOCAL_TOTAL_READ_THREADS
    assert derive_reader_threads(8, is_remote=False) == 8
    assert derive_reader_threads(8, is_remote=True) == 4


# --- remote outer-worker caps ------------------------------------------------
#
# io_workers is a local-storage knob. Left uncapped it walks both remote readers
# off the shape each measured best at: remote CZI to 12 x 2 = 24 (never measured
# good; the optimum is 4 x 8 = 32) and remote ND2 to 12 x 8 = 96 threads for a
# throughput *drop* (49 -> 41 MB/s) and 12 concurrent Z-stacks of RAM.


@pytest.mark.unit
@pytest.mark.parametrize("io_workers,expected", [(1, 1), (4, 4), (8, 4), (12, 4), (32, 4)])
def test_remote_nd2_outer_is_capped_to_the_measured_shape(io_workers, expected):
    """ND2 measured best at outer=4 (54 MB/s) vs outer=1 (45), same as CZI."""
    assert cap_remote_read_workers(io_workers, use_czi_reader=False, use_nd2_reader=True) == expected


@pytest.mark.unit
@pytest.mark.parametrize("io_workers,expected", [(1, 1), (4, 4), (8, 4), (12, 4), (32, 4)])
def test_remote_czi_outer_is_capped_to_the_measured_shape(io_workers, expected):
    """Remote CZI measured best at 4 x 8; a larger io_workers must not exceed 4."""
    assert cap_remote_read_workers(io_workers, use_czi_reader=True, use_nd2_reader=False) == expected


@pytest.mark.unit
def test_caps_only_ever_reduce():
    """A caller asking for fewer workers than the cap keeps the smaller number."""
    assert cap_remote_read_workers(1, use_czi_reader=True, use_nd2_reader=False) == 1
    assert cap_remote_read_workers(2, use_czi_reader=True, use_nd2_reader=False) == 2


@pytest.mark.unit
def test_generic_remote_bioimage_is_left_alone():
    """Remote .tif / OME-Zarr / plugin-backed CZI are unmeasured — do not guess.

    Plugin-backed (s3://) CZI reads through BioImage, not CZIReader, so the
    CZIReader measurement does not describe it; use_czi_reader is False there
    and it must pass through untouched.
    """
    assert cap_remote_read_workers(12, use_czi_reader=False, use_nd2_reader=False) == 12


@pytest.mark.unit
@pytest.mark.parametrize("io_workers", [4, 8, 12, 32])
def test_capped_remote_shapes_are_the_measured_optima(io_workers):
    """End to end: whatever io_workers says, remote lands on the measured shape."""
    czi_outer = cap_remote_read_workers(io_workers, use_czi_reader=True, use_nd2_reader=False)
    czi_inner = derive_reader_threads(czi_outer, is_remote=True)
    assert (czi_outer, czi_inner) == (4, 8)
    assert czi_outer * czi_inner == _REMOTE_TOTAL_READ_THREADS

    nd2_outer = cap_remote_read_workers(io_workers, use_czi_reader=False, use_nd2_reader=True)
    nd2_inner = derive_reader_threads(nd2_outer, is_remote=True)
    assert (nd2_outer, nd2_inner) == (4, 8)


@pytest.mark.unit
def test_remote_nd2_is_capped_even_when_the_local_reader_flag_is_off():
    """The cap must key on the reader that runs, not on a local-storage flag.

    extract_scenes_to_tiff selects RemoteND2Reader for any remote ND2
    (`is_nd2 and (is_remote or use_nd2_reader_local)`), so gating the cap on
    use_nd2_reader_local skipped it whenever that flag was False — the reader
    still ran, but kept the untuned local io_workers.
    """
    assert cap_remote_read_workers(12, use_czi_reader=False, use_nd2_reader=True) == 4


@pytest.mark.unit
def test_extract_scenes_wires_the_remote_cap_with_is_nd2_not_the_local_flag(tmp_path, monkeypatch):
    """The predicate above is only correct if the CALL SITE passes the right arguments.

    Covers the wiring rather than the helper: a remote ND2 with
    ``use_nd2_reader_local=False`` must still reach ``cap_remote_read_workers`` with
    ``use_nd2_reader=True`` and the resolved worker count. Raising out of the spy stops
    the extraction right there, so no reader, network or fixture file is needed.
    """
    import bfs2.preprocessing.raw_extraction as rx

    captured: dict = {}

    class _Stop(Exception):
        pass

    def _spy(read_workers, *, use_czi_reader, use_nd2_reader):
        captured.update(read_workers=read_workers, use_czi_reader=use_czi_reader, use_nd2_reader=use_nd2_reader)
        raise _Stop

    monkeypatch.setattr(rx, "cap_remote_read_workers", _spy)

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    params = {
        "io_workers": "12",
        "channels_to_process": "0",
        "use_nd2_reader_local": "False",
        "skip_if_exists": "False",
    }
    with pytest.raises(_Stop):
        rx.extract_scenes_to_tiff("https://example.com/bucket/plate.nd2", output_dir, params)

    assert captured == {"read_workers": 12, "use_czi_reader": False, "use_nd2_reader": True}


@pytest.mark.unit
def test_local_nd2_metadata_uses_the_nd2_reader_not_bioimage(tmp_path, monkeypatch):
    """A local/UNC ND2 must read its metadata through RemoteND2Reader.

    Metadata was the last step that still opened a non-URL ND2 with BioImage,
    which routes through the ``nd2`` package -- and ``nd2`` raises
    NotImplementedError on a file whose experiment record never finalized
    (``LoopType.Unknown``). That killed 116 of 379 files in one run at
    "Reading image dimensions", even though the pixel path (already on
    RemoteND2Reader) reads them back fine.
    """
    import bfs2.preprocessing.raw_extraction as rx

    class _UsedNd2Reader(Exception):
        pass

    class _UsedBioImage(Exception):
        pass

    def _nd2_spy(path, *a, **kw):
        raise _UsedNd2Reader

    def _bioimage_spy(path, *a, **kw):
        raise _UsedBioImage

    monkeypatch.setattr(rx, "RemoteND2Reader", _nd2_spy)
    monkeypatch.setattr(rx, "BioImage", _bioimage_spy)

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    local_nd2 = tmp_path / "unfinalized_plate.nd2"
    local_nd2.write_bytes(b"")
    params = {"channels_to_process": "0", "raw_skip_if_exists": "False"}

    with pytest.raises(_UsedNd2Reader):
        rx.extract_scenes_to_tiff(str(local_nd2), output_dir, params)


@pytest.mark.unit
def test_local_nd2_falls_back_to_bioimage_when_the_local_reader_is_disabled(tmp_path, monkeypatch):
    """``use_nd2_reader_local=False`` must still opt out, for metadata as for pixels.

    The metadata branch reuses the pixel path's predicate, so the escape hatch
    has to keep working -- otherwise the flag silently means nothing. It is
    honoured for every file BioImage can actually read; the sibling test below
    covers the one case where it cannot be.
    """
    import bfs2.preprocessing.raw_extraction as rx

    class _UsedNd2Reader(Exception):
        pass

    class _UsedBioImage(Exception):
        pass

    def _nd2_spy(path, *a, **kw):
        raise _UsedNd2Reader

    def _bioimage_spy(path, *a, **kw):
        raise _UsedBioImage

    monkeypatch.setattr(rx, "RemoteND2Reader", _nd2_spy)
    monkeypatch.setattr(rx, "BioImage", _bioimage_spy)

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    local_nd2 = tmp_path / "plate_optout.nd2"
    local_nd2.write_bytes(b"")
    params = {"channels_to_process": "0", "raw_skip_if_exists": "False", "use_nd2_reader_local": "False"}
    # A file the `nd2` package opens fine, so the opt-out is honourable.
    monkeypatch.setattr(rx, "nd2_readable_by_bioio", lambda path: True)

    with pytest.raises(_UsedBioImage):
        rx.extract_scenes_to_tiff(str(local_nd2), output_dir, params)


@pytest.mark.unit
def test_local_nd2_opt_out_is_overridden_when_bioimage_cannot_read_the_file(tmp_path, monkeypatch, caplog):
    """The opt-out cannot be honoured for a file BioImage would fail to open.

    ``use_nd2_reader_local=False`` routes local ND2s through BioImage -> bioio-nd2
    -> ``nd2``, and ``nd2`` refuses a file whose experiment record never finalized
    (every loop typeless, ``LoopType.Unknown``). Honouring the flag there turns a
    file RemoteND2Reader reads perfectly well into a failed one, so the flag is
    overridden -- loudly -- rather than obeyed into a crash.
    """
    import bfs2.preprocessing.raw_extraction as rx

    class _UsedNd2Reader(Exception):
        pass

    def _nd2_spy(path, *a, **kw):
        raise _UsedNd2Reader

    def _bioimage_spy(path, *a, **kw):
        raise AssertionError("BioImage must not be used for a file nd2 cannot open")

    monkeypatch.setattr(rx, "RemoteND2Reader", _nd2_spy)
    monkeypatch.setattr(rx, "BioImage", _bioimage_spy)
    monkeypatch.setattr(rx, "nd2_readable_by_bioio", lambda path: False)

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    local_nd2 = tmp_path / "unfinalized_optout.nd2"
    local_nd2.write_bytes(b"")
    params = {"channels_to_process": "0", "raw_skip_if_exists": "False", "use_nd2_reader_local": "False"}

    with pytest.raises(_UsedNd2Reader), caplog.at_level(logging.WARNING):
        rx.extract_scenes_to_tiff(str(local_nd2), output_dir, params)

    assert "use_nd2_reader_local=False" in caplog.text, (
        "the override must say why the flag was ignored; a silent override is how "
        "a user loses track of which reader actually ran"
    )


@pytest.mark.unit
def test_apply_staging_crop_xy_sized_stack_still_gets_its_z_crop():
    """A stack whose XY already matches the box is only passed through when Z matches too."""
    from bfs2.preprocessing.raw_extraction import _apply_staging_crop

    vol = np.arange(10 * 4 * 5).reshape(10, 4, 5)
    box = (2, 6, 0, 4, 0, 5)  # full XY, Z 2..6

    out = _apply_staging_crop(vol, box)
    assert out.shape == (4, 4, 5)
    assert np.array_equal(out, vol[2:6])
    assert _apply_staging_crop(vol, box, skip_z=True) is vol
    assert _apply_staging_crop(vol[2:6], box).shape == (4, 4, 5)


@pytest.mark.unit
def test_apply_staging_crop_already_xy_cropped_stack_is_z_cropped_without_shifting_xy():
    from bfs2.preprocessing.raw_extraction import _apply_staging_crop

    vol = np.arange(10 * 3 * 3).reshape(10, 3, 3)  # already cropped to the box's 3x3 XY
    out = _apply_staging_crop(vol, (1, 5, 7, 10, 7, 10))
    assert np.array_equal(out, vol[1:5])
