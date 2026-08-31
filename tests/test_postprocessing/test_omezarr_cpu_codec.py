"""The CPU write path must encode with the codec the array actually declares.

`_direct_store_compressed` writes chunk files by hand, bypassing zarr's codec
pipeline. That is only sound while the bytes it produces match what the pipeline
would have produced. Without `zstandard` installed the array is created with
Blosc(zstd, BITSHUFFLE), whose framing differs, so every hand-written chunk was
unreadable -- the conversion reported success and reads failed later with
"error during blosc decompression: -1".
"""

from __future__ import annotations

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
numcodecs = pytest.importorskip("numcodecs")


class _FakeV2Metadata:
    def __init__(self, compressor):
        self.compressor = compressor


class _FakeArray:
    def __init__(self, compressor):
        self.metadata = _FakeV2Metadata(compressor)


@pytest.mark.unit
def test_blosc_arrays_do_not_take_the_direct_chunk_write_path():
    """Test that a Blosc-compressed array refuses hand-written chunk files.

    Blosc wraps the zstd payload in its own header, so a bare zstd frame written
    straight to the chunk file cannot be decoded back.
    """
    from bfs2.postprocessing.omezarr_converter import _writes_bare_zstd_frames

    blosc = numcodecs.Blosc(cname="zstd", clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
    assert not _writes_bare_zstd_frames(_FakeArray(blosc)), (
        "Blosc framing differs from a bare zstd frame, so the direct chunk-write "
        "path must be refused for it; allowing it writes chunks that fail to "
        "decompress on every read."
    )


@pytest.mark.unit
def test_bare_zstd_arrays_still_take_the_fast_path():
    """Test that a raw-zstd codec keeps the direct chunk-write optimisation."""
    from bfs2.postprocessing.omezarr_converter import _writes_bare_zstd_frames

    assert _writes_bare_zstd_frames(_FakeArray(numcodecs.Zstd(level=1))), (
        "numcodecs.Zstd encodes to a bare zstd frame, which is exactly what the "
        "direct path writes, so the fast path must stay enabled."
    )


@pytest.mark.unit
def test_unknown_codecs_are_refused_rather_than_guessed():
    """Test that an unrecognised codec falls back to encoding through zarr."""
    from bfs2.postprocessing.omezarr_converter import _writes_bare_zstd_frames

    assert not _writes_bare_zstd_frames(_FakeArray(numcodecs.LZ4())), (
        "An unrecognised codec must not be assumed zstd-compatible: guessing "
        "wrong writes a store that reports success and fails on every read."
    )


@pytest.mark.unit
def test_blosc_store_round_trips_through_the_cpu_path(tmp_path, monkeypatch):
    """Test that a Blosc store written by the CPU path reads back intact.

    This is the end-to-end regression: it fails against the previous code with a
    blosc decompression error, which is what CI hit on machines lacking the
    optional `zstandard` package.
    """
    tifffile = pytest.importorskip("tifffile")
    import bfs2.postprocessing.omezarr_converter as oz

    # Reproduce the environment that triggers it: no zstandard, no nvcomp.
    monkeypatch.setattr(oz, "HAVE_ZSTANDARD", False)
    monkeypatch.setattr(oz, "HAVE_NVCOMP", False)

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4096, size=(3, 16, 16), dtype=np.uint16)
    src = tmp_path / "t000_c0.tif"
    tifffile.imwrite(src, vol)

    store = tmp_path / "out.zarr"
    root = zarr.open_group(store, mode="w", zarr_format=2)
    arr = root.create_array(
        "0",
        shape=(1, 1, *vol.shape),
        chunks=(1, 1, *vol.shape),
        dtype=np.uint16,
        compressors=[numcodecs.Blosc(cname="zstd", clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)],
    )

    oz._direct_store_compressed(
        organized={(0, 0): str(src)},
        zarr_array=arr,
        shape_5d=(1, 1, *vol.shape),
        dtype=np.dtype(np.uint16),
        threads=1,
        nvcomp_device_ids=[],
    )

    read_back = np.asarray(arr[0, 0])
    assert np.array_equal(read_back, vol), (
        "The store written through the CPU path did not read back byte-identical; "
        "the hand-written chunk does not match the array's declared codec."
    )
