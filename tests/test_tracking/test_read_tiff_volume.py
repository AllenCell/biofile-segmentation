"""read_tiff_volume returns exactly what tifffile.imread returns, for every layout it reads itself or hands back."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tifffile

from bfs2.tracking import file_utils
from bfs2.tracking.file_utils import read_tiff_volume


def _volume(dtype, shape=(5, 37, 23), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = np.zeros(shape, dtype=dtype)
    vol[1:3, 5:20, 3:15] = rng.integers(1, 200, size=(2, 15, 12)).astype(dtype)  # the rest stays empty strips
    vol[4] = rng.integers(0, 100, size=shape[1:]).astype(dtype)
    return vol


LAYOUTS = [
    {"compression": None},
    {"compression": "lzw"},
    {"compression": "zstd"},
    {"compression": "zlib"},
    {"compression": "adobe_deflate"},
    {"compression": "lzw", "predictor": True},  # horizontal differencing: the page's own decode
    {"compression": "zlib", "rowsperstrip": 5},  # a short last strip on every page (37 = 7 x 5 + 2)
    {"compression": "zstd", "tile": (16, 16)},  # tiled: tifffile.imread
    {"compression": "zlib", "byteorder": ">"},  # big-endian: the page's own decode
]


@pytest.mark.unit
@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda d: "-".join(f"{k}={v}" for k, v in d.items()))
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.float32])
def test_read_tiff_volume_equals_tifffile(tmp_path, monkeypatch, layout, dtype):
    monkeypatch.setattr(file_utils, "TIFF_READ_GROUP_BYTES", 64)  # several groups, several threads
    vol = _volume(dtype)
    path = tmp_path / "v.tif"
    kwargs = {k: v for k, v in layout.items() if k != "byteorder"}
    if "rowsperstrip" not in kwargs and "tile" not in kwargs:
        kwargs["rowsperstrip"] = 3
    tifffile.imwrite(path, vol, photometric="minisblack", byteorder=layout.get("byteorder", "<"), **kwargs)
    got, want = read_tiff_volume(path), tifffile.imread(path)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(37, 23), (1, 37, 23), (1, 1, 37, 23), (4, 1, 23), (3, 37, 23, 3)])
def test_read_tiff_volume_hands_other_shapes_to_tifffile(tmp_path, shape):
    """A single plane, singleton axes and samples come back exactly as tifffile shapes them."""
    vol = np.random.default_rng(1).integers(0, 9, shape).astype(np.uint16)
    path = tmp_path / "p.tif"
    tifffile.imwrite(path, vol, compression="zstd")
    got, want = read_tiff_volume(path), tifffile.imread(path)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


@pytest.mark.unit
def test_read_tiff_volume_skips_strips_it_has_seen_decode_to_zero(tmp_path, monkeypatch):
    vol = np.zeros((6, 40, 32), dtype=np.uint16)
    vol[3, 10:12, 5:9] = 7
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, vol, compression="lzw", rowsperstrip=4, photometric="minisblack")
    calls = []
    real = file_utils._strip_decoder

    def counting(keyframe):
        decode = real(keyframe)

        def wrapped(data, out):
            calls.append(len(data))
            return decode(data, out)

        return wrapped

    monkeypatch.setattr(file_utils, "_strip_decoder", counting)
    np.testing.assert_array_equal(read_tiff_volume(path), vol)
    assert len(calls) < 6 * 10 / 2, f"decoded {len(calls)} of 60 strips"


@pytest.mark.unit
def test_concurrent_reads_share_the_decode_slots(tmp_path, monkeypatch):
    # The tracker reads a frame's mask and image side by side; a per-call limit let both decode on
    # twice TIFF_DECODE_WORKERS threads, which queue on the GIL (two TRIF images: 62 s each vs 26 s).
    monkeypatch.setattr(file_utils, "TIFF_READ_GROUP_BYTES", 64)  # many groups -> every reader thread busy
    paths = []
    for k in range(2):
        vol = (np.arange(8 * 40 * 32, dtype=np.uint16).reshape(8, 40, 32) + k) % 50
        paths.append(tmp_path / f"v{k}.tif")
        tifffile.imwrite(paths[-1], vol, compression="zlib", rowsperstrip=4, photometric="minisblack")
    lock, state = threading.Lock(), {"now": 0, "peak": 0}
    real = file_utils._strip_decoder

    def counting(keyframe):
        decode = real(keyframe)

        def wrapped(data, out):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.0005)
            try:
                return decode(data, out)
            finally:
                with lock:
                    state["now"] -= 1

        return wrapped

    monkeypatch.setattr(file_utils, "_strip_decoder", counting)
    with ThreadPoolExecutor(2) as pool:
        got = list(pool.map(read_tiff_volume, paths))
    for path, vol in zip(paths, got, strict=True):
        np.testing.assert_array_equal(vol, tifffile.imread(path))
    assert state["peak"] <= file_utils.TIFF_DECODE_WORKERS, f"{state['peak']} strips decoded at once"


@pytest.mark.unit
def test_read_tiff_volume_reports_a_file_cut_short_inside_its_strips(tmp_path):
    path = tmp_path / "t.tif"
    tifffile.imwrite(path, _volume(np.uint16), compression="zstd", rowsperstrip=3, photometric="minisblack")
    with tifffile.TiffFile(path) as tf:
        last_strip = int(tf.pages[-1].dataoffsets[-1])
    path.write_bytes(path.read_bytes()[: last_strip + 3])
    with pytest.raises(OSError, match="strips run to"):
        read_tiff_volume(path)
