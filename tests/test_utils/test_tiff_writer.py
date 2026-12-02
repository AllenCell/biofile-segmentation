"""Tests for the async/compressed TIFF writer utility."""

from __future__ import annotations

import struct

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from bfs2.utils import tiff_writer
from bfs2.utils.tiff_writer import AsyncTiffWriter, imwrite


@pytest.mark.unit
def test_imwrite_roundtrip_zstd(tmp_path):
    arr = np.random.randint(0, 200, size=(8, 32, 32), dtype=np.uint16)
    p = tmp_path / "a.tif"
    imwrite(p, arr)
    assert np.array_equal(tifffile.imread(p), arr)  # lossless


@pytest.mark.unit
def test_imwrite_falls_back_when_codec_unavailable(tmp_path):
    arr = np.zeros((4, 8, 8), dtype=np.uint16)
    p = tmp_path / "b.tif"
    imwrite(p, arr, compression="definitely-not-a-codec")  # triggers LZW fallback
    assert np.array_equal(tifffile.imread(p), arr)


@pytest.mark.unit
def test_imwrite_raises_a_failed_write_instead_of_retrying_it_uncompressed(tmp_path, monkeypatch):
    # A compressed file past 4 GiB raised struct.error; retrying uncompressed once tried to write ~4 TB.
    tried = []

    def fail(path, data, **kwargs):
        tried.append(kwargs.get("compression"))
        raise struct.error("'I' format requires 0 <= number <= 4294967295")

    monkeypatch.setattr(tiff_writer, "_write_whole", fail)
    with pytest.raises(struct.error):
        imwrite(tmp_path / "x.tif", np.zeros((2, 4, 4), dtype=np.uint16))
    assert tried == ["zstd"]


@pytest.mark.unit
def test_imwrite_writes_a_volume_past_the_classic_limit_as_bigtiff(tmp_path, monkeypatch):
    monkeypatch.setattr(tiff_writer, "BIGTIFF_ABOVE_BYTES", 100)
    arr = np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8)
    imwrite(tmp_path / "big.tif", arr)
    with tifffile.TiffFile(tmp_path / "big.tif") as tf:
        assert tf.is_bigtiff
        assert np.array_equal(tf.asarray(), arr)


@pytest.mark.unit
def test_async_writer_writes_all_frames(tmp_path):
    frames = {t: np.full((4, 16, 16), t, dtype=np.uint16) for t in range(1, 11)}
    with AsyncTiffWriter(max_workers=4) as w:
        for t, m in frames.items():
            w.write(tmp_path / f"T{t:03d}.tif", m)
    for t, m in frames.items():
        assert np.array_equal(tifffile.imread(tmp_path / f"T{t:03d}.tif"), m)


@pytest.mark.unit
def test_async_writer_surfaces_background_errors_on_close(tmp_path):
    # write to a path whose parent dir does not exist -> the background write raises
    with pytest.raises(RuntimeError, match="Async TIFF write failed"):
        with AsyncTiffWriter(max_workers=2) as w:
            w.write(tmp_path / "nope" / "x.tif", np.zeros((2, 4, 4), dtype=np.uint16))


@pytest.mark.unit
def test_async_writer_copy_guards_against_buffer_reuse(tmp_path):
    buf = np.zeros((4, 8, 8), dtype=np.uint16)
    with AsyncTiffWriter(max_workers=2) as w:
        w.write(tmp_path / "c.tif", buf, copy=True)
        buf[:] = 999  # mutate immediately; the copy must be unaffected
    assert tifffile.imread(tmp_path / "c.tif").max() == 0


@pytest.mark.unit
def test_async_writer_rejects_write_after_close(tmp_path):
    w = AsyncTiffWriter(max_workers=1)
    w.close()
    with pytest.raises(RuntimeError, match="closed"):
        w.write(tmp_path / "d.tif", np.zeros((2, 2, 2), dtype=np.uint16))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dtype", "max_id", "expected"),
    [(np.int32, 300, np.uint16), (np.int64, 70_000, np.uint32), (np.uint8, 5, np.uint8), (np.int32, -1, np.int32)],
)
def test_narrow_label_dtype_picks_smallest_safe_unsigned(dtype, max_id, expected):
    from bfs2.utils.tiff_writer import narrow_label_dtype

    labels = np.array([0, max_id], dtype=dtype)
    out = narrow_label_dtype(labels)
    assert out.dtype == expected
    assert out.tolist() == labels.tolist()
