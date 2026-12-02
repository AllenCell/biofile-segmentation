"""The streamed frame read gives exactly what the dense reads gave: foreground, labels, border, image values, histogram."""

from __future__ import annotations

import io

import numpy as np
import pytest
import tifffile

from bfs2.tracking import file_utils, frame_stream
from bfs2.tracking.frame_stream import (
    SparsePlanes,
    border_labels,
    corrected_foreground,
    read_frame,
    write_tiff,
)
from bfs2.tracking.nucleus_tracker import _border_labels
from bfs2.tracking.sparse_labels import SparseLabels
from bfs2.utils import tiff_writer


def _frame(shape=(9, 37, 41), seed=0, mask_dtype=np.uint16, big=False):
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=mask_dtype)
    for label in range(1, 30):
        z, y, x = (int(rng.integers(0, s)) for s in shape)
        mask[max(0, z - 1) : z + 2, max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = label + (65530 if big else 0)
    mask[0, 0, 5 % shape[2]] = 3  # on faces
    mask[-1, 10 % shape[1], 10 % shape[2]] = 4
    image = rng.integers(0, 4000, shape).astype(np.uint16)
    return mask, image


def _dense_reference(mask, image, prev_idx):
    mask16 = mask.astype(np.uint16)
    sparse = SparseLabels.from_dense(mask16)
    flat = image.reshape(-1)
    # read_frame histograms HISTOGRAM_DTYPES (8- and 16-bit) only and returns image_hist=None otherwise,
    # so a reference for a float32 image viewed as uint32 (2**32 int64 bins, 32 GiB) is never compared.
    bins = 1 << (8 * image.dtype.itemsize) if image.dtype in frame_stream.HISTOGRAM_DTYPES else None
    return {
        "sparse": sparse,
        "border": _border_labels(mask16, np),
        "values": flat[sparse.idx],
        "at_prev": flat[prev_idx],
        "hist": np.bincount(flat, minlength=bins) if bins else None,
    }


@pytest.mark.unit
@pytest.mark.parametrize("compression", [None, "zlib", "lzw", "zstd"])
@pytest.mark.parametrize("rows", [1, 4, 37])
@pytest.mark.parametrize("image_dtype", [np.uint8, np.uint16])
def test_read_frame_equals_the_dense_frame(tmp_path, compression, rows, image_dtype):
    mask, image = _frame()
    image = (image % 250).astype(image_dtype) if image_dtype == np.uint8 else image
    prev_idx = np.sort(np.random.default_rng(1).choice(mask.size, 500, replace=False))
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, compression=compression, rowsperstrip=rows, photometric="minisblack")
    tifffile.imwrite(ip, image, compression=compression, rowsperstrip=rows, photometric="minisblack")
    ref = _dense_reference(mask, image, prev_idx)
    got = read_frame(mp, ip, prev_idx, group_bytes=3 * 37 * 41 * 2, workers=3)  # several blocks
    np.testing.assert_array_equal(got.sparse.idx, ref["sparse"].idx)
    np.testing.assert_array_equal(got.sparse.labels, ref["sparse"].labels)
    assert got.sparse.labels.dtype == np.uint16 and got.sparse.idx.dtype == ref["sparse"].idx.dtype
    assert got.sparse.shape == mask.shape
    assert got.border == ref["border"]
    assert got.has_image and got.image is None
    np.testing.assert_array_equal(got.values, ref["values"])
    np.testing.assert_array_equal(got.at_prev, ref["at_prev"])
    np.testing.assert_array_equal(got.image_hist, ref["hist"])
    np.testing.assert_array_equal(got.values_hist, np.bincount(ref["values"], minlength=ref["hist"].size))
    assert got.image_size == image.size and got.image_dtype == image.dtype


@pytest.mark.unit
def test_read_frame_holds_wide_labels_as_load_single_mask(tmp_path):
    mask, _ = _frame(mask_dtype=np.uint32, big=True)  # labels above 65535, and 65536, which a uint16 cast erased
    mask[4, 20, 20] = 65536
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, mask, compression="zlib", rowsperstrip=4, photometric="minisblack")
    got = read_frame(path, group_bytes=1 << 12)
    ref = SparseLabels.from_dense(file_utils.load_single_mask(str(path)))
    np.testing.assert_array_equal(got.sparse.idx, ref.idx)
    np.testing.assert_array_equal(got.sparse.labels, ref.labels)
    np.testing.assert_array_equal(got.sparse.labels, SparseLabels.from_dense(mask).labels)
    assert got.sparse.labels.dtype == np.uint32
    assert not got.has_image and got.values is None


@pytest.mark.unit
def test_read_frame_reads_other_images_whole(tmp_path):
    mask, image = _frame()
    image = image.astype(np.float32) / 7
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, compression="zlib", photometric="minisblack")
    tifffile.imwrite(ip, image, photometric="minisblack")
    prev_idx = np.arange(0, mask.size, 97)
    got = read_frame(mp, ip, prev_idx)
    ref = _dense_reference(mask, image.view(np.uint32), prev_idx)
    np.testing.assert_array_equal(got.sparse.idx, ref["sparse"].idx)
    np.testing.assert_array_equal(got.image, image)
    np.testing.assert_array_equal(got.values, image.reshape(-1)[ref["sparse"].idx])
    np.testing.assert_array_equal(got.at_prev, image.reshape(-1)[prev_idx])
    assert got.image_hist is None and got.image_dtype == np.float32


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(37, 41), (1, 37, 41)])
def test_read_frame_reads_single_planes_whole(tmp_path, shape):
    mask, image = _frame(shape=(1, 37, 41))
    mask, image = mask.reshape(shape), image.reshape(shape)
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, photometric="minisblack")
    tifffile.imwrite(ip, image, photometric="minisblack")
    got = read_frame(mp, ip)
    loaded = file_utils.load_single_mask(str(mp))
    ref = SparseLabels.from_dense(loaded)
    assert got.sparse.shape == loaded.shape
    np.testing.assert_array_equal(got.sparse.idx, ref.idx)
    assert got.border == _border_labels(loaded, np)
    np.testing.assert_array_equal(got.values, image.reshape(-1)[ref.idx])


@pytest.mark.unit
def test_read_frame_drops_an_image_of_another_shape(tmp_path, caplog):
    mask, image = _frame()
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, compression="zlib", photometric="minisblack")
    tifffile.imwrite(ip, image[:, :30], compression="zlib", photometric="minisblack")
    got = read_frame(mp, ip)
    assert not got.has_image and got.values is None
    assert "no appearance term" in caplog.text


@pytest.mark.unit
def test_read_frame_drops_an_image_cut_short(tmp_path, caplog):
    mask, image = _frame()
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, compression="zlib", rowsperstrip=4, photometric="minisblack")
    tifffile.imwrite(ip, image, compression="zlib", rowsperstrip=4, photometric="minisblack")
    data = ip.read_bytes()
    stack = file_utils.strip_stack(ip)
    ip.write_bytes(data[: int(stack.offsets[-1][-1])])  # the last strip is gone
    got = read_frame(mp, ip, group_bytes=1 << 12)
    ref = SparseLabels.from_dense(mask)
    np.testing.assert_array_equal(got.sparse.idx, ref.idx)
    assert not got.has_image
    assert "no appearance term" in caplog.text


@pytest.mark.unit
def test_border_labels_equals_the_dense_faces():
    for shape in [(9, 37, 41), (1, 37, 41), (37, 41), (5, 1, 41)]:
        mask, _ = _frame(shape=shape if len(shape) == 3 else (1, *shape), seed=3)
        mask = mask.reshape(shape)
        assert border_labels(SparseLabels.from_dense(mask)) == _border_labels(mask, np)


@pytest.mark.unit
def test_corrected_foreground_equals_the_corrected_mask_and_refuses_new_foreground():
    mask, image = _frame()
    sparse = SparseLabels.from_dense(mask)
    frame = frame_stream.FrameRead(sparse, set(), True, values=image.reshape(-1)[sparse.idx])
    relabelled = mask.copy()
    relabelled[relabelled == 7] = 70
    got, border, positions, values = corrected_foreground(frame, relabelled)
    want = SparseLabels.from_dense(relabelled)
    np.testing.assert_array_equal(got.idx, want.idx)
    np.testing.assert_array_equal(got.labels, want.labels)
    assert positions is None and values is frame.values and border == _border_labels(relabelled, np)
    erased = relabelled.copy()
    erased[erased == 5] = 0
    got, border, positions, values = corrected_foreground(frame, erased)
    want = SparseLabels.from_dense(erased)
    np.testing.assert_array_equal(got.idx, want.idx)
    np.testing.assert_array_equal(got.labels, want.labels)
    np.testing.assert_array_equal(values, image.reshape(-1)[want.idx])
    np.testing.assert_array_equal(sparse.idx[positions], want.idx)
    assert border == _border_labels(erased, np)
    grown = erased.copy()
    background = np.flatnonzero(mask.reshape(-1) == 0)[0]
    grown.reshape(-1)[background] = 11  # a voxel the frame read as background
    with pytest.raises(ValueError, match="background"):
        corrected_foreground(frame, grown)


def _tiff_bytes(data, **kwargs) -> bytes:
    buf = io.BytesIO()
    tifffile.imwrite(buf, data, **kwargs)
    return buf.getvalue()


def _written(source, **kwargs) -> bytes:
    buf = io.BytesIO()
    write_tiff(buf, source, **kwargs)
    return buf.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize(
    "compression,args", [("zstd", {"level": 3}), ("zstd", None), ("zlib", None), ("lzw", None), (None, None)]
)
@pytest.mark.parametrize("shape", [(9, 37, 41), (9, 600, 700), (3, 50, 60), (6, 30, 3), (37, 41)])
def test_write_tiff_writes_the_bytes_of_the_dense_lookup(monkeypatch, compression, args, shape):
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 2 * 600 * 700 * 2)  # several blocks
    mask, _ = _frame(shape=shape if len(shape) == 3 else (1, *shape))
    mask = mask.reshape(shape)
    mask.reshape(-1)[: mask.size // 3] = 0  # empty planes too
    lut = np.zeros(int(mask.max()) + 1, dtype=np.uint16)
    lut[1::2] = np.arange(1, lut[1::2].size + 1) * 3
    planes = SparsePlanes(SparseLabels.from_dense(mask), lut)
    dense = lut[mask]
    assert planes.max() == int(dense.max())
    want = _tiff_bytes(dense, compression=compression, compressionargs=args)
    assert _written(planes, compression=compression, compressionargs=args) == want
    assert _written(planes, compression=compression, compressionargs=args) == want  # a second write, the same


@pytest.mark.unit
def test_write_tiff_relabels_a_stack_as_the_dense_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 1 << 12)
    mask, _ = _frame()
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, mask, compression="zstd", rowsperstrip=5, photometric="minisblack")
    lut = np.arange(int(mask.max()) + 1, dtype=np.uint32) * 1000
    source = frame_stream.RelabelledStack(file_utils.strip_stack(path), lambda b: lut[b], np.uint32)
    assert _written(source, compression="zstd") == _tiff_bytes(lut[mask], compression="zstd")


@pytest.mark.unit
@pytest.mark.parametrize("compression", ["zstd", "zlib", None])
def test_write_tiff_writes_a_volume_past_the_classic_limit_as_bigtiff(monkeypatch, compression):
    # tifffile picks BigTIFF by itself only for uncompressed data, so a compressed 1 Tvox frame failed past 4 GiB.
    monkeypatch.setattr(tiff_writer, "BIGTIFF_ABOVE_BYTES", 1000)
    mask, _ = _frame()
    data = _written(
        SparsePlanes(SparseLabels.from_dense(mask), np.arange(int(mask.max()) + 1, dtype=np.uint16)),
        compression=compression,
    )
    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        assert tf.is_bigtiff
        np.testing.assert_array_equal(tf.asarray(), mask)
    assert data == _tiff_bytes(mask, compression=compression, bigtiff=True)


@pytest.mark.unit
@pytest.mark.parametrize("image_dtype", [np.uint16, np.float32])
def test_gather_image_equals_indexing_the_dense_image(tmp_path, image_dtype):
    _, image = _frame()
    image = image.astype(image_dtype)
    path = tmp_path / "i.tif"
    tifffile.imwrite(path, image, compression="zlib", rowsperstrip=4, photometric="minisblack")
    idx = np.sort(np.random.default_rng(4).choice(image.size, 700, replace=False))
    np.testing.assert_array_equal(frame_stream.gather_image(path, idx, image.shape), image.reshape(-1)[idx])
    assert frame_stream.gather_image(tmp_path / "missing.tif", idx, image.shape) is None


@pytest.mark.unit
def test_footprints_from_the_image_on_foreground_equal_the_dense_image():
    from bfs2.tracking.nucleus_tracker import NucleusTracker

    masks = [_frame(seed=s)[0] for s in (5, 6, 7)]
    images = [_frame(seed=s)[1] for s in (8, 9, 10)]
    dense, sparse_only = NucleusTracker(), NucleusTracker()
    for t, (mask, image) in enumerate(zip(masks, images, strict=True)):
        sparse = SparseLabels.from_dense(mask)
        flat = image.reshape(-1)
        dense._record_footprints(t, sparse, image)
        at_prev = None if sparse_only.footprint_idx is None else flat[sparse_only.footprint_idx]
        sparse_only._record_footprints(t, sparse, None, flat[sparse.idx], at_prev)
    assert set(dense._pair_footprint_r) == set(sparse_only._pair_footprint_r) == {(0, 1), (1, 2)}
    for pair, r in dense._pair_footprint_r.items():
        assert r == sparse_only._pair_footprint_r[pair]
    with pytest.raises(ValueError, match="at_prev"):
        sparse_only._record_footprints(3, SparseLabels.from_dense(masks[0]), None, images[0].reshape(-1)[:1])


def _same_frame(a, b):
    np.testing.assert_array_equal(a.sparse.idx, b.sparse.idx)
    np.testing.assert_array_equal(a.sparse.labels, b.sparse.labels)
    assert a.sparse.idx.dtype == b.sparse.idx.dtype and a.sparse.labels.dtype == b.sparse.labels.dtype
    assert a.border == b.border and a.has_image == b.has_image
    for name in ("values", "at_prev", "image_hist", "values_hist"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)


@pytest.mark.gpu
def test_read_frame_on_the_gpu_equals_the_cpu(tmp_path):
    pytest.importorskip("cupy")
    mask, image = _frame(shape=(12, 57, 61))
    mp, ip = tmp_path / "m.tif", tmp_path / "i.tif"
    tifffile.imwrite(mp, mask, compression="zlib", rowsperstrip=8, photometric="minisblack")
    tifffile.imwrite(ip, image, compression="zlib", rowsperstrip=8, photometric="minisblack")
    prev_idx = np.sort(np.random.default_rng(3).choice(mask.size, 900, replace=False))
    cpu = read_frame(mp, ip, prev_idx, group_bytes=5 * 57 * 61 * 2)
    gpu = read_frame(mp, ip, prev_idx, group_bytes=5 * 57 * 61 * 2, device=0)
    _same_frame(gpu, cpu)


@pytest.mark.unit
def test_corrective_passes_copy_a_frame_before_changing_it():
    """The orchestrator treats a frame a pass hands back unchanged (the same array) as untouched."""
    import importlib

    from bfs2.tracking.bead_filter import BeadRemover
    from bfs2.tracking.fragment_rejoin import FragmentRejoiner
    from bfs2.tracking.merge_split import MergeSplitter

    rejoin_tests = importlib.import_module("tests.test_tracking.test_fragment_rejoin")
    split_tests = importlib.import_module("tests.test_tracking.test_merge_split")

    def check(apply, frame):
        before = frame.copy()
        out = apply(frame)
        np.testing.assert_array_equal(frame, before)  # the input is never written
        return out is not frame

    mask, _ = _frame()
    assert check(lambda m: BeadRemover({1: {5}}).apply(m, 1), mask)
    assert not check(lambda m: BeadRemover({1: {9999}}).apply(m, 1), mask)

    previous, current = rejoin_tests._shatter()
    rejoiner = FragmentRejoiner(
        {101: {7}}, previous_volumes={100: {7: 432.0}}, voxel_volume_um3=rejoin_tests.VOXEL, median_volume_um3=400.0
    )
    check(lambda m: rejoiner.apply(m, 100), previous.copy())
    assert check(lambda m: rejoiner.apply(m, 101), current.copy())
    assert rejoiner.summary()["shards_merged"] >= 1

    previous, current = split_tests._frames()
    splitter = MergeSplitter({108: {7: [1, 2]}})
    check(lambda m: splitter.apply(m, 107), previous.copy())
    assert check(lambda m: splitter.apply(m, 108), current.copy())
