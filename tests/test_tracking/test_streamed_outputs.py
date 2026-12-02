"""Tracked masks, relabel sweeps and CTC masks written a plane at a time are the files the dense code wrote."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.tracking import ctc_export, file_utils, orchestrator
from bfs2.tracking.frame_stream import SparsePlanes, label_props, read_frame
from bfs2.tracking.orchestrator import _relabel_one_dense, _relabel_one_tracked_mask, _relabel_workers, _tracked_labels
from bfs2.tracking.sparse_labels import SparseLabels, copy_labels
from bfs2.utils.tiff_writer import imwrite


def _tracked(shape=(8, 33, 29), seed=0, dtype=np.uint16, top=900):
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=dtype)
    for label in rng.choice(np.arange(1, top), 30, replace=False):
        z, y, x = (int(rng.integers(0, s)) for s in shape)
        mask[max(0, z - 1) : z + 2, max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = label
    return mask


def _write(path, mask, **kwargs):
    tifffile.imwrite(path, mask, compression="zstd", photometric="minisblack", **kwargs)
    return path


@pytest.mark.unit
@pytest.mark.parametrize("dtype,top", [(np.uint16, 900), (np.uint32, 70_000)])
@pytest.mark.parametrize("compacting", [False, True])
@pytest.mark.parametrize("known", [False, True])
def test_streamed_relabel_writes_the_dense_relabel_file(tmp_path, monkeypatch, dtype, top, compacting, known):
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 3 * 33 * 29 * 4)  # several blocks a file
    mask = _tracked(dtype=dtype, top=top)
    labels = np.unique(mask)[1:]
    remap = {int(labels[0]): int(labels[1]), int(labels[5]): 65_540, int(labels[7]): 3}
    keep = {int(v) for v in labels[::2]} if compacting else None
    streamed, dense = _write(tmp_path / "a_T0001_tracked.tif", mask), _write(tmp_path / "b_T0001_tracked.tif", mask)
    got = _relabel_one_tracked_mask(streamed, remap, keep, 100, labels=labels if known else None)
    with tifffile.TiffFile(dense) as tf:  # closed before the relabel replaces the file (Windows refuses otherwise)
        compression = tf.pages[0].compression
    want = _relabel_one_dense(dense, dense.with_name("t.tmp"), compression, remap, keep, 100)
    assert streamed.read_bytes() == dense.read_bytes()
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, np.unique(tifffile.imread(streamed))[1:])


@pytest.mark.unit
@pytest.mark.parametrize("streamed", [True, False], ids=["strip-stack", "dense"])
def test_relabel_survives_a_destination_briefly_held_open_on_windows(tmp_path, monkeypatch, streamed):
    """Windows refuses a rename onto a file another handle has open (WinError 5, e.g. a virus scanner): retry it."""
    import os
    import types

    from bfs2.utils import path_utils

    mask = _tracked()
    labels = np.unique(mask)[1:]
    path = _write(tmp_path / "a_T0001_tracked.tif", mask)
    refused = []

    def replace(src, dst):
        if not refused:
            refused.append(dst)
            raise PermissionError(5, "Access is denied", str(dst))
        os.replace(src, dst)

    monkeypatch.setattr(path_utils, "os", types.SimpleNamespace(name="nt", replace=replace, path=os.path))
    monkeypatch.setattr(path_utils.time, "sleep", lambda s: None)
    remap = {int(labels[0]): int(labels[1])}
    if streamed:
        got = _relabel_one_tracked_mask(path, remap, None, 0, labels=labels)
    else:
        with tifffile.TiffFile(path) as tf:
            compression = tf.pages[0].compression
        got = _relabel_one_dense(path, path.with_name("t.tmp"), compression, remap, None, 0)
    assert refused, "the first rename was refused"
    assert got is not None
    np.testing.assert_array_equal(got, np.unique(tifffile.imread(path))[1:])
    assert int(labels[0]) not in got


@pytest.mark.unit
def test_streamed_relabel_skips_a_file_without_remapped_labels(tmp_path):
    mask = _tracked()
    path = _write(tmp_path / "a_T0001_tracked.tif", mask)
    before = path.stat().st_mtime_ns
    got = _relabel_one_tracked_mask(path, {5000: 1}, None, 0)
    assert path.stat().st_mtime_ns == before
    np.testing.assert_array_equal(got, np.unique(mask)[1:])


@pytest.mark.unit
@pytest.mark.parametrize("dtype,top", [(np.uint16, 900), (np.uint32, 70_000)])
def test_tracked_labels_lists_what_the_file_holds(tmp_path, dtype, top):
    mask = _tracked(dtype=dtype, top=top)
    stack = orchestrator.strip_stack(_write(tmp_path / "m.tif", mask))
    got = _tracked_labels(stack)
    np.testing.assert_array_equal(got, np.unique(mask)[1:])
    assert got.dtype == mask.dtype


@pytest.mark.unit
def test_relabel_workers_are_bounded_by_free_memory(monkeypatch):
    class Memory:
        available = 4 * (orchestrator.RELABEL_READ_WORKERS + 1) * orchestrator.STREAM_GROUP_BYTES * 3

    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Memory)
    assert _relabel_workers(6, 10) == 2
    assert _relabel_workers(6, 1) == 1
    Memory.available = 0
    assert _relabel_workers(6, 10) == 1


@pytest.mark.unit
def test_writer_writes_planes_as_the_dense_array(tmp_path):
    mask = _tracked()
    lut = (np.arange(int(mask.max()) + 1) * 7 % 60_000).astype(np.uint16)
    lut[0] = 0
    sparse = SparseLabels.from_dense(mask)
    imwrite(tmp_path / "planes.tif", SparsePlanes(sparse, lut))
    imwrite(tmp_path / "dense.tif", lut[mask])
    assert (tmp_path / "planes.tif").read_bytes() == (tmp_path / "dense.tif").read_bytes()
    flat = SparseLabels.from_dense(mask[0])
    imwrite(tmp_path / "planes2d.tif", SparsePlanes(flat, lut))
    imwrite(tmp_path / "dense2d.tif", lut[mask[0]])
    assert (tmp_path / "planes2d.tif").read_bytes() == (tmp_path / "dense2d.tif").read_bytes()


@pytest.mark.unit
def test_sparse_planes_list_the_labels_they_write():
    mask = _tracked()
    lut = np.zeros(int(mask.max()) + 1, dtype=np.uint32)
    lut[np.unique(mask)[1::2]] = 70_000 + np.arange(np.unique(mask)[1::2].size)
    planes = SparsePlanes(SparseLabels.from_dense(mask), lut)
    want = np.unique(lut[mask])
    np.testing.assert_array_equal(planes.labels(), want[want != 0])


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(6, 30, 31), (30, 31)])
def test_ctc_export_writes_the_same_files_from_a_sparse_mask(tmp_path, shape):
    from types import SimpleNamespace

    masks = [_tracked(shape=(1, *shape) if len(shape) == 2 else shape, seed=t).reshape(shape) for t in range(3)]
    tracks = {}
    for t, mask in enumerate(masks):
        for label in np.unique(mask)[1:]:
            tracks.setdefault(int(label), []).append(SimpleNamespace(timepoint=t, label_id=int(label), parent_id=None))
    tracks = {
        k: v for k, v in tracks.items() if [n.timepoint for n in v] == list(range(v[0].timepoint, v[-1].timepoint + 1))
    }
    keep = set(tracks)
    masks = [np.where(np.isin(m, list(keep)), m, 0).astype(m.dtype) for m in masks]
    ctc_export.write_ctc_results(tracks, lambda t: masks[t], 3, tmp_path / "dense")
    ctc_export.write_ctc_results(tracks, lambda t: SparseLabels.from_dense(masks[t]), 3, tmp_path / "sparse")
    for name in ("mask000.tif", "mask001.tif", "mask002.tif", "res_track.txt"):
        assert (tmp_path / "sparse" / name).read_bytes() == (tmp_path / "dense" / name).read_bytes()


@pytest.mark.unit
def test_copy_labels_is_a_copy():
    mask = _tracked()
    out = copy_labels(mask)
    np.testing.assert_array_equal(out, mask)
    out[out == out.max()] = 0
    assert mask.max() > out.max()


@pytest.mark.unit
def test_label_props_equal_regionprops():
    from skimage.measure import regionprops

    for mask in (_tracked(), _tracked(shape=(1, 33, 29))[0]):
        want = [(p.label, int(p.area), tuple(p.centroid), tuple(p.bbox)) for p in regionprops(mask)]
        got = [(p.label, p.area, p.centroid, p.bbox) for p in label_props(SparseLabels.from_dense(mask))]
        assert got == want


@pytest.mark.unit
def test_read_frame_keeps_a_tracked_masks_dtype(tmp_path):
    mask = _tracked(dtype=np.uint32, top=70_000)
    path = _write(tmp_path / "m.tif", mask)
    got = read_frame(path, keep_dtype=True).sparse
    assert got.dtype == np.uint32
    np.testing.assert_array_equal(got.dense(), mask)
