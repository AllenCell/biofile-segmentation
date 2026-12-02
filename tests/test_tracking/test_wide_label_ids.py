"""Label ids above 65,535, and frames of more than 65,535 objects, are tracked exactly as compact ids are.

Every mask used to be cast to uint16 on reading (``file_utils.load_single_mask`` and the frame
reader's ``MASK_DTYPE``), so an id above 65,535 wrapped onto another: 65,536 became background and
65,537 merged into object 1. The scaling study's CE tilings are exact copies of one embryo, so every
tile should track the same: they did through x64 (526 tracks and 318 parent links a tile) and drifted
once the ids passed 65,535 (x100: 603 and 286; x144: 630 and 169).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.tracking import file_utils
from bfs2.tracking.frame_stream import read_frame
from bfs2.tracking.merge_split import split_label_by_seeds
from bfs2.tracking.nucleus_tracker import _border_labels, extract_nuclei_from_sparse
from bfs2.tracking.sparse_labels import (
    MAX_LABEL_ID,
    SparseLabels,
    as_mask_labels,
    label_dtype_for,
    widened_for,
)

#: Ids a uint16 cast wraps onto another object or onto background, among ordinary ones.
WIDE_IDS = (1, 2, 65535, 65536, 65537, 65538, 131072, 131073, 200001)


def _wide_mask(shape=(9, 40, 44), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.uint32)
    for k, label in enumerate(WIDE_IDS):
        z, y, x = int(rng.integers(0, shape[0])), 4 * k + 2, int(rng.integers(2, shape[2] - 2))
        mask[max(0, z - 1) : z + 2, y - 1 : y + 2, x - 2 : x + 3] = label
    mask[0, 0, 7] = 65537  # on a face
    return mask


def _write(path: Path, mask: np.ndarray, **kwargs) -> Path:
    tifffile.imwrite(path, mask, photometric="minisblack", **kwargs)
    return path


def _readers():
    def gpu(path, image):
        cupy = pytest.importorskip("cupy")
        try:
            if cupy.cuda.runtime.getDeviceCount() < 1:
                pytest.skip("no CUDA device")
        except cupy.cuda.runtime.CUDARuntimeError:
            pytest.skip("no CUDA device")
        return read_frame(path, image, group_bytes=1 << 12, device=0).sparse

    return {
        "load_single_mask": lambda path, image: SparseLabels.from_dense(file_utils.load_single_mask(str(path))),
        "read_frame, streamed": lambda path, image: read_frame(path, group_bytes=1 << 12, workers=3).sparse,
        "read_frame, streamed with its image": lambda path, image: read_frame(path, image, group_bytes=1 << 12).sparse,
        "read_frame, on the GPU": gpu,
        "read_frame, keeping the file's dtype": lambda path, image: read_frame(path, keep_dtype=True).sparse,
        "the search-radius reader": lambda path, image: file_utils._read_sparse(str(path)),
    }


@pytest.mark.unit
@pytest.mark.parametrize("layout", ["strips", "tiles"])
@pytest.mark.parametrize("reader", list(_readers()))
def test_no_mask_reader_wraps_an_id_above_uint16(tmp_path, reader, layout):
    """Each reader the tracker uses gives the file's own labels, in a dtype that holds them."""
    mask = _wide_mask()
    kwargs = {"tile": (16, 16)} if layout == "tiles" else {"rowsperstrip": 4}  # tiles: read whole
    path = _write(tmp_path / "m.tif", mask, compression="zlib", **kwargs)
    image = _write(tmp_path / "i.tif", np.full(mask.shape, 100, np.uint16), **kwargs)
    got = _readers()[reader](path, image)
    want = SparseLabels.from_dense(mask)
    np.testing.assert_array_equal(got.idx, want.idx)
    np.testing.assert_array_equal(got.labels, want.labels)
    assert got.labels.dtype == np.uint32
    assert sorted(set(got.labels.tolist())) == sorted(WIDE_IDS)
    if reader.startswith("read_frame, streamed"):
        assert read_frame(path, group_bytes=1 << 12).border == _border_labels(mask, np)


@pytest.mark.unit
@pytest.mark.parametrize("file_dtype", [np.uint8, np.uint16, np.int32, np.uint32, np.uint64])
def test_masks_whose_ids_fit_are_still_held_as_uint16(tmp_path, file_dtype):
    """Ids up to 65,535 keep the dtype every mask was held in, whatever the file's, so nothing else changes."""
    mask = (_wide_mask() % 251).astype(file_dtype)
    path = _write(tmp_path / "m.tif", mask, compression="zlib", rowsperstrip=4)
    for got in (
        read_frame(path, group_bytes=1 << 12).sparse.labels,
        file_utils.load_single_mask(str(path)),
    ):
        assert got.dtype == np.uint16
    np.testing.assert_array_equal(read_frame(path).sparse.labels, SparseLabels.from_dense(mask).labels)


@pytest.mark.unit
def test_label_dtype_follows_the_largest_id_and_refuses_what_no_dtype_holds():
    assert label_dtype_for(0) == np.uint16 and label_dtype_for(65535) == np.uint16
    assert label_dtype_for(65536) == np.uint32 and label_dtype_for(MAX_LABEL_ID) == np.uint32
    with pytest.raises(ValueError, match="compact ids"):
        label_dtype_for(MAX_LABEL_ID + 1)
    assert as_mask_labels(np.array([0, 3], np.uint8)).dtype == np.uint16
    assert as_mask_labels(np.zeros(0, np.int64)).dtype == np.uint16
    assert as_mask_labels(np.array([0, 2.0, 70000.0])).tolist() == [0, 2, 70000]
    held = np.array([1, 2], np.uint16)
    assert as_mask_labels(held) is held
    with pytest.raises(ValueError, match="negative"):
        as_mask_labels(np.array([0, -1, 5], np.int32), "m.tif")
    with pytest.raises(ValueError, match="whole numbers"):
        as_mask_labels(np.array([0, 1.5]))
    with pytest.raises(ValueError, match="compact ids"):
        as_mask_labels(np.array([0, 2**40], np.uint64))
    narrow = np.zeros((2, 2), np.uint16)
    assert widened_for(narrow, 65535) is narrow
    assert widened_for(narrow, 65536).dtype == np.uint32


@pytest.mark.unit
def test_a_merge_split_at_the_top_of_uint16_writes_its_new_ids_whole():
    """The pieces of a split take the next ids; past 65,535 the frame is widened, not wrapped."""
    previous = np.zeros((1, 20, 40), np.uint16)
    previous[0, 4:16, 4:18] = 10
    previous[0, 4:16, 22:36] = 11
    mask = previous.copy()
    mask[mask > 0] = 65535  # the two nuclei, merged, under the largest uint16 id
    mask[0, 4:16, 18:22] = 65535
    out, new_ids = split_label_by_seeds(mask, 65535, previous, [10, 11], next_id=65536, cover_min=0.5)
    assert new_ids == [65536, 65537]
    assert out.dtype == np.uint32
    assert sorted(np.unique(out).tolist()) == [0, 65536, 65537]
    assert int((out == 65536).sum()) + int((out == 65537).sum()) == int((mask > 0).sum())


@pytest.mark.unit
def test_a_frame_of_more_than_65535_objects_keeps_every_nucleus(tmp_path):
    """70,756 objects in one frame: each is its own nucleus (a uint16 cast merged them in pairs)."""
    side, step = 266, 4
    mask = np.zeros((1, side * step, side * step), np.uint32)
    ids = np.arange(1, side * side + 1, dtype=np.uint32).reshape(side, side)
    for dy in range(3):
        for dx in range(3):
            mask[0, dy::step, dx::step][:side, :side] = ids
    path = _write(tmp_path / "m.tif", mask, compression="zlib", rowsperstrip=64)
    nuclei = extract_nuclei_from_sparse(read_frame(path).sparse, 0)
    assert len(nuclei) == side * side
    assert {n.area for n in nuclei} == {9}
    assert max(n.label_id for n in nuclei) == side * side


def _benchmark():
    path = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_ctc_tracking.py"
    spec = importlib.util.spec_from_file_location("benchmark_ctc_tracking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compact(masks: list[np.ndarray]) -> list[np.ndarray]:
    """Each frame relabelled 1..N in the order of its own ids (order-preserving, so every tie breaks alike)."""
    out = []
    for mask in masks:
        ids = np.unique(mask)
        lut = np.zeros(int(ids.max()) + 1, dtype=np.uint32)
        lut[ids] = np.arange(ids.size)
        compact = lut[mask]
        out.append(compact.astype(np.uint16) if compact.max() <= 65535 else compact)
    return out


def _track(tmp_path: Path, name: str, masks: list[np.ndarray], scale) -> dict[str, bytes]:
    """``run_bfs`` on ``masks`` (raw images of constant brightness); the CTC result's files by name."""
    det, img, res = tmp_path / name / "det", tmp_path / name / "img", tmp_path / name / "01_RES"
    det.mkdir(parents=True)
    img.mkdir()
    for t, mask in enumerate(masks):
        _write(det / f"t{t:03d}.tif", mask, compression="zlib")
        _write(img / f"t{t:03d}.tif", ((mask > 0) * 900 + 100).astype(np.uint16), compression="zlib")
    _benchmark().run_bfs(det, img, res, scale, {})
    files = {"res_track.txt": (res / "res_track.txt").read_bytes()}
    for path in sorted(res.glob("mask*.tif")):
        files[path.name] = tifffile.imread(path).tobytes()
    return files


def _moving_balls(ids_per_frame) -> list[np.ndarray]:
    """Balls drifting a voxel a frame, one dividing at frame 4; ``ids_per_frame[t]`` labels frame t's balls."""
    zz, yy, xx = np.mgrid[:12, :80, :120]

    def ball(z, y, x, r):
        return ((zz - z) ** 2 * 4 + (yy - y) ** 2 + (xx - x) ** 2) <= r * r

    masks = []
    for t, ids in enumerate(ids_per_frame):
        mask = np.zeros(zz.shape, np.uint32)
        centres = [(6, 15, 15 + t), (6, 15, 45 + t), (6, 40, 15 + t), (6, 40, 45 + t), (6, 65, 30 + t)]
        for k, (z, y, x) in enumerate(centres):
            mask[ball(z, y, x, 5)] = ids[k]
        if t < 4:
            mask[ball(6, 40, 90, 6)] = ids[5]
        else:
            s = 2 * (t - 3)
            mask[ball(6, 36 - s, 90, 4.7)] = ids[5]
            mask[ball(6, 44 + s, 90, 4.7)] = ids[6]
        masks.append(mask)
    return masks


@pytest.mark.integration
def test_ids_above_uint16_track_exactly_as_compact_ids(tmp_path):
    """Ids that a uint16 cast drops (65,536) or merges (65,537 onto 1) give the compact ids' CTC result, byte for byte."""
    rng = np.random.default_rng(4)
    ids = []
    for t in range(8):
        first = [(1, 65537), (65536, 131072)][t % 2]  # merged with 1 / background, under a uint16 cast
        rest = [int(v) for v in rng.permutation(WIDE_IDS) if v not in first]
        ids.append([*first, *rest[:5]])
    wide = _moving_balls(ids)
    assert all(m.max() > 65535 for m in wide)
    got = _track(tmp_path, "wide", wide, (1.0, 0.5, 0.5))
    want = _track(tmp_path, "compact", _compact(wide), (1.0, 0.5, 0.5))
    assert got.keys() == want.keys()
    for name in want:
        assert got[name] == want[name], name


@pytest.mark.slow
def test_frames_of_more_than_65535_objects_track_exactly_as_compact_ids(tmp_path):
    """70,756 objects a frame, labelled sparsely up to ~212,000, give the compact ids' CTC result."""
    side, step = 266, 4
    rng = np.random.default_rng(5)
    masks = []
    for t in range(3):
        ids = (np.arange(1, side * side + 1, dtype=np.uint32) * 3 + rng.integers(0, 3)).reshape(side, side)
        mask = np.zeros((side * step + 2, side * step + 2), np.uint32)
        for dy in range(3):
            for dx in range(3):
                mask[dy::step, dx + (t % 2) :: step][:side, :side] = ids
        masks.append(mask)
    got = _track(tmp_path, "wide", masks, (0.5, 0.5))
    want = _track(tmp_path, "compact", _compact(masks), (0.5, 0.5))
    assert got.keys() == want.keys()
    assert len(got["res_track.txt"].splitlines()) >= side * side
    for name in want:
        assert got[name] == want[name], name
