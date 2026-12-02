"""Performance guards for the frame-by-frame tracker, on synthetic series.

Two failure modes shipped once each and cost a real run hours and tens of GB, while every
functional test passed:

* retention: the tracker kept every windowed frame's raw intensity image, and the division
  image evidence cast two whole frames to float64 per frame pair -- 73 GB on the AICS61
  lattice series where the masks alone need ~10 GB;
* per-frame time that grows with the series: the quiet-frame noise floor re-sorted every
  track on every frame, so a few-cell sequence ran O(frames^2).

These tests hold the tracker to the window's own bound, to a per-frame working set of a
few frames, and to per-frame work that does not grow with the series. They run on the CPU
path (the GPU keeps its buffers on the device, which tracemalloc does not see).
"""

from __future__ import annotations

import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from bfs2.tracking.nucleus_tracker import NucleusTracker, extract_nuclei_from_mask
from bfs2.tracking.sparse_labels import SparseLabels

WINDOW = 6


def _series(n_frames: int, n_cells: int, shape=(8, 96, 96), seed: int = 0):
    """Frames of ``n_cells`` drifting spheres with a transient newborn every 5th frame, and their images."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    lo, hi = np.array([1, 8, 8]), np.array(shape) - [2, 8, 8]
    centres = rng.uniform(lo + 1, hi - 1, size=(n_cells, 3))
    for t in range(n_frames):
        centres = np.clip(centres + rng.normal(0, 0.6, size=centres.shape) * [0.2, 1, 1], lo, hi)
        mask = np.zeros(shape, np.uint16)
        for i, c in enumerate(centres):
            r = 4.0 + 0.5 * np.sin(t / 7 + i)
            mask[((zz - c[0]) * 2) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < r * r] = i + 1
        if t % 5 == 0:  # exercises the division detectors, and with them the noise floor
            c = centres[t % n_cells] + [0, 7, 0]
            mask[((zz - c[0]) * 2) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < 6.0] = n_cells + 1
        image = (rng.normal(100, 5, size=shape) + 400 * (mask > 0)).clip(0, 65535).astype(np.uint16)
        yield t, mask, image


def _tracker() -> NucleusTracker:
    return NucleusTracker(search_radius=15.0, global_window=WINDOW, appearance_weight=0.03, link_model="none")


def _frame_sized_arrays(obj, frame_bytes: int, seen=None) -> int:
    """Bytes of frame-sized numpy arrays reachable from ``obj``'s attributes (dicts, lists, tuples)."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.nbytes if obj.nbytes >= frame_bytes // 2 else 0
    if isinstance(obj, SparseLabels):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(_frame_sized_arrays(v, frame_bytes, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_frame_sized_arrays(v, frame_bytes, seen) for v in obj)
    return 0


@pytest.mark.unit
def test_tracker_holds_no_more_frames_than_its_window_and_a_bounded_working_set(monkeypatch):
    from bfs2.tracking import nucleus_tracker

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    tracker = _tracker()
    frame_bytes = None
    peaks = []
    foreground = 0
    tracemalloc.start()
    try:
        for t, mask, image in _series(30, 10, shape=(8, 256, 256)):
            frame_bytes = mask.nbytes
            foreground = max(foreground, int(np.count_nonzero(mask)))
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            nuclei = extract_nuclei_from_mask(mask, t, intensity=image)
            tracker.add_timepoint(t, nuclei, mask, intensity=image)
            tracker.track_timepoint(t)
            peaks.append(tracemalloc.get_traced_memory()[1] - base)
            del mask, image
            held = _frame_sized_arrays(vars(tracker), frame_bytes)
            # The window's masks and this frame's, as their foreground (an int32 index and a
            # uint16 label a voxel): never a dense mask, an image or a widened copy. The dense
            # window held 7 whole frames, 25 GB on Fluo-N3DL-TRIF.
            assert held <= (WINDOW + 1) * 6 * foreground, f"T{t}: tracker holds {held / frame_bytes:.2f} frames"
            assert len(tracker.timepoint_masks) <= WINDOW + 1
    finally:
        tracemalloc.stop()
    # One frame's working set, in units of one uint16 frame. It is ~5 today, set by the overlap
    # intersection counts (two int32 copies of the frame pair) and by nucleus extraction; a
    # whole-frame float64 copy is 4 by itself, so two alive at once cannot fit.
    worst = max(peaks[WINDOW + 1 :]) / frame_bytes
    assert worst < 8.0, f"a frame needed {worst:.1f} frames of transient memory"


@pytest.mark.unit
def test_per_frame_work_does_not_grow_with_the_series(monkeypatch):
    """Python calls per frame late in a few-cell series stay at their early count.

    Counted, not timed: wall time on frames this small is scheduler noise (the late/early
    ratio of a timed version swung 1.6-2.3x on the same tree), while the call count is
    deterministic. Before the noise floor cached its links, frames 350-400 made ~2.5x the
    calls of frames 50-100 and the ratio kept rising with the series; today it is ~1.0.
    Builtins (dict lookups, list extends) are left out: the per-track cache still touches
    every track once a frame in C, which is not what this guards.
    """
    import cProfile
    import pstats

    from bfs2.tracking import nucleus_tracker

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    tracker = _tracker()
    blocks = {"early": cProfile.Profile(), "late": cProfile.Profile()}
    for t, mask, image in _series(400, 8, shape=(8, 64, 64)):
        block = blocks["early"] if 50 <= t < 100 else blocks["late"] if 350 <= t < 400 else None
        if block is not None:
            block.enable()
        tracker.add_timepoint(t, extract_nuclei_from_mask(mask, t, intensity=image), mask, intensity=image)
        tracker.track_timepoint(t)
        if block is not None:
            block.disable()
    calls = {
        name: sum(v[1] for key, v in pstats.Stats(prof).stats.items() if key[0] != "~")  # type: ignore[attr-defined]
        for name, prof in blocks.items()
    }
    assert calls["late"] < 1.15 * calls["early"], f"per-frame Python calls grew {calls['late'] / calls['early']:.2f}x"


@pytest.mark.unit
def test_ctc_export_lists_a_frames_labels_without_widening_the_frame(tmp_path, monkeypatch):
    """The CTC writer's working set is the mask and its relabelled copy, not an int64 copy of the frame.

    ``np.bincount`` widens its input to int64: over a whole Fluo-N3DL-TRIF frame that was 14 GB
    next to the two 3.6 GB volumes, which by itself lifted BFS's peak RAM past HOCT's.
    """
    from bfs2.tracking import ctc_export

    monkeypatch.setattr(ctc_export, "PRESENT_BLOCK_VOXELS", 1 << 14)
    mask = np.zeros((4, 512, 512), np.uint16)
    mask[1, 10:20, 10:20], mask[2, 100:130, 50:90] = 1, 2
    tracks = {
        1: [SimpleNamespace(timepoint=0, label_id=1, parent_id=None)],
        2: [SimpleNamespace(timepoint=0, label_id=2, parent_id=None)],
    }
    tracemalloc.start()
    try:
        ctc_export.write_ctc_results(tracks, lambda t: mask.copy(), 1, tmp_path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 3.5 * mask.nbytes, f"CTC export needed {peak / mask.nbytes:.1f} frames"
    assert (tmp_path / "res_track.txt").read_text().split("\n")[:2] == ["1 0 0 0", "2 0 0 0"]


@pytest.mark.gpu
def test_gpu_tracking_of_a_sparse_volume_keeps_only_blocks_and_foreground_on_the_device(monkeypatch):
    """Extraction and overlap matching on the GPU never hold a whole frame on the device.

    Each used to upload whole volumes -- the mask and the image to extract, then both masks of
    the pair as int32 to match: ~34 GB of device memory on Fluo-N3DL-TRIF, whose frames are
    1.8 Gvoxel and 0.001% foreground, against HOCT's 3.8 GB.
    """
    cp = pytest.importorskip("cupy")
    from cupy.cuda.memory_hook import MemoryHook

    from bfs2.tracking import iou_matching, nucleus_tracker

    if not nucleus_tracker.USE_GPU:
        pytest.skip("needs a GPU")

    class InUse(MemoryHook):
        name = "InUse"

        def __init__(self):
            self.now = self.peak = 0
            self.sizes: dict[int, int] = {}
            self.in_histogram = False

        def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
            if self.in_histogram:
                return
            self.sizes[mem_ptr] = mem_size
            self.now += mem_size
            self.peak = max(self.peak, self.now)

        def free_postprocess(self, device_id, mem_size, mem_ptr, pmem_id):
            self.now -= self.sizes.pop(mem_ptr, 0)

    hook = InUse()
    # An image histogram (one bin per uint16 value) costs CUB scratch that is set by the GPU,
    # not by the frame: 165 MB where this test was written, 267 MB on an RTX 5090, flat beyond
    # ~8 MB of input. Only allocations made inside such a bincount are left out of the bound;
    # the per-label bincounts and every upload still count, so a whole frame on the device
    # fails the test whichever phase holds it.
    bincount = cp.bincount

    def bincount_outside_the_bound(x, weights=None, minlength=None):
        if (minlength or 0) < 1 << 16:
            return bincount(x, weights=weights, minlength=minlength)
        hook.in_histogram = True
        try:
            return bincount(x, weights=weights, minlength=minlength)
        finally:
            hook.in_histogram = False

    monkeypatch.setattr(cp, "bincount", bincount_outside_the_bound)

    shape = (64, 2048, 1024)  # 268 MB a volume
    monkeypatch.setattr(nucleus_tracker, "EXTRACT_BLOCK_VOXELS", 4 * 2048 * 1024)
    frames = []
    for t in range(2):
        mask = np.zeros(shape, np.uint16)
        for i in range(20):
            z, y = 3 * i + 1, 20 * i + 10
            mask[z : z + 2, y + t : y + t + 6, 100:106] = i + 1
        assert mask.size >= nucleus_tracker.LARGE_FRAME_VOXELS
        image = np.full(shape, 100, np.uint16) + 50 * (mask > 0).astype(np.uint16)
        frame: dict = {}
        nuclei = nucleus_tracker.extract_nuclei_from_mask(mask, t, intensity=image, frame_out=frame)
        frames.append((frame["sparse"], nuclei))
    with hook:
        mask = frames[1][0].dense()
        nucleus_tracker.extract_nuclei_from_mask(mask, 1, intensity=image, frame_out={})
        iou_matching.gpu_overlap_hungarian(
            frames[0][0], frames[1][0], frames[0][1], frames[1][1], 20.0, 0.1, lambda a, b: True, {}, {}, [100], 2.0
        )
    cp.get_default_memory_pool().free_all_blocks()
    assert hook.peak < mask.nbytes, f"device held {hook.peak / mask.nbytes:.2f} frames outside image histograms"


@pytest.mark.gpu
def test_each_frame_starts_with_the_device_pool_released(tmp_path):
    """A frame's device arrays are sized by its foreground, which grows as the cells multiply.

    Freed pool blocks are then almost never large enough for the next frame, and without a
    per-frame release the CuPy cache grew to the whole 48 GB card on the AICS61 lattice while
    the working set stayed under 2 GB. So every frame must start with no more cached than the
    next frame's read is using at that moment.
    """
    cp = pytest.importorskip("cupy")
    import unittest.mock

    from bfs2.tracking import nucleus_tracker, orchestrator

    if not nucleus_tracker.USE_GPU:
        pytest.skip("needs a GPU")
    shape, files = (8, 256, 256), []
    for t in range(8):
        mask = np.zeros(shape, np.uint16)
        for i in range(6 + 3 * t):  # a few more cells every frame
            y, x = 12 + 20 * (i // 12), 12 + 20 * (i % 12)
            mask[2:6, y : y + 8, x : x + 8] = i + 1
        path = tmp_path / f"s_S0_C0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(path, mask, photometric="minisblack")
        files.append((str(path), t))
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    cached = []
    real = orchestrator.extract_nuclei_from_sparse

    def extract(*a, **k):
        cached.append(pool.total_bytes())
        return real(*a, **k)

    with unittest.mock.patch.object(orchestrator, "extract_nuclei_from_sparse", extract):
        orchestrator.process_position_group(
            ("s_S0", "C0"),
            files,
            tmp_path / "out",
            {"search_radius": 20.0, "voxel_xy_um": "1", "voxel_z_um": "1", "write_outputs": False},
            gpu_device=0,
        )
    # The next frame is read (on its own stream) while this one is tracked, so what that read holds
    # at the moment may be cached too -- a block of a frame, never a growing pile.
    frame_bytes = int(np.prod(shape)) * 2
    assert len(cached) == 8 and max(cached[1:]) <= 4 * frame_bytes, f"cached at each frame's start: {cached}"


def _tiled_points(n_tiles: int, per_tile: int, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prev = np.concatenate([rng.uniform(0, 100, (per_tile, 3)) + [0, 1000 * t, 0] for t in range(n_tiles)])
    return prev, prev + rng.normal(0, 3, prev.shape)


@pytest.mark.unit
def test_the_no_link_assignment_does_not_build_the_whole_augmented_matrix():
    """A 3,000 x 3,000 frame pair in 20 separate tissues: the augmented matrix was 6,000^2 float64 (288 MB)."""
    from bfs2.tracking.cost_functions import assign_with_no_link_option

    prev, curr = _tiled_points(20, 150)
    d = np.linalg.norm(prev[:, None, :] - curr[None, :, :], axis=2)
    cost = np.where(d < 30, d / 30 + 0.1, 2.0).astype(np.float32)
    del d
    tracemalloc.start()
    try:
        rows, _cols = assign_with_no_link_option(cost, 1.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(rows) > 0.9 * len(prev)
    assert peak < 2.5 * cost.size * 8, f"{peak / 2**20:.0f} MB for a {cost.nbytes / 2**20:.0f} MB cost matrix"


@pytest.mark.unit
def test_the_local_flow_builds_no_dense_frame_pair_matrices():
    """2,000 nuclei in 20 tissues: the dense distances and augmented matrix were ~230 MB a pass."""
    from bfs2.tracking.nucleus_tracker import Nucleus

    prev, curr = _tiled_points(20, 100)
    prev_n = [Nucleus(i + 1, None, 0, tuple(p), 500) for i, p in enumerate(prev)]
    curr_n = [Nucleus(i + 1, None, 1, tuple(p), 500) for i, p in enumerate(curr)]
    tracker = NucleusTracker(search_radius=30.0)
    tracemalloc.start()
    try:
        tracker._local_flow(prev_n, curr_n)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 30 * 2**20, f"{peak / 2**20:.0f} MB"


@pytest.mark.unit
def test_ctc_relabelling_is_lut_indexing_block_by_block(monkeypatch):
    from bfs2.tracking import ctc_export

    monkeypatch.setattr(ctc_export, "PRESENT_BLOCK_VOXELS", 1000)
    rng = np.random.default_rng(3)
    mask = np.zeros((6, 40, 50), np.uint16)
    mask[2, 5:9, 7:30] = rng.integers(1, 9, (4, 23))  # most blocks empty
    for lut0 in (0, 3):
        lut = rng.integers(0, 70000, 9).astype(np.uint32)
        lut[0] = lut0
        out, present = ctc_export._relabel_frame(mask, lut)
        np.testing.assert_array_equal(out, lut[mask])
        assert out.dtype == lut.dtype
        assert present == {int(v) for v in np.unique(lut[mask])} - {0}
