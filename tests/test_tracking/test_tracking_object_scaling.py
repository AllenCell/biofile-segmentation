"""Work per nucleus must not grow with the number of nuclei in a frame.

The tracker is meant for 1,000,000 nuclei per frame. A pass that compares every event with
every other one of the frame (or of the movie) is invisible at a few thousand nuclei and runs
for hours at a million, so each test here builds the same small scene tiled side by side ``k``
and ``4 k`` times and requires the Python work to grow ~4x, not ~16x. Counted, not timed: call
counts are deterministic, wall time on scenes this small is scheduler noise.
"""

from __future__ import annotations

import cProfile
import pstats

import pytest

from bfs2.tracking.nucleus_tracker import Nucleus

TILE_UM = 100.0  # tiles further apart than any search radius here, so they never interact


def _python_calls(fn, *args, **kwargs) -> int:
    """Python-level function calls made by ``fn(*args, **kwargs)`` (builtins left out)."""
    prof = cProfile.Profile()
    prof.enable()
    try:
        fn(*args, **kwargs)
    finally:
        prof.disable()
    return sum(v[1] for key, v in pstats.Stats(prof).stats.items() if key[0] != "~")  # type: ignore[attr-defined]


def _grows_linearly(calls_k: int, calls_4k: int) -> bool:
    return calls_4k < 6 * calls_k


# --- repair_crossed_sisters -------------------------------------------------------------------


def _sister_nucleus(tid, tp, um3, at, parent=None, kids=()):
    n = Nucleus(label_id=tid * 1000 + tp, mask=None, timepoint=tp, centroid=at, area=int(um3))
    n.track_id, n.parent_id, n.children_ids, n.volume_um3 = tid, parent, list(kids), float(um3)
    return n


def _crossed_sisters_tiles(k: int) -> dict:
    """``k`` copies of test_crossed_sisters' AICS61 T182 scene, each with its own ids, ``TILE_UM`` apart."""
    tracks = {}
    for i in range(k):
        dx, o = i * TILE_UM, 1000 * (i + 1)

        def at(z, y, x, dx=dx):
            return (z, y, x + dx)

        def n(tid, tp, um3, pos, parent=None, kids=(), o=o):
            return _sister_nucleus(tid + o, tp, um3, pos, None if parent is None else parent + o, [c + o for c in kids])

        tracks.update(
            {
                71 + o: [n(71, 180, 740, at(0, 0, 0)), n(71, 181, 719, at(0, 0, 0), kids=[271, 268])],
                88 + o: [
                    n(88, 181, 906, at(0, -10, 0)),
                    n(88, 182, 474, at(0, -10, 3.8)),
                    n(88, 183, 480, at(0, -10, 3.8)),
                ],
                271 + o: [n(271, 182, 413, at(-4, 3, -3), parent=71), n(271, 183, 420, at(-4, 3, -3))],
                268 + o: [n(268, 182, 469, at(0, -10, -3.8), parent=71), n(268, 183, 480, at(0, -10, -3.8))],
                269 + o: [n(269, 182, 378, at(4, -3, 3)), n(269, 183, 390, at(4, -3, 3))],
            }
        )
    return tracks


@pytest.mark.unit
def test_crossed_sisters_are_repaired_in_every_tile_with_work_linear_in_the_divisions():
    from bfs2.tracking.mitosis_detection import repair_crossed_sisters

    def run(tracks):
        return repair_crossed_sisters(tracks, voxel_xy_um=1.0, voxel_z_um=1.0, next_track_id=10**7)

    tiles = _crossed_sisters_tiles(40)
    moves = run(tiles)
    assert sorted(old for old, _new, _t in moves) == [88 + 1000 * (i + 1) for i in range(40)]
    for i in range(40):
        o = 1000 * (i + 1)
        assert tiles[269 + o][0].parent_id == 71 + o and tiles[268 + o][0].parent_id == 88 + o

    small, large = _python_calls(run, _crossed_sisters_tiles(25)), _python_calls(run, _crossed_sisters_tiles(100))
    assert _grows_linearly(small, large), f"4x the divisions made {large / small:.1f}x the calls"


# --- division image evidence ------------------------------------------------------------------


@pytest.mark.unit
def test_division_image_evidence_takes_the_link_percentile_once_per_frame(monkeypatch):
    """Every candidate division of a frame is tested against the same series of continuation
    links; the 25th percentile of all of them was taken again for each candidate."""
    import numpy as np

    from bfs2.tracking.nucleus_tracker import NucleusTracker

    tracker = NucleusTracker(search_radius=15.0, link_model="none")
    parents = [Nucleus(i + 1, None, 0, (0.0, 0.0, 10.0 * i), 100) for i in range(200)]
    for p in parents:
        p.track_id = p.label_id
        tracker.tracks[p.track_id] = [p]
    tracker._link_footprint_r = list(np.linspace(0.0, 1.0, 5000))
    tracker._pair_footprint_r[(0, 1)] = {p.label_id: 0.9 for p in parents}

    taken = []
    percentile = np.percentile
    monkeypatch.setattr(np, "percentile", lambda *a, **k: taken.append(1) or percentile(*a, **k))
    refuted = tracker._division_image_check(0, 1, parents, set(range(len(parents))))
    daughter = Nucleus(999, None, 1, (0.0, 0.0, 0.0), 90)
    verdicts = [refuted(p, daughter, daughter) for p in parents]
    assert all(verdicts)  # r = 0.9 is above the links' 25th percentile: the image says "continued"
    assert len(taken) == 1, f"the percentile was taken {len(taken)} times for {len(parents)} candidates"


# --- frame-pair linking on the CPU path -------------------------------------------------------


def _tiled_frames(k: int, n_frames: int = 4, tile=(8, 32, 32), step=(0.0, 0.7, 0.5)):
    """``k`` side-by-side tiles of 4 drifting nuclei, plus in every frame after the first one
    newborn per tile that matches nothing (and the previous frame's newborn gone)."""
    import numpy as np

    rng = np.random.default_rng(0)
    shape = (tile[0], tile[1], tile[2] * k)
    zz, yy, xx = np.mgrid[: tile[0], : tile[1], : tile[2]]
    base = np.array([[3.5, 8, 8], [3.5, 8, 24], [3.5, 24, 8], [3.5, 24, 24]], float)
    for t in range(n_frames):
        mask = np.zeros(shape, np.uint16)
        label = 0
        for i in range(k):
            sub = mask[:, :, i * tile[2] : (i + 1) * tile[2]]
            centres = list(base + np.multiply(step, t) + rng.normal(0, 0.2, base.shape))
            radii2 = [16.0] * len(centres)
            if t:  # the newborn, at alternating sides of the tile centre
                centres.append(np.array([3.5, 16, 16]) + [0, 0, 6.0 * (t % 2) - 3.0])
                radii2.append(12.0)
            for c, r2 in zip(centres, radii2, strict=True):
                label += 1
                sub[((zz - c[0]) * 2) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < r2] = label
        yield t, mask


def _link_calls(k: int, monkeypatch) -> int:
    from bfs2.tracking import nucleus_tracker
    from bfs2.tracking.nucleus_tracker import NucleusTracker, extract_nuclei_from_mask

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    tracker = NucleusTracker(search_radius=6.0, global_window=1, link_model="none")
    frames = [(t, mask, extract_nuclei_from_mask(mask, t)) for t, mask in _tiled_frames(k)]

    def link():
        for t, mask, nuclei in frames:
            tracker.add_timepoint(t, nuclei, mask)
            tracker.track_timepoint(t)

    return _python_calls(link)


@pytest.mark.unit
def test_linking_a_frame_pair_on_the_cpu_does_work_linear_in_the_nuclei(monkeypatch):
    """The log of unmatched nuclei scanned the whole other frame for each one's closest nucleus."""
    small, large = _link_calls(25, monkeypatch), _link_calls(100, monkeypatch)
    assert _grows_linearly(small, large), f"4x the nuclei made {large / small:.1f}x the calls"


# --- distance rescue --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("rows_per_block", [1, 7, 10_000])
def test_rescue_nearest_neighbours_equal_the_whole_matrix_by_blocks(monkeypatch, rows_per_block):
    """Same argmins (first index on ties) and minima as the dense matrix, at any block size."""
    import numpy as np

    from bfs2.tracking import cost_functions

    rng = np.random.default_rng(5)
    # integer grid points: many exactly tied distances, the case where a tie-break could differ
    prev = rng.integers(0, 6, size=(57, 3)).astype(float).tolist()
    curr = rng.integers(0, 6, size=(43, 3)).astype(float).tolist()
    monkeypatch.setattr(cost_functions, "RESCUE_CHUNK_PAIRS", rows_per_block * len(curr))
    row_arg, row_min, col_arg = cost_functions._nearest_both_ways(prev, curr, 2.5, np)

    p, c = np.asarray(prev, np.float32), np.asarray(curr, np.float32)
    diffs = p[:, None, :] - c[None, :, :]
    diffs[:, :, 0] *= 2.5
    dense = np.sqrt(np.sum(diffs * diffs, axis=2))
    np.testing.assert_array_equal(row_arg, np.argmin(dense, axis=1))
    np.testing.assert_array_equal(row_min, dense[np.arange(len(prev)), np.argmin(dense, axis=1)])
    np.testing.assert_array_equal(col_arg, np.argmin(dense, axis=0))


@pytest.mark.unit
def test_distance_rescue_never_holds_the_whole_unmatched_distance_matrix(monkeypatch):
    """3,000 unmatched nuclei a side: the dense float32 matrix and its differences were 144 MB."""
    import tracemalloc

    import numpy as np

    from bfs2.tracking import cost_functions

    monkeypatch.setattr(cost_functions, "USE_GPU", False)
    monkeypatch.setattr(cost_functions, "RESCUE_CHUNK_PAIRS", 1 << 16, raising=False)
    rng = np.random.default_rng(2)
    prev = [Nucleus(i + 1, None, 0, tuple(p), 500) for i, p in enumerate(rng.uniform(0, 3000, (3000, 3)))]
    curr = [Nucleus(i + 1, None, 1, tuple(p), 500) for i, p in enumerate(rng.uniform(0, 3000, (3000, 3)))]
    matched_prev, matched_curr = set(), set()
    tracemalloc.start()
    try:
        cost_functions.distance_rescue(
            prev, curr, matched_prev, matched_curr, 30.0, 0.0, lambda a, b: True, {}, {}, [1]
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert matched_prev  # mutual nearest pairs within the gate exist and were linked
    assert peak < 40 * 2**20, f"{peak / 2**20:.0f} MB"


# --- a GPU matcher failure is not "nothing linked" --------------------------------------------


class _DeviceOutOfMemory:
    """Stands in for cupy: every call fails as an out-of-memory device would."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise MemoryError("Out of memory allocating 12,000,000,000 bytes")

        return fail


def _failing_gpu(monkeypatch):
    from bfs2.tracking import iou_matching

    monkeypatch.setattr(iou_matching, "USE_GPU", True)
    monkeypatch.setattr(iou_matching, "GPU_HUNGARIAN_AVAILABLE", True)
    monkeypatch.setattr(iou_matching, "cp", _DeviceOutOfMemory())


@pytest.mark.unit
def test_gpu_overlap_matcher_raises_instead_of_returning_no_links(monkeypatch):
    from bfs2.tracking import iou_matching

    _failing_gpu(monkeypatch)
    prev = [Nucleus(1, None, 0, (1.0, 1.0, 1.0), 10)]
    curr = [Nucleus(1, None, 1, (1.0, 1.0, 1.0), 10)]
    with pytest.raises(MemoryError):
        iou_matching.gpu_overlap_hungarian(None, None, prev, curr, 5.0, 0.1, lambda a, b: True, {}, {}, [1])


@pytest.mark.unit
def test_a_failed_gpu_frame_pair_is_linked_on_the_cpu(monkeypatch, caplog):
    """The matcher swallowed its own failure and returned no links: every nucleus of the frame then
    started a new track, with only a warning from inside the matcher."""
    from bfs2.tracking import nucleus_tracker

    def track(gpu_fails: bool):
        # 3 px a frame: overlap links it (search radius 4.5), the distance rescue (0.6 x 4.5) cannot
        tracker = nucleus_tracker.NucleusTracker(search_radius=4.5, global_window=1, link_model="none")
        for t, mask in _tiled_frames(20, n_frames=3, step=(0.0, 3.0, 0.0)):
            nuclei = nucleus_tracker.extract_nuclei_from_mask(mask, t)
            monkeypatch.setattr(nucleus_tracker, "USE_GPU", gpu_fails)
            tracker.add_timepoint(t, nuclei, mask)
            tracker.track_timepoint(t)
            monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
        return sorted((n.timepoint, n.label_id, tid) for tid, ns in tracker.tracks.items() for n in ns)

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    expected = track(gpu_fails=False)
    _failing_gpu(monkeypatch)
    with caplog.at_level("WARNING"):
        got = track(gpu_fails=True)
    assert got == expected
    assert "linking this frame pair on the CPU" in caplog.text and "MemoryError" in caplog.text


# --- device memory: a block of the foreground at a time ---------------------------------------


def _random_frame_pair(seed: int, shape=(6, 40, 50)):
    import numpy as np

    from bfs2.tracking.sparse_labels import SparseLabels

    rng = np.random.default_rng(seed)
    a = rng.integers(0, 9, size=shape).astype(np.uint32) * (rng.random(shape) < 0.5)
    b = np.roll(a, 3, axis=2) * (rng.random(shape) < 0.7)
    b[b > 0] += 70_000  # ids above uint16, as at a million nuclei
    return SparseLabels.from_dense(a), SparseLabels.from_dense(b.astype(np.uint32))


@pytest.mark.unit
@pytest.mark.parametrize("block", [1, 13, 997, 10**9])
def test_blocked_pair_counts_equal_the_whole_frame_count(block):
    import numpy as np

    from bfs2.tracking.sparse_labels import blocked_label_counts, blocked_pair_counts, overlap_pairs

    for seed in range(5):
        prev, curr = _random_frame_pair(seed)
        pid, cid = overlap_pairs(prev.idx, prev.labels.astype(np.int32), curr.idx, curr.labels.astype(np.int32), np)
        base = int(curr.max()) + 1
        keys, counts = np.unique(pid.astype(np.int64) * base + cid.astype(np.int64), return_counts=True)
        p, c, n = blocked_pair_counts(prev, curr, np, block=block)
        np.testing.assert_array_equal(p, keys // base)
        np.testing.assert_array_equal(c, keys % base)
        np.testing.assert_array_equal(n, counts)
        for sp in (prev, curr):
            whole = np.bincount(sp.labels.astype(np.int32), minlength=1)
            got = blocked_label_counts(sp.labels, np, block=block)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(got, whole)


@pytest.mark.unit
@pytest.mark.parametrize("block", [1, 17, 4096])
def test_label_sums_by_blocks_equal_the_whole_foreground(block):
    import numpy as np

    from bfs2.tracking.nucleus_tracker import _label_sums

    prev, _ = _random_frame_pair(11)
    values = np.random.default_rng(1).integers(0, 65535, size=prev.idx.size).astype(np.uint16)
    m = int(prev.labels.max())
    whole = _label_sums(prev.idx, prev.labels, values, prev.shape, m)
    got = _label_sums(prev.idx, prev.labels, values, prev.shape, m, block=block)
    assert len(got) == len(whole) == 7
    for g, w in zip(got, whole, strict=True):
        for x, y in zip(g, w, strict=True) if isinstance(g, tuple) else ((g, w),):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)


@pytest.mark.unit
@pytest.mark.parametrize("block", [1, 29, 10**6])
def test_footprint_correlations_by_blocks_equal_the_whole_footprint(block):
    import numpy as np

    from bfs2.tracking.mitosis_detection import footprint_correlations_on_device

    prev, _ = _random_frame_pair(4)
    rng = np.random.default_rng(9)
    a = rng.integers(0, 4000, size=prev.labels.size).astype(np.uint16)
    b = (a // 2 + rng.integers(0, 900, size=a.size)).astype(np.uint16)
    whole = footprint_correlations_on_device(prev.labels, a, b, np)
    assert whole
    assert footprint_correlations_on_device(prev.labels, a, b, np, upload=np.asarray, block=block) == whole


# --- the no-link assignment of a component spanning the field ---------------------------------


def _field_problem(n: int = 3000, seed: int = 3):
    """A contiguous field of drifting nuclei: every link within the radius, one giant component."""
    import numpy as np
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    side = np.sqrt(n) * 10.0
    prev = np.column_stack([rng.uniform(0, 20, n), rng.uniform(0, side, (n, 2))])
    curr = prev + rng.normal(0, 1.5, prev.shape) + [0, 2.0, 1.0]
    curr = np.vstack([curr, rng.uniform(0, side, (n // 50, 3)) * [20 / side, 1, 1]])  # newborns
    pairs = cKDTree(prev).sparse_distance_matrix(cKDTree(curr), 15.0, output_type="ndarray")
    i, j = pairs["i"].astype(np.intp), pairs["j"].astype(np.intp)
    cost = np.linalg.norm(prev[i] - curr[j], axis=1) / 15.0 + 0.1
    return prev, curr, i, j, cost


@pytest.mark.unit
def test_tiled_assignment_is_the_whole_component_optimum(monkeypatch):
    import numpy as np

    from bfs2.tracking import cost_functions as cf

    prev, curr, i, j, cost = _field_problem()
    whole = cf.assign_pairs_with_no_link_option(len(prev), len(curr), i, j, cost, 1.0)
    monkeypatch.setattr(cf, "TILED_COMPONENT_MIN_NUCLEI", 1000)
    monkeypatch.setattr(cf, "TILE_CORE_NUCLEI", 150)
    used = []
    tiled_solve = cf._solve_component_tiled
    monkeypatch.setattr(cf, "_solve_component_tiled", lambda *a, **k: used.append(1) or tiled_solve(*a, **k))
    got = cf.assign_pairs_with_no_link_option(len(prev), len(curr), i, j, cost, 1.0, points=(prev, curr))
    assert used and tiled_solve(i, j, cost, prev, curr, 1.0) is not None  # the tiles were proven optimal
    np.testing.assert_array_equal(got[0], whole[0])
    np.testing.assert_array_equal(got[1], whole[1])


@pytest.mark.unit
def test_optimality_certificate_accepts_only_an_optimum():
    import numpy as np

    from bfs2.tracking import cost_functions as cf

    prev, curr, i, j, cost = _field_problem(600)
    r, c = cf.assign_pairs_with_no_link_option(len(prev), len(curr), i, j, cost, 1.0)
    assert cf._no_link_optimal(len(prev), len(curr), i, j, cost, r, c, 1.0)
    assert not cf._no_link_optimal(len(prev), len(curr), i, j, cost, r[1:], c[1:], 1.0)  # one link dropped
    swapped = c.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert not cf._no_link_optimal(len(prev), len(curr), i, j, cost, r, swapped, 1.0)  # not candidate pairs / worse


@pytest.mark.unit
def test_tiled_assignment_falls_back_to_the_whole_component_when_not_proven(monkeypatch):
    import numpy as np

    from bfs2.tracking import cost_functions as cf

    prev, curr, i, j, cost = _field_problem()
    whole = cf.assign_pairs_with_no_link_option(len(prev), len(curr), i, j, cost, 1.0)
    monkeypatch.setattr(cf, "TILED_COMPONENT_MIN_NUCLEI", 1000)
    monkeypatch.setattr(cf, "TILE_CORE_NUCLEI", 150)
    monkeypatch.setattr(cf, "_no_link_optimal", lambda *a, **k: False)
    got = cf.assign_pairs_with_no_link_option(len(prev), len(curr), i, j, cost, 1.0, points=(prev, curr))
    np.testing.assert_array_equal(got[0], whole[0])
    np.testing.assert_array_equal(got[1], whole[1])


# --- border-cut daughters ---------------------------------------------------------------------


class _CountingLabels(__import__("numpy").ndarray):
    """A label array that counts whole-array comparisons (``labels == label``)."""

    compared = 0

    def __eq__(self, other):
        type(self).compared += 1
        return super().__eq__(other)


@pytest.mark.unit
def test_border_cut_daughters_are_checked_without_scanning_the_frame_each_time():
    import numpy as np

    from bfs2.tracking import mitosis_detection
    from bfs2.tracking.sparse_labels import SparseLabels, as_sparse

    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(8):
        prev = rng.integers(0, 30, size=(4, 30, 40)).astype(np.uint32) * (rng.random((4, 30, 40)) < 0.4)
        curr = np.roll(prev, seed, axis=2)
        curr[:, 0, : 3 + seed] = 40  # a daughter on the y border
        curr[:, 5:9, -1] = 41  # and one on the x border
        sp = as_sparse(curr)
        counted = SparseLabels(sp.shape, sp.idx, sp.labels.view(_CountingLabels))
        lateral = mitosis_detection.LateralBorderVoxels(counted)
        for d in (40, 41, *np.unique(curr[curr > 0]).tolist()[:6]):
            for mother in np.unique(prev[prev > 0]).tolist()[:3]:
                m = Nucleus(mother, None, 0, (0.0, 0.0, 0.0), 10)
                dn = Nucleus(int(d), None, 1, (0.0, 0.0, 0.0), 10)
                m.touches_border = dn.touches_border = True
                whole = mitosis_detection.daughter_enters_field(m, dn, prev, curr)
                _CountingLabels.compared = 0
                assert mitosis_detection.daughter_enters_field(m, dn, as_sparse(prev), counted, lateral) is whole
                assert _CountingLabels.compared == 0
                checked += whole
    assert checked > 0


# --- local flow -------------------------------------------------------------------------------


@pytest.mark.unit
def test_neighbour_median_moves_equal_numpy_medians_nucleus_by_nucleus(monkeypatch):
    import numpy as np
    from scipy.spatial import cKDTree

    from bfs2.tracking import nucleus_tracker
    from bfs2.tracking.nucleus_tracker import LOCAL_FLOW_MIN_NEIGHBOURS, _neighbour_median_moves

    monkeypatch.setattr(nucleus_tracker, "NEIGHBOUR_MEDIAN_CHUNK", 7)
    rng = np.random.default_rng(4)
    prev = np.round(rng.uniform(0, 40, (300, 3)))
    rows = np.sort(rng.choice(300, 260, replace=False))
    moves = np.round(rng.normal(0, 1.0, (260, 3)) * 2) / 2  # many ties, and -0.0 from rounding
    starts = cKDTree(prev[rows])
    owners = rng.choice(300, 120, replace=False)
    flows, measured = _neighbour_median_moves(prev, owners, starts, rows, moves, 6.0)
    for k, i in enumerate(owners):
        near = [m for m in starts.query_ball_point(prev[i], 6.0) if rows[m] != i]
        assert measured[k] == (len(near) >= LOCAL_FLOW_MIN_NEIGHBOURS)
        expected = np.median(moves[near], axis=0) if measured[k] else np.zeros(3)
        assert flows[k].tobytes() == expected.tobytes()  # bitwise, signed zeros included


@pytest.mark.unit
def test_local_flow_does_not_make_python_calls_per_neighbour():
    """A median and a list per nucleus: ~116 Python calls a nucleus on this field, now ~13."""
    import numpy as np

    from bfs2.tracking.nucleus_tracker import NucleusTracker

    rng = np.random.default_rng(0)
    side = np.sqrt(2000) * 10.0
    prev = np.column_stack([rng.uniform(0, 20, 2000), rng.uniform(0, side, (2000, 2))])
    curr = prev + rng.normal(0, 1.5, prev.shape) + [0, 2, 1]
    prev_n = [Nucleus(i + 1, None, 0, tuple(p), 400) for i, p in enumerate(prev)]
    curr_n = [Nucleus(i + 1, None, 1, tuple(p), 400) for i, p in enumerate(curr)]
    tracker = NucleusTracker(search_radius=15.0)
    calls = _python_calls(tracker._local_flow, prev_n, curr_n)
    assert calls < 40 * len(prev_n), f"{calls / len(prev_n):.0f} Python calls a nucleus"


# --- host memory: idle window frames as runs --------------------------------------------------


def _random_sparse(seed: int, big_index: bool):
    import numpy as np

    from bfs2.tracking.sparse_labels import SparseLabels

    rng = np.random.default_rng(seed)
    shape = (3, 2**15, 2**15) if big_index else (5, 30, 40)  # > 2**31 voxels: int64 index
    n = 4000
    starts = np.sort(rng.choice(int(np.prod(shape)) - 50, n, replace=False))
    lengths = rng.integers(1, 20, n)
    idx = np.unique(np.concatenate([np.arange(s, s + k) for s, k in zip(starts, lengths, strict=True)]))
    labels = (idx // 7 % 300 + 1).astype(np.uint32 if seed % 2 else np.uint16)
    labels[rng.random(idx.size) < 0.05] = 77  # labels changing inside a run of indices
    return SparseLabels(shape, idx.astype(np.int64 if big_index else np.int32), labels)


@pytest.mark.unit
@pytest.mark.parametrize("big_index", [False, True])
def test_run_length_frames_decode_to_the_same_arrays(big_index):
    from bfs2.tracking.sparse_labels import RunLengthLabels

    for seed in range(6):
        sp = _random_sparse(seed, big_index)
        run = RunLengthLabels.encode(sp)
        assert run is not None and run.nbytes < sp.nbytes
        back = run.decode()
        assert back.shape == sp.shape
        assert back.idx.dtype == sp.idx.dtype and back.labels.dtype == sp.labels.dtype
        assert back.idx.tobytes() == sp.idx.tobytes() and back.labels.tobytes() == sp.labels.tobytes()


@pytest.mark.unit
def test_resident_frames_keep_only_the_frames_in_use_decoded(monkeypatch):
    from bfs2.tracking import sparse_labels
    from bfs2.tracking.sparse_labels import ResidentFrames, RunLengthLabels, SparseLabels

    monkeypatch.setattr(sparse_labels, "RESIDENT_ENCODE_MIN_BYTES", 0)
    frames = {t: _random_sparse(t, False) for t in range(7)}
    held = ResidentFrames()
    for t, sp in frames.items():
        held[t] = sp
    assert sum(isinstance(v, RunLengthLabels) for v in dict.values(held)) == 4
    for t in (0, 1, 0, 6, 3):  # the window's oldest two, the newest, one in between
        got = held[t] if t % 2 else held.get(t)
        assert isinstance(got, SparseLabels)
        assert got.idx.tobytes() == frames[t].idx.tobytes() and got.labels.tobytes() == frames[t].labels.tobytes()
    assert sum(isinstance(v, SparseLabels) for v in dict.values(held)) == sparse_labels.RESIDENT_PLAIN_FRAMES
    held.pop(0)
    assert 0 not in held and held.get(0) is None


@pytest.mark.unit
def test_tracking_with_encoded_window_frames_is_identical(monkeypatch):
    """Every window frame encoded as soon as it goes idle: the same tracks as frames held whole."""
    from bfs2.tracking import nucleus_tracker, sparse_labels

    def track(encode: bool):
        monkeypatch.setattr(sparse_labels, "RESIDENT_ENCODE_MIN_BYTES", 0 if encode else 2**62)
        tracker = nucleus_tracker.NucleusTracker(search_radius=6.0, global_window=4, link_model="none")
        for t, mask in _tiled_frames(12, n_frames=8):
            tracker.add_timepoint(t, nucleus_tracker.extract_nuclei_from_mask(mask, t), mask)
            tracker.track_timepoint(t)
        while len(tracker.window_timepoints) >= 2:
            tracker._optimize_window_and_commit_first()
        return sorted((n.timepoint, n.label_id, tid, n.parent_id) for tid, ns in tracker.tracks.items() for n in ns)

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    assert track(encode=True) == track(encode=False)
