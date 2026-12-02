"""The sparse forms of the tracker's per-frame steps decide exactly what the dense ones decided.

Each dense step -- the augmented assignment, the local flow built on it, the appearance-history
screen and the division detector's newborn x continuation scans -- was replaced by one that only
visits the pairs that can matter. Each test holds the sparse step to the dense one's answer on
random frames, and the size tests hold it to linear memory on a tiled frame, where the dense
augmented matrix alone was (n_prev + n_curr)^2 float64.
"""

from __future__ import annotations

import copy
import logging
import tracemalloc

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from bfs2.tracking import cost_functions, mitosis_detection
from bfs2.tracking.cost_functions import (
    APPEARANCE_HISTORY_COST_PER_UNIT,
    APPEARANCE_HISTORY_MIN_SCORE,
    appearance_history_score,
    assign_pairs_with_no_link_option,
    assign_with_no_link_option,
)
from bfs2.tracking.nucleus_tracker import (
    LOCAL_FLOW_MAX_PASSES,
    LOCAL_FLOW_MIN_NEIGHBOURS,
    LOCAL_FLOW_MIN_RADII,
    LOCAL_FLOW_RADII,
    Nucleus,
    NucleusTracker,
)


def _dense(cost: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """The whole-matrix augmented solve the component solve replaced."""
    cost = np.asarray(cost, dtype=np.float64)
    n_prev, n_curr = cost.shape
    if n_prev == 0 or n_curr == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    big = np.zeros((n_prev + n_curr, n_curr + n_prev))
    big[:n_prev, :n_curr] = np.where(cost < threshold, cost, 1e9)
    big[:n_prev, n_curr:] = 1e9
    big[n_prev:, :n_curr] = 1e9
    big[np.arange(n_prev), n_curr + np.arange(n_prev)] = 0.5 * threshold
    big[n_prev + np.arange(n_curr), np.arange(n_curr)] = 0.5 * threshold
    rows, cols = linear_sum_assignment(big)
    real = (rows < n_prev) & (cols < n_curr)
    return rows[real], cols[real]


def _total(cost, rows, cols, threshold) -> float:
    n_prev, n_curr = cost.shape
    return float(np.asarray(cost, np.float64)[rows, cols].sum() + 0.5 * threshold * (n_prev + n_curr - 2 * len(rows)))


@pytest.mark.unit
def test_component_solve_equals_the_whole_matrix_solve_on_real_valued_costs():
    rng = np.random.default_rng(0)
    for trial in range(600):
        n_prev, n_curr = rng.integers(0, 40, 2)
        density = [1.0, 0.3, 0.05][trial % 3]
        cost = np.where(rng.random((n_prev, n_curr)) < density, rng.random((n_prev, n_curr)) * 1.2, 2.0)
        if trial % 2:
            cost = cost.astype(np.float32)
        got = assign_with_no_link_option(cost, 1.0)
        want = _dense(cost, 1.0)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        assert got[0].dtype == np.intp and got[1].dtype == np.intp


@pytest.mark.unit
def test_component_solve_reaches_the_same_optimum_on_exactly_tied_costs():
    """Integer-grid distances tie exactly; the chosen optimum may differ, never its cost."""
    rng = np.random.default_rng(1)
    for _ in range(600):
        n_prev, n_curr = rng.integers(1, 30, 2)
        p, c = rng.integers(0, 8, (n_prev, 2)), rng.integers(0, 8, (n_curr, 2))
        d = np.linalg.norm(p[:, None] - c[None], axis=2)
        cost = np.where(d < 3, d / 3 + 0.1, 2.0)
        got, want = assign_with_no_link_option(cost, 1.0), _dense(cost, 1.0)
        assert _total(cost, *got, 1.0) == pytest.approx(_total(cost, *want, 1.0), abs=1e-9)
        assert len(set(got[0])) == len(got[0]) and len(set(got[1])) == len(got[1])


@pytest.mark.unit
def test_pairs_form_ignores_pairs_at_or_above_the_threshold_and_empty_frames():
    rows, cols = assign_pairs_with_no_link_option(3, 3, [0, 1], [0, 1], [1.0, 1.5], 1.0)
    assert rows.size == 0 and cols.size == 0
    rows, cols = assign_pairs_with_no_link_option(0, 3, [], [], [], 1.0)
    assert rows.size == 0
    rows, cols = assign_pairs_with_no_link_option(4, 5, [3, 0], [4, 2], [0.2, 0.3], 1.0)
    np.testing.assert_array_equal(rows, [0, 3])
    np.testing.assert_array_equal(cols, [2, 4])


@pytest.mark.unit
def test_sparse_component_solve_equals_the_whole_matrix_solve(monkeypatch):
    """Every component solved sparsely: the same links on real-valued costs, the same optimum on ties."""
    monkeypatch.setattr(cost_functions, "DENSE_COMPONENT_MAX_NUCLEI", 0)
    rng = np.random.default_rng(3)
    for trial in range(600):
        n_prev, n_curr = rng.integers(0, 40, 2)
        density = [1.0, 0.3, 0.05][trial % 3]
        cost = np.where(rng.random((n_prev, n_curr)) < density, rng.random((n_prev, n_curr)) * 1.2, 2.0)
        if trial % 2:
            cost = cost.astype(np.float32)
        got, want = assign_with_no_link_option(cost, 1.0), _dense(cost, 1.0)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        assert got[0].dtype == np.intp and got[1].dtype == np.intp
    for _ in range(300):
        n_prev, n_curr = rng.integers(1, 30, 2)
        p, c = rng.integers(0, 8, (n_prev, 2)), rng.integers(0, 8, (n_curr, 2))
        d = np.linalg.norm(p[:, None] - c[None], axis=2)
        cost = np.where(d < 3, d / 3 + 0.1, 2.0)
        got, want = assign_with_no_link_option(cost, 1.0), _dense(cost, 1.0)
        assert _total(cost, *got, 1.0) == pytest.approx(_total(cost, *want, 1.0), abs=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("low", [0.0, -0.4])
def test_sparse_component_solve_keeps_zero_and_negative_link_costs(monkeypatch, low):
    """The sparse solver drops zero weights; a link costing 0 or less must still be offered."""
    monkeypatch.setattr(cost_functions, "DENSE_COMPONENT_MAX_NUCLEI", 0)
    cost = np.array([[low, 0.3, 2.0], [0.2, low, 0.9], [2.0, 0.6, 0.5]])
    got, want = assign_with_no_link_option(cost, 1.0), _dense(cost, 1.0)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[1], [0, 1, 2])


def _tiles(n_tiles: int, per_tile: int, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Two frames of ``n_tiles`` far-apart tiles, each a dense cluster of ``per_tile`` points."""
    rng = np.random.default_rng(seed)
    prev = np.concatenate([rng.uniform(0, 100, (per_tile, 3)) + [0, 1000 * t, 0] for t in range(n_tiles)])
    return prev, prev + rng.normal(0, 3, prev.shape)


@pytest.mark.unit
def test_a_tiled_frame_pair_is_solved_without_the_whole_augmented_matrix():
    """40 tiles x 150 nuclei: the dense augmented matrix would be 12,000^2 float64 (1.15 GB)."""
    prev, curr = _tiles(40, 150)
    pairs = cKDTree(prev).sparse_distance_matrix(cKDTree(curr), 30.0, output_type="ndarray")
    tracemalloc.start()
    try:
        rows, cols = assign_pairs_with_no_link_option(
            len(prev), len(curr), pairs["i"], pairs["j"], pairs["v"] / 30.0 + 0.1, 1.0
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100 * 2**20, f"{peak / 2**20:.0f} MB"
    assert len(rows) > 0.9 * len(prev)


def _dense_local_flow(tracker: NucleusTracker, prev_nuclei, curr_nuclei) -> np.ndarray:
    """``NucleusTracker._local_flow`` as it was, on the dense distance matrix."""
    from bfs2.tracking import plausibility_gates

    scale = np.array([tracker.z_scale, 1.0, 1.0])
    prev = np.array([n.centroid for n in prev_nuclei], dtype=float) * scale
    curr = np.array([n.centroid for n in curr_nuclei], dtype=float) * scale
    radius = max(tracker.search_radius, 1e-6)

    def links(offsets):
        dist = np.linalg.norm((prev + offsets)[:, None, :] - curr[None, :, :], axis=2)
        return _dense(np.where(dist < radius, dist / radius + tracker.dist_weight_in_cost, 2.0), 1.0)

    floor = np.zeros(len(prev_nuclei))
    if not plausibility_gates.detections_are_markers([n.area for n in prev_nuclei + curr_nuclei]):
        floor = LOCAL_FLOW_MIN_RADII * np.array(
            [
                plausibility_gates.equivalent_radius(float(n.area), n.planar, max(tracker.z_scale, 1e-12))
                for n in prev_nuclei
            ]
        )
    offsets = np.zeros_like(prev)
    rows, cols = links(offsets)
    for _ in range(LOCAL_FLOW_MAX_PASSES):
        if len(rows) < LOCAL_FLOW_MIN_NEIGHBOURS:
            break
        moves = curr[cols] - prev[rows]
        starts = cKDTree(prev[rows])
        offsets = np.zeros_like(prev)
        for i, point in enumerate(prev):
            near = [k for k in starts.query_ball_point(point, LOCAL_FLOW_RADII * radius) if rows[k] != i]
            if len(near) >= LOCAL_FLOW_MIN_NEIGHBOURS:
                flow = np.median(moves[near], axis=0)
                if np.linalg.norm(flow) >= floor[i]:
                    offsets[i] = flow
        new_rows, new_cols = links(offsets)
        if np.array_equal(new_rows, rows) and np.array_equal(new_cols, cols):
            break
        rows, cols = new_rows, new_cols
    return offsets / scale


def _nucleus(label: int, track_id: int | None, t: int, centroid, area: int) -> Nucleus:
    n = Nucleus(label, None, t, tuple(float(v) for v in centroid), area)
    n.track_id = track_id
    return n


def _nuclei(points: np.ndarray, t: int, areas) -> list[Nucleus]:
    return [Nucleus(i + 1, None, t, tuple(p), int(a)) for i, (p, a) in enumerate(zip(points, areas, strict=True))]


@pytest.mark.unit
@pytest.mark.parametrize("markers", [False, True])
def test_local_flow_equals_the_dense_computation(markers):
    rng = np.random.default_rng(3)
    for _ in range(12):
        n = int(rng.integers(20, 160))
        prev = rng.uniform(0, 300, (n, 3)) * [0.2, 1, 1]
        # A drifting cluster, a still one and noise: every flow branch is taken.
        drift = np.where(prev[:, 1:2] < 150, [0.0, 14.0, -9.0], [0.0, 1.0, 0.0])
        curr = prev + drift + rng.normal(0, 1.5, prev.shape)
        keep = rng.random(n) > 0.05
        areas = np.full(n, 27) if markers else rng.integers(300, 900, n)
        prev_n, curr_n = _nuclei(prev, 0, areas), _nuclei(curr[keep], 1, areas[keep])
        tracker = NucleusTracker(search_radius=float(rng.uniform(15, 40)), z_scale=float(rng.uniform(1, 5)))
        np.testing.assert_array_equal(tracker._local_flow(prev_n, curr_n), _dense_local_flow(tracker, prev_n, curr_n))


def _scan_appearance_candidates(cost, prev_nuclei, curr_nuclei, tracks_dict):
    """The pairwise scan ``swap_by_appearance_history`` replaced: its (gain, i, j) candidates."""
    row_to_curr = cost_functions._continuations(prev_nuclei, curr_nuclei, tracks_dict)
    feats_prev = [cost_functions._appearance_features(n) for n in prev_nuclei]
    feats_curr = [cost_functions._appearance_features(n) for n in curr_nuclei]
    spread = 0.5 * (
        np.array([cost_functions._robust_spread(np.array([f[k] for f in feats_prev])) for k in range(2)])
        + np.array([cost_functions._robust_spread(np.array([f[k] for f in feats_curr])) for k in range(2)])
    )
    candidates = []
    for i, ci in row_to_curr.items():
        for j in np.nonzero(cost[:, ci] < 1.0)[0]:
            j = int(j)
            cj = row_to_curr.get(j)
            if j <= i or cj is None or cost[i, cj] >= 1.0:
                continue
            margin = cost[i, cj] + cost[j, ci] - cost[i, ci] - cost[j, cj]
            ha = cost_functions._appearance_history(prev_nuclei[i], tracks_dict)
            hb = cost_functions._appearance_history(prev_nuclei[j], tracks_dict)
            if ha is None or hb is None:
                continue
            s = appearance_history_score(ha, hb, feats_curr[ci], feats_curr[cj], spread)
            gain = margin + APPEARANCE_HISTORY_COST_PER_UNIT * s
            if gain < 0 and s <= -APPEARANCE_HISTORY_MIN_SCORE:
                candidates.append((gain, i, j))
    return sorted(candidates)


def _appearance_scene(seed: int):
    """Tracks with three-frame intensity histories; some current pairs carry each other's look."""
    rng = np.random.default_rng(seed)
    n = 60
    looks = rng.uniform(50, 400, (n, 2))
    tracks, prev_nuclei, curr_nuclei = {}, [], []
    for k in range(n):
        members = []
        for t in range(4):
            nuc = _nucleus(k + 1, k + 1, t, (0.0, float(k), 0.0), 100)
            nuc.intensity_mean, nuc.intensity_std = looks[k] * (1 + rng.normal(0, 0.01, 2))
            nuc.intensity_background = 5.0
            members.append(nuc)
        tracks[k + 1] = members
        prev_nuclei.append(members[2])
        curr_nuclei.append(members[3])
    for a in range(0, n - 1, 4):  # these pairs' current looks are crossed
        for attr in ("intensity_mean", "intensity_std"):
            va, vb = getattr(curr_nuclei[a], attr), getattr(curr_nuclei[a + 1], attr)
            setattr(curr_nuclei[a], attr, vb)
            setattr(curr_nuclei[a + 1], attr, va)
    cost = np.where(rng.random((n, n)) < 0.15, rng.uniform(0.1, 0.9, (n, n)), 2.0)
    cost[np.arange(n), np.arange(n)] = rng.uniform(0.1, 0.5, n)
    for a in range(0, n - 1, 4):
        cost[a, a + 1] = cost[a + 1, a] = cost[a, a] + 0.02
    if seed % 2:
        tracks[prev_nuclei[5].track_id] = tracks[prev_nuclei[5].track_id][1:]  # a history too short
    return cost, prev_nuclei, curr_nuclei, tracks


def _recording_sorted(seen: list):
    def recording(values, **kwargs):
        if kwargs:  # the track-member sorts; only the candidate sort has no key
            return sorted(values, **kwargs)
        seen.append(list(values))
        return sorted(values)

    return recording


@pytest.mark.unit
def test_appearance_history_screen_keeps_every_candidate_the_pairwise_scan_finds(monkeypatch):
    for seed in range(8):
        cost, prev_nuclei, curr_nuclei, tracks = _appearance_scene(seed)
        want = _scan_appearance_candidates(cost, prev_nuclei, curr_nuclei, tracks)
        assert want, "the scene must produce candidates"
        seen: list[list] = []
        monkeypatch.setattr(cost_functions, "sorted", _recording_sorted(seen), raising=False)
        before = copy.deepcopy(tracks)
        swapped = cost_functions.swap_by_appearance_history(cost, prev_nuclei, curr_nuclei, lambda a, b: True, tracks)
        monkeypatch.undo()
        assert sorted(seen[0]) == want
        assert swapped > 0 and before != tracks


def _division_scene(seed: int):
    """Continuing tracks and newborns scattered over a large field (few within any gate)."""
    rng = np.random.default_rng(seed)
    n_prev = 300
    prev_points = rng.uniform(0, 2000, (n_prev, 3)) * [0.1, 1, 1]
    tracks: dict[int, list[Nucleus]] = {}
    prev_nuclei, curr_nuclei = [], []
    for k, p in enumerate(prev_points):
        parent = _nucleus(k + 1, k + 1, 0, p, 800)
        parent.volume_um3 = 800.0
        cont = _nucleus(k + 1, k + 1, 1, p + rng.normal(0, 3, 3) * [0.1, 1, 1], int(rng.integers(350, 800)))
        cont.volume_um3 = float(cont.area)
        tracks[k + 1] = [parent, cont]
        prev_nuclei.append(parent)
        curr_nuclei.append(cont)
    for m in range(40):  # newborns beside a random third of the parents, and a few alone
        anchor = prev_points[int(rng.integers(n_prev))] if m % 3 else rng.uniform(0, 2000, 3) * [0.1, 1, 1]
        nb = _nucleus(1000 + m, 1000 + m, 1, anchor + rng.normal(0, 8, 3) * [0.1, 1, 1], int(rng.integers(300, 500)))
        nb.volume_um3 = float(nb.area)
        tracks[1000 + m] = [nb]
        curr_nuclei.append(nb)
    return prev_nuclei, curr_nuclei, tracks


@pytest.mark.unit
def test_division_detector_finds_the_same_divisions_as_the_full_scan(caplog):
    """A DEBUG run scans every continuation for each newborn (the refusal log needs them)."""
    for seed in range(6):
        outcomes = []
        for level in (logging.DEBUG, logging.INFO):
            prev_nuclei, curr_nuclei, tracks = _division_scene(seed)
            with caplog.at_level(level, logger="bfs2.tracking.mitosis_detection"):
                rewired = mitosis_detection.detect_division_by_splitting(
                    prev_nuclei, curr_nuclei, tracks, {}, [5000], search_radius=30.0, z_scale=10.0
                )
            outcomes.append(
                (rewired, sorted((tid, [(n.label_id, n.timepoint) for n in v]) for tid, v in tracks.items()))
            )
        assert outcomes[0] == outcomes[1]


class _EveryPoint:
    """A ``cKDTree`` stand-in whose ball holds every point: the detector's old full scan."""

    def __init__(self, points):
        self.n = len(points)

    def query_ball_point(self, x, r):
        return list(range(self.n))


def _volume_division_scene(seed: int):
    """Condensed parents on long tracks, pairs of candidate daughters beside most of them."""
    rng = np.random.default_rng(seed)
    tracks: dict[int, list[Nucleus]] = {}
    history: dict[int, list[int]] = {}
    prev_nuclei, curr_nuclei = [], []
    for k in range(120):
        p = rng.uniform(0, 600, 3) * [0.1, 1, 1]
        condensed = k % 2 == 0
        track = [_nucleus(k + 1, k + 1, t, p, 1000) for t in range(4)]
        track.append(_nucleus(k + 1, k + 1, 4, p, 400 if condensed else 1000))
        tracks[k + 1], history[k + 1] = track, [n.timepoint for n in track]
        prev_nuclei.append(track[-1])
        for d in range(int(rng.integers(1, 4))):
            c = _nucleus(
                1000 + 10 * k + d, None, 5, p + rng.normal(0, 12, 3) * [0.1, 1, 1], int(rng.integers(380, 620))
            )
            curr_nuclei.append(c)
    rng.shuffle(curr_nuclei)
    for j, c in enumerate(curr_nuclei):
        c.track_id = 5000 + j
        tracks[c.track_id], history[c.track_id] = [c], [5]
    return prev_nuclei, curr_nuclei, tracks, history


@pytest.mark.unit
def test_volume_division_detector_finds_the_same_divisions_with_the_neighbour_index(monkeypatch):
    for seed in range(6):
        results = []
        for tree in (None, _EveryPoint):
            if tree is not None:
                monkeypatch.setattr(mitosis_detection, "cKDTree", tree)
            prev_nuclei, curr_nuclei, tracks, history = _volume_division_scene(seed)
            next_id = [10_000]
            count = mitosis_detection.detect_mitosis_by_volume(
                prev_nuclei, curr_nuclei, tracks, history, next_id, avg_diameter=20.0, z_scale=3.0
            )
            monkeypatch.undo()
            results.append(
                (
                    count,
                    [(n.label_id, n.track_id, n.parent_id) for n in curr_nuclei],
                    [n.children_ids for n in prev_nuclei],
                    sorted(tracks),
                )
            )
        assert results[0][0] > 3, "the scene must produce divisions"
        assert results[0] == results[1]


@pytest.mark.unit
def test_relink_chains_visit_the_same_chains_with_the_neighbour_index():
    rng = np.random.default_rng(7)
    points = rng.uniform(0, 400, (120, 3))
    prev = [_nucleus(k + 1, k + 1, 0, p, 500) for k, p in enumerate(points)]
    curr = [_nucleus(k + 1, k + 1, 1, p + rng.normal(0, 4, 3), 500) for k, p in enumerate(points)]
    prev_by_track = {n.track_id: n for n in prev}
    newborn = _nucleus(999, 999, 1, points[3] + 5, 500)

    def separation(a, b):
        d = np.asarray(a.centroid, float) - np.asarray(b.centroid, float)
        return float(np.sqrt(np.dot(d, d)))

    def link_cost(a, b):
        d = separation(a, b)
        return d / 60.0 if d < 60 else None

    tree = cKDTree(np.array([prev_by_track[n.track_id].centroid for n in curr]))

    def near(n, radius):
        return [curr[k] for k in sorted(tree.query_ball_point(np.asarray(n.centroid), radius * (1 + 1e-9) + 1e-9))]

    def chains(near_fn):
        return [
            tuple((h.label_id, nb.label_id) for h, nb in chain)
            for chain in mitosis_detection._relink_chains(
                newborn, curr, prev_by_track, link_cost, 60.0, 0.3, 3, separation, near_fn
            )
        ]

    full = chains(None)
    assert full and chains(near) == full
