"""Neighbour measurements must give the old all-pairs / per-pair results at O(N log N) cost.

The GPU neighbour code compared every centroid with every other (an n1 x n2 distance
matrix, 10**12 entries at a million objects) and built neighbour sets with one Python set
insertion per pair per offset. The replacements are checked here on NumPy against the
removed all-pairs code, kept verbatim below; the device comparison is in the GPU script.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("cp_measure")
pytest.importorskip("scipy")

import bfs2.features.cp_measure_gpu.multimask.measureobjectneighbors as mon  # noqa: E402
from bfs2.features.cp_measure_wrapper import remap_neighbor_label_ids  # noqa: E402


class _NoPool:
    def free_all_blocks(self):
        pass


def _numpy_as_cupy():
    shim = types.SimpleNamespace(**{name: getattr(np, name) for name in dir(np) if not name.startswith("__")})
    shim.get_default_memory_pool = _NoPool
    return shim


@pytest.fixture
def on_numpy(monkeypatch):
    monkeypatch.setattr(mon, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mon, "cp", _numpy_as_cupy(), raising=False)
    # On a box with a working GPU these would move arrays to and from the device.
    monkeypatch.setattr(mon, "to_gpu", np.asarray)
    monkeypatch.setattr(mon, "to_cpu", np.asarray)


def _all_pairs_reference(
    centroids1, centroids2, unique_labels1, unique_labels2, exclude_self, distance_method, distance
):
    """The removed _compute_closest_measurements_chunked, verbatim (cp -> np)."""
    cp = np
    nobjects1 = int(centroids1.shape[0])
    nobjects2 = int(centroids2.shape[0])
    dtype = centroids1.dtype
    ndim = int(centroids1.shape[1]) if centroids1.ndim == 2 else 1
    first_closest = cp.full(nobjects1, cp.inf, dtype=dtype)
    second_closest = cp.full(nobjects1, cp.inf, dtype=dtype)
    closest_idx = cp.full(nobjects1, -1, dtype=cp.int64)
    within_counts = cp.zeros(nobjects1, dtype=cp.int32) if distance_method == "within" else None
    if exclude_self:
        max_label_both = max(int(unique_labels1.max()), int(unique_labels2.max())) + 1
        label2_idx = cp.full(max_label_both, -1, dtype=cp.int64)
        label2_idx[unique_labels2.astype(cp.int64)] = cp.arange(nobjects2, dtype=cp.int64)
        self_col = label2_idx[unique_labels1.astype(cp.int64)]
        has_self = self_col >= 0
    else:
        self_col = cp.full(nobjects1, -1, dtype=cp.int64)
        has_self = cp.zeros(nobjects1, dtype=cp.bool_)
    row_idx = cp.arange(nobjects1, dtype=cp.int64)
    itemsize = np.dtype(dtype).itemsize
    bytes_per_pair = max((ndim + 3) * itemsize, itemsize)
    chunk_size = max(1, min(int(64 * 1024 * 1024 // max(nobjects1 * bytes_per_pair, 1)), 4096))
    for start in range(0, nobjects2, chunk_size):
        stop = min(start + chunk_size, nobjects2)
        chunk = centroids2[start:stop]
        diff = centroids1[:, cp.newaxis, :] - chunk[cp.newaxis, :, :]
        dists = cp.sqrt(cp.sum(diff * diff, axis=2))
        if cp.any(has_self):
            self_in_chunk = has_self & (self_col >= start) & (self_col < stop)
            if cp.any(self_in_chunk):
                dists[row_idx[self_in_chunk], self_col[self_in_chunk] - start] = cp.inf
        if within_counts is not None:
            within_counts += cp.sum(dists <= distance, axis=1).astype(cp.int32)
        local_first_idx = cp.argmin(dists, axis=1)
        local_first = dists[row_idx, local_first_idx]
        local_first_global = local_first_idx + start
        dists_second = dists.copy()
        dists_second[row_idx, local_first_idx] = cp.inf
        local_second = dists_second[row_idx, cp.argmin(dists_second, axis=1)]
        better_first = local_first < first_closest
        updated_first = cp.where(better_first, local_first, first_closest)
        updated_first_idx = cp.where(better_first, local_first_global, closest_idx)
        candidate_second_a = cp.where(better_first, first_closest, second_closest)
        candidate_second_b = cp.where(better_first, local_second, local_first)
        second_closest = cp.minimum(candidate_second_a, candidate_second_b)
        first_closest = updated_first
        closest_idx = updated_first_idx
    return first_closest, second_closest, closest_idx, within_counts


def _centroid_sets():
    rng = np.random.default_rng(2)
    scattered = rng.random((700, 3)) * [30, 400, 400]
    # A lattice: every object has several neighbours at exactly the same distance.
    grid = np.stack(np.meshgrid(np.arange(6), np.arange(9), np.arange(9), indexing="ij"), -1).reshape(-1, 3) * 4.0
    duplicated = np.concatenate([scattered[:300], scattered[:40]])  # coincident centroids
    return {"scattered": scattered, "lattice ties": grid, "coincident": duplicated}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(_centroid_sets()))
@pytest.mark.parametrize("exclude_self", [True, False])
@pytest.mark.parametrize(("method", "distance"), [("adjacent", 0), ("within", 4), ("within", 23)])
def test_kdtree_closest_equals_all_pairs(name, exclude_self, method, distance):
    """Test that distances, closest index (lowest on ties) and within-counts are bit-identical."""
    c = _centroid_sets()[name]
    labels = np.arange(1, len(c) + 1, dtype=np.int64) * 3
    c2 = c if exclude_self else c[::-1].copy()
    l2 = labels if exclude_self else labels[::-1].copy()
    want = _all_pairs_reference(c, c2, labels, l2, exclude_self, method, distance)
    got = mon._compute_closest_measurements_kdtree(c, c2, labels, l2, exclude_self, method, distance, xp=np)
    for part, g, w in zip(("first", "second", "closest_idx"), got[:3], want[:3], strict=True):
        assert g.dtype == w.dtype and np.array_equal(g, w), part
    if method == "within":
        assert got[3].dtype == want[3].dtype and np.array_equal(got[3], want[3])
    else:
        assert got[3] is None


@pytest.mark.unit
def test_kdtree_closest_handles_tiny_object_sets():
    """Test one and two objects (no second closest, or none at all once self is excluded)."""
    for n in (1, 2, 3):
        c = np.arange(n * 3, dtype=np.float64).reshape(n, 3)
        labels = np.arange(1, n + 1, dtype=np.int64)
        want = _all_pairs_reference(c, c, labels, labels, True, "within", 5)
        got = mon._compute_closest_measurements_kdtree(c, c, labels, labels, True, "within", 5, xp=np)
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g, w)


def _touching_labels(seed=0):
    rng = np.random.default_rng(seed)
    lab = np.zeros((10, 48, 48), dtype=np.int32)
    for k in range(1, 120):
        z, y, x = rng.integers(0, 10), rng.integers(0, 48), rng.integers(0, 48)
        lab[max(z - 1, 0) : z + 2, max(y - 3, 0) : y + 3, max(x - 3, 0) : x + 3] = k
    return lab


@pytest.mark.unit
def test_neighbour_sets_equal_the_cpu_pair_scan(on_numpy):
    """Test that adjacency neighbour ids and counts equal the per-pair CPU scan."""
    lab = _touching_labels()
    result = mon.measureobjectneighbors_gpu(lab, lab, distance_method="adjacent", distance=0, use_gpu=True)
    want = mon._compute_neighbor_labels_cpu(lab, lab)
    assert result["NeighborLabelIDs"] == want
    counts = [len(s.split(",")) if s else 0 for s in want]
    assert result["NumberOfNeighbors"].tolist() == counts
    assert result["NumberOfNeighbors"].dtype == np.int32


@pytest.mark.unit
def test_neighbor_sets_from_pairs_deduplicates_across_offsets():
    """Test that repeated pairs from several offsets count once and join in ascending order."""
    max_label = 10
    codes = [
        np.array([1 * max_label + 7, 1 * max_label + 3]),
        np.array([1 * max_label + 3, 4 * max_label + 0, 4 * max_label + 9]),
    ]
    label_to_idx = np.full(max_label, -1, dtype=np.int64)
    label_to_idx[[1, 4, 9]] = [0, 1, 2]
    count, text = mon._neighbor_sets_from_pairs(codes, max_label, label_to_idx, 3)
    assert count.tolist() == [2, 1, 0]
    assert text == ["3,7", "9", ""]


def _remap_reference(id_strings, inverse_map):
    """The removed wrapper loop, verbatim."""
    remapped = []
    for ids_str in id_strings:
        if ids_str:
            orig_ids = [str(int(inverse_map[int(x)])) for x in ids_str.split(",") if int(x) > 0]
            remapped.append(",".join(orig_ids))
        else:
            remapped.append("")
    return remapped


@pytest.mark.unit
def test_remap_neighbor_label_ids_equals_the_loop():
    """Test that the vectorised remap writes the same strings, zeros dropped, big ids kept."""
    inverse = np.array([0, 5, 2**31 + 7, 90, 4_000_000_000], dtype=np.int64)
    strings = ["1,2", "", "0", "3,0,4", "2", "0,0"]
    assert remap_neighbor_label_ids(strings, inverse) == _remap_reference(strings, inverse)
    assert remap_neighbor_label_ids(["", ""], inverse) == ["", ""]
