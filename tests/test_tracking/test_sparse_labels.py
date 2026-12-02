"""The tracker's sparse masks give every quantity the dense masks gave, as the same values."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking import iou_matching, mitosis_detection
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker
from bfs2.tracking.sparse_labels import SparseLabels, as_sparse, overlap_pairs


def _mask(seed: int, shape=(5, 40, 36), n: int = 12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    mask = np.zeros(shape, np.uint16)
    for i, c in enumerate(rng.uniform([0, 0, 0], shape, size=(n, 3))):
        r = rng.uniform(2, 6)
        mask[(zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < r * r] = 3 * i + 1
    return mask


@pytest.mark.unit
def test_sparse_labels_round_trip_areas_and_max_match_the_dense_mask():
    mask = _mask(0)
    sp = SparseLabels.from_dense(mask)
    assert sp.idx.dtype == np.int32 and sp.labels.dtype == np.uint16
    np.testing.assert_array_equal(sp.labels, mask[mask > 0])
    np.testing.assert_array_equal(sp.dense(), mask)
    np.testing.assert_array_equal(sp.areas(), np.bincount(mask.ravel()))
    assert sp.max() == int(mask.max()) and sp.shape == mask.shape and sp.size == mask.size
    lut = np.arange(sp.max() + 1, dtype=np.uint32) * 7
    out = sp.dense(lut)
    assert out.dtype == np.uint32
    np.testing.assert_array_equal(out, lut[mask])
    assert as_sparse(sp) is sp


@pytest.mark.unit
def test_an_empty_sparse_volume_behaves_like_an_all_zero_mask():
    sp = SparseLabels.from_dense(np.zeros((3, 4), np.uint16))
    assert sp.max() == 0
    np.testing.assert_array_equal(sp.areas(), [12])
    np.testing.assert_array_equal(sp.dense(), np.zeros((3, 4), np.uint16))
    p, c = overlap_pairs(sp.idx, sp.labels, sp.idx, sp.labels, np)
    assert p.size == 0 and c.size == 0


@pytest.mark.unit
def test_overlap_pairs_are_the_dense_masks_co_occurring_labels():
    prev, curr = _mask(1), _mask(2)
    both = (prev > 0) & (curr > 0)
    a, b = as_sparse(prev), as_sparse(curr)
    p, c = overlap_pairs(a.idx, a.labels, b.idx, b.labels, np)
    got = sorted(zip(p.tolist(), c.tolist(), strict=True))
    assert got == sorted(zip(prev[both].tolist(), curr[both].tolist(), strict=True))
    assert len(got) > 0


@pytest.mark.unit
def test_intersection_counts_and_areas_from_sparse_masks_equal_the_dense_ones():
    prev, curr = _mask(3), _mask(4)
    dense = iou_matching.compute_intersection_counts_sparse_cpu(prev, curr)
    sparse = iou_matching.compute_intersection_counts_sparse_cpu(as_sparse(prev), as_sparse(curr))
    for x, y in zip(dense, sparse, strict=True):
        np.testing.assert_array_equal(x, y)
        assert x.dtype == y.dtype
    np.testing.assert_array_equal(iou_matching.compute_areas_gpu(as_sparse(prev)), np.bincount(prev.ravel()))


def _nuc(label: int, t: int, touches_border: bool = True) -> Nucleus:
    n = Nucleus(label, None, t, (0.0, 0.0, 0.0), 1)
    n.touches_border = touches_border
    return n


@pytest.mark.unit
def test_daughter_entering_the_field_is_judged_the_same_on_sparse_masks():
    rng = np.random.default_rng(5)
    checked = 0
    for seed in range(12):
        prev, curr = _mask(10 + seed), _mask(30 + seed)
        curr[:, 0, : 3 + seed] = 40  # a daughter on the y border
        curr[:, 5:9, -1] = 41  # and one on the x border
        for d in (40, 41, *np.unique(curr[curr > 0]).tolist()[:4]):
            for mother in np.unique(prev[prev > 0]).tolist()[:3] + [int(rng.integers(1, 30))]:
                args = (_nuc(mother, 0), _nuc(int(d), 1))
                dense = mitosis_detection.daughter_enters_field(*args, prev, curr)
                assert mitosis_detection.daughter_enters_field(*args, as_sparse(prev), as_sparse(curr)) is dense
                checked += dense
    assert checked > 0


@pytest.mark.unit
def test_footprint_correlations_from_sparse_values_equal_the_dense_computation():
    rng = np.random.default_rng(6)
    mask = _mask(7)
    a, b = rng.integers(0, 4000, size=(2, *mask.shape)).astype(np.uint16)
    sp = as_sparse(mask)
    got = mitosis_detection.footprint_correlations_from_values(sp, a.ravel()[sp.idx], b.ravel()[sp.idx])
    assert got == mitosis_detection.footprint_correlations(mask, a, b)
    assert got


@pytest.mark.unit
def test_the_window_holds_sparse_masks_and_writes_the_same_tracked_mask(monkeypatch):
    from bfs2.tracking import nucleus_tracker

    monkeypatch.setattr(nucleus_tracker, "USE_GPU", False)
    mask = _mask(8)
    tracker = NucleusTracker(search_radius=20.0)
    nuclei = nucleus_tracker.extract_nuclei_from_mask(mask, 0)
    tracker.add_timepoint(0, nuclei, mask)
    tracker.track_timepoint(0)
    held = tracker.timepoint_masks[0]
    assert isinstance(held, SparseLabels)
    np.testing.assert_array_equal(tracker.build_tracked_mask(0, held), tracker.build_tracked_mask(0, mask))
