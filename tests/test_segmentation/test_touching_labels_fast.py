"""The candidate-only touching test must agree with a full face scan.

The volume filter used to compare every voxel with its neighbour on all three
axes on the CPU, 7.8 s of a 16 s merge on one 702x970x1014 lattice frame, to
classify a handful of small labels. It now reads only those labels' voxels and
their six face-neighbours.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.fragment_merge import _apply_post_merge_volume_filter, _touching_labels


def _full_scan(masks):
    touching = set()
    for axis in range(masks.ndim):
        lo = np.swapaxes(masks, 0, axis)[:-1]
        hi = np.swapaxes(masks, 0, axis)[1:]
        both = (lo != hi) & (lo != 0) & (hi != 0)
        touching.update(np.unique(lo[both]).tolist())
        touching.update(np.unique(hi[both]).tolist())
    touching.discard(0)
    return touching


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(6))
def test_candidate_touching_matches_a_full_scan(seed):
    rng = np.random.default_rng(seed)
    masks = np.zeros((12, 14, 16), dtype=np.uint16)
    for label in range(1, 25):
        z, y, x = rng.integers(0, 12), rng.integers(0, 14), rng.integers(0, 16)
        dz, dy, dx = rng.integers(1, 4, size=3)
        masks[z : z + dz, y : y + dy, x : x + dx] = label  # boxes overlap, touch, or hit the border
    present = np.unique(masks)
    candidates = present[present > 0]

    assert _touching_labels(masks, candidates) == _full_scan(masks) & set(candidates.tolist())


@pytest.mark.unit
def test_labels_touching_only_the_volume_border_are_not_attached():
    masks = np.zeros((4, 4, 4), dtype=np.uint16)
    masks[0, 0, 0] = 1  # corner, no neighbouring label
    masks[3, 3, 2:4] = 2

    assert _touching_labels(masks, np.array([1, 2])) == set()


@pytest.mark.unit
def test_no_candidates_means_nothing_to_test():
    assert _touching_labels(np.ones((2, 2, 2), dtype=np.uint16), np.array([], dtype=np.int64)) == set()


@pytest.mark.unit
def test_volume_filter_keeps_the_input_dtype():
    masks = np.zeros((6, 12, 12), dtype=np.uint32)
    masks[2:5, 2:6, 2:6] = 70000
    masks[2:5, 9:11, 9:11] = 3

    out, removed = _apply_post_merge_volume_filter(masks, min_volume_abs=20, min_volume_rel=0.0)

    assert out.dtype == np.uint32
    assert {int(x) for x in np.unique(out) if x} == {70000}
    assert [r["a"] for r in removed] == [3]
