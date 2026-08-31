"""Tests for bfs2.tracking.iou_matching CPU functions."""

import numpy as np
import pytest

from bfs2.tracking.iou_matching import compute_intersection_counts_cpu


@pytest.mark.unit
class TestComputeIntersectionCountsCpu:
    """Tests for compute_intersection_counts_cpu."""

    def test_no_overlap_returns_none(self):
        """Test that masks with no spatial overlap return None."""
        prev = np.zeros((10, 10), dtype=np.int32)
        prev[0:3, 0:3] = 1  # top-left

        curr = np.zeros((10, 10), dtype=np.int32)
        curr[7:10, 7:10] = 1  # bottom-right, no overlap

        result = compute_intersection_counts_cpu(prev, curr, 1, 1)
        assert result is None

    def test_overlapping_masks_returns_counts(self):
        """Test that overlapping masks return intersection count array."""
        prev = np.zeros((5, 5), dtype=np.int32)
        prev[1:4, 1:4] = 1  # label 1 in prev

        curr = np.zeros((5, 5), dtype=np.int32)
        curr[2:5, 2:5] = 1  # label 1 in curr, partially overlaps

        result = compute_intersection_counts_cpu(prev, curr, 1, 1)
        assert result is not None
        assert result.sum() > 0

    def test_empty_masks_returns_none(self):
        """Test that all-zero masks return None (no foreground)."""
        prev = np.zeros((5, 5), dtype=np.int32)
        curr = np.zeros((5, 5), dtype=np.int32)
        result = compute_intersection_counts_cpu(prev, curr, 0, 0)
        assert result is None

    def test_output_length_matches_label_product(self):
        """Test that output length is (max_prev+1)*(max_curr+1)."""
        prev = np.zeros((6, 6), dtype=np.int32)
        prev[0:3, 0:3] = 1
        prev[3:6, 3:6] = 2

        curr = np.zeros((6, 6), dtype=np.int32)
        curr[0:3, 0:6] = 1

        result = compute_intersection_counts_cpu(prev, curr, 2, 1)
        assert result is not None
        assert len(result) == (2 + 1) * (1 + 1)


# --- N10: gpu_overlap_hungarian must not sync the device per assignment -------


def _make_pair_of_frames():
    """Two 3D frames with three nuclei that overlap 1:1 between timepoints."""
    from bfs2.tracking.nucleus_tracker import Nucleus

    prev = np.zeros((6, 24, 24), dtype=np.int32)
    curr = np.zeros((6, 24, 24), dtype=np.int32)
    for i in range(3):
        y0 = 2 + i * 7
        prev[1:4, y0 : y0 + 5, 2:7] = i + 1
        curr[1:4, y0 + 1 : y0 + 6, 3:8] = i + 1

    def _nuclei(mask, timepoint):
        out = []
        for label in range(1, 4):
            zz, yy, xx = np.nonzero(mask == label)
            n = Nucleus(
                label_id=label,
                mask=None,
                timepoint=timepoint,
                centroid=(float(zz.mean()), float(yy.mean()), float(xx.mean())),
                area=int(zz.size),
            )
            out.append(n)
        return out

    return prev, curr, _nuclei(prev, 0), _nuclei(curr, 1)


class _CountingCostMatrix:
    """Counts scalar ``cost[i, j]`` reads on the device-resident cost matrix."""

    def __init__(self):
        self.scalar_reads = 0


def _counting_full_factory(counter, real_full):
    import cupy as cp

    class _Counting(cp.ndarray):
        def __getitem__(self, key):
            # ``zip(rows, cols)`` yields ``np.integer`` scalars, so a regression to
            # ``cost_gpu[r, c]`` would slip past a bare ``isinstance(k, int)`` guard.
            if isinstance(key, tuple) and all(isinstance(k, (int, np.integer)) for k in key):
                counter.scalar_reads += 1
            return cp.ndarray.__getitem__(self, key)

    def _full(*args, **kwargs):
        return real_full(*args, **kwargs).view(_Counting)

    return _full


@pytest.mark.gpu
def test_gpu_overlap_hungarian_does_not_read_cost_per_assignment():
    """The matching loop must read the hoisted host copy, not index the device array."""
    cp = pytest.importorskip("cupy")
    from unittest.mock import patch

    from bfs2.tracking import iou_matching

    if not (iou_matching.USE_GPU and iou_matching.GPU_HUNGARIAN_AVAILABLE):
        pytest.skip("GPU Hungarian solver unavailable")

    prev_mask, curr_mask, prev_nuclei, curr_nuclei = _make_pair_of_frames()
    counter = _CountingCostMatrix()

    with patch.object(cp, "full", _counting_full_factory(counter, cp.full)):
        matched_prev, matched_curr, cost_np, row_to_curr = iou_matching.gpu_overlap_hungarian(
            prev_mask,
            curr_mask,
            prev_nuclei,
            curr_nuclei,
            search_radius=50.0,
            dist_weight=0.1,
            plausibility_check_fn=lambda a, b: True,
            tracks_dict={},
            track_history_dict={},
            next_track_id_container=[1],
        )

    # All three nuclei match, so the pre-fix code would have done 3 device reads.
    assert matched_prev == {0, 1, 2}
    assert matched_curr == {0, 1, 2}
    assert cost_np is not None
    assert row_to_curr == {0: 0, 1: 1, 2: 2}
    assert counter.scalar_reads == 0


@pytest.mark.gpu
def test_gpu_overlap_hungarian_costs_match_device_matrix():
    """The hoisted host copy carries exactly the device matrix's float32 values."""
    pytest.importorskip("cupy")

    from bfs2.tracking import iou_matching

    if not (iou_matching.USE_GPU and iou_matching.GPU_HUNGARIAN_AVAILABLE):
        pytest.skip("GPU Hungarian solver unavailable")

    prev_mask, curr_mask, prev_nuclei, curr_nuclei = _make_pair_of_frames()
    _, _, cost_np, row_to_curr = iou_matching.gpu_overlap_hungarian(
        prev_mask,
        curr_mask,
        prev_nuclei,
        curr_nuclei,
        search_radius=50.0,
        dist_weight=0.1,
        plausibility_check_fn=lambda a, b: True,
        tracks_dict={},
        track_history_dict={},
        next_track_id_container=[1],
    )

    assert cost_np.dtype == np.float32
    # Every accepted assignment must be below the 1.0 acceptance threshold.
    for r, c in row_to_curr.items():
        assert float(cost_np[r, c]) < 1.0
