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
