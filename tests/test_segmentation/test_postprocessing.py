"""
Tests for postprocessing.py - mask post-processing utilities.

These tests validate fragment fixing, label uniqueness, and object filtering functions.
"""

import numpy as np
import pytest


@pytest.mark.unit
class TestEnsureUniqueLabels:
    """Tests for ensure_unique_labels function."""

    def test_none_input_returns_none(self):
        """Test that None input returns None."""
        from bfs2.segmentation.postprocessing import ensure_unique_labels

        result = ensure_unique_labels(None)
        assert result is None

    def test_empty_array_returns_empty(self):
        """Test that empty array returns empty array."""
        from bfs2.segmentation.postprocessing import ensure_unique_labels

        empty = np.array([], dtype=np.uint16)
        result = ensure_unique_labels(empty)
        assert result is not None
        assert result.size == 0

    def test_already_unique_labels_unchanged(self):
        """Test that masks with already unique labels are unchanged."""
        from bfs2.segmentation.postprocessing import ensure_unique_labels

        # Create mask with unique labels for each connected component
        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:5, 10:20, 10:20] = 1  # Object 1
        mask[2:5, 30:40, 30:40] = 2  # Object 2 (separate, different ID)

        result = ensure_unique_labels(mask)
        assert result is not None

        # Should have same number of unique labels
        assert np.unique(result[result > 0]).size == 2

    def test_reused_label_gets_relabeled(self):
        """Test that reused label IDs are corrected."""
        from bfs2.segmentation.postprocessing import ensure_unique_labels

        # Create mask with same label ID for disconnected objects
        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[0:3, 10:20, 10:20] = 1  # Object A with ID 1
        mask[7:10, 30:40, 30:40] = 1  # Object B with ID 1 (reused!)

        result = ensure_unique_labels(mask)
        assert result is not None

        # After correction, should have 2 unique labels (not 1)
        unique_labels = np.unique(result[result > 0])
        assert unique_labels.size == 2

    def test_returns_uint16(self):
        """Test that output is uint16 dtype."""
        from bfs2.segmentation.postprocessing import ensure_unique_labels

        mask = np.zeros((5, 20, 20), dtype=np.uint16)
        mask[1:4, 5:15, 5:15] = 1

        result = ensure_unique_labels(mask)
        assert result is not None
        assert result.dtype == np.uint16


@pytest.mark.unit
class TestFilterSmallObjects:
    """Tests for filter_small_objects_gpu function."""

    def test_filters_small_objects(self):
        """Test that objects below min_volume are removed."""
        from bfs2.segmentation.postprocessing import filter_small_objects_gpu

        # Create mask with one large and one small object
        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 10:40, 10:40] = 1  # Large object (~5400 voxels)
        mask[2:4, 45:48, 45:48] = 2  # Small object (~18 voxels)

        result = filter_small_objects_gpu(mask, min_volume=100)

        # Small object should be removed
        assert 2 not in result
        # Large object should remain
        assert 1 in result

    def test_keeps_large_objects(self):
        """Test that objects above min_volume are kept."""
        from bfs2.segmentation.postprocessing import filter_small_objects_gpu

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 10:40, 10:40] = 1  # Large object

        result = filter_small_objects_gpu(mask, min_volume=100)

        # Object should remain
        assert np.any(result == 1)

    def test_empty_mask_returns_empty(self):
        """Test that empty mask returns empty mask."""
        from bfs2.segmentation.postprocessing import filter_small_objects_gpu

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        result = filter_small_objects_gpu(mask, min_volume=100)

        assert np.all(result == 0)

    def test_min_z_slices_filtering(self):
        """Test that objects not spanning min_z_slices are removed."""
        from bfs2.segmentation.postprocessing import filter_small_objects_gpu

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 10:30, 10:30] = 1  # Spans 6 Z slices
        mask[5, 35:45, 35:45] = 2  # Only 1 Z slice

        result = filter_small_objects_gpu(mask, min_z_slices=2, min_volume=10)

        # Single-slice object should be removed
        assert 2 not in result
        # Multi-slice object should remain
        assert 1 in result


@pytest.mark.unit
class TestFilterSingleSliceObjects:
    """Tests for filter_single_slice_objects function."""

    def test_removes_single_slice_objects(self):
        """Test that objects appearing in only one Z slice are removed."""
        from bfs2.segmentation.postprocessing import filter_single_slice_objects

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 10:30, 10:30] = 1  # Multi-slice object (spans Z=2-7)
        mask[5, 35:45, 35:45] = 2  # Single-slice object (only Z=5)

        result = filter_single_slice_objects(mask)

        # Single-slice object should be removed
        assert 2 not in result
        # Multi-slice object should remain
        assert 1 in result

    def test_keeps_multi_slice_objects(self):
        """Test that objects spanning multiple Z slices are kept."""
        from bfs2.segmentation.postprocessing import filter_single_slice_objects

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 10:30, 10:30] = 1  # Spans 6 slices

        result = filter_single_slice_objects(mask)

        # Object should remain
        assert np.any(result == 1)

    def test_enable_filtering_false_returns_unchanged(self):
        """Test that enable_filtering=False returns original mask."""
        from bfs2.segmentation.postprocessing import filter_single_slice_objects

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[5, 10:30, 10:30] = 1  # Single-slice object

        result = filter_single_slice_objects(mask, enable_filtering=False)

        # Object should remain since filtering is disabled
        assert np.any(result == 1)


@pytest.mark.unit
class TestFixPlaneDisconnectedFragments:
    """Tests for fix_plane_disconnected_fragments function."""

    def test_function_exists_and_callable(self):
        """Test that fix_plane_disconnected_fragments is importable."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        assert callable(fix_plane_disconnected_fragments)

    def test_none_input_returns_none(self):
        """Test that None input returns (None, 0)."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        result, count = fix_plane_disconnected_fragments(None)
        assert result is None
        assert count == 0

    def test_empty_mask_returns_empty(self):
        """Test that empty mask returns (empty_mask, 0)."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        result, count = fix_plane_disconnected_fragments(mask)

        assert result is not None
        assert np.all(result == 0)
        assert count == 0

    def test_contiguous_object_unchanged(self):
        """Test that contiguous objects are not modified."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        # Create a single contiguous 3D object
        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 15:35, 15:35] = 1  # Solid cube

        result, count = fix_plane_disconnected_fragments(mask)

        # Object should still exist with same approximate volume
        original_volume = np.sum(mask > 0)
        result_volume = np.sum(result > 0)
        # Allow small variation due to algorithm, but should be similar
        assert result_volume >= original_volume * 0.9

    def test_returns_correct_dtype(self):
        """Test that output maintains correct dtype."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 15:35, 15:35] = 1

        result, count = fix_plane_disconnected_fragments(mask)

        assert result.dtype == np.uint16

    def test_returns_reassign_count(self):
        """Test that function returns reassign count."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 15:35, 15:35] = 1

        result, count = fix_plane_disconnected_fragments(mask)

        # Count should be an integer >= 0
        assert isinstance(count, int)
        assert count >= 0


@pytest.mark.unit
class TestFragmentFixingParameters:
    """Tests for fragment fixing parameter handling."""

    def test_max_fragment_pct_parameter(self):
        """Test that max_fragment_pct parameter is respected."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 15:35, 15:35] = 1

        # Should work with different max_fragment_pct values
        result_low, _ = fix_plane_disconnected_fragments(mask, fragment_max_pct=0.05)
        result_high, _ = fix_plane_disconnected_fragments(mask, fragment_max_pct=0.5)

        # Both should return valid masks
        assert result_low is not None
        assert result_high is not None

    def test_use_gpu_parameter(self):
        """Test that use_gpu parameter is accepted."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((10, 50, 50), dtype=np.uint16)
        mask[2:8, 15:35, 15:35] = 1

        # Should work with both GPU and CPU modes
        result_cpu, _ = fix_plane_disconnected_fragments(mask, use_gpu=False)
        # GPU mode may fall back to CPU if no GPU available
        result_gpu, _ = fix_plane_disconnected_fragments(mask, use_gpu=True)

        assert result_cpu is not None
        assert result_gpu is not None


@pytest.mark.unit
@pytest.mark.parametrize("gpu_outcome", ["ok", "fails"])
def test_filter_small_objects_gpu_frees_the_cupy_pool_after_the_gpu_pass(monkeypatch, gpu_outcome):
    """seg_memfix alloc: the pool is freed after the GPU pass returns (or fails), when none of its arrays
    is referenced."""
    import sys

    monkeypatch.setenv("BFS_SEG_MEMFIX", "alloc")

    import bfs2.segmentation.postprocessing as post
    from bfs2.utils import xp

    mask = np.zeros((6, 20, 20), dtype=np.uint16)
    mask[1:5, 2:12, 2:12] = 1
    mask[1, 15:17, 15:17] = 2
    events: list[str] = []

    def _gpu(masks, min_z_slices, min_volume):
        events.append("gpu")
        if gpu_outcome == "fails":
            raise RuntimeError("out of memory")
        return post._filter_small_objects_cpu_impl(masks, min_z_slices, min_volume)

    monkeypatch.setitem(sys.modules, "cupy", object())
    monkeypatch.setattr(post, "_filter_small_objects_gpu_impl", _gpu)
    monkeypatch.setattr(xp, "free_gpu_memory", lambda full=False: events.append(f"free(full={full})"))
    result = post.filter_small_objects_gpu(mask, min_z_slices=2, min_volume=10, use_gpu=True)
    assert events == ["gpu", "free(full=True)"]
    assert np.array_equal(result, post._filter_small_objects_cpu_impl(mask, 2, 10))


@pytest.mark.unit
def test_filter_small_objects_gpu_without_alloc_leaves_the_pool_to_the_gpu_pass(monkeypatch):
    """seg_memfix alloc off: no pool free after the GPU pass (the old in-pass free_all_blocks stays)."""
    import sys

    import bfs2.segmentation.postprocessing as post
    from bfs2.utils import xp

    mask = np.zeros((6, 20, 20), dtype=np.uint16)
    mask[1:5, 2:12, 2:12] = 1
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "cupy", object())
    monkeypatch.setattr(
        post, "_filter_small_objects_gpu_impl", lambda m, z, v: post._filter_small_objects_cpu_impl(m, z, v)
    )
    monkeypatch.setattr(xp, "free_gpu_memory", lambda full=False: events.append("free"))
    result = post.filter_small_objects_gpu(mask, min_z_slices=2, min_volume=10, use_gpu=True)
    assert events == []
    assert np.array_equal(result, post._filter_small_objects_cpu_impl(mask, 2, 10))


@pytest.mark.unit
def test_filter_small_objects_gpu_survives_a_failing_pool_free(monkeypatch):
    """seg_memfix alloc: a broken CUDA runtime at the pool free must not take away the CPU fallback."""
    import sys

    monkeypatch.setenv("BFS_SEG_MEMFIX", "alloc")

    import bfs2.segmentation.postprocessing as post
    from bfs2.utils import xp

    def _broken(full=False):
        raise RuntimeError("cudaErrorLaunchFailure")

    mask = np.zeros((6, 20, 20), dtype=np.uint16)
    mask[1:5, 2:12, 2:12] = 1
    monkeypatch.setitem(sys.modules, "cupy", object())
    monkeypatch.setattr(post, "_filter_small_objects_gpu_impl", lambda *a: (_ for _ in ()).throw(RuntimeError("oom")))
    monkeypatch.setattr(xp, "free_gpu_memory", _broken)
    result = post.filter_small_objects_gpu(mask, min_z_slices=2, min_volume=10, use_gpu=True)
    assert np.array_equal(result, post._filter_small_objects_cpu_impl(mask, 2, 10))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
