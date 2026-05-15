"""
Tests for 2D dataset processing across BFS pipeline stages.

Validates that 2D images (single Z-slice) are correctly promoted to (1, Y, X)
and flow through segmentation, postprocessing, and tracking without errors.
"""

import math

import numpy as np
import pytest


@pytest.mark.unit
class TestResizeVolume2D:
    """Tests for resize_volume with single Z-slice volumes."""

    def test_resize_volume_single_z_preserves_z(self):
        """2D volume (1,Y,X) should keep Z=1 after downsample."""
        from bfs2.segmentation.orchestrator import resize_volume

        vol = np.random.randint(0, 10000, (1, 64, 64), dtype=np.uint16)
        result = resize_volume(vol, factor=2)
        assert result.shape[0] == 1
        assert result.shape[1] == 32
        assert result.shape[2] == 32

    def test_resize_volume_single_z_factor_1_noop(self):
        """Factor 1 should return the same array."""
        from bfs2.segmentation.orchestrator import resize_volume

        vol = np.random.randint(0, 10000, (1, 64, 64), dtype=np.uint16)
        result = resize_volume(vol, factor=1)
        assert result is vol

    def test_resize_volume_single_z_odd_shape(self):
        """Odd Y,X dimensions should be padded correctly."""
        from bfs2.segmentation.orchestrator import resize_volume

        vol = np.random.randint(0, 10000, (1, 63, 65), dtype=np.uint16)
        result = resize_volume(vol, factor=2)
        assert result.shape[0] == 1
        assert result.shape[1] == math.ceil(63 / 2)  # 32
        assert result.shape[2] == math.ceil(65 / 2)  # 33 (padded to 66, then /2)

    def test_resize_volume_3d_still_works(self):
        """Regular 3D volumes should still downsample all axes."""
        from bfs2.segmentation.orchestrator import resize_volume

        vol = np.random.randint(0, 10000, (20, 64, 64), dtype=np.uint16)
        result = resize_volume(vol, factor=2)
        assert result.shape == (10, 32, 32)


@pytest.mark.unit
class TestFilterSmallObjects2D:
    """Tests for object filtering with 2D masks."""

    def test_filter_cpu_2d_mask(self):
        """CPU filtering should handle 2D masks without crashing."""
        from bfs2.segmentation.postprocessing import _filter_small_objects_cpu_impl

        mask = np.zeros((64, 64), dtype=np.uint16)
        mask[10:20, 10:20] = 1  # 100 pixels
        mask[30:35, 30:35] = 2  # 25 pixels

        result = _filter_small_objects_cpu_impl(mask, min_z_slices=1, min_volume=50)
        assert result.ndim == 2  # Should return 2D
        assert np.max(result) >= 1  # Object 1 kept (100 >= 50)

    def test_filter_cpu_2d_z_span_1_keeps_all(self):
        """With min_z_slices=1, all objects in 2D should pass z-span check."""
        from bfs2.segmentation.postprocessing import _filter_small_objects_cpu_impl

        mask = np.zeros((64, 64), dtype=np.uint16)
        mask[10:20, 10:20] = 1
        mask[30:40, 30:40] = 2

        result = _filter_small_objects_cpu_impl(mask, min_z_slices=1, min_volume=1)
        assert set(np.unique(result)) == {0, 1, 2}

    def test_filter_cpu_2d_empty_mask_preserves_ndim(self):
        """Empty 2D mask should return 2D (not promoted 3D)."""
        from bfs2.segmentation.postprocessing import _filter_small_objects_cpu_impl

        mask = np.zeros((64, 64), dtype=np.uint16)  # no objects
        result = _filter_small_objects_cpu_impl(mask, min_z_slices=1, min_volume=1)
        assert result.ndim == 2
        assert result.shape == (64, 64)

    def test_filter_single_z_3d_mask(self):
        """(1,Y,X) mask should work correctly."""
        from bfs2.segmentation.postprocessing import _filter_small_objects_cpu_impl

        mask = np.zeros((1, 64, 64), dtype=np.uint16)
        mask[0, 10:20, 10:20] = 1

        result = _filter_small_objects_cpu_impl(mask, min_z_slices=1, min_volume=1)
        assert result.shape == (1, 64, 64)
        assert np.max(result) == 1


@pytest.mark.unit
class TestFixFragments2D:
    """Tests for fix_plane_disconnected_fragments with 2D data."""

    def test_fix_fragments_2d_noop(self):
        """2D masks should return immediately with 0 reassigned."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((64, 64), dtype=np.uint16)
        mask[10:20, 10:20] = 1

        result, count = fix_plane_disconnected_fragments(mask, fragment_max_pct=0.1)
        assert count == 0
        np.testing.assert_array_equal(result, mask)

    def test_fix_fragments_single_z_noop(self):
        """(1,Y,X) masks should return immediately with 0 reassigned."""
        from bfs2.segmentation.postprocessing import fix_plane_disconnected_fragments

        mask = np.zeros((1, 64, 64), dtype=np.uint16)
        mask[0, 10:20, 10:20] = 1

        result, count = fix_plane_disconnected_fragments(mask, fragment_max_pct=0.1)
        assert count == 0
        np.testing.assert_array_equal(result, mask)


@pytest.mark.unit
class TestExtractNuclei2D:
    """Tests for extract_nuclei_from_mask with 2D masks."""

    def test_extract_nuclei_2d_mask(self):
        """2D mask should be promoted internally and return valid nuclei."""
        from bfs2.tracking.nucleus_tracker import extract_nuclei_from_mask

        mask = np.zeros((64, 64), dtype=np.uint16)
        mask[10:20, 10:20] = 1
        mask[30:40, 30:40] = 2

        nuclei = extract_nuclei_from_mask(mask, timepoint=0)
        assert len(nuclei) == 2
        # Centroids should have z=0.0 for 2D
        for n in nuclei:
            assert n.centroid[0] == 0.0  # z coordinate

    def test_extract_nuclei_single_z_mask(self):
        """(1,Y,X) mask should work like 3D."""
        from bfs2.tracking.nucleus_tracker import extract_nuclei_from_mask

        mask = np.zeros((1, 64, 64), dtype=np.uint16)
        mask[0, 10:20, 10:20] = 1

        nuclei = extract_nuclei_from_mask(mask, timepoint=0)
        assert len(nuclei) == 1
        assert nuclei[0].centroid[0] == 0.0

    def test_extract_nuclei_empty_2d(self):
        """Empty 2D mask should return empty list."""
        from bfs2.tracking.nucleus_tracker import extract_nuclei_from_mask

        mask = np.zeros((64, 64), dtype=np.uint16)
        nuclei = extract_nuclei_from_mask(mask, timepoint=0)
        assert len(nuclei) == 0


@pytest.mark.unit
class TestUncropUpsampleMasks2D:
    """Tests for uncrop_and_upsample_masks with Z=1 data."""

    def test_uncrop_z1_no_roi(self):
        """Z=1 masks with no ROI should just upsample Y,X."""
        from bfs2.segmentation.orchestrator import uncrop_and_upsample_masks

        masks = np.zeros((1, 32, 32), dtype=np.uint16)
        masks[0, 5:15, 5:15] = 1

        result = uncrop_and_upsample_masks(masks, original_shape=(1, 64, 64), downsample=2, roi=None)
        assert result.shape == (1, 64, 64)
        assert np.max(result) == 1

    def test_uncrop_z1_no_downsample(self):
        """Z=1 masks with downsample=1 should be returned as-is."""
        from bfs2.segmentation.orchestrator import uncrop_and_upsample_masks

        masks = np.zeros((1, 64, 64), dtype=np.uint16)
        masks[0, 10:20, 10:20] = 1

        result = uncrop_and_upsample_masks(masks, original_shape=(1, 64, 64), downsample=1, roi=None)
        assert result.shape == (1, 64, 64)
        np.testing.assert_array_equal(result, masks)


@pytest.mark.unit
class TestVolumeLoading2D:
    """Tests for 2D volume promotion in segmentation orchestrator."""

    def test_squeeze_2d_promotes_to_3d(self):
        """A squeezed 2D array should become (1, Y, X)."""
        vol = np.random.randint(0, 10000, (512, 512), dtype=np.uint16)
        squeezed = np.squeeze(vol)
        assert squeezed.ndim == 2

        # Simulate the promotion logic
        if squeezed.ndim == 2:
            promoted = squeezed[np.newaxis, :, :]
        else:
            promoted = squeezed

        assert promoted.ndim == 3
        assert promoted.shape == (1, 512, 512)

    def test_squeeze_3d_unchanged(self):
        """A normal 3D volume should remain 3D after squeeze."""
        vol = np.random.randint(0, 10000, (20, 512, 512), dtype=np.uint16)
        squeezed = np.squeeze(vol)
        assert squeezed.ndim == 3
        assert squeezed.shape == (20, 512, 512)

    def test_squeeze_singleton_tc_becomes_3d(self):
        """A (1,1,Z,Y,X) volume should squeeze to (Z,Y,X)."""
        vol = np.random.randint(0, 10000, (1, 1, 20, 64, 64), dtype=np.uint16)
        squeezed = np.squeeze(vol)
        assert squeezed.ndim == 3
        assert squeezed.shape == (20, 64, 64)

    def test_squeeze_singleton_everything_becomes_2d(self):
        """A (1,1,1,Y,X) volume should squeeze to (Y,X) then promote."""
        vol = np.random.randint(0, 10000, (1, 1, 1, 64, 64), dtype=np.uint16)
        squeezed = np.squeeze(vol)
        assert squeezed.ndim == 2

        if squeezed.ndim == 2:
            promoted = squeezed[np.newaxis, :, :]
        else:
            promoted = squeezed

        assert promoted.shape == (1, 64, 64)
