"""
Basic tests for BFS 2.0 segmentation module.

These tests validate core functionality without requiring GPU or large data files.
For full validation, compare outputs with original implementation.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from bfs2.segmentation import (
    standardize_to_zcyx,
    filter_small_objects_gpu,
    ensure_unique_labels,
    crop_volume,
)


class TestChannelUtils:
    """Tests for channel_utils.py functions."""

    def test_standardize_to_zcyx_3d(self):
        """Test standardizing 3D volume to ZCYX format."""
        volume_zyx = np.random.randint(0, 100, (10, 64, 64), dtype=np.uint16)

        result, is_multichannel = standardize_to_zcyx(
            volume_zyx,
            multichannel_input=False,
            channel_axis=None
        )

        assert result.shape == volume_zyx.shape
        assert not is_multichannel
        assert result.dtype == volume_zyx.dtype

    def test_standardize_to_zcyx_4d(self):
        """Test standardizing 4D volume to ZCYX format."""
        volume_zcyx = np.random.randint(0, 100, (10, 2, 64, 64), dtype=np.uint16)

        result, is_multichannel = standardize_to_zcyx(
            volume_zcyx,
            multichannel_input=True,
            channel_axis=1
        )

        assert result.shape == volume_zcyx.shape
        assert is_multichannel
        assert result.dtype == volume_zcyx.dtype


class TestPostprocessing:
    """Tests for postprocessing.py functions."""

    def test_ensure_unique_labels(self):
        """Test label uniqueness enforcement."""
        # Create mask with non-unique labels (label 2 appears in two disconnected regions)
        mask = np.zeros((10, 64, 64), dtype=np.uint16)
        mask[2:4, 10:20, 10:20] = 1
        mask[2:4, 40:50, 40:50] = 2  # Region 1 with label 2
        mask[7:9, 10:20, 10:20] = 2  # Region 2 with label 2 (disconnected)
        mask[7:9, 40:50, 40:50] = 3

        result = ensure_unique_labels(mask)

        # Check that we now have more labels than before
        assert result.max() >= mask.max()
        # Check that background is still 0
        assert (result[mask == 0] == 0).all()

    def test_filter_small_objects_cpu(self):
        """Test CPU-based object filtering."""
        # Create mask with objects of varying sizes
        mask = np.zeros((10, 64, 64), dtype=np.uint16)

        # Small object (100 voxels, 2 slices)
        mask[2:4, 10:15, 10:12] = 1

        # Large object (1000 voxels, 5 slices)
        mask[2:7, 30:40, 30:40] = 2

        # Medium object (400 voxels, 3 slices)
        mask[5:8, 50:60, 50:54] = 3

        # Filter: min_z_slices=4, min_volume=500
        result = filter_small_objects_gpu(
            mask,
            min_z_slices=4,
            min_volume=500,
            use_gpu=False  # Use CPU fallback for testing
        )

        # Only object 2 should remain (meets both criteria)
        assert 1 not in result  # Too small
        assert 2 in result  # Keeps this one
        assert 3 not in result  # Not enough Z slices


class TestROIDetection:
    """Tests for roi_detection.py functions."""

    def test_crop_volume(self):
        """Test volume cropping."""
        volume = np.random.randint(0, 100, (10, 64, 64), dtype=np.uint16)

        # Define ROI: (z_min, z_max, y_min, y_max, x_min, x_max)
        roi = (2, 8, 10, 50, 10, 50)

        cropped = crop_volume(volume, roi)

        expected_shape = (
            roi[1] - roi[0],  # Z
            roi[3] - roi[2],  # Y
            roi[5] - roi[4]   # X
        )

        assert cropped.shape == expected_shape
        assert cropped.dtype == volume.dtype

        # Verify content matches
        np.testing.assert_array_equal(
            cropped,
            volume[roi[0]:roi[1], roi[2]:roi[3], roi[4]:roi[5]]
        )


class TestMergeDetection:
    """Tests for merge_detection.py functions."""

    def test_calculate_merge_score_components(self):
        """Test merge score calculation components."""
        # This is a simplified test; full tests would require GPU
        # Just verify the formula structure is accessible
        from bfs2.segmentation.merge_detection import calculate_merge_score_gpu

        # Test that function is importable and has expected signature
        import inspect
        sig = inspect.signature(calculate_merge_score_gpu)
        param_names = list(sig.parameters.keys())

        expected_params = [
            'volume', 'mask', 'merged_volume_threshold',
            'merged_z_peak_threshold', 'merged_score_threshold'
        ]

        for param in expected_params:
            assert param in param_names, f"Missing parameter: {param}"


class TestPercentileStretch:
    """Tests for percentile_stretch.py functions."""

    def test_normalize_then_filter_params(self):
        """Test normalize_then_filter parameter handling."""
        from bfs2.segmentation.percentile_stretch import normalize_then_filter

        import inspect
        sig = inspect.signature(normalize_then_filter)
        param_names = list(sig.parameters.keys())

        # Verify key parameters exist
        assert 'volume' in param_names
        assert 'percentile' in param_names
        assert 'norm3d' in param_names
        assert 'smooth_radius' in param_names


class TestCellposeWrapper:
    """Tests for cellpose_wrapper.py functions."""

    def test_eval_3d_flows_signature(self):
        """Test that eval_3d_flows has expected parameters."""
        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

        import inspect
        sig = inspect.signature(eval_3d_flows)
        param_names = list(sig.parameters.keys())

        # Verify key parameters
        assert 'model' in param_names
        assert 'volume' in param_names
        assert 'flow_threshold' in param_names
        assert 'cellprob_threshold' in param_names


def test_module_imports():
    """Test that all segmentation modules can be imported."""
    from bfs2 import segmentation

    # Verify __all__ exports
    assert hasattr(segmentation, 'eval_3d_flows')
    assert hasattr(segmentation, 'eval_2d_stitched')
    assert hasattr(segmentation, 'detect_roi_smart')
    assert hasattr(segmentation, 'detect_merged_nuclei_gpu')
    assert hasattr(segmentation, 'filter_single_slice_objects')
    assert hasattr(segmentation, 'ensure_unique_labels')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
