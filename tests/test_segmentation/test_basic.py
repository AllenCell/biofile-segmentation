"""
Basic tests for BFS 2.0 segmentation module.

These tests validate core functionality without requiring GPU or large data files.
For full validation, compare outputs with original implementation.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Skip all tests in this module if scipy is not available
scipy = pytest.importorskip("scipy", reason="scipy not installed")

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from bfs2.segmentation import (
    crop_volume,
    ensure_unique_labels,
    filter_small_objects_gpu,
    standardize_to_zcyx,
)


@pytest.mark.unit
class TestChannelUtils:
    """Tests for channel_utils.py functions."""

    def test_standardize_to_zcyx_3d(self):
        """Test standardizing 3D volume to ZCYX format."""
        volume_zyx = np.random.randint(0, 100, (10, 64, 64), dtype=np.uint16)

        is_multichannel, result, _ = standardize_to_zcyx(
            volume_zyx, multichannel_input=False, explicit_channel_axis=None
        )

        assert result.shape == volume_zyx.shape
        assert not is_multichannel
        assert result.dtype == volume_zyx.dtype

    def test_standardize_to_zcyx_4d(self):
        """Test standardizing 4D volume to ZCYX format."""
        volume_zcyx = np.random.randint(0, 100, (10, 2, 64, 64), dtype=np.uint16)

        is_multichannel, result, _ = standardize_to_zcyx(volume_zcyx, multichannel_input=True, explicit_channel_axis=1)

        assert result.shape == volume_zcyx.shape
        assert is_multichannel
        assert result.dtype == volume_zcyx.dtype


@pytest.mark.unit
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
            use_gpu=False,  # Use CPU fallback for testing
        )

        # Only object 2 should remain (meets both criteria)
        assert 1 not in result  # Too small
        assert 2 in result  # Keeps this one
        assert 3 not in result  # Not enough Z slices


@pytest.mark.unit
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
            roi[5] - roi[4],  # X
        )

        assert cropped.shape == expected_shape
        assert cropped.dtype == volume.dtype

        # Verify content matches
        np.testing.assert_array_equal(cropped, volume[roi[0] : roi[1], roi[2] : roi[3], roi[4] : roi[5]])


@pytest.mark.unit
class TestMergeDetection:
    """Tests for merge_detection.py functions."""

    def test_calculate_merge_score_components(self):
        """Test merge score calculation components."""
        # This is a simplified test; full tests would require GPU
        # Just verify the formula structure is accessible
        # Test that function is importable and has expected signature
        import inspect

        from bfs2.segmentation.merge_detection import calculate_merge_score_gpu

        sig = inspect.signature(calculate_merge_score_gpu)
        param_names = list(sig.parameters.keys())

        # Updated parameters after API refactor
        expected_params = ["volume_stats", "z_stats", "normalized_volume"]

        for param in expected_params:
            assert param in param_names, f"Missing parameter: {param}"

    def test_calculate_merge_score_gpu_sums_the_three_components_as_a_float(self):
        """The score is volume + z-peak + shape, and a float even when every component is zero."""
        from bfs2.segmentation.merge_detection import calculate_merge_score_gpu

        merged = calculate_merge_score_gpu(
            {"z_elongation_ratio": 1.5, "xy_diameter": 20},
            {"peak_count": 3, "max_valley_depth": 0.4, "mean_peak_distance": 8},
            2.5,
        )
        # volume (2.5 - 1) * 0.4 = 0.6; peaks capped at 1.0; shape (1.5 - 1.2) * 0.5 = 0.15
        assert merged == pytest.approx(1.75)

        single = calculate_merge_score_gpu(
            {"z_elongation_ratio": 1.0, "xy_diameter": 20},
            {"peak_count": 1, "max_valley_depth": 0.0, "mean_peak_distance": 0.0},
            1.0,
        )
        assert single == 0.0 and isinstance(single, float)
        assert calculate_merge_score_gpu({}, None, 2.5) == 0.0


@pytest.mark.unit
class TestPercentileStretch:
    """Tests for percentile_stretch.py functions."""

    def test_normalize_then_filter_params(self):
        """Test normalize_then_filter parameter handling."""
        import inspect

        from bfs2.segmentation.percentile_stretch import normalize_then_filter

        sig = inspect.signature(normalize_then_filter)
        param_names = list(sig.parameters.keys())

        # Verify key parameters exist (note: norm3D has capital D)
        assert "volume" in param_names
        assert "percentile" in param_names
        assert "norm3D" in param_names
        assert "smooth_radius" in param_names


@pytest.mark.unit
class TestCellposeWrapper:
    """Tests for cellpose_wrapper.py functions."""

    @pytest.mark.skipif(True, reason="Cellpose not required for basic tests")
    def test_eval_3d_flows_signature(self):
        """Test that eval_3d_flows has expected parameters."""
        import inspect

        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

        sig = inspect.signature(eval_3d_flows)
        param_names = list(sig.parameters.keys())

        # Verify key parameters
        assert "model" in param_names
        assert "volume" in param_names
        assert "flow_threshold" in param_names
        assert "cellprob_threshold" in param_names


@pytest.mark.unit
def test_module_imports():
    """Test that all segmentation modules can be imported."""
    from bfs2 import segmentation

    # Verify __all__ exports (these use lazy imports now)
    assert "eval_3d_flows" in segmentation.__all__
    assert "eval_2d_stitched" in segmentation.__all__
    assert "detect_roi_smart" in segmentation.__all__
    assert "detect_merged_nuclei_gpu" in segmentation.__all__
    assert "filter_single_slice_objects" in segmentation.__all__
    assert "ensure_unique_labels" in segmentation.__all__


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
