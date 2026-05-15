"""Tests for bfs2/preprocessing/crop.py module.

Tests the test cropping functionality for faster pipeline iteration.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


def _mock_roi_for_volume(volume):
    """Return a mock ROI that covers the central region of the volume."""
    if volume.ndim == 4:
        z, c, y, x = volume.shape
    else:
        z, y, x = volume.shape
    # Return ROI covering central 80% of volume
    return (
        int(z * 0.1), int(z * 0.9),  # z_min, z_max
        int(y * 0.1), int(y * 0.9),  # y_min, y_max
        int(x * 0.1), int(x * 0.9),  # x_min, x_max
    )


@pytest.mark.unit
def test_calculate_test_crop_coords_basic(synthetic_3d_volume):
    """Test basic crop coordinate calculation."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Mock detect_roi_gpu to return a predictable ROI
    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        # Test with XY-only crop (default)
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=50,
            crop_xy_only=True
        )

        # Verify return types
        assert len(crop_coords) == 6, "Should return (z_min, z_max, y_min, y_max, x_min, x_max)"
        assert len(orig_dims) == 3
        assert len(crop_dims) == 3

        # Verify original dimensions match input
        assert orig_dims == synthetic_3d_volume.shape

        # Verify crop is smaller than original
        assert crop_dims[1] < orig_dims[1], "Cropped Y should be smaller"
        assert crop_dims[2] < orig_dims[2], "Cropped X should be smaller"


@pytest.mark.unit
def test_calculate_test_crop_coords_xy_only(synthetic_3d_volume):
    """Test XY-only crop mode (keeps full Z-range)."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=20,
            crop_xy_only=True  # Keep full Z
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        # XY should be cropped
        assert (y_max - y_min) < orig_dims[1], "Y should be cropped"
        assert (x_max - x_min) < orig_dims[2], "X should be cropped"

        # Z-range should be kept (approximately full, within ROI)
        # Note: Z might be slightly smaller due to ROI detection
        assert (z_max - z_min) >= orig_dims[0] * 0.5, "Z should be mostly preserved in XY-only mode"


@pytest.mark.unit
def test_calculate_test_crop_coords_all_dims(synthetic_3d_volume):
    """Test all-dimensions crop mode."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=30,
            crop_xy_only=False  # Crop all dimensions
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        # All dimensions should be cropped
        assert (z_max - z_min) < orig_dims[0], "Z should be cropped"
        assert (y_max - y_min) < orig_dims[1], "Y should be cropped"
        assert (x_max - x_min) < orig_dims[2], "X should be cropped"

        # Should be roughly equal percentage (within reasonable margin)
        z_ratio = (z_max - z_min) / orig_dims[0]
        y_ratio = (y_max - y_min) / orig_dims[1]
        x_ratio = (x_max - x_min) / orig_dims[2]

        # All ratios should be similar (allowing for ROI effects)
        assert 0.1 < z_ratio < 0.6, "Z crop ratio should be reasonable"
        assert 0.1 < y_ratio < 0.6, "Y crop ratio should be reasonable"
        assert 0.1 < x_ratio < 0.6, "X crop ratio should be reasonable"


@pytest.mark.unit
def test_calculate_test_crop_coords_4d(synthetic_4d_volume):
    """Test crop with 4D volume (Z, C, Y, X)."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # For 4D, mock ROI uses first channel dims
    z, c, y, x = synthetic_4d_volume.shape
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_4d_volume,
            crop_percentage=25,
            crop_xy_only=True
        )

        # Should handle 4D volume (use first channel for ROI)
        assert len(crop_coords) == 6
        assert len(orig_dims) == 3  # Returns spatial dims only (Z, Y, X)


@pytest.mark.unit
def test_apply_crop_to_volume_3d(synthetic_3d_volume):
    """Test applying crop to 3D volume."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    # Define crop coordinates
    crop_coords = (2, 8, 20, 80, 20, 80)  # (z_min, z_max, y_min, y_max, x_min, x_max)

    # Apply crop
    cropped = apply_crop_to_volume(synthetic_3d_volume, crop_coords)

    # Verify shape
    expected_shape = (6, 60, 60)  # (8-2, 80-20, 80-20)
    assert cropped.shape == expected_shape

    # Verify data type preserved
    assert cropped.dtype == synthetic_3d_volume.dtype

    # Verify cropped data matches original
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
    np.testing.assert_array_equal(
        cropped,
        synthetic_3d_volume[z_min:z_max, y_min:y_max, x_min:x_max]
    )


@pytest.mark.unit
def test_apply_crop_to_volume_4d(synthetic_4d_volume):
    """Test applying crop to 4D volume (Z, C, Y, X)."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    crop_coords = (2, 8, 20, 80, 20, 80)
    cropped = apply_crop_to_volume(synthetic_4d_volume, crop_coords)

    # Should preserve channel dimension
    expected_shape = (6, 2, 60, 60)  # (Z, C, Y, X)
    assert cropped.shape == expected_shape
    assert cropped.dtype == synthetic_4d_volume.dtype


@pytest.mark.unit
def test_get_crop_suffix():
    """Test crop suffix generation."""
    from bfs2.preprocessing.crop import get_crop_suffix

    # Crop enabled
    params_enabled = {"crop_enabled": "True"}
    assert get_crop_suffix(params_enabled) == "_Crop"

    params_enabled_bool = {"crop_enabled": True}
    assert get_crop_suffix(params_enabled_bool) == "_Crop"

    # Crop disabled
    params_disabled = {"crop_enabled": "False"}
    assert get_crop_suffix(params_disabled) == ""

    params_disabled_bool = {"crop_enabled": False}
    assert get_crop_suffix(params_disabled_bool) == ""

    # Missing parameter (default False)
    params_missing = {}
    assert get_crop_suffix(params_missing) == ""


@pytest.mark.unit
def test_get_output_folder_name_with_crop():
    """Test output folder naming with crop suffix."""
    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

    # With crop enabled
    params_crop = {"crop_enabled": "True"}
    result = get_output_folder_name_with_crop("Raw_Denoised", params_crop)
    assert result == "Raw_Denoised_Crop"

    # Without crop
    params_no_crop = {"crop_enabled": "False"}
    result = get_output_folder_name_with_crop("Raw_Denoised", params_no_crop)
    assert result == "Raw_Denoised"

    # Different base names
    result = get_output_folder_name_with_crop("BlackRefSubtracted", params_crop)
    assert result == "BlackRefSubtracted_Crop"


def _create_test_volume_with_signal(shape=(20, 100, 100)):
    """Create a test volume with a bright central blob for ROI detection."""
    volume = np.random.randint(50, 150, shape, dtype=np.uint16)
    z_center, y_center, x_center = shape[0] // 2, shape[1] // 2, shape[2] // 2
    radius = min(shape) // 4
    for z in range(max(0, z_center - radius), min(shape[0], z_center + radius)):
        for y in range(max(0, y_center - radius), min(shape[1], y_center + radius)):
            for x in range(max(0, x_center - radius), min(shape[2], x_center + radius)):
                dist = ((z - z_center)**2 + (y - y_center)**2 + (x - x_center)**2) ** 0.5
                if dist < radius:
                    volume[z, y, x] = np.uint16(min(5000 + np.random.randint(0, 1000), 65535))
    return volume


@pytest.mark.unit
def test_crop_percentage_validation():
    """Test crop percentage validation (should be 10-50%)."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Create volume with signal for ROI detection
    volume = _create_test_volume_with_signal((20, 100, 100))
    mock_roi = _mock_roi_for_volume(volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        # Valid percentages should work
        for pct in [10, 20, 30, 40, 50]:
            crop_coords, _, _ = calculate_test_crop_coords(
                volume=volume,
                crop_percentage=pct,
                crop_xy_only=True
            )
            assert crop_coords is not None

        # Edge case: Very small percentage (should still work, just tiny output)
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=volume,
            crop_percentage=5,
            crop_xy_only=True
        )
        # Should produce very small crop
        assert crop_dims[1] < orig_dims[1] * 0.3  # More lenient threshold


@pytest.mark.unit
def test_crop_volume_reduction():
    """Test that crop reduces volume size as expected."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Create volume with signal for ROI detection
    volume = _create_test_volume_with_signal((20, 200, 200))
    mock_roi = _mock_roi_for_volume(volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        # 20% crop should reduce volume significantly
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=volume,
            crop_percentage=20,
            crop_xy_only=False  # Crop all dims for max reduction
        )

        # Calculate volume reduction
        orig_voxels = np.prod(orig_dims)
        crop_voxels = np.prod(crop_dims)
        reduction_ratio = crop_voxels / orig_voxels

        # Should be smaller than original (target is 20% of ROI, ROI might be <100% of volume)
        assert reduction_ratio < 0.5, f"Expected >50% reduction, got {(1-reduction_ratio)*100:.1f}%"


@pytest.mark.unit
def test_crop_coordinates_within_bounds():
    """Test that crop coordinates are always within volume bounds."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Create volume with signal for ROI detection
    volume = _create_test_volume_with_signal((20, 150, 150))
    mock_roi = _mock_roi_for_volume(volume)

    with patch('bfs2.segmentation.roi_detection.detect_roi_gpu', return_value=mock_roi):
        for crop_pct in [10, 25, 50]:
            for xy_only in [True, False]:
                crop_coords, orig_dims, _ = calculate_test_crop_coords(
                    volume=volume,
                    crop_percentage=crop_pct,
                    crop_xy_only=xy_only
                )

                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

                # All coordinates should be within bounds
                assert 0 <= z_min < z_max <= orig_dims[0], f"Z coords out of bounds: {z_min}, {z_max}"
                assert 0 <= y_min < y_max <= orig_dims[1], f"Y coords out of bounds: {y_min}, {y_max}"
                assert 0 <= x_min < x_max <= orig_dims[2], f"X coords out of bounds: {x_min}, {x_max}"
