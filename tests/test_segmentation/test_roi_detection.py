"""
Basic validation tests for ROI detection module.

These tests demonstrate the validation approach for ensuring refactored code
produces identical results to the original implementation.
"""

import numpy as np
import pytest


@pytest.mark.unit
def test_calculate_optimal_threshold_basic():
    """Test threshold calculation returns valid values for different methods."""
    from bfs2.segmentation.roi_detection import calculate_optimal_threshold

    # Create synthetic volume with known intensity range
    rng = np.random.default_rng(42)
    volume = rng.integers(100, 10000, size=(50, 512, 512), dtype=np.uint16)

    # Test "otsu" method returns a valid threshold
    threshold_otsu = calculate_optimal_threshold(volume, method="otsu")
    assert threshold_otsu is not None, "Otsu method should return a threshold"
    assert 100 <= threshold_otsu <= 10000, f"Otsu threshold {threshold_otsu} should be within data range"

    # Test "percentile" method returns expected percentile value
    threshold_p95 = calculate_optimal_threshold(volume, method="percentile", roi_percentile_value=95)
    assert threshold_p95 is not None, "Percentile method should return a threshold"
    expected_p95 = np.percentile(volume, 95)
    assert abs(threshold_p95 - expected_p95) < 1, f"95th percentile {threshold_p95} should match numpy {expected_p95}"

    # Test "robust" method returns a valid threshold
    threshold_robust = calculate_optimal_threshold(volume, method="robust")
    assert threshold_robust is not None, "Robust method should return a threshold"
    assert 100 <= threshold_robust <= 10000, f"Robust threshold {threshold_robust} should be within data range"


@pytest.mark.unit
def test_roi_detection_returns_valid_bounds():
    """Test that ROI detection returns valid coordinates."""
    from bfs2.segmentation.roi_detection import detect_roi_connected_components

    # Create synthetic volume with foreground region
    volume = np.zeros((50, 512, 512), dtype=np.uint16)
    volume[10:40, 100:400, 100:400] = 5000  # Foreground region

    roi = detect_roi_connected_components(
        volume,
        method="percentile",
        roi_percentile_value=50,  # Low threshold to ensure detection
        padding=(2, 5, 5)
    )

    assert roi is not None, "ROI should be detected"

    z_min, z_max, y_min, y_max, x_min, x_max = roi

    # Check bounds are valid
    assert 0 <= z_min < z_max <= volume.shape[0]
    assert 0 <= y_min < y_max <= volume.shape[1]
    assert 0 <= x_min < x_max <= volume.shape[2]

    # Check ROI encompasses the foreground region (with padding)
    assert z_min <= 10, "ROI should include foreground start Z"
    assert z_max >= 40, "ROI should include foreground end Z"
    assert y_min <= 100, "ROI should include foreground start Y"
    assert y_max >= 400, "ROI should include foreground end Y"


@pytest.mark.unit
def test_multi_roi_detection_returns_list():
    """Test multi-ROI detection returns list of ROIs."""
    from bfs2.segmentation.roi_detection import detect_multi_roi_connected_components

    # Create volume with 2 separate regions
    volume = np.zeros((50, 512, 512), dtype=np.uint16)
    volume[10:30, 50:150, 50:150] = 5000    # Region 1
    volume[10:30, 350:450, 350:450] = 5000  # Region 2

    rois = detect_multi_roi_connected_components(
        volume,
        method="percentile",
        roi_percentile_value=50,
        max_components=4,
        padding=(2, 5, 5)
    )

    assert isinstance(rois, list), "Should return list of ROIs"
    assert len(rois) >= 1, "Should detect at least 1 ROI"
    assert len(rois) <= 4, "Should not exceed max_components"

    # Check each ROI has valid bounds
    for roi in rois:
        assert len(roi) == 6, "Each ROI should be (z_min, z_max, y_min, y_max, x_min, x_max)"
        z_min, z_max, y_min, y_max, x_min, x_max = roi
        assert 0 <= z_min < z_max <= volume.shape[0]
        assert 0 <= y_min < y_max <= volume.shape[1]
        assert 0 <= x_min < x_max <= volume.shape[2]


@pytest.mark.unit
def test_refine_roi_z_edges():
    """Test ROI Z-edge refinement removes near-empty slices."""
    from bfs2.segmentation.roi_detection import refine_roi_z_edges

    # Create volume with signal in middle slices only
    volume = np.zeros((50, 512, 512), dtype=np.uint16)
    volume[20:40, 100:400, 100:400] = 5000  # Signal in middle Z

    # Initial ROI includes extra empty slices
    roi_initial = (10, 45, 90, 410, 90, 410)

    roi_refined = refine_roi_z_edges(
        volume,
        roi_initial,
        min_fg_fraction=0.003,
        min_z_extent=3
    )

    z_min, z_max, y_min, y_max, x_min, x_max = roi_refined

    # Z bounds should be tighter (trimmed empty slices)
    assert z_min >= roi_initial[0], "Z min should not decrease"
    assert z_max <= roi_initial[1], "Z max should not increase"

    # Should roughly match signal region (allowing for padding/threshold)
    assert z_min < 25, "Should include signal start"
    assert z_max > 35, "Should include signal end"


@pytest.mark.unit
def test_crop_volume_3d():
    """Test volume cropping with 3D input."""
    from bfs2.segmentation.roi_detection import crop_volume

    volume = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    roi = (10, 40, 100, 400, 100, 400)

    cropped = crop_volume(volume, roi)

    assert cropped.shape == (30, 300, 300), "Cropped shape should match ROI"

    # Check values match
    z_min, z_max, y_min, y_max, x_min, x_max = roi
    assert np.array_equal(
        cropped,
        volume[z_min:z_max, y_min:y_max, x_min:x_max]
    ), "Cropped values should match original"


@pytest.mark.unit
def test_crop_volume_4d():
    """Test volume cropping with 4D (Z,C,Y,X) input."""
    from bfs2.segmentation.roi_detection import crop_volume

    volume = np.random.randint(0, 10000, (50, 3, 512, 512), dtype=np.uint16)
    roi = (10, 40, 100, 400, 100, 400)

    cropped = crop_volume(volume, roi)

    assert cropped.shape == (30, 3, 300, 300), "Cropped shape should preserve channels"

    # Check values match
    z_min, z_max, y_min, y_max, x_min, x_max = roi
    assert np.array_equal(
        cropped,
        volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
    ), "Cropped values should match original"


@pytest.mark.gpu
@pytest.mark.skipif(True, reason="Requires CuPy - optional GPU test")
def test_gpu_roi_detection():
    """Test GPU ROI detection (requires CuPy)."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy not available")

    from bfs2.segmentation.roi_detection import detect_roi_gpu

    # Create synthetic volume
    volume = np.zeros((50, 512, 512), dtype=np.uint16)
    volume[10:40, 100:400, 100:400] = 5000

    roi = detect_roi_gpu(
        volume,
        padding=(2, 5, 5),
        min_size=1000
    )

    assert roi is not None, "GPU ROI should be detected"

    z_min, z_max, y_min, y_max, x_min, x_max = roi

    # Check bounds are valid
    assert 0 <= z_min < z_max <= volume.shape[0]
    assert 0 <= y_min < y_max <= volume.shape[1]
    assert 0 <= x_min < x_max <= volume.shape[2]
