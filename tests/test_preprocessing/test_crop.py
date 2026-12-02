"""Tests for bfs2/preprocessing/crop.py module.

Tests the test cropping functionality for faster pipeline iteration.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _disable_object_count_zbounds(monkeypatch):
    """These tests verify crop.py's Z-logic against a mocked ROI detector. The
    object-count Z-extent override (a separate feature, covered in test_roi_detection.py)
    computes its own bounds from the volume and would bypass the mock, so disable it here."""
    monkeypatch.setattr("bfs2.segmentation.roi_detection._object_count_z_bounds", lambda *a, **k: None, raising=False)


def _mock_roi_for_volume(volume):
    """Return a mock ROI that covers the central region of the volume."""
    if volume.ndim == 4:
        z, c, y, x = volume.shape
    else:
        z, y, x = volume.shape
    # Return ROI covering central 80% of volume
    return (
        int(z * 0.1),
        int(z * 0.9),  # z_min, z_max
        int(y * 0.1),
        int(y * 0.9),  # y_min, y_max
        int(x * 0.1),
        int(x * 0.9),  # x_min, x_max
    )


@pytest.mark.unit
def test_calculate_test_crop_coords_basic(synthetic_3d_volume):
    """Test basic crop coordinate calculation."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Mock detect_roi_gpu to return a predictable ROI
    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        # Test with XY-only crop (default)
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume, crop_percentage=50, crop_xy_only=True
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
def test_calculate_test_crop_coords_passes_explicit_otsu_mode(synthetic_3d_volume):
    """Explicit Otsu mode should be forwarded to ROI detection."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi) as mock_detect:
        calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=50,
            crop_xy_only=True,
            params={"crop_threshold_mode": "Otsu", "crop_use_gpu": "true"},
        )

    assert mock_detect.called, "ROI detection should be invoked"
    assert mock_detect.call_args.kwargs["method"] == "otsu"


@pytest.mark.unit
def test_calculate_test_crop_coords_xy_only(synthetic_3d_volume):
    """Test XY-only crop mode (keeps full Z-range)."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=20,
            crop_xy_only=True,  # Keep full Z
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        # XY should be cropped
        assert (y_max - y_min) < orig_dims[1], "Y should be cropped"
        assert (x_max - x_min) < orig_dims[2], "X should be cropped"

        # Z-range should be the FULL volume Z range (not ROI Z range)
        assert z_min == 0, "XY-only: z_min should be 0 (full volume)"
        assert z_max == orig_dims[0], "XY-only: z_max should be full volume Z depth"


@pytest.mark.unit
def test_calculate_test_crop_coords_all_dims(synthetic_3d_volume):
    """Test all-dimensions crop mode: Z = full ROI range, XY = percentage."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    mock_roi = _mock_roi_for_volume(synthetic_3d_volume)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume,
            crop_percentage=30,
            crop_xy_only=False,  # Z = full ROI range, XY = percentage
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        # Z should be full detected ROI range (not cropped by percentage)
        roi_z_size = mock_roi[1] - mock_roi[0]
        assert (z_max - z_min) == roi_z_size, f"Z should be full ROI range ({roi_z_size}), got {z_max - z_min}"

        # XY should be cropped by percentage
        assert (y_max - y_min) < orig_dims[1], "Y should be cropped"
        assert (x_max - x_min) < orig_dims[2], "X should be cropped"

        y_ratio = (y_max - y_min) / orig_dims[1]
        x_ratio = (x_max - x_min) / orig_dims[2]

        assert 0.1 < y_ratio < 0.6, "Y crop ratio should be reasonable"
        assert 0.1 < x_ratio < 0.6, "X crop ratio should be reasonable"


@pytest.mark.unit
def test_calculate_test_crop_coords_4d(synthetic_4d_volume):
    """Test crop with 4D volume (Z, C, Y, X)."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # For 4D, mock ROI uses first channel dims
    z, c, y, x = synthetic_4d_volume.shape
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_4d_volume, crop_percentage=25, crop_xy_only=True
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
    np.testing.assert_array_equal(cropped, synthetic_3d_volume[z_min:z_max, y_min:y_max, x_min:x_max])


@pytest.mark.unit
def test_apply_crop_to_volume_4d(synthetic_4d_volume):
    """Test applying crop to 4D volume (Z, C, Y, X) with explicit axis_order."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    crop_coords = (2, 8, 20, 80, 20, 80)
    cropped = apply_crop_to_volume(synthetic_4d_volume, crop_coords, axis_order="ZCYX")

    # Should preserve channel dimension
    expected_shape = (6, 2, 60, 60)  # (Z, C, Y, X)
    assert cropped.shape == expected_shape
    assert cropped.dtype == synthetic_4d_volume.dtype


@pytest.mark.unit
def test_apply_crop_to_volume_4d_ambiguous_without_axis_order_raises(synthetic_4d_volume):
    """Ambiguous 4D input (shape[1] < 10) must raise instead of guessing.

    Previously this fell back to a ``shape[1] < 10`` heuristic that silently
    treated the volume as (Z, C, Y, X). A short timelapse (T < 10, Z, Y, X)
    matched the same heuristic and was mis-cropped on the time axis, dropping
    timepoints. The function now requires an explicit ``axis_order`` here.
    """
    from bfs2.preprocessing.crop import apply_crop_to_volume

    crop_coords = (2, 8, 20, 80, 20, 80)

    with pytest.raises(ValueError, match="axis_order"):
        apply_crop_to_volume(synthetic_4d_volume, crop_coords)


@pytest.mark.unit
def test_apply_crop_to_volume_4d_tzyx_crops_z_for_short_timelapse():
    """A short timelapse with axis_order='TZYX' crops the Z axis, not time."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    # T=5 (< 10) would have been silently misread as (Z, C, Y, X) by the old
    # heuristic, cropping the time axis and dropping timepoints.
    vol = np.arange(5 * 20 * 16 * 16, dtype=np.uint16).reshape(5, 20, 16, 16)
    crop_coords = (4, 12, 2, 14, 3, 13)  # z 4:12, y 2:14, x 3:13

    cropped = apply_crop_to_volume(vol, crop_coords, axis_order="TZYX")

    # All 5 timepoints preserved; Z cropped from 20 -> 8.
    assert cropped.shape == (5, 8, 12, 10)
    np.testing.assert_array_equal(cropped, vol[:, 4:12, 2:14, 3:13])


@pytest.mark.unit
def test_apply_crop_to_volume_4d_unambiguous_tzyx_without_axis_order():
    """Unambiguous 4D input (shape[1] >= 10) still defaults to (T, Z, Y, X)."""
    from bfs2.preprocessing.crop import apply_crop_to_volume

    vol = np.zeros((20, 30, 16, 16), dtype=np.uint16)
    crop_coords = (4, 12, 2, 14, 3, 13)

    cropped = apply_crop_to_volume(vol, crop_coords)

    # Time axis (20) kept in full; Z (30) cropped to 8.
    assert cropped.shape == (20, 8, 12, 10)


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
                dist = ((z - z_center) ** 2 + (y - y_center) ** 2 + (x - x_center) ** 2) ** 0.5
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

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        # Valid percentages should work
        for pct in [10, 20, 30, 40, 50]:
            crop_coords, _, _ = calculate_test_crop_coords(volume=volume, crop_percentage=pct, crop_xy_only=True)
            assert crop_coords is not None

        # Edge case: Very small percentage (should still work, just tiny output)
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=volume, crop_percentage=5, crop_xy_only=True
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

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        # 20% crop should reduce volume significantly
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=volume,
            crop_percentage=20,
            crop_xy_only=False,  # Crop all dims for max reduction
        )

        # Calculate volume reduction
        orig_voxels = np.prod(orig_dims)
        crop_voxels = np.prod(crop_dims)
        reduction_ratio = crop_voxels / orig_voxels

        # Should be smaller than original (target is 20% of ROI, ROI might be <100% of volume)
        assert reduction_ratio < 0.5, f"Expected >50% reduction, got {(1 - reduction_ratio) * 100:.1f}%"


@pytest.mark.unit
def test_crop_coordinates_within_bounds():
    """Test that crop coordinates are always within volume bounds."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Create volume with signal for ROI detection
    volume = _create_test_volume_with_signal((20, 150, 150))
    mock_roi = _mock_roi_for_volume(volume)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        for crop_pct in [10, 25, 50]:
            for xy_only in [True, False]:
                crop_coords, orig_dims, _ = calculate_test_crop_coords(
                    volume=volume, crop_percentage=crop_pct, crop_xy_only=xy_only
                )

                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

                # All coordinates should be within bounds
                assert 0 <= z_min < z_max <= orig_dims[0], f"Z coords out of bounds: {z_min}, {z_max}"
                assert 0 <= y_min < y_max <= orig_dims[1], f"Y coords out of bounds: {y_min}, {y_max}"
                assert 0 <= x_min < x_max <= orig_dims[2], f"X coords out of bounds: {x_min}, {x_max}"


@pytest.mark.unit
def test_crop_xy_only_uses_full_volume_z():
    """Test that XY-only mode uses full volume Z, not ROI Z bounds."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    volume = _create_test_volume_with_signal((50, 200, 200))
    # Mock ROI that only covers Z[5:45] (simulating threshold-based Z trimming)
    mock_roi = (5, 45, 20, 180, 20, 180)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=volume,
            crop_percentage=50,
            crop_xy_only=True,
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        # XY-only: Z should be full volume range, NOT limited to ROI Z[5:45]
        assert z_min == 0, f"Expected z_min=0, got {z_min}"
        assert z_max == 50, f"Expected z_max=50, got {z_max}"

        # XY should still be cropped
        assert (y_max - y_min) < 160, "Y should be cropped"
        assert (x_max - x_min) < 160, "X should be cropped"


@pytest.mark.unit
def test_crop_xy_only_100_percent_uses_full_z():
    """Test XY-only at 100% keeps full volume Z, uses ROI XY."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    volume = _create_test_volume_with_signal((50, 200, 200))
    mock_roi = (10, 40, 20, 180, 20, 180)

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, _, _ = calculate_test_crop_coords(
            volume=volume,
            crop_percentage=100,
            crop_xy_only=True,
        )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

        assert z_min == 0, f"Expected z_min=0, got {z_min}"
        assert z_max == 50, f"Expected z_max=50, got {z_max}"
        # XY should be based on ROI (may be expanded by min_roi_size)
        assert 0 <= y_min < y_max <= 200
        assert 0 <= x_min < x_max <= 200


@pytest.mark.unit
def test_z_edge_extension_captures_dim_slices():
    """Test that Z-edge extension captures dim boundary slices."""
    from bfs2.segmentation.roi_detection import _extend_z_bounds_for_dim_slices

    # Create volume with background=100.
    # ROI XY bounds (20:80, 20:80) contain a mix of signal and background,
    # so the low threshold (median + 2*MAD) is reasonable.
    volume = np.full((50, 100, 100), 100, dtype=np.uint16)  # background=100
    # Bright signal in a sub-region of the XY ROI
    volume[10:40, 40:60, 40:60] = 5000  # bright signal (only part of XY ROI)
    # Dim but real signal at top boundary (clearly above background of 100)
    volume[40:45, 40:60, 40:60] = 500  # dim signal, well above bg=100

    # Use wider XY bounds so the ROI sample includes both signal and background
    new_z0, new_z1 = _extend_z_bounds_for_dim_slices(volume, z0=10, z1=40, y0=20, y1=80, x0=20, x1=80)

    # Should extend z1 to capture dim slices
    assert new_z1 >= 45, f"Expected z1 >= 45, got {new_z1}"
    # z0 should not change (no dim signal below z=10)
    assert new_z0 == 10, f"Expected z0=10, got {new_z0}"


@pytest.mark.unit
def test_z_edge_extension_stops_at_empty():
    """Test that Z-edge extension stops at truly empty slices."""
    from bfs2.segmentation.roi_detection import _extend_z_bounds_for_dim_slices

    # Create volume: signal only in z=10-40, nothing beyond
    volume = np.full((50, 100, 100), 100, dtype=np.uint16)  # uniform background
    volume[10:40, 30:70, 30:70] = 5000  # signal region

    new_z0, new_z1 = _extend_z_bounds_for_dim_slices(volume, z0=10, z1=40, y0=30, y1=70, x0=30, x1=70)

    # Should NOT extend into truly empty slices
    assert new_z1 == 40, f"Expected z1=40 (no extension), got {new_z1}"
    assert new_z0 == 10, f"Expected z0=10 (no extension), got {new_z0}"


@pytest.mark.unit
def test_get_br_for_channel_matches_name_index_and_crops():
    """get_br_for_channel matches by channel NAME, falls back to C{idx}/single, center-crops."""
    from bfs2.preprocessing.black_reference import get_br_for_channel

    br_map = {"488": np.full((10, 10), 5, np.uint16), "640": np.full((10, 10), 7, np.uint16)}
    meta = ["Dummy", "TL", "488", "640"]
    br = get_br_for_channel(br_map, 2, meta, (8, 8))  # index 2 -> "488"
    assert br is not None and br.shape == (8, 8) and int(br[0, 0]) == 5
    assert int(get_br_for_channel(br_map, 3, meta, (10, 10))[0, 0]) == 7  # index 3 -> "640"
    single = get_br_for_channel({"488": np.zeros((4, 4), np.uint16)}, 9, [], (4, 4))
    assert single is not None  # single-channel BR -> use the only one
    assert get_br_for_channel(br_map, 9, ["a", "b"], (10, 10)) is None  # no match, multi -> None


@pytest.mark.unit
def test_br_subtract_and_crop_subtracts_all_channels_then_detects(monkeypatch):
    """br_subtract_and_crop BR-subtracts the ROI + every Z-detect channel, then passes them all
    to the detector — the multi-channel BR-subtracted input the batch path was missing."""
    import bfs2.preprocessing.black_reference as brmod
    import bfs2.preprocessing.crop as cropmod

    seen = {}

    def fake_calc(vol, crop_percentage, crop_xy_only, params, z_extra_volumes=None, obj_diag_tag=None):
        seen["roi_max"] = int(np.asarray(vol).max())
        seen["n_extra"] = len(z_extra_volumes or [])
        seen["extra_max"] = int(np.asarray(z_extra_volumes[0]).max()) if z_extra_volumes else None
        z = vol.shape[0]
        return (0, z, 0, vol.shape[1], 0, vol.shape[2]), (z,), (z,)

    br_map = {"488": np.full((6, 6), 100, np.uint16), "640": np.full((6, 6), 100, np.uint16)}
    monkeypatch.setattr(cropmod, "calculate_test_crop_coords", fake_calc)
    monkeypatch.setattr(brmod, "load_br_all_channels", lambda p, cache_dir=None: br_map)

    roi = np.full((3, 6, 6), 150, np.uint16)
    extra = np.full((3, 6, 6), 150, np.uint16)
    params = {"crop_apply_br": "true"}
    cropmod.br_subtract_and_crop(roi, [extra], 2, [3], "br.nd2", ["Dummy", "TL", "488", "640"], params, 115, False)
    assert seen["n_extra"] == 1  # extra Z-detect channel reached the detector
    assert seen["roi_max"] == 50  # 150 - 100 pedestal subtracted on the ROI channel
    assert seen["extra_max"] == 50  # and on the extra channel


@pytest.mark.unit
def test_calculate_test_crop_coords_xy_from_mip_otsu_overrides_fullframe(monkeypatch):
    """When the detector's XY collapses to the full frame (granular scatter), the MIP-Otsu XY
    method (issue #540) overrides it with the compact tissue box on the un-rescaled volume."""
    import bfs2.preprocessing.crop as cropmod
    import bfs2.segmentation.roi_detection as roimod

    # frame 600 > the 256 min_roi_size, so the tightened box is not re-expanded to full frame
    vol = np.zeros((10, 600, 600), np.uint16)
    vol[2:8, 150:450, 150:450] = 5000  # compact tissue block (300 wide > 256 min)

    # detector returns full frame (the scatter failure the new method must override)
    monkeypatch.setattr(roimod, "detect_roi_connected_components", lambda v, **kw: (0, 10, 0, 600, 0, 600))
    monkeypatch.setattr(roimod, "_object_count_z_bounds", lambda *a, **k: None)  # isolate XY
    coords, _, _ = cropmod.calculate_test_crop_coords(
        vol,
        crop_percentage=100,
        crop_xy_only=False,
        params={"crop_use_gpu": "false", "crop_apply_br": "false"},
    )
    # XY tightened to ~the tissue block (150..450), not the full 600 frame
    assert (coords[3] - coords[2]) < 600 and (coords[5] - coords[4]) < 600
    assert 120 <= coords[2] <= 180 and 420 <= coords[3] <= 480
    assert 120 <= coords[4] <= 180 and 420 <= coords[5] <= 480


class TestExpandBoundsToPercentage:
    """The one rule for crop-percentage padding on a single axis.

    Extracted from ``calculate_test_crop_coords`` so the Load Data ROI preview
    can draw the box the crop will actually take. The preview previously showed
    only the raw detected ROI and applied no padding, so a configured 115% looked
    like it was being ignored.
    """

    @pytest.mark.unit
    def test_expands_around_the_roi_centre(self):
        """Test that 115% grows a 400px extent to 460px, centred."""
        from bfs2.preprocessing.crop import expand_bounds_to_percentage

        lo, hi = expand_bounds_to_percentage(300, 700, 115, 2000)

        assert hi - lo == 460
        assert (lo + hi) // 2 == 500  # centre preserved

    @pytest.mark.unit
    def test_one_hundred_percent_is_the_identity(self):
        """Test that 100% returns the ROI unchanged."""
        from bfs2.preprocessing.crop import expand_bounds_to_percentage

        assert expand_bounds_to_percentage(300, 700, 100, 2000) == (300, 700)

    @pytest.mark.unit
    def test_shifts_rather_than_shrinks_at_an_edge(self):
        """Test that a window overhanging an edge slides inward, keeping its size.

        Clamping instead would quietly hand back less padding than asked for on
        every ROI near the frame edge.
        """
        from bfs2.preprocessing.crop import expand_bounds_to_percentage

        lo, hi = expand_bounds_to_percentage(10, 110, 200, 1000)

        assert lo == 0
        assert hi - lo == 200

    @pytest.mark.unit
    def test_truncates_only_when_wider_than_the_volume(self):
        """Test that a window larger than the axis is clamped to the axis."""
        from bfs2.preprocessing.crop import expand_bounds_to_percentage

        assert expand_bounds_to_percentage(10, 90, 1000, 100) == (0, 100)

    @pytest.mark.unit
    def test_matches_the_inline_math_it_replaced(self):
        """Test that the extracted helper reproduces the previous inline result.

        Pins the refactor: the >100% branch of ``calculate_test_crop_coords`` used
        this exact centre/half/shift/clamp sequence inline for Y and X.
        """
        from bfs2.preprocessing.crop import expand_bounds_to_percentage

        for lo, hi, pct, limit in [(300, 700, 115, 1400), (0, 50, 150, 1400), (1300, 1399, 130, 1400)]:
            size = max(10, int((hi - lo) * pct / 100))
            centre = (lo + hi) // 2
            half = size // 2
            y_min, y_max = centre - half, centre + (size - half)
            if y_min < 0:
                y_max += -y_min
                y_min = 0
            if y_max > limit:
                y_min -= y_max - limit
                y_max = limit
            expected = (max(0, y_min), min(limit, y_max))

            assert expand_bounds_to_percentage(lo, hi, pct, limit) == expected


def _scatter_crop_volume():
    """Tissue block on slices 0-11 of a 30-slice stack; the rest is flat glow (no structure)."""
    rng = np.random.default_rng(0)
    vol = (400 + rng.normal(0, 5, (30, 400, 400))).astype(np.uint16)
    yy, xx = np.mgrid[:400, :400]
    for z in range(12):
        for cy, cx in rng.uniform(80, 320, (30, 2)):
            vol[z] += (1500 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 6.0**2))).astype(np.uint16)
    return vol


def _fake_object_count(obj_bounds, per_slice=500, level=50):
    """Stand-in for _object_count_z_bounds that also fills out_stats like the real one: every
    slice at scatter level (the granular-glow worst case)."""

    def _fake(volumes, *a, out_stats=None, **k):
        if out_stats is not None:
            out_stats["counts"] = np.full(volumes[0].shape[0], per_slice)
            out_stats["level"] = level
        return obj_bounds

    return _fake


def _run_scatter_crop(monkeypatch, obj_bounds, extra_params=None, crop_xy_only=False, vol=None):
    import bfs2.preprocessing.crop as cropmod
    import bfs2.segmentation.roi_detection as roimod

    vol = _scatter_crop_volume() if vol is None else vol
    z = vol.shape[0]
    monkeypatch.setattr(roimod, "detect_roi_connected_components", lambda v, **kw: (0, z, 0, 400, 0, 400))
    monkeypatch.setattr(roimod, "detect_xy_bbox_mip_otsu", lambda *a, **k: (60, 340, 60, 340))
    monkeypatch.setattr(roimod, "_object_count_z_bounds", _fake_object_count(obj_bounds))
    params = {"crop_use_gpu": "false", "crop_apply_br": "false", **(extra_params or {})}
    coords, _, _ = cropmod.calculate_test_crop_coords(
        vol, crop_percentage=100, crop_xy_only=crop_xy_only, params=params
    )
    return coords


@pytest.mark.unit
def test_calculate_test_crop_coords_full_stack_object_count_falls_back_to_bandpass(monkeypatch):
    """Issue #540: a full-stack object-count extent (granular scatter) is re-derived from band-pass blobs."""
    coords = _run_scatter_crop(monkeypatch, (0, 30))
    assert coords[0] == 0 and coords[1] == 16  # tissue slices 0-11 + crop_z_obj_pad 4


@pytest.mark.unit
def test_calculate_test_crop_coords_scatter_fallback_can_be_disabled(monkeypatch):
    """Test that crop_z_scatter_fallback=false keeps the object-count extent as-is."""
    coords = _run_scatter_crop(monkeypatch, (0, 30), {"crop_z_scatter_fallback": "false"})
    assert (coords[0], coords[1]) == (0, 30)


@pytest.mark.unit
def test_calculate_test_crop_coords_bounded_object_count_is_not_second_guessed(monkeypatch):
    """An object-count extent that ends inside the stack never reaches the band-pass fallback."""
    import bfs2.segmentation.roi_detection as roimod

    def _boom(*a, **k):
        raise AssertionError("fallback must not run when the object count found a boundary")

    monkeypatch.setattr(roimod, "_bandpass_blob_z_bounds", _boom, raising=False)
    coords = _run_scatter_crop(monkeypatch, (0, 22))
    assert (coords[0], coords[1]) == (0, 22)


@pytest.mark.unit
def test_calculate_test_crop_coords_scatter_fallback_failure_keeps_object_count_extent(monkeypatch):
    """Test that an error inside the band-pass fallback degrades to the object-count extent."""
    import bfs2.segmentation.roi_detection as roimod

    def _fail(*a, **k):
        raise RuntimeError("simulated GPU failure")

    monkeypatch.setattr(roimod, "_bandpass_blob_z_bounds", _fail, raising=False)
    coords = _run_scatter_crop(monkeypatch, (0, 30))
    assert (coords[0], coords[1]) == (0, 30)


@pytest.mark.unit
def test_calculate_test_crop_coords_xy_only_skips_the_scatter_fallback(monkeypatch):
    """An XY-only crop keeps the full Z range anyway, so the band-pass fallback must not run."""
    import bfs2.segmentation.roi_detection as roimod

    def _boom(*a, **k):
        raise AssertionError("fallback must not run for an XY-only crop")

    monkeypatch.setattr(roimod, "_bandpass_blob_z_bounds", _boom, raising=False)
    warnings = []
    monkeypatch.setattr("bfs2.preprocessing.crop.logger.warning", lambda msg, *a, **k: warnings.append(msg))
    coords = _run_scatter_crop(monkeypatch, (0, 30), crop_xy_only=True)
    assert (coords[0], coords[1]) == (0, 30)
    assert not any("Band-pass blob Z fallback failed" in w for w in warnings)


@pytest.mark.unit
def test_calculate_test_crop_coords_scatter_fallback_keeps_sparse_tissue_at_the_stack_ends(monkeypatch):
    """Issue #540 review: full-stack tissue whose end slices hold only one or two nuclei must keep
    every slice, even with the object count at scatter level everywhere."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:400, :400]
    dense = rng.uniform(80, 320, (30, 2))
    vol = np.zeros((40, 400, 400), np.float32)
    for z in range(40):
        vol[z] = 400 + rng.normal(0, 5, (400, 400))
        if z < 14:
            centres = [(150, 150)] + ([(250, 250)] if z >= 6 else [])
        elif z >= 26:
            centres = [(200, 200)]
        else:
            centres = dense
        for cy, cx in centres:
            vol[z] += 1500 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 6.0**2))
    coords = _run_scatter_crop(monkeypatch, (0, 40), vol=vol.astype(np.uint16))
    assert (coords[0], coords[1]) == (0, 40)
