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
def test_select_robust_threshold_candidate_prefers_colony_scale_coverage():
    """Robust selection should not prefer an overly restrictive percentile by default."""
    from bfs2.segmentation.roi_detection import _select_robust_threshold_candidate

    candidates = [
        ("percentile", 50357.4, 0.03),
        ("otsu", 18656.7, 0.06),
        ("background_stats", 15000.0, 0.18),
    ]

    threshold, method, fg_fraction = _select_robust_threshold_candidate(
        candidates=candidates,
        min_foreground_fraction=0.0001,
        max_foreground_fraction=0.20,
        target_foreground_fraction=0.06,
    )

    assert threshold == pytest.approx(18656.7)
    assert method == "otsu"
    assert fg_fraction == pytest.approx(0.06)


@pytest.mark.unit
def test_select_robust_threshold_candidate_falls_back_when_otsu_is_too_dense():
    """If Otsu exceeds the allowed coverage, percentile can still win."""
    from bfs2.segmentation.roi_detection import _select_robust_threshold_candidate

    candidates = [
        ("percentile", 45000.0, 0.04),
        ("otsu", 18000.0, 0.26),
    ]

    threshold, method, fg_fraction = _select_robust_threshold_candidate(
        candidates=candidates,
        min_foreground_fraction=0.0001,
        max_foreground_fraction=0.20,
        target_foreground_fraction=0.06,
    )

    assert threshold == pytest.approx(45000.0)
    assert method == "percentile"
    assert fg_fraction == pytest.approx(0.04)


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
        padding=(2, 5, 5),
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
def test_find_z_bounds_from_signal_profile_handles_nonzero_tail_floor():
    """A nonzero top-of-stack floor should not force the helper to return full stack."""
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.concatenate(
        [
            np.full(55, 0.58, dtype=float),
            np.linspace(0.58, 0.26, 18, dtype=float),
            np.full(47, 0.26, dtype=float),
        ]
    )

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert z0 == 0
    assert 60 <= z1 <= 78


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_returns_full_stack_for_flat_profile():
    """If no real edge exists, the helper should still return the full stack."""
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.full(120, 0.31, dtype=float)

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert (z0, z1) == (0, len(profile))


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_preserves_strong_boundary_signal():
    """Do not trim a stack edge when the boundary signal is still close to the core signal."""
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.concatenate(
        [
            np.full(18, 0.55, dtype=float),
            np.linspace(0.55, 0.80, 20, dtype=float),
            np.full(44, 0.80, dtype=float),
            np.linspace(0.80, 0.57, 18, dtype=float),
            np.full(20, 0.57, dtype=float),
        ]
    )

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert (z0, z1) == (0, len(profile))


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_keeps_more_of_gradual_top_tail():
    """A gradual top tail should extend beyond the old aggressive edge cutoff without using full stack."""
    from scipy.ndimage import gaussian_filter1d

    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.concatenate(
        [
            np.full(20, 0.34, dtype=float),
            np.linspace(0.34, 0.33, 30, dtype=float),
            np.linspace(0.33, 0.325, 30, dtype=float),
            np.linspace(0.325, 0.02, 138, dtype=float),
            np.linspace(0.02, 0.0, 87, dtype=float),
        ]
    )[:305]

    smoothed = gaussian_filter1d(profile.astype(float), sigma=2)
    n_peak = max(3, len(profile) // 10)
    reference = float(np.median(smoothed[np.argsort(smoothed)[-n_peak:]]))
    raw_cutoff = 0.05 * reference
    raw_z1 = int(np.where(smoothed >= raw_cutoff)[0][-1]) + 1

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert z0 == 0
    assert z1 > raw_z1
    assert 231 <= z1 <= 255


@pytest.mark.unit
def test_select_br_subtracted_z_bounds_caps_extra_channel_haze():
    """A contaminated extra channel should not inflate Z max far beyond the primary channel."""
    from bfs2.segmentation.roi_detection import _select_br_subtracted_z_bounds

    primary = np.concatenate(
        [
            np.full(25, 0.65, dtype=float),
            np.linspace(0.65, 0.55, 25, dtype=float),
            np.linspace(0.55, 0.01, 60, dtype=float),
            np.full(195, 0.01, dtype=float),
        ]
    )[:305]
    combined = np.concatenate(
        [
            np.full(25, 0.66, dtype=float),
            np.linspace(0.66, 0.58, 25, dtype=float),
            np.linspace(0.58, 0.18, 120, dtype=float),
            np.full(135, 0.18, dtype=float),
        ]
    )[:305]

    z0, z1 = _select_br_subtracted_z_bounds(primary, combined_nz_fracs=combined, dropoff_fraction=0.05)

    assert z0 == 0
    assert 120 <= z1 <= 140


@pytest.mark.unit
def test_dominant_signal_run_drops_detached_debris():
    """A narrow high-amplitude debris run must lose to the wider real-object run."""
    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.zeros(300, dtype=bool)
    above[100:201] = True  # real object run (wide -> large integrated signal)
    above[268:271] = True  # detached bright-debris speck near the top

    weights = np.zeros(300, dtype=float)
    weights[100:201] = 0.30  # dim but wide object
    weights[268:271] = 0.60  # bright but narrow debris (higher peak, small area)

    z0, z1 = _dominant_signal_run(above, weights, max_gap=7)

    assert (z0, z1) == (100, 201)


@pytest.mark.unit
def test_dominant_signal_run_bridges_short_dropout():
    """A short below-cutoff dropout (dim interphase slices) must not split the run."""
    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.ones(120, dtype=bool)
    above[60:63] = False  # 3-slice dim dropout inside the object

    z0, z1 = _dominant_signal_run(above, np.ones(120, dtype=float), max_gap=7)

    assert (z0, z1) == (0, 120)


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_ignores_top_debris_speck():
    """Mid-stack object + a bright debris speck near the top must NOT extend z1 to the debris.

    Emulates a 2-channel (nuclei + membrane) BR-subtracted Z-profile: the two
    channels' per-slice above-threshold occupancy is unioned (as in
    detect_roi_gpu), producing a mid-stack object plus a detached debris spike
    near the top of the stack. The detected upper bound must track the real
    object top, not the debris.
    """
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    nz = 300
    nuclei = np.zeros(nz, dtype=float)
    membrane = np.zeros(nz, dtype=float)
    # Real object mid-stack (z=100..200), present in both channels.
    nuclei[100:201] = 0.30
    membrane[105:196] = 0.24
    # Bright apoptotic debris speck near the top, only in one channel, with a
    # large empty gap (z=201..267) between it and the object.
    membrane[268:271] = 0.60

    # Union of per-channel above-threshold occupancy (matches the code's combine).
    combined = np.maximum(nuclei, membrane)

    z0, z1 = _find_z_bounds_from_signal_profile(combined, dropoff_fraction=0.05)

    assert z0 >= 95
    assert z1 <= 215, f"z1={z1} should track the object top (~200), not the debris (~270)"


@pytest.mark.unit
def test_multi_roi_detection_returns_list():
    """Test multi-ROI detection returns list of ROIs."""
    from bfs2.segmentation.roi_detection import detect_multi_roi_connected_components

    # Create volume with 2 separate regions
    volume = np.zeros((50, 512, 512), dtype=np.uint16)
    volume[10:30, 50:150, 50:150] = 5000  # Region 1
    volume[10:30, 350:450, 350:450] = 5000  # Region 2

    rois = detect_multi_roi_connected_components(
        volume, method="percentile", roi_percentile_value=50, max_components=4, padding=(2, 5, 5)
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

    roi_refined = refine_roi_z_edges(volume, roi_initial, min_fg_fraction=0.003, min_z_extent=3)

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
    assert np.array_equal(cropped, volume[z_min:z_max, y_min:y_max, x_min:x_max]), (
        "Cropped values should match original"
    )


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
    assert np.array_equal(cropped, volume[z_min:z_max, :, y_min:y_max, x_min:x_max]), (
        "Cropped values should match original"
    )


@pytest.mark.unit
def test_extract_roi_source_volume_max_excludes_brightfield():
    """Max projection should exclude the brightfield channel."""
    from bfs2.segmentation.channel_utils import extract_roi_source_volume

    # 4D volume: Z=10, C=3, Y=64, X=64
    rng = np.random.default_rng(99)
    vol = rng.integers(0, 100, size=(10, 3, 64, 64), dtype=np.uint16)
    # Make BF channel (0) very bright so it would dominate if included
    vol[:, 0, :, :] = 60000

    result = extract_roi_source_volume(vol, roi_source="max", brightfield_channel=0)

    assert result.ndim == 3
    assert result.shape == (10, 64, 64)
    # Result should be max of channels 1 and 2 only — NOT the bright BF channel
    expected = np.maximum(vol[:, 1, :, :], vol[:, 2, :, :])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.unit
def test_extract_roi_source_volume_max_single_non_bf_channel():
    """Max projection with only 1 non-BF channel should return that channel."""
    from bfs2.segmentation.channel_utils import extract_roi_source_volume

    rng = np.random.default_rng(42)
    vol = rng.integers(0, 100, size=(5, 2, 32, 32), dtype=np.uint16)
    vol[:, 0, :, :] = 50000  # BF channel

    result = extract_roi_source_volume(vol, roi_source="max", brightfield_channel=0)

    assert result.ndim == 3
    np.testing.assert_array_equal(result, vol[:, 1, :, :])


@pytest.mark.unit
def test_extract_roi_source_volume_channel_select():
    """Channel selection mode should return the requested channel index."""
    from bfs2.segmentation.channel_utils import extract_roi_source_volume

    rng = np.random.default_rng(7)
    vol = rng.integers(0, 200, size=(8, 4, 16, 16), dtype=np.uint16)

    result = extract_roi_source_volume(vol, roi_source="channel", roi_source_channel_index=2)

    assert result.ndim == 3
    np.testing.assert_array_equal(result, vol[:, 2, :, :])


@pytest.mark.unit
def test_extract_roi_source_volume_3d_passthrough():
    """3D input should be returned as-is."""
    from bfs2.segmentation.channel_utils import extract_roi_source_volume

    vol = np.zeros((10, 64, 64), dtype=np.uint16)

    result = extract_roi_source_volume(vol, roi_source="max")

    assert result is vol


def _make_uniform_background_with_sparse_signal(seed: int = 0):
    """Build a volume whose background MAD is ~0 (triggers the MAD-too-small
    fallback) with a small bright region that both Otsu and the hardcoded 97th
    percentile would clip aggressively."""
    rng = np.random.default_rng(seed)
    volume = np.full((32, 128, 128), 100, dtype=np.uint16)  # flat background -> MAD=0
    # Broad dim tissue ring (the "cell edges") at modest intensity
    volume[4:28, 20:108, 20:108] += rng.integers(1000, 2000, size=(24, 88, 88), dtype=np.uint16)
    # Sparse bright core
    volume[8:24, 50:78, 50:78] += rng.integers(20000, 30000, size=(16, 28, 28), dtype=np.uint16)
    return volume


@pytest.mark.unit
def test_calculate_robust_threshold_uses_user_percentile_in_mad_fallback():
    """When MAD is too small, the user's roi_percentile_value should control
    the percentile threshold instead of the hardcoded 97th-percentile start."""
    from bfs2.segmentation.roi_detection import calculate_robust_threshold

    volume = _make_uniform_background_with_sparse_signal(seed=1)

    # Default (no user value) -> hardcoded safety list starting at 97
    _, _, debug_default = calculate_robust_threshold(volume, verbose=False)
    assert debug_default["mad_too_small"] is True
    assert debug_default["percentile_used"] in (97.0, 98.0, 99.0, 99.5)

    # User override -> user's value wins
    _, _, debug_user = calculate_robust_threshold(volume, verbose=False, roi_percentile_value=50.0)
    assert debug_user["mad_too_small"] is True
    assert debug_user["percentile_used"] == 50.0
    # 50th percentile on a flat-background volume should be much lower than the
    # 97th-percentile default, confirming the threshold actually moved.
    assert debug_user["percentile_threshold"] < debug_default["percentile_threshold"]


@pytest.mark.unit
def test_calculate_optimal_threshold_forwards_user_percentile_to_robust():
    """calculate_optimal_threshold(method='robust', roi_percentile_value=X)
    must thread X down into the robust threshold computation."""
    from bfs2.segmentation.roi_detection import (
        calculate_optimal_threshold,
        calculate_robust_threshold,
    )

    volume = _make_uniform_background_with_sparse_signal(seed=2)

    thr_user = calculate_optimal_threshold(volume, method="robust", roi_percentile_value=50.0)
    # Compare to direct call with same arg: should land in the same ballpark
    # (both routes honor the user value).
    thr_direct, _, _ = calculate_robust_threshold(volume, verbose=False, roi_percentile_value=50.0)
    assert thr_user == pytest.approx(thr_direct)

    # And distinct from the hardcoded-fallback result
    thr_default = calculate_optimal_threshold(volume, method="robust")
    assert thr_user != pytest.approx(thr_default)


@pytest.mark.unit
def test_orchestrator_roi_viz_uses_detection_channel():
    """Regression guard for the ROI visualization channel mismatch bug.

    The orchestrator previously hardcoded `nuclei_vol` and the nuclei channel
    suffix for the ROI visualization PNG, even when ROI detection was configured
    to use a different channel. The detection volume is now resolved once
    (`roi_vol`, possibly a loaded sibling channel or a fluorescent max
    projection) and fed to both the detector and `visualize_roi`. Verify the
    source now:
      (a) passes `roi_vol` to `visualize_roi` and `roi_subvol`
      (b) builds the channel suffix from the resolver's returned suffix
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "bfs2" / "segmentation" / "orchestrator.py").read_text()

    # The fix: viz volume and subvolume must come from the resolved detection volume
    assert "volume=roi_vol" in src, "visualize_roi(volume=...) must use roi_vol, not nuclei_vol"
    assert "roi_vol[z_min:z_max" in src, "roi_subvol must be sliced from roi_vol, not nuclei_vol"

    # The fix: channel suffix comes from resolve_roi_detection_volume (yields a
    # concrete _C<n> for a channel, or _Cmax for a max projection), not a
    # hardcoded parse of the nuclei filename.
    assert "channel_suffix = _roi_channel_suffix" in src, (
        "channel_suffix must be the suffix returned by resolve_roi_detection_volume"
    )

    # The fix: the log message should include the rendered channel so ops can
    # audit which channel was actually rendered from the log alone.
    assert "Generating ROI visualization ({channel_suffix.lstrip('_')})" in src, (
        "ROI viz log message must include the rendered channel suffix"
    )


@pytest.mark.unit
def test_validate_roi_percentile_value_accepts_valid_range():
    """Values on the [0, 100] closed interval are accepted and returned as float."""
    from bfs2.segmentation.roi_detection import _validate_roi_percentile_value

    assert _validate_roi_percentile_value(0) == 0.0
    assert _validate_roi_percentile_value(0.0) == 0.0
    assert _validate_roi_percentile_value(50) == 50.0
    assert _validate_roi_percentile_value(99.5) == 99.5
    assert _validate_roi_percentile_value(100) == 100.0
    # Return type is always float, even for int input
    assert isinstance(_validate_roi_percentile_value(50), float)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_value",
    [
        -0.1,
        -1.0,
        100.1,
        101.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_validate_roi_percentile_value_rejects_out_of_range(bad_value):
    """Out-of-range / non-finite values raise ValueError with a helpful message."""
    from bfs2.segmentation.roi_detection import _validate_roi_percentile_value

    with pytest.raises(ValueError, match=r"roi_percentile_value must be a finite percentile in \[0, 100\]"):
        _validate_roi_percentile_value(bad_value)


@pytest.mark.unit
def test_validate_roi_percentile_value_rejects_non_numeric():
    """A non-numeric value (e.g. a string that can't parse) raises ValueError."""
    from bfs2.segmentation.roi_detection import _validate_roi_percentile_value

    with pytest.raises(ValueError, match=r"roi_percentile_value must be a finite percentile in \[0, 100\]"):
        _validate_roi_percentile_value("not-a-number")


@pytest.mark.unit
def test_calculate_robust_threshold_rejects_invalid_percentile():
    """An out-of-range user percentile in the MAD-too-small branch surfaces as a
    clear ValueError rather than silently falling through to the 95th-percentile
    fallback."""
    from bfs2.segmentation.roi_detection import calculate_robust_threshold

    volume = _make_uniform_background_with_sparse_signal(seed=3)

    with pytest.raises(ValueError, match=r"roi_percentile_value must be a finite percentile in \[0, 100\]"):
        calculate_robust_threshold(volume, verbose=False, roi_percentile_value=150.0)

    with pytest.raises(ValueError, match=r"roi_percentile_value must be a finite percentile in \[0, 100\]"):
        calculate_robust_threshold(volume, verbose=False, roi_percentile_value=float("nan"))


@pytest.mark.unit
def test_compute_robust_threshold_cp_rejects_invalid_percentile():
    """The GPU-branch robust threshold must validate user percentile the same
    way as its CPU twin — *before* importing CuPy, so bad config surfaces even
    on CPU-only test machines.
    """
    from bfs2.segmentation.roi_detection import _compute_robust_threshold_cp

    # A dummy array-like is fine because validation runs first. Using a real
    # numpy array so ``vol_gpu[::3, ::4, ::4]`` wouldn't crash if reached.
    dummy_vol = np.zeros((4, 4, 4), dtype=np.uint16)

    with pytest.raises(ValueError, match=r"roi_percentile_value must be a finite percentile in \[0, 100\]"):
        _compute_robust_threshold_cp(dummy_vol, roi_percentile_value=-5.0)


@pytest.mark.unit
def test_detect_roi_gpu_exception_fallback_preserves_config():
    """When the GPU path raises before labeling, the outer exception handler
    must forward ``method`` and ``roi_percentile_value`` into the CPU fallback
    instead of hardcoding ``"otsu"`` / dropping the user's setting.
    """
    from unittest.mock import patch

    from bfs2.segmentation import roi_detection

    volume = _make_uniform_background_with_sparse_signal(seed=4)

    captured_kwargs: dict = {}

    def _fake_cpu(
        vol,
        threshold=None,
        padding=(5, 8, 8),
        min_size=100,
        method="robust",
        **kwargs,
    ):
        captured_kwargs["threshold"] = threshold
        captured_kwargs["method"] = method
        captured_kwargs["roi_percentile_value"] = kwargs.get("roi_percentile_value")
        captured_kwargs["roi_top_z_include_margin"] = kwargs.get("roi_top_z_include_margin")
        captured_kwargs["br_subtracted"] = kwargs.get("br_subtracted")
        return (0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2])

    # Force CuPy import to fail -> outer except handler runs the CPU fallback.
    # Patching builtins.__import__ is the simplest way to make a conditional
    # ``import cupy`` inside detect_roi_gpu raise.
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def _import_raising_cupy(name, *args, **kwargs):
        if name == "cupy":
            raise RuntimeError("simulated GPU failure")
        return real_import(name, *args, **kwargs)

    with patch.object(roi_detection, "detect_roi_connected_components", side_effect=_fake_cpu):
        with patch("builtins.__import__", side_effect=_import_raising_cupy):
            result = roi_detection.detect_roi_gpu(
                volume,
                method="robust",
                roi_percentile_value=50.0,
                roi_top_z_include_margin=3,
                br_subtracted=True,
            )

    assert result is not None, "CPU fallback should return an ROI"
    # The outer except now preserves the caller's method and percentile (the
    # bug before this fix was that it hardcoded ``"otsu"`` and dropped
    # ``roi_percentile_value`` entirely).
    assert captured_kwargs["method"] == "robust"
    assert captured_kwargs["roi_percentile_value"] == 50.0
    assert captured_kwargs["roi_top_z_include_margin"] == 3
    assert captured_kwargs["br_subtracted"] is True
    # threshold stays None on this path because the exception fired before thr
    # was computed — the CPU fallback must recompute it consistently.
    assert captured_kwargs["threshold"] is None


@pytest.mark.unit
def test_detect_roi_smart_forwards_percentile_on_import_error():
    """``detect_roi_smart`` falls back to CPU when CuPy isn't importable and
    must forward the user's ``roi_percentile_value`` instead of dropping it.
    """
    from unittest.mock import patch

    from bfs2.segmentation import roi_detection

    volume = _make_uniform_background_with_sparse_signal(seed=5)
    captured: dict = {}

    def _fake_cpu(
        vol,
        threshold=None,
        padding=(5, 8, 8),
        min_size=100,
        method="robust",
        **kwargs,
    ):
        captured["roi_percentile_value"] = kwargs.get("roi_percentile_value")
        captured["method"] = method
        return (0, 1, 0, 1, 0, 1)

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def _import_raising_cupy(name, *args, **kwargs):
        if name == "cupy":
            raise ImportError("no cupy")
        return real_import(name, *args, **kwargs)

    with patch.object(roi_detection, "detect_roi_connected_components", side_effect=_fake_cpu):
        with patch("builtins.__import__", side_effect=_import_raising_cupy):
            roi_detection.detect_roi_smart(
                volume,
                gpu_roi_detection=True,
                method="percentile",
                roi_percentile_value=42.0,
            )

    assert captured["method"] == "percentile"
    assert captured["roi_percentile_value"] == 42.0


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

    roi = detect_roi_gpu(volume, padding=(2, 5, 5), min_size=1000)

    assert roi is not None, "GPU ROI should be detected"

    z_min, z_max, y_min, y_max, x_min, x_max = roi

    # Check bounds are valid
    assert 0 <= z_min < z_max <= volume.shape[0]
    assert 0 <= y_min < y_max <= volume.shape[1]
    assert 0 <= x_min < x_max <= volume.shape[2]


@pytest.mark.unit
def test_visualize_roi_writes_png_via_win_safe_path(tmp_path):
    """Smoke test: visualize_roi creates the roi_viz subfolder and a PNG.

    Also exercises the long-path-safe write path (mkdir / savefig / exists /
    getsize all routed through win_safe_path). On Windows this prevents
    ENOENT for paths over MAX_PATH; on POSIX win_safe_path is a no-op so the
    test still validates the wiring.
    """
    pytest.importorskip("matplotlib")
    from bfs2.segmentation.orchestrator import visualize_roi

    rng = np.random.default_rng(0)
    volume = rng.integers(0, 1000, size=(16, 32, 32), dtype=np.uint16)
    roi = (4, 12, 8, 24, 8, 24)

    visualize_roi(
        volume=volume,
        roi=roi,
        base_name="testcase_S0_C0_T0001",
        output_dir=tmp_path,
        save_binary_mask=True,
    )

    roi_viz_dir = tmp_path / "roi_viz"
    assert roi_viz_dir.is_dir(), "visualize_roi should create the roi_viz subfolder"
    png_path = roi_viz_dir / "testcase_S0_C0_T0001_roi_visualization.png"
    assert png_path.is_file(), f"Expected PNG at {png_path}"
    assert png_path.stat().st_size > 1000, "PNG should be non-trivial size"
    mask_path = roi_viz_dir / "testcase_S0_C0_T0001_roi_binary_mask.tif"
    assert mask_path.is_file(), f"Expected binary mask at {mask_path}"


# ---------------------------------------------------------------------------
# S4: ROI mask returned explicitly instead of via a thread-unsafe module global
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_roi_detection_has_no_module_global_mask():
    """The module global / accessor that concurrent batch workers could clobber
    must be gone (S4): the 2D ROI mask is now returned explicitly."""
    from bfs2.segmentation import roi_detection

    assert not hasattr(roi_detection, "get_last_roi_mask"), (
        "get_last_roi_mask must be removed (use return_mask instead)"
    )
    assert not hasattr(roi_detection, "_last_roi_mask_2d"), "module-global ROI mask must be removed"


@pytest.mark.unit
def test_detect_roi_smart_return_mask_returns_pair():
    """``detect_roi_smart(..., return_mask=True)`` returns ``(roi, mask)``.

    On the CPU connected-components path there is no GPU mask, so the second
    element is None — but callers still receive it explicitly rather than via a
    global. Without ``return_mask`` the legacy single-value return is preserved.
    """
    from unittest.mock import patch

    from bfs2.segmentation import roi_detection

    expected_roi = (0, 2, 0, 2, 0, 2)

    def _fake_cpu(vol, threshold=None, padding=(5, 8, 8), min_size=100, method="robust", **kwargs):
        return expected_roi

    volume = np.zeros((4, 8, 8), dtype=np.uint16)
    volume[1:3, 2:6, 2:6] = 5000

    with patch.object(roi_detection, "detect_roi_connected_components", side_effect=_fake_cpu):
        # CPU path (gpu_roi_detection=False)
        paired = roi_detection.detect_roi_smart(volume, gpu_roi_detection=False, return_mask=True)
        assert isinstance(paired, tuple) and len(paired) == 2
        roi, mask = paired
        assert roi == expected_roi
        assert mask is None

        # Backward compatibility: no return_mask -> single value, not a (roi, mask) pair
        single = roi_detection.detect_roi_smart(volume, gpu_roi_detection=False)
        assert single == expected_roi


@pytest.mark.unit
def test_detect_roi_gpu_return_mask_falls_back_to_none_mask_without_cupy():
    """When CuPy is unavailable, ``detect_roi_gpu(..., return_mask=True)`` returns
    the CPU-fallback ROI paired with a None mask (no global mutation)."""
    from unittest.mock import patch

    from bfs2.segmentation import roi_detection

    expected_roi = (0, 2, 0, 2, 0, 2)

    def _fake_cpu(vol, threshold=None, padding=(5, 8, 8), min_size=100, method="robust", **kwargs):
        return expected_roi

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def _import_raising_cupy(name, *args, **kwargs):
        if name == "cupy":
            raise ImportError("no cupy")
        return real_import(name, *args, **kwargs)

    volume = np.zeros((4, 8, 8), dtype=np.uint16)
    volume[1:3, 2:6, 2:6] = 5000

    with patch.object(roi_detection, "detect_roi_connected_components", side_effect=_fake_cpu):
        with patch("builtins.__import__", side_effect=_import_raising_cupy):
            result = roi_detection.detect_roi_gpu(volume, return_mask=True)

    assert isinstance(result, tuple) and len(result) == 2
    roi, mask = result
    assert roi == expected_roi
    assert mask is None


# ---------------------------------------------------------------------------
# Sibling per-channel discovery for the ROI detection source volume
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_sibling_channel_index_matches_scene_and_timepoint():
    """Channel token is parsed only when base prefix and timepoint both match."""
    from bfs2.segmentation.channel_utils import sibling_channel_index

    base, tp = "fused.ome_S0", "_T0006"
    # Same scene + timepoint: resolves.
    assert sibling_channel_index("fused.ome_S0_C1_T0006", base, tp) == 1
    assert sibling_channel_index("fused.ome_S0_C0_T0006", base, tp) == 0
    # A different timepoint must not match.
    assert sibling_channel_index("fused.ome_S0_C1_T0007", base, tp) is None
    # A different scene at the same timepoint must not match (cross-scene guard).
    assert sibling_channel_index("fused.ome_S1_C1_T0006", base, tp) is None
    # A mask output (no _C token) must not match.
    assert sibling_channel_index("fused.ome_S0_C1_T0006_cp_masks", base, tp) is None
    # Metadata-style token like _C2-1_ must not misparse.
    assert sibling_channel_index("fused.ome_S0_C2-1_T0006", base, tp) is None


@pytest.mark.unit
def test_sibling_channel_index_no_timepoint_token():
    """With an empty timepoint token, a stem ending in _C<n> resolves."""
    from bfs2.segmentation.channel_utils import sibling_channel_index

    assert sibling_channel_index("fused.ome_S0_C2", "fused.ome_S0", "") == 2
    assert sibling_channel_index("fused.ome_S0_C2_T0001", "fused.ome_S0", "") is None


@pytest.mark.unit
def test_load_volume_3d_reads_tiff(tmp_path):
    """_load_volume_3d loads a plain TIFF and squeezes to 3D (Z, Y, X)."""
    pytest.importorskip("tifffile")
    pytest.importorskip("bioio")
    import tifffile

    from bfs2.segmentation.orchestrator import _load_volume_3d

    vol = np.arange(2 * 4 * 4, dtype=np.uint16).reshape(2, 4, 4)
    path = tmp_path / "sample_S0_C1_T0001.tif"
    tifffile.imwrite(str(path), vol)

    loaded = _load_volume_3d(path)
    assert loaded.shape == (2, 4, 4)
    assert np.array_equal(loaded, vol)


@pytest.mark.unit
def test_load_volume_3d_tiff_shaped_json_description(tmp_path):
    """_load_volume_3d reads a pipeline TIFF whose ImageDescription is tifffile's
    shaped JSON (the case that made bioio-ome-tiff emit a parse warning)."""
    pytest.importorskip("tifffile")
    pytest.importorskip("bioio")
    import tifffile

    from bfs2.segmentation.orchestrator import _load_volume_3d

    vol = np.arange(2 * 4 * 4, dtype=np.uint16).reshape(2, 4, 4)
    path = tmp_path / "sample_S0_C1_T0001.tif"
    # Mirror the preprocessing writers: metadata dict -> tifffile shaped-JSON
    # description (not OME-XML), which is what tripped bioio-ome-tiff.
    tifffile.imwrite(str(path), vol, metadata={"axes": "ZYX"})

    loaded = _load_volume_3d(path)
    assert loaded.shape == (2, 4, 4)
    assert np.array_equal(loaded, vol)


@pytest.mark.unit
def test_load_volume_3d_forces_tifffile_reader(tmp_path):
    """.tif paths bypass bioio plugin discovery by passing the tifffile reader."""
    pytest.importorskip("bioio")

    from unittest.mock import patch

    from bfs2.segmentation import orchestrator

    path = tmp_path / "sample_S0_C1_T0001.tif"
    path.write_bytes(b"stub")  # not read: BioImage is stubbed below

    captured: dict = {}

    class _FakeBioImage:
        def __init__(self, _path, reader=None):
            captured["reader"] = reader
            self.data = np.zeros((2, 4, 4), dtype=np.uint16)

    with patch.object(orchestrator, "BioImage", _FakeBioImage):
        loaded = orchestrator._load_volume_3d(path)

    import bioio_tifffile

    assert captured["reader"] is bioio_tifffile.Reader
    assert loaded.shape == (2, 4, 4)


@pytest.mark.unit
def test_object_count_per_slice_area_filter():
    """Counts compact objects per slice; excludes sub-min specks and over-max blobs."""
    from bfs2.segmentation.roi_detection import _object_count_per_slice

    vol = np.full((12, 64, 64), 100.0, np.float32)
    for z in range(2, 6):
        vol[z, 20:30, 20:30] = 2000.0  # 10x10 = 100 px object (in [30, 4000])
    vol[8, 40:43, 40:43] = 2000.0  # 3x3 = 9 px speck (< 30)
    vol[10, :, :] = 2000.0  # 64x64 = 4096 px blob (> 4000)
    counts = _object_count_per_slice(vol, thr=1000.0, min_area=30, max_area=4000, use_gpu=False)
    assert list(counts[2:6]) == [1, 1, 1, 1]
    assert counts[8] == 0  # speck too small
    assert counts[10] == 0  # blob too big
    assert counts[0] == 0


@pytest.mark.unit
def test_object_count_per_slice_ignores_use_gpu():
    """Object-count runs on CPU regardless of use_gpu (the cupyx.ndimage path caused a
    cudaErrorIllegalAddress on Blackwell), and use_gpu=True must match use_gpu=False on a
    multi-slice, multi-object volume."""
    from bfs2.segmentation.roi_detection import _object_count_per_slice

    vol = np.full((40, 96, 96), 100.0, np.float32)
    for z in range(5, 30):
        vol[z, 10:22, 10:22] = 2000.0  # 12x12 compact object per slice (in [30, 4000])
    vol[35, :, :] = 2000.0  # full-frame blob (> max_area, excluded)

    cpu = _object_count_per_slice(vol, thr=1000.0, min_area=30, max_area=4000, use_gpu=False)
    gpu = _object_count_per_slice(vol, thr=1000.0, min_area=30, max_area=4000, use_gpu=True)
    assert list(gpu) == list(cpu)
    assert list(gpu[5:30]) == [1] * 25
    assert gpu[35] == 0


@pytest.mark.unit
def test_object_count_z_bounds_combines_channels_and_pads():
    """Z-extent = last slice with any object, combined (max) across volumes; pad extends."""
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    a = np.full((12, 64, 64), 100.0, np.float32)
    b = np.full((12, 64, 64), 100.0, np.float32)
    for z in range(3, 7):
        a[z, 20:30, 20:30] = 2000.0  # channel a: slices 3-6
    for z in range(5, 9):
        b[z, 20:30, 20:30] = 2000.0  # channel b: slices 5-8
    assert _object_count_z_bounds([a, b], 30, 4000, 1, use_gpu=False, pad=0) == (3, 9)  # union 3..8
    assert _object_count_z_bounds([a, b], 30, 4000, 1, use_gpu=False, pad=2) == (1, 11)


@pytest.mark.unit
def test_object_count_z_bounds_none_when_no_objects():
    """Returns None when no slice has a countable object."""
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    vol = np.full((10, 64, 64), 100.0, np.float32)
    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False) is None


@pytest.mark.unit
def test_object_count_z_bounds_combines_channels_for_z_extent():
    """The Z-extent is the union (max count per slice) across channels, so an object present in
    only the second channel still extends the bound — the multi-channel behaviour the batch path
    was missing."""
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    a = np.full((12, 64, 64), 100.0, np.float32)
    b = np.full((12, 64, 64), 100.0, np.float32)
    for z in range(2, 5):
        a[z, 20:32, 20:32] = 3000.0  # channel a: slices 2-4
    for z in range(7, 10):
        b[z, 20:32, 20:32] = 3000.0  # channel b: slices 7-9 (deeper)
    # channel a alone stops at ~4; both channels reach ~9
    assert _object_count_z_bounds([a], 30, 4000, 1, use_gpu=False, pad=0)[1] <= 6
    assert _object_count_z_bounds([a, b], 30, 4000, 1, use_gpu=False, pad=0)[1] >= 10


@pytest.mark.unit
def test_detect_xy_bbox_mip_otsu_bounds_tissue_ignoring_scatter():
    """The MIP-Otsu XY detector bounds the compact tissue region and ignores sparse bright
    scatter specks (the 8806 failure mode) — so the box is NOT blown up to the full frame."""
    from bfs2.segmentation.roi_detection import detect_xy_bbox_mip_otsu

    vol = np.full((20, 400, 400), 30.0, np.float32)  # background
    vol[:, 100:300, 120:280] = 400.0  # compact "tissue" block, dim-ish, spans all Z
    # sparse bright scatter specks near the frame corners (brighter than tissue, but tiny)
    for yy, xx in [(8, 8), (10, 388), (390, 12), (388, 390)]:
        vol[:, yy : yy + 2, xx : xx + 2] = 2500.0

    box = detect_xy_bbox_mip_otsu(vol, use_gpu=False)
    assert box is not None
    y0, y1, x0, x1 = box
    # tightly bounds the tissue block (within a small morphology tolerance), NOT the corners
    assert 88 <= y0 <= 112 and 288 <= y1 <= 312
    assert 108 <= x0 <= 132 and 268 <= x1 <= 292
    # corner specks were excluded (box does not reach the frame edges)
    assert y0 > 50 and x0 > 50 and y1 < 350 and x1 < 350


@pytest.mark.unit
def test_detect_xy_bbox_mip_otsu_returns_none_on_blank():
    """A flat (no-signal) volume yields no stretch range, so the detector returns None."""
    from bfs2.segmentation.roi_detection import detect_xy_bbox_mip_otsu

    assert detect_xy_bbox_mip_otsu(np.zeros((10, 64, 64), np.float32), use_gpu=False) is None


@pytest.mark.unit
def test_otsu_threshold_stretched_separates_bimodal():
    """Otsu on a 0..255 bimodal image lands between the two modes."""
    from bfs2.segmentation.roi_detection import _otsu_threshold_stretched

    s = np.concatenate([np.full(5000, 20.0), np.full(5000, 200.0)]).reshape(100, 100)
    thr = _otsu_threshold_stretched(s, np)
    # thr in [20, 200): `s > thr` then keeps only the high mode (correct separation)
    assert 20 <= thr < 200
    assert (s > thr).sum() == 5000
