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


def _hazy_z_profile() -> np.ndarray:
    """Per-slice signal profile matching the logged stats for 3500008558 scene 3.

    Object over Z 0-70 shaped like that scene's real object-count profile, on a haze floor
    present on every plane. The flat adaptive cutoff lands under the floor, so all 153
    slices pass and the "extent" is the whole stack.
    """
    obj = np.array(_REAL_Z_COUNTS[:71], float)
    floor = 0.055
    profile = np.full(153, floor)
    profile[:71] = floor + (obj / obj.max()) * (0.321 - floor)
    profile[71:] += np.linspace(0.004, -0.004, 82)  # mild haze drift, never reaches zero
    return profile


@pytest.mark.unit
def test_flat_threshold_z_bounds_falls_back_when_cutoff_passes_everything():
    """Regression: a flat Z cutoff below the background floor must not mean "no crop".

    The cutoff is 10% of the p75 TISSUE signal and never measures the background, so on a
    hazy stack every plane clears it and the extent is the full stack by construction --
    logged as `Adaptive Z threshold=2.65%, passing=153/153 slices` -> `Z[0:153]`.
    """
    from bfs2.segmentation.roi_detection import (
        _compute_adaptive_z_threshold,
        _dominant_signal_run,
        _flat_threshold_z_bounds,
    )

    profile = _hazy_z_profile()
    passing = profile > _compute_adaptive_z_threshold(profile)
    assert passing.all()  # the cutoff discriminates nothing — the precondition for the bug
    assert _dominant_signal_run(passing, profile, max_gap=3) == (0, 153)  # what it used to return

    z0, z1 = _flat_threshold_z_bounds(profile)
    assert z0 == 0
    assert 60 <= z1 <= 80  # terminates at the object (Z 0-70), not the stack


@pytest.mark.unit
def test_flat_threshold_z_bounds_keeps_a_stack_the_object_really_fills():
    """The fallback must not trim a tight acquisition where tissue reaches both ends."""
    from bfs2.segmentation.roi_detection import _flat_threshold_z_bounds

    profile = 0.30 - 0.05 * np.cos(np.linspace(0, np.pi, 153))
    assert _flat_threshold_z_bounds(profile) == (0, 153)


@pytest.mark.unit
def test_flat_threshold_z_bounds_unchanged_when_cutoff_already_discriminates():
    """A profile that reaches zero is resolved by the flat cutoff, and must be untouched."""
    from bfs2.segmentation.roi_detection import (
        _compute_adaptive_z_threshold,
        _dominant_signal_run,
        _flat_threshold_z_bounds,
    )

    profile = np.concatenate([np.zeros(30), np.linspace(0.02, 0.30, 40), np.linspace(0.30, 0.02, 40), np.zeros(43)])
    passing = profile > _compute_adaptive_z_threshold(profile)
    assert not passing.all()
    expected = _dominant_signal_run(passing, profile, max_gap=max(2, len(profile) // 40))
    assert _flat_threshold_z_bounds(profile) == expected


@pytest.mark.unit
def test_flat_threshold_z_bounds_returns_none_when_nothing_passes():
    """No signal anywhere -> None, so the caller keeps its existing fallback."""
    from bfs2.segmentation.roi_detection import _flat_threshold_z_bounds

    assert _flat_threshold_z_bounds(np.zeros(40)) is None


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


# Per-slice occupancy the GPU ROI's flat Z cutoff saw on the published Fig 2 stack F2-H-S12 (ds2,
# 143 planes, recomputed from the reference input; the recomputed ROI equals the logged one). The
# spheroid fills planes 2-75; planes 119-143 are a bright full-frame haze slab whose occupancy
# reaches 99.9%. Keeping only the strongest run kept the slab and dropped the spheroid.
_F2_H_S12_Z_PROFILE = [
    0.0, 0.0001, 0.0126, 0.0254, 0.0388, 0.0516, 0.0641, 0.0762, 0.0878, 0.096, 0.0998, 0.0993,
    0.0967, 0.0901, 0.0868, 0.0855, 0.0839, 0.0835, 0.0813, 0.077, 0.0765, 0.0799, 0.0872, 0.092,
    0.0937, 0.0928, 0.0893, 0.0876, 0.0869, 0.0868, 0.0871, 0.0864, 0.0865, 0.0853, 0.0824, 0.0827,
    0.0855, 0.0875, 0.0893, 0.0915, 0.0905, 0.0877, 0.0856, 0.083, 0.08, 0.0784, 0.0754, 0.0752,
    0.0749, 0.077, 0.0818, 0.081, 0.0803, 0.0809, 0.081, 0.0824, 0.0882, 0.0939, 0.094, 0.0934,
    0.0936, 0.095, 0.0956, 0.09, 0.0849, 0.0789, 0.0696, 0.059, 0.0486, 0.0394, 0.0353, 0.0307,
    0.0237, 0.018, 0.013, 0.0086, 0.0046, 0.0028, 0.0018, 0.0006, 0.0007, 0.0002, 0.0002, 0.0001,
    0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0001, 0.0003, 0.0005, 0.0006, 0.0003, 0.0056, 0.0066, 0.0248,
    0.0259, 0.0568, 0.0725, 0.1292, 0.2017, 0.2478, 0.4382, 0.4342, 0.5377, 0.6338, 0.6455, 0.6962,
    0.7343, 0.7524, 0.8097, 0.8494, 0.8978, 0.9387, 0.9579, 0.9913, 0.9963, 0.9984, 0.9993,
]  # fmt: skip


@pytest.mark.unit
def test_dominant_signal_run_keeps_a_second_layer_beyond_the_gap_debounce():
    """Two equal cell layers separated by more than ``max_gap`` empty planes must both be kept."""
    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.zeros(200, dtype=bool)
    above[30:80] = True
    above[100:150] = True  # 20 empty planes between the layers, max_gap is 5
    weights = above * 0.2

    assert _dominant_signal_run(above, weights, max_gap=5) == (30, 150)


@pytest.mark.unit
def test_dominant_signal_run_keeps_a_weaker_layer_above_the_keep_share():
    """A layer with half the signal of the strongest is a layer, not debris."""
    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.zeros(200, dtype=bool)
    above[30:80] = True
    above[100:150] = True
    weights = np.where(np.arange(200) < 90, 0.2, 0.1) * above

    assert _dominant_signal_run(above, weights, max_gap=5) == (30, 150)


@pytest.mark.unit
def test_dominant_signal_run_warns_when_it_discards_a_substantial_run(caplog):
    """A discarded run between the warn and keep shares is reported; a debris speck is not."""
    import logging

    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.zeros(200, dtype=bool)
    above[30:80] = True
    above[100:105] = True  # 5 slices at the same occupancy: 10% of the main run
    above[180:181] = True  # 1 slice: 2%
    weights = above * 0.2

    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.roi_detection"):
        assert _dominant_signal_run(above, weights, max_gap=5) == (30, 80)
    warnings = [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "discarding z-run" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "Z[100:105]" in warnings[0] and "10.0%" in warnings[0]
    assert any("Z[180:181]" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)


@pytest.mark.unit
def test_dominant_signal_run_does_not_extend_into_glow_rising_to_the_stack_end(caplog):
    """Out-of-focus glow above the specimen (occupancy rising to the last plane) stays out, with a warning.

    Shape of F3-L-S02: the glow run carried 92% of the specimen run's signal, so signal share alone
    would have added 24 empty planes to a published ROI.
    """
    import logging

    from bfs2.segmentation.roi_detection import _dominant_signal_run

    weights = np.zeros(153)
    weights[2:86] = 0.2
    weights[129:153] = np.linspace(0.07, 1.0, 24)
    above = weights > 0.03

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.roi_detection"):
        assert _dominant_signal_run(above, weights, max_gap=3) == (2, 86)
    assert any("Z[129:153]" in r.getMessage() and "glow" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
def test_dominant_signal_run_keeps_a_flat_layer_that_touches_the_stack_end():
    """Touching the first plane is not glow by itself: a steady layer there is kept."""
    from bfs2.segmentation.roi_detection import _dominant_signal_run

    above = np.zeros(120, dtype=bool)
    above[0:20] = True
    above[50:90] = True
    weights = above * 0.2

    assert _dominant_signal_run(above, weights, max_gap=3) == (0, 90)


@pytest.mark.unit
def test_flat_threshold_z_bounds_keeps_the_specimen_below_a_brighter_haze_slab():
    """Regression (F2-H-S12): the spheroid must stay inside the Z bounds, not only the haze slab."""
    from bfs2.segmentation.roi_detection import _flat_threshold_z_bounds

    profile = np.asarray(_F2_H_S12_Z_PROFILE)
    assert len(profile) == 143

    z0, z1 = _flat_threshold_z_bounds(profile)

    assert z0 <= 3 and z1 == 143  # spheroid (planes 2-75) and the slab (119-143)


def _two_layer_volume(gap: int) -> np.ndarray:
    """Two identical layers of bright blobs on a smooth, denoised-like background."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(3)
    nz, ny, nx = 160, 96, 96
    signal = np.zeros((nz, ny, nx), np.float32)
    z0 = 20
    z1 = z0 + 30
    for layer_start in (z0, z1 + gap):
        for _ in range(25):
            zc = int(rng.integers(layer_start + 4, layer_start + 26))
            yc, xc = (int(v) for v in rng.integers(16, 80, size=2))
            signal[zc - 4 : zc + 5, yc - 5 : yc + 6, xc - 5 : xc + 6] = 800.0
    noise = ndi.gaussian_filter(rng.normal(0, 6.0, size=signal.shape).astype(np.float32), 2.0) * 4.0
    return np.clip(100.0 + ndi.gaussian_filter(signal, 1.0) + noise, 0, 65535).astype(np.uint16)


@pytest.mark.unit
def test_cpu_roi_with_an_extra_z_channel_keeps_both_layers():
    """End to end through the CPU ROI path: the extra-channel Z recompute must not drop a layer.

    With a z_extra volume the CPU path recomputes Z with the flat cutoff, which kept one run
    only, so the upper layer (20 empty planes above the lower one) fell outside the ROI.
    """
    from bfs2.segmentation.roi_detection import detect_roi_connected_components

    vol = _two_layer_volume(gap=20)
    extra = (vol.astype(np.float32) * 0.7).astype(np.uint16)

    roi = detect_roi_connected_components(vol, method="robust", padding=(0, 0, 0), z_extra_volumes=[extra])

    assert roi is not None
    assert roi[0] <= 20 and roi[1] >= 100  # lower layer starts at 20, upper layer ends at 100


# Per-slice occupancy on the published Fig 2 stack F2-H-S11 (ds2, 119 planes, recomputed from the
# reference input). The specimen holds ~5-8% occupancy over planes 4-106; out-of-focus glow then
# rises to 81% at the top plane. The edge-aware phase measured its threshold against that glow and
# kept only Z[90:119].
_F2_H_S11_Z_PROFILE = [
    0.0039, 0.0054, 0.0106, 0.0196, 0.0315, 0.0453, 0.0546, 0.0598, 0.0675, 0.0708, 0.0719, 0.0728,
    0.075, 0.0775, 0.0752, 0.0738, 0.0732, 0.0737, 0.0732, 0.073, 0.0733, 0.0723, 0.0717, 0.0721,
    0.0723, 0.072, 0.0733, 0.0727, 0.0727, 0.0727, 0.0744, 0.0757, 0.0751, 0.0753, 0.0749, 0.0737,
    0.0726, 0.0719, 0.0707, 0.0691, 0.0677, 0.067, 0.0676, 0.0673, 0.0661, 0.0656, 0.0667, 0.0658,
    0.0651, 0.0634, 0.0633, 0.0623, 0.0614, 0.0616, 0.0599, 0.0581, 0.0557, 0.0553, 0.0533, 0.0529,
    0.0529, 0.052, 0.051, 0.0508, 0.0516, 0.0526, 0.0536, 0.0537, 0.055, 0.0562, 0.059, 0.0583,
    0.0628, 0.0606, 0.0622, 0.069, 0.0662, 0.07, 0.0793, 0.076, 0.0796, 0.0821, 0.0876, 0.0909,
    0.0991, 0.1007, 0.1085, 0.1126, 0.1212, 0.1252, 0.1371, 0.1483, 0.1613, 0.1687, 0.1893, 0.196,
    0.2202, 0.2349, 0.2653, 0.28, 0.3073, 0.3168, 0.3556, 0.3683, 0.4017, 0.4383, 0.4778, 0.4233,
    0.4477, 0.4901, 0.5251, 0.5688, 0.6103, 0.6518, 0.6771, 0.7275, 0.7508, 0.7878, 0.8097,
]  # fmt: skip


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_keeps_the_specimen_below_top_edge_glow(caplog):
    """Regression (F2-H-S11): glow in the preserved top edge must not move z0 into the glow."""
    import logging

    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.asarray(_F2_H_S11_Z_PROFILE)
    assert len(profile) == 119

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.roi_detection"):
        z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert z0 <= 5 and z1 == 119
    assert any("preserved top edge" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_keeps_bottom_specimen_under_synthetic_glow():
    """A dim plateau (the specimen) under a glow ramp to the top plane keeps the plateau."""
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    profile = np.concatenate([np.linspace(0.005, 0.06, 6), np.full(90, 0.06), np.linspace(0.07, 0.9, 24)])

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert z0 <= 6 and z1 == len(profile)


@pytest.mark.unit
def test_find_z_bounds_from_signal_profile_still_trims_floor_under_tissue_at_the_top():
    """Tissue reaching the top plane over a few floor slices: the edge-aware trim is unchanged."""
    from bfs2.segmentation.roi_detection import _find_z_bounds_from_signal_profile

    floor = np.full(8, 0.05)
    tissue = np.linspace(0.08, 0.6, 92)
    profile = np.concatenate([floor, tissue])

    z0, z1 = _find_z_bounds_from_signal_profile(profile, dropoff_fraction=0.05)

    assert z0 >= 4 and z1 == len(profile)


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
    """.tif paths bypass bioio plugin discovery by passing the tifffile reader (seg_memfix read off)."""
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
def test_load_volume_3d_reads_tiffs_without_bioio_plugin_discovery(tmp_path, monkeypatch):
    """seg_memfix read: .tif paths go to read_tiff_volume, so bioio never probes bioio-ome-tiff for them."""
    from unittest.mock import patch

    monkeypatch.setenv("BFS_SEG_MEMFIX", "read")

    from bfs2.segmentation import orchestrator
    from bfs2.tracking import file_utils

    path = tmp_path / "sample_S0_C1_T0001.tif"
    path.write_bytes(b"stub")  # not read: read_tiff_volume is stubbed below

    captured: dict = {}

    def _fake_read(p):
        captured["path"] = p
        return np.zeros((2, 4, 4), dtype=np.uint16)

    def _no_bioimage(*_a, **_k):
        raise AssertionError("BioImage must not be used for a TIFF")

    with patch.object(file_utils, "read_tiff_volume", _fake_read), patch.object(orchestrator, "BioImage", _no_bioimage):
        loaded = orchestrator._load_volume_3d(path)

    assert captured["path"] == path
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


def _low_contrast_hazy_volume() -> np.ndarray:
    """A low-contrast stack: smooth haze on every slice, real objects only on Z 6..13.

    Mirrors the failure seen on 3500008558 — modal-stretched signal range well under 100
    (so ``calculate_robust_threshold`` takes its adaptive low-contrast branch), and haze
    that is spatially smooth enough to form 30-4000 px connected components once the
    threshold drops into it. Deterministic seed so the assertions below are stable.
    """
    from scipy import ndimage as ndi

    rng = np.random.default_rng(0)
    haze = ndi.gaussian_filter(rng.random((24, 128, 128)).astype(np.float32), sigma=4)
    vol = 100.0 + 10.0 * (haze - haze.min()) / (haze.max() - haze.min())
    for z in range(6, 14):
        for oy in range(24, 104, 20):
            for ox in range(24, 104, 20):
                vol[z, oy : oy + 12, ox : ox + 12] += 40.0 + rng.normal(0.0, 10.0)
    return vol.astype(np.float32)


def _tapering_colony_volume() -> np.ndarray:
    """A NOT-low-contrast stack whose real foreground is ~13%: compact objects on Z 4..20,
    brightness tapering toward the Z edges. The ordinary colony case that any tightening of
    ``max_foreground_fraction`` breaks — the 8%-cap attempt rejected the true bg/fg valley
    here and picked a threshold inside the objects' bright core."""
    rng = np.random.default_rng(7)
    vol = rng.normal(1200, 25, (24, 128, 128)).astype(np.float32)
    for z in range(4, 21):
        taper = max(1.0 - abs(z - 12) / 12.0, 0.15)
        for oy in range(20, 110, 18):
            for ox in range(20, 110, 18):
                vol[z, oy : oy + 11, ox : ox + 11] += 8000.0 * taper
    return vol


@pytest.mark.unit
def test_object_count_threshold_excludes_adaptive_low_contrast_percentiles():
    """The object-count threshold must not use the adaptive low-contrast percentiles.

    On a low-contrast stack ``calculate_robust_threshold``'s adaptive branch wins with the
    85th percentile — 15% of every voxel foreground — which makes the per-slice count
    nonzero everywhere. ``_object_count_threshold`` suppresses that one branch.
    """
    from bfs2.segmentation.roi_detection import _object_count_threshold, calculate_robust_threshold

    vol = _low_contrast_hazy_volume()

    # The volume must actually trip the low-contrast branch, or this proves nothing.
    _, xy_method, xy_debug = calculate_robust_threshold(vol, verbose=False)
    assert xy_debug["low_contrast_detected"] is True
    assert xy_method == "low_contrast_percentile"

    _, obj_method, obj_debug = calculate_robust_threshold(vol, verbose=False, low_contrast_percentiles=False)
    assert obj_debug["low_contrast_detected"] is True  # still detected...
    assert "low_contrast_percentile" not in [name for name, _thr, _frac in obj_debug["candidates"]]
    assert obj_method != "low_contrast_percentile"  # ...but never offered

    thr, method = _object_count_threshold(vol)
    assert thr > 105.0  # above the haze (mode ~100), not the 85th percentile of it
    assert method == obj_method


@pytest.mark.unit
def test_object_count_threshold_unchanged_when_contrast_is_normal():
    """``low_contrast_percentiles=False`` is inert unless the low-contrast branch fires.

    This is the whole safety argument for the fix: it suppresses one conditional branch
    rather than moving a foreground-fraction bound, so no normal-contrast volume can see
    a different threshold. The earlier 8%-cap attempt failed exactly here.
    """
    from bfs2.segmentation.roi_detection import _object_count_threshold, calculate_robust_threshold

    vol = _tapering_colony_volume()

    baseline_thr, baseline_method, debug = calculate_robust_threshold(vol, verbose=False)
    assert debug.get("low_contrast_detected", False) is False
    assert float((vol > 2000).mean()) > 0.08  # foreground above the cap the 8% attempt used

    thr, method = _object_count_threshold(vol)
    assert (thr, method) == (baseline_thr, baseline_method)


@pytest.mark.unit
def test_object_count_z_bounds_keeps_full_extent_of_a_tapering_colony():
    """Regression for the 8%-cap attempt: a high-foreground object must not collapse.

    With the cap, ``gap_detection``/``otsu`` were excluded and the fixed p97 safety
    percentile won, landing inside the bright core — the extent shrank to a plane or two
    and ``crop_min_roi_z`` silently re-expanded it to a centred 10-plane crop, discarding
    real object slices at both ends with no warning.
    """
    from bfs2.segmentation.roi_detection import _object_count_z_bounds, calculate_robust_threshold

    vol = _tapering_colony_volume()

    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0) == (4, 21)

    # Pin why it would have failed, so this test keeps meaning if the approach changes.
    capped, _method, _debug = calculate_robust_threshold(
        vol, max_foreground_fraction=0.08, target_foreground_fraction=0.02, verbose=False
    )
    assert capped > 5000.0  # inside the objects, not at the background/foreground valley


@pytest.mark.unit
def test_object_count_z_bounds_terminates_on_low_contrast_volume():
    """Regression: the Z extent must stop at the objects, not run the whole stack.

    With the XY-tuned threshold the per-slice count never fell to zero — haze specks
    were counted on every slice — so the object-count override handed back the full
    range and ``crop_z_stop`` was always the last plane.
    """
    from bfs2.segmentation.roi_detection import (
        _object_count_per_slice,
        _object_count_z_bounds,
        calculate_optimal_threshold,
    )

    vol = _low_contrast_hazy_volume()

    # The old threshold source still counts objects on every slice — the bug is real.
    stale_counts = _object_count_per_slice(
        vol, float(calculate_optimal_threshold(vol, method="robust")), 30, 4000, use_gpu=False
    )
    assert (stale_counts > 0).all()

    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0) == (6, 14)


# Real per-slice object counts from 3500008558_20260424_40X_3_5 scene 3 (153 planes, two
# Z-detect channels, thresholds 114/113), captured via BFS_CROP_DIAG_DIR. The object occupies
# Z 0-70 at 8-78 objects/slice; the 82 planes past it are empty apart from a stray 1-4 objects
# on 23 of them — including plane 152, which alone extended the extent to the whole stack.
_REAL_Z_COUNTS = [
    59,
    35,
    47,
    67,
    62,
    69,
    78,
    76,
    71,
    55,
    44,
    45,
    59,
    53,
    63,
    63,
    56,
    48,
    40,
    38,
    34,
    25,
    27,
    24,
    27,
    19,
    19,
    28,
    29,
    29,
    33,
    31,
    36,
    26,
    29,
    21,
    26,
    26,
    18,
    41,
    38,
    46,
    70,
    55,
    70,
    56,
    57,
    52,
    63,
    49,
    45,
    40,
    41,
    48,
    62,
    45,
    42,
    48,
    39,
    43,
    33,
    36,
    39,
    25,
    30,
    21,
    14,
    20,
    10,
    8,
    3,
    0,
    1,
    0,
    0,
    1,
    0,
    2,
    2,
    0,
    3,
    0,
    0,
    0,
    0,
    3,
    0,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    1,
    4,
    3,
    0,
    0,
    1,
    3,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    0,
    3,
    0,
    0,
    0,
    0,
    0,
    2,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
]


def _bounds_from_counts(counts, monkeypatch, **kwargs):
    """Drive the real ``_object_count_z_bounds`` from a known per-slice count profile."""
    import bfs2.segmentation.roi_detection as roi

    counts = np.asarray(counts, np.int32)
    monkeypatch.setattr(roi, "_object_count_threshold", lambda vol: (114.0, "otsu"))
    monkeypatch.setattr(roi, "_object_count_per_slice", lambda *a, **k: counts)
    volume = np.zeros((len(counts), 4, 4), np.float32)
    return roi._object_count_z_bounds([volume], 30, 4000, 1, use_gpu=False, **kwargs)


@pytest.mark.unit
def test_object_count_z_bounds_stops_at_the_object_on_real_counts(monkeypatch):
    """Regression on real data: a stray object on the last plane must not defeat the crop.

    ``min_count=1`` alone made the extent the entire 153-plane stack because 23 of the 82
    empty planes still yielded 1-4 objects. The relative floor keeps the object's own
    Z 0-70 block (plus pad=4) and discards the tail.
    """
    assert len(_REAL_Z_COUNTS) == 153

    without_frac = _bounds_from_counts(_REAL_Z_COUNTS, monkeypatch, pad=4, min_count_frac=0.0)
    assert without_frac == (0, 153)  # the shipped behaviour: no Z crop at all

    assert _bounds_from_counts(_REAL_Z_COUNTS, monkeypatch, pad=4, min_count_frac=0.10) == (0, 74)


@pytest.mark.unit
@pytest.mark.parametrize("frac,expected", [(0.08, (0, 74)), (0.10, (0, 74)), (0.12, (0, 73)), (0.15, (0, 72))])
def test_object_count_min_count_frac_is_not_finely_tuned(frac, expected, monkeypatch):
    """The bound is flat across the neighbourhood of the default, so 0.10 is not overfit
    to one dataset — anything from 0.08 to 0.15 lands within two planes of the same answer."""
    assert _bounds_from_counts(_REAL_Z_COUNTS, monkeypatch, pad=4, min_count_frac=frac) == expected


@pytest.mark.unit
def test_object_count_min_count_frac_degrades_to_min_count_when_sparse(monkeypatch):
    """A sparse field must not be erased by the relative floor.

    With few objects per slice, ``ceil(frac * peak)`` falls to 1 and the behaviour is exactly
    the absolute ``min_count`` — the reason the floor is relative rather than a bigger constant.
    """
    sparse = [0, 0, 2, 3, 2, 1, 0, 0]  # peak 3 -> ceil(0.10 * 3) == 1
    assert _bounds_from_counts(sparse, monkeypatch, pad=0, min_count_frac=0.10) == (2, 6)
    assert _bounds_from_counts(sparse, monkeypatch, pad=0, min_count_frac=0.0) == (2, 6)


@pytest.mark.unit
def test_object_count_diag_dumps_stats_only_by_default(tmp_path, monkeypatch):
    """The dump must be small enough to actually move around.

    Embedding the input volumes is ~1.2 GB per channel on a real 153 x 1952 x 1952 stack,
    so the volumes are opt-in and the default payload is the counts/thresholds only.
    """
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    monkeypatch.setenv("BFS_CROP_DIAG_DIR", str(tmp_path))
    monkeypatch.delenv("BFS_CROP_DIAG_VOLUMES", raising=False)

    vol = np.full((12, 64, 64), 100.0, np.float32)
    for z in range(3, 7):
        vol[z, 20:32, 20:32] = 3000.0
    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0, diag_tag="f_S0") == (3, 7)

    dump = np.load(tmp_path / "f_S0.npz")
    assert "vol0" not in dump.files
    assert list(dump["counts"]) == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert (int(dump["z0"]), int(dump["z1"])) == (3, 7)
    assert dump["thr0"].shape == (12,)

    monkeypatch.setenv("BFS_CROP_DIAG_VOLUMES", "1")
    _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0, diag_tag="f_S1")
    full = np.load(tmp_path / "f_S1.npz")
    assert full["vol0"].shape == vol.shape
    assert full["vol0"].dtype == np.uint16


@pytest.mark.unit
def test_crop_diag_dir_resolves_relative_paths_against_the_project(tmp_path, monkeypatch):
    """A relative BFS_CROP_DIAG_DIR lands under the project root, not the launch directory.

    The Streamlit GUI's working directory is wherever the app happened to be started
    from, so a bare relative path would scatter dumps outside the project.
    """
    from bfs2.preprocessing.crop import crop_diag_dir

    monkeypatch.delenv("BFS_CROP_DIAG_DIR", raising=False)
    assert crop_diag_dir({"project_root": str(tmp_path)}) is None  # unset -> disabled

    monkeypatch.setenv("BFS_CROP_DIAG_DIR", "crop_diag")
    assert crop_diag_dir({"project_root": str(tmp_path)}) == str(tmp_path / "crop_diag")
    assert crop_diag_dir({"_project_root": str(tmp_path)}) == str(tmp_path / "crop_diag")
    assert crop_diag_dir({}) == "crop_diag"  # no project configured -> relative to cwd
    assert crop_diag_dir(None) == "crop_diag"

    absolute = str(tmp_path / "elsewhere")
    monkeypatch.setenv("BFS_CROP_DIAG_DIR", absolute)
    assert crop_diag_dir({"project_root": "/some/other/project"}) == absolute


@pytest.mark.unit
def test_object_count_diag_pairs_each_volume_with_its_own_threshold(tmp_path, monkeypatch):
    """A volume whose threshold could not be computed must not shift the dump's indices.

    The dump zips volumes against per-volume thresholds positionally. Skipping a volume
    without dropping it from that list paired ``vol{i}`` with another channel's threshold
    and silently discarded the last channel — and the dump exists to replay the Z extent
    offline, so a mismatched threshold there is worse than no dump at all.
    """
    import bfs2.segmentation.roi_detection as roi

    monkeypatch.setenv("BFS_CROP_DIAG_DIR", str(tmp_path))
    monkeypatch.setenv("BFS_CROP_DIAG_VOLUMES", "1")

    skipped = np.zeros((6, 8, 8), np.float32)  # first channel yields no threshold
    kept = np.full((6, 8, 8), 100.0, np.float32)
    kept[2:5, 2:6, 2:6] = 3000.0

    monkeypatch.setattr(roi, "_object_count_threshold", lambda v: (None, "failed") if v is skipped else (500.0, "otsu"))
    assert roi._object_count_z_bounds([skipped, kept], 4, 4000, 1, use_gpu=False, pad=0, diag_tag="pair") == (2, 5)

    dump = np.load(tmp_path / "pair.npz")
    assert "vol1" not in dump.files  # only the one kept volume was dumped
    assert np.array_equal(dump["vol0"], kept.astype(np.uint16))  # ...and it is the RIGHT one
    assert float(dump["thr0"][0]) == 500.0


@pytest.mark.unit
def test_object_count_diag_is_noop_without_the_env_var(tmp_path, monkeypatch):
    """No env var, no files — the diagnostic must cost nothing when unused."""
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    # Point at tmp_path first and prove a dump WOULD land there, then unset. Asserting an
    # empty tmp_path after merely deleting the variable proves nothing: the dump never had
    # a reason to touch that directory, so the assertion would hold even with the guard
    # removed.
    monkeypatch.setenv("BFS_CROP_DIAG_DIR", str(tmp_path))
    vol = np.full((12, 64, 64), 100.0, np.float32)
    vol[3:7, 20:32, 20:32] = 3000.0
    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0, diag_tag="armed") == (3, 7)
    assert [p.name for p in tmp_path.iterdir()] == ["armed.npz"]

    monkeypatch.delenv("BFS_CROP_DIAG_DIR")
    assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0, diag_tag="f_S0") == (3, 7)
    assert [p.name for p in tmp_path.iterdir()] == ["armed.npz"]  # nothing new written


@pytest.mark.unit
def test_object_count_z_bounds_warns_when_extent_covers_the_full_stack(caplog):
    """A Z extent covering the whole stack is a non-detection and must say so loudly.

    Silence here is what made ``crop_z_stop`` land on the last plane look like a
    configuration choice instead of a failed threshold.
    """
    import logging

    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    vol = np.full((8, 64, 64), 100.0, np.float32)
    vol[:, 20:32, 20:32] = 3000.0  # a countable object on every slice

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.roi_detection"):
        assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0) == (0, 8)
    assert "covers the FULL stack" in caplog.text


@pytest.mark.unit
def test_object_count_z_bounds_warns_when_pad_fills_the_stack(caplog):
    """The warning keys on the RETURNED bounds, so ``pad`` cannot hide a non-detection.

    ``crop.py`` ships ``crop_z_obj_pad=4``. Keying on the raw first/last detected slice
    stayed silent whenever the count only zeroed out on the outermost few slices — the
    padded extent was still the whole stack, i.e. exactly the "no Z crop" outcome the
    warning exists for.
    """
    import logging

    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    vol = np.full((20, 64, 64), 100.0, np.float32)
    for z in range(2, 18):  # clear on Z 0-1 and 18-19 only, i.e. within pad=4 of both ends
        vol[z, 20:32, 20:32] = 3000.0

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.roi_detection"):
        assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=4) == (0, 20)
    assert "covers the FULL stack" in caplog.text


@pytest.mark.unit
def test_object_count_z_bounds_logs_info_not_warning_when_extent_terminates(caplog):
    """A real sub-range is an INFO line, not a warning.

    Captures at INFO so the else-branch is actually asserted — capturing only WARNING
    would pass even if that branch were deleted.
    """
    import logging

    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    vol = np.full((12, 64, 64), 100.0, np.float32)
    for z in range(3, 7):
        vol[z, 20:32, 20:32] = 3000.0

    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.roi_detection"):
        assert _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0) == (3, 7)
    assert "Object-count Z-extent: Z[3:7] of 12" in caplog.text
    assert "first=3 last=6" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.unit
def test_detect_xy_bbox_mip_otsu_passes_brute_force_to_morphology(monkeypatch):
    """Morphology must be called with ``brute_force=True``.

    cupyx's ``_binary_erosion`` raises ``NotImplementedError("only brute_force iteration
    has been implemented")`` for a center-true structure with ``iterations > 1``, so
    without the flag every GPU call fell back to scipy morphology over a full-frame MIP,
    once per scene. Cannot be exercised on CI (no GPU), so pin the argument instead.
    """
    import scipy.ndimage as sp_nd

    from bfs2.segmentation.roi_detection import detect_xy_bbox_mip_otsu

    seen = []
    for name in ("binary_closing", "binary_opening"):
        original = getattr(sp_nd, name)

        def spy(mask, *args, _original=original, _name=name, **kwargs):
            seen.append((_name, kwargs.get("brute_force")))
            return _original(mask, *args, **kwargs)

        monkeypatch.setattr(sp_nd, name, spy)

    vol = np.full((8, 200, 200), 30.0, np.float32)
    vol[:, 60:140, 70:150] = 400.0
    assert detect_xy_bbox_mip_otsu(vol, close_iter=10, open_iter=3, use_gpu=False) is not None
    assert seen == [("binary_closing", True), ("binary_opening", True)]


@pytest.mark.unit
def test_detect_xy_bbox_mip_otsu_brute_force_does_not_change_the_box():
    """``brute_force`` is a performance/implementation switch, not a semantic one — the
    detected box must match what the pre-fix (default) morphology produced."""
    import scipy.ndimage as sp_nd

    from bfs2.segmentation.roi_detection import detect_xy_bbox_mip_otsu

    vol = np.full((8, 200, 200), 30.0, np.float32)
    vol[:, 60:140, 70:150] = 400.0
    vol[:, 10:14, 10:14] = 900.0  # scatter speck the opening should drop

    box = detect_xy_bbox_mip_otsu(vol, close_iter=10, open_iter=3, use_gpu=False)

    mip = vol.max(axis=0)
    lo, hi = float(np.percentile(mip, 1.0)), float(np.percentile(mip, 98.5))
    s = np.clip((mip - lo) / (hi - lo) * 255.0, 0.0, 255.0)
    from bfs2.segmentation.roi_detection import _otsu_threshold_stretched

    mask = s > _otsu_threshold_stretched(s, np)
    mask = sp_nd.binary_opening(sp_nd.binary_closing(mask, iterations=10), iterations=3)
    lbl, _n = sp_nd.label(mask)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    ys, xs = np.where(lbl == int(np.argmax(counts)))
    assert box == (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)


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


def _granular_scatter_stack(seed=0, z=30, n_tissue=12, size=256):
    """Nuclei-sized blobs on the first ``n_tissue`` slices; the rest is a brighter glow whose
    blurred noise forms compact grains above any low threshold (the 3500008806 far side)."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    vol = np.zeros((z, size, size), np.float32)
    for k in range(z):
        plane = (
            100.0 + (300.0 if k >= n_tissue else 0.0) + ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 1.5) * 200
        )
        if k < n_tissue:
            for _ in range(25):
                cy, cx = rng.uniform(0.1 * size, 0.9 * size, 2)
                plane += 800 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 6.0**2))
        vol[k] = plane
    return np.clip(vol, 0, 65535).astype(np.uint16)


@pytest.mark.unit
def test_bandpass_blob_count_per_slice_rejects_granular_glow_that_the_object_count_keeps():
    """The glow's noise grains are compact objects to the threshold count but not nucleus-scale blobs."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_count_per_slice, _object_count_per_slice

    vol = _granular_scatter_stack()
    legacy = _object_count_per_slice(vol, 440.0, 30, 4000, False)  # threshold just above the glow mean
    assert legacy[12:].min() >= 10  # every glow slice "has objects": the #540 failure

    blobs = _bandpass_blob_count_per_slice(vol, use_gpu=False)
    assert blobs[:12].min() >= 10  # nuclei are counted
    assert blobs[12:].max() <= 2  # glow slices are empty


def _nuclei_plane(size, centres, amp=800.0, rng=None, noise=200.0, background=100.0):
    from scipy import ndimage as ndi

    rng = rng or np.random.default_rng(0)
    yy, xx = np.mgrid[:size, :size]
    plane = background + ndi.gaussian_filter(rng.normal(0, 1, (size, size)), 1.5) * noise
    for cy, cx in centres:
        plane += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 6.0**2))
    return plane


@pytest.mark.unit
def test_bandpass_blob_z_bounds_trims_a_long_granular_scatter_tail():
    """Test that the glow tail (many objects, no persistent blob) is trimmed to the tissue + pad."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    vol = _granular_scatter_stack()
    objects = np.full(vol.shape[0], 500)  # the glow's grains keep every slice "occupied"
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, pad=0) == (0, 12)
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, pad=4) == (0, 16)


@pytest.mark.unit
def test_bandpass_blob_z_bounds_keeps_sparse_real_tissue_at_both_stack_ends():
    """Full-stack tissue whose first and last slices hold only one or two nuclei loses no slice,
    even when the object count is at scatter level on every slice (the worst case)."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    rng = np.random.default_rng(3)
    size, z = 256, 40
    dense = [tuple(c) for c in rng.uniform(30, 226, (25, 2))]
    vol = np.zeros((z, size, size), np.float32)
    for k in range(z):
        if k < 14:  # sparse top: one nucleus spanning these slices, then a second from slice 6
            centres = [(60, 60)] + ([(190, 190)] if k >= 6 else [])
        elif k >= z - 14:  # sparse bottom: a single nucleus persisting to the last slice
            centres = [(128, 128)]
        else:
            centres = dense
        vol[k] = _nuclei_plane(size, centres, rng=rng)
    vol = np.clip(vol, 0, 65535).astype(np.uint16)
    objects = np.full(z, 500)
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, pad=4) is None


@pytest.mark.unit
def test_bandpass_blob_z_bounds_keeps_empty_end_slices_the_object_count_calls_sparse():
    """Empty end slices are only trimmed when the OBJECT count is at scatter level there: a tail
    the object count itself sees as sparse is real tissue edge territory, not glow."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    vol = _granular_scatter_stack()
    objects = np.r_[np.full(12, 500), np.full(vol.shape[0] - 12, 3)]
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, pad=0) is None


@pytest.mark.unit
def test_bandpass_blob_z_bounds_ignores_an_isolated_noise_blob_in_the_glow():
    """A single-slice blob in the glow tail is noise (a nucleus spans several slices): it must not
    stop the trim."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    vol = _granular_scatter_stack()
    vol[25] = np.clip(_nuclei_plane(256, [(128, 128)], background=400.0), 0, 65535).astype(np.uint16)
    objects = np.full(vol.shape[0], 500)
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, pad=0) == (0, 12)


@pytest.mark.unit
def test_bandpass_blob_z_bounds_leaves_a_short_scatter_run_alone():
    """Test that an end run shorter than min_trim is not trimmed."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    vol = _granular_scatter_stack(z=20, n_tissue=12)  # 8-slice glow tail
    objects = np.full(vol.shape[0], 500)
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, min_trim=10) is None
    assert _bandpass_blob_z_bounds([vol], False, objects, 50, min_trim=8) == (0, 12)


@pytest.mark.unit
def test_bandpass_blob_z_bounds_none_on_pure_noise():
    """Test that a stack with no nucleus-scale structure yields no extent."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

    rng = np.random.default_rng(1)
    vol = (200 + rng.normal(0, 20, (6, 128, 128))).astype(np.uint16)
    assert _bandpass_blob_z_bounds([vol], False, np.full(6, 500), 50) is None


@pytest.mark.unit
def test_object_count_z_bounds_reports_counts_and_level_in_out_stats():
    """Test that out_stats receives the combined per-slice counts and the in-extent floor."""
    from bfs2.segmentation.roi_detection import _object_count_z_bounds

    vol = np.zeros((10, 64, 64), np.uint16)
    vol[3:7, 10:20, 10:20] = 1000
    stats: dict = {}
    _object_count_z_bounds([vol], 30, 4000, 1, use_gpu=False, pad=0, out_stats=stats)
    assert stats["counts"].tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
    assert stats["level"] == 1


@pytest.mark.unit
def test_bandpass_blob_count_per_slice_counts_sparse_nuclei_on_a_zero_background():
    """A BR-subtracted plane that is 0 except for a few nuclei has a DoG MAD of exactly 0; it must
    still count those nuclei instead of being skipped as structureless."""
    from bfs2.segmentation.roi_detection import _bandpass_blob_count_per_slice

    yy, xx = np.mgrid[:512, :512]
    plane = np.zeros((512, 512), np.float32)
    for cy, cx in ((120, 120), (120, 380), (380, 256)):
        plane += 500 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 6.0**2))
    vol = np.stack([plane.astype(np.uint16), np.zeros((512, 512), np.uint16)])
    counts = _bandpass_blob_count_per_slice(vol, use_gpu=False)
    assert counts.tolist() == [3, 0]
