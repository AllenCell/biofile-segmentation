"""Z-attenuation: debris masking, fit-end clamping, and modality auto-detection.

All three failures below were found on a real lattice series whose QC PDF showed
`z-gain: last boost z=701 gain=11.89` — a ~12x boost extrapolated onto planes that
contain calibration beads and noise, not nuclei — and which never produced the
XZ/YZ MIP validation page at all.
"""

from pathlib import Path

import pytest

from bfs2.preprocessing.z_attenuation import (
    LATTICE_ISOTROPY_MAX_RATIO,
    resolve_dataset_modality,
    resolve_debris_area_max_px,
)


class TestModalityAutoDetection:
    """`dataset_modality` defaulted to epifluorescence, silently skipping the LLS path.

    A project CSV that simply omits the key got plain per-z gain instead of gain
    along the oblique beam axis, and no MIP QC page, with nothing logged.
    """

    @pytest.mark.unit
    def test_isotropic_voxels_detect_lattice(self):
        """Test that a deskewed LLS stack is recognised from voxel isotropy."""
        modality, warning = resolve_dataset_modality(
            {"dataset_modality": "auto", "voxel_xy_um": "0.14499219272808386", "voxel_z_um": "0.14499219272808386"}
        )

        assert modality == "lattice_lightsheet"
        assert warning is None

    @pytest.mark.unit
    def test_anisotropic_voxels_detect_epifluorescence(self):
        """Test that a confocal-style stack is not mistaken for lattice."""
        modality, warning = resolve_dataset_modality(
            {"dataset_modality": "auto", "voxel_xy_um": "0.1625", "voxel_z_um": "0.5"}
        )

        assert modality == "epifluorescence"
        assert warning is None

    @pytest.mark.unit
    def test_a_confident_auto_detection_is_logged(self, caplog):
        """Test that the call site says which modality auto-detection chose, and why."""
        import logging

        from bfs2.preprocessing.z_attenuation import _resolved_modality

        with caplog.at_level(logging.INFO):
            modality = _resolved_modality({"voxel_xy_um": "0.145", "voxel_z_um": "0.145"})

        assert modality == "lattice_lightsheet"
        assert "dataset_modality=auto: detected 'lattice_lightsheet'" in caplog.text

    @pytest.mark.unit
    def test_an_explicit_value_is_never_overridden(self):
        """Test that an explicit modality wins over what the voxels imply."""
        modality, warning = resolve_dataset_modality(
            {"dataset_modality": "lattice_lightsheet", "voxel_xy_um": "0.1625", "voxel_z_um": "0.5"}
        )

        assert modality == "lattice_lightsheet"
        assert warning is None

    @pytest.mark.unit
    def test_missing_voxel_sizes_fall_back_but_WARN(self):
        """Test that an undetectable modality is loud, not silent.

        Silently defaulting is exactly what hid the skipped LLS path.
        """
        modality, warning = resolve_dataset_modality({"dataset_modality": "auto"})

        assert modality == "epifluorescence"
        assert warning is not None
        assert "lattice" in warning.lower() and "skipped" in warning.lower()

    @pytest.mark.unit
    @pytest.mark.parametrize("ratio", [1.0, 1.2, LATTICE_ISOTROPY_MAX_RATIO])
    def test_ratios_at_or_below_the_threshold_are_lattice(self, ratio):
        """Test the boundary of the isotropy rule."""
        params = {"dataset_modality": "auto", "voxel_xy_um": "0.2", "voxel_z_um": str(0.2 * ratio)}

        assert resolve_dataset_modality(params)[0] == "lattice_lightsheet"

    @pytest.mark.unit
    def test_just_above_the_threshold_is_not_lattice(self):
        """Test that the rule does not bleed into anisotropic stacks."""
        params = {"dataset_modality": "auto", "voxel_xy_um": "0.2", "voxel_z_um": str(0.2 * 1.6)}

        assert resolve_dataset_modality(params)[0] == "epifluorescence"


class TestDebrisAreaIsMagnificationAdaptive:
    """The mask was sized in PIXELS, so it silently mis-scaled across objectives.

    60 px is 1.26 um^2 at 0.145 um voxels — far too small to catch a calibration
    bead, which then survives into the fit as an "interphase nucleus". Denoise's
    equivalent knob was already in um^2 (20 um^2).
    """

    @pytest.mark.unit
    def test_um2_converts_through_the_voxel_size(self):
        """Test that the same um^2 gives different px at different magnifications."""
        fine, _ = resolve_debris_area_max_px({"zatt_debris_area_max_um2": "20", "voxel_xy_um": "0.145"})
        coarse, _ = resolve_debris_area_max_px({"zatt_debris_area_max_um2": "20", "voxel_xy_um": "0.1625"})

        assert fine == pytest.approx(20 / 0.145**2, rel=0.01)
        assert coarse == pytest.approx(20 / 0.1625**2, rel=0.01)
        assert fine > coarse, "a finer voxel must yield MORE pixels for the same area"

    @pytest.mark.unit
    def test_the_default_is_far_larger_than_the_legacy_pixel_value(self):
        """Test that the new default actually covers beads, unlike 60 px."""
        area_px, _ = resolve_debris_area_max_px({"zatt_debris_area_max_um2": "20", "voxel_xy_um": "0.145"})

        assert area_px > 900, "20 um^2 at 0.145 um must be ~951 px, not the legacy 60"

    @pytest.mark.unit
    def test_it_matches_the_denoise_selfcal_knob_at_the_same_voxel_size(self):
        """Test parity with denoise self-calibration, which solved this already."""
        area_px, _ = resolve_debris_area_max_px({"zatt_debris_area_max_um2": "20", "voxel_xy_um": "0.1625"})

        assert area_px == pytest.approx(757, abs=2)

    @pytest.mark.unit
    def test_an_unknown_voxel_size_falls_back_and_WARNS(self):
        """Test that a mis-scaled threshold is never used silently."""
        area_px, warning = resolve_debris_area_max_px({"zatt_debris_area_max_um2": "20"})

        assert area_px == 60
        assert warning is not None and "voxel_xy_um" in warning

    @pytest.mark.unit
    def test_the_pixel_param_is_still_honoured_when_no_um2_is_set(self):
        """Test that an existing project pinning pixels keeps working."""
        area_px, warning = resolve_debris_area_max_px({"zatt_debris_area_max": "120", "voxel_xy_um": "0.145"})

        assert area_px == 120
        assert warning is None

    @pytest.mark.unit
    def test_the_area_is_never_zero_or_negative(self):
        """Test that a nonsense value cannot disable the mask by underflow."""
        for params in (
            {"zatt_debris_area_max_um2": "0.0000001", "voxel_xy_um": "10"},
            {"zatt_debris_area_max": "-5"},
            {"zatt_debris_area_max": "junk"},
        ):
            assert resolve_debris_area_max_px(params)[0] >= 1


class TestFitEndClamp:
    @pytest.mark.unit
    def test_compute_z_gain_accepts_the_clamp_settings(self):
        """Test that the clamp is wired through, not just defined."""
        import inspect

        from bfs2.preprocessing.z_attenuation import compute_z_gain

        params = inspect.signature(compute_z_gain).parameters

        assert "debris_clamp_fit_end" in params
        assert params["debris_clamp_fit_end"].default is True
        assert "debris_clamp_frac" in params

    @pytest.mark.unit
    def test_the_nuclei_z_range_seed_is_debris_masked(self):
        """Test that the LLS nuclei-range seed masks debris before thresholding.

        `detect_nuclei_z_range` thresholds the per-z p99.5 curve, and a bead is a
        p99.5-saturating object, so an unmasked seed keeps bead-only planes inside
        the range — which is then treated as authoritative.
        """
        import inspect

        from bfs2.preprocessing import z_attenuation

        source = inspect.getsource(z_attenuation)
        seed_block = source[source.index("hi_seed = P_seed[0]") : source.index("nz_lo, nz_hi = detect_nuclei_z_range")]

        assert "_apoptotic_masked_hi" in seed_block


class TestTimeCurveMatchesTheZImplementation:
    """The time fit and the z fit are the same problem and must agree.

    They diverged in three ways, all of which pushed the selector away from the
    exponential regardless of which model described the decay better.
    """

    @pytest.mark.unit
    def test_the_exp_fit_uses_the_observed_series_not_the_smoothed_one(self):
        """Test that the exponential is fitted to the data, not to the smoother."""
        import inspect

        from bfs2.preprocessing.z_attenuation import choose_time_model

        source = inspect.getsource(choose_time_model)

        assert "np.log(np.clip(stats_t[fit_lo:fit_hi]" in source, "must fit the observed series"

    @pytest.mark.unit
    def test_the_fit_index_is_centred_like_the_z_fit(self):
        """Test that the intercept is anchored inside the fit window.

        The z fit uses ``polyfit(idx - fit_lo, ...)``; an uncentred time fit leaves
        the intercept at t=0, far outside the window on a long series.
        """
        import inspect

        from bfs2.preprocessing.z_attenuation import choose_time_model

        assert "idx - float(fit_lo)" in inspect.getsource(choose_time_model)

    @pytest.mark.unit
    def test_both_models_are_scored_against_the_same_series(self):
        """Test that the exp/MA comparison is not structurally biased.

        Scoring the MA against raw data and the exp against smoothed data rates
        the MA on how well it smooths and the exp on how well it models.
        """
        import inspect

        from bfs2.preprocessing.z_attenuation import choose_time_model

        source = inspect.getsource(choose_time_model)

        assert "rmse_exp = _rmse_log(stats_t, model_exp)" in source
        assert "rmse_ma = _rmse_log(stats_t, model_ma)" in source

    @pytest.mark.unit
    def test_a_clean_exponential_decay_is_recognised_as_exponential(self):
        """Test the selector on a series that IS an exponential decay."""
        import numpy as np

        from bfs2.preprocessing.z_attenuation import choose_time_model

        t = np.arange(200, dtype=np.float32)
        series = (120.0 * np.exp(-0.004 * t)).astype(np.float32)

        chosen = choose_time_model(series, time_window=7, time_fit_auto="max", time_edge_trim=3, auto_exp_margin=0.98)[
            0
        ]

        assert chosen == "exp", "a pure exponential decay must select the exponential model"

    @pytest.mark.unit
    def test_the_time_stat_can_mask_debris(self):
        """Test that the time curve accepts the same debris settings as the z path.

        Without this the two fits are built on different signals from one volume:
        apoptotic load grows over a long series, so the time curve rises at the
        tail and drags the photobleach fit with it.
        """
        import inspect

        from bfs2.preprocessing.z_attenuation import estimate_time_stat

        params = inspect.signature(estimate_time_stat).parameters

        assert "debris_mask" in params
        assert "debris_area_max" in params

    @pytest.mark.unit
    def test_the_time_axis_reports_cnr_against_a_fixed_floor(self):
        """Test that the time axis uses the z page's CNR definition.

        A per-timepoint SNR divides by that timepoint's own noise, making it
        invariant to exactly the change the time gain applies — so the axis could
        not show what the correction bought.
        """
        import re

        source = Path("bfs2/preprocessing/z_attenuation.py").read_text(encoding="utf-8")
        # Normalise whitespace: the expression spans lines after formatting, and a
        # test that pins the exact line breaks fails on `ruff format`, not on a
        # behaviour change.
        flat = re.sub(r"\s+", " ", source)

        assert re.search(r"cnr_t = \( ?np\.asarray\(stats_t.*?\) / _fixed_noise_floor\(", flat)
        assert 'ax2.set_ylabel( "CNR (vs fixed noise floor)" if cnr_axis else "SNR (median_z)" )' in flat or (
            '"CNR (vs fixed noise floor)" if cnr_axis else "SNR (median_z)"' in flat
        )


class TestNonFiniteParamsAreRejected:
    """`inf` parses as a float and passes a bare `> 0` test."""

    @pytest.mark.unit
    @pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "Infinity"])
    def test_a_non_finite_voxel_size_is_not_a_detection(self, bad):
        """Test that a non-finite voxel size falls back with a warning, not a ratio."""
        from bfs2.preprocessing.z_attenuation import resolve_dataset_modality

        modality, warning = resolve_dataset_modality(
            {"dataset_modality": "auto", "voxel_xy_um": bad, "voxel_z_um": "0.145"}
        )

        assert modality == "epifluorescence"
        assert warning is not None

    @pytest.mark.unit
    def test_an_infinite_debris_area_does_not_raise_overflowerror(self):
        """Test that an infinite um^2 falls back instead of crashing at int(round(inf))."""
        from bfs2.preprocessing.z_attenuation import resolve_debris_area_max_px

        area_px, _ = resolve_debris_area_max_px(
            {"zatt_debris_area_max_um2": "inf", "voxel_xy_um": "0.145"}, fallback_px=60
        )

        assert area_px == 60

    @pytest.mark.unit
    def test_an_infinite_voxel_size_does_not_collapse_the_threshold_to_one_pixel(self):
        """Test that inf voxels fall back rather than masking out every object."""
        from bfs2.preprocessing.z_attenuation import resolve_debris_area_max_px

        area_px, warning = resolve_debris_area_max_px(
            {"zatt_debris_area_max_um2": "20", "voxel_xy_um": "inf"}, fallback_px=60
        )

        assert area_px == 60
        assert warning is not None


class TestUnsupportedModalityIsNotPassedThrough:
    """Every consumer tests `== "lattice_lightsheet"`, so a typo is a silent fallback."""

    @pytest.mark.unit
    def test_an_unrecognised_modality_is_auto_detected_with_a_warning(self):
        """Test that a typo'd modality detects from voxels instead of passing through."""
        from bfs2.preprocessing.z_attenuation import resolve_dataset_modality

        modality, warning = resolve_dataset_modality(
            {"dataset_modality": "lattice", "voxel_xy_um": "0.145", "voxel_z_um": "0.145"}
        )

        assert modality == "lattice_lightsheet"
        assert warning is not None and "lattice" in warning

    @pytest.mark.unit
    def test_a_supported_modality_is_returned_unchanged_without_a_warning(self):
        """Test that an explicit supported value still wins over detection."""
        from bfs2.preprocessing.z_attenuation import resolve_dataset_modality

        assert resolve_dataset_modality(
            {"dataset_modality": "epifluorescence", "voxel_xy_um": "0.145", "voxel_z_um": "0.145"}
        ) == ("epifluorescence", None)


class TestSceneDirsRequireATrailingIndex:
    """A bare "_S" substring sweeps in QC_Summary and writes garbage output dirs."""

    @pytest.mark.unit
    def test_a_qc_sidecar_folder_is_not_a_scene(self, tmp_path):
        """Test that only <stem>_S<idx> directories are treated as scenes."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        for name in ("Raw_S0", "Raw_S1", "QC_Summary", "QC_Statistics"):
            (tmp_path / name).mkdir()

        pairs = _iter_scene_dirs(tmp_path, tmp_path / "out")

        assert [src.name for src, _ in pairs] == ["Raw_S0", "Raw_S1"]


def _attenuated_nuclei_volume(
    nuclei_z_end: int = 60, background: float = 100.0, noise: float = 5.0, specks_per_slice: int = 0
):
    """Nuclei in slices < ``nuclei_z_end``, intensity e^(-z/10): at z=40 still ~7 sigma over background.

    ``specks_per_slice`` adds that many compact 3x3 bright specks (bead-like debris) to every slice.
    """
    import numpy as np

    rng = np.random.default_rng(1)
    z_len, h, w = 60, 128, 128
    vol = rng.normal(background, noise, (z_len, h, w)).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    for cy in range(12, h, 24):
        for cx in range(12, w, 24):
            disk = (yy - cy) ** 2 + (xx - cx) ** 2 < 36
            for z in range(nuclei_z_end):
                vol[z][disk] += 2000 * np.exp(-z / 10)
    for z in range(z_len):
        for cy, cx in rng.integers(1, h - 1, (specks_per_slice, 2)):
            vol[z, cy - 1 : cy + 2, cx - 1 : cx + 2] += 1500
    return np.clip(vol, 0, None).astype(np.uint16)


@pytest.mark.unit
def test_debris_clamp_leaves_the_auto_detected_extent_alone():
    """The frac clamp is for authoritative extents; on the occupancy path it cut real nuclei."""
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    vol = _attenuated_nuclei_volume()
    auto, _ = compute_z_gain(vol, 1.0, 99.5, "exp", 100.0, False, debris_mask=True)
    unclamped, _ = compute_z_gain(vol, 1.0, 99.5, "exp", 100.0, False, debris_mask=True, debris_clamp_fit_end=False)
    assert auto["z_fit_end"] == unclamped["z_fit_end"]


@pytest.mark.unit
def test_debris_clamp_still_bounds_an_authoritative_extent():
    """Test that a trusted extent running past the last nucleus (z=29) is cut back.

    The cut lands where the masked signal falls below 10% of its peak (z~25).
    """
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    vol = _attenuated_nuclei_volume(nuclei_z_end=30)
    info, _ = compute_z_gain(vol, 1.0, 99.5, "exp", 100.0, False, debris_mask=True, z_fit_end_index=59)
    assert 20 <= info["z_fit_end"] < 30


@pytest.mark.unit
def test_debris_clamp_is_not_cancelled_by_specks_above_the_last_nucleus():
    """Test that bead-like specks above the nuclei do not hold a trusted extent open.

    Shaped like the Fig 5 lattice series: per-slice background 0 and noise ~2.5,
    so the occupancy threshold is ~12 counts and the specks keep the UNMASKED
    above-noise fraction over its floor to the top slice. The debris mask removes
    them from the fit signal; an occupancy floor on the clamp kept z_fit_end at
    59 and extrapolated a top-slice gain of 24.
    """
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    vol = _attenuated_nuclei_volume(nuclei_z_end=30, background=4.0, noise=2.5, specks_per_slice=24)
    # Precondition: every slice above the last nucleus has >= 1% of pixels above ~12 counts.
    assert ((vol[30:] > 12).mean(axis=(1, 2)) >= 0.01).all()

    info, _ = compute_z_gain(vol, 1.0, 99.5, "exp", 100.0, False, debris_mask=True, z_fit_end_index=59)
    assert 20 <= info["z_fit_end"] < 30
    assert info["gain_z"][-1] == pytest.approx(1.0)


@pytest.mark.unit
def test_debris_clamp_off_keeps_the_trusted_extent():
    """Test that zatt_debris_clamp_fit_end=False, the switch the clamp's warning names, keeps the trusted extent."""
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    vol = _attenuated_nuclei_volume(nuclei_z_end=30)
    info, _ = compute_z_gain(
        vol, 1.0, 99.5, "exp", 100.0, False, debris_mask=True, debris_clamp_fit_end=False, z_fit_end_index=59
    )
    assert info["z_fit_end"] == 59


@pytest.mark.unit
def test_offset_workers_reads_csv_style_values():
    from bfs2.preprocessing.orchestrator import _offset_workers

    assert _offset_workers({"cpu_workers": "4.0"}) == 4
    assert _offset_workers({"cpu_workers": ""}) == 8
    assert _offset_workers({"cpu_workers": 0}) == 1
    assert _offset_workers(None) == 8
