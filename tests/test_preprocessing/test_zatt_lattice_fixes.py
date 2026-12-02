"""Regression tests for the lattice z-attenuation defects found on a real LLS 7 series.

None of these raise. They shipped as plausible-looking QC pages: a beam axis fitted
to calibration beads, a nuclei z-range 28 planes wide on a 702-plane stack, and gain
axes reading 1e38.
"""

import logging

import numpy as np
import pytest


class TestNucleiZRangeIgnoresBeadSpikes:
    """A few saturating planes must not set the detection threshold."""

    @staticmethod
    def _curve(with_beads: bool) -> np.ndarray:
        h = np.full(702, 50.0, dtype=np.float32)
        h[40:450] = np.linspace(300, 120, 410)
        if with_beads:
            for z in (29, 34, 41, 48, 53, 56):
                h[z] = 4000.0
        return h

    @pytest.mark.unit
    def test_bead_spikes_do_not_collapse_the_range(self):
        """Test that saturating planes cannot shrink the detected nuclei range."""
        from bfs2.preprocessing.z_attenuation import detect_nuclei_z_range

        clean_lo, clean_hi = detect_nuclei_z_range(self._curve(False))
        bead_lo, bead_hi = detect_nuclei_z_range(self._curve(True))

        assert abs(bead_lo - clean_lo) <= 3
        assert abs(bead_hi - clean_hi) <= 10
        assert (bead_hi - bead_lo) > 200, "bead spikes collapsed the range"

    @pytest.mark.unit
    def test_a_narrow_range_is_warned_about(self, caplog):
        """Test that an implausibly narrow range says so rather than being used silently."""
        from bfs2.preprocessing.z_attenuation import detect_nuclei_z_range

        # Several separated bead-like peaks: enough bright planes in total to lift
        # the p95 anchor, but each survives smoothing as its own short run, so the
        # longest CONTIGUOUS run stays far below the stack height.
        h = np.full(702, 50.0, dtype=np.float32)
        for start in (80, 200, 320, 440, 560):
            h[start : start + 9] = 4000.0

        with caplog.at_level(logging.WARNING):
            detect_nuclei_z_range(h)

        assert any("narrow" in r.message.lower() or "debris" in r.message.lower() for r in caplog.records)


class TestLatticeTiltUsesTheOpticalGeometry:
    """Bright-voxel centroids track the specimen, not the beam."""

    @pytest.mark.unit
    def test_the_sheet_angle_sets_the_slope_magnitude(self):
        """Test that 30 deg from the coverslip gives |m| = 1/tan(30) on isotropic voxels."""
        from bfs2.preprocessing.z_attenuation import expected_lattice_slope_magnitude

        m = expected_lattice_slope_magnitude({"voxel_xy_um": "0.145", "voxel_z_um": "0.145"})

        assert m == pytest.approx(1.0 / np.tan(np.radians(30.0)), rel=1e-6)
        assert np.degrees(np.arctan(m)) == pytest.approx(60.0, abs=1e-6)

    @pytest.mark.unit
    def test_index_space_scales_with_voxel_anisotropy(self):
        """Test that the slope is converted into voxel-index space."""
        from bfs2.preprocessing.z_attenuation import expected_lattice_slope_magnitude

        iso = expected_lattice_slope_magnitude({"voxel_xy_um": "0.16", "voxel_z_um": "0.16"})
        aniso = expected_lattice_slope_magnitude({"voxel_xy_um": "0.16", "voxel_z_um": "0.5"})

        assert aniso == pytest.approx(iso * (0.5 / 0.16), rel=1e-6)

    @pytest.mark.unit
    @pytest.mark.parametrize("bad", ["", "0", "90", "-5", "nan", "inf", "abc"])
    def test_an_unusable_angle_falls_back_to_the_default(self, bad):
        """Test that a junk angle does not produce an infinite or zero slope."""
        from bfs2.preprocessing.z_attenuation import (
            DEFAULT_LATTICE_SHEET_ANGLE_DEG,
            expected_lattice_slope_magnitude,
        )

        m = expected_lattice_slope_magnitude({"zatt_lattice_sheet_angle_deg": bad})

        assert m == pytest.approx(1.0 / np.tan(np.radians(DEFAULT_LATTICE_SHEET_ANGLE_DEG)), rel=1e-6)

    @pytest.mark.unit
    def test_beads_do_not_drive_the_estimated_direction(self):
        """Test that compact saturating objects are masked out of the centroid fit."""
        from bfs2.preprocessing.z_attenuation import estimate_lattice_tilt

        rng = np.random.default_rng(1)
        n_z, n_y, n_x = 120, 240, 240
        true_m = 1.732
        vol = rng.normal(60, 3, (n_z, n_y, n_x)).astype(np.float32)
        for z in range(15, 105):
            cx = 120 + true_m * (z - 60)
            for _ in range(4):
                x, y = int(cx + rng.normal(0, 8)), int(120 + rng.normal(0, 25))
                if 10 < x < n_x - 10 and 10 < y < n_y - 10:
                    yy, xx = np.ogrid[-9:10, -9:10]
                    vol[z, y - 9 : y + 10, x - 9 : x + 10] += (np.exp(-(yy**2 + xx**2) / 32) * 200).astype(np.float32)
        for _ in range(50):  # beads clustered in one corner
            z, y, x = rng.integers(15, 105), rng.integers(15, 60), rng.integers(15, 60)
            vol[z, y - 2 : y + 3, x - 2 : x + 3] += 12000.0

        unmasked = estimate_lattice_tilt(vol, 15, 105, xy_stride=2, debris_area_max=0, expected_slope_mag=0.0)
        masked = estimate_lattice_tilt(vol, 15, 105, xy_stride=2, debris_area_max=300, expected_slope_mag=0.0)

        assert abs(masked[0] - true_m) < abs(unmasked[0] - true_m)
        assert masked[0] == pytest.approx(true_m, abs=0.25)

    @pytest.mark.unit
    def test_an_implausible_estimate_is_rescaled_to_the_optics(self, caplog):
        """Test that a wild centroid fit cannot set the beam-axis magnitude.

        A real run fitted |m|=4.95 (78.6 deg) where the optics say 1.73 (60 deg),
        which inflated the along-beam coordinate to 82% x and blew the gain to 1e38.
        """
        from bfs2.preprocessing.z_attenuation import estimate_lattice_tilt

        rng = np.random.default_rng(2)
        n_z = 60
        vol = rng.normal(60, 2, (n_z, 200, 200)).astype(np.float32)
        for z in range(5, 55):  # a near-vertical streak -> a very large fitted slope
            x = int(100 + 4.9 * (z - 30))
            if 10 < x < 190:
                vol[z, 90:110, x - 6 : x + 6] += 400.0

        with caplog.at_level(logging.WARNING):
            m_x, m_y, angle = estimate_lattice_tilt(vol, 5, 55, xy_stride=2, expected_slope_mag=1.732)

        assert float(np.hypot(m_x, m_y)) == pytest.approx(1.732, rel=1e-6)
        assert angle == pytest.approx(float(np.degrees(np.arctan(1.732))), rel=1e-9)
        assert any("sheet geometry" in r.message for r in caplog.records)


class TestObliqueGainStaysFinite:
    """Specification tests for the oblique gain — these pin required behaviour.

    Unlike the rest of this module they also pass on the pre-fix tree: the
    extrapolation clamp they exercise only bites when the frame-centre line falls
    outside the fitted t band, which needs the real data's geometry rather than a
    synthetic volume. They are kept because they pin two properties the correction
    must hold to — finite and capped, and brightening the attenuated end — not
    because they reproduce the original defect.
    """

    @staticmethod
    def _volume(m_x: float):
        rng = np.random.default_rng(3)
        n_z, n_y, n_x = 90, 120, 120
        zz = np.arange(n_z)[:, None, None]
        yy = np.arange(n_y)[None, :, None]
        xx = np.arange(n_x)[None, None, :]
        tc = m_x * xx + 0.0 * yy + zz
        vol = (40 + 500 * np.exp(-0.0035 * (tc - tc.min()))).astype(np.float32)
        return vol + rng.normal(0, 3, vol.shape).astype(np.float32)

    @pytest.mark.unit
    def test_the_gain_is_finite_and_respects_the_cap(self):
        """Test that the per-z gain proxy never exceeds max_gain."""
        from bfs2.preprocessing.z_attenuation import compute_oblique_z_gain

        info, _ = compute_oblique_z_gain(
            self._volume(1.732), 1.0, 99.5, 50.0, False, 1.732, 0.0, boost_only_z=True, n_t_bins=48, xy_stride=2
        )
        g = np.asarray(info["gain_z"], dtype=float)

        assert np.all(np.isfinite(g))
        assert g.max() <= 50.0 + 1e-6

    @pytest.mark.unit
    def test_the_gain_brightens_the_attenuated_end(self):
        """Test that the correction increases along the beam, where signal is dim."""
        from bfs2.preprocessing.z_attenuation import compute_oblique_z_gain

        info, _ = compute_oblique_z_gain(
            self._volume(1.732), 1.0, 99.5, 50.0, False, 1.732, 0.0, boost_only_z=True, n_t_bins=48, xy_stride=2
        )
        g = np.asarray(info["gain_z"], dtype=float)

        assert g[-10:].mean() >= g[:10].mean()


class TestPhaseCovariateContract:
    """The covariate corrects b only through its linear-in-t projection."""

    @staticmethod
    def _series(phase_deg: float, true_b: float = -0.0012):
        n = 200
        t_min = np.arange(n) * (309.487 / 60.0)
        cycle = 0.35 * np.cos(2 * np.pi * t_min / (16 * 60.0) + np.radians(phase_deg))
        rng = np.random.default_rng(7)
        stats = np.exp(5.0 + true_b * np.arange(n) + cycle + rng.normal(0, 0.01, n)).astype(np.float32)
        return stats, cycle.astype(np.float32)

    @pytest.mark.unit
    @pytest.mark.parametrize("phase_deg", [0.0, 90.0, 180.0, 270.0])
    def test_a_clean_covariate_recovers_the_bleaching_rate(self, phase_deg):
        """Test that a valid covariate fixes the cycle-induced bias at any start phase.

        Without it the plain fit can invert the sign of the decay when the record
        starts a quarter-cycle out of phase.
        """
        from bfs2.preprocessing.z_attenuation import choose_time_model

        stats, cycle = self._series(phase_deg)
        true_b = -0.0012

        b_plain = choose_time_model(stats, 7, time_fit_auto="none")[6]
        b_cov = choose_time_model(stats, 7, time_fit_auto="none", phase_covariate=cycle)[6]

        assert abs(b_cov - true_b) < abs(b_plain - true_b)
        assert b_cov == pytest.approx(true_b, rel=0.15)

    @pytest.mark.unit
    def test_a_covariate_orthogonal_to_time_cannot_change_the_estimate(self):
        """Test the property that makes an intensity-derived covariate unusable.

        Detrending a contaminated covariate to sanitise it is not an option: a
        regressor orthogonal to t leaves the coefficient on t exactly unchanged,
        so the whole correction would be discarded along with the contamination.
        """
        from bfs2.preprocessing.z_attenuation import choose_time_model

        stats, _ = self._series(90.0)
        n = len(stats)
        x = np.arange(n, dtype=np.float64)
        raw = np.cos(2 * np.pi * x / 57.0)
        # time_edge_trim=0 makes the fit window the whole series, so detrending
        # over arange(n) is orthogonality over exactly the window that is fitted.
        orthogonal = (raw - np.polyval(np.polyfit(x, raw, 1), x)).astype(np.float32)

        b_plain = choose_time_model(stats, 7, time_edge_trim=0, time_fit_auto="none")[6]
        b_orth = choose_time_model(stats, 7, time_edge_trim=0, time_fit_auto="none", phase_covariate=orthogonal)[6]

        assert b_orth == pytest.approx(b_plain, rel=1e-6)

    @pytest.mark.unit
    def test_a_constant_covariate_is_ignored(self):
        """Test that a covariate with no variation does not make the design singular."""
        from bfs2.preprocessing.z_attenuation import choose_time_model

        stats, _ = self._series(0.0)
        flat = np.full(len(stats), 1.0, dtype=np.float32)

        b_plain = choose_time_model(stats, 7, time_fit_auto="none")[6]
        b_flat = choose_time_model(stats, 7, time_fit_auto="none", phase_covariate=flat)[6]

        assert b_flat == pytest.approx(b_plain, rel=1e-9)


class TestTimeStatQuantileIsConfigurable:
    """The cycle lives at the top of the intensity distribution."""

    @pytest.mark.unit
    def test_the_registered_default_is_below_the_z_percentile(self):
        """Test that the time curve defaults to a lower quantile than the z fit."""
        from bfs2.config._default_params import DEFAULT_PARAMS

        row = next(r for r in DEFAULT_PARAMS if r["Parameter"] == "zatt_time_hi_pct")

        assert 0.0 < float(row["Value"]) < 99.5

    @pytest.mark.unit
    @pytest.mark.parametrize(("raw", "expected"), [("75", 75.0), ("", 99.5), ("nan", 99.5), ("0", 99.5), ("101", 99.5)])
    def test_an_unusable_value_falls_back_to_the_z_percentile(self, raw, expected):
        """Test that a junk quantile does not silently produce an invalid percentile."""
        from bfs2.preprocessing.z_attenuation import _time_stat_quantile

        assert _time_stat_quantile({"zatt_time_hi_pct": raw}, 99.5) == pytest.approx(expected)


class TestBeadRemovalBySaturation:
    """Beads are found by saturation, not by area — verified on real LLS data.

    On a real 702-plane volume the beads sit at 65000-65327 of uint16 full scale
    while the 99.9th percentile of real signal is 616. The per-slice bright
    threshold, by contrast, is low enough that beads ride inside components of
    4,000-14,000 px, an order of magnitude over the 951 px debris threshold.
    """

    @staticmethod
    def _volume_with_beads():
        rng = np.random.default_rng(11)
        vol = rng.integers(40, 80, (60, 160, 160)).astype(np.uint16)
        # tissue: broad, moderate
        vol[20:45, 40:120, 40:120] += 500
        # beads: tiny saturated cores with a halo, one free-standing, one in tissue
        for cz, cy, cx in ((10, 20, 20), (30, 80, 80)):
            zz, yy, xx = np.ogrid[-8:9, -8:9, -8:9]
            r = np.sqrt(zz**2 + yy**2 + xx**2)
            halo = np.clip(65000 * np.exp(-(r**2) / 4.0), 0, 65535).astype(np.uint16)
            vol[cz - 8 : cz + 9, cy - 8 : cy + 9, cx - 8 : cx + 9] = np.maximum(
                vol[cz - 8 : cz + 9, cy - 8 : cy + 9, cx - 8 : cx + 9], halo
            )
        return vol

    @pytest.mark.unit
    def test_the_saturation_threshold_follows_the_dtype(self):
        """Test that the threshold is a fraction of full scale for integer data."""
        from bfs2.preprocessing.z_attenuation import SATURATION_FRACTION, saturation_threshold

        assert saturation_threshold(np.zeros(4, dtype=np.uint16)) == pytest.approx(SATURATION_FRACTION * 65535)
        assert saturation_threshold(np.zeros(4, dtype=np.uint8)) == pytest.approx(SATURATION_FRACTION * 255)

    @pytest.mark.unit
    def test_beads_are_removed_and_tissue_is_kept(self):
        """Test that the MIP loses the beads without losing the tissue.

        The display path masks beads ONLY. An earlier version also applied the
        fit's per-slice component criterion here and rewrote 30% of a real
        projection, punching flat holes through the spheroid wherever a bead had
        merged into surrounding tissue.
        """
        from bfs2.preprocessing.z_attenuation import _debris_suppressed_mips

        vol = self._volume_with_beads()
        raw_xz = vol.max(axis=1)

        xz, _, vmax = _debris_suppressed_mips(
            vol, 1.0, 2.0, 951, 20, 45, False, 4, 32, voxel_xy_um=0.145, voxel_z_um=0.145
        )

        assert raw_xz.max() >= 60000, "fixture should contain saturated beads"
        assert xz.max() < 60000, "saturated bead survived into the projection"
        assert vmax < float(np.percentile(raw_xz, 99.5)), "contrast still set by beads"
        changed = float(np.mean(np.abs(raw_xz.astype(np.float32) - xz) > 1))
        assert changed < 0.30, f"masking rewrote {changed:.0%} of the projection"

    @pytest.mark.unit
    def test_the_projection_never_holds_a_float_copy_of_the_whole_volume(self):
        """Test that the MIPs are built per z-chunk, exactly, without a full float32 copy.

        The full-volume float32 copy plus nanmax's NaN-filled copy of it came to
        ~21 bytes per voxel here -- ~14 GB on a 690M-voxel lattice stack, for a QC
        figure. The saturation mask and its labels cover only the beads' padded bounding box.
        """
        import tracemalloc

        from bfs2.preprocessing.z_attenuation import _debris_suppressed_mips

        vol = self._volume_with_beads()
        args = (vol, 1.0, 2.0, 951, 20, 45, False, 4)
        kwargs = {"voxel_xy_um": 1.0, "voxel_z_um": 1.0}
        whole = _debris_suppressed_mips(*args, vol.shape[0], **kwargs)

        tracemalloc.start()
        try:
            chunked = _debris_suppressed_mips(*args, 8, **kwargs)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert np.array_equal(whole[0], chunked[0]) and np.array_equal(whole[1], chunked[1])
        assert whole[2] == chunked[2]
        assert peak / vol.size < 8, f"peak {peak / vol.size:.1f} bytes/voxel"

    @pytest.mark.unit
    def test_the_saturation_labels_cover_only_the_beads_bounding_box(self, monkeypatch):
        """Test that the bead mask and its labels are built on the saturated bbox, not the volume.

        A full-volume ``ndi.label`` is an int32 array of the whole stack -- 2.8 GB on
        a 690M-voxel lattice volume -- for a handful of beads.
        """
        from scipy import ndimage as ndi

        from bfs2.preprocessing.z_attenuation import _debris_suppressed_mips

        vol = self._volume_with_beads()
        shapes = []
        real_label = ndi.label

        def spy(arr, *a, **k):
            shapes.append(arr.shape)
            return real_label(arr, *a, **k)

        monkeypatch.setattr(ndi, "label", spy)
        xz, _, _ = _debris_suppressed_mips(vol, 1.0, 2.0, 951, 20, 45, False, 4, 8, voxel_xy_um=1.0, voxel_z_um=1.0)

        assert shapes, "saturated beads should have been labelled"
        assert all(np.prod(sh) < vol.size for sh in shapes), shapes
        assert xz.max() < 60000, "saturated bead survived into the projection"

    @pytest.mark.unit
    def test_a_large_saturated_component_is_not_dropped_whole(self):
        """Test that a bead embedded in tissue does not take the tissue with it.

        Inside a spheroid the low bright threshold merges a bead with the nuclei
        around it. Dropping that component wholesale deleted large patches of real
        signal, so the saturation rule is capped by area.
        """
        from bfs2.preprocessing.z_attenuation import SATURATED_COMPONENT_AREA_FACTOR, _components_to_drop

        area_max = 50
        labels = np.ones((100, 100), dtype=np.int32)  # one component of 10,000 px
        values = np.full((100, 100), 100.0, dtype=np.float32)
        values[50, 50] = 65000.0  # a bead embedded in it

        drop = _components_to_drop(labels, 1, values, area_max, 60000.0)

        assert 10_000 > area_max * SATURATED_COMPONENT_AREA_FACTOR
        assert drop == set(), "a bead embedded in tissue dropped the whole component"

    @pytest.mark.unit
    def test_a_small_saturated_component_is_dropped(self):
        """Test that a free-standing bead is still removed by the component rule."""
        from bfs2.preprocessing.z_attenuation import _components_to_drop

        labels = np.zeros((100, 100), dtype=np.int32)
        labels[10:15, 10:15] = 1  # 25 px
        values = np.zeros((100, 100), dtype=np.float32)
        values[12, 12] = 65000.0

        assert _components_to_drop(labels, 1, values, 50, 60000.0) == {1}

    @pytest.mark.unit
    def test_the_threshold_never_scales_to_the_data(self):
        """Test that saturation is the sensor's full scale, never the data's own max.

        The pipeline casts uint16 TIFFs to float32 before z-attenuation sees them.
        Scaling the threshold to `0.9 * arr.max()` therefore declared the brightest
        object in EVERY volume saturated -- so on a bead-free image the brightest
        real nucleus was deleted. A fixed threshold simply matches nothing in data
        that does not reach it, which is why no scan of the data is needed.
        """
        from bfs2.preprocessing.z_attenuation import ASSUMED_FULL_SCALE, SATURATION_FRACTION, saturation_threshold

        expected = SATURATION_FRACTION * ASSUMED_FULL_SCALE
        modest = np.array([100.0, 700.0], dtype=np.float32)
        bright = np.array([100.0, 65000.0], dtype=np.float32)

        assert saturation_threshold(modest) == pytest.approx(expected)
        assert saturation_threshold(bright) == pytest.approx(expected)
        assert float(modest.max()) < expected, "modest data must not reach the threshold"

    @pytest.mark.unit
    def test_the_threshold_does_not_scan_the_volume(self):
        """Test that computing the threshold is O(1), not a pass over the data.

        An earlier version took np.nanmax to decide whether the volume reached
        16-bit scale. That is a full pass over ~690M floats on every call, inside
        the per-volume mask, and showed up directly as apply-step slowdown.
        """
        import time

        from bfs2.preprocessing.z_attenuation import saturation_threshold

        big = np.zeros((64, 512, 512), dtype=np.float32)
        start = time.perf_counter()
        for _ in range(20):
            saturation_threshold(big)
        elapsed = time.perf_counter() - start

        assert elapsed < 0.05, f"20 calls took {elapsed:.3f}s — the threshold is scanning the data"

    @pytest.mark.unit
    def test_float_data_at_16bit_full_scale_still_detects_saturation(self):
        """Test that a float32 cast of saturated uint16 data is still caught."""
        from bfs2.preprocessing.z_attenuation import ASSUMED_FULL_SCALE, SATURATION_FRACTION, saturation_threshold

        cast = np.array([100.0, 65000.0], dtype=np.float32)

        assert saturation_threshold(cast) == pytest.approx(SATURATION_FRACTION * ASSUMED_FULL_SCALE)

    @pytest.mark.unit
    def test_the_brightest_object_survives_when_nothing_is_saturated(self):
        """Test that a bead-free volume keeps its brightest component."""
        from bfs2.preprocessing.z_attenuation import _components_to_drop

        labels = np.zeros((60, 60), dtype=np.int32)
        labels[10:50, 10:50] = 1  # 1600 px, well over any debris area
        values = np.full((60, 60), 100.0, dtype=np.float32)
        values[20:40, 20:40] = 700.0  # bright, but nowhere near full scale

        assert _components_to_drop(labels, 1, values, 50, float("inf")) == set()


class TestFixedOffsetUsesWorkers:
    """The TIFF-folder offset loop was serial; the ND2/CZI sibling was not.

    `run_black_reference_subtraction` has had `workers`, `crop_region`,
    `channels_to_correct` and a recursive glob for a long time. The fixed-offset
    function is a parallel reimplementation that drifted from it, and every gap
    found on this dataset -- no crop, no workers, no scene nesting -- was a
    feature the other path already had. These tests pin the worker plumbing;
    the duplication itself is the real defect.
    """

    @pytest.mark.unit
    def test_the_offset_function_accepts_workers(self):
        """Test that the fixed-offset path can be parallelised at all."""
        import inspect

        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        assert "workers" in inspect.signature(apply_fixed_offset_to_tiffs).parameters

    @pytest.mark.unit
    def test_it_matches_the_sibling_black_reference_signature(self):
        """Test that both black-reference modes expose the same concurrency knob."""
        import inspect

        from bfs2.preprocessing.black_reference import (
            apply_fixed_offset_to_tiffs,
            run_black_reference_subtraction,
        )

        shared = {"workers", "skip_if_exists", "crop_region", "channels_to_correct"}
        offset_params = set(inspect.signature(apply_fixed_offset_to_tiffs).parameters)
        br_params = set(inspect.signature(run_black_reference_subtraction).parameters)

        assert shared <= offset_params
        assert shared <= br_params

    @pytest.mark.unit
    @pytest.mark.parametrize("workers", [1, 4])
    def test_output_is_identical_regardless_of_worker_count(self, tmp_path, workers):
        """Test that threading does not change the pixels written."""
        tifffile = pytest.importorskip("tifffile")

        src = tmp_path / "in"
        src.mkdir()
        for t_idx in range(4):
            vol = np.full((3, 8, 8), 500, dtype=np.uint16)
            vol[0, 0, 0] = 50  # below the offset, must clip at 0
            tifffile.imwrite(src / f"stem_S0_C1_T{t_idx:04d}.tif", vol, photometric="minisblack")

        from bfs2.preprocessing.black_reference import apply_fixed_offset_to_tiffs

        out = tmp_path / f"out{workers}"
        apply_fixed_offset_to_tiffs(in_path=str(src), out_path=str(out), offset_value=100, workers=workers)

        written = sorted(out.glob("*.tif"))
        assert len(written) == 4
        for f in written:
            arr = tifffile.imread(f)
            assert arr[0, 0, 0] == 0, "values below the offset must clip at zero"
            assert arr[1, 0, 0] == 400

    @pytest.mark.unit
    def test_the_orchestrator_resolves_workers_from_cpu_workers(self):
        """Test that the CSV's cpu_workers reaches the offset stage."""
        from bfs2.preprocessing.orchestrator import _offset_workers

        assert _offset_workers({"cpu_workers": "16"}) == 16
        assert _offset_workers({"cpu_workers": 4}) == 4
        assert _offset_workers({}) == 8
        assert _offset_workers({"cpu_workers": "junk"}) == 8
        assert _offset_workers(None) == 8
        assert _offset_workers({"cpu_workers": "0"}) == 1
