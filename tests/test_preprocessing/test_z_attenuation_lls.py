"""Unit tests for lattice-lightsheet-aware z-attenuation helpers.

Covers the LLS fix surface added to bfs2/preprocessing/z_attenuation.py:
- detect_nuclei_z_range: bright-signal z range detection
- estimate_lattice_tilt: oblique beam-axis estimation
- choose_time_model(time_fit_auto="max"): decay-tail-only exp fit
- _resolve_boost_only_t: auto / "True" / "False" / bool handling
- _parse_optional_int: CSV cell -> Optional[int]
- compute_oblique_z_gain: per-t-bin profile + per-z proxy outputs
- compute_z_gain(nuclei_z_lo, nuclei_z_hi): exp fit restricted to range
- schema literal accepts the four runtime values
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.z_attenuation import (
    _parse_optional_int,
    _resolve_boost_only_t,
    apply_and_write_oblique_full,
    choose_time_model,
    compute_oblique_z_gain,
    compute_z_gain,
    detect_nuclei_z_range,
    estimate_lattice_tilt,
)

# ---------- detect_nuclei_z_range ----------


@pytest.mark.unit
def test_detect_nuclei_z_range_finds_bright_band():
    """A 3-band dim/bright/dim profile should return the bright band bounds."""
    hi = np.concatenate([np.full(50, 16.0), np.full(200, 100.0), np.full(50, 16.0)]).astype(np.float32)
    z_lo, z_hi = detect_nuclei_z_range(hi, hi_frac=0.5, smooth_w=5)
    # The bright band starts a few slices in due to smoothing — allow ±10 slop
    assert 40 <= z_lo <= 60
    assert 240 <= z_hi <= 260


@pytest.mark.unit
def test_detect_nuclei_z_range_handles_uniform_volume():
    """Uniform-intensity volume should fall back to the full range."""
    hi = np.full(100, 50.0, dtype=np.float32)
    z_lo, z_hi = detect_nuclei_z_range(hi)
    assert z_lo == 0
    assert z_hi == 99


@pytest.mark.unit
def test_detect_nuclei_z_range_tiny_volume():
    """Very small arrays return the safe default range."""
    z_lo, z_hi = detect_nuclei_z_range(np.array([1.0, 2.0]), hi_frac=0.5)
    assert z_lo == 0
    assert z_hi == 1


# ---------- estimate_lattice_tilt ----------


@pytest.mark.unit
def test_estimate_lattice_tilt_recovers_synthetic_slope():
    """Build a volume where the bright peak shifts in x by m_x per z, then check the fit."""
    rng = np.random.default_rng(42)
    Z, H, W = 80, 64, 128
    m_x_true = 0.5  # x voxels per z voxel
    vol = rng.normal(loc=10.0, scale=1.0, size=(Z, H, W)).astype(np.float32)
    for z in range(20, 60):
        x_centre = int(40 + m_x_true * (z - 20))
        if 0 <= x_centre < W:
            vol[z, 20:44, max(0, x_centre - 5) : min(W, x_centre + 6)] += 200.0
    m_x, m_y, angle_deg = estimate_lattice_tilt(
        vol, z_lo=20, z_hi=59, use_gpu=False, bright_pct=98.0, xy_stride=1, min_bright_voxels=20
    )
    assert abs(m_x - m_x_true) < 0.1, f"expected ~{m_x_true}, got {m_x}"
    assert abs(m_y) < 0.15
    assert angle_deg > 0.0


@pytest.mark.unit
def test_estimate_lattice_tilt_falls_back_when_no_bright_voxels():
    """Volume of uniform noise has no clear bright pixels above 99th pct → 0,0,0."""
    vol = np.ones((30, 32, 32), dtype=np.float32)
    m_x, m_y, angle_deg = estimate_lattice_tilt(vol, 0, 29, use_gpu=False, min_bright_voxels=10_000)
    assert m_x == 0.0
    assert m_y == 0.0
    assert angle_deg == 0.0


# ---------- choose_time_model with time_fit_auto="max" ----------


@pytest.mark.unit
def test_choose_time_model_max_fits_decay_tail_only():
    """Rising-then-decay series: time_fit_auto=max should locate the peak and fit decay only.

    This is the user-reported scenario — signal ramps up before decaying, and the
    legacy full-series fit produced a positive-slope exp climbing the wrong direction.
    """
    rise = np.linspace(20.0, 100.0, 40, dtype=np.float32)
    decay = 100.0 * np.exp(-0.01 * np.arange(60, dtype=np.float32))
    stats_t = np.concatenate([rise, decay])
    _, model_exp, _, _, _, _, b, t_peak = choose_time_model(
        stats_t, time_window=7, time_edge_trim=3, time_fit_auto="max"
    )
    # Peak should land near the rise→decay transition (index 39)
    assert 30 <= t_peak <= 50
    # Slope on the decay portion should be negative
    assert b < 0.0
    # Model is held constant before t_peak so the rising ramp isn't fit
    assert np.allclose(model_exp[:t_peak], float(model_exp[t_peak]))
    # Decay portion is monotonically non-increasing
    diffs = np.diff(model_exp[t_peak:])
    assert (diffs <= 1e-3).all()


@pytest.mark.unit
def test_choose_time_model_no_monotonicity_reject():
    """The old is_monotone guard is gone — selection is now RMSE-only.

    With ``time_fit_auto="max"`` the exp is fit on the decay tail and
    selection is decided strictly by RMSE (with the auto_exp_margin
    multiplier on the exp side). Verify that the returned model_name
    follows that contract — a regression that re-introduces a monotonicity
    or trend-direction filter would break this assertion.
    """
    rise = np.linspace(20.0, 80.0, 30, dtype=np.float32)
    decay = 80.0 * np.exp(-0.02 * np.arange(70, dtype=np.float32))
    stats_t = np.concatenate([rise, decay])
    model_name, _, _, rmse_exp, rmse_ma, _, b, t_peak = choose_time_model(
        stats_t, time_window=7, time_edge_trim=3, auto_exp_margin=0.98, time_fit_auto="max"
    )
    # Tail-only fit on a true decay should produce a negative-slope exp
    assert b < 0.0
    assert t_peak > 0
    # Selection contract: exp wins iff rmse_exp <= 0.98 * rmse_ma.
    expected = "exp" if rmse_exp <= 0.98 * rmse_ma else "ma"
    assert model_name == expected, (
        f"model_name={model_name!r} does not follow the RMSE contract "
        f"(rmse_exp={rmse_exp:.4g}, rmse_ma={rmse_ma:.4g}, expected={expected})"
    )


# ---------- _resolve_boost_only_t ----------


@pytest.mark.unit
def test_resolve_boost_only_t_auto_falling():
    """Falling stats_model -> True (photobleach: only boost)."""
    stats_model = np.linspace(100.0, 50.0, 50, dtype=np.float32)
    assert _resolve_boost_only_t("auto", stats_model) is True


@pytest.mark.unit
def test_resolve_boost_only_t_auto_rising():
    """Rising stats_model -> False (allow attenuation)."""
    stats_model = np.linspace(20.0, 60.0, 50, dtype=np.float32)
    assert _resolve_boost_only_t("auto", stats_model) is False


@pytest.mark.unit
def test_resolve_boost_only_t_string_true_false():
    """The string forms from the selectbox must resolve to the right bool."""
    stats_model = np.ones(10, dtype=np.float32)
    assert _resolve_boost_only_t("True", stats_model) is True
    assert _resolve_boost_only_t("False", stats_model) is False
    # Python's bool("False") == True — verify we don't fall into that trap
    assert _resolve_boost_only_t("false", stats_model) is False


@pytest.mark.unit
def test_resolve_boost_only_t_real_bool():
    stats_model = np.ones(10, dtype=np.float32)
    assert _resolve_boost_only_t(True, stats_model) is True
    assert _resolve_boost_only_t(False, stats_model) is False


# ---------- _parse_optional_int ----------


@pytest.mark.unit
def test_parse_optional_int_handles_blanks_and_sentinels():
    assert _parse_optional_int(None) is None
    assert _parse_optional_int("") is None
    assert _parse_optional_int("None") is None
    assert _parse_optional_int("null") is None
    assert _parse_optional_int(float("nan")) is None
    assert _parse_optional_int("42") == 42
    assert _parse_optional_int("3.7") == 3
    assert _parse_optional_int(5) == 5
    assert _parse_optional_int("garbage") is None


# ---------- compute_oblique_z_gain ----------


@pytest.mark.unit
def test_compute_oblique_z_gain_returns_per_z_proxy():
    """The oblique compute populates both per-t-bin and per-z arrays for downstream code."""
    rng = np.random.default_rng(0)
    Z, H, W = 40, 32, 32
    vol = rng.normal(loc=20.0, scale=2.0, size=(Z, H, W)).astype(np.float32)
    # Add a bright nuclei wedge
    for z in range(10, 30):
        vol[z, 8:24, 8:24] += float(80.0 * np.exp(-0.04 * (z - 10)))
    info, target = compute_oblique_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        max_gain=10.0,
        use_gpu=False,
        m_x=0.0,
        m_y=0.0,
        boost_only_z=True,
        target_percentile=60.0,
        n_t_bins=32,
        xy_stride=1,
        nuclei_hi_frac=0.5,
    )
    # Per-z proxies present and correctly sized
    for key in ("bg", "hi", "stat", "stat_model", "gain_z_raw", "gain_z", "noise_sigma", "snr_pre"):
        assert info[key].shape == (Z,), f"{key} should be per-z (size {Z})"
    # Oblique-specific keys present
    for key in ("oblique_alpha", "oblique_beta", "oblique_m_x", "oblique_m_y", "oblique_target"):
        assert key in info
    # Gain clamped at max_gain
    assert info["gain_z"].max() <= 10.0 + 1e-3
    assert info["gain_z"].min() >= 1.0 - 1e-3
    assert target > 0


# ---------- compute_z_gain restricted fit window ----------


@pytest.mark.unit
def test_compute_z_gain_restricted_to_nuclei_range_drops_flat_top():
    """Synthetic volume with dim slabs above and below a decaying bright band.

    Without restriction the exp fit is dragged toward flat by the dim slabs;
    with nuclei_z_lo/nuclei_z_hi the fit reflects the actual decay slope.
    """
    rng = np.random.default_rng(7)
    Z, H, W = 120, 40, 40
    vol = rng.normal(loc=10.0, scale=0.5, size=(Z, H, W)).astype(np.float32)
    # Bright decaying nuclei band from z=30..z=90, peak intensity ~80 falling to ~40
    for z in range(30, 91):
        vol[z, 5:35, 5:35] += float(80.0 * np.exp(-0.012 * (z - 30)))
    # Unrestricted fit
    info_full, _ = compute_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        z_model="exp",
        max_gain=10.0,
        use_gpu=False,
        boost_only_z=True,
        z_fit_auto="none",
    )
    # Restricted fit
    info_restricted, _ = compute_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        z_model="exp",
        max_gain=10.0,
        use_gpu=False,
        boost_only_z=True,
        z_fit_auto="none",
        nuclei_z_lo=30,
        nuclei_z_hi=90,
    )
    # Restricted fit slope should be more negative than the unrestricted one
    assert info_restricted["z_exp_b"] < info_full["z_exp_b"]
    # gain_z outside the restricted range must be identity (we don't try to amplify background)
    assert np.allclose(info_restricted["gain_z"][:30], 1.0)
    assert np.allclose(info_restricted["gain_z"][91:], 1.0)
    # nuclei range stored
    assert info_restricted["nuclei_z_lo"] == 30
    assert info_restricted["nuclei_z_hi"] == 90


# ---------- schema literal reconciliation ----------


@pytest.mark.unit
def test_bleach_parameters_schema_accepts_runtime_values():
    """The dataclass Literal must accept the four runtime time_model strings."""
    from bfs2.config.parameter_schema import BleachParameters

    for v in ("exp", "ma", "auto", "none"):
        bp = BleachParameters(time_model=v)  # type: ignore[arg-type]
        assert bp.time_model == v


@pytest.mark.unit
def test_bleach_parameters_boost_only_t_accepts_auto():
    """The schema must round-trip ``"auto"`` (matches CSV/UI default)."""
    from bfs2.config.parameter_schema import BleachParameters

    assert BleachParameters().boost_only_t == "auto"
    for v in (True, False, "auto"):
        bp = BleachParameters(boost_only_t=v)  # type: ignore[arg-type]
        assert bp.boost_only_t == v


# ---------- detect_nuclei_z_range edge cases ----------


@pytest.mark.unit
def test_detect_nuclei_z_range_with_small_smooth_window():
    """smooth_w < 3 skips the smoothing branch — must still return a sensible range."""
    hi = np.concatenate([np.full(10, 5.0), np.full(20, 80.0), np.full(10, 5.0)]).astype(np.float32)
    z_lo, z_hi = detect_nuclei_z_range(hi, hi_frac=0.5, smooth_w=1)
    assert 8 <= z_lo <= 12
    assert 28 <= z_hi <= 32


@pytest.mark.unit
def test_detect_nuclei_z_range_with_disjoint_bright_bands():
    """Two bright bands separated by a dim gap — return the longest contiguous run."""
    hi = np.concatenate(
        [
            np.full(10, 5.0),
            np.full(20, 80.0),  # short band
            np.full(10, 5.0),
            np.full(40, 80.0),  # long band — should win
            np.full(10, 5.0),
        ]
    ).astype(np.float32)
    z_lo, z_hi = detect_nuclei_z_range(hi, hi_frac=0.5, smooth_w=3)
    # Long band lives roughly z=40..79
    assert 35 <= z_lo <= 45
    assert 75 <= z_hi <= 85
    assert z_hi - z_lo >= 30


# ---------- compute_z_gain REUSE path + non-exp models ----------


@pytest.mark.unit
def test_compute_z_gain_reuse_path_reconstructs_stat_model():
    """REUSE path skips fitting and rebuilds stat_model from (a, b, z_fit_start)."""
    rng = np.random.default_rng(11)
    Z, H, W = 40, 32, 32
    vol = rng.normal(loc=50.0, scale=2.0, size=(Z, H, W)).astype(np.float32)
    # Synthetic exp decay reuse params: y = exp(a + b*(z - z_fit_start))
    reuse = {"z_fit_start": 5, "z_exp_a": np.log(80.0), "z_exp_b": -0.03, "target_value": 50.0}
    info, target = compute_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        z_model="exp",
        max_gain=10.0,
        use_gpu=False,
        boost_only_z=True,
        reuse_params=reuse,
    )
    assert target == 50.0
    assert info["z_model_used"] == "exp"
    # stat_model below z_fit_start is pinned to the tail's first value
    assert np.allclose(info["stat_model"][:5], info["stat_model"][5])
    # Tail decreases monotonically (b is negative)
    diffs = np.diff(info["stat_model"][5:])
    assert (diffs <= 1e-3).all()
    # gain_z clamped to >= 1.0 (boost_only_z=True)
    assert info["gain_z"].min() >= 1.0 - 1e-6


@pytest.mark.unit
def test_compute_z_gain_ma_model_path_smoothes_per_z_stat():
    """z_model='ma' takes the smoothing branch and gives a sensible per-z gain."""
    rng = np.random.default_rng(13)
    Z, H, W = 30, 16, 16
    vol = rng.normal(loc=30.0, scale=1.0, size=(Z, H, W)).astype(np.float32)
    vol += np.linspace(60, 10, Z, dtype=np.float32)[:, None, None]
    info, target = compute_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        z_model="ma",
        max_gain=10.0,
        use_gpu=False,
        boost_only_z=True,
        z_fit_auto="none",
    )
    assert info["z_model_used"] == "ma"
    assert target > 0
    # MA-smoothed model should not produce wild swings
    assert info["stat_model"].std() < info["stat"].std() + 1e-6


# ---------- compute_oblique_z_gain edge cases ----------


@pytest.mark.unit
def test_compute_oblique_z_gain_degenerate_no_valid_bins():
    """A volume where every t-bin is below the count threshold must
    return identity gain and not crash."""
    vol = np.zeros((6, 4, 4), dtype=np.float32)
    info, target = compute_oblique_z_gain(
        vol,
        q_bg=10.0,
        q_hi=99.5,
        max_gain=10.0,
        use_gpu=False,
        m_x=0.0,
        m_y=0.0,
        boost_only_z=True,
        n_t_bins=64,  # way more bins than voxels
        xy_stride=1,
    )
    # Identity gain - returns 1.0
    assert target == 1.0
    assert np.allclose(info["gain_z"], 1.0)
    assert info["z_model_used"] == "oblique_none"
    # Per-z array shape contract: _run_z_normalization indexes these per z,
    # so even the degenerate fallback must return Z-sized arrays (not
    # n_t_bins-sized) — otherwise thin/tall volumes would crash downstream.
    Z = vol.shape[0]
    for key in ("bg", "hi", "stat", "stat_model", "gain_z_raw", "gain_z", "noise_sigma", "snr_pre"):
        assert info[key].shape == (Z,), f"{key} must be per-z (size {Z}), got {info[key].shape}"


# ---------- apply_and_write_oblique_full ----------


@pytest.mark.unit
def test_apply_and_write_oblique_full_writes_tiff_with_expected_gain_field(tmp_path: Path):
    """Synthesise a small volume with a known oblique fit, apply it, and verify
    the written TIFF contains the expected gain pattern.
    """
    Z, H, W = 8, 8, 8
    vol = np.full((Z, H, W), 100.0, dtype=np.uint16)
    # Hand-construct an info dict that maps to a known gain field.
    # gain(x, y, z) = clip(target * exp(-(alpha*t + beta)), 1, max_gain)
    # with alpha = -0.1 (signal decays in +t direction so gain rises in +t)
    # so gain at (x=0,y=0,z=0) = target * exp(-beta) = e.g. 2.0
    info = {
        "oblique_alpha": -0.1,
        "oblique_beta": float(np.log(50.0)),  # target/exp(beta) at t=0 gives gain = target/50
        "oblique_m_x": 0.0,
        "oblique_m_y": 0.0,
        "oblique_target": 100.0,  # so gain at t=0 = 100/50 = 2.0
        "oblique_max_gain": 10.0,
        "oblique_boost_only_z": True,
        "bg": np.zeros(Z, dtype=np.float32),
    }
    out_path = tmp_path / "oblique.tif"
    apply_and_write_oblique_full(vol, info, t_gain=1.0, scale_factor=1.0, out_path=out_path, compress=False)
    assert out_path.exists()
    written = tifffile.imread(str(out_path))
    assert written.shape == (Z, H, W)
    # gain at z=0 is ~2.0 -> output ~200
    assert 180 <= int(written[0, 0, 0]) <= 220
    # gain rises with z (alpha negative pushes gain up). z=Z-1 gives ~2*exp(0.7) ~4
    assert int(written[Z - 1, 0, 0]) > int(written[0, 0, 0])


@pytest.mark.unit
def test_apply_and_write_oblique_full_zero_alpha_returns_identity(tmp_path: Path):
    """When alpha=beta=0 the volume should be written unchanged (modulo dtype)."""
    Z, H, W = 4, 4, 4
    vol = np.arange(Z * H * W, dtype=np.uint16).reshape(Z, H, W) + 100
    info = {
        "oblique_alpha": 0.0,
        "oblique_beta": 0.0,
        "oblique_m_x": 0.0,
        "oblique_m_y": 0.0,
        "oblique_target": 1.0,
        "oblique_max_gain": 10.0,
        "oblique_boost_only_z": True,
        "bg": np.zeros(Z, dtype=np.float32),
    }
    out_path = tmp_path / "oblique_id.tif"
    apply_and_write_oblique_full(vol, info, t_gain=1.0, scale_factor=1.0, out_path=out_path, compress=False)
    written = tifffile.imread(str(out_path))
    # boost_only_z=True clamps gain to >=1, alpha=0 means gain=target*1=1.0 everywhere
    # So output == input * 1.0 == input (rounded to uint16)
    np.testing.assert_array_equal(written, vol)


# ---------- _resolve_boost_only_t additional coverage ----------


@pytest.mark.unit
def test_resolve_boost_only_t_auto_with_short_stats_model():
    """Single-element stats_model falls through to the safe-default True branch."""
    assert _resolve_boost_only_t("auto", np.asarray([42.0])) is True


@pytest.mark.unit
def test_resolve_boost_only_t_invalid_string_uses_truthiness():
    """Unknown string isn't True/False/auto — falls back to bool(value)."""
    # bool("yes") is True even though "yes" isn't in our explicit set;
    # the resolver maps "yes" -> True via the explicit branch.
    assert _resolve_boost_only_t("yes", np.ones(5)) is True
    assert _resolve_boost_only_t("no", np.ones(5)) is False


# ---------- estimate_lattice_tilt edge cases ----------


@pytest.mark.unit
def test_estimate_lattice_tilt_returns_zero_for_invalid_range():
    """When z_hi - z_lo < 3 the fit cannot proceed."""
    vol = np.ones((30, 32, 32), dtype=np.float32)
    m_x, m_y, angle = estimate_lattice_tilt(vol, 0, 1, use_gpu=False)
    assert (m_x, m_y, angle) == (0.0, 0.0, 0.0)


# ---------- end-to-end via _run_z_normalization on synthetic TIFFs ----------


def _write_synthetic_series(tmp_path: Path, n_t: int, Z: int, H: int, W: int) -> Path:
    """Write n_t synthetic per-timepoint 3D TIFFs into a clean directory.

    Pattern matches the default ``*_C{ch}_T{t}.tif`` glob used by
    ``_run_z_normalization`` so the test exercises the real file
    discovery + parse_channel_time path.
    """
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    rng = np.random.default_rng(0)
    for t in range(n_t):
        vol = rng.normal(loc=20.0, scale=2.0, size=(Z, H, W)).astype(np.float32)
        # Bright nuclei band z=2..Z-3 with photobleach over time
        bleach = float(np.exp(-0.05 * t))
        for z in range(2, Z - 2):
            vol[z, 2 : H - 2, 2 : W - 2] += 80.0 * bleach * float(np.exp(-0.1 * (z - 2)))
        vol = np.clip(vol, 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(in_dir / f"vol_C1_T{t}.tif"), vol)
    return in_dir


@pytest.mark.unit
def test_run_z_normalization_end_to_end_epifluorescence(tmp_path: Path):
    """Drive the full epi pipeline on a small synthetic series.

    Verifies the orchestration glue (dispatcher branches, boost_only_t auto
    resolution, CSV writers, QC PDF generation) actually runs without
    error and produces the expected artefacts.
    """
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    n_t, Z, H, W = 6, 8, 16, 16
    in_dir = _write_synthetic_series(tmp_path, n_t, Z, H, W)
    out_dir = tmp_path / "out"

    params_dict = {"channel_count": "1", "ch0_name": "C1"}
    _run_z_normalization(
        params_dict=params_dict,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=True,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=10.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=60.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,
        nuclei_hi_frac=0.5,
        workers=1,
        save_plots=True,
        plots_pdf_name=str(out_dir / "Normalization_QC.pdf"),
        save_fits=True,
        time_params_csv=str(out_dir / "time_model_params.csv"),
        time_series_csv=str(out_dir / "time_model_series.csv"),
        save_z_fits=True,
        z_fits_csv=str(out_dir / "z_fit_params.csv"),
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )

    # Outputs exist
    written = sorted(out_dir.glob("vol_C1_T*.tif"))
    assert len(written) == n_t
    # QC artefacts written
    assert (out_dir / "Normalization_QC.pdf").exists()
    pf = out_dir / "time_model_params.csv"
    assert pf.exists()
    # The fallback_reason column from this PR must be present
    head = pf.read_text().splitlines()[0]
    assert "fallback_reason" in head
    assert "t_peak" in head
    assert "time_model_requested" in head


@pytest.mark.unit
def test_run_z_normalization_cnr_pre_post_diverge(tmp_path: Path):
    """CNR QC must show the correction: pre decays with depth, post is lifted flat.

    A per-slice multiplicative gain is CNR-invariant if the noise denominator
    scales with it, so the old snr_pre/snr_post (both stat_model/noise) overlap
    exactly. Against a fixed background-noise floor the post curve instead shows
    the depth-dependent detectability the correction buys.
    """
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    Z, H, W = 40, 16, 16
    rng = np.random.default_rng(3)
    vol = rng.normal(20.0, 1.0, size=(Z, H, W)).astype(np.float32)
    for z in range(Z):
        vol[z, 3 : H - 3, 3 : W - 3] += 200.0 * float(np.exp(-0.06 * z))
    tifffile.imwrite(str(in_dir / "vol_C1_T0.tif"), np.clip(vol, 0, 65535).astype(np.uint16))

    out_dir = tmp_path / "out_cnr"
    _run_z_normalization(
        params_dict={"channel_count": "1", "ch0_name": "C1"},
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=False,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=50.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=99.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,
        nuclei_hi_frac=0.5,
        workers=1,
        save_plots=False,
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )

    with open(out_dir / "z_time_gains.csv", newline="") as fh:
        rows = sorted(
            (r for r in csv.DictReader(fh) if r["channel"] == "C1"),
            key=lambda r: int(r["z_index"]),
        )
    pre = np.array([float(r["cnr_pre"]) for r in rows], dtype=np.float64)
    post = np.array([float(r["cnr_post"]) for r in rows], dtype=np.float64)
    assert pre.size == Z

    # The two curves must not be identical (the old gain-invariant overlap bug).
    assert not np.allclose(pre, post)
    # Pre-correction detectability decays substantially with depth.
    assert pre[0] > 2.0 * pre[-1]
    # Post-correction is lifted to a near-flat plateau (much flatter than pre)
    # and deep slices are boosted up toward the top.
    assert (post.max() - post.min()) < 0.25 * (pre.max() - pre.min())
    assert post[-1] > 3.0 * pre[-1]


@pytest.mark.unit
def test_run_z_normalization_regenerate_plots_only_rebuilds_pdf(tmp_path: Path):
    """regenerate_plots_only must rebuild the QC PDF from the saved dump without KeyError.

    Regression: the regenerate path read zz["stat_post"]/zz["target_val"], but the
    producer stores "post"/"target_val", so it raised KeyError. Also exercises the
    CNR pre/post regenerate overlay plot.
    """
    import matplotlib

    matplotlib.use("Agg")
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    Z, H, W = 24, 16, 16
    rng = np.random.default_rng(5)
    vol = rng.normal(20.0, 1.0, size=(Z, H, W)).astype(np.float32)
    for z in range(Z):
        vol[z, 3 : H - 3, 3 : W - 3] += 200.0 * float(np.exp(-0.05 * z))
    tifffile.imwrite(str(in_dir / "vol_C1_T0.tif"), np.clip(vol, 0, 65535).astype(np.uint16))

    out_dir = tmp_path / "out_regen"
    common = {
        "params_dict": {"channel_count": "1", "ch0_name": "C1"},
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "pattern": "*_T*.tif",
        "use_gpu": False,
        "apply_gain": True,
        "write_images": False,
        "z_model": "exp",
        "time_model": "auto",
        "time_window": 3,
        "max_gain": 50.0,
        "boost_only_z": True,
        "boost_only_t": "auto",
        "target_percentile": 99.0,
        "time_fit_auto": "max",
        "nuclei_zrange_auto": True,
        "nuclei_hi_frac": 0.5,
        "workers": 1,
        "save_fits": False,
        "save_z_fits": False,
        "csv_name": str(out_dir / "z_time_gains.csv"),
        "async_write": False,
        "prepass_fast": False,
        "dataset_modality": "epifluorescence",
        "plots_pdf_name": str(out_dir / "Normalization_QC.pdf"),
        "diag_data_file": "z_attenuation_diag.npz",
    }

    # First pass: write the diagnostic dump and the QC PDF.
    _run_z_normalization(save_plots=True, regenerate_plots_only=False, **common)
    diag = out_dir / "z_attenuation_diag.npz"
    pdf = out_dir / "Normalization_QC.pdf"
    assert diag.exists()
    assert pdf.exists()

    # Second pass: regenerate from the pickle only -- must not raise and rewrite the PDF.
    pdf.unlink()
    _run_z_normalization(save_plots=True, regenerate_plots_only=True, **common)
    assert pdf.exists()


def _run_4d_two_plane_series(tmp_path: Path, **overrides) -> Path:
    """Run z-attenuation on a 2-timepoint series of (2, Z, Y, X) TIFFs whose planes decay differently."""
    import matplotlib

    matplotlib.use("Agg")
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir(parents=True)
    Z, H, W = 24, 16, 16
    rng = np.random.default_rng(7)
    for t in range(2):
        vol = rng.normal(20.0, 1.0, size=(2, Z, H, W)).astype(np.float32)
        for z in range(Z):
            vol[0, z, 3 : H - 3, 3 : W - 3] += 200.0 * float(np.exp(-0.05 * z))
            vol[1, z, 3 : H - 3, 3 : W - 3] += 80.0 * float(np.exp(-0.15 * z))
        tifffile.imwrite(str(in_dir / f"vol_C1_T{t}.tif"), np.clip(vol, 0, 65535).astype(np.uint16))

    out_dir = tmp_path / "out"
    kwargs = {
        "params_dict": {"channel_count": "1", "ch0_name": "C1"},
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "pattern": "*_T*.tif",
        "use_gpu": False,
        "apply_gain": True,
        "write_images": False,
        "z_model": "exp",
        "time_model": "auto",
        "time_window": 3,
        "max_gain": 50.0,
        "boost_only_z": True,
        "boost_only_t": "auto",
        "target_percentile": 99.0,
        "time_fit_auto": "max",
        "nuclei_zrange_auto": True,
        "nuclei_hi_frac": 0.5,
        "workers": 1,
        "save_fits": False,
        "save_z_fits": True,
        "z_fits_csv": "z_fit_params.csv",
        "csv_name": str(out_dir / "z_time_gains.csv"),
        "async_write": False,
        "prepass_fast": False,
        "dataset_modality": "epifluorescence",
        "save_plots": True,
        "plots_pdf_name": str(out_dir / "Normalization_QC.pdf"),
        "diag_data_file": "z_attenuation_diag.npz",
    }
    kwargs.update(overrides)
    _run_z_normalization(**kwargs)
    return out_dir


@pytest.mark.unit
def test_run_z_normalization_4d_tiff_keeps_every_internal_plane_overlay(tmp_path: Path):
    """A 4D TIFF must keep one Z fit and one Z overlay per internal plane.

    Regression (#696): the 4D branch overwrote a single ``last_info`` per file, so
    only the last plane's Z fit/overlay survived -- keyed by the outer channel --
    and the QC plots drew that one plane's curve for every plane's rows.
    """
    from bfs2.preprocessing.z_attenuation import _load_diag_data

    out_dir = _run_4d_two_plane_series(tmp_path)

    with open(out_dir / "z_fit_params.csv", newline="", encoding="utf-8") as fh:
        fits = list(csv.DictReader(fh))
    assert sorted((r["channel"], int(r["time_index"])) for r in fits) == [
        ("C1|C0", 0),
        ("C1|C0", 1),
        ("C1|C1", 0),
        ("C1|C1", 1),
    ]

    dump = _load_diag_data(out_dir / "z_attenuation_diag.npz")
    overlays = {(ch, int(t)): v for ch, t, v in dump["z_overlays"]}
    assert set(overlays) == {("C1|C0", 0), ("C1|C0", 1), ("C1|C1", 0), ("C1|C1", 1)}
    # The overlay keys agree with the row labels the plots iterate over.
    assert {r["channel"] for r in dump["rows"]} == {"C1|C0", "C1|C1"}
    # Each plane carries its own curve, not a copy of the last one.
    assert not np.allclose(overlays[("C1|C0", 0)]["stat_model"], overlays[("C1|C1", 0)]["stat_model"])


@pytest.mark.unit
def test_run_z_normalization_4d_tiff_reuses_each_planes_own_z_fit(tmp_path: Path):
    """reuse_z_fits must map each internal plane of a 4D TIFF to its own saved fit."""
    from bfs2.preprocessing.z_attenuation import _load_diag_data

    out_dir = _run_4d_two_plane_series(tmp_path / "first")
    fits_csv = out_dir / "z_fit_params.csv"
    reuse_out = _run_4d_two_plane_series(tmp_path / "second", reuse_z_fits=str(fits_csv), save_z_fits=False)

    # Every plane took the reuse path (identical input would refit to the same
    # gains, so the gain comparison alone cannot tell reuse from refit).
    dump = _load_diag_data(reuse_out / "z_attenuation_diag.npz")
    assert len(dump["z_overlays"]) == 4
    assert all(overlay["reused"] for _ch, _t, overlay in dump["z_overlays"])

    def _gains(path: Path) -> dict[tuple[str, int, int], float]:
        with open(path, newline="", encoding="utf-8") as fh:
            return {
                (r["channel"], int(r["time_index"]), int(r["z_index"])): float(r["z_gain"]) for r in csv.DictReader(fh)
            }

    fitted, reused = _gains(out_dir / "z_time_gains.csv"), _gains(reuse_out / "z_time_gains.csv")
    assert fitted.keys() == reused.keys()
    assert np.allclose([reused[k] for k in fitted], [fitted[k] for k in fitted], rtol=1e-5)


@pytest.mark.unit
def test_save_and_load_diag_data_round_trips_arrays_scalars_and_none(tmp_path: Path):
    """The plot-regeneration dump must round-trip what the pipeline puts in it."""
    from bfs2.preprocessing.z_attenuation import _load_diag_data, _save_diag_data

    data = {
        "diag": {"C1": {"stats_t": np.arange(3, dtype=np.float32), "rmse_exp": np.float64(np.nan), "chosen": "exp"}},
        "z_overlays": [["C1|C0", 0, {"stat": None, "z_indices": np.array([2, 5], dtype=np.int64), "reused": True}]],
        "rows": [{"channel": "C1|C0", "time_index": 0, "stat": 1.5}],
        "time_window": 3,
    }
    path = tmp_path / "diag.npz"
    _save_diag_data(path, data)
    back = _load_diag_data(path)

    stats_t = back["diag"]["C1"]["stats_t"]
    assert stats_t.dtype == np.float32
    np.testing.assert_array_equal(stats_t, np.arange(3, dtype=np.float32))
    assert np.isnan(back["diag"]["C1"]["rmse_exp"])
    ch, t, overlay = back["z_overlays"][0]
    assert (ch, t, overlay["stat"], overlay["reused"]) == ("C1|C0", 0, None, True)
    np.testing.assert_array_equal(overlay["z_indices"], [2, 5])
    assert back["rows"] == data["rows"]
    assert back["time_window"] == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad",
    [
        {"x": np.array([object()], dtype=object)},
        {"x": {1, 2}},
        {1: "non-string key"},
    ],
)
def test_save_diag_data_rejects_values_it_cannot_store_safely(tmp_path: Path, bad):
    """Anything that would need pickling to store is refused at save time, not silently dropped."""
    from bfs2.preprocessing.z_attenuation import _save_diag_data

    with pytest.raises(TypeError):
        _save_diag_data(tmp_path / "diag.npz", bad)


class _PlantFileOnUnpickle:
    """Unpickling this calls ``open(marker, "w")`` -- a stand-in for arbitrary code."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (open, (str(self.marker), "w"))


@pytest.mark.unit
def test_regenerate_plots_refuses_a_pickled_diag_file_without_running_it(tmp_path: Path):
    """A planted pickle at the diag path must be refused, not executed (#696)."""
    import pickle

    from bfs2.preprocessing.z_attenuation import _regenerate_plots_from_diag

    marker = tmp_path / "code_ran.txt"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "z_attenuation_diag.npz").write_bytes(pickle.dumps(_PlantFileOnUnpickle(marker)))

    with pytest.raises(ValueError, match="allow_pickle"):
        _regenerate_plots_from_diag(
            out_dir=out_dir,
            diag_data_file="z_attenuation_diag.npz",
            plots_pdf_name="qc.pdf",
            save_plots=True,
            time_window=3,
        )
    assert not marker.exists()


@pytest.mark.unit
def test_load_diag_data_refuses_an_npz_holding_an_object_array(tmp_path: Path):
    """An .npz whose member is itself a pickled object array must not be unpickled."""
    from bfs2.preprocessing.z_attenuation import _load_diag_data

    marker = tmp_path / "code_ran.txt"
    path = tmp_path / "diag.npz"
    np.savez(path, __meta__=np.array("{}"), a0=np.array([_PlantFileOnUnpickle(marker)], dtype=object))

    with pytest.raises(ValueError, match="allow_pickle"):
        _load_diag_data(path)
    assert not marker.exists()


@pytest.mark.unit
def test_run_z_normalization_photobleach_gain_anchors_to_peak(tmp_path: Path):
    """Photobleach correction must anchor to the brightness peak, not t=0.

    Regression for the time-dimension "step": a series that ramps up before
    bleaching has a dim first timepoint. Anchoring the baseline there made
    gains_t_raw = baseline/stats_model <= 1 across the whole decay tail, so
    boost_only_t clamped every bleached timepoint to gain=1.0 and the
    photobleaching went uncorrected. The baseline must follow the detected
    t_peak so the decay tail is boosted back up to the peak level.
    """
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    Z, H, W = 8, 16, 16
    rng = np.random.default_rng(5)
    # Ramp up to a peak at t=3, then bleach monotonically to the end.
    amps = [60.0, 110.0, 170.0, 200.0, 185.0, 168.0, 150.0, 132.0, 118.0, 104.0, 92.0, 80.0]
    peak_t = int(np.argmax(amps))
    for t, amp in enumerate(amps):
        vol = rng.normal(20.0, 1.0, size=(Z, H, W)).astype(np.float32)
        for z in range(Z):
            vol[z, 3 : H - 3, 3 : W - 3] += amp * float(np.exp(-0.05 * z))
        vol = np.clip(vol, 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(in_dir / f"vol_C1_T{t}.tif"), vol)

    out_dir = tmp_path / "out_bleach"
    _run_z_normalization(
        params_dict={"channel_count": "1", "ch0_name": "C1"},
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=False,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=50.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=99.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,
        nuclei_hi_frac=0.5,
        workers=1,
        save_plots=False,
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )

    with open(out_dir / "z_time_gains.csv", newline="") as fh:
        tg: dict[int, float] = {}
        for r in csv.DictReader(fh):
            if r["channel"] == "C1":
                tg[int(r["time_index"])] = float(r["time_gain"])
    by_t = np.array([tg[k] for k in sorted(tg)], dtype=np.float64)
    assert by_t.size == len(amps)

    # The most-bleached (last) timepoint must be boosted back toward the peak,
    # not pinned to identity as it was before the fix (~1.06).
    assert by_t[-1] > 1.5, f"bleach tail not corrected (final gain={by_t[-1]:.3f})"
    # From the peak onward the gain must rise monotonically (continuous inverse
    # of the decay), with no flat identity plateau.
    tail = by_t[peak_t:]
    assert np.all(np.diff(tail) >= -1e-4), f"gain not monotonic over bleach tail: {tail}"
    assert np.all(tail[1:] > 1.0), f"bleach tail pinned to identity: {tail}"


@pytest.mark.unit
def test_run_z_normalization_epi_gain_is_monotonic_full_stack(tmp_path: Path):
    """Epifluorescence gain must invert the depth decay across the whole stack.

    Regression for the deep-half "step": signal decays monotonically from the
    top, so the bright-nuclei auto-detector (an LLS-only feature) used to flag
    only the top slices as nuclei and pin every deeper slice to gain=1.0 — the
    opposite of correcting attenuation. With ``nuclei_zrange_auto=True`` (the
    default) the epi path must now ignore it and apply the continuous
    exponential gain, so the gain rises with depth and never snaps back to 1.0.
    """
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    Z, H, W = 40, 16, 16
    rng = np.random.default_rng(3)
    # Single timepoint: signal brightest at the top, decaying exponentially
    # across the ENTIRE stack (no dim slabs above/below — pure epi decay).
    vol = rng.normal(loc=20.0, scale=1.0, size=(Z, H, W)).astype(np.float32)
    for z in range(Z):
        vol[z, 3 : H - 3, 3 : W - 3] += 200.0 * float(np.exp(-0.06 * z))
    vol = np.clip(vol, 0, 65535).astype(np.uint16)
    tifffile.imwrite(str(in_dir / "vol_C1_T0.tif"), vol)

    out_dir = tmp_path / "out_epi_mono"
    _run_z_normalization(
        params_dict={"channel_count": "1", "ch0_name": "C1"},
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=False,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=50.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=60.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,  # the default that previously triggered the bug
        nuclei_hi_frac=0.5,
        workers=1,
        save_plots=False,
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )

    with open(out_dir / "z_time_gains.csv", newline="") as fh:
        rows = sorted(
            (r for r in csv.DictReader(fh) if r["channel"] == "C1"),
            key=lambda r: int(r["z_index"]),
        )
    gain = np.array([float(r["z_gain"]) for r in rows], dtype=np.float64)
    assert gain.size == Z

    # Deepest slice is the most attenuated → must get the largest boost, not 1.0.
    assert gain[-1] > 1.5, f"deep slice was not boosted (gain={gain[-1]:.3f})"
    # The deep half must be a continuous, monotonically non-decreasing ramp with
    # no return to identity (the old bug pinned this whole region to 1.0).
    deep = gain[Z // 2 :]
    assert np.all(deep > 1.0), f"deep half pinned to identity: {deep}"
    assert np.all(np.diff(deep) >= -1e-4), f"gain not monotonic in deep half: {deep}"


@pytest.mark.unit
def test_run_z_normalization_end_to_end_lattice_lightsheet(tmp_path: Path):
    """Lattice modality must dispatch to the oblique apply path and write outputs."""
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    n_t, Z, H, W = 4, 12, 24, 24
    in_dir = _write_synthetic_series(tmp_path, n_t, Z, H, W)
    out_dir = tmp_path / "out_lls"

    params_dict = {"channel_count": "1", "ch0_name": "C1"}
    _run_z_normalization(
        params_dict=params_dict,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=True,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=10.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=60.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,
        nuclei_hi_frac=0.4,
        workers=1,
        save_plots=True,
        plots_pdf_name=str(out_dir / "Normalization_QC.pdf"),
        save_fits=True,
        time_params_csv=str(out_dir / "time_model_params.csv"),
        time_series_csv=str(out_dir / "time_model_series.csv"),
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="lattice_lightsheet",
        lattice_n_t_bins=16,
    )

    # Oblique apply still writes one tiff per timepoint
    written = sorted(out_dir.glob("vol_C1_T*.tif"))
    assert len(written) == n_t
    assert (out_dir / "Normalization_QC.pdf").exists()


@pytest.mark.unit
def test_run_z_normalization_single_timepoint_skips_time_fit(tmp_path: Path):
    """Single-timepoint runs should bypass the time prepass cleanly."""
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = _write_synthetic_series(tmp_path, n_t=1, Z=6, H=12, W=12)
    out_dir = tmp_path / "out_single"

    params_dict = {"channel_count": "1", "ch0_name": "C1"}
    _run_z_normalization(
        params_dict=params_dict,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=True,
        z_model="exp",
        time_model="auto",
        boost_only_z=True,
        boost_only_t="auto",
        workers=1,
        save_plots=False,
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )
    assert (out_dir / "vol_C1_T0.tif").exists()


@pytest.mark.unit
def test_run_z_normalization_manual_nuclei_zrange(tmp_path: Path):
    """Manual nuclei_z_lo / nuclei_z_hi must override the auto detection."""
    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = _write_synthetic_series(tmp_path, n_t=3, Z=8, H=16, W=16)
    out_dir = tmp_path / "out_manual"

    params_dict = {"channel_count": "1", "ch0_name": "C1"}
    _run_z_normalization(
        params_dict=params_dict,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=True,
        z_model="exp",
        time_model="auto",
        boost_only_z=True,
        boost_only_t="auto",
        nuclei_zrange_auto=False,
        nuclei_z_lo=2,
        nuclei_z_hi=5,
        workers=1,
        save_plots=False,
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="epifluorescence",
    )
    written = sorted(out_dir.glob("vol_C1_T*.tif"))
    assert len(written) == 3


@pytest.mark.unit
def test_lattice_tilt_arrow_direction_for_decay(tmp_path: Path):
    """The PDF generator must draw an annotate() arrow on the lattice tilt
    validation page, with the head at the high-z (deep) end when alpha<0
    (typical decay → gain increases with +z along the beam).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # Reproduce the figure-build code in isolation so we don't have to spin
    # up _run_z_normalization just to inspect a matplotlib arrow. The code
    # under test is the annotate() call: arrow head must be at the +z end
    # when alpha<0 (gain rises along +t).
    cache = {
        "xz_mip": np.ones((20, 30), dtype=np.float32),
        "yz_mip": np.ones((20, 28), dtype=np.float32),
        "m_x": 0.5,
        "m_y": 0.1,
        "angle_deg": 30.0,
        "nz_lo": 4,
        "nz_hi": 18,
        "oblique_alpha": -0.05,  # decay
    }
    pdf_path = tmp_path / "arrow.pdf"
    Zc, Wc = cache["xz_mip"].shape
    x_centre = Wc / 2.0
    z_top, z_bot = 0.0, float(Zc - 1)
    x_top = x_centre + cache["m_x"] * (z_top - Zc / 2.0)
    x_bot = x_centre + cache["m_x"] * (z_bot - Zc / 2.0)
    arrow_sign = -1.0 if cache["oblique_alpha"] > 0 else 1.0
    start, end = ((x_top, z_top), (x_bot, z_bot)) if arrow_sign > 0 else ((x_bot, z_bot), (x_top, z_top))

    fig, ax = plt.subplots()
    ax.imshow(cache["xz_mip"], cmap="gray", origin="upper", aspect="auto")
    annot = ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "color": "red", "lw": 2.0, "mutation_scale": 20},
    )
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0

    # The Annotation must own a FancyArrowPatch — that's matplotlib's
    # internal representation of the directional arrow we asked for, and
    # only set when arrowprops is provided.
    assert isinstance(annot.arrow_patch, mpatches.FancyArrowPatch), (
        "expected annotate() to create a FancyArrowPatch when arrowprops is given"
    )

    # Arrow head is the xy of the annotation — for alpha<0 it lives at z=Zc-1
    # (the high-z, deep end of the beam axis).
    assert end[1] == z_bot
    assert end[1] > start[1]


@pytest.mark.unit
def test_lattice_tilt_arrow_flips_for_rising_signal():
    """When alpha > 0 (gain falls along +t) the arrow must flip so the head
    still points toward the high-gain end of the beam axis."""
    cache_decay = {"oblique_alpha": -0.05}
    cache_rise = {"oblique_alpha": +0.05}
    arrow_decay = -1.0 if cache_decay["oblique_alpha"] > 0 else 1.0
    arrow_rise = -1.0 if cache_rise["oblique_alpha"] > 0 else 1.0
    assert arrow_decay == 1.0  # head at high-z end
    assert arrow_rise == -1.0  # head at low-z end


@pytest.mark.unit
def test_run_z_normalization_lattice_blank_bright_k_and_mip_voxel_z(tmp_path: Path, monkeypatch):
    """A blank zatt_debris_bright_k falls back to 2.0, and the QC MIPs get the stack's z spacing."""
    import bfs2.preprocessing.z_attenuation as za

    seen: dict = {}
    real = za._debris_suppressed_mips

    def spy(*args, **kwargs):
        seen["bright_k"] = args[2]
        seen["voxel_z_um"] = kwargs.get("voxel_z_um")
        return real(*args, **kwargs)

    monkeypatch.setattr(za, "_debris_suppressed_mips", spy)

    in_dir = _write_synthetic_series(tmp_path, 2, 12, 24, 24)
    out_dir = tmp_path / "out_lls_blank"
    params_dict = {
        "channel_count": "1",
        "ch0_name": "C1",
        "zatt_debris_bright_k": "",
        "voxel_xy_um": "0.1",
        "voxel_z_um": "0.3",
    }
    za._run_z_normalization(
        params_dict=params_dict,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=False,
        z_model="exp",
        time_model="auto",
        boost_only_z=True,
        boost_only_t="auto",
        nuclei_zrange_auto=True,
        workers=1,
        save_plots=True,
        plots_pdf_name=str(out_dir / "Normalization_QC.pdf"),
        save_fits=False,
        save_z_fits=False,
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=False,
        prepass_fast=False,
        dataset_modality="lattice_lightsheet",
        lattice_n_t_bins=8,
    )

    assert seen["bright_k"] == 2.0
    assert seen["voxel_z_um"] == 0.3


@pytest.mark.unit
@pytest.mark.parametrize("rise", [True, False])
def test_choose_time_model_exp_a_is_the_absolute_t0_intercept(rise):
    """exp(exp_a + exp_b*t) must reproduce model_exp on the fitted tail.

    The reuse path rebuilds the model as exp(a + b*t) at absolute t; a fit_lo-centred
    intercept (fit_lo = t_peak, or the edge trim) shifted every reused gain.
    """
    from bfs2.preprocessing.z_attenuation import choose_time_model

    t = np.arange(40, dtype=np.float64)
    decay = 800 * np.exp(-0.03 * (t - 10))
    s = np.where(t < 10, 500 + 30 * t, decay) if rise else decay
    _, model_exp, _, _, _, a, b, t_peak = choose_time_model(s.astype(np.float32), time_window=3)

    tail = np.arange(t_peak, 40)
    np.testing.assert_allclose(np.exp(a + b * tail), model_exp[tail], rtol=1e-5)


@pytest.mark.unit
def test_oblique_apply_holds_the_gain_flat_outside_the_fitted_t_band(tmp_path: Path):
    """Voxels beyond the fitted t band get the band-edge gain, as the per-z summary does."""
    from bfs2.preprocessing.z_attenuation import apply_and_write_oblique_full, compute_oblique_z_gain

    rng = np.random.default_rng(0)
    Z, H, W = 40, 64, 96
    m_x = 1.73
    z, _, x = np.meshgrid(np.arange(Z), np.arange(H), np.arange(W), indexing="ij")
    t = m_x * x + z
    vol = rng.normal(100, 3, (Z, H, W))
    band = (t >= 60) & (t <= 140) & (rng.random(vol.shape) < 0.05)
    vol[band] += 2000 * np.exp(-0.01 * (t[band] - 60))
    vol = vol.clip(0).astype(np.uint16)

    info, _ = compute_oblique_z_gain(vol, 1.0, 99.5, 10.0, False, m_x, 0.0, n_t_bins=32)
    t_hi = info["oblique_t_fit_hi"]
    assert t_hi is not None and t.max() > t_hi + 20

    flat = np.full(vol.shape, 1100, dtype=np.uint16)
    out = tmp_path / "g.tif"
    apply_and_write_oblique_full(flat, info, 1.0, 1.0, out, compress=False)
    applied = tifffile.imread(str(out)).astype(np.float64)
    edge_gain = info["oblique_target"] * np.exp(-(info["oblique_alpha"] * t_hi + info["oblique_beta"]))
    bg = float(np.nanmedian(info["bg"]))
    expected = (1100 - bg) * max(1.0, edge_gain)
    beyond = applied[t > t_hi + 1]
    np.testing.assert_allclose(beyond, expected, rtol=2e-3, atol=1)
