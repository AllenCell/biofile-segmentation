"""Unit tests for label-free held-out evaluation pure functions."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.training.labelfree_eval import (
    _global_ssim,
    per_z_intensity_profile,
    regression_metrics,
    write_z_profile_csv,
    z_attenuation_profiles,
)


@pytest.mark.unit
def test_regression_metrics_identity_is_perfect():
    """Test that identical volumes yield ssim~1, nrmse~0, mae~0, perfect pearson."""
    rng = np.random.default_rng(0)
    vol = rng.standard_normal((4, 8, 8))
    m = regression_metrics(vol, vol)
    assert set(m) == {"psnr", "pearson", "mse", "ssim", "nrmse", "mae"}
    assert m["mse"] == pytest.approx(0.0, abs=1e-12)
    assert m["mae"] == pytest.approx(0.0, abs=1e-12)
    assert m["nrmse"] == pytest.approx(0.0, abs=1e-12)
    assert m["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert m["pearson"] == pytest.approx(1.0, abs=1e-9)
    assert m["psnr"] == float("inf")


@pytest.mark.unit
def test_regression_metrics_ordering_better_pred_higher_ssim():
    """Test that a closer prediction has higher ssim and lower mae/nrmse."""
    rng = np.random.default_rng(1)
    target = rng.standard_normal((4, 8, 8))
    good = target + 0.05 * rng.standard_normal(target.shape)
    bad = target + 0.5 * rng.standard_normal(target.shape)
    mg = regression_metrics(good, target)
    mb = regression_metrics(bad, target)
    assert mg["ssim"] > mb["ssim"]
    assert mg["mae"] < mb["mae"]
    assert mg["nrmse"] < mb["nrmse"]
    assert mg["mse"] < mb["mse"]


@pytest.mark.unit
def test_global_ssim_numpy_fallback_matches_identity():
    """Test the numpy SSIM fallback gives ~1 for identity and <1 for noisy."""
    rng = np.random.default_rng(2)
    target = rng.standard_normal(1000)
    data_range = float(target.max() - target.min())
    # Identity through the fallback (force numpy path by calling helper directly).
    ssim_same = _global_ssim(target.copy(), target.copy(), data_range)
    assert ssim_same == pytest.approx(1.0, abs=1e-9)
    noisy = target + 0.5 * rng.standard_normal(target.shape)
    ssim_noisy = _global_ssim(noisy, target, data_range)
    assert ssim_noisy < ssim_same
    assert -1.0 <= ssim_noisy <= 1.0


@pytest.mark.unit
def test_global_ssim_constant_target():
    """Test SSIM on a constant target is 1 only for an exact-match prediction."""
    const = np.full(100, 3.0)
    assert _global_ssim(const.copy(), const.copy(), 0.0) == pytest.approx(1.0)
    assert _global_ssim(const + 1.0, const, 0.0) == pytest.approx(0.0)


@pytest.mark.unit
def test_per_z_intensity_profile_known_array():
    """Test per-Z mean is computed over non-Z axes for a known volume."""
    vol = np.zeros((3, 2, 2), dtype=np.float64)
    vol[0] = 1.0
    vol[1] = 2.0
    vol[2] = 5.0
    prof = per_z_intensity_profile(vol)
    assert prof.shape == (3,)
    np.testing.assert_allclose(prof, [1.0, 2.0, 5.0])


@pytest.mark.unit
def test_per_z_intensity_profile_1d_passthrough():
    """Test a 1D input is returned as its own per-Z profile."""
    arr = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(per_z_intensity_profile(arr), arr)


@pytest.mark.unit
def test_z_attenuation_profiles_ratio():
    """Test pred/target per-Z ratio surfaces attenuation."""
    target = np.ones((3, 2, 2), dtype=np.float64)
    target[1] = 2.0
    target[2] = 4.0
    pred = np.ones((3, 2, 2), dtype=np.float64)
    pred_z, target_z, ratio = z_attenuation_profiles(pred, target)
    np.testing.assert_allclose(target_z, [1.0, 2.0, 4.0])
    np.testing.assert_allclose(pred_z, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(ratio, [1.0, 0.5, 0.25])


@pytest.mark.unit
def test_write_z_profile_csv_header_and_lf_endings(tmp_path):
    """Test the z-profile CSV has the right header and LF line endings."""
    rows = [
        ("vol_a", 0, 1.0, 0.9, 0.9),
        ("vol_a", 1, 2.0, 1.0, 0.5),
    ]
    out = write_z_profile_csv(rows, tmp_path / "z_profile.csv")
    assert out.exists()
    raw = out.read_bytes()
    assert b"\r\n" not in raw  # LF-only per repo policy
    text = raw.decode()
    lines = text.splitlines()
    assert lines[0] == "volume,z,target_mean,pred_mean,ratio"
    assert lines[1] == "vol_a,0,1.0,0.9,0.9"
    assert text.endswith("\n")
