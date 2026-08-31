"""Tile-norm-derived level suggestions for the constant denoise rescale.

The constant recast stays a single whole-dataset rescale; these tests cover the
SUGGESTED levels: raw_max and the denoised float out_min/out_max are derived
from the tile-normalization statistic (per-tile P1/P99 over a YX lattice),
which is robust to spatial background gradients that skew one global
histogram percentile.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.preprocessing.denoise_cp3_runner import (
    _compute_float_stats_from_flats,
    _tile_norm_levels,
)
from bfs2.preprocessing.intensity_analysis import compute_float_stats, tile_norm_levels


def _gradient_volume():
    """Z=4 volume with a strong YX background gradient and one bright corner tile."""
    z, y, x = 4, 128, 128
    yy = np.linspace(0, 400, y, dtype=np.float32)[:, None]
    vol = np.broadcast_to(yy, (z, y, x)).copy()  # background ramp 0..400
    vol[:, :16, :16] += 5000.0  # bright tile (signal)
    return vol


@pytest.mark.unit
def test_tile_norm_levels_sees_through_a_background_gradient():
    vol = _gradient_volume()
    tile_low, tile_high = tile_norm_levels(vol)
    # the ceiling comes from the bright tile, not the gradient
    assert tile_high > 4000
    # the floor is the typical local background, far below the global p99
    assert tile_low < np.percentile(vol, 99)
    assert tile_low < 400


@pytest.mark.unit
def test_tile_norm_levels_degenerate_inputs():
    for fn in (tile_norm_levels, _tile_norm_levels):
        assert fn(np.zeros((8,))) == (0.0, 0.0)
        lo, hi = fn(np.full((4, 4), 7.0))
        assert lo == 7.0 and hi == 7.0
        # zero-size leading dim: every tile is empty -> min/max fallback
        assert fn(np.zeros((0, 32, 32), dtype=np.float32)) == (0.0, 0.0)


@pytest.mark.unit
def test_tile_norm_levels_ignores_non_finite_voxels():
    """Denoise artifacts (NaN/inf) must not poison the levels or make
    int(tile_high * 2) raise downstream."""
    for fn in (tile_norm_levels, _tile_norm_levels):
        v = np.full((2, 64, 64), 10.0, dtype=np.float32)
        v[:, :16, :16] = 100.0
        clean = fn(v.copy())
        v[0, 0, 0] = np.nan
        v[1, -1, -1] = np.inf
        lo, hi = fn(v)
        assert np.isfinite(lo) and np.isfinite(hi)
        assert (lo, hi) == pytest.approx(clean, rel=1e-3)
        assert int(hi * 2) == int(clean[1] * 2)
        # entirely non-finite volume -> explicit finite fallback
        assert fn(np.full((2, 32, 32), np.nan)) == (0.0, 0.0)
        assert fn(np.array([np.nan, np.inf])) == (0.0, 0.0)


@pytest.mark.unit
def test_runner_copy_matches_the_bfs2_implementation():
    """The CP3 runner is self-contained, so it carries a copy — keep them in sync."""
    rng = np.random.default_rng(7)
    vol = rng.gamma(2.0, 100.0, size=(3, 96, 96)).astype(np.float32)
    assert _tile_norm_levels(vol) == tile_norm_levels(vol)


@pytest.mark.unit
def test_compute_float_stats_carries_tile_levels():
    stats = compute_float_stats(_gradient_volume())
    assert stats["tile_high"] > 4000
    assert stats["tile_low"] < 400


@pytest.mark.unit
def test_float_stats_sidecar_aggregates_tile_levels():
    """Sidecar aggregation: median of per-volume floors, max of per-volume ceilings."""
    flats = [np.linspace(0, 1, 1000, dtype=np.float32)]
    stats = _compute_float_stats_from_flats(
        flats, 0, [0.0], [1.0], tile_lows=[0.1, 0.2, 0.3], tile_highs=[0.8, 0.95, 0.9]
    )
    assert stats["tile_low"] == pytest.approx(0.2)
    assert stats["tile_high"] == pytest.approx(0.95)
    # old sidecars / no tile data -> keys present but None
    stats = _compute_float_stats_from_flats(flats, 0, [0.0], [1.0])
    assert stats["tile_low"] is None
    assert stats["tile_high"] is None


@pytest.mark.unit
def test_input_analysis_recommends_tile_level(tmp_path, monkeypatch):
    import tifffile

    from bfs2.preprocessing import intensity_analysis as ia

    vol = _gradient_volume().astype(np.uint16)
    for tp in range(2):
        tifffile.imwrite(tmp_path / f"scene_C0_T{tp}.tif", vol)
    results = ia.analyze_channel_intensities(tmp_path, channel=0, sample_count=2)
    recs = results["recommendations"]
    assert recs["raw_max_tile_2x"] == int(results["overall"]["tile_high"] * 2)
    assert results["overall"]["tile_high"] > 4000
