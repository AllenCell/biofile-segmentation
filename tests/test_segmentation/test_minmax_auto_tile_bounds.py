"""Min/Max stretch auto bounds come from the tile-norm statistic.

The literal volume min is wrong for auto mode: denoised float outputs go
negative and the raw minimum carries camera-offset noise. Auto bounds are the
tile-norm levels (median per-tile P1 floor, brightest tile's P99 ceiling),
recomputed per timepoint; fixed bounds remain the constant-across-the-
timelapse alternative.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.preprocessing.intensity_analysis import tile_norm_levels
from bfs2.segmentation.percentile_stretch import minmax_stretch


def _denoised_like_volume():
    """Negative-floor float volume with a background gradient and a bright tile."""
    rng = np.random.default_rng(3)
    z, y, x = 4, 128, 128
    vol = rng.normal(loc=0.02, scale=0.01, size=(z, y, x)).astype(np.float32)
    vol[:, :32, :] += np.float32(0.05)  # background gradient band
    vol[:, :16, :16] += np.float32(2.0)  # signal tile
    assert vol.min() < 0  # the camera-offset-noise floor auto must ignore
    return vol


@pytest.mark.unit
def test_auto_bounds_are_tile_norm_levels_not_literal_min_max():
    vol = _denoised_like_volume()
    tile_low, tile_high = tile_norm_levels(vol)
    out = minmax_stretch(vol, auto=True)
    # the stretch used the tile floor: values at the tile floor map to 0,
    # everything below (noise, negatives) clips to 0
    expected = np.clip((vol - tile_low) / (tile_high - tile_low), 0.0, 1.0)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)
    # literal-min normalization would leave the true background well above 0
    literal = (vol - vol.min()) / (vol.max() - vol.min())
    assert float(np.median(out)) < float(np.median(literal))


@pytest.mark.unit
def test_auto_floor_clips_negative_denoise_values_to_zero():
    vol = _denoised_like_volume()
    out = minmax_stretch(vol, auto=True)
    assert float(out.min()) == 0.0
    # the sub-floor tail (P1-based floor => ~1% of voxels) clips exactly to 0,
    # which a literal-min floor never does (nothing sits below the true min)
    assert float((out == 0.0).mean()) > 0.001
    literal = minmax_stretch(vol, auto=False, min_val=float(vol.min()), max_val=float(vol.max()))
    assert float((literal == 0.0).mean()) < 1e-4


@pytest.mark.unit
def test_fixed_bounds_stay_exact_for_whole_timelapse_constants():
    vol = _denoised_like_volume()
    out = minmax_stretch(vol, auto=False, min_val=0.0, max_val=2.0)
    expected = np.clip(vol / 2.0, 0.0, 1.0)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_minmax_with_tile_norm_blocksize_warns_and_ignores(caplog):
    """Min/Max + local tile normalization are mutually exclusive; refuse loudly."""
    from bfs2.segmentation.percentile_stretch import preprocess_flow_volume, preprocess_stitched_volume

    vol = _denoised_like_volume()
    for preprocess in (preprocess_flow_volume, preprocess_stitched_volume):
        caplog.clear()
        with caplog.at_level("WARNING", logger="bfs2.segmentation.percentile_stretch"):
            out = preprocess(vol, stretch_method="minmax", minmax_auto=True, tile_norm_blocksize=64)
        assert any("ignored by Min/Max" in rec.message for rec in caplog.records)
        # output equals the plain minmax stretch — blocksize had no effect
        np.testing.assert_allclose(out, minmax_stretch(vol, auto=True), rtol=1e-5, atol=1e-6)
        # blocksize 0 stays silent
        caplog.clear()
        with caplog.at_level("WARNING", logger="bfs2.segmentation.percentile_stretch"):
            preprocess(vol, stretch_method="minmax", minmax_auto=True)
        assert not any("ignored by Min/Max" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_minmax_smoothing_branch_runs_through_cellpose_transforms(monkeypatch):
    """smooth_radius>0 routes the normalized volume through cellpose smooth_sharpen_img."""
    import sys
    import types

    from bfs2.segmentation import percentile_stretch as ps

    calls = {}

    def fake_smooth_sharpen_img(vol, *, smooth_radius, sharpen_radius, device, is3D):
        calls["smooth_radius"] = smooth_radius
        return vol

    fake_transforms = types.SimpleNamespace(smooth_sharpen_img=fake_smooth_sharpen_img)
    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.transforms = fake_transforms
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.transforms", fake_transforms)
    monkeypatch.setattr(ps, "_resolve_torch_device", lambda gpu_device=None: "cpu")

    vol = _denoised_like_volume()
    out = minmax_stretch(vol, auto=False, min_val=0.0, max_val=2.0, smooth_radius=1.5)
    assert calls["smooth_radius"] == 1.5
    np.testing.assert_allclose(out, np.clip(vol / 2.0, 0.0, 1.0), rtol=1e-5, atol=1e-6)
