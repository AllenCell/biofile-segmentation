"""Tests for bfs2/tools/align_channels.py — channel/camera alignment pure algorithm."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from bfs2.tools import align_channels as ac

pytestmark = pytest.mark.unit


def _bead_volume(shape=(12, 96, 96), centers=None, sigma=1.5):
    """Synthetic 3D volume with gaussian 'beads' at the given (z,y,x) centers."""
    if centers is None:
        rng = np.random.default_rng(0)
        centers = np.column_stack(
            [rng.integers(2, shape[0] - 2, 25), rng.integers(6, shape[1] - 6, 25), rng.integers(6, shape[2] - 6, 25)]
        )
    zz, yy, xx = np.indices(shape)
    vol = np.zeros(shape, dtype=np.float64)
    for cz, cy, cx in centers:
        vol += np.exp(-(((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
    return vol, np.asarray(centers, dtype=np.float64)


def test_detect_beads_finds_centers():
    vol, centers = _bead_volume()
    pts = ac.detect_beads(vol, min_distance=3, threshold_rel=0.3)
    assert len(pts) >= len(centers) - 10  # detects most beads (some random ones merge)


def test_estimate_translation_recovers_known_shift():
    _, centers = _bead_volume()
    shift = np.array([1.0, 3.0, -2.0])
    moving = centers  # fixed = moving + shift
    fixed = centers + shift
    mm, ff = ac.match_beads(moving, fixed, max_dist=10)
    est = ac.estimate_translation(mm, ff)
    assert np.allclose(est, shift, atol=0.01)


def test_residuals_drop_after_translation():
    _, centers = _bead_volume()
    shift = np.array([0.0, 4.0, -3.0])
    moving, fixed = centers, centers + shift
    mm, ff = ac.match_beads(moving, fixed, max_dist=12)
    t = ac.estimate_translation(mm, ff)
    pre = ac.residuals_voxels(mm, ff, np.zeros(3), "translation")
    post = ac.residuals_voxels(mm, ff, t, "translation")
    assert np.median(pre) > 2.0 and np.median(post) < 0.01


def test_estimate_affine_recovers_scale_and_shift():
    rng = np.random.default_rng(1)
    fixed = rng.uniform(0, 80, size=(40, 3))
    # moving = A @ fixed + b  (mild anisotropic scale + translation)
    A = np.diag([1.0, 1.02, 0.98])
    b = np.array([0.5, -1.5, 2.0])
    moving = fixed @ A.T + b
    T = ac.estimate_affine(moving, fixed)  # maps fixed->moving
    pred = ac.transform_points(fixed, T)
    assert np.allclose(pred, moving, atol=1e-6)


def test_apply_translation_shifts_content():
    vol, centers = _bead_volume(shape=(8, 64, 64), centers=[[4, 30, 30]])
    shifted = ac.apply_translation(vol, [0, 5, 0])
    peak = np.unravel_index(np.argmax(shifted), shifted.shape)
    assert abs(peak[1] - 35) <= 1  # moved +5 in Y


def test_ncc_identical_is_one_and_shifted_is_lower():
    vol, _ = _bead_volume()
    assert ac.ncc(vol, vol) == pytest.approx(1.0, abs=1e-6)  # float32 backend-agnostic reduction
    assert ac.ncc(vol, ac.apply_translation(vol, [0, 6, 6])) < 0.99


def test_alignment_stats_um_scaling():
    s = ac.alignment_stats(np.array([2.0, 2.0, 2.0]), voxel_um=(3.0, 0.5, 0.5))
    assert s["median"] == 2.0 and s["median_um"] == pytest.approx(1.0)  # 2 vox * 0.5 um


def test_radial_profile_rises_with_radius_for_rotation():
    # a rotation-like field: residual proportional to radius from center
    shape_yx = (100, 100)
    fixed = np.column_stack([np.zeros(30), np.linspace(50, 99, 30), np.full(30, 50.0)])
    radius = np.abs(fixed[:, 1] - 50)
    resid = radius * 0.1  # grows with radius
    prof = ac.radial_profile(resid, fixed, shape_yx, n_bins=3)
    medians = [b["median_residual"] for b in prof]
    assert medians == sorted(medians)  # monotonically increasing with radius


def test_compute_channel_alignment_end_to_end():
    # a small camera offset (a couple voxels), a well-separated bead grid so matching is robust
    zc, yc, xc = np.meshgrid([4, 8], np.arange(12, 90, 16), np.arange(12, 90, 16), indexing="ij")
    centers = np.column_stack([zc.ravel(), yc.ravel(), xc.ravel()])
    fixed, _ = _bead_volume(shape=(12, 100, 100), centers=centers)
    moving = ac.apply_translation(fixed, [0.0, -2.0, 1.0])  # camera-offset copy
    result, aligned = ac.compute_channel_alignment(moving, fixed, "488", transform_kind="translation")
    assert result["n_beads_matched"] >= 10
    assert result["post"]["median"] < result["pre"]["median"]
    assert result["ncc_post"] > result["ncc_pre"]


def test_align_channel_dual_shares_detection_and_returns_both(monkeypatch):
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")  # deterministic CPU path
    zc, yc, xc = np.meshgrid([4, 8], np.arange(12, 90, 16), np.arange(12, 90, 16), indexing="ij")
    centers = np.column_stack([zc.ravel(), yc.ravel(), xc.ravel()])
    fixed, _ = _bead_volume(shape=(12, 100, 100), centers=centers)
    moving = ac.apply_translation(fixed, [0.0, -2.0, 1.0])
    alns, fl_pts, bf_pts = ac.align_channel_dual(moving, fixed, "488", kinds=("translation", "affine"))
    assert set(alns) == {"translation", "affine"}
    # both transforms share the SAME detected beads and matched count
    assert alns["translation"][0]["n_beads_matched"] == alns["affine"][0]["n_beads_matched"] >= 10
    assert len(fl_pts) >= 10 and len(bf_pts) >= 10
    # aligned volumes come back on the CPU as NumPy, ready for TIFF/montage
    assert isinstance(alns["affine"][1], np.ndarray)
    assert alns["affine"][0]["post"]["median"] < alns["affine"][0]["pre"]["median"]


def test_align_backend_respects_cpu_env(monkeypatch):
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    xp, on_gpu = ac.align_backend()
    assert xp is np and on_gpu is False


def test_match_channels_guided_finds_dim_moving_beads():
    # A sensitive reference detects 4 beads; the moving channel has faint beads at the same
    # spots (offset by a known shift) that an independent threshold might miss.
    centers = np.array([[5, 20, 20], [5, 20, 60], [5, 60, 20], [5, 60, 60]], dtype=float)
    ref, _ = _bead_volume(shape=(10, 80, 80), centers=centers)
    shift = np.array([0.0, 2.0, -1.0])
    moving = ac.apply_translation(ref, shift) * 0.15  # dim copy, shifted by +shift
    # coarse ≈ -shift maps moving->ref; guided should recover all 4 matched pairs
    mm, ff = ac.match_channels_guided(moving, centers, coarse=-shift, search_radius=5, min_rel=0.05)
    assert mm.shape[0] == 4 and ff.shape[0] == 4
    # moving beads sit at fixed+shift, so fixed - moving == -shift
    assert np.allclose(np.median(ff - mm, axis=0), -shift, atol=1.0)


def test_reject_outlier_pairs_drops_mismatch():
    m = np.array([[0, 10, 10], [0, 20, 20], [0, 30, 30], [0, 40, 40]], dtype=float)
    f = m + np.array([0.0, 2.0, 1.0])  # consistent offset
    f[2] += np.array([0.0, 30.0, 0.0])  # one gross mismatch
    mk, fk = ac.reject_outlier_pairs(m, f, tol=5.0)
    assert mk.shape[0] == 3 and fk.shape[0] == 3  # the outlier pair removed


def test_inlier_pairs_drops_extended_blob_beads():
    # many clean point beads with a consistent offset (dominating the fit) + a few "blobs"
    # whose centroids are far off; robust iteration must drop the blobs, keep the clean beads.
    rng = np.random.default_rng(1)
    f = rng.uniform(5, 95, size=(30, 3))
    m = f - np.array([0.0, 2.0, -1.0])  # clean pairs: consistent offset
    m[27] += np.array([0.0, 12.0, -11.0])  # blobs: centroid way off
    m[28] += np.array([0.0, -13.0, 10.0])
    m[29] += np.array([0.0, 11.0, 12.0])
    mask = ac.inlier_pairs(m, f)
    assert mask[:27].sum() >= 25  # nearly all clean beads kept
    assert not mask[27] and not mask[28] and not mask[29]  # all blobs rejected


def test_zbin_edges_spans_range():
    edges = ac.zbin_edges([3.0, 10.0, 20.0, 27.0], 4)
    assert len(edges) == 5
    assert edges[0] == 3.0 and edges[-1] == 27.0
    assert np.all(np.diff(edges) > 0)  # strictly increasing bins bottom->top
    # degenerate (all same z) still returns a valid, ascending set of edges
    flat = ac.zbin_edges([5.0, 5.0], 4)
    assert len(flat) == 5 and np.all(np.diff(flat) > 0)


def test_select_beads_by_radius_spreads_center_to_edge():
    # beads at increasing radius; picking 3 should span the range
    f = np.array([[0, 50, 50], [0, 50, 60], [0, 50, 80], [0, 10, 10]], dtype=float)
    idx = ac.select_beads_by_radius(f, (100, 100), 3)
    assert len(idx) == 3
    # closest bead (at center-ish 50,60) is included and the far corner (10,10) too
    assert 0 in idx or 1 in idx
    assert 3 in idx  # farthest from center included


def test_read_roles_and_names(tmp_path):
    p = tmp_path / "processing_parameters.csv"
    p.write_text(
        "Parameter,Value,Stage,Desc\n"
        "ch0_name,Dummy,io,x\nch1_name,TL,io,x\nch2_name,488,io,x\nch3_name,640,io,x\n"
        "bf_channel_index,1,io,x\nnuclei_channel_index,3,io,x\ncyto_channel_index,2,io,x\n"
    )
    name_to_idx, role_idx = ac.read_roles_and_names(p)
    assert name_to_idx["488"] == 2 and name_to_idx["640"] == 3
    assert role_idx["brightfield"] == 1


def test_transform_to_json_shapes():
    j = ac.transform_to_json("translation", [1.0, 2.0, 3.0], "488", (3.0, 0.5, 0.5))
    assert j["type"] == "translation" and j["shift"] == [1.0, 2.0, 3.0] and j["channel"] == "488"


def test_coarse_shift_recovers_translation():
    vol, _ = _bead_volume(shape=(10, 80, 80))
    moving = ac.apply_translation(vol, [0.0, -4.0, 3.0])  # fixed = vol; moving shifted
    coarse = ac.coarse_shift(moving, vol)  # shift to add to moving to match fixed
    assert np.allclose(coarse, [0.0, 4.0, -3.0], atol=1.0)


def test_match_beads_pre_shift_handles_large_offset():
    _, centers = _bead_volume()
    big = np.array([0.0, 12.0, -10.0])  # offset larger than max_dist
    moving, fixed = centers, centers + big
    # without pre-shift: few/no matches within max_dist=6 (offset ~15.6 >> 6)
    without = ac.match_beads(moving, fixed, max_dist=6.0)[0].shape[0]
    # with the coarse pre-shift: matches, returns ORIGINAL moving coords
    mm, ff = ac.match_beads(moving, fixed, max_dist=6.0, pre_shift=big)
    assert mm.shape[0] >= 20 and mm.shape[0] > without
    assert np.allclose(ac.estimate_translation(mm, ff), big, atol=0.01)


def test_intensity_summary_percentiles():
    s = ac.intensity_summary(np.arange(0, 1000, dtype=float))
    assert s["p1"] < s["p50"] < s["p99"] and s["mean"] == pytest.approx(499.5)


def test_max_projections_shapes_and_values():
    vol = np.zeros((4, 5, 6))
    vol[2, 1, 3] = 9.0
    xy, xz, yz = ac.max_projections(vol)
    assert xy.shape == (5, 6) and xz.shape == (4, 6) and yz.shape == (4, 5)
    assert xy.max() == 9.0 and xz.max() == 9.0 and yz.max() == 9.0
    # 2D input -> all three projections are the image itself
    img = np.ones((3, 3))
    assert all(np.array_equal(p, img) for p in ac.max_projections(img))


def test_norm01_stretches_and_handles_flat():
    out = ac.norm01(np.array([0.0, 50.0, 100.0]))
    assert out.min() == 0.0 and out.max() == pytest.approx(1.0, abs=1e-9)
    assert np.array_equal(ac.norm01(np.full((4,), 7.0)), np.zeros(4))  # flat -> zeros


def test_overlay_rgb_is_magenta_green_composite():
    fixed = np.array([[0.0, 100.0]])
    moving = np.array([[100.0, 0.0]])
    rgb = ac.overlay_rgb(fixed, moving)
    assert rgb.shape == (1, 2, 3)
    # R and B channels track the fixed (BF) image; G tracks the moving (FL) image.
    assert np.array_equal(rgb[..., 0], rgb[..., 2])
    assert rgb[0, 1, 0] == pytest.approx(1.0)  # fixed bright here -> magenta
    assert rgb[0, 0, 1] == pytest.approx(1.0)  # moving bright here -> green


def test_scope_and_date_from_name():
    assert ac.scope_and_date_from_name("3500008293_20260616_40X_Nikon0_Beads.nd2") == ("Nikon0", "20260616")
    assert ac.scope_and_date_from_name("3500008293_20260630_40X_Nikon2_beads.nd2") == ("Nikon2", "20260630")
    assert ac.scope_and_date_from_name("beads.nd2") == ("", "")  # neither present


def test_to_uint16_stretch_fills_range_without_clipping():
    # Small-amplitude float volume (e.g. 12-bit data) -> stretched to fill uint16.
    vol = np.array([[100.0, 300.0], [500.0, 4095.0]])
    out = ac.to_uint16_stretch(vol)
    assert out.dtype == np.uint16
    assert out.min() == 0 and out.max() == 65535  # min->0, max->65535
    # linear: the 300 sample maps proportionally between min(100) and max(4095), not clipped
    assert out[0, 1] == pytest.approx(round((300 - 100) / (4095 - 100) * 65535), abs=1)
    assert np.array_equal(ac.to_uint16_stretch(np.full((3, 3), 7.0)), np.zeros((3, 3), dtype=np.uint16))


def test_save_qc_stacks_writes_two_channel_uint16(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    bf, _ = _bead_volume(shape=(6, 32, 32))
    fl, _ = _bead_volume(shape=(6, 32, 32))
    fl = fl * 3000.0  # small-amplitude (12-bit-ish) -> stretched, not left dark
    ac.save_qc_stacks(tmp_path, "bc1", "488", bf, fl, fl, fl)
    written = sorted(p.name for p in tmp_path.glob("bc1_488_*.tif"))
    assert written == ["bc1_488_affine.tif", "bc1_488_raw.tif", "bc1_488_rigid.tif"]
    arr = tifffile.imread(str(tmp_path / "bc1_488_raw.tif"))
    assert arr.dtype == np.uint16
    # 2-channel z-stack (Z, C=2, Y, X): channel 0 = reference, channel 1 = FL
    assert arr.ndim == 4 and arr.shape[1] == 2
    assert arr.max() == 65535  # contrast-stretched to fill the uint16 range


def test_safe_filename_part_strips_characters_windows_rejects():
    """Issue titles carry ``:``/``?``/``"`` routinely; on Windows the raw title made ``write_text``
    raise ``OSError`` and aborted the whole ``--issues`` run after the GitHub fetch."""
    assert ac._safe_filename_part('3500008771: beads OK? "v2" <a|b>*') == "3500008771_ beads OK_ _v2_ _a_b_"
    assert ac._safe_filename_part("a/b\\c") == "a_b_c"
    assert ac._safe_filename_part("keep-this.name_1 2") == "keep-this.name_1 2"
    assert ac._safe_filename_part("x" * 300, limit=10) == "x" * 10
    assert ac._safe_filename_part("...") == ""  # nothing left is still a legal path component


def test_main_delegates_to_the_console_with_a_binding_compatible_signature(tmp_path, monkeypatch):
    """`--project-root` hands off to `BFS2Console.align`, so the keywords must actually bind.

    The console renamed `qc` to `no_qc` (Fire has no `--no-<flag>` negation) while this caller kept
    `qc=args.qc`, so every `python -m bfs2.tools.align_channels --project-root ...` run died with
    `TypeError: got an unexpected keyword argument 'qc'`. The pre-existing Fire test could not catch
    it — it exercises the console's own front end, never this delegation.
    """
    import inspect

    from bfs2.cli_entry import BFS2Console

    seen = {}

    def fake_align(self, **kwargs):
        # bind() is the assertion: it raises exactly as the real call would on a stale keyword.
        inspect.signature(BFS2Console.align).bind(self, **kwargs)
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(BFS2Console, "align", fake_align)
    assert ac.main(["--project-root", str(tmp_path), "--no-qc"]) == 0
    assert seen["no_qc"] is True
    assert "qc" not in seen
