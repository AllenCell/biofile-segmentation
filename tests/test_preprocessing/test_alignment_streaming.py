"""Channel alignment warps a scene in z-slabs exactly as it warps it whole (interp order <= 1).

An order-0/1 warp samples at most one plane past ``floor(coordinate)``, so a slab
of output needs only a few input planes; with the coordinate arithmetic exact in
float64 (checked) the slab reads the same samples with the same weights. These tests
compare the real whole-volume functions (``apply_translation``/``apply_affine``,
``_warp_validity_mask``, ``_valid_interior_slices``) with the streamed ones, voxel for
voxel and file byte for file byte.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from bfs2.preprocessing import channel_alignment as ca


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")


def _transform(rng, kind: str) -> dict:
    if kind == "translation":
        return {"type": "translation", "shift": [float(v) for v in rng.uniform(-4, 4, 3).astype(np.float32)]}
    angle = float(rng.uniform(-0.15, 0.15))
    rot = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    a = rot @ np.diag(rng.uniform(0.95, 1.05, 3)) + rng.normal(0, 0.02, (3, 3))
    b = rng.uniform(-3, 3, 3)
    return {"type": "affine", "matrix": np.hstack([a, b[:, None]]).astype(np.float32).tolist()}


def _whole_warp(vol: np.ndarray, tj: dict, order: int) -> np.ndarray:
    if tj["type"] == "translation":
        return ca.as_numpy(ca.apply_translation(vol, tj["shift"], order=order)).astype(vol.dtype)
    return ca.as_numpy(ca.apply_affine(vol, tj["matrix"], order=order)).astype(vol.dtype)


def _dense(mask: ca._RowIntervalMask) -> np.ndarray:
    x = np.arange(mask.shape[2])
    return (x >= mask.start[..., None]) & (x < mask.stop[..., None])


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["translation", "affine"])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("planes", [1, 2, 5])
def test_streamed_warp_writes_the_bytes_of_the_whole_volume_warp(tmp_path, monkeypatch, kind, order, planes):
    """Test that each slab's warp equals the matching planes of the whole-volume warp, cropped or not."""
    monkeypatch.setattr(ca, "_WARP_SLAB_PLANES", planes)
    rng = np.random.default_rng(order * 10 + planes)
    for trial in range(4):
        shape = (int(rng.integers(5, 17)), int(rng.integers(6, 30)), int(rng.integers(6, 30)))
        vol = rng.integers(0, 4000, size=shape).astype(np.uint16)
        src = tmp_path / f"in_{trial}.tif"
        tifffile.imwrite(src, vol, metadata={"axes": "ZYX"})
        tj = _transform(rng, kind)
        crop = (slice(1, shape[0] - 1), slice(2, shape[1] - 1), slice(1, shape[2] - 2))
        for name, sl in (("full", None), ("crop", crop)):
            ref = _whole_warp(vol, tj, order)
            ref_path = tmp_path / f"ref_{trial}_{name}.tif"
            tifffile.imwrite(ref_path, ref if sl is None else ref[sl], metadata={"axes": "ZYX"})
            got_path = tmp_path / f"got_{trial}_{name}.tif"
            ca._write_warped_streamed(src, got_path, tj, order, sl)
            assert got_path.read_bytes() == ref_path.read_bytes(), (trial, name, tj)


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["translation", "affine"])
def test_streamed_validity_mask_and_interior_box_match_the_dense_mask(monkeypatch, kind):
    """Test the row-run mask voxel for voxel, its marginals, and the interior box it yields."""
    rng = np.random.default_rng(3)
    for trial, planes in enumerate([1, 3, 4, 7] * 3):
        monkeypatch.setattr(ca, "_WARP_SLAB_PLANES", planes)
        shape = (int(rng.integers(5, 15)), int(rng.integers(8, 40)), int(rng.integers(8, 40)))
        tj = _transform(rng, kind)
        dense = ca._warp_validity_mask(shape, tj)
        rows = ca._warp_validity_mask_streamed(shape, tj)
        np.testing.assert_array_equal(_dense(rows), dense, err_msg=str(trial))
        for ax in range(3):
            other = tuple(a for a in range(3) if a != ax)
            np.testing.assert_array_equal(rows.any(axis=other), dense.any(axis=other))
            np.testing.assert_array_equal(rows.sum(axis=other), dense.sum(axis=other))
        assert ca._valid_interior_slices(rows) == ca._valid_interior_slices(dense), (trial, tj)
        other_tj = _transform(rng, kind)
        both = ca._warp_validity_mask(shape, other_tj) & dense
        np.testing.assert_array_equal(_dense(ca._warp_validity_mask_streamed(shape, other_tj) & rows), both)


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["translation", "affine"])
def test_streamed_alignment_of_a_scene_matches_the_whole_scene_run(tmp_path, monkeypatch, kind):
    """Test apply_channel_alignment_to_denoise_dir streamed vs whole: same files, sibling crop included."""
    rng = np.random.default_rng(4)
    tj = _transform(rng, kind)
    outputs = {}
    for mode in ("never", "always"):
        root = tmp_path / mode
        for sub in ("Denoised_NoCrop", "Raw_NoCrop"):
            scene = root / sub / "S0"
            scene.mkdir(parents=True)
            for c in (0, 1):
                vol = np.random.default_rng(10 + c).integers(0, 3000, size=(9, 31, 27)).astype(np.uint16)
                tifffile.imwrite(scene / f"S0_C{c}_T0.tif", vol, metadata={"axes": "ZYX"})
        monkeypatch.setattr(ca, "_WARP_STREAM", mode)
        monkeypatch.setattr(ca, "_WARP_SLAB_PLANES", 2)
        summary = ca.apply_channel_alignment_to_denoise_dir(
            root / "Denoised_NoCrop",
            {"488": {**tj, "voxel_um": [1, 1, 1]}},
            {"488": 1},
            also_crop_dirs=[root / "Raw_NoCrop"],
            scene_origins={"S0": (0, 0, 0)},
        )
        outputs[mode] = (summary, {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*.tif"))})
    assert outputs["always"][0] == outputs["never"][0]
    assert outputs["always"][1] == outputs["never"][1]
    assert outputs["never"][0]["crop_applied"]


@pytest.mark.unit
def test_streaming_refuses_spline_orders_and_inexact_coordinates(monkeypatch):
    """Test the two cases slabs cannot reproduce: order > 1 (global prefilter) and inexact float64 coordinates."""
    monkeypatch.setattr(ca, "_WARP_STREAM", "always")
    with pytest.raises(ValueError, match="interp_order=3 needs the whole"):
        ca._warp_streams((10, 20, 20), 2, 3)
    assert ca._warp_streams((10, 20, 20), 2, 1) is True
    a = np.eye(3)
    assert ca._warp_coordinates_exact(a, np.array([0.25, -1.5, 3.0]), (100, 2000, 2000))
    tiny = np.eye(3)
    tiny[0, 2] = float(np.float32(1e-9))
    assert not ca._warp_coordinates_exact(tiny, np.zeros(3), (100, 2000, 2000))
    with pytest.raises(ValueError, match="cannot be applied exactly"):
        ca._warp_validity_mask_streamed(
            (6, 10, 10), {"type": "affine", "matrix": np.hstack([tiny, np.zeros((3, 1))]).tolist()}
        )


@pytest.mark.unit
def test_whole_scene_runs_unless_the_warp_cannot_fit(monkeypatch):
    """Test the auto decision: a scene fitting the budget is warped whole, a larger one streams."""
    monkeypatch.setattr(
        "bfs2.utils.memory.host_ram_budget_bytes", lambda *a, **k: 10 * 20 * 20 * ca._WARP_INRAM_BYTES_PER_VOXEL
    )
    assert ca._warp_streams((10, 20, 20), 2, 1) is False
    assert ca._warp_streams((11, 20, 20), 2, 1) is True
    assert ca._warp_streams((10, 20, 20), 2, 3) is False  # fits whole: any order is fine
    with pytest.raises(ValueError, match="needs the whole"):
        ca._warp_streams((11, 20, 20), 2, 3)
