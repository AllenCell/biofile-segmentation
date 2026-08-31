"""Tests for bfs2/preprocessing/channel_alignment.py — the pipeline apply helper and the
warp/crop primitives it relies on. The pure registration math (bead detection, transform
estimation) is exercised by tests/test_tools/test_align_channels.py against the same functions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")  # apply_translation/apply_affine warp via scipy.ndimage
tifffile = pytest.importorskip("tifffile")

from bfs2.preprocessing import channel_alignment as ca


def _write_scene(scene_dir, ref, mov, ref_idx=0, mov_idx=1):
    """Write a brightfield reference (ref_idx) and a moving FL channel (mov_idx) TIFF."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    name = scene_dir.name
    tifffile.imwrite(scene_dir / f"{name}_C{ref_idx}_T0.tif", ref)
    tifffile.imwrite(scene_dir / f"{name}_C{mov_idx}_T0.tif", mov)


@pytest.mark.unit
def test_apply_translation_shifts_point_toward_positive_indices():
    """A positive shift moves content toward higher indices, zero-filling the low border."""
    vol = np.zeros((4, 6, 6), dtype=np.float32)
    vol[1, 2, 2] = 100.0
    out = ca.as_numpy(ca.apply_translation(vol, [1, 1, 1], order=0))
    assert np.unravel_index(int(np.argmax(out)), out.shape) == (2, 3, 3)


@pytest.mark.unit
def test_apply_affine_identity_preserves_volume():
    """An identity 3x4 affine (eye | 0) leaves the volume unchanged."""
    vol = np.zeros((3, 5, 5), dtype=np.float32)
    vol[1, 2, 2] = 50.0
    matrix = np.hstack([np.eye(3), np.zeros((3, 1))])
    out = ca.as_numpy(ca.apply_affine(vol, matrix, order=1))
    assert np.unravel_index(int(np.argmax(out)), out.shape) == (1, 2, 2)


@pytest.mark.unit
def test_warp_validity_mask_marks_translation_border_invalid():
    """The validity mask flags the zero-filled border a constant translation introduces."""
    mask = ca._warp_validity_mask((4, 6, 6), {"type": "translation", "shift": [1, 0, 0]})
    z_valid = mask.all(axis=(1, 2))
    assert not z_valid[0]  # first z-plane is zero-filled
    assert z_valid[1] and z_valid[2] and z_valid[3]


@pytest.mark.unit
def test_valid_interior_slices_is_bounding_box_of_translation():
    """For a translation the valid region is a solid box; its slices crop the zero rim exactly."""
    mask = ca._warp_validity_mask((4, 6, 6), {"type": "translation", "shift": [0, 1, 2]})
    sl = ca._valid_interior_slices(mask)
    assert sl == (slice(0, 4), slice(1, 6), slice(2, 6))
    assert mask[sl].all()  # no zero rim remains inside the crop


@pytest.mark.unit
def test_apply_helper_resolves_channel_name_to_index(tmp_path):
    """The moving channel name is mapped to its _C{idx}_ TIFFs; brightfield is never warped."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100  # offset by (0,1,1) from the reference
    _write_scene(d / "S0", ref, mov)
    transforms = {
        "488": {"channel": "488", "type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]},
        "TL": {"channel": "TL", "type": "translation", "shift": [0, 0, 0], "voxel_um": [1, 1, 1]},
    }
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1, "tl": 0})
    assert summary["channels"] == ["488"]  # TL (brightfield) skipped, not warped
    assert summary["scenes_aligned"] == 1
    # the moving peak now lands where the reference peak is (both cropped identically)
    mv = tifffile.imread(d / "S0" / "S0_C1_T0.tif")
    ref_out = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    assert np.unravel_index(int(mv.argmax()), mv.shape) == np.unravel_index(int(ref_out.argmax()), ref_out.shape)


@pytest.mark.unit
def test_apply_helper_edge_crop_gives_equal_fov_across_channels(tmp_path):
    """After warping, all channel TIFFs (moving + reference) are cropped to a common FOV."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"type": "translation", "shift": [0, 2, 1], "voxel_um": [1, 1, 1]}}
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    assert summary["crop_applied"] is True
    ref_out = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    mv_out = tifffile.imread(d / "S0" / "S0_C1_T0.tif")
    assert ref_out.shape == mv_out.shape == (4, 6, 7)  # cropped 2 in y, 1 in x


@pytest.mark.unit
def test_apply_helper_crops_sibling_dirs_to_same_dims(tmp_path):
    """also_crop_dirs: the matching scene in each sibling crop dir is cropped to the SAME dims
    as the bead-aligned denoise output (crop-only, not re-warped)."""
    d = tmp_path / "Denoised_Crop"
    sib = tmp_path / "BROffsetCorrected_Crop"
    _write_scene(d / "S0", np.zeros((4, 8, 8), np.uint16), np.zeros((4, 8, 8), np.uint16))
    _write_scene(sib / "S0", np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8), np.zeros((4, 8, 8), np.uint16))
    transforms = {"488": {"type": "translation", "shift": [0, 2, 1], "voxel_um": [1, 1, 1]}}
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}, also_crop_dirs=[sib])
    assert summary["crop_applied"] is True
    assert summary["sibling_scenes_cropped"] == 1
    den_out = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    sib_out = tifffile.imread(sib / "S0" / "S0_C0_T0.tif")
    assert sib_out.shape == den_out.shape == (4, 6, 7)  # sibling matches the aligned dims
    assert (sib / "S0" / ca.CROP_ALIGNED_SENTINEL).exists()


@pytest.mark.unit
def test_apply_helper_sibling_crop_is_idempotent(tmp_path):
    """A second run does not crop the sibling scene again (would shrink it further)."""
    d = tmp_path / "Denoised_Crop"
    sib = tmp_path / "Raw_Crop"
    _write_scene(d / "S0", np.zeros((4, 8, 8), np.uint16), np.zeros((4, 8, 8), np.uint16))
    _write_scene(sib / "S0", np.zeros((4, 8, 8), np.uint16), np.zeros((4, 8, 8), np.uint16))
    transforms = {"488": {"type": "translation", "shift": [0, 2, 1], "voxel_um": [1, 1, 1]}}
    ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}, also_crop_dirs=[sib])
    first = tifffile.imread(sib / "S0" / "S0_C0_T0.tif")
    # even if the denoise sentinel were cleared, the sibling has its own crop sentinel
    (d / "S0" / ca.ALIGNED_SENTINEL).unlink()
    summary2 = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}, also_crop_dirs=[sib])
    second = tifffile.imread(sib / "S0" / "S0_C0_T0.tif")
    assert summary2["sibling_scenes_cropped"] == 0
    np.testing.assert_array_equal(first, second)  # sibling not double-cropped


@pytest.mark.unit
def test_apply_helper_skips_scene_with_sentinel(tmp_path):
    """A second run skips scenes carrying the .aligned sentinel — no double-warp."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}
    ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    assert (d / "S0" / ca.ALIGNED_SENTINEL).exists()
    assert (d / ca.ALIGNED_MANIFEST).exists()  # dir-level provenance written once aligned
    after_first = tifffile.imread(d / "S0" / "S0_C1_T0.tif")
    summary2 = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    assert summary2["scenes_aligned"] == 0
    after_second = tifffile.imread(d / "S0" / "S0_C1_T0.tif")
    np.testing.assert_array_equal(after_first, after_second)  # unchanged on re-run


@pytest.mark.unit
def test_apply_helper_fails_loud_on_unmapped_channel(tmp_path):
    """A transform whose channel maps to zero TIFFs raises rather than silently no-op'ing."""
    d = tmp_path / "Denoised_NoCrop"
    _write_scene(d / "S0", np.zeros((3, 5, 5), np.uint16), np.zeros((3, 5, 5), np.uint16))
    transforms = {"999": {"type": "translation", "shift": [0, 0, 0], "voxel_um": [1, 1, 1]}}
    with pytest.raises(ValueError, match="999"):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"999": 7})


@pytest.mark.unit
def test_write_and_read_alignment_manifest_roundtrips(tmp_path):
    """write_alignment_manifest marks a folder aligned; is_aligned_folder reads it back."""
    d = tmp_path / "Denoised"
    d.mkdir()
    assert ca.is_aligned_folder(d) is False
    manifest = ca.write_alignment_manifest(d, channels=["640", "488"], crop_applied=True)
    assert manifest["aligned"] is True
    assert manifest["channels"] == ["640", "488"]
    assert manifest["crop_applied"] is True
    assert ca.is_aligned_folder(d) is True


@pytest.mark.unit
def test_is_aligned_folder_detects_legacy_scene_sentinel(tmp_path):
    """A folder aligned before the manifest existed is still detected via a scene .aligned sentinel."""
    d = tmp_path / "Denoised"
    scene = d / "S0"
    scene.mkdir(parents=True)
    assert ca.is_aligned_folder(d) is False
    (scene / ca.ALIGNED_SENTINEL).write_text("")
    assert ca.is_aligned_folder(d) is True


@pytest.mark.unit
def test_is_aligned_folder_missing_folder_is_false(tmp_path):
    """A non-existent folder has no alignment provenance."""
    assert ca.is_aligned_folder(tmp_path / "does_not_exist") is False


def _bead_grid_volume(shape=(12, 100, 100), offset=(0.0, 0.0, 0.0), sigma=1.5):
    """A well-separated 3D grid of gaussian beads, optionally shifted by ``offset`` (z,y,x)."""
    zc, yc, xc = np.meshgrid([4, 8], np.arange(12, 90, 16), np.arange(12, 90, 16), indexing="ij")
    centers = np.column_stack([zc.ravel(), yc.ravel(), xc.ravel()]).astype(np.float64) + np.asarray(offset)
    zz, yy, xx = np.indices(shape)
    vol = np.zeros(shape, dtype=np.float64)
    for cz, cy, cx in centers:
        vol += np.exp(-(((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
    return vol


@pytest.mark.unit
def test_generate_channel_alignment_writes_config_with_recoverable_shift(tmp_path, monkeypatch):
    """generate_channel_alignment loads the beads (injected), resolves BF via classify_channel,
    and writes a channel_alignment.json with a translation per moving channel that recovers the
    known camera offset."""
    pytest.importorskip("scipy")  # compute_channel_alignment warps/matches via scipy
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")  # deterministic CPU backend
    bf = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(bf, [0.0, -2.0, 1.0]))  # moving = bf shifted by (0,-2,1)
    # Inject the loader so no nd2/bioio is needed; BF is named "TL" (classify_channel -> brightfield).
    monkeypatch.setattr(ca, "load_channels", lambda path, channel_names=None: {"TL": bf, "488": mov})
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")  # local-existence check only; loader is injected
    out_json = tmp_path / "configs" / "channel_alignment.json"

    summary = ca.generate_channel_alignment(beads, out_json, moving_channels=["488"], transform_kind="translation")

    assert out_json.exists()
    written = json.loads(out_json.read_text())
    assert set(written) == {"488"}
    assert written["488"]["type"] == "translation" and written["488"]["channel"] == "488"
    # fixed - moving == -(0,-2,1) == (0,2,-1); the estimated shift recovers the in-plane offset
    assert np.allclose(written["488"]["shift"][1:], [2.0, -1.0], atol=1.0)
    assert summary["ref_channel"] == "TL"
    assert summary["channels"] == ["488"]
    assert summary["n_beads"]["488"] >= 10
    assert summary["residuals"]["488"]["post_median_um"] < summary["residuals"]["488"]["pre_median_um"]
    assert summary["out_path"] == str(out_json)


@pytest.mark.unit
def test_generate_channel_alignment_missing_bead_file_raises(tmp_path):
    """A missing local bead image fails loud (no heavy dep reached)."""
    with pytest.raises(FileNotFoundError, match="Bead calibration image not found"):
        ca.generate_channel_alignment(tmp_path / "does_not_exist.nd2", tmp_path / "out.json", moving_channels=["488"])


@pytest.mark.unit
def test_generate_channel_alignment_unknown_channel_raises(tmp_path, monkeypatch):
    """A requested moving channel absent from the bead image raises (does not silently skip)."""
    monkeypatch.setattr(
        ca, "load_channels", lambda path, channel_names=None: {"TL": np.zeros((2, 4, 4)), "488": np.zeros((2, 4, 4))}
    )
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    with pytest.raises(ValueError, match="999"):
        ca.generate_channel_alignment(beads, tmp_path / "out.json", moving_channels=["999"])
    assert not (tmp_path / "out.json").exists()  # nothing written on failure


@pytest.mark.unit
def test_generate_channel_alignment_without_brightfield_uses_the_fl_reference(tmp_path, monkeypatch):
    """A bead image with no brightfield is the normal dual-camera case, not an error: 640 is the
    reference (beads need a fluorescence channel) and 488 is registered onto it."""
    pytest.importorskip("scipy")
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    ref = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(ref, [0.0, -2.0, 1.0]))
    monkeypatch.setattr(ca, "load_channels", lambda path, channel_names=None: {"488": mov, "640": ref})
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    out_json = tmp_path / "out.json"
    summary = ca.generate_channel_alignment(beads, out_json, transform_kind="translation")
    assert summary["ref_channel"] == "640"
    assert summary["channels"] == ["488"]  # 640 is the reference, so it is never warped
    assert set(json.loads(out_json.read_text())) == {"488"}


@pytest.mark.unit
def test_generate_channel_alignment_records_the_reference_in_every_entry(tmp_path, monkeypatch):
    """Each entry names what it was fit against, so the apply stage can skip the reference without
    re-deriving the channel partition."""
    pytest.importorskip("scipy")
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    ref = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(ref, [0.0, -2.0, 1.0]))
    monkeypatch.setattr(
        ca, "load_channels", lambda path, channel_names=None: {"TL": ref, "405": mov, "488": mov, "640": ref}
    )
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    out_json = tmp_path / "out.json"
    summary = ca.generate_channel_alignment(beads, out_json, transform_kind="translation")
    written = json.loads(out_json.read_text())
    # TL and 640 share the reference camera -> neither is written; 405 is picked up even though the
    # role table has never heard of it.
    assert set(written) == {"405", "488"}
    assert all(entry["reference"] == "640" for entry in written.values())
    assert summary["ref_channel"] == "640"


@pytest.mark.unit
def test_generate_channel_alignment_skip_missing_keeps_present(tmp_path, monkeypatch):
    """skip_missing_channels=True (the headless batch mode): an absent moving channel is skipped
    and the channel that WAS found is still aligned + written (no whole-barcode abort)."""
    pytest.importorskip("scipy")
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    bf = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(bf, [0.0, -2.0, 1.0]))
    monkeypatch.setattr(ca, "load_channels", lambda path, channel_names=None: {"TL": bf, "488": mov})
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    out_json = tmp_path / "configs" / "channel_alignment.json"

    # 640 is absent from the bead image; with skip_missing it is dropped, 488 still aligns.
    summary = ca.generate_channel_alignment(beads, out_json, moving_channels=["488", "640"], skip_missing_channels=True)
    assert summary["channels"] == ["488"]
    assert set(json.loads(out_json.read_text())) == {"488"}


@pytest.mark.unit
def test_generate_channel_alignment_ref_channel_override(tmp_path, monkeypatch):
    """ref_channel names a reference the role table cannot resolve (custom microscope naming), so
    any site's channel vocabulary works."""
    pytest.importorskip("scipy")
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    bf = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(bf, [0.0, -2.0, 1.0]))
    # "Brightfield" is NOT in CHANNEL_ROLE_SETS['brightfield'] -> auto-resolve cannot guess.
    monkeypatch.setattr(ca, "load_channels", lambda path, channel_names=None: {"Brightfield": bf, "488": mov})
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    with pytest.raises(ValueError, match="reference channel"):
        ca.generate_channel_alignment(beads, tmp_path / "auto.json", moving_channels=["488"])
    summary = ca.generate_channel_alignment(
        beads,
        tmp_path / "configs" / "channel_alignment.json",
        moving_channels=["488"],
        ref_channel="Brightfield",
    )
    assert summary["ref_channel"] == "Brightfield"
    assert summary["channels"] == ["488"]


@pytest.mark.unit
def test_apply_helper_raises_on_affine_over_crop_layout_without_origin(tmp_path):
    """An affine over per-scene cropped stacks needs that scene's crop origin — without one it
    must raise (its full-FOV offset would be wrong), not warp."""
    d = tmp_path / "Denoised_Crop"  # folder name marks a crop layout
    _write_scene(d / "S0", np.zeros((3, 5, 5), np.uint16), np.zeros((3, 5, 5), np.uint16))
    matrix = np.hstack([np.eye(3), np.zeros((3, 1))]).tolist()
    transforms = {"488": {"type": "affine", "matrix": matrix, "voxel_um": [1, 1, 1]}}
    with pytest.raises(ValueError, match="crop origin"):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})


@pytest.mark.unit
def test_apply_helper_rerun_is_a_noop_even_without_the_crop_origin(tmp_path):
    """Once a scene carries the .aligned sentinel a re-run must stay a clean no-op — it must not
    demand the crop origin again (the record may no longer be resolvable)."""
    d = tmp_path / "Denoised_Crop"
    _write_scene(d / "S0", np.zeros((4, 12, 12), np.uint16), np.zeros((4, 12, 12), np.uint16))
    matrix = np.hstack([np.diag([1.0, 1.1, 1.0]), np.zeros((3, 1))]).tolist()
    transforms = {"488": {"type": "affine", "matrix": matrix, "voxel_um": [1, 1, 1]}}
    ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}, scene_origins={"S0": (0, 5, 0)})
    assert (d / "S0" / ca.ALIGNED_SENTINEL).exists()
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})  # no origins
    assert summary["scenes_aligned"] == 0


@pytest.mark.unit
def test_rebase_affine_to_crop_is_identity_at_origin_zero():
    """A crop at the full-FOV origin leaves the matrix untouched."""
    matrix = np.hstack([np.diag([1.0, 1.02, 0.98]), np.array([[1.0], [-2.0], [3.0]])])
    out = ca.rebase_affine_to_crop(matrix, (0, 0, 0))
    np.testing.assert_allclose(out, matrix)


@pytest.mark.unit
def test_rebase_affine_to_crop_maps_crop_local_points_like_the_full_fov_fit():
    """The rebased matrix maps crop-local fixed coords to crop-local moving coords exactly as the
    original maps the same physical points in full-FOV coords."""
    rng = np.random.default_rng(0)
    a = np.eye(3) + 0.03 * rng.standard_normal((3, 3))
    b = np.array([0.5, -2.0, 4.0])
    matrix = np.hstack([a, b.reshape(3, 1)])
    origin = np.array([2.0, 17.0, 31.0])
    rebased = ca.rebase_affine_to_crop(matrix, origin)

    fixed_crop = np.array([3.0, 11.0, 7.0])
    moving_full = a @ (fixed_crop + origin) + b
    moving_crop = rebased[:, :3] @ fixed_crop + rebased[:, 3]
    np.testing.assert_allclose(moving_crop, moving_full - origin, atol=1e-9)


@pytest.mark.unit
def test_apply_helper_affine_over_crop_layout_with_origin_warps_and_crops(tmp_path):
    """Given the scene's crop origin, an affine IS applied to a crop layout: the moving peak lands
    on the reference peak and every channel comes out with the same dims."""
    d = tmp_path / "Denoised_Crop"
    origin = (0, 10, 0)  # the box this scene was cut at, in full-FOV coords
    # Full-FOV affine with a real linear part, so the rebase term (A - I) @ origin = (0, 2, 0) is
    # non-zero: without it the moving peak would be pulled from y=6 instead of y=8.
    a = np.diag([1.0, 1.2, 1.0])
    matrix = np.hstack([a, np.zeros((3, 1))]).tolist()

    ref = np.zeros((4, 16, 16), dtype=np.uint16)
    ref[1, 5, 5] = 100
    mov = np.zeros((4, 16, 16), dtype=np.uint16)
    mov[1, 8, 5] = 100  # crop-local moving coord of fixed (1,5,5): 1.2*5 + 2.0 = 8
    _write_scene(d / "S0", ref, mov)

    transforms = {"488": {"type": "affine", "matrix": matrix, "voxel_um": [1, 1, 1]}}
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}, scene_origins={"S0": origin})
    assert summary["scenes_aligned"] == 1
    ref_out = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    mv_out = tifffile.imread(d / "S0" / "S0_C1_T0.tif")
    assert ref_out.shape == mv_out.shape  # every channel shares the aligned dims
    # The warped moving peak lands exactly on the reference peak — only true if the matrix was
    # rebased by the crop origin (an un-rebased warp samples y=6 and misses).
    assert np.unravel_index(int(mv_out.argmax()), mv_out.shape) == np.unravel_index(
        int(ref_out.argmax()), ref_out.shape
    )


@pytest.mark.unit
def test_valid_interior_slices_leaves_no_zero_rim_under_a_rotating_affine():
    """A rotating affine's valid region is a rotated box, so its bounding box still holds invalid
    corners. The returned slices must be entirely valid (regression for the bbox-only crop)."""
    theta = np.deg2rad(4.0)
    matrix = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta), 0.0],
            [0.0, np.sin(theta), np.cos(theta), 0.0],
        ]
    )
    mask = ca._warp_validity_mask((3, 40, 40), {"type": "affine", "matrix": matrix.tolist()})
    assert not mask.all()  # the warp really did introduce an invalid rim
    sl = ca._valid_interior_slices(mask)
    assert sl is not None
    assert mask[sl].all()  # no zero rim survives inside the crop
    assert all(s.stop > s.start for s in sl)


@pytest.mark.unit
@pytest.mark.parametrize("degrees", [1.0, 5.0, 15.0, 30.0])
def test_valid_interior_slices_converges_for_larger_rotations(degrees):
    """The crop must stay all-valid AND keep a usable box as the rotation grows. Face-at-a-time
    trimming collapsed an axis here (returning no crop, so a zero rim survived)."""
    theta = np.deg2rad(degrees)
    matrix = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta), 0.0],
            [0.0, np.sin(theta), np.cos(theta), 0.0],
        ]
    )
    mask = ca._warp_validity_mask((3, 64, 64), {"type": "affine", "matrix": matrix.tolist()})
    sl = ca._valid_interior_slices(mask)
    assert sl is not None
    assert mask[sl].all()
    # The kept box must be a real crop, not a degenerate sliver.
    assert all(s.stop - s.start > 1 for s in sl)


@pytest.mark.unit
def test_valid_interior_slices_recovers_an_off_centre_valid_region():
    """A rotation combined with a large translation puts the valid region off-centre; the face
    expansion must claim that space back instead of leaving a centred (much smaller) box."""
    theta = np.deg2rad(6.0)
    matrix = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta), 8.0],
            [0.0, np.sin(theta), np.cos(theta), -5.0],
        ]
    )
    mask = ca._warp_validity_mask((3, 96, 96), {"type": "affine", "matrix": matrix.tolist()})
    sl = ca._valid_interior_slices(mask)
    assert sl is not None
    assert mask[sl].all()
    kept = np.prod([s.stop - s.start for s in sl]) / mask.size
    assert kept > 0.7 * mask.mean()  # most of the available valid volume is kept


@pytest.mark.unit
def test_apply_helper_reports_tifs_skipped_for_mismatched_shape(tmp_path):
    """A channel at another resolution cannot take the common crop; it is counted, not hidden."""
    d = tmp_path / "Denoised_NoCrop"
    _write_scene(d / "S0", np.zeros((4, 8, 8), np.uint16), np.zeros((4, 8, 8), np.uint16))
    # A third channel at a different resolution, which the common crop cannot apply to.
    tifffile.imwrite(d / "S0" / "S0_C2_T0.tif", np.zeros((4, 6, 6), np.uint16))
    transforms = {"488": {"type": "translation", "shift": [0, 2, 1], "voxel_um": [1, 1, 1]}}
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    assert summary["crop_applied"] is True
    assert summary["tifs_skipped_shape"] == 1
    assert tifffile.imread(d / "S0" / "S0_C2_T0.tif").shape == (4, 6, 6)  # left untouched


@pytest.mark.unit
def test_align_dir_lock_is_stable_per_dir(tmp_path):
    """The per-dir lock registry returns the SAME lock for a dir (across path spellings) and a
    DIFFERENT lock for a different dir — so same-dir callers serialize, different dirs stay parallel."""
    a = tmp_path / "Denoised"
    a.mkdir()
    lock1 = ca._align_dir_lock(a)
    lock2 = ca._align_dir_lock(tmp_path / "sub" / ".." / "Denoised")  # same dir, different spelling
    other = ca._align_dir_lock(tmp_path / "Other")
    assert lock1 is lock2
    assert lock1 is not other
    assert hasattr(lock1, "acquire") and hasattr(lock1, "release")


@pytest.mark.unit
def test_apply_helper_concurrent_calls_align_each_scene_once(tmp_path):
    """The align stage is dispatched once per scene row on a thread pool, so several threads hit the
    same denoise dir at once. Each scene must be warped EXACTLY once (no double-warp, no leftover
    ``.aligning`` temp), with the moving peak landing on the reference peak."""
    import threading

    d = tmp_path / "Denoised_NoCrop"
    for s in range(4):
        ref = np.zeros((4, 8, 8), dtype=np.uint16)
        ref[1, 4, 4] = 100
        mov = np.zeros((4, 8, 8), dtype=np.uint16)
        mov[1, 3, 3] = 100  # offset by (0,1,1) from the reference
        _write_scene(d / f"S{s}", ref, mov)
    transforms = {"488": {"type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}

    results: list[dict] = []
    barrier = threading.Barrier(2)

    def _run():
        barrier.wait()  # maximize overlap
        results.append(ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1}))

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly the 4 scenes were aligned in total across both concurrent calls (one thread did the
    # work under the lock; the other found every sentinel written and no-op'd) — never 8.
    assert sum(r["scenes_aligned"] for r in results) == 4
    for s in range(4):
        scene = d / f"S{s}"
        assert (scene / ca.ALIGNED_SENTINEL).exists()
        assert not list(scene.glob("*.aligning"))  # no orphaned temp from a colliding writer
        mv = tifffile.imread(scene / f"S{s}_C1_T0.tif")
        ref_out = tifffile.imread(scene / f"S{s}_C0_T0.tif")
        # single correct warp: moving peak coincides with the (untouched) reference peak
        assert np.unravel_index(int(mv.argmax()), mv.shape) == np.unravel_index(int(ref_out.argmax()), ref_out.shape)


@pytest.mark.unit
def test_apply_helper_retries_a_transiently_locked_rename(tmp_path, monkeypatch):
    """A transient Windows sharing violation on the staged rename must be retried, not raised.

    The rename runs INSIDE the commit journal, so a PermissionError there leaves the scene
    marked indeterminate and the user has to restore it from the previous stage by hand. Windows
    CI hit exactly that (WinError 5 on ``S1_C1_T0.tif`` while a scanner held the just-written
    ``.aligning`` temp), so the lock is simulated here rather than left to a platform-specific run.
    """
    import os as _os

    from bfs2.utils import path_utils

    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}

    calls = {"n": 0}
    real_replace = _os.replace
    real_name = _os.name

    # The retry branch is Windows-only by design, but ``os.name`` cannot simply be faked for the
    # whole test: ``pathlib.Path()`` reads it on every construction and would hand the helper
    # WindowsPath objects on a Linux runner. Flip it only across the raise, which is the one
    # moment atomic_replace reads it.
    def _flaky(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            monkeypatch.setattr(path_utils.os, "name", "nt")
            raise PermissionError(5, "Access is denied")
        monkeypatch.setattr(path_utils.os, "name", real_name)
        return real_replace(a, b)

    monkeypatch.setattr(path_utils.os, "replace", _flaky)

    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})

    assert calls["n"] > 1, "the locked rename was not retried"
    assert summary["scenes_aligned"] == 1
    scene = d / "S0"
    assert (scene / ca.ALIGNED_SENTINEL).exists()
    assert not (scene / ca.COMMIT_JOURNAL).exists()  # the commit closed cleanly
    assert not list(scene.glob("*.aligning"))


@pytest.mark.unit
def test_atomic_crop_scene_leaves_no_sentinel_when_nothing_was_cropped(tmp_path):
    """Marking an empty / entirely-mismatched sibling scene as done would permanently exclude
    TIFFs written into it later, leaving them full-size while everything else is cropped."""
    scene = tmp_path / "S0"
    scene.mkdir()
    sl = (slice(0, 3), slice(1, 5), slice(1, 5))
    assert ca._atomic_crop_scene(scene, sl, (4, 8, 8)) == (0, 0)
    assert not (scene / ca.CROP_ALIGNED_SENTINEL).exists()

    # Only a mismatched-shape TIFF: still nothing cropped, so still no sentinel.
    tifffile.imwrite(scene / "S0_C0_T0.tif", np.zeros((4, 6, 6), np.uint16))
    assert ca._atomic_crop_scene(scene, sl, (4, 8, 8)) == (0, 1)
    assert not (scene / ca.CROP_ALIGNED_SENTINEL).exists()

    # A matching TIFF arrives later — it must still get cropped, and now the scene is done.
    tifffile.imwrite(scene / "S0_C1_T0.tif", np.zeros((4, 8, 8), np.uint16))
    cropped, skipped = ca._atomic_crop_scene(scene, sl, (4, 8, 8))
    assert (cropped, skipped) == (1, 1)
    assert tifffile.imread(scene / "S0_C1_T0.tif").shape == (3, 4, 4)
    assert (scene / ca.CROP_ALIGNED_SENTINEL).exists()


@pytest.mark.unit
def test_valid_interior_slices_handles_a_valid_region_off_the_bbox_centre():
    """A shear + large shift can put the bbox centre OUTSIDE the valid region. The search must fall
    back to the valid centroid instead of giving up and skipping the crop entirely."""
    matrix = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.85, 0.40, 0.0], [0.0, -0.40, 1.0, -16.0]])
    mask = ca._warp_validity_mask((3, 48, 48), {"type": "affine", "matrix": matrix.tolist()})
    centre = tuple(int(round((s - 1) / 2)) for s in mask.shape)
    assert not mask[centre]  # the bbox centre really is outside the valid region
    sl = ca._valid_interior_slices(mask)
    assert sl is not None
    assert mask[sl].all()
    assert all(s.stop - s.start > 1 for s in sl)


@pytest.mark.unit
def test_valid_interior_slices_always_returns_a_valid_box_over_random_affines():
    """Property test over a wide spread of rotation/shear/scale/shift: the crop must never contain
    an invalid voxel, and must not bail out to 'no crop' while a large valid region exists.

    This pins the bisection's monotonicity. Rounding the candidate box inward collapsed it to zero
    width at small t, so once the first midpoint failed every smaller t failed too and the search
    returned None for the great majority of these cases — silently leaving a zero rim.
    """
    rng = np.random.default_rng(7)
    tried = skipped = 0
    for _ in range(60):
        theta = np.deg2rad(rng.uniform(-25, 25))
        ty, tx = rng.uniform(-20, 20, 2)
        sy, sx = rng.uniform(0.9, 1.1, 2)
        matrix = np.array(
            [
                [1.0, 0.0, 0.0, rng.uniform(-1, 1)],
                [0.0, sy * np.cos(theta), -np.sin(theta), ty],
                [0.0, np.sin(theta), sx * np.cos(theta), tx],
            ]
        )
        mask = ca._warp_validity_mask((3, 48, 48), {"type": "affine", "matrix": matrix.tolist()})
        if mask.mean() < 0.05:
            continue  # almost nothing valid — no crop is the right answer
        tried += 1
        sl = ca._valid_interior_slices(mask)
        if sl is None:
            skipped += 1
            continue
        assert mask[sl].all(), f"crop {sl} contains invalid voxels for matrix {matrix.tolist()}"
    assert tried > 30  # the sweep actually exercised the search
    assert skipped == 0  # every case with a usable valid region produced a crop


@pytest.mark.unit
def test_resolve_alignment_channels_auto_partitions_by_reference_camera():
    """TL and 640 share the reference camera; 640 is the fit target because beads need a
    fluorescence channel. 405/560 are transformed even though the role table never heard of them."""
    ref, camera, moving = ca.resolve_alignment_channels(["TL", "405", "488", "560", "640", "Dummy"])
    assert ref == "640"
    assert sorted(camera) == ["640", "TL"]
    assert moving == ["405", "488", "560"]  # Dummy is a blank channel, excluded


@pytest.mark.unit
def test_resolve_alignment_channels_honours_custom_microscope_naming():
    """Names come from image metadata, so a site with its own vocabulary configures the split and
    never touches the built-in role table."""
    ref, camera, moving = ca.resolve_alignment_channels(
        ["Trans", "Blue", "Green", "Far Red"],
        ref_channel="Far Red",
        ref_camera_channels="Trans,Far Red",
    )
    assert (ref, sorted(camera), moving) == ("Far Red", ["Far Red", "Trans"], ["Blue", "Green"])


@pytest.mark.unit
def test_resolve_alignment_channels_matching_is_case_and_space_insensitive():
    ref, _camera, moving = ca.resolve_alignment_channels(
        ["Trans", "Blue", "Far Red"], ref_channel=" far red ", ref_camera_channels=" TRANS , far red "
    )
    assert ref == "Far Red"  # the caller's spelling comes back, not the query's
    assert moving == ["Blue"]


@pytest.mark.unit
def test_resolve_alignment_channels_fails_loud_on_unrecognized_names():
    """Custom naming with nothing configured must name the params to set, never guess a reference."""
    with pytest.raises(ValueError, match="align_ref_camera_channels"):
        ca.resolve_alignment_channels(["Trans", "Blue", "Green", "Far Red"])


@pytest.mark.unit
def test_resolve_alignment_channels_rejects_a_reference_off_the_reference_camera():
    """The fit reference must sit on the reference camera or it would be warped onto itself."""
    with pytest.raises(ValueError, match="not among the reference-camera channels"):
        ca.resolve_alignment_channels(["TL", "488", "640"], ref_channel="488", ref_camera_channels="TL,640")


@pytest.mark.unit
def test_resolve_alignment_channels_rejects_names_not_in_the_dataset():
    """A typo'd or bead-only name is reported against the dataset's actual channels."""
    with pytest.raises(ValueError, match="not in this dataset"):
        ca.resolve_alignment_channels(["TL", "488", "640"], ref_camera_channels="TL,Nonexistent")


@pytest.mark.unit
def test_apply_helper_never_warps_the_reference_named_in_the_json(tmp_path):
    """The reference channel is recognized from each entry's 'reference' field, so a stale JSON
    entry for it cannot resample the channel every intensity feature is measured from."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    before_ref = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    transforms = {
        "488": {"type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1], "reference": "640"},
        # A stale entry for the reference itself — must be skipped, not applied.
        "640": {"type": "translation", "shift": [0, 3, 3], "voxel_um": [1, 1, 1], "reference": "640"},
    }
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1, "640": 0})
    assert summary["channels"] == ["488"]
    # 640 is cropped to the common FOV like everything else (slicing, no interpolation) but its
    # voxels are untouched — a warp would have moved the peak by the stale (0,3,3) shift.
    np.testing.assert_array_equal(tifffile.imread(d / "S0" / "S0_C0_T0.tif"), before_ref[:, 1:, 1:])


@pytest.mark.unit
def test_apply_helper_skips_legacy_reference_entry_with_a_warning(tmp_path, caplog):
    """A JSON written before the reference field existed: the caller supplies the reference-camera
    names, and the stale entry is skipped with a warning rather than warping the reference."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    _write_scene(d / "S0", ref, np.zeros((4, 8, 8), dtype=np.uint16))
    before_ref = tifffile.imread(d / "S0" / "S0_C0_T0.tif")
    transforms = {  # no "reference" field anywhere — the legacy shape
        "488": {"type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]},
        "640": {"type": "translation", "shift": [0, 3, 3], "voxel_um": [1, 1, 1]},
    }
    with caplog.at_level("WARNING"):
        summary = ca.apply_channel_alignment_to_denoise_dir(
            d, transforms, {"488": 1, "640": 0}, reference_channels=["640"]
        )
    assert summary["channels"] == ["488"]
    assert "regenerate" in caplog.text
    np.testing.assert_array_equal(tifffile.imread(d / "S0" / "S0_C0_T0.tif"), before_ref[:, 1:, 1:])


@pytest.mark.unit
def test_explicitly_moving_brightfield_is_warped_when_transform_names_a_reference(tmp_path):
    """A brightfield channel placed in `moving` by align_ref_camera_channels must be warped.

    When ref_camera_channels names only the nuclei channel, a brightfield channel
    falls into `moving` and generate_channel_alignment writes its transform with a
    "reference" field. The apply step must honour that: skipping every brightfield
    unconditionally leaves an explicitly-configured moving channel unwarped, and
    the scene ships mis-registered with no error. Legacy transforms (no
    "reference" key) keep the old skip -- see the test above.
    """
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100  # offset by (0,1,1) from the reference
    _write_scene(d / "S0", ref, mov, ref_idx=0, mov_idx=1)
    transforms = {
        # "405" is the fit reference (nuclei, on the reference camera).
        # "TL" is brightfield but was explicitly configured as MOVING, so its
        # transform carries a reference field and it must be warped.
        "TL": {
            "channel": "TL",
            "reference": "405",
            "type": "translation",
            "shift": [0, 1, 1],
            "voxel_um": [1, 1, 1],
        },
    }
    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"405": 0, "tl": 1})
    assert summary["channels"] == ["TL"], "explicitly-moving brightfield was skipped, not warped"
    assert summary["scenes_aligned"] == 1


@pytest.mark.unit
def test_interrupted_commit_leaves_a_journal_and_the_retry_refuses(tmp_path, monkeypatch):
    """Failure injection: dying inside the rename loop must not let a re-run double-warp.

    os.replace is atomic per file, never across a scene. If the process stops part-way
    through the loop, some TIFFs carry the warp and some do not, no sentinel is written,
    and nothing on disk distinguishes them -- so the documented recovery (re-run) would
    warp an unknown subset a second time.
    """
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"channel": "488", "type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}

    import os as _os

    real_replace = _os.replace
    calls = {"n": 0}

    def die_on_first_replace(src, dst):
        calls["n"] += 1
        raise KeyboardInterrupt("simulated interrupt inside the rename loop")

    monkeypatch.setattr(_os, "replace", die_on_first_replace)
    with pytest.raises(KeyboardInterrupt):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})

    monkeypatch.setattr(_os, "replace", real_replace)
    journal = d / "S0" / ca.COMMIT_JOURNAL
    assert journal.exists(), "an interrupted commit must leave the journal behind"
    assert not (d / "S0" / ca.ALIGNED_SENTINEL).exists(), "no sentinel on an interrupted commit"

    # The retry must refuse this scene by name rather than warping it again.
    with pytest.raises(RuntimeError, match="interrupted alignment commit"):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})


@pytest.mark.unit
def test_journal_is_removed_after_a_successful_commit(tmp_path):
    """A completed scene leaves no journal, so the next run proceeds normally."""
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"channel": "488", "type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}

    summary = ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    assert summary["scenes_aligned"] == 1
    assert not (d / "S0" / ca.COMMIT_JOURNAL).exists()
    assert (d / "S0" / ca.ALIGNED_SENTINEL).exists()
    # A second run is a clean no-op (sentinel short-circuits before the journal check).
    assert ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})["scenes_aligned"] == 0


@pytest.mark.unit
def test_interrupt_between_the_last_replace_and_the_sentinel_still_blocks_a_retry(tmp_path, monkeypatch):
    """Failure injection in the gap AFTER the replaces and BEFORE the sentinel.

    Closing the journal at the end of the rename loop is not enough: sibling cropping
    and the sentinel write both happen afterwards, and an interrupt in that window
    leaves warped TIFFs with neither marker -- which a retry would warp again. The
    journal therefore has to span through the sentinel write, the actual commit point.
    """
    d = tmp_path / "Denoised_NoCrop"
    ref = np.zeros((4, 8, 8), dtype=np.uint16)
    ref[1, 4, 4] = 100
    mov = np.zeros((4, 8, 8), dtype=np.uint16)
    mov[1, 3, 3] = 100
    _write_scene(d / "S0", ref, mov)
    transforms = {"488": {"channel": "488", "type": "translation", "shift": [0, 1, 1], "voxel_um": [1, 1, 1]}}

    real_write_text = Path.write_text

    def die_on_sentinel(self, *args, **kwargs):
        if self.name == ca.ALIGNED_SENTINEL:
            raise KeyboardInterrupt("simulated interrupt before the sentinel lands")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", die_on_sentinel)
    with pytest.raises(KeyboardInterrupt):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
    monkeypatch.setattr(Path, "write_text", real_write_text)

    assert (d / "S0" / ca.COMMIT_JOURNAL).exists(), "journal must survive the pre-sentinel gap"
    assert not (d / "S0" / ca.ALIGNED_SENTINEL).exists()
    with pytest.raises(RuntimeError, match="interrupted alignment commit"):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})
