"""Tests for bfs2/preprocessing/channel_alignment.py — the pipeline apply helper and the
warp/crop primitives it relies on. The pure registration math (bead detection, transform
estimation) is exercised by tests/test_tools/test_align_channels.py against the same functions."""

from __future__ import annotations

import json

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

    summary = ca.generate_channel_alignment(beads, out_json, moving_channels=["488"])

    assert out_json.exists()
    written = json.loads(out_json.read_text())
    assert set(written) == {"488"}
    assert written["488"]["type"] == "translation" and written["488"]["channel"] == "488"
    # fixed - moving == -(0,-2,1) == (0,2,-1); the estimated shift recovers the in-plane offset
    assert np.allclose(written["488"]["shift"][1:], [2.0, -1.0], atol=1.0)
    assert summary["bf_channel"] == "TL"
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
def test_generate_channel_alignment_no_brightfield_raises(tmp_path, monkeypatch):
    """No brightfield channel in the bead image -> cannot resolve a reference; fails loud."""
    monkeypatch.setattr(
        ca, "load_channels", lambda path, channel_names=None: {"488": np.zeros((2, 4, 4)), "640": np.zeros((2, 4, 4))}
    )
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    with pytest.raises(ValueError, match="brightfield"):
        ca.generate_channel_alignment(beads, tmp_path / "out.json", moving_channels=["488"])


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
def test_generate_channel_alignment_bf_channel_override(tmp_path, monkeypatch):
    """bf_channel names a non-role reference (e.g. 'Brightfield') that classify_channel would not
    resolve on its own — restoring the CLI --bf-channel / bf_channel_index-role behavior."""
    pytest.importorskip("scipy")
    monkeypatch.setenv("BFS_ALIGN_CPU", "1")
    bf = _bead_grid_volume()
    mov = ca.as_numpy(ca.apply_translation(bf, [0.0, -2.0, 1.0]))
    # "Brightfield" is NOT in CHANNEL_ROLE_SETS['brightfield'] -> auto-resolve would fail.
    monkeypatch.setattr(ca, "load_channels", lambda path, channel_names=None: {"Brightfield": bf, "488": mov})
    beads = tmp_path / "beads.nd2"
    beads.write_bytes(b"")
    with pytest.raises(ValueError, match="brightfield"):
        ca.generate_channel_alignment(beads, tmp_path / "auto.json", moving_channels=["488"])
    summary = ca.generate_channel_alignment(
        beads, tmp_path / "configs" / "channel_alignment.json", moving_channels=["488"], bf_channel="Brightfield"
    )
    assert summary["bf_channel"] == "Brightfield"
    assert summary["channels"] == ["488"]


@pytest.mark.unit
def test_apply_helper_raises_on_affine_over_crop_layout(tmp_path):
    """Affine transforms are unsafe on per-scene cropped stacks and must raise, not warp."""
    d = tmp_path / "Denoised_Crop"  # folder name marks a crop layout
    _write_scene(d / "S0", np.zeros((3, 5, 5), np.uint16), np.zeros((3, 5, 5), np.uint16))
    matrix = np.hstack([np.eye(3), np.zeros((3, 1))]).tolist()
    transforms = {"488": {"type": "affine", "matrix": matrix, "voxel_um": [1, 1, 1]}}
    with pytest.raises(ValueError, match="translation"):
        ca.apply_channel_alignment_to_denoise_dir(d, transforms, {"488": 1})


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
