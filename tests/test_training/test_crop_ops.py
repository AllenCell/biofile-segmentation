"""Tests for bfs2.training.crop_ops: behaviour, and equivalence with the original Liberali scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bfs2.training import crop_ops

LIBERALI_VOXEL = (2.0, 0.26, 0.26)


def _reference():
    path = Path(__file__).with_name("_crop_review_reference.py")
    spec = importlib.util.spec_from_file_location("_crop_review_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REF = _reference()


def _ellipsoid(shape, centre, radii):
    zz, yy, xx = np.indices(shape)
    return sum(((g - c) / r) ** 2 for g, c, r in zip((zz, yy, xx), centre, radii, strict=True)) <= 1.0


def _scene(seed=0):
    """Two touching nuclei (one label each), a third separate one, a smooth bright image with a haze."""
    rng = np.random.default_rng(seed)
    shape = (9, 48, 64)
    a = _ellipsoid(shape, (4, 24, 20), (3.5, 10, 10))
    b = _ellipsoid(shape, (4, 24, 38), (3.5, 10, 10)) & ~a
    c = _ellipsoid(shape, (4, 8, 56), (2.5, 6, 6)) & ~a & ~b
    lab = np.zeros(shape, np.uint16)
    lab[a], lab[b], lab[c] = 1, 2, 3
    zz, yy, xx = np.indices(shape)
    img = np.zeros(shape, np.float32)
    for (cz, cy, cx), amp in (((4, 24, 20), 1000), ((4, 24, 38), 900), ((4, 8, 56), 800)):
        img += amp * np.exp(-(((zz - cz) / 3.0) ** 2 + ((yy - cy) / 7.0) ** 2 + ((xx - cx) / 7.0) ** 2))
    img += 50 + rng.normal(0, 5, shape).astype(np.float32)
    return img.astype(np.uint16), lab


def _spurred():
    """Two touching nuclei, with a 2-voxel strip of label 1 running along label 2's top border."""
    lab = np.zeros((3, 40, 40), np.uint16)
    lab[:, 5:35, 5:20] = 1
    lab[:, 7:35, 20:35] = 2
    lab[:, 5:7, 20:33] = 1  # the spur
    return lab


@pytest.mark.unit
def test_trim_mask_liberali_voxel_matches_original_script():
    img, lab = _scene()
    for frac in (0.3, 0.5, 0.8):
        for k in (1, 2, 3):
            obj = lab == k
            np.testing.assert_array_equal(
                crop_ops.trim_mask(img, obj, lab == 0, frac), REF.trim_mask(img, obj, lab == 0, frac)
            )


@pytest.mark.unit
def test_grow_shrink_grow_z_liberali_voxel_match_original_script():
    _, lab = _scene()
    for k in (1, 2, 3):
        obj = lab == k
        np.testing.assert_array_equal(crop_ops.grow_mask(obj, lab == 0), REF.grow_mask(obj, lab == 0))
        np.testing.assert_array_equal(crop_ops.shrink_mask(obj), REF.shrink_mask(obj))
        for plane in (0, 4, 8):
            np.testing.assert_array_equal(
                crop_ops.grow_z_mask(obj, lab == 0, plane), REF.grow_z_mask(obj, lab == 0, plane)
            )


@pytest.mark.unit
def test_split_mask_liberali_voxel_matches_original_script():
    img, lab = _scene()
    joined = (lab == 1) | (lab == 2)
    ours = crop_ops.split_mask(img, joined, LIBERALI_VOXEL)
    ref = REF.split_mask(img, joined)
    assert ours is not None and ref is not None
    np.testing.assert_array_equal(ours[0], ref[0])
    assert ours[1] == ref[1]
    seeds = np.array([[4, 24, 20], [4, 24, 38]])
    ours_seeded = crop_ops.split_mask(img, joined, LIBERALI_VOXEL, seeds)
    ref_seeded = REF.split_mask(img, joined, seeds)
    np.testing.assert_array_equal(ours_seeded[0], ref_seeded[0])


@pytest.mark.unit
def test_new_mask_and_leak_suspects_liberali_voxel_match_original_script():
    img, lab = _scene()
    without_3 = np.where(lab == 3, 0, lab)
    seed = (4, 8, 56)
    np.testing.assert_array_equal(
        crop_ops.new_mask(img, without_3 == 0, seed, LIBERALI_VOXEL), REF.new_mask(img, without_3 == 0, seed)
    )
    haze = lab.copy()
    haze[:, 30:46, 2:30][haze[:, 30:46, 2:30] == 0] = 1  # label 1 leaks into dim background
    assert crop_ops.leak_suspects(img, haze) == REF.leak_suspects(img, haze)


@pytest.mark.unit
def test_clean_contact_spurs_liberali_matches_original_script_loop():
    for lab in (_spurred(), _scene()[1]):
        ref = lab
        for _ in range(REF.MAX_PASSES):
            again, _moved = REF.clean(ref)
            if np.array_equal(again, ref):
                break
            ref = again
        cleaned, removed = crop_ops.clean_contact_spurs(lab)
        np.testing.assert_array_equal(cleaned, ref)
        np.testing.assert_array_equal(removed, np.where(ref != lab, lab, 0))
        assert crop_ops.split_labels(cleaned) == REF.split_nuclei(ref)


@pytest.mark.unit
def test_grow_mask_touching_neighbour_never_takes_its_voxels():
    _, lab = _scene()
    obj = lab == 1
    grown = obj
    for _ in range(6):
        grown = crop_ops.grow_mask(grown, (lab == 0) & ~grown)
    assert not (grown & (lab == 2)).any() and not (grown & (lab == 3)).any()
    assert grown.sum() > obj.sum()


@pytest.mark.unit
def test_shrink_mask_strand_into_neighbour_keeps_main_body():
    body = np.zeros((1, 30, 40), bool)
    body[0, 5:25, 5:20] = True
    body[0, 14, 20:35] = True  # one-voxel strand
    shrunk = crop_ops.shrink_mask(body)
    assert shrunk[0, 15, 12] and not shrunk[0, 14, 30:].any()
    assert crop_ops.shrink_mask(np.zeros((1, 3, 3), bool)).sum() == 0


@pytest.mark.unit
def test_split_mask_two_touching_blobs_recovers_both():
    img, lab = _scene()
    joined = (lab == 1) | (lab == 2)
    second, depth = crop_ops.split_mask(img, joined, LIBERALI_VOXEL)
    first = joined & ~second
    for part in (first, second):
        best = max((part & (lab == k)).sum() / part.sum() for k in (1, 2))
        assert best > 0.9
    assert depth > 0


@pytest.mark.unit
def test_split_mask_single_blob_without_second_seed_returns_none():
    img, lab = _scene()
    assert crop_ops.split_mask(img, lab == 3, (2.0, 2.0, 2.0)) is None


@pytest.mark.unit
def test_trim_mask_haze_around_nucleus_keeps_smooth_core():
    img, lab = _scene()
    core = lab == 1
    haze = core | (crop_ops.grow_mask(crop_ops.grow_mask(crop_ops.grow_mask(core, lab == 0), lab == 0), lab == 0))
    trimmed = crop_ops.trim_mask(img, haze, (lab == 0) & ~haze, 0.3)
    assert trimmed.sum() < haze.sum()
    assert trimmed[4, 24, 20] and not (trimmed & ~haze).any()
    assert len(crop_ops.split_labels(trimmed.astype(np.uint16))) == 0  # one smooth piece


@pytest.mark.unit
def test_grow_z_mask_empty_plane_fills_from_nearest_footprint():
    obj = np.zeros((5, 20, 20), bool)
    obj[2, 5:15, 5:15] = True
    free = ~obj
    grown = crop_ops.grow_z_mask(obj, free, 3)
    assert grown[3].sum() == 64 and grown[2].sum() == 100  # eroded by one voxel
    both = crop_ops.grow_z_mask(obj, free, 2)
    assert both[1].any() and both[3].any()


@pytest.mark.unit
def test_new_mask_click_on_unmasked_nucleus_grows_inside_free_voxels():
    img, lab = _scene()
    free = lab == 0
    free |= lab == 3
    new = crop_ops.new_mask(img, free, (4, 8, 56), LIBERALI_VOXEL)
    assert new.any() and not (new & ~free).any()
    assert not crop_ops.new_mask(img, free, (0, 47, 0), LIBERALI_VOXEL).any()  # dim corner: nothing


@pytest.mark.unit
def test_clean_contact_spurs_spur_along_neighbour_moves_to_neighbour():
    lab = _spurred()
    cleaned, removed = crop_ops.clean_contact_spurs(lab)
    assert (cleaned[:, 5:7, 24:33] == 2).all()
    assert (removed[:, 5:7, 24:33] == 1).all() and (cleaned[:, 10:30, 8:17] == 1).all()


@pytest.mark.unit
def test_clean_contact_spurs_stray_piece_goes_to_neighbour():
    lab = np.zeros((3, 30, 40), np.uint16)
    lab[:, 5:25, 5:20] = 1
    lab[:, 5:25, 20:35] = 2
    lab[1, 12:14, 30:32] = 1  # tiny detached bit of 1 inside 2
    cleaned, _ = crop_ops.clean_contact_spurs(lab)
    assert (cleaned[1, 12:14, 30:32] == 2).all()
    assert crop_ops.split_labels(cleaned) == []


@pytest.mark.unit
def test_split_labels_two_pieces_listed():
    lab = np.zeros((1, 10, 10), np.uint16)
    lab[0, 1:3, 1:3] = 4
    lab[0, 6:8, 6:8] = 4
    lab[0, 1:3, 6:8] = 5
    assert crop_ops.split_labels(lab) == [4]


@pytest.mark.unit
def test_main_piece_no_overlap_takes_largest():
    mask = np.zeros((1, 10, 10), bool)
    mask[0, 0:2, 0:2] = True
    mask[0, 5:9, 5:9] = True
    piece = crop_ops.main_piece(mask, np.zeros_like(mask))
    assert piece.sum() == 16
