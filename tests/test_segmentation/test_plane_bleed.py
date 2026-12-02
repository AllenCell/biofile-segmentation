"""Giving flow-bleed plane pieces back to the nucleus they belong to (bfs2.segmentation.plane_bleed)."""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.plane_bleed import fix_plane_bleed


def _disk(shape, cy, cx, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _sliver_volume():
    """Nucleus 1 in planes 0-5, nucleus 2 in planes 3-8. In plane 2, where 2 has no body, the right-hand cap of
    1's disk is labelled 2: a bleed. 2's own planes are far larger than that cap."""
    vol = np.zeros((9, 40, 60), dtype=np.uint16)
    for z in range(0, 6):
        vol[z][_disk((40, 60), 20, 18, 9)] = 1
    for z in range(3, 9):
        vol[z][_disk((40, 60), 20, 42, 9)] = 2
    cap = _disk((40, 60), 20, 18, 9) & (np.arange(60)[None, :] >= 24)
    vol[2][cap] = 2
    return vol


@pytest.mark.unit
def test_a_sliver_in_a_plane_its_nucleus_is_absent_from_goes_to_the_nucleus_it_touches():
    vol = _sliver_volume()
    strip = (vol == 2) & (np.arange(9)[:, None, None] == 2)

    out, audit = fix_plane_bleed(vol, use_gpu=False)

    assert (out[strip] == 1).all()
    assert audit.by_size_rule >= 1 and audit.voxels_moved == int(strip.sum())
    # Everything else is untouched, and no voxel left the masks.
    assert np.array_equal(out[~strip], vol[~strip])
    assert out.dtype == vol.dtype


@pytest.mark.unit
def test_two_convex_nuclei_touching_side_by_side_keep_their_borders():
    vol = np.zeros((6, 40, 60), dtype=np.uint16)
    for z in range(6):
        vol[z][_disk((40, 60), 20, 20, 10)] = 1
        vol[z][_disk((40, 60), 20, 39, 10) & (vol[z] == 0)] = 2

    out, audit = fix_plane_bleed(vol, use_gpu=False)

    assert np.array_equal(out, vol)
    assert audit.pieces_moved == 0


@pytest.mark.unit
def test_a_concave_crescent_pressed_into_a_convex_neighbour_is_given_back():
    """Too big for the size rule (most of its own label's largest plane) but a crescent pressed into a disk:
    giving it back closes the notch it made, so the neighbour's piece becomes convex again."""
    shape = (70, 70)
    disk = _disk(shape, 35, 35, 16)
    crescent = disk & _disk(shape, 35, 18, 15) & ~_disk(shape, 35, 18, 8)
    vol = np.zeros((6, *shape), dtype=np.uint16)
    for z in range(6):
        vol[z][disk] = 1
    for z in (0, 1):
        vol[z][disk & _disk(shape, 35, 18, 15)] = 0  # the crescent and the sliver beyond it
        vol[z][disk & ~_disk(shape, 35, 18, 15)] = 1
        vol[z][crescent] = 2
    vol[4][_disk(shape, 8, 8, 6)] = 2  # label 2's only other plane, smaller than the crescent

    out, audit = fix_plane_bleed(vol, use_gpu=False)

    assert (out[0][crescent] == 1).all() and (out[1][crescent] == 1).all()
    assert audit.by_notch_rule == 2 and audit.by_size_rule == 0


@pytest.mark.unit
def test_only_labels_restricts_the_moves_to_those_labels():
    vol = _sliver_volume()

    out, audit = fix_plane_bleed(vol, use_gpu=False, only_labels=[7])
    assert np.array_equal(out, vol) and audit.pieces_moved == 0

    out, audit = fix_plane_bleed(vol, use_gpu=False, only_labels=[1])  # the strip goes TO label 1
    assert audit.pieces_moved == 1


@pytest.mark.unit
@pytest.mark.parametrize("vol", [np.zeros((5, 8, 8), np.uint16), np.ones((8, 8), np.uint16), None])
def test_empty_flat_and_missing_masks_come_back_unchanged(vol):
    out, audit = fix_plane_bleed(vol, use_gpu=False)
    assert out is vol and audit.pieces_moved == 0


@pytest.mark.unit
def test_chunked_planes_give_the_same_answer(monkeypatch):
    import bfs2.segmentation.plane_bleed as pb

    vol = _sliver_volume()
    whole, _ = fix_plane_bleed(vol, use_gpu=False)
    monkeypatch.setattr(pb, "CHUNK_VOXELS", 40 * 60 * 2)  # two planes per chunk
    chunked, _ = fix_plane_bleed(vol, use_gpu=False)
    assert np.array_equal(whole, chunked)


@pytest.mark.gpu
def test_gpu_and_cpu_agree():
    pytest.importorskip("cupy")
    from bfs2.utils.xp import HAS_CUPY

    if not HAS_CUPY:
        pytest.skip("no usable CUDA device")
    rng = np.random.default_rng(0)
    vol = _sliver_volume()
    vol[4, 30:34, 20:40] = 2  # another bleed, across 1
    vol[rng.random(vol.shape) < 0.002] = 0  # holes split some pieces
    cpu, a = fix_plane_bleed(vol, use_gpu=False)
    gpu, b = fix_plane_bleed(vol, use_gpu=True)
    assert np.array_equal(cpu, gpu) and a.as_dict() == b.as_dict()


@pytest.mark.unit
def test_segmentation_runs_it_only_when_asked():
    from bfs2.segmentation.orchestrator import apply_plane_bleed_fix

    vol = _sliver_volume()
    assert apply_plane_bleed_fix(vol, {"seg_fix_plane_bleed": "false"}) is vol
    fixed = apply_plane_bleed_fix(vol, {"seg_fix_plane_bleed": "true"})
    assert not np.array_equal(fixed, vol)
    assert apply_plane_bleed_fix(None, {"seg_fix_plane_bleed": "true"}) is None
