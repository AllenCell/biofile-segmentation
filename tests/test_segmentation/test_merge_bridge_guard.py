"""A small piece touching two nuclei must not fuse them.

The merge rules judge one interface at a time and union-find is transitive: a
debris or bead piece that passed against nucleus 1 and again against nucleus 2
fused both nuclei. On the AICS61 lattice series 9 of 14 merges confirmed in
napari were made this way.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei


def _row(volumes):
    """Touching 8x8 cuboids in a row along x, one label per requested voxel count."""
    side = 8
    depths = [int(np.ceil(v / (side * side))) for v in volumes]
    masks = np.zeros((side, side, sum(depths) + 2), dtype=np.uint16)
    x = 0
    for label, depth in enumerate(depths, start=1):
        masks[:, :, x : x + depth] = label
        x += depth
    return masks


def _component_of(merged, masks, label):
    return int(np.bincount(merged[masks == label]).argmax())


@pytest.mark.unit
def test_a_piece_between_two_nuclei_joins_at_most_one_of_them():
    # nucleus (640) | piece (64) | nucleus (640) | two more nuclei set the median
    masks = _row([640, 60, 640, 640, 640])

    merged, audit = merge_oversegmented_nuclei(masks, use_gpu=False, union_volume_max=750)

    assert _component_of(merged, masks, 1) != _component_of(merged, masks, 3), "the two nuclei were fused"
    assert audit.as_dict()["bridges_blocked"] >= 1
    assert _component_of(merged, masks, 2) in {_component_of(merged, masks, 1), _component_of(merged, masks, 3)}


@pytest.mark.unit
def test_a_nucleus_shattered_into_three_pieces_still_reassembles():
    # piece (256) | sliver (64) | piece (256) sums under one nucleus: one object
    masks = _row([250, 60, 250, 640, 640, 640])

    merged, audit = merge_oversegmented_nuclei(masks, use_gpu=False, union_volume_max=750)

    assert _component_of(merged, masks, 1) == _component_of(merged, masks, 2) == _component_of(merged, masks, 3)
    assert audit.as_dict()["bridges_blocked"] == 0


@pytest.mark.unit
def test_bridge_guard_counts_across_rounds():
    masks = _row([640, 60, 640, 640, 640])

    _, audit = merge_oversegmented_nuclei(masks, use_gpu=False, union_volume_max=750, max_rounds=3)

    assert audit.as_dict()["bridges_blocked"] >= 1
