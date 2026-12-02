"""Rule A must not glue a fragment onto an already over-merged nucleus.

Rule A absorbed a sub-threshold fragment into its best-contact neighbour on
contact fraction alone, with no ceiling on the result. On two real lattice
frames that made the over-segmentation WORSE: the largest object went
1934 -> 2072 um3 at T0142 and 1759 -> 2491 at T0204 -- and each then "split"
a frame later, costing a track.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei


def _labels_with(volumes, gap=0):
    """A 1-D row of touching cuboids, one per requested voxel count."""
    side = 8
    per_slab = side * side
    vol = np.zeros((side, side, sum(int(np.ceil(v / per_slab)) for v in volumes) + 2), dtype=np.uint16)
    x = 0
    for i, v in enumerate(volumes, start=1):
        depth = int(np.ceil(v / per_slab))
        vol[:, :, x : x + depth] = i
        x += depth
    return vol


@pytest.mark.unit
def test_a_fragment_is_not_absorbed_into_an_oversized_neighbour():
    """A big parent plus a fragment must stay apart once past the ceiling."""
    # median of the population is set by the three normal nuclei; the first
    # object is already ~3x that, i.e. an over-merge.
    masks = _labels_with([1920, 60, 640, 640, 640])

    merged, audit = merge_oversegmented_nuclei(masks, use_gpu=False, absorb_union_median_factor=2.0)

    info = audit.as_dict()
    assert info["rule_a_blocked_by_ceiling"] >= 1, info
    assert 2 in np.unique(merged), "the fragment must survive as its own label"
    biggest = max(int((merged == lid).sum()) for lid in np.unique(merged) if lid)
    assert biggest <= int((masks == 1).sum()), "the merge must not grow the largest object"


@pytest.mark.unit
def test_a_fragment_on_a_normal_nucleus_still_merges():
    """The ceiling must not break Rule A's actual job."""
    masks = _labels_with([640, 60, 640, 640, 640])

    merged, audit = merge_oversegmented_nuclei(masks, use_gpu=False, absorb_union_median_factor=2.0)

    info = audit.as_dict()
    assert info["rule_a_merges"] >= 1, info
    assert info["rule_a_blocked_by_ceiling"] == 0, info


@pytest.mark.unit
def test_the_ceiling_is_disabled_at_zero():
    """0 restores the pre-fix behaviour exactly, for a caller that wants it."""
    masks = _labels_with([1920, 60, 640, 640, 640])

    _, audit = merge_oversegmented_nuclei(masks, use_gpu=False, absorb_union_median_factor=0.0)

    assert audit.as_dict()["rule_a_blocked_by_ceiling"] == 0


@pytest.mark.unit
def test_several_fragments_cannot_grow_one_parent_past_the_ceiling():
    """Volume is charged per COMPONENT, so fragments cannot accumulate.

    Charging each union against the single label's volume instead would let a
    parent grow past the ceiling one fragment at a time.
    """
    masks = _labels_with([1200, 200, 200, 200, 200, 640, 640, 640])
    before = max(int((masks == lid).sum()) for lid in np.unique(masks) if lid)

    merged, audit = merge_oversegmented_nuclei(masks, use_gpu=False, absorb_union_median_factor=2.0)

    # The ceiling prevents GROWTH. A label that already starts above it stays
    # above it -- splitting an over-merge is segmentation's job, not Rule A's.
    after = max(int((merged == lid).sum()) for lid in np.unique(merged) if lid)
    # Asserting the growth invariant, not the blocked COUNT: in this geometry
    # Rule B claims the pairs first, so Rule A never sees them. The invariant
    # holds whichever rule fires, which is the point.
    assert after == before, f"the oversized parent grew {before} -> {after}"
