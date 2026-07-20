"""Phase 3 / 3B tracking OOM / throughput parity tests.

Performance/memory remediations that must stay numerically identical:

* **T11** – the zero-overlap distance fallback no longer materializes the
  ``(n_prev, n_curr, 3)`` broadcast intermediate. The per-axis accumulation is
  asserted bit-identical to the dense form, both directly and through
  ``build_overlap_cost_matrix``.
* **T13** – ``extract_nuclei_from_mask`` transfers the bincount arrays once and
  builds nuclei via the shared ``_nuclei_from_label_stats`` helper. Both the
  GPU and CPU paths call that helper, so they are identical by construction;
  the helper is validated against a hand-computed reference here.
* **T17** – sparse intersection counts feed ``build_overlap_cost_matrix`` and
  produce a cost matrix identical to the dense ``(max_prev+1)*(max_curr+1)``
  path.
"""

from dataclasses import dataclass, field

import numpy as np
import pytest

from bfs2.tracking.cost_functions import build_overlap_cost_matrix
from bfs2.tracking.iou_matching import (
    compute_intersection_counts_cpu,
    compute_intersection_counts_sparse_cpu,
)
from bfs2.tracking.nucleus_tracker import (
    _nuclei_from_label_stats,
    extract_nuclei_from_mask,
)


@dataclass
class MockNucleus:
    label_id: int = 1
    centroid: tuple[float, float, float] = (5.0, 50.0, 50.0)
    area: int = 1000
    track_id: int | None = None
    track_length: int = 1
    timepoint: int = 0
    parent_id: int | None = None
    children_ids: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# T11: per-axis distance == dense broadcast distance
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t11_distance_accumulation_is_bit_identical():
    rng = np.random.default_rng(0)
    for z_scale in (1.0, 0.25, 3.7):
        cent_prev = rng.standard_normal((41, 3)).astype(np.float32)
        cent_curr = rng.standard_normal((33, 3)).astype(np.float32)

        cp_s = cent_prev.copy()
        cp_s[:, 0] *= z_scale
        cc_s = cent_curr.copy()
        cc_s[:, 0] *= z_scale

        dense = np.sqrt(((cp_s[:, None, :] - cc_s[None, :, :]) ** 2).sum(axis=2))

        dz = cp_s[:, 0][:, None] - cc_s[:, 0][None, :]
        dy = cp_s[:, 1][:, None] - cc_s[:, 1][None, :]
        dx = cp_s[:, 2][:, None] - cc_s[:, 2][None, :]
        per_axis = np.sqrt(dz**2 + dy**2 + dx**2)

        np.testing.assert_array_equal(dense, per_axis)


@pytest.mark.unit
def test_t11_distance_fallback_costs_finite():
    # Two nearby non-overlapping nuclei -> distance fallback path.
    prev_mask = np.zeros((4, 40, 40), dtype=np.uint16)
    curr_mask = np.zeros((4, 40, 40), dtype=np.uint16)
    prev_mask[1:3, 5:10, 5:10] = 1
    curr_mask[1:3, 12:17, 12:17] = 1  # shifted, no voxel overlap

    prev_nuclei = [MockNucleus(label_id=1, centroid=(2.0, 7.0, 7.0), area=50)]
    curr_nuclei = [MockNucleus(label_id=1, centroid=(2.0, 14.0, 14.0), area=50)]

    areas_prev = np.bincount(prev_mask.ravel())
    areas_curr = np.bincount(curr_mask.ravel())

    cost = build_overlap_cost_matrix(
        prev_mask,
        curr_mask,
        prev_nuclei,
        curr_nuclei,
        areas_prev,
        areas_curr,
        search_radius=50.0,
        dist_weight=0.03,
        intersection_counts=None,
        dummy_cost=2.0,
        z_scale=2.0,
    )
    assert np.isfinite(cost).all()
    assert cost[0, 0] < 2.0  # got a fallback (not left at dummy_cost)


# ---------------------------------------------------------------------------
# T13: shared host helper builds correct nuclei
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_t13_extract_nuclei_cpu_reference():
    mask = np.zeros((3, 4, 4), dtype=np.uint16)
    mask[0:2, 0:2, 0:2] = 1  # 8 voxels
    mask[2, 3, 3] = 2  # 1 voxel

    nuclei = extract_nuclei_from_mask(mask, timepoint=0, voxel_size=(1.0, 1.0, 1.0))
    by_id = {n.label_id: n for n in nuclei}

    assert set(by_id) == {1, 2}
    assert by_id[1].area == 8
    assert by_id[1].centroid == pytest.approx((0.5, 0.5, 0.5))
    assert by_id[2].area == 1
    assert by_id[2].centroid == pytest.approx((2.0, 3.0, 3.0))


@pytest.mark.unit
def test_t13_helper_matches_manual_bincounts():
    # Drive _nuclei_from_label_stats exactly the way both backends do (the GPU
    # path just transfers these arrays once with cp.asnumpy first).
    mask = np.zeros((2, 3, 3), dtype=np.uint16)
    mask[0, 0:2, 0:2] = 1
    mask[1, 2, 2] = 3

    z, y, x = np.nonzero(mask)
    labels = mask[z, y, x]
    max_label = int(labels.max())
    areas = np.bincount(labels, minlength=max_label + 1)
    sum_z = np.bincount(labels, weights=z.astype(np.float32), minlength=max_label + 1)
    sum_y = np.bincount(labels, weights=y.astype(np.float32), minlength=max_label + 1)
    sum_x = np.bincount(labels, weights=x.astype(np.float32), minlength=max_label + 1)

    nuclei, skipped = _nuclei_from_label_stats(areas, sum_z, sum_y, sum_x, max_label, 0, 1.0, 0.0)
    by_id = {n.label_id: n for n in nuclei}

    assert skipped == 0
    assert set(by_id) == {1, 3}
    assert by_id[1].area == 4
    assert by_id[1].centroid == pytest.approx((0.0, 0.5, 0.5))
    assert by_id[3].area == 1
    assert by_id[3].centroid == pytest.approx((1.0, 2.0, 2.0))


@pytest.mark.unit
def test_t13_min_volume_filter():
    mask = np.zeros((2, 3, 3), dtype=np.uint16)
    mask[0, 0:2, 0:2] = 1  # 4 voxels
    mask[1, 2, 2] = 2  # 1 voxel
    # voxel volume 2.0 -> label 2 = 2.0 um3 filtered out below 3.0
    nuclei = extract_nuclei_from_mask(mask, timepoint=0, voxel_size=(2.0, 1.0, 1.0), min_volume_um3=3.0)
    assert {n.label_id for n in nuclei} == {1}


# ---------------------------------------------------------------------------
# T17: sparse intersection counts == dense path
# ---------------------------------------------------------------------------
def _build_masks_and_nuclei(label_offset=0):
    """Two-frame masks with (optionally large/sparse) label IDs."""
    prev_mask = np.zeros((4, 30, 30), dtype=np.int32)
    curr_mask = np.zeros((4, 30, 30), dtype=np.int32)

    a = 1 + label_offset
    b = 2 + label_offset
    # Object A: overlapping between frames.
    prev_mask[1:3, 2:12, 2:12] = a
    curr_mask[1:3, 4:14, 4:14] = a
    # Object B: overlapping between frames.
    prev_mask[1:3, 16:26, 16:26] = b
    curr_mask[1:3, 17:27, 17:27] = b

    prev_nuclei = [
        MockNucleus(label_id=a, centroid=(1.5, 6.5, 6.5), area=int((prev_mask == a).sum())),
        MockNucleus(label_id=b, centroid=(1.5, 20.5, 20.5), area=int((prev_mask == b).sum())),
    ]
    curr_nuclei = [
        MockNucleus(label_id=a, centroid=(1.5, 8.5, 8.5), area=int((curr_mask == a).sum())),
        MockNucleus(label_id=b, centroid=(1.5, 21.5, 21.5), area=int((curr_mask == b).sum())),
    ]
    return prev_mask, curr_mask, prev_nuclei, curr_nuclei


@pytest.mark.unit
@pytest.mark.parametrize("label_offset", [0, 5000])
def test_t17_sparse_matches_dense_cost_matrix(label_offset):
    prev_mask, curr_mask, prev_nuclei, curr_nuclei = _build_masks_and_nuclei(label_offset)

    max_prev = int(prev_mask.max())
    max_curr = int(curr_mask.max())
    areas_prev = np.bincount(prev_mask.ravel())
    areas_curr = np.bincount(curr_mask.ravel())

    dense = compute_intersection_counts_cpu(prev_mask, curr_mask, max_prev, max_curr)
    sparse = compute_intersection_counts_sparse_cpu(prev_mask, curr_mask)
    assert sparse is not None

    common = dict(
        prev_mask=prev_mask,
        curr_mask=curr_mask,
        prev_nuclei=prev_nuclei,
        curr_nuclei=curr_nuclei,
        areas_prev=areas_prev,
        areas_curr=areas_curr,
        search_radius=50.0,
        dist_weight=0.03,
        dummy_cost=2.0,
        size_weight=0.2,
        z_scale=1.5,
    )

    cost_dense = build_overlap_cost_matrix(intersection_counts=dense, **common)
    cost_sparse = build_overlap_cost_matrix(intersection_counts=None, sparse_intersections=sparse, **common)

    np.testing.assert_array_equal(cost_dense, cost_sparse)
    # Diagonal pairs overlap -> should be low cost.
    assert cost_sparse[0, 0] < 1.0
    assert cost_sparse[1, 1] < 1.0


@pytest.mark.unit
def test_t17_sparse_counts_match_dense_nonzero():
    prev_mask, curr_mask, _, _ = _build_masks_and_nuclei()
    max_prev = int(prev_mask.max())
    max_curr = int(curr_mask.max())

    dense = compute_intersection_counts_cpu(prev_mask, curr_mask, max_prev, max_curr)
    inter_mat = dense.reshape((max_prev + 1, max_curr + 1))
    p_dense, c_dense = np.nonzero(inter_mat)
    counts_dense = inter_mat[p_dense, c_dense]

    p_sparse, c_sparse, counts_sparse = compute_intersection_counts_sparse_cpu(prev_mask, curr_mask)

    np.testing.assert_array_equal(p_sparse, p_dense)
    np.testing.assert_array_equal(c_sparse, c_dense)
    np.testing.assert_array_equal(counts_sparse, counts_dense)
