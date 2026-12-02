"""``SparseCost`` and the sparse cost builders give what the dense ``(n_prev, n_curr)`` matrix gave.

Every reader of the link costs indexes them as it indexed the dense float32 matrix, so each test
holds the sparse form to the dense one on random frames: the same values, the same dtypes, and
the same pairs below a threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.tracking.cost_functions import (
    SparseCost,
    add_appearance_cost,
    appearance_cost_matrix,
    appearance_cost_pairs,
    as_float64,
    candidate_pairs,
    column_argmin,
    pairs_below_in_columns,
    rows_below,
    rows_below_by_cost,
)
from bfs2.tracking.nucleus_tracker import Nucleus


def _dense(rng, n_prev, n_curr, density=0.2) -> np.ndarray:
    values = rng.uniform(0.05, 1.6, (n_prev, n_curr)).astype(np.float32)
    return np.where(rng.random((n_prev, n_curr)) < density, values, np.float32(2.0))


@pytest.mark.unit
def test_sparse_cost_indexes_like_the_dense_matrix():
    rng = np.random.default_rng(0)
    for n_prev, n_curr in [(1, 1), (7, 3), (40, 55), (0, 4)]:
        dense = _dense(rng, n_prev, n_curr)
        cost = SparseCost.from_dense(dense, 2.0)
        assert cost.shape == dense.shape and cost.nnz == int(np.count_nonzero(dense != 2.0))
        np.testing.assert_array_equal(cost.toarray(), dense)
        for view, want in ((cost, dense), (as_float64(cost), np.asarray(dense, np.float64))):
            for i in range(n_prev):
                np.testing.assert_array_equal(view[i, :], want[i, :])
                for j in range(n_curr):
                    got = view[i, j]
                    assert got == want[i, j] and type(got) is type(want[i, j])
                    assert view[np.intp(i), np.int32(j)] == want[i, j]
            for j in range(n_curr):
                np.testing.assert_array_equal(view[:, j], want[:, j])
            if n_prev and n_curr:
                rows, cols = rng.integers(0, n_prev, 30), rng.integers(0, n_curr, 30)
                got = view[rows, cols]
                np.testing.assert_array_equal(got, want[rows, cols])
                assert got.dtype == want.dtype
        rows, cols, values = cost.below(1.0)
        want_rows, want_cols = np.nonzero(dense < 1.0)
        np.testing.assert_array_equal(rows, want_rows)
        np.testing.assert_array_equal(cols, want_cols)
        np.testing.assert_array_equal(values, dense[want_rows, want_cols])


@pytest.mark.unit
def test_sparse_cost_refuses_a_pair_given_twice_and_a_threshold_above_its_fill():
    with pytest.raises(ValueError, match="twice"):
        SparseCost((2, 2), [0, 0], [1, 1], [0.1, 0.2], 2.0)
    with pytest.raises(ValueError, match="below"):
        SparseCost((2, 2), [0], [1], [0.1], 2.0).below(3.0)


@pytest.mark.unit
def test_column_readers_match_the_dense_scans():
    rng = np.random.default_rng(1)
    dense = _dense(rng, 30, 25, density=0.3)
    for cost in (dense, SparseCost.from_dense(dense, 2.0)):
        for j in range(25):
            np.testing.assert_array_equal(rows_below(cost, j, 0.8), np.nonzero(dense[:, j] < 0.8)[0])
        cols = rng.permutation(25)[:9]
        got = pairs_below_in_columns(cost, cols, 0.8)
        want = np.nonzero(dense[:, cols] < 0.8)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.unit
def test_candidate_pairs_hold_every_pair_closer_than_the_radius():
    rng = np.random.default_rng(2)
    for _ in range(20):
        prev = rng.uniform(0, 60, (int(rng.integers(0, 50)), 3)).astype(np.float32)
        curr = rng.uniform(0, 60, (int(rng.integers(0, 50)), 3)).astype(np.float32)
        radius = float(rng.uniform(1, 20))
        i, j = candidate_pairs(prev, curr, radius)
        found = set(zip(i.tolist(), j.tolist(), strict=True))
        dist = np.sqrt(((prev[:, None, :] - curr[None, :, :]) ** 2).sum(axis=2))
        assert set(zip(*[a.tolist() for a in np.nonzero(dist < radius)], strict=True)) <= found
        assert np.all(np.lexsort((j, i)) == np.arange(i.size))  # row-major
    assert candidate_pairs(prev, curr, 0.0)[0].size == 0


def _intensity_nuclei(rng, n, t):
    out = []
    for k in range(n):
        nucleus = Nucleus(k + 1, None, t, (0.0, float(k), 0.0), 100)
        nucleus.intensity_mean, nucleus.intensity_std = float(rng.uniform(50, 150)), float(rng.uniform(5, 30))
        out.append(nucleus)
    return out


@pytest.mark.unit
def test_appearance_pairs_equal_the_dense_term_and_add_the_same_costs():
    rng = np.random.default_rng(3)
    prev, curr = _intensity_nuclei(rng, 12, 0), _intensity_nuclei(rng, 15, 1)
    pairs = appearance_cost_pairs(prev, curr, 0.03)
    dense_term = appearance_cost_matrix(prev, curr, 0.03)
    rows, cols = rng.integers(0, 12, 40), rng.integers(0, 15, 40)
    np.testing.assert_array_equal(pairs(rows, cols), dense_term[rows, cols])
    assert appearance_cost_pairs(prev, curr, 0.0) is None

    dense = _dense(rng, 12, 15, density=0.4)
    sparse = SparseCost.from_dense(dense, 2.0)
    want = add_appearance_cost(dense.copy(), dense_term, 2.0)
    np.testing.assert_array_equal(add_appearance_cost(sparse, pairs, 2.0).toarray(), want)
    np.testing.assert_array_equal(add_appearance_cost(sparse, dense_term, 2.0).toarray(), want)
    np.testing.assert_array_equal(sparse.toarray(), dense)  # the input is left as it was


@pytest.mark.unit
def test_column_argmin_and_cheapest_rows_match_the_dense_column_on_ties():
    """Costs from a few values, some equal to the fill and some above it: every tie is exercised."""
    rng = np.random.default_rng(5)
    for trial in range(300):
        n_prev, n_curr = int(rng.integers(1, 12)), int(rng.integers(1, 12))
        choices = np.array([0.3, 0.5, 2.0, 2.5], dtype=np.float32)
        dense = np.where(
            rng.random((n_prev, n_curr)) < [0.2, 0.5, 0.9][trial % 3],
            rng.choice(choices, (n_prev, n_curr)),
            np.float32(2.0),
        )
        sparse = SparseCost.from_dense(dense, 2.0)
        sparse_all = SparseCost(dense.shape, *np.indices(dense.shape).reshape(2, -1), dense.ravel(), 2.0)
        for j in range(n_curr):
            want = int(np.argmin(dense[:, j]))
            assert column_argmin(sparse, j) == want and column_argmin(sparse_all, j) == want
            assert column_argmin(dense, j) == want
            order = np.argsort(dense[:, j], kind="stable")
            np.testing.assert_array_equal(rows_below_by_cost(sparse, j, 0.7), order[dense[order, j] < 0.7])
            np.testing.assert_array_equal(rows_below_by_cost(dense, j, 0.7), order[dense[order, j] < 0.7])


@pytest.mark.unit
def test_division_context_alternative_cost_matches_the_dense_column():
    from bfs2.tracking.learned_scorer import DivisionContext

    rng = np.random.default_rng(6)
    for _ in range(40):
        n_prev, n_curr = int(rng.integers(2, 10)), int(rng.integers(1, 10))
        dense = _dense(rng, n_prev, n_curr, density=float(rng.choice([0.1, 0.5, 1.0])))
        prev = [Nucleus(k + 1, None, 0, (0.0, float(k), 0.0), 100) for k in range(n_prev)]
        curr = [Nucleus(k + 1, None, 1, (0.0, float(k), 0.0), 100) for k in range(n_curr)]
        contexts = [
            DivisionContext(prev, curr, cost, {}, {}, 1.0) for cost in (dense, SparseCost.from_dense(dense, 2.0))
        ]
        for a in prev:
            for b in curr:
                assert contexts[1]._alt_cost(a, b) == contexts[0]._alt_cost(a, b)
                assert contexts[1]._cost(a, b) == contexts[0]._cost(a, b)


def _neighbour_features_by_full_scan(ctx, parent, d1, d2):
    """The division features that read the whole frame, as DivisionContext.features computed them."""
    from bfs2.tracking.learned_scorer import FLOW_NEIGHBOURS
    from bfs2.tracking.plausibility_gates import equivalent_radius

    radius = max(equivalent_radius(parent.area, parent.planar, max(ctx.z, 1e-12)), 1e-6)
    p, c1, c2 = ctx._xyz(parent), ctx._xyz(d1), ctx._xyz(d2)
    mid = 0.5 * (c1 + c2)
    flow = np.zeros(3)
    if len(ctx.link_rows):
        d = np.linalg.norm(ctx.prev_xyz[ctx.link_rows] - p, axis=1)
        own = ctx.rows.get(id(parent))
        order = [k for k in np.argsort(d) if ctx.link_rows[k] != own][:FLOW_NEIGHBOURS]
        if order:
            flow = np.median(ctx.link_step[order], axis=0)
    dist_prev = np.linalg.norm(ctx.prev_xyz - p, axis=1) / radius
    dist_prev = dist_prev[dist_prev > 1e-9]
    dist_curr = np.linalg.norm(ctx.curr_xyz - mid, axis=1) / radius
    return {
        "flow": float(np.linalg.norm(flow)) / radius,
        "flow_residual": float(np.linalg.norm(mid - (p + flow))) / radius,
        "density_prev": float(np.count_nonzero(dist_prev < 3.0)),
        "nn_prev": float(dist_prev.min()) if len(dist_prev) else float("nan"),
        "density_curr": float(np.count_nonzero(dist_curr < 3.0)),
    }


@pytest.mark.unit
@pytest.mark.parametrize("grid", [False, True])
def test_division_features_read_the_same_neighbours_as_the_full_scan(grid):
    """On an integer grid distances tie exactly, including at the flow's cut-off."""
    from bfs2.tracking.learned_scorer import DIVISION_FEATURES, DivisionContext

    rng = np.random.default_rng(7 + grid)
    for _ in range(25):
        n_prev, n_curr = int(rng.integers(1, 90)), int(rng.integers(2, 90))

        def points(n):
            return rng.integers(0, 12, (n, 3)).astype(float) if grid else rng.uniform(0, 60, (n, 3))

        prev = [Nucleus(k + 1, None, 0, tuple(c), int(rng.integers(20, 400))) for k, c in enumerate(points(n_prev))]
        curr = [Nucleus(k + 1, None, 1, tuple(c), int(rng.integers(20, 400))) for k, c in enumerate(points(n_curr))]
        if rng.random() < 0.3:  # nuclei on top of the parent: the nearest-neighbour scan skips them
            prev[1:4] = [Nucleus(90 + k, None, 0, prev[0].centroid, 50) for k in range(len(prev[1:4]))]
        links = {int(i): int(j) for i, j in zip(rng.permutation(n_prev), rng.permutation(n_curr), strict=False)}
        links = {i: j for i, j in links.items() if rng.random() < 0.8}
        ctx = DivisionContext(prev, curr, None, links, {}, float(rng.choice([1.0, 2.5])))
        for _ in range(10):
            parent = prev[int(rng.integers(n_prev))]
            a, b = rng.choice(n_curr, 2, replace=False)
            got = dict(zip(DIVISION_FEATURES, ctx.features(parent, curr[a], curr[b], False), strict=True))
            want = _neighbour_features_by_full_scan(ctx, parent, curr[a], curr[b])
            for name, value in want.items():
                assert got[name] == value or (np.isnan(value) and np.isnan(got[name])), name
