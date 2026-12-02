"""Streaming statistics must equal the in-memory numpy / scikit-learn numbers bit for bit.

Each test builds the whole array, computes the reference the way classification
does today (one call on all rows), then streams the same rows in uneven blocks
through ``exact_stats`` and compares the bytes, not a tolerance.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from bfs2.classification import exact_stats as es

pytestmark = pytest.mark.unit


def _bits_equal(a, b) -> bool:
    a = np.ascontiguousarray(np.atleast_1d(a))
    b = np.ascontiguousarray(np.atleast_1d(b))
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return np.array_equal(a.view(np.uint8), b.view(np.uint8))


def _blocks(X: np.ndarray, rng: np.random.Generator):
    """Uneven row blocks of X, the same split on every call."""
    cuts = np.sort(rng.integers(0, len(X) + 1, size=int(rng.integers(0, 8))))
    edges = [0, *cuts.tolist(), len(X)]

    def gen():
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            yield X[start:stop]

    return gen


def _random_matrix(rng: np.random.Generator, n: int, c: int) -> np.ndarray:
    X = rng.standard_normal((n, c)) * 10.0 ** rng.uniform(-3, 3, c)
    if rng.random() < 0.6:
        X[rng.random((n, c)) < rng.uniform(0, 0.3)] = np.nan
    if rng.random() < 0.3:
        X[:, 0] = np.round(X[:, 0])  # heavy duplicates, signed zeros
    if c > 1 and rng.random() < 0.2:
        X[:, 1] = np.nan  # an all-NaN feature
    if rng.random() < 0.2:
        X[:, -1] = 3.0  # a constant feature
    if rng.random() < 0.4:
        X = X.astype(np.float32)
    return np.asfortranarray(X)


SIZES = [1, 2, 3, 7, 129, 599, 600, 601, 1000, 8191, 8192, 8193, 20000, 70001]


@pytest.mark.parametrize("n", [0, 1, 7, 8, 127, 128, 129, 1000, 8192, 8193, 123457])
@pytest.mark.parametrize("max_rows", [128, 1000, 50000])
def test_pairwise_ops_fold_to_numpys_sum(n, max_rows):
    rng = np.random.default_rng(n + max_rows)
    column = rng.standard_normal(n) * 10.0 ** rng.uniform(-8, 8, n)
    sizes = list(es.pairwise_leaves(n, max_rows))
    assert sum(sizes) == n and all(s <= max_rows for s in sizes)
    total = es._ColumnSum(n, 1, False, max_rows)
    start, deepest = 0, 0
    for size in sizes:
        total.add(np.atleast_1d(np.sum(column[start : start + size])))
        start += size
        deepest = max(deepest, len(total._stack))
    assert _bits_equal(0.0 + total.total(), np.atleast_1d(np.sum(column)))
    assert deepest <= 2 + int(np.log2(max(1, n // max_rows) + 1)) * 2, "partial sums must not pile up"


def test_pairwise_ops_reject_blocks_smaller_than_numpys_leaf():
    with pytest.raises(ValueError, match="at least 128"):
        next(es.pairwise_ops(1000, 64))


def test_column_sum_refuses_an_incomplete_or_overfull_tree():
    total = es._ColumnSum(1000, 1, False, 128)
    total.add(np.zeros(1))
    with pytest.raises(ValueError, match="not complete"):
        total.total()
    single = es._ColumnSum(10, 1, False, 128)
    single.add(np.zeros(1))
    with pytest.raises(ValueError, match="More segment sums"):
        single.add(np.zeros(1))


@pytest.mark.parametrize("seed", range(4))
def test_fit_standard_scaler_matches_sklearn_bitwise(seed):
    rng = np.random.default_rng(seed)
    for n in SIZES:
        X = _random_matrix(rng, n, int(rng.integers(1, 5)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = StandardScaler().fit(X)
            got = es.fit_standard_scaler(_blocks(X, rng), n, X.shape[1], max_rows=int(rng.choice([128, 300, 5000])))
        assert list(vars(got)) == list(vars(ref))
        for name in ("mean_", "var_", "scale_", "n_samples_seen_"):
            assert _bits_equal(getattr(got, name), getattr(ref, name)), (name, n, X.dtype)
        assert type(got.n_samples_seen_) is type(ref.n_samples_seen_)
        assert got.n_features_in_ == ref.n_features_in_


@pytest.mark.parametrize("seed", range(4))
def test_fit_robust_scaler_matches_sklearn_bitwise(seed):
    rng = np.random.default_rng(100 + seed)
    for n in SIZES:
        X = _random_matrix(rng, n, int(rng.integers(1, 5)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = RobustScaler().fit(X)
            got = es.fit_robust_scaler(_blocks(X, rng), n, X.shape[1])
        assert list(vars(got)) == list(vars(ref))
        assert _bits_equal(got.center_, ref.center_), (n, X.dtype)
        assert _bits_equal(got.scale_, ref.scale_), (n, X.dtype)


@pytest.mark.parametrize("seed", range(3))
def test_fit_minmax_scaler_transforms_identically(seed):
    """data_min_/data_max_ can differ only in the sign of a zero; nothing the scaler outputs does."""
    rng = np.random.default_rng(200 + seed)
    for n in SIZES:
        X = _random_matrix(rng, n, int(rng.integers(1, 5)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = MinMaxScaler().fit(X)
            got = es.fit_minmax_scaler(_blocks(X, rng), n, X.shape[1])
            assert _bits_equal(got.transform(X), ref.transform(X))
        assert list(vars(got)) == list(vars(ref))
        for name in ("scale_", "min_", "data_range_"):
            assert _bits_equal(getattr(got, name), getattr(ref, name)), (name, n)
        np.testing.assert_array_equal(got.data_min_, ref.data_min_)
        np.testing.assert_array_equal(got.data_max_, ref.data_max_)
        assert got.n_samples_seen_ == ref.n_samples_seen_ == n


@pytest.mark.parametrize("fit", [es.fit_standard_scaler, es.fit_robust_scaler, es.fit_minmax_scaler])
def test_streaming_fits_raise_sklearns_errors(fit):
    """An infinity or an empty table fails the way scikit-learn's own fit fails."""
    X = np.ones((10, 2))
    X[4, 1] = np.inf
    with pytest.raises(ValueError, match="Input X contains infinity"):
        fit(lambda: iter([X[:5], X[5:]]), 10, 2)
    with pytest.raises(ValueError, match="0 sample"):
        fit(lambda: iter([]), 0, 2)


def _grouped(groups: np.ndarray, values: np.ndarray, rng: np.random.Generator):
    cuts = np.sort(rng.integers(0, len(values) + 1, size=5))
    edges = [0, *cuts.tolist(), len(values)]

    def gen():
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            yield groups[start:stop], values[start:stop]

    return gen


@pytest.mark.parametrize("collect_max,collect_budget", [(0, 1 << 25), (4, 1 << 25), (1 << 16, 1 << 25), (1 << 16, 100)])
@pytest.mark.parametrize("key_bits", [32, 64])
def test_order_statistics_finds_exact_ranks(monkeypatch, collect_max, collect_budget, key_bits):
    """Histogram-only, mixed, collect-early and budget-limited selection all land on np.sort's element."""
    monkeypatch.setattr(es, "_COLLECT_MAX", collect_max)
    monkeypatch.setattr(es, "_COLLECT_BUDGET", collect_budget)
    rng = np.random.default_rng(key_bits + collect_max + collect_budget)
    n, c, g = 5000, 3, 4
    values = rng.standard_normal((n, c)) * 1e3
    values[:, 1] = np.round(values[:, 1] / 300)  # few distinct values, many ties
    values[rng.random((n, c)) < 0.1] = np.nan
    values[7, 0], values[9, 0] = np.inf, -np.inf
    if key_bits == 32:
        values = values.astype(np.float32).astype(np.float64)
    groups = rng.integers(-1, g, n)

    def ranks(counts):
        out = np.full((g, c, 3), -1, dtype=np.int64)
        for gi in range(g):
            for ci in range(c):
                if counts[gi, ci]:
                    out[gi, ci] = [0, counts[gi, ci] // 3, counts[gi, ci] - 1]
        return out

    counts, found = es.order_statistics(_grouped(groups, values, rng), g, c, ranks, key_bits=key_bits)
    for gi in range(g):
        for ci in range(c):
            cell = np.sort(values[groups == gi, ci])
            cell = cell[~np.isnan(cell)]
            assert counts[gi, ci] == cell.size
            expected = cell[[0, cell.size // 3, cell.size - 1]]
            np.testing.assert_array_equal(found[gi, ci], expected)


def test_order_statistics_rejects_rank_outside_cell():
    with pytest.raises(ValueError, match="only 3 non-NaN"):
        es.order_statistics(
            lambda: iter([(np.zeros(3, dtype=np.int64), np.ones((3, 1)))]), 1, 1, lambda counts: np.full((1, 1, 1), 5)
        )


@pytest.mark.parametrize("seed", range(5))
def test_exact_medians_match_numpy_median_bitwise(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(1, 3000))
    values = rng.standard_normal((n, 3)) * 10.0 ** rng.uniform(-200, 200, 3)
    values[:, 2] = rng.choice([-0.0, 0.0, 1.5, -2.0], n)  # signed zeros at the middle
    values[rng.random((n, 3)) < 0.2] = np.nan
    groups = rng.integers(0, 3, n)
    counts, medians = es.exact_medians(_grouped(groups, values, rng), 3, 3)
    for gi in range(3):
        for ci in range(3):
            cell = values[groups == gi, ci]
            cell = cell[~np.isnan(cell)]
            expected = np.median(cell) if cell.size else np.float64(np.nan)
            assert _bits_equal(medians[gi, ci], expected), (gi, ci, medians[gi, ci], expected)
