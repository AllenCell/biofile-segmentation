"""The exact-quantile engine must reproduce NumPy bit for bit, on data fed in chunks.

These are fuzz tests against the real ``np.percentile`` / ``np.median`` /
``np.nanpercentile`` / ``np.histogram``: a mismatch in one bit fails. They also
run in the Cellpose 3 environment (NumPy 2.0), whose percentile promotes ``q``
differently: ``python tests/test_utils/test_exact_quantiles.py`` there.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from bfs2.utils import exact_quantiles as eq

QS = [0.0, 0.5, 1.0, 10.0, 25.0, 50.0, 65.0, 90.0, 99.0, 99.5, 99.9, 99.99, 100.0, 37.123456789]


def _same(got, ref) -> bool:
    got, ref = np.asarray(got), np.asarray(ref)
    return got.dtype == ref.dtype and got.shape == ref.shape and got.tobytes() == ref.tobytes()


def _chunks(a: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    cuts = np.sort(rng.integers(0, a.size + 1, size=int(rng.integers(0, 6))))
    return np.split(a, cuts)


def _float_data(rng, n):
    kind = rng.integers(0, 4)
    if kind == 0:
        a = rng.standard_normal(n) * 10 ** rng.uniform(-4, 4)
    elif kind == 1:
        a = rng.gamma(2.0, 0.05, n)  # denoised-output-like: positive, skewed
    elif kind == 2:
        a = rng.integers(0, 50, n) / 7.0  # many ties
    else:
        a = np.concatenate([rng.uniform(0, 1, n - n // 3), np.zeros(n // 3)])  # zero run
    return a.astype(np.float32)


@pytest.mark.unit
def test_count_select_percentile_and_median_match_numpy_for_uint16_held_as_any_dtype():
    """Test that uint16 counts reproduce np.percentile/np.median of the data as uint16, float32 and float64."""
    rng = np.random.default_rng(1)
    for trial in range(300):
        n = int(rng.integers(1, 3000))
        a = rng.integers(0, int(rng.choice([3, 300, 65536])), n).astype(np.uint16)
        sel = eq.CountSelect(np.uint16)
        for chunk in _chunks(a, rng):
            sel.add(chunk)
        assert sel.n == n
        for as_dtype in (np.uint16, np.float32, np.float64):
            held = a.astype(as_dtype)
            for q in QS:
                assert _same(sel.percentile(q, as_dtype=as_dtype), np.percentile(held, q)), (trial, as_dtype, q)
            assert _same(sel.median(as_dtype=as_dtype), np.median(held)), (trial, as_dtype)
        assert sel.min() == int(a.min()) and sel.max() == int(a.max())


@pytest.mark.unit
def test_float_select_percentile_and_median_match_numpy_in_two_passes():
    """Test that two key passes reproduce np.percentile/np.median of float32 data, held as float32 or float64."""
    rng = np.random.default_rng(2)
    for trial in range(300):
        n = int(rng.integers(1, 4000))
        a = _float_data(rng, n)
        chunks = _chunks(a, rng)
        sel = eq.FloatSelect()
        for chunk in chunks:
            sel.add(chunk)
        for as_dtype in (np.float32, np.float64):
            for q in QS:
                sel.want_percentile(q, as_dtype)
        sel.want_median()
        for chunk in chunks:
            sel.refine(chunk)
        sel.end_refine()
        for as_dtype in (np.float32, np.float64):
            held = a.astype(as_dtype)
            for q in QS:
                assert _same(sel.percentile(q, as_dtype=as_dtype), np.percentile(held, q)), (trial, as_dtype, q)
        assert _same(sel.median(), np.median(a)), trial


@pytest.mark.unit
def test_float_select_excludes_nan_like_nanpercentile():
    """Test that NaNs are counted and left out, matching np.nanpercentile of the same values."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, 2000).astype(np.float32)
    a[rng.integers(0, a.size, 77)] = np.nan
    sel = eq.FloatSelect()
    sel.add(a)
    sel.want_percentile(1.0)
    sel.want_percentile(99.0)
    sel.refine(a)
    sel.end_refine()
    assert sel.nan_count == int(np.isnan(a).sum())
    for q in (1.0, 99.0):
        assert _same(sel.percentile(q), np.nanpercentile(a, q))


@pytest.mark.unit
def test_float_select_refuses_a_second_pass_that_saw_other_values():
    """Test that feeding pass 2 different values raises instead of returning a wrong order statistic."""
    a = np.linspace(0, 1, 1000, dtype=np.float32)
    sel = eq.FloatSelect()
    sel.add(a)
    sel.want_median()
    sel.refine(a[:-300])
    with pytest.raises(RuntimeError, match="refine round saw 700 values, pass 1 saw 1000"):
        sel.end_refine()
    with pytest.raises(KeyError, match="not resolved"):
        sel.median()


@pytest.mark.unit
def test_float_select_finite_only_matches_nanpercentile_of_finite_values():
    """Test the np.where(np.isfinite(x), x, np.nan) + nanpercentile idiom (inf excluded too)."""
    rng = np.random.default_rng(6)
    a = rng.uniform(-1, 1, 3000).astype(np.float32)
    a[rng.integers(0, a.size, 40)] = np.inf
    a[rng.integers(0, a.size, 40)] = -np.inf
    a[rng.integers(0, a.size, 40)] = np.nan
    sel = eq.FloatSelect(finite_only=True)
    sel.add(a)
    for q in (1.0, 99.0):
        sel.want_percentile(q)
    sel.refine(a)
    sel.end_refine()
    finite = np.where(np.isfinite(a), a, np.nan)
    for q in (1.0, 99.0):
        assert _same(sel.percentile(q), np.nanpercentile(finite, q))


@pytest.mark.unit
def test_float_select_counts_and_later_rounds_resolve_new_bins_only():
    """Test count_le against numpy and that a second refine round adds bins without recounting."""
    rng = np.random.default_rng(7)
    a = _float_data(rng, 5000)
    sel = eq.FloatSelect()
    sel.add(a)
    sel.want_median()
    sel.refine(a)
    sel.end_refine()
    assert _same(sel.median(), np.median(a))
    probes = np.float32([a.min(), np.median(a), a.max(), np.float32(0.3), a[17]])
    for v in probes:
        sel.want_value(v)
    sel.want([0, a.size - 1])
    assert sel.needs_refine
    sel.refine(a)
    sel.end_refine()
    for v in probes:
        assert sel.count_le(v) == int((a <= v).sum()), v
    assert sel.kth(0) == a.min() and sel.kth(a.size - 1) == a.max()
    assert sel.resolved([0, a.size - 1]) and not sel.needs_refine


@pytest.mark.unit
@pytest.mark.parametrize("q_dtype", [np.float32, np.float64])
def test_array_q_matches_numpy_including_float32_interpolation(q_dtype):
    """Test a vector of percentiles in one call, with q's own dtype deciding the interpolation precision."""
    rng = np.random.default_rng(8)
    for trial in range(200):
        n = int(rng.integers(1, 70000))
        a = rng.integers(0, int(rng.choice([7, 4000, 65536])), n).astype(np.uint16)
        held = a.astype(np.float32)
        qs = np.asarray(rng.choice(QS, size=int(rng.integers(1, 5))), dtype=q_dtype)
        sel = eq.CountSelect(np.uint16)
        sel.add(a)
        assert _same(sel.percentile(qs, as_dtype=np.float32), np.percentile(held, qs)), (trial, qs)
        assert set(eq.percentile_ranks(n, qs, np.float32)) <= set(range(n))


@pytest.mark.unit
def test_float32_keys_preserve_order_and_round_trip():
    """Test that the uint32 keys sort like the floats and convert back exactly."""
    v = np.array([-np.inf, -3.5, -1e-30, -0.0, 0.0, 1e-38, 2.0, np.inf], dtype=np.float32)
    keys = eq.float32_keys(v)
    assert np.all(np.diff(keys.astype(np.int64)) > 0)
    np.testing.assert_array_equal(eq.keys_to_float32(keys).view(np.uint32), v.view(np.uint32))


@pytest.mark.unit
def test_histogram_accumulator_matches_one_np_histogram_call():
    """Test that chunk-summed histograms equal np.histogram over the whole array with its own range."""
    rng = np.random.default_rng(4)
    for trial in range(200):
        n = int(rng.integers(1, 5000))
        a = _float_data(rng, n).astype(np.float64)
        bins = int(rng.choice([1, 7, 1500, 2048]))
        ref_counts, ref_edges = np.histogram(a, bins=bins)
        acc = eq.HistogramAccumulator(bins, a.min(), a.max(), a.dtype)
        for chunk in _chunks(a, rng):
            acc.add(chunk)
        np.testing.assert_array_equal(acc.counts, ref_counts, err_msg=str(trial))
        assert acc.edges.tobytes() == ref_edges.tobytes()


@pytest.mark.unit
def test_weighted_values_statistics_match_numpy_on_the_expanded_array():
    """Test percentile (scalar, array q), median, count_above and histogram of a counted multiset."""
    rng = np.random.default_rng(6)
    for trial in range(300):
        n = int(rng.integers(1, 4000))
        kind = trial % 3
        if kind == 0:
            a = rng.integers(0, int(rng.choice([2, 40, 65536])), n).astype(np.uint16)
        elif kind == 1:
            a = rng.integers(0, 300, n).astype(np.float64) - float(rng.uniform(0, 50))  # stretched-like
        else:
            a = _float_data(rng, n).astype(np.float64)
        values, counts = np.unique(a, return_counts=True)
        shuffled = rng.permutation(values.size)
        wv = eq.WeightedValues.merged(values[shuffled], counts[shuffled])
        assert wv.n == n and wv.values.dtype == a.dtype
        for q in [*QS, 50, 1, 100]:
            assert _same(wv.percentile(q), np.percentile(a, q)), (trial, q)
        q_array = np.linspace(50, 99, 50)
        assert _same(wv.percentile(q_array), np.percentile(a, q_array)), trial
        assert _same(wv.median(), np.median(a)), trial
        t = float(rng.choice(a))
        assert wv.count_above(t) == int((a > t).sum())
        assert wv.count_above(t) / wv.n == float((a > t).mean())
        bins = int(rng.choice([1, 64, 256]))
        for hist_range in (None, (float(np.percentile(a, 1)), float(np.percentile(a, 99.9)) + 1.0)):
            got, got_edges = wv.histogram(bins, hist_range)
            ref, ref_edges = np.histogram(a, bins=bins, range=hist_range)
            np.testing.assert_array_equal(got, ref, err_msg=str(trial))
            assert got_edges.tobytes() == ref_edges.tobytes()
        assert wv.where(wv.values <= t).n == int((a <= t).sum())
    merged = eq.WeightedValues.merged(np.array([3.0, 1.0, 3.0, 2.0, 1.0]), np.array([1, 2, 0, 4, 1]))
    assert merged.values.tolist() == [1.0, 2.0, 3.0] and merged.counts.tolist() == [3, 4, 1]
    with pytest.raises(IndexError):
        merged.kth(8)


@pytest.mark.unit
def test_flat_sample_gathers_the_same_values_in_the_same_order():
    """Test that gathering flat[idx] chunk by chunk returns exactly vol.ravel()[idx]."""
    rng = np.random.default_rng(5)
    vol = rng.standard_normal((7, 13, 11)).astype(np.float32)
    idx = rng.integers(0, vol.size, 500)
    sample = eq.FlatSample(idx)
    for z0, z1 in ((0, 1), (1, 4), (4, 7)):
        sample.add(vol[z0:z1])
    assert sample.complete
    np.testing.assert_array_equal(sample.values, vol.ravel()[idx])


@pytest.mark.unit
def test_module_imports_nothing_but_numpy_and_the_standard_library():
    """Test that the CP3 runner can load this file by path: no bfs2 or third-party imports besides numpy."""
    tree = ast.parse(Path(eq.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "inspect", "collections", "typing", "numpy"}, roots


if __name__ == "__main__":  # the CP3 environment has no pytest
    import inspect
    import sys

    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn()
            print("ok", name)
    print("numpy", np.__version__, "weak_q" if eq._WEAK_Q else "float-dtype q", file=sys.stderr)
