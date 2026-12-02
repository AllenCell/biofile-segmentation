"""Aggregated histogram/box/violin (bfs2.analytics.dist_agg) against the raw-row path.

Every statistic is checked for EXACT equality against what plotly.js computes
from the raw rows. Those reference computations are re-implemented here from
plotly.js 4.1 (``Lib.interp``, ``Lib.findBin``, ``Axes.autoBin``), and the
plotly.js-only numbers (bin specs, ``Lib.increment``, box statistics) are
pinned from running that bundle in Chrome.
"""

from __future__ import annotations

import itertools
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import dist_agg as da
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.analytics.track_plots import ChartSpec, _ordered_groups, build_figure

FEATURE = "gpu_volume_um3_C1_nuclei_Crop"

# ---------------------------------------------------------------- references


def ref_box(values):
    """plotly.js box statistics over raw values (Lib.interp + Lib.findBin)."""
    v = sorted(x for x in values if math.isfinite(x))
    n = len(v)

    def interp(p):
        h = p * n - 0.5
        if h < 0:
            return v[0]
        if h > n - 1:
            return v[-1]
        frac = math.fmod(h, 1.0)
        return frac * v[math.ceil(h)] + (1 - frac) * v[math.floor(h)]

    def find_bin(val, linelow):
        bin_size = (v[-1] - v[0]) / (n - 1) if n > 1 else 1
        val += bin_size * 1e-9 * (-1 if linelow else 1)
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if (v[mid] < val) if linelow else (v[mid] <= val):
                lo = mid + 1
            else:
                hi = mid
        return lo - 1

    q1, med, q3 = interp(0.25), interp(0.5), interp(0.75)
    lf = min(q1, v[min(find_bin(2.5 * q1 - 1.5 * q3, True) + 1, n - 1)])
    uf = max(q3, v[max(find_bin(2.5 * q3 - 1.5 * q1, False), 0)])
    return {"q1": q1, "median": med, "q3": q3, "lf": lf, "uf": uf, "outliers": [x for x in v if x < lf or x > uf]}


def ref_histogram(values, nbins):
    """plotly.js auto bins + per-bin counts over raw values, with plain Python loops."""
    v = [x for x in values if math.isfinite(x)]
    lo, hi = min(v), max(v)
    dtick, start = da._autobin_start(lo, hi, nbins)
    n_int = sum(1 for x in v if x % 1 == 0)
    n_edge = sum(1 for x in v if da._near_edge(x, start, dtick))
    n_mid = sum(1 for x in v if da._near_edge(x + dtick / 2, start, dtick))
    start = da._shift_bin_start(start, dtick, lo, hi, n=len(v), n_int=n_int, n_edge=n_edge, n_mid=n_mid)
    bins = da._histogram_bins(start, dtick, hi)
    return bins, bin_counts(v, bins)


def bin_counts(values, bins):
    counts: dict[int, int] = {}
    for x in values:
        e = math.floor((x - bins.start) / bins.size + 1e-9)
        if 0 <= e < bins.n_bins:
            counts[e] = counts.get(e, 0) + 1
    return counts


def trace_bin_counts(trace, bins):
    """Counts a histfunc='sum' trace produces in the shared bins."""
    counts: dict[int, int] = {}
    for x, w in zip(trace.x, trace.y, strict=True):
        e = math.floor((x - bins.start) / bins.size + 1e-9)
        counts[e] = counts.get(e, 0) + int(w)
    return {e: c for e, c in counts.items() if c}


# ------------------------------------------------------------------ fixtures


def _make_project(root: Path) -> Path:
    """Features + LUT + predictions with every grouping edge case.

    Classes: A (20,000 log-normal values, > BOX_OUTLIER_CAP outliers), B (1,500,
    raw-sized violin), C (40), D (3,000 identical values), E (one row), and rows
    with no prediction (NULL class). Scene S1 holds extra rows the scene filter
    must drop. One value per class is NULL (the feature filter drops it).
    """
    rng = np.random.default_rng(42)
    sizes = {"A": 20_000, "B": 1_500, "C": 40, "D": 3_000, "E": 1, None: 700}
    cls, vol = [], []
    for name, size in sizes.items():
        cls += [name] * size
        if name == "D":
            vol += [250.0] * size
        else:
            vol += list(np.round(rng.lognormal(6.5, 0.6 if name != "A" else 0.9, size), 3))
    order = rng.permutation(len(cls))
    cls = [cls[i] for i in order]
    vol = [float(vol[i]) for i in order]
    n = len(cls)
    scene = ["S0"] * n
    extra = 300
    cls += ["A"] * extra
    vol += [9_999.0] * extra
    scene += ["S1"] * extra
    total = n + extra
    object_id = np.arange(1, total + 1)
    timepoint = np.arange(total) % 25
    feats = pd.DataFrame(
        {
            "scene_id": scene,
            "timepoint": timepoint,
            "object_id": object_id,
            FEATURE: vol,
            "int_feat": (np.arange(total) % 11).astype(float),
            "tenths": np.round((np.arange(total) % 37) * 0.1, 1),
        }
    )
    # One NULL feature value in each of a few classes.
    for c in ("A", "B", "C"):
        feats.loc[cls.index(c), FEATURE] = None
    (root / "features").mkdir(parents=True)
    feats.to_parquet(root / "features" / "features.parquet")
    tracked = root / "tracked" / "Position_S0"
    tracked.mkdir(parents=True)
    keep = object_id % 7 != 0  # some objects untracked (NULL track_id)
    pd.DataFrame(
        {
            "scene_id": [f"Position_{s}" for s in np.asarray(scene)[keep]],
            "timepoint": timepoint[keep],
            "object_id": object_id[keep],
            "track_id": object_id[keep] // 25 + 1,
            "parent_id": -1,
        }
    ).to_csv(tracked / "object_id_to_track_id.csv", index=False)
    preds = root / "classifier_predictions" / "run1"
    preds.mkdir(parents=True)
    has = [c is not None for c in cls]
    pd.DataFrame(
        {
            "scene_id": np.asarray(scene)[has],
            "timepoint": timepoint[has],
            "object_id": object_id[has],
            "predicted_class": [c for c in cls if c is not None],
            "confidence": 0.9,
        }
    ).to_csv(preds / "predictions.csv", index=False)
    return root


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = _make_project(tmp_path_factory.mktemp("dist_agg_project"))
    st = TrackDataStore(discover_sources(root))
    yield st
    st.close()


def _raw(store, feature=FEATURE, spec=None):
    return store.get_feature_distribution(feature, scene="S0", spec=spec)


def _plotted(raw, color, feature=FEATURE):
    """Raw rows grouped the way the chart builders group them: natural order, the NULL group last."""
    if color is None:
        return {None: raw[feature].tolist()}
    keys = _ordered_groups(k for k in pd.unique(raw[color]) if not pd.isna(k))
    groups = {k: raw.loc[raw[color] == k, feature].tolist() for k in keys}
    if raw[color].isna().any():
        groups[None] = raw.loc[raw[color].isna(), feature].tolist()
    return groups


# --------------------------------------------------- plotly.js number ports


@pytest.mark.unit
@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.1, "0.1"),
        (0.30000000000000004, "0.30000000000000004"),
        (1e21, "1e+21"),
        (1e-7, "1e-7"),
        (0.000001, "0.000001"),
        (123456789012345680000.0, "123456789012345680000"),
        (-2.5, "-2.5"),
        (100.0, "100"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (0.0, "0"),
        (float("nan"), "NaN"),
        (float("-inf"), "-Infinity"),
    ],
)
def test_js_number_str_matches_javascript_string(x, expected):
    assert da._js_number_str(x) == expected


@pytest.mark.unit
def test_js_to_precision_value_rounds_half_up_and_refuses_exponent_plus():
    assert da._js_to_precision_value(0.30000000000000004, 12) == 0.3
    assert da._js_to_precision_value(2.5, 1) == 3.0  # JS rounds half away from zero
    assert da._js_to_precision_value(-2.5, 1) == -3.0
    assert da._js_to_precision_value(9.9999999999999, 12) == 10.0
    assert da._js_to_precision_value(1.23456789012345e-8, 12) == 1.23456789012e-8
    assert da._js_to_precision_value(1234567890123.5, 12) is None  # "1.23456789012e+12"
    assert da._js_to_precision_value(0.0, 12) == 0.0


@pytest.mark.unit
def test_plotly_increment_matches_plotly_js():
    # Values from plotly.js 4.1's Lib.increment run in Chrome.
    cases = [
        ((0.1, 0.2), 0.3),
        ((0.7, 0.1), 0.8),
        ((0.30000000000000004, -0.1), 0.20000000000000004),
        ((1e-07, 2e-07), 3e-07),
        ((12345.6789, 0.1), 12345.7789),
        ((-0.25, 0.05), -0.2),
        ((3, -2), 1),
        ((5.0, 0.0), 5.0),
    ]
    for (x, delta), want in cases:
        assert da._plotly_increment(x, delta) == want, (x, delta)


@pytest.mark.unit
def test_auto_dtick_picks_the_next_1_2_5_step():
    assert da._auto_dtick(3.33) == 5
    assert da._auto_dtick(1.0) == 2  # strictly above the ratio
    assert da._auto_dtick(2.0) == 5
    assert da._auto_dtick(99.78) == 100
    assert da._auto_dtick(1000.0) == 1000  # log(1000)/LN10 floors to 2 in JS too
    assert da._auto_dtick(0.0333) == 0.05
    assert da._auto_dtick(0.0) == 1.0  # zero span -> plotly.js falls back to 1


# (values, nbins) -> plotly.js xbins (start, end, size), from Chrome.
_PLOTLY_BINS = [
    ([float(i) for i in range(11)], 30, (-0.25, 10.25, 0.5)),
    ([float(i) for i in range(11)], 5, (-0.5, 14.5, 5)),
    ([0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.7, 1.1], 30, (0.07500000000000001, 1.125, 0.05)),
    ([0.1, 0.2, 0.30000000000000004, 0.4, 0.5, 0.7, 1.1], 5, (0, 1.5, 0.5)),
    ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.5], 30, (-0.2, 5.2, 0.2)),
    ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.5], 5, (-2, 6, 2)),
    ([7.25], 30, (7, 8, 1)),
    ([3.0], 30, (2.5, 3.5, 1)),
    ([3.048, 150.2, 999.9, 2993.486], 30, (0, 3000, 100)),
    ([3.048, 150.2, 999.9, 2993.486], 5, (-500, 3500, 1000)),
    ([-12.5, -3.1, 0.02, 4.4], 30, (-13, 5, 1)),
    ([-12.5, -3.1, 0.02, 4.4], 5, (-15, 5, 5)),
    ([1e-7, 2.5e-7, 9.9e-7], 30, (7.5e-08, 1.025e-06, 5e-08)),
    ([1e-7, 2.5e-7, 9.9e-7], 5, (0, 1e-06, 2e-07)),
]


@pytest.mark.unit
@pytest.mark.parametrize(("values", "nbins", "expected"), _PLOTLY_BINS)
def test_autobin_port_reproduces_plotly_js_bins(values, nbins, expected):
    bins, counts = ref_histogram(values, nbins)
    assert (bins.start, bins.end, bins.size) == expected
    assert sum(counts.values()) == len(values)


@pytest.mark.unit
def test_autobin_start_and_shift_on_integer_and_edge_data():
    dtick, start = da._autobin_start(0.0, 10.0, 30)
    assert (dtick, start) == (0.5, -0.5)
    # All integers with dtick < 1: bins centred on the integers.
    assert da._shift_bin_start(start, dtick, 0.0, 10.0, n=11, n_int=11, n_edge=0, n_mid=0) == -0.25
    # All integers with dtick >= 1: half a unit down, then back up past the minimum.
    assert da._shift_bin_start(0.0, 5.0, 0.0, 10.0, n=11, n_int=11, n_edge=0, n_mid=0) == -0.5
    # Mostly on edges, nothing mid-bin: shift half a bin.
    assert da._shift_bin_start(0.0, 0.2, 0.0, 5.0, n=7, n_int=6, n_edge=7, n_mid=0) == -0.1
    # No pile-up at the edges: unchanged.
    assert da._shift_bin_start(0.0, 0.2, 0.05, 5.0, n=7, n_int=0, n_edge=0, n_mid=7) == 0.0
    assert da._near_edge(0.2, 0.0, 0.2) and not da._near_edge(0.1, 0.0, 0.2)


@pytest.mark.unit
def test_histogram_bins_counts_the_bins_plotly_generates():
    bins = da._histogram_bins(0.0, 100.0, 2993.486)
    assert (bins.start, bins.end, bins.size, bins.n_bins) == (0.0, 3000.0, 100.0, 30)
    assert da._histogram_bins(7.0, 1.0, 7.25).n_bins == 1
    # A step too small to move a huge start ends the loop, as in plotly.js.
    assert da._histogram_bins(1e16, 1.0, 1e16 + 4).n_bins == 1


# ------------------------------------------------------- box/violin helpers


@pytest.mark.unit
def test_quartiles_and_fences_match_plotly_js():
    # plotly.js on [1, 2, 3, 4, 50]: q1 1.75, median 3, q3 15.5, fences 1 / 15.5, one outlier.
    vals = [1.0, 2.0, 3.0, 4.0, 50.0]
    value_at = dict(enumerate(vals))
    assert da._quartile_ranks(5) == [0, 1, 2, 3, 4]
    assert da._quartiles(5, value_at) == (1.75, 3.0, 15.5)
    lo, hi = da._fence_bounds(1.75, 15.5, 1.0, 50.0, 5)
    assert lo < 2.5 * 1.75 - 1.5 * 15.5 and hi > 2.5 * 15.5 - 1.5 * 1.75
    assert ref_box(vals)["lf"] == 1.0 and ref_box(vals)["uf"] == 15.5


@pytest.mark.unit
def test_hazen_index_clamps_and_interp_blends_like_plotly():
    assert da._hazen_index(1, 0.25) == (0, 0, 0.0)
    assert da._hazen_index(4, 0.25) == (0, 1, 0.5)
    assert da._hazen_index(4, 0.99) == (3, 3, 0.0)
    assert da._interp(2.0, 4.0, 0.25) == 2.5
    vals = np.sort(np.random.default_rng(3).normal(size=999))
    q = da._quartiles(999, dict(enumerate(vals.tolist())))
    assert np.allclose(q, np.quantile(vals, [0.25, 0.5, 0.75], method="hazen"), rtol=0, atol=1e-12)


@pytest.mark.unit
def test_violin_bandwidth_is_plotly_js_silverman_rule():
    # plotly.js on [1, 2, 4, 50]: q1 1.5, q3 27 -> bandwidth 15.170929585000014.
    vals = [1.0, 2.0, 4.0, 50.0]
    assert da._violin_bandwidth(4, statistics.stdev(vals), 27 - 1.5, 49.0) == pytest.approx(
        15.170929585000014, rel=1e-15
    )
    assert da._violin_bandwidth(10, 0.0, 0.0, 0.0) == 0.0
    assert da._violin_bandwidth(10, 0.0, 0.0, 5.0) == 0.05  # floored at span / 100


@pytest.mark.unit
def test_outlier_ranks_keeps_all_or_an_even_subset_with_the_extremes():
    assert da._outlier_ranks(100, 2, 3, 10) == [0, 1, 97, 98, 99]
    ranks = da._outlier_ranks(10_000, 3_000, 2_000, 1_000)
    assert len(ranks) == 1_000 and ranks[0] == 0 and ranks[-1] == 9_999
    assert ranks == sorted(set(ranks))
    assert all(r < 3_000 or r >= 8_000 for r in ranks)
    assert da._outlier_ranks(10, 5, 5, 1) == [0]


@pytest.mark.unit
def test_violin_sample_reproduces_plotly_statistics_exactly():
    vals = sorted(np.round(np.random.default_rng(11).lognormal(5, 0.8, 50_001), 3).tolist())
    n = len(vals)
    full = ref_box(vals)
    ranks = da._violin_sample_ranks(n)
    sample = da._violin_sample(
        ranks,
        dict(enumerate(vals)),
        q1=full["q1"],
        median=full["median"],
        q3=full["q3"],
        lowerfence=full["lf"],
        upperfence=full["uf"],
        n_low=sum(1 for v in vals if v < full["lf"]),
        n_high=sum(1 for v in vals if v > full["uf"]),
        n=n,
    )
    assert len(sample) == da.VIOLIN_SAMPLE_SIZE and sample == sorted(sample)
    got = ref_box(sample)
    for key in ("q1", "median", "q3", "lf", "uf"):
        assert got[key] == full[key], key
    assert sample[0] == vals[0] and sample[-1] == vals[-1]
    assert set(got["outliers"]) <= set(full["outliers"])


@pytest.mark.unit
def test_null_to_none_maps_nan_and_none():
    assert da._null_to_none(None) is None
    assert da._null_to_none(float("nan")) is None
    assert da._null_to_none("A") == "A" and da._null_to_none(3) == 3


@pytest.mark.unit
def test_base_sql_selects_the_raw_rows():
    sql = da._base_sql("vol", '"grp"', '"grp"', "scene_key = ?")
    assert 'CAST("vol" AS DOUBLE) AS __v' in sql and '"vol" IS NOT NULL' in sql and sql.endswith("AND scene_key = ?")
    assert da._base_sql("vol", "g", "k", "").endswith('"vol" IS NOT NULL')


@pytest.mark.unit
def test_group_key_sql_keys_nan_as_null_only_for_floating_columns():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT 'a' AS s, 1.5::DOUBLE AS d, 3::BIGINT AS i, 'nan'::DOUBLE AS n, 'nan' AS ns"
    )
    assert da._group_key_sql(con, None) == ("CAST(NULL AS VARCHAR)", "CAST(NULL AS VARCHAR)")
    assert da._group_key_sql(con, "s") == ('"s"', '"s"')
    assert da._group_key_sql(con, "i")[1] == 'CAST("i" AS VARCHAR)'
    for col, want in (("d", "1.5"), ("n", None), ("ns", "nan"), ("i", "3")):
        _, key = da._group_key_sql(con, col)
        assert con.execute(f"SELECT {key} FROM merged").fetchone()[0] == want, col


@pytest.mark.unit
def test_query_groups_counts_and_merges_nan_and_null_color_values():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT * FROM (VALUES (1.0, 'b', 1.5, 1), (2.0, 'a', NULL, 1), "
        "('nan'::DOUBLE, 'b', 'nan'::DOUBLE, 2), (3.0, NULL, 1.5, NULL), (4.0, 'a', NULL, 3)) t(v, c, d, track_id)"
    )
    groups, n_rows, n_tracks = da._query_groups(con, "v", '"c"', '"c"', "", [])
    by = {g["__g"]: g for g in groups}
    assert set(by) == {"a", "b", None}
    counts = [(by[k]["n_rows"], by[k]["n_values"], by[k]["n"]) for k in ("a", "b", None)]
    assert counts == [(2, 2, 2), (2, 1, 1), (1, 1, 1)]
    assert (n_rows, n_tracks) == (5, 3)
    assert by["a"]["vmin"] == 2.0 and by["a"]["std"] == pytest.approx(math.sqrt(2))
    # A floating column's NaN and NULL are both missing to pandas: one group.
    group, key = da._group_key_sql(con, "d")
    groups, _, _ = da._query_groups(con, "v", group, key, "", [])
    assert sorted((g["__g"] is None, g["n_rows"]) for g in groups) == [(False, 2), (True, 3)]


@pytest.mark.unit
def test_rank_table_ranks_within_groups_and_query_helpers_read_it():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT * FROM (VALUES (5.0, 'a'), (1.0, 'a'), (3.0, 'a'), (100.0, 'a'), "
        "(2.0, 'b'), ('inf'::DOUBLE, 'b'), (7.0, NULL)) t(v, c)"
    )
    base = da._base_sql("v", '"c"', '"c"', "").replace("track_id", "NULL")
    table = da._rank_table(con, base, [])
    try:
        assert con.execute(f"SELECT k, i, v FROM {table} ORDER BY k NULLS LAST, i").fetchall() == [
            ("a", 0, 1.0),
            ("a", 1, 3.0),
            ("a", 2, 5.0),
            ("a", 3, 100.0),
            ("b", 0, 2.0),
            (None, 0, 7.0),
        ]
        assert da._query_ranks(con, table, {"a": [0, 3], "b": [0]}) == {"a": {0: 1.0, 3: 100.0}, "b": {0: 2.0}}
        assert da._query_ranks(con, table, {}) == {}
        q1, q3 = da._quartiles(4, {0: 1.0, 1: 3.0, 2: 5.0, 3: 100.0})[::2]
        fences = da._query_fences(con, table, {"a": (q1, q3, *da._fence_bounds(q1, q3, 1.0, 100.0, 4))})
        ref = ref_box([1.0, 3.0, 5.0, 100.0])
        assert fences["a"] == {"lf": ref["lf"], "uf": ref["uf"], "n_low": 0, "n_high": len(ref["outliers"])}
        assert da._query_fences(con, table, {}) == {}
    finally:
        con.execute(f"DROP TABLE {table}")


@pytest.mark.unit
def test_query_fences_falls_back_like_plotly_when_rounding_excludes_every_value():
    import duckdb

    con = duckdb.connect()
    con.execute("CREATE TEMP TABLE r AS SELECT 'a' AS k, -0.224 AS v, range AS i FROM range(5)")
    # q1 == q3 == -0.224: 2.5*q3 - 1.5*q1 rounds BELOW every value, so no value is <= hi.
    lo, hi = da._fence_bounds(-0.224, -0.224, -0.224, -0.224, 5)
    assert hi < -0.224
    fences = da._query_fences(con, "r", {"a": (-0.224, -0.224, lo, hi)})
    assert fences["a"] == {"lf": -0.224, "uf": -0.224, "n_low": 0, "n_high": 0}
    assert ref_box([-0.224] * 5)["uf"] == -0.224 and ref_box([-0.224] * 5)["outliers"] == []


@pytest.mark.unit
def test_supports_aggregation_excludes_binned_auto_self_colored_and_x_grouped_specs():
    assert da.supports_aggregation(ChartSpec(chart_type="violin", y="vol", color_by="predicted_class"))
    # The raw box/violin groups by an X the distribution frame carries; an aggregate cannot.
    for x in ("predicted_class", "scene_key", "track_id"):
        assert not da.supports_aggregation(ChartSpec(chart_type="box", x=x, y="vol"))
        assert da.supports_aggregation(ChartSpec(chart_type="histogram", x=x, y="vol"))
    assert not da.supports_aggregation(ChartSpec(chart_type="violin", x="well", y="vol", color_by="well"))
    assert da.supports_aggregation(ChartSpec(chart_type="box", x="timepoint", y="vol", color_by="well"))
    assert not da.supports_aggregation(ChartSpec(chart_type="line", y="vol"))
    assert not da.supports_aggregation(ChartSpec(chart_type="box", y=""))
    assert not da.supports_aggregation(ChartSpec(chart_type="histogram", y="vol", nbins=0))
    assert not da.supports_aggregation(ChartSpec(chart_type="box", y="vol", y_bin={"mode": "absolute", "value": 5}))
    assert not da.supports_aggregation(ChartSpec(chart_type="box", y="vol", x_bin={"mode": "percentile", "value": 4}))
    assert not da.supports_aggregation(ChartSpec(chart_type="box", y="vol", color_by="vol"))


@pytest.mark.unit
def test_skeleton_frame_types_the_split_column_like_the_raw_frame():
    def agg(split_by, values):
        return da.DistributionAggregate("box", "v", split_by, split_by, values, (), len(values), len(values), 0)

    frame = da._skeleton_frame(agg("c", ("a", "b", None)), "v")
    assert frame["c"].tolist()[:2] == ["a", "b"] and pd.isna(frame["c"].tolist()[2])
    assert frame["v"].tolist() == [0.0, 0.0, 0.0]
    assert pd.api.types.is_numeric_dtype(da._skeleton_frame(agg("c", (3, None)), "v")["c"])
    assert list(da._skeleton_frame(agg(None, (None,)), "v")) == ["v"]
    # A split column named like Y would collide with it: Y wins.
    assert list(da._skeleton_frame(agg("v", ("a", "b")), "v")) == ["v"]


@pytest.mark.unit
def test_disclose_appends_note_before_the_extra_block():
    import plotly.graph_objects as go

    tr = go.Box(hovertemplate="a=%{y}<extra></extra>")
    da._disclose(tr, "sampled")
    assert tr.hovertemplate == "a=%{y}<br><i>sampled</i><extra></extra>"
    tr = go.Box()
    da._disclose(tr, "sampled")
    assert tr.hovertemplate == "<br><i>sampled</i>"


# ------------------------------------------------- store: aggregate vs raw


@pytest.mark.unit
@pytest.mark.parametrize("color", ["predicted_class", None])
def test_box_aggregate_equals_raw_statistics(store, color):
    raw = _raw(store)
    agg = store.get_distribution_aggregate(FEATURE, "box", color_by=color, scene="S0")
    assert agg.n_rows == len(raw)
    assert agg.n_tracks == raw["track_id"].nunique()
    expected = _plotted(raw, color)
    plotted = agg.plotted_groups()
    assert [v for v, _ in plotted] == list(expected)
    for value, g in plotted:
        ref = ref_box(expected[value])
        assert g.n == len(expected[value])
        assert (g.q1, g.median, g.q3, g.lowerfence, g.upperfence) == (
            ref["q1"],
            ref["median"],
            ref["q3"],
            ref["lf"],
            ref["uf"],
        ), value
        assert g.n_outliers == len(ref["outliers"])
        if len(ref["outliers"]) <= da.BOX_OUTLIER_CAP:
            assert sorted(g.points) == ref["outliers"] and not g.sampled
        else:
            assert g.sampled and len(g.points) == da.BOX_OUTLIER_CAP
            assert set(g.points) <= set(ref["outliers"])
            assert min(g.points) == ref["outliers"][0] and max(g.points) == ref["outliers"][-1]


@pytest.mark.unit
def test_box_aggregate_covers_single_value_and_single_row_groups(store):
    agg = store.get_distribution_aggregate(FEATURE, "box", color_by="predicted_class", scene="S0")
    by = dict(agg.plotted_groups())
    assert (by["D"].q1, by["D"].median, by["D"].q3, by["D"].lowerfence, by["D"].upperfence) == (250.0,) * 5
    assert by["D"].n_outliers == 0 and by["D"].points == ()
    assert by["E"].n == 1 and by["E"].q1 == by["E"].median == by["E"].q3 == by["E"].lowerfence
    assert by["A"].sampled  # > BOX_OUTLIER_CAP outliers in the fixture
    # The NULL class is plotted as its own (last) group, as the raw builders label it.
    assert agg.group_values[-1] is None and by[None].n == 700


@pytest.mark.unit
@pytest.mark.parametrize(
    ("feature", "color"),
    [(FEATURE, "predicted_class"), (FEATURE, None), ("int_feat", "predicted_class"), ("tenths", None)],
)
def test_histogram_aggregate_equals_raw_bins_and_counts(store, feature, color):
    raw = store.get_feature_distribution(feature, scene="S0")
    agg = store.get_distribution_aggregate(feature, "histogram", color_by=color, scene="S0", nbins=30)
    groups = _plotted(raw, color, feature)
    assert [v for v, _ in agg.plotted_groups()] == list(groups)
    bins, _ = ref_histogram([v for vals in groups.values() for v in vals], 30)
    assert agg.bins == bins
    for value, g in agg.plotted_groups():
        want = bin_counts(groups[value], bins)
        got: dict[int, int] = {}
        for x, w in zip(g.hist_x, g.hist_y, strict=True):
            e = math.floor((x - bins.start) / bins.size + 1e-9)
            got[e] = got.get(e, 0) + w
        assert {e: c for e, c in got.items() if c} == want, value
        assert set(g.hist_x) <= set(groups[value])  # bin min/max are real values


@pytest.mark.unit
def test_violin_aggregate_samples_large_groups_and_keeps_small_ones_raw(store):
    raw = _raw(store)
    agg = store.get_distribution_aggregate(FEATURE, "violin", color_by="predicted_class", scene="S0")
    expected = _plotted(raw, "predicted_class")
    by = dict(agg.plotted_groups())
    for value in ("B", "C", "E"):
        assert sorted(by[value].points) == sorted(expected[value]) and not by[value].sampled
    for value in ("A", "D"):
        g, ref = by[value], ref_box(expected[value])
        assert g.sampled and len(g.points) == da.VIOLIN_SAMPLE_SIZE
        stats = ref_box(list(g.points))
        assert (stats["q1"], stats["median"], stats["q3"], stats["lf"], stats["uf"]) == (
            ref["q1"],
            ref["median"],
            ref["q3"],
            ref["lf"],
            ref["uf"],
        )
        assert (min(g.points), max(g.points)) == (min(expected[value]), max(expected[value]))
        vals = expected[value]
        want_bw = da._violin_bandwidth(len(vals), statistics.stdev(vals), ref["q3"] - ref["q1"], max(vals) - min(vals))
        assert g.bandwidth == pytest.approx(want_bw, rel=1e-9)
    assert by["D"].bandwidth == 0.0  # zero span: plotly.js' zero-width violin


@pytest.mark.unit
def test_violin_sample_kde_tracks_the_full_data_kde(store):
    raw = _raw(store)
    vals = np.asarray(_plotted(raw, "predicted_class")["A"])
    g = dict(
        store.get_distribution_aggregate(FEATURE, "violin", color_by="predicted_class", scene="S0").plotted_groups()
    )["A"]
    grid = np.linspace(vals.min(), vals.max(), 200)

    def kde(points):
        z = (grid[:, None] - np.asarray(points)[None, :]) / g.bandwidth
        return np.exp(-0.5 * z * z).sum(axis=1) / (len(points) * g.bandwidth * math.sqrt(2 * math.pi))

    full, approx = kde(vals), kde(g.points)
    assert np.max(np.abs(full - approx)) / full.max() < 0.02


@pytest.mark.unit
def test_aggregates_follow_the_filter_spec(store):
    specs = [
        FilterSpec(classes=("B", "C")),
        FilterSpec(numeric_ranges=((FEATURE, 300.0, 900.0),)),
        FilterSpec(timepoint_range=(3.0, 9.0)),
    ]
    for spec in specs:
        raw = _raw(store, spec=spec)
        agg = store.get_distribution_aggregate(FEATURE, "box", color_by="predicted_class", scene="S0", spec=spec)
        expected = _plotted(raw, "predicted_class")
        assert agg.n_rows == len(raw)
        assert [v for v, _ in agg.plotted_groups()] == list(expected)
        for value, g in agg.plotted_groups():
            assert g.median == ref_box(expected[value])["median"]


@pytest.mark.unit
def test_aggregate_ignores_nan_and_inf_like_plotly(store):
    store._con.execute(
        f"""UPDATE merged SET "{FEATURE}" = CASE WHEN object_id % 2 = 0 THEN 'nan'::DOUBLE ELSE 'inf'::DOUBLE END
        WHERE object_id IN (SELECT object_id FROM merged WHERE predicted_class = 'C' LIMIT 4)"""
    )
    try:
        store._query_cache.clear()
        raw = _raw(store)
        agg = store.get_distribution_aggregate(FEATURE, "box", color_by="predicted_class", scene="S0")
        c = dict(agg.plotted_groups())["C"]
        finite = [v for v in _plotted(raw, "predicted_class")["C"] if math.isfinite(v)]
        assert c.n_rows == len(_plotted(raw, "predicted_class")["C"]) and c.n == len(finite)
        assert c.median == ref_box(finite)["median"]
    finally:
        store._con.execute("DROP TABLE merged")
        store._build_view()
        store._query_cache.clear()


@pytest.mark.unit
def test_aggregate_is_memoized_and_validates_columns(store):
    a = store.get_distribution_aggregate(FEATURE, "histogram", color_by="predicted_class", scene="S0")
    assert store.get_distribution_aggregate(FEATURE, "histogram", color_by="predicted_class", scene="S0") is a
    with pytest.raises(ValueError, match="not in the merged table"):
        store.get_distribution_aggregate("no_such_feature", "box")
    with pytest.raises(ValueError, match="Invalid column name"):
        store.get_distribution_aggregate('x"; DROP TABLE merged; --', "box")
    with pytest.raises(ValueError, match="Unknown distribution kind"):
        store.get_distribution_aggregate(FEATURE, "pie")
    with pytest.raises(ValueError, match="nbins must be positive"):
        store.get_distribution_aggregate(FEATURE, "histogram", nbins=0)


@pytest.mark.unit
def test_aggregate_of_an_empty_selection(store):
    agg = store.get_distribution_aggregate(FEATURE, "violin", color_by="predicted_class", scene="S9")
    assert agg.n_rows == 0 and agg.groups == ()
    spec = ChartSpec(chart_type="violin", y=FEATURE, color_by="predicted_class")
    fig = da.build_distribution_figure(agg, spec)
    raw = build_figure(store.get_feature_distribution(FEATURE, scene="S9"), spec)
    assert fig.layout.annotations[0].text == raw.layout.annotations[0].text
    assert "No objects to plot" in fig.layout.annotations[0].text
    hist = store.get_distribution_aggregate(FEATURE, "histogram", scene="S9")
    assert hist.bins is None


# --------------------------------------------------- figures: aggregate vs raw


def _layout_essentials(fig):
    lay = fig.layout
    return {
        "xtitle": lay.xaxis.title.text,
        "ytitle": lay.yaxis.title.text,
        "categories": tuple("<null>" if pd.isna(c) else c for c in (lay.xaxis.categoryarray or ())),
        "legend": lay.legend.title.text,
        "modes": (lay.boxmode, lay.violinmode, lay.barmode),
        "template": lay.template.layout.paper_bgcolor,
        "bg": (lay.paper_bgcolor, lay.plot_bgcolor),
    }


def _trace_essentials(fig):
    return [
        (t.type, t.name, t.marker.color, t.legendgroup, t.offsetgroup, t.alignmentgroup, t.showlegend, t.orientation)
        for t in fig.data
    ]


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["histogram", "box", "violin"])
@pytest.mark.parametrize("color", ["predicted_class", None])
def test_figure_matches_the_raw_builder_layout_and_legend(store, kind, color):
    cmap = {"A": "#ff0000", "C": "#00ff00"}
    spec = ChartSpec(chart_type=kind, y=FEATURE, color_by=color, color_map=cmap if color else {})
    old = build_figure(_raw(store), spec)
    new = da.build_distribution_figure(
        store.get_distribution_aggregate(FEATURE, kind, color_by=color, scene="S0", nbins=spec.nbins), spec
    )
    assert _trace_essentials(new) == _trace_essentials(old)
    assert _layout_essentials(new) == _layout_essentials(old)
    assert len(new.to_json()) < len(old.to_json()) / 4


@pytest.mark.unit
def test_histogram_figure_draws_exact_counts_in_plotly_bins(store):
    spec = ChartSpec(chart_type="histogram", y=FEATURE, color_by="predicted_class", barmode="overlay")
    agg = store.get_distribution_aggregate(FEATURE, "histogram", color_by="predicted_class", scene="S0")
    fig = da.build_distribution_figure(agg, spec)
    groups = _plotted(_raw(store), "predicted_class")
    assert fig.layout.barmode == "overlay"
    for trace, (value, _) in zip(fig.data, agg.plotted_groups(), strict=True):
        assert trace.histfunc == "sum"
        assert trace.xbins.start == agg.bins.start and trace.xbins.size == agg.bins.size
        assert trace_bin_counts(trace, agg.bins) == bin_counts(groups[value], agg.bins)


@pytest.mark.unit
def test_box_figure_uses_precomputed_statistics_and_discloses_sampling(store):
    spec = ChartSpec(chart_type="box", y=FEATURE, color_by="predicted_class")
    agg = store.get_distribution_aggregate(FEATURE, "box", color_by="predicted_class", scene="S0")
    fig = da.build_distribution_figure(agg, spec)
    traces = {t.name: t for t in fig.data}
    a = dict(agg.plotted_groups())["A"]
    assert list(traces["A"].x) == ["A"] and traces["A"].q1 == (a.q1,) and traces["A"].upperfence == (a.upperfence,)
    assert traces["A"].boxpoints == "outliers" and len(traces["A"].y[0]) == da.BOX_OUTLIER_CAP
    assert "outliers, evenly ranked" in traces["A"].hovertemplate
    assert traces["D"].y is None  # plotly.js drops a precomputed box with an empty point list
    assert "outliers" not in traces["B"].hovertemplate


@pytest.mark.unit
def test_violin_figure_sets_full_data_bandwidth_on_sampled_groups(store):
    spec = ChartSpec(chart_type="violin", y=FEATURE, color_by="predicted_class")
    agg = store.get_distribution_aggregate(FEATURE, "violin", color_by="predicted_class", scene="S0")
    fig = da.build_distribution_figure(agg, spec)
    traces = {t.name: t for t in fig.data}
    a = dict(agg.plotted_groups())["A"]
    assert traces["A"].bandwidth == a.bandwidth and traces["A"].x0 == "A" and traces["A"].x is None
    assert len(traces["A"].y) == da.VIOLIN_SAMPLE_SIZE and "quantile sample" in traces["A"].hovertemplate
    assert traces["B"].bandwidth is None and len(traces["B"].y) == dict(agg.plotted_groups())["B"].n


@pytest.mark.unit
def test_figure_rejects_a_mismatched_color_and_chart_type(store):
    agg = store.get_distribution_aggregate(FEATURE, "box", color_by="predicted_class", scene="S0")
    with pytest.raises(ValueError, match="cannot draw a chart colored by"):
        da.build_distribution_figure(agg, ChartSpec(chart_type="box", y=FEATURE, color_by=None))
    with pytest.raises(ValueError, match="Unknown distribution chart_type"):
        da.build_distribution_figure(agg, ChartSpec(chart_type="line", y=FEATURE, color_by="predicted_class"))
    with pytest.raises(ValueError, match="A box aggregate cannot draw a violin"):
        da.build_distribution_figure(agg, ChartSpec(chart_type="violin", y=FEATURE, color_by="predicted_class"))


@pytest.mark.unit
def test_all_null_color_column_is_one_group_like_plotly_express(tmp_path):
    """An all-NULL color is dropped with the raw builders' note: one uncolored group of every value."""
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT CAST(range AS DOUBLE) AS v, CAST(NULL AS VARCHAR) AS predicted_class, "
        "range AS track_id FROM range(50)"
    )
    raw = con.execute("SELECT v, predicted_class, track_id FROM merged").fetch_df()
    for kind in ("histogram", "box", "violin"):
        spec = ChartSpec(chart_type=kind, y="v", color_by="predicted_class")
        agg = da.aggregate_distribution(con, "v", kind, color_by="predicted_class")
        old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
        assert [t.name for t in new.data] == [t.name for t in old.data] == [""]
        assert [a.text for a in new.layout.annotations] == [a.text for a in old.layout.annotations]
        assert "no classifier results" in new.layout.annotations[0].text
        assert agg.split_by is None and dict(agg.plotted_groups())[None].n == 50
        if kind == "box":
            ref = ref_box([float(v) for v in range(50)])
            assert new.data[0].x is None and new.data[0].q1 == (ref["q1"],) and new.data[0].q3 == (ref["q3"],)


@pytest.mark.unit
def test_n_tracks_counts_the_track_key_it_is_given():
    """Follow-up 1: rows over two scenes count each scene's track, given a (scene, track) key."""
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT * FROM (VALUES (1.0, 'S0', 1), (2.0, 'S0', 2), (3.0, 'S1', 1), "
        "(4.0, 'S1', 2), (5.0, 'S1', NULL)) t(v, scene_key, track_id)"
    )
    assert da.aggregate_distribution(con, "v", "histogram").n_tracks == 2
    scoped = "CASE WHEN track_id IS NULL THEN NULL ELSE row(scene_key, track_id) END"
    assert da.aggregate_distribution(con, "v", "histogram", track_sql=scoped).n_tracks == 4


@pytest.mark.unit
def test_a_group_of_only_nan_values_keeps_its_empty_trace():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT * FROM (VALUES (1.0, 'a', 1), (2.0, 'a', 2), (5.0, 'a', 3), "
        "('nan'::DOUBLE, 'b', 4), ('nan'::DOUBLE, 'b', 5)) t(v, predicted_class, track_id)"
    )
    raw = con.execute("SELECT v, predicted_class, track_id FROM merged").fetch_df()
    for kind in ("histogram", "box", "violin"):
        spec = ChartSpec(chart_type=kind, y="v", color_by="predicted_class")
        agg = da.aggregate_distribution(con, "v", kind, color_by="predicted_class")
        old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
        assert [t.name for t in new.data] == [t.name for t in old.data] == ["a", "b"]
        b = new.data[1]
        if kind == "histogram":
            assert len(b.x) == 0 and sum(new.data[0].y) == 3
        else:
            assert all(math.isnan(v) for v in b.y)
            assert (b.q1 if kind == "box" else b.bandwidth) is None


@pytest.mark.unit
def test_continuous_color_is_dropped_with_the_raw_note_and_summarized_as_one_group():
    import duckdb

    con = duckdb.connect()
    # 60 distinct colors, one object each: continuous by the builders' rule. ``c`` is a
    # DECIMAL, which the raw frame holds as float64; ``d`` the same values as DOUBLE.
    con.execute(
        "CREATE TABLE merged AS SELECT CAST(range AS DOUBLE) AS v, range * 0.5 AS c, range * 0.5::DOUBLE AS d, "
        "range AS track_id FROM range(60)"
    )
    assert con.execute("SELECT typeof(c) FROM merged LIMIT 1").fetchone()[0].startswith("DECIMAL")
    raw = con.execute("SELECT v, c, d, track_id FROM merged").fetch_df()
    for color, kind in itertools.product(("c", "d"), ("histogram", "box", "violin")):
        spec = ChartSpec(chart_type=kind, y="v", color_by=color)
        agg = da.aggregate_distribution(con, "v", kind, color_by=color)
        old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
        assert [t.name for t in new.data] == [t.name for t in old.data] == [""]
        assert [a.text for a in new.layout.annotations] == [a.text for a in old.layout.annotations]
        assert "too many values to split by" in new.layout.annotations[0].text
        assert agg.group_values == (None,) and agg.groups[0].n == 60
        if kind == "box":
            assert new.data[0].median == (ref_box([float(v) for v in range(60)])["median"],)


@pytest.mark.unit
def test_a_color_with_more_values_than_any_split_never_fetches_a_group_per_value(monkeypatch):
    """Regression: a continuous color first built one Python row of moments per distinct value (645k on
    the lattice: 513 MB and 5 s), only for the split to be dropped. One COUNT(DISTINCT) decides it now."""
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT CAST(range AS DOUBLE) AS v, "
        "CASE WHEN range % 50 = 0 THEN NULL ELSE range * 0.25::DOUBLE END AS d, "
        "range * 0.25 AS c, CAST(range AS INTEGER) AS i, range % 3 * 1.5 AS few, range AS track_id FROM range(700)"
    )
    raw = con.execute("SELECT v, d, c, i, few, track_id FROM merged").fetch_df()
    fetched: list[int] = []
    real = da._query_groups

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        fetched.append(len(out[0]))
        return out

    monkeypatch.setattr(da, "_query_groups", spy)
    for color, kind in itertools.product(("d", "c", "i"), ("histogram", "box", "violin")):
        fetched.clear()
        spec = ChartSpec(chart_type=kind, y="v", color_by=color)
        agg = da.aggregate_distribution(con, "v", kind, color_by=color)
        assert fetched == [1], (color, kind)
        old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
        assert [a.text for a in new.layout.annotations] == [a.text for a in old.layout.annotations]
        assert agg.split_by is None and agg.group_values == (None,) and agg.groups[0].n == 700
    fetched.clear()
    agg = da.aggregate_distribution(con, "v", "box", color_by="few")  # three values still split
    assert fetched == [3] and agg.split_by == "few"


@pytest.mark.unit
def test_too_many_values_note_only_for_numeric_colors_past_the_split_limit():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT 1.0::DOUBLE AS v, CAST(range AS VARCHAR) AS s, range * 1.0 AS d, "
        "range % 500 AS r, CAST(NULL AS DOUBLE) AS n, range AS track_id FROM range(1000)"
    )

    def note(color):
        group, key = da._group_key_sql(con, color)
        return da._too_many_values_note(con, color, da._base_sql("v", group, key, ""), [])

    assert note("s") is None  # text always splits
    assert note("r") is None  # 500 values: left to the builders' rule
    assert note("n") is None  # entirely NULL: the builders' own note
    assert note("d") == "Color by 'd' is a continuous feature (1,000 distinct values): too many values to split by."


@pytest.mark.unit
def test_numeric_color_with_nulls_and_nans_matches_the_raw_labels_and_order():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT CAST(range AS DOUBLE) AS v, "
        "CASE WHEN range % 5 = 0 THEN NULL WHEN range % 5 = 1 THEN 'nan'::DOUBLE ELSE (range % 3) * 5.0 END AS c, "
        "CASE WHEN range % 7 = 0 THEN NULL ELSE range % 4 * 5 END AS i, range AS track_id FROM range(90)"
    )
    raw = con.execute("SELECT v, c, i, track_id FROM merged").fetch_df()
    for color in ("c", "i"):
        for kind in ("histogram", "box", "violin"):
            spec = ChartSpec(chart_type=kind, y="v", color_by=color, color_map={"5": "#ff0000"})
            agg = da.aggregate_distribution(con, "v", kind, color_by=color)
            old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
            assert [(t.name, t.marker.color) for t in new.data] == [(t.name, t.marker.color) for t in old.data]
            assert new.data[-1].name == "(none)"
            assert _layout_essentials(new) == _layout_essentials(old)
            assert agg.group_values[-1] is None
            assert agg.groups[-1].n_rows == int(raw[color].isna().sum())


@pytest.mark.unit
def test_a_selection_of_only_nan_values_says_y_has_no_values_like_the_raw_builder():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE merged AS SELECT 'nan'::DOUBLE AS v, 'a' AS predicted_class, range AS track_id FROM range(4)"
    )
    raw = con.execute("SELECT v, predicted_class, track_id FROM merged").fetch_df()
    for kind in ("histogram", "box", "violin"):
        spec = ChartSpec(chart_type=kind, y="v", color_by="predicted_class")
        agg = da.aggregate_distribution(con, "v", kind, color_by="predicted_class")
        assert agg.n_rows == 4 and agg.n_values == 0
        old, new = build_figure(raw, spec), da.build_distribution_figure(agg, spec)
        assert new.data == () and new.layout.annotations[0].text == old.layout.annotations[0].text
        assert "has no values in this selection" in new.layout.annotations[0].text
