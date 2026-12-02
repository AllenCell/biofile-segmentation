"""Feature filter rows v2: typed bounds, project-wide percentiles, missing values, invert, histogram.

The SQL tests run the compiled predicates on a real ``TrackDataStore`` built over a small
project and compare every count with a hand-written query, so the semantics are checked
in DuckDB rather than as strings: an untouched row adds no clause, a narrowed row hides
missing values unless asked, invert keeps the outside, and percentiles are project-wide.
"""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.analytics.store_filters import FilterSpec, NumericPredicate
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard import feature_browser as fb
from bfs2.ui.dashboard import filter_rows as fr

pytestmark = pytest.mark.unit

_HAS_DASH = all(
    importlib.util.find_spec(m) is not None for m in ("dash", "dash_mantine_components", "dash_iconify", "plotly")
)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/iconify/plotly not installed (analytics extra)")
needs_plotly = pytest.mark.skipif(importlib.util.find_spec("plotly") is None, reason="plotly not installed")

MEAN = "gpu_int_mean_C1_nuclei_Raw_Crop"
VOL = "gpu_volume_um3_C0_nuclei_Raw_Crop"
NEIGH = "cp_NumberOfNeighbors_C0_nuclei"
SIGNED = "cp_Location_CenterMassIntensity_X_C0_nuclei"
N = 40


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> TrackDataStore:
    """40 objects in S0/S1. MEAN is 1..39 with every 10th object missing; VOL 10..49; NEIGH 0..4."""
    root: Path = tmp_path_factory.mktemp("plate")
    frame = pd.DataFrame(
        {
            "scene_id": ["S0"] * 20 + ["S1"] * 20,
            "timepoint": [0] * N,
            "object_id": list(range(N)),
            MEAN: [None if i % 10 == 0 else float(i) for i in range(N)],
            VOL: [10.0 + i for i in range(N)],
            NEIGH: [float(i % 5) for i in range(N)],
            SIGNED: [float(i - 20) for i in range(N)],
        }
    )
    (root / "features").mkdir()
    frame.to_parquet(root / "features" / "features.parquet")
    s = TrackDataStore(discover_sources(root), use_cache=False)
    yield s
    s.close()


def _count(store, where: str = "", params=()) -> int:
    clause = f" WHERE {where}" if where else ""
    return store._con.execute(f"SELECT COUNT(*) FROM merged{clause}", list(params)).fetchone()[0]


def _where(store, preds, **spec) -> tuple[str, list]:
    """The store's WHERE for the row predicates ``preds`` (what every view filters by)."""
    return store._where(FilterSpec(numeric=tuple(NumericPredicate(**p) for p in preds), **spec))


def _kept(store, preds) -> int:
    return _count(store, *_where(store, preds))


@pytest.fixture(scope="module")
def mean_facts(store) -> fr.ColumnFacts:
    return fr.column_facts(store._con, MEAN)


def _pred(**kw):
    base = {"column": MEAN, "lo": None, "hi": None, "mode": "value", "include_missing": False, "invert": False}
    return {**base, **kw}


# --------------------------------------------------------------------------- facts


def test_column_facts_counts_missing_range_and_percentiles(store, mean_facts):
    assert (mean_facts.n_rows, mean_facts.n_values, mean_facts.n_missing) == (40, 36, 4)
    assert (mean_facts.lo, mean_facts.hi) == (1.0, 39.0)
    expected_p95 = store._con.execute(f'SELECT quantile_cont("{MEAN}", 0.95) FROM merged').fetchone()[0]
    assert mean_facts.quantile(95) == pytest.approx(expected_p95)
    assert mean_facts.quantile(None) is None
    assert mean_facts.is_integer is True and mean_facts.min_positive == 1.0
    signed = fr.column_facts(store._con, SIGNED)
    assert signed.lo == -20.0 and signed.min_positive == 1.0


def test_column_facts_round_trip_through_a_dict(mean_facts):
    assert fr.ColumnFacts.from_dict(json.loads(json.dumps(mean_facts.to_dict()))) == mean_facts


def test_column_facts_ignore_infinite_and_nan_values_so_the_row_still_works():
    """A ratio feature divided by zero holds inf: the range, percentiles and histogram cover the finite values.

    Before, MAX was inf (read as no maximum), so the histogram drew nothing, and the inf
    percentiles reached the browser as null, so every later event on the row raised.
    """
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE merged (x DOUBLE)")
        con.execute(
            "INSERT INTO merged VALUES (1.5), (2.5), (3.5), ('inf'::DOUBLE), ('-inf'::DOUBLE), ('nan'::DOUBLE), (NULL)"
        )
        facts = fr.column_facts(con, "x")
        # The NaN is missing like the NULL (the store's semantics); the infinities are values.
        assert (facts.n_rows, facts.n_values, facts.lo, facts.hi, facts.min_positive) == (7, 5, 1.5, 3.5, 1.5)
        assert facts.quantiles and all(math.isfinite(v) for _p, v in facts.quantiles)
        assert sum(fr.histogram_counts(con, facts)) == 3
        # The row state survives the trip through a dcc.Store and still takes a preset.
        stored = json.loads(json.dumps(fr.new_row_state("x", facts), allow_nan=False))
        assert fr.apply_row_event(stored, "preset", "iqr")["preset"] == "iqr"
    finally:
        con.close()


def test_column_facts_rejects_unsafe_names(store):
    with pytest.raises(ValueError, match="Invalid column name"):
        fr.column_facts(store._con, 'x"; DROP TABLE merged; --')
    with pytest.raises(ValueError, match="Invalid relation"):
        fr.column_facts(store._con, MEAN, relation="merged; --")


# --------------------------------------------------------------------------- predicate SQL


def test_no_bounds_with_missing_included_adds_no_clause():
    assert fr.numeric_predicate_sql(_pred(include_missing=True)) == ("", [])


def test_no_bounds_with_missing_hidden_adds_no_clause_as_in_the_store(store):
    """An open row keeps every object whatever its toggle, as the store compiles it (it used to add IS NOT NULL)."""
    assert fr.numeric_predicate_sql(_pred()) == ("", [])
    assert _kept(store, [_pred()]) == 40


def test_value_range_drops_missing_values(store):
    assert _kept(store, [_pred(lo=5, hi=15)]) == _count(store, f'"{MEAN}" BETWEEN 5 AND 15')
    assert _kept(store, [_pred(lo=30)]) == _count(store, f'"{MEAN}" >= 30')
    assert _kept(store, [_pred(hi=3.5)]) == 3


def test_include_missing_adds_the_missing_rows_back(store):
    assert _kept(store, [_pred(lo=30, include_missing=True)]) == _count(store, f'"{MEAN}" >= 30') + 4


def test_invert_keeps_the_outside_and_follows_the_missing_toggle(store):
    outside = _count(store, f'"{MEAN}" < 5 OR "{MEAN}" > 15')
    assert _kept(store, [_pred(lo=5, hi=15, invert=True)]) == outside
    assert _kept(store, [_pred(lo=5, hi=15, invert=True, include_missing=True)]) == outside + 4


def test_percentile_bounds_are_project_wide(store):
    sql, params = fr.numeric_predicate_sql(_pred(mode="percentile", lo=95))
    assert "quantile_cont" in sql and params == [0.95]
    p95 = store._con.execute(f'SELECT quantile_cont("{MEAN}", 0.95) FROM merged').fetchone()[0]
    assert _kept(store, [_pred(mode="percentile", lo=95)]) == _count(store, f'"{MEAN}" >= ?', [p95])
    # inside a scene, the cut is still the project-wide p95
    in_s1 = _where(store, [_pred(mode="percentile", lo=95)], scene="S1")
    assert _count(store, *in_s1) == _count(store, f"scene_key = 'S1' AND \"{MEAN}\" >= ?", [p95])


def test_rows_and_together_and_skip_empty_ones(store):
    preds = [_pred(lo=5), {**_pred(hi=30), "column": VOL}, _pred(include_missing=True)]
    assert _kept(store, preds) == _count(store, f'"{MEAN}" >= 5 AND "{VOL}" <= 30')
    assert _kept(store, []) == _kept(store, [_pred(include_missing=True)]) == N


def test_numeric_predicate_sql_quotes_any_name_as_one_identifier():
    assert fr.numeric_predicate_sql(_pred(column="a b", lo=1)) == (
        '(NOT ("a b" IS NULL OR isnan("a b")) AND ("a b" >= ?))',
        [1.0],
    )
    # A quote in the name is doubled, so the name stays one identifier (and binds to no column).
    q = '"x"" ; DROP"'
    assert fr.numeric_predicate_sql(_pred(column='x" ; DROP', lo=1)) == (
        f"(NOT ({q} IS NULL OR isnan({q})) AND ({q} >= ?))",
        [1.0],
    )
    with pytest.raises(ValueError, match="Invalid column name"):
        fr.numeric_predicate_sql(_pred(column="", lo=1))


def test_numeric_ranges_v1_maps_plain_and_percentile_rows(mean_facts):
    preds = [
        _pred(lo=5),
        _pred(mode="percentile", lo=25, hi=75),
        _pred(lo=1, include_missing=True),
        _pred(hi=2, invert=True),
    ]
    ranges, unsupported = fr.numeric_ranges_v1(preds, lambda col: mean_facts)
    assert ranges == ((MEAN, 5.0, math.inf), (MEAN, mean_facts.quantile(25), mean_facts.quantile(75)))
    assert unsupported == (MEAN, MEAN)


def test_numeric_ranges_v1_match_the_store_v1_filter(store, mean_facts):
    preds = [_pred(lo=5, hi=20), _pred(mode="percentile", hi=50)]
    ranges, _ = fr.numeric_ranges_v1(preds, lambda col: mean_facts)
    v1 = store.summary_stats(VOL, FilterSpec(numeric_ranges=ranges))["n_objects"]
    assert v1 == _kept(store, preds)


# --------------------------------------------------------------------------- histogram and counts


def test_bin_layout_linear_log_and_unknown(mean_facts):
    assert fr.bin_layout(mean_facts, False, 38) == (1.0, 1.0)
    start, width = fr.bin_layout(mean_facts, True, 10)
    assert start == 0.0 and width == pytest.approx(math.log10(39) / 10)
    empty = fr.ColumnFacts(column=MEAN, n_rows=3, n_values=0, lo=None, hi=None)
    assert fr.bin_layout(empty, False) is None
    constant = fr.ColumnFacts(column=MEAN, n_rows=3, n_values=3, lo=2.0, hi=2.0)
    assert fr.bin_layout(constant, False) == (2.0, 1.0)
    assert fr.bin_layout(fr.ColumnFacts(column=MEAN, n_rows=1, n_values=1, lo=-1.0, hi=-0.5), True) is None


def test_histogram_counts_cover_every_value_in_context(store, mean_facts):
    assert sum(fr.histogram_counts(store._con, mean_facts)) == 36
    assert sum(fr.histogram_counts(store._con, mean_facts, log=True)) == 36
    where, params = store._where(FilterSpec(scene="S1"))
    assert sum(fr.histogram_counts(store._con, mean_facts, where=where, params=params)) == _count(
        store, f"scene_key = 'S1' AND \"{MEAN}\" IS NOT NULL"
    )
    unknown = fr.ColumnFacts(column=MEAN, n_rows=0, n_values=0, lo=None, hi=None)
    assert fr.histogram_counts(store._con, unknown, nbins=5) == [0] * 5


def test_context_counts_rows_values_and_kept(store):
    where, params = store._where(FilterSpec(scene="S0"))
    total, values, kept = fr.context_counts(store._con, MEAN, _pred(lo=10), where=where, params=params)
    assert (total, values) == (20, 18)
    assert kept == _count(store, f"scene_key = 'S0' AND \"{MEAN}\" >= 10")
    assert fr.context_counts(store._con, MEAN, None) == (40, 36, 40)


ODD = "gpu_ratio_C1_nuclei_Raw_Crop"
# The same values under a name that is no SQL identifier: a "?" (the placeholder character), a
# space and a quote. Any column name reaches the store now.
ODD_NAMED = 'gpu ratio? "C1" lo'


@pytest.fixture(scope="module")
def odd_store(tmp_path_factory) -> TrackDataStore:
    """40 objects in S0/S1 whose ODD column holds 0..35, then NaN, NULL, +inf and -inf.

    Written through pyarrow so the NaN stays a NaN (pandas turns it into a NULL).
    """
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root: Path = tmp_path_factory.mktemp("odd")
    values = [float(i) for i in range(36)] + [math.nan, None, math.inf, -math.inf]
    table = pa.table(
        {
            "scene_id": ["S0"] * 20 + ["S1"] * 20,
            "timepoint": [0] * N,
            "object_id": list(range(N)),
            ODD: pa.array(values, type=pa.float64()),
            ODD_NAMED: pa.array(values, type=pa.float64()),
        }
    )
    (root / "features").mkdir()
    pq.write_table(table, root / "features" / "features.parquet")
    s = TrackDataStore(discover_sources(root), use_cache=False)
    yield s
    s.close()


def _store_shown(store, preds) -> int:
    """What every view counts: the store's own compilation of the predicates (the chip row's count)."""
    from bfs2.analytics.viewer_kpis import filter_impact

    spec = FilterSpec(numeric=tuple(NumericPredicate(**p) for p in preds))
    return filter_impact(store.run_filtered(spec)).shown


@pytest.mark.parametrize(
    "kw",
    [
        {"lo": 10},
        {"lo": 10, "include_missing": True},
        {"hi": 10},
        {"lo": 5, "hi": 20, "invert": True},
        {"lo": 5, "hi": 20, "invert": True, "include_missing": True},
        {"mode": "percentile", "lo": 50},
        {"mode": "percentile", "hi": 95, "include_missing": True},
        {"mode": "percentile", "lo": 0, "hi": 100},
        {},
        {"include_missing": True},
    ],
)
def test_row_counts_agree_with_the_store_on_nan_null_and_inf(odd_store, kw):
    """REV-14: the row's "Keeps n of m" footer counts what every view counts.

    DuckDB orders NaN above every number, so ``NaN >= 10`` is TRUE: the row's own SQL kept the
    NaN object where the store (NULL and NaN are missing) did not, a footer of 28 against 27.
    A row with no bounds hid the NULL object behind ``IS NOT NULL`` where the store adds no
    clause, and a percentile row at 0-100 (open sides in the store) still filtered.
    """
    pred = {**_pred(column=ODD), **kw}
    _total, _values, kept = fr.context_counts(odd_store._con, ODD, pred)
    assert kept == _store_shown(odd_store, [pred])
    assert _count(odd_store, *_where(odd_store, [pred])) == kept
    # The footer's own text carries that count.
    state = fr.state_from_predicate(pred, fr.column_facts(odd_store._con, ODD))
    if fr.is_narrowed(state):
        assert fr.footer_text(state, 40, kept).startswith(f"Keeps {kept:,} of 40")


@pytest.mark.parametrize(
    "kw",
    [
        {"mode": "percentile", "lo": 50},
        {"mode": "percentile", "lo": 10, "hi": 90, "invert": True, "include_missing": True},
        {"lo": 10, "hi": 20},
    ],
)
def test_a_row_on_a_column_named_with_a_question_mark_counts_what_the_store_counts(odd_store, kw):
    """A percentile row turns each bound placeholder into a quantile subquery; a "?" inside the
    quoted column name is not one, so the name reaches DuckDB intact (it used to be replaced too,
    which broke the SQL once any column name could reach the row)."""
    pred = {**_pred(column=ODD_NAMED), **kw}
    _total, values, kept = fr.context_counts(odd_store._con, ODD_NAMED, pred)
    assert kept == _store_shown(odd_store, [pred]) == _store_shown(odd_store, [{**pred, "column": ODD}])
    assert values == 38
    assert _count(odd_store, *_where(odd_store, [pred])) == kept
    facts = fr.column_facts(odd_store._con, ODD_NAMED)
    assert facts.n_missing == 2 and sum(fr.histogram_counts(odd_store._con, facts)) == 36


def test_row_counts_agree_with_the_store_inside_a_scene_and_beside_other_rows(odd_store):
    other = {**_pred(column=ODD), "lo": 1}
    pred = {**_pred(column=ODD), "lo": 20}
    both, both_params = _where(odd_store, [other], scene="S1")
    _total, _values, kept = fr.context_counts(odd_store._con, ODD, pred, where=both, params=both_params)
    from bfs2.analytics.viewer_kpis import filter_impact

    spec = FilterSpec(scene="S1", numeric=(NumericPredicate(**other), NumericPredicate(**pred)))
    assert kept == filter_impact(odd_store.run_filtered(spec)).shown


def test_missing_counts_nan_like_null_as_the_store_does(odd_store):
    """ "Include missing (n)" counts the objects the toggle adds back: NULL and NaN, not the infinities."""
    total, values, _kept = fr.context_counts(odd_store._con, ODD, None)
    assert (total, total - values) == (40, 2)
    facts = fr.column_facts(odd_store._con, ODD)
    assert (facts.n_rows, facts.n_missing) == (40, 2)
    only_missing = _store_shown(odd_store, [{**_pred(column=ODD), "lo": 1e9, "hi": 2e9, "include_missing": True}])
    assert only_missing == total - values


# --------------------------------------------------------------------------- row state


@pytest.fixture
def state(mean_facts):
    return fr.new_row_state(MEAN, mean_facts)


def test_nice_step_integer_float_and_flat_columns(mean_facts):
    assert fr.nice_step(mean_facts) == 1.0
    floats = fr.ColumnFacts(column="x", n_rows=2, n_values=2, lo=0.0, hi=3.7)
    assert fr.nice_step(floats) == 0.02
    assert fr.nice_step(fr.ColumnFacts(column="x", n_rows=1, n_values=1, lo=2.0, hi=2.0)) == 1.0
    assert fr.nice_step(fr.ColumnFacts(column="x", n_rows=2, n_values=2, lo=0.0, hi=1900.0)) == 10.0


def test_display_number_rounds_to_a_tenth_of_a_step():
    floats = fr.ColumnFacts(column="x", n_rows=2, n_values=2, lo=0.0, hi=3.7)
    assert fr.display_number(1.234567, floats) == 1.235
    assert fr.display_number(2.0, floats) == 2.0
    assert fr.display_number(None, floats) is None


def test_untouched_row_adds_no_clause(state):
    assert not fr.is_narrowed(state) and fr.row_predicate(state) is None
    assert fr.missing_toggle(state) == (True, True)
    assert fr.input_display(state) == ("", "")


def test_typing_a_bound_at_the_column_range_stays_untouched(state):
    assert fr.row_predicate(fr.apply_row_event(state, "min", 1)) is None
    assert fr.row_predicate(fr.apply_row_event(state, "max", 100)) is None


def test_typed_bounds_make_a_value_predicate(state):
    s = fr.apply_row_event(fr.apply_row_event(state, "min", "5"), "max", 20)
    assert fr.row_predicate(s) == _pred(lo=5.0, hi=20.0)
    assert s["preset"] == fr.CUSTOM and fr.input_display(s) == (5.0, 20.0)
    assert fr.missing_toggle(s) == (False, False)
    cleared = fr.apply_row_event(s, "min", "")
    assert fr.row_predicate(cleared) == _pred(hi=20.0)


def test_reversed_bounds_are_swapped(state):
    s = fr.apply_row_event(fr.apply_row_event(state, "min", 30), "max", 10)
    assert (s["lo"], s["hi"]) == (10.0, 30.0)


def test_percentile_preset_resolves_project_quantiles(state, mean_facts):
    s = fr.apply_row_event(state, "preset", "gt_p95")
    assert fr.row_predicate(s) == _pred(mode="percentile", lo=95.0)
    assert s["lo"] == mean_facts.quantile(95) and s["hi"] is None
    lo_shown, hi_shown = fr.input_display(s)
    assert lo_shown == fr.display_number(mean_facts.quantile(95), mean_facts) and hi_shown == ""
    iqr = fr.apply_row_event(state, "preset", "iqr")
    assert fr.row_predicate(iqr) == _pred(mode="percentile", lo=25.0, hi=75.0)
    assert fr.row_predicate(fr.apply_row_event(iqr, "preset", "all")) is None
    assert fr.row_predicate(fr.apply_row_event(iqr, "preset", "bogus")) is None


def test_typing_after_a_preset_switches_to_values_and_keeps_the_other_bound(state, mean_facts):
    s = fr.apply_row_event(fr.apply_row_event(state, "preset", "p1_99"), "min", 3)
    assert s["mode"] == "value" and s["lo"] == 3.0 and s["hi"] == mean_facts.quantile(99)


def test_brush_sets_a_value_range_in_axis_units(state):
    s = fr.apply_row_event(state, "brush", [12.34, 4.04])
    assert (s["lo"], s["hi"]) == (4.04, 12.34)
    logged = fr.apply_row_event(fr.apply_row_event(state, "log", True), "brush", [0.0, 1.0])
    assert (logged["lo"], logged["hi"]) == (None, 10.0)
    assert fr.apply_row_event(state, "brush", [None, 3]) == state


def test_missing_invert_and_log_toggles(state, store):
    s = fr.apply_row_event(fr.apply_row_event(state, "min", 10), "missing", True)
    assert fr.row_predicate(s)["include_missing"] is True and fr.missing_toggle(s) == (True, False)
    assert fr.row_predicate(fr.apply_row_event(s, "invert", True))["invert"] is True
    assert fr.apply_row_event(state, "log", True)["log"] is True
    negative = fr.new_row_state(SIGNED, fr.ColumnFacts(column=SIGNED, n_rows=2, n_values=2, lo=-2.0, hi=-1.0))
    assert fr.apply_row_event(negative, "log", True)["log"] is False
    with pytest.raises(ValueError, match="Unknown filter row event"):
        fr.apply_row_event(state, "explode", 1)


def test_state_from_predicate_restores_presets_values_and_flags(mean_facts):
    restored = fr.state_from_predicate(_pred(mode="percentile", lo=25.0, hi=75.0, invert=True), mean_facts)
    assert restored["preset"] == "iqr" and restored["invert"] is True
    assert fr.row_predicate(restored) == _pred(mode="percentile", lo=25.0, hi=75.0, invert=True)
    odd = fr.state_from_predicate(_pred(mode="percentile", lo=10.0), mean_facts)
    assert odd["preset"] == fr.CUSTOM and odd["lo"] is None  # no stored p10: shown open, still filters
    value = fr.state_from_predicate(_pred(lo=5.0, include_missing=True), mean_facts)
    assert fr.row_predicate(value) == _pred(lo=5.0, include_missing=True)


def test_footer_text_untouched_and_narrowed(state):
    assert fr.footer_text(state, 40, 40) == "Full range · not filtering (40 objects)"
    narrowed = fr.apply_row_event(state, "min", 10)
    assert fr.footer_text(narrowed, 40, 10) == "Keeps 10 of 40 (25.0%)"
    assert fr.footer_text(narrowed, 0, 0) == "Keeps 0 of 0"


def test_unparseable_typed_bound_opens_that_side(state):
    assert fr.row_predicate(fr.apply_row_event(state, "min", "abc")) is None


def test_placeholder_numbers_are_compact():
    assert fr._fmt(None) == "" and fr._fmt(123456.0) == "1.23e+05" and fr._fmt(0.5) == "0.5"
    assert fr._fmt(55749.668) == "55,750"


# --------------------------------------------------------------------------- figure


@needs_plotly
def test_mini_histogram_shades_the_range_and_colours_the_kept_bins(state):
    s = fr.apply_row_event(fr.apply_row_event(state, "min", 10), "max", 20)
    fig = fr.mini_histogram_figure(list(range(30)), [1] * 30, s)
    assert len(fig.data) == 2  # ghost project counts + context counts
    colors = fig.data[1].marker.color
    assert fr._INSIDE in colors and fr._OUTSIDE in colors
    assert len(fig.layout.shapes) == 1 and fig.layout.shapes[0].x0 == 10.0
    inverted = fr.mini_histogram_figure([1] * 30, None, fr.apply_row_event(s, "invert", True))
    assert len(inverted.data) == 1 and len(inverted.layout.shapes) == 2


@needs_plotly
def test_mini_histogram_log_axis_and_unknown_column(state):
    fig = fr.mini_histogram_figure([1] * 30, None, fr.apply_row_event(state, "log", True))
    assert list(fig.layout.xaxis.tickvals) == [0, 1] and fig.layout.xaxis.ticktext == ("1", "10")
    blank = fr.new_row_state(MEAN, fr.ColumnFacts(column=MEAN, n_rows=0, n_values=0, lo=None, hi=None))
    assert fr.mini_histogram_figure([0] * 30, None, blank).layout.xaxis.visible is False
    untouched = fr.mini_histogram_figure([1] * 30, [1] * 30, state)
    assert len(untouched.data) == 1 and len(untouched.layout.shapes) == 0
    # a non-positive bound on a log axis is drawn at the axis start
    clipped = fr.mini_histogram_figure([1] * 30, None, {**state, "log": True, "mode": "value", "lo": -1.0, "hi": 5.0})
    assert clipped.layout.shapes[0].x0 == 0.0


# --------------------------------------------------------------------------- adapter


@dataclass(frozen=True)
class _SpecV2:
    scene: str | None = None
    numeric: tuple = ()


def test_strip_numeric_handles_v1_v2_and_non_dataclasses():
    v1 = FilterSpec(scene="S0", numeric_ranges=((MEAN, 1.0, 2.0),))
    assert fr.strip_numeric(v1) == FilterSpec(scene="S0")
    assert fr.strip_numeric(_SpecV2(scene="S1", numeric=(1,))) == _SpecV2(scene="S1")
    assert (
        fr.strip_numeric(None) is None and fr.strip_numeric("x") == "x" and fr.strip_numeric(FilterSpec) is FilterSpec
    )


@needs_dash
def test_wiring_from_ctx_drops_own_inputs_and_builds_the_context(store):
    from dash import Input

    ctx = SimpleNamespace(
        store=store,
        filter_inputs=(("scene", Input("scene", "value")), ("own", Input(fr.fr_id("spec", "dvfr"), "data"))),
        filter_spec_fn=lambda values: FilterSpec(scene=values.get("scene"), numeric_ranges=((MEAN, 0.0, 1.0),)),
        filter_reset_inputs=[Input("reset", "n_clicks")],
    )
    wiring = fr.wiring_from_ctx(ctx)
    assert [name for name, _ in wiring.filter_inputs] == ["scene"] and len(wiring.reset_inputs) == 1
    where, params = wiring.context({"scene": "S1"})
    assert _count(store, where, params) == 20  # the spec's numeric range was stripped
    assert wiring.token() == (id(store), None)
    con = wiring.connection()
    try:
        assert con.execute("SELECT COUNT(*) FROM merged").fetchone()[0] == N
    finally:
        con.close()
    assert set(wiring.columns()) >= {MEAN, VOL}


def test_wiring_token_changes_with_a_swap_that_reuses_the_store_id():
    """FU-20: the facts cache was keyed on the inner store's ``id`` alone, and a rebuilt store can
    reuse the freed one's id, so a row added after a swap read the old store's range and percentiles."""
    # The launcher's _StoreProxy: the live store in ``_store``, its swaps counted in ``generation``.
    inner = object()
    proxy = SimpleNamespace(_store=inner, generation=0)
    wiring = fr.RowsWiring(store=proxy)
    before = wiring.token()
    proxy.generation += 1  # a swap to a new store at the old one's address
    assert wiring.token() != before
    assert wiring.token() == (id(inner), 1)


def test_wiring_context_falls_back_to_unfiltered_when_the_spec_fn_fails(store):
    def broken(values):
        raise KeyError("scene")

    wiring = fr.RowsWiring(store=store, spec_fn=broken)
    assert wiring.context({}) == ("", [])
    assert fr.RowsWiring(store=store).context({}) == ("", [])


def test_jobs_return_fast_results_and_poll_slow_ones():
    jobs = fr._Jobs(workers=1, keep=2)
    assert jobs.run("a", lambda: 1, wait=1) == (True, 1)
    gate = threading.Event()
    assert jobs.run("slow", lambda: gate.wait(5) and 2, wait=0.01) == (False, None)
    gate.set()
    deadline = time.time() + 5
    while time.time() < deadline and not jobs.run("slow", lambda: 0, wait=0.1)[0]:
        pass
    assert jobs.run("slow", lambda: 0, wait=0.1) == (True, 2)
    jobs.run("c", lambda: 3, wait=1)
    assert "a" not in jobs._futures  # the oldest entry was evicted


def test_jobs_raise_a_failure_then_retry_it():
    jobs = fr._Jobs(workers=1)

    def boom():
        raise RuntimeError("store closed")

    with pytest.raises(RuntimeError, match="store closed"):
        jobs.run("k", boom, wait=1)
    assert jobs.run("k", lambda: "ok", wait=1) == (True, "ok")


# --------------------------------------------------------------------------- components and callbacks


def _find(component, comp_id):
    if getattr(component, "id", None) == comp_id:
        return component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and hasattr(child, "to_plotly_json"):
            found = _find(child, comp_id)
            if found is not None:
                return found
    return None


@needs_dash
def test_filter_row_has_typed_inputs_presets_toggles_and_remove(state):
    s = fr.apply_row_event(state, "preset", "iqr")
    row = fr.filter_row("dvfr", s, label="Mean intensity")
    rid = {"col": MEAN}
    for kind in ("min", "max", "preset", "hist", "missing", "invert", "log", "remove", "state", "tick", "foot"):
        assert _find(row, fr.fr_id(kind, "dvfr", **rid)) is not None, kind
    assert _find(row, fr.fr_id("preset", "dvfr", **rid)).value == "iqr"
    assert _find(row, fr.fr_id("state", "dvfr", **rid)).data["mode"] == "percentile"
    assert _find(row, fr.fr_id("min", "dvfr", **rid)).allowDecimal is False  # integer column
    remove = _find(row, fr.fr_id("remove", "dvfr", **rid))
    assert remove.to_plotly_json()["props"]["aria-label"] == f"Remove the {MEAN} filter"


@needs_dash
def test_filter_rows_block_and_components():
    block = fr.components(None)[0]
    assert block.id == fr.fr_id("block", "dvfr")
    assert _find(block, fr.fr_id("spec", "dvfr")).data == []
    assert _find(block, fr.fr_id("restore", "dvfr")).data == {}  # not None: see filter_rows()
    assert _find(block, fb.fb_id("picked", "dvfr")) is not None
    # The category filter rows: an add button, their container and their published predicates.
    assert _find(block, fr.fr_id("cadd", "dvfr")) is not None
    assert _find(block, fr.fr_id("crows", "dvfr")).children == []
    assert _find(block, fr.fr_id("cspec", "dvfr")).data == []
    assert _find(fr.filter_rows("x", with_categories=False), fr.fr_id("cadd", "x")) is None


def test_category_columns_leave_the_picker_columns_to_the_pickers():
    cols = ["scene_id", "scene_key", "dataset_id", "predicted_class", "Metadata_Well", "position"]
    assert fr.category_columns(cols) == ["predicted_class", "Metadata_Well"]


def test_find_merge_column_and_category_predicates():
    assert fr.find_merge_column(["vol", "gpu_MergeScore_C0"]) == "gpu_MergeScore_C0"
    assert fr.find_merge_column(["vol"]) is None
    assert fr.is_category_predicate({"column": "c", "values": ["a"]})
    assert not fr.is_category_predicate(_pred(lo=1.0))
    assert fr.category_row_state("c", [1, "b"], 1) == {"column": "c", "values": ["1", "b"], "exclude": True}
    assert fr.category_row_state() == {"column": None, "values": [], "exclude": False}


@needs_dash
def test_category_row_has_a_column_values_exclude_and_remove():
    state = fr.category_row_state("predicted_class", ["G1"], True)
    row = fr.category_row("dvfr", "k1", state, columns=["predicted_class"], values=["G1", "S"])
    rid = {"key": "k1"}
    for kind in ("crow", "ccol", "cvals", "cexclude", "cremove", "cstate"):
        assert _find(row, fr.fr_id(kind, "dvfr", **rid)) is not None, kind
    assert _find(row, fr.fr_id("cvals", "dvfr", **rid)).value == ["G1"]
    assert _find(row, fr.fr_id("cvals", "dvfr", **rid)).placeholder == "Values to drop"
    assert _find(row, fr.fr_id("cexclude", "dvfr", **rid)).checked is True
    assert _find(row, fr.fr_id("cstate", "dvfr", **rid)).data == state


@needs_dash
def test_initial_rows_are_untouched_feature_rows(store):
    rows = fr.initial_rows(store, "dvfr", [MEAN])
    assert [r.id for r in rows] == [fr.fr_id("row", "dvfr", col=MEAN)]
    state = _find(rows[0], fr.fr_id("state", "dvfr", col=MEAN)).data
    assert fr.row_predicate(state) is None
    assert fr.initial_rows(store, "dvfr", []) == []


def _rows_app(store):
    from dash import Dash, Input

    app = Dash(__name__)
    ctx = SimpleNamespace(
        store=store,
        filter_inputs=(("scene", Input("scene", "value")),),
        filter_spec_fn=lambda values: FilterSpec(scene=values.get("scene") or None),
        filter_reset_inputs=(Input("reset", "n_clicks"),),
    )
    fr.register(app, ctx)
    return app


def _callback(app, *parts):
    # The rows register on Dash's global registry, like every dashboard module.
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if all(p in k for p in parts))
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _call(fn, trigger_id, prop, value, *args):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    prop_id = f"{json.dumps(trigger_id, sort_keys=True) if isinstance(trigger_id, dict) else trigger_id}.{prop}"
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@needs_dash
def test_register_wires_the_feature_browser_too(store):
    from dash._callback import GLOBAL_CALLBACK_MAP

    _rows_app(store)
    assert any('"dvfb-results"' in k for k in GLOBAL_CALLBACK_MAP)
    assert any('"dvfr-spec"' in k for k in GLOBAL_CALLBACK_MAP)
    assert any('"dvfr-cspec"' in k for k in GLOBAL_CALLBACK_MAP)


@needs_dash
def test_rows_callback_adds_removes_restores_and_resets(store):
    from dash import no_update

    app = _rows_app(store)
    rows = _callback(app, '"dvfr-rows"')
    block = fr.fr_id("block", "dvfr")
    picked_id = fb.fb_id("picked", "dvfr")
    added = _call(
        rows, picked_id, "data", {"column": MEAN, "n": 1}, {"column": MEAN, "n": 1}, [], None, None, [], block
    )
    ops = added.to_plotly_json()["operations"]
    assert ops[0]["operation"] == "Append" and ops[0]["params"]["value"].id == fr.fr_id("row", "dvfr", col=MEAN)
    present = [fr.fr_id("state", "dvfr", col=MEAN), fr.fr_id("state", "dvfr", col=VOL)]
    again = _call(
        rows, picked_id, "data", {"column": MEAN, "n": 2}, {"column": MEAN, "n": 2}, [], None, None, present, block
    )
    assert again is no_update  # already a row

    remove_id = fr.fr_id("remove", "dvfr", col=VOL)
    removed = _call(rows, remove_id, "n_clicks", 1, None, [None, 1], None, None, present, block)
    assert removed.to_plotly_json()["operations"][0]["operation"] == "Delete"
    assert removed.to_plotly_json()["operations"][0]["location"] == [1]
    assert _call(rows, remove_id, "n_clicks", None, None, [None, None], None, None, present, block) is no_update

    restore_id = fr.fr_id("restore", "dvfr")
    saved = [_pred(mode="percentile", lo=25.0, hi=75.0), {**_pred(lo=20.0), "column": VOL}]
    rebuilt = _call(rows, restore_id, "data", saved, None, [], saved, None, [], block)
    assert [r.id["col"] for r in rebuilt] == [MEAN, VOL]
    assert _call(rows, restore_id, "data", None, None, [], None, None, [], block) is no_update

    assert _call(rows, "reset", "n_clicks", 1, None, [], None, 1, present, block) == []
    assert _call(rows, "reset", "n_clicks", None, None, [], None, None, present, block) is no_update


@needs_dash
def test_edit_callback_applies_events_and_echoes_the_inputs(store, state):
    from dash import no_update

    app = _rows_app(store)
    edit = _callback(app, '"dvfr-state"}.data', '"dvfr-min"}.value')
    rid = {"col": MEAN}
    out = _call(
        edit, fr.fr_id("preset", "dvfr", **rid), "value", "gt_p95", "", "", "gt_p95", True, False, False, None, state
    )
    new, lo_shown, hi_shown, preset, checked, disabled = out
    assert fr.row_predicate(new)["mode"] == "percentile" and hi_shown == "" and preset == "gt_p95"
    assert (checked, disabled) == (False, False)
    out = _call(edit, fr.fr_id("min", "dvfr", **rid), "value", 12, 12, "", "gt_p95", False, False, False, None, new)
    assert out[0]["mode"] == "value" and out[3] is None  # a typed bound shows no preset
    brush = {"range": {"x": [5.0, 9.0]}}
    out = _call(
        edit, fr.fr_id("hist", "dvfr", **rid), "selectedData", brush, "", "", "all", True, False, False, brush, state
    )
    assert (out[0]["lo"], out[0]["hi"]) == (5.0, 9.0)
    assert (
        _call(
            edit, fr.fr_id("hist", "dvfr", **rid), "selectedData", None, "", "", "all", True, False, False, None, state
        )
        == (no_update,) * 6
    )
    assert (
        _call(edit, fr.fr_id("min", "dvfr", **rid), "value", 3, 3, "", "all", True, False, False, None, None)
        == (no_update,) * 6
    )


@needs_dash
def test_spec_callback_publishes_only_active_rows(store, state):
    app = _rows_app(store)
    spec = _callback(app, '"dvfr-spec"}.data')
    narrowed = fr.apply_row_event(state, "min", 10)
    assert spec([state, narrowed, None]) == [_pred(lo=10.0)]


@needs_dash
def test_render_callback_counts_in_the_leave_one_out_context(store, state):
    from dash import no_update

    app = _rows_app(store)
    render = _callback(app, '"dvfr-hist"}.figure')
    narrowed = fr.apply_row_event(state, "min", 10)
    other = {**_pred(hi=30.0), "column": VOL}
    fig, foot, label, tick_disabled = render(narrowed, 0, "S0", [_pred(lo=10.0), other])
    ctx_n = _count(store, f"scene_key = 'S0' AND \"{VOL}\" <= 30")
    kept = _count(store, f'scene_key = \'S0\' AND "{VOL}" <= 30 AND "{MEAN}" >= 10')
    assert foot.startswith(f"Keeps {kept} of {ctx_n}") and tick_disabled is True
    missing = _count(store, f'scene_key = \'S0\' AND "{VOL}" <= 30 AND "{MEAN}" IS NULL')
    assert label == f"Include missing ({missing:,})"
    assert len(fig.data) == 2  # context differs from the project: ghost bars shown
    assert render(None, 0, None, []) == (no_update, no_update, no_update, True)


@needs_dash
@pytest.mark.parametrize("rows_in_context", [False, True])
def test_render_callback_takes_the_qc_median_over_the_other_rows(store, state, rows_in_context):
    """W2-64: a QC rule's median was taken before the other rows narrowed the context.

    The context stripped every numeric row, compiled the QC clause over what was left,
    then ANDed the other rows on: with the size rule on, row MEAN's histogram and footer
    counted objects the shared view (QC median over the narrowed rows) hides. VOL in S0
    is 10..29; the VOL row keeps <= 20 (median 15), so the 1.2x rule also hides 19 and 20.
    """
    from dash import Dash, Input

    from bfs2.analytics.store_filters import NumericPredicate, QCPredicate

    qc = (QCPredicate(flag="size_outlier", factor=1.2, column=VOL, direction="above"),)
    narrowed = fr.apply_row_event(state, "min", 5)
    own, other = _pred(lo=5.0), {**_pred(hi=20.0), "column": VOL}

    def spec_fn(values):
        # In the dashboard the filter state carries every row's predicate (own included).
        rows = (NumericPredicate(**own), NumericPredicate(**other)) if rows_in_context else ()
        return FilterSpec(scene=values.get("scene") or None, numeric=rows, qc=qc)

    ctx = SimpleNamespace(
        store=store,
        filter_inputs=(("scene", Input("scene", "value")),),
        filter_spec_fn=spec_fn,
        filter_rows_in_context=rows_in_context,
    )
    app = Dash(__name__)
    fr.register(app, ctx)
    render = _callback(app, '"dvfr-hist"}.figure')
    _fig, foot, _label, _tick = render(narrowed, 0, "S0", [own, other])
    where, params = store._where(FilterSpec(scene="S0", numeric=(NumericPredicate(**other),), qc=qc))
    ctx_n = _count(store, where, params)
    kept = _count(store, f'({where}) AND "{MEAN}" >= 5', params)
    assert (ctx_n, kept) == (9, 4)  # objects 0..8 (MEAN 5..8 kept); 11 and 5 before
    assert foot.startswith(f"Keeps {kept} of {ctx_n}")


@needs_dash
def test_render_callback_polls_a_slow_query_then_reports_errors(store, state, monkeypatch):
    app = _rows_app(store)
    render = _callback(app, '"dvfr-hist"}.figure')
    monkeypatch.setattr(fr, "_JOBS", SimpleNamespace(run=lambda key, fn, wait=0: (False, None)))
    fig, foot, _, tick_disabled = render(state, 0, None, [])
    assert foot == "Computing…" and tick_disabled is False

    def broken(key, fn, wait=0):
        raise RuntimeError("connection closed")

    monkeypatch.setattr(fr, "_JOBS", SimpleNamespace(run=broken))
    _, foot, _, tick_disabled = render(state, 0, None, [])
    assert "connection closed" in foot and tick_disabled is True


@needs_dash
def test_category_rows_callback_adds_removes_restores_and_resets(store):
    from dash import no_update

    app = _rows_app(store)
    rows = _callback(app, '"dvfr-crows"}.children')
    block = fr.fr_id("block", "dvfr")
    added = _call(rows, fr.fr_id("cadd", "dvfr"), "n_clicks", 1, 1, [], None, None, [], block)
    ops = added.to_plotly_json()["operations"]
    assert ops[0]["operation"] == "Append" and ops[0]["params"]["value"].id["type"] == "dvfr-crow"
    present = [fr.fr_id("cstate", "dvfr", key="a"), fr.fr_id("cstate", "dvfr", key="b")]
    remove_b = fr.fr_id("cremove", "dvfr", key="b")
    removed = _call(rows, remove_b, "n_clicks", 1, None, [None, 1], None, None, present, block)
    assert removed.to_plotly_json()["operations"][0]["location"] == [1]
    # A row mounting reports its remove button with no click; an unknown key is ignored.
    assert _call(rows, remove_b, "n_clicks", None, None, [], None, None, present, block) is no_update
    remove_z = fr.fr_id("cremove", "dvfr", key="z")
    assert _call(rows, remove_z, "n_clicks", 1, None, [], None, None, present, block) is no_update
    restore = [_pred(lo=1.0), {"column": "scene_id", "values": ["S1"], "exclude": True}]
    rebuilt = _call(rows, fr.fr_id("restore", "dvfr"), "data", restore, None, [], restore, None, [], block)
    assert len(rebuilt) == 1 and rebuilt[0].id["type"] == "dvfr-crow"
    key = rebuilt[0].id["key"]
    assert _find(rebuilt[0], fr.fr_id("cexclude", "dvfr", key=key)).checked is True
    assert _call(rows, fr.fr_id("restore", "dvfr"), "data", None, None, [], None, None, [], block) is no_update
    assert _call(rows, fr.fr_id("restore", "dvfr"), "data", {}, None, [], {}, None, [], block) is no_update
    assert _call(rows, "reset", "n_clicks", 1, None, [], None, 1, present, block) == []


@needs_dash
def test_category_edit_resets_the_values_on_a_new_column(store):
    from dash import no_update

    app = _rows_app(store)
    edit = _callback(app, '"dvfr-cstate"}.data', '"dvfr-cvals"}.value')
    col_id, vals_id = fr.fr_id("ccol", "dvfr", key="k"), fr.fr_id("cvals", "dvfr", key="k")
    state = fr.category_row_state()
    new, options, values, placeholder = _call(edit, col_id, "value", "scene_id", "scene_id", [], False, state)
    assert new == fr.category_row_state("scene_id") and values == []
    assert [o["value"] for o in options] == ["S0", "S1"] and placeholder == "Values to keep"
    # The same column again changes nothing but the placeholder.
    assert _call(edit, col_id, "value", "scene_id", "scene_id", [], False, new)[:3] == (no_update,) * 3
    picked = _call(edit, vals_id, "value", ["S1"], "scene_id", ["S1"], True, new)
    assert picked[0] == fr.category_row_state("scene_id", ["S1"], True) and picked[3] == "Values to drop"
    assert _call(edit, "nothing", "value", None, None, None, None, None) == (no_update,) * 4


@needs_dash
def test_category_spec_publishes_only_rows_with_values(store):
    app = _rows_app(store)
    spec = _callback(app, '"dvfr-cspec"}.data')
    full = fr.category_row_state("scene_id", ["S1"])
    assert spec([fr.category_row_state("scene_id"), full, None]) == [full]


@needs_dash
def test_rows_read_each_other_as_a_state_when_the_context_carries_them(store):
    from dash import Dash, Input
    from dash._callback import GLOBAL_CALLBACK_MAP

    ctx = SimpleNamespace(
        store=store,
        filter_inputs=(("state", Input("state", "data")),),
        filter_spec_fn=lambda values: FilterSpec(),
        filter_rows_in_context=True,
    )
    wiring = fr.wiring_from_ctx(ctx)
    assert wiring.spec_in_context is True and wiring.category_columns() == []
    assert wiring.category_values("scene_id") == ["S0", "S1"]
    fr.register(Dash(__name__), ctx)
    key = next(k for k in reversed(list(GLOBAL_CALLBACK_MAP)) if '"dvfr-hist"}.figure' in k)
    states = [f"{d['id']}.{d['property']}" for d in GLOBAL_CALLBACK_MAP[key]["state"]]
    assert '{"pid":["MATCH"],"type":"dvfr-spec"}.data' in states
