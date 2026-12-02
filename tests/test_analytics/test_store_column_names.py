"""Column names the Data Viewer must handle as they are: a space, a double quote, a unicode letter, a hyphen.

A plate-map header such as ``Compound Name`` reaches a features table as
``Metadata_Compound Name``. ``categorical_columns()`` offers such a column, so the category
filter, Color by, the distribution charts and the feature filter rows must accept it: a name
is checked against the table's own columns and interpolated quoted, never refused for its
characters. A name that is not a column (an injected ``x" ; DROP ...``) is refused and runs
nothing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.store_filters import (
    CategoricalPredicate,
    FilterSpec,
    NumericPredicate,
    StoreFiltersMixin,
    _q,
    relation_column,
    require_columns,
)
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard import filter_rows as fr

pytestmark = pytest.mark.unit

duckdb = pytest.importorskip("duckdb")

CATEGORIES = ["Metadata_Compound Name", 'Metadata_Say "hi"', "Metadata_Dosé", "Metadata_cell-line"]
NUMERIC = ["gpu feat x", 'gpu "q" mean', "gpu_intensité", "gpu-area"]
INJECTED = 'x" ; DROP TABLE merged; --'
N = 8


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> TrackDataStore:
    root: Path = tmp_path_factory.mktemp("names")
    (root / "features").mkdir()
    frame = pd.DataFrame(
        {
            "scene_id": ["S0"] * 4 + ["S1"] * 4,
            "timepoint": [0] * N,
            "object_id": list(range(1, N + 1)),
            "gpu_volume_um3_C0": [10.0 * (i + 1) for i in range(N)],
            **{c: ["a", "b"] * (N // 2) for c in CATEGORIES},
            **{c: [float(i) for i in range(N)] for c in NUMERIC},
        }
    )
    frame.to_parquet(root / "features" / "features.parquet")
    out = TrackDataStore(discover_sources(root), use_cache=False)
    yield out
    out.close()


def _rows(store: TrackDataStore) -> int:
    return store._con.execute("SELECT COUNT(*) FROM merged").fetchone()[0]


# --------------------------------------------------------------------------- helpers


def test_q_doubles_quotes_and_refuses_an_empty_name():
    assert _q("Metadata_Compound Name") == '"Metadata_Compound Name"'
    assert _q('a"b') == '"a""b"'
    for bad in ("", "a\x00b", None):
        with pytest.raises(ValueError, match="Invalid column name"):
            _q(bad)  # type: ignore[arg-type]


def test_require_columns_checks_membership_not_characters():
    require_columns(["a b", 'c"d'], ["a b", 'c"d', "e"])
    with pytest.raises(ValueError, match=r"Invalid column name\(s\) \['zz'\]: not in the merged table \(2 columns\)"):
        require_columns(["a b", "zz", "zz"], ["a b", "e"])
    with pytest.raises(ValueError, match="not in the objects table"):
        require_columns(["zz"], [], relation="objects")


def test_relation_column_quotes_a_column_the_relation_has(store):
    assert relation_column(store._con, 'Metadata_Say "hi"') == '"Metadata_Say ""hi"""'
    with pytest.raises(ValueError, match="Invalid column name"):
        relation_column(store._con, INJECTED)
    # The relation is a bound parameter too: a name holding SQL is just a table with no columns.
    with pytest.raises(ValueError, match=r"not in the merged; DROP TABLE merged table \(0 columns\)"):
        relation_column(store._con, "object_id", relation="merged; DROP TABLE merged")
    assert _rows(store) == N


def test_require_columns_skips_the_schema_for_no_names():
    class Host(StoreFiltersMixin):
        def all_columns(self) -> list[str]:
            raise AssertionError("no column to check, so the schema is not read")

    Host()._require_columns([])


# --------------------------------------------------------------------------- the store


def test_the_store_builds_and_offers_every_name(store):
    assert set(CATEGORIES + NUMERIC) <= set(store.all_columns())
    assert set(CATEGORIES) <= set(store.categorical_columns())
    assert set(NUMERIC) <= set(store.numeric_feature_columns())


@pytest.mark.parametrize("column", CATEGORIES)
def test_category_filter_and_values(store, column):
    assert store.category_values(column) == ["a", "b"]
    spec = FilterSpec(categorical=(CategoricalPredicate(column, ("a",)),))
    rows = store.get_object_rows([column], spec=spec)
    assert len(rows) == N // 2 and set(rows[column]) == {"a"}
    legacy = store.get_object_rows([column], spec=FilterSpec(classes=("b",), classes_column=column))
    assert set(legacy[column]) == {"b"}
    # The impact counts read a copy of the referenced columns: the quoted name must survive that.
    assert store.filter_impacts(spec) == {f"categorical:{column}": N // 2}
    facts = store.column_facts(column)[column]
    assert (facts.n_rows, facts.n_distinct) == (N, 2)


@pytest.mark.parametrize("column", CATEGORIES)
def test_color_by_distribution(store, column):
    dist = store.get_feature_distribution("gpu_volume_um3_C0", extra_cols=(column,))
    assert dist[column].value_counts().to_dict() == {"a": N // 2, "b": N // 2}
    for kind in ("box", "histogram", "violin"):
        agg = store.get_distribution_aggregate("gpu_volume_um3_C0", kind, color_by=column)
        assert (agg.split_by, agg.group_values, agg.n_rows) == (column, ("a", "b"), N)
    proportions = store.get_class_proportions(class_col=column, x="scene_key")
    assert set(proportions["category"]) == {"a", "b"}


@pytest.mark.parametrize("column", NUMERIC)
def test_numeric_filter_row(store, column):
    spec = FilterSpec(numeric=(NumericPredicate(column, lo=2.0, hi=5.0),))
    assert len(store.get_object_rows([column], spec=spec)) == 4
    pct = FilterSpec(numeric=(NumericPredicate(column, lo=50.0, mode="percentile"),))
    assert len(store.get_object_rows([column], spec=pct)) == N // 2
    assert len(store.get_object_rows([column], spec=FilterSpec(numeric_ranges=((column, 0.0, 1.0),)))) == 2
    assert store.column_range(column) == (0.0, float(N - 1))
    assert store.column_median(column) == pytest.approx(3.5)
    assert store.summary_stats(column)["mean"] == pytest.approx(3.5)
    page = store.get_table_page([column, "object_id"], order_by=column, desc=True, limit=2)
    assert list(page[column]) == [float(N - 1), float(N - 2)]
    # The rail's feature filter rows run their own SQL over the same relation.
    con = store._con.cursor()
    try:
        facts = fr.column_facts(con, column)
        assert (facts.n_rows, facts.lo, facts.hi) == (N, 0.0, float(N - 1))
        assert sum(fr.histogram_counts(con, facts)) == N
        pred = {"column": column, "lo": 2.0, "hi": 5.0, "mode": "value", "include_missing": False, "invert": False}
        assert fr.context_counts(con, column, pred) == (N, N, 4)
        where, params = store._where(FilterSpec(numeric=(NumericPredicate(**pred),)))
        assert con.execute(f"SELECT COUNT(*) FROM merged WHERE {where}", params).fetchone()[0] == 4
    finally:
        con.close()


def test_embedding_rows_carry_named_features_and_colour_columns(store):
    for unit in ("object", "site"):
        frame, n_total = store.embedding_frame(NUMERIC, unit=unit, extra_columns=CATEGORIES)
        assert set(NUMERIC + CATEGORIES) <= set(frame.columns)
        assert n_total == (N if unit == "object" else 2)


def test_size_outlier_on_a_named_column(store):
    column = NUMERIC[1]
    spec = FilterSpec(outlier_col=column, outlier_factor=1.5, qc_invert=True)
    assert set(store.get_object_rows([column], spec=spec)[column]) == {6.0, 7.0}
    assert set(store.export_outlier_rows(column, 1.5)["value"]) == {6.0, 7.0}


# --------------------------------------------------------------------------- an injected name


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.category_values(INJECTED),
        lambda s: s.column_range(INJECTED),
        lambda s: s.column_median(INJECTED),
        lambda s: s.summary_stats(INJECTED),
        lambda s: s.get_object_rows([INJECTED]),
        lambda s: s.get_table_page(["object_id"], order_by=INJECTED),
        lambda s: s.get_feature_distribution(INJECTED),
        lambda s: s.get_distribution_aggregate("gpu_volume_um3_C0", "box", color_by=INJECTED),
        lambda s: s.get_class_proportions(class_col=INJECTED),
        lambda s: s._where(FilterSpec(categorical=(CategoricalPredicate(INJECTED, ("a",)),))),
        lambda s: s._where(FilterSpec(numeric=(NumericPredicate(INJECTED, lo=1.0),))),
        lambda s: s._where(FilterSpec(classes=("a",), classes_column=INJECTED)),
        lambda s: s._where(FilterSpec(numeric_ranges=((INJECTED, 0.0, 1.0),))),
        lambda s: s._where(FilterSpec(outlier_col=INJECTED, outlier_factor=2.0)),
        lambda s: s.embedding_frame(["gpu feat x"], extra_columns=[INJECTED]),
        lambda s: fr.column_facts(s._con, INJECTED),
        lambda s: fr.context_counts(s._con, INJECTED, None),
        lambda s: fr.histogram_counts(s._con, fr.ColumnFacts(column=INJECTED, n_rows=1, n_values=1, lo=0.0, hi=1.0)),
    ],
)
def test_an_injected_name_is_refused_and_runs_nothing(store, call):
    with pytest.raises(ValueError, match="not in the merged table"):
        call(store)
    assert _rows(store) == N


def test_a_features_column_named_like_sql_is_one_column(tmp_path):
    """A table column whose name holds SQL is selected as that one column, never run."""
    (tmp_path / "features").mkdir()
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1], INJECTED: [1.5]}).to_parquet(
        tmp_path / "features" / "features.parquet"
    )
    store = TrackDataStore(discover_sources(tmp_path), use_cache=False)
    try:
        assert INJECTED in store.all_columns()
        assert store.get_object_rows([INJECTED])[INJECTED].tolist() == [1.5]
    finally:
        store.close()
