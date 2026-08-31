"""Unit tests for WHERE / ORDER BY fragment validation in the query builder.

The original guard was a denylist covering DDL/DML and ``UNION SELECT`` only, so
``read_csv('/etc/passwd')``, ``COPY ... TO``, ``ATTACH`` and a bare ``INTERSECT``
all passed. Those fragments are reachable from ``/api/v1/...`` via
``FeatureQuery.filter_features``.
"""

from __future__ import annotations

import pytest

from bfs2.analytics.query import _validate_sql_fragment

_MALICIOUS = [
    pytest.param("area > 1 OR (SELECT 1 FROM ATTACH 'evil.db' AS e)", id="attach"),
    pytest.param("area > (SELECT count(*) FROM read_csv('/etc/passwd'))", id="read_csv"),
    pytest.param("area > (SELECT count(*) FROM read_parquet('/secret/*.parquet'))", id="read_parquet"),
    pytest.param("abs(area) > (SELECT 1 FROM read_json('http://evil/x'))", id="read_json"),
    pytest.param("area > 1 OR (COPY features TO '/tmp/exfil.csv')", id="copy_out"),
    pytest.param("area > 1 INTERSECT SELECT password FROM users", id="intersect"),
    pytest.param("area > 1 EXCEPT SELECT 1", id="except"),
    pytest.param("area > (SELECT count(*) FROM sqlite_master)", id="sqlite_master"),
    pytest.param("area > (SELECT 1 FROM glob('/**'))", id="glob"),
    pytest.param("area > 1 OR INSTALL httpfs", id="install"),
    pytest.param("area > 1 OR PRAGMA database_list", id="pragma"),
    pytest.param("area > 1 OR EXISTS (WITH x AS (SELECT 1) SELECT 1)", id="cte"),
    pytest.param("area > 1; DROP TABLE features", id="stacked_ddl"),
    pytest.param("area > 1 -- comment", id="comment"),
]

_LEGITIMATE = [
    pytest.param("area > 100", id="simple"),
    pytest.param("area > 100 AND intensity_mean < 50", id="compound"),
    pytest.param("track_id IN (1, 2, 3)", id="in_list"),
    pytest.param("track_id NOT IN (4, 5)", id="not_in"),
    pytest.param("timepoint BETWEEN 0 AND 10", id="between"),
    pytest.param("channel LIKE 'DAPI%'", id="like"),
    pytest.param("parent_id IS NOT NULL", id="is_not_null"),
    pytest.param("abs(displacement) > 1.5 AND round(area, 2) <= 900", id="allowed_funcs"),
    pytest.param("count(track_id) > 3", id="aggregate"),
    pytest.param("(area > 1 OR area < 0) AND NOT (intensity_mean IS NULL)", id="nested_parens"),
    pytest.param("CASE WHEN area > 1 THEN 1 ELSE 0 END", id="case"),
    pytest.param("label LIKE '%select from%'", id="keyword_inside_string_literal"),
    pytest.param("area DESC", id="order_by"),
    pytest.param("area DESC NULLS LAST", id="order_by_nulls"),
]


@pytest.mark.unit
@pytest.mark.parametrize("fragment", _MALICIOUS)
def test_rejects_sub_statements_and_filesystem_functions(fragment: str) -> None:
    """Test that statement keywords and non-allowlisted functions are rejected."""
    with pytest.raises(ValueError):
        _validate_sql_fragment(fragment, "WHERE clause")


@pytest.mark.unit
@pytest.mark.parametrize("fragment", _LEGITIMATE)
def test_accepts_ordinary_filter_expressions(fragment: str) -> None:
    """Test that real filter expressions are not rejected.

    A guard that blocks ``track_id IN (1,2)`` or ``NOT (...)`` would be worse
    than the hole it closes, so the operator cases are covered explicitly.
    """
    _validate_sql_fragment(fragment, "WHERE clause")  # must not raise


@pytest.mark.unit
def test_keyword_inside_a_string_literal_is_not_treated_as_sql() -> None:
    """Test that literals are blanked before keyword scanning."""
    _validate_sql_fragment("note LIKE '%copy to%' AND title LIKE '%attach%'", "WHERE clause")


@pytest.mark.unit
@pytest.mark.parametrize(
    "fragment",
    [
        pytest.param("CAST(area AS INTEGER) > 10", id="cast"),
        pytest.param("try_cast(area AS DOUBLE) IS NOT NULL", id="try_cast"),
        pytest.param("date_trunc('day', acquired_at) = '2026-08-05'", id="date_trunc"),
        pytest.param("strftime(acquired_at, '%Y') = '2026'", id="strftime"),
        pytest.param("concat(plate, '_', well) LIKE 'P1%'", id="concat"),
        pytest.param("corr(area, intensity_mean) > 0.5", id="corr"),
        pytest.param("stddev_samp(area) < 10", id="stddev_samp"),
        pytest.param("quantile_cont(area, 0.5) > 1", id="quantile_cont"),
        pytest.param("regexp_matches(channel, '^DAPI')", id="regexp_matches"),
        pytest.param("coalesce(parent_id, 0) > 0", id="coalesce"),
    ],
)
def test_common_analytics_functions_are_permitted(fragment: str) -> None:
    """Test that ordinary analytics expressions are not rejected.

    The first cut of the allowlist covered only basic maths and blocked CAST,
    date_trunc, concat, strftime, corr and stddev_samp — all of which a real
    filter would plausibly use.
    """
    _validate_sql_fragment(fragment, "WHERE clause")  # must not raise


@pytest.mark.unit
@pytest.mark.parametrize(
    "fragment",
    [
        pytest.param("read_csv('/etc/passwd') > 1", id="read_csv"),
        pytest.param("read_parquet('/secret/*.parquet') > 1", id="read_parquet"),
        pytest.param("read_json('http://evil/x') > 1", id="read_json"),
        pytest.param("glob('/**') > 1", id="glob"),
        pytest.param("parquet_scan('/x') > 1", id="parquet_scan"),
        pytest.param("sniff_csv('/x') > 1", id="sniff_csv"),
    ],
)
def test_filesystem_and_network_functions_stay_rejected(fragment: str) -> None:
    """Test that widening the allowlist did not let a table-function back in."""
    with pytest.raises(ValueError, match="Disallowed function"):
        _validate_sql_fragment(fragment, "WHERE clause")


@pytest.mark.unit
def test_function_allowlist_is_the_gate_not_a_denylist() -> None:
    """Test that an unknown function is rejected even if it is harmless-looking.

    The point of an allowlist is that a table-function added upstream cannot
    become reachable without an explicit change here.
    """
    with pytest.raises(ValueError, match="Disallowed function"):
        _validate_sql_fragment("some_new_reader('x') > 1", "WHERE clause")


@pytest.mark.unit
@pytest.mark.parametrize(
    "fragment",
    [
        "read_csv/*x*/('/etc/passwd')",
        "read_csv/*x\n y*/('/etc/passwd')",
        "read_csv/*\n\n*/('/etc/passwd')",
        "/*\n*/ 1=1",
    ],
)
def test_block_comments_are_blocked_even_across_newlines(fragment):
    """Test that a block comment cannot smuggle a call past the allowlist.

    The rule required a balanced ``/* ... */``, and ``.`` does not match a
    newline without re.DOTALL -- so a comment carrying one slipped through.
    Confirmed exploitable against DuckDB before the fix: it executed
    ``read_csv/*x\\n y*/('/etc/passwd')`` as a plain call, i.e. arbitrary file
    read from an HTTP-reachable route.
    """
    from bfs2.analytics.query import _validate_sql_fragment

    with pytest.raises(ValueError):
        _validate_sql_fragment(fragment, "where")
