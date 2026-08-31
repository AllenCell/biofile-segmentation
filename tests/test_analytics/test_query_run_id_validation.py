"""Unit tests for run_id validation in the analytics query builder.

``run_id`` is interpolated into a ``FROM "{run_id}"`` clause at ten sites. The
WHERE/ORDER BY/column inputs were already validated, but run_id was not, so a
crafted value reached DuckDB from an HTTP route.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from bfs2.analytics.catalog import _RUN_ID_RE as CATALOG_RUN_ID_RE
from bfs2.analytics.query import _RUN_ID_RE, FeatureQuery, _validate_run_id

# Every public method that interpolates run_id, with the extra args it needs.
_METHODS: list[tuple[str, tuple]] = [
    ("filter_features", ()),
    ("aggregate_by_track", ()),
    ("aggregate_by_timepoint", ()),
    ("intensity_distribution", ()),
    ("detect_divisions", ()),
    ("calculate_displacement", ()),
    ("correlation_matrix", (["area", "intensity_mean"],)),
    ("summary_statistics", ()),
]

_MALICIOUS = [
    'x" ; DROP TABLE features; --',
    'x" UNION SELECT * FROM secrets --',
    "run_001; DELETE FROM runs",
    'a" OR "1"="1',
    "run/../../etc/passwd",
    "run 001",
    "",
]


@pytest.mark.unit
@pytest.mark.parametrize("run_id", _MALICIOUS)
def test_validate_run_id_rejects_injection(run_id: str) -> None:
    """Test that a crafted run_id is rejected before reaching SQL."""
    with pytest.raises(ValueError, match="Invalid run_id"):
        _validate_run_id(run_id)


@pytest.mark.unit
@pytest.mark.parametrize("run_id", ["run_001", "test-run-2", "RUN2", "a", "20260805-plate-1_S3"])
def test_validate_run_id_accepts_legitimate_ids(run_id: str) -> None:
    """Test that real run_ids, including hyphenated ones, still pass."""
    _validate_run_id(run_id)  # must not raise


@pytest.mark.unit
def test_run_id_pattern_matches_catalog() -> None:
    """Test that the query-side pattern agrees with the catalog's.

    A run_id that registers must stay queryable. If these drift, either
    registration accepts ids the query rejects, or the query re-opens the hole.
    """
    assert _RUN_ID_RE.pattern == CATALOG_RUN_ID_RE.pattern


@pytest.mark.unit
@pytest.mark.parametrize("method_name,extra", _METHODS)
def test_every_query_method_validates_run_id(method_name: str, extra: tuple) -> None:
    """Test that each public query method rejects a malicious run_id.

    The catalog is a mock: validation must happen before any SQL is built or
    executed, so the mock is never queried.
    """
    catalog = MagicMock()
    query = FeatureQuery(catalog)
    with pytest.raises(ValueError, match="Invalid run_id"):
        getattr(query, method_name)('x" ; DROP TABLE features; --', *extra)
    catalog.query.assert_not_called()


@pytest.mark.unit
def test_compare_runs_validates_every_run_id() -> None:
    """Test that compare_runs validates each element, not just the first."""
    catalog = MagicMock()
    query = FeatureQuery(catalog)
    with pytest.raises(ValueError, match="Invalid run_id"):
        query.compare_runs(["good_run", 'x" ; DROP TABLE features; --'])
    catalog.query.assert_not_called()


@pytest.mark.unit
def test_run_id_with_a_trailing_newline_is_rejected():
    """Test that ``$`` matching before a trailing newline cannot admit a run_id.

    In Python ``$`` also matches just before a trailing newline, so
    ``_RUN_ID_RE.match("run_001\\n")`` succeeded. Not exploitable -- the newline
    cannot escape the quoted identifier -- but it admitted a value the catalog
    pattern rejects, so the two would disagree about which run_ids exist.
    """
    from bfs2.analytics.query import _validate_run_id

    _validate_run_id("run_001")  # control: still accepted
    with pytest.raises(ValueError):
        _validate_run_id("run_001\n")
