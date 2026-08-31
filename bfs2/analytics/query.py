"""
Feature Query Interface for BFS2.

This module provides high-level query functions for analyzing
feature tables using DuckDB.

Features:
- Pre-built aggregation queries
- Track-level statistics
- Event detection queries
- Custom SQL support

Usage:
    from bfs2.analytics import FeatureCatalog, FeatureQuery

    catalog = FeatureCatalog("project/")
    query = FeatureQuery(catalog)

    # Get track statistics
    track_stats = query.aggregate_by_track("run_001")

    # Get intensity distribution
    intensities = query.intensity_distribution("run_001", channel="DAPI")
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "FeatureQuery",
    "QueryResult",
    "TrainingSetExportResult",
]

UnionMode = Literal["all", "by_name", "intersect"]

# SQL injection detection patterns
_SQL_INJECTION_PATTERNS = re.compile(
    r"""
    (--)|                           # SQL comment
    (;)|                            # Statement terminator
    (\b(DROP|DELETE|TRUNCATE|ALTER|CREATE|INSERT|UPDATE)\b)|  # DDL/DML keywords
    (\bUNION\s+(ALL\s+)?SELECT\b)|  # UNION injection
    (\bEXEC(UTE)?\b)|               # Execute
    (\bxp_)|                        # Extended stored procedures
    (\/\*)                          # Block comment OPENER -- see note below
    """,
    re.IGNORECASE | re.VERBOSE,
)
# The block-comment rule matches the OPENER, not a balanced `/* ... */`.
# Requiring a closer meant `.` had to span the body, and `.` does not match a
# newline without re.DOTALL -- so `read_csv/*x\n y*/('/etc/passwd')` sailed
# through the guard while DuckDB happily executed it as `read_csv(...)`, i.e.
# arbitrary file read. There is no legitimate reason for a comment in a WHERE
# or ORDER BY fragment, so the opener alone is disqualifying.

# Statement/clause keywords that have no business in a WHERE or ORDER BY
# fragment. The pattern above only caught DDL/DML and `UNION SELECT`, which let
# `read_csv('/etc/passwd')`, `COPY ... TO`, `ATTACH`, and a bare `INTERSECT`
# through — all reachable from the REST service, which has no auth of its own.
_FORBIDDEN_KEYWORDS = frozenset(
    {
        "select",
        "from",
        "join",
        "union",
        "intersect",
        "except",
        "with",
        "attach",
        "detach",
        "copy",
        "export",
        "import",
        "install",
        "load",
        "pragma",
        "call",
        "values",
        "returning",
        "set",
        "grant",
        "revoke",
        "vacuum",
        "checkpoint",
        "prepare",
        "deallocate",
        "describe",
        "summarize",
    }
)

# Functions permitted inside a WHERE/ORDER BY fragment. This is an allowlist:
# anything not named here is rejected, so table-functions that read the
# filesystem or network (read_csv, read_parquet, read_json, glob, parquet_scan,
# ...) cannot be reached even if a new one is added upstream.
#
# Scope: scalar and aggregate functions only. If a legitimate analysis needs a
# function that is not here, add it explicitly — do not widen the rule. Anything
# that can name a file, a URL, or another database does not belong in this set.
_ALLOWED_FUNCTIONS = frozenset(
    {
        # numeric
        "abs",
        "round",
        "floor",
        "ceil",
        "ceiling",
        "sqrt",
        "exp",
        "ln",
        "log",
        "log2",
        "log10",
        "power",
        "pow",
        "mod",
        "sign",
        "trunc",
        "greatest",
        "least",
        "acos",
        "asin",
        "atan",
        "atan2",
        "cos",
        "sin",
        "tan",
        "degrees",
        "radians",
        "pi",
        "random",
        # null handling / conditionals
        "coalesce",
        "nullif",
        "ifnull",
        "if",
        # string
        "lower",
        "upper",
        "trim",
        "ltrim",
        "rtrim",
        "length",
        "substr",
        "substring",
        "concat",
        "concat_ws",
        "replace",
        "reverse",
        "lpad",
        "rpad",
        "left",
        "right",
        "starts_with",
        "ends_with",
        "contains",
        "split_part",
        "regexp_matches",
        "regexp_replace",
        "regexp_extract",
        "strlen",
        # type conversion
        "cast",
        "try_cast",
        "to_char",
        # date / time
        "date_trunc",
        "date_part",
        "date_diff",
        "datepart",
        "datediff",
        "strftime",
        "strptime",
        "epoch",
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "second",
        # aggregates
        "min",
        "max",
        "avg",
        "sum",
        "count",
        "mean",
        "median",
        "mode",
        "stddev",
        "stddev_samp",
        "stddev_pop",
        "variance",
        "var_samp",
        "var_pop",
        "corr",
        "covar_samp",
        "covar_pop",
        "quantile",
        "quantile_cont",
        "quantile_disc",
        "first",
        "last",
        "any_value",
        "product",
    }
)

# Operators and literals that may legitimately be followed by a paren
# (`x IN (1,2)`, `NOT (a OR b)`), so they must not be mistaken for a call.
_OPERATOR_KEYWORDS = frozenset(
    {
        "and",
        "or",
        "not",
        "in",
        "is",
        "between",
        "like",
        "ilike",
        "similar",
        "null",
        "true",
        "false",
        "asc",
        "desc",
        "nulls",
        "first",
        "last",
        "case",
        "when",
        "then",
        "else",
        "end",
        "distinct",
        "collate",
    }
)

# A word, optionally followed by an opening paren (i.e. a function call).
_WORD_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*(\()?")

# String literals, so keywords inside them are not mistaken for SQL syntax.
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")

# Valid SQL identifier pattern (column/table names)
_VALID_IDENTIFIER = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

# Valid run_id pattern. run_id is interpolated into the FROM clause as a quoted
# table name, so it must not be able to carry a quote, semicolon or comment.
# This deliberately mirrors ``catalog._RUN_ID_RE`` — a run_id that registers must
# stay queryable, so the two patterns have to agree. Note it is NOT
# ``_VALID_IDENTIFIER``: registration allows hyphens, which that pattern rejects.
# ``test_run_id_pattern_matches_catalog`` locks the two together.
_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")


def _validate_run_id(run_id: str) -> None:
    """
    Validate a run_id before it is interpolated into a SQL FROM clause.

    Parameters
    ----------
    run_id : str
        The run identifier to validate

    Raises
    ------
    ValueError
        If run_id is not a bare alphanumeric/underscore/hyphen identifier
    """
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            f"Invalid run_id: {run_id!r}. Must contain only alphanumeric characters, "
            f"underscores, or hyphens (pattern: {_RUN_ID_RE.pattern})."
        )


def _validate_sql_fragment(fragment: str, context: str) -> None:
    """
    Validate a SQL fragment for potential injection attacks.

    Parameters
    ----------
    fragment : str
        The SQL fragment to validate
    context : str
        Description of what is being validated (for error messages)

    Raises
    ------
    ValueError
        If potential SQL injection is detected

    Notes
    -----
    These fragments are forwarded from ``/api/v1`` (see ``service/app.py`` ->
    :meth:`FeatureQuery.filter_features`), so the accepted grammar is
    deliberately narrow — a filter expression, not a sub-statement:

    - **Functions** must appear in :data:`_ALLOWED_FUNCTIONS` (scalar and
      aggregate only). Anything able to name a file, URL, or database —
      ``read_csv``, ``read_parquet``, ``read_json``, ``glob`` — is rejected.
    - **Statement keywords** in :data:`_FORBIDDEN_KEYWORDS` (``SELECT``,
      ``FROM``, ``ATTACH``, ``COPY``, ``INTERSECT``, ``PRAGMA``, ...) are
      rejected, so a fragment cannot open a subquery or a second statement.
    - **Operators** in :data:`_OPERATOR_KEYWORDS` are allowed even when followed
      by a paren, so ``track_id IN (1,2)`` and ``NOT (...)`` work.
    - String literals are blanked before scanning, so ``LIKE '%select from%'``
      is not misread as SQL.

    If a legitimate analysis needs a function that is not permitted, add it to
    :data:`_ALLOWED_FUNCTIONS` explicitly rather than widening the rule.

    This is defence in depth, not a substitute for authentication: the keyword
    half is still a denylist, and a complete allowlist would require a real SQL
    parser.
    """
    # Blank out string literals FIRST, so anything inside a quoted value is not
    # read as SQL syntax. This has to precede the injection-pattern search as
    # well as the word scan: `/*` is a comment opener in code but ordinary text
    # in `read_parquet('/secret/*.parquet')` or `path LIKE '/data/*.parquet'`,
    # and scanning the raw fragment rejected those as comments.
    scrubbed = _STRING_LITERAL_RE.sub("''", fragment)

    if _SQL_INJECTION_PATTERNS.search(scrubbed):
        raise ValueError(
            f"Potential SQL injection detected in {context}: '{fragment}'. Only safe SQL expressions are allowed."
        )

    for match in _WORD_CALL_RE.finditer(scrubbed):
        word = match.group(1).lower()
        is_call = match.group(2) is not None

        if word in _OPERATOR_KEYWORDS:
            continue  # an operator, even when followed by "(" as in `IN (1,2)`

        if is_call and word not in _ALLOWED_FUNCTIONS:
            raise ValueError(
                f"Disallowed function '{match.group(1)}' in {context}: '{fragment}'. "
                f"Permitted functions: {', '.join(sorted(_ALLOWED_FUNCTIONS))}."
            )
        if not is_call and word in _FORBIDDEN_KEYWORDS:
            raise ValueError(
                f"Disallowed SQL keyword '{match.group(1)}' in {context}: '{fragment}'. "
                f"Only filter expressions are allowed here, not sub-statements."
            )


def _validate_column_names(columns: list[str]) -> None:
    """
    Validate column names are safe SQL identifiers.

    Parameters
    ----------
    columns : list[str]
        Column names to validate

    Raises
    ------
    ValueError
        If any column name is not a valid SQL identifier
    """
    for col in columns:
        if not _VALID_IDENTIFIER.match(col):
            raise ValueError(
                f"Invalid column name: '{col}'. "
                f"Column names must start with a letter or underscore "
                f"and contain only alphanumeric characters and underscores."
            )


# Check for dependencies
try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore
    HAS_PANDAS = False


@dataclass
class QueryResult:
    """Container for query results with metadata."""

    data: Any  # DataFrame or DuckDB result
    sql: str
    columns: list[str]
    row_count: int
    execution_time_ms: float = 0.0

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        if hasattr(self.data, "df"):
            return self.data.df()
        # Handle raw tuples from fetchall()
        if isinstance(self.data, list) and self.columns:
            return pd.DataFrame(self.data, columns=self.columns)
        return self.data

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "sql": self.sql,
            "columns": self.columns,
            "row_count": self.row_count,
            "execution_time_ms": self.execution_time_ms,
        }


@dataclass
class TrainingSetExportResult:
    """Result of exporting a training set."""

    output_path: Path
    run_ids: list[str]
    num_rows: int
    columns: list[str]
    format: str
    union_mode: str
    tag: str | None = None
    missing_value_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "run_ids": list(self.run_ids),
            "num_rows": self.num_rows,
            "columns": list(self.columns),
            "format": self.format,
            "union_mode": self.union_mode,
            "tag": self.tag,
            "missing_value_counts": dict(self.missing_value_counts),
        }


class FeatureQuery:
    """
    High-level query interface for feature analysis.

    Provides pre-built queries for common analysis patterns
    as well as custom SQL support.

    Usage:
        catalog = FeatureCatalog("project/")
        query = FeatureQuery(catalog)

        # Track-level aggregation
        tracks = query.aggregate_by_track("run_001")

        # Filter features
        filtered = query.filter_features(
            "run_001",
            where="area > 100 AND intensity_mean > 50"
        )
    """

    def __init__(self, catalog):
        """
        Initialize query interface.

        Args:
            catalog: FeatureCatalog instance
        """
        self.catalog = catalog

    def execute(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
    ) -> QueryResult:
        """
        Execute custom SQL query.

        Args:
            sql: SQL query
            params: Query parameters

        Returns:
            QueryResult with data and metadata
        """
        import time

        start = time.perf_counter()
        result = self.catalog.query(sql, params)
        elapsed = (time.perf_counter() - start) * 1000

        # Get metadata
        columns = [col[0] for col in result.description] if result.description else []

        # Fetch all rows once (fetchall consumes the cursor)
        rows = result.fetchall() if result else []

        return QueryResult(
            data=rows,
            sql=sql,
            columns=columns,
            row_count=len(rows),
            execution_time_ms=elapsed,
        )

    def filter_features(
        self,
        run_id: str,
        where: str | None = None,
        columns: list[str] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> QueryResult:
        """
        Filter features with flexible criteria.

        Args:
            run_id: Run to query
            where: WHERE clause (without 'WHERE')
            columns: Columns to select (None = all)
            order_by: ORDER BY clause
            limit: Maximum rows to return

        Returns:
            QueryResult with filtered features

        Raises:
            ValueError: If potential SQL injection is detected in inputs

        Security:
            All string inputs are validated against SQL injection patterns.
            Column names must be valid SQL identifiers.
        """
        # Validate inputs for SQL injection
        _validate_run_id(run_id)
        if columns:
            _validate_column_names(columns)
        if where:
            _validate_sql_fragment(where, "WHERE clause")
        if order_by:
            _validate_sql_fragment(order_by, "ORDER BY clause")

        col_str = ", ".join(columns) if columns else "*"
        sql = f'SELECT {col_str} FROM "{run_id}"'

        if where:
            sql += f" WHERE {where}"
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit:
            sql += f" LIMIT {limit}"

        return self.execute(sql)

    def aggregate_by_track(
        self,
        run_id: str,
        features: list[str] | None = None,
    ):
        """
        Aggregate object features by track.

        Args:
            run_id: Run to analyze
            features: Feature columns to aggregate (default: common set)

        Returns:
            DataFrame with track-level statistics
        """
        _validate_run_id(run_id)
        if features is None:
            features = [
                "area",
                "volume",
                "intensity_mean",
                "intensity_std",
                "eccentricity",
                "sphericity",
            ]
        _validate_column_names(features)

        # Build aggregation expressions
        agg_exprs = []
        for feat in features:
            agg_exprs.extend(
                [
                    f"AVG({feat}) as {feat}_mean",
                    f"STDDEV({feat}) as {feat}_std",
                    f"MIN({feat}) as {feat}_min",
                    f"MAX({feat}) as {feat}_max",
                ]
            )

        agg_str = ", ".join(agg_exprs)

        sql = f"""
            SELECT
                track_id,
                position,
                channel,
                COUNT(*) as num_timepoints,
                MIN(timepoint) as start_frame,
                MAX(timepoint) as end_frame,
                MAX(timepoint) - MIN(timepoint) + 1 as duration,
                {agg_str}
            FROM "{run_id}"
            WHERE track_id IS NOT NULL
            GROUP BY track_id, position, channel
            ORDER BY track_id
        """

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def aggregate_by_timepoint(
        self,
        run_id: str,
        features: list[str] | None = None,
    ):
        """
        Aggregate features by timepoint.

        Args:
            run_id: Run to analyze
            features: Feature columns to aggregate

        Returns:
            DataFrame with timepoint-level statistics
        """
        _validate_run_id(run_id)
        if features is None:
            features = ["area", "intensity_mean"]
        _validate_column_names(features)

        agg_exprs = []
        for feat in features:
            agg_exprs.extend(
                [
                    f"AVG({feat}) as {feat}_mean",
                    f"STDDEV({feat}) as {feat}_std",
                ]
            )

        agg_str = ", ".join(agg_exprs)

        sql = f"""
            SELECT
                timepoint,
                position,
                channel,
                COUNT(*) as num_objects,
                {agg_str}
            FROM "{run_id}"
            GROUP BY timepoint, position, channel
            ORDER BY position, channel, timepoint
        """

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def intensity_distribution(
        self,
        run_id: str,
        channel: str | None = None,
        bins: int = 50,
    ):
        """
        Get intensity distribution histogram.

        Args:
            run_id: Run to analyze
            channel: Channel to filter (None = all)
            bins: Number of histogram bins

        Returns:
            DataFrame with histogram data
        """
        _validate_run_id(run_id)
        if channel:
            import re

            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", channel):
                raise ValueError(f"Invalid channel name: {channel}")
            where_clause = f"WHERE channel = '{channel}'"
        else:
            where_clause = ""

        # Use NULLIF to prevent division by zero when all values are identical
        sql = f"""
            WITH stats AS (
                SELECT
                    MIN(intensity_mean) as min_val,
                    MAX(intensity_mean) as max_val,
                    NULLIF(MAX(intensity_mean) - MIN(intensity_mean), 0) as range_val
                FROM "{run_id}"
                {where_clause}
            ),
            binned AS (
                SELECT
                    CASE WHEN stats.range_val IS NULL THEN 0
                         ELSE FLOOR((intensity_mean - stats.min_val) / (stats.range_val / {bins}))
                    END as bin_idx,
                    COUNT(*) as count
                FROM "{run_id}", stats
                {where_clause}
                GROUP BY bin_idx
            )
            SELECT
                bin_idx,
                count,
                (SELECT min_val FROM stats) +
                    bin_idx * COALESCE((SELECT range_val FROM stats) / {bins}, 0) as bin_start,
                (SELECT min_val FROM stats) +
                    (bin_idx + 1) * COALESCE((SELECT range_val FROM stats) / {bins}, 0) as bin_end
            FROM binned
            ORDER BY bin_idx
        """

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def detect_divisions(
        self,
        run_id: str,
        area_ratio_threshold: float = 0.4,
        time_window: int = 2,
    ):
        """
        Detect potential cell division events.

        Looks for tracks where area suddenly decreases,
        indicating a division event.

        Args:
            run_id: Run to analyze
            area_ratio_threshold: Min ratio of area change
            time_window: Timepoints to consider

        Returns:
            DataFrame with potential division events
        """
        _validate_run_id(run_id)
        sql = f"""
            WITH lagged AS (
                SELECT
                    object_id,
                    track_id,
                    timepoint,
                    area,
                    LAG(area, 1) OVER (
                        PARTITION BY track_id
                        ORDER BY timepoint
                    ) as prev_area
                FROM "{run_id}"
                WHERE track_id IS NOT NULL
            )
            SELECT
                track_id,
                timepoint as division_frame,
                prev_area as parent_area,
                area as daughter_area,
                area / prev_area as area_ratio
            FROM lagged
            WHERE
                prev_area IS NOT NULL
                AND area / prev_area < {area_ratio_threshold}
            ORDER BY track_id, timepoint
        """

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def calculate_displacement(
        self,
        run_id: str,
    ):
        """
        Calculate displacement between consecutive timepoints.

        Args:
            run_id: Run to analyze

        Returns:
            DataFrame with displacement data
        """
        _validate_run_id(run_id)
        sql = f"""
            WITH lagged AS (
                SELECT
                    object_id,
                    track_id,
                    timepoint,
                    centroid_x,
                    centroid_y,
                    centroid_z,
                    LAG(centroid_x, 1) OVER w as prev_x,
                    LAG(centroid_y, 1) OVER w as prev_y,
                    LAG(centroid_z, 1) OVER w as prev_z,
                    LAG(timepoint, 1) OVER w as prev_t
                FROM "{run_id}"
                WHERE track_id IS NOT NULL
                WINDOW w AS (
                    PARTITION BY track_id
                    ORDER BY timepoint
                )
            )
            SELECT
                track_id,
                timepoint,
                SQRT(
                    POWER(centroid_x - prev_x, 2) +
                    POWER(centroid_y - prev_y, 2) +
                    COALESCE(POWER(centroid_z - prev_z, 2), 0)
                ) as displacement,
                SQRT(
                    POWER(centroid_x - prev_x, 2) +
                    POWER(centroid_y - prev_y, 2) +
                    COALESCE(POWER(centroid_z - prev_z, 2), 0)
                ) / (timepoint - prev_t) as speed
            FROM lagged
            WHERE prev_x IS NOT NULL
            ORDER BY track_id, timepoint
        """

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def correlation_matrix(
        self,
        run_id: str,
        features: list[str],
    ):
        """
        Calculate correlation matrix between features.

        Args:
            run_id: Run to analyze
            features: Feature columns to correlate

        Returns:
            Correlation matrix as DataFrame
        """
        _validate_run_id(run_id)
        _validate_column_names(features)

        # Build correlation query
        corr_exprs = []
        for i, f1 in enumerate(features):
            for f2 in features[i:]:
                corr_exprs.append(f"CORR({f1}, {f2}) as corr_{f1}_{f2}")

        corr_str = ", ".join(corr_exprs)

        sql = f"""
            SELECT {corr_str}
            FROM "{run_id}"
        """

        result = self.catalog.query(sql)

        # Convert to proper matrix if pandas available
        if HAS_PANDAS:
            row = result.fetchone()
            if row:
                import numpy as np

                n = len(features)
                matrix = np.eye(n)
                idx = 0
                for i in range(n):
                    for j in range(i, n):
                        matrix[i, j] = row[idx]
                        matrix[j, i] = row[idx]
                        idx += 1

                return pd.DataFrame(matrix, index=features, columns=features)

        return result

    def summary_statistics(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """
        Get summary statistics for a run.

        Args:
            run_id: Run to analyze

        Returns:
            Dictionary with summary statistics
        """
        _validate_run_id(run_id)
        sql = f"""
            SELECT
                COUNT(*) as total_objects,
                COUNT(DISTINCT track_id) as num_tracks,
                COUNT(DISTINCT timepoint) as num_timepoints,
                COUNT(DISTINCT position) as num_positions,
                COUNT(DISTINCT channel) as num_channels,
                MIN(timepoint) as first_timepoint,
                MAX(timepoint) as last_timepoint,
                AVG(area) as mean_area,
                STDDEV(area) as std_area,
                AVG(intensity_mean) as mean_intensity,
                STDDEV(intensity_mean) as std_intensity
            FROM "{run_id}"
        """

        result = self.catalog.query(sql)
        row = result.fetchone()

        if row:
            columns = [col[0] for col in result.description]
            return dict(zip(columns, row, strict=False))

        return {}

    def compare_runs(
        self,
        run_ids: list[str],
        features: list[str] | None = None,
    ):
        """
        Compare statistics across multiple runs.

        Args:
            run_ids: Runs to compare
            features: Features to compare

        Returns:
            DataFrame with comparison statistics
        """
        for _rid in run_ids:
            _validate_run_id(_rid)
        if features is None:
            features = ["area", "intensity_mean"]
        _validate_column_names(features)

        # Build aggregation for each run
        agg_exprs = [
            "COUNT(*) as num_objects",
            "COUNT(DISTINCT track_id) as num_tracks",
        ]
        for feat in features:
            agg_exprs.extend(
                [
                    f"AVG({feat}) as {feat}_mean",
                    f"STDDEV({feat}) as {feat}_std",
                ]
            )

        agg_str = ", ".join(agg_exprs)

        # Union all runs
        queries = []
        for run_id in run_ids:
            queries.append(f"""
                SELECT
                    '{run_id}' as run_id,
                    {agg_str}
                FROM "{run_id}"
            """)

        sql = " UNION ALL ".join(queries)

        result = self.catalog.query(sql)
        return result.df() if hasattr(result, "df") else result

    def export_training_set(
        self,
        output_path: str | Path,
        run_ids: list[str] | None = None,
        tag: str | None = None,
        columns: list[str] | None = None,
        union_mode: UnionMode = "by_name",
        format: Literal["parquet", "csv"] = "parquet",
        drop_na: bool = False,
    ) -> TrainingSetExportResult:
        """Materialize pooled features from a set of runs to a single file.

        Either ``run_ids`` or ``tag`` must be provided. ``tag`` resolves to
        the runs returned by ``catalog.get_training_set(tag)`` in insertion order.

        Args:
            output_path: Destination file path (.parquet or .csv).
            run_ids: Explicit list of runs to pool.
            tag: Tag identifying a training set on the catalog.
            columns: Optional column subset (validated as SQL identifiers).
            union_mode: How to handle schema differences across runs.
            format: 'parquet' or 'csv'.
            drop_na: If True, drop rows containing any NULL value.

        Returns:
            TrainingSetExportResult with output stats.
        """
        if format not in ("parquet", "csv"):
            raise ValueError(f"Unsupported format: {format!r}. Use 'parquet' or 'csv'.")

        if run_ids is None and tag is None:
            raise ValueError("Either run_ids or tag must be provided")

        if tag is not None and run_ids is None:
            training_runs = self.catalog.get_training_set(tag)
            if not training_runs:
                raise ValueError(f"No runs tagged {tag!r}")
            run_ids = [r.run_id for r in training_runs]

        if not run_ids:
            raise ValueError("No runs to export")

        if columns:
            _validate_column_names(columns)

        rel = self.catalog.get_all_features(run_ids, union_mode=union_mode)
        df = rel.df() if hasattr(rel, "df") else rel

        if columns:
            missing = [c for c in columns if c not in df.columns]
            if missing:
                raise ValueError(f"Requested columns not found: {missing}. Available columns: {list(df.columns)}")
            keep = list(columns)
            if "_run_id" in df.columns and "_run_id" not in keep:
                keep.append("_run_id")
            df = df[keep]

        if drop_na:
            df = df.dropna()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)

        missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}

        return TrainingSetExportResult(
            output_path=output_path,
            run_ids=list(run_ids),
            num_rows=int(len(df)),
            columns=list(df.columns),
            format=format,
            union_mode=union_mode,
            tag=tag,
            missing_value_counts=missing_counts,
        )


def quick_stats(
    parquet_path: str | Path,
) -> dict[str, Any]:
    """
    Get quick statistics from a Parquet file without catalog.

    Args:
        parquet_path: Path to Parquet file or directory

    Returns:
        Dictionary with statistics
    """
    try:
        import duckdb
    except ImportError:
        raise ImportError("DuckDB required. Install with: pip install duckdb") from None

    parquet_path = Path(parquet_path)

    if parquet_path.is_dir():
        pattern = f"{parquet_path}/*.parquet"
    else:
        pattern = str(parquet_path)

    con = duckdb.connect()

    sql = f"""
        SELECT
            COUNT(*) as total_rows,
            COUNT(DISTINCT object_id) as unique_objects,
            COUNT(DISTINCT track_id) as unique_tracks,
            MIN(timepoint) as min_timepoint,
            MAX(timepoint) as max_timepoint
        FROM read_parquet('{pattern}')
    """

    result = con.execute(sql)
    row = result.fetchone()
    columns = [col[0] for col in result.description]

    con.close()

    return dict(zip(columns, row, strict=False)) if row else {}
