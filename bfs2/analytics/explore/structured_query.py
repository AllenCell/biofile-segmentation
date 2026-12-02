"""Structured, read-only queries over a project's merged table (no SQL text is ever accepted).

A :class:`StructuredQuery` either aggregates (``measures`` grouped by ``group_by`` and numeric
``bins``) or lists rows (``rows``, optionally a seeded random ``sample``), filtered by
``where`` conditions. The SQL is built here from two kinds of input only:

- identifiers, each resolved against the view's columns (:func:`~.views.resolve_column`,
  which accepts an exact name or a unique stem and raises with suggestions otherwise) and
  double-quoted;
- values, always passed as bound parameters.

So a value such as ``"x' OR 1=1 --"`` is compared literally and matches nothing, and a
column name that is not a column is refused before any SQL exists. The statement is always
one ``WITH``/``SELECT`` over ``merged``, on a connection that can read nothing but the
project's cache file (see :mod:`.views`).

**Missing values.** Value aggregates and counts use complete cases: an object counts only when
every value-measured column is present, so all measures of a group describe the same objects
(``n_missing`` counts every matching object with no value).
``objects_excluded_missing`` reports how many matched ``where`` but were dropped for that.

**per="replicate"** takes the median of each measured column per replicate (the well, on its
plate when a plate column exists, else the scene) within each group first, then aggregates
those medians: objects in one well are not independent replicates. An object with no well is no
replicate: it is left out (``objects_excluded_missing`` counts it and a note says so), and a well
column blank on every row is no replicate unit, so the scene is used.

Limits: 20 measures, 30 row columns, 5 group columns, 50 bins, 500 ``in`` values, at most 200
returned rows (``truncated`` and ``groups_total`` say what was cut) and 10,000 groups computed.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, get_args

from .describe import NONE_LABEL, plate_column, well_column
from .views import (
    MERGED,
    ExploreError,
    ProjectView,
    common_suffix,
    quote_ident,
    resolve_column,
    round_sig,
)

__all__ = [
    "AGGREGATES",
    "OPERATORS",
    "Bin",
    "Condition",
    "Measure",
    "QueryTable",
    "StructuredQuery",
    "build_where",
    "conditions_from_dicts",
    "natural_key",
    "replicate_column",
    "run_query",
]

Agg = Literal["count", "n_missing", "mean", "median", "std", "mad", "min", "max", "p05", "p25", "p75", "p95", "sum"]
Op = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "between", "is_null", "not_null"]
Per = Literal["object", "replicate"]
AGGREGATES: tuple[str, ...] = get_args(Agg)
OPERATORS: tuple[str, ...] = get_args(Op)

MAX_MEASURES = 20
MAX_ROW_COLUMNS = 30
MAX_GROUP_COLUMNS = 5
MAX_BINS = 50
MAX_IN_VALUES = 500
MAX_LIMIT = 200
DEFAULT_LIMIT = 50
MAX_GROUPS = 10_000
MAX_SAMPLE = 100_000
MAX_CSV_ROWS = 1_000_000
PROJECT = "project"

_SQL_AGG = {
    "mean": "AVG({})",
    "median": "MEDIAN({})",
    "std": "STDDEV_SAMP({})",
    "mad": "MAD({})",
    "min": "MIN({})",
    "max": "MAX({})",
    "sum": "SUM({})",
    "p05": "QUANTILE_CONT({}, 0.05)",
    "p25": "QUANTILE_CONT({}, 0.25)",
    "p75": "QUANTILE_CONT({}, 0.75)",
    "p95": "QUANTILE_CONT({}, 0.95)",
}
_COMPARE = {"==": "=", "!=": "<>", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
_NATURAL_SPLIT = re.compile(r"(\d+)")


@dataclass(frozen=True)
class Measure:
    """An aggregate of one column; ``column="*"`` with ``agg="count"`` counts objects."""

    column: str
    agg: Agg = "median"

    @property
    def is_value(self) -> bool:
        """True for aggregates of the values (their columns define the complete cases); False for count/n_missing."""
        return self.agg not in ("count", "n_missing")


@dataclass(frozen=True)
class Condition:
    """One ``where`` condition; ``value`` is bound, never pasted into SQL."""

    column: str
    op: Op
    value: Any = None


@dataclass(frozen=True)
class Bin:
    """Group a numeric column into ``bins`` quantile (equal-count) or width (equal-size) bins."""

    column: str
    bins: int = 10
    mode: Literal["quantile", "width"] = "quantile"


@dataclass(frozen=True)
class StructuredQuery:
    """What to read; see the module docstring. Either ``measures`` or ``rows``, not both."""

    measures: tuple[Measure, ...] = ()
    rows: tuple[str, ...] = ()
    group_by: tuple[str, ...] = ()
    bins: tuple[Bin, ...] = ()
    where: tuple[Condition, ...] = ()
    per: Per = "object"
    order_by: str | None = None
    descending: bool = True
    limit: int = DEFAULT_LIMIT
    sample: int | None = None
    seed: int = 0


@dataclass(frozen=True)
class QueryTable:
    """A query's result: at most ``limit`` rows of ``columns``, plus what was used and cut.

    The first ``key_columns`` columns are group keys; a missing key is shown as ``<none>``.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    key_columns: int
    groups_total: int
    truncated: bool
    objects_used: int
    objects_excluded_missing: int
    description: str
    notes: tuple[str, ...] = field(default=())
    csv: str | None = None

    def to_dict(self) -> dict[str, Any]:
        def cell(i: int, v: Any) -> Any:
            if v is None and i < self.key_columns:
                return NONE_LABEL
            return round_sig(v)

        return {
            "query": self.description,
            "columns": list(self.columns),
            "rows": [[cell(i, v) for i, v in enumerate(r)] for r in self.rows],
            "groups_total": self.groups_total,
            "truncated": self.truncated,
            "objects_used": self.objects_used,
            "objects_excluded_missing": self.objects_excluded_missing,
            "csv": self.csv,
            "notes": list(self.notes),
        }


def conditions_from_dicts(items: Sequence[Mapping[str, Any]]) -> tuple[Condition, ...]:
    """``Condition`` objects from ``{"column", "op", "value"}`` dicts (the format QC findings return)."""
    out = []
    for item in items:
        op = item.get("op")
        if op not in OPERATORS:
            raise ExploreError(f"Unknown operator {op!r}; use one of {', '.join(OPERATORS)}.")
        out.append(Condition(str(item["column"]), op, item.get("value")))
    return tuple(out)


def replicate_column(view: ProjectView) -> str:
    """The replicate unit: the well column when wells are annotated, else ``scene_key``.

    A well column blank on every row annotates no well, so it falls back to ``scene_key`` too.
    """
    well = well_column(view)
    if well is not None and view.execute(f"SELECT 1 FROM {MERGED} WHERE {quote_ident(well)} IS NOT NULL LIMIT 1"):
        return well
    return "scene_key"


def _resolve(view: ProjectView, name: str) -> str:
    if name == PROJECT and PROJECT not in view.columns:
        return PROJECT
    return resolve_column(name, list(view.columns))


def _column_sql(view: ProjectView, column: str) -> tuple[str, list[Any]]:
    """SQL for a resolved column; the ``project`` pseudo-column is the view's label, bound."""
    if column == PROJECT and PROJECT not in view.columns:
        return "CAST(? AS VARCHAR)", [view.label]
    return quote_ident(column), []


def _number(column: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ExploreError(f"{column} is numeric; {value!r} is not a number.")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ExploreError(f"{column} is numeric; {value!r} is not a number.") from None
    if not math.isfinite(x):
        raise ExploreError(f"{column}: {value!r} is not a finite number.")
    return x


def _coerce(view: ProjectView, column: str, value: Any) -> Any:
    if column != PROJECT and view.is_numeric(column):
        return _number(column, value)
    if isinstance(value, list | tuple | dict | set):
        raise ExploreError(f"{column}: expected one value, got {type(value).__name__}.")
    return str(value)


def build_where(view: ProjectView, conditions: Sequence[Condition]) -> tuple[str, list[Any], list[str]]:
    """``(sql, params, words)`` for ``conditions`` ANDed together; ``sql`` is ``"TRUE"`` when empty.

    Raises:
        ExploreError: an unknown column or operator, or a value of the wrong shape or type.
    """
    clauses: list[str] = []
    params: list[Any] = []
    words: list[str] = []
    for cond in conditions:
        if cond.op not in OPERATORS:
            raise ExploreError(f"Unknown operator {cond.op!r}; use one of {', '.join(OPERATORS)}.")
        col = _resolve(view, cond.column)
        ref, ref_params = _column_sql(view, col)
        op = cond.op
        if op in ("is_null", "not_null"):
            if cond.value is not None:
                raise ExploreError(f"{op} takes no value; drop value for {col}.")
            clauses.append(f"{ref} IS {'NOT ' if op == 'not_null' else ''}NULL")
            params += ref_params
            words.append(f"{cond.column} {'is present' if op == 'not_null' else 'is missing'}")
        elif op in ("in", "not_in"):
            values = cond.value if isinstance(cond.value, list | tuple) else None
            if not values:
                raise ExploreError(f"{op} needs a non-empty list of values for {col}.")
            if len(values) > MAX_IN_VALUES:
                raise ExploreError(f"{op} takes at most {MAX_IN_VALUES} values; got {len(values)} for {col}.")
            bound = [_coerce(view, col, v) for v in values]
            marks = ", ".join("?" for _ in bound)
            clauses.append(f"{ref} {'NOT ' if op == 'not_in' else ''}IN ({marks})")
            params += ref_params + bound
            shown = ", ".join(map(str, bound[:5])) + (", ..." if len(bound) > 5 else "")
            words.append(f"{cond.column} {'not ' if op == 'not_in' else ''}in [{shown}]")
        elif op == "between":
            pair = cond.value if isinstance(cond.value, list | tuple) else None
            if pair is None or len(pair) != 2:
                raise ExploreError(f"between needs [low, high] for {col}.")
            if not view.is_numeric(col):
                raise ExploreError(f"between needs a numeric column; {col} is text.")
            lo, hi = _number(col, pair[0]), _number(col, pair[1])
            if lo > hi:
                raise ExploreError(f"between [{lo:g}, {hi:g}] for {col}: low is above high.")
            clauses.append(f"{ref} BETWEEN ? AND ?")
            params += ref_params + [lo, hi]
            words.append(f"{cond.column} between {lo:g} and {hi:g}")
        else:
            if cond.value is None:
                raise ExploreError(f"{op} needs a value for {col}; use is_null / not_null for missing values.")
            if op not in ("==", "!=") and not view.is_numeric(col):
                raise ExploreError(f"{op} needs a numeric column; {col} is text. Use == / != / in.")
            clauses.append(f"{ref} {_COMPARE[op]} ?")
            params += ref_params + [_coerce(view, col, cond.value)]
            words.append(f"{cond.column} {op} {cond.value}")
    return (" AND ".join(f"({c})" for c in clauses) or "TRUE"), params, words


def _validate(q: StructuredQuery) -> StructuredQuery:
    if q.measures and q.rows:
        raise ExploreError("Pass measures (to aggregate) or rows (to list objects), not both.")
    if len(q.measures) > MAX_MEASURES:
        raise ExploreError(f"At most {MAX_MEASURES} measures per query; got {len(q.measures)}. Split the query.")
    if len(q.rows) > MAX_ROW_COLUMNS:
        raise ExploreError(f"At most {MAX_ROW_COLUMNS} row columns; got {len(q.rows)}.")
    if len(q.group_by) + len(q.bins) > MAX_GROUP_COLUMNS:
        raise ExploreError(f"At most {MAX_GROUP_COLUMNS} group_by columns and bins together.")
    if not 1 <= q.limit <= MAX_LIMIT:
        raise ExploreError(f"limit must be between 1 and {MAX_LIMIT}; got {q.limit}. save a CSV for all rows.")
    if q.per not in get_args(Per):
        raise ExploreError(f"per must be 'object' or 'replicate'; got {q.per!r}.")
    for m in q.measures:
        if m.agg not in AGGREGATES:
            raise ExploreError(f"Unknown aggregate {m.agg!r}; use one of {', '.join(AGGREGATES)}.")
        if m.column == "*" and m.agg != "count":
            raise ExploreError("column '*' is only valid with agg 'count'.")
    for b in q.bins:
        if not 2 <= b.bins <= MAX_BINS:
            raise ExploreError(f"bins for {b.column} must be between 2 and {MAX_BINS}; got {b.bins}.")
        if b.mode not in ("quantile", "width"):
            raise ExploreError(f"bin mode must be 'quantile' or 'width'; got {b.mode!r}.")
    if q.rows:
        if q.per == "replicate" or q.group_by or q.bins:
            raise ExploreError("rows lists objects; group_by, bins and per='replicate' need measures.")
        if q.sample is not None and not 1 <= q.sample <= MAX_SAMPLE:
            raise ExploreError(f"sample must be between 1 and {MAX_SAMPLE}; got {q.sample}.")
    elif q.sample is not None:
        raise ExploreError("sample applies to rows; aggregates always use every matching object.")
    if not q.measures and not q.rows:
        return replace(q, measures=(Measure("*", "count"),))
    return q


def _fmt(x: float) -> str:
    return f"{round_sig(float(x))}"


@dataclass(frozen=True)
class _Key:
    """One group key: output name, SQL and its bound params; bins also carry an order index."""

    name: str
    sql: str
    params: tuple[Any, ...] = ()
    index_sql: str | None = None
    index_params: tuple[Any, ...] = ()


def _bin_key(view: ProjectView, b: Bin, where: str, params: list[Any], suffix: str) -> _Key:
    """A bin key whose edges come from the rows ``where`` selects; labels read ``[lo, hi)``."""
    col = _resolve(view, b.column)
    if not view.is_numeric(col):
        raise ExploreError(f"bins need a numeric column; {col} is text. Use group_by for categories.")
    q = quote_ident(col)
    if b.mode == "quantile":
        probs = [i / b.bins for i in range(b.bins + 1)]
        row = view.execute(f"SELECT QUANTILE_CONT({q}, ?) FROM {MERGED} WHERE {where}", [probs, *params])[0]
        edges = sorted({float(e) for e in (row[0] or []) if e is not None})
    else:
        lo, hi = view.execute(f"SELECT MIN({q}), MAX({q}) FROM {MERGED} WHERE {where}", params)[0]
        edges = [] if lo is None else sorted({float(lo) + i * (float(hi) - float(lo)) / b.bins for i in range(b.bins)})
        if lo is not None and float(hi) > float(lo):
            edges.append(float(hi))
    name = f"{_strip(col, suffix)} bin"
    if len(edges) < 2:
        # Missing values stay in the missing group, as in the CASE below; only present values get the label.
        label = f"[{_fmt(edges[0])}]" if edges else "[none]"
        return _Key(
            name,
            f"CASE WHEN {q} IS NOT NULL THEN CAST(? AS VARCHAR) END",
            (label,),
            f"CASE WHEN {q} IS NOT NULL THEN 0 END",
        )
    label_sql, index_sql = ["CASE"], ["CASE"]
    label_params: list[Any] = []
    index_params: list[Any] = []
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        test = f"{q} <= ?" if last else f"{q} < ?"
        label_sql.append(f"WHEN {test} THEN ?")
        index_sql.append(f"WHEN {test} THEN {i}")
        label_params += [edges[i + 1], f"[{_fmt(edges[i])}, {_fmt(edges[i + 1])}{']' if last else ')'}"]
        index_params.append(edges[i + 1])
    return _Key(
        name, " ".join([*label_sql, "END"]), tuple(label_params), " ".join([*index_sql, "END"]), tuple(index_params)
    )


def natural_key(value: Any) -> tuple[Any, ...]:
    """Sort key: numbers by value, text with embedded numbers naturally (S2 before S10), missing last."""
    if value is None:
        return (2,)
    if isinstance(value, int | float):
        return (0, float(value))
    parts = _NATURAL_SPLIT.split(str(value))
    return (1, tuple(int(p) if i % 2 else p.lower() for i, p in enumerate(parts)))


def _assert_select(sql: str) -> str:
    """Defence in depth: every statement this module runs is one SELECT (or WITH ... SELECT)."""
    head = sql.lstrip().split(None, 1)[0].upper()
    if head not in ("SELECT", "WITH") or ";" in sql:
        raise ExploreError("Internal error: the query builder produced something other than one SELECT.")
    return sql


@dataclass
class _Built:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    key_columns: int
    objects_used: int
    excluded: int
    notes: list[str]


def _measure_sql(m: Measure, ref: str | None, per: Per) -> str:
    """Outer aggregate for one measure; ``ref`` is the per-object (``__v``) or per-replicate (``__m``) column."""
    if per == "object":
        if m.agg == "count":
            return f"COUNT({'*' if ref is None else ref}) FILTER (WHERE __complete)"
        if m.agg == "n_missing":
            return f"COUNT(*) FILTER (WHERE {ref} IS NULL)"
        return _SQL_AGG[m.agg].format(ref) + " FILTER (WHERE __complete)"
    if m.agg == "count":
        return "COUNT(*) FILTER (WHERE __n > 0)" if ref is None else f"COUNT({ref})"
    if m.agg == "n_missing":
        return f"SUM({ref})"
    return _SQL_AGG[m.agg].format(ref) + " FILTER (WHERE __n > 0)"


def _aggregate(view: ProjectView, q: StructuredQuery, multi: bool, suffix: str) -> _Built:
    where, wparams, _ = build_where(view, q.where)
    keys: list[_Key] = [_Key(PROJECT, "CAST(? AS VARCHAR)", (view.label,))] if multi else []
    for name in q.group_by:
        col = _resolve(view, name)
        sql, p = _column_sql(view, col)
        keys.append(_Key(_strip(col, suffix), sql, tuple(p)))
    keys += [_bin_key(view, b, where, wparams, suffix) for b in q.bins]

    resolved = [None if m.column == "*" else _resolve(view, m.column) for m in q.measures]
    for m, col in zip(q.measures, resolved, strict=True):
        if col is not None and m.is_value and not view.is_numeric(col):
            raise ExploreError(f"{m.agg} needs a numeric column; {col} is text. Use count, or group_by it.")
    value_index = {col: i for i, col in enumerate(dict.fromkeys(c for c in resolved if c))}
    complete_cols = sorted({c for m, c in zip(q.measures, resolved, strict=True) if c and m.is_value})
    complete = " AND ".join(f"{quote_ident(c)} IS NOT NULL" for c in complete_cols) or "TRUE"

    select: list[str] = []
    params: list[Any] = []
    for i, k in enumerate(keys):
        select.append(f"{k.sql} AS __k{i}")
        params += k.params
        if k.index_sql is not None:
            select.append(f"{k.index_sql} AS __i{i}")
            params += k.index_params
    select.append(f"({complete}) AS __complete")
    select += [f"{quote_ident(c)} AS __v{i}" for c, i in value_index.items()]
    notes: list[str] = []
    rep = replicate_column(view)
    # A well is one replicate per plate: well names repeat across plates.
    reps = [c for c in (plate_column(view.columns) if rep == well_column(view) else None, rep) if c]
    # A blank replicate value (an object with no well) names no replicate: it is left out, not pooled into one.
    has_rep = f"__rep{len(reps) - 1} IS NOT NULL" if q.per == "replicate" else "TRUE"
    if q.per == "replicate":
        select += [f"{quote_ident(c)} AS __rep{j}" for j, c in enumerate(reps)]
        if set(reps) <= {_resolve(view, g) for g in q.group_by}:
            notes.append(f"Grouped by the replicate unit {rep} itself: each group holds one replicate.")
    base = f"SELECT {', '.join(select)} FROM {MERGED} WHERE {where}"
    params += wparams
    group = [f"__k{i}" for i in range(len(keys))] + [f"__i{i}" for i, k in enumerate(keys) if k.index_sql]
    gsel = "".join(f"{g}, " for g in group)
    gby = f" GROUP BY {', '.join(group)}" if group else ""

    labels: list[str] = []
    outer: list[str] = []
    rep_note = f" per {rep}" if q.per == "replicate" else ""
    for m, col in zip(q.measures, resolved, strict=True):
        labels.append(f"{m.agg}({_strip(col, suffix) if col else '*'}{rep_note})")
        prefix = "__v" if q.per == "object" else ("__miss" if m.agg == "n_missing" else "__m")
        outer.append(_measure_sql(m, None if col is None else f"{prefix}{value_index[col]}", q.per))
    if q.per == "object":
        outer.append("COUNT(*) FILTER (WHERE __complete)")
        labels.append("n_objects")
        sql = f"WITH base AS ({base}) SELECT {gsel}{', '.join(outer)} FROM base{gby}"
    else:
        inner = ["COUNT(*) FILTER (WHERE __complete) AS __n"]
        for i in value_index.values():
            inner += [
                f"MEDIAN(__v{i}) FILTER (WHERE __complete) AS __m{i}",
                f"COUNT(*) FILTER (WHERE __v{i} IS NULL) AS __miss{i}",
            ]
        outer += ["COUNT(*) FILTER (WHERE __n > 0)", "SUM(__n)"]
        labels += ["n_replicates", "n_objects"]
        sql = (
            f"WITH base AS ({base}), rep AS (SELECT {gsel}{', '.join(inner)} FROM base WHERE {has_rep} "
            f"GROUP BY {', '.join([*group, *(f'__rep{j}' for j in range(len(reps)))])}) "
            f"SELECT {gsel}{', '.join(outer)} FROM rep{gby}"
        )
    n_groups = int(view.execute(_assert_select(f"SELECT COUNT(*) FROM ({sql})"), params)[0][0])
    if n_groups > MAX_GROUPS:
        raise ExploreError(
            f"This grouping makes {n_groups} groups (at most {MAX_GROUPS}). Group by fewer or coarser columns, "
            "use bins for numeric columns, or narrow it with where."
        )
    raw = view.execute(_assert_select(sql), params)
    n_keys = len(keys)
    n_index = len(group) - n_keys
    bin_slots = [i for i, k in enumerate(keys) if k.index_sql]

    def order(r: tuple[Any, ...]) -> tuple[Any, ...]:
        index = dict(zip(bin_slots, r[n_keys : n_keys + n_index], strict=True))
        return tuple(natural_key(index[i] if i in index else r[i]) for i in range(n_keys))

    rows = [(*r[:n_keys], *r[n_keys + n_index :]) for r in sorted(raw, key=order)]
    used, total, no_rep = view.execute(
        _assert_select(
            f"SELECT COUNT(*) FILTER (WHERE __complete AND {has_rep}), COUNT(*), "
            f"COUNT(*) FILTER (WHERE NOT ({has_rep})) FROM ({base})"
        ),
        params,
    )[0]
    if no_rep:
        notes.append(f"{no_rep} objects have no {rep} and were left out: a blank {rep} names no replicate.")
    return _Built([k.name for k in keys] + labels, rows, n_keys, int(used), int(total) - int(used), notes)


def _list_rows(view: ProjectView, q: StructuredQuery, multi: bool, suffix: str, fetch: int) -> _Built:
    where, wparams, _ = build_where(view, q.where)
    cols = [_resolve(view, c) for c in q.rows]
    select: list[str] = []
    sparams: list[Any] = []
    if multi:
        select.append("CAST(? AS VARCHAR)")
        sparams.append(view.label)
    for c in cols:
        sql, p = _column_sql(view, c)
        select.append(sql)
        sparams += p
    source = f"(SELECT * FROM {MERGED} WHERE {where})"
    if q.sample is not None:
        source = f"(SELECT * FROM {source} USING SAMPLE reservoir({int(q.sample)} ROWS) REPEATABLE ({int(q.seed)}))"
    order = ""
    if q.order_by:
        ref, oparams = _column_sql(view, _resolve(view, q.order_by))
        if oparams:
            raise ExploreError("order_by project only applies to aggregates.")
        order = f" ORDER BY {ref} {'DESC' if q.descending else 'ASC'} NULLS LAST"
        if multi:
            # A trailing sort value, not a result column: run_query merges the projects on it, then drops it.
            select.append(ref)
    elif "scene_key" in view.columns:
        order = " ORDER BY scene_key" + (", object_id" if "object_id" in view.columns else "")
    rows = view.execute(
        _assert_select(f"SELECT {', '.join(select)} FROM {source} t{order} LIMIT {int(fetch)}"), [*sparams, *wparams]
    )
    matched = int(view.execute(_assert_select(f"SELECT COUNT(*) FROM {MERGED} WHERE {where}"), wparams)[0][0])
    available = min(matched, q.sample) if q.sample is not None else matched
    notes = [f"{available} of {matched} matching objects sampled with seed {q.seed}."] if q.sample is not None else []
    return _Built(([PROJECT] if multi else []) + [_strip(c, suffix) for c in cols], list(rows), 0, available, 0, notes)


def _strip(column: str, suffix: str) -> str:
    return column[: -len(suffix)] if suffix and column.endswith(suffix) and column != suffix else column


def _describe(q: StructuredQuery, views: Sequence[ProjectView], words: list[str]) -> str:
    where = f" where {' and '.join(words)}" if words else ""
    scope = f" across {len(views)} projects" if len(views) > 1 else ""
    if q.rows:
        how = f"a seeded random sample of {q.sample} objects" if q.sample else "objects"
        return f"{', '.join(q.rows)} for {how}{where}{scope}"
    what = ", ".join(f"{m.agg} of {m.column}" for m in q.measures)
    by = list(q.group_by) + [f"{b.column} in {b.bins} {b.mode} bins" for b in q.bins]
    per = " (median per replicate first)" if q.per == "replicate" else ""
    return f"{what}{' by ' + ', '.join(by) if by else ''}{per}{where}{scope}"


def _merge_order(rows: Sequence[tuple[Any, ...]], idx: int, *, descending: bool) -> list[tuple[Any, ...]]:
    """``rows`` ordered on ``r[idx]`` across projects: numbers, then text, then missing values.

    One project may store a column as numbers and another as text, which do not compare;
    each kind is ordered on its own (``descending`` within each), so the merge never raises.
    """
    numbers = [r for r in rows if isinstance(r[idx], (int, float, Decimal))]
    absent = [r for r in rows if r[idx] is None]
    text = [r for r in rows if r[idx] is not None and not isinstance(r[idx], (int, float, Decimal))]
    return [
        *sorted(numbers, key=lambda r: r[idx], reverse=descending),
        *sorted(text, key=lambda r: str(r[idx]), reverse=descending),
        *absent,
    ]


def _write_csv(path: str | os.PathLike[str], columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        writer.writerows(rows)
    return out.as_posix()


def run_query(
    views: ProjectView | Sequence[ProjectView],
    query: StructuredQuery,
    *,
    csv_path: str | os.PathLike[str] | None = None,
) -> QueryTable:
    """Run ``query`` on one project or several (results gain a leading ``project`` column).

    Args:
        views: The project view(s).
        query: What to read.
        csv_path: When given, every result row (up to 1,000,000) is also written to this new
            file; an existing file is never overwritten.

    Raises:
        ExploreError: an invalid query (unknown or ambiguous column, a cap exceeded, a wrong value).
        QueryTimeout: the query ran past the view's timeout.
    """
    seq = [views] if isinstance(views, ProjectView) else list(views)
    if not seq:
        raise ExploreError("run_query needs at least one project view.")
    q = _validate(query)
    multi = len(seq) > 1
    _, _, words = build_where(seq[0], q.where)
    fetch = MAX_CSV_ROWS if csv_path is not None else q.limit
    built = [
        _aggregate(v, q, multi, common_suffix(v.columns))
        if q.measures
        else _list_rows(v, q, multi, common_suffix(v.columns), fetch)
        for v in seq
    ]
    columns = built[0].columns
    for b in built[1:]:
        if b.columns != columns:
            raise ExploreError(
                "The projects name these columns differently (their image-chain suffixes differ); "
                "pass the full column names or query one project at a time."
            )
    rows = [r for b in built for r in b.rows]
    key_columns = built[0].key_columns
    if q.order_by and q.measures:
        label = q.order_by
        idx = next((i for i, c in enumerate(columns) if c == label or c.startswith(f"{label}(")), None)
        if idx is None:
            idx = next((i for i, c in enumerate(columns) if label in c), None)
        if idx is None:
            raise ExploreError(f"order_by {label!r} is not a result column; use one of: {', '.join(columns)}.")
        present = [r for r in rows if r[idx] is not None]
        absent = [r for r in rows if r[idx] is None]
        rows = sorted(present, key=lambda r: r[idx], reverse=q.descending) + absent
    elif q.order_by and multi:
        # Each project's rows are ordered and cut on their own; merge them on the trailing sort
        # value (missing last) so the first rows are the extremes of every project, then drop it.
        rows = [r[:-1] for r in _merge_order(rows, -1, descending=q.descending)]
    groups_total = len(rows) if q.measures else sum(b.objects_used for b in built)
    csv_out = _write_csv(csv_path, columns, rows) if csv_path is not None else None
    notes = [n for b in built for n in b.notes]
    shown = rows[: q.limit]
    return QueryTable(
        columns=tuple(columns),
        rows=tuple(tuple(r) for r in shown),
        key_columns=key_columns,
        groups_total=groups_total,
        truncated=groups_total > len(shown),
        objects_used=sum(b.objects_used for b in built),
        objects_excluded_missing=sum(b.excluded for b in built),
        description=_describe(q, seq, words),
        notes=tuple(dict.fromkeys(notes)),
        csv=csv_out,
    )
