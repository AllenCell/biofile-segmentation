"""Feature filter rows v2: typed bounds, percentile presets, a mini histogram, missing values.

Each row filters one numeric column. It has typed Min/Max bounds (blank = open), the
percentile presets 1-99 / IQR / > p95 / < p5 computed over the whole project, a
30-bin histogram of the column over the rows the other filters keep with the selected
range shaded (drag across it to set the range), a log-scale toggle for heavy tails,
"Include missing (n)", "Invert" and a remove button.

Semantics (D5):

- a row at its full range adds NO clause, whatever its toggles: objects missing the
  feature stay in until the range is narrowed;
- once narrowed, objects missing the feature are hidden unless "Include missing" is on;
- "Invert" keeps the values outside the range (missing ones still follow the toggle);
- percentiles are project-wide (``quantile_cont`` over every row), so a preset means
  the same cut whatever scene or class is selected.

The rows publish their active predicates in ``{"type": "dvfr-spec", "pid": pid}``
``data``: a list of dicts with exactly the fields of the FilterSpec v2
``NumericPredicate`` (``column, lo, hi, mode, include_missing, invert``; ``mode``
``"percentile"`` means ``lo``/``hi`` are percents). :func:`numeric_predicate_sql`
is the reference compilation of one predicate to SQL.

The block also holds category filter rows ("Add category filter"): a column, the
values to keep (or, with "Exclude", to drop) and a remove button. They publish
``{"column", "values", "exclude"}`` dicts (the FilterSpec v2 ``CategoricalPredicate``
fields) in ``{"type": "dvfr-cspec", "pid": pid}`` ``data``; several rows AND
together. Writing a list of predicates of either kind to ``dvfr-restore`` rebuilds
both lists (a dict with ``values`` is a category row).

The rest of the app is reached through :func:`wiring_from_ctx` only.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from bfs2.analytics.feature_semantics import classify_column
from bfs2.analytics.store_filters import NumericPredicate, _missing_sql, _numeric_part, _q, relation_column

from . import feature_browser as fb

logger = logging.getLogger(__name__)

__all__ = [
    "CUSTOM",
    "HIST_BINS",
    "PERCENTILES",
    "PRESETS",
    "ColumnFacts",
    "RowPredicate",
    "RowsWiring",
    "apply_row_event",
    "bin_layout",
    "category_columns",
    "category_row",
    "category_row_state",
    "column_facts",
    "components",
    "context_counts",
    "display_number",
    "filter_row",
    "filter_rows",
    "find_merge_column",
    "footer_text",
    "fr_id",
    "initial_rows",
    "is_category_predicate",
    "histogram_counts",
    "input_display",
    "is_narrowed",
    "mini_histogram_figure",
    "missing_toggle",
    "new_row_state",
    "nice_step",
    "numeric_predicate_sql",
    "numeric_ranges_v1",
    "register",
    "row_predicate",
    "state_from_predicate",
    "strip_numeric",
    "wiring_from_ctx",
]

HIST_BINS = 30
PERCENTILES: tuple[float, ...] = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
# Preset key -> (lower percentile, upper percentile); None is an open bound.
PRESETS: dict[str, tuple[float | None, float | None]] = {
    "all": (None, None),
    "p1_99": (1.0, 99.0),
    "iqr": (25.0, 75.0),
    "gt_p95": (95.0, None),
    "lt_p5": (None, 5.0),
}
_PRESET_LABELS = (("all", "All"), ("p1_99", "1–99"), ("iqr", "IQR"), ("gt_p95", ">p95"), ("lt_p5", "<p5"))
CUSTOM = "custom"
_RELATION = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# A quoted identifier (kept as it is) or a bare "?" placeholder, in SQL with no string literals.
_PLACEHOLDER_OR_IDENTIFIER = re.compile(r'"(?:[^"]|"")*"|\?')
_WAIT_S = 0.6
_TICK_MS = 400
_INSIDE = "#5c7cfa"
_OUTSIDE = "rgba(134,142,150,0.55)"
_GHOST = "rgba(134,142,150,0.22)"
_SHADE = "rgba(92,124,250,0.14)"

Mode = Literal["value", "percentile"]


class RowPredicate(TypedDict):
    """One active row, shaped as the FilterSpec v2 ``NumericPredicate`` (``NumericPredicate(**pred)``)."""

    column: str
    lo: float | None
    hi: float | None
    mode: Mode
    include_missing: bool
    invert: bool


# --------------------------------------------------------------------------- adapter


@dataclass(frozen=True)
class RowsWiring:
    """What the rows need from the app.

    ``store`` runs the queries (its ``merged`` relation, ``_where`` and ``_con``);
    ``filter_inputs`` are the ``(name, dash.Input)`` pairs of the other filters,
    ``spec_fn(values)`` turns their values into the store's FilterSpec, and
    ``reset_inputs`` are Inputs whose change removes every row.
    """

    store: Any
    filter_inputs: tuple[tuple[str, Any], ...] = ()
    spec_fn: Callable[[dict[str, Any]], Any] | None = None
    reset_inputs: tuple[Any, ...] = ()
    relation: str = "merged"
    # True when ``filter_inputs`` already carry the rows' own predicates (a filter
    # state collected from them): a row then reads the other rows' predicates as a
    # State, so one edit redraws each row once instead of twice.
    spec_in_context: bool = False

    def context(self, values: Mapping[str, Any], others: Sequence[Mapping[str, Any]] = ()) -> tuple[str, list[object]]:
        """WHERE body and params of the rows the other filters keep.

        The spec's numeric rows are replaced by ``others`` (the other rows' predicates)
        before it is compiled, so a QC rule's median and track lengths are taken over
        the rows the shared view's are, less this row's own predicate.
        """
        from bfs2.analytics.store_filters import FilterSpec

        spec: Any = FilterSpec()
        if self.spec_fn is not None:
            try:
                spec = self.spec_fn(dict(values))
            except Exception:  # a half-initialised control must not blank the histograms
                logger.warning("Feature filter rows: filter_spec_fn failed; using an unfiltered context", exc_info=True)
                spec = FilterSpec()
        spec = strip_numeric(spec) or FilterSpec()
        if others:
            spec = dataclasses.replace(spec, numeric=tuple(NumericPredicate(**dict(p)) for p in others))
        where, params = self.store._where(spec)
        return where, list(params)

    def connection(self) -> Any:
        """A fresh DuckDB cursor on the store's database (safe to use on a worker thread)."""
        return self.store._con.cursor()

    def token(self) -> tuple[int, int | None]:
        """Identity of the backing store, so cached facts die with a store swap.

        The viewer's proxy counts its swaps in ``generation``: a rebuilt store can
        reuse the freed one's ``id``, which alone would serve the old store's facts.
        """
        return id(getattr(self.store, "_store", self.store)), getattr(self.store, "generation", None)

    def columns(self) -> list[str]:
        return list(self.store.numeric_feature_columns())

    def category_columns(self) -> list[str]:
        return category_columns(self.store.categorical_columns())

    def category_values(self, column: str) -> list[str]:
        return [str(v) for v in self.store.category_values(column)]


def _own_id(component_id: Any) -> bool:
    return isinstance(component_id, Mapping) and str(component_id.get("type", "")).startswith(("dvfr-", "dvfb-"))


def wiring_from_ctx(ctx: Any) -> RowsWiring:
    """The one place this module reads the app context (duck-typed).

    Reads ``ctx.store``; optional ``ctx.filter_inputs`` (``(name, dash.Input)`` pairs),
    ``ctx.filter_spec_fn(values: dict) -> FilterSpec`` and ``ctx.filter_reset_inputs``
    (Inputs that clear the rows, e.g. ``Input("dv-reset-filters", "n_clicks")``).
    Without ``filter_spec_fn`` the context is unfiltered. Inputs on this module's own
    ids (``dvfr-*``/``dvfb-*``) are dropped from ``filter_inputs``: the rows already
    see each other, and numeric predicates are stripped from the spec. Set
    ``ctx.filter_rows_in_context`` when the filter inputs are collected from the
    rows themselves (see :attr:`RowsWiring.spec_in_context`).
    """
    pairs = tuple(
        (str(name), inp) for name, inp in (getattr(ctx, "filter_inputs", None) or ()) if not _own_id(inp.component_id)
    )
    return RowsWiring(
        store=ctx.store,
        filter_inputs=pairs,
        spec_fn=getattr(ctx, "filter_spec_fn", None),
        reset_inputs=tuple(getattr(ctx, "filter_reset_inputs", None) or ()),
        spec_in_context=bool(getattr(ctx, "filter_rows_in_context", False)),
    )


# Columns the scene and dataset pickers own: a category filter on them would fight
# the picker (scene S1 picked while the filter keeps S0 shows nothing).
_PICKER_COLUMNS = frozenset({"scene_key", "scene_id", "scene", "position", "dataset_id"})


def category_columns(columns: Sequence[str]) -> list[str]:
    """The columns a category filter row offers: the categorical ones the pickers do not own (pure)."""
    return [str(c) for c in columns if str(c) not in _PICKER_COLUMNS]


def find_merge_column(numeric_cols: Sequence[str]) -> str | None:
    """The first numeric column whose name contains ``merge`` (case-insensitive), or ``None`` (pure, F1).

    The rail offers a row for it at launch (the "merged object" filter); a project
    without one filters merges through any feature row.
    """
    for col in numeric_cols or []:
        if "merge" in str(col).lower():
            return str(col)
    return None


def is_category_predicate(pred: Any) -> bool:
    """True for a category filter predicate (it carries ``values``) in a restore list."""
    return isinstance(pred, Mapping) and "values" in pred


def strip_numeric(spec: Any) -> Any:
    """``spec`` with its numeric range predicates removed (v1 ``numeric_ranges`` or v2 ``numeric``)."""
    if spec is None or not dataclasses.is_dataclass(spec) or isinstance(spec, type):
        return spec
    names = {f.name for f in dataclasses.fields(spec)}
    changes = {name: () for name in ("numeric_ranges", "numeric") if name in names}
    return dataclasses.replace(spec, **changes) if changes else spec


# --------------------------------------------------------------------------- ids


def fr_id(kind: str, pid: Any, **extra: Any) -> dict[str, Any]:
    """Pattern-matching id of one rows part: ``{"type": "dvfr-<kind>", "pid": pid, ...}``."""
    return {"type": f"dvfr-{kind}", "pid": pid, **extra}


# --------------------------------------------------------------------------- facts and SQL


@dataclass(frozen=True)
class ColumnFacts:
    """Project-wide facts of one numeric column (every row of the relation)."""

    column: str
    n_rows: int
    n_values: int
    lo: float | None
    hi: float | None
    quantiles: tuple[tuple[float, float], ...] = ()
    is_integer: bool = False
    min_positive: float | None = None

    @property
    def n_missing(self) -> int:
        return self.n_rows - self.n_values

    def quantile(self, percent: float | None) -> float | None:
        if percent is None:
            return None
        return dict(self.quantiles).get(float(percent))

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["quantiles"] = [list(q) for q in self.quantiles]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ColumnFacts:
        return cls(
            column=str(data["column"]),
            n_rows=int(data.get("n_rows") or 0),
            n_values=int(data.get("n_values") or 0),
            lo=_float_or_none(data.get("lo")),
            hi=_float_or_none(data.get("hi")),
            quantiles=tuple((float(p), float(v)) for p, v in data.get("quantiles") or ()),
            is_integer=bool(data.get("is_integer")),
            min_positive=_float_or_none(data.get("min_positive")),
        )


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _check_relation(relation: str) -> str:
    if not _RELATION.match(str(relation)):
        raise ValueError(f"Invalid relation name {relation!r}: use a table or view name such as 'merged'.")
    return relation


def column_facts(con: Any, column: str, relation: str = "merged") -> ColumnFacts:
    """Count, missing, range, the :data:`PERCENTILES` and integrality of ``column`` over every row.

    The range and integrality cover the finite values (the ones the histogram bins), and
    the percentiles leave NaN out as the store's percentile predicate does; a percentile
    that is still infinite is not known. An ``inf`` from a division by zero used to make
    the range unknown (an empty histogram) and reach the row's stored state as ``null``.
    A NaN is missing, like a NULL (the store's semantics), so "Include missing (n)" counts it.
    """
    _check_relation(relation)
    quoted = relation_column(con, column, relation)
    levels = ", ".join(str(p / 100.0) for p in PERCENTILES)
    finite = "FILTER (WHERE isfinite(x))"
    row = con.execute(
        f"SELECT COUNT(*), COUNT(x) FILTER (WHERE NOT isnan(x)), MIN(x) {finite}, MAX(x) {finite}, "
        f"quantile_cont(x, [{levels}]) FILTER (WHERE NOT isnan(x)), "
        f"bool_and(x = floor(x)) {finite}, MIN(x) FILTER (WHERE x > 0 AND isfinite(x)) "
        f"FROM (SELECT CAST({quoted} AS DOUBLE) AS x FROM {relation}) AS t"
    ).fetchone()
    n_rows, n_values, lo, hi, qs, integral, min_pos = row
    quantiles = tuple(
        (p, float(v)) for p, v in zip(PERCENTILES, qs or (), strict=False) if _float_or_none(v) is not None
    )
    return ColumnFacts(
        column=column,
        n_rows=int(n_rows or 0),
        n_values=int(n_values or 0),
        lo=_float_or_none(lo),
        hi=_float_or_none(hi),
        quantiles=quantiles,
        is_integer=bool(integral),
        min_positive=_float_or_none(min_pos),
    )


def numeric_predicate_sql(pred: Mapping[str, Any], relation: str = "merged") -> tuple[str, list[object]]:
    """Compile one row predicate to a WHERE fragment and its bound parameters.

    The clause is the store's own (``store_filters._numeric_part``), so a row's counts
    agree with every view: NULL and NaN are missing (DuckDB orders NaN above every
    number, so a plain ``>=`` keeps it), and a row with both sides open (a percentile
    side at 0 or 100 is open) adds no clause, ``("", [])``. A bound in
    ``"percentile"`` mode is resolved project-wide by a ``quantile_cont`` subquery
    over ``relation`` that leaves NaN out, as the store resolves it.
    """
    column = str(pred["column"])
    _check_relation(relation)
    quoted = _q(column)
    num = NumericPredicate(
        column,
        _float_or_none(pred.get("lo")),
        _float_or_none(pred.get("hi")),
        "percentile" if pred.get("mode") == "percentile" else "value",
        bool(pred.get("include_missing")),
        bool(pred.get("invert")),
    )
    # Each bound is one placeholder; a percentile's parameter is its fraction, which the
    # subquery below resolves.
    built = _numeric_part(num, lambda _column, fraction: fraction)
    if built is None:
        return "", []
    sql, params = built
    if num.mode == "percentile":
        quantile = f"(SELECT quantile_cont({quoted}, ?) FILTER (WHERE NOT isnan({quoted})) FROM {relation})"
        # Only a bare "?" is a placeholder: a column name may hold one inside its quotes.
        sql = _PLACEHOLDER_OR_IDENTIFIER.sub(lambda m: quantile if m.group(0) == "?" else m.group(0), sql)
    return sql, params


def bin_layout(facts: ColumnFacts, log: bool, nbins: int = HIST_BINS) -> tuple[float, float] | None:
    """``(start, width)`` of the histogram bins in axis units (log10 units when ``log``), or ``None``."""
    if facts.lo is None or facts.hi is None:
        return None
    if log:
        if facts.min_positive is None or facts.hi <= 0:
            return None
        start, stop = math.log10(facts.min_positive), math.log10(facts.hi)
    else:
        start, stop = facts.lo, facts.hi
    width = (stop - start) / nbins
    return start, (width if width > 0 else 1.0)


def histogram_counts(
    con: Any,
    facts: ColumnFacts,
    *,
    log: bool = False,
    where: str = "",
    params: Sequence[object] = (),
    nbins: int = HIST_BINS,
    relation: str = "merged",
) -> list[int]:
    """Counts of ``facts.column`` in the project-wide bins over the rows ``where`` keeps."""
    layout = bin_layout(facts, log, nbins)
    if layout is None:
        return [0] * nbins
    _check_relation(relation)
    quoted = relation_column(con, facts.column, relation)
    start, width = layout
    value = f"CAST({quoted} AS DOUBLE)"
    expr = f"log10({value})" if log else value
    conds = [f"{quoted} IS NOT NULL", f"isfinite({value})"]
    if log:
        conds.append(f"{value} > 0")
    if where:
        conds.append(f"({where})")
    rows = con.execute(
        f"SELECT LEAST(GREATEST(CAST(floor((v - ?) / ?) AS BIGINT), 0), ?) AS b, COUNT(*) "
        f"FROM (SELECT {expr} AS v FROM {relation} WHERE {' AND '.join(conds)}) AS t GROUP BY b",
        [start, width, nbins - 1, *params],
    ).fetchall()
    counts = [0] * nbins
    for b, n in rows:
        counts[int(b)] = int(n)
    return counts


def context_counts(
    con: Any,
    column: str,
    pred: Mapping[str, Any] | None,
    *,
    where: str = "",
    params: Sequence[object] = (),
    relation: str = "merged",
) -> tuple[int, int, int]:
    """``(rows, rows with a value, rows the predicate keeps)`` among the rows ``where`` keeps.

    A NaN is no value, as in the store (:func:`numeric_predicate_sql`).
    """
    _check_relation(relation)
    quoted = relation_column(con, column, relation)
    pred_sql, pred_params = numeric_predicate_sql(pred, relation) if pred else ("", [])
    kept = f"COUNT(*) FILTER (WHERE {pred_sql})" if pred_sql else "COUNT(*)"
    clause = f" WHERE {where}" if where else ""
    missing = _missing_sql(quoted)
    row = con.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE NOT {missing}), {kept} FROM {relation}{clause}",
        [*pred_params, *params],
    ).fetchone()
    return int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)


def numeric_ranges_v1(
    preds: Sequence[Mapping[str, Any]], facts_for: Callable[[str], ColumnFacts]
) -> tuple[tuple[tuple[str, float, float], ...], tuple[str, ...]]:
    """Map predicates onto FilterSpec v1 ``numeric_ranges`` until FilterSpec v2 lands.

    v1 compiles ``"col" BETWEEN lo AND hi``, which cannot keep missing values or invert,
    so those predicates are returned as unsupported columns instead. Open bounds become
    -inf/+inf; percentile bounds are resolved with ``facts_for(column)``.
    """
    ranges: list[tuple[str, float, float]] = []
    unsupported: list[str] = []
    for pred in preds:
        column = str(pred["column"])
        if pred.get("include_missing") or pred.get("invert"):
            unsupported.append(column)
            continue
        lo, hi = _float_or_none(pred.get("lo")), _float_or_none(pred.get("hi"))
        if pred.get("mode") == "percentile":
            facts = facts_for(column)
            lo, hi = facts.quantile(lo), facts.quantile(hi)
        ranges.append((column, -math.inf if lo is None else lo, math.inf if hi is None else hi))
    return tuple(ranges), tuple(unsupported)


# --------------------------------------------------------------------------- row state (pure)


def nice_step(facts: ColumnFacts) -> float:
    """Input step: 1 for an integer column, else about 1/200 of the range on a 1-2-5 scale."""
    if facts.is_integer:
        return 1.0
    span = (facts.hi or 0.0) - (facts.lo or 0.0)
    if span <= 0:
        return 1.0
    raw = span / 200.0
    exp = math.floor(math.log10(raw))
    for mult in (1, 2, 5, 10):
        if raw <= mult * 10**exp:
            return float(mult * 10**exp)
    return float(10 ** (exp + 1))  # pragma: no cover - the loop always returns


def _digits(facts: ColumnFacts) -> int:
    if facts.is_integer:
        return 2
    step = nice_step(facts)
    return max(0, math.ceil(-math.log10(step)) + 1)


def display_number(value: float | None, facts: ColumnFacts) -> float | None:
    """``value`` rounded for an input box (a tenth of a step), or ``None``."""
    if value is None:
        return None
    rounded = round(float(value), _digits(facts))
    return float(int(rounded)) if rounded == int(rounded) else rounded


def new_row_state(column: str, facts: ColumnFacts) -> dict[str, Any]:
    """An untouched row: full range, missing hidden once narrowed, linear histogram."""
    return {
        "column": column,
        "mode": "value",
        "lo": None,
        "hi": None,
        "plo": None,
        "phi": None,
        "include_missing": False,
        "invert": False,
        "log": False,
        "preset": "all",
        "facts": facts.to_dict(),
    }


def _facts_of(state: Mapping[str, Any]) -> ColumnFacts:
    return ColumnFacts.from_dict(state.get("facts") or {"column": state.get("column", "")})


def _normalized_values(lo: float | None, hi: float | None, facts: ColumnFacts) -> tuple[float | None, float | None]:
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    if facts.lo is not None and lo is not None and lo <= facts.lo:
        lo = None
    if facts.hi is not None and hi is not None and hi >= facts.hi:
        hi = None
    return lo, hi


def _with_values(state: Mapping[str, Any], lo: float | None, hi: float | None) -> dict[str, Any]:
    lo, hi = _normalized_values(lo, hi, _facts_of(state))
    preset = "all" if lo is None and hi is None else CUSTOM
    return {**state, "mode": "value", "lo": lo, "hi": hi, "plo": None, "phi": None, "preset": preset}


def _with_preset(state: Mapping[str, Any], key: str) -> dict[str, Any]:
    if key not in PRESETS or key == "all":
        return _with_values(state, None, None)
    facts = _facts_of(state)
    plo, phi = PRESETS[key]
    return {
        **state,
        "mode": "percentile",
        "plo": plo,
        "phi": phi,
        "lo": facts.quantile(plo),
        "hi": facts.quantile(phi),
        "preset": key,
    }


def apply_row_event(state: Mapping[str, Any], event: str, value: Any) -> dict[str, Any]:
    """The row state after one user event (pure).

    Events: ``min``/``max`` (a typed bound; blank opens it), ``preset`` (a
    :data:`PRESETS` key), ``brush`` (``(a, b)`` in histogram axis units),
    ``missing``/``invert``/``log`` (booleans). A typed bound at or beyond the column's
    range opens that side, so typing the minimum leaves the row untouched.
    """
    if event in ("min", "max"):
        typed = _float_or_none(value)
        lo = typed if event == "min" else _float_or_none(state.get("lo"))
        hi = typed if event == "max" else _float_or_none(state.get("hi"))
        return _with_values(state, lo, hi)
    if event == "preset":
        return _with_preset(state, str(value or "all"))
    if event == "brush":
        a, b = (_float_or_none(v) for v in value)
        if a is None or b is None:
            return dict(state)
        if state.get("log"):
            a, b = 10.0**a, 10.0**b
        facts = _facts_of(state)
        return _with_values(state, display_number(min(a, b), facts), display_number(max(a, b), facts))
    if event == "missing":
        return {**state, "include_missing": bool(value)}
    if event == "invert":
        return {**state, "invert": bool(value)}
    if event == "log":
        return {**state, "log": bool(value) and _facts_of(state).min_positive is not None}
    raise ValueError(f"Unknown filter row event {event!r}.")


def is_narrowed(state: Mapping[str, Any]) -> bool:
    """True when the row's range is narrower than the column's full range."""
    if state.get("mode") == "percentile":
        return state.get("plo") is not None or state.get("phi") is not None
    return state.get("lo") is not None or state.get("hi") is not None


def row_predicate(state: Mapping[str, Any]) -> RowPredicate | None:
    """The FilterSpec v2 numeric predicate of a row, or ``None`` for an untouched row (no clause)."""
    if not is_narrowed(state):
        return None
    percentile = state.get("mode") == "percentile"
    lo = _float_or_none(state.get("plo") if percentile else state.get("lo"))
    hi = _float_or_none(state.get("phi") if percentile else state.get("hi"))
    return RowPredicate(
        column=str(state["column"]),
        lo=lo,
        hi=hi,
        mode="percentile" if percentile else "value",
        include_missing=bool(state.get("include_missing")),
        invert=bool(state.get("invert")),
    )


def state_from_predicate(pred: Mapping[str, Any], facts: ColumnFacts) -> dict[str, Any]:
    """Rebuild a row state from a saved predicate (a preset or view config restore)."""
    state = new_row_state(str(pred["column"]), facts)
    lo, hi = _float_or_none(pred.get("lo")), _float_or_none(pred.get("hi"))
    if pred.get("mode") == "percentile":
        key = next((k for k, v in PRESETS.items() if v == (lo, hi) and k != "all"), CUSTOM)
        state.update(
            mode="percentile",
            plo=lo,
            phi=hi,
            lo=facts.quantile(lo) if lo is not None else None,
            hi=facts.quantile(hi) if hi is not None else None,
            preset=key,
        )
    else:
        state = _with_values(state, lo, hi)
    state["include_missing"] = bool(pred.get("include_missing"))
    state["invert"] = bool(pred.get("invert"))
    return state


def input_display(state: Mapping[str, Any]) -> tuple[Any, Any]:
    """What the Min/Max boxes show: the bound (rounded when it came from a percentile) or ``""``."""
    facts = _facts_of(state)
    percentile = state.get("mode") == "percentile"
    out: list[Any] = []
    for key in ("lo", "hi"):
        v = _float_or_none(state.get(key))
        if v is None:
            out.append("")
        else:
            out.append(display_number(v, facts) if percentile else v)
    return out[0], out[1]


def missing_toggle(state: Mapping[str, Any]) -> tuple[bool, bool]:
    """``(checked, disabled)``: an untouched row keeps missing values, so the toggle shows on and locked."""
    if not is_narrowed(state):
        return True, True
    return bool(state.get("include_missing")), False


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    av = abs(value)
    if av != 0 and (av >= 1e5 or av < 1e-3):
        return f"{value:.3g}"
    return f"{value:,.4g}" if av < 1000 else f"{value:,.0f}"


def footer_text(state: Mapping[str, Any], n_context: int, n_kept: int) -> str:
    """The row's one-line summary: what it keeps among the rows the other filters keep."""
    if not is_narrowed(state):
        return f"Full range · not filtering ({n_context:,} objects)"
    pct = f" ({100.0 * n_kept / n_context:.1f}%)" if n_context else ""
    return f"Keeps {n_kept:,} of {n_context:,}{pct}"


# --------------------------------------------------------------------------- figure


def mini_histogram_figure(
    counts: Sequence[int],
    project_counts: Sequence[int] | None,
    state: Mapping[str, Any],
    *,
    nbins: int = HIST_BINS,
) -> Any:
    """The row's mini histogram: context counts, project counts as a ghost, the range shaded.

    Axis units are the column's values, or log10 of them when the row's ``log`` is on.
    Bars inside the kept range use the accent colour (outside it when inverted).
    """
    import plotly.graph_objects as go

    facts = _facts_of(state)
    log = bool(state.get("log")) and facts.min_positive is not None
    layout = bin_layout(facts, log, nbins)
    fig = go.Figure()
    base = {
        "height": 64,
        "margin": {"l": 2, "r": 2, "t": 2, "b": 16},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "showlegend": False,
        "bargap": 0.05,
        "barmode": "overlay",
        "dragmode": "select",
        "selectdirection": "h",
        "yaxis": {"visible": False, "fixedrange": True},
        "font": {"size": 9, "color": "#909296"},
    }
    if layout is None:
        fig.update_layout(**base, xaxis={"visible": False, "fixedrange": True})
        return fig
    start, width = layout
    centers = [start + (i + 0.5) * width for i in range(nbins)]

    def axis(v: float | None) -> float | None:
        if v is None:
            return None
        if log:
            return math.log10(v) if v > 0 else start
        return v

    lo, hi = axis(_float_or_none(state.get("lo"))), axis(_float_or_none(state.get("hi")))
    narrowed = is_narrowed(state)
    invert = bool(state.get("invert"))
    colors = []
    for c in centers:
        inside = (lo is None or c >= lo) and (hi is None or c <= hi)
        keep = (not inside) if (invert and narrowed) else inside
        colors.append(_INSIDE if (keep or not narrowed) else _OUTSIDE)
    if project_counts is not None and list(project_counts) != list(counts):
        fig.add_bar(x=centers, y=list(project_counts), width=width, marker_color=_GHOST, hoverinfo="skip")
    fig.add_bar(
        x=centers,
        y=list(counts),
        width=width,
        marker_color=colors,
        hovertemplate="%{y:,}<extra></extra>",
    )
    x0, x1 = start, start + nbins * width
    if narrowed:
        spans = [(lo if lo is not None else x0, hi if hi is not None else x1)]
        if invert:
            spans = [s for s in ((x0, spans[0][0]), (spans[0][1], x1)) if s[1] > s[0]]
        for a, b in spans:
            fig.add_vrect(x0=a, x1=b, fillcolor=_SHADE, line_width=0, layer="below")
    xaxis: dict[str, Any] = {"range": [x0, x1], "fixedrange": True, "showgrid": False, "zeroline": False}
    if log:
        decades = list(range(math.ceil(x0), math.floor(x1) + 1))
        xaxis.update(tickvals=decades, ticktext=[f"{10.0**d:g}" for d in decades])
    else:
        xaxis.update(nticks=4)
    fig.update_layout(**base, xaxis=xaxis)
    return fig


# --------------------------------------------------------------------------- background work


class _Jobs:
    """Bounded cache of background query results; callers wait briefly and poll the rest.

    A query that finishes within the wait returns at once; a slower one keeps running on
    a worker thread and the row polls it from a ``dcc.Interval``, so no callback holds a
    Dash worker for more than :data:`_WAIT_S` seconds.
    """

    def __init__(self, workers: int = 2, keep: int = 512) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bfs-dv-filter-rows")
        self._futures: OrderedDict[Any, Future] = OrderedDict()
        self._keep = keep
        self._lock = threading.Lock()

    def run(self, key: Any, fn: Callable[[], Any], wait: float = _WAIT_S) -> tuple[bool, Any]:
        """``(True, result)`` when ready within ``wait`` s, else ``(False, None)``; a job's error is raised."""
        with self._lock:
            fut = self._futures.get(key)
            if fut is None or (fut.done() and fut.exception() is not None):
                fut = self._pool.submit(fn)
                self._futures[key] = fut
                while len(self._futures) > self._keep:
                    self._futures.popitem(last=False)
            else:
                self._futures.move_to_end(key)
        try:
            return True, fut.result(timeout=wait)
        except FutureTimeout:
            return False, None


_JOBS = _Jobs()


# --------------------------------------------------------------------------- components


def _row_label(column: str, labels: Mapping[str, str]) -> str:
    label = labels.get(column, column)
    unit = classify_column(column).unit
    return label if (not unit or unit in label) else f"{label} ({unit})"


def filter_row(pid: str, state: Mapping[str, Any], *, label: str) -> Any:
    """One filter row for ``state`` (see :func:`new_row_state`)."""
    import dash_mantine_components as dmc
    from dash import dcc, html

    column = str(state["column"])
    facts = _facts_of(state)
    step = nice_step(facts)
    lo_show, hi_show = input_display(state)
    checked, disabled = missing_toggle(state)
    log_ok = facts.min_positive is not None and (facts.lo or 0) > 0
    rid = {"col": column}
    number_kwargs = {
        "size": "xs",
        "step": step,
        "debounce": 500,
        "allowDecimal": not facts.is_integer,
        "hideControls": True,
        "style": {"flex": 1, "minWidth": 0},
    }
    return dmc.Paper(
        [
            dmc.Group(
                [
                    html.Div(
                        dmc.Text(label, size="sm", fw=500, truncate="end"),
                        title=column,
                        style={"flex": 1, "minWidth": 0},
                    ),
                    dmc.ActionIcon(
                        fb.icon("tabler:x", 14),
                        id=fr_id("remove", pid, **rid),
                        variant="subtle",
                        color="gray",
                        size="sm",
                        **fb.attrs({"aria-label": f"Remove the {column} filter"}),
                    ),
                ],
                gap=4,
                wrap="nowrap",
                justify="space-between",
            ),
            dmc.Group(
                [
                    dmc.NumberInput(
                        id=fr_id("min", pid, **rid),
                        value=lo_show,
                        placeholder=f"min {_fmt(facts.lo)}",
                        **number_kwargs,
                    ),
                    dmc.Text("–", size="xs", c="dimmed"),
                    dmc.NumberInput(
                        id=fr_id("max", pid, **rid),
                        value=hi_show,
                        placeholder=f"max {_fmt(facts.hi)}",
                        **number_kwargs,
                    ),
                ],
                gap=4,
                wrap="nowrap",
            ),
            dmc.SegmentedControl(
                id=fr_id("preset", pid, **rid),
                data=[{"value": k, "label": text} for k, text in _PRESET_LABELS],
                value=state.get("preset") or "all",
                size="xs",
                fullWidth=True,
            ),
            dcc.Graph(
                id=fr_id("hist", pid, **rid),
                figure=mini_histogram_figure([0] * HIST_BINS, None, state),
                config={"displayModeBar": False, "doubleClick": False, "scrollZoom": False},
                style={"height": "64px"},
            ),
            dmc.Group(
                [
                    dmc.Checkbox(
                        id=fr_id("missing", pid, **rid),
                        label=f"Include missing ({facts.n_missing:,})",
                        checked=checked,
                        disabled=disabled,
                        size="xs",
                    ),
                    dmc.Checkbox(
                        id=fr_id("invert", pid, **rid),
                        label="Invert",
                        checked=bool(state.get("invert")),
                        size="xs",
                    ),
                    html.Span(
                        dmc.Checkbox(
                            id=fr_id("log", pid, **rid),
                            label="Log",
                            checked=bool(state.get("log")),
                            disabled=not log_ok,
                            size="xs",
                        ),
                        title="" if log_ok else "Log scale needs a column with only positive values",
                    ),
                ],
                gap="xs",
                wrap="wrap",
            ),
            dmc.Text(id=fr_id("foot", pid, **rid), size="xs", c="dimmed", children=""),
            dcc.Store(id=fr_id("state", pid, **rid), data=dict(state)),
            dcc.Interval(id=fr_id("tick", pid, **rid), interval=_TICK_MS, disabled=True, n_intervals=0),
        ],
        id=fr_id("row", pid, **rid),
        p="xs",
        withBorder=True,
        radius="sm",
        style={"display": "flex", "flexDirection": "column", "gap": "6px"},
    )


def category_row_state(column: str | None = None, values: Sequence[Any] = (), exclude: bool = False) -> dict:
    """A category row's state: its column, the values it keeps (or drops) and whether it excludes."""
    return {"column": column or None, "values": [str(v) for v in values or []], "exclude": bool(exclude)}


def category_row(pid: str, key: str, state: Mapping[str, Any], *, columns: Sequence[str], values: Sequence[str]) -> Any:
    """One category filter row under the row key ``key`` (a column, its values, Exclude, remove)."""
    import dash_mantine_components as dmc
    from dash import dcc

    rid = {"key": key}
    column = state.get("column")
    return dmc.Paper(
        [
            dmc.Group(
                [
                    dmc.Select(
                        id=fr_id("ccol", pid, **rid),
                        data=[{"value": c, "label": c} for c in columns],
                        value=column,
                        placeholder="Category column",
                        searchable=True,
                        size="xs",
                        style={"flex": 1, "minWidth": 0},
                    ),
                    dmc.ActionIcon(
                        fb.icon("tabler:x", 14),
                        id=fr_id("cremove", pid, **rid),
                        variant="subtle",
                        color="gray",
                        size="sm",
                        **fb.attrs({"aria-label": "Remove this category filter"}),
                    ),
                ],
                gap=4,
                wrap="nowrap",
            ),
            dmc.MultiSelect(
                id=fr_id("cvals", pid, **rid),
                data=[{"value": v, "label": v} for v in values],
                value=list(state.get("values") or []),
                placeholder="Values to keep" if not state.get("exclude") else "Values to drop",
                searchable=True,
                clearable=True,
                size="xs",
            ),
            dmc.Checkbox(
                id=fr_id("cexclude", pid, **rid),
                label="Exclude these values",
                checked=bool(state.get("exclude")),
                size="xs",
            ),
            dcc.Store(id=fr_id("cstate", pid, **rid), data=dict(state)),
        ],
        id=fr_id("crow", pid, **rid),
        p="xs",
        withBorder=True,
        radius="sm",
        style={"display": "flex", "flexDirection": "column", "gap": "6px"},
    )


def filter_rows(
    pid: str = "dvfr",
    *,
    add_text: str = "Add feature filter",
    rows: Sequence[Any] = (),
    with_categories: bool = True,
) -> Any:
    """The rows block: an "add" feature browser, the rows, and the published predicates stores.

    ``{"type": "dvfr-spec", "pid": pid}`` ``data`` holds the active feature
    predicates and ``{"type": "dvfr-cspec", "pid": pid}`` the category ones; writing
    a list of predicates to ``{"type": "dvfr-restore", "pid": pid}`` ``data``
    rebuilds the rows from a saved view.
    """
    import dash_mantine_components as dmc
    from dash import dcc, html

    column = {"display": "flex", "flexDirection": "column", "gap": "8px"}
    adders: list[Any] = [fb.feature_browser(pid, show_value=False, button_text=add_text, source="numeric")]
    if with_categories:
        adders.append(
            dmc.Button(
                "Add category filter",
                id=fr_id("cadd", pid),
                variant="light",
                size="xs",
                leftSection=fb.icon("tabler:category-plus", 14),
            )
        )
    return html.Div(
        [
            dmc.Group(adders, gap="xs"),
            html.Div(list(rows), id=fr_id("rows", pid), style=column),
            html.Div([], id=fr_id("crows", pid), style=column),
            dcc.Store(id=fr_id("spec", pid), data=[]),
            dcc.Store(id=fr_id("cspec", pid), data=[]),
            # {} until a view restores rows (a list): a Store mounted with None reports a
            # change at page load, which re-ran both rows callbacks for nothing.
            dcc.Store(id=fr_id("restore", pid), data={}),
        ],
        id=fr_id("block", pid),
        style=column,
    )


def initial_rows(store: Any, pid: str, columns: Sequence[str], relation: str = "merged") -> list[Any]:
    """Untouched rows for ``columns`` to open the block with (they add no clause until narrowed)."""
    if not columns:
        return []
    labels = fb.display_labels(store.numeric_feature_columns())
    con = store._con.cursor()
    try:
        facts = [column_facts(con, str(c), relation) for c in columns]
    finally:
        con.close()
    return [filter_row(pid, new_row_state(f.column, f), label=_row_label(f.column, labels)) for f in facts]


def components(ctx: Any) -> list[Any]:
    """The rail's feature-filter block (instance ``dvfr``)."""
    del ctx
    return [filter_rows("dvfr")]


# --------------------------------------------------------------------------- callbacks


def register(app: Any, ctx: Any) -> None:
    """Register the row callbacks (and the feature browser's, once per app) on Dash's global registry."""
    from dash import ALL, MATCH, Input, Output, Patch, State, callback, no_update
    from dash import ctx as dash_ctx

    fb.register(app, ctx)
    wiring = wiring_from_ctx(ctx)
    facts_cache: dict[tuple[tuple[int, int | None], str], ColumnFacts] = {}
    facts_lock = threading.Lock()

    def facts_for(column: str) -> ColumnFacts:
        key = (wiring.token(), column)
        with facts_lock:
            cached = facts_cache.get(key)
        if cached is not None:
            return cached
        con = wiring.connection()
        try:
            facts = column_facts(con, column, wiring.relation)
        finally:
            con.close()
        with facts_lock:
            facts_cache[key] = facts
        return facts

    def labels() -> dict[str, str]:
        return fb.display_labels(wiring.columns())

    def build_row(pid: str, state: Mapping[str, Any]) -> Any:
        return filter_row(pid, state, label=_row_label(str(state["column"]), labels()))

    @callback(
        Output(fr_id("rows", MATCH), "children"),
        Input(fb.fb_id("picked", MATCH), "data"),
        Input(fr_id("remove", MATCH, col=ALL), "n_clicks"),
        Input(fr_id("restore", MATCH), "data"),
        *wiring.reset_inputs,
        State(fr_id("state", MATCH, col=ALL), "id"),
        State(fr_id("block", MATCH), "id"),
        prevent_initial_call=True,
    )
    def _rows(picked, _removes, restore, *rest):
        row_ids, block_id = rest[-2], rest[-1]
        pid = block_id["pid"]
        present = [rid["col"] for rid in row_ids or []]
        trig = dash_ctx.triggered_id
        if isinstance(trig, Mapping) and trig.get("type") == "dvfr-remove":
            if not dash_ctx.triggered[0].get("value") or trig["col"] not in present:
                return no_update
            patch = Patch()
            del patch[present.index(trig["col"])]
            return patch
        if isinstance(trig, Mapping) and trig.get("type") == "dvfr-restore":
            if not isinstance(restore, list):
                return no_update
            numeric = [p for p in restore if not is_category_predicate(p)]
            return [build_row(pid, state_from_predicate(p, facts_for(str(p["column"])))) for p in numeric]
        if isinstance(trig, Mapping) and trig.get("type") == "dvfb-picked":
            column = picked.get("column") if isinstance(picked, Mapping) else None
            if not column or column in present:
                return no_update
            patch = Patch()
            patch.append(build_row(pid, new_row_state(column, facts_for(column))))
            return patch
        if trig is not None and dash_ctx.triggered[0].get("value"):  # a documented reset input
            return []
        return no_update

    def build_category_row(pid: str, state: Mapping[str, Any]) -> Any:
        column = state.get("column")
        values = wiring.category_values(str(column)) if column else []
        return category_row(pid, secrets.token_hex(4), state, columns=wiring.category_columns(), values=values)

    @callback(
        Output(fr_id("crows", MATCH), "children"),
        Input(fr_id("cadd", MATCH), "n_clicks"),
        Input(fr_id("cremove", MATCH, key=ALL), "n_clicks"),
        Input(fr_id("restore", MATCH), "data"),
        *wiring.reset_inputs,
        State(fr_id("cstate", MATCH, key=ALL), "id"),
        State(fr_id("block", MATCH), "id"),
        prevent_initial_call=True,
    )
    def _category_rows(_add, _removes, restore, *rest):
        row_ids, block_id = rest[-2], rest[-1]
        pid = block_id["pid"]
        present = [rid["key"] for rid in row_ids or []]
        trig = dash_ctx.triggered_id
        kind = trig.get("type") if isinstance(trig, Mapping) else None
        if kind == "dvfr-restore":
            if not isinstance(restore, list):
                return no_update
            return [
                build_category_row(pid, category_row_state(p.get("column"), p.get("values"), p.get("exclude")))
                for p in restore
                if is_category_predicate(p)
            ]
        if not (dash_ctx.triggered and dash_ctx.triggered[0].get("value")):
            return no_update  # a row mounting reports its remove button with no click
        if kind == "dvfr-cremove":
            if trig["key"] not in present:
                return no_update
            patch = Patch()
            del patch[present.index(trig["key"])]
            return patch
        if kind == "dvfr-cadd":
            patch = Patch()
            patch.append(build_category_row(pid, category_row_state()))
            return patch
        return [] if trig is not None else no_update  # a documented reset input

    crow = {"key": MATCH}

    @callback(
        Output(fr_id("cstate", MATCH, **crow), "data"),
        Output(fr_id("cvals", MATCH, **crow), "data"),
        Output(fr_id("cvals", MATCH, **crow), "value"),
        Output(fr_id("cvals", MATCH, **crow), "placeholder"),
        Input(fr_id("ccol", MATCH, **crow), "value"),
        Input(fr_id("cvals", MATCH, **crow), "value"),
        Input(fr_id("cexclude", MATCH, **crow), "checked"),
        State(fr_id("cstate", MATCH, **crow), "data"),
        prevent_initial_call=True,
    )
    def _category_edit(column, values, exclude, state):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping):
            return (no_update,) * 4
        state = dict(state or category_row_state())
        placeholder = "Values to drop" if exclude else "Values to keep"
        if trig.get("type") == "dvfr-ccol":
            if column == state.get("column"):
                return no_update, no_update, no_update, placeholder
            options = wiring.category_values(str(column)) if column else []
            new = category_row_state(column, [], state.get("exclude"))
            return new, [{"value": v, "label": v} for v in options], [], placeholder
        new = category_row_state(state.get("column"), values, exclude)
        return new, no_update, no_update, placeholder

    @callback(
        Output(fr_id("cspec", MATCH), "data"),
        Input(fr_id("cstate", MATCH, key=ALL), "data"),
        # The block opens with no category rows (the store starts at []); an added or
        # removed row still fires this, as its ALL Input changes.
        prevent_initial_call=True,
    )
    def _category_spec(states):
        return [dict(s) for s in states or [] if s and s.get("column") and s.get("values")]

    row = {"col": MATCH}

    @callback(
        Output(fr_id("state", MATCH, **row), "data"),
        Output(fr_id("min", MATCH, **row), "value"),
        Output(fr_id("max", MATCH, **row), "value"),
        Output(fr_id("preset", MATCH, **row), "value"),
        Output(fr_id("missing", MATCH, **row), "checked"),
        Output(fr_id("missing", MATCH, **row), "disabled"),
        Input(fr_id("min", MATCH, **row), "value"),
        Input(fr_id("max", MATCH, **row), "value"),
        Input(fr_id("preset", MATCH, **row), "value"),
        Input(fr_id("missing", MATCH, **row), "checked"),
        Input(fr_id("invert", MATCH, **row), "checked"),
        Input(fr_id("log", MATCH, **row), "checked"),
        Input(fr_id("hist", MATCH, **row), "selectedData"),
        State(fr_id("state", MATCH, **row), "data"),
        prevent_initial_call=True,
    )
    def _edit(lo, hi, preset, missing, invert, log, selected, state):
        trig = dash_ctx.triggered_id
        if not isinstance(trig, Mapping) or not state:
            return (no_update,) * 6
        kind = str(trig.get("type", "")).removeprefix("dvfr-")
        if kind == "hist":
            box = (selected or {}).get("range", {}).get("x") if isinstance(selected, Mapping) else None
            if not box or len(box) != 2:
                return (no_update,) * 6
            new = apply_row_event(state, "brush", box)
        else:
            value = {"min": lo, "max": hi, "preset": preset, "missing": missing, "invert": invert, "log": log}[kind]
            new = apply_row_event(state, kind, value)
        lo_show, hi_show = input_display(new)
        checked, disabled = missing_toggle(new)
        preset_out = new.get("preset") if new.get("preset") in PRESETS else None
        return new, lo_show, hi_show, preset_out, checked, disabled

    @callback(
        Output(fr_id("spec", MATCH), "data"),
        Input(fr_id("state", MATCH, col=ALL), "data"),
        # Rows open untouched (the store starts at []); an added or removed row still
        # fires this, as its ALL Input changes.
        prevent_initial_call=True,
    )
    def _spec(states):
        return [pred for s in states or [] if s and (pred := row_predicate(s))]

    filter_names = [name for name, _ in wiring.filter_inputs]
    # The other rows' predicates: an Input, unless the filter inputs already carry them.
    spec_dep = (State if wiring.spec_in_context else Input)(fr_id("spec", MATCH), "data")

    @callback(
        Output(fr_id("hist", MATCH, **row), "figure"),
        Output(fr_id("foot", MATCH, **row), "children"),
        Output(fr_id("missing", MATCH, **row), "label"),
        Output(fr_id("tick", MATCH, **row), "disabled"),
        Input(fr_id("state", MATCH, **row), "data"),
        Input(fr_id("tick", MATCH, **row), "n_intervals"),
        *(inp for _, inp in wiring.filter_inputs),
        spec_dep,
    )
    def _render(state, _tick, *rest):
        *filter_values, spec = rest
        if not state:
            return no_update, no_update, no_update, True
        column = str(state["column"])
        facts = _facts_of(state)
        log = bool(state.get("log")) and facts.min_positive is not None
        others = [p for p in spec or [] if p.get("column") != column]
        try:
            where, params = wiring.context(dict(zip(filter_names, filter_values, strict=False)), others)
            pred = row_predicate(state)
            token = wiring.token()

            def compute() -> dict[str, Any]:
                con = wiring.connection()
                try:
                    return {
                        "counts": histogram_counts(con, facts, log=log, where=where, params=params),
                        "project": histogram_counts(con, facts, log=log) if where else None,
                        "n": context_counts(con, column, pred, where=where, params=params),
                    }
                finally:
                    con.close()

            key = (token, column, log, where, json.dumps(params, default=str), json.dumps(pred, sort_keys=True))
            ready, result = _JOBS.run(key, compute)
        except Exception as exc:
            logger.warning("Feature filter row %s failed", column, exc_info=True)
            return no_update, f"Could not summarize {column}: {exc}", no_update, True
        if not ready:
            return no_update, "Computing…", no_update, False
        n_context, n_values, n_kept = result["n"]
        project = result["project"] if result["project"] is not None else result["counts"]
        figure = mini_histogram_figure(result["counts"], project, state)
        label = f"Include missing ({n_context - n_values:,})"
        return figure, footer_text(state, n_context, n_kept), label, True
