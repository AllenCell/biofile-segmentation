"""
Aggregated histogram / box / violin figures for the Data Viewer.

The raw distribution charts query every filtered row and let Plotly Express put
every value into the figure (7-15 MB per panel on a 645k-object lattice). This
module computes what plotly.js would compute from those rows INSIDE DuckDB and
sends only the result, so the browser renders the same chart from KB of data:

- **histogram**: plotly.js' own auto-bin edges (a port of ``Axes.autoBin`` and
  ``autoShiftNumericBins`` for ``nbinsx``, shared by every color group like the
  ``bingroup`` Plotly Express sets) and the exact per-bin counts, sent as a
  ``histfunc="sum"`` histogram with explicit ``xbins``. Each bin is represented
  by its smallest and largest raw value so plotly.js derives the same hover
  labels (bin span or exact value) it derived from the raw rows.
- **box**: q1/median/q3 with plotly.js' default ``linear`` quartile method
  (Hazen: position ``p * n - 0.5``, which is ``numpy.quantile(...,
  method="hazen")``), fences at 1.5 IQR clipped to the data exactly as plotly.js'
  ``findBin`` search does, and the outliers. At most :data:`BOX_OUTLIER_CAP`
  outliers per group are sent, evenly spaced by rank so the subset follows the
  outliers' distribution and keeps the minimum and maximum; the hover discloses
  when that happens. The trace uses ``go.Box``'s precomputed-statistics input.
- **violin**: plotly.js has no precomputed-KDE input, so a group of more than
  :data:`VIOLIN_SAMPLE_SIZE` values is sent as a sorted quantile sample built so
  that plotly.js' own statistics over it are EXACTLY the full group's (q1,
  median, q3, fences, min, max) and its KDE uses the full group's bandwidth
  (plotly.js' rule, ``max(1.059 * min(sd, IQR / 1.349) * n^-0.2, span / 100)``,
  set explicitly; DuckDB's ``sd`` can differ from plotly.js' summation in the
  last digits, about 1e-9 relative on badly conditioned data). Only the KDE is
  then an estimate: an evenly-ranked
  sample of 2,002 points against the full data, with the same kernel and
  bandwidth (within about 1% of the peak density on the lattice data). Smaller
  groups are sent raw, so they are unchanged. The hover discloses the sampling.

Groups follow the raw builders in :mod:`bfs2.analytics.track_plots`, through
their own helpers: the color column is split by under the same rule (dropped,
with the same note, when it is entirely NULL or continuous), NULL rows form
their own group under the same label ('unclassified' for a class column,
'(none)' otherwise) and groups come in the same natural order, NULL last.
Colors, legend, axis titles, notes, empty-figure messages and every layout
property come from running Plotly Express on one row per group, so they match
exactly; only the trace data is replaced. NaN/inf values are ignored, as
plotly.js ignores them.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .store_filters import _q
from .track_plots import (
    _MAX_NUMERIC_GROUPS,
    ChartSpec,
    _add_note,
    _apply_theme,
    _bin_axis_request,
    _color_kwargs,
    _continuous_color_note,
    _empty_figure,
    _empty_frame_message,
    _label_missing,
    _no_y_values_message,
    _normalize_color_by,
    _numeric_continuous_reason,
    _sort_by_order,
    _split_column,
    short_axis_label,
)

__all__ = [
    "BOX_OUTLIER_CAP",
    "DIST_KINDS",
    "VIOLIN_SAMPLE_SIZE",
    "DistributionAggregate",
    "GroupAggregate",
    "HistogramBins",
    "aggregate_distribution",
    "build_distribution_figure",
    "supports_aggregation",
]

DIST_KINDS = ("histogram", "box", "violin")

# Outliers sent per box (beyond this, an evenly ranked subset that keeps min and max).
BOX_OUTLIER_CAP = 1000

# A violin group with more values than this is sent as a quantile sample of
# exactly this many points. It must be 4k + 2: then plotly.js' Hazen positions
# for q1 and q3 fall on whole indices and the median on a .5 between two equal
# values, so the sample reproduces all three exactly.
_VIOLIN_QUARTER = 500
VIOLIN_SAMPLE_SIZE = 4 * _VIOLIN_QUARTER + 2

# plotly.js constants (src/lib/search.js roundingError, Math.LN10).
_FIND_BIN_EPS = 1e-9
_LN10 = 2.302585092994046
# plotly.js stops generating histogram bins after this many.
_MAX_BINS = 1_000_000


@dataclass(frozen=True)
class HistogramBins:
    """Bin spec shared by every histogram trace (plotly.js ``xbins``)."""

    start: float
    end: float
    size: float
    n_bins: int


@dataclass(frozen=True)
class GroupAggregate:
    """Server-side summary of one color group's finite values.

    ``key`` is the group value cast to VARCHAR (``None`` for the NULL group, or
    for the single group when nothing is colored). Statistics are ``None`` when
    the group has no finite value. ``points`` holds the outliers (box), the
    values plotly.js computes the violin from (violin), or nothing (histogram).
    ``hist_x``/``hist_y`` hold one or two raw values per non-empty bin and their
    weights (the bin count on the first, 0 on the second).
    """

    key: str | None
    n_rows: int
    n: int
    vmin: float | None = None
    vmax: float | None = None
    mean: float | None = None
    std: float | None = None
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    lowerfence: float | None = None
    upperfence: float | None = None
    n_outliers: int = 0
    points: tuple[float, ...] = ()
    sampled: bool = False
    bandwidth: float | None = None
    hist_x: tuple[float, ...] = ()
    hist_y: tuple[int, ...] = ()


@dataclass(frozen=True)
class DistributionAggregate:
    """Everything :func:`build_distribution_figure` needs, a few KB in size.

    ``color_by`` is the requested color column and ``split_by`` the column the
    groups split by: ``color_by``, or ``None`` when it is unset or was dropped
    (entirely NULL, or continuous), in which case ``note`` says why, as the raw
    builders' note does. ``group_values`` are the split column's values in
    display order (``None`` for NULL, last) and ``groups`` their summaries,
    aligned. ``n_rows`` counts the rows the raw query returns, ``n_values``
    those whose value is not NaN (pandas' notion of present) and ``n_tracks``
    their distinct tracks (what the "Showing N of M tracks" badge counts from
    the raw frame): non-NULL track ids, or ``(scene, track)`` over several scenes.
    """

    kind: str
    feature: str
    color_by: str | None
    split_by: str | None
    group_values: tuple[Any, ...]
    groups: tuple[GroupAggregate, ...]
    n_rows: int
    n_values: int
    n_tracks: int
    bins: HistogramBins | None = None
    note: str | None = None

    def plotted_groups(self) -> list[tuple[Any, GroupAggregate]]:
        """``(value, summary)`` of every group, in trace order."""
        return list(zip(self.group_values, self.groups, strict=True))


def supports_aggregation(spec: ChartSpec) -> bool:
    """True when :func:`build_distribution_figure` can stand in for ``build_figure``.

    Covers histogram/box/violin with a Y feature, a positive ``nbins``, no axis
    binning and a color column other than Y. Binned axes (F68), an automatic bin
    count and coloring a feature by itself keep the raw path, and so does a box
    or violin whose X the distribution frame carries (a grouping column it
    always returns, or the color column): the raw builder groups by that X,
    while an aggregate groups by color only.
    """
    from .track_data import DISTRIBUTION_GROUP_COLUMNS

    color_by = _normalize_color_by(spec.color_by)
    groups_by_x = (
        spec.chart_type in ("box", "violin")
        and spec.x != spec.y
        and (spec.x in DISTRIBUTION_GROUP_COLUMNS or spec.x == color_by)
    )
    return (
        spec.chart_type in DIST_KINDS
        and bool(spec.y)
        and int(spec.nbins or 0) > 0
        and _bin_axis_request(spec)[0] is None
        and color_by != spec.y
        and not groups_by_x
    )


# --------------------------------------------------------------------------
# plotly.js number handling, ported so bin edges match bit for bit.


def _js_number_str(x: float) -> str:
    """``String(x)`` as JavaScript formats a number (shortest round-trip digits)."""
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    mantissa, _, exp_text = repr(abs(x)).partition("e")
    int_part, _, frac_part = mantissa.partition(".")
    digits = int_part + frac_part
    point = len(int_part) + (int(exp_text) if exp_text else 0)
    stripped = digits.lstrip("0")
    point -= len(digits) - len(stripped)
    digits = stripped.rstrip("0") or "0"
    k, n = len(digits), point
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        body = digits[0] + ("." + digits[1:] if k > 1 else "") + ("e+" if e >= 0 else "e-") + str(abs(e))
    return sign + body


def _js_to_precision_value(x: float, precision: int) -> float | None:
    """``+x.toPrecision(precision)``, or ``None`` when JS would print it with ``e+``.

    JavaScript rounds the exact binary value half away from zero.
    """
    if x == 0 or not math.isfinite(x):
        return x
    d = Decimal(x)
    e = d.adjusted()
    q = d.scaleb(precision - 1 - e).to_integral_value(rounding=ROUND_HALF_UP)
    if abs(q) >= 10**precision:
        e += 1
        q = d.scaleb(precision - 1 - e).to_integral_value(rounding=ROUND_HALF_UP)
    if e >= precision:
        return None
    return float(q.scaleb(e - precision + 1))


def _plotly_increment(x: float, delta: float) -> float:
    """plotly.js ``Lib.increment``: ``x + delta`` with float noise rounded away."""
    if not delta:
        return x
    inv = 1 / abs(delta)
    n = (inv * x + inv * delta) / inv if inv > 1 else x + delta
    length = len(_js_number_str(n))
    if length > 16 and length >= len(_js_number_str(x)) + len(_js_number_str(delta)):
        cleaned = _js_to_precision_value(n, 12)
        if cleaned is not None:
            n = cleaned
    return n


def _auto_dtick(rough: float) -> float:
    """``Axes.autoTicks`` for a linear axis: a 1/2/5 x 10^k step above ``rough``."""
    if rough > 0:
        base = math.pow(10.0, math.floor(math.log(rough) / _LN10))
        ratio = rough / base
        # Lib.roundUp(ratio, [2, 5, 10]): the first entry strictly above ratio.
        dtick = base * (2 if ratio < 2 else 5 if ratio < 5 else 10)
    else:
        dtick = 0.0  # log(0) -> base 0 -> dtick 0
    return dtick or 1.0


def _autobin_start(data_min: float, data_max: float, nbins: int) -> tuple[float, float]:
    """``(dtick, bin start)`` of ``Axes.autoBin`` BEFORE ``autoShiftNumericBins``."""
    dtick = _auto_dtick((data_max - data_min) / nbins)
    # Axes.tickFirst: the first tick at or above the range start, nudged 1e-4 down.
    r0 = data_min - (data_max - data_min) * 1e-4
    first = math.ceil(r0 / dtick) * dtick
    return dtick, _plotly_increment(first, -dtick)


def _near_edge(v: float, bin_start: float, dtick: float) -> bool:
    """``autoShiftNumericBins``' test: is ``v`` within 1% of a bin edge."""
    return math.fmod(1 + (v - bin_start) * 100 / dtick, 100) < 2


def _shift_bin_start(
    bin_start: float,
    dtick: float,
    data_min: float,
    data_max: float,
    *,
    n: int,
    n_int: int,
    n_edge: int,
    n_mid: int,
) -> float:
    """plotly.js ``autoShiftNumericBins`` given the data counts it scans for."""
    if n_int == n:
        if dtick < 1:
            return data_min - 0.5 * dtick
        bin_start -= 0.5
        if bin_start + dtick < data_min:
            bin_start += dtick
        return bin_start
    if n_mid < n * 0.1 and (
        n_edge > n * 0.3 or _near_edge(data_min, bin_start, dtick) or _near_edge(data_max, bin_start, dtick)
    ):
        half = dtick / 2
        bin_start += half if bin_start + half < data_min else -half
    return bin_start


def _histogram_bins(start: float, dtick: float, data_max: float) -> HistogramBins:
    """End of ``Axes.autoBin`` plus the bin count plotly.js' histogram calc generates."""
    count = 1 + math.floor((data_max - start) / dtick)
    end = start + count * dtick
    c = start
    stop = end + (c - _plotly_increment(c, dtick)) / 1e6
    n_bins = 0
    while c < stop and n_bins < _MAX_BINS:
        nxt = _plotly_increment(c, dtick)
        n_bins += 1
        if nxt <= c:
            break
        c = nxt
    return HistogramBins(start=start, end=end, size=dtick, n_bins=n_bins)


# --------------------------------------------------------------------------
# plotly.js box statistics.


def _hazen_index(n: int, p: float) -> tuple[int, int, float]:
    """``(floor, ceil, frac)`` of plotly.js ``Lib.interp`` on ``n`` sorted values."""
    h = p * n - 0.5
    if h < 0:
        return 0, 0, 0.0
    if h > n - 1:
        return n - 1, n - 1, 0.0
    return math.floor(h), math.ceil(h), math.fmod(h, 1.0)


def _interp(lo: float, hi: float, frac: float) -> float:
    """plotly.js ``Lib.interp``'s blend: ``frac * arr[ceil] + (1 - frac) * arr[floor]``."""
    return frac * hi + (1 - frac) * lo


def _fence_bounds(q1: float, q3: float, vmin: float, vmax: float, n: int) -> tuple[float, float]:
    """Search bounds behind plotly.js' fences (``findBin`` with its rounding nudge).

    The lower fence is ``min(q1, smallest value >= lo)`` and the upper
    ``max(q3, largest value <= hi)``; values outside the fences are outliers.
    """
    bin_size = (vmax - vmin) / (n - 1) if n > 1 else 1.0
    nudge = bin_size * _FIND_BIN_EPS
    return (2.5 * q1 - 1.5 * q3) - nudge, (2.5 * q3 - 1.5 * q1) + nudge


def _violin_bandwidth(n: int, std: float, iqr: float, span: float) -> float:
    """plotly.js' default violin bandwidth (Silverman's rule, floored at span / 100)."""
    if not span:
        return 0.0
    return max(1.059 * min(std, iqr / 1.349) * math.pow(n, -0.2), span / 100)


def _quartile_ranks(n: int) -> list[int]:
    """Ranks whose values determine plotly.js' q1/median/q3 for ``n`` values."""
    ranks: set[int] = set()
    for p in (0.25, 0.5, 0.75):
        lo, hi, _ = _hazen_index(n, p)
        ranks.update((lo, hi))
    return sorted(ranks)


def _quartiles(n: int, value_at: dict[int, float]) -> tuple[float, float, float]:
    """q1/median/q3 from the order statistics in ``value_at`` (rank -> value)."""
    out = []
    for p in (0.25, 0.5, 0.75):
        lo, hi, frac = _hazen_index(n, p)
        out.append(_interp(value_at[lo], value_at[hi], frac))
    return out[0], out[1], out[2]


def _violin_sample_ranks(n: int) -> list[int]:
    """Rank of the data value placed at each violin-sample position (n > sample size)."""
    m = VIOLIN_SAMPLE_SIZE
    return [round(j * (n - 1) / (m - 1)) for j in range(m)]


def _violin_sample(
    ranks: list[int],
    value_at: dict[int, float],
    *,
    q1: float,
    median: float,
    q3: float,
    lowerfence: float,
    upperfence: float,
    n_low: int,
    n_high: int,
    n: int,
) -> list[float]:
    """Sorted ``VIOLIN_SAMPLE_SIZE``-point sample whose plotly.js statistics are exact.

    Position ``k`` holds q1, ``2k`` and ``2k + 1`` the median, ``3k + 1`` q3 and
    the ends the true min and max, with every other position the data value at
    an evenly spaced rank clamped into its quarter, so sorting keeps the anchors
    in place. The fences replace the evenly-ranked values nearest their own ranks
    (``n_low`` values lie below the lower fence and ``n_high`` above the upper),
    so plotly.js finds them as the last values inside 1.5 IQR.
    """
    k = _VIOLIN_QUARTER
    m = VIOLIN_SAMPLE_SIZE
    vmin, vmax = value_at[0], value_at[n - 1]
    sample = [value_at[r] for r in ranks]
    bounds = (
        (0, k, vmin, q1),
        (k + 1, 2 * k, q1, median),
        (2 * k + 2, 3 * k + 1, median, q3),
        (3 * k + 2, m, q3, vmax),
    )
    for first, stop, lo, hi in bounds:
        for j in range(first, stop):
            sample[j] = min(max(sample[j], lo), hi)
    sample[0], sample[k], sample[2 * k], sample[2 * k + 1], sample[3 * k + 1], sample[m - 1] = (
        vmin,
        q1,
        median,
        median,
        q3,
        vmax,
    )
    if lowerfence < q1:
        j = min(range(1, k), key=lambda i: abs(ranks[i] - n_low))
        sample[j] = lowerfence
    if upperfence > q3:
        j = min(range(3 * k + 2, m - 1), key=lambda i: abs(ranks[i] - (n - 1 - n_high)))
        sample[j] = upperfence
    return sorted(sample)


# --------------------------------------------------------------------------
# DuckDB aggregation.


def _group_key_sql(con, color_by: str | None) -> tuple[str, str]:
    """SQL for the group value and its VARCHAR join key.

    A NaN value is missing to pandas, so Plotly Express drops it like NULL; a
    floating color column therefore keys NaN as NULL.
    """
    if not color_by:
        return "CAST(NULL AS VARCHAR)", "CAST(NULL AS VARCHAR)"
    group = _q(color_by)
    row = con.execute(f"SELECT typeof({group}) FROM merged LIMIT 1").fetchone()
    dtype = row[0] if row else "VARCHAR"
    if dtype == "VARCHAR":
        return group, group
    if dtype in ("DOUBLE", "FLOAT"):
        return group, f"CASE WHEN isnan({group}) THEN NULL ELSE CAST({group} AS VARCHAR) END"
    return group, f"CAST({group} AS VARCHAR)"


def _base_sql(feature: str, group: str, key: str, where: str, track_sql: str = "track_id") -> str:
    """Filtered (group, key, value, track) rows: the same rows the raw query returns."""
    sql = (
        f"SELECT {group} AS __g, {key} AS __k, CAST({_q(feature)} AS DOUBLE) AS __v, {track_sql} AS __t "
        f"FROM merged WHERE {_q(feature)} IS NOT NULL"
    )
    return f"{sql} AND {where}" if where else sql


def _null_to_none(value: Any) -> Any:
    """``None`` for a NULL or NaN group value, else the value."""
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value


def _query_groups(
    con, feature: str, group: str, key: str, where: str, params: list, track_sql: str = "track_id"
) -> tuple[list[dict], int, int]:
    """Per-group counts and moments (in no particular order), plus row/track totals.

    Groups are keyed on the VARCHAR key, so a floating color column's NaN and
    NULL rows form one group, as both are missing to pandas.
    """
    stats = (
        "SELECT any_value(__g) AS __g, __k, COUNT(*) AS n_rows, "
        "COUNT(*) FILTER (WHERE NOT isnan(__v)) AS n_values, "
        "COUNT(*) FILTER (WHERE isfinite(__v)) AS n, "
        "MIN(__v) FILTER (WHERE isfinite(__v)) AS vmin, MAX(__v) FILTER (WHERE isfinite(__v)) AS vmax, "
        "AVG(__v) FILTER (WHERE isfinite(__v)) AS mean, "
        "STDDEV_SAMP(__v) FILTER (WHERE isfinite(__v)) AS std, "
        "COUNT(*) FILTER (WHERE isfinite(__v) AND __v = floor(__v)) AS n_int, "
        "(SELECT COUNT(DISTINCT __t) FROM b) AS n_tracks "
    )
    rows = con.execute(
        f"WITH b AS ({_base_sql(feature, group, key, where, track_sql)}) {stats}FROM b GROUP BY __k", params
    ).fetchall()
    names = ("__g", "__k", "n_rows", "n_values", "n", "vmin", "vmax", "mean", "std", "n_int", "n_tracks")
    groups = [dict(zip(names, row, strict=True)) for row in rows]
    for g in groups:
        value = _null_to_none(g["__g"])
        # The raw frame (fetch_df) holds a DECIMAL column as float64: numeric, and named like a float.
        g["__g"] = float(value) if isinstance(value, Decimal) else value
    n_tracks = int(groups[0]["n_tracks"]) if groups else 0
    return groups, sum(int(g["n_rows"]) for g in groups), n_tracks


def _group_frame(column: str, values) -> Any:
    """One row per group value, typed as pandas types the raw column (numbers stay numeric, NULL is missing)."""
    import pandas as pd

    return pd.DataFrame({column: pd.Series(list(values))})


_NUMERIC_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "FLOAT",
        "DOUBLE",
    }
)


def _too_many_values_note(con, color_by: str, base: str, params: list) -> str | None:
    """The note dropping a numeric ``color_by`` with more distinct values than any split allows, else ``None``.

    One ``COUNT(DISTINCT)`` decides it, so a continuous color (645k distinct values) never fetches
    per-value group statistics (half a GB of Python rows and 5 s on the lattice); a color that may
    split is left to :func:`_resolve_split`, which applies the same rule to the groups.
    """
    n_distinct, n_objects, dtype = con.execute(
        f"SELECT COUNT(DISTINCT __g), COUNT(__k), any_value(typeof(__g)) FROM ({base}) WHERE __k IS NOT NULL", params
    ).fetchone()
    numeric = dtype in _NUMERIC_TYPES or str(dtype).startswith("DECIMAL")
    if not numeric or n_distinct <= _MAX_NUMERIC_GROUPS:
        return None
    reason = _numeric_continuous_reason(int(n_distinct), float(n_objects))
    return _continuous_color_note(color_by, reason) if reason else None


def _resolve_split(color_by: str | None, groups: list[dict], kind: str) -> tuple[str | None, str | None]:
    """``(column the groups split by, note)``: the raw builders' Color-by rule, weighted by each group's rows."""
    import pandas as pd

    if not color_by:
        return None, None
    frame = _group_frame(color_by, [g["__g"] for g in groups])
    counts = pd.Series([int(g["n_rows"]) for g in groups], dtype="int64")
    return _split_column(frame, color_by, exclude=None, chart=kind, counts=counts)


def _display_order(groups: list[dict], split_by: str | None) -> list[dict]:
    """``groups`` in the raw builders' trace order: values in natural order, the NULL group last."""
    if not split_by:
        return groups
    frame, orders = _label_missing(_group_frame(split_by, [g["__g"] for g in groups]), [split_by])
    return [groups[i] for i in _sort_by_order(frame, split_by, orders[split_by]).index]


def _rank_table(con, base: str, params: list) -> str:
    """Temp table of the finite values with their rank in their group (one sort)."""
    name = f"__dv_dist_{uuid.uuid4().hex}"
    con.execute(
        f"CREATE TEMP TABLE {name} AS SELECT __k AS k, __v AS v, "
        "row_number() OVER (PARTITION BY __k ORDER BY __v) - 1 AS i "
        f"FROM ({base}) WHERE isfinite(__v)",
        params,
    )
    return name


def _query_ranks(con, table: str, wanted: dict) -> dict:
    """Order statistics: ``{key: {rank: value}}`` for the ``{key: ranks}`` in ``wanted``."""
    keys = [k for k, ranks in wanted.items() for _ in ranks]
    idx = [int(r) for ranks in wanted.values() for r in ranks]
    out: dict = {k: {} for k in wanted}
    if not idx:
        return out
    rows = con.execute(
        "WITH req AS (SELECT unnest(?::VARCHAR[]) AS k, unnest(?::BIGINT[]) AS i) "
        f"SELECT r.k, r.i, r.v FROM {table} r JOIN req ON r.k IS NOT DISTINCT FROM req.k AND r.i = req.i",
        [keys, idx],
    ).fetchall()
    for k, i, v in rows:
        out[k][int(i)] = float(v)
    return out


def _query_fences(con, table: str, bounds: dict) -> dict:
    """Per key: plotly.js' lower/upper fence and how many values lie beyond each.

    ``bounds`` maps a key to ``(q1, q3, lo, hi)`` (see :func:`_fence_bounds`).
    Like plotly.js' clamped ``findBin`` index, a search that finds no value falls
    back to the largest value (lower fence) or the smallest (upper fence); that
    only happens when rounding pushes a bound past every value of a zero-IQR group.
    """
    if not bounds:
        return {}
    keys = list(bounds)
    columns = list(zip(*(bounds[k] for k in keys), strict=True))
    rows = con.execute(
        "WITH bd AS (SELECT unnest(?::VARCHAR[]) AS k, unnest(?::DOUBLE[]) AS q1, unnest(?::DOUBLE[]) AS q3, "
        "unnest(?::DOUBLE[]) AS lo, unnest(?::DOUBLE[]) AS hi), "
        "f AS (SELECT bd.k, "
        "least(any_value(bd.q1), coalesce(MIN(r.v) FILTER (WHERE r.v >= bd.lo), MAX(r.v))) AS lf, "
        "greatest(any_value(bd.q3), coalesce(MAX(r.v) FILTER (WHERE r.v <= bd.hi), MIN(r.v))) AS uf "
        f"FROM {table} r JOIN bd ON r.k IS NOT DISTINCT FROM bd.k GROUP BY bd.k) "
        "SELECT f.k, any_value(f.lf), any_value(f.uf), "
        "COUNT(*) FILTER (WHERE r.v < f.lf), COUNT(*) FILTER (WHERE r.v > f.uf) "
        f"FROM {table} r JOIN f ON r.k IS NOT DISTINCT FROM f.k GROUP BY f.k",
        [keys, *(list(c) for c in columns)],
    ).fetchall()
    return {k: {"lf": float(lf), "uf": float(uf), "n_low": int(lo), "n_high": int(hi)} for k, lf, uf, lo, hi in rows}


def _outlier_ranks(n: int, n_low: int, n_high: int, cap: int) -> list[int]:
    """Ranks of the outliers to draw: all of them, or ``cap`` evenly spaced by rank.

    The evenly ranked subset keeps the minimum and maximum and follows the
    outliers' own distribution (a stratified, deterministic sample).
    """
    ranks = [*range(n_low), *range(n - n_high, n)]
    if len(ranks) <= cap:
        return ranks
    if cap < 2:
        return ranks[:cap]
    last = len(ranks) - 1
    return [ranks[round(j * last / (cap - 1))] for j in range(cap)]


def _aggregate_box_violin(con, base: str, params: list, kind: str, groups: list[dict]) -> dict:
    """Summaries for the non-empty groups of a box or violin, by key."""
    plotted = [g for g in groups if g["n"] > 0]
    if not plotted:
        return {}
    table = _rank_table(con, base, params)
    try:
        return _summarize_ranked(con, table, kind, plotted)
    finally:
        con.execute(f"DROP TABLE IF EXISTS {table}")


def _summarize_ranked(con, table: str, kind: str, plotted: list[dict]) -> dict:
    """Box/violin fields per key from the ranked values in ``table``."""
    sample_size = VIOLIN_SAMPLE_SIZE
    wanted: dict = {}
    for g in plotted:
        n = int(g["n"])
        if kind == "violin" and n <= sample_size:
            wanted[g["__k"]] = range(n)
        elif kind == "violin":
            wanted[g["__k"]] = sorted({*_quartile_ranks(n), *_violin_sample_ranks(n)})
        else:
            wanted[g["__k"]] = _quartile_ranks(n)
    values = _query_ranks(con, table, wanted)

    out: dict = {}
    bounds: dict = {}
    for g in plotted:
        key, n = g["__k"], int(g["n"])
        q1, med, q3 = _quartiles(n, values[key])
        out[key] = {"q1": q1, "median": med, "q3": q3}
        if kind == "box" or n > sample_size:
            bounds[key] = (q1, q3, *_fence_bounds(q1, q3, g["vmin"], g["vmax"], n))
    fences = _query_fences(con, table, bounds)
    for key, f in fences.items():
        fields = out[key]
        fields["lowerfence"] = f["lf"]
        fields["upperfence"] = f["uf"]
        fields["n_outliers"] = f["n_low"] + f["n_high"]

    if kind == "box":
        wanted = {
            g["__k"]: _outlier_ranks(
                int(g["n"]), fences[g["__k"]]["n_low"], fences[g["__k"]]["n_high"], BOX_OUTLIER_CAP
            )
            for g in plotted
        }
        outliers = _query_ranks(con, table, wanted)
        for key, ranks in wanted.items():
            out[key]["points"] = tuple(outliers[key][r] for r in ranks)
            out[key]["sampled"] = len(ranks) < out[key]["n_outliers"]
        return out

    for g in plotted:
        key, n = g["__k"], int(g["n"])
        fields = out[key]
        if n <= sample_size:
            fields["points"] = tuple(values[key][i] for i in range(n))
            continue
        fields["points"] = tuple(
            _violin_sample(
                _violin_sample_ranks(n),
                values[key],
                q1=fields["q1"],
                median=fields["median"],
                q3=fields["q3"],
                lowerfence=fields["lowerfence"],
                upperfence=fields["upperfence"],
                n_low=fences[key]["n_low"],
                n_high=fences[key]["n_high"],
                n=n,
            )
        )
        fields["sampled"] = True
        fields["bandwidth"] = _violin_bandwidth(n, g["std"] or 0.0, fields["q3"] - fields["q1"], g["vmax"] - g["vmin"])
    return out


def _aggregate_histogram(
    con, base: str, params: list, groups: list[dict], nbins: int
) -> tuple[HistogramBins | None, dict]:
    """Shared plotly.js auto bins over every plotted value, and per-key bin contents."""
    plotted = [g for g in groups if g["n"] > 0]
    n = sum(int(g["n"]) for g in plotted)
    if not n:
        return None, {}
    data_min = min(g["vmin"] for g in plotted)
    data_max = max(g["vmax"] for g in plotted)
    n_int = sum(int(g["n_int"]) for g in plotted)
    dtick, start = _autobin_start(data_min, data_max, nbins)
    n_edge = n_mid = 0
    if n_int != n:
        n_edge, n_mid = con.execute(
            f"WITH b AS ({base}) SELECT "
            "COUNT(*) FILTER (WHERE fmod(1 + (__v - ?) * 100 / ?, 100) < 2), "
            "COUNT(*) FILTER (WHERE fmod(1 + ((__v + ?) - ?) * 100 / ?, 100) < 2) "
            "FROM b WHERE isfinite(__v)",
            [*params, start, dtick, dtick / 2, start, dtick],
        ).fetchone()
    start = _shift_bin_start(start, dtick, data_min, data_max, n=n, n_int=n_int, n_edge=int(n_edge), n_mid=int(n_mid))
    bins = _histogram_bins(start, dtick, data_max)
    rows = con.execute(
        f"WITH b AS ({base}), e AS (SELECT __k, floor((__v - ?) / ? + ?) AS __e, __v "
        "FROM b WHERE isfinite(__v)) "
        "SELECT __k, __e, COUNT(*), MIN(__v), MAX(__v) FROM e WHERE __e >= 0 AND __e < ? "
        "GROUP BY __k, __e ORDER BY __k, __e",
        [*params, bins.start, bins.size, _FIND_BIN_EPS, bins.n_bins],
    ).fetchall()
    per_key: dict = {}
    for key, _e, count, lo, hi in rows:
        xs, ys = per_key.setdefault(key, ([], []))
        xs.append(float(lo))
        ys.append(int(count))
        if hi != lo:
            xs.append(float(hi))
            ys.append(0)
    return bins, {k: {"hist_x": tuple(xs), "hist_y": tuple(ys)} for k, (xs, ys) in per_key.items()}


def aggregate_distribution(
    con,
    feature: str,
    kind: str,
    *,
    color_by: str | None = None,
    where: str = "",
    params: list | None = None,
    nbins: int = 30,
    track_sql: str = "track_id",
) -> DistributionAggregate:
    """Aggregate ``feature`` over ``merged`` for a histogram, box or violin.

    ``where``/``params`` are a ``TrackDataStore._where`` fragment and its bound
    parameters; ``feature`` and ``color_by`` must already be validated column
    names. Rows are those of ``get_feature_distribution`` (``feature IS NOT
    NULL`` plus the filter), grouped by ``color_by`` unless the raw builders
    would drop it (entirely NULL or continuous: then one group, with their note).
    ``track_sql`` names each row's track for ``n_tracks`` (NULL for no track): the
    track id, or a ``(scene, track)`` key when the rows span several scenes.
    """
    if kind not in DIST_KINDS:
        raise ValueError(f"Unknown distribution kind {kind!r}. Valid kinds: {', '.join(DIST_KINDS)}.")
    if kind == "histogram" and int(nbins) <= 0:
        raise ValueError(f"nbins must be positive for an aggregated histogram, got {nbins!r}.")
    params = list(params or [])
    group, key = _group_key_sql(con, color_by)
    note = _too_many_values_note(con, color_by, _base_sql(feature, group, key, where), params) if color_by else None
    split_by: str | None = None
    if note:  # continuous: one group, without first fetching a group per value
        group, key = _group_key_sql(con, None)
    groups, n_rows, n_tracks = _query_groups(con, feature, group, key, where, params, track_sql)
    if not note:
        split_by, note = _resolve_split(color_by, groups, kind)
    if split_by is None and len(groups) > 1:
        # The color column was dropped as continuous: every value is one group.
        group, key = _group_key_sql(con, None)
        groups, n_rows, n_tracks = _query_groups(con, feature, group, key, where, params, track_sql)
    groups = _display_order(groups, split_by)
    base = _base_sql(feature, group, key, where)

    bins: HistogramBins | None = None
    if kind == "histogram":
        bins, extra = _aggregate_histogram(con, base, params, groups, int(nbins))
    else:
        extra = _aggregate_box_violin(con, base, params, kind, groups)

    summaries = []
    for g in groups:
        fields = {
            "key": g["__k"],
            "n_rows": int(g["n_rows"]),
            "n": int(g["n"]),
            "vmin": g["vmin"],
            "vmax": g["vmax"],
            "mean": g["mean"],
            "std": g["std"],
        }
        fields.update(extra.get(g["__k"], {}))
        summaries.append(GroupAggregate(**fields))
    return DistributionAggregate(
        kind=kind,
        feature=feature,
        color_by=color_by,
        split_by=split_by,
        group_values=tuple(g["__g"] for g in groups),
        groups=tuple(summaries),
        n_rows=n_rows,
        n_values=sum(int(g["n_values"]) for g in groups),
        n_tracks=n_tracks,
        bins=bins,
        note=note,
    )


# --------------------------------------------------------------------------
# Figures.


def _skeleton_frame(agg: DistributionAggregate, y: str):
    """One row per group (display order, NULL included) for Plotly Express.

    The split column is typed as the raw frame's would be (numbers stay numeric,
    NULL is missing), so the builders' NULL label and value names match.
    """
    import pandas as pd

    split = agg.split_by if agg.split_by != y else None
    frame = _group_frame(split, agg.group_values) if split else pd.DataFrame(index=range(len(agg.group_values)))
    frame[y] = 0.0
    return frame


def _disclose(trace, note: str) -> None:
    """Append a sampling note to the trace's hover text."""
    template = trace.hovertemplate or ""
    head, sep, tail = template.partition("<extra>")
    trace.hovertemplate = f"{head}<br><i>{note}</i>{sep}{tail}" if sep else f"{template}<br><i>{note}</i>"


def _fill_histogram(fig, agg: DistributionAggregate) -> None:
    import numpy as np

    bins = agg.bins
    for trace, g in zip(fig.data, agg.groups, strict=True):
        trace.x = np.asarray(g.hist_x, dtype=float)
        trace.y = np.asarray(g.hist_y, dtype=float)
        trace.histfunc = "sum"
        if bins is not None:
            trace.xbins = {"start": bins.start, "end": bins.end, "size": bins.size}


def _fill_box(fig, agg: DistributionAggregate) -> None:
    import numpy as np

    for trace, g in zip(fig.data, agg.groups, strict=True):
        if g.n == 0:
            trace.y = np.asarray([np.nan])
            continue
        position = list(trace.x)[:1] if trace.x is not None else None
        trace.update(
            x=position,
            # plotly.js drops a precomputed box whose sample-point list is empty.
            y=[list(g.points)] if g.points else None,
            q1=[g.q1],
            median=[g.median],
            q3=[g.q3],
            lowerfence=[g.lowerfence],
            upperfence=[g.upperfence],
            mean=[g.mean],
            boxpoints="outliers",
        )
        if g.sampled:
            _disclose(trace, f"n={g.n:,}; showing {len(g.points):,} of {g.n_outliers:,} outliers, evenly ranked")


def _fill_violin(fig, agg: DistributionAggregate) -> None:
    import numpy as np

    for trace, g in zip(fig.data, agg.groups, strict=True):
        if trace.x is not None:
            trace.x0 = list(trace.x)[0]
            trace.x = None
        trace.y = np.asarray(g.points if g.n else [np.nan], dtype=float)
        if g.sampled:
            trace.bandwidth = g.bandwidth
            _disclose(
                trace,
                f"n={g.n:,}; density from a {len(g.points):,}-value quantile sample, box statistics exact",
            )


def build_distribution_figure(agg: DistributionAggregate, spec: ChartSpec):
    """Build the histogram/box/violin for ``spec`` from an aggregate.

    Stands in for ``track_plots.build_figure(get_feature_distribution(...,
    extra_cols=[color_by]), spec)`` when :func:`supports_aggregation` holds,
    including its empty-figure messages, notes, axis titles, theme and legend
    title.
    """
    import plotly.express as px

    if spec.chart_type not in DIST_KINDS:
        raise ValueError(f"Unknown distribution chart_type '{spec.chart_type}'. Valid types: {', '.join(DIST_KINDS)}.")
    if spec.chart_type != agg.kind:
        raise ValueError(
            f"A {agg.kind} aggregate cannot draw a {spec.chart_type}; aggregate with kind={spec.chart_type!r}."
        )
    if agg.n_rows == 0:
        return _empty_figure(_empty_frame_message(None, spec))
    if agg.n_values == 0:
        return _empty_figure(_no_y_values_message(spec))
    color_by = _normalize_color_by(spec.color_by)
    if color_by != agg.color_by:
        raise ValueError(f"Aggregate grouped by {agg.color_by!r} cannot draw a chart colored by {color_by!r}.")
    color = agg.split_by
    frame, orders = _label_missing(_skeleton_frame(agg, spec.y), [color])
    if spec.chart_type == "histogram":
        fig = px.histogram(
            frame,
            x=spec.y,
            nbins=spec.nbins,
            barmode=spec.barmode,
            category_orders=orders,
            **_color_kwargs(spec, color),
        )
        _fill_histogram(fig, agg)
    else:
        violin = spec.chart_type == "violin"
        builder = px.violin if violin else px.box
        extra = {"box": True} if violin else {}
        fig = builder(frame, x=color, y=spec.y, category_orders=orders, **extra, **_color_kwargs(spec, color))
        if color:
            fig.update_xaxes(type="category", title_text=short_axis_label(color))
        fig.update_yaxes(title_text=short_axis_label(spec.y))
        (_fill_violin if violin else _fill_box)(fig, agg)
    _add_note(fig, agg.note)
    _apply_theme(fig)
    fig.update_layout(legend_title_text=spec.color_by or "")
    return fig
