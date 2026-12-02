"""
Data Viewer KPI engine: per-mode statistics over one filtered DuckDB relation.

The viewer's KPI cards used to be tracking-specific (``Tracks 0`` and
``Timepoints 1`` on a plate) and counted only what survived the filters, with
nothing saying how many objects the filters hid. This module computes the cards
for each view mode -- ``tracking``, ``timelapse``, ``plate``, ``single`` (the
names and card keys of :mod:`bfs2.ui.dashboard.modes`) -- from four inputs:

- a :class:`FilteredRelation`: a DuckDB connection, a relation name and the
  WHERE SQL (plus bound parameters) of the rows on screen, with the WHERE of the
  unfiltered scope and of the scope minus the QC rules, so every mode's first
  card can say "N of M objects, k hidden by filters, q by QC";
- a :class:`ColumnRoles` naming the scene, timepoint, track, parent, group
  (well / condition / scene), class, confidence and dataset columns;
- the primary Y column and :class:`KpiSettings` (marker threshold, controls);
- the frame interval in minutes, or ``None`` when unknown. Interval-derived
  values (doubling time, track length in minutes, rates per hour) appear only
  with a real interval: a fabricated cadence never reaches a rate.

The SQL helpers are public because other views share them:
:func:`group_summary` is the two-level (object -> site -> well) aggregation the
plate map and dose-response fit use (same contract as
``dose_response.aggregate_wells``), :func:`box_summary` feeds precomputed
quartile boxes, :func:`class_fractions_by_group` the class-% plate map and
:func:`group_timeseries` the untracked population time course.

Statistics use DuckDB and the stdlib ``statistics`` module on the CPU; nothing
here imports numpy, Dash or the store.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from typing import Any, Literal, Protocol

import pandas as pd

from bfs2.analytics.workspace import SCENE_SEPARATOR
from bfs2.types.requests import as_literal

logger = logging.getLogger(__name__)

__all__ = [
    "AUTO_NEG_P99",
    "CV_WARN",
    "KPI_MODES",
    "LOW_CONFIDENCE",
    "LOW_COUNT_FRACTION",
    "MODE_KPI_KEYS",
    "QC_SPEC_FIELDS",
    "SCOPE_SPEC_FIELDS",
    "SUMMARY_LEVELS",
    "SUMMARY_STATISTICS",
    "Z_METRICS",
    "ColumnRoles",
    "ControlSpec",
    "FilterImpact",
    "FilteredRelation",
    "KpiCard",
    "KpiMode",
    "KpiSettings",
    "PositiveSpec",
    "TrackSummary",
    "box_summary",
    "class_fractions_by_group",
    "compute_kpis",
    "cv",
    "doubling_time",
    "filter_impact",
    "frame_counts",
    "group_summary",
    "group_timeseries",
    "negative_control_threshold",
    "population_timecourse",
    "relation_for_spec",
    "roles_from_traits",
    "scope_spec",
    "track_summary",
    "without_qc",
    "z_prime",
]

KpiMode = Literal["tracking", "timelapse", "plate", "single"]
KPI_MODES: tuple[KpiMode, ...] = ("tracking", "timelapse", "plate", "single")

# Card keys per mode, in display order. Mirrors ``modes.MODE_SPECS[mode].kpis``;
# tests/test_analytics_viewer_kpis.py pins the two equal once the registry is importable.
MODE_KPI_KEYS: dict[str, tuple[str, ...]] = {
    "tracking": ("objects", "tracks", "divisions", "mean_track_length", "full_movie", "objects_first_last", "median_y"),
    "timelapse": ("objects", "timepoints", "objects_per_frame", "fold_change", "median_y_trend", "class_shift"),
    "plate": ("objects", "groups", "objects_per_group", "median_y", "class_mix", "positive_pct", "z_prime"),
    "single": ("objects", "median_y", "class_mix", "positive_pct", "low_confidence"),
}

SummaryStatistic = Literal["median", "mean", "sum", "count", "fraction_positive"]
SUMMARY_STATISTICS: tuple[SummaryStatistic, ...] = ("median", "mean", "sum", "count", "fraction_positive")
SummaryLevel = Literal["site", "well"]
SUMMARY_LEVELS: tuple[SummaryLevel, ...] = ("site", "well")
ZMetric = Literal["median_y", "positive_pct", "class_pct"]
Z_METRICS: tuple[ZMetric, ...] = ("median_y", "positive_pct", "class_pct")
TimeseriesStat = Literal["median", "mean", "count"]
_TIMESERIES_STATS: tuple[TimeseriesStat, ...] = ("median", "mean", "count")

# KpiSettings.threshold value: the 99th percentile of the marker over the negative controls.
AUTO_NEG_P99 = "auto_neg_p99"
# A between-group coefficient of variation above this gets the warn tone.
CV_WARN = 0.30
# A group holding fewer objects than this fraction of the median group count is "low-count".
LOW_COUNT_FRACTION = 0.20
# Classifier confidence below this counts as low confidence.
LOW_CONFIDENCE = 0.6

# FilterSpec fields that define the scope ("M" in "N of M"): the scene(s)/dataset
# being looked at, never a filter on the objects in it.
SCOPE_SPEC_FIELDS = ("scene", "scenes", "datasets")
# FilterSpec fields that make up the QC rules; resetting them to their defaults
# gives the "filters but no QC" relation that splits hidden objects into the two causes.
QC_SPEC_FIELDS = ("outlier_col", "outlier_factor", "outlier_direction", "min_track_length", "qc_invert", "qc")

_RELATION_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
_DASH = "—"
_ARROW = "→"


def _q(name: str) -> str:
    """Quote a column name as a DuckDB identifier (any text is safe once quoted)."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid column name {name!r}: expected a non-empty string.")
    return '"' + name.replace('"', '""') + '"'


def _dedupe(names: Sequence[str | None]) -> list[str]:
    return list(dict.fromkeys(n for n in names if n))


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FilteredRelation:
    """The rows a view shows: ``SELECT ... FROM relation WHERE where``.

    ``where`` is a WHERE body without the keyword (``""`` selects every row) and
    ``params`` its bound parameters, typically from the store's ``_where(spec)``.
    ``scope_where`` selects the unfiltered scope (the current scene or project;
    ``""`` is the whole relation) and ``unqc_where`` the scope with every ordinary
    filter but no QC rule. Both feed :func:`filter_impact`; ``unqc_where=None``
    means the two causes cannot be told apart. The WHERE strings are trusted SQL
    (they come from the store); column names passed to the helpers are quoted.
    """

    con: Any
    relation: str = "merged"
    where: str = ""
    params: tuple[object, ...] = ()
    scope_where: str = ""
    scope_params: tuple[object, ...] = ()
    unqc_where: str | None = None
    unqc_params: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if not _RELATION_RE.match(str(self.relation)):
            raise ValueError(
                f"Invalid relation name {self.relation!r}: use a table or view name such as 'merged' "
                "(letters, digits and underscores, optionally schema-qualified)."
            )
        for name in ("params", "scope_params", "unqc_params"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def narrowed(self, clause: str, params: Sequence[object] = ()) -> FilteredRelation:
        """The same relation with ``clause`` ANDed onto the shown rows (scope unchanged)."""
        where = f"({self.where}) AND ({clause})" if self.where else clause
        return replace(self, where=where, params=(*self.params, *params))

    def select(self, select: str) -> tuple[str, list[object]]:
        """``SELECT <select> FROM <relation> WHERE <where>`` and its parameters (a CTE body)."""
        where = f" WHERE ({self.where})" if self.where else ""
        return f"SELECT {select} FROM {self.relation}{where}", list(self.params)

    def fetchall(self, sql: str, params: Sequence[object] = ()) -> list[tuple]:
        return self.con.execute(sql, list(params)).fetchall()

    def fetch_df(self, sql: str, params: Sequence[object] = ()) -> pd.DataFrame:
        return self.con.execute(sql, list(params)).fetch_df()

    def columns(self) -> list[str]:
        """Column names of the relation."""
        return [str(r[0]) for r in self.con.execute(f"DESCRIBE {self.relation}").fetchall()]


@dataclass(frozen=True)
class ColumnRoles:
    """Which column plays which part in the KPI queries (``None``: absent).

    ``group`` is the plate grouping column (``Metadata_Well``, a condition column,
    or ``scene_key``); ``None`` groups by scene. Sites are scenes, so a well with
    two scenes is summarised object -> site -> well. ``dataset`` names the project
    column when several projects are unioned: scene and track ids repeat across
    projects, so it is part of every scene, track and group key.
    """

    scene: str | None = "scene_key"
    timepoint: str | None = "timepoint"
    track: str | None = "track_id"
    parent: str | None = "parent_id"
    group: str | None = None
    class_col: str | None = None
    confidence: str | None = None
    dataset: str | None = None

    @property
    def group_col(self) -> str | None:
        """The plate grouping column: ``group``, else the scene column."""
        return self.group or self.scene

    @property
    def scene_keys(self) -> list[str]:
        """Columns that identify one scene (site)."""
        return _dedupe([self.dataset, self.scene])

    @property
    def group_keys(self) -> list[str]:
        """Columns that identify one plate group."""
        return _dedupe([self.dataset, self.group_col])


@dataclass(frozen=True)
class ControlSpec:
    """Negative and positive control groups for Z' and the auto threshold.

    Rows whose ``column`` value (as text) is in ``negative`` / ``positive`` are the
    controls. ``column=None`` means the scene column, i.e. explicit scene lists
    (``("S0", "S1")``) for plates that carry no control metadata yet.
    """

    negative: tuple[str, ...] = ()
    positive: tuple[str, ...] = ()
    column: str | None = None

    def __post_init__(self) -> None:
        for name in ("negative", "positive"):
            object.__setattr__(self, name, tuple(str(v).strip() for v in getattr(self, name) if str(v).strip()))


@dataclass(frozen=True)
class KpiSettings:
    """The user's KPI choices (the viewer's ``dv-kpi-settings`` store; presets save it under ``kpi``).

    ``marker`` + ``threshold`` define positivity (``above``: marker > threshold);
    ``threshold=AUTO_NEG_P99`` takes the 99th percentile of the marker over the
    negative controls. ``z_metric`` is the per-group value Z' compares;
    ``focus_class`` the class reported by the class cards (default: the most
    frequent one).
    """

    marker: str | None = None
    threshold: float | str | None = None
    above: bool = True
    controls: ControlSpec | None = None
    z_metric: ZMetric = "median_y"
    focus_class: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "z_metric", as_literal(str(self.z_metric), Z_METRICS, field="z_metric"))
        thr = self.threshold
        if thr is None or (isinstance(thr, str) and not thr.strip()):
            object.__setattr__(self, "threshold", None)
        elif isinstance(thr, str) and thr.strip() == AUTO_NEG_P99:
            object.__setattr__(self, "threshold", AUTO_NEG_P99)
        else:
            try:
                number = float(thr)
            except (TypeError, ValueError):
                raise ValueError(
                    f"threshold={thr!r} is neither a number nor {AUTO_NEG_P99!r} (the negative-control 99th percentile)."
                ) from None
            if not math.isfinite(number):
                raise ValueError(f"threshold={thr!r} must be finite.")
            object.__setattr__(self, "threshold", number)
        if self.marker is not None and not str(self.marker).strip():
            object.__setattr__(self, "marker", None)
        if self.focus_class is not None and not str(self.focus_class).strip():
            object.__setattr__(self, "focus_class", None)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form for a ``dcc.Store`` or a preset's ``kpi`` block."""
        c = self.controls
        return {
            "marker": self.marker,
            "threshold": self.threshold,
            "above": bool(self.above),
            "controls": None
            if c is None
            else {"negative": list(c.negative), "positive": list(c.positive), "column": c.column},
            "z_metric": self.z_metric,
            "focus_class": self.focus_class,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> KpiSettings:
        """Inverse of :meth:`to_dict`; ``None`` or ``{}`` gives the defaults. Unknown keys are ignored."""
        data = dict(data or {})
        c = data.get("controls")
        controls = (
            ControlSpec(
                negative=tuple(c.get("negative") or ()), positive=tuple(c.get("positive") or ()), column=c.get("column")
            )
            if isinstance(c, Mapping)
            else None
        )
        return cls(
            marker=data.get("marker"),
            threshold=data.get("threshold"),
            above=bool(data.get("above", True)),
            controls=controls,
            z_metric=data.get("z_metric") or "median_y",
            focus_class=data.get("focus_class"),
        )


class _PositiveRule(Protocol):
    """Read-only shape of :class:`PositiveSpec` and ``dose_response.PositiveRule``."""

    @property
    def column(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def value(self) -> str | float: ...
    @property
    def above(self) -> bool: ...


@dataclass(frozen=True)
class PositiveSpec:
    """What makes an object positive: ``column == value`` (``kind="class"``) or above/below a threshold.

    ``dose_response.PositiveRule`` has the same attributes and is accepted
    wherever this is (after ``resolve_positive_rule`` turned a vehicle percentile
    into a threshold).
    """

    column: str
    kind: str = "threshold"
    value: str | float = 0.0
    above: bool = True


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class KpiCard:
    """One KPI card. ``value``/``sub`` are display text; ``number`` the raw value behind ``value``.

    ``tone`` is ``default``, ``ok``, ``warn`` or ``bad``.
    """

    key: str
    label: str
    value: str
    sub: str = ""
    icon: str = ""
    tone: str = "default"
    tooltip: str = ""
    number: float | None = None


@dataclass(frozen=True)
class FilterImpact:
    """How many objects the filters hide: ``shown`` of ``total`` in scope.

    ``hidden_by_qc`` is ``None`` when the relation carries no ``unqc_where`` (then
    every hidden object is counted under ``hidden_by_filters``).
    """

    shown: int
    total: int
    hidden_by_filters: int
    hidden_by_qc: int | None

    @property
    def hidden(self) -> int:
        return self.total - self.shown


@dataclass(frozen=True)
class TrackSummary:
    """Track statistics over the shown rows (lengths in frames: distinct timepoints).

    ``n_divisions`` counts parents with at least two daughter tracks;
    ``n_parents`` every parent with any child track (a single child is a
    continuation, not a division). ``full_movie`` tracks start at their scene's
    first shown timepoint and end at its last.
    """

    n_objects: int
    n_tracked_objects: int
    n_tracks: int
    mean_length: float | None
    median_length: float | None
    mean_span: float | None
    total_span: float
    n_full_movie: int
    n_divisions: int
    n_parents: int

    @property
    def full_movie_fraction(self) -> float | None:
        return self.n_full_movie / self.n_tracks if self.n_tracks else None

    @property
    def tracked_fraction(self) -> float | None:
        return self.n_tracked_objects / self.n_objects if self.n_objects else None


# --------------------------------------------------------------------------
# Pure statistics
# --------------------------------------------------------------------------


def _finite(values: Sequence[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def cv(values: Sequence[float | None]) -> float | None:
    """Coefficient of variation (sample SD / mean) of the finite values; ``None`` below 2 values or at mean 0."""
    vals = _finite(values)
    if len(vals) < 2:
        return None
    mean = statistics.fmean(vals)
    return statistics.stdev(vals) / abs(mean) if mean else None


def z_prime(positive: Sequence[float | None], negative: Sequence[float | None]) -> float | None:
    """Z' = 1 - 3 (SD_pos + SD_neg) / |mean_pos - mean_neg| (Zhang et al. 1999), sample SDs.

    Needs at least two finite values per control; ``None`` when either side has
    fewer or the means coincide (no separation band to score).
    """
    pos, neg = _finite(positive), _finite(negative)
    if len(pos) < 2 or len(neg) < 2:
        return None
    gap = abs(statistics.fmean(pos) - statistics.fmean(neg))
    if gap == 0:
        return None
    return 1.0 - 3.0 * (statistics.stdev(pos) + statistics.stdev(neg)) / gap


def doubling_time(n0: float | None, n1: float | None, dt: float | None) -> float | None:
    """Population doubling time ``dt * ln 2 / ln(n1 / n0)`` in ``dt``'s unit.

    ``None`` when ``dt`` is unknown or not positive, or the population did not
    grow (``n1 <= n0``, ``n0 <= 0``): a shrinking population has no doubling time.
    """
    if dt is None or n0 is None or n1 is None or not dt > 0 or not n0 > 0 or not n1 > n0:
        return None
    return float(dt) * math.log(2.0) / math.log(float(n1) / float(n0))


# --------------------------------------------------------------------------
# SQL helpers
# --------------------------------------------------------------------------


def filter_impact(rel: FilteredRelation) -> FilterImpact:
    """Shown objects, objects in scope, and how many the ordinary filters and the QC rules hide."""
    shown_where = rel.where or "TRUE"
    terms = [f"COUNT(*) FILTER (WHERE {shown_where})", "COUNT(*)"]
    params: list[object] = list(rel.params)
    if rel.unqc_where is not None:
        terms.append(f"COUNT(*) FILTER (WHERE {rel.unqc_where or 'TRUE'})")
        params.extend(rel.unqc_params)
    scope = f" WHERE ({rel.scope_where})" if rel.scope_where else ""
    params.extend(rel.scope_params)
    row = rel.fetchall(f"SELECT {', '.join(terms)} FROM {rel.relation}{scope}", params)[0]
    shown, total = int(row[0] or 0), int(row[1] or 0)
    if rel.unqc_where is None:
        return FilterImpact(shown, total, total - shown, None)
    unqc = int(row[2] or 0)
    return FilterImpact(shown, total, total - unqc, unqc - shown)


def _positive_value_sql(rule: _PositiveRule) -> tuple[str, list[object]]:
    kind = str(rule.kind)
    col = _q(rule.column)
    if kind == "class":
        return (
            f"CASE WHEN {col} IS NULL THEN NULL WHEN trim(CAST({col} AS VARCHAR)) = ? THEN 1.0 ELSE 0.0 END",
            [str(rule.value).strip()],
        )
    if kind == "threshold":
        op = ">" if rule.above else "<"
        num = f"TRY_CAST({col} AS DOUBLE)"
        return f"CASE WHEN isfinite({num}) THEN CAST({num} {op} ? AS DOUBLE) END", [float(rule.value)]
    raise ValueError(
        f"Positive rule kind {kind!r} is not supported here: use 'class' or 'threshold' "
        "(resolve a vehicle percentile into a threshold first)."
    )


_SITE_AGG = {
    "median": "median(__v)",
    "mean": "avg(__v)",
    "sum": "sum(__v)",
    "count": "CAST(COUNT(*) AS DOUBLE)",
    "fraction_positive": "avg(__v)",
}
_WELL_AGG = {
    "median": "median(value)",
    "mean": "avg(value)",
    "sum": "sum(value)",
    "count": "sum(value)",
    "fraction_positive": "CAST(SUM(n_positive) AS DOUBLE) / SUM(n_objects)",
}


def _order_by(cols: Sequence[str]) -> str:
    return " ORDER BY " + ", ".join(f"{_q(c)} ASC NULLS LAST" for c in cols) if cols else ""


def _two_level(
    rel: FilteredRelation,
    value_sql: str,
    value_params: Sequence[object],
    statistic: SummaryStatistic,
    site_keys: Sequence[str],
    well_keys: Sequence[str] | None,
) -> pd.DataFrame:
    """Objects -> sites (``site_keys``) -> wells (``well_keys``; ``None`` stops at sites)."""
    key_sql = ", ".join(_q(k) for k in site_keys)
    obj_sel, obj_params = rel.select(", ".join([*(_q(k) for k in site_keys), f"{value_sql} AS __v"]))
    keep = "" if statistic == "count" else " WHERE isfinite(__v)"
    positive = statistic == "fraction_positive"
    site_terms = [
        f"{_SITE_AGG[statistic]} AS value",
        "CAST(NULL AS DOUBLE) AS sd" if statistic == "count" else "stddev_samp(__v) AS sd",
        "COUNT(*) AS n_objects",
    ]
    if positive:
        site_terms.append("CAST(SUM(__v) AS BIGINT) AS n_positive")
    group_sites = f" GROUP BY {key_sql}" if site_keys else ""
    site_sql = f"SELECT {', '.join([*(_q(k) for k in site_keys), *site_terms])} FROM obj{keep}{group_sites}"
    params = [*value_params, *obj_params]
    if well_keys is None:
        cols = ", ".join([*(_q(k) for k in site_keys), "value", "sd", "n_objects", "CAST(1 AS BIGINT) AS n_sites"])
        tail = ", n_positive" if positive else ""
        sql = f"WITH obj AS ({obj_sel}), site AS ({site_sql}) SELECT {cols}{tail} FROM site{_order_by(site_keys)}"
        return rel.fetch_df(sql, params)
    well_terms = [
        f"{_WELL_AGG[statistic]} AS value",
        "stddev_samp(value) AS sd",
        "CAST(SUM(n_objects) AS BIGINT) AS n_objects",
        "COUNT(*) AS n_sites",
    ]
    if positive:
        well_terms.append("CAST(SUM(n_positive) AS BIGINT) AS n_positive")
    group_wells = f" GROUP BY {', '.join(_q(k) for k in well_keys)}" if well_keys else ""
    sql = (
        f"WITH obj AS ({obj_sel}), site AS ({site_sql}) "
        f"SELECT {', '.join([*(_q(k) for k in well_keys), *well_terms])} FROM site{group_wells}{_order_by(well_keys)}"
    )
    return rel.fetch_df(sql, params)


def _value_sql(value_col: str | None, statistic: SummaryStatistic, positive: _PositiveRule | None) -> tuple[str, list]:
    if statistic == "count":
        return "CAST(1.0 AS DOUBLE)", []
    if statistic == "fraction_positive":
        if positive is None:
            raise ValueError("statistic='fraction_positive' needs a positive rule (class label or threshold).")
        return _positive_value_sql(positive)
    if not value_col:
        raise ValueError(f"statistic={statistic!r} summarises a feature; pass value_col (e.g. a volume column).")
    return f"TRY_CAST({_q(value_col)} AS DOUBLE)", []


def group_summary(
    rel: FilteredRelation,
    value_col: str | None,
    keys: Sequence[str] = (),
    statistic: str = "median",
    *,
    positive: _PositiveRule | None = None,
    level: str = "well",
    site_col: str = "scene_key",
    well_cols: Sequence[str] = ("Metadata_Plate", "Metadata_Well"),
) -> pd.DataFrame:
    """Objects -> sites -> wells, in two DuckDB GROUP BY passes (the SQL twin of ``aggregate_wells``).

    Sites are ``site_col`` within ``well_cols`` + ``keys``; wells are ``well_cols`` +
    ``keys`` (``well_cols[-1]`` is the well id: without it, or at
    ``level="site"``, every site is its own row). A site's ``value`` is the
    statistic over its objects; a well's is the median (mean) of its site values,
    the total for sum/count, or the pooled fraction for ``fraction_positive``.
    ``sd`` is the sample SD of the object values within a site, of the site values
    within a well. ``n_objects`` counts objects with a value; ``n_sites`` sites.
    ``fraction_positive`` also returns ``n_positive``. Group keys keep NULLs.
    Rows come out ordered by their keys.
    """
    stat = as_literal(str(statistic), SUMMARY_STATISTICS, field="statistic")
    lvl = as_literal(str(level), SUMMARY_LEVELS, field="level")
    value_sql, value_params = _value_sql(value_col, stat, positive)
    columns = set(rel.columns())
    measured = value_col if stat in ("median", "mean", "sum") else (positive.column if positive is not None else None)
    missing = [c for c in _dedupe([site_col, *keys, measured]) if c not in columns]
    if missing:
        raise ValueError(f"group_summary: column(s) {missing} not in {rel.relation}.")
    well_id = well_cols[-1] if well_cols else None
    by_well = lvl == "well" and well_id is not None and well_id in columns
    present_wells = [c for c in well_cols if c in columns]
    site_keys = _dedupe([*present_wells, *keys, site_col])
    if not by_well:
        return _two_level(rel, value_sql, value_params, stat, site_keys, None)
    assert well_id is not None
    n_no_well = rel.fetchall(*rel.narrowed(f"{_q(well_id)} IS NULL").select("COUNT(*)"))[0][0]
    if n_no_well:
        logger.warning("%d objects have no %s and are left out of the wells", int(n_no_well), well_id)
        rel = rel.narrowed(f"{_q(well_id)} IS NOT NULL")
    well_keys = [k for k in site_keys if k != site_col]
    return _two_level(rel, value_sql, value_params, stat, site_keys, well_keys)


def box_summary(rel: FilteredRelation, value_col: str, keys: Sequence[str] = ()) -> pd.DataFrame:
    """Per-group box statistics of ``value_col``: n, mean, median, q1, q3, Tukey fences, min, max.

    The fences are the most extreme values within 1.5 IQR of the quartiles
    (what Plotly's box whiskers draw), so ``go.Box(q1=, median=, q3=,
    lowerfence=, upperfence=)`` reproduces a box over millions of objects
    without shipping them. Non-finite values are ignored.
    """
    keys = _dedupe(keys)
    part = f"PARTITION BY {', '.join(_q(k) for k in keys)}" if keys else ""
    inner, params = rel.select(", ".join([*(_q(k) for k in keys), f"TRY_CAST({_q(value_col)} AS DOUBLE) AS __v"]))
    key_sql = ", ".join(_q(k) for k in keys)
    lo, hi = "q1 - 1.5 * (q3 - q1)", "q3 + 1.5 * (q3 - q1)"
    sql = (
        f"WITH f AS (SELECT * FROM ({inner}) WHERE isfinite(__v)), "
        f"w AS (SELECT *, quantile_cont(__v, 0.25) OVER ({part}) AS q1, "
        f"quantile_cont(__v, 0.75) OVER ({part}) AS q3 FROM f) "
        f"SELECT {key_sql + ', ' if keys else ''}COUNT(*) AS n, avg(__v) AS mean, median(__v) AS median, "
        f"any_value(q1) AS q1, any_value(q3) AS q3, "
        f"min(__v) FILTER (WHERE __v >= {lo}) AS lowerfence, max(__v) FILTER (WHERE __v <= {hi}) AS upperfence, "
        f"min(__v) AS min, max(__v) AS max FROM w"
        f"{' GROUP BY ' + key_sql if keys else ''}{_order_by(keys)}"
    )
    return rel.fetch_df(sql, params)


def class_fractions_by_group(rel: FilteredRelation, class_col: str, keys: Sequence[str] = ()) -> pd.DataFrame:
    """Per-group class counts: ``keys``, ``class``, ``n``, ``n_classified``, ``fraction``.

    Fractions are over the group's classified objects (NULL class rows, e.g.
    objects the classifier never saw, are left out of both counts).
    """
    keys = _dedupe(keys)
    key_sql = ", ".join(_q(k) for k in keys)
    inner, params = rel.narrowed(f"{_q(class_col)} IS NOT NULL").select(
        ", ".join([*(_q(k) for k in keys), f"CAST({_q(class_col)} AS VARCHAR) AS class"])
    )
    part = f"PARTITION BY {key_sql}" if keys else ""
    sql = (
        f"SELECT {key_sql + ', ' if keys else ''}class, COUNT(*) AS n, "
        f"CAST(SUM(COUNT(*)) OVER ({part}) AS BIGINT) AS n_classified, "
        f"COUNT(*) / SUM(COUNT(*)) OVER ({part}) AS fraction "
        f"FROM ({inner}) GROUP BY {key_sql + ', ' if keys else ''}class{_order_by([*keys, 'class'])}"
    )
    return rel.fetch_df(sql, params)


def frame_counts(rel: FilteredRelation, timepoint_col: str = "timepoint", y: str | None = None) -> pd.DataFrame:
    """Objects per timepoint (``timepoint``, ``n``), plus the per-frame ``median`` of ``y`` when given."""
    terms = [f"{_q(timepoint_col)} AS timepoint", "COUNT(*) AS n"]
    if y:
        terms.append(
            f"median(TRY_CAST({_q(y)} AS DOUBLE)) FILTER (WHERE isfinite(TRY_CAST({_q(y)} AS DOUBLE))) AS median"
        )
    sel, params = rel.narrowed(f"{_q(timepoint_col)} IS NOT NULL").select(", ".join(terms))
    return rel.fetch_df(f"{sel} GROUP BY {_q(timepoint_col)} ORDER BY {_q(timepoint_col)}", params)


def group_timeseries(
    rel: FilteredRelation,
    y: str | None,
    group_col: str | None = None,
    stat: str = "median",
    *,
    timepoint_col: str = "timepoint",
) -> pd.DataFrame:
    """Population time course: one row per (timepoint, group) with ``n``, ``value``, ``q1``, ``q3``.

    ``stat`` is ``median`` or ``mean`` of ``y`` (``q1``/``q3`` its interquartile
    range, for a ribbon) or ``count`` of objects (``y`` ignored, no IQR). Built for
    untracked timelapses, where a per-track line would be one point per object.
    """
    st = as_literal(str(stat), _TIMESERIES_STATS, field="stat")
    out_keys = ["timepoint", *([group_col] if group_col else [])]
    key_select = [f"{_q(timepoint_col)} AS timepoint", *([_q(group_col)] if group_col else [])]
    base = rel.narrowed(f"{_q(timepoint_col)} IS NOT NULL")
    group_by = ", ".join(_q(k) for k in out_keys)
    if st == "count":
        sel, params = base.select(", ".join(key_select))
        sql = (
            f"SELECT {group_by}, COUNT(*) AS n, CAST(COUNT(*) AS DOUBLE) AS value, "
            f"CAST(NULL AS DOUBLE) AS q1, CAST(NULL AS DOUBLE) AS q3 FROM ({sel}) GROUP BY {group_by}"
        )
    else:
        if not y:
            raise ValueError(f"stat={st!r} summarises a feature; pass y (or use stat='count').")
        sel, params = base.select(", ".join([*key_select, f"TRY_CAST({_q(y)} AS DOUBLE) AS __v"]))
        agg = "median(__v)" if st == "median" else "avg(__v)"
        sql = (
            f"SELECT {group_by}, COUNT(*) AS n, {agg} AS value, quantile_cont(__v, 0.25) AS q1, "
            f"quantile_cont(__v, 0.75) AS q3 FROM ({sel}) WHERE isfinite(__v) GROUP BY {group_by}"
        )
    return rel.fetch_df(sql + _order_by(out_keys), params)


def population_timecourse(
    rel: FilteredRelation,
    y: str | None = None,
    group_col: str | None = None,
    *,
    timepoint_col: str = "timepoint",
    max_groups: int | None = None,
) -> pd.DataFrame:
    """Objects per timepoint and the median, IQR and mean of ``y`` per (timepoint, group), in one pass.

    Columns: ``timepoint``, ``group`` (only with ``group_col``), ``n`` (every object of the
    frame), ``n_values`` (objects with a finite ``y``), ``median``, ``q1``, ``q3`` and ``mean``
    (NULL without ``y``). The population line of an untracked timelapse and the time-course
    fits both read it, so a fit is made on exactly the values the chart draws. With
    ``max_groups`` only the ``max_groups`` groups holding the most objects are kept;
    ``attrs["n_groups"]`` is the number of groups before that cut and ``attrs["dropped"]``
    how many were left out. Rows are ordered by timepoint, then group.
    """
    tp = _q(timepoint_col)
    base = rel.narrowed(f"{tp} IS NOT NULL")
    n_groups = dropped = 0
    if group_col:
        sel, params = base.select(f"{_q(group_col)} AS __g")
        sizes = base.fetchall(
            f"SELECT __g, COUNT(*) AS n FROM ({sel}) GROUP BY __g ORDER BY n DESC, __g ASC NULLS LAST", params
        )
        n_groups = len(sizes)
        if max_groups is not None and n_groups > max_groups:
            kept = [g for g, _ in sizes[: max(int(max_groups), 0)]]
            values = [g for g in kept if g is not None]
            terms = [f"{_q(group_col)} IN ({', '.join('?' for _ in values)})"] if values else []
            if len(values) < len(kept):
                terms.append(f"{_q(group_col)} IS NULL")
            base = base.narrowed(" OR ".join(terms) or "FALSE", values)
            dropped = n_groups - len(kept)
    value = f"TRY_CAST({_q(y)} AS DOUBLE)" if y else "CAST(NULL AS DOUBLE)"
    keys = ["timepoint", *(["group"] if group_col else [])]
    sel, params = base.select(
        ", ".join([f"{tp} AS timepoint", *([f"{_q(group_col)} AS __g"] if group_col else []), f"{value} AS __v"])
    )
    group_by = ", ".join(["timepoint", *(["__g"] if group_col else [])])
    finite = "FILTER (WHERE isfinite(__v))"
    sql = (
        f"SELECT timepoint{', __g AS "group"' if group_col else ''}, COUNT(*) AS n, "
        f"COUNT(__v) {finite} AS n_values, median(__v) {finite} AS median, "
        f"quantile_cont(__v, 0.25) {finite} AS q1, quantile_cont(__v, 0.75) {finite} AS q3, "
        f"avg(__v) {finite} AS mean FROM ({sel}) GROUP BY {group_by}{_order_by(keys)}"
    )
    out = rel.fetch_df(sql, params)
    out.attrs.update(n_groups=n_groups, dropped=dropped)
    return out


def track_summary(rel: FilteredRelation, roles: ColumnRoles) -> TrackSummary:
    """Tracks, lengths, full-movie tracks and divisions over the shown rows.

    Tracks are keyed per scene (track ids repeat across scenes and projects).
    A track's parent is its largest ``parent >= 0``; ``-1`` / NULL mean none.
    """
    if not roles.track or not roles.timepoint:
        raise ValueError("track_summary needs the track and timepoint columns (ColumnRoles.track / .timepoint).")
    scene = roles.scene_keys
    unit = [f"{_q(c)} AS __s{i}" for i, c in enumerate(scene)] or ["0 AS __s0"]
    unit_cols = [f"__s{i}" for i in range(max(1, len(scene)))]
    us = ", ".join(unit_cols)
    parent = f"TRY_CAST({_q(roles.parent)} AS BIGINT)" if roles.parent else "CAST(NULL AS BIGINT)"
    sel, params = rel.select(
        ", ".join([*unit, f"{_q(roles.track)} AS __t", f"{_q(roles.timepoint)} AS __tp", f"{parent} AS __p"])
    )
    join = " AND ".join(f"tr.{c} IS NOT DISTINCT FROM sc.{c}" for c in unit_cols)
    # MATERIALIZED: f and tr are read by several branches below, and an inlined CTE is
    # recomputed per reference (98 ms -> 25 ms on the 80k-object lattice). COUNT(DISTINCT)
    # keeps a duplicated (object, timepoint) row from lengthening a track.
    sql = (
        f"WITH f AS MATERIALIZED ({sel}), "
        f"tr AS MATERIALIZED (SELECT {us}, __t, COUNT(DISTINCT __tp) AS n, MIN(__tp) AS a, MAX(__tp) AS b, "
        f"MAX(__p) FILTER (WHERE __p >= 0) AS p FROM f WHERE __t IS NOT NULL GROUP BY {us}, __t), "
        f"sc AS (SELECT {us}, MIN(__tp) AS a, MAX(__tp) AS b FROM f GROUP BY {us}), "
        f"fo AS (SELECT COUNT(*), COUNT(__t) FROM f), "
        f"ts AS (SELECT COUNT(*), avg(n), median(n), avg(b - a), COALESCE(SUM(b - a), 0) FROM tr), "
        f"fm AS (SELECT COUNT(*) FROM tr JOIN sc ON {join} WHERE tr.a = sc.a AND tr.b = sc.b), "
        f"ks AS (SELECT COUNT(*) FILTER (WHERE k >= 2), COUNT(*) FROM "
        f"(SELECT {us}, p, COUNT(*) AS k FROM tr WHERE p IS NOT NULL GROUP BY {us}, p)) "
        f"SELECT * FROM fo, ts, fm, ks"
    )
    row = rel.fetchall(sql, params)[0]

    def _opt(v: Any) -> float | None:
        return None if v is None else float(v)

    return TrackSummary(
        n_objects=int(row[0] or 0),
        n_tracked_objects=int(row[1] or 0),
        n_tracks=int(row[2] or 0),
        mean_length=_opt(row[3]),
        median_length=_opt(row[4]),
        mean_span=_opt(row[5]),
        total_span=float(row[6] or 0),
        n_full_movie=int(row[7] or 0),
        n_divisions=int(row[8] or 0),
        n_parents=int(row[9] or 0),
    )


def _control_clause(controls: ControlSpec, roles: ColumnRoles, values: Sequence[str]) -> tuple[str, list[object]]:
    """Rows whose control column is one of ``values``.

    Scene lists (``controls.column=None``) of a multi-project relation hold the scene picker's
    composite ``<dataset>::<scene>`` values, so they are matched against the dataset and scene
    together: the scene key alone repeats across projects and never equals a composite value.
    """
    column = controls.column or roles.scene
    if not column:
        raise ValueError("Controls need a control column, or a scene column for scene lists.")
    marks = ", ".join("?" for _ in values)
    if controls.column is None and roles.dataset:
        key = f"(CAST({_q(roles.dataset)} AS VARCHAR) || ? || CAST({_q(column)} AS VARCHAR))"
        return f"{key} IN ({marks})", [SCENE_SEPARATOR, *values]
    return f"CAST({_q(column)} AS VARCHAR) IN ({marks})", list(values)


def negative_control_threshold(
    rel: FilteredRelation, marker: str, controls: ControlSpec, roles: ColumnRoles, quantile: float = 0.99
) -> float | None:
    """The ``quantile`` of ``marker`` over the negative-control objects (``None`` when there are none)."""
    if not controls.negative:
        return None
    clause, params = _control_clause(controls, roles, controls.negative)
    num = f"TRY_CAST({_q(marker)} AS DOUBLE)"
    sel, sel_params = rel.narrowed(clause, params).select(
        f"quantile_cont({num}, {float(quantile)!r}) FILTER (WHERE isfinite({num}))"
    )
    value = rel.fetchall(sel, sel_params)[0][0]
    return None if value is None else float(value)


# --------------------------------------------------------------------------
# Spec glue
# --------------------------------------------------------------------------


def scope_spec(spec: Any) -> Any:
    """The scope of a FilterSpec-like dataclass: a fresh spec keeping only its scene/dataset fields."""
    names = {f.name for f in fields(spec)}
    return type(spec)(**{n: getattr(spec, n) for n in SCOPE_SPEC_FIELDS if n in names})


def without_qc(spec: Any) -> Any:
    """``spec`` with every QC field (outlier rule, min track length, invert) back at its default."""
    defaults = {f.name: f.default for f in fields(spec) if f.name in QC_SPEC_FIELDS}
    return replace(spec, **defaults)


def relation_for_spec(
    con: Any,
    spec: Any,
    where_fn: Callable[[Any], tuple[str, Sequence[object]]],
    *,
    relation: str = "merged",
) -> FilteredRelation:
    """Build a :class:`FilteredRelation` from a FilterSpec and the store's WHERE builder.

    ``where_fn`` is ``store._where`` (it returns ``(sql, params)``); the scope and
    no-QC variants come from :func:`scope_spec` and :func:`without_qc`.
    """
    where, params = where_fn(spec)
    scope_where, scope_params = where_fn(scope_spec(spec))
    unqc_where, unqc_params = where_fn(without_qc(spec))
    return FilteredRelation(
        con,
        relation,
        where,
        tuple(params),
        scope_where,
        tuple(scope_params),
        unqc_where,
        tuple(unqc_params),
    )


def roles_from_traits(traits: Any, *, group_col: str | None = None, dataset_col: str = "dataset_id") -> ColumnRoles:
    """Column roles from a ``DatasetTraits`` record (the best grouping column unless ``group_col`` is given)."""
    group_cols = tuple(getattr(traits, "group_cols", ()) or ())
    class_cols = tuple(getattr(traits, "class_cols", ()) or ())
    return ColumnRoles(
        group=group_col or (group_cols[0] if group_cols else None),
        class_col=class_cols[0] if class_cols else None,
        confidence="confidence" if getattr(traits, "has_confidence", False) else None,
        dataset=dataset_col if int(getattr(traits, "n_datasets", 1) or 1) > 1 else None,
    )


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def _fmt_num(value: float | None) -> str:
    """Compact KPI number: 392.6, 12.6, 1.16, 0.123, 1.2e+05; ``None`` -> em dash."""
    if value is None or not math.isfinite(value):
        return _DASH
    av = abs(value)
    if av != 0 and (av >= 1e5 or av < 1e-3):
        return f"{value:.3g}"
    if value == int(value):
        return f"{int(value):,}"
    if av >= 10:
        return f"{value:,.1f}"
    return f"{value:.3g}"


def _fmt_pct(fraction: float | None, digits: int = 1) -> str:
    return _DASH if fraction is None else f"{100.0 * fraction:.{digits}f}%"


def _fmt_minutes(minutes: float | None) -> str:
    if minutes is None or not math.isfinite(minutes):
        return _DASH
    if abs(minutes) < 120:
        return f"{minutes:.1f} min" if abs(minutes) < 10 else f"{minutes:.0f} min"
    return f"{minutes / 60.0:.1f} h"


def _cv_tone(value: float | None) -> str:
    return "warn" if value is not None and value > CV_WARN else "default"


def _z_tone(z: float | None) -> str:
    if z is None:
        return "default"
    return "ok" if z >= 0.5 else ("warn" if z >= 0 else "bad")


# --------------------------------------------------------------------------
# KPI cards
# --------------------------------------------------------------------------

_ICONS = {
    "objects": "tabler:circles",
    "tracks": "tabler:route",
    "divisions": "tabler:git-fork",
    "mean_track_length": "tabler:ruler-measure",
    "full_movie": "tabler:movie",
    "objects_first_last": "tabler:trending-up",
    "median_y": "tabler:chart-line",
    "timepoints": "tabler:clock",
    "objects_per_frame": "tabler:stack-2",
    "fold_change": "tabler:arrows-diagonal",
    "median_y_trend": "tabler:chart-arrows",
    "class_shift": "tabler:arrows-shuffle",
    "groups": "tabler:grid-dots",
    "objects_per_group": "tabler:chart-bar",
    "class_mix": "tabler:chart-pie",
    "positive_pct": "tabler:plus-minus",
    "z_prime": "tabler:target",
    "low_confidence": "tabler:alert-triangle",
}


def _card(key: str, label: str, value: str, **kw: Any) -> KpiCard:
    return KpiCard(key=key, label=label, value=value, icon=_ICONS.get(key, ""), **kw)


def _placeholder(key: str, label: str, sub: str, tooltip: str) -> KpiCard:
    return _card(key, label, _DASH, sub=sub, tooltip=tooltip)


class _Kpis:
    """One compute_kpis call: shared query results are computed once and reused across cards."""

    def __init__(
        self,
        rel: FilteredRelation,
        roles: ColumnRoles,
        primary_y: str | None,
        settings: KpiSettings,
        interval_min: float | None,
        y_label: str | None,
    ) -> None:
        self.rel = rel
        self.roles = roles
        self.y = primary_y
        self.settings = settings
        self.interval = interval_min
        self.y_label = y_label or primary_y or "Y"

    # ------------------------------------------------------------ shared data
    @cached_property
    def columns(self) -> set[str]:
        return set(self.rel.columns())

    def has(self, col: str | None) -> bool:
        return bool(col) and col in self.columns

    @cached_property
    def impact(self) -> FilterImpact:
        return filter_impact(self.rel)

    @cached_property
    def y_ok(self) -> bool:
        return self.has(self.y)

    @cached_property
    def y_stats(self) -> tuple[float | None, float | None, float | None]:
        assert self.y
        num = f"TRY_CAST({_q(self.y)} AS DOUBLE)"
        sel, params = self.rel.narrowed(f"isfinite({num})").select(
            f"median({num}), quantile_cont({num}, 0.25), quantile_cont({num}, 0.75)"
        )
        med, q1, q3 = (None if v is None else float(v) for v in self.rel.fetchall(sel, params)[0])
        return med, q1, q3

    @cached_property
    def frames(self) -> pd.DataFrame:
        assert self.roles.timepoint
        return frame_counts(self.rel, self.roles.timepoint, self.y if self.y_ok else None)

    @cached_property
    def tracks(self) -> TrackSummary:
        return track_summary(self.rel, self.roles)

    @cached_property
    def group_keys(self) -> list[str]:
        return [k for k in self.roles.group_keys if self.has(k)]

    @cached_property
    def group_counts(self) -> list[int]:
        keys = self.group_keys
        if not keys:
            return []
        sel, params = self.rel.select(", ".join(_q(k) for k in keys))
        rows = self.rel.fetchall(f"SELECT COUNT(*) FROM ({sel}) GROUP BY {', '.join(_q(k) for k in keys)}", params)
        return [int(r[0]) for r in rows]

    def per_group(
        self,
        rel: FilteredRelation,
        statistic: SummaryStatistic,
        *,
        value_col: str | None = None,
        positive: _PositiveRule | None = None,
    ) -> pd.DataFrame:
        """Per-group values, object -> scene -> group (one level when the group is the scene).

        Unlike :func:`group_summary`, a NULL group is kept as a group, matching the group counts.
        """
        keys = list(self.group_keys)
        site_keys = _dedupe([*keys, *(k for k in self.roles.scene_keys if self.has(k))])
        value_sql, value_params = _value_sql(value_col, statistic, positive)
        well_keys = None if set(site_keys) == set(keys) else keys
        return _two_level(rel, value_sql, value_params, statistic, site_keys, well_keys)

    @cached_property
    def class_col(self) -> str | None:
        col = self.roles.class_col
        return col if self.has(col) else None

    @cached_property
    def pooled_classes(self) -> pd.DataFrame:
        assert self.class_col
        return class_fractions_by_group(self.rel, self.class_col)

    @cached_property
    def focus_class(self) -> str | None:
        if self.settings.focus_class:
            return self.settings.focus_class
        frame = self.pooled_classes
        if frame.empty:
            return None
        return str(frame.sort_values(["n", "class"], ascending=[False, True]).iloc[0]["class"])

    @cached_property
    def threshold(self) -> tuple[float | None, str]:
        """(threshold, how it was chosen) for the positivity rule."""
        s = self.settings
        if s.threshold == AUTO_NEG_P99:
            if s.controls is None or not s.controls.negative or not s.marker:
                return None, "auto threshold needs negative controls"
            thr = negative_control_threshold(self.rel, s.marker, s.controls, self.roles)
            return thr, "p99 of negative controls"
        return (None if s.threshold is None else float(s.threshold)), "threshold"

    @cached_property
    def positive_rule(self) -> PositiveSpec | None:
        thr, _ = self.threshold
        if not self.settings.marker or thr is None:
            return None
        return PositiveSpec(self.settings.marker, "threshold", thr, self.settings.above)

    @property
    def group_noun(self) -> str:
        col = self.roles.group_col or ""
        if col == self.roles.scene:
            return "scene"
        low = col.lower()
        low = low[len("metadata_") :] if low.startswith("metadata_") else low
        return low or "group"

    # ------------------------------------------------------------ helpers
    def _no_y(self, key: str, label: str) -> KpiCard | None:
        if not self.y:
            return _placeholder(key, label, "Pick a Y feature", "Choose the primary Y feature in the rail.")
        if not self.y_ok:
            return _placeholder(key, label, "Y not in this project", f"{self.y!r} is not a column of this project.")
        return None

    def _first_last(self) -> tuple[float, float, int, int] | None:
        frames = self.frames
        if len(frames) < 2:
            return None
        first, last = frames.iloc[0], frames.iloc[-1]
        return float(first["timepoint"]), float(last["timepoint"]), int(first["n"]), int(last["n"])

    def _elapsed_min(self, frames_span: float) -> float | None:
        return None if self.interval is None else frames_span * self.interval

    def _class_fraction_at(self, timepoint: float) -> float | None:
        assert self.class_col and self.roles.timepoint
        rel = self.rel.narrowed(f"{_q(self.roles.timepoint)} = ?", [timepoint])
        frame = class_fractions_by_group(rel, self.class_col)
        hit = frame[frame["class"] == self.focus_class]
        return float(hit["fraction"].iloc[0]) if len(hit) else (0.0 if len(frame) else None)

    # ------------------------------------------------------------ cards
    def objects(self) -> KpiCard:
        imp = self.impact
        if imp.hidden == 0:
            sub = f"of {imp.total:,} · none hidden"
        elif imp.hidden_by_qc is None:
            sub = f"of {imp.total:,} · {imp.hidden:,} hidden by filters"
        elif not imp.hidden_by_filters:
            sub = f"of {imp.total:,} · {imp.hidden_by_qc:,} hidden by QC"
        elif not imp.hidden_by_qc:
            sub = f"of {imp.total:,} · {imp.hidden_by_filters:,} hidden by filters"
        else:
            sub = f"of {imp.total:,} · {imp.hidden_by_filters:,} hidden by filters · {imp.hidden_by_qc:,} by QC"
        return _card(
            "objects",
            "Objects",
            f"{imp.shown:,}",
            sub=sub,
            number=float(imp.shown),
            tooltip="Objects shown out of all objects in the current scope, and how many the filters and QC rules hide.",
        )

    def median_y(self) -> KpiCard:
        label = f"Median {self.y_label}"
        if (missing := self._no_y("median_y", label)) is not None:
            return missing
        med, q1, q3 = self.y_stats
        sub = "" if q1 is None else f"IQR {_fmt_num(q1)}–{_fmt_num(q3)}"
        tone, tooltip = "default", f"Median of {self.y_label} over the shown objects."
        if len(self.group_counts) >= 2 and self.y:
            per_group = self.per_group(self.rel, "median", value_col=self.y)
            group_cv = cv(list(per_group["value"]))
            if group_cv is not None:
                sub = f"{self.group_noun} CV {_fmt_pct(group_cv)}"
                tone = _cv_tone(group_cv)
                tooltip += (
                    f" CV across {self.group_noun}s of the per-{self.group_noun} median (median of site medians)."
                )
        return _card("median_y", label, _fmt_num(med), sub=sub, number=med, tone=tone, tooltip=tooltip)

    # tracking
    def tracks_card(self) -> KpiCard:
        t = self.tracks
        return _card(
            "tracks",
            "Tracks",
            f"{t.n_tracks:,}",
            sub=f"{_fmt_pct(t.tracked_fraction)} of objects tracked" if t.n_objects else "",
            number=float(t.n_tracks),
            tooltip="Distinct tracks among the shown objects (per scene).",
        )

    def divisions(self) -> KpiCard:
        t = self.tracks
        if self.interval is not None and t.total_span > 0:
            rate = t.n_divisions / (t.total_span * self.interval / 60.0)
            sub = f"{_fmt_num(rate)} per track-hour"
        elif t.n_tracks:
            sub = f"{_fmt_num(100.0 * t.n_divisions / t.n_tracks)} per 100 tracks"
        else:
            sub = ""
        return _card(
            "divisions",
            "Divisions",
            f"{t.n_divisions:,}",
            sub=sub,
            number=float(t.n_divisions),
            tooltip=f"Parents with two or more daughter tracks. Parents with any child track: {t.n_parents:,}; "
            "a single child is a continuation, not a division.",
        )

    def mean_track_length(self) -> KpiCard:
        t = self.tracks
        if t.mean_length is None:
            return _placeholder("mean_track_length", "Mean track length", "no tracks", "No tracked objects are shown.")
        frames_txt = f"{_fmt_num(t.mean_length)} frames"
        elapsed = self._elapsed_min(t.mean_span or 0.0)
        median_txt = f"median {_fmt_num(t.median_length)}"
        if elapsed is None:
            value, sub = frames_txt, median_txt
        else:
            value, sub = _fmt_minutes(elapsed), f"{frames_txt} · {median_txt}"
        return _card(
            "mean_track_length",
            "Mean track length",
            value,
            sub=sub,
            number=t.mean_length,
            tooltip="Timepoints per track; with a frame interval, the mean time from a track's first to last frame.",
        )

    def full_movie(self) -> KpiCard:
        t = self.tracks
        return _card(
            "full_movie",
            "Full-movie tracks",
            _fmt_pct(t.full_movie_fraction),
            sub=f"{t.n_full_movie:,} of {t.n_tracks:,} tracks" if t.n_tracks else "",
            number=t.full_movie_fraction,
            tooltip="Tracks present from the first to the last shown timepoint of their scene.",
        )

    def objects_first_last(self) -> KpiCard:
        fl = self._first_last()
        if fl is None:
            return _placeholder("objects_first_last", "Objects first → last", "one timepoint", "Needs two timepoints.")
        t0, t1, n0, n1 = fl
        fold = n1 / n0 if n0 else None
        sub = f"{_fmt_num(fold)}×" if fold is not None else ""
        dbl = doubling_time(n0, n1, self._elapsed_min(t1 - t0))
        if dbl is not None:
            sub += f" · doubling {_fmt_minutes(dbl)}"
        return _card(
            "objects_first_last",
            "Objects first → last",
            f"{n0:,} {_ARROW} {n1:,}",
            sub=sub,
            number=fold,
            tooltip="Objects at the first and last shown timepoint; doubling time only with a frame interval.",
        )

    # timelapse
    def timepoints(self) -> KpiCard:
        frames = self.frames
        n = len(frames)
        sub = ""
        if n:
            t0, t1 = float(frames["timepoint"].iloc[0]), float(frames["timepoint"].iloc[-1])
            elapsed = self._elapsed_min(t1 - t0)
            sub = f"t {_fmt_num(t0)}–{_fmt_num(t1)}" + (f" · {_fmt_minutes(elapsed)}" if elapsed is not None else "")
        return _card(
            "timepoints", "Timepoints", f"{n:,}", sub=sub, number=float(n), tooltip="Distinct timepoints shown."
        )

    def objects_per_frame(self) -> KpiCard:
        counts = [int(c) for c in self.frames["n"]]
        if not counts:
            return _placeholder("objects_per_frame", "Objects / frame", "no objects", "No objects are shown.")
        mean = statistics.fmean(counts)
        return _card(
            "objects_per_frame",
            "Objects / frame",
            _fmt_num(mean),
            sub=f"range {min(counts):,}–{max(counts):,}",
            number=mean,
            tooltip="Mean objects per timepoint (all shown scenes pooled).",
        )

    def fold_change(self) -> KpiCard:
        fl = self._first_last()
        if fl is None:
            return _placeholder("fold_change", "Fold change", "one timepoint", "Needs two timepoints.")
        t0, t1, n0, n1 = fl
        fold = n1 / n0 if n0 else None
        sub = f"{n0:,} {_ARROW} {n1:,}"
        dbl = doubling_time(n0, n1, self._elapsed_min(t1 - t0))
        if dbl is not None:
            sub += f" · doubling {_fmt_minutes(dbl)}"
        return _card(
            "fold_change",
            "Fold change",
            f"{_fmt_num(fold)}×" if fold is not None else _DASH,
            sub=sub,
            number=fold,
            tooltip="Objects at the last shown timepoint over the first; doubling time only with a frame interval.",
        )

    def median_y_trend(self) -> KpiCard:
        label = f"{self.y_label} trend"
        if (missing := self._no_y("median_y_trend", label)) is not None:
            return missing
        frames = self.frames.dropna(subset=["median"])
        if len(frames) < 2:
            return _placeholder("median_y_trend", label, "one timepoint", "Needs per-frame medians at two timepoints.")
        x = [float(v) for v in frames["timepoint"]]
        yv = [float(v) for v in frames["median"]]
        slope = statistics.linear_regression(x, yv).slope
        unit = "/frame"
        if self.interval is not None:
            slope, unit = slope * 60.0 / self.interval, "/h"
        return _card(
            "median_y_trend",
            label,
            f"{'+' if slope > 0 else ''}{_fmt_num(slope)} {unit}",
            sub=f"median {_fmt_num(yv[0])} {_ARROW} {_fmt_num(yv[-1])}",
            number=slope,
            tooltip=f"Least-squares slope of the per-frame median {self.y_label} over time.",
        )

    def class_shift(self) -> KpiCard:
        label = "Class shift"
        if self.class_col is None:
            return _placeholder(
                "class_shift", label, "No classifier run", "Run or select a classifier to see class mix."
            )
        fl = self._first_last()
        cls = self.focus_class
        if fl is None or cls is None:
            return _placeholder("class_shift", label, "one timepoint", "Needs classified objects at two timepoints.")
        f0, f1 = self._class_fraction_at(fl[0]), self._class_fraction_at(fl[1])
        delta = None if f0 is None or f1 is None else f1 - f0
        return _card(
            "class_shift",
            f"{cls} first {_ARROW} last",
            f"{_fmt_pct(f0, 0)} {_ARROW} {_fmt_pct(f1, 0)}",
            sub="" if delta is None else f"{'+' if delta > 0 else ''}{100 * delta:.1f} pts",
            number=delta,
            tooltip=f"Share of classified objects called {cls!r} at the first and last shown timepoint.",
        )

    # plate
    def groups(self) -> KpiCard:
        counts = self.group_counts
        noun = self.group_noun
        if not counts:
            return _placeholder("groups", f"{noun.capitalize()}s", "no groups", "No grouping column in this project.")
        med = statistics.median(counts)
        low = sum(1 for c in counts if c < LOW_COUNT_FRACTION * med)
        return _card(
            "groups",
            f"{noun.capitalize()}s",
            f"{len(counts):,}",
            sub=f"{low:,} low-count" if low else "none low-count",
            tone="warn" if low else "default",
            number=float(len(counts)),
            tooltip=f"{noun.capitalize()}s with shown objects; low-count = fewer than "
            f"{LOW_COUNT_FRACTION:.0%} of the median {noun} count.",
        )

    def objects_per_group(self) -> KpiCard:
        counts = self.group_counts
        label = f"Objects / {self.group_noun}"
        if not counts:
            return _placeholder("objects_per_group", label, "no groups", "No grouping column in this project.")
        mean = statistics.fmean(counts)
        c = cv(counts)
        return _card(
            "objects_per_group",
            label,
            _fmt_num(mean),
            sub=f"CV {_fmt_pct(c)}" if c is not None else f"{len(counts)} {self.group_noun}",
            tone=_cv_tone(c),
            number=mean,
            tooltip=f"Mean objects per {self.group_noun}; CV = between-{self.group_noun} SD / mean (warn above "
            f"{CV_WARN:.0%}).",
        )

    def class_mix(self) -> KpiCard:
        label = "Class mix"
        if self.class_col is None:
            return _placeholder("class_mix", label, "No classifier run", "Run or select a classifier to see class mix.")
        cls = self.focus_class
        if cls is None:
            return _placeholder("class_mix", label, "no classified objects", "No shown object carries a class.")
        pooled = self.pooled_classes
        hit = pooled[pooled["class"] == cls]
        overall = float(hit["fraction"].iloc[0]) if len(hit) else 0.0
        keys = self.group_keys
        if len(self.group_counts) >= 2 and keys:
            frame = class_fractions_by_group(self.rel, self.class_col, keys)
            focus = frame["fraction"].where(frame["class"] == cls, 0.0)
            per_group = [float(v) for v in focus.groupby([frame[k] for k in keys], dropna=False).sum()]
            if len(per_group) >= 2:
                mean, sd = statistics.fmean(per_group), statistics.stdev(per_group)
                return _card(
                    "class_mix",
                    f"{cls}",
                    _fmt_pct(mean),
                    sub=f"± {_fmt_pct(sd)} per {self.group_noun} · overall {_fmt_pct(overall)}",
                    number=mean,
                    tooltip=f"Mean over {self.group_noun}s of the share of classified objects called {cls!r}, "
                    f"± the between-{self.group_noun} SD.",
                )
        n_cls = int(pooled["n"].sum()) if len(pooled) else 0
        return _card(
            "class_mix",
            f"{cls}",
            _fmt_pct(overall),
            sub=f"of {n_cls:,} classified",
            number=overall,
            tooltip=f"Share of classified objects called {cls!r}.",
        )

    def positive_pct(self) -> KpiCard:
        label = "Positive"
        s = self.settings
        if not s.marker:
            return _placeholder(
                "positive_pct", label, "Set marker…", "Pick a marker feature and a threshold in KPI settings."
            )
        if not self.has(s.marker):
            return _placeholder(
                "positive_pct", label, "marker not in this project", f"{s.marker!r} is not a column here."
            )
        thr, how = self.threshold
        rule = self.positive_rule
        if rule is None:
            return _placeholder("positive_pct", label, "Set threshold…", f"No threshold: {how}.")
        frame = self.per_group(self.rel, "fraction_positive", positive=rule)
        n_obj = int(frame["n_objects"].sum()) if len(frame) else 0
        overall = float(frame["n_positive"].sum()) / n_obj if n_obj else None
        per_group = _finite(list(frame["value"])) if len(frame) >= 2 else []
        op = ">" if s.above else "<"
        rule_txt = f"{s.marker} {op} {_fmt_num(thr)}"
        if len(per_group) >= 2:
            mean, sd = statistics.fmean(per_group), statistics.stdev(per_group)
            return _card(
                "positive_pct",
                label,
                _fmt_pct(mean),
                sub=f"± {_fmt_pct(sd)} per {self.group_noun} · overall {_fmt_pct(overall)}",
                number=mean,
                tooltip=f"Objects with {rule_txt} ({how}); mean over {self.group_noun}s ± between-"
                f"{self.group_noun} SD. A per-group statistic, not a full assay QC.",
            )
        return _card(
            "positive_pct",
            label,
            _fmt_pct(overall),
            sub=rule_txt,
            number=overall,
            tooltip=f"Objects with {rule_txt} ({how}).",
        )

    def z_prime_card(self) -> KpiCard:
        label = "Z′"
        s = self.settings
        c = s.controls
        if c is None or not c.negative or not c.positive:
            return _placeholder(
                "z_prime", label, "Z′ needs controls", "Choose negative and positive control groups in KPI settings."
            )
        col = c.column or self.roles.scene
        if not self.has(col):
            return _placeholder("z_prime", label, "control column missing", f"{col!r} is not a column here.")
        values: dict[str, list[float]] = {}
        for which, wanted in (("negative", c.negative), ("positive", c.positive)):
            rel = self.rel.narrowed(*_control_clause(c, self.roles, wanted))
            if s.z_metric == "median_y":
                if not self.y_ok:
                    return _placeholder("z_prime", label, "Pick a Y feature", "Z′ on median Y needs the primary Y.")
                frame = self.per_group(rel, "median", value_col=self.y)
            elif s.z_metric == "positive_pct":
                if s.marker and not self.has(s.marker):
                    return _placeholder(
                        "z_prime", label, "marker not in this project", f"{s.marker!r} is not a column here."
                    )
                if self.positive_rule is None:
                    return _placeholder(
                        "z_prime", label, "Set marker…", "Z′ on positive % needs a marker and threshold."
                    )
                frame = self.per_group(rel, "fraction_positive", positive=self.positive_rule)
            else:
                if self.class_col is None or self.focus_class is None:
                    return _placeholder("z_prime", label, "No classifier run", "Z′ on class % needs classes.")
                frame = self.per_group(
                    rel, "fraction_positive", positive=PositiveSpec(self.class_col, "class", self.focus_class)
                )
            values[which] = _finite(list(frame["value"]))
        z = z_prime(values["positive"], values["negative"])
        n_pos, n_neg = len(values["positive"]), len(values["negative"])
        if z is None:
            return _placeholder(
                "z_prime",
                label,
                f"needs ≥2 groups per control ({n_neg} neg, {n_pos} pos)" if min(n_pos, n_neg) < 2 else "no separation",
                "Z′ = 1 − 3(σp+σn)/|μp−μn| over per-group values; needs two or more groups per control.",
            )
        metric = {"median_y": f"median {self.y_label}", "positive_pct": "positive %", "class_pct": "class %"}
        return _card(
            "z_prime",
            label,
            f"{z:.2f}",
            sub=f"{metric[s.z_metric]} · {n_neg} neg / {n_pos} pos",
            tone=_z_tone(z),
            number=z,
            tooltip="Z′ = 1 − 3(σp+σn)/|μp−μn| over per-group values (≥ 0.5 excellent, 0–0.5 marginal, < 0 "
            "overlapping). A per-group statistic with no plate-position model, not a full assay QC.",
        )

    # single
    def low_confidence(self) -> KpiCard:
        label = "Low confidence"
        col = self.roles.confidence
        if not self.has(col):
            return _placeholder("low_confidence", label, "No confidence values", "No classifier confidence.")
        assert col
        num = f"TRY_CAST({_q(col)} AS DOUBLE)"
        sel, params = self.rel.narrowed(f"{num} IS NOT NULL").select(
            f"COUNT(*), COUNT(*) FILTER (WHERE {num} < {LOW_CONFIDENCE!r})"
        )
        n, low = self.rel.fetchall(sel, params)[0]
        frac = low / n if n else None
        return _card(
            "low_confidence",
            label,
            _fmt_pct(frac),
            sub=f"{int(low or 0):,} of {int(n or 0):,} below {LOW_CONFIDENCE}",
            number=frac,
            tooltip=f"Classified objects whose confidence is below {LOW_CONFIDENCE}.",
        )


_BUILDERS: dict[str, Callable[[_Kpis], KpiCard]] = {
    "objects": _Kpis.objects,
    "median_y": _Kpis.median_y,
    "tracks": _Kpis.tracks_card,
    "divisions": _Kpis.divisions,
    "mean_track_length": _Kpis.mean_track_length,
    "full_movie": _Kpis.full_movie,
    "objects_first_last": _Kpis.objects_first_last,
    "timepoints": _Kpis.timepoints,
    "objects_per_frame": _Kpis.objects_per_frame,
    "fold_change": _Kpis.fold_change,
    "median_y_trend": _Kpis.median_y_trend,
    "class_shift": _Kpis.class_shift,
    "groups": _Kpis.groups,
    "objects_per_group": _Kpis.objects_per_group,
    "class_mix": _Kpis.class_mix,
    "positive_pct": _Kpis.positive_pct,
    "z_prime": _Kpis.z_prime_card,
    "low_confidence": _Kpis.low_confidence,
}

_NEEDS_TIME = {"tracks", "divisions", "mean_track_length", "full_movie", "objects_first_last"}
_NEEDS_FRAMES = {"timepoints", "objects_per_frame", "fold_change", "median_y_trend", "class_shift"}


def compute_kpis(
    rel: FilteredRelation,
    mode: str,
    roles: ColumnRoles | None = None,
    primary_y: str | None = None,
    settings: KpiSettings | None = None,
    interval_min: float | None = None,
    *,
    y_label: str | None = None,
) -> list[KpiCard]:
    """The KPI cards of ``mode`` (``MODE_KPI_KEYS[mode]``, in order) over the shown rows of ``rel``.

    ``primary_y`` is the Y feature the median/trend/Z' cards summarise
    (``y_label`` its display name). ``interval_min`` is minutes per frame, or
    ``None`` when the project records none; rates and durations need it.
    A card that cannot be computed (no classifier, no marker, no controls,
    one timepoint) is a placeholder saying what it needs, never an error.
    """
    m = as_literal(str(mode), KPI_MODES, field="mode")
    if interval_min is not None and not (math.isfinite(float(interval_min)) and float(interval_min) > 0):
        raise ValueError(f"interval_min={interval_min!r} must be a positive number of minutes per frame, or None.")
    ctx = _Kpis(rel, roles or ColumnRoles(), primary_y, settings or KpiSettings(), interval_min, y_label)
    cards: list[KpiCard] = []
    for key in MODE_KPI_KEYS[m]:
        if key in _NEEDS_TIME and not (ctx.has(ctx.roles.track) and ctx.has(ctx.roles.timepoint)):
            cards.append(_placeholder(key, key.replace("_", " ").capitalize(), "no tracking", "No track column."))
        elif key in _NEEDS_FRAMES and not ctx.has(ctx.roles.timepoint):
            cards.append(_placeholder(key, key.replace("_", " ").capitalize(), "no timepoints", "No timepoint column."))
        else:
            cards.append(_BUILDERS[key](ctx))
    return cards
