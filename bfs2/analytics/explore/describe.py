"""Compact description of one or more projects' result tables, sized for an LLM context.

:func:`describe` answers "what is in this project" before any analysis: rows, scenes (and
wells when a well column exists), timepoints and tracks, every classifier run with its class
counts, feature columns grouped by family, and missing values grouped by PATTERN. On the
25-scene plate 319 columns are empty on the same 1,549 of 9,815 rows; listing them one by one
would cost thousands of tokens and hide the one fact that matters (those rows have no nuclear
measurements at all), so columns that are missing on exactly the same rows are reported as one
entry. Columns with equal missing counts are verified to share rows with one
``SUM(CAST(missing(a) <> missing(b) AS INT))`` query per count group before they are merged.

Everything returned is a frozen dataclass with ``to_dict()``; floats are rounded to four
significant digits and every list is capped, with totals reported.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import batched
from typing import Any

from .views import (
    MERGED,
    ProjectView,
    classify_column,
    common_suffix,
    infer_data_type,
    quote_ident,
    round_sig,
    scene_name_tokens,
)

__all__ = [
    "MEASUREMENT_FAMILIES",
    "ClassifierSummary",
    "DataBrief",
    "FamilySummary",
    "GroupCounts",
    "MissingPattern",
    "ProjectBrief",
    "describe",
    "describe_view",
    "measurement_columns",
    "missing_counts",
    "missing_patterns",
    "plate_column",
    "well_column",
]

MEASUREMENT_FAMILIES = frozenset(
    {"morphology", "intensity", "texture", "neighbors", "location", "tracking", "embedding"}
)
NONE_LABEL = "<none>"
_COLUMNS_PER_SELECT = 500
_MAX_EXAMPLES = 3
_MAX_PATTERNS = 10
_MAX_CLASSES = 20
_MAX_LISTED = 10
# Anchors tried per equal-count group before the rest is reported as one unverified pattern.
_MAX_PATTERN_ANCHORS = 20
_WELL_COLUMNS = ("Metadata_Well", "Metadata_well", "well", "Well", "well_id")
_SCENE_COLUMNS = ("scene_id", "scene", "position")
_THREE_D = re.compile(r"(?:^|_)(?:volume|centroid_z|bbox_z)")
_TWO_D = re.compile(r"(?:^|_)area")


def _r(value: Any) -> Any:
    return round_sig(value)


@dataclass(frozen=True)
class GroupCounts:
    """Objects per scene (or per well): how many groups and the spread of their sizes."""

    column: str
    count: int
    min: int
    median: float
    max: int
    smallest: tuple[tuple[str, int], ...]
    largest: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "count": self.count,
            "min": self.min,
            "median": _r(self.median),
            "max": self.max,
            "smallest": [list(p) for p in self.smallest],
            "largest": [list(p) for p in self.largest],
        }


@dataclass(frozen=True)
class ClassifierSummary:
    """One classifier run: its column, class counts (``<none>`` = unlabelled objects)."""

    run: str
    primary: bool
    column: str
    classes: tuple[tuple[str, int], ...]
    classes_total: int
    training_features: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "primary": self.primary,
            "column": self.column,
            "classes": dict(self.classes),
            "classes_total": self.classes_total,
            "training_features": self.training_features,
        }


@dataclass(frozen=True)
class FamilySummary:
    """Feature columns of one family (morphology, intensity, ...)."""

    family: str
    count: int
    channels: tuple[str, ...]
    compartments: tuple[str, ...]
    sources: tuple[str, ...]
    examples: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "channels": list(self.channels),
            "compartments": list(self.compartments),
            "sources": list(self.sources),
            "examples": list(self.examples),
        }


@dataclass(frozen=True)
class MissingPattern:
    """Columns that are missing (NULL or NaN) on the same rows.

    ``same_rows`` is False only for the remainder of a count group whose rows could not all be
    matched within the anchor budget: those columns share a missing COUNT, not verified rows.
    """

    rows_missing: int
    fraction: float
    columns: tuple[str, ...]
    families: tuple[tuple[str, int], ...]
    same_rows: bool = True

    def to_dict(self, suffix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {
            "rows_missing": self.rows_missing,
            "fraction": _r(self.fraction),
            "columns": len(self.columns),
            "families": dict(self.families),
            "examples": [_strip(c, suffix) for c in self.columns[:_MAX_EXAMPLES]],
        }
        if not self.same_rows:
            out["same_rows"] = False
        return out


@dataclass(frozen=True)
class ProjectBrief:
    """Everything :func:`describe` reports about one project; see the module docstring."""

    label: str
    features_file: str
    format: str
    cache: dict[str, Any]
    data_type: str
    dims: str
    objects: int
    scenes: GroupCounts | None
    wells: GroupCounts | None
    scene_name_tokens: dict[str, Any]
    timepoints: int
    tracks: int
    tracked_objects: int
    tracking_runs: tuple[str, ...]
    classifiers: tuple[ClassifierSummary, ...]
    column_suffix: str
    columns_total: int
    families: tuple[FamilySummary, ...]
    missing_patterns: tuple[MissingPattern, ...]
    columns_with_missing: int
    non_numeric: tuple[str, ...]
    seconds: float
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        suffix = self.column_suffix
        return {
            "label": self.label,
            "features_file": self.features_file,
            "format": self.format,
            "cache": self.cache,
            "data_type": self.data_type,
            "dims": self.dims,
            "objects": self.objects,
            "scenes": self.scenes.to_dict() if self.scenes else None,
            "wells": self.wells.to_dict() if self.wells else None,
            "scene_name_tokens": self.scene_name_tokens,
            "timepoints": self.timepoints,
            "tracks": self.tracks,
            "tracked_objects": self.tracked_objects,
            "tracking_runs": list(self.tracking_runs),
            "classifiers": [c.to_dict() for c in self.classifiers],
            "column_suffix": suffix,
            "columns_total": self.columns_total,
            "families": {f.family: f.to_dict() for f in self.families},
            "missing_patterns": [p.to_dict(suffix) for p in self.missing_patterns[:_MAX_PATTERNS]],
            "missing_patterns_total": len(self.missing_patterns),
            "columns_with_missing": self.columns_with_missing,
            "non_numeric": [_strip(c, suffix) for c in self.non_numeric[:_MAX_LISTED]],
            "non_numeric_total": len(self.non_numeric),
            "seconds": _r(self.seconds),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DataBrief:
    """Briefs for every project plus the columns they do not share."""

    projects: tuple[ProjectBrief, ...]
    columns_not_shared: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"projects": [p.to_dict() for p in self.projects]}
        if self.columns_not_shared is not None:
            out["columns_not_shared"] = self.columns_not_shared
        return out


def _strip(column: str, suffix: str) -> str:
    """Column name without the repeated image-chain suffix (every tool accepts both forms)."""
    return column[: -len(suffix)] if suffix and column.endswith(suffix) and column != suffix else column


def well_column(view: ProjectView) -> str | None:
    """The well column of a plate project, or ``None`` when wells are not annotated."""
    return next((c for c in _WELL_COLUMNS if c in view.columns), None)


def plate_column(columns: Iterable[Any]) -> str | None:
    """The plate column that qualifies a well (well names repeat across plates), or ``None``.

    ``Metadata_Plate`` in any case; ``columns`` is a view's or a DataFrame's column names.
    """
    return next((c for c in columns if isinstance(c, str) and c.lower() == "metadata_plate"), None)


def scene_column(view: ProjectView) -> str | None:
    """The raw scene-name column carried over from the features table."""
    return next((c for c in _SCENE_COLUMNS if c in view.columns), None)


def measurement_columns(view: ProjectView) -> list[str]:
    """Numeric per-object measurement columns (no ids, classifier output or metadata)."""
    return [c for c in view.numeric_columns() if classify_column(c).family in MEASUREMENT_FAMILIES]


def missing_counts(view: ProjectView, columns: Iterable[str] | None = None) -> dict[str, int]:
    """Rows missing per column (NaN is stored as NULL), ``_COLUMNS_PER_SELECT`` columns per query."""
    out: dict[str, int] = {}
    for chunk in batched(list(view.columns if columns is None else columns), _COLUMNS_PER_SELECT, strict=False):
        exprs = ", ".join(f"COUNT(*) - COUNT({quote_ident(c)})" for c in chunk)
        row = view.execute(f"SELECT {exprs} FROM {MERGED}")[0]
        out.update(zip(chunk, (int(v) for v in row), strict=True))
    return out


def _row_mismatches(view: ProjectView, anchor: str, others: Sequence[str]) -> list[int]:
    """For each column, the number of rows where its missingness differs from ``anchor``'s."""
    out: list[int] = []
    for chunk in batched(others, _COLUMNS_PER_SELECT, strict=False):
        a = view.missing_expr(anchor)
        exprs = ", ".join(f"SUM(CAST({a} <> {view.missing_expr(c)} AS INTEGER))" for c in chunk)
        row = view.execute(f"SELECT {exprs} FROM {MERGED}")[0]
        out.extend(int(v or 0) for v in row)
    return out


def missing_patterns(view: ProjectView, counts: dict[str, int], n_rows: int) -> list[MissingPattern]:
    """Group columns that are missing on exactly the same rows, largest groups first."""
    by_count: dict[int, list[str]] = {}
    for col, n in counts.items():
        if n > 0:
            by_count.setdefault(n, []).append(col)

    def pattern(n: int, cols: Sequence[str], same_rows: bool = True) -> MissingPattern:
        fam = Counter(classify_column(c).family for c in cols)
        return MissingPattern(n, n / n_rows if n_rows else 0.0, tuple(cols), tuple(fam.most_common()), same_rows)

    patterns: list[MissingPattern] = []
    for n, cols in by_count.items():
        # Every column missing on every row trivially shares the pattern.
        if n == n_rows or len(cols) == 1:
            patterns.append(pattern(n, cols))
            continue
        remaining = list(cols)
        for _ in range(_MAX_PATTERN_ANCHORS):
            if not remaining:
                break
            anchor, others = remaining[0], remaining[1:]
            mismatches = _row_mismatches(view, anchor, others)
            patterns.append(pattern(n, [anchor, *(c for c, m in zip(others, mismatches, strict=True) if m == 0)]))
            remaining = [c for c, m in zip(others, mismatches, strict=True) if m != 0]
        if remaining:
            patterns.append(pattern(n, remaining, same_rows=False))
    patterns.sort(key=lambda p: (-len(p.columns), -p.rows_missing))
    return patterns


def _group_counts(view: ProjectView, column: str, scope: str | None = None) -> GroupCounts | None:
    """Objects per value of ``column``; with ``scope`` (a well's plate), per ``scope:column`` pair."""
    keys = [c for c in (scope, column) if c]
    by = ", ".join(str(i) for i in range(1, len(keys) + 1))
    rows = view.execute(f"SELECT {', '.join(quote_ident(c) for c in keys)}, COUNT(*) FROM {MERGED} GROUP BY {by}")
    pairs = sorted((":".join(NONE_LABEL if k is None else str(k) for k in r[:-1]), int(r[-1])) for r in rows)
    if not pairs:
        return None
    ordered = sorted(pairs, key=lambda p: (p[1], p[0]))
    sizes = [n for _, n in ordered]
    return GroupCounts(
        column=column,
        count=len(pairs),
        min=sizes[0],
        median=float(statistics.median(sizes)),
        max=sizes[-1],
        smallest=tuple(ordered[:_MAX_EXAMPLES]),
        largest=tuple(reversed(ordered[-_MAX_EXAMPLES:])),
    )


def _scene_tokens(view: ProjectView) -> dict[str, Any]:
    col = scene_column(view)
    if col is None:
        return {}
    names = [str(r[0]) for r in view.execute(f"SELECT DISTINCT {quote_ident(col)} FROM {MERGED} LIMIT 1000") if r[0]]
    if not names:
        return {}
    parsed = [scene_name_tokens(n) for n in names]
    out: dict[str, Any] = {"example": sorted(names)[0], "source": "parsed"}
    for key in ("barcode", "date", "instrument"):
        values = sorted({str(p[key]) for p in parsed if p[key]})
        out[key] = values[0] if len(values) == 1 else (values[:5] or None)
    return out


def _classifiers(view: ProjectView) -> tuple[ClassifierSummary, ...]:
    out: list[ClassifierSummary] = []
    for run in view.classifier_runs:
        rows = view.execute(f"SELECT {quote_ident(run.class_column)}, COUNT(*) FROM {MERGED} GROUP BY 1")
        classes = sorted(((str(k) if k is not None else NONE_LABEL), int(n)) for k, n in rows)
        classes.sort(key=lambda p: -p[1])
        out.append(
            ClassifierSummary(
                run=run.name,
                primary=run.primary,
                column=run.class_column,
                classes=tuple(classes[:_MAX_CLASSES]),
                classes_total=sum(1 for c, _ in classes if c != NONE_LABEL),
            )
        )
    return tuple(out)


def _families(columns: Sequence[str], suffix: str) -> tuple[FamilySummary, ...]:
    groups: dict[str, list[str]] = {}
    for col in columns:
        groups.setdefault(classify_column(col).family, []).append(col)
    out = []
    for family, cols in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        infos = [classify_column(c) for c in cols]
        examples = list(dict.fromkeys(_strip(c, suffix) for c in cols))[:_MAX_EXAMPLES]
        out.append(
            FamilySummary(
                family=family,
                count=len(cols),
                channels=tuple(sorted({i.channel for i in infos if i.channel})),
                compartments=tuple(sorted({i.compartment for i in infos if i.compartment})),
                sources=tuple(sorted({i.source for i in infos})),
                examples=tuple(examples),
            )
        )
    return tuple(out)


def _dims(columns: Iterable[str]) -> str:
    cols = list(columns)
    if any(_THREE_D.search(c) for c in cols):
        return "3D"
    if any(_TWO_D.search(c) for c in cols):
        return "2D"
    return "unknown"


def describe_view(view: ProjectView) -> ProjectBrief:
    """Describe one project's merged table (see the module docstring)."""
    t0 = time.perf_counter()
    cols = view.columns
    has_tp = "timepoint" in cols
    has_track = "track_id" in cols
    tp_sql = "COUNT(DISTINCT timepoint)" if has_tp else "1"
    trk_sql = (
        "COUNT(DISTINCT CAST(scene_key AS VARCHAR) || ':' || CAST(track_id AS VARCHAR)), COUNT(track_id)"
        if has_track
        else "0, 0"
    )
    n_rows, n_tp, n_tracks, n_tracked = view.execute(f"SELECT COUNT(*), {tp_sql}, {trk_sql} FROM {MERGED}")[0]
    n_rows, n_tp, n_tracks, n_tracked = int(n_rows), int(n_tp or 0), int(n_tracks or 0), int(n_tracked or 0)

    scenes = _group_counts(view, "scene_key") if "scene_key" in cols else None
    well = well_column(view)
    # Well names repeat across plates: a well is counted once per plate.
    wells = _group_counts(view, well, plate_column(cols)) if well else None
    suffix = common_suffix(cols)
    counts = missing_counts(view)
    patterns = missing_patterns(view, counts, n_rows)
    non_numeric = tuple(
        c for c in cols if not view.is_numeric(c) and classify_column(c).family not in {"id", "classifier", "metadata"}
    )
    notes: list[str] = []
    if patterns and patterns[0].rows_missing:
        top = patterns[0]
        if top.same_rows:
            notes.append(
                f"{len(top.columns)} columns are missing on the same {top.rows_missing} rows "
                f"({100 * top.fraction:.2f}% of objects); those rows drop out of every statistic on them."
            )
        else:
            notes.append(
                f"{len(top.columns)} columns are each missing on {top.rows_missing} rows "
                f"({100 * top.fraction:.2f}% of objects); whether they are the same rows was not verified."
            )
    if non_numeric:
        notes.append(f"{len(non_numeric)} text columns (e.g. neighbour id lists) cannot be used as numbers.")
    return ProjectBrief(
        label=view.label,
        features_file=view.features_file,
        format=view.features_format,
        cache={"state": view.cache_state, "path": view.cache_path.as_posix(), "open_s": _r(view.open_seconds)},
        data_type=infer_data_type(n_tp, n_tracked, scenes.count if scenes else 1, well is not None),
        dims=_dims(cols),
        objects=n_rows,
        scenes=scenes,
        wells=wells,
        scene_name_tokens=_scene_tokens(view),
        timepoints=n_tp,
        tracks=n_tracks,
        tracked_objects=n_tracked,
        tracking_runs=view.tracking_runs,
        classifiers=_classifiers(view),
        column_suffix=suffix,
        columns_total=len(cols),
        families=_families(list(cols), suffix),
        missing_patterns=tuple(patterns),
        columns_with_missing=sum(1 for n in counts.values() if n),
        non_numeric=non_numeric,
        seconds=time.perf_counter() - t0,
        notes=tuple(notes),
    )


def _columns_not_shared(views: Sequence[ProjectView]) -> dict[str, Any]:
    sets = [set(v.columns) for v in views]
    shared = set.intersection(*sets)
    union = set.union(*sets)
    missing_by = {v.label: len(union - set(v.columns)) for v in views}
    return {
        "count": len(union - shared),
        "examples": sorted(union - shared)[:_MAX_LISTED],
        "missing_by_project": missing_by,
    }


def describe(views: ProjectView | Sequence[ProjectView]) -> DataBrief:
    """Describe one project or several; with several, also report the columns they do not share."""
    seq = [views] if isinstance(views, ProjectView) else list(views)
    if not seq:
        raise ValueError("describe needs at least one project view.")
    briefs = tuple(describe_view(v) for v in seq)
    return DataBrief(briefs, _columns_not_shared(seq) if len(seq) > 1 else None)
