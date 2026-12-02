"""Replicate-level group comparison: summarise per replicate first, then compare groups.

Objects in one well (or scene) share its conditions, so they are not independent replicates;
a p-value over thousands of cells measures sample size, not evidence. :func:`compare_groups`
therefore never tests objects:

1. Each replicate's value is the MEDIAN of the feature over its objects in the group. The
   replicate is the well (on its plate) when a well column exists, else the scene; with a
   single scene it falls back to tracks (and says they are not independent), and with nothing
   to replicate on it reports summaries without inference. ``replicate="object"`` is refused.
   Objects with no replicate value (an untracked object, a well left blank) belong to no
   replicate and are left out, with a warning that counts them.
2. Each group is compared with a reference group on those replicate values: the difference of
   means with a t confidence interval, the ratio of means, Hedges' g with an approximate
   interval, and a rank test. When the two groups share most of their replicates (classes
   within the same scenes: at least 3 shared, and at least half of the larger group) the
   design is PAIRED: per-replicate differences, ``g_z`` and the Wilcoxon signed-rank test.
   Otherwise it is independent: Welch's interval, Hedges' ``g`` and the Mann-Whitney U test.
   p-values are Benjamini-Hochberg adjusted across the contrasts.
3. Warnings flag fewer than 3 replicates (no interval or p-value is computed then), groups
   that come from a classifier (circularity: its training features are unknown), and a batch
   variable (a ``Metadata_`` column, a date / instrument / barcode parsed from scene names,
   or the project) that coincides with the groups.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .describe import NONE_LABEL, plate_column, well_column
from .structured_query import PROJECT, Condition, build_where, natural_key
from .views import (
    MERGED,
    ExploreError,
    ProjectView,
    classify_column,
    common_suffix,
    quote_ident,
    resolve_column,
    round_sig,
    scene_name_tokens,
)

__all__ = [
    "Contrast",
    "GroupComparison",
    "GroupComparisonRequest",
    "GroupSummary",
    "benjamini_hochberg",
    "compare_groups",
]

MIN_REPLICATES = 3
MAX_GROUPS = 50
_MAX_LISTED = 20
_BATCH_TOKENS = ("date", "instrument", "barcode")
_MAX_METADATA_KEYS = 10

Design = Literal["paired", "independent"]


def _r(value: Any) -> Any:
    return round_sig(value)


@dataclass(frozen=True)
class GroupComparisonRequest:
    """Compare ``feature`` between the groups of ``group_by``.

    ``groups`` restricts the comparison to those groups; ``reference`` is the group the others
    are compared with (default: the one with the most replicates). ``replicate`` is ``"auto"``
    or a column naming the replicate unit; ``"object"`` is refused.
    """

    feature: str
    group_by: str
    groups: tuple[str, ...] | None = None
    reference: str | None = None
    replicate: str = "auto"
    where: tuple[Condition, ...] = ()
    confidence: float = 0.95


@dataclass(frozen=True)
class GroupSummary:
    """One group's replicate values: how many, and their median, mean, SD and range."""

    group: str
    n_replicates: int
    n_objects: int
    median: float
    mean: float
    sd: float | None
    min: float
    max: float

    def to_dict(self) -> dict[str, Any]:
        return {k: _r(v) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class Contrast:
    """One group against the reference, on replicate values (see the module docstring)."""

    group: str
    reference: str
    design: Design
    n: int
    n_reference: int
    mean: float
    mean_reference: float
    difference: float
    difference_ci: tuple[float, float] | None
    ratio: float | None
    effect_size: float | None
    effect_size_kind: str
    effect_size_ci: tuple[float, float] | None
    test: str | None
    p_value: float | None
    p_adjusted: float | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            out[k] = [_r(x) for x in v] if isinstance(v, tuple) else _r(v)
        return {k: v for k, v in out.items() if v is not None or k in ("p_value", "difference_ci")}


@dataclass(frozen=True)
class GroupComparison:
    """The result of :func:`compare_groups`."""

    feature: str
    group_by: str
    replicate_unit: str
    reference: str
    groups: tuple[GroupSummary, ...]
    contrasts: tuple[Contrast, ...]
    warnings: tuple[str, ...]
    objects_used: int
    objects_excluded_missing: int
    description: str
    seconds: float
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison": self.description,
            "feature": self.feature,
            "group_by": self.group_by,
            "replicate_unit": self.replicate_unit,
            "reference": self.reference,
            "groups": [g.to_dict() for g in self.groups],
            "contrasts": [c.to_dict() for c in self.contrasts],
            "warnings": list(self.warnings),
            "objects_used": self.objects_used,
            "objects_excluded_missing": self.objects_excluded_missing,
            "notes": list(self.notes),
            "seconds": _r(self.seconds),
        }


def benjamini_hochberg(pvalues: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values; ``None`` entries are skipped and stay ``None``."""
    indexed = sorted(((p, i) for i, p in enumerate(pvalues) if p is not None), reverse=True)
    m = len(indexed)
    out: list[float | None] = [None] * len(pvalues)
    running = 1.0
    for rank_from_top, (p, i) in enumerate(indexed):
        rank = m - rank_from_top
        running = min(running, p * m / rank)
        out[i] = min(1.0, running)
    return out


def _t_ci(mean: float, se: float, df: float, confidence: float) -> tuple[float, float] | None:
    from scipy import stats

    if not math.isfinite(se) or df <= 0:
        return None
    half = float(stats.t.ppf(0.5 + confidence / 2, df)) * se
    return (mean - half, mean + half)


def _paired(a: list[float], b: list[float], confidence: float) -> dict[str, Any]:
    from scipy import stats

    d = [x - y for x, y in zip(a, b, strict=True)]
    n = len(d)
    mean_d = statistics.fmean(d)
    out: dict[str, Any] = {"difference": mean_d, "test": "Wilcoxon signed-rank", "kind": "g_z (paired)"}
    sd = statistics.stdev(d) if n > 1 else float("nan")
    out["ci"] = _t_ci(mean_d, sd / math.sqrt(n), n - 1, confidence) if n > 1 and sd > 0 else None
    if n > 1 and sd > 0:
        j = 1 - 3 / (4 * (n - 1) - 1) if n > 2 else 1.0
        g = j * mean_d / sd
        se = math.sqrt(1 / n + g * g / (2 * n))
        z = float(stats.norm.ppf(0.5 + confidence / 2))
        out["g"], out["g_ci"] = g, (g - z * se, g + z * se)
    else:
        out["g"], out["g_ci"] = None, None
    if all(x == 0 for x in d):
        out["p"] = 1.0
    else:
        out["p"] = float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)
    return out


def _independent(a: list[float], b: list[float], confidence: float) -> dict[str, Any]:
    from scipy import stats

    n1, n2 = len(a), len(b)
    m1, m2 = statistics.fmean(a), statistics.fmean(b)
    v1, v2 = statistics.variance(a), statistics.variance(b)
    out: dict[str, Any] = {"difference": m1 - m2, "test": "Mann-Whitney U", "kind": "Hedges g (independent)"}
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se > 0:
        df = se**4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        out["ci"] = _t_ci(m1 - m2, se, df, confidence)
    else:
        out["ci"] = None
    pooled = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if pooled > 0:
        j = 1 - 3 / (4 * (n1 + n2) - 9)
        g = j * (m1 - m2) / pooled
        se_g = math.sqrt((n1 + n2) / (n1 * n2) + g * g / (2 * (n1 + n2)))
        z = float(stats.norm.ppf(0.5 + confidence / 2))
        out["g"], out["g_ci"] = g, (g - z * se_g, g + z * se_g)
    else:
        out["g"], out["g_ci"] = None, None
    out["p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return out


def _resolve_replicate(view: ProjectView, request: GroupComparisonRequest, group_col: str) -> tuple[str, list[str]]:
    """The replicate column and the warnings its choice needs."""
    choice = request.replicate.strip()
    if choice.lower() in ("object", "objects", "cell", "cells", "none"):
        raise ExploreError(
            "Refusing to compare groups with objects as replicates: cells in one well or scene share its "
            "conditions, so object-level p-values count cells, not evidence. Use replicate='auto' (well or "
            "scene), or bfs_query_features for descriptive per-object summaries."
        )
    if choice != "auto":
        return resolve_column(choice, list(view.columns)), []
    well = well_column(view)
    # A well column left blank names no replicate (objects without one are left out).
    if well is not None and view.execute(f"SELECT 1 FROM {MERGED} WHERE {quote_ident(well)} IS NOT NULL LIMIT 1"):
        return well, []
    n_scenes = int(view.execute(f"SELECT COUNT(DISTINCT scene_key) FROM {MERGED}")[0][0])
    if n_scenes >= 2:
        return "scene_key", []
    if "track_id" in view.columns and view.execute(f"SELECT 1 FROM {MERGED} WHERE track_id IS NOT NULL LIMIT 1"):
        return "track_id", [
            "Only one scene: replicates are tracks within it. Tracks share the scene's conditions, so the "
            "p-values describe this movie, not a reproducible difference."
        ]
    raise ExploreError(
        "Nothing to replicate on: one scene, no wells and no tracks. Per-object p-values would count cells, "
        "not evidence. Report descriptive numbers (bfs_query_features) and say more scenes or wells are needed."
    )


def _group_sql(view: ProjectView, group_col: str) -> tuple[str, list[Any]]:
    if group_col == PROJECT and PROJECT not in view.columns:
        return "CAST(? AS VARCHAR)", [view.label]
    return f"CAST({quote_ident(group_col)} AS VARCHAR)", []


def _replicate_values(
    view: ProjectView, feature: str, group_col: str, rep_col: str, where: str, wparams: list[Any]
) -> tuple[dict[str, dict[str, tuple[float, int]]], int, int, int]:
    """``{group: {replicate: (median, n_objects)}}`` plus objects used and excluded.

    Excluded objects come in two counts: those missing the feature, and those that have it but
    no replicate value (a NULL ``rep_col`` names no replicate, so it is not one).
    """
    gsql, gparams = _group_sql(view, group_col)
    f, r = quote_ident(feature), quote_ident(rep_col)
    # Replicate ids repeat across their container: well names across plates, track ids across scenes.
    if rep_col == well_column(view):
        scope = plate_column(view.columns)
    else:
        scope = "scene_key" if rep_col == "track_id" and "scene_key" in view.columns else None
    ssql = f"CAST({quote_ident(scope)} AS VARCHAR)" if scope else "CAST(NULL AS VARCHAR)"
    rows = view.execute(
        f"SELECT {gsql} AS g, {ssql} AS sc, CAST({r} AS VARCHAR) AS r, MEDIAN({f}), COUNT({f}) "
        f"FROM {MERGED} WHERE {where} AND {f} IS NOT NULL AND {r} IS NOT NULL GROUP BY 1, 2, 3",
        [*gparams, *wparams],
    )
    out: dict[str, dict[str, tuple[float, int]]] = {}
    for g, sc, rv, med, n in rows:
        key = NONE_LABEL if g is None else str(g)
        rep = f"{view.label}:{'' if sc is None else f'{sc}:'}{rv}"
        out.setdefault(key, {})[rep] = (float(med), int(n))
    used, total, no_rep = view.execute(
        f"SELECT COUNT({f}) FILTER (WHERE {r} IS NOT NULL), COUNT(*), COUNT({f}) FILTER (WHERE {r} IS NULL) "
        f"FROM {MERGED} WHERE {where}",
        wparams,
    )[0]
    return out, int(used), int(total) - int(used) - int(no_rep), int(no_rep)


def _batch_keys(
    view: ProjectView, group_col: str, rep_col: str, where: str, wparams: list[Any]
) -> dict[str, dict[str, set[str]]]:
    """``{batch name: {group: set(values)}}`` for Metadata_ columns and scene-name tokens."""
    gsql, gparams = _group_sql(view, group_col)
    out: dict[str, dict[str, set[str]]] = {}
    meta = [c for c in view.columns if c.startswith("Metadata_") and c not in (group_col, rep_col)]
    for col in meta[:_MAX_METADATA_KEYS]:
        rows = view.execute(
            f"SELECT DISTINCT {gsql}, CAST({quote_ident(col)} AS VARCHAR) FROM {MERGED} WHERE {where}",
            [*gparams, *wparams],
        )
        for g, value in rows:
            out.setdefault(col, {}).setdefault(NONE_LABEL if g is None else str(g), set()).add(str(value))
    scene_col = next((c for c in ("scene_id", "scene", "position") if c in view.columns), None)
    if scene_col is not None and group_col != scene_col:
        rows = view.execute(
            f"SELECT DISTINCT {gsql}, CAST({quote_ident(scene_col)} AS VARCHAR) FROM {MERGED} WHERE {where}",
            [*gparams, *wparams],
        )
        for g, scene in rows:
            tokens = scene_name_tokens(scene)
            for token in _BATCH_TOKENS:
                value = tokens.get(token)
                if value:
                    out.setdefault(f"{token} (parsed from scene names)", {}).setdefault(
                        NONE_LABEL if g is None else str(g), set()
                    ).add(str(value))
    return out


def _aliased(batches: dict[str, dict[str, set[str]]], groups: Sequence[str]) -> list[str]:
    """Batch variables that take one value per compared group and differ between groups."""
    out = []
    for name, by_group in batches.items():
        values = [by_group.get(g, set()) for g in groups]
        if all(len(v) == 1 for v in values) and len({next(iter(v)) for v in values}) > 1:
            out.append(name)
    return out


def _summary(group: str, reps: dict[str, tuple[float, int]]) -> GroupSummary:
    values = [v for v, _ in reps.values()]
    return GroupSummary(
        group=group,
        n_replicates=len(values),
        n_objects=sum(n for _, n in reps.values()),
        median=float(statistics.median(values)),
        mean=float(statistics.fmean(values)),
        sd=float(statistics.stdev(values)) if len(values) > 1 else None,
        min=float(min(values)),
        max=float(max(values)),
    )


def _contrast(
    group: str, reference: str, a: dict[str, tuple[float, int]], b: dict[str, tuple[float, int]], confidence: float
) -> Contrast:
    shared = sorted(set(a) & set(b))
    # Pair only when most replicates are shared: one shared well out of ten would otherwise
    # turn a 10-vs-11 comparison into a paired test of n=1.
    if len(shared) >= MIN_REPLICATES and 2 * len(shared) >= max(len(a), len(b)):
        xs, ys = [a[r][0] for r in shared], [b[r][0] for r in shared]
        design: Design = "paired"
        note = None
        dropped = len(a) + len(b) - 2 * len(shared)
        if dropped:
            note = f"{dropped} replicate(s) present in only one of the two groups were left out of the paired test."
    else:
        xs, ys = [v for v, _ in a.values()], [v for v, _ in b.values()]
        design = "independent"
        note = (
            f"{len(shared)} replicate(s) are in both groups, too few to pair; the independent comparison "
            "counts them on both sides as if they were independent."
            if shared
            else None
        )
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    ratio = mean_x / mean_y if mean_y else None
    enough = len(xs) >= MIN_REPLICATES and len(ys) >= MIN_REPLICATES
    if not enough:
        return Contrast(
            group,
            reference,
            design,
            len(xs),
            len(ys),
            mean_x,
            mean_y,
            mean_x - mean_y,
            None,
            ratio,
            None,
            "g_z (paired)" if design == "paired" else "Hedges g (independent)",
            None,
            None,
            None,
            note=f"Fewer than {MIN_REPLICATES} replicates; no interval or p-value." + (f" {note}" if note else ""),
        )
    stats_out = _paired(xs, ys, confidence) if design == "paired" else _independent(xs, ys, confidence)
    return Contrast(
        group=group,
        reference=reference,
        design=design,
        n=len(xs),
        n_reference=len(ys),
        mean=mean_x,
        mean_reference=mean_y,
        difference=stats_out["difference"],
        difference_ci=stats_out["ci"],
        ratio=ratio,
        effect_size=stats_out["g"],
        effect_size_kind=stats_out["kind"],
        effect_size_ci=stats_out["g_ci"],
        test=stats_out["test"],
        p_value=stats_out["p"],
        note=note,
    )


def compare_groups(views: ProjectView | Sequence[ProjectView], request: GroupComparisonRequest) -> GroupComparison:
    """Compare one feature between groups on replicate-level values (see the module docstring).

    Raises:
        ExploreError: an unknown column or group, ``replicate="object"``, a non-numeric feature,
            fewer than two groups, or nothing to replicate on.
    """
    t0 = time.perf_counter()
    seq = [views] if isinstance(views, ProjectView) else list(views)
    if not seq:
        raise ExploreError("compare_groups needs at least one project view.")
    if not 0.5 < request.confidence < 1:
        raise ExploreError(f"confidence must be between 0.5 and 1; got {request.confidence}.")
    warnings: list[str] = []
    per_group: dict[str, dict[str, tuple[float, int]]] = {}
    batches: dict[str, dict[str, set[str]]] = {}
    used = excluded = no_replicate = 0
    rep_units: list[str] = []
    feature_col = group_col = ""
    for view in seq:
        feature_col = resolve_column(request.feature, list(view.columns))
        if not view.is_numeric(feature_col):
            raise ExploreError(f"{feature_col} is text; compare a numeric feature.")
        group_col = (
            PROJECT
            if request.group_by == PROJECT and PROJECT not in view.columns
            else resolve_column(request.group_by, list(view.columns))
        )
        rep_col, rep_warnings = _resolve_replicate(view, request, group_col)
        warnings += rep_warnings
        rep_units.append(rep_col)
        where, wparams, _ = build_where(view, request.where)
        values, u, x, nr = _replicate_values(view, feature_col, group_col, rep_col, where, wparams)
        used, excluded, no_replicate = used + u, excluded + x, no_replicate + nr
        for g, reps in values.items():
            per_group.setdefault(g, {}).update(reps)
        for name, by_group in _batch_keys(view, group_col, rep_col, where, wparams).items():
            for g, vals in by_group.items():
                batches.setdefault(name, {}).setdefault(g, set()).update(vals)
        if len(seq) > 1:
            for g in values:
                batches.setdefault(PROJECT, {}).setdefault(g, set()).add(view.label)

    available = sorted(per_group, key=lambda g: (g == NONE_LABEL, natural_key(g)))
    if request.groups:
        missing = [g for g in request.groups if g not in per_group]
        if missing:
            raise ExploreError(
                f"No objects in group(s) {', '.join(missing)} of {request.group_by}; groups with data: "
                f"{', '.join(available[:_MAX_LISTED])}{' ...' if len(available) > _MAX_LISTED else ''}."
            )
        chosen = list(dict.fromkeys(request.groups))
    else:
        chosen = [g for g in available if g != NONE_LABEL]
        if NONE_LABEL in per_group:
            n_none = sum(n for _, n in per_group[NONE_LABEL].values())
            warnings.append(f"{n_none} objects with no {request.group_by} value were left out.")
    if len(chosen) < 2:
        raise ExploreError(
            f"Need at least two groups of {request.group_by} with data; found {', '.join(chosen) or 'none'}."
        )
    if len(chosen) > MAX_GROUPS:
        raise ExploreError(
            f"{len(chosen)} groups of {request.group_by}; compare at most {MAX_GROUPS}. Pass groups=[...] to choose."
        )
    if request.reference is not None:
        if request.reference not in chosen:
            raise ExploreError(
                f"reference {request.reference!r} is not one of the compared groups: {', '.join(chosen)}."
            )
        reference = request.reference
    else:
        reference = max(chosen, key=lambda g: (len(per_group[g]), sum(n for _, n in per_group[g].values())))
    suffix = common_suffix(seq[0].columns)
    feature_name = feature_col[: -len(suffix)] if suffix and feature_col.endswith(suffix) else feature_col
    rep_unit = rep_units[0] if len(set(rep_units)) == 1 else "/".join(dict.fromkeys(rep_units))
    if no_replicate:
        warnings.append(f"{no_replicate} objects with no {rep_unit} value were left out: they belong to no replicate.")
    if len(seq) > 1:
        rep_unit = f"{rep_unit} within project"

    summaries = tuple(_summary(g, per_group[g]) for g in chosen)
    few = [s.group for s in summaries if s.n_replicates < MIN_REPLICATES]
    if few:
        warnings.append(
            f"Fewer than {MIN_REPLICATES} {rep_unit} replicates in {', '.join(few)}: no interval or p-value for "
            "those contrasts. More wells or scenes are needed before calling a difference."
        )
    if group_col != PROJECT and classify_column(group_col).family == "classifier":
        warnings.append(
            f"Groups come from classifier output ({group_col}). Its training features are unknown, so if it "
            f"was trained on {feature_name} or a correlated feature the difference is partly built in "
            "(circularity). Treat it as a description of the classes, not an independent finding."
        )
    for name in _aliased(batches, chosen):
        warnings.append(
            f"The groups coincide with {name}: each group comes from one {name} value, so a difference "
            "cannot be separated from a batch effect."
        )

    contrasts = [
        _contrast(g, reference, per_group[g], per_group[reference], request.confidence)
        for g in chosen
        if g != reference
    ]
    adjusted = benjamini_hochberg([c.p_value for c in contrasts])
    contrasts = [replace(c, p_adjusted=p) for c, p in zip(contrasts, adjusted, strict=True)]
    where_words = build_where(seq[0], request.where)[2]
    description = (
        f"{feature_name} by {request.group_by}: median per {rep_unit} first, each group against {reference}"
        + (f", where {' and '.join(where_words)}" if where_words else "")
    )
    return GroupComparison(
        feature=feature_name,
        group_by=request.group_by,
        replicate_unit=rep_unit,
        reference=reference,
        groups=summaries,
        contrasts=tuple(contrasts),
        warnings=tuple(dict.fromkeys(warnings)),
        objects_used=used,
        objects_excluded_missing=excluded,
        description=description,
        seconds=time.perf_counter() - t0,
        notes=(
            "Replicate values are per-replicate medians; difference and ratio compare their means.",
            f"p-values are Benjamini-Hochberg adjusted across {sum(1 for c in contrasts if c.p_value is not None)} "
            "contrast(s).",
        ),
    )
