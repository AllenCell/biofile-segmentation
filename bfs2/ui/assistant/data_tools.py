"""Read-only tools over projects' result tables: describe, query, quality checks, group and project comparison.

A mixin of ``AssistantTools`` (see ``tool_base``). Every tool reads the merged table of one project
or several through the exploration engine (``bfs2.analytics.explore``): a DuckDB VIEW over a parquet
cache of what the Data Viewer shows, on a connection that can read nothing else. The model never
supplies SQL; column names are resolved against the table and values are bound.

- **Which projects.** ``projects`` takes analysis-set labels or project folders. With none, a tool
  uses the analysis set (``bfs_set_analysis_projects``, saved in ``.bfs_assistant/analysis_set.json``)
  or else this project.
- **Context size.** Results are compact JSON sized for the model's context (:func:`result_limit`,
  6,000 characters for one project): lists are cut in the engine (with totals), shared text is said
  once, and :func:`fit_result` shortens the least informative lists further when a result is still
  too large, recording what it cut under ``trimmed``. The seven tool definitions together stay
  under 8,000 characters (the roadmap allows ~16k for every new assistant tool).
- **Statistics on replicates.** Group comparisons summarise per well or scene first (the engine
  refuses objects as replicates); project comparisons report effect sizes on per-replicate medians
  and no p-values, because projects are not replicates of each other.
- **Writes.** Only the engine's parquet cache (``<project>/.data_viewer/cache/``, or a per-user folder
  when the project is not writable), the analysis set and a query CSV on request. No feature table,
  setting or project file is ever changed.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import batched
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, cast

from mcp.types import CallToolResult
from pydantic import BaseModel, ConfigDict, Field

from bfs2.analytics.explore.describe import describe, measurement_columns, plate_column, well_column
from bfs2.analytics.explore.groups import GroupComparisonRequest, compare_groups
from bfs2.analytics.explore.qc import qc_checks
from bfs2.analytics.explore.structured_query import (
    AGGREGATES,
    PROJECT,
    Agg,
    Bin,
    Condition,
    Measure,
    StructuredQuery,
    replicate_column,
    run_query,
)
from bfs2.analytics.explore.views import (
    MERGED,
    ColumnResolutionError,
    ExploreError,
    ProjectView,
    ViewCache,
    classify_column,
    common_suffix,
    infer_data_type,
    quote_ident,
    resolve_column,
    round_sig,
)
from bfs2.analytics.multi_store import canonical_column_names, features_chain, infer_chain, is_intensity_derived
from bfs2.analytics.provenance_diff import (
    CATEGORY_DESCRIPTIONS,
    MEASUREMENT_CATEGORIES,
    ProvenanceDiff,
    SettingDifference,
    diff_projects,
)
from bfs2.analytics.provenance_diff import ProjectRef as ProvenanceRef

from .tool_base import ToolMixin, content_result, structured_content_errors

#: Most projects one analysis set (and one call) may cover; also the number of views kept open.
MAX_PROJECTS = 8
#: JSON characters a single-project result aims to stay under (about 1.5k tokens).
MAX_RESULT_CHARS = 6000
#: Added for each further project a result covers, up to MAX_TOTAL_RESULT_CHARS.
EXTRA_PROJECT_CHARS = 3000
MAX_TOTAL_RESULT_CHARS = 18000
ANALYSIS_SET_FILE = "analysis_set.json"
QUERIES_DIRNAME = "queries"
#: Hedges g at or above this is a large shift (Cohen's conventional 0.8).
LARGE_SHIFT = 0.8
MAX_TOP_SHIFTS = 30
MAX_LIST_LIMIT = 200
_MAX_BATCH_FACTS = 12
_MAX_LABEL = 40
_MAX_FACT_CHARS = 100
_MAX_SETTINGS_SHOWN = 8
_MAX_SETTINGS_NAMED = 12
_MAX_VALUE_CHARS = 60
_COLUMNS_PER_SELECT = 200
#: Feature families compare_projects leaves out: coordinates say where an object sat in the image.
_SHIFT_EXCLUDED_FAMILIES = frozenset({"location"})
#: The lists fit_result may shorten, least informative first: examples and spare detail go long
#: before a finding, a result row or a missing-value pattern. Nothing else is ever cut (a row's own
#: values, a where condition, a value list).
TRIM_ORDER = (
    "examples",
    "smallest",
    "largest",
    "most_extreme",
    "scenes_most_affected",
    "non_numeric",
    "tracking_runs",
    "more",
    "conflicts",
    "notes",
    "borderline",
    "runs",
    "fact_differences",
    "differ",
    "classifiers",
    "outliers",
    "missing_patterns",
    "groups",
    "contrasts",
    "warnings",
    "rows",
    "findings",
)
#: Characters kept free for the ``trimmed`` summary once fit_result starts cutting.
_TRIM_NOTE_RESERVE = 400
_ANALYTICS_HINT = (
    "The data tools need DuckDB, which comes with BFS2's analytics extra. Install it into BFS2's environment "
    "(pip install 'bfs2[analytics]', or reinstall with the full installer) and restart BFS2."
)
_SET_LOCK = threading.Lock()
_VIEWS_LOCK = threading.Lock()

Op = Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "between", "is_null", "not_null"]
Projects = Annotated[tuple[str, ...], Field(description="Labels or folders; default: the analysis set")]
#: Measures are written the way result columns are labelled: ``median(gpu_volume_um3_C0_nuclei)``.
Measures = Annotated[tuple[str, ...], Field(description=f"'agg(column)' or 'count(*)'; agg: {', '.join(AGGREGATES)}")]
_MEASURE_RE = re.compile(r"^\s*(\w+)\s*\(\s*(.+?)\s*\)\s*$")


def _drop_titles(schema: dict[str, Any]) -> None:
    """Leave pydantic's generated titles out of a model's JSON schema: they repeat the field names."""
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)


class _Strict(BaseModel):
    """An argument model that refuses keys it does not define, so a misspelt key is an error, not ignored."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_drop_titles)


class AnalysisProject(_Strict):
    path: str = Field(description="Project folder")
    label: str = Field(default="", description="Default: folder name")
    batch: dict[str, str] = Field(default_factory=dict, description="e.g. {'microscope': 'Nikon1'}")


class ConditionArg(_Strict):
    column: str
    op: Op
    value: Any = Field(default=None, description="A list for in/not_in, [low, high] for between")


class BinArg(_Strict):
    column: str
    bins: int = 10
    mode: Literal["quantile", "width"] = "quantile"


@dataclass(frozen=True)
class Target:
    """A project a data tool reads: its folder, the label results use, and the user's batch facts."""

    root: Path
    label: str
    batch: dict[str, str] = field(default_factory=dict)


# ----------------------------------------------------------------------------- pure helpers


def _norm(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def require_analytics() -> None:
    """Raise an actionable error when DuckDB (the analytics extra) is not installed."""
    try:
        import duckdb  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(_ANALYTICS_HINT) from exc


def parse_measure(text: str) -> Measure:
    """``"median(col)"`` -> ``Measure(col, "median")``; ``"count(*)"`` counts objects; a bare name is its median.

    Raises:
        ExploreError: an unknown aggregate, naming the valid ones.
    """
    match = _MEASURE_RE.match(text)
    if match is None:
        return Measure(text.strip())
    agg, column = match.group(1).lower(), match.group(2)
    if agg not in AGGREGATES:
        raise ExploreError(f"Unknown aggregate {agg!r} in {text!r}; use one of {', '.join(AGGREGATES)}.")
    return Measure(column, cast(Agg, agg))


def unique_labels(labels: Sequence[str]) -> list[str]:
    """``labels`` with repeats (ignoring case) made unique as ``name #2``, ``name #3``.

    A suffixed name another label already uses is skipped: ``sample, sample, sample #2`` gives
    ``sample, sample #3, sample #2``.
    """
    taken = {label.casefold() for label in labels}
    seen: set[str] = set()
    out = []
    for label in labels:
        name, n = label, 2
        if label.casefold() in seen:
            while f"{label} #{n}".casefold() in taken:
                n += 1
            name = f"{label} #{n}"
            taken.add(name.casefold())
        seen.add(label.casefold())
        out.append(name)
    return out


def _short(value: Any, limit: int = _MAX_VALUE_CHARS) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[: limit - 3] + "..."
    return value


def _json_len(value: Any) -> int:
    return len(json.dumps(value, default=str))


def result_limit(n_projects: int) -> int:
    """The JSON characters a result covering ``n_projects`` projects may use."""
    return min(MAX_RESULT_CHARS + max(0, n_projects - 1) * EXTRA_PROJECT_CHARS, MAX_TOTAL_RESULT_CHARS)


def _lists_under(node: Any, key: str, path: str = "") -> Iterable[tuple[str, list[Any]]]:
    """``(path, list)`` for every list of more than one item stored under ``key`` anywhere in ``node``."""
    if isinstance(node, dict):
        for k, value in node.items():
            sub = f"{path}.{k}" if path else str(k)
            if k == key and isinstance(value, list) and len(value) > 1:
                yield sub, value
            yield from _lists_under(value, key, sub)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _lists_under(value, key, f"{path}[{i}]")


def fit_result(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    """Shorten ``payload``'s listed details until its JSON is at most ``limit`` characters.

    Lists are cut key by key in :data:`TRIM_ORDER` (least informative first), the largest list of
    the current key first, each to half its length at a time and never below one item; a key is
    exhausted before the next is touched. What was cut is recorded in ``payload["trimmed"]`` per key
    (``"<path>: kept k of n"`` for one list, ``"N lists shortened"`` for several), so the model knows
    a list is incomplete and can narrow its request.
    """
    cut: dict[str, dict[str, tuple[int, int]]] = {}
    for key in TRIM_ORDER:
        while _json_len(payload) > limit - (_TRIM_NOTE_RESERVE if cut else 0):
            candidates = list(_lists_under(payload, key))
            if not candidates:
                break
            path, target = max(candidates, key=lambda item: _json_len(item[1]))
            original = cut.setdefault(key, {}).get(path, (0, len(target)))[1]
            del target[max(1, len(target) // 2) :]
            cut[key][path] = (len(target), original)
    if cut:
        payload["trimmed"] = {
            key: (f"{path}: kept {kept} of {n}" if len(paths) == 1 else f"{len(paths)} lists shortened")
            for key, paths in cut.items()
            for path, (kept, n) in list(paths.items())[:1]
        }
    if _json_len(payload) > limit:
        payload["note_size"] = "This result is larger than usual; narrow the request (fewer projects or columns)."
    return payload


def hedges_g(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Hedges' g of ``xs`` against ``ys`` (bias-corrected standardized mean difference).

    ``None`` when either side has fewer than two values or the pooled SD is 0.
    """
    n1, n2 = len(xs), len(ys)
    if n1 < 2 or n2 < 2:
        return None
    pooled = math.sqrt(((n1 - 1) * statistics.variance(xs) + (n2 - 1) * statistics.variance(ys)) / (n1 + n2 - 2))
    if pooled == 0:
        return None
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return j * (statistics.fmean(xs) - statistics.fmean(ys)) / pooled


def table_chain(view: ProjectView) -> str | None:
    """The preprocessing chain of a view's features table: from its file name, else its gpu_* columns."""
    glob = view.sources.features_glob
    return (features_chain(glob) if "*" not in glob else None) or infer_chain(view.columns)


def replicate_medians(view: ProjectView, columns: Sequence[str]) -> tuple[str, dict[str, list[float]]]:
    """``(replicate column, {column: [median per replicate]})``; replicates with no value are skipped.

    A well is one replicate per plate (well names repeat across plates); an object with no well is no
    replicate and is left out.
    """
    rep = replicate_column(view)
    plate = plate_column(view.columns) if rep == well_column(view) else None
    group = ", ".join(quote_ident(c) for c in (plate, rep) if c)
    out: dict[str, list[float]] = {c: [] for c in columns}
    for chunk in batched(columns, _COLUMNS_PER_SELECT, strict=False):
        exprs = ", ".join(f"MEDIAN({quote_ident(c)})" for c in chunk)
        sql = f"SELECT {exprs} FROM {MERGED} WHERE {quote_ident(rep)} IS NOT NULL GROUP BY {group}"
        for row in view.execute(sql):
            for col, value in zip(chunk, row, strict=True):
                if value is not None and math.isfinite(float(value)):
                    out[col].append(float(value))
    return rep, out


def _shift_features(view: ProjectView, chain: str | None) -> dict[str, str]:
    """``{canonical name: column}`` for the measurements a project comparison uses."""
    renames, _ = canonical_column_names(list(view.columns), chain)
    return {
        renames.get(c, c): c
        for c in measurement_columns(view)
        if classify_column(c).family not in _SHIFT_EXCLUDED_FAMILIES
    }


def _pick_features(names: Sequence[str], shared: Sequence[str], chains: Iterable[str | None]) -> list[str]:
    suffixes = [f"_{c}" for c in chains if c]
    picked = []
    for name in names:
        try:
            picked.append(resolve_column(name, shared))
        except ColumnResolutionError:
            stripped = next((name[: -len(s)] for s in suffixes if name.endswith(s)), None)
            if stripped is None:
                raise
            picked.append(resolve_column(stripped, shared))
    return list(dict.fromkeys(picked))


def feature_shifts(
    views: Sequence[ProjectView],
    *,
    reference: str | None = None,
    features: Sequence[str] | None = None,
    top: int = 10,
) -> dict[str, Any]:
    """How each shared measurement moves between projects, on replicate (well or scene) medians.

    Per project and feature: the median of its replicate medians, the ratio to the reference
    project's, and Hedges' g of the replicate medians against the reference's. Features are ranked by
    their largest |g| across projects (by |log2 ratio| when no project has two replicates). Columns
    are matched across projects after stripping each table's chain suffix
    (:func:`~bfs2.analytics.multi_store.canonical_column_names`); when the tables were measured on
    different chains, intensity and texture features are reported apart as chain-confounded.

    Raises:
        ExploreError: fewer than two projects, an unknown reference, or no shared measurement.
    """
    if len(views) < 2:
        raise ExploreError("Comparing projects needs at least two.")
    labels = [v.label for v in views]
    ref_label = reference or labels[0]
    if ref_label not in labels:
        raise ExploreError(f"reference {ref_label!r} is not one of the compared projects: {', '.join(labels)}.")
    chains = {v.label: table_chain(v) for v in views}
    maps = {v.label: _shift_features(v, chains[v.label]) for v in views}
    ref_map = maps[ref_label]
    shared = [name for name in ref_map if all(name in m for m in maps.values())]
    not_shared = set().union(*map(set, maps.values())) - set(shared)
    if features:
        shared = _pick_features(features, shared, chains.values())
    if not shared:
        channels = "; ".join(
            f"{label}: {', '.join(sorted({c for n in m if (c := classify_column(n).channel)})) or 'none'}"
            for label, m in maps.items()
        )
        raise ExploreError(
            "The projects share no numeric measurement column, even without each table's chain suffix. "
            f"Channels measured: {channels}. Compare features one project at a time, or projects with the "
            "same channels."
        )
    mixed_chains = len({c for c in chains.values() if c}) > 1
    values: dict[str, dict[str, list[float]]] = {}
    units: dict[str, str] = {}
    replicates: dict[str, int] = {}
    for view in views:
        rep, medians = replicate_medians(view, [maps[view.label][name] for name in shared])
        units[view.label] = rep
        values[view.label] = {name: medians[maps[view.label][name]] for name in shared}
        replicates[view.label] = max((len(v) for v in values[view.label].values()), default=0)
    others = [label for label in labels if label != ref_label]
    use_g = replicates[ref_label] >= 2 and any(replicates[o] >= 2 for o in others)
    rows: list[dict[str, Any]] = []
    unmeasured = 0
    for name in shared:
        if any(not values[label][name] for label in labels):
            unmeasured += 1  # a column a project has but never filled says nothing about a shift
            continue
        ref_vals = values[ref_label][name]
        ref_med = float(statistics.median(ref_vals))
        entry: dict[str, Any] = {"feature": name, "family": classify_column(name).family, "medians": {}, "g": {}}
        entry["medians"][ref_label] = ref_med
        entry["ratio"] = {}
        for other in others:
            vals = values[other][name]
            med = float(statistics.median(vals))
            entry["medians"][other] = med
            entry["ratio"][other] = med / ref_med if ref_med else None
            entry["g"][other] = hedges_g(vals, ref_vals)
        scores = (
            [abs(g) for g in entry["g"].values() if g is not None]
            if use_g
            else [abs(math.log2(r)) for r in entry["ratio"].values() if r is not None and r > 0]
        )
        entry["score"] = max(scores, default=0.0)
        entry["confounded"] = mixed_chains and is_intensity_derived(name)
        rows.append(entry)
    rows.sort(key=lambda e: -e["score"])
    ranked = [e for e in rows if not e["confounded"]]
    head = ["feature", "family", *(f"median {label}" for label in labels)]
    head += [f"ratio {o}" for o in others] + ([f"g {o}" for o in others] if use_g else [])

    def as_row(e: dict[str, Any]) -> list[Any]:
        cells: list[Any] = [e["feature"], e["family"], *(round_sig(e["medians"].get(label)) for label in labels)]
        cells += [round_sig(e["ratio"].get(o)) for o in others]
        if use_g:
            cells += [round_sig(e["g"].get(o)) for o in others]
        return cells

    # CellProfiler repeats a mask's shape measurements under every channel (C0 and C1 of one mask
    # are the same numbers); list each set of numbers once.
    shown: list[list[Any]] = []
    seen: set[tuple[Any, ...]] = set()
    identical = 0
    for e in ranked:
        if len(shown) >= max(1, min(top, MAX_TOP_SHIFTS)):
            break
        row = as_row(e)
        numbers = tuple(row[1:])
        if numbers in seen:
            identical += 1
            continue
        seen.add(numbers)
        shown.append(row)

    by_family: dict[str, dict[str, Any]] = {}
    for e in ranked:
        fam = by_family.setdefault(e["family"], {"features": 0, "largest": e["feature"], "_g": {o: [] for o in others}})
        fam["features"] += 1
        for o in others:
            g = e["g"].get(o)
            if g is not None:
                fam["_g"][o].append(abs(g))
    for fam in by_family.values():
        gs = fam.pop("_g")
        if use_g:
            fam["median_abs_g"] = {o: round_sig(statistics.median(v)) if v else None for o, v in gs.items()}
            fam["large"] = {o: sum(1 for g in v if g >= LARGE_SHIFT) for o, v in gs.items()}
    out: dict[str, Any] = {
        "reference": ref_label,
        "replicate_unit": units,
        "replicates": replicates,
        "features_compared": len(rows),
        "features_not_shared": len(not_shared),
        "chains": chains,
        "ranked_by": "largest |Hedges g| across projects"
        if use_g
        else "largest |log2 ratio| (too few replicates for g)",
        "columns": head,
        "rows": shown,
        "by_family": by_family,
        "method": (
            "median per replicate first; median = median of those per project; ratio = project / reference; "
            f"g = Hedges g of replicate medians vs reference (0.2 small, 0.5 medium, {LARGE_SHIFT} large). "
            "No p-values: the projects are the units compared, not replicates."
        ),
    }
    if identical:
        out["identical_rows_skipped"] = identical
    if unmeasured:
        out["features_empty_in_a_project"] = unmeasured
    confounded = [e["feature"] for e in rows if e["confounded"]]
    if confounded:
        out["chain_confounded"] = {"count": len(confounded), "examples": confounded[:3]}
        out["notes"] = [
            "The tables were measured on different preprocessing chains, so intensity and texture features "
            "differ by chain alone; they are left out of the ranking."
        ]
    return out


def _setting_entry(d: SettingDifference, labels: Sequence[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {"key": d.key, "values": dict(zip(labels, (_short(v) for v in d.values), strict=True))}
    if d.default_only:
        entry["default_only"] = True
    if d.path_like:
        entry["compared_by_file_name"] = True
    if d.unverified:
        entry["unverified"] = list(d.unverified)
    if d.only_unverified:
        entry["only_unverified"] = True
    return entry


def provenance_summary(diff: ProvenanceDiff) -> dict[str, Any]:
    """The parts of a provenance diff the model needs, sized for its context.

    Every category that can change the features table lists its differing settings (verified ones
    first, at most a few with values, more by name); downstream and cosmetic differences are counted.
    """
    labels = diff.labels
    groups = diff.by_category()
    settings: dict[str, Any] = {}
    for category in MEASUREMENT_CATEGORIES:
        diffs = sorted(groups[category], key=lambda d: (d.only_unverified, d.default_only, d.path_like, d.key))
        if not diffs:
            continue
        settings[category] = {
            "count": len(diffs),
            "changes": CATEGORY_DESCRIPTIONS[category],
            "differ": [_setting_entry(d, labels) for d in diffs[:_MAX_SETTINGS_SHOWN]],
        }
        rest = [d.key for d in diffs[_MAX_SETTINGS_SHOWN:]]
        if rest:
            settings[category]["more"] = rest[:_MAX_SETTINGS_NAMED]
    return {
        "findings": diff.findings(),
        "projects": [
            {
                "label": p.label,
                "table": p.features_table.name if p.features_table else None,
                "chain": p.chain,
                "snapshot": p.snapshot.path.name if p.snapshot.path else None,
                "snapshot_source": p.snapshot.source,
                "upstream_settings": p.upstream_status,
                "conflicts": list(p.conflicts),
            }
            for p in diff.projects
        ],
        "settings": settings,
        "counts": {
            "compared": diff.n_settings_compared,
            "material": len(diff.material),
            "downstream": len(groups["downstream"]),
            "cosmetic": len(groups["cosmetic"]),
            "spelling_only": diff.n_equal_after_normalization,
        },
        "fact_differences": [
            {"name": f.name, "values": dict(zip(labels, (_short(v) for v in f.values), strict=True))}
            for f in diff.fact_differences
        ],
    }


def _column_stats(view: ProjectView, columns: Sequence[str]) -> dict[str, list[Any]]:
    """``{column: [missing fraction, min, median, max]}``; text columns get only the missing fraction."""
    n = int(view.execute(f"SELECT COUNT(*) FROM {MERGED}")[0][0]) or 1
    out: dict[str, list[Any]] = {}
    for chunk in batched(columns, _COLUMNS_PER_SELECT, strict=False):
        exprs = []
        for c in chunk:
            q = quote_ident(c)
            exprs.append(f"COUNT(*) - COUNT({q})")
            exprs += [f"MIN({q})", f"MEDIAN({q})", f"MAX({q})"] if view.is_numeric(c) else ["NULL", "NULL", "NULL"]
        row = view.execute(f"SELECT {', '.join(exprs)} FROM {MERGED}")[0]
        for i, c in enumerate(chunk):
            missing, lo, med, hi = row[4 * i : 4 * i + 4]
            out[c] = [round_sig(int(missing) / n), round_sig(lo), round_sig(med), round_sig(hi)]
    return out


def query_matches(word: str, name: str, family: str) -> bool:
    """True when one query word describes a column.

    The word matches the column's family, one ``_``-separated part of its name (so ``c1`` finds
    channel C1 and not C10, ``nuclei`` the compartment), or, from three characters on, any part of
    the name (``vol`` finds ``gpu_volume_um3``). Case is ignored.
    """
    w, low = word.lower(), name.lower()
    return w == family or w in low.split("_") or (len(w) >= 3 and w in low)


def list_features(
    views: Sequence[ProjectView],
    *,
    query: str = "",
    limit: int = 40,
) -> dict[str, Any]:
    """Columns that every word of ``query`` describes (:func:`query_matches`), merged across projects
    by name without the chain suffix, in table order, each with its missing fraction and range.

    With several projects each row carries ``per_project`` stats for the projects that have the column.
    """
    if not 1 <= limit <= MAX_LIST_LIMIT:
        raise ExploreError(f"limit must be between 1 and {MAX_LIST_LIMIT}; got {limit}.")
    words = query.split()
    found: dict[str, dict[str, Any]] = {}
    for view in views:
        suffix = common_suffix(view.columns)
        for col, kind in view.columns.items():
            info = classify_column(col)
            name = col[: -len(suffix)] if suffix and col.endswith(suffix) and col != suffix else col
            if not all(query_matches(w, name, info.family) for w in words):
                continue
            entry = found.setdefault(
                name,
                {
                    "family": info.family,
                    "channel": info.channel,
                    "compartment": info.compartment,
                    "type": kind,
                    "in": {},
                },
            )
            entry["in"][view.label] = col
    names = list(found)
    shown = names[:limit]
    multi = len(views) > 1
    stats_by: dict[str, dict[str, list[Any]]] = {}
    for view in views:
        cols = [found[n]["in"][view.label] for n in shown if view.label in found[n]["in"]]
        stats_by[view.label] = _column_stats(view, cols) if cols else {}
    stat_names = ["missing_fraction", "min", "median", "max"]
    head = ["feature", "family", "channel", "compartment", "type", *(["per_project"] if multi else stat_names)]
    rows = []
    for name in shown:
        e = found[name]
        row: list[Any] = [name, e["family"], e["channel"], e["compartment"], e["type"]]
        if multi:
            row.append({label: stats_by[label][col] for label, col in e["in"].items()})
        else:
            ((label, col),) = e["in"].items()
            row += stats_by[label][col]
        rows.append(row)
    out: dict[str, Any] = {
        "total": len(names),
        "truncated": len(names) > len(shown),
        "families": dict(Counter(found[n]["family"] for n in names).most_common()),
        "columns": head,
        "rows": rows,
        "column_suffix": {v.label: common_suffix(v.columns) for v in views},
    }
    if multi:
        out["per_project_columns"] = stat_names
    return out


def _conditions(where: Iterable[ConditionArg]) -> tuple[Condition, ...]:
    return tuple(Condition(c.column, c.op, c.value) for c in where)


def _project_summary(view: ProjectView, target: Target) -> dict[str, Any]:
    """Objects, scenes, timepoints and data type of one project, from one query."""
    cols = view.columns
    scenes = "COUNT(DISTINCT scene_key)" if "scene_key" in cols else "1"
    tps = "COUNT(DISTINCT timepoint)" if "timepoint" in cols else "1"
    tracked = "COUNT(track_id)" if "track_id" in cols else "0"
    n, n_scenes, n_tp, n_tracked = view.execute(f"SELECT COUNT(*), {scenes}, {tps}, {tracked} FROM {MERGED}")[0]
    n_tp, n_scenes = int(n_tp or 0), int(n_scenes or 0)
    out: dict[str, Any] = {
        "label": target.label,
        "path": str(target.root),
        "features_file": view.features_file,
        "objects": int(n),
        "scenes": n_scenes,
        "timepoints": n_tp,
        "data_type": infer_data_type(n_tp, int(n_tracked or 0), n_scenes, well_column(view) is not None),
        "cache": view.cache_state,
    }
    if target.batch:
        out["batch"] = target.batch
    return out


def _qc_payload(findings: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Findings without their method/meaning text, and that text once per check."""
    checks: dict[str, dict[str, str]] = {}
    projects = []
    for project in findings:
        slim = []
        for f in project["findings"]:
            checks.setdefault(f["check"], {"method": f["method"], "meaning": f["meaning"]})
            if checks[f["check"]]["method"] != f["method"]:
                f = {**f, "method_here": f["method"]}
            slim.append({k: v for k, v in f.items() if k not in ("method", "meaning")})
        projects.append({**project, "findings": slim})
    return projects, checks


# ----------------------------------------------------------------------------- the mixin


class DataTools(ToolMixin):
    """Tools that read the merged feature table of one project or several."""

    TOOL_NAMES: ClassVar[tuple[str, ...]] = (
        "bfs_set_analysis_projects",
        "bfs_describe_features",
        "bfs_list_features",
        "bfs_query_features",
        "bfs_qc_checks",
        "bfs_compare_groups",
        "bfs_compare_projects",
    )
    #: Open project views, created on the first data-tool call.
    _explore_views: ViewCache | None = None

    # ------------------------------------------------------------------ plumbing
    def _view_cache(self) -> ViewCache:
        with _VIEWS_LOCK:
            if self._explore_views is None:
                self._explore_views = ViewCache(max_views=MAX_PROJECTS)
            return self._explore_views

    def _analysis_set_file(self) -> Path:
        return self.session.state_dir / ANALYSIS_SET_FILE

    def analysis_set(self) -> list[Target]:
        """The saved analysis set, in the order the user gave (empty when none is set)."""
        path = self._analysis_set_file()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"The analysis set {path} is unreadable ({exc}); call bfs_set_analysis_projects again."
            ) from exc
        return [Target(Path(p["path"]), str(p["label"]), dict(p.get("batch") or {})) for p in data.get("projects", [])]

    def _resolve_path(self, text: str) -> Path:
        path = Path(text).expanduser()
        return path if path.is_absolute() else self.project_root / path

    def resolve_targets(self, projects: Sequence[str] | None) -> list[Target]:
        """The projects a call covers: ``projects`` (labels or folders), else the analysis set, else this project."""
        saved = self.analysis_set()
        if not projects:
            return saved or [Target(self.project_root, self.project_root.name or "project")]
        by_path = {_norm(t.root): t for t in saved}
        targets: list[Target] = []
        for item in projects:
            text = str(item).strip()
            hit = next((t for t in saved if t.label == text), None) or next(
                (t for t in saved if t.label.casefold() == text.casefold()), None
            )
            if hit is None:
                path = self._resolve_path(text)
                if not path.is_dir():
                    known = ", ".join(t.label for t in saved) or "none set"
                    raise ValueError(f"{text!r} is neither a label of the analysis set ({known}) nor a project folder.")
                hit = by_path.get(_norm(path)) or Target(path, path.name or text)
            if all(_norm(t.root) != _norm(hit.root) for t in targets):
                targets.append(hit)
        if len(targets) > MAX_PROJECTS:
            raise ValueError(f"At most {MAX_PROJECTS} projects per call; got {len(targets)}.")
        labels = unique_labels([t.label for t in targets])
        return [Target(t.root, label, t.batch) for t, label in zip(targets, labels, strict=True)]

    def open_views(self, targets: Sequence[Target]) -> list[ProjectView]:
        """One open view per target (building its cache on first use)."""
        require_analytics()
        cache = self._view_cache()
        views = []
        for t in targets:
            try:
                views.append(cache.get(t.root, label=t.label))
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"{t.label} ({t.root}): {exc}") from exc
        return views

    def _views(self, projects: Sequence[str] | None) -> tuple[list[Target], list[ProjectView]]:
        targets = self.resolve_targets(projects)
        return targets, self.open_views(targets)

    def _reply(self, payload: dict[str, Any], targets: Sequence[Target]) -> CallToolResult:
        return content_result(fit_result({"ok": True, **payload}, result_limit(len(targets))))

    # ------------------------------------------------------------------ tools
    @structured_content_errors
    def bfs_set_analysis_projects(self, projects: tuple[AnalysisProject, ...]) -> CallToolResult:
        """Set the projects an analysis covers (this project only if it belongs), each with a short label and the batch facts the user gave (microscope, date, laser power, plate). Data tools given no projects use this set and accept its labels. Returns objects, scenes, timepoints and data type per project; a first open writes a parquet cache to its .data_viewer/cache/ (seconds to a minute). An empty list clears it."""
        path = self._analysis_set_file()
        if not projects:
            with _SET_LOCK:
                path.unlink(missing_ok=True)
            note = f"Analysis set cleared; data tools now read {self.project_root}."
            return content_result({"ok": True, "projects": [], "note": note})
        if len(projects) > MAX_PROJECTS:
            raise ValueError(f"At most {MAX_PROJECTS} projects in an analysis set; got {len(projects)}.")
        targets: list[Target] = []
        errors: list[str] = []
        for p in projects:
            root = self._resolve_path(p.path)
            label = (p.label or root.name).strip()
            if not root.is_dir():
                errors.append(f"{p.path}: not a folder.")
            if not label or len(label) > _MAX_LABEL or "\n" in label:
                errors.append(f"{p.path}: label must be 1-{_MAX_LABEL} characters on one line.")
            if len(p.batch) > _MAX_BATCH_FACTS or any(
                len(k) > _MAX_LABEL or len(v) > _MAX_FACT_CHARS for k, v in p.batch.items()
            ):
                errors.append(
                    f"{label}: at most {_MAX_BATCH_FACTS} batch facts, names up to {_MAX_LABEL} and values up to "
                    f"{_MAX_FACT_CHARS} characters."
                )
            if any(_norm(t.root) == _norm(root) for t in targets):
                errors.append(f"{p.path}: listed twice.")
            if any(t.label.casefold() == label.casefold() for t in targets):
                errors.append(f"{label}: label used twice; give each project its own.")
            targets.append(Target(root, label, {k.strip(): v.strip() for k, v in p.batch.items()}))
        if errors:
            raise ValueError("Nothing saved. " + " ".join(errors))
        summaries = []
        for target in targets:
            try:
                (view,) = self.open_views([target])
            except (OSError, ExploreError) as exc:
                errors.append(str(exc))
                continue
            summaries.append(_project_summary(view, target))
        if errors:
            raise ValueError("Nothing saved. " + " ".join(errors))
        saved = {
            "version": 1,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "projects": [{"path": str(t.root), "label": t.label, "batch": t.batch} for t in targets],
        }
        with _SET_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        return self._reply({"projects": summaries, "saved": str(path)}, targets)

    @structured_content_errors
    def bfs_describe_features(self, projects: Projects = ()) -> CallToolResult:
        """Summarize each project's tables: data type, objects, objects per scene/well, timepoints, tracks, classifier runs with class counts, feature families with channels and compartments, and missing values grouped by pattern (columns empty on the same rows). Names drop the repeated preprocessing suffix (column_suffix); tools accept either form. Barcode, date and instrument are parsed from scene names. Call this first."""
        targets, views = self._views(projects)
        brief = describe(views).to_dict()
        for target, view, project in zip(targets, views, brief["projects"], strict=True):
            cache = Path(project["cache"]["path"])
            try:
                shown = cache.relative_to(view.project_root).as_posix()
            except ValueError:
                shown = cache.name
            project["cache"] = {"state": project["cache"]["state"], "file": shown, "open_s": project["cache"]["open_s"]}
            if target.batch:
                project["batch"] = target.batch
        return self._reply(brief, targets)

    @structured_content_errors
    def bfs_list_features(
        self,
        query: str = "",
        projects: Projects = (),
        limit: int = 40,
    ) -> CallToolResult:
        """Find feature columns whose name or family matches every word of query (e.g. 'volume nuclei', 'texture C1'), with type, missing fraction and min/median/max per project. At most limit (200); total counts every match."""
        targets, views = self._views(projects)
        return self._reply(list_features(views, query=query, limit=limit), targets)

    @structured_content_errors
    def bfs_query_features(
        self,
        measures: Measures = (),
        rows: tuple[str, ...] = (),
        group_by: tuple[str, ...] = (),
        bins: tuple[BinArg, ...] = (),
        where: tuple[ConditionArg, ...] = (),
        per: Literal["object", "replicate"] = "object",
        order_by: str = "",
        descending: bool = True,
        limit: int = 50,
        sample: int = 0,
        projects: Projects = (),
        save_csv: bool = False,
    ) -> CallToolResult:
        """Read-only query of the merged table: features, tracks, predicted_class/confidence (other classifier runs as class__<run>), and project across several. Aggregate measures by group_by (project, scene_key, timepoint, track_id, predicted_class, Metadata_*) and bins, or list rows (columns; sample > 0 = seeded sample). per='replicate' takes medians per well/scene first. At most limit rows (200); groups_total and objects_excluded_missing say what was left out; save_csv writes all rows. Quote numbers as returned."""
        targets, views = self._views(projects)
        query = StructuredQuery(
            measures=tuple(parse_measure(m) for m in measures),
            rows=tuple(rows),
            # Across several projects the engine always groups by project first.
            group_by=tuple(g for g in group_by if len(views) == 1 or g != PROJECT),
            bins=tuple(Bin(b.column, b.bins, b.mode) for b in bins),
            where=_conditions(where),
            per=per,
            order_by=order_by or None,
            descending=descending,
            limit=limit,
            sample=sample or None,
        )
        csv_path = None
        if save_csv:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            csv_path = self.session.state_dir / QUERIES_DIRNAME / f"query_{stamp}_{uuid.uuid4().hex[:6]}.csv"
        return self._reply(run_query(views, query, csv_path=csv_path).to_dict(), targets)

    @structured_content_errors
    def bfs_qc_checks(self, projects: Projects = ()) -> CallToolResult:
        """Quality checks per project, reported, never applied: missing measurements, empty or constant features, robust-outlier scenes by object count or median nuclear size (|z| >= 3.5), debris and oversized objects (<0.1x, >3x median size), classifier coverage and confidence, tracks and divisions in timelapses. Each finding has numbers and a where for later tools; checks explains each."""
        targets, views = self._views(projects)
        found, checks = _qc_payload([qc_checks(view).to_dict() for view in views])
        return self._reply({"projects": found, "checks": checks}, targets)

    @structured_content_errors
    def bfs_compare_groups(
        self,
        feature: str,
        group_by: str,
        groups: tuple[str, ...] = (),
        reference: str = "",
        replicate: str = "auto",
        where: tuple[ConditionArg, ...] = (),
        projects: Projects = (),
    ) -> CallToolResult:
        """Compare a feature between groups on replicates: median per well or scene first (one scene: tracks, warned), then each group vs reference: difference with CI, ratio, Hedges g, Mann-Whitney or paired Wilcoxon p, BH-adjusted. Objects are never replicates. Warns on fewer than 3 replicates, classifier-derived groups (circularity) and a batch variable matching the groups. Quote these numbers; do not compute ratios yourself."""
        targets, views = self._views(projects)
        request = GroupComparisonRequest(
            feature=feature,
            group_by=group_by,
            groups=tuple(groups) or None,
            reference=reference or None,
            replicate=replicate,
            where=_conditions(where),
        )
        return self._reply(compare_groups(views, request).to_dict(), targets)

    @structured_content_errors
    def bfs_compare_projects(
        self,
        projects: Projects = (),
        reference: str = "",
        features: tuple[str, ...] = (),
        top: int = 10,
    ) -> CallToolResult:
        """Run before calling a difference between projects a batch effect. processing: the settings that differ between the snapshots behind each features table, grouped by what they change, plus facts from raw file names. feature_shifts: per feature, each project's median of well/scene medians, ratio and Hedges g vs reference (default: first project), largest first, and per family. No p-values: projects are not replicates, and processing differences confound any shift."""
        targets, views = self._views(projects)
        if len(views) < 2:
            raise ValueError(
                "Comparing projects needs two or more: pass projects=[...] or set them with bfs_set_analysis_projects."
            )
        refs = []
        for view in views:
            glob = view.sources.features_glob
            table = Path(glob) if "*" not in glob else None
            refs.append(ProvenanceRef(root=view.project_root, label=view.label, features_path=table))
        result: dict[str, Any] = {
            "projects": [v.label for v in views],
            "processing": provenance_summary(diff_projects(refs)),
        }
        batch = {t.label: t.batch for t in targets if t.batch}
        if batch:
            result["batch_facts_from_user"] = batch
        result["feature_shifts"] = feature_shifts(views, reference=reference or None, features=features, top=top)
        return self._reply(result, targets)


__all__ = [
    "MAX_PROJECTS",
    "AnalysisProject",
    "BinArg",
    "ConditionArg",
    "DataTools",
    "Target",
    "feature_shifts",
    "fit_result",
    "hedges_g",
    "list_features",
    "parse_measure",
    "provenance_summary",
    "query_matches",
    "replicate_medians",
    "require_analytics",
    "result_limit",
    "table_chain",
    "unique_labels",
]
