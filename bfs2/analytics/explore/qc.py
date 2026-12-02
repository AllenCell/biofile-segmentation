"""Standard quality checks on one project's merged table, reported as findings, never applied.

Every :class:`QCFinding` gives the numbers, how they were computed (``method``), what they can
mean, and ``where`` conditions in the structured-query format (``{"column", "op", "value"}``)
that a later query or comparison can pass to exclude or select the flagged objects. Nothing
is excluded here: the caller states any exclusion it makes.

Checks: completeness (objects missing measurements, the scenes most affected), empty and
constant feature columns, scenes whose object count or median object size is a robust
outlier, debris-sized and oversized objects, classifier coverage and confidence, and, for
tracked timelapses, track lengths, short tracks and divisions.

Robust z is ``(x - median) / (1.4826 * MAD)``; when the MAD is 0 the mean absolute deviation
times 1.2533 is used instead (said in ``method``). ``|z| >= 3.5`` is an outlier, ``3.0 <= |z|
< 3.5`` is reported as borderline.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched
from typing import Any, Literal

from .describe import NONE_LABEL, measurement_columns, missing_counts
from .views import MERGED, ProjectView, classify_column, common_suffix, quote_ident, round_sig

__all__ = [
    "QCFinding",
    "QCFindings",
    "qc_checks",
    "robust_z",
    "size_column",
]

Severity = Literal["info", "warning", "outlier"]

OUTLIER_Z = 3.5
BORDERLINE_Z = 3.0
DEBRIS_FACTOR = 0.1
OVERSIZE_FACTOR = 3.0
LOW_CONFIDENCE = 0.6
SHORT_TRACK_FRAMES = 3
MIN_SCENES_FOR_Z = 5
_MAD_SCALE = 1.4826
_MEANAD_SCALE = 1.2533
_MAX_LISTED = 10
_COLUMNS_PER_SELECT = 250


def _r(value: Any) -> Any:
    return round_sig(value)


@dataclass(frozen=True)
class QCFinding:
    """One check's result: severity, a one-line summary, numbers, method, meaning, ``where``."""

    check: str
    severity: Severity
    summary: str
    numbers: dict[str, Any]
    method: str
    meaning: str
    where: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "check": self.check,
            "severity": self.severity,
            "summary": self.summary,
            "numbers": self.numbers,
            "method": self.method,
            "meaning": self.meaning,
        }
        if self.where:
            out["where"] = list(self.where)
        return out


@dataclass(frozen=True)
class QCFindings:
    """All findings for one project, worst first, plus the checks that ran."""

    project: str
    findings: tuple[QCFinding, ...]
    checks_run: tuple[str, ...]
    size_column: str | None
    seconds: float
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "findings": [f.to_dict() for f in self.findings],
            "checks_run": list(self.checks_run),
            "size_column": self.size_column,
            "seconds": _r(self.seconds),
            "notes": list(self.notes),
        }


def robust_z(values: Sequence[float]) -> tuple[list[float], float, float, str]:
    """Robust z of each value; returns ``(z, median, scale, method)``.

    ``scale`` is ``1.4826 * MAD``, or ``1.2533 * mean absolute deviation`` when the MAD is 0;
    with no spread at all every z is 0.
    """
    if not values:
        return [], 0.0, 0.0, "no values"
    med = float(statistics.median(values))
    deviations = [abs(v - med) for v in values]
    scale = _MAD_SCALE * float(statistics.median(deviations))
    method = "robust z = (x - median) / (1.4826 * MAD)"
    if scale == 0:
        scale = _MEANAD_SCALE * float(statistics.fmean(deviations))
        method = "robust z = (x - median) / (1.2533 * mean absolute deviation), because the MAD is 0"
    if scale == 0:
        return [0.0] * len(values), med, 0.0, "every value is equal; nothing can be an outlier"
    return [(v - med) / scale for v in values], med, scale, method


def size_column(view: ProjectView) -> str | None:
    """The object-size column: GPU volume (3D) or area (2D), nuclei first, then CellProfiler's."""
    cols = list(view.columns)
    for marker in ("gpu_volume_um3", "gpu_area_um2", "cp_Volume_", "cp_Area_"):
        hits = [c for c in cols if c.startswith(marker) and view.is_numeric(c)]
        if hits:
            nuclei = [c for c in hits if classify_column(c).compartment == "nuclei"]
            return (nuclei or hits)[0]
    return None


def _strip(column: str, suffix: str) -> str:
    return column[: -len(suffix)] if suffix and column.endswith(suffix) and column != suffix else column


def _scene_outliers(check: str, label: str, per_scene: dict[str, float], unit: str, meaning: str) -> QCFinding:
    scenes = sorted(per_scene)
    if len(scenes) < MIN_SCENES_FOR_Z:
        return QCFinding(
            check,
            "info",
            f"Only {len(scenes)} scene(s); at least {MIN_SCENES_FOR_Z} are needed to score {label} outliers.",
            {"scenes": len(scenes)},
            "not scored",
            meaning,
        )
    z, med, scale, method = robust_z([per_scene[s] for s in scenes])
    scored = sorted(zip(scenes, z, strict=True), key=lambda p: -abs(p[1]))
    outliers = [(s, zz) for s, zz in scored if abs(zz) >= OUTLIER_Z]
    borderline = [(s, zz) for s, zz in scored if BORDERLINE_Z <= abs(zz) < OUTLIER_Z]

    def listed(pairs: list[tuple[str, float]]) -> list[dict[str, Any]]:
        return [{"scene": s, unit: _r(float(per_scene[s])), "z": _r(zz)} for s, zz in pairs[:_MAX_LISTED]]

    numbers: dict[str, Any] = {
        "scenes": len(scenes),
        "median": _r(med),
        "scale": _r(scale),
        "outliers": listed(outliers),
        "borderline": listed(borderline),
        "most_extreme": listed(scored[:3]),
    }

    def names(pairs: list[tuple[str, float]]) -> str:
        return ", ".join(f"{s} ({_r(float(per_scene[s]))}, z {_r(zz)})" for s, zz in pairs[:5])

    if outliers:
        summary = f"{len(outliers)} of {len(scenes)} scenes have an outlying {label}: {names(outliers)}."
        if borderline:
            summary += f" Borderline: {names(borderline)}."
        severity: Severity = "outlier"
    elif borderline:
        summary = f"No scene's {label} reaches |z| {OUTLIER_Z}; borderline: {names(borderline)}."
        severity = "warning"
    else:
        summary = f"No scene's {label} is an outlier (largest |z| {_r(abs(scored[0][1]))})."
        severity = "info"
    flagged = [s for s, _ in outliers + borderline]
    where = ({"column": "scene_key", "op": "not_in", "value": flagged},) if flagged else ()
    return QCFinding(
        check,
        severity,
        summary,
        numbers,
        f"{method}; outlier at |z| >= {OUTLIER_Z}, borderline at >= {BORDERLINE_Z}",
        meaning,
        where,
    )


def _completeness(view: ProjectView, measures: list[str], n_rows: int, suffix: str) -> QCFinding:
    # Tracking statistics are sparse by design (a parent number only on daughters, a final age only
    # at a track's end), so they would mark every object of a tracked project incomplete.
    measures = [c for c in measures if classify_column(c).family != "tracking"]
    counts = missing_counts(view, measures)
    # An all-NULL column (a measurement switched off) would mark every object incomplete and make the
    # suggested not_null select nothing; empty_or_constant_features reports those columns instead.
    empty = sum(1 for c in measures if counts[c] == n_rows)
    with_missing = [c for c in measures if 0 < counts[c] < n_rows]
    checked = len(measures) - empty
    method = "objects with a NULL in any numeric measurement column (ids, classifier output, metadata, sparse "
    method += "tracking statistics and all-empty columns excluded), overall and per compartment"
    meaning = (
        "Objects missing a measurement drop out of every statistic on that column, so counts differ by column. "
        "A compartment missing for many objects usually means it was not segmented or measured for them; "
        "describe lists the missing-value patterns."
    )
    if not with_missing:
        return QCFinding(
            "completeness",
            "info",
            f"Every object has every one of the {checked} non-empty measurements ({empty} empty column(s) left out)."
            if empty
            else f"Every object has every one of the {checked} measurements.",
            {"objects": n_rows, "measurement_columns": len(measures), "columns_empty": empty},
            method,
            meaning,
        )
    by_compartment: dict[str, list[str]] = {}
    for c in with_missing:
        by_compartment.setdefault(classify_column(c).compartment or "other", []).append(c)
    any_missing = " OR ".join(view.missing_expr(c) for c in with_missing)
    per_comp = ", ".join(
        f"SUM(CAST({' OR '.join(view.missing_expr(c) for c in cols)} AS INTEGER))" for cols in by_compartment.values()
    )
    rows = view.execute(
        f"SELECT scene_key, COUNT(*), SUM(CAST({any_missing} AS INTEGER)), {per_comp} FROM {MERGED} GROUP BY 1",
    )
    incomplete = sum(int(r[2] or 0) for r in rows)
    comp_counts = {comp: sum(int(r[3 + i] or 0) for r in rows) for i, comp in enumerate(by_compartment)}
    worst = sorted(((str(r[0]), int(r[2] or 0) / int(r[1])) for r in rows if r[2]), key=lambda p: -p[1])
    # Present on at least one object (empty columns were left out), so its not_null keeps some.
    most = max(with_missing, key=lambda c: counts[c])
    comp_text = ", ".join(
        f"{comp} {100 * n / n_rows:.2f}%" for comp, n in sorted(comp_counts.items(), key=lambda kv: -kv[1])
    )
    return QCFinding(
        "completeness",
        "warning",
        f"{incomplete} of {n_rows} objects ({100 * incomplete / n_rows:.2f}%) miss at least one of "
        f"{checked} measurements; by compartment: {comp_text}.",
        {
            "objects": n_rows,
            "objects_incomplete": incomplete,
            "fraction": _r(incomplete / n_rows),
            "by_compartment": {
                comp: {"objects_missing": n, "fraction": _r(n / n_rows), "columns": len(by_compartment[comp])}
                for comp, n in comp_counts.items()
            },
            "measurement_columns": len(measures),
            "columns_with_missing": len(with_missing),
            "columns_empty": empty,
            "scenes_most_affected": [{"scene": s, "fraction": _r(f)} for s, f in worst[:3]],
        },
        method,
        meaning,
        ({"column": _strip(most, suffix), "op": "not_null"},),
    )


def _empty_and_constant(view: ProjectView, measures: list[str], n_rows: int, suffix: str) -> QCFinding:
    counts = missing_counts(view, measures)
    empty = [c for c in measures if counts[c] == n_rows]
    present = [c for c in measures if counts[c] < n_rows]
    constant: list[str] = []
    for chunk in batched(present, _COLUMNS_PER_SELECT, strict=False):
        exprs = ", ".join(f"MIN({quote_ident(c)}), MAX({quote_ident(c)})" for c in chunk)
        row = view.execute(f"SELECT {exprs} FROM {MERGED}")[0]
        constant.extend(c for i, c in enumerate(chunk) if row[2 * i] == row[2 * i + 1])
    n_bad = len(empty) + len(constant)
    return QCFinding(
        "empty_or_constant_features",
        "warning" if n_bad else "info",
        f"{len(empty)} measurement columns are empty and {len(constant)} hold a single value."
        if n_bad
        else f"No empty or constant columns among {len(measures)} measurements.",
        {
            "empty": len(empty),
            "empty_examples": [_strip(c, suffix) for c in empty[:_MAX_LISTED]],
            "constant": len(constant),
            "constant_examples": [_strip(c, suffix) for c in constant[:_MAX_LISTED]],
        },
        "per column: every value NULL (empty), or MIN = MAX over the non-NULL values (constant)",
        "Such columns carry no information; leave them out of comparisons, embeddings and batch QC. "
        "An empty column usually means a measurement was switched off or failed for this project.",
    )


def _size_checks(view: ProjectView, size_col: str, suffix: str, scene_meaning: str) -> list[QCFinding]:
    q = quote_ident(size_col)
    stem = _strip(size_col, suffix)
    rows = view.execute(f"SELECT scene_key, MEDIAN({q}) FROM {MERGED} WHERE {q} IS NOT NULL GROUP BY 1")
    per_scene = {str(r[0]): float(r[1]) for r in rows if r[1] is not None}
    findings = [_scene_outliers("scene_median_size", f"median {stem}", per_scene, "median", scene_meaning)]
    med_row = view.execute(f"SELECT MEDIAN({q}), COUNT({q}) FROM {MERGED}")[0]
    if med_row[0] is None or not med_row[1]:
        return findings
    med, n = float(med_row[0]), int(med_row[1])
    lo, hi = DEBRIS_FACTOR * med, OVERSIZE_FACTOR * med
    small, large = view.execute(
        f"SELECT COUNT(*) FILTER (WHERE {q} < ?), COUNT(*) FILTER (WHERE {q} > ?) FROM {MERGED}", [lo, hi]
    )[0]
    small, large = int(small), int(large)
    frac_small, frac_large = small / n, large / n
    severity: Severity = "warning" if max(frac_small, frac_large) >= 0.01 else "info"
    findings.append(
        QCFinding(
            "debris_and_oversize",
            severity,
            f"{small} objects ({100 * frac_small:.2f}%) are below {DEBRIS_FACTOR:g}x and {large} "
            f"({100 * frac_large:.2f}%) above {OVERSIZE_FACTOR:g}x the median {stem} ({_r(med)}).",
            {
                "size_column": stem,
                "median": _r(med),
                "below": _r(lo),
                "above": _r(hi),
                "n_small": small,
                "fraction_small": _r(frac_small),
                "n_large": large,
                "fraction_large": _r(frac_large),
            },
            f"objects with {stem} < {DEBRIS_FACTOR:g} x or > {OVERSIZE_FACTOR:g} x the project median",
            "Very small objects are often debris or segmentation fragments; very large ones are often merged "
            "nuclei or clumps. Both shift per-scene means; look at a few before excluding them.",
            # The exact thresholds the counts used: a rounded one would move the objects between them.
            (
                {"column": stem, "op": ">=", "value": lo},
                {"column": stem, "op": "<=", "value": hi},
            ),
        )
    )
    return findings


def _classifier_check(view: ProjectView, n_rows: int) -> QCFinding | None:
    if not view.classifier_runs:
        return None
    runs = []
    low_where: tuple[dict[str, Any], ...] = ()
    worst: Severity = "info"
    for run in view.classifier_runs:
        cls = quote_ident(run.class_column)
        unlabelled = int(view.execute(f"SELECT COUNT(*) - COUNT({cls}) FROM {MERGED}")[0][0])
        entry: dict[str, Any] = {"run": run.name, "primary": run.primary, "unlabelled": unlabelled}
        if run.confidence_column is not None:
            conf = quote_ident(run.confidence_column)
            med, low, n_conf = view.execute(
                f"SELECT MEDIAN({conf}), COUNT(*) FILTER (WHERE {conf} < ?), COUNT({conf}) FROM {MERGED}",
                [LOW_CONFIDENCE],
            )[0]
            entry["median_confidence"] = _r(float(med)) if med is not None else None
            entry["low_confidence"] = int(low)
            entry["fraction_low_confidence"] = _r(int(low) / int(n_conf)) if n_conf else None
            if run.primary and n_conf and int(low) / int(n_conf) >= 0.2:
                worst = "warning"
            if run.primary:
                low_where = ({"column": run.confidence_column, "op": ">=", "value": LOW_CONFIDENCE},)
        if unlabelled and run.primary:
            worst = "warning"
        runs.append(entry)
    primary = next((r for r in runs if r["primary"]), runs[0])
    summary = (
        f"{len(runs)} classifier run(s); the primary leaves {primary['unlabelled']} of {n_rows} objects unlabelled"
    )
    if primary.get("fraction_low_confidence") is not None:
        summary += f" and {primary['low_confidence']} below confidence {LOW_CONFIDENCE:g}"
    return QCFinding(
        "classifier_coverage",
        worst,
        summary + ".",
        {"runs": runs},
        f"per run: objects with no class ({NONE_LABEL}); primary run: median confidence and the fraction "
        f"below {LOW_CONFIDENCE:g}",
        "Unlabelled objects usually had no features the classifier needs (see completeness). Low-confidence "
        "calls are where classes overlap; a class comparison that keeps them mixes classes. Runs that disagree "
        "on counts were trained differently; say which run a result uses.",
        low_where,
    )


def _track_check(view: ProjectView) -> QCFinding | None:
    if "track_id" not in view.columns:
        return None
    tracks = view.execute(
        f"""
        WITH t AS (
            SELECT scene_key, track_id, COUNT(DISTINCT timepoint) AS frames,
                   MIN(timepoint) AS first_tp, MAX(timepoint) AS last_tp
            FROM {MERGED} WHERE track_id IS NOT NULL GROUP BY 1, 2
        ), s AS (
            SELECT scene_key, MIN(timepoint) AS movie_first, MAX(timepoint) AS movie_last FROM {MERGED} GROUP BY 1
        )
        SELECT COUNT(*), AVG(frames), MEDIAN(frames), QUANTILE_CONT(frames, 0.1), QUANTILE_CONT(frames, 0.9),
               COUNT(*) FILTER (WHERE frames < ?), COUNT(*) FILTER (WHERE first_tp = movie_first AND last_tp = movie_last)
        FROM t JOIN s USING (scene_key)
        """,
        [SHORT_TRACK_FRAMES],
    )[0]
    n_tracks = int(tracks[0] or 0)
    if n_tracks == 0:
        return None
    divisions = 0
    if "parent_id" in view.columns:
        divisions = int(
            view.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT scene_key, parent_id FROM {MERGED}
                    WHERE parent_id IS NOT NULL AND track_id IS NOT NULL AND parent_id <> track_id
                    GROUP BY 1, 2 HAVING COUNT(DISTINCT track_id) >= 2
                )
                """
            )[0][0]
        )
    short, full = int(tracks[5]), int(tracks[6])
    frac_short = short / n_tracks
    return QCFinding(
        "tracks",
        "warning" if frac_short >= 0.25 else "info",
        f"{n_tracks} tracks, mean {_r(float(tracks[1]))} frames (median {_r(float(tracks[2]))}); "
        f"{short} ({100 * frac_short:.1f}%) are shorter than {SHORT_TRACK_FRAMES} frames, "
        f"{full} ({100 * full / n_tracks:.1f}%) span the whole movie; {divisions} divisions.",
        {
            "tracks": n_tracks,
            "mean_frames": _r(float(tracks[1])),
            "median_frames": _r(float(tracks[2])),
            "p10_frames": _r(float(tracks[3])),
            "p90_frames": _r(float(tracks[4])),
            "short_tracks": short,
            "fraction_short": _r(frac_short),
            "full_movie_tracks": full,
            "fraction_full_movie": _r(full / n_tracks),
            "divisions": divisions,
        },
        f"frames = distinct timepoints per (scene, track); short < {SHORT_TRACK_FRAMES} frames; full movie = "
        "present at the first and the last timepoint of its scene; a division is a parent track with two or more daughter tracks",
        "Many short tracks mean tracking breaks (fragmentation, objects leaving the field, segmentation flicker); "
        "track-level statistics then over-count objects. Lineage QC (analytics.lineage_qc) checks divisions in "
        "depth.",
    )


_SEVERITY_RANK = {"outlier": 0, "warning": 1, "info": 2}


def qc_checks(view: ProjectView, *, size_col: str | None = None) -> QCFindings:
    """Run every applicable check on one project (see the module docstring).

    Args:
        view: The project's view.
        size_col: Object-size column; ``None`` picks :func:`size_column` (GPU volume, else area).
    """
    t0 = time.perf_counter()
    n_rows = int(view.execute(f"SELECT COUNT(*) FROM {MERGED}")[0][0])
    suffix = common_suffix(view.columns)
    measures = measurement_columns(view)
    findings: list[QCFinding] = []
    notes: list[str] = []
    if n_rows == 0:
        return QCFindings(view.label, (), (), None, time.perf_counter() - t0, ("The table has no rows.",))
    findings.append(_completeness(view, measures, n_rows, suffix))
    findings.append(_empty_and_constant(view, measures, n_rows, suffix))
    rows = view.execute(f"SELECT scene_key, COUNT(*) FROM {MERGED} GROUP BY 1")
    findings.append(
        _scene_outliers(
            "scene_object_count",
            "object count",
            {str(r[0]): float(r[1]) for r in rows},
            "objects",
            "A scene with far more objects may be a different density, a clump or a segmentation failure that "
            "split nuclei; far fewer may be out of focus, at a well edge, or partly empty. Per-scene means and "
            "class fractions from such scenes are less comparable.",
        )
    )
    chosen = size_col or size_column(view)
    if chosen is None:
        notes.append("No size column (gpu_volume_um3 / gpu_area_um2 / cp_Volume / cp_Area) found; size checks skipped.")
    else:
        findings.extend(
            _size_checks(
                view,
                chosen,
                suffix,
                "A scene whose typical object is much larger or smaller than the others usually differs in "
                "segmentation, focus or cell state; check it before pooling.",
            )
        )
    for extra in (_classifier_check(view, n_rows), _track_check(view)):
        if extra is not None:
            findings.append(extra)
    findings.sort(key=lambda f: _SEVERITY_RANK[f.severity])
    return QCFindings(
        project=view.label,
        findings=tuple(findings),
        checks_run=tuple(f.check for f in findings),
        size_column=chosen,
        seconds=time.perf_counter() - t0,
        notes=tuple(notes),
    )
