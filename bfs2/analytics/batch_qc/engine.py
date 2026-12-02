"""One call from a pooled cell table to a graded, explained batch-QC report.

:func:`run_batch_qc` composes the batch-QC modules in the order the evidence
needs them:

1. select the measurement columns (:func:`~.metrics.select_qc_features`) and
   check data completeness on every measured column;
2. cell-level effect sizes on a seeded per-batch sample, unit-level omega2,
   channels whose acquisition setting differs between batches;
3. the design -- bridge units, confounding, controls -- and the bridge
   residual of each feature group;
4. multivariate mixing per group (PCA batch R2, iLISI, classifier skill);
5. segmentation drift; grades, attribution and the overall verdict under the
   rubric;
6. candidate corrections applied to the QC sample and measured again
   (:func:`~.recommend.evaluate_corrections`), then the recommendations.

Nothing is written and nothing is corrected: the report says what to do and
what each correction did on the sample. Applying one is a separate, explicit
step (:func:`~.corrections.correct` and
:func:`~.corrections.write_corrected_table`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from bfs2.analytics.batch_qc.design import bridge_residuals, detect_design
from bfs2.analytics.batch_qc.metrics import (
    batch_labels,
    channels_with_differing_settings,
    completeness,
    feature_groups,
    group_name,
    numeric_batch_covariates,
    ordered_batches,
    segmentation_drift,
    select_qc_features,
    summarize_groups,
    unit_stats,
    univariate_stats,
)
from bfs2.analytics.batch_qc.mixing import mixing_metrics
from bfs2.analytics.batch_qc.recommend import (
    BIOLOGY_TOLERANCE,
    MIXING_TOLERANCE,
    WORSENED_EPS2_DELTA,
    CorrectionEvaluation,
    correction_candidates,
    evaluate_corrections,
    protected_covariates,
    recommend,
)
from bfs2.analytics.batch_qc.severity import assess_groups, overall_verdict
from bfs2.analytics.batch_qc.types import BatchQCReport, SeverityRubric, UnitStat, _jsonable
from bfs2.classification.batch_normalization import MIN_ROWS_FOR_BATCH_STATS
from bfs2.types.protocols import ProgressCallbackType

logger = logging.getLogger(__name__)

_STAGE = "batch_qc"
_N_STEPS = 8


def _text(value: Any) -> str:
    """A setting as text that keeps distinct numbers distinct (``%g`` printed 20251118.0 and 20251119.0 alike)."""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return str(int(number)) if number.is_integer() and abs(number) < 1e16 else str(value)
    return str(value)


def batch_metadata(
    frame: pd.DataFrame,
    batch_column: str,
    columns: Sequence[str] | None = None,
) -> dict[str, dict[str, str | None]]:
    """Batch-level metadata: ``{column: {batch: value}}``.

    Keeps the ``Metadata_*`` columns (or ``columns``) that hold one value per
    batch -- chain, black reference, laser power, instrument -- as text
    (whole numbers without ``.0``, other numbers in their shortest exact
    form); a batch with no value maps to None. Columns that
    vary inside a batch (well, stage position) are per-unit, not per-batch,
    and are left out, as are provenance columns (``Metadata__source_*``).
    """
    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    masks = {b: labels == b for b in batches}
    if columns is None:
        columns = [c for c in frame.columns if str(c).startswith("Metadata_") and not str(c).startswith("Metadata__")]
    found: dict[str, dict[str, str | None]] = {}
    for column in columns:
        if column == batch_column or column not in frame.columns:
            continue
        values = frame[column].to_numpy(dtype=object)
        missing = pd.isna(values)
        per_batch: dict[str, str | None] = {}
        for batch in batches:
            present = {_text(v) for v in values[masks[batch] & ~missing]}
            if len(present) > 1:
                break
            per_batch[batch] = present.pop() if present else None
        else:
            if any(v is not None for v in per_batch.values()):
                found[str(column)] = per_batch
    return found


def _volume_column(columns: Sequence[str]) -> str | None:
    return next((c for c in columns if group_name(c) == "morphology" and "volume" in c.lower()), None)


def run_batch_qc(
    frame: pd.DataFrame,
    *,
    batch_column: str,
    feature_columns: Sequence[str] | None = None,
    unit_column: str | None = "scene_key",
    bridge_columns: Sequence[str] = ("Metadata_Well",),
    biology_columns: Sequence[str] = ("predicted_class",),
    control: tuple[str, str] | None = None,
    rubric: SeverityRubric | None = None,
    max_cells_per_batch: int = 3000,
    mixing_cells_per_batch: int = 1500,
    volume_column: str | None = None,
    evaluate: bool = True,
    projects: Sequence[str] = (),
    batch_map: str | None = None,
    feature_families: Sequence[str] = (),
    predictions_name: str = "",
    seed: int = 0,
    progress_callback: ProgressCallbackType = None,
) -> BatchQCReport:
    """Measure, grade, attribute and explain the batch effects in ``frame``.

    Args:
        frame: Cells from two or more batches, one row per object.
        batch_column: Column naming each row's batch (``dataset_id``,
            ``Metadata_Plate``, ...). Rows without a value are left out.
        feature_columns: Columns to assess; default every column. Identifier,
            position, metadata and non-numeric columns are dropped with the
            reason in ``report.dropped_features``.
        unit_column: Unit nested in batch (scene or well) for unit-level
            omega2 and segmentation drift; None or absent skips both.
        bridge_columns: Columns identifying the same physical sample across
            batches (``Metadata_Well``); see :func:`~.design.find_bridge_units`.
        biology_columns: Columns whose confounding with batch is checked
            (``predicted_class``, a treatment column).
        control: ``(column, label)`` of control rows, used for bridge units and
            control-based corrections.
        rubric: Cut-offs for grades; default :class:`SeverityRubric`.
        max_cells_per_batch: Cell-level sample per batch (seeded).
        mixing_cells_per_batch: Sample per batch for the multivariate metrics.
        volume_column: Object-volume column for segmentation drift; default the
            first selected morphology column whose name contains ``volume``.
        evaluate: Apply candidate corrections to the QC sample and measure
            them (a few seconds per candidate); False recommends by symptom.
        projects: Project roots, only to fill the CLI commands of the
            recommendations.
        batch_map / feature_families / predictions_name: How the projects
            were read (the ``project,batch`` CSV that defined ``batch_column``,
            the feature families, the classifier run), only to fill the CLI
            commands so they read the same table.
        seed: Seed of every sample and model, so a report is reproducible.
        progress_callback: ``(stage, current, total, message)`` per step.

    Returns:
        A :class:`BatchQCReport`. ``report.params`` records every argument plus
        ``batch_metadata`` (per-batch ``Metadata_*`` values),
        ``sensitive_channels`` and ``batches_left_out`` (``{batch: cells}`` of
        the batches under ``MIN_ROWS_FOR_BATCH_STATS`` cells, left out of every
        number when two others remain); ``report.corrections`` is empty (nothing was
        applied); the evaluated candidates sit in the evidence of the
        ``correct:<group>`` recommendations.

    Raises:
        KeyError: ``batch_column`` is not in the table.
        ValueError: fewer than two batches, or no usable measurement column.
    """
    started = time.perf_counter()
    rubric = rubric or SeverityRubric()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    def step(index: int, message: str) -> float:
        if progress_callback is not None:
            progress_callback(_STAGE, index, _N_STEPS, message)
        return time.perf_counter()

    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    if len(batches) < 2:
        raise ValueError(
            f"Batch QC needs at least two batches in {batch_column!r}, found {len(batches)} ({batches}). "
            "Load more than one project or choose a batch column with two or more values."
        )
    labelled = np.array([label is not None for label in labels], dtype=bool)
    n_unlabelled = int((~labelled).sum())
    if n_unlabelled:
        # Out of every number, feature selection's finite-value coverage included.
        frame, labels = frame[labelled], labels[labelled]
        warnings.append(f"{n_unlabelled} rows have no {batch_column!r} value and were left out.")
    batch_n = {b: int(np.sum(labels == b)) for b in batches}
    # A batch under the minimum would make every feature unscorable (each needs that many values in
    # every batch), so it is left out and named, as long as two batches remain to compare.
    small = {b: n for b, n in batch_n.items() if n < MIN_ROWS_FOR_BATCH_STATS}
    if small and len(batches) - len(small) >= 2:
        kept = ~np.isin(labels, list(small))
        frame, labels = frame[kept], labels[kept]
        batches = [b for b in batches if b not in small]
        batch_n = {b: batch_n[b] for b in batches}
        warnings.append(
            f"Left out of scoring, with fewer than {MIN_ROWS_FOR_BATCH_STATS} cells (too few for a median or MAD): "
            + ", ".join(f"{batch_column} {b} ({n} cells)" for b, n in small.items())
            + f". The other {len(batches)} were scored. The per-batch corrections (robust_z, ratio, quantile) "
            "refuse batches that small."
        )
    else:
        small = {}

    t = step(0, "Selecting features")
    reserved = {batch_column, *bridge_columns, *biology_columns}
    if unit_column:
        reserved.add(unit_column)
    if control is not None:
        reserved.add(control[0])
    requested = [c for c in (frame.columns if feature_columns is None else feature_columns) if c not in reserved]
    selected, dropped = select_qc_features(frame, requested)
    if not selected:
        reasons = ", ".join(f"{c}: {r}" for c, r in list(dropped.items())[:5])
        raise ValueError(
            f"No numeric measurement column with at least 80% values to assess ({len(dropped)} dropped, e.g. "
            f"{reasons}). Pass feature_columns, or check that the features table loaded."
        )
    measured = [
        c
        for c in requested
        if c in frame.columns
        and group_name(c) is not None
        and pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
    ]
    stats_completeness = completeness(frame, measured, batch_column, rubric=rubric)
    timings["select"] = time.perf_counter() - t

    t = step(1, f"Cell-level effect sizes on {len(selected)} features")
    feature_stats, skipped = univariate_stats(
        frame, selected, batch_column, max_cells_per_batch=max_cells_per_batch, seed=seed, rubric=rubric
    )
    dropped.update(skipped)
    scored = [s.feature for s in feature_stats]
    groups = feature_groups(scored)
    if not scored:
        warnings.append(
            "No feature had enough finite values in every batch to be scored; see the batch sizes and dropped features."
        )
    timings["univariate"] = time.perf_counter() - t

    t = step(2, "Unit-level effect sizes")
    units: tuple[UnitStat, ...] = ()
    sensitive = channels_with_differing_settings(frame, batch_column, rel_tolerance=rubric.setting_rel_tolerance)
    if unit_column and unit_column in frame.columns and scored:
        # unit_stats drops rows without a unit and needs two batches left to compare.
        unit_batches = ordered_batches(labels[frame[unit_column].notna().to_numpy()])
        if len(unit_batches) >= 2:
            covariates = numeric_batch_covariates(frame, batch_column)
            units = unit_stats(frame, scored, batch_column, unit_column, covariates=covariates)
        else:
            warnings.append(
                f"Unit column {unit_column!r} has values in {len(unit_batches)} of {len(batches)} batches: "
                "unit-level omega2 needs two, so it was skipped."
            )
    elif unit_column and unit_column not in frame.columns:
        warnings.append(
            f"Unit column {unit_column!r} is not in the table: unit-level omega2 and segmentation drift skipped."
        )
    timings["units"] = time.perf_counter() - t

    t = step(3, "Design: bridge units and confounding")
    design = detect_design(
        frame,
        batch_column,
        bridge_columns=bridge_columns,
        biology_columns=biology_columns,
        control=control,
        rubric=rubric,
    )
    bridges = bridge_residuals(
        frame, groups, batch_column, design.bridges, max_cells_per_side=max_cells_per_batch, seed=seed
    )
    timings["design"] = time.perf_counter() - t

    t = step(4, f"Batch mixing for {len(groups)} feature groups")
    mixing = tuple(
        stat
        for name, columns in groups.items()
        for stat in mixing_metrics(
            frame, columns, batch_column, group=name, max_cells_per_batch=mixing_cells_per_batch, seed=seed
        )
    )
    timings["mixing"] = time.perf_counter() - t

    t = step(5, "Segmentation drift and grades")
    segmentation = None
    if unit_column and unit_column in frame.columns:
        volume = volume_column if volume_column is not None else _volume_column(scored)
        segmentation = segmentation_drift(frame, batch_column, unit_column, volume_column=volume, rubric=rubric)
    summary = summarize_groups(feature_stats, units, bridge_stats=bridges, mixing=mixing, sensitive_channels=sensitive)
    graded = assess_groups(summary, design, rubric)
    verdict, verdict_group, verdict_reason = overall_verdict(graded, rubric)
    timings["severity"] = time.perf_counter() - t

    metadata = batch_metadata(frame, batch_column)
    params: dict[str, Any] = {
        "batch_column": batch_column,
        "feature_columns": None if feature_columns is None else list(feature_columns),
        "unit_column": unit_column,
        "bridge_columns": list(bridge_columns),
        "biology_columns": list(biology_columns),
        "control": list(control) if control is not None else None,
        "max_cells_per_batch": max_cells_per_batch,
        "mixing_cells_per_batch": mixing_cells_per_batch,
        "volume_column": segmentation.volume_column if segmentation is not None else None,
        "evaluate": evaluate,
        "projects": list(projects),
        "batch_map": batch_map,
        "feature_families": list(feature_families),
        "predictions_name": predictions_name,
        # Usable columns that could not be scored: a correction command must leave them out too.
        "unscored_features": list(skipped),
        # Batches under the minimum cell count, left out of every number: {batch: cells}.
        "batches_left_out": small,
        "seed": seed,
        "batch_metadata": metadata,
        "sensitive_channels": {k: list(v) for k, v in sensitive.items()},
        "evaluation_tolerances": {
            "mixing": MIXING_TOLERANCE,
            "biology": BIOLOGY_TOLERANCE,
            "worsened_eps2_delta": WORSENED_EPS2_DELTA,
        },
    }
    report = BatchQCReport(
        batch_column=batch_column,
        batches=tuple(batches),
        rubric=rubric,
        overall_grade=verdict,
        overall_group=verdict_group,
        overall_reason=verdict_reason,
        batch_n=batch_n,
        groups=graded,
        features=feature_stats,
        units=units,
        completeness=stats_completeness,
        mixing=mixing,
        design=design,
        segmentation=segmentation,
        dropped_features=dropped,
        warnings=(*design.warnings, *warnings),
    )
    # The biology a correction must keep: the first column batch is not fully confounded with.
    biology = next(iter(protected_covariates(report)), None)
    report = replace(report, params=_jsonable({**params, "evaluation_biology_column": biology}))

    evaluations: tuple[CorrectionEvaluation, ...] = ()
    candidates = correction_candidates(report) if evaluate else ()
    t = step(6, f"Evaluating {len(candidates)} candidate corrections")
    if candidates:
        evaluations = evaluate_corrections(frame, report, candidates, biology_column=biology)
    timings["evaluation"] = time.perf_counter() - t

    t = step(7, "Recommendations")
    recommendations = recommend(report, metadata, evaluations=evaluations, projects=projects)
    timings["recommend"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - started
    if progress_callback is not None:
        progress_callback(_STAGE, _N_STEPS, _N_STEPS, f"Done: overall {verdict}")
    logger.info(
        f"Batch QC: {len(batches)} batches, {len(scored)} features in {len(groups)} groups, overall {verdict}"
        f"{f' ({verdict_group})' if verdict_group else ''}, {len(recommendations)} recommendations, "
        f"{len(candidates)} corrections evaluated, {timings['total']:.1f} s"
    )
    return replace(report, recommendations=recommendations, timings=timings)


__all__ = ["batch_metadata", "run_batch_qc"]
