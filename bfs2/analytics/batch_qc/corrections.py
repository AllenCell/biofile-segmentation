"""Feature-level batch corrections and the corrected-table writer.

:func:`correct` applies one correction to a cell table and returns a
:class:`~bfs2.analytics.batch_qc.types.CorrectionOutcome`: the corrected copy
of the frame plus every fitted number needed to reproduce or audit it.
:func:`write_corrected_table` writes that frame as a NEW parquet file with a
``provenance.json`` beside it.

A correction is a claim about the data, so every method refuses rather than
guesses:

- the methods that estimate each batch on its own refuse a batch too small to
  estimate from instead of correcting it by the handful of cells it happens
  to hold: robust_z, ratio_median and quantile need
  ``MIN_ROWS_FOR_BATCH_STATS`` rows in every batch, control_robust_z and
  ratio_control that many control rows. combat, sphering and harmony take
  smaller batches: combat shrinks each batch's estimates towards the pooled
  ones (empirical Bayes, made for small batches; it needs two rows per
  batch), harmony penalises its per-batch terms (ridge), and sphering fits
  one whitening on the pooled control rows (which must outnumber the
  columns) and estimates nothing per batch;
- a row without a batch label raises, because leaving it in raw units next to
  corrected rows would mix two scales in one column;
- an option a method does not use (controls, protected covariates, a
  reference batch) raises instead of being silently ignored -- a caller who
  passes ``covariates`` believes biology was protected.

A correction can make other metrics worse (on the laser set's denoised chain
robust z removed every per-feature shift and *raised* batch-classifier skill),
so the outcome is something to re-measure, never something to trust.

Corrected tables are never written into a project's ``features/`` directory:
the Data Viewer and later stages read every features table there, so a
corrected copy would silently replace the measured one.
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

import bfs2
from bfs2.analytics.batch_qc.metrics import batch_labels, numeric_values, ordered_batches
from bfs2.analytics.batch_qc.types import CorrectionOutcome, SeverityRubric, _Contract, _jsonable
from bfs2.classification.batch_normalization import MIN_ROWS_FOR_BATCH_STATS, BatchStats, normalize_per_batch
from bfs2.io.manifest import get_git_info
from bfs2.types.requests import as_literal

logger = logging.getLogger(__name__)

CorrectionMethod = Literal[
    "robust_z",
    "control_robust_z",
    "ratio_median",
    "ratio_control",
    "quantile",
    "combat",
    "sphering",
    "harmony",
]
CORRECTION_METHODS: tuple[CorrectionMethod, ...] = (
    "robust_z",
    "control_robust_z",
    "ratio_median",
    "ratio_control",
    "quantile",
    "combat",
    "sphering",
    "harmony",
)
# Methods that estimate from control rows only, and need a control mask.
CONTROL_METHODS: tuple[str, ...] = ("control_robust_z", "ratio_control", "sphering")
# Methods that can map every batch onto a reference batch.
REFERENCE_METHODS: tuple[str, ...] = (
    "robust_z",
    "control_robust_z",
    "ratio_median",
    "ratio_control",
    "quantile",
    "combat",
)

# Columns that identify a row across the raw and the corrected table.
DEFAULT_ID_COLUMNS: tuple[str, ...] = ("dataset_id", "scene_id", "timepoint", "object_id")
CORRECTED_DIR_NAME = "batch_corrected"
CORRECTED_TABLE_NAME = "features_corrected.parquet"
PROVENANCE_NAME = "provenance.json"
PROVENANCE_SCHEMA_VERSION = 1

_SPHERING_IMPLEMENTATION = "bfs2.profiling.vendored.postprocess.spherize (ZCA, fit on control rows)"
_MAX_LISTED = 10


# ---------------------------------------------------------------------------- provenance contracts


@dataclass(frozen=True)
class InputFile(_Contract):
    """One table a correction read, as it was when it was read."""

    path: str
    size: int | None = None
    mtime_ns: int | None = None
    mtime: str | None = None
    chain: str | None = None
    dataset_id: str | None = None

    @classmethod
    def from_path(cls, path: str | Path, *, chain: str | None = None, dataset_id: str | None = None) -> InputFile:
        """Record ``path``'s size and modification time now.

        Call it when the table is read, not when the result is written: the
        provenance has to describe the file the numbers came from.
        """
        resolved = Path(path)
        try:
            info = resolved.stat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Input table {resolved} does not exist, so its size and mtime cannot be recorded. "
                "Describe each input right after reading it."
            ) from exc
        return cls(
            path=resolved.as_posix(),
            size=int(info.st_size),
            mtime_ns=int(info.st_mtime_ns),
            mtime=datetime.fromtimestamp(info.st_mtime).isoformat(timespec="seconds"),
            chain=chain,
            dataset_id=dataset_id,
        )


@dataclass(frozen=True)
class CorrectionProvenance(_Contract):
    """What the caller knows about a correction that the outcome does not.

    ``batch_columns`` are the metadata columns that defined the batch (the
    outcome's ``batch_column`` may be a composite built from them);
    ``metrics_before``/``metrics_after`` are the re-measured QC numbers.
    """

    inputs: tuple[InputFile, ...] = ()
    batch_columns: tuple[str, ...] = ()
    metrics_before: dict[str, Any] = field(default_factory=dict)
    metrics_after: dict[str, Any] = field(default_factory=dict)
    rubric: SeverityRubric | None = None
    notes: tuple[str, ...] = ()


# ---------------------------------------------------------------------------- helpers


def _plain(value: Any) -> Any:
    """JSON-plain copy of ``value``: arrays become lists, NaN/inf become None."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "to_dict") and not isinstance(value, (pd.DataFrame, pd.Series)):
        return _plain(value.to_dict())
    return _jsonable(value)


def _listed(items: Sequence[Any]) -> str:
    shown = ", ".join(str(i) for i in items[:_MAX_LISTED])
    return shown + (f" and {len(items) - _MAX_LISTED} more" if len(items) > _MAX_LISTED else "")


def _validate_columns(frame: pd.DataFrame, columns: Sequence[str], batch_column: str) -> list[str]:
    selected = list(dict.fromkeys(columns))
    if not selected:
        raise ValueError("No columns to correct. Pass the feature columns, e.g. the columns of one QC feature group.")
    missing = [c for c in selected if c not in frame.columns]
    if missing:
        raise KeyError(f"Columns not in the table: {_listed(missing)}. The table has {len(frame.columns)} columns.")
    if batch_column in selected:
        raise ValueError(f"The batch column {batch_column!r} cannot also be a column to correct.")
    not_numeric = [
        f"{c} ({frame[c].dtype})"
        for c in selected
        if pd.api.types.is_bool_dtype(frame[c]) or not pd.api.types.is_numeric_dtype(frame[c])
    ]
    if not_numeric:
        raise ValueError(
            f"Only numeric measurement columns can be corrected; these are not: {_listed(not_numeric)}. "
            "Select the columns with select_qc_features."
        )
    return selected


def _control_rows(control_mask: Any, n_rows: int) -> np.ndarray:
    mask = np.asarray(control_mask)
    if mask.shape != (n_rows,):
        raise ValueError(f"control_mask must have one entry per row ({n_rows}), got shape {mask.shape}.")
    if mask.dtype != bool:
        raise ValueError(
            f"control_mask must be boolean, got dtype {mask.dtype}. Build it with a comparison, e.g. "
            "frame['Metadata_Treatment'] == 'DMSO'."
        )
    return mask


def _require_rows(counts: Mapping[str, int], what: str, remedy: str) -> None:
    small = {b: n for b, n in counts.items() if n < MIN_ROWS_FOR_BATCH_STATS}
    if small:
        raise ValueError(
            f"Batch(es) with fewer than {MIN_ROWS_FOR_BATCH_STATS} {what} to estimate a correction from: {small}. "
            f"A correction from so few cells is dominated by which cells happen to be there. {remedy}"
        )


def _finite_counts(values: np.ndarray, codes: np.ndarray, n_batches: int) -> np.ndarray:
    finite = np.isfinite(values)
    return np.bincount(codes[finite], minlength=n_batches)


def _matrix(frame: pd.DataFrame, columns: Sequence[str], method: str) -> np.ndarray:
    """All ``columns`` as a float matrix, refusing non-finite values."""
    matrix = np.column_stack([numeric_values(frame, c) for c in columns])
    bad = (~np.isfinite(matrix)).sum(axis=0)
    if bad.any():
        offenders = [f"{c} ({int(n)} rows)" for c, n in zip(columns, bad, strict=True) if n]
        raise ValueError(
            f"{method} needs a value in every row of every column; missing or non-finite in {_listed(offenders)}. "
            "Drop those columns or rows first, or use robust_z/quantile, which correct each column on its own."
        )
    return matrix


def _check_column_support(
    values: np.ndarray, stat_codes: np.ndarray, codes: np.ndarray, batches: Sequence[str], column: str
) -> tuple[list[str], list[str]]:
    """Batches with nothing to estimate ``column`` from (errors) or only a few values (warnings)."""
    support = _finite_counts(values[stat_codes >= 0], stat_codes[stat_codes >= 0], len(batches))
    present = _finite_counts(values, codes, len(batches))
    errors = [f"{column} in {b}" for i, b in enumerate(batches) if support[i] == 0 and present[i] > 0]
    warnings = [
        f"{column} in {b}: estimated from {int(support[i])} values"
        for i, b in enumerate(batches)
        if 0 < support[i] < MIN_ROWS_FOR_BATCH_STATS
    ]
    return errors, warnings


# ---------------------------------------------------------------------------- methods


def _robust_z(
    work: pd.DataFrame,
    columns: list[str],
    batch_column: str,
    batches: list[str],
    codes: np.ndarray,
    stat_codes: np.ndarray,
    mask: np.ndarray | None,
    reference: str | None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for column in columns:
        col_errors, col_warnings = _check_column_support(
            numeric_values(work, column), stat_codes, codes, batches, column
        )
        errors += col_errors
        warnings += col_warnings
    if errors:
        raise ValueError(
            f"No control values to estimate from, although the batch has values to correct: {_listed(errors)}. "
            "Those values would pass through uncorrected next to corrected batches; drop the columns or use robust_z."
        )
    population = work[mask] if mask is not None else None
    out, batch_stats, _ = normalize_per_batch(work, columns, batch_column, population=population)
    if reference is not None:
        anchor: BatchStats = batch_stats[reference]
        ref_rows = codes == batches.index(reference)
        for column in columns:
            corrected = out[column].to_numpy(dtype=float) * anchor.scale[column] + anchor.median[column]
            corrected[ref_rows] = numeric_values(work, column)[ref_rows]
            out[column] = corrected
    per_batch = {
        b: {**batch_stats[b].to_dict(), "n_rows_corrected": int((codes == i).sum())} for i, b in enumerate(batches)
    }
    params = {
        "centre": "median",
        "scale": "MAD x 1.4826",
        "estimated_from": "control rows" if mask is not None else "all rows",
        "units": f"reference batch {reference!r}" if reference is not None else "robust z",
    }
    return out, per_batch, params, warnings


def _ratio(
    work: pd.DataFrame,
    columns: list[str],
    batches: list[str],
    codes: np.ndarray,
    stat_codes: np.ndarray,
    from_controls: bool,
    reference: str | None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    out = work.copy()
    medians: dict[str, dict[str, float]] = {b: {} for b in batches}
    factors: dict[str, dict[str, float]] = {b: {} for b in batches}
    errors: list[str] = []
    not_positive: list[str] = []
    warnings: list[str] = []
    ref_index = batches.index(reference) if reference is not None else None
    for column in columns:
        values = numeric_values(work, column)
        col_errors, col_warnings = _check_column_support(values, stat_codes, codes, batches, column)
        errors += col_errors
        warnings += col_warnings
        for i, b in enumerate(batches):
            sample = values[stat_codes == i]
            sample = sample[np.isfinite(sample)]
            if sample.size:
                medians[b][column] = float(np.median(sample))
        if reference is not None and column not in medians[reference]:
            errors.append(f"{column} in reference batch {reference}")
            continue
        bad = [f"{column} in {b} (median {medians[b][column]:.4g})" for b in batches if medians[b].get(column, 1) <= 0]
        if bad:
            not_positive += bad
            continue
        target = medians[reference][column] if reference is not None else 1.0
        corrected = values.copy()
        for i, b in enumerate(batches):
            if i == ref_index or column not in medians[b]:
                continue
            factors[b][column] = target / medians[b][column]
            rows = codes == i
            corrected[rows] = values[rows] / medians[b][column] * target
        out[column] = corrected
    if errors:
        raise ValueError(
            f"No values to estimate a median from, although there are values to correct: {_listed(errors)}. "
            "Drop those columns or choose another reference."
        )
    if not_positive:
        raise ValueError(
            f"Ratio correction assumes a multiplicative gain on a positive scale, but these batch medians are not "
            f"positive: {_listed(not_positive)}. Drop those columns from the ratio correction and correct them "
            "with robust_z or quantile."
        )
    per_batch = {
        b: {"n_rows_corrected": int((codes == i).sum()), "median": medians[b], "factor": factors[b]}
        for i, b in enumerate(batches)
    }
    params = {
        "estimated_from": "control rows" if from_controls else "all rows",
        "target": f"median of reference batch {reference!r}" if reference is not None else "1 (ratio to batch median)",
        "note": "x / batch median, i.e. a shift in log space for positive values",
    }
    return out, per_batch, params, warnings


def _quantile_at(sorted_values: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """``np.quantile(values, p)`` (linear) on already sorted values, for many ``p`` at once."""
    positions = probabilities * (sorted_values.size - 1)
    return np.interp(positions, np.arange(sorted_values.size), sorted_values)


def _quantile(
    work: pd.DataFrame,
    columns: list[str],
    batches: list[str],
    codes: np.ndarray,
    reference: str | None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    out = work.copy()
    warnings: list[str] = []
    ref_index = batches.index(reference) if reference is not None else None
    for column in columns:
        values = numeric_values(work, column)
        finite = np.isfinite(values)
        rows = [np.flatnonzero((codes == i) & finite) for i in range(len(batches))]
        sorted_by_batch = [np.sort(values[r]) for r in rows]
        warnings += [
            f"{column} in {b}: estimated from {r.size} values"
            for b, r in zip(batches, rows, strict=True)
            if 0 < r.size < MIN_ROWS_FOR_BATCH_STATS
        ]
        if ref_index is not None and sorted_by_batch[ref_index].size == 0:
            raise ValueError(
                f"Reference batch {reference!r} has no values in {column}; choose another reference or drop the column."
            )
        targets = [s for s in sorted_by_batch if s.size] if ref_index is None else [sorted_by_batch[ref_index]]
        corrected = values.copy()
        for i, batch_rows in enumerate(rows):
            if i == ref_index or batch_rows.size == 0:
                continue
            # The grid _quantile_at reads, p = (rank - 1) / (n - 1), so a batch mapped onto an identical target
            # keeps its values; a one-row batch takes the target's median.
            ranks = stats.rankdata(values[batch_rows], method="average")
            probabilities = (ranks - 1) / (batch_rows.size - 1) if batch_rows.size > 1 else np.full(1, 0.5)
            corrected[batch_rows] = np.mean([_quantile_at(t, probabilities) for t in targets], axis=0)
        out[column] = corrected
    per_batch = {b: {"n_rows_corrected": int((codes == i).sum())} for i, b in enumerate(batches)}
    params = {
        "target": f"reference batch {reference!r}"
        if reference is not None
        else "pooled: mean of the batches' quantile functions (each batch weighted equally)",
        "ranks": "average ranks, probability (rank - 1) / (n - 1), linear interpolation",
    }
    return out, per_batch, params, warnings


def _combat(
    work: pd.DataFrame,
    columns: list[str],
    labels: np.ndarray,
    batches: list[str],
    codes: np.ndarray,
    covariates: list[str],
    reference: str | None,
    parametric: bool,
    mean_only: bool,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    from bfs2.analytics.batch_qc.combat import combat

    matrix = _matrix(work, columns, "combat")
    protected = None
    if covariates:
        missing = [c for c in covariates if c not in work.columns]
        if missing:
            raise KeyError(f"Covariate columns not in the table: {missing}.")
        protected = work[covariates]
        empty = [c for c in covariates if protected[c].isna().any()]
        if empty:
            raise ValueError(
                f"ComBat needs a value of every protected covariate in every row; missing in {empty}. "
                "Fill or drop those rows first."
            )
    result = combat(
        matrix,
        labels,
        covariates=protected,
        parametric=parametric,
        mean_only=mean_only,
        ref_batch=reference,
    )
    # combat() returns a CombatResult: the adjusted matrix plus the fit, whose to_dict() is the
    # provenance without the matrix (_plain below calls it).
    adjusted, fit = np.asarray(result.adjusted, dtype=float), result
    if adjusted.shape != matrix.shape:
        raise ValueError(
            f"combat returned shape {adjusted.shape}, expected (cells, features) = {matrix.shape}. "
            "bfs2.analytics.batch_qc.combat.combat must return an array shaped like its input."
        )
    out = work.copy()
    for j, column in enumerate(columns):
        out[column] = adjusted[:, j]
    per_batch = {b: {"n_rows_corrected": int((codes == i).sum())} for i, b in enumerate(batches)}
    params = {"parametric": parametric, "mean_only": mean_only, "covariates": covariates, "fit": _plain(fit)}
    return out, per_batch, params, []


def _sphering(
    work: pd.DataFrame,
    columns: list[str],
    batches: list[str],
    codes: np.ndarray,
    mask: np.ndarray,
    epsilon: float,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    from bfs2.profiling.vendored.postprocess import spherize

    matrix = _matrix(work, columns, "sphering")
    n_reference = int(mask.sum())
    if n_reference <= len(columns):
        raise ValueError(
            f"Sphering needs more control rows than columns to fit a whitening transform: {n_reference} control "
            f"rows, {len(columns)} columns. Sphere fewer columns (one feature group) or label more control cells."
        )
    out = work.copy()
    for j, column in enumerate(columns):
        out[column] = matrix[:, j]
    out = spherize(out, out[mask], columns, "ZCA", epsilon)
    per_batch = {
        b: {"n_rows_corrected": int((codes == i).sum()), "n_reference_rows": int(((codes == i) & mask).sum())}
        for i, b in enumerate(batches)
    }
    params = {"epsilon": epsilon, "n_reference_rows": n_reference, "implementation": _SPHERING_IMPLEMENTATION}
    return out, per_batch, params, []


def _harmony(
    work: pd.DataFrame,
    columns: list[str],
    batch_column: str,
    labels: np.ndarray,
    batches: list[str],
    codes: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    try:
        harmonypy = importlib.import_module("harmonypy")
    except ImportError as exc:
        raise ImportError(
            "Batch correction method 'harmony' needs harmonypy, which is GPL-3.0 and therefore not part of the "
            "default install: pip install 'bfs2[harmony]'. Without it, use robust_z, quantile or combat."
        ) from exc
    matrix = _matrix(work, columns, "harmony")
    if matrix.shape[0] <= matrix.shape[1]:
        raise ValueError(
            f"Harmony runs on full-rank principal components and needs more rows than columns: "
            f"{matrix.shape[0]} rows, {matrix.shape[1]} columns."
        )
    # Harmony works in PCA space; rotating the corrected scores back with the
    # same (orthonormal, full-rank) components keeps the output on the feature
    # axes, so the corrected columns still mean what their names say.
    centre = matrix.mean(axis=0)
    _, _, components = np.linalg.svd(matrix - centre, full_matrices=False)
    scores = (matrix - centre) @ components.T
    meta = pd.DataFrame({batch_column: labels})
    fitted = harmonypy.run_harmony(scores, meta, [batch_column], random_state=seed, verbose=False)
    corrected_scores = np.asarray(fitted.Z_corr, dtype=float)
    if corrected_scores.shape != scores.shape:
        corrected_scores = corrected_scores.T
    adjusted = corrected_scores @ components + centre
    out = work.copy()
    for j, column in enumerate(columns):
        out[column] = adjusted[:, j]
    per_batch = {b: {"n_rows_corrected": int((codes == i).sum())} for i, b in enumerate(batches)}
    params = {
        "seed": seed,
        "space": "full-rank PCA scores, rotated back onto the feature axes",
        "n_components": int(components.shape[0]),
    }
    return out, per_batch, params, []


# ---------------------------------------------------------------------------- entry point


def correct(
    frame: pd.DataFrame,
    columns: Sequence[str],
    method: str,
    batch_column: str,
    *,
    control_mask: np.ndarray | pd.Series | Sequence[bool] | None = None,
    covariates: Sequence[str] = (),
    reference_batch: str | None = None,
    parametric: bool = True,
    mean_only: bool = False,
    sphering_epsilon: float = 1.0,
    seed: int = 0,
) -> CorrectionOutcome:
    """Apply one batch correction to ``columns`` of ``frame``.

    Methods:

    - ``robust_z``: each batch robust z-scored against its own median and MAD
      (wraps :func:`bfs2.classification.batch_normalization.normalize_per_batch`).
    - ``control_robust_z``: the same, with each batch's median and MAD taken
      from its ``control_mask`` rows only.
    - ``ratio_median`` / ``ratio_control``: each value divided by its batch's
      median (of all rows / of the control rows) -- a shift in log space,
      the remedy for a laser or exposure gain. Needs positive medians.
    - ``quantile``: each batch's values mapped onto a target distribution by
      rank; the target is ``reference_batch`` or, without one, the mean of the
      batches' quantile functions.
    - ``combat``: empirical-Bayes location/scale adjustment
      (:mod:`bfs2.analytics.batch_qc.combat`) protecting ``covariates``;
      ``parametric`` and ``mean_only`` are its options.
    - ``sphering``: ZCA whitening fit on the control rows (the profiling
      stage's vendored ``spherize``); ``sphering_epsilon`` is added to the
      singular values, as in pycytominer.
    - ``harmony``: Harmony (GPL, ``bfs2[harmony]``) on the full-rank PCs of
      ``columns``, rotated back onto the feature axes; ``seed`` seeds it.

    With ``reference_batch`` (robust z, ratio, quantile, combat) every other
    batch is mapped into the reference batch's units and the reference rows
    are returned unchanged.

    Returns a :class:`CorrectionOutcome` whose ``frame`` is a corrected copy
    of ``frame`` (same index, same columns, ``columns`` as float64) and whose
    ``per_batch_stats``/``params`` hold every fitted number.
    """
    chosen = as_literal(method, CORRECTION_METHODS, field="method")
    selected = _validate_columns(frame, columns, batch_column)
    labels = batch_labels(frame, batch_column)
    n_missing = int(sum(label is None for label in labels))
    if n_missing:
        raise ValueError(
            f"{n_missing} rows have no {batch_column!r} value. Every row needs a batch to be corrected; drop "
            "those rows or fill the batch column first."
        )
    batches = ordered_batches(labels)
    if len(batches) < 2:
        raise ValueError(
            f"Batch correction needs at least two batches in {batch_column!r}, found {batches}. "
            "Load more than one project or choose a batch column with two or more values."
        )
    if reference_batch is not None:
        if chosen not in REFERENCE_METHODS:
            raise ValueError(
                f"{chosen} has no reference batch; reference_batch is used by {', '.join(REFERENCE_METHODS)}."
            )
        reference_batch = str(reference_batch)
        if reference_batch not in batches:
            raise ValueError(f"Reference batch {reference_batch!r} is not one of the batches: {batches}.")
    if covariates and chosen != "combat":
        raise ValueError(
            f"{chosen} cannot protect covariates {list(covariates)}; only combat does. Use combat, or drop covariates."
        )
    mask: np.ndarray | None = None
    if chosen in CONTROL_METHODS:
        if control_mask is None:
            raise ValueError(f"{chosen} estimates from control rows; pass control_mask (one boolean per row).")
        mask = _control_rows(control_mask, len(frame))
    elif control_mask is not None:
        raise ValueError(
            f"{chosen} does not use control rows; control_mask is used by {', '.join(CONTROL_METHODS)}. "
            "Use control_robust_z or ratio_control to estimate from controls."
        )

    # Positional work throughout: normalize_per_batch assigns through .loc, which
    # writes to every row sharing a label when the caller's index has duplicates.
    work = frame.reset_index(drop=True)
    codes = pd.Index(batches).get_indexer(labels)
    stat_codes = np.where(mask, codes, -1) if mask is not None else codes
    rows_per_batch = {b: int((codes == i).sum()) for i, b in enumerate(batches)}

    warnings: list[str]
    if chosen in ("robust_z", "control_robust_z", "ratio_median", "ratio_control", "quantile"):
        if mask is None:
            _require_rows(rows_per_batch, "rows", "Merge it with another batch or leave it out of the correction.")
        else:
            _require_rows(
                {b: int((stat_codes == i).sum()) for i, b in enumerate(batches)},
                "control rows",
                "Label more control cells in that batch, or use robust_z (estimated from all rows).",
            )
    if chosen in ("robust_z", "control_robust_z"):
        out, per_batch, params, warnings = _robust_z(
            work, selected, batch_column, batches, codes, stat_codes, mask, reference_batch
        )
    elif chosen in ("ratio_median", "ratio_control"):
        out, per_batch, params, warnings = _ratio(
            work, selected, batches, codes, stat_codes, mask is not None, reference_batch
        )
    elif chosen == "quantile":
        out, per_batch, params, warnings = _quantile(work, selected, batches, codes, reference_batch)
    elif chosen == "combat":
        out, per_batch, params, warnings = _combat(
            work, selected, labels, batches, codes, list(covariates), reference_batch, parametric, mean_only
        )
    elif chosen == "sphering":
        assert mask is not None
        out, per_batch, params, warnings = _sphering(work, selected, batches, codes, mask, sphering_epsilon)
    else:
        out, per_batch, params, warnings = _harmony(work, selected, batch_column, labels, batches, codes, seed)

    if mask is not None:
        params["n_control_rows"] = int(mask.sum())
    params["reference_batch"] = reference_batch
    params["rows_per_batch"] = rows_per_batch
    if warnings:
        logger.warning(f"{chosen}: {len(warnings)} column/batch pair(s) estimated from few values: {_listed(warnings)}")
    logger.info(f"Batch correction {chosen}: {len(selected)} columns, {len(batches)} batches, {len(frame)} rows")
    out.index = frame.index
    return CorrectionOutcome(
        method=chosen,
        batch_column=batch_column,
        columns=tuple(selected),
        params=_plain(params),
        per_batch_stats=_plain(per_batch),
        warnings=tuple(warnings),
        frame=out,
    )


# ---------------------------------------------------------------------------- writer


def default_corrected_dir(home: str | Path, method: str, *, now: datetime | None = None) -> Path:
    """``<home>/batch_corrected/<YYYYmmdd_HHMMSS>_<method>``, the directory for one corrected table."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return Path(home) / CORRECTED_DIR_NAME / f"{stamp}_{method}"


def _refuse_features_dir(out_dir: Path) -> None:
    parts = [p.lower() for p in out_dir.resolve().parts]
    if "features" in parts:
        raise ValueError(
            f"Refusing to write a corrected table under a 'features' directory ({out_dir}): the Data Viewer and later "
            "stages read every features table there, so it would silently replace the measured one. Write it under "
            f"a workspace directory instead, e.g. default_corrected_dir(<workspace home>, method) -> "
            f"<home>/{CORRECTED_DIR_NAME}/<timestamp>_<method>."
        )


def write_corrected_table(
    outcome: CorrectionOutcome,
    ids: Sequence[str],
    out_dir: str | Path,
    provenance: CorrectionProvenance | None = None,
) -> Path:
    """Write ``outcome.frame`` to ``<out_dir>/features_corrected.parquet`` with ``provenance.json`` beside it.

    ``out_dir`` must not exist yet (see :func:`default_corrected_dir`) and must
    not lie under any ``features`` directory; nothing is ever overwritten. The
    table keeps every column of the frame, ``ids`` first, so it joins back to
    the raw table on those columns. ``provenance.json`` records the output, the
    correction (method, params, per-batch stats, warnings), BFS2 version and
    git state, and everything in ``provenance`` (inputs with size and mtime,
    batch columns, metrics before and after, rubric).

    Returns the path of the parquet file. If writing fails, the directory
    this call created is removed again.
    """
    if outcome.frame is None:
        raise ValueError(
            "This CorrectionOutcome has no frame (it was read back from JSON); re-run correct() to get the data."
        )
    id_columns = list(dict.fromkeys(ids))
    missing = [c for c in id_columns if c not in outcome.frame.columns]
    if missing:
        raise KeyError(
            f"Id columns {missing} are not in the corrected frame, so it could not be joined back to the raw table. "
            f"Keep them when loading, or pass the id columns the table has (default {list(DEFAULT_ID_COLUMNS)})."
        )
    target = Path(out_dir)
    _refuse_features_dir(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"{target} already exists; corrected tables are never overwritten. Choose a new directory, e.g. "
            "default_corrected_dir(<workspace home>, method)."
        ) from exc

    table_path = target / CORRECTED_TABLE_NAME
    try:
        order = id_columns + [c for c in outcome.frame.columns if c not in id_columns]
        table = outcome.frame[order]
        table.to_parquet(table_path, index=False)
        record = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "created": datetime.now().isoformat(timespec="seconds"),
            "bfs2_version": bfs2.__version__,
            "git": get_git_info(Path(bfs2.__file__).resolve().parent),
            "output": {
                "table": CORRECTED_TABLE_NAME,
                "n_rows": len(table),
                "id_columns": id_columns,
                "corrected_columns": list(outcome.columns),
                "columns": [str(c) for c in table.columns],
            },
            "correction": outcome.to_dict(),
            **(provenance or CorrectionProvenance()).to_dict(),
        }
        text = json.dumps(_plain(record), indent=2, allow_nan=False)
        (target / PROVENANCE_NAME).write_text(text + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    logger.info(f"Wrote corrected table {table_path} ({len(table)} rows, method {outcome.method})")
    return table_path


__all__ = [
    "CONTROL_METHODS",
    "CORRECTED_DIR_NAME",
    "CORRECTED_TABLE_NAME",
    "CORRECTION_METHODS",
    "DEFAULT_ID_COLUMNS",
    "PROVENANCE_NAME",
    "PROVENANCE_SCHEMA_VERSION",
    "REFERENCE_METHODS",
    "CorrectionMethod",
    "CorrectionProvenance",
    "InputFile",
    "correct",
    "default_corrected_dir",
    "write_corrected_table",
]
