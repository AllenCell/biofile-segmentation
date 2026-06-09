"""Quality metrics read from a stage's output artifacts.

The tuner runs a stage headless into a scratch output dir, then scores the
result by reading what the stage wrote — decoupled from the in-process Result
objects so it works the same for local, subprocess, and (future) remote runs.

Supported today:
  * ``segment``  — counts distinct nonzero labels in ``*_cp_masks.tif``.
                   Metrics: ``num_objects`` (mean per mask), ``total_objects``
                   (sum), ``num_masks``.
  * ``features`` — reads the features table. Metrics: ``num_objects`` (rows),
                   ``num_features`` (columns).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Metric name → which stage produces it. Used for defaulting + validation.
STAGE_METRICS: dict[str, set[str]] = {
    "segment": {"num_objects", "total_objects", "num_masks"},
    "features": {"num_objects", "num_features"},
}
DEFAULT_METRIC: dict[str, str] = {"segment": "num_objects", "features": "num_objects"}


class MetricError(RuntimeError):
    """Raised when a stage produced no scorable output."""


def _segment_metrics(output_dir: Path) -> dict[str, float]:
    import numpy as np
    import tifffile

    seg_root = output_dir / "segmented"
    masks = sorted(seg_root.rglob("*_cp_masks.tif")) if seg_root.is_dir() else []
    if not masks:
        raise MetricError(f"No segmentation masks (*_cp_masks.tif) found under {seg_root}.")
    counts: list[int] = []
    for m in masks:
        arr = tifffile.imread(str(m))
        labels = np.unique(arr)
        counts.append(int((labels != 0).sum()))
    total = float(sum(counts))
    return {
        "num_objects": total / len(counts),  # mean per mask — robust to scene/timepoint count
        "total_objects": total,
        "num_masks": float(len(counts)),
    }


def _features_metrics(output_dir: Path) -> dict[str, float]:
    import pandas as pd

    feat_root = output_dir / "features"
    # Recursive + case-insensitive: feature tables may live in nested or
    # differently-cased layouts, so a flat glob can miss valid outputs.
    tables = (
        sorted(
            p
            for p in feat_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".parquet", ".csv") and "_features" in p.stem.lower()
        )
        if feat_root.is_dir()
        else []
    )
    if not tables:
        raise MetricError(f"No features table (*_features.parquet/.csv) found under {feat_root}.")
    table = tables[0]
    df = pd.read_parquet(table) if table.suffix.lower() == ".parquet" else pd.read_csv(table)
    return {"num_objects": float(len(df)), "num_features": float(len(df.columns))}


_STAGE_SCORERS = {"segment": _segment_metrics, "features": _features_metrics}


def score_output(stage: str, output_dir: str | Path, metric: str | None = None) -> tuple[float, dict[str, float]]:
    """Score a stage's output. Returns ``(selected_metric_value, all_metrics)``.

    Args:
        stage: ``segment`` or ``features``.
        output_dir: the (scratch) output dir the stage wrote into.
        metric: named metric to select; defaults to the stage's default.

    Raises:
        MetricError: unsupported stage, no output, or unknown metric name.
    """
    scorer = _STAGE_SCORERS.get(stage)
    if scorer is None:
        raise MetricError(
            f"Tuning metric extraction is not implemented for stage {stage!r}. Supported: {sorted(_STAGE_SCORERS)}."
        )
    metrics = scorer(Path(output_dir))
    chosen = metric or DEFAULT_METRIC[stage]
    if chosen not in metrics:
        raise MetricError(f"Unknown metric {chosen!r} for stage {stage!r}. Available: {sorted(metrics)}.")
    return metrics[chosen], metrics


def available_metrics(stage: str) -> list[str]:
    """Metric names available for a stage (for CLI help / validation)."""
    return sorted(STAGE_METRICS.get(stage, set()))


def _coerce(value: Any) -> float:  # pragma: no cover - tiny helper
    return float(value)
