"""
Write evaluation records and metric plots for Cellpose fine-tuning runs.

Produces the ``eval_metrics.csv`` record (average precision per IoU threshold, for the
slice and/or volume eval modes) and a matching bar-chart PNG. Pure CSV assembly is kept
separate from matplotlib so it is unit-testable without a display; the plotting body
mirrors ``trainer._plot_loss_curve`` (Agg backend, best-effort).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def eval_metrics_rows(eval_metrics: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    """Flatten ``{mode: {iou_threshold: ap}}`` into tidy rows."""
    rows: list[dict[str, object]] = []
    for mode, by_threshold in eval_metrics.items():
        for threshold, ap in by_threshold.items():
            rows.append({"mode": mode, "iou_threshold": float(threshold), "average_precision": float(ap)})
    return rows


def write_eval_metrics_csv(eval_metrics: dict[str, dict[str, float]], path: Path) -> Path:
    """Write the eval-metrics record CSV (one row per mode x IoU threshold)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eval_metrics_rows(eval_metrics)).to_csv(path, index=False)
    logger.info("Wrote eval metrics to %s", path)
    return path


def plot_eval_metrics(eval_metrics: dict[str, dict[str, float]], path: Path) -> Path | None:
    """Render an AP-vs-IoU bar chart (grouped by eval mode). None on failure."""
    if not eval_metrics_rows(eval_metrics):
        return None
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        modes = sorted(eval_metrics)
        thresholds = sorted({float(t) for by_threshold in eval_metrics.values() for t in by_threshold})
        x = np.arange(len(thresholds))
        width = 0.8 / max(1, len(modes))

        fig, ax = plt.subplots(figsize=(6, 4))
        for i, mode in enumerate(modes):
            by_threshold = {float(t): ap for t, ap in eval_metrics[mode].items()}
            vals = [by_threshold.get(t, 0.0) for t in thresholds]
            ax.bar(x + i * width, vals, width, label=str(mode))
        ax.set_xticks(x + width * (len(modes) - 1) / 2)
        ax.set_xticklabels([f"{t:g}" for t in thresholds])
        ax.set_xlabel("IoU threshold")
        ax.set_ylabel("average precision")
        ax.set_ylim(0, 1)
        ax.set_title("Cellpose fine-tuning evaluation")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render eval-metrics plot: %s", e)
        return None
