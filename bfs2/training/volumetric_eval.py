"""
Volumetric (3D) per-object evaluation for fine-tuned Cellpose models.

The fine-tuned model is ultimately used at inference with ``do_3D=True``, so the most
representative accuracy metric runs the model on held-out *whole* 3D volumes and matches
predicted objects to ground-truth objects in 3D. Beyond an aggregate score, this records
per-object outcomes (matched + best IoU) and joins each ground-truth object to two
covariates the user cares about — its **z-centroid** (depth, bottom→top) and **CNR**
(contrast-to-noise) — so detection accuracy can be plotted as a function of depth and
contrast.

The matching / binning / CNR functions here are pure (numpy/pandas) and unit-testable;
running the model (``model.eval(..., do_3D=True)``) lives in ``trainer.finetune``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def match_objects_3d(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5) -> pd.DataFrame:
    """Match ground-truth objects to predictions by 3D IoU.

    Returns one row per ground-truth label with ``gt_label``, ``best_pred_label``,
    ``best_iou`` and ``matched`` (``best_iou >= iou_threshold``).
    """
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    gt_flat = gt.ravel().astype(np.int64)
    pred_flat = pred.ravel().astype(np.int64)

    gt_labels = np.unique(gt_flat)
    gt_labels = gt_labels[gt_labels != 0]
    if gt_labels.size == 0:
        return pd.DataFrame(columns=["gt_label", "best_pred_label", "best_iou", "matched"])

    gt_area = {int(label): int(count) for label, count in zip(*np.unique(gt_flat, return_counts=True))}
    pred_area = {int(label): int(count) for label, count in zip(*np.unique(pred_flat, return_counts=True))}

    # Overlap counts for foreground GT voxels, encoded as gt*(maxpred+1)+pred.
    stride = int(pred_flat.max()) + 1
    fg = gt_flat != 0
    encoded = gt_flat[fg] * stride + pred_flat[fg]
    keys, counts = np.unique(encoded, return_counts=True)
    overlap_g = keys // stride
    overlap_p = keys % stride

    best: dict[int, tuple[int, float]] = {int(label): (0, 0.0) for label in gt_labels}
    for g, p, inter in zip(overlap_g, overlap_p, counts):
        if p == 0:
            continue  # overlap with background is not a match
        union = gt_area[int(g)] + pred_area.get(int(p), 0) - int(inter)
        iou = float(inter) / union if union > 0 else 0.0
        if iou > best[int(g)][1]:
            best[int(g)] = (int(p), iou)

    rows = []
    for label in gt_labels:
        pred_label, iou = best[int(label)]
        rows.append(
            {
                "gt_label": int(label),
                "best_pred_label": int(pred_label),
                "best_iou": float(iou),
                "matched": bool(iou >= iou_threshold),
            }
        )
    return pd.DataFrame(rows)


def object_z_centroids(gt: np.ndarray) -> dict[int, float]:
    """Compute the mean z index (depth) of each ground-truth object."""
    gt = np.asarray(gt)
    z = gt.shape[0]
    zidx = np.repeat(np.arange(z, dtype=np.float64), gt[0].size)
    flat = gt.ravel().astype(np.int64)
    counts = np.bincount(flat)
    sums = np.bincount(flat, weights=zidx)
    return {int(label): float(sums[label] / counts[label]) for label in range(1, len(counts)) if counts[label] > 0}


def compute_object_cnr(intensity: np.ndarray, gt: np.ndarray) -> dict[int, float]:
    """Per-object contrast-to-noise ratio vs the background-noise floor.

    ``CNR = (object_mean - background_median) / background_std``, where background is all
    voxels not assigned to any object. Mirrors the fixed-noise-floor CNR concept in
    ``bfs2/preprocessing/z_attenuation.py``.
    """
    intensity = np.asarray(intensity, dtype=np.float64)
    gt = np.asarray(gt)
    background = intensity.ravel()[gt.ravel() == 0]
    bg_median = float(np.median(background)) if background.size else 0.0
    bg_std = float(np.std(background)) if background.size else 0.0
    denom = bg_std if bg_std > 0 else 1.0

    flat = gt.ravel().astype(np.int64)
    counts = np.bincount(flat)
    sums = np.bincount(flat, weights=intensity.ravel())
    out: dict[int, float] = {}
    for label in range(1, len(counts)):
        if counts[label] > 0:
            obj_mean = sums[label] / counts[label]
            out[int(label)] = float((obj_mean - bg_median) / denom)
    return out


def per_object_eval(
    gt: np.ndarray,
    pred: np.ndarray,
    intensity: np.ndarray | None = None,
    *,
    iou_threshold: float = 0.5,
    z_centroids: dict[int, float] | None = None,
    cnr: dict[int, float] | None = None,
    volume: str = "",
) -> pd.DataFrame:
    """Build the per-object eval table joining matches to z-centroid and CNR.

    ``z_centroids``/``cnr`` may be supplied (e.g. from ``features.csv``); otherwise they
    are computed from the GT mask (and ``intensity`` for CNR).
    """
    df = match_objects_3d(gt, pred, iou_threshold=iou_threshold)
    if df.empty:
        return df.assign(volume=volume, z_centroid=[], cnr=[])

    zc = z_centroids if z_centroids is not None else object_z_centroids(gt)
    df["z_centroid"] = df["gt_label"].map(lambda label: zc.get(int(label), float("nan")))

    if cnr is not None:
        df["cnr"] = df["gt_label"].map(lambda label: cnr.get(int(label), float("nan")))
    elif intensity is not None:
        cnr_map = compute_object_cnr(intensity, gt)
        df["cnr"] = df["gt_label"].map(lambda label: cnr_map.get(int(label), float("nan")))
    else:
        df["cnr"] = float("nan")

    df.insert(0, "volume", volume)
    return df


def accuracy_by_bins(df: pd.DataFrame, column: str, n_bins: int = 10) -> pd.DataFrame:
    """Aggregate detection accuracy and mean IoU over equal-width bins of ``column``.

    Returns one row per non-empty bin with ``bin_center``, ``n``, ``accuracy``
    (fraction matched) and ``mean_iou``.
    """
    valid = df[df[column].notna()]
    if valid.empty:
        return pd.DataFrame(columns=["bin_center", "n", "accuracy", "mean_iou"])
    values = valid[column].to_numpy(dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return pd.DataFrame(
            [
                {
                    "bin_center": lo,
                    "n": len(valid),
                    "accuracy": float(valid["matched"].mean()),
                    "mean_iou": float(valid["best_iou"].mean()),
                }
            ]
        )
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(values, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        if not sel.any():
            continue
        sub = valid.iloc[sel]
        rows.append(
            {
                "bin_center": float((edges[b] + edges[b + 1]) / 2),
                "n": int(sel.sum()),
                "accuracy": float(sub["matched"].mean()),
                "mean_iou": float(sub["best_iou"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_volumetric_object_eval_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the per-object volumetric eval record CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Wrote volumetric per-object eval (%d objects) to %s", len(df), path)
    return path


def plot_accuracy_vs(
    df: pd.DataFrame, column: str, path: Path, *, n_bins: int = 10, xlabel: str | None = None
) -> Path | None:
    """Plot detection accuracy and mean IoU vs binned ``column``. None on failure."""
    binned = accuracy_by_bins(df, column, n_bins=n_bins)
    if binned.empty:
        return None
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(binned["bin_center"], binned["accuracy"], "o-", label="accuracy (matched)")
        ax.plot(binned["bin_center"], binned["mean_iou"], "s--", label="mean IoU")
        ax.set_xlabel(xlabel or column)
        ax.set_ylabel("score")
        ax.set_ylim(0, 1)
        ax.set_title(f"Volumetric accuracy vs {xlabel or column}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render accuracy-vs-%s plot: %s", column, e)
        return None
