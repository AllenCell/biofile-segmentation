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
    reference_intensity: np.ndarray | None = None,
    class_lut: dict[tuple[str, int], str] | None = None,
    skip_classes: set[str] | None = None,
    volume: str = "",
    voxel_z_um: float = 0.0,
) -> pd.DataFrame:
    """Build the per-object eval table joining matches to z-centroid and CNR.

    ``z_centroids``/``cnr`` may be supplied (e.g. from ``features.csv``); otherwise they
    are computed from the GT mask (and ``intensity`` for CNR). When ``voxel_z_um`` > 0 a
    physical ``z_centroid_um`` column is added so depth accuracy can be compared across
    acquisitions with different z sampling.

    ``cnr`` is the CNR of the *evaluated* image. ``intrinsic_cnr`` is the CNR on a common
    reference image (``reference_intensity``, e.g. the raw acquisition) when given — so the
    same nucleus has the same CNR across conditions and accuracy-vs-CNR is comparable raw vs
    preprocessed. With no reference, ``intrinsic_cnr`` equals ``cnr`` (the evaluated image is
    its own intrinsic reference, as in a raw-only eval).
    """
    df = match_objects_3d(gt, pred, iou_threshold=iou_threshold)
    if df.empty:
        return df.assign(volume=volume, z_centroid=[], z_centroid_um=[], cnr=[], intrinsic_cnr=[], gt_class=[])

    zc = z_centroids if z_centroids is not None else object_z_centroids(gt)
    df["z_centroid"] = df["gt_label"].map(lambda label: zc.get(int(label), float("nan")))
    df["z_centroid_um"] = df["z_centroid"] * float(voxel_z_um) if voxel_z_um and voxel_z_um > 0 else float("nan")

    if cnr is not None:
        df["cnr"] = df["gt_label"].map(lambda label: cnr.get(int(label), float("nan")))
    elif intensity is not None:
        cnr_map = compute_object_cnr(intensity, gt)
        df["cnr"] = df["gt_label"].map(lambda label: cnr_map.get(int(label), float("nan")))
    else:
        df["cnr"] = float("nan")

    # Intrinsic CNR: measured on a common reference image (e.g. raw) so it is identical for a
    # given nucleus across conditions; falls back to the evaluated-image CNR when no reference.
    ref = np.asarray(reference_intensity) if reference_intensity is not None else None
    if ref is not None and ref.shape == np.asarray(gt).shape:
        ref_map = compute_object_cnr(ref, gt)
        df["intrinsic_cnr"] = df["gt_label"].map(lambda label: ref_map.get(int(label), float("nan")))
    else:
        df["intrinsic_cnr"] = df["cnr"]

    df.insert(0, "volume", volume)
    # Tag each object with its phenotype class and optionally drop skipped classes (e.g.
    # apoptotic) so they are excluded from accuracy / IoU / CNR aggregation.
    if class_lut is not None:
        from bfs2.training.class_filter import apply_object_classes

        df = apply_object_classes(df, class_lut, skip_classes=skip_classes)
    return df


def accuracy_by_bins(
    df: pd.DataFrame, column: str, n_bins: int = 10, x_min: float | None = None, min_n: int = 0
) -> pd.DataFrame:
    """Aggregate detection accuracy and mean IoU over equal-width bins of ``column``.

    Returns one row per non-empty bin with ``bin_center``, ``n``, ``accuracy``
    (fraction matched) and ``mean_iou``. ``x_min`` drops objects below that value before
    binning (e.g. CNR < 0.1) so the informative range is not compressed. ``min_n`` drops bins
    with fewer than that many objects, so a sparse tail (e.g. the few brightest nuclei) does
    not show noisy, unreliable accuracy.
    """
    valid = df[df[column].notna()]
    if x_min is not None:
        valid = valid[valid[column] >= x_min]
    if valid.empty:
        return pd.DataFrame(columns=["bin_center", "n", "accuracy", "mean_iou"])
    values = valid[column].to_numpy(dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        if len(valid) < min_n:
            return pd.DataFrame(columns=["bin_center", "n", "accuracy", "mean_iou"])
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
        if sel.sum() < max(1, min_n):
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


def encode_per_object_value(gt_mask: np.ndarray, per_object_df: pd.DataFrame, column: str) -> np.ndarray:
    """Paint each GT object's voxels with its per-object ``column`` value (e.g. best_iou, cnr).

    Returns a float32 volume the same shape as ``gt_mask`` where every ground-truth
    nucleus' voxels hold that object's value and the background is NaN (so napari can
    overlay per-object IoU/CNR on the source image). Uses a label->value LUT for speed.
    """
    gt = np.asarray(gt_mask)
    max_label = int(gt.max()) if gt.size else 0
    lut = np.full(max_label + 1, np.nan, dtype=np.float32)
    if not per_object_df.empty and "gt_label" in per_object_df.columns and column in per_object_df.columns:
        for label, val in zip(per_object_df["gt_label"], per_object_df[column]):
            ilabel = int(label)
            if 0 <= ilabel <= max_label and val == val:  # skip NaN
                lut[ilabel] = np.float32(val)
    return lut[gt.astype(np.int64)]


def write_volumetric_object_eval_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the per-object volumetric eval record CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Wrote volumetric per-object eval (%d objects) to %s", len(df), path)
    return path


def plot_accuracy_vs(
    df: pd.DataFrame,
    column: str,
    path: Path,
    *,
    n_bins: int = 10,
    xlabel: str | None = None,
    x_min: float | None = None,
    min_n: int = 0,
) -> Path | None:
    """Plot detection accuracy and mean IoU vs binned ``column``. None on failure.

    Also writes the binned datapoints alongside the PNG as ``<path>.csv`` so accuracy
    curves from different runs / base-model weights can be compared quantitatively. ``min_n``
    drops bins below that object count (suppresses a noisy sparse tail).
    """
    binned = accuracy_by_bins(df, column, n_bins=n_bins, x_min=x_min, min_n=min_n)
    if binned.empty:
        return None
    csv_path = path.with_suffix(".csv")
    binned.to_csv(csv_path, index=False)
    logger.info("Wrote accuracy-vs-%s datapoints to %s", column, csv_path)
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


def plot_accuracy_vs_by_class(
    df: pd.DataFrame,
    column: str,
    path: Path,
    *,
    n_bins: int = 10,
    xlabel: str | None = None,
    x_min: float | None = None,
    min_n: int = 0,
) -> Path | None:
    """Overlay detection accuracy vs binned ``column`` with one line per ``gt_class``. None on failure.

    Complements :func:`plot_accuracy_vs` (all objects pooled) by splitting the curve per phenotype,
    so the interphase curve (the population that matters for a usable model) is not dragged down by
    the rarer mitotic/apoptotic classes. Requires a ``gt_class`` column; returns None without one.
    Also writes the binned per-class datapoints alongside the PNG as ``<path>.csv``.
    """
    if df is None or df.empty or "gt_class" not in df.columns:
        return None
    work = df.copy()
    work["gt_class"] = work["gt_class"].replace("", "unlabeled").fillna("unlabeled")

    per_class = []
    for cls, grp in work.groupby("gt_class"):
        binned = accuracy_by_bins(grp, column, n_bins=n_bins, x_min=x_min, min_n=min_n)
        if not binned.empty:
            per_class.append((str(cls), binned.assign(gt_class=str(cls))))
    if not per_class:
        return None

    csv_path = path.with_suffix(".csv")
    pd.concat([b for _, b in per_class], ignore_index=True).to_csv(csv_path, index=False, lineterminator="\n")
    logger.info("Wrote per-class accuracy-vs-%s datapoints to %s", column, csv_path)
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for cls, binned in per_class:
            ax.plot(binned["bin_center"], binned["accuracy"], "o-", label=f"{cls} (n={int(binned['n'].sum())})")
        ax.set_xlabel(xlabel or column)
        ax.set_ylabel("accuracy (matched)")
        ax.set_ylim(0, 1)
        ax.set_title(f"Per-class accuracy vs {xlabel or column}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render per-class accuracy-vs-%s plot: %s", column, e)
        return None
