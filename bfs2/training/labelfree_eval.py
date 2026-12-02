"""
Held-out evaluation for label-free (brightfield -> fluorescence) fine-tuning.

Label-free prediction is image-to-image regression, so the held-out metrics are
regression metrics (PSNR, Pearson correlation, MSE) computed on whole test volumes
rather than object-detection AP. Inference reuses the same memory-safe sliding-window
tiler as the production label-free path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bfs2.training.labelfree_trainer import LFSourcePair, _load_volume, load_lf_input, zscore
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def write_regression_metrics_csv(eval_metrics: dict[str, dict[str, float]], path: Path) -> Path:
    """Write held-out regression metrics as tidy ``mode,metric,value`` rows.

    Label-free eval reports regression metrics (psnr/pearson/mse), not Cellpose's
    AP-per-IoU-threshold, so it uses its own writer rather than the cellpose reporting.
    """
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")  # LF-only per repo policy
        writer.writerow(["mode", "metric", "value"])
        for mode, metrics in eval_metrics.items():
            for metric, value in metrics.items():
                writer.writerow([mode, metric, value])
    logger.info("Wrote label-free eval metrics to %s", path)
    return path


def _global_ssim(pred: np.ndarray, target: np.ndarray, data_range: float) -> float:
    """Global (single-window) SSIM with the standard constants.

    Prefer scikit-image when importable, else fall back to a mean/variance/covariance
    based global SSIM in pure numpy. skimage is intentionally NOT a hard dependency.
    """
    p = pred.astype(np.float64).ravel()
    t = target.astype(np.float64).ravel()
    if data_range < 1e-12:
        # Constant target: SSIM is 1 iff prediction matches it exactly.
        return 1.0 if float(np.mean((p - t) ** 2)) < 1e-12 else 0.0

    try:  # pragma: no cover - exercised only when skimage is installed
        from skimage.metrics import structural_similarity

        return float(structural_similarity(target, pred, data_range=data_range))
    except Exception:
        pass

    # Pure-numpy global SSIM (single window over the whole volume).
    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    mu_p, mu_t = p.mean(), t.mean()
    # Population variances/covariance (ddof=0), matching the windowed-SSIM convention
    # when the window spans the full array.
    var_p = float(np.mean((p - mu_p) ** 2))
    var_t = float(np.mean((t - mu_t) ** 2))
    cov = float(np.mean((p - mu_p) * (t - mu_t)))
    numerator = (2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)
    denominator = (mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2)
    if denominator < 1e-300:
        return 0.0
    return float(numerator / denominator)


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute regression metrics between two volumes (same space).

    Returns psnr, pearson, mse, ssim, nrmse and mae. SSIM is a global structural
    similarity (skimage if available, else a numpy mean/variance/covariance fallback).
    """
    pred_flat = pred.astype(np.float64).ravel()
    target_flat = target.astype(np.float64).ravel()
    diff = pred_flat - target_flat
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))

    # Pearson correlation (guard against zero-variance volumes).
    ps, ts = pred_flat.std(), target_flat.std()
    if ps < 1e-12 or ts < 1e-12:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(pred_flat, target_flat)[0, 1])

    # PSNR relative to the target's dynamic range (data is z-scored, so range is small).
    data_range = float(target_flat.max() - target_flat.min())
    if mse < 1e-12 or data_range < 1e-12:
        psnr = float("inf") if mse < 1e-12 else 0.0
    else:
        psnr = float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))

    # Normalized RMSE (by the target's dynamic range).
    rmse = float(np.sqrt(mse))
    nrmse = 0.0 if data_range < 1e-12 else float(rmse / data_range)

    ssim = _global_ssim(pred_flat, target_flat, data_range)

    return {
        "psnr": psnr,
        "pearson": pearson,
        "mse": mse,
        "ssim": ssim,
        "nrmse": nrmse,
        "mae": mae,
    }


def per_z_intensity_profile(volume: np.ndarray) -> np.ndarray:
    """Mean intensity per Z slice (mean over all non-Z axes; Z is ``axis=0``)."""
    arr = np.asarray(volume, dtype=np.float64)
    if arr.ndim == 1:
        return arr.copy()
    axes = tuple(range(1, arr.ndim))
    return arr.mean(axis=axes)


def z_attenuation_profiles(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-Z mean intensity for ``pred`` and ``target`` plus their ratio.

    The pred/target ratio over Z surfaces fluorescence z-attenuation. The ratio is
    pred_mean / target_mean with a small epsilon guard against zero-mean slices.
    """
    pred_z = per_z_intensity_profile(pred)
    target_z = per_z_intensity_profile(target)
    eps = 1e-12
    ratio = pred_z / np.where(np.abs(target_z) < eps, eps, target_z)
    return pred_z, target_z, ratio


def write_z_profile_csv(rows: list[tuple], path: Path) -> Path:
    """Write per-Z intensity profile rows.

    Columns: ``volume, z, target_mean, pred_mean, ratio``. Each row is a tuple in that
    order. Uses ``lineterminator="\\n"`` per repo LF policy.
    """
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")  # LF-only per repo policy
        writer.writerow(["volume", "z", "target_mean", "pred_mean", "ratio"])
        for row in rows:
            writer.writerow(list(row))
    logger.info("Wrote label-free z-profile to %s", path)
    return path


def plot_z_profiles(rows: list[tuple], path: Path) -> Path | None:  # pragma: no cover - plotting
    """Plot per-Z mean intensity (target vs pred) for each volume; best-effort.

    ``rows`` is the same ``(volume, z, target_mean, pred_mean, ratio)`` shape written by
    ``write_z_profile_csv``. Returns the written path or None if matplotlib is missing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        logger.warning("matplotlib unavailable; skipping z-profile plot")
        return None

    if not rows:
        return None

    by_volume: dict[str, list[tuple]] = {}
    for row in rows:
        by_volume.setdefault(str(row[0]), []).append(row)

    fig, ax = plt.subplots(figsize=(7, 5))
    for vol, vol_rows in by_volume.items():
        vol_rows = sorted(vol_rows, key=lambda r: int(r[1]))
        zs = [int(r[1]) for r in vol_rows]
        target = [float(r[2]) for r in vol_rows]
        pred = [float(r[3]) for r in vol_rows]
        ax.plot(zs, target, "-", label=f"{vol} target")
        ax.plot(zs, pred, "--", label=f"{vol} pred")
    ax.set_xlabel("Z slice")
    ax.set_ylabel("Mean intensity (z-scored)")
    ax.set_title("Label-free fluorescence z-attenuation: target vs pred")
    ax.legend(fontsize="x-small", ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Wrote label-free z-profile plot to %s", path)
    return path


def evaluate_labelfree(
    model,
    test_pairs: list[LFSourcePair],
    *,
    roi_size: tuple[int, int, int],
    overlap: float,
    sw_batch_size: int,
    mode: str,
    device,
    use_amp: bool,
    out_dir: Path | None = None,
) -> dict[str, float]:  # pragma: no cover - requires torch + GPU
    """Run sliding-window inference on held-out volumes; return mean regression metrics.

    When ``out_dir`` is given, also writes ``z_profile.csv`` + ``z_profile.png`` with
    per-Z mean intensity (target vs pred) aggregated across the test volumes, surfacing
    fluorescence z-attenuation. Default (``out_dir=None``) writes nothing.
    """
    import torch

    from bfs2.preprocessing.label_free_prediction import _sliding_window_inference

    if not test_pairs:
        return {}

    model.eval()
    per_volume: list[dict[str, float]] = []
    z_rows: list[tuple] = []
    for pair in test_pairs:
        x = load_lf_input(pair)  # (Z, Y, X), or (C, Z, Y, X) with temporal context
        y = zscore(_load_volume(pair.target_path))
        tensor = torch.from_numpy(x if x.ndim == 4 else x[None])[None].to(device)  # (1, C, Z, Y, X)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = _sliding_window_inference(
                    inputs=tensor,
                    roi_size=list(roi_size),
                    predictor=lambda t, **_kw: model(t),
                    overlap=overlap,
                    sw_batch_size=sw_batch_size,
                    mode=mode,
                )
        pred = out[0, 0].float().cpu().numpy()
        per_volume.append(regression_metrics(pred, y))
        if out_dir is not None:
            pred_z, target_z, ratio = z_attenuation_profiles(pred, y)
            for z in range(target_z.shape[0]):
                z_rows.append((pair.stem, z, float(target_z[z]), float(pred_z[z]), float(ratio[z])))

    if out_dir is not None and z_rows:
        out_dir = Path(out_dir)
        write_z_profile_csv(z_rows, out_dir / "z_profile.csv")
        plot_z_profiles(z_rows, out_dir / "z_profile.png")

    # Average each metric across volumes (ignore non-finite PSNR from perfect fits).
    keys = ("psnr", "pearson", "mse", "ssim", "nrmse", "mae")
    means: dict[str, float] = {}
    for k in keys:
        raw = [m[k] for m in per_volume]
        finite = [v for v in raw if np.isfinite(v)]
        if finite:
            means[k] = float(np.mean(finite))
        elif raw and all(v == float("inf") for v in raw):
            # All volumes were perfect fits (mse==0) -> PSNR is genuinely infinite.
            means[k] = float("inf")
        else:
            means[k] = 0.0
    logger.info("Held-out label-free metrics (%d vol): %s", len(per_volume), means)
    return means
