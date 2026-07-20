"""
Learning-curve sweep for Cellpose fine-tuning.

Trains the same recipe at increasing training-set sizes against a fixed held-out eval
set, then plots accuracy (AP/IoU) versus the number of training images and the number of
training mask objects. This gives an empirical way to see where accuracy plateaus — i.e.
how many annotated masks are actually needed for a given target accuracy.

Because cellpose ``train_seg`` is single-GPU, the *independent* per-size runs are
distributed across GPUs (one run per device) via ``bfs2.utils.gpu_scheduler`` rather than
splitting a single training across GPUs.

The size/device/summary helpers are pure and unit-tested; the per-size training
(``run_sweep``) requires cellpose + GPU and is marked ``# pragma: no cover``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def compute_sweep_sizes(total: int, sizes: list[float]) -> list[int]:
    """Resolve sweep sizes to absolute slice counts.

    Each entry is a fraction in ``(0, 1]`` (of ``total``) or an absolute count ``> 1``.
    Results are clamped to ``[1, total]``, de-duplicated and sorted ascending.
    """
    if total <= 0:
        return []
    counts: set[int] = set()
    for s in sizes:
        if s <= 0:
            continue
        n = int(round(s * total)) if s <= 1 else int(round(s))
        counts.add(max(1, min(total, n)))
    return sorted(counts)


def assign_devices(n_runs: int, devices: list[int]) -> list[int]:
    """Round-robin assignment of ``n_runs`` runs to GPU devices."""
    if not devices:
        return [0] * n_runs
    return [devices[i % len(devices)] for i in range(n_runs)]


def summarize_sweep(records: list[dict]) -> pd.DataFrame:
    """Build the sweep results frame, sorted by training size."""
    if not records:
        return pd.DataFrame(columns=["n_train_images", "n_train_objects"])
    df = pd.DataFrame(records)
    sort_col = "n_train_images" if "n_train_images" in df.columns else df.columns[0]
    return df.sort_values(sort_col).reset_index(drop=True)


def plot_learning_curves(df: pd.DataFrame, out_dir: Path, metric_col: str) -> list[Path]:
    """Plot ``metric_col`` vs #training images and vs #training objects.

    Returns the saved PNG paths (empty list if plotting is unavailable or data is short).
    """
    if df.empty or metric_col not in df.columns:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for x_col, fname, xlabel in (
        ("n_train_images", "learning_curve_vs_images.png", "# training images"),
        ("n_train_objects", "learning_curve_vs_objects.png", "# training mask objects"),
    ):
        if x_col not in df.columns:
            continue
        out = _plot_curve(df[x_col].to_numpy(), df[metric_col].to_numpy(), out_dir / fname, xlabel, metric_col)
        if out:
            paths.append(out)
    return paths


def _plot_curve(x, y, path: Path, xlabel: str, ylabel: str) -> Path | None:
    """Render a single learning-curve PNG. None on failure."""
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = np.argsort(x)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(np.asarray(x)[order], np.asarray(y)[order], "o-")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        ax.set_title(f"Learning curve: {ylabel} vs {xlabel}")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render learning curve: %s", e)
        return None


def write_sweep_results_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the sweep results record CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Wrote sweep results (%d points) to %s", len(df), path)
    return path


def run_sweep(
    request,
    sizes: list[float],
    output_root: Path,
    gpu_devices: list[int] | None = None,
    metric_threshold: float = 0.5,
) -> pd.DataFrame:  # pragma: no cover - requires cellpose + GPU
    """Train at increasing sizes across GPUs and record the learning curve.

    Stages the full dataset once, then for each target size fine-tunes on a random subset
    of the staged training slices (eval set held fixed) and records AP at
    ``metric_threshold`` for the chosen eval mode. Independent runs are distributed
    round-robin across ``gpu_devices``.
    """
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from bfs2.training.trainer import StagingInfo, finetune, prepare_staging
    from bfs2.utils.gpu_scheduler import bind_gpu_device

    output_root.mkdir(parents=True, exist_ok=True)
    staging = prepare_staging(request, output_root / "_full")

    train_masks = sorted(staging.train_dir.glob(f"*{staging.mask_filter}"))
    total = len(train_masks)
    target_counts = compute_sweep_sizes(total, sizes)
    if not target_counts:
        logger.warning("Sweep produced no sizes (total train slices=%d).", total)
        return pd.DataFrame()

    devices = gpu_devices or [request.gpu_device]
    device_for = assign_devices(len(target_counts), devices)

    def _one(i: int, n_images: int) -> dict:
        # Per-run RNG so threaded runs are reproducible regardless of scheduling.
        local_rng = np.random.default_rng(request.seed + i)
        size_dir = output_root / f"size_{n_images:05d}"
        train_subdir = size_dir / "train"
        train_subdir.mkdir(parents=True, exist_ok=True)
        chosen = local_rng.choice(total, size=n_images, replace=False)
        n_objects = 0
        for j in sorted(chosen.tolist()):
            mask_path = train_masks[j]
            stem = mask_path.name[: -len(staging.mask_filter)]
            img_path = staging.train_dir / f"{stem}.tif"
            for src in (img_path, mask_path):
                dst = train_subdir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
            import tifffile

            n_objects += int(np.asarray(tifffile.imread(str(mask_path))).max())

        size_staging = StagingInfo(
            train_dir=train_subdir,
            test_dir=staging.test_dir,
            n_source_volumes=staging.n_source_volumes,
            n_train_volumes=staging.n_train_volumes,
            n_test_volumes=staging.n_test_volumes,
            n_train_slices=n_images,
            n_test_slices=staging.n_test_slices,
            mask_filter=staging.mask_filter,
            test_pairs=staging.test_pairs,
        )
        device = device_for[i]
        size_request = replace(request, gpu_device=device, model_name=f"{request.model_name}_n{n_images}")
        with bind_gpu_device(device):
            outcome = finetune(size_request, size_staging, size_dir)

        row: dict[str, object] = {"n_train_images": n_images, "n_train_objects": n_objects, "gpu_device": device}
        for mode, by_threshold in outcome.eval_metrics.items():
            row[f"ap_{mode}"] = by_threshold.get(str(metric_threshold))
        return row

    max_workers = max(1, len(devices))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            records = list(ex.map(lambda args: _one(*args), list(enumerate(target_counts))))
    else:
        records = [_one(i, n) for i, n in enumerate(target_counts)]

    df = summarize_sweep(records)
    write_sweep_results_csv(df, output_root / "sweep_results.csv")
    metric_col = "ap_volume" if "ap_volume" in df.columns else "ap_slice"
    if metric_col in df.columns:
        plot_learning_curves(df, output_root, metric_col)
    return df
