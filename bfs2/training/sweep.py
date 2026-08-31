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

import contextlib
import queue
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _metric_col(df: pd.DataFrame) -> str | None:
    """Return the AP column to rank base models by (volume preferred over slice)."""
    for col in ("ap_volume", "ap_slice"):
        if col in df.columns and df[col].notna().any():
            return col
    return None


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


class DeviceLease:
    """Hand each concurrent run a device that is *actually* free.

    Replaces a static ``devices[i % len(devices)]`` assignment. That mapping is
    fixed before anything starts, so it is only one-run-per-GPU while every run
    takes the same time. When they do not, the pool frees a worker slot and the
    next run begins on its precomputed device — which may still be busy — while
    another card sits idle.

    Measured cost of getting this wrong: a 4-model comparison put ``cpdino``
    (a 20 h run) and ``cpsam`` on the same card because both drew index 1, and
    they exhausted its 47.8 GB. Two of the four models were lost to CUDA OOM at
    the ~15 h mark, and the other GPU was idle for the two hours it took to
    fail.

    Leasing instead makes the device follow availability: a run takes a free
    device when it *starts* and returns it when it finishes.
    """

    def __init__(self, devices: list[int]) -> None:
        # A repeated id would put two entries for one card in the pool, so two
        # workers could hold it at once -- the exact collision this class exists
        # to prevent, reintroduced silently. It is reachable: parse_gpu_devices
        # ("0,0") returns [0, 0], so `--gpu-devices 0,0` lands here.
        if len(devices) != len(set(devices)):
            raise ValueError(
                f"Invalid GPU device list {devices!r}: each GPU id must occur once, "
                f"since one run at a time leases each device. Remove the duplicates."
            )
        # No devices configured means CPU or a single implicit device 0; hand
        # out 0 without bounding concurrency, which is the old behaviour.
        self._unbounded = not devices
        self._free: queue.SimpleQueue = queue.SimpleQueue()
        for device in devices:
            self._free.put(device)

    @contextlib.contextmanager
    def lease(self) -> Iterator[int]:
        """Block until a device is free, yield it, then return it to the pool."""
        if self._unbounded:
            yield 0
            return
        device = self._free.get()
        try:
            yield device
        finally:
            self._free.put(device)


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
    leases = DeviceLease(devices)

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
        with leases.lease() as device:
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


def _safe_model_name(model: str) -> str:
    """Sanitize a base-model name (or custom path) into a filesystem-safe token.

    Custom base models can be paths; keep only the final component, then map any
    character outside ``[A-Za-z0-9._-]`` to ``_`` so it is safe as a directory and
    Cellpose ``model_name``.
    """
    stem = Path(str(model)).name or "model"
    return re.sub(r"[^0-9A-Za-z._-]", "_", stem)


def summarize_model_comparison(records: list[dict]) -> pd.DataFrame:
    """Build the model-comparison frame, sorted by AP descending (best first)."""
    if not records:
        return pd.DataFrame(columns=["base_model"])
    df = pd.DataFrame(records)
    metric_col = _metric_col(df)
    if metric_col is not None:
        df = df.sort_values(metric_col, ascending=False, na_position="last").reset_index(drop=True)
    return df


def best_base_model(df: pd.DataFrame) -> tuple[str, str, float] | None:
    """Return ``(base_model, metric_col, value)`` for the top-AP row, or None.

    Picks ``ap_volume`` over ``ap_slice`` when present; returns None when there is no
    AP metric or no finite values to rank by.
    """
    if df.empty or "base_model" not in df.columns:
        return None
    metric_col = _metric_col(df)
    if metric_col is None:
        return None
    top = df.loc[df[metric_col].idxmax()]
    return str(top["base_model"]), metric_col, float(top[metric_col])


def plot_model_loss_curves(curves: list[tuple[str, list[float], list[float]]], out_dir: Path) -> Path | None:
    """Overlay each base model's train/test fine-tuning loss curve in one PNG.

    ``curves`` is ``(label, train_losses, test_losses)`` per model; train loss is drawn
    solid and test loss dashed in the same color. Returns the PNG path, or None when
    there is nothing to plot or plotting is unavailable (never raises).
    """
    valid = [(label, tr, te) for (label, tr, te) in curves if tr]
    if not valid:
        return None
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_dir.mkdir(parents=True, exist_ok=True)
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, (label, tr, te) in enumerate(valid):
            color = cmap(i % 10)
            ax.plot(range(1, len(tr) + 1), tr, "-", color=color, label=f"{label} (train)")
            # Plot only real eval-epoch test points (cellpose leaves 0.0 between them).
            te_pts = [(j + 1, v) for j, v in enumerate(te or []) if v > 0]
            if te_pts:
                ax.plot([x for x, _ in te_pts], [y for _, y in te_pts], "--o", color=color, label=f"{label} (test)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("Fine-tuning loss by base model")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = out_dir / "loss_curve_comparison.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render model loss comparison: %s", e)
        return None


def run_model_comparison(
    request,
    base_models: list[str],
    output_root: Path,
    gpu_devices: list[int] | None = None,
    metric_threshold: float = 0.5,
) -> pd.DataFrame:  # pragma: no cover - requires cellpose + GPU
    """Fine-tune several base models on one shared training set and compare them.

    Stages the dataset once, then fine-tunes each base model on that identical staging
    with the same hyperparameters, distributing the independent runs round-robin across
    ``gpu_devices``. Records AP at ``metric_threshold`` (per eval mode) plus final
    losses, writes ``model_sweep_results.csv`` sorted best-first, logs the winning base
    model, and overlays the per-model loss curves in ``loss_curve_comparison.png``.
    """
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    import tifffile

    from bfs2.training.trainer import builtin_cellpose_model_names, finetune, prepare_staging, resolve_base_model
    from bfs2.utils.gpu_scheduler import bind_gpu_device

    models_list = [m for m in base_models if m]
    if not models_list:
        logger.warning("No base models supplied for comparison.")
        return pd.DataFrame()

    # Validate every name up front so a typo fails before the expensive staging.
    known = builtin_cellpose_model_names()
    for model in models_list:
        resolve_base_model(model, known)

    output_root.mkdir(parents=True, exist_ok=True)
    staging = prepare_staging(request, output_root / "_full")

    # The staged training set is identical for every model, so count objects once.
    n_train_objects = 0
    for mask_path in sorted(staging.train_dir.glob(f"*{staging.mask_filter}")):
        n_train_objects += int(np.asarray(tifffile.imread(str(mask_path))).max())

    devices = gpu_devices or [request.gpu_device]
    leases = DeviceLease(devices)

    def _one(i: int, model: str) -> tuple[dict, tuple[str, list[float], list[float]]]:
        safe = _safe_model_name(model)
        model_dir = output_root / f"model_{safe}"
        # Leased, not precomputed: models finish at very different rates (cpdino
        # took 3x cpdino-vitb), so a static index->device map put a starting run
        # on a card another run was still holding. Each run evaluates on its OWN
        # leased device (eval_gpu_devices=[device]) for the same reason.
        with leases.lease() as device:
            return _run_one_model(i, model, safe, model_dir, device)

    def _run_one_model(
        i: int, model: str, safe: str, model_dir: Path, device: int
    ) -> tuple[dict, tuple[str, list[float], list[float]]]:
        model_request = replace(
            request,
            base_model=model,
            gpu_device=device,
            eval_gpu_devices=[device],
            model_name=f"{request.model_name}_{safe}",
        )
        base_row: dict[str, object] = {
            "base_model": model,
            "n_train_images": staging.n_train_slices,
            "n_train_objects": n_train_objects,
            "gpu_device": device,
        }
        # Save the per-model training recipe up front (even if the run later fails) so
        # every fine-tuned model can be reproduced/verified — the comparison calls
        # finetune directly and bypasses run_training's recipe writer.
        from bfs2.training.reporting import write_training_command

        write_training_command(model_request, model_dir / "training_command.txt")
        try:
            with bind_gpu_device(device):
                outcome = finetune(model_request, staging, model_dir)
        except Exception as e:
            # One base model failing (e.g. cpdino without dinov3 installed) must not abort
            # the whole comparison — record the error and keep the other models' results.
            logger.error("Base model %r failed; skipping: %s", model, e)
            base_row.update(error=str(e).splitlines()[0][:300], final_train_loss=None, final_test_loss=None)
            return base_row, (model, [], [])

        # Cellpose leaves test loss at 0.0 between eval epochs, so the last array slot is
        # usually 0; report the last REAL (non-zero) eval-epoch test loss instead.
        nonzero_test = [v for v in (outcome.test_losses or []) if v > 0]
        base_row.update(
            final_train_loss=outcome.train_losses[-1] if outcome.train_losses else None,
            final_test_loss=nonzero_test[-1] if nonzero_test else None,
        )
        for mode, by_threshold in outcome.eval_metrics.items():
            # Keep ap_{mode} (at metric_threshold) for ranking; add every swept threshold.
            base_row[f"ap_{mode}"] = by_threshold.get(str(metric_threshold))
            for thr, ap in by_threshold.items():
                base_row[f"ap_{mode}_{thr}"] = ap
        # finetune() returns metrics but only run_training() writes the per-run AP CSV/plot;
        # the comparison calls finetune directly, so write them here per model.
        if outcome.eval_metrics:
            from bfs2.training.reporting import plot_eval_metrics, write_eval_metrics_csv

            write_eval_metrics_csv(outcome.eval_metrics, model_dir / "eval_metrics.csv")
            plot_eval_metrics(outcome.eval_metrics, model_dir / "eval_metrics.png")
        return base_row, (model, outcome.train_losses, outcome.test_losses)

    max_workers = max(1, len(devices))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(lambda args: _one(*args), list(enumerate(models_list))))
    else:
        results = [_one(i, model) for i, model in enumerate(models_list)]

    records = [row for row, _ in results]
    curves = [curve for _, curve in results]

    df = summarize_model_comparison(records)
    write_sweep_results_csv(df, output_root / "model_sweep_results.csv")

    best = best_base_model(df)
    if best is not None:
        winner, metric_col, value = best
        logger.info("Best base model: %s (%s@%.2f = %.4f)", winner, metric_col, metric_threshold, value)

    plot_model_loss_curves(curves, output_root)
    return df
