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


_MODE_LABELS = {"slice": "2D slice", "volume": "3D volume"}


def plot_eval_metrics(eval_metrics: dict[str, dict[str, float]], path: Path) -> Path | None:
    """Render the AP-vs-IoU-threshold curve (Cellpose-paper style), 2D slice and 3D
    volume on the same axes. The datapoints are also in ``eval_metrics.csv``. None on failure."""
    if not eval_metrics_rows(eval_metrics):
        return None
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        all_thr = sorted({float(t) for by in eval_metrics.values() for t in by})
        for mode in sorted(eval_metrics):
            pts = sorted((float(t), float(ap)) for t, ap in eval_metrics[mode].items())
            xs = [t for t, _ in pts]
            ys = [ap for _, ap in pts]
            ax.plot(xs, ys, "o-", label=_MODE_LABELS.get(mode, mode))
        ax.set_xlabel("IoU threshold")
        ax.set_ylabel("average precision")
        # Start the x-axis at the lowest evaluated threshold (no data below it, e.g. 0.5).
        lo = min(all_thr) if all_thr else 0.5
        ax.set_xlim(lo - 0.025, max(all_thr + [1.0]))
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.set_title("Cellpose fine-tuning AP vs IoU threshold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render eval-metrics plot: %s", e)
        return None


def build_training_command(request) -> str:
    """Reconstruct the exact headless ``bfs train`` command from a TrainingRequest.

    Links a fine-tuned model to its training recipe so runs from different base weights
    are reproducible/comparable. Boolean and list flags are only emitted when meaningful.
    """
    import shlex

    def q(value) -> str:
        return shlex.quote(str(value))

    flags: list[tuple[str, object]] = [
        ("dataset-dirs", ",".join(str(d) for d in request.dataset_dirs)),
        ("output-dir", request.output_dir),
        ("compartment", request.compartment),
        *([("masks-dir", request.masks_dir)] if getattr(request, "masks_dir", None) else []),
        ("base-model", request.base_model),
        ("model-name", request.model_name),
        ("mask-suffix", request.mask_suffix),
        ("image-suffix", request.image_suffix),
        ("nuclei-suffix", request.nuclei_suffix),
        ("cell-suffix", request.cell_suffix),
        ("anisotropy", request.anisotropy),
        ("planes", ",".join(request.planes)),
        ("crop-size", request.crop_size),
        ("min-objects-per-slice", request.min_objects_per_slice),
        ("max-objects-per-slice", request.max_objects_per_slice),
        ("nimg-per-volume", request.nimg_per_volume),
        ("total-slices", request.total_slices),
        ("frac-xy", request.frac_xy),
        ("frac-yz", request.frac_yz),
        ("frac-xz", request.frac_xz),
        ("test-split", request.test_split),
        ("eval-mode", request.eval_mode),
        ("eval-batch-size", request.eval_batch_size),
        ("eval-max-slices", request.eval_max_slices),
        ("eval-max-volumes", request.eval_max_volumes),
        ("voxel-z-um", request.voxel_z_um),
        ("n-epochs", request.n_epochs),
        ("learning-rate", request.learning_rate),
        ("weight-decay", request.weight_decay),
        ("batch-size", request.batch_size),
        ("channel", request.channel if request.channel is not None else -1),
        ("training-gpu-device", request.gpu_device),
        ("seed", request.seed),
    ]
    parts = ["bfs", "train"]
    for name, value in flags:
        parts.append(f"--{name} {q(value)}")
    if request.eval_resample:
        parts.append("--eval-resample")
    if getattr(request, "save_eval_masks", False):
        parts.append("--save-eval-masks")
    if getattr(request, "save_iou_masks", False):
        parts.append("--save-iou-masks")
    if getattr(request, "save_cnr_masks", False):
        parts.append("--save-cnr-masks")
    if getattr(request, "eval_gpu_devices", None):
        parts.append(f"--eval-gpu-devices {q(','.join(str(d) for d in request.eval_gpu_devices))}")
    parts.append("--gpu" if request.use_gpu else "--gpu=False")
    return " ".join(parts)


def write_training_command(request, path: Path) -> Path:
    """Write the exact headless training command to ``path`` (model <-> recipe link)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Exact headless command that produced this fine-tuned model (recipe link).\n"
        f"{build_training_command(request)}\n"
    )
    logger.info("Wrote training command to %s", path)
    return path
