"""
Base-model selection for label-free (brightfield -> fluorescence) fine-tuning.

The analog of the Cellpose ``cpsam``/``cpsam_v2``/``dino`` comparison: fine-tune the
same recipe from several candidate starting points (e.g. from ``acm_v2``, from ``anm``,
or from scratch) against the same volume-level train/test split, then rank the
candidates by held-out regression quality (Pearson/SSIM/MSE...). This gives an
empirical way to pick the best base checkpoint for a given target.

Each candidate trains independently, so the per-candidate runs are distributed across
GPUs round-robin (one run per device) via a ``ThreadPoolExecutor`` and a torch-only
device bind (``torch.cuda.device``) — the training path stays PyTorch-only and never
imports CuPy (which would poison cuBLAS on Windows + Blackwell).

The summarize/ranking/report helpers are pure and unit-tested; the per-candidate
training (:func:`run_labelfree_selection`) requires torch + GPU and is marked
``# pragma: no cover``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Regression metrics surfaced per candidate (in display order). Newer metrics
# (ssim/nrmse/mae) may not be present for every checkpoint — summarize uses .get().
SELECTION_METRICS = ("psnr", "pearson", "ssim", "mse", "nrmse", "mae")

SELECTION_COLUMNS = [
    "model",
    "base_ckpt",
    "from_scratch",
    "n_train_volumes",
    "n_test_volumes",
    *SELECTION_METRICS,
]


def assign_devices(n_runs: int, devices: list[int]) -> list[int]:
    """Round-robin assignment of ``n_runs`` runs to GPU devices."""
    if not devices:
        return [0] * n_runs
    return [devices[i % len(devices)] for i in range(n_runs)]


def default_candidates(
    nuclei_ckpt: Path | None,
    cell_ckpt: Path | None,
    include_scratch: bool = True,
) -> list[dict]:
    """Build a default candidate list from the released nuclei/cell checkpoints.

    Candidates are primarily caller-provided; this is a convenience for the common
    "compare acm_v2 vs anm vs scratch" selection. Only checkpoints that are provided
    (non-None) are included.
    """
    candidates: list[dict] = []
    if cell_ckpt is not None:
        candidates.append({"name": "acm_v2", "base_ckpt": Path(cell_ckpt), "from_scratch": False})
    if nuclei_ckpt is not None:
        candidates.append({"name": "anm", "base_ckpt": Path(nuclei_ckpt), "from_scratch": False})
    if include_scratch:
        candidates.append({"name": "scratch", "base_ckpt": None, "from_scratch": True})
    return candidates


def _candidate_dirname(name: str) -> str:
    """Sanitize a candidate name into a filesystem-safe subdirectory component."""
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name).strip())
    return safe or "candidate"


def summarize_selection(records: list[dict], criterion: str = "pearson") -> pd.DataFrame:
    """Build the model-selection frame, ranked by held-out quality.

    Each record is one candidate's result (``model``, ``base_ckpt``, ``from_scratch``,
    volume counts and the regression metrics). The frame is ranked by ``criterion``
    (default Pearson, descending), tie-breaking on higher SSIM then lower MSE, and a
    1-based ``rank`` column plus a ``best`` boolean are added.
    """
    if not records:
        return pd.DataFrame(columns=[*SELECTION_COLUMNS, "rank", "best"])

    df = pd.DataFrame(records)
    # Guarantee every expected column exists (missing metrics -> NaN).
    for col in SELECTION_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[SELECTION_COLUMNS].copy()

    if criterion not in df.columns:
        criterion = "pearson"

    # Best = highest criterion (pearson), tie-break highest ssim, then lowest mse.
    # Sort with ascending flags matching "better"; NaNs sort last in all cases.
    df = df.sort_values(
        by=[criterion, "ssim", "mse"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    df["rank"] = range(1, len(df) + 1)
    df["best"] = df["rank"] == 1
    return df


def write_selection_report(df: pd.DataFrame, output_root: Path) -> tuple[Path, Path | None]:
    """Write ``model_selection.csv`` and a grouped Pearson/SSIM bar chart.

    Returns ``(csv_path, plot_path)``; ``plot_path`` is None when plotting is
    unavailable or the frame is empty.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "model_selection.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")  # LF-only per repo policy
    logger.info("Wrote model selection (%d candidate(s)) to %s", len(df), csv_path)

    plot_path = _plot_selection(df, output_root / "model_selection.png")
    return csv_path, plot_path


def _plot_selection(df: pd.DataFrame, path: Path) -> Path | None:
    """Render a grouped Pearson/SSIM-per-model bar chart. None on failure/empty."""
    if df.empty or "model" not in df.columns:
        return None
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        models = [str(m) for m in df["model"].tolist()]
        x = np.arange(len(models))
        width = 0.35
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models)), 4))
        for offset, metric in ((-width / 2, "pearson"), (width / 2, "ssim")):
            if metric not in df.columns:
                continue
            vals = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
            ax.bar(x + offset, np.nan_to_num(vals), width, label=metric)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylabel("score")
        ax.set_title("Label-free model selection: Pearson / SSIM per base model")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render model-selection plot: %s", e)
        return None


def run_labelfree_selection(
    request,
    candidates: list[dict],
    output_root: Path,
    gpu_devices: list[int] | None = None,
    criterion: str = "pearson",
) -> pd.DataFrame:  # pragma: no cover - requires torch + GPU
    """Fine-tune each candidate base model and rank them by held-out quality.

    For each candidate ``{"name", "base_ckpt", "from_scratch"}``, a per-candidate request
    is derived (``base_ckpt``/``from_scratch``/``gpu_device``/``model_name`` and a
    per-candidate ``output_dir``), then :func:`prepare_lf_staging` +
    :func:`finetune_labelfree` are run and the volume-level eval metrics collected.
    Independent candidate runs are distributed round-robin across ``gpu_devices``.
    """
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from dataclasses import replace

    import torch

    from bfs2.training.labelfree_recipe import export_training_recipe
    from bfs2.training.labelfree_seg_eval import run_training_seg_eval
    from bfs2.training.labelfree_trainer import finetune_labelfree, prepare_lf_staging

    if not candidates:
        logger.warning("run_labelfree_selection called with no candidates.")
        return summarize_selection([], criterion=criterion)

    output_root.mkdir(parents=True, exist_ok=True)
    devices = gpu_devices or [request.gpu_device]
    device_for = assign_devices(len(candidates), devices)

    def _one(i: int, candidate: dict) -> dict:
        name = str(candidate["name"])
        base_ckpt = candidate.get("base_ckpt")
        base_ckpt = Path(base_ckpt) if base_ckpt is not None else None
        from_scratch = bool(candidate.get("from_scratch", base_ckpt is None))
        device = device_for[i]
        cand_dir = output_root / _candidate_dirname(name)

        cand_request = replace(
            request,
            base_ckpt=base_ckpt,
            from_scratch=from_scratch,
            model_name=f"{request.model_name}__{name}",
            gpu_device=device,
            output_dir=cand_dir,
        )
        staging = prepare_lf_staging(cand_request, cand_dir)
        # Reproducibility record for this candidate: recipe.md + run.sh with the exact,
        # copy-pasteable `bfs train_labelfree` command (per-candidate base_ckpt/from_scratch).
        # Written before training so a crashed candidate still documents what was run.
        try:
            export_training_recipe(cand_request, cand_dir, extra={"selection_candidate": name})
        except Exception as exc:  # noqa: BLE001 — recipe is best-effort provenance
            logger.warning("Could not export recipe for candidate %s: %s", name, exc)
        # Torch-only device bind — never bfs2.utils.gpu_scheduler, which imports CuPy and
        # poisons PyTorch's cuBLAS on Windows + Blackwell. torch.cuda.device restores the
        # previous device on exit (same contract as the old binder, no CuPy).
        device_ctx = torch.cuda.device(device) if torch.cuda.is_available() else nullcontext()
        with device_ctx:
            outcome = finetune_labelfree(cand_request, staging, cand_dir)
            # Same held-out validation bundle as `bfs train_labelfree` (accuracy_vs_iou,
            # volumetric_object_eval, depth/CNR, predicted stacks) so each ranked candidate
            # can be validated, not just compared on regression metrics. Best-effort.
            run_training_seg_eval(cand_request, staging, cand_dir)

        vol_metrics = outcome.eval_metrics.get("volume", {})
        row: dict[str, object] = {
            "model": name,
            "base_ckpt": str(base_ckpt) if base_ckpt is not None else "",
            "from_scratch": from_scratch,
            "n_train_volumes": len(staging.train_pairs),
            "n_test_volumes": len(staging.test_pairs),
        }
        for metric in SELECTION_METRICS:
            row[metric] = vol_metrics.get(metric)
        return row

    max_workers = max(1, len(devices))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            records = list(ex.map(lambda args: _one(*args), list(enumerate(candidates))))
    else:
        records = [_one(i, c) for i, c in enumerate(candidates)]

    df = summarize_selection(records, criterion=criterion)
    write_selection_report(df, output_root)
    return df
