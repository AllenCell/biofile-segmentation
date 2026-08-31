"""
Human- and machine-readable run report for the label-free tiled trainer.

The GPU-resident tiled trainer (:mod:`bfs2.training.labelfree_trainer`) accumulates
per-stack tile statistics and per-epoch losses while it runs; after training it hands
those off here to emit a matched pair of artifacts:

- ``training_report.md`` — the human summary (stacks used, z-slices/tiles per stack,
  crops per epoch, oversample target vs achieved, plateau epoch + crops/stacks seen at
  plateau, early-stop status, final epoch, and a compact train/test loss table).
- ``training_report.json`` — the machine-readable twin (round-trips the dataclasses).

Pure assembly only: no GPU, no clock, no I/O beyond the two writes. Timestamps (if any)
are stamped by the caller and passed in via the report fields. Files are written with LF
line endings regardless of platform.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class StackStat:
    """Per-stack tiling stats accumulated during training."""

    stem: str
    n_z_slices: int
    n_tiles: int  # raw tile grid from tile_starts (need not be a multiple of batch_size)
    n_oversample_tiles: int
    # Tiles actually trained/epoch (a multiple of batch_size only when drop_partial is enabled --
    # it is disabled on CPU/eager + DataParallel paths). ``None`` means "not recorded" and falls
    # back to n_tiles for display; a real 0 (a <1-batch stack that trained nothing) is preserved.
    n_trained_tiles: int | None = None


@dataclass
class LFRunReport:
    """Full record of a label-free training run (fed to :func:`write_run_report`)."""

    n_stacks: int
    stacks: list[StackStat]
    roi: tuple[int, int, int]
    tile_overlap: float
    crops_per_epoch: int
    oversample_fraction_target: float
    oversample_fraction_achieved: float
    n_epochs_run: int
    early_stopped: bool
    plateau_epoch: int | None
    crops_seen_total: int
    crops_seen_at_plateau: int
    stacks_seen_per_epoch: int
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    n_rejected_cnr: int = 0  # crops dropped by the low-CNR gate (0 when the gate is off)
    cnr_gate_csv: str | None = None  # per-crop CNR report path (when the gate ran)
    total_runtime_s: float = 0.0  # wall-clock seconds spent in the epoch loop
    per_epoch_s: list[float] = field(default_factory=list)  # wall-clock seconds per completed epoch
    checkpoint_name: str | None = None  # saved checkpoint filename (carries the run + epoch)
    checkpoint_is_best: bool = True  # False == final-epoch weights (no held-out set to select on)


def _loss_table(train_losses: list[float], test_losses: list[float]) -> list[str]:
    """Build a compact ``epoch | train | test`` markdown table (1-based epochs)."""
    n = max(len(train_losses), len(test_losses))
    lines = ["| epoch | train loss | test loss |", "| --- | --- | --- |"]
    for i in range(n):
        train = f"{train_losses[i]:.4f}" if i < len(train_losses) else ""
        # NaN test loss marks an epoch skipped by eval_every_n_epochs; show a dash, not "nan".
        if i < len(test_losses) and test_losses[i] == test_losses[i]:
            test = f"{test_losses[i]:.4f}"
        elif i < len(test_losses):
            test = "—"
        else:
            test = ""
        lines.append(f"| {i + 1} | {train} | {test} |")
    return lines


def _mean_epoch_s(per_epoch_s: list[float]) -> float:
    """Mean wall-clock seconds per completed epoch (0.0 when no epochs ran)."""
    return sum(per_epoch_s) / len(per_epoch_s) if per_epoch_s else 0.0


def _median_epoch_s(per_epoch_s: list[float]) -> float:
    """Median wall-clock seconds per completed epoch (0.0 when no epochs ran)."""
    if not per_epoch_s:
        return 0.0
    s = sorted(per_epoch_s)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def render_run_report_md(report: LFRunReport) -> str:
    """Render the human-readable training report markdown (LF newlines)."""
    r = report
    plateau = "n/a" if r.plateau_epoch is None else str(r.plateau_epoch)
    lines: list[str] = [
        "# Label-Free Training Run Report",
        "",
        "## Dataset",
        f"- Stacks used: {r.n_stacks}",
        f"- ROI (z, y, x): {r.roi[0]} x {r.roi[1]} x {r.roi[2]}",
        f"- Tile overlap: {r.tile_overlap:g}",
        f"- Total crops per epoch: {r.crops_per_epoch}",
        f"- Stacks seen per epoch: {r.stacks_seen_per_epoch}",
        "",
        "### Per-stack z-slices and tiles (crops)",
        "`tiles` = raw tile grid; `trained/epoch` = tiles actually trained per epoch",
        "(when drop_partial is enabled -- compiled GPU path -- the trailing partial batch is dropped per",
        "stack so every batch is `batch_size` and torch.compile stays warm; CPU/eager + DataParallel keep it).",
        "| stack | z-slices | tiles (crops) | trained/epoch | oversample tiles |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in r.stacks:
        # None == "not recorded" -> show the raw tile grid; a real 0 (a <1-batch stack that trained
        # nothing under drop_partial) is preserved instead of being masked by the raw tile count.
        trained = s.n_tiles if s.n_trained_tiles is None else s.n_trained_tiles
        lines.append(f"| {s.stem} | {s.n_z_slices} | {s.n_tiles} | {trained} | {s.n_oversample_tiles} |")
    if r.n_rejected_cnr or r.cnr_gate_csv:
        lines += [
            "",
            "### Low-CNR crop gate",
            f"- Crops rejected (attenuated high-z): {r.n_rejected_cnr}",
            f"- Per-crop report: {r.cnr_gate_csv or 'n/a'}",
        ]
    lines += [
        "",
        "## Oversampling",
        f"- Target non-interphase fraction: {r.oversample_fraction_target:.3f}",
        f"- Achieved non-interphase fraction: {r.oversample_fraction_achieved:.3f}",
        "",
        "## Checkpoint",
        f"- File: {r.checkpoint_name or 'n/a'}",
        # Which epoch's weights the file holds. The trainer restores the best test-loss epoch
        # before saving, so this is usually NOT the final epoch and not any snapshots/ file.
        f"- Weights: {'best test loss, epoch ' + plateau if r.checkpoint_is_best else 'final epoch ' + str(r.n_epochs_run) + ' (no held-out set to select on)'}",
        "",
        "## Convergence",
        f"- Plateau epoch (best test loss): {plateau}",
        f"- Crops seen at plateau: {r.crops_seen_at_plateau}",
        f"- Stacks seen at plateau: {r.stacks_seen_per_epoch * (r.plateau_epoch or 0)}",
        f"- Crops seen total: {r.crops_seen_total}",
        f"- Early stopped: {'yes' if r.early_stopped else 'no'}",
        f"- Final epoch: {r.n_epochs_run}",
        "",
        "## Timing",
        f"- Total runtime: {r.total_runtime_s:.1f} s",
        f"- Seconds per epoch (mean / median): "
        f"{_mean_epoch_s(r.per_epoch_s):.1f} / {_median_epoch_s(r.per_epoch_s):.1f} "
        f"({len(r.per_epoch_s)} epoch(s) timed)",
        "",
        "## Loss table",
        *_loss_table(r.train_losses, r.test_losses),
        "",
    ]
    return "\n".join(lines)


def write_run_report(report: LFRunReport, out_dir: Path) -> tuple[Path, Path]:
    """Write ``training_report.md`` + ``training_report.json`` to ``out_dir``.

    The markdown is the human summary; the JSON is its machine-readable twin (round-trips
    the dataclasses). Both are written with LF line endings. Returns ``(md_path, json_path)``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "training_report.md"
    json_path = out_dir / "training_report.json"

    md_path.write_text(render_run_report_md(report), encoding="utf-8", newline="\n")
    json_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    logger.info("Wrote training run report to %s and %s", md_path, json_path)
    return md_path, json_path
