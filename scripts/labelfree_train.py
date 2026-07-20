#!/usr/bin/env python3
"""Orchestrate headless label-free training over processed BFS barcode projects.

Companion to ``scripts/fms_barcode_filelist.py`` and the ``/process-datasets`` skill:
once a barcode has been processed by ``bfs batch`` into a project folder, this tool
generates and runs the label-free fine-tuning added by PR #477 (``bfs
train_labelfree_select`` — fine-tune several base checkpoints on the same split and
rank them by PR #477's metrics: psnr/pearson/ssim/mse/nrmse/mae, tie-break SSIM→MSE).

It plans jobs for:
  * both compartments (``nuclei`` and ``cell``),
  * per-barcode models (one project each) AND a pooled model (all projects together),
and runs them locally (default) or emits the commands for a Beaker/cloud submission.

Training reads ``<project>/configs/processing_parameters.csv`` (channel indices) plus
``<project>/preprocessed/`` (brightfield input, fluorescence target), so this tool also
ensures the per-barcode params CSV is present under ``configs/`` (the FL-processing
record / single source of truth).

Base checkpoints — the label-free model zoo lives under ``models/labelfree/`` (git-ignored,
machine-local). For Nikon 40x WI plates (the FMS-issue datasets) the matching family is
``Nikon_40x_WI_case{1,2,3}/{nuclei,cell}/``. The prior experiment report
(``labelfree-finetune-nuclei`` docs; project ``Project_3.13_single tp_25%_488_40.6%_640``)
found ``case1`` (nuclei ``epoch_590.ckpt`` / cell ``epoch_707.ckpt``) the best init with a
plain ``--loss l1`` recipe; passing case1/2/3 lets ``train_labelfree_select`` re-rank them
(plus a from-scratch candidate) on each plate's own held-out split.

Example::

    ZOO=models/labelfree
    python scripts/labelfree_train.py \
        --projects '3500008771=/proj/3500008771,3500008806=/proj/3500008806' \
        --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,$ZOO/Nikon_40x_WI_case2/nuclei/epoch_1165.ckpt,$ZOO/Nikon_40x_WI_case3/nuclei/epoch_1219.ckpt" \
        --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case2/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case3/cell/epoch_707.ckpt" \
        --compartments nuclei,cell --scope both \
        --output-dir /training --gpu-devices 0,1 --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

COMPARTMENTS = ("nuclei", "cell")


@dataclass
class TrainJob:
    """One ``bfs train_labelfree_select`` invocation."""

    compartment: str  # nuclei | cell
    project_dirs: list[str]  # one (per-barcode) or many (pooled)
    ckpts: list[str]  # base checkpoints to fine-tune + rank
    model_name: str
    scope: str  # per-barcode | pooled
    barcode: str | None = None  # set for per-barcode jobs


# ---------------------------------------------------------------------------
# Pure planning / command building (unit-tested; no subprocess)
# ---------------------------------------------------------------------------


def plan_training_jobs(
    projects: dict[str, str],
    *,
    compartments: list[str],
    init_ckpts: dict[str, list[str]],
    scope: str = "both",
) -> list[TrainJob]:
    """Build the list of training jobs.

    ``projects`` maps barcode -> processed project folder. ``init_ckpts`` maps
    compartment -> list of base checkpoints to rank. ``scope`` is
    ``per-barcode`` | ``pooled`` | ``both``.
    """
    if not projects:
        raise ValueError("No projects given.")
    bad_comp = [c for c in compartments if c not in COMPARTMENTS]
    if bad_comp:
        raise ValueError(f"Unknown compartment(s) {bad_comp}; valid: {list(COMPARTMENTS)}.")
    if scope not in ("per-barcode", "pooled", "both"):
        raise ValueError(f"Unknown scope {scope!r}; valid: per-barcode | pooled | both.")

    jobs: list[TrainJob] = []
    for comp in compartments:
        ckpts = [c for c in init_ckpts.get(comp, []) if c]
        if not ckpts:
            raise ValueError(f"No base checkpoints (--init-{comp}) given for compartment {comp!r}.")
        if scope in ("per-barcode", "both"):
            for barcode, proj in projects.items():
                jobs.append(
                    TrainJob(
                        compartment=comp,
                        project_dirs=[proj],
                        ckpts=ckpts,
                        model_name=f"lf_select_{comp}_{barcode}",
                        scope="per-barcode",
                        barcode=barcode,
                    )
                )
        if scope in ("pooled", "both"):
            jobs.append(
                TrainJob(
                    compartment=comp,
                    project_dirs=list(projects.values()),
                    ckpts=ckpts,
                    model_name=f"lf_select_{comp}_pooled",
                    scope="pooled",
                )
            )
    return jobs


def build_select_command(
    job: TrainJob,
    *,
    output_dir: str,
    fl_source: str = "preprocessed",
    gpu_devices: str = "",
    n_epochs: int = 50,
    test_split: float = 0.1,
    seed: int = 0,
    seg_eval: bool = True,
    seg_eval_out_max_percentile: float = 99.5,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the ``bfs train_labelfree_select`` argv for a job.

    ``seg_eval`` (default on) writes the held-out validation bundle per candidate
    (accuracy-vs-IoU, volumetric object eval, depth/CNR, predicted stacks) — the prior
    experiment recipe's ``out_max_percentile`` 99.5 is the default white-point.
    """
    cmd = [
        "bfs",
        "train_labelfree_select",
        "--project-dirs",
        ",".join(job.project_dirs),
        "--ckpts",
        ",".join(job.ckpts),
        "--compartment",
        job.compartment,
        "--fl-source",
        fl_source,
        "--output-dir",
        output_dir,
        "--model-name",
        job.model_name,
        "--n-epochs",
        str(n_epochs),
        "--test-split",
        str(test_split),
        "--seed",
        str(seed),
        "--seg-eval",
        str(seg_eval),
    ]
    if seg_eval:
        cmd += ["--seg-eval-out-max-percentile", str(seg_eval_out_max_percentile)]
    if gpu_devices:
        cmd += ["--gpu-devices", gpu_devices]
    if extra_args:
        cmd += list(extra_args)
    return cmd


def selection_csv_path(output_dir: str, job: TrainJob) -> Path:
    """Where ``train_labelfree_select`` writes the ranked model_selection.csv."""
    return Path(output_dir) / "training" / f"{job.model_name}_selection" / "model_selection.csv"


# ---------------------------------------------------------------------------
# Provenance: ensure <project>/configs/processing_parameters.csv exists
# ---------------------------------------------------------------------------


def ensure_project_config(project_dir: str | Path, params_csv: str | Path | None) -> Path | None:
    """Ensure ``<project>/configs/processing_parameters.csv`` exists (training reads it).

    Copies ``params_csv`` into ``configs/`` when it isn't already there. Returns the
    config path, or ``None`` if there is no config to place and none exists.
    """
    proj = Path(project_dir)
    dest = proj / "configs" / "processing_parameters.csv"
    if dest.exists():
        return dest
    if params_csv and Path(params_csv).is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(params_csv, dest)
        return dest
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    job: TrainJob
    command: list[str]
    returncode: int | None = None
    selection_csv: Path | None = None
    started: bool = False
    outputs: list[str] = field(default_factory=list)


def _parse_projects(spec: str) -> dict[str, str]:
    """Parse ``barcode=path,barcode=path`` (or bare ``path`` -> basename barcode)."""
    out: dict[str, str] = {}
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            bc, path = tok.split("=", 1)
            out[bc.strip()] = path.strip()
        else:
            out[Path(tok).name] = tok
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plan + run ranked label-free training over processed BFS barcode projects.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--projects", required=True, help="barcode=project_dir,barcode=project_dir (or bare paths).")
    p.add_argument(
        "--init-nuclei",
        default="",
        help="Comma list of nuclei base checkpoints to rank (e.g. models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt).",
    )
    p.add_argument(
        "--init-cell",
        default="",
        help="Comma list of cell base checkpoints to rank (e.g. models/labelfree/Nikon_40x_WI_case1/cell/epoch_707.ckpt).",
    )
    p.add_argument("--compartments", default="nuclei,cell", help="Comma list: nuclei,cell.")
    p.add_argument("--scope", default="both", choices=["per-barcode", "pooled", "both"])
    p.add_argument("--target", default="local", choices=["local", "beaker"], help="Where to run (default local).")
    p.add_argument("--output-dir", default="training", help="Output base for training/<model_name>_selection/.")
    p.add_argument("--fl-source", default="preprocessed", help="preprocessed | raw | explicit folder name.")
    p.add_argument("--gpu-devices", default="", help="Comma list of GPU ids (round-robin across candidates).")
    p.add_argument("--n-epochs", type=int, default=50)
    p.add_argument(
        "--test-split",
        type=float,
        default=0.1,
        help="Held-out fraction for ranking (default 0.1); raise it on few-position plates so the "
        "split yields >=1 test volume — otherwise metrics are None and ranking is trivial.",
    )
    p.add_argument("--params-csv", default="", help="Per-barcode params CSV to place under each project's configs/.")
    p.add_argument(
        "--seg-eval",
        dest="seg_eval",
        default=True,
        action="store_true",
        help="Write the held-out seg-eval validation bundle per candidate (default on).",
    )
    p.add_argument(
        "--no-seg-eval",
        dest="seg_eval",
        action="store_false",
        help="Skip seg-eval (rank on regression metrics only — faster).",
    )
    p.add_argument(
        "--seg-eval-out-max-percentile",
        type=float,
        default=99.5,
        help="Float->uint16 white-point percentile for seg-eval (default 99.5, the experiment recipe).",
    )
    p.add_argument("--dry-run", action="store_true", help="Print the planned commands; run nothing.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    projects = _parse_projects(args.projects)
    compartments = [c.strip() for c in args.compartments.split(",") if c.strip()]
    init_ckpts = {
        "nuclei": [c.strip() for c in args.init_nuclei.split(",") if c.strip()],
        "cell": [c.strip() for c in args.init_cell.split(",") if c.strip()],
    }
    jobs = plan_training_jobs(projects, compartments=compartments, init_ckpts=init_ckpts, scope=args.scope)

    # Provenance: make each project training-ready (configs/processing_parameters.csv).
    for proj in projects.values():
        cfg = ensure_project_config(proj, args.params_csv or None)
        if cfg is None:
            print(f"  WARNING: {proj} has no configs/processing_parameters.csv (training needs it).")

    print(f"Planned {len(jobs)} training job(s) [target={args.target}, scope={args.scope}]:")
    results: list[RunResult] = []
    for job in jobs:
        cmd = build_select_command(
            job,
            output_dir=args.output_dir,
            fl_source=args.fl_source,
            gpu_devices=args.gpu_devices,
            n_epochs=args.n_epochs,
            test_split=args.test_split,
            seg_eval=args.seg_eval,
            seg_eval_out_max_percentile=args.seg_eval_out_max_percentile,
        )
        sel = selection_csv_path(args.output_dir, job)
        tag = job.barcode or "pooled"
        print(f"  [{job.compartment}/{tag}] {' '.join(cmd)}")
        results.append(RunResult(job=job, command=cmd, selection_csv=sel))

    if args.dry_run or args.target == "beaker":
        if args.target == "beaker":
            print("\n(target=beaker) Submit these on the cluster, or wire into `bfs beaker` per docs/docker-beaker.md.")
        return 0

    # Local run: one job at a time (each candidate already round-robins over --gpu-devices).
    rc_all = 0
    for res in results:
        tag = res.job.barcode or "pooled"
        print(f"\n=== running [{res.job.compartment}/{tag}] ===")
        proc = subprocess.run(res.command)  # noqa: S603 — argv list, no shell
        res.started = True
        res.returncode = proc.returncode
        rc_all = rc_all or proc.returncode
        if res.selection_csv and res.selection_csv.exists():
            print(f"  ranked models -> {res.selection_csv}")
        elif proc.returncode == 0:
            print("  (no model_selection.csv found — check the training output)")
    return rc_all


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
