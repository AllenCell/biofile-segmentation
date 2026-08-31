#!/usr/bin/env python3
"""Orchestrate headless label-free training over processed BFS barcode projects.

Companion to ``bfs2.tools.fms_barcode_filelist`` and the ``/process-datasets`` skill:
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
    python -m bfs2.tools.labelfree_train \
        --projects '3500008771=/proj/3500008771,3500008806=/proj/3500008806' \
        --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt,$ZOO/Nikon_40x_WI_case2/nuclei/epoch_1165.ckpt,$ZOO/Nikon_40x_WI_case3/nuclei/epoch_1219.ckpt" \
        --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case2/cell/epoch_707.ckpt,$ZOO/Nikon_40x_WI_case3/cell/epoch_707.ckpt" \
        --compartments nuclei,cell --scope both \
        --output-dir /training --gpu-devices 0,1 --dry-run
"""

from __future__ import annotations

import argparse
import posixpath
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from bfs2.tools._bfs_exe import resolve_bfs_argv  # sibling tool: bfs CLI resolution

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
    use_aligned: str = "auto",
    gpu_devices: str = "",
    n_epochs: int = 30,
    test_split: float = 0.2,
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
        "--use-aligned",
        use_aligned,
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
# Beaker planning (pure; unit-tested) — translate a job's host paths to the
# container mounts and build the in-container `bfs train_labelfree_select` argv.
# ---------------------------------------------------------------------------


def remap_container_path(host_path: str, host_root: str, container_root: str) -> str:
    """Map ``host_path`` (under ``host_root``) to its container path under ``container_root``.

    Uses POSIX joins so the result is a valid container path regardless of the
    host OS. Raises ``ValueError`` if ``host_path`` is not under ``host_root``.
    """
    hp = Path(host_path).as_posix()
    hr = Path(host_root).as_posix().rstrip("/")
    try:
        rel = PurePosixPath(hp).relative_to(hr)
    except ValueError as exc:
        raise ValueError(f"{host_path!r} is not under root {host_root!r}") from exc
    return str(PurePosixPath(container_root) / rel)


@dataclass
class BeakerTrainPlan:
    """A container-path training command + the mounts it needs (one per job)."""

    task_name: str
    command_args: list[str]  # argv after the leading ``bfs`` (i.e. starts with ``train_labelfree_select``)
    extra_data_mounts: dict[str, str]  # host/beaker/weka source -> container mount_path
    output_dir: str


def plan_beaker_train(
    job: TrainJob,
    *,
    projects_root: str,
    zoo_root: str,
    projects_source: str = "",
    projects_mount: str = "/projects",
    zoo_source: str = "",
    zoo_mount: str = "/zoo",
    output_mount: str = "/results",
    **select_kwargs: object,
) -> BeakerTrainPlan:
    """Remap a :class:`TrainJob` to container paths and build its Beaker command.

    ``projects_root`` / ``zoo_root`` are the host roots that get mounted at
    ``projects_mount`` / ``zoo_mount``; every project dir and checkpoint must
    live beneath them. ``projects_source`` / ``zoo_source`` are the Beaker
    mount sources (dataset id, ``weka://…``, or host path) — they default to the
    host roots, which is correct for a host-path cluster mount.
    """
    if projects_mount == zoo_mount:
        raise ValueError(
            f"projects_mount and zoo_mount must differ (both are {projects_mount!r}); "
            "identical mounts would silently drop one dataset from extra_data_mounts."
        )
    container_projects = [remap_container_path(p, projects_root, projects_mount) for p in job.project_dirs]
    container_ckpts = [remap_container_path(c, zoo_root, zoo_mount) for c in job.ckpts]
    container_job = TrainJob(
        compartment=job.compartment,
        project_dirs=container_projects,
        ckpts=container_ckpts,
        model_name=job.model_name,
        scope=job.scope,
        barcode=job.barcode,
    )
    # In-container the job owns the whole box's GPUs, so no --gpu-devices.
    argv = build_select_command(container_job, output_dir=output_mount, gpu_devices="", **select_kwargs)  # type: ignore[arg-type]
    command_args = argv[1:] if argv and argv[0] == "bfs" else argv
    return BeakerTrainPlan(
        task_name=f"lf-train-{job.model_name}".replace("_", "-"),
        command_args=command_args,
        extra_data_mounts={
            projects_mount: (projects_source or projects_root),
            zoo_mount: (zoo_source or zoo_root),
        },
        output_dir=output_mount,
    )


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
    # --- Beaker submission (used when --target beaker) ---
    bk = p.add_argument_group("beaker", "Options for --target beaker (generate + submit real specs).")
    bk.add_argument(
        "--beaker-projects-root",
        default="",
        help="Host root containing all project dirs (default: their common parent).",
    )
    bk.add_argument(
        "--beaker-projects-source",
        default="",
        help="Beaker mount source for projects (dataset id / weka:// / host path). Default: the host root.",
    )
    bk.add_argument(
        "--beaker-projects-mount", default="/projects", help="Container mount for projects (default /projects)."
    )
    bk.add_argument(
        "--beaker-zoo-root",
        default="",
        help="Host root containing all init checkpoints (default: their common parent).",
    )
    bk.add_argument(
        "--beaker-zoo-source", default="", help="Beaker mount source for the model zoo. Default: the host root."
    )
    bk.add_argument("--beaker-zoo-mount", default="/zoo", help="Container mount for the zoo (default /zoo).")
    bk.add_argument(
        "--beaker-output-mount", default="/results", help="Container output path / result dir (default /results)."
    )
    bk.add_argument("--beaker-cluster", default="", help="Beaker cluster (e.g. ai2/jupiter-cirrascale-2).")
    bk.add_argument("--beaker-budget", default="", help="Beaker budget account.")
    bk.add_argument("--beaker-workspace", default="", help="Beaker workspace (needed to submit).")
    bk.add_argument("--beaker-gpu-count", type=int, default=1, help="GPUs per training job (default 1).")
    bk.add_argument("--beaker-gpu-type", default="h100", help="GPU type constraint (default h100).")
    bk.add_argument(
        "--beaker-docker-image",
        default="ghcr.io/allencell/bfs2-gpu:latest",
        help="Docker image for the training container.",
    )
    bk.add_argument(
        "--beaker-spec-dir", default="", help="Where to write per-job spec YAMLs (default <output-dir>/beaker)."
    )
    bk.add_argument(
        "--beaker-submit",
        action="store_true",
        help="Actually submit each spec (needs --beaker-workspace + beaker-py + cluster auth). Otherwise just write the specs.",
    )
    p.add_argument("--fl-source", default="preprocessed", help="preprocessed | raw | explicit folder name.")
    p.add_argument(
        "--use-aligned",
        default="auto",
        choices=["auto", "aligned", "unaligned"],
        help="Bead-alignment gate on the FL target folder: auto (whatever it is) | aligned | unaligned.",
    )
    p.add_argument("--gpu-devices", default="", help="Comma list of GPU ids (round-robin across candidates).")
    p.add_argument("--n-epochs", type=int, default=30)
    p.add_argument(
        "--test-split",
        type=float,
        default=0.2,
        help="Held-out fraction for ranking (default 0.2); raise it on few-position plates so the "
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


def _common_root(paths: list[str]) -> str:
    """Common host root for a set of paths (parent of a lone path)."""
    posix = [Path(p).as_posix() for p in paths if p]
    if not posix:
        raise ValueError("No paths to root.")
    if len(posix) == 1:
        return str(PurePosixPath(posix[0]).parent)
    return posixpath.commonpath(posix)


def run_beaker(jobs: list[TrainJob], args: argparse.Namespace) -> int:
    """Generate a Beaker spec per training job (and submit when asked)."""
    # Work whether bfs2 is pip-installed or we're running from a checkout.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from bfs2.beaker.spec_generator import BeakerJobConfig, generate_beaker_yaml

    projects_root = args.beaker_projects_root or _common_root([p for j in jobs for p in j.project_dirs])
    zoo_root = args.beaker_zoo_root or _common_root([c for j in jobs for c in j.ckpts])
    spec_dir = Path(args.beaker_spec_dir) if args.beaker_spec_dir else Path(args.output_dir) / "beaker"
    spec_dir.mkdir(parents=True, exist_ok=True)

    rc_all = 0
    written: list[Path] = []
    for job in jobs:
        plan = plan_beaker_train(
            job,
            projects_root=projects_root,
            zoo_root=zoo_root,
            projects_source=args.beaker_projects_source,
            projects_mount=args.beaker_projects_mount,
            zoo_source=args.beaker_zoo_source,
            zoo_mount=args.beaker_zoo_mount,
            output_mount=args.beaker_output_mount,
            fl_source=args.fl_source,
            use_aligned=args.use_aligned,
            n_epochs=args.n_epochs,
            test_split=args.test_split,
            seg_eval=args.seg_eval,
            seg_eval_out_max_percentile=args.seg_eval_out_max_percentile,
        )
        config = BeakerJobConfig(
            docker_image=args.beaker_docker_image,
            cluster=args.beaker_cluster,
            budget=args.beaker_budget or None,
            gpu_count=args.beaker_gpu_count,
            gpu_type=args.beaker_gpu_type,
            task_name=plan.task_name,
            command_args=plan.command_args,
            extra_data_mounts=plan.extra_data_mounts,
            output_dir=plan.output_dir,
            description=f"label-free training {job.model_name}",
        )
        spec_path = spec_dir / f"{plan.task_name}.yaml"
        generate_beaker_yaml(config, spec_path)
        written.append(spec_path)
        print(f"  spec -> {spec_path}  (bfs {' '.join(plan.command_args)})")
        if args.beaker_submit and not args.dry_run:
            if not args.beaker_workspace:
                print("  cannot submit: --beaker-workspace is required.", file=sys.stderr)
                rc_all = rc_all or 1
                continue
            from bfs2.beaker.submit import submit_spec

            try:
                submit_spec(str(spec_path), workspace=args.beaker_workspace)
            except Exception as exc:  # noqa: BLE001 — surface and continue to the next job
                print(f"  submit failed for {spec_path.name}: {exc}", file=sys.stderr)
                rc_all = rc_all or 1

    if not (args.beaker_submit and not args.dry_run):
        print(f"\nWrote {len(written)} Beaker spec(s) to {spec_dir}. Submit with:")
        print(f"  bfs beaker submit <spec.yaml> --workspace {args.beaker_workspace or '<ws>'}")
        print("  (or re-run with --beaker-submit --beaker-workspace <ws>)")
    return rc_all


def training_device_plan(gpu_devices: str, n_jobs: int) -> tuple[bool, list[str]]:
    """Decide how to spread compartment jobs (nuclei, cell, ...) over GPUs.

    Dual+ GPU and >1 job -> parallel: each job pinned to one device (round-robin), so
    nuclei runs on GPU 0 while cell runs on GPU 1. Single GPU (or 1 job) -> sequential:
    each job gets the full ``gpu_devices`` list (candidates round-robin within the job).
    Returns ``(parallel, per_job_gpu_devices)``."""
    devices = [d.strip() for d in gpu_devices.split(",") if d.strip()]
    if len(devices) >= 2 and n_jobs > 1:
        return True, [devices[i % len(devices)] for i in range(n_jobs)]
    return False, [gpu_devices] * n_jobs


def main(argv: list[str] | None = None) -> int:
    # Unknown flags are forwarded verbatim to `bfs train_labelfree_select`, which supports the full
    # `bfs train_labelfree` arg set (cnr_gate*, tile_overlap, grad/boundary/msssim loss knobs,
    # holdout/include_stems, overlap, sw_batch_size, ...). This keeps the .bat/wrapper at feature
    # parity with the direct-CLI training runs without re-declaring every arg here.
    args, passthrough = _build_parser().parse_known_args(argv)
    if passthrough:
        print(f"  forwarding to train_labelfree_select: {' '.join(passthrough)}")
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

    parallel, job_devices = training_device_plan(args.gpu_devices, len(jobs))
    print(f"Planned {len(jobs)} training job(s) [target={args.target}, scope={args.scope}]:")
    results: list[RunResult] = []
    for job, devs in zip(jobs, job_devices, strict=False):
        cmd = build_select_command(
            job,
            output_dir=args.output_dir,
            fl_source=args.fl_source,
            use_aligned=args.use_aligned,
            gpu_devices=devs,
            n_epochs=args.n_epochs,
            test_split=args.test_split,
            seg_eval=args.seg_eval,
            seg_eval_out_max_percentile=args.seg_eval_out_max_percentile,
            extra_args=passthrough,
        )
        sel = selection_csv_path(args.output_dir, job)
        tag = job.barcode or "pooled"
        print(f"  [{job.compartment}/{tag}] gpu={devs or 'default'}  {' '.join(cmd)}")
        results.append(RunResult(job=job, command=cmd, selection_csv=sel))

    if args.target == "beaker":
        print("\n(target=beaker) generating specs:")
        return run_beaker(jobs, args)

    if args.dry_run:
        return 0

    def _report(res: RunResult) -> None:
        if res.selection_csv and res.selection_csv.exists():
            print(f"  ranked models -> {res.selection_csv}")
        elif res.returncode == 0:
            print("  (no model_selection.csv found — check the training output)")

    rc_all = 0
    if parallel:
        # Dual+ GPU: run each wave of device-distinct jobs concurrently (nuclei || cell).
        ndev = len(set(job_devices))
        print(f"\n(multi-GPU) running compartment jobs in parallel across GPUs {sorted(set(job_devices))}")
        for k in range(0, len(results), ndev):
            wave = results[k : k + ndev]
            procs = []
            for res in wave:
                tag = res.job.barcode or "pooled"
                print(f"=== launching [{res.job.compartment}/{tag}] on GPU {job_devices[k + wave.index(res)]} ===")
                procs.append((res, subprocess.Popen(resolve_bfs_argv(res.command))))  # noqa: S603
            for res, proc in procs:
                res.started = True
                res.returncode = proc.wait()
                rc_all = rc_all or res.returncode
                _report(res)
    else:
        # Single GPU (or 1 job): sequential (candidates round-robin within each job).
        for res in results:
            tag = res.job.barcode or "pooled"
            print(f"\n=== running [{res.job.compartment}/{tag}] ===")
            # `completed`, not `proc`: subprocess.run returns a CompletedProcess,
            # and `proc` holds a Popen elsewhere in this file.
            completed = subprocess.run(resolve_bfs_argv(res.command))  # noqa: S603 — argv list, no shell
            res.started = True
            res.returncode = completed.returncode
            rc_all = rc_all or completed.returncode
            _report(res)
    return rc_all


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
