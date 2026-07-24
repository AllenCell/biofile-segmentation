"""Headless ``bfs batch`` over a set of built plates, then (optionally) chain label-free training.

Runs after the per-barcode ``processing_parameters.csv`` files (from
``build_filelists_from_issues.py``) have been checked/tuned in the GUI. For each
selected plate it runs ``bfs batch`` with that plate's tuned params + filelist; with
``--train`` it then runs ``labelfree_train.py`` over the processed plates so fine-tuning
kicks off automatically once processing finishes.

Label-free training always writes the reproducible **recipe** (``recipe.md`` / ``run.sh``)
and the **training report** (``model_selection.csv`` + per-candidate metrics and the
seg-eval comparison to the FL segmentation ground truth) — seg-eval stays on.

Usage::

    python scripts/process_and_train.py \
        --project-root <root> --barcodes 3500008771,3500008806 --gpu \
        --limit-stacks 5 --train --test-split 0.2 --n-epochs 5 \
        --init-nuclei <ckpt> --init-cell <ckpt> --gpu-devices 0,1
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import batch_norm  # sibling script: float_stats sidecar reader + recast compute logic

# Which processing_parameters.csv variant to run with (see batch_norm.py).
PARAMS_VARIANTS: dict[str, str] = {
    "default": "processing_parameters.csv",
    "no_batch_norm": "processing_parameters_no_batch_norm.csv",
    "batch_norm": "processing_parameters_batch_norm.csv",
}

# Run-type / output-layout dir names that are NOT barcodes — resolve_projects skips these so a
# <root>/<run_type>/<barcode> layout can coexist with the <root>/<barcode> build templates.
RESERVED_RUN_DIRS: frozenset[str] = frozenset(
    {"no_batch_norm", "batch_norm", "gui", "runs", "beaker_specs", "training", "logs"}
)

# Canonical pipeline stage order for `bfs batch --stages`. Source of truth:
# bfs2/tuning/analyze.py::_STAGE_ORDER. Mirrored here (not imported) so this standalone
# script stays free of the heavy `import bfs2` dependency.
CANONICAL_STAGE_ORDER: tuple[str, ...] = (
    "preprocess",
    "segment",
    "features",
    "classify",
    "track",
    "plugins",
    "postprocess",
)


def normalize_stages(stages: str) -> str:
    """Reorder a comma-separated ``--stages`` string into canonical pipeline order.

    ``bfs batch`` runs stages in the order given, so a user who appends ``classify`` after
    ``track`` would run classification too late (it must precede tracking for phenotype-based
    track splitting). Split on commas, drop unknown/blank tokens (warning once), de-duplicate,
    and re-emit in ``CANONICAL_STAGE_ORDER`` so any user ordering yields a correct pipeline.
    """
    tokens = [s.strip().lower() for s in stages.split(",") if s.strip()]
    unknown = [t for t in tokens if t not in CANONICAL_STAGE_ORDER]
    if unknown:
        print(f"  ignoring unknown stage(s): {', '.join(unknown)}", file=sys.stderr)
    selected = {t for t in tokens if t in CANONICAL_STAGE_ORDER}
    return ",".join(s for s in CANONICAL_STAGE_ORDER if s in selected)


def prepare_run_dir(
    template_dir: Path, run_base: Path, scaffold_from: Path | None = None, variant: str = "windows"
) -> Path:
    """Make ``run_base/<barcode>`` a self-contained project by copying the lightweight config +
    filelist scaffolding (``configs/``, ``paths_csv/`` and the path-variant dirs) from
    ``scaffold_from`` (default the build template ``template_dir``). The heavy ``preprocessed/``
    output is written there by ``bfs batch``, so different run-types never overwrite each other.

    Guarantees the run dir is GUI-reloadable: after the copy, both ``configs/processing_parameters.csv``
    and ``paths_csv/file_list.csv`` are ensured to exist (derived from the per-barcode root params /
    the ``<variant>`` filelist when the scaffold source lacked the canonical copies)."""
    dest = run_base / template_dir.name
    src = scaffold_from or template_dir
    for sub in ("configs", "paths_csv", "windows", "linux", "beaker"):
        s = src / sub
        if s.is_dir():
            shutil.copytree(s, dest / sub, dirs_exist_ok=True)
    # Per-barcode root files (channel map, beads-alignment source) so downstream tools find them.
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"{template_dir.name}.*"):
        if f.is_file():
            shutil.copyfile(f, dest / f.name)
    ensure_run_dir_canonical(dest, src, template_dir.name, variant)
    return dest


def ensure_run_dir_canonical(dest: Path, src: Path, barcode: str, variant: str) -> list[str]:
    """Guarantee a run dir is self-contained / GUI-reloadable: ``configs/processing_parameters.csv``
    and ``paths_csv/file_list.csv`` must both exist. Derives them from the per-barcode root params /
    the ``<variant>`` (or any) filelist when the scaffold source did not provide the canonical copies
    (all variant filelists share one column format, so a variant filelist IS a valid file_list.csv).
    Returns the list of canonical paths still missing after the best-effort fill (empty = OK)."""
    params = dest / "configs" / "processing_parameters.csv"
    if not params.exists():
        for cand in (
            src / "configs" / "processing_parameters.csv",
            dest / f"{barcode}.processing_parameters.csv",
            src / f"{barcode}.processing_parameters.csv",
        ):
            if cand.exists():
                params.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cand, params)
                break

    filelist = dest / "paths_csv" / "file_list.csv"
    if not filelist.exists():
        variants = [variant, "windows", "linux", "beaker"]
        cands = [src / "paths_csv" / "file_list.csv"]
        cands += [dest / v / f"{barcode}.csv" for v in variants]
        cands += [src / v / f"{barcode}.csv" for v in variants]
        for cand in cands:
            if cand.exists():
                filelist.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cand, filelist)
                break

    return [
        rel for rel in ("configs/processing_parameters.csv", "paths_csv/file_list.csv") if not (dest / rel).exists()
    ]


@dataclass(frozen=True)
class ProjectRef:
    """A built plate ready for ``bfs batch``: its barcode, dir, params CSV and filelist."""

    barcode: str
    project_dir: Path
    params_csv: Path
    filelist: Path


def activate_params_variant(project_dir: Path, variant: str) -> bool:
    """Copy the chosen params variant onto the canonical ``configs/processing_parameters.csv``
    so both ``bfs batch`` and the chained training read it. ``default`` is a no-op. Returns
    True if a copy happened (variant file existed)."""
    if variant == "default":
        return False
    src = project_dir / "configs" / PARAMS_VARIANTS.get(variant, "processing_parameters.csv")
    canonical = project_dir / "configs" / "processing_parameters.csv"
    if src.exists() and src != canonical:
        shutil.copyfile(src, canonical)
        return True
    return False


def _plate_ref(plate_dir: Path, variant: str) -> ProjectRef | None:
    """A ProjectRef if ``plate_dir`` is a built plate folder, else None.

    Prefers the BFS GUI / canonical layout (``configs/processing_parameters.csv`` +
    ``paths_csv/file_list.csv``); falls back to the fms-tool variant layout
    (``<barcode>.processing_parameters.csv`` + ``<variant>/<barcode>.csv``)."""
    bc = plate_dir.name
    canonical_params = plate_dir / "configs" / "processing_parameters.csv"
    canonical_filelist = plate_dir / "paths_csv" / "file_list.csv"
    if canonical_params.exists() and canonical_filelist.exists():
        return ProjectRef(bc, plate_dir, canonical_params, canonical_filelist)
    params = plate_dir / f"{bc}.processing_parameters.csv"
    filelist = plate_dir / variant / f"{bc}.csv"
    if params.exists() and filelist.exists():
        return ProjectRef(bc, plate_dir, params, filelist)
    return None


def resolve_projects(project_root: str | Path, barcodes: list[str], variant: str = "windows") -> list[ProjectRef]:
    """Find built plates for ``bfs batch``. Accepts either the project **root** that contains
    ``<barcode>/<barcode>.processing_parameters.csv`` + ``<barcode>/<variant>/<barcode>.csv``
    folders, **or** a single ``<barcode>/`` plate folder directly. ``barcodes`` filters by folder
    name; ``["all"]`` or empty keeps every built plate. Order follows ``barcodes`` when given."""
    root = Path(project_root)
    want = [b for b in barcodes if b and b.lower() != "all"]

    # Tolerate pointing straight at the plate folder (…/project/<barcode>) not its parent.
    self_ref = _plate_ref(root, variant)
    if self_ref is not None:
        return [self_ref] if (not want or self_ref.barcode in want) else []

    found: dict[str, ProjectRef] = {}
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child.is_dir() and child.name not in RESERVED_RUN_DIRS:
            ref = _plate_ref(child, variant)
            if ref is not None:
                found[ref.barcode] = ref
    if not want:
        return list(found.values())
    return [found[b] for b in want if b in found]


def limit_selected(rows: list[list[str]], n: int) -> list[list[str]]:
    """Return filelist rows with only the first ``n`` data rows ``selected=True`` (rest False).

    The header row is preserved. ``n <= 0`` returns the rows unchanged.
    """
    if n <= 0 or not rows:
        return rows
    header = rows[0]
    try:
        sel = header.index("selected")
    except ValueError:
        return rows  # no selected column — leave as-is
    out = [header]
    for i, row in enumerate(rows[1:]):
        new = list(row)
        if len(new) > sel:
            new[sel] = "True" if i < n else "False"
        out.append(new)
    return out


def limited_filelist_path(filelist: Path, n: int) -> Path:
    """Destination path ``write_limited_filelist`` would write for ``(filelist, n)``.

    Lives in a 'limited' subdir so it isn't picked up by the GUI's paths_csv/*.csv glob
    (which would otherwise prefer the newer limited copy when re-tuning). ``n <= 0`` returns
    the original path unchanged. Computes the path only — writes nothing — so a dry-run can
    preview the exact command a real run would use."""
    if n <= 0:
        return filelist
    return filelist.parent / "limited" / f"{filelist.stem}.limited{n}.csv"


def write_limited_filelist(filelist: Path, n: int) -> Path:
    """Write a NON-destructive copy ``<stem>.limited<N>.csv`` with only the first ``n``
    positions selected, and return its path. The original filelist is left untouched.
    ``n <= 0`` returns the original path unchanged (writes nothing)."""
    if n <= 0:
        return filelist
    with open(filelist, newline="") as fh:
        rows = list(csv.reader(fh))
    out = limited_filelist_path(filelist, n)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(limit_selected(rows, n))
    return out


def bfs_executable() -> str:
    """Full path to the ``bfs`` CLI next to the running interpreter, so it runs whether this
    script is launched via the bat (which prepends .venv\\Scripts to PATH) or directly (which
    doesn't — a bare ``bfs`` then fails with FileNotFoundError). Falls back to the bare name."""
    scripts_dir = Path(sys.executable).parent
    for name in ("bfs.exe", "bfs"):
        cand = scripts_dir / name
        if cand.exists():
            return str(cand)
    return "bfs"


def resolve_bfs_argv(argv: list[str]) -> list[str]:
    """Replace a leading bare ``bfs`` with its resolved full path for actual execution."""
    if argv and argv[0] == "bfs":
        return [bfs_executable(), *argv[1:]]
    return argv


def build_batch_argv(project: ProjectRef, *, stages: str, gpu: bool, filelist: Path | None = None) -> list[str]:
    """The ``bfs batch`` argv for one plate (optionally against a limited filelist copy)."""
    argv = [
        "bfs",
        "batch",
        str(project.params_csv),
        str(filelist or project.filelist),
        "--stages",
        stages,
        "--output-dir",
        str(project.project_dir),
    ]
    if gpu:
        argv.append("--gpu")
    return argv


def beaker_filelist(project: ProjectRef) -> Path:
    """The S3 (``beaker`` variant) filelist for a plate if present, else its canonical filelist."""
    bk = project.project_dir / "beaker" / f"{project.barcode}.csv"
    return bk if bk.exists() else project.filelist


def build_beaker_spec_argv(
    project: ProjectRef,
    *,
    stages: str,
    cluster: str,
    budget: str,
    gpu_count: int,
    gpu_type: str,
    num_nodes: int,
    spec_path: Path,
) -> list[str]:
    """``bfs beaker spec`` argv to build a cloud processing spec for one plate."""
    return [
        "bfs",
        "beaker",
        "spec",
        str(project.params_csv),
        str(beaker_filelist(project)),
        "--cluster",
        cluster,
        "--budget",
        budget,
        "--gpu-count",
        str(gpu_count),
        "--gpu-type",
        gpu_type,
        "--num-nodes",
        str(num_nodes),
        "--stages",
        stages,
        "--output",
        str(spec_path),
    ]


def build_beaker_submit_argv(spec_path: Path, workspace: str) -> list[str]:
    """``bfs beaker submit`` argv for a spec."""
    return ["bfs", "beaker", "submit", str(spec_path), "--workspace", workspace]


def build_train_argv(
    trainer: str,
    projects: list[ProjectRef],
    *,
    init_nuclei: str,
    init_cell: str,
    compartments: str,
    scope: str,
    n_epochs: int,
    test_split: float,
    output_dir: str,
    gpu_devices: str,
    extra_args: list[str] | None = None,
) -> list[str]:
    """The ``labelfree_train.py`` argv over the processed plates (seg-eval left ON).

    ``extra_args`` are forwarded verbatim to ``labelfree_train.py``, which in turn forwards any
    unknown flags to ``bfs train_labelfree_select`` — so the process+train run path stays at feature
    parity with a direct ``bfs train_labelfree_select`` call (cnr_gate*, oversample_fraction,
    class_fraction_rules, loss knobs, ...) without re-declaring every arg here."""
    spec = ",".join(f"{p.barcode}={p.project_dir}" for p in projects)
    argv = [
        sys.executable,
        trainer,
        "--projects",
        spec,
        "--compartments",
        compartments,
        "--scope",
        scope,
        "--n-epochs",
        str(n_epochs),
        "--test-split",
        str(test_split),
        "--output-dir",
        output_dir,
    ]
    if init_nuclei:
        argv += ["--init-nuclei", init_nuclei]
    if init_cell:
        argv += ["--init-cell", init_cell]
    if gpu_devices:
        argv += ["--gpu-devices", gpu_devices]
    if extra_args:
        argv += list(extra_args)
    return argv


def set_params_value(params_csv: Path, key: str, value: str, *, stage: str = "", description: str = "") -> None:
    """Update ``key``'s value in a params CSV (append the row if absent). Idempotent.

    When ``key`` is absent, a new row is appended tagged with ``stage``/``description`` so it
    carries correct CSV metadata (e.g. classifier keys are filed under classify, not denoise).
    """
    with open(params_csv, newline="") as fh:
        rows = list(csv.reader(fh))
    found = False
    for r in rows:
        if r and r[0].strip() == key:
            if len(r) >= 2:
                r[1] = value
            found = True
    if not found:
        rows.append([key, value, stage, description])
    with open(params_csv, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(rows)


def apply_cp3_python(project: ProjectRef, cp3_python: str) -> None:
    """Point this project's params CSV at ``cp3_python`` (and mark the env type venv)."""
    set_params_value(
        project.params_csv, "cp3_python", cp3_python, stage="denoise", description="Auto-set CP3 python (env detection)"
    )
    set_params_value(
        project.params_csv, "cp3_env_type", "venv", stage="denoise", description="Auto-set CP3 env type (env detection)"
    )


def apply_classifier(project: ProjectRef, model_file: str | None = None, model_type: str | None = None) -> None:
    """Write classifier settings into this project's params CSV for the classify stage.

    Only fields explicitly supplied (not ``None``) are written. An empty ``model_file`` clears
    ``cls_model_file`` so classify trains a new model from annotations; a path sets it so classify
    loads that pretrained model. ``model_type`` sets ``cls_model_type`` when given (a loaded model
    already carries its own type, so leave it ``None`` to keep the CSV default). Appended rows are
    tagged with the classify stage so their CSV metadata is correct.
    """
    if model_file is not None:
        set_params_value(
            project.params_csv,
            "cls_model_file",
            model_file,
            stage="classify",
            description="Auto-set classifier model (label-free batch)",
        )
    if model_type is not None:
        set_params_value(
            project.params_csv,
            "cls_model_type",
            model_type,
            stage="classify",
            description="Auto-set classifier type (label-free batch)",
        )


def _ensure_configs(project: ProjectRef) -> None:
    """Refresh ``configs/processing_parameters.csv`` from the per-barcode params so the trainer
    always reads the latest channel indices. Overwrites any stale copy (e.g. from an earlier run
    before the params were re-tuned in the GUI). No-op if the source params CSV is absent, or if
    the source already IS the configs copy (canonical layout)."""
    configs = project.project_dir / "configs" / "processing_parameters.csv"
    if not project.params_csv.exists() or project.params_csv == configs:
        return
    configs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(project.params_csv, configs)


def _is_selfcal_method(denoise_method: str) -> bool:
    """True if ``denoise_method`` is the one-pass self-calibrated recast (``Constant (self-calibrated)``
    / ``selfcal``). selfcal already computes the per-position recast in a single denoise pass, so the
    two-pass ``--optimize-contrast`` (Constant Rescaling) must NOT run on top of it — doing so overwrites
    ``denoise_method`` and re-denoises with a different (background-lifting) recast. Matches the
    ``"self" in mode`` convention used in ``denoise_parallel``."""
    return "self" in denoise_method.lower()


def compute_optimize_contrast_edits(project_dir: Path, roles: dict[str, int], headroom: float) -> dict[str, str]:
    """Optimal ``const_ch{ch}`` recast edits for ONE processed plate, from the denoise
    ``float_stats_ch{N}.json`` sidecars it wrote. Thin wrapper over the canonical
    ``batch_norm.compute_optimize_contrast_edits`` (which delegates to
    ``bfs2.preprocessing.denoise_contrast``) so the ``--optimize-contrast`` re-run lands the SAME
    recast as ``7_batch_norm.bat`` and the Streamlit GUI — one implementation, no drift.

    Returns ``{}`` if no FL channel has a usable sidecar (then the CSV's existing recast is left
    as-is)."""
    return batch_norm.compute_optimize_contrast_edits(project_dir, roles, headroom)


def apply_const_ch_edits(params_csv: Path, edits: dict[str, str]) -> None:
    """Write optimize-contrast recast edits into a params CSV in one pass (idempotent: updates
    existing rows, appends missing ones). This is the file ``bfs batch`` reads for the re-run."""
    with open(params_csv, newline="") as fh:
        rows = list(csv.reader(fh))
    seen: set[str] = set()
    for r in rows:
        if r and r[0].strip() in edits:
            if len(r) >= 2:
                r[1] = edits[r[0].strip()]
            seen.add(r[0].strip())
    for k, v in edits.items():
        if k not in seen:
            rows.append([k, v, "denoise", "Optimize denoise contrast (auto)"])
    with open(params_csv, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(rows)


def should_run_pass_b(edits: dict[str, str]) -> bool:
    """Pass B (re-process with the optimized recast) is only worth running when we actually
    computed a ``const_ch`` edit for at least one channel."""
    return any(k.startswith("const_ch") for k in edits)


def reset_preprocessed_tree(project_dir: Path) -> bool:
    """Delete the plate's stage outputs AND the ``.checkpoints/`` so the optimize-contrast re-run
    does a FULL re-process with the new recast. Removing only ``preprocessed/`` is NOT enough:
    ``bfs batch`` skips a file when ``.checkpoints/<stage>/<stem>.done`` exists, so a leftover
    preprocess checkpoint makes the re-denoise a silent no-op (the recast never applies and
    ``preprocessed/`` is never regenerated — breaking downstream label-free training). Changing the
    denoise recast also invalidates every downstream stage, so segmented/features/tracked are wiped
    too and regenerated from the re-denoised images. Returns True if anything was removed."""
    removed = False
    for sub in (".checkpoints", "preprocessed", "segmented", "features", "tracked"):
        target = project_dir / sub
        if target.is_dir():
            shutil.rmtree(target)
            removed = True
    return removed


def _run_optimize_contrast_pass(
    project: ProjectRef, *, stages: str, gpu: bool, filelist: Path, headroom: float, scope: str = "plate"
) -> bool:
    """Pass B: compute the optimal recast from Pass A's float_stats sidecars, apply it, wipe
    ``preprocessed/`` and re-run ``bfs batch`` so denoise applies the optimized recast.

    ``scope="plate"`` writes ONE median-across-scenes recast into the run-dir params CSV.
    ``scope="position"`` writes each position's own recast as PER-ROW filelist columns (same
    ``const_ch{ch}_*`` key names) and CLEARS the const_ch keys in the params CSV, so a value lives
    in exactly one place; Constant Rescaling stays on (held constant across a position's timepoints).
    Returns True if the re-process ran and succeeded."""
    roles = batch_norm.read_roles(project.params_csv)

    def _complete_remaining_stages() -> bool:
        # First pass ran ONLY preprocess (the recast is computed from its float_stats). With no usable
        # sidecars there is nothing to optimize, but the plate still has no segment/features — run the
        # remaining stages now (un-optimized) so it ends up fully processed, not half-done.
        print(
            f"  optimize-contrast: no usable float_stats sidecars for {project.barcode}; "
            "recast left as-is, completing the remaining stages"
        )
        cmd = build_batch_argv(project, stages=stages, gpu=gpu, filelist=filelist)
        rc = subprocess.run(resolve_bfs_argv(cmd)).returncode  # noqa: S603 — argv list, no shell
        if rc != 0:
            print(
                f"  ! optimize-contrast fallback processing failed for {project.barcode} (exit {rc})", file=sys.stderr
            )
        return rc == 0

    if scope == "position":
        from bfs2.preprocessing.denoise_contrast import write_per_position_contrast

        written = write_per_position_contrast(
            project.project_dir, filelist, roles, headroom=headroom, params_csv=project.params_csv
        )
        if not written:
            return _complete_remaining_stages()
        print(
            f"  optimize-contrast[position]: wrote per-position const_ch into {filelist.name} "
            f"({len(written)} row(s)); cleared const_ch in {project.params_csv.name}"
        )
    else:
        edits = compute_optimize_contrast_edits(project.project_dir, roles, headroom)
        if not should_run_pass_b(edits):
            return _complete_remaining_stages()
        apply_const_ch_edits(project.params_csv, edits)
        ch_keys = sorted(k for k in edits if k.startswith("const_ch"))
        print(f"  optimize-contrast[plate]: wrote optimal recast -> {project.params_csv.name} ({', '.join(ch_keys)})")
    reset_preprocessed_tree(project.project_dir)
    print("  optimize-contrast: reset preprocessed/; re-processing with the optimized recast")
    cmd = build_batch_argv(project, stages=stages, gpu=gpu, filelist=filelist)
    print("  " + " ".join(cmd))
    rc = subprocess.run(resolve_bfs_argv(cmd)).returncode  # noqa: S603 — argv list, no shell
    if rc != 0:
        print(f"  ! optimize-contrast re-process failed for {project.barcode} (exit {rc})", file=sys.stderr)
        return False
    return True


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", required=True, help="Root holding <barcode>/ project folders.")
    p.add_argument("--barcodes", default="all", help="Comma list of barcodes to process, or 'all'.")
    p.add_argument("--variant", default="windows", choices=["windows", "linux", "beaker"], help="Filelist variant.")
    p.add_argument("--stages", default="preprocess,segment,features,track,postprocess")
    p.add_argument(
        "--params-variant",
        default="default",
        choices=list(PARAMS_VARIANTS),
        help="Which processing_parameters.csv to run with: default (canonical), no_batch_norm, or batch_norm.",
    )
    p.add_argument("--gpu", action="store_true", help="Pass --gpu to bfs batch.")
    p.add_argument(
        "--run-type",
        default="",
        help="Nest outputs under <project-root>/<run-type>/<barcode> (e.g. no_batch_norm, batch_norm, gui) "
        "so runs don't overwrite each other. Empty = process in place.",
    )
    p.add_argument(
        "--scaffold-from-run",
        default="",
        help="When --run-type is set, copy the config/filelist scaffolding from <project-root>/<this>/<barcode> "
        "instead of the build template (e.g. batch_norm scaffolds from no_batch_norm to inherit its params).",
    )
    p.add_argument("--target", default="local", choices=["local", "beaker"], help="Where to process (default local).")
    p.add_argument("--limit-stacks", type=int, default=0, help="Process only the first N positions per plate (0=all).")
    bk = p.add_argument_group("beaker", "Cloud processing (used when --target beaker; uses the beaker/ S3 filelist).")
    bk.add_argument("--beaker-cluster", default="", help="Beaker cluster, e.g. ai2/jupiter-cirrascale-2.")
    bk.add_argument("--beaker-budget", default="", help="Beaker budget account.")
    bk.add_argument("--beaker-workspace", default="", help="Beaker workspace (needed to submit).")
    bk.add_argument("--beaker-gpu-count", type=int, default=8)
    bk.add_argument("--beaker-gpu-type", default="h100")
    bk.add_argument("--beaker-num-nodes", type=int, default=1)
    bk.add_argument(
        "--beaker-spec-dir", default="", help="Where to write per-plate spec YAMLs (default <root>/beaker_specs)."
    )
    bk.add_argument("--beaker-submit", action="store_true", help="Submit each spec (needs --beaker-workspace).")
    p.add_argument(
        "--cp3-python",
        default="",
        help="Path to the CP3 denoise env's python.exe (e.g. <BFS>\\.venv-cp3\\Scripts\\python.exe). "
        "Set in each params CSV so denoise doesn't need conda on PATH. Blank = leave params as-is.",
    )
    p.add_argument(
        "--classifier-model",
        default=None,
        help="Path to a trained classifier (.pkl) for the classify stage, written into each plate's "
        "params CSV as cls_model_file so headless runs use it instead of training a new model. An "
        "explicit empty value clears cls_model_file (classify trains a new model from annotations); "
        "omit to leave the params CSV as-is.",
    )
    p.add_argument(
        "--classifier-type",
        default=None,
        choices=["random_forest", "gradient_boost", "svm", "ridge", "logistic"],
        help="Classifier type for the classify stage (random_forest, gradient_boost, svm, ridge, "
        "logistic), written as cls_model_type. Omit to leave the CSV default (random_forest) as-is "
        "— a loaded --classifier-model already carries its own type.",
    )
    p.add_argument(
        "--optimize-contrast",
        action="store_true",
        help="After the normal preprocess, compute the optimal per-plate denoise const_ch recast "
        "from the float_stats sidecars (same recast as 7_batch_norm.bat: out_max = P99.99 x "
        "(1+headroom), raw_max = mult x median-per-slice-p99), write it into the run-dir params "
        "CSV, and re-process. Default OFF = use the CSV const_ch as-is.",
    )
    p.add_argument(
        "--optimize-contrast-scope",
        default="plate",
        choices=["plate", "position"],
        help="Scope for --optimize-contrast. 'plate' (default) writes ONE median-across-scenes recast "
        "to processing_parameters.csv. 'position' computes each position's recast from THAT scene's own "
        "float_stats sidecar and writes it as PER-ROW filelist columns "
        "(const_ch{ch}_out_min/out_max/raw_max), clearing the const_ch keys in the params CSV so a value "
        "lives in exactly one place. Constant Rescaling is preserved: the recast is held constant across "
        "all timepoints WITHIN a position; only BETWEEN positions does it vary.",
    )
    p.add_argument(
        "--contrast-headroom",
        type=float,
        default=batch_norm.DEFAULT_HEADROOM,
        help="Headroom above P99.99 for --optimize-contrast out_max (default 0.20 = 20%%).",
    )
    p.add_argument("--dry-run", action="store_true", help="Print the commands; run nothing.")
    # training (chained after processing when --train)
    p.add_argument("--train", action="store_true", help="Chain label-free training after processing.")
    p.add_argument("--trainer", default="", help="Path to labelfree_train.py (default: alongside this script).")
    p.add_argument("--init-nuclei", default="", help="Nuclei base checkpoint(s) for training.")
    p.add_argument("--init-cell", default="", help="Cell base checkpoint(s) for training.")
    p.add_argument("--compartments", default="nuclei,cell")
    p.add_argument("--scope", default="per-barcode", choices=["per-barcode", "pooled", "both"])
    p.add_argument("--n-epochs", type=int, default=5)
    p.add_argument("--test-split", type=float, default=0.2, help="Held-out fraction for eval/ranking.")
    p.add_argument("--training-output", default="", help="Training output dir (default: <project-root>/../training).")
    p.add_argument("--gpu-devices", default="", help="GPU ids for training, e.g. 0,1.")
    return p


def main(argv: list[str] | None = None) -> int:
    # Unknown flags are forwarded verbatim to the chained labelfree_train.py (and on to
    # `bfs train_labelfree_select`), keeping the .bat/wrapper process+train run path at feature
    # parity with direct-CLI training (cnr_gate*, oversample_fraction, class_fraction_rules, ...).
    args, train_passthrough = _parser().parse_known_args(argv)
    args.stages = normalize_stages(args.stages)
    if not args.stages:
        print("No recognized pipeline stages were supplied (--stages).", file=sys.stderr)
        return 2
    if train_passthrough:
        print(f"  forwarding to labelfree_train.py: {' '.join(train_passthrough)}")
    barcodes = [b.strip() for b in args.barcodes.split(",") if b.strip()]
    projects = resolve_projects(args.project_root, barcodes, args.variant)
    if not projects:
        print(f"No built plates under {args.project_root} (barcodes={args.barcodes!r}, variant={args.variant}).")
        return 1

    print(
        f"Processing {len(projects)} plate(s): {', '.join(p.barcode for p in projects)}"
        + (f" [run-type={args.run_type}]" if args.run_type else "")
    )
    processed: list[ProjectRef] = []
    for project in projects:
        print(f"\n=== {project.barcode} ===")
        if args.run_type:
            run_base = Path(args.project_root) / args.run_type
            scaffold = (
                Path(args.project_root) / args.scaffold_from_run / project.barcode if args.scaffold_from_run else None
            )
            if not args.dry_run:
                dest = prepare_run_dir(project.project_dir, run_base, scaffold, args.variant)
                missing = ensure_run_dir_canonical(dest, project.project_dir, project.barcode, args.variant)
                if missing:
                    print(f"  ! run dir not self-contained (GUI may not reload): missing {missing}", file=sys.stderr)
                project = _plate_ref(dest, args.variant) or ProjectRef(
                    project.barcode,
                    dest,
                    dest / "configs" / "processing_parameters.csv",
                    dest / "paths_csv" / "file_list.csv",
                )
                print(f"  output -> {project.project_dir}")
        if args.params_variant != "default":
            if activate_params_variant(project.project_dir, args.params_variant):
                print(f"  using params: {PARAMS_VARIANTS[args.params_variant]}")
            else:
                print(f"  WARNING: {PARAMS_VARIANTS[args.params_variant]} not found; using canonical", file=sys.stderr)
        if args.cp3_python and not args.dry_run:
            apply_cp3_python(project, args.cp3_python)
            print(f"  set cp3_python -> {args.cp3_python}")
        if not args.dry_run and (args.classifier_model is not None or args.classifier_type is not None):
            apply_classifier(project, args.classifier_model, args.classifier_type)
            bits = []
            if args.classifier_model is not None:
                bits.append(f"cls_model_file={args.classifier_model or '(cleared)'}")
            if args.classifier_type is not None:
                bits.append(f"cls_model_type={args.classifier_type}")
            print("  set " + ", ".join(bits))
        if args.target == "beaker":
            spec_dir = Path(args.beaker_spec_dir) if args.beaker_spec_dir else Path(args.project_root) / "beaker_specs"
            spec_dir.mkdir(parents=True, exist_ok=True)
            spec = spec_dir / f"{project.barcode}.beaker-spec.yaml"
            cmd = build_beaker_spec_argv(
                project,
                stages=args.stages,
                cluster=args.beaker_cluster,
                budget=args.beaker_budget,
                gpu_count=args.beaker_gpu_count,
                gpu_type=args.beaker_gpu_type,
                num_nodes=args.beaker_num_nodes,
                spec_path=spec,
            )
            print("  " + " ".join(cmd))
            if not args.dry_run and subprocess.run(resolve_bfs_argv(cmd)).returncode != 0:  # noqa: S603
                print(f"  ! beaker spec failed for {project.barcode}", file=sys.stderr)
                continue
            if args.beaker_submit and args.beaker_workspace and not args.dry_run:
                sub = build_beaker_submit_argv(spec, args.beaker_workspace)
                print("  " + " ".join(sub))
                subprocess.run(resolve_bfs_argv(sub))  # noqa: S603
            processed.append(project)
            continue
        filelist = project.filelist
        if args.limit_stacks:
            filelist = limited_filelist_path(project.filelist, args.limit_stacks)
            if not args.dry_run:
                write_limited_filelist(project.filelist, args.limit_stacks)
                print(f"  wrote {filelist.name} (first {args.limit_stacks} stack(s); original untouched)")
        # A self-calibrated config already computes its per-position recast in a single denoise pass,
        # so --optimize-contrast (the two-pass Constant Rescaling path) must not run on top of it: doing
        # so overwrites denoise_method and re-denoises with a background-lifting recast, throwing away the
        # good selfcal output. Disable it per-plate and run the normal single pass instead.
        optimize_contrast = args.optimize_contrast
        if optimize_contrast and _is_selfcal_method(batch_norm.read_denoise_method(project.params_csv)):
            print(
                f"  {project.barcode}: denoise_method is self-calibrated (one-pass) — skipping "
                "--optimize-contrast (selfcal self-calibrates the recast; the two-pass path would "
                "overwrite it). Running a single selfcal pass."
            )
            optimize_contrast = False
        # With --optimize-contrast the first pass only needs the denoise float-stats (written by the
        # preprocess stage) to compute the recast; the full stage set runs in Pass B on the
        # re-denoised images. Running only preprocess here avoids segmenting/featurizing data that
        # Pass B immediately throws away.
        first_pass_stages = "preprocess" if optimize_contrast else args.stages
        cmd = build_batch_argv(project, stages=first_pass_stages, gpu=args.gpu, filelist=filelist)
        print("  " + " ".join(cmd))
        if args.dry_run:
            processed.append(project)
            continue
        rc = subprocess.run(resolve_bfs_argv(cmd)).returncode  # noqa: S603 — argv list, no shell
        if rc != 0:
            print(f"  ! bfs batch failed for {project.barcode} (exit {rc})", file=sys.stderr)
            continue
        _ensure_configs(project)
        if optimize_contrast:
            # First pass ran preprocess only; Pass B (or its fallback) must complete the full stages.
            # If it did not, the plate has no segment/features — do NOT mark it processed (training
            # would run on incomplete data).
            if not _run_optimize_contrast_pass(
                project,
                stages=args.stages,
                gpu=args.gpu,
                filelist=filelist,
                headroom=args.contrast_headroom,
                scope=args.optimize_contrast_scope,
            ):
                print(f"  ! {project.barcode}: optimize-contrast did not fully process; skipping", file=sys.stderr)
                continue
        processed.append(project)

    if not processed:
        print("No plate processed successfully; skipping training.", file=sys.stderr)
        return 1

    if args.target == "beaker":
        print(
            f"\nEmitted {len(processed)} beaker spec(s). Training on Beaker is separate — run "
            "labelfree_train.py --target beaker on the processed projects once they finish."
        )
        return 0

    if not args.train:
        print(f"\nProcessed {len(processed)}/{len(projects)} plate(s). (no --train)")
        return 0

    trainer = args.trainer or str(Path(__file__).with_name("labelfree_train.py"))
    training_output = args.training_output or str(Path(args.project_root).parent / "training")
    train_cmd = build_train_argv(
        trainer,
        processed,
        init_nuclei=args.init_nuclei,
        init_cell=args.init_cell,
        compartments=args.compartments,
        scope=args.scope,
        n_epochs=args.n_epochs,
        test_split=args.test_split,
        output_dir=training_output,
        gpu_devices=args.gpu_devices,
        extra_args=train_passthrough,
    )
    print("\n=== label-free training ===")
    print("  " + " ".join(train_cmd))
    if args.dry_run:
        return 0
    rc = subprocess.run(train_cmd).returncode  # noqa: S603 — argv list, no shell
    if rc != 0:
        print(f"training failed (exit {rc})", file=sys.stderr)
        return 1
    print(f"\nDone. Recipes + training report under {training_output}/training/<model>_selection/.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
