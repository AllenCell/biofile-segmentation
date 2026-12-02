"""Run a grid sweep of a single stage and rank the combinations.

For each parameter combination the runner derives a params CSV (base + the
combo's overrides), runs the target stage headless into an isolated scratch dir,
and scores the output. To avoid re-running upstream stages, an existing
preprocessed directory is symlinked into each scratch dir, so e.g. a ``segment``
sweep reuses the same denoised TIFFs and only re-segments.

The actual stage invocation is injectable (``stage_runner``) so the orchestration
is unit-testable without launching ``bfs`` or a GPU.
"""

from __future__ import annotations

import functools
import logging
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .metrics import score_output

logger = logging.getLogger(__name__)

# (params_csv, dataset_csv, stage, output_dir, gpu) -> (ok, log_tail)
StageRunner = Callable[[str, str, str, str, bool], tuple[bool, str]]


@dataclass
class ComboResult:
    index: int
    overrides: dict[str, str]
    ok: bool
    metric: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error: str = ""


def derive_params_csv(base_csv: str | Path, overrides: dict[str, str], out_csv: str | Path) -> Path:
    """Write ``base_csv`` with ``overrides`` applied, preserving the 4-column layout.

    Updates the ``Value`` of each overridden ``Parameter`` (appending a row if the
    parameter is absent). Returns the written path.
    """
    import pandas as pd

    df = pd.read_csv(
        base_csv, header=None, names=["Parameter", "Value", "Stage", "Description"], dtype=str, keep_default_na=False
    )
    for name, value in overrides.items():
        mask = df["Parameter"] == name
        if mask.any():
            df.loc[mask, "Value"] = value
        else:
            df.loc[len(df)] = [name, value, "", "tuned override"]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, header=False, index=False)
    return out_csv


def _default_stage_runner(
    params_csv: str,
    dataset_csv: str,
    stage: str,
    output_dir: str,
    gpu: bool,
    *,
    timeout: float | None = None,
    command: Sequence[str] = ("bfs",),
) -> tuple[bool, str]:
    """Run one stage via ``bfs batch`` as a subprocess (isolated output dir).

    ``timeout`` (seconds) bounds a single combo so one hung run can't block the
    whole sweep; on expiry the combo is reported failed. ``command`` is how to
    invoke the CLI; the GUI passes this interpreter running ``bfs2.cli.main``
    (``AssistantTools._batch_command``) because a GUI-launched process need not have
    ``bfs`` on PATH.
    """
    cmd = [
        *command,
        "batch",
        params_csv,
        dataset_csv,
        "--stages",
        stage,
        "--output-dir",
        output_dir,
        # Fire has no implicit negation for a bool keyword: "--no-gpu" is rejected
        # ("Could not consume arg", exit 2) and every combo of a CPU sweep was
        # reported failed without the stage ever running.
        f"--gpu={gpu}",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"stage run timed out after {timeout}s"
    # N30: success is the exit code, nothing else. The old extra condition
    # `"succeeded" in proc.stdout` matches the FAILURE summary too — a run that
    # processed nothing prints "Batch Complete: 0/3 succeeded, 3 failed" — so a
    # fully-failed combo was scored and could win the sweep.
    #
    # The exit code is meaningful because `bfs2.cli_entry.main` exits with the
    # console command's return value -- that propagation is N29, delivered by
    # #602 (fix/cli-exit-codes), which merges before this PR. Before it, `bfs
    # batch` exited 0 even when every file failed. The scratch-dir reset in `run_grid` is the second line of
    # defence: a combo that produces no output fails at scoring rather than being
    # scored against whatever the previous sweep left behind.
    ok = proc.returncode == 0
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
    return ok, tail


def _link_preprocessed(scratch: Path, reuse_preprocess: Path) -> None:
    """Symlink an existing preprocessed/ tree into the scratch dir.

    ``reuse_preprocess`` may point at ``<project>/preprocessed`` (whole dir) or a
    single source subfolder; either way it is exposed under
    ``<scratch>/preprocessed`` so the tuned stage finds its input.
    """
    dest = scratch / "preprocessed"
    src = reuse_preprocess
    if src.name != "preprocessed" and (src.parent.name == "preprocessed" or src.is_dir()):
        # A single source subfolder (…/preprocessed/FixedOffsetCorrected_Denoised_Crop):
        # expose its parent so the stage's folder resolution still works.
        if src.parent.name == "preprocessed":
            src = src.parent
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():  # idempotent: tolerate a re-run/leftover link
        return
    dest.symlink_to(src.resolve(), target_is_directory=True)


def run_grid(
    *,
    base_params_csv: str | Path,
    dataset_csv: str | Path,
    stage: str,
    combos: Sequence[dict[str, str]],
    metric: str | None,
    scratch_root: str | Path,
    reuse_preprocess: str | Path | None = None,
    gpu: bool = True,
    max_combos: int = 64,
    timeout: float | None = None,
    stage_runner: StageRunner | None = None,
) -> list[ComboResult]:
    """Run every combo, score it, and return results in input order.

    Combos beyond ``max_combos`` are skipped with a logged warning (never
    silently dropped). A combo whose stage run fails or whose output can't be
    scored is recorded with ``ok=False`` and its error, not raised — so one bad
    point doesn't abort the sweep.
    """
    runner = stage_runner or functools.partial(_default_stage_runner, timeout=timeout)
    scratch_root = Path(scratch_root)
    results: list[ComboResult] = []

    if len(combos) > max_combos:
        logger.warning(
            "Grid has %d combos > --max-combos %d; running the first %d only. Narrow the grid or raise --max-combos.",
            len(combos),
            max_combos,
            max_combos,
        )
    run_combos = list(combos[:max_combos])

    for i, overrides in enumerate(run_combos):
        # Everything that can fail per-combo (scratch setup, symlink, CSV derive,
        # the stage run itself) is inside the try so one bad combo is recorded
        # and skipped rather than aborting the whole sweep.
        t0 = time.perf_counter()
        try:
            scratch = scratch_root / f"combo_{i:03d}"
            # Start from an empty scratch dir. Re-running a sweep into the same
            # root otherwise left the previous run's outputs in place, so a combo
            # whose stage produced nothing was still scored — on stale results
            # from a different parameter set.
            #
            # A symlinked combo dir (e.g. parked on a fast local disk) must be
            # unlinked, not rmtree'd: rmtree refuses to recurse through a symlink,
            # ignore_errors swallowed that, and the following mkdir(exist_ok=True)
            # then followed the surviving link straight back into the stale target.
            # Failures are NOT suppressed — a scratch dir that could not be cleared
            # is exactly the condition this reset exists to prevent, so it must
            # fail the combo (outer except) instead of scoring stale output.
            if scratch.is_symlink() or (scratch.exists() and not scratch.is_dir()):
                scratch.unlink()
            elif scratch.exists():
                shutil.rmtree(scratch)
            scratch.mkdir(parents=True, exist_ok=True)
            if reuse_preprocess is not None:
                _link_preprocessed(scratch, Path(reuse_preprocess))
            params_csv = derive_params_csv(base_params_csv, overrides, scratch / "params.csv")
            ok, tail = runner(str(params_csv), str(dataset_csv), stage, str(scratch), gpu)
        except Exception as exc:  # noqa: BLE001 - record, don't abort the sweep
            results.append(
                ComboResult(
                    i, overrides, ok=False, elapsed_s=time.perf_counter() - t0, error=f"combo setup/run failed: {exc}"
                )
            )
            continue
        elapsed = time.perf_counter() - t0

        if not ok:
            results.append(ComboResult(i, overrides, ok=False, elapsed_s=elapsed, error=tail or "stage run failed"))
            continue
        try:
            value, metrics = score_output(stage, scratch, metric)
        except Exception as exc:  # noqa: BLE001
            results.append(ComboResult(i, overrides, ok=False, elapsed_s=elapsed, error=f"scoring failed: {exc}"))
            continue
        results.append(ComboResult(i, overrides, ok=True, metric=value, metrics=metrics, elapsed_s=elapsed))
        logger.info("combo %d %s -> %s=%.4g (%.1fs)", i, overrides, metric or "metric", value, elapsed)

    return results


def rank_results(results: Sequence[ComboResult], *, maximize: bool = True) -> list[ComboResult]:
    """Successful combos sorted best-first; failed combos appended at the end."""
    ok = [r for r in results if r.ok and r.metric is not None]
    bad = [r for r in results if not (r.ok and r.metric is not None)]
    ok.sort(key=lambda r: r.metric, reverse=maximize)  # type: ignore[arg-type,return-value]
    return ok + bad


def results_to_rows(results: Sequence[ComboResult]) -> list[dict[str, Any]]:
    """Flatten results to rows for a CSV/parquet report."""
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {"combo": r.index, "ok": r.ok, "metric": r.metric, "elapsed_s": round(r.elapsed_s, 2)}
        row.update({f"param.{k}": v for k, v in r.overrides.items()})
        row.update({f"metric.{k}": v for k, v in r.metrics.items()})
        if r.error:
            row["error"] = r.error.splitlines()[-1] if r.error else ""
        rows.append(row)
    return rows
