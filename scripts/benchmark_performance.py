#!/usr/bin/env python3
"""Standalone BFS2 performance benchmark: segmentation + denoise settings sweep.

Runs entirely from the CLI — no Claude, no notebook. Point it at an installed
BFS2 (the venv python + BFS_cli.py), a base parameter CSV, and a project that
already has preprocessed inputs; it runs each variant strictly sequentially on
one pinned GPU, polls nvidia-smi for peak GPU memory during every run, and
writes results.csv + RESULTS.md with device name, driver version, dims, wall
times, per-compartment inference times, object counts, and peak VRAM.

Example (Windows, from the installer directory):

    .venv\\Scripts\\python.exe scripts\\benchmark_performance.py ^
        --bfs-python .venv\\Scripts\\python.exe ^
        --cli BFS_cli.py ^
        --base-config F:\\proj\\configs\\processing_parameters.csv ^
        --project-root F:\\proj ^
        --out F:\\BFS2_perf_benchmark ^
        --gpu 1 --keep-outputs

Variant matrix (segmentation A-G, slots sweep S1-S4, batch sweep T8-T128, denoise
P/Q/R) is defined in VARIANTS below; select a subset with --variants. There is no
H: it measured seg_compile_model (torch.compile), which was removed after it was
shown to be slower AND heavier than plain PyTorch -- the numbers are kept in
docs/performance-benchmark.md as the evidence for that removal.
The Cellpose-default baseline is variant A (PyTorch fp32, no ROI crop, no
downsampling). Run each machine/driver separately and keep the emitted
metadata block with the numbers — results are only comparable within one
(GPU, driver) pair.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TypedDict

# ---------------------------------------------------------------------------
# Variant matrix
# ---------------------------------------------------------------------------

SEG_COMMON = {"seg_skip_if_exists": "False"}

# name -> (stage, param overrides)
VARIANTS: dict[str, tuple[str, dict[str, str]]] = {
    # -- segmentation core matrix --
    "A_cp_default": (
        "segment",
        {
            "seg_use_tensorrt": "False",
            "seg_use_bfloat16": "False",
            "seg_downsample": "1",
            "seg_roi_enable": "False",
        },
    ),
    "B_bf16": (
        "segment",
        {
            "seg_use_tensorrt": "False",
            "seg_use_bfloat16": "True",
            "seg_downsample": "1",
            "seg_roi_enable": "False",
        },
    ),
    "C_roi": (
        "segment",
        {
            "seg_use_tensorrt": "False",
            "seg_use_bfloat16": "False",
            "seg_downsample": "1",
            "seg_roi_enable": "True",
        },
    ),
    "D_ds2": (
        "segment",
        {
            "seg_use_tensorrt": "False",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "False",
        },
    ),
    "E_roi_ds2": (
        "segment",
        {
            "seg_use_tensorrt": "False",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
        },
    ),
    "F_trt_roi_ds2": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
        },
    ),
    "G_trt_only": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "1",
            "seg_roi_enable": "False",
        },
    ),
    # -- GPU slots sweep at the optimal preset (F) --
    # Every S*/T* variant repeats F's full setting set rather than inheriting from
    # the base config: a sweep variant that only overrides its own knob silently
    # measures whatever the base CSV happened to carry for the others, so two runs
    # with different base configs are not comparable.
    "S1_slots1": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "S2_slots2": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_gpu_slots_per_device": "2",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "S3_slots3": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_gpu_slots_per_device": "3",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "S4_slots4": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_gpu_slots_per_device": "4",
            "seg_gpu_auto_tune": "False",
        },
    ),
    # -- batch-size sweep at the optimal preset: VRAM is dominated by the
    # sliding-window tile batch, so this is the memory dial to characterize.
    # NOTE: a TRT engine is built per max-batch, so each of these builds its
    # own engine on first run (cached thereafter).
    "T8_batch8": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_batch_size": "8",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "T16_batch16": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_batch_size": "16",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "T32_batch32": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_batch_size": "32",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "T64_batch64": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_batch_size": "64",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    "T128_batch128": (
        "segment",
        {
            "seg_use_tensorrt": "True",
            "seg_use_bfloat16": "False",
            "seg_downsample": "2",
            "seg_roi_enable": "True",
            "seg_batch_size": "128",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "False",
        },
    ),
    # -- denoise --
    "P_pytorch": (
        "preprocess",
        {
            "label_free_enabled": "false",
            "denoise_skip_if_exists": "False",
            "denoise_use_tensorrt": "False",
            "denoise_use_bfloat16": "False",
        },
    ),
    "Q_bf16": (
        "preprocess",
        {
            "label_free_enabled": "false",
            "denoise_skip_if_exists": "False",
            "denoise_use_tensorrt": "False",
            "denoise_use_bfloat16": "True",
        },
    ),
    "R_trt": (
        "preprocess",
        {
            "label_free_enabled": "false",
            "denoise_skip_if_exists": "False",
            "denoise_use_tensorrt": "True",
            "denoise_use_bfloat16": "False",
        },
    ),
}

TS = r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)"


class BenchmarkRow(TypedDict, total=False):
    """One variant's measurement. A heterogeneous record, so a TypedDict.

    Every key here must also appear in RESULT_FIELDS: the CSV writer runs with
    extrasaction="raise", so a typo fails the run instead of being silently
    dropped from the report (the default "ignore" hid exactly that).
    """

    variant: str
    stage: str
    wall_s: float
    nuclei_inference_s: float | None
    cyto_inference_s: float | None
    denoise_phase_s: float | None
    nuclei_objects: int | None
    cyto_objects: int | None
    dims: str | None
    peak_gpu_mem_mib: int | str
    peak_gpu_util_pct: int | str
    mean_gpu_util_pct: float | str
    gpu_busy_fraction: float | str
    gpu_telemetry_ok: bool
    gpu_telemetry_errors: int
    gpu_telemetry_last_error: str
    trt_engaged: bool
    trt_fell_back: bool
    succeeded: bool
    returncode: int | str
    timed_out: bool
    gpu_samples: int
    overrides: str


# ---------------------------------------------------------------------------
# GPU telemetry
# ---------------------------------------------------------------------------


#: Drivers differ in how they label the CUDA line: older ones print
#: "CUDA Version: 13.2", the 610.x series prints "CUDA UMD Version: 13.3".
#: Matching only the former recorded an EMPTY cuda_version on exactly the driver
#: whose CUDA release we needed to identify -- which is the whole point of
#: stamping results with it. Owned here so a test cannot widen a private copy and
#: still pass while this one stays narrow.
CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+\w+)?\s+Version:\s*([\d.]+)")


def _nvidia_smi() -> str:
    """Locate nvidia-smi (PATH first, then the Windows default)."""
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    win = Path("C:/Windows/System32/nvidia-smi.exe")
    if win.exists():
        return str(win)
    raise FileNotFoundError("nvidia-smi not found on PATH")


def gpu_metadata() -> dict[str, str]:
    smi = _nvidia_smi()
    q = subprocess.run(
        [smi, "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if q.returncode != 0:
        # Never let a telemetry failure masquerade as "no GPUs": the whole point of
        # this block is to stamp the results with the device and driver they belong to.
        raise RuntimeError(f"nvidia-smi --query-gpu failed (rc={q.returncode}): {q.stderr.strip()[:300]}")
    banner = subprocess.run([smi], capture_output=True, text=True, timeout=30).stdout
    cuda = ""
    m = CUDA_VERSION_RE.search(banner)
    if m:
        cuda = m.group(1)
    return {"gpus": q.stdout.strip(), "cuda_version": cuda}


def wait_for_idle_gpus(
    *,
    max_util_pct: int = 10,
    max_used_mib: int = 2048,
    sustained_s: int = 300,
    poll_s: int = 60,
    timeout_s: int = 0,
) -> bool:
    """Block until every GPU has been idle continuously for ``sustained_s``.

    A single-instant check is not enough: a training job between phases reads
    0% for a moment, and a benchmark started in that window gets its wall-clock
    numbers wrecked when the job resumes (observed — per-timepoint times of
    45/74/40/88 s against an uncontended 36 s). Requiring the idle state to
    HOLD, and checking memory as well as utilization, avoids starting into a
    lull. Returns False on timeout.
    """
    smi = _nvidia_smi()
    query = [smi, "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
    idle_since: float | None = None
    started = time.monotonic()
    while True:
        try:
            out = subprocess.run(query, capture_output=True, text=True, timeout=30).stdout
            rows = [r.split(",") for r in out.strip().splitlines() if r.strip()]
            busy = [
                f"GPU{r[0].strip()} util={r[1].strip()}% mem={r[2].strip()}MiB"
                for r in rows
                if int(r[1]) > max_util_pct or int(r[2]) > max_used_mib
            ]
        except Exception as exc:  # noqa: BLE001 — never let telemetry abort the wait
            print(f"  idle-gate: nvidia-smi read failed ({exc}); retrying", flush=True)
            busy = ["unknown"]
        now = time.monotonic()
        if busy:
            if idle_since is not None:
                print(f"  idle-gate: GPUs busy again ({'; '.join(busy)}) — restarting the clock", flush=True)
            idle_since = None
        else:
            if idle_since is None:
                idle_since = now
                print(f"  idle-gate: all GPUs idle, need {sustained_s}s sustained", flush=True)
            elif now - idle_since >= sustained_s:
                print(f"  idle-gate: idle for {int(now - idle_since)}s — starting", flush=True)
                return True
        if timeout_s and now - started > timeout_s:
            print(f"  idle-gate: timed out after {timeout_s}s waiting for idle GPUs", flush=True)
            return False
        time.sleep(poll_s)


class GpuPeakSampler:
    """Background thread sampling one GPU's memory.used / utilization via nvidia-smi."""

    def __init__(self, gpu_index: int, interval_s: float = 1.0):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.peak_mem_mib = 0
        self.peak_util = 0
        self.samples = 0
        # Mean utilization answers the duty-cycle question that peak cannot: a
        # GPU-bound run sits near 100, while one dominated by startup / ROI
        # detection / mask writes shows that idle time in the mean.
        self._util_sum = 0
        self._busy_samples = 0
        # A run whose sampling never succeeded must be reported as unknown, not as
        # 0 MiB / 0% — an invalid GPU index or a driver hiccup would otherwise look
        # like a genuinely idle device and a suspiciously cheap variant.
        self.errors = 0
        self.last_error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        smi = _nvidia_smi()
        query = [
            smi,
            f"--id={self.gpu_index}",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.run(query, capture_output=True, text=True, timeout=10).stdout
                mem_s, util_s = out.strip().splitlines()[0].split(",")
                self.peak_mem_mib = max(self.peak_mem_mib, int(mem_s))
                util = int(util_s)
                self.peak_util = max(self.peak_util, util)
                self._util_sum += util
                if util >= 50:
                    self._busy_samples += 1
                self.samples += 1
            except Exception as exc:  # noqa: BLE001 — a missed sample must never kill the benchmark
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuPeakSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    @property
    def ok(self) -> bool:
        """True when at least one sample succeeded, so the numbers mean something."""
        return self.samples > 0

    @property
    def mean_util(self) -> float | str:
        """Mean GPU utilization over the run (duty cycle), or "N/A" if unsampled."""
        return round(self._util_sum / self.samples, 1) if self.samples else "N/A"

    @property
    def busy_fraction(self) -> float | str:
        """Fraction of samples with the GPU at >=50% utilization, or "N/A"."""
        return round(self._busy_samples / self.samples, 3) if self.samples else "N/A"

    @property
    def peak_mem(self) -> int | str:
        return self.peak_mem_mib if self.samples else "N/A"

    @property
    def peak_utilization(self) -> int | str:
        return self.peak_util if self.samples else "N/A"


# ---------------------------------------------------------------------------
# Config + log handling
# ---------------------------------------------------------------------------


def write_variant_config(base: Path, out: Path, overrides: dict[str, str]) -> None:
    """CSV-aware override writer — never sed: quoted values ('0,1') survive."""
    rows = list(csv.reader(open(base, newline="", encoding="utf-8-sig")))
    seen = set()
    for r in rows:
        if r and r[0] in overrides:
            r[1] = overrides[r[0]]
            seen.add(r[0])
    missing = set(overrides) - seen
    if missing:
        raise KeyError(f"params not present in base config: {sorted(missing)}")
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    out.write_text(buf.getvalue(), encoding="utf-8")


def _span_s(log: str, start_pat: str, end_pat: str) -> float | None:
    """Seconds between the first log line matching each pattern (timestamped lines)."""
    t0 = re.search(TS + r".*" + start_pat, log)
    t1 = re.search(TS + r".*" + end_pat, log)
    if not (t0 and t1):
        return None
    from datetime import datetime

    f = "%Y-%m-%dT%H:%M:%S.%f"
    return (datetime.strptime(t1.group(1), f) - datetime.strptime(t0.group(1), f)).total_seconds()


def parse_run_log(log: str, stage: str) -> dict[str, object]:
    """Pull the metrics the tables need out of one run's combined output."""
    out: dict[str, object] = {}
    if stage == "segment":
        for comp in ("nuclei", "cyto"):
            m = re.search(rf"{comp}_cellpose_inference completed in ([\d.]+)s", log)
            out[f"{comp}_inference_s"] = float(m.group(1)) if m else None
        objs = re.findall(r"Found (\d+) objects", log)
        out["nuclei_objects"] = int(objs[0]) if objs else None
        out["cyto_objects"] = int(objs[1]) if len(objs) > 1 else None
        m = re.search(r"shape=\((\d+), (\d+), (\d+)\)", log)
        out["dims"] = "x".join(m.groups()) if m else None
        out["trt_engaged"] = "TRT engine active" in log
    else:  # denoise via preprocess
        out["denoise_phase_s"] = _span_s(log, r"Resolved cp3_python", r"\[Denoise\] Complete")
        out["trt_engaged"] = "TensorRT engine active" in log
        out["trt_fell_back"] = ("TensorRT unavailable" in log) or ("falling back" in log.lower())
    out["succeeded"] = "Batch Complete: 1/1 succeeded" in log
    return out


class DestructiveCleanupRefused(RuntimeError):
    """Raised when a variant needs to delete project artifacts without permission."""


def clear_checkpoints(project_root: Path, *, allow_destructive: bool) -> None:
    """Remove the batch checkpoint + processed-list so a variant actually re-runs.

    These are BFS's own resume markers, but they live in the user's project, and a
    benchmark has no business deleting anything there unasked — the same is true of
    the denoised outputs a denoise variant must clear. Both are gated behind
    --allow-destructive-cleanup, and failures raise instead of being swallowed: a
    cleanup that silently did nothing yields a "0.5 s" variant that only measured
    skip-if-exists.
    """
    targets = [project_root / ".checkpoints", *project_root.glob("*.processed.csv")]
    present = [t for t in targets if t.exists()]
    if not present:
        return
    if not allow_destructive:
        raise DestructiveCleanupRefused(
            "This variant needs to remove BFS resume markers in the project so it "
            f"re-runs instead of skipping: {', '.join(str(t) for t in present)}. "
            "Re-run with --allow-destructive-cleanup, or point --project-root at a "
            "copy of the project."
        )
    for t in present:
        if t.is_dir():
            shutil.rmtree(t)
        else:
            t.unlink()


def preserve_outputs(log: str, out_dir: Path, name: str) -> None:
    """Copy this variant's mask output dir so every run's stacks are kept."""
    # Match to end-of-line, not \S+: a Windows project path routinely contains
    # spaces ("C:/Users/First Last/..."), and \S+ silently truncates at the first
    # one, so the copy step looked for a directory that does not exist and quietly
    # preserved nothing.
    m = re.search(r"Segmentation output:\s*(.+?)\s*$", log, re.M)
    if not m:
        return
    src = Path(m.group(1))
    # the printed path is the per-scene dir; keep its parent (the *_3d_flows dir)
    src = src.parent if src.name.endswith("_S0") or "_S" in src.name else src
    if src.exists():
        dest = out_dir / "outputs" / name
        shutil.copytree(src, dest, dirs_exist_ok=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_variant(
    name: str, stage: str, overrides: dict[str, str], args: argparse.Namespace, out_dir: Path
) -> dict[str, object]:
    base = Path(args.base_config)
    cfg = out_dir / "configs" / f"{name}.csv"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    pin = {
        "gpu_device": str(args.gpu),
        "gpu_devices": str(args.gpu),
        "seg_gpu_device": str(args.gpu),
        "seg_gpu_devices": str(args.gpu),
        "denoise_cuda_visible_devices": str(args.gpu),
    }
    write_variant_config(base, cfg, {**SEG_COMMON, **overrides, **pin})

    clear_checkpoints(Path(args.project_root), allow_destructive=args.allow_destructive_cleanup)
    if stage == "preprocess":
        # Force a real denoise: the orchestrator skips on existing output regardless
        # of denoise_skip_if_exists, so the denoised dir must not pre-exist. This is
        # real user output, so it is only ever MOVED aside, never deleted, and only
        # with explicit permission.
        stale = [d for d in Path(args.project_root).glob("preprocessed/*Denoised*") if not d.name.endswith(".bench-bak")]
        if stale and not args.allow_destructive_cleanup:
            raise DestructiveCleanupRefused(
                "A denoise variant needs the existing denoised output moved aside so it "
                f"re-runs instead of skipping: {', '.join(str(d) for d in stale)}. Re-run "
                "with --allow-destructive-cleanup (the directory is renamed *.bench-bak, "
                "not deleted), or point --project-root at a copy of the project."
            )
        for d in stale:
            backup = d.with_name(d.name + ".bench-bak")
            if backup.exists():
                shutil.rmtree(backup)
            d.rename(backup)
            print(f"  moved {d.name} -> {backup.name} (restore it if you need that output)", flush=True)

    log_path = out_dir / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] start ({stage})", flush=True)
    t0 = time.monotonic()
    timed_out = False
    returncode: int | str
    with GpuPeakSampler(args.gpu) as sampler, open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        try:
            proc = subprocess.run(
                [args.bfs_python, args.cli, stage, f"--params_csv={cfg}"],
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            # One stuck variant must not discard the sweep: record it and carry on,
            # so results.csv still holds every variant that did finish.
            timed_out = True
            returncode = "timeout"
            print(f"[{name}] TIMEOUT after {args.timeout}s — recorded and skipped", flush=True)
    wall = time.monotonic() - t0
    log = log_path.read_text(encoding="utf-8", errors="replace")

    row: BenchmarkRow = {
        "variant": name,
        "stage": stage,
        "wall_s": round(wall, 1),
        "peak_gpu_mem_mib": sampler.peak_mem,
        "peak_gpu_util_pct": sampler.peak_utilization,
        "mean_gpu_util_pct": sampler.mean_util,
        "gpu_busy_fraction": sampler.busy_fraction,
        "gpu_samples": sampler.samples,
        "timed_out": timed_out,
        "gpu_telemetry_ok": sampler.ok,
        "gpu_telemetry_errors": sampler.errors,
        "gpu_telemetry_last_error": sampler.last_error,
        "returncode": returncode,
    }
    row.update(parse_run_log(log, stage))
    row["overrides"] = json.dumps(overrides, sort_keys=True)
    if args.keep_outputs and stage == "segment":
        preserve_outputs(log, out_dir, name)
    if not sampler.ok:
        print(
            f"[{name}] WARNING: no GPU telemetry collected ({sampler.errors} failed samples; "
            f"last: {sampler.last_error}) — memory/utilization reported as N/A",
            flush=True,
        )
    print(
        f"[{name}] done: wall={wall:.1f}s peak_mem={sampler.peak_mem}MiB ok={row['succeeded']}",
        flush=True,
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bfs-python", required=True, help="python.exe of the installed BFS2 venv")
    ap.add_argument("--cli", required=True, help="path to BFS_cli.py")
    ap.add_argument("--base-config", required=True, help="base processing_parameters CSV (a working project config)")
    ap.add_argument("--project-root", required=True, help="project root (resume markers are cleared per run)")
    ap.add_argument("--out", required=True, help="results directory")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index every run is pinned to")
    ap.add_argument(
        "--variants",
        nargs="*",
        default=list(VARIANTS),
        help="subset to run (default: all)",
    )
    ap.add_argument(
        "--keep-outputs",
        action="store_true",
        help="copy each segmentation variant's mask output into <out>/outputs/<variant>",
    )
    ap.add_argument("--timeout", type=int, default=7200, help="per-variant timeout, seconds")
    ap.add_argument(
        "--allow-destructive-cleanup",
        action="store_true",
        help="permit removing BFS resume markers (.checkpoints, *.processed.csv) and renaming "
        "existing denoised output to *.bench-bak in --project-root, so variants re-run instead "
        "of skipping. Without this the run refuses rather than touching your project.",
    )
    ap.add_argument(
        "--wait-for-idle",
        action="store_true",
        help="wait until every GPU is idle and STAYS idle before starting (see --idle-sustained). "
        "Use on a shared box: a benchmark started during a lull in someone else's job produces "
        "wall-clock numbers that look like a regression.",
    )
    ap.add_argument("--idle-sustained", type=int, default=300, help="seconds of continuous idle required")
    ap.add_argument("--idle-timeout", type=int, default=0, help="give up after N seconds (0 = wait forever)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.wait_for_idle and not wait_for_idle_gpus(
        sustained_s=args.idle_sustained, timeout_s=args.idle_timeout
    ):
        print("Aborting: GPUs never went idle.", file=sys.stderr)
        return 2

    meta = gpu_metadata()
    meta["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["pinned_gpu"] = args.gpu
    meta["base_config"] = str(args.base_config)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"GPU(s): {meta['gpus']} | CUDA {meta['cuda_version']}", flush=True)

    rows = []
    unknown: list[str] = []
    for name in args.variants:
        if name not in VARIANTS:
            unknown.append(name)
            print(f"unknown variant {name!r}, skipping", flush=True)
            continue
        stage, overrides = VARIANTS[name]
        rows.append(run_variant(name, stage, overrides, args, out_dir))

    fields = [
        "variant",
        "stage",
        "wall_s",
        "nuclei_inference_s",
        "cyto_inference_s",
        "denoise_phase_s",
        "nuclei_objects",
        "cyto_objects",
        "dims",
        "peak_gpu_mem_mib",
        "peak_gpu_util_pct",
        "mean_gpu_util_pct",
        "gpu_busy_fraction",
        "gpu_telemetry_ok",
        "gpu_telemetry_errors",
        "gpu_telemetry_last_error",
        "trt_engaged",
        "trt_fell_back",
        "succeeded",
        "returncode",
        "timed_out",
        "gpu_samples",
        "overrides",
    ]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        # raise, not ignore: a misspelled key must fail the run rather than
        # vanish from the report and look like a missing measurement.
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# BFS2 benchmark — {meta['timestamp']}",
        f"GPU: {meta['gpus']} | CUDA {meta['cuda_version']} | pinned GPU {args.gpu}",
        "",
        "| variant | stage | wall s | nuc inf s | cyto inf s | denoise s | objects n/c | peak VRAM MiB | TRT |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            "| {variant} | {stage} | {wall_s} | {nuclei_inference_s} | {cyto_inference_s} | "
            "{denoise_phase_s} | {nuclei_objects}/{cyto_objects} | {peak_gpu_mem_mib} | {trt_engaged} |".format(
                **{
                    k: r.get(k, "")
                    for k in (
                        "variant",
                        "stage",
                        "wall_s",
                        "nuclei_inference_s",
                        "cyto_inference_s",
                        "denoise_phase_s",
                        "nuclei_objects",
                        "cyto_objects",
                        "peak_gpu_mem_mib",
                        "trt_engaged",
                    )
                }
            )
        )
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'results.csv'} and RESULTS.md", flush=True)

    # A typo in --variants must not look like a clean run: without this,
    # `--variants F_trt_roids2` wrote an empty results.csv and exited 0.
    if unknown:
        print(
            f"ERROR: unknown variant(s) requested and skipped: {', '.join(unknown)}. "
            f"Known: {', '.join(VARIANTS)}",
            file=sys.stderr,
        )
    if not rows:
        print("ERROR: no variant ran — nothing was measured.", file=sys.stderr)
        return 2
    if unknown:
        return 2
    failed = [str(r["variant"]) for r in rows if not r["succeeded"]]
    if failed:
        print(f"ERROR: variant(s) did not succeed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
