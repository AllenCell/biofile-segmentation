#!/usr/bin/env python
"""CPSAM inference benchmark: eager vs Inductor/Triton vs Inductor/CuTeDSL.

Measures forward-pass latency of a fine-tuned Cellpose-SAM model under
different torch.compile backends and numeric precisions, plus end-to-end
throughput across 1 vs 2 GPUs via the existing BFS2 ``GPUDeviceScheduler``.

Designed for a dual-Blackwell workstation running PyTorch 2.11 / CUDA 13.2
(where the Inductor CuTeDSL codegen backend is the interesting new thing).

Usage
-----
    python scripts/bench_cpsam_compile.py \\
        --nd2 /path/to/test.nd2 \\
        --model /path/to/finetuned_cpsam.pt \\
        --nuclei-channel 0 \\
        --iters 20 --warmup 5 \\
        --output bench_results/

Outputs
-------
    bench_results/cpsam_compile_<YYYYmmdd_HHMMSS>.csv
    bench_results/cpsam_compile_<YYYYmmdd_HHMMSS>.md
    Markdown table also printed to stdout.

Notes
-----
- The CuTeDSL Inductor backend is experimental and the exact enablement flag
  has moved between torch nightlies. This script probes several plausible
  paths and logs which one activated (if any). If none do, the CuTeDSL row
  is skipped with a clear "unavailable" note rather than falling back
  silently to Triton.
- FP8 requires ``torchao``. If it isn't installed, FP8 rows are skipped.
- Mask outputs are hashed across backends; any mismatch is flagged so you
  don't chase a speedup that came from accidentally changing numerics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("bench_cpsam")


# ---------------------------------------------------------------------------
# CuTeDSL activation probing
# ---------------------------------------------------------------------------

# (config_path, value) pairs we'll try to set on torch._inductor.config.
# Different torch 2.11 builds have shipped slightly different attribute
# names for the CuTeDSL toggle; probing all of them makes the script robust
# across nightlies without the user having to guess.
_CUTEDSL_CONFIG_PROBES: list[tuple[str, Any]] = [
    ("cuda.use_cutedsl", True),
    ("cuda.codegen_backend", "cutedsl"),
    ("cuda_backend", "cutedsl"),
    ("cutlass.backend", "cutedsl"),
    ("cute_dsl.enabled", True),
]

_CUTEDSL_ENV_PROBES: list[tuple[str, str]] = [
    ("TORCHINDUCTOR_CUDA_BACKEND", "cutedsl"),
    ("TORCHINDUCTOR_CUTEDSL", "1"),
    ("TORCH_INDUCTOR_CUTEDSL", "1"),
]


def try_enable_cutedsl() -> tuple[bool, str, Callable[[], None]]:
    """Attempt to enable the Inductor CuTeDSL codegen backend.

    Returns (enabled, how, restore_fn).  ``how`` is a short human-readable
    string describing which toggle activated it, or an error message if none
    did.  ``restore_fn`` must be called by the caller *after* compilation to
    restore torch._inductor.config and os.environ to their original state so
    subsequent benchmarks (e.g. inductor_triton) run with a clean compiler
    state.

    Only torch._inductor.config attribute changes count as "success" —
    env-var writes always succeed and cannot confirm backend availability.
    """
    import torch
    from torch._inductor import config as inductor_config

    activated_config_paths: list[str] = []
    env_paths_set: list[str] = []

    # Snapshot originals so we can restore regardless of outcome.
    orig_config: dict[tuple, Any] = {}
    orig_env: dict[str, str | None] = {}

    for path, value in _CUTEDSL_CONFIG_PROBES:
        parts = path.split(".")
        node = inductor_config
        try:
            for part in parts[:-1]:
                node = getattr(node, part)
            if hasattr(node, parts[-1]):
                # Snapshot before mutating.
                orig_config[(id(node), parts[-1])] = (node, parts[-1], getattr(node, parts[-1]))
                setattr(node, parts[-1], value)
                activated_config_paths.append(f"torch._inductor.config.{path}={value!r}")
        except AttributeError:
            continue

    # Set env vars (always succeeds, so don't count toward success).
    for env_key, env_val in _CUTEDSL_ENV_PROBES:
        orig_env[env_key] = os.environ.get(env_key)
        os.environ[env_key] = env_val
        env_paths_set.append(f"env:{env_key}={env_val}")

    def _restore() -> None:
        for _key, (node, attr, orig_val) in orig_config.items():
            setattr(node, attr, orig_val)
        for env_key, orig_val in orig_env.items():
            if orig_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = orig_val

    torch_version = getattr(torch, "__version__", "unknown")
    # Success is determined solely by whether any inductor config flag existed.
    all_tried = activated_config_paths + env_paths_set
    if activated_config_paths:
        return True, (
            f"torch=={torch_version}; activated: "
            + ", ".join(all_tried)
            + " (verify post-compile that CuTeDSL kernels actually ran)"
        ), _restore
    return False, f"torch=={torch_version}: no known CuTeDSL flag recognized", _restore


# ---------------------------------------------------------------------------
# Model + data loading
# ---------------------------------------------------------------------------


def load_model(model_path: str, device: Any) -> Any:
    """Load a fine-tuned Cellpose-SAM model onto ``device``."""
    from cellpose import models as cp_models

    logger.info("Loading Cellpose-SAM model: %s (device=%s)", model_path, device)
    model = cp_models.CellposeModel(
        gpu=True,
        pretrained_model=model_path,
        device=device,
    )
    model.net.eval()
    return model


def load_nd2_volume(nd2_path: str, nuclei_channel: int) -> Any:
    """Read a single timepoint's nuclei channel from an ND2 file.

    Returns a 3D (Z, Y, X) uint16 volume. Falls back to the first TCZYX
    timepoint if the file has time dimension.
    """
    import nd2
    import numpy as np

    logger.info("Reading ND2 volume: %s (nuclei channel=%d)", nd2_path, nuclei_channel)
    with nd2.ND2File(nd2_path) as f:
        arr = f.asarray()  # usually (T, C, Z, Y, X) or a subset
        axes = getattr(f, "axes", "").upper()

    # Normalize to (Z, Y, X) for the nuclei channel.
    if arr.ndim == 5:  # TCZYX
        arr = arr[0, nuclei_channel]
    elif arr.ndim == 4:
        # Inspect ND2 axes metadata to distinguish CZYX from TZYX.
        if "C" in axes:
            arr = arr[nuclei_channel]
        elif "T" in axes:
            if nuclei_channel != 0:
                raise ValueError(
                    f"ND2 file axes are '{axes}' (no channel dimension). "
                    f"Cannot select nuclei_channel={nuclei_channel}. "
                    "Use --nuclei-channel 0 for time-series files without a channel axis."
                )
            arr = arr[0]
        else:
            # Axes metadata unavailable; fall back assuming CZYX and warn.
            logger.warning(
                "4D ND2 axes metadata unavailable (axes=%r); assuming CZYX and indexing by nuclei_channel=%d",
                axes,
                nuclei_channel,
            )
            arr = arr[nuclei_channel]
    elif arr.ndim == 3:  # ZYX
        pass
    else:
        raise ValueError(f"Unexpected ND2 array shape: {arr.shape}")

    return np.asarray(arr, dtype=np.uint16)


# ---------------------------------------------------------------------------
# Compile / precision transforms
# ---------------------------------------------------------------------------


@dataclass
class BackendConfig:
    name: str  # "eager" | "inductor_triton" | "inductor_cutedsl"
    precision: str  # "bf16" | "fp8"
    available: bool = True
    skip_reason: str = ""
    notes: list[str] = field(default_factory=list)


def configure_model(model: Any, cfg: BackendConfig) -> Any:
    """Wrap ``model.net`` with compile + precision per cfg. Returns model."""
    import torch

    net = model.net

    # Precision first (static weight cast), then compile on top.
    if cfg.precision == "bf16":
        net = net.to(dtype=torch.bfloat16)
    elif cfg.precision == "fp8":
        try:
            from torchao.quantization import (
                float8_dynamic_activation_float8_weight,
                quantize_,
            )

            # Dynamic activation FP8 + weight FP8 — the usual Blackwell recipe.
            quantize_(net, float8_dynamic_activation_float8_weight())
            cfg.notes.append("fp8 via torchao float8_dynamic_activation_float8_weight")
        except ImportError:
            cfg.available = False
            cfg.skip_reason = "torchao not installed"
            return model

    if cfg.name == "eager":
        pass  # no compile
    elif cfg.name == "inductor_triton":
        net = torch.compile(net, backend="inductor", mode="max-autotune")
    elif cfg.name == "inductor_cutedsl":
        enabled, how, restore = try_enable_cutedsl()
        cfg.notes.append(f"cutedsl probe: {how}")
        if not enabled:
            restore()
            cfg.available = False
            cfg.skip_reason = "cutedsl toggle not detected"
            return model
        try:
            net = torch.compile(net, backend="inductor", mode="max-autotune")
        finally:
            restore()
    else:
        raise ValueError(f"unknown backend: {cfg.name}")

    model.net = net
    return model


# ---------------------------------------------------------------------------
# Benchmark loop
# ---------------------------------------------------------------------------


@dataclass
class BenchResult:
    backend: str
    precision: str
    gpu_mode: str  # "single_gpu" | "dual_gpu_rr"
    median_ms: float
    p95_ms: float
    peak_vram_mb: float
    mask_hash: str
    iters: int
    notes: str


def _cuda_sync(device: Any = None) -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _hash_masks(masks) -> str:
    import numpy as np

    arr = np.asarray(masks)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:12]


def run_single_gpu(
    model: Any,
    volume,
    iters: int,
    warmup: int,
    eval_kwargs: dict,
    device: Any = None,
) -> tuple[list[float], float, str]:
    """Run ``model.eval(volume)`` repeatedly on one GPU. Return (per-iter ms, peak MB, mask hash)."""
    import torch

    torch.cuda.reset_peak_memory_stats(device)

    # Warmup: includes compile time for Inductor backends
    for _ in range(warmup):
        model.eval(volume, **eval_kwargs)
        _cuda_sync(device)

    times_ms: list[float] = []
    last_masks = None
    for _ in range(iters):
        _cuda_sync(device)
        t0 = time.perf_counter()
        masks, _flows, _styles = model.eval(volume, **eval_kwargs)
        _cuda_sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_masks = masks

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    return times_ms, peak_mb, _hash_masks(last_masks)


def run_dual_gpu_throughput(
    load_model_fn: Callable[[Any], Any],
    volume,
    n_volumes: int,
    eval_kwargs: dict,
    devices: list[int],
) -> tuple[float, float]:
    """Submit ``n_volumes`` jobs through GPUDeviceScheduler across ``devices``.

    Returns (wall_time_s, throughput_vol_per_s).
    """
    import threading

    import torch

    from bfs2.utils.gpu_scheduler import GPUDeviceScheduler

    # One model per device, kept hot.
    models_per_dev = {dev: load_model_fn(torch.device(f"cuda:{dev}")) for dev in devices}
    scheduler = GPUDeviceScheduler(devices=devices, slots_per_device=1, use_gpu=True)

    # Warm up each model before the timed section so compile overhead is excluded.
    for dev, m in models_per_dev.items():
        m.eval(volume, **eval_kwargs)
        torch.cuda.synchronize(dev)

    errors: list[BaseException] = []

    def _worker(_idx: int):
        try:
            with scheduler.acquire_any() as dev:
                m = models_per_dev[dev]
                m.eval(volume, **eval_kwargs)
                torch.cuda.synchronize(dev)
        except BaseException as e:  # noqa: BLE001 — surface any failure
            errors.append(e)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_volumes)]
    _cuda_sync()
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    _cuda_sync()
    wall = time.perf_counter() - t0

    if errors:
        raise errors[0]

    return wall, n_volumes / wall


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def build_configs() -> list[BackendConfig]:
    combos = []
    for precision in ("bf16", "fp8"):
        for backend in ("eager", "inductor_triton", "inductor_cutedsl"):
            combos.append(BackendConfig(name=backend, precision=precision))
    return combos


def format_markdown(results: list[BenchResult]) -> str:
    lines = [
        "| backend | precision | gpu_mode | median_ms | p95_ms | peak_vram_mb | mask_hash | iters | notes |",
        "|---|---|---|---:|---:|---:|---|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.backend} | {r.precision} | {r.gpu_mode} | "
            f"{r.median_ms:.2f} | {r.p95_ms:.2f} | {r.peak_vram_mb:.0f} | "
            f"`{r.mask_hash}` | {r.iters} | {r.notes} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nd2", required=True, type=str, help="Path to ND2 test file")
    parser.add_argument("--model", required=True, type=str, help="Path to fine-tuned CPSAM .pt")
    parser.add_argument("--nuclei-channel", type=int, default=0, help="Nuclei channel index (default 0)")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations (default 20)")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default 5)")
    parser.add_argument("--output", type=str, default="bench_results", help="Output directory for CSV/MD")
    parser.add_argument(
        "--gpus", type=str, default="0,1", help="Comma-separated GPU ids for dual-GPU throughput test (default 0,1)"
    )
    parser.add_argument(
        "--dual-gpu-volumes",
        type=int,
        default=8,
        help="How many volume segmentations to submit for throughput test (default 8)",
    )
    parser.add_argument("--skip-dual-gpu", action="store_true", help="Skip the multi-GPU throughput run")
    parser.add_argument("--diameter", type=float, default=30.0, help="Cellpose diameter kwarg")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Imports deferred so --help works without a full ML stack.
    import numpy as np  # noqa: F401
    import torch

    if not torch.cuda.is_available():
        logger.error("CUDA is not available; this benchmark requires GPUs.")
        return 2

    device_ids = [int(d) for d in args.gpus.split(",") if d.strip()]
    if not device_ids:
        logger.error("--gpus produced no device ids")
        return 2

    cuda_device_count = torch.cuda.device_count()
    invalid_ids = [d for d in device_ids if d >= cuda_device_count]
    if invalid_ids:
        logger.error(
            "--gpus specifies device(s) %s but only %d CUDA device(s) are available (valid range: 0..%d). "
            "Check `nvidia-smi` or reduce --gpus.",
            invalid_ids,
            cuda_device_count,
            cuda_device_count - 1,
        )
        return 2

    primary_device = torch.device(f"cuda:{device_ids[0]}")
    logger.info("Primary device: %s", primary_device)

    # Load volume once (re-used across all configs).
    volume = load_nd2_volume(args.nd2, args.nuclei_channel)
    logger.info("Volume shape: %s dtype=%s", volume.shape, volume.dtype)

    eval_kwargs = {
        "diameter": args.diameter,
        "do_3D": True,
        "channels": [0, 0],
    }

    # --- Single-GPU microbenchmark ---------------------------------------
    results: list[BenchResult] = []
    for cfg in build_configs():
        logger.info("=== Config: backend=%s precision=%s ===", cfg.name, cfg.precision)

        # Fresh model each config: compile state and quantization are
        # destructive, we don't want the previous config leaking in.
        model = load_model(args.model, primary_device)
        model = configure_model(model, cfg)

        if not cfg.available:
            logger.warning("Skipping %s/%s: %s", cfg.name, cfg.precision, cfg.skip_reason)
            results.append(
                BenchResult(
                    backend=cfg.name,
                    precision=cfg.precision,
                    gpu_mode="single_gpu",
                    median_ms=float("nan"),
                    p95_ms=float("nan"),
                    peak_vram_mb=float("nan"),
                    mask_hash="-",
                    iters=0,
                    notes=f"skipped: {cfg.skip_reason}",
                )
            )
            del model
            torch.cuda.empty_cache()
            continue

        try:
            times_ms, peak_mb, mask_hash = run_single_gpu(
                model,
                volume,
                iters=args.iters,
                warmup=args.warmup,
                eval_kwargs=eval_kwargs,
                device=primary_device,
            )
            results.append(
                BenchResult(
                    backend=cfg.name,
                    precision=cfg.precision,
                    gpu_mode="single_gpu",
                    median_ms=statistics.median(times_ms),
                    p95_ms=sorted(times_ms)[int(0.95 * (len(times_ms) - 1))],
                    peak_vram_mb=peak_mb,
                    mask_hash=mask_hash,
                    iters=args.iters,
                    notes="; ".join(cfg.notes) if cfg.notes else "",
                )
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("Config %s/%s crashed: %s", cfg.name, cfg.precision, e)
            results.append(
                BenchResult(
                    backend=cfg.name,
                    precision=cfg.precision,
                    gpu_mode="single_gpu",
                    median_ms=float("nan"),
                    p95_ms=float("nan"),
                    peak_vram_mb=float("nan"),
                    mask_hash="-",
                    iters=0,
                    notes=f"error: {type(e).__name__}: {e}",
                )
            )
        finally:
            del model
            torch.cuda.empty_cache()

    # --- Dual-GPU throughput ---------------------------------------------
    if not args.skip_dual_gpu and len(device_ids) >= 2:
        logger.info("=== Dual-GPU throughput: %d volumes across GPUs %s ===", args.dual_gpu_volumes, device_ids)
        # Use the best single-GPU config as the basis. Pick by median ms
        # among rows with valid measurements.
        candidates = [r for r in results if r.median_ms == r.median_ms]  # not NaN
        if candidates:
            best = min(candidates, key=lambda r: r.median_ms)
            logger.info("Dual-GPU config pinned to best single-GPU: %s/%s", best.backend, best.precision)

            cfg_tpl = BackendConfig(name=best.backend, precision=best.precision)

            def _make_model(dev):
                m = load_model(args.model, dev)
                # Shallow copy the template so we don't accumulate notes.
                return configure_model(m, BackendConfig(name=cfg_tpl.name, precision=cfg_tpl.precision))

            try:
                wall, thr = run_dual_gpu_throughput(
                    _make_model,
                    volume,
                    args.dual_gpu_volumes,
                    eval_kwargs=eval_kwargs,
                    devices=device_ids,
                )
                per_vol_ms = wall * 1000.0 / args.dual_gpu_volumes
                results.append(
                    BenchResult(
                        backend=best.backend,
                        precision=best.precision,
                        gpu_mode=f"dual_gpu_rr(n={len(device_ids)})",
                        median_ms=per_vol_ms,
                        p95_ms=float("nan"),
                        peak_vram_mb=float("nan"),
                        mask_hash="-",
                        iters=args.dual_gpu_volumes,
                        notes=f"{args.dual_gpu_volumes} vols in {wall:.2f}s → {thr:.2f} vol/s",
                    )
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("Dual-GPU throughput crashed: %s", e)
        else:
            logger.warning("No valid single-GPU baseline; skipping dual-GPU test.")

    # --- Report ----------------------------------------------------------
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    md = format_markdown(results)
    print("\n" + md + "\n")

    md_path = out_dir / f"cpsam_compile_{stamp}.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    csv_path = out_dir / f"cpsam_compile_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["backend", "precision", "gpu_mode", "median_ms", "p95_ms", "peak_vram_mb", "mask_hash", "iters", "notes"]
        )
        for r in results:
            w.writerow(
                [
                    r.backend,
                    r.precision,
                    r.gpu_mode,
                    r.median_ms,
                    r.p95_ms,
                    r.peak_vram_mb,
                    r.mask_hash,
                    r.iters,
                    r.notes,
                ]
            )

    logger.info("Wrote %s and %s", md_path, csv_path)

    # Mask-hash cross-check: identical inputs on different backends should
    # produce near-identical masks. We compare by hash of the quantized
    # output label map; perfect match isn't required (fp8 will differ from
    # bf16), but bf16/eager vs bf16/triton vs bf16/cutedsl SHOULD agree.
    bf16_rows = [r for r in results if r.precision == "bf16" and r.gpu_mode == "single_gpu" and r.mask_hash != "-"]
    hashes = {r.mask_hash for r in bf16_rows}
    if len(hashes) > 1:
        logger.warning(
            "bf16 mask hashes differ across backends: %s — numerical drift between "
            "backends; check before trusting any speedup numbers.",
            {r.backend: r.mask_hash for r in bf16_rows},
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
