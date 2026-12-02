import argparse
import contextlib
import gc
import os
import re
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Lock, Semaphore
from typing import Any

import numpy as np
from tifffile import imread, imwrite

_CHANNEL_TOKEN_RE = re.compile(r"(?:^|[_-])C(\d+)(?=_T\d|[_-](?!\d)|\.|$)", re.IGNORECASE)


def _fast_exit(code: int) -> None:
    """Flush streams, drop CUDA state, and exit immediately.

    Bypasses the Python/PyTorch destructor chain which can hang for 10+ minutes
    during CUDA context teardown on some driver/PyTorch combinations
    (observed on Blackwell + CUDA 13.0 + PyTorch 2.11).
    """
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            for dev in range(torch.cuda.device_count()):
                try:
                    torch.cuda.synchronize(dev)
                except Exception:
                    pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    except Exception:
        pass
    os._exit(code)


# ============================================================================
# Local implementations of xp utilities (self-contained for cp3 environment)
# ============================================================================
# IMPORTANT: Do NOT import CuPy here. CuPy initializes its own CUDA runtime
# at import time, which can conflict with PyTorch's bundled CUDA runtime
# (different versions), causing segfaults on Windows (0xC0000005).
# The runner only uses numpy for array operations.
cp = None
_HAS_CUPY = False

#: Same limit as ``bfs2.utils.tiff_writer.BIGTIFF_ABOVE_BYTES`` (this runner cannot import bfs2):
#: a compressed classic TIFF whose file passes 4 GiB raises ``struct.error`` half-written, and
#: below this uncompressed size a zstd volume cannot reach 4 GiB.
_BIGTIFF_ABOVE_BYTES = 2**32 - 2**25


def _write_zyx(path: str, data: np.ndarray, compression: str | None = None) -> None:
    """Write a (Z, Y, X) output stack, as BigTIFF when it could pass 4 GiB."""
    imwrite(
        path,
        data,
        bigtiff=data.nbytes > _BIGTIFF_ABOVE_BYTES,
        compression=compression,
        metadata={"axes": "ZYX"},
    )


def get_array_module_from_array(arr):
    """Get the array module (numpy or cupy) based on the input array's type."""
    if _HAS_CUPY and hasattr(arr, "__cuda_array_interface__"):
        return cp
    return np


def xp_percentile(arr, q, axis=None):
    """Compute percentile using appropriate backend based on input array."""
    xp = get_array_module_from_array(arr)
    return xp.percentile(arr, q, axis=axis)


def xp_clip(arr, a_min, a_max, out=None):
    """Clip array values using appropriate backend based on input array."""
    xp = get_array_module_from_array(arr)
    return xp.clip(arr, a_min, a_max, out=out)


# ============================================================================

try:
    import psutil  # optional, for memory logging

    _PSUTIL = True
except Exception:
    _PSUTIL = False


class PipelinedSaver:
    """Async saver that writes files in background while GPU continues processing."""

    def __init__(self, max_pending: int = 2, max_workers: int = 2):
        # Bound pending writes to avoid unbounded RAM growth when GPU inference
        # outpaces disk throughput (common with large 3D stacks).
        self.max_pending = max(1, int(max_pending))
        self._pending_sem = Semaphore(self.max_pending)
        self._futures_lock = Lock()
        self._stats_lock = Lock()
        self._submitted = 0
        self._completed = 0
        self._save_wait_ns = 0  # accumulated time blocked on _pending_sem.acquire()
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="saver")
        self.futures: list[Future[Any]] = []

    def save_async(self, path: str, data: np.ndarray, compression: str | None = None) -> int:
        """Queue a save operation to run in background.

        Returns ns spent blocked on the pending-writes semaphore so callers
        can attribute back-pressure to GPU worker threads.
        """
        # Block when pending writes reach max_pending to keep memory bounded.
        wait_start = time.perf_counter_ns()
        self._pending_sem.acquire()
        wait_ns = time.perf_counter_ns() - wait_start
        with self._stats_lock:
            self._save_wait_ns += wait_ns
        # If executor.submit() raises (e.g. shutdown race) the acquired permit
        # must be returned, else later saves block forever on the semaphore.
        try:
            future = self.executor.submit(_write_zyx, path, data, compression)
        except Exception:
            self._pending_sem.release()
            raise

        # Always release pending slot when write finishes (success or failure).
        def _release_slot(_fut):
            with self._stats_lock:
                self._completed += 1
            self._pending_sem.release()

        with self._stats_lock:
            self._submitted += 1

        future.add_done_callback(_release_slot)
        with self._futures_lock:
            self.futures.append(future)
        return wait_ns

    def wait_all(self) -> int:
        """Wait for all pending saves to complete.

        Returns the number of failed writes (0 = all succeeded).
        """
        with self._futures_lock:
            futures = list(self.futures)
            self.futures.clear()

        errors = 0
        for future in futures:
            try:
                future.result()
            except Exception as e:
                errors += 1
                print(f"[PipelinedSaver] Write failed: {e}", flush=True)
        if errors:
            print(f"[PipelinedSaver] {errors}/{len(futures)} write(s) failed", flush=True)
        return errors

    def shutdown(self) -> int:
        """Shutdown the executor. Returns number of failed writes."""
        errors = self.wait_all()
        self.executor.shutdown(wait=True)
        return errors

    def stats(self) -> tuple[int, int, int]:
        """Return (submitted, completed, pending)."""
        with self._stats_lock:
            submitted = int(self._submitted)
            completed = int(self._completed)
        return submitted, completed, max(0, submitted - completed)

    def save_wait_ns(self) -> int:
        """Total ns callers spent blocked on the pending-writes semaphore."""
        with self._stats_lock:
            return int(self._save_wait_ns)


@dataclass
class DenoiseTask:
    """A single denoising task with all required metadata."""

    t_idx: int
    channel: int
    vol: np.ndarray | None
    output_path: Path
    raw_output_path: Path | None = None
    rescale_params: dict | None = None
    input_path: Path | None = None
    scene_key: str | None = None  # selfcal freeze key: recast held constant across a scene's timepoints


# Heartbeat cadence for the diagnostic thread that logs subprocess liveness
# even when no timepoint has completed yet. 30s is short enough to catch a
# stalled gpu0 subprocess within the first interval, long enough to avoid
# spamming the log under normal operation.
HEARTBEAT_INTERVAL_S = 30.0

# Hard ceiling on the load/prefetch thread pool (and therefore in-flight tasks).
# Each in-flight task holds a full Z-stack in host RAM, so this bounds peak RAM
# even when a caller requests a very deep prefetch via denoise_max_inflight.
_PREFETCH_POOL_CAP = 16


def _resolve_target_inflight(n_slots: int, max_workers: int, max_inflight: int | None) -> int:
    """Resolve the denoise in-flight depth (= GPU slots + prefetch buffer).

    An explicit ``max_inflight`` wins, floored at the slot count so at least one
    task per slot can run. Otherwise auto: GPU slots + a prefetch buffer, with
    ``max_workers`` (gpu_workers) as a floor so that knob still deepens the
    pool. Capped at 128; the pool is further bounded by ``_PREFETCH_POOL_CAP``
    at construction.
    """
    n_slots = max(1, int(n_slots))
    if max_inflight and int(max_inflight) > 0:
        target = max(n_slots, int(max_inflight))
    else:
        target = max(int(max_workers), n_slots + 4)
    return min(target, 128)


# Cap on total bytes retained per channel for float_stats percentile/histogram
# aggregation. Each timepoint is subsampled at intake (see
# _FLOAT_STATS_PER_VOLUME_VALUES) so a full-resolution volume is NEVER copied
# into this buffer; this cap only bounds the aggregate across a long timelapse.
_FLOAT_STATS_BYTES_CAP = 2 * 1024 * 1024 * 1024

# Per-timepoint sample ceiling. A few million float32 values (~32 MB) is far
# more than enough for stable percentiles/histogram, and bounds the retained
# per-volume copy so denoising a 996x917x958 lattice stack (~3.5 GB float32)
# does not park whole volumes in host RAM as the run progresses.
_FLOAT_STATS_PER_VOLUME_VALUES = 8_000_000

# Upper outlier trim for histogram + percentile stats. Drops the top
# 0.01% of voxels to suppress camera hot pixels in the displayed
# distribution without cutting into sparse legitimate signal like
# mitotic nuclei.
_FLOAT_STATS_TRIM_HI_PERCENTILE = 99.99


def _subsample_flat(arr: np.ndarray, max_values: int, rng: np.random.Generator) -> np.ndarray:
    """Return a flat float32 sample of at most ``max_values`` values.

    Samples uniformly with replacement when the array is larger than the
    ceiling. With-replacement sampling is unbiased for percentiles/histogram
    and — crucially — avoids materializing a full-population permutation, so a
    multi-GB volume never spikes host RAM here. The full array is never copied:
    we index a flat view, producing only the small sample.
    """
    flat = np.asarray(arr).reshape(-1)
    if flat.size <= max_values:
        return np.ascontiguousarray(flat, dtype=np.float32)
    idx = rng.integers(0, flat.size, size=max_values)
    return np.ascontiguousarray(flat[idx], dtype=np.float32)


def _accumulate_for_stats(
    flats: list[np.ndarray],
    current_bytes: int,
    new_arr: np.ndarray,
    seen: int,
    cap: int = _FLOAT_STATS_BYTES_CAP,
    per_volume_values: int = _FLOAT_STATS_PER_VOLUME_VALUES,
    rng: np.random.Generator | None = None,
) -> tuple[int, int]:
    """Reservoir-sample a denoised volume into a byte-bounded stats buffer.

    The incoming volume is subsampled to at most ``per_volume_values`` values
    BEFORE storage, so no full-resolution volume is ever retained in RAM. While
    the aggregate stays under ``cap`` the sample is simply appended; once the
    buffer is full a classic reservoir replacement keeps the retained set an
    unbiased uniform sample across every volume seen.

    ``seen`` is the number of volumes offered to this channel so far (this call
    is counted internally); pass the returned value back in on the next call.
    Returns ``(new_total_bytes, new_seen)``.

    This is O(1) per volume. The earlier design appended unboundedly AND
    re-subsampled *every* stored array on *every* call once the cap was hit —
    O(n) per timepoint / O(n^2) per run — which stalled the denoise pipeline
    (and starved the GPU) partway through long timelapses.
    """
    rng = np.random.default_rng() if rng is None else rng
    sample = _subsample_flat(new_arr, per_volume_values, rng)
    return _keep_stats_sample(flats, current_bytes, sample, seen, rng, cap)


def _keep_stats_sample(
    flats: list[np.ndarray],
    current_bytes: int,
    sample: np.ndarray,
    seen: int,
    rng: np.random.Generator,
    cap: int = _FLOAT_STATS_BYTES_CAP,
) -> tuple[int, int]:
    """The reservoir step of :func:`_accumulate_for_stats` for an already-drawn ``sample``."""
    seen += 1
    sample_bytes = int(sample.nbytes)

    # Fill the budget first; the very first volume is always kept so a single
    # oversized sample can't leave the buffer empty.
    if not flats or current_bytes + sample_bytes <= cap:
        flats.append(sample)
        return current_bytes + sample_bytes, seen

    # Buffer full → reservoir replacement: keep this volume with probability
    # len(flats)/seen and, if kept, overwrite a uniformly-random slot. Stored
    # samples are never re-diced, so cost is O(1) regardless of run length.
    j = int(rng.integers(0, seen))
    if j < len(flats):
        current_bytes += sample_bytes - int(flats[j].nbytes)
        flats[j] = sample
    return current_bytes, seen


def _compute_float_stats_from_flats(
    flats: list[np.ndarray],
    ch: int,
    mins: list[float],
    maxs: list[float],
    tile_lows: list[float] | None = None,
    tile_highs: list[float] | None = None,
) -> dict[str, Any] | None:
    """Compute final per-channel float statistics from accumulated flat arrays.

    Percentiles and histogram are computed on the outlier-trimmed
    distribution (drops the top 0.01% of voxels — typically camera hot
    pixels) so a few isolated bright defects don't pull the displayed
    stats or stretch the histogram range over empty space. The raw
    min/max from the full input are still reported for context.
    Returns None if no data.
    """
    if not flats:
        return None
    full = np.concatenate(flats) if len(flats) > 1 else flats[0]
    trim_hi = float(np.percentile(full, _FLOAT_STATS_TRIM_HI_PERCENTILE))
    if trim_hi < float(full.max()):
        trimmed = full[full <= trim_hi]
    else:
        trimmed = full
    # 2048 bins (was 400): the recast's out_min = percentile-above-mode needs
    # fine resolution near the modal background, and out_max reads a high
    # percentile off this histogram downstream (batch_norm).
    hist_counts, hist_edges = np.histogram(trimmed, bins=2048)
    bin_centers = [(hist_edges[i] + hist_edges[i + 1]) / 2 for i in range(len(hist_counts))]
    # Mode via a FINE histogram over the background lobe (< p90). A coarse
    # full-range histogram lumps the near-zero clean background (e.g. cyto after
    # denoise) into one wide bin and mis-places the mode; restricting to < p90
    # also avoids a peak-at-the-edge artifact for channels whose modal
    # (biliverdin) background sits just below the median. See the label-free
    # recast spec — this mode feeds out_min = mode + P65.
    mode = _fine_mode_below_p90(full)
    return {
        "channel": ch,
        "min": min(mins) if mins else float(full.min()),
        "max": max(maxs) if maxs else float(full.max()),
        "mean": float(np.mean(trimmed)),
        "p50": float(np.percentile(trimmed, 50)),
        "p95": float(np.percentile(trimmed, 95)),
        "p99": float(np.percentile(trimmed, 99)),
        "p99.9": float(np.percentile(trimmed, 99.9)),
        "p99.99": float(np.percentile(full, 99.99)),
        "mode": float(mode),
        "tile_low": float(np.median(tile_lows)) if tile_lows else None,
        "tile_high": float(np.max(tile_highs)) if tile_highs else None,
        "samples_used": int(full.size),
        "samples_trimmed": int(full.size - trimmed.size),
        "trim_hi": trim_hi,
        "trim_hi_percentile": float(_FLOAT_STATS_TRIM_HI_PERCENTILE),
        "histogram": {
            "counts": hist_counts.tolist(),
            "bin_edges": hist_edges.tolist(),
            "bin_centers": [float(c) for c in bin_centers],
        },
    }


def _tile_edges(height: int, width: int, grid: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Row and column edges of the tile-normalization grid (every tile non-empty for dims >= 1)."""
    ny = max(1, min(grid, height // 16))
    nx = max(1, min(grid, width // 16))
    return np.linspace(0, height, ny + 1, dtype=int), np.linspace(0, width, nx + 1, dtype=int)


def _tile_norm_levels(volume, grid: int = 8) -> tuple[float, float]:
    """(tile_low, tile_high) from the tile-normalization statistic.

    Median of per-tile P1 (typical local background floor) and max of
    per-tile P99 (brightest tile's ceiling) over a grid x grid YX lattice.
    Self-contained copy of bfs2.preprocessing.intensity_analysis.tile_norm_levels
    (this runner executes in the CP3 environment and imports no bfs2 modules) —
    keep the two in sync.
    """
    v = np.asarray(volume)
    if v.size == 0:
        return 0.0, 0.0
    if v.ndim < 2:
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            return 0.0, 0.0
        return float(finite.min()), float(finite.max())
    v = v.reshape(-1, v.shape[-2], v.shape[-1])
    ys, xs = _tile_edges(v.shape[-2], v.shape[-1], grid)
    lows: list[float] = []
    highs: list[float] = []
    for i in range(len(ys) - 1):
        for j in range(len(xs) - 1):
            tile = v[:, ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            # NaN/inf voxels (denoise artifacts) must not poison the levels:
            # nanpercentile ignores them, and an entirely non-finite tile is
            # skipped rather than emitting a NaN bound.
            if not np.isfinite(tile).any():
                continue
            lows.append(float(np.nanpercentile(np.where(np.isfinite(tile), tile, np.nan), 1)))
            highs.append(float(np.nanpercentile(np.where(np.isfinite(tile), tile, np.nan), 99)))
    if not lows:
        return 0.0, 0.0
    return float(np.median(lows)), float(np.max(highs))


def _fine_mode_below_p90(values: np.ndarray, bins: int = 1500) -> float:
    """Modal (most common) value of the background lobe, from a fine histogram
    over the sub-p90 range. Robust to a near-zero clean background (which a
    coarse full-range histogram would smear) and to a modal background that sits
    just under the median (a narrow < p60 window would edge-artifact it)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[v > 0]
    if v.size == 0:
        return 0.0
    hi = float(np.percentile(v, 90))
    lo = v[v < hi] if hi > float(v.min()) else v
    if lo.size == 0:
        lo = v
    counts, edges = np.histogram(lo, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[int(np.argmax(counts))])


def _median_per_slice_p99(vol: np.ndarray, z_stride: int = 1) -> float:
    """Median over z-slices of the per-slice 99th percentile — a debris-robust raw_max base.

    A few apoptotic/mitotic bright-outlier slices inflate a whole-volume p99.9 (and thus a
    percentile-based raw_max), which then input-clips the dim interphase nuclei so denoise
    loses them. The median of per-slice p99s is unaffected by those sparse debris slices.
    ``vol`` is ZYX; ``z_stride`` subsamples z for speed while staying representative.
    Falls back to a flat p99 when the volume isn't 3D.
    """
    a = np.asarray(vol, dtype=np.float32)
    if a.ndim == 2:
        a = a[None, ...]
    elif a.ndim != 3:
        a = np.squeeze(a)
    if a.ndim != 3:
        return float(np.percentile(a, 99)) if a.size else 0.0
    if z_stride > 1:
        a = a[::z_stride]
    per_slice = np.percentile(a, 99, axis=(1, 2))
    return float(np.median(per_slice))


def _bg_noise_sigma(out: np.ndarray, bg_mode: float) -> float:
    """Robust noise sigma of the denoised background lobe: ``1.4826 x MAD`` of the background-
    dominated voxels (positives at or below their median) about the modal background ``bg_mode``.
    Used to set the black point at ``k*sigma`` above the mode — clipping the dim noise tail while
    preserving signal. A LOW/background statistic, so it is unaffected by bright apoptotic/mitotic
    objects. Returns 0.0 when there is too little background to estimate."""
    a = np.asarray(out)
    v = a[a > 0]
    if v.size < 100:
        return 0.0
    bg = v[v <= np.median(v)]
    if bg.size < 50:
        return 0.0
    return float(1.4826 * np.median(np.abs(bg - float(bg_mode))))


def _list_tiff_files(folder: Path, stem: str, *, recursive: bool = False) -> list[Path]:
    """``stem.tif`` and ``stem.tiff`` files in ``folder``, sorted: both spellings are TIFF inputs."""
    find = folder.rglob if recursive else folder.glob
    return sorted({*find(f"{stem}.tif"), *find(f"{stem}.tiff")})


def _files_by_timepoint(tiff_files: list[Path]) -> list[tuple[int, Path]]:
    """One channel's inputs as ``(timepoint, path)``, in file order.

    A channel's output is named by its timepoint, so two inputs with the same timepoint
    (``a_C0_T0001.tif`` and ``b_C0_T0001.tif``, or one image as ``.tif`` and ``.ome.tiff``) would
    be denoised to the same file. Raises ValueError naming both rather than guessing which is right.
    """
    seen: dict[int, Path] = {}
    out: list[tuple[int, Path]] = []
    for tiff_file in tiff_files:
        # Match canonical `_T0001.tif` AND single-channel OME-TIFF `_T0001.ome.tif`.
        match = re.search(r"_T(\d+)\.(?:ome\.)?tiff?$", tiff_file.name, flags=re.IGNORECASE)
        if not match:
            print(f"[CP3 Runner] Skipping file (no timepoint): {tiff_file.name}", flush=True)
            continue
        t_idx = int(match.group(1))
        if t_idx in seen:
            raise ValueError(
                f"{seen[t_idx].name} and {tiff_file.name} in {tiff_file.parent} are both timepoint {t_idx} "
                "and would be denoised to the same output. Remove or move one of them."
            )
        seen[t_idx] = tiff_file
        out.append((t_idx, tiff_file))
    return out


def _reference_first(iter_timepoints, tp_range: tuple[int, int] | None, reference_tp: int | None) -> Iterator:
    """``iter_timepoints(tp_range)``'s ``(timepoint, input)`` pairs, with ``reference_tp`` first when it is in range.

    The first timepoint registered for a position measures its selfcal recast and every other one
    waits for it (:meth:`ThreadedDenoiser._selfcal_frozen`), so the reference is submitted first:
    queued behind the others, it would wait for an in-flight slot that they hold while they wait for it.
    """
    if reference_tp is None or (tp_range is not None and not tp_range[0] <= reference_tp <= tp_range[1]):
        yield from iter_timepoints(tp_range)
        return
    yield from iter_timepoints((reference_tp, reference_tp))
    yield from (item for item in iter_timepoints(tp_range) if item[0] != reference_tp)


#: Per scene output folder: the selfcal recast each channel froze, so a resumed run that starts at
#: a later timepoint keeps the recast the earlier timepoints were written with.
SELFCAL_SIDECAR = "selfcal_recast.json"
#: Per scene output folder: every timepoint's dynamic-baseline adjustment (raw, bounded, smoothed).
DYNAMIC_ADJUSTMENTS = "dynamic_adjustments.json"
# os.replace onto DYNAMIC_ADJUSTMENTS is retried this many times, this far apart, while another
# handle holds the file open (Windows: Defender's real-time scan, a concurrent reader).
DRIFT_RECORD_REPLACE_ATTEMPTS = 10
DRIFT_RECORD_REPLACE_BACKOFF_S = 0.2


def _replace_refused(exc: OSError) -> bool:
    """Whether ``os.replace`` was refused because another handle holds the destination (retryable).

    Windows reports it as ERROR_ACCESS_DENIED (5) or ERROR_SHARING_VIOLATION (32); POSIX has no
    sharing violations, so a PermissionError is the same case there.
    """
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)


def _replace_with_retry(src: Path, dst: Path) -> None:
    """``os.replace(src, dst)``, retried over ~2 s while the destination is held open by another handle."""
    for attempt in range(1, DRIFT_RECORD_REPLACE_ATTEMPTS + 1):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            if attempt == DRIFT_RECORD_REPLACE_ATTEMPTS or not _replace_refused(exc):
                raise
            time.sleep(DRIFT_RECORD_REPLACE_BACKOFF_S)


def _load_selfcal_recast(path: Path, ch: int, settings: dict) -> dict:
    """The recast a previous run froze for ``ch``, if it was made with the same settings."""
    import json

    try:
        entry = json.loads(path.read_text(encoding="utf-8"))[str(ch)]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if not isinstance(entry, dict) or entry.get("settings") != settings:
        return {}
    frozen: dict = {}
    if "raw_max" in entry:
        frozen["raw_max"] = float(entry["raw_max"])
    if "components" in entry:
        frozen["components"] = tuple(float(v) for v in entry["components"])
    if isinstance(entry.get("drift_reference"), dict):
        frozen["drift_reference"] = {k: float(v) for k, v in entry["drift_reference"].items()}
    return frozen


def _save_selfcal_recast(path: Path, ch: int, frozen: dict, settings: dict) -> None:
    """Record ``ch``'s frozen recast beside the scene's outputs (atomic replace; a failure only warns)."""
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data[str(ch)] = {"settings": settings, **{k: list(v) if isinstance(v, tuple) else v for k, v in frozen.items()}}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[CP3 Runner] Could not record the selfcal recast in {path}: {exc}", flush=True)
        tmp.unlink(missing_ok=True)


def _sweep_output_path(output_path, k) -> Path:  # pragma: no cover - trivial path arithmetic
    """Sibling of ``output_path`` with the denoise step dir suffixed ``_k{k}`` (e.g.
    ``..._Denoised_Crop/<scene>/<f>.tif`` -> ``..._Denoised_Crop_k3/<scene>/<f>.tif``), so a k-sweep
    writes one uint16 stack per black-point k for side-by-side inspection."""
    op = Path(output_path)
    scene_dir = op.parent
    step_dir = scene_dir.parent
    ik = int(k) if float(k).is_integer() else k
    return step_dir.with_name(f"{step_dir.name}_k{ik}") / scene_dir.name / op.name


def _compact_bright_objects(sl: np.ndarray, bright_k: float, area_max: int, ndi) -> np.ndarray | None:
    """One slice's mask of compact very-bright objects (apoptotic/mitotic), or None when there is none.

    Bright = above ``p50 + bright_k * (p90 - p50)`` of the slice's positive voxels; compact = a 2D
    component of at most ``area_max`` pixels. Slices with fewer than 50 positive voxels mask nothing.
    """
    pos = sl[sl > 0]
    if pos.size < 50:
        return None
    bg = float(np.percentile(pos, 50))
    thr = bg + float(bright_k) * max(float(np.percentile(pos, 90)) - bg, 1e-6)
    lab, n = ndi.label(sl > thr)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())
    compact = np.nonzero(sizes[1:] <= int(area_max))[0] + 1
    return np.isin(lab, compact) if compact.size else None


def _interphase_masked_percentile(out: np.ndarray, pct: float, bright_k: float, area_max: int) -> tuple[float, float]:
    """``pct`` percentile of the denoised float with compact very-bright objects (apoptotic bodies /
    mitotic figures) masked out, so ``out_max`` reflects the INTERPHASE nuclei instead of the sparse
    bright outliers that otherwise inflate it (and, via the black-point cap, ``out_min`` too). Per
    slice: threshold bright = p50 + ``bright_k``*(p90-p50); label 2D components; drop those with area
    <= ``area_max`` (compact = apoptotic/mitotic; larger = interphase, kept); pool survivors and take
    ``pct``. Mirrors z-attenuation's ``_apoptotic_masked_hi`` (inlined — the CP3 runner must not
    import bfs2/CuPy). Returns ``(unmasked_pct, masked_pct)`` so callers can log the effect; falls
    back to unmasked when masking leaves too few voxels. ``area_max <= 0`` disables masking (and
    skips the SciPy import so the disabled path has no SciPy dependency)."""
    a = out if out.ndim == 3 else np.asarray(out)[None, ...]
    allp = a[a > 0]
    unmasked = float(np.percentile(allp, pct)) if allp.size else 0.0
    if int(area_max) <= 0:
        return unmasked, unmasked
    from scipy import ndimage as ndi

    keep = np.ones(a.shape, dtype=bool)
    for z in range(a.shape[0]):
        drop = _compact_bright_objects(a[z], bright_k, area_max, ndi)
        if drop is not None:
            keep[z] &= ~drop
    surv = a[keep]
    surv = surv[surv > 0]
    if surv.size < max(1000, a.size // 10000):  # over-masked -> fall back to unmasked
        return unmasked, unmasked
    return unmasked, float(np.percentile(surv, pct))


def _foreground_anchor(
    out: np.ndarray, black_point: float, pct: float, bright_k: float, area_max: int
) -> tuple[float, int]:
    """The profile's signal anchor: P{pct} of the foreground (voxels above ``black_point``) with the
    compact very-bright objects of :func:`_interphase_masked_percentile` masked out, and the number
    of foreground voxels. Falls back to the unmasked foreground when masking leaves too few voxels."""
    a = out if out.ndim == 3 else np.asarray(out)[None, ...]
    fg = a[a > black_point]
    if not fg.size:
        return float(black_point), 0
    unmasked = float(np.percentile(fg, pct))
    if int(area_max) <= 0:
        return unmasked, int(fg.size)
    from scipy import ndimage as ndi

    keep = np.ones(a.shape, dtype=bool)
    for z in range(a.shape[0]):
        drop = _compact_bright_objects(a[z], bright_k, area_max, ndi)
        if drop is not None:
            keep[z] &= ~drop
    surv = a[keep]
    surv = surv[surv > black_point]
    if surv.size < max(1000, fg.size // 10000):
        return unmasked, int(fg.size)
    return float(np.percentile(surv, pct)), int(fg.size)


def _profile_volume_stats(
    out: np.ndarray,
    *,
    black_k: float,
    black_point_frac: float,
    bright_k: float,
    area_max: int,
    headroom: float,
    out_max_pct: float,
    anchor_pct: float,
    histogram: bool = False,
) -> dict:
    """Per-volume cross-project profile statistics of a denoised float volume.

    ``black_point`` and ``out_max`` are the selfcal recast of this volume, by the same formulas the
    selfcal path freezes (mode + k x noise sigma, capped at frac x out_max; interphase-masked
    P{out_max_pct} x (1 + headroom)). ``anchor`` is :func:`_foreground_anchor`. With ``histogram``
    the foreground's value distribution is kept as counts per float32 order-key bin (the top 16
    bits of ``exact_quantiles.float32_keys``, ~0.8% wide), from which the profile bounds the
    fraction of foreground a later recast would clip.
    """
    bg_mode = _fine_mode_below_p90(out)
    sigma = _bg_noise_sigma(out, bg_mode)
    _, masked = _interphase_masked_percentile(out, out_max_pct, bright_k, area_max)
    out_max = masked * (1.0 + headroom)
    black_point = min(float(bg_mode) + float(black_k) * float(sigma), float(black_point_frac) * out_max)
    anchor, n_fg = _foreground_anchor(out, black_point, anchor_pct, bright_k, area_max)
    stats: dict[str, Any] = {
        "bg_mode": float(bg_mode),
        "sigma_bg": float(sigma),
        "black_point": float(black_point),
        "out_max": float(out_max),
        "anchor": float(anchor),
        "n_foreground": int(n_fg),
    }
    if histogram:
        fg = np.asarray(out)[np.asarray(out) > black_point]
        bins, counts = np.unique(_exact().float32_keys(fg) >> np.uint32(16), return_counts=True)
        stats["fg_hist_bins"] = [int(b) for b in bins]
        stats["fg_hist_counts"] = [int(c) for c in counts]
    return stats


def _drift_raw(reference: dict, stats: dict, base_range: float) -> tuple[float, float]:
    """A timepoint's raw drift from its scene's reference timepoint: (scale, offset).

    ``scale`` is the ratio of foreground spans (anchor - black point); ``offset`` the black point's
    shift as a fraction of the baseline recast range."""
    ref_span = float(reference["anchor"]) - float(reference["black_point"])
    span = float(stats["anchor"]) - float(stats["black_point"])
    scale = span / ref_span if ref_span > 0 else 1.0
    offset = (float(stats["black_point"]) - float(reference["black_point"])) / base_range if base_range > 0 else 0.0
    return scale, offset


def _drift_step(
    previous: tuple[float, float] | None, raw: tuple[float, float], max_adjust: float, smoothing: float
) -> dict:
    """Bound a raw (scale, offset) drift to +/- ``max_adjust`` and smooth it with an EMA (``smoothing``
    = weight of the new timepoint) from the previous timepoint's applied (scale, offset)."""
    m = float(max_adjust)
    scale = min(max(float(raw[0]), 1.0 - m), 1.0 + m)
    offset = min(max(float(raw[1]), -m), m)
    prev_scale, prev_offset = previous if previous is not None else (1.0, 0.0)
    a = float(smoothing)
    return {
        "raw_scale": float(raw[0]),
        "raw_offset": float(raw[1]),
        "bounded_scale": scale,
        "bounded_offset": offset,
        "scale": prev_scale + a * (scale - prev_scale),
        "offset": prev_offset + a * (offset - prev_offset),
    }


def run_profile(denoiser: Any, tasks: list[dict], *, eval_mode: str, anchor_pct: float) -> list[dict]:
    """Denoise each profile task's volume at its given ``raw_max`` and return its profile statistics.

    A task is ``{"input": tiff path, "channel", "t", "scene", "raw_max", "out_max_pct"}``; nothing
    is written. The volume is processed in RAM.
    """
    results = []
    for task in tasks:
        vol = imread(str(task["input"]))
        vol = vol[None, ...] if vol.ndim == 2 else vol
        rescaled, _ = denoiser._rescale_input_constant(vol.astype(np.float32, copy=False), float(task["raw_max"]))
        del vol
        out = denoiser._denoise_volume(rescaled, eval_mode, pre_normalized=True)
        del rescaled
        stats = _profile_volume_stats(
            out,
            black_k=denoiser.selfcal_black_k,
            black_point_frac=denoiser.selfcal_black_point_frac,
            bright_k=denoiser.selfcal_bright_k,
            area_max=denoiser.selfcal_area_max,
            headroom=denoiser.selfcal_headroom,
            out_max_pct=float(task.get("out_max_pct", 99.99)),
            anchor_pct=float(anchor_pct),
            histogram=True,
        )
        print(
            f"[CP3 Runner] profile {task.get('scene')} C{task['channel']} T{task['t']}: raw_max={task['raw_max']:.4g} "
            f"black_point={stats['black_point']:.4f} anchor={stats['anchor']:.4f} out_max={stats['out_max']:.4f}",
            flush=True,
        )
        results.append({**task, **stats})
    return results


# =============================================================================
# Streaming one timepoint in z-slabs (a volume larger than the host-RAM budget)
# =============================================================================
# A task whose in-RAM working set does not fit its share of the budget is denoised
# slab by slab: an input pass collects the input statistics, the eval pass runs
# Cellpose on slabs aligned to its plane batches and spills the float32 result to a
# scratch file beside the output, further passes over that file finish the
# whole-volume statistics, and a last pass converts it to the uint16 output. Every
# statistic is the one the in-RAM path computes, to the bit (exact order statistics,
# see bfs2/utils/exact_quantiles.py), so a timepoint's output does not depend on
# which path it took.

#: Peak host bytes per voxel of one in-RAM denoise task: the float32 input and its
#: rescaled copy, Cellpose 3's (Lz, 3, Ly, Lx) float32 network output and its
#: transposes, the float32 result and the uint16 output.
_INRAM_BYTES_PER_VOXEL = 36
#: Host bytes per voxel of an in-RAM task waiting for a GPU slot (its float32 input and rescaled copy).
_QUEUED_BYTES_PER_VOXEL = 8
#: Host bytes per voxel of one slab inside a streamed eval (the same working set).
_SLAB_EVAL_BYTES_PER_VOXEL = 36
#: Host bytes per voxel of a statistics/convert pass over a float32 slab.
_SLAB_PASS_BYTES_PER_VOXEL = 16
#: Fraction of available host RAM the runner plans to use when the caller gives no budget
#: (bfs2.utils.memory.HOST_RAM_SAFE_FRACTION; this runner cannot import bfs2).
_HOST_RAM_SAFE_FRACTION = 0.6
#: A stack of 3 or 4 planes is written as one RGB-style page, which a plane-by-plane
#: writer cannot reproduce; such stacks are never large enough to need streaming.
_STREAM_MIN_PLANES = 5


_LOAD_LOCK = threading.Lock()


def _load_bfs2_file(relpath: str, name: str):
    """Load a NumPy-only bfs2 module by file path, without importing the bfs2 package.

    Worker threads race to the first use, so the module is published only once it has run.
    """
    import importlib.util

    module = sys.modules.get(name)
    if module is not None:
        return module
    with _LOAD_LOCK:
        module = sys.modules.get(name)
        if module is None:
            path = Path(__file__).resolve().parents[1] / relpath
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
    return module


def _exact():
    """bfs2/utils/exact_quantiles.py (loaded by path)."""
    return _load_bfs2_file("utils/exact_quantiles.py", "_bfs2_exact_quantiles")


def _open_zstack(path):
    """A lazily decoded (Z, Y, X) view of a TIFF stack (bfs2/io/tiff_zstack.py, loaded by path)."""
    return _load_bfs2_file("io/tiff_zstack.py", "_bfs2_tiff_zstack").TiffZStack(path)


def _host_ram_budget_bytes(fraction: float = _HOST_RAM_SAFE_FRACTION) -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available * fraction)
    except Exception:
        return 8 * 1024**3


def _cp3_pad_yx(height: int, width: int, div: int = 16, extra: int = 1) -> tuple[int, int, int, int]:
    """``cellpose.transforms.get_pad_yx`` (min_size=None), as ``denoise_tiled_gpu.pad_yx``."""
    ypad = int(div * np.ceil(height / div) - height)
    xpad = int(div * np.ceil(width / div) - width)
    half = extra * div // 2
    return half + ypad // 2, half + ypad - ypad // 2, half + xpad // 2, half + xpad - xpad // 2


def _cp3_plane_group(height: int, width: int, bsize: int = 224, tile_overlap: float = 0.1, batch_size: int = 8) -> int:
    """Planes Cellpose 3's ``run_net`` puts in one forward batch: ``max(1, batch_size // tiles_per_plane)``.

    A slab that starts on a multiple of this gives every forward call the same tiles
    as the whole-volume run, so batch-size-dependent kernels see the same batches.
    """
    y1, y2, x1, x2 = _cp3_pad_yx(height, width)
    ly, lx = height + y1 + y2, width + x1 + x2
    ny = 1 if ly <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * ly / bsize))
    nx = 1 if lx <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * lx / bsize))
    return max(1, batch_size // (ny * nx))


def _slab_bounds(n_planes: int, planes_per_slab: int) -> list[tuple[int, int]]:
    step = max(1, int(planes_per_slab))
    return [(z0, min(n_planes, z0 + step)) for z0 in range(0, n_planes, step)]


class _FloatSpill:
    """A timepoint's float32 denoised volume parked in a scratch file, read back in z-slabs."""

    def __init__(self, out_path: Path, shape: tuple[int, int, int], spill_dir: str | None = None) -> None:
        import shutil

        self.shape = tuple(int(d) for d in shape)
        folder = Path(spill_dir) if spill_dir else Path(out_path).parent
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f".{Path(out_path).stem}.denoise_spill.f32"
        nbytes = int(np.prod(self.shape, dtype=np.int64)) * 4
        free = shutil.disk_usage(folder).free
        if free < nbytes * 1.02:
            raise OSError(
                f"Streaming denoise needs {nbytes / 1e9:.1f} GB of scratch space for {Path(out_path).name}, "
                f"but {folder} has {free / 1e9:.1f} GB free. Free space there, or pass --spill_dir with a "
                "folder on a drive that has room."
            )
        self._fh = open(self.path, "w+b")  # noqa: SIM115 - closed by close()
        self._plane = self.shape[1] * self.shape[2]
        self._written = 0

    def append(self, slab: np.ndarray) -> None:
        slab = np.ascontiguousarray(slab, dtype=np.float32)
        self._fh.write(memoryview(slab).cast("B"))
        self._written += slab.shape[0]

    def read(self, z0: int, z1: int) -> np.ndarray:
        self._fh.flush()
        out = np.empty((z1 - z0, self.shape[1], self.shape[2]), dtype=np.float32)
        self._fh.seek(z0 * self._plane * 4)
        if self._fh.readinto(memoryview(out).cast("B")) != out.nbytes:
            raise OSError(f"short read from the denoise spill {self.path}")
        return out

    def slabs(self, planes_per_slab: int):
        if self._written != self.shape[0]:
            raise RuntimeError(f"the spill holds {self._written} of {self.shape[0]} planes")
        for z0, z1 in _slab_bounds(self.shape[0], planes_per_slab):
            yield self.read(z0, z1)

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            self.path.unlink(missing_ok=True)


class _StreamedSubsample:
    """``_subsample_flat(volume, max_values, rng)`` of a volume fed as consecutive z-slabs."""

    def __init__(self, size: int, max_values: int, rng: np.random.Generator) -> None:
        self._parts: list[np.ndarray] | None = None
        self._gather = None
        if size <= max_values:
            self._parts = []
        else:
            self._gather = _exact().FlatSample(rng.integers(0, size, size=max_values), np.float32)

    def add(self, slab: np.ndarray) -> None:
        if self._parts is not None:
            self._parts.append(np.ascontiguousarray(np.asarray(slab).reshape(-1), dtype=np.float32))
        else:
            self._gather.add(slab)

    def sample(self) -> np.ndarray:
        if self._parts is not None:
            return np.concatenate(self._parts) if len(self._parts) != 1 else self._parts[0]
        return self._gather.values


class _TileLevels:
    """``_tile_norm_levels`` of a volume fed as z-slabs: exact per-tile P1/P99 over all planes.

    Integer input (the uint16 stack the float32 input was cast from) is counted
    exactly in one pass. Float data needs a refine round over the same slabs.
    """

    def __init__(self, height: int, width: int, integer_dtype=None, grid: int = 8) -> None:
        eq = _exact()
        self.ys, self.xs = _tile_edges(height, width, grid)
        self.integer = integer_dtype is not None
        n = (len(self.ys) - 1) * (len(self.xs) - 1)
        if self.integer:
            self.sel = [eq.CountSelect(integer_dtype) for _ in range(n)]
        else:
            self.sel = [eq.FloatSelect(finite_only=True) for _ in range(n)]

    def _tiles(self, slab):
        k = 0
        for i in range(len(self.ys) - 1):
            for j in range(len(self.xs) - 1):
                yield self.sel[k], slab[:, self.ys[i] : self.ys[i + 1], self.xs[j] : self.xs[j + 1]]
                k += 1

    def add(self, slab: np.ndarray) -> None:
        for sel, tile in self._tiles(slab):
            sel.add(tile)

    def want(self) -> None:
        """After the pass that fed :meth:`add`: name the P1/P99 ranks a refine round must resolve."""
        if not self.integer:
            for sel in self.sel:
                if sel.n:
                    sel.want_percentile(1, np.float32)
                    sel.want_percentile(99, np.float32)

    @property
    def needs_refine(self) -> bool:
        return not self.integer and any(sel.needs_refine for sel in self.sel)

    def refine(self, slab: np.ndarray) -> None:
        for sel, tile in self._tiles(slab):
            sel.refine(tile)

    def end_refine(self) -> None:
        for sel in self.sel:
            sel.end_refine()

    def levels(self) -> tuple[float, float]:
        lows: list[float] = []
        highs: list[float] = []
        for sel in self.sel:
            if not sel.n:  # no finite voxel in the tile
                continue
            lows.append(float(sel.percentile(1, np.float32)))
            highs.append(float(sel.percentile(99, np.float32)))
        if not lows:
            return 0.0, 0.0
        return float(np.median(lows)), float(np.max(highs))


class _FineMode:
    """``_fine_mode_below_p90`` of the positive voxels counted by ``pos`` (a FloatSelect fed values > 0)."""

    BINS = 1500

    def __init__(self, pos) -> None:
        self.pos = pos
        self.hist: Any = None
        self.hi = 0.0
        self.below = True
        self.mode: float | None = None

    def want(self) -> None:
        """After pass 1 of ``pos``."""
        n = self.pos.n
        if n == 0:
            self.mode = 0.0
            return
        self.pos.want_percentile(90, np.float64)
        self.pos.want([0, n - 1])

    def prepare(self) -> bool:
        """After a refine round of ``pos``: True once the histogram range is known."""
        if self.mode is not None or self.hist is not None:
            return True
        n = self.pos.n
        self.hi = float(self.pos.percentile(90, np.float64))
        vmin = np.float64(self.pos.kth(0))
        if self.hi > float(vmin):
            below_hi = np.float32(self.hi)
            if float(below_hi) >= self.hi:
                below_hi = np.nextafter(below_hi, np.float32(-np.inf))
            self.pos.want_value(below_hi)
            if self.pos.needs_refine:
                return False
            count = self.pos.count_le(below_hi)  # values < hi
            if not self.pos.resolved([count - 1]):
                self.pos.want([count - 1])
                return False
            first, last, self.below = vmin, np.float64(self.pos.kth(count - 1)), True
        else:
            first, last, self.below = vmin, np.float64(self.pos.kth(n - 1)), False
        self.hist = _exact().HistogramAccumulator(self.BINS, first, last, np.float64)
        return True

    def feed(self, positives: np.ndarray) -> None:
        v = positives.astype(np.float64)
        self.hist.add(v[v < self.hi] if self.below else v)

    def finish(self) -> float:
        if self.mode is None:
            counts, edges = self.hist.counts, self.hist.edges
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.mode = float(centers[int(np.argmax(counts))])
        return self.mode


class _DenoisedStats:
    """Whole-volume statistics of a denoised float32 volume, fed pass by pass.

    ``feed(slab)`` takes every slab of the volume in z order; ``advance()`` ends a
    pass and returns True once the statistics are final. The first pass is the eval
    itself; later passes read the spill.
    """

    def feed(self, slab: np.ndarray) -> None:
        raise NotImplementedError

    def advance(self) -> bool:
        raise NotImplementedError


class _DynamicEndpoints(_DenoisedStats):
    """The dynamic recast: out_min = P{min_pct} above the fine background mode, out_max = P{max_pct}."""

    def __init__(self, out_min_pct: float, out_max_pct: float) -> None:
        eq = _exact()
        self.min_pct, self.max_pct = float(out_min_pct), float(out_max_pct)
        self.pos = eq.FloatSelect()
        self.all = eq.FloatSelect()
        self.above = eq.FloatSelect()
        self.fine = _FineMode(self.pos)
        self.stage = "count"
        self.bg_mode = 0.0
        self.out_min: float | None = None
        self.out_max: float | None = None

    def feed(self, slab: np.ndarray) -> None:
        if self.stage == "count":
            self.pos.add(slab[slab > 0])
            self.all.add(slab)
        elif self.stage == "refine":
            self.pos.refine(slab[slab > 0])
            self.all.refine(slab)
        elif self.stage == "histogram":
            self.fine.feed(slab[slab > 0])
        elif self.stage == "above":
            self.above.add(slab[slab > self.bg_mode])
        elif self.stage == "above_refine":
            self.above.refine(slab[slab > self.bg_mode])

    def advance(self) -> bool:
        if self.stage == "count":
            self.fine.want()
            if self.all.n:
                self.all.want_percentile(self.max_pct, np.float32)
            self.stage = "refine"
            if self.pos.needs_refine or self.all.needs_refine:
                return False
        if self.stage == "refine":
            self.pos.end_refine()
            self.all.end_refine()
            if not self.fine.prepare():
                return False
            self.stage = "histogram"
            if self.fine.mode is None:
                return False
        if self.stage == "histogram":
            self.bg_mode = self.fine.finish()
            self.stage = "above"
            return False
        if self.stage == "above":
            if not self.above.n:
                return self._finish()
            self.above.want_percentile(self.min_pct, np.float32)
            self.stage = "above_refine"
            return False
        self.above.end_refine()
        return self._finish()

    def _finish(self) -> bool:
        self.out_min = float(self.above.percentile(self.min_pct)) if self.above.n else float(self.bg_mode)
        if self.all.nan_count:
            self.out_max = float("nan")
        else:
            self.out_max = float(self.all.percentile(self.max_pct))
        self.stage = "done"
        return True


class _SelfcalComponents(_DenoisedStats):
    """The selfcal recast components of the reference timepoint: (mode, noise sigma, masked P{pct}).

    The same statistics as ``_fine_mode_below_p90``, ``_bg_noise_sigma`` and
    ``_interphase_masked_percentile`` over the whole denoised volume.
    """

    def __init__(self, out_max_pct: float, bright_k: float, area_max: int, headroom: float) -> None:
        eq = _exact()
        self.pct = float(out_max_pct)
        self.bright_k, self.area_max, self.headroom = float(bright_k), int(area_max), float(headroom)
        self.pos = eq.FloatSelect()
        self.surv = eq.FloatSelect()
        self.dev = eq.FloatSelect()
        self.fine = _FineMode(self.pos)
        self.size = 0
        self.stage = "count"
        self.median: np.float32 | None = None
        self.bg_mode = 0.0
        self.sigma = 0.0
        self.unmasked = 0.0
        self.masked = 0.0
        self._ndi = None

    def _survivors(self, slab: np.ndarray) -> np.ndarray:
        if self._ndi is None:
            from scipy import ndimage

            self._ndi = ndimage
        keep = np.ones(slab.shape, dtype=bool)
        for z in range(slab.shape[0]):
            drop = _compact_bright_objects(slab[z], self.bright_k, self.area_max, self._ndi)
            if drop is not None:
                keep[z] &= ~drop
        surv = slab[keep]
        return surv[surv > 0]

    def _deviations(self, positives: np.ndarray) -> np.ndarray:
        return np.abs(positives[positives <= self.median] - float(self.bg_mode))

    def feed(self, slab: np.ndarray) -> None:
        positives = slab[slab > 0]
        if self.stage == "count":
            self.size += slab.size
            self.pos.add(positives)
            if self.area_max > 0:
                self.surv.add(self._survivors(slab))
        elif self.stage == "refine":
            self.pos.refine(positives)
            if self.area_max > 0:
                self.surv.refine(self._survivors(slab))
        elif self.stage == "histogram":
            self.fine.feed(positives)
        elif self.stage == "deviation":
            self.dev.add(self._deviations(positives))
        elif self.stage == "deviation_refine":
            self.dev.refine(self._deviations(positives))

    def advance(self) -> bool:
        if self.stage == "count":
            self.fine.want()
            if self.pos.n:
                self.pos.want_median()
                self.pos.want_percentile(self.pct, np.float32)
            if self.area_max > 0 and self.surv.n:
                self.surv.want_percentile(self.pct, np.float32)
            self.stage = "refine"
            if self.pos.needs_refine or self.surv.needs_refine:
                return False
        if self.stage == "refine":
            self.pos.end_refine()
            self.surv.end_refine()
            if self.pos.n >= 100:
                self.median = self.pos.median()
                self.pos.want_value(self.median)
            if self.pos.needs_refine or not self.fine.prepare():
                return False
            self._masked_percentile()
            self.stage = "histogram"
            if self.fine.mode is None:
                return False
        if self.stage == "histogram":
            self.bg_mode = self.fine.finish()
            # _bg_noise_sigma: needs >= 100 positives and >= 50 at or below their median.
            if self.median is None or self.pos.count_le(self.median) < 50:
                return self._finish()
            self.stage = "deviation"
            return False
        if self.stage == "deviation":
            self.dev.want_median()
            self.stage = "deviation_refine"
            return False
        self.dev.end_refine()
        self.sigma = float(1.4826 * self.dev.median())
        return self._finish()

    def _masked_percentile(self) -> None:
        self.unmasked = float(self.pos.percentile(self.pct)) if self.pos.n else 0.0
        self.masked = self.unmasked
        if self.area_max > 0 and self.surv.n >= max(1000, self.size // 10000):
            self.masked = float(self.surv.percentile(self.pct))

    def _finish(self) -> bool:
        self.stage = "done"
        return True

    @property
    def components(self) -> tuple[float, float, float]:
        return self.bg_mode, self.sigma, self.masked * (1.0 + self.headroom)


def _worker_thread_cublaslt_works() -> bool:
    """Probe whether `F.linear` succeeds from a worker thread on the current GPU.

    Observed on Blackwell SM 12.0 + torch 2.12+cu13x: cuBLASLt's lazy handle
    init fails with CUBLAS_STATUS_NOT_INITIALIZED in worker threads even after
    the primary context is set. cellpose's UNet style head goes through this
    path, so threaded inference fails. Returning False here forces the runner
    into sequential (main-thread) mode, matching how the cellpose CLI runs.
    """
    try:
        import torch
        import torch.nn.functional as F

        if not torch.cuda.is_available():
            return True

        result: dict[str, bool] = {"ok": False}

        def _probe() -> None:
            inp = torch.empty((1, 64), device="cuda", dtype=torch.float32)
            w = torch.empty((128, 64), device="cuda", dtype=torch.float32)
            b = torch.empty((128,), device="cuda", dtype=torch.float32)
            _ = F.linear(inp, w, b)
            torch.cuda.synchronize()
            result["ok"] = True

        with ThreadPoolExecutor(max_workers=1) as ex:
            ex.submit(_probe).result()
        return bool(result["ok"])
    except Exception:
        return False


def _resolve_denoise_trt_cache_dir(model_name: str) -> Path | None:
    """Derive the default TensorRT cache dir from the Cellpose model directory.

    Returns ``<cellpose MODEL_DIR>/<model_name>_trt`` so the denoise engine
    caches alongside the Cellpose model itself (mirroring how segmentation and
    label-free engines cache next to their weights), shared across datasets and
    runs instead of in the per-dataset output folder. ``compile_model_trt``
    nests its GPU-arch subdir + ``.plan`` underneath. The ``_trt`` suffix avoids
    colliding with the ``<model_name>`` weights file in the same directory.
    Reading cellpose's own ``MODEL_DIR`` honors ``CELLPOSE_LOCAL_MODELS_PATH``.

    ``$BFS2_TRT_CACHE_DIR`` (set in the Docker image, whose models folder is
    usually mounted read-only) takes precedence: ``<it>/denoise``.

    Returns None if cellpose's model dir cannot be resolved (e.g. cellpose not
    importable), so the caller can decline TensorRT gracefully.
    """
    # Run as a bare script in the CP3 env, so put the repo root on sys.path first
    # (same as _apply_tensorrt below).
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from bfs2.utils.trt_cache import shared_trt_cache_dir

    shared = shared_trt_cache_dir("denoise")
    if shared is not None:
        return shared
    try:
        from cellpose.models import MODEL_DIR

        return Path(MODEL_DIR) / f"{model_name}_trt"
    except Exception as exc:
        print(
            f"[CP3 Runner] Could not resolve Cellpose model dir for TRT cache ({type(exc).__name__}: {exc})",
            flush=True,
        )
        return None


def _apply_tensorrt(
    model,
    device_id: int,
    slot: int,
    *,
    cache_dir: str | None,
    model_name: str,
    use_bfloat16: bool,
    batch_size: int,
    bsize: int,
) -> bool:  # pragma: no cover - requires a GPU + tensorrt in the CP3 env
    """Build/load an ONNX→TensorRT engine for the denoise net and swap it in.

    Reuses the segmentation CPnet TRT path (``compile_model_trt``) — the
    Cellpose 3 denoise net is the same CPnet → ``(y, style)`` architecture as
    cpsam, just with a single input channel (``DenoiseModel(nchan=1)``). The
    engine is cached as a ``.plan`` keyed by GPU arch + model + precision, so it
    builds once (~2 min) and loads instantly on every subsequent run.

    When ``cache_dir`` is not provided, the cache defaults to
    ``$BFS2_TRT_CACHE_DIR/denoise``, else the Cellpose model directory
    (``<MODEL_DIR>/<model_name>_trt``), so the engine is reused across datasets
    rather than rebuilt per output folder.

    Returns True if ``model.net`` was replaced by a TRT engine, else False so
    the caller can fall back to torch.compile / eager.
    """
    if not cache_dir:
        derived = _resolve_denoise_trt_cache_dir(model_name)
        if derived is None:
            print(
                f"[CP3 Runner] GPU {device_id} slot {slot}: --use_tensorrt set but no "
                f"--trt_cache_dir provided and Cellpose model dir is unavailable; skipping TensorRT",
                flush=True,
            )
            return False
        cache_dir = str(derived)
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: no --trt_cache_dir provided; "
            f"caching denoise TRT engine in: {cache_dir}",
            flush=True,
        )
    try:
        import sys
        from pathlib import Path

        # This runner is spawned as a bare script (python <repo>/bfs2/preprocessing/
        # denoise_cp3_runner.py) in the CP3 env, so sys.path[0] is the runner's own
        # directory and `import bfs2` fails. Add the repo root (three parents up:
        # <repo>/bfs2/preprocessing/runner.py) so the shared TRT module resolves.
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from bfs2.segmentation.trt_compile import compile_model_trt
    except Exception as exc:
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: TensorRT import failed ({exc}); "
            f"install tensorrt in the CP3 env to enable. Falling back.",
            flush=True,
        )
        return False

    before = getattr(model, "net", None)
    dev = device_id if device_id is not None and device_id >= 0 else 0
    try:
        compile_model_trt(
            model,
            cache_dir=Path(cache_dir),
            device_id=dev,
            use_bfloat16=use_bfloat16,
            batch_size=batch_size,
            bsize=bsize,
            model_name=model_name,
            in_channels=1,
        )
    except Exception as exc:
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: TensorRT build/load errored ({exc}); falling back",
            flush=True,
        )
        return False

    if getattr(model, "net", None) is not before:
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: TensorRT engine active for '{model_name}'",
            flush=True,
        )
        return True
    # compile_model_trt returns the model unchanged on any internal failure.
    print(
        f"[CP3 Runner] GPU {device_id} slot {slot}: TensorRT unavailable; falling back",
        flush=True,
    )
    return False


def _cast_bf16_outputs_to_fp32(output):
    """Downcast any bfloat16 tensors in a net output to float32 (NumPy-safe).

    Under ``torch.autocast(bfloat16)`` the denoise net emits bf16 tensors, but
    Cellpose's ``_from_device`` immediately does ``.cpu().numpy()`` and NumPy
    has no bfloat16 dtype (``TypeError: Got unsupported ScalarType BFloat16``).
    Duck-typed on ``dtype``/``.float()`` so it stays unit-testable without torch.
    """

    def _cast(o):
        if hasattr(o, "dtype") and str(getattr(o, "dtype", "")) == "torch.bfloat16":
            return o.float()
        return o

    if isinstance(output, tuple):
        return tuple(_cast(o) for o in output)
    if isinstance(output, list):
        return [_cast(o) for o in output]
    return _cast(output)


def _register_bf16_output_cast(net, device_id: int, slot: int) -> None:
    """Register a forward hook that casts the net's bf16 outputs back to fp32.

    A forward hook's return value replaces the module output, so Cellpose's
    downstream ``.cpu().numpy()`` sees fp32. Keeps ``model.net`` identity (and
    the ``.device``/``.dtype`` attributes Cellpose reads) intact.
    """
    try:

        def _hook(_module, _inputs, output):
            return _cast_bf16_outputs_to_fp32(output)

        net.register_forward_hook(_hook)
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: bf16 output->fp32 cast hook registered",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: failed to register bf16 cast hook: {exc}",
            flush=True,
        )


def _apply_inference_optimizations(
    model,
    compile_model: bool,
    device_id: int,
    slot: int,
    *,
    use_tensorrt: bool = False,
    trt_cache_dir: str | None = None,
    model_name: str = "denoise_cyto3",
    use_bfloat16: bool = False,
    trt_batch_size: int = 8,
    trt_bsize: int = 224,
) -> None:
    """Optimize a freshly-loaded Cellpose 3 DenoiseModel for inference.

    TensorRT takes priority when enabled (AOT engine, no Triton dependency);
    torch.compile is the fallback. bf16 is handled at eval time via
    ``torch.autocast`` instead of a weight cast — Cellpose 3 may force fp32
    input internally, which would mismatch bf16 weights. autocast keeps the
    network in its native dtype and lets PyTorch downcast matmul/conv inputs
    at call time.
    """
    net = getattr(model, "net", None)
    if net is None:
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: model has no .net attribute; skipping optimization",
            flush=True,
        )
        return

    if use_tensorrt and _apply_tensorrt(
        model,
        device_id,
        slot,
        cache_dir=trt_cache_dir,
        model_name=model_name,
        use_bfloat16=use_bfloat16,
        batch_size=trt_batch_size,
        bsize=trt_bsize,
    ):
        # TRT engine emits fp32 I/O regardless of internal precision, so no
        # bf16→fp32 cast is needed on this path.
        return

    # Under autocast(bf16) the net outputs bf16 tensors; Cellpose then calls
    # .cpu().numpy() on them, which NumPy rejects. Cast outputs back to fp32 via
    # a forward hook. Applies to both eager and torch.compile paths below.
    if use_bfloat16:
        _register_bf16_output_cast(model.net, device_id, slot)

    if not compile_model:
        return
    try:  # pragma: no cover - torch.compile path needs torch (absent in CI unit env)
        import torch

        model.net = torch.compile(model.net, mode="max-autotune")
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: torch.compile(mode='max-autotune') applied",
            flush=True,
        )
    except Exception as exc:  # pragma: no cover
        print(
            f"[CP3 Runner] GPU {device_id} slot {slot}: torch.compile failed: {exc}",
            flush=True,
        )


def _denoise_volume_gpu_tiled(
    model, vol_zyx: np.ndarray, batch_size: int, plane_chunk: int, bsize: int = 224
) -> np.ndarray:
    """Denoise a ZYX volume with Cellpose's tiling done on the GPU.

    Equivalent to ``model.eval(x=vol, channels=[0,0], z_axis=0,
    normalize={"normalize": False})`` — same tiles, same taper mask, same
    averaging — but without the per-plane NumPy tiling that dominates
    Cellpose's own loop and serialises the GPU slots on the GIL. Only valid
    when normalization is already disabled (the caller pre-normalizes to
    [0, 1]); see ``bfs2.preprocessing.denoise_tiled_gpu``.
    """
    import sys
    from pathlib import Path as _Path

    # Same reason as _apply_tensorrt: this runner is spawned as a bare script
    # (python <repo>/bfs2/preprocessing/denoise_cp3_runner.py) in the CP3 env, so
    # sys.path[0] is this file's own directory and `import bfs2` fails. Without
    # this, --gpu_tiler WITHOUT --use_tensorrt raises ModuleNotFoundError here --
    # and process_task catches it and returns 0, so the timepoint silently
    # produces no output. _apply_tensorrt happened to mask this whenever TensorRT
    # was also on, which is why it was never seen.
    _repo_root = str(_Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

    from bfs2.preprocessing.denoise_tiled_gpu import run_net_tiled_gpu

    net = model.net
    device = getattr(model, "device", None) or next(net.parameters()).device
    out = run_net_tiled_gpu(
        net,
        vol_zyx[..., np.newaxis],
        device=device,
        batch_size=batch_size,
        bsize=bsize,
        plane_chunk=plane_chunk,
    )
    return out[..., 0]


def _task_recast(params: dict, mode: str, ch: int) -> tuple[Any, Any, Any, float, float, float]:
    """A task's recast parameters: (raw_max, out_min, out_max, raw_max_mult, out_min_pct, out_max_pct).

    In constant mode the first three must come from the params CSV (const_ch{ch}_*): warn loudly if
    any is missing so a silent default never masks an un-tuned channel (the recast contract is
    CSV-driven). Dynamic and selfcal modes use the last three (per-stack self-calibration).
    """
    if mode == "constant":
        missing = [k for k in ("raw_max", "out_min", "out_max") if k not in params]
        if missing:
            print(
                f"[CP3 Runner] WARNING: Ch{ch} constant-recast param(s) {missing} missing from the "
                f"params CSV (const_ch{ch}_*); falling back to defaults. Set them to avoid unstretched "
                f"or inconsistent output.",
                flush=True,
            )
    return (
        params.get("raw_max", 2000),
        params.get("out_min", 0.0),
        params.get("out_max", 65535.0),
        float(params.get("raw_max_mult", 3.13)),
        float(params.get("out_min_pct", 0.0)),
        float(params.get("out_max_pct", 99.99)),
    )


def _write_planes(path, planes, shape: tuple[int, int, int], compression: str | None) -> None:
    """Write uint16 (Y, X) planes as one (Z, Y, X) stack, byte-identical to ``_write_zyx`` of the stacked array."""
    import tifffile

    nbytes = int(np.prod(shape, dtype=np.int64)) * 2
    with tifffile.TiffWriter(str(path), bigtiff=nbytes > _BIGTIFF_ABOVE_BYTES) as tw:
        tw.write(planes, shape=shape, dtype=np.uint16, compression=compression, metadata={"axes": "ZYX"})


class ThreadedDenoiser:
    """Multithreaded denoiser that supports single or multi-GPU inference.

    Architecture:
    - Uses a thread pool for parallel I/O (loading and saving)
    - GPU inference is performed with proper synchronization (per-GPU locks)
    - Pipelined design keeps GPU(s) busy while I/O happens in parallel

    Single GPU: one model, one lock — same as before.
    Multi-GPU: one model per GPU, one lock per GPU, round-robin assignment.
    Two timepoints can denoise simultaneously on different GPUs.
    """

    def __init__(
        self,
        model: Any = None,
        max_workers: int = 4,
        use_gpu: bool = True,
        gpu_models: list[tuple[int, Any]] | None = None,
        file_workers: int = 2,
        save_queue_depth: int | None = None,
        compression: str | None = None,
        use_bfloat16: bool = False,
        max_inflight: int | None = None,
        gpu_tiler_batch: int = 0,
        gpu_tiler_plane_chunk: int = 8,
        gpu_tiler_bsize: int = 224,
    ):
        self.max_workers = max_workers
        self.use_gpu = use_gpu
        self.compression = compression
        self.use_bfloat16 = bool(use_bfloat16)
        # >0 enables the GPU-resident tiling path (tiles per forward pass).
        # Must not exceed the TRT engine's max batch, so it is fed from
        # --trt_batch_size by the caller.
        self.gpu_tiler_batch = int(gpu_tiler_batch)
        self.gpu_tiler_plane_chunk = max(1, int(gpu_tiler_plane_chunk))
        # Tile edge; must equal the TRT engine's spatial size (--trt_bsize).
        self.gpu_tiler_bsize = int(gpu_tiler_bsize)

        # Multi-GPU: list of (device_id, model) pairs
        # Single-GPU fallback: wrap the single model
        if gpu_models and len(gpu_models) > 0:
            self.gpu_models = gpu_models
        elif model is not None:
            self.gpu_models = [(-1, model)]  # -1 = no explicit device pinning
        else:
            raise ValueError("Must provide either model or gpu_models")

        self.num_gpus = len(self.gpu_models)

        # Thread pool sizing. Eval concurrency is bounded by the slot queue
        # (only `num_gpus` evals run at once regardless of thread count), so any
        # worker beyond the GPU slots is a *prefetch* thread: it reads + rescales
        # the next timepoint and then blocks waiting for a slot, so a ready
        # volume is queued the instant a slot frees and the GPU never idles on
        # imread/rescale. When `max_inflight` is given, size the pool to it
        # (the caller's desired in-flight depth) rather than the conservative
        # `gpu_capacity + 2`; reads/decodes — not the GPU — gate throughput on
        # fast storage, so deeper prefetch keeps the SMs fed. Bounded by
        # _PREFETCH_POOL_CAP since each in-flight task holds a full Z-stack.
        unique_devices = sorted({d for d, _ in self.gpu_models if d >= 0})
        n_devices = len(unique_devices) or 1
        slots_per_dev = self.num_gpus // n_devices if n_devices else self.num_gpus
        gpu_capacity = n_devices * slots_per_dev  # total GPU slots in this subprocess
        if max_inflight and int(max_inflight) > 0:
            effective_workers = min(int(max_inflight), _PREFETCH_POOL_CAP)
        else:
            effective_workers = min(max_workers, gpu_capacity + 2)
        effective_workers = max(effective_workers, self.num_gpus)  # at least 1 per slot
        self.max_workers = effective_workers
        self.load_pool = ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="worker")

        # Async saver for parallel file writing.
        # Bound pending saves tightly — each pending save holds a full output
        # Z-stack in RAM.  2× file_workers gives enough buffer for async I/O
        # without accumulating dozens of GB in the write queue.
        pending_saves = max(4, file_workers * 2) if save_queue_depth is None else max(2, int(save_queue_depth))
        writer_workers = max(1, int(file_workers))
        self.saver = PipelinedSaver(max_pending=pending_saves, max_workers=writer_workers)

        # Fair slot scheduler: queue of available model slots, interleaved across devices.
        # This prevents low-index slot bias that can overload GPU0 and underfeed GPU1.
        self._slot_queue: Queue[int] = Queue(maxsize=self.num_gpus)
        device_to_slot_indices: dict[int, list[int]] = {}
        for slot_idx, (dev_id, _) in enumerate(self.gpu_models):
            device_to_slot_indices.setdefault(dev_id, []).append(slot_idx)

        for slot_list in device_to_slot_indices.values():
            slot_list.sort()
        ordered_devices = sorted(device_to_slot_indices.keys())
        max_slots_per_device = max((len(v) for v in device_to_slot_indices.values()), default=0)
        for slot_offset in range(max_slots_per_device):
            for dev_id in ordered_devices:
                slots = device_to_slot_indices[dev_id]
                if slot_offset < len(slots):
                    self._slot_queue.put(slots[slot_offset])

        # Float statistics collection (output = post-denoise CP3 float; input = pre-denoise
        # attenuation-corrected raw fed into the model, captured before the [0,1] rescale so
        # its p99.9 is a raw_max candidate).
        self.channel_float_stats: dict[int, dict] = {}
        self.channel_input_stats: dict[int, dict] = {}
        self._stats_lock = Lock()

        # One-pass selfcal freeze. The recast (raw_max + out_min/out_max) is computed ONCE per
        # (scene, channel) from the position's REFERENCE timepoint -- the first one submitted, i.e.
        # its lowest -- and reused for the rest, so a position's contrast is held constant across
        # its timepoints (no per-timepoint flicker, which is why "constant" exists). The other
        # timepoints wait for it; taking whichever finished first made the recast depend on thread
        # scheduling. Single-timepoint data -> one entry per scene, trivially constant. Set from
        # --selfcal_* args after construction.
        self.selfcal_headroom: float = 0.20
        self.selfcal_black_point_frac: float = 0.10
        # Interphase masking for out_max: exclude compact very-bright objects (apoptotic/mitotic) so
        # they don't inflate out_max (and, via the black-point cap, out_min) and dim the interphase
        # nuclei. area_max<=0 disables. See _interphase_masked_percentile.
        self.selfcal_bright_k: float = 3.0
        self.selfcal_area_max: int = 757  # px; ~20 um^2 at 0.1625 um/px. Callers pass a mag-adaptive px.
        # Black point lift: out_min = mode + selfcal_black_k * background-noise-sigma (clips the dim
        # noise tail). selfcal_black_k_sweep (list) writes one uint16 stack per k for inspection.
        self.selfcal_black_k: float = 3.0
        self.selfcal_black_k_sweep: list[float] = []
        # selfcal: the timepoint each position's recast is measured on (None = its first in the run).
        self.selfcal_reference_tp: int | None = None
        # The model and inference options the recast was measured through (denoise_model, eval_mode,
        # norm, ...): part of the sidecar's compatibility key, set by main() like the fields above.
        self.selfcal_inference: dict[str, Any] = {}
        self._selfcal_cond = threading.Condition()
        self._selfcal_cache: dict[tuple[str, int], dict[str, Any]] = {}
        # Per (scene, channel): timepoints in submission order, and those whose task failed. The
        # reference is the first one that has not failed.
        self._selfcal_timepoints: dict[tuple[str, int], list[int]] = {}
        self._selfcal_failed: dict[tuple[str, int], set[int]] = {}
        # Dynamic mode with a baseline ("none" keeps the per-stack dynamic recast): the selfcal or
        # constant recast is the baseline, and each timepoint's drift from its scene's reference
        # timepoint is bounded to +/- dynamic_max_adjust and EMA-smoothed (weight dynamic_smoothing)
        # in timepoint order. Every adjustment is logged and recorded in DYNAMIC_ADJUSTMENTS.
        self.dynamic_baseline: str = "none"
        self.dynamic_max_adjust: float = 0.10
        self.dynamic_smoothing: float = 0.3
        self.profile_anchor_pct: float = 99.0
        self._drift_posted: dict[tuple[str, int], dict[int, tuple[float, float]]] = {}
        # One lock per scene dir serialises that scene's DYNAMIC_ADJUSTMENTS reads, writes and pending
        # rows, so a refused replace retrying in one scene does not stall the others; _drift_log_lock
        # only guards the creation of those locks.
        self._drift_log_lock = threading.Lock()
        self._drift_scene_locks: dict[str, threading.Lock] = {}
        # Per scene dir, then channel key: DYNAMIC_ADJUSTMENTS rows not yet on disk (the replace was
        # refused); merged into the next write of that scene. Guarded by the scene's lock.
        self._drift_pending: dict[str, dict[str, dict[int, dict]]] = {}

        # Streaming a timepoint in z-slabs (see _process_streamed). "auto" streams a TIFF input whose
        # in-RAM working set does not fit this task's share of host_ram_budget (bytes; 0 = a fraction
        # of the RAM available at start); "always"/"never" force the choice. The float32 spill goes
        # beside the output unless spill_dir names another folder. stream_slab_planes > 0 overrides
        # the budget-sized slab depth (rounded to Cellpose's plane groups).
        self.stream_mode: str = "auto"
        self.host_ram_budget: int = 0
        self.spill_dir: str | None = None
        self.stream_slab_planes: int = 0

        # Progress tracking
        self._completed = 0
        self._total = 0
        self._progress_lock = Lock()
        self._start_time = time.time()

        # Per-task timing accumulators (ns) for diagnostic logging.
        # Tracked under _progress_lock to keep the existing single-lock model.
        self._imread_ns_total = 0
        self._eval_ns_total = 0
        self._save_wait_ns_total = 0
        self._last_imread_ns = 0
        self._last_eval_ns = 0
        self._last_save_wait_ns = 0

        # Heartbeat thread — fires every HEARTBEAT_INTERVAL_S even when no
        # timepoint has completed yet, so a stuck subprocess is visible from
        # the first interval. dev_id derived from gpu_models (single-device
        # subprocesses log e.g. "gpu0:", multi-device just "denoiser:").
        self._heartbeat_dev_label = self._format_heartbeat_label()
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"heartbeat-{self._heartbeat_dev_label}",
            daemon=True,
        )
        self._heartbeat_thread.start()

        # Count unique devices
        unique_devices = sorted({d for d, _ in self.gpu_models if d >= 0})
        slots_info = f"{self.num_gpus} slot(s) on {len(unique_devices) or 1} device(s)"
        if unique_devices:
            slots_info += f" [{','.join(str(d) for d in unique_devices)}]"
        print(
            f"[ThreadedDenoiser] {slots_info}, workers={effective_workers}, "
            f"writer_workers={writer_workers}, save_queue={pending_saves}, compression={self.compression}",
            flush=True,
        )

    def _log_mem(self, tag: str):
        if _PSUTIL:
            p = psutil.Process()
            rss = p.memory_info().rss / (1024**3)
            print(f"[MEM] {tag}: RSS={rss:.2f} GB", flush=True)

    def _format_heartbeat_label(self) -> str:
        """Build a short label like ``gpu0`` (single device) or ``denoiser``."""
        devs = sorted({d for d, _ in self.gpu_models if d >= 0})
        if len(devs) == 1:
            return f"gpu{devs[0]}"
        if len(devs) > 1:
            return "gpu" + ",".join(str(d) for d in devs)
        return "denoiser"

    def _record_task_timing(self, imread_ns: int, eval_ns: int, save_wait_ns: int) -> None:
        """Accumulate per-task timings for the next [Progress] / heartbeat line."""
        with self._progress_lock:
            self._imread_ns_total += int(imread_ns)
            self._eval_ns_total += int(eval_ns)
            self._save_wait_ns_total += int(save_wait_ns)
            self._last_imread_ns = int(imread_ns)
            self._last_eval_ns = int(eval_ns)
            self._last_save_wait_ns = int(save_wait_ns)

    def _heartbeat_loop(self) -> None:
        """Emit a liveness line every HEARTBEAT_INTERVAL_S until stopped.

        Fires even when ``completed == 0`` so a stuck subprocess (e.g. gpu0
        blocked on its first F:\\ imread) is visible from the first interval.
        """
        while not self._heartbeat_stop.wait(HEARTBEAT_INTERVAL_S):
            try:
                with self._progress_lock:
                    completed = self._completed
                    total = self._total
                    eval_total_ns = self._eval_ns_total
                submitted, save_completed, pending = self.saver.stats()
                avg_eval_s = (eval_total_ns / 1e9 / completed) if completed else 0.0
                print(
                    f"[{self._heartbeat_dev_label}] heartbeat: completed={completed}/{total} "
                    f"writes={save_completed}/{submitted} pending_writes={pending} "
                    f"avg_eval_s={avg_eval_s:.2f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{self._heartbeat_dev_label}] heartbeat error: {exc}", flush=True)

    def _rescale_input_dynamic(self, image: np.ndarray, p_low: float, p_high: float) -> tuple[np.ndarray, float]:
        """Rescale image to [0, 1] using percentile-based normalization."""
        low_val = float(xp_percentile(image, p_low))
        high_val = float(xp_percentile(image, p_high))

        if high_val <= low_val:
            scale = 1.0
            image_rescaled = np.zeros_like(image, dtype=np.float32)
        else:
            scale = 1.0 / (high_val - low_val)
            image_rescaled = (image.astype(np.float32) - low_val) * scale

        image_rescaled = xp_clip(image_rescaled, 0.0, 1.0)
        return image_rescaled, scale

    def _rescale_input_constant(self, image: np.ndarray, raw_max: float) -> tuple[np.ndarray, float]:
        """Rescale image to [0, 1] using fixed raw_max value."""
        if raw_max <= 0:
            raw_max = 1.0
        scale = 1.0 / raw_max
        image_rescaled = image.astype(np.float32) * scale
        image_rescaled = xp_clip(image_rescaled, 0.0, 1.0)
        return image_rescaled, scale

    def _convert_float_to_uint16(
        self, img: np.ndarray, out_min: float | None = None, out_max: float | None = None
    ) -> np.ndarray:
        """Convert denoised float output to uint16."""
        if img.dtype == np.uint16:
            return img

        if out_min is not None and out_max is not None:
            # Constant mode: apply FLOAT thresholds directly
            img_float = img.astype(np.float32)
            out = np.zeros_like(img_float, dtype=np.float32)

            mask_in_range = (img_float >= out_min) & (img_float <= out_max)
            if out_max > out_min:
                out[mask_in_range] = (img_float[mask_in_range] - out_min) / (out_max - out_min) * 65535.0
            out[img_float > out_max] = 65535.0

            return out.astype(np.uint16)
        else:
            # Dynamic mode: stretch to full range
            minimum_val = float(img.min()) if img.size else 0.0
            maximum_val = float(img.max()) if img.size else 1.0

            if maximum_val <= minimum_val:
                return np.zeros_like(img, dtype=np.uint16)

            scale = 65535.0 / (maximum_val - minimum_val)
            out = (img - minimum_val) * scale
            out = xp_clip(out, 0.0, 65535.0)
            return out.astype(np.uint16)

    def _denoise_volume(
        self,
        rescaled_f32: np.ndarray,
        eval_mode: str = "3d",
        gpu_idx: int | None = None,
        pre_normalized: bool = False,
    ) -> np.ndarray:
        """Perform GPU denoising with fair per-slot scheduling."""
        if gpu_idx is None:
            gpu_idx = self._slot_queue.get()

        try:
            device_id, model = self.gpu_models[gpu_idx]

            # Always run inference without autograd to prevent graph buildup.
            try:
                import torch

                inference_ctx = torch.inference_mode()
            except Exception:
                inference_ctx = contextlib.nullcontext()

            # IMPORTANT: even with model.device pinned, some downstream ops may
            # still follow the thread-local current CUDA device. Force the
            # context per slot to avoid GPU0 skew under WDDM.
            if device_id >= 0:
                try:
                    import torch

                    device_ctx = torch.cuda.device(device_id)
                except Exception:
                    device_ctx = contextlib.nullcontext()
            else:
                device_ctx = contextlib.nullcontext()

            # Optional autocast for bfloat16 inference — keeps Cellpose's
            # internal fp32 input path intact while letting matmul/conv ops
            # run in bf16 on the GPU. device_id == -1 is the "no explicit
            # --device" sentinel; the model still lives on CUDA in that path,
            # so we must check torch.cuda.is_available() rather than gate on
            # device_id alone or autocast gets silently dropped.
            autocast_ctx = contextlib.nullcontext()
            if self.use_bfloat16:
                try:
                    import torch

                    if torch.cuda.is_available():
                        autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                except Exception:
                    autocast_ctx = contextlib.nullcontext()

            with device_ctx, inference_ctx, autocast_ctx:
                if eval_mode == "3d":
                    # 3D volume processing.
                    # Constant mode provides pre-normalized [0,1] input, so skip
                    # per-stack percentile normalization to avoid CPU bottlenecks.
                    if pre_normalized:
                        local_norm: dict[str, object] = {"normalize": False}
                    else:
                        local_p1 = float(xp_percentile(rescaled_f32, 1))
                        local_p99 = float(xp_percentile(rescaled_f32, 99))
                        local_norm = {"normalize": True, "norm3D": True, "lowhigh": [local_p1, local_p99]}
                    if pre_normalized and self.gpu_tiler_batch > 0:
                        # Cellpose's own loop tiles and re-averages every plane
                        # in NumPy, which holds the GIL and caps slot scaling at
                        # ~2x however many slots are configured. Same tiles,
                        # same arithmetic, done on the device.
                        out = _denoise_volume_gpu_tiled(
                            model,
                            rescaled_f32,
                            self.gpu_tiler_batch,
                            self.gpu_tiler_plane_chunk,
                            self.gpu_tiler_bsize,
                        )
                    else:
                        try:
                            # Explicit axes avoid Cellpose auto-detect warnings and reduce overhead.
                            out = model.eval(
                                x=rescaled_f32,
                                channels=[0, 0],
                                channel_axis=None,
                                z_axis=0,
                                tile=False,
                                normalize=local_norm,
                            )
                        except TypeError:
                            out = model.eval(x=rescaled_f32, channels=[0, 0], tile=False, normalize=local_norm)

                    # Ensure output shape is ZYX
                    if isinstance(out, np.ndarray) and out.ndim == 4 and out.shape[-1] == 1:
                        out = out[..., 0]
                    elif isinstance(out, np.ndarray) and out.ndim > 3:
                        out = np.squeeze(out)
                else:
                    # Per-slice processing
                    z = rescaled_f32.shape[0]
                    out = np.zeros_like(rescaled_f32, dtype=np.float32)
                    for zi in range(z):
                        x2d = rescaled_f32[zi]
                        try:
                            sl = model.eval(
                                x=x2d,
                                channels=[0, 0],
                                channel_axis=None,
                                z_axis=None,
                                tile=False,
                                normalize={"normalize": False},
                            )
                        except TypeError:
                            sl = model.eval(x=x2d, channels=[0, 0], tile=False, normalize={"normalize": False})
                        if isinstance(sl, np.ndarray) and sl.ndim == 3 and sl.shape[-1] == 1:
                            sl = sl[..., 0]
                        elif isinstance(sl, np.ndarray) and sl.ndim > 2:
                            sl = np.squeeze(sl)
                        out[zi] = sl

            return out
        finally:
            self._slot_queue.put(gpu_idx)

    def _update_float_stats(self, ch: int, out: np.ndarray):
        """Collect float statistics for analysis.

        Accumulates full float32 arrays per channel (bounded by a bytes cap)
        so percentiles and histogram can be computed on the true distribution
        rather than a strided subsample.
        """
        rng = np.random.default_rng()
        self._record_float_stats(
            ch,
            float(out.min()),
            float(out.max()),
            _tile_norm_levels(out),
            _subsample_flat(out, _FLOAT_STATS_PER_VOLUME_VALUES, rng),
            rng,
        )

    def _record_float_stats(
        self, ch: int, vmin: float, vmax: float, levels: tuple[float, float], sample: np.ndarray, rng
    ) -> None:
        """Append one timepoint's output statistics (from the whole volume, or streamed slab by slab)."""
        with self._stats_lock:
            if ch not in self.channel_float_stats:
                self.channel_float_stats[ch] = {
                    "flats": [],
                    "bytes": 0,
                    "seen": 0,
                    "mins": [],
                    "maxs": [],
                    "tile_lows": [],
                    "tile_highs": [],
                }
            entry = self.channel_float_stats[ch]
            entry["mins"].append(vmin)
            entry["maxs"].append(vmax)
            entry["tile_lows"].append(levels[0])
            entry["tile_highs"].append(levels[1])
            entry["bytes"], entry["seen"] = _keep_stats_sample(
                entry["flats"], entry["bytes"], sample, entry["seen"], rng
            )

    def _update_input_stats(self, ch: int, vol: np.ndarray) -> None:
        """Collect the pre-denoise INPUT distribution (attenuation-corrected raw fed to CP3,
        before the [0,1] rescale) so its p99.9 can inform raw_max. Same bounded accumulation as
        the output stats."""
        rng = np.random.default_rng()
        # Per-slice p99 accumulated at capture time (cannot be recovered from the
        # reservoir-subsampled flats); median across all z feeds the robust raw_max base.
        slice_p99 = np.percentile(vol, 99, axis=(1, 2)) if vol.ndim == 3 else None
        self._record_input_stats(
            ch,
            float(vol.min()),
            float(vol.max()),
            _tile_norm_levels(vol),
            slice_p99,
            _subsample_flat(vol, _FLOAT_STATS_PER_VOLUME_VALUES, rng),
            rng,
        )

    def _record_input_stats(
        self,
        ch: int,
        vmin: float,
        vmax: float,
        levels: tuple[float, float],
        slice_p99: np.ndarray | None,
        sample: np.ndarray,
        rng,
    ) -> None:
        """Append one timepoint's input statistics (from the whole volume, or streamed slab by slab)."""
        with self._stats_lock:
            if ch not in self.channel_input_stats:
                self.channel_input_stats[ch] = {
                    "flats": [],
                    "bytes": 0,
                    "seen": 0,
                    "mins": [],
                    "maxs": [],
                    "tile_lows": [],
                    "tile_highs": [],
                    "slice_p99": [],
                }
            entry = self.channel_input_stats[ch]
            entry["mins"].append(vmin)
            entry["maxs"].append(vmax)
            entry["tile_lows"].append(levels[0])
            entry["tile_highs"].append(levels[1])
            if slice_p99 is not None:
                entry["slice_p99"].extend(slice_p99.tolist())
            entry["bytes"], entry["seen"] = _keep_stats_sample(
                entry["flats"], entry["bytes"], sample, entry["seen"], rng
            )

    def _selfcal_settings(self, params: dict) -> dict:
        """Everything the frozen recast depends on besides the image: a recorded recast made with
        other settings is recomputed, not reused."""
        return {
            "raw_max_mult": float(params.get("raw_max_mult", 3.13)),
            "out_max_pct": float(params.get("out_max_pct", 99.99)),
            "headroom": float(self.selfcal_headroom),
            "bright_k": float(self.selfcal_bright_k),
            "area_max": int(self.selfcal_area_max),
            "black_point_frac": float(self.selfcal_black_point_frac),
            "black_k": float(self.selfcal_black_k),
            "bfloat16": self.use_bfloat16,
            **self.selfcal_inference,
            # Only when set, so a recast recorded without a reference timepoint stays reusable.
            **({"reference_tp": self.selfcal_reference_tp} if self.selfcal_reference_tp is not None else {}),
        }

    def _dynamic_settings(self, params: dict, constants: tuple[float, float, float] | None = None) -> dict:
        """The settings a dynamic-baseline scene's frozen reference (and its sidecar) is keyed on.

        ``constants``: the constant baseline's (raw_max, out_min, out_max). The reference is measured on
        the input scaled by that raw_max, so new constants (a re-run profile) re-measure it."""
        settings = {
            **self._selfcal_settings(params),
            "dynamic_baseline": self.dynamic_baseline,
            "anchor_pct": float(self.profile_anchor_pct),
        }
        if constants is not None:
            settings["baseline_constants"] = [float(v) for v in constants]
        return settings

    def _uses_reference(self, mode: str) -> bool:
        """Whether ``mode`` measures a per-scene reference timepoint (selfcal; dynamic with a baseline)."""
        return mode == "selfcal" or (mode == "dynamic" and self.dynamic_baseline != "none")

    def _drift_step_ordered(
        self,
        key: tuple[str, int],
        t_idx: int,
        raw: tuple[float, float],
        recorded: tuple[float, float] | None = None,
    ) -> dict:
        """:func:`_drift_step` from the previous registered (non-failed) timepoint's applied drift.

        Waits until every earlier registered timepoint of ``key`` has posted or failed, so the EMA runs
        in timepoint order whatever order the evals finish in. Tasks are submitted in that order, so
        an earlier timepoint is always running or done when a later one waits. With no earlier timepoint
        in this run, ``recorded`` (a previous run's applied drift just before ``t_idx``) is the previous one."""
        with self._selfcal_cond:
            order = self._selfcal_timepoints.setdefault(key, [])
            if int(t_idx) not in order:
                order.append(int(t_idx))
            posted = self._drift_posted.setdefault(key, {})
            while True:
                failed = self._selfcal_failed.get(key, set())
                earlier = [t for t in order[: order.index(int(t_idx))] if t not in failed]
                if all(t in posted for t in earlier):
                    break
                self._selfcal_cond.wait()
            step = _drift_step(
                posted[earlier[-1]] if earlier else recorded, raw, self.dynamic_max_adjust, self.dynamic_smoothing
            )
            posted[int(t_idx)] = (step["scale"], step["offset"])
            self._selfcal_cond.notify_all()
        return step

    def _dynamic_with_baseline(
        self,
        task: DenoiseTask,
        out: np.ndarray,
        params: dict,
        const_out_min: float,
        const_out_max: float,
        out_max_pct: float,
        const_raw_max: float | None = None,
    ) -> tuple[float, float]:
        """Dynamic recast on a baseline: the baseline recast moved by this timepoint's bounded, smoothed drift."""
        ch, t_idx = task.channel, task.t_idx
        key = task.scene_key or str(task.output_path)
        sidecar = Path(task.output_path).parent / SELFCAL_SIDECAR
        constants = None
        if self.dynamic_baseline == "constant":
            constants = (float(const_raw_max or 0.0), float(const_out_min), float(const_out_max))
        settings = self._dynamic_settings(params, constants)
        stats = _profile_volume_stats(
            out,
            black_k=self.selfcal_black_k,
            black_point_frac=self.selfcal_black_point_frac,
            bright_k=self.selfcal_bright_k,
            area_max=self.selfcal_area_max,
            headroom=self.selfcal_headroom,
            out_max_pct=out_max_pct,
            anchor_pct=self.profile_anchor_pct,
        )
        reference = self._selfcal_frozen(key, ch, t_idx, "drift_reference", sidecar=sidecar, settings=settings)
        resumed = reference is not None
        if reference is None:
            reference = {k: stats[k] for k in ("black_point", "out_max", "anchor")}
            self._selfcal_set(key, ch, "drift_reference", reference, sidecar=sidecar, settings=settings)
        if self.dynamic_baseline == "selfcal":
            base_min, base_max = float(reference["black_point"]), float(reference["out_max"])
        else:
            base_min, base_max = const_out_min, const_out_max
        base_range = base_max - base_min
        # A resumed scene's first submitted timepoint continues the EMA from the last one recorded before it.
        recorded = self._recorded_drift(Path(task.output_path).parent, ch, t_idx) if resumed else None
        step = self._drift_step_ordered((key, ch), t_idx, _drift_raw(reference, stats, base_range), recorded)
        out_min = base_min + step["offset"] * base_range
        out_max = out_min + step["scale"] * base_range
        record = {"t": int(t_idx), **step, "out_min": out_min, "out_max": out_max}
        print(
            f"[CP3 Runner] dynamic ch{ch} {key} T{t_idx}: drift scale {step['raw_scale']:.4f} -> "
            f"{step['scale']:.4f}, offset {step['raw_offset']:+.4f} -> {step['offset']:+.4f}; "
            f"out_min={out_min:.4f} out_max={out_max:.4f}",
            flush=True,
        )
        self._record_dynamic_adjustment(Path(task.output_path).parent, ch, record)
        return out_min, out_max

    def _drift_scene_lock(self, scene_dir: Path) -> threading.Lock:
        """The lock serialising ``scene_dir``'s DYNAMIC_ADJUSTMENTS reads, writes and pending rows."""
        with self._drift_log_lock:
            return self._drift_scene_locks.setdefault(str(scene_dir), threading.Lock())

    def _recorded_drift(self, scene_dir: Path, ch: int, t_idx: int) -> tuple[float, float] | None:
        """The applied (scale, offset) DYNAMIC_ADJUSTMENTS records for the last timepoint before ``t_idx``."""
        import json

        path = scene_dir / DYNAMIC_ADJUSTMENTS
        try:
            with self._drift_scene_lock(scene_dir):
                pending = self._drift_pending.get(str(scene_dir), {}).get(str(ch), {})
                if not path.exists() and not pending:
                    return None
                on_disk = json.loads(path.read_text(encoding="utf-8")).get(str(ch), []) if path.exists() else []
                rows = [r for r in on_disk if isinstance(r, dict) and isinstance(r.get("t"), int)]
                if len(rows) != len(on_disk):
                    # Rows without an integer t are skipped; the pending rows and the rest still count.
                    print(
                        f"[CP3 Runner] Ignoring unreadable rows in {path} ({len(on_disk) - len(rows)} without an integer t)",
                        flush=True,
                    )
                rows = [r for r in rows if r["t"] not in pending] + list(pending.values())
            before = [r for r in rows if int(r["t"]) < int(t_idx)]
            if not before:
                return None
            last = max(before, key=lambda r: int(r["t"]))
            return float(last["scale"]), float(last["offset"])
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
            # Only the EMA's starting point: a damaged record restarts the drift instead of failing the timepoint.
            print(f"[CP3 Runner] Ignoring unreadable {path} (the drift restarts at T{t_idx}): {exc!r}", flush=True)
            return None

    def _record_dynamic_adjustment(self, scene_dir: Path, ch: int, record: dict) -> None:
        """Append one timepoint's adjustment to the scene's DYNAMIC_ADJUSTMENTS (atomic replace).

        A row whose replace is refused (Windows: another handle holds the file, typically Defender's
        real-time scan) stays pending in memory and rides along with the scene's next successful
        write, so a transient refusal cannot drop one timepoint while the later ones land.
        """
        import json

        path = scene_dir / DYNAMIC_ADJUSTMENTS
        with self._drift_scene_lock(scene_dir):
            pending = self._drift_pending.setdefault(str(scene_dir), {})
            pending.setdefault(str(ch), {})[int(record["t"])] = record
            try:
                data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            except (OSError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}  # a damaged record is rebuilt from the rows still in memory
            for ch_key, by_t in pending.items():
                existing = data.get(ch_key, [])
                rows = (
                    [r for r in existing if isinstance(r, dict) and isinstance(r.get("t"), int) and r["t"] not in by_t]
                    if isinstance(existing, list)
                    else []
                )
                data[ch_key] = sorted([*rows, *by_t.values()], key=lambda r: r["t"])
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                scene_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                _replace_with_retry(tmp, path)
            except OSError as exc:
                held = ", ".join(f"ch{c} T{t}" for c, by_t in pending.items() for t in sorted(by_t))
                print(
                    f"[CP3 Runner] Could not record the dynamic adjustment in {path} "
                    f"({held} stay pending until the scene's next write): {exc}",
                    flush=True,
                )
                tmp.unlink(missing_ok=True)
                return
            del self._drift_pending[str(scene_dir)]

    def register_selfcal_timepoint(self, scene_key: str, ch: int, t_idx: int) -> None:
        """Record a selfcal task before it is submitted, so its position's reference is known.

        Submit a position's timepoints in increasing order: the first one registered (and not
        failed) is the one the recast is measured on.
        """
        with self._selfcal_cond:
            self._selfcal_timepoints.setdefault((scene_key, ch), []).append(int(t_idx))

    def _selfcal_reference(self, key: tuple[str, int]) -> int | None:
        """The timepoint that measures ``key``'s recast. Caller holds ``_selfcal_cond``."""
        failed = self._selfcal_failed.get(key, set())
        return next((t for t in self._selfcal_timepoints.get(key, []) if t not in failed), None)

    def _selfcal_abandon(self, scene_key: str, ch: int, t_idx: int) -> None:
        """A selfcal task failed: if it was its position's reference, the next timepoint takes over."""
        with self._selfcal_cond:
            self._selfcal_failed.setdefault((scene_key, ch), set()).add(int(t_idx))
            self._selfcal_cond.notify_all()

    def _selfcal_frozen(
        self,
        scene_key: str,
        ch: int,
        t_idx: int,
        field: str,
        *,
        sidecar: Path | None = None,
        settings: dict | None = None,
    ):
        """The frozen selfcal recast ``field`` for a (scene, channel), or None if this timepoint must
        measure it and pass it to :meth:`_selfcal_set`.

        Only the position's reference timepoint measures; every other timepoint waits here for its
        value, so the recast does not depend on which task finishes first. With ``sidecar`` a value a
        previous run recorded beside the scene's outputs is reused, so resuming at a later timepoint
        keeps the earlier timepoints' recast.
        """
        key = (scene_key, ch)
        with self._selfcal_cond:
            entry = self._selfcal_cache.get(key)
            if entry is None:
                entry = _load_selfcal_recast(sidecar, ch, settings or {}) if sidecar is not None else {}
                self._selfcal_cache[key] = entry
            registered = self._selfcal_timepoints.setdefault(key, [])
            if int(t_idx) not in registered:  # a caller that did not register: first come, first measured
                registered.append(int(t_idx))
            while field not in entry and self._selfcal_reference(key) != int(t_idx):
                self._selfcal_cond.wait()
            reference_tp = self.selfcal_reference_tp
            if field not in entry and reference_tp is not None and int(t_idx) != reference_tp:
                raise RuntimeError(
                    f"selfcal_reference_tp={reference_tp}: T{reference_tp} measures the recast of {scene_key} "
                    f"channel {ch}, but it is not in this run (or it failed) and {sidecar} records no recast "
                    f"made with these settings. Include T{reference_tp} in the run, or clear selfcal_reference_tp."
                )
            return entry.get(field)

    def _selfcal_set(
        self,
        scene_key: str,
        ch: int,
        field: str,
        value,
        *,
        sidecar: Path | None = None,
        settings: dict | None = None,
    ) -> None:
        """Freeze the reference timepoint's measured ``field`` and wake the timepoints waiting for it."""
        with self._selfcal_cond:
            entry = self._selfcal_cache.setdefault((scene_key, ch), {})
            entry[field] = value
            if sidecar is not None:
                _save_selfcal_recast(sidecar, ch, entry, settings or {})
            self._selfcal_cond.notify_all()

    def process_task(
        self,
        task: DenoiseTask,
        mode: str,
        eval_mode: str,
        p_low: float = 1.0,
        p_high: float = 99.0,
    ) -> int:
        """Process a single denoising task.

        Returns 1 on success, 0 on failure.
        """
        try:
            t_idx = task.t_idx
            ch = task.channel
            vol = task.vol
            params = task.rescale_params or {}

            # Lazy-load TIFF in worker thread so file I/O runs in parallel
            # with GPU inference instead of serially in the main thread.
            imread_ns = 0
            if vol is None:
                if task.input_path is None:
                    raise ValueError("Task has no volume data or input_path")
                stack = self._streamable(task.input_path)
                if stack is not None and mode == "dynamic" and self.dynamic_baseline != "none":
                    stack.close()
                    raise ValueError(
                        f"{task.input_path} does not fit in RAM and must stream, but the dynamic baseline "
                        f"(--dynamic_baseline {self.dynamic_baseline}) runs in RAM only; use selfcal or "
                        f"constant mode for this volume, or raise --host_ram_budget_gb."
                    )
                if stack is not None:
                    with stack:
                        self._process_streamed(task, stack, mode, eval_mode)
                    self._report_progress(t_idx, ch)
                    return 1
                _t0 = time.perf_counter_ns()
                vol = imread(str(task.input_path))
                imread_ns = time.perf_counter_ns() - _t0
                if vol.ndim == 2:
                    vol = vol[None, ...]
                elif vol.ndim != 3:
                    vol = np.squeeze(vol)
                    if vol.ndim != 3:
                        raise ValueError(f"Unsupported TIFF shape: {vol.shape} ({task.input_path})")
                vol = vol.astype(np.float32, copy=False)

            ch_raw_max, ch_out_min, ch_out_max, dyn_mult, dyn_out_min_pct, dyn_out_max_pct = _task_recast(
                params, mode, ch
            )

            # Capture the INPUT distribution (pre-rescale) for raw_max guidance.
            self._update_input_stats(ch, vol)

            # Save raw if requested
            if task.raw_output_path:
                self.saver.save_async(str(task.raw_output_path), vol.astype(np.uint16), compression=self.compression)

            # Rescale input. Hold as few full-volume copies as possible: with
            # several tasks in flight, each multi-GB copy held through the long
            # GPU eval multiplies into tens of GB of host RAM.
            if mode in ("dynamic", "selfcal"):
                # Per-stack self-calibrating recast: raw_max = mult x median-per-slice-p99 of
                # THIS volume (debris-robust), rescaled constant-style; out_min/out_max are set
                # from the denoised float below (mirrors the constant/batch_norm recast math).
                if mode == "selfcal" or self.dynamic_baseline == "selfcal":
                    # Freeze raw_max per position so input scaling is constant across timepoints.
                    selfcal_key = task.scene_key or str(task.output_path)
                    sidecar = Path(task.output_path).parent / SELFCAL_SIDECAR
                    settings = self._selfcal_settings(params) if mode == "selfcal" else self._dynamic_settings(params)
                    raw_max = self._selfcal_frozen(
                        selfcal_key, ch, t_idx, "raw_max", sidecar=sidecar, settings=settings
                    )
                    if raw_max is None:
                        raw_max = dyn_mult * _median_per_slice_p99(vol)
                        self._selfcal_set(selfcal_key, ch, "raw_max", raw_max, sidecar=sidecar, settings=settings)
                elif self.dynamic_baseline == "constant":
                    raw_max = float(ch_raw_max)
                else:
                    raw_max = dyn_mult * _median_per_slice_p99(vol)
                rescaled_f32, scale = self._rescale_input_constant(vol, raw_max)
                use_out_min, use_out_max = None, None  # computed post-denoise
                pre_normalized = True
            else:
                # Constant mode: fixed raw_max scaling to [0, 1]. No black-offset
                # subtraction here — offset correction belongs solely to the
                # black-reference step; denoise consumes that step's output.
                rescaled_f32, scale = self._rescale_input_constant(vol, float(ch_raw_max))
                use_out_min, use_out_max = ch_out_min, ch_out_max
                pre_normalized = True

            # Source volume no longer needed (the optional raw copy was already
            # queued above). Free it before the long eval so it isn't pinned.
            del vol

            # GPU denoising (with lock for thread safety)
            _t0 = time.perf_counter_ns()
            out = self._denoise_volume(rescaled_f32, eval_mode, pre_normalized=pre_normalized)
            eval_ns = time.perf_counter_ns() - _t0
            # Rescaled input is dead once eval returns.
            del rescaled_f32

            # Collect float statistics (subsamples internally — no full copy)
            self._update_float_stats(ch, out)

            # Dynamic mode: derive out_min/out_max from the denoised float now that we have it.
            # out_min = P{out_min_pct} of voxels above the modal background; out_max = P{out_max_pct}
            # of the full output — same math as the constant/batch_norm recast for parity.
            if mode == "dynamic" and self.dynamic_baseline == "none":
                bg_mode = _fine_mode_below_p90(out)
                above = out[out > bg_mode]
                use_out_min = float(np.percentile(above, dyn_out_min_pct)) if above.size else float(bg_mode)
                use_out_max = float(np.percentile(out, dyn_out_max_pct))
            elif mode == "dynamic":
                use_out_min, use_out_max = self._dynamic_with_baseline(
                    task, out, params, float(ch_out_min), float(ch_out_max), dyn_out_max_pct, float(ch_raw_max)
                )
            elif mode == "selfcal":
                # Same recast as denoise_contrast.selfcal_recast_endpoints (kept inline: the CP3 runner
                # must not import bfs2.preprocessing, which pulls CuPy). out_max = interphase-masked
                # P{out_max_pct} of the float x (1+headroom) — compact very-bright apoptotic/mitotic
                # objects are excluded so they don't inflate out_max (and, via the cap, out_min) and
                # dim the interphase nuclei. out_min = mode + selfcal_black_k * background-noise-sigma
                # (clips the dim noise tail while preserving signal), capped at frac x out_max. Frozen
                # per position so it is held constant across the scene's timepoints.
                key = task.scene_key or str(task.output_path)
                sidecar = Path(task.output_path).parent / SELFCAL_SIDECAR
                settings = self._selfcal_settings(params)
                # Freeze the recast COMPONENTS (mode, noise-sigma, out_max) per position so every k in
                # a sweep — and every timepoint — derives out_min from the same frozen values.
                components = self._selfcal_frozen(key, ch, t_idx, "components", sidecar=sidecar, settings=settings)
                is_setter = components is None
                if components is None:
                    bg_mode0 = _fine_mode_below_p90(out)
                    sigma0 = _bg_noise_sigma(out, bg_mode0)
                    unmasked_p, masked_p = _interphase_masked_percentile(
                        out, dyn_out_max_pct, self.selfcal_bright_k, self.selfcal_area_max
                    )
                    components = (bg_mode0, sigma0, masked_p * (1.0 + self.selfcal_headroom))
                    self._selfcal_set(key, ch, "components", components, sidecar=sidecar, settings=settings)
                bg_mode, sigma_bg, omax = components
                cap = self.selfcal_black_point_frac * omax

                def _omin_for_k(kk: float) -> float:
                    return min(float(bg_mode) + float(kk) * float(sigma_bg), cap)

                use_out_min = _omin_for_k(self.selfcal_black_k)
                use_out_max = omax
                # k-sweep: write one uint16 stack per k to sibling ..._k{k} dirs for inspection.
                for kk in self.selfcal_black_k_sweep:
                    dn_k = self._convert_float_to_uint16(out, _omin_for_k(kk), omax)
                    p_k = _sweep_output_path(task.output_path, kk)
                    p_k.parent.mkdir(parents=True, exist_ok=True)
                    self.saver.save_async(str(p_k), dn_k, compression=self.compression)
                if is_setter:  # this TP set the frozen recast — log it
                    drop = 100.0 * (1.0 - masked_p / max(unmasked_p, 1e-9))
                    print(
                        f"[CP3 Runner] selfcal ch{ch} {key} T{t_idx}: mode={bg_mode:.4f} sigma_bg={sigma_bg:.4f} "
                        f"P{dyn_out_max_pct} masked-drop {drop:.0f}% -> out_max={omax:.4f} "
                        f"out_min(k={self.selfcal_black_k})={use_out_min:.4f}"
                        + (f" sweep_k={list(self.selfcal_black_k_sweep)}" if self.selfcal_black_k_sweep else ""),
                        flush=True,
                    )

            # Convert to uint16
            dn_out = self._convert_float_to_uint16(out, use_out_min, use_out_max)
            # Denoised float volume is dead once converted to uint16.
            del out

            # Save output asynchronously (returns ns spent blocked on save queue back-pressure)
            # No copy needed: ownership transfers to saver thread.
            save_wait_ns = self.saver.save_async(str(task.output_path), dn_out, compression=self.compression)

            self._record_task_timing(imread_ns, eval_ns, save_wait_ns)

            # Drop our reference (the saver thread keeps its own).
            del dn_out

            self._report_progress(t_idx, ch)
            return 1

        except Exception as e:
            print(f"[ThreadedDenoiser] Error processing T={task.t_idx} C={task.channel}: {e}", flush=True)
            traceback.print_exc()
            if self._uses_reference(mode):
                self._selfcal_abandon(task.scene_key or str(task.output_path), task.channel, task.t_idx)
            return 0

    def _report_progress(self, t_idx: int, ch: int) -> None:
        """Progress line with the per-task timing breakdown, so users can attribute slow runs to
        imread (slow share), eval (Blackwell cudnn / no bf16), or save_wait (zstd CPU bottleneck)."""
        with self._progress_lock:
            self._completed += 1
            n = self._completed
            total = self._total
            last_imread_ms = self._last_imread_ns / 1e6
            last_eval_ms = self._last_eval_ns / 1e6
            last_save_wait_ms = self._last_save_wait_ns / 1e6
        if n == 1 or n % 5 == 0 or (total > 0 and n == total):
            elapsed = time.time() - self._start_time
            rate = n / elapsed if elapsed > 0 else 0
            submitted, completed, pending = self.saver.stats()
            if total > 0:
                eta = (total - n) / rate if rate > 0 else 0
                progress = f"{n}/{total} ({100 * n // total}%)"
                eta_str = f", ETA {eta:.0f}s"
            else:
                progress = f"{n}/?"
                eta_str = ""
            print(
                f"[Progress] {progress} "
                f"T={t_idx} C={ch} | {rate:.1f} tp/s{eta_str} "
                f"| writes {completed}/{submitted} pending={pending} "
                f"| imread={last_imread_ms:.0f}ms eval={last_eval_ms:.0f}ms "
                f"save_wait={last_save_wait_ms:.0f}ms",
                flush=True,
            )

    # ------------------------------------------------------------------ streaming
    def _budget_bytes(self) -> int:
        return int(self.host_ram_budget) or _host_ram_budget_bytes()

    def _task_budget_bytes(self) -> int:
        """A streamed task's share of the host-RAM budget: in-flight tasks hold their slabs at once."""
        return max(1, self._budget_bytes() // max(1, self.max_workers))

    def _fits_in_ram(self, n_voxels: int) -> bool:
        """Whether in-RAM tasks of this size fit the budget: one per GPU slot evaluating at the full
        working set, the rest of the in-flight tasks holding their input while they wait for a slot."""
        evaluating = max(1, self.num_gpus)
        waiting = max(0, self.max_workers - evaluating)
        need = n_voxels * (evaluating * _INRAM_BYTES_PER_VOXEL + waiting * _QUEUED_BYTES_PER_VOXEL)
        return need <= self._budget_bytes()

    def _streamable(self, path) -> Any:
        """A lazily read stack for a TIFF input that should stream, else None (the in-RAM path)."""
        if self.stream_mode == "never":
            return None
        try:
            stack = _open_zstack(path)
        except Exception as exc:  # unreadable here: the in-RAM path reports it with imread's error
            print(f"[CP3 Runner] {Path(path).name}: not streamable ({exc}); reading it whole", flush=True)
            return None
        n_voxels = int(np.prod(stack.shape, dtype=np.int64))
        streams = (
            stack.dtype in (np.uint8, np.uint16)
            and stack.paged
            and stack.shape[0] >= _STREAM_MIN_PLANES
            and (self.stream_mode == "always" or not self._fits_in_ram(n_voxels))
        )
        if not streams:
            stack.close()
            return None
        return stack

    def _eval_plane_group(self, height: int, width: int, eval_mode: str) -> int:
        """Planes per forward batch of the eval, so slab edges fall on batch edges."""
        if eval_mode != "3d":
            return 1
        if self.gpu_tiler_batch > 0:
            return self.gpu_tiler_plane_chunk
        return _cp3_plane_group(height, width)

    def _slab_planes(self, height: int, width: int, bytes_per_voxel: int, group: int = 1) -> int:
        if self.stream_slab_planes > 0:
            n = int(self.stream_slab_planes)
        else:
            n = self._task_budget_bytes() // max(1, height * width * bytes_per_voxel)
        return max(group, (n // group) * group)

    def _selfcal_peek(self, scene_key: str, ch: int, field: str, *, sidecar: Path, settings: dict):
        """The frozen selfcal ``field`` if already known (or recorded by an earlier run), without waiting."""
        with self._selfcal_cond:
            entry = self._selfcal_cache.get((scene_key, ch))
            if entry is None:
                entry = _load_selfcal_recast(sidecar, ch, settings)
                self._selfcal_cache[(scene_key, ch)] = entry
            return entry.get(field)

    def _process_streamed(self, task: DenoiseTask, stack, mode: str, eval_mode: str) -> None:
        """Denoise one TIFF timepoint in z-slabs; writes exactly what the in-RAM path writes.

        Input pass: the input statistics and per-slice p99 (raw_max) from uint16 slabs.
        Eval pass: Cellpose on slabs aligned to its plane batches; the float32 result goes
        to a scratch spill beside the output. Statistics passes over the spill: the output
        tile levels, and for dynamic / the selfcal reference the recast endpoints. Last
        pass: convert to uint16 and write.
        """
        t_idx, ch = task.t_idx, task.channel
        params = task.rescale_params or {}
        ch_raw_max, ch_out_min, ch_out_max, dyn_mult, dyn_out_min_pct, dyn_out_max_pct = _task_recast(params, mode, ch)
        Z, Y, X = stack.shape
        n_voxels = Z * Y * X
        group = self._eval_plane_group(Y, X, eval_mode)
        eval_planes = self._slab_planes(Y, X, _SLAB_EVAL_BYTES_PER_VOXEL, group)
        pass_planes = self._slab_planes(Y, X, _SLAB_PASS_BYTES_PER_VOXEL)
        print(
            f"[CP3 Runner] T={t_idx} C={ch}: {Z}x{Y}x{X} streams in z-slabs "
            f"(eval {eval_planes} planes in groups of {group}, passes {pass_planes} planes; "
            f"task budget {self._task_budget_bytes() / 1e9:.1f} GB)",
            flush=True,
        )

        # ---- input pass: what _update_input_stats takes from the whole float32 volume
        t0 = time.perf_counter_ns()
        in_rng = np.random.default_rng()
        in_tiles = _TileLevels(Y, X, integer_dtype=stack.dtype)
        in_sample = _StreamedSubsample(n_voxels, _FLOAT_STATS_PER_VOLUME_VALUES, in_rng)
        slice_p99: list[np.ndarray] = []
        vmin = vmax = None
        for z0, z1 in _slab_bounds(Z, pass_planes):
            raw = stack[z0:z1]
            vol = raw.astype(np.float32, copy=False)
            vmin = vol.min() if vmin is None else min(vmin, vol.min())
            vmax = vol.max() if vmax is None else max(vmax, vol.max())
            slice_p99.append(np.percentile(vol, 99, axis=(1, 2)))
            in_tiles.add(raw)
            in_sample.add(vol)
            del raw, vol
        per_slice = np.concatenate(slice_p99)
        self._record_input_stats(ch, float(vmin), float(vmax), in_tiles.levels(), per_slice, in_sample.sample(), in_rng)
        if task.raw_output_path:
            _write_planes(
                task.raw_output_path,
                (stack[z].astype(np.float32).astype(np.uint16) for z in range(Z)),
                (Z, Y, X),
                self.compression,
            )
        imread_ns = time.perf_counter_ns() - t0

        # ---- raw_max (selfcal: the position's reference timepoint measures it)
        selfcal_key = task.scene_key or str(task.output_path)
        sidecar = Path(task.output_path).parent / SELFCAL_SIDECAR
        settings = self._selfcal_settings(params)
        if mode in ("dynamic", "selfcal"):
            raw_max = None
            if mode == "selfcal":
                raw_max = self._selfcal_frozen(selfcal_key, ch, t_idx, "raw_max", sidecar=sidecar, settings=settings)
            if raw_max is None:
                raw_max = dyn_mult * float(np.median(per_slice))
                if mode == "selfcal":
                    self._selfcal_set(selfcal_key, ch, "raw_max", raw_max, sidecar=sidecar, settings=settings)
        else:
            raw_max = float(ch_raw_max)

        # ---- eval pass into the spill; the first pass of every whole-volume statistic
        spill = _FloatSpill(task.output_path, (Z, Y, X), self.spill_dir)
        try:
            out_rng = np.random.default_rng()
            out_tiles = _TileLevels(Y, X)
            out_sample = _StreamedSubsample(n_voxels, _FLOAT_STATS_PER_VOLUME_VALUES, out_rng)
            omin = omax = None
            dynamic: _DynamicEndpoints | None = None
            selfcal: _SelfcalComponents | None = None
            if mode == "dynamic":
                dynamic = _DynamicEndpoints(dyn_out_min_pct, dyn_out_max_pct)
            elif mode == "selfcal" and (
                self._selfcal_peek(selfcal_key, ch, "components", sidecar=sidecar, settings=settings) is None
            ):
                selfcal = _SelfcalComponents(
                    dyn_out_max_pct, self.selfcal_bright_k, self.selfcal_area_max, self.selfcal_headroom
                )
            stats: _DenoisedStats | None = dynamic or selfcal
            eval_ns = 0
            for z0, z1 in _slab_bounds(Z, eval_planes):
                rescaled, _ = self._rescale_input_constant(stack[z0:z1].astype(np.float32, copy=False), raw_max)
                t1 = time.perf_counter_ns()
                out = self._denoise_volume(rescaled, eval_mode, pre_normalized=True)
                eval_ns += time.perf_counter_ns() - t1
                del rescaled
                out = np.asarray(out, dtype=np.float32)
                if out.ndim == 2:
                    out = out[np.newaxis]
                if out.shape != (z1 - z0, Y, X):
                    raise ValueError(f"denoise returned {out.shape} for a {(z1 - z0, Y, X)} slab")
                spill.append(out)
                out_tiles.add(out)
                out_sample.add(out)
                omin = out.min() if omin is None else np.minimum(omin, out.min())
                omax = out.max() if omax is None else np.maximum(omax, out.max())
                if stats is not None:
                    stats.feed(out)
                del out

            # ---- whole-volume statistics from the spill (tile refinement rides the first pass)
            out_tiles.want()
            tiles_pending = out_tiles.needs_refine
            done = stats is None or stats.advance()
            while not done:
                for slab in spill.slabs(pass_planes):
                    stats.feed(slab)
                    if tiles_pending:
                        out_tiles.refine(slab)
                if tiles_pending:
                    out_tiles.end_refine()
                    tiles_pending = False
                done = stats.advance()

            # ---- recast endpoints
            sweep: list[tuple[float, float]] = []
            if mode == "constant":
                use_out_min, use_out_max = ch_out_min, ch_out_max
            elif dynamic is not None:
                use_out_min, use_out_max = dynamic.out_min, dynamic.out_max
            else:
                components = self._selfcal_frozen(
                    selfcal_key, ch, t_idx, "components", sidecar=sidecar, settings=settings
                )
                is_setter = components is None
                if components is None:
                    if selfcal is None:
                        raise RuntimeError("selfcal reference timepoint has no measured components")
                    components = selfcal.components
                    self._selfcal_set(selfcal_key, ch, "components", components, sidecar=sidecar, settings=settings)
                bg_mode, sigma_bg, omax_k = components
                cap = self.selfcal_black_point_frac * omax_k

                def _omin_for_k(kk: float) -> float:
                    return min(float(bg_mode) + float(kk) * float(sigma_bg), cap)

                use_out_min, use_out_max = _omin_for_k(self.selfcal_black_k), omax_k
                sweep = [(kk, _omin_for_k(kk)) for kk in self.selfcal_black_k_sweep]
                if is_setter and selfcal is not None:
                    drop = 100.0 * (1.0 - selfcal.masked / max(selfcal.unmasked, 1e-9))
                    print(
                        f"[CP3 Runner] selfcal ch{ch} {selfcal_key} T{t_idx}: mode={bg_mode:.4f} "
                        f"sigma_bg={sigma_bg:.4f} P{dyn_out_max_pct} masked-drop {drop:.0f}% -> "
                        f"out_max={omax_k:.4f} out_min(k={self.selfcal_black_k})={use_out_min:.4f}"
                        + (f" sweep_k={list(self.selfcal_black_k_sweep)}" if self.selfcal_black_k_sweep else ""),
                        flush=True,
                    )

            # ---- convert and write (finishes the tile refinement when no statistic needed a pass)
            def _planes(lo, hi):
                for slab in spill.slabs(pass_planes):
                    if tiles_pending:
                        out_tiles.refine(slab)
                    yield from self._convert_float_to_uint16(slab, lo, hi)

            t2 = time.perf_counter_ns()
            for kk, k_min in sweep:
                p_k = _sweep_output_path(task.output_path, kk)
                p_k.parent.mkdir(parents=True, exist_ok=True)
                _write_planes(p_k, _planes(k_min, use_out_max), (Z, Y, X), self.compression)
                if tiles_pending:
                    out_tiles.end_refine()
                    tiles_pending = False
            _write_planes(task.output_path, _planes(use_out_min, use_out_max), (Z, Y, X), self.compression)
            if tiles_pending:
                out_tiles.end_refine()
            save_ns = time.perf_counter_ns() - t2
            self._record_float_stats(ch, float(omin), float(omax), out_tiles.levels(), out_sample.sample(), out_rng)
        finally:
            spill.close()
        self._record_task_timing(imread_ns, eval_ns, save_ns)

    def process_task_with_semaphore(
        self,
        task: DenoiseTask,
        mode: str,
        eval_mode: str,
        p_low: float,
        p_high: float,
        semaphore: Semaphore,
    ) -> int:
        """Process a single task and release semaphore when done (success or failure).

        This enables bounded parallelism - the semaphore limits how many tasks
        can be in-flight at once, preventing memory exhaustion.
        """
        try:
            return self.process_task(task, mode, eval_mode, p_low, p_high)
        finally:
            # Always release the semaphore to allow next task to start
            semaphore.release()
            # Clear the volume reference to allow garbage collection
            task.vol = None

    def process_tasks_parallel(
        self,
        tasks: list[DenoiseTask],
        mode: str,
        eval_mode: str,
        p_low: float = 1.0,
        p_high: float = 99.0,
    ) -> int:
        """Process denoising tasks with bounded parallel dispatch.

        Uses a semaphore to limit in-flight tasks (prevents OOM from loading
        too many volumes simultaneously). Worker threads handle rescaling and
        I/O while per-GPU locks synchronize inference across GPUs.
        """
        processed = 0

        if not tasks:
            return 0

        # Bound in-flight tasks: enough to keep all GPUs fed + I/O overlap,
        # but not so many that we exhaust memory with loaded volumes.
        max_inflight = self.max_workers + self.num_gpus
        semaphore = Semaphore(max_inflight)

        print(
            f"[ThreadedDenoiser] Processing {len(tasks)} tasks: "
            f"{self.num_gpus} GPU(s), {self.max_workers} workers, "
            f"max {max_inflight} in-flight",
            flush=True,
        )

        if mode == "selfcal" and self.selfcal_reference_tp is not None:
            # Submit the reference timepoint first; see _reference_first.
            tasks = sorted(tasks, key=lambda t: t.t_idx != self.selfcal_reference_tp)
        futures = []
        for task in tasks:
            if self._uses_reference(mode):
                self.register_selfcal_timepoint(task.scene_key or str(task.output_path), task.channel, task.t_idx)
            # Block if too many tasks in-flight (prevents OOM)
            semaphore.acquire()
            future = self.load_pool.submit(
                self.process_task_with_semaphore,
                task,
                mode,
                eval_mode,
                p_low,
                p_high,
                semaphore,
            )
            futures.append(future)

        # Wait for all processing to complete
        for future in as_completed(futures):
            try:
                result = future.result()
                processed += result
            except Exception as e:
                print(f"[ThreadedDenoiser] Task failed: {e}", flush=True)

        return processed

    def reset_stats(self) -> None:
        """Reset per-scene statistics so they don't accumulate across scenes."""
        with self._stats_lock:
            self.channel_float_stats.clear()
            self.channel_input_stats.clear()
        with self._progress_lock:
            self._completed = 0
            self._total = 0
            self._start_time = time.time()

    def get_float_stats(self) -> dict[int, dict]:
        """Compute final float statistics for all channels."""

        final_stats: dict[int, dict] = {}

        with self._stats_lock:
            for ch, data in self.channel_float_stats.items():
                stats = _compute_float_stats_from_flats(
                    data.get("flats", []),
                    ch,
                    data.get("mins", []),
                    data.get("maxs", []),
                    data.get("tile_lows", []),
                    data.get("tile_highs", []),
                )
                if stats is not None:
                    in_data = self.channel_input_stats.get(ch)
                    if in_data:
                        in_stats = _compute_float_stats_from_flats(
                            in_data.get("flats", []),
                            ch,
                            in_data.get("mins", []),
                            in_data.get("maxs", []),
                            in_data.get("tile_lows", []),
                            in_data.get("tile_highs", []),
                        )
                        if in_stats is not None:
                            in_stats.pop("histogram", None)  # keep the input block compact
                            slice_p99 = in_data.get("slice_p99") or []
                            if slice_p99:
                                in_stats["median_slice_p99"] = float(np.median(slice_p99))
                            stats["input_stats"] = in_stats
                    final_stats[ch] = stats

        return final_stats

    def shutdown(self):
        """Shutdown thread pools and wait for pending saves."""
        print("[ThreadedDenoiser] Shutting down...", flush=True)
        self._heartbeat_stop.set()
        # Don't join — daemon thread will exit on its own; join could
        # block up to HEARTBEAT_INTERVAL_S waiting for the next wait() cycle.
        self.load_pool.shutdown(wait=True)
        self.saver.shutdown()
        print("[ThreadedDenoiser] Shutdown complete", flush=True)


def _load_allowed_tasks(tasks_file: str | None) -> set[tuple[int, int]] | None:
    """Load the explicit (channel, timepoint_1based) allow-set written by the
    orchestrator into a JSON sidecar.

    Returns None when no path is given OR when the file cannot be parsed —
    callers treat None as "no filtering, iterate the full range". The set form
    is used by the iterator gating to skip TPs already on disk so sparse re-runs
    don't re-decode done work.

    On parse failure, prints a `[CP3 Runner]` warning that includes the
    underlying exception type and message so users can see *why* their sidecar
    was ignored (missing file, malformed JSON, permission denied, etc.) instead
    of just "fell back to range-only".
    """
    if not tasks_file:
        return None
    try:
        import json as _json

        with open(tasks_file) as _f:
            data = _json.load(_f)
        return {(int(p[0]), int(p[1])) for p in data.get("tasks", [])}
    except Exception as e:
        print(
            f"[CP3 Runner] WARNING: failed to load tasks_file {tasks_file}: "
            f"{type(e).__name__}: {e}; falling back to range-only iteration "
            f"(check path, permissions, and JSON syntax)",
            flush=True,
        )
        return None


def _resolve_all_channels(raw: str) -> list[int]:
    """Resolve concrete channel indices for a ``--channels all`` request.

    Denoise input is usually a *directory* of per-channel TIFFs (e.g. the
    BlackReference/FixedOffsetCorrected output ``*_C0_T0001.tif`` / ``*_C1_...``),
    where ``BioImage(dir)`` cannot open anything and silently collapsed the
    selection to ``[0]`` — so ``all`` denoised only C0. Enumerate channels from
    the ``_C<n>_`` filename tokens first; fall back to reading the channel count
    from a single multi-channel image, then to ``[0]``.
    """
    try:
        p = Path(raw)
        if p.is_dir():
            found: set[int] = set()
            for tif in _list_tiff_files(p, "*", recursive=True):
                # Mirrors bfs2/utils/channel_naming.py (not imported: this runner is
                # spawned standalone in the CP3 env). Last token, and the lookahead
                # rejects the plate well name (_C11_49) so row-C wells parse correctly.
                chans = _CHANNEL_TOKEN_RE.findall(tif.name)
                if chans:
                    found.add(int(chans[-1]))
            if found:
                return sorted(found)
    except Exception:
        pass

    reader = _open_nd2_reader(raw)
    if reader is not None:
        try:
            with reader as r:
                return list(range(max(1, int(r.num_channels))))
        except Exception:
            return [0]

    try:
        from bioio import BioImage  # optional

        da = BioImage(raw).data
        count = int(da.sizes["C"]) if hasattr(da, "sizes") and "C" in da.sizes else 1
        return list(range(max(1, count)))
    except Exception:
        return [0]


def _open_nd2_reader(path: str):
    """Return a RemoteND2Reader for an ND2, or ``None`` if this env cannot.

    bioio reads ND2 through the ``nd2`` package, which raises
    NotImplementedError on a file whose experiment record never finalized
    (every loop typeless, ``LoopType.Unknown``) even though its pixel data
    reads back fine. RemoteND2Reader reads those files.

    The import is guarded because this runner is spawned standalone in the CP3
    conda env, which does not necessarily carry ``bfs2`` -- the same reason the
    channel-token regex above is duplicated rather than imported. When it is
    absent the caller falls back to BioImage, which is the pre-existing
    behaviour; the message says so, because the resulting failure on an
    unfinalized file is otherwise a bare NotImplementedError.
    """
    if not path.lower().split("?")[0].endswith(".nd2"):
        return None
    try:
        from bfs2.io.remote_file_utils import RemoteND2Reader
    except Exception as exc:
        print(
            f"[CP3 Runner] bfs2 not importable in this env ({type(exc).__name__}); "
            f"falling back to BioImage for {path}. An ND2 whose experiment record "
            f"never finalized will fail to open this way.",
            flush=True,
        )
        return None
    return RemoteND2Reader(path)


def _iter_nd2_timepoints(reader, ch, tp_range, scene_index, matches_shard, in_task_set, log_mem=None):
    """Yield ``(1-based timepoint, ZYX float32)`` for an ND2, one timepoint at a time.

    Module level, not nested in the runner's main(), so the window and filter
    logic below is reachable from a unit test -- everything nested in main() is
    unreachable and therefore unverified.

    ``matches_shard`` and ``in_task_set`` are the runner's sharding predicates,
    passed in rather than closed over. ``tp_range`` is 1-based and inclusive,
    matching the CLI; the iteration window is clamped to the file's real extent.
    """
    T, C = int(reader.num_timepoints), int(reader.num_channels)
    print(
        f"[CP3 Runner] nd2 dims: T={T} C={C} Z={reader.num_z} S={reader.num_scenes} "
        f"channel_names={list(reader.channels)}",
        flush=True,
    )
    # Same guard as the BioImage path: remapping an invalid channel to C0 would
    # denoise the wrong channel.
    _validate_denoise_channel(ch, C)

    if tp_range is not None:
        s1, e1 = tp_range
        s0 = max(0, int(s1) - 1)
        e0 = min(T - 1, int(e1) - 1)
    else:
        s0, e0 = 0, T - 1
    print(
        f"[CP3 Runner] Single-file iteration window: T={T}, tp_range={tp_range}, "
        f"s0={s0}, e0={e0}, count={e0 - s0 + 1}, ch={ch}",
        flush=True,
    )

    for t in range(s0, e0 + 1):
        t_idx_1 = t + 1
        if not matches_shard(t_idx_1):
            continue
        if not in_task_set(ch, t_idx_1):
            continue
        if log_mem:
            log_mem(f"before read T={t_idx_1} C={ch}")
        vol = np.asarray(reader.read_zstack(t=t, c=ch, s=scene_index or 0), dtype=np.float32, order="C")
        gc.collect()
        if log_mem:
            log_mem(f"after read T={t_idx_1} C={ch}")
        yield (t_idx_1), vol


def _validate_denoise_channel(ch: int, num_channels: int) -> int:
    """Validate a requested denoise channel against the image channel count.

    Silently remapping an out-of-range channel to C0 would denoise the wrong
    channel, so raise instead.
    """
    if ch < 0 or ch >= num_channels:
        raise ValueError(
            f"Requested denoise channel {ch} is out of range for this image "
            f"(found {num_channels} channel(s); valid indices 0..{num_channels - 1})."
        )
    return ch


def _set_scene_or_raise(bio, scene_index: int) -> None:
    """Set the active scene, failing fast if it cannot be honored.

    A ``--scene`` was explicitly requested; silently continuing would denoise
    the wrong scene of a multi-scene file.
    """
    try:
        bio.set_scene(scene_index)
    except Exception as e:
        raise RuntimeError(
            f"Requested scene index {scene_index} but set_scene failed: {e}. "
            f"Refusing to continue on a possibly-incorrect scene."
        ) from e


def requested_tp_range(tp_start: int | None, tp_end: int | None) -> tuple[int, int] | None:
    """The ``--tp_start/--tp_end`` window, or None when the parent requested none.

    A ``None`` test, not truthiness: a series staged from ``T0000`` has a real window
    starting at 0, which a truthiness test read as "no filter" and denoised every
    timepoint. The parent omits both flags when no range was requested.
    """
    if tp_start is None or tp_end is None:
        return None
    return (tp_start, tp_end)


def main():
    ap = argparse.ArgumentParser(description="CP3 denoise runner")
    ap.add_argument("--raw", required=False, default=None)
    ap.add_argument("--out", required=False, default=None)
    ap.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to JSON manifest with list of scene entries (batched multi-scene mode).",
    )
    ap.add_argument("--mode", choices=["dynamic", "constant", "selfcal"], required=True)
    ap.add_argument("--channels", required=True)  # "0" or "0,1" or "all"
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--file_workers", type=int, default=2)
    ap.add_argument(
        "--max_inflight",
        type=int,
        default=0,
        help="Max in-flight denoise tasks (0=auto). Lower to reduce host RAM, higher to increase queue depth.",
    )
    ap.add_argument("--save_raw", action="store_true")
    ap.add_argument("--tp_start", type=int, default=None)
    ap.add_argument("--tp_end", type=int, default=None)
    ap.add_argument("--tp_stride", type=int, default=1, help="Process every Nth timepoint (for multi-GPU sharding).")
    ap.add_argument(
        "--tasks_file",
        default=None,
        help=(
            "Optional JSON file containing an explicit list of (channel, timepoint) pairs "
            "to process. Format: {'tasks': [[ch, tp], ...]}. When provided, iteration is "
            "filtered to this set in addition to --tp_start/--tp_end and --tp_stride. "
            "Used by the orchestrator to fill sparse gaps without re-decoding done TPs."
        ),
    )
    ap.add_argument(
        "--tp_offset",
        type=int,
        default=0,
        help="Shard offset for tp_stride (0-based). Example: stride=2, offset=1 processes even-indexed timepoints.",
    )
    # dynamic mode parameters
    ap.add_argument("--norm", default="percentile")
    ap.add_argument("--p_low", type=float, default=1.0)
    ap.add_argument("--p_high", type=float, default=99.0)
    # selfcal (one-pass per-position self-calibrating constant) mode: dynamic self-calibration math
    # (raw_max from input, out_min = modal background, out_max = P{out_max_pct} of the float) PLUS the
    # two-pass optimize-contrast top-end headroom and black-point cap, computed from the SAME float
    # that ships and held constant across a position's timepoints.
    ap.add_argument("--selfcal_headroom", type=float, default=0.20)
    ap.add_argument("--selfcal_black_point_frac", type=float, default=0.10)
    ap.add_argument("--selfcal_bright_k", type=float, default=3.0)
    ap.add_argument("--selfcal_area_max", type=int, default=757)  # px (mag-adaptive; caller converts um^2)
    ap.add_argument("--selfcal_black_k", type=float, default=3.0)  # out_min = mode + k * bg-noise-sigma
    ap.add_argument("--selfcal_black_k_sweep", default="")  # comma list, e.g. "0,1,2,3,4": write per-k stacks
    ap.add_argument("--selfcal_reference_tp", type=int, default=None)  # T the recast is measured on (None = first)
    # Streaming a timepoint in z-slabs when its in-RAM working set does not fit (threaded TIFF inputs).
    # Dynamic mode on a baseline (see ThreadedDenoiser.dynamic_baseline); "none" = per-stack dynamic recast.
    ap.add_argument("--dynamic_baseline", choices=["none", "selfcal", "constant"], default="none")
    ap.add_argument("--dynamic_max_adjust", type=float, default=0.10)
    ap.add_argument("--dynamic_smoothing", type=float, default=0.3)
    # Cross-project profile: denoise the listed volumes and write their profile statistics (no outputs).
    ap.add_argument("--profile_tasks", default="")
    ap.add_argument("--profile_out", default="")
    ap.add_argument("--profile_anchor_pct", type=float, default=99.0)
    ap.add_argument("--stream", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--host_ram_budget_gb", type=float, default=0.0)  # 0 = 60% of the RAM available at start
    ap.add_argument("--spill_dir", default="")  # scratch folder for the float32 spill (default: beside the output)
    ap.add_argument("--stream_slab_planes", type=int, default=0)  # 0 = sized from the budget
    # legacy constant parameters (deprecated, use per-channel)
    ap.add_argument("--raw_max", type=int, default=2000)
    ap.add_argument("--p99", type=int, default=8000)
    ap.add_argument("--out_min", type=float, default=0.0)
    ap.add_argument("--out_max", type=float, default=65535.0)
    # per-channel constant rescaling parameters (ch0-ch3)
    for ch in range(4):
        ap.add_argument(f"--ch{ch}_raw_max", type=int, default=2000)
        ap.add_argument(f"--ch{ch}_out_min", type=float, default=0.0)
        ap.add_argument(f"--ch{ch}_out_max", type=float, default=65535.0)
        # per-channel dynamic (per-stack self-calibrating) recast parameters
        ap.add_argument(f"--ch{ch}_raw_max_mult", type=float, default=3.13)
        ap.add_argument(f"--ch{ch}_out_min_pct", type=float, default=0.0)
        ap.add_argument(f"--ch{ch}_out_max_pct", type=float, default=99.99)
    # performance
    ap.add_argument("--eval_mode", choices=["slice", "3d"], default="3d")
    ap.add_argument("--scene", type=int, default=None)
    ap.add_argument("--no-gpu", action="store_false", dest="gpu", default=True, help="Disable GPU for denoising")
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="CUDA device(s), comma-separated (e.g. '0' or '0,1'). Loads one model per GPU for parallel inference.",
    )
    ap.add_argument("--pipeline", action="store_true", default=True, help="Enable pipelined async I/O (default: True)")
    ap.add_argument(
        "--threaded",
        action="store_true",
        default=True,
        help="Enable multithreaded mode with shared model (default: True)",
    )
    ap.add_argument(
        "--gpu_slots",
        type=int,
        default=1,
        help="Model instances per GPU. More slots = more concurrent inference per device.",
    )
    ap.add_argument(
        "--compression",
        type=str,
        default="zstd",
        help="TIFF compression for outputs: 'zstd' (recommended), 'zlib', or 'none'.",
    )
    ap.add_argument(
        "--denoise_model",
        type=str,
        default="denoise_cyto3",
        help="Cellpose 3 restoration model name (a name in cellpose.denoise.MODEL_NAMES, e.g. denoise_cyto3, deblur_nuclei)",
    )
    ap.add_argument(
        "--save_queue_depth",
        type=int,
        default=0,
        help="Pending TIFF write queue depth (0=auto: file_workers*2). Raise on slow shares to keep GPU fed.",
    )
    ap.add_argument(
        "--cudnn_benchmark",
        type=lambda v: str(v).lower() in ("true", "1", "yes"),
        default=True,
        help="Enable cuDNN autotune. True is faster after warmup; False skips the ~50s Blackwell first-call cost.",
    )
    ap.add_argument(
        "--use_bfloat16",
        action="store_true",
        default=False,
        help=(
            "Enable bfloat16 autocast during denoise inference (does not cast weights; "
            "Cellpose 3's fp32 input path is preserved). ~2x throughput on Blackwell; "
            "default off until validated."
        ),
    )
    ap.add_argument(
        "--compile_model",
        action="store_true",
        default=False,
        help="Wrap model.net with torch.compile(mode='max-autotune'). Pays ~30-60s warmup per slot.",
    )
    ap.add_argument(
        "--use_tensorrt",
        action="store_true",
        default=False,
        help="Build/load an ONNX→TensorRT engine for the denoise net (takes priority over "
        "--compile_model). Engine is cached as a .plan and reused on subsequent runs.",
    )
    ap.add_argument(
        "--trt_cache_dir",
        type=str,
        default=None,
        help="Directory for cached TensorRT .plan engines (optional; defaults to "
        "$BFS2_TRT_CACHE_DIR/denoise when set, else the Cellpose model dir, honoring "
        "CELLPOSE_LOCAL_MODELS_PATH, when omitted).",
    )
    ap.add_argument(
        "--trt_batch_size",
        type=int,
        default=8,
        help="Max batch size for the denoise TRT engine (dynamic range [1, N]). Matches Cellpose 3 tile batching.",
    )
    ap.add_argument(
        "--gpu_tiler",
        action="store_true",
        default=False,
        help=(
            "Run Cellpose's tiling, batching and tile averaging on the GPU instead of per-plane in "
            "NumPy. Same tiles and same arithmetic (outputs match core.run_net to float32 rounding), "
            "but it removes the GIL-held NumPy work that caps --gpu_slots scaling. Only applies when "
            "the input is already normalized (constant/dynamic/selfcal modes) and eval_mode=3d."
        ),
    )
    ap.add_argument(
        "--gpu_tiler_plane_chunk",
        type=int,
        default=8,
        help="Planes uploaded per GPU-tiler iteration. Device memory scales with this.",
    )
    ap.add_argument(
        "--trt_bsize",
        type=int,
        default=224,
        help="Tile size (spatial H=W) for the denoise TRT engine. Cellpose 3 denoise tiles to 224.",
    )
    args = ap.parse_args()

    # Validate: either --manifest or both --raw and --out must be provided
    if args.profile_tasks and not args.profile_out:
        ap.error("--profile_tasks needs --profile_out")
    if not args.profile_tasks and not args.manifest and (not args.raw or not args.out):
        ap.error("Either --manifest or both --raw and --out are required")
    if not (0.0 < args.dynamic_smoothing <= 1.0) or not (0.0 <= args.dynamic_max_adjust < 1.0):
        ap.error("--dynamic_smoothing must be in (0, 1] and --dynamic_max_adjust in [0, 1)")
    if args.dynamic_baseline != "none" and (args.mode != "dynamic" or not args.threaded):
        ap.error("--dynamic_baseline applies to --mode dynamic in threaded mode")
    if args.selfcal_reference_tp is not None and (args.mode != "selfcal" or not args.threaded):
        ap.error("--selfcal_reference_tp applies to --mode selfcal in threaded mode")

    # Validate selfcal recast params (out of range / non-finite -> zero/negative out_max or a
    # negative/NaN black point, which yields invalid output). NaN bypasses ordered comparisons, so
    # check finiteness explicitly. area_max <= 0 is intentionally allowed (disables the interphase
    # mask). The k-sweep is parsed HERE (before model setup) so bad entries fail fast, and the parsed
    # list is stored for the denoiser instantiation.
    if args.mode == "selfcal":
        import math as _math

        for _name, _val in (
            ("selfcal_headroom", args.selfcal_headroom),
            ("selfcal_black_point_frac", args.selfcal_black_point_frac),
            ("selfcal_bright_k", args.selfcal_bright_k),
            ("selfcal_black_k", args.selfcal_black_k),
        ):
            if not _math.isfinite(_val):
                ap.error(f"--{_name} must be finite (got {_val})")
        if args.selfcal_headroom <= -1.0:
            ap.error(f"--selfcal_headroom must be > -1 (got {args.selfcal_headroom}); out_max would be <= 0")
        for _name, _val in (
            ("selfcal_black_point_frac", args.selfcal_black_point_frac),
            ("selfcal_bright_k", args.selfcal_bright_k),
            ("selfcal_black_k", args.selfcal_black_k),
        ):
            if _val < 0.0:
                ap.error(f"--{_name} must be >= 0 (got {_val})")
        _sweep: list[float] = []
        for _tok in str(args.selfcal_black_k_sweep).split(","):
            _tok = _tok.strip()
            if not _tok:
                continue
            try:
                _kv = float(_tok)
            except ValueError:
                ap.error(f"--selfcal_black_k_sweep has a non-numeric entry: {_tok!r}")
            if not _math.isfinite(_kv) or _kv < 0.0:
                ap.error(f"--selfcal_black_k_sweep entries must be finite and >= 0 (got {_kv})")
            _sweep.append(_kv)
        args.selfcal_black_k_sweep = _sweep  # replace the raw string with the validated list

    # Fail fast on invalid TRT sizing so users get a clear message instead of an
    # opaque torch.randn / TensorRT error deep in engine construction.
    if args.use_tensorrt:  # pragma: no cover - CLI main(), not unit-tested
        if args.trt_batch_size < 1:
            ap.error(f"--trt_batch_size must be >= 1; got {args.trt_batch_size}")
        if args.trt_bsize < 1:
            ap.error(f"--trt_bsize must be >= 1; got {args.trt_bsize}")
    if args.gpu_tiler_plane_chunk < 1:
        ap.error(f"--gpu_tiler_plane_chunk must be >= 1; got {args.gpu_tiler_plane_chunk}")

    # Import torch and prime CUDA BEFORE importing bioio / cellpose. On
    # Blackwell + torch 2.12, importing cellpose before torch is initialized
    # leaves cuBLASLt in a state where the first F.linear call from main
    # thread fails with CUBLAS_STATUS_NOT_INITIALIZED. Initialization order
    # was: argparse → bioio → cellpose → torch → priming → eval (FAIL).
    # Correct order: argparse → torch → priming → bioio → cellpose → eval.
    import torch

    # cuDNN autotune. Default True (faster after the first call); set to False
    # via --cudnn_benchmark=false on systems where the ~50s Blackwell first-call
    # autotune dominates short runs.
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    torch.backends.cudnn.deterministic = False

    _device_ids_early: list[int] = []
    if args.device is not None and args.gpu and torch.cuda.is_available():
        n_available = torch.cuda.device_count()
        for d in args.device.split(","):
            d = d.strip()
            if d:
                dev_id = int(d)
                if dev_id < n_available:
                    _device_ids_early.append(dev_id)
        if not _device_ids_early:
            _device_ids_early = [0]

    if args.gpu and torch.cuda.is_available():
        try:
            _devs_to_warm = _device_ids_early if _device_ids_early else [0]
            for _dev in _devs_to_warm:
                _ = torch.zeros((1, 1)).to(f"cuda:{_dev}")
                torch.cuda.synchronize(_dev)
                print(f"[CP3 Runner] CUDA primed (early) on cuda:{_dev}", flush=True)
        except Exception as _e:
            print(f"[CP3 Runner] WARNING: early CUDA priming failed: {_e}", flush=True)

    def load_scene_entries(a):
        """Load scene entries from manifest or single --raw/--out args."""
        if a.manifest:
            import json as _json

            with open(a.manifest) as f:
                manifest = _json.load(f)
            entries = []
            for s in manifest["scenes"]:
                entries.append((s["raw"], s["out"], s.get("scene_idx")))
            print(
                f"[CP3 Runner] Loaded manifest with {len(entries)} scene(s) from {a.manifest}",
                flush=True,
            )
            return entries
        return [(a.raw, a.out, a.scene)]

    # Normalize compression setting.
    compression = str(args.compression).strip().lower()
    if compression in ("none", "false", "0", ""):
        compression = None
    elif compression not in ("zlib", "zstd"):
        print(f"[CP3 Runner] Unknown compression '{args.compression}', using zstd", flush=True)
        compression = "zstd"

    # Falls back to legacy (non per-channel) attrs if per-channel not set.
    def get_channel_params(ch: int):
        raw_max = getattr(args, f"ch{ch}_raw_max", args.raw_max)
        out_min = getattr(args, f"ch{ch}_out_min", args.out_min)
        out_max = getattr(args, f"ch{ch}_out_max", args.out_max)
        return raw_max, out_min, out_max

    def get_channel_dynamic_params(ch: int):
        """Per-channel dynamic (per-stack self-calibrating) recast params: raw_max = mult x
        median-per-slice-p99; out_min = P{out_min_pct} above the mode (0 = out_min AT the mode);
        out_max = P{out_max_pct}."""
        mult = getattr(args, f"ch{ch}_raw_max_mult", 3.13)
        out_min_pct = getattr(args, f"ch{ch}_out_min_pct", 0.0)
        out_max_pct = getattr(args, f"ch{ch}_out_max_pct", 99.99)
        return mult, out_min_pct, out_max_pct

    try:
        from bioio import BioImage
    except Exception:
        BioImage = None
    try:
        from cellpose import denoise as cp_denoise
    except Exception as e:
        print("Cellpose denoise not available in CP3 env:", e)
        sys.exit(1)

    # Re-assert cudnn.benchmark after cellpose import in case it changed it.
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    print(
        f"[CP3 Runner] cudnn.benchmark={torch.backends.cudnn.benchmark} "
        f"(True = autotune kernels; False = skip ~50s Blackwell first-call cost)",
        flush=True,
    )

    def parse_channels(s: str, raw: str):
        if s.strip().lower() == "all":
            return _resolve_all_channels(raw)
        out = []
        for part in str(s).split(","):
            s2 = part.strip()
            if s2:
                try:
                    out.append(int(s2))
                except Exception:
                    pass
        return out or [0]

    tp_range = requested_tp_range(args.tp_start, args.tp_end)
    tp_stride = max(1, int(args.tp_stride or 1))
    tp_offset = int(args.tp_offset or 0)
    # For manifest mode, parse channels using first scene's raw path
    _raw_for_channels = args.raw
    if not _raw_for_channels and args.manifest:
        _entries = load_scene_entries(args)
        if _entries:
            _raw_for_channels = _entries[0][0]
    channels = parse_channels(args.channels, _raw_for_channels or "")

    def _matches_shard(t_idx_1_based: int) -> bool:
        if tp_stride <= 1:
            return True
        return ((int(t_idx_1_based) - 1 - tp_offset) % tp_stride) == 0

    # Optional explicit (ch, tp_1based) allow-set for sparse gap-filling re-runs.
    # On load failure the helper itself prints a detailed warning with the
    # underlying exception, so the caller only needs to confirm the happy path.
    allowed_tasks = _load_allowed_tasks(args.tasks_file)
    if args.tasks_file and allowed_tasks is not None:
        print(
            f"[CP3 Runner] Loaded {len(allowed_tasks)} explicit (ch, tp) task(s) from {args.tasks_file}",
            flush=True,
        )

    def _in_task_set(ch: int, t_idx_1_based: int) -> bool:
        if allowed_tasks is None:
            return True
        return (int(ch), int(t_idx_1_based)) in allowed_tasks

    # Utilities
    def _ensure_zyx(a):
        if hasattr(a, "dims"):
            da = a
            if "Z" not in da.dims:
                da = da.expand_dims({"Z": 1})
            da = da.transpose("Z", "Y", "X")
            return np.asarray(da)
        arr = np.asarray(a)
        if arr.ndim == 2:
            return arr[None, ...]
        if arr.ndim == 3:
            return arr
        if arr.ndim >= 4 and all(d == 1 for d in arr.shape[:-3]):
            z, y, x = arr.shape[-3:]
            return arr.reshape(z, y, x)
        raise ValueError(f"Unsupported array shape {arr.shape}")

    def _log_mem(tag: str):
        if _PSUTIL:
            p = psutil.Process()
            rss = p.memory_info().rss / (1024**3)
            print(f"[MEM] {tag}: RSS={rss:.2f} GB", flush=True)

    def _iter_timepoints_tiff_dir(
        path: str, ch: int, tp_range: tuple[int, int] | None
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield per-timepoint volumes from a directory of TIFF files.

        Returns (1-based timepoint index, ZYX float32 numpy array) for each TIFF matching the channel.
        """
        dir_path = Path(path)
        if not dir_path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        print(f"[CP3 Runner] Reading TIFFs from directory: {path}", flush=True)

        # Find all TIFF files matching the channel. Preserve the strict glob for
        # multi-channel naming, then fall back to a permissive pattern when the
        # input directory holds single-channel OME-TIFFs (e.g. `*_T<num>.ome.tif`)
        # that don't embed `_C<ch>` in the filename.
        pattern = f"*_C{ch}_T*.tif"
        tiff_files = _list_tiff_files(dir_path, f"*_C{ch}_T*")
        if not tiff_files:
            fallback = "*_T*.tif"
            tiff_files = _list_tiff_files(dir_path, "*_T*")
            if tiff_files:
                print(
                    f"[CP3 Runner] Strict glob {pattern!r} matched 0 files; "
                    f"falling back to {fallback!r} ({len(tiff_files)} matches)",
                    flush=True,
                )
            else:
                print(f"[CP3 Runner] No TIFF files found matching pattern: {pattern}", flush=True)
                return

        print(f"[CP3 Runner] Found {len(tiff_files)} TIFF files for channel {ch}", flush=True)

        # Parse timepoint from filename and filter by range
        for t_idx, tiff_file in _files_by_timepoint(tiff_files):
            # Filter by timepoint range
            if tp_range is not None:
                if t_idx < tp_range[0] or t_idx > tp_range[1]:
                    continue
            if not _matches_shard(t_idx):
                continue
            if not _in_task_set(ch, t_idx):
                continue

            # Load TIFF
            print(f"[CP3 Runner] Loading TIFF: {tiff_file.name}", flush=True)
            vol = imread(str(tiff_file))

            # Ensure ZYX shape
            if vol.ndim == 2:
                vol = vol[None, ...]
            elif vol.ndim != 3:
                print(f"[CP3 Runner] WARN: Unexpected shape {vol.shape}, attempting to reshape", flush=True)
                if vol.ndim >= 4:
                    # Try to squeeze out singleton dimensions
                    vol = np.squeeze(vol)
                    if vol.ndim != 3:
                        print(f"[CP3 Runner] ERROR: Cannot handle shape {vol.shape}", flush=True)
                        continue

            # Convert to float32
            vol = vol.astype(np.float32)

            yield (t_idx, vol)

    def _iter_timepoints_tiff_dir_paths(
        path: str, ch: int, tp_range: tuple[int, int] | None
    ) -> Iterator[tuple[int, Path]]:
        """Yield (timepoint, tiff_path) without loading pixels.

        This allows worker threads to load TIFFs in parallel, improving GPU feed rate.
        """
        dir_path = Path(path)
        if not dir_path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        print(f"[CP3 Runner] Reading TIFF file list from directory: {path}", flush=True)
        # Mirror the permissive-fallback logic from _iter_timepoints_tiff_dir so
        # single-channel OME-TIFFs without `_C<ch>_` in their names are still
        # discoverable by worker threads.
        pattern = f"*_C{ch}_T*.tif"
        tiff_files = _list_tiff_files(dir_path, f"*_C{ch}_T*")
        if not tiff_files:
            fallback = "*_T*.tif"
            tiff_files = _list_tiff_files(dir_path, "*_T*")
            if tiff_files:
                print(
                    f"[CP3 Runner] Strict glob {pattern!r} matched 0 files; "
                    f"falling back to {fallback!r} ({len(tiff_files)} matches)",
                    flush=True,
                )
            else:
                print(f"[CP3 Runner] No TIFF files found matching pattern: {pattern}", flush=True)
                return

        print(f"[CP3 Runner] Found {len(tiff_files)} TIFF files for channel {ch}", flush=True)
        for t_idx, tiff_file in _files_by_timepoint(tiff_files):
            if tp_range is not None and (t_idx < tp_range[0] or t_idx > tp_range[1]):
                continue
            if not _matches_shard(t_idx):
                continue
            if not _in_task_set(ch, t_idx):
                continue
            yield (t_idx, tiff_file)

    def _iter_timepoints_single_file(path: str, ch: int, tp_range: tuple[int, int] | None, scene_index: int | None):
        """Yield per-timepoint volumes using BioIO Dask to avoid loading full timelapse.

        Returns (1-based timepoint index, ZYX float32 numpy array) lazily per timepoint.
        """
        nd2_reader = _open_nd2_reader(path)
        if nd2_reader is not None:
            # ND2 needs no bioio at all here, so this runs before the BioImage
            # availability check below.
            print(f"[CP3 Runner] Opening with RemoteND2Reader: {path}", flush=True)
            with nd2_reader as reader:
                yield from _iter_nd2_timepoints(
                    reader, ch, tp_range, scene_index, _matches_shard, _in_task_set, _log_mem
                )
            return

        if BioImage is None:
            raise RuntimeError("bioio not installed in CP3 env; required for CZI/OME-TIFF")
        print(f"[CP3 Runner] Opening with BioImage: {path}", flush=True)
        bio = BioImage(path)
        # Optional scene selection (0-based)
        if scene_index is not None:
            # A --scene was explicitly requested; fail fast if it can't be honored.
            _set_scene_or_raise(bio, scene_index)
            print(
                f"[CP3 Runner] set scene index={scene_index} current={getattr(bio, 'current_scene', None)}",
                flush=True,
            )
        try:
            print(
                f"[CP3 Runner] dims.order={getattr(bio.dims, 'order', 'unknown')} shape={getattr(bio, 'shape', 'unknown')}",
                flush=True,
            )
        except Exception:
            pass
        # Print channel names and physical pixel sizes when available
        try:
            ch_names = getattr(bio, "channel_names", None)
            if ch_names is not None:
                print(f"[CP3 Runner] channel_names={list(ch_names)}", flush=True)
        except Exception as e:
            print(f"[CP3 Runner] channel_names not available: {e}", flush=True)
        try:
            pps = getattr(bio, "physical_pixel_sizes", None)
            if pps is not None:
                print(
                    f"[CP3 Runner] voxel size (Z,Y,X)=({getattr(pps, 'Z', None)},{getattr(pps, 'Y', None)},{getattr(pps, 'X', None)})",
                    flush=True,
                )
        except Exception:
            pass
        # Read metadata only to get counts; does not load pixel data
        try:
            da_meta = getattr(bio, "xarray_dask_data", None)
            if da_meta is None:
                da_meta = bio.data  # fallback
            print(
                f"[CP3 Runner] xarray dims={getattr(da_meta, 'dims', 'unknown')} sizes={getattr(da_meta, 'sizes', {})}",
                flush=True,
            )
            T = int(da_meta.sizes["T"]) if hasattr(da_meta, "sizes") and "T" in da_meta.sizes else 1
            C = int(da_meta.sizes["C"]) if hasattr(da_meta, "sizes") and "C" in da_meta.sizes else 1
            try:
                if hasattr(da_meta, "coords") and "C" in da_meta.coords:
                    ch_vals = list(da_meta.coords["C"].values)
                    print(f"[CP3 Runner] channel coords C={ch_vals}", flush=True)
            except Exception as e:
                print(f"[CP3 Runner] could not read channel coords: {e}", flush=True)
        except Exception:
            # Fallback if .data unavailable; assume at least one frame/channel
            T, C = 1, 1
        # Silently remapping an invalid channel to C0 would denoise the wrong
        # channel; surface the mismatch instead.
        _validate_denoise_channel(ch, C)
        # Determine zero-based iteration window from 1-based tp_range
        if tp_range is not None:
            s1, e1 = tp_range
            s0 = max(0, int(s1) - 1)
            e0 = min(T - 1, int(e1) - 1)
        else:
            s0, e0 = 0, T - 1
        print(
            f"[CP3 Runner] Single-file iteration window: T={T}, tp_range={tp_range}, "
            f"s0={s0}, e0={e0}, count={e0 - s0 + 1}, ch={ch}",
            flush=True,
        )
        for t in range(s0, e0 + 1):
            t_idx_1 = t + 1
            if not _matches_shard(t_idx_1):
                continue
            if not _in_task_set(ch, t_idx_1):
                continue
            # Dask-delayed 4D array in CZYX order for this timepoint only
            print(f"[CP3 Runner] get_image_dask_data('CZYX', T={t})", flush=True)
            lazy_czyx = bio.get_image_dask_data("CZYX", T=t)
            try:
                print(
                    f"[CP3 Runner] lazy_czyx: type={type(lazy_czyx)} shape={getattr(lazy_czyx, 'shape', None)} chunks={getattr(lazy_czyx, 'chunks', None)}",
                    flush=True,
                )
            except Exception:
                pass
            # Select the requested channel lazily. ``ch`` was already validated
            # against the channel count above, so do not silently fall back to C0
            # (that would denoise the wrong channel).
            lazy_zyx = lazy_czyx[ch]
            try:
                print(
                    f"[CP3 Runner] lazy_zyx before compute: shape={getattr(lazy_zyx, 'shape', None)} chunks={getattr(lazy_zyx, 'chunks', None)}",
                    flush=True,
                )
            except Exception:
                pass
            _log_mem(f"before compute T={t_idx_1} C={ch}")
            vol_np = lazy_zyx.compute()  # compute single TP+channel
            print(
                f"[CP3 Runner] computed: type={type(vol_np)} shape={getattr(vol_np, 'shape', None)} dtype={getattr(vol_np, 'dtype', None)} nbytes={getattr(vol_np, 'nbytes', None)}",
                flush=True,
            )
            vol = np.asarray(vol_np, dtype=np.float32, order="C")
            del vol_np, lazy_zyx, lazy_czyx
            gc.collect()
            _log_mem(f"after compute T={t_idx_1} C={ch}")
            yield (t_idx_1), vol

    def _apply_timepoint_range(tp_idx, tp_range):
        if tp_range is None:
            return True
        s, e = tp_range
        return (tp_idx >= s) and (tp_idx <= e)

    # ==== BFS_v1-style utility functions (volume-wise) ====
    def rescale_input_dynamic(image: np.ndarray, p_low: float, p_high: float) -> tuple[np.ndarray, float]:
        """Rescale image to [0, 1] using percentile-based normalization.

        Each timepoint is independently rescaled based on its own percentiles.
        """
        low_val = float(xp_percentile(image, p_low))
        high_val = float(xp_percentile(image, p_high))

        if high_val <= low_val:
            scale = 1.0
            image_rescaled = np.zeros_like(image, dtype=np.float32)
        else:
            scale = 1.0 / (high_val - low_val)
            image_rescaled = (image.astype(np.float32) - low_val) * scale

        image_rescaled = xp_clip(image_rescaled, 0.0, 1.0)
        return image_rescaled, scale

    def rescale_input_constant(image: np.ndarray, raw_max: float) -> tuple[np.ndarray, float]:
        """Rescale image to [0, 1] using fixed raw_max value.

        All timepoints use the same raw_max for consistent scaling across timelapse.
        Formula: image_scaled = image / raw_max, clipped to [0, 1]
        """
        if raw_max <= 0:
            raw_max = 1.0
        scale = 1.0 / raw_max
        image_rescaled = image.astype(np.float32) * scale
        image_rescaled = xp_clip(image_rescaled, 0.0, 1.0)
        return image_rescaled, scale

    def convert_float_to_uint16(
        img: np.ndarray, out_min: float | None = None, out_max: float | None = None
    ) -> np.ndarray:
        """Convert denoised float output to uint16.

        For constant mode (out_min/out_max specified as FLOAT thresholds):
        - out_min and out_max are in FLOAT space (e.g., 0.02 to 0.15)
        - These same thresholds apply to ALL timepoints for consistency
        - Values < out_min (float) are clipped to 0
        - Values in [out_min, out_max] are stretched to [0, 65535]
        - Values > out_max are clipped to 65535

        For dynamic mode (out_min/out_max=None):
        - Uses image min/max to stretch to full [0, 65535] range
        """
        if img.dtype == np.uint16:
            return img

        # Log raw denoised output range
        raw_min, raw_max = float(img.min()), float(img.max())
        print(f"[CP3 Runner] convert_float_to_uint16: denoised float range=[{raw_min:.4f}, {raw_max:.4f}]", flush=True)

        if out_min is not None and out_max is not None:
            # Constant mode: apply FLOAT thresholds directly for consistent scaling
            print(
                f"[CP3 Runner] convert_float_to_uint16: float thresholds out_min={out_min:.4f}, out_max={out_max:.4f}",
                flush=True,
            )

            # Work directly with float values
            img_float = img.astype(np.float32)

            # Count pixels in each region (in float space)
            below_min = np.sum(img_float < out_min)
            in_range = np.sum((img_float >= out_min) & (img_float <= out_max))
            above_max = np.sum(img_float > out_max)
            total = img_float.size
            print(
                f"[CP3 Runner] convert_float_to_uint16: {below_min} ({below_min / total * 100:.1f}%) below out_min, "
                f"{in_range} ({in_range / total * 100:.1f}%) in range, "
                f"{above_max} ({above_max / total * 100:.1f}%) above out_max",
                flush=True,
            )

            # Create output array
            out = np.zeros_like(img_float, dtype=np.float32)

            # Values below out_min -> 0 (already zeros)

            # Values in [out_min, out_max] -> stretch to [0, 65535]
            mask_in_range = (img_float >= out_min) & (img_float <= out_max)
            if out_max > out_min:
                out[mask_in_range] = (img_float[mask_in_range] - out_min) / (out_max - out_min) * 65535.0

            # Values above out_max -> 65535
            out[img_float > out_max] = 65535.0

            print(
                f"[CP3 Runner] convert_float_to_uint16: output uint16 range=[{out.min():.1f}, {out.max():.1f}]",
                flush=True,
            )

            return out.astype(np.uint16)
        else:
            # Dynamic mode: stretch image range to fill [0, 65535]
            minimum_val = float(img.min()) if img.size else 0.0
            maximum_val = float(img.max()) if img.size else 1.0

            if maximum_val <= minimum_val:
                return np.zeros_like(img, dtype=np.uint16)

            scale = 65535.0 / (maximum_val - minimum_val)
            out = (img - minimum_val) * scale
            out = xp_clip(out, 0.0, 65535.0)
            return out.astype(np.uint16)

    # Denoiser
    import torch

    # Parse device list (e.g. "0,1" or "0" or None)
    device_ids: list[int] = []
    if args.device is not None and args.gpu and torch.cuda.is_available():
        n_available = torch.cuda.device_count()
        for d in args.device.split(","):
            d = d.strip()
            if d:
                dev_id = int(d)
                if dev_id < n_available:
                    device_ids.append(dev_id)
                else:
                    print(
                        f"[CP3 Runner] WARNING: GPU {dev_id} not available ({n_available} devices). Skipping.",
                        flush=True,
                    )
        if not device_ids:
            device_ids = [0]  # Fallback to default GPU

    if args.gpu and torch.cuda.is_available():
        print(f"[CP3 Runner] PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
        print(f"[CP3 Runner] PyTorch CUDA available: {torch.cuda.device_count()} device(s)", flush=True)
        for i in range(torch.cuda.device_count()):
            cap = torch.cuda.get_device_capability(i)
            print(f"[CP3 Runner]   GPU {i}: {torch.cuda.get_device_name(i)} (SM {cap[0]}.{cap[1]})", flush=True)

        # CUDA was already primed early (before bioio/cellpose imports) to
        # work around the Blackwell + torch 2.12 cuBLASLt ordering bug.

    # Load gpu_slots model instances per GPU device for concurrent inference.
    # More slots = more concurrent model.eval() calls per GPU.
    slots_per_device = max(1, args.gpu_slots)
    gpu_models: list[tuple[int, Any]] = []
    if device_ids:
        total_models = len(device_ids) * slots_per_device
        print(
            f"[CP3 Runner] Loading {slots_per_device} model(s) on {len(device_ids)} GPU(s): "
            f"{device_ids} ({total_models} total slots)",
            flush=True,
        )
        for dev_id in device_ids:
            torch.cuda.set_device(dev_id)
            explicit_device = torch.device(f"cuda:{dev_id}")
            for slot in range(slots_per_device):
                print(f"[CP3 Runner] Initializing DenoiseModel on GPU {dev_id} slot {slot}...", flush=True)
                model = None
                for _attempt in range(3):
                    try:
                        model = cp_denoise.DenoiseModel(gpu=True, model_type=args.denoise_model, nchan=1, chan2=False)
                        break
                    except PermissionError:
                        if _attempt < 2:
                            print(
                                f"[CP3 Runner] Model file locked, retrying in 10s (attempt {_attempt + 1}/3)...",
                                flush=True,
                            )
                            time.sleep(10)
                        else:
                            raise
                # CRITICAL: Explicitly pin model to this GPU device.
                # Cellpose stores self.device = torch.device('cuda') (no index),
                # which is ambiguous and defaults to GPU 0 in worker threads.
                assert model is not None, "Model failed to load after 3 attempts"
                model.device = explicit_device
                if hasattr(model, "net") and model.net is not None:
                    model.net = model.net.to(explicit_device)
                    _apply_inference_optimizations(
                        model,
                        args.compile_model,
                        dev_id,
                        slot,
                        use_tensorrt=args.use_tensorrt,
                        trt_cache_dir=args.trt_cache_dir,
                        model_name=args.denoise_model,
                        use_bfloat16=args.use_bfloat16,
                        trt_batch_size=args.trt_batch_size,
                        trt_bsize=args.trt_bsize,
                    )
                gpu_models.append((dev_id, model))
            print(
                f"[CP3 Runner] {slots_per_device} {args.denoise_model} model(s) loaded on GPU {dev_id} (device={explicit_device})",
                flush=True,
            )
    else:
        # No specific device requested — load slots_per_device models on default GPU
        print(
            f"[CP3 Runner] Initializing {slots_per_device} DenoiseModel(s) with gpu={args.gpu}",
            flush=True,
        )
        for _slot in range(slots_per_device):
            model = None
            for _attempt in range(3):
                try:
                    model = cp_denoise.DenoiseModel(gpu=args.gpu, model_type=args.denoise_model, nchan=1, chan2=False)
                    break
                except PermissionError:
                    if _attempt < 2:
                        print(
                            f"[CP3 Runner] Model file locked, retrying in 10s (attempt {_attempt + 1}/3)...",
                            flush=True,
                        )
                        time.sleep(10)
                    else:
                        raise
            assert model is not None, "Model failed to load after 3 attempts"
            _apply_inference_optimizations(
                model,
                args.compile_model,
                -1,
                _slot,
                use_tensorrt=args.use_tensorrt,
                trt_cache_dir=args.trt_cache_dir,
                model_name=args.denoise_model,
                use_bfloat16=args.use_bfloat16,
                trt_batch_size=args.trt_batch_size,
                trt_bsize=args.trt_bsize,
            )
            gpu_models.append((-1, model))
        print(
            f"[CP3 Runner] {slots_per_device} {args.denoise_model} model(s) initialized on default GPU",
            flush=True,
        )

    if args.profile_tasks:  # pragma: no cover - CLI wiring; run_profile is unit-tested
        import json as _json

        profiler = ThreadedDenoiser(gpu_models=gpu_models, max_workers=1, use_gpu=args.gpu)
        profiler.selfcal_headroom = float(args.selfcal_headroom)
        profiler.selfcal_black_point_frac = float(args.selfcal_black_point_frac)
        profiler.selfcal_bright_k = float(args.selfcal_bright_k)
        profiler.selfcal_area_max = int(args.selfcal_area_max)
        profiler.selfcal_black_k = float(args.selfcal_black_k)
        try:
            tasks = _json.loads(Path(args.profile_tasks).read_text(encoding="utf-8"))
            results = run_profile(profiler, tasks, eval_mode=args.eval_mode, anchor_pct=args.profile_anchor_pct)
        finally:
            profiler.shutdown()
        Path(args.profile_out).write_text(_json.dumps({"results": results}), encoding="utf-8")
        print(f"[CP3 Runner] Profile of {len(results)} volume(s) written to {args.profile_out}", flush=True)
        _fast_exit(0)  # as every other success path: skip the CUDA teardown that can stall for minutes

    # Load scene entries (manifest or single --raw/--out)
    scene_entries = load_scene_entries(args)

    try:
        print(
            f"[CP3 Runner] Mode: {args.mode}  Channels: {channels}  TP range: {tp_range}  Scenes: {len(scene_entries)}",
            flush=True,
        )
        if tp_stride > 1:
            print(f"[CP3 Runner] Timepoint shard: stride={tp_stride}, offset={tp_offset}", flush=True)
        if args.mode == "constant":
            print(
                "[CP3 Runner] Constant mode: using per-channel raw_max/out_min/out_max from params; "
                "internal eval normalization disabled",
                flush=True,
            )
        print(
            f"[CP3 Runner] Threaded mode: {args.threaded}  Max workers: {args.max_workers}  "
            f"File workers: {args.file_workers}  Compression: {compression}",
            flush=True,
        )

        # Determine input type from first scene entry (used by both branches)
        _first_raw = Path(scene_entries[0][0])
        is_tiff_dir = _first_raw.exists() and _first_raw.is_dir()

        # ============================================================
        # THREADED MODE: Use ThreadedDenoiser for parallel processing
        # ============================================================
        if args.threaded:
            print("[CP3 Runner] Using THREADED mode with shared model(s)", flush=True)

            # Resolve the target in-flight depth (= prefetch buffer + GPU slots).
            # Each in-flight task holds a full Z-stack in RAM, so this trades
            # host RAM for keeping the GPU fed. Deeper default than before
            # (slots + 4) so a pre-decoded volume is always queued when a slot
            # frees — the GPU never waits on the next timepoint's imread/rescale.
            # CLI main() is not unit-tested; the logic lives in
            # _resolve_target_inflight (covered by unit tests).
            target_inflight = _resolve_target_inflight(  # pragma: no cover
                len(gpu_models), args.max_workers, args.max_inflight
            )

            # Initialize ThreadedDenoiser ONCE (reused across all scenes).
            # The pool is sized to hold `target_inflight` tasks so the extra
            # threads beyond the GPU slots act as a prefetch buffer.
            denoiser = ThreadedDenoiser(
                gpu_models=gpu_models,
                max_workers=args.max_workers,
                use_gpu=args.gpu,
                file_workers=args.file_workers,
                save_queue_depth=(args.save_queue_depth if args.save_queue_depth > 0 else None),
                compression=compression,
                use_bfloat16=args.use_bfloat16,
                max_inflight=target_inflight,  # pragma: no cover
                # The tiler's batch must fit the TRT engine's dynamic profile
                # [1, trt_batch_size]; a larger batch would be rejected by the
                # engine at execute time. On the eager path it is just a batch.
                gpu_tiler_batch=(args.trt_batch_size if args.gpu_tiler else 0),
                gpu_tiler_plane_chunk=args.gpu_tiler_plane_chunk,
                # The tiler's tiles feed the TRT engine, which was built for trt_bsize.
                gpu_tiler_bsize=args.trt_bsize,
            )
            denoiser.selfcal_headroom = float(args.selfcal_headroom)  # pragma: no cover
            denoiser.selfcal_black_point_frac = float(args.selfcal_black_point_frac)  # pragma: no cover
            denoiser.selfcal_bright_k = float(args.selfcal_bright_k)  # pragma: no cover
            denoiser.selfcal_area_max = int(args.selfcal_area_max)  # pragma: no cover
            denoiser.selfcal_black_k = float(args.selfcal_black_k)  # pragma: no cover
            denoiser.selfcal_reference_tp = args.selfcal_reference_tp  # pragma: no cover
            denoiser.selfcal_inference = {  # pragma: no cover
                "denoise_model": str(args.denoise_model),
                "eval_mode": str(args.eval_mode),
                "norm": str(args.norm),
                "p_low": float(args.p_low),
                "p_high": float(args.p_high),
            }
            # Validated to a list of finite non-negative floats in the selfcal validation block above;
            # for non-selfcal modes it is the raw string (unused), so parse defensively.
            denoiser.selfcal_black_k_sweep = (  # pragma: no cover
                list(args.selfcal_black_k_sweep)
                if isinstance(args.selfcal_black_k_sweep, list)
                else [float(x) for x in str(args.selfcal_black_k_sweep).split(",") if str(x).strip()]
            )
            denoiser.dynamic_baseline = args.dynamic_baseline  # pragma: no cover
            denoiser.dynamic_max_adjust = float(args.dynamic_max_adjust)  # pragma: no cover
            denoiser.dynamic_smoothing = float(args.dynamic_smoothing)  # pragma: no cover
            denoiser.profile_anchor_pct = float(args.profile_anchor_pct)  # pragma: no cover
            denoiser.stream_mode = args.stream  # pragma: no cover
            denoiser.host_ram_budget = int(max(0.0, args.host_ram_budget_gb) * 1e9)  # pragma: no cover
            denoiser.spill_dir = args.spill_dir or None  # pragma: no cover
            denoiser.stream_slab_planes = max(0, int(args.stream_slab_planes))  # pragma: no cover

            try:
                # Match the semaphore to the actual pool size so every worker
                # thread can be in flight (loading or evaluating) at once.
                max_inflight = denoiser.max_workers  # pragma: no cover
                inflight_sem = Semaphore(max_inflight)  # pragma: no cover

                print(
                    f"[CP3 Runner] Using parallel GPU inference: {denoiser.num_gpus} slot(s), "
                    f"{denoiser.max_workers} worker threads, max {max_inflight} in-flight",
                    flush=True,
                )

                # ── FLAT TASK QUEUE: submit tasks from ALL scenes at once ──
                # This keeps the GPU continuously fed with no idle gaps between
                # scenes, matching timelapse throughput.  Per-scene stats are
                # aggregated after all tasks complete.
                all_futures: list[tuple] = []  # (future, scene_key)
                scene_out_dirs: dict[str, Path] = {}  # scene_key -> out_root
                total_tasks = 0

                for scene_raw, scene_out_str, scene_idx_entry in scene_entries:
                    out_root = Path(scene_out_str)
                    out_root.mkdir(parents=True, exist_ok=True)
                    scene_key = scene_out_str  # unique per scene

                    scene_out_dirs[scene_key] = out_root
                    input_path = Path(scene_raw)
                    _is_tiff_dir = input_path.exists() and input_path.is_dir()

                    print(f"[CP3 Runner] Queuing: {scene_raw}", flush=True)

                    for ch in channels:
                        raw_stem = Path(scene_raw).name if _is_tiff_dir else Path(scene_raw).stem

                        if scene_idx_entry is not None:
                            scene_idx = scene_idx_entry
                        elif args.scene is not None:
                            scene_idx = args.scene
                        elif "_S" in raw_stem:
                            _sm = re.search(r"_S(\d+)$", raw_stem)
                            scene_idx = int(_sm.group(1)) if _sm else None
                        else:
                            scene_idx = None

                        ch_raw_max, ch_out_min, ch_out_max = get_channel_params(ch)
                        ch_mult, ch_out_min_pct, ch_out_max_pct = get_channel_dynamic_params(ch)

                        if _is_tiff_dir:
                            iter_timepoints = partial(_iter_timepoints_tiff_dir_paths, scene_raw, ch)
                        else:
                            iter_timepoints = partial(
                                _iter_timepoints_single_file, scene_raw, ch, scene_index=scene_idx
                            )
                        tp_iter = _reference_first(iter_timepoints, tp_range, denoiser.selfcal_reference_tp)

                        for t_idx, vol_or_path in tp_iter:
                            if scene_idx is not None and not re.search(r"_S\d+$", raw_stem):
                                scene_suffix = f"_S{scene_idx}"
                            else:
                                scene_suffix = ""
                            base_filename = f"{raw_stem}{scene_suffix}_C{ch}_T{t_idx:04d}"

                            task = DenoiseTask(
                                t_idx=t_idx,
                                channel=ch,
                                vol=None if _is_tiff_dir else vol_or_path,
                                output_path=out_root / f"{base_filename}.tif",
                                raw_output_path=(out_root / f"{base_filename}_raw.tif" if args.save_raw else None),
                                rescale_params={
                                    "raw_max": ch_raw_max,
                                    "out_min": ch_out_min,
                                    "out_max": ch_out_max,
                                    "raw_max_mult": ch_mult,
                                    "out_min_pct": ch_out_min_pct,
                                    "out_max_pct": ch_out_max_pct,
                                },
                                input_path=vol_or_path if _is_tiff_dir else None,
                                scene_key=scene_key,
                            )

                            if denoiser._uses_reference(args.mode):
                                denoiser.register_selfcal_timepoint(scene_key, ch, t_idx)
                            inflight_sem.acquire()
                            fut = denoiser.load_pool.submit(
                                denoiser.process_task_with_semaphore,
                                task,
                                args.mode,
                                args.eval_mode,
                                args.p_low,
                                args.p_high,
                                inflight_sem,
                            )
                            all_futures.append((fut, scene_key, ch, t_idx))
                            total_tasks += 1

                n_scenes = len(scene_entries)
                denoiser._total = total_tasks
                print(
                    f"[CP3 Runner] Submitted {total_tasks} tasks across {n_scenes} scene(s) into flat queue",
                    flush=True,
                )

                # Hard fail when discovery surfaces zero work — historically the
                # runner exited 0 here, masking glob mismatches as "successful"
                # runs (issue #7: `Completed 0/0 tasks across 1 scene(s)` with
                # no output). The caller can then mistakenly proceed to
                # downstream stages on an empty output folder.
                if total_tasks == 0:
                    print(
                        "[CP3 Runner] ERROR: no input files were discovered. "
                        "Check that the input directory contains TIFFs whose names "
                        "match `*_C<ch>_T*.tif` (canonical layout) or `*_T*.tif` "
                        "(single-channel OME-TIFF fallback). Exiting non-zero.",
                        flush=True,
                    )
                    sys.exit(2)

                # Wait for ALL tasks across ALL scenes
                processed = 0
                failed_tasks: list[tuple[int, int, str]] = []
                for fut, _sk, _fch, _ftp in all_futures:
                    try:
                        result = fut.result()
                        processed += result
                        if result == 0:
                            failed_tasks.append((_fch, _ftp, "task returned 0 (denoise error)"))
                    except Exception as e:
                        failed_tasks.append((_fch, _ftp, f"{type(e).__name__}: {e}"))
                        print(f"[CP3 Runner] Task failed (ch={_fch}, T={_ftp}): {e}", flush=True)

                print(
                    f"[CP3 Runner] Completed {processed}/{total_tasks} tasks across {n_scenes} scene(s)",
                    flush=True,
                )
                if failed_tasks:
                    preview = ", ".join(f"(ch={c}, T={t}, {msg[:60]})" for c, t, msg in failed_tasks[:10])
                    suffix = "" if len(failed_tasks) <= 10 else f" (+{len(failed_tasks) - 10} more)"
                    print(
                        f"[CP3 Runner] Failed tasks: {len(failed_tasks)} -- {preview}{suffix}",
                        flush=True,
                    )

                # Save per-scene float statistics (stats collected during inference)
                import json

                channel_float_stats = denoiser.get_float_stats()
                if channel_float_stats:
                    for ch_id, ch_stats in channel_float_stats.items():
                        print(
                            f"[CP3 Runner] Ch{ch_id} float stats: "
                            f"min={ch_stats['min']:.4f}, max={ch_stats['max']:.4f}, "
                            f"p99={ch_stats['p99']:.4f}, p99.9={ch_stats['p99.9']:.4f}, "
                            f"mode={ch_stats['mode']:.4f}, samples_used={ch_stats.get('samples_used', 0)}",
                            flush=True,
                        )
                    # With flat queue, stats are mixed across scenes.
                    # Save the combined stats to each scene's output dir.
                    for _scene_key, out_root in scene_out_dirs.items():
                        for ch_id, ch_stats in channel_float_stats.items():
                            ch_file = out_root / f"float_stats_ch{ch_id}.json"
                            with open(ch_file, "w") as f:
                                json.dump({ch_id: ch_stats}, f, indent=2)
                        stats_file = out_root / "float_stats.json"
                        with open(stats_file, "w") as f:
                            json.dump(channel_float_stats, f, indent=2)
                    print(
                        f"[CP3 Runner] Saved float statistics to {n_scenes} scene(s)",
                        flush=True,
                    )

            finally:
                try:
                    denoiser.shutdown()
                except Exception as e:
                    print(f"[CP3 Runner] Error during shutdown: {e}", flush=True)

        # ============================================================
        # SEQUENTIAL MODE: Original processing (fallback)
        # ============================================================
        else:
            print("[CP3 Runner] Using SEQUENTIAL mode", flush=True)
            # Use first model for sequential mode (single GPU)
            _, model = gpu_models[0]

            # Sequential mode uses first scene entry for paths
            _seq_raw, _seq_out, _seq_scene = scene_entries[0]
            out_root = Path(_seq_out)
            out_root.mkdir(parents=True, exist_ok=True)

            processed = 0
            # Collect float statistics per channel for analysis
            channel_float_stats = {}

            # Initialize pipelined saver for async I/O (keeps GPU busy while saving)
            saver = (
                PipelinedSaver(max_pending=max(8, args.file_workers * 4), max_workers=args.file_workers)
                if args.pipeline
                else None
            )
            if saver:
                print("[CP3 Runner] Pipelined async I/O enabled - GPU will stay busy during file saves", flush=True)

            # selfcal: freeze the recast (raw_max + endpoints) per channel from the first timepoint so
            # a position's contrast is held constant across timepoints (this sequential fallback owns a
            # single scene). Mirrors the threaded path's per-scene _selfcal_cache.
            _seq_selfcal_recast: dict[int, dict[str, Any]] = {}

            for ch in channels:
                # Extract base stem ONCE per channel (before timepoint loop)
                # For TIFF directories, use directory name as stem
                # For single files, use file stem
                if is_tiff_dir:
                    raw_stem = Path(args.raw).name  # directory name
                else:
                    raw_stem = Path(args.raw).stem  # file stem

                # Determine scene index for filename suffix
                # Note: Scene subfolder creation is handled by parent (denoise.py)
                if args.scene is not None:
                    scene_idx = args.scene
                elif "_S" in raw_stem:
                    scene_match = re.search(r"_S(\d+)$", raw_stem)
                    scene_idx = int(scene_match.group(1)) if scene_match else None
                else:
                    scene_idx = None

                print(f"[CP3 Runner] Channel {ch}: raw_stem={raw_stem}, scene_idx={scene_idx}", flush=True)

                # Initialize float stats collection for this channel.
                # Each timepoint is subsampled at intake (see
                # _accumulate_for_stats) so percentiles/histogram stay accurate
                # without parking full-resolution volumes in host RAM.
                ch_float_flats: list[np.ndarray] = []
                ch_float_bytes = 0
                ch_float_seen = 0
                ch_float_mins: list[float] = []
                ch_float_maxs: list[float] = []
                ch_float_tile_lows: list[float] = []  # pragma: no cover
                ch_float_tile_highs: list[float] = []  # pragma: no cover
                # Pre-denoise INPUT distribution (attenuation-corrected raw), for raw_max guidance.
                ch_input_flats: list[np.ndarray] = []
                ch_input_bytes = 0
                ch_input_seen = 0
                ch_input_mins: list[float] = []
                ch_input_maxs: list[float] = []
                ch_input_tile_lows: list[float] = []  # pragma: no cover
                ch_input_tile_highs: list[float] = []  # pragma: no cover
                # Per-slice p99 accumulated at capture time (cannot be recovered from the
                # subsampled flats); median across all z is the debris-robust raw_max base.
                ch_input_slice_p99: list[float] = []

                # Choose appropriate iterator based on input type
                if is_tiff_dir:
                    timepoint_iterator = _iter_timepoints_tiff_dir(args.raw, ch, tp_range)
                else:
                    timepoint_iterator = _iter_timepoints_single_file(args.raw, ch, tp_range, args.scene)

                for t_idx, vol in timepoint_iterator:
                    z, y, x = vol.shape
                    print(
                        f"[CP3 Runner] T={t_idx} C={ch} shape={vol.shape} min={vol.min():.1f} max={vol.max():.1f}",
                        flush=True,
                    )
                    _log_mem(f"after load T={t_idx} C={ch}")

                    # Capture the INPUT distribution (pre-rescale) for raw_max guidance.
                    ch_input_mins.append(float(vol.min()))
                    ch_input_maxs.append(float(vol.max()))
                    _t_low, _t_high = _tile_norm_levels(vol)  # pragma: no cover
                    ch_input_tile_lows.append(_t_low)  # pragma: no cover
                    ch_input_tile_highs.append(_t_high)  # pragma: no cover
                    if vol.ndim == 3:
                        ch_input_slice_p99.extend(np.percentile(vol, 99, axis=(1, 2)).tolist())
                    ch_input_bytes, ch_input_seen = _accumulate_for_stats(
                        ch_input_flats, ch_input_bytes, vol, ch_input_seen
                    )

                    # Generate output filename (per timepoint)
                    scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
                    base_filename = f"{raw_stem}{scene_suffix if args.scene is not None else ''}_C{ch}_T{t_idx:04d}"

                    if args.save_raw:
                        raw_filename = f"{base_filename}_raw.tif"
                        raw_out = out_root / raw_filename
                        if saver:
                            saver.save_async(str(raw_out), vol.astype(np.uint16), compression=compression)
                            print(f"[CP3 Runner] queued raw save -> {raw_out}", flush=True)
                        else:
                            _write_zyx(str(raw_out), vol.astype(np.uint16), compression)
                            print(f"[CP3 Runner] saved raw -> {raw_out}", flush=True)

                    # Get per-channel rescaling parameters
                    ch_raw_max, ch_out_min, ch_out_max = get_channel_params(ch)
                    ch_mult, ch_out_min_pct, ch_out_max_pct = get_channel_dynamic_params(ch)

                    # Whole-volume rescale to [0, 1] float32 (BFS_v1 style)
                    if args.mode in ("dynamic", "selfcal"):
                        # Dynamic/selfcal (per-stack self-calibrating): raw_max = mult x
                        # median-per-slice-p99 of THIS volume (debris-robust), rescaled constant-style.
                        # out_min/out_max are set from the denoised float below — same math as the
                        # constant recast.
                        msp99 = _median_per_slice_p99(vol)
                        dyn_raw_max = ch_mult * msp99
                        if args.mode == "selfcal":  # freeze raw_max per channel across timepoints
                            dyn_raw_max = _seq_selfcal_recast.setdefault(ch, {}).setdefault("raw_max", dyn_raw_max)
                        rescaled_f32, scale = rescale_input_constant(vol, dyn_raw_max)
                        print(
                            f"[CP3 Runner] {args.mode} rescale scale={scale:.6f} mult={ch_mult} "
                            f"median_slice_p99={msp99:.1f} raw_max={dyn_raw_max:.1f}",
                            flush=True,
                        )
                        # out_min/out_max are computed after denoise from the output distribution.
                        use_out_min, use_out_max = None, None
                    else:
                        # Constant: fixed raw_max scaling to [0, 1]. No black-offset
                        # subtraction — offset correction belongs solely to the
                        # black-reference step; denoise consumes that step's output.
                        rescaled_f32, scale = rescale_input_constant(vol, float(ch_raw_max))
                        print(
                            f"[CP3 Runner] constant rescale scale={scale:.6f} raw_max={ch_raw_max} out_min={ch_out_min} out_max={ch_out_max}",
                            flush=True,
                        )
                        # For constant mode, use explicit out_min/out_max
                        use_out_min, use_out_max = ch_out_min, ch_out_max

                    _log_mem(f"after rescale T={t_idx} C={ch}")

                    if args.eval_mode == "3d":
                        # One eval per 3D stack - input is already [0, 1] float32
                        # Cellpose denoise expects float32 input in [0, 1] range
                        # Use lowhigh to tell Cellpose the intensity range for internal normalization
                        if args.mode in ("constant", "dynamic", "selfcal"):
                            # All feed pre-normalized [0,1] input (dynamic/selfcal = per-stack
                            # constant-style rescale), so skip Cellpose's internal normalization.
                            local_norm = {"normalize": False}
                            print(
                                f"[CP3 Runner] eval 3D: pre-normalized {args.mode} mode (normalize=False)", flush=True
                            )
                        else:
                            local_p1 = float(np.percentile(rescaled_f32, 1))
                            local_p99 = float(np.percentile(rescaled_f32, 99))
                            local_norm = {"normalize": True, "norm3D": True, "lowhigh": [local_p1, local_p99]}
                            print(f"[CP3 Runner] eval 3D: lowhigh=[{local_p1:.4f},{local_p99:.4f}]", flush=True)
                        try:
                            out = model.eval(
                                x=rescaled_f32,
                                channels=[0, 0],
                                channel_axis=None,
                                z_axis=0,
                                tile=False,
                                normalize=local_norm,
                            )
                        except TypeError:
                            out = model.eval(x=rescaled_f32, channels=[0, 0], tile=False, normalize=local_norm)
                        # Ensure output shape is ZYX
                        if isinstance(out, np.ndarray) and out.ndim == 4 and out.shape[-1] == 1:
                            out = out[..., 0]
                        elif isinstance(out, np.ndarray) and out.ndim > 3:
                            out = np.squeeze(out)
                        if out.shape != rescaled_f32.shape:
                            print(
                                f"[CP3 Runner] WARN: 3D output shape {out.shape} != input {rescaled_f32.shape}",
                                flush=True,
                            )
                    else:
                        # Per-slice (faster startup, lower memory)
                        out = np.zeros_like(rescaled_f32, dtype=np.float32)
                        for zi in range(z):
                            x2d = rescaled_f32[zi]  # Already [0, 1] float32
                            try:
                                sl = model.eval(
                                    x=x2d,
                                    channels=[0, 0],
                                    channel_axis=None,
                                    z_axis=None,
                                    tile=False,
                                    normalize={"normalize": False},
                                )
                            except TypeError:
                                sl = model.eval(x=x2d, channels=[0, 0], tile=False, normalize={"normalize": False})
                            if isinstance(sl, np.ndarray) and sl.ndim == 3 and sl.shape[-1] == 1:
                                sl = sl[..., 0]
                            elif isinstance(sl, np.ndarray) and sl.ndim > 2:
                                sl = np.squeeze(sl)
                            out[zi] = sl
                            if zi % max(1, z // 5) == 0:
                                _log_mem(f"denoise slice z={zi} T={t_idx} C={ch}")

                    # Collect float statistics before conversion. Append the
                    # full output (bounded by bytes cap; unbiased random
                    # sampling when over cap) so percentiles/histogram do not
                    # miss sparse high-intensity tails like mitotic nuclei.
                    ch_float_mins.append(float(out.min()))
                    ch_float_maxs.append(float(out.max()))
                    _t_low, _t_high = _tile_norm_levels(out)  # pragma: no cover
                    ch_float_tile_lows.append(_t_low)  # pragma: no cover
                    ch_float_tile_highs.append(_t_high)  # pragma: no cover
                    ch_float_bytes, ch_float_seen = _accumulate_for_stats(
                        ch_float_flats, ch_float_bytes, out, ch_float_seen
                    )

                    # Dynamic mode: derive out_min/out_max from the denoised float now (parity with
                    # the constant/batch_norm recast) — out_min = P{out_min_pct} above the modal
                    # background, out_max = P{out_max_pct} of the full output.
                    if args.mode == "dynamic":
                        bg_mode = _fine_mode_below_p90(out)
                        above = out[out > bg_mode]
                        use_out_min = float(np.percentile(above, ch_out_min_pct)) if above.size else float(bg_mode)
                        use_out_max = float(np.percentile(out, ch_out_max_pct))
                    elif args.mode == "selfcal":  # pragma: no cover - GPU path (sequential fallback)
                        # One-pass self-calibrating recast (see denoise_contrast.selfcal_recast_endpoints,
                        # inlined to keep this CP3 runner free of the bfs2/CuPy import): out_max =
                        # interphase-masked P{out_max_pct} x (1+headroom) (compact bright apoptotic/mitotic
                        # excluded); out_min = mode + selfcal_black_k * bg-noise-sigma, capped at frac x
                        # out_max. Frozen per channel (from the first timepoint) so it is held constant
                        # across this scene's timepoints — matching the threaded path.
                        _seq_cached = _seq_selfcal_recast.setdefault(ch, {})
                        if "endpoints" in _seq_cached:
                            use_out_min, use_out_max = _seq_cached["endpoints"]
                        else:
                            bg_mode = _fine_mode_below_p90(out)
                            sigma_bg = _bg_noise_sigma(out, bg_mode)
                            _, masked_p = _interphase_masked_percentile(
                                out, ch_out_max_pct, args.selfcal_bright_k, args.selfcal_area_max
                            )
                            use_out_max = masked_p * (1.0 + args.selfcal_headroom)
                            use_out_min = min(
                                float(bg_mode) + float(args.selfcal_black_k) * sigma_bg,
                                args.selfcal_black_point_frac * use_out_max,
                            )
                            _seq_cached["endpoints"] = (use_out_min, use_out_max)

                    # Convert denoised float output to uint16
                    print(f"[CP3 Runner] Denoised output range: min={out.min():.4f}, max={out.max():.4f}", flush=True)
                    print(f"[CP3 Runner] Using out_min={use_out_min}, out_max={use_out_max}", flush=True)
                    dn_out = convert_float_to_uint16(out, use_out_min, use_out_max)
                    print(f"[CP3 Runner] After conversion: min={dn_out.min()}, max={dn_out.max()}", flush=True)

                    # Generate denoised output filename
                    denoised_filename = f"{base_filename}.tif"
                    # Output directly to out_root (parent already handles scene subfolder structure)
                    out_path = out_root / denoised_filename

                    # Save denoised output (async if pipeline enabled)
                    if saver:
                        # Make a copy for async save since we'll delete dn_out
                        saver.save_async(str(out_path), dn_out.copy(), compression=compression)
                        print(f"[CP3 Runner] queued save -> {out_path}", flush=True)
                    else:
                        _write_zyx(str(out_path), dn_out, compression)
                        print(f"[CP3 Runner] saved denoised -> {out_path}", flush=True)

                    # free per-TP buffers to keep memory low
                    del vol, rescaled_f32, out, dn_out
                    gc.collect()
                    _log_mem(f"after save T={t_idx} C={ch}")
                    processed += 1

                # After processing all timepoints for this channel, compute
                # and save float stats from the accumulated full arrays.
                float_stats = _compute_float_stats_from_flats(  # pragma: no cover
                    ch_float_flats, ch, ch_float_mins, ch_float_maxs, ch_float_tile_lows, ch_float_tile_highs
                )
                if float_stats is not None:
                    in_stats = _compute_float_stats_from_flats(  # pragma: no cover
                        ch_input_flats, ch, ch_input_mins, ch_input_maxs, ch_input_tile_lows, ch_input_tile_highs
                    )
                    if in_stats is not None:
                        in_stats.pop("histogram", None)  # keep the input block compact
                        if ch_input_slice_p99:
                            in_stats["median_slice_p99"] = float(np.median(ch_input_slice_p99))
                        float_stats["input_stats"] = in_stats
                    channel_float_stats[ch] = float_stats
                    print(
                        f"[CP3 Runner] Ch{ch} float stats: min={float_stats['min']:.4f}, max={float_stats['max']:.4f}, "
                        f"p99={float_stats['p99']:.4f}, p99.9={float_stats['p99.9']:.4f}, mode={float_stats['mode']:.4f}, "
                        f"samples_used={float_stats.get('samples_used', 0)}",
                        flush=True,
                    )

            # Save all channel float stats to JSON
            # When running in parallel mode, each task processes one channel, so we save per-channel files
            # The UI will merge these files when displaying results
            if channel_float_stats:
                import json

                # Save per-channel files (for parallel mode - no conflict)
                for ch, ch_stats in channel_float_stats.items():
                    ch_stats_file = out_root / f"float_stats_ch{ch}.json"
                    with open(ch_stats_file, "w") as f:
                        json.dump({ch: ch_stats}, f, indent=2)
                    print(f"[CP3 Runner] Saved Ch{ch} float statistics to {ch_stats_file}", flush=True)

                # Also save/update main float_stats.json (best effort, may have race condition in parallel)
                stats_file = out_root / "float_stats.json"
                try:
                    # Load existing stats if any
                    existing_stats = {}
                    if stats_file.exists():
                        try:
                            with open(stats_file) as f:
                                existing_stats = json.load(f)
                        except (OSError, json.JSONDecodeError):
                            existing_stats = {}

                    # Merge new channel stats
                    for ch, ch_stats in channel_float_stats.items():
                        existing_stats[ch] = ch_stats

                    # Save merged stats
                    with open(stats_file, "w") as f:
                        json.dump(existing_stats, f, indent=2)
                    print(f"[CP3 Runner] Updated float statistics in {stats_file}", flush=True)
                except Exception as e:
                    print(f"[CP3 Runner] Warning: Could not update float_stats.json: {e}", flush=True)
                    # Per-channel files are still saved, so this is not critical

            # Wait for all async saves to complete
            if saver:
                print("[CP3 Runner] Waiting for async saves to complete...", flush=True)
                saver.shutdown()
                print("[CP3 Runner] All saves complete", flush=True)

            print(f"[CP3 Runner] Processed {processed} timepoints into {out_root}", flush=True)

    except Exception as e:
        # Ensure cleanup on error
        if "denoiser" in locals():
            try:
                denoiser.shutdown()
            except Exception:
                pass
        if "saver" in locals() and saver:
            try:
                saver.shutdown()
            except Exception:
                pass
        print("Denoise run failed:")
        print("Exception:", e)
        traceback.print_exc()
        _fast_exit(1)

    # Success path: all work is on disk and shutdown completed.
    # Force-exit to skip the PyTorch/CUDA destructor chain which can stall for
    # 10+ minutes during context teardown on Blackwell + CUDA 13 + PyTorch 2.11,
    # causing the parent to treat a clean run as a timeout failure.
    print("[CP3 Runner] All work complete; exiting", flush=True)
    _fast_exit(0)


if __name__ == "__main__":
    main()
