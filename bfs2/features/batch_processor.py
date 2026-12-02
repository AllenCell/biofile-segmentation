"""
Batch processing orchestration for multi-timepoint feature extraction.

This module provides the main entry point for processing multiple timepoints
in parallel with memory-aware scheduling, GPU concurrency control, and
streaming CSV output.

Functions
---------
run_feature_extraction : Main batch processing function
estimate_tp_bytes : Estimate memory footprint per timepoint
parse_channels : Parse channel specification string
parse_gpu_metrics : Parse and validate GPU metrics string

Dependencies
------------
numpy : Array operations
pandas : DataFrame operations
multiprocessing : Process pool and semaphore management
concurrent.futures : Parallel execution and task management
tqdm : Progress bar
glob : File pattern matching
psutil : RAM detection (optional)

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 527-706. All scheduling and I/O logic preserved exactly.

Key Features:
- Memory-aware in-flight task limiting
- GPU concurrency control via semaphore
- Ordered CSV output despite parallel processing
- Progress tracking with tqdm
"""

from __future__ import annotations

import contextlib
import glob
import logging
import math
import multiprocessing as mp
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config.params_io import get_param
from ..io.batch_metadata import BATCH_METADATA_CSV
from ..utils.channel_naming import parse_channel_index
from ..utils.memory import available_ram_bytes
from ..utils.path_utils import safe_path_exists, win_safe_path
from ..utils.stop_flag import StopProcessing, is_stop_requested
from .feature_tables import FeaturePartStore, stream_final_tables
from .image_readers import MaskReader, RawReader
from .image_utils import _extract_timepoint_from_filename, locate_mask_file
from .measurement_pipeline import process_timepoint
from .slab_reductions import DEFAULT_SLAB_VOXELS, plan_zslabs

# Default CP GPU slot count when caller does not provide cp_gpu_slots.
_DEFAULT_CP_GPU_SLOTS = 1

logger = logging.getLogger(__name__)


def _write_feature_csv(df: pd.DataFrame, path, **to_csv_kwargs) -> None:
    """Write a feature DataFrame to CSV with non-finite values blanked.

    Feature computation can yield +/-inf (e.g. ratios, log transforms). When
    serialized, those become a platform-dependent token ("inf", or the Windows
    C-runtime forms "1.#INF" / "-1.#IND" / "1.#QNAN") that pandas re-reads as
    object dtype -- poisoning the whole column so downstream feature detection
    silently drops it. Replacing +/-inf with NaN makes pandas write empty cells
    that round-trip cleanly as numeric NaN on every platform.

    Defaults to LF line endings (overridable) so feature CSVs stay consistent
    across platforms, per the repo's LF-only convention.
    """
    to_csv_kwargs.setdefault("lineterminator", "\n")
    df.replace([np.inf, -np.inf], np.nan).to_csv(path, **to_csv_kwargs)


# Thread-safe image cache for sharing loaded images between CP jobs.
# When multiple CP jobs need the same raw image (e.g., nuclei-C0 and cell-C0
# both need the C0 raw file), the second caller gets the cached array instead
# of re-reading from disk.
_image_cache: dict[str, np.ndarray] = {}
_image_cache_lock = threading.Lock()


def _cached_imread(path: str) -> np.ndarray:
    """Thread-safe cached image loading."""
    import tifffile

    with _image_cache_lock:
        if path in _image_cache:
            return _image_cache[path]

    # Load outside the lock to avoid blocking other threads
    data = tifffile.imread(path)

    # tifffile.imread can return a list/tuple for multi-series TIFFs
    if isinstance(data, (list, tuple)):
        data = data[0] if len(data) == 1 else np.asarray(data)

    # np.asarray on heterogeneous data can produce dtype=object arrays
    if hasattr(data, "dtype") and data.dtype == object:
        data = np.asarray(data, dtype=np.float32)

    with _image_cache_lock:
        # Another thread may have loaded it while we were reading
        if path in _image_cache:
            return _image_cache[path]
        _image_cache[path] = data
        return data


def _clear_image_cache() -> None:
    """Clear the image cache. Call after all CP jobs for a scene complete."""
    with _image_cache_lock:
        _image_cache.clear()


def _cleanup_cp_gpu_resources() -> None:
    """Best-effort cleanup of CP GPU memory pools and buffers."""
    try:
        from .cp_measure_gpu.backend import cleanup_gpu_resources

        cleanup_gpu_resources()
    except (ImportError, Exception):
        try:
            import cupy as cp_module

            cp_module.get_default_memory_pool().free_all_blocks()
            cp_module.get_default_pinned_memory_pool().free_all_blocks()
        except (ImportError, Exception):
            pass


# CellProfiler measurement integration
try:
    from .cp_measure_wrapper import (
        CPMaskPrep,
        CPMeasureConfig,
        check_cp_measure_available,
        convert_cp_results_to_dataframe,
        cp_intensity_scale,
        normalize_cp_image,
        prepare_cp_mask,
        run_cp_measurements,
    )

    _HAS_CP_WRAPPER = True
except ImportError:
    _HAS_CP_WRAPPER = False

# Supported GPU metrics (imported from gpu_measurements)
_GPU_METRIC_KEYS = {"voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"}


def _derive_compartment_label(compartment_path: str) -> str:
    """Convert directory path to clean compartment label for column naming.

    Checks the full path for known compartment keywords.  Cell-expansion
    directories (e.g. ``_mergenucleiexpandcells``) contain *both* "nuclei"
    and "cell", so cell-specific patterns are checked first.
    Falls back to "nuclei" for unrecognizable segmentation output directories,
    since single-compartment pipelines are almost always nuclei.
    """
    normalized = compartment_path.replace("\\", "/")
    full_lower = normalized.lower()
    # Cell-expansion patterns must be checked BEFORE nuclei because
    # names like "mergenucleiexpandcells" contain both keywords.
    if "expandcell" in full_lower or "bycell" in full_lower:
        return "cell"
    if "cyto" in full_lower:
        return "cyto"
    if "cell" in full_lower:
        return "cell"
    if "nuclei" in full_lower or "nuc" in full_lower:
        return "nuclei"
    # Unrecognizable path — default to "nuclei" (the most common compartment)
    return "nuclei"


def _sanitize_metric_list(stored_value: str, valid_options: set[str], fallback: str) -> str:
    """
    Sanitize a comma-separated metric list, filtering to valid options only.

    Handles corrupted values like accidentally stringified lists (e.g., "['voxels', 'int_mean']")
    and values with extraneous quotes/brackets.

    Parameters
    ----------
    stored_value : str
        The raw stored value (potentially corrupted)
    valid_options : set[str]
        Set of valid metric names
    fallback : str
        Default comma-separated string to use if no valid metrics found

    Returns
    -------
    str
        Clean comma-separated string of valid metrics
    """
    if not stored_value:
        return fallback

    # Handle bracketed list-like values (including malformed variants)
    starts_bracket = stored_value.startswith("[")
    ends_bracket = stored_value.endswith("]")
    if starts_bracket != ends_bracket:
        return fallback
    if starts_bracket and ends_bracket:
        import ast

        try:
            parsed = ast.literal_eval(stored_value)
            if isinstance(parsed, list):
                stored_value = ",".join(str(v) for v in parsed)
            else:
                return fallback
        except (ValueError, SyntaxError):
            return fallback

    # Split by comma and clean up each value (remove quotes, brackets, whitespace)
    values = []
    for v in stored_value.split(","):
        # Strip whitespace and common quote/bracket characters
        clean = v.strip().strip("'\"[]")
        if clean:
            values.append(clean)

    # Filter to only valid options
    valid_values = [v for v in values if v in valid_options]

    # If nothing valid, use fallback
    if not valid_values:
        valid_values = [v.strip() for v in fallback.split(",") if v.strip() in valid_options]

    return ",".join(valid_values)


def _coalesce_duplicate_rows_by_keys(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Collapse duplicate key rows by taking first non-null value per column.

    This is used when per-channel/per-compartment partial rows were appended
    and later need to be merged into one wide row per object key.
    """
    if df.empty:
        return df
    if not key_cols or any(k not in df.columns for k in key_cols):
        return df
    if not df.duplicated(subset=key_cols, keep=False).any():
        return df

    # Defragment before groupby to avoid PerformanceWarning on wide CP tables
    # that were built by repeated frame.insert() / pd.concat() calls.
    df = df.copy()

    # Vectorized fast-path: DataFrameGroupBy.first picks first non-null value
    # per column within each key group and is substantially faster than a
    # Python-level custom aggregation on very wide CP tables.
    grouped = df.groupby(key_cols, as_index=False, sort=False, dropna=False).first()
    # Ensure numeric key columns sort numerically (not lexicographically).
    # Only convert columns that are actually numeric (object_id, timepoint),
    # not string columns like scene_id.
    _NUMERIC_KEYS = {"object_id", "timepoint"}
    for col in key_cols:
        if col in grouped.columns and col in _NUMERIC_KEYS:
            grouped[col] = pd.to_numeric(grouped[col], errors="coerce")
    grouped = grouped.sort_values(key_cols, ignore_index=True)
    return grouped.reindex(columns=df.columns)


def _assert_no_duplicate_rows_by_keys(df: pd.DataFrame, key_cols: list[str], context: str) -> None:
    """Raise immediately if duplicate key rows remain in a merged DataFrame."""
    if df.empty:
        return
    missing = [k for k in key_cols if k not in df.columns]
    if missing:
        raise RuntimeError(f"{context}: missing key columns: {missing}")

    dup_mask = df.duplicated(subset=key_cols, keep=False)
    dup_count = int(dup_mask.sum())
    if dup_count <= 0:
        return

    sample = df.loc[dup_mask, key_cols].drop_duplicates().head(5).to_dict("records")
    msg = f"{context}: duplicate key rows detected after merge (rows={dup_count}, keys={key_cols}, sample={sample})"
    sys.stderr.write(f"[error] {msg}\n")
    raise RuntimeError(msg)


def _estimate_cp_job_bytes_from_mask(mask_path: Path) -> int:
    """Estimate per-job CP GPU memory from a representative mask shape."""
    try:
        import tifffile

        with tifffile.TiffFile(str(mask_path)) as tif:
            series = tif.series[0]
            shape = tuple(series.shape)
    except Exception:
        return 0

    if not shape:
        return 0

    voxels = int(np.prod(shape))
    bytes_per_voxel = 32 if len(shape) >= 3 else 16
    base_overhead = 384 * 1024 * 1024
    return int(base_overhead + (voxels * bytes_per_voxel))


def _autotune_cp_gpu_slots(requested_slots: int, n_workers: int, sample_mask_path: Path | None) -> int:
    """Tune CP GPU slots downward using current free GPU memory and mask volume."""
    slots = max(0, int(requested_slots))
    if slots <= 1:
        return slots
    if sample_mask_path is None:
        return max(1, min(slots, n_workers))

    est_job_bytes = _estimate_cp_job_bytes_from_mask(sample_mask_path)
    if est_job_bytes <= 0:
        return max(1, min(slots, n_workers))

    try:
        import cupy as cp_module

        free_bytes, total_bytes = cp_module.cuda.runtime.memGetInfo()
        free_bytes = int(free_bytes)
        total_bytes = int(total_bytes)
    except Exception:
        return max(1, min(slots, n_workers))

    reserve_bytes = max(int(total_bytes * 0.25), 512 * 1024 * 1024)
    usable_bytes = max(0, free_bytes - reserve_bytes)
    mem_limited = max(1, usable_bytes // est_job_bytes) if usable_bytes > 0 else 1
    tuned_slots = max(1, min(slots, n_workers, int(mem_limited)))

    if tuned_slots < slots:
        sys.stderr.write(
            "[info] CP gpu_slots auto-tuned: "
            f"requested={slots}, tuned={tuned_slots}, "
            f"free={free_bytes / (1024**2):.0f}MB, "
            f"reserve={reserve_bytes / (1024**2):.0f}MB, "
            f"est_job={est_job_bytes / (1024**2):.0f}MB, "
            f"sample_mask={sample_mask_path.name}\n"
        )

    return tuned_slots


def _discover_timepoints(
    masks_dir: str,
    mask_pattern: str,
    t_start: int = 0,
    t_stop: int | None = None,
) -> tuple[list[int] | None, int]:
    """Discover timepoints from mask filenames.

    Returns (timepoints, t_probe) where timepoints is a sorted list of
    detected timepoint indices (or None if discovery failed/template pattern)
    and t_probe is the first timepoint suitable for memory probing.
    """
    if "{t" in mask_pattern:
        return None, t_start

    matches = sorted(glob.glob(os.path.join(masks_dir, mask_pattern), recursive=True))
    if not matches:
        return None, t_start

    extracted = []
    for filepath in matches:
        tp = _extract_timepoint_from_filename(os.path.basename(filepath))
        if tp is not None:
            extracted.append(tp)

    if not extracted:
        return None, t_start

    extracted = sorted(set(extracted))
    if t_stop is not None:
        timepoints = [tp for tp in extracted if t_start <= tp <= t_stop]
    elif t_start > 0:
        timepoints = [tp for tp in extracted if tp >= t_start]
    else:
        timepoints = extracted

    t_probe = min(timepoints) if timepoints else t_start
    return timepoints, t_probe


def _feature_voxel_sizes(voxel_xy_raw: Any, voxel_z_raw: Any) -> tuple[float, float | None]:
    """XY and Z voxel sizes (µm) for the GPU features' unit conversion; Z is None when unknown.

    A 2-D image never reports a Z step, and since segmentation and tracking no longer
    require one for a single plane, its features arrive here without one. Defaulting
    it to 1.0 would publish an area times a made-up 1 µm as a volume in µm³, so an
    unknown Z stays None and :func:`_postprocess_gpu_df` reports area instead. An
    unknown XY keeps the 1.0 it always had.
    """
    from bfs2.config.voxel_sampling import _coerce_positive_float

    return _coerce_positive_float(voxel_xy_raw) or 1.0, _coerce_positive_float(voxel_z_raw)


def _postprocess_gpu_df(
    df: pd.DataFrame,
    scene_id: str | None,
    voxel_xy_um: float,
    voxel_z_um: float | None,
    source_suffix: str,
) -> pd.DataFrame:
    """Post-process a GPU feature DataFrame: scene_id, voxel→µm³, centroid/bbox→µm, suffix, rounding.

    With ``voxel_z_um`` unknown (None, a single-plane image) the voxel count becomes
    ``gpu_area_um2`` instead of ``gpu_volume_um3``, and the Z centroid and bbox columns
    are dropped: a single plane has no Z position, and NaN ones made every spatial
    query that includes Z (the Data Viewer's nearest neighbours, zones) drop each row.
    """
    if scene_id:
        df.insert(0, "scene_id", scene_id)

    # Convert voxels → µm³ (µm² when there is no Z step)
    voxel_cols = [c for c in df.columns if c.startswith("gpu_voxels_C")]
    for c in voxel_cols:
        ch_suffix = c.split("_C", 1)[1]
        if voxel_z_um is None:
            df[f"gpu_area_um2_C{ch_suffix}{source_suffix}"] = df[c].astype(np.float64) * voxel_xy_um**2
        else:
            df[f"gpu_volume_um3_C{ch_suffix}{source_suffix}"] = df[c].astype(np.float64) * voxel_xy_um**2 * voxel_z_um
        df.drop(columns=[c], inplace=True)

    if voxel_z_um is None:
        df.drop(columns=[c for c in df.columns if c.startswith(("gpu_centroid_z", "gpu_bbox_z"))], inplace=True)
    z_scale = voxel_z_um if voxel_z_um is not None else 1.0  # no Z columns are left to scale without one
    # Convert centroids: voxel → µm
    for prefix, scale in [
        ("gpu_centroid_z", z_scale),
        ("gpu_centroid_y", voxel_xy_um),
        ("gpu_centroid_x", voxel_xy_um),
    ]:
        cols = [c for c in df.columns if c.startswith(prefix)]
        for c in cols:
            new_col = c.replace(prefix, f"{prefix}_um", 1)
            df[new_col] = df[c].astype(np.float64) * scale
            df.drop(columns=[c], inplace=True)

    # Convert bounding box: voxel → µm
    for prefix, scale in [
        ("gpu_bbox_zmin", z_scale),
        ("gpu_bbox_zmax", z_scale),
        ("gpu_bbox_ymin", voxel_xy_um),
        ("gpu_bbox_ymax", voxel_xy_um),
        ("gpu_bbox_xmin", voxel_xy_um),
        ("gpu_bbox_xmax", voxel_xy_um),
    ]:
        cols = [c for c in df.columns if c.startswith(prefix)]
        for c in cols:
            new_col = c.replace(prefix, f"{prefix}_um", 1)
            df[new_col] = df[c].astype(np.float64) * scale
            df.drop(columns=[c], inplace=True)

    # Add source suffix to gpu_* columns
    if source_suffix:
        rename_map = {}
        for c in df.columns:
            if c.startswith("gpu_") and "_C" in c and not c.endswith(source_suffix):
                rename_map[c] = f"{c}{source_suffix}"
        if rename_map:
            df.rename(columns=rename_map, inplace=True)

    # Round spatial and mean columns
    round_cols = [
        c
        for c in df.columns
        if "gpu_volume_um3_C" in c
        or "gpu_area_um2_C" in c
        or "gpu_int_mean_C" in c
        or "gpu_centroid_" in c
        or "gpu_bbox_" in c
    ]
    for c in round_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(3)

    # Ensure integer object_id
    if df["object_id"].dtype != np.int64 and df["object_id"].dtype != np.int32:
        df["object_id"] = (
            pd.to_numeric(df["object_id"], errors="coerce").astype("Int64").astype("float").astype(np.int64)
        )

    sort_cols = ["scene_id", "timepoint", "object_id"] if scene_id else ["timepoint", "object_id"]
    df.sort_values(by=sort_cols, inplace=True)
    return df


def _normalize_gpu_devices(devices: list[int] | tuple[int, ...] | None, fallback: int = 0) -> list[int]:
    """Normalize GPU device IDs to a unique, stable, non-empty list."""
    if devices is None:
        return [int(fallback)]

    normalized: list[int] = []
    seen: set[int] = set()
    for dev in devices:
        try:
            d = int(dev)
        except (TypeError, ValueError):
            continue
        if d < 0 or d in seen:
            continue
        normalized.append(d)
        seen.add(d)

    if not normalized:
        return [int(fallback)]
    return normalized


# Peak host memory of one process_timepoint, which reduces a timepoint one z-slab at a time
# (slab_reductions): it scales with the slab, the run structure of the mask and the number
# of labels, not with the volume. Fitted to tracemalloc peaks of the real function on
# synthetic stacks (scale_c a2s_measure.py: 48 configurations of path, foreground, mask
# dtype, channels and slab size, plus a 169k-label mask) and never below them.
_STREAM_IMAGE_BYTES_PER_VOXEL = 8  # float32 channel slab + its on-disk read while converting
_STREAM_GPU_BYTES_PER_VOXEL = 4  # GPU path: the int32 local-label slab staged for upload
_STREAM_CPU_BYTES_PER_VOXEL = 1  # CPU path: foreground mask
_STREAM_CPU_BYTES_PER_FG_VOXEL = 29  # CPU path: global ids (int64), values (f32+f64), one coordinate
_STREAM_BYTES_PER_RUN = 40  # SlabLabels: run starts/lengths (int64), values, local ids, foreground copies
_STREAM_SLACK_BYTES_PER_VOXEL = 4
_STREAM_FIXED_BYTES = 2 * 2**20
_STREAM_BYTES_PER_LABEL = (64.0, 160.0)  # label registry + per-channel accumulators and results: a + b*C
_PROBE_SLABS = 8  # slabs sampled for the foreground/run/label statistics


def _streamed_host_peak_bytes(
    *,
    gpu: bool,
    mask_itemsize: int,
    fg_fraction: float,
    run_fraction: float,
    n_channels: int,
    slab_voxels: int,
    n_labels: int,
) -> float:
    """Peak host bytes of one streamed ``process_timepoint`` call.

    Per slab voxel: the mask slab, a change mask, one float32 slab per channel (all
    channels of a slab are read together), the GPU path's staged local labels or the CPU
    path's per-foreground-voxel temporaries, and ~40 B per run of equal labels. Per label:
    the registry plus each channel's accumulators and result columns.
    """
    fg = min(1.0, max(0.0, float(fg_fraction)))
    runs = min(1.0, max(0.0, float(run_fraction)))
    per_voxel = (
        mask_itemsize
        + 1
        + _STREAM_IMAGE_BYTES_PER_VOXEL * max(1, int(n_channels))
        + (_STREAM_GPU_BYTES_PER_VOXEL if gpu else _STREAM_CPU_BYTES_PER_VOXEL + _STREAM_CPU_BYTES_PER_FG_VOXEL * fg)
        + _STREAM_BYTES_PER_RUN * runs
        + _STREAM_SLACK_BYTES_PER_VOXEL
    )
    a, b = _STREAM_BYTES_PER_LABEL
    return per_voxel * slab_voxels + _STREAM_FIXED_BYTES + (a + b * max(1, int(n_channels))) * max(0, int(n_labels))


def _row_runs(mask_slab: np.ndarray) -> int:
    """Runs of equal labels in a slab, broken at row starts (what SlabLabels builds)."""
    flat = np.ascontiguousarray(mask_slab).reshape(-1)
    if flat.size == 0:
        return 0
    change = np.empty(flat.size, dtype=bool)
    change[0] = True
    np.not_equal(flat[1:], flat[:-1], out=change[1:])
    change[:: mask_slab.shape[-1]] = True
    return int(np.count_nonzero(change))


#: Host bytes per voxel at the peak of ``RawReader.get_channel`` (tracemalloc, float32
#: result held): the normalisation's temporaries come on top of the 4 B/voxel kept.
_WHOLE_CHANNEL_LOAD_BYTES_PER_VOXEL = {"none": 6, "minmax": 14, "percentile": 26}


def estimate_tp_bytes(
    raw_args: tuple,
    mask_args: tuple,
    t_probe: int,
    probe_channel: int,
    *,
    gpu: bool = True,
    n_channels: int = 1,
    slab_voxels: int = DEFAULT_SLAB_VOXELS,
    channels: Sequence[int] | None = None,
) -> int:
    """
    Estimate the peak host memory (bytes) one timepoint's worker holds.

    Reads up to eight evenly spaced z-slabs of the probe mask -- never the whole volume,
    which at 100 Gvox would not fit -- for its dtype, foreground fraction, runs and labels,
    and sizes the worker with :func:`_streamed_host_peak_bytes`. Used for the memory-aware
    in-flight task limit, so it must not undercount: every in-flight task holds its slab
    while it waits for a GPU slot (the GPU semaphore covers only the compute).

    Parameters
    ----------
    raw_args : tuple
        Arguments for RawReader constructor. Only headers are read: a channel that
        cannot be streamed by page range (BioImage formats, min/max or percentile
        normalisation, irregular TIFF layouts) is held whole as float32, and counted so.
    mask_args : tuple
        Arguments for MaskReader constructor: (masks, mask_pattern)
    t_probe : int
        Timepoint index to probe (typically t_start)
    probe_channel : int
        First measured channel; with ``n_channels``, the channels when ``channels`` is not given.
    gpu : bool
        Whether the worker reduces on the GPU (no per-voxel CPU temporaries on the host).
    n_channels : int
        Channels measured per timepoint.
    slab_voxels : int
        The worker's slab size.
    channels : sequence of int, optional
        The channels measured per timepoint.

    Returns
    -------
    int
        Estimated peak bytes per timepoint (minimum 1).
    """
    raw_reader = RawReader(*raw_args)
    measured = list(channels) if channels is not None else [probe_channel + i for i in range(max(1, int(n_channels)))]

    def _streams(ch: int) -> bool:
        try:
            return raw_reader.streams_channel(t_probe, ch)
        except FileNotFoundError:
            return False  # counted whole: never undercount

    whole_channels = sum(1 for ch in measured if not _streams(ch))
    mask_reader = MaskReader(*mask_args)
    mask_whole = not mask_reader.streams(t_probe)
    with mask_reader.slab_source(t_probe) as src:
        z_size, y_size, x_size = src.shape
        plane = y_size * x_size
        slabs = plan_zslabs(z_size, plane, slab_voxels)
        if not slabs:
            return 1
        picks = sorted({round(i * (len(slabs) - 1) / max(1, _PROBE_SLABS - 1)) for i in range(_PROBE_SLABS)})
        sampled = fg = runs = labels = 0
        itemsize = 1
        for i in picks:
            z0, z1 = slabs[i]
            slab = src.read(z0, z1)
            itemsize = int(slab.dtype.itemsize)
            sampled += int(slab.size)
            fg += int(np.count_nonzero(slab))
            runs += _row_runs(slab)
            labels += int(np.unique(slab).size)
    if sampled == 0:
        return 1
    slab_vox = (slabs[0][1] - slabs[0][0]) * plane
    # Another timepoint can hold more objects than the probe: leave headroom. The label
    # count over-counts objects spanning sampled slabs, which only errs high.
    peak = _streamed_host_peak_bytes(
        gpu=gpu,
        mask_itemsize=itemsize,
        fg_fraction=min(1.0, 1.25 * fg / sampled + 0.05),
        run_fraction=min(1.0, 1.25 * runs / sampled + 0.01),
        n_channels=n_channels,
        slab_voxels=slab_vox,
        n_labels=int(1.25 * labels * len(slabs) / len(picks)),
    )
    # Sources that are not streamed hold the whole float32 volume for the timepoint
    # (ArrayZSlabSource), and loading one of them peaks above that while it normalises.
    volume_voxels = z_size * plane
    if whole_channels:
        load_peak = _WHOLE_CHANNEL_LOAD_BYTES_PER_VOXEL.get(
            str(raw_reader.norm), max(_WHOLE_CHANNEL_LOAD_BYTES_PER_VOXEL.values())
        )
        peak += (whole_channels * 4 + max(0, load_peak - 4)) * volume_voxels
    if mask_whole:
        peak += volume_voxels * itemsize
    return max(int(math.ceil(peak)), 1)


def parse_channels(arg: str) -> list[int]:
    """
    Parse channel specification string into list of channel indices.

    Supports individual channels, ranges, and comma-separated combinations.
    Removes duplicates while preserving order.

    Parameters
    ----------
    arg : str
        Channel specification, e.g.:
        - "0" → [0]
        - "0,1,3" → [0, 1, 3]
        - "0-2,5" → [0, 1, 2, 5]
        - "2-0" → [0, 1, 2] (order normalized)

    Returns
    -------
    list of int
        Channel indices with duplicates removed, order preserved

    Notes
    -----
    Original: lines 537-549

    Range syntax: "a-b" includes both endpoints and handles reversed ranges.
    Empty or whitespace-only parts are ignored.

    Examples
    --------
    >>> parse_channels("0,1,3")
    [0, 1, 3]
    >>> parse_channels("0-2")
    [0, 1, 2]
    >>> parse_channels("2-0,1")  # Duplicate removed
    [0, 1, 2]
    """
    out, seen = [], set()

    for part in str(arg).split(","):
        s = part.strip()
        if not s:
            continue

        if "-" in s:
            # Range: "a-b"
            a, b = s.split("-", 1)
            lo, hi = int(a), int(b)
            for x in range(min(lo, hi), max(lo, hi) + 1):
                if x not in seen:
                    out.append(x)
                    seen.add(x)
        else:
            # Single channel
            x = int(s)
            if x not in seen:
                out.append(x)
                seen.add(x)

    return out


def parse_gpu_metrics(arg: str) -> list[str]:
    """
    Parse and validate GPU metrics specification string.

    Parameters
    ----------
    arg : str
        Comma-separated metric names, e.g., "voxels,int_mean,centroid"
        Empty string or whitespace → defaults to "voxels,int_mean"

    Returns
    -------
    list of str
        Validated metric names

    Raises
    ------
    SystemExit
        If any metric is not in allowed set

    Notes
    -----
    Original: lines 552-559

    Allowed metrics: voxels, int_mean, int_std, min, max, centroid, bbox

    Examples
    --------
    >>> parse_gpu_metrics("voxels,int_mean")
    ['voxels', 'int_mean']
    >>> parse_gpu_metrics("")
    ['voxels', 'int_mean']
    >>> parse_gpu_metrics("invalid")  # Raises SystemExit
    """
    raw = [s.strip() for s in str(arg).split(",") if s.strip()]

    if not raw:
        return ["voxels", "int_mean"]

    for m in raw:
        if m not in _GPU_METRIC_KEYS:
            raise SystemExit(f"Unknown GPU metric '{m}'. Allowed: {_GPU_METRIC_KEYS}")

    return raw


def run_feature_extraction(args) -> None:
    """
    Run parallel feature extraction across multiple timepoints with streaming output.

    This is the main batch processing function. It orchestrates:
    1. Parsing and validating arguments
    2. Probing memory footprint
    3. Setting up memory-aware in-flight limits
    4. Creating process pool and GPU semaphore
    5. Submitting timepoints for parallel processing
    6. Collecting results in timepoint order
    7. Streaming results to CSV with voxel→µm³ conversion

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments with attributes:

        Input/Output:
        - raw : str, path to raw images (file or directory)
        - raw_pattern : str or None, filename pattern for directory
        - masks : str, directory of mask files
        - mask_pattern : str, mask filename pattern
        - channels : str, channel specification (parsed by parse_channels)
        - out : str, output CSV path
        - append : bool, append to existing CSV

        Timepoint Range:
        - t_start : int, first timepoint (inclusive)
        - t_stop : int or None, last timepoint (inclusive)

        Normalization:
        - norm : str, 'none', 'minmax', or 'percentile'
        - p_low : float, low percentile for 'percentile' mode
        - p_high : float, high percentile for 'percentile' mode

        GPU Settings:
        - gpu : str, 'auto' or 'off'
        - require_gpu : bool, exit if GPU unavailable
        - gpu_metrics : str, comma-separated metric names
        - gpu_slots : int, max concurrent GPU users
        - free_gpu_between_tp : bool, free GPU memory between timepoints

        Parallelism:
        - workers : int, process pool size
        - channels_threads : int, threads per process for channel loading
        - prefetch : int or None, max in-flight tasks

        Memory:
        - mem_budget_gb : float or None, RAM budget in GB

        Physical Calibration:
        - voxel_xy_um : float, XY pixel size in micrometers
        - voxel_z_um : float, Z step size in micrometers

    Returns
    -------
    None
        Writes results to args.out, prints info to stderr

    Notes
    -----
    Original: lines 562-706 (extracted from main())

    Algorithm:
    1. Parse channels and GPU metrics
    2. Check GPU availability
    3. Probe first timepoint to estimate memory
    4. Calculate in-flight cap from RAM budget or defaults
    5. Open output file (append or overwrite)
    6. Create GPU semaphore (if gpu_slots > 0)
    7. Create process pool with spawn context (Windows-safe)
    8. Submit initial batch of timepoints
    9. As each completes:
       - Convert voxels → µm³
       - Round numeric columns
       - Buffer until ready to write in order
       - Write to CSV with proper sorting
       - Submit next timepoint if available
    10. Close progress bar and file

    Memory Management:
    - Probes first timepoint to estimate typical memory usage
    - Calculates max in-flight based on available RAM
    - Limits to min(RAM limit, user prefetch, 4*workers)
    - Default budget: 40% of available RAM if psutil available, else 8 GB

    GPU Concurrency:
    - BoundedSemaphore limits concurrent GPU users
    - Independent from CPU worker pool size
    - Prevents GPU OOM from too many simultaneous loads

    CSV Output:
    - Streams results with minimal buffering
    - Maintains global timepoint ordering
    - Converts voxels to µm³ based on physical calibration
    - Rounds volume and mean intensity to 3 decimals
    - Sorts within each timepoint by object_id

    Progress:
    - tqdm progress bar shows completed timepoints
    - Total known if t_stop < 10^9, otherwise unknown

    Examples
    --------
    See original script lines 2-80 for full CLI examples.
    """
    # Parse channel specification
    channels = parse_channels(args.channels)
    if not channels:
        raise SystemExit("No channels parsed from --channels")

    # Parse and validate GPU metrics
    gpu_metrics = parse_gpu_metrics(args.gpu_metrics)

    # Check GPU availability
    import importlib.util

    _CUPY_AVAILABLE = importlib.util.find_spec("cupy") is not None
    gpu = _CUPY_AVAILABLE if args.gpu == "auto" else False

    if args.require_gpu and not gpu:
        raise SystemExit("GPU requested but CuPy is not available. Install a CUDA-enabled CuPy build.")

    # Prepare reader arguments
    raw_args = (args.raw, args.raw_pattern, args.norm, args.p_low, args.p_high)
    mask_args = (args.masks, args.mask_pattern)

    # Discover timepoints from mask filenames
    explicit_timepoints, t_probe = _discover_timepoints(
        args.masks,
        args.mask_pattern,
        args.t_start,
        args.t_stop,
    )
    if explicit_timepoints:
        sys.stderr.write(
            f"[info] Detected timepoints from filenames: {explicit_timepoints[:10]}"
            f"{'...' if len(explicit_timepoints) > 10 else ''} "
            f"(total: {len(explicit_timepoints)}, probe: t={t_probe})\n"
        )

    # Determine t_stop
    if args.t_stop is not None:
        t_stop = args.t_stop
    elif "{t" in args.mask_pattern:
        t_stop = 10**9  # Effectively unbounded for template patterns
    elif explicit_timepoints:
        t_stop = max(explicit_timepoints)
    else:
        # Fallback: count matching files
        matches = sorted(glob.glob(os.path.join(args.masks, args.mask_pattern), recursive=True))
        t_stop = max(len(matches) - 1, args.t_start) if matches else args.t_start

    # Open output file (newline='' avoids extra blank rows on Windows CSV)
    args_out_safe = win_safe_path(args.out)
    need_header = (not args.append) or (not os.path.exists(args_out_safe))
    fout = open(args_out_safe, "a" if args.append else "w", buffering=1, newline="")

    # Probe memory footprint using detected probe timepoint
    try:
        bytes_per_tp = estimate_tp_bytes(
            raw_args,
            mask_args,
            t_probe,
            channels[0],
            gpu=bool(gpu and gpu_metrics),
            n_channels=len(channels),
            channels=channels,
        )
    except Exception as e:
        sys.stderr.write(f"[warn] probe failed: {e}; inflight == workers\n")
        bytes_per_tp = None

    # Calculate in-flight cap
    if bytes_per_tp is None:
        inflight_cap = max(1, args.workers)
    else:
        if args.mem_budget_gb is not None:
            budget_bytes = int(args.mem_budget_gb * (1024**3))
        else:
            budget_bytes = int(0.40 * available_ram_bytes())

        max_by_ram = max(1, budget_bytes // bytes_per_tp)
        user_prefetch = args.prefetch if args.prefetch is not None else 2 * max(1, args.workers)
        inflight_cap = max(1, min(max_by_ram, user_prefetch))

    # Cap to reasonable maximum
    inflight_cap = max(1, min(inflight_cap, max(1, args.workers) * 4))

    sys.stderr.write(f"[info] in-flight cap: {inflight_cap} (workers={args.workers}, channels={channels}, gpu={gpu})\n")
    sys.stderr.write(
        f"[info] metrics: {', '.join(['gpu_' + m if not m.startswith('gpu_') else m for m in gpu_metrics])}\n"
    )

    # Per-device GPU concurrency semaphores are created with the pool below.
    # `gpu_slots` is interpreted as slots-per-device, so total capacity scales
    # automatically with the number of selected GPUs.
    gpu_devices = _normalize_gpu_devices(
        getattr(args, "gpu_devices", None),
        fallback=getattr(args, "gpu_device", 0),
    )
    slots_per_device = max(0, int(getattr(args, "gpu_slots", 0))) if gpu else 0
    if gpu:
        sys.stderr.write(
            f"[info] GPU scheduling: devices={gpu_devices}, "
            f"slots_per_device={slots_per_device}, "
            f"total_slots={slots_per_device * len(gpu_devices)}\n"
        )

    # Build list of timepoints to process
    if explicit_timepoints is not None:
        # Use explicitly detected timepoints from filenames
        timepoints_to_process = explicit_timepoints
    else:
        # Sequential range from t_start to t_stop (inclusive)
        if t_stop < 10**9:
            timepoints_to_process = list(range(args.t_start, t_stop + 1))
        else:
            timepoints_to_process = None  # Unbounded, will iterate until FileNotFoundError

    # Skip-if-exists: filter out timepoints that already have features
    skip_timepoints: set[int] = getattr(args, "skip_timepoints", set())
    if skip_timepoints and timepoints_to_process is not None:
        original_count = len(timepoints_to_process)
        timepoints_to_process = [tp for tp in timepoints_to_process if tp not in skip_timepoints]
        skipped_count = original_count - len(timepoints_to_process)
        if skipped_count > 0:
            sys.stderr.write(
                f"[SKIP] Pre-filtered {skipped_count}/{original_count} timepoints (features already exist)\n"
            )
        if not timepoints_to_process:
            sys.stderr.write("[COMPLETE] All timepoints already processed - nothing to do\n")
            fout.close()
            return

    # Progress bar setup
    total = len(timepoints_to_process) if timepoints_to_process is not None else None
    pbar = tqdm(total=total, desc="Timepoints", unit="tp", smoothing=0.1)

    # Index into timepoints_to_process (or sequential counter for unbounded)
    next_idx = 0
    next_t = timepoints_to_process[0] if timepoints_to_process else args.t_start

    # Process pool with spawn context (Windows-safe)
    # Cap workers to actual timepoint count — avoids spawning 4-8 processes
    # for single-timepoint scenes (expensive on Windows spawn context).
    n_tp = len(timepoints_to_process) if timepoints_to_process is not None else args.workers
    effective_workers = min(args.workers, max(1, n_tp))
    ctx = mp.get_context("spawn")
    # The Manager shares the pool's lifetime: the pool exits first (joining the
    # workers that hold its semaphore proxies), then the Manager shuts its server
    # process down -- on a raise too. Left to garbage collection, a raise kept the
    # frame, and with it the server process, alive through the traceback.
    # Only a GPU run acquires the semaphores, so only a GPU run starts a Manager.
    # Starting one spawns a server process and waits, with no timeout, for it to
    # report its address -- on the Windows CI runner that wait intermittently
    # never returned, hanging the job (faulthandler caught it in
    # BaseManager.start, 2026-09-27). A CPU run has nothing to share.
    needs_gpu_semas = gpu and slots_per_device > 0 and bool(gpu_devices)
    with (
        mp.Manager() if needs_gpu_semas else contextlib.nullcontext() as manager,
        ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as pool,
    ):
        gpu_semas_by_device = (
            {dev: manager.BoundedSemaphore(slots_per_device) for dev in gpu_devices} if needs_gpu_semas else {}
        )
        pending: set[Future[Any]] = set()

        # Get mask_type for column naming (before submit function is defined)
        mask_type_param = getattr(args, "mask_type", "nuclei")
        submit_counter = 0

        def submit(tp: int):
            """Submit a timepoint for processing."""
            nonlocal submit_counter
            assigned_device = gpu_devices[submit_counter % len(gpu_devices)] if gpu else None
            submit_counter += 1
            return pool.submit(
                process_timepoint,
                tp,
                raw_args,
                mask_args,
                channels,
                gpu_metrics,
                gpu,
                args.channels_threads,
                gpu_semas_by_device.get(assigned_device),
                args.free_gpu_between_tp,
                mask_type_param,  # Compartment type for column naming
                assigned_device,
            )

        def get_next_timepoint():
            """Get the next timepoint to process, or None if done."""
            nonlocal next_idx, next_t
            if timepoints_to_process is not None:
                if next_idx < len(timepoints_to_process):
                    tp = timepoints_to_process[next_idx]
                    next_idx += 1
                    return tp
                return None
            else:
                # Unbounded: sequential iteration
                if next_t <= t_stop:
                    tp = next_t
                    next_t += 1
                    return tp
                return None

        # Submit initial batch
        while len(pending) < inflight_cap:
            tp = get_next_timepoint()
            if tp is None:
                break
            pending.add(submit(tp))

        # Buffer to enforce global sort by timepoint
        pending_by_tp: dict[int, pd.DataFrame] = {}
        # Track which timepoint to write next (index into timepoints_to_process or sequential)
        write_idx = 0
        next_write_tp = timepoints_to_process[0] if timepoints_to_process else args.t_start

        # Physical voxel sizes for the unit conversion
        xy, z = _feature_voxel_sizes(args.voxel_xy_um, args.voxel_z_um)

        # Get optional scene_id, input_source, and mask_type for column naming
        scene_id = getattr(args, "scene_id", None)
        input_source = getattr(args, "input_source", None)
        getattr(args, "mask_type", "nuclei")  # Default to nuclei
        # Clean up input_source for column suffix (e.g., "FixedOffsetCorrected" -> "_FixedOffsetCorrected")
        source_suffix = f"_{input_source}" if input_source else ""

        # Get project root for stop flag checking
        project_root = getattr(args, "project_root", None)

        # Process completed tasks
        while pending:
            # Check for stop request at the start of each iteration
            if is_stop_requested(project_root):
                sys.stderr.write("\n[STOP] Stop requested by user. Cancelling pending tasks...\n")
                # Cancel any pending futures
                for fut in pending:
                    fut.cancel()
                raise StopProcessing("Processing stopped by user request")

            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for fut in done:
                df = fut.result()
                pbar.update(1)

                if df is None:
                    continue

                df = _postprocess_gpu_df(df, scene_id, xy, z, source_suffix)

                tp = int(df["timepoint"].iloc[0])
                pending_by_tp[tp] = df

            # Write any ready timepoints in order
            while next_write_tp in pending_by_tp:
                dfw = pending_by_tp.pop(next_write_tp)
                _write_feature_csv(dfw, fout, index=False, header=need_header, lineterminator="\n")
                need_header = False
                # Advance to next timepoint in sequence
                write_idx += 1
                if timepoints_to_process is not None and write_idx < len(timepoints_to_process):
                    next_write_tp = timepoints_to_process[write_idx]
                else:
                    next_write_tp += 1

            # Submit next timepoints as capacity allows (if not stopping)
            if not is_stop_requested(project_root):
                while len(pending) < inflight_cap:
                    tp = get_next_timepoint()
                    if tp is None:
                        break
                    pending.add(submit(tp))

        # Flush any remaining buffered (should be none, but just in case)
        for tp in sorted(pending_by_tp.keys()):
            dfw = pending_by_tp[tp]
            _write_feature_csv(dfw, fout, index=False, header=need_header, lineterminator="\n")
            need_header = False

    # Cleanup
    pbar.close()
    fout.flush()
    fout.close()
    sys.stderr.write(f"[info] Done. Wrote: {args.out}\n")


class FeatureTaskFailure(NamedTuple):
    """One GPU feature task that raised, kept so the caller can refuse to aggregate.

    Without this the only trace of a failed task was a ``[warn]`` line on stderr: the
    results dict simply had no entry, which is byte-for-byte what a scene containing no
    objects looks like. A run could therefore drop scenes and still exit 0 (#654 saw 13
    of 25 combined and reported success).
    """

    scene_idx: int
    scene_id: str
    comp_label: str
    timepoint: int
    error: str


class GpuFeatureRunResult(NamedTuple):
    """What the flat GPU queue produced: the frames, and the tasks that raised.

    Named rather than a bare tuple so the contract cannot be misread at the call site
    -- ``results`` alone was the old return, and silently dropping the second half is
    exactly the bug this record exists to prevent (#680).
    """

    results: dict[tuple[int, str], list[pd.DataFrame]]
    failures: list[FeatureTaskFailure]


def _abort_on_gpu_task_failures(failures: list[FeatureTaskFailure]) -> None:
    """Refuse to continue when any GPU feature task raised.

    Called immediately after the queue drains, BEFORE per-scene assembly. Waiting until
    aggregation would already have written partial ``_scene_tmp_*.csv`` files and run
    the whole CP measurement stage on an input known to be incomplete -- and a scene
    with one failed and one successful timepoint has a non-empty ``primary_dfs``, so it
    would sail through assembly looking healthy.
    """
    if not failures:
        return
    shown = "\n  ".join(
        f"scene {f.scene_id} (idx {f.scene_idx}), {f.comp_label}, t={f.timepoint}: {f.error}" for f in failures[:10]
    )
    more = "" if len(failures) <= 10 else f"\n  ... and {len(failures) - 10} more"
    raise RuntimeError(
        f"{len(failures)} GPU feature task(s) failed, so the combined table would be missing "
        f"rows while still reporting success. Refusing to aggregate a partial result.\n"
        f"  {shown}{more}\n"
        f"Fix the cause above and re-run feature extraction for this project."
    )


def _abort_on_cp_task_failures(failures: list[FeatureTaskFailure]) -> None:
    """Refuse to write the combined table when any CellProfiler timepoint failed.

    The CP stage used to log a warning per failure and continue, so the failed
    timepoints' CP columns were NaN in a table the run reported as complete (an
    out-of-memory error included). Called after the CP queue drains, before the
    per-scene tables are combined into the output file.
    """
    if not failures:
        return
    shown = "\n  ".join(
        f"scene {f.scene_id} (idx {f.scene_idx}), t={f.timepoint if f.timepoint >= 0 else 'all'}: {f.error}"
        for f in failures[:10]
    )
    more = "" if len(failures) <= 10 else f"\n  ... and {len(failures) - 10} more"
    raise RuntimeError(
        f"{len(failures)} CellProfiler measurement task(s) failed, so their CP columns would be NaN "
        f"while the run reported success. Refusing to write a partial feature table.\n"
        f"  {shown}{more}\n"
        f"Fix the cause above (or disable the failing CP measurement) and re-run feature extraction."
    )


def _run_gpu_features_flat(
    tasks: list[tuple],
    gpu_devices: list[int],
    gpu_slots_per_device: int,
    workers: int,
    prefetch: int | None,
    mem_budget_gb: float | None,
    project_root: Path | None = None,
    sink: Callable[[int, str, str, int, pd.DataFrame], None] | None = None,
) -> tuple[dict[tuple[int, str], list[pd.DataFrame]], list[FeatureTaskFailure]]:
    """Run GPU feature extraction for ALL tasks in a single flat queue.

    With ``sink``, each finished frame goes to ``sink(scene_idx, scene_id, comp_label,
    timepoint, df)`` as it arrives (the pipeline writes it to Parquet) instead of being
    kept in the returned dict, so the main process does not hold every frame.

    Each task is a tuple:
        (scene_id, scene_idx, comp_label, comp_idx, timepoint,
         raw_args, mask_args, channels, gpu_metrics, gpu,
         channel_threads, free_gpu_between_tp, mask_type,
         voxel_xy_um, voxel_z_um, source_suffix)

    Returns dict mapping (scene_idx, comp_label) -> list[DataFrame].
    """
    if not tasks:
        return GpuFeatureRunResult(results={}, failures=[])

    total_tasks = len(tasks)
    effective_workers = min(workers, max(1, total_tasks))

    # Probe memory from first task
    first = tasks[0]
    _scene_id, _si, _cl, _ci, tp0, raw_args0, mask_args0, channels0 = first[:8]
    try:
        bytes_per_tp = estimate_tp_bytes(
            raw_args0,
            mask_args0,
            tp0,
            channels0[0],
            gpu=bool(first[9]),
            n_channels=len(channels0),
            channels=channels0,
        )
    except Exception:
        bytes_per_tp = None

    # Compute inflight cap (same logic as run_feature_extraction)
    if bytes_per_tp is None:
        inflight_cap = max(1, effective_workers)
    else:
        if mem_budget_gb is not None:
            budget_bytes = int(mem_budget_gb * (1024**3))
        else:
            try:
                budget_bytes = int(0.40 * available_ram_bytes())
            except Exception:
                budget_bytes = int(8 * (1024**3))
        max_by_ram = max(1, budget_bytes // bytes_per_tp)
        user_prefetch = prefetch if prefetch is not None else 2 * max(1, effective_workers)
        inflight_cap = max(1, min(max_by_ram, user_prefetch))
    inflight_cap = max(1, min(inflight_cap, max(1, effective_workers) * 4))

    est = "unknown" if bytes_per_tp is None else f"{bytes_per_tp / 1024**3:.2f} GiB"
    sys.stderr.write(
        f"[info] Flat queue: {total_tasks} tasks, {effective_workers} workers, "
        f"inflight_cap={inflight_cap}, devices={gpu_devices}, "
        f"slots_per_device={gpu_slots_per_device}, host_peak_per_task={est}\n"
    )

    results: dict[tuple[int, str], list[pd.DataFrame]] = {}
    failures: list[FeatureTaskFailure] = []
    ctx = mp.get_context("spawn")
    submit_counter = 0
    task_idx = 0
    task_meta: dict = {}  # future -> (scene_idx, comp_label, scene_id, voxel_xy_um, voxel_z_um, source_suffix)

    pbar = tqdm(total=total_tasks, desc="Features (flat)", unit="task", smoothing=0.1, file=sys.stderr, position=0)

    # Single Manager + per-device semaphores (shared across ALL tasks), scoped to
    # the pool so it is shut down after the workers, on a raise too. Only a task
    # with gpu=True (field 9) is ever handed a semaphore -- a CPU task gets
    # device=None and gpu_semas.get(None) -- so without one there is no Manager to
    # start (see run_feature_extraction for why starting one needlessly hurts).
    needs_gpu_semas = gpu_slots_per_device > 0 and bool(gpu_devices) and any(t[9] for t in tasks)
    with (
        mp.Manager() if needs_gpu_semas else contextlib.nullcontext() as manager,
        ProcessPoolExecutor(max_workers=effective_workers, mp_context=ctx) as pool,
    ):
        gpu_semas = (
            {dev: manager.BoundedSemaphore(gpu_slots_per_device) for dev in gpu_devices} if needs_gpu_semas else {}
        )
        pending: set = set()

        def _submit_next():
            nonlocal task_idx, submit_counter
            if task_idx >= total_tasks:
                return False
            t = tasks[task_idx]
            (
                scene_id,
                scene_idx,
                comp_label,
                _comp_idx,
                timepoint,
                raw_args,
                mask_args,
                channels,
                gpu_metrics,
                gpu,
                channel_threads,
                free_gpu_between_tp,
                mask_type,
                voxel_xy_um,
                voxel_z_um,
                source_suffix,
            ) = t
            device = gpu_devices[submit_counter % len(gpu_devices)] if gpu else None
            submit_counter += 1
            task_idx += 1
            fut = pool.submit(
                process_timepoint,
                timepoint,
                raw_args,
                mask_args,
                channels,
                gpu_metrics,
                gpu,
                channel_threads,
                gpu_semas.get(device),
                free_gpu_between_tp,
                mask_type,
                device,
            )
            task_meta[fut] = (
                scene_idx,
                comp_label,
                scene_id,
                voxel_xy_um,
                voxel_z_um,
                source_suffix,
                timepoint,
            )
            pending.add(fut)
            return True

        # Fill initial window
        while len(pending) < inflight_cap:
            if not _submit_next():
                break

        # Drain with refill
        while pending:
            if is_stop_requested(project_root):
                sys.stderr.write("\n[STOP] Cancelling flat queue...\n")
                for f in pending:
                    f.cancel()
                raise StopProcessing("Stopped by user")

            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                (
                    scene_idx,
                    comp_label,
                    scene_id,
                    voxel_xy_um,
                    voxel_z_um,
                    source_suffix,
                    timepoint,
                ) = task_meta.pop(fut)
                try:
                    df = fut.result()
                except Exception as e:
                    # Recorded, not just logged. Returning only `results` made a failed
                    # task indistinguishable from a scene that legitimately has no
                    # objects, so the caller could not tell data loss from an empty
                    # scene and the run reported success (#680).
                    sys.stderr.write(f"[warn] Task failed (scene={scene_idx}, comp={comp_label}, t={timepoint}): {e}\n")
                    failures.append(
                        FeatureTaskFailure(
                            scene_idx=scene_idx,
                            scene_id=str(scene_id),
                            comp_label=str(comp_label),
                            timepoint=timepoint,
                            error=f"{type(e).__name__}: {e}",
                        )
                    )
                    df = None
                pbar.update(1)
                if df is not None:
                    df = _postprocess_gpu_df(df, scene_id, voxel_xy_um, voxel_z_um, source_suffix)
                    if sink is not None:
                        sink(scene_idx, str(scene_id), str(comp_label), int(timepoint), df)
                    else:
                        results.setdefault((scene_idx, comp_label), []).append(df)

            # Refill
            while len(pending) < inflight_cap:
                if not _submit_next():
                    break

    pbar.close()
    return GpuFeatureRunResult(results=results, failures=failures)


# ==================== NEW API BRIDGE ====================


def _copy_latest_params_csv(output_dir: Path, masks_dir: Path) -> None:
    """Copy the latest timestamped processing_parameters CSV to the features output dir.

    The configs folder may contain multiple CSVs:
      - processing_parameters.csv  (current/live)
      - processing_parameters_YYYYMMDD_HHMMSS.csv  (timestamped backups)

    Only the most recent timestamped version (the one used for the actual
    processing run) is copied.
    """
    import shutil

    # Derive project root from masks_dir (go up until we find a configs/ folder)
    project_root = masks_dir.resolve()
    while True:
        if (project_root / "configs").exists():
            break
        if project_root == project_root.parent:
            return
        project_root = project_root.parent

    configs_dir = project_root / "configs"
    if not configs_dir.exists():
        return

    # Find the latest timestamped processing_parameters CSV
    import re

    ts_pattern = re.compile(r"^processing_parameters_(\d{8}_\d{6})\.csv$")
    latest_ts = ""
    latest_file = None
    for f in configs_dir.iterdir():
        m = ts_pattern.match(f.name)
        if m and m.group(1) > latest_ts:
            latest_ts = m.group(1)
            latest_file = f

    if latest_file is None:
        # No timestamped version found; fall back to the base file
        base = configs_dir / "processing_parameters.csv"
        if base.exists():
            latest_file = base
        else:
            return

    try:
        dest = output_dir / latest_file.name
        shutil.copy2(str(latest_file), str(dest))
        sys.stderr.write(f"[info] Copied params CSV to features dir: {latest_file.name}\n")
    except Exception as e:
        sys.stderr.write(f"[warn] Failed to copy params CSV: {e}\n")


class _FeatureArgs:
    """Namespace-like class to bridge typed request to argparse args."""

    pass


def _detect_scenes(masks_dir: Path, raw_dir: Path) -> list[str]:
    """
    Detect scene subdirectories that exist in both masks and raw directories.

    Returns list of scene names (subdirectory names) that have content in both locations.
    """
    from pathlib import Path

    masks_dir = Path(masks_dir)
    raw_dir = Path(raw_dir)

    # Check if directories exist
    if not masks_dir.exists():
        sys.stderr.write(f"[warn] Masks directory does not exist: {masks_dir}\n")
        return []
    if not raw_dir.exists():
        sys.stderr.write(f"[warn] Raw directory does not exist: {raw_dir}\n")
        return []

    # Find scene subdirectories in masks_dir
    mask_scenes = set()
    mask_subdirs = [d for d in masks_dir.iterdir() if d.is_dir()]
    sys.stderr.write(f"[debug] Mask subdirs in {masks_dir}: {[d.name for d in mask_subdirs]}\n")

    for subdir in mask_subdirs:
        # Check if it has mask files (cp_masks pattern)
        mask_files = (
            list(subdir.glob("*_cp_masks*.tif")) or list(subdir.glob("*_masks*.tif")) or list(subdir.glob("*.tif"))
        )
        if mask_files:
            mask_scenes.add(subdir.name)
            sys.stderr.write(f"[debug] Found {len(mask_files)} mask files in {subdir.name}\n")

    # Find scene subdirectories in raw_dir
    raw_scenes = set()
    raw_subdirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    sys.stderr.write(f"[debug] Raw subdirs in {raw_dir}: {[d.name for d in raw_subdirs]}\n")

    for subdir in raw_subdirs:
        # Check if it has raw files
        raw_files = list(subdir.glob("*.tif"))
        if raw_files:
            raw_scenes.add(subdir.name)
            sys.stderr.write(f"[debug] Found {len(raw_files)} raw files in {subdir.name}\n")

    sys.stderr.write(f"[debug] Mask scenes: {mask_scenes}, Raw scenes: {raw_scenes}\n")

    # Return scenes that exist in both (sorted for consistent ordering)
    common_scenes = sorted(mask_scenes & raw_scenes)

    # If no common scenes found, check fallback cases
    if not common_scenes:
        sys.stderr.write("[debug] No common scenes, checking root directories for files...\n")
        # Check for files directly in the directories
        mask_root_files = (
            list(masks_dir.glob("*_cp_masks*.tif"))
            or list(masks_dir.glob("*_masks*.tif"))
            or list(masks_dir.glob("*.tif"))
        )
        raw_root_files = list(raw_dir.glob("*.tif"))
        sys.stderr.write(f"[debug] Root mask files: {len(mask_root_files)}, Root raw files: {len(raw_root_files)}\n")

        if mask_root_files and raw_root_files:
            return [""]  # Empty string means no scene subdirectory

        # Masks in scene subdirs but raw files flat in root — use mask scenes
        if mask_scenes and raw_root_files:
            sys.stderr.write(
                f"[debug] Masks in scene subdirs, raw files flat in root. Using mask scenes: {sorted(mask_scenes)}\n"
            )
            return sorted(mask_scenes)

    return common_scenes


def _find_mask_for_timepoint(masks_dir: Path, pattern: str, timepoint: int) -> Path | None:
    """Return the compartment's mask at ``timepoint`` (the file the GPU phase measured), or None.

    Resolved by the GPU reader's own ``locate_mask_file``, with no fallback patterns: when
    the compartment's pattern matched nothing, falling back to ``*_cp_masks*.tif`` measured
    another compartment's mask under this one's columns. A pattern that matches several
    files at ``timepoint`` raises ValueError.
    """
    try:
        return Path(locate_mask_file(str(masks_dir), pattern, timepoint))
    except FileNotFoundError:
        return None


def _find_raw_for_timepoint(
    raw_dir: Path, channel_idx: int, channel_name: str | None, timepoint: int
) -> tuple[Path | None, bool]:
    """Find the raw image file for a given channel and timepoint.

    Returns (path, is_channel_specific) or (None, False) if not found.
    """
    t = timepoint
    raw_patterns: list[str] = []

    # Channel INDEX patterns (C before T, T before C)
    raw_patterns.extend(
        [
            f"*C{channel_idx}_T{t:04d}*.tif",
            f"*C{channel_idx}_T{t:03d}*.tif",
            f"*C{channel_idx}_T{t:02d}*.tif",
            f"*C{channel_idx}*T{t:04d}*.tif",
            f"*C{channel_idx}*T{t:03d}*.tif",
            f"*T{t:04d}*C{channel_idx}*.tif",
            f"*T{t:03d}*C{channel_idx}*.tif",
            f"*T{t:02d}*C{channel_idx}*.tif",
        ]
    )

    # Channel NAME patterns
    if channel_name:
        raw_patterns.extend(
            [
                f"*{channel_name}*T{t:04d}*.tif",
                f"*{channel_name}*T{t:03d}*.tif",
                f"*T{t:04d}*{channel_name}*.tif",
                f"*T{t:03d}*{channel_name}*.tif",
            ]
        )

    n_channel_patterns = 8 + (4 if channel_name else 0)

    # General fallback patterns
    raw_patterns.extend(
        [
            f"*T{t:04d}*.tif",
            f"*T{t:03d}*.tif",
            f"*T{t:02d}*.tif",
        ]
    )

    for i, pattern in enumerate(raw_patterns):
        matches = list(raw_dir.glob(pattern))
        if matches:
            return matches[0], i < n_channel_patterns
    return None, False


def _load_direct(path: str) -> np.ndarray:
    """Load an image directly without caching, squeeze to 3D.

    Used by the timepoint-centric CP pipeline where each timepoint loads
    unique files. Using the global cache would accumulate all images in
    memory across timepoints, causing OOM on long runs.
    """
    import tifffile

    data = tifffile.imread(path)

    if isinstance(data, (list, tuple)):
        data = data[0] if len(data) == 1 else np.asarray(data)

    if hasattr(data, "dtype") and data.dtype == object:
        data = np.asarray(data, dtype=np.float32)

    while data.ndim > 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    return data


def _report_colocalization_pair(cp_config: CPMeasureConfig, channel_list: list[int]) -> None:
    """Say which channel pair colocalization measures, or that it cannot run."""
    if not cp_config.colocalization_enabled():
        return
    if len(channel_list) < 2:
        sys.stderr.write(
            f"[warn] Colocalization needs two channels but only {channel_list} is selected; "
            "no Correlation columns will be written. Select a second channel to measure it.\n"
        )
    else:
        sys.stderr.write(f"[info] Colocalization pair per compartment: C{channel_list[0]} x C{channel_list[1]}\n")


def _process_timepoint_cp_unified(
    timepoint: int,
    compartment_specs: list[dict],
    channel_specs: list[dict],
    raw_dir: Path,
    cp_config: CPMeasureConfig,
    cp_config_image_only: CPMeasureConfig,
    scene_id: str,
    neighbor_mask_by_tp: dict[int, dict[str, Path]],
    cp_gpu_semaphore: threading.BoundedSemaphore | None = None,
    gpu_device: int | None = None,
    clear_gpu_after_timepoint: bool = False,
) -> list[pd.DataFrame]:
    """Process ALL channel+compartment combos for a single timepoint.

    Mask-only features (sizeshape, neighbors, etc.) are computed only for
    the first channel and copied to subsequent channels' DataFrames.

    Parameters
    ----------
    compartment_specs : list[dict]
        Each dict has keys: masks_dir (Path), pattern (str), label (str).
    channel_specs : list[dict]
        Each dict has keys: idx (int), name (str | None).
    neighbor_mask_by_tp : dict[int, dict[str, Path]]
        Maps timepoint -> {compartment_label: neighbor_mask_path}.
    """

    results: list[pd.DataFrame] = []

    try:
        # Pin CuPy + PyTorch to the assigned device for this worker thread
        # so ALL GPU operations target the correct device.
        if gpu_device is not None:
            from bfs2.utils.gpu_scheduler import set_gpu_device

            set_gpu_device(gpu_device)

        # --- I/O phase: load all images (outside semaphore) ---
        masks: dict[str, np.ndarray] = {}
        neighbor_masks: dict[str, np.ndarray | None] = {}
        for comp in compartment_specs:
            mask_file = _find_mask_for_timepoint(comp["masks_dir"], comp["pattern"], timepoint)
            if mask_file is None:
                sys.stderr.write(
                    f"[warn] CP: no '{comp['label']}' mask for scene {scene_id} t={timepoint} matches "
                    f"{comp['pattern']!r} in {comp['masks_dir']}; its CP columns stay empty at this "
                    f"timepoint (no other compartment's mask is measured in its place)\n"
                )
                continue
            masks[comp["label"]] = _load_direct(str(mask_file))
            # Neighbor mask
            tp_neighbors = neighbor_mask_by_tp.get(timepoint, {})
            nf = tp_neighbors.get(comp["label"])
            neighbor_masks[comp["label"]] = _load_direct(str(nf)) if nf else None

        if not masks:
            return results

        primary_channel_idx = channel_specs[0]["idx"] if channel_specs else 0
        raw_images: dict[int, tuple[np.ndarray, bool]] = {}
        for ch in channel_specs:
            raw_file, is_ch_specific = _find_raw_for_timepoint(raw_dir, ch["idx"], ch["name"], timepoint)
            if raw_file is None:
                continue
            image = _load_direct(str(raw_file))
            # Select correct channel from multi-channel TIFF
            if not is_ch_specific and image.ndim == 4:
                if image.shape[0] > ch["idx"]:
                    image = image[ch["idx"]]
                elif image.shape[1] > ch["idx"]:
                    image = image[:, ch["idx"], :, :]
                else:
                    continue
            elif not is_ch_specific and image.ndim == 3:
                if image.shape[0] <= 10 and image.shape[0] > ch["idx"]:
                    image = image[ch["idx"]]
                    image = image[np.newaxis, :, :]
            if image.ndim == 2:
                image = image[np.newaxis, :, :]

            # If channel-specific file matching failed and we landed on a single
            # shared volume for this timepoint, process only the first requested
            # channel and skip synthetic extras (e.g., requested C=1 on a
            # single-channel TIFF set).
            if (
                not is_ch_specific
                and image.ndim == 3
                and (image.shape[0] == 1 or image.shape[0] > 10)
                and ch["idx"] != primary_channel_idx
            ):
                sys.stderr.write(
                    f"[info] single-channel TIFF set detected; ignoring requested C={ch['idx']} at t={timepoint}\n"
                )
                continue
            raw_images[ch["idx"]] = (image, is_ch_specific)

        if not raw_images:
            return results

        # Derive a display name for timing labels.
        # Multi-scene: scene_id is already the folder name (e.g. "filename_S01").
        # Single-scene ("default"): extract the file prefix from the first mask filename.
        if scene_id and scene_id != "default":
            _timing_scene = scene_id
        else:
            import re as _re

            _first_mask_file = _find_mask_for_timepoint(
                compartment_specs[0]["masks_dir"], compartment_specs[0]["pattern"], timepoint
            )
            if _first_mask_file is not None:
                _stem = _first_mask_file.stem
                _timing_scene = _re.split(r"_[Tt]\d+", _stem)[0]
            else:
                _timing_scene = scene_id

        # --- Compute phase ---
        t0 = time.perf_counter()
        from dataclasses import replace

        def _select_cp_gpu_device() -> None:
            """Bind current thread to assigned CUDA device for CP workloads."""
            if gpu_device is None:
                return
            try:
                import cupy as cp_module

                cp_module.cuda.Device(int(gpu_device)).use()
            except Exception:
                # Fallback to current/default device if explicit binding fails.
                pass

        def _measure(
            run_config: CPMeasureConfig,
            run_mask: np.ndarray,
            run_image: np.ndarray,
            run_second_mask: np.ndarray | None,
            run_timing_context: str,
            preps: dict[str, CPMaskPrep],
            run_second_image: np.ndarray | None = None,
            run_image_scale: int | None = None,
        ) -> dict[str, object]:
            # Relabel each mask once per compartment (not once per channel x run):
            # the first call creates the prep, later calls reuse it.
            if "mask" not in preps:
                preps["mask"] = prepare_cp_mask(run_mask, use_gpu=run_config.use_gpu)
            second_prep = None
            if run_second_mask is not None:
                if run_second_mask is run_mask:
                    second_prep = preps["mask"]
                else:
                    if "second" not in preps:
                        preps["second"] = prepare_cp_mask(
                            run_second_mask, use_gpu=preps["mask"].relabeled_gpu is not None
                        )
                    second_prep = preps["second"]
            return run_cp_measurements(
                mask=run_mask,
                image=run_image,
                config=run_config,
                second_image=run_second_image,
                second_mask=run_second_mask,
                timing_context=run_timing_context,
                gpu_device=gpu_device,
                mask_prep=preps["mask"],
                second_mask_prep=second_prep,
                image_norm=run_image,
                second_image_norm=run_second_image,
                image_scale=run_image_scale,
            )

        def _run_cp_with_optional_gpu_slot(
            *,
            run_config: CPMeasureConfig,
            run_mask: np.ndarray,
            run_image: np.ndarray,
            run_second_mask: np.ndarray | None,
            run_timing_context: str,
            preps: dict[str, CPMaskPrep],
            lock_gpu: bool = True,
            run_second_image: np.ndarray | None = None,
            run_image_scale: int | None = None,
        ) -> dict[str, object]:
            if not run_config.any_enabled():
                return {}

            if run_config.use_gpu:
                _select_cp_gpu_device()

            if lock_gpu and cp_gpu_semaphore is not None and run_config.use_gpu:
                t_wait = time.perf_counter()
                with cp_gpu_semaphore:
                    wait_s = time.perf_counter() - t_wait
                    if run_config.timing_logs and wait_s > 1e-3:
                        sys.stderr.write(f"[timing] CP [{run_timing_context}] wait_gpu_slot: {wait_s:.4f}s\n")
                    return _measure(
                        run_config,
                        run_mask,
                        run_image,
                        run_second_mask,
                        run_timing_context,
                        preps,
                        run_second_image,
                        run_image_scale,
                    )

            return _measure(
                run_config,
                run_mask,
                run_image,
                run_second_mask,
                run_timing_context,
                preps,
                run_second_image,
                run_image_scale,
            )

        # Normalise each channel once per timepoint (it used to be redone for every
        # compartment and every run); the normalised copy replaces the raw one. The
        # source's intensity scale is kept for Costes, which searches in its steps.
        image_scales: dict[int, int] = {}
        for idx, (raw_image, is_ch_specific) in list(raw_images.items()):
            image_scales[idx] = cp_intensity_scale(raw_image)
            raw_images[idx] = (normalize_cp_image(raw_image), is_ch_specific)
        del raw_image

        # Colocalization: one channel pair per compartment -- the first two
        # selected channels -- measured in the first channel's main run.
        coloc_channel = (
            channel_specs[1]["idx"] if cp_config.colocalization_enabled() and len(channel_specs) > 1 else None
        )
        if coloc_channel is not None and coloc_channel not in raw_images:
            sys.stderr.write(
                f"[warn] colocalization: no image for C{coloc_channel} at t={timepoint}; "
                f"no Correlation columns for this timepoint\n"
            )
            coloc_channel = None

        for comp in compartment_specs:
            label = comp["label"]
            if label not in masks:
                continue
            mask = masks[label]
            neighbor_mask = neighbor_masks.get(label)
            # One relabel per compartment, shared by every channel and run below.
            preps: dict[str, CPMaskPrep] = {}

            # Track the first successfully processed channel DataFrame for this
            # compartment so mask-only columns can be copied to subsequent channels.
            first_channel_df: pd.DataFrame | None = None
            first_channel_idx: int | None = None
            mask_only_cols: list[str] = []

            for ch_i, ch in enumerate(channel_specs):
                if ch["idx"] not in raw_images:
                    continue
                image = raw_images[ch["idx"]][0]

                # First requested channel: full config; subsequent channels: image-only
                base_config = cp_config if ch_i == 0 else cp_config_image_only
                base_context = f"{_timing_scene}|T{timepoint:04d}|{label}|C{ch['idx']}"

                # Split sizeshape into its own run to avoid holding a GPU slot
                # through long CPU-heavy regionprops work in 3D. This remains
                # GPU-first because sizeshape itself still receives use_gpu=True
                # and can use GPU paths where available.
                if base_config.enable_sizeshape:
                    main_config = replace(base_config, enable_sizeshape=False)
                    sizeshape_only_config = replace(
                        base_config,
                        enable_intensity=False,
                        enable_texture=False,
                        enable_granularity=False,
                        enable_radial_distribution=False,
                        enable_radial_zernikes=False,
                        enable_zernike=False,
                        enable_ferret=False,
                        enable_pearson=False,
                        enable_manders=False,
                        enable_costes=False,
                        enable_rwc=False,
                        enable_coloc_overlap=False,
                        enable_overlap=False,
                        enable_neighbors=False,
                        enable_sizeshape=True,
                    )
                else:
                    main_config = base_config
                    sizeshape_only_config = None

                cp_results: dict[str, object] = {}
                pair_channel = coloc_channel if ch_i == 0 else None

                if main_config.any_enabled():
                    needs_second_mask = main_config.enable_neighbors or main_config.enable_overlap
                    second_mask = (neighbor_mask if neighbor_mask is not None else mask) if needs_second_mask else None
                    main_context = f"{base_context}|main" if sizeshape_only_config is not None else base_context
                    main_results = _run_cp_with_optional_gpu_slot(
                        run_config=main_config,
                        run_mask=mask,
                        run_image=image,
                        run_second_mask=second_mask,
                        run_timing_context=main_context,
                        preps=preps,
                        run_second_image=raw_images[pair_channel][0] if pair_channel is not None else None,
                        run_image_scale=image_scales[ch["idx"]],
                    )
                    cp_results.update(main_results)

                if sizeshape_only_config is not None and sizeshape_only_config.any_enabled():
                    sizeshape_context = f"{base_context}|sizeshape"
                    sizeshape_results = _run_cp_with_optional_gpu_slot(
                        run_config=sizeshape_only_config,
                        run_mask=mask,
                        run_image=image,
                        run_second_mask=None,
                        run_timing_context=sizeshape_context,
                        preps=preps,
                        lock_gpu=False,
                    )
                    for k, v in sizeshape_results.items():
                        if k.startswith("__"):
                            cp_results.setdefault(k, v)
                        else:
                            cp_results[k] = v

                # Free GPU memory between compartment×channel combos to prevent
                # accumulation across the 4-8 sequential measurements per timepoint.
                try:
                    import cupy as _cp_gc

                    _cp_gc.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

                if not cp_results:
                    continue

                cp_df = convert_cp_results_to_dataframe(
                    cp_results,
                    mask,
                    timepoint=timepoint,
                    channel=ch["idx"],
                    mask_type=label,
                    scene_id=scene_id,
                    spacing=cp_config.spacing,
                    coloc_channel=pair_channel,
                )

                if cp_df.empty:
                    continue

                if first_channel_df is None:
                    first_channel_df = cp_df
                    first_channel_idx = ch["idx"]
                    # Identify mask-only columns: sizeshape, neighbors, overlap, zernike, ferret.
                    # These have the first channel suffix but are mask-only.
                    first_suffix = f"_C{first_channel_idx}_{label}"
                    mask_only_prefixes = (
                        "cp_Area",
                        "cp_Compactness",
                        "cp_Eccentricity",
                        "cp_Equivalent",
                        "cp_Euler",
                        "cp_Extent",
                        "cp_FormFactor",
                        "cp_MajorAxisLength",
                        "cp_MaxFeret",
                        "cp_MaximumRadius",
                        "cp_MeanRadius",
                        "cp_MedianRadius",
                        "cp_MinFeret",
                        "cp_MinorAxisLength",
                        "cp_Neighbors",
                        "cp_NumberOf",
                        "cp_Orientation",
                        "cp_Overlap",
                        "cp_Perimeter",
                        "cp_Solidity",
                        "cp_Zernike",
                        "cp_SurfaceArea",
                        "cp_Volume",
                        "cp_Sphericity",
                        "cp_Center",
                        "cp_BoundingBox",
                        "cp_Spatial",
                        "cp_Convex",
                        "cp_Inertia",
                        "cp_InertiaTensor",
                        "cp_NeighborLabelIDs",
                        "cp_FirstClosest",
                        "cp_SecondClosest",
                        "cp_AngleBetweenNeighbors",
                        "cp_PercentTouching",
                    )
                    mask_only_cols = [
                        c
                        for c in cp_df.columns
                        if c.endswith(first_suffix) and any(c.startswith(p) for p in mask_only_prefixes)
                    ]
                elif first_channel_df is not None and mask_only_cols and first_channel_idx is not None:
                    # Copy mask-only columns from the first channel, renaming
                    # the suffix to match this channel.  Build all at once to
                    # avoid DataFrame fragmentation warnings.
                    first_suffix = f"_C{first_channel_idx}_{label}"
                    this_suffix = f"_C{ch['idx']}_{label}"
                    # Map renamed target column -> source column, skipping any
                    # that already exist on this channel's DataFrame.
                    col_map = {
                        col.replace(first_suffix, this_suffix): col
                        for col in mask_only_cols
                        if col.replace(first_suffix, this_suffix) not in cp_df.columns
                    }
                    if col_map:
                        # Align mask-only values by (timepoint, object_id) rather
                        # than positional row order. Channel DataFrames share the
                        # same mask but are built independently, so their row
                        # ordering is not guaranteed to match; a positional copy
                        # would silently assign one object's morphology to
                        # another. timepoint is constant within this loop, so
                        # object_id is the unique per-object key here.
                        src = first_channel_df.set_index("object_id")
                        aligned = src.reindex(cp_df["object_id"].to_numpy())
                        new_cols = {new_col: aligned[src_col].to_numpy() for new_col, src_col in col_map.items()}
                        cp_df = pd.concat([cp_df, pd.DataFrame(new_cols, index=cp_df.index)], axis=1)

                results.append(cp_df)

        # Free host memory: discard the large image arrays now that
        # measurements are done.  These are local to this call so they'd
        # be GC'd on return, but deleting early keeps peak RSS lower when
        # multiple worker threads overlap.
        del masks, neighbor_masks, raw_images
        import gc

        gc.collect()

        # Per-timepoint GPU cleanup: always free the CuPy memory pool to prevent
        # accumulation across scenes (pool retains blocks even after del).
        if gpu_device is not None:
            try:
                import cupy as cp_module

                cp_module.cuda.Device(int(gpu_device)).use()
            except Exception:
                pass
        _cleanup_cp_gpu_resources()

        sys.stderr.write(f"[timing] CP unified {_timing_scene}|T{timepoint}: {time.perf_counter() - t0:.2f}s\n")

    except Exception as e:
        # Re-raised, not swallowed: returning [] here made a failed timepoint (an
        # out-of-memory error included) indistinguishable from one with no objects,
        # so its CP columns went NaN while the run reported success. The caller
        # records the failure and refuses to write the combined table.
        import logging

        logging.getLogger(__name__).error(f"CellProfiler measurement failed for {scene_id} T{timepoint}: {e}")
        raise

    return results


def _run_cp_parallel(
    compartment_specs: list[dict],
    channel_specs: list[dict],
    raw_dir: Path,
    output_file: Path,
    cp_config: CPMeasureConfig,
    scene_id: str,
    t_start: int | None = None,
    t_stop: int | None = None,
    neighbor_masks_dirs: dict[str, Path | None] | None = None,
    neighbor_mask_pattern: str = "",
    cp_gpu_slots: int | None = None,
    gpu_devices: list[int] | None = None,
    clear_gpu_between_timepoints: bool = False,
    gpu_auto_tune: bool = True,
) -> None:
    """Run CP measurements for all timepoints in parallel (timepoint-centric).

    Each timepoint processes all channel+compartment combos, with optional
    GPU slot limiting applied around GPU-using CP calls.

    Parameters
    ----------
    compartment_specs : list[dict]
        Each dict: {masks_dir, pattern, label}.
    channel_specs : list[dict]
        Each dict: {idx, name}.
    neighbor_masks_dirs : dict[str, Path | None]
        Maps compartment label -> neighbor masks directory.
    cp_gpu_slots : int | None
        Max concurrent CP GPU users per device. If None, uses module default.
    gpu_devices : list[int] | None
        CUDA device IDs to schedule CP jobs across.
    clear_gpu_between_timepoints : bool
        If True, free CuPy pools after each completed CP timepoint job.
    """
    if not _HAS_CP_WRAPPER:
        sys.stderr.write("[warn] CP wrapper not available, skipping CP measurements\n")
        return

    # Discover all timepoints from mask files of the first compartment
    first_comp = compartment_specs[0]
    mask_files = sorted(
        list(first_comp["masks_dir"].glob(first_comp["pattern"]))
        or list(first_comp["masks_dir"].glob("*_cp_masks*.tif"))
        or list(first_comp["masks_dir"].glob("*_masks*.tif"))
        or list(first_comp["masks_dir"].glob("*.tif"))
    )
    timepoints = []
    for mf in mask_files:
        tp = _extract_timepoint_from_filename(mf.name)
        if tp is not None:
            if t_start is not None and tp < t_start:
                continue
            if t_stop is not None and tp > t_stop:
                continue
            timepoints.append(tp)
    timepoints = sorted(set(timepoints))

    if not timepoints:
        sys.stderr.write(f"[warn] No mask timepoints found in {first_comp['masks_dir']}\n")
        return

    # Build neighbor mask lookup: timepoint -> {compartment_label: Path}
    neighbor_mask_by_tp: dict[int, dict[str, Path]] = {}
    if neighbor_masks_dirs and neighbor_mask_pattern:
        for comp_label, ndir in (neighbor_masks_dirs or {}).items():
            if ndir and ndir.exists():
                for nf in sorted(ndir.glob(neighbor_mask_pattern)):
                    tp = _extract_timepoint_from_filename(nf.name)
                    if tp is not None:
                        neighbor_mask_by_tp.setdefault(tp, {})[comp_label] = nf

    # Create image-only config variant (mask-only measurements skipped for 2nd+ channel)
    cp_config_image_only = cp_config.make_image_only_variant()

    n_combos = len(compartment_specs) * len(channel_specs)
    sys.stderr.write(
        f"[info] Running CP measurements: {len(timepoints)} timepoints × "
        f"{n_combos} channel+compartment combos (timepoint-centric)\n"
    )

    # Process timepoints in parallel with ThreadPoolExecutor
    # Threads share GPU context; GIL released during CuPy kernels
    n_workers = min(4, len(timepoints))
    cp_gpu_devices = _normalize_gpu_devices(gpu_devices, fallback=0)
    requested_slots = _DEFAULT_CP_GPU_SLOTS if cp_gpu_slots is None else max(0, int(cp_gpu_slots))
    slots_per_device = requested_slots if cp_config.use_gpu else 0
    if cp_config.use_gpu and slots_per_device > 0 and gpu_auto_tune:
        sample_mask_path = mask_files[0] if mask_files else None
        workers_per_device = max(1, math.ceil(n_workers / max(1, len(cp_gpu_devices))))
        slots_per_device = _autotune_cp_gpu_slots(
            requested_slots=slots_per_device,
            n_workers=workers_per_device,
            sample_mask_path=sample_mask_path,
        )
    cp_gpu_semaphores = (
        {dev: threading.BoundedSemaphore(slots_per_device) for dev in cp_gpu_devices} if slots_per_device > 0 else {}
    )
    sys.stderr.write(
        f"[info] CP runtime config: devices={cp_gpu_devices}, "
        f"gpu_slots_per_device={slots_per_device}, "
        f"total_gpu_slots={slots_per_device * len(cp_gpu_devices)}, workers={n_workers}, "
        f"clear_cache={bool(clear_gpu_between_timepoints)}\n"
    )
    all_dfs: list[pd.DataFrame] = []

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {}
        for submit_idx, tp in enumerate(timepoints):
            assigned_device = cp_gpu_devices[submit_idx % len(cp_gpu_devices)] if cp_config.use_gpu else None
            fut = executor.submit(
                _process_timepoint_cp_unified,
                tp,
                compartment_specs,
                channel_specs,
                raw_dir,
                cp_config,
                cp_config_image_only,
                scene_id,
                neighbor_mask_by_tp,
                cp_gpu_semaphores.get(assigned_device),
                assigned_device,
                clear_gpu_between_timepoints,
            )
            futures[fut] = tp

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="CP measurements",
            file=sys.stderr,
        ):
            tp = futures[future]
            try:
                tp_dfs = future.result()
                all_dfs.extend(tp_dfs)
            except Exception as e:
                sys.stderr.write(f"[warn] CP failed for T{tp}: {e}\n")

    # Final CP GPU cleanup once per scene across all scheduled devices.
    if cp_config.use_gpu:
        for dev in cp_gpu_devices:
            try:
                import cupy as cp_module

                cp_module.cuda.Device(int(dev)).use()
            except Exception:
                pass
            _cleanup_cp_gpu_resources()
    else:
        _cleanup_cp_gpu_resources()

    if not all_dfs:
        sys.stderr.write("[warn] No CP measurements computed\n")
        return

    # Single bulk concatenate
    cp_df = pd.concat(all_dfs, ignore_index=True)
    cp_df = cp_df.drop(columns=["cp_channel", "cp_mask_type"], errors="ignore")
    cp_key_cols = ["scene_id", "timepoint", "object_id"] if "scene_id" in cp_df.columns else ["timepoint", "object_id"]
    cp_rows_before = len(cp_df)
    cp_df = _coalesce_duplicate_rows_by_keys(cp_df, cp_key_cols)
    if len(cp_df) != cp_rows_before:
        sys.stderr.write(
            f"[info] Coalesced CP duplicate rows: {cp_rows_before} -> {len(cp_df)} on keys {cp_key_cols}\n"
        )
    sys.stderr.write(f"[info] Computed {len(cp_df)} CP measurement rows\n")
    _assert_no_duplicate_rows_by_keys(cp_df, cp_key_cols, "CP results aggregate")

    # Merge with existing GPU features CSV
    if safe_path_exists(output_file):
        try:
            full_df = pd.read_csv(win_safe_path(output_file))
            merge_keys = ["timepoint", "object_id"]
            has_scene_id = "scene_id" in full_df.columns and "scene_id" in cp_df.columns
            if has_scene_id:
                merge_keys = ["scene_id", "timepoint", "object_id"]

            for key in merge_keys:
                if key in full_df.columns:
                    full_df[key] = full_df[key].astype(str)
                if key in cp_df.columns:
                    cp_df[key] = cp_df[key].astype(str)

            # Defensively collapse any existing duplicate keys in both frames
            # to prevent left-merge row multiplication.
            full_rows_before = len(full_df)
            cp_rows_before = len(cp_df)
            full_df = _coalesce_duplicate_rows_by_keys(full_df, merge_keys)
            cp_df = _coalesce_duplicate_rows_by_keys(cp_df, merge_keys)
            if len(full_df) != full_rows_before:
                sys.stderr.write(
                    f"[warn] Coalesced existing feature duplicates: {full_rows_before} -> {len(full_df)} "
                    f"on keys {merge_keys}\n"
                )
            if len(cp_df) != cp_rows_before:
                sys.stderr.write(
                    f"[info] Coalesced CP duplicates before merge: {cp_rows_before} -> {len(cp_df)} "
                    f"on keys {merge_keys}\n"
                )

            if has_scene_id:
                current_scene_mask = full_df["scene_id"] == scene_id
                current_scene_df = full_df[current_scene_mask].copy()
                other_scenes_df = full_df[~current_scene_mask].copy()

                # Drop ALL cp_ columns for this scene (we're replacing them all at once)
                cp_cols = [c for c in current_scene_df.columns if c.startswith("cp_")]
                if cp_cols:
                    current_scene_df = current_scene_df.drop(columns=cp_cols)

                current_scene_df = current_scene_df.merge(cp_df, on=merge_keys, how="left")
                # Safety net: if any duplicate keys slipped through, coalesce now.
                current_rows_before = len(current_scene_df)
                current_scene_df = _coalesce_duplicate_rows_by_keys(current_scene_df, merge_keys)
                if len(current_scene_df) != current_rows_before:
                    sys.stderr.write(
                        f"[warn] Coalesced post-merge current-scene duplicates: {current_rows_before} -> {len(current_scene_df)} "
                        f"on keys {merge_keys}\n"
                    )
                _assert_no_duplicate_rows_by_keys(current_scene_df, merge_keys, "CP merge current scene")

                # Align columns between scenes
                all_cp_cols = sorted(
                    {c for c in current_scene_df.columns if c.startswith("cp_")}
                    | {c for c in other_scenes_df.columns if c.startswith("cp_")}
                )

                def _append_missing_cp_columns(df: pd.DataFrame) -> pd.DataFrame:
                    missing = [c for c in all_cp_cols if c not in df.columns]
                    if not missing:
                        return df
                    missing_df = pd.DataFrame(np.nan, index=df.index, columns=missing)
                    return pd.concat([df, missing_df], axis=1)

                current_scene_df = _append_missing_cp_columns(current_scene_df)
                other_scenes_df = _append_missing_cp_columns(other_scenes_df)

                if current_scene_df.empty:
                    merged_df = other_scenes_df
                elif other_scenes_df.empty:
                    merged_df = current_scene_df
                else:
                    merged_df = pd.concat([current_scene_df, other_scenes_df], ignore_index=True)
                _assert_no_duplicate_rows_by_keys(merged_df, merge_keys, "CP merge combined scenes")
            else:
                cp_cols = [c for c in full_df.columns if c.startswith("cp_")]
                if cp_cols:
                    full_df = full_df.drop(columns=cp_cols)
                merged_df = full_df.merge(cp_df, on=merge_keys, how="left")
                merged_rows_before = len(merged_df)
                merged_df = _coalesce_duplicate_rows_by_keys(merged_df, merge_keys)
                if len(merged_df) != merged_rows_before:
                    sys.stderr.write(
                        f"[warn] Coalesced post-merge duplicates: {merged_rows_before} -> {len(merged_df)} "
                        f"on keys {merge_keys}\n"
                    )
                _assert_no_duplicate_rows_by_keys(merged_df, merge_keys, "CP merge output")

            # Restore numeric types for integer columns before sorting
            for key in ["object_id", "timepoint"]:
                if key in merged_df.columns:
                    merged_df[key] = pd.to_numeric(merged_df[key], errors="coerce").astype("int32")
            merged_df = merged_df.sort_values(by=merge_keys).reset_index(drop=True)
            _write_feature_csv(merged_df, win_safe_path(output_file), index=False)
            sys.stderr.write(f"[info] Merged CP measurements for {scene_id} into {output_file}\n")

        except Exception as e:
            cp_output = output_file.parent / f"cp_features_{scene_id}.csv"
            _write_feature_csv(cp_df, win_safe_path(cp_output), index=False)
            sys.stderr.write(f"[warn] Merge failed ({e}), saved CP results to {cp_output}\n")
    else:
        cp_output = output_file.parent / f"cp_features_{scene_id}.csv"
        _write_feature_csv(cp_df, win_safe_path(cp_output), index=False)
        sys.stderr.write(f"[info] Saved CP measurements to {cp_output}\n")


def _map_neighbor_method(display_value: str) -> str:
    """Map UI display value to cp_measure neighbor distance_method parameter."""
    mapping = {
        "Adjacent (touching)": "adjacent",
        "Expand by pixels": "expand",
        "Within distance": "within",
    }
    return mapping.get(str(display_value), "adjacent")


def _emit_separate_compartment_tables(
    output_file: Path,
    compartments: list[dict],
    params: dict,
) -> list[Path]:
    """Sidecar emitter: write one CSV per compartment, grouped by ``_{label}`` column suffix.

    Mirrors the existing ``split_by_scene`` post-hoc splitter. No-op unless
    ``feat_compartment_encoding`` selects "Separate tables per compartment".
    Does NOT modify ``output_file`` (the canonical column-prefixed table is always
    written). Returns the list of written sidecar Paths.
    """
    enc = str(get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"))
    out: list[Path] = []
    if "separate" not in enc.lower() or not safe_path_exists(output_file):
        return out
    full_df = pd.read_csv(win_safe_path(output_file))
    id_cols = [c for c in ("scene_id", "timepoint", "object_id", "track_id") if c in full_df.columns]
    for label in sorted({c["label"] for c in compartments}):
        comp_cols = [c for c in full_df.columns if c not in id_cols and (c.endswith(f"_{label}") or f"_{label}_" in c)]
        if not comp_cols:
            continue
        comp_csv = output_file.with_name(f"{output_file.stem}_{label}.csv")
        _write_feature_csv(full_df[id_cols + comp_cols], win_safe_path(comp_csv), index=False)
        out.append(comp_csv)
        sys.stderr.write(
            f"[info] Separate compartment table '{label}': {len(comp_cols)} feature cols -> {comp_csv.name}\n"
        )
    return out


def read_existing_scene_timepoints(output_file) -> set[tuple[str, int]]:
    """Distinct ``(scene_id, timepoint)`` pairs already present in a features CSV.

    Backs ``feat_skip_if_exists``. The CSV holds one row per **object**, so it is
    millions of rows for a few hundred distinct pairs; the previous
    ``DataFrame.iterrows()`` built a pandas Series per row and was ~300x slower
    than deduplicating and zipping the two columns.

    ``scene_id`` is read as text. Left to infer, pandas parses the scene labels
    ``001`` and ``1`` as the same number, so the returned keys would collide and a
    timepoint measured in one scene would be skipped in the other.

    Returns an empty set (and writes a warning) when the file can't be read or
    lacks the key columns — the caller then reprocesses everything, which is
    correct-but-slow rather than silently skipping real work.
    """
    try:
        df = pd.read_csv(
            win_safe_path(output_file),
            usecols=["scene_id", "timepoint"],
            dtype={"scene_id": "string"},
        )
        # ``astype(int)`` truncates, so a corrupt ``1.5`` became the key T1 and the
        # run skipped a timepoint that had never been measured. Coerce first and
        # keep only whole numbers; anything else is not a timepoint this pipeline
        # ever wrote, so dropping it re-measures (correct-but-slow) instead.
        timepoints = pd.to_numeric(df["timepoint"], errors="coerce")
        keep = df["scene_id"].notna() & timepoints.notna() & timepoints.mod(1).eq(0)
        keys = pd.DataFrame(
            {"scene_id": df.loc[keep, "scene_id"].astype(str), "timepoint": timepoints[keep].astype(int)}
        ).drop_duplicates()
        return set(zip(keys["scene_id"], keys["timepoint"], strict=True))
    except Exception as e:  # noqa: BLE001 - a bad cache must not abort the run
        sys.stderr.write(
            f"[warn] Could not read existing features CSV for the feat_skip_if_exists check: "
            f"{output_file}: {e}. Every (scene_id, timepoint) pair will be re-measured this run "
            f"(correct, just slower). To restore skipping, make that CSV readable with "
            f"'scene_id' and 'timepoint' columns, or set feat_skip_if_exists=False to stop "
            f"attempting the check.\n"
        )
        return set()


def structure_segmented_root(masks_dir: Path) -> Path:
    """The project's ``segmented/`` folder, where structure masks live, for the masks being measured.

    The compartment masks may be ``segmented/<masks>`` or tracked ones,
    ``tracked/<masks>_tracked``; ``masks_dir.parent`` is only right for the first.
    """
    masks_dir = Path(masks_dir)
    for folder in (masks_dir, *masks_dir.parents):
        if folder.name in ("segmented", "tracked"):
            return folder.parent / "segmented"
    return masks_dir.parent


def structure_table_path(output_file, method: str, channel: int) -> Path:
    """Per-structure-object table of one engine/level and channel, beside the main features table."""
    output_file = Path(output_file)
    return output_file.with_name(f"{output_file.stem}_structure_{method}_C{int(channel)}.csv")


def _write_structure_table(path: Path, new_df: pd.DataFrame, measured: set[tuple[str, int]], retain: bool) -> None:
    """Write one structure table, keeping rows of timepoints not measured this run when ``retain``."""
    if retain and safe_path_exists(path):
        try:
            old_df = pd.read_csv(win_safe_path(path), dtype={"scene_id": "string"})
        except Exception as e:
            # Writing only this run's rows would drop (or, with none, delete) the rows skip-if-exists keeps.
            raise RuntimeError(
                f"Could not read existing {Path(path).name} to keep its skipped rows; left as is: {e}"
            ) from e
        keep = [
            (str(sc), int(tp)) not in measured for sc, tp in zip(old_df["scene_id"], old_df["timepoint"], strict=True)
        ]
        new_df = pd.concat([old_df[keep], new_df], ignore_index=True)
    if new_df.empty:
        if safe_path_exists(path):
            Path(win_safe_path(path)).unlink()
            sys.stderr.write(f"[info] Structure objects: none -> removed stale {Path(path).name}\n")
        return
    # Engines share one frame, and retained rows come from older tables: track columns an untracked engine
    # (MegaSeg) never had values in are dropped from the final table, whichever side brought them.
    untracked = [c for c in ("track_id", "lineage_id") if c in new_df.columns and new_df[c].isna().all()]
    new_df = new_df.drop(columns=untracked).sort_values(["scene_id", "timepoint", "object_id"], ignore_index=True)
    _write_feature_csv(new_df, win_safe_path(path), index=False)
    sys.stderr.write(f"[info] Structure objects: {len(new_df)} rows -> {Path(path).name}\n")


def write_structure_object_tables(
    output_file, objects: pd.DataFrame, measured: set[tuple[str, int]], *, retain_existing: bool
) -> list[Path]:
    """Write one per-structure-object table per engine/level and channel.

    Each table is shaped like the nuclei table: keyed ``scene_id, timepoint,
    object_id`` (``object_id`` = the structure's instance label, the id its
    tracking LUT uses), with ``parent_<compartment>_id`` linking every row to the
    enclosing nucleus/cell. That lets classification and the Data Viewer take a
    structure table like any other object table.

    For the ``(scene_id, timepoint)`` pairs in ``measured``, rows are replaced
    (with ``retain_existing``, others survive) in every existing structure table,
    including ones this run produced no rows for; a table left empty is removed.
    """
    output_file = Path(output_file)
    frames: dict[Path, pd.DataFrame] = {}
    if not objects.empty:
        for (method, channel), grp in objects.groupby(["method", "channel"], sort=True):
            frames[structure_table_path(output_file, str(method), int(channel))] = grp.drop(
                columns=["method", "channel"]
            ).rename(columns={"structure_id": "object_id"})
    from bfs2.features.structure_features import STRUCTURE_MASK_SUFFIXES

    # Only real structure tables: a per-scene split whose scene name happens to fit the
    # glob must not be reconciled (or deleted) as one.
    table_re = re.compile(
        rf"^{re.escape(output_file.stem)}_structure_({'|'.join(map(re.escape, STRUCTURE_MASK_SUFFIXES))})_C\d+\.csv$"
    )
    for existing in output_file.parent.glob(f"{output_file.stem}_structure_*_C*.csv"):
        if table_re.match(existing.name):
            frames.setdefault(existing, pd.DataFrame())
    # One combined table from earlier builds of this feature: superseded by the split tables.
    legacy = output_file.with_name(f"{output_file.stem}_structure_objects.csv")
    if safe_path_exists(legacy):
        Path(win_safe_path(legacy)).unlink()
    for path, frame in sorted(frames.items()):
        _write_structure_table(path, frame, measured, retain_existing)
    return [p for p in sorted(frames) if safe_path_exists(p)]


def write_nellie_feature_tables(output_file, scenes: list[tuple[str, list[Path]]]) -> list[Path]:
    """Write ``<features>_nellie_<level>.csv`` for every level any scene has; remove stale ones.

    ``scenes`` pairs each scene id with its structure folders in priority order.
    """
    from bfs2.features.structure_features import collect_nellie_feature_tables
    from bfs2.segmentation.structure_segmentation import NELLIE_FEATURE_LEVELS

    output_file = Path(output_file)
    by_level: dict[str, list[pd.DataFrame]] = {}
    for scene, dirs in scenes:
        for level, table in collect_nellie_feature_tables(dirs, scene).items():
            by_level.setdefault(level, []).append(table)
    written: list[Path] = []
    for level in NELLIE_FEATURE_LEVELS:
        path = output_file.with_name(f"{output_file.stem}_nellie_{level}.csv")
        if level in by_level:
            table = pd.concat(by_level[level], ignore_index=True)
            _write_feature_csv(table, win_safe_path(path), index=False)
            sys.stderr.write(f"[info] Nellie {level}: {len(table)} rows -> {path.name}\n")
            written.append(path)
        elif safe_path_exists(path):
            Path(win_safe_path(path)).unlink()
    return written


def merge_retained_feature_rows(output_file, new_df: pd.DataFrame) -> pd.DataFrame:
    """Rows already in ``output_file`` plus ``new_df``, newly measured rows winning.

    ``feat_skip_if_exists`` drops the already-measured ``(scene_id, timepoint)``
    pairs from the task list, so the final assembly holds only the pairs that were
    (re)measured this run. Writing that straight over ``output_file`` deleted every
    row the previous run had produced — a partial rerun that added one timepoint
    left a CSV containing *only* that timepoint.

    Rows are de-duplicated on ``(scene_id, timepoint, object_id)`` with the new row
    kept, so re-measuring a pair replaces it instead of doubling it.

    ``scene_id`` is read and compared as text, never as a number: pandas parses the
    scene labels ``001`` and ``1`` as the same value, which made the de-duplication
    key collapse rows belonging to *different* scenes and silently discard them.

    Returns ``new_df`` unchanged when the existing table cannot be read: losing the
    older rows is bad, but writing nothing at all is worse.
    """
    if not safe_path_exists(output_file):
        return new_df
    try:
        old_df = pd.read_csv(win_safe_path(output_file), dtype={"scene_id": "string"})
    except Exception as e:  # noqa: BLE001 - an unreadable prior table must not abort the run
        sys.stderr.write(
            f"[warn] Could not read existing features CSV to preserve skipped rows: {e}. "
            f"Writing only the rows measured this run; re-run with feat_skip_if_exists=False "
            f"to rebuild the full table.\n"
        )
        return new_df
    if old_df.empty:
        return new_df

    combined = pd.concat([old_df, new_df], ignore_index=True)
    # Same key convention as the CP merge: scene_id only when BOTH tables carry it.
    # A partial key would collapse distinct objects (two scenes both have object 1),
    # so anything less than the full key means "concatenate, de-duplicate nothing".
    old_cols, new_cols = set(old_df.columns), set(new_df.columns)
    key_cols: list[str] = []
    if {"timepoint", "object_id"} <= old_cols & new_cols and ("scene_id" in old_cols) == ("scene_id" in new_cols):
        key_cols = ["timepoint", "object_id"]
        if "scene_id" in old_cols:
            key_cols.insert(0, "scene_id")
    if key_cols:
        # Compare timepoint/object_id numerically when both tables parse as numbers
        # (int 1 vs float 1.0 must collapse) and as text otherwise. scene_id is ALWAYS
        # text: it is a label, and comparing it numerically makes "001" and "1" the
        # same key, dropping one scene's rows. Built as a separate frame so the written
        # columns keep their original dtypes.
        key_frame = {}
        for col in key_cols:
            if col == "scene_id":
                key_frame[col] = combined[col].astype(str)
                continue
            numeric = pd.to_numeric(combined[col], errors="coerce")
            key_frame[col] = numeric if numeric.notna().all() else combined[col].astype(str)
        duplicated = pd.DataFrame(key_frame).duplicated(keep="last")
        combined = combined.loc[~duplicated].reset_index(drop=True)
    sys.stderr.write(f"[info] Preserved {len(combined) - len(new_df)} previously measured row(s) from {output_file}\n")
    return combined


def _parse_mem_budget_gb(params: dict | None) -> float | None:
    """``feat_memory_limit`` as a usable GPU budget in GB, or None for "unset".

    ``feat_memory_limit`` is registered, documented and exposed in the GUI, but the GPU
    loop was called with a hardcoded ``mem_budget_gb=None``, so the configured budget
    never took effect and the stage could exceed the limit the user selected.

    Only finite positive values pass: ``float()`` accepts ``"nan"`` and ``"inf"`` and
    both survive a truthiness check, but ``_run_gpu_features_flat`` casts the budget
    with ``int()``, where they raise and abort the whole stage.
    """
    if params is None:
        return None
    try:
        candidate = float(str(params.get("feat_memory_limit", "")).strip())
    except (TypeError, ValueError):
        return None
    return candidate if math.isfinite(candidate) and candidate > 0 else None


def _read_scene_csvs(scene_csvs: list[tuple[int, Path]]) -> list[pd.DataFrame]:
    """Read every per-scene feature CSV, refusing to return a partial set.

    Each entry was appended immediately after its CSV was written, so a path that is
    missing or unreadable here means that scene's features are GONE. Both cases used to
    be swallowed -- a missing file silently, an unreadable one with a ``[warn]`` -- and
    the caller then logged ``Combined N scene(s)`` for whatever survived and exited 0.
    One observed run combined 13 of 25 scenes and reported success (#654).

    Raises ``RuntimeError`` naming the lost scenes rather than shipping a partial table.
    """
    dfs: list[pd.DataFrame] = []
    missing: list[str] = []
    unreadable: list[str] = []
    for _, csv_path in scene_csvs:
        if not safe_path_exists(csv_path):
            missing.append(str(csv_path))
            continue
        try:
            dfs.append(pd.read_csv(win_safe_path(csv_path)))
        except Exception as exc:
            unreadable.append(f"{csv_path}: {type(exc).__name__}: {exc}")
    if missing or unreadable:
        _raise_lost_scene_csvs(missing, unreadable, len(scene_csvs), len(dfs))
    return dfs


def _raise_lost_scene_csvs(missing: list[str], unreadable: list[str], n_scenes: int, n_kept: int) -> None:
    """Refuse to combine when per-scene CSVs are missing or unreadable (see _read_scene_csvs)."""
    lost = len(missing) + len(unreadable)
    detail = "\n  ".join([f"missing: {m}" for m in missing[:10]] + [f"unreadable: {u}" for u in unreadable[:10]])
    more = "" if lost <= 20 else f"\n  ... and {lost - 20} more"
    raise RuntimeError(
        f"Feature combination would drop {lost} of {n_scenes} scene(s), keeping only "
        f"{n_kept}. Per-scene CSVs are written immediately before being recorded, so a "
        f"missing or unreadable one means those features were lost -- writing the combined "
        f"table anyway would silently ship a partial result.\n  {detail}{more}\n"
        f"Check the log above for the failing scene(s), free disk space, then re-run "
        f"feature extraction for this project."
    )


def _resolve_timepoint_range(params: dict) -> tuple[int, int | None]:
    """Resolve (t_start, t_stop) reading the registered CSV keys first.

    The CSV carries feat_all_timepoints / feat_start_tp / feat_end_tp; the
    request path feeds the bare all_timepoints / start_timepoint /
    end_timepoint names. This path previously looked only for the never-written
    feat_t_start / feat_t_stop synonyms, so the CSV range was silently ignored.
    Blank cells fall back rather than raise.
    """

    def _first(*keys, default):
        for k in keys:
            v = params.get(k)
            if v is not None and str(v).strip() != "":
                return v
        return default

    all_tp = _first("feat_all_timepoints", "all_timepoints", default=True)
    if isinstance(all_tp, str):
        all_tp = all_tp.strip().lower() in ("true", "1", "yes")
    if all_tp:
        return 0, None
    try:
        t_start = int(_first("feat_start_tp", "start_timepoint", default=0))
    except (TypeError, ValueError):
        t_start = 0
    t_stop_raw = _first("feat_end_tp", "end_timepoint", default=-1)
    if str(t_stop_raw).strip().lower() in ("auto", "-1", "", "none"):
        return t_start, None
    try:
        return t_start, int(t_stop_raw)
    except (TypeError, ValueError):
        return t_start, None


def _dual_nuclei_channels(params: dict) -> tuple[int, int] | None:
    """(primary, secondary) nuclei channels for the dual-nuclei ratio columns, or None."""

    def _parse_channel_idx(raw: object) -> int | None:
        text = str(raw).strip().lower()
        if text in {"", "none", "null"}:
            return None
        return int(text)

    try:
        _primary_nuc_raw = params.get("nuclei_channel_index", "")
        _secondary_nuc_raw = params.get("nuclei_channel_index_secondary", "")
        _primary_nuc = _parse_channel_idx(_primary_nuc_raw)
        _secondary_nuc = _parse_channel_idx(_secondary_nuc_raw)
    except (TypeError, ValueError):
        sys.stderr.write(
            f"[warn] Invalid nuclei channel indices "
            f"(primary={_primary_nuc_raw!r}, secondary={_secondary_nuc_raw!r}); "
            "skipping dual-nuclei derived features. "
            "Use integer channel indices or -1/None for disabled.\n"
        )
        return None
    if (
        _primary_nuc is not None
        and _secondary_nuc is not None
        and _secondary_nuc >= 0
        and _secondary_nuc != _primary_nuc
    ):
        return _primary_nuc, _secondary_nuc
    return None


def _delete_scene_csvs(scene_csvs: list[tuple[int, Path]]) -> None:
    for _, _csv_path in scene_csvs:
        try:
            if safe_path_exists(_csv_path):
                Path(win_safe_path(_csv_path)).unlink()
        except Exception:
            pass


def _combine_in_memory(
    scene_csvs: list[tuple[int, Path]],
    output_file: Path,
    *,
    existing_scene_timepoints: set[tuple[str, int]],
    dual_nuclei: tuple[int, int] | None,
    split_by_scene: bool,
    compartments: list[dict],
    params: dict,
) -> tuple[int, int, list[str], list[Path], list[Path]]:
    """Combine every scene in one DataFrame (feat_skip_if_exists merges, shared scene ids).

    Returns ``(total_objects, num_features, feature_names, per_scene_files,
    per_compartment_files)``.
    """
    scene_csvs.sort(key=lambda x: x[0])
    if scene_csvs:
        _dfs = _read_scene_csvs(scene_csvs)
        if _dfs:
            _final_df = pd.concat(_dfs, ignore_index=True)
            # Skip-if-exists removed the already-measured (scene, timepoint) pairs
            # from the task list, so _final_df holds ONLY the newly measured ones.
            # Writing it straight out deleted every row the previous run produced.
            if existing_scene_timepoints:
                _final_df = merge_retained_feature_rows(output_file, _final_df)
            # Sort by scene, timepoint, object_id (numeric, not lexicographic)
            _sort_cols = [c for c in ["scene_id", "timepoint", "object_id"] if c in _final_df.columns]
            if _sort_cols:
                for _sc in ["object_id", "timepoint"]:
                    if _sc in _final_df.columns:
                        _final_df[_sc] = pd.to_numeric(_final_df[_sc], errors="coerce")
                _final_df = _final_df.sort_values(_sort_cols, ignore_index=True)

            if dual_nuclei is not None:
                try:
                    from bfs2.features.dual_nuclei import append_dual_nuclei_ratio_features

                    append_dual_nuclei_ratio_features(_final_df, dual_nuclei[0], dual_nuclei[1])
                except Exception as _dn_err:
                    sys.stderr.write(f"[warn] Dual nuclei derived features failed: {_dn_err}\n")

            _write_feature_csv(_final_df, win_safe_path(output_file), index=False)
            sys.stderr.write(f"[info] Combined {len(_dfs)} scene(s) -> {len(_final_df)} rows in {output_file.name}\n")
        _delete_scene_csvs(scene_csvs)

    # Split output by scene if requested
    per_scene_files: list[Path] = []
    if split_by_scene and safe_path_exists(output_file):
        try:
            full_df = pd.read_csv(win_safe_path(output_file))
            if "scene_id" in full_df.columns:
                import re as _re

                scene_groups = full_df.groupby("scene_id", sort=True)
                for scene_name, scene_df in scene_groups:
                    safe_scene = _re.sub(r'[<>:"/\\|?*]+', "_", str(scene_name)).strip(" .")
                    safe_scene = safe_scene or "scene"
                    scene_csv = output_file.with_name(f"{output_file.stem}_{safe_scene}.csv")
                    _write_feature_csv(scene_df, win_safe_path(scene_csv), index=False)
                    per_scene_files.append(scene_csv)
                    sys.stderr.write(f"[info] Split scene '{scene_name}': {len(scene_df)} rows -> {scene_csv.name}\n")
        except Exception as e:
            sys.stderr.write(f"[warn] Failed to split output by scene: {e}\n")

    # Emit per-compartment sidecar tables if requested (no-op at default encoding)
    per_compartment_files: list[Path] = []
    try:
        per_compartment_files = _emit_separate_compartment_tables(output_file, compartments, params)
    except Exception as e:
        sys.stderr.write(f"[warn] Failed to emit separate compartment tables: {e}\n")

    # Read final output to get statistics
    if safe_path_exists(output_file):
        df = pd.read_csv(win_safe_path(output_file), nrows=100)  # Sample for stats
        feature_names = [c for c in df.columns if c.startswith("gpu_")]
        num_features = len(feature_names)

        # Get full count
        with open(win_safe_path(output_file)) as f:
            total_objects = sum(1 for _ in f) - 1  # Subtract header
    else:
        total_objects = 0
        num_features = 0
        feature_names = []

    return total_objects, num_features, feature_names, per_scene_files, per_compartment_files


def _load_plate_metadata_param(params: dict) -> pd.DataFrame | None:
    """The plate metadata ``feat_plate_*`` asks for, read before any scene is measured.

    Read up front so a wrong path or a malformed table fails in seconds, not after
    the whole plate has been measured.
    """
    sites = str(params.get("feat_plate_metadata_csv") or "").strip()
    annotations = str(params.get("feat_plate_annotations") or "").strip()
    if annotations and not sites:
        raise ValueError(
            "feat_plate_annotations is set but feat_plate_metadata_csv is empty: the perturbation table is "
            "joined by plate and well, which only the site table gives each scene."
        )
    if not sites:
        return None
    from bfs2.io.plate_metadata import load_plate_metadata

    columns = [c for c in str(params.get("feat_plate_annotation_columns") or "").split(",") if c.strip()]
    return load_plate_metadata(sites, annotations or None, columns)


def _check_plate_scenes(plate_metadata: pd.DataFrame, scenes: list[str], sites_path: str) -> None:
    """Fail before measuring when the site table names none of the scenes; warn when it misses some."""
    known = set(plate_metadata["scene_id"].astype(str))
    missing = [s for s in scenes if s not in known]
    if missing and len(missing) == len(scenes):
        raise ValueError(
            f"None of the {len(scenes)} scenes to measure (e.g. {missing[:3]}) is in the site table "
            f"{sites_path} (e.g. {sorted(known)[:3]}). Point feat_plate_metadata_csv at the table "
            "written for these scenes."
        )
    if missing:
        sys.stderr.write(
            f"[warn] {len(missing)} of {len(scenes)} scenes are not in the site table {sites_path} "
            f"(e.g. {missing[:3]}); their objects will have no plate metadata.\n"
        )


def _feature_table_scene_ids(path: Path) -> list[str]:
    """Distinct ``scene_id`` values of a features CSV, parquet or HDF5 table; empty when it has no such column."""
    safe = win_safe_path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        if "scene_id" not in pq.read_schema(safe).names:
            return []
        column = pd.read_parquet(safe, columns=["scene_id"])["scene_id"]
    elif path.suffix.lower() == ".h5":
        # api.run_features writes a fixed-format table under the key "features", which reads whole.
        table = pd.read_hdf(safe, key="features")
        if "scene_id" not in table.columns:
            return []
        column = table["scene_id"]
    else:
        if "scene_id" not in pd.read_csv(safe, nrows=0).columns:
            return []
        column = pd.read_csv(safe, usecols=["scene_id"], dtype=str)["scene_id"]
    return sorted({str(v) for v in column.dropna()})


def write_batch_metadata_table(output_file: Path, *, header_timeout_s: float = 10.0) -> Path | None:
    """Write the per-scene batch metadata of a finished features table to ``batch_metadata.csv`` beside it.

    Opt-in (``feat_write_batch_metadata``). :func:`bfs2.api.run_features` calls it after writing the
    run's manifest, which supplies the BFS version and config hash of the run that wrote the table.
    The harvest (:mod:`bfs2.io.batch_metadata`) reads the project's file lists, run manifests and
    each source file's header (never pixel data), and the header read can wait ``header_timeout_s``
    per file on a share. Each value's source is in the file's ``Metadata__source_*`` columns. A
    failure is logged as a WARNING and returns None; it never fails the stage, whose features
    table is already written.
    """
    from bfs2.io.batch_metadata import harvest_project_metadata

    features_dir = output_file.parent
    root = features_dir.parent if features_dir.name == "features" else features_dir
    target = features_dir / BATCH_METADATA_CSV
    try:
        harvested = harvest_project_metadata(
            root, _feature_table_scene_ids(output_file), features_file=output_file, header_timeout_s=header_timeout_s
        )
        harvested.to_frame().to_csv(win_safe_path(target), index=False, encoding="utf-8", lineterminator="\n")
    except Exception as exc:  # noqa: BLE001 - the features table is already written
        logger.warning("Could not write %s for %s: %s", target, output_file.name, exc)
        return None
    sys.stderr.write(f"[info] Wrote batch metadata for {len(harvested.scenes)} scene(s) to {target}\n")
    return target


def run_feature_extraction_pipeline(
    masks_dir: Path,
    raw_dir: Path,
    output_dir: Path,
    channels: list[str],
    measurements: list[str] | None = None,
    use_gpu: bool = True,
    batch_size: int = 32,
    progress_callback=None,
    params: dict | None = None,
) -> dict:
    """
    Bridge function for the new typed API.

    This function adapts the existing run_feature_extraction function to work
    with the new bfs2.api interface. Processes each scene subdirectory separately
    and includes scene_id in the output.

    Parameters
    ----------
    masks_dir : Path
        Directory containing segmentation masks
    raw_dir : Path
        Directory containing raw/preprocessed images
    output_dir : Path
        Output directory for features
    channels : list[str]
        List of channel names to extract features from
    measurements : list[str], optional
        List of measurements to compute (intensity, shape, texture)
    use_gpu : bool
        Use GPU acceleration
    batch_size : int
        Batch size for processing
    progress_callback : callable, optional
        Progress callback(current, total, message)
    params : dict, optional
        Additional parameters for feature extraction configuration

    Returns
    -------
    dict
        Result dictionary with:
        - num_objects: int
        - num_features: int
        - feature_names: list[str]
        - output_path: Path
    """
    # Initialize params dict if not provided
    if params is None:
        params = {}
    import os
    from pathlib import Path

    # Convert to Path objects
    masks_dir = Path(masks_dir)
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    plate_metadata = _load_plate_metadata_param(params)
    # Resolved before anything is measured, so a missing model or a bad emb_* value fails in seconds.
    from .embeddings import parse_embedding_settings

    emb_settings = parse_embedding_settings(params, search_roots=(output_dir.parent, output_dir))

    # Detect scenes (subdirectories) to process
    scenes = _detect_scenes(masks_dir, raw_dir)
    if not scenes:
        # Same reason as the selection guard below: a 0-object success let the batch
        # runner checkpoint the stage as complete, so it never ran again.
        raise ValueError(
            f"No scenes found in {masks_dir} and {raw_dir}. "
            "Run segmentation first, or point feat_input_source at the directory holding "
            "the per-scene mask folders."
        )
    # Filelist scene selection: keep only scene subdirectories whose name
    # matches the selected set. None = no filter (process all scenes).
    selected_scene_keys = params.get("selected_scene_keys")
    if selected_scene_keys:
        selected_set = set(selected_scene_keys)
        before = len(scenes)
        # Discovery keeps only scenes with both masks and images, so a selected scene that
        # was not segmented is already gone here; named below instead of left out silently.
        undiscovered = sorted(selected_set - set(scenes))
        scenes = [s for s in scenes if s in selected_set]
        dropped = before - len(scenes)
        if dropped:
            sys.stderr.write(
                f"[info] Filelist selection: kept {len(scenes)} of {before} scene(s) "
                f"({dropped} not in selected scene set)\n"
            )
        if not scenes:
            # Fail loudly, like tracking's equivalent guard (tracking/orchestrator.py).
            # Returning a 0-object success let the batch runner write a completion
            # checkpoint, so the stage was then skipped forever on every re-run.
            raise ValueError(
                "No scene subdirectories match the filelist 'selected' scene set "
                f"({sorted(selected_set)}). "
                "Mark at least one row selected, or run preprocessing/segmentation "
                "for one of the selected scenes first."
            )
        if undiscovered:
            # Same reason: the run would be checkpointed for the whole selection, so no
            # rerun would measure these scenes.
            raise ValueError(
                f"{len(undiscovered)} of {len(selected_set)} selected scene(s) have no masks with images "
                f"under {masks_dir} and {raw_dir}: {', '.join(undiscovered[:10])}"
                f"{' ...' if len(undiscovered) > 10 else ''}. Segment those scenes, or deselect them in the file list."
            )

    # Checked against the scenes this run measures, after the filelist selection.
    if plate_metadata is not None:
        _check_plate_scenes(plate_metadata, scenes, str(params.get("feat_plate_metadata_csv")))

    sys.stderr.write(f"[info] Detected {len(scenes)} scene(s): {scenes}\n")

    # Check for shape and percentile metrics - these require CellProfiler
    shape_basic = params.get("shape_basic", "") or params.get("feat_shape_basic", "")
    shape_advanced = params.get("shape_advanced", "") or params.get("feat_shape_advanced", "")
    percentiles = params.get("percentiles", "") or params.get("feat_percentiles", "")
    # Sanitize position_metrics to handle corrupted values
    _position_metric_keys = {"centroid", "bbox"}
    position_metrics_raw = params.get("position_metrics", "") or params.get("feat_position_metrics", "centroid,bbox")
    position_metrics = _sanitize_metric_list(position_metrics_raw, _position_metric_keys, "centroid,bbox")

    # Auto-enable CP sizeshape if shape metrics requested
    needs_cp_sizeshape = bool(shape_basic) or bool(shape_advanced)
    # Auto-enable CP intensity if percentiles requested (CP provides quartiles)
    needs_cp_intensity = bool(percentiles)

    # Check for CellProfiler measurements
    cp_enabled = params.get("cp_enabled", False) or needs_cp_sizeshape or needs_cp_intensity
    cp_config = None
    if cp_enabled:
        if _HAS_CP_WRAPPER and check_cp_measure_available():
            # Build CP config from params - check both enable checkboxes and legacy param names
            # The UI sets cp_enable_* (True/False), while legacy code used cp_* (feature lists)
            # Handle both boolean strings ("true"/"false") and actual booleans
            def is_enabled(val):
                if isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    return val.lower() == "true"
                return bool(val)

            has_intensity = is_enabled(params.get("cp_enable_intensity", False)) or bool(
                params.get("cp_intensity", "") or params.get("feat_cp_intensity", "")
            )
            has_sizeshape = is_enabled(params.get("cp_enable_sizeshape", False)) or bool(
                params.get("cp_areashape", "") or params.get("feat_cp_areashape", "")
            )
            has_texture = is_enabled(params.get("cp_enable_texture", False)) or bool(
                params.get("cp_texture", "") or params.get("feat_cp_texture", "")
            )
            has_granularity = is_enabled(params.get("cp_enable_granularity", False))
            has_neighbors = is_enabled(params.get("cp_enable_neighbors", False)) or bool(
                params.get("cp_neighbors", "") or params.get("feat_cp_neighbors", "")
            )

            # Advanced shape measurements
            has_zernike = is_enabled(params.get("cp_enable_zernike", False))
            has_ferret = is_enabled(params.get("cp_enable_ferret", False))
            has_radial_distribution = is_enabled(params.get("cp_enable_radial_distribution", False))
            has_radial_zernikes = is_enabled(params.get("cp_enable_radial_zernikes", False))
            has_overlap = is_enabled(params.get("cp_enable_overlap", False))

            # Colocalization measurements
            has_pearson = is_enabled(params.get("cp_enable_pearson", False))
            has_manders = is_enabled(params.get("cp_enable_manders", False))
            has_costes = is_enabled(params.get("cp_enable_costes", False))
            has_rwc = is_enabled(params.get("cp_enable_rwc", False))
            has_coloc_overlap = is_enabled(params.get("cp_enable_coloc_overlap", False))

            cp_config = CPMeasureConfig(
                enable_intensity=has_intensity or needs_cp_intensity,
                enable_sizeshape=has_sizeshape or needs_cp_sizeshape,
                enable_texture=has_texture,
                enable_granularity=has_granularity,
                enable_zernike=has_zernike,
                enable_ferret=has_ferret,
                enable_radial_distribution=has_radial_distribution,
                enable_radial_zernikes=has_radial_zernikes,
                enable_neighbors=has_neighbors,
                enable_overlap=has_overlap,
                enable_pearson=has_pearson,
                enable_manders=has_manders,
                enable_costes=has_costes,
                enable_rwc=has_rwc,
                enable_coloc_overlap=has_coloc_overlap,
                use_gpu=is_enabled(params.get("cp_use_gpu", True)),
                texture_scales=params.get("cp_texture_scales", "3"),
                texture_gray_levels=params.get("cp_texture_gray_levels", 256),
                granularity_subsample=params.get("cp_granularity_subsample", 0.25),
                granularity_image_sample=params.get("cp_granularity_image_sample", 0.25),
                granularity_element_size=params.get("cp_granularity_element_size", 10),
                granularity_spectrum_length=params.get("cp_granularity_spectrum_length", 16),
                sizeshape_advanced=bool(shape_advanced) or is_enabled(params.get("cp_sizeshape_advanced", True)),
                sizeshape_new_features=is_enabled(params.get("cp_sizeshape_new_features", True)),
                sizeshape_moments=is_enabled(params.get("cp_enable_sizeshape_moments", False)),
                zernike_degree=params.get("cp_zernike_degree", 9),
                zernike_3d_mode=params.get("cp_zernike_3d_mode", "projections"),
                radial_scaled=is_enabled(params.get("cp_radial_scaled", True)),
                radial_bin_count=params.get("cp_radial_bin_count", 4),
                radial_max_radius=params.get("cp_radial_max_radius", 100),
                coloc_threshold=params.get("cp_coloc_threshold", 15),
                spacing=(
                    float(params.get("voxel_z_um", 0) or 0),
                    float(params.get("voxel_xy_um", 0) or 0),
                    float(params.get("voxel_xy_um", 0) or 0),
                ),
                neighbor_distance_method=_map_neighbor_method(
                    params.get("cp_neighbor_distance_method", "Adjacent (touching)")
                ),
                neighbor_expand_distance=int(params.get("cp_neighbor_expand_distance", 5)),
                timing_logs=is_enabled(params.get("cp_timing_logs", True)),
            )
            sys.stderr.write(f"[info] CellProfiler measurements enabled: {cp_config.get_enabled_measurements()}\n")
            sys.stderr.write(
                f"[debug] CP config: intensity={cp_config.enable_intensity}, sizeshape={cp_config.enable_sizeshape}, texture={cp_config.enable_texture}, neighbors={cp_config.enable_neighbors}\n"
            )
            sys.stderr.write(
                f"[debug] has_texture={has_texture}, feat_cp_texture='{params.get('feat_cp_texture', '')}'\n"
            )
            if needs_cp_sizeshape:
                sys.stderr.write(f"[info] Shape metrics requested: basic={shape_basic}, advanced={shape_advanced}\n")
            if needs_cp_intensity:
                sys.stderr.write(f"[info] Percentile metrics requested: {percentiles}\n")
        else:
            sys.stderr.write(
                "[warn] CellProfiler measurements requested but cp_measure package not available. "
                "Install with: pip install cp_measure\n"
            )
            cp_enabled = False

    # Determine channel indices
    selected_channel_indices = params.get("selected_channel_indices", "")
    if selected_channel_indices:
        channel_str = selected_channel_indices
        sys.stderr.write(f"[info] Using selected channel indices: {channel_str}\n")
    elif channels:
        channel_str = ",".join(str(i) for i in range(len(channels)))
        sys.stderr.write(f"[info] Using channel indices from names: {channel_str}\n")
    else:
        # Auto-detect channels from raw image filenames

        detected_channels = set()
        raw_dir_path = Path(raw_dir)
        if raw_dir_path.exists():
            for tif_file in raw_dir_path.rglob("*.tif"):
                ch = parse_channel_index(tif_file.name)
                if ch is not None:
                    detected_channels.add(ch)

        if detected_channels:
            channel_str = ",".join(str(c) for c in sorted(detected_channels))
            sys.stderr.write(f"[info] Auto-detected channel indices from filenames: {channel_str}\n")
        else:
            # Fallback: use compartment count or default to C0
            n_compartments = len(params.get("compartments", ["nuclei"]))
            channel_str = ",".join(str(i) for i in range(max(1, n_compartments)))
            sys.stderr.write(f"[info] Using fallback channel indices: {channel_str}\n")

    # Output file path — include input source prefix and optional timestamp
    input_source = str(params.get("input_source", ""))
    # Extract basename only — input_source may contain slashes (e.g. "preprocessed/Name")
    source_name = Path(input_source).name if input_source else ""
    timestamp_tag = ""
    if str(params.get("add_timestamp", "false")).lower() in ("true", "1", "yes"):
        from datetime import datetime

        timestamp_tag = f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if source_name:
        output_file = output_dir / f"{source_name}_features{timestamp_tag}.csv"
    else:
        output_file = output_dir / f"features{timestamp_tag}.csv"
    total_objects = 0
    feature_names = []

    # --- Helpers for parameter parsing (shared across scenes) ---
    def _as_bool(v, default=False):
        if v is None:
            return default
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "1", "yes", "on")

    def _as_int(v, default):
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    def _detect_n_gpus() -> int:
        try:
            import torch

            return torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:
            return 0

    # Detect GPUs once (avoid per-scene re-detection overhead)
    _gpu_device_str = str(params.get("feat_gpu_device", params.get("gpu_device", "auto")))
    if _gpu_device_str.strip().lower() == "auto":
        _n_gpus = _detect_n_gpus()
        all_gpu_devices = list(range(_n_gpus)) if _n_gpus > 0 else [0]
    else:
        all_gpu_devices = []
        for _tok in _gpu_device_str.split(","):
            _tok = _tok.strip()
            if not _tok:
                continue
            try:
                all_gpu_devices.append(int(_tok))
            except ValueError:
                continue
        if use_gpu and len(all_gpu_devices) <= 1:
            _n_gpus = _detect_n_gpus()
            if _n_gpus > 1:
                all_gpu_devices = list(range(_n_gpus))
                sys.stderr.write(f"[info] Auto-expanded GPU devices: {all_gpu_devices} (was: {_gpu_device_str})\n")
    all_gpu_devices = _normalize_gpu_devices(all_gpu_devices, fallback=0)

    # Skip-if-exists: read existing (scene_id, timepoint) pairs from CSV
    skip_if_exists = str(params.get("feat_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    existing_scene_timepoints: set[tuple[str, int]] = set()
    if skip_if_exists and safe_path_exists(output_file):
        existing_scene_timepoints = read_existing_scene_timepoints(output_file)
        if existing_scene_timepoints:
            sys.stderr.write(
                f"[info] Skip-if-exists: found {len(existing_scene_timepoints)} existing (scene, timepoint) combinations\n"
            )

    # Clean up leftover temp scene files from prior interrupted runs
    for _stale in output_dir.glob("_scene_tmp_*.csv"):
        try:
            _stale.unlink()
        except Exception:
            pass

    # --- Parse shared parameters once (used by all scenes) ---
    import importlib.util

    _CUPY_AVAILABLE = importlib.util.find_spec("cupy") is not None
    gpu_enabled = _CUPY_AVAILABLE if use_gpu else False

    # GPU metrics
    gpu_basic_enabled = params.get("feat_gpu_basic_enabled", params.get("gpu_basic_enabled", True))
    if isinstance(gpu_basic_enabled, str):
        gpu_basic_enabled = gpu_basic_enabled.lower() == "true"

    if gpu_basic_enabled:
        basic_metrics_str = params.get(
            "feat_basic_metrics", params.get("basic_metrics", "voxels,int_mean,int_std,min,max")
        )
        basic_metrics_str = _sanitize_metric_list(basic_metrics_str, _GPU_METRIC_KEYS, "voxels,int_mean,int_std")
        all_gpu_metrics_set = {m.strip() for m in basic_metrics_str.split(",") if m.strip()}
        if position_metrics:
            for m in position_metrics.split(","):
                m = m.strip()
                if m in _GPU_METRIC_KEYS:
                    all_gpu_metrics_set.add(m)
        gpu_metrics_list = sorted(all_gpu_metrics_set)
        sys.stderr.write(f"[info] GPU basic metrics enabled: {','.join(gpu_metrics_list)}\n")
    else:
        gpu_metrics_list = []
        sys.stderr.write("[info] GPU basic metrics disabled\n")

    # Parallelism settings
    cpu_count = os.cpu_count() or 4
    io_workers_param = params.get("feat_io_workers", params.get("io_workers", None))
    compute_workers_param = params.get("feat_compute_workers", params.get("compute_workers", None))
    prefetch_param = params.get("feat_prefetch", params.get("prefetch", None))
    _workers = (
        min(cpu_count, 8) if io_workers_param is None else max(1, min(_as_int(io_workers_param, min(cpu_count, 8)), 32))
    )
    _channels_threads = (
        min(max(1, cpu_count // 2), 4)
        if compute_workers_param is None
        else max(1, min(_as_int(compute_workers_param, min(max(1, cpu_count // 2), 4)), 16))
    )
    _prefetch = _workers * 2 if prefetch_param is None else max(1, _as_int(prefetch_param, _workers * 2))

    # GPU slots
    gpu_slots_param = params.get("feat_gpu_slots", params.get("gpu_slots", 2))
    _gpu_slots = max(0, _as_int(gpu_slots_param, 2)) if use_gpu else 0

    # Cache clearing
    clear_cache_param = params.get("feat_clear_cache", params.get("clear_cache", False))
    _free_gpu_between_tp = _as_bool(clear_cache_param, default=False)

    # Normalization
    _norm = params.get("norm", "none")
    _p_low = params.get("p_low", 1.0)
    _p_high = params.get("p_high", 99.0)

    # Channel list
    channel_list = [int(c.strip()) for c in channel_str.split(",") if c.strip()]

    # Physical calibration
    xy, z = _feature_voxel_sizes(params.get("voxel_xy_um"), params.get("voxel_z_um"))

    # Source suffix for column naming
    _source_suffix = f"_{Path(input_source).name}" if input_source else ""

    # Timepoint range
    _t_start, _t_stop = _resolve_timepoint_range(params)

    # Mask pattern
    _mask_pattern = params.get("mask_pattern_nuclei_seg", params.get("mask_pattern_nuclei", "*_cp_masks*.tif"))
    if "*_C" in _mask_pattern and "_*_cp_masks" in _mask_pattern:
        pass
    elif "*" not in _mask_pattern:
        _mask_pattern = f"*{_mask_pattern}*"

    # Compartments
    compartments_raw = params.get("compartments", ["nuclei"])
    if isinstance(compartments_raw, str):
        compartments_raw = [c.strip() for c in compartments_raw.split(",") if c.strip()]
    compartments = []
    for comp in compartments_raw:
        if isinstance(comp, dict):
            compartments.append(comp)
        else:
            compartments.append(
                {
                    "dir": comp,
                    "pattern": params.get(f"feat_mask_pattern_{comp}", "*_cp_masks*.tif"),
                    "label": _derive_compartment_label(comp),
                }
            )

    sys.stderr.write(
        f"[info] Runtime config: gpu_slots={_gpu_slots}, clear_cache={_free_gpu_between_tp}, "
        f"io_workers={_workers}, compute_workers={_channels_threads}, prefetch={_prefetch}, "
        f"devices={all_gpu_devices}\n"
    )

    # --- Enumerate ALL (scene, compartment, timepoint) tasks ---
    def _resolve_comp_masks_dir_for(comp_idx, compartment, scene_masks_dir, scene):
        """Resolve mask directory for a compartment."""
        if comp_idx == 0:
            return scene_masks_dir
        primary_dir_parts = Path(compartments[0]["dir"]).parts
        project_root_inferred = masks_dir
        for _ in primary_dir_parts:
            project_root_inferred = project_root_inferred.parent
        comp_masks_dir = project_root_inferred / compartment["dir"]
        if not comp_masks_dir.exists():
            comp_masks_dir = masks_dir.parent / Path(compartment["dir"]).name
        if scene and scene != "default" and (comp_masks_dir / scene).exists():
            comp_masks_dir = comp_masks_dir / scene
        return comp_masks_dir

    all_tasks = []
    # Track scene dirs for CP phase
    scene_info: list[tuple[str, Path, Path]] = []  # (scene_id, scene_masks_dir, scene_raw_dir)
    # Set before skip-if-exists, which may legitimately leave nothing to measure.
    scenes_with_primary_masks: set[int] = set()

    for scene_idx, scene in enumerate(scenes):
        if scene:
            scene_masks_dir = masks_dir / scene
            scene_raw_dir = raw_dir / scene if (raw_dir / scene).exists() else raw_dir
        else:
            scene_masks_dir = masks_dir
            scene_raw_dir = raw_dir
            scene = "default"

        scene_info.append((scene, scene_masks_dir, scene_raw_dir))

        for comp_idx, compartment in enumerate(compartments):
            comp_masks_dir = _resolve_comp_masks_dir_for(comp_idx, compartment, scene_masks_dir, scene)
            if not comp_masks_dir.exists():
                sys.stderr.write(f"[warn] Mask dir not found: {comp_masks_dir}\n")
                continue

            # Discover timepoints for this scene+compartment
            timepoints, _ = _discover_timepoints(
                str(comp_masks_dir),
                compartment["pattern"],
                _t_start,
                _t_stop,
            )
            if not timepoints:
                continue
            if comp_idx == 0:
                scenes_with_primary_masks.add(scene_idx)

            # Skip-if-exists filter (only for primary compartment)
            if skip_if_exists and existing_scene_timepoints and comp_idx == 0:
                scene_key = scene if scene else "default"
                skip_tps = {tp for (s, tp) in existing_scene_timepoints if s == scene_key}
                timepoints = [tp for tp in timepoints if tp not in skip_tps]

            raw_args = (str(scene_raw_dir), "*.tif", _norm, _p_low, _p_high)
            mask_args = (str(comp_masks_dir), compartment["pattern"])

            for tp in timepoints:
                all_tasks.append(
                    (
                        scene,  # scene_id
                        scene_idx,  # scene_idx
                        compartment["label"],  # comp_label
                        comp_idx,  # comp_idx
                        tp,  # timepoint
                        raw_args,  # raw_args
                        mask_args,  # mask_args
                        channel_list,  # channels
                        gpu_metrics_list,  # gpu_metrics
                        gpu_enabled,  # gpu
                        _channels_threads,  # channel_threads
                        _free_gpu_between_tp,  # free_gpu_between_tp
                        compartment["label"],  # mask_type
                        xy,  # voxel_xy_um
                        z,  # voxel_z_um
                        _source_suffix,  # source_suffix
                    )
                )

    _missing_primary = [info for idx, info in enumerate(scene_info) if idx not in scenes_with_primary_masks]
    if _missing_primary:
        # Same reason as the scene guards above: a scene with no task is left out of a run
        # the batch runner checkpoints for the whole project, so no rerun measures it,
        # even after the pattern is fixed or the scene is segmented.
        _primary = compartments[0]
        _range = ""
        if _t_start or _t_stop is not None:
            _range = f" within timepoints {_t_start}-{_t_stop if _t_stop is not None else 'end'}"
        if len(_missing_primary) == len(scene_info):
            _searched = ", ".join(str(info[1]) for info in scene_info[:3]) + (" ..." if len(scene_info) > 3 else "")
            raise ValueError(
                f"No '{_primary['label']}' masks to measure: no file matches {_primary['pattern']!r}{_range} "
                f"in {_searched}. Check the mask pattern (feat_mask_sets) against the mask file names "
                "segmentation wrote, or run segmentation first."
            )
        _names = ", ".join(info[0] for info in _missing_primary[:10]) + (" ..." if len(_missing_primary) > 10 else "")
        raise ValueError(
            f"{len(_missing_primary)} of {len(scene_info)} scene(s) have no '{_primary['label']}' mask matching "
            f"{_primary['pattern']!r}{_range}: {_names}. Segment those scenes, or deselect them in the file list."
        )

    # Sort tasks to interleave scenes for optimal GPU distribution
    all_tasks.sort(key=lambda t: (t[4], t[1], t[3]))  # (timepoint, scene_idx, comp_idx)

    sys.stderr.write(
        f"[info] Enumerated {len(all_tasks)} GPU feature tasks across "
        f"{len(scenes)} scenes × {len(compartments)} compartments\n"
    )

    # feat_memory_limit is registered, documented and exposed in the GUI, but a hardcoded
    # None here meant the configured budget never reached the GPU loop — the stage could
    # exceed the limit the user selected.
    _mem_budget_gb = _parse_mem_budget_gb(params)

    # --- GPU feature extraction: single flat queue ---
    t0_gpu_all = time.perf_counter()
    # Each timepoint's frame goes to Parquet as it arrives instead of being held for
    # every scene until the end (feature_tables.FeaturePartStore).
    part_store = FeaturePartStore(output_dir / "_feature_parts")
    _gpu_results, gpu_task_failures = _run_gpu_features_flat(
        tasks=all_tasks,
        gpu_devices=all_gpu_devices,
        gpu_slots_per_device=_gpu_slots,
        workers=_workers,
        prefetch=_prefetch,
        mem_budget_gb=_mem_budget_gb,
        project_root=None,
        sink=part_store.add,
    )
    # Before ANY per-scene assembly: a failed task means the table would be short,
    # and continuing would write partial _scene_tmp_*.csv files and run the whole CP
    # stage on input already known to be incomplete.
    try:
        _abort_on_gpu_task_failures(gpu_task_failures)
    except RuntimeError:
        part_store.close()
        raise
    sys.stderr.write(f"[timing] GPU features total: {time.perf_counter() - t0_gpu_all:.2f}s\n")

    # Structure-mask (megaseg/nellie) per-compartment feature toggles.
    _struct_volume = _as_bool(params.get("feat_struct_volume", True), True)
    _struct_intensity = _as_bool(params.get("feat_struct_intensity", True), True)
    _struct_instances = _as_bool(params.get("feat_struct_instances", True), True)
    _struct_any_enabled = _struct_volume or _struct_intensity or _struct_instances

    def _opt_pos_float(*keys):
        for key in keys:
            v = params.get(key)
            if v in (None, ""):
                continue
            try:
                fv = float(v)
                if fv > 0:
                    return fv
            except (TypeError, ValueError):
                continue
        return None

    _struct_voxel_xy = _opt_pos_float("voxel_xy_um", "pixel_size_xy", "voxel_size_xy_um")
    _struct_voxel_z = _opt_pos_float("voxel_z_um", "pixel_size_z", "voxel_size_z_um")

    # Structure folder made from the configured structure input wins when one
    # engine was run on several inputs.
    from bfs2.features.structure_features import structure_scene_dirs
    from bfs2.utils.folder_naming import PREPROC_SOURCE_FOLDERS

    _struct_preferred_input = PREPROC_SOURCE_FOLDERS.get(str(params.get("seg_structure_input_source") or ""))
    # Structure masks are under the project's segmented/, even when the compartment
    # masks being measured are tracked ones (tracked/<masks>_tracked).
    _struct_segmented_root = structure_segmented_root(masks_dir)
    structure_object_frames: list[pd.DataFrame] = []
    structure_measured: set[tuple[str, int]] = set()  # (scene_id, timepoint) assembled this run

    # --- Assemble per-scene CSVs from flat results ---
    scene_csvs: list[tuple[int, Path]] = []
    scenes_without_primary: list[str] = []
    _failed_scene_indices = {f.scene_idx for f in gpu_task_failures}
    for scene_idx, (scene, _smd, _srd) in enumerate(scene_info):
        # Primary compartment
        primary_label = compartments[0]["label"]
        primary_dfs = part_store.frames(scene_idx, primary_label)
        if not primary_dfs:
            # No rows for the primary compartment. gpu_task_failures now says WHICH of
            # the two this is: a scene with a recorded task failure lost data, one
            # without genuinely contains no objects. Only the first is fatal.
            if scene_idx in _failed_scene_indices:
                pass  # counted below; the run is refused after the loop
            else:
                scenes_without_primary.append(str(scene))
            continue
        scene_df = pd.concat(primary_dfs, ignore_index=True)

        # Merge additional compartments
        for _comp_idx_m, compartment in enumerate(compartments[1:], 1):
            comp_dfs = part_store.frames(scene_idx, compartment["label"])
            if not comp_dfs:
                continue
            comp_df = pd.concat(comp_dfs, ignore_index=True)
            merge_keys = (
                ["scene_id", "timepoint", "object_id"] if "scene_id" in scene_df.columns else ["timepoint", "object_id"]
            )
            comp_data_cols = [c for c in comp_df.columns if c not in merge_keys]
            if comp_data_cols:
                for k in merge_keys:
                    scene_df[k] = scene_df[k].astype(str)
                    comp_df[k] = comp_df[k].astype(str)
                scene_df = _coalesce_duplicate_rows_by_keys(scene_df, merge_keys)
                comp_df = _coalesce_duplicate_rows_by_keys(comp_df, merge_keys)
                scene_df = scene_df.set_index(merge_keys).combine_first(comp_df.set_index(merge_keys)).reset_index()
                for k in ["object_id", "timepoint"]:
                    if k in scene_df.columns:
                        scene_df[k] = pd.to_numeric(scene_df[k], errors="coerce").astype("int64")
                sys.stderr.write(
                    f"[info] Merged {len(comp_data_cols)} '{compartment['label']}' columns for scene {scene}\n"
                )

        # --- Structure-mask (megaseg/nellie) per-compartment metrics + per-object table ---
        if _struct_any_enabled:
            try:
                from bfs2.features.structure_features import measure_structure_for_scene

                _scene_masks_dir = scene_info[scene_idx][1]
                _scene_raw_dir = scene_info[scene_idx][2]
                _comp_dirs: dict[str, Path] = {}
                _comp_pats: dict[str, str] = {}
                for _ci, _comp in enumerate(compartments):
                    _cdir = _resolve_comp_masks_dir_for(_ci, _comp, _scene_masks_dir, scene)
                    if _cdir.exists():
                        _comp_dirs[_comp["label"]] = _cdir
                        _comp_pats[_comp["label"]] = _comp["pattern"]
                # segmented/<input>_<engine>/<scene> first; masks saved next to the
                # nuclei/cell masks by older runs last.
                _struct_dirs = structure_scene_dirs(
                    _struct_segmented_root, scene if scene != "default" else None, _struct_preferred_input
                ) + [_scene_masks_dir]
                struct_tables = measure_structure_for_scene(
                    scene_id=scene,
                    scene_struct_dir=_struct_dirs,
                    compartment_dirs=_comp_dirs,
                    compartment_patterns=_comp_pats,
                    scene_raw_dir=_scene_raw_dir,
                    voxel_xy_um=_struct_voxel_xy,
                    voxel_z_um=_struct_voxel_z,
                    measure_volume=_struct_volume,
                    measure_intensity=_struct_intensity,
                    measure_instances=_struct_instances,
                )
                struct_df = struct_tables.compartments
                # Measured (even with no objects): replaces this scene's retained rows.
                # A failed measurement records nothing, so its old rows survive.
                if "timepoint" in scene_df.columns:
                    _tp_vals = pd.to_numeric(scene_df["timepoint"], errors="coerce").dropna().astype(int)
                    structure_measured.update((str(scene), int(tp)) for tp in _tp_vals.unique())
                if not struct_tables.objects.empty and "timepoint" in scene_df.columns:
                    # Only the timepoints measured this run (skip-if-exists keeps the rest).
                    _tps = set(pd.to_numeric(scene_df["timepoint"], errors="coerce").dropna().astype(int))
                    _objs = struct_tables.objects
                    structure_object_frames.append(_objs[_objs["timepoint"].isin(_tps)])
                if not struct_df.empty:
                    _mk = (
                        ["scene_id", "timepoint", "object_id"]
                        if "scene_id" in scene_df.columns
                        else ["timepoint", "object_id"]
                    )
                    _scols = [c for c in struct_df.columns if c.startswith("struct_")]
                    struct_df = struct_df[[c for c in _mk if c in struct_df.columns] + _scols]
                    for k in _mk:
                        if k in scene_df.columns and k in struct_df.columns:
                            scene_df[k] = scene_df[k].astype(str)
                            struct_df[k] = struct_df[k].astype(str)
                    _join_keys = [k for k in _mk if k in struct_df.columns]
                    scene_df = scene_df.merge(struct_df, on=_join_keys, how="left")
                    # Aggregates of owned structure objects stay NaN for an object that owns none.
                    _fill = [c for c in _scols if "_obj_" not in c]
                    scene_df[_fill] = scene_df[_fill].fillna(0.0)
                    for k in ["object_id", "timepoint"]:
                        if k in scene_df.columns:
                            scene_df[k] = pd.to_numeric(scene_df[k], errors="coerce").astype("int64")
                    sys.stderr.write(f"[info] Merged {len(_scols)} structure columns for scene {scene}\n")
            except Exception as _se:
                sys.stderr.write(f"[warn] Structure metrics failed for scene {scene}: {_se}\n")

        scene_csv = output_dir / f"_scene_tmp_{scene_idx:04d}.csv"
        _write_feature_csv(scene_df, win_safe_path(scene_csv), index=False)
        scene_csvs.append((scene_idx, scene_csv))

    part_store.close()

    # --- CP measurements: single batched call across ALL scenes ---
    if cp_enabled and cp_config is not None and cp_config.any_enabled():
        try:
            import threading as _cp_threading

            neighbor_mask_path_str = str(params.get("cp_neighbor_mask_path", ""))
            neighbor_mask_pattern_str = str(params.get("cp_neighbor_mask_pattern", ""))
            cp_channel_specs = [
                {"idx": ch_idx, "name": channels[ch_idx] if channels and ch_idx < len(channels) else None}
                for ch_idx in channel_list
            ]
            _report_colocalization_pair(cp_config, channel_list)

            # Build flat list of CP jobs: (scene_id, timepoint, compartment_specs, raw_dir, neighbor_mask_by_tp)
            cp_jobs: list[tuple] = []
            for si, scene_csv_path in scene_csvs:
                sc, smd, srd = scene_info[si]
                # Build compartment specs for this scene
                cp_comp_specs = []
                primary_dir_parts = Path(compartments[0]["dir"]).parts
                cp_project_root = masks_dir
                for _ in primary_dir_parts:
                    cp_project_root = cp_project_root.parent
                for ci, comp in enumerate(compartments):
                    if ci == 0:
                        cp_md = smd
                    else:
                        cp_md = cp_project_root / comp["dir"]
                        if not cp_md.exists():
                            cp_md = masks_dir.parent / Path(comp["dir"]).name
                        if sc and sc != "default" and (cp_md / sc).exists():
                            cp_md = cp_md / sc
                    if not cp_md.exists():
                        continue
                    cp_comp_specs.append({"masks_dir": cp_md, "pattern": comp["pattern"], "label": comp["label"]})
                if not cp_comp_specs:
                    continue

                # Discover timepoints for this scene
                first_comp = cp_comp_specs[0]
                mask_files = sorted(
                    list(first_comp["masks_dir"].glob(first_comp["pattern"]))
                    or list(first_comp["masks_dir"].glob("*_cp_masks*.tif"))
                    or list(first_comp["masks_dir"].glob("*_masks*.tif"))
                    or list(first_comp["masks_dir"].glob("*.tif"))
                )
                scene_tps = []
                for mf in mask_files:
                    tp = _extract_timepoint_from_filename(mf.name)
                    if tp is not None:
                        if _t_start is not None and tp < _t_start:
                            continue
                        if _t_stop is not None and tp > _t_stop:
                            continue
                        scene_tps.append(tp)
                scene_tps = sorted(set(scene_tps))

                # Build neighbor mask lookup
                neighbor_mask_by_tp: dict[int, dict[str, Path]] = {}
                if neighbor_mask_path_str and neighbor_mask_pattern_str:
                    candidate = output_dir / neighbor_mask_path_str
                    if not candidate.exists():
                        candidate = masks_dir.parent / Path(neighbor_mask_path_str).name
                    if candidate.exists():
                        scene_ndir = (
                            (candidate / sc) if (sc and sc != "default" and (candidate / sc).exists()) else candidate
                        )
                        for nf in sorted(scene_ndir.glob(neighbor_mask_pattern_str)):
                            tp = _extract_timepoint_from_filename(nf.name)
                            if tp is not None:
                                for cs in cp_comp_specs:
                                    neighbor_mask_by_tp.setdefault(tp, {})[cs["label"]] = nf

                for tp in scene_tps:
                    cp_jobs.append((sc, si, tp, cp_comp_specs, srd, neighbor_mask_by_tp, scene_csv_path))

            if cp_jobs:
                cp_config_image_only = cp_config.make_image_only_variant()

                # GPU setup: use ALL devices, 1 slot each.
                # Each scene's CP holds masks + images across 4 compartment×channel
                # combos (~20-25GB for large scenes). 1 slot = exclusive GPU access.
                # With 2 GPUs: 2 scenes process simultaneously.
                # Stream affinity is handled by device check in ensure_numpy.
                cp_gpu_devices = _normalize_gpu_devices(all_gpu_devices, fallback=0)
                slots_per_device = 1 if cp_config.use_gpu else 0
                cp_gpu_semaphores = (
                    {dev: _cp_threading.BoundedSemaphore(slots_per_device) for dev in cp_gpu_devices}
                    if slots_per_device > 0
                    else {}
                )

                # Free stale GPU memory from the flat-features phase so CP workers
                # start with a clean memory pool on each device.
                if cp_config.use_gpu:
                    try:
                        import cupy as _cp_gc_pre

                        for dev in cp_gpu_devices:
                            with _cp_gc_pre.cuda.Device(dev):
                                _cp_gc_pre.get_default_memory_pool().free_all_blocks()
                        sys.stderr.write(f"[info] Freed GPU memory pools on devices {cp_gpu_devices} before CP phase\n")
                    except Exception:
                        pass

                # Cap workers to total GPU slots — more threads just queue on the
                # semaphore while holding large host arrays, causing OOM on the GPU
                # when they all transfer simultaneously.
                if cp_config.use_gpu and slots_per_device > 0:
                    total_gpu_slots = slots_per_device * len(cp_gpu_devices)
                else:
                    # CPU-only: use multiple workers (not serialized to 1)
                    import os as _os_cp

                    total_gpu_slots = min(_os_cp.cpu_count() or 4, 8)
                n_cp_workers = max(1, min(total_gpu_slots, len(cp_jobs)))
                sys.stderr.write(
                    f"[info] CP batched: {len(cp_jobs)} jobs across {len(scene_csvs)} scenes, "
                    f"workers={n_cp_workers}, devices={cp_gpu_devices}, "
                    f"gpu_slots_per_device={slots_per_device}\n"
                )

                t0_cp_all = time.perf_counter()
                # Collect results tagged by scene_idx for per-scene CSV merging
                cp_results_by_scene: dict[int, list[pd.DataFrame]] = {}
                # Recorded, then fatal once the queue drains: a failed timepoint used to
                # be one [warn] line while its CP columns went NaN in a "successful" run.
                cp_task_failures: list[FeatureTaskFailure] = []
                failed_cp_scenes: set[int] = set()

                with ThreadPoolExecutor(max_workers=n_cp_workers) as cp_executor:
                    cp_futures = {}
                    for submit_idx, job in enumerate(cp_jobs):
                        sc, si, tp, comp_specs, raw_d, nbr_by_tp, _csv_path = job
                        assigned_device = (
                            cp_gpu_devices[submit_idx % len(cp_gpu_devices)] if cp_config.use_gpu else None
                        )
                        fut = cp_executor.submit(
                            _process_timepoint_cp_unified,
                            tp,
                            comp_specs,
                            cp_channel_specs,
                            raw_d,
                            cp_config,
                            cp_config_image_only,
                            sc,
                            nbr_by_tp,
                            cp_gpu_semaphores.get(assigned_device),
                            assigned_device,
                            _free_gpu_between_tp,
                        )
                        cp_futures[fut] = (si, sc, tp)

                    # Track expected timepoints per scene for incremental merge
                    _scene_tp_counts: dict[int, int] = {}
                    for _j in cp_jobs:
                        _scene_tp_counts[_j[1]] = _scene_tp_counts.get(_j[1], 0) + 1
                    _scene_tp_done: dict[int, int] = {}
                    # Map scene_idx -> scene_csv_path for merge
                    _scene_csv_map = dict(scene_csvs)

                    def _merge_scene_cp(scene_idx: int):
                        """Merge CP results into per-scene CSV and free memory."""
                        cp_dfs = cp_results_by_scene.get(scene_idx, [])
                        if not cp_dfs:
                            return
                        csv_path = _scene_csv_map.get(scene_idx)
                        if csv_path is None or not safe_path_exists(csv_path):
                            return
                        sc_name = scene_info[scene_idx][0]
                        try:
                            cp_df = pd.concat(cp_dfs, ignore_index=True)
                            del cp_dfs  # free list
                            cp_df = cp_df.drop(columns=["cp_channel", "cp_mask_type"], errors="ignore")
                            cp_key_cols = (
                                ["scene_id", "timepoint", "object_id"]
                                if "scene_id" in cp_df.columns
                                else ["timepoint", "object_id"]
                            )
                            cp_df = _coalesce_duplicate_rows_by_keys(cp_df, cp_key_cols)
                            full_df = pd.read_csv(win_safe_path(csv_path))
                            merge_keys = ["timepoint", "object_id"]
                            if "scene_id" in full_df.columns and "scene_id" in cp_df.columns:
                                merge_keys = ["scene_id", "timepoint", "object_id"]
                            for key in merge_keys:
                                if key in full_df.columns:
                                    full_df[key] = full_df[key].astype(str)
                                if key in cp_df.columns:
                                    cp_df[key] = cp_df[key].astype(str)
                            full_df = _coalesce_duplicate_rows_by_keys(full_df, merge_keys)
                            cp_df = _coalesce_duplicate_rows_by_keys(cp_df, merge_keys)
                            cp_cols = [c for c in full_df.columns if c.startswith("cp_")]
                            if cp_cols:
                                full_df = full_df.drop(columns=cp_cols)
                            # Debug: log key dtypes and sample values before merge
                            for _mk in merge_keys:
                                _fv = full_df[_mk].iloc[:3].tolist() if _mk in full_df.columns else "MISSING"
                                _cv = cp_df[_mk].iloc[:3].tolist() if _mk in cp_df.columns else "MISSING"
                                _fd = full_df[_mk].dtype if _mk in full_df.columns else "N/A"
                                _cd = cp_df[_mk].dtype if _mk in cp_df.columns else "N/A"
                                sys.stderr.write(f"[debug] merge key '{_mk}': gpu={_fv} ({_fd}), cp={_cv} ({_cd})\n")
                            merged_df = full_df.merge(cp_df, on=merge_keys, how="left")
                            merged_df = _coalesce_duplicate_rows_by_keys(merged_df, merge_keys)
                            for k in ["object_id", "timepoint"]:
                                if k in merged_df.columns:
                                    merged_df[k] = pd.to_numeric(merged_df[k], errors="coerce").astype("int64")
                            _write_feature_csv(merged_df, win_safe_path(csv_path), index=False)
                            # Only free after successful write
                            cp_results_by_scene.pop(scene_idx, None)
                            sys.stderr.write(f"[info] Merged CP measurements for {sc_name} into {csv_path.name}\n")
                        except Exception as e:
                            import traceback as _tb

                            sys.stderr.write(f"[error] CP merge failed for scene {sc_name}: {e}\n")
                            sys.stderr.write(f"[error] CP merge traceback:\n{_tb.format_exc()}\n")
                            failed_cp_scenes.add(scene_idx)
                            cp_task_failures.append(
                                FeatureTaskFailure(
                                    scene_idx=scene_idx,
                                    scene_id=str(sc_name),
                                    comp_label="cellprofiler",
                                    timepoint=-1,
                                    error=f"merging CP columns into {csv_path.name} failed: {type(e).__name__}: {e}",
                                )
                            )

                    for future in tqdm(
                        as_completed(cp_futures),
                        total=len(cp_futures),
                        desc="CP measurements",
                        file=sys.stderr,
                    ):
                        si, sc, tp = cp_futures[future]
                        try:
                            tp_dfs = future.result()
                            cp_results_by_scene.setdefault(si, []).extend(tp_dfs)
                        except Exception as e:
                            sys.stderr.write(f"[error] CP failed for scene {sc} T{tp}: {e}\n")
                            failed_cp_scenes.add(si)
                            cp_task_failures.append(
                                FeatureTaskFailure(
                                    scene_idx=si,
                                    scene_id=str(sc),
                                    comp_label="cellprofiler",
                                    timepoint=tp,
                                    error=f"{type(e).__name__}: {e}",
                                )
                            )
                        # Incremental merge: when all timepoints for a scene are done,
                        # merge CP into its temp CSV immediately and free memory. A scene
                        # with a failed timepoint is not merged: the run is refused below.
                        _scene_tp_done[si] = _scene_tp_done.get(si, 0) + 1
                        if _scene_tp_done[si] >= _scene_tp_counts.get(si, 1) and si not in failed_cp_scenes:
                            _merge_scene_cp(si)

                # GPU cleanup
                if cp_config.use_gpu:
                    for dev in cp_gpu_devices:
                        try:
                            import cupy as _cp_mod

                            _cp_mod.cuda.Device(int(dev)).use()
                        except Exception:
                            pass
                        _cleanup_cp_gpu_resources()

                sys.stderr.write(f"[timing] CP total (all scenes): {time.perf_counter() - t0_cp_all:.2f}s\n")

                # Merge any remaining scenes that weren't caught by incremental merge
                for si, _csv_path in scene_csvs:
                    if si in cp_results_by_scene and si not in failed_cp_scenes:
                        _merge_scene_cp(si)
                _abort_on_cp_task_failures(cp_task_failures)
        except Exception as _cp_err:
            # Re-raised: this used to print "Proceeding with GPU-only features" and
            # write a table without the CP columns the run was asked for.
            sys.stderr.write(f"[error] CP measurement section failed: {_cp_err}\n")
            raise

    # --- Embeddings: after CP, so every family's columns are in the per-scene tables ---
    if emb_settings is not None and scene_csvs:
        from .embeddings import run_embedding_phase

        run_embedding_phase(
            scene_csvs,
            scene_info,
            emb_settings,
            mask_pattern=compartments[0]["pattern"],
            devices=all_gpu_devices,
            use_gpu=use_gpu,
            sidecar_dir=output_dir / "embeddings",
            sidecar_stem=output_file.stem,
            plate_metadata=plate_metadata,
            retain_existing=bool(existing_scene_timepoints),
        )

    if scenes_without_primary:
        # Not a failure: no task raised for these, so they really do contain no objects
        # in the primary compartment. Reported so an unexpected count is still visible.
        sys.stderr.write(
            f"[info] {len(scenes_without_primary)} of {len(scene_info)} scene(s) contain no "
            f"'{compartments[0]['label']}' objects and contribute no rows (no task failed for "
            f"them). Scenes: {', '.join(scenes_without_primary[:10])}"
            f"{' ...' if len(scenes_without_primary) > 10 else ''}\n"
        )

    # --- Final tables: the combined table and its split / sidecar / Parquet outputs ---
    scene_csvs.sort(key=lambda x: x[0])
    split_by_scene = str(params.get("split_by_scene", "false")).lower() in ("true", "1", "yes")
    _encoding = str(get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)"))
    _sidecar_labels = sorted({c["label"] for c in compartments}) if "separate" in _encoding.lower() else None
    _dual = _dual_nuclei_channels(params) if scene_csvs else None
    _output_format = str(params.get("output_format", "csv")).strip().lower()
    per_scene_files: list[Path] = []
    per_compartment_files: list[Path] = []
    streamed = None
    if scene_csvs and not existing_scene_timepoints:
        # One scene at a time: no all-scene DataFrame, no re-reads of the final CSV.
        streamed = stream_final_tables(
            scene_csvs,
            output_file,
            on_lost_scenes=_raise_lost_scene_csvs,
            cache_dir=output_dir / "_feature_scenes",
            split_by_scene=split_by_scene,
            compartment_labels=_sidecar_labels,
            dual_nuclei=_dual,
            output_format=_output_format,
        )
    # Nothing measured and nothing retained: a table left under the same name by an earlier
    # run is not this run's output, so it is neither re-derived nor reported.
    reports_table = bool(scene_csvs) or bool(existing_scene_timepoints)
    if streamed is not None:
        sys.stderr.write(
            f"[info] Combined {len(scene_csvs)} scene(s) -> {streamed.total_rows} rows in {streamed.output_path.name}\n"
        )
        _delete_scene_csvs(scene_csvs)
        _copy_latest_params_csv(output_dir, masks_dir)
        output_file = streamed.output_path
        per_scene_files = streamed.per_scene_files
        per_compartment_files = streamed.per_compartment_files
        feature_names = [c for c in streamed.columns if c.startswith("gpu_")]
        num_features = len(feature_names)
        total_objects = streamed.total_rows
    elif not reports_table:
        total_objects, num_features, feature_names = 0, 0, []
    else:
        total_objects, num_features, feature_names, per_scene_files, per_compartment_files = _combine_in_memory(
            scene_csvs,
            output_file,
            existing_scene_timepoints=existing_scene_timepoints,
            dual_nuclei=_dual,
            split_by_scene=split_by_scene,
            compartments=compartments,
            params=params,
        )
        _copy_latest_params_csv(output_dir, masks_dir)

    # One row per structure object (one-to-many with nuclei/cells): a table per engine and channel.
    if scene_csvs:
        try:
            write_structure_object_tables(
                output_file,
                pd.concat(structure_object_frames, ignore_index=True) if structure_object_frames else pd.DataFrame(),
                structure_measured,
                retain_existing=bool(existing_scene_timepoints),
            )
        except Exception as e:
            # Not a warning: with feat_skip_if_exists the main table would make the next run
            # skip these timepoints, so their object rows would never be written.
            raise RuntimeError(
                f"Feature extraction wrote {output_file.name} but could not write the structure object tables "
                f"({output_file.stem}_structure_*.csv): {e}. Fix the cause and rerun with "
                "feat_skip_if_exists off so all tables are rebuilt together."
            ) from e

    # Nellie's own feature tables (seg_nellie_features), gathered per scene from the
    # structure folders. They are complete segmentation outputs, so every scene is read, whatever the feat_struct_* toggles.
    try:
        write_nellie_feature_tables(
            output_file,
            [
                (
                    scene,
                    structure_scene_dirs(
                        _struct_segmented_root, scene if scene != "default" else None, _struct_preferred_input
                    ),
                )
                for scene, _smd, _srd in scene_info
            ],
        )
    except Exception as e:  # noqa: BLE001 - the main feature table is already written
        sys.stderr.write(f"[warn] Failed to collect Nellie feature tables: {e}\n")

    # Plate columns go on the FINISHED table, after the CP merge and the skip-if-exists
    # merge, so every writer path ends with the same Metadata_* columns.
    if reports_table and plate_metadata is not None and safe_path_exists(output_file):
        from bfs2.io.plate_metadata import attach_plate_metadata

        n_rows = attach_plate_metadata(output_file, plate_metadata)
        sys.stderr.write(f"[info] Attached plate metadata to {n_rows} object rows in {Path(output_file).name}\n")

    result = {
        "num_objects": total_objects,
        "num_features": num_features,
        "feature_names": feature_names,
        "output_path": output_file if reports_table else None,
    }
    if per_scene_files:
        result["per_scene_files"] = [str(p) for p in per_scene_files]
    if per_compartment_files:
        result["per_compartment_files"] = [str(p) for p in per_compartment_files]
    return result
