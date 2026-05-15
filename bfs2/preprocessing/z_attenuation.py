"""Z-attenuation and photobleaching correction.

This module provides complete z-attenuation and photobleaching correction
for 3D time-series microscopy data.

The z-attenuation correction handles BOTH:
- Z-attenuation correction (depth-dependent signal loss)
- Time-dependent photobleaching correction

Diagnostic outputs are saved to:
- QC_Diagnostics/Normalization_QC.pdf (plots)
- QC_Diagnostics/z_time_gains.csv (per-slice gains)
- QC_Diagnostics/time_model_params.csv (time fit parameters)
- QC_Diagnostics/time_model_series.csv (time series data)
- QC_Diagnostics/z_fit_params.csv (z fit parameters)

Performance Optimization
------------------------
For batch processing with scene subfolders, the module supports nested parallelism:

1. **Subfolder-level parallelism**: `scene_workers` parameter (in z_atten_batch_from_csv)
2. **File-level parallelism**: `workers` parameter (within each subfolder)

**Total concurrent threads** = scene_workers x workers

Recommended Configurations:
- **Small batches (2-4 subfolders)**: scene_workers=2, workers=2 -> 4 threads
- **Many subfolders (>4)**: scene_workers=4, workers=1 -> 4 threads
- **CPU-only processing**: scene_workers=min(subfolders, CPU cores)
- **GPU with limited memory**: Lower scene_workers to avoid OOM errors

Performance Impact:
- Sequential (scene_workers=1): 4 subfolders x 5 min = 20 min total
- Parallel (scene_workers=4): 4 subfolders x 5 min = ~5 min total (4x speedup)

Example (Batch Processing)
---------------------------
>>> from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv
>>> from pathlib import Path
>>> import pandas as pd
>>>
>>> # Setup dataset paths
>>> dataset_paths = pd.DataFrame({
...     'path': ['data/file1.czi', 'data/file2.czi'],
...     'valid': [True, True],
...     'selected': [True, True]
... })
>>>
>>> # Process with parallel subfolder execution
>>> z_atten_batch_from_csv(
...     dataset_paths=dataset_paths,
...     output_base_dir=Path("output/AttenuationCorrected"),
...     params={'zatt_use_gpu': True, 'cpu_workers': 2},
...     scene_workers=2  # Process 2 subfolders in parallel
... )

Example (Single Dataset)
-------------------------
>>> from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction
>>>
>>> run_z_attenuation_correction(
...     input_dir="BlackRefSubtracted/",
...     output_dir="AttenuationCorrected/",
...     use_gpu=True,
...     z_model="exp",
...     time_model="auto",
...     max_gain=10.0,
...     save_plots=True
... )
"""

from __future__ import annotations

import csv
import gc
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from tifffile import TiffWriter, imread, imwrite
from tifffile import memmap as tiff_memmap
from tqdm import tqdm

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    resolve_gpu_devices,
)
from bfs2.utils.xp import HAS_CUPY as _HAVE_CUPY
from bfs2.utils.xp import xp_median, xp_percentile

logger = logging.getLogger(__name__)

# Import debug utilities
try:
    from ..utils.debug_utils import BatchProgressLogger, PerformanceTimer, log_array_operation, log_file_io, log_step
except ImportError:
    # Fallback if debug_utils not available
    def log_step(msg, debug_mode=True):
        pass

    def log_file_io(*args, **kwargs):
        pass

    def log_array_operation(*args, **kwargs):
        pass

    class PerformanceTimer:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class BatchProgressLogger:
        def __init__(self, *args, **kwargs):
            pass

        def update(self, *args):
            pass

        def finish(self):
            pass


class PipelinedTiffSaver:
    """Async saver for z-attenuation output files.

    Writes TIFF files in background threads to overlap I/O with compute,
    improving overall throughput by keeping disk utilization high.
    """

    def __init__(self, max_pending: int = 4):
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="zatt_saver")
        self.futures: list[Future] = []
        self.max_pending = max_pending

    def save_async(
        self,
        path: Path,
        data: np.ndarray,
        compress: bool = True,
        compression: str = "zstd",
        photometric: str = "minisblack",
    ):
        """Queue a save operation to run in background."""
        # Limit queue depth to avoid memory accumulation
        while len([f for f in self.futures if not f.done()]) >= self.max_pending:
            time.sleep(0.01)

        future = self.executor.submit(self._write_tiff, path, data, compress, compression, photometric)
        self.futures.append(future)

        # Clean up completed futures
        self.futures = [f for f in self.futures if not f.done()]

    @staticmethod
    def _write_tiff(path: Path, data: np.ndarray, compress: bool, compression: str, photometric: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            try:
                imwrite(
                    str(path),
                    data,
                    bigtiff=True,
                    photometric=photometric,
                    compression=compression,
                    compressionargs={"level": 3},
                    metadata={"axes": "ZYX"},
                )
            except TypeError:
                # Fallback for older tifffile versions
                imwrite(
                    str(path),
                    data,
                    bigtiff=True,
                    photometric=photometric,
                    compression=compression,
                    metadata={"axes": "ZYX"},
                )
        else:
            imwrite(str(path), data, bigtiff=True, photometric=photometric, metadata={"axes": "ZYX"})

    def wait_all(self):
        """Wait for all pending saves to complete."""
        for future in self.futures:
            try:
                future.result()
            except Exception as e:
                logging.error(f"Error in async save: {e}")
        self.futures.clear()

    def shutdown(self):
        """Shutdown the executor."""
        self.wait_all()
        self.executor.shutdown(wait=True)


# ---------------- GPU (CuPy) ----------------
try:
    import cupy as cp
except Exception:
    cp = None  # type: ignore

# ---------------- Utils ----------------
CHAN_TIME_RE = re.compile(r"_(\d{3,4}|C\d+)_T(\d+)", re.IGNORECASE)


def parse_channel_time(fname: str) -> tuple[str, int]:
    """Parse channel and time index from filename."""
    m = CHAN_TIME_RE.search(fname)
    if not m:
        return ("UNK", 0)
    return m.group(1), int(m.group(2))


def _extract_channel_from_filename(filename: str, channel_names: list[str]) -> str | None:
    """Extract channel name from filename.

    Tries multiple patterns to match filename to channel names:
    1. Channel index pattern (_C0_, _C1_, etc.) -> maps to channel_names[idx]
    2. Direct channel name match (channel name appears in filename)
    3. Wavelength/number pattern (_488_, _640_, etc.)

    Parameters
    ----------
    filename : str
        Filename to parse (e.g., "sample_C0_T001.tif")
    channel_names : List[str]
        List of channel names from metadata (e.g., ['Brightfield', 'mEGFP'])

    Returns
    -------
    Optional[str]
        Matched channel name, or None if no match found

    Examples
    --------
    >>> _extract_channel_from_filename("sample_C0_T001.tif", ['Brightfield', 'mEGFP'])
    'Brightfield'
    >>> _extract_channel_from_filename("sample_mEGFP_T001.tif", ['Brightfield', 'mEGFP'])
    'mEGFP'
    """
    if not channel_names:
        return None

    # Try channel index pattern (_C0_, _C1_, etc.)
    match = re.search(r"_C(\d+)_", filename)
    if match:
        ch_idx = int(match.group(1))
        if 0 <= ch_idx < len(channel_names):
            return channel_names[ch_idx]

    # Try direct channel name match (case-insensitive)
    filename_lower = filename.lower()
    for ch_name in channel_names:
        if ch_name.lower() in filename_lower:
            return ch_name

    # Try numeric pattern (wavelength, etc.)
    # Extract numbers that might be channel indicators
    numbers = re.findall(r"_(\d{3,4})_", filename)
    for num in numbers:
        for ch_name in channel_names:
            if num in ch_name:
                return ch_name

    return None


def _get_channel_names_from_files(files: list[Path], params: dict[str, Any] | None = None) -> list[str]:
    """Extract channel names ONLY from processing_parameters.csv.

    This function exclusively uses ch0_name, ch1_name, ch2_name from params.
    No fallback to metadata extraction or filename patterns.
    LoadData step must extract and save these fields to processing_parameters.csv.

    Parameters
    ----------
    files : List[Path]
        List of file paths (not used, kept for API compatibility)
    params : Optional[Dict[str, Any]]
        Parameters dict from processing_parameters.csv (REQUIRED)

    Returns
    -------
    List[str]
        List of channel names from params (e.g., ['Brightfield', 'mEGFP', 'CollagenIV'])

    Raises
    ------
    ValueError
        If params is None or channel metadata is missing
    """
    if not params:
        raise ValueError(
            "CRITICAL ERROR: No params dict provided. "
            "processing_parameters.csv must be loaded before running z-attenuation correction."
        )

    logging.info(f"DEBUG: params dict has {len(params)} keys")
    channel_count = params.get("channel_count", 0)
    logging.info(f"DEBUG: channel_count = '{channel_count}', type = {type(channel_count)}")

    if not channel_count or int(channel_count) == 0:
        # Auto-detect channel count from TIFF filenames (_C0_, _C1_, etc.)
        import re

        chan_re = re.compile(r"_C(\d+)[_.]")
        detected = set()
        for f in files:
            m = chan_re.search(f.name)
            if m:
                detected.add(int(m.group(1)))
        if detected:
            channel_count = len(detected)
            params["channel_count"] = str(channel_count)
            logging.info(f"Auto-detected channel_count={channel_count} from filenames (channels: {sorted(detected)})")
            # Auto-set channel names as C0, C1, etc. if not already set
            for idx in sorted(detected):
                if not params.get(f"ch{idx}_name"):
                    params[f"ch{idx}_name"] = f"C{idx}"
        else:
            raise ValueError(
                "CRITICAL ERROR: channel_count not found in processing_parameters.csv "
                "and could not be auto-detected from filenames. "
                "Run 'Load Data' and 'Save Data Settings' to populate channel metadata first."
            )

    try:
        channel_count = int(channel_count)
        channel_names = []
        missing_channels = []

        for i in range(channel_count):
            ch_name = params.get(f"ch{i}_name", "")
            if ch_name:
                channel_names.append(ch_name)
                logging.info(f"  Found: ch{i}_name = '{ch_name}'")
            else:
                missing_channels.append(f"ch{i}_name")
                logging.error(f"  MISSING: ch{i}_name not found in params")

        if len(channel_names) == channel_count:
            logging.info(f"Successfully loaded channel names from processing_parameters.csv: {channel_names}")
            return channel_names
        else:
            raise ValueError(
                f"CRITICAL ERROR: Incomplete channel metadata in processing_parameters.csv. "
                f"Found {len(channel_names)}/{channel_count} channel names. "
                f"Missing: {missing_channels}. "
                f"Run 'Load Data' and 'Save Data Settings' to fix this."
            )
    except (ValueError, KeyError) as e:
        raise ValueError(f"CRITICAL ERROR: Failed to parse channel names from params: {e}") from e


def _open_stack(path: Path, use_memmap: bool):
    """Open a TIFF stack with optional memory mapping."""
    if use_memmap:
        try:
            return tiff_memmap(str(path))
        except Exception:
            return imread(str(path))
    return imread(str(path))


# ---------------- Percentiles ----------------
def _percentiles_multi_chunked(
    arr3d, qs: list[float], use_gpu: bool, xy_stride: int = 1, z_chunk: int = 8
) -> np.ndarray:
    """Per-slice percentiles for qs (0..100). Returns (len(qs), Z)."""
    if xy_stride < 1:
        xy_stride = 1
    Z = int(arr3d.shape[0])
    out = np.empty((len(qs), Z), np.float32)
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(arr3d, dtype=cp.float32)
        if xy_stride > 1:
            g = g[:, ::xy_stride, ::xy_stride]
        qs_cp = cp.asarray(qs, dtype=cp.float32)
        for s in range(0, Z, z_chunk):
            ge = g[s : s + z_chunk]
            if ge.size == 0:
                break
            flat = ge.reshape(ge.shape[0], -1)
            p = cp.percentile(flat, qs_cp, axis=1, method="linear")
            out[:, s : s + ge.shape[0]] = cp.asnumpy(p).astype(np.float32, copy=False)
    else:
        a = np.asarray(arr3d, dtype=np.float32)
        if xy_stride > 1:
            a = a[:, ::xy_stride, ::xy_stride]
        for s in range(0, Z, z_chunk):
            ae = a[s : s + z_chunk]
            flat = ae.reshape(ae.shape[0], -1)
            try:
                p = xp_percentile(flat, qs, axis=1)
            except TypeError:
                p = xp_percentile(flat, qs, axis=1)
            out[:, s : s + ae.shape[0]] = p.astype(np.float32, copy=False)
    return out


def _smooth_1d(x: np.ndarray, model: str, window: int) -> np.ndarray:
    """Smooth 1D array using exponential fit or moving average."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n < 3 or model == "none":
        return x
    if model == "exp":
        idx = np.arange(n, dtype=np.float32)
        b, a = np.polyfit(idx, np.log(np.clip(x, 1e-9, None)), 1)
        return np.exp(a + b * idx).astype(np.float32)
    # Moving-average with reflect padding to avoid endpoint artifacts
    w = max(3, min(window, n))
    k = max(1, w // 2)
    ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
    x_pad = np.pad(x, (k, k), mode="reflect")
    y = np.convolve(x_pad, ker, mode="valid")
    return y.astype(np.float32)


def _rmse_log(a, b):
    """Compute RMSE in log space."""
    a = np.log(np.clip(np.asarray(a, dtype=np.float32), 1e-9, None))
    b = np.log(np.clip(np.asarray(b, dtype=np.float32), 1e-9, None))
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------- Z gain (fit OR reuse) ----------------
def compute_z_gain(
    arr3d,
    q_bg: float,
    q_hi: float,
    z_model: str,
    max_gain: float,
    use_gpu: bool,
    xy_stride: int = 1,
    z_chunk: int = 8,
    boost_only_z: bool = False,
    target_percentile: float = 50.0,
    # Z threshold boosting
    z_boost_min_index: int | None = None,
    z_boost_min_frac: float | None = None,
    z_boost_min_auto: str = "none",  # 'none'|'max_hi'|'max_stat'|'fit_start'
    # Z exp fit start
    z_fit_auto: str = "none",
    z_fit_min_index: int | None = None,
    # REUSE Z
    reuse_params: dict | None = None,
    # SNR
    snr_lo_q: float = 16.0,
    snr_hi_q: float = 84.0,
) -> tuple[dict[str, np.ndarray], float]:
    """
    Compute per-slice stats and gains.
    If reuse_params is provided, we do NOT fit; instead we reconstruct stat_model from (a,b,z_fit_start)
    and compute bg + noise percentiles only. hi for logging is estimated as bg + stat_model.
    """
    Z = arr3d.shape[0]

    # ---------- REUSE PATH ----------
    if reuse_params is not None:
        z_fit_start = int(reuse_params.get("z_fit_start", 0))
        a = float(reuse_params.get("z_exp_a", 0.0))
        b = float(reuse_params.get("z_exp_b", 0.0))
        target = float(reuse_params.get("target_value", 1.0))

        idx_tail = np.arange(z_fit_start, Z, dtype=np.float32)
        tail = np.exp(a + b * (idx_tail - float(z_fit_start))).astype(np.float32)
        stat_model = np.empty((Z,), np.float32)
        stat_model[z_fit_start:] = tail
        stat_model[:z_fit_start] = float(tail[0]) if len(tail) else 1.0

        qs = [q_bg, snr_lo_q, snr_hi_q]
        P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
        bg, qlo, qhi = P[0], P[1], P[2]
        noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
        snr_pre = (stat_model / noise_sigma).astype(np.float32)

        # AUTO boost threshold on reuse
        thr_auto = 0
        if z_boost_min_auto == "fit_start":
            thr_auto = z_fit_start
        elif z_boost_min_auto == "max_stat":
            thr_auto = int(np.argmax(stat_model))
        elif z_boost_min_auto == "max_hi":
            hi_est = bg + stat_model
            thr_auto = int(np.argmax(hi_est))

        thr = thr_auto
        if z_boost_min_frac is not None:
            thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
        if z_boost_min_index is not None:
            thr = max(thr, int(z_boost_min_index))

        gain_z_raw = target / np.clip(stat_model, 1e-6, None)
        gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)
        if thr > 0:
            if boost_only_z:
                gain_z[:thr] = 1.0
            else:
                gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

        info = {
            "bg": bg.astype(np.float32),
            "hi": (bg + stat_model).astype(np.float32),
            "stat": stat_model.copy(),
            "stat_model": stat_model.astype(np.float32),
            "gain_z_raw": gain_z_raw.astype(np.float32),
            "gain_z": gain_z,
            "noise_sigma": noise_sigma,
            "snr_pre": snr_pre,
            "z_fit_start": int(z_fit_start),
            "z_exp_a": float(a),
            "z_exp_b": float(b),
            "z_model_used": "exp",
        }
        return info, target

    # ---------- FIT PATH ----------
    qs = [q_bg, q_hi, snr_lo_q, snr_hi_q]
    P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
    bg, hi, qlo, qhi = P[0], P[1], P[2], P[3]
    stat = np.clip(hi - bg, 1e-6, None).astype(np.float32)
    noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
    snr_pre = (stat / noise_sigma).astype(np.float32)

    # z_fit_start selection
    z_fit_start = 0
    if z_fit_min_index is not None:
        z_fit_start = int(np.clip(int(z_fit_min_index), 0, max(0, Z - 3)))
    elif z_fit_auto == "max_hi":
        z_fit_start = int(np.argmax(hi))
        z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z - 3)))
    elif z_fit_auto == "max_stat":
        z_fit_start = int(np.argmax(stat))
        z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z - 3)))

    # model along z
    if z_model == "exp":
        idx_tail = np.arange(z_fit_start, Z, dtype=np.float32)
        y_tail = np.log(np.clip(stat[z_fit_start:], 1e-9, None))
        if len(idx_tail) < 3:
            stat_model = _smooth_1d(stat, model="ma", window=5)
            z_exp_a = np.nan
            z_exp_b = np.nan
            z_model_used = "ma"
        else:
            z_exp_b, z_exp_a = np.polyfit(idx_tail - float(z_fit_start), y_tail, 1)
            tail = np.exp(z_exp_a + z_exp_b * (idx_tail - float(z_fit_start))).astype(np.float32)
            stat_model = np.empty_like(stat, dtype=np.float32)
            stat_model[z_fit_start:] = tail
            stat_model[:z_fit_start] = float(tail[0])
            z_model_used = "exp"
    else:
        stat_model = _smooth_1d(stat, model=z_model, window=9)
        z_exp_a = np.nan
        z_exp_b = np.nan
        z_model_used = z_model

    target = float(xp_percentile(stat, float(target_percentile)))
    gain_z_raw = target / np.clip(stat_model, 1e-6, None)
    gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)

    # AUTO boost threshold on fit path
    thr_auto = 0
    if z_boost_min_auto == "fit_start":
        thr_auto = z_fit_start
    elif z_boost_min_auto == "max_stat":
        thr_auto = int(np.argmax(stat))
    elif z_boost_min_auto == "max_hi":
        thr_auto = int(np.argmax(hi))

    thr = thr_auto
    if z_boost_min_frac is not None:
        thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
    if z_boost_min_index is not None:
        thr = max(thr, int(z_boost_min_index))
    if thr > 0:
        if boost_only_z:
            gain_z[:thr] = 1.0
        else:
            gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

    info = {
        "bg": bg.astype(np.float32),
        "hi": hi.astype(np.float32),
        "stat": stat,
        "stat_model": stat_model.astype(np.float32),
        "gain_z_raw": gain_z_raw.astype(np.float32),
        "gain_z": gain_z,
        "noise_sigma": noise_sigma,
        "snr_pre": snr_pre,
        "z_fit_start": int(z_fit_start),
        "z_exp_a": float(z_exp_a),
        "z_exp_b": float(z_exp_b),
        "z_model_used": z_model_used,
    }
    return info, target


# ---------------- apply (STREAMING), original dtype, uniform scale_factor ----------------
def apply_and_write_full(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric="minisblack",
):
    """Apply gains to full volume and write once via imwrite after squeezing axes."""
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(vol3d, dtype=cp.float32)
        bg = cp.asarray(info["bg"], dtype=cp.float32)[:, None, None]
        gz = cp.asarray(info["gain_z"], dtype=cp.float32)[:, None, None]
        out = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out = cp.clip(out, 0, float(dtype_max_val)).astype(dtype, copy=False)
        else:
            out = cp.maximum(out, 0).astype(dtype, copy=False)
        out_np = cp.asnumpy(out)
        del g, bg, gz, out
    else:
        a = vol3d.astype(np.float32, copy=False)
        bg = info["bg"][:, None, None]
        gz = info["gain_z"][:, None, None]
        tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out_np = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
        else:
            out_np = np.maximum(tmp, 0).astype(dtype, copy=False)

    out_np = np.squeeze(out_np)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        try:
            # Use zstd for faster compression with similar ratio (releases GIL)
            imwrite(
                str(out_path),
                out_np,
                photometric=photometric,
                compression="zstd",
                compressionargs={"level": 3},
                metadata={"axes": "ZYX"},
            )
        except TypeError:
            imwrite(str(out_path), out_np, photometric=photometric, compression="zstd", metadata={"axes": "ZYX"})
    else:
        imwrite(str(out_path), out_np, photometric=photometric, metadata={"axes": "ZYX"})


def apply_and_write_streaming(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    z_apply_chunk: int,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric="minisblack",
):
    """Apply in z-chunks and write each page directly; avoids allocating a full output array."""
    dtype = vol3d.dtype
    Z = int(vol3d.shape[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with TiffWriter(str(out_path), bigtiff=True) as tw:
        _height, _width = int(vol3d.shape[1]), int(vol3d.shape[2])
        dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
        page_num = 0
        for s in range(0, Z, z_apply_chunk):
            e = min(Z, s + z_apply_chunk)
            if use_gpu and _HAVE_CUPY:
                g = cp.asarray(vol3d[s:e], dtype=cp.float32)
                bg = cp.asarray(info["bg"][s:e], dtype=cp.float32)[:, None, None]
                gz = cp.asarray(info["gain_z"][s:e], dtype=cp.float32)[:, None, None]
                chunk = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    chunk = cp.clip(chunk, 0, float(dtype_max_val)).astype(dtype, copy=False)
                else:
                    chunk = cp.maximum(chunk, 0).astype(dtype, copy=False)
                buf = cp.asnumpy(chunk)
                del g, bg, gz, chunk
            else:
                a = vol3d[s:e].astype(np.float32, copy=False)
                bg = info["bg"][s:e][:, None, None]
                gz = info["gain_z"][s:e][:, None, None]
                tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    buf = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
                else:
                    buf = np.maximum(tmp, 0).astype(dtype, copy=False)

            page_num += buf.shape[0]

            if compress:
                try:
                    tw.write(buf, photometric=photometric, compression="zstd", compressionargs={"level": 3})
                except TypeError:
                    tw.write(buf, photometric=photometric, compression="zstd")
            else:
                tw.write(buf, photometric=photometric)
            del buf


def apply_and_write_full_async(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    saver: PipelinedTiffSaver,
    photometric="minisblack",
):
    """Apply gains to full volume and queue async write via PipelinedTiffSaver.

    This variant returns immediately after queuing the write, allowing the caller
    to continue processing while I/O happens in the background.
    """
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(vol3d, dtype=cp.float32)
        bg = cp.asarray(info["bg"], dtype=cp.float32)[:, None, None]
        gz = cp.asarray(info["gain_z"], dtype=cp.float32)[:, None, None]
        out = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out = cp.clip(out, 0, float(dtype_max_val)).astype(dtype, copy=False)
        else:
            out = cp.maximum(out, 0).astype(dtype, copy=False)
        out_np = cp.asnumpy(out)
        del g, bg, gz, out
    else:
        a = vol3d.astype(np.float32, copy=False)
        bg = info["bg"][:, None, None]
        gz = info["gain_z"][:, None, None]
        tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out_np = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
        else:
            out_np = np.maximum(tmp, 0).astype(dtype, copy=False)

    out_np = np.squeeze(out_np)
    # Queue async write - returns immediately
    saver.save_async(out_path, out_np, compress, photometric=photometric)


# ---------------- time stat & model chooser ----------------
def estimate_time_stat(
    arr,
    q_bg: float,
    q_hi: float,
    z_model: str,
    use_gpu: bool,
    prepass_fast: bool,
    xy_stride: int,
    nz_samples: int,
    z_chunk: int,
    snr_lo_q: float,
    snr_hi_q: float,
    z_indices: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray | None]:
    r"""Return (median_z(\hat{Δ}_z), median_z SNR, z_indices_used) for the file.

    Parameters
    ----------
    z_indices : np.ndarray | None
        If provided, use these z-plane indices for all calculations instead of
        computing them fresh. This ensures consistent z-plane sampling across
        all timepoints for accurate time curve comparison.

    Returns
    -------
    tuple[float, float, np.ndarray | None]
        (stat, snr, z_indices_used) where z_indices_used is the z-planes that were
        actually sampled (either the provided z_indices or newly computed ones).
    """
    z_indices_used = None

    def _one(vol3d) -> tuple[float, float]:
        nonlocal z_indices_used
        Z = vol3d.shape[0]
        if prepass_fast:
            # Use cached z_indices if provided, otherwise compute fresh
            if z_indices is not None:
                z_idx = z_indices
            else:
                z_idx = (
                    np.arange(Z, dtype=int)
                    if nz_samples >= Z
                    else np.linspace(0, Z - 1, nz_samples).round().astype(int)
                )
            z_indices_used = z_idx  # Record which z-planes were used
            P = _percentiles_multi_chunked(
                vol3d[z_idx], [q_bg, q_hi, snr_lo_q, snr_hi_q], use_gpu, xy_stride=xy_stride, z_chunk=z_chunk
            )
            stat = (P[1] - P[0]).astype(np.float32)
            noise_sigma = 0.5 * np.clip(P[3] - P[2], 1e-6, None).astype(np.float32)
            stat_model = _smooth_1d(stat, model=z_model, window=5)
            snr_z = stat / np.clip(noise_sigma, 1e-6, None)
            return float(xp_median(stat_model)), float(xp_median(snr_z))
        # Full z-stack mode (no subsampling)
        z_indices_used = np.arange(Z, dtype=int)
        P = _percentiles_multi_chunked(vol3d, [q_bg, q_hi, snr_lo_q, snr_hi_q], use_gpu, xy_stride=1, z_chunk=z_chunk)
        stat = (P[1] - P[0]).astype(np.float32)
        noise_sigma = 0.5 * np.clip(P[3] - P[2], 1e-6, None).astype(np.float32)
        stat_model = _smooth_1d(stat, model=z_model, window=9)
        snr_z = stat / np.clip(noise_sigma, 1e-6, None)
        return float(xp_median(stat_model)), float(xp_median(snr_z))

    if arr.ndim == 4:
        vals = [_one(arr[c]) for c in range(arr.shape[0])]
        return float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals])), z_indices_used
    stat, snr = _one(arr)
    return stat, snr, z_indices_used


def choose_time_model(
    stats_t: np.ndarray, time_window: int, time_edge_trim: int = 3, auto_exp_margin: float = 0.98
) -> tuple[str, np.ndarray, np.ndarray, float, float, float, float]:
    """Return (model_name, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b).

    - Exponential fit is computed on a lightly smoothed and edge-trimmed series to
      better follow trends and reduce endpoint influence.
    - Moving average uses reflect padding to avoid sharp end slopes.
    """
    n = len(stats_t)
    idx_full = np.arange(n, dtype=np.float32)
    # Smooth series for robust exponential fitting
    smooth_w = max(3, min(time_window, max(3, n // 3)))
    s_for_fit = _smooth_1d(stats_t, model="ma", window=int(smooth_w))
    et = int(max(0, min(time_edge_trim, max(0, (n - 3) // 2))))
    if n - 2 * et < 3:
        et = 0
    idx = np.arange(et, n - et, dtype=np.float32)
    y = np.log(np.clip(s_for_fit[et : n - et], 1e-9, None)) if et > 0 else np.log(np.clip(s_for_fit, 1e-9, None))
    if len(idx) == 0:
        idx = idx_full
        y = np.log(np.clip(s_for_fit, 1e-9, None))
    b, a = np.polyfit(idx, y, 1)
    model_exp = np.exp(a + b * idx_full).astype(np.float32)
    model_ma = _smooth_1d(stats_t, model="ma", window=time_window)
    # RMSE calculation: Use smoothed data for exp (since fit was on smoothed data)
    # This ensures RMSE reflects actual fit quality, not mismatch with noisy raw data.
    # For MA, use raw data since MA inherently handles noise.
    rmse_exp = _rmse_log(s_for_fit, model_exp)  # Compare smoothed to smoothed-fit
    rmse_ma = _rmse_log(stats_t, model_ma)  # Compare raw to MA (which is itself a smoother)
    is_monotone = np.all(np.diff(model_exp) <= 1e-12)
    use_exp = (rmse_exp <= float(auto_exp_margin) * rmse_ma) and is_monotone
    return ("exp" if use_exp else "ma", model_exp, model_ma, rmse_exp, rmse_ma, float(a), float(b))


def _release_gpu_pools(devices):
    """Drain CuPy memory pools on each device after worker pool shutdown.

    Safe to call from a single thread once all GPU workers have completed —
    this is what replaces the racy per-worker ``free_all_blocks()`` calls.
    """
    if not devices or not _HAVE_CUPY:
        return
    for dev in devices:
        with bind_gpu_device(dev):
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass


def _dispatch_apply_loop(
    files,
    process_file,
    consume,
    workers: int,
    use_gpu: bool,
    gpu_devices,
    slots_per_gpu,
    vram_per_slot_gb: float,
):
    """Run ``process_file`` over ``files`` and feed results to ``consume``.

    Three modes:
    - ``workers <= 1``: serial loop.
    - GPU available: one ``ThreadPoolExecutor`` of size
      ``n_gpus * slots_per_gpu`` with each task pinned via
      ``GPUDeviceScheduler.acquire_any()`` for round-robin device binding
      with per-device concurrency.
    - CPU fallback: original ``ThreadPoolExecutor(workers)``.

    Returns the list of devices the scheduler was constructed with (empty in
    CPU/serial modes) so the caller can release the matching CuPy pools.
    """
    scheduler_devices: list[int] = []

    if workers <= 1:
        for p in tqdm(files, desc="[Process] Apply Z+Time gains"):
            r, it = process_file(p)
            consume(r, it)
        return scheduler_devices

    scheduler_devices = resolve_gpu_devices(gpu_devices, fallback=0, use_gpu=True) if (use_gpu and _HAVE_CUPY) else []

    if scheduler_devices:
        if slots_per_gpu is None:
            tuned = [
                autotune_gpu_slots_per_device(
                    requested_slots=None,
                    n_workers=int(workers),
                    device=dev,
                    vram_per_slot_gb=float(vram_per_slot_gb),
                )
                for dev in scheduler_devices
            ]
            spd = max(1, min(tuned)) if tuned else 1
        else:
            spd = max(1, int(slots_per_gpu))

        scheduler = GPUDeviceScheduler(
            devices=scheduler_devices,
            slots_per_device=spd,
            use_gpu=True,
            label="z_attenuation",
        )
        logging.info(
            f"Multi-GPU z-attenuation: devices={scheduler_devices} x {spd} "
            f"slot(s)/device = {scheduler.total_slots} concurrent file(s) "
            f"across {len(files)} file(s)"
        )

        def _submit(p):
            with scheduler.acquire_any():
                return process_file(p)

        pool_size = scheduler.total_slots
    else:

        def _submit(p):
            return process_file(p)

        pool_size = int(workers)

    with ThreadPoolExecutor(max_workers=pool_size) as ex:
        futs = {ex.submit(_submit, p): p for p in files}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[Process] Apply Z+Time gains"):
            r, it = fut.result()
            consume(r, it)

    return scheduler_devices


# ---------------- main internal run function ----------------
def _run_z_normalization(
    input_dir: str,
    output_dir: str,
    pattern: str = "*_T*.tif",
    recursive: bool = False,
    use_gpu: bool = True,
    apply_gain: bool = True,
    write_images: bool = True,
    suffix: str = "",
    q_bg: float = 10.0,
    q_hi: float = 99.5,
    z_model: str = "exp",  # 'exp' | 'ma' | 'none'
    time_model: str = "auto",  # 'exp' | 'ma' | 'auto' | 'none'
    time_window: int = 7,
    time_edge_trim: int = 3,
    time_auto_exp_margin: float = 0.98,
    max_gain: float = 10.0,
    overwrite: bool = True,
    csv_name: str = "z_time_gains.csv",
    # GPU/memory knobs
    z_chunk: int = 32,
    # FAST prepass
    prepass_fast: bool = True,
    xy_stride: int = 16,
    nz_samples: int = 5,
    # Full pass stats stride (apply is full-res)
    full_xy_stride: int = 2,
    # Boost & targets
    boost_only_z: bool = True,
    boost_only_t: bool = True,
    target_percentile: float = 60.0,
    # Z threshold boosting
    z_boost_min_index: int | None = None,
    z_boost_min_frac: float | None = None,
    z_boost_min_auto: str = "none",  # 'none'|'max_hi'|'max_stat'|'fit_start'
    # Z exponential fit start
    z_fit_auto: str = "max_hi",  # 'none'|'max_hi'|'max_stat'
    z_fit_min_index: int | None = None,
    # Time anchoring
    time_anchor_avg_n: int = 1,
    time_anchor_index: int | None = None,
    time_freeze_until: int | None = None,
    # Apply chunk size & anti-clip scale
    z_apply_chunk: int = 64,  # Increased from 16 for better I/O batching
    safety_headroom: float = 0.98,
    # SNR quantiles
    snr_lo_q: float = 16.0,
    snr_hi_q: float = 84.0,
    # I/O & memory
    stream_write: bool = False,
    read_memmap: bool = True,
    async_write: bool = True,  # Enable pipelined async writes for better throughput
    # Parallelism, plots, compression
    workers: int = 2,
    save_plots: bool = True,
    plots_pdf_name: str = "Normalization_QC.pdf",
    tiff_compress: bool = True,
    # Export / reuse time fits
    save_fits: bool = True,
    time_params_csv: str = "time_model_params.csv",
    time_series_csv: str = "time_model_series.csv",
    reuse_time_params: str | None = None,
    reuse_time_series: str | None = None,
    # Export / reuse Z fits
    save_z_fits: bool = True,
    z_fits_csv: str = "z_fit_params.csv",
    reuse_z_fits: str | None = None,
    skip_if_exists: bool = False,
    channels_to_process: list[str] | None = None,
    params_dict: dict[str, Any] | None = None,
    regenerate_plots_only: bool = False,
    diag_data_file: str = "z_attenuation_diag.pkl",
    gpu_devices: list[int] | str | None = "auto",
    slots_per_gpu: int | None = None,
    vram_per_slot_gb: float = 3.0,
):
    """Internal function that performs z-attenuation and photobleaching correction.

    If channels_to_process is provided, only files matching those channel names
    will be processed. Channel matching is done via filename pattern matching.

    params_dict contains parameters from processing_parameters.csv, used as source
    of truth for channel names (ch0_name, ch1_name, etc.).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if use_gpu and not _HAVE_CUPY:
        logging.warning("CuPy not available; falling back to NumPy (CPU).")
        use_gpu = False

    in_dir, out_dir = Path(input_dir), Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in (in_dir.rglob(pattern) if recursive else in_dir.glob(pattern)) if p.is_file()])
    if not files:
        logging.error("No files matched pattern.")
        return

    # Early exit: Check if ALL output files already exist
    # Skip if: (a) all outputs exist AND (b) either plots not requested or plots already exist
    if skip_if_exists:
        all_outputs_exist = True
        for p in files:
            out_path = out_dir / (p.stem + suffix + p.suffix)
            if not out_path.exists():
                all_outputs_exist = False
                break
        if all_outputs_exist:
            # Check if plots exist when save_plots is True
            plots_exist = not save_plots or Path(plots_pdf_name).exists()
            if plots_exist:
                logging.info(
                    f"All {len(files)} output files already exist. Skipping z-attenuation (including prepass)."
                )
                return

    # ---------- Regenerate plots only mode ----------
    # Load saved diagnostic data and skip all processing
    if regenerate_plots_only:
        import pickle

        diag_path = out_dir / diag_data_file
        if not diag_path.exists():
            logging.error(f"Cannot regenerate plots: diagnostic data file not found at {diag_path}")
            logging.error("Run z-attenuation with save_plots=True first to generate this file.")
            return

        logging.info(f"Loading diagnostic data from {diag_path} for plot regeneration...")
        with open(diag_path, "rb") as f:
            diag_data = pickle.load(f)

        diag = diag_data["diag"]
        # Convert z_overlays keys back from string to tuple
        z_overlays = {tuple(k.rsplit("_", 1)): v for k, v in diag_data["z_overlays"].items()}
        # Fix: convert time index back to int
        z_overlays = {(ch, int(t)): v for (ch, t), v in z_overlays.items()}
        rows = diag_data["rows"]
        by_chan_keys = diag_data["by_chan_keys"]
        time_window = diag_data.get("time_window", time_window)

        # Create minimal by_chan dict for iteration
        by_chan = {ch: [] for ch in by_chan_keys}

        logging.info(f"Loaded: {len(diag)} channel(s), {len(z_overlays)} z_overlay entries, {len(rows)} rows")

        # Jump directly to plot generation
        if save_plots:
            pdf_path = out_dir / plots_pdf_name
            with PdfPages(pdf_path) as pdf:
                # Time curves per channel
                for ch in by_chan.keys():
                    d = diag[ch]
                    stats_t = d["stats_t"]
                    mexp, mma = d["model_exp"], d["model_ma"]
                    rmse_exp, rmse_ma, chosen = d["rmse_exp"], d["rmse_ma"], d["chosen"]
                    a = float(d.get("exp_a", np.nan))
                    b = float(d.get("exp_b", np.nan))
                    t = np.arange(len(stats_t))
                    fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
                    # Add z-plane info to title if available
                    z_idx = d.get("z_indices")
                    z_info = ""
                    if z_idx is not None:
                        if len(z_idx) <= 5:
                            z_info = f" | z-planes: {z_idx.tolist()}"
                        else:
                            z_info = f" | z-planes: [{z_idx[0]}..{z_idx[-1]}] (n={len(z_idx)})"
                    ax1.set_title(f"Time curve (ch {ch}) — chosen: {chosen}{z_info}")
                    ax1.plot(t, stats_t, marker="o", linestyle="", label="M_t data")
                    ax1.plot(t, mexp, label="exp fit")
                    ax1.plot(t, mma, label="MA fit")
                    ax1.set_xlabel("time index")
                    ax1.set_ylabel("median_z(Δ̂_z)")
                    # Right axis for SNR if available
                    snr_t = d.get("snr_t", None)
                    ax2 = ax1.twinx()
                    if snr_t is not None and not (isinstance(snr_t, float) and np.isnan(snr_t)):
                        ax2.plot(t, snr_t, color="purple", linestyle="--", label="SNR")
                        ax2.set_ylabel("SNR (median_z)")
                    # Compose equation text
                    exp_txt = (
                        f"exp: y = exp({a:.3g} + {b:.3g}·t)  |  RMSE={rmse_exp:.4g}"
                        if np.isfinite(a) and np.isfinite(b)
                        else f"exp fit  |  RMSE={rmse_exp:.4g}"
                    )
                    ma_txt = f"MA(window={time_window}, reflect)  |  RMSE={rmse_ma:.4g}"
                    ax1.text(
                        0.99,
                        0.12,
                        exp_txt,
                        transform=ax1.transAxes,
                        va="bottom",
                        ha="right",
                        fontsize=8,
                        bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                    )
                    ax1.text(
                        0.99,
                        0.02,
                        ma_txt,
                        transform=ax1.transAxes,
                        va="bottom",
                        ha="right",
                        fontsize=8,
                        bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                    )
                    # Unified legend
                    lines1, labels1 = ax1.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)

                # Z overlays (Δ_z raw + fitted + post) for first/last time of each channel
                df = pd.DataFrame(rows)
                if df.empty or "channel" not in df.columns:
                    logging.warning("Skipping Z overlay plots: DataFrame missing 'channel' column")
                else:
                    for ch in df["channel"].unique():
                        sub = df[df["channel"] == ch]
                        for t_pick in [sub["time_index"].min(), sub["time_index"].max()]:
                            zz = z_overlays.get((ch, t_pick))
                            if zz is None:
                                continue
                            z = np.arange(len(zz["stat_model"]))
                            fig, ax = plt.subplots(figsize=(7.2, 4.5))
                            ax.plot(z, zz["stat"], "o", markersize=3, label="Δ_z raw")
                            ax.plot(z, zz["stat_model"], "-", label="Δ_z model")
                            ax.plot(z, zz["stat_post"], "--", label="Δ_z post")
                            ax.axhline(
                                zz["target_val"], color="gray", linestyle=":", label=f"target={zz['target_val']:.1f}"
                            )
                            ax.set_xlabel("z index")
                            ax.set_ylabel("Δ̂_z")
                            ax.set_title(f"Z profile (ch {ch}, T={t_pick})")
                            ax.legend(loc="best")
                            fig.tight_layout()
                            pdf.savefig(fig)
                            plt.close(fig)
                            # SNR plot
                            fig2, ax2 = plt.subplots(figsize=(7.2, 4.5))
                            ax2.plot(z, zz["snr_pre"], "o", markersize=3, label="SNR pre")
                            ax2.plot(z, zz["snr_post"], "--", label="SNR post")
                            ax2.set_xlabel("z index")
                            ax2.set_ylabel("SNR")
                            ax2.set_title(f"SNR (ch {ch}, T={t_pick})")
                            ax2.legend(loc="best")
                            fig2.tight_layout()
                            pdf.savefig(fig2)
                            plt.close(fig2)

            logging.info(f"Regenerated PDF -> {pdf_path}")
        return

    # Get full channel list from metadata (prioritizes processing_parameters.csv)
    # Always retrieve channel names for both filtering and C0->name mapping
    logging.info(
        f"DEBUG: About to call _get_channel_names_from_files with params_dict={'present' if params_dict else 'None'}"
    )
    if params_dict:
        logging.info(f"DEBUG: params_dict keys (first 10): {list(params_dict.keys())[:10]}")
    all_channel_names = _get_channel_names_from_files(files, params_dict)

    # Filter files by channel if channels_to_process is specified
    if channels_to_process:
        logging.info(f"Filtering files by channels: {channels_to_process}")
        logging.info(f"Available channels from files: {all_channel_names}")

        # Build expanded filter list that includes both actual names and file codes
        # This handles the case where user selects 'eGFP' but files use 'C1'
        expanded_channels = set(channels_to_process)
        mapped_count = 0

        # If params has channel names, create reverse mapping to file codes
        if params_dict:
            channel_count = params_dict.get("channel_count", 0)
            if channel_count:
                try:
                    channel_count = int(channel_count)
                    for i in range(channel_count):
                        ch_name = params_dict.get(f"ch{i}_name", "")
                        if ch_name and ch_name in channels_to_process:
                            # Add the file code (C0, C1, etc.) to the filter list
                            expanded_channels.add(f"C{i}")
                            logging.info(f"  Mapped '{ch_name}' -> 'C{i}'")
                            mapped_count += 1
                except (ValueError, KeyError):
                    pass

        # If no mappings found, try to infer from all_channel_names
        if mapped_count == 0 and all_channel_names:
            for idx, ch_name in enumerate(all_channel_names):
                if ch_name in channels_to_process:
                    expanded_channels.add(f"C{idx}")
                    logging.info(f"  Inferred mapping '{ch_name}' -> 'C{idx}' from file list")
                    mapped_count += 1

        # If still no mappings, warn and process all (fallback)
        if mapped_count == 0:
            logging.warning(
                f"Could not map selected channels {channels_to_process} to file codes. Processing all channels as fallback."
            )
            expanded_channels = None  # Signal to process all
        else:
            logging.info(f"  Expanded filter (includes file codes): {expanded_channels}")

        if expanded_channels is not None:
            filtered_files = []
            for p in files:
                # Extract channel using FULL channel list
                channel = _extract_channel_from_filename(p.name, all_channel_names)
                if channel and channel in expanded_channels:
                    filtered_files.append(p)
                    logging.debug(f"  Including {p.name} (matched channel: {channel})")
                else:
                    logging.debug(f"  Skipping {p.name} (channel: {channel}, not in selection)")

            if not filtered_files:
                logging.warning(f"No files matched the specified channels: {channels_to_process}")
                logging.warning(f"Expanded filter: {expanded_channels}")
                logging.warning(f"Available channels: {all_channel_names}")
                logging.warning(f"Sample files: {[p.name for p in files[:5]]}")
                return

            files = filtered_files
            logging.info(f"After filtering: {len(files)} files to process")
        else:
            logging.info(f"No channel mapping available - processing all {len(files)} files")

    # group by channel, sort by time
    by_chan: dict[str, list[Path]] = {}
    for p in files:
        ch, _t = parse_channel_time(p.name)
        # Map C0, C1 etc. to actual channel names if available
        if all_channel_names and ch.startswith("C") and ch[1:].isdigit():
            ch_idx = int(ch[1:])
            if 0 <= ch_idx < len(all_channel_names):
                ch = all_channel_names[ch_idx]
        by_chan.setdefault(ch, []).append(p)
    for ch in by_chan:
        by_chan[ch].sort(key=lambda p: parse_channel_time(p.name)[1])

    # Build reverse mapping for _process_file lookups (C0 -> Brightfield, C1 -> mEGFP, etc.)
    ch_code_to_name = {}
    if all_channel_names:
        for idx, name in enumerate(all_channel_names):
            ch_code_to_name[f"C{idx}"] = name
        logging.info(f"Channel code mapping: {ch_code_to_name}")

    # Log channel groups
    logging.info(f"Grouped into {len(by_chan)} channel(s): {list(by_chan.keys())}")

    # ---------- TIME fits: reuse or compute ----------
    time_gain_by_file: dict[Path, float] = {}
    time_gain_raw_by_file: dict[Path, float] = {}
    diag = {}  # per-channel diagnostics

    if reuse_time_params or reuse_time_series:
        params_df = pd.read_csv(reuse_time_params) if reuse_time_params else None
        series_df = pd.read_csv(reuse_time_series) if reuse_time_series else None
        for ch, lst in by_chan.items():
            if params_df is None and series_df is None:
                raise ValueError("No reusable time fits provided.")
            if params_df is not None:
                psub = params_df[params_df["channel"].astype(str) == str(ch)]
                if psub.empty:
                    raise ValueError(f"No params for channel {ch} in {reuse_time_params}")
                model_used = str(psub["time_model_used"].iloc[0])
                baseline = float(psub["baseline"].iloc[0])
                a = float(psub.get("exp_a", pd.Series([0])).iloc[0])
                b = float(psub.get("exp_b", pd.Series([0])).iloc[0])
                tlen = int(psub.get("n_timepoints", pd.Series([len(lst)])).iloc[0])
                if model_used == "exp":
                    idx = np.arange(tlen, dtype=np.float32)
                    stats_model = np.exp(a + b * idx).astype(np.float32)
                elif model_used == "ma":
                    if series_df is None:
                        raise ValueError("MA model selected but no time series CSV provided.")
                    ssub = series_df[series_df["channel"].astype(str) == str(ch)].sort_values("time_index")
                    stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                    if len(stats_model) != tlen:
                        logging.warning(f"Channel {ch}: series length {len(stats_model)} != expected {tlen}")
                else:
                    stats_model = np.ones(len(lst), np.float32)
            else:
                ssub = series_df[series_df["channel"].astype(str) == str(ch)].sort_values("time_index")
                stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                model_used = ssub["time_model_used"].iloc[0] if "time_model_used" in ssub else "ma"
                baseline = float(ssub["baseline"].iloc[0]) if "baseline" in ssub else float(stats_model[0])

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            # Time gains are not independently clamped to max_gain; the total
            # product (z × t) is clamped in the per-file processing step.
            gains_t = (
                np.clip(gains_t_raw, 1.0, None).astype(np.float32) if boost_only_t else gains_t_raw.astype(np.float32)
            )
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = {
                "stats_t": stats_model,
                "model_exp": (stats_model if model_used == "exp" else _smooth_1d(stats_model, "exp", time_window)),
                "model_ma": (stats_model if model_used == "ma" else _smooth_1d(stats_model, "ma", time_window)),
                "chosen": model_used,
                "rmse_exp": np.nan,
                "rmse_ma": np.nan,
                "stats_model": stats_model,
                "baseline": baseline,
                "gains_t": gains_t,
                "exp_a": float(a),
                "exp_b": float(b),
                "snr_t": None,
            }
        logging.info("Reused TIME fits from CSV; skipped time prepass.")
    else:
        logging.info("Prepass: estimating TIME bleaching curves (per channel)…")
        for ch, lst in by_chan.items():
            # Single timepoint: no temporal bleaching to fit — set time gain to 1.0
            # and skip directly to z-correction
            if len(lst) < 2:
                logging.info(f"  [Ch{ch}] Single timepoint — skipping time fitting (gain=1.0)")
                for pth in lst:
                    time_gain_raw_by_file[pth] = 1.0
                    time_gain_by_file[pth] = 1.0
                diag[ch] = {
                    "stats_t": np.ones(1, dtype=np.float32),
                    "model_exp": np.ones(1, dtype=np.float32),
                    "model_ma": np.ones(1, dtype=np.float32),
                    "chosen": "none",
                    "rmse_exp": 0.0,
                    "rmse_ma": 0.0,
                    "stats_model": np.ones(1, dtype=np.float32),
                    "baseline": 1.0,
                    "gains_t": np.ones(1, dtype=np.float32),
                    "exp_a": 0.0,
                    "exp_b": 0.0,
                    "snr_t": np.ones(1, dtype=np.float32),
                    "z_indices": None,
                }
                continue

            stats_t: list[float] = []
            snr_t: list[float] = []
            z_indices_cache: np.ndarray | None = None  # Cache z-plane indices for consistency
            for p in tqdm(lst, desc=f"[Prepass] {ch}"):
                arr = _open_stack(p, read_memmap)
                s, snr, z_idx_used = estimate_time_stat(
                    arr,
                    q_bg,
                    q_hi,
                    z_model,
                    use_gpu,
                    prepass_fast,
                    xy_stride,
                    nz_samples,
                    z_chunk,
                    snr_lo_q,
                    snr_hi_q,
                    z_indices=z_indices_cache,
                )
                # Cache z_indices from first file for consistent sampling across all timepoints
                if z_indices_cache is None and z_idx_used is not None:
                    z_indices_cache = z_idx_used
                    logging.info(f"  [Ch{ch}] Using z-planes: {z_indices_cache.tolist()} (cached for all timepoints)")
                stats_t.append(s)
                snr_t.append(snr)
                del arr
            stats_t = np.asarray(stats_t, dtype=np.float32)
            snr_t = np.asarray(snr_t, dtype=np.float32)
            if time_model == "auto":
                chosen, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b = choose_time_model(
                    stats_t, time_window, time_edge_trim, time_auto_exp_margin
                )
                stats_model = model_exp if chosen == "exp" else model_ma
            elif time_model in ("exp", "ma", "none"):
                chosen = time_model
                # Always compute both for plotting
                _, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b = choose_time_model(
                    stats_t, time_window, time_edge_trim, time_auto_exp_margin
                )
                rmse_exp = _rmse_log(stats_t, model_exp)
                rmse_ma = _rmse_log(stats_t, model_ma)
                stats_model = model_exp if chosen == "exp" else model_ma
            else:
                raise ValueError("--time_model must be 'exp'|'ma'|'auto'|'none'")

            if time_anchor_index is not None:
                time_indices = [parse_channel_time(pp.name)[1] for pp in lst]
                try:
                    pos = time_indices.index(int(time_anchor_index))
                except ValueError:
                    pos = 0
                baseline = float(stats_model[max(0, min(pos, len(stats_model) - 1))])
            elif time_anchor_avg_n and time_anchor_avg_n > 1:
                k = int(time_anchor_avg_n)
                baseline = float(np.mean(stats_model[: max(1, min(k, len(stats_model)))]))
            else:
                baseline = float(stats_model[0]) if len(stats_model) else 1.0

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            # Time gains are not independently clamped to max_gain; the total
            # product (z × t) is clamped in the per-file processing step.
            gains_t = (
                np.clip(gains_t_raw, 1.0, None).astype(np.float32) if boost_only_t else gains_t_raw.astype(np.float32)
            )
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = {
                "stats_t": stats_t,
                "model_exp": model_exp,
                "model_ma": model_ma,
                "chosen": chosen,
                "rmse_exp": rmse_exp,
                "rmse_ma": rmse_ma,
                "stats_model": stats_model,
                "baseline": baseline,
                "gains_t": gains_t,
                "exp_a": float(exp_a),
                "exp_b": float(exp_b),
                "snr_t": snr_t,
                "z_indices": z_indices_cache,
            }
        if save_fits:
            params_rows, series_rows = [], []
            for ch, _lst in by_chan.items():
                d = diag[ch]
                hl = (
                    (np.log(2) / abs(d.get("exp_b", np.nan)))
                    if (d["chosen"] == "exp" and d.get("exp_b") not in (None, 0))
                    else np.nan
                )
                params_rows.append(
                    {
                        "channel": ch,
                        "time_model_used": d["chosen"],
                        "exp_a": d.get("exp_a", np.nan),
                        "exp_b": d.get("exp_b", np.nan),
                        "half_life_frames": hl,
                        "baseline": d["baseline"],
                        "time_window": time_window,
                        "n_timepoints": len(d["stats_model"]),
                    }
                )
                for i, sm in enumerate(d["stats_model"]):
                    series_rows.append(
                        {
                            "channel": ch,
                            "time_index": i,
                            "stats_model": float(sm),
                            "time_gain_raw": float(d["baseline"] / max(sm, 1e-6)),
                            "time_gain": float(d["gains_t"][i]),
                            "time_model_used": d["chosen"],
                            "baseline": d["baseline"],
                        }
                    )
            pd.DataFrame(params_rows).to_csv(out_dir / time_params_csv, index=False)
            pd.DataFrame(series_rows).to_csv(out_dir / time_series_csv, index=False)
            logging.info(f"Saved TIME fits -> {out_dir / time_params_csv}, {out_dir / time_series_csv}")

    # ---------- Z fits REUSE (load if provided) ----------
    z_reuse_map: dict[tuple[str, int], dict] = {}
    if reuse_z_fits:
        zdf = pd.read_csv(reuse_z_fits)
        if "channel" in zdf.columns and "time_index" in zdf.columns:
            for _, r in zdf.iterrows():
                z_reuse_map[(str(r["channel"]), int(r["time_index"]))] = {
                    "z_fit_start": int(r["z_fit_start"]),
                    "z_exp_a": float(r["z_exp_a"]),
                    "z_exp_b": float(r["z_exp_b"]),
                    "target_value": float(r["target_value"]),
                    "z_len": int(r.get("z_len", -1)),
                }
        logging.info(f"Loaded Z fits for {len(z_reuse_map)} (channel,time) pairs from {reuse_z_fits}")

    # ---------- per-file processing (optionally parallel) ----------
    rows: list[dict[str, object]] = []
    z_overlays: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    z_fit_rows: list[dict[str, object]] = []

    # Initialize async saver for pipelined I/O (overlaps writes with compute)
    saver: PipelinedTiffSaver | None = None
    if async_write and write_images and not stream_write:
        saver = PipelinedTiffSaver(max_pending=4)
        logging.info("Using pipelined async writes for improved throughput")

    def _process_file(p: Path):
        ch, t = parse_channel_time(p.name)
        # Map channel code (e.g., 'C1') to name (e.g., 'mEGFP') for diag lookup
        ch_name = ch_code_to_name.get(ch, ch)
        t_gain = time_gain_by_file.get(p, 1.0)
        t_gain_raw = time_gain_raw_by_file.get(p, float(t_gain))
        arr = _open_stack(p, read_memmap)
        out_path = out_dir / (p.stem + suffix + p.suffix)
        skip_write = out_path.exists() and skip_if_exists

        rparams = None
        if (ch, t) in z_reuse_map:
            R = z_reuse_map[(ch, t)]
            if (R.get("z_len", arr.shape[0]) == arr.shape[0]) or (R.get("z_len", -1) < 0):
                rparams = R
            else:
                logging.warning(
                    f"{p.name}: Z length mismatch (file {arr.shape[0]} vs reuse {R.get('z_len')}); refitting."
                )

        def _handle(vol3d, c_label: str):
            info, target_val = compute_z_gain(
                vol3d,
                q_bg,
                q_hi,
                z_model,
                max_gain,
                use_gpu,
                xy_stride=full_xy_stride,
                z_chunk=z_chunk,
                boost_only_z=boost_only_z,
                target_percentile=target_percentile,
                z_boost_min_index=z_boost_min_index,
                z_boost_min_frac=z_boost_min_frac,
                z_boost_min_auto=z_boost_min_auto,
                z_fit_auto=z_fit_auto,
                z_fit_min_index=z_fit_min_index,
                reuse_params=rparams,
                snr_lo_q=snr_lo_q,
                snr_hi_q=snr_hi_q,
            )

            # Clamp total gain (z × t) to max_gain so the widget controls the
            # actual maximum multiplicative correction applied to any pixel.
            total_gain = info["gain_z"] * float(t_gain)
            if float(t_gain) > 1.0:
                clamped_total = np.clip(total_gain, None, max_gain)
                info["gain_z"] = (clamped_total / float(t_gain)).astype(np.float32)

            # Uniform anti-clip scale factor from modeled Δ
            dtype = vol3d.dtype
            dtype_max = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 65535.0
            est_hi = info["stat_model"] * info["gain_z"] * float(t_gain)
            est_hi_max = float(np.max(est_hi))
            scale_factor = 1.0 if est_hi_max <= 0 else min(1.0, float(safety_headroom) * float(dtype_max) / est_hi_max)

            # Write output image unless skip_write is set (output already exists)
            if write_images and not skip_write:
                if stream_write:
                    apply_and_write_streaming(
                        vol3d, info, t_gain, use_gpu, z_apply_chunk, scale_factor, out_path, tiff_compress
                    )
                elif saver is not None:
                    # Use async write for pipelined I/O (returns immediately)
                    apply_and_write_full_async(
                        vol3d, info, t_gain, use_gpu, scale_factor, out_path, tiff_compress, saver
                    )
                else:
                    apply_and_write_full(vol3d, info, t_gain, use_gpu, scale_factor, out_path, tiff_compress)

            # Per-slice rows
            Z = vol3d.shape[0]
            stat_z_post = info["stat_model"] * info["gain_z"]
            stat_zt_post = stat_z_post * float(t_gain) * float(scale_factor)
            snr_post_z = (stat_z_post / (info["noise_sigma"] * info["gain_z"] + 1e-9)).astype(np.float32)
            my_rows = []
            for zi in range(Z):
                my_rows.append(
                    {
                        "filename": p.name,
                        "out_filename": out_path.name,
                        "channel": c_label,
                        "time_index": t,
                        "z_index": zi,
                        "bg": float(info["bg"][zi]),
                        "hi": float(info["hi"][zi]),
                        "stat": float(info["stat"][zi]),
                        "z_gain_raw": float(info["gain_z_raw"][zi]),
                        "z_gain": float(info["gain_z"][zi]),
                        "time_gain_raw": float(t_gain_raw),
                        "time_gain": float(t_gain),
                        "total_gain": float(info["gain_z"][zi] * t_gain),
                        "stat_z_post": float(stat_z_post[zi]),
                        "stat_zt_post": float(stat_zt_post[zi]),
                        "snr_pre": float(info["snr_pre"][zi]),
                        "snr_post_z": float(snr_post_z[zi]),
                        "scale_factor": float(scale_factor),
                        "z_fit_start": int(info["z_fit_start"]),
                        "applied": int(bool(apply_gain)),
                        "boost_only_z": int(bool(boost_only_z)),
                        "boost_only_t": int(bool(boost_only_t)),
                        "time_model_used": diag[ch_name]["chosen"],
                    }
                )
            return my_rows, info, bool(rparams is not None), target_val

        if arr.ndim == 3:
            r, info, reused_z, target_val = _handle(arr, ch)
            del arr
            gc.collect()
            return r, (ch, t, info, reused_z, target_val)
        elif arr.ndim == 4:
            all_rows = []
            last_info = None
            reused_z = bool(rparams is not None)
            target_val = 1.0
            for c in range(arr.shape[0]):
                r, info, rz, tv = _handle(arr[c], f"{ch}|C{c}")
                all_rows.extend(r)
                last_info = info
                reused_z = reused_z or rz
                target_val = tv
            del arr
            gc.collect()
            return all_rows, (ch, t, last_info, reused_z, target_val)
        else:
            del arr
            raise ValueError(f"Unsupported shape {arr.shape} for {p}")

    def _consume(r, it):
        rows.extend(r)
        ch, t, info, reused_z, target_val = it
        if info is None:
            return
        stat = info["stat_model"]
        noise_sigma = info["noise_sigma"]
        snr_pre_z = (stat / np.clip(noise_sigma, 1e-6, None)).astype(np.float32)
        post_stat = stat * info["gain_z"]
        post_noise = noise_sigma * info["gain_z"]
        snr_post_z = (post_stat / np.clip(post_noise, 1e-6, None)).astype(np.float32)
        z_overlays[(ch, t)] = {
            "stat": (info["stat"] if not reused_z else None),
            "stat_model": info["stat_model"],
            "post": info["stat_model"] * info["gain_z"],
            "z_fit_start": info["z_fit_start"],
            "reused": reused_z,
            "snr_pre_z": snr_pre_z,
            "snr_post_z": snr_post_z,
        }
        if (not reused_z) and save_z_fits and info.get("z_model_used", "exp") == "exp":
            z_fit_rows.append(
                {
                    "channel": ch,
                    "time_index": t,
                    "z_len": len(info["stat_model"]),
                    "z_fit_start": int(info["z_fit_start"]),
                    "z_exp_a": float(info.get("z_exp_a", np.nan)),
                    "z_exp_b": float(info.get("z_exp_b", np.nan)),
                    "target_value": float(target_val),
                    "target_percentile": float(target_percentile),
                    "z_model_used": info.get("z_model_used", "exp"),
                    "boost_only_z": int(bool(boost_only_z)),
                    "z_boost_min_index": int(z_boost_min_index) if z_boost_min_index is not None else -1,
                    "z_boost_min_frac": float(z_boost_min_frac) if z_boost_min_frac is not None else np.nan,
                }
            )

    # run (optionally parallel)
    scheduler_devices = _dispatch_apply_loop(
        files=files,
        process_file=_process_file,
        consume=_consume,
        workers=int(workers),
        use_gpu=bool(use_gpu),
        gpu_devices=gpu_devices,
        slots_per_gpu=slots_per_gpu,
        vram_per_slot_gb=float(vram_per_slot_gb),
    )
    _release_gpu_pools(scheduler_devices)

    # Wait for all async writes to complete before writing CSVs
    if saver is not None:
        logging.info("Waiting for async writes to complete...")
        saver.wait_all()
        saver.shutdown()
        logging.info("All async writes completed")

    # ---------- CSV (per-slice) ----------
    csv_path = out_dir / csv_name
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "out_filename",
                "channel",
                "time_index",
                "z_index",
                "bg",
                "hi",
                "stat",
                "z_gain_raw",
                "z_gain",
                "time_gain_raw",
                "time_gain",
                "total_gain",
                "stat_z_post",
                "stat_zt_post",
                "snr_pre",
                "snr_post_z",
                "scale_factor",
                "z_fit_start",
                "applied",
                "boost_only_z",
                "boost_only_t",
                "time_model_used",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logging.info(f"Images -> {out_dir}")
    logging.info(f"Gains CSV -> {csv_path}")

    # ---------- Z fits CSV (per-file) ----------
    if save_z_fits and len(z_fit_rows):
        zfits_path = out_dir / z_fits_csv
        pd.DataFrame(z_fit_rows).to_csv(zfits_path, index=False)
        logging.info(f"Saved Z fits -> {zfits_path}")

    # ---------- Save diagnostic data for plot regeneration ----------
    if save_plots:
        import pickle

        diag_path = out_dir / diag_data_file
        # Convert z_overlays keys from tuple to string for JSON compatibility
        z_overlays_serializable = {f"{ch}_{t}": v for (ch, t), v in z_overlays.items()}
        diag_data = {
            "diag": diag,
            "z_overlays": z_overlays_serializable,
            "rows": rows,
            "by_chan_keys": list(by_chan.keys()),  # Just the channel names
            "time_window": time_window,
        }
        with open(diag_path, "wb") as f:
            pickle.dump(diag_data, f)
        logging.info(
            f"Saved diagnostic data -> {diag_path} (use regenerate_plots_only=True to regenerate PDF without reprocessing)"
        )

    # ---------- QC plots ----------
    if save_plots:
        pdf_path = out_dir / plots_pdf_name
        with PdfPages(pdf_path) as pdf:
            # Time curves per channel
            for ch, _lst in by_chan.items():
                d = diag[ch]
                stats_t = d["stats_t"]
                mexp, mma = d["model_exp"], d["model_ma"]
                rmse_exp, rmse_ma, chosen = d["rmse_exp"], d["rmse_ma"], d["chosen"]
                a = float(d.get("exp_a", np.nan))
                b = float(d.get("exp_b", np.nan))
                t = np.arange(len(stats_t))
                fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
                # Add z-plane info to title if available
                z_idx = d.get("z_indices")
                z_info = ""
                if z_idx is not None:
                    if len(z_idx) <= 5:
                        z_info = f" | z-planes: {z_idx.tolist()}"
                    else:
                        z_info = f" | z-planes: [{z_idx[0]}..{z_idx[-1]}] (n={len(z_idx)})"
                ax1.set_title(f"Time curve (ch {ch}) — chosen: {chosen}{z_info}")
                ax1.plot(t, stats_t, marker="o", linestyle="", label="M_t data")
                ax1.plot(t, mexp, label="exp fit")
                ax1.plot(t, mma, label="MA fit")
                ax1.set_xlabel("time index")
                ax1.set_ylabel("median_z(Δ̂_z)")
                # Right axis for SNR if available
                snr_t = d.get("snr_t", None)
                ax2 = ax1.twinx()
                if snr_t is not None and not (isinstance(snr_t, float) and np.isnan(snr_t)):
                    ax2.plot(t, snr_t, color="purple", linestyle="--", label="SNR")
                    ax2.set_ylabel("SNR (median_z)")
                # Compose equation text
                exp_txt = (
                    f"exp: y = exp({a:.3g} + {b:.3g}·t)  |  RMSE={rmse_exp:.4g}"
                    if np.isfinite(a) and np.isfinite(b)
                    else f"exp fit  |  RMSE={rmse_exp:.4g}"
                )
                ma_txt = f"MA(window={time_window}, reflect)  |  RMSE={rmse_ma:.4g}"
                ax1.text(
                    0.99,
                    0.12,
                    exp_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                ax1.text(
                    0.99,
                    0.02,
                    ma_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                # Unified legend
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            # Z overlays (Δ_z raw + fitted + post) for first/last time of each channel
            df = pd.DataFrame(rows)
            # Skip plotting if DataFrame is empty or missing channel column
            if df.empty or "channel" not in df.columns:
                logging.warning("Skipping Z overlay plots: DataFrame missing 'channel' column")
            else:
                for ch in df["channel"].unique():
                    sub = df[df["channel"] == ch]
                    for t_pick in [sub["time_index"].min(), sub["time_index"].max()]:
                        zz = z_overlays.get((ch, t_pick))
                        if zz is None:
                            continue
                        z = np.arange(len(zz["stat_model"]))
                        fig2, axz = plt.subplots(figsize=(7.2, 4.5))
                        title = f"Z overlays (ch {ch}, T{t_pick:02d}) — z_fit_start={int(zz['z_fit_start'])}"
                        if zz.get("reused"):
                            title += " (reuse)"
                        axz.set_title(title)
                        if zz["stat"] is not None:
                            axz.plot(z, zz["stat"], label="Δ_z (raw)")
                        else:
                            axz.plot([], [], label="Δ_z (raw) [omitted; reuse]")
                        axz.plot(z, zz["stat_model"], label="Δ̂_z (fit)")
                        axz.plot(z, zz["post"], label="Δ̂_z * z_gain (post)")
                        axz.axvline(int(zz["z_fit_start"]), color="k", linestyle=":", linewidth=1)
                        axz.set_xlabel("z index")
                        axz.set_ylabel("Δ")
                        # SNR pre/post on twin axis
                        axsnr = axz.twinx()
                        if "snr_pre_z" in zz and "snr_post_z" in zz:
                            axsnr.plot(z, zz["snr_pre_z"], color="purple", linestyle="--", alpha=0.8, label="SNR pre")
                            axsnr.plot(z, zz["snr_post_z"], color="green", linestyle=":", alpha=0.8, label="SNR post")
                            axsnr.set_ylabel("SNR (per z)")
                            # Build combined legend
                            lines1, labels1 = axz.get_legend_handles_labels()
                            lines2, labels2 = axsnr.get_legend_handles_labels()
                            axz.legend(lines1 + lines2, labels1 + labels2, loc="best")
                        else:
                            axz.legend(loc="best")
                        fig2.tight_layout()
                        pdf.savefig(fig2)
                        plt.close(fig2)
        logging.info(f"QC plots -> {pdf_path}")


# ---------------- Public API wrapper ----------------
def run_z_attenuation_correction(
    input_dir: str,
    output_dir: str,
    pattern: str = "*_T*.tif",
    use_gpu: bool = True,
    apply_gain: bool = True,
    z_model: str = "exp",
    z_fit_auto: str = "max_hi",
    z_boost_min_auto: str = "fit_start",
    time_model: str = "auto",
    time_window: int = 7,
    time_edge_trim: int = 3,
    time_auto_exp_margin: float = 0.98,
    max_gain: float = 10.0,
    boost_only_z: bool = True,
    boost_only_t: bool = True,
    target_percentile: float = 60.0,
    workers: int = 2,
    z_chunk: int = 32,
    prepass_fast: bool = True,
    xy_stride: int = 16,
    save_plots: bool = True,
    save_fits: bool = True,
    save_z_fits: bool = True,
    skip_if_exists: bool = False,
    channels_to_process: list[str] | None = None,
    params_dict: dict[str, Any] | None = None,
    debug_mode: bool = False,
    regenerate_plots_only: bool = False,
    gpu_devices: list[int] | str | None = "auto",
    slots_per_gpu: int | None = None,
    vram_per_slot_gb: float = 3.0,
    **kwargs,
) -> str:
    """Run z-attenuation and photobleaching correction.

    This function performs complete z-attenuation and photobleaching correction
    and routes diagnostics to QC_Diagnostics/ subfolder within output_dir.

    Parameters
    ----------
    input_dir : str
        Input directory containing TIFF stacks (timepoints)
    output_dir : str
        Output directory for corrected files
    pattern : str, optional
        File glob pattern, by default "*_T*.tif"
    use_gpu : bool, optional
        Use GPU acceleration (CuPy), by default True
    apply_gain : bool, optional
        Apply gain corrections, by default True
    z_model : str, optional
        Z-attenuation model: "exp"|"ma"|"none", by default "exp"
    z_fit_auto : str, optional
        Z fit start detection: "none"|"max_hi"|"max_stat", by default "max_hi"
    z_boost_min_auto : str, optional
        Z boost region: "none"|"max_hi"|"max_stat"|"fit_start", by default "fit_start"
    time_model : str, optional
        Time model: "auto"|"exp"|"ma"|"none", by default "auto"
    time_window : int, optional
        Moving average window for time smoothing, by default 7
    time_edge_trim : int, optional
        Frames to trim from start/end for robust fitting, by default 3
    time_auto_exp_margin : float, optional
        Auto-selection margin for exponential vs MA (0.98 = exp must be 2% better), by default 0.98
    max_gain : float, optional
        Maximum allowed gain factor, by default 10.0
    boost_only_z : bool, optional
        Only boost (never attenuate) along Z, by default True
    boost_only_t : bool, optional
        Only boost (never attenuate) over time, by default True
    target_percentile : float, optional
        Target percentile for normalization, by default 60.0
    workers : int, optional
        Number of parallel workers, by default 2
    z_chunk : int, optional
        Z-chunk size for memory efficiency, by default 32
    prepass_fast : bool, optional
        Use fast prepass with spatial subsampling, by default True
    xy_stride : int, optional
        XY subsampling stride for prepass, by default 16
    save_plots : bool, optional
        Save diagnostic plots to PDF, by default True
    save_fits : bool, optional
        Save time fit parameters to CSV, by default True
    save_z_fits : bool, optional
        Save Z fit parameters to CSV, by default True
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    channels_to_process : Optional[List[str]], optional
        List of channel names to process. If None, all channels are processed.
        Use to exclude brightfield or process only specific fluorescence channels.
        Channel names should match metadata (e.g., ['mEGFP', 'CollagenIV']), by default None
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False
    regenerate_plots_only : bool, optional
        If True, skip all processing and regenerate PDF from saved diagnostic data.
        Requires a prior run with save_plots=True to have created the diagnostic file.
        This is nearly instant compared to full reprocessing, by default False
    **kwargs
        Additional parameters passed to internal run function (see full docs)

    Returns
    -------
    str
        Output directory path

    Raises
    ------
    RuntimeError
        If correction fails

    Notes
    -----
    This script handles BOTH z-attenuation and photobleaching in a single pass.
    The time_model parameter controls photobleaching correction:
    - "auto": Auto-select exponential or moving average based on fit quality
    - "exp": Force exponential decay model
    - "ma": Force moving average smoothing
    - "none": Skip photobleaching correction

    Diagnostic outputs:
    - QC_Diagnostics/Normalization_QC.pdf: Plots showing fits and quality
    - QC_Diagnostics/z_time_gains.csv: Per-slice gain factors
    - QC_Diagnostics/time_model_params.csv: Time fit parameters
    - QC_Diagnostics/z_fit_params.csv: Z fit parameters

    Examples
    --------
    >>> # Standard usage with auto time model selection
    >>> run_z_attenuation_correction(
    ...     input_dir="BlackRefSubtracted/",
    ...     output_dir="AttenuationCorrected/",
    ...     use_gpu=True,
    ...     z_model="exp",
    ...     time_model="auto"
    ... )
    >>>
    >>> # Force exponential photobleach correction
    >>> run_z_attenuation_correction(
    ...     input_dir="data/",
    ...     output_dir="corrected/",
    ...     time_model="exp",
    ...     max_gain=10.0
    ... )
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_absolute() or not output_dir.is_absolute():
        raise ValueError(
            f"run_z_attenuation_correction received relative paths "
            f"(input_dir={input_dir!r}, output_dir={output_dir!r}). "
            f"Callers must pass absolute paths (resolve against project_root before dispatch)."
        )
    # Normalize (symlinks, Windows 8.3 short names) so downstream path joins
    # are consistent regardless of how the caller formatted the path.
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    # EARLY EXIT: Check skip-if-exists before log_step, mkdir, or any other setup work.
    # Mirrors the skip-first pattern in raw_extraction and denoise so re-runs with existing
    # outputs don't spam logs or create directories unnecessarily.
    qc_dir = output_dir / "QC_Diagnostics"
    if skip_if_exists and not regenerate_plots_only:
        # Compute effective output names respecting any kwargs overrides so the skip check
        # matches the actual files that would have been written on a previous run.
        effective_suffix = str(kwargs.get("suffix", ""))
        effective_plots_pdf = Path(str(kwargs.get("plots_pdf_name", str(qc_dir / "Normalization_QC.pdf"))))
        input_files = sorted(input_dir.glob(pattern))
        if input_files:
            all_outputs_exist = True
            for p in input_files:
                out_path = output_dir / f"{p.stem}{effective_suffix}{p.suffix}"
                if not out_path.exists():
                    all_outputs_exist = False
                    break
            if all_outputs_exist:
                # Also check if plots exist when save_plots is requested
                plots_exist = not save_plots or effective_plots_pdf.exists()
                if plots_exist:
                    logger.info(f"[SKIP] All {len(input_files)} output files already exist (skip_if_exists=True)")
                    return str(output_dir)

    log_step("Starting z-attenuation correction", debug_mode)

    # Create QC_Diagnostics subfolder for diagnostic outputs (post-skip).
    qc_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Z-attenuation correction: {input_dir} -> {output_dir}")
    logger.info(f"Diagnostics will be saved to: {qc_dir}")
    logger.info(f"Z-model: {z_model}, Time-model: {time_model}, GPU: {use_gpu}, Workers: {workers}")
    if channels_to_process:
        logger.info(f"Channel filtering enabled: {channels_to_process}")
    else:
        logger.info("Processing all channels (no filter)")

    log_step(
        f"Configuration: z_model={z_model}, time_model={time_model}, use_gpu={use_gpu}, workers={workers}", debug_mode
    )

    # Prepare parameters for the internal run function
    # Route diagnostic outputs to QC_Diagnostics/
    log_step("Preparing parameters for z-normalization", debug_mode)
    params = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "pattern": pattern,
        "use_gpu": use_gpu,
        "apply_gain": apply_gain,
        "z_model": z_model,
        "z_fit_auto": z_fit_auto,
        "z_boost_min_auto": z_boost_min_auto,
        "time_model": time_model,
        "time_window": time_window,
        "time_edge_trim": time_edge_trim,
        "time_auto_exp_margin": time_auto_exp_margin,
        "max_gain": max_gain,
        "boost_only_z": boost_only_z,
        "boost_only_t": boost_only_t,
        "target_percentile": target_percentile,
        "workers": workers,
        "z_chunk": z_chunk,
        "prepass_fast": prepass_fast,
        "xy_stride": xy_stride,
        "skip_if_exists": skip_if_exists,
        "overwrite": not skip_if_exists,
        "channels_to_process": channels_to_process,
        "params_dict": params_dict,
        # Diagnostic outputs -> QC_Diagnostics/
        "save_plots": save_plots,
        "plots_pdf_name": str(qc_dir / "Normalization_QC.pdf"),
        "save_fits": save_fits,
        "time_params_csv": str(qc_dir / "time_model_params.csv"),
        "time_series_csv": str(qc_dir / "time_model_series.csv"),
        "save_z_fits": save_z_fits,
        "z_fits_csv": str(qc_dir / "z_fit_params.csv"),
        "csv_name": str(qc_dir / "z_time_gains.csv"),
        "regenerate_plots_only": regenerate_plots_only,
        "diag_data_file": str(qc_dir / "z_attenuation_diag.pkl"),
        "gpu_devices": gpu_devices,
        "slots_per_gpu": slots_per_gpu,
        "vram_per_slot_gb": vram_per_slot_gb,
    }

    # Merge in any additional kwargs
    params.update(kwargs)

    log_step(f"Parameter summary: {len(params)} parameters prepared", debug_mode)

    # Call the internal run function
    try:
        logger.info("Running z-attenuation correction...")
        log_step("Executing z-normalization function", debug_mode)

        with PerformanceTimer("Z-attenuation correction execution", debug_mode):
            _run_z_normalization(**params)

        logger.info("[OK] Z-attenuation correction complete")
        logger.info(f"  Corrected files: {output_dir}")
        logger.info(f"  Diagnostics: {qc_dir}")
        log_step("Z-attenuation correction completed successfully", debug_mode)
        return str(output_dir)

    except Exception as e:
        logger.error(f"Z-attenuation correction failed: {e}")
        raise RuntimeError(f"Z-attenuation correction failed: {e}") from e


def detect_scene_subfolders(parent_dir: Path, base_name: str) -> list[str]:
    """Detect scene subfolders matching base_name_S* pattern.

    Parameters
    ----------
    parent_dir : Path
        Parent directory to search for scene subfolders
    base_name : str
        Base filename without scene suffix (e.g., "3500006256_19_raw_converted")

    Returns
    -------
    List[str]
        List of subfolder names (e.g., ['filename_S0', 'filename_S1'])
        or empty list if none found.
    """
    pattern = f"{base_name}_S*"
    scene_dirs = sorted([d.name for d in parent_dir.glob(pattern) if d.is_dir()])
    return scene_dirs


def _extract_scene_number(subfolder_name: str) -> int | None:
    """Extract scene number from subfolder name like 'filename_S0' -> 0."""
    match = re.search(r"_[Ss](\d+)$", subfolder_name)
    return int(match.group(1)) if match else None


class ThreadSafeCallbacks:
    """Thread-safe wrapper for progress and output callbacks.

    Ensures atomic updates when multiple threads call callbacks simultaneously.
    """

    def __init__(self, progress_callback: Callable | None = None, output_callback: Callable | None = None):
        """Initialize thread-safe callback wrappers.

        Parameters
        ----------
        progress_callback : callable, optional
            Progress callback function: callback(current, total, filename)
        output_callback : callable, optional
            Output callback function: callback(message)
        """
        self.progress_callback = progress_callback
        self.output_callback = output_callback
        self.progress_lock = threading.Lock()
        self.output_lock = threading.Lock()

    def report_progress(self, current: int, total: int, filename: str):
        """Thread-safe progress reporting."""
        if self.progress_callback:
            with self.progress_lock:
                self.progress_callback(current, total, filename)

    def report_output(self, message: str):
        """Thread-safe output reporting."""
        if self.output_callback:
            with self.output_lock:
                self.output_callback(message)


def z_atten_batch_from_csv(
    dataset_paths,
    output_base_dir: Path,
    params: dict[str, Any],
    progress_callback=None,
    output_callback=None,
    scene_workers: int = 1,
):
    """Batch z-attenuation correction for multiple datasets from CSV.

    For each source file in the CSV, this function looks for the corresponding
    preprocessed directory and runs z-attenuation correction.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/AttenuationCorrected/)
        Each file will use input from prior preprocessing step
        and create output: output_base_dir/filename/
    params : Dict[str, Any]
        Z-attenuation parameters
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)
    scene_workers : int, optional
        Number of parallel workers for processing scene subfolders, by default 1.
        Set to >1 to process multiple scene subfolders in parallel.
        Total threads = scene_workers x workers (from params).
        Recommended: For 4 subfolders with GPU, use scene_workers=2, workers=2.

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary

    Notes
    -----
    Performance considerations:
    - scene_workers controls parallelism at the subfolder level
    - Each subfolder runs z-normalization with its own 'workers' parameter
    - Total concurrent threads = scene_workers x workers
    - GPU memory limits may require lower scene_workers
    - Optimal configurations:
        * Small batches (2-4 subfolders): scene_workers=2, workers=2
        * Many subfolders (>4): scene_workers=4, workers=1
        * CPU-only: scene_workers=min(subfolders, CPU cores)
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

    # Initialize batch logger with thread-safe lock
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))
    logger_lock = threading.Lock()

    # Wrap callbacks in thread-safe wrappers
    safe_callbacks = ThreadSafeCallbacks(progress_callback, output_callback)

    # Filter to valid and selected paths only
    if "selected" in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths["valid"]) & (dataset_paths["selected"])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths["valid"]]
    total_files = len(valid_paths)

    safe_callbacks.report_output(f"[Batch Z-Atten] Starting batch z-attenuation correction of {total_files} files")
    if scene_workers > 1:
        safe_callbacks.report_output(f"  Parallel scene processing enabled: {scene_workers} workers")

    # Determine input directory based on prior preprocessing
    # Check if black reference / fixed offset correction was enabled
    br_enabled = params.get("blackref_enabled", "False")
    br_enabled = str(br_enabled).lower() in ("true", "1", "yes")

    if br_enabled:
        # Check correction mode to determine folder name
        blackref_mode = params.get("blackref_mode", "image")
        if blackref_mode == "offset":
            input_folder = "FixedOffsetCorrected"
        else:  # image mode
            input_folder = "BROffsetCorrected"
        input_base = output_base_dir.parent / input_folder
    else:
        # No correction - use raw
        input_base = output_base_dir.parent / "Raw"

    # Parse channel selection
    zatt_channels_str = params.get("zatt_channels", "")
    channels_to_process = [c.strip() for c in zatt_channels_str.split(",") if c.strip()] if zatt_channels_str else None

    if channels_to_process:
        safe_callbacks.report_output(f"  Processing selected channels: {channels_to_process}")
    else:
        safe_callbacks.report_output("  Processing all channels (no filter)")

    def process_scene_subfolder(scene_subfolder: str) -> tuple[str, str]:
        """Process a single scene subfolder. Returns (scene_subfolder, output_dir)."""
        scene_input_dir = input_base / scene_subfolder
        scene_output_dir = output_base_dir / scene_subfolder
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        if not scene_input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {scene_input_dir}")

        safe_callbacks.report_output(f"  Processing scene: {scene_subfolder}")
        safe_callbacks.report_output(f"    Input: {scene_input_dir}")
        safe_callbacks.report_output(f"    Output: {scene_output_dir}")

        # Run z-attenuation correction for this scene
        run_z_attenuation_correction(
            input_dir=str(scene_input_dir),
            output_dir=str(scene_output_dir),
            pattern="*_T*.tif",  # Standard timepoint pattern generated by extraction
            use_gpu=params.get("zatt_use_gpu", True),
            apply_gain=params.get("zatt_apply_gain", True),
            z_model=params.get("zatt_z_model", "exp"),
            z_fit_auto=params.get("zatt_z_fit_auto", "max_hi"),
            z_boost_min_auto=params.get("zatt_z_boost_min_auto", "fit_start"),
            time_model=params.get("zatt_time_model", "auto"),
            time_window=int(params.get("zatt_time_window", 7)),
            time_edge_trim=int(params.get("zatt_time_edge_trim", 3)),
            time_auto_exp_margin=float(params.get("zatt_time_auto_exp_margin", 0.98)),
            max_gain=float(params.get("zatt_max_gain", 10.0)),
            boost_only_z=params.get("zatt_boost_only_z", True),
            boost_only_t=params.get("zatt_boost_only_t", True),
            target_percentile=float(params.get("zatt_target_percentile", 60.0)),
            workers=int(params.get("cpu_workers", 8)),
            z_chunk=int(params.get("zatt_z_chunk", 32)),
            prepass_fast=params.get("zatt_prepass_fast", True),
            xy_stride=int(params.get("zatt_xy_stride", 16)),
            save_plots=params.get("zatt_save_plots", True),
            save_fits=params.get("zatt_save_fits", True),
            save_z_fits=params.get("zatt_save_z_fits", True),
            channels_to_process=channels_to_process,
            params_dict=params,
        )
        return scene_subfolder, str(scene_output_dir)

    # Process each file
    for idx, row in enumerate(valid_paths.itertuples(), start=1):
        filepath = row.path

        safe_callbacks.report_progress(idx, total_files, filepath)
        safe_callbacks.report_output(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(input_base, file_dirname)

            # Filter to only the scene specified in this row (if row.scene exists)
            row_scene = getattr(row, "scene", None)
            if row_scene is not None and scene_subfolders:
                try:
                    # Handle both numeric and string scene values, and NaN
                    if not (isinstance(row_scene, float) and np.isnan(row_scene)):
                        scene_num = int(row_scene)
                        filtered = [sf for sf in scene_subfolders if _extract_scene_number(sf) == scene_num]
                        if filtered:
                            scene_subfolders = filtered
                            safe_callbacks.report_output(f"  Filtering to scene {scene_num}: {scene_subfolders}")
                except (ValueError, TypeError):
                    pass  # Fall back to processing all scenes if scene value is invalid

            if scene_subfolders:
                # Process each scene independently
                safe_callbacks.report_output(
                    f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}"
                )

                output_dirs = []

                # Choose sequential or parallel processing based on scene_workers
                if scene_workers <= 1:
                    # Sequential processing
                    for scene_subfolder in scene_subfolders:
                        _, output_dir = process_scene_subfolder(scene_subfolder)
                        output_dirs.append(output_dir)
                else:
                    # Parallel processing with ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=scene_workers) as executor:
                        futures = {executor.submit(process_scene_subfolder, sf): sf for sf in scene_subfolders}
                        for future in as_completed(futures):
                            scene_name = futures[future]
                            try:
                                _, output_dir = future.result()
                                output_dirs.append(output_dir)
                            except Exception as e:
                                safe_callbacks.report_output(f"  [X] Error processing scene {scene_name}: {e}")
                                raise

                # Thread-safe logger update
                with logger_lock:
                    logger_obj.add_record(
                        filepath=filepath, status="success", step="z_attenuation", output_dir=", ".join(output_dirs)
                    )
                safe_callbacks.report_output("  [OK] Success: Z-attenuation correction complete for all scenes")

            else:
                # Fallback: no scene subfolders detected (backward compatibility)
                safe_callbacks.report_output("  No scene subfolders detected, using direct path")

                # Input: prior preprocessing output
                input_dir = input_base / file_dirname

                # Output: AttenuationCorrected/filename/
                atten_output_dir = output_base_dir / file_dirname
                atten_output_dir.mkdir(parents=True, exist_ok=True)

                if not input_dir.exists():
                    raise FileNotFoundError(f"Input directory not found: {input_dir}")

                safe_callbacks.report_output(f"  Input: {input_dir}")
                safe_callbacks.report_output(f"  Output: {atten_output_dir}")

                # Run z-attenuation correction
                run_z_attenuation_correction(
                    input_dir=str(input_dir),
                    output_dir=str(atten_output_dir),
                    pattern="*_T*.tif",  # Standard timepoint pattern generated by extraction
                    use_gpu=params.get("zatt_use_gpu", True),
                    apply_gain=params.get("zatt_apply_gain", True),
                    z_model=params.get("zatt_z_model", "exp"),
                    z_fit_auto=params.get("zatt_z_fit_auto", "max_hi"),
                    z_boost_min_auto=params.get("zatt_z_boost_min_auto", "fit_start"),
                    time_model=params.get("zatt_time_model", "auto"),
                    time_window=int(params.get("zatt_time_window", 7)),
                    time_edge_trim=int(params.get("zatt_time_edge_trim", 3)),
                    time_auto_exp_margin=float(params.get("zatt_time_auto_exp_margin", 0.98)),
                    max_gain=float(params.get("zatt_max_gain", 10.0)),
                    boost_only_z=params.get("zatt_boost_only_z", True),
                    boost_only_t=params.get("zatt_boost_only_t", True),
                    target_percentile=float(params.get("zatt_target_percentile", 60.0)),
                    workers=int(params.get("cpu_workers", 8)),
                    z_chunk=int(params.get("zatt_z_chunk", 32)),
                    prepass_fast=params.get("zatt_prepass_fast", True),
                    xy_stride=int(params.get("zatt_xy_stride", 16)),
                    save_plots=params.get("zatt_save_plots", True),
                    save_fits=params.get("zatt_save_fits", True),
                    save_z_fits=params.get("zatt_save_z_fits", True),
                    channels_to_process=channels_to_process,
                    params_dict=params,
                )

                # Thread-safe logger update
                with logger_lock:
                    logger_obj.add_record(
                        filepath=filepath, status="success", step="z_attenuation", output_dir=str(atten_output_dir)
                    )
                safe_callbacks.report_output("  [OK] Success: Z-attenuation correction complete")

        except Exception as e:
            # Thread-safe logger update
            with logger_lock:
                logger_obj.add_record(filepath=filepath, status="failed", step="z_attenuation", error_message=str(e))
            safe_callbacks.report_output(f"  [X] Error: {e}")

    # Save batch processing log
    logger_obj.save_to_csv()

    safe_callbacks.report_output(f"\n{logger_obj.get_summary()}")

    return logger_obj
