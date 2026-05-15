import argparse
import gc
import re
import sys
import traceback
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Lock, Semaphore
from typing import Any

import numpy as np
from tifffile import imread, imwrite

# ============================================================================
# Local implementations of xp utilities (self-contained for cp3 environment)
# ============================================================================
# Check for CuPy availability
try:
    import cupy as cp
    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False


def get_array_module_from_array(arr):
    """Get the array module (numpy or cupy) based on the input array's type."""
    if _HAS_CUPY and hasattr(arr, '__cuda_array_interface__'):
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

    def __init__(self, max_pending: int = 2):
        self.queue = Queue(maxsize=max_pending)
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="saver")
        self.futures = []

    def save_async(self, path: str, data: np.ndarray, compression: str = 'zlib'):
        """Queue a save operation to run in background."""
        # Wait if too many pending saves
        future = self.executor.submit(imwrite, path, data, compression=compression)
        self.futures.append(future)

    def wait_all(self):
        """Wait for all pending saves to complete."""
        for future in self.futures:
            future.result()
        self.futures.clear()

    def shutdown(self):
        """Shutdown the executor."""
        self.wait_all()
        self.executor.shutdown(wait=True)


@dataclass
class DenoiseTask:
    """A single denoising task with all required metadata."""
    t_idx: int
    channel: int
    vol: np.ndarray
    output_path: Path
    raw_output_path: Path | None = None
    rescale_params: dict | None = None


class ThreadedDenoiser:
    """Multithreaded denoiser that shares a single model across worker threads.

    Architecture:
    - Uses a thread pool for parallel I/O (loading and saving)
    - GPU inference is performed with proper synchronization
    - Pipelined design keeps GPU busy while I/O happens in parallel

    The key insight is that even though GPU operations need synchronization,
    we can achieve high GPU utilization by:
    1. Pre-loading next images while current one is processing
    2. Saving outputs asynchronously while loading next batch
    3. Using worker threads to parallelize file I/O
    """

    def __init__(self, model: Any, max_workers: int = 4, use_gpu: bool = True):
        self.model = model
        self.max_workers = max_workers
        self.use_gpu = use_gpu

        # Thread pool for parallel file loading
        self.load_pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="loader")

        # Async saver for parallel file writing
        self.saver = PipelinedSaver(max_pending=max_workers)

        # Lock for GPU inference (CUDA operations need synchronization)
        self.gpu_lock = Lock()

        # Float statistics collection
        self.channel_float_stats: dict[int, dict] = {}
        self._stats_lock = Lock()

        print(f"[ThreadedDenoiser] Initialized with {max_workers} workers, GPU={use_gpu}", flush=True)

    def _log_mem(self, tag: str):
        if _PSUTIL:
            p = psutil.Process()
            rss = p.memory_info().rss / (1024**3)
            print(f"[MEM] {tag}: RSS={rss:.2f} GB", flush=True)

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

    def _convert_float_to_uint16(self, img: np.ndarray, out_min: float | None = None, out_max: float | None = None) -> np.ndarray:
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

    def _denoise_volume(self, rescaled_f32: np.ndarray, eval_mode: str = "3d") -> np.ndarray:
        """Perform GPU denoising with proper synchronization.

        Uses a lock to ensure thread-safe GPU access.
        """
        with self.gpu_lock:
            if eval_mode == "3d":
                # 3D volume processing
                local_p1 = float(xp_percentile(rescaled_f32, 1))
                local_p99 = float(xp_percentile(rescaled_f32, 99))
                local_norm = {"normalize": True, "norm3D": True, "lowhigh": [local_p1, local_p99]}

                out = self.model.eval(x=rescaled_f32, channels=[0, 0], tile=False, normalize=local_norm)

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
                    sl = self.model.eval(x=x2d, channels=[0, 0], tile=False, normalize={"normalize": False})
                    if isinstance(sl, np.ndarray) and sl.ndim == 3 and sl.shape[-1] == 1:
                        sl = sl[..., 0]
                    elif isinstance(sl, np.ndarray) and sl.ndim > 2:
                        sl = np.squeeze(sl)
                    out[zi] = sl

            # Clear GPU cache after inference
            if self.use_gpu:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            return out

    def _update_float_stats(self, ch: int, out: np.ndarray):
        """Collect float statistics for analysis."""
        with self._stats_lock:
            if ch not in self.channel_float_stats:
                self.channel_float_stats[ch] = {
                    "samples": [],
                    "mins": [],
                    "maxs": []
                }

            self.channel_float_stats[ch]["mins"].append(float(out.min()))
            self.channel_float_stats[ch]["maxs"].append(float(out.max()))

            # Sample pixels for histogram (subsample to limit memory)
            out_flat = out.flatten()
            step = max(1, len(out_flat) // 10000)
            self.channel_float_stats[ch]["samples"].extend(out_flat[::step].tolist())

    def process_task(self, task: DenoiseTask, mode: str, eval_mode: str,
                     p_low: float = 1.0, p_high: float = 99.0,
                     black_offset: int = 0) -> int:
        """Process a single denoising task.

        Returns 1 on success, 0 on failure.
        """
        try:
            t_idx = task.t_idx
            ch = task.channel
            vol = task.vol
            params = task.rescale_params or {}

            print(f"[ThreadedDenoiser] Processing T={t_idx} C={ch} shape={vol.shape}", flush=True)

            # Get per-channel rescaling parameters
            ch_raw_max = params.get("raw_max", 2000)
            ch_out_min = params.get("out_min", 0.0)
            ch_out_max = params.get("out_max", 65535.0)

            # Save raw if requested
            if task.raw_output_path:
                self.saver.save_async(str(task.raw_output_path), vol.astype(np.uint16), compression='zlib')
                print(f"[ThreadedDenoiser] Queued raw save -> {task.raw_output_path}", flush=True)

            # Rescale input
            if mode == "dynamic":
                rescaled_f32, scale = self._rescale_input_dynamic(vol, p_low, p_high)
                use_out_min, use_out_max = None, None
            else:
                # Constant mode
                if black_offset > 0:
                    vol_corr = vol - float(black_offset)
                    vol_corr[vol_corr < 0] = 0
                else:
                    vol_corr = vol
                rescaled_f32, scale = self._rescale_input_constant(vol_corr, float(ch_raw_max))
                use_out_min, use_out_max = ch_out_min, ch_out_max

            # GPU denoising (with lock for thread safety)
            out = self._denoise_volume(rescaled_f32, eval_mode)

            # Collect float statistics
            self._update_float_stats(ch, out)

            # Convert to uint16
            dn_out = self._convert_float_to_uint16(out, use_out_min, use_out_max)

            # Save output asynchronously
            self.saver.save_async(str(task.output_path), dn_out.copy(), compression='zlib')
            print(f"[ThreadedDenoiser] Queued save -> {task.output_path}", flush=True)

            # Free memory
            del vol, rescaled_f32, out, dn_out
            gc.collect()

            return 1

        except Exception as e:
            print(f"[ThreadedDenoiser] Error processing T={task.t_idx} C={task.channel}: {e}", flush=True)
            traceback.print_exc()
            return 0

    def process_task_with_semaphore(self, task: DenoiseTask, mode: str, eval_mode: str,
                                     p_low: float, p_high: float, black_offset: int,
                                     semaphore: Semaphore) -> int:
        """Process a single task and release semaphore when done (success or failure).

        This enables bounded parallelism - the semaphore limits how many tasks
        can be in-flight at once, preventing memory exhaustion.
        """
        try:
            return self.process_task(task, mode, eval_mode, p_low, p_high, black_offset)
        finally:
            # Always release the semaphore to allow next task to start
            semaphore.release()
            # Clear the volume reference to allow garbage collection
            task.vol = None

    def process_tasks_parallel(self, tasks: list[DenoiseTask], mode: str, eval_mode: str,
                               p_low: float = 1.0, p_high: float = 99.0,
                               black_offset: int = 0) -> int:
        """Process multiple denoising tasks with parallel I/O and pipelined GPU inference.

        Uses thread pool to parallelize:
        1. Loading images from disk (via pre-submitted futures)
        2. Saving outputs to disk (via PipelinedSaver)

        GPU inference is synchronized with a lock but stays busy due to pipelining.
        """
        processed = 0

        if not tasks:
            return 0

        print(f"[ThreadedDenoiser] Processing {len(tasks)} tasks with {self.max_workers} workers", flush=True)

        # Process tasks - GPU calls are synchronized but I/O is parallel
        # Use thread pool for processing, GPU lock ensures safe inference
        futures = []
        for task in tasks:
            future = self.load_pool.submit(
                self.process_task, task, mode, eval_mode, p_low, p_high, black_offset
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

    def get_float_stats(self) -> dict[int, dict]:
        """Compute final float statistics for all channels."""

        final_stats = {}

        with self._stats_lock:
            for ch, data in self.channel_float_stats.items():
                if not data["samples"]:
                    continue

                samples_arr = np.array(data["samples"])
                float_stats = {
                    "channel": ch,
                    "min": min(data["mins"]),
                    "max": max(data["maxs"]),
                    "mean": float(np.mean(samples_arr)),
                    "p50": float(xp_percentile(samples_arr, 50)),
                    "p95": float(xp_percentile(samples_arr, 95)),
                    "p99": float(xp_percentile(samples_arr, 99)),
                    "p99.9": float(xp_percentile(samples_arr, 99.9)),
                    "histogram": {
                        "counts": [],
                        "bin_edges": [],
                        "bin_centers": []
                    }
                }

                # Compute histogram
                hist_counts, hist_edges = np.histogram(samples_arr, bins=100)
                float_stats["histogram"]["counts"] = hist_counts.tolist()
                float_stats["histogram"]["bin_edges"] = hist_edges.tolist()
                float_stats["histogram"]["bin_centers"] = [
                    (hist_edges[i] + hist_edges[i+1]) / 2 for i in range(len(hist_counts))
                ]

                # Calculate mode
                mode_idx = int(np.argmax(hist_counts))
                float_stats["mode"] = float(float_stats["histogram"]["bin_centers"][mode_idx])

                final_stats[ch] = float_stats

        return final_stats

    def shutdown(self):
        """Shutdown thread pools and wait for pending saves."""
        print("[ThreadedDenoiser] Shutting down...", flush=True)
        self.load_pool.shutdown(wait=True)
        self.saver.shutdown()
        print("[ThreadedDenoiser] Shutdown complete", flush=True)


def main():
    ap = argparse.ArgumentParser(description="CP3 denoise runner")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["dynamic", "constant"], required=True)
    ap.add_argument("--channels", required=True)  # "0" or "0,1" or "all"
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--file_workers", type=int, default=2)
    ap.add_argument("--save_raw", action="store_true")
    ap.add_argument("--tp_start", type=int, default=None)
    ap.add_argument("--tp_end", type=int, default=None)
    # dynamic mode parameters
    ap.add_argument("--norm", default="percentile")
    ap.add_argument("--p_low", type=float, default=1.0)
    ap.add_argument("--p_high", type=float, default=99.0)
    # legacy constant parameters (deprecated, use per-channel)
    ap.add_argument("--black_offset", type=int, default=0)
    ap.add_argument("--raw_max", type=int, default=2000)
    ap.add_argument("--p99", type=int, default=8000)
    ap.add_argument("--out_min", type=float, default=0.0)
    ap.add_argument("--out_max", type=float, default=65535.0)
    # per-channel constant rescaling parameters (ch0-ch3)
    for ch in range(4):
        ap.add_argument(f"--ch{ch}_raw_max", type=int, default=2000)
        ap.add_argument(f"--ch{ch}_out_min", type=float, default=0.0)
        ap.add_argument(f"--ch{ch}_out_max", type=float, default=65535.0)
    # performance
    ap.add_argument("--eval_mode", choices=["slice", "3d"], default="3d")
    ap.add_argument("--scene", type=int, default=None)
    ap.add_argument("--no-gpu", action="store_false", dest="gpu", default=True, help="Disable GPU for denoising")
    ap.add_argument("--pipeline", action="store_true", default=True, help="Enable pipelined async I/O (default: True)")
    ap.add_argument("--threaded", action="store_true", default=True,
                    help="Enable multithreaded mode with shared model (default: True)")
    args = ap.parse_args()

    # Helper to get per-channel params (falls back to legacy if per-channel not set)
    def get_channel_params(ch: int):
        raw_max = getattr(args, f"ch{ch}_raw_max", args.raw_max)
        out_min = getattr(args, f"ch{ch}_out_min", args.out_min)
        out_max = getattr(args, f"ch{ch}_out_max", args.out_max)
        return raw_max, out_min, out_max

    try:
        from bioio import BioImage
    except Exception:
        BioImage = None
    try:
        from cellpose import denoise as cp_denoise
    except Exception as e:
        print("Cellpose denoise not available in CP3 env:", e)
        sys.exit(1)

    def parse_channels(s: str, raw: str):
        if s.strip().lower() == "all":
            try:
                from bioio import BioImage  # optional
                da = BioImage(raw).data
                C = int(da.sizes["C"]) if hasattr(da, "sizes") and "C" in da.sizes else 1
                return list(range(C))
            except Exception:
                return [0]
        out = []
        for part in str(s).split(","):
            s2 = part.strip()
            if s2:
                try:
                    out.append(int(s2))
                except Exception:
                    pass
        return out or [0]

    tp_range = (args.tp_start, args.tp_end) if (args.tp_start and args.tp_end) else None
    channels = parse_channels(args.channels, args.raw)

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

    def _iter_timepoints_tiff_dir(path: str, ch: int, tp_range: tuple[int,int] | None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield per-timepoint volumes from a directory of TIFF files.

        Returns (1-based timepoint index, ZYX float32 numpy array) for each TIFF matching the channel.
        """
        dir_path = Path(path)
        if not dir_path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        print(f"[CP3 Runner] Reading TIFFs from directory: {path}", flush=True)

        # Find all TIFF files matching the channel
        pattern = f"*_C{ch}_T*.tif"
        tiff_files = sorted(dir_path.glob(pattern))
        if not tiff_files:
            print(f"[CP3 Runner] No TIFF files found matching pattern: {pattern}", flush=True)
            return

        print(f"[CP3 Runner] Found {len(tiff_files)} TIFF files for channel {ch}", flush=True)

        # Parse timepoint from filename and filter by range
        for tiff_file in tiff_files:
            # Extract timepoint from filename (e.g., filename_C0_T0001.tif -> 1)
            match = re.search(r'_T(\d+)\.tif', tiff_file.name)
            if not match:
                print(f"[CP3 Runner] Skipping file (no timepoint): {tiff_file.name}", flush=True)
                continue

            t_idx = int(match.group(1))

            # Filter by timepoint range
            if tp_range is not None:
                if t_idx < tp_range[0] or t_idx > tp_range[1]:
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

    def _iter_timepoints_single_file(path: str, ch: int, tp_range: tuple[int,int] | None, scene_index: int | None):
        """Yield per-timepoint volumes using BioIO Dask to avoid loading full timelapse.

        Returns (1-based timepoint index, ZYX float32 numpy array) lazily per timepoint.
        """
        if BioImage is None:
            raise RuntimeError("bioio not installed in CP3 env; required for ND2/CZI/OME-TIFF")
        print(f"[CP3 Runner] Opening with BioImage: {path}", flush=True)
        bio = BioImage(path)
        # Optional scene selection (0-based)
        if scene_index is not None:
            try:
                bio.set_scene(scene_index)
                print(f"[CP3 Runner] set scene index={scene_index} current={getattr(bio, 'current_scene', None)}", flush=True)
            except Exception as e:
                print(f"[CP3 Runner] WARN: could not set scene {scene_index}: {e}", flush=True)
        try:
            print(f"[CP3 Runner] dims.order={getattr(bio.dims, 'order', 'unknown')} shape={getattr(bio, 'shape', 'unknown')}", flush=True)
        except Exception:
            pass
        # Print channel names and physical pixel sizes when available
        try:
            ch_names = getattr(bio, 'channel_names', None)
            if ch_names is not None:
                print(f"[CP3 Runner] channel_names={list(ch_names)}", flush=True)
        except Exception as e:
            print(f"[CP3 Runner] channel_names not available: {e}", flush=True)
        try:
            pps = getattr(bio, 'physical_pixel_sizes', None)
            if pps is not None:
                print(f"[CP3 Runner] voxel size (Z,Y,X)=({getattr(pps,'Z',None)},{getattr(pps,'Y',None)},{getattr(pps,'X',None)})", flush=True)
        except Exception:
            pass
        # Read metadata only to get counts; does not load pixel data
        try:
            da_meta = getattr(bio, 'xarray_dask_data', None)
            if da_meta is None:
                da_meta = bio.data  # fallback
            print(f"[CP3 Runner] xarray dims={getattr(da_meta, 'dims', 'unknown')} sizes={getattr(da_meta, 'sizes', {})}", flush=True)
            T = int(da_meta.sizes["T"]) if hasattr(da_meta, "sizes") and "T" in da_meta.sizes else 1
            C = int(da_meta.sizes["C"]) if hasattr(da_meta, "sizes") and "C" in da_meta.sizes else 1
            try:
                if hasattr(da_meta, 'coords') and 'C' in da_meta.coords:
                    ch_vals = list(da_meta.coords['C'].values)
                    print(f"[CP3 Runner] channel coords C={ch_vals}", flush=True)
            except Exception as e:
                print(f"[CP3 Runner] could not read channel coords: {e}", flush=True)
        except Exception:
            # Fallback if .data unavailable; assume at least one frame/channel
            T, C = 1, 1
        if ch < 0 or ch >= C:
            ch = 0
        # Determine zero-based iteration window from 1-based tp_range
        if tp_range is not None:
            s1, e1 = tp_range
            s0 = max(0, int(s1) - 1)
            e0 = min(T - 1, int(e1) - 1)
        else:
            s0, e0 = 0, T - 1
        for t in range(s0, e0 + 1):
            # Dask-delayed 4D array in CZYX order for this timepoint only
            print(f"[CP3 Runner] get_image_dask_data('CZYX', T={t})", flush=True)
            lazy_czyx = bio.get_image_dask_data("CZYX", T=t)
            try:
                print(f"[CP3 Runner] lazy_czyx: type={type(lazy_czyx)} shape={getattr(lazy_czyx, 'shape', None)} chunks={getattr(lazy_czyx, 'chunks', None)}", flush=True)
            except Exception:
                pass
            try:
                lazy_zyx = lazy_czyx[ch]  # select channel lazily
            except Exception:
                lazy_zyx = lazy_czyx[0]
            try:
                print(f"[CP3 Runner] lazy_zyx before compute: shape={getattr(lazy_zyx, 'shape', None)} chunks={getattr(lazy_zyx, 'chunks', None)}", flush=True)
            except Exception:
                pass
            _log_mem(f"before compute T={t+1} C={ch}")
            vol_np = lazy_zyx.compute()  # compute single TP+channel
            print(f"[CP3 Runner] computed: type={type(vol_np)} shape={getattr(vol_np, 'shape', None)} dtype={getattr(vol_np, 'dtype', None)} nbytes={getattr(vol_np, 'nbytes', None)}", flush=True)
            vol = np.asarray(vol_np, dtype=np.float32, order="C")
            del vol_np, lazy_zyx, lazy_czyx
            gc.collect()
            _log_mem(f"after compute T={t+1} C={ch}")
            yield (t + 1), vol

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

    def convert_float_to_uint16(img: np.ndarray, out_min: float | None = None, out_max: float | None = None) -> np.ndarray:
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
            print(f"[CP3 Runner] convert_float_to_uint16: float thresholds out_min={out_min:.4f}, out_max={out_max:.4f}", flush=True)

            # Work directly with float values
            img_float = img.astype(np.float32)

            # Count pixels in each region (in float space)
            below_min = np.sum(img_float < out_min)
            in_range = np.sum((img_float >= out_min) & (img_float <= out_max))
            above_max = np.sum(img_float > out_max)
            total = img_float.size
            print(f"[CP3 Runner] convert_float_to_uint16: {below_min} ({below_min/total*100:.1f}%) below out_min, "
                  f"{in_range} ({in_range/total*100:.1f}%) in range, "
                  f"{above_max} ({above_max/total*100:.1f}%) above out_max", flush=True)

            # Create output array
            out = np.zeros_like(img_float, dtype=np.float32)

            # Values below out_min -> 0 (already zeros)

            # Values in [out_min, out_max] -> stretch to [0, 65535]
            mask_in_range = (img_float >= out_min) & (img_float <= out_max)
            if out_max > out_min:
                out[mask_in_range] = (img_float[mask_in_range] - out_min) / (out_max - out_min) * 65535.0

            # Values above out_max -> 65535
            out[img_float > out_max] = 65535.0

            print(f"[CP3 Runner] convert_float_to_uint16: output uint16 range=[{out.min():.1f}, {out.max():.1f}]", flush=True)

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
    print(f"[CP3 Runner] Initializing DenoiseModel with gpu={args.gpu}", flush=True)

    # Add explicit device check
    import torch
    if args.gpu and torch.cuda.is_available():
        print(f"[CP3 Runner] PyTorch CUDA available: {torch.cuda.device_count()} device(s)", flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"[CP3 Runner]   GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
        print(f"[CP3 Runner] Current CUDA device: {torch.cuda.current_device()}", flush=True)

    model = cp_denoise.DenoiseModel(gpu=args.gpu, model_type="denoise_cyto", nchan=1, chan2=False)

    # Verify model device after initialization
    print("[CP3 Runner] Model initialized", flush=True)
    if hasattr(model, 'device'):
        print(f"[CP3 Runner] Model device: {model.device}", flush=True)
    if hasattr(model, 'net') and hasattr(model.net, 'device'):
        print(f"[CP3 Runner] Model.net device: {model.net.device}", flush=True)

    # Ensure output folders
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[CP3 Runner] Input: {args.raw}", flush=True)
        print(f"[CP3 Runner] Mode: {args.mode}  Channels: {channels}  TP range: {tp_range}")
        print(f"[CP3 Runner] Threaded mode: {args.threaded}  Max workers: {args.max_workers}", flush=True)

        # Detect if input is a directory of TIFFs or a single file
        input_path = Path(args.raw)
        is_tiff_dir = input_path.exists() and input_path.is_dir()

        if is_tiff_dir:
            print("[CP3 Runner] Input is a TIFF directory", flush=True)
        else:
            print("[CP3 Runner] Input is a single file (ND2/CZI/OME-TIFF)", flush=True)

        # ============================================================
        # THREADED MODE: Use ThreadedDenoiser for parallel processing
        # ============================================================
        if args.threaded:
            print("[CP3 Runner] Using THREADED mode with shared model", flush=True)

            # Initialize ThreadedDenoiser with shared model
            denoiser = ThreadedDenoiser(
                model=model,
                max_workers=args.max_workers,
                use_gpu=args.gpu
            )

            try:
                # STREAMING MODE: Load and process one task at a time with bounded parallelism
                # This prevents memory exhaustion by only keeping max_workers volumes in memory
                max_in_flight = args.max_workers
                semaphore = Semaphore(max_in_flight)
                futures = []
                processed = 0
                task_count = 0

                print(f"[CP3 Runner] Using STREAMING mode with max {max_in_flight} tasks in flight", flush=True)

                for ch in channels:
                    # Extract base stem ONCE per channel
                    if is_tiff_dir:
                        raw_stem = Path(args.raw).name
                    else:
                        raw_stem = Path(args.raw).stem

                    # Determine scene index
                    if args.scene is not None:
                        scene_idx = args.scene
                    elif '_S' in raw_stem and re.search(r'_S(\d+)$', raw_stem):
                        scene_match = re.search(r'_S(\d+)$', raw_stem)
                        scene_idx = int(scene_match.group(1))
                    else:
                        scene_idx = None

                    print(f"[CP3 Runner] Channel {ch}: raw_stem={raw_stem}, scene_idx={scene_idx}", flush=True)

                    # Get per-channel rescaling parameters
                    ch_raw_max, ch_out_min, ch_out_max = get_channel_params(ch)

                    # Choose iterator based on input type
                    if is_tiff_dir:
                        timepoint_iterator = _iter_timepoints_tiff_dir(args.raw, ch, tp_range)
                    else:
                        timepoint_iterator = _iter_timepoints_single_file(args.raw, ch, tp_range, args.scene)

                    for t_idx, vol in timepoint_iterator:
                        # Wait for a slot to be available (blocks if max_in_flight reached)
                        # This is the key to bounded memory usage - we only load next volume
                        # after a previous task has completed and released its slot
                        semaphore.acquire()

                        print(f"[CP3 Runner] Loaded T={t_idx} C={ch} shape={vol.shape}", flush=True)

                        # Generate output filename
                        scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
                        base_filename = f"{raw_stem}{scene_suffix if args.scene is not None else ''}_C{ch}_T{t_idx:04d}"

                        output_path = out_root / f"{base_filename}.tif"
                        raw_output_path = out_root / f"{base_filename}_raw.tif" if args.save_raw else None

                        # Create task
                        task = DenoiseTask(
                            t_idx=t_idx,
                            channel=ch,
                            vol=vol,
                            output_path=output_path,
                            raw_output_path=raw_output_path,
                            rescale_params={
                                "raw_max": ch_raw_max,
                                "out_min": ch_out_min,
                                "out_max": ch_out_max
                            }
                        )

                        # Submit task - semaphore will be released when task completes
                        future = denoiser.load_pool.submit(
                            denoiser.process_task_with_semaphore,
                            task, args.mode, args.eval_mode,
                            args.p_low, args.p_high, args.black_offset,
                            semaphore
                        )
                        futures.append(future)
                        task_count += 1

                        # Periodically clean up completed futures to free memory
                        if len(futures) > max_in_flight * 2:
                            done_futures = [f for f in futures if f.done()]
                            for f in done_futures:
                                try:
                                    processed += f.result()
                                except Exception as e:
                                    print(f"[CP3 Runner] Task failed: {e}", flush=True)
                            futures = [f for f in futures if not f.done()]

                print(f"[CP3 Runner] Submitted {task_count} tasks, waiting for completion...", flush=True)

                # Wait for all remaining tasks to complete
                for future in as_completed(futures):
                    try:
                        processed += future.result()
                    except Exception as e:
                        print(f"[CP3 Runner] Task failed: {e}", flush=True)

                # Get and save float statistics
                channel_float_stats = denoiser.get_float_stats()
                if channel_float_stats:
                    import json

                    # Save per-channel files
                    for ch, ch_stats in channel_float_stats.items():
                        ch_stats_file = out_root / f"float_stats_ch{ch}.json"
                        with open(ch_stats_file, 'w') as f:
                            json.dump({ch: ch_stats}, f, indent=2)
                        print(f"[CP3 Runner] Saved Ch{ch} float statistics to {ch_stats_file}", flush=True)

                    # Save main float_stats.json
                    stats_file = out_root / "float_stats.json"
                    with open(stats_file, 'w') as f:
                        json.dump(channel_float_stats, f, indent=2)
                    print(f"[CP3 Runner] Saved float statistics to {stats_file}", flush=True)

                print(f"[CP3 Runner] Processed {processed} timepoints into {out_root}", flush=True)

            finally:
                denoiser.shutdown()

        # ============================================================
        # SEQUENTIAL MODE: Original processing (fallback)
        # ============================================================
        else:
            print("[CP3 Runner] Using SEQUENTIAL mode", flush=True)

            processed = 0
            # Collect float statistics per channel for analysis
            channel_float_stats = {}

            # Initialize pipelined saver for async I/O (keeps GPU busy while saving)
            saver = PipelinedSaver(max_pending=3) if args.pipeline else None
            if saver:
                print("[CP3 Runner] Pipelined async I/O enabled - GPU will stay busy during file saves", flush=True)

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
                elif '_S' in raw_stem and re.search(r'_S(\d+)$', raw_stem):
                    # Extract scene from raw_stem (e.g., "filename_S0" -> scene_idx=0)
                    scene_match = re.search(r'_S(\d+)$', raw_stem)
                    scene_idx = int(scene_match.group(1))
                else:
                    scene_idx = None

                print(f"[CP3 Runner] Channel {ch}: raw_stem={raw_stem}, scene_idx={scene_idx}", flush=True)

                # Initialize float stats collection for this channel
                ch_float_samples = []
                ch_float_mins = []
                ch_float_maxs = []

                # Choose appropriate iterator based on input type
                if is_tiff_dir:
                    timepoint_iterator = _iter_timepoints_tiff_dir(args.raw, ch, tp_range)
                else:
                    timepoint_iterator = _iter_timepoints_single_file(args.raw, ch, tp_range, args.scene)

                for t_idx, vol in timepoint_iterator:
                    z, y, x = vol.shape
                    print(f"[CP3 Runner] T={t_idx} C={ch} shape={vol.shape} min={vol.min():.1f} max={vol.max():.1f}", flush=True)
                    _log_mem(f"after load T={t_idx} C={ch}")

                    # Generate output filename (per timepoint)
                    scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
                    base_filename = f"{raw_stem}{scene_suffix if args.scene is not None else ''}_C{ch}_T{t_idx:04d}"

                    if args.save_raw:
                        raw_filename = f"{base_filename}_raw.tif"
                        raw_out = out_root / raw_filename
                        if saver:
                            saver.save_async(str(raw_out), vol.astype(np.uint16), compression='zlib')
                            print(f"[CP3 Runner] queued raw save -> {raw_out}", flush=True)
                        else:
                            imwrite(str(raw_out), vol.astype(np.uint16), compression='zlib')
                            print(f"[CP3 Runner] saved raw -> {raw_out}", flush=True)

                    # Get per-channel rescaling parameters
                    ch_raw_max, ch_out_min, ch_out_max = get_channel_params(ch)

                    # Whole-volume rescale to [0, 1] float32 (BFS_v1 style)
                    if args.mode == "dynamic":
                        # Dynamic: per-timepoint percentile normalization to [0, 1]
                        rescaled_f32, scale = rescale_input_dynamic(vol, args.p_low, args.p_high)
                        print(f"[CP3 Runner] dynamic rescale scale={scale:.6f} p_low={args.p_low} p_high={args.p_high}", flush=True)
                        # For dynamic mode, output conversion uses image statistics
                        use_out_min, use_out_max = None, None
                    else:
                        # Constant: fixed raw_max scaling to [0, 1]
                        # Apply black offset correction if specified (legacy, usually 0)
                        if args.black_offset > 0:
                            vol_corr = vol - float(args.black_offset)
                            vol_corr[vol_corr < 0] = 0
                        else:
                            vol_corr = vol
                        rescaled_f32, scale = rescale_input_constant(vol_corr, float(ch_raw_max))
                        print(f"[CP3 Runner] constant rescale scale={scale:.6f} raw_max={ch_raw_max} out_min={ch_out_min} out_max={ch_out_max}", flush=True)
                        # For constant mode, use explicit out_min/out_max
                        use_out_min, use_out_max = ch_out_min, ch_out_max

                    _log_mem(f"after rescale T={t_idx} C={ch}")

                    if args.eval_mode == "3d":
                        # One eval per 3D stack - input is already [0, 1] float32
                        # Cellpose denoise expects float32 input in [0, 1] range
                        # Use lowhigh to tell Cellpose the intensity range for internal normalization
                        local_p1 = float(np.percentile(rescaled_f32, 1))
                        local_p99 = float(np.percentile(rescaled_f32, 99))
                        local_norm = {"normalize": True, "norm3D": True, "lowhigh": [local_p1, local_p99]}
                        print(f"[CP3 Runner] eval 3D: lowhigh=[{local_p1:.4f},{local_p99:.4f}]", flush=True)
                        out = model.eval(x=rescaled_f32, channels=[0, 0], tile=False, normalize=local_norm)
                        # Ensure output shape is ZYX
                        if isinstance(out, np.ndarray) and out.ndim == 4 and out.shape[-1] == 1:
                            out = out[..., 0]
                        elif isinstance(out, np.ndarray) and out.ndim > 3:
                            out = np.squeeze(out)
                        if out.shape != rescaled_f32.shape:
                            print(f"[CP3 Runner] WARN: 3D output shape {out.shape} != input {rescaled_f32.shape}", flush=True)
                    else:
                        # Per-slice (faster startup, lower memory)
                        out = np.zeros_like(rescaled_f32, dtype=np.float32)
                        for zi in range(z):
                            x2d = rescaled_f32[zi]  # Already [0, 1] float32
                            sl = model.eval(x=x2d, channels=[0, 0], tile=False, normalize={"normalize": False})
                            if isinstance(sl, np.ndarray) and sl.ndim == 3 and sl.shape[-1] == 1:
                                sl = sl[..., 0]
                            elif isinstance(sl, np.ndarray) and sl.ndim > 2:
                                sl = np.squeeze(sl)
                            out[zi] = sl
                            if zi % max(1, z // 5) == 0:
                                _log_mem(f"denoise slice z={zi} T={t_idx} C={ch}")

                    # Collect float statistics before conversion
                    ch_float_mins.append(float(out.min()))
                    ch_float_maxs.append(float(out.max()))
                    # Sample pixels for histogram (subsample to limit memory)
                    out_flat = out.flatten()
                    step = max(1, len(out_flat) // 10000)
                    ch_float_samples.extend(out_flat[::step].tolist())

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
                        saver.save_async(str(out_path), dn_out.copy(), compression='zlib')
                        print(f"[CP3 Runner] queued save -> {out_path}", flush=True)
                    else:
                        imwrite(str(out_path), dn_out, compression='zlib')
                        print(f"[CP3 Runner] saved denoised -> {out_path}", flush=True)

                    # free per-TP buffers to keep memory low
                    del vol, rescaled_f32, out, dn_out
                    gc.collect()
                    # Release GPU memory
                    if args.gpu:
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    _log_mem(f"after save T={t_idx} C={ch}")
                    processed += 1

                # After processing all timepoints for this channel, compute and save float stats
                if ch_float_samples:
                    import json
                    samples_arr = np.array(ch_float_samples)
                    float_stats = {
                        "channel": ch,
                        "min": min(ch_float_mins),
                        "max": max(ch_float_maxs),
                        "mean": float(np.mean(samples_arr)),
                        "p50": float(np.percentile(samples_arr, 50)),
                        "p95": float(np.percentile(samples_arr, 95)),
                        "p99": float(np.percentile(samples_arr, 99)),
                        "p99.9": float(np.percentile(samples_arr, 99.9)),
                        "histogram": {
                            "counts": [],
                            "bin_edges": [],
                            "bin_centers": []
                        }
                    }
                    # Compute histogram in float space
                    hist_counts, hist_edges = np.histogram(samples_arr, bins=100)
                    float_stats["histogram"]["counts"] = hist_counts.tolist()
                    float_stats["histogram"]["bin_edges"] = hist_edges.tolist()
                    float_stats["histogram"]["bin_centers"] = [
                        (hist_edges[i] + hist_edges[i+1]) / 2 for i in range(len(hist_counts))
                    ]

                    # Calculate mode (most frequent bin)
                    mode_idx = int(np.argmax(hist_counts))
                    float_stats["mode"] = float(float_stats["histogram"]["bin_centers"][mode_idx])

                    channel_float_stats[ch] = float_stats
                    print(f"[CP3 Runner] Ch{ch} float stats: min={float_stats['min']:.4f}, max={float_stats['max']:.4f}, "
                          f"p99={float_stats['p99']:.4f}, mode={float_stats['mode']:.4f}", flush=True)

            # Save all channel float stats to JSON
            # When running in parallel mode, each task processes one channel, so we save per-channel files
            # The UI will merge these files when displaying results
            if channel_float_stats:
                import json

                # Save per-channel files (for parallel mode - no conflict)
                for ch, ch_stats in channel_float_stats.items():
                    ch_stats_file = out_root / f"float_stats_ch{ch}.json"
                    with open(ch_stats_file, 'w') as f:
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
                    with open(stats_file, 'w') as f:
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
        if 'denoiser' in locals():
            try:
                denoiser.shutdown()
            except Exception:
                pass
        if 'saver' in locals() and saver:
            try:
                saver.shutdown()
            except Exception:
                pass
        print("Denoise run failed:")
        print("Exception:", e)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


