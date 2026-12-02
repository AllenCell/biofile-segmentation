"""
Per-timepoint measurement pipeline for 3D nuclei feature extraction.

This module orchestrates the processing of a single timepoint: loading mask
and raw images, relabeling masks for efficient GPU processing, and computing
measurements across multiple channels.

Functions
---------
process_timepoint : Main entry point for single timepoint processing
_io_mask_and_first_channel : Parallel I/O for mask and first channel
_relabel_sequential_view : Convert arbitrary labels to sequential 1..N

Dependencies
------------
numpy : Array operations
pandas : DataFrame construction
threading : Parallel I/O operations
sys : Error logging

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 435-522. All algorithms preserved exactly.

The sequential relabeling is critical for GPU performance - it allows us
to use dense array indexing instead of sparse lookups.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .gpu_measurements import gpu_label_reductions
from .image_readers import MaskReader, RawReader

# F25: Up to ``channel_threads`` threads within a single process may issue CuPy
# work for different channels concurrently. CuPy operations on the default
# stream are not safe to interleave from multiple host threads on one device, so
# we serialize the actual GPU compute with a process-wide lock. I/O (reading the
# next channel's image) still overlaps with another thread's GPU compute, which
# is the real benefit of channel threading; only the GPU section is serialized.
# This is per-process; the cross-process ``gpu_sema`` continues to bound how many
# processes touch the device simultaneously.
_GPU_PROCESS_LOCK = threading.Lock()


# Lazy CuPy initialization — deferred to first process_timepoint() call.
# This prevents the main process from creating a CUDA context at import time,
# which would hold VRAM and compete with GPU worker threads/processes.
_CUPY_AVAILABLE = False
_CP_MEM = None
_CP_PIN = None
_cupy_initialized = False


def _init_cupy():
    """Bind module globals to CuPy's default memory pools on first use.

    We deliberately do NOT install a private pool via ``set_allocator``: doing so
    makes ``cp.get_default_memory_pool()`` return a *different* object than the
    active allocator, so every ``get_default_memory_pool().free_all_blocks()``
    cleanup elsewhere (the CP measurement phase, backend cleanup, the gpu-mem
    probe) silently frees the wrong pool and never reclaims this phase's VRAM —
    which starved the CP phase and caused per-timepoint OutOfMemoryError on large
    volumes. Binding to the default pool keeps the whole process on one pool so
    those existing cleanups actually work.
    """
    global _CUPY_AVAILABLE, _CP_MEM, _CP_PIN, _cupy_initialized
    if _cupy_initialized:
        return
    _cupy_initialized = True
    try:
        import cupy as cp

        _CUPY_AVAILABLE = True
        _CP_MEM = cp.get_default_memory_pool()
        _CP_PIN = cp.get_default_pinned_memory_pool()
    except (ImportError, Exception):
        _CUPY_AVAILABLE = False


def _io_mask_and_first_channel(
    t: int, raw_reader: RawReader, first_ch: int, mask_reader: MaskReader
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load mask and first channel image in parallel.

    This function uses threading to overlap I/O for mask and raw image loading,
    reducing total loading time when both operations can run concurrently.

    Parameters
    ----------
    t : int
        Timepoint index to load
    raw_reader : RawReader
        Reader instance for raw intensity images
    first_ch : int
        First channel index to load
    mask_reader : MaskReader
        Reader instance for segmentation masks

    Returns
    -------
    msk : np.ndarray
        Mask array with shape (Z, Y, X), integer dtype
    img0 : np.ndarray
        First channel image with shape (Z, Y, X), float32

    Notes
    -----
    Original: lines 435-441

    Uses ThreadPoolExecutor with 2 workers to perform concurrent I/O.
    Both readers are assumed thread-safe for reading.
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_m = pool.submit(mask_reader.get, t)
        f_i = pool.submit(raw_reader.get_channel, t, first_ch)
        msk = f_m.result()
        img0 = f_i.result()
    return msk, img0


def _relabel_sequential_view(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Create sequential relabeling (1..N) of arbitrary mask labels.

    This function converts a mask with arbitrary integer labels (e.g., track IDs)
    into a sequential representation where labels are 1, 2, 3, ..., N.
    This sequential view is critical for efficient GPU processing with dense arrays.

    Parameters
    ----------
    mask : np.ndarray
        Input mask with shape (Z, Y, X), integer dtype
        Labels can be any positive integers; 0 = background

    Returns
    -------
    new_mask : np.ndarray
        Sequentially relabeled mask with shape (Z, Y, X), int32
        Labels are 1, 2, 3, ..., N where N = number of unique non-zero labels
        Background (0) remains 0
    labels_sorted : np.ndarray
        1D array of unique non-zero labels from input mask, sorted
        Length N, maps sequential indices to original label IDs

    Notes
    -----
    Original: lines 444-452

    Algorithm:
    1. Extract sorted unique non-zero labels from input
    2. Create mapping from original labels to sequential indices
    3. Apply mapping using searchsorted for efficient lookup

    The returned labels_sorted array preserves the original label IDs
    (e.g., track IDs) so results can be reported with original labels.

    Examples
    --------
    >>> mask = np.array([[0, 5, 5], [0, 5, 10], [10, 10, 0]])
    >>> new_mask, labels_sorted = _relabel_sequential_view(mask)
    >>> print(new_mask)
    [[0 1 1]
     [0 1 2]
     [2 2 0]]
    >>> print(labels_sorted)
    [5 10]
    """
    labels_sorted = np.unique(mask)
    labels_sorted = labels_sorted[labels_sorted != 0]

    if labels_sorted.size == 0:
        return mask.astype(np.int32, copy=False), labels_sorted

    new_mask = np.zeros_like(mask, dtype=np.int32)
    nz = mask != 0
    idx = np.searchsorted(labels_sorted, mask[nz])
    new_mask[nz] = (idx + 1).astype(np.int32)

    return new_mask, labels_sorted


def process_timepoint(
    t: int,
    raw_args: tuple,
    mask_args: tuple,
    channels: list[int],
    gpu_metrics: list[str],
    gpu: bool,
    channel_threads: int,
    gpu_sema,  # multiprocessing.BoundedSemaphore or None
    free_gpu_between_tp: bool,
    mask_type: str = "nuclei",  # Compartment: nuclei, cytoplasm, cell
    gpu_device: int | None = None,
) -> pd.DataFrame | None:
    """
    Process a single timepoint: load data, compute measurements, return DataFrame.

    This is the main worker function for parallel feature extraction. It handles:
    1. Loading mask and raw images
    2. Relabeling masks for efficient GPU processing
    3. Computing GPU measurements for each channel
    4. Managing GPU concurrency via semaphore
    5. Assembling results into a DataFrame

    Parameters
    ----------
    t : int
        Timepoint index to process
    raw_args : tuple
        Arguments for RawReader constructor: (raw, raw_pattern, norm, p_low, p_high)
    mask_args : tuple
        Arguments for MaskReader constructor: (masks, mask_pattern)
    channels : list of int
        Channel indices to measure (e.g., [0, 1, 2])
    gpu_metrics : list of str
        GPU metrics to compute (e.g., ['voxels', 'int_mean', 'centroid'])
    gpu : bool
        Whether GPU is available and should be used
    channel_threads : int
        Number of threads for parallel channel loading (after first channel)
    gpu_sema : multiprocessing.BoundedSemaphore or None
        Semaphore to limit concurrent GPU usage across processes
        Acquire before GPU computation, release after
    free_gpu_between_tp : bool
        If True, free all GPU memory blocks after processing this timepoint
    mask_type : str
        Compartment type for column naming: 'nuclei', 'cytoplasm', or 'cell'.
        Results in column names like 'gpu_int_mean_C0_nuclei'.
    gpu_device : int or None
        CUDA device index to bind this timepoint's GPU work to. If None,
        uses current/default CUDA device.

    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns:
        - 'timepoint' : int, constant for this timepoint
        - 'object_id' : int64, original label IDs from segmentation mask
        - 'gpu_<metric>_C<channel>_<mask_type>' : measurement columns
          e.g., 'gpu_int_mean_C0_nuclei', 'gpu_voxels_C1_cytoplasm'

        Returns None if:
        - No channels requested
        - Files not found (warning printed to stderr)
        - No labels present in mask

    Notes
    -----
    Original: lines 455-522

    Algorithm:
    1. Construct readers from serialized arguments
    2. Load mask and first channel in parallel
    3. Find unique labels and create sequential relabeling
    4. Measure first channel (reuse loaded image)
    5. Measure remaining channels (parallel if channel_threads > 1)
    6. Assemble DataFrame with timepoint and object_id columns

    GPU Concurrency:
    - If gpu_sema provided, acquire before GPU ops, release after
    - This limits number of processes simultaneously using GPU
    - Independent from CPU worker pool size

    Memory Management:
    - If free_gpu_between_tp=True, calls CuPy's free_all_blocks()
    - Helps prevent GPU memory accumulation across timepoints
    - Slight performance cost from more frequent allocations

    Error Handling:
    - FileNotFoundError: prints warning, returns None (skips timepoint)
    - Other exceptions: propagate to caller

    Examples
    --------
    >>> from multiprocessing import Manager
    >>> manager = Manager()
    >>> gpu_sema = manager.BoundedSemaphore(2)
    >>> df = process_timepoint(
    ...     t=10,
    ...     raw_args=("/data/raw", "T{t:03d}.tif", "none", 1.0, 99.0),
    ...     mask_args=("/data/masks", "mask_T{t:03d}.tif"),
    ...     channels=[0, 1],
    ...     gpu_metrics=['voxels', 'int_mean'],
    ...     gpu=True,
    ...     channel_threads=2,
    ...     gpu_sema=gpu_sema,
    ...     free_gpu_between_tp=False
    ... )
    """
    # Initialize CuPy on first call (lazy — avoids CUDA context in main process)
    if gpu:
        _init_cupy()

    # Pin CuPy + PyTorch to the assigned device for this worker thread
    if gpu and gpu_device is not None:
        from bfs2.utils.gpu_scheduler import set_gpu_device

        set_gpu_device(gpu_device)

    # Construct readers from serialized arguments
    raw_reader = RawReader(*raw_args)
    mask_reader = MaskReader(*mask_args)

    if not channels:
        return None

    # Load mask and first channel in parallel
    try:
        msk, img0 = _io_mask_and_first_channel(t, raw_reader, channels[0], mask_reader)
    except FileNotFoundError as e:
        sys.stderr.write(f"[warn] missing file(s) at t={t}: {e}\n")
        return None

    # Create sequential relabeling for efficient GPU processing.
    # This also returns sorted original labels, so avoid a second np.unique pass.
    msk_seq, labels_sorted = _relabel_sequential_view(msk)
    if labels_sorted.size == 0:
        return None

    def _select_gpu_device() -> None:
        """Bind current thread to the requested CUDA device."""
        if not gpu or gpu_device is None or not _CUPY_AVAILABLE:
            return
        try:
            import cupy as cp

            cp.cuda.Device(int(gpu_device)).use()
        except Exception:
            # Keep processing on default device if explicit binding fails.
            pass

    def measure_one_channel(ch: int, img: np.ndarray | None) -> dict[str, np.ndarray]:
        """
        Measure a single channel with GPU metrics.

        Parameters
        ----------
        ch : int
            Channel index
        img : np.ndarray or None
            Preloaded image (for first channel) or None (will load)

        Returns
        -------
        dict of str -> np.ndarray
            Measurement results keyed by '<metric>_C<channel>'
        """
        if img is None:
            img = raw_reader.get_channel(t, ch)

        results: dict[str, np.ndarray] = {}

        # _CUPY_AVAILABLE, not just `gpu`: gpu_label_reductions returns {} when
        # CuPy is unusable, and the caller iterates that dict, so a gpu=True run on
        # a host without a working CuPy silently produced a frame carrying only
        # timepoint/object_id. Fall through to the CPU reductions below instead.
        if gpu and _CUPY_AVAILABLE and gpu_metrics:
            # Serialize all CuPy work within this process: device binding +
            # compute must not interleave across channel threads (F25). Take the
            # per-process lock FIRST, then hold the cross-process semaphore only
            # around the actual GPU compute — otherwise several channel threads in
            # one process each grab a sema slot and then queue on the process lock,
            # monopolizing the cross-process GPU budget while running one at a time.
            with _GPU_PROCESS_LOCK:
                _select_gpu_device()
                if gpu_sema is not None:
                    gpu_sema.acquire()
                try:
                    # Compute GPU measurements
                    g = gpu_label_reductions(msk_seq, img, labels_sorted, gpu_metrics)
                finally:
                    if gpu_sema is not None:
                        gpu_sema.release()
        elif gpu_metrics:
            # Reuse the validated CPU reductions. Keep the established column
            # names so downstream classifiers see the same schema on either device.
            # Dense labels bound allocations even for sparse tracking IDs.
            from .gpu_features import _cpu_label_reductions_canonical

            reduced = _cpu_label_reductions_canonical(msk_seq, img, np.arange(1, len(labels_sorted) + 1), gpu_metrics)
            g = {f"gpu_{key}": value for key, value in reduced.items()}

        if gpu_metrics:
            # Add channel and compartment suffix to all metric keys
            # Format: gpu_<metric>_C<channel>_<compartment>
            for k, v in g.items():
                results[f"{k}_C{ch}_{mask_type}"] = v

        return results

    # Collect measurements for all channels
    results: dict[str, np.ndarray] = {}
    try:
        # First channel (reuse loaded image)
        results.update(measure_one_channel(channels[0], img0))
        del img0

        # Remaining channels
        rest = channels[1:]
        if rest and channel_threads > 1:
            # Parallel channel processing
            with ThreadPoolExecutor(max_workers=channel_threads) as tpool:
                futs = [tpool.submit(measure_one_channel, ch, None) for ch in rest]
                for f in futs:
                    results.update(f.result())
        else:
            # Sequential channel processing
            for ch in rest:
                results.update(measure_one_channel(ch, None))
    finally:
        # Clear GPU pools once per timepoint (not once per channel) to avoid
        # repeated expensive reallocations when multiple channels are measured.
        if gpu and free_gpu_between_tp and _CUPY_AVAILABLE:
            _select_gpu_device()
            try:
                if _CP_MEM is not None:
                    _CP_MEM.free_all_blocks()
                if _CP_PIN is not None:
                    _CP_PIN.free_all_blocks()
            except Exception:
                pass

    # Assemble DataFrame
    # Note: voxels -> µm³ conversion is applied in batch_processor before CSV write
    df = pd.DataFrame(results)
    df.insert(0, "object_id", labels_sorted.astype(np.int64))
    df.insert(0, "timepoint", int(t))

    return df
