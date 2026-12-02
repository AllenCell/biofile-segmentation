"""
OME-Zarr Converter for BFS2

Fast, tile-aligned converter for folders of TIFF/ND2/CZI into OME-Zarr (NGFF),
optimized for 3D segmentation (Cellpose 3DFlow, BFS 2.0).

Key Features
------------
- Recursively scans folders for image files and converts each to `.zarr`
- Handles single/multi-channel stacks with optional timepoints
- Timelapse mode: combines files by timepoint pattern into single zarr
- Chunking matches GPU tiles: default (1,1,64,1024,1024) for (T,C,Z,Y,X)
- Blosc(Zstd, BITSHUFFLE) compression for fast read/write
- Parallel processing with configurable workers
- Lazy reads using tifffile.aszarr() + dask for huge TIFFs
- Zarr v2 format for maximum tool compatibility

Performance Tips
----------------
- NVMe SSDs: workers 8-12 (overlapping I/O smooths bursty writes)
- SATA SSDs: workers 4-6
- HDDs: workers 2 max
- Thread tuning: 1.5-2.5x CPU threads for I/O overlap
- Compression level 1 for speed, 2-3 for better compression

Dependencies
------------
pip install dask zarr numcodecs tifffile
pip install bioio bioio-nd2 bioio-czi  # For ND2/CZI files
"""

from __future__ import annotations

import gc
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import UTC
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import dask
import dask.array as da
import numcodecs
import numpy as np
import zarr

from bfs2.io.formats import DEFAULT_INPUT_PATTERN_STR, is_supported_image_path, missing_plugin_hint
from bfs2.io.remote_file_utils import get_bioimage_kwargs, get_file_extension
from bfs2.utils.channel_naming import CHANNEL_REGEX_LAST
from bfs2.utils.path_utils import (
    ZARR_STAGING_MARKER,
    is_url_path,
    is_zarr_staging_path,
    safe_path_exists,
    win_safe_path,
)
from bfs2.utils.zarr_retry import install_zarr_windows_retry

from .nvcomp_codec import (
    HAVE_NVCOMP,
    HAVE_ZSTANDARD,
    NVCOMP_PINNED_MIN_BATCHES,
    MultiThreadZstdCodec,
    NvcompZstdCompat,
    _release_device_memory,
    _staging_buffer,
    cap_batch_for_device_memory,
    decode_zstd_strips_on_gpu,
    encode_batch_on_gpu,
    encode_on_gpu,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# zarr's local store renames <key>.<uuid>.partial over <key>; on Windows that
# fails with WinError 5 whenever another handle (a concurrent reader, a virus
# scanner) has the destination open. This module is the only zarr *writer* in
# bfs2, so installing the retry here covers every store -- including the ones
# zarr builds itself when open_group() is handed a path instead of a store.
install_zarr_windows_retry()


class ConvertFolderSummary(TypedDict, total=False):
    """Result dict returned by ``convert_folder`` and its sub-paths.

    All keys are optional because the early-exit ``no_files`` branch sets
    only ``status`` + ``total``, the standard path adds per-file failures,
    the position-folder path uses ``failed_positions``, and the time-combine
    path adds ``time_series`` and concat counters.
    """

    status: str
    total: int
    success: int
    failed: int
    failed_files: list[tuple[str, str]]
    failed_positions: list[tuple[str, str]]
    output_dir: str
    total_files: int
    time_series: int
    concat_success: int
    concat_failed: int


# Optional: BioIO for ND2/CZI
HAVE_BIOIO = True
try:
    from bioio import BioImage
except ImportError:
    HAVE_BIOIO = False
    logger.warning("bioio not available; ND2/CZI will use TIFF path")


def _configure_thread_env(blosc_threads: int = 1) -> None:
    """Keep nested native threading from fighting Dask chunk parallelism."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["BLOSC_NTHREADS"] = str(max(1, int(blosc_threads)))


# ---------------------------------------------------------------------------
# Global shared I/O pool for prefetch caches
# ---------------------------------------------------------------------------
# When multiple folders convert in parallel, each _PrefetchCache submits work
# to this single shared pool.  This prevents disk thrashing from 6+ folders
# each spawning 8 I/O threads (48+ concurrent readers).  The pool size is set
# once on first use and stays fixed for the process lifetime.

_GLOBAL_IO_POOL: ThreadPoolExecutor | None = None
_GLOBAL_IO_POOL_LOCK = threading.Lock()
_GLOBAL_IO_POOL_REFS = 0  # number of active caches using the pool


def _get_global_io_pool(max_workers: int) -> ThreadPoolExecutor:
    """Get or create the global I/O thread pool."""
    global _GLOBAL_IO_POOL, _GLOBAL_IO_POOL_REFS
    with _GLOBAL_IO_POOL_LOCK:
        if _GLOBAL_IO_POOL is None:
            _GLOBAL_IO_POOL = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="prefetch",
            )
            logger.info("Global prefetch pool created: %d I/O threads", max_workers)
        _GLOBAL_IO_POOL_REFS += 1
        return _GLOBAL_IO_POOL


def _release_global_io_pool() -> None:
    """Decrement ref count; shut down pool when no caches remain."""
    global _GLOBAL_IO_POOL, _GLOBAL_IO_POOL_REFS
    with _GLOBAL_IO_POOL_LOCK:
        _GLOBAL_IO_POOL_REFS = max(0, _GLOBAL_IO_POOL_REFS - 1)
        if _GLOBAL_IO_POOL_REFS == 0 and _GLOBAL_IO_POOL is not None:
            _GLOBAL_IO_POOL.shutdown(wait=False)
            _GLOBAL_IO_POOL = None
            logger.info("Global prefetch pool shut down")


# Fraction of currently-available host RAM one _PrefetchCache may hold in
# unconsumed volumes.  Several caches can prefetch concurrently (one per
# parallel position), so each takes only a small slice (finding I27).
_PREFETCH_RAM_FRACTION = 0.125
# Fallback byte budget when available RAM cannot be queried (psutil missing).
_PREFETCH_FALLBACK_BUDGET_BYTES = 2 * 1024**3


def _prefetch_byte_budget() -> int:
    """Byte budget for one prefetch cache, tied to available host RAM (I27)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available * _PREFETCH_RAM_FRACTION)
    except Exception:
        return _PREFETCH_FALLBACK_BUDGET_BYTES


class _PrefetchCache:
    """Order-independent read-ahead cache for TIF files.

    GPU compression is orders of magnitude faster than disk reads (~50ms vs
    ~1.5s per file).  Without prefetching, dask worker threads block on
    imread while the GPU sits idle.

    Handles arbitrary access order (dask doesn't guarantee sequential chunk
    processing).  Maintains a sequential read-ahead pipeline while also
    submitting any out-of-order file on demand.  Memory is bounded BOTH by
    ``ahead`` files and by ``max_bytes`` of unconsumed volume data, with the
    effective read-ahead derived from available host RAM so parallel
    positions can't multiply ``ahead`` full volumes into an OOM (finding
    I27).  Multiple caches share the global I/O pool.

    Usage::

        cache = _PrefetchCache(paths, shape, dtype, ahead=4, io_workers=4)
        cache.start()           # kick off first `ahead` reads
        arr = cache.get(path)   # blocks if not yet loaded
        cache.shutdown()
    """

    def __init__(
        self,
        paths: list[str],
        shape: tuple[int, int, int],
        dtype: np.dtype,
        ahead: int = 4,
        io_workers: int = 4,
        max_bytes: int | None = None,
    ) -> None:
        self._paths = paths
        self._path_to_idx = {p: i for i, p in enumerate(paths)}
        self._shape = shape
        self._dtype = dtype
        self._io_workers = io_workers
        # Bound read-ahead by bytes: never hold more than max_bytes of
        # unconsumed volumes, regardless of the requested `ahead` (I27).
        self._max_bytes = _prefetch_byte_budget() if max_bytes is None else int(max_bytes)
        volume_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        budget_ahead = max(1, self._max_bytes // max(1, volume_bytes))
        self._ahead = max(1, min(int(ahead), budget_ahead))
        if self._ahead < ahead:
            logger.info(
                "prefetch: ahead capped %d -> %d (volume=%.0f MB, budget=%.0f MB)",
                ahead,
                self._ahead,
                volume_bytes / (1024 * 1024),
                self._max_bytes / (1024 * 1024),
            )
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._ready: dict[str, threading.Event] = {p: threading.Event() for p in paths}
        self._pool: ThreadPoolExecutor | None = None
        # Track which files have been submitted (by index).
        self._submitted: set[int] = set()
        self._submit_lock = threading.Lock()
        # Sequential cursor for read-ahead pipeline.
        self._seq_cursor = 0

    def _read_one(self, path: str) -> None:
        """Read a single TIF file into the cache (never blocks)."""
        import tifffile

        t0 = time.perf_counter()
        data = tifffile.imread(path)
        data = _normalize_tiff_volume(data)
        if data.dtype != self._dtype:
            data = data.astype(self._dtype)
        elapsed = time.perf_counter() - t0
        mb = data.nbytes / (1024 * 1024)
        logger.info(
            "prefetch: %s %.0f MB in %.2fs (%.0f MB/s)",
            Path(path).name,
            mb,
            elapsed,
            mb / max(0.001, elapsed),
        )
        with self._lock:
            self._cache[path] = data
        self._ready[path].set()

    def _ensure_submitted(self, idx: int) -> None:
        """Submit file at *idx* if not already submitted (call under lock).

        Respects memory backpressure: won't submit if cache already holds
        ``_ahead`` unconsumed files (unless this is an on-demand request
        from ``get()``).
        """
        if idx not in self._submitted and idx < len(self._paths):
            self._submitted.add(idx)
            self._pool.submit(self._read_one, self._paths[idx])

    def _advance_sequential(self, count: int = 1) -> None:
        """Advance the sequential cursor, submitting the next files.

        Applies memory backpressure: stops submitting if the cache already
        holds ``_ahead`` unconsumed files OR ``_max_bytes`` of unconsumed
        data, preventing unbounded RAM growth (I27).
        """
        with self._submit_lock:
            for _ in range(count):
                # Backpressure: don't prefetch if cache is already full.
                with self._lock:
                    cache_size = len(self._cache)
                    cache_bytes = sum(arr.nbytes for arr in self._cache.values())
                if cache_size >= self._ahead or cache_bytes >= self._max_bytes:
                    break
                # Skip already-submitted indices.
                while self._seq_cursor < len(self._paths) and self._seq_cursor in self._submitted:
                    self._seq_cursor += 1
                if self._seq_cursor < len(self._paths):
                    self._ensure_submitted(self._seq_cursor)
                    self._seq_cursor += 1

    def start(self) -> None:
        """Submit the first ``ahead`` reads to the shared global I/O pool."""
        self._pool = _get_global_io_pool(self._io_workers)
        n_initial = min(self._ahead, len(self._paths))
        with self._submit_lock:
            for i in range(n_initial):
                self._ensure_submitted(i)
            self._seq_cursor = n_initial

    def get(self, path: str) -> np.ndarray:
        """Return pre-loaded array, blocking if not yet ready.

        If the requested file hasn't been submitted yet (dask accessing
        out of order), it is submitted immediately.  After consuming,
        the sequential read-ahead cursor advances to keep the pipeline full.
        """
        idx = self._path_to_idx[path]
        # If dask requests a file we haven't queued yet, submit it now.
        with self._submit_lock:
            self._ensure_submitted(idx)

        self._ready[path].wait()
        with self._lock:
            data = self._cache.pop(path)
        # Advance sequential read-ahead to replace the consumed file.
        self._advance_sequential(count=1)
        return data

    def shutdown(self) -> None:
        """Release ref to global pool and free cached data."""
        self._cache.clear()
        _release_global_io_pool()
        self._pool = None


def _store_dask_array(source: da.Array, target: zarr.Array, threads: int) -> None:
    """Write chunks in parallel without serializing the entire store call."""
    chunk_bytes = np.prod(source.chunksize) * source.dtype.itemsize
    n_chunks = source.npartitions
    logger.info(
        "da.store: %d chunks, chunk_shape=%s, chunk_size=%.1f MB, threads=%d, dtype=%s, total=%.1f GB",
        n_chunks,
        source.chunksize,
        chunk_bytes / (1024 * 1024),
        threads,
        source.dtype,
        source.nbytes / (1024**3),
    )
    t0 = time.perf_counter()
    with dask.config.set(
        {
            "scheduler": "threads",
            "num_workers": int(max(1, threads)),
            "optimization.fuse.active": True,
        }
    ):
        da.store(source, target, lock=False, compute=True)
    elapsed = time.perf_counter() - t0
    total_gb = source.nbytes / (1024**3)
    logger.info(
        "da.store complete: %.1f GB in %.1f s = %.1f MB/s",
        total_gb,
        elapsed,
        (total_gb * 1024) / max(0.001, elapsed),
    )


def _mmap_store_direct(
    organized: dict[tuple[int, int], str],
    zarr_array: zarr.Array,
    shape_5d: tuple[int, int, int, int, int],
    dtype: np.dtype,
    threads: int,
    prefetch_cache: _PrefetchCache | None = None,  # unused, kept for API compat
) -> None:
    """Write volumes directly to zarr via mmap, bypassing dask entirely.

    When compression is disabled (clevel=0), zarr chunks are raw binary files
    whose on-disk layout matches the in-memory numpy layout.  Each worker
    thread reads one TIF and immediately writes it via mmap, so reads and
    writes overlap continuously across threads — no phase separation, no
    bursty I/O.

    Falls back to ``zarr_array[t, c] = volume`` if mmap setup fails.
    """
    import mmap as mmap_mod

    import tifffile

    n_t, n_c, z_size, y_size, x_size = shape_5d
    total_files = len(organized)
    total_bytes = 0
    t0 = time.perf_counter()

    # Pre-compute store path and chunk shape once (shared across threads).
    chunk_shape = zarr_array.chunks
    is_single_zyx_chunk = chunk_shape[2] >= z_size and chunk_shape[3] >= y_size and chunk_shape[4] >= x_size
    expected_bytes = int(np.prod(chunk_shape)) * dtype.itemsize

    store_path: Path | None = None
    if is_single_zyx_chunk:
        store_path = _resolve_store_path(zarr_array)

    v3_fmt = _is_zarr_v3(zarr_array)

    logger.info(
        "mmap_store_direct: %d files, shape=%s, dtype=%s, threads=%d, chunk=%s (%.1f MB), mmap=%s, zarr_v3=%s",
        total_files,
        shape_5d,
        dtype,
        threads,
        chunk_shape,
        expected_bytes / (1024 * 1024),
        "yes" if store_path else "no (fallback to setitem)",
        v3_fmt,
    )

    def _read_write_one(item: tuple[tuple[int, int], str]) -> int:
        """Read one TIF then immediately write it — no cache separation."""
        (chan_idx, time_idx), file_path = item

        # ---- READ: inline per-thread, no prefetch cache ----
        rt0 = time.perf_counter()
        vol = tifffile.imread(file_path)
        vol = _normalize_tiff_volume(vol)
        if vol.dtype != dtype:
            vol = vol.astype(dtype)
        read_ms = (time.perf_counter() - rt0) * 1000

        # ---- WRITE: mmap or fallback ----
        wt0 = time.perf_counter()
        wrote_via_mmap = False
        if store_path is not None:
            chunk_file = _chunk_key_path(store_path, (time_idx, chan_idx, 0, 0, 0), v3_fmt)
            chunk_file.parent.mkdir(parents=True, exist_ok=True)

            try:
                with open(chunk_file, "wb") as f:
                    f.truncate(expected_bytes)

                with open(chunk_file, "r+b") as f:
                    mm = mmap_mod.mmap(f.fileno(), expected_bytes)
                    try:
                        vol_bytes = vol.tobytes()
                        mm[: len(vol_bytes)] = vol_bytes
                    finally:
                        mm.close()
                wrote_via_mmap = True
            except Exception as exc:
                logger.debug("mmap write failed for t=%d c=%d: %s", time_idx, chan_idx, exc)

        if not wrote_via_mmap:
            zarr_array[time_idx, chan_idx] = vol

        write_ms = (time.perf_counter() - wt0) * 1000

        nbytes = vol.nbytes
        mb = nbytes / (1024 * 1024)
        logger.debug(
            "rw: %s t=%d c=%d %.0f MB  read=%.0fms  write=%.0fms",
            Path(file_path).name,
            time_idx,
            chan_idx,
            mb,
            read_ms,
            write_ms,
        )
        del vol
        return nbytes

    # Process all (channel, time) pairs in a thread pool.
    # Each thread reads + writes independently — reads and writes from
    # different threads overlap on the NVMe, giving sustained throughput
    # instead of bursty read-then-write phases.
    items = list(organized.items())

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        futures = {pool.submit(_read_write_one, item): item for item in items}
        for _idx, future in enumerate(as_completed(futures), 1):
            try:
                nbytes = future.result()
                total_bytes += nbytes
            except Exception as exc:
                key = futures[future][0]
                logger.error("mmap_store_direct: failed t=%d c=%d: %s", key[1], key[0], exc)
                raise

    elapsed = time.perf_counter() - t0
    total_gb = total_bytes / (1024**3)
    logger.info(
        "mmap_store_direct complete: %.1f GB in %.1f s = %.1f MB/s",
        total_gb,
        elapsed,
        (total_gb * 1024) / max(0.001, elapsed),
    )


def _is_zarr_v3(zarr_array: zarr.Array) -> bool:
    """Check if a zarr array uses v3 storage format."""
    try:
        return zarr_array.metadata.zarr_format >= 3
    except AttributeError:
        return False


_SECTOR = 4096
_WRITE_BLOCK = 256 << 20  # bytes per WriteFile call; a multiple of the sector size

if sys.platform == "win32":  # pragma: no cover - exercised by the Windows CI job
    import ctypes
    import ctypes.wintypes as _wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = _wt.HANDLE
    _k32.CreateFileW.argtypes = [_wt.LPCWSTR, _wt.DWORD, _wt.DWORD, ctypes.c_void_p, _wt.DWORD, _wt.DWORD, _wt.HANDLE]
    _k32.WriteFile.argtypes = [_wt.HANDLE, ctypes.c_void_p, _wt.DWORD, ctypes.POINTER(_wt.DWORD), ctypes.c_void_p]
    _k32.ReadFile.argtypes = [_wt.HANDLE, ctypes.c_void_p, _wt.DWORD, ctypes.POINTER(_wt.DWORD), ctypes.c_void_p]
    _k32.SetFilePointerEx.argtypes = [_wt.HANDLE, ctypes.c_longlong, ctypes.c_void_p, _wt.DWORD]
    _k32.CloseHandle.argtypes = [_wt.HANDLE]
    _GENERIC_WRITE, _CREATE_ALWAYS = 0x40000000, 2
    _GENERIC_READ, _OPEN_EXISTING, _SHARE_READ = 0x80000000, 3, 1
    _NO_BUFFERING, _WRITE_THROUGH, _SEQUENTIAL = 0x20000000, 0x80000000, 0x08000000
    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    # Bytes per ReadFile call. Each call releases and re-takes the GIL, and next to
    # threads parsing IFDs and compacting strips that wait dominated: 1 MiB blocks
    # ran the 8-reader pipeline at 4.0 GB/s, 16 MiB at 7.8, 64 MiB at 8.1.
    _READ_BLOCK = 64 << 20

    def _read_span_unbuffered(path: str, start: int, buf: np.ndarray) -> int:  # pragma: no cover - Windows only
        """Read ``len(buf)`` bytes from file offset ``start`` into ``buf``, bypassing the cache.

        ``start``, ``len(buf)`` and the buffer address must all be sector
        multiples. Returns the byte count, short only at end of file.
        """
        handle = _k32.CreateFileW(
            path, _GENERIC_READ, _SHARE_READ, None, _OPEN_EXISTING, _NO_BUFFERING | _SEQUENTIAL, None
        )
        if not handle or handle == _INVALID_HANDLE:
            raise OSError(ctypes.get_last_error(), f"CreateFileW({path}) failed")
        try:
            if start and not _k32.SetFilePointerEx(handle, start, None, 0):
                raise OSError(ctypes.get_last_error(), f"SetFilePointerEx({path}, {start}) failed")
            done = _wt.DWORD()
            base = buf.ctypes.data
            size = int(buf.size)
            pos = 0
            while pos < size:
                want = min(_READ_BLOCK, size - pos)
                if not _k32.ReadFile(handle, base + pos, want, ctypes.byref(done), None):
                    raise OSError(ctypes.get_last_error(), f"ReadFile({path}) failed at {start + pos}")
                pos += done.value
                if done.value < want:
                    break  # end of file: the span is rounded up to a sector, the file is not
            return pos
        finally:
            _k32.CloseHandle(handle)

    def _write_chunk_file_unbuffered(path: Path, payload: Any) -> None:  # pragma: no cover - Windows only
        view = np.frombuffer(payload, dtype=np.uint8)
        n = int(view.size)
        if view.ctypes.data % _SECTOR:
            aligned = np.empty(n + _SECTOR, dtype=np.uint8)
            offset = (-aligned.ctypes.data) % _SECTOR
            aligned = aligned[offset : offset + n]
            aligned[:] = view
            view = aligned
        handle = _k32.CreateFileW(
            str(path), _GENERIC_WRITE, 0, None, _CREATE_ALWAYS, _NO_BUFFERING | _WRITE_THROUGH | _SEQUENTIAL, None
        )
        if not handle or handle == _INVALID_HANDLE:
            raise OSError(ctypes.get_last_error(), f"CreateFileW({path}) failed")
        try:
            done = _wt.DWORD()
            base = view.ctypes.data
            whole = n - n % _SECTOR
            pos = 0
            while pos < whole:
                size = min(_WRITE_BLOCK, whole - pos)
                if not _k32.WriteFile(handle, base + pos, size, ctypes.byref(done), None) or done.value != size:
                    raise OSError(ctypes.get_last_error(), f"WriteFile({path}) wrote {done.value} of {size}")
                pos += size
            if whole < n:
                tail = np.zeros(2 * _SECTOR, dtype=np.uint8)
                toff = (-tail.ctypes.data) % _SECTOR
                tail[toff : toff + (n - whole)] = view[whole:]
                if (
                    not _k32.WriteFile(handle, tail.ctypes.data + toff, _SECTOR, ctypes.byref(done), None)
                    or done.value != _SECTOR
                ):
                    raise OSError(ctypes.get_last_error(), f"WriteFile({path}) tail failed")
        finally:
            _k32.CloseHandle(handle)
        if whole < n:
            # A NO_BUFFERING handle cannot have its pointer at an unaligned offset
            # (SetFilePointerEx -> ERROR_INVALID_PARAMETER), so the padded sector
            # is trimmed through an ordinary handle once ours is closed.
            os.truncate(path, n)

else:

    def _write_chunk_file_unbuffered(path: Path, payload: Any) -> None:
        raise OSError("unbuffered chunk writes are only implemented on Windows")

    def _read_span_unbuffered(path: str, start: int, buf: np.ndarray) -> int:
        raise OSError("unbuffered reads are only implemented on Windows")


def _write_chunk_file(path: Path, payload: Any) -> None:
    """Write one chunk file, bypassing the OS write cache where that matters.

    On Windows the cached path is the converter's ceiling, not the disk. On a
    4x NVMe HighPoint array (F:), 8 writers through ``write_bytes`` measured
    1.72 GB/s overall and fell to **0.7 GB/s** once the cache manager began
    throttling dirty pages -- with the physical disk at queue depth 0.5, i.e.
    idle -- while the same 48 GiB written with ``FILE_FLAG_NO_BUFFERING |
    FILE_FLAG_WRITE_THROUGH`` ran at **25.7 GB/s** (queue 3.5), the array's
    rated speed. A 19.5 GB conversion that took 34.5 s was 32 s of write.

    Unbuffered I/O needs the buffer address, each write size and the file
    position sector-aligned; payloads come from the codec's 4 KiB-aligned
    staging buffers, an unaligned payload is copied once, the tail is written
    from a padded sector, and the file is then truncated to its exact length.
    Any failure falls back to the cached write so the chunk is never lost.
    """
    if sys.platform != "win32":
        path.write_bytes(payload)
        return
    try:
        _write_chunk_file_unbuffered(path, payload)
    except OSError as exc:  # pragma: no cover - exercised by the Windows CI job
        # WARNING, not DEBUG: a silent fallback here doubles the I/O of every
        # chunk (the unbuffered write has already happened) and hid a bug that
        # made the "faster" writer slower than the cached one.
        logger.warning("unbuffered write of %s failed (%s); writing through the cache", path, exc)
        path.write_bytes(payload)


def _chunk_key_path(store_path: Path, chunk_coords: tuple[int, ...], is_v3: bool) -> Path:
    """Build the filesystem path for a chunk file.

    Zarr v2 uses ``t/c/0/0/0``; v3 default key encoding adds a ``c/`` prefix.
    """
    parts = [str(i) for i in chunk_coords]
    if is_v3:
        return store_path / "c" / Path(*parts) if parts else store_path / "c"
    return store_path / Path(*parts) if parts else store_path


def _resolve_store_path(zarr_array: zarr.Array) -> Path | None:
    """Extract the filesystem path from a zarr array's store.

    Handles zarr-python 3.x ``file://`` URI prefixes on Windows.
    Returns ``None`` if the path cannot be resolved.
    """
    try:
        raw = zarr_array.store.path
    except AttributeError:
        try:
            raw = str(zarr_array.store)
        except Exception:
            return None

    if raw is None:
        return None
    raw = str(raw)
    if raw.startswith("file://"):
        raw = raw[len("file://") :]
    elif raw.startswith("file:\\\\"):
        raw = raw[len("file:\\\\") :]
    elif raw.startswith("file:"):
        raw = raw[len("file:") :]
    return Path(raw) / zarr_array.path


# Codecs whose encoded output is a bare zstd frame, so a hand-written chunk file
# is byte-identical to what zarr's own pipeline would have produced. Blosc is
# deliberately absent: it wraps the zstd payload in its own 16-byte header.
_BARE_ZSTD_CODECS = frozenset({"MultiThreadZstdCodec", "NvcompZstdCompat", "Zstd", "ZstdCodec"})


def _writes_bare_zstd_frames(zarr_array) -> bool:
    """True when this array's compressor encodes to a bare zstd frame.

    The CPU direct-write path bypasses zarr's codec pipeline, so it may only run
    when it can reproduce that pipeline's bytes exactly. Unknown codecs answer
    False: encoding through zarr is merely slower, while guessing wrong writes a
    store that reports success and fails on every later read.
    """
    codecs = []
    try:
        compressor = zarr_array.metadata.compressor
    except AttributeError:
        compressor = None
    if compressor is not None:
        codecs.append(compressor)
    try:
        codecs.extend(zarr_array.metadata.codecs)
    except AttributeError:
        pass

    named = [type(codec).__name__ for codec in codecs]
    # BytesCodec only fixes endianness and emits the buffer unchanged on a
    # little-endian host, so it does not affect byte compatibility here.
    compressors = [name for name in named if name not in ("BytesCodec", "TransposeCodec")]
    if not compressors:
        # No compressor at all: raw bytes, which the direct path does not write.
        return False
    return all(name in _BARE_ZSTD_CODECS for name in compressors)


def _partition_round_robin(organized: dict[tuple[int, int], str], n: int) -> list[dict[tuple[int, int], str]]:
    """Deal ``organized`` out to *n* workers in sorted key order."""
    parts: list[dict[tuple[int, int], str]] = [{} for _ in range(n)]
    for i, key in enumerate(sorted(organized)):
        parts[i % n][key] = organized[key]
    return parts


def _store_root(zarr_array: zarr.Array) -> str | None:
    """Filesystem root of the array's store, so a subprocess can reopen it."""
    root = getattr(zarr_array.store, "root", None)
    return None if root is None else str(root)


# The worker inserts the PARENT's package root first on sys.path, so it runs
# the same omezarr_converter.py the parent is running -- not whichever bfs2 the
# interpreter would otherwise find. With a checkout imported over an installed
# release (the copy-into-venv workflow, or a dev sys.path), the child found the
# release's module and died on ImportError.
_WORKER_BOOTSTRAP = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from bfs2.postprocessing.omezarr_converter import _gpu_partition_worker_main as m; m()"
)
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[2])


def _direct_store_compressed_per_device(
    *,
    organized: dict[tuple[int, int], str],
    zarr_array: zarr.Array,
    shape_5d: tuple[int, int, int, int, int],
    dtype: np.dtype,
    threads: int,
    gpu_concurrency: int,
    device_ids: list[int],
    batch_size: int,
) -> None:
    """Run :func:`_direct_store_compressed` once per device, each in its own process.

    Workers are launched with ``sys.executable -c`` rather than
    :mod:`multiprocessing`: spawn would re-import the parent's ``__main__``,
    which under Streamlit is the app script. Each worker's stderr goes to a
    file, not a pipe -- a chatty worker would otherwise fill the pipe and
    block while the parent sits in ``wait()`` on a sibling.
    """
    store_root = _store_root(zarr_array)
    parts = _partition_round_robin(organized, len(device_ids))
    t0 = time.perf_counter()
    launched: list[tuple[int, subprocess.Popen, Any]] = []
    # If a later launch fails (Popen, or a BrokenPipeError from a worker that
    # died before reading its payload), the workers already running would be
    # orphaned -- still writing chunk files into a store the caller may be
    # about to remove -- and their log files would leak. Reap them first.
    try:
        for device_id, part in zip(device_ids, parts, strict=True):
            if not part:
                continue
            payload = json.dumps(
                {
                    "store_root": store_root,
                    "array_path": zarr_array.path,
                    "items": [[chan, tp, path] for (chan, tp), path in part.items()],
                    "shape_5d": list(shape_5d),
                    "dtype": np.dtype(dtype).str,
                    "threads": threads,
                    "gpu_concurrency": gpu_concurrency,
                    "device_id": device_id,
                    "batch_size": batch_size,
                }
            )
            log_file = tempfile.NamedTemporaryFile(
                "w+", prefix=f"bfs2-nvcomp-gpu{device_id}-", suffix=".log", delete=False
            )
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-c", _WORKER_BOOTSTRAP, _PACKAGE_ROOT],
                    stdin=subprocess.PIPE,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            except BaseException:
                log_file.close()
                os.unlink(log_file.name)
                raise
            # Registered before the payload write: a worker that dies before reading
            # it raises BrokenPipeError here, and must still be reaped below.
            launched.append((device_id, proc, log_file))
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.close()
            logger.info("nvCOMP worker for GPU %d: %d volume(s), pid %d", device_id, len(part), proc.pid)
    except BaseException:
        for _device_id, proc, log_file in launched:
            proc.kill()
            proc.wait()
            log_file.close()
            os.unlink(log_file.name)
        raise

    failures: list[str] = []
    for device_id, proc, log_file in launched:
        proc.wait()
        log_file.seek(0)
        lines = log_file.read().splitlines()
        log_file.close()
        os.unlink(log_file.name)
        for line in lines:
            logger.info("[gpu%d] %s", device_id, line)
        if proc.returncode != 0:
            tail = " | ".join(lines[-5:]) if lines else "(no output)"
            failures.append(f"GPU {device_id} worker (pid {proc.pid}) exited {proc.returncode}: {tail}")

    logger.info(
        "direct_store_compressed (per-device processes): %d files across %d GPUs in %.1fs",
        len(organized),
        len(launched),
        time.perf_counter() - t0,
    )
    if failures:
        # A failed partition leaves its chunks unwritten, and an unwritten
        # chunk reads back as zeros -- the same silent hole the single-process
        # pipeline raises for.
        raise RuntimeError(
            "OME-Zarr conversion failed: "
            + "; ".join(failures)
            + ". Their chunks would read back as zeros. Rerun with a single device (nvcomp_devices=0) "
            "to convert in-process, or with compression_backend='blosc' to convert on the CPU."
        )


def _gpu_partition_worker_main() -> None:
    """Subprocess entry: run the single-device pipeline on one partition of files."""
    args = json.load(sys.stdin)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s %(message)s")
    array = zarr.open_array(store=args["store_root"], path=args["array_path"], mode="r+")
    organized = {(int(chan), int(tp)): path for chan, tp, path in args["items"]}
    _direct_store_compressed(
        organized=organized,
        zarr_array=array,
        shape_5d=tuple(args["shape_5d"]),
        dtype=np.dtype(args["dtype"]),
        threads=int(args["threads"]),
        gpu_concurrency=int(args["gpu_concurrency"]),
        nvcomp_device_ids=[int(args["device_id"])],
        batch_size=int(args["batch_size"]),
    )


_ZSTD_FRAME_MAGIC = b"\x28\xb5\x2f\xfd"


class _ZstdStrips:
    """A TIFF's zstd-compressed strips, packed in page and row order, plus what they decode to.

    ``payload`` is one sector-aligned buffer holding every strip back to back
    -- exactly the bytes of a zstd-coded chunk -- and ``sizes`` says where each
    frame ends, which is what a batch decoder needs.
    """

    __slots__ = ("payload", "sizes", "shape", "dtype")

    def __init__(self, payload: np.ndarray, sizes: list[int], shape: tuple[int, int, int], dtype: np.dtype) -> None:
        self.payload = payload
        self.sizes = sizes
        self.shape = shape
        self.dtype = dtype

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize


class _Precompressed:
    """A chunk payload that needs no compression: the source's zstd frames, verbatim."""

    __slots__ = ("payload", "nbytes")

    def __init__(self, payload: np.ndarray, nbytes: int) -> None:
        self.payload = payload
        self.nbytes = nbytes


class _MemFile(io.RawIOBase):
    """A seekable read-only file over an in-memory buffer, for tifffile to parse from."""

    def __init__(self, view: memoryview, name: str) -> None:
        self.view = view
        self.name = name
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self.pos, len(self.view))[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b: Any) -> int:
        n = max(0, min(len(b), len(self.view) - self.pos))
        b[:n] = self.view[self.pos : self.pos + n]
        self.pos += n
        return n


def _tiff_zstd_strips(path: str) -> _ZstdStrips | None:
    """Return the zstd strips of *path* if they can stand in for the decoded volume.

    tifffile compresses each strip as an independent zstd frame, and a
    concatenation of zstd frames is exactly what a zstd-coded zarr chunk is
    (numcodecs reads across frames). When the pages are one plane each, in Z
    order, untiled, unpredicted and single-sample, the strips concatenated in
    file order ARE the C-ordered (Z, Y, X) volume, compressed. Anything else
    returns None and the caller decodes normally.

    The first page is checked from disk (one IFD), then the whole file is read
    once into a sector-aligned buffer -- unbuffered on Windows -- and every
    IFD is parsed from that buffer: walking 996 IFDs through the cache on a
    cold file cost 0.27 s per file against 0.02 s from memory, more than the
    data itself took to read. The strips are then shifted left over the IFD
    gaps in place, so the buffer's head is the finished chunk with no copy.
    """
    try:
        return _tiff_zstd_strips_unguarded(path)
    except Exception as exc:  # noqa: BLE001 - malformed metadata: the normal decode reports it
        logger.debug("pass-through declined for %s: %s", path, exc)
        return None


def _tiff_zstd_strips_unguarded(path: str) -> _ZstdStrips | None:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        if tif.byteorder != "<" or _zstd_layout(tif.pages[0]) is None:
            return None
    size = os.path.getsize(path)
    buf = _staging_buffer(None, -(-size // _SECTOR) * _SECTOR)
    if _read_file(path, buf) < size:
        return None  # truncated while we looked: let the normal decode report it
    with tifffile.TiffFile(io.BufferedReader(_MemFile(memoryview(buf)[:size], path))) as tif:
        pages = list(tif.series[0].pages)
        if not pages:
            return None
        layout = _zstd_layout(pages[0])
        if layout is None:
            return None
        plane_shape, dtype = layout
        rows_per_strip = int(getattr(pages[0], "keyframe", pages[0]).rowsperstrip)
        strips_per_page = -(-plane_shape[0] // rows_per_strip)
        sizes: list[int] = []
        runs: list[tuple[int, int]] = []
        for page in pages:
            if page is None or _zstd_layout(page) != layout or len(page.dataoffsets) != strips_per_page:
                return None
            # Collect the strips as contiguous file runs: tifffile writes a
            # page's strips back to back with only the next IFD between pages.
            for offset, count in zip(page.dataoffsets, page.databytecounts, strict=True):
                offset, count = int(offset), int(count)
                if runs and offset < runs[-1][0] + runs[-1][1]:
                    # Strips stored out of file order. _compact_runs shifts each
                    # run left over the ones before it, so a strip that sits
                    # before the previous one would be overwritten before it is
                    # read; the normal decode path handles such layouts.
                    return None
                sizes.append(count)
                if runs and runs[-1][0] + runs[-1][1] == offset:
                    runs[-1] = (runs[-1][0], runs[-1][1] + count)
                else:
                    runs.append((offset, count))
    total = sum(sizes)
    if total == 0 or runs[-1][0] + runs[-1][1] > size:
        return None
    _compact_runs(buf, runs, 0)
    payload = buf[:total]
    if not payload[:4].tobytes().startswith(_ZSTD_FRAME_MAGIC):
        return None
    # Every frame must decode to exactly the rows its slot holds. The TIFF
    # metadata says how many rows a strip covers; the zstd frame header says
    # how many bytes it decodes to. A file where the two disagree would pass
    # every metadata check and decode to a shifted volume.
    starts = np.cumsum([0, *sizes[:-1]])
    rows = np.full(strips_per_page, rows_per_strip, dtype=np.int64)
    rows[-1] = plane_shape[0] - rows_per_strip * (strips_per_page - 1)
    expected = np.tile(rows * (plane_shape[1] * dtype.itemsize), len(pages))
    if not np.array_equal(_zstd_frame_content_sizes(payload, starts), expected):
        return None
    return _ZstdStrips(payload, sizes, (len(pages), plane_shape[0], plane_shape[1]), dtype)


def _zstd_frame_content_sizes(payload: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """The decoded size each zstd frame at *starts* declares in its header, -1 when it does not.

    Vectorised over the frames: a 996-page stack has ~7,000 of them and a
    per-frame Python call would cost more than the compaction. Layout (RFC
    8878): magic, a descriptor byte whose bits 7-6 give the content-size
    field width (0/2/4/8 bytes, the 0 case being 1 byte when bit 5 marks a
    single segment, else absent), then a window byte unless single-segment,
    then 0/1/2/4 bytes of dictionary id per bits 1-0, then the content size,
    little-endian, plus 256 in the 2-byte form.
    """
    starts = np.asarray(starts, dtype=np.int64)
    if starts.size == 0:
        return np.empty(0, dtype=np.int64)
    limit = int(payload.size)
    at = np.minimum(starts + 4, limit - 1)
    desc = payload[at].astype(np.int64)
    fcs_flag = desc >> 6
    single = (desc >> 5) & 1
    did = np.array([0, 1, 2, 4], dtype=np.int64)[desc & 3]
    width = np.array([0, 2, 4, 8], dtype=np.int64)[fcs_flag]
    width = np.where((fcs_flag == 0) & (single == 1), 1, width)
    pos = starts + 5 + (1 - single) + did
    idx = np.minimum(pos[:, None] + np.arange(8, dtype=np.int64)[None, :], limit - 1)
    raw = payload[idx].astype(np.int64)
    keep = np.arange(8, dtype=np.int64)[None, :] < width[:, None]
    value = (raw * keep * (np.int64(1) << (8 * np.arange(8, dtype=np.int64)))[None, :]).sum(axis=1)
    value = np.where(fcs_flag == 1, value + 256, value)
    magic_ok = np.all(
        payload[np.minimum(starts[:, None] + np.arange(4)[None, :], limit - 1)]
        == np.frombuffer(_ZSTD_FRAME_MAGIC, np.uint8)[None, :],
        axis=1,
    )
    return np.where((width == 0) | ~magic_ok, -1, value)


def _zstd_layout(page: Any) -> tuple[tuple[int, int], np.dtype] | None:
    """The (plane shape, dtype) of a page whose strips are plain zstd frames of rows, else None.

    After the first page tifffile yields TiffFrame objects: they carry their
    own strip offsets/sizes but borrow the layout from their keyframe.
    """
    import tifffile

    try:
        zstd_code = tifffile.COMPRESSION.ZSTD
    except AttributeError:  # pragma: no cover - older tifffile spelling
        zstd_code = 50000
    layout = getattr(page, "keyframe", page)
    if (
        layout.ndim != 2
        or layout.compression != zstd_code
        or int(layout.predictor) != 1
        or layout.is_tiled
        or layout.samplesperpixel != 1
        or len(page.dataoffsets) != len(page.databytecounts)
    ):
        return None
    return (int(layout.shape[0]), int(layout.shape[1])), np.dtype(layout.dtype)


_unbuffered_read_warned = False


def _read_file(path: str, buf: np.ndarray) -> int:
    """Read the whole file at *path* into the front of *buf*; returns the byte count.

    On Windows the read bypasses the cache: cold buffered reads of these
    files measured 2.4 GB/s from eight threads with the disk mostly idle (the
    cache manager's read-ahead is the ceiling) against 8.5 GB/s unbuffered,
    10.5 GB/s while four writers were streaming to the same array. If the
    unbuffered open fails (network share, odd sector size) the file is read
    through the cache instead, and the log says so once. Elsewhere the page
    cache reads ahead well enough on its own.
    """
    global _unbuffered_read_warned
    if sys.platform == "win32":
        try:
            return _read_span_unbuffered(path, 0, buf)
        except OSError as exc:
            if not _unbuffered_read_warned:
                _unbuffered_read_warned = True
                logger.warning(
                    "Unbuffered read of %s failed (%s); reading sources through the cache instead, "
                    "which is several times slower on a local NVMe array.",
                    path,
                    exc,
                )
    view = memoryview(buf)
    pos = 0
    with open(path, "rb", buffering=0) as raw:
        while pos < len(view):
            got = raw.readinto(view[pos:])
            if not got:
                break
            pos += got
    return pos


def _compact_runs(buf: np.ndarray, runs: list[tuple[int, int]], span_start: int) -> int:
    """Shift each run left over the gaps so ``buf[:total]`` is the runs concatenated.

    numpy's overlapping slice assignment does this at 43 ms per 1.22 GB
    (``ctypes.memmove`` measured 176 ms).
    """
    pos = 0
    for offset, count in runs:
        src = offset - span_start
        if src != pos:
            buf[pos : pos + count] = buf[src : src + count]
        pos += count
    return pos


def _decode_strips(strips: _ZstdStrips, target_dtype: np.dtype, device_id: int) -> Any:
    """Decode packed strips to *target_dtype*, on the device when it can, on the CPU otherwise.

    The device path needs cupy and a healthy nvCOMP; without them the strips
    still decode through numcodecs (which reads across frames), so a missing
    GPU costs speed, never the conversion.
    """
    device_failed = False
    try:
        return decode_zstd_strips_on_gpu(
            strips.payload, strips.sizes, strips.shape, strips.dtype, target_dtype, device_id
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Device decode failed (device=%d, %d strips, %.0f MB): %s — decoding on the CPU.",
            device_id,
            len(strips.sizes),
            strips.payload.nbytes / (1024 * 1024),
            exc,
        )
        device_failed = True
    # Outside the except block: its traceback would pin any device buffers the
    # failed attempt allocated for the whole CPU decode.
    assert device_failed
    raw = numcodecs.Zstd().decode(strips.payload)
    return np.frombuffer(raw, strips.dtype).reshape(strips.shape).astype(target_dtype, copy=False)


def _precompressed_payload(strips: _ZstdStrips) -> _Precompressed:
    """The packed strips are already a complete, sector-aligned chunk file."""
    return _Precompressed(strips.payload, strips.nbytes)


def _direct_store_compressed(
    organized: dict[tuple[int, int], str],
    zarr_array: zarr.Array,
    shape_5d: tuple[int, int, int, int, int],
    dtype: np.dtype,
    threads: int,
    gpu_concurrency: int = 4,
    nvcomp_device_ids: list[int] | None = None,
    batch_size: int = 0,
) -> None:
    """Streaming read → batch-compress → write pipeline.

    Three concurrent stages connected by bounded queues:

    1. **Reader threads** — ``threads`` workers read TIFs in parallel,
       pushing to a bounded queue that applies backpressure when
       ``read_ahead`` volumes are in flight (prevents OOM).
    2. **GPU compressors** — one worker per device, each collecting
       ``batch_size`` volumes from the read queue and compressing them in
       a single nvcomp batch call.
    3. **Writer threads** — ``threads`` workers write compressed chunk
       files directly to disk, bypassing zarr's codec pipeline.

    All three stages overlap: readers fill the queue while the GPU
    compresses the previous batch and writers flush the batch before that.

    Falls back to per-thread CPU zstd when nvcomp is unavailable.
    Falls back to ``zarr_array[t, c] = vol`` if direct write path fails.
    """
    import queue as _queue

    import tifffile

    n_t, n_c, z_size, y_size, x_size = shape_5d
    total_files = len(organized)
    t0 = time.perf_counter()

    # Resolve device list and batch size
    device_ids = nvcomp_device_ids or [0]
    n_gpus = len(device_ids)
    use_nvcomp = HAVE_NVCOMP and n_gpus > 0
    if batch_size <= 0:
        batch_size = 4

    # Page-locking the compressor's staging buffer costs ~2.4 s per GiB and has
    # to happen twice before the pool settles, so it only pays for itself on a
    # run long enough to amortise it -- see NVCOMP_PINNED_MIN_BATCHES. Short
    # conversions were measurably slower with it on (16.6 s against 14.8 s over
    # four batches).

    # Resolve store path for direct chunk file writes
    store_path = _resolve_store_path(zarr_array)
    v3_fmt = _is_zarr_v3(zarr_array)

    # Get compressor config from the zarr array for CPU fallback
    clevel = 1
    try:
        comp = zarr_array.metadata.compressor
        if hasattr(comp, "level"):
            clevel = comp.level
    except Exception:
        pass
    if v3_fmt and clevel == 1:
        try:
            for codec in zarr_array.metadata.codecs:
                if hasattr(codec, "level"):
                    clevel = codec.level
                    break
        except Exception:
            pass

    # The CPU path writes chunk files by hand, which bypasses zarr's codec
    # pipeline entirely. That is only sound when the bytes it produces -- a bare
    # zstd frame -- are byte-for-byte what the declared codec would have
    # produced. When `zstandard` is missing the array is created with
    # Blosc(zstd, BITSHUFFLE) instead, whose framing is completely different, so
    # hand-written chunks were unreadable: the store wrote "successfully" and
    # every read failed later with "error during blosc decompression: -1".
    # Anything not known to be a bare zstd frame goes through zarr instead.
    direct_chunk_writes = _writes_bare_zstd_frames(zarr_array)
    if not direct_chunk_writes:
        logger.info(
            "direct_store_compressed (cpu): array codec is not a bare zstd frame; "
            "encoding through zarr so chunks stay readable"
        )

    # Pass-through: a zstd-coded chunk covering the whole volume is, byte for
    # byte, the concatenation of the source TIFF's zstd strips when the TIFF
    # has one plane per page (see _tiff_zstd_strips). Then nothing needs to be
    # decoded or compressed: the reader copies strips and the writer writes
    # them. Measured on the real lattice stacks the decode (7.7 s / 16 stacks)
    # and the GPU compress (11.6 s) were the whole cost once the writer was
    # fixed; the strips are also what the GPU can decode when the dtype has to
    # change (a mask downcast), which keeps the uncompressed volume off PCIe.
    zstd_passthrough = store_path is not None and direct_chunk_writes
    gpu_decode = zstd_passthrough and use_nvcomp
    volume_shape = (z_size, y_size, x_size)

    # Writer thread count: enough to keep NVMe busy during write phase
    n_writers = max(4, threads // 2)

    logger.info(
        "direct_store_compressed: %d files, shape=%s, dtype=%s, "
        "readers=%d, writers=%d, %d GPUs, batch_size=%d, "
        "chunk=%s, direct_write=%s, backend=%s, streaming=True",
        total_files,
        shape_5d,
        dtype,
        threads,
        n_writers,
        n_gpus,
        batch_size,
        zarr_array.chunks,
        "yes" if store_path else "no",
        "nvcomp" if use_nvcomp else "cpu_zstd",
    )

    items = list(organized.items())

    # ---- CPU-only path: inline read-compress-write per thread ----
    if not use_nvcomp:
        total_bytes = 0

        def _cpu_read_compress_write(idx_item: tuple[int, tuple[tuple[int, int], str]]) -> int:
            _idx, ((chan_idx, time_idx), file_path) = idx_item
            strips = _tiff_zstd_strips(file_path) if zstd_passthrough else None
            if strips is not None and strips.shape == volume_shape and strips.dtype == dtype:
                pre = _precompressed_payload(strips)
                chunk_file = _chunk_key_path(store_path, (time_idx, chan_idx, 0, 0, 0), v3_fmt)
                chunk_file.parent.mkdir(parents=True, exist_ok=True)
                _write_chunk_file(chunk_file, memoryview(pre.payload))
                return pre.nbytes
            vol = tifffile.imread(file_path)
            vol = _normalize_tiff_volume(vol)
            if vol.dtype != dtype:
                vol = vol.astype(dtype)
            nbytes = vol.nbytes

            # Writing a chunk file by hand bypasses zarr's codec pipeline, so
            # these bytes must be exactly what that pipeline would have produced.
            # `direct_chunk_writes` is only true when the array's declared codec
            # is a bare zstd frame; otherwise fall through to the array
            # assignment below and let zarr encode it.
            wrote = False
            if store_path is not None and direct_chunk_writes:
                raw = np.ascontiguousarray(vol).tobytes()
                del vol
                if HAVE_ZSTANDARD:
                    import zstandard as _zstd_mod

                    compressed = _zstd_mod.ZstdCompressor(level=clevel).compress(raw)
                else:
                    compressed = numcodecs.Zstd(level=clevel).encode(raw)
                del raw

                chunk_file = _chunk_key_path(store_path, (time_idx, chan_idx, 0, 0, 0), v3_fmt)
                chunk_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    _write_chunk_file(chunk_file, compressed)
                    wrote = True
                except Exception:
                    logger.warning(
                        "direct chunk write failed for t=%d c=%d, re-encoding through zarr",
                        time_idx,
                        chan_idx,
                        exc_info=True,
                    )
            else:
                del vol

            if not wrote:
                vol_reload = tifffile.imread(file_path)
                vol_reload = _normalize_tiff_volume(vol_reload)
                if vol_reload.dtype != dtype:
                    vol_reload = vol_reload.astype(dtype)
                zarr_array[time_idx, chan_idx] = vol_reload
                del vol_reload

            return nbytes

        with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
            for nbytes in pool.map(_cpu_read_compress_write, enumerate(items)):
                total_bytes += nbytes

        elapsed = time.perf_counter() - t0
        logger.info(
            "direct_store_compressed (cpu): %.1f GB in %.1fs = %.0f MB/s",
            total_bytes / (1024**3),
            elapsed,
            total_bytes / (1024**2) / max(0.001, elapsed),
        )
        return

    # ---- GPU streaming pipeline: read → batch-compress → write ----

    # Free stale GPU memory from previous pipeline stages (segmentation TRT
    # engines, CuPy pools, torch caches) so nvcomp has room for batch uploads.
    for dev in device_ids:
        try:
            import cupy as _cp_cleanup

            with _cp_cleanup.cuda.Device(dev):
                _cp_cleanup.get_default_memory_pool().free_all_blocks()
                _cp_cleanup.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            import torch as _torch_cleanup

            if _torch_cleanup.cuda.is_available():
                _torch_cleanup.cuda.set_device(dev)
                _torch_cleanup.cuda.empty_cache()
        except Exception:
            pass
    gc.collect()
    # cupy's pool keeps freed blocks; a previous position converted in this
    # process can leave tens of GB "in use" here, and sizing the batch against
    # that hoard collapsed the per-device workers to one volume per batch.
    for dev in device_ids:
        _release_device_memory(dev)
    logger.info("Freed GPU memory on devices %s before OME-Zarr compression", device_ids)

    # A batch needs ~5.5x its input bytes on the device (nvCOMP's zstd temp
    # space); the saved batch size was chosen for other volumes. Sized here,
    # after the release above, so it sees what is really free.
    batch_size = cap_batch_for_device_memory(
        batch_size, z_size * y_size * x_size * np.dtype(dtype).itemsize, device_ids
    )
    n_batches = -(-total_files // batch_size)
    stage_pinned = n_batches >= NVCOMP_PINNED_MIN_BATCHES

    # Two or more devices: one PROCESS per GPU, not one thread. With both GPUs
    # idle, two in-process workers measured 1.03x (native Windows) and 1.04x
    # (WSL2) even though the encode kernel itself scaled perfectly across the
    # devices -- every host<->device copy inflated ~2x, pinned or not. Both
    # environments run the GPUs in WDDM, which schedules copy work per process
    # context, and barrier-synced processes measured ~1.85x. Volumes never
    # cross the process boundary: the files are partitioned and each worker
    # runs this same pipeline on its own device, writing chunk files directly.
    if n_gpus > 1 and store_path is not None and direct_chunk_writes and _store_root(zarr_array) is not None:
        _direct_store_compressed_per_device(
            organized=organized,
            zarr_array=zarr_array,
            shape_5d=shape_5d,
            dtype=dtype,
            threads=threads,
            gpu_concurrency=gpu_concurrency,
            device_ids=device_ids,
            batch_size=batch_size,
        )
        return

    _SENTINEL = object()
    read_ahead = batch_size * n_gpus  # bounded: prevents OOM
    read_q: _queue.Queue = _queue.Queue(maxsize=read_ahead)
    write_q: _queue.Queue = _queue.Queue(maxsize=read_ahead)

    total_read_bytes = 0
    total_comp_bytes = 0
    read_errors: list[str] = []
    write_errors: list[str] = []
    _stats_lock = threading.Lock()

    # A stage that dies must not strand the stage feeding it. Without this
    # event, an exception in _compressor_stage stops it draining read_q, the
    # reader threads block forever inside a full read_q.put(), and the
    # reader_thread.join() below never returns — the process hangs instead of
    # reporting the failure. Every queue operation is therefore timeout-aware
    # and rechecks the event, so a raise in ANY stage unwinds all three.
    _stop = threading.Event()
    poll_s = 0.05  # bounds unwind latency; costs nothing while the queue moves

    def _put(q: _queue.Queue, item: Any) -> bool:
        """Enqueue unless the pipeline is unwinding; False means give up."""
        while not _stop.is_set():
            try:
                q.put(item, timeout=poll_s)
                return True
            except _queue.Full:
                continue
        return False

    def _get(q: _queue.Queue) -> Any:
        """Dequeue; yields _SENTINEL once the pipeline is unwinding."""
        while not _stop.is_set():
            try:
                return q.get(timeout=poll_s)
            except _queue.Empty:
                continue
        return _SENTINEL

    # --- Stage 1: Reader threads ---
    def _reader_stage() -> None:
        nonlocal total_read_bytes

        def _read_one(idx_item: tuple[int, tuple[tuple[int, int], str]]) -> None:
            nonlocal total_read_bytes
            if _stop.is_set():
                return
            idx, ((chan_idx, time_idx), file_path) = idx_item
            try:
                strips = _tiff_zstd_strips(file_path) if zstd_passthrough else None
                item: Any
                if strips is not None and strips.shape == volume_shape and strips.dtype == dtype:
                    item = _precompressed_payload(strips)
                elif strips is not None and strips.shape == volume_shape and gpu_decode:
                    item = strips  # decoded on the device, converted there, encoded from there
                else:
                    vol = tifffile.imread(file_path)
                    vol = _normalize_tiff_volume(vol)
                    if vol.dtype != dtype:
                        vol = vol.astype(dtype)
                    item = vol
                with _stats_lock:
                    total_read_bytes += item.nbytes
                _put(read_q, (idx, (chan_idx, time_idx), item))
            except Exception as exc:
                with _stats_lock:
                    read_errors.append(f"{file_path}: {exc}")

        with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
            list(pool.map(_read_one, enumerate(items)))

        _put(read_q, _SENTINEL)

    # --- Stage 2: one GPU batch compressor per device ---
    # Each device gets its own worker pulling from read_q. The old single thread
    # picked device_ids[batch % n_gpus], which only alternated devices between
    # sequential batches: the second GPU idled while the first compressed.
    #
    # The workers deliberately share ONE queue rather than each owning a
    # per-device queue fed by a dispatcher: a shared queue is work-stealing, so
    # a device that is slower or busy with something else simply takes fewer
    # batches instead of holding a fixed share hostage. Termination is by
    # sentinel handoff -- each worker re-enqueues the reader's sentinel for its
    # siblings -- and the writers' sentinel is sent only after every worker has
    # joined, so a worker ending on a partial batch cannot drop it.
    def _compressor_worker(gpu_id: int) -> None:
        nonlocal total_comp_bytes
        pending: list[tuple[int, tuple[int, int], np.ndarray]] = []

        def _flush_batch(batch: list) -> bool:
            """Compress one batch and hand it to the writers. False = unwinding."""
            nonlocal total_comp_bytes
            # Hand the arrays over as-is. `.tobytes()` here was a second full
            # copy of every volume -- 0.4 s per GiB of pure memcpy, and double
            # the peak RAM -- for nothing: the codec takes a zero-copy uint8
            # view of a C-contiguous array, and `batch` holds these same arrays
            # alive anyway, so the bytes bought no earlier release either.
            # Pass-through payloads never touch the GPU: hand them to the
            # writers now and compress only what is left.
            for idx, key, obj in batch:
                if isinstance(obj, _Precompressed):
                    with _stats_lock:
                        total_comp_bytes += obj.payload.nbytes
                    if not _put(write_q, (idx, key, memoryview(obj.payload))):
                        return False
            batch = [entry for entry in batch if not isinstance(entry[2], _Precompressed)]
            if not batch:
                return True
            bufs = [
                _decode_strips(obj, np.dtype(dtype), gpu_id)
                if isinstance(obj, _ZstdStrips)
                else np.ascontiguousarray(obj)
                for _, _, obj in batch
            ]
            batch_mb = sum(b.nbytes for b in bufs) / (1024 * 1024)

            batch_failed = False
            try:
                comp_list = encode_batch_on_gpu(bufs, device_id=gpu_id, level=clevel, stage_pinned=stage_pinned)
            except Exception as batch_err:
                logger.warning(
                    "nvCOMP batch encode failed (device=%d, %d bufs, %.0f MB): %s — falling back to sequential.",
                    gpu_id,
                    len(bufs),
                    batch_mb,
                    batch_err,
                )
                batch_failed = True
            if batch_failed:
                # Outside the except block: its traceback would pin the failed
                # batch's device buffers for the whole retry (see nvcomp_codec).
                comp_list = [encode_on_gpu(b, device_id=gpu_id, level=clevel, stage_pinned=stage_pinned) for b in bufs]

            # A short comp_list drops chunks silently, and an unwritten chunk reads
            # back as the fill value — zeros — indistinguishable from real black
            # data. This used to zip(strict=False) because raising here hung the
            # process; the stop event above now unwinds the reader, so the failure
            # can finally be reported.
            if len(comp_list) != len(bufs):
                # Both directions are fatal, so the count has to describe the one
                # that actually happened — subtracting blindly rendered a longer
                # comp_list as "-1 chunk(s) would read back as zeros".
                detail = (
                    f"{len(bufs) - len(comp_list)} chunk(s) would read back as zeros"
                    if len(comp_list) < len(bufs)
                    else f"{len(comp_list) - len(bufs)} buffer(s) cannot be matched to a volume"
                )
                raise RuntimeError(
                    f"OME-Zarr conversion failed: the compressor returned {len(comp_list)} buffer(s) "
                    f"for {len(bufs)} volume(s) on device {gpu_id}, so {detail}. "
                    "Rerun with compression_backend='blosc' to convert on the CPU."
                )

            for (idx, key, _vol), compressed in zip(batch, comp_list, strict=True):
                with _stats_lock:
                    total_comp_bytes += len(compressed)
                if not _put(write_q, (idx, key, compressed)):
                    return False

            del bufs
            return True

        while True:
            item = _get(read_q)
            if item is _SENTINEL:
                # Hand the sentinel on so every sibling worker sees it too.
                _put(read_q, _SENTINEL)
                if pending and not _stop.is_set():
                    _flush_batch(pending)
                break

            pending.append(item)
            if len(pending) >= batch_size:
                flushed = _flush_batch(pending)
                pending = []
                if not flushed:
                    break

    def _compressor_stage() -> None:
        workers = [
            threading.Thread(
                target=_wrap_stage(partial(_compressor_worker, gpu_id)),
                name=f"zarr-compressor-gpu{gpu_id}",
                daemon=True,
            )
            for gpu_id in device_ids
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        # The writers get one sentinel, only once every worker has drained.
        _put(write_q, _SENTINEL)

    # --- Stage 3: Parallel writer threads ---
    # Multiple writers drain the write queue concurrently to saturate NVMe
    # write bandwidth.  Each compressed chunk is ~2.7 GB and writes are
    # independent (different chunk files), so parallel writes overlap.

    def _write_one(item: tuple) -> None:
        idx, (chan_idx, time_idx), compressed = item
        wrote = False
        if store_path is not None:
            chunk_file = _chunk_key_path(store_path, (time_idx, chan_idx, 0, 0, 0), v3_fmt)
            chunk_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                _write_chunk_file(chunk_file, compressed)
                wrote = True
            except Exception as exc:
                logger.debug("direct write failed t=%d c=%d: %s", time_idx, chan_idx, exc)

        if not wrote:
            file_path = items[idx][1]
            vol_reload = tifffile.imread(file_path)
            vol_reload = _normalize_tiff_volume(vol_reload)
            if vol_reload.dtype != dtype:
                vol_reload = vol_reload.astype(dtype)
            zarr_array[time_idx, chan_idx] = vol_reload
            del vol_reload

    def _writer_stage() -> None:
        write_pool = ThreadPoolExecutor(max_workers=n_writers, thread_name_prefix="zarr-writer")
        write_futures: list[tuple[Any, str]] = []
        try:
            while True:
                item = _get(write_q)
                if item is _SENTINEL:
                    break
                # Keep the source path beside the future: a failure has to name
                # the file it came from to be actionable.
                write_futures.append((write_pool.submit(_write_one, item), items[item[0]][1]))
        finally:
            # Wait for all writes to finish. Both the direct chunk write and its
            # reload-and-assign fallback can fail; logging that and returning
            # left the chunk unwritten, and an unwritten chunk reads back as the
            # fill value — zeros — so the conversion reported success over data
            # that was never stored. Collect the failures and raise below.
            for f, src in write_futures:
                try:
                    f.result()
                except Exception as exc:
                    logger.error("Write failed for %s: %s", src, exc)
                    with _stats_lock:
                        write_errors.append(f"{src}: {exc}")
            write_pool.shutdown(wait=True)

    # --- Launch all three stages concurrently ---
    _thread_errors: list[BaseException] = []
    _thread_errors_lock = threading.Lock()

    def _wrap_stage(fn):
        def wrapper():
            try:
                fn()
            # BaseException, not Exception: a SystemExit or KeyboardInterrupt raised
            # inside a stage skipped _stop.set() and left the other two parked on a
            # queue nobody would service again — the original hang, by another door.
            except BaseException as exc:
                with _thread_errors_lock:
                    _thread_errors.append(exc)
                # Release the stages upstream and downstream of this one: both
                # may be parked on a queue that nobody will service again.
                _stop.set()
                raise

        return wrapper

    reader_thread = threading.Thread(target=_wrap_stage(_reader_stage), name="zarr-reader", daemon=True)
    compressor_thread = threading.Thread(target=_wrap_stage(_compressor_stage), name="zarr-compressor", daemon=True)
    writer_thread = threading.Thread(target=_wrap_stage(_writer_stage), name="zarr-writer-mgr", daemon=True)

    reader_thread.start()
    compressor_thread.start()
    writer_thread.start()

    reader_thread.join()
    compressor_thread.join()
    writer_thread.join()

    if _thread_errors:
        raise _thread_errors[0]

    elapsed = time.perf_counter() - t0
    total_gb = total_read_bytes / (1024**3)
    comp_mb = total_comp_bytes / (1024**2)
    logger.info(
        "direct_store_compressed complete: %.1f GB -> %.0f MB in %.1fs = %.0f MB/s (read_ahead=%d, batch=%d, gpus=%d)",
        total_gb,
        comp_mb,
        elapsed,
        (total_gb * 1024) / max(0.001, elapsed),
        read_ahead,
        batch_size,
        n_gpus,
    )

    if read_errors:
        # A dropped source leaves its chunk unwritten, and an unwritten chunk
        # reads back as the fill value — zeros — indistinguishable from real
        # black data. Warning and returning normally reported success over a
        # silently incomplete array. _mmap_store_direct already raises here;
        # match it so a failed read cannot become a published result.
        raise RuntimeError(
            f"OME-Zarr conversion failed: {len(read_errors)} source file(s) could not be read, "
            f"so their chunks would read back as zeros. Errors: {'; '.join(read_errors[:10])}"
            " Repair or replace the unreadable source file(s), then rerun the conversion."
            + (f" (+{len(read_errors) - 10} more)" if len(read_errors) > 10 else "")
        )

    if write_errors:
        # The mirror image of read_errors, from the far end of the pipeline: the
        # source read fine, but neither the direct chunk write nor its
        # reload-and-assign fallback stored it, so that chunk also reads back as
        # zeros. _writer_stage used to only log this and let the run "succeed".
        raise RuntimeError(
            f"OME-Zarr conversion failed: {len(write_errors)} chunk(s) could not be written, "
            f"so they would read back as zeros. Errors: {'; '.join(write_errors[:10])}"
            " Free space on the output volume and confirm it is writable, then rerun the conversion."
            + (f" (+{len(write_errors) - 10} more)" if len(write_errors) > 10 else "")
        )


def _align_down(value: int, step: int, minimum: int = 1) -> int:
    """Round down to a useful chunk boundary without dropping below minimum."""
    if value <= minimum:
        return minimum
    return max(minimum, (value // step) * step)


def resolve_chunk_shape(
    shape_5d: tuple[int, int, int, int, int],
    dtype: np.dtype,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    target_chunk_mb: int = 32,
) -> tuple[int, int, int, int, int]:
    """Resolve a practical chunk tuple for the given array shape.

    Modes
    -----
    fixed : Use xy_chunk / z_chunk directly (default 1024 / 64).
    nvme  : Larger chunks optimized for NVMe SSD throughput.
            Uses 2048 XY and full Z extent to produce ~512 MB+ chunks,
            reducing filesystem overhead and GPU round-trips.
    auto  : Target a configurable chunk size in MB.
    """
    t, c, z, y, x = shape_5d
    chunk_mode = str(chunk_mode or "fixed").strip().lower()

    if chunk_mode == "nvme":
        # Large chunks for maximum sequential write throughput.
        # Full Z extent eliminates Z-axis chunk boundaries.
        # Use actual Y/X dims (not square) to avoid reshape errors
        # when Y != X and the full extent fits in one chunk.
        nvme_y = min(2048, y)
        nvme_x = min(2048, x)
        return (1, 1, z, nvme_y, nvme_x)

    if chunk_mode != "auto":
        return (
            1,
            1,
            min(int(z_chunk), z),
            min(int(xy_chunk), y),
            min(int(xy_chunk), x),
        )

    itemsize = max(1, np.dtype(dtype).itemsize)
    target_bytes = max(1, int(target_chunk_mb)) * 1024 * 1024
    target_voxels = max(1, target_bytes // itemsize)
    volume_voxels = max(1, z * y * x)

    if volume_voxels <= target_voxels:
        return (1, 1, z, y, x)

    if y * x <= target_voxels:
        chunk_y = y
        chunk_x = x
        chunk_z = max(1, min(z, target_voxels // max(1, chunk_y * chunk_x)))
        chunk_z = _align_down(chunk_z, 4, minimum=1)
        return (1, 1, min(z, chunk_z), chunk_y, chunk_x)

    side = int(target_voxels**0.5)
    side = min(side, y, x)
    side = _align_down(side, 64, minimum=min(y, x, 64))
    chunk_y = min(y, max(64, side)) if y >= 64 else y
    chunk_x = min(x, max(64, side)) if x >= 64 else x

    plane_voxels = max(1, chunk_y * chunk_x)
    chunk_z = max(1, min(z, target_voxels // plane_voxels))
    if chunk_z > 1:
        chunk_z = _align_down(chunk_z, 4, minimum=1)

    return (1, 1, min(z, chunk_z), chunk_y, chunk_x)


# ---------------------------------------------------------------------------
# Pyramid / multiscale helpers
# ---------------------------------------------------------------------------


def compute_pyramid_levels(
    shape_5d: tuple[int, int, int, int, int],
    max_levels: int = 8,
    min_yx: int = 256,
) -> list[tuple[int, int, int, int, int]]:
    """Compute shapes for each pyramid level by halving Z/Y/X.

    Parameters
    ----------
    shape_5d : tuple
        Full-resolution shape (T, C, Z, Y, X).
    max_levels : int
        Maximum number of *additional* levels beyond level 0.
    min_yx : int
        Stop adding levels when Y or X < this value.

    Returns
    -------
    list of tuple
        Shapes for levels [0, 1, 2, ...].  Level 0 is the original shape.
    """
    levels = [shape_5d]
    for _ in range(max_levels):
        t, c, z, y, x = levels[-1]
        new_shape = (t, c, max(1, z // 2), max(1, y // 2), max(1, x // 2))
        if new_shape == levels[-1]:
            break
        # Stop when either Y or X would become too small for useful viewing
        if new_shape[3] < min_yx or new_shape[4] < min_yx:
            break
        levels.append(new_shape)
    return levels


def downsample_volume(
    volume: np.ndarray,
    factor: int,
    method: str = "nearest",
) -> np.ndarray:
    """Downsample a Z/Y/X or C/Z/Y/X volume by an integer factor.

    Parameters
    ----------
    volume : np.ndarray
        3-D (Z, Y, X) or 4-D (C, Z, Y, X) array.
    factor : int
        Downsample factor applied to each spatial axis.
    method : str
        ``"nearest"`` for label masks (preserves integer IDs),
        ``"mean"`` for intensity images (anti-aliased).
    """
    if factor <= 1:
        return volume

    if method == "nearest":
        # Use floor division to match compute_pyramid_levels() shape (ceil would overshoot on odd sizes)
        z_out = max(1, volume.shape[-3] // factor)
        y_out = max(1, volume.shape[-2] // factor)
        x_out = max(1, volume.shape[-1] // factor)
        return volume[
            ...,
            : z_out * factor : factor,
            : y_out * factor : factor,
            : x_out * factor : factor,
        ]

    # Local-mean downsampling via reshape + mean (no extra dependencies).
    # Trim spatial axes so they divide evenly by *factor*.
    #
    # An axis shorter than *factor* trims to zero, which yields a zero-length
    # output axis and a reshape error — while compute_pyramid_levels() clamps
    # the same axis to 1, so a thin-Z volume crashed here. Keep an axis whole
    # when it cannot be halved, matching the "nearest" branch's max(1, ...).
    def _get_blocks(size: int) -> tuple[int, int]:
        """Return (trimmed_size, block) for one axis, never trimming to zero.

        An axis shorter than *factor* reduces into a SINGLE block rather than
        being retained at full length: compute_pyramid_levels() clamps such an
        axis to 1, so keeping it whole would return e.g. Z=2 where the level
        array declares Z=1, and the assignment to lvl_arr[t] would fail.
        """
        axis_factor = min(size, factor)
        return size // axis_factor * axis_factor, axis_factor

    if volume.ndim == 3:
        z, y, x = volume.shape
        zt, zf = _get_blocks(z)
        yt, yf = _get_blocks(y)
        xt, xf = _get_blocks(x)
        trimmed = volume[:zt, :yt, :xt]
        return trimmed.reshape(zt // zf, zf, yt // yf, yf, xt // xf, xf).mean(axis=(1, 3, 5)).astype(volume.dtype)
    # 4-D: (C, Z, Y, X)
    z, y, x = volume.shape[-3], volume.shape[-2], volume.shape[-1]
    zt, zf = _get_blocks(z)
    yt, yf = _get_blocks(y)
    xt, xf = _get_blocks(x)
    trimmed = volume[..., :zt, :yt, :xt]
    return (
        trimmed.reshape(*volume.shape[:-3], zt // zf, zf, yt // yf, yf, xt // xf, xf)
        .mean(axis=(-5, -3, -1))
        .astype(volume.dtype)
    )


def compute_shard_shape(
    level_shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    shard_z_blocks: int | None = None,
) -> tuple[int, ...]:
    """Compute shard dimensions for a given level.

    Parameters
    ----------
    level_shape : tuple
        (T, C, Z, Y, X) shape of this pyramid level.
    chunk_shape : tuple
        (T, C, Z, Y, X) chunk shape.
    shard_z_blocks : int, optional
        Number of Z-chunk blocks per shard.  ``None`` or ``0`` means the
        full Z extent is covered by a single shard.

    Returns
    -------
    tuple
        Shard shape with each dimension rounded up to a chunk-shape multiple.
    """
    import math

    def _round_up(val: int, multiple: int) -> int:
        return math.ceil(val / multiple) * multiple

    t_s = chunk_shape[0]  # 1 timepoint per shard
    c_s = _round_up(level_shape[1], chunk_shape[1])
    y_s = _round_up(level_shape[3], chunk_shape[3])
    x_s = _round_up(level_shape[4], chunk_shape[4])

    if shard_z_blocks and shard_z_blocks > 0:
        z_s = min(_round_up(level_shape[2], chunk_shape[2]), chunk_shape[2] * shard_z_blocks)
    else:
        z_s = _round_up(level_shape[2], chunk_shape[2])

    return (t_s, c_s, z_s, y_s, x_s)


def _generate_pyramid_levels(
    root: zarr.Group,
    organized: dict[tuple[int, int], str],
    level_shapes: list[tuple[int, int, int, int, int]],
    dtype: np.dtype,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    is_mask: bool,
    nvcomp_device_ids: list[int] | None = None,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    zarr_format: int | None = None,
    output_callback: Callable | None = None,
) -> list[zarr.Array]:
    """Write pyramid levels 1..N by reading source TIFFs and downsampling.

    Reads from the original TIFF files (not the level-0 zarr) to avoid
    codec mismatches when the direct compressed writer bypasses zarr's
    codec pipeline.

    Returns the list of zarr arrays for levels 1..N (used for metadata).
    """
    import tifffile

    if len(level_shapes) <= 1:
        return []

    method = "nearest" if is_mask else "mean"
    n_t = level_shapes[0][0]
    n_c = level_shapes[0][1]
    level_arrays: list[zarr.Array] = []

    # Create every level array first, then read each source volume ONCE and fan
    # it out to all levels. The read used to sit inside the level loop, so a
    # 3-level pyramid read the entire dataset three times over.
    #
    # Each level still downsamples from the ORIGINAL volume (factor = 2**lvl).
    # Deriving level k+1 from level k would halve the work again but changes the
    # numbers for "mean" (a mean of means is not the mean of the source block),
    # and these are published scientific outputs.
    level_specs: list[tuple[int, zarr.Array]] = []
    for lvl_idx in range(1, len(level_shapes)):
        lvl_shape = level_shapes[lvl_idx]
        factor = 2**lvl_idx

        lvl_chunks = resolve_chunk_shape(lvl_shape, dtype, chunk_mode=chunk_mode, xy_chunk=xy_chunk, z_chunk=z_chunk)
        lvl_shards = compute_shard_shape(lvl_shape, lvl_chunks, shard_z_blocks) if enable_sharding else None

        lvl_arr = create_zarr_array(
            root,
            str(lvl_idx),
            shape=lvl_shape,
            chunks=lvl_chunks,
            dtype=dtype,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_device_ids=nvcomp_device_ids,
            dimension_names=["t", "c", "z", "y", "x"],
            shards=lvl_shards,
        )
        if output_callback:
            shard_info = f" shards={lvl_shards}" if lvl_shards else ""
            output_callback(
                f"  Pyramid level {lvl_idx}: shape={lvl_shape} chunks={lvl_chunks}{shard_info} method={method}"
            )
        level_specs.append((factor, lvl_arr))
        level_arrays.append(lvl_arr)

    # One channel volume is live at a time. The previous version collected every
    # channel of a timepoint into a list and then np.stack'd them into a second
    # full (C, Z, Y, X) copy, so peak memory was ~2x the timepoint — on a
    # multi-channel lattice volume that is the difference between fitting in RAM
    # and not. Every level downsamples the same source, so the read still
    # happens once per (c, t) regardless of pyramid depth, and the C chunk
    # dimension is always 1 (resolve_chunk_shape), so a per-channel write lands
    # on exact chunk boundaries.
    for t_idx in range(n_t):
        for c in range(n_c):
            tiff_path = organized.get((c, t_idx))
            if tiff_path:
                vol_3d = _normalize_tiff_volume(tifffile.imread(tiff_path))
                # astype() copies unconditionally; skip the copy when the read
                # already produced the target dtype.
                if vol_3d.dtype != dtype:
                    vol_3d = vol_3d.astype(dtype)
            else:
                # Missing channel — fill with zeros using shape from level 0
                z_size = level_shapes[0][2]
                y_size = level_shapes[0][3]
                x_size = level_shapes[0][4]
                vol_3d = np.zeros((z_size, y_size, x_size), dtype=dtype)

            for factor, lvl_arr in level_specs:
                lvl_arr[t_idx, c] = downsample_volume(vol_3d, factor, method=method)

            del vol_3d

    return level_arrays


def _normalize_nvcomp_devices(nvcomp_devices: str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Parse nvCOMP device selection into a normalized device-id list."""
    if nvcomp_devices is None:
        return [0]
    if isinstance(nvcomp_devices, str):
        tokens = [tok.strip() for tok in nvcomp_devices.split(",") if tok.strip()]
        return [int(tok) for tok in tokens] if tokens else [0]
    return [int(device) for device in nvcomp_devices] or [0]


def _set_nvcomp_device(device_id: int | None) -> None:
    """Bind the current process to one nvCOMP device selection."""
    if device_id is None:
        os.environ.pop("BFS2_NVCOMP_DEVICE_ID", None)
    else:
        os.environ["BFS2_NVCOMP_DEVICE_ID"] = str(int(device_id))


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def parse_index_list(spec: str | None) -> list[int] | None:
    """
    Parse comma-separated index list or range.

    Parameters
    ----------
    spec : str or None
        Index specification like '0,2,5' or '0-3' or 'all'

    Returns
    -------
    list[int] or None
        List of indices, or None for 'all'/None

    Examples
    --------
    >>> parse_index_list('0,2,5')
    [0, 2, 5]
    >>> parse_index_list('0-3')
    [0, 1, 2, 3]
    >>> parse_index_list('all')
    None
    """
    if spec is None:
        return None
    spec = str(spec).strip().lower()
    if spec in ("all", ""):
        return None

    indices: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            indices.extend(range(int(a), int(b) + 1))
        else:
            indices.append(int(tok))
    return indices


# The trailing element is DimensionOrder (e.g. "XYZCT"), not a size -- the
# old tuple[int | None, ...] claimed otherwise.
def parse_ome_sizes(
    ome_xml: str,
) -> tuple[int | None, int | None, int | None, int | None, int | None, str | None]:
    """
    Extract dimension sizes from OME-XML metadata.

    Parameters
    ----------
    ome_xml : str
        OME-XML string from TIFF metadata

    Returns
    -------
    tuple
        (SizeX, SizeY, SizeZ, SizeC, SizeT, DimensionOrder)
    """

    def find_int(tag: str) -> int | None:
        m = re.search(rf'{tag}="(\d+)"', ome_xml)
        return int(m.group(1)) if m else None

    sx = find_int("SizeX")
    sy = find_int("SizeY")
    sz = find_int("SizeZ")
    sc = find_int("SizeC")
    st = find_int("SizeT")
    mo = re.search(r'DimensionOrder="([A-Z]{5})"', ome_xml)
    order = mo.group(1) if mo else None
    return sx, sy, sz, sc, st, order


def _warn_on_mixed_channel_pixel_types(path: str, dtype: np.dtype) -> None:
    """Warn when a CZI's channels do not share one pixel type.

    A dask array holds a single dtype, and ``CZIReader`` takes its dtype from channel 0
    (``GetChannelPixelType(0)``), so a Gray16 channel alongside a Gray8 one is read
    down-shifted to 8 bits -- signal preserved, precision lost. The bioio path this
    replaced was worse (it returned such a channel as all zeros), but neither is
    lossless, and silently narrowing a channel is exactly the kind of thing that should
    not be discovered from the output.

    Best-effort: any failure to inspect pixel types is ignored rather than blocking a
    conversion that would otherwise succeed.
    """
    try:
        from pylibCZIrw import czi as pyczi

        with pyczi.open_czi(str(path)) as czi:
            pixel_types = dict(czi.pixel_types)
    except Exception:  # pragma: no cover - diagnostics must never break conversion
        return

    distinct = set(pixel_types.values())
    if len(distinct) <= 1:
        return
    logger.warning(
        "CZI %s has mixed per-channel pixel types %s; every channel is read as %s "
        "because one array carries one dtype, so wider channels lose precision. "
        "Convert channels separately if full bit depth matters.",
        path,
        pixel_types,
        dtype,
    )


def czi_to_dask(path: str, scene: int = 0) -> tuple[da.Array, tuple[str, ...]]:
    """Lazy ``(t, c, z, y, x)`` array for a CZI, via pylibczirw instead of bioio-czi.

    ``bioio-czi``/``aicspylibczi`` are GPL-3.0 and live behind the opt-in ``[czi]``
    extra (#586); OME-Zarr conversion was the largest remaining reason a CZI user
    would install it (#590). ``CZIReader`` wraps pylibczirw (LGPLv3) and already
    exposes everything needed, so the conversion path no longer needs the extra.

    One ``dask.delayed`` block per ``(t, c)`` z-stack, matching the shape
    ``create_lazy_stack`` uses in :mod:`bfs2.visualization`. Each block opens its own
    reader, so the array stays valid after this function returns and the store is
    still written a block at a time rather than materialising the volume.

    Scene handling deliberately matches the previous bioio behaviour: ``BioImage``
    yielded the file's full extent, and ``CZIReader.read_zstack`` does the same, so
    conversion output is unchanged. ``convert_folder`` already treats immediate
    children of ``input_dir`` as positions, so per-scene splitting is a separate
    decision and not made here.
    """
    from bfs2.io.czi_reader import CZIReader

    with CZIReader(path) as probe:
        n_t, n_c, n_z = probe.num_timepoints, probe.num_channels, probe.num_z
        height, width = probe.scene_shape(scene)
        dtype = np.dtype(probe.dtype)

    _warn_on_mixed_channel_pixel_types(path, dtype)

    def _read_zstack(t: int, c: int) -> np.ndarray:
        # A fresh reader per block: dask may execute these in any order, on any
        # thread, long after this function has returned.
        with CZIReader(path) as reader:
            return np.asarray(reader.read_zstack(t, c, scene), dtype=dtype)

    blocks = [
        [da.from_delayed(dask.delayed(_read_zstack)(t, c), shape=(n_z, height, width), dtype=dtype) for c in range(n_c)]
        for t in range(n_t)
    ]
    darr = da.stack([da.stack(row, axis=0) for row in blocks], axis=0)
    return darr, ("t", "c", "z", "y", "x")


def bioimage_to_dask(path: str) -> tuple[da.Array, tuple[str, ...]]:
    """
    Load an ND2 or CZI and return a lazy dask array with dimension labels.

    ND2 goes through RemoteND2Reader; everything else through BioImage.

    Parameters
    ----------
    path : str
        Path to ND2 or CZI file

    Returns
    -------
    tuple
        (dask_array, dimension_tuple) e.g., (darr, ('t', 'c', 'z', 'y', 'x'))
    """
    # get_file_extension, not .endswith: it strips the query string, so a
    # presigned URL (".../plate.nd2?signature=...") still routes as an ND2
    # instead of falling through to BioImage or tiff_to_dask.
    if get_file_extension(path) == "nd2":
        # RemoteND2Reader, never BioImage. bioio routes ND2 through the `nd2`
        # package, which raises NotImplementedError on a file whose experiment
        # record never finalized (every loop typeless, LoopType.Unknown) -- and
        # this is the only route by which a raw ND2 reaches OME-Zarr conversion.
        # `to_dask()` is lazy in the same way BioImage's dask data is, so the
        # store is still written a block at a time; each block opens its own
        # reader, so closing this one does not invalidate the array.
        from bfs2.io.remote_file_utils import RemoteND2Reader

        with RemoteND2Reader(path) as reader:
            return reader.to_dask(), ("t", "c", "z", "y", "x")

    # Route the source open through get_bioimage_kwargs so remote sources
    # (s3://, http(s)://) get the right reader/fsspec config instead of failing
    # or falling back to an eager local read. For local paths this is a no-op
    # (kwargs == {}). Private routing flags (e.g. "_nd2_remote") are dropped
    # because they are not BioImage constructor kwargs.
    remote_kwargs = {k: v for k, v in get_bioimage_kwargs(path).items() if not k.startswith("_")}
    img = BioImage(path, **remote_kwargs)

    if hasattr(img, "xarray_dask_data"):
        xa = img.xarray_dask_data
        darr = xa.data
        dims = tuple(xa.dims)
    elif hasattr(img, "xarray_data"):
        xa = img.xarray_data
        darr = xa.data
        if not isinstance(darr, da.Array):
            darr = da.from_array(darr, chunks="auto")
        dims = tuple(xa.dims)
    elif hasattr(img, "dask_data"):
        darr = img.dask_data
        nd = darr.ndim
        if nd == 5:
            dims = ("t", "c", "z", "y", "x")
        elif nd == 4:
            dims = ("c", "z", "y", "x")
        elif nd == 3:
            dims = ("z", "y", "x")
        elif nd == 2:
            darr = darr[None, ...]
            dims = ("z", "y", "x")
        else:
            raise ValueError(f"Unsupported array rank from BioIO: ndim={nd}")
    else:
        raise AttributeError("BioImage has no dask-compatible data attribute")

    if len(dims) != darr.ndim:
        raise ValueError(f"Dims mismatch: {len(dims)} labels != ndim {darr.ndim}")

    return darr, dims


def tiff_to_dask(path: str, lazy: bool = True) -> tuple[da.Array, tuple[str, ...]]:
    """
    Load TIFF file using tifffile with optional lazy loading.

    Parameters
    ----------
    path : str
        Path to TIFF file
    lazy : bool
        If True, use lazy loading (memory efficient for large files)
        If False, load immediately (more reliable but uses more memory)

    Returns
    -------
    tuple
        (dask_array, dimension_tuple)
    """
    import tifffile

    # Get metadata first
    with tifffile.TiffFile(path) as tf:
        ome_xml = tf.ome_metadata or ""
        shape = tf.series[0].shape if tf.series else tf.pages[0].shape
        file_dtype = tf.series[0].dtype if tf.series else tf.pages[0].dtype

    sx, sy, sz, sc, st, order = parse_ome_sizes(ome_xml)

    # Determine dimensions based on shape
    nd = len(shape)
    if nd == 3:
        dims = ("z", "y", "x")
        final_shape = shape
    elif nd == 2:
        dims = ("z", "y", "x")
        final_shape = (1,) + shape
    else:
        # Try squeezing
        squeezed = tuple(s for s in shape if s > 1)
        if len(squeezed) == 2:
            dims = ("z", "y", "x")
            final_shape = (1,) + squeezed
        elif len(squeezed) == 3:
            dims = ("z", "y", "x")
            final_shape = squeezed
        else:
            raise ValueError(f"Unsupported TIFF shape {shape} for {path}")

    if lazy:
        darr = _lazy_tiff_volume_to_dask(
            path,
            shape=final_shape,
            dtype=file_dtype,
            chunks_zyx=None,
        )
    else:
        # Immediate loading
        data = tifffile.imread(path)
        data = _normalize_tiff_volume(data)
        darr = da.from_array(data, chunks=data.shape)

    return darr, dims


def get_tiff_metadata(path: str) -> tuple[tuple[int, ...], np.dtype, str]:
    """
    Get TIFF metadata without loading data.

    Returns (shape, dtype, ome_xml)
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        ome_xml = tf.ome_metadata or ""
        shape = tf.series[0].shape if tf.series else tf.pages[0].shape
        file_dtype = tf.series[0].dtype if tf.series else tf.pages[0].dtype

    # Normalize to 3D
    if len(shape) == 2:
        shape = (1,) + shape
    elif len(shape) > 3:
        squeezed = tuple(s for s in shape if s > 1)
        if len(squeezed) == 2:
            shape = (1,) + squeezed
        elif len(squeezed) == 3:
            shape = squeezed

    return shape, file_dtype, ome_xml


def _normalize_tiff_volume(data: np.ndarray) -> np.ndarray:
    """Normalize TIFF data to a plain (Z, Y, X) volume view."""
    if data.ndim == 2:
        return data[None, ...]
    if data.ndim > 3:
        data = np.squeeze(data)
        if data.ndim == 2:
            return data[None, ...]
    return data


def _lazy_tiff_volume_to_dask(
    path: str,
    shape: tuple[int, int, int],
    dtype: np.dtype,
    chunks_zyx: tuple[int, int, int] | None = None,
    prefetch_cache: _PrefetchCache | None = None,
) -> da.Array:
    """Prefer chunked memmap-backed reads; fall back to delayed full-volume reads.

    When *prefetch_cache* is provided, data is served from the read-ahead
    cache instead of doing synchronous I/O — this keeps the GPU busy while
    the next batch of files loads in the background.
    """
    import tifffile

    if chunks_zyx is not None:
        # Rebuilt element-wise: tuple(genexpr) is tuple[int, ...], and this is
        # declared a 3-tuple.
        _clamped = [min(int(chunk), int(size)) for chunk, size in zip(chunks_zyx, shape, strict=False)]
        chunks_zyx = (_clamped[0], _clamped[1], _clamped[2])

    # If we have a prefetch cache, skip memmap and use the cache directly.
    # Files that fail memmap (tracked masks) are the common case, and the
    # prefetch cache already has them loading in the background.
    if prefetch_cache is not None:

        def _load_prefetched() -> np.ndarray:
            return prefetch_cache.get(path)

        delayed_data = dask.delayed(_load_prefetched)()
        arr = da.from_delayed(delayed_data, shape=shape, dtype=dtype)
        if chunks_zyx is not None and chunks_zyx != shape:
            arr = arr.rechunk(chunks_zyx)
        return arr

    try:
        mm = tifffile.memmap(path)
        mm = _normalize_tiff_volume(mm)
        arr = da.from_array(mm, chunks=chunks_zyx or mm.shape, asarray=False, fancy=False)
        if arr.dtype != dtype:
            arr = arr.astype(dtype)
        logger.info("memmap OK: %s, shape=%s, chunks=%s", Path(path).name, mm.shape, chunks_zyx)
        return arr
    except Exception as exc:
        logger.info("memmap failed for %s (%s), using delayed imread", Path(path).name, exc)

        def _load() -> np.ndarray:
            t0 = time.perf_counter()
            data = tifffile.imread(path)
            data = _normalize_tiff_volume(data)
            if data.dtype != dtype:
                data = data.astype(dtype)
            elapsed = time.perf_counter() - t0
            mb = data.nbytes / (1024 * 1024)
            logger.info(
                "imread: %s %.0f MB in %.2fs (%.0f MB/s)",
                Path(path).name,
                mb,
                elapsed,
                mb / max(0.001, elapsed),
            )
            return data

        delayed_data = dask.delayed(_load)()
        arr = da.from_delayed(delayed_data, shape=shape, dtype=dtype)
        if chunks_zyx is not None and chunks_zyx != shape:
            arr = arr.rechunk(chunks_zyx)
        return arr


def subset_axes(
    darr: da.Array,
    dims: tuple[str, ...],
    channels: list[int] | None,
    times: list[int] | None,
) -> da.Array:
    """Slice channel/time axes if requested."""
    if "t" in dims and times is not None:
        darr = da.take(darr, sorted(set(times)), axis=dims.index("t"))
    if "c" in dims and channels is not None:
        darr = da.take(darr, sorted(set(channels)), axis=dims.index("c"))
    return darr


def ensure_axes_order(
    darr: da.Array,
    dims: tuple[str, ...],
    target: tuple[str, ...] = ("t", "c", "z", "y", "x"),
) -> da.Array:
    """
    Reorder array axes to target order, adding singletons for missing axes.

    Parameters
    ----------
    darr : da.Array
        Input dask array
    dims : tuple[str, ...]
        Current dimension labels
    target : tuple[str, ...]
        Target dimension order

    Returns
    -------
    da.Array
        Reordered array with shape matching target order
    """
    cur_dims = list(dims)
    arr = darr

    for ax in target:
        if ax not in cur_dims:
            arr = arr[None, ...]
            cur_dims = [ax] + cur_dims

    if arr.ndim != len(cur_dims):
        raise ValueError(f"Dim mismatch: ndim={arr.ndim}, labels={cur_dims}")

    axes = [cur_dims.index(ax) for ax in target]
    if axes != list(range(arr.ndim)):
        arr = da.transpose(arr, axes=axes)

    return arr


# =============================================================================
# ZARR HELPERS (v2/v3 compatible)
# =============================================================================

# Wavelength-to-color mapping for common fluorescence channels.
# Maps substrings found in channel labels to hex RGB colors.
_WAVELENGTH_COLORS: list[tuple[str, str]] = [
    ("405", "0000FF"),  # blue  (DAPI / Hoechst)
    ("440", "0000FF"),  # blue
    ("488", "00FF00"),  # green (GFP / FITC / Alexa 488)
    ("gfp", "00FF00"),  # green
    ("fitc", "00FF00"),  # green
    ("514", "00FF80"),  # cyan-green
    ("546", "FFFF00"),  # yellow
    ("561", "FF8000"),  # orange (RFP / Cy3)
    ("568", "FF8000"),  # orange
    ("594", "FF4000"),  # red-orange
    ("cy3", "FF8000"),  # orange
    ("rfp", "FF4000"),  # red-orange
    ("640", "FF0000"),  # red   (Cy5 / Alexa 647)
    ("647", "FF0000"),  # red
    ("cy5", "FF0000"),  # red
    ("680", "FF0000"),  # far red
    ("750", "FF00FF"),  # magenta (near IR)
]


def _wavelength_to_color(label: str) -> str:
    """Map a channel label to a hex color based on wavelength substrings.

    Falls back to white (FFFFFF) if no wavelength keyword is found.
    """
    label_lower = label.lower()
    for keyword, color in _WAVELENGTH_COLORS:
        if keyword in label_lower:
            return color
    return "FFFFFF"


def _get_zarr_storage_format(root: zarr.Group) -> int:
    """Return 2 or 3 based on the group's zarr_format."""
    try:
        return root.metadata.zarr_format
    except AttributeError:
        return 2


# ---------------------------------------------------------------------------
# OME-Zarr v0.5 (NGFF 0.5) metadata builders
# ---------------------------------------------------------------------------

# The BFS 2.0 intensity pyramid uses an in-memory block reshape+mean
# downsample (``downsample_volume(method="mean")``), while mask pyramids
# use nearest-neighbor stride slicing. These values populate the
# multiscales ``type`` and ``metadata`` fields per NGFF 0.5 recommendations.
_PYRAMID_TYPE_INTENSITY = "mean"
_PYRAMID_TYPE_MASK = "nearest"


def _get_bfs_version() -> str:
    """Return the BFS package version, or ``"unknown"`` if unavailable."""
    try:
        from bfs2 import __version__  # noqa: PLC0415 — avoid bootstrap cycles

        return str(__version__)
    except ImportError:
        return "unknown"


def build_pyramid_metadata(is_mask: bool) -> tuple[str, dict[str, str | dict[str, str | int]]]:
    """Return the ``(type, metadata)`` pair for the multiscales entry.

    The ``type`` is the downsampling method name; ``metadata`` describes
    the implementation (module, version, kwargs) per OME-Zarr v0.5 SHOULD.

    Parameters
    ----------
    is_mask : bool
        ``True`` for integer masks (nearest-neighbor), ``False`` for
        intensity images (local-mean).
    """
    kwargs: dict[str, str | int]
    if is_mask:
        pyramid_type = _PYRAMID_TYPE_MASK
        kwargs = {"method": "nearest", "factor_per_level": 2}
    else:
        pyramid_type = _PYRAMID_TYPE_INTENSITY
        kwargs = {"method": "mean", "factor_per_level": 2}

    metadata: dict[str, str | dict[str, str | int]] = {
        "method": "bfs2.postprocessing.omezarr_converter.downsample_volume",
        "version": _get_bfs_version(),
        "kwargs": kwargs,
    }
    return pyramid_type, metadata


def build_omero_channel(
    *,
    label: str,
    dtype: np.dtype,
    index: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a single ``omero.channels[]`` entry.

    Populates all OME-Zarr SHOULD fields (``color``, ``window``,
    ``active``, ``blending``, ``coefficient``, ``family``, ``inverted``,
    ``label``) and merges any extra provenance keys (excitation/emission
    wavelengths, fluorophore, exposure, detector gain, laser power,
    pinhole) from ``extra``.

    Parameters
    ----------
    label : str
        Channel label (e.g. ``"preprocessed_S0_C488"``).
    dtype : np.dtype
        Array dtype — used to set the ``window.min/max`` range.
    index : int
        Channel index (used by the Zen namespace for reproducibility).
    extra : dict, optional
        Additional metadata to merge in (fluor, excitation_wavelength,
        emission_wavelength, exposure_time_ms, detector_gain, laser_power,
        pinhole_size_um).
    """
    if dtype == np.uint8:
        dtype_min, dtype_max = 0, 255
    elif dtype == np.uint16:
        dtype_min, dtype_max = 0, 65535
    elif dtype == np.uint32:
        dtype_min, dtype_max = 0, 4294967295
    else:
        dtype_min, dtype_max = 0, 65535

    ch: dict[str, Any] = {
        "active": True,
        "blending": "additive",
        "coefficient": 1,
        "color": _wavelength_to_color(label),
        "family": "linear",
        "inverted": False,
        "label": label,
        "window": {
            "start": float(dtype_min),
            "end": float(dtype_max),
            "min": float(dtype_min),
            "max": float(dtype_max),
        },
    }

    if extra:
        # Merge rich CZI fields (excitation_wavelength, emission_wavelength,
        # fluor, exposure_time_ms, detector_gain, laser_power,
        # pinhole_size_um, ...). These are permitted by the spec as
        # additional keys in the channel dict.
        for key, value in extra.items():
            if value is None or key in ch:
                continue
            ch[key] = value

    ch.setdefault("index", index)
    return ch


def build_image_label_metadata(
    *,
    version: str = "0.4",
    source_image: str | None = None,
) -> dict[str, Any]:
    """Build the NGFF ``image-label`` metadata block for a label image.

    The presence of ``image-label`` in a multiscales group's attributes is
    what marks the dataset as a *segmentation/label* image (per OME-NGFF
    spec) rather than an intensity image. napari (via napari-ome-zarr),
    vizarr, and other compliant readers key on it to render the data as a
    Labels layer with categorical colors instead of an Image layer with a
    grayscale colormap and intensity contrast limits.

    Individual label values are deliberately not enumerated under
    ``colors`` — BFS masks routinely contain thousands of object IDs, so
    readers assign colors automatically. Only the spec-recommended
    ``version`` (and an optional ``source.image`` back-reference) is
    written.

    Parameters
    ----------
    version : str
        NGFF ``image-label`` schema version. Defaults to ``"0.4"`` to match
        the ``multiscales`` version written by this converter.
    source_image : str, optional
        Relative path to the intensity image this label set annotates,
        written as ``source.image`` when provided.
    """
    image_label: dict[str, Any] = {"version": version}
    if source_image:
        image_label["source"] = {"image": source_image}
    return image_label


def build_single_level_ome_metadata(
    *,
    image_name: str,
    n_channels: int,
    z_size: int,
    dtype: np.dtype,
    is_mask: bool,
    voxel_size_um: tuple[float, float, float] | None = None,
    channel_labels: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Build ``(multiscales, omero, image_label)`` for a single-resolution OME-Zarr.

    Produces a spec-compliant level-0 ``multiscales`` block — axes with
    physical units, a ``datasets`` entry carrying the required ``scale``
    ``coordinateTransformation``, plus ``name``/``type``/``metadata`` — and
    either an ``image-label`` block (masks) or an ``omero`` block (images).
    Shared by the single-file and time-combine conversion paths so every
    zarr they emit matches the NGFF profile written by the position path.

    Parameters
    ----------
    image_name : str
        Multiscales/omero name (typically the output zarr stem).
    n_channels : int
        Channel count, used to enumerate omero channels for images.
    z_size : int
        Z extent, used to centre ``omero.rdefs.defaultZ``.
    dtype : np.dtype
        Array dtype, used to set omero channel window ranges.
    is_mask : bool
        ``True`` writes an ``image-label`` block and no omero; ``False``
        writes omero channel metadata and no image-label.
    voxel_size_um : tuple, optional
        ``(z, y, x)`` voxel size in microns for the scale transform;
        defaults to unit scale when omitted.
    channel_labels : list[str], optional
        Per-channel labels for omero; defaults to ``C0..C{n-1}``.
    """
    if voxel_size_um is not None:
        z_um, y_um, x_um = voxel_size_um
        scale = [1.0, 1.0, float(z_um), float(y_um), float(x_um)]
    else:
        scale = [1.0, 1.0, 1.0, 1.0, 1.0]

    pyramid_type, pyramid_meta = build_pyramid_metadata(is_mask=is_mask)
    multiscales = [
        {
            "version": "0.4",
            "name": image_name,
            "type": pyramid_type,
            "metadata": pyramid_meta,
            "axes": [
                {"name": "t", "type": "time", "unit": "second"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": scale}]}],
        }
    ]

    if is_mask:
        if np.dtype(dtype).kind not in ("i", "u"):
            raise ValueError(
                f"Mask label images require an integer dtype; got dtype={np.dtype(dtype)}. "
                "Use an integer dtype such as uint16 or uint32."
            )
        return multiscales, None, build_image_label_metadata()

    # omero.channels must enumerate every channel on the array axis. Callers may
    # pass a single label (e.g. a channel token parsed from the filename) for a
    # multi-channel array; a short list would otherwise hide the extra channels
    # from readers that size the channel axis off this block.
    n_labels = max(int(n_channels), 1)
    supplied = channel_labels or []
    labels = [supplied[i] if i < len(supplied) else f"C{i}" for i in range(n_labels)]
    omero_channels = [build_omero_channel(label=str(lbl), dtype=dtype, index=idx) for idx, lbl in enumerate(labels)]
    omero = {
        "id": 1,
        "name": image_name,
        "version": "0.4",
        "channels": omero_channels,
        "rdefs": {"defaultT": 0, "defaultZ": int(z_size) // 2, "model": "color"},
    }
    return multiscales, omero, None


def build_bfs_provenance(
    *,
    pipeline_steps: list[str] | None = None,
    source_file: str | None = None,
    acquisition_date: str | None = None,
    instrument: str | None = None,
    objective: str | None = None,
    processing_date: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a BFS provenance block for ``attributes.ome.bfs``.

    The OME-Zarr spec permits additional keys under ``attributes``, so
    this block captures BFS-specific pipeline provenance: version,
    pipeline steps applied, source file, acquisition instrument, etc.
    Missing fields are omitted so the JSON stays compact.
    """
    from datetime import datetime  # noqa: PLC0415

    block: dict[str, Any] = {"version": _get_bfs_version()}
    if pipeline_steps:
        block["pipeline_steps"] = list(pipeline_steps)
    if source_file is not None:
        block["source_file"] = source_file
    if acquisition_date is not None:
        block["acquisition_date"] = acquisition_date
    if instrument is not None:
        block["instrument"] = instrument
    if objective is not None:
        block["objective"] = objective
    block["processing_date"] = processing_date or datetime.now(UTC).isoformat()
    if extra:
        for key, value in extra.items():
            if value is not None and key not in block:
                block[key] = value
    return block


def _source_exists(path_str: str) -> bool:
    """Existence check that understands remote (s3://, http(s)://) sources.

    Local paths use the cross-platform safe check; remote URLs are probed with
    fsspec (using the same storage options as the BioImage open) so that remote
    sources are not silently skipped the way a bare ``Path.exists()`` would.

    When a remote probe cannot be completed (e.g. transient network/credential
    error), this returns ``True`` so the caller still attempts extraction and
    surfaces a real error there, rather than masking it as "missing".
    """
    if not is_url_path(path_str):
        return safe_path_exists(path_str)

    try:
        import fsspec  # noqa: PLC0415

        fs_kwargs = get_bioimage_kwargs(path_str).get("fs_kwargs", {})
        fs, _, paths = fsspec.get_fs_token_paths(path_str, storage_options=fs_kwargs or None)
        return bool(fs.exists(paths[0]))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Remote existence probe failed for %s: %s", path_str, exc)
        return True


def _load_source_acquisition_metadata(
    source_path: str | None,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Pull rich per-channel + acquisition metadata from a source CZI or ND2.

    Returns ``(channel_metadata, acquisition_metadata)`` dicts ready to
    splice into OME-Zarr ``omero.channels[]`` and the ``bfs`` provenance
    block. Both values are ``None`` when the source is unsupported,
    missing, or unreadable — callers should fall back to defaults.

    Supported formats: ``.czi`` (Zeiss), ``.nd2`` (Nikon).
    """
    if not source_path:
        return None, None

    path_str = str(source_path)
    # get_file_extension, not .endswith: it strips the query string, so a
    # presigned URL ("https://host/plate.nd2?signature=...") still resolves to
    # "nd2" instead of silently returning (None, None) and losing acquisition
    # metadata for every remote source.
    source_ext = get_file_extension(path_str)

    if source_ext == "czi":
        return _load_czi_acquisition_metadata(path_str)
    elif source_ext == "nd2":
        return _load_nd2_acquisition_metadata(path_str)
    return None, None


def _load_czi_acquisition_metadata(
    path_str: str,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Extract acquisition metadata from a Zeiss CZI file."""
    if not _source_exists(path_str):
        logger.warning("Source image %s does not exist; skipping channel metadata", path_str)
        return None, None

    try:
        from bfs2.io.czi_channel_metadata import extract_czi_metadata  # noqa: PLC0415
    except ImportError as exc:
        logger.debug("czi_channel_metadata module unavailable: %s", exc)
        return None, None

    try:
        acq = extract_czi_metadata(path_str)
    except Exception as exc:
        logger.warning("Could not extract CZI channel metadata from %s: %s", path_str, exc)
        return None, None

    return _unpack_acquisition_metadata(acq)


def _load_nd2_acquisition_metadata(
    path_str: str,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Extract acquisition metadata from a Nikon ND2 file."""
    if not _source_exists(path_str):
        logger.warning("Source image %s does not exist; skipping channel metadata", path_str)
        return None, None

    try:
        from bfs2.io.nd2_channel_metadata import extract_nd2_metadata  # noqa: PLC0415
    except ImportError as exc:
        logger.debug("nd2_channel_metadata module unavailable: %s", exc)
        return None, None

    try:
        acq = extract_nd2_metadata(path_str)
    except Exception as exc:
        logger.warning("Could not extract ND2 channel metadata from %s: %s", path_str, exc)
        return None, None

    return _unpack_acquisition_metadata(acq)


def _unpack_acquisition_metadata(
    acq: Any,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Convert a *AcquisitionMetadata dataclass to the dicts the converter expects."""
    channel_meta = [ch.to_dict() for ch in acq.channels] if acq.channels else None
    acq_dict: dict[str, Any] = {}
    if acq.objective is not None:
        acq_dict["objective"] = acq.objective
    if acq.instrument is not None:
        acq_dict["instrument"] = acq.instrument
    if acq.acquisition_date is not None:
        acq_dict["acquisition_date"] = acq.acquisition_date
    return channel_meta, (acq_dict or None)


def write_ome_metadata(
    root: zarr.Group,
    multiscales: list[dict],
    omero: dict | None = None,
    *,
    bfs: dict[str, Any] | None = None,
    image_label: dict[str, Any] | None = None,
) -> None:
    """Write OME-NGFF metadata, using the correct format for v2 or v3.

    For Zarr v2 (NGFF 0.4): metadata is written as top-level attrs.
    For Zarr v3 (NGFF 0.5): metadata is wrapped under ``root.attrs["ome"]``
    with ``version = "0.5"`` and an optional ``bfs`` provenance block.

    Pass ``image_label`` to mark the group as an NGFF label image (masks);
    it is mutually exclusive with ``omero`` in practice — label images
    carry ``image-label`` instead of intensity-rendering channels.
    """
    fmt = _get_zarr_storage_format(root)

    if fmt >= 3:
        # NGFF 0.5: wrap under "ome" key, single version at top level.
        # Strip per-block "version" from multiscales and omero entries
        # since NGFF 0.5 uses a single ome.version instead.
        clean_multiscales = [{k: v for k, v in ms.items() if k != "version"} for ms in multiscales]
        ome_attrs: dict = {"version": "0.5", "multiscales": clean_multiscales}
        if omero is not None:
            omero_clean = {k: v for k, v in omero.items() if k != "version"}
            ome_attrs["omero"] = omero_clean
        if image_label is not None:
            # NGFF 0.5 uses a single top-level ome.version, so strip the
            # per-block version from image-label just like multiscales/omero.
            ome_attrs["image-label"] = {k: v for k, v in image_label.items() if k != "version"}
        if bfs is not None:
            ome_attrs["bfs"] = bfs
        root.attrs["ome"] = ome_attrs
    else:
        # NGFF 0.4: top-level attrs with per-block version
        root.attrs["multiscales"] = multiscales
        if omero is not None:
            root.attrs["omero"] = omero
        if image_label is not None:
            root.attrs["image-label"] = image_label
        if bfs is not None:
            root.attrs["bfs"] = bfs


def validate_ome_zarr_metadata(zarr_path: str) -> list[str]:
    """Validate OME-Zarr metadata completeness against NGFF 0.5 SHOULDs.

    Returns a list of warning strings for any missing or malformed fields.
    An empty list means the metadata is fully compliant with BFS 2.0's
    enriched OME-Zarr v0.5 profile (all MUST and SHOULD fields plus rich
    channel provenance).

    This is a best-effort structural check — it does not validate pixel
    data, dimension shapes, or dtype consistency.

    Parameters
    ----------
    zarr_path : str
        Path to the root ``.zarr`` directory.

    Returns
    -------
    list of str
        One warning per missing/invalid field. Empty if all checks pass.
    """
    warnings: list[str] = []

    try:
        group = zarr.open_group(zarr_path, mode="r")
    except Exception as exc:
        return [f"Could not open zarr group at {zarr_path}: {exc}"]

    try:
        attrs = dict(group.attrs)
    except Exception as exc:
        return [f"Could not read group attrs: {exc}"]

    fmt = _get_zarr_storage_format(group)

    if fmt >= 3:
        ome = attrs.get("ome")
        if not isinstance(ome, dict):
            return ["MUST: attributes.ome is missing or not a dict (Zarr v3 / NGFF 0.5)"]
        if ome.get("version") != "0.5":
            warnings.append(f"MUST: ome.version is {ome.get('version')!r}, expected '0.5'")
        multiscales = ome.get("multiscales")
        omero = ome.get("omero")
        bfs_block = ome.get("bfs")
        image_label = ome.get("image-label")
    else:
        multiscales = attrs.get("multiscales")
        omero = attrs.get("omero")
        bfs_block = attrs.get("bfs")
        image_label = attrs.get("image-label")

    if not isinstance(multiscales, list) or not multiscales:
        warnings.append("MUST: multiscales is missing or empty")
        return warnings

    ms0 = multiscales[0]
    axes = ms0.get("axes")
    if not isinstance(axes, list) or not (2 <= len(axes) <= 5):
        warnings.append("MUST: multiscales[0].axes must be a list of 2-5 entries")
    else:
        for ax in axes:
            if not isinstance(ax, dict) or "name" not in ax or "type" not in ax:
                warnings.append(f"MUST: axis entry missing name/type: {ax}")

    datasets = ms0.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        warnings.append("MUST: multiscales[0].datasets must be non-empty")
    else:
        n_axes = len(axes) if isinstance(axes, list) else 5
        for idx, ds in enumerate(datasets):
            if not isinstance(ds, dict) or "path" not in ds:
                warnings.append(f"MUST: datasets[{idx}] missing 'path'")
                continue
            cts = ds.get("coordinateTransformations")
            if not isinstance(cts, list) or not cts:
                warnings.append(f"MUST: datasets[{idx}].coordinateTransformations missing")
                continue
            scale_ct = next((ct for ct in cts if ct.get("type") == "scale"), None)
            if scale_ct is None:
                warnings.append(f"MUST: datasets[{idx}] missing a 'scale' transform")
            else:
                scale = scale_ct.get("scale")
                if not isinstance(scale, list) or len(scale) != n_axes:
                    warnings.append(
                        f"MUST: datasets[{idx}].scale length {len(scale) if isinstance(scale, list) else 'n/a'} "
                        f"does not match axes count {n_axes}"
                    )

    if "name" not in ms0:
        warnings.append("SHOULD: multiscales[0].name is missing")
    if "type" not in ms0:
        warnings.append("SHOULD: multiscales[0].type (downsampling method) is missing")
    if "metadata" not in ms0:
        warnings.append("SHOULD: multiscales[0].metadata (downsampling parameters) is missing")

    is_label_image = image_label is not None
    if is_label_image and not isinstance(image_label, dict):
        # A present-but-malformed image-label is the real schema problem;
        # report it rather than falling through to the missing-omero branch.
        warnings.append(f"MUST: image-label must be an object/dict, got {type(image_label).__name__}")
    elif isinstance(image_label, dict):
        # Label images (masks) carry ``image-label`` instead of ``omero``;
        # validate the label block rather than requiring channel display info.
        # NGFF 0.4 (Zarr v2) carries a per-block version; NGFF 0.5 (Zarr v3)
        # uses the single top-level ome.version instead, so the per-block
        # version is intentionally absent there.
        if fmt < 3 and "version" not in image_label:
            warnings.append("SHOULD: image-label.version is missing")
        source = image_label.get("source")
        if source is not None and (not isinstance(source, dict) or not isinstance(source.get("image"), str)):
            warnings.append(f"MUST: image-label.source must be a dict with a string 'image', got {source!r}")
        if isinstance(omero, dict):
            warnings.append("INFO: image-label group also has an omero block (labels need no channel display info)")
    elif isinstance(omero, dict):
        channels = omero.get("channels")
        if not isinstance(channels, list) or not channels:
            warnings.append("SHOULD: omero.channels is missing or empty")
        else:
            for idx, ch in enumerate(channels):
                color = ch.get("color")
                if not isinstance(color, str) or len(color) != 6:
                    warnings.append(f"MUST: omero.channels[{idx}].color must be 6-char hex, got {color!r}")
                window = ch.get("window")
                if not isinstance(window, dict) or not all(k in window for k in ("min", "max", "start", "end")):
                    warnings.append(f"MUST: omero.channels[{idx}].window must have min/max/start/end")
        rdefs = omero.get("rdefs")
        if not isinstance(rdefs, dict):
            warnings.append("SHOULD: omero.rdefs is missing")
    else:
        warnings.append("SHOULD: omero block is missing (channel display info)")

    if bfs_block is None:
        warnings.append("INFO: bfs provenance block is missing (BFS 2.0 reproducibility)")

    # Verify each resolution level's zarr.json has dimension_names that
    # match the multiscales axes. Only applicable to Zarr v3.
    if fmt >= 3 and isinstance(datasets, list) and isinstance(axes, list):
        axis_names = [ax["name"] for ax in axes if isinstance(ax, dict) and "name" in ax]
        for ds in datasets:
            path = ds.get("path") if isinstance(ds, dict) else None
            if not path:
                continue
            try:
                arr = group[path]
            except KeyError:
                warnings.append(f"MUST: level '{path}' is not a zarr array")
                continue
            dim_names = getattr(arr.metadata, "dimension_names", None)
            if dim_names is None:
                warnings.append(f"MUST: level '{path}' zarr.json missing dimension_names")
            elif list(dim_names) != axis_names:
                warnings.append(
                    f"MUST: level '{path}' dimension_names {list(dim_names)} do not match multiscales axes {axis_names}"
                )

    return warnings


def open_zarr_group(
    out_path: str,
    overwrite: bool,
    zarr_format: int | None = 2,
) -> zarr.Group:
    """
    Open/create a Zarr group with v2/v3 compatibility.

    For zarr_format=2: Creates .zattrs/.zgroup files (napari compatible)
    For zarr_format=3: Creates zarr.json files (newer spec)

    Uses LocalStore with explicit zarr_format for zarr-python 3.x to ensure
    proper v2 file creation (.zattrs instead of zarr.json).
    """
    if overwrite and os.path.exists(out_path):
        shutil.rmtree(out_path)

    fmt = zarr_format if zarr_format is not None else 2

    # Detect zarr-python library version
    zarr_lib_version = getattr(zarr, "__version__", "2.0.0")
    is_zarr_lib_v3 = zarr_lib_version.startswith("3")

    logger.info(f"Creating Zarr group: format={fmt}, zarr-python={zarr_lib_version}")

    if fmt == 2:
        # Force Zarr v2 format (.zattrs/.zgroup files)
        # Use NestedDirectoryStore for "/" dimension separator (required by ome-zarr reader)
        if is_zarr_lib_v3:
            # zarr-python 3.x: use LocalStore with explicit zarr_format=2
            try:
                from zarr.storage import LocalStore

                store = LocalStore(out_path)
                grp = zarr.open_group(store=store, mode="w", zarr_format=2)
                logger.info(f"Created Zarr v2 group using LocalStore at {out_path}")
            except (ImportError, TypeError) as e:
                # Fallback: try direct open_group with zarr_format
                logger.warning(f"LocalStore approach failed ({e}), trying direct open_group")
                try:
                    grp = zarr.open_group(out_path, mode="w", zarr_format=2)
                except TypeError:
                    # Last resort: basic open_group
                    grp = zarr.open_group(out_path, mode="w")
        else:
            # zarr-python 2.x: use NestedDirectoryStore for "/" dimension separator
            # This is required for ome-zarr reader compatibility (expects nested chunks)
            try:
                from zarr.storage import NestedDirectoryStore

                store = NestedDirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
                logger.info(f"Created Zarr v2 group using NestedDirectoryStore at {out_path}")
            except ImportError:
                # Fallback to DirectoryStore (uses "." separator)
                from zarr.storage import DirectoryStore

                store = DirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
                logger.warning(f"NestedDirectoryStore not available, using DirectoryStore at {out_path}")
    else:
        # Zarr v3 format (zarr.json files)
        if is_zarr_lib_v3:
            try:
                from zarr.storage import LocalStore

                store = LocalStore(out_path)
                grp = zarr.open_group(store=store, mode="w", zarr_format=3)
                logger.info(f"Created Zarr v3 group using LocalStore at {out_path}")
            except (ImportError, TypeError):
                grp = zarr.open_group(out_path, mode="w", zarr_format=3)
        else:
            # zarr-python 2.x doesn't support v3 format, fall back to v2 with nested structure
            logger.warning("zarr-python 2.x doesn't support Zarr v3 format, using v2")
            try:
                from zarr.storage import NestedDirectoryStore

                store = NestedDirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
            except ImportError:
                from zarr.storage import DirectoryStore

                store = DirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)

    return grp


def create_zarr_array(
    root: zarr.Group,
    name: str,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    dtype: np.dtype,
    clevel: int,
    compression_backend: str = "blosc",
    nvcomp_device_ids: list[int] | None = None,
    dimension_names: list[str] | None = None,
    shards: tuple[int, ...] | None = None,
) -> zarr.Array:
    """
    Create a compressed array under the Zarr group.

    Compatible with both Zarr 2.x and 3.x APIs.
    The array inherits the zarr_format from its parent group.

    Parameters
    ----------
    shards : tuple, optional
        Shard shape for zarr v3 sharding (requires zarr-python 3.x and zarr v3 format).
        When provided, ``chunks`` becomes the inner chunk shape within each shard.
    """
    # Detect zarr-python library version
    zarr_lib_version = getattr(zarr, "__version__", "2.0.0")
    is_zarr_lib_v3 = zarr_lib_version.startswith("3")

    # Determine zarr storage format from group metadata
    # In zarr-python 3.x, groups have a metadata.zarr_format attribute
    zarr_storage_format = 2  # default
    if is_zarr_lib_v3:
        try:
            zarr_storage_format = root.metadata.zarr_format
        except AttributeError:
            pass

    logger.debug(
        "Creating array '%s': zarr-python=%s, storage_format=%s, compression_backend=%s",
        name,
        zarr_lib_version,
        zarr_storage_format,
        compression_backend,
    )

    compression_backend = str(compression_backend or "blosc").strip().lower()

    def _build_v2_compressor():
        if clevel <= 0:
            return None
        if compression_backend == "nvcomp":
            if HAVE_NVCOMP:
                return NvcompZstdCompat(
                    level=max(1, int(clevel)),
                    device_ids=nvcomp_device_ids,
                )
            if HAVE_ZSTANDARD:
                logger.warning(
                    "nvCOMP requested but nvidia-nvcomp is NOT installed. "
                    "Falling back to multi-threaded CPU Zstd (zstandard)."
                )
                return MultiThreadZstdCodec(level=max(1, int(clevel)), threads=0)
            logger.warning(
                "nvCOMP requested but nvidia-nvcomp is NOT installed. "
                "Falling back to CPU Blosc Zstd — expect much slower writes, "
                "especially with large chunks (NVMe mode). "
                "Install nvidia-nvcomp or zstandard for better performance."
            )
        if HAVE_ZSTANDARD:
            return MultiThreadZstdCodec(level=int(clevel), threads=0)
        return numcodecs.Blosc(
            cname="zstd",
            clevel=int(clevel),
            shuffle=numcodecs.Blosc.BITSHUFFLE,
        )

    if is_zarr_lib_v3:
        if zarr_storage_format == 2:
            compressor = _build_v2_compressor()

            # Use "/" dimension separator for ome-zarr reader compatibility
            # In zarr-python 3.x, this is set via chunk_key_encoding
            return root.create_array(
                name,
                shape=shape,
                chunks=chunks,
                dtype=dtype,
                compressor=compressor,
                overwrite=True,
                chunk_key_encoding={"name": "v2", "separator": "/"},
            )
        else:
            # Zarr v3 storage format: use zarr.codecs
            # Use ZstdCodec (raw zstd frames) so that nvcomp GPU-compressed
            # output is byte-compatible with direct chunk file writes.
            if clevel > 0:
                from zarr.codecs import ZstdCodec

                compressors = [ZstdCodec(level=int(clevel))]
            else:
                compressors = None

            if shards is not None:
                # Zarr v3 sharding: chunks = inner chunk shape, shards = outer
                # shard shape, expressed with create_array's own ``shards=``.
                #
                # This used to hand-build a ShardingCodec and pass it as
                # ``codecs=[...]``, which Group.create_array does not accept —
                # every sharded create raised TypeError, logged "ShardingCodec
                # unavailable" and silently fell through to the unsharded path
                # below, so the whole feature was inert. It was also an invalid
                # pipeline: ZstdCodec is bytes-to-bytes and the inner codec list
                # needs an array-to-bytes serializer (BytesCodec) ahead of it.
                # The native argument builds both correctly — zarr emits
                # ``sharding_indexed`` with inner codecs ``[bytes, zstd]``.
                try:
                    kwargs = {
                        "shape": shape,
                        "chunks": chunks,  # inner chunk shape
                        "shards": shards,  # outer shard shape
                        "dtype": dtype,
                        "compressors": compressors,
                        "overwrite": True,
                    }
                    if dimension_names:
                        kwargs["dimension_names"] = dimension_names
                    return root.create_array(name, **kwargs)
                except Exception as e:
                    logger.warning("Sharded array creation failed (%s), falling back to plain chunking", e)

            kwargs = {"shape": shape, "chunks": chunks, "dtype": dtype, "compressors": compressors, "overwrite": True}
            if dimension_names:
                kwargs["dimension_names"] = dimension_names
            return root.create_array(name, **kwargs)
    else:
        compressor = _build_v2_compressor()

        # Check if it's Zarr 2.x (has create_dataset) or 3.x (has create_array)
        root_type = type(root).__module__ + "." + type(root).__name__

        if "hierarchy" in root_type:
            return root.create_dataset(
                name, shape=shape, chunks=chunks, dtype=dtype, compressor=compressor, overwrite=True
            )
        else:
            return root.create_array(
                name, shape=shape, chunks=chunks, dtype=dtype, compressor=compressor, overwrite=True
            )


# A rename can transiently fail with PermissionError [WinError 32] on Windows while an
# AV scanner or the search indexer holds a handle inside the tree — bfs2/visualization/ipc.py
# carries the same incident on its heartbeat files. Waiting it out costs two seconds;
# not waiting it out costs the whole conversion.
_PUBLISH_RETRIES = 5
_PUBLISH_BACKOFF_S = 0.2

# Dropped into a staging tree that holds complete data a publish did not finish
# moving. Such a tree is kept on purpose, so the reaper below has to be able to
# tell it apart from the debris of a hard kill, which it deletes.
_PUBLISH_FAILED_MARKER = "PUBLISH-FAILED.txt"


class PublishError(RuntimeError):
    """A finished store could not be renamed onto its published path.

    Distinct from a conversion failure because the data survives: the staged
    store is complete and is deliberately left on disk, so the remedy is to move
    it, not to reconvert.
    """


def _new_staging_dir(final_path: Path) -> Path:
    """Create a fresh dot-prefixed staging directory beside ``final_path``."""
    staging_dir = final_path.parent / f".{final_path.stem}{ZARR_STAGING_MARKER}{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    return staging_dir


def _publish_staged_store(staged: Path, final: Path) -> None:
    """Move a finished store out of staging onto its published path.

    Follows the repo's established atomic-commit pattern: ``os.replace`` through
    ``win_safe_path`` on both operands, as in ``_commit_atomic_outputs``
    (bfs2/preprocessing/orchestrator.py), plus the bounded ``PermissionError``
    retry from ``_atomic_write_json`` (bfs2/visualization/ipc.py).

    A store already sitting at ``final`` is *displaced*, not deleted: it is
    renamed into a staging tree of its own, and only removed once the publish has
    actually succeeded. Deleting it first would mean an ``rmtree`` that completes
    and an ``os.replace`` that then fails destroys a good store and publishes
    nothing — the previous output has to survive a failed replacement.

    Raises ``PublishError`` naming the staged directory when the publish cannot
    be completed; the caller keeps that directory, so the conversion is
    recoverable by hand and does not have to be rerun.
    """
    last_exc: OSError | None = None
    stranded: Path | None = None
    for attempt in range(_PUBLISH_RETRIES):
        displaced: Path | None = None
        try:
            # Long-path-safe on both operands, like every other filesystem call
            # here: a >250-char destination would otherwise probe as missing and
            # then fail the rename because it was there all along.
            if safe_path_exists(final):
                displaced = _new_staging_dir(final)
                # Marked *before* the rename, not after a failed restore: a hard
                # kill in between leaves the previous store as the only copy of
                # that data, and an unmarked staging tree is exactly what
                # _reap_stale_staging_trees deletes.
                _keep_staging_tree(
                    displaced,
                    f"This is the OME-Zarr store that was published at {final}. It was moved aside while a "
                    f"replacement was renamed in. If {final} is missing or wrong, move "
                    f"{displaced / final.name} back to {final}.",
                )
                os.replace(win_safe_path(final), win_safe_path(displaced / final.name))
            os.replace(win_safe_path(staged), win_safe_path(final))
        except OSError as exc:
            last_exc = exc
            if displaced is not None:
                stranded = _restore_displaced_store(displaced, final)
            # Only a transient lock is worth waiting out; a cross-device link, a
            # full disk or a bad path will not fix itself in two seconds.
            if not isinstance(exc, PermissionError) or attempt == _PUBLISH_RETRIES - 1:
                break
            time.sleep(_PUBLISH_BACKOFF_S * (attempt + 1))
        else:
            if displaced is not None:
                shutil.rmtree(displaced, ignore_errors=True)
            if stranded is not None:
                logger.warning(
                    "Published %s, but an earlier attempt could not put the previous store back; it is kept at %s",
                    final,
                    stranded,
                )
            return

    stranded_note = ""
    if stranded is not None:
        stranded_note = f" The output that was already there could not be put back either and is at {stranded}."
    raise PublishError(
        f"OME-Zarr conversion of {final.name} finished but could not be published to {final}: {last_exc}. "
        f"The completed store is kept at {staged} — nothing needs reconverting. Move that directory to "
        f"{final} once whatever holds the path open (antivirus, an open viewer, Explorer) has released it."
        f"{stranded_note}"
    ) from last_exc


def _restore_displaced_store(displaced: Path, final: Path) -> Path | None:
    """Put a displaced previous store back at ``final``; return where it is if that fails.

    A failed publish has to leave the destination exactly as it found it. When even
    the restore fails the previous store is still the only copy of that data, so the
    tree keeps it — already marked, so the reaper will not delete it.
    """
    if safe_path_exists(final):
        # The displacing rename never happened, so this tree is empty.
        shutil.rmtree(displaced, ignore_errors=True)
        return None
    try:
        os.replace(win_safe_path(displaced / final.name), win_safe_path(final))
    except OSError:
        return displaced
    shutil.rmtree(displaced, ignore_errors=True)
    return None


def _keep_staging_tree(staging_dir: Path, note: str) -> None:
    """Write the note that records why a staging tree is on disk, and keeps it there."""
    try:
        (staging_dir / _PUBLISH_FAILED_MARKER).write_text(
            f"{note}\nBFS2 will not delete this directory on a later run while this file is present.\n",
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover - the store matters, the note does not
        logger.warning("Could not write %s into %s: %s", _PUBLISH_FAILED_MARKER, staging_dir, exc)


def _reap_stale_staging_trees(final_path: Path) -> None:
    """Delete staging trees an earlier run abandoned for this same store.

    ``_staged_store`` removes its directory only when the conversion failed or the
    publish succeeded, so a hard kill leaves ``.<stem>.zarr.incomplete-<hex8>`` on
    disk and every retry mints a fresh uuid beside it — one full-size partial store
    per attempt until somebody notices the free space.

    Scoped to the store about to be staged rather than sweeping the whole output
    directory: a directory-wide sweep would delete the *live* staging tree of a
    conversion another process is running into the same output directory. Two runs
    writing the same store already conflict over the published path, so claiming
    that store's abandoned trees here costs nothing.

    A tree holding complete data a publish did not finish moving carries
    ``_PUBLISH_FAILED_MARKER`` and is left alone — deleting it is exactly the data
    loss the publish path exists to avoid.
    """
    prefix = f".{final_path.stem}{ZARR_STAGING_MARKER}"
    try:
        entries = list(final_path.parent.iterdir())
    except OSError:
        return

    for entry in entries:
        if not entry.name.startswith(prefix) or not is_zarr_staging_path(entry.name) or not entry.is_dir():
            continue
        if (entry / _PUBLISH_FAILED_MARKER).exists():
            logger.warning("Keeping unpublished OME-Zarr store at %s (see %s)", entry, _PUBLISH_FAILED_MARKER)
            continue
        logger.info("Removing OME-Zarr staging tree abandoned by an earlier run: %s", entry)
        shutil.rmtree(entry, ignore_errors=True)


@contextmanager
def _staged_store(final_path: Path) -> Iterator[Path]:
    """Build an OME-Zarr store beside its destination and publish it with one rename.

    A conversion that died partway used to leave a readable-looking store at the
    published path whose unwritten chunks read back as the fill value — zeros —
    and every ``exists()`` guard downstream then treated that wreck as a
    finished output. The staging directory is a sibling of the destination so
    the publish is a same-filesystem rename, and it is dot-prefixed and marked
    incomplete so a tree left behind by a hard kill is never picked up as a
    position folder or reported as a real output. The staged store keeps the
    final file name because ``out_path.stem`` names the image in the OME
    metadata.

    A failed conversion's staging tree is removed. A conversion that *succeeded*
    and failed only to publish is kept: it is complete and correct, and deleting
    it would throw away the entire run over a transient file lock.
    """
    _reap_stale_staging_trees(final_path)
    staging_dir = _new_staging_dir(final_path)
    staged = staging_dir / final_path.name

    converted = False
    published = False
    try:
        yield staged
        converted = True
        _publish_staged_store(staged, final_path)
        published = True
    finally:
        if published or not converted:
            shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            _keep_staging_tree(
                staging_dir,
                f"This OME-Zarr store finished converting but could not be published to {final_path}. "
                f"The data is complete — move {staged} to {final_path} by hand.",
            )


def write_omezarr(
    darr: da.Array,
    out_path: str,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    threads: int,
    overwrite: bool = False,
    channel_label: str | None = None,
    zarr_format: int | None = None,
    nvcomp_device_ids: list[int] | None = None,
    is_mask: bool = False,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> None:
    """
    Write (t,c,z,y,x) dask array to OME-Zarr format.

    Parameters
    ----------
    darr : da.Array
        5D dask array in (T, C, Z, Y, X) order
    out_path : str
        Output path for .zarr directory
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Blosc compression level (0=none, 1-5)
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of Dask threads
    overwrite : bool
        Whether to overwrite existing
    channel_label : str, optional
        Channel label for OMERO metadata
    zarr_format : int, optional
        Zarr version (2 or 3), default 2
    """
    root = open_zarr_group(out_path, overwrite=overwrite, zarr_format=zarr_format)
    # nvcomp handles its own threading; for CPU Blosc, use 4 threads per chunk
    # so large chunks (NVMe mode) don't bottleneck on single-threaded compression.
    blosc_thr = 1 if (compression_backend == "nvcomp" and HAVE_NVCOMP) else 4
    _configure_thread_env(blosc_threads=blosc_thr)

    chunks_eff = resolve_chunk_shape(
        darr.shape,
        np.dtype(darr.dtype),
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
    )

    darr = darr.rechunk(chunks_eff)

    zds = create_zarr_array(
        root,
        "0",
        shape=darr.shape,
        chunks=chunks_eff,
        dtype=darr.dtype,
        clevel=clevel,
        compression_backend=compression_backend,
        nvcomp_device_ids=nvcomp_device_ids,
        dimension_names=["t", "c", "z", "y", "x"],
    )

    _store_dask_array(darr, zds, threads=threads)

    # OME-NGFF metadata (spec-compliant, mask-aware) — masks get image-label,
    # images get omero; both carry a scale coordinateTransformation.
    z_size = int(darr.shape[2]) if darr.ndim >= 3 else 1
    n_channels = int(darr.shape[1]) if darr.ndim >= 2 else 1
    multiscales, omero, image_label = build_single_level_ome_metadata(
        image_name=Path(out_path).stem,
        n_channels=n_channels,
        z_size=z_size,
        dtype=np.dtype(darr.dtype),
        is_mask=is_mask,
        voxel_size_um=voxel_size_um,
        channel_labels=[str(channel_label)] if (channel_label is not None and not is_mask) else None,
    )
    write_ome_metadata(root, multiscales, omero, image_label=image_label)

    try:
        zarr.consolidate_metadata(root)
    except Exception:
        pass


# =============================================================================
# MAIN CONVERSION FUNCTIONS
# =============================================================================


def convert_single_file(
    in_path: str,
    out_dir: str,
    chunk_mode: str = "fixed",
    xy_chunk: int = 1024,
    z_chunk: int = 64,
    clevel: int = 1,
    compression_backend: str = "blosc",
    nvcomp_device: int | None = None,
    threads: int = 8,
    channels: list[int] | None = None,
    times: list[int] | None = None,
    dtype: str | None = None,
    overwrite: bool = False,
    channel_token: str | None = None,
    zarr_format: int | None = 2,
    is_mask: bool = False,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> Path:
    """
    Convert a single TIFF/ND2/CZI file to OME-Zarr.

    Parameters
    ----------
    in_path : str
        Input file path
    out_dir : str
        Output directory
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Compression level
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of compression threads
    channels : list[int], optional
        Channel indices to extract
    times : list[int], optional
        Timepoint indices to extract
    dtype : str, optional
        Force output dtype
    overwrite : bool
        Overwrite existing output
    channel_token : str, optional
        Channel label for filename and metadata
    zarr_format : int, optional
        Zarr version (2 or 3)

    Returns
    -------
    Path
        Output zarr path
    """
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)

    # Build output path
    stem = Path(in_path).stem
    out_name = f"{stem}.zarr" if not channel_token else f"{stem}_C{channel_token}.zarr"
    out_path = Path(out_dir) / out_name

    # overwrite=False means "leave what is already there" — the contract the
    # position route (`SKIPPED (exists)`) and _concatenate_timepoint_zarrs both
    # honour. This route rebuilt regardless, because open_zarr_group opens
    # mode="w" whatever the flag says, and staging then made that rebuild cost a
    # second full copy on disk beside the store it was about to replace. Decided
    # before the source is opened so a skip does not first read the whole file,
    # and through safe_path_exists so a >250-char destination does not probe as
    # missing and get silently rebuilt (the publish uses the same helper).
    if safe_path_exists(out_path) and not overwrite:
        logger.info("OME-Zarr output already exists, skipping (overwrite=False): %s", out_path)
        return out_path

    # Load file
    # ND2 no longer needs bioio here -- bioimage_to_dask reads it with
    # RemoteND2Reader -- so don't let a missing bioio send it to tiff_to_dask.
    # Extension via get_file_extension so a presigned URL's query string does
    # not hide it (same reason as in bioimage_to_dask). Everything else that is
    # not a TIFF goes through BioImage too; tiff_to_dask is the faster direct
    # path for the TIFF family, and get_file_extension collapses .ome.tiff to
    # "tiff" so the whole family is caught by the one check.
    source_ext = get_file_extension(in_path)
    if source_ext == "czi":
        # pylibczirw (LGPLv3), not bioio-czi (GPL-3.0, opt-in `[czi]` extra) -- and
        # not merely for licensing: BioImage hands back UPPERCASE dims ('T','C',...)
        # which ensure_axes_order rejects, so this path raised
        # "ValueError: axes don't match array" for every CZI (#590).
        darr, dims = czi_to_dask(in_path)
    elif source_ext == "nd2" or (
        HAVE_BIOIO
        and source_ext not in ("tif", "tiff")
        # The registry matches whole suffixes, so give it the path with the
        # query string stripped rather than the last dot-token.
        and is_supported_image_path(in_path.split("?")[0])
    ):
        # Same actionable failure as extract_metadata: a plugin-backed format
        # whose extra is not installed should name the pip target rather than
        # fail inside BioImage with a generic "no reader found". Native formats
        # (ND2, CZI, TIFF) short-circuit to None, so this never fires for them.
        plugin_hint = missing_plugin_hint(in_path)
        if plugin_hint:
            raise ImportError(plugin_hint)
        darr, dims = bioimage_to_dask(in_path)
    else:
        darr, dims = tiff_to_dask(in_path)

    # Subset and reorder
    darr = subset_axes(darr, dims, channels=channels, times=times)
    darr = ensure_axes_order(darr, dims)

    # Coerce dtype
    if dtype is not None:
        darr = darr.astype(np.dtype(dtype), copy=False)

    # Same staging/atomic-publish treatment as the position-folder path: a
    # write_omezarr that dies partway (unreadable source block, full disk, GPU
    # fault) otherwise leaves a store at out_path whose unwritten planes read
    # back as zeros. This is convert_folder's per-file branch — reached with
    # preserve_structure=False, or whenever _find_position_subfolders finds
    # nothing — and it also builds the per-timepoint stores that
    # _concatenate_timepoint_zarrs stacks.
    with _staged_store(out_path) as staged:
        write_omezarr(
            darr=darr,
            out_path=str(staged),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            overwrite=overwrite,
            channel_label=channel_token,
            zarr_format=zarr_format,
            is_mask=is_mask,
            voxel_size_um=voxel_size_um,
        )

    return out_path


def _convert_file_worker(
    in_path: str,
    out_dir: str,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_device: int | None,
    threads: int,
    chan_sel: list[int] | None,
    time_sel: list[int] | None,
    dtype: str | None,
    overwrite: bool,
    chan_re: re.Pattern | None,
    zarr_format: int | None,
    is_mask: bool = False,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> str | None:
    """
    Worker function for parallel file conversion.

    Returns error message string or None on success.
    """
    _configure_thread_env(blosc_threads=1)
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)

    try:
        # Extract channel token from filename
        token = None
        if chan_re is not None:
            m = chan_re.search(os.path.basename(in_path))
            token = m.group(1) if m else None

        convert_single_file(
            in_path=in_path,
            out_dir=out_dir,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_device=nvcomp_device,
            threads=threads,
            channels=chan_sel,
            times=time_sel,
            dtype=dtype,
            overwrite=overwrite,
            channel_token=token,
            zarr_format=zarr_format,
            is_mask=is_mask,
            voxel_size_um=voxel_size_um,
        )
        return None

    except Exception as e:
        return f"[SKIP] {in_path}: {e}"


def convert_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    patterns: str = DEFAULT_INPUT_PATTERN_STR,
    recurse: bool = True,
    channels: str | None = None,
    times: str | None = None,
    channel_regex: str = CHANNEL_REGEX_LAST,
    chunk_mode: str = "fixed",
    xy_chunk: int = 1024,
    z_chunk: int = 64,
    clevel: int = 1,
    compression_backend: str = "blosc",
    nvcomp_devices: str | list[int] | tuple[int, ...] | None = None,
    threads: int = 8,
    workers: int = 1,
    prefetch_readers: int = 4,
    gpu_batch_size: int = 0,
    combine_time: bool = True,
    time_regex: str = r"_T(\d+)",
    dtype: str | None = None,
    overwrite: bool = False,
    zarr_format: int | None = 2,
    preserve_structure: bool = True,
    selected_subdirs: list[str] | None = None,
    channel_name_map: dict[int, str] | None = None,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    layer_name_prefix: str | None = None,
    include_position_in_prefix: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
    output_callback: Callable[[str], None] | None = None,
    pyramid_levels: int = 0,
    is_mask: bool = False,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    source_image_path: str | None = None,
    pipeline_steps: list[str] | None = None,
) -> ConvertFolderSummary:
    """
    Convert all matching files in a folder to OME-Zarr.

    Handles BFS2 project structure where TIFF files are organized by position:
    - Raw/Position_S0/*.tif -> ZarrOut/Raw/Position_S0.zarr
    - FixedOffsetCorrected/Position_S0/*.tif -> ZarrOut/FixedOffsetCorrected/Position_S0.zarr

    Each position subfolder becomes a single OME-Zarr with all channels and timepoints.

    Parameters
    ----------
    input_dir : str or Path
        Input directory to scan (e.g., project/Raw)
    output_dir : str or Path
        Output directory for zarr files
    patterns : str
        Comma-separated glob patterns for files
    recurse : bool
        Recursively scan subdirectories
    channels : str, optional
        Channel indices ('0,2' or '0-3' or 'all')
    times : str, optional
        Time indices ('0' or '0,5-7' or 'all')
    channel_regex : str
        Regex to extract channel index from filename. Defaults to
        CHANNEL_REGEX_LAST, which selects the final channel token so a
        row-C plate well (_C11_) is not read as the channel.
    xy_chunk : int
        XY chunk size
    z_chunk : int
        Z chunk size
    clevel : int
        Compression level (0-5)
    threads : int
        Threads per worker
    workers : int
        Parallel processes
    combine_time : bool
        Combine timepoints into single zarr (default True for timelapse)
    time_regex : str
        Regex to extract timepoint from filename
    dtype : str, optional
        Force output dtype
    overwrite : bool
        Overwrite existing outputs
    zarr_format : int, optional
        Zarr version
    preserve_structure : bool
        Preserve position subfolder structure (each subfolder -> one zarr)
    selected_subdirs : list[str], optional
        Restrict conversion to a subset of immediate position subfolders.
    voxel_xy_um : float, optional
        XY voxel size in microns (from metadata/processing_parameters.csv)
    voxel_z_um : float, optional
        Z voxel size in microns (from metadata/processing_parameters.csv)
    progress_callback : callable, optional
        Progress callback: fn(current, total, message)
    output_callback : callable, optional
        Output callback: fn(message)

    Returns
    -------
    dict
        Conversion summary with stats
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _configure_thread_env(blosc_threads=1)

    normalized_nvcomp_devices = _normalize_nvcomp_devices(nvcomp_devices)
    if compression_backend == "nvcomp":
        _set_nvcomp_device(normalized_nvcomp_devices[0])
        if output_callback and workers <= 1:
            output_callback(
                "WARNING: nvCOMP is currently single-process per conversion. "
                "With workers <= 1, compression will use one GPU."
            )

    # Build voxel size tuple (z, y, x) - warn if not provided
    if voxel_xy_um is None or voxel_z_um is None:
        logger.warning(
            "Voxel sizes not provided - OME-Zarr will lack proper scale metadata. "
            "Set voxel_xy_um and voxel_z_um from processing_parameters.csv."
        )
        voxel_size_um = None
    else:
        voxel_size_um = (voxel_z_um, voxel_xy_um, voxel_xy_um)  # z, y, x

    # Extract rich per-channel metadata from the source CZI (if one is
    # supplied and accessible). This populates excitation/emission
    # wavelengths, fluorophores, exposure, detector gain, laser power,
    # pinhole and acquisition context used by the OME-Zarr writer.
    channel_metadata, acquisition_metadata = _load_source_acquisition_metadata(source_image_path)

    # Parse selections
    chan_list = parse_index_list(channels)
    time_list = parse_index_list(times)

    # Check for position subfolders (BFS2 structure)
    position_dirs = _find_position_subfolders(input_dir, patterns, selected_subdirs=selected_subdirs)

    if position_dirs and preserve_structure:
        # Process each position subfolder as a single zarr
        return _convert_position_folders(
            position_dirs=position_dirs,
            input_dir=input_dir,
            output_dir=output_dir,
            patterns=patterns,
            chan_list=chan_list,
            time_list=time_list,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_devices=normalized_nvcomp_devices,
            threads=threads,
            workers=workers,
            prefetch_readers=prefetch_readers,
            gpu_batch_size=gpu_batch_size,
            channel_regex=channel_regex,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            channel_name_map=channel_name_map,
            voxel_size_um=voxel_size_um,
            progress_callback=progress_callback,
            output_callback=output_callback,
            layer_name_prefix=layer_name_prefix,
            include_position_in_prefix=include_position_in_prefix,
            pyramid_levels=pyramid_levels,
            is_mask=is_mask,
            enable_sharding=enable_sharding,
            shard_z_blocks=shard_z_blocks,
            source_image_path=source_image_path,
            pipeline_steps=pipeline_steps,
            channel_metadata=channel_metadata,
            acquisition_metadata=acquisition_metadata,
        )

    # Fallback: collect all files and process
    files = _collect_files(input_dir, patterns, recurse)
    if not files:
        msg = f"No matching files found in {input_dir}"
        logger.warning(msg)
        if output_callback:
            output_callback(f"WARNING: {msg}")
        return {"status": "no_files", "total": 0}

    chan_re = re.compile(channel_regex) if channel_regex else None

    total_files = len(files)
    success_count = 0
    failed_files = []

    if output_callback:
        output_callback(f"Found {total_files} files to convert")
        if compression_backend == "nvcomp" and total_files < 2:
            output_callback("WARNING: Only one file task is available, so nvCOMP compression will only use one GPU.")

    # Handle timelapse combination mode
    if combine_time:
        return _convert_with_time_combine(
            files=files,
            output_dir=output_dir,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_devices=normalized_nvcomp_devices,
            threads=threads,
            workers=workers,
            chan_list=chan_list,
            time_list=time_list,
            chan_re=chan_re,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            progress_callback=progress_callback,
            output_callback=output_callback,
            pyramid_levels=pyramid_levels,
            is_mask=is_mask,
            enable_sharding=enable_sharding,
            shard_z_blocks=shard_z_blocks,
            voxel_size_um=voxel_size_um,
        )

    # Standard conversion (one zarr per file)
    if workers <= 1:
        # Sequential
        for idx, f in enumerate(files, start=1):
            if progress_callback:
                progress_callback(idx, total_files, f"Converting {Path(f).name}")
            if output_callback:
                output_callback(f"[{idx}/{total_files}] Converting: {Path(f).name}")

            try:
                token = _extract_channel_token(f, chan_re)
                convert_single_file(
                    in_path=f,
                    out_dir=str(output_dir),
                    chunk_mode=chunk_mode,
                    xy_chunk=xy_chunk,
                    z_chunk=z_chunk,
                    clevel=clevel,
                    compression_backend=compression_backend,
                    nvcomp_device=normalized_nvcomp_devices[0],
                    threads=threads,
                    channels=chan_list,
                    times=time_list,
                    dtype=dtype,
                    overwrite=overwrite,
                    channel_token=token,
                    zarr_format=zarr_format,
                    is_mask=is_mask,
                    voxel_size_um=voxel_size_um,
                )
                success_count += 1
                if output_callback:
                    output_callback("  SUCCESS")
            except Exception as e:
                failed_files.append((f, str(e)))
                if output_callback:
                    output_callback(f"  FAILED: {e}")
                logger.error(f"Failed to convert {f}: {e}")
    else:
        # Parallel
        convert_func = partial(
            _convert_file_worker,
            out_dir=str(output_dir),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            chan_sel=chan_list,
            time_sel=time_list,
            dtype=dtype,
            overwrite=overwrite,
            chan_re=chan_re,
            zarr_format=zarr_format,
            is_mask=is_mask,
            voxel_size_um=voxel_size_um,
        )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, f in enumerate(files):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = normalized_nvcomp_devices[idx % len(normalized_nvcomp_devices)]
                future = executor.submit(
                    convert_func,
                    f,
                    nvcomp_device=device_id,
                )
                futures[future] = f

            for idx, future in enumerate(as_completed(futures), start=1):
                f = futures[future]
                if progress_callback:
                    progress_callback(idx, total_files, f"Converting {Path(f).name}")

                try:
                    result = future.result()
                    if result is None:
                        success_count += 1
                        if output_callback:
                            output_callback(f"[{idx}/{total_files}] SUCCESS: {Path(f).name}")
                    else:
                        failed_files.append((f, result))
                        if output_callback:
                            output_callback(f"[{idx}/{total_files}] {result}")
                except Exception as e:
                    failed_files.append((f, str(e)))
                    if output_callback:
                        output_callback(f"[{idx}/{total_files}] FAILED: {Path(f).name}: {e}")

    # Summary. "completed" must mean every file converted: a caller that reads
    # only the status was told the run finished cleanly while failed > 0.
    summary: ConvertFolderSummary = {
        "status": "completed" if not failed_files else "failed",
        "total": total_files,
        "success": success_count,
        "failed": len(failed_files),
        "failed_files": failed_files,
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_files} succeeded")

    return summary


_SKIP_SUBFOLDERS = {
    "sensorqc",
    "preprocesscrops",
    "roi_viz",
    "qc",
    "thumbnails",
    "preview",
    "__pycache__",
}


def _find_position_subfolders(
    input_dir: Path,
    patterns: str,
    selected_subdirs: list[str] | None = None,
) -> list[Path]:
    """
    Find position subfolders containing TIFF files.

    BFS2 structure: Raw/Position_S0/*.tif, Raw/Position_S1/*.tif, etc.
    Returns list of position directories that contain matching files.
    Skips known non-position folders (SensorQC, PreprocessCrops, etc.).
    """
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    selected = {name for name in (selected_subdirs or []) if name}

    # Only scan immediate children — position folders are always direct
    # subdirectories of the input dir.  Subfolders within position dirs
    # (PreprocessCrops, roi_viz, etc.) are NOT separate positions.
    position_dirs: list[Path] = []
    for subdir in sorted(input_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if subdir.name.startswith("."):
            continue
        if subdir.name.lower() in _SKIP_SUBFOLDERS:
            continue
        if selected and subdir.name not in selected:
            continue
        if any(subdir.glob(pat) for pat in pats):
            position_dirs.append(subdir)

    # If no position subdirs found, check if input_dir itself has files
    if not position_dirs and any(input_dir.glob(pat) for pat in pats):
        position_dirs.append(input_dir)

    return position_dirs


def _convert_position_folders(
    position_dirs: list[Path],
    input_dir: Path,
    output_dir: Path,
    patterns: str,
    chan_list: list[int] | None,
    time_list: list[int] | None,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_devices: list[int],
    threads: int,
    workers: int,
    prefetch_readers: int,
    channel_regex: str,
    time_regex: str,
    dtype: str | None,
    overwrite: bool,
    zarr_format: int | None,
    channel_name_map: dict[int, str] | None,
    voxel_size_um: tuple[float, float, float] | None,
    gpu_batch_size: int = 0,
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    layer_name_prefix: str | None = None,
    include_position_in_prefix: bool = True,
    pyramid_levels: int = 0,
    is_mask: bool = False,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    source_image_path: str | None = None,
    pipeline_steps: list[str] | None = None,
    channel_metadata: list[dict[str, Any]] | None = None,
    acquisition_metadata: dict[str, Any] | None = None,
) -> ConvertFolderSummary:
    """
    Convert position subfolders to individual OME-Zarr files.

    Each position folder becomes one zarr with dimensions (T, C, Z, Y, X).
    Files within a position are grouped by channel and timepoint.
    """
    total_positions = len(position_dirs)
    success_count = 0
    failed_positions = []

    if output_callback:
        output_callback(f"Found {total_positions} position folders to convert")
        if compression_backend == "nvcomp" and total_positions < 2:
            output_callback(
                "WARNING: Only one position task is available, so nvCOMP compression will only use one GPU."
            )

    if workers <= 1:
        for idx, pos_dir in enumerate(position_dirs, start=1):
            pos_name, ok, detail = _convert_position_worker(
                pos_dir=pos_dir,
                output_dir=output_dir,
                patterns=patterns,
                chan_list=chan_list,
                time_list=time_list,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                clevel=clevel,
                compression_backend=compression_backend,
                nvcomp_device=nvcomp_devices[0] if compression_backend == "nvcomp" else None,
                threads=threads,
                prefetch_readers=prefetch_readers,
                channel_regex=channel_regex,
                time_regex=time_regex,
                dtype=dtype,
                overwrite=overwrite,
                zarr_format=zarr_format,
                channel_name_map=channel_name_map,
                voxel_size_um=voxel_size_um,
                # Pass all GPUs so batched store stripes across both
                nvcomp_device_ids=nvcomp_devices if compression_backend == "nvcomp" else None,
                gpu_batch_size=gpu_batch_size,
                layer_name_prefix=layer_name_prefix,
                include_position_in_prefix=include_position_in_prefix,
                pyramid_levels=pyramid_levels,
                is_mask=is_mask,
                enable_sharding=enable_sharding,
                shard_z_blocks=shard_z_blocks,
                source_image_path=source_image_path,
                pipeline_steps=pipeline_steps,
                channel_metadata=channel_metadata,
                acquisition_metadata=acquisition_metadata,
            )

            if progress_callback:
                progress_callback(idx, total_positions, f"Converting {pos_name}")
            if output_callback:
                output_callback(f"\n[{idx}/{total_positions}] Converting: {pos_name}")
                output_callback(f"  {detail}")

            if ok:
                success_count += 1
            else:
                failed_positions.append((pos_name, detail))
    else:
        worker_func = partial(
            _convert_position_worker,
            output_dir=output_dir,
            patterns=patterns,
            chan_list=chan_list,
            time_list=time_list,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            prefetch_readers=prefetch_readers,
            channel_regex=channel_regex,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            channel_name_map=channel_name_map,
            voxel_size_um=voxel_size_um,
            # Pass all GPUs so each position's streaming pipeline round-robins
            nvcomp_device_ids=nvcomp_devices if compression_backend == "nvcomp" else None,
            gpu_batch_size=gpu_batch_size,
            layer_name_prefix=layer_name_prefix,
            include_position_in_prefix=include_position_in_prefix,
            pyramid_levels=pyramid_levels,
            is_mask=is_mask,
            enable_sharding=enable_sharding,
            shard_z_blocks=shard_z_blocks,
            source_image_path=source_image_path,
            pipeline_steps=pipeline_steps,
            channel_metadata=channel_metadata,
            acquisition_metadata=acquisition_metadata,
        )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, pos_dir in enumerate(position_dirs):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = nvcomp_devices[idx % len(nvcomp_devices)]
                future = executor.submit(
                    worker_func,
                    pos_dir,
                    nvcomp_device=device_id,
                )
                futures[future] = pos_dir

            for idx, future in enumerate(as_completed(futures), start=1):
                pos_dir = futures[future]
                pos_name = pos_dir.name
                if progress_callback:
                    progress_callback(idx, total_positions, f"Converting {pos_name}")
                if output_callback:
                    output_callback(f"\n[{idx}/{total_positions}] Converting: {pos_name}")

                try:
                    pos_name, ok, detail = future.result()
                    if output_callback:
                        output_callback(f"  {detail}")
                    if ok:
                        success_count += 1
                    else:
                        failed_positions.append((pos_name, detail))
                except Exception as e:
                    detail = str(e)
                    failed_positions.append((pos_name, detail))
                    if output_callback:
                        output_callback(f"  FAILED: {detail}")
                    logger.error(f"Failed to convert {pos_name}: {detail}\n{traceback.format_exc()}")

    summary: ConvertFolderSummary = {
        "status": "completed" if not failed_positions else "failed",
        "total": total_positions,
        "success": success_count,
        "failed": len(failed_positions),
        "failed_positions": failed_positions,
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_positions} positions")

    return summary


def _convert_position_worker(
    pos_dir: Path,
    output_dir: Path,
    patterns: str,
    chan_list: list[int] | None,
    time_list: list[int] | None,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_device: int | None,
    threads: int,
    prefetch_readers: int = 4,
    channel_regex: str = CHANNEL_REGEX_LAST,
    time_regex: str = r"_T(\d+)",
    dtype: str | None = None,
    overwrite: bool = False,
    zarr_format: int | None = 2,
    channel_name_map: dict[int, str] | None = None,
    voxel_size_um: tuple[float, float, float] | None = None,
    nvcomp_device_ids: list[int] | None = None,
    gpu_batch_size: int = 0,
    layer_name_prefix: str | None = None,
    include_position_in_prefix: bool = True,
    pyramid_levels: int = 0,
    is_mask: bool = False,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    source_image_path: str | None = None,
    pipeline_steps: list[str] | None = None,
    channel_metadata: list[dict[str, Any]] | None = None,
    acquisition_metadata: dict[str, Any] | None = None,
) -> tuple[str, bool, str]:
    """Convert one position folder and return a compact status tuple."""
    _configure_thread_env(blosc_threads=1)
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)
    # If explicit device list not provided, use the single assigned device
    if nvcomp_device_ids is None and nvcomp_device is not None:
        nvcomp_device_ids = [nvcomp_device]

    pos_name = pos_dir.name
    zarr_out_path = output_dir / f"{pos_name}.zarr"

    # Build per-position layer name prefix from selected components.
    # Position is appended only when include_position_in_prefix is True.
    parts = [p for p in [layer_name_prefix, pos_name if include_position_in_prefix else None] if p]
    effective_prefix = "_".join(parts)

    try:
        # overwrite=True does NOT clear the destination here. The previous store is
        # the operator's only good copy until this run produces a complete one, and
        # a conversion that dies hours in would otherwise leave them with neither.
        # _publish_staged_store displaces it at the moment of the rename instead,
        # so replacement costs no extra peak disk (staging already holds a full
        # copy) and a failure anywhere before that leaves the old store intact.
        if safe_path_exists(zarr_out_path) and not overwrite:
            return pos_name, True, f"SKIPPED (exists): {zarr_out_path}"

        files = _collect_files(pos_dir, patterns, recurse=False)
        if not files:
            return pos_name, True, "SKIPPED (no files)"

        organized, orig_channels, _orig_timepoints = _organize_position_files(
            files, channel_regex, time_regex, chan_list=chan_list, time_list=time_list
        )
        resolved_channel_labels = [
            channel_name_map.get(chan_idx, f"C{chan_idx}") if channel_name_map else chan_idx
            for chan_idx in orig_channels
        ]

        # Convert into a staging directory and publish with a single rename, so
        # a conversion that dies partway cannot leave a readable-looking store
        # at zarr_out_path that the exists() check above would then report as
        # "SKIPPED (exists)" on the next run.
        with _staged_store(zarr_out_path) as staged_zarr:
            _convert_position_to_zarr(
                organized=organized,
                out_path=staged_zarr,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                clevel=clevel,
                compression_backend=compression_backend,
                threads=threads,
                prefetch_readers=prefetch_readers,
                dtype=dtype,
                zarr_format=zarr_format,
                nvcomp_device_ids=nvcomp_device_ids,
                gpu_batch_size=gpu_batch_size,
                output_callback=None,
                channel_labels=resolved_channel_labels,
                voxel_size_um=voxel_size_um,
                layer_name_prefix=effective_prefix,
                pyramid_levels=pyramid_levels,
                is_mask=is_mask,
                enable_sharding=enable_sharding,
                shard_z_blocks=shard_z_blocks,
                source_image_path=source_image_path,
                pipeline_steps=pipeline_steps,
                channel_metadata=channel_metadata,
                acquisition_metadata=acquisition_metadata,
                source_channels=orig_channels,
            )

        return pos_name, True, f"SUCCESS: {zarr_out_path.name}"

    except Exception as e:
        logger.error(f"Failed to convert {pos_name}: {e}\n{traceback.format_exc()}")
        return pos_name, False, f"FAILED: {e}"


def _organize_position_files(
    files: list[str],
    channel_regex: str,
    time_regex: str,
    chan_list: list[int] | None = None,
    time_list: list[int] | None = None,
) -> tuple[dict[tuple[int, int], str], list[int], list[int]]:
    """
    Organize files by (channel, timepoint) indices.

    ``chan_list`` and ``time_list`` select by the raw indices the regexes read
    from the filenames (``_T0012`` is timepoint 12), before re-indexing.

    Returns tuple of:
        - dict mapping (channel_idx, time_idx) -> file_path (0-based indices)
        - sorted list of unique channel indices found
        - sorted list of unique timepoint indices found
    """
    chan_re = re.compile(channel_regex) if channel_regex else None
    time_re = re.compile(time_regex) if time_regex else None

    # First pass: collect raw indices from filenames
    raw_data: list[tuple[int, int, str]] = []

    for f in files:
        fname = os.path.basename(f)

        # Extract channel index
        chan_idx = 0
        if chan_re:
            m = chan_re.search(fname)
            if m:
                chan_idx = int(m.group(1))

        # Extract timepoint index
        time_idx = 0
        if time_re:
            m = time_re.search(fname)
            if m:
                time_idx = int(m.group(1))

        raw_data.append((chan_idx, time_idx, f))

    # Get unique sorted indices
    unique_channels = sorted({c for c, t, f in raw_data})
    if chan_list is not None:
        selected_channels = {int(c) for c in chan_list}
        raw_data = [(c, t, f) for c, t, f in raw_data if c in selected_channels]
        unique_channels = sorted({c for c, t, f in raw_data})
    if time_list is not None:
        selected_timepoints = {int(t) for t in time_list}
        raw_data = [(c, t, f) for c, t, f in raw_data if t in selected_timepoints]
        unique_channels = sorted({c for c, t, f in raw_data})
    unique_timepoints = sorted({t for c, t, f in raw_data})

    if not raw_data:
        raise ValueError(
            f"No files matched the selected channels {chan_list} / timepoints {time_list}. "
            "Check the selection against the indices in the filenames."
        )

    # Create mapping from raw indices to 0-based indices
    chan_map = {c: i for i, c in enumerate(unique_channels)}
    time_map = {t: i for i, t in enumerate(unique_timepoints)}

    # Build organized dict with 0-based indices
    organized: dict[tuple[int, int], str] = {}
    for chan_raw, time_raw, f in raw_data:
        chan_idx = chan_map[chan_raw]
        time_idx = time_map[time_raw]
        organized[(chan_idx, time_idx)] = f

    # Two files mapping to the same (channel, timepoint) slot means one overwrote
    # the other — almost always a channel/time regex that does not match the
    # filenames, which collapses every channel onto index 0 and yields a
    # single-channel zarr from multi-channel input. Fail rather than continue:
    # the caller would otherwise report SUCCESS for a store that is missing data.
    if len(organized) < len(raw_data):
        raise ValueError(
            f"Dropped {len(raw_data) - len(organized)} of {len(raw_data)} files for this "
            f"position: several mapped to the same (channel, timepoint) slot, so the zarr "
            f"would be written with input data missing. Resolved channels="
            f"{unique_channels}, timepoints={len(unique_timepoints)}. Fix the patterns so "
            f"each file gets a distinct slot: channel_regex="
            f"{getattr(chan_re, 'pattern', chan_re)!r}, "
            f"time_regex={getattr(time_re, 'pattern', time_re)!r}."
        )

    return organized, unique_channels, unique_timepoints


def _convert_position_to_zarr(
    organized: dict[tuple[int, int], str],
    out_path: Path,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    threads: int,
    prefetch_readers: int = 4,
    dtype: str | None = None,
    zarr_format: int | None = None,
    nvcomp_device_ids: list[int] | None = None,
    gpu_batch_size: int = 0,
    output_callback: Callable | None = None,
    channel_labels: list[str | int] | None = None,
    voxel_size_um: tuple[float, float, float] | None = None,
    layer_name_prefix: str | None = None,
    pyramid_levels: int = 0,
    is_mask: bool = False,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    source_image_path: str | None = None,
    pipeline_steps: list[str] | None = None,
    channel_metadata: list[dict[str, Any]] | None = None,
    acquisition_metadata: dict[str, Any] | None = None,
    source_channels: list[int] | None = None,
) -> None:
    """
    Convert organized position files to a single OME-Zarr.

    Creates (T, C, Z, Y, X) array from individual TIFF files using parallel writes.

    Parameters
    ----------
    organized : dict
        Mapping of (channel_idx, time_idx) -> file_path (0-based indices)
    out_path : Path
        Output zarr path
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Compression level
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of threads for parallel I/O
    dtype : str, optional
        Force output dtype
    zarr_format : int, optional
        Zarr version
    layer_name_prefix : str, optional
        Prefix for channel labels in OMERO metadata, making napari layer
        names unique across zarr files (e.g. "S0_BROffsetCorrected_Crop")
    output_callback : callable, optional
        Output callback
    channel_labels : list[str | int], optional
        Original channel labels or friendly channel names
    voxel_size_um : tuple, optional
        Voxel sizes in microns (z, y, x)
    """
    if not organized:
        raise ValueError("No files to convert")

    # Determine dimensions from 0-based indices
    n_channels = max(c for c, t in organized.keys()) + 1 if organized else 1
    n_timepoints = max(t for c, t in organized.keys()) + 1 if organized else 1

    # source_channels is a positional mapping onto the output C axis, so a
    # wrong-length list would persist provenance that pairs a mask with the
    # wrong raw channel. Reject it here, before any output store is created.
    if source_channels is not None and len(source_channels) != n_channels:
        raise ValueError(
            f"source_channels has {len(source_channels)} entries but the output has "
            f"{n_channels} channel(s); it must carry one original channel index per "
            f"output channel. Got {list(source_channels)}."
        )

    if output_callback:
        output_callback(f"  Organizing: {len(organized)} files -> T={n_timepoints}, C={n_channels}")

    # Get spatial dimensions from first file (metadata only, no data load)
    first_file = next(iter(organized.values()))
    first_shape, first_dtype, _ = get_tiff_metadata(first_file)
    z_size, y_size, x_size = first_shape

    if dtype is not None:
        arr_dtype = np.dtype(dtype)
    else:
        # Promote over EVERY file's dtype, not just the first one's, exactly as
        # ``dask_loaders._stack_metadata`` does for the viewer. A tracked-mask
        # series is uint16 while its track ids still fit 16 bits and uint32 from
        # the timepoint the tracker passes 65535, so declaring the first file's
        # dtype wrapped every later id in the published store (65536 -> 0).
        # Header only, no pixel data: ``pages[0].dtype`` reads the first IFD,
        # where ``get_tiff_metadata``'s ``series[0]`` walks all of them (2.0 s
        # per file on the real 996-page lattice masks against 12 ms). The opens
        # are latency-bound, so they run on the conversion's thread pool: 300
        # real files cost 3.9 s serially and 0.29 s with 8 threads.
        import tifffile as _tf

        def _page0_dtype(path: str) -> np.dtype | None:
            try:
                with _tf.TiffFile(path) as tf:
                    return tf.pages[0].dtype
            except Exception as e:
                logger.warning(
                    "Could not read the TIFF header of %s: %s; the output dtype falls back to the "
                    "first file's %s. Re-generate or remove that file if labels look truncated.",
                    path,
                    e,
                    first_dtype,
                )
                return None

        with ThreadPoolExecutor(max_workers=min(max(1, threads), len(organized))) as pool:
            file_dtypes = [d for d in pool.map(_page0_dtype, organized.values()) if d is not None]
        arr_dtype = np.result_type(first_dtype, *file_dtypes)

    # Normalize through the type-string round-trip so the dtype's concrete
    # class matches zarr's registry expectations. NumPy 2.4 added an abstract
    # ``numpy.dtypes.UIntDType`` wrapper that tifffile sometimes returns for
    # uint32 TIFFs, and zarr 3.1's dtype registry does a strict
    # ``type(dtype) is cls.dtype_cls`` identity check against the concrete
    # ``UInt32DType``, failing with "No Zarr data type found that matches
    # dtype 'uint32'". ``np.dtype(arr_dtype.str)`` forces construction of
    # the canonical concrete class and is a no-op for already-canonical
    # dtypes.
    arr_dtype = np.dtype(arr_dtype.str)

    # Downcast oversized integer mask dtypes (uint32/int32) to uint16 when ALL
    # mask files in this position fit in 16 bits. Cellpose 4 sometimes returns
    # 32-bit masks even when IDs are small; keeping them 32-bit inflates
    # storage unnecessarily.
    #
    # Critical: we must check every file in ``organized``, not just the first.
    # If file 0 has labels [0..600] but file 1 has labels [0..70000], or any
    # file is signed and contains negatives, then naively casting them all to
    # ``arr_dtype`` later will silently truncate / wrap labels.
    if is_mask and dtype is None and arr_dtype.kind in ("i", "u") and arr_dtype.itemsize > 2:
        import tifffile as _tf

        global_max = -1
        global_min = 0
        all_readable = True
        for path in organized.values():
            try:
                # Reduce page by page instead of materialising the whole volume:
                # this scan exists only to pick a dtype, but imread() pulled every
                # mask fully into RAM, doubling the read volume for the conversion.
                with _tf.TiffFile(path) as tf:
                    file_max = -1
                    file_min = 0
                    saw_data = False
                    for page in tf.pages:
                        arr = page.asarray()
                        if not arr.size:
                            continue
                        saw_data = True
                        page_max = int(arr.max())
                        page_min = int(arr.min())
                        if page_max > file_max:
                            file_max = page_max
                        if page_min < file_min:
                            file_min = page_min
                        # Once the range cannot fit 16-bit the answer is settled;
                        # reading the rest of this file changes nothing.
                        if file_max >= 2**16 or file_min < 0:
                            break
                    if not saw_data:
                        file_max, file_min = 0, 0
            except Exception as e:
                logger.warning(
                    "Could not read mask file %s to check label range: %s; skipping downcast",
                    path,
                    e,
                )
                all_readable = False
                break
            if file_max > global_max:
                global_max = file_max
            if file_min < global_min:
                global_min = file_min
            # Early exit across files for the same reason.
            if global_max >= 2**16 or global_min < 0:
                break

        if all_readable and global_min >= 0 and 0 <= global_max < 2**16:
            logger.info(
                "Mask dtype %s -> uint16 (global label range [%d, %d] fits 16-bit across %d files)",
                arr_dtype,
                global_min,
                global_max,
                len(organized),
            )
            arr_dtype = np.dtype(np.uint16)
        else:
            logger.info(
                "Mask dtype %s preserved (global label range [%d, %d] across %d files)",
                arr_dtype,
                global_min,
                global_max,
                len(organized),
            )

    # Create output zarr
    root = open_zarr_group(str(out_path), overwrite=True, zarr_format=zarr_format or 2)

    # Align chunks to data shape
    chunks_eff = resolve_chunk_shape(
        (n_timepoints, n_channels, z_size, y_size, x_size),
        arr_dtype,
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
    )

    # Sharding was validated and threaded through five call layers but never
    # reached level 0 — only the pyramid levels — so the documented feature was
    # inert for the array that holds the full-resolution data. It needs zarr v3.
    lvl0_shape = (n_timepoints, n_channels, z_size, y_size, x_size)
    sharding_ok = enable_sharding and (zarr_format or 2) >= 3
    if enable_sharding and not sharding_ok:
        logger.warning(
            "Sharding requested but zarr_format=%s; sharding requires zarr v3 and is not applied. "
            "Pass zarr_format=3 to enable sharding.",
            zarr_format or 2,
        )
    lvl0_shards: tuple[int, ...] | None = (
        compute_shard_shape(lvl0_shape, chunks_eff, shard_z_blocks) if sharding_ok else None
    )

    zds = create_zarr_array(
        root,
        "0",
        shape=lvl0_shape,
        chunks=chunks_eff,
        dtype=arr_dtype,
        clevel=clevel,
        compression_backend=compression_backend,
        nvcomp_device_ids=nvcomp_device_ids,
        dimension_names=["t", "c", "z", "y", "x"],
        shards=lvl0_shards,
    )

    # ---- Fast path: mmap direct read+write when no compression ----
    # Each thread reads one TIF and immediately writes via mmap — reads and
    # writes overlap across threads for sustained NVMe throughput instead of
    # bursty read-then-write phases.  No prefetch cache needed.
    if clevel <= 0:
        # Force chunks to full spatial extent so every (t,c) is exactly one
        # chunk file.  Without this, non-square images (e.g. Y=871, X=847)
        # get multiple spatial chunks and mmap can't write a single file.
        # No compression means no benefit from smaller chunks anyway.
        full_spatial_chunks = (1, 1, z_size, y_size, x_size)
        # Sharding has to be dropped even when the chunks already match: a
        # ShardingCodec array expects a shard payload carrying its inner-chunk
        # index, while the writer below drops one raw chunk at the shard key.
        # Gating the re-create on the chunk override alone left level 0 sharded
        # whenever resolve_chunk_shape happened to return the full extent.
        if full_spatial_chunks != chunks_eff or lvl0_shards is not None:
            if full_spatial_chunks != chunks_eff:
                logger.info(
                    "mmap fast path: overriding chunks %s -> %s (full spatial extent)",
                    chunks_eff,
                    full_spatial_chunks,
                )
            if lvl0_shards is not None:
                logger.warning("Sharding is not supported on the raw-chunk fast path; level 0 is written unsharded.")
                lvl0_shards = None
            # Re-create the zarr array with full spatial chunks and no shards
            zds = create_zarr_array(
                root,
                "0",
                shape=lvl0_shape,
                chunks=full_spatial_chunks,
                dtype=arr_dtype,
                clevel=0,
                compression_backend=compression_backend,
                nvcomp_device_ids=nvcomp_device_ids,
                dimension_names=["t", "c", "z", "y", "x"],
            )

        if output_callback:
            output_callback(f"  Writing with mmap direct path ({threads} threads, no compression)...")

        _mmap_store_direct(
            organized=organized,
            zarr_array=zds,
            shape_5d=(n_timepoints, n_channels, z_size, y_size, x_size),
            dtype=arr_dtype,
            threads=threads,
        )
    else:
        # ---- Compressed path: pipelined read → compress → write ----
        # Force chunks to full spatial extent so every (t,c) is exactly one
        # chunk file.  Without this, non-square images (e.g. Y=871, X=847)
        # get multiple spatial chunks but _direct_store_compressed writes
        # the whole volume into a single chunk file → shape mismatch on read.
        full_spatial_chunks = (1, 1, z_size, y_size, x_size)
        # Same reasoning as the mmap path: this writer also writes one
        # compressed chunk straight to the chunk key, which is not a valid
        # shard payload, so a sharded level 0 must be recreated unsharded even
        # when the chunk shape needs no override.
        if full_spatial_chunks != chunks_eff or lvl0_shards is not None:
            if full_spatial_chunks != chunks_eff:
                logger.info(
                    "compressed fast path: overriding chunks %s -> %s (full spatial extent)",
                    chunks_eff,
                    full_spatial_chunks,
                )
            if lvl0_shards is not None:
                logger.warning("Sharding is not supported on the raw-chunk fast path; level 0 is written unsharded.")
                lvl0_shards = None
            zds = create_zarr_array(
                root,
                "0",
                shape=lvl0_shape,
                chunks=full_spatial_chunks,
                dtype=arr_dtype,
                clevel=clevel,
                compression_backend=compression_backend,
                nvcomp_device_ids=nvcomp_device_ids,
                dimension_names=["t", "c", "z", "y", "x"],
            )

        blosc_thr = 1 if (compression_backend == "nvcomp" and HAVE_NVCOMP) else 4
        _configure_thread_env(blosc_threads=blosc_thr)

        # GPU concurrency: 2 per GPU — enough to keep the GPU busy while
        # the previous encode's GPU→CPU copy overlaps with the next upload.
        # Higher values cause PCIe bus contention (copy spikes to 2000ms).
        # For CPU-only compression, allow higher concurrency.
        if compression_backend == "nvcomp" and HAVE_NVCOMP:
            n_gpus = len(nvcomp_device_ids) if nvcomp_device_ids else 1
            gpu_conc = n_gpus * 2
        else:
            # CPU compression: no GPU bottleneck, let threads run freely
            gpu_conc = threads

        if output_callback:
            output_callback(
                f"  Writing with direct compressed path ({threads} threads, "
                f"gpu_concurrency={gpu_conc}, "
                f"clevel={clevel}, backend={compression_backend})..."
            )

        _direct_store_compressed(
            organized=organized,
            zarr_array=zds,
            shape_5d=(n_timepoints, n_channels, z_size, y_size, x_size),
            dtype=arr_dtype,
            threads=threads,
            gpu_concurrency=gpu_conc,
            nvcomp_device_ids=nvcomp_device_ids,
            batch_size=gpu_batch_size,
        )

    # --- Pyramid generation (optional) ---
    shape_5d = (n_timepoints, n_channels, z_size, y_size, x_size)
    if pyramid_levels != 0:
        # Resolve number of levels: -1 = auto, N = specific
        if pyramid_levels < 0:
            level_shapes = compute_pyramid_levels(shape_5d)
        else:
            # Explicit count: bypass min_yx check to honor user request
            level_shapes = compute_pyramid_levels(shape_5d, max_levels=pyramid_levels, min_yx=1)
        if len(level_shapes) > 1:
            if output_callback:
                output_callback(f"  Generating {len(level_shapes) - 1} pyramid level(s)...")
            _generate_pyramid_levels(
                root=root,
                organized=organized,
                level_shapes=level_shapes,
                dtype=arr_dtype,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                clevel=clevel,
                compression_backend=compression_backend,
                is_mask=is_mask,
                nvcomp_device_ids=nvcomp_device_ids,
                # Pyramid levels go through zarr's own writer, so they can still
                # be sharded even though the level-0 fast paths cannot. Without
                # these two the levels always used the defaults and came out
                # unsharded while the request asked for sharding.
                enable_sharding=sharding_ok,
                shard_z_blocks=shard_z_blocks,
                zarr_format=zarr_format,
                output_callback=output_callback,
            )
    else:
        level_shapes = [shape_5d]

    # Build OME-NGFF metadata following NGFF 0.5 / bioio spec.
    # All required MUST, SHOULD, and recommended fields are populated,
    # plus rich channel provenance from the CZI source file when
    # ``channel_metadata`` / ``acquisition_metadata`` are supplied.
    # Reference: https://ngff.openmicroscopy.org/0.5/
    image_name = out_path.stem

    # Build base voxel scale (level 0)
    if voxel_size_um is not None:
        z_um, y_um, x_um = voxel_size_um
        base_scale = [1.0, 1.0, float(z_um), float(y_um), float(x_um)]
    else:
        logger.warning(f"No voxel sizes provided for {out_path.name} - using default scale [1,1,1,1,1]")
        base_scale = [1.0, 1.0, 1.0, 1.0, 1.0]

    # Build per-level dataset entries with scaled coordinate transformations
    datasets = []
    for lvl_idx, _lvl_shape in enumerate(level_shapes):
        if lvl_idx == 0:
            scale = list(base_scale)
        else:
            # Each level doubles the physical pixel size in Z/Y/X
            factor = 2**lvl_idx
            scale = [
                base_scale[0],
                base_scale[1],
                base_scale[2] * factor,
                base_scale[3] * factor,
                base_scale[4] * factor,
            ]
        datasets.append({"path": str(lvl_idx), "coordinateTransformations": [{"type": "scale", "scale": scale}]})

    # Build multiscales metadata (NGFF 0.5 spec with SHOULD fields populated)
    pyramid_type, pyramid_meta = build_pyramid_metadata(is_mask=is_mask)
    multiscales_entry = {
        "version": "0.4",
        "name": image_name,
        "type": pyramid_type,
        "metadata": pyramid_meta,
        "axes": [
            {"name": "t", "type": "time", "unit": "second"},
            {"name": "c", "type": "channel"},
            {"name": "z", "type": "space", "unit": "micrometer"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ],
        "datasets": datasets,
    }

    # Masks are NGFF *label* images, not intensity images. Mark them with an
    # ``image-label`` block (so napari-ome-zarr, vizarr, and base napari load
    # them as a Labels layer) and omit ``omero``. Writing omero channels on a
    # mask makes readers apply a grayscale colormap + intensity contrast
    # limits and split on the channel axis — which is why volumetric masks
    # rendered as a gray image and triggered napari's "projection mode 'mean'
    # is not compatible with Labels layers" warning.
    omero_meta: dict[str, Any] | None
    image_label: dict[str, Any] | None
    if is_mask:
        if arr_dtype.kind not in ("i", "u"):
            raise ValueError(
                f"Mask label images require an integer dtype; got dtype={arr_dtype}. "
                "Use an integer dtype such as uint16 or uint32."
            )
        omero_meta = None
        image_label = build_image_label_metadata()
    else:
        image_label = None

        # Build OMERO channel metadata with rich provenance
        labels = channel_labels if channel_labels else list(range(n_channels))

        # Build layer name prefix from zarr filename + subfolder if not provided
        # This makes napari layer names unique when multiple zarr files are opened
        if layer_name_prefix is None:
            layer_name_prefix = ""

        channel_metadata_by_index: dict[int, dict[str, Any]] = {}
        if channel_metadata:
            for idx, entry in enumerate(channel_metadata):
                if isinstance(entry, dict):
                    channel_metadata_by_index[idx] = entry

        omero_channels: list[dict[str, Any]] = []
        for ch_idx, label in enumerate(labels):
            if isinstance(label, (int, np.integer)):
                label_text = f"C{int(label)}"
            else:
                label_text = str(label).strip() or "Channel"
            if layer_name_prefix:
                label_text = f"{layer_name_prefix}_{label_text}"

            extra = dict(channel_metadata_by_index.get(ch_idx, {}))
            # Don't overwrite the layer-friendly label with the raw CZI name —
            # the converter's label already encodes the pipeline stage.
            extra.pop("label", None)
            omero_channels.append(build_omero_channel(label=label_text, dtype=arr_dtype, index=ch_idx, extra=extra))

        # Build OMERO metadata block
        omero_meta = {
            "id": 1,
            "name": image_name,
            "version": "0.4",
            "channels": omero_channels,
            "rdefs": {"defaultT": 0, "defaultZ": z_size // 2, "model": "color"},
        }

    # BFS pipeline provenance block (additional key permitted by spec).
    # source_channels records the ORIGINAL channel indices parsed from the input
    # filenames. _organize_position_files renumbers channels densely per folder,
    # so a mask folder holding only _C1_ files becomes a 1-channel store at index
    # 0; without this, a reader pairing raw and mask stores positionally attaches
    # that mask to raw C0. Masks carry no omero to hold the mapping, so it lives
    # here for both image and mask stores.
    acq = acquisition_metadata or {}
    bfs_block = build_bfs_provenance(
        pipeline_steps=pipeline_steps,
        source_file=source_image_path,
        acquisition_date=acq.get("acquisition_date"),
        instrument=acq.get("instrument"),
        objective=acq.get("objective"),
        extra={"source_channels": [int(c) for c in source_channels]} if source_channels else None,
    )

    write_ome_metadata(root, [multiscales_entry], omero_meta, bfs=bfs_block, image_label=image_label)

    try:
        zarr.consolidate_metadata(root)
    except Exception:
        pass

    # Cleanup: release zarr handles (helps with Windows file locking)
    del zds, root
    gc.collect()


def _collect_files(
    input_dir: Path,
    patterns: str,
    recurse: bool,
) -> list[str]:
    """Collect files matching patterns."""
    import glob as glob_module

    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    files: list[str] = []

    for p in pats:
        if recurse:
            files.extend(glob_module.glob(str(input_dir / "**" / p), recursive=True))
        else:
            files.extend(glob_module.glob(str(input_dir / p)))

    # De-duplicate and sort
    return sorted(dict.fromkeys(files))


def _extract_channel_token(
    path: str,
    regex: re.Pattern | None,
) -> str | None:
    """Extract channel token from filename."""
    if regex is None:
        return None
    m = regex.search(os.path.basename(path))
    return m.group(1) if m else None


def _group_files_by_timepoint(
    files: list[str],
    time_regex: str,
) -> dict[str, list[tuple[int, str]]]:
    """
    Group files by base name (excluding timepoint).

    Returns dict of {base_name: [(t_index, file_path), ...]}
    """
    tre = re.compile(time_regex)
    groups: dict[str, list[tuple[int, str]]] = {}

    for f in files:
        fname = os.path.basename(f)
        m = tre.search(fname)
        if m:
            t_idx = int(m.group(1))
            base_name = tre.sub("", fname)
            base_name = os.path.splitext(base_name)[0]

            if base_name not in groups:
                groups[base_name] = []
            groups[base_name].append((t_idx, f))
        else:
            base_name = os.path.splitext(fname)[0]
            if base_name not in groups:
                groups[base_name] = []
            groups[base_name].append((0, f))

    # Sort by timepoint
    for base_name in groups:
        groups[base_name].sort(key=lambda x: x[0])

    return groups


def _convert_with_time_combine(
    files: list[str],
    output_dir: Path,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_devices: list[int],
    threads: int,
    workers: int,
    chan_list: list[int] | None,
    time_list: list[int] | None,
    chan_re: re.Pattern | None,
    time_regex: str,
    dtype: str | None,
    overwrite: bool,
    zarr_format: int | None,
    progress_callback: Callable | None,
    output_callback: Callable | None,
    pyramid_levels: int = 0,
    is_mask: bool = False,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> ConvertFolderSummary:
    """
    Convert files with timepoint combination.

    Two-step process:
    1. Convert all files to individual zarrs (parallel, fast)
    2. Concatenate into time series (parallel with locking)
    """
    if pyramid_levels != 0:
        logger.warning(
            "pyramid_levels=%s requested on the time-combine path — "
            "pyramid generation is not yet supported for this code path. "
            "Use a BFS2 project structure (position subfolders) to enable pyramids.",
            pyramid_levels,
        )
    groups = _group_files_by_timepoint(files, time_regex)
    total_files = len(files)
    total_series = len(groups)

    if output_callback:
        output_callback(f"Found {total_series} time series ({total_files} total files)")
        output_callback("\nStep 1/2: Converting individual timepoints...")

    # Step 1: Convert all files
    success_count = 0
    failed_files = []

    if workers <= 1:
        for idx, f in enumerate(files, start=1):
            if progress_callback:
                progress_callback(idx, total_files, f"Converting {Path(f).name}")

            try:
                token = _extract_channel_token(f, chan_re)
                convert_single_file(
                    in_path=f,
                    out_dir=str(output_dir),
                    chunk_mode=chunk_mode,
                    xy_chunk=xy_chunk,
                    z_chunk=z_chunk,
                    clevel=clevel,
                    compression_backend=compression_backend,
                    nvcomp_device=nvcomp_devices[0] if compression_backend == "nvcomp" else None,
                    threads=threads,
                    channels=chan_list,
                    times=time_list,
                    dtype=dtype,
                    overwrite=overwrite,
                    channel_token=token,
                    zarr_format=zarr_format,
                    is_mask=is_mask,
                    voxel_size_um=voxel_size_um,
                )
                success_count += 1
            except Exception as e:
                failed_files.append((f, str(e)))
                logger.error(f"Failed: {f}: {e}")
    else:
        convert_func = partial(
            _convert_file_worker,
            out_dir=str(output_dir),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            chan_sel=chan_list,
            time_sel=time_list,
            dtype=dtype,
            overwrite=overwrite,
            chan_re=chan_re,
            zarr_format=zarr_format,
            is_mask=is_mask,
            voxel_size_um=voxel_size_um,
        )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, f in enumerate(files):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = nvcomp_devices[idx % len(nvcomp_devices)]
                future = executor.submit(
                    convert_func,
                    f,
                    nvcomp_device=device_id,
                )
                futures[future] = f

            for idx, future in enumerate(as_completed(futures), start=1):
                f = futures[future]
                if progress_callback:
                    progress_callback(idx, total_files, f"Converting {Path(f).name}")

                try:
                    result = future.result()
                    if result is None:
                        success_count += 1
                    else:
                        failed_files.append((f, result))
                except Exception as e:
                    failed_files.append((f, str(e)))

    # Step 2: Concatenate time series
    if output_callback:
        output_callback(f"\nStep 2/2: Concatenating {total_series} time series...")

    concat_success = 0
    concat_failed = []

    for idx, (base_name, tp_files) in enumerate(groups.items(), start=1):
        if progress_callback:
            progress_callback(idx, total_series, f"Concatenating {base_name}")

        try:
            token = _extract_channel_token(tp_files[0][1], chan_re)
            _concatenate_timepoint_zarrs(
                timepoint_files=tp_files,
                base_name=base_name,
                out_dir=output_dir,
                channel_token=token,
                zarr_format=zarr_format,
                clevel=clevel,
                threads=threads,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                compression_backend=compression_backend,
                is_mask=is_mask,
                voxel_size_um=voxel_size_um,
                overwrite=overwrite,
            )
            concat_success += 1
            if output_callback:
                output_callback(f"  SUCCESS: {base_name}")
        except Exception as e:
            concat_failed.append((base_name, str(e)))
            if output_callback:
                output_callback(f"  FAILED: {base_name}: {e}")
            logger.error(f"Concat failed {base_name}: {e}")

    summary: ConvertFolderSummary = {
        "status": "completed" if not failed_files and not concat_failed else "failed",
        "total_files": total_files,
        "success": success_count,
        "failed": len(failed_files),
        "time_series": total_series,
        "concat_success": concat_success,
        "concat_failed": len(concat_failed),
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_files} files")
        output_callback(f"Concatenation complete: {concat_success}/{total_series} series")

    return summary


def _concatenate_timepoint_zarrs(
    timepoint_files: list[tuple[int, str]],
    base_name: str,
    out_dir: Path,
    channel_token: str | None,
    zarr_format: int | None,
    clevel: int,
    threads: int,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    compression_backend: str,
    is_mask: bool = False,
    voxel_size_um: tuple[float, float, float] | None = None,
    overwrite: bool = False,
) -> None:
    """
    Concatenate individual timepoint zarrs into single time series.

    Uses Dask for parallel I/O with locking for Windows compatibility.

    ``overwrite`` is honoured here the same way the per-file path honours it: with
    ``overwrite=False`` an existing combined series is left alone rather than deleted
    and rebuilt, so a re-run cannot destroy output the caller asked to keep.
    """
    # Build paths to zarr files
    zarr_paths = []
    for _t_idx, tiff_path in timepoint_files:
        stem = Path(tiff_path).stem
        zarr_name = f"{stem}.zarr" if not channel_token else f"{stem}_C{channel_token}.zarr"
        zarr_path = out_dir / zarr_name
        if zarr_path.exists():
            zarr_paths.append(zarr_path)

    if not zarr_paths:
        raise ValueError(f"No zarr files found for {base_name}")

    # Load all as dask arrays
    dask_arrays = []
    for zpath in zarr_paths:
        darr = da.from_zarr(str(zpath / "0"))
        if darr.shape[0] == 1:
            darr = darr[0, ...]
        dask_arrays.append(darr)

    # Stack along time axis
    stacked = da.stack(dask_arrays, axis=0)

    # Create combined output
    out_name = f"{base_name}.zarr" if not channel_token else f"{base_name}_C{channel_token}.zarr"
    combined_path = out_dir / out_name

    if safe_path_exists(combined_path) and not overwrite:
        logger.info("Combined series already exists, skipping (overwrite=False): %s", combined_path)
        return

    if len(zarr_paths) == 1:
        source_path = zarr_paths[0]
        if source_path != combined_path:
            if combined_path.exists():
                shutil.rmtree(combined_path)
            shutil.move(str(source_path), str(combined_path))
        return

    # Build the combined series in staging and publish it with one rename. A
    # concat that died partway used to leave the half-stacked series at
    # combined_path, where the overwrite=False guard above would report it as
    # "already exists, skipping" on every later run — the same trap the
    # per-position path had, on the store this path actually produces.
    with _staged_store(combined_path) as staged_combined:
        root = open_zarr_group(
            str(staged_combined), overwrite=False, zarr_format=zarr_format if zarr_format is not None else 2
        )

        chunks = resolve_chunk_shape(
            stacked.shape,
            np.dtype(stacked.dtype),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
        )

        combined_arr = create_zarr_array(
            root,
            "0",
            shape=stacked.shape,
            chunks=chunks,
            dtype=stacked.dtype,
            clevel=clevel,
            compression_backend=compression_backend,
            dimension_names=["t", "c", "z", "y", "x"],
        )

        _configure_thread_env(blosc_threads=1)
        _store_dask_array(stacked, combined_arr, threads=threads)

        # Add metadata (spec-compliant, mask-aware) — see build_single_level_ome_metadata.
        z_size = int(stacked.shape[2]) if stacked.ndim >= 3 else 1
        n_channels = int(stacked.shape[1]) if stacked.ndim >= 2 else 1
        multiscales, omero, image_label = build_single_level_ome_metadata(
            image_name=Path(combined_path).stem,
            n_channels=n_channels,
            z_size=z_size,
            dtype=np.dtype(stacked.dtype),
            is_mask=is_mask,
            voxel_size_um=voxel_size_um,
            channel_labels=[str(channel_token)] if (channel_token is not None and not is_mask) else None,
        )
        write_ome_metadata(root, multiscales, omero, image_label=image_label)

        try:
            zarr.consolidate_metadata(root)
        except Exception:
            pass

        # Drop every handle into the staged store BEFORE leaving the block:
        # Windows refuses to rename a directory while anything inside it is open.
        del root, combined_arr, stacked, dask_arrays
        gc.collect()

    time.sleep(0.3)

    # Delete individual zarrs
    for zpath in zarr_paths:
        for _retry in range(10):
            try:
                shutil.rmtree(zpath)
                break
            except PermissionError:
                gc.collect()
                time.sleep(0.3)
            except Exception:
                break


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    from fire import Fire

    def run(
        inp: str,
        out: str,
        patterns: str = DEFAULT_INPUT_PATTERN_STR,
        recurse: bool = True,
        channels: str | None = None,
        times: str | None = None,
        channel_regex: str = r"_([^_]+)_T\d+",
        chunk_mode: str = "fixed",
        xy: int = 1024,
        z: int = 64,
        clevel: int = 1,
        compression_backend: str = "blosc",
        threads: int = 8,
        workers: int = 1,
        combine_time: bool = False,
        time_regex: str = r"_T(\d+)",
        dtype: str | None = None,
        overwrite: bool = False,
    ):
        """Convert folder of TIFFs to OME-Zarr."""
        print("=" * 80)
        print("BFS2 OME-Zarr Converter")
        print(f"Input: {inp}")
        print(f"Output: {out}")
        print("=" * 80)

        result = convert_folder(
            input_dir=inp,
            output_dir=out,
            patterns=patterns,
            recurse=recurse,
            channels=channels,
            times=times,
            channel_regex=channel_regex,
            chunk_mode=chunk_mode,
            xy_chunk=xy,
            z_chunk=z,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            workers=workers,
            combine_time=combine_time,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            output_callback=print,
        )

        print("\n" + "=" * 80)
        print(f"Summary: {result}")
        print("=" * 80)

    Fire(run)
