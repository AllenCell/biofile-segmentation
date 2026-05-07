"""Compression codecs for Zarr v2 OME-Zarr conversion.

Provides two compressor options (both produce standard Zstd frames):

1. NvcompZstdCompat — GPU Zstd via nvidia.nvcomp (requires Python bindings).
   Supports dual/multi-GPU via thread-local device pinning.

2. MultiThreadZstdCodec — CPU Zstd via the ``zstandard`` package with
   multi-threaded compression (``threads=-1`` uses all cores).  Much faster
   than Blosc for large chunks (NVMe mode) on many-core CPUs.
"""

from __future__ import annotations

import itertools
import logging
import os
import threading
from typing import Any

import numcodecs
import numpy as np
from numcodecs.abc import Codec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# nvCOMP GPU codec (optional)
# ---------------------------------------------------------------------------
HAVE_NVCOMP = True
try:
    import nvidia.nvcomp as nvcomp
except ImportError:  # pragma: no cover - optional dependency
    HAVE_NVCOMP = False
    nvcomp = None

# ---------------------------------------------------------------------------
# zstandard CPU codec (optional, preferred fallback)
# ---------------------------------------------------------------------------
HAVE_ZSTANDARD = True
try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - optional dependency
    HAVE_ZSTANDARD = False
    _zstd = None

# One nvcomp.Codec per (device_id, uncomp_chunk_size) — safe to reuse.
_CODEC_CACHE: dict[tuple[int | None, int], Any] = {}
_CODEC_CACHE_LOCK = threading.Lock()

# Thread-local storage for per-thread GPU assignment.
_thread_local = threading.local()
_gpu_assign_counter = itertools.count()


def _as_uint8_view(buf: Any) -> np.ndarray:
    """Return a flat contiguous uint8 view over the source buffer."""
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf)
        return arr.view(np.uint8).reshape(-1)
    return np.frombuffer(bytes(buf), dtype=np.uint8)


# ---------------------------------------------------------------------------
# CUDA device pinning
# ---------------------------------------------------------------------------


_torch_cuda = None  # cached reference


def _set_cuda_device(device_id: int) -> None:
    """Set the CUDA device for the current thread (cached, fast)."""
    global _torch_cuda
    if _torch_cuda is None:
        try:
            import torch

            if torch.cuda.is_available():
                _torch_cuda = torch.cuda
            else:
                _torch_cuda = False
        except ImportError:
            _torch_cuda = False
    if _torch_cuda:
        _torch_cuda.set_device(device_id)


# ---------------------------------------------------------------------------
# nvCOMP helpers
# ---------------------------------------------------------------------------


def get_nvcomp_codec(
    device_id: int | None = None,
    uncomp_chunk_size: int = 1 << 22,  # 4MB
) -> Any:
    """Get or create a cached nvcomp Codec instance.

    Thread-safe: lock only on cache miss (rare after warmup).
    """
    if not HAVE_NVCOMP:
        raise RuntimeError("nvCOMP not installed")
    cache_key = (device_id, uncomp_chunk_size)
    # Fast path: read without lock (dict reads are thread-safe in CPython)
    codec = _CODEC_CACHE.get(cache_key)
    if codec is not None:
        return codec
    # Slow path: create under lock
    with _CODEC_CACHE_LOCK:
        codec = _CODEC_CACHE.get(cache_key)
        if codec is None:
            codec = nvcomp.Codec(
                algorithm="Zstd",
                device_id=device_id,
                uncomp_chunk_size=uncomp_chunk_size,
                bitstream_kind=nvcomp.BitstreamKind.RAW,
            )
            _CODEC_CACHE[cache_key] = codec
    return codec


def encode_on_gpu(
    buf: Any,
    device_id: int,
    level: int = 1,
    uncomp_chunk_size: int = 1 << 22,
) -> bytes:
    """Encode a single buffer using nvCOMP GPU Zstd.

    For better throughput, prefer :func:`encode_batch_on_gpu` which
    compresses multiple buffers in a single GPU kernel launch.
    """
    import time as _time

    if not HAVE_NVCOMP:
        raise RuntimeError("nvCOMP not installed")

    _set_cuda_device(device_id)
    codec = get_nvcomp_codec(device_id, uncomp_chunk_size)

    t0 = _time.perf_counter()
    src = _as_uint8_view(buf)

    try:
        encoded = codec.encode(nvcomp.as_array(src))
        result = bytes(encoded.cpu())
        elapsed = _time.perf_counter() - t0

        src_mb = len(src) / (1024 * 1024)
        logger.info(
            "nvcomp encode_on_gpu: %.0f MB -> %.0f MB GPU %d  %.3fs (%.0f MB/s)",
            src_mb,
            len(result) / (1024 * 1024),
            device_id,
            elapsed,
            src_mb / max(0.001, elapsed),
        )
        return result
    except RuntimeError:
        logger.warning(
            "nvCOMP GPU encode failed (device=%d), falling back to CPU Zstd.",
            device_id,
        )
        if HAVE_ZSTANDARD:
            comp = _zstd.ZstdCompressor(level=level)
            return comp.compress(src)
        return numcodecs.Zstd(level=level).encode(src)


def encode_batch_on_gpu(
    buffers: list[Any],
    device_id: int,
    level: int = 1,
    uncomp_chunk_size: int = 1 << 22,
) -> list[bytes]:
    """Batch-compress multiple buffers in a single GPU kernel launch.

    Uses nvcomp's batch API: ``codec.encode([arr1, arr2, ...])`` which
    does one bulk CPU→GPU transfer, one GPU compression kernel, and one
    bulk GPU→CPU transfer — amortizing PCIe latency across the batch.

    Returns a list of compressed bytes in the same order as *buffers*.
    Falls back to sequential single-buffer encoding on error.
    """
    import time as _time

    if not HAVE_NVCOMP:
        raise RuntimeError("nvCOMP not installed")
    if not buffers:
        return []

    _set_cuda_device(device_id)
    codec = get_nvcomp_codec(device_id, uncomp_chunk_size)

    t0 = _time.perf_counter()
    # Convert all buffers to nvcomp arrays on GPU
    nv_arrays = [nvcomp.as_array(_as_uint8_view(b)).cuda() for b in buffers]
    t_upload = _time.perf_counter()

    try:
        # Single batch encode — one kernel launch for all buffers
        compressed_arrays = codec.encode(nv_arrays)
        t_enc = _time.perf_counter()

        # Download all compressed results back to CPU
        results = [bytes(ca.cpu()) for ca in compressed_arrays]
        t_download = _time.perf_counter()

        total_in = sum(len(_as_uint8_view(b)) for b in buffers) / (1024 * 1024)
        total_out = sum(len(r) for r in results) / (1024 * 1024)
        logger.info(
            "nvcomp batch encode: %d bufs, %.0f MB -> %.0f MB (%.1fx) GPU %d | "
            "upload=%.3fs encode=%.3fs download=%.3fs total=%.3fs (%.0f MB/s)",
            len(buffers),
            total_in,
            total_out,
            total_in / max(0.001, total_out),
            device_id,
            t_upload - t0,
            t_enc - t_upload,
            t_download - t_enc,
            t_download - t0,
            total_in / max(0.001, t_download - t0),
        )
        return results
    except RuntimeError as batch_err:
        logger.warning(
            "nvCOMP batch encode failed (device=%d, %d bufs, %.0f MB): %s — falling back to sequential.",
            device_id,
            len(buffers),
            sum(len(_as_uint8_view(b)) for b in buffers) / (1024 * 1024),
            batch_err,
        )
        # Fall back to one-by-one encoding
        results = []
        for buf in buffers:
            results.append(encode_on_gpu(buf, device_id, level, uncomp_chunk_size))
        return results


class NvcompZstdCompat(numcodecs.Zstd):
    """Encode with nvCOMP GPU Zstd, decode with CPU numcodecs Zstd.

    Supports multi-GPU: pass ``device_ids=[0, 1]`` to stripe compression
    across GPUs.  Each dask worker thread is pinned to one GPU on first
    use via round-robin assignment.
    """

    def __init__(
        self,
        level: int = 1,
        device_id: int | None = None,
        device_ids: list[int] | None = None,
        uncomp_chunk_size: int = 1 << 22,  # 4MB — large for GPU throughput
    ) -> None:
        super().__init__(level=int(level))
        # device_ids takes precedence over single device_id
        if device_ids and len(device_ids) > 0:
            self._device_ids = list(device_ids)
        elif device_id is not None:
            self._device_ids = [device_id]
        else:
            self._device_ids = None  # resolve from env at encode time
        self._uncomp_chunk_size = int(uncomp_chunk_size)
        self._warned_cuda_fallback = False

    def get_config(self) -> dict:
        """Return only standard Zstd config so readers without nvcomp can decode.

        Includes ``checksum`` because zarr-python 3.x v2 metadata
        unconditionally pops it (assumes Blosc). It's removed before
        writing to disk so it won't appear in ``.zarray``.
        """
        return {"id": "zstd", "level": self.level, "checksum": False}

    def _pick_device_id(self) -> int:
        """Return the GPU device ID for the current thread.

        With multiple GPUs, each thread is pinned to one GPU on first call
        via round-robin so dask threads spread across GPUs evenly.
        """
        ids = self._device_ids
        if ids is None:
            # Fall back to env var, default to GPU 0
            env_value = os.environ.get("BFS2_NVCOMP_DEVICE_ID", "").strip()
            if env_value:
                try:
                    return int(env_value)
                except ValueError:
                    pass
            return 0

        if len(ids) == 1:
            return ids[0]

        # Multi-GPU: assign this thread to a GPU on first call
        tid = threading.get_ident()
        assigned = getattr(_thread_local, "gpu_id", None)
        if assigned is not None and assigned in ids:
            return assigned

        idx = next(_gpu_assign_counter) % len(ids)
        _thread_local.gpu_id = ids[idx]
        logger.debug("Thread %s assigned to GPU %d", tid, ids[idx])
        return ids[idx]

    def encode(self, buf: Any) -> bytes:
        import time as _time

        if not HAVE_NVCOMP:
            raise RuntimeError("nvCOMP compression requested but nvidia-nvcomp is not installed")
        device_id = self._pick_device_id()
        _set_cuda_device(device_id)
        codec = get_nvcomp_codec(device_id, self._uncomp_chunk_size)

        t0 = _time.perf_counter()
        src = _as_uint8_view(buf)
        t_view = _time.perf_counter()

        try:
            encoded = codec.encode(nvcomp.as_array(src))
            t_enc = _time.perf_counter()
            result = bytes(encoded.cpu())
            t_copy = _time.perf_counter()

            src_mb = len(src) / (1024 * 1024)
            out_mb = len(result) / (1024 * 1024)
            logger.info(
                "nvcomp encode: %.0f MB -> %.0f MB (%.1fx) on GPU %d | "
                "view=%.3fs encode=%.3fs copy=%.3fs total=%.3fs (%.0f MB/s)",
                src_mb,
                out_mb,
                src_mb / max(0.001, out_mb),
                device_id,
                t_view - t0,
                t_enc - t_view,
                t_copy - t_enc,
                t_copy - t0,
                src_mb / max(0.001, t_copy - t0),
            )
            return result
        except RuntimeError:
            if not self._warned_cuda_fallback:
                self._warned_cuda_fallback = True
                logger.warning(
                    "nvCOMP GPU encode failed (device=%d), falling back to CPU Zstd.",
                    device_id,
                )
            t_fb0 = _time.perf_counter()
            if HAVE_ZSTANDARD:
                comp = _zstd.ZstdCompressor(level=self.level)
                result = comp.compress(src)
            else:
                result = numcodecs.Zstd(level=self.level).encode(src)
            t_fb1 = _time.perf_counter()
            src_mb = len(src) / (1024 * 1024)
            logger.info(
                "CPU zstd fallback: %.0f MB in %.3fs (%.0f MB/s) on thread for GPU %d",
                src_mb,
                t_fb1 - t_fb0,
                src_mb / max(0.001, t_fb1 - t_fb0),
                device_id,
            )
            return result


# ---------------------------------------------------------------------------
# Multi-threaded CPU Zstd codec (fast fallback)
# ---------------------------------------------------------------------------


class MultiThreadZstdCodec(Codec):
    """Multi-threaded CPU Zstd compressor using the ``zstandard`` package.

    Produces standard Zstd frames compatible with ``numcodecs.Zstd`` decode.
    Each dask worker thread gets its own compressor instance (thread-local)
    to avoid thread-safety issues. Thread count is capped to avoid
    oversubscription when multiple workers compress concurrently.
    """

    codec_id = "mt_zstd"

    def __init__(self, level: int = 1, threads: int = 0) -> None:
        self.level = int(level)
        # threads=0: auto-select based on CPU count / expected concurrency
        self.threads = int(threads)
        if not HAVE_ZSTANDARD:
            raise RuntimeError("zstandard package not installed. Install with: pip install zstandard")
        self._local = threading.local()

    def _get_compressor(self) -> Any:
        """Return a thread-local ZstdCompressor (not shared across threads)."""
        comp = getattr(self._local, "compressor", None)
        if comp is None:
            t = self.threads
            if t <= 0:
                # Auto: use ~8 threads per worker to balance throughput
                # vs oversubscription (e.g. 64-core CPU with 8 dask workers)
                cpu_count = os.cpu_count() or 8
                t = max(4, cpu_count // 8)
            self._local.compressor = _zstd.ZstdCompressor(level=self.level, threads=t)
            comp = self._local.compressor
        return comp

    def _get_decompressor(self) -> Any:
        """Return a thread-local ZstdDecompressor."""
        decomp = getattr(self._local, "decompressor", None)
        if decomp is None:
            self._local.decompressor = _zstd.ZstdDecompressor()
            decomp = self._local.decompressor
        return decomp

    def encode(self, buf: Any) -> bytes:
        import time as _time

        t0 = _time.perf_counter()
        if isinstance(buf, np.ndarray):
            buf = np.ascontiguousarray(buf)
        result = self._get_compressor().compress(buf)
        elapsed = _time.perf_counter() - t0
        src_mb = len(buf) if isinstance(buf, (bytes, bytearray)) else buf.nbytes
        src_mb /= 1024 * 1024
        logger.info(
            "mt_zstd encode: %.0f MB in %.3fs (%.0f MB/s)",
            src_mb,
            elapsed,
            src_mb / max(0.001, elapsed),
        )
        return result

    def decode(self, buf: Any, out: Any = None) -> Any:
        decompressed = self._get_decompressor().decompress(buf)
        if out is not None:
            if isinstance(out, np.ndarray):
                out.view(np.uint8).reshape(-1)[:] = np.frombuffer(decompressed, dtype=np.uint8)
                return out
            out[:] = decompressed
            return out
        return decompressed

    def get_config(self) -> dict:
        # Write standard "zstd" id so any reader (napari, fiji) can decode.
        # threads is write-only optimization, not needed for decode.
        # checksum: zarr-python 3.x v2 metadata pops it unconditionally (Blosc assumption)
        return {"id": "zstd", "level": self.level, "checksum": False}

    def __repr__(self) -> str:
        return f"MultiThreadZstdCodec(level={self.level}, threads={self.threads})"


# Register the codec so zarr can reconstruct it from metadata
if HAVE_ZSTANDARD:
    try:
        numcodecs.register_codec(MultiThreadZstdCodec)
    except ValueError:
        pass  # Already registered
