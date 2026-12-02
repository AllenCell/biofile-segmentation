"""Compression codecs for Zarr v2 OME-Zarr conversion.

Provides two compressor options (both produce standard Zstd frames):

1. NvcompZstdCompat — GPU Zstd via nvidia.nvcomp (requires Python bindings).
   Supports dual/multi-GPU via thread-local device pinning.

2. MultiThreadZstdCodec — CPU Zstd via the ``zstandard`` package with
   multi-threaded compression (``threads=-1`` uses all cores).  Much faster
   than Blosc for large chunks (NVMe mode) on many-core CPUs.
"""

from __future__ import annotations

import gc
import itertools
import logging
import os
import threading
from collections.abc import Sequence
from typing import Any

import numcodecs
import numpy as np
from numcodecs.abc import Codec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# nvCOMP GPU codec (optional)
# ---------------------------------------------------------------------------
HAVE_NVCOMP = True
# Why nvCOMP is unavailable, as a complete actionable sentence, so the raises
# below name the real remedy: "not installed" and "no usable device" need
# completely different fixes. The default covers a caller that forces
# HAVE_NVCOMP off, so the message never renders a bare None.
NVCOMP_UNAVAILABLE_REASON = "nvCOMP is unavailable on this host; select the CPU zstd backend"
try:
    import nvidia.nvcomp as nvcomp
except ImportError:  # pragma: no cover - optional dependency
    HAVE_NVCOMP = False
    NVCOMP_UNAVAILABLE_REASON = (
        "nvidia-nvcomp is not installed; install nvidia-nvcomp-cu13 or select the CPU zstd backend"
    )
    nvcomp = None

# nvcomp and cupy both import fine on a host with no usable CUDA device
# (CUDA_VISIBLE_DEVICES="", a CPU-only machine, WSL without GPU passthrough);
# the failure only surfaces once the encode path touches the device, by which
# point a whole batch has already been read. Every GPU route through this module
# goes through cupy (staging, `_release_device_memory`), so reuse the probe the
# rest of BFS2 uses and let `HAVE_NVCOMP` mean "usable", not merely "installed".
# Callers then fall back to the CPU zstd path instead of failing the conversion.
if HAVE_NVCOMP:
    from bfs2.utils.xp import HAS_CUPY

    if not HAS_CUPY:  # pragma: no cover - depends on host GPU availability
        NVCOMP_UNAVAILABLE_REASON = (
            "nvCOMP is installed but no usable CUDA device was found; check CUDA_VISIBLE_DEVICES "
            "and the NVIDIA driver, or select the CPU zstd backend"
        )
        logger.info("%s -- using CPU Zstd compression", NVCOMP_UNAVAILABLE_REASON)
        HAVE_NVCOMP = False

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


def _as_uint8_view(buf: Any) -> Any:
    """Return a flat contiguous uint8 view over the source buffer.

    A device array (anything exposing ``__cuda_array_interface__``, e.g. a
    volume decoded on the GPU) is viewed in place and never copied to the host.
    """
    if hasattr(buf, "__cuda_array_interface__"):
        return buf.view(np.uint8).reshape(-1)
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf)
        return arr.view(np.uint8).reshape(-1)
    return np.frombuffer(bytes(buf), dtype=np.uint8)


def decode_zstd_strips_on_gpu(
    frames: Sequence[Any],
    shape: tuple[int, ...],
    source_dtype: np.dtype,
    target_dtype: np.dtype,
    device_id: int,
) -> Any:
    """Decode a TIFF's zstd strips on *device_id* into a device volume of *target_dtype*.

    *frames* are the individual compressed strips. They are uploaded in one
    copy, batch-decoded -- 6,972 strips at 12.85 GB/s measured -- and converted
    on the device, so the uncompressed volume never crosses PCIe upward and
    never touches the CPU. Returns a C-contiguous device array of *shape* that
    encode_batch_on_gpu takes as-is.
    """
    cupy = _get_cupy()
    if cupy is None:
        raise RuntimeError("GPU decode needs cupy")
    _set_cuda_device(device_id)
    codec = get_nvcomp_codec(device_id, 1 << 22)
    with cupy.cuda.Device(device_id) as device:
        sizes = [len(frame) for frame in frames]
        packed_host = _staging_buffer(None, sum(sizes))
        offset = 0
        for frame, size in zip(frames, sizes, strict=True):
            packed_host[offset : offset + size] = np.frombuffer(memoryview(frame), dtype=np.uint8)
            offset += size
        packed = cupy.asarray(packed_host)
        views = []
        offset = 0
        for size in sizes:
            views.append(packed[offset : offset + size])
            offset += size
        decoded = codec.decode(nvcomp.as_arrays(views))
        device.synchronize()
        frames = [cupy.asarray(item).view(np.uint8) for item in decoded]
        volume = cupy.concatenate(frames).view(source_dtype).reshape(shape)
        del packed, views, decoded, frames
        if volume.dtype != target_dtype:
            volume = volume.astype(target_dtype)
        return cupy.ascontiguousarray(volume)


# nvCOMP refuses any single input of 2 GiB or more: ``configure_compression``
# fails with "Could not determine the maximum compressed chunk size. : code=18"
# on Linux and a pybind11 cast error on Windows, whatever ``uncomp_chunk_size``
# is set to.  The OME-Zarr fast path writes one chunk per volume, and a
# 305x2048x2048 uint16 stack is 2440 MiB (2.56 GB), so every chunk of a tall
# stack tripped this and silently degraded to single-threaded CPU zstd.
NVCOMP_MAX_INPUT_BYTES = (1 << 31) - 1

# Segmenting is also a large throughput win well below that limit: nvCOMP's RAW
# path for one big buffer is much slower than handing it the same bytes as a
# batch of small arrays.  Measured on one real 2440 MiB volume (RTX PRO 5000,
# GPUs otherwise busy), host bytes -> compressed bytes:
#
#     2 segments (limit-only split)  3.36 s   0.76 GB/s   ratio 2.34x
#   153 segments (16 MiB)            3.14 s   0.82 GB/s   ratio 2.34x
#   610 segments ( 4 MiB)            1.45 s   1.76 GB/s   ratio 2.33x
#  1220 segments ( 2 MiB)            1.44 s   1.78 GB/s   ratio 2.33x
#
# 4 MiB is the knee and matches the default ``uncomp_chunk_size``, so each batch
# item is exactly one nvCOMP chunk.  The extra frames cost ~0.4% of ratio and
# are ~free to read: a 128-frame payload decodes within 8% of a single-frame one.
NVCOMP_SEGMENT_BYTES = 4 << 20


def _split_for_nvcomp(
    src: np.ndarray,
    uncomp_chunk_size: int,
    segment_bytes: int | None = None,
) -> list[np.ndarray]:
    """Split *src* into the contiguous segments nvCOMP encodes fastest.

    Segments are ``uncomp_chunk_size``-aligned and never exceed
    :data:`NVCOMP_MAX_INPUT_BYTES`; concatenating them reproduces *src* exactly,
    and concatenating the zstd frames they produce yields one decodable chunk.
    """
    total = int(src.size)
    step = max(1, int(uncomp_chunk_size))
    # Align to the codec's own chunk size, unless the chunk size is itself
    # larger than the limit (never true in production, but a floored cap would
    # then hand nvCOMP a segment it still rejects).
    max_seg = (NVCOMP_MAX_INPUT_BYTES // step) * step or NVCOMP_MAX_INPUT_BYTES
    target = NVCOMP_SEGMENT_BYTES if segment_bytes is None else int(segment_bytes)
    seg = min(max_seg, max(step, (target // step) * step or step))
    if total <= seg:
        return [src]
    return [src[start : start + seg] for start in range(0, total, seg)]


_cupy = None  # cached reference; False once the import has been tried and failed


def _get_cupy() -> Any:
    """Return the cupy module, or None when it is not installed."""
    global _cupy
    if _cupy is None:
        try:
            import cupy
        except ImportError:  # pragma: no cover - optional dependency
            _cupy = False
        else:
            _cupy = cupy
    return _cupy or None


# Page-locking the staging buffer costs ~2.4 s per GiB, and it happens twice
# before the pool settles: batch N+1 allocates while batch N's payloads are still
# queued for the writers, so the pool cannot recycle until a third batch.  That
# is worth paying only once a run has enough batches to amortise it.  Measured
# end-to-end on 8 volumes / 4 batches (20.5 GB, cold cache, 1 GPU):
#
#     bytes(arr.cpu()) per frame   14.80 s wall   batches 3.98 2.01 3.13 1.89
#     pinned staging               16.64 s wall   batches 5.58 5.21 1.74 1.79
#
# while the same 4 batches with warm pools compress in 6.17 s pinned against
# 9.08 s unpinned -- 1.47x.  ~7.3 s of page-locking against ~0.73 s saved per
# batch puts break-even at ten batches.  The pool is per-process and survives
# across positions, so a long multi-position run pays the warm-up once.
NVCOMP_PINNED_MIN_BATCHES = 10


def _single_frame_capacity(uncomp_chunk_size: int) -> int:
    """Largest input nvCOMP can still encode as ONE frame at this chunk size.

    ``_split_for_nvcomp`` aligns segments down to ``uncomp_chunk_size``, so the
    usable limit is below ``NVCOMP_MAX_INPUT_BYTES``; a source over it would be
    split into several frames, which is exactly what single_frame forbids.
    """
    step = max(1, int(uncomp_chunk_size))
    return (NVCOMP_MAX_INPUT_BYTES // step) * step or NVCOMP_MAX_INPUT_BYTES


def _segment_for(single_frame: bool) -> int | None:
    """Segment size for the encoders: None keeps the throughput default.

    Segmenting a chunk into 4 MiB pieces is 2.3x faster on the GPU but makes
    the chunk a CONCATENATION of zstd frames, which only numcodecs >= 0.16.4
    decodes (the zstandard binding silently returns the first frame). A chunk
    written straight to its key must therefore be one frame.
    """
    return NVCOMP_MAX_INPUT_BYTES if single_frame else None


def _encode_staged(
    codec: Any,
    sources: list[np.ndarray],
    device_id: int,
    uncomp_chunk_size: int,
    stage_pinned: bool = True,
    segment_bytes: int | None = None,
) -> tuple[list[np.ndarray], int]:
    """Batch-compress *sources*; stage each source's frames back-to-back in host memory.

    Returns ``(payloads, n_segments)``: one sector-aligned host buffer per
    source, holding that source's zstd frames contiguously -- a complete chunk
    payload that can be written zero-copy.

    Under cupy this is deliberately a handful of GPU calls per source rather
    than one per 4 MiB segment: one H2D upload, one wrap of device views, one
    encode, one device-side compaction, one D2H copy.  nvCOMP's own
    ``Array.cuda()`` and ``Array.cpu()`` hold the GIL while they copy (a probe
    thread saw 38% and 43% of the GIL during them) whereas cupy's copies
    release it (96-100%), and the per-segment form issued ~1,800 of those
    calls per volume.  With one compressor worker per GPU that is the
    difference between the workers serialising and overlapping.  It is also
    faster on one GPU: 2.92 s against 3.43 s for four 2440 MiB volumes.

    With *stage_pinned* the host buffer is page-locked, which is the whole
    device->host speed-up (a pageable buffer staged the same way measured no
    faster than per-frame ``bytes(arr.cpu())``).  Callers must pass the slices
    straight to a writer and never rebuild ``bytes`` from them: the CPU reads
    page-locked memory at ~1.4 GB/s, so ``.tobytes()`` costs more than the copy
    saved.  See :data:`NVCOMP_PINNED_MIN_BATCHES` for why pinning is not free.
    """
    cupy = _get_cupy()
    if cupy is not None:
        with cupy.cuda.Device(device_id) as device:
            device_sources = [cupy.asarray(src) for src in sources]
            counts: list[int] = []
            views: list[Any] = []
            for device_src in device_sources:
                parts = _split_for_nvcomp(device_src, uncomp_chunk_size, segment_bytes)
                counts.append(len(parts))
                views.extend(parts)
            encoded = codec.encode(nvcomp.as_arrays(views))
            # The inputs are dead once the kernel has read them; dropping them
            # before the compaction below cuts the device peak by their size
            # (an 8 x 1669 MiB batch OOMed a 48 GB card with them held). The
            # wait is required: nvCOMP encodes on its own stream, and a block
            # returned to cupy's pool could otherwise be handed to `packed`
            # while the kernel is still reading it.
            device.synchronize()
            del device_sources, views
            # asarray() honours each frame's compressed length; to_dlpack()
            # reports the allocation's capacity, which would stage garbage.
            frames = [cupy.asarray(item).view(np.uint8) for item in encoded]
            payloads: list[np.ndarray] = []
            frame = 0
            for count in counts:
                # One buffer per source, each sector-aligned, so a chunk file
                # can be written straight from it with the OS cache bypassed.
                packed = cupy.concatenate(frames[frame : frame + count])
                host = _staging_buffer(cupy if stage_pinned else None, int(packed.size))
                if host.size:
                    packed.get(out=host)
                payloads.append(host)
                frame += count
            del encoded, frames, packed
        return payloads, frame

    counts = []
    segments: list[np.ndarray] = []
    for src in sources:
        parts = _split_for_nvcomp(src, uncomp_chunk_size, segment_bytes)
        counts.append(len(parts))
        segments.extend(parts)
    encoded = codec.encode([nvcomp.as_array(seg).cuda() for seg in segments])
    frame_bytes = [bytes(item.cpu()) for item in encoded]
    payloads = []
    frame = 0
    for count in counts:
        group = frame_bytes[frame : frame + count]
        host = _staging_buffer(None, sum(len(f) for f in group))
        offset = 0
        for chunk in group:
            host[offset : offset + len(chunk)] = np.frombuffer(chunk, dtype=np.uint8)
            offset += len(chunk)
        payloads.append(host)
        frame += count
    return payloads, len(frame_bytes)


def _release_device_memory(device_id: int) -> None:
    """Make *device_id* usable again before a retry.

    Returns cupy's cached blocks to the driver, and drops the cached nvCOMP
    codec for the device: after an allocation failure inside an encode the
    codec's stream carries a sticky error ("Encountered Cuda Error from
    previous asynchronous launches"), so every later encode through the same
    object fails too. Observed as a whole 16-stack run silently going to CPU
    zstd after one batch OOM.
    """
    gc.collect()
    with _CODEC_CACHE_LOCK:
        for key in [k for k in _CODEC_CACHE if k[0] == device_id]:
            del _CODEC_CACHE[key]
    cupy = _get_cupy()
    if cupy is not None:
        with cupy.cuda.Device(device_id):
            cupy.get_default_memory_pool().free_all_blocks()


# Peak device memory of a batch encode, per byte of input, measured on real
# 1669 MiB lattice stacks (RTX PRO 5000, WDDM): 5.50x for one volume, 5.26x
# for two, 5.14x for four -- nvCOMP's zstd temp space, not the output, is
# the bulk of it. A batch of eight needed ~67 GiB on a 47.8 GiB card and
# OOMed, then took the whole run down with it (see _release_device_memory).
NVCOMP_DEVICE_BYTES_PER_INPUT_BYTE = 5.5
NVCOMP_DEVICE_MEMORY_FRACTION = 0.8


def cap_batch_for_device_memory(batch_size: int, volume_bytes: int, device_ids: list[int]) -> int:
    """Largest batch of *volume_bytes* volumes that fits every device in *device_ids*.

    Returns *batch_size* unchanged when cupy is unavailable or no device
    reports; never returns less than 1.
    """
    cupy = _get_cupy()
    if cupy is None or volume_bytes <= 0:
        return batch_size
    free_bytes: list[int] = []
    for device_id in device_ids:
        try:
            with cupy.cuda.Device(device_id):
                free_bytes.append(int(cupy.cuda.Device(device_id).mem_info[0]))
        except Exception as exc:  # noqa: BLE001 — a device that cannot report is a device we do not size for
            logger.debug("mem_info unavailable on device %d: %s", device_id, exc)
    if not free_bytes:
        return batch_size
    per_volume = NVCOMP_DEVICE_BYTES_PER_INPUT_BYTE * volume_bytes
    fits = int(min(free_bytes) * NVCOMP_DEVICE_MEMORY_FRACTION // per_volume)
    capped = max(1, min(batch_size, fits))
    if capped < batch_size:
        logger.warning(
            "nvCOMP batch size %d -> %d: %.0f MiB volumes need ~%.1fx their size on the device and the "
            "least-free device has %.1f GiB",
            batch_size,
            capped,
            volume_bytes / (1024 * 1024),
            NVCOMP_DEVICE_BYTES_PER_INPUT_BYTE,
            min(free_bytes) / (1024**3),
        )
    return capped


# Chunk payloads are written with the OS write cache bypassed on Windows, which
# requires the buffer address to be sector-aligned; 4 KiB satisfies every
# sector size in use.  See omezarr_converter._write_chunk_file for the numbers.
PAYLOAD_ALIGNMENT = 4096


def _staging_buffer(cupy: Any, nbytes: int) -> np.ndarray:
    """Flat uint8 host buffer of *nbytes*, 4 KiB-aligned, page-locked when *cupy* is given."""
    if nbytes <= 0:
        return np.empty(0, dtype=np.uint8)
    slack = PAYLOAD_ALIGNMENT
    if cupy is None:
        base = np.empty(nbytes + slack, dtype=np.uint8)
    else:
        base = np.frombuffer(cupy.cuda.alloc_pinned_memory(nbytes + slack), dtype=np.uint8, count=nbytes + slack)
    offset = (-base.ctypes.data) % PAYLOAD_ALIGNMENT
    return base[offset : offset + nbytes]


def _cpu_zstd(src: Any, level: int) -> bytes:
    """Compress on the CPU with whichever zstd binding is installed.

    A device array (the GPU decoder's output, arriving here after a failed
    encode) is copied to the host first: neither zstd binding reads device
    memory, and the fallback exists precisely for a GPU that stopped working.
    """
    if hasattr(src, "__cuda_array_interface__"):
        src = src.get()
    if HAVE_ZSTANDARD:
        return bytes(_zstd.ZstdCompressor(level=level).compress(src))
    return bytes(numcodecs.Zstd(level=level).encode(src))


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
        raise RuntimeError(NVCOMP_UNAVAILABLE_REASON)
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
    stage_pinned: bool = True,
    single_frame: bool = False,
) -> memoryview | bytes:
    """Encode a single buffer using nvCOMP GPU Zstd.

    For better throughput, prefer :func:`encode_batch_on_gpu` which
    compresses multiple buffers in a single GPU kernel launch.
    """
    import time as _time

    if not HAVE_NVCOMP:
        raise RuntimeError(NVCOMP_UNAVAILABLE_REASON)

    _set_cuda_device(device_id)
    codec = get_nvcomp_codec(device_id, uncomp_chunk_size)

    t0 = _time.perf_counter()
    src = _as_uint8_view(buf)

    try:
        # The buffer goes to the GPU in pieces; the concatenated zstd frames
        # decode as one stream (numcodecs.Zstd, and therefore zarr v2 and v3,
        # read across frames).
        if single_frame and int(src.size) > _single_frame_capacity(uncomp_chunk_size):
            # nvCOMP cannot emit one frame past its input limit; CPU zstd can,
            # at any size, and a portable chunk matters more than the speed.
            return _cpu_zstd(src, level)
        payloads, _n = _encode_staged(
            codec, [src], device_id, uncomp_chunk_size, stage_pinned, _segment_for(single_frame)
        )
        result: memoryview | bytes = memoryview(payloads[0])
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
    except Exception as encode_err:  # noqa: BLE001 — any GPU-side failure must degrade to CPU zstd, not abort the conversion
        # Not just RuntimeError: nvCOMP's pybind11 bindings raise TypeError for
        # some rejected inputs, and a narrower clause let those escape past
        # every fallback in this module.
        logger.warning(
            "nvCOMP GPU encode failed (device=%d, %.0f MB): %s — falling back to CPU Zstd.",
            device_id,
            len(src) / (1024 * 1024),
            encode_err,
        )
    # Outside the except block on purpose: `encode_err.__traceback__` keeps
    # _encode_staged's frame -- and every device buffer of the failed attempt --
    # alive for as long as the handler runs, which is the whole CPU encode.
    _release_device_memory(device_id)
    return _cpu_zstd(src, level)


def encode_batch_on_gpu(
    buffers: list[Any],
    device_id: int,
    level: int = 1,
    uncomp_chunk_size: int = 1 << 22,
    stage_pinned: bool = True,
    single_frame: bool = False,
) -> list[memoryview | bytes]:
    """Batch-compress multiple buffers in a single GPU kernel launch.

    Uses nvcomp's batch API: ``codec.encode([arr1, arr2, ...])`` which
    does one bulk CPU→GPU transfer, one GPU compression kernel, and one
    bulk GPU→CPU transfer — amortizing PCIe latency across the batch.

    Returns a list of compressed bytes in the same order as *buffers*.
    Falls back to sequential single-buffer encoding on error.
    """
    import time as _time

    if not HAVE_NVCOMP:
        raise RuntimeError(NVCOMP_UNAVAILABLE_REASON)
    if not buffers:
        return []

    _set_cuda_device(device_id)
    codec = get_nvcomp_codec(device_id, uncomp_chunk_size)

    t0 = _time.perf_counter()
    sources = [_as_uint8_view(b) for b in buffers]
    if single_frame:
        capacity = _single_frame_capacity(uncomp_chunk_size)
        oversized = [i for i, src in enumerate(sources) if int(src.size) > capacity]
        if oversized:
            # These cannot come back as one frame from nvCOMP at any batch
            # size, and a multi-frame chunk is unreadable by numcodecs < 0.16.4.
            logger.info(
                "single-frame encode: %d of %d buffers exceed nvCOMP's %d-byte one-frame limit; "
                "compressing those on the CPU",
                len(oversized),
                len(sources),
                capacity,
            )
            out: list[memoryview | bytes | None] = [None] * len(sources)
            for i in oversized:
                out[i] = _cpu_zstd(sources[i], level)
            rest = [i for i in range(len(sources)) if out[i] is None]
            if rest:
                encoded = encode_batch_on_gpu(
                    [buffers[i] for i in rest], device_id, level, uncomp_chunk_size, stage_pinned, True
                )
                for i, blob in zip(rest, encoded, strict=True):
                    out[i] = blob
            return [blob for blob in out if blob is not None]
    t_upload = _time.perf_counter()

    try:
        # Single batch encode — one kernel launch for every segment of every buffer
        payloads, n_segments = _encode_staged(
            codec, sources, device_id, uncomp_chunk_size, stage_pinned, _segment_for(single_frame)
        )
        t_enc = _time.perf_counter()
        results: list[memoryview | bytes] = [memoryview(payload) for payload in payloads]
        t_download = _time.perf_counter()

        total_in = sum(len(src) for src in sources) / (1024 * 1024)
        total_out = sum(len(r) for r in results) / (1024 * 1024)
        logger.info(
            "nvcomp batch encode: %d bufs (%d segs), %.0f MB -> %.0f MB (%.1fx) GPU %d | "
            "split=%.3fs gpu=%.3fs slice=%.3fs total=%.3fs (%.0f MB/s)",
            len(buffers),
            n_segments,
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
    except Exception as batch_err:  # noqa: BLE001 — any GPU-side failure must degrade to CPU zstd, not abort the conversion
        # nvCOMP's pybind11 bindings raise TypeError for some rejected inputs,
        # so a RuntimeError-only clause here let the failure escape to the
        # caller instead of falling back.
        logger.warning(
            "nvCOMP batch encode failed (device=%d, %d bufs, %.0f MB): %s — falling back to sequential.",
            device_id,
            len(buffers),
            sum(len(src) for src in sources) / (1024 * 1024),
            batch_err,
        )
    # The retry runs OUTSIDE the except block on purpose. Inside it,
    # `batch_err.__traceback__` pins _encode_staged's frame and with it every
    # device buffer of the failed batch: an 8-volume batch that OOMed left
    # 28 GB "allocated so far" and the one-by-one retry OOMed as well.
    _release_device_memory(device_id)
    return [encode_on_gpu(buf, device_id, level, uncomp_chunk_size, stage_pinned, single_frame) for buf in buffers]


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
            raise RuntimeError(f"nvCOMP compression requested but {NVCOMP_UNAVAILABLE_REASON}")
        device_id = self._pick_device_id()
        _set_cuda_device(device_id)
        codec = get_nvcomp_codec(device_id, self._uncomp_chunk_size)

        t0 = _time.perf_counter()
        src = _as_uint8_view(buf)
        t_view = _time.perf_counter()

        try:
            # Unpinned on purpose: the bytes copy below discards the zero-copy
            # benefit that page-locking exists to serve.
            payloads, _n = _encode_staged(codec, [src], device_id, self._uncomp_chunk_size, stage_pinned=False)
            # numcodecs codecs must hand back bytes, so this path pays the copy
            # the direct-write path avoids.
            result = payloads[0].tobytes()
            t_enc = _time.perf_counter()

            src_mb = len(src) / (1024 * 1024)
            out_mb = len(result) / (1024 * 1024)
            logger.info(
                "nvcomp encode: %.0f MB -> %.0f MB (%.1fx) on GPU %d | view=%.3fs encode=%.3fs total=%.3fs (%.0f MB/s)",
                src_mb,
                out_mb,
                src_mb / max(0.001, out_mb),
                device_id,
                t_view - t0,
                t_enc - t_view,
                t_enc - t0,
                src_mb / max(0.001, t_enc - t0),
            )
            return result
        except Exception as encode_err:  # noqa: BLE001 — any GPU-side failure must degrade to CPU zstd, not abort the conversion
            if not self._warned_cuda_fallback:
                self._warned_cuda_fallback = True
                logger.warning(
                    "nvCOMP GPU encode failed (device=%d, %.0f MB): %s — falling back to CPU Zstd.",
                    device_id,
                    len(src) / (1024 * 1024),
                    encode_err,
                )
        # Outside the except block: see encode_on_gpu.
        _release_device_memory(device_id)
        t_fb0 = _time.perf_counter()
        result = _cpu_zstd(src, self.level)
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
        # An nvCOMP-written chunk is a sequence of zstd frames. ``decompress()``
        # defaults to ``read_across_frames=False`` and returns a truncated chunk
        # without raising, and rejects ``read_across_frames=True`` outright as
        # unimplemented (zstandard 0.25.0) -- so read it as a stream instead.
        # The flag is passed explicitly rather than relying on the reader's
        # default, which is not guaranteed across the versions pyproject allows.
        with self._get_decompressor().stream_reader(buf, read_across_frames=True) as reader:
            decompressed = reader.read()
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
