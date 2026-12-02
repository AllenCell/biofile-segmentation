"""Async, compressed TIFF writer for large image/label volumes.

Tracking and segmentation write many large 3D TIFFs (label masks are ~GB raw).
The **compress+write** dominates wall-time — on this workload a per-timepoint mask
compress+write is ~2.5–3.4 s, ≈half the per-frame budget, and on a slow/networked
filesystem it stalls the whole loop.

Two levers (both here):

1. **Faster codec.** ``zstd`` (via imagecodecs) is ~1.4× faster than LZW *and* ~3×
   smaller on label masks, and is read transparently by tifffile / napari. LZW is
   kept as a universally-compatible fallback (ImageJ/Fiji).
2. **Async overlap.** :class:`AsyncTiffWriter` moves compress+write onto a bounded
   background thread pool so it overlaps the next frame's compute. Single-file
   compression is memory-bandwidth-bound (per-file ``maxworkers`` doesn't help), so
   the pool's win is compressing/writing **different frames concurrently** — that's
   what uses many cores.

Errors from background writes are never dropped: they surface on the next
``write()`` and on ``close()`` / context-manager exit.
"""

from __future__ import annotations

import io
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import tifffile
except ImportError:  # pragma: no cover - tifffile is a core dep
    tifffile = None

# zstd level 3 = the benchmark sweet spot (fast + ~3× smaller than LZW on masks).
DEFAULT_COMPRESSION = "zstd"
DEFAULT_COMPRESSIONARGS: dict[str, Any] = {"level": 3}


def _write_whole(path: str | Path, data, **kwargs: Any) -> None:
    """Encode in memory, then write the finished file in ONE call.

    tifffile writing straight to a path issues one small write per strip -- ~5,600 for a
    1.4 GB label volume -- and over the WSL drvfs mount each is a round trip: measured
    ~1.3 s per mask against ~0.4 s for the same bytes written at once. The bytes are
    identical either way; only the number of filesystem calls changes.
    """
    buf = io.BytesIO()
    if hasattr(data, "block"):
        # A volume produced a block of planes at a time (bfs2.tracking.frame_stream.SparsePlanes):
        # the file is the one its dense array gives, byte for byte, without that array existing.
        from bfs2.tracking.frame_stream import write_tiff

        write_tiff(buf, data, **kwargs)
    else:
        tifffile.imwrite(buf, data, **kwargs)
    # Release the buffer view explicitly: a view outliving the BytesIO makes its
    # finaliser raise BufferError, which pytest then reports against unrelated tests.
    with buf.getbuffer() as view:
        Path(path).write_bytes(view)


def narrow_label_dtype(masks: np.ndarray) -> np.ndarray:
    """Downcast oversized integer label masks to the smallest unsigned dtype
    that still represents every label without truncation.

    Cellpose 4 sometimes returns label arrays as int32/uint32 even when the
    final labels fit in 16 bits. Storing them at the wider dtype inflates
    on-disk size and can trip downstream readers (zarr 3.1 + numpy 2.4 in
    particular). This helper picks the smallest safe unsigned width based on
    the actual max label and is a no-op for already-narrow dtypes.

    Negative values cause the array to be returned unchanged so we never
    silently wrap a signed mask into an unsigned one.
    """
    if masks is None or masks.dtype.itemsize <= 2:
        return masks
    if masks.size == 0:
        return masks
    max_id = int(masks.max())
    min_id = int(masks.min())
    if min_id < 0:
        return masks
    if max_id < 2**16:
        return masks.astype(np.uint16)
    if max_id < 2**32 and masks.dtype != np.uint32:
        return masks.astype(np.uint32)
    return masks


def imwrite(
    path: str | Path,
    data,
    *,
    compression: str | None = DEFAULT_COMPRESSION,
    compressionargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> None:
    """Tuned synchronous TIFF write (zstd by default).

    Degrades the codec rather than failing on availability: the requested codec
    falls back to LZW, and — since LZW encoding *also* needs ``imagecodecs`` —
    then to uncompressed, so a write never fails purely on codec availability.
    """
    if tifffile is None:
        raise RuntimeError("tifffile is required to write TIFFs but is not installed")
    args = DEFAULT_COMPRESSIONARGS if compressionargs is None else compressionargs
    try:
        _write_whole(path, data, compression=compression, compressionargs=args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - degrade the codec, never fail the write on availability
        logger.warning("TIFF write with compression=%s failed (%s); falling back to LZW", compression, exc)
        try:
            _write_whole(path, data, compression="lzw", **kwargs)
        except Exception as exc2:  # noqa: BLE001 - LZW needs imagecodecs too; degrade to uncompressed
            logger.warning("LZW fallback also failed (%s); writing uncompressed", exc2)
            _write_whole(path, data, **kwargs)


class AsyncTiffWriter:
    """Bounded background thread-pool TIFF writer.

    Use as a context manager around a write-heavy loop::

        with AsyncTiffWriter(max_workers=4) as w:
            for tp, mask in frames:
                w.write(out_dir / f"T{tp}.tif", mask)   # returns immediately
        # close() drains all pending writes and raises if any failed

    ``max_workers`` write different frames concurrently. ``queue_bound`` caps the
    number of in-flight tasks (each references one array) to bound peak memory;
    ``write()`` blocks (backpressure) when the bound is reached.

    Not thread-safe for concurrent ``write()`` calls from multiple producer threads
    (the intended use is a single producer loop).
    """

    def __init__(
        self,
        max_workers: int = 4,
        *,
        compression: str | None = DEFAULT_COMPRESSION,
        compressionargs: dict[str, Any] | None = None,
        queue_bound: int | None = None,
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self._compression = compression
        self._compressionargs = DEFAULT_COMPRESSIONARGS if compressionargs is None else compressionargs
        bound = queue_bound if queue_bound is not None else self._max_workers * 2
        self._sem = threading.BoundedSemaphore(max(1, bound))
        self._executor = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="tiffwriter")
        self._errors: list[tuple[str, BaseException]] = []
        self._lock = threading.Lock()
        self._closed = False

    def _run(self, path: Path, data, kwargs: dict[str, Any]) -> None:
        try:
            imwrite(path, data, compression=self._compression, compressionargs=self._compressionargs, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - record + surface later, never drop
            with self._lock:
                self._errors.append((str(path), exc))
            logger.error("Async TIFF write failed for %s: %s", path, exc)
        finally:
            self._sem.release()

    def write(self, path: str | Path, data, *, copy: bool = False, **kwargs: Any) -> Future:
        """Submit a write; returns immediately (the write runs in the background).

        ``data`` must not be mutated by the caller until the write completes —
        pass ``copy=True`` (or a fresh array each call, as the tracker does) if the
        buffer is reused. Applies backpressure and re-raises a prior write's error.
        """
        if self._closed:
            raise RuntimeError("AsyncTiffWriter is closed")
        self._raise_if_errors()
        if copy:
            import numpy as np

            data = np.array(data, copy=True)
        self._sem.acquire()  # backpressure: block if too many writes in flight
        return self._executor.submit(self._run, Path(path), data, kwargs)

    def _raise_if_errors(self) -> None:
        with self._lock:
            if self._errors:
                path, exc = self._errors[0]
                raise RuntimeError(f"Async TIFF write failed for {path}: {exc}") from exc

    def close(self) -> None:
        """Drain all pending writes; raise if any background write failed."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        self._raise_if_errors()

    def __enter__(self) -> AsyncTiffWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
