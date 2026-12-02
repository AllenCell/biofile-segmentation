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

import functools
import io
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.path_utils import safe_path_exists, win_safe_path

logger = logging.getLogger(__name__)

try:
    import tifffile
except ImportError:  # pragma: no cover - tifffile is a core dep
    tifffile = None

# zstd level 3 = the benchmark sweet spot (fast + ~3× smaller than LZW on masks).
DEFAULT_COMPRESSION = "zstd"
DEFAULT_COMPRESSIONARGS: dict[str, Any] = {"level": 3}

#: tifffile writes a classic TIFF (32-bit offsets) unless ``bigtiff=True``, and
#: ``imwrite`` only switches on its own for UNCOMPRESSED data above this size.
#: A compressed write whose file passes 4 GiB raises ``struct.error`` part-way
#: and leaves the truncated file behind. A volume below this size cannot reach
#: 4 GiB compressed (zstd's worst case adds a few bytes per 128 KiB block), so a
#: file that fits as classic TIFF keeps that layout byte for byte.
BIGTIFF_ABOVE_BYTES = 2**32 - 2**25

#: tifffile cuts a compressed page into ~256 KiB strips, so a page with rows wider than that is written one row
#: per strip -- 31,040 strips per page of a 48,672-px uint32 mask, each compressed without the rows around it.
#: Measured on real lattice masks, ~4 MiB strips wrote such a page ~10x faster at half the size, and a
#: (702, 970, 1014) uint16 stack 3x faster.
MASK_STRIP_BYTES = 2**22


def needs_bigtiff(nbytes: int) -> bool:
    """Whether a volume of *nbytes* uncompressed bytes must be written as BigTIFF."""
    return int(nbytes) > BIGTIFF_ABOVE_BYTES


def mask_rowsperstrip(width: int, itemsize: int) -> int:
    """Rows per strip for a compressed label page *width* pixels wide: about :data:`MASK_STRIP_BYTES` a strip."""
    return max(1, MASK_STRIP_BYTES // (int(width) * int(itemsize)))


def as_zyx_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """A TIFF series shape as the (Z, Y, X) of a stack: unit axes of a >3-D shape dropped, a 2-D image one plane."""
    shape = tuple(int(d) for d in shape)
    if len(shape) > 3:
        shape = tuple(d for d in shape if d != 1)
    return (1, *shape) if len(shape) == 2 else shape


def tiff_series_shape(path: str | Path) -> tuple[int, ...] | None:
    """The shape of a TIFF's first series, read from its header; None when it cannot be read."""
    try:
        with tifffile.TiffFile(win_safe_path(path)) as tif:
            return tuple(int(d) for d in tif.series[0].shape)
    except Exception:  # noqa: BLE001 -- unknown shape: callers then check integrity only
        return None


def tiff_plane_count(path: str | Path | None) -> int | None:
    """Z planes in a per-timepoint (Z, Y, X) TIFF, from its header; None when it cannot be read."""
    shape = tiff_series_shape(path) if path else None
    return as_zyx_shape(shape)[0] if shape else None


#: Debug folders segmentation writes inside a scene's mask folder; their TIFFs are not masks
#: (a PreprocessCrops composite is (Z, C, Y, X), which would read as C planes).
_MASK_AUX_FOLDERS = frozenset({"PreprocessCrops", "roi_viz"})


def mask_plane_count(masks_dir: str | Path) -> int | None:
    """Z planes of the first mask TIFF under a mask folder (every timepoint shares them); None when there is none."""
    if not Path(masks_dir).is_dir():
        return None
    first = next((p for p in Path(masks_dir).rglob("*.tif") if not _MASK_AUX_FOLDERS & set(p.parts)), None)
    return tiff_plane_count(first)


def first_incomplete_tiff(paths) -> tuple[Path, str] | None:
    """The first of *paths* that :func:`incomplete_tiff_reason` rejects, with why; None when all are complete.

    For stage-level skip gates, which must not skip a stage over a partial output
    (the stage then runs, and its per-file check rewrites the bad file).
    """
    for path in paths:
        problem = incomplete_tiff_reason(path)
        if problem is not None:
            logger.warning("Existing output %s %s; not skipping", path, problem)
            return Path(path), problem
    return None


def verified_existing_output(path: str | Path, expected_shape: tuple[int, ...] | None = None) -> bool:
    """Skip-if-exists for a TIFF stage output: True only when *path* exists AND is a finished stack.

    An existing file that fails :func:`incomplete_tiff_reason` is logged with the
    reason and deleted, so the caller writes it again (deleting first also keeps a
    rewrite from going through a hardlink into the file it was linked from).
    """
    if not safe_path_exists(path):
        return False
    problem = incomplete_tiff_reason(path, expected_shape)
    if problem is None:
        return True
    logger.warning("Existing output %s %s; writing it again", path, problem)
    Path(win_safe_path(path)).unlink()
    return False


def incomplete_tiff_reason(path: str | Path, expected_shape: tuple[int, ...] | None = None) -> str | None:
    """Why the TIFF stack at *path* cannot be trusted as a finished output, or ``None`` when it can.

    A write that died part way -- an exception mid-stack, a killed process, a
    classic TIFF passing 4 GiB -- leaves a file that exists and usually OPENS: its
    IFD chain stops at the last complete page, so tifffile reports fewer pages and
    falls back to reading the first page as a single 2-D series. Skip-if-exists
    must not take that for a finished stack. The file is trusted only when it
    opens, its first series has *expected_shape* (when given; compared as (Z, Y, X))
    and is made of every page in the file, all page data lies inside the file, and
    the last page decodes.
    """
    try:
        size = Path(win_safe_path(path)).stat().st_size
        with tifffile.TiffFile(win_safe_path(path)) as tif:
            series = tif.series[0]
            shape = as_zyx_shape(series.shape)
            if expected_shape is not None and shape != as_zyx_shape(expected_shape):
                return f"holds a {shape} stack where {as_zyx_shape(expected_shape)} was expected"
            n_pages = len(tif.pages)
            if len(series.pages) != n_pages:
                return f"has {n_pages} pages but its stack is built from {len(series.pages)}"
            # An uncompressed stack is read as one contiguous block from its first page.
            contiguous_end = None if series.dataoffset is None else int(series.dataoffset) + int(series.nbytes)
            if contiguous_end is not None and contiguous_end > size:
                return f"is truncated (its data runs to byte {contiguous_end} of {size})"
            for page in series.pages:
                ends = [int(o) + int(c) for o, c in zip(page.dataoffsets, page.databytecounts, strict=False)]
                if ends and max(ends) > size:
                    return f"is truncated (page data runs to byte {max(ends)} of {size})"
            series.pages[-1].asarray()
    except Exception as exc:  # noqa: BLE001 -- any failure to read it back means it cannot be trusted
        return f"does not open cleanly ({type(exc).__name__}: {exc})"
    return None


#: Write buffer of a file written straight to disk (``_write_whole`` of a ``stream_to_file`` volume).
STREAM_FILE_BUFFER_BYTES = 64 << 20


def _write_whole(path: str | Path, data, **kwargs: Any) -> None:
    """Encode in memory, then write the finished file in ONE call.

    tifffile writing straight to a path issues one small write per strip -- ~5,600 for a
    1.4 GB label volume -- and over the WSL drvfs mount each is a round trip: measured
    ~1.3 s per mask against ~0.4 s for the same bytes written at once. The bytes are
    identical either way; only the number of filesystem calls changes.
    """
    if getattr(data, "stream_to_file", False):
        # An out-of-core frame (bfs2.tracking.ooc_frames.StreamedPlanes): its compressed file can be
        # larger than the memory budget, so it goes to the file through a large buffer instead, which
        # keeps the number of filesystem calls small. The same bytes.
        from bfs2.tracking.frame_stream import write_tiff

        with open(path, "wb", buffering=STREAM_FILE_BUFFER_BYTES) as fh:
            write_tiff(fh, data, **kwargs)
        return
    buf = io.BytesIO()
    if hasattr(data, "block"):
        # A volume produced a block of planes at a time (bfs2.tracking.frame_stream.SparsePlanes):
        # the file is the one its dense array gives, byte for byte, without that array existing.
        from bfs2.tracking.frame_stream import write_tiff

        write_tiff(buf, data, **kwargs)
    else:
        if needs_bigtiff(getattr(data, "nbytes", 0)):
            kwargs.setdefault("bigtiff", True)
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

    Degrades the codec rather than failing on availability: a codec tifffile cannot
    encode here falls back to LZW, and -- since LZW encoding *also* needs
    ``imagecodecs`` -- then to uncompressed. Availability is checked before writing,
    so any other failure (a full disk, a file past a TIFF limit) raises: retrying it
    uncompressed once tried to write a 1 Tvox mask as ~4 TB.
    """
    if tifffile is None:
        raise RuntimeError("tifffile is required to write TIFFs but is not installed")
    args = DEFAULT_COMPRESSIONARGS if compressionargs is None else compressionargs
    if compression is not None and not _can_encode(compression):
        logger.warning("TIFF compression=%s is not available here; falling back to LZW", compression)
        compression, args = "lzw", None
        if not _can_encode("lzw"):
            logger.warning("LZW is not available either (it needs imagecodecs); writing uncompressed")
            compression = None
    _write_whole(path, data, compression=compression, compressionargs=args, **kwargs)


@functools.cache
def _can_encode(compression) -> bool:
    """Whether tifffile can write ``compression`` here (a known codec whose encoder is installed)."""
    try:
        tifffile.imwrite(io.BytesIO(), np.zeros((2, 2), np.uint8), compression=compression)
    except Exception:  # noqa: BLE001 - an unknown name and a missing imagecodecs encoder raise different types
        return False
    return True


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
