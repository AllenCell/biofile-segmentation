"""Out-of-core input: a TIFF z-stack read strip by strip into its downsampled copy on scratch.

The in-RAM path reads the whole volume (``orchestrator._load_volume_3d``: ``tifffile.imread`` of series 0,
squeezed) and downsamples it by slicing (``resize_volume``: ``volume[::f, ::f, ::f]``; the edge padding
it may add is never sampled). :func:`read_downsampled` produces the same array without holding the
volume: it decodes only the planes ``0, f, 2f, ...``, a group of strips at a time, keeps rows
``0, f, 2f, ...`` and columns ``::f`` of each, and writes them into ``out`` (a scratch memory map).

Values are those of ``tifffile.imread``: strips go through the codec tifffile uses
(``bfs2.tracking.file_utils.strip_stack``'s decoder, the same as the read token's parallel reader), and
anything that is not a plain strip-stored stack is read a page at a time through tifffile itself.
"""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.segmentation import ooc_store

logger = logging.getLogger(__name__)

#: Compressed bytes read per request (a run of strips of one plane).
GROUP_BYTES = 32 << 20
READ_WORKERS = 4
#: dtypes the out-of-core path takes as input: every later step treats them exactly as the in-RAM path does
#: (ROI detection casts to uint16, the stretch to float32), with no value change.
SUPPORTED_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))


def downsampled_shape(shape: tuple[int, int, int], factor: int) -> tuple[int, int, int]:
    """``resize_volume``'s output shape: ``ceil(n / factor)`` per axis."""
    return (math.ceil(shape[0] / factor), math.ceil(shape[1] / factor), math.ceil(shape[2] / factor))


def volume_info(path: str | Path) -> tuple[tuple[int, int, int], np.dtype]:
    """``(Z, Y, X)`` and dtype of the 3-D stack ``_load_volume_3d`` would return, from the header only.

    Raises ``ValueError`` for anything the out-of-core reader does not take: not a TIFF, not a single series
    of same-shaped single-sample planes, fewer than 2 planes, or a dtype other than uint8 / uint16.
    """
    import tifffile

    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"seg_memfix ooc reads TIFF z-stacks; {path.name} is not a TIFF. Convert it, or drop ooc.")
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        squeezed = tuple(int(n) for n in series.shape if n != 1)
        pages = len(series.pages)
        keyframe = series.pages[0].keyframe if pages else None
        dtype = np.dtype(series.dtype)
        if (
            len(squeezed) != 3
            or keyframe is None
            or pages != squeezed[0]
            or keyframe.samplesperpixel != 1
            or (keyframe.imagelength, keyframe.imagewidth) != squeezed[1:]
        ):
            raise ValueError(
                f"seg_memfix ooc reads one series of same-shaped single-sample planes (Z, Y, X); {path.name} has "
                f"series shape {tuple(series.shape)} in {pages} page(s). Drop ooc for this input."
            )
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"seg_memfix ooc takes uint8 or uint16 input; {path.name} is {dtype}. Drop ooc for this input."
        )
    return (squeezed[0], squeezed[1], squeezed[2]), dtype


def _strip_groups(offsets: np.ndarray, counts: np.ndarray) -> list[tuple[int, int]]:
    """Runs of consecutive strips of one plane holding about GROUP_BYTES of compressed data each."""
    groups, start, size = [], 0, 0
    for s, c in enumerate(counts.tolist()):
        size += int(c)
        if size >= GROUP_BYTES or s == len(counts) - 1:
            groups.append((start, s + 1))
            start, size = s + 1, 0
    return groups


def _read_plane_strips(stack: Any, p: int, factor: int, out_plane: np.ndarray) -> None:
    """Plane ``p`` of a strip stack, rows and columns ``::factor``, into ``out_plane`` (a zeroed view)."""
    from bfs2.tracking.file_utils import _DECODE_SLOTS

    ooc_store.throttle()  # Windows: wait while the scratch writer is behind
    height, width = stack.shape[1:]
    rps = stack.rows_per_strip
    offsets, counts = stack.offsets[p], stack.counts[p]
    rows = np.zeros((rps, width), stack.dtype)
    target = rows.reshape(-1).view(np.uint8)
    empty: dict[int, bytes] = {}  # compressed length -> bytes of a strip that decoded to all zeros
    with open(stack.path, "rb", buffering=0) as fh:
        for s0, s1 in _strip_groups(offsets, counts):
            lo = int(offsets[s0:s1].min())
            hi = int((offsets[s0:s1] + counts[s0:s1]).max())
            buf = bytearray(hi - lo)
            fh.seek(lo)
            view, got = memoryview(buf), 0
            while got < len(buf):
                n = fh.readinto(view[got:])
                if not n:
                    raise OSError(f"{stack.path}: file ends at {lo + got}, strips run to {hi}")
                got += n
            source = memoryview(buf)
            for s in range(s0, s1):
                r0 = s * rps
                n_rows = min(rps, height - r0)
                first = (-r0) % factor  # first kept row of this strip, relative to it
                if first >= n_rows:
                    continue
                o, c = int(offsets[s]), int(counts[s])
                data = source[o - lo : o - lo + c]
                if empty.get(c) == data:
                    continue  # out_plane is zeroed: an all-zero strip leaves it as it is
                with _DECODE_SLOTS:
                    try:
                        if stack.decode_into is None:
                            raise ValueError
                        # decode_planes decodes into a zeroed page: a strip that decodes short (a truncated
                        # file) must leave zeros there too, not the previous strip's rows
                        rows[:n_rows] = 0
                        stack.decode_into(data, target[: n_rows * width * rows.itemsize])
                        strip = rows[:n_rows]
                    except ValueError:  # another codec, or a strip whose size is not its rows'
                        strip = np.asarray(stack.keyframe.decode(bytes(data), s)[0]).reshape(-1, width)[:n_rows]
                kept = strip[first::factor, ::factor]
                out_plane[(r0 + first) // factor : (r0 + first) // factor + kept.shape[0]] = kept
                if not strip.any():
                    empty[c] = bytes(data)


def read_downsampled(path: str | Path, factor: int, out: np.ndarray, *, workers: int = READ_WORKERS) -> dict:
    """``resize_volume(_load_volume_3d(path), factor)`` into ``out`` (zeroed, ``downsampled_shape``-shaped).

    Returns a small record (shape, planes read, seconds) for the run's log.
    """
    import tifffile

    from bfs2.tracking.file_utils import strip_stack

    shape, dtype = volume_info(path)
    want = downsampled_shape(shape, factor)
    if tuple(out.shape) != want or out.dtype != dtype:
        raise ValueError(f"out must be {want} {dtype}, got {tuple(out.shape)} {out.dtype}")
    t0 = time.perf_counter()
    planes = range(0, shape[0], factor)
    stack = strip_stack(path)
    if stack is not None and tuple(stack.shape) == shape:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            done = pool.map(lambda z: _read_plane_strips(stack, z, factor, out[z // factor]), planes)
            for z, _ in zip(planes, done, strict=True):  # in order, as each plane is decoded
                ooc_store.release(out, z // factor)
        how = "strips"
    else:  # tiled or otherwise described pages: tifffile, one page at a time
        with tifffile.TiffFile(str(path)) as tf:
            series = tf.series[0]
            for z in planes:
                ooc_store.throttle()
                if z:
                    ooc_store.release(out, z // factor - 1)
                out[z // factor] = np.asarray(series.pages[z].asarray()).reshape(shape[1:])[::factor, ::factor]
        how = "pages"
    info = {
        "path": str(path),
        "shape": list(shape),
        "downsampled": list(want),
        "factor": factor,
        "planes_read": len(planes),
        "reader": how,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    logger.info(
        f"out-of-core input: {Path(path).name} {shape} -> {want} (every {factor}th plane, {len(planes)} read by "
        f"{how}) in {info['seconds']:.1f}s"
    )
    return info
