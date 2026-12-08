"""File parsing, loading, and utility functions for tracking.

This module provides functions for:
- Parsing mask filenames to extract position, channel, and timepoint
- Grouping files by position and channel
- Loading mask files with error handling
- Estimating search radius from sample data
- Comprehensive mask population analysis for auto-tuning

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2252-2360, 2429-2444, 3135-3158
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from bfs2.tracking.plausibility_gates import detections_are_markers
from bfs2.tracking.sparse_labels import as_mask_labels
from bfs2.utils.channel_naming import find_channel_token
from bfs2.utils.path_utils import win_safe_path

logger = logging.getLogger(__name__)

# Try to import tifffile
try:
    import tifffile
except ImportError:
    tifffile = None
    logger.warning("tifffile not available, mask loading will fail")


def parse_filename(filename: str) -> dict[str, Any] | None:
    """Parse filename to extract position, channel, and timepoint information.

    Supports multiple naming conventions:
    1. Full format: {id}_{well}_{pos}_{chan}_T{tp}_cp_masks.tif
    2. Standard format: {name}_T{tp}_cp_masks.tif
    3. Simple format: {name}_t{tp}_cp_masks.tif

    Parameters
    ----------
    filename : str
        Filename to parse (with or without extension).

    Returns
    -------
    dict or None
        Dictionary with keys: 'position', 'channel', 'timepoint', 'full_position'
        Returns None if filename cannot be parsed.

    Examples
    --------
    >>> parse_filename("3500006851_B3_P0_C2_T001_cp_masks.tif")
    {'position': 'P0', 'channel': 'C2', 'timepoint': 1, 'full_position': '3500006851_B3_P0'}

    >>> parse_filename("mydata_T005_cp_masks.tif")
    {'position': 'P0', 'channel': 'C0', 'timepoint': 5, 'full_position': 'mydata'}
    """
    # Remove extension
    basename = Path(filename).stem

    # Remove _cp_masks suffix if present
    if basename.endswith("_cp_masks"):
        basename = basename[:-9]  # Remove '_cp_masks'

    # Pattern 1: Full format with position, channel, and timepoint
    # Example: 3500006851_B3_P0_C2_T001
    pattern1 = r"^(.+)_(P\d+)_(C\d+)_[Tt](\d+)$"
    match = re.match(pattern1, basename)

    if match:
        prefix = match.group(1)  # e.g., "3500006851_B3"
        position = match.group(2)  # e.g., "P0"
        channel = match.group(3)  # e.g., "C2"
        timepoint = int(match.group(4))  # e.g., "001" -> 1

        # Full position identifier includes prefix and position
        full_position = f"{prefix}_{position}"

        return {"position": position, "channel": channel, "timepoint": timepoint, "full_position": full_position}

    # Pattern 2: Try to extract S# (scene), P# (position), C# (channel), and T# (timepoint)
    scene_match = re.search(r"_(S\d+)", basename)
    position_match = re.search(r"_(P\d+)", basename)
    channel_token = find_channel_token(basename)
    timepoint_match = re.search(r"_[Tt](\d+)", basename)

    if timepoint_match:
        timepoint = int(timepoint_match.group(1))
        # Use scene as position identifier if available, else P#
        if scene_match:
            position = scene_match.group(1)  # e.g., "S1"
        elif position_match:
            position = position_match.group(1)  # e.g., "P0"
        else:
            position = "P0"
        channel = f"C{int(channel_token.group(1))}" if channel_token else "C0"

        # Full position: everything before the channel marker (exclude channel from full_position)
        # This prevents double-channel suffixes like _C1_C1
        if channel_token:
            # Slice at the matched token itself. Rebuilding a search string from
            # the parsed int loses zero padding (_C01_ -> "C1"), and the search
            # would then land on the row-C well (_C11_) instead.
            chan_idx = channel_token.start()
            if chan_idx > 0:
                full_position = basename[:chan_idx]
            else:
                # Fallback: everything before timepoint
                tp_idx = basename.find(f"_T{timepoint_match.group(1)}")
                if tp_idx == -1:
                    tp_idx = basename.find(f"_t{timepoint_match.group(1)}")
                full_position = basename[:tp_idx] if tp_idx > 0 else basename
        else:
            # No channel found, use everything before timepoint
            tp_idx = basename.find(f"_T{timepoint_match.group(1)}")
            if tp_idx == -1:
                tp_idx = basename.find(f"_t{timepoint_match.group(1)}")
            full_position = basename[:tp_idx] if tp_idx > 0 else basename

        return {"position": position, "channel": channel, "timepoint": timepoint, "full_position": full_position}

    # Pattern 3: Just extract timepoint if nothing else works
    timepoint_match = re.search(r"(\d{3,})", basename)
    if timepoint_match:
        timepoint = int(timepoint_match.group(1))

        return {
            "position": "P0",
            "channel": "C0",
            "timepoint": timepoint,
            "full_position": basename.split("_")[0] if "_" in basename else basename,
        }

    logger.warning(f"Could not parse filename: {filename}")
    return None


def extract_timepoint_from_filename(filename: str) -> int | None:
    """Extract timepoint number from filename.

    Parameters
    ----------
    filename : str
        Filename to parse.

    Returns
    -------
    int or None
        Timepoint number, or None if not found.

    Examples
    --------
    >>> extract_timepoint_from_filename("data_T001_cp_masks.tif")
    1
    >>> extract_timepoint_from_filename("data_t042_cp_masks.tif")
    42
    """
    # Common patterns: _T001_, _t001_, _time001_, etc.
    patterns = [
        r"_[Tt](\d+)",  # _T001_ or _t001_
        r"_time(\d+)",  # _time001_
        r"_(\d{3,})",  # _001_ (3+ digits)
    ]

    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return int(match.group(1))

    return None


def sort_files_by_timepoint(file_list: list[str]) -> list[str]:
    """Sort files by timepoint number.

    Parameters
    ----------
    file_list : List[str]
        List of file paths to sort.

    Returns
    -------
    List[str]
        Sorted list of file paths by timepoint.
    """

    def get_timepoint_key(filepath):
        filename = os.path.basename(filepath)
        timepoint = extract_timepoint_from_filename(filename)
        return timepoint if timepoint is not None else 0

    return sorted(file_list, key=get_timepoint_key)


def group_files_by_position_and_channel(
    file_list: Sequence[str | Path],
) -> dict[tuple[str, str], list[tuple[str, int]]]:
    """Group files by position and channel.

    Parameters
    ----------
    file_list : List[str]
        List of file paths to group.

    Returns
    -------
    dict
        Dictionary mapping (position, channel) tuples to lists of (file_path, timepoint) tuples.
        Files within each group are sorted by timepoint.

    Examples
    --------
    >>> files = ["data_P0_C1_T001_cp_masks.tif", "data_P0_C1_T002_cp_masks.tif"]
    >>> grouped = group_files_by_position_and_channel(files)
    >>> list(grouped.keys())
    [('data_P0', 'C1')]
    """
    # A bare str is itself a Sequence[str], so it would iterate character by
    # character and silently produce nothing. Reject it where the mistake is
    # visible rather than returning an empty grouping.
    if isinstance(file_list, (str, Path)):
        raise TypeError(
            f"group_files_by_position_and_channel takes a sequence of paths, not a single "
            f"{type(file_list).__name__}. Pass [path] rather than path."
        )

    grouped_files = defaultdict(list)

    for file_path in file_list:
        filename = os.path.basename(file_path)
        parsed = parse_filename(filename)

        if parsed:
            key = (parsed["full_position"], parsed["channel"])
            # str(): the declared return is list[tuple[str, int]], and Path
            # elements are accepted on the way in.
            grouped_files[key].append((str(file_path), parsed["timepoint"]))

    # Sort files within each group by timepoint
    for key in grouped_files:
        grouped_files[key].sort(key=lambda x: x[1])

    return dict(grouped_files)


#: What a finished position leaves behind: its tracks, and the table that maps each mask label to
#: its track. ``save_tracking_data`` writes the tracks first and the table after them; it writes no
#: table for a position that has no tracks.
TRACKED_POSITION_FILES = ("tracking_data.json", "object_id_to_track_id.csv")
#: A ``tracking_data.json`` without tracks is a few bytes. One larger than this with no table beside
#: it was cut off before the table was saved.
_NO_TRACKS_JSON_MAX_BYTES = 4096
#: In a position's output folder while that position is being tracked. A position that finishes
#: whole loses it; one stopped part-way, or left with failed timepoints, keeps it. The files above
#: cannot tell on their own: pass 1 of a corrective run has already written both.
TRACKING_IN_PROGRESS_FILE = ".tracking_in_progress"


def position_output_dir(output_dir: str | Path, position: str, channel: str, single_channel: bool) -> Path:
    """The folder one position group's tracking output is written to.

    ``output_dir`` itself when its name already carries a scene id (``..._S0_tracked``), else
    ``<position>`` in single-channel mode and ``<position>_<channel>`` otherwise.
    """
    output_dir = Path(output_dir)
    if re.search(r"_S\d+", output_dir.name) is not None:
        return output_dir
    if single_channel:
        return output_dir / position
    return output_dir / f"{position}_{channel}"


def position_is_tracked(position_dir: str | Path) -> bool:
    """Whether a position already has its tracking output, so skip-if-exists may leave it as it is.

    Its tracks and its label table both exist, or its tracks file says there are no tracks (a
    position without objects, for which the tracker writes no table). A position that still
    carries the in-progress marker is not tracked, whatever files it holds.
    """
    tracks_json, label_table = (win_safe_path(Path(position_dir) / name) for name in TRACKED_POSITION_FILES)
    if os.path.exists(win_safe_path(Path(position_dir) / TRACKING_IN_PROGRESS_FILE)):
        return False
    if not os.path.isfile(tracks_json):
        return False
    if os.path.isfile(label_table):
        return True
    try:
        if os.path.getsize(tracks_json) > _NO_TRACKS_JSON_MAX_BYTES:
            return False
        with open(tracks_json, encoding="utf-8") as handle:
            return not json.load(handle)["tracks"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def mark_tracking_started(position_dir: str | Path) -> None:
    """Leave the in-progress marker in a position's output folder, creating the folder."""
    os.makedirs(win_safe_path(position_dir), exist_ok=True)
    with open(win_safe_path(Path(position_dir) / TRACKING_IN_PROGRESS_FILE), "w", encoding="utf-8") as handle:
        handle.write("Tracking of this position started and has not finished. BFS removes this file when it does.\n")


def mark_tracking_finished(position_dir: str | Path) -> None:
    """Remove the in-progress marker: the position's tracking output is whole."""
    Path(win_safe_path(Path(position_dir) / TRACKING_IN_PROGRESS_FILE)).unlink(missing_ok=True)


def split_tracked_groups(
    file_groups: dict[tuple[str, str], list[tuple[str, int]]],
    output_dir: str | Path,
    single_channel: bool,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], list[tuple[str, int]]]]:
    """Separate the position groups whose output exists from those still to track.

    Returns ``(tracked, pending)``: the ``(position, channel)`` keys of the groups that
    :func:`position_is_tracked` accepts, and the groups to track, in their original order.
    """
    tracked: list[tuple[str, str]] = []
    pending: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for key, files in file_groups.items():
        if position_is_tracked(position_output_dir(output_dir, key[0], key[1], single_channel)):
            tracked.append(key)
        else:
            pending[key] = files
    return tracked, pending


#: Threads that read one TIFF volume, each fetching TIFF_READ_GROUP_BYTES of strips per request.
TIFF_READ_WORKERS = 8
TIFF_READ_GROUP_BYTES = 32 << 20
#: How many strips decode at once, across EVERY read in the process. A strip is a few KB, so a decode call
#: holds the GIL about as long as the codec runs without it: 2 threads decoded a Fluo-N3DL-TRIF volume in
#: 5.6 s against 9.5 s for one, and 4 or 8 took 23-24 s, every call waiting its turn for the GIL. The
#: tracker reads a frame's mask and image side by side, so a per-call limit let two TRIF images decode on
#: 4 threads at once: 62 s each, against 26 s each for tifffile.imread.
TIFF_DECODE_WORKERS = 2
_DECODE_SLOTS = threading.Semaphore(TIFF_DECODE_WORKERS)
#: A streamed read decodes a stack a block of planes at a time: about STREAM_GROUP_BYTES a block,
#: STREAM_WORKERS blocks in flight, so what it holds does not grow with the stack.
STREAM_GROUP_BYTES = 64 << 20
STREAM_WORKERS = 4


def _strip_decoder(keyframe):
    """``decode(data, out)`` writing one strip straight into ``out`` (bytes), or None to use the page's decode.

    Only where the codec's output is the pixel bytes themselves (no predictor, native byte
    order, whole bytes per sample), and with the decompressor tifffile itself uses for that
    compression, so the values are the same.
    """
    import sys

    native = keyframe.dtype.itemsize == 1 or (keyframe.parent.byteorder == "<") == (sys.byteorder == "little")
    if (
        keyframe.predictor != 1
        or keyframe.fillorder != 1
        or not native
        or keyframe.bitspersample != 8 * keyframe.dtype.itemsize
    ):
        return None
    if keyframe.compression == tifffile.COMPRESSION.NONE:

        def copy(data, out):
            out[:] = data

        return copy
    try:
        codec = tifffile.TIFF.DECOMPRESSORS[keyframe.compression]
    except (KeyError, ValueError):
        return None
    return lambda data, out: codec(data, out=out)


@dataclass(frozen=True, eq=False)
class StripStack:
    """A single series of same-shaped, single-sample, strip-stored planes: the layout this module reads itself."""

    path: str
    shape: tuple[int, int, int]
    dtype: np.dtype
    rows_per_strip: int
    offsets: list[np.ndarray]
    counts: list[np.ndarray]
    keyframe: Any
    decode_into: Any

    @property
    def plane_bytes(self) -> int:
        return self.shape[1] * self.shape[2] * self.dtype.itemsize


def strip_stack(path: str | Path) -> StripStack | None:
    """``path``'s strip layout, or None for anything ``tifffile.imread`` must read.

    That is anything but a single series of several same-shaped, single-sample, strip-stored
    planes whose strips cover every row.
    """
    if tifffile is None:
        raise ImportError("tifffile is required to read TIFF volumes")
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        pages = list(series.pages)
        keyframe = pages[0].keyframe if pages else None
        if (
            keyframe is None
            or len(tf.series) != 1
            or keyframe.is_tiled
            or keyframe.samplesperpixel != 1
            or series.dtype != keyframe.dtype
            # What tifffile returns for a stack of several planes with no singleton axis; the
            # shape it gives anything else depends on how the file was described.
            or len(pages) < 2
            or tuple(series.shape) != (len(pages), keyframe.imagelength, keyframe.imagewidth)
            or min(keyframe.imagelength, keyframe.imagewidth) < 2
            or any(p is None or p.keyframe.hash != keyframe.hash for p in pages)
        ):
            return None
        rows_per_strip = int(min(keyframe.rowsperstrip or keyframe.imagelength, keyframe.imagelength))
        offsets = [np.asarray(p.dataoffsets, dtype=np.int64) for p in pages]
        counts = [np.asarray(p.databytecounts, dtype=np.int64) for p in pages]
        decode_into = _strip_decoder(keyframe)
    if any(len(o) * rows_per_strip < keyframe.imagelength for o in offsets):
        return None
    shape = (len(pages), int(keyframe.imagelength), int(keyframe.imagewidth))
    return StripStack(str(path), shape, np.dtype(series.dtype), rows_per_strip, offsets, counts, keyframe, decode_into)


def decode_planes(stack: StripStack, first: int, last: int, out: np.ndarray) -> None:
    """Planes ``first:last`` of ``stack`` into ``out``, a zeroed C-contiguous (last - first, H, W) array.

    The planes' bytes are read in one request through an unbuffered handle, then decoded
    strip by strip under ``_DECODE_SLOTS``. A strip whose compressed bytes equal a strip that
    decoded to all zeros is left untouched, so an empty page of ``out`` is never written.
    """
    height, width = stack.shape[1:]
    lo = min(int(stack.offsets[p].min()) for p in range(first, last))
    hi = max(int((stack.offsets[p] + stack.counts[p]).max()) for p in range(first, last))
    buf = bytearray(hi - lo)
    with open(stack.path, "rb", buffering=0) as fh:
        fh.seek(lo)
        view, got = memoryview(buf), 0
        while got < len(buf):
            n = fh.readinto(view[got:])
            if not n:
                raise OSError(f"{stack.path}: file ends at {lo + got}, strips run to {hi}")
            got += n
    source = memoryview(buf)
    row_bytes = width * out.itemsize
    rows_per_strip = stack.rows_per_strip
    empty: dict[int, bytes] = {}  # compressed length -> bytes of a strip that decoded to all zeros
    with _DECODE_SLOTS:
        for p in range(first, last):
            page = out[p - first].reshape(-1).view(np.uint8)
            for s, (o, c) in enumerate(zip(stack.offsets[p].tolist(), stack.counts[p].tolist(), strict=True)):
                data = source[o - lo : o - lo + c]
                if empty.get(c) == data:
                    continue
                row = s * rows_per_strip
                n_rows = min(rows_per_strip, height - row)
                target = page[row * row_bytes : (row + n_rows) * row_bytes]
                try:
                    if stack.decode_into is None:
                        raise ValueError
                    stack.decode_into(data, target)
                except ValueError:  # another codec, or a strip whose size is not its rows'
                    segment = np.asarray(stack.keyframe.decode(bytes(data), s)[0]).reshape(-1, width)
                    out[p - first, row : row + n_rows] = segment[:n_rows]
                if not target.any():
                    empty[c] = bytes(data)


class StripCache:
    """Decoded strips of one stack, ``(page, strip) -> rows``, least recently used dropped past ``max_bytes``.

    Box reads of a frame (the out-of-core corrective passes) visit neighbouring boxes in turn, and
    each would otherwise decode the same strips again.
    """

    def __init__(self, max_bytes: int) -> None:
        from collections import OrderedDict

        self.max_bytes, self.nbytes = int(max_bytes), 0
        self._items: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[int, int]) -> np.ndarray | None:
        with self._lock:
            rows = self._items.get(key)
            if rows is not None:
                self._items.move_to_end(key)
            return rows

    def put(self, key: tuple[int, int], rows: np.ndarray) -> None:
        with self._lock:
            if key in self._items:
                return
            self._items[key] = rows
            self.nbytes += rows.nbytes
            while self.nbytes > self.max_bytes and self._items:
                _, old = self._items.popitem(last=False)
                self.nbytes -= old.nbytes


def decode_rows(
    stack: StripStack, first: int, last: int, y0: int, y1: int, cache: StripCache | None = None
) -> np.ndarray:
    """Rows ``y0:y1`` of planes ``first:last`` of ``stack``, decoding only the strips that hold them.

    The values ``decode_planes`` gives for those rows: the same strips, decoded the same way.
    ``cache`` keeps decoded strips for the next box.
    """
    height, width = stack.shape[1:]
    rps = stack.rows_per_strip
    s0, s1 = y0 // rps, (y1 - 1) // rps + 1
    out = np.zeros((last - first, (s1 - s0) * rps, width), dtype=stack.dtype)
    fh = None
    try:
        for p in range(first, last):
            page = out[p - first]
            missing = []
            for s in range(s0, s1):
                rows = None if cache is None else cache.get((p, s))
                if rows is None:
                    missing.append(s)
                else:
                    page[(s - s0) * rps : (s - s0) * rps + rows.shape[0]] = rows
            if not missing:
                continue
            if fh is None:
                fh = open(stack.path, "rb", buffering=0)
            m0, m1 = missing[0], missing[-1] + 1
            offsets, counts = stack.offsets[p][m0:m1], stack.counts[p][m0:m1]
            lo, hi = int(offsets.min()), int((offsets + counts).max())
            fh.seek(lo)
            buf = bytearray(hi - lo)
            view, got = memoryview(buf), 0
            while got < len(buf):  # a raw read may return fewer bytes than asked
                n = fh.readinto(view[got:])
                if not n:
                    raise OSError(f"{stack.path}: file ends at {lo + got}, strips run to {hi}")
                got += n
            source = memoryview(buf)
            with _DECODE_SLOTS:
                for s in missing:
                    o, c = int(stack.offsets[p][s]), int(stack.counts[p][s])
                    n_rows = min(rps, height - s * rps)
                    rows = page[(s - s0) * rps : (s - s0) * rps + n_rows]
                    target = rows.reshape(-1).view(np.uint8)
                    data = source[o - lo : o - lo + c]
                    try:
                        if stack.decode_into is None:
                            raise ValueError
                        stack.decode_into(data, target)
                    except ValueError:  # another codec, or a strip whose size is not its rows'
                        segment = np.asarray(stack.keyframe.decode(bytes(data), s)[0]).reshape(-1, width)
                        rows[:] = segment[:n_rows]
                    if cache is not None:
                        cache.put((p, s), rows.copy())
    finally:
        if fh is not None:
            fh.close()
    return out[:, y0 - s0 * rps : y1 - s0 * rps]


def ordered_map(fn, items, workers: int):
    """``fn(item)`` for each of ``items``, run ``workers`` at a time and yielded in order.

    At most ``workers`` results exist beyond the one being consumed, so a stream of plane
    blocks holds a bounded number of them however long the stack is.
    """
    from collections import deque

    items = iter(items)
    pool = stream_pool()
    pending = deque(pool.submit(fn, item) for _, item in zip(range(max(1, int(workers))), items, strict=False))
    try:
        while pending:
            result = pending.popleft().result()
            nxt = next(items, _DONE)
            if nxt is not _DONE:
                pending.append(pool.submit(fn, nxt))
            yield result
    finally:
        for future in pending:
            future.cancel()


_DONE = object()
#: Threads every streamed read shares. One long-lived pool, not one per read: each new thread
#: can take its own glibc arena, and arenas keep what their threads freed, so a pool per frame
#: raised the resident peak of a CE x9 run from 2.5 to 3.5 GB.
STREAM_POOL_THREADS = 8
_STREAM_POOL = None
_STREAM_POOL_LOCK = threading.Lock()


def stream_pool():
    global _STREAM_POOL
    with _STREAM_POOL_LOCK:
        if _STREAM_POOL is None:
            from concurrent.futures import ThreadPoolExecutor

            _STREAM_POOL = ThreadPoolExecutor(max_workers=STREAM_POOL_THREADS, thread_name_prefix="tiff-stream")
        return _STREAM_POOL


def plane_ranges(stack: StripStack, group_bytes: int) -> list[tuple[int, int]]:
    """Consecutive ``(first, last)`` plane ranges of about ``group_bytes`` decoded, at least one plane each."""
    per = max(1, int(group_bytes) // max(1, stack.plane_bytes))
    depth = stack.shape[0]
    return [(z, min(z + per, depth)) for z in range(0, depth, per)]


def iter_plane_blocks(stack: StripStack, group_bytes: int = STREAM_GROUP_BYTES, workers: int = STREAM_WORKERS):
    """``(first plane, block)`` for ``stack`` in plane order, each block about ``group_bytes`` decoded."""

    def load(r: tuple[int, int]) -> tuple[int, np.ndarray]:
        block = np.zeros((r[1] - r[0], *stack.shape[1:]), dtype=stack.dtype)
        decode_planes(stack, r[0], r[1], block)
        return r[0], block

    yield from ordered_map(load, plane_ranges(stack, group_bytes), workers)


def read_tiff_volume(path: str | Path, workers: int = TIFF_READ_WORKERS) -> np.ndarray:
    """``tifffile.imread(path)`` for a stack of strip-stored planes, read by several threads.

    tifffile reads a file through one handle under a lock, so however many threads decode, the
    reads are one stream; on a WSL-mounted Windows drive that stream is 80-110 MB/s, and a
    Fluo-N3DL-TRIF intensity volume (2.4 GB of LZW on disk) took 28-39 s a frame -- the
    tracker's whole time per frame. Here each thread opens the file itself and reads a
    contiguous run of ~32 MB of strips in one request (8 threads: ~250-290 MB/s on the same
    drive); TIFF_DECODE_WORKERS decode at once in the whole process, each strip straight into the output
    with the codec tifffile uses (or the page's own ``decode`` for anything else), so the values
    are the same. A strip whose compressed bytes equal a strip that decoded to all zeros is not
    decoded again: the output starts as zeros, so it is left untouched (a Fluo-N3DL-TRIF marker
    mask is 443,625 strips, almost all empty, and its untouched pages take no memory).

    Anything but a single series of several same-shaped, single-sample, strip-stored planes is
    read by ``tifffile.imread``.
    """
    from concurrent.futures import ThreadPoolExecutor

    stack = strip_stack(path)
    if stack is None:
        return tifffile.imread(str(path))
    out = np.zeros(stack.shape, dtype=stack.dtype)
    groups: list[tuple[int, int]] = []
    start, size = 0, 0
    for i, c in enumerate(stack.counts):
        size += int(c.sum())
        if size >= TIFF_READ_GROUP_BYTES or i == len(stack.counts) - 1:
            groups.append((start, i + 1))
            start, size = i + 1, 0
    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(groups)))) as pool:
        for _ in pool.map(lambda g: decode_planes(stack, g[0], g[1], out[g[0] : g[1]]), groups):
            pass
    return out


def _read_sparse(file_path):
    """A mask's foreground in its own dtype, read a block of planes at a time (``frame_stream.read_frame``)."""
    from .frame_stream import read_frame

    return read_frame(file_path, keep_dtype=True).sparse


def _label_props(sparse):
    from .frame_stream import label_props

    return label_props(sparse)


def _mask_props(file_path):
    """``regionprops(tifffile.imread(file_path))``'s area, centroid and bbox, without the dense mask."""
    return _label_props(_read_sparse(file_path))


def _mask_props_out_of_core(file_path, ram_bytes: float | None = None):
    """``_mask_props`` of a mask scanned a z-slab at a time, never holding its foreground."""
    from .ooc_frames import label_props_from_scan, scan_frame

    if ram_bytes is None:
        return label_props_from_scan(scan_frame(file_path, keep_dtype=True))
    return label_props_from_scan(scan_frame(file_path, keep_dtype=True, ram_bytes=ram_bytes))


def load_single_mask(file_path: str, debug_mode: bool = False) -> np.ndarray | None:
    """Load a single mask file with error handling.

    Uses tifffile's memory-mapped reading where possible to reduce I/O overhead.
    The labels are uint16 while every id fits, else uint32 (``sparse_labels.as_mask_labels``):
    a uint16 cast wrapped every id above 65,535 onto another object.

    Parameters
    ----------
    file_path : str
        Path to mask file.
    debug_mode : bool, optional
        Enable verbose logging, by default False.

    Returns
    -------
    np.ndarray or None
        Loaded mask (uint16, or uint32 when an id exceeds 65,535), or None if loading failed.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 2429-2444
    """
    if tifffile is None:
        logger.error("tifffile not available, cannot load masks")
        return None

    try:
        mask = read_tiff_volume(file_path)
        held = as_mask_labels(mask, file_path)
        if debug_mode and held.dtype != mask.dtype:
            logger.warning(f"Converting mask {file_path} from {mask.dtype} to {held.dtype}")
        mask = held

        if debug_mode:
            size_mb = getattr(mask, "nbytes", 0) / 1e6
            logger.info(f"Loaded mask {file_path}: shape={mask.shape}, dtype={mask.dtype}, size={size_mb:.2f}MB")

        return mask

    except Exception as e:
        logger.error(f"ERROR loading {file_path}: {e}")
        return None


_MASK_SUFFIX = "_cp_masks"


def _image_stem(path: Path) -> str:
    name = path.name
    for ext in (".ome.tiff", ".ome.tif", ".tiff", ".tif"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return path.stem


def default_intensity_image_folder(masks_dir: str | Path) -> Path | None:
    """The preprocessed folder a project's masks were segmented from, or None.

    A BFS project writes ``<root>/preprocessed/<P>/...`` and segments it into
    ``<root>/segmented/<P>_<method>/...``, so the image folder is the ``preprocessed``
    subfolder whose name, plus ``_``, prefixes the segmented folder's name (the longest
    one when several do). Masks outside that layout have no default.
    """
    parts = Path(masks_dir).parts
    if "segmented" not in parts:
        return None
    idx = len(parts) - 1 - parts[::-1].index("segmented")
    if idx + 1 >= len(parts):
        return None
    seg_name = parts[idx + 1]
    preproc_root = Path(*parts[:idx]) / "preprocessed"
    if not preproc_root.is_dir():
        return None
    candidates = [p for p in preproc_root.iterdir() if p.is_dir() and seg_name.startswith(p.name + "_")]
    return max(candidates, key=lambda p: len(p.name)) if candidates else None


def resolve_bead_image_folder(
    bead_image_folder: str,
    intensity_image_folder: str,
    masks_dir: str | Path,
    *,
    explicit_param: str = "track_bead_image_folder",
) -> tuple[Path | None, str]:
    """The intensity volumes the bead filter reads: ``(folder, where it came from)``.

    Turning the filter on is meant to be enough, so the folder falls back from the
    explicit ``track_bead_image_folder`` to ``track_intensity_image_folder`` (the
    appearance term's images) to the project's own preprocessed folder for these masks.
    It never reads ``bead_path``: that is the Load Data bead STACK for channel alignment,
    a separate acquisition, not the volumes the masks were segmented from.

    ``explicit_param`` names the explicit folder's parameter in the messages, for another
    gate that resolves its images the same way (the mitotic resplit).

    Returns ``(None, problem)`` when nothing resolves. An explicit folder that is not a
    directory is a problem too, never silently replaced by a guess.
    """
    explicit = str(bead_image_folder or "").strip()
    if explicit:
        if Path(explicit).is_dir():
            return Path(explicit), explicit_param
        return None, f"{explicit_param}={explicit!r} is not a readable directory"
    intensity = str(intensity_image_folder or "").strip()
    if intensity and Path(intensity).is_dir():
        return Path(intensity), "track_intensity_image_folder"
    default = default_intensity_image_folder(masks_dir)
    if default is not None:
        return default, "the preprocessed folder these masks were segmented from"
    return None, (
        f"no intensity volumes found for {masks_dir}: the masks are not in a BFS project's "
        "segmented/ folder, so the preprocessed images they came from cannot be found, and "
        f"neither {explicit_param} nor track_intensity_image_folder names a folder"
    )


def _folders_under(root: str | Path) -> Iterator[tuple[str, Path, bool, list[str]]]:
    """``root`` and every folder under it, following symlinked folders.

    Yields ``(path, real path, direct, file names)`` per folder; ``direct`` is False once the
    walk has entered a link. A folder that leads back to one already walked through to reach
    it, or to a parent of one, is not entered, so a loop of links ends.
    """
    # For each folder still to be listed: the real paths walked through to reach it (its own
    # last), and whether the walk got there without entering a link.
    reached: dict[str, tuple[tuple[Path, ...], bool]] = {os.fspath(root): ((Path(root).resolve(),), True)}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        chain, direct = reached.pop(dirpath)
        kept = []
        for name in dirnames:
            # Resolved for every folder, not only symlinks: a Windows junction loops the same way.
            real = Path(dirpath, name).resolve()
            if not any(folder.is_relative_to(real) for folder in chain):
                reached[os.path.join(dirpath, name)] = ((*chain, real), direct and real == chain[-1] / name)
                kept.append(name)
        dirnames[:] = kept
        yield dirpath, chain[-1], direct, filenames


class _Route(NamedTuple):
    """One way to a file under a folder: its path, the file it is, whether it enters no link."""

    path: Path
    file: tuple[Path, str]  # real folder, file name: two routes to one file share it
    direct: bool


def _routes_under(root: str | Path) -> list[_Route]:
    """Every route to every file under ``root``, at any depth, following symlinked folders.

    ``Path.rglob`` does not descend into a symlinked folder, so a scene folder that is a link
    (to another disk, say) held no volumes as far as tracking could see, and the appearance
    term and the image gates were dropped without an error. A folder reached by its own path
    and by a link to it gives each of its files two routes; they are one file.
    """
    return sorted(
        _Route(Path(dirpath) / name, (real, name), direct)
        for dirpath, real, direct, names in _folders_under(root)
        for name in names
    )


def _preferred(routes: Sequence[_Route]) -> _Route:
    """Of routes to one file: the one that enters no link (``Path.rglob``'s), else the first by path."""
    return min(routes, key=lambda route: (not route.direct, route.path))


def intensity_volumes_in(folder: str | Path) -> list[Path]:
    """The TIFF volumes in ``folder``: its own, or when it holds none, those of its scene folders.

    A project's preprocessed folder keeps each scene in a subfolder, while a folder the
    user names is usually one scene's volumes directly. Masks are never included. Scene
    folders that are links are searched too, and a volume is listed once however many
    routes lead to it (see ``_routes_under``).
    """
    root = Path(folder)
    own = sorted(p for p in root.glob("*.tif*") if _MASK_SUFFIX not in p.name)
    if own:
        return own
    routes: dict[tuple[Path, str], list[_Route]] = defaultdict(list)
    for route in _routes_under(root):
        name = route.path.name
        if fnmatch(name, "*.tif*") and route.path.is_file() and _MASK_SUFFIX not in name:
            routes[route.file].append(route)
    return sorted(_preferred(to_one_file).path for to_one_file in routes.values())


def match_intensity_images(mask_files: Sequence[str | Path], image_folder: str | Path) -> dict[str, Path]:
    """Map each mask file (by ``str`` path) to the intensity volume it was segmented from.

    Segmentation names a mask ``<image stem>_cp_masks.tif``, so the image is the file in
    ``image_folder`` (searched recursively) with that stem. Segmentation can add a scene
    token to the stem, so a mask without an exact match falls back to the one image in a
    folder of the same name (the scene folder) with the same channel and timepoint.
    Masks with no unambiguous image are left out.

    The folders that are not links decide, as they did before linked folders were searched
    (see ``_routes_under``). A linked folder supplies the image only for a mask they leave
    without one, or when it is named like the mask's scene folder and holds a different file:
    a link changes a match only where its name says which image is meant. When several
    folders named like the scene hold different files for the mask, an image from a folder of
    another name is not kept either. Two routes to one file are one image.
    """
    routes = [
        route
        for route in _routes_under(image_folder)
        if route.path.is_file()
        and route.path.suffix.lower() in (".tif", ".tiff")
        and _MASK_SUFFIX not in route.path.name
    ]
    masks = [Path(mask) for mask in mask_files]
    direct = [route for route in routes if route.direct]
    plain, _ = _match_images(masks, direct)
    if len(direct) == len(routes):
        return {mask: route.path for mask, route in plain.items()}
    linked, undecided = _match_images(masks, routes)
    matches: dict[str, Path] = {}
    for mask in masks:
        old, new = plain.get(str(mask)), linked.get(str(mask))
        named = new is not None and new.path.parent.name == mask.parent.name
        chosen = new if old is None or (named and new.file != old.file) else old
        if new is None and str(mask) in undecided and old is not None and old.path.parent.name != mask.parent.name:
            chosen = None  # its scene's folders disagree: another folder's image is not the answer
        if chosen is not None:
            matches[str(mask)] = chosen.path
    return matches


def _match_images(masks: Sequence[Path], routes: Sequence[_Route]) -> tuple[dict[str, _Route], set[str]]:
    """Each mask's one image among the files ``routes`` lead to, by the route to return for it.

    Also the masks left without one because folders named like their scene hold several files for them.
    """
    by_stem: dict[str, list[_Route]] = defaultdict(list)
    by_key: dict[tuple[str, str, int], list[_Route]] = defaultdict(list)
    for route in routes:
        by_stem[_image_stem(route.path)].append(route)
        info = parse_filename(route.path.name)
        if info is not None:
            by_key[(route.path.parent.name, info["channel"], info["timepoint"])].append(route)

    matches: dict[str, _Route] = {}
    undecided: set[str] = set()
    for mask in masks:
        stem = _image_stem(mask)
        stem = stem[: -len(_MASK_SUFFIX)] if stem.endswith(_MASK_SUFFIX) else stem
        found = by_stem.get(stem, [])
        if len({route.file for route in found}) > 1:
            found = [route for route in found if route.path.parent.name == mask.parent.name]
        if not found:
            info = parse_filename(mask.name)
            if info is not None:
                found = by_key.get((mask.parent.name, info["channel"], info["timepoint"]), [])
        files = {route.file for route in found}
        if len(files) == 1:
            matches[str(mask)] = _preferred(found)
        elif files:  # more than one file is left only after the scene folder's name was applied
            undecided.add(str(mask))
    return matches, undecided


# Search radius for marker detections, in units of the median distance from a marker to
# its nearest neighbour. A minimum-cost assignment resolves a link longer than that
# spacing as long as the link is inside the radius; what breaks links is a radius too
# SHORT: a cell whose true partner lies beyond it takes a neighbour's instead. Measured by
# assigning the GT marker centroids of each consecutive frame pair (Fluo-N3DL-DRO,
# Fluo-N3DL-TRIC, Fluo-C2DL-Huh7; both sequences, 65,203 links) on distance with this
# radius: wrong + missed links pooled were 16 at 1.25 spacings, 6 at 1.5, 11 at 1.75, 9 at
# 2.0, 8 at 2.5 and 10 at 3.0 -- and 25 at 1.0 on Fluo-N3DL-DRO 01 alone.
MARKER_SEARCH_RADIUS_SPACINGS = 1.5


def estimate_search_radius(
    mask_files: list[str],
    sample_size: int = 5,
    anisotropy_ratio: float | None = None,
    z_scale: float | None = None,
    out_of_core: bool = False,
    ram_bytes: float | None = None,
) -> float:
    """Estimate a reasonable search radius based on average nucleus diameter.

    Samples a few mask files and computes average nucleus diameter using
    regionprops bounding box. Search radius is set to 2.5× the average diameter.

    For 3D masks with anisotropic voxels, accounts for Z extent scaled by
    anisotropy ratio to ensure search radius covers 3D movement.

    When the detections are stamped markers rather than segmentations
    (``plausibility_gates.detections_are_markers``) their diameter is the size of the
    stamp, not of the cell, and bounds nothing about how far the cell moves. The radius
    is then at least ``MARKER_SEARCH_RADIUS_SPACINGS`` times the median distance from a
    marker to its nearest neighbour in the same frame, measured with z scaled by
    ``z_scale`` (voxel_z / voxel_xy), else by ``anisotropy_ratio``, else isotropically.
    ``z_scale`` exists because the tracking run must not pass ``anisotropy_ratio``: that
    would also rescale the bounding-box diameter every segmentation's radius is built on.

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths.
    sample_size : int, optional
        Number of files to sample for estimation, by default 5.
    anisotropy_ratio : float, optional
        Z/XY anisotropy ratio (z_spacing / xy_pixel_size). If provided,
        Z extent is scaled to XY-equivalent pixels for proper 3D tracking.
        Typical values: 2-4 for confocal microscopy.
    out_of_core : bool, optional
        Measure each mask a z-slab at a time (``ooc_frames``, the same props) instead of
        holding its foreground.
    ram_bytes : float, optional
        Host-memory budget of each out-of-core scan (``track_ooc_ram_gb``); default ``scan_frame``'s.

    Returns
    -------
    float
        Estimated search radius in pixels. Returns 20.0 as fallback if estimation fails.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 3135-3158

    Examples
    --------
    >>> mask_files = ["data_T001_cp_masks.tif", "data_T002_cp_masks.tif"]
    >>> radius = estimate_search_radius(mask_files, sample_size=2, anisotropy_ratio=3.0)
    >>> print(f"Estimated radius: {radius:.2f} pixels")
    """
    if tifffile is None:
        logger.warning("tifffile not available, using default search radius")
        return 20.0

    diameters = []
    voxel_counts: list[int] = []
    marker_spacings: list[float] = []

    # Sample a few files for speed
    sample_files = sorted(mask_files)[:sample_size] if len(mask_files) > sample_size else mask_files

    for file_path in sample_files:
        try:
            props = _mask_props_out_of_core(file_path, ram_bytes) if out_of_core else _mask_props(file_path)
            counts = [int(p.area) for p in props]
            voxel_counts += counts
            if len(props) > 1 and detections_are_markers(counts):
                centroids = np.array([p.centroid for p in props], dtype=float)
                if centroids.shape[1] == 3:
                    centroids[:, 0] *= z_scale or anisotropy_ratio or 1.0
                marker_spacings += cKDTree(centroids).query(centroids, 2)[0][:, 1].tolist()

            for p in props:
                # For 3D masks (Z, Y, X), bbox is (min_z, min_y, min_x, max_z, max_y, max_x)
                # For 2D masks (Y, X), bbox is (min_y, min_x, max_y, max_x)
                bbox = p.bbox
                if len(bbox) == 6:
                    # 3D mask: extract extents
                    z_extent = bbox[3] - bbox[0]  # max_z - min_z (in Z slices)
                    y_extent = bbox[4] - bbox[1]  # max_y - min_y (in XY pixels)
                    x_extent = bbox[5] - bbox[2]  # max_x - min_x (in XY pixels)

                    # XY diameter is average of Y and X extents
                    xy_diameter = (y_extent + x_extent) / 2.0

                    # Convert Z extent to XY-equivalent pixels using anisotropy ratio
                    # anisotropy_ratio = z_spacing / xy_spacing
                    # z_physical = z_extent * z_spacing = z_extent * anisotropy_ratio * xy_spacing
                    # z_in_xy_pixels = z_physical / xy_spacing = z_extent * anisotropy_ratio
                    if anisotropy_ratio and anisotropy_ratio > 0:
                        z_diameter_xy_equiv = z_extent * anisotropy_ratio
                    else:
                        # Without anisotropy info, assume isotropic (ratio=1)
                        z_diameter_xy_equiv = z_extent

                    # Use the maximum extent as the effective diameter for search radius
                    # This ensures search radius covers movement in any direction
                    effective_diameter = max(xy_diameter, z_diameter_xy_equiv)
                    diameters.append(effective_diameter)

                elif len(bbox) == 4:
                    # 2D mask
                    y_extent = bbox[2] - bbox[0]  # max_y - min_y
                    x_extent = bbox[3] - bbox[1]  # max_x - min_x
                    xy_diameter = (y_extent + x_extent) / 2.0
                    diameters.append(xy_diameter)
                else:
                    # Fallback to equivalent_diameter
                    diameters.append(p.equivalent_diameter)

        except Exception as e:
            logger.warning(f"Could not process {file_path} for search radius estimation: {e}")
            continue

    if not diameters:
        logger.warning("Could not estimate search radius, using default value")
        return 20.0

    avg_diameter = np.median(diameters)  # Use median to be robust to outliers

    # A good search radius is typically 2-3x the average diameter
    search_radius = avg_diameter * 2.5

    logger.info(
        f"Estimated average nucleus diameter: {avg_diameter:.2f} pixels "
        f"(anisotropy_ratio={anisotropy_ratio}). "
        f"Setting search_radius to {search_radius:.2f} pixels."
    )

    if marker_spacings and detections_are_markers(voxel_counts):
        spacing = float(np.median(marker_spacings))
        if MARKER_SEARCH_RADIUS_SPACINGS * spacing > search_radius:
            search_radius = MARKER_SEARCH_RADIUS_SPACINGS * spacing
            logger.info(
                f"Detections are fixed-size markers ({np.bincount(voxel_counts).max()}/{len(voxel_counts)} share one "
                f"voxel count): their diameter bounds nothing about motion, so search_radius is "
                f"{MARKER_SEARCH_RADIUS_SPACINGS}x the median marker spacing {spacing:.2f} = {search_radius:.2f} pixels."
            )

    return float(search_radius)


def find_mask_files(
    input_dir: Path,
    pattern: str = "*_cp_masks.tif*",
    recursive: bool = True,
    channel_filter: int | str | None = None,
) -> list[Path]:
    """Find all mask files in input directory matching pattern.

    Parameters
    ----------
    input_dir : Path
        Directory to search for mask files.
    pattern : str, optional
        Glob pattern for mask files, by default "*_cp_masks.tif*".
    recursive : bool, optional
        If True, search recursively into subdirectories (scene folders).
        Default is True to support scene-specific subfolders like *_S0, *_S1.
    channel_filter : int or str, optional
        If provided, only return masks from this channel.
        Can be an integer (e.g., 1 for C1) or string pattern (e.g., "C1", "_C1_").
        This is used to filter nuclei masks from cyto masks when both exist.

    Returns
    -------
    List[Path]
        Sorted list of mask file paths.

    Examples
    --------
    >>> # Find all masks
    >>> mask_files = find_mask_files(Path("segment_output"))
    >>> print(f"Found {len(mask_files)} mask files")

    >>> # Find only nuclei channel masks (channel 1)
    >>> nuclei_masks = find_mask_files(Path("segment_output"), channel_filter=1)
    >>> print(f"Found {len(nuclei_masks)} nuclei mask files")
    """
    input_dir = Path(input_dir)

    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return []

    if not input_dir.is_dir():
        logger.error(f"Input path is not a directory: {input_dir}")
        return []

    # Search for mask files (recursively by default to find files in scene subfolders)
    if recursive:
        mask_files = sorted(input_dir.rglob(pattern))
    else:
        mask_files = sorted(input_dir.glob(pattern))

    # Apply channel filter if specified
    if channel_filter is not None:
        # Build channel pattern to match in filename
        if isinstance(channel_filter, int):
            # Integer channel index - match patterns like _C1_ or _C01_
            channel_patterns = [f"_C{channel_filter}_", f"_C{channel_filter:02d}_"]
        else:
            # String pattern - use as-is or wrap with underscores
            channel_str = str(channel_filter)
            if channel_str.startswith("_") or channel_str.endswith("_"):
                channel_patterns = [channel_str]
            else:
                channel_patterns = [f"_{channel_str}_", channel_str]

        # Filter files that match any of the channel patterns
        filtered_files = []
        for f in mask_files:
            fname = f.name
            if any(cp in fname for cp in channel_patterns):
                filtered_files.append(f)

        logger.info(
            f"Found {len(mask_files)} mask files, filtered to {len(filtered_files)} "
            f"for channel {channel_filter} in {input_dir}"
        )
        mask_files = filtered_files
    else:
        logger.info(f"Found {len(mask_files)} mask files in {input_dir} (recursive={recursive})")

    return mask_files


@dataclass
class MaskStatistics:
    """Comprehensive statistics from mask analysis for auto-tuning.

    Contains measurements from analyzing segmentation masks that can be used
    to automatically estimate tracking parameters.

    Attributes
    ----------
    sample_files : int
        Number of mask files analyzed.
    total_objects : int
        Total number of objects across all analyzed frames.
    objects_per_frame : float
        Average number of objects per frame.
    objects_per_frame_std : float
        Standard deviation of objects per frame.

    # Size statistics (in voxels for volume, pixels for 2D equivalent diameter)
    median_volume : float
        Median object volume in voxels.
    mean_volume : float
        Mean object volume in voxels.
    std_volume : float
        Standard deviation of volume.
    volume_cv : float
        Coefficient of variation of volume (std/mean).
    volume_percentiles : dict[str, float]
        Volume percentiles (5th, 25th, 50th, 75th, 95th).

    # Diameter statistics (XY-equivalent diameter)
    median_diameter : float
        Median equivalent diameter in pixels.
    mean_diameter : float
        Mean equivalent diameter in pixels.
    std_diameter : float
        Standard deviation of diameter.

    # 3D-specific statistics
    median_z_extent : float
        Median Z extent in slices.
    mean_z_extent : float
        Mean Z extent in slices.
    median_xy_extent : float
        Median XY extent in pixels.
    effective_3d_diameter : float
        Effective 3D diameter accounting for anisotropy.

    # Spatial statistics
    median_spacing : float
        Median nearest-neighbor distance between objects.
    mean_spacing : float
        Mean nearest-neighbor distance.
    density_per_volume : float
        Objects per unit volume (approximate).

    # Recommended parameters
    recommended_search_radius : float
        Recommended search radius (2.5 × median_diameter).
    estimated_anisotropy_ratio : float | None
        Estimated Z/XY anisotropy ratio from object shapes.

    # Metadata
    is_3d : bool
        Whether masks are 3D (have Z dimension).
    mask_shape : tuple
        Shape of the analyzed masks.
    """

    sample_files: int = 0
    total_objects: int = 0
    objects_per_frame: float = 0.0
    objects_per_frame_std: float = 0.0

    # Size statistics
    median_volume: float = 0.0
    mean_volume: float = 0.0
    std_volume: float = 0.0
    volume_cv: float = 0.0
    volume_percentiles: dict[str, float] = field(default_factory=dict)

    # Diameter statistics
    median_diameter: float = 0.0
    mean_diameter: float = 0.0
    std_diameter: float = 0.0

    # 3D-specific statistics
    median_z_extent: float = 0.0
    mean_z_extent: float = 0.0
    median_xy_extent: float = 0.0
    effective_3d_diameter: float = 0.0

    # Spatial statistics
    median_spacing: float = 0.0
    mean_spacing: float = 0.0
    density_per_volume: float = 0.0

    # Recommended parameters
    recommended_search_radius: float = 20.0
    estimated_anisotropy_ratio: float | None = None

    # Metadata
    is_3d: bool = False
    mask_shape: tuple = ()


def analyze_mask_population(
    mask_files: list[str],
    sample_size: int = 10,
    anisotropy_ratio: float | None = None,
) -> MaskStatistics:
    """Analyze mask population to extract comprehensive statistics for auto-tuning.

    Samples mask files and computes detailed statistics about object sizes,
    shapes, and spatial distribution. These statistics can be used to
    automatically estimate optimal tracking parameters.

    Parameters
    ----------
    mask_files : List[str]
        List of mask file paths.
    sample_size : int, optional
        Number of files to sample for analysis, by default 10.
    anisotropy_ratio : float, optional
        Z/XY anisotropy ratio. If provided, used for 3D diameter calculation.
        If None, will be estimated from object shapes.

    Returns
    -------
    MaskStatistics
        Comprehensive statistics about the mask population.

    Examples
    --------
    >>> mask_files = ["data_T001_cp_masks.tif", "data_T002_cp_masks.tif"]
    >>> stats = analyze_mask_population(mask_files, sample_size=5)
    >>> print(f"Median diameter: {stats.median_diameter:.1f} px")
    >>> print(f"Recommended search radius: {stats.recommended_search_radius:.1f} px")
    """
    if tifffile is None:
        logger.warning("tifffile not available, returning default statistics")
        return MaskStatistics()

    if not mask_files:
        logger.warning("No mask files provided")
        return MaskStatistics()

    # Sample files evenly across the dataset
    if len(mask_files) > sample_size:
        indices = np.linspace(0, len(mask_files) - 1, sample_size, dtype=int)
        sample_files = [mask_files[i] for i in indices]
    else:
        sample_files = mask_files

    # Collect statistics
    volumes = []
    xy_diameters = []
    z_extents = []
    xy_extents = []
    centroids = []
    objects_per_frame = []
    mask_shape = None
    is_3d = False

    for file_path in sample_files:
        try:
            sparse = _read_sparse(file_path)
            if mask_shape is None:
                mask_shape = sparse.shape
                is_3d = len(sparse.shape) == 3

            props = _label_props(sparse)
            objects_per_frame.append(len(props))

            for p in props:
                volumes.append(p.area)  # In 3D, area is actually volume
                bbox = p.bbox

                if len(bbox) == 6:
                    # 3D mask: (min_z, min_y, min_x, max_z, max_y, max_x)
                    z_extent = bbox[3] - bbox[0]
                    y_extent = bbox[4] - bbox[1]
                    x_extent = bbox[5] - bbox[2]

                    z_extents.append(z_extent)
                    xy_extent = (y_extent + x_extent) / 2.0
                    xy_extents.append(xy_extent)
                    xy_diameters.append(xy_extent)

                    # Store centroid for spacing calculation
                    centroids.append(p.centroid)

                elif len(bbox) == 4:
                    # 2D mask: (min_y, min_x, max_y, max_x)
                    y_extent = bbox[2] - bbox[0]
                    x_extent = bbox[3] - bbox[1]
                    xy_extent = (y_extent + x_extent) / 2.0
                    xy_extents.append(xy_extent)
                    xy_diameters.append(xy_extent)
                    centroids.append(p.centroid)

        except Exception as e:
            logger.warning(f"Could not process {file_path}: {e}")
            continue

    if not volumes:
        logger.warning("No objects found in sampled masks")
        return MaskStatistics()

    # Convert to numpy arrays
    volumes = np.array(volumes, dtype=float)
    xy_diameters = np.array(xy_diameters, dtype=float)
    objects_per_frame = np.array(objects_per_frame, dtype=float)

    # Calculate volume statistics
    median_volume = float(np.median(volumes))
    mean_volume = float(np.mean(volumes))
    std_volume = float(np.std(volumes))
    volume_cv = std_volume / mean_volume if mean_volume > 0 else 0.0

    volume_percentiles = {
        "5th": float(np.percentile(volumes, 5)),
        "25th": float(np.percentile(volumes, 25)),
        "50th": float(np.percentile(volumes, 50)),
        "75th": float(np.percentile(volumes, 75)),
        "95th": float(np.percentile(volumes, 95)),
    }

    # Calculate diameter statistics
    median_diameter = float(np.median(xy_diameters))
    mean_diameter = float(np.mean(xy_diameters))
    std_diameter = float(np.std(xy_diameters))

    # 3D-specific statistics
    median_z_extent = 0.0
    mean_z_extent = 0.0
    median_xy_extent = float(np.median(xy_extents)) if xy_extents else 0.0
    effective_3d_diameter = median_diameter

    estimated_aniso = anisotropy_ratio

    if z_extents:
        z_extents = np.array(z_extents, dtype=float)
        median_z_extent = float(np.median(z_extents))
        mean_z_extent = float(np.mean(z_extents))

        # Estimate anisotropy if not provided
        # Assume nuclei are roughly spherical, so Z extent should equal XY extent
        # in physical units. anisotropy_ratio = z_physical_per_voxel / xy_physical_per_pixel
        if anisotropy_ratio is None and median_xy_extent > 0 and median_z_extent > 0:
            # If nuclei are spherical, then: z_extent_pixels * z_spacing = xy_extent * xy_spacing
            # So: anisotropy = z_spacing / xy_spacing = xy_extent / z_extent
            estimated_aniso = median_xy_extent / median_z_extent
            estimated_aniso = max(1.0, min(10.0, estimated_aniso))  # Clamp to reasonable range

        # Calculate effective 3D diameter
        if anisotropy_ratio is not None:
            z_diameter_xy_equiv = median_z_extent * anisotropy_ratio
        elif estimated_aniso is not None:
            z_diameter_xy_equiv = median_z_extent * estimated_aniso
        else:
            z_diameter_xy_equiv = median_z_extent

        effective_3d_diameter = max(median_xy_extent, z_diameter_xy_equiv)

    # Calculate spacing statistics (nearest neighbor distances)
    median_spacing = 0.0
    mean_spacing = 0.0

    if len(centroids) >= 2:
        try:
            from scipy.spatial import cKDTree

            centroids_array = np.array(centroids)
            tree = cKDTree(centroids_array)
            # Find nearest neighbor for each point (excluding self)
            distances, _ = tree.query(centroids_array, k=2)
            nn_distances = distances[:, 1]  # Second closest (first is self with distance 0)
            median_spacing = float(np.median(nn_distances))
            mean_spacing = float(np.mean(nn_distances))
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"Could not calculate spacing: {e}")

    # Calculate density
    density_per_volume = 0.0
    if mask_shape and np.prod(mask_shape) > 0:
        total_volume = np.prod(mask_shape)
        avg_objects = np.mean(objects_per_frame) if len(objects_per_frame) > 0 else 0
        density_per_volume = avg_objects / total_volume * 1e6  # Objects per million voxels

    # Recommended parameters
    # Search radius: 2.5× median diameter for slow-moving cells
    recommended_search_radius = effective_3d_diameter * 2.5

    return MaskStatistics(
        sample_files=len(sample_files),
        total_objects=len(volumes),
        objects_per_frame=float(np.mean(objects_per_frame)),
        objects_per_frame_std=float(np.std(objects_per_frame)),
        median_volume=median_volume,
        mean_volume=mean_volume,
        std_volume=std_volume,
        volume_cv=volume_cv,
        volume_percentiles=volume_percentiles,
        median_diameter=median_diameter,
        mean_diameter=mean_diameter,
        std_diameter=std_diameter,
        median_z_extent=median_z_extent,
        mean_z_extent=mean_z_extent,
        median_xy_extent=median_xy_extent,
        effective_3d_diameter=effective_3d_diameter,
        median_spacing=median_spacing,
        mean_spacing=mean_spacing,
        density_per_volume=density_per_volume,
        recommended_search_radius=recommended_search_radius,
        estimated_anisotropy_ratio=estimated_aniso,
        is_3d=is_3d,
        mask_shape=mask_shape or (),
    )
