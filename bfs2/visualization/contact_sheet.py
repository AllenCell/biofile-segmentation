"""
Per-object orthogonal-projection contact sheets for annotation/prediction QC.

For every requested object this builds a small panel with xy / xz / yz
max-projections (intensity, with the object's mask contour drawn) and tiles
those panels into 10x10 (configurable) PNG "contact sheets", grouped into
subfolders by class. A companion CSV records the per-object metadata
(scene id, timepoint, object/track id, annotation class, prediction class,
class probability).

Design:
- The rendering/montage/filter/CSV logic here is pure ``numpy``/``pandas`` so it
  is fully unit-testable without a GPU, napari, or a display. (This is CPU
  display code operating on host arrays; ``cv2``/``imageio`` are numpy-only, so
  the ``get_array_module`` abstraction used by the processing pipeline does not
  apply here — mirroring the rest of ``bfs2/visualization``.)
- Text overlay (``cv2.putText``) and PNG writing (``imageio``) are lazy-imported
  and degrade gracefully when unavailable, so a missing optional dep never
  crashes an export (the sheet is still written, just without text labels).
- Volume access is an injected ``volume_provider`` callable, so the orchestrator
  can be driven by real on-disk loaders in the app and by fakes in tests.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from bfs2.utils.xp import get_array_module_from_array
from bfs2.visualization.sheet_geometry import SheetGeometry, write_layout_sidecar

logger = logging.getLogger(__name__)

# How many volumes are read and rendered at once. Each one is a whole read of
# every channel and both masks plus the per-volume reductions (bounding boxes,
# nucleus sizes, background statistics), and both halves release the GIL --
# tifffile decodes on its own threads, the reductions are numpy/scipy loops --
# so volumes run concurrently on threads. Every volume in flight is held whole
# in memory, which is why this is also the memory bound: N24 capped the loop at
# one live volume (~1.5 GB at (60, 2048, 2048)) after an unevicted cache held
# all of them at once, and a volume is only started when the RAM it needs is
# free (see volumes_to_start).
#
# Capped because the reads stop scaling almost at once. Measured on 40 real
# two-channel cell+nuclei volumes (152x1024x1024, 64 cores, files in the page
# cache): 0.97 s per volume one at a time, 0.77 at 2, 0.62 at 3, 0.70 at 4,
# 0.66 at 6. Reading alone floors at ~0.45-0.5 s per volume whether 1 or 8 are
# read at once and whether tifffile decodes on 4, 8 or 32 threads -- the limit
# is not threads but writing ~1.2 GB of freshly allocated memory per volume --
# so past 3 more workers only add volumes held in RAM.
VOLUME_WORKER_CAP = 3
# Cores per volume worker, so an 8-core machine runs two volumes rather than
# three on cores tifffile is already decoding on.
CORES_PER_VOLUME_WORKER = 4
# Threads splitting one mask's background statistics by z-plane. 8 is where it
# stopped improving on a 305x1400x1400 stack (0.52 s; 16 gave 0.44 s).
BACKGROUND_STATS_WORKERS = 8
# RAM left free for napari, the OS and everything else on the machine; a
# volume is not started if it would eat into this.
MEMORY_RESERVE_FRACTION = 0.2
# A volume's peak is about twice the arrays it ends up as: the provider holds
# the per-channel reads and their stacked copy at the same moment.
VOLUME_PEAK_FACTOR = 2

# Page writes are PNG encode + disk, also GIL-releasing, and each page is an
# independent file. Small pool: this runs after every panel is rendered, so it
# is a tail cost, not the main one.
PNG_WRITE_WORKERS = 4
# Threads building object panels within one volume. The per-object work is
# numpy -- a crop, three max-projections and a resize -- which releases the
# GIL, so this is real parallelism; and the volume is already in memory, so the
# threads share it rather than each paying to load it. 1 disables the pool,
# which is what the deterministic-order tests use.
#
# Measured on 200 objects in one 120x700x700 volume, 24 cores: 38.5s serial,
# 10.6s at 4 workers, 9.7s at 16, 10.0s at 24. The speedup plateaus near 4x
# because the per-object work is memory-bandwidth-bound, not CPU-bound -- so
# scaling with cores helps a small machine reach the plateau and does not push
# a large one past it. Parallelism ACROSS volumes is where more cores pay; see
# VOLUME_WORKER_CAP.
PANEL_WORKER_CAP = 16


def default_panel_workers(cpu_count: int | None = None) -> int:
    """Panel-building threads to use on this machine.

    Scales with the CPU count, so a 32-core workstation is not held to a
    laptop's four threads, and leaves one core for the reader thread that
    decompresses the next volume alongside this one.

    Capped because the work is memory-bandwidth-bound once enough threads are
    running: past that, more threads add contention rather than throughput, and
    each one holds another object crop alive.

    Never returns less than 1, so a machine that will not report its CPU count
    still builds sheets.
    """
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 4)
    return max(1, min(PANEL_WORKER_CAP, int(cores) - 1))


DEFAULT_PANEL_WORKERS = default_panel_workers()


def default_volume_workers(cpu_count: int | None = None) -> int:
    """Volumes to read and render at once on this machine, before RAM is checked.

    Never less than 1, so a machine that will not report its CPU count still
    exports, one volume at a time.
    """
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 4)
    return max(1, min(VOLUME_WORKER_CAP, int(cores) // CORES_PER_VOLUME_WORKER))


DEFAULT_VOLUME_WORKERS = default_volume_workers()

# Layout constants. Named because the exported layout sidecar reports them and a
# reviewer maps clicks back to tiles with them — a default argument changed in one
# of the three places below would silently desynchronise the sheet from its index.
GRID_GAP = 4  # between tiles on a page, and the page's outer margin
PANEL_GAP = 2  # between the xy / xz / yz panels inside one tile
# The caption strip's height is derived, not chosen. cv2.putText treats y as the
# BASELINE, so the last line needs room beneath it for descenders and for the
# slash in "V/V" and "N/C" -- at 45px the 4th baseline sat at y=44 with one pixel
# under it and that line came out clipped, which is exactly the line carrying
# those two ratios.
CAPTION_LINE_H = 11  # baseline-to-baseline spacing
CAPTION_FIRST_BASELINE = 11
CAPTION_MAX_LINES = 4
CAPTION_DESCENDER_PAD = 5  # below the last baseline
CAPTION_STRIP_H = CAPTION_FIRST_BASELINE + (CAPTION_MAX_LINES - 1) * CAPTION_LINE_H + CAPTION_DESCENDER_PAD

# A provider maps (scene_id, storage_timepoint) -> (intensity_zyx, mask_zyx),
# optionally with a third element: a second label volume sharing the primary
# mask's object ids (a nuclei mask beside a cell mask), outlined on the tile.
# Any array may be None when that scene/timepoint cannot be loaded.
# A multichannel intensity is (C, Z, Y, X) indexed by channel number, and the
# provider may then add a fourth and fifth element: the channel each mask was
# segmented from, which is the one its CNR is measured against.
VolumeProvider = Callable[
    [str, int],
    "tuple[np.ndarray | None, np.ndarray | None]"
    " | tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]"
    " | tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int | None, int | None]",
]


@dataclass
class ObjectRecord:
    """Metadata for one object to render onto a contact sheet."""

    scene_id: str
    object_id: int
    timepoint: int  # 1-based storage timepoint
    annotation_class: str = ""
    prediction_class: str = ""
    probability: float | None = None
    track_id: int | None = None
    # Measured during rendering, not supplied by the caller: the object's Z
    # centre of mass in voxels, and its voxel count.
    centroid_z: float | None = None
    n_voxels: int | None = None
    # Voxel count of the same object id in the second label volume, when the
    # session has one (cell mask + nuclei mask).
    n_voxels_overlay: int | None = None
    # This nucleus measured against the typical nucleus in the same stack —
    # filled by assign_relative_nucleus_volume once every record in the stack
    # has been measured, so it cannot be set at construction time.
    relative_nucleus_volume: float | None = None
    # Which population the median came from: "interphase" (that phase's nuclei),
    # "stack" (every nucleus in the stack) or "records" (only the exported
    # subset). Which one it is changes how the number should be read, so it
    # travels with it. See assign_relative_nucleus_volume.
    relative_nucleus_basis: str = ""
    # Which label volume held the nuclei in this object's stack — "primary",
    # "overlay", or "" when it could not be decided. Without it a blank
    # n_voxels_overlay is ambiguous: it means "no nucleus" only when the nuclei
    # are on the overlay side, and "no cell" when they are on the primary side.
    # A reviewer asking "which objects are missing their nucleus mask?" cannot
    # answer it from the other columns alone.
    nucleus_side: str = ""
    # Local contrast-to-noise for each compartment, measured against the
    # intensity volume this sheet displays. A nucleus whose CNR is low is not
    # reliably distinguishable from its surroundings, so its shape features are
    # measuring noise -- worth excluding from training, and worth carrying into
    # the corrections CSV so the right cut-off can be found from the labels
    # rather than guessed.
    nucleus_cnr: float | None = None
    cell_cnr: float | None = None

    def group_key(self, group_by: str) -> str:
        """Class label used to choose the object's subfolder."""
        if group_by == "prediction":
            return self.prediction_class or "unclassified"
        return self.annotation_class or "unlabeled"


# --------------------------------------------------------------------------- #
# Pure-numpy rendering helpers
# --------------------------------------------------------------------------- #
# ``find_objects`` sizes its output by the mask's *largest label value*, not by
# the number of objects present: it allocates one slot per label in 1..max, so a
# mask holding a handful of objects with very large ids (track-relabelled masks
# carry ids that grow with the movie) allocates proportionally to that maximum —
# ~56 bytes per label for a 3D mask (8 in the returned list, 48 in SciPy's C
# bookkeeping). Above this cap the per-object scan is used instead, which costs
# time but bounded memory. Real nucleus masks hold far fewer labels than this.
MAX_FIND_OBJECTS_LABEL = 1_000_000


def object_bounding_boxes(mask: np.ndarray) -> dict[int, tuple[slice, ...]] | None:
    """Bounding box of every label in ``mask``, from a single pass.

    ``crop_to_object`` locates its object with a full-volume ``mask ==
    object_id`` comparison. Rendering *n* objects out of one volume therefore
    costs *n* full scans of it (N28) — 4.5 ms per object on a (16, 512, 512)
    mask, and a contact-sheet export routinely renders hundreds. One
    ``scipy.ndimage.find_objects`` call yields every label's box from one pass,
    which the caller reuses for every object in that volume.

    Returns ``{label: slices}`` (labels absent from the mask are absent from the
    dict), or ``None`` when the boxes cannot be computed — a non-integer mask,
    which ``find_objects`` cannot label, or a sparse mask whose largest label
    exceeds :data:`MAX_FIND_OBJECTS_LABEL`. ``None`` means "fall back to the
    per-object scan", which is not the same as "no objects".
    """
    from scipy.ndimage import find_objects

    mask = np.asarray(mask)
    if not np.issubdtype(mask.dtype, np.integer):
        logger.debug(f"object_bounding_boxes: mask dtype {mask.dtype} is not integer; per-object scans will be used")
        return None
    max_label = int(mask.max(initial=0))
    if max_label > MAX_FIND_OBJECTS_LABEL:
        logger.debug(
            f"object_bounding_boxes: max label {max_label} exceeds {MAX_FIND_OBJECTS_LABEL}; "
            "per-object scans will be used"
        )
        return None
    return {label: sl for label, sl in enumerate(find_objects(mask), start=1) if sl is not None}


def object_crop_slices(
    mask: np.ndarray,
    object_id: int,
    pad: int = 2,
    bbox: tuple[slice, ...] | None = None,
) -> tuple[slice, ...] | None:
    """Padded bounding-box slices for one object, or ``None`` when absent.

    Separate from :func:`crop_to_object` so a second label volume (the nuclei
    mask alongside the cell mask) can be cropped to the *same* window: the two
    crops have to line up pixel for pixel to be drawn on one tile.
    """
    mask = np.asarray(mask)
    if bbox is None:
        obj = mask == object_id
        if not obj.any():
            return None
        coords = np.where(obj)
        mins = [int(c.min()) for c in coords]
        maxs = [int(c.max()) + 1 for c in coords]
    else:
        mins = [int(s.start) for s in bbox]
        maxs = [int(s.stop) for s in bbox]
    lo = [max(0, m - pad) for m in mins]
    hi = [min(dim, m + pad) for m, dim in zip(maxs, mask.shape, strict=False)]
    return tuple(slice(a, b) for a, b in zip(lo, hi, strict=False))


# Enough background voxels to estimate a standard deviation from. A plane too
# sparse to reach it borrows from its neighbours rather than returning a noisy
# SD. Same value as bfs2.training.volumetric_eval.local_object_cnr.
CNR_MIN_BACKGROUND_VOXELS = 20000
# Below this, an object is not reliably distinguishable from its surroundings
# and its shape features are measuring noise. Suggested as a QC flag rather
# than applied, because the right cut-off is dataset-dependent and finding it
# is what the reviewer is doing.
DEFAULT_MIN_CNR = 3.0


def plane_background_stats(intensity: Any, labels: Any, planes: Sequence[int] | None = None) -> tuple[Any, Any, Any]:
    """Per-z-plane ``(count, sum, sum_of_squares)`` over voxels in no mask.

    Three whole-volume reductions, once per volume, after which every object's
    CNR is a slice-and-sum over planes -- so a stack with hundreds of objects
    costs one pass, not one per object.

    ``planes`` restricts the work to those z-planes, leaving the rest zero; see
    :func:`object_background_stats` for when that is exact.

    Backend follows the input via ``get_array_module_from_array``, so the same
    code runs on CuPy when the caller hands it device arrays, matching
    ``volumetric_eval.local_object_cnr``.
    """
    xp = get_array_module_from_array(intensity)
    values = xp.asarray(intensity)
    label_volume = xp.asarray(labels)
    n_planes = int(values.shape[0])
    counts = xp.zeros(n_planes, dtype=xp.float64)
    sums = xp.zeros(n_planes, dtype=xp.float64)
    squares = xp.zeros(n_planes, dtype=xp.float64)
    todo = range(n_planes) if planes is None else planes

    # One plane at a time. Whole-volume expressions here were a ~20 GB peak per
    # mask on a 305x1400x1400 stack -- a float64 copy of the volume, plus one
    # per where() and one for the squares -- which on a real export meant
    # minutes of swapping per scene. Per plane the same arithmetic peaks at a
    # few tens of MB.
    #
    # The background voxels are gathered and reduced with a dot product rather
    # than with `sum(where=)`, whose masked reduction is not vectorised: 1.29 s
    # against 1.97 s per mask on that stack, the same sums. Each plane is
    # independent and numpy releases the GIL for all of it, so the planes are
    # also spread over threads (0.52 s at 8). CuPy keeps the serial loop: the
    # device is already parallel, and threads would only contend for it.
    def one_plane(z: int) -> None:
        background = values[z][label_volume[z] == 0].astype(xp.float64)
        counts[z] = background.size
        if background.size:
            sums[z] = background.sum()
            squares[z] = background @ background

    if xp is np and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=min(BACKGROUND_STATS_WORKERS, len(todo))) as pool:
            list(pool.map(one_plane, todo))
    else:
        for z in todo:
            one_plane(z)
    return counts, sums, squares


def object_background_stats(intensity: Any, labels: Any, windows: Sequence[tuple[slice, ...]]) -> tuple[Any, Any, Any]:
    """:func:`plane_background_stats` for only the planes these objects span.

    ``local_cnr`` reads the planes of its object's own box, and widens past
    them only when they hold fewer than ``CNR_MIN_BACKGROUND_VOXELS`` background
    voxels. So when every object's own planes reach that, statistics for just
    those planes give exactly the CNR the full set would; when any falls short
    every plane is computed, which is exact too. An export renders a handful of
    objects per volume, so this is usually a fraction of the stack: their
    planes are all that is ever read.
    """
    planes = sorted({z for window in windows for z in range(*window[0].indices(np.shape(labels)[0])[:2])})
    stats = plane_background_stats(intensity, labels, planes=planes)
    if any(float(stats[0][window[0]].sum()) < CNR_MIN_BACKGROUND_VOXELS for window in windows):
        return plane_background_stats(intensity, labels)
    return stats


def cnr_intensity(intensity: Any, labels: Any, channel: int | None = None) -> Any:
    """The ``(Z, Y, X)`` intensity a label volume's CNR is measured against, or None.

    A single-channel intensity is the one the sheet displays, so every mask is
    measured against it. A stacked ``(C, Z, Y, X)`` one is indexed by channel
    number, and each mask is measured against the channel it was segmented
    from -- a nucleus against the nuclear marker, a cell against the membrane
    -- which is ``channel``. Without it there is no defensible choice, and None
    leaves the CNR blank rather than measuring a nucleus against the membrane.
    """
    if intensity is None or labels is None:
        return None
    if np.shape(intensity) == np.shape(labels):
        return intensity
    if channel is None or np.ndim(intensity) != np.ndim(labels) + 1 or not 0 <= channel < len(intensity):
        return None
    plane = intensity[channel]
    return plane if np.shape(plane) == np.shape(labels) else None


def _assign_cnr(
    record: ObjectRecord,
    intensity: np.ndarray | None,
    mask: np.ndarray,
    overlay_mask: np.ndarray | None,
    nucleus_side: str,
    stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    bbox: tuple[slice, ...] | None = None,
    overlay_intensity: np.ndarray | None = None,
    overlay_bbox: tuple[slice, ...] | None = None,
) -> None:
    """Measure each compartment's local CNR and file it under the right name.

    ``nucleus_side`` decides which label volume holds the nuclei, so the numbers
    land in ``nucleus_cnr`` and ``cell_cnr`` rather than in "primary"/"overlay"
    columns a reader would have to decode. When the side could not be decided
    the primary volume is treated as the nuclei one, which is the single-mask
    case.

    ``intensity`` is what the primary mask is measured against and
    ``overlay_intensity`` what the overlay is (see :func:`cnr_intensity`);
    either may be None, which leaves that compartment's CNR blank.
    """
    stats = stats if stats is not None else {}
    primary = (
        local_cnr(intensity, mask, record.object_id, stats.get("primary"), bbox=bbox) if intensity is not None else None
    )
    overlay = None
    if overlay_intensity is not None and overlay_mask is not None and np.shape(overlay_mask) == np.shape(mask):
        # The overlay gets its own box: this object can occupy a different
        # extent in the second mask, and reusing the primary's would clip it.
        overlay = local_cnr(overlay_intensity, overlay_mask, record.object_id, stats.get("overlay"), bbox=overlay_bbox)
    if nucleus_side == "overlay":
        record.nucleus_cnr, record.cell_cnr = overlay, primary
    else:
        record.nucleus_cnr, record.cell_cnr = primary, overlay


def local_cnr(
    intensity: np.ndarray | None,
    labels: np.ndarray,
    object_id: int,
    stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    min_bg_voxels: int = CNR_MIN_BACKGROUND_VOXELS,
    bbox: tuple[slice, ...] | None = None,
) -> float | None:
    """``(object_mean - background_mean) / background_sd`` on the object's planes.

    The background is taken from voxels in **no** mask, on the z-planes the
    object itself spans -- not from the whole stack. A whole-volume background
    is depth-biased in a thick specimen: out-of-focus and scattered light is
    largest where the most tissue lies beyond the focal plane, so one global
    background overstates contrast at one end of the stack and understates it
    at the other.

    Taking background where the labels are zero, rather than everywhere outside
    *this* object, keeps a bright neighbour out of the noise estimate -- it
    would otherwise inflate the background mean and sink the score of an object
    that is perfectly visible.

    ``bbox`` is the object's bounding box, and passing it is what keeps this
    cheap. The object's mean needs only the object's own voxels, so nothing
    larger than that box is ever materialised. Indexing a float64 copy of the
    whole volume with a whole-volume boolean instead cost several GB *per
    object*, and with a thread per object that is tens of GB in flight -- which
    on a real export was a sawtooth between 60 and 175 GB and a third of the
    CPU busy, because it was allocating rather than computing.

    ``stats`` is :func:`plane_background_stats` for this volume, computed once
    and shared, so the background side is a slice-and-sum over z.

    This is the definition ``bfs2.training.volumetric_eval.local_object_cnr``
    uses, for one object at a time rather than vectorised over every label; the
    two must stay in step, because a QC threshold found here is read against
    numbers produced there.

    Returns None when the object is absent, or when there is no background or
    no spread to divide by -- undefined rather than zero, and a zero would read
    as "terrible contrast" instead of "not measurable".
    """
    if intensity is None:
        return None
    xp = get_array_module_from_array(intensity)
    label_volume = xp.asarray(labels)
    values = xp.asarray(intensity)
    if values.shape != label_volume.shape or label_volume.ndim != 3:
        return None

    window = bbox if bbox is not None else object_crop_slices(label_volume, object_id, pad=0)
    if window is None:
        return None
    inside = label_volume[window] == int(object_id)
    if not bool(inside.any()):
        return None
    signal_mean = float(values[window][inside].astype(xp.float64).mean())

    counts, sums, squares = stats if stats is not None else plane_background_stats(values, label_volume)
    # The box's z-range IS the object's z-extent, so the planes come from it
    # rather than from another whole-volume reduction.
    n_planes = int(label_volume.shape[0])
    lo = int(window[0].start or 0)
    hi = int(window[0].stop if window[0].stop is not None else n_planes)
    while float(counts[lo:hi].sum()) < min_bg_voxels and (lo > 0 or hi < n_planes):
        lo = max(0, lo - 1)
        hi = min(n_planes, hi + 1)

    n_bg = float(counts[lo:hi].sum())
    if n_bg <= 1:
        return None
    mean_bg = float(sums[lo:hi].sum()) / n_bg
    variance = max(float(squares[lo:hi].sum()) / n_bg - mean_bg * mean_bg, 0.0)
    sd_bg = variance**0.5
    if sd_bg <= 0:
        return None
    cnr = (signal_mean - mean_bg) / sd_bg
    return float(cnr) if np.isfinite(cnr) else None


def crop_to_object(
    intensity: np.ndarray | None,
    mask: np.ndarray,
    object_id: int,
    pad: int = 2,
    bbox: tuple[slice, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop the intensity + boolean object mask to the object's 3D bounding box.

    Returns ``(intensity_crop, mask_bool_crop)`` or ``None`` when the object is
    absent from the mask. ``intensity`` may be ``None`` (a zero crop is returned
    so mask-only rendering still works).

    ``bbox`` is the object's un-padded bounding box (as returned by
    :func:`object_bounding_boxes`). When given, the full-volume scan that would
    otherwise locate the object is skipped and only the padded box is compared.
    """
    mask = np.asarray(mask)
    sl = object_crop_slices(mask, object_id, pad=pad, bbox=bbox)
    if sl is None:
        return None
    mask_crop = mask[sl] == object_id
    if not mask_crop.any():
        return None
    if intensity is None:
        intensity_crop = np.zeros(mask_crop.shape, dtype=np.float32)
    else:
        intensity = np.asarray(intensity)
        if intensity.ndim == mask.ndim + 1:
            # (C, Z, Y, X) multi-channel: crop every channel, channel axis first.
            intensity_crop = intensity[(slice(None), *sl)].astype(np.float32, copy=False)
        else:
            intensity_crop = intensity[sl].astype(np.float32, copy=False)
    return intensity_crop, mask_crop


def object_centroid_z(
    mask: np.ndarray,
    object_id: int,
    bbox: tuple[slice, ...] | None = None,
) -> float | None:
    """Z centre of mass of one object, in voxels (``centroid_z`` elsewhere).

    A contact-sheet tile is an orthogonal max-projection, so two nuclei stacked
    in Z look the same as one — the Z centre is what distinguishes them when
    curating a training set, and it names the slice to navigate to in napari.

    ``bbox`` is the object's un-padded bounding box from
    :func:`object_bounding_boxes`; passing it confines the scan to that box
    instead of the whole volume. Returns ``None`` when the object is absent.
    """
    mask = np.asarray(mask)
    sub = mask[bbox] if bbox is not None else mask
    z_indices = np.nonzero(np.asarray(sub) == object_id)[0]
    if z_indices.size == 0:
        return None
    z_start = int(bbox[0].start) if bbox is not None else 0
    return float(z_indices.mean()) + z_start


def orthogonal_max_projections(volume: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (xy, xz, yz) max-projections of a (Z, Y, X) volume.

    - xy: max over Z -> (Y, X)
    - xz: max over Y -> (Z, X)
    - yz: max over X -> (Z, Y)
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D (Z, Y, X) volume, got shape {volume.shape}")
    xy = volume.max(axis=0)
    xz = volume.max(axis=1)
    yz = volume.max(axis=2)
    return xy, xz, yz


def normalize_to_uint8(
    img: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    where: np.ndarray | None = None,
) -> np.ndarray:
    """Percentile-stretch a 2D array to uint8 (handles flat/empty images).

    ``where`` restricts the percentiles to a subset of pixels — the object's
    own footprint — so the stretch is set by the cell rather than by whatever
    background happens to share its bounding box. Ignored when it selects
    nothing, which would leave no data to compute a range from.
    """
    img = np.asarray(img, dtype=np.float32)
    if img.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)
    sample = img
    if where is not None:
        selected = img[np.asarray(where, dtype=bool)]
        if selected.size:
            sample = selected
    lo = float(np.percentile(sample, low_pct))
    hi = float(np.percentile(sample, high_pct))
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    scaled = (img - lo) / (hi - lo)
    return (np.clip(scaled, 0.0, 1.0) * 255.0).astype(np.uint8)


def boundary_mask_2d(mask2d: np.ndarray) -> np.ndarray:
    """Boolean edge pixels of a 2D mask (object pixels adjacent to background)."""
    m = np.asarray(mask2d).astype(bool)
    if m.size == 0:
        return m
    edge = np.zeros_like(m)
    edge[:-1, :] |= m[:-1, :] != m[1:, :]
    edge[1:, :] |= m[1:, :] != m[:-1, :]
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    edge[:, 1:] |= m[:, 1:] != m[:, :-1]
    return edge & m


def resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbor resize of a 2D (gray) or 3D (H, W, C) image."""
    img = np.asarray(img)
    in_h, in_w = img.shape[:2]
    if in_h == 0 or in_w == 0:
        shape = (out_h, out_w) + img.shape[2:]
        return np.zeros(shape, dtype=img.dtype)
    ys = (np.arange(out_h) * in_h // out_h).clip(0, in_h - 1)
    xs = (np.arange(out_w) * in_w // out_w).clip(0, in_w - 1)
    return img[ys][:, xs]


# Per-channel tints for the multi-channel merge. Cyan + magenta is the
# conventional two-colour pairing: the two are easy to tell apart (including
# for the common colour-vision deficiencies), their overlap reads as white,
# and neither collides with the yellow mask contour drawn on top.
CHANNEL_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 255, 255),  # cyan
    (255, 0, 255),  # magenta
    (0, 255, 0),  # green
    (255, 160, 0),  # orange
)

# Per-channel brightness weights for the merge, matched to CHANNEL_RGB.
#
# Channel 0 is typically the membrane/cytoplasm marker (CAAX) — useful as
# context, but at full weight its cyan floods the cell interior and buries the
# nuclei signal that the sheet is actually being reviewed for. Damping it keeps
# the outline readable while letting channel 1 dominate where they overlap.
CHANNEL_WEIGHTS: tuple[float, ...] = (0.45, 1.0, 0.8, 0.8)

# Contour colour for the second label volume (the nuclei mask drawn inside a
# cell crop). Spring green is distinct from the primary yellow contour, from
# both channel tints (cyan/magenta), and from the red/gold attention borders.
OVERLAY_CONTOUR_RGB: tuple[int, int, int] = (0, 255, 128)

# Default thumbnail edge in px. Bumped from 96 so each cell renders 50% larger.
DEFAULT_THUMB = 144


def _projection_to_rgb(
    intensity_proj: np.ndarray | Sequence[np.ndarray],
    mask_proj: np.ndarray,
    thumb: int,
    contour_rgb: tuple[int, int, int],
    channel_rgb: Sequence[tuple[int, int, int]] = CHANNEL_RGB,
    channel_weights: Sequence[float] = CHANNEL_WEIGHTS,
    overlay_proj: np.ndarray | None = None,
    overlay_rgb: tuple[int, int, int] = OVERLAY_CONTOUR_RGB,
) -> np.ndarray:
    """One projection -> (thumb, thumb, 3) uint8 RGB with mask contour drawn.

    ``intensity_proj`` is a single 2D projection, rendered greyscale as before,
    or a sequence of them (one per channel) which are tinted per
    ``channel_rgb`` and additively merged. Each channel is contrast-stretched
    independently, so a dim second channel stays visible next to a bright one.

    ``overlay_proj`` is a second mask projection (the nuclei mask inside a cell
    crop) drawn in ``overlay_rgb``, so a cell holding two nuclei is
    distinguishable from one nucleus smeared by the Z projection.
    """
    projs = list(intensity_proj) if isinstance(intensity_proj, (list, tuple)) else [intensity_proj]
    # Both of these are IndexError/ZeroDivisionError a few lines down, thrown
    # from inside a numpy expression that says nothing about which caller
    # passed what. Fail here instead, naming the bad input.
    if not projs:
        raise ValueError(
            "intensity_proj is empty; pass at least one 2D projection (a single array, or one array per channel)."
        )
    if len(projs) > 1 and not len(channel_rgb):
        raise ValueError(
            f"channel_rgb is empty but {len(projs)} channels were given; "
            "provide one RGB tint per channel (see CHANNEL_RGB)."
        )
    if len(projs) > 1 and not len(channel_weights):
        # Same modulo-by-zero as channel_rgb, one line further into the loop.
        raise ValueError(
            f"channel_weights is empty but {len(projs)} channels were given; "
            "provide one weight per channel (see CHANNEL_WEIGHTS)."
        )
    footprint = np.asarray(mask_proj) > 0
    if len(projs) == 1:
        gray = normalize_to_uint8(projs[0], where=footprint)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        # Float accumulator: two saturated channels sum past 255 before clip,
        # and the per-channel weights below are fractional.
        acc = np.zeros((*np.shape(projs[0]), 3), dtype=np.float32)
        for i, proj in enumerate(projs):
            gray = normalize_to_uint8(proj, where=footprint).astype(np.float32)
            tint = np.asarray(channel_rgb[i % len(channel_rgb)], dtype=np.float32) / 255.0
            weight = channel_weights[i % len(channel_weights)]
            acc += gray[:, :, None] * tint[None, None, :] * weight
        rgb = np.clip(acc, 0.0, 255.0).astype(np.uint8)
    edge = boundary_mask_2d(mask_proj)
    if edge.any():
        rgb[edge] = np.array(contour_rgb, dtype=np.uint8)
    if overlay_proj is not None:
        # Drawn after the primary contour so the nuclei outline stays visible
        # where a nucleus touches the cell boundary.
        overlay_edge = boundary_mask_2d(overlay_proj)
        if overlay_edge.any():
            rgb[overlay_edge] = np.array(overlay_rgb, dtype=np.uint8)
    return resize_nearest(rgb, thumb, thumb)


# Attention borders. The probability text on a 144 px tile is small enough that
# scanning a sheet for the cells that need review is genuinely hard, so the two
# review-worthy states get a coloured frame instead:
#
#   red    - the classifier disagrees with the training label you assigned
#   yellow - the classifier returned its "uncertain" placeholder
#
# Red wins when both apply: a disagreement on a cell you have already labelled
# is the stronger signal, since it points at either a model error or a
# mislabelled training example.
DISAGREEMENT_RGB: tuple[int, int, int] = (255, 40, 40)
UNCERTAIN_RGB: tuple[int, int, int] = (255, 215, 0)
ATTENTION_BORDER_PX = 4


def is_disagreement(record: ObjectRecord) -> bool:
    """True when a human label and a model label both exist and differ.

    This is exactly an off-diagonal cell of the confusion matrix: the objects
    the model called differently from the human. They are the ones worth a
    second look before the next training round, because each is either a model
    error or a mislabelled training example — and only a human can say which.

    Only compares when BOTH labels exist: an unannotated cell cannot disagree
    with anything.
    """
    annotation = str(record.annotation_class or "").strip()
    prediction = str(record.prediction_class or "").strip()
    return bool(annotation and prediction and annotation.lower() != prediction.lower())


def disagreement_records(records: Iterable[ObjectRecord]) -> list[ObjectRecord]:
    """The subset of ``records`` the model and the human labelled differently."""
    return [rec for rec in records if is_disagreement(rec)]


def attention_border_color(record: ObjectRecord) -> tuple[int, int, int] | None:
    """Border colour for a tile, or None when it needs no attention.

    Boxing every prediction would defeat the purpose of drawing the eye, so
    only a disagreement or an explicit "uncertain" is framed.
    """
    from bfs2.classification.annotation_csv import UNCERTAIN_LABEL

    if is_disagreement(record):
        return DISAGREEMENT_RGB
    if str(record.prediction_class or "").strip().lower() == UNCERTAIN_LABEL:
        return UNCERTAIN_RGB
    return None


def draw_attention_border(
    panel: np.ndarray, color: tuple[int, int, int], width: int = ATTENTION_BORDER_PX
) -> np.ndarray:
    """Draw a filled frame just inside the panel edges. Returns a new array."""
    out = np.array(panel, copy=True)
    if out.ndim != 3 or out.shape[2] != 3:
        return out
    h, w = out.shape[:2]
    width = max(1, min(int(width), h // 2, w // 2))
    rgb = np.asarray(color, dtype=np.uint8)
    out[:width, :, :] = rgb
    out[h - width :, :, :] = rgb
    out[:, :width, :] = rgb
    out[:, w - width :, :] = rgb
    return out


def build_object_panel(
    intensity_crop: np.ndarray,
    mask_crop: np.ndarray,
    thumb: int = DEFAULT_THUMB,
    gap: int = PANEL_GAP,
    contour_rgb: tuple[int, int, int] = (255, 255, 0),
    channel_rgb: Sequence[tuple[int, int, int]] = CHANNEL_RGB,
    channel_weights: Sequence[float] = CHANNEL_WEIGHTS,
    mask_to_object: bool = False,
    overlay_mask_crop: np.ndarray | None = None,
    overlay_contour_rgb: tuple[int, int, int] = OVERLAY_CONTOUR_RGB,
) -> np.ndarray:
    """Render xy|xz|yz projections of one object into a single RGB strip.

    ``intensity_crop`` may be (Z, Y, X) for a single channel or (C, Z, Y, X)
    for a multi-channel merge. Returns a ``(thumb, 3*thumb + 2*gap, 3)`` uint8
    image.

    With ``mask_to_object`` the intensity is zeroed outside the object before
    projecting, so the max-projections contain only this cell. Off by default:
    callers that render a whole volume pass an empty mask, and masking to that
    would blank the panel. :func:`export_contact_sheets` turns it on.
    A bounding-box crop in a confluent field otherwise catches slabs of the
    neighbours it happens to overlap, and because those are projected through
    the full Z depth they routinely outshine the cell being reviewed.
    """
    intensity_crop = np.asarray(intensity_crop)
    mask_arr = np.asarray(mask_crop).astype(np.uint8)
    if mask_to_object and mask_arr.any():
        keep = mask_arr.astype(bool)
        # Broadcast over the channel axis for the (C, Z, Y, X) case.
        intensity_crop = intensity_crop * (keep[None] if intensity_crop.ndim == mask_arr.ndim + 1 else keep)
    if intensity_crop.ndim == mask_arr.ndim + 1:
        per_channel = [orthogonal_max_projections(intensity_crop[c]) for c in range(intensity_crop.shape[0])]
        i_xy: Any = [p[0] for p in per_channel]
        i_xz: Any = [p[1] for p in per_channel]
        i_yz: Any = [p[2] for p in per_channel]
    else:
        i_xy, i_xz, i_yz = orthogonal_max_projections(intensity_crop)
    m_xy, m_xz, m_yz = orthogonal_max_projections(mask_arr)
    if overlay_mask_crop is None:
        o_xy = o_xz = o_yz = None
    else:
        o_xy, o_xz, o_yz = orthogonal_max_projections(np.asarray(overlay_mask_crop).astype(np.uint8))
    panels = [
        _projection_to_rgb(i_xy, m_xy, thumb, contour_rgb, channel_rgb, channel_weights, o_xy, overlay_contour_rgb),
        _projection_to_rgb(i_xz, m_xz, thumb, contour_rgb, channel_rgb, channel_weights, o_xz, overlay_contour_rgb),
        _projection_to_rgb(i_yz, m_yz, thumb, contour_rgb, channel_rgb, channel_weights, o_yz, overlay_contour_rgb),
    ]
    sep = np.zeros((thumb, gap, 3), dtype=np.uint8)
    out: list[np.ndarray] = []
    for idx, p in enumerate(panels):
        out.append(p)
        if idx < len(panels) - 1:
            out.append(sep)
    return np.concatenate(out, axis=1)


def assemble_grid(
    tiles: Sequence[np.ndarray],
    rows: int = 10,
    cols: int = 10,
    gap: int = GRID_GAP,
    bg: int = 16,
) -> list[np.ndarray]:
    """Tile equal-sized RGB ``tiles`` into ``rows x cols`` pages.

    Returns a list of page images (one per up-to ``rows*cols`` tiles).
    """
    if not tiles:
        return []
    th, tw = tiles[0].shape[:2]
    per_page = rows * cols
    page_h = rows * th + (rows + 1) * gap
    page_w = cols * tw + (cols + 1) * gap
    pages: list[np.ndarray] = []
    for start in range(0, len(tiles), per_page):
        chunk = tiles[start : start + per_page]
        page = np.full((page_h, page_w, 3), bg, dtype=np.uint8)
        for i, tile in enumerate(chunk):
            r, c = divmod(i, cols)
            y = gap + r * (th + gap)
            x = gap + c * (tw + gap)
            page[y : y + th, x : x + tw] = tile[:th, :tw]
        pages.append(page)
    return pages


# --------------------------------------------------------------------------- #
# Selection / metadata helpers (pure pandas)
# --------------------------------------------------------------------------- #
def filter_prediction_rows(
    df: pd.DataFrame,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    max_count: int | None = None,
    prob_column: str = "confidence",
    class_column: str | None = "predicted_class",
) -> pd.DataFrame:
    """Select prediction rows within a probability range, lowest-confidence first.

    ``max_count`` is applied **per predicted class**, not across the whole
    table. Applied globally it silently produced a single-class export: the
    rows are ordered by ascending confidence, and the least-confident rows in a
    working model are overwhelmingly the uncertain ones — so "100 objects"
    meant "the 100 least-confident objects", which all landed in one class and
    left every confident class with nothing to review.

    Pass ``class_column=None`` (or a column the frame lacks) for the old
    whole-table behaviour.
    """
    if df is None or len(df) == 0 or prob_column not in df.columns:
        return df.iloc[0:0] if df is not None else pd.DataFrame()
    probs = pd.to_numeric(df[prob_column], errors="coerce")
    sel = df[(probs >= prob_min) & (probs <= prob_max)].copy()
    sel = sel.assign(_p=pd.to_numeric(sel[prob_column], errors="coerce")).sort_values("_p", kind="stable")
    if max_count is not None and max_count >= 0:
        if class_column and class_column in sel.columns:
            sel = sel.groupby(class_column, sort=False, group_keys=False).head(max_count)
            # groupby.head keeps each group's internal order but interleaves
            # the groups by original position; re-sort so the export stays
            # least-confident-first overall.
            sel = sel.sort_values("_p", kind="stable")
        else:
            sel = sel.head(max_count)
    return sel.drop(columns="_p")


def _volume_ratio_fields(record: ObjectRecord) -> dict[str, float | int | None]:
    """Nucleus/cell voxel counts and their ratio, when both masks were present.

    Which of the two label volumes is the nucleus is decided by size rather
    than by channel order: a nucleus is contained in its cell, so the smaller
    count is the nucleus whichever channel each mask happened to load from.
    That keeps the column meaning stable across sessions that order their
    channels differently.
    """
    counts = [c for c in (record.n_voxels, record.n_voxels_overlay) if c is not None]
    if len(counts) < 2:
        return {"n_voxels_nucleus": None, "n_voxels_cell": None, "nucleus_cell_volume_ratio": None}
    nucleus, cell = min(counts), max(counts)
    return {
        "n_voxels_nucleus": nucleus,
        "n_voxels_cell": cell,
        "nucleus_cell_volume_ratio": (nucleus / cell) if cell else None,
    }


INTERPHASE_CLASS = "interphase"

# Below this many interphase nuclei the median is noise, not a population
# statistic — an export keeps only the least-confident ~100 objects per class,
# spread over hundreds of scenes, so a given stack often contributes one or
# two. Under this threshold the whole stack's nuclei are used instead: in an
# asynchronous culture the median nucleus is an interphase nucleus anyway, and
# 600 samples beat 2.
MIN_INTERPHASE_FOR_BASELINE = 10


def _label_sizes(mask: np.ndarray | None, boxes: dict[int, tuple[slice, ...]] | None = None) -> np.ndarray | None:
    """Voxel count of every label present, counted inside each label's box.

    Nuclei are sparse: 601 objects in a (281, 1185, 1210) stack occupy a few
    percent of it, so the bounding boxes cover far fewer voxels than a
    whole-volume ``bincount`` touches. Measured on a stack that size, bincount
    2.50 s vs boxes 0.01 s for identical counts. This runs once per loaded
    volume and an export spans hundreds of them, so the difference is minutes.

    Pass ``boxes`` when the caller already has an ``object_bounding_boxes``
    result for this mask; the export computes one for the primary mask anyway.
    """
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
        return None
    if boxes is None:
        boxes = object_bounding_boxes(arr)
    if boxes is None:
        # A track-relabelled mask can carry ids above MAX_FIND_OBJECTS_LABEL,
        # which is the one case that declines here on an integer mask. Losing
        # this stack's population baseline costs one caption's ratio; it does
        # not stop the export.
        logger.debug("_label_sizes: no bounding boxes for this mask; population baseline unavailable")
        return None
    counts = [n for label, sl in boxes.items() if (n := int(np.count_nonzero(arr[sl] == label)))]
    return np.asarray(counts, dtype=np.int64) if counts else None


def stack_nucleus_volumes(
    mask: np.ndarray,
    overlay_mask: np.ndarray | None = None,
    boxes: dict[int, tuple[slice, ...]] | None = None,
    overlay_boxes: dict[int, tuple[slice, ...]] | None = None,
) -> tuple[np.ndarray | None, str]:
    """Voxel counts of every nucleus in one stack, and which volume held them.

    With two label volumes the nuclei are in the one whose objects are smaller
    (a nucleus is contained in its cell). Deciding this once per stack, from
    the whole population, is far more reliable than per object — and it is what
    lets ``nucleus_voxels`` tell "this object has no nucleus mask" apart from
    "this object's only mask is its nucleus".

    Returns ``(sizes, side)`` where side is "primary", "overlay", or "" when
    there was nothing to measure. ``boxes`` and ``overlay_boxes`` are each
    mask's ``object_bounding_boxes``, when the caller already has them.
    """
    sizes = _label_sizes(mask, boxes)
    side = "primary" if sizes is not None and sizes.size else ""
    if overlay_mask is not None and np.shape(overlay_mask) == np.shape(mask):
        other = _label_sizes(overlay_mask, overlay_boxes)
        if other is not None and other.size:
            if sizes is None or not sizes.size or np.median(other) < np.median(sizes):
                sizes, side = other, "overlay"
    return sizes, side


def nucleus_voxels(record: ObjectRecord, side: str = "") -> int | None:
    """This object's nucleus voxel count, or None when it has no nucleus mask.

    ``side`` says which of the two label volumes holds the nuclei, decided once
    per stack by ``stack_nucleus_volumes`` rather than per object. That
    distinction matters: an object segmented in the CELL mask but missing from
    the nuclei mask has exactly one count, and taking it would divide a cell
    volume by a nucleus median and print a plausible-looking number for a
    nucleus that was never measured. Absent means absent.

    Without ``side`` (no second volume, or an unknown layout) the smaller of
    the two counts is the nucleus — a nucleus is contained in its cell — and a
    lone count is taken at face value.
    """
    if side == "primary":
        return record.n_voxels
    if side == "overlay":
        return record.n_voxels_overlay
    counts = [c for c in (record.n_voxels, record.n_voxels_overlay) if c is not None]
    if not counts:
        return None
    return min(counts) if len(counts) > 1 else counts[0]


def _class_of(record: ObjectRecord) -> str:
    """Class to judge the record by: the human's label wins over the model's."""
    return str(record.annotation_class or record.prediction_class or "").strip().lower()


def assign_relative_nucleus_volume(
    records: Iterable[ObjectRecord],
    populations: dict[tuple[str, int], np.ndarray] | None = None,
    nucleus_sides: dict[tuple[str, int], str] | None = None,
    interphase_class: str = INTERPHASE_CLASS,
    min_interphase: int = MIN_INTERPHASE_FOR_BASELINE,
) -> None:
    """Set each record's nucleus volume relative to the typical one in its stack.

    Mitotic and apoptotic nuclei are recognised by how far their volume sits
    from a normal one, and "normal" is only meaningful against the population
    imaged under the same conditions. So the denominator is the median nucleus
    volume of the INTERPHASE nuclei in the same (scene, timepoint) stack —
    interphase because that is the resting population the others deviate from,
    and per-stack because segmentation and imaging vary between them.

    ``populations`` maps a stack to the voxel counts of EVERY nucleus in it
    (see ``stack_nucleus_volumes``). It is what makes the number trustworthy:
    the records reaching an export are a filtered, least-confident subset, so
    without it a stack's baseline can rest on one or two nuclei.

    The basis is recorded on each record because it changes how the number
    should be read:

    - ``"interphase"`` — enough interphase nuclei to take their median.
    - ``"stack"``      — every nucleus in the stack (the usual case).
    - ``"records"``    — only the exported subset was available.

    Mutates the records in place; they are what the caption and the CSV read.
    """
    grouped: dict[tuple[str, int], list[ObjectRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.scene_id, rec.timepoint), []).append(rec)

    wanted = str(interphase_class).strip().lower()
    for key, group in grouped.items():
        side = (nucleus_sides or {}).get(key, "")
        # Recorded on EVERY record in the stack, including the ones with no
        # nucleus to measure — those are exactly the objects a reviewer is
        # hunting for, and they are absent from `measured` below.
        for rec in group:
            rec.nucleus_side = side
        measured = [(r, v) for r in group if (v := nucleus_voxels(r, side)) is not None]
        if not measured:
            continue
        interphase = [v for r, v in measured if _class_of(r) == wanted]
        population = (populations or {}).get(key)
        has_population = population is not None and len(population) > 0

        if len(interphase) >= min_interphase or (interphase and not has_population):
            pool, basis = interphase, "interphase"
        elif has_population:
            pool, basis = population, "stack"
        else:
            pool, basis = [v for _, v in measured], "records"

        median = float(np.median(pool))
        if median <= 0:
            continue
        for rec, voxels in measured:
            rec.relative_nucleus_volume = voxels / median
            rec.relative_nucleus_basis = basis


def records_to_dataframe(records: Iterable[ObjectRecord]) -> pd.DataFrame:
    """Build the export CSV table from object records."""
    rows = [
        {
            "scene_id": r.scene_id,
            "object_id": r.object_id,
            "track_id": r.track_id,
            "timepoint": r.timepoint,
            "annotation_class": r.annotation_class,
            "prediction_class": r.prediction_class,
            "probability": r.probability,
            "centroid_z": r.centroid_z,
            "n_voxels": r.n_voxels,
            "n_voxels_overlay": r.n_voxels_overlay,
            "relative_nucleus_volume": r.relative_nucleus_volume,
            "relative_nucleus_basis": r.relative_nucleus_basis or None,
            "nucleus_side": r.nucleus_side or None,
            "nucleus_cnr": r.nucleus_cnr,
            "cell_cnr": r.cell_cnr,
            **_volume_ratio_fields(r),
        }
        for r in records
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "scene_id",
            "object_id",
            "track_id",
            "timepoint",
            "annotation_class",
            "prediction_class",
            "probability",
            "centroid_z",
            "n_voxels",
            "n_voxels_overlay",
            "relative_nucleus_volume",
            "relative_nucleus_basis",
            "nucleus_side",
            "nucleus_cnr",
            "cell_cnr",
            "n_voxels_nucleus",
            "n_voxels_cell",
            "nucleus_cell_volume_ratio",
        ],
    )


def sanitize_name(name: str, fallback: str = "unnamed") -> str:
    """Make a string safe to use as a folder/file name."""
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name).strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def tile_caption(record: ObjectRecord) -> list[str]:
    """Short per-tile label lines for the text overlay."""
    prob = "" if record.probability is None else f"{float(record.probability):.2f}"
    # Z centre on the identity line: the tile is a max-projection, so it cannot
    # show which slice the object sits on, and that is what you navigate to in
    # napari when a tile needs a closer look.
    z_text = "" if record.centroid_z is None else f" z{float(record.centroid_z):.0f}"
    # The requested metric: this nucleus against the typical (interphase)
    # nucleus in the same stack, where 1.00 is typical. The old N/C
    # (nucleus voxels over cell voxels) always read low — it is a containment
    # fraction, not a size comparison — and stays in the CSV rather than on the
    # tile, where there is only room for the number being reviewed.
    rel = record.relative_nucleus_volume
    label = "V/Vi" if record.relative_nucleus_basis == "interphase" else "V/V"
    rel_text = "" if rel is None else f"{label}:{float(rel):.2f}"
    # N/C (nucleus voxels over cell voxels) needs BOTH masks, so its absence
    # is itself the signal that this crop has no nuclei mask — worth showing
    # next to the size ratio rather than only in the CSV.
    nc = _volume_ratio_fields(record)["nucleus_cell_volume_ratio"]
    nc_text = "" if nc is None else f"N/C:{float(nc):.2f}"
    # Own line: at a 144 px tile roughly 23 characters fit, and appending
    # either ratio to a class name overflowed and clipped the number.
    # CNR to the right of the two ratios, as asked. At a 144px thumb the tile
    # is ~436px wide and all four together measure ~194px, so they fit on the
    # one line without the wrap that would clip them.
    cnr_text = " ".join(
        f"{label}:{float(value):.1f}"
        for label, value in (("nCNR", record.nucleus_cnr), ("cCNR", record.cell_cnr))
        if value is not None
    )
    ratios = " ".join(t for t in (rel_text, nc_text, cnr_text) if t)
    return [
        f"{record.scene_id} t{record.timepoint} o{record.object_id}{z_text}",
        f"A:{record.annotation_class or '-'}",
        f"P:{record.prediction_class or '-'} {prob}".rstrip(),
        ratios,
    ]


# --------------------------------------------------------------------------- #
# Record building (join annotations <-> predictions); pure pandas
# --------------------------------------------------------------------------- #
def _scene_column(df: pd.DataFrame) -> str | None:
    """Name of the scene/position column in a predictions frame, if any."""
    for cand in ("scene_id", "position", "scene"):
        if cand in df.columns:
            return cand
    return None


def ensure_confidence_column(df: pd.DataFrame, prob_prefix: str = "prob_") -> tuple[pd.DataFrame, str | None]:
    """Guarantee a single confidence column, deriving it from per-class probs.

    Returns ``(df, column_name)``. If neither ``confidence`` nor any
    ``prob_<class>`` column exists, ``column_name`` is ``None``.
    """
    if "confidence" in df.columns:
        return df, "confidence"
    prob_cols = [c for c in df.columns if c.startswith(prob_prefix)]
    if prob_cols:
        df = df.copy()
        df["confidence"] = df[prob_cols].max(axis=1)
        return df, "confidence"
    return df, None


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_prediction_lookup(
    predictions_df: pd.DataFrame | None,
) -> dict[tuple[str, int, int], tuple[str, float | None]]:
    """Map (scene_id, object_id, timepoint) -> (predicted_class, probability)."""
    if predictions_df is None or len(predictions_df) == 0:
        return {}
    df, prob_col = ensure_confidence_column(predictions_df)
    scene_col = _scene_column(df)
    lookup: dict[tuple[str, int, int], tuple[str, float | None]] = {}
    for row in df.itertuples(index=False):
        d = row._asdict()
        obj = _coerce_int(d.get("object_id"))
        tp = _coerce_int(d.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(d.get(scene_col, "")) if scene_col else ""
        pred = str(d.get("predicted_class", "") or "")
        prob = d.get(prob_col) if prob_col else None
        try:
            prob = None if prob is None else float(prob)
        except (TypeError, ValueError):
            prob = None
        lookup[(scene, obj, tp)] = (pred, prob)
    return lookup


def annotation_records(
    annotations: Sequence[dict[str, Any]],
    predictions_df: pd.DataFrame | None = None,
) -> list[ObjectRecord]:
    """Build ObjectRecords from annotation dicts, joining prediction class/prob.

    ``annotations`` are dicts from ``AnnotationManager.get_all_annotations()``
    (keys: object_id, timepoint, scene_id, track_id, label). Prediction class and
    probability are looked up from ``predictions_df`` by (scene, object, timepoint)
    when available.
    """
    lookup = build_prediction_lookup(predictions_df)
    records: list[ObjectRecord] = []
    for ann in annotations:
        obj = _coerce_int(ann.get("object_id"))
        tp = _coerce_int(ann.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(ann.get("scene_id", "") or "")
        pred, prob = lookup.get((scene, obj, tp), ("", None))
        records.append(
            ObjectRecord(
                scene_id=scene,
                object_id=obj,
                timepoint=tp,
                annotation_class=str(ann.get("label", "") or ""),
                prediction_class=pred,
                probability=prob,
                track_id=_coerce_int(ann.get("track_id")),
            )
        )
    return records


def prediction_records(
    predictions_df: pd.DataFrame | None,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    max_count: int | None = None,
    annotations: Sequence[dict[str, Any]] | None = None,
) -> list[ObjectRecord]:
    """Build ObjectRecords from predictions, filtered by probability range/count.

    Rows are restricted to ``[prob_min, prob_max]`` and the lowest-confidence
    ``max_count`` are kept (best candidates to add to the training set). Any
    existing annotation class is joined in by (scene, object, timepoint).
    """
    if predictions_df is None or len(predictions_df) == 0:
        return []
    df, prob_col = ensure_confidence_column(predictions_df)
    if prob_col is None:
        return []
    scene_col = _scene_column(df)
    filtered = filter_prediction_rows(df, prob_min, prob_max, max_count, prob_column=prob_col)

    anno_lookup: dict[tuple[str, int, int], str] = {}
    for ann in annotations or []:
        obj = _coerce_int(ann.get("object_id"))
        tp = _coerce_int(ann.get("timepoint"))
        if obj is None or tp is None:
            continue
        anno_lookup[(str(ann.get("scene_id", "") or ""), obj, tp)] = str(ann.get("label", "") or "")

    records: list[ObjectRecord] = []
    for row in filtered.itertuples(index=False):
        d = row._asdict()
        obj = _coerce_int(d.get("object_id"))
        tp = _coerce_int(d.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(d.get(scene_col, "")) if scene_col else ""
        try:
            prob = float(d.get(prob_col))
        except (TypeError, ValueError):
            prob = None
        records.append(
            ObjectRecord(
                scene_id=scene,
                object_id=obj,
                timepoint=tp,
                annotation_class=anno_lookup.get((scene, obj, tp), ""),
                prediction_class=str(d.get("predicted_class", "") or ""),
                probability=prob,
                track_id=_coerce_int(d.get("track_id")),
            )
        )
    return records


# --------------------------------------------------------------------------- #
# Lazy / optional text + PNG IO
# --------------------------------------------------------------------------- #
def draw_caption(tile: np.ndarray, lines: Sequence[str], strip_h: int = CAPTION_STRIP_H) -> np.ndarray:
    """Append a caption strip beneath a tile (uses cv2 if available).

    Always returns a valid image: if ``cv2`` is missing the strip is blank, so
    an export never fails just because the text backend is unavailable.
    """
    tw = tile.shape[1]
    strip = np.zeros((strip_h, tw, 3), dtype=np.uint8)
    try:  # pragma: no cover - exercised only when cv2 is installed
        import cv2

        for i, line in enumerate(lines[:CAPTION_MAX_LINES]):
            y = CAPTION_FIRST_BASELINE + i * CAPTION_LINE_H
            cv2.putText(strip, str(line), (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (235, 235, 235), 1, cv2.LINE_AA)
    except Exception as exc:  # pragma: no cover
        logger.debug(f"caption text unavailable (cv2 missing?): {exc}")
    return np.concatenate([tile, strip], axis=0)


def write_png(path: Path, image: np.ndarray) -> bool:
    """Write an RGB uint8 image to PNG via imageio, then cv2, else fail soft."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v3 as iio

        iio.imwrite(path, np.asarray(image, dtype=np.uint8))
        return True
    except Exception as exc:  # pragma: no cover - depends on optional dep
        logger.debug(f"imageio PNG write failed ({exc}); trying cv2")
    try:  # pragma: no cover
        import cv2

        cv2.imwrite(str(path), np.asarray(image, dtype=np.uint8)[:, :, ::-1])
        return True
    except Exception as exc:  # pragma: no cover
        logger.error(f"Could not write PNG {path}: {exc}")
        return False


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _fetch_volume_pair(
    volume_provider: VolumeProvider, key: tuple[str, int]
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int | None, int | None]:
    """``(intensity, mask, overlay_mask, mask_channel, overlay_channel)`` for one key.

    A provider may return ``(intensity, mask)``, ``(intensity, mask,
    overlay_mask)`` when the session has a second label volume, or those plus
    the channel each mask was segmented from. Missing elements are None, and
    every array is None when the read fails: a provider that raises costs this
    one volume, not the export.
    """
    try:
        # Indexed by position below, whichever of the three shapes came back.
        fetched: Sequence[Any] = volume_provider(key[0], key[1])
    except Exception as exc:
        logger.warning(f"volume_provider failed for {key}: {exc}")
        return None, None, None, None, None
    # A provider that returns None, or something too short to unpack, is a failed
    # volume like any other — not a reason to end the export. Validated here
    # rather than at the unpack so the rest of the volumes still render.
    try:
        intensity, mask = fetched[0], fetched[1]
    except (TypeError, IndexError, KeyError) as exc:
        logger.warning(f"volume_provider returned an unusable result for {key} ({fetched!r}): {exc}")
        return None, None, None, None, None
    overlay = fetched[2] if len(fetched) > 2 else None
    mask_channel = fetched[3] if len(fetched) > 3 else None
    overlay_channel = fetched[4] if len(fetched) > 4 else None
    return intensity, mask, overlay, mask_channel, overlay_channel


def _available_memory() -> tuple[int, int]:
    """``(available, total)`` bytes of RAM on this machine."""
    mem = psutil.virtual_memory()
    return int(mem.available), int(mem.total)


def volumes_to_start(
    in_flight: int,
    limit: int,
    volume_bytes: int | None,
    available_bytes: int,
    reserve_bytes: int,
) -> int:
    """How many more volumes may start now, given what is running and free RAM.

    ``volume_bytes`` is the peak one volume has been seen to need, and is None
    until the first one has been read: that first volume runs alone and is what
    sizes the rest, since nothing before the read says how large they are.
    After that, volumes start only while ``available_bytes`` minus the reserve
    still covers them, so a machine that is short of RAM -- or becomes short
    mid-export because something else started -- runs fewer at once instead of
    swapping.

    Volumes already in flight may not have allocated yet, so their bytes are
    not all reflected in ``available_bytes``; ``limit`` bounds how far that can
    over-admit. With nothing in flight one volume always starts, so the export
    never stalls, exactly as the one-at-a-time export would read it.
    """
    room = limit - in_flight
    if room <= 0:
        return 0
    floor = 0 if in_flight else 1
    if not volume_bytes:
        return floor
    return min(room, max(floor, (available_bytes - reserve_bytes) // volume_bytes))


@dataclass
class _VolumeResult:
    """What one volume contributes to the export once it has been rendered."""

    key: tuple[str, int]
    loaded: bool
    peak_bytes: int
    sizes: np.ndarray | None
    nucleus_side: str
    # (record index, panel), or None for a record that could not be rendered,
    # in the order of the record indices the volume was given.
    panels: list[tuple[int, np.ndarray] | None]


def _write_pages(
    pages: Sequence[np.ndarray],
    class_dir: Path,
    class_name: str,
    png_writer: Callable[[Path, np.ndarray], bool],
) -> int:
    """Write one class's pages concurrently; return how many succeeded.

    ``executor.map`` keeps results in page order, so the failure logged is the
    page that actually failed. Each page is a separate file and ``write_png``
    makes its own parent directory with ``exist_ok``, so the writes do not
    interact.
    """
    paths = [class_dir / f"{class_name}_sheet_{page_idx:03d}.png" for page_idx in range(len(pages))]
    if not paths:
        return 0
    with ThreadPoolExecutor(max_workers=min(PNG_WRITE_WORKERS, len(paths))) as pool:
        results = list(pool.map(png_writer, paths, pages))
    for path, ok in zip(paths, results, strict=True):
        if not ok:
            logger.error(f"Failed to write contact sheet page: {path}")
    return sum(1 for ok in results if ok)


def export_contact_sheets(
    records: Sequence[ObjectRecord],
    volume_provider: VolumeProvider,
    output_dir: str | Path,
    version_name: str,
    *,
    group_by: str = "annotation",
    thumb: int = DEFAULT_THUMB,
    grid: tuple[int, int] = (10, 10),
    mask_to_object: bool = True,
    draw_text: bool = True,
    png_writer: Callable[[Path, np.ndarray], bool] = write_png,
    progress: Callable[[int, int], None] | None = None,
    volume_workers: int = DEFAULT_VOLUME_WORKERS,
    panel_workers: int = DEFAULT_PANEL_WORKERS,
) -> dict[str, Any]:
    """Render contact sheets + CSV for ``records`` into ``output_dir/version_name``.

    For each record the matching scene/timepoint volume is fetched via
    ``volume_provider``, the object is cropped and rendered to a panel, panels
    are grouped by class and tiled into pages, and one PNG per page is written
    under ``<output_dir>/<version_name>/<class>/``. A
    ``contact_sheet_index.csv`` with every record is written at the version root.

    Records are *processed* grouped by (scene, timepoint), but panels are
    emitted in the caller's original record order, so page layout and the index
    CSV are unaffected.

    Up to ``volume_workers`` volumes are read and rendered at once, each on its
    own thread, and a volume only starts when the RAM it needs is free (see
    :func:`volumes_to_start`); at most ``volume_workers`` are alive. Pass
    ``volume_workers=1`` to read them one at a time on the calling thread. Page
    PNGs are written concurrently once every panel is rendered.

    Returns a summary dict: ``{"version_dir", "csv_path", "n_objects",
    "n_skipped", "pages_per_class", "n_volumes"}``.

    ``n_volumes`` is the number of distinct (scene, timepoint) volumes that had
    to be loaded, which is what an export's runtime is actually made of: each
    one is a full multi-channel read, while rendering an object out of a
    volume already in hand is milliseconds. A selection spread thinly across
    many timepoints therefore costs far more than the same number of objects
    concentrated on a few, even though both render the same tile count.
    """
    rows, cols = grid
    version_dir = Path(output_dir) / sanitize_name(version_name)
    version_dir.mkdir(parents=True, exist_ok=True)

    tiles_by_class: dict[str, list[np.ndarray]] = {}
    rendered: list[ObjectRecord] = []
    n_skipped = 0
    total = len(records)

    # N24: the fetched volumes used to accumulate in a dict that was never
    # evicted, so an export spanning S scenes x T timepoints held every
    # intensity+mask pair simultaneously (~1.5 GB per key at (60, 2048, 2048)).
    # Visiting the records grouped by key bounds that: each volume is fetched
    # once, by one worker, and released when that worker returns. Sorting the
    # *iteration* only — the render order below is the original one.
    order = sorted(range(total), key=lambda i: (records[i].scene_id, records[i].timepoint))
    # One entry per distinct volume, each with the record indices it serves, so
    # every volume is asked for exactly once.
    groups: list[tuple[tuple[str, int], list[int]]] = []
    for idx in order:
        key = (records[idx].scene_id, records[idx].timepoint)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(idx)
        else:
            groups.append((key, [idx]))
    panels: list[tuple[int, np.ndarray]] = []  # (original record index, panel)

    # Volumes actually loaded, not records requested: a record whose scene
    # could not be fetched costs no read, and counting it would overstate the
    # very thing this number exists to explain.
    loaded_volumes: set[tuple[str, int]] = set()
    # Voxel counts of every nucleus in each stack, measured once per volume.
    # The exported records are a least-confident subset spread thin across
    # scenes, so they cannot supply a trustworthy median on their own.
    populations: dict[tuple[str, int], np.ndarray] = {}
    # Which label volume holds the nuclei in each stack — decided from the
    # population, not per object, so an object missing from the nuclei mask
    # reads as "not measured" instead of contributing its cell volume.
    nucleus_sides: dict[tuple[str, int], str] = {}
    done = 0

    def render_volume(key: tuple[str, int], group_idxs: list[int]) -> _VolumeResult:
        """Read one volume and render every record it serves.

        Runs on a worker thread alongside other volumes. Everything it writes
        belongs to its own volume -- its records, its result -- and the volume
        itself is released when this returns, which is what bounds memory.
        """
        intensity, mask, overlay_mask, mask_channel, overlay_channel = _fetch_volume_pair(volume_provider, key)
        if mask is None:
            return _VolumeResult(key, False, 0, None, "", [None] * len(group_idxs))
        peak_bytes = VOLUME_PEAK_FACTOR * sum(
            int(getattr(a, "nbytes", 0)) for a in (intensity, mask, overlay_mask) if a is not None
        )
        # N28: one find_objects pass per volume instead of one full-volume
        # `mask == object_id` scan per record.
        boxes = object_bounding_boxes(mask)
        has_overlay = overlay_mask is not None and np.shape(overlay_mask) == np.shape(mask)
        # The second mask's boxes, once: the population baseline needs them
        # anyway, and without them each object's overlay CNR would locate it
        # with a full-volume scan.
        overlay_boxes = object_bounding_boxes(overlay_mask) if has_overlay else None
        sizes, nucleus_side = stack_nucleus_volumes(mask, overlay_mask, boxes=boxes, overlay_boxes=overlay_boxes)
        # Each mask is measured against the channel it was segmented from; on a
        # stacked intensity without that channel its CNR is left blank.
        primary_intensity = cnr_intensity(intensity, mask, mask_channel)
        overlay_intensity = cnr_intensity(intensity, overlay_mask, overlay_channel) if has_overlay else None
        # Background reductions once per volume, after which every object's
        # CNR is a slice-and-sum over z. Computed per object it would be one
        # full pass each, which on a crowded stack dominates the export. Only
        # the planes this volume's objects span when their boxes are known
        # (exact; see object_background_stats), and skipped for a compartment
        # with nothing to measure against, whose CNR is blank anyway.
        object_ids = [records[i].object_id for i in group_idxs]
        cnr_stats: dict[str, tuple[Any, Any, Any]] = {}
        for name, values, labels, label_boxes in (
            ("primary", primary_intensity, mask, boxes),
            ("overlay", overlay_intensity, overlay_mask, overlay_boxes),
        ):
            if values is None:
                continue
            if label_boxes is None:
                cnr_stats[name] = plane_background_stats(values, labels)
            else:
                windows = [label_boxes[i] for i in object_ids if i in label_boxes]
                cnr_stats[name] = object_background_stats(values, labels, windows)

        def build_one(idx: int) -> tuple[int, Any] | None:
            """One object's panel, or None when it could not be rendered.

            Safe to run concurrently across the objects of one volume: the
            shared state -- the volume, the masks, the bounding boxes, the CNR
            statistics -- is read-only here, and everything written belongs to
            this object's own record.
            """
            rec = records[idx]
            bbox = None
            if boxes is not None:
                bbox = boxes.get(rec.object_id)
                if bbox is None:  # label absent from this volume
                    return None
            crop = crop_to_object(intensity, mask, rec.object_id, bbox=bbox)
            if crop is None:
                return None
            # Measured off the crop rather than the volume: the padded crop
            # holds the whole object, so the voxel count is exact and the Z
            # centre only needs the crop's own Z origin added back.
            rec.n_voxels = int(np.count_nonzero(crop[1]))
            rec.centroid_z = object_centroid_z(mask, rec.object_id, bbox=bbox)
            overlay_bbox = overlay_boxes.get(rec.object_id) if overlay_boxes is not None else None
            _assign_cnr(
                rec,
                primary_intensity,
                mask,
                overlay_mask,
                nucleus_side,
                cnr_stats,
                bbox=bbox,
                # An id with no box in the second mask is absent from it: blank,
                # not a full-volume scan to find nothing.
                overlay_intensity=None if overlay_boxes is not None and overlay_bbox is None else overlay_intensity,
                overlay_bbox=overlay_bbox,
            )
            # The second label volume, cropped to the same window and matched by
            # object id, so the nuclei outline lands on the cell it belongs to.
            overlay_crop = None
            if has_overlay:
                sl = object_crop_slices(mask, rec.object_id, bbox=bbox)
                if sl is not None:
                    candidate = np.asarray(overlay_mask)[sl] == rec.object_id
                    n_overlay = int(np.count_nonzero(candidate))
                    # 0 means this object id is absent from the second mask,
                    # which is not the same measurement as a nucleus of volume
                    # zero — recording it would make the volume ratio read 0.00
                    # rather than blank.
                    if n_overlay:
                        overlay_crop = candidate
                        rec.n_voxels_overlay = n_overlay
            panel = build_object_panel(
                crop[0],
                crop[1],
                thumb=thumb,
                mask_to_object=mask_to_object,
                overlay_mask_crop=overlay_crop,
            )
            # Frame the tiles that need a human look, before the caption is
            # drawn so the text is not overwritten by the border.
            _border = attention_border_color(rec)
            if _border is not None:
                panel = draw_attention_border(panel, _border)
            return (idx, panel)

        # Ordered results, so tile placement follows record order however the
        # threads finish. The pool is per volume: its workers read the volume
        # this call holds, and it is shut down before the call returns.
        if panel_workers <= 1:
            built = [build_one(i) for i in group_idxs]
        else:
            with ThreadPoolExecutor(max_workers=min(panel_workers, max(1, len(group_idxs)))) as pool:
                built = list(pool.map(build_one, group_idxs))
        return _VolumeResult(key, True, peak_bytes, sizes, nucleus_side, built)

    def collect(result: _VolumeResult) -> None:
        """Fold one rendered volume into the export, on the calling thread."""
        nonlocal done, n_skipped
        if result.loaded:
            loaded_volumes.add(result.key)
            if result.sizes is not None and len(result.sizes):
                populations[result.key] = result.sizes
                nucleus_sides[result.key] = result.nucleus_side
        for built in result.panels:
            if progress is not None:
                progress(done, total)
            done += 1
            if built is None:
                n_skipped += 1
            else:
                panels.append(built)

    limit = max(1, int(volume_workers))
    if limit == 1:
        for key, group_idxs in groups:
            collect(render_volume(key, group_idxs))
    else:
        pending = deque(groups)
        running: set[Future[_VolumeResult]] = set()
        volume_bytes: int | None = None
        with ThreadPoolExecutor(max_workers=limit, thread_name_prefix="contact-sheet-volume") as volume_pool:
            while pending or running:
                available, total_ram = _available_memory()
                n_start = volumes_to_start(
                    len(running), limit, volume_bytes, available, int(total_ram * MEMORY_RESERVE_FRACTION)
                )
                for _ in range(min(n_start, len(pending))):
                    running.add(volume_pool.submit(render_volume, *pending.popleft()))
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    result = future.result()
                    if result.peak_bytes:
                        volume_bytes = max(volume_bytes or 0, result.peak_bytes)
                    collect(result)

    # Captions are drawn HERE, not in the loop above: the relative nucleus
    # volume compares each nucleus against the median of its stack, which is
    # not known until every record in that stack has been measured. Drawing a
    # tile's text while still measuring its neighbours would print a number
    # computed from a partial population.
    assign_relative_nucleus_volume(
        (records[idx] for idx, _ in panels), populations=populations, nucleus_sides=nucleus_sides
    )

    # Restore the caller's record order before tiling.
    placements: list[dict[str, Any]] = []
    for idx, panel in sorted(panels, key=lambda t: t[0]):
        rec = records[idx]
        if draw_text:
            panel = draw_caption(panel, tile_caption(rec))
        class_name = sanitize_name(rec.group_key(group_by))
        class_tiles = tiles_by_class.setdefault(class_name, [])
        # Where this tile lands, derived from the same arithmetic assemble_grid
        # uses, so the CSV can be sorted into the sheets' reading order.
        page_idx, within_page = divmod(len(class_tiles), rows * cols)
        tile_row, tile_col = divmod(within_page, cols)
        class_tiles.append(panel)
        rendered.append(rec)
        placements.append(
            {
                "sheet_class": class_name,
                "sheet_file": f"{class_name}/{class_name}_sheet_{page_idx:03d}.png",
                "sheet_page": page_idx,
                "tile_row": tile_row,
                "tile_col": tile_col,
            }
        )

    pages_per_class: dict[str, int] = {}
    tile_shape: tuple[int, int] | None = None
    for class_name, tiles in tiles_by_class.items():
        if tile_shape is None and tiles:
            tile_shape = (int(tiles[0].shape[0]), int(tiles[0].shape[1]))
        pages = assemble_grid(tiles, rows=rows, cols=cols)
        pages_per_class[class_name] = _write_pages(pages, version_dir / class_name, class_name, png_writer)

    # The tile size is a product of `thumb`, the panel gap and whether a caption
    # was drawn — none of which the index CSV records — so a reader that hardcodes
    # the default would mis-map every click on a sheet exported at another size.
    # Written from the rendered tile rather than recomputed, so it cannot drift
    # from what assemble_grid actually laid out.
    if tile_shape is not None:
        write_layout_sidecar(
            version_dir,
            SheetGeometry(
                rows=rows,
                cols=cols,
                gap=GRID_GAP,
                tile_h=tile_shape[0],
                tile_w=tile_shape[1],
                thumb=thumb,
                panel_gap=PANEL_GAP,
                caption_h=CAPTION_STRIP_H if draw_text else 0,
            ),
        )

    csv_path = version_dir / "contact_sheet_index.csv"
    index_df = records_to_dataframe(rendered)
    if placements:
        # Sorted into the sheets' reading order (class, page, then left-to-right
        # within a row) so a row in the CSV and a tile on the page are the same
        # position in the same sequence. Curating a training set otherwise means
        # matching each tile back by scene/object/timepoint by eye: the tiles are
        # split per class, while the CSV was in the caller's flat record order.
        index_df = pd.concat([index_df.reset_index(drop=True), pd.DataFrame(placements)], axis=1)
        index_df = index_df.sort_values(
            ["sheet_class", "sheet_page", "tile_row", "tile_col"], kind="stable"
        ).reset_index(drop=True)
    index_df.to_csv(csv_path, index=False)

    if progress is not None:
        progress(total, total)

    # Which volume the nuclei were read from is a size inference, not a
    # configured channel role, so say what it decided rather than leaving the
    # reader to trust it: an export whose nuclei came from the "primary" side
    # when the session's nuclei mask is the second one would be measuring
    # cells, and the counts here are what shows that.
    if nucleus_sides:
        by_side: dict[str, int] = {}
        for _side in nucleus_sides.values():
            by_side[_side] = by_side.get(_side, 0) + 1
        logger.info(
            "Nucleus volumes taken from the smaller-object label volume per stack: "
            + ", ".join(f"{side}={n}" for side, n in sorted(by_side.items()))
        )

    n_volumes = len(loaded_volumes)
    logger.info(
        f"Contact sheet export: {len(rendered)} object(s) rendered from {n_volumes} volume(s), {n_skipped} skipped"
    )
    return {
        "version_dir": version_dir,
        "csv_path": csv_path,
        "n_objects": len(rendered),
        "n_skipped": n_skipped,
        "pages_per_class": pages_per_class,
        "n_volumes": n_volumes,
    }
