"""Remove fiducial beads using how long they stay bright and small, not one frame.

A bead is a near-point source that saturates: on the AICS61 H2B lattice series the
user's annotated beads measure p99 51-56k at 175-511 um3, against nuclei below ~37k
outside mitosis. A single frame cannot separate them from an anaphase daughter, which
the user confirmed measures p99 48-55k at 326-548 um3 for one or two frames right after
a metaphase nucleus divides -- the two ranges overlap completely.

Duration of the bright+small RUN does NOT separate them -- an earlier version of this
module claimed it did, and a full-series annotation disproved it: confirmed anaphase
nuclei stayed bright and small for 6 frames (tracks 288, 247), 4 (450) and 3 (291, 351).
That rule deleted eight real nuclei, six of them mitotic.

What separates them is that a fiducial bead is a FIXED MARKER: it persists for most of
the series and barely moves, while a mitotic daughter is a short-lived object that moves.
A detection is therefore dropped only when its whole track is long, nearly stationary,
and bead-like throughout.

The threshold is absolute, not a ratio to the frame median: the ratio form missed 17%
of bead detections on this series, because a frame crowded with mitotic chromatin lifts
the median. Absolute means it must be set per acquisition; 0 disables the filter.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .ooc_frames import LazyLabels
from .sparse_labels import copy_labels

logger = logging.getLogger(__name__)

#: Frames a track must stay bright AND small before its detections are dropped.
BEAD_MIN_RUN = 3
#: Objects at or above this volume are nuclei whatever their intensity.
BEAD_MAX_UM3 = 600.0
#: Frames a track must live before it can be called a bead, and how far it may move.
#: Duration of the bright+small RUN is NOT enough on its own -- the premise that an
#: anaphase daughter stays bright and small for at most 2 frames was disproved by the
#: user's own annotation of a full series: tracks 288 and 247 did so for 6 frames, 450
#: for 4, 291 and 351 for 3. The >=3-frame rule therefore deleted eight real nuclei,
#: six of them anaphase mitotic figures.
#:
#: Nothing distinguishes the two per detection. Measured across 15 user-confirmed beads
#: and 8 confirmed non-beads, brightness overlaps completely (beads p99 52.2-56.0k, the
#: brightest object of all is an anaphase nucleus at 56.6k), and so do z position, volume
#: stability and motion. What separates them is that a fiducial bead is a fixed marker:
#: it persists and barely moves. Confirmed beads run 16-200 frames; 7 of 8 non-beads last
#: 3-8. The floor used to sit at 35 because of one "interphase nucleus" of 26 frames at
#: 0.48 um/frame. A second review (2026-09-25) called exactly that profile a bead -- track
#: 377, saturated p99 ~54k on every frame and sitting at z ~11 um with the fiducial beads,
#: not among the nuclei -- along with beads of 25 and 28 frames that 35 let through. Run
#: over the whole series at 10 frames, the only tracks it newly removes are those confirmed
#: beads; the longest bead-like non-bead ever reviewed lasted 8 frames, hence 10 and not 8.
#: The motion limit rose from 2.0 to 2.5 um/frame for bead 262, whose mean step (2.2) is
#: inflated by the frames it spent fused with a nucleus; fiducials themselves average ~0.5.
#:
#: Tuned for PRECISION, not recall: leaving a bead in costs one spurious object, while
#: deleting a mitotic nucleus teaches the segmentation model to erase them.
BEAD_MIN_TRACK_FRAMES = 10
#: Mean centroid step, in um per frame, above which the object is moving like a nucleus.
BEAD_MAX_MOTION_UM = 2.5
#: Fraction of a track's OWN detections that must be bead-like before any of them are
#: dropped. The run rule alone punched holes in real nuclei: on the lattice series it
#: would have deleted 31 detections from an 813 um3 track and 14 from an 848 um3 one --
#: a bead sitting inside a nucleus, where removing the object removes the nucleus.
#: A real bead is bead-like for essentially its whole life (200/200 frames).
BEAD_MIN_TRACK_FRACTION = 0.8
#: Fiducial beads to KEEP rather than erase. Stage drift is corrected downstream from
#: markers that never move, so deleting every bead destroys the reference the correction
#: needs. Measured on the lattice series: 5 of 10 bead tracks run the full 200 frames.
BEAD_KEEP_FIDUCIALS = 5
#: Upper limit on a fiducial's PEAK per-frame displacement, in microns. This is not
#: "never moves": the stage itself drifts, and that drift is the signal. Measured on the
#: five full-length beads, per-frame displacement peaks at 2.51-2.77 um (17.3-19.1 voxels)
#: while the mean is only 0.46-0.50 um -- so a limit applied to the MEAN hides the risk
#: entirely, and one set near the mean would delete every fiducial on a drifting stage.
#: Their motion is coherent (per-axis correlation +0.85..+0.99, residual 0.08-0.14 um
#: once the common component is removed), which is what makes them usable as a reference.
BEAD_FIDUCIAL_MAX_DRIFT_UM = 3.0
#: How far a fiducial must stay from every nucleus. A phagocytosed bead moves with the
#: cell and is useless as a marker: on this series the three beads that were taken up
#: came within 7.8-8.6 um of a nucleus, while every full-length fiducial stayed >= 14.9 um.
BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM = 10.0


def bead_like_labels(
    masks: np.ndarray,
    image: np.ndarray,
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    percentile: float = 99.0,
) -> set[int]:
    """Labels in one frame that are bright enough and small enough to be a bead.

    Only objects already under ``max_volume_um3`` are measured: a bead is small by
    definition, and the percentile is an O(n log n) sort over the foreground. Measuring
    every object cost 8.3 s per lattice frame against 2.5 s for the ~20 small ones.

    Each candidate is then measured inside its OWN bounding box. The whole-volume route
    (``np.isin`` + ``np.where`` over every voxel, allocating a second label array the size
    of the input, then a lexsort over every foreground voxel) touched a 690 M-voxel lattice
    volume to measure ~20 objects of a few hundred voxels each.
    """
    if min_intensity <= 0 or masks is None or image is None or masks.shape != image.shape:
        return set()
    from scipy import ndimage as ndi

    counts = np.bincount(masks.ravel())
    small = np.flatnonzero((counts > 0) & (counts * voxel_volume_um3 < max_volume_um3))
    small = small[small > 0]
    if small.size == 0:
        return set()

    boxes = ndi.find_objects(masks, max_label=int(small.max()))
    bead_like: set[int] = set()
    for label in small.tolist():
        box = boxes[label - 1]
        if box is None:
            continue
        values = image[box][masks[box] == label]
        if values.size and float(np.percentile(values, percentile)) >= min_intensity:
            bead_like.add(int(label))
    return bead_like


def _mean_step_um(dets: list, voxel_um: float) -> float:
    """Mean centroid displacement per frame, in microns. A fiducial bead barely moves."""
    ordered = sorted(dets, key=lambda d: int(d["timepoint"]))
    pts = [d.get("centroid") for d in ordered if d.get("centroid") is not None]
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=float) * float(voxel_um)
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)) / (len(arr) - 1))


def _peak_step_um(dets: list, voxel_um: float) -> float:
    """Largest single-frame centroid displacement, in microns.

    The mean hides stage drift: the lattice series' fiducials average 0.46-0.50 um per
    frame but peak at 2.51-2.77 um. A displacement limit meant to tolerate drift has to
    be applied to this, not to the mean.
    """
    ordered = sorted(dets, key=lambda d: int(d["timepoint"]))
    pts = [d.get("centroid") for d in ordered if d.get("centroid") is not None]
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=float) * float(voxel_um)
    return float(np.max(np.linalg.norm(np.diff(arr, axis=0), axis=1)))


def select_fiducials(
    bead_track_ids: set,
    tracks: dict,
    *,
    keep: int = BEAD_KEEP_FIDUCIALS,
    max_drift_um: float = BEAD_FIDUCIAL_MAX_DRIFT_UM,
    min_nucleus_dist_um: float = BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM,
    voxel_um: float = 1.0,
) -> list:
    """Bead tracks to KEEP as stage-drift references, best first.

    A fiducial must run the whole series (drift is corrected at every timepoint), drift no
    more than ``max_drift_um`` in any single frame, and never come within
    ``min_nucleus_dist_um`` of a nucleus -- a bead that is phagocytosed travels with the
    cell and is worse than useless as a marker.

    Candidates are RANKED by depth rather than cut at a fixed z: the coverslip is the z
    minimum, but a hard threshold is acquisition-specific and would silently keep nothing
    on a series that sits higher in the stack.
    """
    if keep <= 0 or not bead_track_ids:
        return []
    spans = [int(d["timepoint"]) for dets in tracks.values() for d in dets]
    if not spans:
        return []
    first, last = min(spans), max(spans)

    nuclei_by_tp: dict[int, list] = {}
    for tid, dets in tracks.items():
        if tid in bead_track_ids:
            continue
        for d in dets:
            centroid = d.get("centroid")
            if centroid is not None:
                nuclei_by_tp.setdefault(int(d["timepoint"]), []).append(np.asarray(centroid, dtype=float))

    scored = []
    for tid in bead_track_ids:
        dets = sorted(tracks[tid], key=lambda d: int(d["timepoint"]))
        # Pair timepoint with centroid in ONE pass. Filtering the centroids separately
        # drops the frames that have none and silently shifts every later detection
        # against the wrong frame's nuclei.
        located = [
            (int(d["timepoint"]), np.asarray(d["centroid"], dtype=float)) for d in dets if d.get("centroid") is not None
        ]
        if len(located) < 2:
            continue
        if int(dets[0]["timepoint"]) != first or int(dets[-1]["timepoint"]) != last:
            continue  # lost partway: cannot correct drift for the frames it is missing
        if _peak_step_um(dets, voxel_um) > max_drift_um:
            continue
        nearest = float("inf")
        for timepoint, point in located:
            others = nuclei_by_tp.get(timepoint)
            if others:
                nearest = min(nearest, min(float(np.linalg.norm(point - o)) for o in others) * float(voxel_um))
        if nearest < min_nucleus_dist_um:
            continue
        depth = float(np.mean([p[0] for _tp, p in located])) * float(voxel_um)
        scored.append((depth, -nearest, _peak_step_um(dets, voxel_um), tid))
    scored.sort()
    return [tid for *_rest, tid in scored[:keep]]


def plan_bead_removals(
    tracks: dict,
    bead_like_by_timepoint: dict[int, set[int]],
    *,
    min_run: int = BEAD_MIN_RUN,
    min_track_fraction: float = BEAD_MIN_TRACK_FRACTION,
    min_track_frames: int = BEAD_MIN_TRACK_FRAMES,
    max_motion_um: float = BEAD_MAX_MOTION_UM,
    voxel_um: float = 1.0,
    keep_fiducials: int = BEAD_KEEP_FIDUCIALS,
    fiducial_max_drift_um: float = BEAD_FIDUCIAL_MAX_DRIFT_UM,
    fiducial_min_nucleus_dist_um: float = BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM,
    fiducials_out: list | None = None,
    fiducial_labels_out: dict[int, set[int]] | None = None,
) -> dict[int, set[int]]:
    """Which detections to drop: ``{timepoint: {segmentation label ids}}``.

    ``bead_like_by_timepoint`` says which labels looked like a bead in each frame. A
    detection is dropped only when BOTH hold for its track:

    * it sits in a run of ``min_run`` consecutive bead-like frames -- a shorter flash is
      an anaphase daughter, which is bright and small for one or two frames; and
    * the track is bead-like for at least ``min_track_fraction`` of its life -- a bead
      is bead-like throughout, whereas a nucleus with a bead inside it, or a mitotic
      nucleus, is not. Without this the rule deleted 31 detections from an 813 um3
      nucleus track, which removes a real nucleus for those frames.
    """
    # Which tracks are beads at all -- decided before anything is dropped, because the
    # fiducials must be chosen against the NUCLEI, which are simply the tracks left over.
    bead_track_ids = set()
    for tid, dets in tracks.items():
        if not dets:
            continue
        bead_like_count = sum(
            1 for d in dets if int(d["label_id"]) in bead_like_by_timepoint.get(int(d["timepoint"]), ())
        )
        if bead_like_count < min_track_fraction * len(dets):
            continue
        # A bead is a fixed marker: it persists and barely moves. Without these two the
        # rule deleted anaphase daughters, which are bright and small for 3-6 frames.
        if len(dets) < min_track_frames:
            continue
        if _mean_step_um(dets, voxel_um) > max_motion_um:
            continue
        bead_track_ids.add(tid)

    # Keep the best markers instead of erasing every bead: stage drift is corrected
    # downstream from beads that never move, so deleting all of them destroys the
    # reference that correction depends on.
    fiducials = select_fiducials(
        bead_track_ids,
        tracks,
        keep=keep_fiducials,
        max_drift_um=fiducial_max_drift_um,
        min_nucleus_dist_um=fiducial_min_nucleus_dist_um,
        voxel_um=voxel_um,
    )
    if fiducials_out is not None:
        fiducials_out.extend(fiducials)
    if fiducial_labels_out is not None:
        # Keyed by (timepoint, label id), NOT by track id. Retention works by leaving these
        # detections in the mask, so they are tracked again in the second pass and come back
        # with DIFFERENT track ids; only the segmentation label survives the re-track, so it
        # is the only handle that still identifies a fiducial in the final output.
        for tid in fiducials:
            for det in tracks[tid]:
                fiducial_labels_out.setdefault(int(det["timepoint"]), set()).add(int(det["label_id"]))
    if fiducials:
        logger.info(
            "[bead-filter] keeping %d fiducial(s) for drift correction: %s",
            len(fiducials),
            ", ".join(
                f"track {tid} (z {np.mean([d['centroid'][0] for d in tracks[tid]]) * voxel_um:.1f} um, "
                f"peak drift {_peak_step_um(tracks[tid], voxel_um):.2f} um/frame)"
                for tid in fiducials
            ),
        )

    drops: dict[int, set[int]] = {}
    for tid in bead_track_ids:
        if tid in fiducials:
            continue
        dets = tracks[tid]
        ordered = sorted(dets, key=lambda d: int(d["timepoint"]))
        run: list[tuple[int, int]] = []

        def flush(run: list[tuple[int, int]]) -> None:
            if len(run) >= min_run:
                for tp, label in run:
                    drops.setdefault(tp, set()).add(label)

        previous_tp = None
        for det in ordered:
            tp, label = int(det["timepoint"]), int(det["label_id"])
            is_bead = label in bead_like_by_timepoint.get(tp, ())
            contiguous = previous_tp is None or tp == previous_tp + 1
            if is_bead and contiguous:
                run.append((tp, label))
            elif is_bead:
                flush(run)
                run = [(tp, label)]
            else:
                flush(run)
                run = []
            previous_tp = tp
        flush(run)
    return drops


def measure_bead_like(
    timepoints: Iterable[int],
    load_mask: Callable[[int], np.ndarray | None],
    load_image: Callable[[int], np.ndarray | None],
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    prefetch: int = 1,
) -> dict[int, set[int]]:
    """Run :func:`bead_like_labels` over a series. Frames that cannot be read are skipped.

    Reads one frame AHEAD while the current one is measured. The volumes dominate this
    pass and tracking never reads the intensity volumes at all: measured on the lattice
    series, a frame costs ~2.6 s to read (a 241 MB intensity volume plus its 4 MB mask)
    against ~2.2 s to measure, so reading serially spent about half the pass idle. tifffile
    releases the GIL while decompressing, so the read of the next frame overlaps the
    measurement of this one.

    ``prefetch`` is deliberately 1, not a deep queue: each frame in flight holds a mask and
    a volume (~2.8 GB together on this series), and the run has to survive alongside
    everything else on the box.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    ordered = [int(tp) for tp in timepoints]
    out: dict[int, set[int]] = {}
    if not ordered:
        return out
    depth = max(1, int(prefetch))

    def _read(tp: int):
        return tp, load_mask(tp), load_image(tp)

    with ThreadPoolExecutor(max_workers=depth, thread_name_prefix="bead-read") as pool:
        upcoming = iter(ordered)
        inflight: deque = deque()
        for _ in range(depth):
            nxt = next(upcoming, None)
            if nxt is None:
                break
            inflight.append(pool.submit(_read, nxt))
        while inflight:
            tp, masks, image = inflight.popleft().result()
            nxt = next(upcoming, None)
            if nxt is not None:
                inflight.append(pool.submit(_read, nxt))
            if masks is None or image is None:
                logger.warning("bead filter: no mask or image for T%d; leaving that frame alone", tp)
                continue
            out[tp] = bead_like_labels(
                masks, image, voxel_volume_um3, min_intensity=min_intensity, max_volume_um3=max_volume_um3
            )
            del masks, image
    return out


def drop_labels(mask: np.ndarray, labels: set[int], boxes: list | None = None) -> tuple[np.ndarray, int]:
    """Set ``labels`` to background. Returns ``(mask, number actually removed)``.

    One ``isin`` pass rather than two full-volume comparisons per label (an ``.any()``
    probe and then an assignment). This applier runs on EVERY frame, where the rejoin and
    split appliers only touch the timepoints they planned. Measured on a real lattice frame
    removing 7 labels: 1.89 s -> 1.23 s, identical output, about 2.2 min over 200 frames.

    The remaining second is memory bandwidth on a 1.38 GB volume, not algorithm: the copy
    is deliberate because the caller owns ``mask``. Given ``boxes`` (``ndi.find_objects(mask)``,
    which the corrective pass after this one needs anyway), each label is erased inside its
    own box instead: the copy and a few small regions.
    """
    if not labels:
        return mask, 0
    # Do not cast the ids to the mask dtype: numpy raises OverflowError for a value the
    # dtype cannot hold (measured: 65536 against uint16), so a single stray id would abort
    # the whole run. Such a label cannot be in the mask anyway, so drop it and carry on.
    info = np.iinfo(mask.dtype)
    wanted_ids = sorted(x for x in (int(v) for v in labels) if info.min <= x <= info.max)
    if not wanted_ids:
        return mask, 0
    if isinstance(mask, LazyLabels):  # out of core: erased through the frame's LUT
        present = [x for x in wanted_ids if x > 0 and mask.area(x)]
        if not present:
            return mask, 0
        out = mask.copy()
        out.relabel(dict.fromkeys(present, 0))
        return out, len(present)
    if boxes is not None and wanted_ids[0] > 0:
        out, removed = mask, 0
        for label in wanted_ids:
            box = boxes[label - 1] if label <= len(boxes) else None
            if box is None:  # absent from the frame
                continue
            if out is mask:
                out = copy_labels(mask)
            region = out[box]
            region[region == label] = 0
            removed += 1
        return out, removed
    hit = np.isin(mask, np.array(wanted_ids, dtype=mask.dtype))
    if not hit.any():
        return mask, 0
    removed = int(np.unique(mask[hit]).size)
    out = copy_labels(mask)
    out[hit] = 0
    return out, removed


class BeadRemover:
    """Applies a :func:`plan_bead_removals` plan frame by frame."""

    def __init__(self, plan: dict[int, set[int]]) -> None:
        self.plan = {int(tp): {int(x) for x in labels} for tp, labels in plan.items()}
        self.removed = 0

    def apply(self, mask: np.ndarray, timepoint: int, index: dict | None = None) -> np.ndarray:
        """Erase this frame's planned beads.

        ``index``: the frame's ``{"mask": array, "boxes": ndi.find_objects(array)}``, shared with
        the passes after this one (see FragmentRejoiner.apply). Given it, the beads are erased
        inside their own boxes and the index is left describing the result.
        """
        wanted = self.plan.get(int(timepoint))
        if not wanted:
            return mask
        boxes = None
        if index is not None:
            from scipy import ndimage as ndi

            if index.get("mask") is not mask:
                index["mask"], index["boxes"] = (
                    mask,
                    ndi.find_objects(mask) if not isinstance(mask, LazyLabels) else (mask.find_objects()),
                )
            boxes = index["boxes"]
        before = mask
        mask, removed = drop_labels(mask, wanted, boxes=boxes)
        if index is not None and mask is not before:
            gone = {int(x) for x in wanted}
            index["mask"], index["boxes"] = mask, [None if i + 1 in gone else b for i, b in enumerate(boxes or [])]
        self.removed += removed
        if removed:
            logger.info("T%d: removed %d bead detection(s) %s", timepoint, removed, sorted(wanted)[:8])
        return mask

    def summary(self) -> dict[str, Any]:
        return {"planned_timepoints": len(self.plan), "detections_removed": self.removed}


def bead_candidate_labels(
    tracks: dict,
    voxel_volume_um3: float,
    *,
    max_volume_um3: float = BEAD_MAX_UM3,
    min_track_fraction: float = BEAD_MIN_TRACK_FRACTION,
    min_track_frames: int = BEAD_MIN_TRACK_FRAMES,
    max_motion_um: float = BEAD_MAX_MOTION_UM,
    voxel_um: float = 1.0,
) -> dict[int, dict[int, tuple[tuple[float, ...], int]]]:
    """``{timepoint: {label: ((z, y, x) centroid, voxel_count)}}`` for every detection that could be dropped.

    :func:`plan_bead_removals` only ever drops detections of tracks that are long enough,
    still enough and bead-like for ``min_track_fraction`` of their life -- and a detection
    can only be bead-like if it is under ``max_volume_um3``. All three are necessary
    conditions readable from the tracks alone, so any track failing one of them can never
    be a bead no matter what its intensity is, and measuring it cannot change the plan.
    On the AICS61 series that leaves ~6 labels per frame out of ~150.
    """
    out: dict[int, dict[int, tuple[tuple[float, ...], int]]] = {}
    for dets in tracks.values():
        if not dets or len(dets) < min_track_frames:
            continue
        small = [d for d in dets if int(d.get("area") or 0) * voxel_volume_um3 < max_volume_um3]
        if len(small) < min_track_fraction * len(dets):
            continue
        if _mean_step_um(dets, voxel_um) > max_motion_um:
            continue
        for d in small:
            out.setdefault(int(d["timepoint"]), {})[int(d["label_id"])] = (
                tuple(float(c) for c in d["centroid"][:3]),
                int(d["area"]),
            )
    return out


class _StripWindowReader:
    """Reads boxes out of a label TIFF and its intensity TIFF, decoding only the strips needed.

    A bead-sized box is ~130 rows of a 970-row lattice plane, so decoding whole planes spent
    most of the time on pixels nothing looked at. Anything that is not a plain strip layout
    falls back to decoding the plane.
    """

    def __init__(self, mtf, itf) -> None:
        self.files = (mtf, itf)
        self.pages = (mtf.pages, itf.pages)
        self.nz = len(mtf.pages)
        self.ok = self.nz == len(itf.pages)
        self.ny, self.nx = mtf.pages[0].shape[-2:]
        self._strips: dict[tuple[int, int, int], np.ndarray] = {}

    def rows(self, which: int, z: int, y0: int, y1: int) -> np.ndarray:
        tf, pages = self.files[which], self.pages[which]
        page = pages[z]
        kf = page.keyframe
        rps = int(kf.rowsperstrip or 0)
        if kf.is_tiled or rps <= 0 or len(page.dataoffsets) * rps < kf.imagelength:
            return page.asarray()[y0:y1]
        parts = []
        for si in range(y0 // rps, (y1 - 1) // rps + 1):
            key = (which, z, si)
            if key not in self._strips:
                tf.filehandle.seek(page.dataoffsets[si])
                seg, _idx, _shape = kf.decode(tf.filehandle.read(page.databytecounts[si]), si)
                self._strips[key] = np.asarray(seg).reshape(-1, kf.imagewidth)
            parts.append(self._strips[key])
        block = parts[0] if len(parts) == 1 else np.concatenate(parts)
        base = (y0 // rps) * rps
        return block[y0 - base : y1 - base]

    def label_values(self, label: int, centroid, area: int) -> np.ndarray | None:
        """Intensity values of ``label``'s voxels, or None when it reaches past its box.

        The box is twice the equivalent-sphere radius (+margin) on every axis; the voxel
        count proves the whole label is inside, so the values are exactly the label's own.
        """
        r = int(2.0 * (3.0 * float(area) / (4.0 * np.pi)) ** (1 / 3)) + 8
        zc, yc, xc = (int(round(c)) for c in centroid)
        z0, z1 = max(0, zc - r), min(self.nz, zc + r + 1)
        y0, y1 = max(0, yc - r), min(self.ny, yc + r + 1)
        x0, x1 = max(0, xc - r), min(self.nx, xc + r + 1)
        mwin = np.stack([self.rows(0, z, y0, y1)[:, x0:x1] for z in range(z0, z1)])
        sel = mwin == label
        if int(sel.sum()) != int(area):
            return None
        return np.stack([self.rows(1, z, y0, y1)[:, x0:x1] for z in range(z0, z1)])[sel]


def _open_mask(path):
    """A label TIFF opened from memory.

    Measuring a box reads each plane's IFD and strips with a small read apiece, and over a
    network or WSL-mounted drive every one of those is a round trip: 10 nucleus-sized labels
    of a lattice frame took ~4 s read from the files, ~2.5 s with the mask (4 MB compressed,
    one read) parsed from memory. Intensity volumes stay on disk; they are 60x larger.
    """
    import io

    import tifffile

    return tifffile.TiffFile(io.BytesIO(Path(path).read_bytes()))


class _FrameVolumes:
    """A frame's mask and intensity volumes, decoded in full at most once and only on demand."""

    def __init__(self, mtf, itf) -> None:
        self.files = (mtf, itf)
        self._arrays: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self) -> tuple[np.ndarray, np.ndarray]:
        if self._arrays is None:
            self._arrays = (self.files[0].asarray(), self.files[1].asarray())
        return self._arrays


def _bead_like_with(
    reader: _StripWindowReader,
    full: _FrameVolumes,
    candidates: dict[int, tuple[tuple[float, ...], int]],
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float,
    percentile: float = 99.0,
) -> set[int]:
    """:func:`_bead_like_in_window` on an open frame."""
    if not candidates or not reader.ok:
        return set()
    out: set[int] = set()
    for lab, (centroid, area) in candidates.items():
        values = reader.label_values(lab, centroid, area)
        if values is None:
            return bead_like_labels(
                *full(),
                voxel_volume_um3,
                min_intensity=min_intensity,
                max_volume_um3=max_volume_um3,
            ) & set(candidates)
        if area * voxel_volume_um3 >= max_volume_um3:
            continue
        if values.size and float(np.percentile(values, percentile)) >= min_intensity:
            out.add(int(lab))
    return out


def _percentiles_with(
    reader: _StripWindowReader,
    full: _FrameVolumes,
    labels: dict[int, tuple[tuple[float, ...], int]],
    percentile: float = 99.0,
) -> dict[int, float | None]:
    """:func:`label_percentiles` on an open frame."""
    out: dict[int, float | None] = {}
    for lab, (centroid, area) in labels.items():
        values = reader.label_values(lab, centroid, area) if reader.ok else None
        if values is None:
            masks, image = full()
            values = image[masks == lab]
        out[int(lab)] = float(np.percentile(values, percentile)) if values.size else None
    return out


def _bead_like_in_window(
    mask_path,
    image_path,
    candidates: dict[int, tuple[tuple[float, ...], int]],
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float,
    percentile: float = 99.0,
) -> set[int]:
    """:func:`bead_like_labels` for ``candidates`` only, reading just the boxes they occupy.

    Each candidate's percentile is taken over exactly the same voxels as the full-volume
    measurement -- its whole label -- and a label reaching past its box sends the frame
    down the full-volume path instead, so the result is identical.
    """
    import tifffile

    if not candidates:
        return set()
    with _open_mask(mask_path) as mtf, tifffile.TiffFile(str(image_path)) as itf:
        return _bead_like_with(
            _StripWindowReader(mtf, itf),
            _FrameVolumes(mtf, itf),
            candidates,
            voxel_volume_um3,
            min_intensity=min_intensity,
            max_volume_um3=max_volume_um3,
            percentile=percentile,
        )


def foreground_percentiles(labels: np.ndarray, values: np.ndarray, percentile: float = 99.0) -> dict[int, float]:
    """``{label: np.percentile(its values, percentile)}`` for every label of a frame's foreground.

    ``labels``/``values``: every foreground voxel's label and image value (a tracked frame's
    ``SparseLabels.labels`` and the image there). Each label's values go to ``np.percentile``
    whole, so the result is what :func:`label_percentiles` reads out of the files: an order
    statistic does not depend on the order the voxels come in. The grouping sort runs on the
    GPU when there is one.
    """
    if not labels.size:
        return {}
    from bfs2.utils.xp import HAS_CUPY

    if HAS_CUPY:  # pragma: no cover - GPU only
        import cupy as cp

        from bfs2.utils.xp import to_device_pinned

        order = cp.argsort(to_device_pinned(labels))
        grouped = cp.asnumpy(to_device_pinned(values)[order])
        del order
    else:
        grouped = values[np.argsort(labels)]
    counts = np.bincount(labels)
    ends = np.cumsum(counts)
    return {
        int(lab): float(np.percentile(grouped[ends[lab] - counts[lab] : ends[lab]], percentile))
        for lab in np.flatnonzero(counts)
        if lab
    }


def label_percentiles(
    mask_path, image_path, labels: dict[int, tuple[tuple[float, ...], int]], percentile: float = 99.0
) -> dict[int, float | None]:
    """``{label: intensity percentile}`` over each label's own voxels; None if it cannot be measured."""
    import tifffile

    with _open_mask(mask_path) as mtf, tifffile.TiffFile(str(image_path)) as itf:
        return _percentiles_with(_StripWindowReader(mtf, itf), _FrameVolumes(mtf, itf), labels, percentile)


def measure_bead_like_candidates(
    candidates_by_tp: dict[int, dict[int, tuple[tuple[float, ...], int]]],
    mask_path_for: Callable[[int], Any],
    image_path_for: Callable[[int], Any],
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    workers: int = 4,
    percentile_labels: dict[int, dict[int, tuple[tuple[float, ...], int]]] | None = None,
    percentiles_out: dict[tuple[int, int], float | None] | None = None,
    known_percentiles: dict[int, dict[int, float]] | None = None,
) -> dict[int, set[int]]:
    """Bead-like labels per frame, measured only where :func:`bead_candidate_labels` says it matters.

    Frames with no candidate are not read at all. Frames are independent and tifffile
    releases the GIL while decoding, so they are read side by side.

    ``percentile_labels`` (``{timepoint: {label: (centroid, area)}}``) are measured in the
    same sweep, into ``percentiles_out[(timepoint, label)]`` as :func:`label_percentiles`
    would: each frame is opened, its IFDs parsed and its strips decoded once for both.
    Measured apart, the two sweeps cost 8.3 min against main's 4.1 on the AICS61 series.

    ``known_percentiles`` (``{timepoint: {label: percentile}}`` of EVERY label in the frame,
    from :func:`foreground_percentiles` on these same mask and image files) stands in for
    reading a frame: the tracking pass had each frame in memory, and reading the boxes back
    was 6.7 min of the AICS61 run. A label it lacks is absent from the frame.
    """
    import tifffile

    percentile_labels = percentile_labels or {}
    known_percentiles = known_percentiles or {}

    def _one(tp: int):
        try:
            mp, ip = mask_path_for(tp), image_path_for(tp)
        except KeyError:
            return tp, None, {}
        if mp is None or ip is None:
            return tp, None, {}
        candidates, labels = candidates_by_tp.get(tp) or {}, percentile_labels.get(tp) or {}
        if tp in known_percentiles:
            known = known_percentiles[tp]
            bead = {
                int(lab)
                for lab, (_centroid, area) in candidates.items()
                if area * voxel_volume_um3 < max_volume_um3 and known.get(lab, -np.inf) >= min_intensity
            }
            return tp, bead, {int(lab): known.get(lab) for lab in labels}
        with _open_mask(mp) as mtf, tifffile.TiffFile(str(ip)) as itf:
            reader, full = _StripWindowReader(mtf, itf), _FrameVolumes(mtf, itf)
            bead = _bead_like_with(
                reader, full, candidates, voxel_volume_um3, min_intensity=min_intensity, max_volume_um3=max_volume_um3
            )
            return tp, bead, _percentiles_with(reader, full, labels)

    from concurrent.futures import ThreadPoolExecutor

    out: dict[int, set[int]] = {}
    candidate_tps = {tp for tp, c in candidates_by_tp.items() if c}
    tps = sorted(candidate_tps | {tp for tp, labels in percentile_labels.items() if labels})
    with ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="bead-win") as pool:
        for tp, labels, measured in pool.map(_one, tps):
            if percentiles_out is not None:
                percentiles_out.update({(tp, lab): v for lab, v in measured.items()})
            if tp not in candidate_tps:
                continue
            if labels is None:
                logger.warning("bead filter: no mask or image for T%d; leaving that frame alone", tp)
                continue
            out[tp] = labels
    return out


#: A division is a bead separating from a nucleus when exactly one child is bead-bright
#: and bead-sized and every other child is at most this fraction of its brightness.
#: Reviewed on the AICS61 series: every "division" the reviewer rejected as a nucleus
#: shedding a bead it had fused with (136, 319, 96, 452, 371) had one child at 53.9-56.3k
#: and the other at 0.19-0.45x of it, while the confirmed divisions had matched children
#: (26k/27k, 31k/31k). The one unreviewed division near the line -- 92 at T165, children
#: 48.1k and 28.2k (0.59x) -- is why this is 0.5 and not 0.6: the margin is to the
#: reviewed cases, not to a guess. Anaphase daughters can both be bright; they stay
#: matched, so they are never split here.
BEAD_SPLIT_DIM_RATIO = 0.5


#: A bead still fused with a nucleus when it comes off reads too big for a bead at the
#: separation itself (453 at T242: 902 um3, then 660, 437, 484), and the nucleus child can
#: read bright in that first frame (371 at T214: 44k, then 16k, 25k, 26k). So each child is
#: also judged over its first few detections: median p99 and smallest volume.
BEAD_SPLIT_WINDOW = 5

#: ...but a window also lets through a real division whose second daughter carries the
#: bead (136 at T210: 364 at 55k, 674 um3). The nucleus child tells them apart. When a bead
#: comes off, the nucleus keeps most of the parent: 0.77-0.78 of its last volume on the
#: reviewed cases, and 0.55 and 0.51 on 364@T214 and 371@T242. A division leaves each
#: daughter about half (361 at T210: 0.42). The bead child must also be bright in its first
#: frame, which keeps 133 at T219 (share 0.49, but its daughter fused with the bead a frame
#: later). Of the divisions in the AICS61 run's first and final passes, the windowed rule
#: matches only 364@T214 and 371@T242.
BEAD_SPLIT_NUCLEUS_SHARE = 0.45


def division_children(tracks: dict, window: int = 1) -> dict[int, list[list[dict]]]:
    """``{parent track id: [first ``window`` detections of each child track]}`` per division."""
    by_id = {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in tracks.items() if v}
    out: dict[int, list[list[dict]]] = {}
    for tid, dets in by_id.items():
        kids = sorted({int(k) for d in dets for k in (d.get("children_ids") or []) if k})
        heads = [by_id[k][:window] for k in kids if k in by_id]
        if len(heads) >= 2:
            out[tid] = heads
    return out


def plan_bead_split_divisions(
    tracks: dict,
    p99: dict[tuple[int, int], float | None],
    *,
    min_intensity: float,
    voxel_volume_um3: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    dim_ratio: float = BEAD_SPLIT_DIM_RATIO,
    window: int = BEAD_SPLIT_WINDOW,
    nucleus_share: float = BEAD_SPLIT_NUCLEUS_SHARE,
) -> dict[int, set[int]]:
    """``{timepoint: {label}}`` of bead children to detach from the divisions they fake.

    ``p99`` maps ``(timepoint, label)`` of each child's first ``window`` detections to its
    intensity percentile. A division is a bead coming off when exactly one child is
    bead-bright and bead-sized and every other child is at most ``dim_ratio`` of it --
    judged on the first detections alone, or over the ``window`` when the nucleus child
    also keeps ``nucleus_share`` of the parent.
    """

    def key(d: dict) -> tuple[int, int]:
        return (int(d["timepoint"]), int(d["label_id"]))

    def um3(d: dict) -> float:
        return int(d.get("area") or 0) * voxel_volume_um3

    def bead_child(heads: list[list[dict]], bright_of, small_of) -> int | None:
        bright = [i for i, h in enumerate(heads) if (bright_of(h) or 0) >= min_intensity and small_of(h)]
        if len(bright) != 1:
            return None
        ref = bright_of(heads[bright[0]])
        others = [bright_of(h) for i, h in enumerate(heads) if i != bright[0]]
        return bright[0] if all(v is not None and v <= dim_ratio * ref for v in others) else None

    def windowed_p99(h: list[dict]) -> float | None:
        vals = [p99.get(key(d)) for d in h]
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else None

    last = {int(t): max(v, key=lambda d: int(d["timepoint"])) for t, v in tracks.items() if v}
    out: dict[int, set[int]] = {}
    for parent, heads in division_children(tracks, window).items():
        i = bead_child(heads, lambda h: p99.get(key(h[0])), lambda h: um3(h[0]) < max_volume_um3)
        if i is None:
            # A bead is bright from the frame it comes off; a daughter that fuses with a
            # bead LATER is not (133 at T219: 385 read 25k at birth, then 54k).
            i = bead_child(
                heads,
                windowed_p99,
                lambda h: min(um3(d) for d in h) < max_volume_um3 and (p99.get(key(h[0])) or 0) >= min_intensity,
            )
            parent_um3 = um3(last[parent])
            if i is not None and not all(
                um3(h[0]) >= nucleus_share * parent_um3 for j, h in enumerate(heads) if j != i
            ):
                i = None
        if i is not None:
            tp, label = key(heads[i][0])
            out.setdefault(tp, set()).add(label)
    return out


def absorb_track(tracks_dict: dict, parent: int, child: int) -> int:
    """Move ``child``'s detections into ``parent`` (its only continuation). Returns where they start.

    The continuation merge cannot be relied on for this when a bead is involved: a
    bead-fused parent reads far bigger than the bare nucleus that continues it (364@T214:
    1141 um3 -> 629), which is outside its volume band, so the link stays unfolded and the
    short bead-fused segment is then deleted as a short track.
    """
    moved = tracks_dict.pop(child)
    for n in tracks_dict[parent]:
        if getattr(n, "children_ids", None) and child in n.children_ids:
            n.children_ids = [k for k in n.children_ids if k != child]
    for n in moved:
        n.track_id = parent
    first = min(moved, key=lambda n: int(n.timepoint))
    first.parent_id = None
    first.parent_object_number = None
    first.parent_image_number = None
    for k in {int(c) for n in moved for c in (getattr(n, "children_ids", None) or [])}:
        for m in tracks_dict.get(k, ()):
            if getattr(m, "parent_id", None) == child:
                m.parent_id = parent
    tracks_dict[parent] = sorted([*tracks_dict[parent], *moved], key=lambda n: int(n.timepoint))
    return int(first.timepoint)


def _only_child(tracks_dict: dict, tid: int) -> int | None:
    kids = {int(k) for n in tracks_dict.get(tid, ()) for k in (getattr(n, "children_ids", None) or [])}
    if len(kids) != 1:
        return None
    (kid,) = kids
    dets = tracks_dict.get(kid)
    if not dets or getattr(min(dets, key=lambda n: int(n.timepoint)), "parent_id", None) != tid:
        return None
    return kid


def detach_bead_children(
    tracks_dict: dict, plan: dict[int, set[int]], moves: list[tuple[int, int, int]] | None = None
) -> int:
    """Remove the planned bead children from their parents' lineage. Returns how many.

    The parent is left with its nucleus child only. With ``moves`` given, that child is
    absorbed into the parent (see :func:`absorb_track`) and each ``(child, parent, from
    timepoint)`` is appended, for the written masks to follow; without it the continuation
    merge is left to fold the link.
    """
    if not plan:
        return 0
    detached: list[tuple[int, int]] = []
    for tid, nuclei in tracks_dict.items():
        if not nuclei:
            continue
        first = min(nuclei, key=lambda n: int(n.timepoint))
        parent = getattr(first, "parent_id", None)
        if not parent or int(first.label_id) not in plan.get(int(first.timepoint), ()):
            continue
        for n in tracks_dict.get(parent, ()):
            kids = getattr(n, "children_ids", None)
            if kids and tid in kids:
                n.children_ids = [k for k in kids if k != tid]
        first.parent_id = None
        first.parent_object_number = None
        first.parent_image_number = None
        detached.append((int(first.timepoint), int(parent)))
        logger.info("T%d: detached bead %s from parent track %s -- not a division", first.timepoint, tid, parent)
    if moves is not None:
        # In time order, following each absorbed track to the one that now holds it: 371 is
        # absorbed into 364 at T214 before its own bead comes off at T242.
        owner: dict[int, int] = {}
        for _tp, parent in sorted(detached):
            while parent in owner:
                parent = owner[parent]
            kid = _only_child(tracks_dict, parent) if parent in tracks_dict else None
            if kid is not None:
                moves.append((kid, parent, absorb_track(tracks_dict, parent, kid)))
                owner[kid] = parent
    return len(detached)


#: A bead can also HIDE a lineage event the tracker never records as one. Two shapes, both
#: on the AICS61 series:
#:
#: * handoff -- a nucleus fused with a bead separates from it and the track follows the bead
#:   (96 at T232: 1588 um3 at 55k -> a 820 um3 bead piece still at 56k that shrinks to
#:   298, and a dim 756 um3 parentless nucleus beside it). The nucleus loses its id.
#: * hidden division -- a mitosis whose second daughter fuses with a bead the frame it forms,
#:   so the fused object reads bead-bright and the division is never linked (137 at T200 and
#:   439 at T237, both confirmed by the reviewer). The two daughters sit either side of the
#:   parent: their midpoint 1.4-2.6 um from it, 14-16 um apart, the free one 0.42-0.45 of it.
#:
#: Dry run over every parentless track of the corrected run (25) and of an uncorrected first
#: pass (104): the rules below match exactly those three events.
HIDDEN_MAX_DIST_UM = 12.0
HIDDEN_MIDPOINT_UM = 4.0
HIDDEN_SEPARATION_UM = (6.0, 20.0)
HIDDEN_DAUGHTER_SHARE = (0.25, 0.75)
HANDOFF_CONSERVATION = (0.8, 1.2)
#: Candidate neighbours for the fused daughter are read this far from the free one.
_HIDDEN_SEARCH_UM = 25.0


def _by_track(tracks: dict) -> dict[int, list[dict]]:
    return {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in tracks.items() if v}


def _parentless_heads(by_id: dict[int, list[dict]]) -> list[tuple[int, dict]]:
    """Tracks born after the first frame with no parent: ``[(track id, first detection)]``."""
    if not by_id:
        return []
    t0 = min(int(v[0]["timepoint"]) for v in by_id.values())
    return [
        (t, v[0]) for t, v in by_id.items() if int(v[0]["timepoint"]) > t0 and not any(d.get("parent_id") for d in v)
    ]


def bead_lineage_candidates(
    tracks: dict, scale_um: tuple[float, float, float]
) -> dict[int, dict[int, tuple[tuple[float, ...], int]]]:
    """``{timepoint: {label: (centroid, area)}}`` to measure for :func:`plan_bead_hidden_lineage`."""
    by_id = _by_track(tracks)
    at: dict[int, dict[int, dict]] = {}
    for tid, dets in by_id.items():
        for d in dets:
            at.setdefault(int(d["timepoint"]), {})[tid] = d
    scale = np.asarray(scale_um, float)
    out: dict[int, dict[int, tuple[tuple[float, ...], int]]] = {}

    def want(d: dict) -> None:
        out.setdefault(int(d["timepoint"]), {})[int(d["label_id"])] = (
            tuple(float(c) for c in d["centroid"][:3]),
            int(d["area"]),
        )

    for _tid, head in _parentless_heads(by_id):
        t = int(head["timepoint"])
        c = np.asarray(head["centroid"][:3], float) * scale
        want(head)
        for d in at.get(t - 1, {}).values():
            if np.linalg.norm(np.asarray(d["centroid"][:3], float) * scale - c) <= HIDDEN_MAX_DIST_UM:
                want(d)
        for tid, d in at.get(t, {}).items():
            if np.linalg.norm(np.asarray(d["centroid"][:3], float) * scale - c) <= _HIDDEN_SEARCH_UM:
                want(d)
                if tid in at.get(t - 1, {}):
                    want(at[t - 1][tid])
    return out


def plan_bead_hidden_lineage(
    tracks: dict,
    p99: dict[tuple[int, int], float | None],
    *,
    min_intensity: float,
    scale_um: tuple[float, float, float],
    voxel_volume_um3: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    dim_ratio: float = BEAD_SPLIT_DIM_RATIO,
    window: int = BEAD_SPLIT_WINDOW,
) -> list[dict]:
    """Handoffs and hidden divisions, keyed by segmentation label so pass 2 can find them.

    ``{"kind": "handoff", "t", "bead", "nucleus"}``: the track holding label ``bead`` at
    ``t`` is a bead from ``t`` on; its nucleus continues as label ``nucleus``.
    ``{"kind": "division", "t", "parent", "free", "fused"}``: label ``parent`` at ``t - 1``
    divided into ``free`` and the daughter fused into ``fused`` at ``t``.
    """
    by_id = _by_track(tracks)
    at: dict[int, dict[int, dict]] = {}
    for tid, dets in by_id.items():
        for d in dets:
            at.setdefault(int(d["timepoint"]), {})[tid] = d
    scale = np.asarray(scale_um, float)
    last = {t: int(v[-1]["timepoint"]) for t, v in by_id.items()}

    def pos(d: dict) -> np.ndarray:
        return np.asarray(d["centroid"][:3], float) * scale

    def um3(d: dict) -> float:
        return int(d.get("area") or 0) * voxel_volume_um3

    def bright(d: dict) -> float | None:
        return p99.get((int(d["timepoint"]), int(d["label_id"])))

    plan: list[dict] = []
    for o, head in _parentless_heads(by_id):
        t = int(head["timepoint"])
        p_free = bright(head)
        if p_free is None or p_free >= min_intensity:
            continue
        near_before = {
            tid: d for tid, d in at.get(t - 1, {}).items() if np.linalg.norm(pos(d) - pos(head)) <= HIDDEN_MAX_DIST_UM
        }
        handoffs = []
        for a, da in near_before.items():
            now = at.get(t, {}).get(a)
            if now is None or a == o:
                continue
            p_before, p_now = bright(da), bright(now)
            if p_before is None or p_now is None or p_before < min_intensity or p_now < min_intensity:
                continue
            if p_free > dim_ratio * p_now:
                continue
            if not HANDOFF_CONSERVATION[0] <= (um3(now) + um3(head)) / max(um3(da), 1e-9) <= HANDOFF_CONSERVATION[1]:
                continue
            history = [um3(d) for d in by_id[a] if int(d["timepoint"]) < t]
            ahead = [um3(d) for d in by_id[a] if t <= int(d["timepoint"]) < t + window]
            if float(np.median(history)) >= max_volume_um3 and min(ahead) < max_volume_um3:
                handoffs.append(
                    {"kind": "handoff", "t": t, "bead": int(now["label_id"]), "nucleus": int(head["label_id"])}
                )
        if len(handoffs) == 1:
            plan.extend(handoffs)
            continue
        divisions = []
        for pid, dp in near_before.items():
            p_parent = bright(dp)
            if pid == o or p_parent is None or p_parent >= min_intensity or dp.get("children_ids"):
                continue
            share = um3(head) / max(um3(dp), 1e-9)
            if not HIDDEN_DAUGHTER_SHARE[0] <= share <= HIDDEN_DAUGHTER_SHARE[1]:
                continue
            for q, dq in at.get(t, {}).items():
                if q == o or (bright(dq) or 0) < min_intensity:
                    continue
                if q != pid:
                    was = at.get(t - 1, {}).get(q)
                    if last[pid] != t - 1 or was is None or (bright(was) or 0) < min_intensity:
                        continue
                mid = float(np.linalg.norm((pos(dq) + pos(head)) / 2 - pos(dp)))
                sep = float(np.linalg.norm(pos(dq) - pos(head)))
                if mid <= HIDDEN_MIDPOINT_UM and HIDDEN_SEPARATION_UM[0] <= sep <= HIDDEN_SEPARATION_UM[1]:
                    divisions.append(
                        {
                            "kind": "division",
                            "t": t,
                            "parent": int(dp["label_id"]),
                            "free": int(head["label_id"]),
                            "fused": int(dq["label_id"]),
                        }
                    )
        if len(divisions) == 1:
            plan.extend(divisions)
    return sorted(plan, key=lambda e: e["t"])


def apply_bead_hidden_lineage(tracks_dict: dict, plan: list[dict], next_track_id: int) -> list[tuple[int, int, int]]:
    """Apply a :func:`plan_bead_hidden_lineage` plan to live tracks, in time order.

    Returns the track moves ``[(old id, new id, from timepoint)]`` in the order made --
    splits, and continuations absorbed into their track: the written masks must move each
    ``old`` label to ``new`` from that timepoint on.
    """
    idx = {(int(n.timepoint), int(n.label_id)): n for ns in tracks_dict.values() for n in ns}
    splits: list[tuple[int, int, int]] = []

    def split(tid: int, tp: int) -> int:
        nonlocal next_track_id
        dets = tracks_dict[tid]
        head = [n for n in dets if int(n.timepoint) < tp]
        if not head:
            return tid
        new = next_track_id
        next_track_id += 1
        tail = [n for n in dets if int(n.timepoint) >= tp]
        tracks_dict[tid], tracks_dict[new] = head, tail
        for n in tail:
            n.track_id = new
        for k in {int(c) for n in tail for c in (getattr(n, "children_ids", None) or [])}:
            for m in tracks_dict.get(k, ()):
                if getattr(m, "parent_id", None) == tid:
                    m.parent_id = new
        splits.append((tid, new, tp))
        return new

    def orphan_head(n) -> bool:
        first = min(tracks_dict[n.track_id], key=lambda x: int(x.timepoint))
        return first is n and not getattr(n, "parent_id", None)

    def link(parent: int, child: int) -> None:
        tail = max(tracks_dict[parent], key=lambda x: int(x.timepoint))
        first = min(tracks_dict[child], key=lambda x: int(x.timepoint))
        first.parent_id = parent
        first.parent_object_number = tail.label_id
        first.parent_image_number = tail.timepoint
        tail.children_ids = [*(getattr(tail, "children_ids", None) or []), child]

    for e in plan:
        t = int(e["t"])
        if e["kind"] == "handoff":
            bead, nucleus = idx.get((t, int(e["bead"]))), idx.get((t, int(e["nucleus"])))
            if bead is None or nucleus is None or not orphan_head(nucleus) or bead.track_id == nucleus.track_id:
                continue
            owner = int(bead.track_id)
            if split(owner, t) == owner:
                continue
            nucleus_track = int(nucleus.track_id)
            splits.append((nucleus_track, owner, absorb_track(tracks_dict, owner, nucleus_track)))
            logger.info("T%d: bead left nucleus track %s; its nucleus (track %s) keeps the id", t, owner, nucleus_track)
        else:
            parent = idx.get((t - 1, int(e["parent"])))
            free, fused = idx.get((t, int(e["free"]))), idx.get((t, int(e["fused"])))
            if parent is None or free is None or fused is None or not orphan_head(free):
                continue
            pid, owner = int(parent.track_id), int(fused.track_id)
            if any(getattr(n, "children_ids", None) for n in tracks_dict[pid] if int(n.timepoint) < t):
                continue
            if owner != pid and (
                any(int(n.timepoint) >= t for n in tracks_dict[pid])
                or (not any(int(n.timepoint) < t for n in tracks_dict[owner]) and not orphan_head(fused))
            ):
                continue
            daughter = split(owner, t)
            link(pid, int(free.track_id))
            link(pid, daughter)
            kid = _only_child(tracks_dict, daughter)
            if kid is not None:
                splits.append((kid, daughter, absorb_track(tracks_dict, daughter, kid)))
            logger.info(
                "T%d: division of track %s hidden by a bead -- daughters %s and %s (fused)",
                t,
                pid,
                free.track_id,
                daughter,
            )
    return splits


def split_remaps(splits: list[tuple[int, int, int]], timepoints) -> dict[int, dict[int, int]]:
    """``{timepoint: {old label: new label}}`` that moves the written masks with ``splits``."""
    out: dict[int, dict[int, int]] = {}
    for tp in timepoints:
        remap: dict[int, int] = {}
        for old, new, start in splits:
            if int(tp) < start:
                continue
            for k, v in remap.items():
                if v == old:
                    remap[k] = new
            remap.setdefault(old, new)
        if remap:
            out[int(tp)] = remap
    return out
