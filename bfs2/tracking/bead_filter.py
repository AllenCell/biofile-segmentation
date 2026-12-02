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
from typing import Any

import numpy as np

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


def drop_labels(mask: np.ndarray, labels: set[int]) -> tuple[np.ndarray, int]:
    """Set ``labels`` to background. Returns ``(mask, number actually removed)``.

    One ``isin`` pass rather than two full-volume comparisons per label (an ``.any()``
    probe and then an assignment). This applier runs on EVERY frame, where the rejoin and
    split appliers only touch the timepoints they planned. Measured on a real lattice frame
    removing 7 labels: 1.89 s -> 1.23 s, identical output, about 2.2 min over 200 frames.

    The remaining second is memory bandwidth on a 1.38 GB volume, not algorithm: the copy
    is deliberate because the caller owns ``mask``.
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
    hit = np.isin(mask, np.array(wanted_ids, dtype=mask.dtype))
    if not hit.any():
        return mask, 0
    removed = int(np.unique(mask[hit]).size)
    out = mask.copy()
    out[hit] = 0
    return out, removed


class BeadRemover:
    """Applies a :func:`plan_bead_removals` plan frame by frame."""

    def __init__(self, plan: dict[int, set[int]]) -> None:
        self.plan = {int(tp): {int(x) for x in labels} for tp, labels in plan.items()}
        self.removed = 0

    def apply(self, mask: np.ndarray, timepoint: int) -> np.ndarray:
        wanted = self.plan.get(int(timepoint))
        if not wanted:
            return mask
        mask, removed = drop_labels(mask, wanted)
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
    with tifffile.TiffFile(str(mask_path)) as mtf, tifffile.TiffFile(str(image_path)) as itf:
        reader = _StripWindowReader(mtf, itf)
        if not reader.ok:
            return set()
        out: set[int] = set()
        for lab, (centroid, area) in candidates.items():
            values = reader.label_values(lab, centroid, area)
            if values is None:
                return bead_like_labels(
                    mtf.asarray(),
                    itf.asarray(),
                    voxel_volume_um3,
                    min_intensity=min_intensity,
                    max_volume_um3=max_volume_um3,
                ) & set(candidates)
            if area * voxel_volume_um3 >= max_volume_um3:
                continue
            if values.size and float(np.percentile(values, percentile)) >= min_intensity:
                out.add(int(lab))
        return out


def label_percentiles(
    mask_path, image_path, labels: dict[int, tuple[tuple[float, ...], int]], percentile: float = 99.0
) -> dict[int, float | None]:
    """``{label: intensity percentile}`` over each label's own voxels; None if it cannot be measured."""
    import tifffile

    out: dict[int, float | None] = {}
    with tifffile.TiffFile(str(mask_path)) as mtf, tifffile.TiffFile(str(image_path)) as itf:
        reader = _StripWindowReader(mtf, itf)
        full = None
        for lab, (centroid, area) in labels.items():
            values = reader.label_values(lab, centroid, area) if reader.ok else None
            if values is None:
                if full is None:
                    full = (mtf.asarray(), itf.asarray())
                values = full[1][full[0] == lab]
            out[int(lab)] = float(np.percentile(values, percentile)) if values.size else None
    return out


def measure_bead_like_candidates(
    candidates_by_tp: dict[int, dict[int, tuple[tuple[float, ...], int]]],
    mask_path_for: Callable[[int], Any],
    image_path_for: Callable[[int], Any],
    voxel_volume_um3: float,
    *,
    min_intensity: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    workers: int = 4,
) -> dict[int, set[int]]:
    """Bead-like labels per frame, measured only where :func:`bead_candidate_labels` says it matters.

    Frames with no candidate are not read at all. Frames are independent and tifffile
    releases the GIL while decoding, so they are read side by side.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _one(tp: int):
        try:
            mp, ip = mask_path_for(tp), image_path_for(tp)
        except KeyError:
            return tp, None
        if mp is None or ip is None:
            return tp, None
        return tp, _bead_like_in_window(
            mp,
            ip,
            candidates_by_tp[tp],
            voxel_volume_um3,
            min_intensity=min_intensity,
            max_volume_um3=max_volume_um3,
        )

    out: dict[int, set[int]] = {}
    tps = sorted(tp for tp, c in candidates_by_tp.items() if c)
    with ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="bead-win") as pool:
        for tp, labels in pool.map(_one, tps):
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


def division_children(tracks: dict) -> dict[int, list[dict]]:
    """``{parent track id: [first detection of each child track]}`` for every recorded division."""
    by_id = {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in tracks.items() if v}
    out: dict[int, list[dict]] = {}
    for tid, dets in by_id.items():
        kids = sorted({int(k) for d in dets for k in (d.get("children_ids") or []) if k})
        firsts = [by_id[k][0] for k in kids if k in by_id]
        if len(firsts) >= 2:
            out[tid] = firsts
    return out


def plan_bead_split_divisions(
    tracks: dict,
    p99: dict[tuple[int, int], float | None],
    *,
    min_intensity: float,
    voxel_volume_um3: float,
    max_volume_um3: float = BEAD_MAX_UM3,
    dim_ratio: float = BEAD_SPLIT_DIM_RATIO,
) -> dict[int, set[int]]:
    """``{timepoint: {label}}`` of bead children to detach from the divisions they fake.

    ``p99`` maps ``(timepoint, label)`` of each child's first detection to its intensity
    percentile.
    """
    out: dict[int, set[int]] = {}
    for firsts in division_children(tracks).values():
        keyed = [((int(d["timepoint"]), int(d["label_id"])), d) for d in firsts]
        bright = [
            (k, d)
            for k, d in keyed
            if (p99.get(k) or 0) >= min_intensity and int(d.get("area") or 0) * voxel_volume_um3 < max_volume_um3
        ]
        if len(bright) != 1:
            continue
        (bk, _bd) = bright[0]
        others = [p99.get(k) for k, _d in keyed if k != bk]
        if others and all(v is not None and v <= dim_ratio * p99[bk] for v in others):
            out.setdefault(bk[0], set()).add(bk[1])
    return out


def detach_bead_children(tracks_dict: dict, plan: dict[int, set[int]]) -> int:
    """Remove the planned bead children from their parents' lineage. Returns how many.

    Leaves the parent linked to its other child only; the continuation merge then folds
    that single link, so the nucleus keeps its id instead of "dividing" into itself and a bead.
    """
    if not plan:
        return 0
    detached = 0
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
        detached += 1
        logger.info("T%d: detached bead %s from parent track %s -- not a division", first.timepoint, tid, parent)
    return detached
