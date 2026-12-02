"""Split a merged nucleus using the nuclei the tracker saw in the previous frame.

Segmentation sometimes fuses two nuclei that were tracked separately for a long time.
On the AICS61 H2B lattice series the user confirmed 14 such merges in napari; most last
1-2 frames and the tracker then records a *division* of the merged object, so one real
nucleus loses its identity and a division that never happened enters the lineage.

The evidence for the split is in the previous frame: the merged object covers two nuclei
that each have their own history. Those two objects seed a watershed inside the merged
object, so no image intensity is needed -- the merges that matter have no dark gap to
follow (the user's notes: "stacked like pancakes", "continuous without a dividing line").

What this deliberately does NOT split:
- A mitotic nucleus flickering between whole and pieces. Its "predecessors" are pieces
  that existed for a frame or two, not nuclei with a history (``min_history``).
- A single large nucleus that was never tracked as two objects (a G2 or polyploid
  nucleus). There is nothing to seed from, so it is reported, not guessed at.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .ooc_frames import LazyLabels
from .sparse_labels import copy_labels, widened_for

logger = logging.getLogger(__name__)

#: A volume jump this large, against the median of the track's previous detections,
#: is what a merge looks like from the lineage alone (measured: 14 of 15 such jumps
#: on the lattice series covered 2-3 nuclei of the previous frame).
SPLIT_STEP_RATIO = 1.6
#: ...and the merged object must also be this many times the frame median, so a
#: fragment doubling in size is not mistaken for two nuclei fusing.
SPLIT_FRAME_RATIO = 1.5
#: Frames each predecessor must have been tracked separately before the merge. This is
#: what separates two real nuclei from a mitotic nucleus's pieces.
SPLIT_MIN_HISTORY = 5
#: Fraction of a predecessor's own volume that must lie inside the merged object.
SPLIT_COVER_MIN = 0.3
#: While the object stays this many times its pre-merge baseline, keep splitting it,
#: seeded by the pieces made for the previous frame.
SPLIT_SUSTAIN_RATIO = 1.4
#: ...but never for more than this many frames. A nucleus that is simply large never
#: falls back under its own pre-merge baseline, so an uncapped carry-forward flagged
#: 149 of 200 timepoints on the lattice series. The merges confirmed in napari lasted
#: 1-2 frames; a fusion that outlives this cap is not something the previous frame can
#: still be trusted to divide.
SPLIT_MAX_SUSTAIN_FRAMES = 5
#: Predecessors further than this from the merged object's centroid are other cells.
SPLIT_MAX_DISTANCE_UM = 12.0
#: Voxels stripped off a seed before the watershed, so the seed sits inside its nucleus.
SPLIT_SEED_EROSION = 3
#: Every piece must be at least this fraction of the frame's median nucleus volume, or
#: the split is refused and the object is left merged. Measured over 13 splits on the
#: lattice series: the smallest piece of a real split landed at 0.78-1.60x the median,
#: while one bad split shaved a 211 um3 sliver (0.21x) off a 1514 um3 object.
SPLIT_MIN_PIECE_FRACTION = 0.4
#: A seed must reach this fraction of the frame's median nucleus volume, IN THE FRAME THE
#: SPLIT IS SEEDED FROM, before its piece is judged against the seed rather than against the
#: population. It sits between debris and the 0.5x bar a mask-recovered seed must clear: a
#: fusing nucleus is legitimately small in that frame (T277's partner measured 0.35x its
#: frame median while its own track median was 0.87x), but the sliver in the regression
#: fixture is seeded by an object at 0.05x, and only the seed separates those two -- their
#: PIECES are 0.29x and 0.20x of the median, too close to threshold on.
SPLIT_SEED_RELAX_FRACTION = 0.25
#: An event is refused unless the merged object reaches this multiple of the merged track's
#: OWN median volume over its whole life. A chronically large nucleus that dips for a frame
#: and returns to its usual size clears both ratios above -- the 3-frame baseline measured
#: the dip -- and no shape or intensity measure told that apart from a real fusion. Reviewer
#: verdicts on the AICS61 series: all three false splits sat at 0.87, 1.01 and 1.24x their
#: own median while every confirmed split sat at 1.57-2.68x, so any threshold in
#: (1.24, 1.57) separates them and this one sits in the middle.
#:
#: KNOWN LIMIT: a fusion that lasts for most of a track's life makes the merged volume the
#: track's own median, so it is refused. That is the persistent-merge case this planner has
#: never handled anyway -- it needs two separately tracked predecessors, and a pair merged
#: from the track's first frame has none -- and on the reviewed series it cost no confirmed
#: split. Set to 0 to disable the guard if a dataset is dominated by such merges.
SPLIT_MIN_OWN_MEDIAN_RATIO = 1.4
#: Times the watershed is re-flooded from ellipsoids fitted to the pieces it just made,
#: rather than to the previous frame's nuclei. See :func:`_refit_pieces`.
SPLIT_REFIT_ITERATIONS = 2


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0


def plan_merge_splits(
    tracks: dict,
    *,
    voxel_um: float,
    min_history: int = SPLIT_MIN_HISTORY,
    step_ratio: float = SPLIT_STEP_RATIO,
    frame_ratio: float = SPLIT_FRAME_RATIO,
    sustain_ratio: float = SPLIT_SUSTAIN_RATIO,
    max_sustain_frames: int = SPLIT_MAX_SUSTAIN_FRAMES,
    max_distance_um: float = SPLIT_MAX_DISTANCE_UM,
    own_median_ratio: float = SPLIT_MIN_OWN_MEDIAN_RATIO,
) -> dict[int, dict[int, list[int]]]:
    """Plan which labels to split, from a first tracking pass.

    Returns ``{timepoint: {merged label id: [predecessor label ids in the previous
    frame]}}``. The ids are ``label_id`` -- the labels in the masks the tracker read --
    because the correction re-reads those masks, where track ids do not exist.

    An empty predecessor list means "carry on splitting this object, seeded by the
    pieces made for the previous frame": a merge that lasts several frames has no
    separate predecessors left after the first frame.
    """
    entries_by_track: dict[int, list[dict]] = {
        int(tid): sorted(dets, key=lambda d: int(d["timepoint"])) for tid, dets in tracks.items() if dets
    }
    by_tp: dict[int, list[tuple[int, dict]]] = {}
    for tid, dets in entries_by_track.items():
        for d in dets:
            by_tp.setdefault(int(d["timepoint"]), []).append((tid, d))
    frame_median = {
        tp: _median([float(d.get("volume_um3") or 0.0) for _, d in rows if d.get("volume_um3")])
        for tp, rows in by_tp.items()
    }
    # TOTAL lifetime per track, not frames elapsed so far. The old measure counted only the
    # frames up to t-1, so it could not tell a one-frame over-segmentation blip from the
    # FIRST frame of a nucleus that goes on to live another hundred -- and it rejected the
    # second. Measured over a 200-frame lattice run: in 15 of 16 planned merges the true
    # partner covered 62-96% of the merged object, and five were rejected as "history 1",
    # one of them a 60-frame track covering 96%.
    track_length = {tid: len(dets) for tid, dets in entries_by_track.items()}
    # Each track's own median volume across its whole life. This is what says whether a
    # frame is anomalous FOR THIS NUCLEUS or merely its usual size, which the 3-frame
    # baseline cannot: the baseline is itself the thing that goes wrong.
    track_median = {
        tid: _median([float(d.get("volume_um3") or 0.0) for d in dets]) for tid, dets in entries_by_track.items()
    }

    plan: dict[int, dict[int, list[int]]] = {}
    for tid, dets in entries_by_track.items():
        volumes = [float(d.get("volume_um3") or 0.0) for d in dets]
        own_median = track_median[tid]
        resume_at = 0
        for i in range(1, len(dets)):
            if i < resume_at:
                continue  # inside the previous event's carry-forward window
            tp = int(dets[i]["timepoint"])
            baseline = _median(volumes[max(0, i - 3) : i])
            median_here = frame_median.get(tp, 0.0)
            if baseline <= 0 or median_here <= 0:
                continue
            if volumes[i] < step_ratio * baseline or volumes[i] < frame_ratio * median_here:
                continue
            # A dip and a rebound is not a fusion. The two ratios above compare this frame
            # with the three before it and with the frame's population -- both of which a
            # chronically large nucleus passes the moment it recovers from one bad frame,
            # because the baseline measured the bad frame. Reviewer verdicts on the AICS61
            # series: of 31 applied splits 13 were bad and 12 of those were ONE nucleus cut
            # in two, every one of them this shape (0.87, 1.01 and 1.24x its own lifetime
            # median, against 1.57-2.68x for every confirmed split).
            if own_median > 0 and volumes[i] < own_median_ratio * own_median:
                continue
            preds = _established_predecessors(
                dets[i],
                by_tp.get(tp - 1, []),
                track_length,
                track_median,
                min_history=min_history,
                frame_median=frame_median.get(tp - 1, median_here),
                voxel_um=voxel_um,
                max_distance_um=max_distance_um,
            )
            if len(preds) < 2:
                continue
            label = int(dets[i]["label_id"])
            plan[tp] = plan.get(tp, {})
            plan[tp][label] = preds
            # A merge that lasts is split again in each following frame, seeded by the
            # pieces from the frame before, until the object is back to its own size
            # or the cap runs out.
            last = i
            for j in range(i + 1, min(len(dets), i + 1 + max_sustain_frames)):
                if volumes[j] < sustain_ratio * baseline:
                    break
                plan.setdefault(int(dets[j]["timepoint"]), {}).setdefault(int(dets[j]["label_id"]), [])
                last = j
            # A track can merge MORE THAN ONCE. This used to `break` after the first event
            # ("one merge event per track is enough"), and on the AICS61 series T174 and T271
            # -- both genuine two-nucleus merges a reviewer confirmed -- were second merges on
            # tracks whose first event had already been planned, so neither was ever split.
            # Resume after this event's carry-forward window instead, so the sustained
            # frames are not re-triggered as fresh events; a later merge on the same track
            # then gets its own event.
            resume_at = last + 1
    return plan


def _established_predecessors(
    detection: dict,
    previous_rows: list[tuple[int, dict]],
    track_length: dict[int, int],
    track_median: dict[int, float],
    *,
    min_history: int,
    frame_median: float,
    voxel_um: float,
    max_distance_um: float,
) -> list[int]:
    """Label ids in the previous frame that are established nuclei, not transient pieces.

    "Established" means the candidate's track LIVES for ``min_history`` frames -- not that
    it has already run that long by the time the merge happens. Those are different tests,
    and the difference cost real splits: a nucleus entering the field and merging on its
    second frame has one frame of history and a hundred frames of life, and judging it on
    the former threw it away.

    The transient over-segmentation this guard exists to reject still fails it -- a blip
    lasting a frame or two has a short track however you count it. And a split needs TWO
    distinct labels at t-1 that each cover the merged object, so a nucleus that was a single
    label at t-1 can never be cut in half by this path, whatever its track length.

    Size is judged on the candidate's own median over its life, for the same reason: the
    frame before a merge is exactly where a fusing nucleus looks smallest.
    """
    centroid = np.asarray(detection.get("centroid") or (0.0, 0.0, 0.0), dtype=float)
    out: list[tuple[float, int]] = []
    for tid, prev in previous_rows:
        # Its TYPICAL size, not its size in this one frame. A nucleus fusing into its
        # neighbour loses mask to the merge as it goes, so t-1 is its smallest frame:
        # on the AICS61 series T277's partner -- a 42-frame track whose median is 762 um3
        # -- was down to 317 um3 (0.35x the frame median) at t-1 and was discarded here as
        # debris, although it covers 76% of itself inside the merged object. Judging the
        # median instead admitted it and changed no other event in the series.
        typical = track_median.get(int(tid), float(prev.get("volume_um3") or 0.0))
        if frame_median > 0 and typical < 0.5 * frame_median:
            continue  # a piece, not a nucleus
        if track_length.get(int(tid), 0) < min_history:
            continue
        distance = float(np.linalg.norm(np.asarray(prev.get("centroid") or (0, 0, 0), dtype=float) - centroid))
        if distance * voxel_um > max_distance_um:
            continue
        out.append((distance, int(prev["label_id"])))
    return [label for _, label in sorted(out)]


def _ellipsoid_elevation(object_box: np.ndarray, seeds: list) -> np.ndarray | None:
    """Watershed elevation from each seed's fitted ellipsoid, or None if it cannot be fitted.

    The distance transform floods the geometry of the MERGED blob rather than of the two
    nuclei, so where there is no intensity saddle to follow the ridge drifts into whichever
    lobe is fatter -- reported on this series as the cut "taking a large piece of the
    neighbor in slices". Nuclei are convex and roughly ellipsoidal, so fitting each seed's
    covariance and flooding on Mahalanobis distance puts the ridge where two ellipsoids
    would actually meet. Measured against the distance transform over the splits of one
    lattice run, mean piece solidity rose on every site it could be evaluated on, with the
    largest gains exactly on the sites flagged as cutting into the neighbour.

    Returns None when a seed cannot be fitted -- too few voxels, or a covariance that is
    singular because the seed is a voxel or two thick in one axis -- so the caller falls
    back to the distance transform instead of guessing at a shape.
    """
    coords = np.argwhere(object_box)
    if coords.size == 0 or len(seeds) < 2:
        return None
    ndim = int(object_box.ndim)
    points = coords.astype(np.float64)
    fields = []
    for _, inside in seeds:
        pts = np.argwhere(inside).astype(np.float64)
        if len(pts) < 2 * ndim + 2:
            return None
        cov = np.cov(pts.T)
        if cov.shape != (ndim, ndim) or not np.all(np.isfinite(cov)):
            return None
        # A seed thin in one axis gives a singular covariance; regularise rather than fail.
        cov = cov + np.eye(ndim) * max(1.0, float(pts.var(axis=0).mean()) * 1e-3)
        try:
            inverse = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            return None
        delta = points - pts.mean(axis=0)
        fields.append(np.einsum("ij,jk,ik->i", delta, inverse, delta))
    elevation = np.zeros(object_box.shape, dtype=np.float64)
    elevation[tuple(coords.T)] = np.min(np.vstack(fields), axis=0)
    return elevation


def _refit_pieces(object_box: np.ndarray, pieces: np.ndarray, count: int, *, iterations: int) -> np.ndarray:
    """Re-flood the watershed from ellipsoids fitted to the pieces themselves.

    The first flood is seeded by the PREVIOUS frame's nuclei, which only stand in for this
    frame's. Where they sit slightly off -- a nucleus that moved, or one that was itself
    partly merged -- the ridge runs flat through both lobes and shaves a sliver off one.
    That was the most common complaint in review of a 200-frame lattice run: 12 of 16
    approved splits were marked "correct decision, but the boundary takes a sliver of the
    neighbour" or "straight line cut ... nuclei are convex smooth ellipsoids". Fitting each
    ellipsoid to the piece just made and flooding again puts the ridge where two ellipsoids
    of the RIGHT size and orientation meet.

    The flood stays a watershed, and that is what keeps each piece one connected component:
    a plain Mahalanobis argmin over the same fields scored the same solidity but broke one
    reviewed piece into seven fragments. Measured on five reviewed splits, 2-5% of voxels
    move and solidity rises by up to 0.05 (0.745 -> 0.786 on the worst-rated cut).

    Returns ``pieces`` unchanged when a piece is too small to fit or its covariance is
    singular: the seeded result is already usable, so there is nothing to fall back to.
    """
    from skimage.segmentation import watershed

    coords = np.argwhere(object_box)
    if coords.size == 0 or iterations <= 0:
        return pieces
    ndim = int(object_box.ndim)
    points = coords.astype(np.float64)
    current = pieces[tuple(coords.T)]
    for _ in range(int(iterations)):
        fields: list[np.ndarray] = []
        markers = np.zeros(object_box.shape, dtype=np.int32)
        for index in range(1, count + 1):
            own = current == index
            pts = points[own]
            if len(pts) < 2 * ndim + 2:
                return pieces
            cov = np.cov(pts.T)
            if cov.shape != (ndim, ndim) or not np.all(np.isfinite(cov)):
                return pieces
            cov = cov + np.eye(ndim) * max(1.0, float(pts.var(axis=0).mean()) * 1e-3)
            try:
                inverse = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                return pieces
            delta = points - pts.mean(axis=0)
            distance = np.einsum("ij,jk,ik->i", delta, inverse, delta)
            fields.append(distance)
            # The marker is the piece's own compact core, so the next flood starts from a
            # convex seed rather than from whatever shape the previous cut left behind.
            core = coords[own & (distance <= np.percentile(distance[own], 40.0))]
            markers[tuple(core.T)] = index
        elevation = np.zeros(object_box.shape, dtype=np.float64)
        elevation[tuple(coords.T)] = np.min(np.vstack(fields), axis=0)
        flooded = watershed(elevation, markers, mask=object_box)[tuple(coords.T)]
        flooded = np.where(flooded == 0, current, flooded)
        if np.array_equal(flooded, current):
            break
        current = flooded
    out = np.zeros_like(pieces)
    out[tuple(coords.T)] = current
    return out


def _label_box(mask, label: int) -> tuple[slice, ...] | None:
    """``label``'s bounding box grown by one voxel (clipped at 0), or None when it is absent from ``mask``.

    An out-of-core frame (``LazyLabels``) reads the extent off its tables; a dense one scans for it.
    """
    if isinstance(mask, LazyLabels):
        if not mask.area(label):
            return None
        return tuple(slice(max(0, s.start - 1), s.stop + 1) for s in mask.find_objects()[label - 1])
    where = np.nonzero(mask == label)
    if where[0].size == 0:
        return None
    return tuple(slice(max(0, int(a.min()) - 1), int(a.max()) + 2) for a in where)


def split_label_by_seeds(
    mask: np.ndarray,
    label: int,
    previous_mask: np.ndarray,
    seed_labels: list[int],
    *,
    next_id: int,
    cover_min: float = SPLIT_COVER_MIN,
    erosion: int = SPLIT_SEED_EROSION,
    min_piece_voxels: int = 0,
    min_seed_voxels: int = 0,
    max_unassigned_fraction: float = 0.01,
    refit_iterations: int = SPLIT_REFIT_ITERATIONS,
    timepoint: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Split ``label`` into one piece per covering seed; return ``(mask, new ids)``.

    A seed counts when at least ``cover_min`` of its own volume in ``previous_mask``
    lies inside the merged object. With fewer than two such seeds the mask is returned
    untouched -- that is the case this must not guess at.

    The watershed runs on the distance transform of the merged object, so it needs no
    image: it divides the object at its narrowest point between the seeds.

    ``min_piece_voxels`` refuses a split that would shave a sliver off the object: every
    piece must reach it, or the object is left merged.

    ``min_seed_voxels`` enables recovery of a seed the PLAN could not name. The plan is
    built from tracks and applied to masks, and a nucleus that appears at t-1 and merges
    at t lives only a frame or two, so ``min_track_length`` drops it from the tracks
    entirely: the merge hides its own evidence. When fewer than two planned seeds cover,
    the previous mask is searched for objects at least this large that do. Zero disables
    the search, which is the old behaviour.

    ``max_unassigned_fraction`` is how much of the object may reach no piece before the
    split is refused. Anything under it is absorbed into the nearest piece rather than
    left carrying the original label, which would be a third object nobody asked for.
    """
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    if mask.shape != previous_mask.shape:
        raise ValueError(f"mask shape {mask.shape} != previous mask shape {previous_mask.shape}")

    box = _label_box(mask, int(label))
    if box is None:
        # The plan is keyed on PASS-1 label ids, but by the time it is applied the bead
        # filter, the rejoiner and earlier splits have all rewritten this frame's labels.
        # A planned label that no longer exists used to vanish here without a word.
        logger.info(
            "T%s: label %d: NOT split, that label is absent from this frame's mask "
            "(an earlier corrective pass removed or renumbered it)",
            timepoint if timepoint is not None else "?",
            int(label),
        )
        return mask, []
    object_box = mask[box] == int(label)
    previous_box = previous_mask[box]

    seeds: list[tuple[int, np.ndarray]] = []
    # Each seed's own size in the previous frame, kept in step with ``seeds``. The piece
    # floor is measured against THIS, not only against the population: see below.
    seed_voxels: list[int] = []
    coverage: list[str] = []

    def voxels_of(seed: int) -> int:
        if isinstance(previous_mask, LazyLabels):
            return previous_mask.area(seed)
        return int((previous_mask == seed).sum())

    for seed_label in seed_labels:
        own_total = voxels_of(int(seed_label))
        if own_total <= 0:
            coverage.append(f"{seed_label}: absent from the previous mask")
            continue
        inside = (previous_box == int(seed_label)) & object_box
        covered = int(inside.sum())
        if covered < cover_min * own_total:
            coverage.append(f"{seed_label}: {covered / own_total:.0%} inside, below the {cover_min:.0%} floor")
            continue
        coverage.append(f"{seed_label}: {covered / own_total:.0%} inside")
        seeds.append((int(seed_label), inside))
        seed_voxels.append(own_total)
    if len(seeds) < 2 and min_seed_voxels > 0:
        # The plan reads TRACKS; this reads MASKS. A nucleus that appears at t-1 and merges
        # at t lives one or two frames, so min_track_length drops it from tracking_data.json
        # and the planner can never name it -- the merge hides its own evidence. Measured on
        # a 200-frame lattice run, four planned merges lost their partner exactly this way,
        # each a nucleus-sized object covering 62-87% of the merged mask.
        #
        # Safe because it only ever ADDS a seed that is nucleus-sized and genuinely covering,
        # on an object the planner already flagged as anomalously large (1.5-2.2x the frame
        # median). Beads cannot reach here: they are removed from the mask by the bead filter,
        # which runs before this gate.
        planned = {seed for seed, _ in seeds}
        # `candidate` stays the numpy integer np.nonzero yields; `extra` is the plain int.
        # Rebinding ONE name to both types is what mypy caught: it keeps the first binding,
        # so `extra` remained a numpy int and the seeds.append tuple below stopped matching
        # list[tuple[int, np.ndarray]].
        for candidate in np.nonzero(np.bincount(previous_box[object_box].ravel()))[0]:
            extra = int(candidate)
            if extra == 0 or extra in planned:
                continue
            own_total = voxels_of(extra)
            if own_total < min_seed_voxels:
                continue  # a fragment or a speck, not a nucleus
            inside = (previous_box == extra) & object_box
            covered = int(inside.sum())
            if covered < cover_min * own_total:
                continue
            seeds.append((extra, inside))
            seed_voxels.append(own_total)
            coverage.append(f"{extra}: {covered / own_total:.0%} inside, recovered from the mask")
        if len(seeds) >= 2:
            logger.info(
                "T%s: label %d: recovered %d seed(s) from the previous mask that the plan could not name",
                timepoint if timepoint is not None else "?",
                int(label),
                len(seeds) - len(planned),
            )
    if len(seeds) < 2:
        # By far the most common way a planned split disappeared, and it said nothing.
        # "absent from the previous mask" is the tell that an earlier gate rewrote the
        # label space the plan was keyed on.
        logger.info(
            "T%s: label %d: NOT split, only %d of %d planned seed(s) cover it (2 needed) -- %s",
            timepoint if timepoint is not None else "?",
            int(label),
            len(seeds),
            len(seed_labels),
            "; ".join(coverage) or "no seeds were planned",
        )
        return mask, []

    markers = np.zeros(object_box.shape, dtype=np.int32)
    for index, (_, inside) in enumerate(seeds, start=1):
        shrunk = np.asarray(ndi.binary_erosion(inside, iterations=erosion), dtype=bool) if erosion > 0 else inside
        markers[shrunk if shrunk.any() else inside] = index

    elevation = _ellipsoid_elevation(object_box, seeds)
    if elevation is None:
        elevation = -np.asarray(ndi.distance_transform_edt(object_box), dtype=float)
    pieces = watershed(elevation, markers, mask=object_box)
    # Held past the block below: the refit must not quietly push a piece back under it.
    floors: list[int] = []
    if min_piece_voxels > 0:
        sizes = [int((pieces == index).sum()) for index, _ in enumerate(seeds, start=1)]
        # A piece is measured against its OWN seed, but only when that seed is itself big
        # enough to be worth believing in this frame. A nucleus loses mask to the merge as
        # it fuses, so it is smallest in the very frame that seeds the split: T277's partner
        # -- a 42-frame track whose median is 762 um3 -- was down to 317 um3 and produced a
        # 254 um3 piece, refused by a population floor of 359 um3 although that piece is 80%
        # of the seed it came from. Over the 19 splits that shipped, the smallest piece runs
        # 0.50-1.58x the frame median but 0.57-1.07x its own seed.
        #
        # The seed gate is what keeps this from licensing slivers, and it has to be the
        # seed's size IN THIS FRAME: the planner vets a candidate's track MEDIAN, which says
        # nothing about the one frame the split is seeded from. Piece size cannot separate
        # the two cases -- the regression fixture's sliver is 0.20x the median and T277's
        # good piece 0.29x -- but the seeds differ by 7x: 0.05x against 0.35x. Hence a
        # threshold between "debris" and the 0.5x bar a mask-recovered seed must clear.
        median_voxels = min_piece_voxels / SPLIT_MIN_PIECE_FRACTION
        floors = [
            min(min_piece_voxels, int(round(SPLIT_MIN_PIECE_FRACTION * own)))
            if own >= SPLIT_SEED_RELAX_FRACTION * median_voxels
            else min_piece_voxels
            for own in seed_voxels
        ]
        short = [(i, size, floor) for i, (size, floor) in enumerate(zip(sizes, floors, strict=True)) if size < floor]
        if short:
            index, size, floor = min(short, key=lambda row: row[1] - row[2])
            logger.info(
                "T%s: label %d: refusing the split, piece %d of %d is %d voxels, below its %d-voxel floor "
                "(seed %d held %d voxels; population floor %d)",
                timepoint if timepoint is not None else "?",
                int(label),
                index + 1,
                len(sizes),
                size,
                floor,
                seeds[index][0],
                seed_voxels[index],
                min_piece_voxels,
            )
            return mask, []
    # Only now, on a split already accepted. The floor above has to rule on the SEEDED
    # geometry, because that is what reflects the quality of the seeds: the refit balances
    # the two pieces, and run before the floor it turned the regression fixture's 8-voxel
    # sliver seed into two pieces that both cleared it. Rebalancing a bad seed pair into a
    # plausible-looking cut is exactly the false split this floor exists to refuse, so the
    # refit improves boundaries and never rescues a split.
    seeded = pieces
    pieces = _refit_pieces(object_box, pieces, len(seeds), iterations=refit_iterations)
    if floors and pieces is not seeded:
        # ...and it must not cost one either. The refit moves 2-5% of an object's voxels,
        # so a piece sitting just above its floor can dip under it, and the split would then
        # ship a piece the floor had already rejected -- silently, because the floor ran
        # before the refit. Keep the seeded geometry in that case: the split is sound, only
        # the cosmetic improvement is declined. Raised by the CodeRabbit CLI pass.
        refit_sizes = [int((pieces == index).sum()) for index, _ in enumerate(seeds, start=1)]
        if any(size < floor for size, floor in zip(refit_sizes, floors, strict=True)):
            logger.info(
                "T%s: label %d: keeping the seeded cut, the refit would leave a piece below its floor (%s vs %s)",
                timepoint if timepoint is not None else "?",
                int(label),
                refit_sizes,
                floors,
            )
            pieces = seeded
    # Every voxel of the object has to land in a piece. Watershed leaves a voxel at 0
    # when its connected component holds no marker, and the loop below only writes
    # ``pieces == index`` -- so those voxels would keep the ORIGINAL label and the
    # "split" would emit two new ids PLUS a leftover carrying the old one: a third
    # object nobody asked for, and a spurious short track downstream. Refuse instead,
    # exactly as the piece floor above does.
    #
    # Refusing on ANY leftover was too blunt. Measured on a 200-frame lattice run it threw
    # away two correct splits over specks: a 1,172,008-voxel object left 48 voxels
    # unassigned (0.004%, two detached flecks of 40 and 8) and another left 8. So a
    # remainder under ``max_unassigned_fraction`` is absorbed into the nearest piece, which
    # orphans nothing, and only a real island still refuses -- the island in the regression
    # test is 33% of its object, four orders of magnitude above these.
    unassigned = object_box & (pieces == 0)
    n_unassigned = int(unassigned.sum())
    if n_unassigned:
        object_voxels = int(object_box.sum())
        if n_unassigned > max_unassigned_fraction * object_voxels:
            logger.info(
                "T%s: label %d: refusing the split, %d of %d object voxels (%.2f%%) reach no piece",
                timepoint if timepoint is not None else "?",
                int(label),
                n_unassigned,
                object_voxels,
                100.0 * n_unassigned / object_voxels,
            )
            return mask, []
        nearest = ndi.distance_transform_edt(pieces == 0, return_distances=False, return_indices=True)
        pieces[unassigned] = pieces[tuple(axis[unassigned] for axis in nearest)]

    # The new ids may not fit the mask's dtype (a uint16 frame whose ids reach 65,535): widen it first.
    if isinstance(mask, LazyLabels):
        out: Any = mask.copy()
        out.widen(int(next_id) + len(seeds) - 1)
        out_box = out[box]  # a copy, written back below
    else:
        out = widened_for(copy_labels(mask), int(next_id) + len(seeds) - 1)
        out_box = out[box]  # a view: writing through it updates ``out``
    new_ids: list[int] = []
    for index, _ in enumerate(seeds, start=1):
        piece = pieces == index
        if not piece.any():
            continue
        new_id = int(next_id + len(new_ids))
        out_box[piece] = new_id
        new_ids.append(new_id)
    if isinstance(out, LazyLabels):
        out.write_box(box, out_box)
    if len(new_ids) == 2:
        roughness = _interface_roughness(pieces == 1, pieces == 2)
        if roughness is not None:
            logger.info(
                "T%s: label %d cut surface planarity %.2f voxels RMS",
                timepoint if timepoint is not None else "?",
                int(label),
                roughness,
            )
    return out, new_ids


def _interface_roughness(first: np.ndarray, second: np.ndarray) -> float | None:
    """RMS deviation of the cut surface from the best-fit plane, in voxels.

    The interface is made by the algorithm, so unlike the nucleus boundary it carries no
    biology: a mitotic nucleus is legitimately rough, but the surface BETWEEN two pieces
    should be smooth and near-planar where two ellipsoids meet.

    The range does NOT transfer between runs, so do not tune a threshold to either set of
    numbers below. A full 200-frame lattice run's nine splits scored 0.85 to 4.88 voxels
    RMS (median 1.95), T155 the outlier at 4.88 against 2.60 for the next worst -- only
    1.9x clear. An earlier re-split of a DIFFERENT set of nine boundaries scored 0.12-0.91
    over the same metric, i.e. its whole spread sat below this run's median.

    Nor does it rank quality: on that earlier set the sites a reviewer marked "maybe ok"
    had FLATTER interfaces (0.53 mean) than the ones they approved (0.61). A flat cut is
    not the same as a correct one, so this points a reviewer at an extreme case and is
    never a refusal criterion.
    """
    from scipy import ndimage as ndi

    face = first & ndi.binary_dilation(second, structure=ndi.generate_binary_structure(first.ndim, 1))
    points = np.argwhere(face).astype(np.float64)
    if len(points) < first.ndim + 2:
        return None
    centred = points - points.mean(axis=0)
    try:
        normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    except np.linalg.LinAlgError:
        return None
    return float(np.sqrt(((centred @ normal) ** 2).mean()))


class MergeSplitter:
    """Applies a :func:`plan_merge_splits` plan frame by frame, carrying pieces forward.

    The tracking orchestrator hands each loaded mask to :meth:`apply` in time order, the
    same place fragment correction merges its pieces, so nothing extra is read or written.
    """

    def __init__(
        self,
        plan: dict[int, dict[int, list[int]]],
        *,
        cover_min: float = SPLIT_COVER_MIN,
        min_piece_voxels: int = 0,
        min_seed_voxels: int = 0,
    ) -> None:
        self.plan = {int(tp): {int(k): [int(x) for x in v] for k, v in labels.items()} for tp, labels in plan.items()}
        self.cover_min = cover_min
        self.min_piece_voxels = int(min_piece_voxels)
        self.min_seed_voxels = int(min_seed_voxels)
        self.splits = 0
        self.skipped = 0
        self._previous_mask: np.ndarray | None = None
        self._pieces_made: list[int] = []

    def apply(self, mask: np.ndarray, timepoint: int) -> np.ndarray:
        """Return ``mask`` with this timepoint's planned merges split."""
        wanted = self.plan.get(int(timepoint))
        made: list[int] = []
        if wanted and self._previous_mask is not None and self._previous_mask.shape == mask.shape:
            next_id = int(mask.max()) + 1
            for label, preds in sorted(wanted.items()):
                seeds = preds or self._pieces_made  # empty plan entry = seed from our own pieces
                if len(seeds) < 2:
                    self.skipped += 1
                    logger.info(
                        "T%d: label %d: NOT split, %s",
                        timepoint,
                        int(label),
                        f"the previous frame left only {len(seeds)} piece(s) to carry forward (2 needed)"
                        if not preds
                        else f"the plan named only {len(preds)} predecessor(s) (2 needed)",
                    )
                    continue
                mask, new_ids = split_label_by_seeds(
                    mask,
                    label,
                    self._previous_mask,
                    seeds,
                    next_id=next_id,
                    cover_min=self.cover_min,
                    min_piece_voxels=self.min_piece_voxels,
                    min_seed_voxels=self.min_seed_voxels,
                    timepoint=int(timepoint),
                )
                if new_ids:
                    self.splits += 1
                    made.extend(new_ids)
                    next_id = max(new_ids) + 1
                    logger.info("T%d: split merged label %d into %s using %s", timepoint, label, new_ids, seeds)
                else:
                    self.skipped += 1
        elif wanted:
            self.skipped += len(wanted)
            logger.info(
                "T%d: %d planned split(s) skipped, no usable previous mask (%s)",
                timepoint,
                len(wanted),
                "first frame of the series"
                if self._previous_mask is None
                else f"shape changed {self._previous_mask.shape} -> {mask.shape}",
            )
        self._previous_mask = mask
        self._pieces_made = made
        return mask

    def summary(self) -> dict[str, Any]:
        return {"planned_timepoints": len(self.plan), "labels_split": self.splits, "skipped": self.skipped}
