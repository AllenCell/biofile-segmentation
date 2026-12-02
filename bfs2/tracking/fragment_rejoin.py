"""Rejoin the pieces a prophase nucleus shatters into, before tracking sees them.

A nucleus entering prophase is sometimes segmented as one large object plus one or
more small pieces. The pieces become 1-frame tracks, the ``min_track_length`` gate
deletes them (``track_postprocessing``), and the parent silently loses that volume --
on the AICS61 lattice series the user annotated two such cases:

    T155: 1051 um3 + a 144 um3 piece, where the nucleus was 2129 um3 the frame before
    T171:  677 um3 + a 147 um3 piece, where the nucleus was 1434 um3 the frame before

This is the mirror of :mod:`bfs2.tracking.merge_split`: there one object covers two
nuclei, here several objects cover one. The evidence is the same -- what the tracker
followed in the previous frame -- so the same two-pass hook applies the fix in memory.

What it must NOT merge:
- A real division. Two daughters roughly CONSERVE the parent's volume and both go on
  living; a shatter loses volume (1195 of 2129, 824 of 1434) and the piece dies at once.
  ``max_union_fraction`` encodes that: pieces summing to about the parent are left alone.
- Pieces covering different nuclei: each piece must sit inside ONE established
  predecessor, or nothing is merged.
"""

from __future__ import annotations

import logging
import math
from typing import Any, cast

import numpy as np

from .ooc_frames import LazyLabels, copy_of, find_objects_of, first_voxel_of, merge_label_in_box

logger = logging.getLogger(__name__)

#: A piece must be smaller than this fraction of the frame's median nucleus volume.
#: Above it the object is a nucleus in its own right, not a shard.
REJOIN_MAX_PIECE_FRACTION = 0.5
#: The pieces plus the survivor must stay below this fraction of what the predecessor
#: measured last frame. Two daughters of a real division conserve the parent's volume
#: and land near 1.0; the annotated shatters sat at 0.56 and 0.57.
REJOIN_MAX_UNION_FRACTION = 0.85
#: Fraction of a piece's own volume that must lie inside the predecessor's footprint.
REJOIN_COVER_MIN = 0.5
#: Frames the predecessor must have been tracked for, so a flickering piece cannot
#: act as the anchor that swallows its neighbours.
REJOIN_MIN_HISTORY = 5
#: Voxels of a shard's immediate neighbourhood searched for the object it broke off.
#: A shard belongs to whatever it is ATTACHED to: measured on the lattice series, a
#: genuine shard touched its survivor over 5631 voxels against 1499 for the next object.
REJOIN_CONTACT_DILATION = 2
#: How much more of the shard's neighbourhood the survivor must hold than the next piece
#: OF THE SAME NUCLEUS before the shard counts as ATTACHED to it. Being merely the
#: largest is not enough: measured on the lattice series, the genuine shards led by
#: 2.01x (617/307), 3.76x (5631/1499) or touched nothing else at all.
#:
#: Only the anchor's own pieces get to vote. T286 is why: the shard there touched three
#: objects almost equally (2948 / 2805 / 2189), which reads as a hopeless three-way tie
#: -- but two of those are not lobes of the shattered nucleus at all. One is an unrelated
#: neighbour (0% inside the anchor) and the other is a neighbouring interphase nucleus
#: that segmentation merged into its own label (7% inside). Against the one real rival
#: there is no tie: the survivor holds the shard's whole anchor-side neighbourhood.
REJOIN_CONTACT_MARGIN = 1.5
#: A speck absorbed into the nucleus it sits on must be no larger than this fraction of the
#: frame's median nucleus volume. Anaphase daughters on this series measured 326-548 um3,
#: i.e. 0.36-0.60x the median, so this ceiling excludes them BY CONSTRUCTION rather than by
#: luck -- deleting a mitotic daughter teaches the segmentation model to erase them, which
#: is far worse than leaving a speck in. The reviewer's T168 shard is 110 um3 = 0.12x.
REJOIN_SPECK_MAX_FRACTION = 0.25
#: ...and this much of the speck's own volume must lie inside ONE previous-frame nucleus.
#: T168's shard is 98% inside; an object genuinely entering the field is not.
REJOIN_SPECK_COVER_MIN = 0.9
#: ...and it must hold this many times more of the speck's neighbourhood than anything else,
#: so a speck sitting between two nuclei is left alone. T168: 14600 voxels against 4.
REJOIN_SPECK_CONTACT_MARGIN = 5.0
#: ...and the nucleus must actually have LOST at least this fraction of the speck's volume
#: since the previous frame. Every geometric gate above is satisfied by a fiducial bead
#: resting on a nucleus: it is small, it lies inside that nucleus's footprint, and it touches
#: nothing else. A reviewer found 8 such beads absorbed on the AICS61 series, and no shape
#: test can separate them -- the difference is provenance, not geometry. A prophase shard is
#: material the nucleus just shed, so the nucleus shrinks by roughly what the shard carries;
#: a bead adds volume that was never part of it. Measured on the reviewed cases, the host
#: lost 1.45x and 4.15x the speck's volume for the two genuine shards, against -0.05x to
#: +0.09x for five of the seven beads. The other two beads sat on a nucleus that happened to
#: shrink by about the bead's volume in that frame, so this gate does not catch them; it
#: fails toward absorbing a bead, which is today's behaviour, never toward eating a daughter.
#:
#: The test is on the REUNITED object: ``anchor_then - (winner_now + size)``, i.e. putting
#: the speck back must still leave the nucleus smaller than it was. Measuring
#: ``anchor_then - winner_now`` instead is a trap -- that difference is just the speck's own
#: size whenever the nucleus held steady, so it clears any threshold below 1.0 and the gate
#: would pass every bead it was built to stop.
REJOIN_SPECK_HOST_SHRINK_MIN = 0.5


def plan_fragment_rejoins(
    tracks: dict,
    *,
    max_piece_fraction: float = REJOIN_MAX_PIECE_FRACTION,
    max_union_fraction: float = REJOIN_MAX_UNION_FRACTION,
    min_history: int = REJOIN_MIN_HISTORY,
) -> dict[int, set[int]]:
    """Plan which timepoints to inspect, from a first tracking pass.

    Returns ``{timepoint: {segmentation label ids of the shattered nuclei's survivors}}``.
    The pieces themselves are NOT listed: their tracks were deleted by the length gate,
    so the plan can only name the object that survived. The applier finds the pieces in
    the mask, where they still exist.
    """
    entries = {int(tid): sorted(dets, key=lambda d: int(d["timepoint"])) for tid, dets in tracks.items() if dets}
    by_tp: dict[int, list[float]] = {}
    for dets in entries.values():
        for d in dets:
            volume = float(d.get("volume_um3") or 0.0)
            if volume > 0:
                by_tp.setdefault(int(d["timepoint"]), []).append(volume)
    frame_median = {tp: float(np.median(v)) for tp, v in by_tp.items() if v}

    plan: dict[int, set[int]] = {}
    for dets in entries.values():
        for i in range(1, len(dets)):
            tp = int(dets[i]["timepoint"])
            before = float(dets[i - 1].get("volume_um3") or 0.0)
            now = float(dets[i].get("volume_um3") or 0.0)
            median_here = frame_median.get(tp, 0.0)
            if before <= 0 or now <= 0 or median_here <= 0 or i < min_history:
                continue
            if int(dets[i - 1]["timepoint"]) != tp - 1:
                continue  # a gap, not a shatter
            # Lost a real share of itself in one frame, and what is left is still a
            # plausible nucleus rather than debris.
            if now >= max_union_fraction * before or now < max_piece_fraction * median_here:
                continue
            plan.setdefault(tp, set()).add(int(dets[i]["label_id"]))
    return plan


def rejoin_fragments(
    mask: np.ndarray,
    previous_mask: np.ndarray,
    survivor_labels: set[int],
    *,
    previous_volume_um3: dict[int, float],
    voxel_volume_um3: float,
    median_volume_um3: float,
    max_piece_fraction: float = REJOIN_MAX_PIECE_FRACTION,
    max_union_fraction: float = REJOIN_MAX_UNION_FRACTION,
    cover_min: float = REJOIN_COVER_MIN,
    contact_dilation: int = REJOIN_CONTACT_DILATION,
    contact_margin: float = REJOIN_CONTACT_MARGIN,
    timepoint: int | None = None,
    boxes: list | None = None,
    previous_boxes: list | None = None,
) -> tuple[np.ndarray, int, int]:
    """Merge each survivor's shards back into it. Returns ``(mask, merged, skipped)``.

    A shard qualifies when it is small (``max_piece_fraction`` of the frame median),
    lies inside the same previous-frame nucleus as the survivor (``cover_min`` of the
    shard's own volume), touches that survivor more than any other object, and the union
    stays below ``max_union_fraction`` of what that nucleus measured in the previous
    frame -- so a real division is never collapsed.

    The contact test is what settles a shard sitting where several nuclei now meet: it
    belongs to the one it is attached to, not merely to the largest.

    ``boxes``/``previous_boxes``: ``ndi.find_objects`` of ``mask``/``previous_mask`` when the
    caller has them already (0.7 s each on a lattice frame).
    """
    from scipy import ndimage as ndi

    if mask.shape != previous_mask.shape:
        raise ValueError(f"mask shape {mask.shape} != previous mask shape {previous_mask.shape}")
    if not survivor_labels:
        return mask, 0, 0
    if not np.isfinite(median_volume_um3):
        # Same hole as in absorb_specks: NaN passes every comparison, so the piece ceiling
        # below would stop rejecting and a full-sized nucleus could be merged in as a shard.
        logger.info(
            "T%s: %d planned rejoin(s) skipped, the frame median (%s) is not a finite number",
            timepoint if timepoint is not None else "?",
            len(survivor_labels),
            median_volume_um3,
        )
        return mask, 0, len(survivor_labels)

    piece_ceiling = max_piece_fraction * median_volume_um3
    out = mask
    merged = skipped = 0

    # Every test below concerns one nucleus and its immediate neighbours, but the obvious
    # spelling compares whole volumes: on a 690 M-voxel lattice frame `out == label` costs
    # ~0.3 s and the dilation ~2.9 s, while the anchor's bounding box is 0.17% of the array.
    # One index pass per mask gives every label's extent, and the rest works on crops.
    #
    # Sizes come from each label's box, NOT from np.bincount: bincount over the whole array
    # measured 2.64 s per lattice frame -- four times find_objects -- and it is paid on every
    # planned frame, of which only 6 of 142 merged anything in the validation run. A label
    # lies entirely inside its own box, so counting there is exact and costs the box.
    cur_boxes = find_objects_of(out) if boxes is None else boxes
    prev_boxes = find_objects_of(previous_mask) if previous_boxes is None else previous_boxes
    pad = int(contact_dilation) + 1

    def _box_of(boxes: list, label: int):
        return boxes[label - 1] if 0 < label <= len(boxes) else None

    def _voxels(label: int) -> int:
        # Recomputed, never cached: absorbing a shard grows the survivor beyond the extent
        # find_objects recorded, so a cached count would undercount a later survivor.
        box = _box_of(cur_boxes, label)
        return 0 if box is None else int((out[box] == label).sum())

    def _refused(survivor: int, reason: str) -> None:
        """Say why a planned rejoin did not happen.

        The merge splitter learned this the hard way and this gate never did: on a 200-frame
        lattice run 316 of 322 planned rejoins vanished leaving nothing but a final tally, so
        a reviewer asking "why was that shard not joined?" had no way to find out, and neither
        had anyone else. Every refusal below names its guard and the numbers that failed it.
        """
        logger.info(
            "T%s: label %d: NOT rejoined, %s",
            timepoint if timepoint is not None else "?",
            survivor,
            reason,
        )

    # In the order the survivors lie in the frame, not by label: two survivors of one nucleus
    # compete for its shards, and the first to take them wins.
    survivors = [int(s) for s in survivor_labels if _box_of(cur_boxes, int(s)) is not None]
    for survivor in sorted(survivors, key=lambda s: first_voxel_of(out, cur_boxes[s - 1], s)):
        survivor_box = _box_of(cur_boxes, survivor)
        survivor_volume = _voxels(survivor) * voxel_volume_um3
        if survivor_box is None or survivor_volume <= 0:
            continue
        # Which nucleus did the survivor come from? Its voxels lie inside its own box.
        under = previous_mask[survivor_box][out[survivor_box] == survivor]
        under = under[under > 0]
        if under.size == 0:
            skipped += 1
            _refused(survivor, "its voxels lie over no labelled nucleus in the previous frame")
            continue
        labels, under_counts = np.unique(under, return_counts=True)
        if int((under_counts == under_counts.max()).sum()) > 1:
            skipped += 1
            _refused(survivor, "it lies equally over two nuclei of the previous frame")
            continue
        anchor = int(labels[int(np.argmax(under_counts))])
        anchor_before = float(previous_volume_um3.get(anchor, 0.0))
        anchor_box = _box_of(prev_boxes, anchor)
        if anchor_before <= 0 or anchor_box is None:
            skipped += 1
            _refused(
                survivor,
                f"the nucleus it came from (label {anchor}) has no recorded volume in the previous frame",
            )
            continue

        # Candidates sit inside the anchor's footprint, so the anchor's box bounds them.
        anchor_local = previous_mask[anchor_box] == anchor
        shards: list[tuple[int, float]] = []
        # Why each candidate was turned down. "No shard qualified" is an aggregate of four
        # separate rejections below, and reporting it as one number hid which guard was doing
        # the work across 316 refusals.
        rejected: list[str] = []
        for candidate in (int(x) for x in np.unique(out[anchor_box][anchor_local]) if x and int(x) != survivor):
            volume = _voxels(candidate) * voxel_volume_um3
            candidate_box = _box_of(cur_boxes, candidate)
            if candidate_box is None or volume <= 0 or volume > piece_ceiling:
                if candidate_box is not None and volume > piece_ceiling:
                    rejected.append(f"{candidate}: {volume:.0f} um3 is above the {piece_ceiling:.0f} um3 piece ceiling")
                continue
            inside = (
                int(((out[candidate_box] == candidate) & (previous_mask[candidate_box] == anchor)).sum())
                * voxel_volume_um3
            )
            if inside < cover_min * volume:
                rejected.append(
                    f"{candidate}: {inside / volume:.0%} of itself lies in that nucleus, below the {cover_min:.0%} floor"
                )
                continue
            # The shard must be attached to THIS survivor more than to anything else,
            # and by a clear margin -- a near-tie is not evidence of attachment. Only the
            # nucleus's OWN pieces compete: a neighbour that lies mostly outside the
            # anchor is a different nucleus that happens to abut, and letting it vote
            # blocks a merge it has no stake in.
            #
            # Padding by contact_dilation + 1 keeps the whole neighbourhood inside the crop,
            # so the contact counts match the whole-volume computation exactly.
            grown = tuple(
                slice(max(0, s.start - pad), min(dim, s.stop + pad))
                for s, dim in zip(candidate_box, out.shape, strict=True)
            )
            local = out[grown]
            candidate_local = local == candidate
            neighbourhood = ndi.binary_dilation(candidate_local, iterations=contact_dilation)
            touching = np.unique(local[neighbourhood & ~candidate_local])
            contact = {}
            for other in (int(x) for x in touching if x):
                if other != survivor:
                    other_box = _box_of(cur_boxes, other)
                    if other_box is None:
                        continue
                    inside_other = int(((out[other_box] == other) & (previous_mask[other_box] == anchor)).sum())
                    if inside_other < cover_min * _voxels(other):
                        continue
                contact[other] = int(((local == other) & neighbourhood).sum())
            if contact:
                winner = max(contact, key=lambda label: contact[label])
                if winner != survivor:
                    rejected.append(f"{candidate}: touches label {winner} more than this one")
                    continue
                runner_up = sorted(contact.values(), reverse=True)[1] if len(contact) > 1 else 0
                if runner_up and contact[survivor] < contact_margin * runner_up:
                    rejected.append(
                        f"{candidate}: contact {contact[survivor]} vs {runner_up} for the next object, "
                        f"short of the {contact_margin:g}x margin"
                    )
                    continue
            shards.append((candidate, volume))
        if not shards:
            skipped += 1
            _refused(
                survivor,
                "no candidate shard qualified -- "
                + ("; ".join(rejected) if rejected else "the nucleus holds no other object"),
            )
            continue

        union = survivor_volume + sum(v for _, v in shards)
        if union > max_union_fraction * anchor_before:
            # Volume is conserved: this is a division, not a shatter.
            skipped += 1
            _refused(
                survivor,
                f"volume is conserved -- {survivor_volume:.0f} um3 plus {len(shards)} shard(s) makes {union:.0f} um3, "
                f"above {max_union_fraction:.0%} of the {anchor_before:.0f} um3 the nucleus measured before: "
                f"a division, not a shatter",
            )
            continue
        out = copy_of(out) if out is mask else out
        for shard, _ in shards:
            merge_label_in_box(out, _box_of(cur_boxes, shard), shard, survivor)
        # The survivor now reaches past the extent find_objects gave it and the shards are
        # gone, so a later survivor in this same call must not measure against stale boxes.
        cur_boxes = find_objects_of(out)
        merged += len(shards)
        # Name the frame. This logged a literal "T?" because the timepoint was never passed
        # in, which made every rejoin line unattributable: profiling the apply pass could
        # not tell a rejoin frame from any other, and the 142 planned frames were invisible.
        logger.info(
            "T%s: rejoined %d shard(s) into label %d (%.0f -> %.0f um3, nucleus was %.0f um3)",
            timepoint if timepoint is not None else "?",
            len(shards),
            survivor,
            survivor_volume,
            union,
            anchor_before,
        )
    return out, merged, skipped


def absorb_specks(
    mask: np.ndarray,
    previous_mask: np.ndarray,
    *,
    voxel_volume_um3: float,
    median_volume_um3: float,
    max_fraction: float = REJOIN_SPECK_MAX_FRACTION,
    cover_min: float = REJOIN_SPECK_COVER_MIN,
    contact_margin: float = REJOIN_SPECK_CONTACT_MARGIN,
    contact_dilation: int = REJOIN_CONTACT_DILATION,
    timepoint: int | None = None,
    boxes: list | None = None,
) -> tuple[np.ndarray, int]:
    """Absorb an object too small to be a nucleus that sits inside one nucleus's footprint.

    :func:`rejoin_fragments` is built around a single shape -- a nucleus LOST volume, find
    the pieces it lost -- and cannot express the opposite one. A reviewer flagged T167/T168
    on the AICS61 series: track 122 kept its volume (857 -> 814 um3) while a 110 um3 speck
    appeared beside it, 98% inside that nucleus's own previous-frame footprint and touching
    it over 14,600 voxels against 4 for anything else. The planner never names a survivor
    that did not shrink, and the union test reads the pair at 101% of the anchor and calls
    it a division, so no existing path could reach it.

    Deliberately narrow, because absorbing small objects is exactly how such a gate starts
    eating mitotic daughters. Four conditions, and the speck must meet all of them: under
    ``max_fraction`` of the median (daughters sit above it), at least ``cover_min`` of itself
    inside ONE previous-frame nucleus, a single neighbour holding ``contact_margin`` times
    more of its neighbourhood than the next, and that neighbour being nucleus-sized itself.

    Runs on every frame, not only planned ones, because the speck has no track for a planner
    to see -- it lives one frame and ``min_track_length`` deletes it. ``boxes``:
    ``ndi.find_objects(mask)`` when the caller has it already (it is not modified).
    """
    from scipy import ndimage as ndi

    if not (np.isfinite(median_volume_um3) and np.isfinite(voxel_volume_um3)):
        # NaN slips past the `<= 0` test below, because every comparison against it is False.
        # The size ceiling would then reject nothing -- and that ceiling is the single guard
        # keeping anaphase daughters out of this pass. The same shape of bug reached the split
        # planner through a blank CSV cell that pandas reads back as NaN.
        logger.warning(
            "T%s: not absorbing specks, the frame median (%s) or voxel volume (%s) is not a finite number",
            timepoint if timepoint is not None else "?",
            median_volume_um3,
            voxel_volume_um3,
        )
        return mask, 0
    if median_volume_um3 <= 0 or voxel_volume_um3 <= 0 or mask.shape != previous_mask.shape:
        return mask, 0
    # scipy reads `iterations < 1` as "repeat until the result stops changing", so a zero
    # dilation would not disable the contact test -- it would grow the neighbourhood until
    # it converged and measure contact against half the frame, then absorb on that. Zero
    # means no neighbourhood, so nothing can be shown to be attached and nothing is taken.
    if int(contact_dilation) < 0:
        raise ValueError(f"contact_dilation must be >= 0, got {contact_dilation}")
    if int(contact_dilation) == 0:
        return mask, 0
    ceiling_voxels = max_fraction * median_volume_um3 / voxel_volume_um3
    nucleus_voxels = 0.5 * median_volume_um3 / voxel_volume_um3
    boxes = find_objects_of(mask) if boxes is None else list(boxes)
    out = mask
    absorbed = 0
    pad = int(contact_dilation) + 1
    # A label lies inside its own bounding box, so a box already far larger than the ceiling
    # cannot hold a speck. The slack allows for a non-compact shape. This is free from
    # find_objects and keeps the pass off the ~250 real nuclei per frame. The rest are visited
    # in the order they lie in the frame, not by label: absorbing a speck grows its host, which
    # changes what the next speck beside that host is measured against.
    specks = [
        index
        for index, box in enumerate(boxes, start=1)
        if box is not None and math.prod(axis.stop - axis.start for axis in box) <= 8 * ceiling_voxels
    ]
    for index in sorted(specks, key=lambda i: first_voxel_of(mask, boxes[i - 1], i)):
        box = boxes[index - 1]
        speck = out[box] == index
        size = int(speck.sum())
        if size == 0 or size > ceiling_voxels:
            continue
        under = previous_mask[box][speck]
        under = under[under > 0]
        if under.size == 0:
            continue
        labels, counts = np.unique(under, return_counts=True)
        anchor, inside = int(labels[int(np.argmax(counts))]), int(counts.max())
        if inside < cover_min * size:
            continue
        grown = tuple(
            slice(max(0, axis.start - pad), min(dim, axis.stop + pad)) for axis, dim in zip(box, out.shape, strict=True)
        )
        local = out[grown]
        speck_local = local == index
        neighbourhood = ndi.binary_dilation(speck_local, iterations=contact_dilation) & ~speck_local
        touching, contact = np.unique(local[neighbourhood], return_counts=True)
        keep = touching > 0
        touching, contact = touching[keep], contact[keep]
        if touching.size == 0:
            continue
        order = np.argsort(-contact)
        winner, won = int(touching[order[0]]), int(contact[order[0]])
        runner_up = int(contact[order[1]]) if order.size > 1 else 0
        if runner_up and won < contact_margin * runner_up:
            continue
        winner_box = boxes[winner - 1] if 0 < winner <= len(boxes) else None
        if winner_box is None:
            continue
        winner_mask = out[winner_box] == winner
        if int(winner_mask.sum()) < nucleus_voxels:
            continue
        # The neighbour must descend from the SAME previous-frame nucleus as the speck.
        # Without this, a speck lying over nucleus A while touching an object grown from
        # nucleus B would carry A's material into B -- merging two nuclei, which is the one
        # thing this gate must never do. The reviewed case is same-anchor, so it could not
        # have exposed this; raised by the CodeRabbit CLI pass.
        winner_under = previous_mask[winner_box][winner_mask]
        winner_under = winner_under[winner_under > 0]
        if winner_under.size == 0:
            continue
        winner_labels, winner_counts = np.unique(winner_under, return_counts=True)
        if int((winner_counts == winner_counts.max()).sum()) > 1:
            continue  # the neighbour lies equally over two nuclei: it descends from neither
        if int(winner_labels[int(np.argmax(winner_counts))]) != anchor:
            continue
        # Only take back material the nucleus actually LOST. Every gate above is about
        # shape, and a bead resting on a nucleus satisfies all of them -- small, inside the
        # footprint, touching nothing else. What separates a shard from a bead is provenance:
        # a shard came off this nucleus, so the nucleus is smaller than it was by roughly
        # what the shard carries; a bead is volume that was never part of it.
        #
        # Counted inside the winner's padded box rather than over the whole volume, which
        # would cost a full-frame comparison per speck. A nucleus that moved can therefore
        # be undercounted, which makes the measured loss look smaller and the gate REFUSE --
        # the safe direction, since refusing leaves the speck in place.
        anchor_region = tuple(
            slice(max(0, axis.start - pad), min(dim, axis.stop + pad))
            for axis, dim in zip(winner_box, previous_mask.shape, strict=True)
        )
        anchor_then = int((previous_mask[anchor_region] == anchor).sum())
        winner_now = int(winner_mask.sum())
        # Compare the REUNITED object against the nucleus as it was. `winner_now` excludes
        # the speck (it is still its own label here), so the quantity that matters is
        # ``winner_now + size``. Testing ``anchor_then - winner_now`` instead would be
        # nearly free to satisfy: it equals the speck's size whenever the nucleus held
        # steady, which is precisely the bead case this gate exists to refuse.
        if anchor_then - winner_now - size < REJOIN_SPECK_HOST_SHRINK_MIN * size:
            logger.debug(
                "T%s: not absorbing speck %d into %d: nucleus %d went %d -> %d voxels, "
                "losing %d against the speck's %d -- it did not shed this material",
                timepoint if timepoint is not None else "?",
                index,
                winner,
                anchor,
                anchor_then,
                winner_now,
                anchor_then - winner_now,
                size,
            )
            continue
        out = copy_of(out) if out is mask else out
        merge_label_in_box(out, box, index, winner)
        absorbed += 1
        # The speck's voxels now belong to the winner and can lie outside its recorded box.
        # A later speck measured against the stale box would miss them, count them as lost a
        # second time, and pass a bead through the host-shrink guard.
        boxes[winner - 1] = tuple(
            slice(min(w.start, s.start), max(w.stop, s.stop)) for w, s in zip(winner_box, box, strict=True)
        )
        logger.info(
            "T%s: absorbed speck %d (%.0f um3, %.0f%% inside nucleus %d) into label %d, "
            "touching it %d voxels against %d for the next object",
            timepoint if timepoint is not None else "?",
            index,
            size * voxel_volume_um3,
            100.0 * inside / size,
            anchor,
            winner,
            won,
            runner_up,
        )
    return out, absorbed


class FragmentRejoiner:
    """Applies a :func:`plan_fragment_rejoins` plan frame by frame.

    Holds the previous frame's mask and the volumes the tracker measured for it, which
    is what tells a shatter (volume lost) from a division (volume conserved).
    """

    def __init__(
        self,
        plan: dict[int, set[int]],
        *,
        previous_volumes: dict[int, dict[int, float]],
        voxel_volume_um3: float,
        median_volume_um3: float,
        unions: dict[int, list[list[int]]] | None = None,
    ) -> None:
        self.plan = {int(tp): {int(x) for x in labels} for tp, labels in plan.items()}
        self.unions = {int(tp): [[int(x) for x in g] for g in groups] for tp, groups in (unions or {}).items()}
        self.split_rejoined = 0
        self.previous_volumes = previous_volumes
        self.voxel_volume_um3 = float(voxel_volume_um3)
        self.median_volume_um3 = float(median_volume_um3)
        self.merged = 0
        self.skipped = 0
        self.absorbed = 0
        self._previous_mask: np.ndarray | None = None
        # ndi.find_objects of _previous_mask, when this frame's pass left the mask as it found it.
        self._previous_boxes: list | None = None

    def apply(self, mask: np.ndarray, timepoint: int, index: dict | None = None) -> np.ndarray:
        """Rejoin this frame's planned shards and absorb its specks.

        ``index``: the frame's ``{"mask": array, "boxes": ndi.find_objects(array)}`` from the pass
        before this one (the bead filter), used while it describes the mask this pass works on
        and left describing the mask it returns.
        """

        # Every step below indexes the frame with ndi.find_objects (0.7 s a lattice frame), and a
        # planned frame used to index it three times: the rejoin (this frame and the previous one)
        # and the speck pass. The steps never modify the mask they are given -- a change returns a
        # new array -- so the rejoin's index serves the speck pass unless the rejoin changed the
        # mask, and serves the next frame's rejoin as its previous frame unless a step did.
        boxes: list | None = None
        boxes_of: np.ndarray | None = None
        if index is not None and index.get("mask") is mask:
            boxes, boxes_of = index["boxes"], mask

        def frame_boxes(current: np.ndarray) -> list:
            nonlocal boxes, boxes_of
            if boxes_of is not current:
                boxes, boxes_of = find_objects_of(current), current
            return cast("list", boxes)

        # Split nuclei first (see plan_split_rejoins): the shard rejoin and speck pass below
        # should see the nucleus whole, as it was before the segmentation cut it.
        groups = self.unions.get(int(timepoint))
        if groups:
            mask, joined = union_labels(mask if isinstance(mask, LazyLabels) else np.asarray(mask), groups)
            if joined:
                self.split_rejoined += joined
                logger.info("T%d: re-joined %d split nucleus(es) %s", timepoint, joined, groups)
        wanted = self.plan.get(int(timepoint))
        previous_ok = self._previous_mask is not None and self._previous_mask.shape == mask.shape
        if wanted and previous_ok:
            if self._previous_boxes is None:
                self._previous_boxes = find_objects_of(self._previous_mask)
            mask, merged, skipped = rejoin_fragments(
                mask,
                cast("np.ndarray", self._previous_mask),
                wanted,
                previous_volume_um3=self.previous_volumes.get(int(timepoint) - 1, {}),
                voxel_volume_um3=self.voxel_volume_um3,
                median_volume_um3=self.median_volume_um3,
                timepoint=int(timepoint),
                boxes=frame_boxes(mask),
                previous_boxes=self._previous_boxes,
            )
            self.merged += merged
            self.skipped += skipped
        elif wanted:
            self.skipped += len(wanted)
            logger.info(
                "T%d: %d planned rejoin(s) skipped, no usable previous mask (%s)",
                timepoint,
                len(wanted),
                "first frame of the series"
                if self._previous_mask is None
                else f"shape changed {self._previous_mask.shape} -> {mask.shape}",
            )
        # Runs on EVERY frame, planned or not: a speck lives one frame, so min_track_length
        # deletes it and no plan built from tracks can ever name it. After the planned
        # rejoin, so that pass still sees the frame as segmentation produced it.
        if previous_ok:
            mask, absorbed = absorb_specks(
                mask,
                cast("np.ndarray", self._previous_mask),
                voxel_volume_um3=self.voxel_volume_um3,
                median_volume_um3=self.median_volume_um3,
                timepoint=int(timepoint),
                boxes=boxes if boxes_of is mask else None,  # else it indexes the frame itself, if it needs to
            )
            self.absorbed += absorbed
        self._previous_mask = mask
        self._previous_boxes = boxes if boxes_of is mask else None
        if index is not None:
            index["mask"], index["boxes"] = (mask, boxes) if boxes_of is mask else (None, None)
        return mask

    def summary(self) -> dict[str, Any]:
        return {
            "planned_timepoints": len(self.plan),
            "shards_merged": self.merged,
            "skipped": self.skipped,
            "specks_absorbed": self.absorbed,
            "split_nuclei_rejoined": self.split_rejoined,
        }


#: Longest a nucleus may stay split in the segmentation before it re-forms. A division's
#: daughters never re-form into one object of their combined size, so this only bounds
#: how far ahead the planner looks for the re-merge.
SPLIT_REJOIN_MAX_FRAMES = 4
#: The re-formed object must carry the pieces' combined volume. A single daughter after a
#: real division carries about half of it. The floor sits below 0.75 because a nucleus
#: condensing towards metaphase keeps shrinking while it re-forms: prophase nucleus 123
#: split at T225 into 584 + 782 um3 and re-formed at T226 as 1014 (0.74).
SPLIT_REJOIN_VOLUME_BAND = (0.70, 1.25)
#: Smallest share of the pieces' combined volume any one piece may hold. Apoptotic debris
#: and specks sitting against a nucleus (42-117 um3 beside ~1300 on the AICS61 series) are
#: not halves of it.
SPLIT_REJOIN_MIN_PIECE_SHARE = 0.20
#: Frames after the re-merge in which a piece must NOT come back. A bead that fuses with a
#: nucleus separates from it again (bead 262 back at T177, bead 211 at T156), whereas a
#: piece of a nucleus that re-formed stays part of it.
SPLIT_REJOIN_REEMERGE_FRAMES = 4


def plan_split_rejoins(
    tracks: dict,
    *,
    max_frames: int = SPLIT_REJOIN_MAX_FRAMES,
    volume_band: tuple[float, float] = SPLIT_REJOIN_VOLUME_BAND,
    min_piece_share: float = SPLIT_REJOIN_MIN_PIECE_SHARE,
    reemerge_frames: int = SPLIT_REJOIN_REEMERGE_FRAMES,
) -> dict[int, list[list[int]]]:
    """Nuclei the segmentation split for a few frames, to be re-joined in the mask.

    Returns ``{timepoint: [ [segmentation label ids of one nucleus's pieces], ... ]}``, the
    piece on the track the nucleus had before it came apart first when it has one there.

    The shape, reviewed on the AICS61 series (nucleus 91 at T240, 109 at T253-256, the
    prometaphase flicker of 107 at T160): a nucleus comes apart into two or three touching
    pieces -- one may keep its track id, the others are newborn tracks with no parent --
    and within a few frames exactly ONE of those lineages carries on at the pieces'
    combined volume while the others end. The tracker then gives the re-formed nucleus
    whichever id the larger piece had, so the nucleus is relabeled for the rest of the
    series (91 became 455 at T241). Re-joining the pieces in the mask lets the second pass
    track one object throughout.

    A division cannot pass: its daughters both carry on, and neither alone carries their
    combined volume. Nothing here looks at how the pieces compare to the parent -- a
    division conserves 0.6-0.8 of it, and so does a split in prometaphase -- only at
    whether the pieces come back together.
    """
    lo, hi = volume_band
    ordered = {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in tracks.items() if v}
    at: dict[int, dict[int, dict]] = {}
    for tid, dets in ordered.items():
        for d in dets:
            at.setdefault(int(d["timepoint"]), {})[tid] = d
    first = {tid: int(d[0]["timepoint"]) for tid, d in ordered.items()}
    orphan = {tid for tid, d in ordered.items() if not any(x.get("parent_id") for x in d)}

    def vol(d) -> float:
        return float(d.get("volume_um3") or 0.0)

    def c(d) -> np.ndarray:
        return np.asarray(d["centroid"], dtype=float)

    def radius_vox(d) -> float:
        return (3.0 * float(d.get("area") or 0) / (4.0 * np.pi)) ** (1.0 / 3.0)

    merge_partners: dict[tuple[int, int], set[int]] = {}
    division_observations: set[tuple[int, int]] = set()
    for rows in ordered.values():
        for d in rows:
            if not (evidence := d.get("terminal_merge")):
                continue
            frame = int(evidence["observed_timepoint"])
            piece, host = int(evidence["observed_object_id"]), int(evidence["host_previous_object_id"])
            for a, b in ((piece, host), (host, piece)):
                merge_partners.setdefault((frame, a), set()).add(b)
                if evidence.get("parent_repair"):
                    division_observations.add((frame, a))

    plan: dict[int, list[list[int]]] = {}
    claimed: set[tuple[int, int]] = set()
    for tp in sorted(at):
        prev = at.get(tp - 1, {})
        for anchor, pd in prev.items():
            reach = 2.0 * radius_vox(pd)
            pieces = []
            if anchor in at[tp]:
                pieces.append(anchor)
            for tid, d in at[tp].items():
                if tid == anchor or first[tid] != tp:
                    continue
                parent_ok = tid in orphan or any(int(x.get("parent_id") or 0) == anchor for x in ordered[tid])
                if parent_ok and float(np.linalg.norm(c(d) - c(pd))) <= reach:
                    pieces.append(tid)
            if len(pieces) < 2 or any((tp, t) in claimed for t in pieces):
                continue
            # Pieces of ONE nucleus touch: centre distance within their summed radii (+50%).
            ds = [at[tp][t] for t in pieces]
            if any(
                float(np.linalg.norm(c(a) - c(b))) > 1.5 * (radius_vox(a) + radius_vox(b))
                for i, a in enumerate(ds)
                for b in ds[i + 1 :]
            ):
                continue
            total0 = sum(vol(d) for d in ds)
            if total0 <= 0 or min(vol(d) for d in ds) < min_piece_share * total0:
                continue
            span = []
            # A piece whose track jumps more than its own diameter in one frame has been
            # continued onto a DIFFERENT object (the tracker or the break relinker took the
            # id elsewhere): the piece itself is gone from that frame on. Reviewed at T225,
            # where piece 398 of prophase nucleus 123 was relinked 14.7 um onto half of 116.
            left: dict[int, int] = {}
            for k in range(0, max_frames):
                alive = [t for t in pieces if t in at.get(tp + k, {}) and t not in left]
                for t in alive:
                    d_now, d_next = at[tp + k][t], at.get(tp + k + 1, {}).get(t)
                    if d_next is not None and float(np.linalg.norm(c(d_next) - c(d_now))) > 2.0 * radius_vox(d_now):
                        left[t] = tp + k + 1
                nxt = [t for t in pieces if t in at.get(tp + k + 1, {}) and t not in left]
                if len(alive) < 2:
                    break
                total = sum(vol(at[tp + k][t]) for t in alive)
                # Still the same nucleus in pieces: the parts keep summing to what they
                # summed to when it came apart. A neighbour drifting in breaks this.
                if not lo <= total / total0 <= hi:
                    break
                # The anchor's piece first: union_labels names the re-joined nucleus after it,
                # so the name follows the nucleus's own track, not the smallest label.
                span.append((tp + k, [int(at[tp + k][t]["label_id"]) for t in alive]))
                if len(nxt) == 1:
                    survivor = at[tp + k + 1][nxt[0]]
                    merged_tp = tp + k + 1
                    reemerges = any(
                        merged_tp < int(d["timepoint"]) <= merged_tp + reemerge_frames
                        for t in pieces
                        if t != nxt[0]
                        for d in ordered[t]
                        if int(d["timepoint"]) < left.get(t, merged_tp + reemerge_frames + 1)
                    )
                    if not reemerges and lo <= vol(survivor) / total <= hi:
                        # A centroid/volume coincidence cannot override direct
                        # overlap evidence that the piece merged into ANOTHER
                        # object. Joining it to this anchor would steal a nucleus.
                        wrong_host = any(
                            (frame, label) in division_observations
                            or not merge_partners.get((frame, label), set()).issubset(labels)
                            for frame, labels in span
                            for label in labels
                        )
                        if wrong_host:
                            logger.info("T%s: split rejoin refused: overlap identifies a different merge host", tp)
                            break
                        for frame, labels in span:
                            plan.setdefault(frame, []).append(labels)
                            claimed.update((frame, t) for t in pieces)
                    break
                if len(nxt) != len(alive):
                    break
    return plan


def union_labels(mask: np.ndarray, groups: list[list[int]]) -> tuple[np.ndarray, int]:
    """Relabel each group of labels to the group's first id. Returns ``(mask, groups joined)``.

    ``plan_split_rejoins`` lists the anchor track's piece first. The smallest id would make the
    re-joined nucleus's name, and every plan keyed on it, depend on the label numbering.
    """
    if not groups:
        return mask, 0
    top = int(mask.max())
    if isinstance(mask, LazyLabels):  # out of core: the same LUT, laid over the frame's own
        mapping = {}
        for group in groups:
            ids = [int(x) for x in group if 0 < int(x) <= top]
            if len(ids) >= 2:
                mapping.update(dict.fromkeys(ids, ids[0]))
        if not mapping:
            return mask, 0
        out = mask.copy()
        out.relabel(mapping)
        return out, sum(1 for group in groups if len([x for x in group if 0 < int(x) <= top]) >= 2)
    lut = np.arange(top + 1, dtype=mask.dtype)
    joined = 0
    for group in groups:
        ids = [int(x) for x in group if 0 < int(x) <= top]
        if len(ids) < 2:
            continue
        lut[ids] = ids[0]
        joined += 1
    if not joined:
        return mask, 0
    return lut[mask], joined
