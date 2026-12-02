"""Volume-based mitosis detection for nucleus tracking.

Detects cell division events by identifying nuclei with condensed volume
and finding two nearby daughter cells in the next frame. Runs as a
post-matching step after Hungarian assignment, swap_if_better, and
distance rescue.

Key biological constraints:
- Mitotic condensation spans 4-9 frames (20-45 min at 5-min intervals)
- The historical "normal" volume must be estimated from pre-condensation
  frames, using the 75th percentile of track volumes (robust to multi-frame
  condensation contaminating the median)
- Apoptotic cells shrink and disappear — they don't produce daughter pairs
  whose combined volume matches the parent's normal volume
- Segmentation fragments are excluded by minimum volume gates

Complementary to the cost-based detection in swap_if_better and the
classification-based detection in phenotype_splitter.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .nucleus_tracker import Nucleus

logger = logging.getLogger(__name__)


def _estimate_normal_volume(track: list[Nucleus]) -> float | None:
    """Estimate the pre-condensation "normal" volume for a track.

    Uses the 75th percentile of track volumes, which is robust to
    multi-frame mitotic condensation (up to ~50% of frames condensed)
    and not inflated by transient segmentation artifacts.

    Returns None if the track has no valid volume data.
    """
    volumes = [n.area for n in track if n.area and n.area > 0]
    if not volumes:
        return None
    return float(np.percentile(volumes, 75))


def detect_mitosis_by_volume(
    prev_nuclei: list[Nucleus],
    curr_nuclei: list[Nucleus],
    tracks_dict: dict[int, list[Nucleus]],
    track_history_dict: dict[int, list[int]],
    next_track_id_container: list[int],
    avg_diameter: float,
    z_scale: float | None = None,
    volume_percentile: float = 25.0,
    daughter_max_distance_factor: float = 2.0,
    daughter_volume_ratio_max: float = 2.5,
    min_track_length: int = 5,
    predictions_by_obj: dict[tuple[int, int], tuple[str, float]] | None = None,
) -> int:
    """Detect mitosis events using nuclear volume condensation.

    During mitosis, DNA condenses and nuclear volume drops significantly
    below the population median. After division, two daughter cells appear
    nearby with normal volumes. This function identifies condensed parent
    nuclei and searches the next frame for daughter pairs.

    The algorithm is robust to:
    - Multi-frame condensation (4-9 timepoints) via 75th-percentile
      normal volume estimation
    - Apoptosis (shrinking cells don't produce matching daughter pairs)
    - Segmentation fragments (minimum volume gates exclude tiny objects)
    - Different time intervals (all checks are ratio-based, not frame-count)

    Parameters
    ----------
    prev_nuclei : list[Nucleus]
        Nuclei from the previous frame (potential parents).
    curr_nuclei : list[Nucleus]
        Nuclei from the current frame (potential daughters).
    tracks_dict : dict[int, list[Nucleus]]
        Track ID -> list of nuclei in track order. Modified in-place.
    track_history_dict : dict[int, list[int]]
        Track ID -> list of timepoints. Modified in-place.
    next_track_id_container : list[int]
        Single-element list with the next available track ID. Modified in-place.
    avg_diameter : float
        Average nucleus diameter in pixels (for distance gating).
    z_scale : float
        Anisotropy factor for z-distance (z_spacing / xy_spacing).
    volume_percentile : float
        Volume percentile threshold for condensation detection.
        Nuclei with volume <= this percentile are flagged as candidates.
    daughter_max_distance_factor : float
        Maximum daughter distance as a multiple of avg_diameter.
    daughter_volume_ratio_max : float
        Maximum volume ratio between the two daughters.
    min_track_length : int
        Minimum number of frames in a track before mitosis can be detected.
    predictions_by_obj : dict[(timepoint, label_id) -> (phenotype, confidence)], optional
        When provided (opt-in ``mitosis_phenotype_validation``), the parent's
        pre-division phenotype softens/tightens the daughter min-volume + combined-
        volume band via :func:`bfs2.tracking.phenotype_gate.parent_phenotype_state`:
        a mitotic parent recovers under-segmented daughters; an interphase parent
        suppresses volume-only false positives. ``None`` (default) → exact behavior
        as before.

    Returns
    -------
    int
        Number of mitosis events detected.
    """
    if len(prev_nuclei) < 3 or len(curr_nuclei) < 2:
        return 0

    if z_scale is None:
        raise ValueError(
            "detect_mitosis requires an explicit `z_scale` value (= voxel_z_um / voxel_xy_um). "
            "Silent defaults were removed — wrong sampling silently corrupts tracking. "
            "Resolve via bfs2.config.voxel_sampling.resolve_anisotropy_ratio()."
        )

    # Compute volume statistics from previous-frame population
    prev_volumes = np.array([n.area for n in prev_nuclei if n.area and n.area > 0], dtype=float)
    if len(prev_volumes) < 3:
        return 0

    low_threshold = float(np.percentile(prev_volumes, volume_percentile))
    median_volume = float(np.median(prev_volumes))

    if low_threshold <= 0 or median_volume <= 0:
        return 0

    # Minimum volume gate: reject segmentation fragments
    # A real nucleus should be at least 20% of the population median
    min_parent_volume = 0.2 * median_volume

    # Pre-compute current-frame centroids for distance calculations
    curr_centroids = np.array([n.centroid for n in curr_nuclei], dtype=float)
    distance_gate = daughter_max_distance_factor * avg_diameter

    mitosis_count = 0
    next_track_id = next_track_id_container[0]

    # T10: current-frame nuclei already assigned as daughters of an earlier
    # parent in this pass must not be re-claimed by a later parent. Re-claiming
    # removes the daughter from its freshly-created daughter track (emptying and
    # deleting it), which leaves the first parent's ``children_ids`` pointing at
    # a track that no longer exists in ``tracks_dict`` — a dangling orphan that
    # also desyncs ``timepoint_nuclei`` (the daughter's lineage now belongs to a
    # different parent). Tracking claimed daughters keeps the rewiring one-to-one.
    claimed_daughters: set[int] = set()
    parents_rewired: list[Nucleus] = []

    for prev_n in prev_nuclei:
        if not prev_n.area or prev_n.area <= 0:
            continue
        if prev_n.area > low_threshold:
            continue
        if prev_n.track_id is None or prev_n.track_id not in tracks_dict:
            continue
        if prev_n.children_ids:
            continue

        # Fragment gate: parent must be a substantial nucleus
        if prev_n.area < min_parent_volume:
            continue

        track = tracks_dict[prev_n.track_id]
        if len(track) < min_track_length:
            continue

        # Estimate pre-condensation "normal" volume using 75th percentile
        # This is robust to multi-frame mitotic condensation (4-9 frames)
        # because the 75th percentile ignores the lower tail
        normal_volume = _estimate_normal_volume(track)
        if normal_volume is None or normal_volume <= 0:
            continue

        # Self-relative condensation check: current volume must be
        # significantly below the track's normal volume.
        # A truly condensing nucleus drops to ~30-60% of normal.
        if prev_n.area > 0.7 * normal_volume:
            continue

        # Orthogonal phenotype cross-check (opt-in). The "unknown"/off band comes
        # from phenotype_gate.gate_bounds (single source of truth), so the default
        # can't drift from _GATE_BOUNDS["unknown"].
        from .phenotype_gate import gate_bounds, parent_phenotype_state

        combined_low, combined_high, min_daughter_factor = gate_bounds("unknown")
        if predictions_by_obj:
            state = parent_phenotype_state(track, predictions_by_obj)
            combined_low, combined_high, min_daughter_factor = gate_bounds(state)

        # Find nearby current-frame nuclei (anisotropic distance)
        parent_centroid = np.array(prev_n.centroid, dtype=float)
        deltas = curr_centroids - parent_centroid
        deltas[:, 0] *= z_scale  # Scale z-axis to physical units (anisotropy)
        distances = np.sqrt(np.sum(deltas**2, axis=1))

        nearby_indices = np.where(distances <= distance_gate)[0]
        # T10: drop candidates already claimed as daughters by an earlier parent
        # in this pass so the same nucleus cannot be split off twice.
        if claimed_daughters:
            nearby_indices = nearby_indices[[int(i) not in claimed_daughters for i in nearby_indices]]
        if len(nearby_indices) < 2:
            continue

        # Sort by distance, take 2 closest
        sorted_nearby = nearby_indices[np.argsort(distances[nearby_indices])]
        d1_idx, d2_idx = int(sorted_nearby[0]), int(sorted_nearby[1])
        daughter1 = curr_nuclei[d1_idx]
        daughter2 = curr_nuclei[d2_idx]

        # --- Daughter volume validation ---

        if not daughter1.area or not daughter2.area or daughter1.area <= 0 or daughter2.area <= 0:
            continue

        # Each daughter must be a substantial nucleus (not a fragment). The floor is
        # phenotype-modulated: relaxed for a mitotic parent (recover under-segmented
        # daughters), tightened for an interphase parent.
        min_daughter_volume = min_daughter_factor * normal_volume
        if daughter1.area < min_daughter_volume or daughter2.area < min_daughter_volume:
            continue

        # Each daughter should be smaller than the parent's normal volume
        # (in mitosis each daughter gets roughly half the material)
        if daughter1.area > normal_volume or daughter2.area > normal_volume:
            continue

        # Daughters should be roughly similar in size
        vol_ratio = max(daughter1.area, daughter2.area) / max(min(daughter1.area, daughter2.area), 1)
        if vol_ratio > daughter_volume_ratio_max:
            continue

        # Combined daughter volume should approximate the parent's
        # pre-condensation normal volume (the material splits in two)
        combined_volume = daughter1.area + daughter2.area
        if combined_volume < combined_low * normal_volume or combined_volume > combined_high * normal_volume:
            continue

        # --- Mitosis confirmed: rewire tracks ---

        for daughter in (daughter1, daughter2):
            # Remove daughter from its current track
            if daughter.track_id is not None and daughter.track_id in tracks_dict:
                old_track = tracks_dict[daughter.track_id]
                try:
                    old_track.remove(daughter)
                except ValueError:
                    pass
                # Clean up empty tracks
                if not old_track:
                    del tracks_dict[daughter.track_id]
                    if daughter.track_id in track_history_dict:
                        del track_history_dict[daughter.track_id]

            # Create new daughter track
            daughter.track_id = next_track_id
            daughter.track_length = 1
            daughter.parent_id = prev_n.track_id
            daughter.parent_object_number = prev_n.label_id
            daughter.parent_image_number = prev_n.timepoint
            tracks_dict[next_track_id] = [daughter]
            track_history_dict[next_track_id] = [daughter.timepoint]
            prev_n.children_ids.append(next_track_id)
            next_track_id += 1

        # Mark both daughters as claimed so no later parent can re-split them.
        claimed_daughters.add(d1_idx)
        claimed_daughters.add(d2_idx)
        parents_rewired.append(prev_n)

        mitosis_count += 1
        logger.info(
            f"Volume-based mitosis detected: parent track {prev_n.track_id} "
            f"(label={prev_n.label_id}, vol={prev_n.area}, "
            f"normal_vol={normal_volume:.0f}, ratio={prev_n.area / normal_volume:.2f}) "
            f"-> daughters track {daughter1.track_id} (vol={daughter1.area}) "
            f"and track {daughter2.track_id} (vol={daughter2.area}) "
            f"[combined={combined_volume}, expected={normal_volume:.0f}]"
        )

    next_track_id_container[0] = next_track_id

    # T10: prune any dangling daughter references so ``children_ids`` stays
    # consistent with ``tracks_dict`` (and thus with the shared nuclei in
    # ``timepoint_nuclei``). Re-claim prevention above keeps this a no-op in the
    # common case, but guarding here makes the rewiring self-consistent even if
    # an old track was emptied and deleted during this pass.
    for parent in parents_rewired:
        parent.children_ids = [cid for cid in parent.children_ids if cid in tracks_dict]

    if mitosis_count > 0:
        logger.info(f"Volume-based mitosis detection: {mitosis_count} events detected")

    return mitosis_count


#: Above this the "parent" is not one nucleus. It is the interphase ceiling from
#: the segmentation volume stoichiometry (``seg_merge_union_max_um3``'s sibling),
#: and it is what separates a real division from an over-merged blob coming
#: apart: on the annotated lattice series the parents of 42 confirmed divisions
#: had a median volume of 822 um3 and a maximum of 1499, while the parents of
#: confirmed merge-then-split events had a median of 2362.
DIVISION_PARENT_VOLUME_MAX_UM3 = 1400.0
#: ...but a fixed micron ceiling is the wrong shape for this test, and 1400 rejected a
#: hand-confirmed division whose parent measured 1606 um3. What the ceiling is really asking
#: is "is this ONE nucleus or two fused ones", which is a question about this frame's
#: population, not an absolute size. Measured on the reviewed lattice H2B series: confirmed
#: division parents run **0.79-1.64x the frame median**, while a genuine two-nucleus merge
#: sits near 2.0x (p99 of all objects is 1.95x). 1.75x separates them with margin at both
#: ends. The absolute ceiling is kept as the fallback for callers with no physical volumes.
DIVISION_PARENT_VOLUME_MAX_RATIO = 1.75
#: Smaller daughter / larger daughter. Conservation and the one-frame drop cannot tell a
#: division from a piece breaking off an object, because a shed piece conserves volume too.
#: Measured on the reviewed lattice H2B series (REVIEW2_FULL, 105 rewires): every division
#: that survives to the output has a first-frame balance of 0.54-1.00, while apoptotic
#: debris shedding a fragment sat at 0.25 (track 60, T205) and 0.27 (track 282, T191) --
#: and rewiring those ended the debris track and left its remainder to be deleted as short.
DIVISION_DAUGHTER_BALANCE_MIN = 0.40
#: ...and the ratio is only trusted with this many nuclei in the frame. Below it the median
#: is not a population statistic -- on a one-object frame the median IS the object being
#: tested, so it would lift its own ceiling and admit itself.
DIVISION_PARENT_POPULATION_MIN = 5


def detect_division_by_splitting(
    prev_nuclei: list[Nucleus],
    curr_nuclei: list[Nucleus],
    tracks_dict: dict[int, list[Nucleus]],
    track_history_dict: dict[int, list[int]],
    next_track_id_container: list[int],
    search_radius: float,
    z_scale: float,
    parent_volume_max_um3: float = DIVISION_PARENT_VOLUME_MAX_UM3,
    parent_volume_max_ratio: float = DIVISION_PARENT_VOLUME_MAX_RATIO,
    daughter_distance_factor: float = 1.5,
    drop_min: float = 0.20,
    drop_max: float = 0.80,
    conservation_min: float = 0.60,
    conservation_max: float = 1.40,
    daughter_balance_min: float = DIVISION_DAUGHTER_BALANCE_MIN,
) -> int:
    """Rewire divisions that the assignment step split into a continuation + a new track.

    ``detect_mitosis_by_volume`` asks whether a parent looks *condensed* --
    below the population's 25th percentile AND below 0.7x its own historical
    75th percentile -- and whether the daughters sum back to >=0.8x that
    historical volume. Measured against 42 hand-confirmed divisions on the
    lattice H2B series, those gates reject **every one**: the percentile gate
    blocks 74%, the condensation gate 52%, the combined-volume gate 79%. The
    model assumes material is conserved against the parent's interphase *peak*,
    but the daughters sum to a median of only 0.62x that peak, because an early
    G1 daughter nucleus is itself condensed.

    This detector asks a different, local question, and it does not have to
    guess the parent. After assignment, a division looks like exactly this: one
    object KEPT the parent's track id (the matcher linked it as a continuation)
    and a second object nearby is brand new. So for each new track, look at the
    continuations around it and test the one-frame invariant:

    * the parent was ONE nucleus -- below ``parent_volume_max_ratio`` times the frame's
      own median once the frame holds a real population, else below the absolute
      ``parent_volume_max_um3``. This is what rejects an over-merged blob coming apart,
      and it is a question about this frame rather than an absolute size: confirmed
      division parents measured 0.79-1.64x the frame median while a two-nucleus merge
      sits near 2.0x, and a fixed 1400 um3 rejected a confirmed parent at 1606;
    * it lost ``drop_min``..``drop_max`` of its volume in a single frame -- a
      continuing track loses more than 30% in only 0.6% of 38,107 frame pairs;
    * the two pieces together conserve it (``conservation_min``..``conservation_max``
      of the parent's previous volume) -- material does not appear or vanish
      across one 5-minute frame;
    * the two pieces are comparable in size (``daughter_balance_min``) -- a small piece
      breaking off an object conserves volume too, but it is not a sister nucleus.

    Both pieces then become daughter tracks of the parent, which is what the
    caller could not get before: the continuation kept the parent's id, so a
    division read as "parent survived, plus a mystery new track".

    Returns the number of divisions rewired.
    """
    if not prev_nuclei or not curr_nuclei or search_radius <= 0:
        return 0

    prev_by_track = {n.track_id: n for n in prev_nuclei if n.track_id is not None}
    # A continuation is a current nucleus whose track also existed last frame.
    continuations = [n for n in curr_nuclei if n.track_id in prev_by_track]
    if not continuations:
        return 0

    # A brand-new track: one detection, no parent, and absent from the previous frame.
    #
    # Census first. The inner loop can only explain candidates it SEES; a daughter excluded
    # here never reaches a gate, and that is invisible in the refusal log. Counted per
    # condition so the frame can say which one dropped it.
    _absent = [n for n in curr_nuclei if n.track_id is not None and n.track_id not in prev_by_track]
    _no_parent = [n for n in _absent if not n.parent_id]
    _single = [n for n in _no_parent if len(tracks_dict.get(n.track_id, ())) <= 1]
    newborns = _single
    if len(_absent) != len(_single):
        logger.debug(
            "T%s: newborn census -- %d absent from prev frame, %d after dropping parented (-%d), "
            "%d after dropping tracks already holding >1 detection (-%d)",
            curr_nuclei[0].timepoint if curr_nuclei else "?",
            len(_absent),
            len(_no_parent),
            len(_absent) - len(_no_parent),
            len(_single),
            len(_no_parent) - len(_single),
        )
    if not newborns:
        return 0

    def _volume_um3(n: Nucleus) -> float:
        v = getattr(n, "volume_um3", 0.0) or 0.0
        return float(v)

    def _separation(a: Nucleus, b: Nucleus) -> float:
        d = np.asarray(a.centroid, dtype=float) - np.asarray(b.centroid, dtype=float)
        d[0] *= z_scale
        return float(np.sqrt(np.dot(d, d)))

    rewired = 0
    claimed_parents: set[int] = set()
    # A continuation that has already been rewired carries a BRAND-NEW track id,
    # so looking it up in prev_by_track raises. Skip those outright rather than
    # relying on .get(), which would silently treat them as eligible again.
    rewired_continuations: set[int] = set()
    next_track_id = next_track_id_container[0]

    # "One nucleus or two fused ones" is a question about THIS frame, so scale the ceiling
    # by the frame's own median rather than trusting an absolute number. Falls back to the
    # micron ceiling when the caller supplied no physical volumes, and never goes below it,
    # so a frame that happens to be full of over-merged blobs cannot raise its own bar.
    # The median must come from a POPULATION. max(absolute, ratio*median) was the first
    # version and it is self-defeating: on a frame holding one object the median IS the
    # object under test, so a 2362 um3 blob lifted its own ceiling to 4133 and admitted
    # itself. max() can only ever loosen the gate, which is the wrong direction for a test
    # whose whole job is to refuse an over-merge.
    _prev_um3 = [v for v in (_volume_um3(n) for n in prev_nuclei) if v > 0]
    parent_ceiling_um3 = (
        parent_volume_max_ratio * float(np.median(_prev_um3))
        if len(_prev_um3) >= DIVISION_PARENT_POPULATION_MIN
        else parent_volume_max_um3
    )

    for newborn in newborns:
        best: tuple[float, Nucleus, Nucleus] | None = None
        # Why each candidate parent was refused. Three rounds of offline arithmetic on
        # finished output failed to predict what this loop actually does during a run --
        # cases that pass every gate when replayed on the final JSON are still not rewired
        # live -- so the loop has to say so itself. DEBUG only; it is one line per newborn
        # that found no parent, and silent otherwise.
        # (distance to the newborn, why this candidate was refused). Ranked rather than
        # kept in iteration order because the log truncates: the first version printed the
        # first eight candidates, which were always the lowest-numbered tracks -- strangers
        # on the far side of the field, all refused on distance -- and dropped the one
        # parent whose refusal is the answer. Sort ascending so the nearest candidates,
        # the only plausible parents, are the ones that survive the cut.
        refused: list[tuple[float, str]] = []
        for cont in continuations:
            # The parent lookup and the separation come FIRST, before any gate, so every
            # refusal carries a real distance. The previous version gave the two earliest
            # exits sep=inf, which sorted them last and straight into the truncation --
            # so a candidate refused as already-rewired was indistinguishable from one
            # that was never a candidate at all. That is the state this investigation
            # most needs to see, and it was the one state the log could not show.
            parent = prev_by_track.get(cont.track_id)
            if parent is None:
                refused.append((float("inf"), f"track {cont.track_id}:no-parent-in-prev-frame"))
                continue
            sep_dbg = _separation(newborn, parent)
            # Identify the candidate PHYSICALLY, not by track id. `compact_track_ids`
            # renumbers every surviving track before the JSON is written, so a live log id
            # and a JSON id are different namespaces; cross-referencing them is unsound,
            # and doing it is exactly what made the true parent look absent from this
            # list. Its volume and its distance to the newborn name the object itself.
            tag = f"{cont.track_id}@{sep_dbg:.0f}v/p{_volume_um3(parent):.0f}"
            if id(cont) in rewired_continuations:
                refused.append((sep_dbg, f"{tag}:continuation-already-rewired"))
                continue
            if parent.track_id in claimed_parents:
                refused.append((sep_dbg, f"{tag}:parent-already-claimed"))
                continue
            if parent.children_ids:
                refused.append((sep_dbg, f"{tag}:parent-already-divided"))
                continue
            if not parent.area or parent.area <= 0 or not cont.area or not newborn.area:
                refused.append((sep_dbg, f"{tag}:zero-area"))
                continue

            parent_um3 = _volume_um3(parent)
            # Skip the ceiling only when the caller supplied no physical volume;
            # never silently treat an over-merge as a dividing nucleus.
            if parent_um3 > 0 and parent_um3 >= parent_ceiling_um3:
                refused.append((sep_dbg, f"{tag}:ceiling({parent_um3:.0f}>={parent_ceiling_um3:.0f})"))
                continue

            # Distance is measured to where the PARENT was, not between the two
            # siblings. `search_radius` is a frame-to-frame MOTION limit; by
            # anaphase the daughters have already pulled apart by more than one
            # radius, so gating on their separation rejects almost every real
            # division. Measured over 42 hand-confirmed divisions:
            #
            #   sibling <-> sibling        median 100.2 vox, max 120.2  ->  2/42 inside 1x radius
            #   daughter <-> parent(t-1)   median  57.2 vox, max  67.3  -> 40/42 inside 1x radius
            #
            # Both daughters must be within reach of the parent's last position,
            # which is what conservation of position actually implies.
            gate = search_radius * daughter_distance_factor
            separation = sep_dbg
            if separation > gate or _separation(cont, parent) > gate:
                refused.append(
                    (
                        sep_dbg,
                        f"{tag}:distance(newborn={separation:.0f},cont={_separation(cont, parent):.0f}>{gate:.0f})",
                    )
                )
                continue

            drop = (parent.area - cont.area) / parent.area
            if not (drop_min <= drop <= drop_max):
                refused.append((sep_dbg, f"{tag}:drop({drop:.2f} outside {drop_min}-{drop_max})"))
                continue
            conservation = (cont.area + newborn.area) / parent.area
            if not (conservation_min <= conservation <= conservation_max):
                refused.append(
                    (
                        sep_dbg,
                        f"{tag}:conservation({conservation:.2f} outside {conservation_min}-{conservation_max})",
                    )
                )
                continue

            balance = min(cont.area, newborn.area) / max(cont.area, newborn.area)
            if balance < daughter_balance_min:
                refused.append((sep_dbg, f"{tag}:balance({balance:.2f}<{daughter_balance_min})"))
                continue

            if best is None or separation < best[0]:
                best = (separation, cont, parent)

        if best is None:
            if refused:
                logger.debug(
                    "T%s: newborn track %s (%.0f um3) matched no dividing parent -- %s",
                    newborn.timepoint,
                    newborn.track_id,
                    _volume_um3(newborn),
                    "; ".join(m for _, m in sorted(refused, key=lambda r: r[0])[:12]),
                )
            continue

        _, cont, parent = best
        # Detach the continuation from the parent's track -- keeping it there is
        # precisely the bug: the parent track would otherwise run straight through
        # the division into one of its own daughters.
        old = tracks_dict.get(cont.track_id)
        if old is not None:
            try:
                old.remove(cont)
            except ValueError:
                pass
            if not old:
                tracks_dict.pop(cont.track_id, None)
                track_history_dict.pop(cont.track_id, None)

        cont.track_id = next_track_id
        cont.track_length = 1
        tracks_dict[next_track_id] = [cont]
        track_history_dict[next_track_id] = [cont.timepoint]
        next_track_id += 1

        for daughter in (cont, newborn):
            daughter.parent_id = parent.track_id
            daughter.parent_object_number = parent.label_id
            daughter.parent_image_number = parent.timepoint
            parent.children_ids.append(daughter.track_id)

        claimed_parents.add(parent.track_id)
        rewired_continuations.add(id(cont))
        rewired += 1
        logger.debug(
            "Division rewired: parent track %s (%.0f um3) -> daughters %s + %s at T%s",
            parent.track_id,
            _volume_um3(parent),
            cont.track_id,
            newborn.track_id,
            cont.timepoint,
        )

    next_track_id_container[0] = next_track_id
    if rewired:
        logger.info("Rewired %d division(s) the assignment step had split into continuation + new track", rewired)
    return rewired


# Gates for recover_missed_divisions, measured against 19 hand-confirmed divisions on
# the lattice H2B series that carried NO lineage link at all. Observed ranges across
# those 19: daughters sum to 0.62-1.10x the parent, daughter/daughter ratio 1.00-1.35,
# each daughter 6.9-9.9 um from the parent centroid, the pair 12.2-18.7 um apart. The
# bounds below sit just outside every observed value.
DIVISION_RECOVERY_MAX_DAUGHTER_DIST_UM = 11.0
DIVISION_RECOVERY_CONSERVATION_MIN = 0.60
DIVISION_RECOVERY_CONSERVATION_MAX = 1.25
DIVISION_RECOVERY_DAUGHTER_RATIO_MAX = 1.5
DIVISION_RECOVERY_SEPARATION_MIN_UM = 8.0
DIVISION_RECOVERY_SEPARATION_MAX_UM = 22.0


def recover_missed_divisions(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
    max_daughter_dist_um: float = DIVISION_RECOVERY_MAX_DAUGHTER_DIST_UM,
    conservation_min: float = DIVISION_RECOVERY_CONSERVATION_MIN,
    conservation_max: float = DIVISION_RECOVERY_CONSERVATION_MAX,
    daughter_ratio_max: float = DIVISION_RECOVERY_DAUGHTER_RATIO_MAX,
    separation_min_um: float = DIVISION_RECOVERY_SEPARATION_MIN_UM,
    separation_max_um: float = DIVISION_RECOVERY_SEPARATION_MAX_UM,
) -> int:
    """Link a vanished parent to the two orphan tracks that are its daughters.

    The third division topology, and the one nothing else here can see. The other
    two detectors both need the parent to survive into the next frame:
    ``detect_mitosis_by_volume`` scores a *condensed* parent against the following
    frame, and ``detect_division_by_splitting`` requires one object to have KEPT the
    parent's track id so it can pair that continuation with a newborn. When the
    matcher hands both daughters brand-new ids and simply ENDS the parent track,
    neither fires, and the division is absent from the lineage with nothing in the
    log to say so.

    Measured on the lattice H2B series: 73 divisions were recorded and 19 more were
    present in the pixel data carrying no link at all, a miss rate near 21%. Those 19
    are unanimous in shape -- parent track ends, two brand-new unparented tracks
    appear at the very next frame, close to where the parent was, and together they
    conserve its volume.

    Requiring both daughters to be NEWLY BORN and unparented is what makes this safe,
    and it is not a detail. Relaxing it to "the two largest nearby objects" was tried
    against the same ground truth and picked a passing interphase neighbour as a
    daughter in 11 of 20 cases; every one of those neighbours was a long-lived track
    that merely drifted past. A nucleus that already belongs to a track is never a
    newborn daughter.

    This pass only writes lineage links. It creates no tracks, deletes none, and
    renumbers nothing, so unlike the two rewiring detectors it cannot damage the
    track set even if a gate is wrong -- the worst case is a wrong parent pointer on
    a track that keeps all of its own detections. It is therefore safe to run after
    tracking is complete, over the whole movie at once.

    Returns the number of divisions linked.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return 0
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)

    def _vol(n: Nucleus) -> float:
        v = getattr(n, "volume_um3", 0.0) or 0.0
        v = float(v)
        return v if math.isfinite(v) and v > 0 else 0.0

    ordered: dict[int, list[Nucleus]] = {}
    for tid, nuclei in tracks_dict.items():
        if nuclei:
            ordered[int(tid)] = sorted(nuclei, key=lambda n: int(n.timepoint))
    if not ordered:
        return 0
    last_tp = max(int(ns[-1].timepoint) for ns in ordered.values())

    # A newborn is a track whose FIRST detection is this frame and which carries no
    # parent anywhere along it. Indexed once; the scan below is otherwise quadratic.
    newborns_at: dict[int, list[tuple[int, Nucleus]]] = {}
    for tid, ns in ordered.items():
        if any(getattr(n, "parent_id", None) for n in ns):
            continue
        newborns_at.setdefault(int(ns[0].timepoint), []).append((tid, ns[0]))

    claimed: set[int] = set()
    linked = 0
    for tid in sorted(ordered):
        ns = ordered[tid]
        parent = ns[-1]
        end = int(parent.timepoint)
        # A track ending on the last frame has not vanished, it simply ran out of movie.
        if end >= last_tp:
            continue
        if any(getattr(n, "children_ids", None) for n in ns):
            continue
        pv = _vol(parent)
        if pv <= 0:
            continue
        pc = np.asarray(parent.centroid, dtype=float)

        near: list[tuple[float, int, Nucleus]] = []
        for cand_tid, first in newborns_at.get(end + 1, ()):
            if cand_tid == tid or cand_tid in claimed:
                continue
            dv = _vol(first)
            if dv <= 0:
                continue
            dist = float(np.linalg.norm((np.asarray(first.centroid, dtype=float) - pc) * scale))
            if dist <= max_daughter_dist_um:
                near.append((dv, cand_tid, first))
        if len(near) < 2:
            continue

        near.sort(key=lambda item: -item[0])
        (v_a, tid_a, nuc_a), (v_b, tid_b, nuc_b) = near[0], near[1]
        if (v_a + v_b) < conservation_min * pv or (v_a + v_b) > conservation_max * pv:
            continue
        if v_a / v_b > daughter_ratio_max:
            continue
        sep = float(
            np.linalg.norm((np.asarray(nuc_a.centroid, dtype=float) - np.asarray(nuc_b.centroid, dtype=float)) * scale)
        )
        if sep < separation_min_um or sep > separation_max_um:
            continue

        for daughter_tid, daughter in ((tid_a, nuc_a), (tid_b, nuc_b)):
            daughter.parent_id = tid
            daughter.parent_object_number = parent.label_id
            daughter.parent_image_number = parent.timepoint
            if getattr(parent, "children_ids", None) is None:
                parent.children_ids = []
            parent.children_ids.append(daughter_tid)
            claimed.add(daughter_tid)
        linked += 1
        logger.debug(
            "Division recovered: parent track %s (%.0f um3) ended at T%s -> daughters %s (%.0f) + %s (%.0f), "
            "conserving %.2fx, %.1f um apart",
            tid,
            pv,
            end,
            tid_a,
            v_a,
            tid_b,
            v_b,
            (v_a + v_b) / pv,
            sep,
        )

    if linked:
        logger.info("Recovered %d division(s) that had no lineage link at all", linked)
    return linked


#: How far a nucleus may appear to jump across one frame and still be relinked, when the
#: link is the ONLY one possible. Twice the tracker's own search radius on the AICS61
#: series; the reviewed break (156 -> 288 at T188) jumped 11.2 um against a 9.5 um radius.
RELINK_MAX_DIST_UM = 19.0
#: Volume ratio (new / old) a relinked nucleus must stay within.
RELINK_VOLUME_BAND = (0.7, 1.4)
#: Both ends must be nucleus-sized, as a share of the median detection. On the AICS61
#: series the rule's only sub-nuclear hit was a 33 -> 36 um3 piece of debris.
RELINK_MIN_MEDIAN_SHARE = 0.25


def link_unique_breaks(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
    max_dist_um: float = RELINK_MAX_DIST_UM,
    volume_band: tuple[float, float] = RELINK_VOLUME_BAND,
    min_median_share: float = RELINK_MIN_MEDIAN_SHARE,
) -> int:
    """Link a track that ends to the one newborn that must be its continuation.

    Reviewed on the AICS61 series: track 156 ran T109-T187 at ~1.5 um per frame, then its
    centroid jumped 11.2 um -- a shape change in the segmentation, not motion -- past the
    9.5 um search radius, and the same nucleus carried on from T188 as a new parentless
    track (288) for the rest of the series.

    Linked only when the pairing is MUTUALLY unique within ``max_dist_um``: the newborn is
    the only parentless track born the next frame near where the old one ended, and the
    old one is the only track that ended near where the newborn began. A division fails
    by construction (two newborns), and so does any crowded neighbourhood. Across the
    whole reviewed series this finds exactly one pair -- the reviewed one; the only two
    other mutually unique pairs carry 0.42-0.45 of the volume (a division whose second
    daughter fused with a bead) and the volume band refuses them.

    Writes a single-child lineage link and nothing else; the continuation merge folds it
    and relabels the masks. Returns the number of links written.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return 0
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)
    ordered = {int(t): sorted(ns, key=lambda n: int(n.timepoint)) for t, ns in tracks_dict.items() if ns}
    if not ordered:
        return 0
    first_tp = min(int(ns[0].timepoint) for ns in ordered.values())
    last_tp = max(int(ns[-1].timepoint) for ns in ordered.values())

    def _vol(n: Nucleus) -> float:
        v = float(getattr(n, "volume_um3", 0.0) or 0.0)
        return v if math.isfinite(v) and v > 0 else 0.0

    ends: dict[int, list[int]] = {}
    births: dict[int, list[int]] = {}
    for tid, ns in ordered.items():
        if int(ns[-1].timepoint) < last_tp and not any(getattr(n, "children_ids", None) for n in ns):
            ends.setdefault(int(ns[-1].timepoint), []).append(tid)
        if int(ns[0].timepoint) > first_tp and not any(getattr(n, "parent_id", None) for n in ns):
            births.setdefault(int(ns[0].timepoint), []).append(tid)

    def _dist(a: Nucleus, b: Nucleus) -> float:
        return float(
            np.linalg.norm((np.asarray(a.centroid, dtype=float) - np.asarray(b.centroid, dtype=float)) * scale)
        )

    all_volumes = [v for ns in ordered.values() for v in (_vol(n) for n in ns) if v > 0]
    floor = min_median_share * float(np.median(all_volumes)) if all_volumes else 0.0
    lo, hi = volume_band
    linked = 0
    for tp, enders in ends.items():
        newborns = births.get(tp + 1, [])
        for tid in enders:
            tail = ordered[tid][-1]
            near = [b for b in newborns if _dist(tail, ordered[b][0]) <= max_dist_um]
            if len(near) != 1:
                continue
            b = near[0]
            head = ordered[b][0]
            if any(q != tid and _dist(ordered[q][-1], head) <= max_dist_um for q in enders):
                continue
            tv, hv = _vol(tail), _vol(head)
            if tv <= 0 or tv < floor or hv < floor or not lo <= hv / tv <= hi:
                continue
            head.parent_id = tid
            head.parent_object_number = tail.label_id
            head.parent_image_number = tail.timepoint
            if getattr(tail, "children_ids", None) is None:
                tail.children_ids = []
            tail.children_ids.append(b)
            linked += 1
            logger.debug(
                "Break relinked: track %s ended at T%s (%.0f um3) -> %s born at T%s (%.0f um3), %.1f um away",
                tid,
                tp,
                tv,
                b,
                tp + 1,
                hv,
                _dist(tail, head),
            )
    if linked:
        logger.info("Relinked %d broken track(s) to their only possible continuation", linked)
    return linked


#: A nucleus the segmentation fused into a neighbour for a frame or two: its track ends, the
#: neighbour's volume jumps by exactly its volume, and it re-emerges beside the neighbour as
#: a new track. Reviewed on the AICS61 series: 134 ended at T136 (827 um3), 94 read 2359 and
#: 2362 against 1483 + 827 = 2310 over T137-T138, and 134 came back at T139 as a new track of
#: 825 um3, 8.8 um away. Tracker gap closing cannot bridge it -- the nucleus IS present, as
#: part of another label -- and the gap is past the continuation merge's reach.
MERGE_HIDDEN_MAX_FRAMES = 2
MERGE_HIDDEN_MAX_DIST_UM = 12.0
MERGE_HIDDEN_CONSERVATION = (0.85, 1.15)
MERGE_HIDDEN_HOST_RECOVERY = (0.75, 1.25)
#: A host that comes apart as a "division" must, like the vanished nucleus, have been a
#: nucleus for this many frames before the merge. A mitotic nucleus flickering between whole
#: and pieces fits the volumes exactly (AICS61 133 at T214-T219, whose 3-frame piece 360 it
#: "hid" before dividing into 372 + 374) and is refused only by this.
MERGE_HIDDEN_SPLIT_MIN_HISTORY = 5


def rejoin_merge_hidden_tracks(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
    max_frames: int = MERGE_HIDDEN_MAX_FRAMES,
    max_dist_um: float = MERGE_HIDDEN_MAX_DIST_UM,
    volume_band: tuple[float, float] = RELINK_VOLUME_BAND,
    conservation: tuple[float, float] = MERGE_HIDDEN_CONSERVATION,
    host_recovery: tuple[float, float] = MERGE_HIDDEN_HOST_RECOVERY,
    moved_timepoints: set[int] | None = None,
) -> dict[int, int]:
    """Give a nucleus that re-emerges from under a merge its old id back.

    Needs a host whose volume, on every hidden frame, is its own plus the vanished nucleus's
    (``conservation``) and returns to its own once the nucleus re-emerges
    (``host_recovery``), and a mutually unique end/birth pair. Dry run over the corrected
    AICS61 run: exactly the reviewed pair. Returns ``{born track id: old track id}``; the
    born track's detections are moved into the old one, so the masks must follow: their
    timepoints are added to ``moved_timepoints``.

    The host can come apart as a two-daughter "division" in the very frame the nucleus
    re-emerges: AICS61 480 hid under its neighbour 479 over T283-T284 (1307/1321 um3 against
    792 + 484) and came back at T285 as 489 (503 um3) beside 488 (780 um3), both linked as
    479's daughters. The daughter that recovers the host's own volume is then the host's
    continuation: the re-emerged daughter rejoins the vanished track and its sister is folded
    into the host, both returned in the remap.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return {}
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)
    ordered = {int(t): sorted(ns, key=lambda n: int(n.timepoint)) for t, ns in tracks_dict.items() if ns}
    if not ordered:
        return {}
    first_tp = min(int(ns[0].timepoint) for ns in ordered.values())
    last_tp = max(int(ns[-1].timepoint) for ns in ordered.values())
    at: dict[int, dict[int, Nucleus]] = {}
    for tid, ns in ordered.items():
        for n in ns:
            at.setdefault(int(n.timepoint), {})[tid] = n

    def vol(n: Nucleus) -> float:
        v = float(getattr(n, "volume_um3", 0.0) or 0.0)
        return v if math.isfinite(v) and v > 0 else 0.0

    def dist(a: Nucleus, b: Nucleus) -> float:
        return float(np.linalg.norm((np.asarray(a.centroid, float) - np.asarray(b.centroid, float)) * scale))

    ends = [
        t
        for t, ns in ordered.items()
        if int(ns[-1].timepoint) < last_tp and not any(getattr(n, "children_ids", None) for n in ns)
    ]

    def split_host(b: int) -> tuple[int, int] | None:
        """``(host, sister)`` when ``b`` is one of exactly two daughters its parent ended into."""
        p = getattr(ordered[b][0], "parent_id", None)
        if p is None or int(p) not in ordered or int(ordered[int(p)][-1].timepoint) != int(ordered[b][0].timepoint) - 1:
            return None
        kids = {int(c) for n in ordered[int(p)] for c in (getattr(n, "children_ids", None) or [])}
        sisters = [k for k in kids - {b} if k in ordered and ordered[k][0].timepoint == ordered[b][0].timepoint]
        return (int(p), sisters[0]) if b in kids and len(kids) == 2 and len(sisters) == 1 else None

    births = [
        t
        for t, ns in ordered.items()
        if int(ns[0].timepoint) > first_tp
        and (not any(getattr(n, "parent_id", None) for n in ns) or split_host(t) is not None)
    ]

    def hidden_under_host(e: int, b: int) -> bool:
        tail, head = ordered[e][-1], ordered[b][0]
        te, tb = int(tail.timepoint), int(head.timepoint)
        if not 2 <= tb - te <= max_frames + 1 or dist(tail, head) > max_dist_um:
            return False
        if vol(tail) <= 0 or not volume_band[0] <= vol(head) / vol(tail) <= volume_band[1]:
            return False
        split = split_host(b)
        if split and min(len(ordered[e]), sum(1 for n in ordered[split[0]] if int(n.timepoint) <= te)) < (
            MERGE_HIDDEN_SPLIT_MIN_HISTORY
        ):
            return False
        hosts = []
        for h, before in at[te].items():
            hidden = [at.get(tp, {}).get(h) for tp in range(te + 1, tb)]
            after = ordered[split[1]][0] if split and h == split[0] else at.get(tb, {}).get(h)
            if h == e or after is None or any(g is None for g in hidden) or vol(before) <= 0:
                continue
            if min(dist(g, tail) for g in hidden if g is not None) > max_dist_um:
                continue
            fused = vol(before) + vol(tail)
            if all(conservation[0] <= vol(g) / fused <= conservation[1] for g in hidden if g is not None) and (
                host_recovery[0] <= vol(after) / vol(before) <= host_recovery[1]
            ):
                hosts.append(h)
        return len(hosts) == 1 and (split is None or hosts[0] == split[0])

    pairs = [(e, b) for e in ends for b in births if hidden_under_host(e, b)]
    paired_births = {b for _, b in pairs}
    remap: dict[int, int] = {}

    def move(src: int, dst: int) -> list[Nucleus]:
        moved = tracks_dict.pop(src)
        for n in moved:
            n.track_id = dst
        for k in {int(c) for n in moved for c in (getattr(n, "children_ids", None) or [])}:
            for m in tracks_dict.get(k, ()):
                if getattr(m, "parent_id", None) == src:
                    m.parent_id = dst
        tracks_dict[dst] = sorted([*tracks_dict[dst], *moved], key=lambda n: int(n.timepoint))
        remap[src] = dst
        if moved_timepoints is not None:
            moved_timepoints.update(int(n.timepoint) for n in moved)
        return moved

    # In birth order, each end resolved to the track that holds it by then: a nucleus hidden
    # twice (134 -> 185 -> 200) is joined into 185 after 185 has already joined 134.
    for e, b in sorted(pairs, key=lambda p: int(ordered[p[1]][0].timepoint)):
        if sum(1 for x, _ in pairs if x == e) != 1 or sum(1 for _, y in pairs if y == b) != 1:
            continue
        split = split_host(b)
        if split is not None and split[1] in paired_births:
            continue
        while e in remap:
            e = remap[e]
        if split is not None:
            # Undo the host's false division: the sister is the host carrying on.
            host, sister = split
            while host in remap:
                host = remap[host]
            for n in tracks_dict[host]:
                n.children_ids = [c for c in (getattr(n, "children_ids", None) or []) if c not in (b, sister)]
            # Both are the host's daughters by construction; match either id the host has
            # held, since an earlier rejoin may already have renamed it.
            for n in (*tracks_dict[b], *tracks_dict[sister]):
                if getattr(n, "parent_id", None) in (split[0], host):
                    n.parent_id = None
            move(sister, host)
            logger.info(
                "T%d: host %s's split into %s + %s was the merge coming apart -- %s continues %s",
                int(ordered[b][0].timepoint),
                host,
                sister,
                b,
                sister,
                host,
            )
        te_last = max(int(n.timepoint) for n in tracks_dict[e])
        moved = move(b, e)
        # The frames it spent inside the host are not missing detections; the gap gate of
        # the quality filter must not count them (it deleted 480, a real daughter, for it).
        moved[0].hidden_before = int(moved[0].timepoint) - te_last - 1
        logger.info(
            "T%d: nucleus of track %s re-emerged from a merge as %s -- rejoined",
            int(moved[0].timepoint),
            e,
            b,
        )
    return remap


#: Two neighbours dividing in the same frame can have their daughters crossed: on AICS61 at
#: T182, 71 (719 um3) was linked to 271 and 268 while its own second daughter 269 was left
#: parentless, and 268 was 88's daughter -- 88 (906 um3, also mitotic) was carried on as a
#: plain continuation into its other daughter (474 um3). True sisters sit either side of
#: their parent: 71's real pair has its midpoint 2.3 um from 71 against 4.5 um for the
#: crossed one, and 88's continuation plus 268 conserve its volume (1.04x) with the
#: midpoint 3.8 um from it. Dry run over five runs of the series: this pair and no other.
SISTER_MIDPOINT_UM = 4.0
SISTER_IMPROVEMENT_UM = 1.5
SISTER_MAX_DIST_UM = 12.0
SISTER_CONSERVATION = (0.6, 1.4)
SISTER_MAX_DROP = 0.8


def repair_crossed_sisters(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
    next_track_id: int,
) -> list[tuple[int, int, int]]:
    """Give a division's stolen daughter back to the neighbour it came from.

    For a division P -> {A, X} at t, an ORPHAN newborn O at t makes a better sister pair
    with A (midpoint within ``SISTER_MIDPOINT_UM`` of P and ``SISTER_IMPROVEMENT_UM``
    closer than A + X), A + O conserve P, and exactly one other track Q, present at t-1
    and t, lost at least 20% of its volume at t and conserves it together with X, their
    midpoint within ``SISTER_MIDPOINT_UM`` of Q. Then P -> {A, O}, and Q is split at t
    into a daughter track that, with X, forms Q's division. Any of P's detections from t
    on (it cannot continue past its own division) become their own track. An orphan that
    two parents would both take goes to the one whose new pair centres closer on it.

    Returns the track moves ``[(old id, new id, from timepoint)]`` for the written masks.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return []
    vz = voxel_xy_um if voxel_z_um is None or not math.isfinite(voxel_z_um) or voxel_z_um <= 0 else voxel_z_um
    scale = np.asarray([vz, voxel_xy_um, voxel_xy_um], dtype=float)

    def pos(n: Nucleus) -> np.ndarray:
        return np.asarray(n.centroid, dtype=float) * scale

    def vol(n: Nucleus) -> float:
        v = float(getattr(n, "volume_um3", 0.0) or 0.0)
        return v if math.isfinite(v) and v > 0 else 0.0

    ordered = {int(t): sorted(ns, key=lambda n: int(n.timepoint)) for t, ns in tracks_dict.items() if ns}
    if not ordered:
        return []
    first_tp = min(int(ns[0].timepoint) for ns in ordered.values())
    at: dict[int, dict[int, Nucleus]] = {}
    for tid, ns in ordered.items():
        for n in ns:
            at.setdefault(int(n.timepoint), {})[tid] = n
    orphans = {
        tid for tid, ns in ordered.items() if int(ns[0].timepoint) > first_tp and not getattr(ns[0], "parent_id", None)
    }

    plans = []
    for p, ns in ordered.items():
        kids = sorted({int(k) for n in ns for k in (getattr(n, "children_ids", None) or [])})
        if len(kids) != 2 or any(k not in ordered for k in kids):
            continue
        t = min(int(ordered[k][0].timepoint) for k in kids)
        parent = at.get(t - 1, {}).get(p)
        if parent is None or vol(parent) <= 0:
            continue
        heads = {k: ordered[k][0] for k in kids}
        crossed = float(np.linalg.norm((pos(heads[kids[0]]) + pos(heads[kids[1]])) / 2 - pos(parent)))
        found = []
        for keep, stolen in ((kids[0], kids[1]), (kids[1], kids[0])):
            a, x = heads[keep], heads[stolen]
            for o in orphans:
                head = ordered[o][0]
                if int(head.timepoint) != t or np.linalg.norm(pos(head) - pos(parent)) > SISTER_MAX_DIST_UM:
                    continue
                mid = float(np.linalg.norm((pos(a) + pos(head)) / 2 - pos(parent)))
                if mid > SISTER_MIDPOINT_UM or mid > crossed - SISTER_IMPROVEMENT_UM:
                    continue
                if not SISTER_CONSERVATION[0] <= (vol(a) + vol(head)) / vol(parent) <= SISTER_CONSERVATION[1]:
                    continue
                claimers = []
                for q, before in at.get(t - 1, {}).items():
                    now = at.get(t, {}).get(q)
                    if q == p or now is None or vol(before) <= 0:
                        continue
                    if vol(now) / vol(before) > SISTER_MAX_DROP:
                        continue
                    if not SISTER_CONSERVATION[0] <= (vol(now) + vol(x)) / vol(before) <= SISTER_CONSERVATION[1]:
                        continue
                    if np.linalg.norm((pos(now) + pos(x)) / 2 - pos(before)) <= SISTER_MIDPOINT_UM:
                        claimers.append(q)
                if len(claimers) == 1:
                    found.append((mid, (t, p, keep, stolen, o, claimers[0])))
        if len(found) == 1:
            plans.append(found[0])

    # Two parents can each pair the same orphan with a daughter of theirs, and it can only be
    # one parent's: the pair that centres closer on its parent keeps it. An exact tie leaves
    # the orphan alone, so the choice never falls to the track numbering.
    rivals: dict[int, list[float]] = {}
    for mid, plan in plans:
        rivals.setdefault(plan[4], []).append(mid)
    chosen = [plan for mid, plan in plans if mid == min(rivals[plan[4]]) and rivals[plan[4]].count(mid) == 1]

    moves: list[tuple[int, int, int]] = []

    def split(tid: int, tp: int) -> int | None:
        nonlocal next_track_id
        head = [n for n in tracks_dict[tid] if int(n.timepoint) < tp]
        tail = [n for n in tracks_dict[tid] if int(n.timepoint) >= tp]
        if not head or not tail:
            return None
        new = next_track_id
        next_track_id += 1
        tracks_dict[tid], tracks_dict[new] = head, tail
        for n in tail:
            n.track_id = new
        tail[0].parent_id = None
        for k in {int(c) for n in tail for c in (getattr(n, "children_ids", None) or [])}:
            for m in tracks_dict.get(k, ()):
                if getattr(m, "parent_id", None) == tid:
                    m.parent_id = new
        moves.append((tid, new, tp))
        return new

    def adopt(parent: int, child: int) -> None:
        last = max(tracks_dict[parent], key=lambda n: int(n.timepoint))
        first = min(tracks_dict[child], key=lambda n: int(n.timepoint))
        first.parent_id = parent
        first.parent_object_number = last.label_id
        first.parent_image_number = last.timepoint
        last.children_ids = [*(getattr(last, "children_ids", None) or []), child]

    for t, p, keep, stolen, o, q in chosen:
        if o not in tracks_dict or stolen not in tracks_dict or q not in tracks_dict:
            continue
        daughter = split(q, t)  # first: nothing about P changes unless Q can be split
        if daughter is None:
            continue
        for n in tracks_dict[p]:
            if getattr(n, "children_ids", None):
                n.children_ids = [k for k in n.children_ids if k != stolen]
        split(p, t)  # anything P still held after its own division
        adopt(p, o)
        adopt(q, daughter)
        first = min(tracks_dict[stolen], key=lambda n: int(n.timepoint))
        first.parent_id = None
        adopt(q, stolen)
        logger.info(
            "T%d: crossed sisters -- track %s divides into %s + %s, track %s into %s + %s",
            t,
            p,
            keep,
            o,
            q,
            daughter,
            stolen,
        )
    return moves
