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

import bisect
import logging
import math
from collections import Counter
from collections.abc import Callable, Iterator
from operator import attrgetter
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.spatial import cKDTree

from bfs2.tracking.plausibility_gates import detections_are_markers, equivalent_radius
from bfs2.tracking.sparse_labels import as_sparse, overlap_pairs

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

    # Daughters are only nuclei the matcher left unexplained: each started its own track in
    # this frame and has no parent, and the mother's own track has ended. The two nearest nuclei
    # of any kind used to be taken. Re-tracking the Figure 5 lattice series (its 200 frames
    # rebuilt from the archived detections), 25 of the detector's 26 calls paired the mother's
    # own continuation with an established neighbour (a track 2-99 frames old), mostly one to five
    # frames before the real division. Of the 106 reviewed divisions, the sliding-window path
    # found 101 without the detector and 88 with it (106 -> 83 on the real masks), and the
    # per-frame path, where the detector runs today, found 82, against 97 with this rule.
    # A mother whose own track continues is still condensing, or is detect_division_by_splitting's case.
    newborn = {
        i
        for i, n in enumerate(curr_nuclei)
        if n.parent_id is None and len(track := tracks_dict.get(n.track_id, [])) == 1 and track[0] is n
    }
    continuing = {n.track_id for n in curr_nuclei if n.track_id is not None}

    # Pre-compute current-frame centroids for distance calculations
    curr_centroids = np.array([n.centroid for n in curr_nuclei], dtype=float)
    distance_gate = daughter_max_distance_factor * avg_diameter
    # Candidates near each parent come from a KD-tree over the scaled centroids (a superset of the
    # gate), then the same distances as before: measuring every parent against every nucleus was
    # quadratic in the frame's nuclei.
    scale = np.array([z_scale, 1.0, 1.0])
    curr_tree = cKDTree(curr_centroids * scale)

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
        if prev_n.children_ids or prev_n.track_id in continuing:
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
        reach = distance_gate * (1 + 1e-9) + 1e-9
        near = np.sort(np.asarray(curr_tree.query_ball_point(parent_centroid * scale, reach), dtype=np.intp))
        deltas = curr_centroids[near] - parent_centroid
        deltas[:, 0] *= z_scale  # Scale z-axis to physical units (anisotropy)
        distances = np.sqrt(np.sum(deltas**2, axis=1))

        # T10: candidates already claimed as daughters by an earlier parent in this pass are
        # dropped, so the same nucleus cannot be split off twice.
        within = (distances <= distance_gate) & np.array(
            [int(i) in newborn and int(i) not in claimed_daughters for i in near], dtype=bool
        )
        nearby_indices, distances = near[within], distances[within]
        if len(nearby_indices) < 2:
            continue

        # Sort by distance, take 2 closest
        sorted_nearby = nearby_indices[np.argsort(distances)]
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
#: Frames of the parent's own track (ending at its last frame) searched for the volume it
#: had before mitotic condensation. A mother compacts its chromatin in the frames before
#: anaphase, so its last-frame volume understates what the daughters split: on
#: Fluo-N3DH-CE 02, 82 of 140 true divisions left for this detector failed the one-frame
#: volume gates (daughters summed to a median 1.28x the last-frame mother, 1.99x at p95),
#: and 131 of 140 pass when the same gates are also allowed to use the peak of the last 3.
DIVISION_CONDENSATION_WINDOW = 3
#: The daughters' midpoint must lie within this many parent radii of where the parent was.
#: Daughters leave on opposite sides of the mother, so their midpoint stays on it; a
#: neighbour paired with another mother's daughter does not. On Fluo-N3DH-CE 02, 98.9% of
#: 352 true divisions centre within 1.0 radius (median 0.35), while the pairs this
#: detector wrongly accepted centred at a median of 1.5 radii.
DIVISION_CENTRING_MAX_RADII = 1.0
#: ...and the mother must project onto the segment joining the daughters, at least this
#: fraction of its length in from either end. Centring alone admits a continuation that
#: stayed where the mother was paired with another cell's daughter half a radius off to
#: one side -- the commonest false division left on Fluo-N3DH-CE. Measured on the 694
#: true divisions of CE 01+02 whose three nuclei are each one GT cell: the 1st percentile
#: is 0.064 (median 0.41), while 11 of the 45 false divisions sat below it.
DIVISION_BETWEEN_MIN = 0.06
#: Largest daughter/daughter volume ratio. Divisions are not all symmetric (the early
#: C. elegans P lineage is not): on the same 694 CE divisions the ratio has median 1.16,
#: p97.5 1.79 and p99 2.09, and 11 of them (1.6%) exceed the 2.0 this gate used to apply.
DIVISION_SISTER_RATIO_MAX = 2.09
#: How much worse (in assignment-cost units, where a link is accepted below 1.0) the link
#: from a neighbour to a newborn may be than the link it currently holds, for the newborn
#: to be relinked to it so that the nucleus it held can be tested as a second daughter.
#: The relink is only allowed where the assignment step was all but indifferent between
#: the two, which is exactly the geometry of a daughter taken by a neighbour: on CE 01+02
#: an unrestricted search found 12 true cases, 11 with a gap <= 0.10 (the 12th: 0.102),
#: against a median gap of 0.48 for the 1413 false ones that also passed every division
#: gate (66 of them <= 0.10). Scores are flat across 0.05-0.15; with no limit, the false
#: relinks outnumber the true ones and both sequences end below the unrelinked baseline.
DIVISION_RELINK_COST_MARGIN = 0.10
#: Neighbours one relink may move along a chain to free a daughter (see _relink_chains).
DIVISION_RELINK_DEPTH = 2
#: The strict volume gates (``drop_min`` 0.20, ``conservation_max`` 1.40) are tolerances for
#: noisy volumes. ``drop_min`` is lattice noise (a continuing track loses >30% in 0.6% of
#: frame pairs), and in a dense embryo the 1.40 ceiling is what picks the right mother:
#: raised to 2.0 everywhere, a continuing neighbour claimed another mother's daughter 8
#: times on Fluo-N3DH-CE 01+02 (fp_div 11->13 and 22->25, no division gained).
#:
#: Neither is a physical bound. Across the GT divisions of every CTC 3D training set that
#: has them (Fluo-N3DH-CE, -CHO, -SIM+, Fluo-C3DL-MDA231: 790 divisions, volumes from the
#: benchmark's detection masks) the daughters sum to more than 1.40x the mother in 15
#: (CE 10 of 707, SIM+ 2 of 77, CHO 2 of 5, MDA231 1 of 1); on SIM+ a daughter's size is
#: independent of its mother's (r = 0.22), so the two smallest mothers' daughters sum to
#: 1.64x and 1.71x. What does hold is that a daughter is no larger than its mother (786 of
#: 790), which bounds the sum at 2x (2 of 790 exceed it).
#:
#: So in a QUIET frame -- one whose own continuing nuclei lose less than ``drop_min``
#: (see DIVISION_NOISE_FLOOR_PERCENTILE) -- a continuing daughter that lost more than that
#: frame's noise floor is evidence of a split by itself, and the daughters may sum up to
#: this bound. Those explanations are resolved after every strict one, so they only
#: explain a newborn from nuclei no strict division claimed. A noisy frame (CE, CHO,
#: MDA231, whose continuing nuclei lose >10% in 8-18% of links) has no quiet gates at all.
DIVISION_QUIET_CONSERVATION_MAX = 2.0
#: Percentile of this frame's continuation volume losses (nuclei away from the edge of the
#: imaged volume) taken as its noise floor. Fluo-N3DH-SIM+: 0.00-0.04 per frame. p95 rather
#: than the max so one or two dividing mothers in the same frame cannot lift the floor to
#: their own drop.
DIVISION_NOISE_FLOOR_PERCENTILE = 95.0
#: ...and a p95 is only an estimate from at least 1 / (1 - 0.95) = 20 losses: below that it
#: is the frame's largest loss or an interpolation towards it, so a frame of a dozen cells
#: reads "quiet" whenever none of its few links happened to hit the tail. CTC DIC-C2DH-HeLa
#: (13 cells a frame) loses >20% of its area in 3.7% of GT links and its pooled p95 is
#: 0.16-0.18, yet single frames reported floors of 0.083-0.096 and the quiet gates rewired
#: two cells entering beside a mother into her daughters. Borrowing just enough earlier
#: frames to reach 20 losses was not enough either: the p95 of 20 is their second-largest,
#: still 0.10-0.13 there, and two more entering cells were rewired. So a frame with fewer
#: losses than this takes the p95 of every continuation loss in the series so far -- the
#: acquisition's noise, which a few cells can only sample -- and a series too short to have
#: 20 has no quiet gates yet.
DIVISION_NOISE_FLOOR_MIN_SAMPLES = 20
#: Two daughters carry the mother's DNA and no more, so their summed signal above background
#: cannot exceed the most she had over her last ``condensation_window`` frames by more than
#: this acquisition's own frame-to-frame signal noise: the ``DIVISION_SIGNAL_CEILING_PERCENTILE``
#: of the ratio s(t)/s(t-1) over every continuation linked so far. A pair that exceeds it is
#: a mother plus a neighbour. Measured on every CTC development sequence with divisions (GT
#: continuation ratios per sequence; 2353 true divisions and 6536 GT-derived false candidates
#: on the benchmark detections), among candidates every other gate accepts it refuses
#: 34 of 214 false and 0 of 901 true on PhC-C2DL-PSC, 7 of 20 false and 2 of 277 true on
#: Fluo-N2DL-HeLa, 2 of 143 false and 0 of 656 true on Fluo-N3DH-CE, and nothing on the rest.
#: Against the mother's LAST frame instead it refused 25 true CE divisions: a mother's signal
#: dips in her last frame. Where the signal is noise (DIC, brightfield: continuation p99.5 of
#: 18-64x) the ceiling is out of reach by itself, and without an image there is no signal.
#: Not applied to the assignment step's own mitosis call (``swap_if_better``): refusing there
#: cost PhC-C2DL-PSC 02 more true divisions than false ones (CLB 0.9524 -> 0.9505).
DIVISION_SIGNAL_CEILING_PERCENTILE = 99.5
#: ...estimated only once the series has linked this many continuations.
DIVISION_SIGNAL_CEILING_MIN_SAMPLES = 200


def _division_signal_ceiling(signal_ratios: list[float]) -> float | None:
    """Most signal two daughters may carry, as a multiple of their mother's; None until the
    series has enough continuations to say (see DIVISION_SIGNAL_CEILING_PERCENTILE)."""
    if len(signal_ratios) < DIVISION_SIGNAL_CEILING_MIN_SAMPLES:
        return None
    return float(np.percentile(signal_ratios, DIVISION_SIGNAL_CEILING_PERCENTILE))


def _exceeds_signal_ceiling(
    mother_history: list[Nucleus], daughters: tuple[Nucleus, Nucleus], ceiling: float | None
) -> float | None:
    """The daughters' summed signal over the most their mother had in ``mother_history``,
    when it exceeds ``ceiling``; None when it does not or any signal is missing."""
    if ceiling is None:
        return None
    s_pair = [_signal_above_background(n) for n in daughters]
    s_mother = max((x for x in map(_signal_above_background, mother_history) if x), default=None)
    if not (s_mother and s_pair[0] and s_pair[1]):
        return None
    ratio = (s_pair[0] + s_pair[1]) / s_mother
    return ratio if ratio > ceiling else None


def _continuation_losses(nuclei: list[Nucleus], prev_by_track: dict) -> list[float]:
    """Fractional size loss of each continuation away from the edge of the imaged volume."""
    return [
        (p.area - n.area) / p.area
        for n in nuclei
        if (p := prev_by_track[n.track_id]).area
        and n.area
        and not getattr(n, "touches_border", False)
        and not getattr(p, "touches_border", False)
    ]


def _link_losses(ordered: list[Nucleus], times: list[int], losses: list[float]) -> None:
    """Append the frame links of the time-ordered ``ordered`` to ``(times, losses)``: each loss
    (see ``_continuation_losses``) keyed by the timepoint of the link's later nucleus."""
    for p, n in zip(ordered, ordered[1:], strict=False):
        if n.timepoint == p.timepoint + 1:
            for loss in _continuation_losses([n], {n.track_id: p}):
                times.append(n.timepoint)
                losses.append(loss)


class _TrackLinks:
    """One track's members (held, so their ids cannot be reused), in time order, and its links."""

    __slots__ = ("ids", "ordered", "times", "losses")

    def __init__(self, track: list[Nucleus]) -> None:
        self.ids = tuple(map(id, track))
        self.ordered = sorted(track, key=attrgetter("timepoint"))
        self.times: list[int] = []
        self.losses: list[float] = []
        _link_losses(self.ordered, self.times, self.losses)

    def extended(self, track: list[Nucleus], ids: tuple[int, ...]) -> _TrackLinks | None:
        """This entry grown by the members appended to ``track`` since, or None if it changed otherwise.

        Appended members no earlier than every held one sort after them (the sort is stable), so
        the time order and the links are this entry's plus those the new members add.
        """
        n = len(self.ids)
        if len(ids) <= n or ids[:n] != self.ids:
            return None
        added = sorted(track[n:], key=attrgetter("timepoint"))
        if self.ordered and added[0].timepoint < self.ordered[-1].timepoint:
            return None
        grown = object.__new__(_TrackLinks)
        grown.ids = ids
        grown.times, grown.losses = list(self.times), list(self.losses)
        _link_losses(self.ordered[-1:] + added, grown.times, grown.losses)
        grown.ordered = self.ordered + added
        return grown


class EarlierLosses:
    """``_earlier_losses`` with each track's links remembered between calls.

    The quiet-frame noise floor falls back to every earlier link of the series on a frame with
    few continuations, which re-sorted every track on every frame: O(detections so far) of
    Python per frame, the largest term that grew with series length on a few-cell sequence.
    A nucleus's size and border flag never change once it is extracted, so a track's links
    depend only on its members: an unchanged track is served from the cache, one that only
    gained later members adds their links, anything else is recomputed. The result is
    identical, in the same order.
    """

    def __init__(self) -> None:
        self._tracks: dict[int, _TrackLinks] = {}

    def __call__(self, tracks_dict: dict[int, list[Nucleus]], timepoint: int) -> list[float]:
        cache: dict[int, _TrackLinks] = {}
        losses: list[float] = []
        for key, track in tracks_dict.items():
            ids = tuple(map(id, track))
            entry = self._tracks.get(key)
            if entry is None or entry.ids != ids:
                entry = (entry.extended(track, ids) if entry is not None else None) or _TrackLinks(track)
            cache[key] = entry
            losses.extend(entry.losses[: bisect.bisect_left(entry.times, timepoint)])
        self._tracks = cache
        return losses


def _earlier_losses(tracks_dict: dict[int, list[Nucleus]], timepoint: int) -> list[float]:
    """Continuation losses of every frame link before ``timepoint``."""
    return EarlierLosses()(tracks_dict, timepoint)


#: A division whose GEOMETRY alone is textbook -- the daughters' midpoint within this many
#: radii of the mother's last position, and the mother at least ``..._BETWEEN_MIN`` of the
#: daughter axis in from either end, i.e. in its middle 40% -- is accepted even when the
#: daughters' sizes fail the volume or sister-ratio gates, provided the continuing daughter
#: kept at least ``1 - drop_max`` of the mother and the pair stays under ``conservation_max``.
#: Size is the noisiest of the division cues: a
#: daughter out of the focal plane, a simulator that seeds daughters small and grows them,
#: or a segmentation that splits a daughter unevenly. Position is not. Measured on every
#: CTC development sequence with divisions (2353 true divisions and 6536 false candidates
#: pairing a continuing cell with a neighbour's daughter or a newborn, all on the silver-truth
#: detections the tracker is benchmarked on): 0.28 radii is the median centring of true
#: divisions (false candidates: 1.02) and 0.40 the median ``between`` (false: 0.04). Of the
#: candidates the size gates refuse, 8 true (6 on Fluo-N2DH-SIM+, 2 on Fluo-N2DL-HeLa) and
#: 0 false ones pass these two thresholds with the drop and conservation-ceiling checks.
#: Centring is the binding one: 0.35 radii admits the first false candidate. The count does
#: not move for ``between`` anywhere in 0.2-0.35; 0.3 keeps it below the 0.40 median.
#: Resolved after every size-based explanation, so it only explains a newborn that nothing
#: else claimed.
#:
#: The continuing daughter need not have LOST volume: what refuses a neighbour that stayed
#: put is that she stayed put, so both daughters must have left the mother's position by
#: ``..._DEPARTURE_MIN`` of her radius. A drop test refused divisions whose continuing
#: daughter segments larger than her mother (Fluo-N2DH-SIM+ 02 T28: 1154 px -> 1426 + 242 px,
#: centred 0.22 radii, 0.43 in from the end). Measured on the GT of every 2D development
#: sequence (1576 true divisions; false candidates pair a continuing cell with every newborn
#: within three of her radii): the nearer daughter departs >= 0.28 radii in 95% of true
#: divisions. Among the candidates the size gates refuse, these thresholds pass 8 true and 1
#: false with the drop test, and 29 true (PhC-C2DL-PSC 21, Fluo-N2DH-SIM+ 6, Fluo-N2DL-HeLa 2)
#: and 5 false (PhC-C2DL-PSC 4, BF-C2DL-MuSC 1) with the departure test instead, none of
#: either departing less than 0.40. The conservation ceiling stays: lifted to 2.0 it adds 3
#: true and 19 false (16 on BF-C2DL-HSC).
DIVISION_GEOMETRY_ONLY_CENTRING_MAX_RADII = 0.3
DIVISION_GEOMETRY_ONLY_BETWEEN_MIN = 0.3
DIVISION_GEOMETRY_ONLY_DEPARTURE_MIN = 0.3

#: Division gates for marker detections (``plausibility_gates.detections_are_markers``),
#: measured on the 120 two-daughter GT divisions of the marker sequences Fluo-N3DL-TRIC
#: 01/02 and Fluo-C2DL-Huh7 01/02 (marker centroids, z scaled, daughters' first frame):
#:
#: * sisters are born next to each other: in all 120 one sister is the other's nearest
#:   neighbour (both ways in 95%), and they are closer together than the frame's median
#:   nearest-neighbour spacing (at most 0.82x of it);
#: * the daughters' midpoint lies within this many half-separations of where the mother
#:   was: median 0.38, p95 0.88, max 1.73. It is the size-free form of the parent-radius
#:   centring gate; held at 1.0 it refused 5 of the 120, and the mother's marker lies
#:   outside the segment joining the daughters in 3, so ``between_min`` is not applied;
#: * both sisters leave the mother's position: the nearer one is at least
#:   ``MARKER_DAUGHTER_DEPARTURE_MIN`` half-separations from where she was (observed min
#:   0.24, p5 0.54, median 0.89). A continuation that has not moved beside an adjacent
#:   newborn is a still cell next to one that appeared, which the centring gate alone
#:   passes at exactly 1.0 half-separations.
#:
#: Competing explanations are ranked by the sisters' separation. Ranked by centring, a
#: real daughter went to a neighbour whose continuation happened to be her nearest cell
#: (TRIC 01: 31.8 px from that neighbour against 7.8 px from her sister).
MARKER_CENTRING_MAX_HALF_SEPARATIONS = 2.0
MARKER_DAUGHTER_DEPARTURE_MIN = 0.2

#: The same gates for nuclei segmented in a single plane (2D recordings), where every
#: size is a pixel AREA. Each constant above was set at the 1st or 99th percentile of
#: true 3D divisions; these are the same percentiles of the 1504 true divisions of the
#: CTC 2D development sequences (BF-C2DL-HSC, Fluo-N2DH-SIM+, Fluo-N2DL-HeLa,
#: PhC-C2DL-PSC; both sequences each), measured on the silver-truth detections the
#: tracker is benchmarked on. Gates whose 2D percentile matched the 3D value keep it:
#: conservation floor (p1 0.59), drop ceiling (p99 0.79), centring (p99 1.07 radii).
#:
#: * ``conservation_max``: area is not conserved at division. A rounded mitotic cell's
#:   area scales as volume^(2/3), so two daughters holding 1.4x the mother's volume (the
#:   3D ceiling) cover 2^(1/3) * 1.4^(2/3) = 1.58x its area; measured p99: 1.59.
#: * ``parent_volume_max_ratio``: a G2 nucleus in 2D spans up to 2.16x the frame median
#:   area (p99; p95 1.71), so the 3D 1.75x ceiling refused 5% of true mothers. In 2D a
#:   two-nucleus merge (2.0x) overlaps true mothers and area alone cannot separate them.
#: * ``sister_ratio_max``: daughter/daughter AREA ratio, p99 2.87.
#: * ``daughter_balance_min``: the same p99 as a smaller/larger balance (1 / 2.87). The 3D
#:   floor (DIVISION_DAUGHTER_BALANCE_MIN) is a VOLUME balance and does not carry over: an
#:   area balance is the volume balance to the 2/3, so 0.40 of volume is 0.54 of area, which
#:   would refuse more than 1% of the true 2D divisions measured here.
#: * ``between_min``: on BF-C2DL-HSC 02, 19% of true mothers sit just beyond one
#:   daughter along the daughter axis; pooled p1 is -0.067 of the axis length.
PLANAR_DIVISION_GATES: dict[str, float] = {
    "conservation_max": 1.6,
    "parent_volume_max_ratio": 2.16,
    "sister_ratio_max": 2.87,
    "daughter_balance_min": 1 / 2.87,
    "between_min": -0.067,
}


#: Image evidence against a division, for the one case the masks cannot settle: the pieces
#: pass every size and geometry gate, yet the larger one kept most of the mother. The false
#: divisions left after those gates are mostly a mother that simply continued plus a
#: neighbour or a cell entering beside her taken as the second daughter (false
#: divisions on the CTC development sequences: 103 of 133, besides 104 mistimed real ones;
#: e.g. Fluo-C2DL-MSC 01 T27, DIC-C2DH-HeLa 01 T74, Fluo-C3DH-H157 02 T52).
#: Seven mask cues do not separate them from true divisions. The raw image does: over the
#: mother's footprint, the image of a cell that continued correlates with the next frame as
#: well as any continuing cell's does, while a dividing cell's pixels reorganise (rounding,
#: furrow, two daughters). Pearson r over the mother's footprint between her frame and the
#: next, measured per sequence against the same r of ordinary GT continuation links:
#: true divisions sit far below the links (Fluo-N2DL-HeLa median -0.2 vs 0.74, PhC-C2DL-PSC
#: 0.62 vs 0.94, Fluo-N3DH-CE and SIM+ likewise) while these false ones sit among them.
#: ROC AUC (false above true) 0.73-0.98 on fluorescence and phase contrast; it carries no
#: information in DIC and brightfield, where frame-to-frame pixel correlation of a
#: continuing cell is itself ~0 (links' median r 0.02-0.34), and there the rule below
#: rarely fires. Alone it costs too many true divisions (at the links' median it refuses
#: 98 true for 23 false), so it only decides where the masks are weakest:
#:
#: * the larger piece lost less than DIVISION_WEAK_DROP of the mother (her peak over the
#:   condensation window) -- the weakest 3.3% of 2,061 true divisions, but 32 of the 103
#:   mother-continued false ones; and
#: * her footprint's r is at or above the DIVISION_IMAGE_LINK_PERCENTILE of the series'
#:   continuation links so far.
#:
#: Pooled over the development sequences that rule refuses 8 true divisions and 17 of the
#: mother-continued false ones (and 14 mistimed ones within 2 frames of a true division).
DIVISION_WEAK_DROP = 0.25
DIVISION_IMAGE_LINK_PERCENTILE = 25.0
#: The links' percentile is only estimated from this many correlations (see
#: DIVISION_NOISE_FLOOR_MIN_SAMPLES); before that the image evidence is not used.
DIVISION_IMAGE_MIN_LINKS = 20


#: A daughter cut by the lateral (x/y) image border covers at least this fraction of her mother's
#: footprint in the frame before (the matcher's ``min_overlap_fraction``: less is no overlap).
#: Pooled over the 2498 GT divisions of every CTC development sequence (silver-truth detections
#: where the dataset has them, GT masks otherwise), the 17 daughters touching the border in x or
#: y all overlap the mother by 13.5% or more. Not the z faces: a nucleus moving into the stack in
#: z can appear beside its mother (Fluo-N3DL-TRIC 02 T30, overlap 0). The border-cut "daughters"
#: of false divisions BFS made on
#: DIC-C2DH-HeLa (01 T58, T74, T83; 02 T25) and Fluo-N2DL-HeLa (01 T63; 02 T9, T21) overlap her
#: by at most 1.1%: cells entering the field beside a mother, most of them one frame before her
#: real division.
DAUGHTER_ENTERING_OVERLAP_MAX = 0.05


class LateralBorderVoxels:
    """The voxels of every label of a frame that touches its x/y border, found once for the frame.

    ``daughter_enters_field`` needs a border-cut daughter's voxels, and selecting them out of the
    whole frame's foreground for each candidate daughter made the division checks grow with
    candidates x foreground. Built on first use; ``voxels(label)`` is ``idx[labels == label]``
    (ascending) for a label with a voxel on the x/y border, None for any other.
    """

    def __init__(self, mask) -> None:
        self.mask = as_sparse(mask)
        self._labels: np.ndarray | None = None
        self._groups: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _build(self) -> None:
        sp = self.mask
        ny, nx = sp.shape[-2], sp.shape[-1]
        idx = sp.idx.astype(np.int64, copy=False)
        y, x = (idx // nx) % ny, idx % nx
        on_border = (y == 0) | (y == ny - 1) | (x == 0) | (x == nx - 1)
        self._labels = np.unique(sp.labels[on_border])
        keep = np.isin(sp.labels, self._labels)
        labels, own = sp.labels[keep], sp.idx[keep]
        order = np.argsort(labels, kind="stable")  # stable: each label's voxels stay ascending
        labels, own = labels[order], own[order]
        firsts = np.searchsorted(labels, self._labels, side="left")
        lasts = np.searchsorted(labels, self._labels, side="right")
        self._groups = (own, firsts, lasts)

    def voxels(self, label: int) -> np.ndarray | None:
        if self._groups is None:
            self._build()
        assert self._labels is not None and self._groups is not None
        k = int(np.searchsorted(self._labels, label))
        if k == self._labels.size or self._labels[k] != label:
            return None
        own, firsts, lasts = self._groups
        return own[firsts[k] : lasts[k]]


def daughter_enters_field(
    mother: Nucleus, daughter: Nucleus, prev_mask, curr_mask, lateral: LateralBorderVoxels | None = None
) -> bool:
    """True when ``daughter`` is cut by the x/y image border and covers none of ``mother``'s previous footprint.

    See DAUGHTER_ENTERING_OVERLAP_MAX. ``prev_mask``/``curr_mask`` are the label images of the
    mother's frame and the daughter's, dense or as ``SparseLabels``; ``lateral``, when given, is
    ``LateralBorderVoxels(curr_mask)``, shared by every candidate of the frame.
    """
    if not getattr(daughter, "touches_border", False):
        return False
    prev, curr = as_sparse(prev_mask), as_sparse(curr_mask)
    if lateral is not None:
        own = lateral.voxels(daughter.label_id)
        if own is None:
            return False  # no voxel on the x/y border (or none at all)
        size = int(own.size)
    else:
        own = curr.idx[curr.labels == daughter.label_id]
        size = int(own.size)
        if not size:
            return False
        y, x = np.unravel_index(own, curr.shape)[-2:]
        if not ((y == 0) | (y == curr.shape[-2] - 1) | (x == 0) | (x == curr.shape[-1] - 1)).any():
            return False
    under, _ = overlap_pairs(prev.idx, prev.labels, own, own, np)
    inside = int(np.count_nonzero(under == mother.label_id))
    return inside < DAUGHTER_ENTERING_OVERLAP_MAX * size


def footprint_values(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    """``image`` on ``mask``'s foreground, in its own dtype and C order: the half of a footprint
    correlation that a frame contributes as the EARLIER frame (see ``footprint_correlations``).

    Kept instead of the frame itself, so a tracker that has read the next frame's image no longer
    needs this one's: on the lattice series the foreground is ~6% of a 1.4 GB frame.
    """
    return np.asarray(image).reshape(mask.shape)[mask > 0]


def _correlations_from_sums(n, sa, sb, saa, sbb, sab) -> dict[int, float]:
    """Pearson r per label from its voxel count and the five float64 sums (index = label)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sab - sa * sb / n
        var = (saa - sa * sa / n) * (sbb - sb * sb / n)
        r = cov / np.sqrt(var)
    return {int(lab): float(r[lab]) for lab in np.flatnonzero(n > 1) if np.isfinite(r[lab]) and var[lab] > 0}


def footprint_correlations_from_values(prev_mask, prev_values: np.ndarray, curr_values: np.ndarray) -> dict[int, float]:
    """``footprint_correlations`` from both images on ``prev_mask``'s foreground (dense or ``SparseLabels``).

    ``prev_values`` is ``footprint_values(prev_mask, prev_image)`` and ``curr_values`` the next
    frame's image at the same voxels, in the same order.
    """
    labels = as_sparse(prev_mask).labels.astype(np.int64)
    if not labels.size:
        return {}
    # Select, then widen: casting the whole frame to float64 first costs 8 bytes a voxel of the
    # full volume (11 GB for a lattice frame) for the same values in the same order.
    a = np.asarray(prev_values).astype(np.float64)
    b = np.asarray(curr_values).astype(np.float64)
    size = int(labels.max()) + 1
    n = np.bincount(labels, minlength=size).astype(np.float64)
    sa, sb = np.bincount(labels, a, size), np.bincount(labels, b, size)
    saa, sbb, sab = np.bincount(labels, a * a, size), np.bincount(labels, b * b, size), np.bincount(labels, a * b, size)
    return _correlations_from_sums(n, sa, sb, saa, sbb, sab)


#: float64 represents every integer below this exactly, so a sum of integer-valued terms whose
#: every partial sum stays below it is the exact integer whatever order it is added in.
_EXACT_FLOAT64_INT = 2**53


def footprint_correlations_on_device(
    labels, a, b, xp, *, upload=None, block: int | None = None
) -> dict[int, float] | None:
    """``footprint_correlations`` from device arrays of the footprint voxels, or None when not exact.

    ``labels``, ``a``, ``b``: the earlier frame's label, and both frames' intensity, of every
    foreground voxel of the earlier frame. The GPU's bincount adds in no fixed order, so it
    only stands in for the CPU's sequential sums when both are exact: integer intensities
    whose largest possible partial sum -- a label's voxel count times the largest squared
    magnitude -- is below 2**53. Otherwise (float images, or sums that large) returns None
    and the caller computes on the CPU.

    With ``upload`` (host to ``xp``) the three arrays are host arrays and go to the device
    ``block`` voxels at a time; exact integer sums of the blocks add up to the whole one.
    """
    if not labels.size:
        return {}
    if a.dtype.kind not in "ui" or b.dtype.kind not in "ui":
        return None
    if upload is None:
        upload, block = (lambda x: x), labels.size
    block = max(1, block or labels.size)
    spans = [(i, min(i + block, labels.size)) for i in range(0, labels.size, block)]
    size = int(labels.max()) + 1
    counts = xp.zeros(size, dtype=xp.int64)
    peak = 0
    for i, j in spans:
        counts += xp.bincount(upload(labels[i:j]).astype(xp.int64), minlength=size)
        for x in (a, b):
            peak = max(peak, int(xp.abs(upload(x[i:j]).astype(xp.int64)).max()))
    if int(counts.max()) * peak * peak >= _EXACT_FLOAT64_INT:
        return None
    sums = [xp.zeros(size, dtype=xp.float64) for _ in range(5)]
    for i, j in spans:
        lab = upload(labels[i:j]).astype(xp.int64)
        a64, b64 = upload(a[i:j]).astype(xp.float64), upload(b[i:j]).astype(xp.float64)
        sums[0] += xp.bincount(lab, a64, size)
        sums[1] += xp.bincount(lab, b64, size)
        # One product at a time: building the three squares/cross products up front held three more
        # float64 copies of the footprint (the image evidence's device peak, 3.7 GB on a lattice frame).
        for k, (x, y) in enumerate(((a64, a64), (b64, b64), (a64, b64)), start=2):
            product = x * y
            sums[k] += xp.bincount(lab, product, size)
            del product
        del lab, a64, b64

    def host(x):
        return x.get() if hasattr(x, "get") else np.asarray(x)

    return _correlations_from_sums(host(counts).astype(np.float64), *(host(x) for x in sums))


def footprint_correlations(prev_mask: np.ndarray, prev_image: np.ndarray, curr_image: np.ndarray) -> dict[int, float]:
    """Pearson r, per label of ``prev_mask``, between the two images over that label's footprint.

    Labels whose footprint is flat in either image (r undefined) are left out.
    """
    return footprint_correlations_from_values(
        prev_mask, footprint_values(prev_mask, prev_image), footprint_values(prev_mask, curr_image)
    )


def image_refutes_division(
    parent: Nucleus,
    daughters: tuple[Nucleus, Nucleus],
    tracks_dict: dict[int, list[Nucleus]],
    parent_r: dict[int, float],
    link_r: list[float],
    condensation_window: int = DIVISION_CONDENSATION_WINDOW,
    *,
    link_threshold: float | None = None,
) -> bool:
    """True when the image says ``parent`` continued rather than divided; see DIVISION_WEAK_DROP.

    ``parent_r`` maps the parent frame's labels to their footprint correlation with the next
    frame (``footprint_correlations``), ``link_r`` holds the same correlation for the series'
    continuation links so far. Without enough of either there is no image evidence: False.
    ``link_threshold``: ``link_r``'s DIVISION_IMAGE_LINK_PERCENTILE when the caller already has
    it -- every candidate division of a frame tests against the same links, and taking the
    percentile of the whole series' links once per candidate grew with nuclei x links.
    """
    r = parent_r.get(parent.label_id)
    if r is None or len(link_r) < DIVISION_IMAGE_MIN_LINKS:
        return False
    history = [
        n
        for n in tracks_dict.get(parent.track_id, ())
        if parent.timepoint - condensation_window < n.timepoint <= parent.timepoint
    ]
    peak = max([parent.area, *(n.area for n in history)])
    if not peak or 1.0 - max(d.area for d in daughters) / peak >= DIVISION_WEAK_DROP:
        return False
    if link_threshold is None:
        link_threshold = float(np.percentile(link_r, DIVISION_IMAGE_LINK_PERCENTILE))
    return r >= link_threshold


def _signal_above_background(n: Nucleus) -> float | None:
    """Integrated intensity above the frame's background, None without intensity data or when not positive."""
    if n.intensity_mean is None or n.intensity_background is None:
        return None
    signal = n.area * (n.intensity_mean - n.intensity_background)
    return signal if signal > 0 else None


def repair_terminal_merge_daughters(tracks: dict, candidates: set[int], *, search_radius: float, z_scale: float) -> int:
    """Replace a bright neighbour only when a merge-hidden daughter passes division gates.

    This is restricted to an orphan born alongside an already linked sister and
    then merging into the other assigned daughter. Integrated fluorescence must
    refute that assigned pair and support the replacement; geometry alone cannot
    choose among these adjacent nuclei. Ambiguous competing replacements abstain.
    """
    from copy import deepcopy

    first = {tid: min(rows, key=lambda n: n.timepoint) for tid, rows in tracks.items() if rows}
    proposals = []
    for tid in sorted(candidates):
        daughter = first.get(tid)
        if daughter is None or daughter.parent_id is not None or daughter.planar:
            continue
        evidence = getattr(max(tracks[tid], key=lambda n: n.timepoint), "terminal_merge", None)
        if not evidence or evidence["observed_timepoint"] != daughter.timepoint:
            continue
        hosts = [
            n
            for n in first.values()
            if n.timepoint == daughter.timepoint and n.label_id == evidence["host_previous_object_id"]
        ]
        if len(hosts) != 1 or hosts[0].parent_id not in tracks:
            continue
        host = hosts[0]
        parent_id = host.parent_id
        mother = max(tracks[parent_id], key=lambda n: n.timepoint)
        children = mother.children_ids
        if len(children) != 2 or host.track_id not in children or mother.timepoint != daughter.timepoint - 1:
            continue
        sister_id = next(t for t in children if t != host.track_id)
        sister = first.get(sister_id)
        if sister is None or sister.timepoint != daughter.timepoint or sister.parent_id != parent_id:
            continue
        signals = [_signal_above_background(n) for n in (host, sister, daughter)]
        sh, ss, sd = signals
        if sh is None or ss is None or sd is None:
            continue
        if (
            max(sh, ss) / min(sh, ss) <= DIVISION_SISTER_RATIO_MAX
            or max(sd, ss) / min(sd, ss) > DIVISION_SISTER_RATIO_MAX
        ):
            continue
        # Reuse the normal image, volume and geometry gates on an isolated proposal.
        history, cont, newborn = deepcopy((sorted(tracks[parent_id], key=lambda n: n.timepoint), sister, daughter))
        cont.track_id = parent_id
        cont.parent_id = None
        for n in history:
            n.children_ids = []
        local = {parent_id: [*history, cont], tid: [newborn]}
        detected = detect_division_by_splitting(
            [history[-1]],
            [cont, newborn],
            local,
            {},
            [max(tracks) + 1],
            search_radius=search_radius,
            z_scale=z_scale,
        )
        if detected == 1 and cont.parent_id == parent_id and newborn.parent_id == parent_id:
            proposals.append((mother, host, daughter))
    repaired = 0
    for mother, host, daughter in proposals:
        if sum(m.track_id == mother.track_id for m, _, _ in proposals) != 1:
            continue
        mother.children_ids = [daughter.track_id if t == host.track_id else t for t in mother.children_ids]
        host.parent_id = host.parent_object_number = host.parent_image_number = None
        daughter.parent_id = mother.track_id
        daughter.parent_object_number = mother.label_id
        daughter.parent_image_number = mother.timepoint
        daughter.terminal_merge["parent_repair"] = {
            "parent_object_id": mother.label_id,
            "displaced_object_id": host.label_id,
        }
        logger.info(
            "T%s: merge-hidden daughter label %s replaces label %s for parent label %s using fluorescence balance",
            daughter.timepoint,
            daughter.label_id,
            host.label_id,
            mother.label_id,
        )
        repaired += 1
    return repaired


def _division_geometry(mother: Nucleus, cont: Nucleus, newborn: Nucleus, z_scale: float) -> tuple[float, float]:
    """``(centring, along)`` of a candidate division: how far the daughters' midpoint lies
    from ``mother`` (z-scaled pixels), and where ``mother`` projects onto the axis from
    ``cont`` (0) to ``newborn`` (1)."""
    mid = (np.asarray(cont.centroid, dtype=float) + np.asarray(newborn.centroid, dtype=float)) / 2
    off = mid - np.asarray(mother.centroid, dtype=float)
    off[0] *= z_scale
    axis = np.asarray(newborn.centroid, dtype=float) - np.asarray(cont.centroid, dtype=float)
    to_mother = np.asarray(mother.centroid, dtype=float) - np.asarray(cont.centroid, dtype=float)
    axis[0] *= z_scale
    to_mother[0] *= z_scale
    length2 = float(np.dot(axis, axis))
    along = float(np.dot(to_mother, axis)) / length2 if length2 > 0 else 0.0
    return float(np.sqrt(np.dot(off, off))), along


def _relink_chains(
    newborn: Nucleus,
    continuations: list[Nucleus],
    prev_by_track: dict,
    link_cost: Callable[[Nucleus, Nucleus], float | None],
    reach: float,
    margin: float,
    depth: int,
    separation: Callable[[Nucleus, Nucleus], float],
    near: Callable[[Nucleus, float], list[Nucleus]] | None = None,
) -> Iterator[tuple[tuple[Nucleus, Nucleus], ...]]:
    """Every chain of at most ``depth`` neighbours whose links can move along to explain ``newborn``.

    A chain ``((held_1, n_1), ..., (held_k, n_k))`` reads: ``n_1`` takes ``newborn`` in place of
    ``held_1``, ``n_2`` takes ``held_1`` in place of ``held_2``, ..., and ``held_k`` is freed. Each
    neighbour must be undivided and within ``reach`` of the nucleus it takes, every link it takes
    one ``link_cost`` accepts, and the moved links may cost at most ``margin`` more in total than
    the ones they replace. Chains are yielded shortest first, a chain before the ones it extends.
    ``near(target, reach)``, when given, lists (in their order) the continuations whose neighbour
    may be within ``reach`` of ``target``, a superset of those ``separation`` accepts.
    """
    frontier: list[tuple[tuple[tuple[Nucleus, Nucleus], ...], Nucleus, float]] = [((), newborn, 0.0)]
    for _ in range(depth):
        grown = []
        for chain, target, extra in frontier:
            moved = {id(newborn), *(id(n) for link in chain for n in link)}
            for held in continuations if near is None else near(target, reach):
                neighbour = prev_by_track.get(held.track_id)
                if (
                    neighbour is None
                    or id(held) in moved
                    or id(neighbour) in moved
                    or neighbour.children_ids
                    or separation(target, neighbour) > reach
                ):
                    continue
                new_cost, held_cost = link_cost(neighbour, target), link_cost(neighbour, held)
                if new_cost is None or held_cost is None or extra + new_cost - held_cost > margin:
                    continue
                link = (*chain, (held, neighbour))
                yield link
                grown.append((link, held, extra + new_cost - held_cost))
        frontier = grown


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
    sister_ratio_max: float = DIVISION_SISTER_RATIO_MAX,
    condensation_window: int = DIVISION_CONDENSATION_WINDOW,
    centring_max_radii: float = DIVISION_CENTRING_MAX_RADII,
    between_min: float = DIVISION_BETWEEN_MIN,
    link_cost: Callable[[Nucleus, Nucleus], float | None] | None = None,
    relink_margin: float = DIVISION_RELINK_COST_MARGIN,
    relink_depth: int = DIVISION_RELINK_DEPTH,
    division_refuted: Callable[[Nucleus, Nucleus, Nucleus], bool] | None = None,
    signal_ratios: list[float] | None = None,
    next_nuclei: list[Nucleus] | None = None,
    reappears: Callable[[Nucleus, Nucleus], bool] | None = None,
    earlier_losses: EarlierLosses | None = None,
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
      across one 5-minute frame. The drop and conservation tests pass against either
      the parent's last-frame volume or its peak over the last ``condensation_window``
      frames of its track, because a mother condenses before anaphase and its last
      frame can hold far less volume than its daughters take away;
    * the two pieces are within ``sister_ratio_max`` of each other's volume, and the
      smaller holds at least ``daughter_balance_min`` of the larger -- a small piece
      breaking off an object conserves volume too, but it is not a sister nucleus;
    * the daughters' midpoint lies within ``centring_max_radii`` parent radii of where
      the parent was, and the parent projects onto the segment between them at least
      ``between_min`` of its length in from either end -- daughters separate on either
      side of their mother, so a continuation paired with a newborn off to one side is
      a neighbour, not a division.

    Both pieces then become daughter tracks of the parent, which is what the
    caller could not get before: the continuation kept the parent's id, so a
    division read as "parent survived, plus a mystery new track".

    One-to-one assignment can also hand the second daughter to a live NEIGHBOUR whose own
    next detection is then left over as the newborn. Given ``link_cost`` (the assignment
    step's own link cost, None for a link it would refuse), a newborn is also explained
    as that neighbour's continuation when the neighbour's link to it is at most
    ``relink_margin`` worse than the link it holds; the nucleus the neighbour held is then
    tested, under exactly the same gates, as the second daughter of a mother that kept
    only one. Every explanation of every newborn competes in one best-centred-first pass.

    The neighbour's own next detection can also be MISSING, so no newborn is left over: the
    neighbour then jumps onto the daughter. Given the frame after this one (``next_nuclei``)
    and the gap-closing test (``reappears``), a neighbour whose detection comes back there --
    nearer to where it was than the nucleus it jumped to, and nearer to it than to anything in
    this frame -- ends here for gap closing to relink, and the nucleus it held is tested under
    the same gates as the second daughter of a mother that kept only one.

    ``division_refuted(parent, cont, newborn)``, when given, vetoes a division that passed every
    gate above on image evidence (``image_refutes_division``).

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
    if not newborns and not (next_nuclei and reappears is not None):
        return 0

    def _volume_um3(n: Nucleus) -> float:
        v = getattr(n, "volume_um3", 0.0) or 0.0
        return float(v)

    def _separation(a: Nucleus, b: Nucleus) -> float:
        d = np.asarray(a.centroid, dtype=float) - np.asarray(b.centroid, dtype=float)
        d[0] *= z_scale
        return float(np.sqrt(np.dot(d, d)))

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

    gate = search_radius * daughter_distance_factor

    # Every newborn (and every nucleus a relink frees) is tested against the continuations, but
    # only one whose PARENT lies within the distance gate can pass (see _division). The parents
    # are indexed once, and each test visits the continuations a KD-tree finds within reach -- a
    # superset (by a relative 1e-9) of those _separation puts within it -- in their original
    # order, so the candidates and their order are those of the full scan: 1,000 newborns
    # against 7,000 continuations was 2 s a frame on a tiled Fluo-N3DH-CE series.
    def _scaled(n: Nucleus) -> np.ndarray:
        q = np.array(n.centroid, dtype=float)
        q[0] *= z_scale
        return q

    parent_points = np.array([prev_by_track[n.track_id].centroid for n in continuations], dtype=float).reshape(-1, 3)
    parent_points[:, 0] *= z_scale
    parent_tree = cKDTree(parent_points)

    def _continuations_near(n: Nucleus, radius: float) -> list[Nucleus]:
        found = parent_tree.query_ball_point(_scaled(n), radius * (1 + 1e-9) + 1e-9)
        return [continuations[k] for k in sorted(found)]

    # Stamped markers (see plausibility_gates.detections_are_markers) all have the stamp's
    # volume: a marker mother and her marker daughters are the same size, so a continuing
    # daughter "loses" nothing (drop 0 < drop_min) and the pair "conserves" 2.0x, and the
    # volume gates below refuse every marker division by construction. Position is the only
    # evidence a marker carries, so marker divisions are judged on geometry alone (see the
    # MARKER_* constants), and ranked by how close the sisters are.
    markers = detections_are_markers([n.area for n in prev_nuclei + curr_nuclei])
    nearest: dict[int, int] = {}
    marker_spacing = 0.0
    if markers and len(curr_nuclei) > 1:
        points = np.array([n.centroid for n in curr_nuclei], dtype=float)
        points[:, 0] *= z_scale
        gaps, idx = cKDTree(points).query(points, 2)
        nearest = {id(n): id(curr_nuclei[j]) for n, j in zip(curr_nuclei, idx[:, 1], strict=True)}
        marker_spacing = float(np.median(gaps[:, 1]))

    # This frame's own volume noise: how much continuing nuclei lose between frames, away
    # from the edge of the imaged volume (a nucleus leaving it "loses" volume it still has).
    _losses = _continuation_losses(continuations, prev_by_track)
    if len(_losses) < DIVISION_NOISE_FLOOR_MIN_SAMPLES:
        _losses += (earlier_losses or _earlier_losses)(tracks_dict, curr_nuclei[0].timepoint)
    # This acquisition's frame-to-frame signal noise, accumulated over the series in the
    # caller's ``signal_ratios``; see DIVISION_SIGNAL_CEILING_PERCENTILE.
    signal_ceiling: float | None = None
    if signal_ratios is not None:
        for n in continuations:
            s_prev, s_curr = _signal_above_background(prev_by_track[n.track_id]), _signal_above_background(n)
            if s_prev and s_curr:
                signal_ratios.append(s_curr / s_prev)
        signal_ceiling = _division_signal_ceiling(signal_ratios)
    # Below ``drop_min`` the frame is "quiet" and the fallback gates exist; see
    # DIVISION_QUIET_CONSERVATION_MAX.
    quiet_floor: float | None = None
    if len(_losses) >= DIVISION_NOISE_FLOOR_MIN_SAMPLES:
        floor = max(0.0, float(np.percentile(_losses, DIVISION_NOISE_FLOOR_PERCENTILE)))
        quiet_floor = floor if floor < drop_min else None

    def _division(newborn: Nucleus, cont: Nucleus, parent: Nucleus) -> tuple[int, float, str | None]:
        """``(tier, centring, None)`` when ``parent -> {cont, newborn}`` passes every gate, else ``(0, distance, why)``.

        Tier 0 passed the strict volume gates; tier 1 only the quiet-frame ones (a continuing
        daughter that lost more than this frame's own noise floor, daughters summing to at
        most ``DIVISION_QUIET_CONSERVATION_MAX``), resolved after every tier-0 candidate.
        Tier 2 failed on size (volume or sister ratio) but has textbook geometry
        (DIVISION_GEOMETRY_ONLY_*), resolved last.
        A refusal carries a real distance so the log below can rank refusals by how
        plausible the candidate was.

        ``centring`` is in parent radii, the unit of the gate that bounds it, so mothers of
        different sizes compete on equal terms: ranked in pixels, a small neighbour a
        fraction of its own radius off-centre beat the real mother (Fluo-N2DH-SIM+ 02).
        """
        sep_dbg = _separation(newborn, parent)
        # Identify the candidate PHYSICALLY, not by track id. `compact_track_ids`
        # renumbers every surviving track before the JSON is written, so a live log id
        # and a JSON id are different namespaces; cross-referencing them is unsound,
        # and doing it is exactly what made the true parent look absent from this
        # list. Its volume and its distance to the newborn name the object itself.
        tag = f"{cont.track_id}@{sep_dbg:.0f}v/p{_volume_um3(parent):.0f}"
        if parent.children_ids:
            return 0, sep_dbg, f"{tag}:parent-already-divided"
        if not parent.area or parent.area <= 0 or not cont.area or not newborn.area:
            return 0, sep_dbg, f"{tag}:zero-area"

        parent_um3 = _volume_um3(parent)
        # Skip the ceiling only when the caller supplied no physical volume;
        # never silently treat an over-merge as a dividing nucleus.
        if parent_um3 > 0 and parent_um3 >= parent_ceiling_um3:
            return 0, sep_dbg, f"{tag}:ceiling({parent_um3:.0f}>={parent_ceiling_um3:.0f})"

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
        if sep_dbg > gate or _separation(cont, parent) > gate:
            return 0, sep_dbg, f"{tag}:distance(newborn={sep_dbg:.0f},cont={_separation(cont, parent):.0f}>{gate:.0f})"

        if markers:
            separation = _separation(cont, newborn)
            if nearest.get(id(cont)) != id(newborn) and nearest.get(id(newborn)) != id(cont):
                return 0, sep_dbg, f"{tag}:not-adjacent(neither sister is the other's nearest neighbour)"
            if separation > marker_spacing:
                return 0, sep_dbg, f"{tag}:sisters-apart({separation:.0f}>spacing {marker_spacing:.0f})"
            departed = min(_separation(cont, parent), _separation(newborn, parent))
            if departed < MARKER_DAUGHTER_DEPARTURE_MIN * separation / 2:
                return (
                    0,
                    sep_dbg,
                    f"{tag}:mother-not-left({departed:.1f}<{MARKER_DAUGHTER_DEPARTURE_MIN}x{separation / 2:.0f})",
                )
            centring, _ = _division_geometry(parent, cont, newborn, z_scale)
            if centring > MARKER_CENTRING_MAX_HALF_SEPARATIONS * separation / 2:
                return (
                    0,
                    sep_dbg,
                    f"{tag}:off-centre({centring:.0f}>{MARKER_CENTRING_MAX_HALF_SEPARATIONS}x{separation / 2:.0f})",
                )
            return 0, separation, None

        # Test the volume against the last frame AND against the pre-condensation peak:
        # a mother that compacted before anaphase fails the first, a parent that is
        # not condensing gives the same answer to both.
        history = [
            n
            for n in tracks_dict.get(parent.track_id, ())
            if parent.timepoint - condensation_window < n.timepoint <= parent.timepoint and n.area
        ]
        peak = max(history, key=lambda n: n.area, default=parent)
        if (excess := _exceeds_signal_ceiling([parent, *history], (cont, newborn), signal_ceiling)) is not None:
            return 0, sep_dbg, f"{tag}:signal({excess:.2f}>{signal_ceiling:.2f}x the mother's)"
        # A newborn cut by the edge of the imaged volume shows only part of itself: its
        # measured volume is a lower bound, so a test it can fail only by being too SMALL
        # is no evidence against the division -- the conservation floor, and the sister
        # ratio when the newborn is the smaller sister. The one missed division on CTC
        # Fluo-N3DH-SIM+ 01 has a 5 um3 sliver of a daughter at the y face beside its
        # 73 um3 sister.
        clipped = bool(getattr(newborn, "touches_border", False))
        reference_area = None
        reference = parent
        tier = 0
        for ref, ref_nucleus in sorted({parent.area: parent, peak.area: peak}.items(), key=lambda r: r[0]):
            drop = (ref - cont.area) / ref
            conservation = (cont.area + newborn.area) / ref
            if drop > drop_max or not (clipped or conservation_min <= conservation):
                continue
            if drop >= drop_min and conservation <= conservation_max:
                reference_area, reference, tier = ref, ref_nucleus, 0
                break
            if (
                reference_area is None
                and quiet_floor is not None
                and drop > quiet_floor
                and conservation <= DIVISION_QUIET_CONSERVATION_MAX
            ):
                reference_area, reference, tier = ref, ref_nucleus, 1
        if reference_area is None:
            # Chromatin compacts at division, so the daughters of a flat G2 nucleus can
            # cover far less than ``conservation_min`` of its area, yet they still carry
            # all of its DNA: when the daughters are too SMALL for the mother's area, test
            # the same drop/conservation gates on the signal above background. Measured
            # on CTC Fluo-N2DL-HeLa (silver-truth detections, 301 GT divisions): the
            # daughters cover < 0.6 of the mother's area in 15, while their summed signal
            # conserves hers at a median 1.02-1.04 (p5 0.92) and lies in 0.6-1.6 for 14 of
            # the 15. Against the mother's LAST frame only: DNA content does not condense,
            # so the peak window the area test needs adds nothing but segmentation noise
            # (on PhC-C2DL-PSC 01 it let a merged-looking peak explain 2 false divisions).
            # No signal (no image, or objects darker than the background, as in
            # brightfield) leaves the area answer standing.
            #
            # The same holds when the mother's own history BRACKETS her daughters: they
            # cover more than ``conservation_max`` of her condensed last frame and less than
            # ``conservation_min`` of her peak, so no area reference fits and the size of
            # the condensation is the only reason. Across every CTC development sequence
            # with divisions (2353 true divisions, 6536 GT-derived false candidates) the
            # bracket occurs in 7 true divisions and 1 false candidate (off-centre, signal
            # 2.55x). The 4 on Fluo-N2DL-HeLa conserve the mother's signal at 0.76-1.05;
            # the 3 on Fluo-N3DH-CE do not (1.8-2.4x) and stay refused.
            #
            # Planar nuclei only. Every case above is 2D, where a flat G2 nucleus spreads its
            # DNA over an area its compact daughters do not cover. In 3D a nucleus that loses
            # most of its volume in one frame is a prometaphase nucleus fragmenting, and its
            # pieces carry its DNA too: on the lattice H2B series this admitted fragments of
            # two such nuclei as daughters (T225, T286).
            daughters = cont.area + newborn.area
            bracketed = daughters / parent.area > conservation_max and daughters / peak.area < conservation_min
            s_ref, s_cont, s_new = (_signal_above_background(n) for n in (parent, cont, newborn))
            if (
                parent.planar
                and s_ref
                and s_cont
                and s_new
                and (daughters / parent.area < conservation_min or bracketed)
            ):
                s_drop = (s_ref - s_cont) / s_ref
                s_conservation = (s_cont + s_new) / s_ref
                if drop_min <= s_drop <= drop_max and conservation_min <= s_conservation <= conservation_max:
                    reference_area, reference = parent.area, parent

        def _geometry_only() -> tuple[int, float, None] | None:
            """Tier 2 when the sizes failed but the geometry is textbook; see DIVISION_GEOMETRY_ONLY_*.

            Measured at the mother's last position and in her last-frame radius, the direct
            evidence, not the pre-condensation peak the size gates may reach back to.

            Planar nuclei only: every division it was measured to rescue is 2D (6 on
            Fluo-N2DH-SIM+, 2 on Fluo-N2DL-HeLa), and on the 3D CTC sequences it never had a
            candidate. On the lattice H2B series it accepted 8 divisions none of which is a
            confirmed one it alone found, among them a prophase nucleus fragmenting at T171
            (1434 um3, 1.62x the frame median): a condensing nucleus that segments into two
            pieces is centred on itself by construction.
            """
            if not parent.planar:
                return None
            for ref in sorted({parent.area, peak.area}):
                if (ref - cont.area) / ref > drop_max or (cont.area + newborn.area) / ref > conservation_max:
                    continue
                centring, along = _division_geometry(parent, cont, newborn, z_scale)
                radius = equivalent_radius(parent.area, parent.planar, max(z_scale, 1e-12))
                if (
                    centring <= DIVISION_GEOMETRY_ONLY_CENTRING_MAX_RADII * radius
                    and min(along, 1.0 - along) >= DIVISION_GEOMETRY_ONLY_BETWEEN_MIN
                    and min(_separation(cont, parent), _separation(newborn, parent))
                    >= DIVISION_GEOMETRY_ONLY_DEPARTURE_MIN * radius
                ):
                    return 2, centring / radius, None
                return None
            return None

        if reference_area is None:
            if (g := _geometry_only()) is not None:
                return g
            return (
                0,
                sep_dbg,
                f"{tag}:volume(drop={drop:.2f} not {drop_min}-{drop_max} or "
                f"conservation={conservation:.2f} not {conservation_min}-{conservation_max})",
            )

        # A small piece breaking off an object conserves volume too, but it is not a sister
        # nucleus. Like the sister ratio below, it is no evidence against a clipped newborn
        # that is only small because the edge of the volume cut it.
        small_clipped = clipped and newborn.area < cont.area
        balance = min(cont.area, newborn.area) / max(cont.area, newborn.area)
        if balance < daughter_balance_min and not small_clipped:
            if (g := _geometry_only()) is not None:
                return g
            return 0, sep_dbg, f"{tag}:balance({balance:.2f}<{daughter_balance_min:.2f})"
        # Sisters are similar in size: a full-size continuation beside a half-size
        # newborn is a neighbour that jittered, not a division.
        sisters = max(cont.area, newborn.area) / max(min(cont.area, newborn.area), 1)
        if sisters > sister_ratio_max and not small_clipped:
            if (g := _geometry_only()) is not None:
                return g
            return 0, sep_dbg, f"{tag}:sisters({sisters:.2f}>{sister_ratio_max})"
        # Daughters sit on either side of where the mother was, so the true mother is
        # the one the pair is centred on. Nearest-to-the-newborn picks a neighbour
        # whenever one sits closer than the mother (measured on Fluo-N3DH-CE).
        # Radius of the parent, in the same z-scaled pixel units as the centroids, at her
        # PRE-CONDENSATION size (her peak over the last ``condensation_window`` frames),
        # whichever volume the gates above used. A mitotic mother rounds up and shrinks in
        # her last frame, but her daughters separate over her full extent, and the centring
        # limit was measured in that radius: across the CTC
        # development sequences 98.6% of 2353 true divisions centre within 1.0 peak radius but
        # only 96.2% within 1.0 last-frame radius (Fluo-N2DL-HeLa 97.0% vs 90.4%, where 4 of
        # 01's 6 missed divisions were refused as off-centre by a condensed mother's radius).
        parent_radius = equivalent_radius(peak.area, parent.planar, max(z_scale, 1e-12))
        # "Where the mother was" is her last position or, when the volume gates had to
        # reach back to her peak because she rounded up in her last frame, her position
        # in that peak frame. A rounded mitotic cell's last outline can sit on one
        # daughter. On the CTC 2D development sequences (silver-truth detections), 20 of
        # the 199 true divisions whose volume passed only against the peak failed
        # centring/between at the mother's last position and 5 at either position
        # (BF-C2DL-HSC 02: 9 of 52 -> 1); a neighbour left unexplained this way was then
        # claimed by a non-dividing cell under the quiet-frame gates. Planar nuclei only:
        # the 3D gates were fitted at the last position, and on Fluo-N3DH-CE the peak
        # position admitted 4-6 more false divisions per sequence (OP_CLB -0.003).
        positions = [parent] if reference is parent or not parent.planar else [parent, reference]
        why_geometry = ""
        best: float | None = None
        for mother in positions:
            centring, along = _division_geometry(mother, cont, newborn, z_scale)
            if centring > centring_max_radii * parent_radius:
                why_geometry = (
                    why_geometry or f"{tag}:off-centre({centring:.0f}>{centring_max_radii}x{parent_radius:.0f})"
                )
                continue
            # ...and ON EITHER SIDE of it: the mother projects onto the segment between the
            # two daughters, not beyond one end. Centring alone passes a continuation that
            # stayed where the mother was beside a neighbour's daughter half a radius away.
            if min(along, 1.0 - along) < between_min:
                why_geometry = why_geometry or f"{tag}:not-between(mother at {along:.2f} of the daughter axis)"
                continue
            best = centring if best is None else min(best, centring)
        if best is None:
            return 0, sep_dbg, why_geometry
        if division_refuted is not None and division_refuted(parent, cont, newborn):
            return 0, sep_dbg, f"{tag}:refuted(a daughter entering the field, or the image)"
        return tier, best / parent_radius, None

    rewired = 0
    next_track_id = next_track_id_container[0]

    # (tier, centring, (daughter, continuation, parent), relink). ``relink`` is None when the
    # daughter is the newborn itself, else (newborn, chain), the chain of (held, neighbour)
    # links that frees the daughter (see _relink_chains) -- (None, neighbour) when the
    # neighbour's own detection is missing: see the passes below.
    candidates: list[
        tuple[
            int,
            float,
            tuple[Nucleus, Nucleus, Nucleus],
            tuple[Nucleus, tuple[tuple[Nucleus, Nucleus], ...]] | tuple[None, Nucleus] | None,
        ]
    ] = []
    for newborn in newborns:
        found = False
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
        # The refusal log lists far candidates too, so a DEBUG run scans them all.
        for cont in continuations if logger.isEnabledFor(logging.DEBUG) else _continuations_near(newborn, gate):
            parent = prev_by_track.get(cont.track_id)
            if parent is None:
                refused.append((float("inf"), f"track {cont.track_id}:no-parent-in-prev-frame"))
                continue
            tier, score, why = _division(newborn, cont, parent)
            if why is not None:
                refused.append((score, why))
                continue
            candidates.append((tier, score, (newborn, cont, parent), None))
            found = True

        if not found and refused:
            logger.debug(
                "T%s: newborn track %s (%.0f um3) matched no dividing parent -- %s",
                newborn.timepoint,
                newborn.track_id,
                _volume_um3(newborn),
                "; ".join(m for _, m in sorted(refused, key=lambda r: r[0])[:12]),
            )

    # The daughter the assignment step handed to a NEIGHBOUR. One-to-one assignment
    # cannot give a mother two nuclei, so when the second daughter sits closer to a live
    # neighbour than that neighbour's own next detection does, the neighbour takes the
    # daughter and its real next detection is left over as a newborn. The pass above then
    # sees only a newborn beside a neighbour that did not divide, and a continuation with
    # nothing beside it. Measured on Fluo-N3DH-CE: this is the largest single class of
    # missed divisions (16 of 54 on 02, 15 of 35 on 01). So also explain a newborn as the
    # neighbour's continuation -- a link the assignment step itself would accept -- which
    # frees the nucleus the neighbour held to be tested, under exactly the same gates, as
    # the second daughter of a mother that kept only one.
    #
    # The neighbour's own next detection can in turn be held by a SECOND neighbour, whose next
    # detection is the newborn: a chain of displaced links ending at the daughter
    # (BF-C2DL-HSC 01 T1623, two sisters circling a dividing cell). Freeing the daughter then
    # takes an augmenting path of the assignment -- each neighbour moves one link along it --
    # and the chain is held to the same bound as a single relink: the links it moves may cost
    # at most ``relink_margin`` more IN TOTAL than the ones they replace. Up to
    # ``relink_depth`` neighbours; a longer chain only explains nuclei no shorter one claimed.
    if link_cost is not None:
        for newborn in newborns:
            for chain in _relink_chains(
                newborn,
                continuations,
                prev_by_track,
                link_cost,
                search_radius,
                relink_margin,
                relink_depth,
                _separation,
                _continuations_near,
            ):
                held = chain[-1][0]
                for cont in _continuations_near(held, gate):
                    parent = prev_by_track.get(cont.track_id)
                    if (
                        parent is None
                        or any(parent is n or cont is h for h, n in chain)
                        or _separation(held, parent) > gate
                    ):
                        continue
                    tier, score, why = _division(held, cont, parent)
                    if why is None:
                        candidates.append((tier, score, (held, cont, parent), (newborn, chain)))

    # The daughter taken by a neighbour whose own detection is missing in this frame
    # (DIC-C2DH-HeLa 02 T49: a 136 px jump onto the daughter of a textbook division, the
    # neighbour back at its old position one frame later). Its evidence is the reappearance,
    # so there is no newborn and no cost margin to test.
    if next_nuclei and reappears is not None and link_cost is not None:
        # Every continuation tests every next-frame nucleus here, so the next frame is indexed
        # once and each test only visits the nuclei a KD-tree finds within reach, a superset
        # (by a relative 1e-9) of those _separation puts within it. The tests themselves are
        # _separation's, on those nuclei in their original order, so the answers are the same
        # as scanning the whole frame -- which was ~0.5 s a frame on the lattice series.
        next_points = np.array([n.centroid for n in next_nuclei], dtype=float).reshape(-1, 3)
        next_points[:, 0] *= z_scale
        next_tree = cKDTree(next_points)
        curr_points = np.array([n.centroid for n in curr_nuclei], dtype=float).reshape(-1, 3)
        curr_points[:, 0] *= z_scale
        curr_tree = cKDTree(curr_points)

        def _next_within(n: Nucleus, radius: float) -> list[Nucleus]:
            found = next_tree.query_ball_point(_scaled(n), radius * (1 + 1e-9) + 1e-9)
            return [next_nuclei[k] for k in sorted(found)]

        def _nearest_to(neighbour: Nucleus, n: Nucleus) -> bool:
            """Whether ``neighbour`` is nearer ``n`` than every nucleus of this frame is.

            Only this frame's nuclei within that distance of ``n`` can be as near; the rest are
            not visited (the same answer as testing all of them).
            """
            reach = _separation(neighbour, n)
            found = curr_tree.query_ball_point(_scaled(n), reach * (1 + 1e-9) + 1e-9)
            return all(reach < _separation(curr_nuclei[k], n) for k in found)

        for held in continuations:
            neighbour = prev_by_track.get(held.track_id)
            if neighbour is None or neighbour.children_ids:
                continue
            jump = _separation(neighbour, held)
            # The held nucleus goes on to its own next detection, and the one that comes back
            # sits nearer to where the neighbour was than to anything in this frame. Without the
            # first test a slow cell's own next detection, jittering back towards its previous
            # position, would read as the neighbour reappearing.
            reach, _ = next_tree.query(_scaled(held), k=1)
            onward = min(_next_within(held, float(reach)), key=lambda n: _separation(held, n))
            back = [
                n
                for n in _next_within(neighbour, jump)
                if n is not onward
                and _separation(neighbour, n) < jump
                and _nearest_to(neighbour, n)
                and reappears(neighbour, n)
            ]
            if not back:
                continue
            held_cost = link_cost(neighbour, held)
            for cont in _continuations_near(held, gate):
                parent = prev_by_track.get(cont.track_id)
                if cont is held or parent is None or parent is neighbour or _separation(held, parent) > gate:
                    continue
                # The mother's link to the nucleus must be clearly the better one -- by more than
                # the margin within which the assignment step is all but indifferent (see
                # DIVISION_RELINK_COST_MARGIN). A neighbour that merely moved fast beside a
                # dividing cell, while a new cell appeared where it had been, holds a link about
                # as good as hers (Fluo-N2DL-HeLa 01 T85: 29 vs 25 px).
                daughter_cost = link_cost(parent, held)
                if daughter_cost is None or (held_cost is not None and held_cost - daughter_cost <= relink_margin):
                    continue
                tier, score, why = _division(held, cont, parent)
                logger.debug(
                    "T%s: neighbour %s reappears; held %s as daughter of %s: tier %s %s",
                    held.timepoint,
                    neighbour.track_id,
                    held.label_id,
                    parent.track_id,
                    tier,
                    why,
                )
                if why is None and tier == 0:
                    candidates.append((tier, score, (held, cont, parent), (None, neighbour)))

    # Resolve every candidate globally, best-centred first, so one newborn's nearest
    # neighbour cannot claim a parent another newborn fits better. A nucleus takes part in
    # at most one accepted explanation, whatever its role in it. Every strict (tier-0)
    # explanation is resolved before any fallback one, so the looser volume gates can only
    # explain a newborn from nuclei no strict division claimed.
    touched: set[int] = set()
    relinked = 0

    def _involved(relink) -> tuple[Nucleus | None, ...]:
        if relink is None:
            return ()
        if relink[0] is None:
            return relink
        return (relink[0], *(n for link in relink[1] for n in link))

    def _chain_depth(relink) -> int:
        return len(relink[1]) if relink is not None and relink[0] is not None else 0

    for tier, _, (daughter, cont, parent), relink in sorted(
        candidates, key=lambda c: (c[0], _chain_depth(c[3]) > 1, c[1])
    ):
        involved = (daughter, cont, parent, *_involved(relink))
        if any(id(n) in touched for n in involved if n is not None):
            continue
        touched.update(id(n) for n in involved if n is not None)
        if relink is not None and relink[0] is None:
            # The neighbour ends here (gap closing relinks it where it reappears); the nucleus
            # it held starts its own track, ready to be a daughter.
            neighbour = cast("Nucleus", relink[1])
            track = tracks_dict[neighbour.track_id]
            track[:] = [n for n in track if n is not daughter]
            daughter.track_id = next_track_id
            daughter.track_length = 1
            tracks_dict[next_track_id] = [daughter]
            track_history_dict[next_track_id] = [daughter.timepoint]
            next_track_id += 1
            relinked += 1
        elif relink is not None:
            # The newborn continues the first neighbour's track, the nucleus that neighbour
            # held continues the next one's, and so on; the nucleus the last neighbour held
            # takes over the newborn's single-detection track, ready to be a daughter.
            newborn = cast("Nucleus", relink[0])
            moves = cast("tuple[tuple[Nucleus, Nucleus], ...]", relink[1])
            spare_id = newborn.track_id
            target = newborn
            for held, neighbour in moves:
                track = tracks_dict[neighbour.track_id]
                track[:] = [n for n in track if n is not held] + [target]
                target.track_id = neighbour.track_id
                target.track_length = held.track_length
                target.parent_object_number = neighbour.label_id
                target.parent_image_number = neighbour.timepoint
                target = held
            daughter.track_id = spare_id
            daughter.track_length = 1
            tracks_dict[spare_id] = [daughter]
            track_history_dict[spare_id] = [daughter.timepoint]
            relinked += 1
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

        for d in (cont, daughter):
            d.parent_id = parent.track_id
            d.parent_object_number = parent.label_id
            d.parent_image_number = parent.timepoint
            parent.children_ids.append(d.track_id)

        rewired += 1
        logger.debug(
            "Division rewired: parent track %s (%.0f um3) -> daughters %s + %s at T%s%s%s",
            parent.track_id,
            _volume_um3(parent),
            cont.track_id,
            daughter.track_id,
            cont.timepoint,
            (
                ""
                if relink is None
                else " after ending the neighbour holding the daughter, which reappears next frame"
                if relink[0] is None
                else f" after relinking the newborn along {_chain_depth(relink)} neighbour(s)"
            ),
            (
                f" under the quiet-frame volume gates (noise floor {quiet_floor:.3f})"
                if tier == 1 and quiet_floor is not None
                else " on its geometry alone"
                if tier == 2
                else ""
            ),
        )

    next_track_id_container[0] = next_track_id
    if rewired:
        logger.info(
            "Rewired %d division(s) the assignment step had split into continuation + new track "
            "(%d after relinking a newborn to the neighbour holding the daughter)",
            rewired,
            relinked,
        )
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

    The third division topology. ``detect_division_by_splitting`` requires one object
    to have KEPT the parent's track id so it can pair that continuation with a newborn,
    and ``detect_mitosis_by_volume``, the only per-frame detector for an ended parent,
    takes only a *condensed* one and runs only with ``track_global_window`` 0. When the
    matcher hands both daughters brand-new ids and simply ENDS the parent track, the
    split detector cannot fire and the volume detector mostly does not, and the division
    is absent from the lineage with nothing in the log to say so.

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
#: With ``newborn_daughters``, a nucleus that fits both of the host's "daughters" goes to the one
#: whose sister lies at least this much closer to where the host was before the merge. Liberali
#: organoid T124-T131: host 23 came apart as 32 (3.2 um from 23's T124 position) and 33 (9.3 um);
#: the run on the hand-painted gold masks keeps the host at 32's place and the daughter at 33's.
MERGE_HIDDEN_TIEBREAK_MARGIN_UM = 2.0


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
    newborn_daughters: bool = False,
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

    ``newborn_daughters`` lets a vanished nucleus younger than ``MERGE_HIDDEN_SPLIT_MIN_HISTORY``
    re-emerge from such a split when it is a newborn daughter of a mother other than the host,
    which a piece of the host itself never is. Liberali organoid T120-T123: 12 divided into 25
    and 24, 24 (one frame old) fused into neighbour 21 (twelve frames old) at T121-T122, and 21
    came apart at T123 as 26 and 27; the run on the hand-painted gold masks follows the daughter
    to 27's place. A nucleus that fits both of the host's children goes to the one whose sister
    is nearer the host's position before the merge (``MERGE_HIDDEN_TIEBREAK_MARGIN_UM``).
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

    def mother_of(e: int) -> int | None:
        """The track ``e`` was born from, when that mother ended the frame before ``e`` began."""
        p = getattr(ordered[e][0], "parent_id", None)
        if p is None or int(p) not in ordered or int(ordered[int(p)][-1].timepoint) != int(ordered[e][0].timepoint) - 1:
            return None
        return int(p)

    def hidden_under_host(e: int, b: int) -> bool:
        tail, head = ordered[e][-1], ordered[b][0]
        te, tb = int(tail.timepoint), int(head.timepoint)
        if not 2 <= tb - te <= max_frames + 1 or dist(tail, head) > max_dist_um:
            return False
        if vol(tail) <= 0 or not volume_band[0] <= vol(head) / vol(tail) <= volume_band[1]:
            return False
        split = split_host(b)
        if split:
            host_history = sum(1 for n in ordered[split[0]] if int(n.timepoint) <= te)
            if host_history < MERGE_HIDDEN_SPLIT_MIN_HISTORY or (
                len(ordered[e]) < MERGE_HIDDEN_SPLIT_MIN_HISTORY
                and not (newborn_daughters and mother_of(e) not in (None, split[0]))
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
    if newborn_daughters:
        pairs = _break_host_ties(pairs, ordered, at, split_host, dist)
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


def _break_host_ties(
    pairs: list[tuple[int, int]],
    ordered: dict[int, list[Nucleus]],
    at: dict[int, dict[int, Nucleus]],
    split_host: Callable[[int], tuple[int, int] | None],
    dist: Callable[[Nucleus, Nucleus], float],
) -> list[tuple[int, int]]:
    """Drop the worse of two pairs that give one vanished nucleus both children of one split host."""
    by_end: dict[int, list[int]] = {}
    for e, b in pairs:
        by_end.setdefault(e, []).append(b)
    dropped = set()
    for e, bs in by_end.items():
        splits = [split_host(b) for b in bs]
        if len(bs) != 2 or splits[0] is None or splits[1] is None or splits[0][0] != splits[1][0]:
            continue
        before = at[int(ordered[e][-1].timepoint)][splits[0][0]]
        # A pair's host continuation is the OTHER child, so the pair to keep has its sister nearest.
        gap = {bs[0]: dist(ordered[splits[0][1]][0], before), bs[1]: dist(ordered[splits[1][1]][0], before)}
        keep, drop = sorted(bs, key=gap.__getitem__)
        if gap[drop] - gap[keep] >= MERGE_HIDDEN_TIEBREAK_MARGIN_UM:
            dropped.add((e, drop))
    return [pair for pair in pairs if pair not in dropped]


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
#: The thief need not be dividing at all. Liberali mouse organoid at T264 (gold division):
#: 59 (334 um3) halved into 132 while its other daughter (188) became the second daughter of
#: neighbour 40 (384 um3), whose first "daughter" alone was 0.88 of it, the pair 1.37. With
#: 59 the stolen one conserves 0.96, its midpoint 0.8 um from 59 against 2.3 um from 40.
#: Over 600 frames of three runs (looser gates too) the pattern fires there and nowhere else.
THIEF_KEEPS_MIN = 0.8
THIEF_PAIR_MIN = 1.25
#: With ``lag_frames`` the evidence may sit a frame off the division: on the same organoid a
#: newborn daughter fuses into a neighbour for a frame (T217-T218) or a mask is cut wrong for one
#: (T229, daughter 274 then 168 um3), so the mother's drop lands a frame before or after X
#: appears. Volumes are then read as medians over LAG_MEDIAN_FRAMES frames on the far side of
#: the division, so one such frame cannot decide a test. A thief keeps its size: every repair
#: whose continuation grew past THIEF_KEEPS_MAX of it (1.31-1.45) gave a division no gold
#: division backs, and a 2-frame lag did the same in all four cases it fired.
LAG_MEDIAN_FRAMES = 3
THIEF_KEEPS_MAX = 1.25
#: A crossed-sister repair holds a track only for reclaims within this many frames of it.
TAKEN_NEAR_FRAMES = 10
# Added to the KD-tree radii of repair_crossed_sisters so rounding never drops a candidate.
_SISTER_SLACK_UM = 1e-6


def _moved_id(tid: int, t: int, moves: list[tuple[int, int, int]]) -> int:
    """The id track ``tid`` has at frame ``t`` after the splits in ``moves`` (old, new, from frame)."""
    for old, new, tp in moves:
        if tid == old and t >= tp:
            tid = new
    return tid


def repair_crossed_sisters(
    tracks_dict: dict[int, list[Nucleus]],
    *,
    voxel_xy_um: float,
    voxel_z_um: float | None = None,
    next_track_id: int,
    reclaim_from_continuing: bool = False,
    lag_frames: int = 0,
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

    With ``reclaim_from_continuing``, a division with no such orphan can also be undone
    when P never divided: A alone is at least ``THIEF_KEEPS_MIN`` of P while A + X is at
    least ``THIEF_PAIR_MIN``, and exactly one Q claims X as above, with a midpoint
    ``SISTER_IMPROVEMENT_UM`` closer to Q than A + X centres on P. Then A continues P's
    track, and Q divides into X and its split continuation, so no daughter keeps Q's id.

    With ``lag_frames`` > 0, Q's drop may come up to that many frames either side of t - 1, X
    is born within ``SISTER_MAX_DIST_UM`` of Q as it was before the drop, and volumes are
    medians over ``LAG_MEDIAN_FRAMES`` frames (see there). Reclaiming from a continuing P then
    rests on the volumes alone: A keeps ``THIEF_KEEPS_MIN``-``THIEF_KEEPS_MAX`` of P, so the
    centring test against A + X is dropped -- it cannot fail for a P that carried on as A with
    X against it. A Q two reclaims want goes to the better-centred one. ``lag_frames`` = 0 is
    the behaviour above, exactly.

    Returns the track moves ``[(old id, new id, from timepoint)]`` for the written masks.
    """
    if not tracks_dict or not math.isfinite(voxel_xy_um) or voxel_xy_um <= 0:
        return []
    lag_frames = max(0, int(lag_frames))  # a negative lag would search an empty window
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
    # Each division used to test every orphan of the movie, and every orphan that passed the
    # gates every track of the frame before: divisions x orphans grows with the square of the
    # nuclei per frame. Both tests are distance tests, so KD-trees give the few candidates that
    # can pass and the exact tests below decide, as before (a small slack keeps the trees'
    # rounding from dropping a pair the exact test would accept).
    orphan_heads: dict[int, list[int]] = {}
    for o in orphans:
        orphan_heads.setdefault(int(ordered[o][0].timepoint), []).append(o)
    orphan_trees: dict[int, tuple[list[int], cKDTree]] = {}

    def orphans_near(t: int, at_um: np.ndarray) -> list[int]:
        if t not in orphan_heads:
            return []
        if t not in orphan_trees:
            ids = orphan_heads[t]
            orphan_trees[t] = (ids, cKDTree(np.array([pos(ordered[o][0]) for o in ids]).reshape(-1, 3)))
        ids, tree = orphan_trees[t]
        return [ids[k] for k in tree.query_ball_point(at_um, SISTER_MAX_DIST_UM + _SISTER_SLACK_UM)]

    claimer_trees: dict[int, tuple[list[int], cKDTree | None]] = {}

    def claimers_of(t: int, p: int, x: Nucleus) -> list[int]:
        # Q's midpoint with X lies within SISTER_MIDPOINT_UM of Q's previous position exactly
        # when X lies within twice that of 2 * before - now.
        if t not in claimer_trees:
            prev_at, now_at = at.get(t - 1, {}), at.get(t, {})
            ids = [q for q in prev_at if q in now_at]
            mirror = [2 * pos(prev_at[q]) - pos(now_at[q]) for q in ids]
            claimer_trees[t] = (ids, cKDTree(np.array(mirror).reshape(-1, 3)) if ids else None)
        ids, tree = claimer_trees[t]
        if tree is None:
            return []
        near = sorted(tree.query_ball_point(pos(x), 2 * SISTER_MIDPOINT_UM + _SISTER_SLACK_UM))
        claimers = []
        for q in (ids[k] for k in near):
            before, now = at[t - 1][q], at[t][q]
            if q == p or vol(before) <= 0:
                continue
            if vol(now) / vol(before) > SISTER_MAX_DROP:
                continue
            if not SISTER_CONSERVATION[0] <= (vol(now) + vol(x)) / vol(before) <= SISTER_CONSERVATION[1]:
                continue
            if np.linalg.norm((pos(now) + pos(x)) / 2 - pos(before)) <= SISTER_MIDPOINT_UM:
                claimers.append(q)
        return claimers

    def first_frames_median(tid: int) -> float:
        return float(np.median([vol(n) for n in ordered[tid][:LAG_MEDIAN_FRAMES]]))

    def children_of(q: int) -> set[int]:
        return {int(k) for n in ordered[q] for k in (getattr(n, "children_ids", None) or [])}

    def lagged_claimers_of(t: int, p: int, kids: list[int], stolen: int) -> dict[int, float]:
        """Each Q that lost X within lag_frames of t - 1, with its pair's midpoint distance."""
        x = ordered[stolen][0]
        xv = first_frames_median(stolen)
        out: dict[int, float] = {}
        for q in at.get(t - 1, {}):
            if q == p or q in kids or q not in at.get(t, {}):
                continue
            if any(abs(int(ordered[c][0].timepoint) - t) <= lag_frames for c in children_of(q) if c in ordered):
                continue  # Q already divides here: it is not missing a daughter
            mids: list[float] = []
            for tb in range(t - 1 - lag_frames, t + lag_frames):
                before, after = at.get(tb, {}).get(q), at.get(tb + 1, {}).get(q)
                if before is None or after is None or vol(before) <= 0 or vol(after) / vol(before) > SISTER_MAX_DROP:
                    continue
                # Measured from Q before its drop: by t it may already be its other daughter, 14 um off.
                if np.linalg.norm(pos(before) - pos(x)) > SISTER_MAX_DIST_UM:
                    continue
                now = at.get(max(t, tb + 1), {}).get(q)
                if now is None or not SISTER_CONSERVATION[0] <= (vol(now) + xv) / vol(before) <= SISTER_CONSERVATION[1]:
                    continue
                mid = float(np.linalg.norm((pos(now) + pos(x)) / 2 - pos(before)))
                if mid <= SISTER_MIDPOINT_UM:
                    mids.append(mid)
            if mids:
                out[q] = min(mids)
        return out

    plans = []
    reclaims: list[tuple[int, int, int, int, int]] = []  # (t, P, keep, stolen, Q)
    reclaim_mid: dict[tuple[int, int, int, int, int], float] = {}  # lag mode: Q's pair midpoint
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
            claimers: list[int] | None = None
            for o in orphans_near(t, pos(parent)):
                head = ordered[o][0]
                if np.linalg.norm(pos(head) - pos(parent)) > SISTER_MAX_DIST_UM:
                    continue
                mid = float(np.linalg.norm((pos(a) + pos(head)) / 2 - pos(parent)))
                if mid > SISTER_MIDPOINT_UM or mid > crossed - SISTER_IMPROVEMENT_UM:
                    continue
                if not SISTER_CONSERVATION[0] <= (vol(a) + vol(head)) / vol(parent) <= SISTER_CONSERVATION[1]:
                    continue
                if claimers is None:  # the same for every orphan of this (keep, stolen)
                    claimers = list(lagged_claimers_of(t, p, kids, stolen)) if lag_frames else claimers_of(t, p, x)
                if len(claimers) == 1:
                    found.append((mid, (t, p, keep, stolen, o, claimers[0])))
        if len(found) == 1:
            plans.append(found[0])
        elif not found and reclaim_from_continuing:
            keeps = []
            if lag_frames:
                # One fused or fragmented frame at t must not decide: P before t, and A and X after
                # it, are read at their median volume over a few frames.
                vp = float(np.median([vol(at[u][p]) for u in range(t - LAG_MEDIAN_FRAMES, t) if p in at.get(u, {})]))
            for keep, stolen in ((kids[0], kids[1]), (kids[1], kids[0])):
                a, x = heads[keep], heads[stolen]
                if lag_frames:
                    va, vx = first_frames_median(keep), first_frames_median(stolen)
                    if not THIEF_KEEPS_MIN * vp <= va <= THIEF_KEEPS_MAX * vp or va + vx < THIEF_PAIR_MIN * vp:
                        continue
                    claims = lagged_claimers_of(t, p, kids, stolen)
                    if len(claims) == 1:
                        ((q, mid),) = claims.items()
                        keeps.append((t, p, keep, stolen, q))
                        reclaim_mid[keeps[-1]] = mid
                    continue
                if vol(a) < THIEF_KEEPS_MIN * vol(parent) or vol(a) + vol(x) < THIEF_PAIR_MIN * vol(parent):
                    continue
                qs = [
                    q
                    for q in claimers_of(t, p, x)
                    if np.linalg.norm((pos(at[t][q]) + pos(x)) / 2 - pos(at[t - 1][q]))
                    <= crossed - SISTER_IMPROVEMENT_UM
                ]
                if len(qs) == 1:
                    keeps.append((t, p, keep, stolen, qs[0]))
            if len(keeps) == 1:
                reclaims.append(keeps[0])

    # Two parents can each pair the same orphan with a daughter of theirs, and it can only be
    # one parent's: the pair that centres closer on its parent keeps it. An exact tie leaves
    # the orphan alone, so the choice never falls to the track numbering.
    rivals: dict[int, list[float]] = {}
    for mid, plan in plans:
        rivals.setdefault(plan[4], []).append(mid)
    chosen = [plan for mid, plan in plans if mid == min(rivals[plan[4]]) and rivals[plan[4]].count(mid) == 1]
    # A claimer wanted twice, or a track a crossed-sister repair already moves, stays put.
    taken = {k for plan in chosen for k in plan[1:]}
    if lag_frames:
        # A Q two reclaims want goes to the better-centred one (an exact tie to neither), and a
        # crossed-sister repair holds a track only near its own frame: the T218 repair re-parents
        # the daughter that divides again at T264, 46 frames later.
        centred: dict[int, list[float]] = {}
        for r in reclaims:
            centred.setdefault(r[4], []).append(reclaim_mid[r])
        taken_at = {k: plan[0] for plan in chosen for k in plan[1:]}
        reclaims = [
            r
            for r in reclaims
            if reclaim_mid[r] == min(centred[r[4]])
            and centred[r[4]].count(reclaim_mid[r]) == 1
            and not any(abs(taken_at[k] - r[0]) <= TAKEN_NEAR_FRAMES for k in r[1:] if k in taken_at)
        ]
    else:
        wanted = Counter(r[4] for r in reclaims)
        reclaims = [r for r in reclaims if wanted[r[4]] == 1 and not taken & set(r[1:])]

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

    for t, p, keep, stolen, q in reclaims:
        if lag_frames:  # an earlier repair may have split one of them
            p = _moved_id(p, t - 1, moves)
            keep, stolen, q = (_moved_id(k, t, moves) for k in (keep, stolen, q))
        if any(k not in tracks_dict for k in (p, keep, stolen, q)):
            continue
        kept = sorted(tracks_dict[keep], key=lambda n: int(n.timepoint))
        if max(int(n.timepoint) for n in tracks_dict[p]) >= int(kept[0].timepoint):
            continue  # P lives on past the "division": the continuation would overlap it
        daughter = split(q, t)
        if daughter is None:
            continue
        for n in tracks_dict[p]:
            if getattr(n, "children_ids", None):
                n.children_ids = [k for k in n.children_ids if k not in (keep, stolen)]
        # P never divided: A carries on its track, and A's own daughters become P's.
        del tracks_dict[keep]
        kept[0].parent_id = kept[0].parent_object_number = kept[0].parent_image_number = None
        for n in kept:
            n.track_id = p
        for k in {int(c) for n in kept for c in (getattr(n, "children_ids", None) or [])}:
            for m in tracks_dict.get(k, ()):
                if getattr(m, "parent_id", None) == keep:
                    m.parent_id = p
        tracks_dict[p] = [*tracks_dict[p], *kept]
        moves.append((keep, p, int(kept[0].timepoint)))
        adopt(q, daughter)
        adopt(q, stolen)
        logger.info(
            "T%d: stolen daughter -- track %s did not divide (%s continues it), track %s divides into %s + %s",
            t,
            p,
            keep,
            q,
            daughter,
            stolen,
        )
    return moves
