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
