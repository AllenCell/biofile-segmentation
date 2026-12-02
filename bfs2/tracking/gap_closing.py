"""Gap closing for nucleus tracking.

This module implements track re-linking across missing frames. When a nucleus
temporarily disappears (e.g., goes out of focus), gap closing attempts to
reconnect it to the same track when it reappears.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 1359-1363, 1463-1534
"""

import logging

import numpy as np

# Device-aware: cupy imports fine on a host with no usable GPU and only fails
# on the first kernel launch, so gate on the probe, not on the import.
from bfs2.utils.xp import HAS_CUPY as USE_GPU

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import cupy as cp
except ImportError:
    cp = None


def close_gaps_across_skip(
    t_prev: int,
    t_next: int,
    timepoint_nuclei: dict[int, list],
    tracks_dict: dict[int, list],
    plausibility_check_gap_fn,
    avg_diameter: float | None,
    search_radius: float,
    max_volume_ratio: float = 5.0,
    z_scale: float = 1.0,
) -> None:
    """Close gaps across a single missing frame.

    Attempts to link tracks that ended at t_prev to nuclei at t_next if they
    pass strict distance and volume checks.

    Original lines: 1463-1534, also referenced in 1359-1363

    Parameters
    ----------
    t_prev : int
        Previous timepoint (before gap).
    t_next : int
        Next timepoint (after gap).
    timepoint_nuclei : Dict[int, List]
        Dictionary mapping timepoint to list of nuclei.
    tracks_dict : Dict[int, List]
        Dictionary mapping track_id to list of nuclei (modified in-place).
    plausibility_check_gap_fn : callable
        Function(prev_nucleus, next_nucleus, frames=2) -> bool.
    avg_diameter : Optional[float]
        Average nucleus diameter in pixels.
    search_radius : float
        Maximum search distance (fallback).
    max_volume_ratio : float, optional
        Maximum area ratio to allow, by default 5.0.
    z_scale : float, optional
        Anisotropy ratio (voxel_z_um / voxel_xy_um) applied to the Z component
        of centroid distances so the proximity gate matches the scaled metric
        used by the per-frame matcher and plausibility gates, by default 1.0.
    """
    prev_nuclei = timepoint_nuclei.get(t_prev, [])
    next_nuclei = timepoint_nuclei.get(t_next, [])

    if not prev_nuclei or not next_nuclei:
        return

    # Identify tracks that ended at t_prev
    candidate_track_ids: set[int] = set()
    for track_id, nuclei_list in tracks_dict.items():
        if nuclei_list and nuclei_list[-1].timepoint == t_prev:
            candidate_track_ids.add(track_id)

    if not candidate_track_ids:
        return

    # Build centroid and area maps for candidates
    prev_centroids: dict[int, np.ndarray] = {}
    prev_areas: dict[int, float] = {}

    for n in prev_nuclei:
        if n.track_id in candidate_track_ids and n.centroid is not None:
            prev_centroids[n.track_id] = np.array(n.centroid, dtype=np.float32)
            prev_areas[n.track_id] = float(max(n.area, 1))

    # Build arrays for next frame
    next_centroids = np.array([n.centroid for n in next_nuclei], dtype=np.float32)
    next_areas = np.array([max(n.area, 1) for n in next_nuclei], dtype=np.float32)

    # Proximity gate: same as single-frame distance rescue
    if avg_diameter is not None:
        gate = 0.6 * avg_diameter
    else:
        gate = 0.6 * search_radius

    # For each candidate track, find nearest next nucleus
    for track_id, p_cent in prev_centroids.items():
        if p_cent is None or np.any(np.isnan(p_cent)):
            continue

        # Compute distances (GPU if available). Centroids are (z, y, x); scale
        # the Z component by z_scale so anisotropic voxels are measured in the
        # same metric as the per-frame matcher/plausibility gates (T5).
        z_weight = np.array([z_scale, 1.0, 1.0], dtype=np.float32)
        try:
            if USE_GPU:
                diff = (cp.asarray(next_centroids) - cp.asarray(p_cent)) * cp.asarray(z_weight)
                dists = cp.asnumpy(cp.linalg.norm(diff, axis=1))
            else:
                dists = np.linalg.norm((next_centroids - p_cent) * z_weight, axis=1)
        except Exception:
            dists = np.linalg.norm((next_centroids - p_cent) * z_weight, axis=1)

        if dists.size == 0:
            continue

        j = int(np.argmin(dists))
        d = float(dists[j])

        if d > gate:
            continue

        # Volume ratio check
        prev_area = prev_areas[track_id]
        next_area = float(next_areas[j])
        volume_ratio = max(prev_area, next_area) / max(min(prev_area, next_area), 1.0)

        if volume_ratio > max_volume_ratio:
            continue

        # Plausibility check with relaxed limits (2-frame span)
        n_next = next_nuclei[j]
        try:
            last_nucleus = tracks_dict[track_id][-1]
            if not plausibility_check_gap_fn(last_nucleus, n_next, frames=2):
                continue
        except Exception:
            continue

        # Link: append next nucleus to track.
        # Accept the link when the next nucleus is unassigned, already on this
        # track, or currently heads its own freshly-created single-frame track.
        # The last case happens on the local matching path (T1), where unmatched
        # nuclei are given a throwaway new track id before gap closing runs; that
        # placeholder track is discarded here so the nucleus is not duplicated.
        existing_id = n_next.track_id
        is_throwaway_single = (
            existing_id is not None
            and existing_id != track_id
            and existing_id in tracks_dict
            and len(tracks_dict[existing_id]) == 1
            and tracks_dict[existing_id][0] is n_next
        )
        if existing_id is None or existing_id == track_id or is_throwaway_single:
            if is_throwaway_single:
                del tracks_dict[existing_id]
            n_next.track_id = track_id
            last_len = tracks_dict[track_id][-1].track_length if tracks_dict[track_id] else 1
            n_next.track_length = last_len + 1
            # Record parent linkage from the last nucleus in the track
            last_nucleus = tracks_dict[track_id][-1]
            n_next.parent_object_number = last_nucleus.label_id
            n_next.parent_image_number = last_nucleus.timepoint
            tracks_dict[track_id].append(n_next)
