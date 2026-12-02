"""CellProfiler-compatible tracking statistics (FULLY GPU-optimized for 3D).

All computations are batched and run on GPU using CuPy for maximum performance.
Handles arbitrary number of tracks with variable lengths efficiently.

This module provides:
- compute_trajectories_batch_gpu(): Per-frame trajectory vectors and distances
- compute_track_statistics_gpu(): Full CellProfiler-compatible statistics
- compute_frame_statistics_gpu(): Per-frame summary statistics
- generate_statistics_dataframe(): Export to DataFrame format

Output: tracking_statistics.csv
-----------------------------------------
Per-nucleus per-frame row with columns:

  position              Scene/position identifier
  timepoint             Frame number (1-indexed)
  object_id             Segmentation label ID in this frame
  track_id              Assigned track ID (persists across frames)
  centroid_z/y/x        3D centroid coordinates
  area                  Nucleus volume in voxels (in every unit mode)
  volume_um3            Nucleus volume in um^3 (when voxel sizes are known)
  volume_ratio_to_median  area / median_area_at_this_timepoint (drops during a division wave)
  lifetime              Frames elapsed since track started
  final_age             Same as lifetime, only on the last frame of a track
  integrated_distance   Cumulative path length from track start
  displacement          Straight-line distance from track start
  linearity             displacement / integrated_distance (1.0 = straight line)
  trajectory_x/y/z      Frame-to-frame displacement vector (0.0 on first frame)
  distance_traveled     Frame-to-frame distance (0.0 on first frame)
  parent_object_number  Label ID of parent nucleus (only for mitosis daughters)
  parent_image_number   Timepoint of parent nucleus (only for mitosis daughters)
  units                 Distance units ("um" or "voxel")

Output: frame_statistics.csv
-----------------------------------------
Per-timepoint summary with columns:

  timepoint             Frame number
  new_object_count      Nuclei that started new tracks (no parent linkage)
  lost_object_count     Previous-frame nuclei not linked to any current nucleus
  split_object_count    Daughter nuclei from mitosis (parent_id set)
  merged_object_count   Nuclei that jumped to >= 1.6x their own track's recent volume
                        (no history: > 2x the frame median)
  merged_object_ids     Semicolon-separated segmentation label IDs of merged nuclei
  merged_track_ids      Semicolon-separated track IDs of merged nuclei (tracked-mask values)
  total_objects         Total nuclei at this timepoint
  position              Scene/position identifier
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

# GPU support. The orchestrator calls this module with a hardcoded use_gpu=True
# and wraps the whole statistics block in `except Exception`, so gating on the
# import instead of the device probe meant a device-less host silently produced
# no tracking or frame statistics at all -- only a WARNING in the log.
from bfs2.utils.xp import HAS_CUPY

if TYPE_CHECKING:
    from .nucleus_tracker import Nucleus

logger = logging.getLogger(__name__)

try:
    import cupy as cp
except ImportError:
    cp = None


def compute_trajectories_batch_gpu(
    tracks: dict[int, list[Nucleus]],
    use_gpu: bool = True,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Compute trajectory vectors for all nuclei in batch using GPU.

    This modifies the Nucleus objects in-place, setting:
    - trajectory_x, trajectory_y, trajectory_z
    - distance_traveled

    Parameters
    ----------
    tracks : dict[int, list[Nucleus]]
        Dictionary mapping track_id to list of Nucleus objects.
    use_gpu : bool
        Use GPU acceleration if available.
    spacing_zyx : tuple[float, float, float]
        Voxel spacing in (z, y, x) order. Default (1,1,1) gives raw voxel
        distances. Pass physical spacing (e.g. µm) for calibrated output.
    """
    xp = cp if (use_gpu and HAS_CUPY) else np

    # Collect all nuclei that have parents (within same track)
    nuclei_with_parents: list[tuple[Nucleus, Nucleus]] = []

    for _track_id, nuclei_list in tracks.items():
        sorted_nuclei = sorted(nuclei_list, key=lambda n: n.timepoint)
        for i in range(1, len(sorted_nuclei)):
            curr = sorted_nuclei[i]
            prev = sorted_nuclei[i - 1]
            if curr.centroid is not None and prev.centroid is not None:
                nuclei_with_parents.append((curr, prev))

    if not nuclei_with_parents:
        return

    n_pairs = len(nuclei_with_parents)

    # Build batch arrays on the HOST first, then transfer once.
    # N09: assigning row-by-row into a device array costs one host->device
    # round-trip per nucleus. The staging buffers are deliberately numpy (this
    # is the host side of the transfer); the values are bit-identical because
    # both paths store the same float32 rounding of the centroid tuples.
    curr_host = np.zeros((n_pairs, 3), dtype=np.float32)
    prev_host = np.zeros((n_pairs, 3), dtype=np.float32)

    for i, (curr, prev) in enumerate(nuclei_with_parents):
        curr_host[i] = curr.centroid
        prev_host[i] = prev.centroid

    curr_centroids = xp.asarray(curr_host)
    prev_centroids = xp.asarray(prev_host)

    # GPU batch computation: trajectory = curr - prev
    trajectories = curr_centroids - prev_centroids  # (n_pairs, 3)

    # Scale by voxel spacing for physical distance computation
    spacing = xp.asarray(spacing_zyx, dtype=xp.float32)
    scaled_trajectories = trajectories * spacing

    # GPU batch computation: distance = magnitude of scaled trajectory
    distances = xp.sqrt(xp.sum(scaled_trajectories**2, axis=1))  # (n_pairs,)

    # Transfer back to CPU and assign to nuclei
    if HAS_CUPY and use_gpu:
        scaled_trajectories = cp.asnumpy(scaled_trajectories)
        distances = cp.asnumpy(distances)

    for i, (curr, _prev) in enumerate(nuclei_with_parents):
        # Centroid order is (z, y, x), so trajectory order matches
        curr.trajectory_z = float(scaled_trajectories[i, 0])
        curr.trajectory_y = float(scaled_trajectories[i, 1])
        curr.trajectory_x = float(scaled_trajectories[i, 2])
        curr.distance_traveled = float(distances[i])


def compute_track_statistics_gpu(
    tracks: dict[int, list[Nucleus]],
    use_gpu: bool = True,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[int, dict]:
    """Compute ALL CellProfiler statistics using fully GPU-optimized batch operations.

    GPU Operations:
    - Batch all track centroids into contiguous arrays
    - Compute all displacements in parallel
    - Compute all integrated distances in parallel
    - Compute all linearity values in parallel

    Parameters
    ----------
    tracks : dict[int, list[Nucleus]]
        Dictionary mapping track_id to list of Nucleus objects.
    use_gpu : bool
        Use GPU acceleration if available.
    spacing_zyx : tuple[float, float, float]
        Voxel spacing in (z, y, x) order. Default (1,1,1) gives raw voxel
        distances. Pass physical spacing (e.g. µm) for calibrated output.

    Returns
    -------
    dict[int, dict]
        Dictionary mapping track_id to statistics dict containing:
        - per_frame: list of per-nucleus statistics
        - track_summary: aggregate track statistics
    """
    xp = cp if (use_gpu and HAS_CUPY) else np

    if not tracks:
        return {}

    compute_trajectories_batch_gpu(tracks, use_gpu, spacing_zyx=spacing_zyx)

    # Pre-compute median area per timepoint for volume_ratio_to_median
    _tp_areas: dict[int, list[float]] = {}
    for _track_id, nuclei_list in tracks.items():
        for n in nuclei_list:
            if n.area and n.area > 0:
                _tp_areas.setdefault(n.timepoint, []).append(float(n.area))
    timepoint_median_area: dict[int, float] = {}
    for tp, areas in _tp_areas.items():
        timepoint_median_area[tp] = float(np.median(areas))

    # Flatten variable-length tracks into a single batch for GPU computation.
    track_data: list[tuple[int, list[Nucleus]]] = []
    total_nuclei = 0

    for track_id, nuclei_list in tracks.items():
        if not nuclei_list:
            continue
        sorted_nuclei = sorted(nuclei_list, key=lambda n: n.timepoint)
        track_data.append((track_id, sorted_nuclei))
        total_nuclei += len(sorted_nuclei)

    if total_nuclei == 0:
        return {}

    # all_centroids[i] = centroid of nucleus i (flat across tracks);
    # track_boundaries[t] = (track_id, start_idx, end_idx) for track t.
    # N09: fill on the HOST, then transfer once. Row-by-row assignment into a
    # device array costs one host->device round-trip per nucleus. Nuclei with a
    # missing centroid keep the all-zero row, exactly as before.
    all_centroids_host = np.zeros((total_nuclei, 3), dtype=np.float32)
    # (track_id, start, end, sorted_nuclei) — carry the nuclei list so the
    # per-track loop below doesn't do an O(T) scan of track_data per track.
    track_boundaries: list[tuple[int, int, int, list[Nucleus]]] = []

    idx = 0
    for track_id, sorted_nuclei in track_data:
        start_idx = idx
        for nucleus in sorted_nuclei:
            if nucleus.centroid is not None:
                all_centroids_host[idx] = nucleus.centroid
            idx += 1
        track_boundaries.append((track_id, start_idx, idx, sorted_nuclei))

    all_centroids = xp.asarray(all_centroids_host)

    # Scale centroids by voxel spacing for physical distance computation
    spacing = xp.asarray(spacing_zyx, dtype=xp.float32)
    all_centroids = all_centroids * spacing

    results = {}

    for track_id, start_idx, end_idx, sorted_nuclei in track_boundaries:
        n_frames = end_idx - start_idx
        if n_frames == 0:
            continue

        # Extract this track's centroids (still on GPU, already scaled)
        track_centroids = all_centroids[start_idx:end_idx]  # (n_frames, 3)

        # GPU: Compute displacement from start position for all frames at once
        start_pos = track_centroids[0:1]  # Keep dims for broadcasting
        displacements = xp.sqrt(xp.sum((track_centroids - start_pos) ** 2, axis=1))

        # GPU: Compute frame-to-frame distances
        if n_frames > 1:
            frame_diffs = xp.diff(track_centroids, axis=0)  # (n_frames-1, 3)
            frame_dists = xp.sqrt(xp.sum(frame_diffs**2, axis=1))  # (n_frames-1,)
            # Integrated distance: cumulative sum with 0 prepended
            integrated_dists = xp.concatenate([xp.array([0.0], dtype=xp.float32), xp.cumsum(frame_dists)])
        else:
            integrated_dists = xp.array([0.0], dtype=xp.float32)

        # GPU: Compute linearity = displacement / integrated_distance
        # Handle division by zero
        linearity = xp.where(
            integrated_dists > 1e-10, displacements / integrated_dists, xp.where(displacements < 1e-10, 1.0, 0.0)
        )
        linearity = xp.clip(linearity, 0.0, 1.0)

        # Transfer results to CPU
        if HAS_CUPY and use_gpu:
            displacements = cp.asnumpy(displacements)
            integrated_dists = cp.asnumpy(integrated_dists)
            linearity = cp.asnumpy(linearity)

        # Build per-frame statistics using this track's nuclei (carried in the
        # boundary tuple, so no O(T) scan of track_data per track).
        per_frame = []
        for i, nucleus in enumerate(sorted_nuclei):
            centroid = nucleus.centroid if nucleus.centroid is not None else (0.0, 0.0, 0.0)
            frame_stats = {
                "timepoint": nucleus.timepoint,
                "object_id": nucleus.label_id,
                "track_id": track_id,
                # Centroid position (z, y, x order in Nucleus), scaled to physical units
                "centroid_z": round(float(centroid[0]) * float(spacing_zyx[0]), 3),
                "centroid_y": round(float(centroid[1]) * float(spacing_zyx[1]), 3),
                "centroid_x": round(float(centroid[2]) * float(spacing_zyx[2]), 3),
                "area": nucleus.area,
                "volume_ratio_to_median": (
                    round(nucleus.area / timepoint_median_area[nucleus.timepoint], 3)
                    if nucleus.area
                    and nucleus.area > 0
                    and nucleus.timepoint in timepoint_median_area
                    and timepoint_median_area[nucleus.timepoint] > 0
                    else None
                ),
                # CellProfiler metrics
                "lifetime": i + 1,
                "integrated_distance": float(integrated_dists[i]),
                "displacement": float(displacements[i]),
                "linearity": float(linearity[i]),
                # Trajectory (already computed)
                "trajectory_x": nucleus.trajectory_x,
                "trajectory_y": nucleus.trajectory_y,
                "trajectory_z": nucleus.trajectory_z,
                "distance_traveled": nucleus.distance_traveled,
                # Parent linkage (only for daughter nuclei from mitosis)
                "parent_object_number": nucleus.parent_object_number if nucleus.parent_id is not None else None,
                "parent_image_number": nucleus.parent_image_number if nucleus.parent_id is not None else None,
                # Final age (only on last frame)
                "final_age": None,
            }
            per_frame.append(frame_stats)

        # Set final_age on last frame
        if per_frame:
            per_frame[-1]["final_age"] = per_frame[-1]["lifetime"]

        results[track_id] = {
            "per_frame": per_frame,
            "track_summary": {
                "total_lifetime": n_frames,
                "total_distance": float(integrated_dists[-1]),
                "final_displacement": float(displacements[-1]),
                "final_linearity": float(linearity[-1]),
                "start_timepoint": sorted_nuclei[0].timepoint if sorted_nuclei else None,
                "end_timepoint": sorted_nuclei[-1].timepoint if sorted_nuclei else None,
            },
        }

    return results


# Merge detection (compute_frame_statistics_gpu). A merge is a jump to >= MERGE_STEP_RATIO x
# the median of the track's previous MERGE_HISTORY_FRAMES detections, by an object that is also
# >= MERGE_MIN_FRAME_RATIO x the frame median (so a small fragment doubling is not a merge).
# Measured on the AICS61 lattice series: 14 of the 15 jumps >= 1.6x covered 2-3 nuclei of the
# previous frame. Objects without history use MERGE_NO_HISTORY_RATIO x the frame median.
MERGE_STEP_RATIO = 1.6
MERGE_MIN_FRAME_RATIO = 1.5
MERGE_NO_HISTORY_RATIO = 2.0
MERGE_HISTORY_FRAMES = 3


def _merge_ratio(n: Nucleus, median_area: float, prior_area: dict[int, float]) -> float | None:
    """How many times its reference volume ``n`` is, when that counts as a merge; else None.

    The reference is the track's recent volume (``prior_area``, keyed by ``id(n)``), or the
    frame median when the nucleus has no history.
    """
    if not n.area or n.area <= 0 or median_area <= 0:
        return None
    before = prior_area.get(id(n))
    if before:
        big_jump = n.area >= MERGE_STEP_RATIO * before and n.area >= MERGE_MIN_FRAME_RATIO * median_area
        return n.area / before if big_jump else None
    return n.area / median_area if n.area > MERGE_NO_HISTORY_RATIO * median_area else None


def compute_frame_statistics_gpu(
    tracks: dict[int, list[Nucleus]], timepoint_nuclei: dict[int, list[Nucleus]], use_gpu: bool = True
) -> dict[int, dict]:
    """Compute per-frame summary statistics (CellProfiler-compatible).

    GPU Operations:
    - Batch counting operations using GPU

    Parameters
    ----------
    tracks : dict[int, list[Nucleus]]
        Dictionary mapping track_id to list of Nucleus objects.
    timepoint_nuclei : dict[int, list[Nucleus]]
        Dictionary mapping timepoint to list of nuclei at that timepoint.
    use_gpu : bool
        Use GPU acceleration if available.

    Returns
    -------
    dict[int, dict]
        Dictionary mapping timepoint to frame statistics.
    """
    timepoints = sorted(timepoint_nuclei.keys())

    if not timepoints:
        return {}

    # Each nucleus's reference volume: median of its track's previous detections.
    prior_area: dict[int, float] = {}
    for track_nuclei in tracks.values():
        seq = sorted((n for n in track_nuclei if n.area and n.area > 0), key=lambda n: n.timepoint)
        for i in range(1, len(seq)):
            prior_area[id(seq[i])] = float(np.median([m.area for m in seq[max(0, i - MERGE_HISTORY_FRAMES) : i]]))

    # A detection's track from the tracks dict, for one whose own track_id was never set.
    track_of = {id(n): int(tid) for tid, track_nuclei in tracks.items() for n in track_nuclei}

    results = {}

    for t_idx, timepoint in enumerate(timepoints):
        nuclei = timepoint_nuclei.get(timepoint, [])

        # Count new objects: those without parent_object_number
        new_count = sum(1 for n in nuclei if n.parent_object_number is None)

        # Count splits: objects with parent_id (mitosis parent track)
        split_count = sum(1 for n in nuclei if n.parent_id is not None)

        # Compute population volume statistics for this frame
        curr_areas = [n.area for n in nuclei if n.area and n.area > 0]
        median_area = float(np.median(curr_areas)) if curr_areas else 0.0

        # Merge detection: an object suddenly much bigger than its OWN track was just
        # before. The frame median alone is not a stable reference -- during a division
        # wave it fell from ~1080 to ~780 um3 on a lattice series, so every large
        # pre-division nucleus passed "2x median": 241 flags over T195-263, of which the
        # masks confirmed 14 real merges. Objects with no track history (first frame, a
        # track's first detection) keep the 2x-frame-median rule.
        merged_object_ids: list[int] = []
        merged_track_ids: list[int] = []
        merged_object_ratios: dict[int, float] = {}

        for n in nuclei:
            ratio = _merge_ratio(n, median_area, prior_area)
            if ratio is not None and n.label_id and int(n.label_id) > 0:
                label = int(n.label_id)
                merged_object_ids.append(label)
                track_id = n.track_id if n.track_id is not None else track_of.get(id(n))
                if track_id is not None:
                    merged_track_ids.append(int(track_id))
                merged_object_ratios[label] = round(ratio, 2)
                logger.info(
                    f"  T{timepoint} merged candidate: label={label}, track={n.track_id}, "
                    f"vol={n.area}, {ratio:.2f}x its reference (frame median {median_area:.0f})"
                )

        # Count lost objects: previous frame nuclei not referenced as parents
        lost_count = 0
        if t_idx > 0:
            prev_timepoint = timepoints[t_idx - 1]
            prev_nuclei = timepoint_nuclei.get(prev_timepoint, [])

            # Build set of (image_number, object_number) references
            current_parent_refs = {
                (n.parent_image_number, n.parent_object_number) for n in nuclei if n.parent_object_number is not None
            }

            for prev_n in prev_nuclei:
                ref = (prev_n.timepoint, prev_n.label_id)
                if ref not in current_parent_refs:
                    lost_count += 1

        if merged_object_ids:
            logger.info(
                f"T{timepoint}: {len(merged_object_ids)} merged objects detected "
                f"(>= {MERGE_STEP_RATIO}x own track history, median_vol={median_area:.0f})"
            )

        results[timepoint] = {
            "timepoint": timepoint,
            "new_object_count": new_count,
            "lost_object_count": lost_count,
            "split_object_count": split_count,
            "merged_object_count": len(merged_object_ids),
            "merged_object_ids": ";".join(str(x) for x in merged_object_ids) if merged_object_ids else "",
            "merged_track_ids": ";".join(str(x) for x in merged_track_ids) if merged_track_ids else "",
            "merged_object_ratios": merged_object_ratios,
            "total_objects": len(nuclei),
        }

    return results


def generate_statistics_dataframe(
    track_stats: dict[int, dict],
    position_id: str = "",
    units: str = "voxel",
    voxel_volume_um3: float | None = None,
):
    """Generate per-object tracking statistics as a DataFrame.

    Parameters
    ----------
    track_stats : dict[int, dict]
        Output from compute_track_statistics_gpu().
    position_id : str
        Position identifier.
    units : str
        Unit label for distance columns (e.g. "voxel" or "um").
    voxel_volume_um3 : float | None
        Physical volume of one voxel. When given, a ``volume_um3`` column is added;
        ``area`` stays a voxel count in every unit mode.

    Returns
    -------
    pd.DataFrame
        DataFrame with all CellProfiler-compatible columns.
    """
    import pandas as pd

    rows = []
    for _track_id, stats in track_stats.items():
        for frame in stats.get("per_frame", []):
            frame["position"] = position_id
            rows.append(frame)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["units"] = units
    if voxel_volume_um3 and voxel_volume_um3 > 0 and "area" in df.columns:
        df["volume_um3"] = (df["area"].astype(float) * voxel_volume_um3).round(2)

    # Ensure column order matches CellProfiler convention
    column_order = [
        "position",
        "timepoint",
        "object_id",
        "track_id",
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "area",
        "volume_um3",
        "volume_ratio_to_median",
        "lifetime",
        "final_age",
        "integrated_distance",
        "displacement",
        "linearity",
        "trajectory_x",
        "trajectory_y",
        "trajectory_z",
        "distance_traveled",
        "parent_object_number",
        "parent_image_number",
        "units",
    ]

    # Only include columns that exist
    columns = [c for c in column_order if c in df.columns]
    return df[columns]


def generate_track_summary_dataframe(track_stats: dict[int, dict], position_id: str = ""):
    """Generate per-track summary statistics as a DataFrame.

    Parameters
    ----------
    track_stats : dict[int, dict]
        Output from compute_track_statistics_gpu().
    position_id : str
        Position identifier.

    Returns
    -------
    pd.DataFrame
        DataFrame with track-level summary statistics.
    """
    import pandas as pd

    rows = []
    for track_id, stats in track_stats.items():
        summary = stats.get("track_summary", {})
        row = {"position": position_id, "track_id": track_id, **summary}
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Ensure column order
    column_order = [
        "position",
        "track_id",
        "total_lifetime",
        "start_timepoint",
        "end_timepoint",
        "total_distance",
        "final_displacement",
        "final_linearity",
    ]

    # Only include columns that exist
    columns = [c for c in column_order if c in df.columns]
    return df[columns]
