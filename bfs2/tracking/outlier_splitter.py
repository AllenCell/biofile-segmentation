"""Outlier step splitter for tracking post-processing.

This module identifies and splits tracks at single-step "teleport" events where
a nucleus appears to jump an unrealistic distance in a single frame. These are
typically segmentation errors or track linking mistakes.

Algorithm:
- For each track, compute frame-to-frame displacement distances, scaling z by
  ``z_scale`` so an anisotropic voxel grid is measured in lateral-pixel units
- Compute threshold = max(1.5 × base_diameter, median + k_sigma × robust_sigma)
  where ``robust_sigma = max(1.4826 × MAD, 0.1 × median)``; the sample standard
  deviation is inflated by the very teleports it is meant to detect, and the
  0.1 × median floor keeps the threshold off the median when MAD collapses to 0
- Split the track at *every* step exceeding this threshold
- Assign new track IDs to split segments

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2667-2688
"""

import logging
import math

from bfs2.utils.xp import get_array_module

logger = logging.getLogger(__name__)

# Lower bound on the robust scale, as a fraction of the median displacement. MAD
# is exactly 0 whenever more than half the steps are identical, and a zero scale
# turns the threshold into "anything above the median", splitting on rounding
# noise. See split_tracks_on_outlier_steps.
_MIN_RELATIVE_SCALE = 0.1


def split_tracks_on_outlier_steps(
    tracks: dict[int, list],
    next_track_id: int,
    k_sigma: float = 4.0,
    avg_diameter: float | None = None,
    search_radius: float = 50.0,
    z_scale: float = 1.0,
) -> tuple[dict[int, list], int]:
    """Split tracks at single-step outlier displacements.

    Identifies tracks with single extreme displacement steps and splits them
    into separate tracks at those points. This removes "teleport" artifacts
    caused by incorrect linking or segmentation errors.

    Parameters
    ----------
    tracks : Dict[int, List]
        Dictionary mapping track_id to list of Nucleus objects.
        Each Nucleus must have a .centroid attribute (z, y, x).
    next_track_id : int
        Next available track ID for new split segments.
    k_sigma : float, optional
        Outlier threshold in standard deviations, by default 4.0.
        Higher values are more conservative (fewer splits).
    avg_diameter : Optional[float], optional
        Average nucleus diameter for baseline threshold, by default None.
        If None, uses search_radius instead.
    search_radius : float, optional
        Fallback baseline if avg_diameter not available, by default 50.0.
    z_scale : float, optional
        Anisotropy weight for the z component of each displacement, by default
        1.0 (isotropic). Same meaning as in
        :func:`bfs2.tracking.plausibility_gates.check_plausible_link` — e.g.
        3.125 when one z-slice equals 3.125 lateral pixels. Without it a z-only
        teleport is measured in slice indices while the threshold is in lateral
        pixels, so deep jumps are never split.

    Returns
    -------
    tuple[Dict[int, List], int]
        - Updated tracks dictionary with split tracks
        - Updated next_track_id

    Notes
    -----
    Original implementation lines: 2667-2688

    The threshold is computed as:
        robust_sigma = max(1.4826 × MAD(d), _MIN_RELATIVE_SCALE × median(d))
        threshold    = max(1.5 × base, median(d) + k_sigma × robust_sigma)

    where base = avg_diameter if available, else search_radius, and d are the
    z-scaled displacements. The scale is the median absolute deviation rather
    than the sample standard deviation: a track containing teleports has its
    std inflated by those same teleports, so the threshold outruns them and
    nothing is split (a 12-step track with two 300-unit jumps among 2-unit
    steps yields median+4·std = 446 and zero splits). MAD is unaffected by a
    minority of extreme steps. The scale is floored at
    ``_MIN_RELATIVE_SCALE × median(d)`` because MAD is exactly 0 whenever more
    than half the steps are identical, which would otherwise flag any step above
    the median as a teleport.

    Every outlier step is split, not just the first — a track with two
    teleports becomes three segments.

    Only tracks with length >= 3 are considered for splitting.

    Raises
    ------
    ValueError
        If ``z_scale`` is not a finite number greater than 0. ``NucleusTracker``
        already refuses those values at construction, but this function is public
        (``bfs2.tracking.split_tracks_on_outlier_steps``) and is also reached via
        ``add_outlier_splitter_method``, so direct callers bypass that guard.
        ``z_scale=0`` multiplies the z displacement away, leaving an axial
        teleport indistinguishable from no motion at all.

    Examples
    --------
    >>> tracks = {1: [nucleus_t0, nucleus_t1, nucleus_t2]}
    >>> new_tracks, new_id = split_tracks_on_outlier_steps(tracks, next_track_id=2)
    """
    try:
        z_scale = float(z_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid z_scale={z_scale!r}. Set z_scale to a finite value greater than 0 "
            f"(= voxel_z_um / voxel_xy_um, e.g. 3.125; use 1.0 for isotropic voxels)."
        ) from exc
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError(
            f"Invalid z_scale={z_scale!r}. Set z_scale to a finite value greater than 0 "
            f"(= voxel_z_um / voxel_xy_um, e.g. 3.125; use 1.0 for isotropic voxels)."
        )

    xp = get_array_module()
    new_tracks = {}
    split_count = 0

    for tid, nuclei_list in list(tracks.items()):
        # Skip short tracks
        if len(nuclei_list) < 3:
            continue

        # Extract centroids and compute frame-to-frame displacements. Scale the z
        # component so the distance is in lateral-pixel units, matching the
        # avg_diameter / search_radius the threshold floor is expressed in.
        centroids = xp.asarray([n.centroid for n in nuclei_list], dtype=float)
        steps = xp.diff(centroids, axis=0)
        steps[:, 0] *= z_scale
        displacements = xp.linalg.norm(steps, axis=1)

        if displacements.size == 0:
            continue

        # Compute outlier threshold. Use a robust scale (MAD): the sample std is
        # inflated by the very teleports being detected, which pushes the
        # threshold above them and yields zero splits.
        median_disp = float(xp.median(displacements))
        mad = float(xp.median(xp.abs(displacements - median_disp)))
        # MAD collapses to exactly 0 on a track of near-identical steps, which
        # would make the threshold razor-thin (steps [40,40,40,41] would split).
        # Floor it relative to the typical step so a step must be meaningfully
        # larger than typical, not merely different.
        robust_sigma = max(1.4826 * mad, _MIN_RELATIVE_SCALE * median_disp)

        base_threshold = avg_diameter if avg_diameter is not None else search_radius
        threshold = max(1.5 * base_threshold, median_disp + k_sigma * robust_sigma)

        # Split at EVERY outlier step, not just the first: a track that teleports
        # twice was previously left with the second teleport intact.
        outlier_indices = xp.where(displacements > threshold)[0]

        if outlier_indices.size == 0:
            continue

        segments = []
        seg_start = 0
        for split_idx in outlier_indices.tolist():
            segments.append(nuclei_list[seg_start : split_idx + 1])
            seg_start = split_idx + 1
        segments.append(nuclei_list[seg_start:])

        # First segment stays on the original track id; the rest get new ids.
        tracks[tid] = segments[0]
        for segment in segments[1:]:
            new_tid = next_track_id
            next_track_id += 1
            for nucleus in segment:
                nucleus.track_id = new_tid
            new_tracks[new_tid] = segment

        split_count += 1

        logger.debug(
            "Split track %d into %d segments at steps %s (displacements=%s > threshold=%.1f, z_scale=%.3f)",
            tid,
            len(segments),
            outlier_indices.tolist(),
            xp.round(displacements[outlier_indices], 1).tolist(),
            threshold,
            z_scale,
        )

    # Merge new tracks into original dictionary
    tracks.update(new_tracks)

    if split_count > 0:
        logger.info(f"Split {split_count} tracks on outlier steps (k_sigma={k_sigma})")

    return tracks, next_track_id


def add_outlier_splitter_method(tracker_instance):
    """Dynamically add split_on_outlier_step method to a NucleusTracker instance.

    This is for backward compatibility with tracker instances that may not
    have the method built-in.

    Parameters
    ----------
    tracker_instance : NucleusTracker
        The tracker instance to augment.

    Notes
    -----
    Original implementation: Lines 2662-2689
    """

    def split_on_outlier_step(self, k_sigma: float = 4.0):
        """Split tracks at outlier displacement steps."""
        self.tracks, self.next_track_id = split_tracks_on_outlier_steps(
            tracks=self.tracks,
            next_track_id=self.next_track_id,
            k_sigma=k_sigma,
            avg_diameter=getattr(self, "avg_diameter", None),
            search_radius=self.search_radius,
            z_scale=getattr(self, "z_scale", 1.0),
        )

    # Bind method to instance
    import types

    tracker_instance.split_on_outlier_step = types.MethodType(split_on_outlier_step, tracker_instance)
