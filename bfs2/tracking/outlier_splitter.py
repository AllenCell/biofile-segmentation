"""Outlier step splitter for tracking post-processing.

This module identifies and splits tracks at single-step "teleport" events where
a nucleus appears to jump an unrealistic distance in a single frame. These are
typically segmentation errors or track linking mistakes.

Algorithm:
- For each track, compute frame-to-frame displacement distances
- Compute threshold = max(1.5 × base_diameter, median + k_sigma × std)
- Split track at any step exceeding this threshold
- Assign new track IDs to split segments

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2667-2688
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def split_tracks_on_outlier_steps(
    tracks: dict[int, list],
    next_track_id: int,
    k_sigma: float = 4.0,
    avg_diameter: Optional[float] = None,
    search_radius: float = 50.0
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

    Returns
    -------
    tuple[Dict[int, List], int]
        - Updated tracks dictionary with split tracks
        - Updated next_track_id

    Notes
    -----
    Original implementation lines: 2667-2688

    The threshold is computed as:
        threshold = max(1.5 × base, median(displacements) + k_sigma × std(displacements))

    where base = avg_diameter if available, else search_radius.

    Only tracks with length >= 3 are considered for splitting.

    Examples
    --------
    >>> tracks = {1: [nucleus_t0, nucleus_t1, nucleus_t2]}
    >>> new_tracks, new_id = split_tracks_on_outlier_steps(tracks, next_track_id=2)
    """
    new_tracks = {}
    split_count = 0

    for tid, nuclei_list in list(tracks.items()):
        # Skip short tracks
        if len(nuclei_list) < 3:
            continue

        # Extract centroids and compute frame-to-frame displacements
        centroids = np.asarray([n.centroid for n in nuclei_list], dtype=float)
        displacements = np.linalg.norm(np.diff(centroids, axis=0), axis=1)

        if displacements.size == 0:
            continue

        # Compute outlier threshold
        median_disp = np.median(displacements)
        std_disp = np.std(displacements) if displacements.size > 1 else 0.0

        base_threshold = avg_diameter if avg_diameter is not None else search_radius
        threshold = max(1.5 * base_threshold, median_disp + k_sigma * std_disp)

        # Find first outlier step
        outlier_indices = np.where(displacements > threshold)[0]

        if outlier_indices.size == 0:
            continue

        # Split at first outlier
        split_idx = outlier_indices[0]

        # Keep first part in original track (up to and including split_idx)
        head = nuclei_list[:split_idx + 1]
        tail = nuclei_list[split_idx + 1:]

        # Update original track to keep only head
        tracks[tid] = head

        # Create new track for tail
        new_tid = next_track_id
        next_track_id += 1

        # Update track IDs for tail nuclei
        for nucleus in tail:
            nucleus.track_id = new_tid

        new_tracks[new_tid] = tail
        split_count += 1

        logger.debug(
            f"Split track {tid} at step {split_idx}: "
            f"displacement={displacements[split_idx]:.1f} > threshold={threshold:.1f}"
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
            avg_diameter=getattr(self, 'avg_diameter', None),
            search_radius=self.search_radius
        )

    # Bind method to instance
    import types
    tracker_instance.split_on_outlier_step = types.MethodType(split_on_outlier_step, tracker_instance)
