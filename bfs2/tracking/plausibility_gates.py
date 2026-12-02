"""Plausibility gates for nucleus tracking.

This module implements physical constraints on nucleus motion between frames:
- Maximum 3D displacement (jump factor)
- Maximum z-slice change
- Anisotropic z-scaling for physically meaningful distances

These gates prevent spurious long-distance links (e.g., to apoptotic fragments
or out-of-focus nuclei).

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 813-859
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def check_plausible_link(
    prev_nucleus,
    curr_nucleus,
    avg_diameter: float | None,
    search_radius: float,
    max_jump_factor: float,
    max_z_step: float | None,
    z_scale: float,
    max_volume_ratio: float | None = 4.0,
) -> bool:
    """Check if a link between two nuclei is physically plausible.

    Enforces:
    1. Maximum 3D displacement: d <= max_jump_factor * base_distance
    2. Maximum z-step (optional): |Δz| <= max_z_step
    3. Volume conservation (optional): the two volumes differ by at most
       ``max_volume_ratio``

    The 3D distance is computed with z-scaling to account for axial anisotropy:
        d = sqrt((z_scale * Δz)² + Δy² + Δx²)

    Original lines: 813-835

    Parameters
    ----------
    prev_nucleus
        Nucleus object from previous frame with centroid attribute.
    curr_nucleus
        Nucleus object from current frame with centroid attribute.
    avg_diameter : Optional[float]
        Average nucleus diameter in pixels (from first frame). If None, uses
        search_radius as fallback.
    search_radius : float
        Maximum search distance (fallback for avg_diameter).
    max_jump_factor : float
        Multiplier for maximum allowed displacement. Typical: 1.6-2.0.
    max_z_step : Optional[float]
        Maximum allowed absolute change in z-index. None to disable.
    z_scale : float
        Weight for z-distance to account for anisotropy. E.g., 3.125 for
        40x water immersion Nikon data where 1 z-slice = 3.125 lateral pixels.

    Returns
    -------
    bool
        True if the link is plausible, False otherwise.
    """
    try:
        if prev_nucleus.centroid is None or curr_nucleus.centroid is None:
            return False

        dz = float(abs(curr_nucleus.centroid[0] - prev_nucleus.centroid[0]))
        dy = float(abs(curr_nucleus.centroid[1] - prev_nucleus.centroid[1]))
        dx = float(abs(curr_nucleus.centroid[2] - prev_nucleus.centroid[2]))

        # 3D distance with anisotropic z-scaling
        d = float(np.sqrt((z_scale * dz) ** 2 + dy**2 + dx**2))

        # Base distance for jump limit
        base = float(avg_diameter) if avg_diameter is not None else float(search_radius)
        jump_limit = max(max_jump_factor * base, 1.0)

        if d > jump_limit:
            return False

        # Optional z-step limit (in slice indices, not scaled)
        if max_z_step is not None and dz > max_z_step:
            return False

        # Volume conservation. The matcher gated on geometry alone, so a piece of
        # apoptotic debris sitting next to a telophase nucleus could be linked
        # into it -- annotated on the lattice series as tracks whose volume jumps
        # from 26-48 um3 to 459-1569 um3 in one frame.
        #
        # The default is deliberately loose. A genuine link's volume ratio is
        # 1.02 at the median and 2.85 at p99.9 over 38,107 real links, and the
        # CONTINUATION half of a division sits near 2.0 (the parent loses ~53% of
        # its volume) -- rejecting those would break division detection, which
        # runs after assignment and needs the continuation to exist. 4.0 clears
        # both, rejects 0.04% of real links, and still catches the debris.
        if max_volume_ratio and max_volume_ratio > 0:
            prev_area = float(getattr(prev_nucleus, "area", 0) or 0)
            curr_area = float(getattr(curr_nucleus, "area", 0) or 0)
            if prev_area > 0 and curr_area > 0:
                ratio = max(prev_area, curr_area) / min(prev_area, curr_area)
                if ratio > max_volume_ratio:
                    return False

        return True

    except Exception as e:
        logger.debug(f"Plausibility check failed: {e}")
        return False


def check_plausible_link_gap(
    prev_nucleus,
    next_nucleus,
    avg_diameter: float | None,
    search_radius: float,
    max_jump_factor: float,
    max_z_step: float | None,
    z_scale: float,
    frames_spanned: int = 2,
) -> bool:
    """Check plausibility for a link spanning multiple frames (gap closing).

    Relaxes constraints linearly with the number of frames spanned. E.g., for
    a 2-frame gap, allows 2x the jump limit and 2x the z-step.

    Original lines: 837-859

    Parameters
    ----------
    prev_nucleus
        Nucleus object from earlier frame.
    next_nucleus
        Nucleus object from later frame (after gap).
    avg_diameter : Optional[float]
        Average nucleus diameter in pixels.
    search_radius : float
        Maximum search distance (fallback).
    max_jump_factor : float
        Base multiplier for maximum displacement.
    max_z_step : Optional[float]
        Base maximum z-index change. None to disable.
    z_scale : float
        Weight for z-distance (anisotropy).
    frames_spanned : int, optional
        Number of frames between prev and next nucleus, by default 2.

    Returns
    -------
    bool
        True if the link is plausible given the gap duration.
    """
    try:
        if prev_nucleus.centroid is None or next_nucleus.centroid is None:
            return False

        dz = float(abs(next_nucleus.centroid[0] - prev_nucleus.centroid[0]))
        dy = float(abs(next_nucleus.centroid[1] - prev_nucleus.centroid[1]))
        dx = float(abs(next_nucleus.centroid[2] - prev_nucleus.centroid[2]))

        d = float(np.sqrt((z_scale * dz) ** 2 + dy**2 + dx**2))

        # Scale jump limit by number of frames
        base = float(avg_diameter) if avg_diameter is not None else float(search_radius)
        factor = max(1, int(frames_spanned)) * max_jump_factor
        jump_limit = max(factor * base, 1.0)

        if d > jump_limit:
            return False

        # Scale z-step limit by number of frames
        if max_z_step is not None:
            scaled_z_limit = max_z_step * max(1, int(frames_spanned))
            if dz > scaled_z_limit:
                return False

        return True

    except Exception as e:
        logger.debug(f"Gap plausibility check failed: {e}")
        return False


def estimate_volume_threshold(all_nuclei: list) -> float:
    """Estimate minimum volume threshold for distance rescue.

    Computes median volume across all nuclei and returns 10% of that as a
    threshold to filter out small fragments.

    Original lines: 1997-1999

    Parameters
    ----------
    all_nuclei : list
        List of all Nucleus objects from both frames.

    Returns
    -------
    float
        Minimum volume threshold (10% of median).
    """
    all_volumes = [n.area for n in all_nuclei if n.area > 0]
    median_volume = np.median(all_volumes) if all_volumes else 1000.0
    return median_volume * 0.1
