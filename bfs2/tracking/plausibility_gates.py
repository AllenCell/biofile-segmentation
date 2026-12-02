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

# The z-step gate bounds how far a nucleus MOVES, but it is applied to the difference
# of two measured centroids, and a centroid's z carries the axial sampling: a
# segmentation that takes or drops one end slice moves the centroid of an object with
# near-uniform cross-sections by half a slice, whatever the object's height. Two
# detections can therefore differ by one slice with no motion at all, so the gate
# allows that one slice on top of the motion bound. It is negligible where slices are
# thin (0.2 um on a 5 um bound for lattice data) and decisive where they are coarse:
# on CTC Fluo-C3DL-MDA231 (6 um slices) a 5 um bound alone is 0.83 slices, below the
# sampling, and rejected nuclei whose centroid moved by a single slice.
CENTROID_Z_QUANTISATION_SLICES = 1.0

# Detections that are stamped MARKERS (a fixed-size disk or sphere per annotated cell, as
# in CTC GT TRA) rather than segmentations. A marker's volume, overlap and diameter say
# nothing about the cell, so every size-derived gate is meaningless on them. They are
# recognised by what a segmentation never does: most detections share one voxel count.
# Measured per consecutive frame pair (both frames pooled, >= 5 detections) on the
# benchmark's detections of all 38 CTC development sequences: the most common voxel
# count holds 0.95-1.00 of the detections on the marker sequences (Fluo-N3DL-DRO,
# Fluo-N3DL-TRIC, Fluo-C2DL-Huh7; the rest are markers clipped by the volume's edge)
# and at most 0.38 on every segmentation (BF-C2DL-HSC, frames of ~5 cells; 0.33
# BF-C2DL-MuSC; <= 0.20 on the rest; the one-cell A549 sequences never reach 5).
MARKER_MODE_SHARE_MIN = 0.5
MARKER_POPULATION_MIN = 5


def detections_are_markers(voxel_counts) -> bool:
    """True when most of these detections share one voxel count (see MARKER_MODE_SHARE_MIN)."""
    counts = [int(v) for v in voxel_counts if v]
    if len(counts) < MARKER_POPULATION_MIN:
        return False
    _, freq = np.unique(counts, return_counts=True)
    return bool(freq.max() >= MARKER_MODE_SHARE_MIN * len(counts))


def axial_step(prev_nucleus, curr_nucleus) -> float:
    """Axial displacement (slices) the z-step gate tests: the centroid's, unless the faces disagree.

    The same argument as the quantisation slice, for more than one slice: a segmentation
    that keeps more or less of a TALL object moves its centroid by half the change, with
    no motion at all. On CTC Fluo-C3DH-H157 02 (cells 25-30 um tall in 0.5 um slices)
    the silver-truth mask of one cell spans slices 0-60 and then 16-63: the centroid moves
    14 slices (7 um, past the 5 um bound) while one face moved 3. Of ~100k GT links
    on the detections of every CTC 3D development sequence, four exceed the bound: both on
    H157 02 are this, and so is one of the two on Fluo-N3DH-CE 02 (faces 10 and 6 slices).
    What the object itself did is the part of the shift both faces agree on, so when both
    detections carry their slice range the gate tests the smaller of the centroid shift and
    that common face shift (zero when the faces moved apart or together: the object changed
    height, it did not move). The fourth link, a CE nucleus whose faces both moved 7 um,
    stays refused.
    """
    dz = float(abs(curr_nucleus.centroid[0] - prev_nucleus.centroid[0]))
    a, b = getattr(prev_nucleus, "z_range", None), getattr(curr_nucleus, "z_range", None)
    if a is None or b is None:
        return dz
    low, high = b[0] - a[0], b[1] - a[1]
    faces = min(abs(low), abs(high)) if low * high > 0 else 0.0
    return min(dz, float(faces))


def equivalent_radius(n_voxels: float, planar: bool, z_scale: float = 1.0) -> float:
    """Radius, in lateral pixels, of the disk or sphere covering ``n_voxels`` voxels.

    A single-plane mask (``planar``) measures an AREA, so its object is a disk,
    r = sqrt(A / pi). The sphere formula applied to an area returns cbrt(0.75 r^2),
    a third of the true radius for a 40-pixel-wide nucleus, and every gate scaled by
    it shrinks by the same factor. ``z_scale`` (voxel_z / voxel_xy) converts a 3D
    voxel count to a volume in lateral pixels.
    """
    if planar:
        return float(np.sqrt(n_voxels / np.pi))
    return float(np.cbrt(3.0 * n_voxels * z_scale / (4.0 * np.pi)))


#: Frames of a track, ending at its last one, whose largest size the growth gate measures from.
GROWTH_REFERENCE_FRAMES = 3


def check_plausible_link(
    prev_nucleus,
    curr_nucleus,
    avg_diameter: float | None,
    search_radius: float,
    max_jump_factor: float,
    max_z_step: float | None,
    z_scale: float,
    max_volume_ratio: float | None = 4.0,
    reference_area: float | None = None,
) -> bool:
    """Check if a link between two nuclei is physically plausible.

    Enforces:
    1. Maximum 3D displacement: d <= max_jump_factor * base_distance
    2. Maximum z-step (optional): |Δz| <= max_z_step
    3. Volume conservation (optional): the current nucleus is at most
       ``max_volume_ratio`` times the previous one, or ``reference_area`` when that is
       larger (growth only)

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
        if max_z_step is not None and dz > max_z_step + CENTROID_Z_QUANTISATION_SLICES:
            if axial_step(prev_nucleus, curr_nucleus) > max_z_step + CENTROID_Z_QUANTISATION_SLICES:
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
        #
        # GROWTH only. Debris joining a nucleus is a jump UP; a nucleus that
        # condenses (pyknosis, a fading marker before it vanishes) shrinks by far
        # more than 4x in one frame without moving. Gating both directions cut
        # every such nucleus into single-frame tracks: on CTC Fluo-N3DH-SIM+ 02
        # all 26 broken GT links were ratio > 4 links between sub-micron moves,
        # 21 of them shrinking (5.3x, 37x, 230x ...), and EA went 14 -> 31.
        #
        # Not when the previous object is cut by the edge of the imaged volume.
        # Its measured volume is then only a lower bound, so the ratio bounds the
        # real growth from ABOVE and cannot show a violation. A nucleus entering
        # the field of view grows by any factor while it slides in: every one of
        # the seven ratio > 4 GT links on Fluo-N3DH-SIM+ 02 (x4.0 to x497, all
        # sub-micron moves) starts from a sliver on the x or y face, and the gate
        # broke six of them.
        #
        # Growth is measured from the LARGEST size the previous nucleus's track had in its
        # last few frames (``reference_area``), not only from its last frame. Debris is
        # small throughout, but a nucleus whose detection broke into a fragment for a
        # frame returns to its own size: Fluo-N2DH-GOWT1 01 GT cell 35 is segmented at
        # 1763, 1012, 138 and then 2508 px, and the 138 -> 2508 link was refused. Over the
        # GT links of every CTC development sequence (detections the tracker is
        # benchmarked on) 67 grow > 4x from the last frame, 13 from the track's peak over
        # its last 3 frames.
        if max_volume_ratio and max_volume_ratio > 0 and not getattr(prev_nucleus, "touches_border", False):
            prev_area = max(float(getattr(prev_nucleus, "area", 0) or 0), float(reference_area or 0))
            curr_area = float(getattr(curr_nucleus, "area", 0) or 0)
            if prev_area > 0 and curr_area > 0 and curr_area / prev_area > max_volume_ratio:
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
            # Motion accumulates per frame; the measurement error does not.
            scaled_z_limit = max_z_step * max(1, int(frames_spanned)) + CENTROID_Z_QUANTISATION_SLICES
            if dz > scaled_z_limit and axial_step(prev_nucleus, next_nucleus) > scaled_z_limit:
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
