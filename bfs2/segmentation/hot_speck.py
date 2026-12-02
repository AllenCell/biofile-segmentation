"""Reject fiducial beads: tiny objects orders of magnitude brighter than nuclei.

A phagocytosed fiducial bead segments as a small, near-point-source object whose
intensity dwarfs any nucleus. Measured on one real lattice frame (T0260, 235
objects), against the H2B nuclei around it:

                     median mean   median p99   median max   median volume
    bead                   17039        53899        55844        218 um3
    every other object      5320         9645        13750        839 um3

so the bead is 5.6x the population at p99 and a quarter of its volume. Nothing
downstream can tell it from a small nucleus -- it tracks, it survives the merge
rules, and it can be absorbed INTO a real nucleus's mask, corrupting that
nucleus's volume as well as adding a spurious track.

The test is deliberately relative to the frame's own population rather than an
absolute count: detector gain, exposure and the preprocessing chain all move the
absolute numbers, and a hardcoded 50000 would silently stop working on the next
acquisition. Both conditions must hold -- brightness alone would reject a
genuinely bright mitotic nucleus, and smallness alone would reject real debris
and fragments that belong to other rules.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def per_label_percentile(
    masks: np.ndarray,
    image: np.ndarray,
    voxel_volume_um3: float,
    percentile: float = 99.0,
) -> tuple[dict[int, float], dict[int, float]]:
    """Per-label ``percentile`` intensity and volume, in one pass over the foreground.

    Returns ``({label: intensity}, {label: volume_um3})``, empty when the inputs
    disagree in shape or hold no foreground.

    Vectorized deliberately: the per-label loop (``masks == lid`` + ``np.percentile``,
    ~150 labels over a 690 M-voxel lattice volume) cost 55.5 s per frame and dominated
    segmentation wall time; this is 6.8 s with an identical result on the same frame.
    """
    if masks is None or image is None or masks.shape != image.shape:
        return {}, {}
    fg = masks > 0
    labels = masks[fg].astype(np.int64)
    values = image[fg]
    if labels.size == 0:
        return {}, {}
    order = np.lexsort((values, labels))  # by label, then intensity within a label
    labels_s, values_s = labels[order], values[order].astype(np.float64)
    ids, first, counts = np.unique(labels_s, return_index=True, return_counts=True)

    # np.percentile's default 'linear' interpolation, evaluated on each label's sorted run.
    pos = first + (counts - 1) * (percentile / 100.0)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, first + counts - 1)
    frac = pos - lo
    bright_vals = values_s[lo] * (1.0 - frac) + values_s[hi] * frac
    return (
        dict(zip(ids.tolist(), bright_vals.tolist(), strict=True)),
        dict(zip(ids.tolist(), (counts * voxel_volume_um3).tolist(), strict=True)),
    )


def find_hot_specks(
    masks: np.ndarray,
    image: np.ndarray,
    voxel_volume_um3: float,
    brightness_factor: float = 3.0,
    max_volume_um3: float = 600.0,
    percentile: float = 99.0,
) -> list[int]:
    """Label ids that look like a fiducial bead rather than a nucleus.

    An object qualifies when BOTH hold:

    * its ``percentile`` intensity is at least ``brightness_factor`` times the
      median of that same statistic across every object in the frame, and
    * its volume is below ``max_volume_um3`` -- i.e. it is not a nucleus.

    Returns the ids in ascending order. ``brightness_factor <= 0`` disables the
    test and returns an empty list, so a caller can switch it off without a
    branch.
    """
    if brightness_factor <= 0 or masks is None or image is None:
        return []
    if masks.shape != image.shape:
        logger.warning(
            "find_hot_specks: mask %s and image %s disagree; skipping the bead test", masks.shape, image.shape
        )
        return []

    bright, volume = per_label_percentile(masks, image, voxel_volume_um3, percentile=percentile)
    if len(bright) < 3:
        # With one or two objects there is no population to be an outlier of.
        return []
    bright_vals = np.fromiter(bright.values(), dtype=np.float64, count=len(bright))

    population = float(np.median(bright_vals))
    if population <= 0:
        return []
    threshold = brightness_factor * population

    specks = sorted(lid for lid, value in bright.items() if value >= threshold and volume[lid] < max_volume_um3)
    if specks:
        logger.info(
            "Rejecting %d hot speck(s) (p%.0f >= %.0f = %.1fx the frame median %.0f, volume < %.0f um3): %s",
            len(specks),
            percentile,
            threshold,
            brightness_factor,
            population,
            max_volume_um3,
            specks[:20],
        )
    return specks


def remove_hot_specks(
    masks: np.ndarray,
    image: np.ndarray,
    voxel_volume_um3: float,
    brightness_factor: float = 3.0,
    max_volume_um3: float = 600.0,
    percentile: float = 99.0,
) -> tuple[np.ndarray, list[int]]:
    """``find_hot_specks`` plus the erasure. Returns ``(masks, removed_ids)``.

    The array is copied only when something is actually removed, so the common
    case costs nothing.
    """
    specks = find_hot_specks(masks, image, voxel_volume_um3, brightness_factor, max_volume_um3, percentile)
    if not specks:
        return masks, []
    out = masks.copy()
    out[np.isin(out, specks)] = 0
    return out, specks
