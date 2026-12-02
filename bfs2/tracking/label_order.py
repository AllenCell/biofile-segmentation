"""Label-independent orders for the objects of one frame.

A segmentation's label numbers are arbitrary: the same masks with their labels permuted
(the Cell Tracking Challenge's ERR_SEG copy of its silver truth, a re-run of the segmenter)
must track identically. Every step that visits a frame's objects one after another, or
breaks a tie between two of them, therefore orders them by where they are, never by label.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .nucleus_tracker import Nucleus


def position_key(nucleus: Nucleus) -> tuple[float, ...]:
    """A nucleus's place in its frame's order: its (z, y, x) centroid, then its voxel count."""
    return (*nucleus.centroid, nucleus.area)


def first_voxel(mask: np.ndarray, box: tuple[slice, ...], label: int) -> int:
    """The flat C-order index in ``mask`` of ``label``'s first voxel, found inside its bounding ``box``.

    Objects share no voxels, so no two have the same first voxel: unlike a centroid, this
    orders any two objects of a frame, and it does not depend on their label numbers.
    """
    region = mask[box] == label
    corner = np.unravel_index(int(np.argmax(region)), region.shape)
    return int(np.ravel_multi_index(tuple(s.start + int(c) for s, c in zip(box, corner, strict=True)), mask.shape))
