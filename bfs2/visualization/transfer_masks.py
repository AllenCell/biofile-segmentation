"""Find the old and new mask for one ``(scene, timepoint)``, for a transfer.

Split out of :mod:`bfs2.classification.annotation_transfer` so the matching logic
stays free of the on-disk layout and testable with plain arrays: the transfer
takes a callable, and this is the one the GUI hands it.

Only the stacks that carry annotations are read — a training set names a handful
of timepoints out of a dataset — so the whole transfer touches a few volumes
rather than all of them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MASK_SUFFIXES = ("_cp_masks.tif", ".tif", ".tiff")

# Filename separators. A scene id is a whole token between these, never a
# substring of a longer one.
_SEPARATORS = "_-. "


def _has_scene_token(filename: str, scene: str) -> bool:
    """Whether ``scene`` appears in ``filename`` as a complete token."""
    start = 0
    while (index := filename.find(scene, start)) != -1:
        before = filename[index - 1] if index else ""
        after_index = index + len(scene)
        after = filename[after_index] if after_index < len(filename) else ""
        if (not before or before in _SEPARATORS) and (not after or after in _SEPARATORS):
            return True
        start = index + 1
    return False


def find_mask_file(directory: str | Path, scene: str, storage_timepoint: int) -> Path | None:
    """The mask for one scene/timepoint under ``directory``, or None.

    Accepts both layouts this repo writes: a per-scene subdirectory, and a flat
    directory whose filenames carry the scene. The timepoint is matched on the
    zero-padded ``_T0007`` token so T7 cannot match T70.
    """
    root = Path(directory)
    token = f"_T{int(storage_timepoint):04d}"
    candidates = [root / scene, root]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        for suffix in MASK_SUFFIXES:
            for path in sorted(candidate.glob(f"*{suffix}")):
                if token not in path.name:
                    continue
                # In the flat layout the scene must be in the name, or a file
                # from another scene at the same timepoint would match. Matched
                # as a whole token rather than a substring: "S1" in "S10_T0001"
                # is true, and would silently transfer one scene's annotations
                # onto another's masks.
                if candidate == root and candidate != root / scene and scene and not _has_scene_token(path.name, scene):
                    continue
                return path
    return None


def mask_pair_loader(
    old_dir: str | Path, new_dir: str | Path
) -> Callable[[str, int], tuple[np.ndarray, np.ndarray] | None]:
    """Build the ``(scene, timepoint) -> (old_mask, new_mask)`` callable.

    Returns None for a stack whose pair cannot be resolved or read, which the
    transfer records as "not transferred" rather than guessing — an annotation
    silently keeping its old id would point at a label that no longer means
    anything, and would be indistinguishable from a successful transfer.
    """
    import tifffile

    def load(scene: str, storage_timepoint: int) -> tuple[np.ndarray, np.ndarray] | None:
        old_path = find_mask_file(old_dir, scene, storage_timepoint)
        new_path = find_mask_file(new_dir, scene, storage_timepoint)
        if old_path is None or new_path is None:
            logger.warning(
                f"No mask pair for {scene} t{storage_timepoint} "
                f"(old={old_path}, new={new_path}); those annotations cannot be transferred"
            )
            return None
        try:
            old_mask = np.asarray(tifffile.imread(str(old_path)))
            new_mask = np.asarray(tifffile.imread(str(new_path)))
        except Exception as exc:  # noqa: BLE001 - one unreadable stack must not stop the rest
            logger.warning(f"Could not read the mask pair for {scene} t{storage_timepoint}: {exc}")
            return None
        if old_mask.shape != new_mask.shape:
            logger.warning(
                f"{scene} t{storage_timepoint}: old mask {old_mask.shape} and new mask "
                f"{new_mask.shape} differ in shape; not transferring this stack"
            )
            return None
        return old_mask, new_mask

    return load
