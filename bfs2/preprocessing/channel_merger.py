"""
Channel merger for dual nuclei experiments.

Used when two nuclei channels (e.g., two H2B lines in a sorting assay) have
been preprocessed independently. This module sums / maxes / averages the
per-timepoint TIFFs of both channels into a new synthetic "merged" channel
written alongside the originals, so downstream segmentation and tracking
can operate on the merged signal while classification retains access to the
per-channel originals.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import tifffile

from bfs2.utils.channel_naming import replace_channel_index
from bfs2.utils.path_utils import win_safe_path
from bfs2.utils.tiff_writer import tiff_series_shape, verified_existing_output
from bfs2.utils.xp import get_array_module

logger = logging.getLogger(__name__)

MergeMethod = Literal["sum", "max", "mean"]

_TIMEPOINT_RE = re.compile(r"_T(\d+)")


def _extract_timepoint(path: Path) -> str | None:
    """Return the zero-padded timepoint token (e.g. '0001') from a TIFF filename."""
    match = _TIMEPOINT_RE.search(path.name)
    return match.group(1) if match else None


def _index_by_timepoint(scene_dir: Path, channel_idx: int) -> dict[str, Path]:
    """Index TIFFs for a channel by their timepoint token."""
    pattern = f"*_C{channel_idx}_T*.tif*"
    indexed: dict[str, Path] = {}
    for tif in sorted(scene_dir.glob(pattern)):
        tp = _extract_timepoint(tif)
        if tp is not None:
            indexed[tp] = tif
    return indexed


def _build_merged_filename(template: Path, merged_channel_idx: int) -> str:
    """Replace the _C{n}_ token in a filename with the merged channel index."""
    return replace_channel_index(template.name, merged_channel_idx)


def _combine(a, b, method: MergeMethod):
    """Combine two arrays using the requested method, clamped to uint16 range."""
    xp = get_array_module()
    a32 = a.astype(xp.uint32, copy=False)
    b32 = b.astype(xp.uint32, copy=False)
    if method == "sum":
        combined = a32 + b32
    elif method == "max":
        combined = xp.maximum(a32, b32)
    elif method == "mean":
        combined = (a32 + b32) // 2
    else:
        raise ValueError(f"Unknown merge method '{method}'. Valid methods: sum, max, mean.")
    return xp.clip(combined, 0, 65535).astype(xp.uint16)


def merge_nuclei_channels(
    scene_dir: Path,
    primary_channel_idx: int,
    secondary_channel_idx: int,
    merged_channel_idx: int,
    method: MergeMethod = "sum",
    overwrite: bool = False,
) -> list[Path]:
    """Merge two per-timepoint nuclei channels in a scene directory.

    Reads every `*_C{primary}_T*.tif` and matching `*_C{secondary}_T*.tif` in
    ``scene_dir`` and writes a new `*_C{merged}_T*.tif` per timepoint containing
    the combined signal.

    Parameters
    ----------
    scene_dir : Path
        Directory containing the per-channel preprocessed TIFFs for one scene.
    primary_channel_idx : int
        Channel index of the first (primary) nuclei channel.
    secondary_channel_idx : int
        Channel index of the second (secondary) nuclei channel.
    merged_channel_idx : int
        Channel index to use for the merged output files. Must differ from
        both inputs.
    method : {"sum", "max", "mean"}, default "sum"
        How to combine the two channels pointwise.
    overwrite : bool, default False
        When False, existing merged TIFFs are skipped (idempotent reruns).

    Returns
    -------
    list[Path]
        Paths of every merged TIFF that was written or already existed.

    Raises
    ------
    FileNotFoundError
        If ``scene_dir`` does not exist.
    ValueError
        If channel indices overlap, if no primary TIFFs are found, or if the
        secondary channel is missing a timepoint present in the primary.
    """
    if not scene_dir.exists() or not scene_dir.is_dir():
        raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")

    if merged_channel_idx in (primary_channel_idx, secondary_channel_idx):
        raise ValueError(
            f"merged_channel_idx ({merged_channel_idx}) must differ from "
            f"primary ({primary_channel_idx}) and secondary "
            f"({secondary_channel_idx}) channel indices."
        )
    if primary_channel_idx == secondary_channel_idx:
        raise ValueError(f"primary and secondary channel indices must differ (both were {primary_channel_idx}).")

    primary_map = _index_by_timepoint(scene_dir, primary_channel_idx)
    secondary_map = _index_by_timepoint(scene_dir, secondary_channel_idx)

    if not primary_map:
        raise ValueError(
            f"No TIFFs found for primary channel C{primary_channel_idx} in "
            f"{scene_dir}. Expected files matching *_C{primary_channel_idx}_T*.tif[f]"
        )

    # Primary is the authoritative reference: every timepoint in primary must
    # have a matching secondary. Extra timepoints in secondary (not in primary)
    # are silently ignored — the output always has exactly len(primary_map) files.
    missing_tps = sorted(set(primary_map) - set(secondary_map))
    if missing_tps:
        raise ValueError(
            f"Secondary channel C{secondary_channel_idx} is missing "
            f"{len(missing_tps)} timepoint(s) present in primary channel "
            f"C{primary_channel_idx} in {scene_dir}: "
            f"{missing_tps[:5]}{'...' if len(missing_tps) > 5 else ''}. "
            f"Run preprocessing for both channels before merging."
        )

    written: list[Path] = []
    for tp, primary_tif in sorted(primary_map.items()):
        secondary_tif = secondary_map[tp]
        merged_name = _build_merged_filename(primary_tif, merged_channel_idx)
        merged_path = scene_dir / merged_name

        if not overwrite and verified_existing_output(merged_path, tiff_series_shape(primary_tif)):
            logger.debug(f"[merge] Skipping existing merged file: {merged_path.name}")
            written.append(merged_path)
            continue

        a = tifffile.imread(str(primary_tif))
        b = tifffile.imread(str(secondary_tif))
        if a.shape != b.shape:
            raise ValueError(
                f"Shape mismatch merging {primary_tif.name} {a.shape} vs "
                f"{secondary_tif.name} {b.shape}. Both nuclei channels must "
                f"have the same ZYX shape."
            )

        merged = _combine(a, b, method)
        tifffile.imwrite(
            win_safe_path(merged_path),
            merged,
            compression="zlib",
            metadata={"axes": "ZYX"},
        )
        written.append(merged_path)
        logger.info(f"[merge] {primary_tif.name} + {secondary_tif.name} -> {merged_path.name} (method={method})")

    return written


def iter_scene_dirs(root: Path) -> list[Path]:
    """Return sorted scene subdirectories under a preprocessing output folder.

    Preprocessing outputs use the pattern ``{file_stem}_S{idx}/``. If ``root``
    itself contains TIFFs directly (flat layout), return ``[root]``.
    """
    if not root.exists():
        return []
    scene_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if scene_dirs:
        return scene_dirs
    if any(root.glob("*.tif*")):
        return [root]
    return []
