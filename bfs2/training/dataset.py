"""
Collect and load (image, mask) source pairs for Cellpose fine-tuning.

Source volumes can be pooled across multiple project/dataset directories. Pairs are
matched by stem + suffix convention: a mask file ``<stem><mask_suffix>`` pairs with
an image ``<stem><image_suffix>`` (nuclei compartment) or with both
``<stem><nuclei_suffix>`` and ``<stem><cell_suffix>`` (cell compartment, which are
composited into a 2-channel volume for Cellpose cytoplasm models).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from bfs2.segmentation.channel_utils import (
    channel_token,
    create_composite_image,
    resolve_compartment_channel_token,
)
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

_CHANNEL_TOKEN_RE = re.compile(r"_C\d+_")


def resolve_dataset_channel_token(dataset_dir: Path, compartment: str, channel: int | None) -> str:
    """Resolve the ``"_C<n>_"`` filename token to filter a dataset dir by, or ``""``.

    An explicit ``channel`` wins (applies to every dataset dir). Otherwise the token
    is auto-detected from the dataset dir's BFS project (``nuclei_channel_index`` for
    the nuclei compartment, ``cyto_channel_index`` for cell); ``""`` means "no filter"
    so behavior is unchanged when no project/parameter is found.
    """
    if channel is not None:
        return channel_token(channel)
    from bfs2.io.manifest import _find_project_root

    return resolve_compartment_channel_token(_find_project_root(dataset_dir), compartment)


@dataclass
class SourcePair:
    """A single 3D source sample for training.

    Attributes:
        stem: Shared filename stem (used for naming output slices).
        mask_path: Path to the 3D label mask TIFF.
        image_paths: Image channel TIFFs. One entry for the nuclei compartment;
            two entries ``[nuclei, cell]`` for the cell compartment (composited).
        dataset_dir: Directory the pair was discovered in (for provenance).
    """

    stem: str
    mask_path: Path
    image_paths: list[Path] = field(default_factory=list)
    dataset_dir: Path | None = None


def load_volume(path: Path) -> np.ndarray:
    """Load a TIFF volume and squeeze singleton axes to a 3D ``(Z, Y, X)`` array.

    Raises:
        ValueError: If the loaded array is not 3D after squeezing.
    """
    arr = np.asarray(tifffile.imread(str(path)))
    arr = np.squeeze(arr)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3D volume (Z, Y, X) from {path}, got shape {arr.shape}. "
            f"Multi-channel volumes must be split into single-channel files first."
        )
    return arr


def resolve_image_path(parent: Path, stem: str, suffix: str) -> Path | None:
    """Resolve a mask's partner image, tolerating the Cellpose ``_cp`` convention.

    Tries ``<stem><suffix>`` first. The BFS app writes Cellpose masks as
    ``<image>_cp_masks.tif`` while the matching image is ``<image>.tif``; with the
    default ``mask_suffix="_masks.tif"`` the derived stem keeps a trailing ``_cp``,
    so when the direct image is absent and the stem ends in ``_cp`` we retry
    ``<image><suffix>`` (the stem minus ``_cp``). Returns the existing path or ``None``.
    """
    direct = parent / f"{stem}{suffix}"
    if direct.exists():
        return direct
    if stem.endswith("_cp"):
        stripped = parent / f"{stem[: -len('_cp')]}{suffix}"
        if stripped.exists():
            return stripped
    return None


def collect_pairs(
    dataset_dirs: list[Path],
    compartment: str = "nuclei",
    mask_suffix: str = "_masks.tif",
    image_suffix: str = ".tif",
    nuclei_suffix: str = "_nuclei.tif",
    cell_suffix: str = "_cell.tif",
    recursive: bool = True,
    channel: int | None = None,
    masks_dir: Path | None = None,
) -> list[SourcePair]:
    """Discover (image, mask) source pairs across one or more directories.

    Masks are located by ``mask_suffix``; the matching image(s) are derived from the
    stem. Masks whose image partner(s) are missing are skipped with a warning.

    ``masks_dir`` supports the BFS project layout where images and ground-truth masks
    live in SEPARATE trees, e.g. images under ``preprocessed/<variant>/<scene>/`` and
    masks under ``segmented/<variant>_3d_flows/<scene>/``. When given, masks are
    discovered under ``masks_dir`` and each image is resolved in the matching
    ``dataset_dir`` at the SAME relative subpath (scene folder) + stem — so the same GT
    masks can be paired against raw vs fully-preprocessed images by only changing
    ``dataset_dirs``. When ``masks_dir`` is None, images and masks must be co-located
    (the original behavior).

    The BFS app writes every channel's images and masks into the same folder, named
    with a ``_C<n>_`` channel token. ``channel`` restricts discovery to a single
    channel so a multi-channel export isn't pooled into one compartment's training
    set. When ``channel`` is ``None`` the channel is auto-detected from each dataset
    dir's BFS project (``nuclei_channel_index`` / ``cyto_channel_index``); if none is
    found, all files are used (original behavior).

    Args:
        dataset_dirs: Directories to search (pooled together).
        compartment: ``"nuclei"`` (single image) or ``"cell"`` (nuclei + cell composited).
        mask_suffix: Filename suffix identifying mask files.
        image_suffix: Image suffix for the nuclei compartment.
        nuclei_suffix: Nuclei-channel image suffix for the cell compartment.
        cell_suffix: Cell-channel image suffix for the cell compartment.
        recursive: Recurse into subdirectories.
        channel: Explicit channel index to keep (filters files by the ``_C<n>_``
            token). ``None`` = auto-detect from the project, else no filter.

    Returns:
        Sorted list of :class:`SourcePair`.

    Raises:
        ValueError: If ``dataset_dirs`` is empty or ``compartment`` is invalid.
    """
    if not dataset_dirs:
        raise ValueError("dataset_dirs is empty; provide at least one directory of image/mask pairs.")
    if compartment not in ("nuclei", "cell"):
        raise ValueError(f"compartment must be 'nuclei' or 'cell', got {compartment!r}")

    pairs: list[SourcePair] = []
    for raw_dir in dataset_dirs:
        dataset_dir = Path(raw_dir)
        if not dataset_dir.is_dir():
            logger.warning("Skipping dataset_dir (not a directory): %s", dataset_dir)
            continue

        token = resolve_dataset_channel_token(dataset_dir, compartment, channel)

        # Masks may live in a separate tree (BFS segmented/<variant>_3d_flows); when
        # masks_dir is given, discover masks there and mirror the relative subpath into
        # dataset_dir to find the image. Otherwise masks are co-located with images.
        mask_root = Path(masks_dir) if masks_dir else dataset_dir
        all_masks = sorted(mask_root.rglob(f"*{mask_suffix}") if recursive else mask_root.glob(f"*{mask_suffix}"))
        if token and channel is None and not any(_CHANNEL_TOKEN_RE.search(m.name) for m in all_masks):
            # A folder whose files carry no _C<n>_ token holds one channel (e.g. staged training
            # crops inside a project), so the project's channel index has nothing to select.
            logger.info("No _C<n>_ channel tokens in %s; the project's channel %s is not applied.", mask_root, token)
            token = ""
        if token:
            mask_paths = [m for m in all_masks if token in m.name]
            logger.info(
                "Channel filter %s kept %d/%d mask file(s) in %s (compartment=%s).",
                token,
                len(mask_paths),
                len(all_masks),
                mask_root,
                compartment,
            )
            if channel is not None and all_masks and not mask_paths:
                logger.warning(
                    "Explicit channel %d (token %s) matched none of %d mask file(s) in %s; "
                    "check the channel index or the _C<n>_ filename convention.",
                    channel,
                    token,
                    len(all_masks),
                    dataset_dir,
                )
        else:
            mask_paths = all_masks

        for mask_path in mask_paths:
            stem = mask_path.name[: -len(mask_suffix)]
            # Image folder = dataset_dir mirrored to the mask's relative subpath when masks
            # come from a separate tree; otherwise the mask's own folder.
            if masks_dir:
                parent = dataset_dir / mask_path.parent.relative_to(mask_root)
            else:
                parent = mask_path.parent

            if compartment == "nuclei":
                image_path = resolve_image_path(parent, stem, image_suffix)
                if image_path is None:
                    logger.warning(
                        "No image for mask %s (expected %s); skipping.",
                        mask_path,
                        parent / f"{stem}{image_suffix}",
                    )
                    continue
                image_paths = [image_path]
            else:
                nuc_path = resolve_image_path(parent, stem, nuclei_suffix)
                cell_path = resolve_image_path(parent, stem, cell_suffix)
                if nuc_path is None or cell_path is None:
                    logger.warning(
                        "Cell compartment needs both nuclei (%s) and cell (%s) images for mask %s; skipping.",
                        parent / f"{stem}{nuclei_suffix}",
                        parent / f"{stem}{cell_suffix}",
                        mask_path,
                    )
                    continue
                image_paths = [nuc_path, cell_path]

            pairs.append(SourcePair(stem=stem, mask_path=mask_path, image_paths=image_paths, dataset_dir=dataset_dir))

    logger.info("Collected %d source pair(s) from %d directory(ies).", len(pairs), len(dataset_dirs))
    return pairs


def load_pair_volumes(pair: SourcePair, compartment: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a pair's image and mask volumes.

    For the cell compartment the nuclei and cell channels are composited into a
    ``(Z, 2, Y, X)`` volume via :func:`create_composite_image`; the nuclei
    compartment returns a ``(Z, Y, X)`` image. The mask is always ``(Z, Y, X)``.
    """
    mask = load_volume(pair.mask_path)
    if compartment == "cell":
        nuclei = load_volume(pair.image_paths[0])
        cell = load_volume(pair.image_paths[1])
        image = create_composite_image(nuclei, cell)
    else:
        image = load_volume(pair.image_paths[0])
    return image, mask


def load_reference_intensity(reference_image_dir, image_filename: str, stem: str | None = None) -> np.ndarray | None:
    """Load the intrinsic-reference (e.g. raw) intensity volume matching a pair.

    Resolves the file under ``reference_image_dir`` by exact basename first, then by stem
    (tolerating a different parent variant dir / layout), and returns its volume reduced to
    the first channel if 4D. Returns ``None`` when no match is found so callers can skip
    intrinsic CNR for that object.
    """
    root = Path(reference_image_dir)
    cand = next(root.rglob(image_filename), None)
    if cand is None and stem:
        cand = next((p for p in root.rglob("*.tif") if p.stem == stem), None)
    if cand is None:
        return None
    arr = np.asarray(load_volume(cand))
    return arr[:, 0] if arr.ndim == 4 else arr
