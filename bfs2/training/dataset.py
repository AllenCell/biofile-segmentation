"""
Collect and load (image, mask) source pairs for Cellpose fine-tuning.

Source volumes can be pooled across multiple project/dataset directories. Pairs are
matched by stem + suffix convention: a mask file ``<stem><mask_suffix>`` pairs with
an image ``<stem><image_suffix>`` (nuclei compartment) or with both
``<stem><nuclei_suffix>`` and ``<stem><cell_suffix>`` (cell compartment, which are
composited into a 2-channel volume for Cellpose cytoplasm models).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from bfs2.segmentation.channel_utils import create_composite_image
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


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


def collect_pairs(
    dataset_dirs: list[Path],
    compartment: str = "nuclei",
    mask_suffix: str = "_masks.tif",
    image_suffix: str = ".tif",
    nuclei_suffix: str = "_nuclei.tif",
    cell_suffix: str = "_cell.tif",
    recursive: bool = True,
) -> list[SourcePair]:
    """Discover (image, mask) source pairs across one or more directories.

    Masks are located by ``mask_suffix``; the matching image(s) are derived from the
    stem. Masks whose image partner(s) are missing are skipped with a warning.

    Args:
        dataset_dirs: Directories to search (pooled together).
        compartment: ``"nuclei"`` (single image) or ``"cell"`` (nuclei + cell composited).
        mask_suffix: Filename suffix identifying mask files.
        image_suffix: Image suffix for the nuclei compartment.
        nuclei_suffix: Nuclei-channel image suffix for the cell compartment.
        cell_suffix: Cell-channel image suffix for the cell compartment.
        recursive: Recurse into subdirectories.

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

        mask_paths = dataset_dir.rglob(f"*{mask_suffix}") if recursive else dataset_dir.glob(f"*{mask_suffix}")
        for mask_path in sorted(mask_paths):
            stem = mask_path.name[: -len(mask_suffix)]
            parent = mask_path.parent

            if compartment == "nuclei":
                image_path = parent / f"{stem}{image_suffix}"
                if not image_path.exists():
                    logger.warning("No image for mask %s (expected %s); skipping.", mask_path, image_path)
                    continue
                image_paths = [image_path]
            else:
                nuc_path = parent / f"{stem}{nuclei_suffix}"
                cell_path = parent / f"{stem}{cell_suffix}"
                if not nuc_path.exists() or not cell_path.exists():
                    logger.warning(
                        "Cell compartment needs both nuclei (%s) and cell (%s) images for mask %s; skipping.",
                        nuc_path,
                        cell_path,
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
