"""
Slice 3D image+mask volumes into 2D training crops for Cellpose fine-tuning.

Mirrors Cellpose's ``make_train.py --seg_masks`` utility: each 3D volume is sliced
across the YX, YZ and XZ planes. The Z dimension is resampled by ``anisotropy`` on
the YZ/XZ planes (nearest-neighbour for masks, linear for images) so the 2D crops
are spatially isotropic. Masks are relabelled per slice and empty slices are
dropped. Slices are written as ``<name>.tif`` + ``<name>_masks.tif`` into ``train/``
and ``test/`` staging directories that ``cellpose.io.load_train_test_data`` can read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import tifffile
from skimage.measure import label as cc_label

from bfs2.training.class_filter import ClassRule, count_classes, matches_any
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

_PLANES = ("YX", "YZ", "XZ")


def _resize_z(arr2d: np.ndarray, z_scale: float, is_mask: bool) -> np.ndarray:
    """Resample the first (Z) axis of a 2D ``(Z, L)`` slice by ``z_scale``."""
    if z_scale == 1.0:
        return arr2d
    z, length = arr2d.shape[:2]
    new_z = max(1, int(round(z * z_scale)))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    # cv2.resize takes (width, height) == (length, new_z)
    return cv2.resize(arr2d, (length, new_z), interpolation=interp)


def _channel_planes(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Normalise image to ``(Z, Y, X, C)`` and return (array, n_channels)."""
    if image.ndim == 3:
        return image[..., None], 1
    if image.ndim == 4:
        # (Z, C, Y, X) -> (Z, Y, X, C)
        return np.moveaxis(image, 1, -1), image.shape[1]
    raise ValueError(f"Expected 3D (Z,Y,X) or 4D (Z,C,Y,X) image, got shape {image.shape}")


def iter_plane_slices(
    image: np.ndarray,
    mask: np.ndarray,
    planes: tuple[str, ...] = _PLANES,
    anisotropy: float = 1.0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(image_2d, mask_2d)`` slices across the requested planes.

    ``image`` is ``(Z, Y, X)`` or ``(Z, C, Y, X)``; ``mask`` is ``(Z, Y, X)``.
    Yielded images are ``(H, W)`` (single channel) or ``(H, W, C)`` (multichannel);
    yielded masks are ``(H, W)`` integer labels.
    """
    img_zyxc, n_ch = _channel_planes(image)
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z,Y,X), got shape {mask.shape}")

    for plane in planes:
        if plane not in _PLANES:
            raise ValueError(f"Unknown plane {plane!r}; valid planes: {_PLANES}")

        if plane == "YX":
            for z in range(img_zyxc.shape[0]):
                img2d = img_zyxc[z]  # (Y, X, C)
                yield _drop_channel_axis(img2d, n_ch), mask[z]
        elif plane == "YZ":
            # slice along X -> (Z, Y) planes; Z is anisotropic
            for x in range(img_zyxc.shape[2]):
                img2d = img_zyxc[:, :, x, :]  # (Z, Y, C)
                m2d = mask[:, :, x]  # (Z, Y)
                img2d = _resize_channels(img2d, anisotropy, n_ch)
                m2d = _resize_z(m2d, anisotropy, is_mask=True)
                yield _drop_channel_axis(img2d, n_ch), m2d
        else:  # XZ: slice along Y -> (Z, X) planes
            for y in range(img_zyxc.shape[1]):
                img2d = img_zyxc[:, y, :, :]  # (Z, X, C)
                m2d = mask[:, y, :]  # (Z, X)
                img2d = _resize_channels(img2d, anisotropy, n_ch)
                m2d = _resize_z(m2d, anisotropy, is_mask=True)
                yield _drop_channel_axis(img2d, n_ch), m2d


def _resize_channels(img2d: np.ndarray, z_scale: float, n_ch: int) -> np.ndarray:
    """Z-resize each channel of a ``(Z, L, C)`` slice (linear interpolation)."""
    if z_scale == 1.0:
        return img2d
    return np.stack([_resize_z(img2d[..., c], z_scale, is_mask=False) for c in range(n_ch)], axis=-1)


def _drop_channel_axis(img2d: np.ndarray, n_ch: int) -> np.ndarray:
    """Drop a trailing singleton channel axis for single-channel images."""
    return img2d[..., 0] if n_ch == 1 else img2d


def _random_crop(
    img2d: np.ndarray, mask2d: np.ndarray, crop_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Take a random ``crop_size`` x ``crop_size`` crop; pass through if too small."""
    h, w = mask2d.shape[:2]
    if crop_size <= 0 or (h <= crop_size and w <= crop_size):
        return img2d, mask2d
    top = rng.integers(0, max(1, h - crop_size + 1))
    left = rng.integers(0, max(1, w - crop_size + 1))
    return img2d[top : top + crop_size, left : left + crop_size], mask2d[top : top + crop_size, left : left + crop_size]


def _subsample(
    candidates: list[tuple[np.ndarray, np.ndarray, bool]],
    nimg_per_volume: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """Cap candidates to ``nimg_per_volume``, drawing priority slices first."""
    if not nimg_per_volume or len(candidates) <= nimg_per_volume:
        return candidates

    priority = [c for c in candidates if c[2]]
    normal = [c for c in candidates if not c[2]]

    def _take(pool, k):
        if k <= 0 or not pool:
            return []
        if len(pool) <= k:
            return pool
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in sorted(idx)]

    chosen = _take(priority, nimg_per_volume)
    if len(chosen) < nimg_per_volume:
        chosen = chosen + _take(normal, nimg_per_volume - len(chosen))
    return chosen


def write_training_slices(
    pairs_volumes: Iterator[tuple[str, np.ndarray, np.ndarray, dict[int, str] | None]],
    out_dir: Path,
    *,
    planes: tuple[str, ...] = _PLANES,
    anisotropy: float = 1.0,
    crop_size: int = 0,
    nimg_per_volume: int = 0,
    min_objects_per_slice: int = 2,
    max_objects_per_slice: int = 0,
    skip_rules: list[ClassRule] | None = None,
    boost_rules: list[ClassRule] | None = None,
    mask_filter: str = "_masks.tif",
    seed: int = 0,
) -> int:
    """Write 2D training slices from 3D volumes into ``out_dir``.

    Args:
        pairs_volumes: Iterable of ``(stem, image_volume, mask_volume, label_class_map)``
            where ``label_class_map`` maps original mask labels to phenotype classes
            (or ``None`` when no classification is available).
        out_dir: Staging directory to write ``<name>.tif`` + ``<name><mask_filter>``.
        planes: Which planes to slice.
        anisotropy: Z anisotropy (ratio of Z spacing to XY spacing).
        crop_size: Random crop size in pixels (0 = full plane).
        nimg_per_volume: Max slices kept per volume after filtering (0 = keep all).
        min_objects_per_slice: Drop slices with fewer than this many distinct labels.
        max_objects_per_slice: Drop slices with more than this many distinct labels
            (0 = no upper bound).
        skip_rules: Class rules; a slice satisfying any rule is dropped.
        boost_rules: Class rules; a slice satisfying any rule is sampled first when
            ``nimg_per_volume`` caps the per-volume count.
        mask_filter: Mask filename suffix (must match the cellpose loader).
        seed: RNG seed for crop/subsample reproducibility.

    Returns:
        Number of slice pairs written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for vol_i, vol_tuple in enumerate(pairs_volumes, start=1):
        logger.info("Writing test slices from source volume %d: %s", vol_i, vol_tuple[0])
        written += write_volume_test_slices(
            vol_tuple,
            out_dir,
            planes=planes,
            anisotropy=anisotropy,
            crop_size=crop_size,
            nimg_per_volume=nimg_per_volume,
            min_objects_per_slice=min_objects_per_slice,
            max_objects_per_slice=max_objects_per_slice,
            skip_rules=skip_rules,
            boost_rules=boost_rules,
            mask_filter=mask_filter,
            seed=seed,
        )

    logger.info("Wrote %d training slice(s) to %s", written, out_dir)
    return written


def _stable_volume_seed(stem: str, seed: int) -> int:
    """Process-stable 32-bit RNG seed for one volume's crops/subsample.

    A per-volume seed (rather than a single RNG advanced across volumes) makes the
    written test slices independent of volume processing order, so the result is
    identical whether volumes are staged sequentially or in parallel.
    """
    digest = hashlib.blake2s(f"{stem}|{seed}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0xFFFFFFFF


def write_volume_test_slices(
    vol_tuple: tuple[str, np.ndarray, np.ndarray, dict[int, str] | None],
    out_dir: Path,
    *,
    planes: tuple[str, ...] = _PLANES,
    anisotropy: float = 1.0,
    crop_size: int = 0,
    nimg_per_volume: int = 0,
    min_objects_per_slice: int = 2,
    max_objects_per_slice: int = 0,
    skip_rules: list[ClassRule] | None = None,
    boost_rules: list[ClassRule] | None = None,
    mask_filter: str = "_masks.tif",
    seed: int = 0,
) -> int:
    """Write 2D test slices for a single volume (parallel-safe: unique filenames + seed).

    Uses a deterministic per-volume RNG (:func:`_stable_volume_seed`) so crops and the
    ``nimg_per_volume`` subsample are reproducible regardless of execution order.
    ``out_dir`` must already exist. Returns the count written.
    """
    stem, image, mask, label_class_map = vol_tuple
    skip_rules = skip_rules or []
    boost_rules = boost_rules or []
    rng = np.random.default_rng(_stable_volume_seed(stem, seed))

    # (image_2d, relabeled_mask, is_priority)
    candidates: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for img2d, mask2d in iter_plane_slices(image, mask, planes=planes, anisotropy=anisotropy):
        img2d, mask2d = _random_crop(img2d, mask2d, crop_size, rng)
        relabeled = cc_label(mask2d)
        n_objects = int(relabeled.max())
        if n_objects < min_objects_per_slice:
            continue
        if max_objects_per_slice and n_objects > max_objects_per_slice:
            continue

        priority = False
        if label_class_map and (skip_rules or boost_rules):
            orig_labels = np.unique(mask2d)
            orig_labels = orig_labels[orig_labels != 0]
            counts = count_classes(orig_labels.tolist(), label_class_map)
            if matches_any(counts, skip_rules):
                continue
            priority = matches_any(counts, boost_rules)

        candidates.append((img2d, relabeled.astype(np.uint16), priority))

    candidates = _subsample(candidates, nimg_per_volume, rng)

    written = 0
    for i, (img2d, mask2d, _priority) in enumerate(candidates):
        name = f"{stem}_{i:04d}"
        tifffile.imwrite(str(out_dir / f"{name}.tif"), img2d)
        tifffile.imwrite(str(out_dir / f"{name}{mask_filter}"), mask2d)
        written += 1
    return written
