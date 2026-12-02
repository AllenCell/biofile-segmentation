"""Volume cropping utilities for test data.

This module provides utilities for cropping image volumes to smaller regions
for faster testing. Uses GPU-accelerated ROI detection to find cell-containing
regions, then crops to a specified percentage of that ROI.

Supports two crop modes:
- XY-only: Crops X/Y dimensions to percentage, keeps full Z-range (default, for tall z-stacks)
- All-dimensions: Crops Z, Y, X equally to percentage (for flat samples)

Example
-------
>>> from bfs2.preprocessing.crop import calculate_test_crop_coords, apply_crop_to_volume
>>>
>>> # Calculate crop coordinates for tall spheroid
>>> coords, orig_dims, crop_dims = calculate_test_crop_coords(
...     volume, crop_percentage=20, crop_xy_only=True
... )
>>> # Original: 2048x2048x300 -> Cropped: 200x200x250 (XY cropped, Z-range kept)
>>>
>>> # Apply crop to volume
>>> cropped = apply_crop_to_volume(volume, coords)
"""

import logging
from typing import Any

import numpy as np

from bfs2.io.zslab_source import ZSlabSource
from bfs2.utils.xp import (
    get_array_module_from_array,
    xp_any,
    xp_clip,
    xp_mean,
    xp_percentile,
)

logger = logging.getLogger(__name__)

#: Peak host bytes per voxel of crop detection on reference stacks held in RAM.
_CROP_INRAM_BYTES_PER_VOXEL = 14
#: ``auto`` reads the reference stacks in z-slabs only when detecting on them whole
#: would not fit the host-RAM budget; ``always``/``never`` force one way.
_CROP_STREAM = "auto"


def crop_stack_streams(shape: tuple[int, ...], n_volumes: int = 1) -> bool:
    """Whether crop detection must read ``n_volumes`` reference stacks of ``shape`` in z-slabs.

    The detection's answer does not depend on this: every step it takes on a
    :class:`~bfs2.io.zslab_source.ZSlabSource` is exact (see
    :mod:`bfs2.segmentation.roi_streaming`). Only memory and time do.
    """
    if _CROP_STREAM in ("always", "never"):
        return _CROP_STREAM == "always"
    from bfs2.utils.memory import host_ram_budget_bytes

    voxels = int(np.prod(shape, dtype=np.int64)) * max(1, int(n_volumes))
    return voxels * _CROP_INRAM_BYTES_PER_VOXEL > host_ram_budget_bytes()


def crop_stack_streamable_dtype(dtype) -> bool:
    """Whether crop detection can read a stack of ``dtype`` in z-slabs.

    Its streamed thresholds are exact order statistics from value counts, which
    need 8/16-bit unsigned data; any other dtype is read whole, as before.
    """
    dtype = np.dtype(dtype)
    return dtype.kind == "u" and dtype.itemsize <= 2


def remove_zero_padded_borders(volume: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """
    Remove zero-padded border voxels from a 3D or 4D volume.

    Finds the tight bounding box around all non-zero voxels and returns
    the trimmed volume along with offset information.

    Uses edge sampling for fast early-exit when no padding exists.

    Parameters
    ----------
    volume : np.ndarray
        Input volume, either 3D (Z, Y, X) or 4D (Z, C, Y, X)

    Returns
    -------
    trimmed_volume : np.ndarray
        Volume with zero-padded borders removed
    offset : tuple of int
        (z_offset, y_offset, x_offset) - the amount trimmed from min side
    removed_dims : tuple of int
        (z_removed, y_removed, x_removed) - total voxels removed per dimension

    Examples
    --------
    >>> vol = np.zeros((100, 512, 512), dtype=np.uint16)
    >>> vol[10:90, 50:450, 50:450] = 1000  # Add non-zero region
    >>> trimmed, offset, removed = remove_zero_padded_borders(vol)
    >>> trimmed.shape
    (80, 400, 400)
    >>> offset
    (10, 50, 50)
    >>> removed
    (20, 112, 112)
    """
    is_4d = volume.ndim == 4
    orig_shape = volume.shape

    # Fast early-exit: sample edge slices to check if any zero-padding exists
    # This avoids creating a full-size boolean mask when there's no padding
    if is_4d:
        z_dim, c_dim, y_dim, x_dim = orig_shape
        # Check first/last Z slices, edges of Y/X (max across channels) - GPU-accelerated
        first_z = xp_any(volume[0, :, :, :] > 0)
        last_z = xp_any(volume[-1, :, :, :] > 0)
        first_y = xp_any(volume[:, :, 0, :] > 0)
        last_y = xp_any(volume[:, :, -1, :] > 0)
        first_x = xp_any(volume[:, :, :, 0] > 0)
        last_x = xp_any(volume[:, :, :, -1] > 0)
    else:
        z_dim, y_dim, x_dim = orig_shape
        # Check first/last Z slices, edges of Y/X - GPU-accelerated
        first_z = xp_any(volume[0, :, :] > 0)
        last_z = xp_any(volume[-1, :, :] > 0)
        first_y = xp_any(volume[:, 0, :] > 0)
        last_y = xp_any(volume[:, -1, :] > 0)
        first_x = xp_any(volume[:, :, 0] > 0)
        last_x = xp_any(volume[:, :, -1] > 0)

    # If all edges have non-zero data, there's no padding to remove
    if first_z and last_z and first_y and last_y and first_x and last_x:
        logger.info("Removed zero-padding: offset=(0, 0, 0), removed=(0, 0, 0)")
        logger.info(f"Original shape: {orig_shape} -> Trimmed shape: {orig_shape}")
        return volume, (0, 0, 0), (0, 0, 0)

    # Padding detected on at least one edge - do full analysis
    logger.debug("Zero-padding detected on edges, performing full analysis...")

    if is_4d:
        # For 4D volumes (Z, C, Y, X), check across all channels - GPU-accelerated
        nonzero_mask = xp_any(volume > 0, axis=1)  # (Z, Y, X)
    else:
        # For 3D volumes (Z, Y, X)
        nonzero_mask = volume > 0

    # Find bounding box of non-zero voxels - GPU-accelerated
    z_nonzero = xp_any(nonzero_mask, axis=(1, 2))
    y_nonzero = xp_any(nonzero_mask, axis=(0, 2))
    x_nonzero = xp_any(nonzero_mask, axis=(0, 1))

    # Get min/max indices for each dimension
    z_indices = np.where(z_nonzero)[0]
    y_indices = np.where(y_nonzero)[0]
    x_indices = np.where(x_nonzero)[0]

    # Handle edge case: all zeros (shouldn't happen but be safe)
    if len(z_indices) == 0 or len(y_indices) == 0 or len(x_indices) == 0:
        logger.warning("Volume is entirely zeros, cannot remove padding")
        return volume, (0, 0, 0), (0, 0, 0)

    z_min, z_max = z_indices[0], z_indices[-1] + 1
    y_min, y_max = y_indices[0], y_indices[-1] + 1
    x_min, x_max = x_indices[0], x_indices[-1] + 1

    # Calculate offset and removed dimensions
    offset = (z_min, y_min, x_min)

    if is_4d:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[2] - (y_max - y_min),
            orig_shape[3] - (x_max - x_min),
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
    else:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[1] - (y_max - y_min),
            orig_shape[2] - (x_max - x_min),
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, y_min:y_max, x_min:x_max]

    logger.info(f"Removed zero-padding: offset={offset}, removed={removed_dims}")
    logger.info(f"Original shape: {orig_shape} -> Trimmed shape: {trimmed.shape}")

    return trimmed, offset, removed_dims


def br_subtract_and_crop(
    roi_volume,
    z_extra_volumes,
    roi_channel: int,
    z_extra_channels: list[int],
    br_path,
    meta_channels: list[str] | None,
    params: dict[str, Any] | None,
    crop_percentage: float,
    crop_xy_only: bool,
    cache_dir=None,
    obj_diag_tag: str | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Single crop computation shared by the headless batch AND the GUI so both produce identical
    coords. Per-channel black-reference-subtracts the ROI + every ``crop_z_detect_channels`` extra
    (when ``crop_apply_br``), then runs :func:`calculate_test_crop_coords` — whose object-count
    Z-extent then sees ALL the BR-subtracted channels, not one raw channel. This is the piece the
    headless path was missing (it detected on a single raw channel). BR failures degrade to a
    no-BR crop with a warning rather than failing the run.
    """
    p = params or {}
    z_extra_volumes = list(z_extra_volumes or [])
    apply_br = str(p.get("crop_apply_br", "false")).lower() in ("true", "1", "yes")
    if apply_br and br_path:
        try:
            from bfs2.preprocessing.black_reference import (
                get_br_for_channel,
                load_br_all_channels,
                subtract_black_reference_inplace,
            )

            br_map = load_br_all_channels(br_path, cache_dir=cache_dir)
            vs = (int(roi_volume.shape[1]), int(roi_volume.shape[2]))

            def subtract(volume, br_image):
                if isinstance(volume, ZSlabSource):  # per plane, so per slab is the same subtraction
                    return volume.map(lambda planes: subtract_black_reference_inplace(planes, br_image))
                return subtract_black_reference_inplace(volume, br_image)

            br = get_br_for_channel(br_map, int(roi_channel), meta_channels or [], vs)
            if br is not None:
                roi_volume = subtract(roi_volume, br)
            for i, zc in enumerate(z_extra_channels):
                if i < len(z_extra_volumes):
                    brz = get_br_for_channel(br_map, int(zc), meta_channels or [], vs)
                    if brz is not None:
                        z_extra_volumes[i] = subtract(z_extra_volumes[i], brz)
            logger.info(f"[crop] per-channel BR subtracted for Z-detect (BR channels: {list(br_map.keys())})")
        except Exception as exc:  # noqa: BLE001 — degrade to no-BR rather than fail the crop
            logger.warning(f"[crop] BR subtraction failed ({exc}); computing crop without BR")
    return calculate_test_crop_coords(
        roi_volume,
        crop_percentage=crop_percentage,
        crop_xy_only=crop_xy_only,
        params=params,
        z_extra_volumes=z_extra_volumes or None,
        obj_diag_tag=obj_diag_tag,
    )


def crop_diag_dir(roi_params: dict[str, Any] | None) -> str | None:
    """Resolve where ``BFS_CROP_DIAG_DIR`` dumps go, or ``None`` when it is unset.

    An ABSOLUTE value is used as given. Anything else is resolved against the project
    root, so ``BFS_CROP_DIAG_DIR=crop_diag`` lands beside the run's other outputs rather
    than in the current working directory — which for the Streamlit GUI is wherever the
    app happened to be launched from. Falls back to a plain relative path only when no
    project root is configured.
    """
    import os
    from pathlib import Path

    raw = str(os.environ.get("BFS_CROP_DIAG_DIR", "")).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    p = roi_params or {}
    root = str(p.get("_project_root") or p.get("project_root") or "").strip()
    return str(Path(root) / path) if root else str(path)


def _gpu_illegal_addr_probe(stage: str, use_gpu: bool) -> None:
    """Force pending async CUDA errors to surface HERE, tagged with the stage just run.

    cudaErrorIllegalAddress is sticky and CUDA kernels are async, so an out-of-bounds
    op in one crop sub-detector poisons the process context but only faults at a later
    (often next-file) CUDA call — hiding which stage caused it. A deviceSynchronize at
    each stage boundary makes the error surface on the same file, attributed to the
    offending stage. Diagnostic; cheap relative to the ROI kernels themselves.
    """
    if not use_gpu:
        return
    try:
        import cupy as cp
    except ImportError:
        return
    try:
        cp.cuda.runtime.deviceSynchronize()
    except Exception as exc:
        logger.error(f"[CROP][GPU-PROBE] CUDA error surfaced right after stage '{stage}': {exc}")
        raise


def expand_bounds_to_percentage(
    lo: int,
    hi: int,
    percentage: float,
    limit: int,
    *,
    min_size: int = 10,
) -> tuple[int, int]:
    """Grow ``[lo, hi)`` to ``percentage`` of its extent, centred and kept inside ``[0, limit)``.

    This is the one rule for "crop percentage" padding on one axis. It lives here
    rather than inline so the Load Data ROI preview can show the *same* box the
    crop will actually take — the preview previously drew the raw detected ROI
    and applied no padding at all, which reads as "my 115% was ignored".

    When the expanded window would fall off one end it is **shifted** back inside
    before clamping, so the requested size is preserved wherever the volume
    allows it; only a window wider than ``limit`` is truncated.
    """
    size = max(min_size, int((hi - lo) * percentage / 100))
    center = (lo + hi) // 2
    half = size // 2
    new_lo = center - half
    new_hi = center + (size - half)

    if new_lo < 0:
        new_hi += -new_lo
        new_lo = 0
    if new_hi > limit:
        new_lo -= new_hi - limit
        new_hi = limit

    return max(0, int(new_lo)), min(int(limit), int(new_hi))


def _positive_p999(volume) -> float | None:
    """p99.9 of the positive voxels, or None when there are none (in RAM, or from a source's value counts)."""
    if isinstance(volume, ZSlabSource):
        from bfs2.segmentation import roi_streaming
        from bfs2.utils.exact_quantiles import CountSelect

        counts = roi_streaming.volume_counts(volume).counts.copy()
        counts[0] = 0
        positive = CountSelect(volume.dtype)
        positive.add_counts(counts)
        return None if positive.n == 0 else float(positive.percentile(99.9))
    positive = volume[volume > 0]
    return None if positive.size == 0 else float(xp_percentile(positive, 99.9))


def _rescale_to_uint16(volume, scale: float):
    """``clip(volume * scale, 0, 65535)`` as uint16 in float32 arithmetic; a source gets it as a lazy lookup table."""
    if isinstance(volume, ZSlabSource):
        if volume.dtype.kind == "u" and volume.dtype.itemsize <= 2:
            # Per voxel, so applying it to every possible value and indexing gives the same result.
            values = np.arange(1 << (8 * volume.dtype.itemsize), dtype=volume.dtype)
            table = xp_clip(values.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
            return volume.map(lambda planes: table[planes], np.uint16)
        return volume.map(lambda planes: _rescale_to_uint16(planes, scale), np.uint16)
    return xp_clip(volume.astype(np.float32) * scale, 0, 65535).astype(np.uint16)


def _modal_stretch_percentile_streamed(volume: ZSlabSource, percentile: float) -> tuple[Any, float]:
    """``(mode, percentile of the modal-stretched volume)`` exactly as the in-RAM percentile mode computes them.

    The mode comes from the same flat ``[::100]`` sample, counted; the stretch is
    monotone, so the stretched volume's order statistics are the stretched value
    counts', evaluated with the same NumPy expression and dtype.
    """
    from bfs2.segmentation import roi_streaming
    from bfs2.utils.exact_quantiles import WeightedValues

    hist, bin_edges = roi_streaming.flat_stride_counts(volume, 100).histogram(256)
    mode_idx = np.argmax(hist)
    mode_value = (bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2
    counts = roi_streaming.counted_values(roi_streaming.volume_counts(volume).counts, volume.dtype)
    stretched = xp_clip(counts.values.astype(np.float32) - mode_value, 0, None)
    return mode_value, float(WeightedValues.merged(stretched, counts.counts).percentile(percentile))


def _foreground_centroid_streamed(region: ZSlabSource) -> tuple[float, float, float] | None:
    """Mean (z, y, x) of the voxels above the region's Otsu threshold, or None when there are none.

    The in-RAM step averages ``np.where`` coordinates with ``np.mean``, whose float64
    sums of integers are exact below 2**53; the integer sums here give the same means.
    """
    from bfs2.segmentation import roi_streaming

    counts = roi_streaming.counted_values(roi_streaming.volume_counts(region).counts, region.dtype)
    try:
        thr = roi_streaming.otsu_of_counts(counts)
    except Exception:
        thr = roi_streaming.volume_percentile(region, 95)
    n = sum_z = sum_y = sum_x = 0
    for z0, z1, planes in region.iter_slabs(roi_streaming.roi_slab_planes(region)):
        fg = planes > thr
        per_z = fg.sum(axis=(1, 2), dtype=np.int64)
        n += int(per_z.sum())
        sum_z += int(np.dot(np.arange(z0, z1, dtype=np.int64), per_z))
        sum_y += int(np.dot(np.arange(fg.shape[1], dtype=np.int64), fg.sum(axis=(0, 2), dtype=np.int64)))
        sum_x += int(np.dot(np.arange(fg.shape[2], dtype=np.int64), fg.sum(axis=(0, 1), dtype=np.int64)))
    if n == 0:
        return None
    return sum_z / n, sum_y / n, sum_x / n


def calculate_test_crop_coords(
    volume: np.ndarray,
    crop_percentage: float,
    crop_xy_only: bool = True,
    params: dict[str, Any] | None = None,
    min_roi_size: tuple[int, int, int] | None = None,
    z_extra_volumes: list[np.ndarray] | None = None,
    obj_diag_tag: str | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """
    Calculate crop coordinates using GPU bounding box detection.

    Steps:
    1. Detect ROI bounding box around cells using GPU
    2. Enforce minimum ROI size to prevent small objects from creating tiny crops
    3. Calculate center crop within ROI based on percentage
    4. XY-only mode: crop XY to percentage, keep full Z-range
       All-dims mode: crop Z, Y, X equally to percentage

    Parameters
    ----------
    volume : ndarray or ZSlabSource
        Input volume (Z, Y, X) or (Z, C, Y, X). A (Z, Y, X)
        :class:`~bfs2.io.zslab_source.ZSlabSource` is read in z-slabs instead of
        held in RAM, with the same coordinates (:mod:`bfs2.segmentation.roi_streaming`).
    crop_percentage : float
        Percentage of ROI to keep (10-50)
    crop_xy_only : bool, optional
        If True, crop XY to percentage but keep full Z-range from ROI
        If False, crop Z, Y, X equally to percentage
        Default: True (for tall z-stacks)
    params : Dict[str, Any], optional
        Additional parameters for ROI detection
    min_roi_size : tuple[int, int, int], optional
        Minimum ROI size (min_z, min_y, min_x) in pixels. If detected ROI is smaller,
        it will be expanded to meet minimums. Default: (10, 256, 256)

    Returns
    -------
    crop_coords : tuple
        (z_min, z_max, y_min, y_max, x_min, x_max)
    original_dims : tuple
        (Z, Y, X) before crop
    cropped_dims : tuple
        (Z, Y, X) after crop

    Examples
    --------
    >>> # XY-only crop for tall spheroid (300 Z-planes)
    >>> coords, orig, crop = calculate_test_crop_coords(vol, 20, crop_xy_only=True)
    >>> # Original: 2048x2048x300 -> Cropped: 200x200x250 (keeps Z-range)

    >>> # All-dims crop for flat sample
    >>> coords, orig, crop = calculate_test_crop_coords(vol, 20, crop_xy_only=False)
    >>> # Original: 2048x2048x30 -> Cropped: 200x200x6 (crops all dims)
    """
    # Import ROI detection functions
    try:
        from bfs2.segmentation.roi_detection import (
            detect_roi_connected_components,
            detect_roi_gpu,
            detect_xy_bbox_mip_otsu,
        )
    except ImportError:
        logger.error("Failed to import ROI detection functions from bfs2.segmentation.roi_detection")
        raise

    # Handle 3D vs 4D volume
    roi_params = params or {}
    if volume.ndim == 4:
        # (Z, C, Y, X) - use specified channel for ROI detection (default: 0)
        roi_channel = int(roi_params.get("crop_roi_channel", 0))
        if roi_channel >= volume.shape[1]:
            logger.warning(f"crop_roi_channel {roi_channel} >= num_channels {volume.shape[1]}, using 0")
            roi_channel = 0
        roi_volume = volume[:, roi_channel, :, :]
        y_dim = volume.shape[2]
        x_dim = volume.shape[3]
        logger.info(f"4D volume detected (Z, C, Y, X): {volume.shape}, using channel {roi_channel} for ROI")
    elif volume.ndim == 3:
        # (Z, Y, X)
        roi_volume = volume
        y_dim = volume.shape[1]
        x_dim = volume.shape[2]
        logger.info(f"3D volume detected (Z, Y, X): {volume.shape}")
    else:
        raise ValueError(f"Unsupported volume dimensions: {volume.shape}. Expected 3D or 4D.")

    # Check if GPU should be used (default: True)
    use_gpu = str(roi_params.get("crop_use_gpu", "true")).lower() == "true"

    # 1. ROI detection to find bounding box around cells
    if use_gpu:
        logger.info("Detecting ROI using GPU bounding box method...")
    else:
        logger.info("Detecting ROI using CPU connected components method...")

    # Build ROI detection parameters. Forwarded via **roi_kwargs to detect_roi_gpu():
    # threshold (added below), padding, min_size, method, roi_min_component_size,
    # min_component_pct. z_extra_volumes and br_subtracted are passed explicitly.

    # Map threshold mode to roi method. The CSV stores canonical lowercase
    # tokens (percentile, otsu, manual, auto); match case-insensitively and
    # default to the registry-consistent "percentile" when empty/missing.
    threshold_mode = str(roi_params.get("crop_threshold_mode") or "percentile").strip().lower()
    if threshold_mode == "percentile":
        roi_method = "percentile"
    elif threshold_mode == "otsu":
        roi_method = "otsu"
    elif threshold_mode == "manual":
        roi_method = "manual"
    else:
        roi_method = roi_params.get("roi_method", "robust")

    # dict[str, Any]: splatted into detect_roi_gpu, whose overloads cannot be
    # resolved against dict[str, object].
    roi_kwargs: dict[str, Any] = {
        "min_size": int(roi_params.get("roi_min_size", 5000)),
        "padding": tuple(map(int, roi_params.get("roi_padding", "5,8,8").split(","))),
        "method": roi_method,
        "roi_min_component_size": int(roi_params.get("roi_min_component_size", 5000)),
        "min_component_pct": float(roi_params.get("crop_min_component_pct", 0.5)),
    }

    # Pass BR-subtracted flag so GPU ROI skips dim-slice extension and uses adaptive threshold
    br_subtracted = str(roi_params.get("crop_apply_br", "false")).lower() in ("true", "1", "yes")

    # Object-count Z-extent on the ORIGINAL (un-rescaled) volumes: count compact bright
    # objects per slice; the Z end is the last slice with any. Robust to autofluorescence /
    # out-of-focus haze (which forms no compact objects), where the pixel-fraction bounds
    # over-extend. Computed BEFORE the BR rescale/clip so bright-object saturation doesn't
    # shift the robust threshold and drop dim deep objects. Overrides the detector Z bounds.
    obj_z_bounds = None
    obj_stats: dict = {}
    if str(roi_params.get("crop_z_obj_count", "true")).lower() in ("true", "1", "yes"):
        from bfs2.segmentation.roi_detection import _object_count_z_bounds

        obj_z_bounds = _object_count_z_bounds(
            [roi_volume] + list(z_extra_volumes or []),
            int(roi_params.get("crop_z_obj_min_area", 30)),
            int(roi_params.get("crop_z_obj_max_area", 4000)),
            int(roi_params.get("crop_z_obj_min_count", 1)),
            use_gpu,
            int(roi_params.get("crop_z_obj_pad", 4)),
            diag_tag=obj_diag_tag,
            diag_dir=crop_diag_dir(roi_params),
            min_count_frac=float(roi_params.get("crop_z_obj_min_count_frac", 0.10)),
            out_stats=obj_stats,
        )
        _gpu_illegal_addr_probe("object_count_z_bounds", use_gpu)

    # Keep the un-rescaled volume: the p99.9->65535 rescale below amplifies diffuse scattering,
    # which can blow the percentile XY ROI up to the full frame (8806-type). The full-frame retry
    # after detect_roi re-detects on this original with the robust threshold.
    roi_volume_orig = roi_volume
    z_extra_orig = list(z_extra_volumes or [])

    # Rescale BR-subtracted values to full dynamic range for better XY ROI detection.
    # After BR subtraction, signal range is very narrow (e.g., 0-73 in uint16),
    # causing poor threshold discrimination and scattered XY bounding boxes.
    # Z-extent detection uses a separate higher threshold inside detect_roi_gpu
    # to avoid noise amplification on empty Z-slices.
    if br_subtracted:
        p999 = _positive_p999(roi_volume)
        if p999 is None:
            logger.warning("BR-subtracted ROI volume has no positive voxels; skipping rescale")
        else:
            if p999 > 0:
                scale = 65535.0 / p999
                roi_volume = _rescale_to_uint16(roi_volume, scale)
                logger.info(f"BR-subtracted volume rescaled for ROI: p99.9={p999:.1f} -> 65535")
        if z_extra_volumes:
            rescaled = []
            for zv in z_extra_volumes:
                zp = _positive_p999(zv)
                if zp is not None:
                    if zp > 0:
                        zv = _rescale_to_uint16(zv, 65535.0 / zp)
                rescaled.append(zv)
            z_extra_volumes = rescaled

    # Handle threshold based on mode
    if roi_method == "percentile":
        # Use percentile with modal stretch (consistent with histogram display)
        # Modal stretch subtracts camera offset (mode) for better threshold detection
        percentile = float(roi_params.get("crop_threshold_percentile", 97.0))

        if isinstance(roi_volume, ZSlabSource):
            mode_value, stretch_threshold = _modal_stretch_percentile_streamed(roi_volume, percentile)
        else:
            # Compute mode (camera offset) using histogram
            sample = roi_volume.ravel()[::100]  # Subsample for speed
            hist, bin_edges = np.histogram(sample, bins=256)
            mode_idx = np.argmax(hist)
            mode_value = (bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2

            # Apply modal stretch: subtract mode, clip to 0 - GPU-accelerated
            xp = get_array_module_from_array(roi_volume)
            stretched = xp_clip(roi_volume.astype(xp.float32) - mode_value, 0, None)

            # Compute percentile on stretched data, then add mode back - GPU-accelerated
            stretch_threshold = float(xp_percentile(stretched, percentile))
        threshold = stretch_threshold + mode_value

        roi_kwargs["threshold"] = threshold
        logger.info(
            f"Using percentile {percentile:.1f}th with modal stretch: "
            f"mode={mode_value:.1f}, stretch_thr={stretch_threshold:.1f}, final={threshold:.1f}"
        )
    elif roi_method == "manual":
        # Use manual threshold value
        threshold = float(roi_params.get("crop_threshold_manual", 150.0))
        roi_kwargs["threshold"] = threshold
        logger.info(f"Using manual threshold = {threshold:.1f} for ROI detection")
    # 'robust' and 'otsu' auto-calculate thresholds

    try:
        if use_gpu:
            roi = detect_roi_gpu(roi_volume, z_extra_volumes=z_extra_volumes, br_subtracted=br_subtracted, **roi_kwargs)
        else:
            # CPU connected components (subset of roi_kwargs supported)
            cpu_kwargs = {
                "padding": roi_kwargs["padding"],
                "min_size": roi_kwargs["min_size"],
                "method": roi_kwargs["method"],
                "min_component_pct": roi_kwargs["min_component_pct"],
            }
            if "threshold" in roi_kwargs:
                cpu_kwargs["threshold"] = roi_kwargs["threshold"]
            roi = detect_roi_connected_components(
                roi_volume,
                z_extra_volumes=z_extra_volumes,
                br_subtracted=br_subtracted,
                **cpu_kwargs,
            )
    except Exception as e:
        logger.error(f"ROI detection failed: {e}")
        raise RuntimeError(f"Failed to detect ROI for crop calculation: {e}") from e

    _gpu_illegal_addr_probe("detect_roi_gpu", use_gpu)

    # Ensure ROI was detected (not None)
    if roi is None:
        raise RuntimeError("ROI detection returned None - no signal detected in volume")

    # roi format: (z_min, z_max, y_min, y_max, x_min, x_max)
    #
    # Checked, not assumed. detect_roi_gpu is declared to return EITHER that 6-tuple or
    # a (bounds, ndarray) pair depending on its arguments, so everything below -- the
    # slice bounds, the min-size expansion -- is indexing a union. Asserting the shape
    # here makes the invariant the comment already claims a real one, and a pair leaking
    # through fails with its shape named instead of slicing an array by an ndarray.
    if len(roi) != 6 or not all(isinstance(v, (int, np.integer)) for v in roi):
        raise RuntimeError(
            f"ROI detection returned {roi!r:.80} — expected a 6-tuple of ints "
            f"(z_min, z_max, y_min, y_max, x_min, x_max). This is a detector contract "
            f"violation, not a data problem; report it with the failing volume."
        )
    roi = tuple(int(v) for v in roi)

    # XY bounding box from the contrast-stretched Z-MIP of the ROI (membrane) channel — the PRIMARY
    # XY-crop method (issue #540). The percentile/robust detector above blows the XY box up to the
    # full frame on plates with granular out-of-focus scatter (bright compact specks across the
    # whole frame at every Z, e.g. 8806); the MIP + p{stretch}-stretch + low-Otsu + morphology
    # method isolates the tissue footprint from that scatter. It OVERRIDES the detector's XY box;
    # the object-count Z-extent below still sets Z, and the crop-% step downstream adds the margin.
    # Runs on the un-rescaled ROI volume (the rescale amplifies scatter). Detector XY is the
    # fallback if this returns nothing.
    try:
        xy_box = detect_xy_bbox_mip_otsu(
            roi_volume_orig,
            stretch_hi_pct=float(roi_params.get("crop_xy_mip_stretch_pct", 98.5)),
            close_iter=int(roi_params.get("crop_xy_mip_close_iter", 10)),
            open_iter=int(roi_params.get("crop_xy_mip_open_iter", 3)),
            use_gpu=use_gpu,
        )
    except Exception as exc:  # noqa: BLE001 — best-effort; keep detector XY on failure
        logger.warning(f"XY MIP-Otsu detection failed ({exc}); keeping detector XY box")
        xy_box = None
    _gpu_illegal_addr_probe("detect_xy_bbox_mip_otsu", use_gpu)
    if xy_box is not None:
        logger.info(
            f"XY (MIP p{roi_params.get('crop_xy_mip_stretch_pct', 98.5)}+Otsu): "
            f"Y[{xy_box[0]}:{xy_box[1]}] X[{xy_box[2]}:{xy_box[3]}] "
            f"(detector had Y[{roi[2]}:{roi[3]}] X[{roi[4]}:{roi[5]}])"
        )
        roi = (roi[0], roi[1], xy_box[0], xy_box[1], xy_box[2], xy_box[3])

    # Granular-scatter fallback (issue #540). When the compact-object count covers the WHOLE stack
    # it has found no boundary, and on plates like 3500008806 that is because the far side's
    # out-of-focus glow breaks into thousands of compact noise components on every slice. Trim
    # only a long run of end slices that the object count calls occupied but that hold no
    # persistent nucleus-scale band-pass blob inside the XY box (see _bandpass_blob_z_bounds).
    # Every plate whose object-count extent already ends inside the stack is unchanged.
    # Skipped for XY-only crops, which keep the full volume Z range regardless of the extent.
    if (
        not crop_xy_only
        and obj_z_bounds is not None
        and obj_z_bounds[0] == 0
        and obj_z_bounds[1] == roi_volume.shape[0]
        and "counts" in obj_stats
        and str(roi_params.get("crop_z_scatter_fallback", "true")).lower() in ("true", "1", "yes")
    ):
        from bfs2.segmentation.roi_detection import _bandpass_blob_z_bounds

        y0, y1, x0, x1 = roi[2], roi[3], roi[4], roi[5]
        try:
            blob_z = _bandpass_blob_z_bounds(
                [
                    v.crop_yx(slice(y0, y1), slice(x0, x1)) if isinstance(v, ZSlabSource) else v[:, y0:y1, x0:x1]
                    for v in [roi_volume_orig, *z_extra_orig]
                ],
                use_gpu,
                obj_stats["counts"],
                int(obj_stats["level"]),
                pad=int(roi_params.get("crop_z_obj_pad", 4)),
                min_trim=int(roi_params.get("crop_z_scatter_min_trim", 10)),
            )
        except Exception as exc:  # noqa: BLE001 — best-effort; keep the object-count extent on failure
            logger.warning(f"Band-pass blob Z fallback failed ({exc}); keeping the full-stack object-count extent")
            blob_z = None
        _gpu_illegal_addr_probe("bandpass_blob_z_bounds", use_gpu)
        if blob_z is not None:
            logger.info(
                f"Object-count Z-extent was the full stack; band-pass blob fallback -> Z[{blob_z[0]}:{blob_z[1]}]"
            )
            obj_z_bounds = blob_z

    # Override the detector's Z bounds with the object-count Z-extent (computed on the
    # original volumes, before the rescale). Keeps the detector's XY bounds.
    if obj_z_bounds is not None:
        logger.info(f"Object-count Z-extent override: Z[{roi[0]}:{roi[1]}] -> Z[{obj_z_bounds[0]}:{obj_z_bounds[1]}]")
        roi = (int(obj_z_bounds[0]), int(obj_z_bounds[1]), roi[2], roi[3], roi[4], roi[5])

    # 2. Enforce minimum ROI size to prevent small objects from creating tiny crops
    # Default minimum: 10 Z-planes, 256x256 XY
    if min_roi_size is None:
        min_z = int(roi_params.get("crop_min_roi_z", 10))
        min_y = int(roi_params.get("crop_min_roi_y", 256))
        min_x = int(roi_params.get("crop_min_roi_x", 256))
        min_roi_size = (min_z, min_y, min_x)

    roi_z = roi[1] - roi[0]
    roi_y = roi[3] - roi[2]
    roi_x = roi[5] - roi[4]

    # Expand ROI if smaller than minimum
    roi_list = list(roi)
    expanded = False

    if roi_z < min_roi_size[0]:
        expand_z = min_roi_size[0] - roi_z
        expand_before = expand_z // 2
        expand_after = expand_z - expand_before
        roi_list[0] = max(0, roi_list[0] - expand_before)
        roi_list[1] = min(roi_volume.shape[0], roi_list[1] + expand_after)
        roi_z = roi_list[1] - roi_list[0]
        expanded = True

    if roi_y < min_roi_size[1]:
        expand_y = min_roi_size[1] - roi_y
        expand_before = expand_y // 2
        expand_after = expand_y - expand_before
        roi_list[2] = max(0, roi_list[2] - expand_before)
        roi_list[3] = min(roi_volume.shape[1], roi_list[3] + expand_after)
        roi_y = roi_list[3] - roi_list[2]
        expanded = True

    if roi_x < min_roi_size[2]:
        expand_x = min_roi_size[2] - roi_x
        expand_before = expand_x // 2
        expand_after = expand_x - expand_before
        roi_list[4] = max(0, roi_list[4] - expand_before)
        roi_list[5] = min(roi_volume.shape[2], roi_list[5] + expand_after)
        roi_x = roi_list[5] - roi_list[4]
        expanded = True

    if expanded:
        roi = tuple(roi_list)
        logger.info(f"ROI expanded to minimum size: Z>={min_roi_size[0]}, Y>={min_roi_size[1]}, X>={min_roi_size[2]}")

    logger.info(
        f"ROI detected: Z={roi_z}, Y={roi_y}, X={roi_x} "
        f"(coords: Z={roi[0]}:{roi[1]}, Y={roi[2]}:{roi[3]}, X={roi[4]}:{roi[5]})"
    )

    # 3. Calculate center crop within ROI
    if crop_xy_only:
        # XY-only mode: crop XY to percentage, keep FULL volume Z-range (not just ROI Z)
        full_z_depth = roi_volume.shape[0]
        crop_z_size = full_z_depth  # Keep ALL Z planes from volume
        crop_y_size = int(roi_y * crop_percentage / 100)
        crop_x_size = int(roi_x * crop_percentage / 100)
        logger.info(
            f"XY-only crop mode: keeping full volume Z-range ({full_z_depth} planes), cropping XY to {crop_percentage}%"
        )
    else:
        # Z+XY mode: Z = full detected ROI range, XY = percentage
        crop_z_size = roi_z  # Full detected ROI Z range (NOT percentage)
        crop_y_size = int(roi_y * crop_percentage / 100)
        crop_x_size = int(roi_x * crop_percentage / 100)
        logger.info(f"Z+XY crop mode: using full ROI Z-range ({roi_z} planes), cropping XY to {crop_percentage}%")

    # Ensure minimum sizes
    crop_z_size = max(1, crop_z_size)
    crop_y_size = max(10, crop_y_size)
    crop_x_size = max(10, crop_x_size)

    # 4. Determine crop bounds based on percentage

    if crop_percentage == 100:
        # 100%: Use exact ROI bounds - no padding, no recentering
        if crop_xy_only:
            z_min, z_max = 0, roi_volume.shape[0]
        else:
            z_min, z_max = roi[0], roi[1]
        y_min, y_max = roi[2], roi[3]
        x_min, x_max = roi[4], roi[5]
        logger.info("Crop 100%: using exact ROI bounds" + (" (full Z for XY-only mode)" if crop_xy_only else ""))
    elif crop_percentage > 100:
        # >100%: Expand XY beyond ROI to add padding, clamp to volume bounds
        if crop_xy_only:
            z_min, z_max = 0, roi_volume.shape[0]
        else:
            z_min, z_max = roi[0], roi[1]

        y_min, y_max = expand_bounds_to_percentage(roi[2], roi[3], crop_percentage, y_dim, min_size=crop_y_size)
        x_min, x_max = expand_bounds_to_percentage(roi[4], roi[5], crop_percentage, x_dim, min_size=crop_x_size)

        logger.info(
            f"Crop {crop_percentage}%: final padded bounds: Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}"
        )
    else:
        # <100%: Center crop on signal centroid within ROI

        # Extract ROI region and calculate intensity-weighted centroid
        if isinstance(roi_volume, ZSlabSource):
            region = roi_volume.crop(slice(roi[0], roi[1]), slice(roi[2], roi[3]), slice(roi[4], roi[5]))
            centroid = _foreground_centroid_streamed(region)
        else:
            centroid = None
            roi_region = roi_volume[roi[0] : roi[1], roi[2] : roi[3], roi[4] : roi[5]]

            # Use threshold to find foreground signal
            try:
                from skimage.filters import threshold_otsu

                thr = threshold_otsu(roi_region)
            except Exception:
                thr = xp_percentile(roi_region, 95)

            fg_mask = roi_region > thr

        if centroid is not None:
            centroid_z = int(centroid[0]) + roi[0]
            centroid_y = int(centroid[1]) + roi[2]
            centroid_x = int(centroid[2]) + roi[4]
        elif not isinstance(roi_volume, ZSlabSource) and xp_any(fg_mask):
            # Calculate centroid of foreground pixels
            xp = get_array_module_from_array(fg_mask)
            z_coords, y_coords, x_coords = xp.where(fg_mask)
            # Use .item() for safe CuPy/NumPy to Python scalar conversion
            mean_z = xp_mean(z_coords)
            mean_y = xp_mean(y_coords)
            mean_x = xp_mean(x_coords)
            centroid_z = int(mean_z.item() if hasattr(mean_z, "item") else mean_z) + roi[0]
            centroid_y = int(mean_y.item() if hasattr(mean_y, "item") else mean_y) + roi[2]
            centroid_x = int(mean_x.item() if hasattr(mean_x, "item") else mean_x) + roi[4]
        else:
            # Fallback to bounding box center
            centroid_z = (roi[0] + roi[1]) // 2
            centroid_y = (roi[2] + roi[3]) // 2
            centroid_x = (roi[4] + roi[5]) // 2

        # Calculate ROI center for comparison
        roi_center_z = (roi[0] + roi[1]) // 2
        roi_center_y = (roi[2] + roi[3]) // 2
        roi_center_x = (roi[4] + roi[5]) // 2
        logger.info(f"Signal centroid: Z={centroid_z}, Y={centroid_y}, X={centroid_x}")
        logger.info(f"ROI center: Z={roi_center_z}, Y={roi_center_y}, X={roi_center_x}")
        logger.info(
            f"Centroid offset from ROI center: dZ={centroid_z - roi_center_z}, dY={centroid_y - roi_center_y}, dX={centroid_x - roi_center_x}"
        )

        # Calculate symmetric bounds around centroid (XY only, Z uses ROI bounds)
        y_half = crop_y_size // 2
        x_half = crop_x_size // 2

        if crop_xy_only:
            # XY-only: use full volume Z range, skip centroid centering for Z
            z_min = 0
            z_max = roi_volume.shape[0]
        else:
            # Full detected ROI Z range (no percentage/centroid centering for Z)
            z_min = roi[0]
            z_max = roi[1]
        y_min = centroid_y - y_half
        y_max = centroid_y + (crop_y_size - y_half)
        x_min = centroid_x - x_half
        x_max = centroid_x + (crop_x_size - x_half)

        logger.info(f"Initial crop bounds (before clipping): Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")

        # Clip Z to appropriate bounds
        if crop_xy_only:
            # XY-only: clip to volume bounds (full Z)
            z_min = max(0, z_min)
            z_max = min(roi_volume.shape[0], z_max)
        else:
            # Z is already set to ROI bounds, just safety clip
            z_min = max(0, z_min)
            z_max = min(roi_volume.shape[0], z_max)

        if y_min < roi[2]:
            y_max += roi[2] - y_min
            y_min = roi[2]
        if y_max > roi[3]:
            y_min -= y_max - roi[3]
            y_max = roi[3]
        y_min = max(roi[2], y_min)
        y_max = min(roi[3], y_max)

        if x_min < roi[4]:
            x_shift = roi[4] - x_min
            x_max += x_shift
            x_min = roi[4]
            logger.debug(f"X bounds shifted right by {x_shift} to stay within ROI")
        if x_max > roi[5]:
            x_shift = x_max - roi[5]
            x_min -= x_shift
            x_max = roi[5]
            logger.debug(f"X bounds shifted left by {x_shift} to stay within ROI")
        x_min = max(roi[4], x_min)
        x_max = min(roi[5], x_max)

        logger.info(f"Final crop bounds (after clipping): Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")

    # Return coordinates and dimensions
    crop_coords = (z_min, z_max, y_min, y_max, x_min, x_max)
    original_dims = (volume.shape[0], y_dim, x_dim)
    cropped_dims = (z_max - z_min, y_max - y_min, x_max - x_min)

    logger.info(f"Crop coordinates: Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")
    logger.info(f"Dimensions: {original_dims} -> {cropped_dims} ({crop_percentage}%)")

    reduction = (
        (cropped_dims[0] * cropped_dims[1] * cropped_dims[2])
        / (original_dims[0] * original_dims[1] * original_dims[2])
        * 100
    )
    logger.info(f"Volume reduction: {100 - reduction:.1f}% smaller ({reduction:.2f}% of original)")

    return crop_coords, original_dims, cropped_dims


def apply_crop_to_volume(
    volume: np.ndarray,
    crop_coords: tuple[int, int, int, int, int, int],
    axis_order: str | None = None,
) -> np.ndarray:
    """
    Apply crop coordinates to volume.

    Parameters
    ----------
    volume : ndarray
        Input volume (Z, Y, X) or (Z, C, Y, X) or (T, Z, Y, X) or (T, Z, C, Y, X)
    crop_coords : tuple
        (z_min, z_max, y_min, y_max, x_min, x_max)
    axis_order : str, optional
        Explicit layout for 4D inputs to disambiguate ``"ZCYX"`` from ``"TZYX"``.
        When provided, the leading axes are interpreted exactly as named (the
        z-crop is applied to the ``Z`` axis and the time/channel axis is kept
        in full).

        For 4D inputs, ``axis_order`` is **required whenever the layout is
        ambiguous** — i.e. when ``volume.shape[1] < 10``, which could be either
        ``(Z, C, Y, X)`` (small channel axis) or a short timelapse
        ``(T, Z, Y, X)`` (few z-slices). In that case omitting ``axis_order``
        raises a ``ValueError`` instead of guessing, so a short timelapse can no
        longer be silently misread as channels (which would drop timepoints by
        cropping the time axis).

        For the *unambiguous* 4D case (``volume.shape[1] >= 10``) the layout is
        treated as ``(T, Z, Y, X)`` when ``axis_order`` is omitted, preserving
        prior behavior for large-Z timelapses.

    Returns
    -------
    cropped : ndarray
        Cropped volume with same number of dimensions

    Raises
    ------
    ValueError
        If a 4D volume with an ambiguous layout (``shape[1] < 10``) is passed
        without an explicit ``axis_order``, or if an unsupported ``axis_order``
        is given.

    Examples
    --------
    >>> # 3D volume
    >>> vol = np.random.rand(100, 512, 512)
    >>> coords = (10, 60, 100, 300, 100, 300)
    >>> cropped = apply_crop_to_volume(vol, coords)
    >>> cropped.shape
    (50, 200, 200)

    >>> # 4D volume (Z, C, Y, X) — ambiguous, so axis_order is required
    >>> vol = np.random.rand(100, 2, 512, 512)
    >>> cropped = apply_crop_to_volume(vol, coords, axis_order="ZCYX")
    >>> cropped.shape
    (50, 2, 200, 200)

    >>> # 4D short timelapse — disambiguate with axis_order
    >>> vol = np.random.rand(5, 100, 512, 512)
    >>> cropped = apply_crop_to_volume(vol, coords, axis_order="TZYX")
    >>> cropped.shape
    (5, 50, 200, 200)
    """
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

    if volume.ndim == 3:
        # (Z, Y, X)
        return volume[z_min:z_max, y_min:y_max, x_min:x_max]
    elif volume.ndim == 4:
        # Could be (Z, C, Y, X) or (T, Z, Y, X)
        if axis_order is not None:
            order = axis_order.upper()
            if order == "ZCYX":
                return volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
            elif order == "TZYX":
                return volume[:, z_min:z_max, y_min:y_max, x_min:x_max]
            else:
                raise ValueError(f"Unsupported axis_order {axis_order!r} for 4D volume. Expected 'ZCYX' or 'TZYX'.")
        # No explicit layout. A small second axis (< 10) is genuinely
        # ambiguous: it could be channels (Z, C, Y, X) or the z-axis of a
        # short timelapse (T, Z, Y, X) with few z-slices. Guessing here risks
        # cropping the wrong axis and silently dropping timepoints, so require
        # the caller to disambiguate.
        if volume.shape[1] < 10:
            raise ValueError(
                f"Ambiguous 4D volume layout (shape={volume.shape}): a small "
                "second axis could be channels (Z, C, Y, X) or the z-axis of a "
                "short timelapse (T, Z, Y, X). Pass axis_order='TZYX' or "
                "axis_order='ZCYX' to disambiguate instead of relying on a guess."
            )
        # Unambiguous (shape[1] >= 10): treat first dimension as time (T, Z, Y, X).
        return volume[:, z_min:z_max, y_min:y_max, x_min:x_max]
    elif volume.ndim == 5:
        # (T, Z, C, Y, X)
        return volume[:, z_min:z_max, :, y_min:y_max, x_min:x_max]
    else:
        raise ValueError(f"Unsupported volume dimensions: {volume.shape}")


def get_crop_suffix(params: dict[str, str]) -> str:
    """
    Get folder suffix based on crop settings.

    Parameters
    ----------
    params : dict
        Processing parameters

    Returns
    -------
    str
        "_Crop" if crop enabled, else ""

    Examples
    --------
    >>> params = {"crop_enabled": "True"}
    >>> get_crop_suffix(params)
    '_Crop'
    >>> params = {"crop_enabled": "False"}
    >>> get_crop_suffix(params)
    ''
    """
    # This used to try `from BFS import get_param` when "BFS" was in
    # sys.modules, falling back to direct dict access otherwise. BFS.py defines
    # exactly one top-level name -- run_streamlit_ui -- so that import always
    # raised ImportError, was swallowed by a blanket `except Exception`, and
    # landed on the very same fallback. Only the fallback ever ran.
    crop_enabled_str = params.get("crop_enabled", "False")
    crop_enabled = crop_enabled_str in ["True", "true", "1", True]

    if crop_enabled:
        return "_Crop"
    return ""


def get_output_folder_name_with_crop(base_name: str, params: dict[str, str]) -> str:
    """
    Append _Crop suffix to folder name if crop enabled.

    Parameters
    ----------
    base_name : str
        Base folder name (e.g., "Raw_Denoised")
    params : dict
        Processing parameters

    Returns
    -------
    str
        Folder name with _Crop suffix if enabled

    Examples
    --------
    >>> get_output_folder_name_with_crop("Raw_Denoised", {"crop_enabled": "True"})
    'Raw_Denoised_Crop'
    >>> get_output_folder_name_with_crop("Raw_Denoised", {"crop_enabled": "False"})
    'Raw_Denoised'
    """
    suffix = get_crop_suffix(params)
    return f"{base_name}{suffix}"
