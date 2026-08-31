"""
Merged nuclei re-segmentation using targeted 3D flows.

This module handles cropping, preprocessing, re-segmentation, and integration
of split nuclei back into the main mask.

CRITICAL FEATURES:
- Crops FULL intensity context (NOT masked) for proper normalization
- Applies percentile stretch to full crop (GUI-matched)
- Uses binary mask clipping to prevent bleeding into neighbors
- Substantial overlap filtering (50%+) to remove border artifacts

Original source: lines 2321-2676
"""

import json
import logging
from typing import Any

import numpy as np
import tifffile as tiff

# Import cross-platform path utilities
from bfs2.utils.path_utils import join_paths, safe_mkdir, win_safe_path

logger = logging.getLogger(__name__)


def create_merged_nucleus_crop_gpu(
    volume: np.ndarray, mask: np.ndarray, merged_info: dict[str, Any], padding: tuple[int, int, int] = (1, 1, 1)
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int, int, int, int, int] | None]:
    """
    GPU-accelerated cropping around a merged nucleus for re-segmentation.

    CRITICAL: This function preserves FULL intensity context for proper normalization.
    The workflow matches Cellpose GUI:
    1. Crop full bounding box region (NO masking applied to volume)
    2. Normalization sees complete intensity range (like GUI)
    3. Segmentation handles object separation

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z,Y,X)
    mask : np.ndarray
        Segmentation mask (Z,Y,X)
    merged_info : dict
        Dictionary with merged nucleus information (must contain 'bbox' and 'obj_id')
    padding : tuple of int, optional
        Padding (z,y,x) around bbox (default: (1,1,1))

    Returns
    -------
    volume_crop : np.ndarray or None
        Cropped volume with FULL intensity context (NOT masked)
    binary_mask : np.ndarray or None
        Binary mask of original object (reference only)
    crop_coords : tuple or None
        Coordinates (z_min, y_min, x_min, z_max, y_max, x_max)

    Notes
    -----
    Original implementation: lines 2321-2399

    The volume crop retains full intensity context - normalization sees complete range.
    Binary mask is returned for reference but NOT applied before normalization.

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> mask = np.random.randint(0, 100, (50, 512, 512), dtype=np.uint16)
    >>> merged_info = {'obj_id': 42, 'bbox': (10, 100, 100, 30, 300, 300)}
    >>> crop, binary, coords = create_merged_nucleus_crop_gpu(vol, mask, merged_info)
    >>> if crop is not None:
    ...     print(f"Crop shape: {crop.shape}")
    """
    try:
        import cupy as cp

        bbox = merged_info["bbox"]
        z_min, y_min, x_min, z_max, y_max, x_max = bbox

        # Add padding
        z_pad, y_pad, x_pad = padding
        z_min_crop = max(0, z_min - z_pad)
        y_min_crop = max(0, y_min - y_pad)
        x_min_crop = max(0, x_min - x_pad)
        z_max_crop = min(volume.shape[0], z_max + z_pad)
        y_max_crop = min(volume.shape[1], y_max + y_pad)
        x_max_crop = min(volume.shape[2], x_max + x_pad)

        # Transfer to GPU if needed
        if not isinstance(volume, cp.ndarray):
            volume_gpu = cp.asarray(volume)
        else:
            volume_gpu = volume

        if not isinstance(mask, cp.ndarray):
            mask_gpu = cp.asarray(mask)
        else:
            mask_gpu = mask

        # Extract crops on GPU. S10: no redundant `.copy()` here — `cp.asnumpy`
        # below already materializes an independent host copy, so the extra
        # device-side duplication of the crop was pure allocation overhead.
        volume_crop = volume_gpu[z_min_crop:z_max_crop, y_min_crop:y_max_crop, x_min_crop:x_max_crop]

        mask_crop = mask_gpu[z_min_crop:z_max_crop, y_min_crop:y_max_crop, x_min_crop:x_max_crop]

        # Create binary mask for just this object
        obj_id = merged_info["obj_id"]
        binary_mask = (mask_crop == obj_id).astype(cp.uint8)

        # Keep volume_crop unmasked so normalization sees full intensity context (matches Cellpose GUI).

        # Transfer back to CPU for Cellpose
        volume_crop_cpu = cp.asnumpy(volume_crop)
        binary_mask_cpu = cp.asnumpy(binary_mask)

        crop_coords = (z_min_crop, y_min_crop, x_min_crop, z_max_crop, y_max_crop, x_max_crop)

        # S10: release the per-object GPU temporaries before returning so peak
        # VRAM does not accumulate across the merged-object loop. Host copies are
        # already made above, so the device arrays are safe to drop. Only delete
        # the full-volume arrays we allocated here (when the caller handed us
        # host arrays); never free the caller's own device arrays.
        del volume_crop, mask_crop, binary_mask
        if not isinstance(volume, cp.ndarray):
            del volume_gpu
        if not isinstance(mask, cp.ndarray):
            del mask_gpu
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

        return volume_crop_cpu, binary_mask_cpu, crop_coords

    except Exception as e:
        logger.error(f"GPU crop creation failed: {e}")
        return None, None, None


def integrate_resegmented_results_gpu(
    original_mask: np.ndarray,
    reseg_mask: np.ndarray,
    crop_coords: tuple[int, int, int, int, int, int],
    obj_id: int,
    new_id_start: int,
    merged_min_overlap_ratio: float = 0.5,
) -> tuple[np.ndarray, list[int]]:
    """
    GPU-accelerated integration of re-segmented results back into the original mask.

    CRITICAL FEATURES:
    - Substantial overlap filtering: Only keep objects with 50%+ overlap
    - Binary mask clipping: Use original merged nucleus as binary mask
    - Prevents 3D flows from bleeding into neighboring nuclei
    - Only pixels from original merged nucleus receive new split IDs

    Parameters
    ----------
    original_mask : np.ndarray
        Original segmentation mask (Z,Y,X)
    reseg_mask : np.ndarray
        Re-segmented mask from 3D flows (crop shape)
    crop_coords : tuple of int
        Coordinates (z_min, y_min, x_min, z_max, y_max, x_max)
    obj_id : int
        Original object ID that was re-segmented
    new_id_start : int
        Starting ID for new objects
    merged_min_overlap_ratio : float, optional
        Minimum overlap ratio (default: 0.5 = 50%)

    Returns
    -------
    updated_mask : np.ndarray
        Mask with integrated re-segmentation results
    new_object_ids : list of int
        List of new object IDs assigned

    Notes
    -----
    Original implementation: lines 2401-2498

    Overlap ratio = (pixels in both masks) / (total pixels in reseg object)
    Only objects with overlap >= merged_min_overlap_ratio are kept.

    Examples
    --------
    >>> orig_mask = np.random.randint(0, 100, (50, 512, 512), dtype=np.uint16)
    >>> reseg_mask = np.random.randint(0, 5, (25, 150, 150), dtype=np.uint16)
    >>> crop_coords = (10, 100, 100, 35, 250, 250)
    >>> updated, new_ids = integrate_resegmented_results_gpu(
    ...     orig_mask, reseg_mask, crop_coords, obj_id=42, new_id_start=200
    ... )
    >>> len(new_ids)  # Number of split objects kept
    """
    try:
        import cupy as cp

        z_min, y_min, x_min, z_max, y_max, x_max = crop_coords

        # Transfer to GPU
        if not isinstance(original_mask, cp.ndarray):
            integrated_mask = cp.asarray(original_mask)
        else:
            integrated_mask = original_mask.copy()

        reseg_mask_gpu = cp.asarray(reseg_mask)

        # Extract original merged nucleus mask from crop region for overlap filtering
        original_crop_mask = integrated_mask[z_min:z_max, y_min:y_max, x_min:x_max]
        original_merged_mask = original_crop_mask == obj_id

        # Remove original merged object
        integrated_mask[integrated_mask == obj_id] = 0

        # Get unique objects in re-segmented mask
        reseg_ids = cp.unique(reseg_mask_gpu)
        reseg_ids = reseg_ids[reseg_ids > 0]  # Remove background

        if len(reseg_ids) == 0:
            logger.warning(f"No objects found in re-segmented mask for object {obj_id}")
            return cp.asnumpy(integrated_mask), []

        # Binary mask clipping: Use original merged nucleus to constrain split results
        current_id = new_id_start
        new_object_ids = []
        filtered_count = 0

        for reseg_id in reseg_ids:
            # Get mask for this re-segmented object
            obj_mask = reseg_mask_gpu == reseg_id

            # Check overlap with original merged nucleus mask
            overlap_mask = obj_mask & original_merged_mask
            overlap_pixels = int(cp.sum(overlap_mask))
            total_pixels = int(cp.sum(obj_mask))

            # Calculate overlap ratio
            overlap_ratio = overlap_pixels / total_pixels if total_pixels > 0 else 0

            # Only keep objects with substantial overlap (filters out border objects)
            if overlap_ratio >= merged_min_overlap_ratio:
                # CRITICAL: Clip split mask using original merged nucleus as binary mask
                # This prevents 3D flows from bleeding into neighboring nuclei
                clipped_obj_mask = obj_mask & original_merged_mask
                clipped_pixels = int(cp.sum(clipped_obj_mask))

                if clipped_pixels > 0:
                    # Only copy pixels that were originally part of the merged nucleus
                    integrated_mask[z_min:z_max, y_min:y_max, x_min:x_max][clipped_obj_mask] = current_id

                    new_object_ids.append(current_id)
                    logger.debug(
                        f"Clipped reseg object {reseg_id} -> ID {current_id}: "
                        f"{overlap_pixels}/{total_pixels} overlap ({overlap_ratio:.1%}), "
                        f"{clipped_pixels}/{total_pixels} pixels kept after clipping"
                    )
                    current_id += 1
                else:
                    logger.warning(f"Reseg object {reseg_id} has no pixels after clipping with original merged mask")
                    filtered_count += 1
            else:
                # This object has insufficient overlap - likely border object, filter it out
                filtered_count += 1
                logger.debug(
                    f"Filtered out reseg object {reseg_id}: only "
                    f"{overlap_pixels}/{total_pixels} pixels overlap ({overlap_ratio:.1%}), "
                    f"below {merged_min_overlap_ratio:.0%} threshold"
                )

        logger.info(
            f"Re-segmentation of object {obj_id}: {len(new_object_ids)} kept, "
            f"{filtered_count} filtered (border/clipped): IDs {new_object_ids}"
        )

        return cp.asnumpy(integrated_mask), new_object_ids

    except Exception as e:
        logger.error(f"GPU integration failed: {e}")
        return original_mask, []


def save_merged_nucleus_crops(
    volume_crop: np.ndarray,
    binary_mask_crop: np.ndarray,
    merged_info: dict[str, Any],
    base_name: str,
    output_path: str,
    split_mask: np.ndarray | None = None,
    final_object_ids: list[int] | None = None,
    preprocessed_crop: np.ndarray | None = None,
    save_merged_crops: bool = True,
    merged_volume_threshold: float = 2.0,
    merged_z_peak_threshold: int = 2,
    merged_score_threshold: float = 0.4,
    merged_smoothing_sigma: float = 1.0,
    merged_padding: tuple[int, int, int] = (1, 1, 1),
) -> None:
    """
    Save cropped volumes of merged nuclei for parameter tuning and analysis.

    Parameters
    ----------
    volume_crop : np.ndarray
        Raw volume crop around merged nucleus
    binary_mask_crop : np.ndarray
        Binary mask crop of the original segmented object
    merged_info : dict
        Dictionary with merged nucleus information
    base_name : str
        Original file base name (without extension)
    output_path : str
        Main output directory path
    split_mask : np.ndarray or None, optional
        Re-segmented mask showing 3D flows splitting results
    final_object_ids : list of int or None, optional
        List of final object IDs assigned in the full mask
    preprocessed_crop : np.ndarray or None, optional
        Preprocessed/filtered volume crop for debugging
    save_merged_crops : bool, optional
        Whether to save crops (default: True)
    merged_volume_threshold : float, optional
        Detection parameter for metadata (default: 2.0)
    merged_z_peak_threshold : int, optional
        Detection parameter for metadata (default: 2)
    merged_score_threshold : float, optional
        Detection parameter for metadata (default: 0.4)
    merged_smoothing_sigma : float, optional
        Detection parameter for metadata (default: 1.0)
    merged_padding : tuple of int, optional
        Padding used for cropping (default: (1,1,1))

    Notes
    -----
    Original implementation: lines 2542-2676

    Creates MergedNucleiCrops/ subdirectory and saves:
    - *_raw.tif: Raw volume crop
    - *_raw_filtered.tif: Preprocessed crop (debugging)
    - *_mask.tif: Original mask crop (pixel value = obj_id)
    - *_splitmask.tif: 3D flows split results (final IDs)
    - *_metadata.json: Detection parameters and results

    Examples
    --------
    >>> vol_crop = np.random.randint(0, 10000, (20, 100, 100), dtype=np.uint16)
    >>> mask_crop = np.random.randint(0, 2, (20, 100, 100), dtype=np.uint8)
    >>> merged_info = {'obj_id': 42, 'volume': 10000, ...}
    >>> save_merged_nucleus_crops(vol_crop, mask_crop, merged_info, 'vol_001', '/output')
    """
    if not save_merged_crops:
        return

    try:
        # Create MergedNucleiCrops subdirectory (cross-platform)
        crops_dir = join_paths(output_path, "MergedNucleiCrops")
        safe_mkdir(crops_dir)

        obj_id = merged_info["obj_id"]

        # Generate filenames with object ID suffix
        raw_filename = f"{base_name}_obj{obj_id}_raw.tif"
        filtered_filename = f"{base_name}_obj{obj_id}_raw_filtered.tif"
        mask_filename = f"{base_name}_obj{obj_id}_mask.tif"
        split_filename = f"{base_name}_obj{obj_id}_splitmask.tif"

        raw_path = join_paths(crops_dir, raw_filename)
        filtered_path = join_paths(crops_dir, filtered_filename)
        mask_path = join_paths(crops_dir, mask_filename)
        split_path = join_paths(crops_dir, split_filename)

        # Save raw volume crop
        volume_crop_safe = np.clip(volume_crop, 0, 65535).astype(np.uint16)
        tiff.imwrite(win_safe_path(raw_path), volume_crop_safe, compression="zlib", metadata={"axes": "ZYX"})
        logger.info(f"Saved merged nucleus raw crop: {raw_filename}")

        # Save preprocessed/filtered volume crop (for debugging)
        if preprocessed_crop is not None:
            if preprocessed_crop.dtype in (np.float32, np.float64):
                # Normalize to 0-65535 range if it's float
                preprocessed_min = preprocessed_crop.min()
                preprocessed_max = preprocessed_crop.max()
                if preprocessed_max > preprocessed_min:
                    preprocessed_normalized = (
                        (preprocessed_crop - preprocessed_min) / (preprocessed_max - preprocessed_min) * 65535
                    )
                else:
                    preprocessed_normalized = preprocessed_crop * 0
                preprocessed_safe = np.clip(preprocessed_normalized, 0, 65535).astype(np.uint16)
            else:
                preprocessed_safe = np.clip(preprocessed_crop, 0, 65535).astype(np.uint16)

            tiff.imwrite(win_safe_path(filtered_path), preprocessed_safe, compression="zlib", metadata={"axes": "ZYX"})
            logger.info(f"Saved merged nucleus filtered crop: {filtered_filename}")

        # Save binary mask crop (use actual object ID as pixel value)
        binary_mask_safe = (binary_mask_crop > 0).astype(np.uint8)
        mask_crop_16bit = (binary_mask_safe.astype(np.uint16) * obj_id).astype(np.uint16)
        tiff.imwrite(win_safe_path(mask_path), mask_crop_16bit, compression="zlib", metadata={"axes": "ZYX"})
        logger.info(f"Saved merged nucleus mask crop: {mask_filename}")

        # Save split mask if provided
        if split_mask is not None:
            # Relabel split mask to use final object IDs
            split_mask_final = np.zeros_like(split_mask, dtype=np.uint16)

            if final_object_ids is not None:
                split_ids = np.unique(split_mask)
                split_ids = split_ids[split_ids > 0]

                # Map raw split IDs to final object IDs
                for i, split_id in enumerate(split_ids):
                    if i < len(final_object_ids):
                        split_mask_final[split_mask == split_id] = final_object_ids[i]
                    else:
                        split_mask_final[split_mask == split_id] = split_id

                logger.debug(
                    f"Relabeled split mask: {dict(zip(split_ids, final_object_ids[: len(split_ids)], strict=False))}"
                )
            else:
                split_mask_final = np.clip(split_mask, 0, 65535).astype(np.uint16)
                logger.debug("Using original split mask IDs (no final IDs provided)")

            tiff.imwrite(win_safe_path(split_path), split_mask_final, compression="zlib", metadata={"axes": "ZYX"})
            logger.info(f"Saved split mask crop: {split_filename}")

        # Save metadata as JSON
        metadata_filename = f"{base_name}_obj{obj_id}_metadata.json"
        metadata_path = join_paths(crops_dir, metadata_filename)

        metadata = {
            "obj_id": int(obj_id),
            "original_file": base_name,
            "volume": int(merged_info["volume"]),
            "normalized_volume": float(merged_info["normalized_volume"]),
            "merge_score": float(merged_info["merge_score"]),
            "bbox": [int(x) for x in merged_info["bbox"]],
            "crop_shape": [int(x) for x in volume_crop.shape],
            "z_peak_count": int(merged_info["z_stats"]["peak_count"]),
            "mean_peak_distance": float(merged_info["z_stats"]["mean_peak_distance"]),
            "max_valley_depth": float(merged_info["z_stats"]["max_valley_depth"]),
            "z_elongation_ratio": float(merged_info["volume_stats"]["z_elongation_ratio"]),
            "xy_diameter": float(merged_info["volume_stats"]["xy_diameter"]),
            "resegmentation_results": {
                "final_object_ids": final_object_ids if final_object_ids else [],
                "split_success": bool(final_object_ids),
                "split_count": len(final_object_ids) if final_object_ids else 0,
            },
            "detection_parameters": {
                "volume_threshold": merged_volume_threshold,
                "z_peak_threshold": merged_z_peak_threshold,
                "score_threshold": merged_score_threshold,
                "smoothing_sigma": merged_smoothing_sigma,
                "padding": merged_padding,
            },
        }

        with open(win_safe_path(metadata_path), "w") as f:
            json.dump(metadata, f, indent=2)

        logger.debug(f"Saved merged nucleus metadata: {metadata_filename}")

    except Exception as e:
        logger.warning(f"Could not save merged nucleus crops for object {obj_id}: {e}")
