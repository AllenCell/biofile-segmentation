"""
Segmentation orchestrator for BFS 2.0 pipeline.

Coordinates segmentation execution with smart input selection and
composite image generation for multi-channel workflows.
"""

from __future__ import annotations

import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from bioio import BioImage

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

from .cellpose_wrapper import eval_2d_stitched, eval_3d_flows
from .channel_utils import (
    create_composite_image,
    extract_roi_source_volume,
    select_segmentation_input_path,
)
from .percentile_stretch import compute_background_noise_floor, preprocess_flow_volume, preprocess_stitched_volume
from .postprocessing import filter_single_slice_objects
from .roi_detection import detect_roi_smart

logger = logging.getLogger(__name__)

# ============================================================================
# Async Post-Processing Pipeline
# ============================================================================
# Allows boundary mode and other post-processing to run in background
# while GPU continues with next segmentation, maximizing GPU utilization.

_postprocess_executor: ThreadPoolExecutor | None = None
_pending_postprocess_futures: list = []


def _get_postprocess_executor() -> ThreadPoolExecutor:
    """Get or create the post-processing executor."""
    global _postprocess_executor
    if _postprocess_executor is None:
        # Use 2 workers: one for current task, one for overlap
        _postprocess_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="postprocess")
    return _postprocess_executor


def submit_async_postprocess(func, *args, **kwargs):
    """
    Submit a post-processing task to run asynchronously.

    This allows CPU-bound post-processing (like boundary mode) to run
    in a background thread while GPU segmentation continues.

    Returns
    -------
    Future
        A Future object that can be used to get the result later.
    """
    executor = _get_postprocess_executor()
    future = executor.submit(func, *args, **kwargs)
    _pending_postprocess_futures.append(future)
    return future


def wait_for_pending_postprocess(timeout: float | None = None):
    """
    Wait for all pending post-processing tasks to complete.

    Call this at the end of batch processing to ensure all tasks finish.
    """
    global _pending_postprocess_futures
    if not _pending_postprocess_futures:
        return

    logger.info(f"Waiting for {len(_pending_postprocess_futures)} pending post-processing tasks...")
    for future in as_completed(_pending_postprocess_futures, timeout=timeout):
        try:
            future.result()  # Raise any exceptions
        except Exception as e:
            logger.error(f"Post-processing task failed: {e}")

    _pending_postprocess_futures = []


def shutdown_postprocess_executor():
    """Shutdown the post-processing executor."""
    global _postprocess_executor, _pending_postprocess_futures
    if _postprocess_executor is not None:
        wait_for_pending_postprocess()
        _postprocess_executor.shutdown(wait=True)
        _postprocess_executor = None
        _pending_postprocess_futures = []


# Import debug utilities
try:
    from ..utils.debug_utils import BatchProgressLogger, PerformanceTimer, log_array_operation, log_file_io, log_step
except ImportError:
    # Fallback if debug_utils not available
    def log_step(msg, debug_mode=True): pass
    def log_file_io(*args, **kwargs): pass
    def log_array_operation(*args, **kwargs): pass
    class PerformanceTimer:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
    class BatchProgressLogger:
        def __init__(self, *args, **kwargs): pass
        def update(self, *args): pass
        def finish(self): pass


def save_preprocess_crop(
    volume: np.ndarray,
    output_dir: Path,
    base_name: str,
    suffix: str = ""
) -> None:
    """
    Save preprocessed volume crop for debugging.

    Parameters
    ----------
    volume : np.ndarray
        Preprocessed volume (float32 [0,1] or original dtype)
        Can be 3D (Z, Y, X) or 4D (Z, C, Y, X) for composite images
    output_dir : Path
        Output directory (PreprocessCrops subfolder will be created)
    base_name : str
        Base filename for the output
    suffix : str, optional
        Suffix to add (e.g., "_nuclei", "_cyto", "_composite")
    """
    try:
        import tifffile

        # Create PreprocessCrops subfolder
        preprocess_dir = output_dir / "PreprocessCrops"
        preprocess_dir.mkdir(parents=True, exist_ok=True)

        # Convert float32 [0,1] to uint16 for better compatibility
        if volume.dtype == np.float32 or volume.dtype == np.float64:
            # Scale to uint16 range
            vol_scaled = np.clip(volume * 65535, 0, 65535).astype(np.uint16)
        else:
            vol_scaled = volume

        # Save with compression and proper metadata for ImageJ
        output_path = preprocess_dir / f"{base_name}{suffix}_preprocessed.tif"

        # Determine metadata based on dimensionality
        if vol_scaled.ndim == 4:
            # 4D: (Z, C, Y, X) - composite image
            # ImageJ expects ZCYX order with proper metadata
            metadata = {'axes': 'ZCYX'}
            logger.info(f"Saving 4D composite: shape={vol_scaled.shape}, dtype={vol_scaled.dtype}, "
                       f"min={vol_scaled.min()}, max={vol_scaled.max()}, axes=ZCYX")
        elif vol_scaled.ndim == 3:
            # 3D: (Z, Y, X)
            metadata = {'axes': 'ZYX'}
            logger.info(f"Saving 3D volume: shape={vol_scaled.shape}, dtype={vol_scaled.dtype}, "
                       f"min={vol_scaled.min()}, max={vol_scaled.max()}, axes=ZYX")
        else:
            metadata = {}
            logger.warning(f"Unexpected ndim={vol_scaled.ndim}, shape={vol_scaled.shape}")

        # Use zlib compression for ImageJ compatibility (zstd is not supported by ImageJ)
        tifffile.imwrite(
            str(output_path),
            vol_scaled,
            imagej=True,
            metadata=metadata,
            compression='zlib'
        )

        file_size_mb = output_path.stat().st_size / (1024**2)
        logger.info(f"Saved preprocessed crop: {output_path} ({file_size_mb:.2f} MB)")

    except Exception as e:
        logger.warning(f"Failed to save preprocessed crop: {e}")


def find_all_input_files(
    raw_path: str,
    project_root: str,
    use_denoised: bool,
    use_raw: bool,
    custom_input_path: str,
    channel_index: int
) -> list[Path]:
    """
    Find ALL input files for batch processing.

    Returns list of ALL TIFF files matching the channel pattern in the selected directory.
    """
    # Debug logging
    logger.info(f"[find_all_input_files] raw_path={raw_path}")
    logger.info(f"[find_all_input_files] project_root={project_root}")
    logger.info(f"[find_all_input_files] use_denoised={use_denoised}, use_raw={use_raw}")
    logger.info(f"[find_all_input_files] custom_input_path='{custom_input_path}'")
    logger.info(f"[find_all_input_files] channel_index={channel_index}")

    project_root = Path(project_root)

    # Priority 1: Custom path
    if custom_input_path and custom_input_path.strip() and str(custom_input_path).lower() not in ["", "nan", "none"]:
        custom_path = Path(custom_input_path)
        if custom_path.is_file():
            return [custom_path]
        elif custom_path.is_dir():
            # Search recursively to find files in scene subfolders (e.g., filename_S0/)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(set(list(custom_path.rglob(f"*_C{channel_index}_*.tif")) + list(custom_path.rglob(f"*_C{channel_index}_*.tiff"))))
            if files:
                return files
            # Fallback to all tiffs
            files = sorted(set(list(custom_path.rglob("*.tif")) + list(custom_path.rglob("*.tiff"))))
            return files if files else []

    # Priority 2: Denoised
    if use_denoised:
        denoised_dir = project_root / "Denoised"
        if denoised_dir.exists() and denoised_dir.is_dir():
            # Search recursively to find files in scene subfolders (e.g., filename_S0/)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(set(list(denoised_dir.rglob(f"*_C{channel_index}_*.tif")) + list(denoised_dir.rglob(f"*_C{channel_index}_*.tiff"))))
            if files:
                logger.info(f"Found {len(files)} denoised files for channel {channel_index}")
                return files
            # Fallback to all tiffs
            files = sorted(set(list(denoised_dir.rglob("*.tif")) + list(denoised_dir.rglob("*.tiff"))))
            if files:
                logger.warning(f"No channel-specific files found, using {len(files)} generic TIFF files")
                return files

    # Priority 3: Raw
    if use_raw:
        raw_dir = project_root / "Raw"
        if raw_dir.exists() and raw_dir.is_dir():
            # Search recursively to find files in scene subfolders (e.g., filename_S0/)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(set(list(raw_dir.rglob(f"*_C{channel_index}_*.tif")) + list(raw_dir.rglob(f"*_C{channel_index}_*.tiff"))))
            if files:
                logger.info(f"Found {len(files)} raw files for channel {channel_index}")
                return files
            # Fallback to all tiffs
            files = sorted(set(list(raw_dir.rglob("*.tif")) + list(raw_dir.rglob("*.tiff"))))
            if files:
                logger.warning(f"No channel-specific files found, using {len(files)} generic TIFF files")
                return files

    # Priority 4: Original raw path
    logger.info("[find_all_input_files] Trying Priority 4: raw_path")
    raw_path = Path(raw_path)
    logger.info(f"[find_all_input_files] raw_path.exists() = {raw_path.exists()}")
    if raw_path.exists():
        logger.info(f"[find_all_input_files] raw_path.is_dir() = {raw_path.is_dir()}")
        if raw_path.is_file():
            return [raw_path]
        elif raw_path.is_dir():
            # Try channel-specific pattern first (non-recursive)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(set(
                list(raw_path.glob(f"*_C{channel_index}_*.tif")) +
                list(raw_path.glob(f"*_C{channel_index}_*.tiff")) +
                list(raw_path.glob(f"*_C{channel_index}_*.TIF")) +
                list(raw_path.glob(f"*_C{channel_index}_*.TIFF"))
            ))
            logger.info(f"[find_all_input_files] Found {len(files)} channel-specific files via glob (non-recursive)")

            # If no files found, try recursive search with channel pattern
            if not files:
                files = sorted(set(
                    list(raw_path.rglob(f"*_C{channel_index}_*.tif")) +
                    list(raw_path.rglob(f"*_C{channel_index}_*.tiff")) +
                    list(raw_path.rglob(f"*_C{channel_index}_*.TIF")) +
                    list(raw_path.rglob(f"*_C{channel_index}_*.TIFF"))
                ))
                logger.info(f"[find_all_input_files] Found {len(files)} channel-specific files via rglob (recursive)")

            # Fallback: if still no files, try all TIF files (legacy behavior)
            if not files:
                files = sorted(set(
                    list(raw_path.glob("*.tif")) + list(raw_path.glob("*.tiff")) +
                    list(raw_path.glob("*.TIF")) + list(raw_path.glob("*.TIFF"))
                ))
                logger.info(f"[find_all_input_files] Found {len(files)} generic TIF files via glob (fallback)")

                if not files:
                    files = sorted(set(
                        list(raw_path.rglob("*.tif")) + list(raw_path.rglob("*.tiff")) +
                        list(raw_path.rglob("*.TIF")) + list(raw_path.rglob("*.TIFF"))
                    ))
                    logger.info(f"[find_all_input_files] Found {len(files)} generic TIF files via rglob (fallback)")

            if files:
                logger.info(f"[find_all_input_files] First few files: {[f.name for f in files[:3]]}")
            return files if files else []

    logger.warning("[find_all_input_files] No input files found - raw_path doesn't exist or no files")
    return []


def resize_volume(volume: np.ndarray, factor: int) -> np.ndarray:
    """
    Downsample volume by integer factor using simple slicing with edge padding.

    This matches the v18 implementation for perfect reversibility.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z, Y, X)
    factor : int
        Downsampling factor (e.g., 2 for 2x downsampling)

    Returns
    -------
    resized : np.ndarray
        Downsampled volume

    Notes
    -----
    - Pads volume to multiples of factor using edge mode
    - Downsamples by slicing: volume[::factor, ::factor, ::factor]
    - Preserves dtype for perfect upsampling later
    """
    if factor == 1:
        return volume

    # Pad to multiples of factor
    z_target = math.ceil(volume.shape[0] / factor) * factor
    y_target = math.ceil(volume.shape[1] / factor) * factor
    x_target = math.ceil(volume.shape[2] / factor) * factor

    pad_z = z_target - volume.shape[0]
    pad_y = y_target - volume.shape[1]
    pad_x = x_target - volume.shape[2]

    if pad_z or pad_y or pad_x:
        v = np.pad(
            volume,
            ((0, pad_z), (0, pad_y), (0, pad_x)),
            mode='edge'
        )
        logger.debug(f"Padded volume to multiples of {factor}: {volume.shape} -> {v.shape}")
    else:
        v = volume

    # Downsample by slicing
    resized = v[::factor, ::factor, ::factor]

    if resized.dtype != volume.dtype:
        resized = resized.astype(volume.dtype)

    logger.info(f"Downsampled volume by {factor}x: {volume.shape} -> {resized.shape} ({resized.nbytes/1e6:.1f}MB)")
    return resized


def upsample_masks(masks: np.ndarray, target_shape: tuple, factor: int) -> np.ndarray:
    """
    Upsample segmentation masks to original volume size.

    Parameters
    ----------
    masks : np.ndarray
        Downsampled masks
    target_shape : tuple
        Target shape (Z, Y, X) of original volume
    factor : int
        Upsampling factor (must match downsample factor)

    Returns
    -------
    upsampled : np.ndarray
        Masks upsampled to target_shape

    Notes
    -----
    Uses nearest-neighbor interpolation to preserve label IDs.
    """
    if factor == 1:
        return masks

    # Use repeat to upsample
    upsampled = np.repeat(np.repeat(np.repeat(masks, factor, axis=0), factor, axis=1), factor, axis=2)

    # Crop to target shape (remove padding)
    upsampled = upsampled[:target_shape[0], :target_shape[1], :target_shape[2]]

    logger.info(f"Upsampled masks by {factor}x: {masks.shape} -> {upsampled.shape}")
    return upsampled


def compute_overlap_matrix_gpu(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    use_gpu: bool = True,
) -> tuple[dict, dict, dict]:
    """
    Compute overlap statistics between nuclei and cytoplasm masks in a single pass.

    This is O(V) instead of O(N × M × V), providing massive speedup for large volumes.
    Uses GPU acceleration when available.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    use_gpu : bool
        Whether to use GPU acceleration if available

    Returns
    -------
    overlap_counts : dict
        Dict mapping (nuc_id, cyto_id) -> overlap count
    nuc_sizes : dict
        Dict mapping nuc_id -> total voxel count
    cyto_sizes : dict
        Dict mapping cyto_id -> total voxel count
    """
    try:
        from bfs2.utils.xp import HAS_CUPY
        gpu_available = HAS_CUPY and use_gpu
    except ImportError:
        gpu_available = False

    start_time = time.time()

    if gpu_available:
        import cupy as cp
        logger.info("Computing overlap matrix on GPU...")

        # Transfer to GPU
        nuc_gpu = cp.asarray(nuclei_masks)
        cyto_gpu = cp.asarray(cyto_masks)

        # Get unique IDs
        nuc_ids = cp.unique(nuc_gpu)
        nuc_ids = nuc_ids[nuc_ids > 0]
        cyto_ids = cp.unique(cyto_gpu)
        cyto_ids = cyto_ids[cyto_ids > 0]

        # Compute sizes using bincount (much faster than per-ID comparison)
        max_nuc = int(nuc_gpu.max()) + 1
        max_cyto = int(cyto_gpu.max()) + 1

        nuc_sizes_arr = cp.bincount(nuc_gpu.ravel(), minlength=max_nuc)
        cyto_sizes_arr = cp.bincount(cyto_gpu.ravel(), minlength=max_cyto)

        # Compute overlap matrix using a combined key approach
        # For each voxel where both masks are non-zero, create a combined key
        mask = (nuc_gpu > 0) & (cyto_gpu > 0)
        nuc_at_overlap = nuc_gpu[mask]
        cyto_at_overlap = cyto_gpu[mask]

        # Create combined key: nuc_id * max_cyto + cyto_id
        combined_keys = nuc_at_overlap.astype(cp.int64) * max_cyto + cyto_at_overlap.astype(cp.int64)

        # Count occurrences of each key
        unique_keys, counts = cp.unique(combined_keys, return_counts=True)

        # Transfer results back to CPU
        unique_keys = cp.asnumpy(unique_keys)
        counts = cp.asnumpy(counts)
        nuc_sizes_arr = cp.asnumpy(nuc_sizes_arr)
        cyto_sizes_arr = cp.asnumpy(cyto_sizes_arr)
        nuc_ids = cp.asnumpy(nuc_ids)
        cyto_ids = cp.asnumpy(cyto_ids)

        # Free GPU memory
        del nuc_gpu, cyto_gpu, mask, nuc_at_overlap, cyto_at_overlap, combined_keys
        cp.get_default_memory_pool().free_all_blocks()

    else:
        logger.info("Computing overlap matrix on CPU...")

        # Get unique IDs
        nuc_ids = np.unique(nuclei_masks)
        nuc_ids = nuc_ids[nuc_ids > 0]
        cyto_ids = np.unique(cyto_masks)
        cyto_ids = cyto_ids[cyto_ids > 0]

        max_nuc = int(nuclei_masks.max()) + 1
        max_cyto = int(cyto_masks.max()) + 1

        # Compute sizes using bincount
        nuc_sizes_arr = np.bincount(nuclei_masks.ravel(), minlength=max_nuc)
        cyto_sizes_arr = np.bincount(cyto_masks.ravel(), minlength=max_cyto)

        # Compute overlap matrix
        mask = (nuclei_masks > 0) & (cyto_masks > 0)
        nuc_at_overlap = nuclei_masks[mask]
        cyto_at_overlap = cyto_masks[mask]

        combined_keys = nuc_at_overlap.astype(np.int64) * max_cyto + cyto_at_overlap.astype(np.int64)
        unique_keys, counts = np.unique(combined_keys, return_counts=True)

    # Convert to dictionaries
    overlap_counts = {}
    for key, count in zip(unique_keys, counts):
        nuc_id = int(key // max_cyto)
        cyto_id = int(key % max_cyto)
        overlap_counts[(nuc_id, cyto_id)] = int(count)

    nuc_sizes = {int(i): int(nuc_sizes_arr[i]) for i in nuc_ids}
    cyto_sizes = {int(i): int(cyto_sizes_arr[i]) for i in cyto_ids}

    elapsed = time.time() - start_time
    logger.info(f"Overlap matrix computed in {elapsed:.2f}s: {len(nuc_ids)} nuclei, {len(cyto_ids)} cells, {len(overlap_counts)} overlaps")

    return overlap_counts, nuc_sizes, cyto_sizes


def harmonize_nuclei_cell_masks_fast(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    relabel_mode: str = "cell_by_nuclei",
    boundary_mode: str = "none",
    keep_unmatched: bool = False,
    ensure_sequential: bool = True,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated mask harmonization using single-pass overlap matrix.

    This is a drop-in replacement for harmonize_nuclei_cell_masks that runs
    10-100x faster by computing overlaps in O(V) instead of O(N × M × V).

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    relabel_mode : str, optional
        How to match masks: "cell_by_nuclei" or "nuclei_by_cell"
    boundary_mode : str, optional
        Boundary handling (not yet GPU-accelerated, falls back to CPU)
    keep_unmatched : bool, optional
        If True, keep cells without nuclei overlap
    ensure_sequential : bool, optional
        If True, relabel all objects to sequential IDs after matching
    use_gpu : bool, optional
        Whether to use GPU acceleration if available

    Returns
    -------
    nuclei_masks : np.ndarray
        Harmonized nuclei masks
    cyto_masks : np.ndarray
        Harmonized cytoplasm masks
    """
    if relabel_mode == "none":
        logger.info("Mask harmonization disabled (relabel_mode=none)")
        return nuclei_masks, cyto_masks

    start_time = time.time()

    # Compute overlap matrix in single pass
    overlap_counts, nuc_sizes, cyto_sizes = compute_overlap_matrix_gpu(
        nuclei_masks, cyto_masks, use_gpu=use_gpu
    )

    if relabel_mode == "cell_by_nuclei":
        # For each nucleus, find best matching cytoplasm by IoU
        relabeled_cyto = np.zeros_like(cyto_masks)

        # Group overlaps by nucleus ID
        nuc_to_cyto = {}
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            if nuc_id not in nuc_to_cyto:
                nuc_to_cyto[nuc_id] = []
            nuc_to_cyto[nuc_id].append((cyto_id, overlap))

        matched_count = 0
        used_cyto_ids = set()

        for nuc_id, cyto_overlaps in nuc_to_cyto.items():
            best_iou = 0
            best_cyto_id = None
            nuc_size = nuc_sizes.get(nuc_id, 0)

            for cyto_id, overlap in cyto_overlaps:
                cyto_size = cyto_sizes.get(cyto_id, 0)
                union = nuc_size + cyto_size - overlap
                if union > 0:
                    iou = overlap / union
                    if iou > best_iou:
                        best_iou = iou
                        best_cyto_id = cyto_id

            if best_cyto_id is not None:
                relabeled_cyto[cyto_masks == best_cyto_id] = nuc_id
                used_cyto_ids.add(best_cyto_id)
                matched_count += 1

        # Handle unmatched cells
        if keep_unmatched:
            all_cyto_ids = set(cyto_sizes.keys())
            unmatched_cyto_ids = all_cyto_ids - used_cyto_ids
            next_id = nuclei_masks.max() + 1
            for cyto_id in sorted(unmatched_cyto_ids):
                relabeled_cyto[cyto_masks == cyto_id] = next_id
                next_id += 1
            unmatched_count = len(unmatched_cyto_ids)
        else:
            unmatched_count = len(set(cyto_sizes.keys()) - used_cyto_ids)

        elapsed = time.time() - start_time
        logger.info(f"Mask harmonization (cell_by_nuclei): matched {matched_count} pairs, "
                   f"{unmatched_count} unmatched cells {'kept' if keep_unmatched else 'removed'} [{elapsed:.2f}s]")

        cyto_masks = relabeled_cyto

    elif relabel_mode == "nuclei_by_cell":
        # Merge nuclei fragments that are in the same cell
        relabeled_nuclei = np.zeros_like(nuclei_masks)

        # Group overlaps by cell ID
        cyto_to_nuc = {}
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            if cyto_id not in cyto_to_nuc:
                cyto_to_nuc[cyto_id] = []
            cyto_to_nuc[cyto_id].append((nuc_id, overlap))

        merged_count = 0
        for cell_id, nuc_overlaps in cyto_to_nuc.items():
            nuclei_in_cell = [nuc_id for nuc_id, _ in nuc_overlaps]

            if len(nuclei_in_cell) > 0:
                cell_region = cyto_masks == cell_id
                for nuc_id in nuclei_in_cell:
                    nuc_voxels = (nuclei_masks == nuc_id) & cell_region
                    relabeled_nuclei[nuc_voxels] = cell_id

                if len(nuclei_in_cell) > 1:
                    merged_count += len(nuclei_in_cell) - 1

        elapsed = time.time() - start_time
        logger.info(f"Mask harmonization (nuclei_by_cell): merged {merged_count} nuclei fragments [{elapsed:.2f}s]")
        nuclei_masks = relabeled_nuclei

    elif relabel_mode == "nuclei_by_cell_expand":
        # Merge nuclei fragments AND expand cells to fully contain nuclei
        # Unlike "nuclei_by_cell", this preserves ALL nucleus voxels and grows cells to match
        # Each nucleus is assigned to its PRIMARY cell (max overlap), not every overlapping cell
        relabeled_nuclei = np.zeros_like(nuclei_masks)
        modified_cyto = cyto_masks.copy()

        # Step 1: Determine PRIMARY cell for each nucleus (max overlap)
        # If a nucleus overlaps multiple cells, only the cell with maximum overlap claims it
        nuc_to_primary_cell: dict[int, tuple[int, int]] = {}  # nuc_id -> (cell_id, overlap)
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            if nuc_id not in nuc_to_primary_cell:
                nuc_to_primary_cell[nuc_id] = (cyto_id, overlap)
            else:
                current_cell, current_overlap = nuc_to_primary_cell[nuc_id]
                # Use lower cell ID as tiebreaker for deterministic results
                if overlap > current_overlap or (
                    overlap == current_overlap and cyto_id < current_cell
                ):
                    nuc_to_primary_cell[nuc_id] = (cyto_id, overlap)

        # Step 2: Group nuclei by their PRIMARY cell
        primary_cell_to_nuclei: dict[int, list[int]] = {}
        for nuc_id, (cell_id, _) in nuc_to_primary_cell.items():
            if cell_id not in primary_cell_to_nuclei:
                primary_cell_to_nuclei[cell_id] = []
            primary_cell_to_nuclei[cell_id].append(nuc_id)

        # Step 3: Assign nuclei to their primary cell and expand cells
        merged_count = 0
        expanded_voxels = 0
        for cell_id, nuclei_ids in primary_cell_to_nuclei.items():
            cell_region = cyto_masks == cell_id
            for nuc_id in nuclei_ids:
                # Get ALL nucleus voxels (not clipped to cell)
                nuc_voxels = nuclei_masks == nuc_id
                relabeled_nuclei[nuc_voxels] = cell_id  # Assign to PRIMARY cell only

                # Expand cell to cover any nucleus voxels outside original cell
                outside_cell = nuc_voxels & ~cell_region
                if outside_cell.sum() > 0:
                    modified_cyto[outside_cell] = cell_id
                    expanded_voxels += int(outside_cell.sum())

            if len(nuclei_ids) > 1:
                merged_count += len(nuclei_ids) - 1

        elapsed = time.time() - start_time
        logger.info(
            f"Mask harmonization (nuclei_by_cell_expand): merged {merged_count} nuclei fragments, "
            f"expanded cells by {expanded_voxels} voxels [{elapsed:.2f}s]"
        )
        nuclei_masks = relabeled_nuclei
        cyto_masks = modified_cyto

    # Handle boundary modes - use GPU-accelerated version if available
    if boundary_mode in ("shave", "reassign"):
        logger.info(f"Applying boundary mode '{boundary_mode}' (GPU)...")
        nuclei_masks, cyto_masks = _apply_boundary_mode_gpu(
            nuclei_masks, cyto_masks, boundary_mode
        )

    return nuclei_masks, cyto_masks


def _apply_boundary_mode(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    boundary_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply boundary handling for nuclei that extend outside their matched cells.

    This is the CPU fallback for boundary handling.
    """
    modified_nuclei = nuclei_masks.copy()
    reassigned_count = 0
    removed_count = 0

    nuc_ids = np.unique(nuclei_masks)
    nuc_ids = nuc_ids[nuc_ids > 0]

    for nuc_id in nuc_ids:
        nuc_region = modified_nuclei == nuc_id
        cell_region = cyto_masks == nuc_id

        if cell_region.sum() == 0:
            outside_voxels = nuc_region
        else:
            outside_voxels = nuc_region & ~cell_region

        if outside_voxels.sum() == 0:
            continue

        if boundary_mode == "shave":
            modified_nuclei[outside_voxels] = 0
            removed_count += outside_voxels.sum()
        elif boundary_mode == "reassign":
            # Find neighboring cells and assign to the most common one
            from scipy import ndimage
            dilated = ndimage.binary_dilation(outside_voxels, iterations=1)
            neighbor_mask = dilated & ~outside_voxels & (cyto_masks > 0)

            if neighbor_mask.sum() > 0:
                neighbor_ids = cyto_masks[neighbor_mask]
                unique_neighbors, counts = np.unique(neighbor_ids, return_counts=True)
                best_neighbor = unique_neighbors[counts.argmax()]
                modified_nuclei[outside_voxels] = best_neighbor
                reassigned_count += outside_voxels.sum()
            else:
                modified_nuclei[outside_voxels] = 0
                removed_count += outside_voxels.sum()

    if reassigned_count > 0 or removed_count > 0:
        logger.info(f"Boundary handling: reassigned {reassigned_count}, removed {removed_count} voxels")

    return modified_nuclei, cyto_masks


def _apply_boundary_mode_gpu(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    boundary_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated boundary handling for nuclei extending outside their matched cells.

    This vectorized implementation processes ALL nuclei in parallel instead of
    iterating per-object, providing 10-100x speedup over the CPU version.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X), already harmonized with cyto_masks
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X), with matching IDs
    boundary_mode : str
        Either "shave" (remove outside voxels) or "reassign" (assign to neighbors)

    Returns
    -------
    modified_nuclei : np.ndarray
        Nuclei masks with boundary handling applied
    cyto_masks : np.ndarray
        Unchanged cytoplasm masks
    """
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cp_ndimage
    except ImportError:
        logger.warning("CuPy not available, falling back to CPU boundary mode")
        return _apply_boundary_mode(nuclei_masks, cyto_masks, boundary_mode)

    start_time = time.time()

    # Transfer to GPU
    nuclei_gpu = cp.asarray(nuclei_masks)
    cyto_gpu = cp.asarray(cyto_masks)

    # Find ALL outside voxels in one operation:
    # A voxel is "outside" if it has a nucleus label but either:
    # - No matching cyto label (cyto == 0 where nucleus > 0), OR
    # - Different cyto label (nucleus_id != cyto_id where both > 0)
    has_nucleus = nuclei_gpu > 0
    has_cyto = cyto_gpu > 0

    # Outside = nucleus exists AND (no cyto OR different cyto ID)
    outside_voxels = has_nucleus & ((~has_cyto) | (nuclei_gpu != cyto_gpu))

    outside_count = int(cp.sum(outside_voxels).get())
    if outside_count == 0:
        logger.info("Boundary handling (GPU): no outside voxels found")
        return nuclei_masks, cyto_masks

    # Initialize counts
    reassigned_count = 0
    removed_count = 0

    if boundary_mode == "shave":
        # Simple: just zero out all outside voxels
        nuclei_gpu[outside_voxels] = 0
        removed_count = outside_count
        reassigned_count = 0

    elif boundary_mode == "reassign":
        # Vectorized neighbor reassignment:
        # 1. Dilate outside voxels to find neighbors
        # 2. For each outside voxel, find the most common neighbor cyto ID
        # 3. Assign outside voxels to their best neighbor

        # Dilate outside region to find potential neighbors
        dilated = cp_ndimage.binary_dilation(outside_voxels, iterations=1)

        # Neighbor region = dilated but not outside, and has cyto
        neighbor_region = dilated & ~outside_voxels & has_cyto

        if cp.sum(neighbor_region).get() == 0:
            # No neighbors found, just shave
            nuclei_gpu[outside_voxels] = 0
            removed_count = outside_count
            reassigned_count = 0
        else:
            # For reassignment, we need to find the best neighbor for each CONNECTED
            # component of outside voxels. This is still somewhat complex, but we can
            # use a simpler heuristic: assign each outside voxel to the nearest cyto ID.

            # Label connected components of outside voxels
            outside_labels, num_components = cp_ndimage.label(outside_voxels)

            if num_components == 0:
                nuclei_gpu[outside_voxels] = 0
                removed_count = outside_count
                reassigned_count = 0
            else:
                # For each component, find the most common neighboring cyto ID
                # using the (component, cyto_id) pair encoding trick

                # Get coordinates and labels for outside voxels
                outside_coords = cp.nonzero(outside_voxels)
                outside_labels[outside_coords]

                # Dilate each outside voxel individually and check cyto neighbors
                # More efficient: use distance transform or iterative dilation

                # Simpler approach: for each outside voxel, sample cyto in 6-neighborhood
                z_idx, y_idx, x_idx = outside_coords
                Z, Y, X = nuclei_gpu.shape

                # Check 6-connected neighbors for cyto values
                neighbor_cyto_values = []

                for dz, dy, dx in [(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)]:
                    nz = cp.clip(z_idx + dz, 0, Z - 1)
                    ny = cp.clip(y_idx + dy, 0, Y - 1)
                    nx = cp.clip(x_idx + dx, 0, X - 1)
                    neighbor_cyto = cyto_gpu[nz, ny, nx]
                    neighbor_cyto_values.append(neighbor_cyto)

                # Stack and find most common non-zero neighbor for each voxel
                neighbor_stack = cp.stack(neighbor_cyto_values, axis=0)  # (6, N)

                # For each outside voxel, find the mode of its neighbors
                # Use bincount per voxel - but this is still per-voxel
                # Optimization: assign to ANY valid neighbor (simpler, faster)
                # Take the first non-zero neighbor found

                best_neighbor = cp.zeros(len(z_idx), dtype=nuclei_gpu.dtype)
                for i in range(6):
                    # Where we haven't assigned yet and this neighbor is valid
                    unassigned = best_neighbor == 0
                    valid_neighbor = neighbor_stack[i] > 0
                    assign_mask = unassigned & valid_neighbor
                    best_neighbor[assign_mask] = neighbor_stack[i][assign_mask]

                # Apply reassignment
                has_neighbor = best_neighbor > 0
                reassigned_count = int(cp.sum(has_neighbor).get())
                removed_count = outside_count - reassigned_count

                # Create output: start with original, then update
                nuclei_gpu[outside_voxels] = 0  # Clear all outside first

                # Assign those with neighbors
                if reassigned_count > 0:
                    reassign_z = z_idx[has_neighbor]
                    reassign_y = y_idx[has_neighbor]
                    reassign_x = x_idx[has_neighbor]
                    nuclei_gpu[reassign_z, reassign_y, reassign_x] = best_neighbor[has_neighbor]

    # Transfer back to CPU
    modified_nuclei = cp.asnumpy(nuclei_gpu)

    # Clean up GPU memory
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

    elapsed = time.time() - start_time
    logger.info(f"Boundary handling (GPU): reassigned {reassigned_count}, removed {removed_count} voxels [{elapsed:.2f}s]")

    return modified_nuclei, cyto_masks


def visualize_roi(
    volume: np.ndarray,
    roi: tuple,
    base_name: str,
    output_dir: Path,
    downsample_factor: int = 1,
    save_binary_mask: bool = False,
    anisotropy_ratio: float = 3.125,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    roi_subvolume: np.ndarray | None = None
) -> None:
    """
    Create 3-panel visualization of ROI clipping planes.

    Saves PNG image showing Z, Y, and X clipping planes with ROI boundaries
    highlighted in red rectangles. Optionally saves binary mask.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z, Y, X) - should be downsampled volume if downsampling used
    roi : tuple
        ROI coordinates (z_min, z_max, y_min, y_max, x_min, x_max) in current volume coordinates
    base_name : str
        Base name for output file
    output_dir : Path
        Output directory (roi_viz subfolder will be created here)
    downsample_factor : int, optional
        Downsample factor for coordinate display (default: 1)
    save_binary_mask : bool, optional
        Whether to save ROI binary mask as TIFF (default: False)
    anisotropy_ratio : float, optional
        Z/XY pixel size ratio for aspect ratio correction (default: 3.125)
    percentile_low : float, optional
        Low percentile for intensity display range (default: 1.0)
    percentile_high : float, optional
        High percentile for intensity display range (default: 99.0)
    roi_subvolume : np.ndarray, optional
        ROI crop subvolume for computing percentile statistics (default: None uses full volume)
        When provided, percentiles are computed on this subvolume for better contrast in ROI region.

    Notes
    -----
    Based on v18 implementation (lines 2502-2680), simplified version with anisotropy support.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        # Create roi_viz subfolder
        roi_viz_dir = output_dir / "roi_viz"
        roi_viz_dir.mkdir(exist_ok=True)

        z_min, z_max, y_min, y_max, x_min, x_max = roi

        # Clamp to valid bounds
        z_min = max(0, min(z_min, volume.shape[0] - 1))
        z_max = max(z_min + 1, min(z_max, volume.shape[0]))
        y_min = max(0, min(y_min, volume.shape[1] - 1))
        y_max = max(y_min + 1, min(y_max, volume.shape[1]))
        x_min = max(0, min(x_min, volume.shape[2] - 1))
        x_max = max(x_min + 1, min(x_max, volume.shape[2]))

        # Find mid-planes within ROI
        z_mid = (z_min + z_max) // 2
        y_mid = (y_min + y_max) // 2
        x_mid = (x_min + x_max) // 2

        # Calculate intensity percentiles for better contrast using provided values
        # Use roi_subvolume for percentile calculation if provided (better contrast for nucleus region)
        stats_volume = roi_subvolume if roi_subvolume is not None else volume
        stats_source = "ROI subvolume" if roi_subvolume is not None else "full volume"

        volume_p_low = float(np.percentile(stats_volume, percentile_low))
        volume_p_high = float(np.percentile(stats_volume, percentile_high))

        # Ensure reasonable range
        if volume_p_high <= volume_p_low:
            volume_p_low = float(stats_volume.min())
            volume_p_high = float(stats_volume.max())

        logger.info(
            f"ROI viz intensity range: [{volume.min()}, {volume.max()}], "
            f"display range (from {stats_source}): percentile=[{percentile_low}, {percentile_high}] -> "
            f"pixel_values=[{volume_p_low:.1f}, {volume_p_high:.1f}]"
        )

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Add title with original coordinates if downsampled
        if downsample_factor > 1:
            fig.suptitle(f'ROI Visualization: {base_name} (downsampled {downsample_factor}x)', fontsize=16)
        else:
            fig.suptitle(f'ROI Visualization: {base_name}', fontsize=16)

        # Z-plane (XY view) - with percentile stretch
        axes[0].imshow(volume[z_mid, :, :], cmap='gray', vmin=volume_p_low, vmax=volume_p_high, aspect='auto')
        axes[0].add_patch(Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            fill=False, edgecolor='red', linewidth=2
        ))
        axes[0].set_title(f'Z-plane (z={z_mid * downsample_factor})')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')

        # Y-plane (XZ view) - with percentile stretch and anisotropy correction
        axes[1].imshow(volume[:, y_mid, :], cmap='gray', vmin=volume_p_low, vmax=volume_p_high, aspect=anisotropy_ratio)
        axes[1].add_patch(Rectangle(
            (x_min, z_min), x_max - x_min, z_max - z_min,
            fill=False, edgecolor='red', linewidth=2
        ))
        axes[1].set_title(f'Y-plane (y={y_mid * downsample_factor})')
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Z')

        # X-plane (YZ view) - with percentile stretch and anisotropy correction
        axes[2].imshow(volume[:, :, x_mid], cmap='gray', vmin=volume_p_low, vmax=volume_p_high, aspect=anisotropy_ratio)
        axes[2].add_patch(Rectangle(
            (y_min, z_min), y_max - y_min, z_max - z_min,
            fill=False, edgecolor='red', linewidth=2
        ))
        axes[2].set_title(f'X-plane (x={x_mid * downsample_factor})')
        axes[2].set_xlabel('Y')
        axes[2].set_ylabel('Z')

        # Adjust layout and save
        fig.tight_layout()
        output_path = roi_viz_dir / f"{base_name}_roi_visualization.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        # Verify file was created
        if output_path.exists():
            file_size = output_path.stat().st_size
            if file_size > 1000:  # At least 1KB
                logger.info(f"ROI visualization saved: {output_path} ({file_size} bytes)")
            else:
                logger.warning(f"ROI visualization file too small: {output_path} ({file_size} bytes)")
        else:
            logger.error(f"ROI visualization file not created: {output_path}")

        # Save binary mask if requested
        if save_binary_mask:
            try:
                import tifffile
                binary_mask = np.zeros(volume.shape, dtype=np.uint8)
                binary_mask[z_min:z_max, y_min:y_max, x_min:x_max] = 255
                mask_path = roi_viz_dir / f"{base_name}_roi_binary_mask.tif"
                tifffile.imwrite(str(mask_path), binary_mask, compression='zlib', metadata={'axes': 'ZYX'})
                logger.info(f"ROI binary mask saved: {mask_path}")
            except Exception as mask_e:
                logger.warning(f"Failed to save ROI binary mask: {mask_e}")

    except Exception as e:
        logger.warning(f"ROI visualization failed: {e}")
        import traceback
        logger.debug(traceback.format_exc())


def run_segmentation(
    raw_path: str,
    project_root: str,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    scene_idx: int | None = None,
    nuclei_input_override: str | Path | None = None,
    cyto_input_override: str | Path | None = None,
    debug_mode: bool = False,
    nuclei_cp_model: Any | None = None,
    cyto_cp_model: Any | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str, str | None]:
    """
    Execute segmentation with smart input selection.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or directory
    project_root : str
        Project root directory
    params : Dict[str, str]
        Segmentation parameters from CSV
    nuclei_channel : int, optional
        Nuclei channel index (default: 0)
    cyto_channel : int, optional
        Cytoplasm channel index (default: 1)
    scene_idx : int, optional
        Scene index to process (if None, uses first scene)
    nuclei_input_override : str or Path, optional
        Explicit path to nuclei input volume. When provided, bypasses auto-selection.
    cyto_input_override : str or Path, optional
        Explicit path to cytoplasm input volume. When provided, bypasses auto-selection.
    nuclei_cp_model : CellposeModel, optional
        Pre-loaded nuclei Cellpose model. If provided, skips model loading.
        Use for batch processing to avoid reloading model for each file.
    cyto_cp_model : CellposeModel, optional
        Pre-loaded cytoplasm Cellpose model. If provided, skips model loading.
        Use for batch processing to avoid reloading model for each file.

    Returns
    -------
    nuclei_masks : np.ndarray or None
        Segmented nuclei (Z, Y, X), or None if seg_run_nuclei=False
    cyto_masks : np.ndarray or None
        Segmented cytoplasm (Z, Y, X), or None if seg_run_cyto=False
    nuclei_stem : str
        Filename stem for nuclei output (e.g., "image_S0_C1_T0001")
    cyto_stem : str or None
        Filename stem for cytoplasm output (e.g., "image_S0_C0_T0001"), or None if cyto not run

    Raises
    ------
    FileNotFoundError
        If input path doesn't exist
    ValueError
        If parameters are invalid
    """
    project_root = Path(project_root)

    # Parse parameters
    use_denoised = params.get("seg_use_denoised", "True").lower() == "true"
    use_raw = params.get("seg_use_raw", "False").lower() == "true"
    custom_path = params.get("seg_custom_input_path", "").strip()  # Legacy, kept for backwards compatibility
    nuclei_model = params.get("seg_model_nuc", "")
    cyto_model = params.get("seg_model_cyto", "")
    run_nuclei = params.get("seg_run_nuclei", "True").lower() == "true"
    run_cyto = params.get("seg_run_cyto", "True").lower() == "true"
    seg_method = params.get("seg_method", "2d_stitched")
    downsample = int(params.get("seg_downsample", "2"))

    # ROI parameters
    roi_enable = params.get("seg_roi_enable", "True").lower() == "true"
    roi_method = params.get("seg_roi_threshold_method", "percentile")
    roi_percentile = float(params.get("seg_roi_percentile_value", "95.0"))
    roi_padding_str = params.get("seg_roi_padding", "5,20,20")
    roi_padding = tuple(int(x.strip()) for x in roi_padding_str.split(","))
    roi_min_component_size = int(params.get("seg_roi_min_component_size", "5000"))

    # Filtering parameters
    enable_filtering = params.get("seg_obj_filtering", "True").lower() == "true"
    min_z_slices = int(params.get("seg_min_z_slices", "4"))
    min_volume = int(params.get("seg_min_object_volume", "5000"))

    # Cellpose parameters - Nuclei-specific
    nuclei_flow_threshold = float(params.get("seg_nuclei_flow_threshold", "0.4"))
    nuclei_cellprob_threshold = float(params.get("seg_nuclei_cellprob_threshold", "0.0"))
    nuclei_flow3D_smooth = float(params.get("seg_nuclei_flow3d_smooth", "2.0"))
    nuclei_min_size = int(params.get("seg_nuclei_min_size", "1000"))

    # Cellpose parameters - Cell/Cyto-specific
    cell_flow_threshold = float(params.get("seg_cell_flow_threshold", "0.4"))
    cell_cellprob_threshold = float(params.get("seg_cell_cellprob_threshold", "0.0"))
    cell_flow3D_smooth = float(params.get("seg_cell_flow3d_smooth", "2.0"))
    cell_min_size = int(params.get("seg_cell_min_size", "2000"))

    # Cellpose advanced parameters - Nuclei-specific (normalize and niter)
    nuclei_normalize = params.get("seg_nuclei_normalize", "True").lower() == "true"
    nuclei_niter = int(params.get("seg_nuclei_niter", "0"))

    # Cellpose advanced parameters - Cell/Cyto-specific (normalize and niter)
    cell_normalize = params.get("seg_cell_normalize", "True").lower() == "true"
    cell_niter = int(params.get("seg_cell_niter", "0"))

    # Shared Cellpose parameters
    batch_size = int(params.get("seg_batch_size", "32"))
    anisotropy = float(params.get("anisotropy_ratio", "3.125"))

    # Preprocessing parameters - 3D Flows
    flow_preprocess_enable = params.get("seg_flow_enable_percentile_stretch", "True").lower() == "true"
    flow_stretch_method = params.get("seg_flow_stretch_method", "percentile")
    flow_percentile_low = float(params.get("seg_flow_percentile_low", "1.0"))
    flow_percentile_high = float(params.get("seg_flow_percentile_high", "90.0"))
    flow_norm3d = params.get("seg_flow_norm3d", "True").lower() == "true"
    flow_invert = params.get("seg_flow_invert", "False").lower() == "true"
    flow_smooth_radius = float(params.get("seg_flow_smooth_radius", "0"))
    flow_sharpen_radius = float(params.get("seg_flow_sharpen_radius", "0"))
    flow_noise_floor_enable = params.get("seg_flow_noise_floor_enable", "False").lower() == "true"
    flow_noise_floor_scale = float(params.get("seg_flow_noise_floor_scale", "2.0"))
    flow_noise_floor_min = float(params.get("seg_flow_noise_floor_min", "0"))

    # Preprocessing parameters - 2D Stitched
    stitch_preprocess_enable = params.get("seg_stitch_enable_percentile_stretch", "True").lower() == "true"
    stitch_stretch_method = params.get("seg_stitch_stretch_method", "percentile")
    stitch_percentile_low = float(params.get("seg_stitch_percentile_low", "1.0"))
    stitch_percentile_high = float(params.get("seg_stitch_percentile_high", "90.0"))
    stitch_norm3d = params.get("seg_stitch_norm3d", "True").lower() == "true"
    stitch_invert = params.get("seg_stitch_invert", "False").lower() == "true"
    stitch_smooth_radius = float(params.get("seg_stitch_smooth_radius", "0"))
    stitch_sharpen_radius = float(params.get("seg_stitch_sharpen_radius", "0"))
    stitch_noise_floor_enable = params.get("seg_stitch_noise_floor_enable", "False").lower() == "true"
    stitch_noise_floor_scale = float(params.get("seg_stitch_noise_floor_scale", "2.0"))
    stitch_noise_floor_min = float(params.get("seg_stitch_noise_floor_min", "0"))

    # Debug output parameters
    save_preprocess_crops = params.get("seg_save_preprocess_crops", "False").lower() == "true"
    save_preprocess_seg_crops = params.get("seg_save_preprocess_seg_crops", "False").lower() == "true"

    # Mask harmonization parameters
    relabel_mode = params.get("seg_relabel_mode", "cell_by_nuclei")
    boundary_mode = params.get("seg_boundary_mode", "none")
    keep_unmatched = params.get("seg_keep_unmatched", "False").lower() == "true"
    ensure_sequential = params.get("seg_ensure_sequential", "True").lower() == "true"
    filter_cyto_by_nuclei_enabled = params.get("seg_filter_cyto_by_nuclei", "True").lower() == "true"

    log_step("Starting segmentation pipeline", debug_mode)
    logger.info(f"Starting segmentation: nuclei={run_nuclei}, cyto={run_cyto}, filtering={enable_filtering}")
    if run_nuclei:
        logger.info(f"Nuclei Cellpose parameters: flow_threshold={nuclei_flow_threshold}, cellprob_threshold={nuclei_cellprob_threshold}, "
                   f"flow3D_smooth={nuclei_flow3D_smooth}, min_size={nuclei_min_size}, batch_size={batch_size}, anisotropy={anisotropy}, "
                   f"normalize={nuclei_normalize}, niter={nuclei_niter}")
    if run_cyto:
        logger.info(f"Cell Cellpose parameters: flow_threshold={cell_flow_threshold}, cellprob_threshold={cell_cellprob_threshold}, "
                   f"flow3D_smooth={cell_flow3D_smooth}, min_size={cell_min_size}, batch_size={batch_size}, anisotropy={anisotropy}, "
                   f"normalize={cell_normalize}, niter={cell_niter}")

    log_step(f"Configuration: method={seg_method}, downsample={downsample}, roi_enable={roi_enable}, filtering={enable_filtering}", debug_mode)

    # Normalize override paths if supplied
    nuclei_override_path = Path(nuclei_input_override) if nuclei_input_override else None
    cyto_override_path = Path(cyto_input_override) if cyto_input_override else None

    if nuclei_override_path and not nuclei_override_path.exists():
        raise FileNotFoundError(f"Nuclei override path does not exist: {nuclei_override_path}")
    if cyto_override_path and not cyto_override_path.exists():
        raise FileNotFoundError(f"Cytoplasm override path does not exist: {cyto_override_path}")

    if nuclei_override_path and nuclei_override_path.is_dir():
        raise ValueError(f"Nuclei override must be a file, got directory: {nuclei_override_path}")
    if cyto_override_path and cyto_override_path.is_dir():
        raise ValueError(f"Cytoplasm override must be a file, got directory: {cyto_override_path}")

    # 1. Load nuclei channel
    log_step("Loading nuclei channel", debug_mode)
    if nuclei_override_path:
        nuclei_input_path = nuclei_override_path
        logger.info(f"Loading nuclei channel from override: {nuclei_input_path}")
    else:
        nuclei_input_path = select_segmentation_input_path(
            raw_path=raw_path,
            project_root=project_root,
            use_denoised=use_denoised,
            use_raw=use_raw,
            custom_input_path=custom_path,
            channel_index=nuclei_channel,
        )
        logger.info(f"Loading nuclei channel from: {nuclei_input_path}")

    try:
        t_start = time.time()
        # Try BioImage first
        try:
            bio_nuclei = BioImage(str(nuclei_input_path))
            nuclei_vol = bio_nuclei.data
        except Exception as bio_error:
            # Fallback to tifffile for plain TIFF files
            logger.info(f"BioImage failed, trying tifffile: {bio_error}")
            import tifffile
            nuclei_vol = tifffile.imread(str(nuclei_input_path))

        # Squeeze out singleton dimensions (T, C) to get 3D (Z, Y, X)
        nuclei_vol = np.squeeze(nuclei_vol)

        if nuclei_vol.ndim != 3:
            raise ValueError(
                f"Expected 3D volume after squeeze, got shape {nuclei_vol.shape} "
                f"(ndim={nuclei_vol.ndim})"
            )

        logger.info(f"Loaded nuclei volume: {nuclei_vol.shape} (Z, Y, X)")
        log_array_operation(
            "Loaded nuclei volume",
            nuclei_vol.shape, str(nuclei_vol.dtype),
            time.time() - t_start, debug_mode
        )
    except Exception as e:
        logger.error(f"Failed to load nuclei volume: {e}")
        raise

    # 2. Load cytoplasm channel (if needed)
    cyto_vol = None
    cyto_input_path = None  # Initialize to None; will be set if run_cyto is True
    if run_cyto:
        log_step("Loading cytoplasm channel", debug_mode)
        if cyto_override_path:
            cyto_input_path = cyto_override_path
            logger.info(f"Loading cytoplasm channel from override: {cyto_input_path}")
        else:
            cyto_input_path = select_segmentation_input_path(
                raw_path=raw_path,
                project_root=project_root,
                use_denoised=use_denoised,
                use_raw=use_raw,
                custom_input_path=custom_path,
                channel_index=cyto_channel,
            )
            logger.info(f"Loading cytoplasm channel from: {cyto_input_path}")

        try:
            t_start = time.time()
            # Try BioImage first
            try:
                bio_cyto = BioImage(str(cyto_input_path))
                cyto_vol = bio_cyto.data
            except Exception as bio_error:
                # Fallback to tifffile for plain TIFF files
                logger.info(f"BioImage failed, trying tifffile: {bio_error}")
                import tifffile
                cyto_vol = tifffile.imread(str(cyto_input_path))

            # Squeeze out singleton dimensions
            cyto_vol = np.squeeze(cyto_vol)

            if cyto_vol.ndim != 3:
                raise ValueError(
                    f"Expected 3D volume after squeeze, got shape {cyto_vol.shape} "
                    f"(ndim={cyto_vol.ndim})"
                )

            logger.info(f"Loaded cytoplasm volume: {cyto_vol.shape} (Z, Y, X)")
            log_array_operation(
                "Loaded cytoplasm volume",
                cyto_vol.shape, str(cyto_vol.dtype),
                time.time() - t_start, debug_mode
            )
        except Exception as e:
            logger.error(f"Failed to load cytoplasm volume: {e}")
            raise

    # 4. Load Cellpose models
    if run_nuclei and not nuclei_model:
        raise ValueError("nuclei_model path required for nuclei segmentation")
    if run_cyto and not cyto_model:
        raise ValueError("cyto_model path required for cytoplasm segmentation")

    # Import cellpose here to avoid issues if not installed
    try:
        from cellpose import models
    except ImportError as e:
        raise ImportError("Cellpose not installed. Please install cellpose>=4.0") from e

    # Enable verbose Cellpose logging (only once, not for each file in batch)
    from bfs2.segmentation.cellpose_wrapper import enable_cellpose_verbose_logging
    if nuclei_cp_model is None and cyto_cp_model is None:
        enable_cellpose_verbose_logging()

    # Load models (skip if already provided - for batch processing efficiency)
    gpu = params.get("seg_use_gpu", "True").lower() == "true"

    if run_nuclei and nuclei_cp_model is None:
        log_step("Loading Cellpose models", debug_mode)
        logger.info(f"Loading nuclei model: {nuclei_model}")
        logger.info(f"Using GPU: {gpu}")
        with PerformanceTimer(f"Loading nuclei model ({nuclei_model})", debug_mode):
            if Path(nuclei_model).exists():
                # Custom model file
                nuclei_cp_model = models.CellposeModel(
                    gpu=gpu,
                    pretrained_model=nuclei_model,
                )
            else:
                # Built-in model name
                nuclei_cp_model = models.CellposeModel(
                    gpu=gpu,
                    model_type=nuclei_model,
                )
    elif run_nuclei:
        logger.info("Using pre-loaded nuclei model (batch mode)")

    if run_cyto and cyto_cp_model is None:
        logger.info(f"Loading cytoplasm model: {cyto_model}")
        with PerformanceTimer(f"Loading cytoplasm model ({cyto_model})", debug_mode):
            if Path(cyto_model).exists():
                cyto_cp_model = models.CellposeModel(
                    gpu=gpu,
                    pretrained_model=cyto_model,
                )
            else:
                cyto_cp_model = models.CellposeModel(
                    gpu=gpu,
                    model_type=cyto_model,
                )
    elif run_cyto:
        logger.info("Using pre-loaded cytoplasm model (batch mode)")

    nuclei_masks = None
    cyto_masks = None

    # 4.5. Downsample volumes (optional)
    original_nuclei_vol = nuclei_vol  # Keep original for later
    original_cyto_vol = cyto_vol

    if downsample > 1:
        log_step(f"Downsampling volumes by {downsample}x", debug_mode)
        logger.info(f"Downsampling volumes by factor {downsample}x...")
        t_start = time.time()
        nuclei_vol = resize_volume(nuclei_vol, downsample)

        if cyto_vol is not None:
            cyto_vol = resize_volume(cyto_vol, downsample)

        log_array_operation(
            f"Downsampled volume by {downsample}x",
            nuclei_vol.shape, str(nuclei_vol.dtype),
            time.time() - t_start, debug_mode
        )
    else:
        logger.info("No downsampling (factor=1)")

    # 5. ROI detection (optional, on downsampled volume)
    roi = None
    precomputed_noise_floor = None  # Will be computed from background outside ROI if enabled

    if roi_enable:
        log_step(f"ROI detection using method={roi_method}", debug_mode)
        try:
            t_start = time.time()
            roi_vol = extract_roi_source_volume(
                nuclei_vol,
                roi_source=params.get("seg_roi_source", "channel"),
                roi_source_channel_index=int(params.get("seg_roi_source_channel_index", "1")),
            )
            logger.info(f"ROI detection with padding (z,y,x)={roi_padding}")
            roi = detect_roi_smart(
                roi_vol,
                method=roi_method,
                roi_percentile_value=roi_percentile,
                padding=roi_padding,
                roi_min_component_size=roi_min_component_size,
            )
            if roi is not None:
                z_min, z_max, y_min, y_max, x_min, x_max = roi
                roi_volume_percent = ((z_max - z_min) * (y_max - y_min) * (x_max - x_min)) / nuclei_vol.size * 100
                logger.info(f"ROI detected: {roi} ({roi_volume_percent:.1f}% of volume)")
                log_step(f"ROI detected: {roi} ({roi_volume_percent:.1f}% of volume) in {time.time() - t_start:.2f}s", debug_mode)

                # Save ROI visualization
                roi_viz_every_n = int(params.get("seg_roi_viz_every_n", "1"))
                if roi_viz_every_n > 0:
                    try:
                        # Derive base_name from the input, including scene, channel, and timepoint
                        from pathlib import Path as P

                        # Derive scene folder name from raw_path for scene-specific output
                        raw_path_obj = P(raw_path)
                        scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                        # Output to scene-specific folder: project_root/scene_folder/
                        output_dir = Path(project_root) / scene_folder_name

                        # First, try to get base_name from nuclei input file
                        if nuclei_override_path:
                            raw_stem = nuclei_override_path.stem
                            # Extract channel and timepoint suffixes if present
                            channel_match = re.search(r'(_C\d+)', raw_stem)
                            channel_suffix = channel_match.group(1) if channel_match else ""
                            tp_match = re.search(r'(_T\d+)$', raw_stem)
                            timepoint_suffix = tp_match.group(1) if tp_match else ""
                            # Strip channel and timepoint to get base
                            base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
                        else:
                            base_name = P(raw_path).stem
                            channel_suffix = ""
                            timepoint_suffix = ""

                        # Check if raw_path (input folder) has scene suffix - if so, ensure base_name includes it
                        scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
                        if scene_match:
                            scene_suffix = scene_match.group(0)  # e.g., "_S1"
                            if not re.search(r'_[Ss]\d+', base_name):
                                # base_name doesn't have scene suffix, add it
                                base_name = base_name + scene_suffix

                        # Add channel and timepoint back
                        base_name = base_name + channel_suffix + timepoint_suffix
                        output_dir.mkdir(parents=True, exist_ok=True)

                        # Get parameters for ROI visualization
                        save_binary = params.get("seg_save_roi_binary_mask", "True").lower() == "true"
                        anisotropy = float(params.get("anisotropy_ratio", "3.125"))

                        # Get percentile parameters based on segmentation method for consistent visualization
                        # Use the same percentile range as the preprocessing step
                        if seg_method == "2d_stitched":
                            viz_percentile_low = float(params.get("seg_stitch_percentile_low", "1.0"))
                            viz_percentile_high = float(params.get("seg_stitch_percentile_high", "90.0"))
                        else:  # 3d_flows or both
                            viz_percentile_low = float(params.get("seg_flow_percentile_low", "1.0"))
                            viz_percentile_high = float(params.get("seg_flow_percentile_high", "90.0"))

                        # Extract ROI subvolume for better percentile statistics in visualization
                        roi_subvol = nuclei_vol[z_min:z_max, y_min:y_max, x_min:x_max]

                        logger.info("Generating ROI visualization...")
                        visualize_roi(
                            volume=nuclei_vol,
                            roi=roi,
                            base_name=base_name,
                            output_dir=output_dir,
                            downsample_factor=downsample,
                            save_binary_mask=save_binary,
                            anisotropy_ratio=anisotropy,
                            percentile_low=viz_percentile_low,
                            percentile_high=viz_percentile_high,
                            roi_subvolume=roi_subvol
                        )
                    except Exception as e:
                        logger.warning(f"ROI visualization failed: {e}")

                # Compute noise floor from background OUTSIDE the ROI (before cropping)
                # This gives accurate background statistics from true background regions
                precomputed_noise_floor = None
                noise_floor_enabled = (
                    (seg_method == "2d_stitched" and stitch_noise_floor_enable) or
                    (seg_method != "2d_stitched" and flow_noise_floor_enable)
                )
                if noise_floor_enabled:
                    noise_scale = stitch_noise_floor_scale if seg_method == "2d_stitched" else flow_noise_floor_scale
                    roi_bounds = (z_min, z_max, y_min, y_max, x_min, x_max)
                    precomputed_noise_floor, bg_median, bg_mad = compute_background_noise_floor(
                        nuclei_vol, noise_scale, roi_bounds=roi_bounds
                    )
                    logger.info(
                        f"Background noise floor (from regions OUTSIDE ROI): "
                        f"bg_median={bg_median:.1f}, MAD={bg_mad:.1f}, "
                        f"noise_floor={precomputed_noise_floor:.1f} ({noise_scale}x median)"
                    )

                # Compute percentile VALUES from ROI subvolume for use in preprocessing
                # This ensures the stretch uses nucleus-appropriate intensity range, not background-dominated
                roi_subvol = nuclei_vol[z_min:z_max, y_min:y_max, x_min:x_max]
                if seg_method == "2d_stitched":
                    p_low, p_high = stitch_percentile_low, stitch_percentile_high
                else:
                    p_low, p_high = flow_percentile_low, flow_percentile_high
                roi_pix_low = float(np.percentile(roi_subvol, p_low))
                roi_pix_high = float(np.percentile(roi_subvol, p_high))
                logger.info(
                    f"ROI percentile values for preprocessing: percentile=[{p_low}, {p_high}] -> "
                    f"pixel_values=[{roi_pix_low:.1f}, {roi_pix_high:.1f}]"
                )

                # Apply preprocessing to FULL volume BEFORE cropping using ROI-derived percentile values
                # This prevents edge artifacts at ROI crop boundaries (FFT/GPU artifacts stay at full volume edges)
                if run_nuclei:
                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to FULL nuclei volume (before ROI crop)...")
                            nuclei_vol = preprocess_stitched_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                percentile_values=(roi_pix_low, roi_pix_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                            )
                    else:  # 3d_flows or both
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to FULL nuclei volume (before ROI crop)...")
                            nuclei_vol = preprocess_flow_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                percentile_values=(roi_pix_low, roi_pix_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                            )

                if run_cyto and cyto_vol is not None:
                    # Compute cyto ROI percentiles separately (cyto channel may have different intensities)
                    cyto_roi_subvol = cyto_vol[z_min:z_max, y_min:y_max, x_min:x_max]
                    cyto_roi_pix_low = float(np.percentile(cyto_roi_subvol, p_low))
                    cyto_roi_pix_high = float(np.percentile(cyto_roi_subvol, p_high))
                    logger.info(
                        f"Cyto ROI percentile values: [{cyto_roi_pix_low:.1f}, {cyto_roi_pix_high:.1f}]"
                    )

                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to FULL cytoplasm volume (before ROI crop)...")
                            cyto_vol = preprocess_stitched_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                percentile_values=(cyto_roi_pix_low, cyto_roi_pix_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                            )
                    else:  # 3d_flows or both
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to FULL cytoplasm volume (before ROI crop)...")
                            cyto_vol = preprocess_flow_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                percentile_values=(cyto_roi_pix_low, cyto_roi_pix_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                            )

                # Crop preprocessed volumes to ROI for faster segmentation
                # Edge artifacts from preprocessing are at full volume boundaries, not here
                logger.info(f"Cropping preprocessed volumes to ROI: Z[{z_min}:{z_max}], Y[{y_min}:{y_max}], X[{x_min}:{x_max}]")
                nuclei_vol = nuclei_vol[z_min:z_max, y_min:y_max, x_min:x_max].copy()
                logger.info(f"Nuclei volume cropped: {original_nuclei_vol.shape} -> {nuclei_vol.shape}")

                if cyto_vol is not None:
                    cyto_vol = cyto_vol[z_min:z_max, y_min:y_max, x_min:x_max].copy()
                    logger.info(f"Cytoplasm volume cropped: {original_cyto_vol.shape} -> {cyto_vol.shape}")
            else:
                logger.warning("ROI detection returned None; using full volume")
                precomputed_noise_floor = None
        except Exception as e:
            logger.warning(f"ROI detection failed: {e}; proceeding without ROI")
            precomputed_noise_floor = None

    # 6. Nuclei segmentation
    if run_nuclei:
        log_step(f"Running nuclei segmentation (method={seg_method})", debug_mode)
        logger.info("Running nuclei segmentation...")

        # Apply preprocessing only if ROI was NOT used (preprocessing was already applied before ROI crop)
        # This handles the case when roi_enable=False or ROI detection returned None
        if not roi_enable or roi is None:
            if seg_method == "2d_stitched":
                if stitch_preprocess_enable:
                    logger.info("Applying 2D stitched preprocessing to nuclei volume (no ROI)...")
                    nuclei_vol = preprocess_stitched_volume(
                        nuclei_vol,
                        enable=True,
                        stretch_method=stitch_stretch_method,
                        norm3D=stitch_norm3d,
                        percentile=(stitch_percentile_low, stitch_percentile_high),
                        invert=stitch_invert,
                        smooth_radius=stitch_smooth_radius,
                        sharpen_radius=stitch_sharpen_radius,
                        noise_floor_enable=stitch_noise_floor_enable,
                        noise_floor_scale=stitch_noise_floor_scale,
                        noise_floor_min=stitch_noise_floor_min,
                        precomputed_noise_floor=None,
                    )
            else:  # 3d_flows or both
                if flow_preprocess_enable:
                    logger.info("Applying 3D flows preprocessing to nuclei volume (no ROI)...")
                    nuclei_vol = preprocess_flow_volume(
                        nuclei_vol,
                        enable=True,
                        stretch_method=flow_stretch_method,
                        norm3D=flow_norm3d,
                        percentile=(flow_percentile_low, flow_percentile_high),
                        invert=flow_invert,
                        smooth_radius=flow_smooth_radius,
                        sharpen_radius=flow_sharpen_radius,
                        noise_floor_enable=flow_noise_floor_enable,
                        noise_floor_scale=flow_noise_floor_scale,
                        noise_floor_min=flow_noise_floor_min,
                        precomputed_noise_floor=None,
                    )

        # Save preprocessed nuclei crop for debugging if enabled
        if save_preprocess_crops:
            # Derive scene folder name from raw_path for scene-specific output
            raw_path_obj = Path(raw_path)
            scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
            # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
            output_dir = Path(project_root) / scene_folder_name

            # Derive base_name from nuclei input file, including scene, channel, and timepoint
            if nuclei_override_path:
                raw_stem = nuclei_override_path.stem
                # Extract channel and timepoint suffixes if present
                channel_match = re.search(r'(_C\d+)', raw_stem)
                channel_suffix = channel_match.group(1) if channel_match else ""
                tp_match = re.search(r'(_T\d+)$', raw_stem)
                timepoint_suffix = tp_match.group(1) if tp_match else ""
                # Strip channel and timepoint to get base
                base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
            else:
                base_name = Path(raw_path).stem
                channel_suffix = ""
                timepoint_suffix = ""
            # Add scene suffix if raw_path is a scene folder (insert before channel)
            scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
            if scene_match and not re.search(r'_[Ss]\d+', base_name):
                base_name = base_name + scene_match.group(0)
            # Add channel and timepoint back
            base_name = base_name + channel_suffix + timepoint_suffix
            method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
            save_preprocess_crop(nuclei_vol, output_dir, base_name, f"_nuclei{method_suffix}")

        try:
            with PerformanceTimer(f"Nuclei segmentation ({seg_method})", debug_mode):
                if seg_method == "2d_stitched":
                    nuclei_masks, _, _ = eval_2d_stitched(
                        model=nuclei_cp_model,
                        volume=nuclei_vol,
                        stitch_threshold=0.5,  # Default for 2D stitching
                        flow_threshold=nuclei_flow_threshold,
                        cellprob_threshold=nuclei_cellprob_threshold,
                        batch_size=batch_size,
                        anisotropy=anisotropy,
                        min_size=nuclei_min_size,
                        channel_axis=None,  # Single-channel 3D (Z, Y, X)
                        normalize=nuclei_normalize,
                        niter=nuclei_niter,
                    )
                else:  # 3d_flows or both
                    nuclei_masks, _, _ = eval_3d_flows(
                        model=nuclei_cp_model,
                        volume=nuclei_vol,
                        flow_threshold=nuclei_flow_threshold,
                        cellprob_threshold=nuclei_cellprob_threshold,
                        batch_size=batch_size,
                        flow3D_smooth=nuclei_flow3D_smooth,
                        anisotropy=anisotropy,
                        min_size=nuclei_min_size,
                        channel_axis=None,  # Single-channel 3D (Z, Y, X)
                        normalize=nuclei_normalize,
                        niter=nuclei_niter,
                    )

            # Apply filtering (if enabled)
            filtered_count = nuclei_masks.max()
            if enable_filtering:
                log_step(f"Filtering nuclei objects (min_z_slices={min_z_slices}, min_volume={min_volume})", debug_mode)
                logger.info(f"Filtering nuclei objects (min_z_slices={min_z_slices}, min_volume={min_volume})...")
                t_start = time.time()
                unfiltered_count = nuclei_masks.max()
                nuclei_masks = filter_single_slice_objects(
                    nuclei_masks,
                    min_z_slices=min_z_slices,
                    min_volume=min_volume,
                )
                filtered_count = nuclei_masks.max()
                logger.info(f"Nuclei filtering: {unfiltered_count} -> {filtered_count} objects (removed {unfiltered_count - filtered_count})")
                log_step(f"Filtered {unfiltered_count - filtered_count} objects in {time.time() - t_start:.2f}s", debug_mode)
            else:
                logger.info(f"Object filtering disabled - skipping nuclei filtering (objects={filtered_count})")

            # Save preprocessed segmentation crops for debugging if enabled (before un-cropping/upsampling)
            if save_preprocess_seg_crops:
                # Derive scene folder name from raw_path for scene-specific output
                raw_path_obj = Path(raw_path)
                scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                output_dir = Path(project_root) / scene_folder_name

                # Derive base_name from nuclei input file, including scene, channel, and timepoint
                if nuclei_override_path:
                    raw_stem = nuclei_override_path.stem
                    # Extract channel and timepoint suffixes if present
                    channel_match = re.search(r'(_C\d+)', raw_stem)
                    channel_suffix = channel_match.group(1) if channel_match else ""
                    tp_match = re.search(r'(_T\d+)$', raw_stem)
                    timepoint_suffix = tp_match.group(1) if tp_match else ""
                    # Strip channel and timepoint to get base
                    base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
                else:
                    base_name = Path(raw_path).stem
                    channel_suffix = ""
                    timepoint_suffix = ""
                # Add scene suffix if raw_path is a scene folder (insert before channel)
                scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
                if scene_match and not re.search(r'_[Ss]\d+', base_name):
                    base_name = base_name + scene_match.group(0)
                # Add channel and timepoint back
                base_name = base_name + channel_suffix + timepoint_suffix
                method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                save_preprocess_crop(nuclei_masks.astype(np.uint16), output_dir, base_name, f"_nuclei{method_suffix}_masks")

            # Un-crop masks back to (downsampled) volume size if ROI was used
            if roi is not None:
                logger.info("Un-cropping masks to downsampled volume size...")
                z_min, z_max, y_min, y_max, x_min, x_max = roi
                # Note: ROI is in downsampled coordinates
                if downsample > 1:
                    ds_shape = (math.ceil(original_nuclei_vol.shape[0] / downsample),
                               math.ceil(original_nuclei_vol.shape[1] / downsample),
                               math.ceil(original_nuclei_vol.shape[2] / downsample))
                else:
                    ds_shape = original_nuclei_vol.shape

                full_masks = np.zeros(ds_shape, dtype=nuclei_masks.dtype)
                full_masks[z_min:z_max, y_min:y_max, x_min:x_max] = nuclei_masks
                nuclei_masks = full_masks
                logger.info(f"Masks restored to downsampled volume shape: {nuclei_masks.shape}")

            # Upsample masks to original size if downsampled
            if downsample > 1:
                logger.info(f"Upsampling masks by {downsample}x to original size...")
                nuclei_masks = upsample_masks(nuclei_masks, original_nuclei_vol.shape, downsample)

            logger.info(f"[OK] Nuclei segmentation complete: {filtered_count} objects")

        except Exception as e:
            logger.error(f"Nuclei segmentation failed: {e}")
            raise

    # 7. Cytoplasm segmentation (composite if both channels)
    if run_cyto:
        if cyto_vol is None:
            logger.error("Cytoplasm segmentation requested but cyto_vol is None. Skipping.")
        else:
            log_step(f"Running cytoplasm segmentation (method={seg_method})", debug_mode)
            logger.info("Running cytoplasm segmentation...")
            try:
                # Apply preprocessing only if ROI was NOT used (preprocessing was already applied before ROI crop)
                if not roi_enable or roi is None:
                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to cytoplasm volume (no ROI)...")
                            cyto_vol = preprocess_stitched_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=None,
                            )
                    else:  # 3d_flows or both
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to cytoplasm volume (no ROI)...")
                            cyto_vol = preprocess_flow_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=None,
                            )

                # Save preprocessed cyto crop for debugging if enabled
                if save_preprocess_crops:
                    # Derive scene folder name from raw_path for scene-specific output
                    raw_path_obj = Path(raw_path)
                    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                    # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                    output_dir = Path(project_root) / scene_folder_name

                    # Derive base_name from cyto input file (or nuclei if no cyto override)
                    source_path = cyto_override_path if cyto_override_path else nuclei_override_path
                    if source_path:
                        raw_stem = source_path.stem
                        # Extract channel and timepoint suffixes if present
                        channel_match = re.search(r'(_C\d+)', raw_stem)
                        channel_suffix = channel_match.group(1) if channel_match else ""
                        tp_match = re.search(r'(_T\d+)$', raw_stem)
                        timepoint_suffix = tp_match.group(1) if tp_match else ""
                        # Strip channel and timepoint to get base
                        base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
                    else:
                        base_name = Path(raw_path).stem
                        channel_suffix = ""
                        timepoint_suffix = ""
                    # Add scene suffix if raw_path is a scene folder (insert before channel)
                    scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
                    if scene_match and not re.search(r'_[Ss]\d+', base_name):
                        base_name = base_name + scene_match.group(0)
                    # Add channel and timepoint back
                    base_name = base_name + channel_suffix + timepoint_suffix
                    method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                    save_preprocess_crop(cyto_vol, output_dir, base_name, f"_cyto{method_suffix}")

                # Preprocess nuclei channel for composite if not already done
                # (nuclei preprocessing is skipped when run_nuclei=False, but we need it for composite)
                if not run_nuclei:
                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to nuclei volume for composite...")
                            nuclei_vol = preprocess_stitched_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=None,
                            )
                    else:  # 3d_flows
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to nuclei volume for composite...")
                            nuclei_vol = preprocess_flow_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=None,
                            )

                # Create composite (nuclei + cyto) - results in 4D (Z, 2, Y, X)
                # Both nuclei_vol and cyto_vol should now be preprocessed (float32 [0,1])
                t_start = time.time()
                composite = create_composite_image(nuclei_vol, cyto_vol)
                logger.info(f"Created composite: {composite.shape} (Z, C, Y, X)")
                log_array_operation(
                    "Created composite image",
                    composite.shape, str(composite.dtype),
                    time.time() - t_start, debug_mode
                )

                # Save composite for debugging if enabled
                if save_preprocess_crops:
                    # Derive scene folder name from raw_path for scene-specific output
                    raw_path_obj = Path(raw_path)
                    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                    # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                    output_dir = Path(project_root) / scene_folder_name

                    # Derive base_name from nuclei input file, including scene and timepoint
                    # (composite uses both channels, so we use nuclei for base naming)
                    if nuclei_override_path:
                        raw_stem = nuclei_override_path.stem
                        # Extract timepoint suffix if present (no channel for composite)
                        tp_match = re.search(r'(_T\d+)$', raw_stem)
                        timepoint_suffix = tp_match.group(1) if tp_match else ""
                        # Strip channel and timepoint to get base
                        base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
                    else:
                        base_name = Path(raw_path).stem
                        timepoint_suffix = ""
                    # Add scene suffix if raw_path is a scene folder
                    scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
                    if scene_match and not re.search(r'_[Ss]\d+', base_name):
                        base_name = base_name + scene_match.group(0)
                    # Add timepoint back (no channel for composite - it's multi-channel)
                    base_name = base_name + timepoint_suffix
                    method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                    save_preprocess_crop(composite, output_dir, base_name, f"_composite{method_suffix}_raw")

                with PerformanceTimer(f"Cytoplasm segmentation ({seg_method})", debug_mode):
                    if seg_method == "2d_stitched":
                        cyto_masks, _, _ = eval_2d_stitched(
                            model=cyto_cp_model,
                            volume=composite,
                            stitch_threshold=0.5,  # Default for 2D stitching
                            flow_threshold=cell_flow_threshold,
                            cellprob_threshold=cell_cellprob_threshold,
                            batch_size=batch_size,
                            anisotropy=anisotropy,
                            min_size=cell_min_size,
                            channel_axis=1,  # Multi-channel 4D (Z, C, Y, X)
                            normalize=cell_normalize,
                            niter=cell_niter,
                        )
                    else:
                        cyto_masks, _, _ = eval_3d_flows(
                            model=cyto_cp_model,
                            volume=composite,
                            flow_threshold=cell_flow_threshold,
                            cellprob_threshold=cell_cellprob_threshold,
                            batch_size=batch_size,
                            flow3D_smooth=cell_flow3D_smooth,
                            anisotropy=anisotropy,
                            min_size=cell_min_size,
                            channel_axis=1,  # Multi-channel 4D (Z, C, Y, X)
                            normalize=cell_normalize,
                            niter=cell_niter,
                        )

                # Apply filtering (if enabled)
                if enable_filtering:
                    logger.info(f"Filtering cytoplasm objects (min_z_slices={min_z_slices}, min_volume={min_volume})...")
                    unfiltered_count = cyto_masks.max()
                    cyto_masks = filter_single_slice_objects(
                        cyto_masks,
                        min_z_slices=min_z_slices,
                        min_volume=min_volume,
                    )
                    filtered_count = cyto_masks.max()
                    logger.info(f"Cytoplasm filtering: {unfiltered_count} -> {filtered_count} objects (removed {unfiltered_count - filtered_count})")
                else:
                    logger.info("Object filtering disabled - skipping cytoplasm filtering")

                # NOTE: Filter by nuclei is done AFTER un-cropping and upsampling below
                # to ensure both masks are in the same coordinate space

                # Save preprocessed segmentation crops for debugging if enabled (before un-cropping/upsampling)
                if save_preprocess_seg_crops:
                    # Derive scene folder name from raw_path for scene-specific output
                    raw_path_obj = Path(raw_path)
                    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                    # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                    output_dir = Path(project_root) / scene_folder_name

                    # Derive base_name from cyto input file (or nuclei if no cyto override)
                    source_path = cyto_override_path if cyto_override_path else nuclei_override_path
                    if source_path:
                        raw_stem = source_path.stem
                        # Extract channel and timepoint suffixes if present
                        channel_match = re.search(r'(_C\d+)', raw_stem)
                        channel_suffix = channel_match.group(1) if channel_match else ""
                        tp_match = re.search(r'(_T\d+)$', raw_stem)
                        timepoint_suffix = tp_match.group(1) if tp_match else ""
                        # Strip channel and timepoint to get base
                        base_name = re.sub(r'_C\d+(_T\d+)?$', '', raw_stem)
                    else:
                        base_name = Path(raw_path).stem
                        channel_suffix = ""
                        timepoint_suffix = ""
                    # Add scene suffix if raw_path is a scene folder (insert before channel)
                    scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)
                    if scene_match and not re.search(r'_[Ss]\d+', base_name):
                        base_name = base_name + scene_match.group(0)
                    # Add channel and timepoint back
                    base_name = base_name + channel_suffix + timepoint_suffix
                    method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                    save_preprocess_crop(cyto_masks.astype(np.uint16), output_dir, base_name, f"_cyto{method_suffix}_masks")

                # Un-crop masks back to (downsampled) volume size if ROI was used
                if roi is not None:
                    logger.info("Un-cropping cytoplasm masks to downsampled volume size...")
                    z_min, z_max, y_min, y_max, x_min, x_max = roi
                    # Note: ROI is in downsampled coordinates
                    if downsample > 1:
                        ds_shape = (math.ceil(original_cyto_vol.shape[0] / downsample),
                                   math.ceil(original_cyto_vol.shape[1] / downsample),
                                   math.ceil(original_cyto_vol.shape[2] / downsample))
                    else:
                        ds_shape = original_cyto_vol.shape

                    full_masks = np.zeros(ds_shape, dtype=cyto_masks.dtype)
                    full_masks[z_min:z_max, y_min:y_max, x_min:x_max] = cyto_masks
                    cyto_masks = full_masks
                    logger.info(f"Cytoplasm masks restored to downsampled volume shape: {cyto_masks.shape}")

                # Upsample masks to original size if downsampled
                if downsample > 1:
                    logger.info(f"Upsampling cytoplasm masks by {downsample}x to original size...")
                    cyto_masks = upsample_masks(cyto_masks, original_cyto_vol.shape, downsample)

                # Harmonize nuclei and cytoplasm masks (match IDs, filter, handle boundaries)
                # This is done AFTER un-cropping and upsampling to ensure both masks are in same coordinate space
                if nuclei_masks is not None and relabel_mode != "none":
                    if cyto_masks.shape != nuclei_masks.shape:
                        logger.warning(f"Shape mismatch: cyto_masks {cyto_masks.shape} vs nuclei_masks {nuclei_masks.shape}. Skipping mask harmonization.")
                    else:
                        before_harmonize = cyto_masks.max()
                        nuclei_masks, cyto_masks = harmonize_nuclei_cell_masks_fast(
                            nuclei_masks=nuclei_masks,
                            cyto_masks=cyto_masks,
                            relabel_mode=relabel_mode,
                            boundary_mode=boundary_mode,
                            keep_unmatched=keep_unmatched,
                            ensure_sequential=ensure_sequential,
                            use_gpu=True,  # Use GPU acceleration
                        )
                        after_harmonize = cyto_masks.max()
                        logger.info(f"Mask harmonization complete: {before_harmonize} -> {after_harmonize} matched cell objects")
                elif filter_cyto_by_nuclei_enabled and nuclei_masks is not None:
                    # Legacy fallback: just filter without ID matching
                    logger.info("Using legacy filter (relabel_mode=none but filter enabled)")
                    if cyto_masks.shape == nuclei_masks.shape:
                        cyto_masks = filter_cyto_by_nuclei(cyto_masks, nuclei_masks)

                logger.info(f"[OK] Cytoplasm segmentation complete: {cyto_masks.max()} objects")

            except Exception as e:
                logger.error(f"Cytoplasm segmentation failed: {e}")
                raise

    # Return masks and input filenames for proper output naming
    log_step("Segmentation pipeline complete", debug_mode)

    # Derive scene folder name from raw_path
    raw_path_obj = Path(raw_path)
    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
    scene_match = re.search(r'_[Ss](\d+)$', scene_folder_name)

    # Derive base stem from nuclei input file, including scene, channel, and timepoint
    nuclei_stem_raw = nuclei_input_path.stem
    # Extract channel and timepoint suffixes if present
    nuc_channel_match = re.search(r'(_C\d+)', nuclei_stem_raw)
    nuc_channel_suffix = nuc_channel_match.group(1) if nuc_channel_match else ""
    tp_match = re.search(r'(_T\d+)$', nuclei_stem_raw)
    timepoint_suffix = tp_match.group(1) if tp_match else ""
    # Strip channel and timepoint to get base
    nuclei_stem = re.sub(r'_C\d+(_T\d+)?$', '', nuclei_stem_raw)
    # Add scene suffix if raw_path is a scene folder
    if scene_match and not re.search(r'_[Ss]\d+', nuclei_stem):
        nuclei_stem = nuclei_stem + scene_match.group(0)
    # Add channel and timepoint back
    nuclei_stem = nuclei_stem + nuc_channel_suffix + timepoint_suffix

    cyto_stem = None
    if cyto_input_path is not None:
        cyto_stem_raw = cyto_input_path.stem
        # Extract channel and timepoint suffixes if present
        cyto_channel_match = re.search(r'(_C\d+)', cyto_stem_raw)
        cyto_channel_suffix = cyto_channel_match.group(1) if cyto_channel_match else ""
        cyto_tp_match = re.search(r'(_T\d+)$', cyto_stem_raw)
        cyto_timepoint_suffix = cyto_tp_match.group(1) if cyto_tp_match else ""
        # Strip channel and timepoint to get base
        cyto_stem = re.sub(r'_C\d+(_T\d+)?$', '', cyto_stem_raw)
        # Add scene suffix if raw_path is a scene folder
        if scene_match and not re.search(r'_[Ss]\d+', cyto_stem):
            cyto_stem = cyto_stem + scene_match.group(0)
        # Add channel and timepoint back
        cyto_stem = cyto_stem + cyto_channel_suffix + cyto_timepoint_suffix

    return nuclei_masks, cyto_masks, nuclei_stem, cyto_stem


def filter_cyto_by_nuclei(
    cyto_masks: np.ndarray,
    nuclei_masks: np.ndarray,
) -> np.ndarray:
    """
    Filter cytoplasm masks to keep only regions overlapping with nuclei.

    Parameters
    ----------
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)

    Returns
    -------
    filtered_masks : np.ndarray
        Cytoplasm masks filtered by nuclei overlap
    """
    filtered = np.zeros_like(cyto_masks)
    nuclei_binary = nuclei_masks > 0

    # For each cyto object, check if it overlaps with nuclei
    cyto_ids = np.unique(cyto_masks)
    new_id = 1

    for cyto_id in cyto_ids[cyto_ids > 0]:
        cyto_mask = cyto_masks == cyto_id
        overlap = np.logical_and(cyto_mask, nuclei_binary)

        if overlap.sum() > 0:  # Has nuclei overlap
            filtered[cyto_mask] = new_id
            new_id += 1

    logger.info(f"Filtered cytoplasm: {cyto_ids.max()} -> {new_id - 1} objects")
    return filtered


def harmonize_nuclei_cell_masks(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    relabel_mode: str = "cell_by_nuclei",
    boundary_mode: str = "none",
    keep_unmatched: bool = False,
    ensure_sequential: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Harmonize nuclei and cytoplasm masks so they have matching object IDs.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    relabel_mode : str, optional
        How to match masks: "cell_by_nuclei" (assign cell ID = nucleus ID),
        "nuclei_by_cell" (merge nuclei fragments in same cell), or "none"
    boundary_mode : str, optional
        How to handle nuclei-cell boundaries: "none", "shave" (remove nuclei
        voxels outside cell), or "reassign" (transfer to neighbor)
    keep_unmatched : bool, optional
        If True, keep cells without nuclei overlap (assign new sequential IDs)
    ensure_sequential : bool, optional
        If True, relabel all objects to sequential IDs after matching

    Returns
    -------
    nuclei_masks : np.ndarray
        Harmonized nuclei masks
    cyto_masks : np.ndarray
        Harmonized cytoplasm masks with IDs matching nuclei
    """
    if relabel_mode == "none":
        logger.info("Mask harmonization disabled (relabel_mode=none)")
        return nuclei_masks, cyto_masks

    if relabel_mode == "cell_by_nuclei":
        # For each nucleus, find best matching cytoplasm by IoU and assign nucleus ID to cell
        relabeled_cyto = np.zeros_like(cyto_masks)

        nucleus_ids = np.unique(nuclei_masks)
        nucleus_ids = nucleus_ids[nucleus_ids > 0]

        matched_count = 0
        used_cyto_ids = set()

        for nuc_id in nucleus_ids:
            nuc_region = nuclei_masks == nuc_id

            # Find overlapping cytoplasm regions
            overlapping_cyto_ids = np.unique(cyto_masks[nuc_region])
            overlapping_cyto_ids = overlapping_cyto_ids[overlapping_cyto_ids > 0]

            if len(overlapping_cyto_ids) == 0:
                continue

            # Calculate IoU for each overlapping region
            best_iou = 0
            best_cyto_id = None

            for cyto_id in overlapping_cyto_ids:
                cyto_region = cyto_masks == cyto_id
                intersection = np.sum(nuc_region & cyto_region)
                union = np.sum(nuc_region | cyto_region)

                if union > 0:
                    iou = intersection / union
                    if iou > best_iou:
                        best_iou = iou
                        best_cyto_id = cyto_id

            # Assign nucleus ID to best matching cytoplasm region
            if best_cyto_id is not None:
                relabeled_cyto[cyto_masks == best_cyto_id] = nuc_id
                used_cyto_ids.add(best_cyto_id)
                matched_count += 1

        # Handle unmatched cells
        if keep_unmatched:
            # Find cyto IDs that weren't matched
            all_cyto_ids = set(np.unique(cyto_masks)) - {0}
            unmatched_cyto_ids = all_cyto_ids - used_cyto_ids

            # Assign new sequential IDs starting after max nucleus ID
            next_id = nuclei_masks.max() + 1
            for cyto_id in sorted(unmatched_cyto_ids):
                relabeled_cyto[cyto_masks == cyto_id] = next_id
                next_id += 1

            unmatched_count = len(unmatched_cyto_ids)
        else:
            unmatched_count = len(set(np.unique(cyto_masks)) - {0} - used_cyto_ids)

        logger.info(f"Mask harmonization (cell_by_nuclei): matched {matched_count} pairs, "
                   f"{unmatched_count} unmatched cells {'kept' if keep_unmatched else 'removed'}")

        cyto_masks = relabeled_cyto

    elif relabel_mode == "nuclei_by_cell":
        # Merge nuclei fragments that are in the same cell (assign cell ID to nuclei)
        relabeled_nuclei = np.zeros_like(nuclei_masks)

        cell_ids = np.unique(cyto_masks)
        cell_ids = cell_ids[cell_ids > 0]

        merged_count = 0
        for cell_id in cell_ids:
            cell_region = cyto_masks == cell_id
            # Find all nuclei in this cell
            nuclei_in_cell = np.unique(nuclei_masks[cell_region])
            nuclei_in_cell = nuclei_in_cell[nuclei_in_cell > 0]

            if len(nuclei_in_cell) > 0:
                # Assign all nuclei voxels in this cell to the cell ID
                for nuc_id in nuclei_in_cell:
                    nuc_voxels = (nuclei_masks == nuc_id) & cell_region
                    relabeled_nuclei[nuc_voxels] = cell_id

                if len(nuclei_in_cell) > 1:
                    merged_count += len(nuclei_in_cell) - 1

        logger.info(f"Mask harmonization (nuclei_by_cell): merged {merged_count} nuclei fragments")
        nuclei_masks = relabeled_nuclei

    # Apply boundary handling AFTER ID matching is complete
    # This is the same operation for both modes - use cell mask to determine boundaries
    if boundary_mode in ("shave", "reassign"):
        # Find nuclei voxels that extend outside their matched cell
        modified_nuclei = nuclei_masks.copy()
        reassigned_count = 0
        removed_count = 0

        # Get all unique nucleus IDs
        nuc_ids = np.unique(nuclei_masks)
        nuc_ids = nuc_ids[nuc_ids > 0]

        for nuc_id in nuc_ids:
            nuc_region = modified_nuclei == nuc_id
            # Find corresponding cell region (same ID after harmonization)
            cell_region = cyto_masks == nuc_id

            if cell_region.sum() == 0:
                # No matched cell - these are orphan nuclei voxels
                # For shave: remove them; for reassign: check if they overlap with another cell
                outside_voxels = nuc_region
            else:
                # Find nuclei voxels outside the matched cell boundary
                outside_voxels = nuc_region & ~cell_region

            if outside_voxels.sum() == 0:
                continue

            if boundary_mode == "shave":
                # Remove all voxels outside the matched cell boundary
                modified_nuclei[outside_voxels] = 0
                removed_count += outside_voxels.sum()

            elif boundary_mode == "reassign":
                # For each outside voxel, check if it overlaps with a neighbor cell
                outside_coords = np.argwhere(outside_voxels)

                for coord in outside_coords:
                    z, y, x = coord
                    neighbor_cell_id = cyto_masks[z, y, x]

                    if neighbor_cell_id > 0 and neighbor_cell_id != nuc_id:
                        # Voxel overlaps with neighbor cell - reassign to neighbor's ID
                        modified_nuclei[z, y, x] = neighbor_cell_id
                        reassigned_count += 1
                    else:
                        # Voxel is in background (no cell) - remove it
                        modified_nuclei[z, y, x] = 0
                        removed_count += 1

        nuclei_masks = modified_nuclei

        if boundary_mode == "shave":
            logger.info(f"Applied boundary shaving: removed {removed_count} nuclei voxels outside cell boundaries")
        else:
            logger.info(f"Applied boundary reassignment: {reassigned_count} voxels reassigned to neighbors, "
                       f"{removed_count} voxels removed (in background)")

    # Ensure sequential IDs if requested
    if ensure_sequential:
        # Get all unique IDs in both masks
        all_nuc_ids = np.unique(nuclei_masks)
        all_nuc_ids = all_nuc_ids[all_nuc_ids > 0]

        all_cyto_ids = np.unique(cyto_masks)
        all_cyto_ids = all_cyto_ids[all_cyto_ids > 0]

        # Create mapping to sequential IDs
        # Use union of all IDs to ensure consistency
        all_ids = sorted(set(all_nuc_ids) | set(all_cyto_ids))

        if len(all_ids) > 0:
            id_mapping = {old_id: new_id for new_id, old_id in enumerate(all_ids, start=1)}

            # Apply mapping
            new_nuclei = np.zeros_like(nuclei_masks)
            new_cyto = np.zeros_like(cyto_masks)

            for old_id, new_id in id_mapping.items():
                new_nuclei[nuclei_masks == old_id] = new_id
                new_cyto[cyto_masks == old_id] = new_id

            nuclei_masks = new_nuclei
            cyto_masks = new_cyto
            logger.info(f"Relabeled masks to sequential IDs: 1-{len(all_ids)}")

    return nuclei_masks, cyto_masks


def extract_timepoint_from_filename(filename: str) -> int | None:
    """
    Extract timepoint number from filename pattern like 'data_S0_S0_C0_T0055.tif'.

    Returns the timepoint number directly from the filename.
    T0001 = timepoint 1, T0002 = timepoint 2, etc.
    Returns None if no timepoint pattern is found.
    """
    # Match pattern like _T0055 or _T55 at end of filename (before extension)
    match = re.search(r'_T(\d+)(?:\.[^.]+)?$', filename, re.IGNORECASE)
    if match:
        # Return timepoint number directly (T0001 = 1, T0002 = 2, etc.)
        return int(match.group(1))
    return None


def run_segmentation_batch(
    raw_path: str,
    project_root: str,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    tp_start: int | None = None,
    tp_end: int | None = None,
) -> int:
    """
    Run segmentation on timepoints in the input directory.

    This is the main entry point for batch processing multiple files.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or directory
    project_root : str
        Project root directory
    params : Dict[str, str]
        Segmentation parameters from CSV
    nuclei_channel : int
        Nuclei channel index
    cyto_channel : int
        Cytoplasm channel index
    tp_start : int, optional
        Start timepoint (1-based, inclusive). None = no filtering.
    tp_end : int, optional
        End timepoint (1-based, inclusive). None = no filtering.

    Returns
    -------
    num_processed : int
        Number of files successfully processed
    """
    # project_root now IS the final output directory (no need to append "segment")
    output_dir = Path(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse input selection parameters
    use_denoised = params.get("seg_use_denoised", "True").lower() == "true"
    use_raw = params.get("seg_use_raw", "False").lower() == "true"
    custom_path = params.get("seg_custom_input_path", "").strip()
    run_nuclei = params.get("seg_run_nuclei", "True").lower() == "true"
    run_cyto = params.get("seg_run_cyto", "True").lower() == "true"

    # Find ALL input files for nuclei channel
    nuclei_files = find_all_input_files(
        raw_path=raw_path,
        project_root=str(project_root),
        use_denoised=use_denoised,
        use_raw=use_raw,
        custom_input_path=custom_path,
        channel_index=nuclei_channel
    )

    if not nuclei_files:
        logger.error("No input files found for segmentation")
        return 0

    logger.info(f"Found {len(nuclei_files)} files total for nuclei channel {nuclei_channel}")

    # Apply timepoint filtering if specified
    if tp_start is not None or tp_end is not None:
        original_count = len(nuclei_files)
        filtered_nuclei_files = []

        for f in nuclei_files:
            tp = extract_timepoint_from_filename(f.name)
            if tp is None:
                # If we can't extract timepoint, include the file (conservative)
                filtered_nuclei_files.append(f)
                continue

            # Check if within range
            if tp_start is not None and tp < tp_start:
                continue
            if tp_end is not None and tp > tp_end:
                continue
            filtered_nuclei_files.append(f)

        nuclei_files = filtered_nuclei_files
        logger.info(f"Timepoint filter (TP {tp_start or 1} to {tp_end or 'end'}): {original_count} -> {len(nuclei_files)} files")

        if not nuclei_files:
            logger.warning("No files remain after timepoint filtering")
            return 0

    logger.info(f"Processing {len(nuclei_files)} files for nuclei channel {nuclei_channel}")

    # Skip-if-exists pre-filtering: remove files that already have mask outputs
    skip_if_exists = str(params.get("seg_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    if skip_if_exists:
        original_count = len(nuclei_files)
        filtered_nuclei_files = []
        skipped_files = []

        for f in nuclei_files:
            # Check if nuclei mask already exists
            nuclei_mask_path = output_dir / f"{f.stem}_cp_masks.tif"
            if nuclei_mask_path.exists():
                skipped_files.append(f.name)
                continue
            filtered_nuclei_files.append(f)

        nuclei_files = filtered_nuclei_files
        if skipped_files:
            logger.info(f"[SKIP] Pre-filtered {len(skipped_files)}/{original_count} files (masks already exist)")

        if not nuclei_files:
            logger.info(f"[COMPLETE] All {original_count} mask outputs already exist - nothing to segment")
            return 0

    # Find cytoplasm files if needed
    cyto_files = []
    if run_cyto:
        cyto_files = find_all_input_files(
            raw_path=raw_path,
            project_root=str(project_root),
            use_denoised=use_denoised,
            use_raw=use_raw,
            custom_input_path=custom_path,
            channel_index=cyto_channel
        )

        # Apply same timepoint filtering to cyto files
        if tp_start is not None or tp_end is not None:
            filtered_cyto_files = []
            for f in cyto_files:
                tp = extract_timepoint_from_filename(f.name)
                if tp is None:
                    filtered_cyto_files.append(f)
                    continue
                if tp_start is not None and tp < tp_start:
                    continue
                if tp_end is not None and tp > tp_end:
                    continue
                filtered_cyto_files.append(f)
            cyto_files = filtered_cyto_files

        if len(cyto_files) != len(nuclei_files):
            logger.warning(
                f"Mismatch: {len(nuclei_files)} nuclei files vs {len(cyto_files)} cyto files. "
                "Cytoplasm segmentation may fail for some timepoints."
            )

    # Pre-load Cellpose models ONCE before batch loop for efficiency
    # This avoids reloading models for every file
    try:
        from cellpose import models
    except ImportError as e:
        raise ImportError("Cellpose not installed. Please install cellpose>=4.0") from e

    from bfs2.segmentation.cellpose_wrapper import enable_cellpose_verbose_logging
    enable_cellpose_verbose_logging()

    gpu = params.get("seg_use_gpu", "True").lower() == "true"
    nuclei_model = params.get("seg_nuclei_model", "nuclei")
    cyto_model = params.get("seg_cyto_model", "cpsam")

    nuclei_cp_model = None
    cyto_cp_model = None

    if run_nuclei:
        logger.info(f"Pre-loading nuclei model for batch processing: {nuclei_model}")
        logger.info(f"Using GPU: {gpu}")
        if Path(nuclei_model).exists():
            nuclei_cp_model = models.CellposeModel(gpu=gpu, pretrained_model=nuclei_model)
        else:
            nuclei_cp_model = models.CellposeModel(gpu=gpu, model_type=nuclei_model)
        logger.info("Nuclei model loaded successfully")

    if run_cyto:
        logger.info(f"Pre-loading cytoplasm model for batch processing: {cyto_model}")
        if Path(cyto_model).exists():
            cyto_cp_model = models.CellposeModel(gpu=gpu, pretrained_model=cyto_model)
        else:
            cyto_cp_model = models.CellposeModel(gpu=gpu, model_type=cyto_model)
        logger.info("Cytoplasm model loaded successfully")

    processed_count = 0
    failed_count = 0

    # Process each file
    for idx, nuclei_file in enumerate(nuclei_files):
        try:
            logger.info(f"Processing file {idx+1}/{len(nuclei_files)}: {nuclei_file.name}")

            # Get corresponding cyto file if available
            cyto_file = cyto_files[idx] if idx < len(cyto_files) else None

            # Process single file using modified temporary params
            # Override input selection so each iteration uses the resolved file paths
            temp_params = params.copy()
            temp_params.pop("seg_custom_input_path", None)
            temp_params["seg_use_denoised"] = "False"
            temp_params["seg_use_raw"] = "False"
            if cyto_file is None:
                if temp_params.get("seg_run_cyto", "True").lower() == "true":
                    logger.warning(
                        f"No cytoplasm file found for index {idx}; disabling cyto segmentation for this file."
                    )
                temp_params["seg_run_cyto"] = "False"

            # Call single-file processing
            # Use cyto file for raw_path if only running cytoplasm segmentation (for proper ROI viz naming)
            run_nuclei = temp_params.get("seg_run_nuclei", "True").lower() == "true"
            run_cyto = temp_params.get("seg_run_cyto", "True").lower() == "true"
            if run_cyto and not run_nuclei and cyto_file:
                primary_file = cyto_file
            else:
                primary_file = nuclei_file

            nuclei_masks, cyto_masks, _, _ = run_segmentation(
                raw_path=str(primary_file),
                project_root=str(project_root),
                params=temp_params,
                nuclei_channel=nuclei_channel,
                cyto_channel=cyto_channel,
                nuclei_input_override=nuclei_file,
                cyto_input_override=cyto_file,
                nuclei_cp_model=nuclei_cp_model,
                cyto_cp_model=cyto_cp_model,
            )

            # Save with correct filenames (nuclei uses C1 filename, cyto uses C0 filename)
            nuclei_stem = nuclei_file.stem
            cyto_stem = cyto_file.stem if cyto_file else nuclei_stem
            save_segmentation_results(
                nuclei_masks=nuclei_masks,
                cyto_masks=cyto_masks,
                output_dir=str(output_dir),
                nuclei_filename=nuclei_stem,
                cyto_filename=cyto_stem,
            )

            processed_count += 1
            logger.info(f"[{processed_count}/{len(nuclei_files)}] Successfully processed: {nuclei_file.name}")

        except Exception as e:
            failed_count += 1
            logger.error(f"Failed to process {nuclei_file.name}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            continue

    # Wait for any pending async post-processing tasks before returning
    wait_for_pending_postprocess()

    logger.info(f"Batch processing complete: {processed_count} succeeded, {failed_count} failed")
    return processed_count


def save_segmentation_results(
    nuclei_masks: np.ndarray | None,
    cyto_masks: np.ndarray | None,
    output_dir: str,
    nuclei_filename: str = "scene_001",
    cyto_filename: str | None = None,
) -> None:
    """
    Save segmentation results to output directory.

    Uses v18-style naming: {input_stem}_cp_masks.tif

    Parameters
    ----------
    nuclei_masks : np.ndarray or None
        Nuclei segmentation masks
    cyto_masks : np.ndarray or None
        Cytoplasm segmentation masks
    output_dir : str
        Output directory path
    nuclei_filename : str, optional
        Nuclei input filename (stem without extension) for output naming
        Example: "20250904_2d_1min_0.5zstep_caxx_h2b_C3-1_S0_C1_T0001"
        Output: "20250904_2d_1min_0.5zstep_caxx_h2b_C3-1_S0_C1_T0001_cp_masks.tif"
    cyto_filename : str, optional
        Cytoplasm input filename (stem without extension) for output naming
        If None, uses nuclei_filename
        Example: "20250904_2d_1min_0.5zstep_caax_h2b_C3-1_S0_C0_T0001"
        Output: "20250904_2d_1min_0.5zstep_caax_h2b_C3-1_S0_C0_T0001_cp_masks.tif"
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import tifffile
    except ImportError:
        logger.warning("tifffile not available; skipping file output")
        return

    # Use the provided stems (already extracted by caller)
    nuclei_stem = nuclei_filename if isinstance(nuclei_filename, str) else "scene_001"
    cyto_stem = cyto_filename if cyto_filename else nuclei_stem

    if nuclei_masks is not None:
        # v18-style naming: {nuclei_stem}_cp_masks.tif
        nuclei_file = output_dir / f"{nuclei_stem}_cp_masks.tif"
        # Use zstd compression with predictor for better compression of label masks
        # Falls back to zlib if zstd not available
        try:
            tifffile.imwrite(str(nuclei_file), nuclei_masks, compression='zstd', compressionargs={'level': 3}, predictor=True)
        except Exception:
            tifffile.imwrite(str(nuclei_file), nuclei_masks, compression='zlib', predictor=True)
        file_size_mb = nuclei_file.stat().st_size / (1024**2)
        logger.info(f"Saved nuclei masks: {nuclei_file} ({file_size_mb:.2f} MB)")

    if cyto_masks is not None:
        # v18-style naming for cyto: {cyto_stem}_cp_masks.tif (uses cyto channel filename)
        cyto_file = output_dir / f"{cyto_stem}_cp_masks.tif"
        # Use zstd compression with predictor for better compression of label masks
        try:
            tifffile.imwrite(str(cyto_file), cyto_masks, compression='zstd', compressionargs={'level': 3}, predictor=True)
        except Exception:
            tifffile.imwrite(str(cyto_file), cyto_masks, compression='zlib', predictor=True)
        file_size_mb = cyto_file.stat().st_size / (1024**2)
        logger.info(f"Saved cytoplasm masks: {cyto_file} ({file_size_mb:.2f} MB)")


def segment_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    input_base_dir: Path,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    progress_callback=None,
    output_callback=None,
) -> BatchProcessingLogger:
    """
    Run batch segmentation on multiple preprocessed output directories from CSV dataset.

    For each source file in the CSV, this function looks for the corresponding
    preprocessed output directory and runs segmentation on all timepoints.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/segment/)
        Each file will create output: output_base_dir/filename/
    input_base_dir : Path
        Base input directory for preprocessing outputs
        (e.g., project/BROffsetCorrected_AttenuationCorrected_Denoised/)
        Each file will use: input_base_dir/filename/ as input
    params : Dict[str, str]
        Segmentation parameters
    nuclei_channel : int
        Nuclei channel index
    cyto_channel : int
        Cytoplasm channel index
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while '.' in filename:
            filename, _ = filename.rsplit('.', 1)
        return re.sub(r'[<>:"/\\|?*]', '_', filename)

    def detect_scene_subfolders(parent_dir: Path, base_name: str) -> list[str]:
        """Detect scene subfolders matching base_name_S* pattern.

        Parameters
        ----------
        parent_dir : Path
            Parent directory to search for scene subfolders
        base_name : str
            Base filename without scene suffix (e.g., "3500006256_19_raw_converted")

        Returns
        -------
        List[str]
            List of subfolder names (e.g., ['filename_S0', 'filename_S1'])
            or empty list if none found.
        """
        if not parent_dir.exists():
            return []

        # Look for scene subfolders matching pattern: base_name_S# (case-insensitive)
        base_name_lower = base_name.lower()
        scene_folders = sorted([
            d.name for d in parent_dir.iterdir()
            if d.is_dir() and d.name.lower().startswith(f"{base_name_lower}_s") and re.search(r'_[Ss]\d+$', d.name)
        ])

        return scene_folders

    def _extract_scene_number(subfolder_name: str) -> int | None:
        """Extract scene number from subfolder name like 'filename_S0' -> 0."""
        match = re.search(r'_[Ss](\d+)$', subfolder_name)
        return int(match.group(1)) if match else None

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid and selected paths only
    if 'selected' in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths['valid']]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch Segment] Starting batch segmentation of {total_files} files")

    # Get batch worker count from params (default: 1 for sequential processing)
    batch_workers = int(params.get("seg_batch_workers", 1))

    if output_callback:
        output_callback(f"[Batch Segment] Using {batch_workers} parallel workers")

    # Helper function to process a single file
    def _process_single_file(idx: int, row) -> tuple[int, str, bool, str, int | None]:
        """
        Process a single file. Returns (idx, filepath, success, message, num_processed).
        """
        filepath = row.path

        # Extract tp_start and tp_end from row (per-file setting from datatable)
        # Row values override global params
        row_tp_start = getattr(row, 'tp_start', None)
        row_tp_end = getattr(row, 'tp_end', None)

        # Convert row values to int if they are non-empty strings
        # Note: tp_start/tp_end should be 1-based (1 = first timepoint)
        if isinstance(row_tp_start, str) and row_tp_start.strip():
            row_tp_start = int(row_tp_start)
        elif not isinstance(row_tp_start, (int, float)) or (isinstance(row_tp_start, float) and np.isnan(row_tp_start)):
            row_tp_start = None
        else:
            # Use 'is not None' to handle 0 correctly (0 is a valid value that should convert to 1)
            row_tp_start = int(row_tp_start) if row_tp_start is not None else None

        if isinstance(row_tp_end, str) and row_tp_end.strip():
            row_tp_end = int(row_tp_end)
        elif not isinstance(row_tp_end, (int, float)) or (isinstance(row_tp_end, float) and np.isnan(row_tp_end)):
            row_tp_end = None
        else:
            # Use 'is not None' to handle 0 correctly
            row_tp_end = int(row_tp_end) if row_tp_end is not None else None

        # Auto-convert 0-based to 1-based with warning
        if row_tp_start is not None and row_tp_start == 0:
            logger.warning("tp_start=0 detected - converting to 1-based indexing. "
                         "Timepoints should be 1-based (1 = first timepoint).")
            row_tp_start = 1
            if row_tp_end is not None:
                row_tp_end = row_tp_end + 1

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")
            if row_tp_start is not None or row_tp_end is not None:
                output_callback(f"  Timepoint range: {row_tp_start or 1} to {row_tp_end or 'end'}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(input_base_dir, file_dirname)

            # Filter to only the scene specified in this row (if row.scene exists)
            row_scene = getattr(row, 'scene', None)
            if row_scene is not None and scene_subfolders:
                try:
                    # Handle both numeric and string scene values, and NaN
                    if not (isinstance(row_scene, float) and np.isnan(row_scene)):
                        scene_num = int(row_scene)
                        filtered = [sf for sf in scene_subfolders if _extract_scene_number(sf) == scene_num]
                        if filtered:
                            scene_subfolders = filtered
                            if output_callback:
                                output_callback(f"  Filtering to scene {scene_num}: {scene_subfolders}")
                except (ValueError, TypeError):
                    pass  # Fall back to processing all scenes if scene value is invalid

            if scene_subfolders:
                # Process each scene independently
                if output_callback:
                    output_callback(f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}")

                # Extract preprocessing folder name from input_base_dir
                preproc_name = input_base_dir.name  # e.g., "FixedOffsetCorrected_AttenuationCorrected_Denoised"

                # Get segmentation method from params
                seg_method = params.get("seg_method", "2d_stitched")

                # Create output root directory: project/{preproc}_{method}/
                output_root = output_base_dir.parent / f"{preproc_name}_{seg_method}"

                total_processed = 0
                for scene_subfolder in scene_subfolders:
                    scene_input_dir = input_base_dir / scene_subfolder
                    scene_output_dir = output_root / scene_subfolder
                    scene_output_dir.mkdir(parents=True, exist_ok=True)

                    if output_callback:
                        output_callback(f"  Processing scene: {scene_subfolder}")
                        output_callback(f"    Input: {scene_input_dir}")
                        output_callback(f"    Output: {scene_output_dir}")

                    # Temporarily override output directory in params
                    temp_params = params.copy()

                    # Run batch segmentation on timepoints in this scene
                    # Pass scene_output_dir as project_root (it IS the final output directory)
                    # Use row-level tp_start/tp_end (from datatable) which override globals
                    num_processed = run_segmentation_batch(
                        raw_path=str(scene_input_dir),
                        project_root=str(scene_output_dir),
                        params=temp_params,
                        nuclei_channel=nuclei_channel,
                        cyto_channel=cyto_channel,
                        tp_start=row_tp_start,
                        tp_end=row_tp_end,
                    )

                    total_processed += num_processed

                    if output_callback:
                        output_callback(f"    Processed {num_processed} timepoints for {scene_subfolder}")

                if total_processed > 0:
                    if output_callback:
                        output_callback(f"  OK:: Processed {total_processed} total timepoints across {len(scene_subfolders)} scenes")
                    return (idx, filepath, True, f"Processed {total_processed} timepoints across {len(scene_subfolders)} scenes", total_processed)
                else:
                    if output_callback:
                        output_callback("  FAIL:: No timepoints processed")
                    return (idx, filepath, False, "No timepoints were processed (0 output files)", 0)

            else:
                # No scene subfolders - process base directory directly
                input_dir = input_base_dir / file_dirname

                # Extract preprocessing folder name from input_base_dir
                preproc_name = input_base_dir.name  # e.g., "FixedOffsetCorrected_AttenuationCorrected_Denoised"

                # Get segmentation method from params
                seg_method = params.get("seg_method", "2d_stitched")

                # Create output root directory: project/{preproc}_{method}/
                output_root = output_base_dir.parent / f"{preproc_name}_{seg_method}"
                segment_output_dir = output_root / file_dirname
                segment_output_dir.mkdir(parents=True, exist_ok=True)

                if not input_dir.exists():
                    raise FileNotFoundError(f"Preprocessing output directory not found: {input_dir}")

                if output_callback:
                    output_callback(f"  Input: {input_dir}")
                    output_callback(f"  Output: {segment_output_dir}")

                # Temporarily override output directory in params
                temp_params = params.copy()

                # Run batch segmentation on timepoints in this preprocessing directory
                # Pass segment_output_dir as project_root (it IS the final output directory)
                # Use row-level tp_start/tp_end (from datatable) which override globals
                num_processed = run_segmentation_batch(
                    raw_path=str(input_dir),
                    project_root=str(segment_output_dir),
                    params=temp_params,
                    nuclei_channel=nuclei_channel,
                    cyto_channel=cyto_channel,
                    tp_start=row_tp_start,
                    tp_end=row_tp_end,
                )

                if num_processed > 0:
                    if output_callback:
                        output_callback(f"  OK:: Processed {num_processed} timepoints")
                    return (idx, filepath, True, f"Processed {num_processed} timepoints", num_processed)
                else:
                    if output_callback:
                        output_callback("  FAIL:: No timepoints processed")
                    return (idx, filepath, False, "No timepoints were processed (0 output files)", 0)

        except Exception as e:
            if output_callback:
                output_callback(f"  ERROR:: {e}")
            return (idx, filepath, False, str(e), None)

    # Process files (parallel or sequential based on batch_workers)
    if batch_workers > 1:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(_process_single_file, idx, row): (idx, row)
                for idx, row in enumerate(valid_paths.itertuples(), start=1)
            }

            # Collect results as they complete
            for future in as_completed(futures):
                idx, filepath, success, message, num_processed = future.result()

                if success:
                    logger_obj.add_record(
                        filepath=filepath,
                        status="success",
                        step="segment",
                        output_dir=str(output_base_dir / sanitize_dirname(filepath))
                    )
                else:
                    logger_obj.add_record(
                        filepath=filepath,
                        status="failed",
                        step="segment",
                        error_message=message
                    )
    else:
        # Sequential processing (original behavior when batch_workers=1)
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            idx, filepath, success, message, num_processed = _process_single_file(idx, row)

            if success:
                logger_obj.add_record(
                    filepath=filepath,
                    status="success",
                    step="segment",
                    output_dir=str(output_base_dir / sanitize_dirname(filepath))
                )
            else:
                logger_obj.add_record(
                    filepath=filepath,
                    status="failed",
                    step="segment",
                    error_message=message
                )

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj


# ==================== NEW API BRIDGE ====================


def run_segmentation_pipeline(
    input_path: Path,
    output_dir: Path,
    channel: str,
    model_type: str = "cpsam",
    diameter: float | None = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    min_size: int = 100,
    use_gpu: bool = True,
    use_3d: bool = True,
    progress_callback=None,
    params: dict[str, Any] | None = None,
    nuclei_input_override: str | Path | None = None,
    cyto_input_override: str | Path | None = None,
) -> dict[str, Any]:
    """
    Bridge function for the new typed API.

    This function adapts the existing run_segmentation function to work with
    the new bfs2.api interface.

    Parameters
    ----------
    input_path : Path
        Input file or directory path
    output_dir : Path
        Output directory for masks
    channel : str
        Channel name for segmentation
    model_type : str
        Cellpose model type (cpsam, nuclei, etc.) - default: cpsam for Cellpose 4
    diameter : float, optional
        Expected object diameter
    flow_threshold : float
        Flow error threshold
    cellprob_threshold : float
        Cell probability threshold
    min_size : int
        Minimum object size in voxels
    use_gpu : bool
        Use GPU acceleration
    use_3d : bool
        Use 3D segmentation vs 2D stitched
    progress_callback : callable, optional
        Progress callback(current, total, message)
    params : dict, optional
        Additional parameters dict to merge (overrides defaults)

    Returns
    -------
    dict
        Result dictionary with:
        - total_objects: int
        - num_timepoints: int
        - objects_per_timepoint: dict
        - output_dir: Path
    """
    # Build default params dict for legacy function
    default_params = {
        "seg_model_nuc": model_type,
        "seg_method": "3d_flows" if use_3d else "2d_stitched",
        # Nuclei-specific parameters (since default is nuclei=True, cyto=False)
        "seg_nuclei_flow_threshold": str(flow_threshold),
        "seg_nuclei_cellprob_threshold": str(cellprob_threshold),
        "seg_nuclei_min_size": str(min_size),
        # Cell-specific parameters (for when cyto is enabled)
        "seg_cell_flow_threshold": str(flow_threshold),
        "seg_cell_cellprob_threshold": str(cellprob_threshold),
        "seg_cell_min_size": str(min_size),
        "seg_use_denoised": "True",
        "seg_use_raw": "False",
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_downsample": "2",
        "seg_roi_enable": "True",
        "seg_obj_filtering": "True",
        "seg_min_z_slices": "4",
        "seg_min_object_volume": "5000",
        "seg_use_gpu": str(use_gpu),
    }

    if diameter:
        default_params["seg_diameter"] = str(diameter)

    # Merge with provided params (overrides defaults)
    if params:
        default_params.update(params)

    params = default_params

    # Determine channel index from channel name
    channel_idx = 0

    try:
        # Run the existing segmentation function
        nuclei_masks, cyto_masks, nuclei_stem, cyto_stem = run_segmentation(
            raw_path=str(input_path),
            project_root=str(output_dir.parent),
            params=params,
            nuclei_channel=channel_idx,
            debug_mode=False,
            nuclei_input_override=nuclei_input_override,
            cyto_input_override=cyto_input_override,
        )

        # Save the segmentation results (use channel-specific stems for proper naming)
        save_segmentation_results(
            nuclei_masks=nuclei_masks,
            cyto_masks=cyto_masks,
            output_dir=str(output_dir),
            nuclei_filename=nuclei_stem,
            cyto_filename=cyto_stem if cyto_stem else nuclei_stem,
        )

        # Count objects
        total_objects = 0
        if nuclei_masks is not None:
            total_objects = len(np.unique(nuclei_masks)) - 1  # Exclude background

        return {
            "total_objects": total_objects,
            "num_timepoints": 1,
            "objects_per_timepoint": {0: total_objects},
            "output_dir": output_dir,
        }

    except Exception as e:
        logger.error(f"Segmentation pipeline failed: {e}")
        raise
