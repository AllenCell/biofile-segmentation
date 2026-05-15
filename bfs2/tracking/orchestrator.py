"""Tracking orchestrator for BFS 2.0 pipeline.

Coordinates tracking execution with file discovery, tracker initialization,
mask loading, and output saving. Follows the same pattern as bfs2/segmentation/orchestrator.py.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2446-2740 (process_position_group), 3160-3557 (main entry point)
"""

import json
import logging
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    format_gpu_runtime_summary,
    resolve_gpu_devices,
)

from .file_utils import estimate_search_radius, find_mask_files, group_files_by_position_and_channel, load_single_mask
from .nucleus_tracker import NucleusTracker, extract_nuclei_from_mask
from .track_postprocessing import run_post_filter

logger = logging.getLogger(__name__)

# Check GPU availability
try:
    import cupy as cp

    GPU_AVAILABLE = True
    GPU_INFO = {"available": True, "version": cp.__version__, "device_name": None, "memory_total": None}
    try:
        device = cp.cuda.Device()
        GPU_INFO["device_name"] = device.name.decode("utf-8") if isinstance(device.name, bytes) else str(device.name)
        mem_info = device.mem_info
        GPU_INFO["memory_total"] = mem_info[1] / 1e9  # Convert to GB
    except Exception:
        pass
except ImportError:
    GPU_AVAILABLE = False
    GPU_INFO = {"available": False}
    cp = None

# Try to import tifffile
try:
    import tifffile
except ImportError:
    tifffile = None
    logger.warning("tifffile not available, mask saving will fail")

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable


def _resolve_search_radius(
    search_radius: float | str | None,
    mask_files: list[str | Path],
) -> float:
    """Resolve tracking search radius, estimating from masks when set to ``auto``."""
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == "auto"):
        return estimate_search_radius([str(path) for path in mask_files], sample_size=5)
    return float(search_radius)


def process_position_group(
    position_key: tuple[str, str],
    file_list: list[tuple[str, int]],
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    gpu_device: int | None = None,
) -> dict[str, Any]:
    """Process tracking for a single position/channel group.

    Loads masks sequentially, runs tracking frame-by-frame, and saves outputs.

    Parameters
    ----------
    position_key : Tuple[str, str]
        (position, channel) identifier tuple.
    file_list : List[Tuple[str, int]]
        List of (file_path, timepoint) tuples sorted by timepoint.
    output_dir : Path
        Base output directory for tracked results.
    params : Dict[str, Any]
        Tracking parameters (search_radius, gap_closing, etc.).
    progress_callback : Optional[Callable], optional
        Progress callback: callback(current, total, message).
    output_callback : Optional[Callable], optional
        Output callback for logging: callback(message).

    Returns
    -------
    dict
        Result dictionary with 'position', 'channel', 'stats', 'files_processed'.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 2446-2740
    """
    position, channel = position_key
    logger.info(f"Processing position {position}, channel {channel} with {len(file_list)} files")

    if output_callback:
        try:
            output_callback(f"Processing {position}_{channel}: {len(file_list)} files")
        except Exception:
            pass

    # Extract parameters
    search_radius = _resolve_search_radius(params.get("search_radius", 20.0), [fp for fp, _ in file_list])
    params["search_radius"] = search_radius
    tracking_method = params.get("tracking_method", "overlap")
    gap_closing = params.get("gap_closing", True)
    max_gap_length = int(params.get("max_gap_length", params.get("gap_frames", 3)))
    global_window = int(params.get("global_window", 0))
    max_jump_factor = params.get("max_jump_factor", 1.8)
    max_z_step = params.get("max_z_step", None)
    z_scale = params.get("z_scale", 3.125)
    dist_weight_in_cost = params.get("dist_weight_in_cost", 0.03)
    min_overlap_fraction = params.get("min_overlap_fraction", 0.05)
    size_weight = float(params.get("size_weight", 0.0))
    motion_weight = float(params.get("motion_weight", 0.0))
    enable_mitosis = params.get("enable_mitosis", True)

    # Post-processing options
    split_on_outlier = params.get("split_on_outlier_step", False)
    outlier_k_sigma = params.get("outlier_k_sigma", 4.0)
    post_filter = params.get("post_filter", False)
    post_filter_params = {
        "batch_size": int(params.get("post_filter_batch_size", 1000)),
        "min_track_length_later": int(params.get("post_filter_min_track_len", 10)),
        "early_timepoint_threshold": int(params.get("post_filter_early_tp", 10)),
        "max_displacement_per_frame": float(params.get("post_filter_max_dpf", 50.0)),
        "max_total_displacement": float(params.get("post_filter_max_total", 300.0)),
        "max_area_cv": float(params.get("post_filter_max_area_cv", 0.5)),
        "max_displacement_cv": float(params.get("post_filter_max_disp_cv", 1.0)),
    }

    write_outputs = params.get("write_outputs", True)
    debug_mode = params.get("debug_mode", False)

    if gpu_device is None:
        use_gpu = bool(params.get("use_gpu", True))
        resolved = resolve_gpu_devices(
            params.get("gpu_devices", params.get("gpu_device", "0")),
            fallback=int(params.get("gpu_device", 0)),
            use_gpu=use_gpu,
        )
        gpu_device = resolved[0] if use_gpu and resolved else None

    logger.info(f"Tracking group {position}_{channel} assigned gpu_device={gpu_device}")

    # Initialize tracker
    with bind_gpu_device(gpu_device):
        tracker = NucleusTracker(
            search_radius=search_radius,
            cost_weights=[0.7, 0.2, 0.1],  # Default weights
            enable_mitosis=enable_mitosis,
            enable_gap_closing=gap_closing,
            max_gap_length=max_gap_length,
            matcher=tracking_method if tracking_method != "hybrid" else "overlap",
            global_window=global_window,
            max_jump_factor=max_jump_factor,
            max_z_step=max_z_step,
            z_scale=z_scale,
            dist_weight_in_cost=dist_weight_in_cost,
            min_overlap_fraction=min_overlap_fraction,
            size_weight=size_weight,
            motion_weight=motion_weight,
        )

    # Determine output directory structure
    # Check if we should use single-channel mode (omit _C# suffix)
    single_channel = params.get("single_channel", False)

    import re

    # Check if output_dir already contains scene identifier (_S#)
    has_scene_id = re.search(r"_S\d+", output_dir.name) is not None

    if has_scene_id:
        # output_dir already has scene info (e.g., .../3500006256_S0_tracked)
        # Write directly to it without creating another subdirectory
        position_output_dir = output_dir
    elif single_channel:
        # Single channel mode: use position only (no channel suffix)
        position_output_dir = output_dir / position
    else:
        # Multi-channel mode: create position_channel subdirectory
        position_output_dir = output_dir / f"{position}_{channel}"

    if write_outputs:
        position_output_dir.mkdir(parents=True, exist_ok=True)

    # Process files in timepoint order
    total_files = len(file_list)
    saved_timepoints = set()  # Track which timepoints have been saved

    for i, (file_path, timepoint) in enumerate(file_list):
        if progress_callback:
            try:
                progress_callback(i + 1, total_files, f"{position}_{channel}_T{timepoint:03d}")
            except Exception:
                pass

        try:
            # Load mask
            mask = load_single_mask(file_path, debug_mode=debug_mode)
            if mask is None:
                logger.warning(f"Skipping timepoint {timepoint}: failed to load mask")
                continue

            # Extract nuclei, then run tracker operations on the assigned GPU.
            nuclei = extract_nuclei_from_mask(mask, timepoint)
            with bind_gpu_device(gpu_device):
                tracker.add_timepoint(timepoint, nuclei, mask)
                committed_tps = tracker.track_timepoint(timepoint)

            # Save committed frames
            for tp_commit in committed_tps:
                # Get committed mask from tracker cache or reload
                commit_mask = tracker.timepoint_masks.get(tp_commit, None)
                if commit_mask is None:
                    if tp_commit == timepoint:
                        commit_mask = mask
                    else:
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                            commit_mask = load_single_mask(commit_path)
                        except Exception:
                            commit_mask = mask

                # Build tracked mask with track IDs
                if commit_mask is not None:
                    with bind_gpu_device(gpu_device):
                        tracked_mask = tracker.build_tracked_mask(tp_commit, commit_mask)

                    if write_outputs and tracked_mask is not None and tifffile is not None:
                        # Generate output filename
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                        except Exception:
                            commit_path = file_path

                        base_name = Path(commit_path).stem
                        # Remove _cp_masks suffix and add _tracked
                        if base_name.endswith("_cp_masks"):
                            tracked_base_name = base_name[:-9] + "_tracked"
                        else:
                            tracked_base_name = base_name + "_tracked"

                        tracked_mask_path = position_output_dir / f"{tracked_base_name}.tif"

                        # Save tracked mask
                        try:
                            tifffile.imwrite(str(tracked_mask_path), tracked_mask.astype(np.uint16), compression="lzw")
                            saved_timepoints.add(tp_commit)  # Track that this timepoint was saved
                            if debug_mode:
                                logger.debug(f"Saved tracked mask: {tracked_mask_path}")
                        except Exception as e:
                            logger.warning(f"Failed to save tracked mask {tracked_mask_path}: {e}")

            # Clean up mask to save memory
            del mask

        except Exception as exc:
            logger.error(
                f"Exception while processing timepoint {timepoint} for {position}_{channel}: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )

    # Flush any remaining uncommitted frames (global window mode only)
    if global_window > 0 and hasattr(tracker, "window_timepoints"):
        try:
            while len(tracker.window_timepoints) > 0:
                if len(tracker.window_timepoints) >= 2:
                    with bind_gpu_device(gpu_device):
                        committed_tps = tracker._optimize_window_and_commit_first()
                else:
                    # Final frame: just commit it
                    last_tp = tracker.window_timepoints.popleft()
                    committed_tps = [last_tp]

                for tp_commit in committed_tps:
                    try:
                        commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                        commit_mask = load_single_mask(commit_path)
                    except Exception:
                        commit_path = file_list[0][0]
                        commit_mask = load_single_mask(commit_path)

                    if commit_mask is not None:
                        with bind_gpu_device(gpu_device):
                            tracked_mask = tracker.build_tracked_mask(tp_commit, commit_mask)

                        if write_outputs and tracked_mask is not None and tifffile is not None:
                            base_name = Path(commit_path).stem
                            if base_name.endswith("_cp_masks"):
                                tracked_base_name = base_name[:-9] + "_tracked"
                            else:
                                tracked_base_name = base_name + "_tracked"

                            tracked_mask_path = position_output_dir / f"{tracked_base_name}.tif"

                            try:
                                tifffile.imwrite(
                                    str(tracked_mask_path), tracked_mask.astype(np.uint16), compression="lzw"
                                )
                                saved_timepoints.add(tp_commit)
                                if debug_mode:
                                    logger.debug(f"Saved tracked mask: {tracked_mask_path}")
                            except Exception as e:
                                logger.warning(f"Failed to save tracked mask {tracked_mask_path}: {e}")
        except Exception as e:
            logger.warning(f"Error while flushing global window: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Save tracking data (JSON, pickle, CSV)
    # Use the same directory logic as position_output_dir for consistency
    if write_outputs:
        try:
            if position_output_dir == output_dir:
                # has_scene_id case - save directly to output_dir
                tracker.save_tracking_data(str(output_dir.parent), output_dir.name)
            else:
                # Use position_output_dir.name to match mask output location
                tracker.save_tracking_data(str(output_dir), position_output_dir.name)
        except Exception as e:
            logger.warning(f"Failed to save tracking data: {e}")

    # Optional post-processing: split on outlier steps
    if write_outputs and split_on_outlier:
        try:
            num_splits = tracker.split_on_outlier_step(k_sigma=outlier_k_sigma)
            if num_splits > 0:
                logger.info(f"Split {num_splits} tracks on outlier steps")
                # Re-save tracking data after splitting (use same directory logic)
                if position_output_dir == output_dir:
                    tracker.save_tracking_data(str(output_dir.parent), output_dir.name)
                else:
                    tracker.save_tracking_data(str(output_dir), position_output_dir.name)
        except Exception as e:
            logger.warning(f"Outlier splitting failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Optional post-processing: split on phenotype transitions
    phenotype_split = params.get("phenotype_split", False)
    if write_outputs and phenotype_split:
        try:
            import pandas as pd

            from .phenotype_splitter import load_predictions

            pred_path = params.get("phenotype_split_predictions", None)
            if pred_path:
                predictions_df = load_predictions(pred_path)
                transitions_str = params.get("phenotype_split_transitions", "")
                split_transitions = _parse_transition_string(transitions_str) if transitions_str else None
                min_conf = float(params.get("phenotype_split_confidence", 0.5))

                num_splits = tracker.split_on_phenotype(
                    predictions_df=predictions_df,
                    split_transitions=split_transitions,
                    min_confidence=min_conf,
                )
                if num_splits > 0:
                    logger.info(f"Phenotype split {num_splits} tracks")
                    if position_output_dir == output_dir:
                        tracker.save_tracking_data(str(output_dir.parent), output_dir.name)
                    else:
                        tracker.save_tracking_data(str(output_dir), position_output_dir.name)
            else:
                logger.warning("phenotype_split enabled but no predictions path provided")
        except Exception as e:
            logger.warning(f"Phenotype splitting failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Optional post-filtering
    if write_outputs and post_filter:
        try:
            json_path = position_output_dir / "tracking_data.json"
            if json_path.exists():
                filtered_path = position_output_dir / "tracking_data_filtered.json"
                with bind_gpu_device(gpu_device):
                    run_post_filter(
                        input_path=str(json_path), output_path=str(filtered_path), use_gpu=True, **post_filter_params
                    )
                logger.info(f"Post-filtered tracking JSON written to {filtered_path}")
        except Exception as e:
            logger.warning(f"Post-filter step failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Get statistics
    stats = tracker.get_tracking_statistics()

    # Compute and save CellProfiler-compatible tracking statistics (GPU-optimized)
    if write_outputs:
        try:
            import pandas as pd

            from .tracking_statistics import (
                compute_frame_statistics_gpu,
                compute_track_statistics_gpu,
                generate_statistics_dataframe,
            )

            # Determine voxel spacing for statistics
            physical_units = params.get("physical_units", False)
            if isinstance(physical_units, str):
                physical_units = physical_units.lower() in ("true", "1", "yes")
            if physical_units:
                voxel_xy_raw = params.get("voxel_xy_um", None)
                voxel_z_raw = params.get("voxel_z_um", None)
                if voxel_xy_raw is not None and voxel_z_raw is not None:
                    voxel_xy = float(voxel_xy_raw)
                    voxel_z = float(voxel_z_raw)
                    spacing_zyx = (voxel_z, voxel_xy, voxel_xy)
                    stats_units = "um"
                else:
                    logger.warning("physical_units=True but voxel spacing not set — falling back to voxel units")
                    spacing_zyx = (1.0, 1.0, 1.0)
                    stats_units = "voxel"
            else:
                spacing_zyx = (1.0, 1.0, 1.0)
                stats_units = "voxel"

            # GPU-optimized batch computation
            with bind_gpu_device(gpu_device):
                track_stats = compute_track_statistics_gpu(tracker.tracks, use_gpu=True, spacing_zyx=spacing_zyx)
                frame_stats = compute_frame_statistics_gpu(tracker.tracks, tracker.timepoint_nuclei, use_gpu=True)

            # Generate DataFrames
            position_key_str = f"{position}_{channel}"
            tracking_df = generate_statistics_dataframe(track_stats, position_id=position_key_str, units=stats_units)

            if not tracking_df.empty:
                stats_path = position_output_dir / "tracking_statistics.csv"
                tracking_df.to_csv(stats_path, index=False)
                logger.info(f"Saved tracking statistics ({len(tracking_df)} rows): {stats_path}")

            # Frame statistics
            if frame_stats:
                frame_rows = [{**v, "position": position_key_str} for v in frame_stats.values()]
                frame_df = pd.DataFrame(frame_rows)
                frame_path = position_output_dir / "frame_statistics.csv"
                frame_df.to_csv(frame_path, index=False)
                logger.info(f"Saved frame statistics: {frame_path}")

        except Exception as e:
            logger.warning(f"Failed to compute tracking statistics: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    logger.info(
        f"Position {position}_{channel} completed: {stats.get('total_tracks', 0)} tracks, "
        f"{stats.get('total_nuclei', 0)} nuclei"
    )

    if output_callback:
        try:
            output_callback(f"Completed {position}_{channel}: {stats.get('total_tracks', 0)} tracks")
        except Exception:
            pass

    return {
        "position": position,
        "channel": channel,
        "stats": stats,
        "files_processed": len(file_list),
        "tracker": tracker,
    }


def run_tracking(
    input_dir: Path,
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
) -> dict[str, Any]:
    """Main tracking orchestration function.

    Discovers mask files, groups by position/channel, and runs tracking for each group.

    Parameters
    ----------
    input_dir : Path
        Directory containing segmentation mask files (*_cp_masks.tif*).
    output_dir : Path
        Output directory for tracked masks and data.
    params : Dict[str, Any]
        Tracking parameters including:
        - search_radius: float or 'auto' (default: 'auto')
        - tracking_method: str (default: 'overlap')
        - gap_closing: bool (default: True)
        - max_gap_length: int (default: 3)
        - max_workers: int (default: 1) - for parallel position processing
        - And many more (see process_position_group)
    progress_callback : Optional[Callable], optional
        Progress callback: callback(current, total, message).
    output_callback : Optional[Callable], optional
        Output callback for logging: callback(message).

    Returns
    -------
    dict
        Summary statistics with keys:
        - total_positions: int
        - total_files: int
        - total_tracks: int
        - total_nuclei: int
        - processing_time: float
        - position_results: List[dict]

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 3160-3557 (main function)

    Examples
    --------
    >>> from pathlib import Path
    >>> params = {'search_radius': 'auto', 'gap_closing': True}
    >>> result = run_tracking(
    ...     input_dir=Path("segment_output"),
    ...     output_dir=Path("track_output"),
    ...     params=params
    ... )
    >>> print(f"Tracked {result['total_tracks']} tracks")
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    logger.info("=" * 80)
    logger.info("BFS 2.0 Nucleus Tracking (Refactored)")
    logger.info("=" * 80)
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")

    # Log GPU status
    if GPU_AVAILABLE:
        gpu_msg = f"GPU Status: ENABLED (CuPy {GPU_INFO['version']})"
        if GPU_INFO["device_name"]:
            gpu_msg += f" - {GPU_INFO['device_name']}"
        if GPU_INFO["memory_total"]:
            gpu_msg += f" [{GPU_INFO['memory_total']:.1f} GB]"
        logger.info(gpu_msg)
    else:
        logger.info("GPU Status: DISABLED (CuPy not found, using CPU fallback)")

    logger.info(f"Matcher: {params.get('tracking_method', 'overlap')}")
    logger.info("=" * 80)

    if output_callback:
        try:
            output_callback(f"Starting tracking: {input_dir} -> {output_dir}")
            if GPU_AVAILABLE:
                gpu_status = "GPU ENABLED"
                if GPU_INFO["device_name"]:
                    gpu_status += f" ({GPU_INFO['device_name']})"
            else:
                gpu_status = "GPU DISABLED (using CPU)"
            output_callback(f"GPU Status: {gpu_status}")
        except Exception:
            pass

    # Validate input directory
    if not input_dir.exists():
        error_msg = f"Input directory does not exist: {input_dir}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    if not input_dir.is_dir():
        error_msg = f"Input path is not a directory: {input_dir}"
        logger.error(error_msg)
        raise NotADirectoryError(error_msg)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find mask files
    logger.info("Scanning for mask files...")
    mask_files = find_mask_files(input_dir, pattern="*_cp_masks.tif*")

    if not mask_files:
        error_msg = f"No mask files found in {input_dir}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    logger.info(f"Found {len(mask_files)} mask files")

    if output_callback:
        try:
            output_callback(f"Found {len(mask_files)} mask files")
        except Exception:
            pass

    # Estimate search radius if set to 'auto'
    search_radius = params.get("search_radius", "auto")
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == "auto"):
        logger.info("Estimating search radius from data...")
        if output_callback:
            try:
                output_callback("Estimating search radius...")
            except Exception:
                pass
    search_radius = _resolve_search_radius(search_radius, mask_files)
    params["search_radius"] = search_radius

    logger.info(f"Search radius: {search_radius:.2f} pixels")

    # Group files by position and channel
    logger.info("Grouping files by position and channel...")
    mask_file_paths = [str(f) for f in mask_files]
    grouped_files = group_files_by_position_and_channel(mask_file_paths)

    if not grouped_files:
        error_msg = "No valid file groups found"
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info(f"Found {len(grouped_files)} position/channel groups:")
    for (position, channel), file_list in grouped_files.items():
        logger.info(f"  {position}_{channel}: {len(file_list)} files")

    # Apply timepoint range filtering if specified
    start_timepoint = params.get("start_timepoint", None)
    end_timepoint = params.get("end_timepoint", None)

    if start_timepoint is not None or end_timepoint is not None:
        logger.info("Applying timepoint range filtering...")
        start_tp = start_timepoint if start_timepoint is not None else 1
        end_tp = end_timepoint if end_timepoint is not None else float("inf")

        filtered_grouped_files = {}
        for (position, channel), file_list in grouped_files.items():
            filtered_file_list = [(fp, tp) for fp, tp in file_list if start_tp <= tp <= end_tp]
            if filtered_file_list:
                filtered_grouped_files[(position, channel)] = filtered_file_list

        grouped_files = filtered_grouped_files
        logger.info(f"After filtering: {len(grouped_files)} groups")

    # Skip-if-exists pre-filtering: remove position groups that already have tracking output
    skip_if_exists = str(
        params.get("track_skip_existing", params.get("track_skip_if_exists", "False"))
    ).lower() in ("true", "1", "yes")
    single_channel = params.get("single_channel", False)
    if skip_if_exists:
        original_count = len(grouped_files)
        filtered_grouped_files = {}
        skipped_groups = []

        for (position, channel), file_list in grouped_files.items():
            # Check if tracking output already exists for this position/channel
            # Use same directory logic as process_position_group
            if single_channel:
                position_output_dir = output_dir / position
            else:
                position_output_dir = output_dir / f"{position}_{channel}"
            tracking_json = position_output_dir / "tracking_data.json"
            tracking_csv = position_output_dir / "object_id_to_track_id.csv"

            # Skip if both tracking outputs exist
            if tracking_json.exists() and tracking_csv.exists():
                skipped_groups.append(position_output_dir.name)
                continue
            filtered_grouped_files[(position, channel)] = file_list

        grouped_files = filtered_grouped_files
        if skipped_groups:
            logger.info(
                f"[SKIP] Pre-filtered {len(skipped_groups)}/{original_count} position groups (tracking output exists)"
            )

        if not grouped_files:
            logger.info(f"[COMPLETE] All {original_count} tracking outputs already exist - nothing to track")
            return {
                "total_positions": 0,
                "total_files": 0,
                "total_tracks": 0,
                "total_nuclei": 0,
                "processing_time": 0,
                "position_results": [],
                "params": params,
                "skipped": original_count,
            }

    # Process each position group
    max_workers = int(params.get("max_workers", 1))
    use_gpu_raw = params.get("use_gpu", True)
    if isinstance(use_gpu_raw, str):
        use_gpu = use_gpu_raw.lower() in ("true", "1", "yes")
    else:
        use_gpu = bool(use_gpu_raw)

    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices", params.get("gpu_device", "0")),
        fallback=int(params.get("gpu_device", 0)),
        use_gpu=use_gpu,
    )
    auto_tune = str(params.get("gpu_auto_tune", "True")).lower() in ("true", "1", "yes")
    slots_raw = params.get("gpu_slots_per_device", 1)
    try:
        requested_slots = max(1, int(slots_raw))
    except Exception:
        requested_slots = 1

    if use_gpu and auto_tune and gpu_devices:
        tuned = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_slots,
                n_workers=max_workers,
                device=dev,
            )
            for dev in gpu_devices
        ]
        slots_per_device = max(1, min(tuned)) if tuned else requested_slots
    else:
        slots_per_device = requested_slots

    scheduler = GPUDeviceScheduler(
        devices=gpu_devices,
        slots_per_device=slots_per_device,
        use_gpu=use_gpu,
        label="tracking",
    )

    logger.info(
        f"Starting position processing (max_workers={max_workers}) | "
        + format_gpu_runtime_summary(
            use_gpu=use_gpu,
            devices=scheduler.devices,
            slots_per_device=scheduler.slots_per_device if scheduler.enabled else None,
            auto_tune=auto_tune,
        )
    )

    if output_callback:
        try:
            output_callback(f"Processing {len(grouped_files)} position groups...")
        except Exception:
            pass

    start_time = time.time()
    all_results = []

    def _run_group(position_key: tuple[str, str], file_list: list[tuple[str, int]], assigned_device: int | None):
        with scheduler.acquire(assigned_device) as active_device:
            return process_position_group(
                position_key,
                file_list,
                output_dir,
                params,
                progress_callback,
                output_callback,
                gpu_device=active_device,
            )

    if max_workers > 1:
        # Parallel processing
        logger.info(f"Using {max_workers} parallel workers for position processing")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for position_key, file_list in grouped_files.items():
                assigned_device = scheduler.next_device() if scheduler.enabled else None
                future = executor.submit(
                    _run_group,
                    position_key,
                    file_list,
                    assigned_device,
                )
                futures[future] = position_key

            for future in as_completed(futures):
                position_key = futures[future]
                try:
                    result = future.result()
                    all_results.append(result)
                except Exception as e:
                    logger.error(f"Failed to process {position_key}: {e}")
                    logger.debug(traceback.format_exc())
    else:
        # Sequential processing
        for position_key, file_list in grouped_files.items():
            try:
                assigned_device = scheduler.next_device() if scheduler.enabled else None
                result = _run_group(position_key, file_list, assigned_device)
                all_results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {position_key}: {e}")
                logger.debug(traceback.format_exc())

    end_time = time.time()
    processing_time = end_time - start_time

    # Aggregate statistics
    total_tracks = sum(r["stats"].get("total_tracks", 0) for r in all_results)
    total_nuclei = sum(r["stats"].get("total_nuclei", 0) for r in all_results)
    total_files = sum(r["files_processed"] for r in all_results)

    logger.info("=" * 80)
    logger.info("TRACKING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Positions processed: {len(all_results)}")
    logger.info(f"Files processed: {total_files}")
    logger.info(f"Total tracks: {total_tracks}")
    logger.info(f"Total nuclei: {total_nuclei}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    logger.info("=" * 80)

    if output_callback:
        try:
            output_callback(f"Tracking complete: {total_tracks} tracks, {total_nuclei} nuclei")
        except Exception:
            pass

    # Save summary
    summary = {
        "total_positions": len(all_results),
        "total_files": total_files,
        "total_tracks": total_tracks,
        "total_nuclei": total_nuclei,
        "processing_time": processing_time,
        "position_results": all_results,
        "params": params,
    }

    # Write summary to file
    summary_path = output_dir / "tracking_summary.json"
    try:
        with open(summary_path, "w") as f:
            # Convert non-serializable objects
            serializable_summary = {
                k: v
                for k, v in summary.items()
                if k != "position_results"  # Exclude tracker objects
            }
            serializable_summary["position_results"] = [
                {k: v for k, v in r.items() if k != "tracker"} for r in all_results
            ]
            json.dump(serializable_summary, f, indent=2)
        logger.info(f"Summary saved to: {summary_path}")
    except Exception as e:
        logger.warning(f"Failed to save summary: {e}")

    return summary


def _parse_transition_string(transitions_str: str) -> list[tuple[str, str]]:
    """Parse a transition specification string into a list of (from, to) tuples.

    Format: ``"from1:to1,from2:to2"`` e.g. ``"mitotic:interphase,telophase:interphase"``

    Parameters
    ----------
    transitions_str : str
        Comma-separated ``from:to`` pairs.

    Returns
    -------
    list[tuple[str, str]]
        Parsed transition pairs.
    """
    transitions = []
    for pair in transitions_str.split(","):
        pair = pair.strip()
        if ":" in pair:
            parts = pair.split(":", maxsplit=1)
            from_label = parts[0].strip()
            to_label = parts[1].strip()
            if from_label and to_label:
                transitions.append((from_label, to_label))
    return transitions
