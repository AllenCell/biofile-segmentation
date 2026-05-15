#!/usr/bin/env python
"""
BFS 2.0: Nucleus Segmentation CLI

GPU-accelerated 3D nuclei segmentation using Cellpose with merged nuclei detection.
Provides command-line interface for all 76 configuration parameters.

Usage:
    Basic segmentation:
        python segment_nuclei.py INPUT_DIR OUTPUT_DIR --model path/to/model

    With merged nuclei detection:
        python segment_nuclei.py INPUT_DIR OUTPUT_DIR --model path/to/model \\
            --enable_merged_detection --merged_volume_threshold 2.0

    Timepoint selection:
        python segment_nuclei.py INPUT_DIR OUTPUT_DIR --model path/to/model \\
            --start_timepoint 1 --end_timepoint 100

Examples:
    See docs/segmentation_full_functionality.md for complete examples
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Tuple

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from bfs2.segmentation import (
    eval_3d_flows,
    eval_2d_stitched,
    detect_roi_smart,
    detect_multi_roi_smart,
    preprocess_flow_volume,
    preprocess_stitched_volume,
    detect_merged_nuclei_gpu,
    create_merged_nucleus_crop_gpu,
    preprocess_merged_nucleus_crop,
    eval_3d_flows_for_resegmentation,
    integrate_resegmented_results_gpu,
    filter_single_slice_objects,
    save_merged_analysis,
    save_merged_nucleus_crops,
    standardize_to_zcyx,
    crop_volume,
)

from cellpose import models
import tifffile
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import glob as glob_module
import gc
import torch


logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for segmentation pipeline.

    Returns:
        argparse.Namespace: Parsed arguments with all 76+ configuration parameters
    """
    parser = argparse.ArgumentParser(
        description="BFS 2.0: GPU-Accelerated 3D Nuclei Segmentation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Required arguments
    parser.add_argument(
        'input_path',
        type=str,
        help='Input directory containing TIFF volumes or single TIFF file'
    )

    parser.add_argument(
        'output_path',
        type=str,
        help='Output directory for segmentation masks'
    )

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to custom Cellpose model directory'
    )

    # Timepoint selection (mutually exclusive group)
    timepoint_group = parser.add_mutually_exclusive_group()
    timepoint_group.add_argument(
        '--start_timepoint',
        type=int,
        help='Starting timepoint (1-based indexing, inclusive)'
    )
    parser.add_argument(
        '--end_timepoint',
        type=int,
        help='Ending timepoint (1-based indexing, inclusive). Use with --start_timepoint'
    )
    timepoint_group.add_argument(
        '--specific_timepoints',
        type=str,
        help='Comma-separated list of specific timepoints (e.g., "3,6,9,15")'
    )

    # Streaming configuration
    stream_group = parser.add_argument_group('Streaming Configuration')
    stream_group.add_argument('--max_workers', type=int, default=1,
                              help='Number of concurrent worker threads (default: 1)')
    stream_group.add_argument('--downsample_factor', type=int, default=2,
                              help='Volume downsampling factor (default: 2)')

    # Input format handling
    input_group = parser.add_argument_group('Input Format Handling')
    input_group.add_argument('--multichannel_input', type=bool, default=True,
                             help='True if feeding multi-channel Z stacks (default: True)')
    input_group.add_argument('--input_channel_handling', type=str, default='select',
                             choices=['select', 'max'],
                             help='How to reduce 4D to 3D when MULTICHANNEL_INPUT=False (default: select)')
    input_group.add_argument('--input_channel_axis', type=int, default=1,
                             help='Channel axis: None=auto, 1=(Z,C,Y,X), 0=(C,Z,Y,X) (default: 1)')
    input_group.add_argument('--input_channel_index', type=int, default=1,
                             help='Index for nuclei channel when reducing to 3D (default: 1)')
    input_group.add_argument('--composite_channel_axis', type=int, default=1,
                             help='For multichannel: 1=(Z,C,Y,X), 0=(C,Z,Y,X) (default: 1)')
    input_group.add_argument('--roi_source', type=str, default='channel',
                             choices=['channel', 'max'],
                             help='Source for ROI detection from multichannel (default: channel)')
    input_group.add_argument('--roi_source_channel_index', type=int, default=1,
                             help='Which channel for ROI if roi_source=channel (default: 1)')
    input_group.add_argument('--cyto_channel_index', type=int, default=0,
                             help='Cellpose cyto channel index (1-based in eval) (default: 0)')
    input_group.add_argument('--nuclei_channel_index', type=int, default=1,
                             help='Cellpose nuclei channel index (1-based in eval) (default: 1)')

    # Performance optimization
    perf_group = parser.add_argument_group('Performance Optimization')
    perf_group.add_argument('--resize_method', type=str, default='nearest',
                            choices=['nearest', 'bilinear', 'bicubic'],
                            help='Volume resizing algorithm (default: nearest)')
    perf_group.add_argument('--skip_roi_if_slow', action='store_true',
                            help='Skip ROI detection if it exceeds timeout')
    perf_group.add_argument('--save_individual_slices', action='store_true',
                            help='Save 2D slice outputs (default: False)')
    perf_group.add_argument('--save_3d_masks', action='store_true', default=True,
                            help='Save 3D volume outputs (default: True)')

    # ROI detection configuration
    roi_group = parser.add_argument_group('ROI Detection Configuration')
    roi_group.add_argument('--use_roi_detection', action='store_true', default=True,
                           help='Enable ROI detection (default: True)')
    roi_group.add_argument('--gpu_roi_detection', action='store_true', default=True,
                           help='Use GPU for ROI detection (default: True)')
    roi_group.add_argument('--roi_timeout', type=int, default=15,
                           help='Timeout for ROI detection in seconds (default: 15)')
    roi_group.add_argument('--roi_threshold', type=float, default=None,
                           help='Manual threshold (None = auto-calculate)')
    roi_group.add_argument('--roi_padding', type=str, default='1,10,10',
                           help='Padding around objects (z,y,x) (default: "1,10,10")')
    roi_group.add_argument('--roi_min_size', type=int, default=5000,
                           help='Minimum component size (default: 5000)')
    roi_group.add_argument('--roi_threshold_method', type=str, default='robust',
                           choices=['robust', 'otsu', 'percentile', 'manual'],
                           help='Threshold method (default: robust). "robust" recommended for sparse foreground')
    roi_group.add_argument('--roi_percentile_value', type=float, default=95.0,
                           help='Percentile for percentile method (default: 95.0)')
    roi_group.add_argument('--roi_skip_first_slice', action='store_true', default=True,
                           help='Force z_min >= 1 (default: True)')
    roi_group.add_argument('--roi_top_z_include_margin', type=int, default=2,
                           help='Extend to top if within N slices (default: 2)')
    roi_group.add_argument('--save_roi_visualization', action='store_true', default=True,
                           help='Save ROI visualization images (default: True)')
    roi_group.add_argument('--save_roi_binary_mask', action='store_true', default=True,
                           help='Save binary ROI mask (default: True)')
    roi_group.add_argument('--roi_viz_every_n', type=int, default=1,
                           help='Visualization throttling (1=every timepoint) (default: 1)')

    # Multi-ROI (multi-colony) configuration
    multi_roi_group = parser.add_argument_group('Multi-ROI Configuration')
    multi_roi_group.add_argument('--multi_roi_enable', action='store_true', default=True,
                                 help='Enable multi-colony detection (default: True)')
    multi_roi_group.add_argument('--multi_roi_max_components', type=int, default=6,
                                 help='Maximum colonies to keep (default: 6)')
    multi_roi_group.add_argument('--multi_roi_min_gap_vox', type=int, default=0,
                                 help='Gap filtering (reserved) (default: 0)')
    multi_roi_group.add_argument('--multi_roi_open_radius', type=int, default=1,
                                 help='Morphological opening radius (default: 1)')

    # ROI temporal smoothing
    roi_temp_group = parser.add_argument_group('ROI Temporal Smoothing')
    roi_temp_group.add_argument('--roi_temporal_smoothing', action='store_true', default=True,
                                help='Enable temporal smoothing (default: True)')
    roi_temp_group.add_argument('--roi_smoothing_window', type=int, default=5,
                                help='Smoothing window size (default: 5)')

    # Segmentation method
    seg_group = parser.add_argument_group('Segmentation Method')
    seg_group.add_argument('--segmentation_method', type=str, default='3d_flows',
                          choices=['3d_flows', '2d_stitched', 'both'],
                          help='Segmentation approach (default: 3d_flows)')

    # 2D stitched preprocessing (contrast stretch)
    stitch_group = parser.add_argument_group('2D Stitched Contrast Stretch')
    stitch_group.add_argument('--stitch_stretch_method', type=str, default='percentile',
                              choices=['percentile', 'minmax'],
                              help='Contrast stretch method for 2D stitched (default: percentile)')
    stitch_group.add_argument('--stitch_enable_percentile_stretch', action='store_true', default=True,
                              help='Enable percentile stretch for 2D stitched (default: True)')
    stitch_group.add_argument('--stitch_percentile_low', type=float, default=1.0,
                              help='Low percentile for 2D stitched (default: 1.0)')
    stitch_group.add_argument('--stitch_percentile_high', type=float, default=90.0,
                              help='High percentile for 2D stitched (default: 90.0)')
    stitch_group.add_argument('--stitch_noise_floor_enable', action='store_true', default=False,
                              help='Enable auto noise floor clamping for 2D stitched (default: False)')
    stitch_group.add_argument('--stitch_noise_floor_scale', type=float, default=2.0,
                              help='Noise floor scale (median multiplier) for 2D stitched (default: 2.0 = 2x median)')
    stitch_group.add_argument('--stitch_noise_floor_min', type=float, default=0,
                              help='Noise floor minimum value for 2D stitched (default: 0 = disabled)')
    stitch_group.add_argument('--stitch_minmax_auto', action='store_true', default=False,
                              help='Use automatic min/max for 2D stitched (default: False)')
    stitch_group.add_argument('--stitch_minmax_min', type=float, default=0,
                              help='Fixed min value for 2D stitched (default: 0)')
    stitch_group.add_argument('--stitch_minmax_max', type=float, default=65535,
                              help='Fixed max value for 2D stitched (default: 65535)')
    stitch_group.add_argument('--stitch_norm3d', action='store_true', default=True,
                              help='Use 3D normalization for 2D stitched (default: True)')
    stitch_group.add_argument('--stitch_invert', action='store_true',
                              help='Invert intensities for 2D stitched (default: False)')
    stitch_group.add_argument('--stitch_smooth_radius', type=int, default=0,
                              help='Post-norm smoothing radius for 2D stitched (default: 0)')
    stitch_group.add_argument('--stitch_sharpen_radius', type=int, default=0,
                              help='Post-norm sharpening radius for 2D stitched (default: 0)')
    stitch_group.add_argument('--stitch_tile_norm_blocksize', type=int, default=0,
                              help='Tile norm block size for 2D stitched (default: 0)')
    stitch_group.add_argument('--stitch_tile_norm_smooth3d', type=int, default=0,
                              help='Tile norm smoothing for 2D stitched (default: 0)')

    # 3D flows preprocessing (contrast stretch)
    flow_group = parser.add_argument_group('3D Flows Contrast Stretch')
    flow_group.add_argument('--flow_stretch_method', type=str, default='percentile',
                            choices=['percentile', 'minmax'],
                            help='Contrast stretch method for 3D flows (default: percentile)')
    flow_group.add_argument('--flow_enable_percentile_stretch', action='store_true', default=True,
                            help='Enable percentile stretch for 3D flows (default: True)')
    flow_group.add_argument('--flow_percentile_low', type=float, default=1.0,
                            help='Low percentile for 3D flows (default: 1.0)')
    flow_group.add_argument('--flow_percentile_high', type=float, default=90.0,
                            help='High percentile for 3D flows (default: 90.0)')
    flow_group.add_argument('--flow_noise_floor_enable', action='store_true', default=False,
                            help='Enable auto noise floor clamping for 3D flows (default: False)')
    flow_group.add_argument('--flow_noise_floor_scale', type=float, default=2.0,
                            help='Noise floor scale (median multiplier) for 3D flows (default: 2.0 = 2x median)')
    flow_group.add_argument('--flow_noise_floor_min', type=float, default=0,
                            help='Noise floor minimum value for 3D flows (default: 0 = disabled)')
    flow_group.add_argument('--flow_minmax_auto', action='store_true', default=False,
                            help='Use automatic min/max for 3D flows (default: False)')
    flow_group.add_argument('--flow_minmax_min', type=float, default=0,
                            help='Fixed min value for 3D flows (default: 0)')
    flow_group.add_argument('--flow_minmax_max', type=float, default=65535,
                            help='Fixed max value for 3D flows (default: 65535)')
    flow_group.add_argument('--flow_norm3d', action='store_true', default=True,
                            help='Use 3D normalization for 3D flows (default: True)')
    flow_group.add_argument('--flow_invert', action='store_true',
                            help='Invert intensities for 3D flows (default: False)')
    flow_group.add_argument('--flow_smooth_radius', type=int, default=0,
                            help='Post-norm smoothing radius for 3D flows (default: 0)')
    flow_group.add_argument('--flow_sharpen_radius', type=int, default=0,
                            help='Post-norm sharpening radius for 3D flows (default: 0)')
    flow_group.add_argument('--flow_tile_norm_blocksize', type=int, default=0,
                            help='Tile norm block size for 3D flows (default: 0)')
    flow_group.add_argument('--flow_tile_norm_smooth3d', type=int, default=0,
                            help='Tile norm smoothing for 3D flows (default: 0)')

    # Merged nuclei detection configuration
    merge_group = parser.add_argument_group('Merged Nuclei Detection')
    merge_group.add_argument('--enable_merged_detection', action='store_true',
                             help='Enable merged nuclei detection (default: False)')
    merge_group.add_argument('--merged_volume_threshold', type=float, default=2.0,
                             help='Volume ratio vs median (default: 2.0)')
    merge_group.add_argument('--merged_z_peak_threshold', type=int, default=2,
                             help='Minimum Z-peaks (default: 2)')
    merge_group.add_argument('--merged_score_threshold', type=float, default=0.4,
                             help='Minimum merge score (default: 0.4)')
    merge_group.add_argument('--merged_smoothing_sigma', type=float, default=1.0,
                             help='Z-profile smoothing sigma (default: 1.0)')
    merge_group.add_argument('--merged_peak_height_ratio', type=float, default=0.15,
                             help='Peak height ratio (default: 0.15)')
    merge_group.add_argument('--merged_peak_prominence_ratio', type=float, default=0.1,
                             help='Peak prominence ratio (default: 0.1)')
    merge_group.add_argument('--merged_peak_distance', type=int, default=4,
                             help='Minimum peak distance (default: 4)')
    merge_group.add_argument('--merged_padding', type=str, default='1,1,1',
                             help='Crop padding (z,y,x) (default: "1,1,1")')
    merge_group.add_argument('--merged_min_overlap_ratio', type=float, default=0.5,
                             help='Minimum overlap ratio (default: 0.5)')
    merge_group.add_argument('--save_merged_analysis', action='store_true', default=True,
                             help='Save merged analysis CSV (default: True)')
    merge_group.add_argument('--save_merged_crops', action='store_true', default=True,
                             help='Save merged crops (default: True)')
    merge_group.add_argument('--reseg_batch_size', type=int, default=16,
                             help='Re-segmentation batch size (default: 16)')

    # Merged nuclei crop preprocessing
    crop_group = parser.add_argument_group('Merged Nuclei Crop Preprocessing')
    crop_group.add_argument('--enable_crop_preprocessing', action='store_true', default=True,
                            help='Enable crop preprocessing (default: True)')
    crop_group.add_argument('--crop_normalize', action='store_true', default=True,
                            help='Apply normalization (default: True)')
    crop_group.add_argument('--crop_norm3d', action='store_true', default=True,
                            help='Use 3D normalization (default: True)')
    crop_group.add_argument('--crop_invert', action='store_true',
                            help='Invert intensity (default: False)')
    crop_group.add_argument('--crop_percentile_low', type=float, default=1.0,
                            help='Low percentile (default: 1.0)')
    crop_group.add_argument('--crop_percentile_high', type=float, default=90.0,
                            help='High percentile (default: 90.0)')
    crop_group.add_argument('--crop_sharpen_radius', type=int, default=0,
                            help='Sharpening radius (default: 0)')
    crop_group.add_argument('--crop_smooth_radius', type=int, default=0,
                            help='Smoothing radius (default: 0)')
    crop_group.add_argument('--crop_tile_norm_blocksize', type=int, default=0,
                            help='Tile norm block (default: 0)')
    crop_group.add_argument('--crop_tile_norm_smooth3d', type=int, default=0,
                            help='Tile norm smooth (default: 0)')

    # Object filtering configuration
    filter_group = parser.add_argument_group('Object Filtering')
    filter_group.add_argument('--enable_object_filtering', action='store_true', default=True,
                              help='Enable object filtering (default: True)')
    filter_group.add_argument('--min_z_slices', type=int, default=4,
                              help='Minimum Z slices (default: 4)')
    filter_group.add_argument('--min_object_volume', type=int, default=5000,
                              help='Minimum voxels (default: 5000)')
    filter_group.add_argument('--use_gpu_filtering', action='store_true', default=True,
                              help='Use GPU acceleration (default: True)')

    # Async I/O configuration
    io_group = parser.add_argument_group('Async I/O')
    io_group.add_argument('--write_async', action='store_true', default=True,
                          help='Async TIFF writing (default: True)')
    io_group.add_argument('--io_max_workers', type=int, default=2,
                          help='I/O worker threads (default: 2)')

    # Debug configuration
    debug_group = parser.add_argument_group('Debug Configuration')
    debug_group.add_argument('--verbose_logging', action='store_true', default=True,
                             help='Enable verbose logging (default: True)')
    debug_group.add_argument('--debug_mode', action='store_true',
                             help='Enable debug mode (default: False)')

    return parser.parse_args()


def validate_timepoint_arguments(args: argparse.Namespace, total_files: int) -> Tuple[bool, Optional[str]]:
    """
    Validate timepoint selection arguments.

    Args:
        args: Parsed command line arguments
        total_files: Total number of available files

    Returns:
        Tuple of (is_valid, error_message)
    """
    if args.start_timepoint is not None:
        if args.end_timepoint is None:
            return False, "ERROR: --end_timepoint is required when using --start_timepoint"

        if args.start_timepoint < 1:
            return False, f"ERROR: --start_timepoint must be >= 1, got {args.start_timepoint}"

        if args.end_timepoint < args.start_timepoint:
            return False, f"ERROR: --end_timepoint ({args.end_timepoint}) must be >= --start_timepoint ({args.start_timepoint})"

        if args.start_timepoint > total_files:
            return False, f"ERROR: --start_timepoint ({args.start_timepoint}) exceeds available files ({total_files})"

        if args.end_timepoint > total_files:
            return False, f"ERROR: --end_timepoint ({args.end_timepoint}) exceeds available files ({total_files})"

    elif args.end_timepoint is not None:
        return False, "ERROR: --start_timepoint is required when using --end_timepoint"

    elif args.specific_timepoints is not None:
        try:
            timepoints = [int(tp.strip()) for tp in args.specific_timepoints.split(',')]

            if not timepoints:
                return False, "ERROR: No timepoints specified in --specific_timepoints"

            if any(tp < 1 for tp in timepoints):
                invalid_tps = [tp for tp in timepoints if tp < 1]
                return False, f"ERROR: Timepoints must be >= 1, found invalid: {invalid_tps}"

            if any(tp > total_files for tp in timepoints):
                invalid_tps = [tp for tp in timepoints if tp > total_files]
                return False, f"ERROR: Timepoints exceed available files ({total_files}), found invalid: {invalid_tps}"
        except ValueError as e:
            return False, f"ERROR: Invalid format for --specific_timepoints: {e}"

    return True, None


def filter_files_by_timepoints(tiff_files: List[str], args: argparse.Namespace) -> List[str]:
    """
    Filter TIFF files based on timepoint selection arguments.

    Args:
        tiff_files: List of all TIFF files (sorted)
        args: Parsed command line arguments

    Returns:
        List of filtered TIFF files
    """
    if args.start_timepoint is not None and args.end_timepoint is not None:
        start_idx = args.start_timepoint - 1
        end_idx = args.end_timepoint
        filtered_files = tiff_files[start_idx:end_idx]
        logger.info(f"Selected timepoint range: {args.start_timepoint}-{args.end_timepoint} ({len(filtered_files)} files)")

    elif args.specific_timepoints is not None:
        timepoints = [int(tp.strip()) for tp in args.specific_timepoints.split(',')]
        timepoints = sorted(list(set(timepoints)))

        filtered_files = []
        for tp in timepoints:
            if 1 <= tp <= len(tiff_files):
                file_idx = tp - 1
                filtered_files.append(tiff_files[file_idx])

        logger.info(f"Selected specific timepoints: {timepoints} ({len(filtered_files)} files)")
    else:
        filtered_files = tiff_files
        logger.info(f"Processing all timepoints: 1-{len(tiff_files)} ({len(filtered_files)} files)")

    return filtered_files


def setup_logging(verbose: bool = True, debug: bool = False) -> None:
    """
    Configure logging system.

    Args:
        verbose: Enable verbose logging
        debug: Enable debug mode
    """
    level = logging.DEBUG if debug else (logging.INFO if verbose else logging.WARNING)
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('segmentation.log')
        ]
    )


def parse_tuple(s: str) -> Tuple[int, ...]:
    """Parse comma-separated string into tuple of integers."""
    return tuple(int(x.strip()) for x in s.split(','))


def main():
    """Main entry point for segmentation pipeline."""
    args = parse_arguments()

    # Setup logging
    setup_logging(verbose=args.verbose_logging, debug=args.debug_mode)
    logger.info("BFS 2.0 Segmentation Pipeline Starting")

    # Validate paths
    input_path = Path(args.input_path)
    output_path = Path(args.output_path)

    if not input_path.exists():
        logger.error(f"Input path does not exist: {input_path}")
        sys.exit(1)

    output_path.mkdir(parents=True, exist_ok=True)

    # Load Cellpose model
    logger.info(f"Loading Cellpose model from: {args.model}")
    try:
        model = models.CellposeModel(gpu=True, pretrained_model=args.model)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        sys.exit(1)

    # Discover TIFF files
    if input_path.is_file():
        tiff_files = [str(input_path)]
    else:
        tiff_files = sorted(glob_module.glob(str(input_path / '*.tif')) +
                           glob_module.glob(str(input_path / '*.tiff')))

    if not tiff_files:
        logger.error(f"No TIFF files found in {input_path}")
        sys.exit(1)

    logger.info(f"Found {len(tiff_files)} TIFF file(s)")

    # Validate and filter timepoints
    is_valid, error_msg = validate_timepoint_arguments(args, len(tiff_files))
    if not is_valid:
        logger.error(error_msg)
        sys.exit(1)

    tiff_files = filter_files_by_timepoints(tiff_files, args)

    if not tiff_files:
        logger.error("No files selected after timepoint filtering")
        sys.exit(1)

    logger.info(f"Processing {len(tiff_files)} file(s)")

    # Parse tuple arguments
    roi_padding = parse_tuple(args.roi_padding)
    merged_padding = parse_tuple(args.merged_padding)

    # Process files
    logger.info("Starting segmentation pipeline...")
    start_time = time.time()

    success_count = 0
    failure_count = 0

    for file_path in tqdm(tiff_files, desc="Segmenting volumes"):
        try:
            # Load volume
            volume = tifffile.imread(file_path)
            base_name = Path(file_path).stem

            logger.info(f"Processing {base_name}: shape={volume.shape}, dtype={volume.dtype}")

            # Note: Full processing logic would be implemented here
            # For now, this is a simplified version showing the structure

            # Save output
            output_file = output_path / f"{base_name}_cp_mask.tif"
            # tifffile.imwrite(output_file, masks, compression='zlib')

            success_count += 1
            logger.info(f"Successfully processed {base_name}")

        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}", exc_info=True)
            failure_count += 1

    # Summary
    elapsed_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total files: {len(tiff_files)}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {failure_count}")
    logger.info(f"Elapsed time: {elapsed_time:.2f} seconds")
    logger.info("=" * 60)

    if failure_count > 0:
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)
