#!/usr/bin/env python3
"""Backward-compatible CLI wrapper for BFS 2.0 nucleus tracking.

This script provides the same command-line interface as the original
track_pre_segmented_masks_gpu_optimized_async_9.py but uses the refactored
bfs2.tracking module internally.

NOTE: Full implementation requires additional helper functions from original script
for file parsing, search radius estimation, and position processing. This is a
template showing the structure. See original script lines 2095-2944 for complete
implementation details.

Usage:
    python track_nuclei.py --input_path "path/to/masks" --output_path "path/to/output" --search_radius auto

For full CLI arguments, see docstring in original script or run with --help.
"""

import sys
import os
import logging

# Add parent directory to path for bfs2 imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from bfs2.tracking import NucleusTracker, extract_nuclei_from_mask, run_post_filter

logger = logging.getLogger(__name__)


def main(
    input_path: str,
    output_path: str,
    tracking_method: str = "hybrid",
    search_radius: str | float = 'auto',
    tracking_cost_weights: list | None = None,
    mitosis_detection: bool = True,
    gap_closing: bool = True,
    max_gap_length: int = 3,
    min_track_length: int = 2,
    save_tracking_visualization: bool = True,
    save_tracking_data: bool = True,
    save_tracking_csv: bool = True,
    max_workers: int = 4,
    verbose_logging: bool = True,
    debug_mode: bool = True,
    start_timepoint: int | None = None,
    end_timepoint: int | None = None,
    global_window: int = 0,
    max_jump_factor: float = 1.8,
    max_z_step: float | None = None,
    z_scale: float = 1.0,
    dist_weight_in_cost: float = 0.02,
    split_on_outlier_step: bool = False,
    outlier_k_sigma: float = 4.0,
    post_filter: bool = False,
    post_filter_batch_size: int = 1000,
    post_filter_min_track_len: int = 3,
    post_filter_early_tp: int = 10,
    post_filter_max_dpf: float = 30.0,
    post_filter_max_total: float = 150.0,
    post_filter_max_area_cv: float = 0.5,
    post_filter_max_disp_cv: float = 2.5
):
    """Main tracking function (backward-compatible CLI).

    IMPLEMENTATION NOTE:
    Full implementation requires porting additional helper functions from original:
    - parse_filename() (lines 2095-2154)
    - group_files_by_position_and_channel() (lines 2156-2177)
    - extract_timepoint_from_filename() (lines 2179-2194)
    - load_single_mask() (lines 2272-2287)
    - estimate_search_radius() (lines 2571-2595)
    - process_position_group() (lines 2289-2570)

    These functions handle file discovery, grouping, and parallel processing.
    The core tracking logic is now in bfs2.tracking module.

    Parameters
    ----------
    input_path : str
        Path to directory containing *_cp_mask_stitched.tif files.
    output_path : str
        Output directory for tracked masks and data.
    ... (all other parameters as in original script)
    """
    print(f"BFS 2.0 Nucleus Tracking (Refactored)")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print("\nNOTE: This is a template CLI wrapper.")
    print("Full implementation requires porting file parsing and processing")
    print("functions from original script (see module docstring).")
    print("\nCore tracking functionality is available in bfs2.tracking module:")
    print("  from bfs2.tracking import NucleusTracker, extract_nuclei_from_mask")
    print("\nFor full backward-compatible CLI, integrate helper functions from:")
    print("  original_scripts/track_pre_segmented_masks_gpu_optimized_async_9.py")
    print("  lines 2095-2944")

    return 0


if __name__ == "__main__":
    try:
        import fire
        fire.Fire(main)
    except ImportError:
        print("Error: fire library not found. Install with: pip install fire")
        sys.exit(1)
