#!/usr/bin/env python
"""
Visualize tracked nuclei in Napari with position selector and track filtering.

Command-line interface for loading raw 3D TIFF stacks and their Cellpose-tracked
masks into Napari. Uses Dask lazy loading to minimize memory usage and provides
interactive widgets for exploring multi-position datasets.

Every selected position gets three layers:
    - Image      : raw intensity (T, Z, Y, X) - loaded lazily via Dask
    - Labels     : tracked mask (track-IDs as ints) - loaded lazily via Dask
    - Tracks     : centroid lines (track_id, T, Z, Y, X)

Hard-coded voxel size: Z = 0.50 µm, Y = X = 0.16 µm

Usage
-----
Basic usage::

    python visualize_tracks.py --raw_dir /path/to/raw --mask_dir /path/to/masks

Expected directory structure::

    raw_dir/
        <pos>_C2_T001.tif
        <pos>_C2_T002.tif
        ...

    mask_dir/
        <pos>/
            <pos>_T001_tracked.tif
            <pos>_T002_tracked.tif
            ...
            tracking_data.json

where <pos> is the plate+well+position string (e.g., "3500006851_B3_P0")

Features
--------
- Lazy loading with Dask for instant startup on large datasets
- Position selector widget for multi-FOV experiments
- Track filter widget for viewing individual tracks
- Automatic color synchronization between labels and tracks
- 3D/2D toggle support (Ctrl+Y)
- Compatible with napari-arboretum for lineage tree visualization

Original Implementation
-----------------------
Refactored from: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Original lines: 1661-1736
"""

import argparse
import os
import sys
from pathlib import Path

# Enable napari async mode for proper slicing of 4D Dask arrays in 3D view
# See napari issue #7407 - the bug occurs with async DISABLED (default)
# With async enabled, 3D slicing happens correctly in the background
os.environ['NAPARI_ASYNC'] = '1'

# Add parent directory to path to find bfs2 module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import napari

from bfs2.visualization import (
    VisualizationState,
    create_position_selector_widget,
    create_track_filter_widget,
    discover_positions,
)


def check_dependencies():
    """
    Check for optional dependencies and provide recommendations.

    Notes
    -----
    Original function at line 1661
    """
    try:
        import importlib.util
        if importlib.util.find_spec("dask_image") is not None:
            print("[INFO] dask_image available - using optimized loading")
            return True
        raise ImportError("dask_image not found")
    except ImportError:
        print("[WARN] dask_image not installed. For better performance, install with:")
        print("      conda install -c conda-forge dask-image")
        print("      Using fallback manual loading...")
        return False


def main(raw_dir: str, mask_dir: str, voxel_size=(0.50, 0.16, 0.16),
         positions=None, image_channels=None, mask_channels=None):
    """
    Main entry point for tracked nuclei visualization.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw TIFF files
    mask_dir : str
        Root directory containing position subdirectories with tracked masks
    voxel_size : Tuple[float, float, float], default=(0.50, 0.16, 0.16)
        Voxel dimensions in microns (Z, Y, X)
    positions : List[str], optional
        List of specific positions to load. If None, loads all available.
    image_channels : List[int], optional
        List of image channel numbers to load. If None, loads all available.
    mask_channels : List[int], optional
        List of mask channel numbers to load. If None, loads all available.

    Notes
    -----
    Original function: main() at line 1673
    """
    # Check dependencies
    check_dependencies()

    # Initialize state (line 1679)
    state = VisualizationState(voxel_size=voxel_size)
    state.raw_dir = raw_dir
    state.mask_dir = mask_dir
    state.image_channels = image_channels
    state.mask_channels = mask_channels

    # Discover available positions (line 1683)
    all_positions = discover_positions(mask_dir)

    if not all_positions:
        raise SystemExit(f"No valid positions found in {mask_dir}")

    # Filter to selected positions if specified
    if positions:
        state.available_positions = [p for p in positions if p in all_positions]
        if not state.available_positions:
            raise SystemExit(f"None of the specified positions found in {mask_dir}")
        print(f"[INFO] Filtered to {len(state.available_positions)} selected position(s)")
    else:
        state.available_positions = all_positions

    print(f"[INFO] Found {len(state.available_positions)} positions: {state.available_positions}")

    # Create viewer first (line 1691)
    state.viewer = napari.Viewer(title="Tracked nuclei viewer - Position Selector")

    # Create the position selector widget (line 1694)
    print(f"[INFO] Creating position selector widget with {len(state.available_positions)} positions")
    position_selector_widget = create_position_selector_widget(
        state, state.available_positions
    )

    # Create the track filter widget (line 1698)
    print("[INFO] Creating track filter widget")
    track_filter_widget = create_track_filter_widget(state)

    # Store track filter widget globally for easy access (line 1702)
    state.track_filter_widget = track_filter_widget
    print("[DEBUG] Stored track filter widget globally")

    # Add the widgets to viewer (line 1706)
    state.viewer.window.add_dock_widget(
        position_selector_widget, area='left', name='Position Selector'
    )
    state.viewer.window.add_dock_widget(
        track_filter_widget, area='left', name='Track Filter'
    )

    # Verify the widget state (line 1710)
    print(f"[INFO] Widget created with choices: {position_selector_widget.position.choices}")
    print(f"[INFO] Widget default value: {position_selector_widget.position.value}")

    # Load the first position by default (line 1714)
    if state.available_positions:
        print(f"[INFO] Loading default position: {state.available_positions[0]}")
        # Trigger the callback with the default position
        try:
            position_selector_widget()
            print("[DEBUG] Default position loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load default position: {e}")
            import traceback
            traceback.print_exc()

    napari.run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Visualize raw stacks + tracked masks in Napari with position selector.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python visualize_tracks.py --raw_dir /data/raw --mask_dir /data/masks

  python visualize_tracks.py \\
      --raw_dir "D:/Nikon_TrackingDemo/raw" \\
      --mask_dir "D:/Nikon_TrackingDemo/TrackedMasks"

Expected directory structure:
  raw_dir/
      plate1_A1_P0_C2_T001.tif
      plate1_A1_P0_C2_T002.tif
      ...

  mask_dir/
      plate1_A1_P0/
          plate1_A1_P0_T001_tracked.tif
          plate1_A1_P0_T002_tracked.tif
          ...
          tracking_data.json
        """
    )
    ap.add_argument("--raw_dir", required=True, help="Folder with raw TIFFs")
    ap.add_argument("--mask_dir", required=True, help="Root folder of tracked masks")
    ap.add_argument(
        "--voxel_z", type=float, default=0.50,
        help="Z voxel size in microns (default: 0.50)"
    )
    ap.add_argument(
        "--voxel_xy", type=float, default=0.16,
        help="XY voxel size in microns (default: 0.16)"
    )
    ap.add_argument(
        "--positions", type=str, default=None,
        help="Comma-separated list of positions to load (e.g., 'pos1,pos2,pos3'). If not specified, loads all."
    )
    ap.add_argument(
        "--image_channels", type=str, default=None,
        help="Comma-separated list of image channels to load (e.g., '0,1,2'). If not specified, loads all."
    )
    ap.add_argument(
        "--mask_channels", type=str, default=None,
        help="Comma-separated list of mask channels to load (e.g., '0,1'). If not specified, loads all."
    )

    args = ap.parse_args()

    voxel_size = (args.voxel_z, args.voxel_xy, args.voxel_xy)

    # Parse comma-separated lists
    positions = None
    if args.positions:
        positions = [p.strip() for p in args.positions.split(',')]

    image_channels = None
    if args.image_channels:
        image_channels = [int(c.strip()) for c in args.image_channels.split(',')]

    mask_channels = None
    if args.mask_channels:
        mask_channels = [int(c.strip()) for c in args.mask_channels.split(',')]

    try:
        main(args.raw_dir, args.mask_dir, voxel_size, positions, image_channels, mask_channels)
    except Exception as e:
        print(f"[ERROR] Visualization failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
