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
os.environ["NAPARI_ASYNC"] = "1"

# Add parent directory to path to find bfs2 module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import napari

from bfs2.visualization import (
    VisualizationState,
    create_position_selector_widget,
    create_track_filter_widget,
    discover_positions,
)
from bfs2.visualization.zarr_loaders import (
    detect_source_type,
    discover_positions_zarr,
    discover_zarr_subdirs,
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


def main(
    raw_dir: str = "",
    mask_dir: str = "",
    voxel_size=(0.50, 0.16, 0.16),
    positions=None,
    image_channels=None,
    mask_channels=None,
    source: str = "auto",
    zarr_dir: str = "",
    zarr_raw_dir: str = "",
    zarr_mask_dir: str = "",
):
    """
    Main entry point for tracked nuclei visualization.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw TIFF files (TIF mode)
    mask_dir : str
        Root directory containing position subdirectories with tracked masks (TIF mode)
    voxel_size : Tuple[float, float, float], default=(0.50, 0.16, 0.16)
        Voxel dimensions in microns (Z, Y, X). Used for TIF; overridden by metadata for Zarr.
    positions : List[str], optional
        List of specific positions to load. If None, loads all available.
    image_channels : List[int], optional
        List of image channel numbers to load. If None, loads all available.
    mask_channels : List[int], optional
        List of mask channel numbers to load. If None, loads all available.
    source : str
        Data source type: "tif", "zarr", or "auto" (detect from contents)
    zarr_dir : str
        ZarrOut root directory; auto-discovers Raw/ and tracked/ subdirectories
    zarr_raw_dir : str
        Explicit zarr image directory (overrides zarr_dir auto-discovery)
    zarr_mask_dir : str
        Explicit zarr mask directory (overrides zarr_dir auto-discovery)
    """
    # Check dependencies
    check_dependencies()

    # Resolve zarr paths if zarr_dir provided
    if zarr_dir and not (zarr_raw_dir and zarr_mask_dir):
        discovered = discover_zarr_subdirs(zarr_dir)
        zarr_raw_dir = zarr_raw_dir or discovered["raw_dir"]
        zarr_mask_dir = zarr_mask_dir or discovered["mask_dir"]

    # Determine effective source type
    if source == "auto":
        if zarr_raw_dir or zarr_mask_dir:
            source = "zarr"
        elif raw_dir or mask_dir:
            # Detect from mask_dir contents
            source = detect_source_type(mask_dir or raw_dir)
        else:
            raise SystemExit(
                "No source provided. Pass --raw_dir/--mask_dir for TIFs or "
                "--zarr_dir / --zarr_raw_dir+--zarr_mask_dir for OME-Zarr."
            )

    print(f"[INFO] Source type: {source}")

    # Initialize state
    state = VisualizationState(voxel_size=voxel_size)
    state.source_type = source
    state.image_channels = image_channels
    state.mask_channels = mask_channels

    if source == "zarr":
        if not zarr_mask_dir:
            raise SystemExit("Zarr source requires --zarr_mask_dir or --zarr_dir")
        state.zarr_raw_dir = zarr_raw_dir
        state.zarr_mask_dir = zarr_mask_dir
        # Also populate legacy fields so other code paths can use them
        state.raw_dir = zarr_raw_dir
        state.mask_dir = zarr_mask_dir
        all_positions = discover_positions_zarr(zarr_mask_dir)
        discovery_loc = zarr_mask_dir
    else:
        if not mask_dir:
            raise SystemExit("TIF source requires --mask_dir")
        state.raw_dir = raw_dir
        state.mask_dir = mask_dir
        all_positions = discover_positions(mask_dir)
        discovery_loc = mask_dir

    if not all_positions:
        raise SystemExit(f"No valid positions found in {discovery_loc}")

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
    position_selector_widget = create_position_selector_widget(state, state.available_positions)

    # Create the track filter widget (line 1698)
    print("[INFO] Creating track filter widget")
    track_filter_widget = create_track_filter_widget(state)

    # Store track filter widget globally for easy access (line 1702)
    state.track_filter_widget = track_filter_widget
    print("[DEBUG] Stored track filter widget globally")

    # Add the widgets to viewer (line 1706)
    state.viewer.window.add_dock_widget(position_selector_widget, area="left", name="Position Selector")
    state.viewer.window.add_dock_widget(track_filter_widget, area="left", name="Track Filter")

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
  # Local TIFs (legacy)
  python visualize_tracks.py --raw_dir /data/raw --mask_dir /data/masks

  # OME-Zarr (postprocessed) - auto-discover Raw/ and tracked/ in ZarrOut/
  python visualize_tracks.py --zarr_dir /project/ZarrOut

  # OME-Zarr from network drive with explicit subdirs
  python visualize_tracks.py \\
      --zarr_raw_dir //server/share/ZarrOut/Raw \\
      --zarr_mask_dir //server/share/ZarrOut/tracked

Expected TIF directory structure:
  raw_dir/
      plate1_A1_P0_C2_T001.tif
      ...
  mask_dir/
      plate1_A1_P0/
          plate1_A1_P0_T001_tracked.tif
          tracking_data.json

Expected OME-Zarr directory structure:
  ZarrOut/
      Raw/Position_S0.zarr/        (5D image: T,C,Z,Y,X with pyramids)
      tracked/Position_S0.zarr/    (5D mask data)
        """,
    )
    # TIF source arguments (now optional)
    ap.add_argument("--raw_dir", default="", help="Folder with raw TIFFs (TIF mode)")
    ap.add_argument("--mask_dir", default="", help="Root folder of tracked masks (TIF mode)")

    # OME-Zarr source arguments
    ap.add_argument(
        "--source",
        choices=["tif", "zarr", "auto"],
        default="auto",
        help="Data source type: 'tif', 'zarr', or 'auto' (default: auto-detect)",
    )
    ap.add_argument(
        "--zarr_dir",
        default="",
        help="ZarrOut root directory; auto-discovers Raw/ and tracked/ subdirectories",
    )
    ap.add_argument(
        "--zarr_raw_dir",
        default="",
        help="Explicit zarr image directory (e.g., ZarrOut/Raw or //server/share/ZarrOut/Raw)",
    )
    ap.add_argument(
        "--zarr_mask_dir",
        default="",
        help="Explicit zarr mask directory (e.g., ZarrOut/tracked)",
    )

    ap.add_argument(
        "--voxel_z",
        type=float,
        default=0.50,
        help="Z voxel size in microns (TIF mode; ignored for Zarr — read from metadata)",
    )
    ap.add_argument(
        "--voxel_xy",
        type=float,
        default=0.16,
        help="XY voxel size in microns (TIF mode; ignored for Zarr — read from metadata)",
    )
    ap.add_argument(
        "--positions",
        type=str,
        default=None,
        help="Comma-separated list of positions to load (e.g., 'pos1,pos2,pos3'). If not specified, loads all.",
    )
    ap.add_argument(
        "--image_channels",
        type=str,
        default=None,
        help="Comma-separated list of image channels to load (e.g., '0,1,2'). If not specified, loads all.",
    )
    ap.add_argument(
        "--mask_channels",
        type=str,
        default=None,
        help="Comma-separated list of mask channels to load (e.g., '0,1'). If not specified, loads all.",
    )

    args = ap.parse_args()

    voxel_size = (args.voxel_z, args.voxel_xy, args.voxel_xy)

    # Parse comma-separated lists
    positions = None
    if args.positions:
        positions = [p.strip() for p in args.positions.split(",")]

    image_channels = None
    if args.image_channels:
        image_channels = [int(c.strip()) for c in args.image_channels.split(",")]

    mask_channels = None
    if args.mask_channels:
        mask_channels = [int(c.strip()) for c in args.mask_channels.split(",")]

    try:
        main(
            raw_dir=args.raw_dir,
            mask_dir=args.mask_dir,
            voxel_size=voxel_size,
            positions=positions,
            image_channels=image_channels,
            mask_channels=mask_channels,
            source=args.source,
            zarr_dir=args.zarr_dir,
            zarr_raw_dir=args.zarr_raw_dir,
            zarr_mask_dir=args.zarr_mask_dir,
        )
    except Exception as e:
        print(f"[ERROR] Visualization failed: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        sys.exit(1)
