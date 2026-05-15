#!/usr/bin/env python
"""
Launch Napari annotation tool for cell classification.

Command-line interface for launching Napari with the annotation widget
for interactive cell labeling. Supports custom annotation templates and
integrates with the BFS2 classification pipeline.

Usage
-----
Basic usage::

    python -m bfs2.scripts.launch_annotator --raw_dir /path/to/raw --mask_dir /path/to/masks --annotations_file /path/to/annotations.json

With custom template::

    python -m bfs2.scripts.launch_annotator --raw_dir /path/to/raw --mask_dir /path/to/masks \
        --annotations_file /path/to/annotations.json --template_file /path/to/template.json

With custom classes::

    python -m bfs2.scripts.launch_annotator --raw_dir /path/to/raw --mask_dir /path/to/masks \
        --annotations_file /path/to/annotations.json --classes "healthy,apoptotic,mitotic"

Features
--------
- Position selector widget for multi-FOV experiments
- Track filter widget for viewing individual tracks
- Annotation widget with keyboard shortcuts
- Automatic saving of annotations to JSON
- Custom annotation templates support
"""

import argparse
import os
from pathlib import Path

# Enable napari async mode for proper slicing of 4D Dask arrays in 3D view
os.environ["NAPARI_ASYNC"] = "1"

# napari and bfs2 imports are deferred to main() / __main__ block
# so that import errors are caught by the error handler.


def create_template_from_classes(  # pragma: no cover
    class_names: list[str], class_colors: dict[str, str] | None = None
):
    """Create an AnnotationTemplate from a list of class names.

    Uses only letter keys that DON'T conflict with napari's default shortcuts.
    Reserved by napari: 1-7 (tools), A, B, D, E, F, I, L, M, O, P, R, S, T, U, V, X, Y, Z
    Safe keys: C, G, H, J, K, N, Q, W

    Parameters
    ----------
    class_names : list[str]
        List of class names
    class_colors : dict[str, str], optional
        Mapping of class name to hex color (e.g., {"interphase": "#808080"})
    """
    from bfs2.classification.annotations import AnnotationClass, AnnotationTemplate

    default_colors = [
        "#FF0000",
        "#00FF00",
        "#0000FF",
        "#FFFF00",
        "#FF00FF",
        "#00FFFF",
        "#FFA500",
        "#800080",
        "#008000",
        "#FFC0CB",
    ]

    # Safe keys that don't conflict with napari defaults ('u' is reserved by napari for undo)
    fallback_keys = list("cghjknqw")
    # Keys reserved by napari (don't use as first-letter shortcuts)
    napari_reserved = set("1234567abdefilmoprstuvxyz")
    used_shortcuts = set()

    custom_classes = []
    for i, name in enumerate(class_names):
        # Try to use first letter of class name (only if not reserved)
        first_letter = name[0].lower() if name else None

        # Only use first letter if it's not reserved by napari
        if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
            shortcut = first_letter
        else:
            # Find alternative from fallback keys
            shortcut = None
            for key in fallback_keys:
                if key not in used_shortcuts:
                    shortcut = key
                    break

        if shortcut:
            used_shortcuts.add(shortcut)

        # Use saved color if available, otherwise default
        color = default_colors[i % len(default_colors)]
        if class_colors and name in class_colors:
            color = class_colors[name]

        custom_classes.append(
            AnnotationClass(
                name=name,
                description=f"Class: {name}",
                color=color,
                shortcut=shortcut,
            )
        )

    return AnnotationTemplate(classes=custom_classes)


def main(  # pragma: no cover
    raw_dir: str,
    mask_dir: str,
    annotations_file: str,
    template_file: str | None = None,
    classes: str | None = None,
    class_colors: dict[str, str] | None = None,
    voxel_size: tuple = (0.50, 0.16, 0.16),
    predictions_file: str | None = None,
    positions: list[str] | None = None,
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None,
    additional_mask_dirs: list[str] | None = None,
    additional_raw_dirs: list[str] | None = None,
):
    """
    Main entry point for annotation tool.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw TIFF files
    mask_dir : str
        Root directory containing position subdirectories with tracked masks
    annotations_file : str
        Path to save annotations JSON file
    template_file : str, optional
        Path to annotation template JSON file
    classes : str, optional
        Comma-separated list of class names (alternative to template_file)
    voxel_size : tuple
        Voxel dimensions in microns (Z, Y, X)
    predictions_file : str, optional
        Path to predictions CSV file for viewing predicted classes
    positions : list[str], optional
        List of specific positions to load. If None, loads all available.
    image_channels : list[int], optional
        List of image channel numbers to load. If None, loads all available.
    mask_channels : list[int], optional
        List of mask channel numbers to load. If None, loads all available.
    additional_mask_dirs : list[str], optional
        Extra mask directories to load as additional layers.
    additional_raw_dirs : list[str], optional
        Extra raw/image directories to load as additional layers.
    """
    import napari

    from bfs2.classification.annotation_manager import AnnotationManager
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.visualization import (
        VisualizationState,
        create_full_annotation_interface,
        create_position_selector_widget,
        create_track_filter_widget,
        discover_positions,
    )

    # Check if existing annotations file has saved class names and colors
    existing_class_names = None
    existing_class_colors = None
    annotations_path = Path(annotations_file)
    if annotations_path.exists():
        try:
            existing_manager = AnnotationManager.load(annotations_path)
            # Filter out 'unlabeled' from class names
            existing_class_names = [c for c in existing_manager.class_names if c != "unlabeled"]
            if existing_class_names:
                print(f"[INFO] Found existing annotations with classes: {existing_class_names}")
            # Load saved class colors
            if existing_manager.class_colors:
                existing_class_colors = existing_manager.class_colors.copy()
                print(f"[INFO] Found existing class colors: {list(existing_class_colors.keys())}")
        except Exception as e:
            print(f"[WARN] Could not load existing annotations: {e}")

    # Merge color sources: --class_colors arg > existing annotation colors > defaults
    merged_colors = {}
    if existing_class_colors:
        merged_colors.update(existing_class_colors)
    if class_colors:
        merged_colors.update(class_colors)
        print(f"[INFO] Using {len(class_colors)} colors from --class_colors argument")

    # Load or create template - priority: template_file > classes arg > existing annotations > default
    if template_file:
        template_path = Path(template_file)
        if not template_path.exists():
            raise FileNotFoundError(
                f"Template file not found: {template_file}. "
                "Provide a valid --template_file path or omit the flag to use --classes or the default template."
            )
        print(f"[INFO] Loading template from: {template_file}")
        template = AnnotationTemplate.load(str(template_path))
    elif classes:
        class_list = [c.strip() for c in classes.split(",") if c.strip()]
        print(f"[INFO] Creating template with classes: {class_list}")
        template = create_template_from_classes(class_list, merged_colors or None)
    elif existing_class_names:
        # Use classes and colors from existing annotations file
        print(f"[INFO] Using classes from existing annotations: {existing_class_names}")
        template = create_template_from_classes(existing_class_names, merged_colors or None)
    else:
        # Default mitotic stages template
        print("[INFO] Using default mitotic stages template")
        template = AnnotationTemplate()

    print(f"[INFO] Template has {len(template.classes)} classes: {template.class_names}")

    # Initialize state
    state = VisualizationState(voxel_size=voxel_size)
    state.raw_dir = raw_dir
    state.mask_dir = mask_dir
    state.image_channels = image_channels
    state.mask_channels = mask_channels
    state.additional_mask_dirs = additional_mask_dirs or []
    state.additional_raw_dirs = additional_raw_dirs or []

    # Initialize class colors from existing annotations if available
    if existing_class_colors:
        state._class_colors = existing_class_colors.copy()
        print(f"[INFO] Initialized state with {len(state._class_colors)} saved class colors")

    # Load predictions if provided
    predictions_df = None
    if predictions_file:
        predictions_path = Path(predictions_file)
        if predictions_path.exists():
            import pandas as pd

            predictions_df = pd.read_csv(predictions_path)
            print(f"[INFO] Loaded {len(predictions_df)} predictions from {predictions_file}")
            print(f"[INFO] Prediction columns: {list(predictions_df.columns)}")
            # Extract unique predicted classes for the template
            if "predicted_class" in predictions_df.columns:
                pred_classes = predictions_df["predicted_class"].unique().tolist()
                print(f"[INFO] Predicted classes: {pred_classes}")
        else:
            print(f"[WARN] Predictions file not found: {predictions_file}")
    state._predictions_df = predictions_df

    # Discover available positions
    all_positions = discover_positions(mask_dir)

    if not all_positions:
        raise RuntimeError(f"No valid positions found in {mask_dir}")

    # Filter to selected positions if specified
    if positions:
        state.available_positions = [p for p in positions if p in all_positions]
        if not state.available_positions:
            raise RuntimeError(f"None of the specified positions found in {mask_dir}")
        print(f"[INFO] Filtered to {len(state.available_positions)} selected position(s)")
    else:
        state.available_positions = all_positions

    print(f"[INFO] Found {len(state.available_positions)} positions: {state.available_positions}")

    # Create viewer
    state.viewer = napari.Viewer(title="BFS Annotation Tool")

    # Create the position selector widget
    print(f"[INFO] Creating position selector widget with {len(state.available_positions)} positions")
    position_selector_widget = create_position_selector_widget(state, state.available_positions)

    # Create the track filter widget
    print("[INFO] Creating track filter widget")
    track_filter_widget = create_track_filter_widget(state)
    state.track_filter_widget = track_filter_widget

    # Add the widgets to viewer (re-enable floating so panels can be detached)
    def _add_floatable(widget, **kwargs):
        dw = state.viewer.window.add_dock_widget(widget, **kwargs)
        try:
            from qtpy.QtWidgets import QDockWidget

            dw.setFeatures(
                QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable
            )
        except Exception:
            pass
        return dw

    _add_floatable(position_selector_widget, area="left", name="Position Selector")
    _add_floatable(track_filter_widget, area="left", name="Track Filter")

    # Resolution scale widget — lets the user pick which pyramid level
    # gets rendered in 3D volume mode. napari defaults to the coarsest
    # level for volumetric rendering, which loses detail.
    try:
        from bfs2.visualization.resolution_scale_widget import add_resolution_widget

        add_resolution_widget(state.viewer, area="right")
        print("[INFO] Resolution scale widget attached")
    except Exception as e:
        print(f"[WARN] Could not attach resolution scale widget: {e}")

    # Load the first position by default
    if state.available_positions:
        print(f"[INFO] Loading default position: {state.available_positions[0]}")
        try:
            position_selector_widget()
            print("[DEBUG] Default position loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load default position: {e}")
            import traceback

            traceback.print_exc()

    # Add annotation widget after layers are loaded
    def add_annotation_widget():
        """Add annotation widget once labels layer is available."""
        import napari.layers

        for layer in state.viewer.layers:
            # Only accept actual Labels layers (isinstance check only — name matching allows non-Labels through)
            if not isinstance(layer, napari.layers.Labels):
                continue
            print(f"[INFO] Adding annotation widget for layer: {layer.name} (type: {type(layer).__name__})")
            print(
                f"[DEBUG] Layer has events.selected_label: {hasattr(layer, 'events') and hasattr(layer.events, 'selected_label')}"
            )
            print(f"[DEBUG] Layer data shape: {layer.data.shape if hasattr(layer, 'data') else 'N/A'}")
            print(
                f"[DEBUG] Layer selected_label initial value: {layer.selected_label if hasattr(layer, 'selected_label') else 'N/A'}"
            )
            pred_df = state._predictions_df
            print(f"[DEBUG] predictions_df is None: {pred_df is None}")
            if pred_df is not None:
                print(f"[DEBUG] predictions_df shape: {pred_df.shape}, columns: {list(pred_df.columns)}")
            create_full_annotation_interface(
                viewer=state.viewer,
                labels_layer=layer,
                template=template,
                save_path=annotations_file,
                visualization_state=state,  # Pass state for position tracking
                predictions_df=pred_df,  # Pass predictions for viewing
            )
            print(f"[INFO] Annotations will be saved to: {annotations_file}")
            return True
        # Debug: print all layer names if no labels layer found
        print(f"[DEBUG] Available layers: {[layer.name for layer in state.viewer.layers]}")
        return False

    # Try to add annotation widget
    if not add_annotation_widget():
        print("[WARN] No labels layer found yet. Annotation widget will be added when available.")

        # Register callback to add widget when layer is added; disconnect after first successful use
        @state.viewer.layers.events.inserted.connect
        def on_layer_inserted(event):
            import napari.layers

            layer = event.value
            if isinstance(layer, napari.layers.Labels):
                if add_annotation_widget():
                    try:
                        state.viewer.layers.events.inserted.disconnect(on_layer_inserted)
                    except Exception:
                        pass

    napari.run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Launch Napari annotation tool for cell classification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m bfs2.scripts.launch_annotator --raw_dir /data/raw --mask_dir /data/masks --annotations_file /data/annotations.json

  python -m bfs2.scripts.launch_annotator --raw_dir /data/raw --mask_dir /data/masks \\
      --annotations_file /data/annotations.json --classes "healthy,apoptotic,mitotic"
""",
    )
    ap.add_argument("--raw_dir", required=True, help="Directory containing raw TIFF files")
    ap.add_argument("--mask_dir", required=True, help="Directory containing tracked mask files")
    ap.add_argument("--annotations_file", required=True, help="Path to save annotations JSON")
    ap.add_argument("--template_file", default=None, help="Path to annotation template JSON")
    ap.add_argument("--classes", default=None, help="Comma-separated list of class names")
    ap.add_argument(
        "--class_colors",
        default=None,
        help='JSON dict mapping class names to hex colors (e.g., \'{"interphase": "#808080"}\')',
    )
    ap.add_argument("--predictions_file", default=None, help="Path to predictions CSV for viewing predicted classes")
    ap.add_argument("--voxel_z", type=float, default=0.50, help="Z voxel size in microns (default: 0.50)")
    ap.add_argument("--voxel_xy", type=float, default=0.16, help="XY voxel size in microns (default: 0.16)")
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
    ap.add_argument(
        "--additional_mask_dirs",
        type=str,
        default=None,
        help="Comma-separated list of additional mask directories to load as extra layers.",
    )
    ap.add_argument(
        "--additional_raw_dirs",
        type=str,
        default=None,
        help="Comma-separated list of additional raw/image directories to load as extra layers.",
    )

    args = ap.parse_args()

    voxel_size = (args.voxel_z, args.voxel_xy, args.voxel_xy)
    print(f"[INFO] Using voxel size (Z, Y, X): {voxel_size}")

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

    # Parse additional dirs
    additional_mask_dirs = None
    if args.additional_mask_dirs:
        additional_mask_dirs = [d.strip() for d in args.additional_mask_dirs.split(",") if d.strip()]

    additional_raw_dirs = None
    if args.additional_raw_dirs:
        additional_raw_dirs = [d.strip() for d in args.additional_raw_dirs.split(",") if d.strip()]

    # Parse class colors JSON
    parsed_class_colors = None
    if args.class_colors:
        import json

        try:
            parsed_class_colors = json.loads(args.class_colors)
            print(f"[INFO] Parsed {len(parsed_class_colors)} class colors from argument")
        except json.JSONDecodeError as e:
            print(f"[WARN] Could not parse --class_colors JSON: {e}")

    try:
        main(
            raw_dir=args.raw_dir,
            mask_dir=args.mask_dir,
            annotations_file=args.annotations_file,
            template_file=args.template_file,
            classes=args.classes,
            class_colors=parsed_class_colors,
            voxel_size=voxel_size,
            predictions_file=args.predictions_file,
            positions=positions,
            image_channels=image_channels,
            mask_channels=mask_channels,
            additional_mask_dirs=additional_mask_dirs,
            additional_raw_dirs=additional_raw_dirs,
        )
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as e:
        import traceback

        error_text = (
            "=" * 60 + "\n"
            "ERROR: Napari annotator failed to start\n"
            "=" * 60 + "\n\n"
            f"Exception: {e}\n\n"
            f"{traceback.format_exc()}\n"
            "=" * 60
        )

        print("\n" + error_text)

        # Write error to log file next to annotations file (or temp dir)
        log_path = None
        try:
            annotations_dir = Path(args.annotations_file).parent
            annotations_dir.mkdir(parents=True, exist_ok=True)
            log_path = annotations_dir / "napari_launch.log"
            log_path.write_text(error_text, encoding="utf-8")
            print(f"\nError log written to: {log_path}")
        except Exception:
            try:
                import tempfile

                log_path = Path(tempfile.gettempdir()) / "napari_launch.log"
                log_path.write_text(error_text, encoding="utf-8")
                print(f"\nError log written to: {log_path}")
            except Exception:
                print("\n(Could not write error log file)")

        print("\nPress Enter to close this window...")
        input()
