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
import faulthandler
import os
import sys
from pathlib import Path

# Dump a native traceback if the interpreter hard-crashes. A Qt/PySide6
# segfault or stack overflow never reaches Python's excepthook, so a crashed
# annotation session otherwise leaves a completely empty launch log. Enabled
# here rather than via PYTHONFAULTHANDLER so that both `python -m
# bfs2.scripts.launch_annotator` and the Streamlit page that spawns it are
# diagnosable with no environment setup.
faulthandler.enable()

# Line-buffer stdout so the tail survives that crash. When output is
# redirected to a file it is block-buffered by default, which loses the last
# several KB — exactly the lines before the fault. In-process equivalent of
# running the interpreter with -u.
# getattr, not a bare call in a try: sys.stdout is typed TextIO, and
# reconfigure exists only on TextIOWrapper -- the probe IS the check the
# except-AttributeError was making implicitly.
_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    try:
        _reconfigure(line_buffering=True)
    except ValueError:  # pragma: no cover - non-standard stdout
        pass

# Napari's async slicing is OFF by default here, matching napari's own default
# (`experimental.async_ = False`) rather than opting into it.
#
# It used to be forced on "for proper slicing of 4D Dask arrays in 3D view".
# But async slicing runs a _LayerSlicer worker thread that delivers results
# back into QtViewer, and a py-spy dump of a wedged annotator caught that
# worker mid-delivery while the main thread sat blocked in the dims-slider
# update from a Z-scrollbar drag — both idle, i.e. deadlocked, with no BFS2
# frames involved. That hang happened in 2D slice mode, where the 3D
# justification does not apply at all: the annotator opens in 2D and is used
# in 2D, so the whole session was paying a deadlock risk for nothing.
#
# --async_slicing turns it back on for a session that needs 3D, and
# NAPARI_ASYNC in the environment still wins over both.
os.environ.setdefault("NAPARI_ASYNC", "0")

# napari and bfs2 imports are deferred to main() / __main__ block
# so that import errors are caught by the error handler.


def install_gui_watchdog(timeout_s: float = 30.0, tick_ms: int = 5000) -> bool:
    """Dump every thread's stack if the Qt event loop stops running.

    ``faulthandler.enable()`` only fires on a *fatal signal*. A wedged GUI
    thread — a blocking call, a deadlock, a runaway loop — raises no signal, so
    a "(not responding)" napari window writes precisely nothing to the launch
    log. That is the one failure mode the crash handler above cannot see.

    This arms a delayed dump and re-arms it from a QTimer on the GUI thread.
    While the event loop keeps ticking, the pending dump is continually pushed
    back and never fires. The moment the loop stops ticking for ``timeout_s``,
    it fires and writes every thread's stack to stderr — the launch log — so a
    hang reports where it is stuck without anyone having to attach a debugger
    to catch it in the act.

    ``exit=False`` so the dump is diagnostic only: the process keeps running
    and may recover, and a long-but-finite operation just leaves a stack behind
    rather than being killed.

    Returns True if the watchdog was installed. Best-effort: a missing Qt
    binding or a failure to create the timer must never stop the annotator
    from launching.
    """
    try:
        from qtpy.QtCore import QTimer
    except Exception as exc:  # pragma: no cover - requires a Qt binding
        print(f"[WARN] GUI watchdog not installed (no Qt binding): {exc}")
        return False

    if tick_ms / 1000.0 >= timeout_s:
        # A tick slower than the timeout would let the dump fire on a healthy
        # event loop, spamming the log with stacks of a working process.
        raise ValueError(f"tick_ms ({tick_ms}) must be shorter than timeout_s ({timeout_s})")

    def _rearm() -> None:
        # Replaces any previously scheduled dump, so a live loop never fires.
        faulthandler.dump_traceback_later(timeout_s, exit=False)

    try:
        timer = QTimer()
        timer.timeout.connect(_rearm)
        timer.start(tick_ms)
    except Exception as exc:  # pragma: no cover - requires a Qt binding
        print(f"[WARN] GUI watchdog not installed: {exc}")
        return False

    # Keep a reference: a garbage-collected QTimer stops firing, which would
    # let the pending dump fire on a perfectly healthy event loop.
    _WATCHDOG_TIMERS.append(timer)
    _rearm()
    print(f"[INFO] GUI watchdog armed: dumps all thread stacks if the event loop stalls for {timeout_s:.0f}s")
    return True


# Module-level so the timers outlive install_gui_watchdog()'s frame.
_WATCHDOG_TIMERS: list = []


def extend_template_with_annotation_classes(
    template, existing_class_names, colors: dict[str, str] | None = None
) -> list[str]:
    """Add any class in the annotations file that the template lacks.

    The annotations file is the authority on which classes exist; a template
    may only ADD to them, never redefine them. Template selection happens in a
    separate tab from annotation-file selection, so picking a mismatched one is
    easy — and it used to silently replace the class list, putting every saved
    label outside it. The visible symptom is annotated cells rendering in the
    default grey instead of their class color, with nothing in the log to say
    why.

    Extending rather than replacing keeps the reason to pass a template
    alongside an existing file: introducing a class the file does not have yet.

    Returns the names added, so the caller can report the mismatch.
    """
    known = set(template.class_names)
    added: list[str] = []
    for name in existing_class_names:
        if name in known:
            continue
        color = (colors or {}).get(name)
        if color:
            template.add_class(name, color=color)
        else:
            template.add_class(name)
        known.add(name)
        added.append(name)
    return added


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
    from bfs2.classification.class_palette import assign_distinct_colors

    # Safe keys that don't conflict with napari defaults ('u' is reserved by napari for undo)
    fallback_keys = list("cghjknqw")
    # Keys reserved by napari (don't use as first-letter shortcuts)
    napari_reserved = set("1234567abdefilmoprstuvxyz")
    used_shortcuts = set()

    resolved_colors = assign_distinct_colors(class_names, class_colors)

    custom_classes = []
    for name in class_names:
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

        # Distinct by construction. The old `default_colors[i % len]` wrapped
        # after 10 classes and could also collide with a color saved by name
        # for a different class, which is how two classes ended up green.
        color = resolved_colors[name]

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
    tracking_dir: str | None = None,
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

    from bfs2.classification.annotation_manager import CellAnnotationManager
    from bfs2.classification.annotation_versioning import template_from_annotations_json
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.classification.class_palette import assign_distinct_colors, find_duplicate_colors
    from bfs2.visualization import (
        VisualizationState,
        create_full_annotation_interface,
        create_position_selector_widget,
        create_track_filter_widget,
        discover_positions_auto,
    )
    from bfs2.visualization.zarr_loaders import detect_source_type

    # Check if existing annotations file has saved class names, colors,
    # and template (which includes keyboard shortcut assignments).
    existing_class_names = None
    existing_class_colors = None
    existing_template: AnnotationTemplate | None = None
    annotations_path = Path(annotations_file)
    if annotations_path.exists():
        try:
            existing_manager = CellAnnotationManager.load(annotations_path)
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

        # Also parse the raw JSON for the ``template`` section so we can
        # preserve the class -> shortcut mapping that was persisted at save
        # time. annotation_manager.CellAnnotationManager.load drops shortcut
        # info, so without this second pass we would regenerate shortcuts
        # from scratch and they would drift whenever the class order in
        # the file happens to differ from launch-time regeneration.
        existing_template = template_from_annotations_json(annotations_path)
        if existing_template is not None:
            print(f"[INFO] Preserved keyboard shortcuts from saved template: {existing_template.shortcuts}")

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
    elif existing_template is not None:
        # Use the full template from the saved file so shortcut-to-class
        # bindings match exactly what the user saw last session.
        print(f"[INFO] Using template from existing annotations file (classes: {existing_template.class_names})")
        # Apply any color overrides from merged_colors onto the template
        if merged_colors:
            for cls in existing_template.classes:
                if cls.name in merged_colors:
                    cls.color = merged_colors[cls.name]
        template = existing_template
    elif existing_class_names:
        # File was saved in a format that didn't persist the template
        # block (legacy). Fall back to regenerating shortcuts from names.
        print(f"[INFO] Using classes from existing annotations: {existing_class_names}")
        template = create_template_from_classes(existing_class_names, merged_colors or None)
    else:
        # Default mitotic stages template
        print("[INFO] Using default mitotic stages template")
        template = AnnotationTemplate()

    # The annotations file is the authority on which classes exist; a template
    # may only ADD to them, never redefine them.
    #
    # The priority above puts --template_file and --classes first, which is
    # right for a fresh training set but wrong once a file has annotations in
    # it: picking the wrong template in the Classify tab silently replaced the
    # class list, so every saved label fell outside it. The visible symptom is
    # that annotated cells render in the default grey instead of their class
    # color, with nothing in the log to explain it.
    #
    # Extending rather than replacing keeps the "add a class the template
    # introduces" case working, which is the reason to pass a template
    # alongside an existing file at all.
    if existing_class_names:
        added = extend_template_with_annotation_classes(template, existing_class_names, merged_colors)
        if added:
            print(
                f"[WARN] The selected template was missing {len(added)} class(es) present in "
                f"{annotations_path.name}: {added}. Added them — the annotations file decides "
                "which classes exist. Check that the Classify tab's annotation template matches "
                "this annotation set."
            )

    print(f"[INFO] Template has {len(template.classes)} classes: {template.class_names}")

    # Repair duplicate colors carried in from an older file, whichever source
    # the template came from. Colors used to be assigned as palette[i % len]
    # independently in each tool, so existing annotation sets can hold two
    # classes on one color — apoptotic and prophase both green, in the case
    # that surfaced this. The canvas then has nothing to tell those classes
    # apart, and it is not something a user can see is wrong without comparing
    # hex values by hand. The FIRST class listed keeps a contested color, so
    # at most one of each clashing pair moves.
    _template_colors = {cls.name: getattr(cls, "color", "") for cls in template.classes}
    _dupes = find_duplicate_colors(_template_colors)
    if _dupes:
        for _color, _names in _dupes.items():
            print(f"[WARN] Classes {_names} all use {_color}; reassigning all but the first so each is distinct")
        _repaired = assign_distinct_colors(list(_template_colors), _template_colors)
        for cls in template.classes:
            cls.color = _repaired[cls.name]
        # Keep the state colors in step: they take priority over the template
        # in get_class_colors(), so repairing only the template would leave
        # the duplicates painted on the canvas anyway.
        existing_class_colors = {**(existing_class_colors or {}), **_repaired}
        print(f"[INFO] Repaired duplicate class colors: {_repaired}")

    # Initialize state
    state = VisualizationState(voxel_size=voxel_size)
    state.raw_dir = raw_dir
    state.mask_dir = mask_dir
    # Explicit Track ID LUT dir (object_id_to_track_id.csv lives in the tracking
    # output, which is usually separate from the segmentation mask_dir). When
    # None, the annotator auto-discovers it from the project's tracked/ folder.
    state.tracking_dir = tracking_dir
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
            # Kept so contact-sheet exports can name their output folder after
            # the classifier that produced these predictions rather than a
            # generic "predictions" — see contact_sheet_app.prediction_set_name.
            state._predictions_path = predictions_path
            print(f"[INFO] Loaded {len(predictions_df)} predictions from {predictions_file}")
            print(f"[INFO] Prediction columns: {list(predictions_df.columns)}")
            # Extract unique predicted classes for the template
            if "predicted_class" in predictions_df.columns:
                pred_classes = predictions_df["predicted_class"].unique().tolist()
                print(f"[INFO] Predicted classes: {pred_classes}")
        else:
            print(f"[WARN] Predictions file not found: {predictions_file}")
    state._predictions_df = predictions_df

    # Discover available positions — auto-detects TIF vs OME-Zarr so the
    # classify step works for both legacy TIF outputs and postprocessed
    # ZarrOut/segmented/<container> paths.
    detected_source_type = detect_source_type(mask_dir)
    all_positions = discover_positions_auto(mask_dir, source_type="auto")

    if not all_positions:
        raise RuntimeError(
            f"No positions found in {mask_dir} (detected source type: {detected_source_type!r}). "
            "For TIF projects, expect per-position subdirectories containing *_tracked.tif or *_cp_masks.tif files. "
            "For OME-Zarr projects, expect per-position <name>.zarr subdirectories. "
            "Check that the path is correct and the expected files/directories exist."
        )

    # Propagate source type to state so downstream loaders (scene loading,
    # load_additional_layers) take the correct code path. detect_source_type
    # returns "zarr" if the directory directly contains .zarr subdirs.
    state.source_type = detected_source_type
    if detected_source_type == "zarr":
        state.zarr_raw_dir = raw_dir
        state.zarr_mask_dir = mask_dir
        print(f"[INFO] Detected OME-Zarr source (raw={raw_dir}, mask={mask_dir})")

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

    # Patch napari's built-in dock widgets (layer list, layer controls,
    # console) so their "float this panel" buttons produce movable/resizable
    # floating windows. Our custom widgets are patched individually when
    # added via _add_floatable below.
    from bfs2.visualization.resolution_scale_widget import apply_dock_features_to_all_viewer_docks

    apply_dock_features_to_all_viewer_docks(state.viewer)

    # Create the position selector widget
    print(f"[INFO] Creating position selector widget with {len(state.available_positions)} positions")
    position_selector_widget = create_position_selector_widget(state, state.available_positions)
    # Expose the selector so annotation/prediction row-click handlers can
    # programmatically switch scenes (see create_full_annotation_interface).
    state.position_selector_widget = position_selector_widget

    # Create the track filter widget
    print("[INFO] Creating track filter widget")
    track_filter_widget = create_track_filter_widget(state)
    state.track_filter_widget = track_filter_widget

    # Add the widgets to viewer (re-enable floating so panels can be detached)
    def _add_floatable(widget, **kwargs):
        dw = state.viewer.window.add_dock_widget(widget, **kwargs)
        from bfs2.visualization.resolution_scale_widget import _apply_dock_features

        _apply_dock_features(dw)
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

    def _load_default_position() -> None:
        """Load the first position. Scheduled onto the event loop, not inline.

        Async slicing is off (see NAPARI_ASYNC above), so every slice read runs
        on the GUI thread. Loading the default position *before* ``napari.run()``
        therefore blocks the first paint for as long as the reads take — the
        window sits blank for seconds on a large volume. Deferring it until the
        event loop is running lets the empty viewer paint immediately and the
        data arrive into a window the user can already see.

        The annotation widget attaches through the existing
        ``layers.events.inserted`` fallback below, which was already the path
        for a Labels layer that shows up after widget creation.
        """
        print(f"[INFO] Loading default position: {state.available_positions[0]}")
        try:
            position_selector_widget()
            print("[DEBUG] Default position loaded successfully")
        except Exception as e:
            print(f"[ERROR] Failed to load default position: {e}")
            import traceback

            traceback.print_exc()

    _deferred_load_timer_installed = False
    if state.available_positions:
        try:
            from qtpy.QtCore import QTimer

            # A short delay rather than 0 ms: a zero-timer is queued alongside
            # the pending show/paint events with no guaranteed ordering, and
            # the point here is that the paint wins.
            QTimer.singleShot(50, _load_default_position)
            _deferred_load_timer_installed = True
            print("[INFO] Default position load deferred until the window is up")
        except Exception as exc:  # pragma: no cover - requires a Qt binding
            print(f"[WARN] Could not defer the default position load ({exc}); loading inline")
        if not _deferred_load_timer_installed:
            _load_default_position()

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
        # Expected when the default position load is deferred (above): the
        # Labels layer does not exist yet, and the inserted-event handler
        # below attaches the widget the moment it does.
        print("[INFO] No labels layer yet; the annotation widget attaches when the position finishes loading.")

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

    # Open maximized. napari only persists window geometry on a clean close,
    # so a killed session (or a first run) comes back at its default size.
    try:
        from bfs2.utils.qt_dock import maximize_napari_window

        maximize_napari_window(state.viewer)
    except Exception as exc:  # noqa: BLE001 - cosmetic; never block the launch
        print(f"[WARN] Could not maximize the napari window: {exc}")

    # Armed last, immediately before the event loop starts: a stall before this
    # point is a startup problem, which the launch log already captures.
    install_gui_watchdog()

    napari.run()

    # The loop has exited normally, but a dump is still armed and would fire
    # during interpreter shutdown — printing a "hang" traceback for a clean
    # quit. Disarm it now that nothing is left to watch.
    faulthandler.cancel_dump_traceback_later()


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
    ap.add_argument(
        "--tracking_dir",
        default=None,
        help="Tracking output dir holding {scene}/object_id_to_track_id.csv for the Track ID column. "
        "If omitted, auto-discovered from the project's tracked/ folder.",
    )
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

    ap.add_argument(
        "--async_slicing",
        action="store_true",
        help=(
            "Enable napari async slicing (off by default). Only needed for 3D view of "
            "4D Dask arrays; its worker thread has been observed deadlocking against "
            "the dims slider in 2D slice mode."
        ),
    )
    args = ap.parse_args()

    if args.async_slicing:
        # Set before main() so it lands ahead of the deferred napari import.
        os.environ["NAPARI_ASYNC"] = "1"
        print("[INFO] napari async slicing ENABLED via --async_slicing")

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

    # Structured logging. The annotator's operator-facing output is print(),
    # so its JSONL was empty while every event existed only in the console
    # capture — unusable for anything but reading top to bottom. configure
    # FIRST, then install the mirror: the console handler binds to the real
    # stdout at construction, so it never writes back through the replacement.
    def _restore_console() -> None:
        """Replaced below once the mirror is installed; a no-op if it is not."""

    _log_dir = Path(args.annotations_file).parent.parent / "logs"
    try:
        from bfs2.utils.logging_setup import configure_logging, mirror_prints_to_log

        _jsonl_path = configure_logging(log_dir=_log_dir)
        _restore_console = mirror_prints_to_log()  # type: ignore[assignment]
        if _jsonl_path is None:
            # No file handler means mirror_prints_to_log() is a no-op; saying
            # "mirrored to: None" would send someone hunting for a file that
            # was never created.
            print("[WARN] No JSONL log configured; annotator events stay in this console only")
        else:
            print(f"[INFO] Annotator events are mirrored to: {_jsonl_path}")
    except Exception as _log_exc:  # noqa: BLE001 - never block the annotator over logging
        print(
            f"[WARN] Could not set up structured logging in {_log_dir}: {_log_exc}. "
            "Annotator events stay in this console only; check that the directory is writable."
        )

    try:
        main(
            raw_dir=args.raw_dir,
            mask_dir=args.mask_dir,
            annotations_file=args.annotations_file,
            tracking_dir=args.tracking_dir,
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

        # Write error to log file under <project_root>/logs, matching the
        # Streamlit pages that spawn this script so crash logs are all in one
        # place. annotations_file lives at <project_root>/annotations/
        # <name>.json, so its grandparent is the project root. Falling back to
        # the temp dir keeps the error text reachable even if the project
        # layout isn't the expected one (e.g. ad-hoc invocations).
        log_path = None
        try:
            annotations_dir = Path(args.annotations_file).parent
            project_root = annotations_dir.parent
            log_dir = project_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            # Microsecond stamp, matching the launch-log convention: a fixed
            # name means a second failed launch erases the first one's report.
            from datetime import datetime

            log_path = log_dir / f"annotator_error_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
            log_path.write_text(error_text, encoding="utf-8")
            print(f"\nError log written to: {log_path}")
        except Exception:
            try:
                import tempfile

                log_path = Path(tempfile.gettempdir()) / "annotator_error.log"
                log_path.write_text(error_text, encoding="utf-8")
                print(f"\nError log written to: {log_path}")
            except Exception:
                print("\n(Could not write error log file)")

        print("\nPress Enter to close this window...")
        input()
    finally:
        # Flushes any partial line still buffered in the mirror before the
        # process exits, so a crash mid-line is not lost from the JSONL.
        _restore_console()
