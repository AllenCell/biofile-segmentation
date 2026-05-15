"""
Track-to-color mapping for synchronized visualization of labels and tracks.

Implements color synchronization between Napari Labels layers and Tracks layers
to ensure consistent visual representation of tracked objects.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 586-867
"""

from typing import Optional

import numpy as np


def get_label_layer_colors(
    labels_layer,
    track_ids: np.ndarray
) -> Optional[dict[int, np.ndarray]]:
    """
    Extract color mapping from Napari labels layer colormap.

    Parameters
    ----------
    labels_layer : napari.layers.Labels
        Napari labels layer with colormap
    track_ids : np.ndarray
        Array of track IDs to map

    Returns
    -------
    color_mapping : Dict[int, np.ndarray] or None
        Dictionary mapping track_id -> RGBA color array [R, G, B, A]
        Returns None if extraction fails

    Notes
    -----
    Original function: get_napari_label_colors() at line 656

    Tries multiple methods:
    1. Direct colormap.colors access (CyclicLabelColormap)
    2. Callable colormap function
    3. Matplotlib colormap fallback

    Examples
    --------
    >>> color_map = get_label_layer_colors(labels_layer, np.array([1, 2, 3]))
    >>> print(color_map[1])  # RGBA for track ID 1
    [0.12, 0.47, 0.71, 1.0]
    """
    try:
        print("[DEBUG] Getting Napari's exact label colors...")

        colormap = labels_layer.colormap
        print(f"[DEBUG] Labels colormap type: {type(colormap)}")

        # Method 1: Use colormap.colors for CyclicLabelColormap (line 672)
        if hasattr(colormap, 'colors') and colormap.colors is not None:
            colors = colormap.colors
            print(f"[DEBUG] Found {len(colors)} colors in colormap")

            # Create mapping for each track ID
            color_mapping = {}
            for track_id in track_ids:
                # Labels typically cycle through colors starting from index 0 for label 1
                color_idx = (int(track_id) - 1) % len(colors) if track_id > 0 else 0
                color_mapping[int(track_id)] = colors[color_idx]

            print(f"[DEBUG] Created color mapping for {len(color_mapping)} track IDs")
            return color_mapping

        # Method 2: Try to call the colormap directly (line 687)
        elif callable(colormap):
            print("[DEBUG] Calling colormap as function")

            # Create normalized values for the track IDs
            track_ids_array = np.array(track_ids)
            if len(track_ids_array) > 1:
                # Normalize to [0, 1] range
                normalized = (track_ids_array - track_ids_array.min()) / (
                    track_ids_array.max() - track_ids_array.min()
                )
            else:
                normalized = np.array([0.5])

            colors = colormap(normalized)

            # Create mapping
            color_mapping = {}
            for track_id, color in zip(track_ids, colors):
                color_mapping[int(track_id)] = color

            print("[DEBUG] Created color mapping from callable colormap")
            return color_mapping

        # Method 3: Fallback to matplotlib colormap (line 709)
        else:
            print("[DEBUG] Using matplotlib fallback")
            from matplotlib.pyplot import get_cmap

            # Try to get colormap name
            if hasattr(colormap, 'name') and colormap.name:
                cmap_name = colormap.name
            else:
                cmap_name = 'tab20'  # Common default for labels

            cmap = get_cmap(cmap_name)

            # Create mapping
            color_mapping = {}
            for track_id in track_ids:
                # Normalize track ID to [0, 1] for colormap
                normalized_id = (track_id % 20) / 20.0  # Cycle through 20 colors
                color_mapping[int(track_id)] = cmap(normalized_id)

            print(f"[DEBUG] Created color mapping from matplotlib {cmap_name}")
            return color_mapping

    except Exception as e:
        print(f"[ERROR] Could not get Napari label colors: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_direct_label_colormap(
    labels_layer,
    unique_track_ids: np.ndarray
):
    """
    Create DirectLabelColormap matching labels layer.

    Parameters
    ----------
    labels_layer : napari.layers.Labels
        Source labels layer for color extraction
    unique_track_ids : np.ndarray
        Unique track IDs to include in colormap

    Returns
    -------
    colormap : napari.utils.DirectLabelColormap or None
        Synchronized colormap, or None if creation fails

    Notes
    -----
    Original function: create_synchronized_colormap() at line 737

    DirectLabelColormap allows explicit track_id -> color mapping,
    ensuring tracks display with identical colors to their label masks.

    Examples
    --------
    >>> cmap = create_direct_label_colormap(labels_layer, np.array([1, 2, 3]))
    >>> tracks_layer.colormaps_dict = {'track_id': cmap}
    >>> tracks_layer.color_by = 'track_id'
    """
    try:
        from napari.utils import DirectLabelColormap

        print("[DEBUG] Creating synchronized colormap...")
        print(f"[DEBUG] Track IDs to map: {unique_track_ids[:10]}...")

        # Get the exact colors used by the labels layer
        color_mapping = get_label_layer_colors(labels_layer, unique_track_ids)

        if color_mapping is None:
            print("[ERROR] Could not get label colors")
            return None

        print(f"[DEBUG] Got color mapping for {len(color_mapping)} track IDs")
        print(f"[DEBUG] Sample color mapping: {dict(list(color_mapping.items())[:3])}")

        # Add default color for missing keys to prevent transparency warning (line 756)
        color_mapping[None] = [0.5, 0.5, 0.5, 1.0]  # Gray default for missing track IDs

        # Create DirectLabelColormap with the exact color mapping
        synchronized_colormap = DirectLabelColormap(color_dict=color_mapping)
        print(f"[DEBUG] Created DirectLabelColormap: {type(synchronized_colormap)}")

        return synchronized_colormap

    except Exception as e:
        print(f"[ERROR] Could not create synchronized colormap: {e}")
        import traceback
        traceback.print_exc()
        return None


def sync_track_colors_via_colormap(
    tracks_layer,
    labels_layer,
    track_data: np.ndarray
) -> bool:
    """
    Synchronize track colors using colormaps_dict approach.

    Parameters
    ----------
    tracks_layer : napari.layers.Tracks
        Tracks layer to colorize
    labels_layer : napari.layers.Labels
        Labels layer source for colors
    track_data : np.ndarray
        Track data array with shape (N, 5) where columns are:
        [track_id, time, z, y, x]

    Returns
    -------
    success : bool
        True if synchronization succeeded, False otherwise

    Notes
    -----
    Original function: sync_track_colors_with_colormaps_dict() at line 770

    This is the primary color synchronization method. It creates a
    DirectLabelColormap from the labels layer and applies it to the
    tracks layer via colormaps_dict.

    Examples
    --------
    >>> success = sync_track_colors_via_colormap(
    ...     tracks_layer, labels_layer, track_data
    ... )
    >>> if success:
    ...     print("Colors synchronized!")
    """
    try:
        print("[DEBUG] Attempting colormaps_dict synchronization...")

        # Get unique track IDs (line 776)
        unique_track_ids = np.unique(track_data[:, 0]).astype(int)
        print(f"[DEBUG] Found {len(unique_track_ids)} unique tracks")
        print(f"[DEBUG] Track ID range: {unique_track_ids.min()} to {unique_track_ids.max()}")

        # Debug labels layer colormap
        print(f"[DEBUG] Labels layer colormap type: {type(labels_layer.colormap)}")
        print(f"[DEBUG] Labels layer colormap name: {getattr(labels_layer.colormap, 'name', 'no name')}")

        # Create synchronized colormap
        sync_colormap = create_direct_label_colormap(labels_layer, unique_track_ids)

        if sync_colormap is not None:
            # Apply the synchronized colormap using colormaps_dict (line 788)
            print("[DEBUG] Applying colormaps_dict to tracks layer...")
            print(f"[DEBUG] Before: tracks_layer.color_by = {tracks_layer.color_by}")
            print(f"[DEBUG] Before: tracks_layer.colormap = {tracks_layer.colormap}")

            tracks_layer.colormaps_dict = {'track_id': sync_colormap}
            tracks_layer.color_by = 'track_id'

            print(f"[DEBUG] After: tracks_layer.color_by = {tracks_layer.color_by}")
            print(f"[DEBUG] After: tracks_layer.colormap = {tracks_layer.colormap}")
            print(f"[DEBUG] After: tracks_layer.colormaps_dict = {tracks_layer.colormaps_dict}")

            print("[INFO] Successfully synchronized colors using colormaps_dict")
            return True
        else:
            print("[DEBUG] Could not create synchronized colormap, trying direct approach...")
            return sync_track_colors_direct(tracks_layer, labels_layer, track_data)

    except Exception as e:
        print(f"[ERROR] colormaps_dict sync failed: {e}")
        import traceback
        traceback.print_exc()
        return sync_track_colors_direct(tracks_layer, labels_layer, track_data)


def sync_track_colors_direct(
    tracks_layer,
    labels_layer,
    track_data: np.ndarray
) -> bool:
    """
    Synchronize colors by direct color array assignment (fallback).

    Parameters
    ----------
    tracks_layer : napari.layers.Tracks
        Tracks layer to colorize
    labels_layer : napari.layers.Labels
        Labels layer source for colors
    track_data : np.ndarray
        Track data array with shape (N, 5)

    Returns
    -------
    success : bool
        True if direct assignment succeeded

    Notes
    -----
    Original function: sync_track_colors_direct_fallback() at line 812

    This fallback method directly assigns RGBA colors to each track point
    by looking up colors from the labels layer colormap.

    Examples
    --------
    >>> success = sync_track_colors_direct(
    ...     tracks_layer, labels_layer, track_data
    ... )
    """
    try:
        print("[DEBUG] Using direct color assignment fallback...")

        # Get unique track IDs (line 818)
        unique_track_ids = np.unique(track_data[:, 0]).astype(int)
        print(f"[DEBUG] Processing {len(unique_track_ids)} unique track IDs")

        # Get colors using the extraction method
        color_mapping = get_label_layer_colors(labels_layer, unique_track_ids)
        if color_mapping is None:
            # Use tab20 colormap as final fallback (line 824)
            print("[DEBUG] Using matplotlib tab20 as final fallback")
            from matplotlib.pyplot import get_cmap
            cmap = get_cmap('tab20')

            color_mapping = {}
            for track_id in unique_track_ids:
                normalized_id = (track_id % 20) / 20.0
                color_mapping[int(track_id)] = cmap(normalized_id)

        print(f"[DEBUG] Using color mapping for {len(color_mapping)} track IDs")
        print(f"[DEBUG] Sample mappings: {dict(list(color_mapping.items())[:3])}")

        # Create color array for each track point (line 838)
        track_colors = np.zeros((len(track_data), 4))  # RGBA

        for i, track_id in enumerate(track_data[:, 0].astype(int)):
            # Map track ID to color using the color mapping
            if track_id in color_mapping:
                track_colors[i] = color_mapping[track_id]
            else:
                # Fallback for missing track IDs
                fallback_color = [0.5, 0.5, 0.5, 1.0]  # Gray
                track_colors[i] = fallback_color

        print(f"[DEBUG] Created color array with shape: {track_colors.shape}")
        print(f"[DEBUG] First few track colors: {track_colors[:3]}")

        # Set the track colors directly (line 853)
        print("[DEBUG] Setting tracks_layer.color directly...")
        tracks_layer.color = track_colors

        # Verify the color was set
        print(f"[DEBUG] tracks_layer.color shape after setting: "
              f"{tracks_layer.color.shape if hasattr(tracks_layer.color, 'shape') else 'no shape'}")

        print(f"[INFO] Successfully set direct colors for {len(track_data)} track points")

        return True

    except Exception as e:
        print(f"[ERROR] Direct color sync fallback failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_colormap_change_callback(
    tracks_layer,
    labels_layer,
    track_data: np.ndarray
):
    """
    Create callback to re-sync colors when labels colormap changes.

    Parameters
    ----------
    tracks_layer : napari.layers.Tracks
        Tracks layer to keep synchronized
    labels_layer : napari.layers.Labels
        Labels layer to monitor for changes
    track_data : np.ndarray
        Track data for re-synchronization

    Returns
    -------
    callback : callable
        Event callback function

    Notes
    -----
    Original implementation at line 1418

    Connect this callback to labels_layer.events.colormap to ensure
    tracks always match label colors even when user changes colormap.

    Examples
    --------
    >>> callback = create_colormap_change_callback(
    ...     tracks_layer, labels_layer, track_data
    ... )
    >>> labels_layer.events.colormap.connect(callback)
    """
    def on_labels_colormap_change():
        """Re-sync colors when labels colormap changes"""
        print("[DEBUG] Labels colormap changed, re-syncing track colors...")
        try:
            sync_track_colors_via_colormap(tracks_layer, labels_layer, track_data)
        except Exception as e:
            print(f"[DEBUG] Color sync failed: {e}")

    return on_labels_colormap_change
