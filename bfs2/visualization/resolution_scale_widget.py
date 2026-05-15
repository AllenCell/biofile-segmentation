"""
Resolution Scale Widget for BFS 2.0 Napari Viewers.

Provides user control over which resolution level is rendered in napari,
particularly for 3D volume mode where napari defaults to the coarsest level.

In 2D mode: loads the full multiscale pyramid for automatic resolution switching.
In 3D mode: loads a single user-selected resolution level for all multiscale layers.

Usage::

    from bfs2.visualization.resolution_scale_widget import add_resolution_widget
    widget = add_resolution_widget(viewer)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


def _apply_dock_features(dw: Any) -> None:
    """Make a napari dock widget floatable, movable, closable, and — critically
    — able to be moved/resized when floated via the "float this panel" button.

    Addresses three distinct issues with napari dock widgets:

    1. **Feature caching race**: napari's ``QtViewerDockWidget`` caches the
       initial features in ``self._features`` during ``__init__`` and
       re-applies them when the dock location changes. Calling
       ``setFeatures()`` alone is reverted the first time the dock moves,
       so we also update ``dw._features`` to keep the cached copy in sync.

    2. **Multi-widget stacking**: when multiple dock widgets are added to
       the same area (e.g., 7+ annotation widgets on the right), napari
       calls ``resizeDocks`` and ``setFloating(False)`` which can race
       with our feature update. We re-apply via ``QTimer.singleShot`` to
       win the race.

    3. **Float button stuck window**: napari's custom title bar "float this
       panel" button calls ``setFloating(True)`` programmatically. For
       complex widgets (magicgui Containers with embedded tables, widgets
       stacked 3+ deep in the same area), that produces a floating
       QDockWidget with ``Qt.FramelessWindowHint`` set — the floating
       window has no native OS frame, so there are no OS-provided
       resize grips, and because napari's custom ``QtCustomTitleBar`` is
       a plain ``QLabel`` without custom mousePressEvent/mouseMoveEvent
       handling for floating windows, the title bar drag doesn't move
       the window either. Drag-to-float works because Qt's internal drag
       machinery keeps the OS in a "window being dragged" state that
       works around the frameless issue.

       The fix: on ``topLevelChanged(True)``, remove
       ``Qt.FramelessWindowHint`` so the OS draws a native title bar and
       resize edges. The user gets reliable native drag/resize behavior
       at the small cost of seeing both the OS frame and napari's custom
       close/hide buttons below it. This is the same trade-off many Qt
       applications make when their custom title bars don't handle
       window-move events.
    """
    # Idempotency guard: avoid double-patching (signal connected twice,
    # handler firing twice) if the same dock is passed through multiple
    # call sites (e.g., our explicit wrappers AND the "patch all docks"
    # helper that finds it via findChildren).
    if getattr(dw, "_bfs2_dock_patched", False):
        return
    try:
        dw._bfs2_dock_patched = True
    except Exception:
        pass

    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QDockWidget

    features = QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable

    def _apply() -> None:
        try:
            dw.setFeatures(features)
            if hasattr(dw, "_features"):
                dw._features = features
            # Ensure all dock areas remain allowed (napari sets this in
            # __init__ but a custom widget may have restricted it).
            dw.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        except Exception as exc:
            logger.debug("Could not apply dock features: %s", exc)

    def _refresh_floating_native_frame() -> None:
        """Remove FramelessWindowHint on floating docks so OS handles move/resize.

        napari sets ``Qt.FramelessWindowHint`` on floating dock widgets
        and relies on its custom title bar for dragging. That works for
        simple widgets via Qt's drag-to-float path but fails reliably
        for the float-button's programmatic ``setFloating(True)``,
        especially for napari's built-in Layer Controls / Layer List
        docks whose internal setup re-applies FramelessWindowHint via
        ``setFeatures`` after our initial removal.

        Running this at multiple delays and from both ``topLevelChanged``
        and ``dockLocationChanged`` wins the race against napari's
        internal handlers.
        """
        try:
            if not dw.isFloating():
                return
            flags = dw.windowFlags()
            # Only fix up if the frameless hint is currently set.
            if not (flags & Qt.WindowType.FramelessWindowHint):
                return
            geom = dw.geometry()
            # Remove FramelessWindowHint so the OS draws a native
            # title bar + resize grips. Ensure Qt.Window is set so
            # the widget is treated as an independent top-level
            # window.
            new_flags = (flags & ~Qt.WindowType.FramelessWindowHint) | Qt.WindowType.Window
            dw.setWindowFlags(new_flags)
            # setWindowFlags hides the widget; restore geometry
            # and re-show with raised + activated state.
            dw.setGeometry(geom)
            dw.show()
            dw.raise_()
            dw.activateWindow()
        except Exception as exc:
            logger.debug("Could not refresh floating window: %s", exc)

    def _schedule_refresh() -> None:
        """Schedule native-frame refresh at multiple delays.

        napari's internal handlers (``_set_title_orientation``,
        ``_on_visibility_changed``) can run AFTER our topLevelChanged
        callback and re-apply FramelessWindowHint via setFeatures.
        Scheduling re-applications at 0/100/500 ms lets us win the
        race even if napari runs additional reconstruction later.
        """
        try:
            QTimer.singleShot(0, _refresh_floating_native_frame)
            QTimer.singleShot(100, _refresh_floating_native_frame)
            QTimer.singleShot(500, _refresh_floating_native_frame)
        except Exception as exc:
            logger.debug("Could not schedule floating refresh: %s", exc)

    def _on_top_level_changed(floating: bool) -> None:
        if floating:
            _schedule_refresh()

    def _on_dock_location_changed(_area: Any = None) -> None:
        # Fires on both docked-area changes AND floating transitions in
        # napari's QtViewerDockWidget. If we're now floating, schedule
        # the native-frame refresh (idempotent if the frame was already
        # restored).
        if dw.isFloating():
            _schedule_refresh()

    # Connect both signals. napari emits both for the float-button path;
    # connecting both gives us two chances to win the race.
    try:
        dw.topLevelChanged.connect(_on_top_level_changed)
    except Exception as exc:
        logger.debug("Could not connect topLevelChanged: %s", exc)
    try:
        dw.dockLocationChanged.connect(_on_dock_location_changed)
    except Exception as exc:
        logger.debug("Could not connect dockLocationChanged: %s", exc)

    # Apply immediately and re-apply after napari finishes its dock setup
    # (resizeDocks, setFloating, _set_title_orientation can all race).
    _apply()
    try:
        QTimer.singleShot(0, _apply)
        QTimer.singleShot(100, _apply)
    except Exception as exc:
        logger.debug("Could not schedule dock feature re-apply: %s", exc)


def apply_dock_features_to_all_viewer_docks(viewer: Any) -> None:
    """Apply :func:`_apply_dock_features` to every QDockWidget in a napari viewer.

    Call this immediately after creating a napari viewer to fix up
    napari's built-in dock widgets — most importantly the Layer Controls
    and Layer List panels, but also Console, Plugin docks, etc. These
    built-ins have the same "stuck floating window" bug as our custom
    widgets when the "float this panel" button is clicked.

    Because ``_apply_dock_features`` has an idempotency guard, this
    helper is safe to call multiple times and safe to call even for
    docks that have already been patched individually.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer whose main window should have all its current
        dock widgets patched.
    """
    try:
        from qtpy.QtWidgets import QDockWidget

        # Find the main window QWidget through one of several paths
        # (napari has changed the public API across versions).
        qt_window = None
        window = getattr(viewer, "window", None)
        if window is not None:
            # Preferred: _qt_window attribute on napari's Window.
            qt_window = getattr(window, "_qt_window", None)
            if qt_window is None:
                # Older/newer napari variants: try qt_viewer's window
                qt_viewer = getattr(window, "_qt_viewer", None) or getattr(window, "qt_viewer", None)
                if qt_viewer is not None:
                    qt_window = qt_viewer.window()
        if qt_window is None:
            logger.debug("Could not locate napari main window for dock patching")
            return

        def _scan_and_patch() -> None:
            try:
                for dock in qt_window.findChildren(QDockWidget):
                    _apply_dock_features(dock)
            except Exception as exc:
                logger.debug("Could not scan-and-patch viewer docks: %s", exc)

        # Initial scan — catches napari's built-in Layer Controls, Layer
        # List, Console.
        _scan_and_patch()
        # Deferred re-scans catch any docks that napari adds after
        # Viewer() returns (e.g., plugin docks, or built-ins reconstructed
        # via visibilityChanged). _apply_dock_features is idempotent via
        # the _bfs2_dock_patched guard, so repeat calls are no-ops on
        # already-patched docks.
        try:
            QTimer.singleShot(0, _scan_and_patch)
            QTimer.singleShot(100, _scan_and_patch)
            QTimer.singleShot(500, _scan_and_patch)
        except Exception as exc:
            logger.debug("Could not schedule viewer-dock rescans: %s", exc)
    except Exception as exc:
        logger.debug("Could not patch all viewer docks: %s", exc)


class ResolutionScaleWidget(QWidget):
    """Widget to control resolution level for multiscale napari layers."""

    def __init__(
        self,
        viewer: Any,
        parent: QWidget | None = None,
        default_blending: str = "additive",
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.selected_level: int = 0
        self.default_blending: str = default_blending
        self._multiscale_cache: dict[str, dict] = {}
        self._updating: bool = False
        self._replacing: bool = False

        self._build_ui()
        self._connect_signals()

        # Cache all multiscale layers and force default blending
        self._cache_all_multiscale_layers()

        self._refresh()

    # ------------------------------------------------------------------ #
    #  UI
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        group = QGroupBox("Resolution Scale")
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(8, 12, 8, 8)
        group_layout.setSpacing(4)

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Level:"))
        self.combo = QComboBox()
        self.combo.setMinimumWidth(200)
        self.combo.setToolTip(
            "Select the resolution level for 3D rendering.\n"
            "Level 0 = full resolution (most detail, most memory).\n"
            "Higher levels = downsampled (less detail, less memory)."
        )
        selector_row.addWidget(self.combo, stretch=1)
        group_layout.addLayout(selector_row)

        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: gray; font-size: 11px;")
        self.info_label.setWordWrap(True)
        group_layout.addWidget(self.info_label)

        self.mode_label = QLabel("")
        self.mode_label.setStyleSheet("font-size: 11px; font-weight: bold;")
        group_layout.addWidget(self.mode_label)

        self.layers_label = QLabel("")
        self.layers_label.setStyleSheet("color: gray; font-size: 11px;")
        self.layers_label.setWordWrap(True)
        group_layout.addWidget(self.layers_label)

        layout.addWidget(group)
        layout.addStretch()

    # ------------------------------------------------------------------ #
    #  Signals
    # ------------------------------------------------------------------ #

    def _connect_signals(self) -> None:
        self.combo.currentIndexChanged.connect(self._on_level_changed)
        self.viewer.dims.events.ndisplay.connect(self._on_ndisplay_changed)
        self.viewer.layers.events.inserted.connect(self._on_layers_changed)
        self.viewer.layers.events.removed.connect(self._on_layers_changed)

    # ------------------------------------------------------------------ #
    #  Layer Introspection
    # ------------------------------------------------------------------ #

    def _get_multiscale_layers(self) -> list:
        """Return all layers that are currently multiscale."""
        return [layer for layer in self.viewer.layers if getattr(layer, "multiscale", False)]

    def _get_managed_layer_names(self) -> list[str]:
        """Return names of all layers we manage (multiscale or cached)."""
        names = set(self._multiscale_cache.keys())
        for layer in self.viewer.layers:
            if getattr(layer, "multiscale", False):
                names.add(layer.name)
        return list(names)

    def _get_level_shapes(self) -> list[tuple]:
        """Get the shape of each pyramid level from available data."""
        for layer in self.viewer.layers:
            if getattr(layer, "multiscale", False):
                return [d.shape for d in layer.data]
        for info in self._multiscale_cache.values():
            return [d.shape for d in info["data"]]
        return []

    # ------------------------------------------------------------------ #
    #  Cache Management
    # ------------------------------------------------------------------ #

    def _cache_all_multiscale_layers(self) -> None:
        """Cache all current multiscale layers.

        Forces default_blending on every cached layer regardless of
        what napari may have set, since napari often overrides blending
        before the widget even initializes.
        """
        for layer in self.viewer.layers:
            if getattr(layer, "multiscale", False):
                self._cache_layer(layer)

        # Force default blending on ALL cached layers
        for name in self._multiscale_cache:
            self._multiscale_cache[name]["kwargs"]["blending"] = self.default_blending

    def _cache_layer(self, layer: Any) -> None:
        """Cache multiscale data and visual properties for a layer.

        Only caches if the layer is multiscale and not already cached.
        """
        if layer.name in self._multiscale_cache:
            return
        if not getattr(layer, "multiscale", False):
            return

        kw: dict[str, Any] = {
            "name": layer.name,
            "visible": layer.visible,
            "opacity": layer.opacity,
            "blending": self.default_blending,
        }
        layer_type = type(layer).__name__

        if layer_type == "Image":
            kw["colormap"] = layer.colormap.name
            kw["contrast_limits"] = list(layer.contrast_limits)
            if hasattr(layer, "rendering"):
                kw["rendering"] = layer.rendering
            if hasattr(layer, "interpolation2d"):
                kw["interpolation2d"] = layer.interpolation2d
            if hasattr(layer, "interpolation3d"):
                kw["interpolation3d"] = layer.interpolation3d

        self._multiscale_cache[layer.name] = {
            "data": layer.data,
            "scale": list(layer.scale),
            "kwargs": kw,
            "type": layer_type,
        }

    def _sync_non_blending_from_layers(self) -> None:
        """Sync cached properties from current layers, EXCLUDING blending.

        Blending is only updated via set_blending() to avoid capturing
        napari's forced translucent_no_depth override.
        """
        for layer in self.viewer.layers:
            if layer.name not in self._multiscale_cache:
                continue
            c = self._multiscale_cache[layer.name]
            c["kwargs"]["visible"] = layer.visible
            c["kwargs"]["opacity"] = layer.opacity

            if type(layer).__name__ == "Image":
                c["kwargs"]["colormap"] = layer.colormap.name
                c["kwargs"]["contrast_limits"] = list(layer.contrast_limits)
                if hasattr(layer, "rendering"):
                    c["kwargs"]["rendering"] = layer.rendering
                if hasattr(layer, "interpolation2d"):
                    c["kwargs"]["interpolation2d"] = layer.interpolation2d
                if hasattr(layer, "interpolation3d"):
                    c["kwargs"]["interpolation3d"] = layer.interpolation3d

    def set_blending(self, blending: str) -> None:
        """Explicitly set blending for all managed layers.

        This is the ONLY way blending gets updated in the cache,
        preventing napari's 3D override from contaminating it.

        Parameters
        ----------
        blending : str
            Blending mode, e.g. 'additive', 'translucent', 'opaque'.
        """
        self.default_blending = blending
        for name in self._multiscale_cache:
            self._multiscale_cache[name]["kwargs"]["blending"] = blending
        for layer in self.viewer.layers:
            if layer.name in self._multiscale_cache:
                try:
                    layer.blending = blending
                except Exception:
                    pass

    # ------------------------------------------------------------------ #
    #  Blending Fix
    # ------------------------------------------------------------------ #

    def _fix_all_blending(self) -> None:
        """Force correct blending on ALL managed layers."""
        for layer in self.viewer.layers:
            if layer.name in self._multiscale_cache:
                target = self._multiscale_cache[layer.name]["kwargs"].get("blending", self.default_blending)
                try:
                    layer.blending = target
                except Exception:
                    pass

    def _schedule_blending_fix(self) -> None:
        """Schedule multiple blending fix attempts after layer swaps."""
        QTimer.singleShot(50, self._fix_all_blending)
        QTimer.singleShot(200, self._fix_all_blending)
        QTimer.singleShot(500, self._fix_all_blending)
        QTimer.singleShot(1000, self._fix_all_blending)

    # ------------------------------------------------------------------ #
    #  UI Refresh
    # ------------------------------------------------------------------ #

    def _refresh(self) -> None:
        """Rebuild combo box and info labels."""
        if self._updating:
            return
        self._updating = True

        try:
            self.combo.blockSignals(True)
            self.combo.clear()

            shapes = self._get_level_shapes()
            if not shapes:
                self.combo.addItem("No multiscale layers")
                self.combo.setEnabled(False)
                self.info_label.setText("")
                self.mode_label.setText("")
                self.layers_label.setText("")
                self.combo.blockSignals(False)
                return

            self.combo.setEnabled(True)
            for i, shape in enumerate(shapes):
                shape_str = " x ".join(str(s) for s in shape)
                voxel_count = int(np.prod(shape))
                mem_mb = voxel_count * 2 / (1024 * 1024)
                self.combo.addItem(f"Level {i}: {shape_str}  (~{mem_mb:.0f} MB)", i)

            if self.selected_level < len(shapes):
                self.combo.setCurrentIndex(self.selected_level)
            else:
                self.selected_level = len(shapes) - 1
                self.combo.setCurrentIndex(self.selected_level)

            self.combo.blockSignals(False)

            ndisplay = self.viewer.dims.ndisplay
            if ndisplay == 3:
                self.mode_label.setText(f"3D mode: rendering level {self.selected_level}")
            else:
                self.mode_label.setText("2D mode: automatic multiscale")

            n_managed = len(self._get_managed_layer_names())
            self.layers_label.setText(f"{n_managed} multiscale layer(s) managed")

            sel = self.selected_level
            if sel < len(shapes):
                voxel_count = int(np.prod(shapes[sel]))
                mem_mb = voxel_count * 2 / (1024 * 1024)
                self.info_label.setText(f"Active: Level {sel} -- ~{mem_mb:.0f} MB per layer")

        finally:
            self._updating = False

    # ------------------------------------------------------------------ #
    #  Event Handlers
    # ------------------------------------------------------------------ #

    def _on_ndisplay_changed(self, event: Any = None) -> None:
        """Handle 2D/3D mode switch."""
        if self.viewer.dims.ndisplay == 3:
            self._load_single_level(self.selected_level)
        else:
            self._restore_multiscale()
        self._refresh()

    def _on_level_changed(self, index: int) -> None:
        """Handle user selecting a different resolution level."""
        if index < 0 or self._updating:
            return

        level = self.combo.itemData(index)
        if level is None:
            return
        self.selected_level = level

        if self.viewer.dims.ndisplay == 3:
            self._sync_non_blending_from_layers()
            self._reload_single_level(self.selected_level)

        self._refresh()

    def _on_layers_changed(self, event: Any = None) -> None:
        """Handle layers added or removed."""
        if self._replacing:
            return
        self._cache_all_multiscale_layers()
        self._refresh()

    # ------------------------------------------------------------------ #
    #  Loading: Single Level (for 3D)
    # ------------------------------------------------------------------ #

    def _load_single_level(self, level: int) -> None:
        """Replace multiscale layers with single-level arrays."""
        to_replace = [(i, layer) for i, layer in enumerate(self.viewer.layers) if getattr(layer, "multiscale", False)]
        if not to_replace:
            return

        self._sync_non_blending_from_layers()

        self._replacing = True
        try:
            for _i, layer in reversed(to_replace):
                self._cache_layer(layer)
                self._replace_with_level(layer.name, level)
        finally:
            self._replacing = False

        self._schedule_blending_fix()

    def _reload_single_level(self, level: int) -> None:
        """Reload all managed layers at a new level while already in 3D."""
        to_replace = []
        for i, layer in enumerate(self.viewer.layers):
            if layer.name in self._multiscale_cache:
                to_replace.append((i, layer.name))

        if not to_replace:
            return

        self._replacing = True
        try:
            for _i, name in reversed(to_replace):
                self._replace_with_level(name, level)
        finally:
            self._replacing = False

        self._schedule_blending_fix()

    def _replace_with_level(self, name: str, level: int) -> None:
        """Replace a single layer with data from a specific pyramid level."""
        cache = self._multiscale_cache.get(name)
        if cache is None:
            return

        lvl = min(level, len(cache["data"]) - 1)
        arr = cache["data"][lvl]

        # Compute scale to align in world coordinates
        s0 = np.array(cache["data"][0].shape, dtype=float)
        sl = np.array(arr.shape, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(sl > 0, s0 / sl, 1.0)
        base_scale = np.array(cache["scale"], dtype=float)
        new_scale = (base_scale * rel[: len(base_scale)]).tolist()

        kw = dict(cache["kwargs"])
        kw["scale"] = new_scale
        # Remove blending -- handled entirely by _fix_all_blending
        kw.pop("blending", None)

        # Find existing layer and record its index to preserve stacking order
        existing = None
        existing_idx = None
        for idx, layer in enumerate(self.viewer.layers):
            if layer.name == name:
                existing = layer
                existing_idx = idx
                break

        # Add new single-level layer first, then remove the old one to avoid
        # a missing-layer window if the add fails
        try:
            if cache["type"] == "Labels":
                self.viewer.add_labels(arr, **kw)
            else:
                self.viewer.add_image(arr, **kw)
        except ValueError as exc:
            logger.warning("Could not add layer '%s' at level %d: %s", name, level, exc)
            return

        # Remove the old layer now that the replacement was added successfully
        if existing is not None:
            self.viewer.layers.remove(existing)

        # Re-insert the new layer at the original stacking position
        if existing_idx is not None:
            current_idx = len(self.viewer.layers) - 1
            if current_idx != existing_idx:
                try:
                    self.viewer.layers.move(current_idx, existing_idx)
                except Exception:
                    pass

    # ------------------------------------------------------------------ #
    #  Loading: Multiscale (for 2D)
    # ------------------------------------------------------------------ #

    def _restore_multiscale(self) -> None:
        """Restore cached multiscale layers when switching to 2D."""
        if not self._multiscale_cache:
            return

        self._sync_non_blending_from_layers()

        self._replacing = True
        try:
            for original_idx, layer in reversed(list(enumerate(self.viewer.layers))):
                name = layer.name
                if name not in self._multiscale_cache:
                    continue
                if getattr(layer, "multiscale", False):
                    continue

                cache = self._multiscale_cache[name]
                kw = dict(cache["kwargs"])
                kw["scale"] = cache["scale"]
                kw["multiscale"] = True
                kw.pop("blending", None)

                # Add the multiscale layer first, then remove the single-level one
                try:
                    if cache["type"] == "Labels":
                        self.viewer.add_labels(cache["data"], **kw)
                    else:
                        self.viewer.add_image(cache["data"], **kw)
                except Exception as exc:
                    logger.warning("Could not restore multiscale layer '%s': %s", name, exc)
                    continue

                self.viewer.layers.remove(layer)

                # Restore original stacking order
                current_idx = len(self.viewer.layers) - 1
                if current_idx != original_idx:
                    try:
                        self.viewer.layers.move(current_idx, original_idx)
                    except Exception:
                        pass
        finally:
            self._replacing = False

        self._schedule_blending_fix()

    # ------------------------------------------------------------------ #
    #  Cleanup
    # ------------------------------------------------------------------ #

    def cleanup(self) -> None:
        """Disconnect signals and release cached data."""
        try:
            self.combo.currentIndexChanged.disconnect(self._on_level_changed)
            self.viewer.dims.events.ndisplay.disconnect(self._on_ndisplay_changed)
            self.viewer.layers.events.inserted.disconnect(self._on_layers_changed)
            self.viewer.layers.events.removed.disconnect(self._on_layers_changed)
        except (TypeError, RuntimeError):
            pass
        self._multiscale_cache.clear()


# ---------------------------------------------------------------------- #
#  Convenience launcher
# ---------------------------------------------------------------------- #


def add_resolution_widget(
    viewer: Any,
    area: str = "right",
    default_blending: str = "additive",
) -> ResolutionScaleWidget:
    """Add the resolution scale widget to a napari viewer.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    area : str
        Dock area: 'right', 'left', 'bottom', or 'top'.
    default_blending : str
        Default blending mode for all managed layers.
        Overrides whatever napari sets. Default: 'additive'.

    Returns
    -------
    ResolutionScaleWidget
        The widget instance.
    """
    widget = ResolutionScaleWidget(
        viewer,
        default_blending=default_blending,
    )
    dw = viewer.window.add_dock_widget(widget, area=area, name="Resolution Scale")
    _apply_dock_features(dw)
    return widget
