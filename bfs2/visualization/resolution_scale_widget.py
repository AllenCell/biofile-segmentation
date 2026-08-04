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

# Dock-feature helpers live in bfs2.utils.qt_dock so that other packages
# (notably bfs2.classification) can use them without importing through
# bfs2.visualization. Re-exported here under the historical names so
# existing call sites keep working.
from bfs2.utils.qt_dock import (
    apply_dock_features as _apply_dock_features,
)
from bfs2.utils.qt_dock import (
    apply_dock_features_to_all_viewer_docks,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ResolutionScaleWidget",
    "_apply_dock_features",
    "add_resolution_widget",
    "apply_dock_features_to_all_viewer_docks",
]


def _restore_layer_name(layer: Any, name: str) -> None:
    """Force *layer* back to *name* after napari's uniquifying insert renamed it."""
    if layer is None or getattr(layer, "name", name) == name:
        return
    try:
        layer.name = name
    except Exception as exc:  # pragma: no cover - defensive, napari-only
        logger.warning("Could not restore layer name '%s': %s", name, exc)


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

        Only caches multiscale layers. An existing entry is refreshed when it
        describes different data: names repeat across scenes, so keeping the
        first entry would replay the previous scene's arrays on the next 3D
        switch. The entry is left alone when the data matches, so the visual
        properties captured before a swap survive it.
        """
        if not getattr(layer, "multiscale", False):
            return
        cached = self._multiscale_cache.get(layer.name)
        if cached is not None and cached["data"] is layer.data:
            return

        kw: dict[str, Any] = {
            "name": layer.name,
            "visible": layer.visible,
            "opacity": layer.opacity,
            "blending": self.default_blending,
            # These layers are Dask-backed; without cache=True every swap loses
            # chunk caching and re-reads on each slice. The primary loaders
            # (napari_viewer.add_image_layer/add_labels_layer) set it, so the
            # replayed kwargs must too or a 3D switch silently degrades them.
            "cache": True,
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
        self._prune_cache()
        self._cache_all_multiscale_layers()
        self._refresh()

    def _prune_cache(self) -> None:
        """Drop cached entries whose layers are no longer in the viewer.

        Layer names repeat across scenes (``f"{scene_id}_C{channel}"``) and the
        scene loader clears the viewer on every switch. Since ``_cache_layer``
        early-returns on a name that is already cached, a stale entry would make
        the next 3D switch render the *previous* scene's arrays.
        """
        live = {layer.name for layer in self.viewer.layers}
        for name in [n for n in self._multiscale_cache if n not in live]:
            del self._multiscale_cache[name]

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
                new_layer = self.viewer.add_labels(arr, **kw)
            else:
                new_layer = self.viewer.add_image(arr, **kw)
        except ValueError as exc:
            logger.warning("Could not add layer '%s' at level %d: %s", name, level, exc)
            return

        # Remove the old layer now that the replacement was added successfully
        if existing is not None:
            self.viewer.layers.remove(existing)

        # napari's LayerList uniquifies names on insert, so adding before the
        # removal renamed the new layer to "<name> [1]". Restore the intended
        # name now that the collision is gone -- _multiscale_cache is keyed on
        # it, and _reload_single_level/_restore_multiscale look layers up by
        # name, so a renamed layer silently drops out of management.
        _restore_layer_name(new_layer, name)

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
                        new_layer = self.viewer.add_labels(cache["data"], **kw)
                    else:
                        new_layer = self.viewer.add_image(cache["data"], **kw)
                except Exception as exc:
                    logger.warning("Could not restore multiscale layer '%s': %s", name, exc)
                    continue

                self.viewer.layers.remove(layer)

                # See _replace_with_level: undo napari's uniquifying rename now
                # that the single-level layer of the same name is gone.
                _restore_layer_name(new_layer, name)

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
