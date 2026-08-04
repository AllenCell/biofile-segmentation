"""Tests for the Resolution Scale Widget.

Exercises the pure-logic surface of ``ResolutionScaleWidget`` using a
Qt widget instance backed by a fake napari viewer. We never actually
start napari — the widget only needs a viewer shaped object with
``dims.events.ndisplay`` / ``layers.events.inserted|removed`` signals
and a list-like ``layers`` container.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

# qtpy raises QtBindingsNotFoundError (NOT ImportError) when it is installed but
# no Qt bindings are present — which importorskip("qtpy") would not catch, turning
# a headless CI run into a collection error. Guard the import directly so the
# module skips cleanly when qtpy is missing OR has no usable bindings.
try:
    import qtpy  # noqa: F401
except Exception as _qtpy_import_exc:  # pragma: no cover — CI without qtpy/bindings
    pytest.skip(
        f"qtpy unavailable: {_qtpy_import_exc}",
        allow_module_level=True,
    )

# Qt apps need an offscreen platform in headless CI runners.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication  # noqa: F401
except Exception as _qt_import_exc:  # pragma: no cover — CI lacks Qt libs
    pytest.skip(
        f"Qt widgets cannot be loaded in this environment: {_qt_import_exc}",
        allow_module_level=True,
    )


class _FakeEvent:
    """Minimal stand-in for a napari Event that exposes ``connect``/``disconnect``."""

    def __init__(self) -> None:
        self._handlers: list = []

    def connect(self, fn) -> None:
        self._handlers.append(fn)

    def disconnect(self, fn) -> None:
        try:
            self._handlers.remove(fn)
        except ValueError:
            pass

    def emit(self, *args, **kwargs) -> None:
        for handler in list(self._handlers):
            handler(*args, **kwargs)


class _FakeLayersEvents:
    def __init__(self) -> None:
        self.inserted = _FakeEvent()
        self.removed = _FakeEvent()


class _FakeLayers(list):
    def __init__(self) -> None:
        super().__init__()
        self.events = _FakeLayersEvents()

    def coerce_name(self, name: str) -> str:
        """Mirror napari LayerList._coerce_name: append " [N]" on collision."""
        existing = {layer.name for layer in self}
        if name not in existing:
            return name
        i = 1
        while f"{name} [{i}]" in existing:
            i += 1
        return f"{name} [{i}]"

    def move(self, src: int, dst: int) -> None:
        """Reorder in place, as napari's LayerList.move does."""
        self.insert(dst, self.pop(src))


class _FakeLayer:
    """Duck-typed napari layer; the widget only reads these attributes."""

    def __init__(self, data: Any, **kwargs: Any) -> None:
        """Capture the layer kwargs the widget replays on a resolution swap."""
        self.data = data
        self.name = kwargs.get("name", "")
        self.visible = kwargs.get("visible", True)
        self.opacity = kwargs.get("opacity", 1.0)
        self.scale = list(kwargs.get("scale", []) or [])
        self.blending = kwargs.get("blending", "additive")
        self.multiscale = bool(kwargs.get("multiscale", False))


class _FakeDimsEvents:
    def __init__(self) -> None:
        self.ndisplay = _FakeEvent()


class _FakeDims:
    def __init__(self, ndisplay: int = 2) -> None:
        self.ndisplay = ndisplay
        self.events = _FakeDimsEvents()


class _FakeWindow:
    def __init__(self) -> None:
        self.docked: list[tuple[Any, str, str]] = []

    def add_dock_widget(self, widget: Any, area: str = "right", name: str = "") -> None:
        self.docked.append((widget, area, name))


class _FakeViewer:
    def __init__(self, ndisplay: int = 2) -> None:
        self.layers = _FakeLayers()
        self.dims = _FakeDims(ndisplay=ndisplay)
        self.window = _FakeWindow()
        self.added: list[tuple[str, Any, dict]] = []

    def _add(self, kind: str, data, kwargs: dict) -> _FakeLayer:
        """Insert like napari does: uniquify the name, append, return the layer."""
        self.added.append((kind, data, kwargs))
        kwargs = dict(kwargs)
        kwargs["name"] = self.layers.coerce_name(kwargs.get("name", ""))
        layer = _FakeLayer(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_image(self, data, **kwargs) -> _FakeLayer:
        """Add an image layer and return it, like napari."""
        return self._add("image", data, kwargs)

    def add_labels(self, data, **kwargs) -> _FakeLayer:
        """Add a labels layer and return it, like napari."""
        return self._add("labels", data, kwargs)


@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.mark.unit
@pytest.mark.gui
def test_resolution_scale_widget_init_with_empty_viewer(qapp):
    """Widget initializes cleanly against an empty viewer."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    widget = ResolutionScaleWidget(viewer)

    assert widget.selected_level == 0
    assert widget.default_blending == "additive"
    # Combo populated with the "no multiscale" placeholder
    assert widget.combo.count() >= 1
    assert not widget.combo.isEnabled()
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_resolution_scale_widget_populates_levels_from_multiscale_layer(qapp):
    """A multiscale layer populates the combo with one entry per level."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()

    # Fake multiscale layer: three pyramid levels (halving Z/Y/X)
    class _Layer:
        name = "pos1"
        multiscale = True
        visible = True
        opacity = 1.0
        scale = [1.0, 1.0, 1.0]
        data = [
            np.zeros((32, 128, 128), dtype=np.uint16),
            np.zeros((16, 64, 64), dtype=np.uint16),
            np.zeros((8, 32, 32), dtype=np.uint16),
        ]

    viewer.layers.append(_Layer())

    widget = ResolutionScaleWidget(viewer)
    # One combo entry per pyramid level
    assert widget.combo.count() == 3
    assert widget.combo.isEnabled()
    # Cache captured the layer
    assert "pos1" in widget._multiscale_cache
    assert widget._multiscale_cache["pos1"]["kwargs"]["blending"] == "additive"
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_resolution_scale_widget_set_blending_updates_cache(qapp):
    """set_blending mutates the cached blending for every managed layer."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()

    class _Layer:
        name = "pos1"
        multiscale = True
        visible = True
        opacity = 1.0
        scale = [1.0]
        data = [np.zeros((4, 4, 4), dtype=np.uint16)]
        blending = "additive"

    viewer.layers.append(_Layer())

    widget = ResolutionScaleWidget(viewer)
    widget.set_blending("translucent")

    assert widget.default_blending == "translucent"
    assert widget._multiscale_cache["pos1"]["kwargs"]["blending"] == "translucent"
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_resolution_scale_widget_cleanup_clears_cache(qapp):
    """cleanup drops cached layers and disconnects handlers."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()

    class _Layer:
        name = "pos1"
        multiscale = True
        visible = True
        opacity = 1.0
        scale = [1.0]
        data = [np.zeros((4, 4, 4), dtype=np.uint16)]

    viewer.layers.append(_Layer())

    widget = ResolutionScaleWidget(viewer)
    assert widget._multiscale_cache
    widget.cleanup()
    assert widget._multiscale_cache == {}


@pytest.mark.unit
@pytest.mark.gui
def test_add_resolution_widget_docks_on_viewer(qapp):
    """The convenience launcher adds the widget as a right-docked panel."""
    from bfs2.visualization.resolution_scale_widget import add_resolution_widget

    viewer = _FakeViewer()
    widget = add_resolution_widget(viewer, area="right")

    assert viewer.window.docked, "Widget should be docked on the viewer window"
    w, area, name = viewer.window.docked[0]
    assert w is widget
    assert area == "right"
    assert "Resolution" in name
    widget.cleanup()


def _multiscale_layer(name: str = "pos1") -> _FakeLayer:
    """A 3-level multiscale layer, matching what the zarr loaders produce."""
    layer = _FakeLayer(
        [
            np.zeros((32, 128, 128), dtype=np.uint16),
            np.zeros((16, 64, 64), dtype=np.uint16),
            np.zeros((8, 32, 32), dtype=np.uint16),
        ],
        name=name,
        scale=[1.0, 1.0, 1.0],
        multiscale=True,
    )
    return layer


@pytest.mark.unit
@pytest.mark.gui
def test_replace_with_level_keeps_original_layer_name(qapp):
    """Switching to 3D must not leave the layer renamed to "pos1 [1]".

    napari uniquifies names on insert, and the widget adds the replacement
    before removing the original. The cache is keyed on the original name, so a
    rename silently drops the layer out of management.
    """
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)

    widget._load_single_level(1)

    assert [layer.name for layer in viewer.layers] == ["pos1"]
    assert "pos1" in widget._multiscale_cache
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_reload_single_level_still_manages_layer_after_first_swap(qapp):
    """A second level change must still find the layer (was a silent no-op)."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)

    widget._load_single_level(1)
    widget._reload_single_level(2)

    assert [layer.name for layer in viewer.layers] == ["pos1"]
    # Level 2 of the pyramid is the 8x32x32 array.
    assert viewer.layers[0].data.shape == (8, 32, 32)
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_restore_multiscale_returns_original_name(qapp):
    """Going back to 2D restores a multiscale layer under the original name."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)

    widget._load_single_level(1)
    widget._restore_multiscale()

    assert [layer.name for layer in viewer.layers] == ["pos1"]
    assert viewer.layers[0].multiscale is True
    assert len(viewer.layers[0].data) == 3
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_replace_with_level_preserves_stacking_order(qapp):
    """The replacement layer keeps the original's position in the layer list."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer("first"))
    viewer.layers.append(_multiscale_layer("second"))
    widget = ResolutionScaleWidget(viewer)

    widget._load_single_level(1)

    assert [layer.name for layer in viewer.layers] == ["first", "second"]
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_swapped_layers_keep_cache_true(qapp):
    """Rebuilt layers must keep cache=True for Dask-backed data.

    The primary loaders set it; dropping it on every 3D swap re-reads chunks on
    each slice.
    """
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)

    widget._load_single_level(1)
    widget._restore_multiscale()

    assert viewer.added, "expected the widget to rebuild the layer"
    assert all(kwargs.get("cache") is True for _kind, _data, kwargs in viewer.added)
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_cache_refreshed_when_same_name_holds_new_data(qapp):
    """A re-used layer name with different data must not keep the old arrays.

    _cache_layer used to early-return on any cached name, so a same-named layer
    carrying a new scene's arrays kept the previous entry.
    """
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)
    first_data = widget._multiscale_cache["pos1"]["data"]

    replacement = _multiscale_layer()
    viewer.layers[0] = replacement
    widget._cache_layer(replacement)

    assert widget._multiscale_cache["pos1"]["data"] is replacement.data
    assert widget._multiscale_cache["pos1"]["data"] is not first_data
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_cache_not_rebuilt_when_data_unchanged(qapp):
    """Re-caching the same layer keeps the entry, so pre-swap properties survive."""
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    layer = _multiscale_layer()
    viewer.layers.append(layer)
    widget = ResolutionScaleWidget(viewer)

    widget._multiscale_cache["pos1"]["kwargs"]["opacity"] = 0.25
    widget._cache_layer(layer)

    assert widget._multiscale_cache["pos1"]["kwargs"]["opacity"] == 0.25
    widget.cleanup()


@pytest.mark.unit
@pytest.mark.gui
def test_cache_pruned_when_layers_removed(qapp):
    """A scene switch must not leave the previous scene's arrays cached.

    Layer names repeat across scenes, and _cache_layer early-returns on a name
    it already holds -- so a stale entry would render the old scene in 3D.
    """
    from bfs2.visualization.resolution_scale_widget import ResolutionScaleWidget

    viewer = _FakeViewer()
    viewer.layers.append(_multiscale_layer())
    widget = ResolutionScaleWidget(viewer)
    first_data = widget._multiscale_cache["pos1"]["data"]

    # Scene switch: the loader clears the viewer, then adds same-named layers.
    viewer.layers.clear()
    widget._on_layers_changed()
    assert widget._multiscale_cache == {}

    viewer.layers.append(_multiscale_layer())
    widget._on_layers_changed()

    assert widget._multiscale_cache["pos1"]["data"] is not first_data
    widget.cleanup()
