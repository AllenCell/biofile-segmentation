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

    def add_image(self, data, **kwargs) -> None:
        self.added.append(("image", data, kwargs))

    def add_labels(self, data, **kwargs) -> None:
        self.added.append(("labels", data, kwargs))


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
