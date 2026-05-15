"""Qt dock-widget helpers for napari.

These helpers patch napari's ``QtViewerDockWidget`` / ``QDockWidget`` so the
"float this panel" button produces a window that the OS can move and resize.
They live in ``bfs2.utils`` rather than ``bfs2.visualization`` so that other
packages (notably ``bfs2.classification`` and the Streamlit pages) can call
them without creating an import cycle through ``bfs2.visualization``'s public
``__init__``.

Imports of ``qtpy`` happen lazily inside the functions so that this module
can be imported in headless / non-Qt environments without dragging Qt in.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def apply_dock_features(dw: Any) -> None:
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

    from qtpy.QtCore import Qt, QTimer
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
    """Apply :func:`apply_dock_features` to every QDockWidget in a napari viewer.

    Call this immediately after creating a napari viewer to fix up
    napari's built-in dock widgets — most importantly the Layer Controls
    and Layer List panels, but also Console, Plugin docks, etc. These
    built-ins have the same "stuck floating window" bug as our custom
    widgets when the "float this panel" button is clicked.

    Because ``apply_dock_features`` has an idempotency guard, this
    helper is safe to call multiple times and safe to call even for
    docks that have already been patched individually.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer whose main window should have all its current
        dock widgets patched.
    """
    try:
        from qtpy.QtCore import QTimer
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
                    apply_dock_features(dock)
            except Exception as exc:
                logger.debug("Could not scan-and-patch viewer docks: %s", exc)

        # Initial scan — catches napari's built-in Layer Controls, Layer
        # List, Console.
        _scan_and_patch()
        # Deferred re-scans catch any docks that napari adds after
        # Viewer() returns (e.g., plugin docks, or built-ins reconstructed
        # via visibilityChanged). apply_dock_features is idempotent via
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
