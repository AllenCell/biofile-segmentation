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

# How long to wait between re-checks while a dock drag is in flight, and how
# many times to re-check before giving up (~30 s). The cap only exists so a
# button state that reads permanently stuck can't leave a timer bouncing
# forever — it is not meant to be reachable by a real drag, because giving up
# leaves the panel frameless and unmovable, the very bug this module fixes.
# Someone dragging a panel around hunting for a drop spot can easily spend
# several seconds, so keep this generous.
_DRAG_RECHECK_MS = 150
_DRAG_RECHECK_LIMIT = 200


def _drag_in_progress() -> bool:
    """Return True while a mouse button is held, i.e. mid drag-to-float.

    Distinguishes napari's two paths to a floating dock:

    * The "float this panel" **button** emits on mouse *release*, so by the
      time our deferred timer runs no button is down.
    * **Drag-to-float** emits ``topLevelChanged(True)`` during the unplug,
      while the left button is still held and Qt's dock drag state machine
      owns a mouse grab.

    Only the second case must be left alone — see the warning in
    :func:`apply_dock_features`.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    return QApplication.mouseButtons() != Qt.MouseButton.NoButton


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

       **The refresh must never run mid-drag.** ``topLevelChanged(True)``
       also fires during *drag*-to-float, while the left button is still
       held, and ``setWindowFlags`` there breaks Qt's dock drag state
       machine: the panel stays stuck to the cursor and won't drop on
       mouse release. :func:`_drag_in_progress` gates it.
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

    # Re-check budget for the mid-drag deferral in
    # _refresh_floating_native_frame; reset on each new float transition.
    # `retry_pending` keeps that to a SINGLE chain: _schedule_refresh fires
    # three timers, and without it each one would start its own chain and
    # burn the shared budget three times faster than _DRAG_RECHECK_LIMIT
    # implies — a drag longer than that would give up and leave the panel
    # frameless, which is the bug this whole module exists to prevent.
    drag_rechecks = [0]
    retry_pending = [False]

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

    def _schedule_drag_retry() -> None:
        """Queue exactly one re-check for after the drag finishes.

        No-ops if a retry is already in flight, so the three timers
        _schedule_refresh fires collapse into a single chain and the budget
        below really is ``_DRAG_RECHECK_LIMIT * _DRAG_RECHECK_MS``.
        """
        if retry_pending[0]:
            return
        # Both bail-outs below leave the dock frameless, i.e. visibly broken
        # for the user (no OS title bar, no resize grips), so they warn rather
        # than whisper at DEBUG — the console runs at INFO.
        if drag_rechecks[0] >= _DRAG_RECHECK_LIMIT:
            logger.warning(
                "Dock %r: drag re-check limit reached (%d/%d); leaving the floating "
                "panel frameless, so it may not be movable or resizable",
                dw.objectName(),
                drag_rechecks[0],
                _DRAG_RECHECK_LIMIT,
            )
            return
        drag_rechecks[0] += 1
        retry_pending[0] = True
        try:
            QTimer.singleShot(_DRAG_RECHECK_MS, _drag_retry)
        except Exception as exc:
            retry_pending[0] = False
            logger.warning(
                "Dock %r: could not schedule drag re-check after %d/%d attempts (%s); "
                "leaving the floating panel frameless",
                dw.objectName(),
                drag_rechecks[0],
                _DRAG_RECHECK_LIMIT,
                exc,
            )

    def _drag_retry() -> None:
        retry_pending[0] = False
        _refresh_floating_native_frame()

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
            # CRITICAL: never re-create the window mid-drag. setWindowFlags()
            # reparents (and on Windows destroys/recreates) the native window,
            # which drops the mouse grab QDockWidget's drag state machine uses
            # to end the drag — the release never arrives, so the panel stays
            # glued to the cursor and cannot be dropped. Wait for the button.
            if _drag_in_progress():
                _schedule_drag_retry()
                return
            drag_rechecks[0] = 0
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
        drag_rechecks[0] = 0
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


def find_qt_main_window(viewer: Any) -> Any | None:
    """Locate napari's Qt main window, across the API shapes napari has used.

    Returns None when it cannot be found; every caller here is best-effort and
    must not break the viewer over a failed lookup.
    """
    window = getattr(viewer, "window", None)
    if window is None:
        return None
    # Preferred: _qt_window attribute on napari's Window.
    qt_window = getattr(window, "_qt_window", None)
    if qt_window is not None:
        return qt_window
    # Older/newer napari variants: try qt_viewer's window
    qt_viewer = getattr(window, "_qt_viewer", None) or getattr(window, "qt_viewer", None)
    if qt_viewer is not None:
        try:
            return qt_viewer.window()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Could not reach the main window via qt_viewer: %s", exc)
    return None


def maximize_napari_window(viewer: Any, delays_ms: tuple[int, ...] = (0, 250, 1000)) -> bool:
    """Open the viewer maximized, and hold it there through startup churn.

    napari only persists window geometry on a *clean* close, so a session that
    is killed (or a first-ever run) opens at napari's default size. Worse, its
    own restore path calls ``resize()`` before applying the maximized state,
    and a ``resize()`` on a maximized window silently un-maximizes it — which
    is also what happens when docks added afterwards force a larger layout.

    So maximize now and re-assert on a few short delays, the same way
    :func:`apply_dock_features` wins its race with napari's dock setup.

    Deliberately does NOT keep enforcing after startup: the user restoring the
    window down is a legitimate thing to do, and fighting that would be worse
    than the problem.
    """
    qt_window = find_qt_main_window(viewer)
    if qt_window is None:
        logger.debug("Could not locate napari main window to maximize")
        return False

    def _maximize() -> None:
        try:
            if not qt_window.isMaximized():
                qt_window.showMaximized()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Could not maximize the napari window: %s", exc)

    _maximize()
    try:
        from qtpy.QtCore import QTimer

        for delay in delays_ms:
            if delay:
                QTimer.singleShot(delay, _maximize)
    except Exception as exc:  # noqa: BLE001 - a missing Qt binding must not block launch
        logger.debug("Could not schedule maximize re-assertions: %s", exc)
    return True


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

        qt_window = find_qt_main_window(viewer)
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
