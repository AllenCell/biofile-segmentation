"""Tests for the mid-drag guard on the floating-dock native-frame refresh.

``apply_dock_features`` strips ``FramelessWindowHint`` from a floated dock so
the OS draws a real title bar. That refresh must NOT run while a drag-to-float
is still in flight: ``setWindowFlags`` reparents the widget and drops the mouse
grab that ``QDockWidget``'s drag state machine ends the drag with, so the panel
stays stuck to the cursor and never drops on mouse release.

``topLevelChanged(True)`` fires for both the float *button* (mouse already
released) and drag-to-float (button still held), which is why the refresh is
gated on the live button state rather than on the signal alone.
"""

from __future__ import annotations

import os

import pytest

# Qt needs an offscreen platform on headless runners.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp():
    # qtpy itself imports without a binding and only raises on submodule
    # access, so skipping on "qtpy" alone would ERROR on a bindingless CI
    # rather than skip. Resolve the binding here.
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError, but NOT a
        # ModuleNotFoundError. pytest 9.1 narrowed importorskip's default to
        # ModuleNotFoundError, so without this it propagates and ERRORS.
        exc_type=ImportError,
    )
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def floating_dock(qapp):
    """A floated QDockWidget carrying a custom title bar, as napari builds it.

    The custom title bar is what makes Qt choose non-native decoration and set
    ``FramelessWindowHint`` — without it the refresh has nothing to do.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QDockWidget, QLabel, QMainWindow, QTextEdit

    window = QMainWindow()
    window.setCentralWidget(QTextEdit())
    dock = QDockWidget("dock")
    dock.setWidget(QTextEdit())
    dock.setTitleBarWidget(QLabel("custom title"))  # napari's QtCustomTitleBar
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    window.show()
    qapp.processEvents()

    dock.setFloating(True)
    qapp.processEvents()

    yield window, dock

    # Tests that hold a drag leave a retry timer queued. pytest tears fixtures
    # down in reverse order, so monkeypatch has already restored the real
    # _drag_in_progress (no button held) by the time we get here — drain until
    # the chain runs itself out, rather than leaving a timer to fire into a
    # closed dock during some later test. Runs even if the test failed.
    _drain(qapp, 400)
    window.close()
    _drain(qapp, 50)


def _is_frameless(dock) -> bool:
    from qtpy.QtCore import Qt

    return bool(dock.windowFlags() & Qt.WindowType.FramelessWindowHint)


def _drain(qapp, ms: int) -> None:
    """Spin the event loop long enough for the refresh timers to fire."""
    from qtpy.QtCore import QDeadlineTimer, QEventLoop

    deadline = QDeadlineTimer(ms)
    while not deadline.hasExpired():
        qapp.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)


@pytest.mark.gui
def test_floating_dock_with_custom_titlebar_is_frameless(floating_dock):
    """Test that the refresh has real work to do (guards against dead code).

    If Qt ever stops setting FramelessWindowHint here, the refresh becomes a
    no-op and the rest of these tests would pass vacuously.
    """
    _, dock = floating_dock
    assert _is_frameless(dock)


@pytest.mark.gui
def test_native_frame_refresh_deferred_while_drag_in_progress(qapp, floating_dock, monkeypatch):
    """Test that window flags are left alone while a mouse button is held.

    This is the stuck-to-cursor bug: mutating flags mid-drag breaks the drag.
    """
    from bfs2.utils import qt_dock

    monkeypatch.setattr(qt_dock, "_drag_in_progress", lambda: True)

    _, dock = floating_dock
    qt_dock.apply_dock_features(dock)
    dock.topLevelChanged.emit(True)
    _drain(qapp, 800)

    assert _is_frameless(dock), "refresh ran mid-drag and would have broken the drag"


@pytest.mark.gui
def test_native_frame_refresh_runs_once_drag_finishes(qapp, floating_dock, monkeypatch):
    """Test that the refresh still fires after the button is released."""
    from bfs2.utils import qt_dock

    held = [True]
    monkeypatch.setattr(qt_dock, "_drag_in_progress", lambda: held[0])

    _, dock = floating_dock
    qt_dock.apply_dock_features(dock)
    dock.topLevelChanged.emit(True)
    _drain(qapp, 400)
    assert _is_frameless(dock), "should still be waiting on the drag"

    held[0] = False  # user releases the mouse
    _drain(qapp, 800)

    assert not _is_frameless(dock), "native frame should be restored after the drag"


@pytest.mark.gui
def test_native_frame_refresh_survives_a_long_drag(qapp, floating_dock, monkeypatch):
    """Test that a drag held well past the recheck interval still recovers.

    _schedule_refresh fires three timers; if each started its own retry chain
    they would share — and exhaust — the budget several times faster than
    _DRAG_RECHECK_LIMIT implies, and a slow drag would end with the panel
    left frameless and unmovable.
    """
    from bfs2.utils import qt_dock

    held = [True]
    monkeypatch.setattr(qt_dock, "_drag_in_progress", lambda: held[0])
    # One chain: 40 * 50 ms = 2.0 s of budget, comfortably outlasting the
    # 1.2 s drag below. Three competing chains burn the shared budget in
    # ~0.67 s and would give up mid-drag.
    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_MS", 50)
    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_LIMIT", 40)

    _, dock = floating_dock
    qt_dock.apply_dock_features(dock)
    dock.topLevelChanged.emit(True)

    _drain(qapp, 1200)  # a deliberate, slow drag
    assert _is_frameless(dock), "should still be waiting on the drag"

    held[0] = False
    _drain(qapp, 400)

    assert not _is_frameless(dock), "native frame not restored after a long drag"


@pytest.mark.gui
def test_drag_retry_runs_as_a_single_chain(qapp, floating_dock, monkeypatch):
    """Test that the three refresh timers collapse into one retry chain.

    Without the pending-retry guard each would poll independently, tripling
    the tick rate and the budget burn.
    """
    from bfs2.utils import qt_dock

    calls = [0]

    def counting():
        calls[0] += 1
        return True

    monkeypatch.setattr(qt_dock, "_drag_in_progress", counting)
    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_MS", 100)
    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_LIMIT", 1000)

    _, dock = floating_dock
    qt_dock.apply_dock_features(dock)
    dock.topLevelChanged.emit(True)
    _drain(qapp, 1000)

    # 3 initial timers (0/100/500 ms) + ~10 ticks of ONE 100 ms chain.
    # Three independent chains would land near 30+.
    assert calls[0] <= 20, f"retry chains multiplied ({calls[0]} checks in 1 s)"


@pytest.mark.gui
def test_native_frame_refresh_gives_up_after_recheck_limit(qapp, floating_dock, monkeypatch):
    """Test that a permanently-held button cannot loop timers forever."""
    from bfs2.utils import qt_dock

    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_MS", 1)
    monkeypatch.setattr(qt_dock, "_DRAG_RECHECK_LIMIT", 3)

    calls = [0]

    def always_dragging():
        calls[0] += 1
        return True

    monkeypatch.setattr(qt_dock, "_drag_in_progress", always_dragging)

    _, dock = floating_dock
    qt_dock.apply_dock_features(dock)
    dock.topLevelChanged.emit(True)
    _drain(qapp, 500)

    # 3 scheduled rechecks on top of the initial 0/100/500 ms attempts; the
    # point is that it terminates rather than growing without bound.
    assert calls[0] < 30, f"recheck timers did not terminate ({calls[0]} calls)"


@pytest.mark.gui
def test_drag_in_progress_false_when_no_button_held(qapp):
    """Test the predicate reports no drag when the mouse is idle."""
    from bfs2.utils.qt_dock import _drag_in_progress

    assert _drag_in_progress() is False


@pytest.mark.gui
def test_maximize_napari_window_maximizes_a_main_window(qapp):
    """Test that the helper actually maximizes, via the napari window lookup."""
    from qtpy.QtWidgets import QMainWindow, QTextEdit

    from bfs2.utils.qt_dock import maximize_napari_window

    window = QMainWindow()
    window.setCentralWidget(QTextEdit())
    window.show()
    qapp.processEvents()

    class _FakeViewer:
        class window:
            _qt_window = window

    try:
        assert maximize_napari_window(_FakeViewer(), delays_ms=()) is True
        qapp.processEvents()
        assert window.isMaximized()
    finally:
        window.close()


@pytest.mark.unit
def test_maximize_napari_window_tolerates_a_viewer_without_a_window():
    """Test that a viewer we can't reach into doesn't break the launch."""
    from bfs2.utils.qt_dock import maximize_napari_window

    class _Headless:
        window = None

    assert maximize_napari_window(_Headless(), delays_ms=()) is False


@pytest.mark.unit
def test_find_qt_main_window_falls_back_to_qt_viewer():
    """Test the older-napari path where only qt_viewer is reachable."""
    from bfs2.utils.qt_dock import find_qt_main_window

    sentinel = object()

    class _QtViewer:
        def window(self):
            return sentinel

    class _Viewer:
        class window:
            _qt_window = None
            _qt_viewer = _QtViewer()

    assert find_qt_main_window(_Viewer()) is sentinel
