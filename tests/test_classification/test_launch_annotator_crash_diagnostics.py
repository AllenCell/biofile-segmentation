"""The standalone annotator launcher must be self-diagnosing on a hard crash.

A Qt/PySide6 segfault never reaches Python's excepthook, and redirected stdout
is block-buffered, so without both of these a crashed annotation session leaves
an empty launch log — which is exactly what "it froze and died with no error
message" looks like.

Both are enabled inside the module rather than via PYTHONFAULTHANDLER /
PYTHONUNBUFFERED, so ``python -m bfs2.scripts.launch_annotator`` and the
Streamlit page that spawns it are diagnosable with no environment setup.
"""

from __future__ import annotations

import faulthandler
import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def preserve_faulthandler():
    """Restore faulthandler to exactly the state the test found it in.

    These tests reload the launcher, which enables faulthandler as a global
    side effect, and one of them deliberately disables it first. Leaving
    either state behind would leak into unrelated tests.
    """
    was_enabled = faulthandler.is_enabled()
    yield
    if was_enabled:
        faulthandler.enable()
    else:
        faulthandler.disable()


@pytest.mark.unit
def test_importing_launch_annotator_enables_faulthandler():
    """Test that importing the launcher installs the native-crash handler."""
    module = importlib.import_module("bfs2.scripts.launch_annotator")

    # Re-run the module body from a known-disabled state, so this can't pass
    # merely because something earlier in the session enabled it.
    faulthandler.disable()
    importlib.reload(module)

    assert faulthandler.is_enabled()


@pytest.mark.unit
def test_importing_launch_annotator_line_buffers_stdout():
    """Test that stdout is line-buffered so the log tail survives a crash."""
    module = importlib.import_module("bfs2.scripts.launch_annotator")

    class _FakeStdout:
        def __init__(self):
            self.line_buffering = False

        def reconfigure(self, *, line_buffering=False):
            self.line_buffering = line_buffering

    fake = _FakeStdout()
    real_stdout = sys.stdout
    try:
        sys.stdout = fake  # type: ignore[assignment]
        importlib.reload(module)
    finally:
        sys.stdout = real_stdout

    assert fake.line_buffering is True, "launcher did not line-buffer stdout"


@pytest.mark.unit
def test_line_buffering_failure_does_not_break_import():
    """Test that an stdout without reconfigure() still imports cleanly.

    Some embedded/redirected streams do not implement reconfigure; losing the
    launcher entirely would be far worse than losing the buffering tweak.
    """
    module = importlib.import_module("bfs2.scripts.launch_annotator")

    class _NoReconfigure:
        pass

    real_stdout = sys.stdout
    try:
        sys.stdout = _NoReconfigure()  # type: ignore[assignment]
        importlib.reload(module)  # must not raise
    finally:
        sys.stdout = real_stdout


@pytest.mark.unit
def test_all_napari_crash_logs_target_the_project_logs_dir():
    """Test that every napari/annotator log path points at <project_root>/logs.

    Three separate launch paths write crash logs (Visualize page, Classification
    page, and the annotator's own error handler). They previously scattered
    across the mask dir and performance_reports/, so a crash left the user
    hunting. Keep them converged on one directory.
    """
    import inspect

    import bfs2.scripts.launch_annotator as annotator
    import bfs2.ui.streamlit_app.pages.classification as classification
    import bfs2.ui.streamlit_app.pages.visualize as visualize

    for module in (annotator, classification, visualize):
        source = inspect.getsource(module)
        # One token each would pass whenever either happened to be absent;
        # the pair only means anything together.
        assert "napari_launch_log" not in source, (
            f"{module.__name__} still writes napari logs under performance_reports/napari_launch_log"
        )

    assert 'project_root / "logs"' in inspect.getsource(annotator)
    assert 'project_root / "logs"' in inspect.getsource(classification)
    assert 'Path(project_root) / "logs"' in inspect.getsource(visualize)


@pytest.mark.unit
def test_launch_log_filenames_do_not_collide_between_pages():
    """Test that the two pages use distinct log filenames.

    They now share one directory, so identical names would let two launches in
    the same second truncate each other's log.
    """
    import inspect

    import bfs2.ui.streamlit_app.pages.classification as classification
    import bfs2.ui.streamlit_app.pages.visualize as visualize

    assert '"annotator_launch_"' in inspect.getsource(classification)
    assert '"napari_launch_"' in inspect.getsource(visualize)


@pytest.mark.unit
def test_launch_logs_are_created_exclusively_not_truncated():
    """Test that log filenames can't collide on rapid repeat launches.

    Microseconds made a collision unlikely but still left mode "w" deciding
    the outcome, so a double-clicked launch button could truncate the first
    launch's log. Exclusive creation makes the filesystem arbitrate instead.
    """
    import inspect

    import bfs2.ui.streamlit_app.pages.classification as classification
    import bfs2.ui.streamlit_app.pages.visualize as visualize

    for module in (classification, visualize):
        source = inspect.getsource(module)
        assert "open_new_log_file(" in source, (
            f"{module.__name__} builds its own log filename; a timestamp is not an identifier"
        )
        assert '.strftime("%Y%m%d_%H%M%S_%f")' not in source, (
            f"{module.__name__} still derives the log name from a bare timestamp"
        )


@pytest.mark.gui
def test_gui_watchdog_dumps_stack_when_the_event_loop_stalls(tmp_path):
    """Test that a wedged Qt event loop produces a traceback in the log.

    faulthandler.enable() only fires on a fatal signal, so a "(not
    responding)" window writes nothing. The watchdog is the only thing that
    reports a hang.
    """
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError, but NOT a
        # ModuleNotFoundError. pytest 9.1 narrowed importorskip's default to
        # ModuleNotFoundError, so without this it propagates and ERRORS.
        exc_type=ImportError,
    )
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import os, sys, time
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from qtpy.QtCore import QTimer
        from qtpy.QtWidgets import QApplication
        from bfs2.scripts.launch_annotator import install_gui_watchdog

        app = QApplication.instance() or QApplication([])
        assert install_gui_watchdog(timeout_s=1.0, tick_ms=200)

        def wedge():
            time.sleep(4)          # block the GUI thread
            app.quit()

        QTimer.singleShot(400, wedge)
        app.exec() if hasattr(app, "exec") else app.exec_()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-u", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    combined = proc.stdout + proc.stderr

    assert "Timeout" in combined, f"watchdog did not fire on a stalled loop:\n{combined[-2000:]}"
    assert "in wedge" in combined, f"dump did not name the blocking frame:\n{combined[-2000:]}"
    assert proc.returncode == 0, "watchdog must be diagnostic only, not kill the process"


@pytest.mark.gui
def test_gui_watchdog_stays_quiet_while_the_loop_is_healthy(tmp_path):
    """Test that a running event loop never triggers a dump.

    The re-arm has to outpace the timeout, or every healthy session would fill
    its log with stacks of a working process.
    """
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError, but NOT a
        # ModuleNotFoundError. pytest 9.1 narrowed importorskip's default to
        # ModuleNotFoundError, so without this it propagates and ERRORS.
        exc_type=ImportError,
    )
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import os, sys
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from qtpy.QtCore import QTimer
        from qtpy.QtWidgets import QApplication
        from bfs2.scripts.launch_annotator import install_gui_watchdog

        app = QApplication.instance() or QApplication([])
        assert install_gui_watchdog(timeout_s=1.0, tick_ms=200)
        QTimer.singleShot(3000, app.quit)      # 3x the timeout, loop kept alive
        app.exec() if hasattr(app, "exec") else app.exec_()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-u", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    combined = proc.stdout + proc.stderr

    assert "Timeout" not in combined, f"watchdog fired on a healthy event loop:\n{combined[-2000:]}"


@pytest.mark.gui
def test_gui_watchdog_rejects_a_tick_slower_than_its_timeout():
    """Test the misconfiguration that would dump on every healthy session."""
    # Skip BEFORE importing launch_annotator: that import pulls in the Qt
    # stack, so on a bindingless runner it would raise before the guard below
    # ever ran, turning a skip into an error.
    pytest.importorskip(
        "qtpy.QtWidgets",
        reason="no Qt binding installed",
        # qtpy raises QtBindingsNotFoundError — an ImportError, but NOT a
        # ModuleNotFoundError. pytest 9.1 narrowed importorskip's default to
        # ModuleNotFoundError, so without this it propagates and ERRORS.
        exc_type=ImportError,
    )
    from bfs2.scripts.launch_annotator import install_gui_watchdog

    with pytest.raises(ValueError, match="must be shorter"):
        install_gui_watchdog(timeout_s=1.0, tick_ms=5000)


@pytest.mark.unit
def test_napari_async_can_be_disabled_by_the_environment():
    """Test that NAPARI_ASYNC is a default, not a hard override.

    Async slicing runs a worker thread that delivers slice results into
    QtViewer; a py-spy dump of a wedged annotator caught it mid-delivery while
    the main thread was blocked in the dims-slider update. Forcing the env var
    made the only known workaround require a code edit.
    """
    import inspect

    import bfs2.scripts.launch_annotator as annotator
    import bfs2.ui.streamlit_app.pages.visualize as visualize

    for module in (annotator, visualize):
        assert 'os.environ.setdefault("NAPARI_ASYNC"' in inspect.getsource(module), (
            f"{module.__name__} must let the environment override NAPARI_ASYNC"
        )

    # The annotator is a 2D tool: async slicing off unless explicitly asked for.
    annotator_source = inspect.getsource(annotator)
    assert 'os.environ.setdefault("NAPARI_ASYNC", "0")' in annotator_source
    # ...and --async_slicing is how a 3D session turns it back on.
    assert "--async_slicing" in annotator_source
    assert 'os.environ["NAPARI_ASYNC"] = "1"' in annotator_source, "the opt-in flag must actually set it"

    # The visualize page derives it from whether 3D was requested.
    assert 'os.environ["NAPARI_ASYNC"]' not in inspect.getsource(visualize), (
        "visualize must not force NAPARI_ASYNC; it derives the default from viz_3d"
    )


# --------------------------------------------------------------------------
# Template vs annotations-file class reconciliation.
#
# The annotation template is chosen in a different tab from the annotations
# file, so picking a mismatched one is easy. It used to REPLACE the class
# list, which put every already-saved label outside the template — annotated
# cells then rendered in the default grey with nothing in the log to explain
# it. The annotations file is the authority; a template may only add.
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_template_gains_classes_the_annotations_file_already_uses():
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.scripts.launch_annotator import extend_template_with_annotation_classes

    template = AnnotationTemplate()
    template.classes = []
    template.add_class("interphase")

    added = extend_template_with_annotation_classes(template, ["interphase", "anaphase", "telophase"])

    assert added == ["anaphase", "telophase"]
    assert set(template.class_names) >= {"interphase", "anaphase", "telophase"}


@pytest.mark.unit
def test_a_matching_template_is_left_alone():
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.scripts.launch_annotator import extend_template_with_annotation_classes

    template = AnnotationTemplate()
    names_before = list(template.class_names)

    assert extend_template_with_annotation_classes(template, names_before) == []
    assert list(template.class_names) == names_before


@pytest.mark.unit
def test_added_classes_keep_their_saved_color():
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.scripts.launch_annotator import extend_template_with_annotation_classes

    template = AnnotationTemplate()
    template.classes = []

    extend_template_with_annotation_classes(template, ["mystery"], {"mystery": "#ff00ff"})

    assert [c.color for c in template.classes if c.name == "mystery"] == ["#ff00ff"]


@pytest.mark.unit
def test_duplicate_names_in_the_annotations_file_are_added_once():
    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.scripts.launch_annotator import extend_template_with_annotation_classes

    template = AnnotationTemplate()
    template.classes = []

    added = extend_template_with_annotation_classes(template, ["dup", "dup"])

    assert added == ["dup"]
    assert template.class_names.count("dup") == 1


@pytest.mark.unit
def test_duplicate_colors_in_an_existing_template_are_repaired():
    """Older files hold two classes on one color; the canvas cannot show that."""
    import inspect

    from bfs2.classification.annotations import AnnotationTemplate
    from bfs2.classification.class_palette import assign_distinct_colors, find_duplicate_colors
    from bfs2.scripts import launch_annotator

    source = inspect.getsource(launch_annotator.main)
    assert "find_duplicate_colors(_template_colors)" in source
    assert "cls.color = _repaired[cls.name]" in source
    assert "existing_class_colors = {**(existing_class_colors or {}), **_repaired}" in source, (
        "state colors take priority over the template in get_class_colors(), so repairing "
        "only the template would leave the duplicates painted on the canvas"
    )

    # The repair itself: two classes sharing green come back distinct, and the
    # first one listed keeps the contested color.
    template = AnnotationTemplate()
    template.classes = []
    template.add_class("prophase", color="#00FF00")
    template.add_class("apoptotic", color="#00FF00")
    colors = {cls.name: cls.color for cls in template.classes}
    assert find_duplicate_colors(colors)

    repaired = assign_distinct_colors(list(colors), colors)

    assert repaired["prophase"] == "#00FF00"
    assert repaired["apoptotic"] != "#00FF00"
    assert not find_duplicate_colors(repaired)


@pytest.mark.unit
def test_the_annotator_mirrors_its_output_into_the_project_jsonl():
    """Its events are prints, so without the mirror the JSONL stays empty.

    The wiring lives in the ``__main__`` block, which cannot be imported, so
    this reads the source: order matters, and getting it wrong is silent.
    """
    from pathlib import Path

    import bfs2.scripts.launch_annotator as la

    source = Path(la.__file__).read_text(encoding="utf-8")

    assert "mirror_prints_to_log()" in source, "the annotator does not mirror its output"
    configure_at = source.index("configure_logging(log_dir=")
    mirror_at = source.index("mirror_prints_to_log()")
    main_at = source.index("        main(\n")
    assert configure_at < mirror_at, (
        "the mirror must be installed AFTER configure_logging: the console handler binds "
        "to the real stdout at construction, which is what stops it writing back through "
        "the replacement"
    )
    assert mirror_at < main_at, "logging must be up before the annotator starts printing"
    assert "_restore_console()" in source.split("finally:")[-1], (
        "a partial line buffered at exit would be lost from the JSONL"
    )
