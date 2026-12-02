"""The shared ``qapp`` fixture keeps one QApplication and destroys each test's windows.

Issue #700: per-module fixtures returned ``QApplication([])`` and dropped it, so
PyQt6 destroyed the application after every Qt test while the test's windows
lived on as reference-cycle garbage. The cyclic GC later freed them at an
arbitrary point -- with no application, under a later one, or on a worker
thread -- and the suite segfaulted about one run in three. The two inner tests
below run in their own pytest process, in order, against the real conftest.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_INNER_TESTS = """
import gc
import weakref

_seen = {}


def test_builds_a_window_that_only_a_reference_cycle_keeps_alive(qapp):
    from qtpy.QtWidgets import QApplication, QMainWindow

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.cycle = self
            self.statusBar().showMessage("hi")

    gc.disable()  # leave the cycle for the fixture, not for an incidental collection
    window = Window()
    window.show()
    _seen["app"] = id(QApplication.instance())
    _seen["window"] = weakref.ref(window)


def test_the_app_survived_and_the_window_did_not(qapp):
    from qtpy.QtWidgets import QApplication

    gc.enable()
    assert QApplication.instance() is not None, "the QApplication was destroyed with the first test"
    assert id(QApplication.instance()) == _seen["app"], "a second QApplication was built"
    assert qapp.topLevelWidgets() == [], "the first test's window outlived it"
    assert _seen["window"]() is None, "the window's wrapper was left for a later GC to free"
"""


def _inner_env() -> dict[str, str]:
    """Environment for the inner pytest: Qt offscreen, and ``bfs2`` from this tree.

    The inner process runs from ``tmp_path``, outside the repo, so without the repo
    root on PYTHONPATH it imports whichever ``bfs2`` is installed -- another
    checkout, or a release whose ``bfs2.utils.memory`` has no ``CGROUP_ROOT`` for
    the copied conftest to patch.
    """
    pythonpath = os.pathsep.join(p for p in (str(_REPO_ROOT), os.environ.get("PYTHONPATH", "")) if p)
    return {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": pythonpath}


@pytest.mark.unit
def test_inner_env_puts_the_repo_root_first_and_keeps_the_callers_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    assert _inner_env()["PYTHONPATH"].split(os.pathsep) == [str(_REPO_ROOT), "elsewhere"]

    monkeypatch.delenv("PYTHONPATH")
    assert _inner_env()["PYTHONPATH"] == str(_REPO_ROOT)


@pytest.mark.gui
def test_qapp_outlives_each_test_and_disposes_its_windows(tmp_path):
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)
    (tmp_path / "conftest.py").write_text(
        (_REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "test_inner.py").write_text(_INNER_TESTS, encoding="utf-8")

    env = _inner_env()
    probe = subprocess.run(
        [sys.executable, "-c", "import bfs2; print(bfs2.__file__)"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env=env,
    )
    location = probe.stdout.strip()  # empty when the import failed; Path("") would resolve to cwd
    assert location and Path(location).resolve().is_relative_to(_REPO_ROOT), (
        f"the inner pytest would test {location or probe.stderr[-2000:]}, not {_REPO_ROOT}"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(tmp_path),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert "2 passed" in proc.stdout


def _load_conftest():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_bfs2_tests_conftest", _REPO_ROOT / "tests" / "conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.gui
def test_dispose_continues_past_a_widget_whose_wrapper_is_dead():
    """One widget whose C++ object is already gone must not abandon the rest.

    A dead wrapper raises RuntimeError from close(); letting that propagate left
    every later window alive -- the reference-cycle garbage #700 exists to clear.
    """
    pytest.importorskip("qtpy.QtCore", reason="no Qt binding installed", exc_type=ImportError)
    conftest = _load_conftest()
    events = []

    class DeadWrapper:
        def close(self):
            raise RuntimeError("Internal C++ object (QMainWindow) already deleted.")

        def deleteLater(self):
            events.append("dead")

    class Window:
        def __init__(self, n):
            self.n = n

        def close(self):
            events.append(f"close{self.n}")

        def deleteLater(self):
            events.append(f"delete{self.n}")

    class App:
        def topLevelWidgets(self):
            return [DeadWrapper(), Window(1), Window(2)]

        def sendPostedEvents(self, *_args):
            events.append("flush")

    conftest._dispose_top_level_widgets(App())

    assert events == ["close1", "delete1", "close2", "delete2", "flush"]
