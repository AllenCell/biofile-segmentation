"""Smoke-test the cp314t PySide6 wheels with napari, in a fresh 3.14t venv.

Run after installing shiboken6 + PySide6_Essentials and napari (no Qt extra):

    python pyside6_smoke.py <expected PySide6 version> [--skip-viewer]

It imports the Qt modules napari and vispy use, starts napari's QApplication,
then builds a napari Viewer without showing it, adds an image and closes it.
The Viewer needs an OpenGL 2 context: the native platform on a Windows desktop,
xcb under Xvfb on Linux. Qt's offscreen plugin cannot create one, and neither
can a Windows CI runner (no OpenGL driver in a service session), so napari's
canvas fails there with any PySide6 build, the official abi3 wheels included.
--skip-viewer stops before the Viewer for those environments.

The generated PySide6 modules declare Py_MOD_GIL_USED, so CPython turns the GIL
back on at import; the script reports that state rather than asserting it,
because vispy re-enables it too.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="expected PySide6.__version__")
    parser.add_argument("--skip-viewer", action="store_true", help="stop before building a napari Viewer")
    args = parser.parse_args(argv)

    if not hasattr(sys, "_is_gil_enabled"):
        print("not a free-threaded-capable interpreter (3.13+)", file=sys.stderr)
        return 1
    print("GIL enabled at start:", sys._is_gil_enabled())

    import numpy
    import PySide6
    from PySide6 import QtCore, QtGui, QtOpenGL, QtOpenGLWidgets, QtSvg, QtSvgWidgets, QtTest, QtWidgets  # noqa: F401

    print("PySide6", PySide6.__version__, "Qt", QtCore.qVersion(), "from", PySide6.__file__)
    print("GIL enabled after PySide6 import:", sys._is_gil_enabled())
    if PySide6.__version__ != args.version:
        print(f"expected PySide6 {args.version}, got {PySide6.__version__}", file=sys.stderr)
        return 1

    import napari
    import napari.qt

    app = napari.qt.get_qapp()
    print("napari", napari.__version__, "QApplication:", type(app).__name__)
    if args.skip_viewer:
        print("Viewer skipped (--skip-viewer): this environment has no OpenGL 2 context")
        return 0

    viewer = napari.Viewer(show=False)
    viewer.add_image(numpy.zeros((8, 8)))
    viewer.close()
    print("napari Viewer(show=False) + add_image + close: ok")
    print("GIL enabled after napari:", sys._is_gil_enabled())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
