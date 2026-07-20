"""Test fixtures / environment shims for preprocessing tests.

The CI interpreter is a free-threaded CPython build that has no prebuilt wheels
for a few native dependencies (OpenCV's ``cv2`` and ``_pylibCZIrw``), and they
cannot be compiled here. Several preprocessing modules import those at module
load time. To keep the pure-Python logic under test runnable, we install small
stand-ins when (and only when) the real module is unavailable.

The ``cv2`` stand-in implements ``subtract`` with the same saturating semantics
the code relies on (clamp-to-zero, dtype preserved), so black-reference math
tests still assert correct values.
"""

from __future__ import annotations

import sys
import types

import numpy as np


def _install_cv2_stub() -> None:
    try:
        import cv2  # noqa: F401

        return
    except ImportError:
        pass

    fake = types.ModuleType("cv2")

    def subtract(a, b, dst=None):
        a = np.asarray(a)
        b = np.asarray(b)
        res = np.maximum(a.astype(np.int64) - b.astype(np.int64), 0)
        if np.issubdtype(a.dtype, np.integer):
            res = np.minimum(res, np.iinfo(a.dtype).max)
        res = res.astype(a.dtype)
        if dst is not None:
            dst[...] = res
            return dst
        return res

    fake.subtract = subtract
    fake.VideoWriter_fourcc = lambda *a: 0

    class _VideoWriter:
        def __init__(self, *a, **k):
            pass

        def write(self, *a, **k):
            pass

        def release(self):
            pass

    fake.VideoWriter = _VideoWriter
    fake.cvtColor = lambda img, code: img
    fake.COLOR_RGB2BGR = 0
    sys.modules["cv2"] = fake


def _install_pylibczirw_stub() -> None:
    try:
        import _pylibCZIrw  # noqa: F401

        return
    except ImportError:
        from unittest.mock import MagicMock

        sys.modules["_pylibCZIrw"] = MagicMock()


_install_cv2_stub()
_install_pylibczirw_stub()
