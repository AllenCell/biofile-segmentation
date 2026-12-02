"""Import TensorRT without crashing a free-threaded interpreter."""

from __future__ import annotations

import importlib.util
import sysconfig
from types import ModuleType


def import_tensorrt() -> ModuleType:
    """Return the ``tensorrt`` module, refusing NVIDIA's GIL-only bindings on 3.14t.

    NVIDIA tags its ``tensorrt-cu13-bindings`` wheel ``cp314-none-*``, so uv installs
    it on free-threaded 3.14t too, but the extension is built for the GIL ABI and
    importing it there kills the process -- no exception, so the ``ImportError``
    probes that fall back to eager PyTorch never get a chance. That wheel ships its
    module as ``tensorrt_bindings``; BFS's own cp314t build does not, so finding that
    package (located without importing it) on a free-threaded interpreter is the tell.

    Raises ImportError with the remedy instead, which every caller already treats as
    "TensorRT unavailable".
    """
    if sysconfig.get_config_var("Py_GIL_DISABLED") and importlib.util.find_spec("tensorrt_bindings") is not None:
        raise ImportError(
            "NVIDIA's tensorrt-cu13-bindings wheel is installed, but it is built for the regular (GIL) "
            "Python and importing it on this free-threaded interpreter crashes the process. Remove it "
            "(uv pip uninstall tensorrt tensorrt-cu13 tensorrt-cu13-bindings) and rerun the BFS installer, "
            "which installs the cp314t TensorRT bindings built for free-threaded Python. Until then "
            "TensorRT is unavailable and inference runs on plain PyTorch."
        )
    import tensorrt

    return tensorrt
