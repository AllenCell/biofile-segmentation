"""The DeepCellMorpho profiling algorithms BFS runs: the fork's package when installed, else BFS's copy.

Both expose the same two modules, ``retrieval`` (copairs PNSB / PNSBW / NSCB) and ``postprocess``
(sphering, robust MAD, Harmony, pycytominer feature selection). ``SOURCE`` names which one loaded,
and it is written into every profiling manifest.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def _load() -> tuple[ModuleType, ModuleType, str]:
    try:
        return (
            importlib.import_module("deepcellmorpho.profiling.postprocess"),
            importlib.import_module("deepcellmorpho.profiling.retrieval"),
            "deepcellmorpho",
        )
    except ImportError:
        from .vendored import postprocess as vendored_postprocess
        from .vendored import retrieval as vendored_retrieval

        return vendored_postprocess, vendored_retrieval, "vendored"


postprocess, retrieval, SOURCE = _load()

__all__ = ["SOURCE", "postprocess", "retrieval"]
