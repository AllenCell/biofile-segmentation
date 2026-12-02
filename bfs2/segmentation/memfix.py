"""Opt-in switches for the bounded-memory Cellpose segmentation path (``seg_memfix``).

Each change to the segmentation path that bounds host or GPU memory sits behind its own
token. With no token listed, segmentation runs the code it ran before these changes. Every
token is exact: masks are bitwise those of the unswitched code (see each module's docstring).

| token        | what it changes                                                                 |
|--------------|---------------------------------------------------------------------------------|
| ``pct``      | contrast-stretch percentiles from exact streaming order statistics              |
|              | (:mod:`bfs2.utils.order_stats`): np.percentile's values without copying the volume |
| ``lean``     | Cellpose evaluation without the flow picture BFS discards, flows released before |
|              | mask building (:mod:`bfs2.segmentation.cellpose_eval`)                           |
| ``input``    | keep only the input's shape after downsampling, downsample without the edge-pad |
|              | copy, release the ROI views                                                      |
| ``read``     | read TIFF inputs with parallel strip reads (``read_tiff_volume``)               |
| ``alloc``    | PyTorch expandable segments; torch cache and CuPy pool released between stages  |
| ``upsample`` | the downsampled masks' upsample to full resolution in z-slabs: the GPU holds one |
|              | slab sized from its free memory, the CPU fallback one slab of transients         |
| ``band``     | band-streamed Cellpose ``run_3D`` with host RAM bounded by ``seg_band_ram_gb``   |
|              | (:mod:`bfs2.segmentation.band_run3d`); implies ``lean``                          |
| ``block``    | block-wise flow following and mask building                                      |
|              | (:mod:`bfs2.segmentation.blockwise_dynamics`)                                    |
| ``block_cuda`` | with ``block`` on a GPU: follow flows block-wise with BFS's CuPy kernel        |
|              | (:mod:`bfs2.segmentation.cuda_grid_sample`); implies ``block``                   |
| ``ooc``      | out-of-core 3-D flows segmentation: input, network output, flows and masks on a |
|              | scratch disk, host RAM bounded by ``seg_ooc_ram_gb``, masks streamed to the      |
|              | output TIFF (:mod:`bfs2.segmentation.ooc`); a path of its own                    |

Tokens come from the run's ``seg_memfix`` parameter (comma-separated; a project CSV row) or
from the environment variable ``BFS_SEG_MEMFIX``, which wins when it is set to a non-empty value
(benchmarks, one-off runs). The band and out-of-core settings work the same way: ``seg_band_ram_gb`` /
``BFS_SEG_BAND_RAM_GB``, ``seg_band_dir`` / ``BFS_SEG_BAND_DIR``, ``seg_ooc_ram_gb`` /
``BFS_SEG_OOC_RAM_GB`` and ``seg_ooc_dir`` / ``BFS_SEG_OOC_DIR``.

The run's parameters are taken once per segmentation entry point (:func:`configure`) and hold for
the whole process, worker threads included: Cellpose runs on the scheduler's threads, which a
context variable would not reach.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

ENV = "BFS_SEG_MEMFIX"
PARAM = "seg_memfix"

TOKENS: dict[str, str] = {
    "pct": "stretch percentiles from exact streaming order statistics",
    "lean": "Cellpose eval without the flow picture; flows released before mask building",
    "input": "keep only the input's shape after downsampling; pad-free downsample; ROI views released",
    "read": "parallel strip reads of TIFF inputs",
    "alloc": "PyTorch expandable segments; torch cache and CuPy pool released between stages",
    "upsample": "label upsample to full resolution in z-slabs (GPU slabs sized from free memory)",
    "band": "band-streamed Cellpose run_3D, host RAM bounded by seg_band_ram_gb (implies lean)",
    "block": "block-wise flow following and mask building",
    "block_cuda": "with block on a GPU: CuPy flow-following kernel (implies block)",
    "ooc": "out-of-core 3-D flows segmentation on a scratch disk, host RAM bounded by seg_ooc_ram_gb",
}
#: A token that only works inside another feature's code path turns that feature on too.
IMPLIES: dict[str, str] = {"band": "lean", "block_cuda": "block"}

#: name -> (environment variable, CSV parameter)
SETTINGS: dict[str, tuple[str, str]] = {
    "band_ram_gb": ("BFS_SEG_BAND_RAM_GB", "seg_band_ram_gb"),
    "band_dir": ("BFS_SEG_BAND_DIR", "seg_band_dir"),
    "ooc_ram_gb": ("BFS_SEG_OOC_RAM_GB", "seg_ooc_ram_gb"),
    "ooc_dir": ("BFS_SEG_OOC_DIR", "seg_ooc_dir"),
}


@dataclass(frozen=True)
class _Config:
    value: str = ""
    settings: Mapping[str, str] = field(default_factory=dict)


_config = _Config()


def parse(value: str | None) -> frozenset[str]:
    """The tokens of a ``seg_memfix`` value, implied ones included; raises on an unknown token."""
    names = {t.strip().lower() for t in (value or "").split(",") if t.strip()}
    unknown = names - TOKENS.keys()
    if unknown:
        raise ValueError(
            f"{PARAM}={value!r}: unknown token(s) {', '.join(sorted(unknown))}. "
            f"Use a comma-separated subset of: {', '.join(TOKENS)} (empty = off)."
        )
    for token, implied in IMPLIES.items():
        if token in names:
            names.add(implied)
    return frozenset(names)


def _text(value: Any) -> str:
    """A parameter value as stripped text; None and a float NaN (a blank pandas cell) are empty."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def parse_ram_gb(value: Any, param: str = "seg_band_ram_gb") -> float | None:
    """A RAM budget (``seg_band_ram_gb``, ``seg_ooc_ram_gb``) as GiB, None for empty (auto); raises unless it is > 0."""
    text = _text(value)
    if not text or text.lower() == "none":
        return None
    try:
        gb = float(text)
    except ValueError:
        gb = float("nan")
    if not (gb > 0 and math.isfinite(gb)):
        raise ValueError(f"{param}={value!r}: expected a number of GiB > 0, or empty for automatic")
    return gb


def configure(params: Mapping[str, Any] | None) -> None:
    """Take this run's ``seg_memfix`` and band settings from its parameters (validated)."""
    global _config
    params = params or {}
    value = _text(params.get(PARAM))
    parse(value)
    settings = {name: _text(params.get(param)) for name, (_env, param) in SETTINGS.items()}
    parse_ram_gb(settings["band_ram_gb"])
    parse_ram_gb(settings["ooc_ram_gb"], "seg_ooc_ram_gb")
    _config = _Config(value, settings)
    if value and _env_value() is not None:
        logger.info(f"{ENV}={os.environ[ENV]!r} overrides {PARAM}={value!r} from the run's parameters")


def _env_value() -> str | None:
    value = os.environ.get(ENV, "")
    return value if value.strip() else None


def tokens() -> frozenset[str]:
    """The tokens in force: ``$BFS_SEG_MEMFIX`` if set, else the configured ``seg_memfix``."""
    return parse(_env_value() or _config.value)


def enabled(token: str) -> bool:
    """True when ``token`` (or a token that implies it) is in force."""
    if token not in TOKENS:
        raise ValueError(f"unknown {PARAM} token {token!r}; known: {', '.join(TOKENS)}")
    return token in tokens()


def setting(name: str) -> str:
    """A band / out-of-core setting: its environment variable if set, else the run's parameter, else ``""``."""
    env_name, _param = SETTINGS[name]
    return os.environ.get(env_name, "").strip() or _config.settings.get(name, "")


def describe() -> dict[str, Any]:
    """What is in force and where it came from, for manifests and benchmark records."""
    if _env_value() is not None:
        source = f"env {ENV}"
    elif _config.value:
        source = PARAM
    else:
        source = "off"
    return {
        "tokens": sorted(tokens()),
        "source": source,
        "settings": {name: setting(name) for name in SETTINGS},
        # what "alloc" actually left for PyTorch: nothing under WSL2 (see bfs2.utils.torch_memory)
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF")),
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("BFS_SEG_")},
    }
