"""PyTorch CUDA allocator settings and cache release for the segmentation stages.

``expandable_segments:True`` lets PyTorch's caching allocator grow and shrink mapped segments
instead of caching fixed-size blocks, so memory reserved for Cellpose's variable-size dynamics
buffers tracks what is allocated. PyTorch reads the setting once, when the allocator is first
configured (at CUDA initialisation, not at ``import torch``), so it has to be in the
environment before the first CUDA allocation of the process.

PyTorch reads ``PYTORCH_CUDA_ALLOC_CONF`` when it is set (even to an empty string) and
``PYTORCH_ALLOC_CONF`` otherwise, so the setting goes into whichever of the two PyTorch will
read. A user's own ``expandable_segments`` value is kept, other keys are kept, and nothing is
added for ``backend:cudaMallocAsync``, which has no expandable segments.

Under WSL2 nothing is set: there the setting breaks CUDA initialisation (torch 2.12.1+cu132,
CUDA 13.2: the first CUDA tensor raises ``CUDA driver error: unknown error``). Native Linux and
native Windows are unchanged.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import MutableMapping

from bfs2.utils.wsl import is_wsl

logger = logging.getLogger(__name__)

EXPANDABLE_SEGMENTS = "expandable_segments:True"
# In the order PyTorch looks for them.
ALLOC_CONF_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")

WSL_SKIP_REASON = (
    "PyTorch expandable segments break CUDA initialisation under WSL2 ('CUDA driver error: unknown error'); "
    "leaving the allocator at its default"
)

_warned_too_late = False
_logged_wsl = False


def with_expandable_segments(conf: str) -> str | None:
    """``conf`` with ``expandable_segments:True`` appended, or None when ``conf`` already decides it.

    None means: the user set ``expandable_segments`` themselves (to any value), or chose the
    ``cudaMallocAsync`` backend. Keys are compared the way PyTorch's tokenizer reads them
    (surrounding whitespace ignored); the user's text is kept verbatim.
    """
    entries = [entry for entry in conf.split(",") if entry.strip()]
    for entry in entries:
        key, _, value = entry.partition(":")
        key, value = key.strip(), value.strip()
        if key == "expandable_segments" or (key == "backend" and value == "cudaMallocAsync"):
            return None
    if not entries:
        return EXPANDABLE_SEGMENTS
    return f"{conf.rstrip().rstrip(',')},{EXPANDABLE_SEGMENTS}"


def _torch_cuda_initialized() -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and bool(torch.cuda.is_initialized())


def ensure_expandable_segments(environ: MutableMapping[str, str] | None = None) -> str | None:
    """Turn on PyTorch's expandable segments for this process unless the user decided otherwise.

    Returns the variable it set, or None when it left the environment alone (under WSL2,
    already configured, ``cudaMallocAsync``, or too late because CUDA is already initialised
    here; WSL2 and too-late are logged once).
    """
    global _warned_too_late, _logged_wsl
    if is_wsl():
        if not _logged_wsl:
            _logged_wsl = True
            logger.info(WSL_SKIP_REASON)
        return None
    env = os.environ if environ is None else environ
    name = next((var for var in ALLOC_CONF_VARS if var in env), ALLOC_CONF_VARS[0])
    updated = with_expandable_segments(env.get(name, ""))
    if updated is None:
        return None
    if _torch_cuda_initialized():
        if not _warned_too_late:
            _warned_too_late = True
            logger.info(
                f"PyTorch CUDA is already initialised in this process, so {name}={updated!r} would "
                f"have no effect; set it before launching BFS to use expandable segments."
            )
        return None
    env[name] = updated
    logger.info(f"Set {name}={updated} for the segmentation run")
    return name


def release_torch_cuda_cache() -> None:
    """``torch.cuda.empty_cache()`` if this process has initialised CUDA; never imports torch.

    Returns the blocks PyTorch cached during a Cellpose run to the driver, so the CuPy stages
    that follow (object filter, upsample, harmonisation) can allocate them.
    """
    if _torch_cuda_initialized():
        sys.modules["torch"].cuda.empty_cache()
