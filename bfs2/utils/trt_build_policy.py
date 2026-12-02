"""How much GPU memory TensorRT builds and GPU batches may plan on (label-free, segmentation, denoise).

A fixed 12 GB workspace limit made every engine build on an 8 GB GPU fail with
``OutOfMemory (Requested size was 1024 bytes)``, and the failure repeated each session.

Stdlib only: CI installs no torch, and the Cellpose 3 denoise runner imports this
from its own venv. The callers measure the free VRAM and pass it in.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_WORKSPACE_MB = 12000
MIN_WORKSPACE_MB = 512
# A failed build is retried only once free VRAM has grown by this factor.
FAILED_BUILD_RETRY_FACTOR = 1.25
# Below this much free VRAM an engine build is expected to fail.
LOW_FREE_VRAM_MB = 4000


def fit_batch_to_free_vram(
    requested: int, per_item_mb: float | None, free_mb: float | None, headroom: float = 0.8
) -> int:
    """The largest batch, at most ``requested``, whose peak fits in ``headroom`` of the free VRAM.

    ``per_item_mb`` is the measured peak of one item (a batch of 1), and the peak grows about
    linearly with the batch: the 64x160x160 label-free nuclei net in fp32 peaks at 1.46 GB for
    one patch and 5.82 GB for four. A batch that does not fit is not an error but a
    slowdown: PyTorch keeps releasing and retrying memory, and on an 8 GB GPU that turned a
    0.3 s pass into 28 s. Smaller batches give the same result for per-item models.
    Returns ``requested`` when either measurement is missing.
    """
    requested = max(1, int(requested))
    if not per_item_mb or per_item_mb <= 0 or free_mb is None:
        return requested
    return max(1, min(requested, int(free_mb * headroom // per_item_mb)))


#: Attribute a loaded Cellpose model carries: the largest batch its device fits (see fit_seg_batch_size).
SEG_BATCH_ATTR = "bfs_batch_size"


def fit_seg_batch_size(
    requested: int, per_tile_mb: float | None, fixed_mb: float, usable_mb: float | None, headroom: float = 0.8
) -> int:
    """The Cellpose network batch for a device: ``requested``, or the largest power of two below it that fits.

    ``per_tile_mb`` is what one more tile adds to a forward's peak and ``fixed_mb`` what the forward
    needs on top of that whatever the batch (TensorRT engine weights, activation floor). Measured with
    the full-volume lattice run on 48 GB cards (network + flow following, whole-run monitor): cpsam
    3.9 GB at batch 8, 8.4 GB at 32; cpdino 3.3 GB and 6.3 GB. So cpsam at the default 32 does not
    fit an 8 GB card. A reduced batch is a power of two so a few engine sizes cover every card.
    Returns ``requested`` when a measurement is missing.
    """
    requested = max(1, int(requested))
    if usable_mb is None or not per_tile_mb or per_tile_mb <= 0:
        return requested
    fitted = fit_batch_to_free_vram(requested, per_tile_mb, max(0.0, usable_mb - fixed_mb), headroom)
    if fitted >= requested:
        return requested
    return 1 << (fitted.bit_length() - 1)


def fitted_batch_size(model: object, requested: int) -> int:
    """``requested``, capped at the batch ``model``'s device was fitted to (its engine's maximum, if any)."""
    cap = getattr(model, SEG_BATCH_ATTR, None)
    return min(int(requested), int(cap)) if cap else int(requested)


def warn_if_low_vram(free_mb: int | None) -> None:
    """Say before a build starts that it will probably fail, and what to do about it."""
    if free_mb is not None and free_mb < LOW_FREE_VRAM_MB:
        logger.warning(
            "Only %s MB of GPU memory is free; a TensorRT engine build needs about 3-4 GB "
            "and will probably fail (falling back to PyTorch). Close other GPU applications "
            "and retry with BFS2_TRT_RETRY=1.",
            free_mb,
        )


def pick_workspace_mb(free_mb: int | None) -> int:
    """TensorRT workspace limit: 70% of the free VRAM, capped at ``MAX_WORKSPACE_MB``.

    This is a limit, not an allocation. Measured on a 3D DynUNet (roi 64x160x160,
    batch 4, fp16): the build peaks at ~3 GB of VRAM even with a 12 GB limit, but
    fails with "Could not find any implementation" when the limit is ~2 GB or less
    (3 GB, 4 GB and 6 GB all built). So a small limit is not safer; it is the
    free VRAM itself that has to cover the ~3 GB peak.
    """
    if free_mb is None:
        return MAX_WORKSPACE_MB
    return max(MIN_WORKSPACE_MB, min(MAX_WORKSPACE_MB, int(free_mb * 0.7)))


def failed_marker_path(plan_path: Path) -> Path:
    return plan_path.parent / f"{plan_path.stem}.failed.json"


def should_skip_failed_build(plan_path: Path, free_mb: int | None) -> bool:
    """True when a recorded build failure makes a rebuild pointless right now.

    Failed builds (typically CUDA OOM) used to be retried on every session, each
    costing minutes before falling back to PyTorch. The marker records the free
    VRAM at failure; the build is retried once more memory is available.
    Set ``BFS2_TRT_RETRY=1`` to force a retry.
    """
    if os.environ.get("BFS2_TRT_RETRY", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    marker = failed_marker_path(plan_path)
    if not marker.exists():
        return False
    if free_mb is None:
        return False
    try:
        # A marker that cannot be read as a number must not block builds for good.
        failed_free_mb = int(float(json.loads(marker.read_text(encoding="utf-8"))["free_mb"]))
    except (OSError, ValueError, TypeError, KeyError):
        return False
    if free_mb >= failed_free_mb * FAILED_BUILD_RETRY_FACTOR:
        return False
    logger.warning(
        "Skipping TensorRT build for %s: it failed earlier with %s MB free VRAM and only %s MB is free now. "
        "Free GPU memory or set BFS2_TRT_RETRY=1 to retry; delete %s to forget the failure.",
        plan_path.name,
        failed_free_mb,
        free_mb,
        marker,
    )
    return True


def record_failed_build(plan_path: Path, free_mb: int | None, workspace_mb: int, error: Exception) -> None:
    try:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        failed_marker_path(plan_path).write_text(
            json.dumps(
                {
                    "free_mb": free_mb,
                    "workspace_mb": workspace_mb,
                    "error": str(error),
                    "created": datetime.now(tz=UTC).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        logger.debug("Could not write TRT failed-build marker for %s", plan_path)
