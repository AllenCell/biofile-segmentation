"""``CellposeModel.eval`` for BFS, without the flow picture and without idle flow buffers.

``CellposeModel.eval`` (Cellpose 4.2) returns ``masks, [plot.dx_to_circ(dP), dP, cellprob],
styles``. BFS keeps only the masks, yet eval builds the RGB flow picture first: about 40 bytes
per Cellpose voxel of temporaries on top of every flow buffer, plus a 3-byte-per-voxel image,
and seconds per Gvox. Its buffers also outlive their last use: the whole network output ``yf``
(16 B/voxel, held through ``cellprob``) and the smoothed flows (12 B/voxel) stay alive through
flow following and mask building, next to ``dynamics.compute_masks``'s own ``dP * mask / 5.``.

:func:`run_cellpose_eval` runs eval's steps in eval's order on the same arrays, calling the
same Cellpose functions, and returns only the masks:

* no ``dx_to_circ``;
* for ``do_3D`` it thresholds ``cellprob`` once and then drops it, so ``yf`` is freed as soon
  as the flows are smoothed (or copied), and it builds the scaled foreground flows
  ``dP * (cellprob > t) / 5.`` in the smoothed buffer itself. Flow following gets exactly
  the array it got before; the flows are released before mask building.

The masks are identical by construction: every value that reaches Cellpose's
``follow_flows``, ``get_masks_torch`` and ``fill_holes_and_remove_small_masks`` is computed
by the same numpy operations on the same inputs. Nothing here touches the network.

The network stage stays Cellpose's ``_run_net`` unless the ``band`` token is in force (``seg_memfix``,
:mod:`bfs2.segmentation.memfix`): then :func:`bfs2.segmentation.band_run3d.run_net_3d` streams
``run_3D`` over bands of y rows with host RAM bounded by a band (``yf`` itself in RAM or
memory-mapped). Its ``yf`` is Cellpose's bit for bit when the network's output for a tile does not
depend on the rest of its batch beyond what the batch policy reproduces (default: the batch size);
see band_run3d. ``anchor`` (``seg_tile_grid`` = ``anchored``) runs the network on the anchored grid over a region
of the whole volume (:func:`~bfs2.segmentation.band_run3d.run_net_3d_anchored` / ``run_net_2d_anchored``; with
``seg_tile_grid_halo``, over real context beyond it) and follows the flows in pixel units (``blockwise_dynamics``
``dynamics="pixel"``).

The 3-D mask stage stays Cellpose's ``follow_flows`` + ``get_masks_torch`` unless the ``block``
token is in force: then :func:`bfs2.segmentation.blockwise_dynamics.compute_masks_blockwise` builds
the same masks block by block, reading the (smoothed) flows and the thresholded foreground through a
block source, so with ``band`` the flows can stay in the band path's memory-mapped ``yf``.

The replicated bodies are pinned: :func:`lean_eval_supported` accepts a model only when the
installed Cellpose's ``CellposeModel.eval``, ``CellposeModel._compute_masks``,
``dynamics.resize_and_compute_masks`` and ``dynamics.compute_masks`` have the source they
were validated against (Cellpose 4.2.1.1). Anything else runs ``model.eval`` unchanged.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import logging
import os
import threading
import time
from typing import Any

import numpy as np

from bfs2.segmentation import band_run3d, blockwise_dynamics

logger = logging.getLogger(__name__)

#: sha256 over the source of the four Cellpose functions this module replicates, in
#: ``_REPLICATED`` order, for Cellpose 4.2.1.1. A different value means Cellpose changed code
#: this module copies, so :func:`lean_eval_supported` refuses and ``model.eval`` runs instead.
VALIDATED_CELLPOSE_SOURCE_SHA256 = "2357c7e65ca42a1fe571a0838062471a71d3283c140cf2589126e96d1c39b77b"
VALIDATED_CELLPOSE_VERSION = "4.2.1.1"

_fingerprint_lock = threading.Lock()
_fingerprint_matches: bool | None = None


def cellpose_source_fingerprint() -> str:
    """sha256 over the source of the Cellpose functions :func:`run_cellpose_eval` replicates."""
    from cellpose import dynamics, models

    digest = hashlib.sha256()
    for fn in (
        models.CellposeModel.eval,
        models.CellposeModel._compute_masks,
        dynamics.resize_and_compute_masks,
        dynamics.compute_masks,
    ):
        digest.update(inspect.getsource(fn).encode())
    return digest.hexdigest()


def _cellpose_matches_validated_source() -> bool:
    global _fingerprint_matches
    with _fingerprint_lock:
        if _fingerprint_matches is None:
            try:
                fingerprint = cellpose_source_fingerprint()
            except (ImportError, OSError, TypeError) as exc:
                logger.warning(f"Cellpose source unavailable ({exc}); segmenting through model.eval")
                _fingerprint_matches = False
                return False
            _fingerprint_matches = fingerprint == VALIDATED_CELLPOSE_SOURCE_SHA256
            if not _fingerprint_matches:
                from importlib.metadata import version

                logger.warning(
                    f"Cellpose {version('cellpose')} differs from the {VALIDATED_CELLPOSE_VERSION} source "
                    "that BFS's lean evaluation copies, so segmentation runs through model.eval "
                    "(same masks, but it also builds the flow picture BFS discards: ~40 B more host "
                    "memory per voxel). Re-validate bfs2/segmentation/cellpose_eval.py against this "
                    f"Cellpose and update VALIDATED_CELLPOSE_SOURCE_SHA256 (now {fingerprint})."
                )
        return _fingerprint_matches


def lean_eval_supported(model: Any) -> bool:
    """True when ``run_cellpose_eval(model, ...)`` gives ``model.eval``'s masks.

    That needs a model whose ``eval``, ``_run_net`` and ``_compute_masks`` are
    ``CellposeModel``'s own (a wrapper or a stub is left to its own ``eval``), and the
    validated Cellpose source.
    """
    try:
        from cellpose.models import CellposeModel
    except ImportError:
        return False
    cls = type(model)
    for name in ("eval", "_run_net", "_compute_masks"):
        if getattr(cls, name, None) is not getattr(CellposeModel, name):
            return False
    return _cellpose_matches_validated_source()


def scaled_foreground_flows(dP: np.ndarray, foreground: np.ndarray, *, in_place: bool) -> np.ndarray:
    """``dP * foreground / 5.``, the field ``dynamics.compute_masks`` hands to ``follow_flows``.

    The same two float32 operations (multiply by the boolean mask, divide by 5), so the
    values are bitwise those of ``dP * (cellprob > t) / 5.``; with ``in_place`` they are
    written into ``dP`` instead of two new volume-sized arrays.
    """
    out = np.multiply(dP, foreground, out=dP if in_place else None)
    np.true_divide(out, 5.0, out=out)
    return out


def single_plane_for_2d_path(
    x: np.ndarray, *, z_axis: int | None, channel_axis: int | None, do_3D: bool, stitch_threshold: float
) -> tuple[np.ndarray, int | None, int | None]:
    """``(x, z_axis, channel_axis)`` as Cellpose's ``convert_image`` accepts them on the 2-D path.

    A 2-D dataset reaches segmentation as a one-slice stack. On the 2-D path (no ``do_3D``, no stitching)
    ``convert_image`` rejects ANY ``z_axis`` ("2D image processing selected, but z_axis is not None"), so a
    one-slice stack is handed over as the plane itself, with the channel axis shifted to match. Everything else
    is returned unchanged.
    """
    if do_3D or stitch_threshold or z_axis is None or x.ndim < 3 or x.shape[z_axis] != 1:
        return x, z_axis, channel_axis
    if channel_axis is not None and channel_axis > z_axis:
        channel_axis -= 1
    return np.take(x, 0, axis=z_axis), None, channel_axis


def run_cellpose_eval(
    model: Any,
    x: np.ndarray,
    *,
    batch_size: int,
    channel_axis: int | None,
    z_axis: int | None,
    normalize: bool,
    flow_threshold: float,
    cellprob_threshold: float,
    do_3D: bool,
    anisotropy: float | None,
    flow3D_smooth: float | list[float] = 0,
    stitch_threshold: float = 0.0,
    min_size: int = 15,
    niter: int | None = None,
    anchor: band_run3d.Anchor | None = None,
) -> np.ndarray:
    """``model.eval(x, ...)[0]`` for one image array, without the flow picture.

    Mirrors ``CellposeModel.eval`` of Cellpose 4.2.1.1 for an ndarray ``x``, a boolean
    ``normalize`` and eval's defaults for everything BFS does not pass (``resample=True``,
    no diameter, ``augment=False``, ``tile_overlap=0.1``, ``bsize=None``,
    ``max_size_fraction=0.4``). Call it only when :func:`lean_eval_supported` is True.

    ``anchor`` (``seg_tile_grid`` = ``anchored``): ``x`` is the whole volume, normalised as a whole; the network
    runs on the anchored grid over ``anchor.box`` (the box only, or with ``anchor.context`` every lattice tile over
    real context: ``seg_tile_grid_halo``), flows are followed in pixel units, the 40 % cut is of the whole volume,
    and the masks of the box are returned (not squeezed). 2-D stacks run plane by plane, then Cellpose's stitching.
    Not ``model.eval``'s masks.
    """
    import torch
    from cellpose import dynamics, models, transforms, utils
    from scipy.ndimage import gaussian_filter

    models_logger = models.models_logger
    resample, max_size_fraction = True, 0.4

    x, z_axis, channel_axis = single_plane_for_2d_path(
        x, z_axis=z_axis, channel_axis=channel_axis, do_3D=do_3D, stitch_threshold=stitch_threshold
    )
    x = transforms.convert_image(x, channel_axis=channel_axis, z_axis=z_axis, do_3D=(do_3D or stitch_threshold > 0))
    if x.ndim < 4:
        x = x[np.newaxis, ...]
    nimg = x.shape[0]
    rescale = 1.0

    # eval's own normalisation logic, including its in-place update of the module-level
    # ``normalize_default`` dict, so later eval calls in this process see the same state.
    normalize_params = models.normalize_default
    normalize_params["normalize"] = normalize
    do_normalization = True if normalize_params["normalize"] else False
    if nimg > 1 and do_normalization and (stitch_threshold or do_3D):
        normalize_params["norm3D"] = True if do_3D else normalize_params["norm3D"]
        x = transforms.normalize_img(x, **normalize_params)
        do_normalization = False
    else:
        if normalize_params["norm3D"] and nimg > 1 and do_normalization:
            models_logger.warning(
                "normalize_params['norm3D'] is True but do_3D is False and stitch_threshold=0, so setting to False"
            )
            normalize_params["norm3D"] = False
    if do_normalization:
        x = transforms.normalize_img(x, **normalize_params)

    band_path = do_3D and band_run3d.requested()
    if anchor is not None:
        niter = 200 if niter is None or niter == 0 else niter
        return _anchored_masks(
            model, x, anchor, batch_size=batch_size, do_3D=do_3D, anisotropy=anisotropy, niter=niter,
            flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold, flow3D_smooth=flow3D_smooth,
            stitch_threshold=stitch_threshold, min_size=min_size, band_tile_rows=band_path,
        )  # fmt: skip
    if band_path:
        dP, cellprob, _styles = band_run3d.run_net_3d(
            model, x, batch_size=batch_size, augment=False, tile_overlap=0.1, bsize=None, anisotropy=anisotropy
        )
    else:
        dP, cellprob, _styles = model._run_net(
            x,
            resample=resample,
            rescale=rescale,
            augment=False,
            batch_size=batch_size,
            tile_overlap=0.1,
            bsize=None,
            do_3D=do_3D,
            anisotropy=anisotropy,
        )
    shape = x.shape
    del x  # a float32 copy when normalize_img had to convert the input

    niter_scale = 1 if rescale is None or not resample else rescale
    niter = int(200 / niter_scale) if niter is None or niter == 0 else niter

    if not do_3D:
        masks = model._compute_masks(
            shape,
            dP,
            cellprob,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            max_size_fraction=max_size_fraction,
            niter=niter,
            stitch_threshold=stitch_threshold,
            do_3D=do_3D,
        )
        return masks.squeeze()

    # The only use of cellprob is this threshold (smoothing touches dP alone), so take it now:
    # dropping cellprob leaves the network output yf referenced by dP only.
    foreground = cellprob > cellprob_threshold
    del cellprob
    flows_owned = band_path  # the band path's yf (RAM or memory map) belongs to this call alone
    if flow3D_smooth:
        if isinstance(flow3D_smooth, (int, float)):
            flow3D_smooth = [flow3D_smooth] * 3
        if isinstance(flow3D_smooth, list) and len(flow3D_smooth) == 1:
            flow3D_smooth = flow3D_smooth * 3
        if len(flow3D_smooth) == 3 and any(v > 0 for v in flow3D_smooth):
            models_logger.info(f"smoothing flows with ZYX sigma={flow3D_smooth}")
            dP = gaussian_filter(dP, [0, *flow3D_smooth])
            flows_owned = True
        else:
            models_logger.warning(
                f"Could not do flow smoothing with {flow3D_smooth} either because its len was not 3 or "
                "no items were > 0, skipping flow3D_smoothing"
            )
        torch.cuda.empty_cache()
        gc.collect()

    device = model.device
    if device.type == "mps":
        models_logger.warning("MPS does not support 3D post-processing, using CPU")
        device = torch.device("cpu")
    tic = time.time()
    if min(foreground.shape) >= 2 and blockwise_dynamics.enabled():
        # The block engine scales dP * foreground / 5 per staged block itself, from the unscaled flows.
        masks = blockwise_dynamics.compute_masks_blockwise(
            blockwise_dynamics.ForegroundFlowSource(dP, foreground),
            niter=niter,
            cellprob_threshold=blockwise_dynamics.FOREGROUND_THRESHOLD,
            min_size=min_size,
            max_size_fraction=max_size_fraction,
            device=device,
        )
        if shape[0] > 1:
            models_logger.info("masks created in %2.2fs" % (time.time() - tic))
        return masks.squeeze()
    # dynamics.resize_and_compute_masks(dP, cellprob, do_3D=True, resize=None, ...): the 3-D branch
    # of compute_masks, then fill_holes_and_remove_small_masks. Inline, so that rebinding and
    # deleting dP here drops the flows' last reference (yf's too, when unsmoothed) at once.
    if foreground.sum():
        inds = np.nonzero(foreground)
        dP = scaled_foreground_flows(dP, foreground, in_place=flows_owned)
        p_final = dynamics.follow_flows(dP, inds=inds, niter=niter, device=device)
        del dP
        if not torch.is_tensor(p_final):
            p_final = torch.from_numpy(p_final).to(device, dtype=torch.int)
        else:
            p_final = p_final.int()
        if device.type == "mps":
            p_final = p_final.to(torch.device("cpu"))
        mask = dynamics.get_masks_torch(p_final, inds, foreground.shape, max_size_fraction=max_size_fraction)
        del p_final
        if mask.max() < 2**16 and mask.dtype != "uint16":
            mask = mask.astype("uint16")
        if mask.dtype == np.uint32:
            if mask.max() < 2**16:
                mask = mask.astype("uint16")
            else:
                dynamics.dynamics_logger.warning("more than 65535 masks in image, masks returned as np.uint32")
    else:
        dynamics.dynamics_logger.info("No cell pixels found.")
        mask = np.zeros(foreground.shape, "uint16")
    masks = utils.fill_holes_and_remove_small_masks(mask, min_size=min_size)
    if shape[0] > 1:
        models_logger.info("masks created in %2.2fs" % (time.time() - tic))
    return masks.squeeze()


def _smoothing_sigma(flow3D_smooth: float | list[float]) -> list[float] | None:
    """eval's normalisation of ``flow3D_smooth`` to a ZYX sigma list, or None for no smoothing."""
    if not flow3D_smooth:
        return None
    if isinstance(flow3D_smooth, (int, float)):
        flow3D_smooth = [flow3D_smooth] * 3
    if isinstance(flow3D_smooth, list) and len(flow3D_smooth) == 1:
        flow3D_smooth = flow3D_smooth * 3
    if len(flow3D_smooth) == 3 and any(v > 0 for v in flow3D_smooth):
        return [float(v) for v in flow3D_smooth]
    logger.warning(f"Could not do flow smoothing with {flow3D_smooth}; skipping flow3D_smoothing")
    return None


def _anchored_masks(
    model: Any,
    x: np.ndarray,
    anchor: band_run3d.Anchor,
    *,
    batch_size: int,
    do_3D: bool,
    anisotropy: float | None,
    niter: int,
    flow_threshold: float,
    cellprob_threshold: float,
    flow3D_smooth: float | list[float],
    stitch_threshold: float,
    min_size: int,
    band_tile_rows: bool,
) -> np.ndarray:
    """run_cellpose_eval's anchored branch: masks of ``anchor.box`` from the normalised volume ``x`` (Z, Y, X, C)."""
    import torch
    from cellpose import utils
    from scipy.ndimage import gaussian_filter

    device = model.device if model.device.type != "mps" else torch.device("cpu")
    if do_3D:
        rows = int(os.environ.get(band_run3d.BAND_TILE_ROWS_ENV, "") or band_run3d.DEFAULT_BAND_TILE_ROWS)
        yf = band_run3d.run_net_3d_anchored(
            model, x, anchor, batch_size=batch_size, tile_overlap=0.1, bsize=None, anisotropy=anisotropy,
            band_tile_rows=rows if band_tile_rows else None,
        )  # fmt: skip
        dP, cellprob = yf[..., :3].transpose(3, 0, 1, 2), yf[..., 3]
        foreground = cellprob > cellprob_threshold
        del cellprob
        sigma = _smoothing_sigma(flow3D_smooth)
        if sigma is not None:
            dP = gaussian_filter(dP, [0, *sigma])
        return blockwise_dynamics.compute_masks_blockwise(
            blockwise_dynamics.ForegroundFlowSource(dP, foreground), niter=niter,
            cellprob_threshold=blockwise_dynamics.FOREGROUND_THRESHOLD, min_size=min_size, device=device,
            dynamics="pixel", big_mask_voxels=anchor.big_mask_voxels,
        )  # fmt: skip
    dP2, cellprob = band_run3d.run_net_2d_anchored(model, x, anchor, batch_size=batch_size, tile_overlap=0.1)
    nimg = cellprob.shape[0]
    min_size0 = min_size if stitch_threshold == 0 or nimg == 1 else -1
    masks = np.stack([
        blockwise_dynamics.pixel_masks_2d(
            dP2[:, i], cellprob[i] > cellprob_threshold, niter=niter, flow_threshold=flow_threshold,
            min_size=min_size0, big_mask_voxels=anchor.big_mask_pixels, device=device,
        )
        for i in range(nimg)
    ])  # fmt: skip
    if stitch_threshold > 0 and nimg > 1:
        masks = utils.stitch3D(masks, stitch_threshold=stitch_threshold)
        masks = utils.fill_holes_and_remove_small_masks(masks, min_size=min_size)
    return masks
