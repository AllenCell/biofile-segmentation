"""
Cellpose model interface and evaluation wrappers.

This module provides thin wrappers around Cellpose model.eval() calls to standardize
parameter passing and ensure consistent behavior across different segmentation paths.

Original source: Scattered across main processing function (lines 3017-3778)
"""

import inspect
import logging
import threading

import numpy as np

from bfs2.segmentation import blockwise_dynamics, memfix
from bfs2.segmentation.band_run3d import Anchor
from bfs2.segmentation.cellpose_eval import lean_eval_supported, run_cellpose_eval
from bfs2.utils.gpu_scheduler import bind_gpu_device
from bfs2.utils.torch_memory import release_torch_cuda_cache
from bfs2.utils.trt_build_policy import fitted_batch_size

logger = logging.getLogger(__name__)

# Cache for Cellpose anisotropic flow3D_smooth support check
_cellpose_anisotropic_support: bool | None = None


def check_cellpose_anisotropic_flow3d_support() -> bool:
    """
    Check if installed Cellpose supports anisotropic (list) flow3D_smooth parameter.

    Cellpose >= 4.1.0 (PR #1408) natively supports passing a list [z, y, x] for
    flow3D_smooth to apply different smoothing sigmas per axis. Older versions
    only accept a scalar.

    Returns
    -------
    bool
        True if anisotropic flow3D_smooth is supported, False otherwise.

    Notes
    -----
    The merged Cellpose implementation checks:
        if isinstance(flow3D_smooth, (int, float)):
            flow3D_smooth = [flow3D_smooth]*3
        if isinstance(flow3D_smooth, list) and len(flow3D_smooth) == 1:
            flow3D_smooth = flow3D_smooth*3

    Detection: look for ``isinstance(flow3D_smooth`` in the eval source, which
    indicates the version that handles list/scalar normalization.
    Result is cached after first call.
    """
    global _cellpose_anisotropic_support

    if _cellpose_anisotropic_support is not None:
        return _cellpose_anisotropic_support

    try:
        from cellpose import models

        source = inspect.getsource(models.CellposeModel.eval)

        # Cellpose >= 4.1.0 has isinstance checks for flow3D_smooth normalization
        if "isinstance(flow3D_smooth" in source:
            _cellpose_anisotropic_support = True
            logger.info("Cellpose anisotropic flow3D_smooth: SUPPORTED (isinstance-based normalization detected)")
            return True

        # Older Cellpose with scalar-only comparison: flow3D_smooth > 0
        _cellpose_anisotropic_support = False
        logger.info(
            "Cellpose anisotropic flow3D_smooth: NOT SUPPORTED (upgrade Cellpose to >= 4.1.0 for anisotropic smoothing)"
        )
        return False

    except Exception as e:
        logger.warning(f"Could not check Cellpose anisotropic support: {e}")
        _cellpose_anisotropic_support = False
        return False


class CellposeAnisotropicSmoothingError(Exception):
    """Raised when anisotropic flow smoothing is requested but Cellpose doesn't support it."""

    pass


def _validate_flow3d_smooth(flow3D_smooth: float | list[float]) -> None:
    """
    Validate flow3D_smooth parameter and check Cellpose compatibility.

    Raises CellposeAnisotropicSmoothingError if a list is passed but Cellpose
    doesn't support anisotropic smoothing.
    """
    if isinstance(flow3D_smooth, (list, tuple)):
        if not check_cellpose_anisotropic_flow3d_support():
            raise CellposeAnisotropicSmoothingError(
                f"Anisotropic flow smoothing requested (flow3D_smooth={flow3D_smooth}) "
                f"but installed Cellpose does not support list flow3D_smooth.\n\n"
                f"Upgrade Cellpose to >= 4.1.0 (includes PR #1408):\n"
                f"  pip install cellpose>=4.1.0\n\n"
                f"Or see: https://github.com/MouseLand/cellpose/pull/1408\n\n"
                f"Alternatives:\n"
                f"  1. Upgrade Cellpose (recommended)\n"
                f"  2. Use isotropic smoothing: set flow3d_smooth_z = flow3d_smooth_xy\n"
                f"  3. Disable smoothing: set both to 0"
            )


_cellpose_logging_lock = threading.Lock()
_cellpose_logging_done = False


def enable_cellpose_verbose_logging():
    """
    Enable verbose logging for Cellpose operations.

    This configures Cellpose's internal logger to output progress information
    during segmentation, similar to the original v18 implementation.

    Thread-safe: uses double-checked locking so it runs exactly once even
    when multiple workers call it concurrently.
    """
    global _cellpose_logging_done
    if _cellpose_logging_done:
        return
    with _cellpose_logging_lock:
        if _cellpose_logging_done:
            return
        try:
            from cellpose import io

            io.logger_setup()
            logger.info("Enabled Cellpose verbose logging")
            _cellpose_logging_done = True
        except Exception as e:
            logger.warning(f"Could not enable Cellpose verbose logging: {e}")


def _use_lean_eval(model, return_flows: bool, normalize) -> bool:
    """Segment through ``run_cellpose_eval``: masks only, seg_memfix ``lean`` in force, a plain Cellpose model.

    ``lean`` requested for a model it cannot take (a wrapper, another Cellpose, a dict
    ``normalize``) runs ``model.eval`` instead, and says so: the ``band`` and ``block`` tokens
    ride on this path.
    """
    if return_flows or not memfix.enabled("lean"):
        return False
    if isinstance(normalize, bool) and lean_eval_supported(model):
        return True
    logger.warning(
        f"seg_memfix {','.join(sorted(memfix.tokens()))}: the lean Cellpose evaluation needs a plain "
        f"CellposeModel and a boolean normalize (got {type(model).__name__}, normalize={type(normalize).__name__}); "
        "segmenting through model.eval (the band token needs the lean evaluation)"
    )
    return False


def _require_anchored_eval(model, return_flows: bool, normalize) -> None:
    """``seg_tile_grid=anchored`` runs through ``run_cellpose_eval``; refuse what it cannot take instead of tiling
    on Cellpose's grid while the run's parameters say anchored."""
    if return_flows or not isinstance(normalize, bool) or not lean_eval_supported(model):
        raise ValueError(
            "seg_tile_grid=anchored needs BFS's own Cellpose evaluation: masks only (return_flows=False), a boolean "
            f"normalize and a plain Cellpose 4.2.1.1 CellposeModel (got {type(model).__name__}, "
            f"normalize={type(normalize).__name__}, return_flows={return_flows}). Set seg_tile_grid=cellpose."
        )


def eval_3d_flows(
    model,
    volume: np.ndarray,
    flow_threshold: float = 0.0,
    cellprob_threshold: float = 0.0,
    batch_size: int = 32,
    flow3D_smooth: float | list[float] = 2.0,
    anisotropy: float | None = None,
    min_size: int = 1000,
    channel_axis: int | None = None,
    normalize: bool = True,
    niter: int = 0,
    gpu_device: int | None = None,
    return_flows: bool = True,
    anchor: Anchor | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Run Cellpose 3D flows segmentation.

    Parameters
    ----------
    model : CellposeModel
        Loaded Cellpose model
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
        For multichannel: channel 0 = cyto, channel 1 = nuclei (Cellpose 4+ convention)
    flow_threshold : float, optional
        Flow error threshold (default: 0.0)
    cellprob_threshold : float, optional
        Cell probability threshold (default: 0.0 for single-channel, -1.0 for multi)
    batch_size : int, optional
        Batch size for processing (default: 32)
    flow3D_smooth : float or list[float], optional
        3D flow smoothing sigma. Can be:
        - float: isotropic smoothing (same sigma for Z, Y, X)
        - list [z_sigma, y_sigma, x_sigma]: anisotropic smoothing
        Default: 2.0. For anisotropic data, use list like [6.0, 1.0, 1.0].
    anisotropy : float, optional
        Z/XY anisotropy ratio (default: 3.125)
    min_size : int, optional
        Minimum object size in voxels (default: 1000)
    channel_axis : int or None, optional
        Channel axis (None for 3D, 1 for 4D Z,C,Y,X)
    normalize : bool, optional
        Whether Cellpose should normalize the input (default: True).
        Set to False if input is already normalized to [0,1] to avoid double normalization.
    niter : int, optional
        Number of iterations for flow dynamics (default: 0 = auto, scaled by diameter).
        Higher values can improve segmentation quality but increase runtime.
    return_flows : bool, optional
        Return Cellpose's ``flows`` and ``styles`` (default: True). With seg_memfix
        ``lean`` (:mod:`bfs2.segmentation.memfix`), False returns ``(masks, None, None)``
        and, for a plain Cellpose 4.2.1.1 model, segments through
        :func:`bfs2.segmentation.cellpose_eval.run_cellpose_eval`: the same masks without
        building the flow picture or holding flow buffers past their last use. Without
        ``lean`` it changes nothing.
    anchor : band_run3d.Anchor, optional
        ``seg_tile_grid=anchored``: ``volume`` is the whole (downsampled, preprocessed) volume and the masks of
        ``anchor.box`` are returned (:mod:`bfs2.segmentation.band_run3d`), through ``run_cellpose_eval`` whatever
        ``seg_memfix`` says; requires ``return_flows=False``. None (default) keeps Cellpose's grid.

    Returns
    -------
    masks : np.ndarray
        Segmentation masks (Z,Y,X)
    flows : np.ndarray or None
        Flow fields (can be deleted to save memory); None when ``return_flows`` is False
    styles : np.ndarray or None
        Style vectors (can be deleted to save memory); None when ``return_flows`` is False

    Notes
    -----
    Based on original lines 3017-3778 (scattered throughout main processing)

    For Cellpose 4+, the deprecated 'channels' parameter is not used.
    For multichannel input, ensure volume is ordered as (Z, C, Y, X) with cyto at C=0, nuclei at C=1.

    Anisotropic smoothing (tuple) fixes ring artifacts that occur during Euler integration
    when Z flows are noisy due to high Z/XY anisotropy. By smoothing Z more than XY,
    we stabilize Z flows without over-blurring XY boundaries.

    Examples
    --------
    >>> from cellpose import models
    >>> model = models.CellposeModel(pretrained_model='cpsam', gpu=True)
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> # Isotropic smoothing
    >>> masks, flows, styles = eval_3d_flows(model, vol, flow3D_smooth=2.0)
    >>> # Anisotropic smoothing (recommended for high Z anisotropy)
    >>> masks, flows, styles = eval_3d_flows(model, vol, flow3D_smooth=[6.0, 1.0, 1.0])
    >>> masks.shape
    (50, 512, 512)
    """
    batch_size = fitted_batch_size(model, batch_size)
    if anisotropy is None:
        raise ValueError(
            "eval_3d_flows requires an explicit `anisotropy` value (= voxel_z_um / voxel_xy_um). "
            "Silent defaults were removed — wrong sampling silently corrupts 3D segmentation."
        )
    # Validate tuple support before proceeding
    _validate_flow3d_smooth(flow3D_smooth)

    try:
        # Log smoothing parameters
        if isinstance(flow3D_smooth, (list, tuple)):
            logger.info(
                f"Using anisotropic flow smoothing: z={flow3D_smooth[0]:.2f}, y={flow3D_smooth[1]:.2f}, x={flow3D_smooth[2]:.2f}"
            )
        elif flow3D_smooth == 0:
            logger.info("No flow smoothing (flow3D_smooth=0)")
        else:
            logger.info(f"Using isotropic flow smoothing: sigma={float(flow3D_smooth):.2f}")

        logger.info(f"Starting 3D flows segmentation on volume shape: {volume.shape}, dtype: {volume.dtype}")
        logger.info(
            f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
            f"anisotropy={anisotropy}, channel_axis={channel_axis}, normalize={normalize}"
        )

        if anchor is not None:
            _require_anchored_eval(model, return_flows, normalize)
        lean = anchor is not None or _use_lean_eval(model, return_flows, normalize)
        # seg_memfix "block" on the model.eval path: the same masks from Cellpose's flows, with
        # bounded dynamics memory (with "lean", run_cellpose_eval runs the block engine itself).
        spatial = [n for axis, n in enumerate(volume.shape) if axis != channel_axis]
        use_blockwise = not lean and min(spatial) >= 2 and blockwise_dynamics.enabled()
        with bind_gpu_device(gpu_device):
            if lean:
                logger.info(
                    f"Running {'MULTICHANNEL' if channel_axis is not None else 'SINGLE-CHANNEL'} 3D segmentation "
                    f"(channel_axis={channel_axis}, masks only)"
                )
                masks = run_cellpose_eval(
                    model,
                    volume,
                    batch_size=batch_size,
                    channel_axis=channel_axis,
                    z_axis=0,
                    normalize=normalize,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    do_3D=True,
                    anisotropy=anisotropy,
                    flow3D_smooth=flow3D_smooth,
                    min_size=min_size,
                    niter=niter,
                    anchor=anchor,
                )
                flows = styles = None
            elif channel_axis is not None:
                # Multichannel 4D input (Z,C,Y,X)
                # Cellpose 4+ expects: channel 0 = cyto, channel 1 = nuclei
                # The 'channels' parameter is deprecated in v4.0.1+; just use channel_axis
                logger.info(f"Running MULTICHANNEL 3D segmentation (channel_axis={channel_axis})")
                masks, flows, styles = model.eval(
                    volume,
                    z_axis=0,
                    channel_axis=channel_axis,
                    normalize=normalize,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    batch_size=batch_size,
                    do_3D=True,
                    flow3D_smooth=flow3D_smooth,
                    anisotropy=anisotropy,
                    min_size=min_size,
                    niter=niter,
                    compute_masks=not use_blockwise,
                )
            else:
                # Single-channel 3D input (Z,Y,X)
                logger.info("Running SINGLE-CHANNEL 3D segmentation")
                masks, flows, styles = model.eval(
                    volume,
                    z_axis=0,
                    normalize=normalize,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    batch_size=batch_size,
                    do_3D=True,
                    flow3D_smooth=flow3D_smooth,
                    channel_axis=None,
                    anisotropy=anisotropy,
                    min_size=min_size,
                    niter=niter,
                    compute_masks=not use_blockwise,
                )
            if use_blockwise:
                masks = blockwise_dynamics.compute_masks_from_eval_flows(
                    model, flows, niter=niter, cellprob_threshold=cellprob_threshold, min_size=min_size
                )
            if not return_flows and memfix.enabled("lean"):
                flows = styles = None
            if memfix.enabled("alloc"):
                release_torch_cuda_cache()

        logger.info(f"3D flows segmentation complete. Found {masks.max()} objects")
        return masks, flows, styles

    except Exception as e:
        logger.error(f"3D flows evaluation failed: {e}")
        raise


def eval_2d_stitched(
    model,
    volume: np.ndarray,
    stitch_threshold: float = 0.5,
    flow_threshold: float = 0.0,
    cellprob_threshold: float = 0.0,
    batch_size: int = 8,
    anisotropy: float | None = None,
    min_size: int = 1000,
    channel_axis: int | None = None,
    normalize: bool = True,
    niter: int = 0,
    gpu_device: int | None = None,
    return_flows: bool = True,
    anchor: Anchor | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Run Cellpose 2D+stitching segmentation.

    Parameters
    ----------
    model : CellposeModel
        Loaded Cellpose model
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
        For multichannel: channel 0 = cyto, channel 1 = nuclei (Cellpose 4+ convention)
    stitch_threshold : float, optional
        Stitching threshold (default: 0.5; use 0.0 if <3 slices)
    flow_threshold : float, optional
        Flow error threshold (default: 0.0)
    cellprob_threshold : float, optional
        Cell probability threshold (default: 0.0)
    batch_size : int, optional
        Batch size for processing (default: 8, smaller than 3D flows)
    anisotropy : float, optional
        Z/XY anisotropy ratio (default: 3.125)
    min_size : int, optional
        Minimum object size in voxels (default: 1000)
    channel_axis : int or None, optional
        Channel axis (None for 3D, 1 for 4D Z,C,Y,X)
    normalize : bool, optional
        Whether Cellpose should normalize the input (default: True).
        Set to False if input is already normalized to [0,1] to avoid double normalization.
    niter : int, optional
        Number of iterations for flow dynamics (default: 0 = auto, scaled by diameter).
        Higher values can improve segmentation quality but increase runtime.
    return_flows : bool, optional
        Return Cellpose's ``flows`` and ``styles`` (default: True). With seg_memfix ``lean``,
        False returns ``(masks, None, None)`` without building the flow picture (see
        ``eval_3d_flows``); without it, it changes nothing.
    anchor : band_run3d.Anchor, optional
        ``seg_tile_grid=anchored``, as for ``eval_3d_flows``: anchored 2-D tiles per plane, pixel-unit flow following,
        full batches, then Cellpose's stitching; the masks of ``anchor.box``.

    Returns
    -------
    masks : np.ndarray
        Segmentation masks (Z,Y,X)
    flows : np.ndarray or None
        Flow fields; None when ``return_flows`` is False
    styles : np.ndarray or None
        Style vectors; None when ``return_flows`` is False

    Notes
    -----
    Based on original lines 3017-3778

    For Cellpose 4+, the deprecated 'channels' parameter is not used.
    For multichannel input, ensure volume is ordered as (Z, C, Y, X) with cyto at C=0, nuclei at C=1.
    For volumes with <3 slices, use stitch_threshold=0.0.
    A single plane (a 2-D image) is a one-slice stack: pass it as (1, Y, X) and get (1, Y, X) masks back.

    Examples
    --------
    >>> from cellpose import models
    >>> model = models.CellposeModel(pretrained_model='cpsam', gpu=True)
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> masks, flows, styles = eval_2d_stitched(model, vol)
    >>> masks.shape
    (50, 512, 512)
    """
    batch_size = fitted_batch_size(model, batch_size)
    if anisotropy is None:
        raise ValueError(
            "eval_2d_stitched requires an explicit `anisotropy` value (= voxel_z_um / voxel_xy_um). "
            "Silent defaults were removed — wrong sampling silently corrupts segmentation."
        )
    try:
        # Z is axis 0 even for one slice: Cellpose rejects z_axis=None for any 3-D array ...
        z_axis: int | None = 0
        if anchor is None and volume.shape[0] == 1 and stitch_threshold == 0:
            # ... except that without stitching it runs its 2-D path, which rejects ANY z_axis
            # (convert_image: do_3D = do_3D or stitch_threshold > 0). Hand it the plane itself.
            volume = volume[0]
            z_axis = None
            if channel_axis is not None and channel_axis > 0:
                channel_axis -= 1

        logger.info(f"Starting 2D+stitching segmentation on volume shape: {volume.shape}, dtype: {volume.dtype}")
        logger.info(
            f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
            f"cellprob_threshold={cellprob_threshold}, stitch_threshold={stitch_threshold}, "
            f"anisotropy={anisotropy}, z_axis={z_axis}, channel_axis={channel_axis}, normalize={normalize}"
        )

        if anchor is not None:
            _require_anchored_eval(model, return_flows, normalize)
        with bind_gpu_device(gpu_device):
            if anchor is not None or _use_lean_eval(model, return_flows, normalize):
                logger.info(f"Running 2D+stitching (channel_axis={channel_axis}, masks only)")
                masks = run_cellpose_eval(
                    model,
                    volume,
                    batch_size=batch_size,
                    channel_axis=channel_axis,
                    z_axis=z_axis,
                    normalize=normalize,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    do_3D=False,
                    anisotropy=anisotropy,
                    stitch_threshold=stitch_threshold,
                    min_size=min_size,
                    niter=niter,
                    anchor=anchor,
                )
                flows = styles = None
            elif channel_axis is not None:
                # Multichannel 4D input (Z,C,Y,X)
                # Cellpose 4+ expects: channel 0 = cyto, channel 1 = nuclei
                # The 'channels' parameter is deprecated in v4.0.1+; just use channel_axis
                logger.info(f"Running MULTICHANNEL 2D+stitching (channel_axis={channel_axis})")
                masks, flows, styles = model.eval(
                    volume,
                    z_axis=z_axis,
                    channel_axis=channel_axis,
                    normalize=normalize,
                    do_3D=False,
                    batch_size=batch_size,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    stitch_threshold=stitch_threshold,
                    anisotropy=anisotropy,
                    min_size=min_size,
                    niter=niter,
                )
            else:
                # Single-channel 3D input (Z,Y,X)
                logger.info("Running SINGLE-CHANNEL 2D+stitching")
                masks, flows, styles = model.eval(
                    volume,
                    z_axis=z_axis,
                    channel_axis=None,
                    normalize=normalize,
                    do_3D=False,
                    batch_size=batch_size,
                    flow_threshold=flow_threshold,
                    cellprob_threshold=cellprob_threshold,
                    stitch_threshold=stitch_threshold,
                    anisotropy=anisotropy,
                    min_size=min_size,
                    niter=niter,
                )
            if not return_flows and memfix.enabled("lean"):
                flows = styles = None
            if memfix.enabled("alloc"):
                release_torch_cuda_cache()

        if masks.ndim == 2:
            # Cellpose squeezes a one-slice stack to (Y, X); callers index masks as (Z, Y, X).
            masks = masks[np.newaxis]
        logger.info(f"2D+stitching segmentation complete. Found {masks.max()} objects")
        return masks, flows, styles

    except Exception as e:
        logger.error(f"2D+stitching evaluation failed: {e}")
        raise


def eval_3d_flows_for_resegmentation(
    model,
    crop: np.ndarray,
    flow_threshold: float = 0.0,
    cellprob_threshold: float = 0.0,
    batch_size: int = 16,
    flow3D_smooth: float | list[float] = 1.5,
    anisotropy: float | None = None,
    min_size: int = 1000,
    normalize: bool = True,
    niter: int = 0,
    gpu_device: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Run Cellpose 3D flows for merged nuclei re-segmentation.

    Uses more permissive parameters than primary segmentation:
    - flow_threshold=0.0
    - flow3D_smooth=1.5 (vs 2.0)
    - batch_size=16 (vs 32)

    Parameters
    ----------
    model : CellposeModel
        Loaded Cellpose model
    crop : np.ndarray
        Cropped volume around merged nucleus (Z,Y,X)
    flow_threshold : float, optional
        Flow error threshold (default: 0.0, more permissive)
    cellprob_threshold : float, optional
        Cell probability threshold (default: 0.0)
    batch_size : int, optional
        Batch size (default: 16, smaller for cropped regions)
    flow3D_smooth : float or list[float], optional
        3D flow smoothing sigma (default: 1.5, less smoothing than primary).
        Can be float (isotropic) or list [z_sigma, y_sigma, x_sigma] for anisotropic.
    anisotropy : float, optional
        Z/XY anisotropy ratio (default: 3.125)
    min_size : int, optional
        Minimum object size (default: 1000)
    normalize : bool, optional
        Per-image intensity normalisation (default: True). Exposed because a
        merged object is retried interactively and this is one of the knobs
        that changes whether it separates; eval_3d_flows has always had it.
    niter : int, optional
        Dynamics iterations, 0 meaning cellpose's own heuristic (default: 0).
        Elongated or merged objects often need more than the heuristic picks.

    Returns
    -------
    masks : np.ndarray
        Re-segmentation masks
    flows : np.ndarray or None
        Flow fields (should be deleted immediately)
    styles : np.ndarray or None
        Style vectors (should be deleted immediately)

    Notes
    -----
    Based on merged nuclei re-segmentation workflow (original lines 2321-2677)

    These parameters are optimized for splitting touching nuclei in small crops.

    Examples
    --------
    >>> from cellpose import models
    >>> model = models.CellposeModel(pretrained_model='cpsam', gpu=True)
    >>> crop = np.random.randint(0, 10000, (20, 100, 100), dtype=np.uint16)
    >>> masks, flows, styles = eval_3d_flows_for_resegmentation(model, crop)
    >>> masks.shape
    (20, 100, 100)
    """
    batch_size = fitted_batch_size(model, batch_size)
    if anisotropy is None:
        raise ValueError(
            "eval_3d_flows_for_resegmentation requires an explicit `anisotropy` value "
            "(= voxel_z_um / voxel_xy_um). Silent defaults were removed."
        )
    # Validate tuple support before proceeding
    _validate_flow3d_smooth(flow3D_smooth)

    try:
        # Log smoothing parameters
        if isinstance(flow3D_smooth, (list, tuple)):
            logger.info(
                f"Re-seg using anisotropic flow smoothing: z={flow3D_smooth[0]:.2f}, y={flow3D_smooth[1]:.2f}, x={flow3D_smooth[2]:.2f}"
            )
        else:
            logger.info(f"Re-seg using isotropic flow smoothing: sigma={flow3D_smooth:.2f}")

        with bind_gpu_device(gpu_device):
            masks, flows, styles = model.eval(
                crop,
                z_axis=0,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                batch_size=batch_size,
                do_3D=True,
                flow3D_smooth=flow3D_smooth,
                channel_axis=None,
                anisotropy=anisotropy,
                min_size=min_size,
                normalize=normalize,
                niter=niter,
            )

        return masks, flows, styles

    except Exception as e:
        logger.error(f"Re-segmentation 3D flows failed: {e}")
        raise
