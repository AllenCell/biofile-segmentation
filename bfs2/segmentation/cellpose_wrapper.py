"""
Cellpose model interface and evaluation wrappers.

This module provides thin wrappers around Cellpose model.eval() calls to standardize
parameter passing and ensure consistent behavior across different segmentation paths.

Original source: Scattered across main processing function (lines 3017-3778)
"""

import inspect
import logging

import numpy as np

from bfs2.utils.gpu_scheduler import bind_gpu_device

logger = logging.getLogger(__name__)

# Cache for Cellpose tuple flow3D_smooth support check
_cellpose_tuple_support: bool | None = None


def check_cellpose_tuple_flow3d_support() -> bool:
    """
    Check if installed Cellpose supports tuple flow3D_smooth parameter.

    Standard Cellpose only accepts scalar flow3D_smooth. Anisotropic smoothing
    requires a patched version that accepts tuple (z_sigma, y_sigma, x_sigma).

    Returns
    -------
    bool
        True if tuple flow3D_smooth is supported, False otherwise.

    Notes
    -----
    Standard Cellpose has this pattern in CellposeModel.eval:
        if flow3D_smooth > 0:
            dP = gaussian_filter(dP, (0, flow3D_smooth, flow3D_smooth, flow3D_smooth))

    This fails for tuples because `tuple > 0` raises TypeError.
    The patched version handles tuples explicitly with isinstance checks.
    Result is cached after first call.
    """
    global _cellpose_tuple_support

    if _cellpose_tuple_support is not None:
        return _cellpose_tuple_support

    try:
        from cellpose import models

        # Check the CellposeModel.eval source for tuple handling
        source = inspect.getsource(models.CellposeModel.eval)

        # Standard version has: if flow3D_smooth > 0:
        # This pattern will fail with TypeError for tuples
        if "flow3D_smooth > 0" in source or "flow3D_smooth>0" in source:
            # Check if there's also tuple handling (patched version)
            # Look for patterns like: isinstance(flow3D_smooth, (tuple, list))
            # or: if isinstance(flow3D_smooth, tuple)
            if "isinstance(flow3D_smooth" in source:
                _cellpose_tuple_support = True
                logger.info(
                    "Cellpose tuple flow3D_smooth support: ENABLED (patched version detected)"
                )
                return True

            _cellpose_tuple_support = False
            logger.info(
                "Cellpose tuple flow3D_smooth support: DISABLED "
                "(standard version with scalar comparison)"
            )
            return False

        # If we can't find the expected pattern, check for explicit tuple handling
        if "isinstance(flow3D_smooth" in source:
            _cellpose_tuple_support = True
            logger.info(
                "Cellpose tuple flow3D_smooth support: ENABLED (tuple handling detected)"
            )
            return True

        # If we can't determine, assume not supported (safer)
        _cellpose_tuple_support = False
        logger.info(
            "Cellpose tuple flow3D_smooth support: DISABLED "
            "(could not confirm tuple handling)"
        )
        return False

    except Exception as e:
        logger.warning(f"Could not check Cellpose tuple support: {e}")
        _cellpose_tuple_support = False
        return False


class CellposeTupleSupportError(Exception):
    """Raised when anisotropic flow smoothing is requested but Cellpose doesn't support it."""

    pass


def _validate_flow3d_smooth(flow3D_smooth: float | tuple[float, float, float]) -> None:
    """
    Validate flow3D_smooth parameter and check Cellpose compatibility.

    Raises CellposeTupleSupportError if tuple is requested but not supported.
    """
    if isinstance(flow3D_smooth, (list, tuple)):
        if not check_cellpose_tuple_flow3d_support():
            raise CellposeTupleSupportError(
                f"Anisotropic flow smoothing requested (flow3D_smooth={flow3D_smooth}) "
                f"but installed Cellpose does not support tuple flow3D_smooth.\n\n"
                f"This feature requires a patched Cellpose version. See:\n"
                f"  https://github.com/MouseLand/cellpose/issues/1398\n\n"
                f"Options:\n"
                f"  1. Patch your Cellpose installation (see issue above)\n"
                f"  2. Use isotropic smoothing: set flow3d_smooth_z = flow3d_smooth_xy\n"
                f"  3. Disable smoothing: set both to 0"
            )


def enable_cellpose_verbose_logging():
    """
    Enable verbose logging for Cellpose operations.

    This configures Cellpose's internal logger to output progress information
    during segmentation, similar to the original v18 implementation.
    """
    try:
        from cellpose import io
        io.logger_setup()
        logger.info("Enabled Cellpose verbose logging")
    except Exception as e:
        logger.warning(f"Could not enable Cellpose verbose logging: {e}")


def eval_3d_flows(
    model,
    volume: np.ndarray,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    batch_size: int = 32,
    flow3D_smooth: float | tuple[float, float, float] = 2.0,
    anisotropy: float = 3.125,
    min_size: int = 1000,
    channel_axis: int | None = None,
    normalize: bool = True,
    niter: int = 0,
    gpu_device: int | None = None,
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
        Flow error threshold (default: 0.4)
    cellprob_threshold : float, optional
        Cell probability threshold (default: 0.0 for single-channel, -1.0 for multi)
    batch_size : int, optional
        Batch size for processing (default: 32)
    flow3D_smooth : float or tuple[float, float, float], optional
        3D flow smoothing sigma. Can be:
        - float: isotropic smoothing (same sigma for Z, Y, X)
        - tuple (z_sigma, y_sigma, x_sigma): anisotropic smoothing
        Default: 2.0. For anisotropic data, use tuple like (6.0, 1.0, 1.0).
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

    Returns
    -------
    masks : np.ndarray
        Segmentation masks (Z,Y,X)
    flows : np.ndarray or None
        Flow fields (can be deleted to save memory)
    styles : np.ndarray or None
        Style vectors (can be deleted to save memory)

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
    >>> model = models.CellposeModel(model_type='nuclei', gpu=True)
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> # Isotropic smoothing
    >>> masks, flows, styles = eval_3d_flows(model, vol, flow3D_smooth=2.0)
    >>> # Anisotropic smoothing (recommended for high Z anisotropy)
    >>> masks, flows, styles = eval_3d_flows(model, vol, flow3D_smooth=(6.0, 1.0, 1.0))
    >>> masks.shape
    (50, 512, 512)
    """
    # Validate tuple support before proceeding
    _validate_flow3d_smooth(flow3D_smooth)

    try:
        # Log smoothing parameters
        if isinstance(flow3D_smooth, (list, tuple)):
            logger.info(f"Using anisotropic flow smoothing: z={flow3D_smooth[0]:.2f}, y={flow3D_smooth[1]:.2f}, x={flow3D_smooth[2]:.2f}")
        elif flow3D_smooth == 0:
            logger.info("No flow smoothing (flow3D_smooth=0)")
        else:
            logger.info(f"Using isotropic flow smoothing: sigma={float(flow3D_smooth):.2f}")

        logger.info(f"Starting 3D flows segmentation on volume shape: {volume.shape}, dtype: {volume.dtype}")
        logger.info(f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
                   f"anisotropy={anisotropy}, channel_axis={channel_axis}, normalize={normalize}")

        with bind_gpu_device(gpu_device):
            if channel_axis is not None:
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
                    niter=niter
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
                    niter=niter
                )

        logger.info(f"3D flows segmentation complete. Found {masks.max()} objects")
        return masks, flows, styles

    except Exception as e:
        logger.error(f"3D flows evaluation failed: {e}")
        raise


def eval_2d_stitched(
    model,
    volume: np.ndarray,
    stitch_threshold: float = 0.5,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    batch_size: int = 8,
    anisotropy: float = 3.125,
    min_size: int = 1000,
    channel_axis: int | None = None,
    normalize: bool = True,
    niter: int = 0,
    gpu_device: int | None = None,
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
        Flow error threshold (default: 0.4)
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

    Returns
    -------
    masks : np.ndarray
        Segmentation masks (Z,Y,X)
    flows : np.ndarray or None
        Flow fields
    styles : np.ndarray or None
        Style vectors

    Notes
    -----
    Based on original lines 3017-3778

    For Cellpose 4+, the deprecated 'channels' parameter is not used.
    For multichannel input, ensure volume is ordered as (Z, C, Y, X) with cyto at C=0, nuclei at C=1.
    For volumes with <3 slices, use stitch_threshold=0.0.
    For single-slice volumes, z_axis should be None.

    Examples
    --------
    >>> from cellpose import models
    >>> model = models.CellposeModel(model_type='nuclei', gpu=True)
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> masks, flows, styles = eval_2d_stitched(model, vol)
    >>> masks.shape
    (50, 512, 512)
    """
    try:
        # Determine z_axis parameter
        z_axis = 0 if volume.shape[0] > 1 else None

        logger.info(f"Starting 2D+stitching segmentation on volume shape: {volume.shape}, dtype: {volume.dtype}")
        logger.info(f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
                   f"cellprob_threshold={cellprob_threshold}, stitch_threshold={stitch_threshold}, "
                   f"anisotropy={anisotropy}, z_axis={z_axis}, channel_axis={channel_axis}, normalize={normalize}")

        with bind_gpu_device(gpu_device):
            if channel_axis is not None:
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
                    niter=niter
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
                    niter=niter
                )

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
    flow3D_smooth: float | tuple[float, float, float] = 1.5,
    anisotropy: float = 3.125,
    min_size: int = 1000,
    gpu_device: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Run Cellpose 3D flows for merged nuclei re-segmentation.

    Uses more permissive parameters than primary segmentation:
    - flow_threshold=0.0 (vs 0.4)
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
    flow3D_smooth : float or tuple[float, float, float], optional
        3D flow smoothing sigma (default: 1.5, less smoothing than primary).
        Can be float (isotropic) or tuple (z_sigma, y_sigma, x_sigma) for anisotropic.
    anisotropy : float, optional
        Z/XY anisotropy ratio (default: 3.125)
    min_size : int, optional
        Minimum object size (default: 1000)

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
    >>> model = models.CellposeModel(model_type='nuclei', gpu=True)
    >>> crop = np.random.randint(0, 10000, (20, 100, 100), dtype=np.uint16)
    >>> masks, flows, styles = eval_3d_flows_for_resegmentation(model, crop)
    >>> masks.shape
    (20, 100, 100)
    """
    # Validate tuple support before proceeding
    _validate_flow3d_smooth(flow3D_smooth)

    try:
        # Log smoothing parameters
        if isinstance(flow3D_smooth, (list, tuple)):
            logger.info(f"Re-seg using anisotropic flow smoothing: z={flow3D_smooth[0]:.2f}, y={flow3D_smooth[1]:.2f}, x={flow3D_smooth[2]:.2f}")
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
                min_size=min_size
            )

        return masks, flows, styles

    except Exception as e:
        logger.error(f"Re-segmentation 3D flows failed: {e}")
        raise
