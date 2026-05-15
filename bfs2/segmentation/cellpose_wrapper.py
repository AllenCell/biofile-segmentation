"""
Cellpose model interface and evaluation wrappers.

This module provides thin wrappers around Cellpose model.eval() calls to standardize
parameter passing and ensure consistent behavior across different segmentation paths.

Original source: Scattered across main processing function (lines 3017-3778)
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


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
    flow3D_smooth: float = 2.0,
    anisotropy: float = 3.125,
    min_size: int = 1000,
    channel_axis: Optional[int] = None,
    cyto_channel_index: int = 0,
    nuclei_channel_index: int = 1
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Run Cellpose 3D flows segmentation.

    Parameters
    ----------
    model : CellposeModel
        Loaded Cellpose model
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
    flow_threshold : float, optional
        Flow error threshold (default: 0.4)
    cellprob_threshold : float, optional
        Cell probability threshold (default: 0.0 for single-channel, -1.0 for multi)
    batch_size : int, optional
        Batch size for processing (default: 32)
    flow3D_smooth : float, optional
        3D flow smoothing (default: 2.0)
    anisotropy : float, optional
        Z/XY anisotropy ratio (default: 3.125)
    min_size : int, optional
        Minimum object size in voxels (default: 1000)
    channel_axis : int or None, optional
        Channel axis (None for 3D, 1 for 4D Z,C,Y,X)
    cyto_channel_index : int, optional
        Cyto channel index (0-based, for multichannel) (default: 0)
    nuclei_channel_index : int, optional
        Nuclei channel index (0-based, for multichannel) (default: 1)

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

    For multichannel, channels parameter is 1-based in Cellpose API, so we add 1.
    For single-channel 3D, channel_axis=None and channels parameter is omitted.

    Examples
    --------
    >>> from cellpose import models
    >>> model = models.CellposeModel(model_type='nuclei', gpu=True)
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> masks, flows, styles = eval_3d_flows(model, vol)
    >>> masks.shape
    (50, 512, 512)
    """
    try:
        logger.info(f"Starting 3D flows segmentation on volume shape: {volume.shape}")
        logger.info(f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
                   f"anisotropy={anisotropy}, channel_axis={channel_axis}")

        if channel_axis is not None:
            # Multichannel 4D input (Z,C,Y,X)
            logger.info(f"Running MULTICHANNEL segmentation (channels: cyto={cyto_channel_index+1}, nuclei={nuclei_channel_index+1})")
            # Cellpose channels parameter is 1-based
            masks, flows, styles = model.eval(
                volume,
                z_axis=0,
                channel_axis=channel_axis,
                channels=(cyto_channel_index + 1, nuclei_channel_index + 1),
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,  # Often -1.0 for multichannel
                batch_size=batch_size,
                do_3D=True,
                flow3D_smooth=flow3D_smooth,
                anisotropy=anisotropy,
                min_size=min_size
            )
        else:
            # Single-channel 3D input (Z,Y,X)
            logger.info("Running SINGLE-CHANNEL 3D segmentation")
            masks, flows, styles = model.eval(
                volume,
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
    channel_axis: Optional[int] = None,
    cyto_channel_index: int = 0,
    nuclei_channel_index: int = 1
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Run Cellpose 2D+stitching segmentation.

    Parameters
    ----------
    model : CellposeModel
        Loaded Cellpose model
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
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
    cyto_channel_index : int, optional
        Cyto channel index (0-based, for multichannel) (default: 0)
    nuclei_channel_index : int, optional
        Nuclei channel index (0-based, for multichannel) (default: 1)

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

        logger.info(f"Starting 2D+stitching segmentation on volume shape: {volume.shape}")
        logger.info(f"Parameters: batch_size={batch_size}, flow_threshold={flow_threshold}, "
                   f"cellprob_threshold={cellprob_threshold}, stitch_threshold={stitch_threshold}, "
                   f"anisotropy={anisotropy}, z_axis={z_axis}, channel_axis={channel_axis}")

        if channel_axis is not None:
            # Multichannel 4D input (Z,C,Y,X)
            logger.info(f"Running MULTICHANNEL 2D+stitching (channels: cyto={cyto_channel_index+1}, nuclei={nuclei_channel_index+1})")
            masks, flows, styles = model.eval(
                volume,
                z_axis=z_axis,
                channel_axis=channel_axis,
                channels=(cyto_channel_index + 1, nuclei_channel_index + 1),
                do_3D=False,
                batch_size=batch_size,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                stitch_threshold=stitch_threshold,
                anisotropy=anisotropy,
                min_size=min_size
            )
        else:
            # Single-channel 3D input (Z,Y,X)
            logger.info("Running SINGLE-CHANNEL 2D+stitching")
            masks, flows, styles = model.eval(
                volume,
                z_axis=z_axis,
                channel_axis=None,
                do_3D=False,
                batch_size=batch_size,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
                stitch_threshold=stitch_threshold,
                anisotropy=anisotropy,
                min_size=min_size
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
    flow3D_smooth: float = 1.5,
    anisotropy: float = 3.125,
    min_size: int = 1000
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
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
    flow3D_smooth : float, optional
        3D flow smoothing (default: 1.5, less smoothing)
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
    try:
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
