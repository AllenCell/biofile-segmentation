"""
Multi-channel image handling utilities for BFS 2.0 segmentation pipeline.

This module provides functions for standardizing multi-channel 3D/4D TIFF volumes
into formats suitable for Cellpose segmentation.

Original source: lines 724-788
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def channel_token(index: int) -> str:
    """Return the BFS filename channel token for a channel index (e.g. ``"_C1_"``).

    BFS encodes a file's channel as a ``_C<n>_`` token in the filename. Filtering on
    the trailing ``_`` keeps ``"_C1_"`` from also matching ``"_C10_"``.
    """
    return f"_C{int(index)}_"


def resolve_compartment_channel_token(project_root: Path, compartment: str) -> str:
    """Resolve a compartment's channel as a ``"_C<n>_"`` filename token from a project.

    Reads ``configs/processing_parameters.csv`` under ``project_root`` and returns the
    channel token used to filter training image/mask files by channel. Returns ``""``
    when the project, the CSV, or the relevant parameter is absent.

    Channel selection by compartment:

    - ``"nuclei"`` — first set value of ``lf_nuclei_channel_index``,
      ``nuclei_channel_index`` then ``seg_nuclei_channel_index``.
    - ``"cell"`` — ``cyto_channel_index``.
    """
    from bfs2.config.params_io import get_param, load_params_csv

    csv_path = Path(project_root) / "configs" / "processing_parameters.csv"
    params = load_params_csv(csv_path)
    if not params:
        return ""

    if compartment == "cell":
        names: tuple[str, ...] = ("cyto_channel_index",)
    else:
        names = ("lf_nuclei_channel_index", "nuclei_channel_index", "seg_nuclei_channel_index")

    for name in names:
        idx = get_param(params, name, -1)
        if isinstance(idx, int) and idx >= 0:
            return channel_token(idx)
    return ""


def standardize_to_zcyx(
    img: np.ndarray,
    multichannel_input: bool,
    input_channel_handling: str = "select",
    input_channel_index: int = 1,
    explicit_channel_axis: int | None = None,
) -> tuple[bool, np.ndarray, int | None]:
    """
    Standardize 3D/4D image to either 3D (Z,Y,X) or 4D (Z,C,Y,X) format.

    Parameters
    ----------
    img : np.ndarray
        Input image array (3D or 4D)
    multichannel_input : bool
        If True, keep 4D multi-channel format; if False, reduce to 3D
    input_channel_handling : str, optional
        Method for reducing 4D→3D: "select" (pick channel) or "max" (max projection)
    input_channel_index : int, optional
        Channel index to select when using "select" mode (default: 1)
    explicit_channel_axis : int or None, optional
        Explicit channel axis (0 or 1); if None, auto-detect (dim ≤4 → axis 0)

    Returns
    -------
    is_multichannel : bool
        True if output is 4D multi-channel, False if 3D single-channel
    standardized_array : np.ndarray
        Standardized array in Z,Y,X or Z,C,Y,X format
    channel_axis : int or None
        Channel axis in standardized array (1 for Z,C,Y,X; None for Z,Y,X)

    Raises
    ------
    ValueError
        If image dimensionality is not 3D or 4D

    Notes
    -----
    Original implementation: lines 724-766

    Examples
    --------
    >>> # 3D input → passthrough
    >>> img_3d = np.zeros((50, 512, 512), dtype=np.uint16)
    >>> is_mc, out, axis = standardize_to_zcyx(img_3d, multichannel_input=False)
    >>> is_mc, out.shape, axis
    (False, (50, 512, 512), None)

    >>> # 4D C,Z,Y,X → keep as Z,C,Y,X
    >>> img_4d = np.zeros((3, 50, 512, 512), dtype=np.uint16)
    >>> is_mc, out, axis = standardize_to_zcyx(img_4d, multichannel_input=True, explicit_channel_axis=0)
    >>> is_mc, out.shape, axis
    (True, (50, 3, 512, 512), 1)

    >>> # 4D Z,C,Y,X → reduce to Z,Y,X by selecting channel 1
    >>> img_4d = np.zeros((50, 3, 512, 512), dtype=np.uint16)
    >>> is_mc, out, axis = standardize_to_zcyx(img_4d, multichannel_input=False, explicit_channel_axis=1, input_channel_index=1)
    >>> is_mc, out.shape, axis
    (False, (50, 512, 512), None)
    """
    if img.ndim == 3:
        # Already Z,Y,X  (or Y,X,Z but unlikely); assume Z,Y,X
        return False, img, None

    if img.ndim != 4:
        raise ValueError(f"Unsupported image ndim={img.ndim}; expected 3D or 4D")

    # Decide where C sits
    if explicit_channel_axis is not None:
        c_first = explicit_channel_axis == 0
    else:
        c_first = img.shape[0] <= 4

    if multichannel_input:
        # Keep 4D; reorder to Z,C,Y,X
        if c_first:  # C,Z,Y,X → Z,C,Y,X
            img_zcyx = np.transpose(img, (1, 0, 2, 3))
        else:  # Z,C,Y,X already
            img_zcyx = img
        return True, img_zcyx, 1  # channel_axis=1 for Z,C,Y,X

    # Single-channel mode: reduce 4D to 3D by select or max
    if c_first:
        c_dim = img.shape[0]
        if input_channel_handling == "max":
            img3d = img.max(axis=0)
        else:
            c_idx = int(input_channel_index) if 0 <= int(input_channel_index) < c_dim else 0
            img3d = img[c_idx]
        return False, img3d, None
    else:
        c_dim = img.shape[1]
        if input_channel_handling == "max":
            img3d = img.max(axis=1)
        else:
            c_idx = int(input_channel_index) if 0 <= int(input_channel_index) < c_dim else 0
            img3d = img[:, c_idx, :, :]
        return False, img3d, None


def extract_roi_source_volume(
    volume: np.ndarray,
    roi_source: str = "channel",
    roi_source_channel_index: int = 1,
    brightfield_channel: int = 0,
) -> np.ndarray:
    """
    Extract 3D volume for ROI detection from potentially 4D multi-channel input.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (3D or 4D Z,C,Y,X)
    roi_source : str, optional
        Source selection method: "channel" (select specific) or "max" (max projection)
    roi_source_channel_index : int, optional
        Channel index to use when roi_source="channel" (default: 1)
    brightfield_channel : int, optional
        Channel index to exclude from max projection (default: 0).
        Brightfield signal dominates and obscures fluorescence in max projections.

    Returns
    -------
    roi_volume : np.ndarray
        3D volume (Z,Y,X) for ROI detection

    Notes
    -----
    If volume is already 3D, returns as-is.
    If 4D, extracts single channel based on roi_source setting.
    """
    if volume.ndim == 3:
        return volume

    if volume.ndim == 4:
        if roi_source == "max":
            # Exclude brightfield channel — its signal dominates and
            # produces a bounding box that covers the entire FOV.
            n_channels = volume.shape[1]
            fluor_indices = [c for c in range(n_channels) if c != brightfield_channel]
            if fluor_indices:
                return volume[:, fluor_indices, :, :].max(axis=1)
            return volume.max(axis=1)
        else:
            c_idx = int(roi_source_channel_index)
            if 0 <= c_idx < volume.shape[1]:
                return volume[:, c_idx, :, :]
            else:
                logger.warning(
                    f"ROI_SOURCE_CHANNEL_INDEX {c_idx} out of range for shape {volume.shape}; using max over channels"
                )
                return volume.max(axis=1)

    raise ValueError(f"Unsupported volume ndim={volume.ndim}")


def extract_visualization_volume(
    volume: np.ndarray, roi_source: str = "channel", roi_source_channel_index: int = 1
) -> np.ndarray:
    """
    Extract 3D volume for visualization from potentially 4D multi-channel input.

    This is identical to extract_roi_source_volume but provided as separate function
    for clarity and potential future divergence.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (3D or 4D Z,C,Y,X)
    roi_source : str, optional
        Source selection method: "channel" (select specific) or "max" (max projection)
    roi_source_channel_index : int, optional
        Channel index to use when roi_source="channel" (default: 1)

    Returns
    -------
    viz_volume : np.ndarray
        3D volume (Z,Y,X) for visualization

    Notes
    -----
    Original implementation: lines 2723-2735, 2899-2910
    """
    return extract_roi_source_volume(volume, roi_source, roi_source_channel_index)


def select_segmentation_input_path(
    raw_path: str | Path,
    project_root: str | Path,
    use_denoised: bool = True,
    use_raw: bool = False,
    custom_input_path: str = "",
    channel_index: int = 0,
) -> Path:
    """
    Select the correct input path for segmentation (custom/denoised/raw/original).

    Implements smart path selection logic:
    1. If custom_input_path is provided → use custom_input_path
    2. Else if use_denoised=True AND Denoised directory exists → use Denoised
    3. Else if use_raw=True AND Raw directory exists → use Raw
    4. Else → use raw_path

    When using directories (Denoised/Raw), searches for channel-specific files
    matching pattern *_C{channel_index}_*.tif*

    Parameters
    ----------
    raw_path : str or Path
        Original raw image path
    project_root : str or Path
        Project root directory
    use_denoised : bool, optional
        If True, use denoised output if available (default: True)
    use_raw : bool, optional
        If True, use raw output directory if available (default: False)
    custom_input_path : str, optional
        Custom override path; if provided, uses this instead of auto-selection
    channel_index : int, optional
        Channel index to select (default: 0). Used to find channel-specific files
        in Raw/Denoised directories (e.g., *_C0_*.tif, *_C1_*.tif)

    Returns
    -------
    input_path : Path
        Selected input path for segmentation

    Raises
    ------
    FileNotFoundError
        If selected path does not exist or no matching channel file found

    Examples
    --------
    >>> # Use custom path override
    >>> path = select_segmentation_input_path(
    ...     raw_path="/data/image.nd2",
    ...     project_root="/project",
    ...     custom_input_path="/custom/image.tiff"
    ... )
    >>> assert path == Path("/custom/image.tiff")

    >>> # Use denoised channel 0
    >>> path = select_segmentation_input_path(
    ...     raw_path="/data/image.nd2",
    ...     project_root="/project",
    ...     use_denoised=True,
    ...     channel_index=0
    ... )
    >>> # Will use /project/Denoised/*_C0_*.tif if it exists
    """
    project_root = Path(project_root)

    # Priority 1: Custom path overrides everything
    if custom_input_path and custom_input_path.strip() and str(custom_input_path).lower() not in ["", "nan", "none"]:
        custom_path = Path(custom_input_path)
        if not custom_path.exists():
            raise FileNotFoundError(f"Custom input path does not exist: {custom_path}")
        logger.info(f"Using custom input path: {custom_path}")
        return custom_path

    # Priority 2: Denoised output if use_denoised=True and it exists
    if use_denoised:
        denoised_dir = project_root / "Denoised"
        if denoised_dir.exists():
            # If it's a directory, find channel-specific TIFF file
            if denoised_dir.is_dir():
                # Search for channel-specific file (pattern: *_C{channel_index}_*.tif*)
                channel_pattern = f"*_C{channel_index}_*.tif*"
                tiff_files = list(denoised_dir.glob(channel_pattern))

                if tiff_files:
                    logger.info(f"Using denoised channel {channel_index} from: {tiff_files[0]}")
                    return tiff_files[0]
                else:
                    # Fallback: find any TIFF and warn
                    tiff_files = list(denoised_dir.glob("*.tif")) + list(denoised_dir.glob("*.tiff"))
                    if tiff_files:
                        logger.warning(
                            f"No file matching channel pattern '{channel_pattern}' found. "
                            f"Using first TIFF: {tiff_files[0]}"
                        )
                        return tiff_files[0]
            else:
                logger.info(f"Using denoised output from: {denoised_dir}")
                return denoised_dir

    # Priority 3: Raw output directory if use_raw=True and it exists
    if use_raw:
        raw_dir = project_root / "Raw"
        if raw_dir.exists():
            # If it's a directory, find channel-specific TIFF file
            if raw_dir.is_dir():
                # Search for channel-specific file (pattern: *_C{channel_index}_*.tif*)
                channel_pattern = f"*_C{channel_index}_*.tif*"
                tiff_files = list(raw_dir.glob(channel_pattern))

                if tiff_files:
                    logger.info(f"Using raw channel {channel_index} from: {tiff_files[0]}")
                    return tiff_files[0]
                else:
                    # Fallback: find any TIFF and warn
                    tiff_files = list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff"))
                    if tiff_files:
                        logger.warning(
                            f"No file matching channel pattern '{channel_pattern}' found. "
                            f"Using first TIFF: {tiff_files[0]}"
                        )
                        return tiff_files[0]
                    else:
                        raise FileNotFoundError(f"No TIFF files found in Raw directory: {raw_dir}")
            else:
                logger.info(f"Using raw output from: {raw_dir}")
                return raw_dir

    # Priority 4: Fall back to original raw path
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw input path does not exist: {raw_path}")

    # If raw_path is a directory, search for channel-specific TIFF file within it
    if raw_path.is_dir():
        # Search for channel-specific file (pattern: *_C{channel_index}_*.tif*)
        channel_pattern = f"*_C{channel_index}_*.tif*"
        tiff_files = list(raw_path.glob(channel_pattern))

        if tiff_files:
            # Sort by name to get consistent ordering
            tiff_files = sorted(tiff_files, key=lambda p: p.name)
            logger.info(f"Using raw channel {channel_index} from directory: {tiff_files[0]}")
            return tiff_files[0]
        else:
            # Fallback: find any TIFF and warn
            tiff_files = list(raw_path.glob("*.tif")) + list(raw_path.glob("*.tiff"))
            if tiff_files:
                tiff_files = sorted(tiff_files, key=lambda p: p.name)
                logger.warning(
                    f"No file matching channel pattern '{channel_pattern}' found in {raw_path}. "
                    f"Using first TIFF: {tiff_files[0]}"
                )
                return tiff_files[0]
            else:
                raise FileNotFoundError(
                    f"No TIFF files found in directory: {raw_path}. Expected files matching pattern '{channel_pattern}'"
                )

    logger.info(f"Using original raw input path: {raw_path}")
    return raw_path


def create_composite_image(nuclei_channel: np.ndarray, cyto_channel: np.ndarray) -> np.ndarray:
    """
    Create composite 4D image for Cellpose cytoplasm segmentation.

    Stacks nuclei and cytoplasm channels into (Z, 2, Y, X) format for Cellpose.

    Parameters
    ----------
    nuclei_channel : np.ndarray
        Nuclei channel data, shape (Z, Y, X)
    cyto_channel : np.ndarray
        Cytoplasm channel data, shape (Z, Y, X)

    Returns
    -------
    composite : np.ndarray
        Composite image stacked as (Z, 2, Y, X) for Cellpose 2-channel mode

    Raises
    ------
    ValueError
        If input arrays have incompatible shapes

    Notes
    -----
    Cellpose expects 2-channel input in format (Z, C, Y, X) where:
    - Channel 0: Nuclei (for morphological context)
    - Channel 1: Cytoplasm (for primary segmentation)

    Examples
    --------
    >>> nuclei = np.zeros((50, 512, 512), dtype=np.uint16)
    >>> cyto = np.zeros((50, 512, 512), dtype=np.uint16)
    >>> composite = create_composite_image(nuclei, cyto)
    >>> composite.shape
    (50, 2, 512, 512)
    >>> composite.dtype
    dtype('uint16')
    """
    if nuclei_channel.ndim != 3 or cyto_channel.ndim != 3:
        raise ValueError(
            f"Expected 3D inputs, got nuclei_channel.ndim={nuclei_channel.ndim}, cyto_channel.ndim={cyto_channel.ndim}"
        )

    if nuclei_channel.shape != cyto_channel.shape:
        raise ValueError(f"Channel shapes must match: nuclei {nuclei_channel.shape} vs cyto {cyto_channel.shape}")

    # Stack into (Z, 2, Y, X) - cyto first, nuclei second (Cellpose 4+ expects this order)
    # Cellpose cytoplasm models (cyto3, cpsam) expect: channel 0 = cyto, channel 1 = nuclei
    z, y, x = nuclei_channel.shape
    composite = np.stack([cyto_channel, nuclei_channel], axis=1)

    # Log detailed info for debugging
    logger.info("Created composite image:")
    logger.info(
        f"  Input nuclei: shape={nuclei_channel.shape}, dtype={nuclei_channel.dtype}, "
        f"min={nuclei_channel.min():.4f}, max={nuclei_channel.max():.4f}"
    )
    logger.info(
        f"  Input cyto: shape={cyto_channel.shape}, dtype={cyto_channel.dtype}, "
        f"min={cyto_channel.min():.4f}, max={cyto_channel.max():.4f}"
    )
    logger.info(
        f"  Output composite: shape={composite.shape}, dtype={composite.dtype}, "
        f"min={composite.min():.4f}, max={composite.max():.4f}"
    )

    return composite
