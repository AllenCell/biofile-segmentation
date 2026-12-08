"""
Multi-channel image handling utilities for BFS 2.0 segmentation pipeline.

This module provides functions for standardizing multi-channel 3D/4D TIFF volumes
into formats suitable for Cellpose segmentation.

Original source: lines 724-788
"""

import logging
import re
from collections.abc import Collection
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def nuclei_mask_stem(input_stem: str, params: dict) -> str:
    """Mask filename stem to write for a nuclei input file.

    Dual nuclei mode segments the synthetic *merged* channel but names the
    resulting mask after the **primary** nuclei channel, so every downstream
    stage (tracking, features, classification) keeps resolving nuclei masks
    through ``nuclei_channel_index`` exactly as in a single-nuclei run. Only one
    mask stack is needed downstream, so the merged channel's own index never
    appears in the segmentation output.

    Returns ``input_stem`` unchanged outside dual nuclei mode, and for any stem
    that does not carry the merged channel's token (e.g. a cytoplasm input).
    """
    from bfs2.config.params_io import get_param, resolve_merged_nuclei_channel_index
    from bfs2.utils.channel_naming import parse_channel_index, replace_channel_index

    merged = resolve_merged_nuclei_channel_index(params)
    if merged is None or parse_channel_index(input_stem) != merged:
        return input_stem
    primary = get_param(params, "nuclei_channel_index", -1)
    if not isinstance(primary, int) or primary < 0:
        return input_stem
    return replace_channel_index(input_stem, primary)


def segmented_masks_present(
    nuclei_input: Path, cell_input: Path | None, existing_mask_stems: Collection[str], params: dict
) -> tuple[bool, bool]:
    """Whether the masks a file's segmentation writes already exist: ``(nuclei, cell)``.

    ``existing_mask_stems`` are the stems of the ``*_cp_masks`` files in the file's output folder,
    without that suffix. The cell entry is True when no cell input is paired with the file, since
    the run then writes no cell mask. Skip-if-exists may leave a file out only when both are True,
    which is the rule ``bfs batch`` applies (``_filter_skip_if_exists``): a file with a nuclei mask
    and no cell mask is segmented again, so the two masks come from one run.
    """
    nuclei = nuclei_mask_stem(nuclei_input.stem, params) in existing_mask_stems
    cell = cell_input is None or nuclei_mask_stem(cell_input.stem, params) in existing_mask_stems
    return nuclei, cell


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


def sibling_channel_index(stem: str, base_prefix: str, timepoint_token: str) -> int | None:
    """Parse the channel index from a sibling per-channel TIFF's stem.

    A sibling belongs to the same scene and timepoint as the reference file when
    its stem is exactly ``{base_prefix}_C<n>{timepoint_token}`` — e.g. base
    ``"fused.ome_S0"`` + token ``"_T0006"`` matches ``"fused.ome_S0_C1_T0006"``
    but not another scene's ``"fused.ome_S1_C1_T0006"`` nor another timepoint's
    ``"fused.ome_S0_C1_T0007"``. Anchoring on ``base_prefix`` keeps a flat,
    multi-scene parent folder from cross-contaminating channels. Returns None
    when the stem doesn't match.
    """
    m = re.match(rf"{re.escape(base_prefix)}_C(\d+){re.escape(timepoint_token)}$", stem)
    return int(m.group(1)) if m else None


def resolve_roi_detection_volume(
    *,
    roi_source: str,
    roi_source_channel_index: int,
    brightfield_channel: int,
    nuclei_ch_idx: int,
    nuclei_vol: np.ndarray,
    cyto_ch_idx: int | None,
    cyto_vol: np.ndarray | None,
    load_channel_volume,
    discover_channel_indices,
) -> tuple[np.ndarray, str, list[np.ndarray] | None]:
    """Materialize the 3D volume ROI detection should actually run on.

    The segmentation pipeline loads nuclei/cyto as already-3D single-channel
    arrays, so neither an arbitrary requested channel nor a max projection can be
    honored by slicing an in-memory volume. This resolver reuses the in-memory
    nuclei/cyto volumes when the requested channel matches one of them, otherwise
    loads the requested sibling channel(s) from disk via the injected callables.

    Parameters
    ----------
    roi_source : str
        ``"channel"`` (single channel) or ``"max"`` (max projection over the
        fluorescent channels, excluding ``brightfield_channel``).
    roi_source_channel_index : int
        Requested channel index when ``roi_source == "channel"``.
    brightfield_channel : int
        Channel excluded from the max projection.
    nuclei_ch_idx : int
        Channel index of the loaded ``nuclei_vol``.
    nuclei_vol : np.ndarray
        Loaded (already downsampled) 3D nuclei volume.
    cyto_ch_idx : int or None
        Channel index of the loaded ``cyto_vol`` (None if cyto not loaded).
    cyto_vol : np.ndarray or None
        Loaded (already downsampled) 3D cyto volume, or None.
    load_channel_volume : Callable[[int], np.ndarray | None]
        Loads a sibling channel's (downsampled) 3D volume from disk, or returns
        None when the channel's file cannot be found.
    discover_channel_indices : Callable[[], list[int]]
        Returns the channel indices whose sibling files exist for this timepoint.

    Returns
    -------
    tuple[np.ndarray, str, list[np.ndarray] | None]
        ``(roi_vol, channel_suffix, z_extra_vols)`` where ``roi_vol`` is the 3D
        detection volume, ``channel_suffix`` is the filename suffix reflecting the
        rendered channel (e.g. ``"_C1"`` or ``"_Cmax"``), and ``z_extra_vols`` are
        additional volumes used to extend the ROI along Z (None for max).
    """

    def _in_memory(idx: int) -> np.ndarray | None:
        if idx == nuclei_ch_idx:
            return nuclei_vol
        if cyto_ch_idx is not None and idx == cyto_ch_idx:
            return cyto_vol
        return None

    def _nuclei_fallback(reason: str) -> tuple[np.ndarray, str, list[np.ndarray] | None]:
        logger.warning(
            f"ROI detection: {reason} Falling back to nuclei volume (C{nuclei_ch_idx}); "
            f"roi_viz and ROI bounds will reflect C{nuclei_ch_idx}. "
            f"Fix: pick an ROI channel that was written for this timepoint, or run a "
            f"segmentation that loads the channel you want."
        )
        z_extra = [cyto_vol] if cyto_vol is not None else None
        return nuclei_vol, f"_C{nuclei_ch_idx}", z_extra

    if roi_source == "max":
        # Union discovered sibling channels with the already-loaded compartments,
        # so a nuclei/cyto override living outside the sibling folder still
        # contributes to the projection. Brightfield is always excluded.
        candidates = set(discover_channel_indices())
        candidates.add(nuclei_ch_idx)
        if cyto_ch_idx is not None:
            candidates.add(cyto_ch_idx)
        fl_indices = sorted(c for c in candidates if c != brightfield_channel)
        roi_vol: np.ndarray | None = None
        n_used = 0
        for c in fl_indices:
            vol = _in_memory(c)
            if vol is None:
                vol = load_channel_volume(c)
            if vol is None:
                logger.warning(f"ROI max projection: channel C{c} file not found; skipping.")
                continue
            if vol.shape != nuclei_vol.shape:
                logger.warning(
                    f"ROI max projection: channel C{c} shape {vol.shape} != nuclei shape {nuclei_vol.shape}; skipping."
                )
                continue
            # Fold with np.maximum so only one accumulator volume is resident,
            # rather than stacking every fluorescent channel at once.
            roi_vol = vol if roi_vol is None else np.maximum(roi_vol, vol)
            n_used += 1
        if roi_vol is None:
            return _nuclei_fallback("no fluorescent channel volumes were available for max projection.")
        logger.info(
            f"ROI detection using max projection over {n_used} fluorescent channel(s) "
            f"(excluded brightfield C{brightfield_channel})"
        )
        return roi_vol, "_Cmax", None

    # roi_source == "channel" (or any non-max source): resolve a single channel.
    idx = int(roi_source_channel_index)
    vol = _in_memory(idx)
    if vol is not None:
        if idx == nuclei_ch_idx:
            z_extra = [cyto_vol] if cyto_vol is not None else None
            logger.info(f"ROI detection using nuclei channel (C{idx})")
        else:
            z_extra = [nuclei_vol]
            logger.info(f"ROI detection using cytoplasm channel (C{idx})")
        return vol, f"_C{idx}", z_extra

    vol = load_channel_volume(idx)
    if vol is None:
        return _nuclei_fallback(f"ROI Detection Channel C{idx} was not loaded and its file was not found.")
    if vol.shape != nuclei_vol.shape:
        return _nuclei_fallback(f"ROI Detection Channel C{idx} shape {vol.shape} != nuclei shape {nuclei_vol.shape}.")
    z_extra = [nuclei_vol] if cyto_vol is None else [nuclei_vol, cyto_vol]
    logger.info(f"ROI detection using loaded channel (C{idx}) from disk")
    return vol, f"_C{idx}", z_extra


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
    Cellpose expects 2-channel input in format (Z, C, Y, X). This function stacks
    ``[cyto_channel, nuclei_channel]``, so:
    - Channel 0: Cytoplasm (the primary segmentation target)
    - Channel 1: Nuclei (morphological context)

    Note the argument order is ``(nuclei, cyto)`` but the stacking order is the reverse; the
    parameters are named, so pass them by keyword if there is any doubt. Getting this backwards
    segments the nuclei channel as though it were cytoplasm.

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
