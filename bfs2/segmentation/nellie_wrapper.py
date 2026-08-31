"""
Nellie organelle segmentation adapter for BFS2.

Wraps Nellie's multi-scale filtering, adaptive thresholding, and
skeletonization pipeline to produce organelle instance labels and/or
branch skeleton labels.

Nellie pipeline steps:
    1. FileInfo - Parse image metadata (dimensions, resolution)
    2. ImInfo   - Load image data via memory-mapped OME-TIFF
    3. Filter   - Frangi multi-scale filtering
    4. Label    - Adaptive threshold -> instance labels (organelle level)
    5. Network  - Skeletonize -> branch labels (sub-organelle level)
"""

from __future__ import annotations

import gc
import logging
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tifffile

from bfs2.utils.path_utils import win_safe_path

logger = logging.getLogger(__name__)


def _describe_tiff(path: Path) -> str:
    """Return a short description of a TIFF's shape/axes/dtype metadata."""
    try:
        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0] if tif.series else None
            if series is not None:
                axes = getattr(series, "axes", "?")
                shape = getattr(series, "shape", "?")
                dtype = getattr(series, "dtype", "?")
                extras = []
                extras.append(f"is_ome={tif.is_ome}")
                if tif.ome_metadata:
                    ome_xml = tif.ome_metadata
                    for field in ("PhysicalSizeX", "PhysicalSizeY", "PhysicalSizeZ", "TimeIncrement"):
                        marker = f'{field}="'
                        marker_idx = ome_xml.find(marker)
                        if marker_idx == -1:
                            continue
                        value_start = marker_idx + len(marker)
                        value_end = ome_xml.find('"', value_start)
                        if value_end == -1:
                            continue
                        extras.append(f"{field}={ome_xml[value_start:value_end]}")
                extra_text = f", {', '.join(extras)}" if extras else ""
                return f"shape={shape}, axes={axes}, dtype={dtype}{extra_text}"
            arr = tif.asarray()
            return f"shape={arr.shape}, axes=?, dtype={arr.dtype}"
    except Exception as exc:
        return f"unreadable_tiff(error={type(exc).__name__}: {exc})"


def _describe_array(array: np.ndarray) -> str:
    """Return a short description of an ndarray."""
    arr = np.asarray(array)
    return f"shape={arr.shape}, dtype={arr.dtype}, ndim={arr.ndim}"


def _normalize_nellie_array(array: np.ndarray, *, label: str) -> tuple[np.ndarray, str]:
    """Normalize arrays for TIFF writing and derive a valid axes string."""
    arr = np.asarray(array)

    while arr.ndim > 4 and 1 in arr.shape:
        arr = np.squeeze(arr)

    axes_by_ndim = {
        2: "YX",
        3: "ZYX",
        4: "TZYX",
    }
    axes = axes_by_ndim.get(arr.ndim)
    if axes is None:
        raise ValueError(f"{label} has unsupported shape {arr.shape}; expected 2D/3D/4D data")

    return arr, axes


def _stage_ome_input(
    source_path: Path,
    staged_path: Path,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    time_increment_s: float | None = None,
) -> Path:
    """Convert a TIFF to a clean OME-TIFF with explicit axes metadata for Nellie."""
    staged_data = tifffile.imread(str(source_path))
    staged_data, staged_axes = _normalize_nellie_array(staged_data, label="Nellie input")
    # dict[str, Any]: the PhysicalSize* entries below are floats, the axes
    # and unit entries str.
    ome_metadata: dict[str, Any] = {"axes": staged_axes}
    if voxel_xy_um is not None:
        ome_metadata["PhysicalSizeX"] = float(voxel_xy_um)
        ome_metadata["PhysicalSizeXUnit"] = "µm"
        ome_metadata["PhysicalSizeY"] = float(voxel_xy_um)
        ome_metadata["PhysicalSizeYUnit"] = "µm"
    if "Z" in staged_axes and voxel_z_um is not None:
        ome_metadata["PhysicalSizeZ"] = float(voxel_z_um)
        ome_metadata["PhysicalSizeZUnit"] = "µm"
    if "T" in staged_axes and time_increment_s is not None:
        ome_metadata["TimeIncrement"] = float(time_increment_s)
        ome_metadata["TimeIncrementUnit"] = "s"

    tifffile.imwrite(win_safe_path(staged_path), staged_data, ome=True, metadata=ome_metadata)
    logger.info(
        "Staged Nellie OME input: source=%s (%s) -> staged=%s (%s, axes=%s, voxel_xy_um=%s, voxel_z_um=%s, time_increment_s=%s)",
        source_path,
        _describe_tiff(source_path),
        staged_path,
        _describe_array(staged_data),
        staged_axes,
        voxel_xy_um,
        voxel_z_um,
        time_increment_s,
    )
    return staged_path


def _ensure_nellie_output_dirs(file_info: object) -> None:
    """Create parent directories for Nellie's derived output paths."""
    for attr_name in ("ome_output_path", "user_output_path_no_ext", "nellie_necessities_output_path_no_ext"):
        raw_path = getattr(file_info, attr_name, None)
        if not raw_path:
            continue
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def run_nellie_segmentation(
    intensity_tiff_path: Path,
    output_dir: Path | None = None,
    label_level: Literal["organelle", "branch"] = "organelle",
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    time_increment_s: float | None = None,
    device: Literal["auto", "cpu", "gpu", "cuda"] = "auto",
    low_memory: bool = False,
    max_chunk_voxels: int = int(1e6),
    filter_remove_edges: bool = False,
    filter_min_radius_um: float = 0.25,
    filter_max_radius_um: float = 1.0,
    filter_alpha_sq: float = 0.5,
    filter_beta_sq: float = 0.5,
    filter_frob_thresh: float | None = None,
    filter_frob_thresh_division: float = 2.0,
    filter_max_threshold_samples: int = int(1e6),
    label_threshold: float | None = None,
    label_otsu_thresh_intensity: bool = False,
    label_chunk_z: int | None = None,
    label_flush_interval: int = 1,
    label_min_radius_um: float = 0.25,
    label_threshold_sampling_pixels: int = 1_000_000,
    label_histogram_nbins: int = 256,
    network_min_radius_um: float = 0.20,
    network_max_radius_um: float = 1.0,
) -> dict[str, Path]:
    """Run Nellie segmentation on a single-channel intensity TIFF.

    Parameters
    ----------
    intensity_tiff_path : Path
        Path to input intensity TIFF (T,Z,Y,X or Z,Y,X).
    output_dir : Path, optional
        Directory for output label TIFFs. Defaults to input parent dir.
    label_level : {"organelle", "branch"}
        Which label level to use as the primary output.
        Both levels are always computed and saved.

    Returns
    -------
    dict[str, Path]
        Keys: "organelle", "branch", "selected".
        "selected" points to whichever level ``label_level`` specifies.
    """
    from nellie.im_info.verifier import FileInfo, ImInfo
    from nellie.segmentation.filtering import Filter
    from nellie.segmentation.labelling import Label
    from nellie.segmentation.networking import Network

    intensity_tiff_path = Path(intensity_tiff_path)
    if not intensity_tiff_path.exists():
        raise FileNotFoundError(
            f"Input TIFF not found: {intensity_tiff_path}. Provide an existing .tif/.tiff produced by preprocessing."
        )

    valid_label_levels = {"organelle", "branch"}
    if label_level not in valid_label_levels:
        raise ValueError(f"Invalid label_level='{label_level}'. Use one of: {sorted(valid_label_levels)}.")

    if output_dir is None:
        output_dir = intensity_tiff_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting Nellie segmentation: input={intensity_tiff_path}")
    logger.info(f"Label level: {label_level}")
    logger.info(
        "Nellie physical metadata requested: voxel_xy_um=%s, voxel_z_um=%s, time_increment_s=%s",
        voxel_xy_um,
        voxel_z_um,
        time_increment_s,
    )
    logger.info(
        "Nellie tuning: device=%s, low_memory=%s, max_chunk_voxels=%s, "
        "filter(remove_edges=%s, min_radius_um=%s, max_radius_um=%s, alpha_sq=%s, beta_sq=%s, "
        "frob_thresh=%s, frob_thresh_division=%s, max_threshold_samples=%s), "
        "label(threshold=%s, otsu_thresh_intensity=%s, chunk_z=%s, flush_interval=%s, "
        "min_radius_um=%s, threshold_sampling_pixels=%s, histogram_nbins=%s), "
        "network(min_radius_um=%s, max_radius_um=%s)",
        device,
        low_memory,
        max_chunk_voxels,
        filter_remove_edges,
        filter_min_radius_um,
        filter_max_radius_um,
        filter_alpha_sq,
        filter_beta_sq,
        filter_frob_thresh,
        filter_frob_thresh_division,
        filter_max_threshold_samples,
        label_threshold,
        label_otsu_thresh_intensity,
        label_chunk_z,
        label_flush_interval,
        label_min_radius_um,
        label_threshold_sampling_pixels,
        label_histogram_nbins,
        network_min_radius_um,
        network_max_radius_um,
    )
    logger.info("Nellie input TIFF metadata: %s", _describe_tiff(intensity_tiff_path))

    with tempfile.TemporaryDirectory(prefix="bfs2_nellie_") as temp_work_dir_str:
        temp_work_dir = Path(temp_work_dir_str)
        logger.info("Nellie working directory: %s", temp_work_dir)

        def _run_pipeline(nellie_input_path: Path) -> tuple[np.ndarray, np.ndarray]:
            logger.info("Nellie verifier input: %s | %s", nellie_input_path, _describe_tiff(nellie_input_path))
            # Step 1: Initialize FileInfo and extract metadata
            file_info = FileInfo(str(nellie_input_path), output_dir=str(temp_work_dir), output_naming="stable")
            file_info.find_metadata()
            file_info.load_metadata()
            _ensure_nellie_output_dirs(file_info)
            logger.info(
                "Nellie internal output paths: ome_output=%s | user_output=%s",
                getattr(file_info, "ome_output_path", None),
                getattr(file_info, "user_output_path_no_ext", None),
            )

            # Step 2: Create ImInfo (loads image data as memory-mapped OME-TIFF)
            im_info = ImInfo(file_info)

            # Step 3: Frangi multi-scale filtering
            logger.info("Running Nellie Frangi filtering...")
            filterer = Filter(
                im_info,
                remove_edges=filter_remove_edges,
                min_radius_um=filter_min_radius_um,
                max_radius_um=filter_max_radius_um,
                alpha_sq=filter_alpha_sq,
                beta_sq=filter_beta_sq,
                frob_thresh=filter_frob_thresh,
                frob_thresh_division=filter_frob_thresh_division,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
                max_threshold_samples=filter_max_threshold_samples,
            )
            filterer.run()

            # Step 4: Adaptive threshold -> instance labels
            logger.info("Running Nellie labelling (organelle instances)...")
            labeller = Label(
                im_info,
                threshold=label_threshold,
                otsu_thresh_intensity=label_otsu_thresh_intensity,
                chunk_z=label_chunk_z,
                flush_interval=label_flush_interval,
                min_radius_um=label_min_radius_um,
                threshold_sampling_pixels=label_threshold_sampling_pixels,
                histogram_nbins=label_histogram_nbins,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
            )
            labeller.run()
            organelle = np.array(labeller.instance_label_memmap, copy=True)

            # Step 5: Skeletonize -> branch labels
            logger.info("Running Nellie networking (branch skeleton)...")
            networker = Network(
                im_info,
                min_radius_um=network_min_radius_um,
                max_radius_um=network_max_radius_um,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
            )
            networker.run()
            branch = np.array(networker.skel_relabelled_memmap, copy=True)
            logger.info(
                "Nellie raw outputs: organelle=%s | branch=%s",
                _describe_array(organelle),
                _describe_array(branch),
            )
            del networker, labeller, filterer, im_info, file_info
            gc.collect()
            return organelle, branch

        staged_input_path: Path | None = None
        try:
            organelle_labels, branch_labels = _run_pipeline(intensity_tiff_path)
        except Exception as exc:
            if "invalid axes or dimensions" not in str(exc).lower():
                logger.exception(
                    "Nellie failed before OME fallback for %s (%s)",
                    intensity_tiff_path,
                    _describe_tiff(intensity_tiff_path),
                )
                raise
            staged_input_path = output_dir / f"{intensity_tiff_path.stem}__nellie_input.ome.tif"
            logger.warning(
                "Nellie rejected TIFF axes for %s (%s); first error=%s: %s; retrying with staged OME-TIFF %s",
                intensity_tiff_path,
                _describe_tiff(intensity_tiff_path),
                type(exc).__name__,
                exc,
                staged_input_path,
            )
            _stage_ome_input(
                intensity_tiff_path,
                staged_input_path,
                voxel_xy_um=voxel_xy_um,
                voxel_z_um=voxel_z_um,
                time_increment_s=time_increment_s,
            )
            try:
                organelle_labels, branch_labels = _run_pipeline(staged_input_path)
            except Exception:
                logger.exception(
                    "Nellie retry with staged OME-TIFF failed: staged=%s (%s) | original=%s",
                    staged_input_path,
                    _describe_tiff(staged_input_path),
                    intensity_tiff_path,
                )
                raise

        # Save outputs with per-input filenames to avoid overwriting when processing multiple files
        stem = intensity_tiff_path.stem
        organelle_path = output_dir / f"{stem}_organelle_instance_labels.tif"
        branch_path = output_dir / f"{stem}_branch_skel_labels.tif"
        organelle_labels, organelle_axes = _normalize_nellie_array(organelle_labels, label="Organelle labels")
        branch_labels, branch_axes = _normalize_nellie_array(branch_labels, label="Branch labels")
        logger.info(
            "Saving Nellie outputs: organelle=%s (axes=%s) -> %s | branch=%s (axes=%s) -> %s",
            _describe_array(organelle_labels),
            organelle_axes,
            organelle_path,
            _describe_array(branch_labels),
            branch_axes,
            branch_path,
        )

        tifffile.imwrite(win_safe_path(organelle_path), organelle_labels, metadata={"axes": organelle_axes})
        tifffile.imwrite(win_safe_path(branch_path), branch_labels, metadata={"axes": branch_axes})

        # Unified structure-mask output following the BFS segmentation convention
        # (co-located with nuclei/cell masks, measured per compartment by features).
        # Contains the selected label level's instance labels.
        nellie_masks_path = output_dir / f"{stem}_nellie_masks.tif"
        selected_labels = organelle_labels if label_level == "organelle" else branch_labels
        selected_axes = organelle_axes if label_level == "organelle" else branch_axes
        tifffile.imwrite(win_safe_path(nellie_masks_path), selected_labels, metadata={"axes": selected_axes})

        if staged_input_path is not None:
            try:
                staged_input_path.unlink(missing_ok=True)
            except Exception as cleanup_err:
                logger.warning("Failed to remove staged Nellie input %s: %s", staged_input_path, cleanup_err)

        n_organelles = len(np.unique(organelle_labels)) - 1  # exclude background
        n_branches = len(np.unique(branch_labels)) - 1
        logger.info(f"Nellie segmentation complete: {n_organelles} organelles, {n_branches} branch segments")

        del organelle_labels, branch_labels
        gc.collect()

    paths = {
        "organelle": organelle_path,
        "branch": branch_path,
        "masks": nellie_masks_path,
    }
    paths["selected"] = paths[label_level]
    return paths
