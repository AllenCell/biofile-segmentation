"""
GPU-accelerated feature extraction from 3D masks.

This module provides fast GPU-based computation of basic metrics like
volume, intensity statistics, centroids, and bounding boxes.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.xp import (
    HAS_CUPY,
    get_array_module_from_array,
    xp_max,
    xp_mean,
    xp_median,
    xp_min,
    xp_std,
    xp_sum,
    xp_unique,
)

# Try to import CuPy for GPU acceleration
try:
    import cupy as cp
except ImportError:
    cp = None


@dataclass
class GPUMetricsConfig:
    """Configuration for GPU-based feature extraction."""

    metrics: list[str] = field(default_factory=lambda: ["voxels", "int_mean"])
    channels: list[int] = field(default_factory=lambda: [0])
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None
    norm: str = "none"
    p_low: float = 1.0
    p_high: float = 99.0
    gpu_slots: int = 4
    workers: int = 8
    prefetch: int = 16
    free_gpu_between_tp: bool = False
    require_gpu: bool = False

    @property
    def voxel_volume_um3(self) -> float:
        """Calculate voxel volume in cubic micrometers."""
        xy = self.voxel_xy_um if self.voxel_xy_um is not None else 1.0
        z = self.voxel_z_um if self.voxel_z_um is not None else 1.0
        return xy * xy * z


def parse_channel_spec(spec: str) -> list[int]:
    """
    Parse a channel specification string like '0', '0,1', or '0-2,5'.

    Parameters
    ----------
    spec : str
        Channel specification string

    Returns
    -------
    List[int]
        List of channel indices
    """
    channels = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            channels.extend(range(int(start), int(end) + 1))
        else:
            channels.append(int(part))
    return sorted(set(channels))


def compute_gpu_metrics(
    mask: np.ndarray,
    image: np.ndarray,
    metrics: list[str],
    voxel_volume_um3: float = 1.0,
    voxel_xy_um: float = 1.0,
    voxel_z_um: float = 1.0,
) -> dict[int, dict[str, Any]]:
    """
    Compute GPU-accelerated metrics for labeled objects.

    Parameters
    ----------
    mask : np.ndarray
        3D labeled mask array (Z, Y, X)
    image : np.ndarray
        3D intensity image (Z, Y, X)
    metrics : List[str]
        List of metrics to compute
    voxel_volume_um3 : float
        Voxel volume in cubic micrometers

    Returns
    -------
    Dict[int, Dict[str, Any]]
        Dictionary mapping label -> metrics dict
    """
    results = {}

    # Get unique labels (excluding background 0)
    labels = xp_unique(mask)
    labels = labels[labels > 0]

    if len(labels) == 0:
        return results

    # Use GPU if available and requested
    use_gpu = HAS_CUPY and cp is not None

    if use_gpu:
        mask_gpu = cp.asarray(mask)
        image_gpu = cp.asarray(image)

        for label in labels:
            label_mask = mask_gpu == label
            label_int = int(label)

            obj_metrics = {}

            # Voxel count / volume
            if "voxels" in metrics or "gpu_volume" in metrics:
                voxel_count = int(cp.sum(label_mask).get())
                obj_metrics["gpu_voxels"] = voxel_count
                obj_metrics["gpu_volume_um3"] = voxel_count * voxel_volume_um3

            # Intensity statistics
            masked_intensities = image_gpu[label_mask]

            if "int_mean" in metrics:
                obj_metrics["gpu_int_mean"] = float(cp.mean(masked_intensities).get())

            if "int_std" in metrics:
                obj_metrics["gpu_int_std"] = float(cp.std(masked_intensities).get())

            if "int_median" in metrics:
                obj_metrics["gpu_int_median"] = float(cp.median(masked_intensities).get())

            if "int_sum" in metrics:
                obj_metrics["gpu_int_sum"] = float(cp.sum(masked_intensities).get())

            if "int_min" in metrics or "min" in metrics:
                obj_metrics["gpu_int_min"] = float(cp.min(masked_intensities).get())

            if "int_max" in metrics or "max" in metrics:
                obj_metrics["gpu_int_max"] = float(cp.max(masked_intensities).get())

            # Centroid (intensity-weighted)
            if "centroid" in metrics:
                z_coords, y_coords, x_coords = cp.where(label_mask)
                intensities = image_gpu[label_mask]
                total_intensity = cp.sum(intensities)

                if total_intensity > 0:
                    obj_metrics["gpu_centroid_z_um"] = round(
                        float((cp.sum(z_coords * intensities) / total_intensity).get()) * voxel_z_um, 3
                    )
                    obj_metrics["gpu_centroid_y_um"] = round(
                        float((cp.sum(y_coords * intensities) / total_intensity).get()) * voxel_xy_um, 3
                    )
                    obj_metrics["gpu_centroid_x_um"] = round(
                        float((cp.sum(x_coords * intensities) / total_intensity).get()) * voxel_xy_um, 3
                    )
                else:
                    obj_metrics["gpu_centroid_z_um"] = round(float(cp.mean(z_coords).get()) * voxel_z_um, 3)
                    obj_metrics["gpu_centroid_y_um"] = round(float(cp.mean(y_coords).get()) * voxel_xy_um, 3)
                    obj_metrics["gpu_centroid_x_um"] = round(float(cp.mean(x_coords).get()) * voxel_xy_um, 3)

            # Bounding box
            if "bbox" in metrics:
                z_coords, y_coords, x_coords = cp.where(label_mask)
                obj_metrics["gpu_bbox_z_min_um"] = round(int(cp.min(z_coords).get()) * voxel_z_um, 3)
                obj_metrics["gpu_bbox_z_max_um"] = round(int(cp.max(z_coords).get()) * voxel_z_um, 3)
                obj_metrics["gpu_bbox_y_min_um"] = round(int(cp.min(y_coords).get()) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_y_max_um"] = round(int(cp.max(y_coords).get()) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_x_min_um"] = round(int(cp.min(x_coords).get()) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_x_max_um"] = round(int(cp.max(x_coords).get()) * voxel_xy_um, 3)

            results[label_int] = obj_metrics

        # Free GPU memory
        del mask_gpu, image_gpu
        cp.get_default_memory_pool().free_all_blocks()

    else:
        # CPU fallback (with GPU-ready xp_ functions for when data is on GPU)
        for label in labels:
            label_mask = mask == label
            label_int = int(label)

            obj_metrics = {}

            if "voxels" in metrics or "gpu_volume" in metrics:
                voxel_count = int(xp_sum(label_mask))
                obj_metrics["gpu_voxels"] = voxel_count
                obj_metrics["gpu_volume_um3"] = voxel_count * voxel_volume_um3

            masked_intensities = image[label_mask]

            if "int_mean" in metrics:
                obj_metrics["gpu_int_mean"] = float(xp_mean(masked_intensities))

            if "int_std" in metrics:
                obj_metrics["gpu_int_std"] = float(xp_std(masked_intensities))

            if "int_median" in metrics:
                obj_metrics["gpu_int_median"] = float(xp_median(masked_intensities))

            if "int_sum" in metrics:
                obj_metrics["gpu_int_sum"] = float(xp_sum(masked_intensities))

            if "int_min" in metrics or "min" in metrics:
                obj_metrics["gpu_int_min"] = float(xp_min(masked_intensities))

            if "int_max" in metrics or "max" in metrics:
                obj_metrics["gpu_int_max"] = float(xp_max(masked_intensities))

            if "centroid" in metrics:
                xp = get_array_module_from_array(label_mask)
                z_coords, y_coords, x_coords = xp.where(label_mask)
                intensities = image[label_mask]
                total_intensity = xp_sum(intensities)

                if total_intensity > 0:
                    obj_metrics["gpu_centroid_z_um"] = round(
                        float(xp_sum(z_coords * intensities) / total_intensity) * voxel_z_um, 3
                    )
                    obj_metrics["gpu_centroid_y_um"] = round(
                        float(xp_sum(y_coords * intensities) / total_intensity) * voxel_xy_um, 3
                    )
                    obj_metrics["gpu_centroid_x_um"] = round(
                        float(xp_sum(x_coords * intensities) / total_intensity) * voxel_xy_um, 3
                    )
                else:
                    obj_metrics["gpu_centroid_z_um"] = round(float(xp_mean(z_coords)) * voxel_z_um, 3)
                    obj_metrics["gpu_centroid_y_um"] = round(float(xp_mean(y_coords)) * voxel_xy_um, 3)
                    obj_metrics["gpu_centroid_x_um"] = round(float(xp_mean(x_coords)) * voxel_xy_um, 3)

            if "bbox" in metrics:
                xp = get_array_module_from_array(label_mask)
                z_coords, y_coords, x_coords = xp.where(label_mask)
                obj_metrics["gpu_bbox_z_min_um"] = round(int(xp_min(z_coords)) * voxel_z_um, 3)
                obj_metrics["gpu_bbox_z_max_um"] = round(int(xp_max(z_coords)) * voxel_z_um, 3)
                obj_metrics["gpu_bbox_y_min_um"] = round(int(xp_min(y_coords)) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_y_max_um"] = round(int(xp_max(y_coords)) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_x_min_um"] = round(int(xp_min(x_coords)) * voxel_xy_um, 3)
                obj_metrics["gpu_bbox_x_max_um"] = round(int(xp_max(x_coords)) * voxel_xy_um, 3)

            results[label_int] = obj_metrics

    return results


def run_feature_extraction(args) -> str | None:
    """
    Main entry point for GPU feature extraction.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments from measure_features.py

    Returns
    -------
    Optional[str]
        Path to output CSV file, or None on failure
    """
    import tifffile
    from tqdm import tqdm

    # Parse arguments
    raw_path = Path(args.raw)
    masks_path = Path(args.masks)
    mask_pattern = args.mask_pattern
    output_path = Path(args.out)

    channels = parse_channel_spec(args.channels)
    metrics = [m.strip() for m in args.gpu_metrics.split(",")]

    t_start = args.t_start
    t_stop = args.t_stop

    xy = float(args.voxel_xy_um) if args.voxel_xy_um is not None else 1.0
    z = float(args.voxel_z_um) if args.voxel_z_um is not None else 1.0
    voxel_volume = xy * xy * z

    # Detect timepoint range if not specified
    if t_stop is None:
        # Find all mask files and determine range
        mask_files = list(masks_path.glob("*.tif"))
        if mask_files:
            # Try to extract timepoints from filenames
            t_values = []
            for f in mask_files:
                match = re.search(r"T(\d+)", f.stem)
                if match:
                    t_values.append(int(match.group(1)))
            if t_values:
                t_stop = max(t_values)
            else:
                t_stop = len(mask_files)

    # Open output CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["object_id", "timepoint"]

    # Add metric columns based on selected metrics
    if "voxels" in metrics or "gpu_volume" in metrics:
        fieldnames.extend(["gpu_voxels", "gpu_volume_um3"])
    if "int_mean" in metrics:
        fieldnames.append("gpu_int_mean")
    if "int_std" in metrics:
        fieldnames.append("gpu_int_std")
    if "int_median" in metrics:
        fieldnames.append("gpu_int_median")
    if "int_sum" in metrics:
        fieldnames.append("gpu_int_sum")
    if "int_min" in metrics or "min" in metrics:
        fieldnames.append("gpu_int_min")
    if "int_max" in metrics or "max" in metrics:
        fieldnames.append("gpu_int_max")
    if "centroid" in metrics:
        fieldnames.extend(["gpu_centroid_z_um", "gpu_centroid_y_um", "gpu_centroid_x_um"])
    if "bbox" in metrics:
        fieldnames.extend(
            [
                "gpu_bbox_z_min_um",
                "gpu_bbox_z_max_um",
                "gpu_bbox_y_min_um",
                "gpu_bbox_y_max_um",
                "gpu_bbox_x_min_um",
                "gpu_bbox_x_max_um",
            ]
        )

    # Add channel suffix for multi-channel
    if len(channels) > 1:
        base_fields = fieldnames[2:]  # Skip object_id, timepoint
        fieldnames = ["object_id", "timepoint"]
        for ch in channels:
            for f in base_fields:
                fieldnames.append(f"{f}_ch{ch}")

    mode = "a" if args.append and output_path.exists() else "w"

    with open(output_path, mode, newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()

        # Process each timepoint
        for t in tqdm(range(t_start, t_stop + 1), desc="Processing timepoints"):
            # Find mask file for this timepoint
            mask_file = None

            # Try pattern substitution
            if "{t" in mask_pattern:
                # Handle format specifiers like {t:03d}
                try:
                    mask_filename = mask_pattern.format(t=t)
                    mask_file = masks_path / mask_filename
                except Exception:
                    pass

            # Fallback to glob
            if mask_file is None or not mask_file.exists():
                pattern = mask_pattern.replace("{t}", "*").replace("{t:03d}", "*")
                matches = list(masks_path.glob(pattern))
                for m in matches:
                    if f"T{t:03d}" in m.stem or f"T{t}" in m.stem:
                        mask_file = m
                        break

            if mask_file is None or not mask_file.exists():
                continue

            # Load mask
            try:
                mask = tifffile.imread(str(mask_file))
                # Squeeze any leading singleton dimensions
                while mask.ndim > 3 and mask.shape[0] == 1:
                    mask = mask[0]
            except Exception as e:
                print(f"Error loading mask {mask_file}: {e}")
                continue

            # Process each channel
            all_metrics = {}

            for _ch_idx, ch in enumerate(channels):
                # Load raw image for this channel
                try:
                    if raw_path.is_file():
                        # Single file (ND2, CZI, etc.)
                        from bioio import BioImage

                        bio = BioImage(str(raw_path))
                        # Get data for timepoint t, channel ch
                        image = bio.get_image_data("ZYX", T=t, C=ch)
                    else:
                        # Directory of TIFFs
                        if args.raw_pattern:
                            raw_filename = args.raw_pattern.format(t=t, c=ch)
                            raw_file = raw_path / raw_filename
                        else:
                            # Try to find matching file
                            raw_files = list(raw_path.glob(f"*T{t:03d}*C{ch}*.tif"))
                            if not raw_files:
                                raw_files = list(raw_path.glob(f"*T{t:03d}*.tif"))
                            raw_file = raw_files[0] if raw_files else None

                        if raw_file and raw_file.exists():
                            image = tifffile.imread(str(raw_file))
                            while image.ndim > 3 and image.shape[0] == 1:
                                image = image[0]
                        else:
                            continue
                except Exception as e:
                    print(f"Error loading raw image for t={t}, ch={ch}: {e}")
                    continue

                # Compute metrics
                obj_metrics = compute_gpu_metrics(mask, image, metrics, voxel_volume, xy, z)

                # Store with channel suffix if multi-channel
                for label, mets in obj_metrics.items():
                    if label not in all_metrics:
                        all_metrics[label] = {"object_id": label, "timepoint": t}

                    for key, value in mets.items():
                        if len(channels) > 1:
                            all_metrics[label][f"{key}_ch{ch}"] = value
                        else:
                            all_metrics[label][key] = value

            # Write rows for this timepoint
            for label in sorted(all_metrics.keys()):
                row = all_metrics[label]
                # Fill missing fields with empty string
                for f in fieldnames:
                    if f not in row:
                        row[f] = ""
                writer.writerow(row)

    print(f"Features saved to: {output_path}")
    return str(output_path)
