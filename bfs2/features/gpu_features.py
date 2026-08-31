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
    channels: list[int] = []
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

    Notes
    -----
    Both branches use a single-pass, vectorized reduction over all labels
    instead of the previous per-label ``mask == label`` full-volume scan
    (which was O(N_labels x ZYX)):

    - GPU: routes the heavy reductions through the validated bincount kernel
      :func:`bfs2.features.gpu_measurements.gpu_label_reductions`.
    - CPU: uses ``scipy.ndimage`` labeled reductions plus single-pass
      coordinate gathers.

    The output dict structure (keys, rounding, unit conversion, and the
    geometric-centroid fallback for dark objects) is preserved exactly.
    """
    results: dict[int, dict[str, Any]] = {}

    # Get unique labels (excluding background 0). np.unique returns them sorted,
    # which is required for the sequential-relabel / searchsorted mappings below.
    labels = xp_unique(mask)
    labels = labels[labels > 0]

    if len(labels) == 0:
        return results

    labels_sorted = np.asarray(labels)

    # Use GPU if available and requested
    use_gpu = HAS_CUPY and cp is not None

    if use_gpu:  # pragma: no cover - requires CuPy/CUDA
        reductions = _gpu_label_reductions_canonical(mask, image, labels_sorted, metrics)
    else:
        reductions = _cpu_label_reductions_canonical(mask, image, labels_sorted, metrics)

    return _assemble_metric_results(reductions, labels_sorted, metrics, voxel_volume_um3, voxel_xy_um, voxel_z_um)


def _reduction_metric_list(metrics: list[str]) -> list[str]:
    """Translate ``compute_gpu_metrics`` metric names into the canonical metric
    keys understood by :func:`gpu_label_reductions` / the CPU equivalent.

    ``gpu_label_reductions`` only knows ``voxels, int_mean, int_std, min, max,
    centroid, bbox`` (``int_median`` / ``int_sum`` are handled separately).
    """
    rm: list[str] = []
    if "voxels" in metrics or "gpu_volume" in metrics:
        rm.append("voxels")
    if "int_mean" in metrics:
        rm.append("int_mean")
    if "int_std" in metrics:
        rm.append("int_std")
    if "int_min" in metrics or "min" in metrics:
        rm.append("min")
    if "int_max" in metrics or "max" in metrics:
        rm.append("max")
    if "centroid" in metrics:
        rm.append("centroid")
    if "bbox" in metrics:
        rm.append("bbox")
    return rm


def _grouped_sum_median_host(
    mask: np.ndarray,
    image: np.ndarray,
    labels_sorted: np.ndarray,
    want_sum: bool,
    want_median: bool,
) -> dict[str, np.ndarray]:
    """Per-label intensity sum and/or median via a single foreground gather.

    Used to supplement the metrics that :func:`gpu_label_reductions` does not
    provide. This touches each voxel once (no per-label full-volume scan).
    Operates on host (NumPy) arrays.
    """
    out: dict[str, np.ndarray] = {}
    if not (want_sum or want_median):
        return out

    n = int(len(labels_sorted))
    lab = np.asarray(mask).ravel()
    val = np.asarray(image).ravel().astype(np.float64, copy=False)

    fg = lab > 0
    lf = lab[fg]
    vf = val[fg]
    # Map original (possibly non-sequential) labels to 0..N-1 positions.
    pos = np.searchsorted(labels_sorted, lf)

    if want_sum:
        out["int_sum"] = np.bincount(pos, weights=vf, minlength=n).astype(np.float64, copy=False)

    if want_median:
        med = np.zeros(n, dtype=np.float64)
        if lf.size:
            order = np.argsort(pos, kind="stable")
            spos_val = vf[order]
            counts = np.bincount(pos, minlength=n)
            starts = np.zeros(n, dtype=np.int64)
            if n > 1:
                np.cumsum(counts[:-1], out=starts[1:])
            for i in range(n):
                c = int(counts[i])
                if c:
                    med[i] = float(np.median(spos_val[starts[i] : starts[i] + c]))
        out["int_median"] = med

    return out


def _cpu_label_reductions_canonical(
    mask: np.ndarray,
    image: np.ndarray,
    labels_sorted: np.ndarray,
    metrics: list[str],
) -> dict[str, np.ndarray]:
    """Single-pass CPU label reductions using ``scipy.ndimage`` + coordinate gathers.

    Returns a dict of length-N arrays (aligned to ``labels_sorted``) keyed by
    canonical metric names consumed by :func:`_assemble_metric_results`.
    """
    from scipy import ndimage

    mask_arr = np.asarray(mask)
    image_arr = np.asarray(image)
    index = np.asarray(labels_sorted)
    n = int(len(index))

    red: dict[str, np.ndarray] = {}

    flat = mask_arr.ravel()
    max_label = int(index.max())
    counts_full = np.bincount(flat, minlength=max_label + 1)

    if "voxels" in metrics or "gpu_volume" in metrics:
        red["voxels"] = counts_full[index].astype(np.int64, copy=False)

    # np.errstate: with non-sequential labels scipy.ndimage internally divides
    # over empty intermediate bins (0/0), which is discarded for the requested
    # indices but would otherwise emit RuntimeWarnings.
    if "int_mean" in metrics:
        with np.errstate(invalid="ignore", divide="ignore"):
            red["int_mean"] = np.atleast_1d(np.asarray(ndimage.mean(image_arr, mask_arr, index), dtype=np.float64))

    if "int_std" in metrics:
        with np.errstate(invalid="ignore", divide="ignore"):
            red["int_std"] = np.atleast_1d(
                np.asarray(ndimage.standard_deviation(image_arr, mask_arr, index), dtype=np.float64)
            )

    if "int_median" in metrics:
        red["int_median"] = np.atleast_1d(np.asarray(ndimage.median(image_arr, mask_arr, index), dtype=np.float64))

    if "int_sum" in metrics:
        red["int_sum"] = np.atleast_1d(np.asarray(ndimage.sum(image_arr, mask_arr, index), dtype=np.float64))

    if "int_min" in metrics or "min" in metrics:
        red["int_min"] = np.atleast_1d(np.asarray(ndimage.minimum(image_arr, mask_arr, index), dtype=np.float64))

    if "int_max" in metrics or "max" in metrics:
        red["int_max"] = np.atleast_1d(np.asarray(ndimage.maximum(image_arr, mask_arr, index), dtype=np.float64))

    if "centroid" in metrics:
        total = np.atleast_1d(np.asarray(ndimage.sum(image_arr, mask_arr, index), dtype=np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            com_w = np.atleast_2d(np.asarray(ndimage.center_of_mass(image_arr, mask_arr, index), dtype=np.float64))
            com_g = np.atleast_2d(
                np.asarray(
                    ndimage.center_of_mass(np.ones_like(mask_arr, dtype=np.float64), mask_arr, index),
                    dtype=np.float64,
                )
            )
        # Intensity-weighted centroid where the intensity sum is positive,
        # geometric centroid otherwise (dark-object fallback).
        use_w = total > 0
        red["centroid_z"] = np.where(use_w, com_w[:, 0], com_g[:, 0])
        red["centroid_y"] = np.where(use_w, com_w[:, 1], com_g[:, 1])
        red["centroid_x"] = np.where(use_w, com_w[:, 2], com_g[:, 2])

    if "bbox" in metrics:
        zc, yc, xc = np.nonzero(mask_arr)
        labs = mask_arr[zc, yc, xc]
        pos = np.searchsorted(index, labs)
        zmin = np.zeros(n, dtype=np.int64)
        ymin = np.zeros(n, dtype=np.int64)
        xmin = np.zeros(n, dtype=np.int64)
        zmax = np.zeros(n, dtype=np.int64)
        ymax = np.zeros(n, dtype=np.int64)
        xmax = np.zeros(n, dtype=np.int64)
        if labs.size:
            big = np.iinfo(np.int64).max
            zmin.fill(big)
            ymin.fill(big)
            xmin.fill(big)
            zmax.fill(-1)
            ymax.fill(-1)
            xmax.fill(-1)
            np.minimum.at(zmin, pos, zc)
            np.maximum.at(zmax, pos, zc)
            np.minimum.at(ymin, pos, yc)
            np.maximum.at(ymax, pos, yc)
            np.minimum.at(xmin, pos, xc)
            np.maximum.at(xmax, pos, xc)
        red["bbox_zmin"] = zmin
        red["bbox_zmax"] = zmax
        red["bbox_ymin"] = ymin
        red["bbox_ymax"] = ymax
        red["bbox_xmin"] = xmin
        red["bbox_xmax"] = xmax

    return red


def _gpu_label_reductions_canonical(
    mask: np.ndarray,
    image: np.ndarray,
    labels_sorted: np.ndarray,
    metrics: list[str],
) -> dict[str, np.ndarray]:  # pragma: no cover - requires CuPy/CUDA
    """Single-pass GPU label reductions via :func:`gpu_label_reductions`.

    Relabels the mask to sequential 1..N (required by the kernel), runs the
    validated bincount reduction, remaps its output keys to the canonical
    names, and supplements the median/sum metrics it does not provide.
    """
    from bfs2.features.gpu_measurements import gpu_label_reductions
    from bfs2.features.measurement_pipeline import _relabel_sequential_view

    msk_seq, _ = _relabel_sequential_view(mask)

    reduction_metrics = _reduction_metric_list(metrics)
    g = gpu_label_reductions(msk_seq, image, labels_sorted, reduction_metrics)

    key_map = {
        "gpu_voxels": "voxels",
        "gpu_int_mean": "int_mean",
        "gpu_int_std": "int_std",
        "gpu_int_min": "int_min",
        "gpu_int_max": "int_max",
        "gpu_centroid_z": "centroid_z",
        "gpu_centroid_y": "centroid_y",
        "gpu_centroid_x": "centroid_x",
        "gpu_bbox_zmin": "bbox_zmin",
        "gpu_bbox_zmax": "bbox_zmax",
        "gpu_bbox_ymin": "bbox_ymin",
        "gpu_bbox_ymax": "bbox_ymax",
        "gpu_bbox_xmin": "bbox_xmin",
        "gpu_bbox_xmax": "bbox_xmax",
    }
    red: dict[str, np.ndarray] = {key_map[k]: v for k, v in g.items() if k in key_map}

    # gpu_label_reductions does not compute median/sum; supplement them.
    red.update(_grouped_sum_median_host(mask, image, labels_sorted, "int_sum" in metrics, "int_median" in metrics))

    return red


def _assemble_metric_results(
    reductions: dict[str, np.ndarray],
    labels_sorted: np.ndarray,
    metrics: list[str],
    voxel_volume_um3: float,
    voxel_xy_um: float,
    voxel_z_um: float,
) -> dict[int, dict[str, Any]]:
    """Build the per-label output dict from canonical reduction arrays.

    Preserves the exact keys, rounding (3 decimals for µm quantities), and unit
    conversions of the legacy per-label implementation.
    """
    results: dict[int, dict[str, Any]] = {}

    for i, label in enumerate(labels_sorted):
        label_int = int(label)
        obj_metrics: dict[str, Any] = {}

        if "voxels" in metrics or "gpu_volume" in metrics:
            voxel_count = int(reductions["voxels"][i])
            obj_metrics["gpu_voxels"] = voxel_count
            obj_metrics["gpu_volume_um3"] = voxel_count * voxel_volume_um3

        if "int_mean" in metrics:
            obj_metrics["gpu_int_mean"] = float(reductions["int_mean"][i])

        if "int_std" in metrics:
            obj_metrics["gpu_int_std"] = float(reductions["int_std"][i])

        if "int_median" in metrics:
            obj_metrics["gpu_int_median"] = float(reductions["int_median"][i])

        if "int_sum" in metrics:
            obj_metrics["gpu_int_sum"] = float(reductions["int_sum"][i])

        if "int_min" in metrics or "min" in metrics:
            obj_metrics["gpu_int_min"] = float(reductions["int_min"][i])

        if "int_max" in metrics or "max" in metrics:
            obj_metrics["gpu_int_max"] = float(reductions["int_max"][i])

        if "centroid" in metrics:
            obj_metrics["gpu_centroid_z_um"] = round(float(reductions["centroid_z"][i]) * voxel_z_um, 3)
            obj_metrics["gpu_centroid_y_um"] = round(float(reductions["centroid_y"][i]) * voxel_xy_um, 3)
            obj_metrics["gpu_centroid_x_um"] = round(float(reductions["centroid_x"][i]) * voxel_xy_um, 3)

        if "bbox" in metrics:
            obj_metrics["gpu_bbox_z_min_um"] = round(int(reductions["bbox_zmin"][i]) * voxel_z_um, 3)
            obj_metrics["gpu_bbox_z_max_um"] = round(int(reductions["bbox_zmax"][i]) * voxel_z_um, 3)
            obj_metrics["gpu_bbox_y_min_um"] = round(int(reductions["bbox_ymin"][i]) * voxel_xy_um, 3)
            obj_metrics["gpu_bbox_y_max_um"] = round(int(reductions["bbox_ymax"][i]) * voxel_xy_um, 3)
            obj_metrics["gpu_bbox_x_min_um"] = round(int(reductions["bbox_xmin"][i]) * voxel_xy_um, 3)
            obj_metrics["gpu_bbox_x_max_um"] = round(int(reductions["bbox_xmax"][i]) * voxel_xy_um, 3)

        results[label_int] = obj_metrics

    return results


def detect_timepoint_stop(mask_stems: list[str]) -> int | None:
    """
    Determine the inclusive ``t_stop`` index for a set of mask filenames.

    Filenames are scanned for a ``T<number>`` pattern (e.g. ``..._T012_...``).
    If any are found, the maximum extracted timepoint is returned (since those
    are explicit timepoint labels and the processing loop is inclusive).

    If none match, indices are treated as positional ``0..N-1``. The processing
    loop uses ``range(t_start, t_stop + 1)`` (inclusive), so the last valid index
    is ``len(mask_stems) - 1`` — returning ``len(mask_stems)`` would iterate one
    past the last file.

    Parameters
    ----------
    mask_stems : list of str
        Filename stems (without extension) of the mask files.

    Returns
    -------
    int or None
        Inclusive stop index, or ``None`` when ``mask_stems`` is empty.
    """
    if not mask_stems:
        return None

    t_values = []
    for stem in mask_stems:
        match = re.search(r"T(\d+)", stem)
        if match:
            t_values.append(int(match.group(1)))

    if t_values:
        return max(t_values)
    return len(mask_stems) - 1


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
        mask_files = list(masks_path.glob("*.tif")) + list(masks_path.glob("*.tiff"))
        t_stop = detect_timepoint_stop([f.stem for f in mask_files])
        if t_stop is None:
            print(f"No mask files found in {masks_path}; nothing to process.")
            return None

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
                    if raw_path.suffix.lower() == ".nd2":
                        # RemoteND2Reader, not BioImage: bioio routes ND2 through
                        # the `nd2` package, which raises NotImplementedError on a
                        # file whose experiment record never finalized.
                        from bfs2.io.remote_file_utils import RemoteND2Reader

                        with RemoteND2Reader(str(raw_path)) as reader:
                            image = reader.read_zstack(t=t, c=ch)
                    elif raw_path.is_file():
                        # Single file (CZI, OME-TIFF, ...)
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
                # Blank non-finite values so the CSV never holds platform-
                # dependent inf/nan tokens (e.g. Windows "1.#INF"/"-1.#IND")
                # that re-read as object dtype and drop the whole column.
                for f, value in row.items():
                    try:
                        if not np.isfinite(value):
                            row[f] = ""
                    except (TypeError, ValueError):
                        pass  # non-numeric (e.g. empty-string fill); leave as-is
                writer.writerow(row)

    print(f"Features saved to: {output_path}")
    return str(output_path)
