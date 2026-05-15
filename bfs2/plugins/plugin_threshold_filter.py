"""
Example BFS2 Plugin: Threshold Filter.

Applies intensity thresholding to pipeline images and saves binary masks.
Demonstrates using number_input, slider, checkbox, and selectbox widgets.

Naming convention:
    - File: ``plugin_threshold_filter.py``
    - Class: ``ThresholdFilterPlugin``
    - Name: ``"Threshold Filter"``

Copy this file into your project's ``plugins/`` directory to use it.
See PLUGINS.md for full documentation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget

logger = logging.getLogger(__name__)


class ThresholdFilterPlugin(BFS2Plugin):
    """Apply intensity thresholding to create binary masks.

    Reads images from a selected pipeline stage, applies a global or
    per-slice adaptive threshold, and saves the resulting binary masks
    as TIFF files. Useful for quick quality checks or generating
    custom ROI masks for downstream analysis.
    """

    name = "Threshold Filter"
    description = (
        "Apply intensity thresholding to images and save binary masks. "
        "Supports global threshold or Otsu's adaptive method."
    )
    version = "1.0.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="image_source",
                label="Image Source",
                widget_type="selectbox",
                options=["preprocessed", "raw", "segmented"],
                default="preprocessed",
                help="Which pipeline images to threshold",
            ),
            PluginWidget(
                key="method",
                label="Threshold Method",
                widget_type="selectbox",
                options=["global", "otsu"],
                default="global",
                help="'global' uses the value below; 'otsu' computes per-image",
            ),
            PluginWidget(
                key="threshold_value",
                label="Global Threshold Value",
                widget_type="number_input",
                default=500,
                min_value=0.0,
                max_value=65535.0,
                step=10.0,
                help="Intensity threshold (used when method is 'global')",
            ),
            PluginWidget(
                key="invert",
                label="Invert Mask",
                widget_type="checkbox",
                default=False,
                help="If checked, keep pixels BELOW the threshold instead of above",
            ),
            PluginWidget(
                key="min_object_size",
                label="Minimum Object Size (pixels)",
                widget_type="slider",
                default=100.0,
                min_value=0.0,
                max_value=10000.0,
                step=50.0,
                help="Remove connected components smaller than this (0 = no filtering)",
            ),
        ]

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        src = params.get("image_source", "preprocessed")
        if src not in input_images:
            return f"Image source '{src}' not found. Available: {', '.join(sorted(input_images.keys()))}"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        from tifffile import imread, imwrite

        image_dir = input_images[params["image_source"]]
        method = params.get("method", "global")
        threshold_value = params.get("threshold_value", 500)
        invert = params.get("invert", False)
        min_size = int(params.get("min_object_size", 100))

        image_files = sorted(image_dir.glob("*.tif"))
        if not image_files:
            return PluginResult(
                success=False,
                error_message=f"No .tif files found in {image_dir}",
            )

        output_dir = project_root / "plugin_output" / "threshold_filter"
        output_dir.mkdir(parents=True, exist_ok=True)

        files_processed = 0
        total_foreground_pixels = 0

        for img_path in image_files:
            img = imread(str(img_path)).astype(np.float64)

            # Compute threshold
            if method == "otsu":
                thresh = _otsu_threshold(img)
            else:
                thresh = float(threshold_value)

            # Apply threshold
            if invert:
                binary = (img < thresh).astype(np.uint8)
            else:
                binary = (img >= thresh).astype(np.uint8)

            # Remove small objects if requested
            if min_size > 0:
                binary = _remove_small_objects(binary, min_size)

            total_foreground_pixels += int(np.sum(binary > 0))

            out_path = output_dir / f"{img_path.stem}_threshold.tif"
            imwrite(str(out_path), (binary * 255).astype(np.uint8))
            files_processed += 1

        return PluginResult(
            success=True,
            output_paths={"masks": output_dir},
            summary={
                "files_processed": files_processed,
                "method": method,
                "threshold": threshold_value if method == "global" else "otsu (auto)",
                "total_foreground_pixels": total_foreground_pixels,
                "output_dir": str(output_dir),
            },
        )


def _otsu_threshold(image: np.ndarray) -> float:
    """Compute Otsu's threshold for a grayscale image."""
    flat = image.ravel()
    # Use 256 bins for histogram
    hist, bin_edges = np.histogram(flat, bins=256)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    total = hist.sum()
    if total == 0:
        return 0.0

    sum_total = np.dot(bin_centers, hist)
    sum_bg = 0.0
    weight_bg = 0
    max_variance = 0.0
    best_threshold = bin_centers[0]

    for i, count in enumerate(hist):
        weight_bg += count
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += bin_centers[i] * count
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg

        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_threshold = bin_centers[i]

    return float(best_threshold)


def _remove_small_objects(binary: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components smaller than min_size pixels."""
    try:
        from scipy.ndimage import label as scipy_label

        labeled, num_features = scipy_label(binary)
        for i in range(1, num_features + 1):
            if np.sum(labeled == i) < min_size:
                binary[labeled == i] = 0
    except ImportError:
        # scipy not available - skip small object removal
        logger.warning("scipy not installed, skipping small object removal")
    return binary
