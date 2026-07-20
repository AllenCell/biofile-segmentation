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

# Source-specific default globs for pipeline TIFF outputs.
_SOURCE_GLOBS: dict[str, str] = {
    "segmented": "*_cp_masks.tif",
    "tracked": "*_tracked.tif",
}


def _resolve_dir_tf(
    explicit_path: str | None, source_key: str, input_images: dict[str, Path], project_root: Path
) -> Path | None:
    """Return the directory to use, preferring an explicit override."""
    normalized = (explicit_path or "").strip()
    if normalized:
        p = Path(normalized)
        if not p.is_absolute():
            p = project_root / p
        if p.is_dir() or p.is_file():
            return p if p.is_dir() else p.parent
        return None
    return input_images.get(source_key)


def _only_tiff_tf(paths: list[Path]) -> list[Path]:
    """Keep only paths with a TIFF extension."""
    return [p for p in paths if p.suffix.lower() in {".tif", ".tiff"}]


def _glob_tifs_tf(directory: Path, source_key: str, custom_glob: str) -> list[Path]:
    """Find TIFFs using source-specific pattern with ``*.tif`` fallback."""
    if custom_glob:
        files = _only_tiff_tf(sorted(directory.glob(custom_glob)))
        if files:
            return files

    default_pat = _SOURCE_GLOBS.get(source_key, "")
    if default_pat:
        files = sorted(directory.glob(default_pat))
        if files:
            return files

    return sorted(list(directory.glob("*.tif")) + list(directory.glob("*.tiff")))


class ThresholdFilterPlugin(BFS2Plugin):
    """Apply intensity thresholding to create binary masks.

    Reads images from a selected pipeline stage, applies a global or
    per-slice adaptive threshold, and saves the resulting binary masks
    as TIFF files. Useful for quick quality checks or generating
    custom ROI masks for downstream analysis.
    """

    name = "Threshold Filter"
    output_slug = "threshold_filter"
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
                min_value=0,
                max_value=65535,
                step=10,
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
            PluginWidget(
                key="image_path",
                label="Image Directory (override)",
                widget_type="file_path",
                default="",
                help="Explicit image directory. Leave empty to use Image Source above.",
                advanced=True,
            ),
            PluginWidget(
                key="image_glob",
                label="Image Glob Pattern",
                widget_type="text_input",
                default="",
                help=(
                    "Glob pattern for image files. Leave empty to auto-detect "
                    "(*_cp_masks.tif for segmented, *.tif for raw/preprocessed)."
                ),
                advanced=True,
            ),
        ]

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        src = params.get("image_source", "preprocessed")
        image_override = (params.get("image_path") or "").strip()
        if not image_override and src not in input_images:
            return f"Image source '{src}' not found. Available: {', '.join(sorted(input_images.keys()))}"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        from tifffile import imread, imwrite

        image_src = params.get("image_source", "preprocessed")
        image_dir = _resolve_dir_tf(params.get("image_path", ""), image_src, input_images, project_root)
        if image_dir is None:
            return PluginResult(success=False, error_message=f"Image directory not found for '{image_src}'")

        method = params.get("method", "global")
        threshold_value = params.get("threshold_value", 500)
        invert = params.get("invert", False)
        min_size = int(params.get("min_object_size", 100))
        image_glob = (params.get("image_glob") or "").strip()

        image_files = _glob_tifs_tf(image_dir, image_src, image_glob)
        if not image_files:
            return PluginResult(
                success=False,
                error_message=f"No .tif files found in {image_dir}",
            )

        layout = self.output_layout(project_root)
        layout.ensure("labels")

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

            out_path = layout.labels / f"{img_path.stem}_threshold.tif"
            imwrite(str(out_path), (binary * 255).astype(np.uint8))
            files_processed += 1

        return PluginResult(
            success=True,
            output_paths={"masks": layout.labels},
            summary={
                "files_processed": files_processed,
                "method": method,
                "threshold": threshold_value if method == "global" else "otsu (auto)",
                "total_foreground_pixels": total_foreground_pixels,
                "output_dir": str(layout.root),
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
        if num_features > 0:
            # SP22: one bincount over all labels instead of a full-volume
            # `labeled == i` sum per component, then clear every undersized
            # component in a single masked write. Identical result.
            sizes = np.bincount(labeled.ravel())
            too_small = np.flatnonzero(sizes < min_size)
            too_small = too_small[too_small != 0]  # never touch background (0)
            if too_small.size:
                binary[np.isin(labeled, too_small)] = 0
    except ImportError:
        # scipy not available - skip small object removal
        logger.warning("scipy not installed, skipping small object removal")
    return binary
