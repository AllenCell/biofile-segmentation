"""
Example BFS2 Plugin: Mask Overlay Export.

Creates composite images with segmentation mask outlines overlaid on
raw/preprocessed images and saves them as PNG files for quick visual
inspection and publication figures.

Naming convention:
    - File: ``plugin_mask_overlay_export.py``
    - Class: ``MaskOverlayExportPlugin``
    - Name: ``"Mask Overlay Export"``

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

# Default glob patterns for mask TIFFs keyed by pipeline source.
_MASK_GLOBS_OVL: dict[str, str] = {
    "segmented": "*_cp_masks.tif",
    "tracked": "*_tracked.tif",
}


def _resolve_dir_ovl(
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


def _only_tiff_ovl(paths: list[Path]) -> list[Path]:
    """Keep only paths with a TIFF extension."""
    return [p for p in paths if p.suffix.lower() in {".tif", ".tiff"}]


def _glob_tifs_ovl(directory: Path, source_key: str, custom_glob: str) -> list[Path]:
    """Find TIFFs using source-specific pattern with ``*.tif`` fallback."""
    if custom_glob:
        files = _only_tiff_ovl(sorted(directory.glob(custom_glob)))
        if files:
            return files

    default_pat = _MASK_GLOBS_OVL.get(source_key, "")
    if default_pat:
        files = sorted(directory.glob(default_pat))
        if files:
            return files

    return sorted(list(directory.glob("*.tif")) + list(directory.glob("*.tiff")))


class MaskOverlayExportPlugin(BFS2Plugin):
    """Export images with mask contour overlays as PNG files.

    Takes raw or preprocessed images and their corresponding segmentation
    masks, draws label contours on top, and saves the composites as PNG
    files suitable for presentations and publications.
    """

    name = "Mask Overlay Export"
    output_slug = "mask_overlay"
    description = (
        "Overlay segmentation mask contours on images and export as PNG. "
        "Useful for visual QC and publication-quality figures."
    )
    version = "1.0.0"
    author = "Derek Thirstrup"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="image_source",
                label="Image Source",
                widget_type="selectbox",
                options=["preprocessed", "raw"],
                default="preprocessed",
                help="Background images for the overlay",
            ),
            PluginWidget(
                key="mask_source",
                label="Mask Source",
                widget_type="selectbox",
                options=["tracked", "segmented"],
                default="tracked",
                help="Segmentation masks whose contours will be drawn",
            ),
            PluginWidget(
                key="z_slice",
                label="Z Slice Index",
                widget_type="number_input",
                default=0,
                min_value=0,
                max_value=999,
                step=1,
                help="Which Z slice to export (for 3D volumes). 0 = middle slice auto",
            ),
            PluginWidget(
                key="contour_thickness",
                label="Contour Thickness",
                widget_type="slider",
                default=2.0,
                min_value=1.0,
                max_value=5.0,
                step=1.0,
                help="Width of the contour lines in pixels",
            ),
            PluginWidget(
                key="brightness_percentile",
                label="Brightness Percentile",
                widget_type="slider",
                default=99.5,
                min_value=90.0,
                max_value=100.0,
                step=0.5,
                help="Percentile for contrast stretching (higher = brighter)",
            ),
            PluginWidget(
                key="colormap",
                label="Contour Color",
                widget_type="selectbox",
                options=["random", "red", "green", "cyan", "yellow"],
                default="random",
                help="Color for mask contours",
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
                key="mask_path",
                label="Mask Directory (override)",
                widget_type="file_path",
                default="",
                help="Explicit mask directory. Leave empty to use Mask Source above.",
                advanced=True,
            ),
            PluginWidget(
                key="mask_glob",
                label="Mask Glob Pattern",
                widget_type="text_input",
                default="",
                help=(
                    "Glob pattern for mask files. Leave empty to auto-detect "
                    "(*_cp_masks.tif for segmented, *_tracked.tif for tracked)."
                ),
                advanced=True,
            ),
        ]

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        image_override = (params.get("image_path") or "").strip()
        mask_override = (params.get("mask_path") or "").strip()
        for key, override in [("image_source", image_override), ("mask_source", mask_override)]:
            src = params.get(key, "")
            if not override and src and src not in input_images:
                return f"'{src}' not found. Available: {', '.join(sorted(input_images.keys()))}"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        from tifffile import imread

        image_src = params.get("image_source", "preprocessed")
        mask_src = params.get("mask_source", "tracked")
        image_dir = _resolve_dir_ovl(params.get("image_path", ""), image_src, input_images, project_root)
        mask_dir = _resolve_dir_ovl(params.get("mask_path", ""), mask_src, input_images, project_root)
        if image_dir is None:
            return PluginResult(success=False, error_message=f"Image directory not found for '{image_src}'")
        if mask_dir is None:
            return PluginResult(success=False, error_message=f"Mask directory not found for '{mask_src}'")

        z_slice = int(params.get("z_slice", 0))
        thickness = int(params.get("contour_thickness", 2))
        brightness_pct = params.get("brightness_percentile", 99.5)
        color_mode = params.get("colormap", "random")
        mask_glob = (params.get("mask_glob") or "").strip()

        image_files = sorted(image_dir.glob("*.tif"))
        mask_files = _glob_tifs_ovl(mask_dir, mask_src, mask_glob)

        if not image_files:
            return PluginResult(
                success=False,
                error_message=f"No .tif files found in {image_dir}",
            )
        if not mask_files:
            return PluginResult(
                success=False,
                error_message=f"No .tif files found in {mask_dir}",
            )

        layout = self.output_layout(project_root)
        layout.ensure("plots")

        files_processed = 0

        for img_path in image_files:
            matching_masks = [m for m in mask_files if m.stem.startswith(img_path.stem)]
            if not matching_masks:
                continue

            img = imread(str(img_path))
            mask = imread(str(matching_masks[0]))

            # Extract 2D slice from 3D volumes
            if img.ndim == 3:
                z = z_slice if z_slice > 0 else img.shape[0] // 2
                z = min(z, img.shape[0] - 1)
                img_2d = img[z]
                mask_2d = mask[z] if mask.ndim == 3 else mask
            else:
                img_2d = img
                mask_2d = mask

            # Normalize image to 0-255
            img_float = img_2d.astype(np.float64)
            p_low = np.percentile(img_float, 1.0)
            p_high = np.percentile(img_float, brightness_pct)
            if p_high > p_low:
                img_norm = np.clip((img_float - p_low) / (p_high - p_low), 0, 1)
            else:
                img_norm = np.zeros_like(img_float)

            # Create RGB image from grayscale
            rgb = np.stack([img_norm, img_norm, img_norm], axis=-1)
            rgb = (rgb * 255).astype(np.uint8)

            # Draw contours
            contours = _find_contours(mask_2d, thickness)
            if contours.any():
                labels_at_contours = mask_2d[contours]
                colors = _get_label_colors(labels_at_contours, color_mode)
                rgb[contours] = colors

            # Save as PNG
            out_path = layout.plots / f"{img_path.stem}_overlay.png"
            _save_png(rgb, out_path)
            files_processed += 1

        return PluginResult(
            success=True,
            output_paths={"overlays": layout.plots},
            summary={
                "files_processed": files_processed,
                "output_dir": str(layout.root),
            },
        )


def _find_contours(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Find contour pixels in a label mask using morphological erosion."""
    contour_mask = np.zeros(mask.shape, dtype=bool)
    labels = np.unique(mask)
    labels = labels[labels > 0]

    for label_id in labels:
        binary = mask == label_id
        # Erode and find boundary
        eroded = _erode_binary(binary, thickness)
        boundary = binary & ~eroded
        contour_mask |= boundary

    return contour_mask


def _erode_binary(binary: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Simple binary erosion using min filter."""
    result = binary.copy()
    for _ in range(iterations):
        padded = np.pad(result.astype(np.uint8), 1, mode="constant", constant_values=0)
        eroded = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:] & padded[1:-1, 1:-1]
        result = eroded.astype(bool)
    return result


def _get_label_colors(labels: np.ndarray, color_mode: str) -> np.ndarray:
    """Generate RGB colors for label contour pixels."""
    color_map = {
        "red": (255, 50, 50),
        "green": (50, 255, 50),
        "cyan": (50, 255, 255),
        "yellow": (255, 255, 50),
    }

    if color_mode in color_map:
        color = color_map[color_mode]
        colors = np.full((len(labels), 3), color, dtype=np.uint8)
    else:
        # Random colors per label (deterministic from label value)
        rng = np.random.RandomState(42)
        max_label = int(labels.max()) + 1
        palette = rng.randint(80, 255, size=(max_label, 3), dtype=np.uint8)
        palette[0] = (0, 0, 0)  # background
        colors = palette[labels]

    return colors


def _save_png(rgb: np.ndarray, path: Path) -> None:
    """Save RGB array as PNG using available library."""
    try:
        from PIL import Image

        Image.fromarray(rgb).save(str(path))
    except ImportError:
        # Fallback: save as TIFF if PIL not available
        from tifffile import imwrite

        path = path.with_suffix(".tif")
        imwrite(str(path), rgb)
