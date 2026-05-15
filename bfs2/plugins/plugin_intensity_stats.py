"""
Example BFS2 Plugin: Intensity Statistics.

Computes per-label intensity statistics (mean, median, std) on segmentation
masks overlaid on raw or preprocessed images. Results are saved as CSV or
Parquet in the ``plugin_output/intensity_stats/`` directory.

Naming convention:
    - File: ``plugin_intensity_stats.py``
    - Class: ``IntensityStatsPlugin``
    - Name: ``"Intensity Statistics"``

Copy this file into your project's ``plugins/`` directory to use it.
See PLUGINS.md for full documentation.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget

logger = logging.getLogger(__name__)

# Default glob patterns for mask TIFFs keyed by pipeline source.
_MASK_GLOBS: dict[str, str] = {
    "segmented": "*_cp_masks.tif",
    "tracked": "*_tracked.tif",
}


def _resolve_dir(
    explicit_path: str | None, source_key: str, input_images: dict[str, Path], project_root: Path
) -> Path | None:
    """Return the directory to use for a source, preferring an explicit override."""
    normalized = (explicit_path or "").strip()
    if normalized:
        p = Path(normalized)
        if not p.is_absolute():
            p = project_root / p
        if p.is_dir() or p.is_file():
            return p if p.is_dir() else p.parent
        return None
    return input_images.get(source_key)


def _only_tiff(paths: list[Path]) -> list[Path]:
    """Keep only paths with a TIFF extension."""
    return [p for p in paths if p.suffix.lower() in {".tif", ".tiff"}]


def _glob_tifs(directory: Path, source_key: str, custom_glob: str) -> list[Path]:
    """Find TIFF files in *directory* using a smart glob strategy.

    Priority:
    1. *custom_glob* if non-empty (filtered to TIFF extensions).
    2. Source-specific pattern from ``_MASK_GLOBS`` (e.g. ``*_cp_masks.tif``
       for segmented).
    3. Fallback to ``*.tif`` if nothing matched.
    """
    if custom_glob:
        files = _only_tiff(sorted(directory.glob(custom_glob)))
        if files:
            return files

    default_pat = _MASK_GLOBS.get(source_key, "")
    if default_pat:
        files = sorted(directory.glob(default_pat))
        if files:
            return files

    return sorted(list(directory.glob("*.tif")) + list(directory.glob("*.tiff")))


class IntensityStatsPlugin(BFS2Plugin):
    """Compute intensity statistics per segmented object."""

    name = "Intensity Statistics"
    description = (
        "Measure mean, median, and std intensity per label "
        "in segmentation masks overlaid on raw or preprocessed images."
    )
    version = "1.0.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="image_source",
                label="Image Source",
                widget_type="selectbox",
                options=["preprocessed", "raw"],
                default="preprocessed",
                help="Which images to measure intensity on",
            ),
            PluginWidget(
                key="mask_source",
                label="Mask Source",
                widget_type="selectbox",
                options=["tracked", "segmented"],
                default="tracked",
                help="Which masks to use for labels",
            ),
            PluginWidget(
                key="percentile_low",
                label="Low Percentile Cutoff",
                widget_type="slider",
                default=5.0,
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                help="Exclude pixels below this percentile per label",
            ),
            PluginWidget(
                key="percentile_high",
                label="High Percentile Cutoff",
                widget_type="slider",
                default=95.0,
                min_value=50.0,
                max_value=100.0,
                step=1.0,
                help="Exclude pixels above this percentile per label",
            ),
            PluginWidget(
                key="output_format",
                label="Output Format",
                widget_type="selectbox",
                options=["csv", "parquet"],
                default="csv",
                help="File format for the results table",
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
        image_src = params.get("image_source", "preprocessed")
        mask_src = params.get("mask_source", "tracked")
        image_override = (params.get("image_path") or "").strip()
        mask_override = (params.get("mask_path") or "").strip()

        if not image_override and image_src not in input_images:
            return f"Image source '{image_src}' not found. Available: {', '.join(sorted(input_images.keys()))}"
        if not mask_override and mask_src not in input_images:
            return f"Mask source '{mask_src}' not found. Available: {', '.join(sorted(input_images.keys()))}"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        image_src = params.get("image_source", "preprocessed")
        mask_src = params.get("mask_source", "tracked")
        image_dir = _resolve_dir(params.get("image_path", ""), image_src, input_images, project_root)
        mask_dir = _resolve_dir(params.get("mask_path", ""), mask_src, input_images, project_root)
        if image_dir is None:
            return PluginResult(success=False, error_message=f"Image directory not found for '{image_src}'")
        if mask_dir is None:
            return PluginResult(success=False, error_message=f"Mask directory not found for '{mask_src}'")

        pct_low = params.get("percentile_low", 5.0)
        pct_high = params.get("percentile_high", 95.0)
        mask_glob = (params.get("mask_glob") or "").strip()

        # Collect TIFF files from both directories
        image_files = sorted(image_dir.glob("*.tif"))
        mask_files = _glob_tifs(mask_dir, mask_src, mask_glob)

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

        # Process each pair
        from tifffile import imread

        all_rows: list[dict[str, Any]] = []
        files_processed = 0

        for img_path in image_files:
            # Find matching mask by stem
            matching_masks = [m for m in mask_files if m.stem.startswith(img_path.stem)]
            if not matching_masks:
                continue

            mask_path = matching_masks[0]
            img = imread(str(img_path))
            mask = imread(str(mask_path))

            labels = np.unique(mask)
            labels = labels[labels > 0]  # skip background

            for label_id in labels:
                region = img[mask == label_id].astype(np.float64)
                if region.size == 0:
                    continue

                low_val = np.percentile(region, pct_low)
                high_val = np.percentile(region, pct_high)
                trimmed = region[(region >= low_val) & (region <= high_val)]

                all_rows.append(
                    {
                        "file": img_path.name,
                        "label": int(label_id),
                        "mean": float(np.mean(trimmed)) if trimmed.size > 0 else 0.0,
                        "median": float(np.median(trimmed)) if trimmed.size > 0 else 0.0,
                        "std": float(np.std(trimmed)) if trimmed.size > 0 else 0.0,
                        "pixel_count": int(region.size),
                    }
                )

            files_processed += 1

        # Write output
        output_dir = project_root / "plugin_output" / "intensity_stats"
        output_dir.mkdir(parents=True, exist_ok=True)

        fmt = params.get("output_format", "csv")
        if fmt == "parquet":
            try:
                import pandas as pd

                df = pd.DataFrame(all_rows)
                out_path = output_dir / "intensity_stats.parquet"
                df.to_parquet(out_path, index=False)
            except ImportError:
                # Fallback to CSV if pandas not available
                fmt = "csv"

        if fmt == "csv":
            out_path = output_dir / "intensity_stats.csv"
            if all_rows:
                with open(out_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
                    writer.writeheader()
                    writer.writerows(all_rows)
            else:
                out_path.write_text("file,label,mean,median,std,pixel_count\n")

        return PluginResult(
            success=True,
            output_paths={"results": out_path},
            summary={
                "files_processed": files_processed,
                "total_labels": len(all_rows),
                "output_file": str(out_path),
            },
        )
