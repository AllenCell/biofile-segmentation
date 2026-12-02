"""Measure axial epithelial extent from a complete, filled tissue/cell mask.

This measures Z-directed thickness, not surface-normal thickness. Background,
columns touching the Z boundary, and discontinuous columns are excluded from
summary thickness statistics and represented by NaN in the thickness map.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from bfs2.plugins.base import BFS2Plugin, PluginArtifact, PluginResult, PluginWidget


def measure_axial_thickness(
    labels: np.ndarray, voxel_xy_um: float, voxel_z_um: float
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Return a YX thickness map, QC flags, and calibrated summary measurements.

    Labels must be a single ZYX integer volume with zero background. QC flags:
    0 background, 1 measured, 2 clipped at Z boundary, 3 discontinuous, 4 both.
    A run of N occupied voxels measures N * voxel_z_um between voxel faces.
    Adjacent cell IDs form continuous tissue; internal empty voxels do not.
    """
    if labels.ndim != 3 or min(labels.shape) < 1:
        raise ValueError("Expected one nonempty ZYX label volume; select a single timepoint and channel")
    if labels.dtype.kind not in "biu" or np.any(labels < 0):
        raise ValueError("Expected nonnegative integer labels or a boolean tissue mask")
    if not all(np.isfinite(v) and v > 0 for v in (voxel_xy_um, voxel_z_um)):
        raise ValueError("Voxel sizes must be positive finite micrometers")
    foreground = labels > 0
    count = foreground.sum(axis=0)
    occupied = count > 0
    first = foreground.argmax(axis=0)
    last = labels.shape[0] - 1 - foreground[::-1].argmax(axis=0)
    span = last - first + 1
    clipped = occupied & (foreground[0] | foreground[-1])
    gapped = occupied & (span != count)
    valid = occupied & ~clipped & ~gapped
    flags = np.zeros(occupied.shape, dtype=np.uint8)
    flags[valid] = 1
    flags[clipped & ~gapped] = 2
    flags[gapped & ~clipped] = 3
    flags[gapped & clipped] = 4
    thickness = np.full(occupied.shape, np.nan, dtype=np.float32)
    thickness[valid] = span[valid] * voxel_z_um
    values = thickness[valid]
    stats: dict[str, float | int] = {
        "foreground_voxels": int(count.sum()),
        "foreground_volume_um3": float(count.sum() * voxel_xy_um**2 * voxel_z_um),
        "occupied_columns": int(occupied.sum()),
        "measured_columns": int(valid.sum()),
        "clipped_columns": int(clipped.sum()),
        "discontinuous_columns": int(gapped.sum()),
        "projected_area_um2": float(occupied.sum() * voxel_xy_um**2),
        "measured_area_um2": float(valid.sum() * voxel_xy_um**2),
        "thickness_mean_um": float(values.mean()) if values.size else float("nan"),
        "thickness_median_um": float(np.median(values)) if values.size else float("nan"),
        "thickness_min_um": float(values.min()) if values.size else float("nan"),
        "thickness_max_um": float(values.max()) if values.size else float("nan"),
    }
    return thickness, flags, stats


class EpitheliumThicknessPlugin(BFS2Plugin):
    """Axial thickness and coverage QC for an epithelial sheet aligned with XY."""

    name = "Epithelium Thickness"
    output_slug = "epithelium_thickness"
    version = "1.0.0"
    description = "Measure Z-directed thickness from filled epithelial masks, excluding clipped and gapped columns."

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="labels_path",
                label="Filled tissue / cell labels file or folder",
                widget_type="file_path",
                default="",
                help="One ZYX TIFF per scene/timepoint. Use cell-body or tissue masks, never nuclei or membrane outlines.",
            ),
            PluginWidget(
                key="labels_glob",
                label="Label file pattern",
                widget_type="text_input",
                default="*_cp_masks.tif",
                help="Nonrecursive pattern inside the selected folder; select exactly one mask source.",
            ),
            PluginWidget(
                key="voxel_xy_um",
                label="XY pixel size (µm)",
                widget_type="number_input",
                default=0.0,
                min_value=0.0,
                step=0.01,
                help="Enter the measured sampling of the mask grid.",
            ),
            PluginWidget(
                key="voxel_z_um",
                label="Z step (µm)",
                widget_type="number_input",
                default=0.0,
                min_value=0.0,
                step=0.01,
                help="Enter the measured sampling of the mask grid.",
            ),
        ]

    def validate_inputs(self, params: dict[str, Any], input_images: dict[str, Path]) -> str | None:
        if not str(params.get("labels_path", "")).strip():
            return "Choose the filled tissue / cell labels file or folder"
        try:
            if not all(np.isfinite(float(params[k])) and float(params[k]) > 0 for k in ("voxel_xy_um", "voxel_z_um")):
                return "Enter positive finite XY and Z voxel sizes in micrometers"
        except (KeyError, ValueError, TypeError):
            return "Enter positive finite XY and Z voxel sizes in micrometers"
        pattern = str(params.get("labels_glob", "*_cp_masks.tif"))
        if not pattern or "/" in pattern or "\\" in pattern:
            return "Use a nonrecursive filename pattern inside the selected labels folder"
        return None

    def run(self, params: dict[str, Any], project_root: Path, input_images: dict[str, Path]) -> PluginResult:
        error = self.validate_inputs(params, input_images)
        if error:
            return PluginResult(success=False, error_message=error)
        source = Path(params["labels_path"])
        if not source.is_absolute():
            source = project_root / source
        files = [source] if source.is_file() else sorted(source.glob(params.get("labels_glob", "*_cp_masks.tif")))
        files = [p for p in files if p.is_file() and p.suffix.lower() in (".tif", ".tiff")]
        if not files:
            return PluginResult(success=False, error_message=f"No label TIFFs matched in {source}")
        layout = self.output_layout(project_root)
        layout.ensure("arrays", "labels", "tables")
        artifacts: list[PluginArtifact] = []
        rows: list[dict[str, Any]] = []
        try:
            for path in files:
                thickness, flags, stats = measure_axial_thickness(
                    tifffile.imread(path), float(params["voxel_xy_um"]), float(params["voxel_z_um"])
                )
                thickness_path = layout.arrays / f"{path.stem}_axial_thickness_um.tif"
                flags_path = layout.labels / f"{path.stem}_thickness_qc.tif"
                tifffile.imwrite(thickness_path, thickness, metadata={"axes": "YX"})
                tifffile.imwrite(flags_path, flags, metadata={"axes": "YX"})
                artifacts.extend(
                    [
                        PluginArtifact(thickness_path, "arrays", "Axial thickness (µm); NaN for excluded columns"),
                        PluginArtifact(
                            flags_path, "labels", "QC: 0 background; 1 measured; 2 clipped; 3 gapped; 4 both"
                        ),
                    ]
                )
                rows.append(
                    {
                        "source_file": str(path),
                        "voxel_xy_um": params["voxel_xy_um"],
                        "voxel_z_um": params["voxel_z_um"],
                        **stats,
                    }
                )
        except (OSError, ValueError) as exc:
            return PluginResult(success=False, error_message=str(exc), artifacts=artifacts)
        table = layout.tables / "epithelium_thickness.csv"
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        artifacts.append(
            PluginArtifact(table, "tables", "One row per input volume; thickness and excluded-column counts")
        )
        return PluginResult(
            output_paths={"metrics_csv": table},
            artifacts=artifacts,
            summary={
                "volumes": len(rows),
                "measured_columns": sum(r["measured_columns"] for r in rows),
                "measurement": "Z-directed thickness; inspect QC maps before interpretation",
            },
        )
