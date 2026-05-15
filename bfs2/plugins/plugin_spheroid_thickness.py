"""
BFS2 Plugin: Spheroid Thickness Metrics.

Quantifies 3D epithelial spheroid geometry from labeled mask volumes where
each spheroid (colony) has a unique integer label. Computes core geometry,
directional thickness maps, asymmetry, and optional cell-based predictions.

Metrics computed per label:
    - **Core geometry**: solid/lumen/shell volumes, occupancy & lumen fractions,
      equivalent-sphere diameters.
    - **Directional thickness**: spherical T(theta, phi) map, mean/std/min/max/CV.
    - **Top vs bottom asymmetry**: mean thickness in upper vs lower hemisphere.
    - **Principal-axis diameters**: ellipsoid approximation for outer and lumen.
    - **Cell-based prediction** (optional): predicted inner diameter from
      N_cells x mean_cell_vol constraint.

Naming convention:
    - File: ``plugin_spheroid_thickness.py``
    - Class: ``SpheroidThicknessPlugin``
    - Name: ``"Spheroid Thickness Metrics"``
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import binary_fill_holes
from skimage import morphology

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget

logger = logging.getLogger(__name__)


class SpheroidThicknessPlugin(BFS2Plugin):
    """Quantify 3D spheroid geometry and thickness from labeled masks.

    Reads 3D labeled TIFF volumes, detects lumen via hole-filling,
    constructs spherical thickness maps, and computes geometry metrics
    including volumes, diameters, asymmetry, and optional cell-based
    inner diameter predictions.
    """

    name = "Spheroid Thickness Metrics"
    description = (
        "Compute spheroid volumes, thickness maps, asymmetry, principal "
        "axes, and optional cell-based inner diameter predictions from "
        "3D labeled mask volumes."
    )
    version = "1.0.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="labels_path",
                label="Labels TIFF (or directory for batch)",
                widget_type="file_path",
                default="",
                help=(
                    "Path to a single 3D labeled TIFF or a directory for batch mode. "
                    "Label 0 = background; each spheroid has a unique positive integer."
                ),
            ),
            PluginWidget(
                key="spacing",
                label="Voxel Spacing (z,y,x µm)",
                widget_type="text_input",
                default="1.0,1.0,1.0",
                help="Comma-separated voxel spacing in µm: z,y,x. Leave empty for OME metadata.",
            ),
            PluginWidget(
                key="theta_bins",
                label="Theta Bins",
                widget_type="number_input",
                default=181,
                min_value=10.0,
                max_value=1000.0,
                step=1.0,
                help="Number of θ bins for spherical thickness map (pole-to-pole)",
            ),
            PluginWidget(
                key="phi_bins",
                label="Phi Bins",
                widget_type="number_input",
                default=360,
                min_value=10.0,
                max_value=1000.0,
                step=1.0,
                help="Number of φ bins for spherical thickness map (azimuthal)",
            ),
            PluginWidget(
                key="labels_min",
                label="Min Label ID",
                widget_type="number_input",
                default=1,
                min_value=0.0,
                max_value=100000.0,
                step=1.0,
                help="Minimum label ID to process (0 is always background)",
            ),
            PluginWidget(
                key="labels_max",
                label="Max Label ID (0 = no limit)",
                widget_type="number_input",
                default=0,
                min_value=0.0,
                max_value=100000.0,
                step=1.0,
                help="Maximum label ID to process (0 = process all)",
            ),
            PluginWidget(
                key="save_png",
                label="Save Thickness Map PNGs",
                widget_type="checkbox",
                default=True,
                help="Generate per-label thickness heatmap and θ-profile PNGs",
            ),
            PluginWidget(
                key="cells_csv",
                label="Cells CSV (optional)",
                widget_type="file_path",
                default="",
                help=(
                    "CSV with columns: label, n_cells/n_nuclei, mean_cell_vol_um3. "
                    "Enables prediction of inner diameter from cell count."
                ),
            ),
            PluginWidget(
                key="time_regex",
                label="Timepoint Regex",
                widget_type="text_input",
                default=r"_T(\d+)",
                help="Regex to extract timepoint from filename (default: _T(\\d+))",
            ),
            PluginWidget(
                key="batch_glob",
                label="Batch Glob Pattern",
                widget_type="text_input",
                default="*_colony_mask_3d.tif",
                help="Glob pattern for batch mode (when labels_path is a directory)",
            ),
            PluginWidget(
                key="workers",
                label="Batch Workers",
                widget_type="number_input",
                default=0,
                min_value=0.0,
                max_value=32.0,
                step=1.0,
                help="Number of parallel workers for batch mode (0 = sequential)",
            ),
        ]

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        if not params.get("labels_path", "").strip():
            return "Labels TIFF path (or directory) is required"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        labels_path = _resolve_path(params["labels_path"], project_root)
        spacing_str = params.get("spacing", "1.0,1.0,1.0").strip() or None
        theta = int(params.get("theta_bins", 181))
        phi = int(params.get("phi_bins", 360))
        labels_min = int(params.get("labels_min", 1))
        labels_max_val = int(params.get("labels_max", 0))
        labels_max = labels_max_val if labels_max_val > 0 else None
        save_png = bool(params.get("save_png", True))
        cells_csv = params.get("cells_csv", "").strip() or None
        if cells_csv:
            cells_csv = str(_resolve_path(cells_csv, project_root))
        time_regex = params.get("time_regex", r"_T(\d+)").strip() or None
        batch_glob = params.get("batch_glob", "*_colony_mask_3d.tif").strip()
        workers = int(params.get("workers", 0))

        output_dir = project_root / "plugin_output" / "spheroid_thickness"
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if labels_path.is_dir():
                # Batch mode
                result_csv, all_rows = _batch_process(
                    in_dir=str(labels_path),
                    outdir=str(output_dir),
                    glob_pattern=batch_glob,
                    spacing=spacing_str,
                    theta=theta,
                    phi=phi,
                    labels_min=labels_min,
                    labels_max=labels_max,
                    save_png=save_png,
                    cells_csv=cells_csv,
                    time_regex=time_regex,
                    workers=workers,
                )
            else:
                # Single file mode
                result_csv, all_rows = _process_file(
                    labels_path=str(labels_path),
                    outdir=str(output_dir),
                    spacing=spacing_str,
                    theta=theta,
                    phi=phi,
                    labels_min=labels_min,
                    labels_max=labels_max,
                    save_png=save_png,
                    prefer_ome_spacing=True,
                    cells_csv=cells_csv,
                    time_regex=time_regex,
                )
        except Exception as exc:
            logger.exception("Spheroid thickness analysis failed")
            return PluginResult(success=False, error_message=str(exc))

        output_paths: dict[str, Path] = {"metrics_csv": Path(result_csv)}

        return PluginResult(
            success=True,
            output_paths=output_paths,
            summary={
                "labels_processed": len(all_rows),
                "output_csv": result_csv,
                "output_dir": str(output_dir),
                "batch_mode": labels_path.is_dir(),
            },
        )


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = project_root / p
    return p


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _parse_spacing(spacing: str | None) -> tuple[float, float, float]:
    if spacing is None or str(spacing).strip() == "":
        return (1.0, 1.0, 1.0)
    if isinstance(spacing, (tuple, list)) and len(spacing) == 3:
        return float(spacing[0]), float(spacing[1]), float(spacing[2])
    parts = [p.strip() for p in str(spacing).replace(";", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"spacing should be 'z,y,x' (um), got: {spacing}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _try_read_spacing_from_ome(path: str) -> tuple[float, float, float] | None:
    try:
        import tifffile as tiff

        with tiff.TiffFile(path) as tf:
            if tf.ome_metadata:
                from xml.etree import ElementTree as ET

                root = ET.fromstring(tf.ome_metadata)
                ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                px = root.find(".//ome:Pixels", ns)
                if px is None:
                    px = root.find(".//Pixels")
                if px is not None:
                    sx = float(px.attrib.get("PhysicalSizeX", "nan"))
                    sy = float(px.attrib.get("PhysicalSizeY", "nan"))
                    sz = float(px.attrib.get("PhysicalSizeZ", "nan"))
                    if all(np.isfinite([sz, sy, sx])):
                        return (sz, sy, sx)
    except Exception:
        pass
    return None


def _load_labels(path: str) -> np.ndarray:
    import tifffile as tiff

    arr = tiff.imread(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D labeled volume (Z,Y,X), got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        warnings.warn(f"Labels are not integer dtype (got {arr.dtype}). Casting to int32.", stacklevel=2)
        arr = arr.astype(np.int32, copy=False)
    return arr


def _load_cells_csv(path: str | None) -> dict[int, dict[str, float]]:
    if path is None:
        return {}
    if not os.path.exists(path):
        warnings.warn(f"cells_csv not found: {path}", stacklevel=2)
        return {}
    rows: dict[int, dict[str, float]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                label = int(r.get("label") or r.get("Label") or r.get("LABEL"))  # type: ignore[arg-type]
            except Exception:
                continue
            n = r.get("n_cells") or r.get("n_nuclei") or r.get("nuclei_count") or r.get("cells") or r.get("N")
            v = (
                r.get("mean_cell_vol_um3")
                or r.get("cell_volume_um3")
                or r.get("mean_cell_volume_um3")
                or r.get("cell_vol_um3")
            )
            try:
                n_val = float(n) if n is not None and n != "" else np.nan
            except Exception:
                n_val = np.nan
            try:
                v_val = float(v) if v is not None and v != "" else np.nan
            except Exception:
                v_val = np.nan
            rows[label] = {"N_cells": n_val, "mean_cell_vol_um3": v_val}
    return rows


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _label_bbox(mask: np.ndarray, pad: int = 2) -> tuple[slice, slice, slice]:
    coords = np.argwhere(mask)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    z0 = max(0, z0 - pad)
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    z1 = min(mask.shape[0], z1 + pad)
    y1 = min(mask.shape[1], y1 + pad)
    x1 = min(mask.shape[2], x1 + pad)
    return slice(z0, z1), slice(y0, y1), slice(x0, x1)


def _voxel_volume_um3(spacing: tuple[float, float, float]) -> float:
    return float(spacing[0]) * float(spacing[1]) * float(spacing[2])


def _coords_to_physical(
    zz: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    spacing: tuple[float, float, float],
    center_zyx: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sz, sy, sx = spacing
    Z = (zz - center_zyx[0]) * sz
    Y = (yy - center_zyx[1]) * sy
    X = (xx - center_zyx[2]) * sx
    return X, Y, Z


def _principal_axis_diameters(points_xyz: np.ndarray) -> tuple[float, float, float]:
    if points_xyz.shape[0] < 10:
        return (np.nan, np.nan, np.nan)
    centered = points_xyz - points_xyz.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    eigvals, _ = np.linalg.eigh(cov)
    eigvals = np.sort(eigvals)[::-1]
    axes = 2.0 * np.sqrt(5.0 * np.maximum(eigvals, 0.0))
    return (float(axes[0]), float(axes[1]), float(axes[2]))


def _equivalent_diameter_from_volume(volume_um3: float) -> float:
    if volume_um3 <= 0 or not np.isfinite(volume_um3):
        return np.nan
    r = ((3.0 * volume_um3) / (4.0 * math.pi)) ** (1.0 / 3.0)
    return 2.0 * r


# ---------------------------------------------------------------------------
# Lumen & boundary detection
# ---------------------------------------------------------------------------


def _find_lumen(mask: np.ndarray) -> np.ndarray:
    bg = ~mask
    filled = binary_fill_holes(bg)
    holes = filled & (~bg)
    return holes


def _boundary_voxels(mask: np.ndarray, lumen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    selem = morphology.ball(1)
    outside_bg = (~mask) & (~lumen)
    inner = mask & morphology.binary_dilation(lumen, footprint=selem)
    outer = mask & morphology.binary_dilation(outside_bg, footprint=selem)
    return inner, outer


# ---------------------------------------------------------------------------
# Spherical thickness map
# ---------------------------------------------------------------------------


def _bin_stat_min(values: np.ndarray, ii: np.ndarray, jj: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.full(shape, np.inf, dtype=np.float64)
    np.minimum.at(arr, (ii, jj), values)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _bin_stat_max(values: np.ndarray, ii: np.ndarray, jj: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.full(shape, -np.inf, dtype=np.float64)
    np.maximum.at(arr, (ii, jj), values)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _spherical_thickness_map(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    n_theta: int = 181,
    n_phi: int = 360,
) -> dict[str, Any]:
    lumen = _find_lumen(mask)
    inner_b, outer_b = _boundary_voxels(mask, lumen)

    if lumen.any():
        center_zyx = ndi.center_of_mass(lumen)
    else:
        center_zyx = ndi.center_of_mass(mask)
    if any(np.isnan(c) for c in center_zyx):
        center_zyx = tuple(s / 2.0 for s in mask.shape)

    iz, iy, ix = np.nonzero(inner_b)
    oz, oy, ox = np.nonzero(outer_b)

    iX, iY, iZ = _coords_to_physical(iz, iy, ix, spacing, center_zyx)  # type: ignore[arg-type]
    oX, oY, oZ = _coords_to_physical(oz, oy, ox, spacing, center_zyx)  # type: ignore[arg-type]

    iR = np.sqrt(iX**2 + iY**2 + iZ**2)
    oR = np.sqrt(oX**2 + oY**2 + oZ**2)

    ith = np.arccos(np.clip(iZ / np.maximum(iR, 1e-12), -1.0, 1.0))
    iph = np.arctan2(iY, iX)
    oth = np.arccos(np.clip(oZ / np.maximum(oR, 1e-12), -1.0, 1.0))
    oph = np.arctan2(oY, oX)

    theta_edges = np.linspace(0, np.pi, n_theta + 1, dtype=np.float64)
    phi_edges = np.linspace(-np.pi, np.pi, n_phi + 1, dtype=np.float64)

    ii_th = np.clip(np.digitize(ith, theta_edges) - 1, 0, n_theta - 1)
    ii_ph = np.clip(np.digitize(iph, phi_edges) - 1, 0, n_phi - 1)
    oi_th = np.clip(np.digitize(oth, theta_edges) - 1, 0, n_theta - 1)
    oi_ph = np.clip(np.digitize(oph, phi_edges) - 1, 0, n_phi - 1)

    R_inner = _bin_stat_min(iR, ii_th, ii_ph, (n_theta, n_phi))
    R_outer = _bin_stat_max(oR, oi_th, oi_ph, (n_theta, n_phi))

    thickness = R_outer - R_inner
    thickness[~np.isfinite(R_inner) | ~np.isfinite(R_outer)] = np.nan

    return {
        "theta_edges": theta_edges,
        "phi_edges": phi_edges,
        "R_inner": R_inner,
        "R_outer": R_outer,
        "thickness": thickness,
        "center_zyx": np.array(center_zyx, dtype=np.float64),
        "has_lumen": bool(lumen.any()),
    }


# ---------------------------------------------------------------------------
# Per-label metric computation
# ---------------------------------------------------------------------------


def _compute_metrics_for_label(
    label_id: int,
    labels: np.ndarray,
    spacing: tuple[float, float, float],
    n_theta: int,
    n_phi: int,
    save_png_dir: str | None = None,
    cells_meta: dict[int, dict[str, float]] | None = None,
) -> dict[str, Any]:
    mask_all = labels == label_id
    if not mask_all.any():
        return {}

    slz, sly, slx = _label_bbox(mask_all, pad=2)
    mask = mask_all[slz, sly, slx]

    vox_um3 = _voxel_volume_um3(spacing)
    shell_vol = float(mask.sum()) * vox_um3

    solid = binary_fill_holes(mask)
    outer_vol = float(solid.sum()) * vox_um3

    lumen = _find_lumen(mask)
    lumen_vol = float(lumen.sum()) * vox_um3

    occupancy_frac = float(shell_vol / outer_vol) if outer_vol > 0 else np.nan
    lumen_frac = float(lumen_vol / outer_vol) if outer_vol > 0 else np.nan

    outer_eq_diam = _equivalent_diameter_from_volume(outer_vol)
    inner_eq_diam = _equivalent_diameter_from_volume(lumen_vol)
    equiv_ratio = (
        float(inner_eq_diam / outer_eq_diam)
        if np.isfinite(inner_eq_diam) and np.isfinite(outer_eq_diam) and outer_eq_diam > 0
        else np.nan
    )

    # Principal axes
    oz, oy, ox = np.nonzero(solid)
    iz, iy, ix = np.nonzero(lumen)
    oX, oY, oZ = _coords_to_physical(oz, oy, ox, spacing, (0, 0, 0))
    iX, iY, iZ = _coords_to_physical(iz, iy, ix, spacing, (0, 0, 0))
    outer_axes = _principal_axis_diameters(np.c_[oX, oY, oZ])
    inner_axes = _principal_axis_diameters(np.c_[iX, iY, iZ]) if iz.size else (np.nan, np.nan, np.nan)

    # Spherical thickness
    sph = _spherical_thickness_map(mask, spacing, n_theta=n_theta, n_phi=n_phi)
    thickness = sph["thickness"]
    R_in = sph["R_inner"]
    R_out = sph["R_outer"]

    thick_vals = thickness[np.isfinite(thickness)]
    mean_thick = float(np.nanmean(thick_vals)) if thick_vals.size else np.nan
    std_thick = float(np.nanstd(thick_vals)) if thick_vals.size else np.nan
    min_thick = float(np.nanmin(thick_vals)) if thick_vals.size else np.nan
    max_thick = float(np.nanmax(thick_vals)) if thick_vals.size else np.nan
    cv_thick = float(std_thick / mean_thick) if np.isfinite(std_thick) and mean_thick > 0 else np.nan

    mean_R_in = float(np.nanmean(R_in)) if np.isfinite(R_in).any() else np.nan
    mean_R_out = float(np.nanmean(R_out)) if np.isfinite(R_out).any() else np.nan
    measured_ratio = (
        float(mean_R_in / mean_R_out)
        if np.isfinite(mean_R_in) and np.isfinite(mean_R_out) and mean_R_out > 0
        else np.nan
    )

    # Top vs bottom asymmetry
    theta_edges = sph["theta_edges"]
    mid = int(np.searchsorted(theta_edges, np.pi / 2.0))
    top_mean = float(np.nanmean(thickness[:mid, :])) if thick_vals.size else np.nan
    bot_mean = float(np.nanmean(thickness[mid:, :])) if thick_vals.size else np.nan
    top_bottom_delta = float(top_mean - bot_mean) if np.isfinite(top_mean) and np.isfinite(bot_mean) else np.nan
    top_bottom_ratio = (
        float(top_mean / bot_mean) if np.isfinite(top_mean) and np.isfinite(bot_mean) and bot_mean != 0 else np.nan
    )

    # Cell-based predictions
    N_cells = np.nan
    mean_cell_vol_um3 = np.nan
    inner_diam_pred_um = np.nan
    inner_diam_pred_resid_um = np.nan
    if isinstance(cells_meta, dict) and label_id in cells_meta:
        N_cells = float(cells_meta[label_id].get("N_cells", np.nan))
        mean_cell_vol_um3 = float(cells_meta[label_id].get("mean_cell_vol_um3", np.nan))
        if np.isfinite(N_cells) and np.isfinite(mean_cell_vol_um3):
            R_out_measured = 0.5 * outer_eq_diam
            V_shell_pred = N_cells * mean_cell_vol_um3
            R_in_cubed = max(R_out_measured**3 - (3.0 * V_shell_pred) / (4.0 * math.pi), 0.0)
            R_in_pred = R_in_cubed ** (1.0 / 3.0)
            inner_diam_pred_um = 2.0 * R_in_pred
            inner_diam_meas_um = 2.0 * mean_R_in if np.isfinite(mean_R_in) else inner_eq_diam
            inner_diam_pred_resid_um = (
                float(inner_diam_meas_um - inner_diam_pred_um)
                if np.isfinite(inner_diam_meas_um) and np.isfinite(inner_diam_pred_um)
                else np.nan
            )

    # Save PNGs
    if save_png_dir is not None:
        _save_thickness_pngs(label_id, thickness, theta_edges, R_in, R_out, save_png_dir)

    return {
        "label": int(label_id),
        "solid_volume_um3": float(outer_vol),
        "lumen_volume_um3": float(lumen_vol),
        "shell_volume_um3": float(shell_vol),
        "occupancy_fraction": float(occupancy_frac),
        "lumen_fraction": float(lumen_frac),
        "outer_eq_diam_um": float(outer_eq_diam),
        "inner_eq_diam_um": float(inner_eq_diam),
        "equiv_inner_outer_diam_ratio": float(equiv_ratio),
        "measured_inner_outer_diam_ratio": float(measured_ratio),
        "outer_axis1_um": float(outer_axes[0]),
        "outer_axis2_um": float(outer_axes[1]),
        "outer_axis3_um": float(outer_axes[2]),
        "inner_axis1_um": float(inner_axes[0]) if np.isfinite(inner_axes[0]) else np.nan,
        "inner_axis2_um": float(inner_axes[1]) if np.isfinite(inner_axes[1]) else np.nan,
        "inner_axis3_um": float(inner_axes[2]) if np.isfinite(inner_axes[2]) else np.nan,
        "thickness_mean_um": float(mean_thick),
        "thickness_std_um": float(std_thick),
        "thickness_min_um": float(min_thick),
        "thickness_max_um": float(max_thick),
        "thickness_cv": float(cv_thick),
        "top_mean_thickness_um": float(top_mean),
        "bottom_mean_thickness_um": float(bot_mean),
        "top_minus_bottom_um": float(top_bottom_delta),
        "top_div_bottom": float(top_bottom_ratio),
        "cells_csv_N_cells": float(N_cells),
        "cells_csv_mean_cell_vol_um3": float(mean_cell_vol_um3),
        "pred_inner_diam_um_from_cells": float(inner_diam_pred_um),
        "pred_vs_meas_inner_diam_resid_um": float(inner_diam_pred_resid_um),
    }


def _save_thickness_pngs(
    label_id: int,
    thickness: np.ndarray,
    theta_edges: np.ndarray,
    R_in: np.ndarray,
    R_out: np.ndarray,
    save_png_dir: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    os.makedirs(save_png_dir, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.imshow(thickness, origin="lower", aspect="auto")
    plt.colorbar(label="Thickness (µm)")
    plt.xlabel("φ bins (−π → π)")
    plt.ylabel("θ bins (0=top → π=bottom)")
    plt.title(f"Label {label_id}: Spherical Thickness Map")
    plt.tight_layout()
    plt.savefig(os.path.join(save_png_dir, f"label_{label_id:04d}_thickness_map.png"), dpi=200)
    plt.close()

    theta_centers = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    theta_profile = np.nanmean(thickness, axis=1)
    plt.figure(figsize=(6, 4))
    plt.plot(theta_centers, theta_profile)
    plt.xlabel("θ (rad)  [0=top, π=bottom]")
    plt.ylabel("Mean thickness (µm)")
    plt.title(f"Label {label_id}: θ-profile")
    plt.tight_layout()
    plt.savefig(os.path.join(save_png_dir, f"label_{label_id:04d}_theta_profile.png"), dpi=200)
    plt.close()

    np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_thickness.npy"), thickness)
    np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_R_inner.npy"), R_in)
    np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_R_outer.npy"), R_out)


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------


def _extract_timepoint_from_name(path: str, regex: str | None = None) -> tuple[int | float, str | None]:
    pat = regex or r"_T(\d+)"
    m = re.search(pat, os.path.basename(path))
    if not m:
        return float("nan"), None
    s = m.group(1)
    try:
        return int(s), s
    except Exception:
        return float("nan"), s


def _safe_basename(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)


def _row_with_context(
    row: dict[str, Any],
    labels_path: str,
    spacing: tuple[float, float, float],
    time_regex: str | None = None,
) -> dict[str, Any]:
    tp_int, tp_str = _extract_timepoint_from_name(labels_path, time_regex)
    row["source_path"] = os.fspath(labels_path)
    row["source_name"] = os.path.basename(labels_path)
    row["timepoint_index"] = tp_int
    row["timepoint_str"] = tp_str if tp_str is not None else ""
    row["spacing_z_um"] = float(spacing[0])
    row["spacing_y_um"] = float(spacing[1])
    row["spacing_x_um"] = float(spacing[2])
    return row


# ---------------------------------------------------------------------------
# Single-file processor
# ---------------------------------------------------------------------------


def _process_file(
    labels_path: str,
    outdir: str,
    spacing: str | None,
    theta: int,
    phi: int,
    labels_min: int,
    labels_max: int | None,
    save_png: bool,
    prefer_ome_spacing: bool,
    cells_csv: str | None,
    time_regex: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    if spacing is not None:
        sp = _parse_spacing(spacing)
    elif prefer_ome_spacing:
        ome_sp = _try_read_spacing_from_ome(labels_path)
        sp = ome_sp if ome_sp is not None else (1.0, 1.0, 1.0)
    else:
        sp = (1.0, 1.0, 1.0)
    logger.info("Using spacing (z,y,x) µm: %s for %s", sp, labels_path)

    cells_meta = _load_cells_csv(cells_csv) if cells_csv else {}

    lab = _load_labels(labels_path)
    label_ids = np.unique(lab)
    label_ids = label_ids[label_ids >= labels_min]
    if labels_max is not None:
        label_ids = label_ids[label_ids <= labels_max]
    label_ids = [int(x) for x in label_ids if x != 0]
    logger.info("%s: %d labels (excluding 0)", labels_path, len(label_ids))

    rows: list[dict[str, Any]] = []
    os.makedirs(outdir, exist_ok=True)
    base = _safe_basename(labels_path)
    png_dir = os.path.join(outdir, "per_label", base) if save_png else None
    if png_dir is not None:
        os.makedirs(png_dir, exist_ok=True)

    for lid in label_ids:
        try:
            m = _compute_metrics_for_label(
                lid, lab, sp, n_theta=theta, n_phi=phi, save_png_dir=png_dir, cells_meta=cells_meta
            )
            if m:
                rows.append(_row_with_context(m, labels_path, sp, time_regex=time_regex))
        except Exception as e:
            warnings.warn(f"{labels_path} label {lid} failed: {e}", stacklevel=2)

    if not rows:
        raise RuntimeError(f"No labels processed for {labels_path}")

    csv_path = os.path.join(outdir, f"{base}_spheroid_metrics.csv")
    keys = sorted(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(outdir, f"{base}_meta.json"), "w") as f:
        json.dump(
            {
                "labels_path": labels_path,
                "spacing_um": sp,
                "theta": theta,
                "phi": phi,
                "n_labels": len(rows),
                "cells_csv": cells_csv,
                "time_regex": time_regex,
            },
            f,
            indent=2,
        )

    logger.info("Done: %s -> %s", labels_path, csv_path)
    return csv_path, rows


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------


def _process_file_mp(args: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
    return _process_file(*args)


def _batch_process(
    in_dir: str,
    outdir: str,
    glob_pattern: str,
    spacing: str | None,
    theta: int,
    phi: int,
    labels_min: int,
    labels_max: int | None,
    save_png: bool,
    cells_csv: str | None,
    time_regex: str | None,
    workers: int,
) -> tuple[str, list[dict[str, Any]]]:
    import glob as _glob

    os.makedirs(outdir, exist_ok=True)
    paths = sorted(_glob.glob(os.path.join(in_dir, glob_pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matched {glob_pattern} in {in_dir}")

    logger.info("Found %d files. Writing to: %s", len(paths), outdir)
    args_list = [
        (p, outdir, spacing, theta, phi, labels_min, labels_max, save_png, True, cells_csv, time_regex) for p in paths
    ]

    all_rows: list[dict[str, Any]] = []

    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        logger.info("Using multiprocessing with %d workers", workers)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_file_mp, a) for a in args_list]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    csv_path, rows = fut.result()
                    logger.info("[%d/%d] Done: %s", i, len(paths), csv_path)
                    all_rows.extend(rows)
                except Exception as e:
                    warnings.warn(f"One file failed in pool: {e}", stacklevel=2)
    else:
        for i, a in enumerate(args_list, 1):
            csv_path, rows = _process_file(*a)
            logger.info("[%d/%d] Done: %s", i, len(paths), csv_path)
            all_rows.extend(rows)

    combined_csv = os.path.join(outdir, "spheroid_metrics_all.csv")
    if all_rows:
        keys = sorted(all_rows[0].keys())
        with open(combined_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_rows)

    logger.info("Combined CSV -> %s", combined_csv)
    return combined_csv, all_rows
