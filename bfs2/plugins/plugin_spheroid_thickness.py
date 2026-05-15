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
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget
from bfs2.utils.xp import (
    HAS_CUPY,
    asnumpy,
    get_array_module,
    get_array_module_from_array,
    get_scipy_ndimage,
)

logger = logging.getLogger(__name__)
_MATPLOTLIB_SAVE_LOCK = threading.Lock()

# Known glob patterns for mask TIFFs produced by the BFS2 pipeline, checked
# in priority order during auto-discovery.  The segmentation stage writes
# ``*_cp_masks.tif``, tracking writes ``*_tracked.tif``, and the legacy
# pattern ``*_colony_mask_3d.tif`` is kept for backwards compatibility.
_KNOWN_MASK_GLOBS: tuple[str, ...] = (
    "*_cp_masks.tif",
    "*_tracked.tif",
    "*_colony_mask_3d.tif",
)

# ---------------------------------------------------------------------------
# Metric definitions — used for the in-app "Metric Reference" expander and
# as the single source of truth for docs/plugins/spheroid_thickness_metrics.md.
# Keys match the CSV column names exactly.
# ---------------------------------------------------------------------------

METRIC_DEFINITIONS: dict[str, str] = {
    # -- Identification & context --
    "label": "Connected-component label ID for this colony (>= 1).",
    "source_path": "Full filesystem path to the input TIFF.",
    "source_name": "Filename portion of source_path.",
    "timepoint_index": "Integer timepoint extracted from the filename via _T(\\d+) regex. NaN if not found.",
    "timepoint_str": "Raw matched string of the timepoint (e.g. '005'). Empty if not found.",
    "spacing_z_um": "Voxel spacing along Z (um) used for this file.",
    "spacing_y_um": "Voxel spacing along Y (um) used for this file.",
    "spacing_x_um": "Voxel spacing along X (um) used for this file.",
    # -- Core geometry: volumes --
    "solid_volume_um3": (
        "Volume of the filled solid (shell + lumen): V_solid = |F| * V_vox, "
        "where F = shell union lumen and V_vox = dz * dy * dx."
    ),
    "lumen_volume_um3": "Volume of the interior cavity: V_lumen = |L| * V_vox.",
    "shell_volume_um3": "Volume occupied by cell material only: V_shell = |S| * V_vox.",
    "occupancy_fraction": "Fraction of the filled solid occupied by cells: V_shell / V_solid.",
    "lumen_fraction": "Fraction of the filled solid that is lumen: V_lumen / V_solid.",
    # -- Equivalent-sphere diameters --
    "outer_eq_diam_um": ("Equivalent-sphere diameter of the filled solid: d_outer = 2 * (3*V_solid / (4*pi))^(1/3)."),
    "inner_eq_diam_um": ("Equivalent-sphere diameter of the lumen: d_inner = 2 * (3*V_lumen / (4*pi))^(1/3)."),
    "equiv_inner_outer_diam_ratio": (
        "Ratio of equivalent-sphere diameters: d_inner / d_outer. Near 1 = thin shell; near 0 = small or absent lumen."
    ),
    # -- Radial geometry --
    "measured_inner_outer_diam_ratio": (
        "Ratio of mean inner to mean outer centroid-ray distance: "
        "mean(R_inner) / mean(R_outer), averaged over all angular bins."
    ),
    # -- Principal-axis diameters (PCA ellipsoid) --
    "outer_axis1_um": (
        "Longest principal-axis diameter of the filled solid. "
        "Computed as a_k = 2*sqrt(5*lambda_k), lambda_k from PCA on physical coordinates."
    ),
    "outer_axis2_um": "Second-longest principal-axis diameter of the filled solid.",
    "outer_axis3_um": "Shortest principal-axis diameter of the filled solid.",
    "inner_axis1_um": "Longest principal-axis diameter of the lumen. NaN if no lumen.",
    "inner_axis2_um": "Second-longest principal-axis diameter of the lumen. NaN if no lumen.",
    "inner_axis3_um": "Shortest principal-axis diameter of the lumen. NaN if no lumen.",
    # -- Surface-normal thickness (primary) --
    "thickness_method": "Always 'surface_normal'. Indicates algorithm used for primary thickness columns.",
    "thickness_mean_um": (
        "Mean surface-normal thickness: mean of the Euclidean distance transform "
        "evaluated at every inner-boundary (lumen-wall) voxel."
    ),
    "thickness_std_um": "Standard deviation of the surface-normal thickness samples.",
    "thickness_min_um": "Minimum surface-normal thickness across all inner-boundary voxels.",
    "thickness_max_um": "Maximum surface-normal thickness across all inner-boundary voxels.",
    "thickness_cv": (
        "Coefficient of variation of surface-normal thickness: "
        "std / mean. Higher values indicate more uneven wall thickness."
    ),
    "thickness_n_inner_samples": ("Number of inner-boundary voxels over which thickness statistics were computed."),
    # -- Centroid-ray (radial) thickness (secondary) --
    "radial_thickness_mean_um": (
        "Mean centroid-ray thickness: for each angular bin (theta, phi), "
        "t_radial = R_outer - R_inner. This is the mean over all finite bins."
    ),
    "radial_thickness_std_um": "Standard deviation of centroid-ray thickness over all finite angular bins.",
    "radial_thickness_min_um": "Minimum centroid-ray thickness over all finite angular bins.",
    "radial_thickness_max_um": "Maximum centroid-ray thickness over all finite angular bins.",
    # -- Top / bottom asymmetry --
    "top_mean_thickness_um": ("Mean surface-normal thickness in the upper hemisphere (theta < pi/2, towards +Z)."),
    "bottom_mean_thickness_um": ("Mean surface-normal thickness in the lower hemisphere (theta >= pi/2)."),
    "top_minus_bottom_um": ("Asymmetry delta: top_mean - bottom_mean. Positive when the top hemisphere is thicker."),
    "top_div_bottom": ("Asymmetry ratio: top_mean / bottom_mean. Values > 1 indicate a top-heavy asymmetry."),
    # -- Cell-based predictions (optional) --
    "cells_csv_N_cells": "Number of cells (N) in this colony counted from the cell instance mask. NaN if unavailable.",
    "cells_csv_mean_cell_vol_um3": (
        "Mean cell volume (V_cell) in µm³. Uses feature CSV volumes when available, else mask voxel counts."
    ),
    "pred_inner_diam_um_from_cells": (
        "Predicted inner diameter from cell-volume conservation: "
        "d_in_pred = 2 * (R_out^3 - 3*N*V_cell / (4*pi))^(1/3), "
        "clamped so the cube-root argument >= 0."
    ),
    "pred_vs_meas_inner_diam_resid_um": (
        "Residual: d_in_measured - d_in_predicted. "
        "Positive = measured lumen larger than predicted (less dense packing)."
    ),
    # -- Per-cell multilayering classification (optional) --
    "n_cells": "Number of cells classified for this colony (from instance segmentation).",
    "frac_both": (
        "Fraction of cells touching both basal (exterior) and apical (lumen) surfaces "
        "(simple-columnar cells). Starts near 1.0 for monolayers."
    ),
    "frac_basal_only": "Fraction of cells touching the exterior surface only.",
    "frac_apical_only": "Fraction of cells touching the lumen surface only.",
    "frac_neither": "Fraction of cells touching neither surface (fully interior).",
    "stratification_index": ("SI = 1 - frac_both. 0 = perfect monolayer; 1 = no cells span both surfaces."),
    "multilayering_index": (
        "MI = frac_neither. The fraction of cells with no surface contact -- the unambiguous multilayering signal."
    ),
}


# ---------------------------------------------------------------------------
# Array backend resolution (numpy ↔ cupy)
# ---------------------------------------------------------------------------
#
# The plugin is backend-agnostic: helper functions inspect their input array
# via ``get_array_module_from_array`` / ``get_scipy_ndimage`` and dispatch to
# numpy+scipy.ndimage or cupy+cupyx.scipy.ndimage accordingly. The entry point
# (``_process_file``) resolves the user's ``use_gpu`` preference into a
# concrete module and converts the freshly-loaded numpy array from tifffile
# onto that backend — every downstream helper then runs on the chosen device.
#
# I/O (tifffile, matplotlib, CSV writers) is CPU-only, so arrays are converted
# back to numpy with ``asnumpy`` at the save boundaries.


def _resolve_backend(use_gpu: str | bool) -> tuple[Any, Any, str]:
    """Resolve the ``use_gpu`` widget value into ``(xp, xndi, label)``.

    Accepted values:
        - "auto" (default) → GPU if CuPy is installed, else CPU.
        - "on" / "gpu" / "cupy" / True → GPU; falls back to CPU with a
          warning if CuPy is unavailable.
        - "off" / "cpu" / "numpy" / False → CPU.

    Returns:
        ``(xp, xndi, backend_label)`` where ``xp`` is numpy or cupy, ``xndi``
        is the matching ``scipy.ndimage`` or ``cupyx.scipy.ndimage`` module,
        and ``backend_label`` is ``"numpy"`` or ``"cupy"``.
    """
    if isinstance(use_gpu, bool):
        mode = "on" if use_gpu else "off"
    else:
        mode = str(use_gpu).strip().lower() or "auto"

    if mode in ("auto", ""):
        mode = "on" if HAS_CUPY else "off"

    if mode in ("on", "gpu", "cupy", "true", "1", "yes"):
        try:
            xp = get_array_module("gpu")
            # get_scipy_ndimage dispatches on a sample cupy scalar.
            xndi = get_scipy_ndimage(xp.zeros(1, dtype=xp.uint8))
            return xp, xndi, "cupy"
        except ImportError as exc:
            logger.warning("Requested GPU backend but CuPy unavailable (%s); using numpy", exc)

    from scipy import ndimage as _scipy_ndimage

    return np, _scipy_ndimage, "numpy"


@dataclass(frozen=True)
class PlotOptions:
    """Per-plot toggles so each figure can be enabled independently.

    The CSV metrics table is written regardless of these toggles — only the
    per-label PNG figures and raw numpy array exports are gated here.
    """

    surface_normal_heatmap: bool = True
    theta_profile: bool = True
    radial_heatmap: bool = False
    npy_arrays: bool = False

    @property
    def any_enabled(self) -> bool:
        return self.surface_normal_heatmap or self.theta_profile or self.radial_heatmap or self.npy_arrays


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
    metric_definitions = METRIC_DEFINITIONS

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="labels_path",
                label="Labels TIFF (or directory for batch) — leave empty to auto-detect",
                widget_type="file_path",
                default="",
                help=(
                    "Path to a single 3D labeled TIFF or a directory for batch mode. "
                    "Label 0 = background; each spheroid has a unique positive integer. "
                    "Leave empty to auto-discover from the project's segmented/tracked "
                    "output directory."
                ),
            ),
            PluginWidget(
                key="spacing",
                label="Voxel Spacing (z,y,x µm) — leave empty to auto-detect",
                widget_type="text_input",
                default="",
                help=(
                    "Comma-separated voxel spacing in µm: z,y,x. Leave empty to "
                    "auto-detect from processing_parameters.csv (voxel_z_um, "
                    "voxel_xy_um) or OME metadata."
                ),
            ),
            PluginWidget(
                key="theta_bins",
                label="Theta Bins",
                widget_type="number_input",
                default=181,
                min_value=10,
                max_value=1000,
                step=1,
                help="Number of θ bins for spherical thickness map (pole-to-pole)",
            ),
            PluginWidget(
                key="phi_bins",
                label="Phi Bins",
                widget_type="number_input",
                default=360,
                min_value=10,
                max_value=1000,
                step=1,
                help="Number of φ bins for spherical thickness map (azimuthal)",
            ),
            PluginWidget(
                key="labels_min",
                label="Min Label ID",
                widget_type="number_input",
                default=1,
                min_value=0,
                max_value=100000,
                step=1,
                help="Minimum label ID to process (0 is always background)",
            ),
            PluginWidget(
                key="labels_max",
                label="Max Label ID (0 = no limit)",
                widget_type="number_input",
                default=0,
                min_value=0,
                max_value=100000,
                step=1,
                help="Maximum label ID to process (0 = process all)",
            ),
            PluginWidget(
                key="plot_surface_normal_heatmap",
                label="Plot: surface-normal thickness heatmap",
                widget_type="checkbox",
                default=True,
                help="Save per-label equirectangular heatmap of surface-normal thickness (µm)",
            ),
            PluginWidget(
                key="plot_theta_profile",
                label="Plot: θ-profile line plot",
                widget_type="checkbox",
                default=True,
                help="Save per-label pole-to-pole θ-profile line plot",
            ),
            PluginWidget(
                key="plot_radial_heatmap",
                label="Plot: radial (centroid-ray) thickness heatmap",
                widget_type="checkbox",
                default=False,
                help=(
                    "Save per-label heatmap of the deprecated centroid-ray radial "
                    "thickness for comparison. Off by default."
                ),
            ),
            PluginWidget(
                key="save_npy_arrays",
                label="Save raw .npy arrays (R_inner, R_outer, thickness)",
                widget_type="checkbox",
                default=False,
                help="Save raw numpy arrays alongside PNGs for downstream analysis.",
            ),
            PluginWidget(
                key="save_classification_tif",
                label="Save classification TIFF (1=exterior, 2=lumen, 3..n=shell CCs)",
                widget_type="checkbox",
                default=True,
                help=(
                    "Write a per-file classification volume labelling exterior (1), "
                    "all lumen voxels (2), and each disconnected shell CC starting at 3."
                ),
            ),
            PluginWidget(
                key="classify_cells_by_interface",
                label="Classify cells by basal / apical surface contact (requires multi-label input)",
                widget_type="checkbox",
                default=True,
                help=(
                    "When the input is a multi-label Cellpose instance mask, classify "
                    "each cell as touching 'both', 'basal_only', 'apical_only' or "
                    "'neither' of the colony surfaces. Produces "
                    "<stem>_cell_interface_classification.csv and adds per-colony "
                    "multilayering summary columns (frac_both, frac_neither, "
                    "stratification_index, multilayering_index) to the main metrics CSV. "
                    "Also saves <stem>_cell_interface_mask.tif with each cell painted "
                    "by its class: 0=background, 1=basal_only, 2=apical_only, "
                    "3=both, 4=neither."
                ),
            ),
            PluginWidget(
                key="use_gpu",
                label="Array backend",
                widget_type="selectbox",
                default="auto",
                options=["auto", "on", "off"],
                help=(
                    "Which array backend to use for distance transforms, CC labeling, "
                    "binary dilation and bincount. 'auto' uses GPU (cupy + "
                    "cupyx.scipy.ndimage) when available, otherwise CPU (numpy + "
                    "scipy.ndimage). 'on' forces GPU (falls back with a warning if "
                    "CuPy isn't installed). 'off' forces CPU."
                ),
            ),
            PluginWidget(
                key="min_cell_contact_voxels",
                label="Min voxels of contact to count as 'touching' a surface",
                widget_type="number_input",
                default=3,
                min_value=1,
                max_value=1000,
                step=1,
                help=(
                    "A cell must have at least this many voxels in the basal/apical "
                    "contact band to count as touching that surface. Raise to ignore "
                    "single-voxel grazing contacts from segmentation noise."
                ),
            ),
            PluginWidget(
                key="min_colony_volume_um3",
                label="Min colony volume (µm³)",
                widget_type="number_input",
                default=1000,
                min_value=0,
                max_value=10000000,
                step=100,
                help=(
                    "Discard connected-component colonies smaller than this volume. "
                    "Removes tiny fragments that are segmentation noise, not real "
                    "spheroids. Set to 0 to keep all colonies."
                ),
            ),
            PluginWidget(
                key="exclude_edge_colonies",
                label="Exclude colonies touching the XY edge",
                widget_type="checkbox",
                default=False,
                help=(
                    "Discard colonies whose voxels touch the ±Y or ±X face "
                    "of the image volume. These colonies are laterally clipped "
                    "by the field of view so their shell volume, thickness, "
                    "and lumen geometry are unreliable. The top and bottom Z "
                    "planes are ignored because spheroids commonly fill the "
                    "Z-stack."
                ),
            ),
            PluginWidget(
                key="opening_radius",
                label="Morphological Opening Radius",
                widget_type="number_input",
                default=0,
                min_value=0,
                max_value=10,
                step=1,
                help=(
                    "Radius for 3D morphological opening to detach small "
                    "protrusions ('barnacles') from the colony shell. "
                    "0 = no opening. 1-2 is typical."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="fill_holes_2d",
                label="Fill holes per Z-slice",
                widget_type="checkbox",
                default=False,
                help=(
                    "Apply 2D binary_fill_holes on each Z-slice to seal small "
                    "gaps in the shell wall before lumen detection."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="max_gap_area_um2",
                label="Max gap area (µm²)",
                widget_type="number_input",
                default=10.0,
                min_value=0.0,
                max_value=1000.0,
                step=1.0,
                help=(
                    "Maximum 2D hole area (µm²) to fill per Z-slice. "
                    "Holes ≤ this size are treated as inter-cell gaps and "
                    "filled before lumen detection. The central lumen "
                    "(typically >100 µm²) is preserved. 0 disables gap filling. "
                    "Converted to pixels using voxel spacing."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="cap_open_z_for_lumen",
                label="Cap open Z face(s) for lumen (half-spheroid)",
                widget_type="checkbox",
                default=False,
                help=(
                    "For half-spheroid acquisitions where the dome was "
                    "clipped by the volume (top/bottom Z slice is open), "
                    "add a synthetic cap over the colony's XY footprint "
                    "at any Z boundary the colony touches so 3D "
                    "binary_fill_holes can detect the lumen. The cap is "
                    "used ONLY for lumen detection and the "
                    "_classification.tif output — shell volume, thickness, "
                    "and per-cell metrics are unchanged."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="classifier_version",
                label="Classifier version",
                widget_type="selectbox",
                default=CLASSIFIER_VERSION_LATEST,
                options=[CLASSIFIER_VERSION_LATEST],
                help=(
                    "Which classifier_predictions/<version> subfolder to "
                    "read for mitotic_count and apoptotic cell exclusion. "
                    "'(latest)' uses the most recently timestamped run; "
                    "pick a specific version to compare results across "
                    "classifier iterations. Choices are auto-discovered "
                    "from the project's classifier_predictions directory."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="mitotic_classes",
                label="Mitotic class labels",
                widget_type="multiselect",
                default=[],
                options=[],
                help=(
                    "Predicted_class values to count as mitotic (e.g. "
                    "'mitotic', 'prometaphase'). The plugin reads the "
                    "predictions CSV for the selected classifier version "
                    "and computes mitotic_count and mitotic_fraction per "
                    "colony. Choices are auto-discovered from that CSV."
                ),
                advanced=True,
            ),
            PluginWidget(
                key="apoptotic_classes",
                label="Apoptotic class labels (exclude from colony mask)",
                widget_type="multiselect",
                default=[],
                options=[],
                help=(
                    "Predicted_class values to treat as apoptotic. Cells "
                    "assigned to these classes are zeroed out of the cell "
                    "instance mask BEFORE connected-component labelling, "
                    "which prevents apoptotic protrusions ('barnacles') "
                    "from distorting the colony shell. Choices are "
                    "auto-discovered from the latest predictions CSV."
                ),
                advanced=True,
            ),
            # NOTE: channel_filter, time_regex, batch_glob, and cells_csv are
            # auto-detected from the project CSV / output directories.
            PluginWidget(
                key="workers",
                label="Batch Workers",
                widget_type="number_input",
                default=4,
                min_value=0,
                max_value=32,
                step=1,
                help=(
                    "Parallel workers for batch mode: GPU uses thread pool "
                    "(shared CUDA context), CPU uses process pool. 0 = sequential."
                ),
            ),
        ]

    def get_widgets_for_render(
        self,
        project_root: Path | None = None,
    ) -> list[PluginWidget]:
        """Populate classifier-version + mitotic/apoptotic class choices
        from the project's ``classifier_predictions`` directory.

        The version selectbox always shows every available run plus a
        ``(latest)`` sentinel; mitotic/apoptotic options follow whichever
        version the user has saved to the project config so the choices
        reflect the class set actually present in that run.
        """
        widgets = self.get_widgets()
        if project_root is None:
            return widgets

        versions = _list_classifier_versions(project_root)
        version_options = [CLASSIFIER_VERSION_LATEST, *versions]

        # Track the saved version so the class dropdowns stay consistent
        # with what the user most recently chose. Falls back to latest
        # when the param hasn't been set yet.
        saved_version = _read_saved_param(project_root, self.csv_key("classifier_version"))
        effective_version = saved_version if saved_version in versions else None

        classes: list[str] = []
        try:
            pred_csv = _resolve_predictions_csv(project_root, effective_version)
            if pred_csv:
                preds = _load_predictions(pred_csv)
                classes = sorted({c for c in preds.values() if c})
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to auto-discover prediction classes: %s", exc)
            classes = []

        for w in widgets:
            if w.key == "classifier_version":
                w.options = version_options
            elif w.key in ("mitotic_classes", "apoptotic_classes"):
                w.options = classes
        return widgets

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        # Auto-discover labels path from project inputs when the user left it blank.
        if not (params.get("labels_path") or "").strip():
            if _auto_discover_labels_path(input_images, "", fallback_globs=_KNOWN_MASK_GLOBS) is None:
                return (
                    "Labels TIFF path (or directory) is required — could not "
                    "auto-discover from project (looked in segmented/tracked/features "
                    f"for {', '.join(_KNOWN_MASK_GLOBS)})."
                )
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        batch_glob = ""  # auto-detected from known pipeline patterns

        labels_path_str = (params.get("labels_path") or "").strip()
        if labels_path_str:
            labels_path = _resolve_path(labels_path_str, project_root)
        else:
            auto_labels = _auto_discover_labels_path(input_images, batch_glob, fallback_globs=_KNOWN_MASK_GLOBS)
            if auto_labels is None:
                return PluginResult(
                    success=False,
                    error_message=(
                        "Labels path not provided and could not be auto-discovered. "
                        f"Looked for {', '.join(_KNOWN_MASK_GLOBS)} under segmented/tracked/features."
                    ),
                )
            labels_path = auto_labels
            logger.info("Auto-discovered labels path: %s", labels_path)

        spacing_str = (params.get("spacing") or "").strip() or None
        if spacing_str is None:
            auto_spacing = _auto_discover_spacing(project_root)
            if auto_spacing is not None:
                spacing_str = auto_spacing
                logger.info("Auto-detected voxel spacing from CSV: %s", spacing_str)

        theta = int(params.get("theta_bins", 181))
        phi = int(params.get("phi_bins", 360))
        labels_min = int(params.get("labels_min", 1))
        labels_max_val = int(params.get("labels_max", 0))
        labels_max = labels_max_val if labels_max_val > 0 else None
        plot_opts = PlotOptions(
            surface_normal_heatmap=bool(params.get("plot_surface_normal_heatmap", True)),
            theta_profile=bool(params.get("plot_theta_profile", True)),
            radial_heatmap=bool(params.get("plot_radial_heatmap", False)),
            npy_arrays=bool(params.get("save_npy_arrays", False)),
        )
        save_classification_tif = bool(params.get("save_classification_tif", True))
        classify_cells_by_interface = bool(params.get("classify_cells_by_interface", True))
        min_cell_contact_voxels = int(params.get("min_cell_contact_voxels", 3))
        use_gpu_value = str(params.get("use_gpu", "auto")).strip().lower() or "auto"
        min_colony_volume_um3 = float(params.get("min_colony_volume_um3", 1000))
        exclude_edge_colonies = bool(params.get("exclude_edge_colonies", False))
        opening_radius = int(params.get("opening_radius", 0))
        fill_holes_2d = bool(params.get("fill_holes_2d", False))
        max_gap_area_um2 = float(params.get("max_gap_area_um2", 10.0))
        cap_open_z_for_lumen = bool(params.get("cap_open_z_for_lumen", False))
        channel_filter = _auto_discover_cyto_channel(project_root) or ""
        if channel_filter:
            logger.info("Auto-detected cytoplasm channel filter: %s", channel_filter)
        cells_csv = _auto_discover_cells_csv(project_root)
        if cells_csv:
            logger.info("Auto-detected cells CSV: %s", cells_csv)
        time_regex = r"_T(\d+)"
        scene_filter = _auto_discover_selected_scenes(project_root)
        if scene_filter:
            logger.info("Auto-detected selected scenes filter: %s", scene_filter)
        workers = int(params.get("workers", 0))

        # Mitotic fraction + apoptotic exclusion from classifier predictions.
        # Predictions are keyed on (scene_id, timepoint, object_id) so that
        # a repeated object_id (common across scenes/timepoints) maps to the
        # right mask TIFF at per-file processing time.
        mitotic_classes = _parse_class_selection(params.get("mitotic_classes"))
        apoptotic_classes = _parse_class_selection(params.get("apoptotic_classes"))
        classifier_version = str(params.get("classifier_version") or "").strip() or None
        predictions: dict[tuple[str, int | None, int], str] = {}
        predictions_csv = _resolve_predictions_csv(project_root, classifier_version)
        if predictions_csv:
            predictions = _load_predictions(predictions_csv)
            available_classes = sorted(set(predictions.values()))
            logger.info(
                "Using classifier predictions: %s (version=%s, %d rows, classes: %s)",
                predictions_csv,
                classifier_version or CLASSIFIER_VERSION_LATEST,
                len(predictions),
                available_classes,
            )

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
                    plot_opts=plot_opts,
                    save_classification_tif=save_classification_tif,
                    cells_csv=cells_csv,
                    time_regex=time_regex,
                    workers=workers,
                    classify_cells_by_interface=classify_cells_by_interface,
                    min_cell_contact_voxels=min_cell_contact_voxels,
                    use_gpu=use_gpu_value,
                    min_colony_volume_um3=min_colony_volume_um3,
                    exclude_edge_colonies=exclude_edge_colonies,
                    opening_radius=opening_radius,
                    fill_holes_2d=fill_holes_2d,
                    channel_filter=channel_filter,
                    scene_filter=scene_filter,
                    max_gap_area_um2=max_gap_area_um2,
                    predictions=predictions,
                    mitotic_classes=mitotic_classes or None,
                    apoptotic_classes=apoptotic_classes or None,
                    cap_open_z_for_lumen=cap_open_z_for_lumen,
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
                    plot_opts=plot_opts,
                    save_classification_tif=save_classification_tif,
                    prefer_ome_spacing=True,
                    cells_csv=cells_csv,
                    time_regex=time_regex,
                    classify_cells_by_interface=classify_cells_by_interface,
                    min_cell_contact_voxels=min_cell_contact_voxels,
                    use_gpu=use_gpu_value,
                    min_colony_volume_um3=min_colony_volume_um3,
                    exclude_edge_colonies=exclude_edge_colonies,
                    opening_radius=opening_radius,
                    fill_holes_2d=fill_holes_2d,
                    max_gap_area_um2=max_gap_area_um2,
                    predictions=predictions,
                    mitotic_classes=mitotic_classes or None,
                    apoptotic_classes=apoptotic_classes or None,
                    cap_open_z_for_lumen=cap_open_z_for_lumen,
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


def _auto_discover_spacing(project_root: Path) -> str | None:
    """Read voxel_z_um and voxel_xy_um from processing_parameters.csv.

    Returns a ``"z,y,x"`` µm string suitable for ``_parse_spacing`` when both
    values are present and parseable. Returns ``None`` otherwise so the
    caller can fall back to OME metadata or the built-in default.
    """
    csv_path = project_root / "configs" / "processing_parameters.csv"
    if not csv_path.is_file():
        return None

    voxel_z: str | None = None
    voxel_xy: str | None = None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("Parameter") or "").strip()
                value = (row.get("Value") or "").strip()
                if not value:
                    continue
                if name == "voxel_z_um":
                    voxel_z = value
                elif name in ("voxel_xy_um", "pixel_size_xy"):
                    # pixel_size_xy is documented as an alias for voxel_xy_um
                    if voxel_xy is None:
                        voxel_xy = value
    except Exception as exc:
        logger.warning("Failed to read voxel spacing from %s: %s", csv_path, exc)
        return None

    if voxel_z is None or voxel_xy is None:
        return None

    try:
        z = float(voxel_z)
        xy = float(voxel_xy)
    except ValueError:
        return None

    if z <= 0 or xy <= 0:
        return None

    return f"{z},{xy},{xy}"


def _auto_discover_cyto_channel(project_root: Path) -> str | None:
    """Read ``cyto_channel_index`` from processing_parameters.csv.

    Returns a channel substring like ``"_C0_"`` for filename filtering,
    or ``None`` if the parameter is absent.
    """
    csv_path = project_root / "configs" / "processing_parameters.csv"
    if not csv_path.is_file():
        return None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("Parameter") or "").strip()
                value = (row.get("Value") or "").strip()
                if name == "cyto_channel_index" and value:
                    idx = int(value)
                    return f"_C{idx}_"
    except Exception as exc:
        logger.warning("Failed to read cyto_channel_index from %s: %s", csv_path, exc)
    return None


def _auto_discover_cells_csv(project_root: Path) -> str | None:
    """Find the features CSV in the project output directory."""
    features_dir = project_root / "features"
    if not features_dir.is_dir():
        return None
    csvs = sorted(features_dir.glob("*_features.csv"))
    if csvs:
        return str(csvs[0])
    return None


def _list_classifier_versions(project_root: Path) -> list[str]:
    """Return the classifier_predictions subfolder names holding a
    predictions CSV, newest-first.

    Projects typically accumulate several model runs
    (``random_forest_classifier_20260413_130516``,
    ``random_forest_classifier_20260414_091203``, …).  Sorting
    descending by name puts the latest timestamp at the top, which
    makes the default "latest" selection do the right thing.
    """
    pred_dir = project_root / "classifier_predictions"
    if not pred_dir.is_dir():
        return []
    versions: list[str] = []
    for sub in sorted(pred_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if sub.is_dir() and (sub / "predictions.csv").is_file():
            versions.append(sub.name)
    return versions


# Sentinel shown in the selectbox meaning "pick whichever classifier
# ran most recently".  Kept as a string so the CSV round-trip stays
# identical to a real version name and doesn't need special escaping.
CLASSIFIER_VERSION_LATEST = "(latest)"


def _resolve_predictions_csv(project_root: Path, version: str | None) -> str | None:
    """Return the path to the predictions CSV for a specific classifier
    version, falling back to the latest run when ``version`` is blank,
    ``None``, or the ``(latest)`` sentinel.

    Returning ``None`` signals "no predictions available" — the caller
    treats that as the user simply not having run a classifier yet.
    """
    pred_dir = project_root / "classifier_predictions"
    if not pred_dir.is_dir():
        return None
    raw = (version or "").strip()
    if raw and raw != CLASSIFIER_VERSION_LATEST:
        csv_path = pred_dir / raw / "predictions.csv"
        return str(csv_path) if csv_path.is_file() else None
    # Fall through to "latest" semantics.
    for name in _list_classifier_versions(project_root):
        csv_path = pred_dir / name / "predictions.csv"
        if csv_path.is_file():
            return str(csv_path)
    return None


def _auto_discover_predictions_csv(project_root: Path) -> str | None:
    """Back-compat wrapper: return the latest predictions CSV path.

    Kept so external callers (and tests) that only care about "the most
    recent classifier" don't need to know about the new version
    selector.
    """
    return _resolve_predictions_csv(project_root, None)


def _read_saved_param(project_root: Path, key: str) -> str | None:
    """Look up a single value from the project's processing CSV.

    Used by :meth:`SpheroidThicknessPlugin.get_widgets_for_render` to
    discover the classifier version the user previously selected so
    the mitotic/apoptotic class choices track that version instead of
    the latest run.  Returns ``None`` when the CSV is missing or the
    parameter isn't set.
    """
    csv_path = project_root / "configs" / "processing_parameters.csv"
    if not csv_path.is_file():
        return None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("Parameter") or "").strip() == key:
                    value = (row.get("Value") or "").strip()
                    return value or None
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to read %s from %s: %s", key, csv_path, exc)
    return None


def _parse_class_selection(raw: Any) -> set[str]:
    """Normalise a class-selection widget value into a set of class names.

    Widget values may arrive as a list (Streamlit multiselect in-session),
    a comma-separated string (reloaded from processing_parameters.csv),
    or ``None``/empty. Returns an empty set for anything that yields no
    class names.
    """
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {str(v).strip() for v in raw if str(v).strip()}
    return {c.strip() for c in str(raw).split(",") if c.strip()}


def _normalize_scene_id(raw: Any) -> str:
    """Canonicalise a scene identifier to a digit string (e.g. ``"0"``).

    Accepts integer-like values, ``"S0"``-style strings, bare digits, or
    full scene folder names like ``"exp_12.3_S01"`` written to the
    predictions CSV. Returns ``""`` for anything empty or unparseable.

    Precedence (most specific → most generic):
      1. Bare numeric (``"0"``, ``"01"``, ``3`` → ``"0"``, ``"1"``, ``"3"``).
      2. Leading ``S``/``s`` prefix on an otherwise numeric string
         (``"S0"``, ``"s12"`` → ``"0"``, ``"12"``).
      3. Explicit ``_S<digits>`` marker embedded in a folder name
         (``"exp_Nikon_25.23_S01"`` → ``"1"``).
      4. Fallback: concatenate every digit in the string (legacy behaviour
         for identifiers like ``"Scene00"`` → ``"00"``).

    Step 3 is critical: without it a scene folder name with numeric tokens
    (e.g. magnification ``25.23``) would collapse the entire name into a
    giant digit string that can't match the ``_S<i>_`` marker parsed from
    mask filenames.
    """
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    # 1. Bare numeric value.
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        pass
    # 2. "S<digits>" / "s<digits>" (no other characters).
    if s[0] in ("S", "s"):
        try:
            return str(int(float(s[1:])))
        except (ValueError, TypeError):
            pass
    # 3. Explicit "_S<digits>" marker inside a longer folder name.
    match = re.search(r"_S(\d+)(?=[_.]|$)", s)
    if match:
        try:
            return str(int(match.group(1)))
        except (ValueError, TypeError):
            pass
    # 4. Legacy fallback: keep digits only.
    return "".join(ch for ch in s if ch.isdigit())


def _normalize_timepoint(raw: Any) -> int | None:
    """Parse a timepoint value into an ``int`` or ``None`` when missing."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None


def _parse_scene_and_timepoint(path: str) -> tuple[str, int | None]:
    """Extract ``(scene_id, timepoint)`` from a mask TIFF filename.

    Recognises the BFS2 naming convention ``..._S<i>_T<j>_...`` — scenes
    default to ``""`` and timepoints to ``None`` when their regex does
    not match, which the caller treats as wildcards during prediction
    lookup.
    """
    basename = os.path.basename(path)
    scene_match = re.search(r"_S(\d+)(?=[_.]|$)", basename)
    time_match = re.search(r"_T(\d+)(?=[_.]|$)", basename)
    # Route through _normalize_scene_id so a filename "_S01_" matches a
    # predictions row whose scene_id was written as the full scene folder
    # name (e.g. "exp_S01"); both collapse to the same digit string.
    scene_id = _normalize_scene_id(scene_match.group(1)) if scene_match else ""
    timepoint = int(time_match.group(1)) if time_match else None
    return scene_id, timepoint


def _load_predictions(path: str | None) -> dict[tuple[str, int | None, int], str]:
    """Load per-cell class predictions keyed on ``(scene_id, timepoint, object_id)``.

    The classifier writes one row per cell per timepoint per scene, so
    ``object_id`` is **not** unique across a multi-scene project. Keying
    on all three dimensions lets us match each row back to the mask
    TIFF it came from.  Missing ``scene_id``/``timepoint`` columns (or
    blank cell values) are stored as ``""``/``None`` and matched as
    wildcards in :func:`_filter_predictions_for_file`.
    """
    if path is None:
        return {}
    if not os.path.exists(path):
        return {}
    preds: dict[tuple[str, int | None, int], str] = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    oid = int(float(r.get("object_id", "")))
                except (ValueError, TypeError):
                    continue
                cls = (r.get("predicted_class") or "").strip()
                if not cls:
                    continue
                scene = _normalize_scene_id(r.get("scene_id"))
                timepoint = _normalize_timepoint(r.get("timepoint"))
                preds[(scene, timepoint, oid)] = cls
    except Exception as exc:
        logger.warning("Failed to load predictions CSV %s: %s", path, exc)
    return preds


def _filter_predictions_for_file(
    predictions: dict[tuple[str, int | None, int], str],
    scene_id: str,
    timepoint: int | None,
) -> dict[int, str]:
    """Return the ``object_id → class`` subset matching this file.

    Matching is forgiving on each dimension independently: if either the
    prediction row or the filename lacks a scene/timepoint, that
    dimension is treated as a wildcard.  This keeps backward
    compatibility with older predictions CSVs that only have
    ``object_id`` and ``predicted_class`` columns.
    """
    if not predictions:
        return {}
    out: dict[int, str] = {}
    for (s, t, oid), cls in predictions.items():
        if s and scene_id and s != scene_id:
            continue
        if t is not None and timepoint is not None and t != timepoint:
            continue
        out[oid] = cls
    return out


def _auto_discover_selected_scenes(project_root: Path) -> list[str] | None:
    """Read selected scene indices from the file_list CSV.

    Returns a list of scene substrings like ``["_S0_", "_S3_"]`` for
    filename filtering, or ``None`` if all scenes are selected or the
    CSV is unavailable.
    """
    csv_path = project_root / "configs" / "processing_parameters.csv"
    if not csv_path.is_file():
        return None
    file_list_csv: str | None = None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("Parameter") or "").strip()
                value = (row.get("Value") or "").strip()
                if name == "file_list_csv" and value:
                    file_list_csv = value
                    break
    except Exception:
        return None
    if not file_list_csv or not Path(file_list_csv).is_file():
        return None
    try:
        import pandas as pd

        df = pd.read_csv(file_list_csv)
        if "selected" not in df.columns or "scene_index" not in df.columns:
            return None
        selected = df[df["selected"].astype(str).str.lower().isin(("true", "1", "yes"))]
        if len(selected) == len(df):
            return None  # all selected → no filtering
        if len(selected) == 0:
            return []  # none selected → filter matches nothing
        scene_indices = sorted(selected["scene_index"].dropna().astype(int).unique())
        return [f"_S{idx}_" for idx in scene_indices]
    except Exception as exc:
        logger.warning("Failed to read selected scenes from %s: %s", file_list_csv, exc)
        return None


def _auto_discover_labels_path(
    input_images: dict[str, Path],
    batch_glob: str,
    fallback_globs: tuple[str, ...] = (),
) -> Path | None:
    """Find a labels directory or single file for spheroid thickness analysis.

    Searches known pipeline output directories (``segmented``, ``tracked``,
    ``features``) for files matching ``batch_glob``.  When *fallback_globs*
    are provided, each pattern is tried in order after *batch_glob* so the
    plugin works regardless of which pipeline stage produced the files.

    If matches are found in a single directory it returns that directory
    (batch mode).  If a directory exists but contains no matching files the
    directory is still returned so the caller can produce a clear error.
    """
    globs_to_try: list[str] = []
    if batch_glob:
        globs_to_try.append(batch_glob)
    for g in fallback_globs:
        if g not in globs_to_try:
            globs_to_try.append(g)

    candidate_keys = ("segmented", "tracked", "features")
    for key in candidate_keys:
        directory = input_images.get(key)
        if directory is None or not directory.is_dir():
            continue
        for glob_pat in globs_to_try:
            try:
                matches = list(directory.rglob(glob_pat))
            except OSError:
                matches = []
            if matches:
                # If all matches live in one subdirectory, return that directory
                # so batch mode operates on the smallest useful scope.
                parents = {m.parent for m in matches}
                if len(parents) == 1:
                    return next(iter(parents))
                return directory

    # Fall back to the first existing candidate directory even if empty so the
    # downstream code can produce a precise error message.
    for key in candidate_keys:
        directory = input_images.get(key)
        if directory is not None and directory.is_dir():
            return directory

    return None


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
    if arr.dtype == bool:
        arr = arr.astype(np.uint8, copy=False)
    elif not np.issubdtype(arr.dtype, np.integer):
        warnings.warn(f"Labels are not integer dtype (got {arr.dtype}). Casting to uint16.", stacklevel=2)
        arr = arr.astype(np.uint16, copy=False)
    return arr


def _is_binary_mask(arr: np.ndarray) -> bool:
    """Return True if ``arr`` has at most one non-zero value (i.e. binary).

    A Cellpose/thresholded cell mask typically has exactly one non-zero value
    (``1`` or ``255``), while a properly-labeled volume has many distinct
    positive integers. Uses ``xp.unique`` with an early-exit to avoid scanning
    entire large volumes when it's clearly already labeled. Works on both
    numpy and cupy inputs.
    """
    xp = get_array_module_from_array(arr)
    # Fast path: peek at a flat slice first to catch already-labeled volumes.
    sample = arr.reshape(-1)[:: max(1, int(arr.size // 10000)) or 1]
    sample_unique = xp.unique(sample)
    if int(sample_unique.size) > 2:
        return False

    # Confirm on the full array (cheap when the sample already looks binary).
    unique = xp.unique(arr)
    # Drop background (0) for the count.
    nonzero = unique[unique != 0]
    return int(nonzero.size) <= 1


def _cc_label_dtype(n: int, xp: Any = np) -> Any:
    """Return the smallest unsigned int dtype that fits *n* labels."""
    if n <= 255:
        return xp.uint8
    if n <= 65535:
        return xp.uint16
    return xp.uint32


def _connected_component_labels(
    mask: np.ndarray,
    *,
    connectivity: int = 1,
) -> tuple[np.ndarray, int]:
    """Run 3D connected-components labeling on a binary mask.

    Args:
        mask: Binary (or near-binary) 3D volume.
        connectivity: ``1`` for 6-connectivity (face neighbours), ``3`` for
            26-connectivity (face + edge + corner). Default 6-connectivity is
            the conservative choice and matches ``scipy.ndimage.label`` defaults.

    Returns:
        (labels, n_components) — labels is a uint8/uint16/uint32 volume
        with background 0, using the smallest dtype that fits.
    """
    xp = get_array_module_from_array(mask)
    xndi = get_scipy_ndimage(mask)
    binary = mask != 0
    if connectivity == 3:
        structure = xp.ones((3, 3, 3), dtype=bool)
    else:
        structure = xndi.generate_binary_structure(3, 1)  # 6-connectivity
    labels, n = xndi.label(binary, structure=structure)
    return labels.astype(_cc_label_dtype(int(n), xp), copy=False), int(n)


def _write_labels_tif(
    path: Path,
    volume: np.ndarray,
    spacing: tuple[float, float, float] | None = None,
) -> None:
    """Write a labelled/mask volume as OME-TIFF with voxel spacing.

    Napari reads PhysicalSizeZ / PhysicalSizeY / PhysicalSizeX from
    OME-TIFF and scales the layer accordingly, so plugin output masks
    drop onto raw/segmented layers at the correct scale. When spacing
    is unknown we still write valid OME metadata (axes only) so napari
    is happy, but the layer gets a unit-isotropic scale.
    """
    import tifffile as tiff

    arr = asnumpy(volume)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {"axes": "ZYX"}
    if spacing is not None:
        z_um, y_um, x_um = (float(s) for s in spacing)
        if x_um > 0 and y_um > 0:
            metadata["PhysicalSizeX"] = x_um
            metadata["PhysicalSizeXUnit"] = "µm"
            metadata["PhysicalSizeY"] = y_um
            metadata["PhysicalSizeYUnit"] = "µm"
        if z_um > 0:
            metadata["PhysicalSizeZ"] = z_um
            metadata["PhysicalSizeZUnit"] = "µm"
    tiff.imwrite(str(path), arr, ome=True, metadata=metadata, compression="zlib")


def _build_classification_volume(
    labels: np.ndarray,
    max_gap_area: int = 100,
    lumen_reference_union: np.ndarray | None = None,
    cap_open_z_for_lumen: bool = False,
) -> np.ndarray:
    """Build a per-file classification label volume.

    Label scheme:
        0 — unused (reserved background)
        1 — exterior: voxels outside every colony
        2 — lumen:    interior cavities of every colony, merged to a single label
        3..n — one unique label per colony shell (each input CC) starting at 3

    Multiple lumen connected components are all labelled 2 (so a multi-cavity
    colony still shows as "lumen"), while each disconnected spheroid shell
    keeps its own identity. This is a visualisation/debugging artefact —
    nothing downstream in this plugin depends on its values.

    Lumen detection always runs on CPU (cupyx lacks ``binary_fill_holes``).
    Inter-cell gaps are filled before lumen detection via
    ``_fill_small_holes_per_slice`` so that gap channels don't prevent
    the 3D fill from detecting the central cavity.

    ``lumen_reference_union`` (pre-exclusion binary union) is OR'd into the
    colony crop before lumen detection when apoptotic cells were excluded
    from ``labels``, so the lumen is found against a watertight shell.
    ``cap_open_z_for_lumen`` adds a virtual lid on clipped Z faces for
    half-spheroid acquisitions — used only for this detection, never
    painted into the output shell.
    """
    xp = get_array_module_from_array(labels)
    out = xp.full(labels.shape, 1, dtype=xp.uint8)  # exterior everywhere by default

    shell_ids = sorted(int(v) for v in asnumpy(xp.unique(labels)) if int(v) != 0)
    for idx, lid in enumerate(shell_ids):
        colony_full = labels == lid
        # Crop to bounding box with padding so binary_fill_holes isn't
        # defeated by the colony touching the array border.
        slz, sly, slx = _label_bbox(colony_full, pad=2)
        crop_shape = (slz.stop - slz.start, sly.stop - sly.start, slx.stop - slx.start)
        logger.info(
            "_build_classification_volume: colony %d crop=%s (%d voxels)",
            lid,
            crop_shape,
            int(crop_shape[0]) * int(crop_shape[1]) * int(crop_shape[2]),
        )
        colony_crop = _fill_small_holes_per_slice(colony_full[slz, sly, slx], max_hole_area=max_gap_area)
        # Use pre-exclusion union (if provided) so apoptotic-cell-shaped
        # holes don't leak lumen_fill to the exterior.
        if lumen_reference_union is not None:
            lumen_src = lumen_reference_union[slz, sly, slx] | colony_crop
            lumen_src = _fill_small_holes_per_slice(lumen_src, max_hole_area=max_gap_area)
        else:
            lumen_src = colony_crop
        if cap_open_z_for_lumen:
            lumen_src = _cap_open_z_faces(lumen_src)
        lumen_crop = _find_lumen(lumen_src, min_lumen_voxels=max_gap_area)
        # Subtract the real shell so the cap / pre-exclusion voxels don't
        # get painted as lumen — only genuine interior cavity voxels do.
        lumen_crop = lumen_crop & ~colony_crop
        n_colony = int(colony_crop.sum())
        n_lumen = int(lumen_crop.sum())
        logger.info(
            "Classification colony %d: %d shell voxels, %d lumen voxels",
            lid,
            n_colony,
            n_lumen,
        )
        out[colony_full] = 3 + idx  # shell CCs: 3, 4, 5, ...
        # Place cropped lumen back into the full volume.
        out_crop = out[slz, sly, slx]
        out_crop[lumen_crop] = 2
        out[slz, sly, slx] = out_crop

        # Drop per-colony device arrays before the next iteration so
        # the cupy default pool can reclaim them; otherwise each
        # ~150M-voxel bool crop stays allocated across all N colonies.
        try:
            del colony_full, colony_crop, lumen_crop, lumen_src, out_crop
        except Exception:
            pass

    return out


def _save_classification_volume(
    labels: np.ndarray,
    outdir: str,
    base: str,
    max_gap_area: int = 100,
    spacing: tuple[float, float, float] | None = None,
    lumen_reference_union: np.ndarray | None = None,
    cap_open_z_for_lumen: bool = False,
) -> Path:
    """Write the classification volume as an OME-TIFF with voxel spacing.

    Returns the output path.
    """
    # Classification export is debug/visualisation output, not the hot
    # quantitative path. Always run it on CPU so a second large GPU crop
    # does not overlap the main metrics pass and spike device memory.
    labels = asnumpy(labels)
    if lumen_reference_union is not None:
        lumen_reference_union = asnumpy(lumen_reference_union)
    volume = _build_classification_volume(
        labels,
        max_gap_area=max_gap_area,
        lumen_reference_union=lumen_reference_union,
        cap_open_z_for_lumen=cap_open_z_for_lumen,
    )
    out_path = Path(outdir) / f"{base}_classification.tif"
    _write_labels_tif(out_path, volume, spacing=spacing)
    logger.info("Saved classification TIFF to %s", out_path)
    return out_path


_INTERFACE_CLASS_TO_LABEL = {
    "basal_only": 1,
    "apical_only": 2,
    "both": 3,
    "neither": 4,
}


def _save_cell_interface_mask(
    cell_mask: np.ndarray,
    cell_rows: list[dict[str, Any]],
    outdir: str,
    base: str,
    spacing: tuple[float, float, float] | None = None,
) -> Path:
    """Write a TIFF where each cell is painted by its interface class.

    Label scheme:
        0 — background
        1 — basal_only (touches exterior surface only)
        2 — apical_only (touches lumen surface only)
        3 — both (touches both surfaces)
        4 — neither (fully interior, no surface contact)
    """
    cell_np = asnumpy(cell_mask)
    max_id = int(cell_np.max())
    # Build a lookup table: cell_id → class label.
    lut = np.zeros(max_id + 1, dtype=np.uint8)
    for row in cell_rows:
        cid = int(row["cell_id"])
        cls = row.get("interface_class", "neither")
        if cid <= max_id:
            lut[cid] = _INTERFACE_CLASS_TO_LABEL.get(cls, 4)

    out = lut[cell_np]
    out_path = Path(outdir) / f"{base}_cell_interface_mask.tif"
    _write_labels_tif(out_path, out, spacing=spacing)
    logger.info("Saved cell interface mask (1=basal,2=apical,3=both,4=neither) to %s", out_path)
    return out_path


def _ensure_labeled_volume(
    arr: np.ndarray,
    *,
    source_path: str,
    outdir: str,
    connectivity: int = 1,
    save_labels_tif: bool = True,
    spacing: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Return a connected-component-labeled volume, running CC if needed.

    If ``arr`` is already a multi-label volume it is returned unchanged.
    If it looks binary, 3D connected-components labeling is applied so each
    connected region (colony/spheroid) gets a unique positive integer, and
    the labeled stack is saved alongside the plugin output as
    ``<stem>_cc_labels.tif`` for debugging/inspection.
    """
    if not _is_binary_mask(arr):
        return arr

    labels, n = _connected_component_labels(arr, connectivity=connectivity)
    logger.info(
        "Binary mask detected in %s — ran connected-components labeling (connectivity=%d, %d components)",
        source_path,
        6 if connectivity == 1 else 26,
        n,
    )

    if save_labels_tif and n > 0:
        try:
            stem = Path(source_path).stem
            out_path = Path(outdir) / f"{stem}_cc_labels.tif"
            _write_labels_tif(out_path, labels, spacing=spacing)
            logger.info("Saved connected-component labels to %s", out_path)
        except Exception as exc:
            logger.warning("Failed to save cc labels tif: %s", exc)

    return labels


def _clean_colony_mask(
    binary: np.ndarray,
    *,
    min_size: int = 0,
    opening_radius: int = 0,
    fill_holes_2d: bool = False,
    max_hole_area: int = 100,
) -> np.ndarray:
    """Morphologically clean a binary colony mask before CC labelling.

    Steps applied in order:

    1. **Morphological opening** (``opening_radius > 0``): erode then dilate
       with a ball structuring element to detach small protrusions
       ("barnacles") connected to the main shell by only a few voxels.
    2. **Remove small objects** (``min_size > 0``): discard connected
       components with fewer than ``min_size`` voxels (debris, apoptotic
       cells, detached fragments).
    3. **Fill small holes slice-wise** (``fill_holes_2d``): seal small
       inter-cell gaps in each Z-slice without filling the lumen.  Uses
       ``_fill_small_holes_per_slice`` with the same area threshold as the
       downstream gap filler so that only holes ≤ ``max_hole_area`` pixels
       are filled.  The lumen cross-section (typically much larger) is
       preserved.

    Operations run on GPU (cupyx.scipy.ndimage) when the input is a cupy
    array, otherwise on CPU (scipy.ndimage).
    """
    xp = get_array_module_from_array(binary)
    xndi = get_scipy_ndimage(binary)
    result = binary.astype(bool, copy=True)

    # 1. Morphological opening — detach barnacles.
    if opening_radius > 0:
        selem = xndi.generate_binary_structure(3, 1)
        for _ in range(opening_radius - 1):
            selem = xndi.binary_dilation(selem)
        result = xndi.binary_opening(result, structure=selem)

    # 2. Remove small connected components (vectorized via bincount).
    if min_size > 0:
        labels_cc, n_cc = xndi.label(result)
        if n_cc > 0:
            sizes = xp.bincount(labels_cc.ravel(), minlength=int(n_cc) + 1)
            keep = sizes >= min_size
            keep[0] = False  # background always removed
            result = keep[labels_cc]

    # 3. Fill small inter-cell gaps per Z-slice while preserving the lumen.
    #    Previous implementation used binary_fill_holes which filled ALL
    #    holes including the lumen, making downstream lumen detection
    #    impossible.  _fill_small_holes_per_slice fills only holes whose
    #    2D area is ≤ max_hole_area pixels (inter-cell gaps are typically
    #    1-20 px²; lumen cross-sections are much larger).
    if fill_holes_2d:
        result = _fill_small_holes_per_slice(result, max_hole_area=max_hole_area)

    return asnumpy(result)


def _split_cells_and_colonies(
    arr: np.ndarray,
    *,
    source_path: str,
    outdir: str,
    connectivity: int = 1,
    save_labels_tif: bool = True,
    min_colony_voxels: int = 0,
    opening_radius: int = 0,
    fill_holes_2d: bool = False,
    max_hole_area: int = 100,
    excluded_cell_ids: set[int] | None = None,
    spacing: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return ``(colony_labels, cell_mask, lumen_reference_union)``.

    * If ``arr`` looks binary, it is treated as a colony silhouette and
      connected-components labelling produces ``colony_labels``; there is no
      per-cell information so ``cell_mask`` is ``None`` and
      ``lumen_reference_union`` is ``None``.
    * If ``arr`` is already multi-label (e.g. the Cellpose instance mask
      where every cell has a unique positive integer), ``cell_mask`` is the
      raw array and ``colony_labels`` is derived from the connected
      components of ``arr > 0`` — i.e. each disconnected colony / spheroid
      becomes one colony label, while the individual cell identities are
      preserved for the per-cell interface-contact classification.

    ``lumen_reference_union`` is the PRE-exclusion binary union of every
    cell (apoptotic or not). When apoptotic exclusion is active, the
    post-exclusion shell has cell-sized holes where apoptotic cells were
    that 3D ``binary_fill_holes`` leaks through, so lumen detection sees
    the lumen as connected to the exterior and returns zero voxels.
    Returning the pre-exclusion union lets the caller detect the lumen
    against a watertight shell while still using the post-exclusion
    ``colony_labels`` for everything else (outer boundary, thickness, per-
    cell metrics). Only returned when exclusion actually removed voxels;
    otherwise ``None``.

    The binary branch still writes ``<stem>_cc_labels.tif`` via
    ``_ensure_labeled_volume``. The multi-label branch writes the derived
    colony labels to the same filename so downstream tooling can always
    find the colony-level CC volume.
    """
    needs_cleanup = min_colony_voxels > 0 or opening_radius > 0 or fill_holes_2d

    if _is_binary_mask(arr):
        if needs_cleanup:
            arr = _clean_colony_mask(
                arr,
                min_size=min_colony_voxels,
                opening_radius=opening_radius,
                fill_holes_2d=fill_holes_2d,
                max_hole_area=max_hole_area,
            )
        colony_labels = _ensure_labeled_volume(
            arr,
            source_path=source_path,
            outdir=outdir,
            connectivity=connectivity,
            save_labels_tif=save_labels_tif,
            spacing=spacing,
        )
        return colony_labels, None, None

    # Multi-label: preserve cell identities, derive colony CCs from the union.
    xp = get_array_module_from_array(arr)
    # Use the smallest dtype that fits all cell IDs.
    max_id = int(asnumpy(arr.max()))
    cell_dtype = xp.uint8 if max_id <= 255 else (xp.uint16 if max_id <= 65535 else xp.uint32)
    cell_mask = arr.astype(cell_dtype, copy=False)

    # Snapshot the PRE-exclusion binary union. If the caller asks us to drop
    # apoptotic cells, the post-exclusion shell has cell-sized holes that
    # 3D binary_fill_holes leaks through during lumen detection. Keeping
    # the un-punctured union lets the caller detect the lumen against a
    # watertight shell while still using the exclusion-aware cell_mask /
    # colony_labels for every other metric.
    lumen_reference_union: np.ndarray | None = None

    # Drop apoptotic cells BEFORE computing the binary union so they
    # can't contribute "barnacle" voxels to the colony shell. Copy
    # once so we don't mutate the caller's array.
    if excluded_cell_ids:
        ids_in_range = [int(cid) for cid in excluded_cell_ids if 0 < int(cid) <= max_id]
        if ids_in_range:
            lumen_reference_union = (cell_mask > 0).copy()
            cell_mask = cell_mask.copy()
            excl_mask = xp.isin(cell_mask, xp.asarray(ids_in_range, dtype=cell_mask.dtype))
            n_excluded_vox = int(asnumpy(excl_mask.sum()))
            cell_mask[excl_mask] = 0
            logger.info(
                "Excluded %d cell IDs (%d voxels) from colony mask before CC labelling",
                len(ids_in_range),
                n_excluded_vox,
            )

    binary_union = cell_mask > 0
    if needs_cleanup:
        binary_union = xp.asarray(
            _clean_colony_mask(
                binary_union,
                min_size=min_colony_voxels,
                opening_radius=opening_radius,
                fill_holes_2d=fill_holes_2d,
                max_hole_area=max_hole_area,
            )
        )
        # Zero out cell IDs for voxels removed by cleanup.
        cell_mask[~binary_union] = 0
    colony_labels, n = _connected_component_labels(binary_union, connectivity=connectivity)
    n_cells = int(xp.unique(cell_mask).size - 1)
    logger.info(
        "Multi-label input %s (%d unique cell IDs) → %d colony CC(s) from binary union",
        source_path,
        n_cells,
        n,
    )

    if save_labels_tif and n > 0:
        try:
            stem = Path(source_path).stem
            out_path = Path(outdir) / f"{stem}_cc_labels.tif"
            _write_labels_tif(out_path, colony_labels, spacing=spacing)
            logger.info("Saved colony CC labels (derived from cell mask) to %s", out_path)
        except Exception as exc:
            logger.warning("Failed to save cc labels tif: %s", exc)

    return colony_labels, cell_mask, lumen_reference_union


# ---------------------------------------------------------------------------
# Per-cell basal / apical interface classification (multilayering metric)
# ---------------------------------------------------------------------------


_INTERFACE_CLASSES = ("both", "basal_only", "apical_only", "neither")


def _classify_cells_by_interface_contact(
    cell_mask: np.ndarray,
    colony_mask: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    dilation_iters: int = 1,
    min_contact_voxels: int = 1,
) -> list[dict[str, Any]]:
    """For each unique cell ID in ``cell_mask``, classify whether it touches
    the colony's basal (exterior) and/or apical (lumen) surfaces.

    Used as the per-cell multilayering metric: cells that touch both
    surfaces are simple-columnar; cells that have pulled off one surface
    are partially stratified; cells touching neither surface are fully
    interior (the unambiguous multilayering signal).

    Args:
        cell_mask: 3D volume of Cellpose-style instance labels restricted
            to a single colony (voxels not belonging to the colony should
            be zero). Background voxels are ``0``.
        colony_mask: 3D boolean volume marking shell voxels for the same
            colony (same shape as ``cell_mask``).
        spacing: ``(z, y, x)`` voxel size in µm, used for volume conversion.
        dilation_iters: how many voxels of dilation to use when building the
            basal/apical "contact bands". ``1`` = strictly-adjacent voxels.
        min_contact_voxels: a cell must have at least this many voxels in
            a contact band to be counted as "touching" that surface. Raise
            to ignore single-voxel grazing contacts from segmentation noise.

    Returns:
        One dict per cell with keys ``cell_id``, ``interface_class``,
        ``touches_basal``, ``touches_apical``, ``n_basal_contact_voxels``,
        ``n_apical_contact_voxels``, ``cell_volume_um3``.
    """
    if not bool(colony_mask.any()):
        return []
    if not bool((cell_mask > 0).any()):
        return []

    xp = get_array_module_from_array(cell_mask)
    xndi = get_scipy_ndimage(cell_mask)

    lumen = _find_lumen(colony_mask)
    solid = colony_mask | lumen
    outer = ~solid

    selem = xndi.generate_binary_structure(3, 1)  # 6-connectivity
    # Shell voxels within ``dilation_iters`` of each interface. A cell
    # touching the basal interface must have at least one voxel in
    # ``basal_band`` (same for apical).
    basal_band = colony_mask & xndi.binary_dilation(outer, structure=selem, iterations=dilation_iters)
    apical_band = colony_mask & xndi.binary_dilation(lumen, structure=selem, iterations=dilation_iters)

    max_id = int(cell_mask.max())
    if max_id < 1:
        return []

    # Vectorised per-cell voxel counts via xp.bincount (cupy also has it).
    cell_voxel_counts_dev = xp.bincount(cell_mask.ravel(), minlength=max_id + 1)

    basal_ids = cell_mask[basal_band]
    apical_ids = cell_mask[apical_band]
    basal_counts_dev = (
        xp.bincount(basal_ids.ravel(), minlength=max_id + 1)
        if int(basal_ids.size) > 0
        else xp.zeros(max_id + 1, dtype=xp.int64)
    )
    apical_counts_dev = (
        xp.bincount(apical_ids.ravel(), minlength=max_id + 1)
        if int(apical_ids.size) > 0
        else xp.zeros(max_id + 1, dtype=xp.int64)
    )

    # Pull the tiny per-cell count arrays (length = max_id + 1) back to
    # host before the Python loop that builds the per-cell rows. Cost is
    # O(max_id) bytes, well under any reasonable copy threshold.
    cell_voxel_counts = asnumpy(cell_voxel_counts_dev)
    basal_counts = asnumpy(basal_counts_dev)
    apical_counts = asnumpy(apical_counts_dev)

    vox_um3 = float(spacing[0] * spacing[1] * spacing[2])

    rows: list[dict[str, Any]] = []
    for cid in range(1, max_id + 1):
        n_voxels = int(cell_voxel_counts[cid])
        if n_voxels == 0:
            continue
        n_basal = int(basal_counts[cid])
        n_apical = int(apical_counts[cid])
        touches_basal = n_basal >= min_contact_voxels
        touches_apical = n_apical >= min_contact_voxels
        if touches_basal and touches_apical:
            cls = "both"
        elif touches_basal:
            cls = "basal_only"
        elif touches_apical:
            cls = "apical_only"
        else:
            cls = "neither"
        rows.append(
            {
                "cell_id": cid,
                "interface_class": cls,
                "touches_basal": touches_basal,
                "touches_apical": touches_apical,
                "n_basal_contact_voxels": n_basal,
                "n_apical_contact_voxels": n_apical,
                "cell_volume_um3": float(n_voxels) * vox_um3,
            }
        )
    return rows


def _summarize_multilayering(cell_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-cell classifications into per-colony summary metrics.

    Returned fields:
        n_cells              — count of classified cells
        frac_both            — simple-columnar fraction (starts near 1)
        frac_basal_only      — stratified on the apical side only
        frac_apical_only     — stratified on the basal side only
        frac_neither         — fully-interior (multilayering index)
        stratification_index — ``1 − frac_both``
        multilayering_index  — ``frac_neither`` (true multilayering signal)
    """
    n = len(cell_rows)
    if n == 0:
        return {
            "n_cells": 0,
            "frac_both": float("nan"),
            "frac_basal_only": float("nan"),
            "frac_apical_only": float("nan"),
            "frac_neither": float("nan"),
            "stratification_index": float("nan"),
            "multilayering_index": float("nan"),
        }

    counts = dict.fromkeys(_INTERFACE_CLASSES, 0)
    for r in cell_rows:
        counts[r["interface_class"]] += 1

    frac_both = counts["both"] / n
    frac_basal = counts["basal_only"] / n
    frac_apical = counts["apical_only"] / n
    frac_neither = counts["neither"] / n

    return {
        "n_cells": int(n),
        "frac_both": float(frac_both),
        "frac_basal_only": float(frac_basal),
        "frac_apical_only": float(frac_apical),
        "frac_neither": float(frac_neither),
        "stratification_index": float(1.0 - frac_both),
        "multilayering_index": float(frac_neither),
    }


def _load_cells_csv(path: str | None) -> dict[int, float]:
    """Load per-cell volumes from a BFS2 features CSV.

    Returns a dict mapping ``object_id → volume_um3``.  Handles two
    CSV formats:

    1. **BFS2 feature table** (per-cell rows): has an ``object_id``
       column and one or more ``gpu_volume_um3_C*_cell*`` columns.
       The first matching ``cell`` volume column is used.
    2. **Legacy aggregate CSV** (per-colony rows): has ``label`` and
       ``mean_cell_vol_um3`` / ``n_cells`` columns.  Not per-cell, so
       returns an empty dict (the caller computes from the mask).
    """
    if path is None:
        return {}
    if not os.path.exists(path):
        warnings.warn(f"cells_csv not found: {path}", stacklevel=2)
        return {}

    cell_volumes: dict[int, float] = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return {}
            headers = list(reader.fieldnames)

            # Detect BFS2 feature table: has object_id + gpu_volume_um3_*_cell*
            vol_col: str | None = None
            if "object_id" in headers:
                for h in headers:
                    if h.startswith("gpu_volume_um3_") and "_cell" in h:
                        vol_col = h
                        break

            if vol_col is not None:
                logger.info("Detected BFS2 feature CSV, using volume column: %s", vol_col)
                for r in reader:
                    try:
                        oid = int(float(r.get("object_id", "")))
                        vol = float(r.get(vol_col, "nan"))
                        if np.isfinite(vol):
                            cell_volumes[oid] = vol
                    except (ValueError, TypeError):
                        continue
            # else: legacy format or unknown — return empty, caller uses mask
    except Exception as exc:
        logger.warning("Failed to load cells CSV %s: %s", path, exc)

    return cell_volumes


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _find_edge_touching_labels(colony_labels: np.ndarray) -> set[int]:
    """Return colony label IDs whose voxels touch an ±Y or ±X volume face.

    Only the four lateral (XY) faces are checked; the ±Z faces are skipped
    because spheroids routinely span the entire Z-stack and would otherwise
    always be flagged. Background (0) is excluded.
    """
    faces = (
        colony_labels[:, 0, :],
        colony_labels[:, -1, :],
        colony_labels[:, :, 0],
        colony_labels[:, :, -1],
    )
    edge_ids: set[int] = set()
    for face in faces:
        unique = asnumpy(get_array_module_from_array(face).unique(face))
        edge_ids.update(int(v) for v in unique if int(v) != 0)
    return edge_ids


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
# Inter-cell gap filling (pre-processing for lumen detection)
# ---------------------------------------------------------------------------


def _cap_open_z_faces(mask: np.ndarray) -> np.ndarray:
    """Close half-spheroid acquisitions by capping any Z face the colony
    touches with a lid over its XY footprint.

    Half-spheroid imaging clips the dome at the first or last Z slice —
    the shell reaches the Z boundary with no roof above it. Feeding such
    a mask to ``_find_lumen`` fails: 3D ``binary_fill_holes`` leaks
    through the open face to the exterior and the "lumen" disappears.

    This helper adds a virtual lid on any clipped face so ``binary_fill_holes``
    sees a closed cavity. The lid is confined to the colony's XY
    footprint (``mask.any(axis=0)``) so exterior voxels outside the
    colony's outline stay background. The caller must use the returned
    mask ONLY for lumen detection / classification.tif painting — feeding
    it back into shell/thickness/N_cells calculations would count the
    virtual lid as real tissue.

    Detection rule: a face ``Z=z0`` is considered open iff the colony
    has any voxel in that slice. Properly-bbox'd colonies have a 2-voxel
    pad at both Z ends, so a closed spheroid yields ``mask[0].any() ==
    mask[-1].any() == False`` and no cap is added.
    """
    if mask.ndim != 3:
        return mask
    cap_top = bool(mask[0].any())
    cap_bottom = bool(mask[-1].any())
    if not (cap_top or cap_bottom):
        return mask
    result = mask.copy()
    footprint = mask.any(axis=0)
    if cap_top:
        result[0] = result[0] | footprint
    if cap_bottom:
        result[-1] = result[-1] | footprint
    return result


def _fill_small_holes_per_slice(
    mask: np.ndarray,
    max_hole_area: int = 100,
) -> np.ndarray:
    """Fill small 2D holes in each Z-slice without filling the lumen.

    Cellpose instance masks have 1-2 voxel gaps between adjacent cells.
    After taking the binary union (``cell_mask > 0``), these gaps become
    small holes in the shell mask.  If left unfilled, they create channels
    that connect the lumen to the exterior, causing ``binary_fill_holes``
    to fail and polluting inner-boundary detection with gap-adjacent
    voxels (which have very small distance-transform values, dragging
    measured wall thickness far below the true value).

    This function fills only holes whose 2D area (per Z-slice) is
    ``<= max_hole_area`` pixels and that do not touch the slice border.
    The central lumen (typically >1000 px²) is preserved.

    **GPU vectorisation**: uses 3D connected-component labelling with a
    2D-only structuring element (XY connections, no Z connections).  One
    ``label()`` call processes all slices simultaneously — no Python
    loop.  Falls back to the same algorithm on CPU via scipy.

    Args:
        mask: 3D binary mask (Z, Y, X).  May be numpy or cupy.
        max_hole_area: maximum 2D hole area (in pixels) to fill.
            Holes larger than this are presumed to be the lumen and
            are left open.  Default 100 — inter-cell gaps are typically
            1-20 px²; lumen cross-sections are typically >1000 px².

    Returns:
        A copy of *mask* with small per-slice holes filled.
    """
    if max_hole_area <= 0:
        return mask.copy()

    xp = get_array_module_from_array(mask)
    xndi = get_scipy_ndimage(mask)

    # 2D-only connectivity: 4-connected in XY, no Z connections.
    # Slices are labelled independently in a single ``label()`` call.
    struct_2d = xp.zeros((3, 3, 3), dtype=bool)
    struct_2d[1, 0, 1] = True  # N
    struct_2d[1, 2, 1] = True  # S
    struct_2d[1, 1, 0] = True  # W
    struct_2d[1, 1, 2] = True  # E
    struct_2d[1, 1, 1] = True  # center

    bg = ~mask
    cc, n_cc = xndi.label(bg, structure=struct_2d)

    if n_cc == 0:
        return mask.copy()

    # Measure per-CC area (single bincount over the flat volume).
    sizes = xp.bincount(cc.ravel(), minlength=n_cc + 1)

    # Identify CCs that touch any slice border (= exterior, never fill).
    is_border = xp.zeros(n_cc + 1, dtype=bool)
    is_border[cc[:, 0, :].ravel()] = True  # top row
    is_border[cc[:, -1, :].ravel()] = True  # bottom row
    is_border[cc[:, :, 0].ravel()] = True  # left col
    is_border[cc[:, :, -1].ravel()] = True  # right col
    is_border[0] = False  # label 0 is foreground, not a CC

    # Build fill decision: small + interior holes only.
    should_fill = (sizes <= max_hole_area) & ~is_border
    should_fill[0] = False

    # Vectorised LUT application.
    fill_mask = should_fill[cc]
    return mask | fill_mask


# ---------------------------------------------------------------------------
# Lumen & boundary detection
# ---------------------------------------------------------------------------


def _find_lumen(
    mask: np.ndarray,
    min_lumen_voxels: int = 0,
    cpu_fallback: bool = False,
) -> np.ndarray:
    """Return the interior cavity (lumen) of a hollow shell.

    A lumen voxel is one that is not part of ``mask`` but is enclosed by
    ``mask`` — i.e. it sits inside the filled version of ``mask`` but not
    in ``mask`` itself.

    The caller should gap-fill the mask with
    ``_fill_small_holes_per_slice`` before calling this function so that
    inter-cell gaps don't create channels connecting the lumen to the
    exterior (which would cause ``binary_fill_holes`` to miss the lumen
    entirely).

    Always runs on CPU (scipy.ndimage) because cupyx.scipy.ndimage does
    not provide ``binary_fill_holes``.  After filling, any 3D connected
    component of the detected lumen smaller than *min_lumen_voxels* is
    discarded as a residual gap artefact.  Genuine multi-cavity lumens
    (both above the threshold) are preserved.

    Args:
        mask: 3D binary shell mask (Z, Y, X).
        min_lumen_voxels: CCs with fewer voxels than this are discarded.
            Pass ``max_gap_area`` to be consistent with the gap filler.
    """
    from scipy import ndimage as _ndi_cpu

    xp_in = get_array_module_from_array(mask)
    shape = tuple(int(s) for s in mask.shape)
    nvox = int(shape[0]) * int(shape[1]) * int(shape[2])

    # For large volumes, route the entire binary_fill_holes + CC-filter
    # pipeline through GPU (cupyx.scipy.ndimage). scipy.ndimage's CPU
    # binary_fill_holes is iterative and costs minutes on >100M-voxel
    # volumes; the GPU CC-based equivalent finishes in seconds.
    LARGE_VOXEL_THRESHOLD = 50_000_000
    use_gpu = xp_in is not np
    gpu_xp = xp_in if use_gpu else None
    # ``cpu_fallback=True`` signals that the caller deliberately spilled to
    # CPU to cap GPU peak memory; re-routing back to GPU here would negate
    # that safety mechanism, so skip the CPU→GPU promotion in that case.
    if not cpu_fallback and not use_gpu and nvox >= LARGE_VOXEL_THRESHOLD:
        try:
            import cupy as _cp  # noqa: PLC0415

            gpu_xp = _cp
            use_gpu = True
        except Exception as exc:
            logger.info(
                "_find_lumen: cupy unavailable for %d-voxel fill-holes (%s); using CPU scipy.ndimage.binary_fill_holes",
                nvox,
                exc,
            )

    if use_gpu and gpu_xp is not None:
        return _find_lumen_gpu(mask, gpu_xp, nvox, shape, min_lumen_voxels)

    t0 = time.perf_counter()
    mask_np = asnumpy(mask)
    logger.info(
        "_find_lumen: asnumpy shape=%s nvox=%d nnz=%d in %.2fs",
        shape,
        nvox,
        int(mask_np.sum()),
        time.perf_counter() - t0,
    )

    t0 = time.perf_counter()
    solid_np = _ndi_cpu.binary_fill_holes(mask_np)
    logger.info(
        "_find_lumen: CPU binary_fill_holes done in %.2fs (shape=%s)",
        time.perf_counter() - t0,
        shape,
    )
    lumen_np = solid_np & ~mask_np

    if not lumen_np.any():
        return xp_in.asarray(lumen_np) if xp_in is not np else lumen_np

    # Discard small artefact CCs (residual inter-cell pockets) while
    # keeping all genuine lumen cavities above the size threshold.
    if min_lumen_voxels > 0:
        t0 = time.perf_counter()
        cc, n_cc = _ndi_cpu.label(lumen_np)
        if n_cc > 0:
            sizes = np.bincount(cc.ravel())
            sizes[0] = 0
            keep = sizes >= min_lumen_voxels
            keep[0] = False
            lumen_np = keep[cc]
        logger.info(
            "_find_lumen: CPU CC-filter (n_cc=%d, min=%d, nvox=%d) done in %.2fs",
            int(n_cc),
            int(min_lumen_voxels),
            nvox,
            time.perf_counter() - t0,
        )

    return xp_in.asarray(lumen_np) if xp_in is not np else lumen_np


def _find_lumen_gpu(
    mask: np.ndarray,
    gpu_xp: Any,
    nvox: int,
    shape: tuple[int, ...],
    min_lumen_voxels: int,
) -> np.ndarray:
    """GPU-vectorised lumen detection via connected-components fill-holes.

    Avoids scipy's CPU ``binary_fill_holes`` (iterative, minutes on
    >100M-voxel volumes). Instead: pad with a 1-voxel background border,
    label the complement with 6-connectivity, and treat everything NOT in
    the border-touching CC as interior hole. Then (optionally) drop small
    CC artefacts from the lumen.
    """
    xp_in = get_array_module_from_array(mask)
    gpu_xndi = get_scipy_ndimage(gpu_xp.zeros(1, dtype=bool))

    t0 = time.perf_counter()
    mask_dev = gpu_xp.asarray(mask)
    logger.info(
        "_find_lumen[GPU]: upload shape=%s nvox=%d in %.2fs",
        shape,
        nvox,
        time.perf_counter() - t0,
    )

    t0 = time.perf_counter()
    z, y, x = int(shape[0]), int(shape[1]), int(shape[2])
    padded = gpu_xp.zeros((z + 2, y + 2, x + 2), dtype=bool)
    padded[1:-1, 1:-1, 1:-1] = mask_dev
    inv = ~padded
    structure = gpu_xndi.generate_binary_structure(3, 1)
    cc, n_cc = gpu_xndi.label(inv, structure=structure)
    # The CC containing the padded border [0,0,0] is the exterior.
    border_label = int(cc[0, 0, 0])
    filled = cc != border_label
    lumen_dev = filled[1:-1, 1:-1, 1:-1] & ~mask_dev
    logger.info(
        "_find_lumen[GPU]: CC-based fill_holes done in %.2fs (n_cc=%d)",
        time.perf_counter() - t0,
        int(n_cc),
    )

    # Release the large intermediates we no longer need before the
    # CC-filter step — cupy's memory pool keeps freed blocks in-device
    # but at least marks them reusable, preventing the per-colony
    # working set from growing unboundedly.
    del padded, inv, cc, filled

    if min_lumen_voxels > 0 and bool(lumen_dev.any()):
        t0 = time.perf_counter()
        cc_l, n_cc_l = gpu_xndi.label(lumen_dev, structure=structure)
        if n_cc_l > 0:
            sizes = gpu_xp.bincount(cc_l.ravel(), minlength=int(n_cc_l) + 1)
            sizes[0] = 0
            keep = sizes >= min_lumen_voxels
            keep[0] = False
            lumen_dev = keep[cc_l]
            del sizes, keep
        del cc_l
        logger.info(
            "_find_lumen[GPU]: CC-filter (n_cc=%d, min=%d) done in %.2fs",
            int(n_cc_l),
            int(min_lumen_voxels),
            time.perf_counter() - t0,
        )

    # Return on the caller's original backend, then drop device refs
    # so the pool can reclaim the working arrays after this call.
    if xp_in is np:
        result = asnumpy(lumen_dev)
    else:
        result = xp_in.asarray(lumen_dev)
    del lumen_dev, mask_dev
    # No per-call pool drain: `free_all_blocks` on every lumen call
    # is wasteful (called many times per colony) and fragments the
    # pool. The per-file drain in `_run_on_device` catches leaks.
    return result


def _release_gpu_memory(gpu_xp: Any | None = None) -> None:
    """Drain the current device's cupy memory pool (best-effort).

    Intentionally minimal: runs on the CALLER'S current device only,
    and does NOT touch process-wide state (set_allocator, deviceReset,
    pinned pool on foreign devices) because those race with the other
    worker thread in multi-GPU round-robin mode and can deadlock.

    No-op when cupy isn't available.
    """
    try:
        if gpu_xp is None:
            import cupy as gpu_xp  # noqa: PLC0415
        pool = gpu_xp.get_default_memory_pool()
        pool.free_all_blocks()
    except Exception as exc:
        logger.debug("_release_gpu_memory skipped: %s", exc)


def _boundary_voxels(mask: np.ndarray, lumen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the (inner, outer) boundary voxel masks of a shell.

    Uses 6-connectivity (face neighbours). Dispatches to
    ``scipy.ndimage.binary_dilation`` on numpy or
    ``cupyx.scipy.ndimage.binary_dilation`` on cupy, replacing the previous
    skimage-based implementation that's deprecated in skimage 0.26+.
    """
    xndi = get_scipy_ndimage(mask)
    selem = xndi.generate_binary_structure(3, 1)
    outside_bg = (~mask) & (~lumen)
    inner = mask & xndi.binary_dilation(lumen, structure=selem)
    outer = mask & xndi.binary_dilation(outside_bg, structure=selem)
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


def _fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    """Fill NaN bins in a 2-D heatmap with the nearest finite neighbour.

    Uses the Euclidean distance transform to find the nearest populated
    bin for every NaN cell, giving smooth gap-free heatmaps even when the
    object is small relative to the angular resolution.
    """
    from scipy.ndimage import distance_transform_edt as _dt_edt_cpu

    valid = np.isfinite(arr)
    if valid.all() or not valid.any():
        return arr
    _, nearest_idx = _dt_edt_cpu(~valid, return_indices=True)
    return arr[tuple(nearest_idx)]


def _spherical_thickness_map(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    n_theta: int = 181,
    n_phi: int = 360,
    log_label: int | None = None,
) -> dict[str, Any]:
    lbl = log_label if log_label is not None else 0
    xndi = get_scipy_ndimage(mask)
    t0 = time.perf_counter()
    lumen = _find_lumen(mask)
    logger.info(
        "colony %d: [thickness] find_lumen done in %.2fs (lumen_voxels=%d, mask_shape=%s)",
        lbl,
        time.perf_counter() - t0,
        int(lumen.sum()),
        tuple(int(s) for s in mask.shape),
    )
    t0 = time.perf_counter()
    inner_b, _outer_b = _boundary_voxels(mask, lumen)
    logger.info(
        "colony %d: [thickness] boundary_voxels done in %.2fs (inner_voxels=%d)",
        lbl,
        time.perf_counter() - t0,
        int(inner_b.sum()),
    )

    if bool(lumen.any()):
        center_zyx_raw = xndi.center_of_mass(lumen)
    else:
        center_zyx_raw = xndi.center_of_mass(mask)
    # ``center_of_mass`` can return cupy scalars; coerce to a plain Python
    # tuple of floats for the downstream physical-coord maths which stays
    # on numpy (a tiny post-reduction step that isn't worth GPU-ing).
    center_zyx: tuple[float, float, float] = tuple(float(asnumpy(c)) for c in center_zyx_raw)  # type: ignore[assignment]
    if any(math.isnan(c) for c in center_zyx):
        center_zyx = tuple(float(s) / 2.0 for s in mask.shape)  # type: ignore[assignment]

    # --- Shell voxels for dense (θ, φ) heatmaps (uniformly subsampled) ---
    #
    # The 181×360 heatmap has 65k bins. Even capping the sample at 5M
    # leaves ~75 voxels per bin — plenty for R_inner/R_outer min/max
    # stats. The cap avoids the 3.5 GB int64-index allocation that
    # triggered the WDDM TDR hang on large colonies.
    t0 = time.perf_counter()
    sz_np, sy_np, sx_np = _subsampled_nonzero_to_host(mask, _MAX_COORDS_HEATMAP)
    logger.info(
        "colony %d: [thickness] shell nonzero+asnumpy done in %.2fs (%d voxels)",
        lbl,
        time.perf_counter() - t0,
        sz_np.size,
    )

    sX, sY, sZ = _coords_to_physical(sz_np, sy_np, sx_np, spacing, center_zyx)
    sR = np.sqrt(sX**2 + sY**2 + sZ**2)

    sth = np.arccos(np.clip(sZ / np.maximum(sR, 1e-12), -1.0, 1.0))
    sph_arr = np.arctan2(sY, sX)

    theta_edges = np.linspace(0, np.pi, n_theta + 1, dtype=np.float64)
    phi_edges = np.linspace(-np.pi, np.pi, n_phi + 1, dtype=np.float64)

    si_th = np.clip(np.digitize(sth, theta_edges) - 1, 0, n_theta - 1)
    si_ph = np.clip(np.digitize(sph_arr, phi_edges) - 1, 0, n_phi - 1)

    # Radial thickness: min-R shell voxel = ray entry, max-R = ray exit.
    R_inner = _bin_stat_min(sR, si_th, si_ph, (n_theta, n_phi))
    R_outer = _bin_stat_max(sR, si_th, si_ph, (n_theta, n_phi))

    radial_thickness = R_outer - R_inner
    radial_thickness[~np.isfinite(R_inner) | ~np.isfinite(R_outer)] = np.nan
    radial_thickness = _fill_nan_nearest(radial_thickness)

    # --- Surface-normal thickness via Euclidean distance transform ---
    #
    # For each voxel inside the filled colony, the DT gives the shortest
    # distance to any exterior voxel.  At inner-surface (lumen wall) voxels,
    # this equals the wall thickness.  We bin inner-boundary DT values into
    # the (θ, φ) grid (correct per-bin) and fill remaining empty bins via
    # nearest-neighbour interpolation for full angular coverage.
    # Derive solid from lumen (already computed on CPU via _find_lumen).
    t0 = time.perf_counter()
    solid = mask | lumen
    dt_from_exterior = xndi.distance_transform_edt(solid, sampling=spacing)
    logger.info(
        "colony %d: [thickness] distance_transform_edt done in %.2fs",
        lbl,
        time.perf_counter() - t0,
    )

    iz_x, iy_x, ix_x = inner_b.nonzero()
    iz_np = asnumpy(iz_x)
    iy_np = asnumpy(iy_x)
    ix_np = asnumpy(ix_x)

    normal_thickness = np.full((n_theta, n_phi), np.nan, dtype=np.float64)
    normal_inner_samples = np.asarray([], dtype=np.float64)
    if iz_np.size > 0:
        samples_dev = dt_from_exterior[inner_b]
        normal_inner_samples = asnumpy(samples_dev).astype(np.float64, copy=False)
        # Bin inner-boundary voxels by angle for the heatmap.
        iX, iY, iZ = _coords_to_physical(iz_np, iy_np, ix_np, spacing, center_zyx)
        iR = np.sqrt(iX**2 + iY**2 + iZ**2)
        ith = np.arccos(np.clip(iZ / np.maximum(iR, 1e-12), -1.0, 1.0))
        iph = np.arctan2(iY, iX)
        ii_th = np.clip(np.digitize(ith, theta_edges) - 1, 0, n_theta - 1)
        ii_ph = np.clip(np.digitize(iph, phi_edges) - 1, 0, n_phi - 1)
        sum_map = np.zeros((n_theta, n_phi), dtype=np.float64)
        cnt_map = np.zeros((n_theta, n_phi), dtype=np.int64)
        np.add.at(sum_map, (ii_th, ii_ph), normal_inner_samples)
        np.add.at(cnt_map, (ii_th, ii_ph), 1)
        with np.errstate(invalid="ignore"):
            normal_thickness = np.where(cnt_map > 0, sum_map / np.maximum(cnt_map, 1), np.nan)
    normal_thickness = _fill_nan_nearest(normal_thickness)

    return {
        "theta_edges": theta_edges,
        "phi_edges": phi_edges,
        "R_inner": R_inner,
        "R_outer": R_outer,
        # Primary thickness metric — true surface-normal chord through the shell.
        "thickness": normal_thickness,
        "thickness_method": "surface_normal",
        "normal_inner_samples": normal_inner_samples,
        # Kept for traceability / comparison — old centroid-ray metric.
        "radial_thickness": radial_thickness,
        "center_zyx": np.array(center_zyx, dtype=np.float64),
        "has_lumen": bool(lumen.any()),
    }


# Peak-memory cap for coordinate transfers — prevents 240M-voxel colonies
# from allocating 3.5 GB of int64 indices per ``nonzero`` call just to
# feed a PCA. Subsampling to ~1M points preserves principal-axis accuracy
# to <0.1% while reducing host/device coord memory ~100×. The PCA and the
# (θ,φ) binned heatmap are both statistical aggregates, so uniform
# subsampling does not bias them.
_MAX_COORDS_PCA = 1_000_000
_MAX_COORDS_HEATMAP = 5_000_000
_CPU_FALLBACK_VOXELS = int(os.environ.get("BFS2_SPHEROID_CPU_FALLBACK_VOXELS", "100000000"))


def _should_spill_large_volume_to_cpu(arr: np.ndarray) -> bool:
    """Return True when a large CuPy-backed volume should run on CPU.

    The goal is to cap peak device memory on very large colonies where the
    GPU EDT / morphology path can transiently allocate tens of GB. Smaller
    crops stay on GPU for throughput.
    """
    xp = get_array_module_from_array(arr)
    if xp is np:
        return False
    if _CPU_FALLBACK_VOXELS <= 0:
        return False
    nvox = int(np.prod(arr.shape, dtype=np.int64))
    return nvox >= _CPU_FALLBACK_VOXELS


def _subsampled_nonzero_to_host(
    mask: np.ndarray,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return subsampled host coordinates of nonzero voxels.

    Important for GPU inputs: do NOT call ``mask.nonzero()`` on-device for a
    100M+ voxel shell just to discard most of the coordinates afterwards.
    That allocates three giant int64 arrays on the GPU and was the main
    source of the repeated 30+ GB device spikes. Instead, copy the boolean
    mask to CPU once, compute flat indices there, subsample those, and only
    then unravel to ``(z, y, x)``.
    """
    mask_np = np.asarray(asnumpy(mask), dtype=bool)
    flat_idx = np.flatnonzero(mask_np)
    n = int(flat_idx.size)
    if n == 0:
        empty = np.asarray([], dtype=np.int64)
        return empty, empty, empty
    if n > max_points and max_points > 0:
        sample_idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        flat_idx = flat_idx[sample_idx]
    z, y, x = np.unravel_index(flat_idx, mask_np.shape)
    return (
        np.asarray(z, dtype=np.int64),
        np.asarray(y, dtype=np.int64),
        np.asarray(x, dtype=np.int64),
    )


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
    cell_volumes: dict[int, float] | None = None,
    plot_opts: PlotOptions | None = None,
    cell_mask: np.ndarray | None = None,
    min_cell_contact_voxels: int = 1,
    max_gap_area: int = 100,
    predictions: dict[int, str] | None = None,
    mitotic_classes: set[str] | None = None,
    lumen_reference_mask: np.ndarray | None = None,
    cap_open_z_for_lumen: bool = False,
) -> dict[str, Any]:
    t_label0 = time.perf_counter()
    logger.info("colony %d: starting metrics computation", label_id)

    mask_all = labels == label_id
    if not bool(mask_all.any()):
        logger.info("colony %d: empty mask, skipping", label_id)
        return {}

    t0 = time.perf_counter()
    slz, sly, slx = _label_bbox(mask_all, pad=2)
    mask = mask_all[slz, sly, slx]
    try:
        del mask_all
    except Exception:
        pass
    bbox_shape = tuple(int(s) for s in mask.shape)
    n_shell_vox = int(mask.sum())
    logger.info(
        "colony %d: bbox=%s (%d voxels shell) in %.2fs",
        label_id,
        bbox_shape,
        n_shell_vox,
        time.perf_counter() - t0,
    )

    # Fill small inter-cell gaps before lumen detection. This closes
    # 1-2 voxel Cellpose boundary gaps so binary_fill_holes can
    # detect the lumen without the 2D fallback leaking gap voxels
    # into the inner boundary.
    t0 = time.perf_counter()
    mask = _fill_small_holes_per_slice(mask, max_hole_area=max_gap_area)
    logger.info(
        "colony %d: fill_small_holes_per_slice done in %.2fs",
        label_id,
        time.perf_counter() - t0,
    )

    cpu_spilled = _should_spill_large_volume_to_cpu(mask)
    if cpu_spilled:
        logger.info(
            "colony %d: spilling large crop %s (%d voxels) to CPU to cap GPU peak memory",
            label_id,
            bbox_shape,
            int(np.prod(bbox_shape, dtype=np.int64)),
        )
        mask = np.asarray(asnumpy(mask), dtype=bool)
        if lumen_reference_mask is not None:
            lumen_reference_mask = np.asarray(asnumpy(lumen_reference_mask[slz, sly, slx]), dtype=bool)
        if cell_mask is not None:
            cell_mask_local = np.asarray(asnumpy(cell_mask[slz, sly, slx]), dtype=np.uint32)
        else:
            cell_mask_local = None
    else:
        cell_mask_local = None

    # Restrict cell instance labels to this colony's bounding box and zero
    # out any voxels not belonging to the colony shell. This lets one call
    # to _classify_cells_by_interface_contact handle only cells in THIS
    # colony even when the full-volume cell mask spans many colonies.
    if cell_mask is not None and cell_mask_local is None:
        cell_mask_local = cell_mask[slz, sly, slx].copy()
    if cell_mask_local is not None:
        cell_mask_local[~mask] = 0

    vox_um3 = _voxel_volume_um3(spacing)
    shell_vol = float(mask.sum()) * vox_um3

    # Lumen detection needs a watertight shell. When apoptotic exclusion
    # punched cell-sized holes in the post-exclusion mask those holes
    # connect the lumen to the exterior via Z-adjacency, so 3D
    # binary_fill_holes leaks and returns zero lumen voxels. Fall back to
    # the pre-exclusion union for lumen detection only — everything else
    # (shell volume, thickness, per-cell metrics) stays on ``mask``.
    t0 = time.perf_counter()
    if lumen_reference_mask is not None:
        if lumen_reference_mask.shape == mask.shape:
            lumen_mask = lumen_reference_mask | mask
        else:
            lumen_mask = lumen_reference_mask[slz, sly, slx] | mask
        lumen_mask = _fill_small_holes_per_slice(lumen_mask, max_hole_area=max_gap_area)
    else:
        lumen_mask = mask
    # Half-spheroid acquisitions: the dome was clipped at a Z boundary and
    # has no roof, so the lumen is topologically connected to the exterior.
    # Add a virtual cap on any open Z face so lumen detection can close.
    # The capped mask is ONLY used for _find_lumen below — the caller's
    # ``mask`` is untouched so shell/thickness/N_cells metrics stay honest.
    if cap_open_z_for_lumen:
        lumen_mask = _cap_open_z_faces(lumen_mask)
    lumen = _find_lumen(lumen_mask, cpu_fallback=cpu_spilled)
    logger.info(
        "colony %d: find_lumen done in %.2fs (lumen_voxels=%d)",
        label_id,
        time.perf_counter() - t0,
        int(lumen.sum()),
    )
    solid = mask | lumen
    outer_vol = float(solid.sum()) * vox_um3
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

    # Principal axes — PCA on a subsampled set of shell/lumen voxels.
    # A full nonzero() on a 240M-voxel colony allocates ~3.5 GB of
    # int64 indices on-device and then transfers the whole thing to
    # host; with two concurrent GPU workers this has pushed the
    # display GPU over the edge and triggered a TDR hang. PCA only
    # needs a uniform sample of points — see _MAX_COORDS_PCA for the
    # cap and derivation.
    t0 = time.perf_counter()
    oz, oy, ox = _subsampled_nonzero_to_host(solid, _MAX_COORDS_PCA)
    iz, iy, ix = _subsampled_nonzero_to_host(lumen, _MAX_COORDS_PCA)
    oX, oY, oZ = _coords_to_physical(oz, oy, ox, spacing, (0, 0, 0))
    iX, iY, iZ = _coords_to_physical(iz, iy, ix, spacing, (0, 0, 0))
    outer_axes = _principal_axis_diameters(np.c_[oX, oY, oZ])
    inner_axes = _principal_axis_diameters(np.c_[iX, iY, iZ]) if iz.size else (np.nan, np.nan, np.nan)
    logger.info(
        "colony %d: principal axes done in %.2fs (outer_pts=%d, inner_pts=%d)",
        label_id,
        time.perf_counter() - t0,
        oz.size,
        iz.size,
    )

    # Spherical thickness — both the centroid-ray (radial) map and the true
    # surface-normal thickness computed from the 3D distance transform.
    t0 = time.perf_counter()
    sph = _spherical_thickness_map(mask, spacing, n_theta=n_theta, n_phi=n_phi, log_label=label_id)
    logger.info(
        "colony %d: spherical_thickness_map done in %.2fs",
        label_id,
        time.perf_counter() - t0,
    )
    thickness = sph["thickness"]  # surface-normal, primary metric
    radial_thickness = sph["radial_thickness"]
    R_in = sph["R_inner"]
    R_out = sph["R_outer"]
    normal_inner_samples = sph["normal_inner_samples"]

    # Surface-normal thickness stats computed from the per-voxel samples
    # (not the binned heatmap) so bin averaging doesn't bias the stats.
    if normal_inner_samples.size > 0:
        ns = normal_inner_samples[np.isfinite(normal_inner_samples)]
        mean_thick = float(np.mean(ns)) if ns.size else np.nan
        std_thick = float(np.std(ns)) if ns.size else np.nan
        min_thick = float(np.min(ns)) if ns.size else np.nan
        max_thick = float(np.max(ns)) if ns.size else np.nan
        cv_thick = float(std_thick / mean_thick) if np.isfinite(std_thick) and mean_thick > 0 else np.nan
    else:
        mean_thick = std_thick = min_thick = max_thick = cv_thick = np.nan

    # Radial (centroid-ray) thickness stats — kept for comparison.
    rad_vals = radial_thickness[np.isfinite(radial_thickness)]
    radial_mean = float(np.nanmean(rad_vals)) if rad_vals.size else np.nan
    radial_std = float(np.nanstd(rad_vals)) if rad_vals.size else np.nan
    radial_min = float(np.nanmin(rad_vals)) if rad_vals.size else np.nan
    radial_max = float(np.nanmax(rad_vals)) if rad_vals.size else np.nan

    mean_R_in = float(np.nanmean(R_in)) if np.isfinite(R_in).any() else np.nan
    mean_R_out = float(np.nanmean(R_out)) if np.isfinite(R_out).any() else np.nan
    measured_ratio = (
        float(mean_R_in / mean_R_out)
        if np.isfinite(mean_R_in) and np.isfinite(mean_R_out) and mean_R_out > 0
        else np.nan
    )

    # Top vs bottom asymmetry — computed on the surface-normal heatmap.
    theta_edges = sph["theta_edges"]
    mid = int(np.searchsorted(theta_edges, np.pi / 2.0))
    has_thick = np.isfinite(thickness).any()
    top_mean = float(np.nanmean(thickness[:mid, :])) if has_thick else np.nan
    bot_mean = float(np.nanmean(thickness[mid:, :])) if has_thick else np.nan
    top_bottom_delta = float(top_mean - bot_mean) if np.isfinite(top_mean) and np.isfinite(bot_mean) else np.nan
    top_bottom_ratio = (
        float(top_mean / bot_mean) if np.isfinite(top_mean) and np.isfinite(bot_mean) and bot_mean != 0 else np.nan
    )

    # Cell-based predictions — compute N_cells and mean_cell_vol from
    # the cell instance mask (always available for multi-label inputs).
    # Optionally enrich per-cell volumes from the feature CSV.
    N_cells = np.nan
    mean_cell_vol_um3 = np.nan
    inner_diam_pred_um = np.nan
    inner_diam_pred_resid_um = np.nan
    has_cells_local = cell_mask_local is not None and bool((cell_mask_local > 0).any())
    if has_cells_local:
        cell_ids = sorted(int(v) for v in asnumpy(np.unique(cell_mask_local)) if int(v) != 0)
        N_cells = float(len(cell_ids))
        # Per-cell volumes: prefer feature CSV if available, else mask voxels.
        vols: list[float] = []
        for cid in cell_ids:
            if cell_volumes and cid in cell_volumes:
                vols.append(cell_volumes[cid])
            else:
                vols.append(float((cell_mask_local == cid).sum()) * vox_um3)
        mean_cell_vol_um3 = float(np.mean(vols)) if vols else np.nan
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

    # Save per-plot figures and arrays (each toggle is independent).
    opts = plot_opts if plot_opts is not None else PlotOptions()
    if save_png_dir is not None and opts.any_enabled:
        _save_thickness_pngs(
            label_id,
            thickness,
            theta_edges,
            R_in,
            R_out,
            save_png_dir,
            radial_thickness=radial_thickness,
            plot_opts=opts,
        )

    # ---- Per-cell interface-contact classification ----------------------
    # Only runs when the plugin was given a multi-label cell mask. The
    # classification is restricted to cells present in this colony (we've
    # already zeroed voxels outside ``mask`` above). The per-cell rows are
    # carried back to the caller under the internal ``_cell_rows`` key so
    # they can be aggregated into a single per-file CSV without breaking
    # the flat metrics schema expected by DictWriter.
    cell_rows: list[dict[str, Any]] = []
    if has_cells_local:
        cell_rows = _classify_cells_by_interface_contact(
            cell_mask_local,
            mask,
            spacing,
            dilation_iters=1,
            min_contact_voxels=int(min_cell_contact_voxels),
        )
    multilayering_summary = _summarize_multilayering(cell_rows)

    # Mitotic fraction from classifier predictions.
    mitotic_count = np.nan
    mitotic_fraction = np.nan
    if predictions and mitotic_classes and cell_mask_local is not None:
        cell_ids_in_colony = [int(v) for v in asnumpy(np.unique(cell_mask_local)) if int(v) != 0]
        n_total = len(cell_ids_in_colony)
        n_mitotic = sum(1 for cid in cell_ids_in_colony if predictions.get(cid, "") in mitotic_classes)
        mitotic_count = float(n_mitotic)
        mitotic_fraction = float(n_mitotic / n_total) if n_total > 0 else np.nan

    # Drop the large per-colony device arrays so the pool can reclaim
    # them before the next colony. Python GC plus the per-file pool
    # drain in `_run_on_device` does the actual pool release — calling
    # `free_all_blocks()` per colony raced with the other GPU worker
    # under multi-GPU round-robin and hung the batch at S16. ``mask_all``
    # is already dropped right after the bbox crop; it is deliberately
    # not listed here.
    try:
        del mask, lumen, solid, lumen_mask
        if cell_mask_local is not None:
            del cell_mask_local
    except Exception:
        pass

    logger.info(
        "colony %d: metrics computation TOTAL %.2fs",
        label_id,
        time.perf_counter() - t_label0,
    )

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
        # Primary thickness metric — true surface-normal chord through the shell.
        "thickness_method": "surface_normal",
        "thickness_mean_um": float(mean_thick),
        "thickness_std_um": float(std_thick),
        "thickness_min_um": float(min_thick),
        "thickness_max_um": float(max_thick),
        "thickness_cv": float(cv_thick),
        "thickness_n_inner_samples": int(normal_inner_samples.size),
        # Secondary — old centroid-ray ("radial") thickness kept for comparison.
        "radial_thickness_mean_um": float(radial_mean),
        "radial_thickness_std_um": float(radial_std),
        "radial_thickness_min_um": float(radial_min),
        "radial_thickness_max_um": float(radial_max),
        "top_mean_thickness_um": float(top_mean),
        "bottom_mean_thickness_um": float(bot_mean),
        "top_minus_bottom_um": float(top_bottom_delta),
        "top_div_bottom": float(top_bottom_ratio),
        "cells_csv_N_cells": float(N_cells),
        "cells_csv_mean_cell_vol_um3": float(mean_cell_vol_um3),
        "pred_inner_diam_um_from_cells": float(inner_diam_pred_um),
        "pred_vs_meas_inner_diam_resid_um": float(inner_diam_pred_resid_um),
        # Per-cell multilayering summary (NaN when no cell mask was provided).
        "n_cells": multilayering_summary["n_cells"],
        "frac_both": multilayering_summary["frac_both"],
        "frac_basal_only": multilayering_summary["frac_basal_only"],
        "frac_apical_only": multilayering_summary["frac_apical_only"],
        "frac_neither": multilayering_summary["frac_neither"],
        "stratification_index": multilayering_summary["stratification_index"],
        "multilayering_index": multilayering_summary["multilayering_index"],
        # Mitotic fraction from classifier predictions.
        "mitotic_count": float(mitotic_count),
        "mitotic_fraction": float(mitotic_fraction),
        # Internal carrier for per-cell rows (stripped before main CSV write).
        "_cell_rows": cell_rows,
    }


def _save_thickness_pngs(
    label_id: int,
    thickness: np.ndarray,
    theta_edges: np.ndarray,
    R_in: np.ndarray,
    R_out: np.ndarray,
    save_png_dir: str,
    *,
    radial_thickness: np.ndarray | None = None,
    plot_opts: PlotOptions | None = None,
) -> None:
    opts = plot_opts if plot_opts is not None else PlotOptions()
    if not opts.any_enabled:
        return
    # matplotlib / numpy.save are CPU-only, so convert any cupy inputs back
    # to numpy at this save boundary. The heatmaps are small (<=1M entries
    # for reasonable bin counts) so the copy is cheap.
    thickness = asnumpy(thickness)
    theta_edges = asnumpy(theta_edges)
    R_in = asnumpy(R_in)
    R_out = asnumpy(R_out)
    if radial_thickness is not None:
        radial_thickness = asnumpy(radial_thickness)
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return

    os.makedirs(save_png_dir, exist_ok=True)

    def _new_figure(figsize: tuple[float, float]) -> tuple[Figure, Any]:
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        return fig, ax

    # Matplotlib's global font manager / backend state is not thread-safe.
    # Multi-GPU mode saves plots from two worker threads at once, so guard the
    # whole save block to keep the plotting path from failing one file and
    # stranding that thread's GPU allocations.
    with _MATPLOTLIB_SAVE_LOCK:
        # Primary heatmap: surface-normal thickness (equirectangular projection).
        if opts.surface_normal_heatmap:
            fig, ax = _new_figure((8, 4))
            im = ax.imshow(thickness, origin="lower", aspect="auto")
            fig.colorbar(im, ax=ax, label="Surface-normal thickness (µm)")
            ax.set_xlabel("phi bins (-180deg -> 180deg)")
            ax.set_ylabel("theta bins (0deg=top -> 180deg=bottom)")
            ax.set_title(f"Label {label_id}: Surface-Normal Thickness Map")
            fig.tight_layout()
            fig.savefig(os.path.join(save_png_dir, f"label_{label_id:04d}_thickness_map.png"), dpi=200)

        if opts.theta_profile:
            theta_centers = np.degrees(0.5 * (theta_edges[:-1] + theta_edges[1:]))
            if np.isfinite(thickness).any():
                theta_profile = np.nanmean(thickness, axis=1)
            else:
                theta_profile = np.full(theta_edges.size - 1, np.nan, dtype=np.float64)
            fig, ax = _new_figure((6, 4))
            ax.plot(theta_centers, theta_profile)
            ax.set_xlabel("theta (deg)  [0deg=top, 180deg=bottom]")
            ax.set_ylabel("Mean surface-normal thickness (um)")
            ax.set_title(f"Label {label_id}: Theta Profile")
            fig.tight_layout()
            fig.savefig(os.path.join(save_png_dir, f"label_{label_id:04d}_theta_profile.png"), dpi=200)

        # Secondary heatmap: centroid-ray (radial) thickness for comparison.
        if opts.radial_heatmap and radial_thickness is not None:
            fig, ax = _new_figure((8, 4))
            im = ax.imshow(radial_thickness, origin="lower", aspect="auto")
            fig.colorbar(im, ax=ax, label="Radial thickness (um)")
            ax.set_xlabel("phi bins (-180deg -> 180deg)")
            ax.set_ylabel("theta bins (0deg=top -> 180deg=bottom)")
            ax.set_title(f"Label {label_id}: Radial (centroid-ray) Thickness Map")
            fig.tight_layout()
            fig.savefig(
                os.path.join(save_png_dir, f"label_{label_id:04d}_radial_thickness_map.png"),
                dpi=200,
            )

    if opts.npy_arrays:
        np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_thickness.npy"), thickness)
        np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_R_inner.npy"), R_in)
        np.save(os.path.join(save_png_dir, f"label_{label_id:04d}_R_outer.npy"), R_out)
        if radial_thickness is not None:
            np.save(
                os.path.join(save_png_dir, f"label_{label_id:04d}_radial_thickness.npy"),
                radial_thickness,
            )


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
    plot_opts: PlotOptions,
    save_classification_tif: bool,
    prefer_ome_spacing: bool,
    cells_csv: str | None,
    time_regex: str | None,
    classify_cells_by_interface: bool = True,
    min_cell_contact_voxels: int = 1,
    use_gpu: str | bool = "auto",
    min_colony_volume_um3: float = 0,
    opening_radius: int = 0,
    fill_holes_2d: bool = False,
    max_gap_area_um2: float = 10.0,
    predictions: dict[tuple[str, int | None, int], str] | None = None,
    mitotic_classes: set[str] | None = None,
    apoptotic_classes: set[str] | None = None,
    cap_open_z_for_lumen: bool = False,
    exclude_edge_colonies: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    if spacing is not None:
        sp = _parse_spacing(spacing)
    elif prefer_ome_spacing:
        ome_sp = _try_read_spacing_from_ome(labels_path)
        sp = ome_sp if ome_sp is not None else (1.0, 1.0, 1.0)
    else:
        sp = (1.0, 1.0, 1.0)
    logger.info("Using spacing (z,y,x) µm: %s for %s", sp, labels_path)

    # Convert µm² threshold to pixels for the gap-filling step.
    pixel_area_um2 = sp[1] * sp[2]  # Y * X spacing
    max_gap_area = int(max_gap_area_um2 / pixel_area_um2) if pixel_area_um2 > 0 else 0
    logger.info("Max gap area: %.1f µm² → %d px² (pixel area %.4f µm²)", max_gap_area_um2, max_gap_area, pixel_area_um2)

    cell_volumes = _load_cells_csv(cells_csv) if cells_csv else {}

    # Resolve the array backend ONCE per file. tifffile always returns a
    # numpy array so we upload to GPU (if requested) right after loading.
    xp, _xndi, backend_label = _resolve_backend(use_gpu)
    if backend_label == "cupy":
        logger.info("Spheroid thickness running on GPU (cupy) for %s", labels_path)
    else:
        logger.debug("Spheroid thickness running on CPU (numpy) for %s", labels_path)

    raw_np = _load_labels(labels_path)
    raw = xp.asarray(raw_np)
    del raw_np  # free the numpy copy immediately

    # Convert µm³ threshold to voxels for the morphological cleanup step.
    vox_um3 = _voxel_volume_um3(sp)
    min_colony_voxels = int(min_colony_volume_um3 / vox_um3) if vox_um3 > 0 else 0

    # Resolve predictions for THIS TIFF. Predictions are keyed on
    # (scene_id, timepoint, object_id) at the project level; here we
    # filter down to {object_id: class} for the file's scene + timepoint
    # so repeated object_ids in other scenes/timepoints don't leak in.
    file_scene, file_tp = _parse_scene_and_timepoint(labels_path)
    per_file_preds: dict[int, str] = (
        _filter_predictions_for_file(predictions, file_scene, file_tp) if predictions else {}
    )
    excluded_cell_ids: set[int] = set()
    if per_file_preds and apoptotic_classes:
        excluded_cell_ids = {cid for cid, cls in per_file_preds.items() if cls in apoptotic_classes}
    if predictions:
        logger.info(
            "Predictions match for %s (scene=%s, timepoint=%s): %d cells, %d apoptotic excluded",
            os.path.basename(labels_path),
            file_scene or "?",
            file_tp if file_tp is not None else "?",
            len(per_file_preds),
            len(excluded_cell_ids),
        )
        if not per_file_preds:
            # Predictions are loaded but the scene/timepoint parsed from this
            # TIFF matched zero rows. Rather than silently emitting NaN
            # mitotic_count and skipping the apoptotic exclusion, surface the
            # mismatch so the user can see WHY nothing got classified.
            sample_scenes = sorted({s for (s, _t, _oid) in predictions.keys() if s})[:5]
            sample_tps = sorted({t for (_s, t, _oid) in predictions.keys() if t is not None})[:5]
            logger.warning(
                "No predictions matched %s (parsed scene=%r, timepoint=%r). "
                "Predictions CSV has sample scene_ids=%s, timepoints=%s. "
                "mitotic_count/fraction will be NaN and apoptotic cells will "
                "not be excluded for this file.",
                os.path.basename(labels_path),
                file_scene,
                file_tp,
                sample_scenes or "(none)",
                sample_tps or "(none)",
            )

    # Split the input into (colony CCs, optional per-cell instance mask,
    # optional pre-exclusion binary union for lumen detection).
    # Binary inputs yield colony labels only; multi-label Cellpose inputs
    # preserve the cell instance IDs for the multilayering classification.
    colony_labels, cell_mask, lumen_reference_union = _split_cells_and_colonies(
        raw,
        source_path=labels_path,
        outdir=outdir,
        min_colony_voxels=min_colony_voxels,
        opening_radius=opening_radius,
        fill_holes_2d=fill_holes_2d,
        max_hole_area=max_gap_area,
        excluded_cell_ids=excluded_cell_ids or None,
        spacing=sp,
    )
    del raw  # free original volume — colony_labels and cell_mask are derived
    if cell_mask is not None and not classify_cells_by_interface:
        logger.info(
            "Multi-label input provided but classify_cells_by_interface=False; skipping per-cell classification for %s",
            labels_path,
        )
        cell_mask = None

    # Bring the tiny label-id list back to host for the Python for-loop.
    label_ids_host = asnumpy(xp.unique(colony_labels))
    label_ids_host = label_ids_host[label_ids_host >= labels_min]
    if labels_max is not None:
        label_ids_host = label_ids_host[label_ids_host <= labels_max]
    label_ids = [int(x) for x in label_ids_host if int(x) != 0]

    # Pre-filter by colony volume BEFORE the expensive per-label thickness
    # computation.  Uses a single vectorized bincount to measure all colony
    # sizes in one pass — avoids running DT / ray-binning on tiny debris.
    if min_colony_volume_um3 > 0 and label_ids:
        flat = asnumpy(colony_labels).ravel()
        sizes = np.bincount(flat, minlength=max(label_ids) + 1)
        n_before = len(label_ids)
        label_ids = [lid for lid in label_ids if float(sizes[lid]) * vox_um3 >= min_colony_volume_um3]
        logger.info(
            "Min colony volume filter (%.0f µm³): %d → %d colonies",
            min_colony_volume_um3,
            n_before,
            len(label_ids),
        )

    if exclude_edge_colonies and label_ids:
        edge_ids = _find_edge_touching_labels(colony_labels)
        n_before = len(label_ids)
        label_ids = [lid for lid in label_ids if lid not in edge_ids]
        logger.info(
            "Edge-touching colony filter: %d → %d colonies (removed %d touching FOV)",
            n_before,
            len(label_ids),
            n_before - len(label_ids),
        )

    logger.info("%s: %d colony labels (excluding 0)", labels_path, len(label_ids))

    rows: list[dict[str, Any]] = []
    os.makedirs(outdir, exist_ok=True)
    base = _safe_basename(labels_path)
    png_dir = os.path.join(outdir, "per_label", base) if plot_opts.any_enabled else None
    if png_dir is not None:
        os.makedirs(png_dir, exist_ok=True)

    # Per-cell rows across all colonies in this file (only populated when
    # cell_mask is not None). Each row carries the owning colony_id so the
    # CSV lets you regroup cells by their colony easily.
    all_cell_rows: list[dict[str, Any]] = []

    for lid in label_ids:
        try:
            m = _compute_metrics_for_label(
                lid,
                colony_labels,
                sp,
                n_theta=theta,
                n_phi=phi,
                save_png_dir=png_dir,
                cell_volumes=cell_volumes,
                plot_opts=plot_opts,
                cell_mask=cell_mask,
                min_cell_contact_voxels=min_cell_contact_voxels,
                max_gap_area=max_gap_area,
                predictions=per_file_preds or None,
                mitotic_classes=mitotic_classes,
                lumen_reference_mask=lumen_reference_union,
                cap_open_z_for_lumen=cap_open_z_for_lumen,
            )
            if m:
                cell_rows = m.pop("_cell_rows", [])
                for cr in cell_rows:
                    cr_with_colony = {"colony_id": int(lid), **cr}
                    all_cell_rows.append(cr_with_colony)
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

    # Per-cell classification CSV is written only when a multi-label input
    # supplied cell instance labels (otherwise there is nothing to write).
    cell_csv_path: str | None = None
    if all_cell_rows:
        cell_csv_path = os.path.join(outdir, f"{base}_cell_interface_classification.csv")
        cell_keys = sorted(all_cell_rows[0].keys())
        with open(cell_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cell_keys)
            writer.writeheader()
            writer.writerows(all_cell_rows)
        logger.info(
            "Wrote per-cell interface classification for %d cells to %s",
            len(all_cell_rows),
            cell_csv_path,
        )

    if save_classification_tif:
        try:
            _save_classification_volume(
                colony_labels,
                outdir,
                base,
                max_gap_area=max_gap_area,
                spacing=sp,
                lumen_reference_union=lumen_reference_union,
                cap_open_z_for_lumen=cap_open_z_for_lumen,
            )
        except Exception as exc:
            logger.warning("Failed to save classification TIFF for %s: %s", labels_path, exc)

    # Cell interface classification mask: each cell painted by its class.
    #   0=background, 1=basal_only, 2=apical_only, 3=both, 4=neither
    if all_cell_rows and cell_mask is not None:
        try:
            _save_cell_interface_mask(cell_mask, all_cell_rows, outdir, base, spacing=sp)
        except Exception as exc:
            logger.warning("Failed to save cell interface mask for %s: %s", labels_path, exc)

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
                "thickness_method": "surface_normal",
                "plot_options": {
                    "surface_normal_heatmap": plot_opts.surface_normal_heatmap,
                    "theta_profile": plot_opts.theta_profile,
                    "radial_heatmap": plot_opts.radial_heatmap,
                    "npy_arrays": plot_opts.npy_arrays,
                },
                "classification_tif_saved": bool(save_classification_tif),
                "per_cell_classification": {
                    "enabled": bool(cell_mask is not None),
                    "n_cells_classified": len(all_cell_rows),
                    "csv": cell_csv_path,
                    "min_contact_voxels": int(min_cell_contact_voxels),
                },
                "array_backend": backend_label,
            },
            f,
            indent=2,
        )

    # Drop the big file-level arrays before returning so the cupy pool
    # can reclaim them before the next file's upload. Keep this
    # cleanup strictly local to the worker thread's device — any
    # cross-thread / process-wide cupy API (set_allocator, deviceReset)
    # races with the concurrent worker on the other GPU and has
    # historically hung the whole batch after one scene.
    try:
        del colony_labels, cell_mask, lumen_reference_union
    except Exception:
        pass
    import gc  # noqa: PLC0415

    gc.collect()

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
    plot_opts: PlotOptions,
    save_classification_tif: bool,
    cells_csv: str | None,
    time_regex: str | None,
    workers: int,
    classify_cells_by_interface: bool = True,
    min_cell_contact_voxels: int = 1,
    use_gpu: str | bool = "auto",
    min_colony_volume_um3: float = 0,
    opening_radius: int = 0,
    fill_holes_2d: bool = False,
    channel_filter: str = "",
    scene_filter: list[str] | None = None,
    max_gap_area_um2: float = 10.0,
    predictions: dict[tuple[str, int | None, int], str] | None = None,
    mitotic_classes: set[str] | None = None,
    apoptotic_classes: set[str] | None = None,
    cap_open_z_for_lumen: bool = False,
    exclude_edge_colonies: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    import glob as _glob

    def _tiff_only(file_paths: list[str]) -> list[str]:
        return [p for p in file_paths if os.path.splitext(p)[1].lower() in {".tif", ".tiff"}]

    os.makedirs(outdir, exist_ok=True)

    def _find_files(pattern: str, directory: str) -> list[str]:
        """Try flat glob first, then recursive to handle scene subfolders."""
        found = _tiff_only(sorted(_glob.glob(os.path.join(directory, pattern))))
        if not found:
            found = _tiff_only(sorted(_glob.glob(os.path.join(directory, "**", pattern), recursive=True)))
        return found

    paths: list[str] = []
    if glob_pattern:
        paths = _find_files(glob_pattern, in_dir)
    if not paths:
        # Try known pipeline patterns before giving up.
        for alt_glob in _KNOWN_MASK_GLOBS:
            if alt_glob != glob_pattern:
                paths = _find_files(alt_glob, in_dir)
                if paths:
                    logger.info(
                        "No files matched '%s'; using %s instead",
                        glob_pattern or "(empty)",
                        alt_glob,
                    )
                    break
        if not paths:
            raise FileNotFoundError(f"No files matched {glob_pattern or _KNOWN_MASK_GLOBS} in {in_dir}")

    if channel_filter:
        before = len(paths)
        paths = [p for p in paths if channel_filter in os.path.basename(p)]
        if before != len(paths):
            logger.info("Channel filter '%s': %d → %d files", channel_filter, before, len(paths))
        if not paths:
            raise FileNotFoundError(f"Channel filter '{channel_filter}' removed all {before} files in {in_dir}")

    if scene_filter is not None:
        before = len(paths)
        paths = [p for p in paths if any(sf in os.path.basename(p) for sf in scene_filter)]
        if before != len(paths):
            logger.info("Scene filter %s: %d → %d files", scene_filter, before, len(paths))
        if not paths:
            raise FileNotFoundError(f"Scene filter removed all {before} files in {in_dir}")

    # Resolve the backend once at batch level so the log message is printed
    # once and we can pick the right executor.
    _, _, backend_label = _resolve_backend(use_gpu)
    on_gpu = backend_label == "cupy"

    # Detect available GPUs and assign files round-robin across devices.
    # Two env-var overrides let the user sidestep the WDDM-display-GPU
    # memory-leak / TDR hang observed on multi-GPU workstations:
    #   BFS2_SPHEROID_SINGLE_GPU=1   → force sequential single-GPU mode
    #   BFS2_SPHEROID_GPU_DEVICES=1  → comma-separated allowed device IDs
    n_gpus = 1
    allowed_devices: list[int] | None = None
    if on_gpu:
        try:
            import cupy as _cp

            n_gpus = _cp.cuda.runtime.getDeviceCount()
        except Exception:
            n_gpus = 1

        if os.environ.get("BFS2_SPHEROID_SINGLE_GPU", "").strip() == "1":
            n_gpus = 1
            logger.info("BFS2_SPHEROID_SINGLE_GPU=1 → forcing sequential single-GPU mode")
        gpu_devices_env = os.environ.get("BFS2_SPHEROID_GPU_DEVICES", "").strip()
        if gpu_devices_env:
            try:
                allowed_devices = [int(x) for x in gpu_devices_env.split(",") if x.strip() != ""]
                n_gpus = len(allowed_devices)
                logger.info(
                    "BFS2_SPHEROID_GPU_DEVICES=%s → restricting to %d device(s): %s",
                    gpu_devices_env,
                    n_gpus,
                    allowed_devices,
                )
            except Exception as exc:
                logger.warning("Ignoring BFS2_SPHEROID_GPU_DEVICES=%s: %s", gpu_devices_env, exc)
                allowed_devices = None

    logger.info(
        "Found %d files. Writing to: %s (backend=%s, %d GPU(s))",
        len(paths),
        outdir,
        backend_label,
        n_gpus,
    )

    # Report each device's pre-run memory footprint so the user can see
    # whether a zombie python process from a prior force-killed run is
    # holding GPU memory before our batch even starts.
    if on_gpu:
        try:
            import cupy as _cp

            for dev in allowed_devices if allowed_devices else range(n_gpus):
                with _cp.cuda.Device(dev):
                    free_b, total_b = _cp.cuda.runtime.memGetInfo()
                    used_mb = (total_b - free_b) / (1024**2)
                    total_mb = total_b / (1024**2)
                    if used_mb > 1024:
                        logger.warning(
                            "GPU%d has %.0f/%.0f MB already in use before this "
                            "run — a previous force-killed python process is "
                            "likely leaking. Kill stale python PIDs via "
                            "`taskkill /F /IM python.exe` to free it.",
                            dev,
                            used_mb,
                            total_mb,
                        )
                    else:
                        logger.info(
                            "GPU%d baseline: %.0f/%.0f MB in use",
                            dev,
                            used_mb,
                            total_mb,
                        )
        except Exception as exc:
            logger.debug("GPU baseline check skipped: %s", exc)
    args_list = [
        (
            p,
            outdir,
            spacing,
            theta,
            phi,
            labels_min,
            labels_max,
            plot_opts,
            save_classification_tif,
            True,
            cells_csv,
            time_regex,
            classify_cells_by_interface,
            min_cell_contact_voxels,
            use_gpu,
            min_colony_volume_um3,
            opening_radius,
            fill_holes_2d,
            max_gap_area_um2,
            predictions,
            mitotic_classes,
            apoptotic_classes,
            cap_open_z_for_lumen,
            exclude_edge_colonies,
        )
        for p in paths
    ]

    all_rows: list[dict[str, Any]] = []
    combined_csv = os.path.join(outdir, "spheroid_metrics_all.csv")

    def _flush_combined_csv() -> None:
        if not all_rows:
            return
        keys = sorted({k for r in all_rows for k in r.keys()})
        with open(combined_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_rows)

    # No-progress timeout (seconds). If no future completes within this
    # window the batch abandons the pending files, flushes what it has,
    # and returns — otherwise a single hung worker deadlocks the whole run.
    no_progress_timeout_s = float(os.environ.get("BFS2_SPHEROID_BATCH_TIMEOUT_S", "600"))

    def _drain_with_timeout(futs: list[Any], fut_to_path: dict[Any, str]) -> None:
        from concurrent.futures import FIRST_COMPLETED, wait

        pending = set(futs)
        done_count = 0
        while pending:
            done, pending = wait(
                pending,
                timeout=no_progress_timeout_s,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                stuck = [fut_to_path.get(f, "?") for f in pending]
                logger.error(
                    "No progress for %.0fs; abandoning %d pending file(s): %s. Partial combined CSV written to %s.",
                    no_progress_timeout_s,
                    len(pending),
                    stuck[:5] + (["..."] if len(stuck) > 5 else []),
                    combined_csv,
                )
                # Cancel any pending futures so executor shutdown doesn't
                # block on them.
                for fut in pending:
                    fut.cancel()
                break
            for fut in done:
                done_count += 1
                try:
                    csv_path, rows = fut.result()
                    logger.info("[%d/%d] Done: %s", done_count, len(paths), csv_path)
                    all_rows.extend(rows)
                    _flush_combined_csv()
                except Exception as e:
                    warnings.warn(f"One file failed in pool: {e}", stacklevel=2)

    if workers and workers > 1:
        if on_gpu:
            import threading
            from concurrent.futures import ThreadPoolExecutor

            class _DaemonThreadPoolExecutor(ThreadPoolExecutor):
                """ThreadPoolExecutor whose worker threads are daemon=True at
                creation time. Setting daemon on an already-started thread
                raises RuntimeError, so we temporarily monkey-patch
                ``threading.Thread`` during the upstream spawn so every new
                thread starts as a daemon."""

                def _adjust_thread_count(self) -> None:  # type: ignore[override]
                    original_thread_cls = threading.Thread

                    class _DaemonThread(original_thread_cls):  # type: ignore[misc, valid-type]
                        def __init__(self, *args: Any, **kwargs: Any) -> None:
                            kwargs["daemon"] = True
                            super().__init__(*args, **kwargs)

                    threading.Thread = _DaemonThread  # type: ignore[misc]
                    try:
                        super()._adjust_thread_count()
                    finally:
                        threading.Thread = original_thread_cls  # type: ignore[misc]

            if n_gpus > 1:
                # Multi-GPU: 1 file per GPU at a time to avoid OOM.
                # Large 3D volumes (e.g. 305×2048×2048) expand to many
                # derived arrays during processing; running >1 concurrently
                # per device easily exhausts GPU memory.
                logger.info(
                    "Multi-GPU: %d devices × 1 file each (%d files)",
                    n_gpus,
                    len(paths),
                )

                def _run_on_device(device_id: int, args: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
                    with _cp.cuda.Device(device_id):
                        try:
                            return _process_file(*args)
                        finally:
                            # One-shot per-file cleanup on THIS worker's
                            # device only — safe because the other worker
                            # is on a different device and cupy's default
                            # memory pool is per-device. We synchronize
                            # first so pending kernels release their
                            # workspace blocks before free_all_blocks.
                            try:
                                _cp.cuda.Device(device_id).synchronize()
                            except Exception as exc:
                                logger.debug("dev %d sync skipped: %s", device_id, exc)
                            import gc  # noqa: PLC0415

                            gc.collect()
                            pool = _cp.get_default_memory_pool()
                            try:
                                before_mb = pool.used_bytes() / (1024**2)
                                total_before_mb = pool.total_bytes() / (1024**2)
                                pool.free_all_blocks()
                                after_mb = pool.used_bytes() / (1024**2)
                                total_after_mb = pool.total_bytes() / (1024**2)
                                try:
                                    free_b, total_b = _cp.cuda.runtime.memGetInfo()
                                    dev_mb = (total_b - free_b) / (1024**2)
                                except Exception:
                                    dev_mb = -1.0
                                logger.info(
                                    "GPU%d pool: used %.0f→%.0f MB, total %.0f→%.0f MB, device %.0f MB",
                                    device_id,
                                    before_mb,
                                    after_mb,
                                    total_before_mb,
                                    total_after_mb,
                                    dev_mb,
                                )
                            except Exception as exc:
                                logger.warning("GPU%d cleanup failed: %s", device_id, exc)

                # Partition files across GPUs round-robin. When the
                # user set BFS2_SPHEROID_GPU_DEVICES we use the allow
                # list; otherwise all detected devices 0..n_gpus-1.
                device_ids = allowed_devices if allowed_devices else list(range(n_gpus))
                gpu_buckets: list[list[tuple[int, tuple[Any, ...]]]] = [[] for _ in device_ids]
                for idx, a in enumerate(args_list):
                    gpu_buckets[idx % len(device_ids)].append((idx, a))

                futs: list[Any] = []
                fut_to_path: dict[Any, str] = {}
                executors = []
                # Use _DaemonThreadPoolExecutor so worker threads are daemon
                # at creation time — without this the Streamlit process
                # refuses to exit until every pending file on a hung GPU
                # kernel has "finished", which it never does if a cupy
                # kernel is stuck on a WDDM device. Setting ``daemon`` on
                # already-started threads would raise RuntimeError.
                for bucket_idx, dev_id in enumerate(device_ids):
                    ex = _DaemonThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=f"spheroid-gpu{dev_id}",
                    )
                    executors.append(ex)
                    for _orig_idx, a in gpu_buckets[bucket_idx]:
                        fut = ex.submit(_run_on_device, dev_id, a)
                        futs.append(fut)
                        fut_to_path[fut] = a[0]

                _drain_with_timeout(futs, fut_to_path)
                for ex in executors:
                    ex.shutdown(wait=False)
            else:
                # Single GPU: process one file at a time, free memory between.
                logger.info("Using sequential GPU processing (1 file at a time)")
                for i, a in enumerate(args_list, 1):
                    csv_path: str | None = None
                    rows: list[dict[str, Any]] = []
                    try:
                        csv_path, rows = _process_file(*a)
                    finally:
                        try:
                            _cp.get_default_memory_pool().free_all_blocks()
                        except Exception as exc:
                            logger.warning("free_all_blocks failed: %s", exc)
                    if csv_path is None:
                        continue
                    logger.info("[%d/%d] Done: %s", i, len(paths), csv_path)
                    all_rows.extend(rows)
                    _flush_combined_csv()
        else:
            from concurrent.futures import ProcessPoolExecutor

            logger.info("Using multiprocessing with %d workers", workers)
            # Avoid the ``with`` context manager: it forces
            # ``shutdown(wait=True)`` on exit, which hangs when
            # ``_drain_with_timeout`` abandoned futures on a stuck worker.
            ex = ProcessPoolExecutor(max_workers=workers)
            try:
                futs = []
                fut_to_path: dict[Any, str] = {}
                for a in args_list:
                    fut = ex.submit(_process_file_mp, a)
                    futs.append(fut)
                    fut_to_path[fut] = a[0]
                _drain_with_timeout(futs, fut_to_path)
            finally:
                ex.shutdown(wait=False)
    else:
        for i, a in enumerate(args_list, 1):
            csv_path, rows = _process_file(*a)
            logger.info("[%d/%d] Done: %s", i, len(paths), csv_path)
            all_rows.extend(rows)
            _flush_combined_csv()

    _flush_combined_csv()
    logger.info("Combined CSV -> %s", combined_csv)
    return combined_csv, all_rows
