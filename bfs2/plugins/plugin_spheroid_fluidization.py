"""
BFS2 Plugin: Spheroid Fluidization Metrics.

Quantifies tissue "fluidization" for cells migrating within a 3D epithelium
(round acinar spheroid). Ingests tracking JSON and optional 3D labeled masks
for nuclei and cells. Computes kinematic, collective, rearrangement, and
glassy metrics with visualization.

Metrics computed:
    - **MSD / Cage-relative MSD**: Mean squared displacement with log-log
      power-law exponent alpha (sub/super-diffusive classification).
    - **Non-Gaussian parameter alpha2**: Van Hove tail deviation from Gaussian.
    - **Velocity autocorrelation**: Temporal persistence of velocity.
    - **Spatial velocity correlation**: Cvv(r) with correlation length xi_v.
    - **Polarization**: Collective alignment order parameter over time.
    - **T1-like neighbor exchange rate**: Topological rearrangement frequency.
    - **Self-overlap Q(a, dt)**: Glassy dynamics order parameter.
    - **Four-point susceptibility chi4**: Dynamic heterogeneity measure.
    - **Shape index** (optional): From cell masks if provided.

The internal kernels are vectorized over (track, time, lag) and dispatch on
the configured array backend. With ``use_gpu="on"`` and CuPy installed they
run on the GPU; otherwise they fall back to NumPy. Pandas, scipy, matplotlib,
tifffile and skimage operations stay on CPU and convert at the boundary
via ``asnumpy``.

Naming convention:
    - File: ``plugin_spheroid_fluidization.py``
    - Class: ``SpheroidFluidizationPlugin``
    - Name: ``"Spheroid Fluidization Metrics"``
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bfs2.plugins._fluidization_kernels import (
    cell_axes_from_label,
    crossing_lag,
    d_eff_from_msd,
    fs_curve,
    g4_curve_and_xi,
    local_density_per_time,
    neighbour_survival_curve,
    nematic_order_from_axes,
    pair_correlation_per_time,
    persistence_from_vac,
    shape_index_summary,
    steinhardt_ql_per_cell,
    tau_cage_from_msd,
    van_hove_histogram,
    velocity_gradient_per_cell,
)
from bfs2.plugins._fluidization_metrics_registry import METRIC_DEFINITIONS
from bfs2.plugins._naming import ensure_channel_token, resolve_nuclei_channel_filter
from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget
from bfs2.utils.xp import (
    HAS_CUPY,
    asnumpy,
    get_array_module,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backend resolver (mirrors plugin_spheroid_thickness._resolve_backend)
# ---------------------------------------------------------------------------


def _resolve_backend(use_gpu: str | bool) -> tuple[Any, str]:
    """Resolve the ``use_gpu`` widget value into ``(xp, label)``.

    Accepted values:
        - "auto" (default) -> GPU if CuPy is installed, else CPU.
        - "on" / "gpu" / "cupy" / True -> GPU; falls back to CPU with a
          warning if CuPy is unavailable.
        - "off" / "cpu" / "numpy" / False -> CPU.

    Returns ``(xp, backend_label)`` where ``xp`` is numpy or cupy and
    ``backend_label`` is ``"numpy"`` or ``"cupy"``.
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
            return xp, "cupy"
        except ImportError as exc:
            logger.warning(
                "Requested GPU backend but CuPy unavailable (%s); using numpy",
                exc,
            )
    return np, "numpy"


# Round-robin cursor for assigning successive plugin runs to GPU devices.
_GPU_RR_STATE = {"i": 0}


def _select_gpu_device(gpu_devices: str, on_gpu: bool) -> int | None:
    """Resolve the ``gpu_devices`` widget value to ONE device for this run.

    Returns ``None`` on CPU or when no GPU is available (``bind_gpu_device``
    then no-ops). A single fluidization analysis is a sequential kernel chain on
    arrays resident on one device, so it cannot be split across GPUs; when
    multiple devices are configured, successive calls round-robin across them so
    back-to-back runs / multiple selected plugins spread over the GPUs.
    """
    if not on_gpu:
        return None
    try:
        from bfs2.utils.gpu_scheduler import resolve_gpu_devices

        devices = resolve_gpu_devices(gpu_devices, fallback=0, use_gpu=True)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("GPU device resolution failed (%s); using default device", exc)
        return None
    if not devices:
        return None
    i = _GPU_RR_STATE["i"]
    _GPU_RR_STATE["i"] = i + 1
    return int(devices[i % len(devices)])


def _free_gpu_pools(backend_label: str) -> None:
    """Return CuPy's pooled device + pinned memory to the driver after a run.

    CuPy caches every freed allocation in its memory pool, so without this the
    GPU stays pinned at the run's high-water mark even after all arrays are gone
    (the user sees the device stuck at max in ``nvidia-smi``). Mirrors the
    cleanup the segmentation / features pipelines already do. No-op on the numpy
    backend or when CuPy is unavailable.
    """
    if backend_label != "cupy":
        return
    try:
        import cupy as cp  # pragma: no cover - GPU-only path

        cp.get_default_memory_pool().free_all_blocks()  # pragma: no cover - GPU-only path
        cp.get_default_pinned_memory_pool().free_all_blocks()  # pragma: no cover - GPU-only path
    except Exception as exc:  # pragma: no cover - GPU-only path
        logger.debug("CuPy memory-pool cleanup skipped: %s", exc)


class SpheroidFluidizationPlugin(BFS2Plugin):
    """Quantify tissue fluidization in 3D spheroid timelapse data.

    Reads tracking JSON, applies voxel scaling to obtain micrometer
    coordinates, removes rigid-body drift, decomposes into radial and
    tangential components, and computes a standardized panel of kinematic,
    collective, rearrangement, and glassy dynamics metrics.
    """

    name = "Spheroid Fluidization Metrics"
    output_slug = "spheroid_fluidization"
    description = (
        "Compute a comprehensive panel of tissue-fluidization metrics from "
        "tracked 3D spheroid data: kinematics (MSD, alpha, D_eff, tau_cage, "
        "persistence), glassy dynamics (F_s, tau_alpha, Van Hove, alpha2, "
        "Q, chi4, xi_4), collective motion (vac, Cvv, polarization), "
        "rearrangement (T1 rate, neighbour survival), velocity gradient "
        "(strain rate, vorticity, divergence), structure (g(r), Steinhardt "
        "Q_4/Q_6, local density), and vertex/shape physics (shape index "
        "with p_0 jamming classification, aspect ratio, nematic order S). "
        "See the in-app Metric Reference panel for formulas and citations."
    )
    version = "3.0.0"
    author = "BFS2 Team"

    # Renders the in-app "Metric Reference" expander
    # (bfs2/ui/streamlit_app/pages/postprocessing.py:2048).
    metric_definitions = METRIC_DEFINITIONS

    def get_widgets(self) -> list[PluginWidget]:
        """Declarative widget set rendered by the Streamlit postprocessing page.

        Includes inputs (tracking JSON, optional cell-mask globs), voxel
        scaling, sphere-fit + drift-removal options, optional reference-
        track resolver, output and plot toggles, and the streamline-video
        format checkboxes.
        """
        return [
            PluginWidget(
                key="tracks_json",
                label="Tracking JSON",
                widget_type="selectbox",
                default="",
                options=[],
                help=(
                    "Auto-discovered tracking_data.json file(s) under the "
                    "project's tracked/ outputs. Pick the scene to analyse; the "
                    "most recent is selected by default."
                ),
            ),
            PluginWidget(
                key="timepoint_range",
                label="Timepoint range",
                widget_type="range_slider",
                default=(0, 1),
                min_value=0,
                max_value=1,
                step=1,
                help=(
                    "First and last timepoints to include (inclusive). Auto-"
                    "detected from the selected tracking JSON as the full "
                    "timelapse; drag the handles to analyse a sub-range."
                ),
            ),
            PluginWidget(
                key="voxel_size_z",
                label="Voxel Size Z (um)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                step=0.001,
                format="%.3f",
                help="Z voxel spacing in micrometers",
            ),
            PluginWidget(
                key="voxel_size_y",
                label="Voxel Size Y (um)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                step=0.001,
                format="%.3f",
                help="Y voxel spacing in micrometers",
            ),
            PluginWidget(
                key="voxel_size_x",
                label="Voxel Size X (um)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                step=0.001,
                format="%.3f",
                help="X voxel spacing in micrometers",
            ),
            PluginWidget(
                key="frame_interval_min",
                label="Timelapse Interval (min)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=1440.0,
                step=0.1,
                help=(
                    "Minutes between consecutive timepoints. Velocities are "
                    "divided by this so v/vr/vt come out in um/min. Leave at "
                    "1.0 for um/frame."
                ),
            ),
            PluginWidget(
                key="k_neighbors",
                label="K Neighbors",
                widget_type="number_input",
                default=8,
                min_value=2,
                max_value=50,
                step=1,
                help="Number of nearest neighbors for neighbor graph",
            ),
            PluginWidget(
                key="a_fraction",
                label="Cage Length Fraction",
                widget_type="slider",
                default=0.3,
                min_value=0.05,
                max_value=1.0,
                step=0.05,
                help="Fraction of median NN distance for overlap parameter a",
            ),
            PluginWidget(
                key="use_gpu",
                label="Array backend",
                widget_type="selectbox",
                default="auto",
                options=["auto", "on", "off"],
                help=(
                    "Which array backend to use for vectorized metric "
                    "kernels (MSD, autocorrelation, kNN, etc.). 'auto' uses "
                    "GPU (cupy) when available, otherwise CPU (numpy). 'on' "
                    "forces GPU (falls back with a warning if CuPy isn't "
                    "installed). 'off' forces CPU."
                ),
            ),
            PluginWidget(
                key="gpu_devices",
                label="GPU device(s)",
                widget_type="gpu_multiselect",
                default="auto",
                help=(
                    "Which GPU(s) to use (defaults to all detected). A single "
                    "analysis is a sequential kernel chain and runs on ONE "
                    "device; when several devices are selected, successive runs "
                    "/ multiple selected plugins are assigned round-robin across "
                    "them. Ignored on the CPU backend."
                ),
            ),
            PluginWidget(
                key="metrics_to_compute",
                label="Metric families to compute",
                widget_type="multiselect",
                default=[
                    "kinematics",
                    "glassy_dynamics",
                    "collective_motion",
                    "rearrangement",
                    "velocity_gradient",
                    "structural",
                    "shape",
                    "spherical",
                    "diagnostics",
                ],
                options=[
                    "kinematics",
                    "glassy_dynamics",
                    "collective_motion",
                    "rearrangement",
                    "velocity_gradient",
                    "structural",
                    "shape",
                    "spherical",
                    "diagnostics",
                ],
                help=(
                    "Disable expensive families to speed up iteration. "
                    "'shape' requires cell mask TIFFs; 'spherical' computes "
                    "geodesic-distance metrics and surface flow field; "
                    "'diagnostics' adds the cumulative-translation, drift-"
                    "fraction, and distance-to-sphere outputs."
                ),
            ),
            # --- Sphere geometry & filtering ---
            PluginWidget(
                key="fit_sphere",
                label="Fit sphere per timepoint",
                widget_type="checkbox",
                default=True,
                help=(
                    "Least-squares fit a sphere to cell centroids each "
                    "frame. Required for the geodesic / spherical metrics "
                    "and for the off-sphere outlier filter."
                ),
            ),
            PluginWidget(
                key="max_off_sphere_um",
                label="Max distance off sphere (um)",
                widget_type="number_input",
                default=10.0,
                min_value=0.0,
                max_value=1000.0,
                step=0.5,
                help=(
                    "Drop cells whose |distance to fitted sphere| exceeds "
                    "this threshold. 0 disables the filter. Logged to "
                    "outlier_filter_log.csv."
                ),
            ),
            # --- Drift removal ---
            PluginWidget(
                key="drift_removal_mode",
                label="Drift-removal mode",
                widget_type="selectbox",
                default="per_frame_mean",
                options=[
                    "per_frame_mean",
                    "rigid_body_rotation",
                    "reference_tracks",
                    "none",
                ],
                help=(
                    "How to subtract global motion before computing "
                    "dynamics. 'per_frame_mean' subtracts the centroid "
                    "of cells per frame (default). 'rigid_body_rotation' "
                    "removes the Kabsch best-fit rotation between frames. "
                    "'reference_tracks' uses the mean displacement of the "
                    "track_ids listed in 'reference_track_ids'. 'none' "
                    "leaves coordinates raw."
                ),
            ),
            PluginWidget(
                key="reference_track_ids",
                label="Reference track IDs (comma-separated)",
                widget_type="text_input",
                default="",
                help=(
                    "Used only when drift_removal_mode = "
                    "'reference_tracks'. Specify track_id values for "
                    "static fiducials (e.g. beads, debris). Their mean "
                    "displacement at each frame becomes the drift estimate. "
                    "Leave blank to auto-resolve from predictions_csv + "
                    "reference_classes below."
                ),
            ),
            PluginWidget(
                key="predictions_csv",
                label="Per-cell class predictions CSV",
                widget_type="selectbox",
                default="",
                options=[""],
                help=(
                    "Optional. Auto-discovered classifier predictions CSV(s) "
                    "under classifier_predictions/<model>/. When combined with "
                    "reference classes below, the plugin auto-resolves the "
                    "reference track_ids by joining the CSV against the "
                    "tracking JSON's (timepoint, object_id) -> track_id "
                    "mapping and selecting tracks whose dominant class matches. "
                    "Leave as the blank option to disable."
                ),
            ),
            PluginWidget(
                key="reference_classes",
                label="Reference classes",
                widget_type="multiselect",
                default=[],
                options=[],
                help=(
                    "Class labels (auto-detected from the predictions CSV, "
                    "e.g. 'apoptotic', 'debris') whose tracks should be treated "
                    "as drift references. Requires a predictions CSV; combined "
                    "with drift_removal_mode = 'reference_tracks' to subtract "
                    "the bulk motion of these (presumably non-biological) "
                    "tracks from every cell's coordinates."
                ),
            ),
            PluginWidget(
                key="vac_min_track_length",
                label="VAC minimum track length",
                widget_type="number_input",
                default=0,
                min_value=0,
                max_value=10000,
                step=1,
                help=(
                    "Minimum frames a track must span to contribute to the "
                    "filtered VAC variants. 0 disables filtering. Output "
                    "always includes both filtered and unfiltered curves."
                ),
            ),
            # --- Output & Visualization ---
            PluginWidget(
                key="output_mode",
                label="Output Mode",
                widget_type="selectbox",
                default="CSV + Graphs",
                options=["CSV Only", "CSV + Graphs"],
                help="CSV Only saves metrics; CSV + Graphs also generates figures",
            ),
            PluginWidget(
                key="figure_dpi",
                label="Figure DPI",
                widget_type="selectbox",
                default="150",
                options=["72", "150", "300"],
                help="Resolution: 72 (screen), 150 (default), 300 (publication)",
            ),
            PluginWidget(
                key="render_streamline_gif",
                label="Render streamline animation (GIF)",
                widget_type="checkbox",
                default=True,
                help=(
                    "Per-frame streamline plot of the tangent flow field, "
                    "stitched into an animated GIF. Equirectangular (lat x "
                    "lon) projection. Requires the 'spherical' metric "
                    "family to be enabled."
                ),
            ),
            PluginWidget(
                key="render_streamline_mp4",
                label="Render streamline animation (MP4)",
                widget_type="checkbox",
                default=False,
                help=(
                    "Same content as the GIF but encoded as MP4 (smaller "
                    "files for long sequences). Requires ffmpeg on PATH; "
                    "silently falls back to GIF only if ffmpeg unavailable."
                ),
            ),
            PluginWidget(
                key="render_streamline_3d",
                label="Render 3D sphere streamlines",
                widget_type="checkbox",
                default=False,
                help=(
                    "Rotating 3D sphere with tangent-flow streamlines on "
                    "its surface, saved as MP4 (or GIF fallback). Visually "
                    "striking but slower (~2-3 s per frame). Off by default."
                ),
            ),
            PluginWidget(
                key="streamline_density",
                label="Streamline density",
                widget_type="slider",
                default=1.4,
                min_value=0.5,
                max_value=4.0,
                step=0.1,
                help=(
                    "How many streamlines to seed in the GIF/MP4 and the 3D "
                    "overlay TIFs. Higher = more, denser streamlines."
                ),
            ),
            PluginWidget(
                key="arrow_stride",
                label="Vector arrow stride",
                widget_type="number_input",
                default=1,
                min_value=1,
                max_value=8,
                step=1,
                help=(
                    "Subsampling stride for the tangent-flow arrows on the 3D "
                    "sphere and arrow overlay TIFs. 1 = an arrow at every grid "
                    "point (most arrows); higher = fewer, sparser arrows."
                ),
            ),
            PluginWidget(
                key="streamline_time_window",
                label="Streamline time window (frames)",
                widget_type="number_input",
                default=1,
                min_value=1,
                max_value=99,
                step=1,
                help=(
                    "Number of timepoints pooled per animation/overlay frame "
                    "(centered). 1 = instantaneous (per-timepoint); larger = "
                    "denser, smoother streamlines (more cells per bin); a large "
                    "window approaches the time-averaged field."
                ),
            ),
            PluginWidget(
                key="magnitude_colormap",
                label="Magnitude colormap",
                widget_type="selectbox",
                default="turbo",
                options=["turbo", "viridis", "cividis", "magma", "inferno", "plasma"],
                help=(
                    "Colormap for the speed magnitude in the streamline/flow "
                    "plots and the image overlays. 'turbo' keeps low values "
                    "(e.g. 0.25 um/min) visible instead of near-black. Vorticity "
                    "always uses a diverging map."
                ),
            ),
            PluginWidget(
                key="export_overlay_tifs",
                label="Export 3D overlay TIFs (streamlines / arrows / vorticity)",
                widget_type="checkbox",
                default=False,
                help=(
                    "Rasterise the tangent flow onto the fitted shell in the "
                    "segmentation mask's voxel grid and write per-timepoint 3D "
                    "uint16 IMAGE TIFs under plugin_output/spheroid_fluidization/"
                    "images/{streamlines,flow_arrows,vorticity}/<scene>/, colour-"
                    "encoded by velocity magnitude (fixed-point nm/min) and signed "
                    "curl. These load in the Visualize tab and overlay with the "
                    "track masks. Requires nuclei or cell masks."
                ),
            ),
            PluginWidget(
                key="overlay_thickness",
                label="Overlay line thickness (voxels)",
                widget_type="number_input",
                default=1,
                min_value=0,
                max_value=5,
                step=1,
                help=(
                    "Dilation radius for the streamline / arrow overlay TIFs so "
                    "the curves are visible tubes rather than 1-voxel lines. "
                    "0 = no thickening."
                ),
            ),
        ]

    def get_widgets_for_render(self, project_root: Path | None = None) -> list[PluginWidget]:
        """Seed every auto-discoverable widget from the project on disk.

        - ``tracks_json``: a selectbox of every ``tracking_data.json`` found
          under ``tracked/`` (project-relative), defaulting to the most recent.
        - ``timepoint_range``: min/max/default taken from the full timelapse of
          the default tracking JSON.
        - voxel spacing / frame interval: read from
          ``processing_parameters.csv`` (``voxel_size_xy_um`` / ``_z_um``).
        - ``predictions_csv``: a selectbox of classifier prediction CSVs under
          ``classifier_predictions/<model>/``.
        - ``reference_classes``: the class names discovered across those CSVs.

        Scientists therefore never re-type acquisition metadata or hunt for the
        per-scene JSON / predictions path.
        """
        widgets = self.get_widgets()
        if project_root is None:
            return widgets
        project_root = Path(project_root)

        overrides: dict[str, float] = {}
        csv_path = _find_processing_params_csv(project_root)
        if csv_path is not None:
            from bfs2.config.params_io import load_params_csv

            overrides = _csv_seed_overrides(load_params_csv(csv_path))

        track_options = _discover_tracking_json_options(project_root / "tracked", project_root)
        default_track_rel = track_options[0] if track_options else ""
        default_track_abs = (project_root / default_track_rel) if default_track_rel else None
        t_min, t_max = _scan_timepoint_range(default_track_abs) if default_track_abs else (0, 1)

        pred_options = _discover_predictions_csv_options(project_root)
        class_options = _discover_prediction_classes([project_root / rel for rel in pred_options if rel])

        for widget in widgets:
            if widget.key in overrides:
                widget.default = overrides[widget.key]
                widget.help = f"{widget.help} (auto-seeded from processing_parameters.csv: {overrides[widget.key]:g})"
            elif widget.key == "tracks_json":
                widget.options = track_options
                widget.default = default_track_rel
                if default_track_rel:
                    widget.help = (
                        f"{widget.help} (auto-detected {len(track_options)} file(s); default: {default_track_rel})"
                    )
            elif widget.key == "timepoint_range":
                widget.min_value = t_min
                widget.max_value = t_max
                widget.default = (t_min, t_max)
                widget.help = f"{widget.help} (detected timepoints {t_min}-{t_max})"
            elif widget.key == "predictions_csv":
                widget.options = [""] + pred_options
                widget.default = ""
            elif widget.key == "reference_classes":
                widget.options = class_options
        return widgets

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        """Validate the tracking JSON, auto-detecting from tracked/ when blank."""
        if params.get("tracks_json", "").strip():
            return None
        tracked = input_images.get("tracked")
        if tracked is not None and _discover_tracking_json(Path(tracked)) is not None:
            return None
        return (
            "No tracking_data.json could be auto-detected under tracked/. Run "
            "the Tracking stage first so a tracking JSON exists to analyse."
        )

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        """Entry point invoked by the Streamlit / CLI runner.

        Resolves widget params, fits the per-frame sphere, applies the
        chosen drift-removal mode, dispatches to ``_run_fluidization_analysis``
        for the metric panel, and finally generates plots / videos / report.
        Returns a ``PluginResult`` with the summary, all output paths, and
        the array-backend label used.
        """
        tracks_str = params.get("tracks_json", "").strip()
        if tracks_str:
            tracks_path = _resolve_path(tracks_str, project_root)
            if not tracks_path.exists():
                return PluginResult(
                    success=False,
                    error_message=f"Tracking JSON not found: {tracks_path}",
                )
            tracks_path = _resolve_tracks_json(tracks_path)
            if tracks_path.is_dir():
                return PluginResult(
                    success=False,
                    error_message=(
                        f"No tracking_data.json found under directory: {tracks_path}. "
                        f"Point 'Tracking JSON' at the tracking_data.json file or a "
                        f"scene output directory that contains one."
                    ),
                )
        else:
            # Blank field: auto-detect from the project's tracked/ outputs.
            tracked_root = Path(input_images.get("tracked", project_root / "tracked"))
            discovered = _discover_tracking_json(tracked_root)
            if discovered is None:
                return PluginResult(
                    success=False,
                    error_message=(
                        f"No tracking_data.json found under {tracked_root}. Set 'Tracking JSON' explicitly."
                    ),
                )
            tracks_path = discovered
            logger.info("Auto-detected tracking JSON: %s", tracks_path)

        # Masks are auto-discovered from the tracked scene folder next to the
        # tracking JSON. Cell label ids equal nuclei label ids (assigned at the
        # segmentation step), so the single tracked label-mask set serves both
        # the nuclei-count and cell-shape readouts.
        mask_dir, mask_template = _discover_mask_dir_and_template(tracks_path)
        nuclei_dir = mask_dir
        nuclei_template = mask_template
        cells_dir = mask_dir
        cells_template = mask_template
        if mask_dir is not None:
            logger.info("Auto-discovered tracked masks: %s (template %s)", mask_dir, mask_template)

        # Timepoint range: prefer the range_slider value, falling back to the
        # legacy t_start / t_end params for older saved configs.
        tp_range = _parse_timepoint_range(params.get("timepoint_range"))
        if tp_range is not None:
            t_start, t_end = tp_range
        else:
            t_start = int(params.get("t_start", 1))
            t_end = int(params.get("t_end", 0))
        k_neighbors = int(params.get("k_neighbors", 8))
        a_fraction = float(params.get("a_fraction", 0.3))
        voxel_zyx = (
            float(params.get("voxel_size_z", 1.0)),
            float(params.get("voxel_size_y", 1.0)),
            float(params.get("voxel_size_x", 1.0)),
        )
        frame_interval_min = float(params.get("frame_interval_min", 1.0))
        use_gpu_value = str(params.get("use_gpu", "auto")).strip().lower() or "auto"
        xp, backend_label = _resolve_backend(use_gpu_value)
        gpu_device = _select_gpu_device(
            str(params.get("gpu_devices", "auto")).strip() or "auto",
            backend_label == "cupy",
        )
        logger.info(
            "Spheroid fluidization running on %s backend (use_gpu=%s, gpu_device=%s)",
            backend_label,
            use_gpu_value,
            gpu_device,
        )

        # Default = all families enabled.
        all_families = {
            "kinematics",
            "glassy_dynamics",
            "collective_motion",
            "rearrangement",
            "velocity_gradient",
            "structural",
            "shape",
            "spherical",
            "diagnostics",
        }
        requested = params.get("metrics_to_compute", list(all_families))
        if isinstance(requested, str):
            requested = [requested]
        metric_families = set(requested) & all_families
        if not metric_families:
            metric_families = all_families

        # Sphere geometry + drift options.
        fit_sphere_flag = bool(params.get("fit_sphere", True))
        max_off_sphere = float(params.get("max_off_sphere_um", 10.0))
        drift_mode = str(params.get("drift_removal_mode", "per_frame_mean")).strip().lower()
        if drift_mode not in {"per_frame_mean", "rigid_body_rotation", "reference_tracks", "none"}:
            drift_mode = "per_frame_mean"
        ref_ids_raw = str(params.get("reference_track_ids", "")).strip()
        reference_track_ids: list[int] = []
        if ref_ids_raw:
            for piece in ref_ids_raw.split(","):
                piece = piece.strip()
                if not piece:
                    continue
                try:
                    reference_track_ids.append(int(piece))
                except ValueError:
                    logger.warning("Ignoring non-integer reference track id: %r", piece)
        # Auto-resolve from class predictions when explicit IDs are blank.
        predictions_csv_path = str(params.get("predictions_csv", "") or "").strip() or None
        reference_classes_value = params.get("reference_classes", [])
        if reference_classes_value is None:
            reference_classes = []
        elif isinstance(reference_classes_value, str):
            reference_classes = [c.strip() for c in reference_classes_value.split(",") if c.strip()]
        else:
            reference_classes = [str(c).strip() for c in reference_classes_value if str(c).strip()]
        if not reference_track_ids and predictions_csv_path and reference_classes:
            try:
                reference_track_ids = _resolve_reference_tracks_from_predictions(
                    tracks_path=tracks_path,
                    predictions_csv=_resolve_path(predictions_csv_path, project_root),
                    reference_classes=reference_classes,
                )
                logger.info(
                    "Auto-resolved %d reference tracks from %s (classes=%s)",
                    len(reference_track_ids),
                    predictions_csv_path,
                    reference_classes,
                )
            except Exception as exc:
                logger.warning("Failed to auto-resolve reference tracks: %s", exc)
                reference_track_ids = []
        vac_min_track_length = int(params.get("vac_min_track_length", 0))

        # Streamline video options.
        render_streamline_gif = bool(params.get("render_streamline_gif", True))
        render_streamline_mp4 = bool(params.get("render_streamline_mp4", False))
        render_streamline_3d = bool(params.get("render_streamline_3d", False))
        streamline_density = float(params.get("streamline_density", 1.4))
        arrow_stride = max(1, int(params.get("arrow_stride", 1)))
        export_overlay_tifs = bool(params.get("export_overlay_tifs", False))
        streamline_time_window = max(1, int(params.get("streamline_time_window", 1)))
        overlay_thickness = max(0, int(params.get("overlay_thickness", 1)))
        magnitude_colormap = str(params.get("magnitude_colormap", "turbo")).strip() or "turbo"

        layout = self.output_layout(project_root)
        layout.ensure("tables", "metadata")

        try:
            from bfs2.utils.gpu_scheduler import bind_gpu_device

            device_ctx: Any = bind_gpu_device(gpu_device)
        except Exception:  # pragma: no cover - scheduler always importable
            from contextlib import nullcontext

            device_ctx = nullcontext()

        analysis_error: str | None = None
        try:
            with device_ctx:
                results = _run_fluidization_analysis(
                    tracks_path=tracks_path,
                    nuclei_dir=nuclei_dir,
                    nuclei_template=nuclei_template,
                    cells_dir=cells_dir,
                    cells_template=cells_template,
                    t_start=t_start,
                    t_end=t_end if t_end > 0 else None,
                    k_neighbors=k_neighbors,
                    a_fraction=a_fraction,
                    voxel_zyx=voxel_zyx,
                    tables_dir=layout.tables,
                    metadata_dir=layout.metadata,
                    xp=xp,
                    metric_families=metric_families,
                    fit_sphere_flag=fit_sphere_flag,
                    max_off_sphere=max_off_sphere,
                    drift_mode=drift_mode,
                    reference_track_ids=reference_track_ids,
                    vac_min_track_length=vac_min_track_length,
                    frame_interval_min=frame_interval_min,
                    streamline_time_window=streamline_time_window,
                )
        except Exception as exc:
            logger.exception("Fluidization analysis failed")
            analysis_error = str(exc)

        # Free pools outside the except so the exception traceback (which pins
        # the analysis frames' GPU arrays) is gone first and free_all_blocks()
        # can actually reclaim them.
        if analysis_error is not None:
            _free_gpu_pools(backend_label)
            return PluginResult(success=False, error_message=analysis_error)

        output_paths: dict[str, Path] = {
            "tracks_csv": results["tracks_csv_path"],
            "summary_json": results["summary_json_path"],
        }
        for key, path in results.get("timeseries_csvs", {}).items():
            output_paths[key] = path

        output_mode = params.get("output_mode", "CSV + Graphs")
        if output_mode != "CSV Only":
            dpi = int(params.get("figure_dpi", "150"))
            layout.ensure("plots")
            fig_paths = _generate_all_figures(
                results,
                dpi,
                layout.plots,
                video_options={
                    "gif": render_streamline_gif,
                    "mp4": render_streamline_mp4,
                    "sphere3d": render_streamline_3d,
                },
                density=streamline_density,
                arrow_stride=arrow_stride,
                colormap=magnitude_colormap,
            )
            output_paths.update(fig_paths)

        # 3D overlay TIFs (streamlines / arrows / vorticity) for the Visualize tab.
        if export_overlay_tifs:
            try:
                # Tag overlays with the nuclei tracking channel (the plugin's
                # input data). Label-free nuclei masks carry no ``_C<n>_`` token,
                # so without this the OME-Zarr converter's channel filter drops
                # every overlay TIF during postprocessing.
                overlay_channel_filter = resolve_nuclei_channel_filter(project_root, nuclei_template)
                overlay_paths = _export_overlay_tifs_from_results(
                    results,
                    layout,
                    tracks_path=tracks_path,
                    nuclei_template=nuclei_template,
                    cells_template=cells_template,
                    voxel_zyx=voxel_zyx,
                    density=streamline_density,
                    arrow_stride=arrow_stride,
                    thickness=overlay_thickness,
                    colormap=magnitude_colormap,
                    channel_filter=overlay_channel_filter,
                )
                output_paths.update(overlay_paths)
                if not overlay_paths:
                    summary_overlay_note = (
                        "Overlay TIFs requested but not written (need spherical metrics + "
                        "nuclei/cell masks for the volume shape)."
                    )
                    logger.warning(summary_overlay_note)
            except Exception as exc:
                logger.warning("Overlay TIF export failed: %s", exc)

        layout.ensure("plots")
        layout.ensure("tables")
        layout.ensure("metadata")
        report_paths = _generate_reports(
            layout.plots,
            tables_dir=layout.tables,
            metadata_dir=layout.metadata,
        )
        output_paths.update(report_paths)

        summary = results.get("summary", {})
        summary["figures_generated"] = len(output_paths) - 2
        summary["output_dir"] = str(layout.root)
        summary["backend"] = backend_label

        # Drop references to any GPU-resident result arrays, then hand CuPy's
        # pooled memory back to the driver so the device doesn't stay pinned at
        # its high-water mark after the run.
        del results
        _free_gpu_pools(backend_label)

        return PluginResult(
            success=True,
            output_paths=output_paths,
            summary=summary,
        )


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_reference_tracks_from_predictions(
    tracks_path: Path,
    predictions_csv: Path,
    reference_classes: list[str],
) -> list[int]:
    """Find track_ids whose dominant predicted class is in ``reference_classes``.

    Joins the BFS2 predictions CSV (rows keyed on
    ``(timepoint, object_id)``, with ``predicted_class`` column) against
    the tracking JSON's per-frame ``object_id -> track_id`` mapping. For
    each track_id, takes the most common predicted class across all its
    frames; if that class matches any user-listed class label (case-
    insensitive), the track is returned as a reference.

    Use case from the collaborator: mark apoptotic / debris tracks via
    classifier predictions, then pass them through ``reference_tracks``
    drift mode so their bulk motion is treated as stage drift.
    """
    if not predictions_csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {predictions_csv}")
    pred_df = pd.read_csv(predictions_csv)
    if "predicted_class" not in pred_df.columns or "object_id" not in pred_df.columns:
        raise ValueError("Predictions CSV must have ``object_id`` and ``predicted_class`` columns")
    has_t = "timepoint" in pred_df.columns
    pred_df["predicted_class"] = pred_df["predicted_class"].astype(str).str.strip().str.lower()
    classes_set = {c.lower() for c in reference_classes}

    with open(tracks_path) as f:
        tdata = json.load(f)
    rows = []
    for _tid_str, points in tdata.get("tracks", {}).items():
        for p in points:
            oid = p.get("object_id") or p.get("label_id")
            if oid is None:
                continue
            rows.append(
                {
                    "timepoint": int(p["timepoint"]),
                    "track_id": int(p["track_id"]),
                    "object_id": int(oid),
                }
            )
    if not rows:
        return []
    track_df = pd.DataFrame(rows)
    if has_t:
        merged = track_df.merge(pred_df, on=["timepoint", "object_id"], how="inner")
    else:
        merged = track_df.merge(pred_df, on=["object_id"], how="inner")
    if merged.empty:
        return []
    # Dominant class per track.
    dominant = merged.groupby("track_id")["predicted_class"].agg(lambda s: s.value_counts().idxmax()).reset_index()
    selected = dominant.loc[dominant["predicted_class"].isin(classes_set), "track_id"]
    return sorted(int(t) for t in selected.tolist())


_WRITE_RETRIES = 5
_WRITE_RETRY_BACKOFF_S = 0.4


def _retry_write(write_fn: Any, path: Path | BytesIO) -> None:
    """Run ``write_fn`` retrying transient Windows file locks.

    Output files are frequently held briefly by antivirus / the search indexer,
    or persistently by the user (e.g. a CSV open in Excel). Without this a single
    ``PermissionError`` aborts the whole analysis with an opaque ``[Errno 13]``
    traceback. Retries a few times with a short backoff, then re-raises with a
    clear, actionable message.
    """
    for attempt in range(_WRITE_RETRIES):
        try:
            write_fn()
            return
        except PermissionError:
            if attempt == _WRITE_RETRIES - 1:
                raise PermissionError(
                    f"Cannot write {path}: permission denied. The file is most likely "
                    f"open in another program (e.g. Excel) or locked by antivirus -- "
                    f"close it and re-run the plugin."
                ) from None
            time.sleep(_WRITE_RETRY_BACKOFF_S)


def _safe_to_csv(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    """``df.to_csv(path, **kwargs)`` that tolerates transient file locks."""
    _retry_write(lambda: df.to_csv(path, **kwargs), path)


def _safe_savefig(fig: Any, path: Path | BytesIO, **kwargs: Any) -> None:
    """``fig.savefig(path, **kwargs)`` that tolerates transient file locks.

    ``path`` may also be a BytesIO: four callers render a figure to memory
    for the HTML report rather than to disk.
    """
    _retry_write(lambda: fig.savefig(path, **kwargs), path)


def _resolve_path(path_str: str, project_root: Path) -> Path:
    """Resolve a widget-supplied path relative to ``project_root`` if not absolute."""
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = project_root / p
    return p


def _coerce_positive_float(value: Any) -> float | None:
    """Return ``value`` as a positive float, or ``None`` if invalid/non-positive."""
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


def _find_processing_params_csv(project_root: Path) -> Path | None:
    """Locate the project's processing_parameters.csv (configs/ then root)."""
    candidates = [
        project_root / "configs" / "processing_parameters.csv",
        project_root / "processing_parameters.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _csv_seed_overrides(csv_params: dict[str, str]) -> dict[str, float]:
    """Map processing_parameters.csv acquisition metadata to plugin widget keys.

    Reads ``voxel_size_xy_um`` / ``voxel_size_z_um`` (and an optional timelapse
    interval) and returns ``{widget_key: value}`` for the voxel and
    frame-interval widgets so they auto-seed from acquisition metadata instead
    of the unit-less defaults. The XY pixel size seeds both the X and Y widgets.
    """
    overrides: dict[str, float] = {}
    # The UI persists acquisition spacing under ``voxel_xy_um`` / ``voxel_z_um``
    # (bfs2/ui/.../load_data.py); ``voxel_size_*_um`` are the parameter_manager
    # schema names. Accept either, preferring the UI keys actually written.
    xy = _coerce_positive_float(csv_params.get("voxel_xy_um")) or _coerce_positive_float(
        csv_params.get("voxel_size_xy_um")
    )
    if xy is not None:
        overrides["voxel_size_x"] = xy
        overrides["voxel_size_y"] = xy
    z = _coerce_positive_float(csv_params.get("voxel_z_um")) or _coerce_positive_float(
        csv_params.get("voxel_size_z_um")
    )
    if z is not None:
        overrides["voxel_size_z"] = z
    # Timelapse interval: prefer an explicit minutes key, else convert ms.
    minutes = _coerce_positive_float(csv_params.get("frame_interval_min")) or _coerce_positive_float(
        csv_params.get("time_interval_min")
    )
    if minutes is None:
        ms = _coerce_positive_float(csv_params.get("time_interval_ms"))
        if ms is not None:
            minutes = ms / 60000.0
    if minutes is not None:
        overrides["frame_interval_min"] = minutes
    return overrides


def _discover_tracking_json(search_root: Path) -> Path | None:
    """Find a tracking_data.json under a tracked-outputs directory tree.

    Searches recursively (e.g. ``tracked/<masks>_tracked/<scene>_S0/``),
    preferring the post-filtered variant, and returns the most recently
    modified match so the latest tracking run is used. Returns ``None`` when
    nothing is found.
    """
    if not search_root.is_dir():
        return None
    for name in ("tracking_data_filtered.json", "tracking_data.json"):
        matches = list(search_root.rglob(name))
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime)
    return None


def _resolve_tracks_json(path: Path) -> Path:
    """Resolve a tracking-JSON path that may point at a scene output directory.

    The tracker writes ``<scene_dir>/tracking_data.json`` (and an optional
    ``tracking_data_filtered.json`` from post-filtering). Users routinely paste
    the scene/tracked-output *directory* instead of the JSON file; opening a
    directory with ``open()`` raises ``PermissionError: [Errno 13]`` on Windows.

    If ``path`` is a directory, locate the tracking JSON inside it (preferring
    the filtered variant, then a direct child, then a nested position dir).
    Otherwise return ``path`` unchanged.
    """
    if not path.is_dir():
        return path
    for name in ("tracking_data_filtered.json", "tracking_data.json"):
        direct = path / name
        if direct.exists():
            return direct
    nested = sorted(path.rglob("tracking_data.json"))
    if nested:
        return nested[0]
    return path


def _discover_tracking_json_options(search_root: Path, project_root: Path) -> list[str]:
    """List every tracking JSON under ``tracked/`` as project-relative paths.

    Returns the ``tracking_data*.json`` files (preferring the filtered variant
    when both exist in a scene folder) sorted most-recently-modified first, so
    the selectbox can default to the newest run. Paths are relative to
    ``project_root`` so they round-trip through the CSV and resolve the same way
    in headless mode. Returns ``[]`` when nothing is found.
    """
    if not search_root.is_dir():
        return []
    by_dir: dict[Path, Path] = {}
    for name in ("tracking_data_filtered.json", "tracking_data.json"):
        for match in search_root.rglob(name):
            # Prefer the filtered variant per scene folder (seen first).
            by_dir.setdefault(match.parent, match)
    matches = sorted(by_dir.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    options: list[str] = []
    for p in matches:
        try:
            rel = p.relative_to(project_root)
        except ValueError:
            rel = p
        options.append(str(rel))
    return options


def _scan_timepoint_range(tracks_path: Path | None) -> tuple[int, int]:
    """Return the (min, max) timepoint present in a tracking JSON.

    Reads only the ``timepoint`` fields so it stays cheap on large files.
    Falls back to ``(0, 1)`` when the path is missing/unreadable or holds no
    timepoints, giving the range slider a valid two-handle span.
    """
    if tracks_path is None or not Path(tracks_path).exists():
        return (0, 1)
    try:
        with open(tracks_path) as f:
            tdata = json.load(f)
    except (OSError, ValueError):
        return (0, 1)
    tmin: int | None = None
    tmax: int | None = None
    for points in tdata.get("tracks", {}).values():
        for p in points:
            try:
                t = int(p["timepoint"])
            except (KeyError, TypeError, ValueError):
                continue
            tmin = t if tmin is None else min(tmin, t)
            tmax = t if tmax is None else max(tmax, t)
    if tmin is None or tmax is None:
        return (0, 1)
    if tmin == tmax:
        tmax = tmin + 1
    return (tmin, tmax)


def _discover_predictions_csv_options(project_root: Path) -> list[str]:
    """List classifier prediction CSVs as project-relative paths.

    The classification stage writes ``classifier_predictions/<model>/
    predictions.csv``. Returns one entry per model, most-recently-modified
    first, so the plugin's predictions selectbox is populated without the
    scientist locating the file. Returns ``[]`` when none exist.
    """
    preds_root = project_root / "classifier_predictions"
    if not preds_root.is_dir():
        return []
    matches = sorted(preds_root.rglob("predictions.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    options: list[str] = []
    for p in matches:
        try:
            rel = p.relative_to(project_root)
        except ValueError:
            rel = p
        options.append(str(rel))
    return options


def _discover_prediction_classes(csv_paths: list[Path]) -> list[str]:
    """Return the sorted union of ``predicted_class`` values across CSVs.

    Reads only the ``predicted_class`` column so the reference-classes
    multiselect can offer the actual class names. The low-confidence
    ``"uncertain"`` sentinel is dropped. Unreadable CSVs are skipped.
    """
    classes: set[str] = set()
    for path in csv_paths:
        try:
            col = pd.read_csv(path, usecols=["predicted_class"])["predicted_class"]
        except (OSError, ValueError, KeyError):
            continue
        for value in col.dropna().astype(str).str.strip():
            if value and value.lower() != "uncertain":
                classes.add(value)
    return sorted(classes)


def _discover_mask_dir_and_template(tracks_path: Path) -> tuple[str | None, str | None]:
    """Find the tracked label-mask folder + filename template for a scene.

    The tracker writes per-timepoint ``*_T<digits>_tracked.tif`` files next to
    ``tracking_data.json`` in the scene folder. Returns
    ``(directory, template)`` where ``template`` has the timepoint token
    replaced by ``{t:0Nd}`` (matching the file's zero-padding) so callers can
    ``template.format(t=...)``. Returns ``(None, None)`` when no per-timepoint
    tracked TIFFs are present, leaving the mask-dependent readouts skipped.
    """
    scene_dir = Path(tracks_path).parent
    if not scene_dir.is_dir():
        return (None, None)
    tiffs = sorted(scene_dir.glob("*_T*_tracked.tif"))
    if not tiffs:
        return (None, None)
    # Match the LAST _T<digits>_tracked.tif token so a scene name containing a
    # _T... substring doesn't get rewritten. Scan until a file matches rather
    # than bailing on the first one (the glob can admit non-digit _T* tokens).
    sample = ""
    match = None
    for tif in tiffs:
        candidate_match = re.search(r"_T(\d+)_tracked\.tif$", tif.name)
        if candidate_match is not None:
            sample = tif.name
            match = candidate_match
            break
    if match is None:
        return (None, None)
    pad = len(match.group(1))
    template = sample[: match.start()] + f"_T{{t:0{pad}d}}_tracked.tif"
    return (str(scene_dir), template)


def _parse_timepoint_range(value: Any) -> tuple[int, int] | None:
    """Parse the ``timepoint_range`` widget value into ``(t_start, t_end)``.

    Accepts a ``(lo, hi)`` tuple/list (UI) or a ``"lo,hi"`` string (CSV /
    headless). Returns ``None`` when the value is empty or unparseable so the
    caller can fall back to the legacy ``t_start`` / ``t_end`` params.
    """
    if isinstance(value, (tuple, list)):
        parts: list[Any] = list(value)
    elif value is None:
        return None
    else:
        parts = [p for p in str(value).split(",") if str(p).strip() != ""]
    nums: list[int] = []
    for p in parts:
        try:
            nums.append(int(float(p)))
        except (TypeError, ValueError):
            return None
    if len(nums) < 2:
        return None
    lo, hi = nums[0], nums[1]
    if lo > hi:
        lo, hi = hi, lo
    return (lo, hi)


# ---------------------------------------------------------------------------
# Data ingestion
# ---------------------------------------------------------------------------


def _load_tracks_json(
    path: Path,
    voxel_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> pd.DataFrame:
    """Load tracking_data.json into a long-form DataFrame.

    The tracker writes ``centroid = (z, y, x)`` (see
    ``bfs2/tracking/nucleus_tracker.py:_calculate_centroid``); this loader
    therefore reads ``c[0] -> z``, ``c[1] -> y``, ``c[2] -> x`` and applies
    the corresponding voxel sizes so the returned ``z/y/x`` columns are in
    micrometers.
    """
    with open(path) as f:
        data = json.load(f)
    rows = []
    tracks = data.get("tracks", {})
    vz, vy, vx = float(voxel_zyx[0]), float(voxel_zyx[1]), float(voxel_zyx[2])
    voxel_volume = vz * vy * vx
    for _tid_str, points in tracks.items():
        for p in points:
            c = p.get("centroid", [np.nan, np.nan, np.nan])
            # Tracker writes centroid as (z, y, x).
            cz, cy, cx = float(c[0]), float(c[1]), float(c[2])
            # ``area`` from the tracker is a 3D voxel count (volume), not a 2D
            # area -- see nucleus_tracker.py. Keep the raw count and add a
            # physical micrometer^3 column so it sits in the same units as z/y/x.
            area_voxels = float(p.get("area", np.nan))
            rows.append(
                {
                    "timepoint": int(p["timepoint"]),
                    "track_id": int(p["track_id"]),
                    "z": cz * vz,
                    "y": cy * vy,
                    "x": cx * vx,
                    "area": area_voxels,
                    "volume_um3": area_voxels * voxel_volume,
                    "track_length": int(p.get("track_length", 0)),
                    "parent_id": p.get("parent_id", None),
                    "children_ids": p.get("children_ids", []),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "timepoint",
                "track_id",
                "z",
                "y",
                "x",
                "area",
                "volume_um3",
                "track_length",
                "parent_id",
                "children_ids",
            ]
        )
    return pd.DataFrame(rows).sort_values(["track_id", "timepoint"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Drift removal and spherical decomposition
# ---------------------------------------------------------------------------


def _remove_rigid_body_motion(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract per-timepoint mean position from each track point.

    Uses ``groupby().transform('mean')`` (vectorized in pandas) instead of
    iterating timepoints in Python.
    """
    if len(df) == 0:
        out = df.copy()
        for col in ("z_corr", "y_corr", "x_corr"):
            out[col] = np.array([], dtype=float)
        return out
    out = df.copy()
    means = out.groupby("timepoint")[["z", "y", "x"]].transform("mean")
    out["z_corr"] = out["z"].values - means["z"].values
    out["y_corr"] = out["y"].values - means["y"].values
    out["x_corr"] = out["x"].values - means["x"].values
    return out


def _apply_drift_removal(
    df: pd.DataFrame,
    mode: str,
    reference_track_ids: list[int],
    sphere_per_time: list[dict[str, Any]],
    xp: Any = None,
    diag_out: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply the requested drift-removal mode and write *_corr columns.

    Modes:
      * ``per_frame_mean`` (default): subtract centroid per frame
        (existing behaviour).
      * ``rigid_body_rotation``: cumulatively un-rotate using Kabsch fits
        between consecutive frames around the per-frame sphere centre.
      * ``reference_tracks``: subtract the cumulative mean displacement
        of ``reference_track_ids`` (e.g. beads).
      * ``none``: copy raw coordinates into _corr.
    """

    if len(df) == 0:
        out = df.copy()
        for col in ("z_corr", "y_corr", "x_corr"):
            out[col] = np.array([], dtype=float)
        return out

    if mode == "per_frame_mean":
        return _remove_rigid_body_motion(df)

    out = df.copy()
    out["z_corr"] = out["z"].astype(float)
    out["y_corr"] = out["y"].astype(float)
    out["x_corr"] = out["x"].astype(float)

    if mode == "none":
        return out

    times_sorted = sorted(out["timepoint"].unique())

    if mode == "reference_tracks":
        if not reference_track_ids:
            logger.warning(
                "drift_removal_mode='reference_tracks' but reference_track_ids is empty; falling back to per_frame_mean"
            )
            return _remove_rigid_body_motion(df)
        # Build per-frame mean displacement of reference tracks then
        # cumulative offsets relative to t = first.
        ref_mask = out["track_id"].isin(reference_track_ids)
        ref_means: dict[int, np.ndarray] = {}
        for t in times_sorted:
            g = out[ref_mask & (out["timepoint"] == t)]
            if len(g) > 0:
                ref_means[int(t)] = g[["z", "y", "x"]].mean(axis=0).to_numpy(dtype=float)
        if not ref_means:
            logger.warning(
                "No reference-track rows found for ids %s; falling back to per_frame_mean",
                reference_track_ids,
            )
            return _remove_rigid_body_motion(df)
        first_mean = ref_means[next(iter(ref_means))]
        offsets = {int(t): ref_means[int(t)] - first_mean for t in ref_means}
        for t, off in offsets.items():
            sel = out["timepoint"] == t
            out.loc[sel, "z_corr"] = out.loc[sel, "z"] - off[0]
            out.loc[sel, "y_corr"] = out.loc[sel, "y"] - off[1]
            out.loc[sel, "x_corr"] = out.loc[sel, "x"] - off[2]
        return out

    if mode == "rigid_body_rotation":
        # Build a dense (T, N, 3) tensor of positions keyed on (timepoint,
        # track_id) so a single batched Kabsch call handles every
        # consecutive frame pair on the active backend.
        from bfs2.plugins._fluidization_geometry import (
            kabsch_rotation_batched as _kabsch_batched,
        )

        times_arr = np.asarray(times_sorted, dtype=int)
        tid_arr = np.asarray(sorted(out["track_id"].unique()), dtype=int)
        T = len(times_arr)
        N = len(tid_arr)
        if T < 2 or N < 4:
            return _remove_rigid_body_motion(df)
        t_to_i = {int(t): i for i, t in enumerate(times_arr)}
        n_to_i = {int(n): i for i, n in enumerate(tid_arr)}
        pos_dense = np.full((T, N, 3), np.nan, dtype=float)
        ti_idx = out["timepoint"].map(t_to_i).to_numpy()
        ni_idx = out["track_id"].map(n_to_i).to_numpy()
        pos_dense[ti_idx, ni_idx, :] = out[["z", "y", "x"]].to_numpy(dtype=float)
        present = ~np.isnan(pos_dense[..., 0])

        # Per-frame sphere centre (default = per-frame mean of present cells).
        centres = np.full((T, 3), np.nan, dtype=float)
        if sphere_per_time:
            for s in sphere_per_time:
                t = int(s["timepoint"])
                if t in t_to_i:
                    centres[t_to_i[t]] = (s["centre_z"], s["centre_y"], s["centre_x"])
        for ti in range(T):
            if not np.all(np.isfinite(centres[ti])):
                if present[ti].any():
                    centres[ti] = np.nanmean(pos_dense[ti], axis=0)

        # Pair (t, t+1): need cells present at BOTH frames.
        pair_mask = present[:-1] & present[1:]  # (T-1, N)
        pos_t = np.where(pair_mask[..., None], pos_dense[:-1], 0.0)
        pos_tp = np.where(pair_mask[..., None], pos_dense[1:], 0.0)
        # Centre each frame around its OWN (per-frame) sphere centre: frame t
        # uses centres[:-1], frame t+1 uses centres[1:]. Using centres[:-1] for
        # both leaks the inter-frame centre drift into the Kabsch rotation.
        pos_t_c = pos_t - centres[:-1, None, :]
        pos_tp_c = pos_tp - centres[1:, None, :]
        # Zero out absent rows so the Kabsch sum is unaffected.
        pos_t_c = pos_t_c * pair_mask[..., None]
        pos_tp_c = pos_tp_c * pair_mask[..., None]

        xp_local = xp if xp is not None else np
        Pc = xp_local.asarray(pos_t_c)
        Qc = xp_local.asarray(pos_tp_c)
        mask_xp = xp_local.asarray(pair_mask)
        R_batched = _kabsch_batched(Pc, Qc, mask=mask_xp)  # (T-1, 3, 3)
        if diag_out is not None:
            # Per-frame axis-angle of the Kabsch rotation (documented diagnostic
            # ``rigid_body_rotation_axis``). axis in (z, y, x); angle in degrees.
            R_host = asnumpy(R_batched)
            tr = np.clip((np.trace(R_host, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(tr))
            axis = np.stack(
                [
                    R_host[:, 2, 1] - R_host[:, 1, 2],
                    R_host[:, 0, 2] - R_host[:, 2, 0],
                    R_host[:, 1, 0] - R_host[:, 0, 1],
                ],
                axis=1,
            )
            axis_norm = np.linalg.norm(axis, axis=1, keepdims=True)
            axis_unit = np.where(axis_norm > 1e-12, axis / axis_norm, 0.0)
            diag_out["rigid_body_rotation_axis"] = {
                "timepoint": [int(t) for t in times_arr[1:].tolist()],
                "angle_deg": angle_deg.tolist(),
                "axis_z": axis_unit[:, 0].tolist(),
                "axis_y": axis_unit[:, 1].tolist(),
                "axis_x": axis_unit[:, 2].tolist(),
            }
        rotated = xp_local.einsum("bij,bnj->bni", R_batched, Pc)
        disp = (rotated - Pc) * mask_xp.astype(rotated.dtype)[..., None]
        # Mean per-frame rotation displacement; cumulative sum -> drift.
        counts = mask_xp.astype(rotated.dtype).sum(axis=1)
        safe_counts = xp_local.where(counts > 0, counts, 1.0)
        mean_disp = disp.sum(axis=1) / safe_counts[:, None]  # (T-1, 3)
        mean_disp = xp_local.where((counts > 0)[:, None], mean_disp, 0.0)
        # Frames with too few common tracks (< 4) get zero contribution.
        valid_pair = mask_xp.sum(axis=1) >= 4
        mean_disp = xp_local.where(valid_pair[:, None], mean_disp, 0.0)
        cum = asnumpy(xp_local.cumsum(mean_disp, axis=0))  # (T-1, 3)

        # Apply offsets to frame t (t = times_arr[1:]).
        # New name, not a rebind: the branch above binds `offsets` to a dict, so
        # reusing it here hides the slice assignment behind that dict type.
        offset_rows = np.zeros((T, 3), dtype=float)
        offset_rows[1:] = cum
        offsets_lookup = dict(zip(times_arr.tolist(), offset_rows, strict=False))
        for t, off in offsets_lookup.items():
            sel = out["timepoint"] == t
            out.loc[sel, "z_corr"] = out.loc[sel, "z"] - off[0]
            out.loc[sel, "y_corr"] = out.loc[sel, "y"] - off[1]
            out.loc[sel, "x_corr"] = out.loc[sel, "x"] - off[2]
        return out

    # Unknown mode -> fallback.
    logger.warning("Unknown drift_removal_mode=%r; using per_frame_mean", mode)
    return _remove_rigid_body_motion(df)


def _spherical_decompose(df: pd.DataFrame, center: np.ndarray) -> pd.DataFrame:
    """Add radial distance ``r`` and unit radial vector ``(erz, ery, erx)``.

    ``center`` is in the same coordinate frame as the ``z_corr/y_corr/x_corr``
    columns (i.e. drift-corrected micrometer coordinates) ordered as
    ``(z, y, x)``.
    """
    X = df[["z_corr", "y_corr", "x_corr"]].values
    V = X - center[None, :]
    r = np.linalg.norm(V, axis=1)
    er = np.zeros_like(V)
    nonzero = r > 0
    er[nonzero] = (V[nonzero].T / r[nonzero]).T
    out = df.copy()
    out["r"] = r
    out[["erz", "ery", "erx"]] = er
    return out


# ---------------------------------------------------------------------------
# Tensor builders (long DataFrame -> dense (T, N, 3))
# ---------------------------------------------------------------------------


def _build_position_tensor(
    df: pd.DataFrame,
    cols: tuple[str, str, str] = ("z_corr", "y_corr", "x_corr"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot ``df`` to dense ``(T, N, 3)`` plus a ``(T, N)`` validity mask.

    Returns ``(times, tids, pos, mask)``:
      - ``times``: int array of unique sorted timepoints, shape ``(T,)``.
      - ``tids``: int array of unique sorted track ids, shape ``(N,)``.
      - ``pos``: float array, shape ``(T, N, 3)``, NaN where missing.
      - ``mask``: bool array, shape ``(T, N)``, True where the point exists.
    """
    if len(df) == 0:
        empty_pos = np.zeros((0, 0, 3), dtype=float)
        empty_mask = np.zeros((0, 0), dtype=bool)
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            empty_pos,
            empty_mask,
        )
    times = np.array(sorted(df["timepoint"].unique()), dtype=int)
    tids = np.array(sorted(df["track_id"].unique()), dtype=int)
    t_idx = {int(t): i for i, t in enumerate(times)}
    n_idx = {int(n): i for i, n in enumerate(tids)}

    T = len(times)
    N = len(tids)
    pos = np.full((T, N, 3), np.nan, dtype=float)

    # Vectorised assignment via fancy indexing.
    ti = df["timepoint"].map(t_idx).to_numpy(dtype=np.int64)
    ni = df["track_id"].map(n_idx).to_numpy(dtype=np.int64)
    vals = df[list(cols)].to_numpy(dtype=float)
    pos[ti, ni, :] = vals

    mask = ~np.isnan(pos[..., 0])
    return times, tids, pos, mask


# ---------------------------------------------------------------------------
# Velocity computation (vectorized)
# ---------------------------------------------------------------------------


def _compute_velocities(df: pd.DataFrame, dt: float = 1.0) -> pd.DataFrame:
    """Compute per-track centred-difference velocities and decompose into
    radial / tangential components.

    Operates by pivoting to a dense ``(T, N, 3)`` tensor then applying
    ``np.gradient`` along the time axis with NaN-safe handling of track
    entry/exit. Output retains the original long-form rows of ``df``.
    """
    if len(df) == 0:
        out = df.copy()
        for col in ("vz", "vy", "vx", "v", "vr", "vt"):
            out[col] = np.array([], dtype=float)
        return out

    times, tids, pos, mask = _build_position_tensor(df)
    T = len(times)
    if T < 2:
        out = df.copy()
        for col in ("vz", "vy", "vx", "v", "vr", "vt"):
            out[col] = 0.0
        return out

    # Forward / backward / centred differences with NaN-safe boundaries.
    vel = np.full_like(pos, np.nan)
    fwd = pos[1:] - pos[:-1]  # (T-1, N, 3)
    fwd_mask = mask[1:] & mask[:-1]
    vel[:-1][fwd_mask] = fwd[fwd_mask] / dt  # forward at row t

    bwd = pos[1:] - pos[:-1]
    vel[1:][fwd_mask] = bwd[fwd_mask] / dt  # backward at row t+1 (overwrites fwd)

    # Centred difference where both neighbours exist.
    if T >= 3:
        cen = (pos[2:] - pos[:-2]) / (2.0 * dt)
        cen_mask = mask[2:] & mask[:-2] & mask[1:-1]
        vel[1:-1][cen_mask] = cen[cen_mask]

    vel = np.where(mask[..., None], vel, np.nan)

    # Pull dense velocities back into long-form ordering.
    t_idx = {int(t): i for i, t in enumerate(times)}
    n_idx = {int(n): i for i, n in enumerate(tids)}
    ti = df["timepoint"].map(t_idx).to_numpy(dtype=np.int64)
    ni = df["track_id"].map(n_idx).to_numpy(dtype=np.int64)

    vz = vel[ti, ni, 0]
    vy = vel[ti, ni, 1]
    vx = vel[ti, ni, 2]
    vz = np.where(np.isnan(vz), 0.0, vz)
    vy = np.where(np.isnan(vy), 0.0, vy)
    vx = np.where(np.isnan(vx), 0.0, vx)

    out = df.copy()
    out["vz"] = vz
    out["vy"] = vy
    out["vx"] = vx
    out["v"] = np.sqrt(vz * vz + vy * vy + vx * vx)
    er = out[["erz", "ery", "erx"]].values
    V = np.stack([vz, vy, vx], axis=1)
    vr = np.sum(V * er, axis=1)
    vt_vec = V - vr[:, None] * er
    out["vr"] = vr
    out["vt"] = np.linalg.norm(vt_vec, axis=1)
    return out


# ---------------------------------------------------------------------------
# Neighbour graph (brute-force kNN, GPU-friendly)
# ---------------------------------------------------------------------------


def _knn_indices(X: Any, k: int, xp: Any) -> tuple[Any, Any]:
    """Brute-force k-nearest-neighbour indices and squared distances.

    For the spheroid sizes typical in BFS2 (N up to a few thousand cells per
    timepoint) brute force is faster than building a tree and runs natively
    on GPU. Returns two ``(N, k)`` arrays: neighbour indices (excluding
    self) and the corresponding squared distances.
    """
    n = X.shape[0]
    if n == 0:
        return (
            xp.zeros((0, k), dtype=xp.int64),
            xp.zeros((0, k), dtype=X.dtype),
        )
    if n == 1:
        return (
            xp.zeros((1, 0), dtype=xp.int64),
            xp.zeros((1, 0), dtype=X.dtype),
        )
    diff = X[:, None, :] - X[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    # Exclude self: set diagonal to +inf.
    diag_inf = xp.eye(n, dtype=bool)
    d2 = xp.where(diag_inf, xp.asarray(np.inf, dtype=d2.dtype), d2)
    k_eff = min(k, n - 1)
    # argpartition gives indices of the k smallest distances (unordered).
    idx_part = xp.argpartition(d2, kth=k_eff - 1, axis=1)[:, :k_eff]
    # Sort the k neighbours by distance for determinism.
    rows = xp.arange(n)[:, None]
    d2_part = d2[rows, idx_part]
    order = xp.argsort(d2_part, axis=1)
    idx_sorted = xp.take_along_axis(idx_part, order, axis=1)
    d2_sorted = xp.take_along_axis(d2_part, order, axis=1)
    return idx_sorted, d2_sorted


def _build_neighbour_tensor(
    pos: np.ndarray,
    mask: np.ndarray,
    k: int,
    xp: Any,
) -> tuple[Any, Any]:
    """Build per-timepoint neighbour indices and validity for all frames.

    Returns ``(nbr_idx, nbr_valid)`` shaped ``(T, N, k)`` where ``nbr_idx``
    is the column index (track index) of each neighbour and ``nbr_valid``
    marks slots that correspond to a real, present neighbour.
    """
    T, N, _ = pos.shape
    nbr_idx = np.zeros((T, N, k), dtype=np.int64)
    nbr_valid = np.zeros((T, N, k), dtype=bool)
    for t in range(T):
        present = np.flatnonzero(mask[t])
        if present.size == 0:
            continue
        Xt = xp.asarray(pos[t, present, :])
        idx_sub, _ = _knn_indices(Xt, k=k, xp=xp)
        idx_sub_np = asnumpy(idx_sub)
        k_eff = idx_sub_np.shape[1]
        if k_eff == 0:
            continue
        nbr_idx[t, present, :k_eff] = present[idx_sub_np]
        nbr_valid[t, present, :k_eff] = True
    return xp.asarray(nbr_idx), xp.asarray(nbr_valid)


# ---------------------------------------------------------------------------
# Lag scheduling and small math utilities
# ---------------------------------------------------------------------------


def _logspace_lags(max_lag: int, n: int = 20) -> np.ndarray:
    """Return a deduplicated, integer-valued logspace lag schedule from 1 to ``max_lag``.

    Used to sample MSD / VAC / Q curves densely at short lags and sparsely
    at long lags. Returns an empty array when ``max_lag`` < 1.
    """
    if max_lag < 1:
        return np.array([], dtype=int)
    vals = np.unique(np.clip(np.round(np.logspace(0, np.log10(max_lag), n)), 1, max_lag).astype(int))
    return vals


def _robust_polyfit_loglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Outlier-trimmed log-log linear fit; returns (slope, intercept)."""
    mask = (x > 0) & (y > 0)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return float("nan"), float("nan")
    lx, ly = np.log(x), np.log(y)
    slope, intercept, _, _, _ = stats.linregress(lx, ly)
    resid = np.abs(ly - (slope * lx + intercept))
    th = np.quantile(resid, 0.95)
    keep = resid <= th
    if keep.sum() >= 3:
        lx, ly = lx[keep], ly[keep]
        slope, intercept, _, _, _ = stats.linregress(lx, ly)
    return float(slope), float(intercept)


# ---------------------------------------------------------------------------
# Vectorized metric kernels
# ---------------------------------------------------------------------------


def _displacements_for_lag(
    pos_xp: Any,
    mask_xp: Any,
    lag: int,
) -> tuple[Any, Any]:
    """Return ``(d, valid)`` for displacement ``pos[t+lag] - pos[t]``.

    ``d`` is shape ``(T-lag, N, 3)``; ``valid`` is shape ``(T-lag, N)``.
    """
    d = pos_xp[lag:] - pos_xp[:-lag]
    valid = mask_xp[lag:] & mask_xp[:-lag]
    return d, valid


def _msd_curve(
    pos_xp: Any,
    mask_xp: Any,
    lags: np.ndarray,
    xp: Any,
    nbr_idx: Any | None = None,
    nbr_valid: Any | None = None,
) -> np.ndarray:
    """Mean squared displacement (or cage-relative MSD) for each lag.

    When ``nbr_idx`` and ``nbr_valid`` are provided, the per-particle
    displacement is corrected by the mean displacement of its neighbours
    over the same lag (cage-relative MSD).
    """
    T, N, _ = pos_xp.shape
    out = np.full(len(lags), np.nan, dtype=float)
    for li, lag in enumerate(lags):
        lag = int(lag)
        if lag < 1 or lag >= T:
            continue
        d, valid = _displacements_for_lag(pos_xp, mask_xp, lag)
        if nbr_idx is not None and nbr_valid is not None:
            cage = _cage_displacement(pos_xp, mask_xp, nbr_idx, nbr_valid, lag, xp)
            d = d - cage
            # Particles with zero valid neighbours get cage = NaN; drop them.
            cage_ok = ~xp.isnan(cage[..., 0])
            valid = valid & cage_ok
        dr2 = (d * d).sum(axis=-1)
        if not bool(valid.any()):
            continue
        out[li] = float(asnumpy(dr2[valid].mean()))
    return out


def _cage_displacement(
    pos_xp: Any,
    mask_xp: Any,
    nbr_idx: Any,
    nbr_valid: Any,
    lag: int,
    xp: Any,
) -> Any:
    """Mean displacement of each particle's neighbours over ``lag``.

    Returns shape ``(T-lag, N, 3)``. Slots with no valid neighbours are NaN.
    """
    T = pos_xp.shape[0]
    # Gather neighbour positions at time t and time t+lag.
    # nbr_idx: (T, N, k), pos: (T, N, 3)
    n_idx_t = nbr_idx[:-lag]  # (T-lag, N, k)
    nbr_v_t = nbr_valid[:-lag]  # (T-lag, N, k)
    t_arr = xp.arange(T - lag)[:, None, None]  # (T-lag, 1, 1)
    # Position of neighbour at its own time t.
    nbr_pos_t = pos_xp[t_arr, n_idx_t, :]  # (T-lag, N, k, 3)
    nbr_mask_t = mask_xp[t_arr, n_idx_t]  # (T-lag, N, k)
    # Position of the same neighbour index at time t+lag.
    nbr_pos_tplus = pos_xp[t_arr + lag, n_idx_t, :]
    nbr_mask_tplus = mask_xp[t_arr + lag, n_idx_t]
    valid = nbr_v_t & nbr_mask_t & nbr_mask_tplus  # (T-lag, N, k)
    disp = nbr_pos_tplus - nbr_pos_t  # (T-lag, N, k, 3)
    # Mean over valid neighbours; NaN where none.
    valid_f = valid.astype(disp.dtype)
    counts = valid_f.sum(axis=-1, keepdims=True)  # (T-lag, N, 1)
    sums = (disp * valid_f[..., None]).sum(axis=-2)  # (T-lag, N, 3)
    mean = xp.where(counts > 0, sums / xp.maximum(counts, 1), xp.nan)
    return mean


def _non_gaussian_curve(
    pos_xp: Any,
    mask_xp: Any,
    lags: np.ndarray,
) -> dict[int, float]:
    """alpha2 = 3 <dr^4> / (5 <dr^2>^2) - 1 at each lag."""
    T = pos_xp.shape[0]
    out: dict[int, float] = {}
    for lag in lags:
        lag = int(lag)
        if lag < 1 or lag >= T:
            out[lag] = float("nan")
            continue
        d, valid = _displacements_for_lag(pos_xp, mask_xp, lag)
        dr2 = (d * d).sum(axis=-1)
        if not bool(valid.any()):
            out[lag] = float("nan")
            continue
        dr2v = dr2[valid]
        n = int(asnumpy(dr2v.size))
        if n < 3:
            out[lag] = float("nan")
            continue
        m2 = float(asnumpy(dr2v.mean()))
        m4 = float(asnumpy((dr2v * dr2v).mean()))
        if m2 <= 0:
            out[lag] = float("nan")
            continue
        out[lag] = 3.0 * m4 / (5.0 * m2 * m2) - 1.0
    return out


def _vac_curve(
    vel_xp: Any,
    mask_xp: Any,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Velocity autocorrelation C_v(tau) = <v(t).v(t+tau)> / sqrt(<|v(t)|^2><|v(t+tau)|^2>).

    The denominator is the geometric mean of the per-origin speed variances over
    the SAME (t, t+tau)-valid subset used in the numerator. This Cauchy-Schwarz
    normalisation keeps |C_v| <= 1 even when the mean speed drifts over time (a
    plain <|v(t)|^2> denominator can push C_v(tau) above 1 for short-track or
    accelerating datasets).
    """
    T = vel_xp.shape[0]
    lags = np.arange(0, max_lag + 1, dtype=int)
    out = np.full(len(lags), np.nan, dtype=float)
    for li, lag in enumerate(lags):
        lag = int(lag)
        if lag >= T:
            continue
        if lag == 0:
            valid = mask_xp
            speed2 = (vel_xp * vel_xp).sum(axis=-1)
            if not bool(valid.any()):
                continue
            denom = float(asnumpy(speed2[valid].mean()))
            out[li] = 1.0 if denom > 0 else float("nan")
            continue
        v_t = vel_xp[:-lag]
        v_tplus = vel_xp[lag:]
        valid = mask_xp[:-lag] & mask_xp[lag:]
        if not bool(valid.any()):
            continue
        dot = (v_t * v_tplus).sum(axis=-1)
        speed2_t = (v_t * v_t).sum(axis=-1)
        speed2_tplus = (v_tplus * v_tplus).sum(axis=-1)
        num = float(asnumpy(dot[valid].mean()))
        den_t = float(asnumpy(speed2_t[valid].mean()))
        den_tplus = float(asnumpy(speed2_tplus[valid].mean()))
        denom = (den_t * den_tplus) ** 0.5
        out[li] = num / denom if denom > 0 else float("nan")
    return lags, out


def _polarization_per_time(vel_xp: Any, mask_xp: Any, xp: Any) -> np.ndarray:
    """Per-frame polarization P(t) = ||sum v_hat|| / N_present."""
    T = vel_xp.shape[0]
    out = np.full(T, np.nan, dtype=float)
    speed = xp.linalg.norm(vel_xp, axis=-1)  # (T, N)
    movers = mask_xp & (speed > 0)  # (T, N)
    counts = movers.sum(axis=-1)  # (T,)
    safe_speed = xp.where(speed > 0, speed, 1.0)
    vhat = vel_xp / safe_speed[..., None]  # (T, N, 3)
    vhat = xp.where(movers[..., None], vhat, 0.0)
    vec_sum = vhat.sum(axis=1)  # (T, 3)
    norms = xp.linalg.norm(vec_sum, axis=-1)  # (T,)
    counts_np = asnumpy(counts).astype(float)
    norms_np = asnumpy(norms).astype(float)
    out = np.where(counts_np > 0, norms_np / np.maximum(counts_np, 1.0), np.nan)
    return out


def _spatial_velocity_correlation_per_time(
    pos_xp: Any,
    vel_xp: Any,
    mask_xp: Any,
    bins: np.ndarray,
    xp: Any,
) -> np.ndarray:
    """Per-frame spatial velocity correlation Cvv(r), shape ``(T, B-1)``.

    Uses ``xp.bincount`` with weights for fully vectorized binning.
    """
    T, N, _ = pos_xp.shape
    B = len(bins) - 1
    out = np.full((T, B), np.nan, dtype=float)
    bins_xp = xp.asarray(bins)
    for t in range(T):
        m = mask_xp[t]
        if not bool(m.any()):
            continue
        idx = xp.where(m)[0]
        if int(idx.size) < 2:
            continue
        X = pos_xp[t][idx]
        V = vel_xp[t][idx]
        diff = X[:, None, :] - X[None, :, :]
        D = xp.sqrt((diff * diff).sum(axis=-1))
        VV = V @ V.T
        v2 = (V * V).sum(axis=-1).mean()
        v2f = float(asnumpy(v2))
        if not np.isfinite(v2f) or v2f <= 0:
            continue
        n = int(idx.size)
        # Upper-triangular pair indices.
        iu = xp.triu_indices(n, k=1)
        dvals = D[iu]
        vvvals = VV[iu]
        binned = xp.digitize(dvals, bins_xp) - 1
        inside = (binned >= 0) & (binned < B)
        if not bool(inside.any()):
            continue
        binned_in = binned[inside].astype(xp.int64)
        sums = xp.bincount(binned_in, weights=vvvals[inside], minlength=B)
        counts = xp.bincount(binned_in, minlength=B)
        c = xp.where(counts > 0, sums / xp.maximum(counts, 1), xp.asarray(np.nan, dtype=sums.dtype)) / v2f
        out[t] = asnumpy(c)
    return out


def _q_chi4_curves(
    pos_xp: Any,
    mask_xp: Any,
    a: float,
    lags: np.ndarray,
) -> tuple[dict[int, float], dict[int, float]]:
    """Self-overlap Q(a, dt) and four-point susceptibility chi4(dt).

    For each lag ``L``:
      - per-(t, i) overlap indicator q[t, i] = 1 if ||disp|| < a else 0,
        averaged over valid (t, i) gives Q(L).
      - chi4(L) = N_samples * (E[q^2] - E[q]^2) over the same valid set.
    """
    T = pos_xp.shape[0]
    Q: dict[int, float] = {}
    Chi4: dict[int, float] = {}
    a2 = float(a) * float(a)
    for lag in lags:
        lag = int(lag)
        if lag < 1 or lag >= T:
            Q[lag] = float("nan")
            Chi4[lag] = float("nan")
            continue
        d, valid = _displacements_for_lag(pos_xp, mask_xp, lag)
        dr2 = (d * d).sum(axis=-1)
        if not bool(valid.any()):
            Q[lag] = float("nan")
            Chi4[lag] = float("nan")
            continue
        q = (dr2 < a2).astype(d.dtype)
        qv = q[valid]
        n = int(asnumpy(qv.size))
        if n == 0:
            Q[lag] = float("nan")
            Chi4[lag] = float("nan")
            continue
        m1 = float(asnumpy(qv.mean()))
        m2 = float(asnumpy((qv * qv).mean()))
        Q[lag] = m1
        Chi4[lag] = float(n) * (m2 - m1 * m1)
    return Q, Chi4


def _t1_rate_per_time(
    nbr_idx: Any,
    nbr_valid: Any,
    mask_xp: Any,
    xp: Any,
) -> np.ndarray:
    """Per-(t -> t+1) topological neighbour-exchange rate.

    Returns ``(T-1,)`` array. Each value is the symmetric-difference count
    of edge sets at consecutive frames divided by max(1, number of cells
    present at time t). Edges are encoded as ``min(i, j) * (N+1) + max(i, j)``
    so set operations reduce to 1D ``xp.unique``.
    """
    T, N, _ = nbr_idx.shape
    out = np.full(max(0, T - 1), np.nan, dtype=float)
    encoded_per_t = []
    rows = xp.arange(N)[:, None]
    for t in range(T):
        valid = nbr_valid[t]
        if not bool(valid.any()):
            encoded_per_t.append(xp.zeros(0, dtype=xp.int64))
            continue
        # rows broadcast across k columns.
        row_idx = xp.broadcast_to(rows, nbr_idx[t].shape)
        a_idx = xp.minimum(row_idx, nbr_idx[t])
        b_idx = xp.maximum(row_idx, nbr_idx[t])
        enc = a_idx.astype(xp.int64) * xp.int64(N + 1) + b_idx.astype(xp.int64)
        enc = enc[valid]
        # Deduplicate (each edge appears twice, once per endpoint).
        encoded_per_t.append(xp.unique(enc))

    for t in range(T - 1):
        e0 = encoded_per_t[t]
        e1 = encoded_per_t[t + 1]
        if int(e0.size) == 0 and int(e1.size) == 0:
            out[t] = 0.0
            continue
        # Symmetric difference cardinality via concatenation + unique counts.
        cat = xp.concatenate([e0, e1])
        uniq, counts = xp.unique(cat, return_counts=True)
        sym_diff = int(asnumpy((counts == 1).sum()))
        n_present = int(asnumpy(mask_xp[t].sum()))
        out[t] = float(sym_diff) / float(max(1, n_present))
    return out


# ---------------------------------------------------------------------------
# Shape metrics (optional masks)
# ---------------------------------------------------------------------------


def _cell_shape_metrics_from_labels(
    lbl: np.ndarray,
    voxel_size: tuple[float, float, float],
) -> pd.DataFrame:
    """Per-label volume, approximate surface area, and shape index.

    ``voxel_size`` is in (z, y, x) micrometers. Surface area is approximated
    by counting boundary voxels and weighting by the average face area.
    """
    try:
        from scipy.ndimage import find_objects
        from skimage.morphology import ball, erosion
    except ImportError:
        return pd.DataFrame(columns=["label", "volume", "surface_area", "shape_index"])

    zsz, ysz, xsz = voxel_size
    lbl = np.asarray(lbl)
    results = []
    selem = ball(1)
    face_area_xy = xsz * ysz
    face_area_yz = ysz * zsz
    face_area_zx = zsz * xsz
    avg_face = (face_area_xy + face_area_yz + face_area_zx) / 3.0
    # SP6/SP7: one bincount pass for all per-label voxel counts instead of a
    # full-volume `lbl == lab` scan per label, and erode each label inside its
    # bounding box (cropped to a 1-voxel halo) instead of a full-volume erosion.
    # ``find_objects`` returns tight slices indexed by ``label - 1``; expanding
    # each slice by one real voxel reproduces the full-volume boundary exactly
    # (the halo lies outside the tight bbox so it is never this label), so the
    # surface_area / shape_index are numerically identical.
    if lbl.size == 0:
        return pd.DataFrame(columns=["label", "volume", "surface_area", "shape_index"])
    flat = lbl.ravel()
    nonzero = flat[flat > 0]
    counts = np.bincount(nonzero) if nonzero.size else np.zeros(0, dtype=np.intp)
    objects = find_objects(lbl)
    shape = lbl.shape
    for lab in range(1, len(objects) + 1):
        sl = objects[lab - 1]
        if sl is None:
            continue
        vol_vox = int(counts[lab]) if lab < counts.size else 0
        if vol_vox == 0:
            continue
        vol_um3 = vol_vox * zsz * ysz * xsz
        halo = tuple(slice(max(0, s.start - 1), min(shape[a], s.stop + 1)) for a, s in enumerate(sl))
        m = lbl[halo] == lab
        er = erosion(m, selem)
        boundary_vox = int((m & (~er)).sum())
        # Each boundary voxel contributes ~one face on average; use the mean
        # of the three orthogonal face areas to avoid systematic bias.
        sa_um2 = boundary_vox * avg_face
        shape_index = sa_um2 / (vol_um3 ** (2.0 / 3.0)) if vol_um3 > 0 else float("nan")
        results.append(
            {
                "label": int(lab),
                "volume": vol_um3,
                "surface_area": sa_um2,
                "shape_index": shape_index,
            }
        )
    return pd.DataFrame(results)


def _count_positive_labels(lbl: np.ndarray) -> int:
    """Number of distinct positive labels in a segmentation mask.

    Background (0) is ignored, so this counts the segmented nuclei/cells in a
    single timepoint's label image.
    """
    labs = np.unique(np.asarray(lbl))
    return int((labs > 0).sum())


def _nuclei_volume_per_time(df: pd.DataFrame) -> list[dict[str, float]]:
    """Per-timepoint nucleus-volume summary from the tracked-cell table.

    Uses the ``volume_um3`` column (nucleus voxel count x voxel volume) to
    report mean / median nucleus volume and the cell count at each timepoint.
    A dip in mean volume mid-timelapse (e.g. G1 enrichment or mechanical
    compression) can explain a tracked-count dip: smaller / dimmer nuclei are
    more easily merged or missed by segmentation while the true cell number
    and the shell radius keep growing.

    Returns an empty list if ``volume_um3`` / ``timepoint`` are unavailable.
    """
    if df is None or len(df) == 0 or "volume_um3" not in df.columns or "timepoint" not in df.columns:
        return []
    out: list[dict[str, float]] = []
    for t, g in df.groupby("timepoint"):
        vals = pd.to_numeric(g["volume_um3"], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        out.append(
            {
                "timepoint": int(t),
                "mean_volume_um3": float(np.mean(vals)) if vals.size else float("nan"),
                "median_volume_um3": float(np.median(vals)) if vals.size else float("nan"),
                "n_cells": int(vals.size),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------


def _run_fluidization_analysis(
    tracks_path: Path,
    nuclei_dir: str | None,
    nuclei_template: str | None,
    cells_dir: str | None,
    cells_template: str | None,
    t_start: int,
    t_end: int | None,
    k_neighbors: int,
    a_fraction: float,
    voxel_zyx: tuple[float, float, float],
    tables_dir: Path,
    metadata_dir: Path,
    xp: Any,
    metric_families: set[str] | None = None,
    fit_sphere_flag: bool = True,
    max_off_sphere: float = 10.0,
    drift_mode: str = "per_frame_mean",
    reference_track_ids: list[int] | None = None,
    vac_min_track_length: int = 0,
    frame_interval_min: float = 1.0,
    streamline_time_window: int = 1,
) -> dict[str, Any]:
    """Run the full pipeline and return the in-memory results dict.

    ``metric_families`` selects which families to compute; default = all.
    Sphere fitting + drift removal happen before any kinematics.

    ``frame_interval_min`` is the timelapse interval in minutes between
    consecutive timepoints; velocities are divided by it so the ``v/vr/vt``
    columns come out in um/min (it defaults to 1.0 -> um/frame).
    """
    dt = frame_interval_min if frame_interval_min > 0 else 1.0
    from bfs2.plugins._fluidization_geometry import (
        fit_sphere,
    )

    if metric_families is None:
        metric_families = {
            "kinematics",
            "glassy_dynamics",
            "collective_motion",
            "rearrangement",
            "velocity_gradient",
            "structural",
            "shape",
            "spherical",
            "diagnostics",
        }
    if reference_track_ids is None:
        reference_track_ids = []
    df = _load_tracks_json(tracks_path, voxel_zyx=voxel_zyx)
    if t_start is not None:
        df = df[df["timepoint"] >= t_start]
    if t_end is not None:
        df = df[df["timepoint"] <= t_end]
    df = df.reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No tracks in the specified timepoint range")

    # ------------------------------------------------------------------
    # Sphere fit per timepoint + outlier filter
    # ------------------------------------------------------------------
    sphere_per_time: list[dict[str, Any]] = []
    distance_to_sphere = np.full(len(df), np.nan, dtype=float)
    # Snapshot before the off-sphere outlier filter mutates ``df``. The volume
    # and raw-vs-tracked diagnostics must use this population so they line up
    # with ``sphere_per_time["n_cells"]`` and the raw mask label counts (both
    # unfiltered); using the filtered table would manufacture the very dip /
    # gap these plots are meant to diagnose when ``max_off_sphere_um > 0``.
    df_before_off_sphere_filter = df.copy()
    if fit_sphere_flag:
        for t, g in df.groupby("timepoint"):
            pts = g[["z", "y", "x"]].to_numpy()
            centre, radius, residuals = fit_sphere(pts)
            distance_to_sphere[g.index.to_numpy()] = residuals
            sphere_per_time.append(
                {
                    "timepoint": int(t),
                    "centre_z": float(centre[0]),
                    "centre_y": float(centre[1]),
                    "centre_x": float(centre[2]),
                    "radius": float(radius),
                    "n_cells": int(g.shape[0]),
                    "residual_rms": float(np.sqrt(np.nanmean(residuals**2)))
                    if np.any(np.isfinite(residuals))
                    else float("nan"),
                }
            )
        df["distance_to_sphere"] = distance_to_sphere
        if max_off_sphere > 0:
            # Skip the filter when the sphere fit is unreliable (residual RMS
            # comparable to or larger than the radius itself). This guards
            # against e.g. flat or scattered-cube point clouds where the
            # fit produces a meaningless centre and would otherwise drop
            # every cell.
            fit_quality = []
            for s in sphere_per_time:
                R = s["radius"]
                rms = s["residual_rms"]
                if np.isfinite(R) and R > 0 and np.isfinite(rms):
                    fit_quality.append(rms / R)
            mean_fit_ratio = float(np.mean(fit_quality)) if fit_quality else float("inf")
            if mean_fit_ratio < 0.5:
                keep = (~np.isfinite(distance_to_sphere)) | (np.abs(distance_to_sphere) <= max_off_sphere)
                dropped = df.loc[~keep].copy()
                df = df.loc[keep].reset_index(drop=True)
                distance_to_sphere = df["distance_to_sphere"].to_numpy()
                if len(dropped) > 0:
                    _safe_to_csv(
                        dropped[["timepoint", "track_id", "z", "y", "x", "distance_to_sphere"]],
                        tables_dir / "outlier_filter_log.csv",
                        index=False,
                    )
            else:
                logger.info(
                    "Sphere-fit residual RMS / R = %.2f exceeds 0.5; skipping "
                    "off-sphere outlier filter (no spherical structure detected).",
                    mean_fit_ratio,
                )
    sphere_df = pd.DataFrame(sphere_per_time)
    if len(sphere_df) > 0:
        # Append density columns.
        with np.errstate(invalid="ignore", divide="ignore"):
            sphere_df["surface_density"] = sphere_df["n_cells"] / (4.0 * np.pi * sphere_df["radius"] ** 2)
            sphere_df["volume_density"] = sphere_df["n_cells"] / (4.0 / 3.0 * np.pi * sphere_df["radius"] ** 3)
        _safe_to_csv(sphere_df, tables_dir / "sphere_fit_per_time.csv", index=False)

    # Per-timepoint nucleus volume (tests whether nuclei shrink mid-timelapse,
    # which can drive a tracked-count dip via under-segmentation). Computed on
    # the pre-outlier-filter df so it lines up with the sphere n_cells.
    nuclei_volume_per_time = _nuclei_volume_per_time(df_before_off_sphere_filter)
    if nuclei_volume_per_time:
        _safe_to_csv(pd.DataFrame(nuclei_volume_per_time), tables_dir / "nuclei_volume_per_time.csv", index=False)

    # ------------------------------------------------------------------
    # Drift removal mode
    # ------------------------------------------------------------------
    drift_diag: dict[str, Any] = {}
    df_corr = _apply_drift_removal(
        df,
        mode=drift_mode,
        reference_track_ids=reference_track_ids,
        sphere_per_time=sphere_per_time,
        xp=xp,
        diag_out=drift_diag,
    )
    center = np.array(
        [
            df_corr["z_corr"].median(),
            df_corr["y_corr"].median(),
            df_corr["x_corr"].median(),
        ]
    )
    df_corr = _spherical_decompose(df_corr, center=center)

    df_vel = _compute_velocities(df_corr, dt=dt)
    tracks_csv = tables_dir / "tracks_corrected_with_velocities.csv"
    _safe_to_csv(df_vel, tracks_csv, index=False)

    # Build dense (T, N, 3) tensors on the chosen backend.
    times, _tids, pos_np, mask_np = _build_position_tensor(df_vel)
    _, _, vel_np, _ = _build_position_tensor(df_vel, cols=("vz", "vy", "vx"))
    # Velocities default to zero (not NaN) for present points where gradient
    # was undefined; replace NaN-from-missing slots with 0 too so reductions
    # behave.
    vel_np = np.where(mask_np[..., None], np.nan_to_num(vel_np, nan=0.0), 0.0)

    pos_xp = xp.asarray(pos_np)
    mask_xp = xp.asarray(mask_np)
    vel_xp = xp.asarray(vel_np)

    nbr_idx, nbr_valid = _build_neighbour_tensor(pos_np, mask_np, k=k_neighbors, xp=xp)

    # Median nearest-neighbour distance for cage length.
    nn_dists: list[float] = []
    for t in range(len(times)):
        present = np.flatnonzero(mask_np[t])
        if present.size < 2:
            continue
        Xt = xp.asarray(pos_np[t, present, :])
        _, d2 = _knn_indices(Xt, k=1, xp=xp)
        if int(d2.shape[1]) == 0:
            continue
        nn_dists.append(float(asnumpy(xp.sqrt(d2[:, 0]).mean())))
    median_nn = float(np.median(nn_dists)) if nn_dists else float("nan")
    a_len = a_fraction * median_nn if np.isfinite(median_nn) else float("nan")

    # Lag schedule.
    track_lengths = df_vel.groupby("track_id")["timepoint"].agg(lambda s: s.max() - s.min())
    max_track_span = int(track_lengths.max()) if len(track_lengths) > 0 else 0
    lags = _logspace_lags(max(1, max_track_span // 2), n=15)

    # MSD / cage-relative MSD.
    msd_vals = _msd_curve(pos_xp, mask_xp, lags, xp)
    crmsd_vals = _msd_curve(pos_xp, mask_xp, lags, xp, nbr_idx=nbr_idx, nbr_valid=nbr_valid)
    alpha, logc = _robust_polyfit_loglog(lags.astype(float), msd_vals.astype(float))

    # Non-Gaussian parameter at representative lags.
    if len(lags) > 0:
        rep_lags = np.unique(np.clip([1, max(1, int(len(lags) / 3)), int(lags[-1])], 1, int(lags[-1])))
    else:
        rep_lags = np.array([], dtype=int)
    alpha2_curve = _non_gaussian_curve(pos_xp, mask_xp, rep_lags)
    alpha2_vals = {f"L={int(lag)}": alpha2_curve[int(lag)] for lag in rep_lags}

    # Velocity autocorrelation.
    max_lag = min(int(lags[-1]), 50) if len(lags) > 0 else 10
    vac_lags, vac = _vac_curve(vel_xp, mask_xp, max_lag=max_lag)

    # Spatial velocity correlation.
    if np.isfinite(median_nn) and median_nn > 0:
        bins = np.linspace(0, 10 * median_nn, 21)
    else:
        bins = np.linspace(0, 100.0, 21)
    rs = 0.5 * (bins[:-1] + bins[1:])
    C_per_time = _spatial_velocity_correlation_per_time(pos_xp, vel_xp, mask_xp, bins, xp)
    if C_per_time.size > 0 and np.any(np.isfinite(C_per_time)):
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                C_mean = np.nanmean(C_per_time, axis=0)
    else:
        C_mean = np.full(len(rs), np.nan)
    xi_v = float("nan")
    if np.any(np.isfinite(C_mean)):
        below = np.where(C_mean < 1.0 / np.e)[0]
        if len(below) > 0:
            xi_v = float(rs[below[0]])

    # Polarization per timepoint.
    pol = _polarization_per_time(vel_xp, mask_xp, xp)

    # T1-like neighbour exchange rate.
    t1_rates = _t1_rate_per_time(nbr_idx, nbr_valid, mask_xp, xp)
    t1_list: list[tuple[int, float]] = [
        (int(times[t]), float(t1_rates[t])) for t in range(len(t1_rates)) if np.isfinite(t1_rates[t])
    ]

    # Q and chi4.
    if np.isfinite(a_len) and a_len > 0 and len(lags) > 0:
        Q_curve, Chi4_curve = _q_chi4_curves(pos_xp, mask_xp, a=a_len, lags=lags)
    else:
        Q_curve, Chi4_curve = ({}, {})

    # ------------------------------------------------------------------
    # NEW glassy-dynamics metrics: F_s(q*, lag), tau_alpha, Van Hove, xi_4
    # ------------------------------------------------------------------
    fs_vals: np.ndarray = np.array([])
    tau_alpha_fs = float("nan")
    tau_alpha_q = float("nan")
    van_hove_per_lag: dict[int, dict[str, np.ndarray]] = {}
    g4_per_lag: dict[int, np.ndarray] = {}
    xi4_per_lag: dict[int, float] = {}
    q_star = float("nan")
    if "glassy_dynamics" in metric_families and len(lags) > 0:
        if np.isfinite(median_nn) and median_nn > 0:
            q_star = float(2.0 * np.pi / median_nn)
            fs_vals = fs_curve(pos_xp, mask_xp, lags, q_star=q_star, xp=xp)
            tau_alpha_fs = crossing_lag(lags.astype(float) * dt, fs_vals, 1.0 / np.e)
        if Q_curve:
            q_lags_arr = np.array(sorted(Q_curve.keys()), dtype=float)
            q_vals_arr = np.array([Q_curve[int(L)] for L in q_lags_arr], dtype=float)
            tau_alpha_q = crossing_lag(q_lags_arr * dt, q_vals_arr, 1.0 / np.e)
        # Van Hove + xi_4 at representative lags only.
        if len(rep_lags) > 0 and np.isfinite(median_nn) and median_nn > 0:
            vh_bins = np.linspace(0, 5.0 * median_nn, 41)
            for L in rep_lags:
                vh_counts = van_hove_histogram(pos_xp, mask_xp, int(L), vh_bins)
                van_hove_per_lag[int(L)] = {
                    "bin_edges": vh_bins,
                    "counts": vh_counts,
                }
            if np.isfinite(a_len) and a_len > 0:
                g4_bins = np.linspace(0, 6.0 * median_nn, 21)
                for L in rep_lags:
                    g4_curve, xi4 = g4_curve_and_xi(pos_xp, mask_xp, int(L), a=a_len, bins=g4_bins, xp=xp)
                    g4_per_lag[int(L)] = g4_curve
                    xi4_per_lag[int(L)] = xi4

    # ------------------------------------------------------------------
    # NEW kinematics: D_eff, tau_cage, persistence
    # ------------------------------------------------------------------
    tau_cage = float("nan")
    d_eff = float("nan")
    persistence_time = float("nan")
    persistence_length = float("nan")
    mean_speed = float(df_vel["v"].mean()) if len(df_vel) > 0 else float("nan")
    if "kinematics" in metric_families:
        # Lags carry physical time (minutes) so tau_cage is in min and D_eff in
        # um^2/min, consistent with the um/min velocity. dt=1 -> frame units.
        tau_cage = tau_cage_from_msd(lags.astype(float) * dt, msd_vals)
        d_eff = d_eff_from_msd(lags.astype(float) * dt, msd_vals, tau_cage)
    if "collective_motion" in metric_families and len(vac_lags) > 0:
        persistence_time, persistence_length = persistence_from_vac(vac_lags.astype(float) * dt, vac, mean_speed)

    # Per-cell persistence ratio (path length / end-to-end displacement).
    persistence_ratio = np.array([])
    if "kinematics" in metric_families:
        from bfs2.plugins._fluidization_kernels import persistence_ratio_per_cell

        persistence_ratio = persistence_ratio_per_cell(pos_xp, mask_xp)

    # ------------------------------------------------------------------
    # NEW rearrangement: neighbour survival
    # ------------------------------------------------------------------
    neighbour_survival = np.array([])
    if "rearrangement" in metric_families and len(lags) > 0:
        neighbour_survival = neighbour_survival_curve(nbr_idx, nbr_valid, mask_xp, lags, xp)

    # ------------------------------------------------------------------
    # NEW velocity gradient: strain rate, vorticity, divergence
    # ------------------------------------------------------------------
    grad_results: dict[str, np.ndarray] = {}
    if "velocity_gradient" in metric_families and len(times) > 0:
        grad_results = velocity_gradient_per_cell(pos_xp, vel_xp, mask_xp, nbr_idx, nbr_valid, xp)

    # ------------------------------------------------------------------
    # NEW structural: g(r), Q_4/Q_6, local density
    # ------------------------------------------------------------------
    g_of_r = np.array([])
    g_of_r_bins = np.array([])
    q4_per_cell = np.array([])
    q6_per_cell = np.array([])
    local_density = np.array([])
    if "structural" in metric_families and len(times) > 0:
        if np.isfinite(median_nn) and median_nn > 0:
            g_of_r_bins = np.linspace(0.5 * median_nn, 6.0 * median_nn, 41)
            g_of_r = pair_correlation_per_time(pos_xp, mask_xp, g_of_r_bins, xp)
        local_density = local_density_per_time(pos_xp, mask_xp, k=k_neighbors, xp=xp)
        q4_per_cell = steinhardt_ql_per_cell(pos_xp, mask_xp, nbr_idx, nbr_valid, ell=4, xp=xp)
        q6_per_cell = steinhardt_ql_per_cell(pos_xp, mask_xp, nbr_idx, nbr_valid, ell=6, xp=xp)

    # Optional shape index (with NEW per-cell aspect ratio + nematic S).
    shape_metrics = pd.DataFrame(
        columns=["label", "volume", "surface_area", "shape_index", "aspect_ratio", "timepoint"]
    )
    nematic_S_per_time: list[tuple[int, float]] = []
    # (Z, Y, X) shape of the segmentation masks, captured from whichever masks
    # we read so 3D overlay TIFs can be rasterised into the same voxel grid.
    mask_shape: tuple[int, int, int] | None = None
    do_shape = "shape" in metric_families and bool(cells_dir) and bool(cells_template)
    if do_shape:
        try:
            from skimage.io import imread
        except ImportError:
            imread = None
        if imread is not None:
            for t in times:
                try:
                    name = cells_template.format(t=int(t))
                except Exception:
                    continue
                fpath = os.path.join(cells_dir, name)
                if os.path.exists(fpath):
                    lbl = imread(fpath)
                    if lbl.ndim > 3:
                        lbl = lbl[..., 0]
                    if mask_shape is None and lbl.ndim == 3:
                        mask_shape = tuple(int(v) for v in lbl.shape)  # type: ignore[assignment]
                    dfshape = _cell_shape_metrics_from_labels(lbl, voxel_zyx)
                    # Aspect ratio + long-axis vector per cell. SP7: resolve each
                    # label's bbox once (one pass) so the PCA scans only the
                    # label's bounding box, not the full volume per label.
                    from scipy.ndimage import find_objects

                    _objects = find_objects(lbl)
                    axes = []
                    aspects = []
                    for lab in dfshape["label"].astype(int).tolist():
                        _bb = _objects[lab - 1] if 0 < lab <= len(_objects) else None
                        u, ar = cell_axes_from_label(lbl, label_id=lab, voxel_size=voxel_zyx, bbox=_bb)
                        axes.append(u)
                        aspects.append(ar)
                    if len(dfshape) > 0:
                        dfshape["aspect_ratio"] = aspects
                        dfshape["timepoint"] = int(t)
                        shape_metrics = pd.concat([shape_metrics, dfshape], ignore_index=True)
                        if axes:
                            S = nematic_order_from_axes(np.asarray(axes))
                            nematic_S_per_time.append((int(t), S))
            if len(shape_metrics) > 0:
                _safe_to_csv(shape_metrics, tables_dir / "cell_shape_metrics.csv", index=False)

    # Raw (segmentation) vs tracked nucleus count per timepoint. The raw count
    # comes from the nuclei label masks; the tracked count is the number of
    # cells that survived into the analysis table. If both dip together the
    # mid-timelapse count drop is a segmentation artefact (merges / misses,
    # e.g. when nuclei shrink); if only the tracked count dips it is a tracking
    # gap. Requires nuclei masks; skipped silently otherwise.
    nuclei_count_raw_vs_tracked: list[dict[str, Any]] = []
    if nuclei_dir and nuclei_template:
        try:
            from skimage.io import imread as _imread_nuclei
        except ImportError:
            _imread_nuclei = None
        if _imread_nuclei is not None:
            # Pre-off-sphere population so the tracked count aligns with the raw
            # mask label count (also unfiltered).
            tracked_by_t = {int(t): int(c) for t, c in df_before_off_sphere_filter.groupby("timepoint").size().items()}
            for t in times:
                try:
                    name = nuclei_template.format(t=int(t))
                except Exception:
                    continue
                fpath = os.path.join(nuclei_dir, name)
                if not os.path.exists(fpath):
                    continue
                lbl = _imread_nuclei(fpath)
                if lbl.ndim > 3:
                    lbl = lbl[..., 0]
                if mask_shape is None and lbl.ndim == 3:
                    mask_shape = tuple(int(v) for v in lbl.shape)  # type: ignore[assignment]
                nuclei_count_raw_vs_tracked.append(
                    {
                        "timepoint": int(t),
                        "raw_label_count": _count_positive_labels(lbl),
                        "tracked_count": int(tracked_by_t.get(int(t), 0)),
                    }
                )
            if nuclei_count_raw_vs_tracked:
                _safe_to_csv(
                    pd.DataFrame(nuclei_count_raw_vs_tracked),
                    tables_dir / "nuclei_count_raw_vs_tracked.csv",
                    index=False,
                )

    # Summary JSON.
    def _safe_float(v: Any) -> Any:
        """JSON-safe coercion: returns the float if finite, else None."""
        if isinstance(v, (int, float)) and np.isfinite(v):
            return float(v)
        return None

    # Shape index summary statistics + p_0 jamming classification.
    shape_summary_stats = shape_index_summary(shape_metrics)

    # ------------------------------------------------------------------
    # NEW (v3.1): diagnostics + velocity PDF + VAC variants + geodesic +
    # extras (eccentricity, drift fraction, Helmholtz, orientation corr)
    # ------------------------------------------------------------------
    from bfs2.plugins._fluidization_geometry import (
        helmholtz_decompose_latlon,
    )
    from bfs2.plugins._fluidization_kernels import (
        apparent_drift_fraction_per_time,
        c_long_geodesic,
        cumulative_matched_translation,
        geodesic_correlation,
        spherical_flow_field,
        spheroid_eccentricity_per_time,
        velocity_orientation_correlation,
        velocity_pdf,
    )

    diag_paths: dict[str, Path] = {}

    # Per-frame Kabsch rotation axis-angle (only produced in rigid_body_rotation
    # drift mode); documented as ``rigid_body_rotation_axis``.
    rba = drift_diag.get("rigid_body_rotation_axis")
    if rba:
        rba_csv = tables_dir / "rigid_body_rotation_axis.csv"
        _safe_to_csv(pd.DataFrame(rba), rba_csv, index=False)
        diag_paths["rigid_body_rotation_axis_csv"] = rba_csv

    # Velocity PDF (CSV always; cheap).
    speed_max = float(df_vel["v"].max()) if len(df_vel) else 1.0
    pdf_bins = np.linspace(0.0, max(speed_max * 1.1, 1e-6), 41)
    pdf_centres, pdf_density = velocity_pdf(df_vel, pdf_bins)
    pdf_csv = tables_dir / "velocity_pdf.csv"
    _safe_to_csv(pd.DataFrame({"speed": pdf_centres, "density": pdf_density}), pdf_csv, index=False)
    diag_paths["velocity_pdf_csv"] = pdf_csv

    # Diagnostics.
    cumulative_translation = np.zeros((0, 3), dtype=float)
    drift_fraction = np.array([], dtype=float)
    eccentricity = np.zeros((0, 4), dtype=float)
    if "diagnostics" in metric_families:
        cumulative_translation = cumulative_matched_translation(pos_xp, mask_xp)
        ct_csv = tables_dir / "cumulative_translation.csv"
        _safe_to_csv(
            pd.DataFrame(
                {
                    "timepoint": [int(t) for t in times],
                    "cum_dz": cumulative_translation[:, 0],
                    "cum_dy": cumulative_translation[:, 1],
                    "cum_dx": cumulative_translation[:, 2],
                }
            ),
            ct_csv,
            index=False,
        )
        diag_paths["cumulative_translation_csv"] = ct_csv

        drift_fraction = apparent_drift_fraction_per_time(vel_xp, mask_xp, xp)
        adf_csv = tables_dir / "apparent_drift_fraction.csv"
        _safe_to_csv(
            pd.DataFrame({"timepoint": [int(t) for t in times], "apparent_drift_fraction": drift_fraction}),
            adf_csv,
            index=False,
        )
        diag_paths["apparent_drift_fraction_csv"] = adf_csv

        eccentricity = spheroid_eccentricity_per_time(pos_xp, mask_xp)
        ecc_csv = tables_dir / "spheroid_eccentricity_per_time.csv"
        _safe_to_csv(
            pd.DataFrame(
                {
                    "timepoint": [int(t) for t in times],
                    "lambda1": eccentricity[:, 0],
                    "lambda2": eccentricity[:, 1],
                    "lambda3": eccentricity[:, 2],
                    "eccentricity": eccentricity[:, 3],
                }
            ),
            ecc_csv,
            index=False,
        )
        diag_paths["spheroid_eccentricity_csv"] = ecc_csv

        # Distance-to-sphere histogram heatmap (frame x bins).
        if fit_sphere_flag and "distance_to_sphere" in df.columns:
            d2s_bins = np.linspace(-30.0, 30.0, 31)
            d2s_centres = 0.5 * (d2s_bins[:-1] + d2s_bins[1:])
            heatmap = np.zeros((len(times), len(d2s_centres)), dtype=float)
            for ti, t in enumerate(times):
                vals = df.loc[df["timepoint"] == int(t), "distance_to_sphere"].to_numpy()
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                hist, _ = np.histogram(vals, bins=d2s_bins, density=True)
                heatmap[ti] = hist
            d2s_csv = tables_dir / "distance_to_sphere_histogram.csv"
            wide = pd.DataFrame(heatmap, columns=[f"bin_{i}" for i in range(len(d2s_centres))])
            wide.insert(0, "timepoint", [int(t) for t in times])
            _safe_to_csv(wide, d2s_csv, index=False)
            diag_paths["distance_to_sphere_histogram_csv"] = d2s_csv

    # VAC variants: (raw | drift-removed) x (all | min-track-length).
    vac_variants = {}
    if "collective_motion" in metric_families:
        # Already have drift-corrected vac (computed earlier as `vac`).
        vac_variants["vac_corr_all"] = vac
        # Raw VAC: build vel tensor from RAW (z, y, x) deltas (re-use _compute_velocities
        # by temporarily aliasing _corr to raw).
        df_raw = df.copy()
        df_raw["z_corr"] = df_raw["z"]
        df_raw["y_corr"] = df_raw["y"]
        df_raw["x_corr"] = df_raw["x"]
        # Need erz, ery, erx so _compute_velocities works.
        df_raw_corr = _spherical_decompose(df_raw, center=center)
        df_raw_vel = _compute_velocities(df_raw_corr, dt=dt)
        _, _, vel_raw_np, _ = _build_position_tensor(df_raw_vel, cols=("vz", "vy", "vx"))
        vel_raw_np = np.where(mask_np[..., None], np.nan_to_num(vel_raw_np, nan=0.0), 0.0)
        vel_raw_xp = xp.asarray(vel_raw_np)
        _, vac_raw_all = _vac_curve(vel_raw_xp, mask_xp, max_lag=max_lag)
        vac_variants["vac_raw_all"] = vac_raw_all

        # Long-track filtering.
        if vac_min_track_length > 0:
            track_lengths_full = df_vel.groupby("track_id").size()
            long_tids = set(track_lengths_full[track_lengths_full >= vac_min_track_length].index.astype(int))
            if long_tids:
                _tids_sorted = sorted(df_vel["track_id"].unique())
                tid_idx = {int(tid): i for i, tid in enumerate(_tids_sorted)}
                long_cols = np.array([tid_idx[t] for t in long_tids if t in tid_idx], dtype=int)
                long_mask = np.zeros_like(mask_np)
                long_mask[:, long_cols] = mask_np[:, long_cols]
                long_mask_xp = xp.asarray(long_mask)
                _, vac_corr_long = _vac_curve(vel_xp, long_mask_xp, max_lag=max_lag)
                _, vac_raw_long = _vac_curve(vel_raw_xp, long_mask_xp, max_lag=max_lag)
                vac_variants["vac_corr_long"] = vac_corr_long
                vac_variants["vac_raw_long"] = vac_raw_long

        vac_csv = tables_dir / "vac_variants.csv"
        df_vac = pd.DataFrame({"lag": vac_lags})
        for k, v in vac_variants.items():
            df_vac[k] = v
        _safe_to_csv(df_vac, vac_csv, index=False)
        diag_paths["vac_variants_csv"] = vac_csv

    # Velocity-orientation correlation (cheap; doesn't require sphere).
    orient_corr = np.array([])
    orient_bins = np.array([])
    if "collective_motion" in metric_families and np.isfinite(median_nn) and median_nn > 0:
        orient_bins = np.linspace(0, 10 * median_nn, 21)
        orient_corr = velocity_orientation_correlation(pos_xp, vel_xp, mask_xp, orient_bins, xp)
        oc_csv = tables_dir / "velocity_orientation_correlation.csv"
        oc_centres = 0.5 * (orient_bins[:-1] + orient_bins[1:])
        _safe_to_csv(pd.DataFrame({"r": oc_centres, "cos_theta": orient_corr}), oc_csv, index=False)
        diag_paths["velocity_orientation_correlation_csv"] = oc_csv

    # Spherical / geodesic metrics.
    geodesic_results: dict[str, Any] = {}
    if "spherical" in metric_families and fit_sphere_flag and sphere_per_time:
        # Build per-timepoint position/velocity arrays + centres + radii.
        pos_per_t: list[np.ndarray] = []
        vel_per_t: list[np.ndarray] = []
        centres_per_t: list[np.ndarray] = []
        radii_per_t: list[float] = []
        # Track the actual timepoint for every retained frame so downstream
        # overlays/videos can pair each flow field with its true time. Frames
        # are skipped below (<4 cells or a failed sphere fit), so an index-based
        # ``times`` list would mis-pair time/sphere with each flow field.
        times_per_frame: list[int] = []
        for ti, _t in enumerate(times):
            present = mask_np[ti]
            X = pos_np[ti, present, :]
            V = vel_np[ti, present, :]
            # Fit the sphere in the SAME (drift-corrected) frame as the
            # positions being projected. ``sphere_per_time`` stores the centre
            # in the RAW frame; reusing it here would offset ``pos - centre`` by
            # the drift-removal translation, collapsing every cell into one
            # small lat/lon patch ("one corner") instead of spanning the sphere.
            if X.shape[0] < 4:
                continue
            centre_c, radius_c, _residuals = fit_sphere(X)
            if not np.isfinite(radius_c) or radius_c <= 0:
                continue
            pos_per_t.append(X)
            vel_per_t.append(V)
            centres_per_t.append(np.asarray(centre_c, dtype=float))
            radii_per_t.append(float(radius_c))
            times_per_frame.append(int(_t))

        if pos_per_t:
            mean_R = float(np.mean(radii_per_t))
            geo_bins = np.linspace(0.0, np.pi * mean_R, 31)  # 0 -> half-circumference
            cvv_geo = geodesic_correlation(pos_per_t, vel_per_t, centres_per_t, radii_per_t, geo_bins, mode="Cvv")
            g_geo = geodesic_correlation(pos_per_t, vel_per_t, centres_per_t, radii_per_t, geo_bins, mode="g")
            cl_geo = c_long_geodesic(pos_per_t, vel_per_t, centres_per_t, radii_per_t, geo_bins)
            centres = 0.5 * (geo_bins[:-1] + geo_bins[1:])
            cvv_geo_csv = tables_dir / "Cvv_geodesic.csv"
            _safe_to_csv(pd.DataFrame({"s": centres, "Cvv": cvv_geo}), cvv_geo_csv, index=False)
            diag_paths["Cvv_geodesic_csv"] = cvv_geo_csv

            g_geo_csv = tables_dir / "g_of_r_geodesic.csv"
            _safe_to_csv(pd.DataFrame({"s": centres, "g_s": g_geo}), g_geo_csv, index=False)
            diag_paths["g_of_r_geodesic_csv"] = g_geo_csv

            cl_geo_csv = tables_dir / "C_long_geodesic.csv"
            _safe_to_csv(pd.DataFrame({"s": centres, "C_long": cl_geo}), cl_geo_csv, index=False)
            diag_paths["C_long_geodesic_csv"] = cl_geo_csv

            # Spherical flow field: regrid + Helmholtz decomposition.
            sff = spherical_flow_field(pos_per_t, vel_per_t, centres_per_t, n_lat=18, n_lon=36)
            # Per-frame flow fields for the streamline animation, on a coarser
            # 9x18 grid. ``streamline_time_window`` (W) pools a centred window of
            # W timepoints per frame: W=1 = instantaneous (default), larger W =
            # denser/smoother (more cells per bin), W>=T -> the time average.
            sff_per_frame: list[dict[str, np.ndarray]] = []
            n_t = len(pos_per_t)
            half = max(0, int(streamline_time_window) - 1) // 2
            # t_idx, not k: the vac_variants loop above binds `k` to a str.
            for t_idx in range(n_t):
                lo = max(0, t_idx - half)
                hi = min(n_t, t_idx + half + 1)
                sff_per_frame.append(
                    spherical_flow_field(pos_per_t[lo:hi], vel_per_t[lo:hi], centres_per_t[lo:hi], n_lat=9, n_lon=18)
                )
            sff_long = []
            for i, lat in enumerate(sff["lats"]):
                for j, lon in enumerate(sff["lons"]):
                    sff_long.append(
                        {
                            "latitude": float(lat),
                            "longitude": float(lon),
                            "v_lat": float(sff["v_lat_mean"][i, j]),
                            "v_lon": float(sff["v_lon_mean"][i, j]),
                            "magnitude": float(sff["magnitude"][i, j]),
                            "angle_rad": float(sff["angle_rad"][i, j]),
                        }
                    )
            sff_csv = tables_dir / "spherical_flow_field.csv"
            _safe_to_csv(pd.DataFrame(sff_long), sff_csv, index=False)
            diag_paths["spherical_flow_field_csv"] = sff_csv

            # Helmholtz decomposition of the time-averaged tangent flow.
            v_lat_filled = np.nan_to_num(sff["v_lat_mean"], nan=0.0)
            v_lon_filled = np.nan_to_num(sff["v_lon_mean"], nan=0.0)
            div, curl = helmholtz_decompose_latlon(v_lat_filled, v_lon_filled, sff["lats"], sff["lons"], mean_R)
            helm_long = []
            for i, lat in enumerate(sff["lats"]):
                for j, lon in enumerate(sff["lons"]):
                    helm_long.append(
                        {
                            "latitude": float(lat),
                            "longitude": float(lon),
                            "divergence": float(div[i, j]),
                            "curl": float(curl[i, j]),
                        }
                    )
            helm_csv = tables_dir / "helmholtz_decomposition.csv"
            _safe_to_csv(pd.DataFrame(helm_long), helm_csv, index=False)
            diag_paths["helmholtz_csv"] = helm_csv

            geodesic_results = {
                "Cvv_geodesic": (centres, cvv_geo),
                "g_geodesic": (centres, g_geo),
                "C_long_geodesic": (centres, cl_geo),
                "spherical_flow_field": sff,
                "spherical_flow_field_per_frame": sff_per_frame,
                # Parallel to ``pos_per_t``/``sff_per_frame`` (same skip logic),
                # so every flow field pairs with its true timepoint.
                "times_for_frames": list(times_per_frame),
                "helmholtz_div": div,
                "helmholtz_curl": curl,
                "mean_R": mean_R,
            }

    summary = {
        # Kinematics.
        "alpha_from_MSD": _safe_float(alpha),
        "c_from_MSD": _safe_float(float(np.exp(logc))) if np.isfinite(logc) else None,
        "D_eff": _safe_float(d_eff),
        "tau_cage": _safe_float(tau_cage),
        # Glassy dynamics.
        "tau_alpha_from_Fs": _safe_float(tau_alpha_fs),
        "tau_alpha_from_Q": _safe_float(tau_alpha_q),
        "fs_qstar": _safe_float(q_star),
        "xi4_per_lag": {str(k): _safe_float(v) for k, v in xi4_per_lag.items()},
        "representative_alpha2": {k: _safe_float(v) for k, v in alpha2_vals.items()},
        # Collective motion.
        "median_nn_distance": _safe_float(median_nn),
        "a_length_for_Q": _safe_float(a_len),
        "xi_v_correlation_length": _safe_float(xi_v),
        "persistence_time": _safe_float(persistence_time),
        "persistence_length": _safe_float(persistence_length),
        "mean_speed": _safe_float(mean_speed),
        # Velocity gradient (whole-spheroid means).
        "mean_divergence": (
            _safe_float(float(np.nanmean(grad_results["divergence_per_cell"])))
            if "divergence_per_cell" in grad_results
            else None
        ),
        "mean_shear_rate": (
            _safe_float(float(np.nanmean(grad_results["shear_rate_per_cell"])))
            if "shear_rate_per_cell" in grad_results
            else None
        ),
        "mean_vorticity_magnitude": (
            _safe_float(float(np.nanmean(grad_results["vorticity_magnitude_per_cell"])))
            if "vorticity_magnitude_per_cell" in grad_results
            else None
        ),
        "mean_vorticity_z": (
            _safe_float(float(np.nanmean(grad_results["vorticity_z_per_cell"])))
            if "vorticity_z_per_cell" in grad_results
            else None
        ),
        # Structural.
        "mean_local_density": (_safe_float(float(np.nanmean(local_density))) if local_density.size else None),
        "mean_Q4": _safe_float(float(np.nanmean(q4_per_cell))) if q4_per_cell.size else None,
        "mean_Q6": _safe_float(float(np.nanmean(q6_per_cell))) if q6_per_cell.size else None,
        # Shape physics.
        **{k: _safe_float(v) if isinstance(v, float) else v for k, v in shape_summary_stats.items()},
        # Sphere geometry (NEW v3.1).
        "fit_sphere": fit_sphere_flag,
        "max_off_sphere_um": max_off_sphere,
        "n_outliers_dropped": int(
            (tables_dir / "outlier_filter_log.csv").exists()
            and pd.read_csv(tables_dir / "outlier_filter_log.csv").shape[0]
            or 0
        ),
        "mean_sphere_radius": (
            _safe_float(float(sphere_df["radius"].mean())) if len(sphere_df) and "radius" in sphere_df.columns else None
        ),
        "mean_surface_density": (
            _safe_float(float(sphere_df["surface_density"].mean()))
            if len(sphere_df) and "surface_density" in sphere_df.columns
            else None
        ),
        "mean_volume_density": (
            _safe_float(float(sphere_df["volume_density"].mean()))
            if len(sphere_df) and "volume_density" in sphere_df.columns
            else None
        ),
        # Drift diagnostics (NEW v3.1).
        "drift_removal_mode": drift_mode,
        "reference_track_ids": reference_track_ids,
        "mean_apparent_drift_fraction": (
            _safe_float(float(np.nanmean(drift_fraction)))
            if drift_fraction.size and np.any(np.isfinite(drift_fraction))
            else None
        ),
        "total_cumulative_translation": (
            [
                _safe_float(float(cumulative_translation[-1, 0])),
                _safe_float(float(cumulative_translation[-1, 1])),
                _safe_float(float(cumulative_translation[-1, 2])),
            ]
            if cumulative_translation.size
            else None
        ),
        "mean_eccentricity": (
            _safe_float(float(np.nanmean(eccentricity[:, 3])))
            if eccentricity.size and eccentricity.shape[1] >= 4
            else None
        ),
        "vac_min_track_length": vac_min_track_length,
        "median_persistence_ratio": (
            _safe_float(float(np.nanmedian(persistence_ratio)))
            if persistence_ratio.size and np.any(np.isfinite(persistence_ratio))
            else None
        ),
        # Spherical (NEW v3.1).
        "sphere_mean_R_for_geodesic": _safe_float(geodesic_results.get("mean_R", float("nan")))
        if geodesic_results
        else None,
        "tangent_divergence_rms": (
            _safe_float(float(np.sqrt(np.nanmean(geodesic_results["helmholtz_div"] ** 2))))
            if geodesic_results
            else None
        ),
        "tangent_curl_rms": (
            _safe_float(float(np.sqrt(np.nanmean(geodesic_results["helmholtz_curl"] ** 2))))
            if geodesic_results
            else None
        ),
        # Provenance.
        "metric_families_computed": sorted(metric_families),
        "timepoints_analyzed": int(len(times)),
        "total_tracks": int(df_vel["track_id"].nunique()),
        "voxel_size_zyx_um": list(voxel_zyx),
        "frame_interval_min": _safe_float(float(frame_interval_min)),
        # Positions are scaled to micrometers in _load_tracks_json and velocities
        # are divided by dt (= frame_interval_min, in minutes), so speeds are
        # always um/min -- including the common 1-minute interval, which the old
        # ``dt != 1.0`` heuristic mislabelled as um/frame.
        "velocity_units": "um/min",
        "time_units": "min",
        "diffusion_units": "um^2/min",
    }
    summary_json_path = metadata_dir / "metrics_summary.json"

    def _write_summary() -> None:
        with open(summary_json_path, "w") as f:
            json.dump(summary, f, indent=2)

    _retry_write(_write_summary, summary_json_path)

    timeseries_csvs: dict[str, Path] = {}

    pol_csv = tables_dir / "polarization_timeseries.csv"
    _safe_to_csv(
        pd.DataFrame({"timepoint": [int(t) for t in times], "polarization": pol.tolist()}), pol_csv, index=False
    )
    timeseries_csvs["polarization_csv"] = pol_csv

    if len(t1_list) > 0:
        t1_csv = tables_dir / "t1_rate_timeseries.csv"
        _safe_to_csv(pd.DataFrame(t1_list, columns=["timepoint", "t1_rate"]), t1_csv, index=False)
        timeseries_csvs["t1_rate_csv"] = t1_csv

    if len(shape_metrics) > 0 and "shape_index" in shape_metrics.columns:
        si_summary = shape_metrics.groupby("timepoint")["shape_index"].agg(["mean", "median", "std"]).reset_index()
        si_csv = tables_dir / "shape_index_summary.csv"
        _safe_to_csv(si_summary, si_csv, index=False)
        timeseries_csvs["shape_index_csv"] = si_csv

    if nematic_S_per_time:
        nem_csv = tables_dir / "nematic_order_S_per_time.csv"
        _safe_to_csv(pd.DataFrame(nematic_S_per_time, columns=["timepoint", "S"]), nem_csv, index=False)
        timeseries_csvs["nematic_S_csv"] = nem_csv

    if fs_vals.size:
        fs_csv = tables_dir / "fs_curve.csv"
        _safe_to_csv(pd.DataFrame({"lag": lags, "F_s": fs_vals}), fs_csv, index=False)
        timeseries_csvs["fs_csv"] = fs_csv

    if van_hove_per_lag:
        for L, vh in van_hove_per_lag.items():
            edges = vh["bin_edges"]
            counts = vh["counts"]
            centres = 0.5 * (edges[:-1] + edges[1:])
            vh_csv = tables_dir / f"van_hove_lag_{L}.csv"
            _safe_to_csv(pd.DataFrame({"r": centres, "P_dr": counts}), vh_csv, index=False)
            timeseries_csvs[f"van_hove_lag_{L}_csv"] = vh_csv

    if g4_per_lag:
        # All G4 curves share the same bins.
        g4_centres = 0.5 * (np.linspace(0, 6.0 * median_nn, 21)[:-1] + np.linspace(0, 6.0 * median_nn, 21)[1:])
        for L, gvals in g4_per_lag.items():
            g4_csv = tables_dir / f"g4_lag_{L}.csv"
            _safe_to_csv(pd.DataFrame({"r": g4_centres, "G4": gvals}), g4_csv, index=False)
            timeseries_csvs[f"g4_lag_{L}_csv"] = g4_csv

    if neighbour_survival.size:
        ns_csv = tables_dir / "neighbour_survival.csv"
        _safe_to_csv(pd.DataFrame({"lag": lags, "survival": neighbour_survival}), ns_csv, index=False)
        timeseries_csvs["neighbour_survival_csv"] = ns_csv

    if g_of_r.size:
        gr_centres = 0.5 * (g_of_r_bins[:-1] + g_of_r_bins[1:])
        gr_csv = tables_dir / "g_of_r.csv"
        _safe_to_csv(pd.DataFrame({"r": gr_centres, "g_r": g_of_r}), gr_csv, index=False)
        timeseries_csvs["g_of_r_csv"] = gr_csv

    if grad_results:
        # Append per-cell mean of velocity-gradient diagnostics to tracks CSV.
        ext_df = df_vel.copy()
        tid_arr = np.array(sorted(df_vel["track_id"].unique()))
        for col, arr in grad_results.items():
            with np.errstate(invalid="ignore"):
                import warnings as _warn

                with _warn.catch_warnings():
                    _warn.simplefilter("ignore", RuntimeWarning)
                    per_cell = np.nanmean(arr, axis=0)
            mapping = dict(zip(tid_arr, per_cell, strict=False))
            ext_df[col] = ext_df["track_id"].map(mapping)
        _safe_to_csv(ext_df, tracks_csv, index=False)

    # Append local density, Steinhardt Q_l, and persistence ratio per cell.
    if local_density.size or q4_per_cell.size or q6_per_cell.size or persistence_ratio.size:
        ext_df = pd.read_csv(tracks_csv) if tracks_csv.exists() else df_vel.copy()
        tid_arr = np.array(sorted(df_vel["track_id"].unique()))
        if local_density.size:
            ext_df["local_density"] = ext_df["track_id"].map(dict(zip(tid_arr, local_density, strict=False)))
        if q4_per_cell.size:
            ext_df["Q4"] = ext_df["track_id"].map(dict(zip(tid_arr, q4_per_cell, strict=False)))
        if q6_per_cell.size:
            ext_df["Q6"] = ext_df["track_id"].map(dict(zip(tid_arr, q6_per_cell, strict=False)))
        if persistence_ratio.size:
            ext_df["persistence_ratio"] = ext_df["track_id"].map(dict(zip(tid_arr, persistence_ratio, strict=False)))
        _safe_to_csv(ext_df, tracks_csv, index=False)

    # Fold the v3.1 diagnostic / spherical CSVs into the unified output map.
    timeseries_csvs.update(diag_paths)
    if (tables_dir / "sphere_fit_per_time.csv").exists():
        timeseries_csvs["sphere_fit_per_time_csv"] = tables_dir / "sphere_fit_per_time.csv"
    if (tables_dir / "outlier_filter_log.csv").exists():
        timeseries_csvs["outlier_filter_log_csv"] = tables_dir / "outlier_filter_log.csv"

    return {
        "tracks_csv_path": tracks_csv,
        "summary_json_path": summary_json_path,
        "summary": summary,
        "timeseries_csvs": timeseries_csvs,
        "msd_lags": lags,
        "msd_vals": msd_vals,
        "crmsd_vals": crmsd_vals,
        "alpha2_vals": alpha2_vals,
        "vac_lags": vac_lags,
        "vac": vac,
        "rs": rs,
        "C_mean": C_mean,
        "times_sorted": [int(t) for t in times],
        "pol_list": pol.tolist(),
        "t1_list": t1_list,
        "Q_curve": Q_curve,
        "Chi4_curve": Chi4_curve,
        "shape_metrics": shape_metrics,
        # NEW
        "fs_lags": lags,
        "fs_vals": fs_vals,
        "van_hove_per_lag": van_hove_per_lag,
        "g4_per_lag": g4_per_lag,
        "xi4_per_lag": xi4_per_lag,
        "neighbour_survival": neighbour_survival,
        "g_of_r": g_of_r,
        "g_of_r_bins": g_of_r_bins,
        "q4_per_cell": q4_per_cell,
        "q6_per_cell": q6_per_cell,
        "local_density": local_density,
        "grad_results": grad_results,
        "nematic_S_per_time": nematic_S_per_time,
        # NEW v3.1
        "sphere_per_time": sphere_per_time,
        "nuclei_volume_per_time": nuclei_volume_per_time,
        "nuclei_count_raw_vs_tracked": nuclei_count_raw_vs_tracked,
        "mask_shape": mask_shape,
        "cumulative_translation": cumulative_translation,
        "drift_fraction": drift_fraction,
        "eccentricity": eccentricity,
        "vac_variants": vac_variants,
        "orient_corr": orient_corr,
        "orient_bins": orient_bins,
        "geodesic_results": geodesic_results,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _generate_all_figures(
    results: dict[str, Any],
    dpi: int,
    output_dir: Path,
    video_options: dict[str, bool] | None = None,
    density: float = 1.4,
    arrow_stride: int = 1,
    colormap: str = "turbo",
) -> dict[str, Path]:
    """Render every metric / diagnostic plot from the analysis result dict.

    Writes PNGs (one per metric) plus optional streamline videos to
    ``output_dir``. Returns a name -> Path map of every artifact produced.
    Honours the ``video_options`` checkbox dict (``gif``, ``mp4``,
    ``sphere3d``); when None, defaults to GIF only.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: dict[str, Path] = {}

    lags = results["msd_lags"]
    msd_vals = results["msd_vals"]
    crmsd_vals = results["crmsd_vals"]

    if len(lags) > 0:
        fig, ax = plt.subplots()
        ax.loglog(lags, msd_vals, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("MSD (um^2)")
        ax.set_title("Mean Squared Displacement")
        p = output_dir / "msd.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["msd_plot"] = p

        fig, ax = plt.subplots()
        ax.loglog(lags, crmsd_vals, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("crMSD (um^2)")
        ax.set_title("Cage-relative MSD")
        p = output_dir / "crmsd.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["crmsd_plot"] = p

    alpha2_vals = results["alpha2_vals"]
    if len(alpha2_vals) > 0:
        xs = np.arange(len(alpha2_vals))
        ys = np.array(list(alpha2_vals.values()), dtype=float)
        fig, ax = plt.subplots()
        ax.bar(xs, ys)
        ax.set_xticks(xs)
        ax.set_xticklabels(list(alpha2_vals.keys()), rotation=45)
        ax.set_ylabel("Non-Gaussian parameter alpha2")
        ax.set_title("Van Hove tails (alpha2)")
        p = output_dir / "alpha2.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["alpha2_plot"] = p

    vac_lags = results["vac_lags"]
    vac = results["vac"]
    fig, ax = plt.subplots()
    ax.plot(vac_lags, vac, marker="o")
    ax.set_xlabel("lag (frames)")
    ax.set_ylabel("C_v(tau)")
    ax.set_title("Velocity Autocorrelation")
    p = output_dir / "vel_autocorr.png"
    _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["vac_plot"] = p

    rs = results["rs"]
    C_mean = results["C_mean"]
    fig, ax = plt.subplots()
    ax.plot(rs, C_mean, marker="o")
    ax.set_xlabel("r (um)")
    ax.set_ylabel("Cvv(r)")
    ax.set_title("Spatial Velocity Correlation (mean over time)")
    p = output_dir / "spatial_vel_corr.png"
    _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["spatial_vel_corr_plot"] = p

    times_sorted = results["times_sorted"]
    pol_list = results["pol_list"]
    if len(pol_list) > 0:
        fig, ax = plt.subplots()
        ax.plot(times_sorted[: len(pol_list)], pol_list, marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("Polarization P")
        ax.set_title("Polarization over time")
        p = output_dir / "polarization_over_time.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["polarization_plot"] = p

    t1_list = results["t1_list"]
    if len(t1_list) > 0:
        tt = [t for t, _ in t1_list]
        rr = [r for _, r in t1_list]
        fig, ax = plt.subplots()
        ax.plot(tt, rr, marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("T1-like rate (per cell)")
        ax.set_title("Neighbor exchange rate over time")
        p = output_dir / "t1_rate_over_time.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["t1_rate_plot"] = p

    Q_curve = results["Q_curve"]
    Chi4_curve = results["Chi4_curve"]
    if len(Q_curve) > 0:
        Lx = np.array(sorted(Q_curve.keys()))
        Qy = np.array([Q_curve[lag] for lag in Lx], dtype=float)
        fig, ax = plt.subplots()
        ax.plot(Lx, Qy, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("Q(a, dt)")
        ax.set_title("Self-overlap order parameter")
        p = output_dir / "Q_curve.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["Q_plot"] = p

    if len(Chi4_curve) > 0:
        Lx = np.array(sorted(Chi4_curve.keys()))
        Cy = np.array([Chi4_curve[lag] for lag in Lx], dtype=float)
        fig, ax = plt.subplots()
        ax.plot(Lx, Cy, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("chi4(dt)")
        ax.set_title("Four-point susceptibility")
        p = output_dir / "chi4_curve.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["chi4_plot"] = p

    shape_metrics = results["shape_metrics"]
    if len(shape_metrics) > 0 and "shape_index" in shape_metrics.columns:
        g = shape_metrics.groupby("timepoint")["shape_index"].agg(["mean", "median"]).reset_index()
        fig, ax = plt.subplots()
        ax.plot(g["timepoint"].values, g["mean"].values, marker="o", label="mean")
        ax.plot(g["timepoint"].values, g["median"].values, marker="o", label="median")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("shape index")
        ax.set_title("Shape index over time")
        ax.legend()
        p = output_dir / "shape_index_over_time.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["shape_index_plot"] = p

    # ------------------------------------------------------------------
    # v3.1 plots: PDF, cumulative translation, sphere/N(t), drift fraction,
    # eccentricity, F_s, VAC variants, geodesic Cvv / g(s) / C_long,
    # spherical flow field, Helmholtz divergence/curl maps, orientation corr.
    # ------------------------------------------------------------------
    times_sorted = results.get("times_sorted", [])
    sphere_per_time = results.get("sphere_per_time", [])
    cumulative_translation = results.get("cumulative_translation", np.zeros((0, 3)))
    drift_fraction = results.get("drift_fraction", np.array([]))
    eccentricity = results.get("eccentricity", np.zeros((0, 4)))
    vac_variants = results.get("vac_variants", {})
    orient_corr = results.get("orient_corr", np.array([]))
    orient_bins = results.get("orient_bins", np.array([]))
    geo = results.get("geodesic_results", {})
    fs_lags = results.get("fs_lags", np.array([]))
    fs_vals = results.get("fs_vals", np.array([]))

    # Velocity PDF -- always plotted.
    pdf_path = output_dir.parent / "tables" / "velocity_pdf.csv"
    if pdf_path.exists():
        try:
            import pandas as pd

            df_pdf = pd.read_csv(pdf_path)
            speed_units = results.get("summary", {}).get("velocity_units", "um/frame")
            fig, ax = plt.subplots()
            ax.plot(df_pdf["speed"], df_pdf["density"], marker="o")
            ax.set_xlabel(f"speed ({speed_units})")
            ax.set_ylabel("density")
            ax.set_title("Velocity PDF")
            p = output_dir / "velocity_pdf.png"
            _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            paths["velocity_pdf_plot"] = p
            # Per-timepoint animation: speeds drift over a timelapse, so overlay
            # the distribution frame-by-frame as a GIF (same gif toggle).
            if (video_options or {"gif": True}).get("gif", True):
                try:
                    tracks_csv = output_dir.parent / "tables" / "tracks_corrected_with_velocities.csv"
                    gif = _render_velocity_pdf_animation(tracks_csv, output_dir, units=speed_units, dpi=dpi)
                    if gif is not None:
                        paths["velocity_pdf_gif"] = gif
                except Exception as exc:
                    logger.warning("Velocity PDF animation failed: %s", exc)
        except Exception:
            pass

    # Sphere radius vs N(t) overlay. Plot radius AND diameter (= 2*radius) on
    # the left axis so the curve can be read directly against a known spheroid
    # diameter without mentally doubling.
    if sphere_per_time:
        ts = [s["timepoint"] for s in sphere_per_time]
        radii = np.asarray([s["radius"] for s in sphere_per_time], dtype=float)
        ns = [s["n_cells"] for s in sphere_per_time]
        fig, ax1 = plt.subplots()
        ax1.plot(ts, radii, marker="o", color="C0", label="radius")
        ax1.plot(ts, 2.0 * radii, marker="^", linestyle="--", color="C0", alpha=0.7, label="diameter")
        ax1.set_xlabel("timepoint")
        ax1.set_ylabel("sphere radius / diameter (um)", color="C0")
        ax1.tick_params(axis="y", labelcolor="C0")
        ax1.legend(loc="upper left", fontsize=8)
        ax2 = ax1.twinx()
        ax2.plot(ts, ns, marker="s", color="C1", label="n cells")
        ax2.set_ylabel("n cells", color="C1")
        ax2.tick_params(axis="y", labelcolor="C1")
        fig.suptitle("Sphere radius / diameter and cell count over time")
        p = output_dir / "sphere_radius_vs_N.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["sphere_radius_plot"] = p

    # Nucleus volume over time (tests the "nuclei shrink mid-timelapse" idea).
    nuclei_volume_per_time = results.get("nuclei_volume_per_time", [])
    if nuclei_volume_per_time:
        ts = [s["timepoint"] for s in nuclei_volume_per_time]
        mean_v = [s["mean_volume_um3"] for s in nuclei_volume_per_time]
        med_v = [s["median_volume_um3"] for s in nuclei_volume_per_time]
        nv = [s["n_cells"] for s in nuclei_volume_per_time]
        fig, ax1 = plt.subplots()
        ax1.plot(ts, mean_v, marker="o", color="C0", label="mean volume")
        ax1.plot(ts, med_v, marker="x", linestyle="--", color="C0", alpha=0.7, label="median volume")
        ax1.set_xlabel("timepoint")
        ax1.set_ylabel("nucleus volume (um^3)", color="C0")
        ax1.tick_params(axis="y", labelcolor="C0")
        ax1.legend(loc="upper left", fontsize=8)
        ax2 = ax1.twinx()
        ax2.plot(ts, nv, marker="s", color="C1", label="n cells")
        ax2.set_ylabel("n cells", color="C1")
        ax2.tick_params(axis="y", labelcolor="C1")
        fig.suptitle("Nucleus volume and cell count over time")
        p = output_dir / "nuclei_volume_over_time.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["nuclei_volume_plot"] = p

    # Raw (segmentation) vs tracked nucleus count -- segmentation vs tracking
    # diagnosis for a mid-timelapse count dip.
    raw_vs_tracked = results.get("nuclei_count_raw_vs_tracked", [])
    if raw_vs_tracked:
        ts = [s["timepoint"] for s in raw_vs_tracked]
        raw = [s["raw_label_count"] for s in raw_vs_tracked]
        trk = [s["tracked_count"] for s in raw_vs_tracked]
        fig, ax = plt.subplots()
        ax.plot(ts, raw, marker="o", color="C2", label="raw segmentation labels")
        ax.plot(ts, trk, marker="s", color="C1", label="tracked cells")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("nucleus count")
        ax.legend(loc="best", fontsize=8)
        ax.set_title("Raw vs tracked nucleus count over time")
        p = output_dir / "cell_count_raw_vs_tracked.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["raw_vs_tracked_plot"] = p

    # Cumulative matched-cell translation diagnostic.
    if cumulative_translation.size and len(times_sorted) == cumulative_translation.shape[0]:
        fig, ax = plt.subplots()
        ax.plot(times_sorted, cumulative_translation[:, 0], label="sum dz")
        ax.plot(times_sorted, cumulative_translation[:, 1], label="sum dy")
        ax.plot(times_sorted, cumulative_translation[:, 2], label="sum dx")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("cumulative translation (um)")
        ax.set_title("Cumulative matched-cell mean translation")
        ax.legend()
        p = output_dir / "cumulative_translation.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["cumulative_translation_plot"] = p

    # Apparent drift fraction over time.
    if drift_fraction.size and len(times_sorted) == drift_fraction.size:
        fig, ax = plt.subplots()
        ax.plot(times_sorted, drift_fraction, marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("apparent drift fraction")
        ax.set_title("||sum v|| / sum ||v|| per frame")
        ax.set_ylim(0, 1)
        p = output_dir / "apparent_drift_fraction.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["apparent_drift_fraction_plot"] = p

    # Spheroid eccentricity over time.
    if eccentricity.size and eccentricity.shape[1] >= 4 and len(times_sorted) == eccentricity.shape[0]:
        fig, ax = plt.subplots()
        ax.plot(times_sorted, eccentricity[:, 3], marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("eccentricity")
        ax.set_title("Spheroid eccentricity (PCA): 0 = sphere, 1 = needle")
        ax.set_ylim(0, 1)
        p = output_dir / "spheroid_eccentricity.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["eccentricity_plot"] = p

    # F_s curve.
    if fs_vals.size and fs_lags.size:
        fig, ax = plt.subplots()
        ax.semilogx(fs_lags, fs_vals, marker="o")
        ax.axhline(1.0 / np.e, color="grey", linestyle="--", label="1/e")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("F_s(q*, lag)")
        ax.set_title("Self-intermediate scattering function")
        ax.legend()
        p = output_dir / "fs_curve.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["fs_plot"] = p

    # VAC variants overlay.
    if vac_variants:
        vac_lags = results.get("vac_lags", np.array([]))
        if vac_lags.size:
            fig, ax = plt.subplots()
            for name, arr in vac_variants.items():
                ax.plot(vac_lags, arr, marker="o", label=name, linewidth=1.0)
            ax.set_xlabel("lag (frames)")
            ax.set_ylabel("C_v(lag)")
            ax.set_title("Velocity autocorrelation variants")
            ax.axhline(1.0 / np.e, color="grey", linestyle="--", linewidth=0.7)
            ax.legend(fontsize=8)
            p = output_dir / "vac_variants.png"
            _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            paths["vac_variants_plot"] = p

    # Velocity-orientation correlation.
    if orient_corr.size and orient_bins.size:
        centres = 0.5 * (orient_bins[:-1] + orient_bins[1:])
        fig, ax = plt.subplots()
        ax.plot(centres, orient_corr, marker="o")
        ax.axhline(0.0, color="grey", linewidth=0.5)
        ax.set_xlabel("r (um)")
        ax.set_ylabel("<cos theta>(r)")
        ax.set_title("Velocity-orientation correlation")
        p = output_dir / "velocity_orientation_correlation.png"
        _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["orientation_corr_plot"] = p

    # Geodesic Cvv / g(s) / C_long.
    if geo:
        for key, ylabel, title, fname in [
            ("Cvv_geodesic", "Cvv(s)", "Spatial velocity correlation (geodesic)", "Cvv_geodesic.png"),
            ("g_geodesic", "g(s)", "Pair correlation (geodesic)", "g_of_r_geodesic.png"),
            ("C_long_geodesic", "C_long(s)", "Longitudinal velocity correlation", "C_long_geodesic.png"),
        ]:
            if key in geo:
                centres, vals = geo[key]
                fig, ax = plt.subplots()
                ax.plot(centres, vals, marker="o")
                ax.axhline(0.0, color="grey", linewidth=0.5)
                ax.set_xlabel("geodesic distance s (um)")
                ax.set_ylabel(ylabel)
                ax.set_title(title)
                p = output_dir / fname
                _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
                plt.close(fig)
                paths[f"{key}_plot"] = p

        # Spherical flow field (magnitude heatmap + quiver from v_lat / v_lon).
        sff = geo.get("spherical_flow_field")
        if sff is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            ax = axes[0]
            speed_field = sff.get("speed_mean", sff["magnitude"])
            sp_vmax = (
                max(float(np.nanpercentile(speed_field, 99.0)), 1e-12) if np.any(np.isfinite(speed_field)) else 1.0
            )
            im = ax.pcolormesh(
                sff["lons"], sff["lats"], speed_field, cmap=colormap, shading="auto", vmin=0.0, vmax=sp_vmax
            )
            ax.set_xlabel("longitude (deg)")
            ax.set_ylabel("latitude (deg)")
            ax.set_title("Mean tangential speed (um/min)")
            fig.colorbar(im, ax=ax)
            ax = axes[1]
            # Subsample for quiver to keep it readable.
            step = max(1, len(sff["lats"]) // 12)
            lons2d, lats2d = np.meshgrid(sff["lons"][::step], sff["lats"][::step])
            U = sff["v_lon_mean"][::step, ::step]
            V = sff["v_lat_mean"][::step, ::step]
            im2 = ax.pcolormesh(sff["lons"], sff["lats"], sff["angle_rad"], cmap="hsv", shading="auto")
            ax.quiver(lons2d, lats2d, U, V, color="white", pivot="middle")
            ax.set_xlabel("longitude (deg)")
            ax.set_ylabel("latitude (deg)")
            ax.set_title("Tangent-flow direction (HSV) + quiver")
            fig.colorbar(im2, ax=ax)
            fig.suptitle("Time-averaged spherical velocity field")
            fig.tight_layout()
            p = output_dir / "spherical_flow_field.png"
            _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            paths["spherical_flow_field_plot"] = p

        # Helmholtz divergence + curl maps.
        if "helmholtz_div" in geo and "helmholtz_curl" in geo and sff is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            divmap = geo["helmholtz_div"]
            curlmap = geo["helmholtz_curl"]
            vmax = float(np.nanmax(np.abs(divmap))) if np.any(np.isfinite(divmap)) else 1.0
            vmax = max(vmax, 1e-12)
            im = axes[0].pcolormesh(
                sff["lons"], sff["lats"], divmap, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto"
            )
            axes[0].set_xlabel("longitude (deg)")
            axes[0].set_ylabel("latitude (deg)")
            axes[0].set_title("Surface divergence")
            fig.colorbar(im, ax=axes[0])
            vmaxc = float(np.nanmax(np.abs(curlmap))) if np.any(np.isfinite(curlmap)) else 1.0
            vmaxc = max(vmaxc, 1e-12)
            im2 = axes[1].pcolormesh(
                sff["lons"], sff["lats"], curlmap, cmap="RdBu_r", vmin=-vmaxc, vmax=vmaxc, shading="auto"
            )
            axes[1].set_xlabel("longitude (deg)")
            axes[1].set_ylabel("latitude (deg)")
            axes[1].set_title("Surface curl (z-component)")
            fig.colorbar(im2, ax=axes[1])
            fig.suptitle("Helmholtz decomposition of tangent flow")
            fig.tight_layout()
            p = output_dir / "helmholtz_decomposition.png"
            _safe_savefig(fig, p, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            paths["helmholtz_plot"] = p

    # ------------------------------------------------------------------
    # Streamline videos (per-frame tangent flow on the sphere).
    # ------------------------------------------------------------------
    vopts = video_options or {"gif": True, "mp4": False, "sphere3d": False}
    sff_per_frame = geo.get("spherical_flow_field_per_frame", []) if geo else []
    times_for_frames = geo.get("times_for_frames", []) if geo else []
    if sff_per_frame and any(vopts.values()):
        try:
            video_paths = _render_streamline_videos(
                sff_per_frame,
                times_for_frames,
                output_dir,
                want_gif=vopts.get("gif", True),
                want_mp4=vopts.get("mp4", False),
                want_sphere3d=vopts.get("sphere3d", False),
                dpi=dpi,
                density=density,
                arrow_stride=arrow_stride,
                colormap=colormap,
            )
            paths.update(video_paths)
        except Exception as exc:
            logger.warning("Streamline video rendering failed: %s", exc)

    logger.info("Generated %d figures in %s", len(paths), output_dir)
    return paths


# ---------------------------------------------------------------------------
# Streamline videos (per-frame tangent flow rendered as animation)
# ---------------------------------------------------------------------------


def _fill_latlon_gaps(field: np.ndarray, n_iter: int = 64) -> np.ndarray:
    """Fill empty (NaN) cells of a ``(lat, lon)`` field by iterative neighbour
    averaging so per-frame maps read as a continuous surface instead of a
    sparse, blocky scatter.

    Longitude (axis 1) is periodic and wraps around the seam; latitude
    (axis 0) does not. Holes are filled only where at least one finite
    neighbour exists, diffusing inward over ``n_iter`` passes. An all-NaN
    field (no cells anywhere) is returned unchanged.
    """
    out = np.asarray(field, dtype=float).copy()
    if not np.isfinite(out).any():
        return out
    for _ in range(n_iter):
        holes = ~np.isfinite(out)
        if not holes.any():
            break
        up = np.roll(out, 1, axis=0)
        up[0, :] = np.nan
        down = np.roll(out, -1, axis=0)
        down[-1, :] = np.nan
        left = np.roll(out, 1, axis=1)  # longitude wraps
        right = np.roll(out, -1, axis=1)
        neigh = np.stack([up, down, left, right], axis=0)
        with warnings.catch_warnings():
            # All-NaN neighbour stacks (interior of a large hole) yield NaN here;
            # they get filled on a later pass, so the empty-slice warning is noise.
            warnings.simplefilter("ignore", category=RuntimeWarning)
            avg = np.nanmean(neigh, axis=0)
        fillable = holes & np.isfinite(avg)
        out[fillable] = avg[fillable]
    return out


def _filled_flow_for_render(sff: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gap-filled ``(v_lon, v_lat, magnitude)`` ready for streamplot / pcolormesh.

    Returns the longitude (x) and latitude (y) tangent components with empty
    bins interpolated via :func:`_fill_latlon_gaps`, plus the magnitude
    recomputed from the filled components so the underlay stays consistent
    with the streamlines drawn on top.
    """
    v_lat = _fill_latlon_gaps(sff["v_lat_mean"])
    v_lon = _fill_latlon_gaps(sff["v_lon_mean"])
    mag = np.sqrt(np.nan_to_num(v_lat) ** 2 + np.nan_to_num(v_lon) ** 2)
    mag = np.where(np.isfinite(v_lat) | np.isfinite(v_lon), mag, np.nan)
    return v_lon, v_lat, mag


def _render_speed_field(sff: dict[str, np.ndarray]) -> np.ndarray:
    """Gap-filled mean tangential speed for colouring (falls back to magnitude).

    Uses ``speed_mean`` (mean per-cell |v_t|) so the colour reflects the actual
    tracked velocity magnitude, not the smaller coherent ``magnitude``.
    """
    return _fill_latlon_gaps(sff.get("speed_mean", sff["magnitude"]))


def _robust_speed_vmax(sff_per_frame: list[dict[str, np.ndarray]]) -> float:
    """~99th-percentile speed across all frames, so a low mean isn't crushed to
    the dark end by a few fast outliers (replaces ``max``)."""
    vals = np.concatenate(
        [
            sff.get("speed_mean", sff["magnitude"])[np.isfinite(sff.get("speed_mean", sff["magnitude"]))]
            for sff in sff_per_frame
        ]
    )
    if not vals.size:
        return 1.0
    return max(float(np.percentile(vals, 99.0)), 1e-12)


# ---------------------------------------------------------------------------
# 3D overlay TIFs: tangent flow rasterised onto the shell in the mask's voxel
# grid, so streamlines / arrows / vorticity can be loaded in the Visualize tab
# and overlaid with the track masks.
# ---------------------------------------------------------------------------


def _shell_point_um(lat_deg: float, lon_deg: float, centre_zyx: np.ndarray, R: float) -> np.ndarray:
    """3D (z, y, x) micrometer position of a (lat, lon) point on the fitted shell.

    Matches the lat/lon convention in :func:`spherical_flow_field`
    (lat from the z axis, lon = atan2(y, x)).
    """
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    return np.array(
        [
            centre_zyx[0] + R * np.sin(lat),
            centre_zyx[1] + R * np.cos(lat) * np.sin(lon),
            centre_zyx[2] + R * np.cos(lat) * np.cos(lon),
        ],
        dtype=float,
    )


def _tangent_dir_zyx(lat_deg: float, lon_deg: float, v_lat: float, v_lon: float) -> np.ndarray:
    """Unit 3D (z, y, x) tangent direction for tangent components (v_lat, v_lon)."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    e_lat = np.array([np.cos(lat), -np.sin(lat) * np.sin(lon), -np.sin(lat) * np.cos(lon)])
    e_lon = np.array([0.0, np.cos(lon), -np.sin(lon)])
    vec = v_lat * e_lat + v_lon * e_lon
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec


def _um_to_voxel(p_um: np.ndarray, voxel_zyx: tuple[float, float, float]) -> tuple[int, int, int]:
    """Round a (z, y, x) micrometer point to integer voxel indices."""
    return (
        int(round(p_um[0] / voxel_zyx[0])),
        int(round(p_um[1] / voxel_zyx[1])),
        int(round(p_um[2] / voxel_zyx[2])),
    )


def _shell_voxel_bbox(
    centre_zyx: np.ndarray,
    R: float,
    voxel_zyx: tuple[float, float, float],
    shape: tuple[int, int, int],
    pad: int = 0,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Half-open voxel-space bounding box ``(lo, hi)`` of the shell of radius ``R``.

    Every rasterised point lies within ``centre +/- R`` micrometers of the shell
    centre, so the box ``[floor(c-r) - pad, ceil(c+r) + pad]`` (per axis, in
    voxels) contains every voxel the full-volume rasterizer could paint. ``pad``
    absorbs line-draw rounding, the arrow reach beyond the shell, and the
    post-dilation footprint. The box is clipped to ``[0, shape)`` exactly as the
    full-volume bounds check clips out-of-volume points, so rasterizing into the
    crop (with ``origin=lo``) and placing it back yields a bit-identical result.
    """
    lo: list[int] = []
    hi: list[int] = []
    for a in range(3):
        c = float(centre_zyx[a]) / voxel_zyx[a]
        r = R / voxel_zyx[a]
        lo_a = int(np.floor(c - r)) - pad
        hi_a = int(np.ceil(c + r)) + pad + 1
        lo_a = max(0, min(lo_a, shape[a]))
        hi_a = max(lo_a, min(hi_a, shape[a]))
        lo.append(lo_a)
        hi.append(hi_a)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


# Fixed-point uint16 encoding for the overlay TIFs (consistent with the rest of
# BFS2's integer TIFs, while staying physically interpretable). A pixel is the
# physical quantity times a FIXED scale -- never a per-run min/max rescale -- so
# values are comparable across runs/frames and recoverable from the metadata.
_OVERLAY_SPEED_SCALE = 1000.0  # uint16 pixel = tangential speed [um/min] * 1000 -> nm/min (ceiling 65.535 um/min)
_OVERLAY_CURL_SCALE = 500000.0  # uint16 pixel = curl [1/min] * scale + offset
_OVERLAY_CURL_OFFSET = 32768  # zero-curl midpoint for the signed (diverging) encoding
_OVERLAY_UINT16_MAX = 65535


def _nearest_index(values: np.ndarray, query: float) -> int:
    """Index of the grid value nearest ``query`` (for lat/lon -> bin lookup)."""
    return int(np.argmin(np.abs(values - query)))


def _draw_path_intensity(
    vol: np.ndarray,
    p0: tuple[int, int, int],
    p1: tuple[int, int, int],
    value: float,
    origin: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Max-accumulate ``value`` along the 3D line ``p0``->``p1`` into ``vol``.

    ``p0``/``p1`` are absolute voxel coordinates; ``origin`` is the voxel offset
    of ``vol`` within the full volume so a shell-bbox crop can be painted with
    the same absolute geometry (``origin=(0,0,0)`` is the full-volume case).
    """
    from skimage.draw import line_nd

    zz, yy, xx = line_nd(p0, p1, endpoint=True)
    oz, oy, ox = origin
    zz = zz - oz
    yy = yy - oy
    xx = xx - ox
    Z, Y, X = vol.shape
    m = (zz >= 0) & (zz < Z) & (yy >= 0) & (yy < Y) & (xx >= 0) & (xx < X)
    zz, yy, xx = zz[m], yy[m], xx[m]
    vol[zz, yy, xx] = np.maximum(vol[zz, yy, xx], value)


def _dilate_intensity(vol: np.ndarray, thickness: int) -> np.ndarray:
    """Thicken nonzero structures by a ball of radius ``thickness`` (max-pool).

    Keeps the per-voxel intensity (speed) while turning 1-voxel paths into
    visible tubes; a no-op for ``thickness <= 0``.
    """
    if thickness <= 0:
        return vol
    from scipy.ndimage import grey_dilation
    from skimage.morphology import ball

    return grey_dilation(vol, footprint=ball(int(thickness)))


def _streamline_segments(
    U: np.ndarray,
    V: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    density: float,
) -> list[np.ndarray]:
    """Streamline polylines in ``(lon, lat)`` space, periodic in longitude.

    matplotlib's ``streamplot`` is not periodic, so on its own it leaves a wedge
    gap at the +/-180 deg seam (the field never connects across the wrap). We pad
    the longitude axis with wrapped copies of the field on both sides, integrate
    on the widened grid, and return the raw polylines -- whose longitudes may run
    outside ``[-180, 180)``. Geometry is periodic (``sin``/``cos`` of lon), so
    callers can project the raw longitude directly and only need to wrap for the
    discrete lat/lon -> bin lookup.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_lon = len(lons)
    pad = max(2, n_lon // 4)
    step = float(lons[1] - lons[0]) if n_lon > 1 else 10.0
    left_lons = lons[0] - step * np.arange(pad, 0, -1)
    right_lons = lons[-1] + step * np.arange(1, pad + 1)
    lons_ext = np.concatenate([left_lons, lons, right_lons])
    # Left pad holds the right end of the field (lon-step wraps to +180-side) and
    # vice-versa, so the integrator flows continuously across the seam.
    U_ext = np.concatenate([U[:, -pad:], U, U[:, :pad]], axis=1)
    V_ext = np.concatenate([V[:, -pad:], V, V[:, :pad]], axis=1)
    fig, ax = plt.subplots()
    try:
        sp = ax.streamplot(lons_ext, lats, U_ext, V_ext, density=density)
        segments = [np.asarray(seg, dtype=float) for seg in sp.lines.get_segments()]
    except Exception:
        segments = []
    plt.close(fig)
    return segments


def _rasterize_streamlines_volume(
    sff: dict[str, np.ndarray],
    centre: np.ndarray,
    R: float,
    voxel_zyx: tuple[float, float, float],
    shape: tuple[int, int, int],
    density: float = 1.4,
    thickness: int = 1,
    origin: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Streamlines traced on the shell as a float (Z, Y, X) **speed** volume.

    Direction comes from matplotlib's streamline integrator on the mean tangent
    vector (made periodic in longitude by :func:`_streamline_segments` so there
    is no +/-180 deg seam gap); the value painted along each (thickened) path is
    the local mean tangential speed (``speed_mean``, um/min) so napari
    colour-encodes velocity magnitude. Each polyline edge is densified to
    sub-voxel spacing before projection so the thin-shell projection has no
    voxel holes. Returns physical um/min (background 0).
    """
    lats = sff["lats"]
    lons = sff["lons"]
    U, V, _ = _filled_flow_for_render(sff)
    U = np.nan_to_num(U)
    V = np.nan_to_num(V)
    speed = np.nan_to_num(_fill_latlon_gaps(sff.get("speed_mean", sff["magnitude"])))
    segments = _streamline_segments(U, V, lons, lats, density)
    vol = np.zeros(shape, dtype=np.float32)
    oz, oy, ox = origin
    Z, Y, X = shape
    for pts in segments:
        for k in range(len(pts) - 1):
            lon0, lat0 = pts[k]
            lon1, lat1 = pts[k + 1]
            # _shell_point_um is periodic in lon, so the raw (possibly extended)
            # longitude projects to the correct point; densify by the projected
            # voxel distance so consecutive samples are < 0.5 voxel apart.
            p0 = _shell_point_um(float(lat0), float(lon0), centre, R)
            p1 = _shell_point_um(float(lat1), float(lon1), centre, R)
            dist_vox = float(np.sqrt(sum(((p1[a] - p0[a]) / voxel_zyx[a]) ** 2 for a in range(3))))
            n = max(2, int(dist_vox / 0.5) + 1)
            for lat, lon in zip(np.linspace(lat0, lat1, n), np.linspace(lon0, lon1, n), strict=False):
                z, y, x = _um_to_voxel(_shell_point_um(float(lat), float(lon), centre, R), voxel_zyx)
                z, y, x = z - oz, y - oy, x - ox
                if 0 <= z < Z and 0 <= y < Y and 0 <= x < X:
                    lon_w = ((float(lon) + 180.0) % 360.0) - 180.0
                    s_val = float(speed[_nearest_index(lats, float(lat)), _nearest_index(lons, lon_w)])
                    vol[z, y, x] = max(vol[z, y, x], s_val)
    return _dilate_intensity(vol, thickness)


def _rasterize_arrows_volume(
    sff: dict[str, np.ndarray],
    centre: np.ndarray,
    R: float,
    voxel_zyx: tuple[float, float, float],
    shape: tuple[int, int, int],
    stride: int = 1,
    thickness: int = 1,
    origin: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Tangent-flow arrows on the shell as a float (Z, Y, X) **speed** volume.

    Each arrow is a short 3D segment from a shell grid point along the local
    tangent direction, painted with the local mean tangential speed (um/min) so
    napari colour-encodes magnitude while the segment geometry shows direction.
    """
    vol = np.zeros(shape, dtype=np.float32)
    lats = sff["lats"]
    lons = sff["lons"]
    v_lat = np.nan_to_num(_fill_latlon_gaps(sff["v_lat_mean"]))
    v_lon = np.nan_to_num(_fill_latlon_gaps(sff["v_lon_mean"]))
    speed = np.nan_to_num(_fill_latlon_gaps(sff.get("speed_mean", sff["magnitude"])))
    smax = max(float(speed.max()), 1e-12)
    arrow_len = 0.06 * R
    stride = max(1, int(stride))
    for i in range(0, len(lats), stride):
        for j in range(0, len(lons), stride):
            if speed[i, j] <= 0.02 * smax:
                continue
            lat = float(lats[i])
            lon = float(lons[j])
            p_um = _shell_point_um(lat, lon, centre, R)
            d = _tangent_dir_zyx(lat, lon, float(v_lat[i, j]), float(v_lon[i, j]))
            end_um = p_um + arrow_len * d
            _draw_path_intensity(
                vol, _um_to_voxel(p_um, voxel_zyx), _um_to_voxel(end_um, voxel_zyx), float(speed[i, j]), origin
            )
    return _dilate_intensity(vol, thickness)


def _rasterize_vorticity_volume(
    sff: dict[str, np.ndarray],
    centre: np.ndarray,
    R: float,
    voxel_zyx: tuple[float, float, float],
    shape: tuple[int, int, int],
    supersample: int = 5,
    origin: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Signed surface curl painted on the shell as a float (Z, Y, X) volume.

    The value is the physical curl (1/min): positive = counter-clockwise,
    negative = clockwise; a diverging colormap then shows rotation sense *and*
    strength. Off-shell voxels are NaN (encoded as background later).
    """
    from bfs2.plugins._fluidization_geometry import helmholtz_decompose_latlon

    lats = sff["lats"]
    lons = sff["lons"]
    v_lat = np.nan_to_num(_fill_latlon_gaps(sff["v_lat_mean"]))
    v_lon = np.nan_to_num(_fill_latlon_gaps(sff["v_lon_mean"]))
    _, curl = helmholtz_decompose_latlon(v_lat, v_lon, lats, lons, R)
    vol = np.full(shape, np.nan, dtype=np.float32)
    oz, oy, ox = origin
    Z, Y, X = shape
    s = max(1, int(supersample))
    fine_lat = np.linspace(float(lats.min()), float(lats.max()), len(lats) * s)
    fine_lon = np.linspace(float(lons.min()), float(lons.max()), len(lons) * s)
    for fla in fine_lat:
        i = _nearest_index(lats, float(fla))
        for flo in fine_lon:
            j = _nearest_index(lons, float(flo))
            z, y, x = _um_to_voxel(_shell_point_um(float(fla), float(flo), centre, R), voxel_zyx)
            z, y, x = z - oz, y - oy, x - ox
            if 0 <= z < Z and 0 <= y < Y and 0 <= x < X:
                vol[z, y, x] = float(curl[i, j])
    return vol


def _encode_speed_uint16(vol: np.ndarray) -> np.ndarray:
    """Fixed-point uint16 of a speed volume (um/min): pixel = speed * 1000."""
    scaled = np.round(np.nan_to_num(vol) * _OVERLAY_SPEED_SCALE)
    return np.clip(scaled, 0, _OVERLAY_UINT16_MAX).astype(np.uint16)


def _encode_curl_uint16(vol: np.ndarray) -> np.ndarray:
    """Fixed-point signed uint16 of a curl volume (1/min): off-shell -> 0,
    shell -> round(curl * scale) + offset (offset = zero-rotation midpoint)."""
    out = np.zeros(vol.shape, dtype=np.uint16)
    shell = np.isfinite(vol)
    enc = np.round(vol[shell] * _OVERLAY_CURL_SCALE) + _OVERLAY_CURL_OFFSET
    out[shell] = np.clip(enc, 1, _OVERLAY_UINT16_MAX).astype(np.uint16)
    return out


# Per-kind: (rasterizer-key, uint16 encoder, metadata describing the fixed scale).
_OVERLAY_ENCODINGS: dict[str, dict[str, Any]] = {
    "streamlines": {
        "encode": _encode_speed_uint16,
        "unit": "nm/min",
        "scale": _OVERLAY_SPEED_SCALE,
        "diverging": False,
    },
    "flow_arrows": {
        "encode": _encode_speed_uint16,
        "unit": "nm/min",
        "scale": _OVERLAY_SPEED_SCALE,
        "diverging": False,
    },
    "vorticity": {
        "encode": _encode_curl_uint16,
        "unit": "1/min",
        "scale": _OVERLAY_CURL_SCALE,
        "offset": _OVERLAY_CURL_OFFSET,
        "diverging": True,
    },
}


def _write_overlay_tifs(
    sff_per_frame: list[dict[str, np.ndarray]],
    sphere_per_time: list[dict[str, Any]],
    times_for_frames: list[int],
    voxel_zyx: tuple[float, float, float],
    mask_shape: tuple[int, int, int],
    layout: Any,
    scene: str,
    name_template: str,
    kinds: tuple[str, ...] = ("streamlines", "flow_arrows", "vorticity"),
    density: float = 1.4,
    arrow_stride: int = 1,
    thickness: int = 1,
    colormap: str = "turbo",
    channel_filter: str = "",
) -> dict[str, Path]:
    """Rasterise the per-timepoint tangent flow into 3D **image** TIFs under
    ``plugin_output/<slug>/images/<kind>/<scene>/`` so the Visualize tab can
    overlay colour-encoded magnitude on the track masks.

    Each timepoint is a ``(Z, Y, X)`` uint16 fixed-point volume in the mask's
    voxel grid (pixel = physical value x a fixed scale; see ``_OVERLAY_*_SCALE``),
    zstd-compressed with the scale/unit recorded in the TIF metadata. A small
    ``overlay_render.json`` sidecar records the chosen colormap per kind so the
    Visualize loader can match the rendered plots.
    """
    import json

    import tifffile

    sphere_by_t = {int(s["timepoint"]): s for s in sphere_per_time}
    out_dirs: dict[str, Path] = {}
    frame_times = times_for_frames or list(range(len(sff_per_frame)))
    rasterizers = {
        "streamlines": lambda sff, c, R, sh, org: _rasterize_streamlines_volume(
            sff, c, R, voxel_zyx, sh, density, thickness, org
        ),
        "flow_arrows": lambda sff, c, R, sh, org: _rasterize_arrows_volume(
            sff, c, R, voxel_zyx, sh, arrow_stride, thickness, org
        ),
        "vorticity": lambda sff, c, R, sh, org: _rasterize_vorticity_volume(sff, c, R, voxel_zyx, sh, origin=org),
    }
    for kind in kinds:
        raster = rasterizers.get(kind)
        enc_spec = _OVERLAY_ENCODINGS.get(kind)
        if raster is None or enc_spec is None:
            continue
        dest = layout.kind_scene_dir("images", kind, scene)
        # Diverging (vorticity) keeps a fixed map; speed overlays use the choice.
        kind_cmap = "RdBu_r" if enc_spec["diverging"] else colormap
        meta_base = {
            "axes": "ZYX",
            "unit": enc_spec["unit"],
            "scale": enc_spec["scale"],
            "colormap": kind_cmap,
        }
        if "offset" in enc_spec:
            meta_base["offset"] = enc_spec["offset"]
        wrote = 0
        for sff, t in zip(sff_per_frame, frame_times, strict=False):
            s = sphere_by_t.get(int(t))
            if s is None or not np.isfinite(s.get("radius", np.nan)) or s["radius"] <= 0:
                continue
            centre = np.array([s["centre_z"], s["centre_y"], s["centre_x"]], dtype=float)
            R = float(s["radius"])
            # SP10/SP23: rasterize into the shell's tight voxel bounding box so the
            # heavy float32 raster + grey-dilation working buffers are bbox-sized,
            # not full (Z, Y, X). The encoded crop is scattered back into a
            # full-shape uint16 frame, so the written TIF is byte-identical to
            # rasterizing the whole volume. ``pad`` covers the dilation footprint,
            # the arrow reach (~0.06 R beyond the shell), and line-draw rounding.
            min_vox = min(voxel_zyx)
            pad = int(thickness) + int(np.ceil(0.06 * R / min_vox)) + 2
            lo, hi = _shell_voxel_bbox(centre, R, voxel_zyx, mask_shape, pad)
            bbox_shape = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
            vol = np.zeros(mask_shape, dtype=np.uint16)
            if all(d > 0 for d in bbox_shape):
                crop = enc_spec["encode"](raster(sff, centre, R, bbox_shape, lo))
                vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = crop
            try:
                fname = name_template.format(t=int(t))
            except Exception:
                fname = f"{scene}_T{int(t):03d}.tif"
            # Inject the nuclei tracking channel when the name lacks one so the
            # OME-Zarr converter's channel filter keeps these overlays.
            stem, ext = os.path.splitext(fname)
            fname = ensure_channel_token(stem, channel_filter) + ext
            out_path = dest / fname

            def _w(p: Path = out_path, v: np.ndarray = vol, mb: dict[str, Any] = meta_base) -> None:
                tifffile.imwrite(p, v, compression="zstd", compressionargs={"level": 3}, predictor=True, metadata=mb)

            _retry_write(_w, out_path)
            wrote += 1
        if wrote:
            (dest / "overlay_render.json").write_text(json.dumps(meta_base), encoding="utf-8")
            out_dirs[f"overlay_{kind}"] = dest
    return out_dirs


def _write_mp4_frames(frame_pngs: list[bytes], mp4_path: Path, fps: int = 4) -> str | None:
    """Encode in-memory PNG frames to an MP4 robustly.

    Drops the alpha channel and pads to even dimensions (libx264 / yuv420p need
    RGB and divisible-by-2 width/height), then writes via imageio-ffmpeg.
    Returns ``None`` on success or an error string on failure, so the caller can
    surface *why* the MP4 was not produced instead of failing silently.
    """
    from io import BytesIO

    try:
        import imageio.v3 as iio
    except Exception as exc:  # pragma: no cover - imageio is a core dep
        return f"imageio not importable: {exc}"
    try:
        frames = []
        for b in frame_pngs:
            arr = iio.imread(BytesIO(b))
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., :3]  # drop alpha
            h, w = arr.shape[:2]
            if h % 2 or w % 2:
                arr = np.pad(arr, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
            frames.append(arr)
        iio.imwrite(
            mp4_path,
            np.stack(frames),
            plugin="FFMPEG",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc} (is imageio-ffmpeg installed?)"


def _export_overlay_tifs_from_results(
    results: dict[str, Any],
    layout: Any,
    tracks_path: Path,
    nuclei_template: str | None,
    cells_template: str | None,
    voxel_zyx: tuple[float, float, float],
    density: float = 1.4,
    arrow_stride: int = 1,
    thickness: int = 1,
    colormap: str = "turbo",
    channel_filter: str = "",
) -> dict[str, Path]:
    """Prepare scene / volume shape / filename and write the 3D overlay TIFs.

    Pulls the per-frame tangent flow and per-timepoint sphere geometry from
    ``results``, sizes the volume to the segmentation masks (or, if no masks
    were given, a bounding volume from the shell extent), and names the files
    after the input mask filename pattern so the Visualize tab stacks them.
    """
    geo = results.get("geodesic_results") or {}
    sff_per_frame = geo.get("spherical_flow_field_per_frame", [])
    sphere_per_time = results.get("sphere_per_time", [])
    if not sff_per_frame or not sphere_per_time:
        return {}
    times_for_frames = geo.get("times_for_frames", [])

    scene = Path(tracks_path).parent.name or "scene"
    template = nuclei_template or cells_template or f"{scene}_T{{t:03d}}.tif"

    mask_shape = results.get("mask_shape")
    if mask_shape is None:
        # Fall back to a bounding volume that contains the shell at every frame.
        maxidx: list[float] = [1.0, 1.0, 1.0]
        for s in sphere_per_time:
            R = float(s.get("radius", float("nan")))
            if not np.isfinite(R) or R <= 0:
                continue
            for ax, c in enumerate((s["centre_z"], s["centre_y"], s["centre_x"])):
                maxidx[ax] = max(maxidx[ax], (float(c) + R) / voxel_zyx[ax])
        mask_shape = tuple(int(np.ceil(v)) + 5 for v in maxidx)  # type: ignore[assignment]

    return _write_overlay_tifs(
        sff_per_frame,
        sphere_per_time,
        times_for_frames,
        voxel_zyx,
        mask_shape,  # type: ignore[arg-type]
        layout,
        scene,
        template,
        density=density,
        arrow_stride=arrow_stride,
        thickness=thickness,
        colormap=colormap,
        channel_filter=channel_filter,
    )


def _render_streamline_videos(
    sff_per_frame: list[dict[str, np.ndarray]],
    times_for_frames: list[int],
    output_dir: Path,
    want_gif: bool,
    want_mp4: bool,
    want_sphere3d: bool,
    dpi: int = 100,
    density: float = 1.4,
    arrow_stride: int = 1,
    colormap: str = "turbo",
) -> dict[str, Path]:
    """Render per-frame tangent flow as streamline animations.

    Creates up to three outputs in ``output_dir`` (skipping any whose flag
    is False):
      * ``streamlines.gif``       - equirectangular streamline animation (Pillow)
      * ``streamlines.mp4``       - same content as MP4 (requires ffmpeg;
                                     falls back silently if unavailable)
      * ``streamlines_sphere.mp4``/``.gif`` - rotating 3D sphere with
        streamlines on its surface

    Returns a dict of generated paths keyed by output kind.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_paths: dict[str, Path] = {}
    if not sff_per_frame:
        return out_paths

    # Common grid (all frames share the same lat/lon binning).
    lats = sff_per_frame[0]["lats"]
    lons = sff_per_frame[0]["lons"]
    LON, LAT = np.meshgrid(lons, lats)
    # Common colour scale = robust ~99th percentile of the true mean speed.
    vmax = _robust_speed_vmax(sff_per_frame)

    # Build a list of in-memory frame buffers shared by GIF + MP4 paths.
    from io import BytesIO

    frame_pngs: list[bytes] = []
    for sff, t in zip(sff_per_frame, times_for_frames or range(len(sff_per_frame)), strict=False):
        fig, ax = plt.subplots(figsize=(8, 4))
        # Gap-fill the sparse per-frame field so the speed underlay and the
        # streamlines form a continuous surface instead of blocky islands.
        U, V, _ = _filled_flow_for_render(sff)
        speed_field = _render_speed_field(sff)
        # Mean-speed underlay (gouraud shading smooths the coarse grid).
        im = ax.pcolormesh(
            lons,
            lats,
            speed_field,
            cmap=colormap,
            shading="gouraud",
            vmin=0.0,
            vmax=vmax,
        )
        # Streamlines from v_lon (x-component) and v_lat (y-component); colour
        # the lines by local speed so direction and magnitude read together.
        U = np.nan_to_num(U, nan=0.0)
        V = np.nan_to_num(V, nan=0.0)
        speed = np.sqrt(U * U + V * V)
        try:
            lw = 0.6 + 1.4 * (speed / vmax)
            ax.streamplot(LON, LAT, U, V, color="white", density=density, linewidth=lw, arrowsize=0.9)
        except Exception:
            # Streamplot can fail on near-zero fields; fall back to quiver.
            ax.quiver(LON[::2, ::2], LAT[::2, ::2], U[::2, ::2], V[::2, ::2], color="white")
        ax.set_xlim(lons.min(), lons.max())
        ax.set_ylim(lats.min(), lats.max())
        ax.set_xlabel("longitude (deg)")
        ax.set_ylabel("latitude (deg)")
        ax.set_title(f"Tangent flow streamlines, t = {int(t)}")
        fig.colorbar(im, ax=ax, label="mean speed (um/min)")
        fig.tight_layout()
        buf = BytesIO()
        _safe_savefig(fig, buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frame_pngs.append(buf.read())

    # GIF via imageio if available; else PIL.
    if want_gif:
        try:
            import imageio.v3 as iio

            frames = [iio.imread(BytesIO(b)) for b in frame_pngs]
            gif_path = output_dir / "streamlines.gif"
            iio.imwrite(gif_path, frames, duration=300, loop=0)
            out_paths["streamlines_gif"] = gif_path
        except Exception:
            try:
                from PIL import Image

                imgs = [Image.open(BytesIO(b)).convert("RGB") for b in frame_pngs]
                gif_path = output_dir / "streamlines.gif"
                imgs[0].save(
                    gif_path,
                    save_all=True,
                    append_images=imgs[1:],
                    duration=300,
                    loop=0,
                )
                out_paths["streamlines_gif"] = gif_path
            except Exception as exc:
                logger.warning("GIF render failed: %s", exc)

    # MP4 via imageio + ffmpeg; fall back to an animated GIF if ffmpeg is
    # unavailable. The explicit ``plugin="FFMPEG"`` prevents imageio from
    # silently dispatching the .mp4 write to the tifffile plugin (which rejects
    # ``fps`` -> "TiffWriter.write() got an unexpected keyword argument 'fps'").
    if want_mp4:
        mp4_path = output_dir / "streamlines.mp4"
        err = _write_mp4_frames(frame_pngs, mp4_path)
        if err is None:
            out_paths["streamlines_mp4"] = mp4_path
        else:
            # Surface the reason in a discoverable file (and the log) instead of
            # silently producing only a GIF.
            note = output_dir / "streamlines.mp4.FAILED.txt"
            note.write_text(f"MP4 not written: {err}\n", encoding="utf-8")
            out_paths["streamlines_mp4_error"] = note
            logger.warning("Streamline MP4 not written: %s", err)
            if "streamlines_gif" not in out_paths:
                gif = _stitch_gif(frame_pngs, output_dir / "streamlines.gif")
                if gif is not None:
                    out_paths["streamlines_gif"] = gif

    # Animated spherical flow field (magnitude + direction per timepoint). The
    # static time-averaged PNG remains the report summary; this GIF lets the
    # scientist watch the field evolve over the timelapse.
    if want_gif:
        try:
            ff_path = _render_flow_field_animation(
                sff_per_frame, times_for_frames, output_dir, dpi=dpi, colormap=colormap
            )
            if ff_path is not None:
                out_paths["spherical_flow_field_gif"] = ff_path
        except Exception as exc:
            logger.warning("Flow-field animation render failed: %s", exc)

    # 3D rotating sphere render.
    if want_sphere3d:
        try:
            sphere_path = _render_sphere3d_streamlines(
                sff_per_frame, times_for_frames, output_dir, dpi=dpi, arrow_stride=arrow_stride, colormap=colormap
            )
            if sphere_path is not None:
                out_paths["streamlines_sphere"] = sphere_path
        except Exception as exc:
            logger.warning("3D sphere render failed: %s", exc)

    return out_paths


def _render_flow_field_animation(
    sff_per_frame: list[dict[str, np.ndarray]],
    times_for_frames: list[int],
    output_dir: Path,
    dpi: int = 100,
    colormap: str = "turbo",
) -> Path | None:
    """Per-timepoint spherical flow field animated into ``spherical_flow_field.gif``.

    Mirrors the static two-panel summary (tangent-flow magnitude + HSV
    direction with a quiver overlay) but one frame per timepoint, with empty
    bins gap-filled so each frame reads as a continuous surface.
    """
    import matplotlib

    matplotlib.use("Agg")
    from io import BytesIO

    import matplotlib.pyplot as plt

    if not sff_per_frame:
        return None

    lats = sff_per_frame[0]["lats"]
    lons = sff_per_frame[0]["lons"]
    vmax = _robust_speed_vmax(sff_per_frame)
    step = max(1, len(lats) // 12)
    lons2d, lats2d = np.meshgrid(lons[::step], lats[::step])

    frame_pngs: list[bytes] = []
    for sff, t in zip(sff_per_frame, times_for_frames or range(len(sff_per_frame)), strict=False):
        U, V, _ = _filled_flow_for_render(sff)
        speed_field = _render_speed_field(sff)
        angle = np.arctan2(V, U) % (2 * np.pi)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        im = axes[0].pcolormesh(lons, lats, speed_field, cmap=colormap, shading="gouraud", vmin=0.0, vmax=vmax)
        axes[0].set_xlabel("longitude (deg)")
        axes[0].set_ylabel("latitude (deg)")
        axes[0].set_title("Mean tangential speed (um/min)")
        fig.colorbar(im, ax=axes[0])
        im2 = axes[1].pcolormesh(lons, lats, angle, cmap="hsv", shading="gouraud", vmin=0.0, vmax=2 * np.pi)
        axes[1].quiver(
            lons2d,
            lats2d,
            np.nan_to_num(U[::step, ::step]),
            np.nan_to_num(V[::step, ::step]),
            color="white",
            pivot="middle",
        )
        axes[1].set_xlabel("longitude (deg)")
        axes[1].set_ylabel("latitude (deg)")
        axes[1].set_title("Tangent-flow direction (HSV) + quiver")
        fig.colorbar(im2, ax=axes[1])
        fig.suptitle(f"Spherical velocity field, t = {int(t)}")
        fig.tight_layout()
        buf = BytesIO()
        _safe_savefig(fig, buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frame_pngs.append(buf.read())

    return _stitch_gif(frame_pngs, output_dir / "spherical_flow_field.gif")


def _stitch_gif(frame_pngs: list[bytes], gif_path: Path) -> Path | None:
    """Stitch a list of in-memory PNG frames into an animated GIF.

    Tries imageio first, then falls back to Pillow. Returns the written path,
    or ``None`` if neither backend is available.
    """
    from io import BytesIO

    if not frame_pngs:
        return None
    try:
        import imageio.v3 as iio

        frames = [iio.imread(BytesIO(b)) for b in frame_pngs]
        iio.imwrite(gif_path, frames, duration=300, loop=0)
        return gif_path
    except Exception:
        try:
            from PIL import Image

            imgs = [Image.open(BytesIO(b)).convert("RGB") for b in frame_pngs]
            imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=300, loop=0)
            return gif_path
        except Exception as exc:
            logger.warning("GIF stitch failed for %s: %s", gif_path.name, exc)
            return None


def _render_velocity_pdf_animation(
    tracks_csv: Path,
    output_dir: Path,
    units: str = "um/min",
    dpi: int = 100,
) -> Path | None:
    """Animate the per-timepoint speed distribution into ``velocity_pdf.gif``.

    Cell speeds drift over a timelapse, so a single time-pooled histogram hides
    real changes. This reads ``tracks_corrected_with_velocities.csv`` (column
    ``v``, in ``units``), histograms each timepoint on shared bins and a shared
    y-axis, and stitches the frames into a GIF. Returns the path or ``None`` if
    the data / plotting backends are unavailable.
    """
    import matplotlib

    matplotlib.use("Agg")
    from io import BytesIO

    import matplotlib.pyplot as plt
    import pandas as pd

    if not tracks_csv.exists():
        return None
    df = pd.read_csv(tracks_csv)
    if "v" not in df.columns or "timepoint" not in df.columns or df.empty:
        return None

    speeds_all = pd.to_numeric(df["v"], errors="coerce").to_numpy()
    speeds_all = speeds_all[np.isfinite(speeds_all) & (speeds_all >= 0)]
    if speeds_all.size == 0:
        return None
    hi = float(np.nanpercentile(speeds_all, 99.5))
    hi = max(hi, 1e-9)
    bins = np.linspace(0.0, hi, 41)
    centres = 0.5 * (bins[:-1] + bins[1:])

    times = sorted(int(t) for t in df["timepoint"].dropna().unique())
    # Shared y-axis: max density across all frames so heights are comparable.
    ymax = 1e-9
    per_frame_density: list[np.ndarray] = []
    for t in times:
        sp = pd.to_numeric(df.loc[df["timepoint"] == t, "v"], errors="coerce").to_numpy()
        sp = sp[np.isfinite(sp) & (sp >= 0)]
        dens, _ = np.histogram(sp, bins=bins, density=True) if sp.size else (np.zeros(len(centres)), None)
        per_frame_density.append(dens)
        ymax = max(ymax, float(dens.max()) if dens.size else 0.0)

    frame_pngs: list[bytes] = []
    for t, dens in zip(times, per_frame_density, strict=False):
        fig, ax = plt.subplots()
        ax.plot(centres, dens, marker="o")
        ax.set_xlim(0.0, hi)
        ax.set_ylim(0.0, ymax * 1.05)
        ax.set_xlabel(f"speed ({units})")
        ax.set_ylabel("density")
        ax.set_title(f"Velocity PDF, t = {int(t)}")
        fig.tight_layout()
        buf = BytesIO()
        _safe_savefig(fig, buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frame_pngs.append(buf.read())

    return _stitch_gif(frame_pngs, output_dir / "velocity_pdf.gif")


def _render_sphere3d_streamlines(
    sff_per_frame: list[dict[str, np.ndarray]],
    times_for_frames: list[int],
    output_dir: Path,
    dpi: int = 100,
    arrow_stride: int = 1,
    colormap: str = "turbo",
) -> Path | None:
    """Rotating 3D sphere with arrows showing tangent flow at grid points.

    Per-frame: render a wireframe sphere + per-grid-point quiver in 3D,
    rotate the camera azimuth a few degrees per frame for parallax, save
    each frame and stitch into MP4 (or GIF fallback).
    """
    import matplotlib

    matplotlib.use("Agg")
    from io import BytesIO

    import matplotlib.pyplot as plt

    if not sff_per_frame:
        return None

    lats = sff_per_frame[0]["lats"]
    lons = sff_per_frame[0]["lons"]
    R = 1.0  # unit sphere; magnitudes scaled below
    # Mesh of unit sphere positions for the wireframe.
    u, v_ = np.meshgrid(np.radians(lons), np.radians(lats))
    sphere_x = R * np.cos(v_) * np.cos(u)
    sphere_y = R * np.cos(v_) * np.sin(u)
    sphere_z = R * np.sin(v_)

    # Tangent basis at each grid point in 3D Cartesian (z, y, x).
    def _tangent_xyz(lat_r: np.ndarray, lon_r: np.ndarray):
        """Cartesian (x, y, z) unit tangent basis (e_lat, e_lon) at each grid point.

        Used by the 3D streamline render to convert (v_lat, v_lon) into
        Cartesian arrows on the unit sphere surface.
        """
        e_lat_x = -np.sin(lat_r) * np.cos(lon_r)
        e_lat_y = -np.sin(lat_r) * np.sin(lon_r)
        e_lat_z = np.cos(lat_r)
        e_lon_x = -np.sin(lon_r)
        e_lon_y = np.cos(lon_r)
        e_lon_z = np.zeros_like(lon_r)
        return (
            np.stack([e_lat_x, e_lat_y, e_lat_z], axis=-1),
            np.stack([e_lon_x, e_lon_y, e_lon_z], axis=-1),
        )

    e_lat_xyz, e_lon_xyz = _tangent_xyz(v_, u)

    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    vmax = _robust_speed_vmax(sff_per_frame)
    # Fixed visible arrow length so vectors read as arrows, not pixels.
    arrow_len = 0.28
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = colormaps[colormap] if colormap in colormaps else colormaps["turbo"]

    frame_pngs: list[bytes] = []
    n_frames = len(sff_per_frame)
    s = max(1, int(arrow_stride))  # arrow stride (tunable; 9 x 18 grid is coarse)
    for idx, (sff, t) in enumerate(zip(sff_per_frame, times_for_frames or range(n_frames), strict=False)):
        # Gap-fill so arrows cover the surface rather than a sparse scatter.
        v_lat = np.nan_to_num(_fill_latlon_gaps(sff["v_lat_mean"]), nan=0.0)
        v_lon = np.nan_to_num(_fill_latlon_gaps(sff["v_lon_mean"]), nan=0.0)
        # Colour by true mean speed; direction from the mean tangent vector.
        mag = np.nan_to_num(_render_speed_field(sff), nan=0.0)
        # Cartesian tangent vectors, normalised to a uniform visible length and
        # tinted by speed so direction is legible everywhere data exists.
        Vx = v_lat * e_lat_xyz[..., 0] + v_lon * e_lon_xyz[..., 0]
        Vy = v_lat * e_lat_xyz[..., 1] + v_lon * e_lon_xyz[..., 1]
        Vz = v_lat * e_lat_xyz[..., 2] + v_lon * e_lon_xyz[..., 2]
        safe_mag = np.where(mag > 1e-12, mag, 1.0)
        Vx = arrow_len * Vx / safe_mag
        Vy = arrow_len * Vy / safe_mag
        Vz = arrow_len * Vz / safe_mag
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        # Shaded sphere surface gives the arrows a body to sit on.
        ax.plot_surface(
            sphere_x, sphere_y, sphere_z, color="0.15", alpha=0.25, linewidth=0, antialiased=True, shade=False
        )
        xs = sphere_x[::s, ::s].ravel()
        ys = sphere_y[::s, ::s].ravel()
        zs = sphere_z[::s, ::s].ravel()
        us = Vx[::s, ::s].ravel()
        vs = Vy[::s, ::s].ravel()
        ws = Vz[::s, ::s].ravel()
        mags = mag[::s, ::s].ravel()
        keep = mags > (0.02 * vmax)  # drop essentially-still bins
        colors = cmap(norm(mags[keep]))
        ax.quiver(
            xs[keep],
            ys[keep],
            zs[keep],
            us[keep],
            vs[keep],
            ws[keep],
            length=1.0,
            normalize=False,
            colors=colors,
            linewidth=1.4,
        )
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_zlim(-1.2, 1.2)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=20, azim=(idx * 360.0 / max(n_frames, 1)) % 360)
        ax.set_title(f"3D tangent flow, t = {int(t)}")
        ax.set_axis_off()
        fig.tight_layout()
        buf = BytesIO()
        _safe_savefig(fig, buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frame_pngs.append(buf.read())

    # MP4 first (robust writer); fall back to GIF, recording why if MP4 failed.
    mp4_path = output_dir / "streamlines_sphere.mp4"
    err = _write_mp4_frames(frame_pngs, mp4_path)
    if err is None:
        return mp4_path
    (output_dir / "streamlines_sphere.mp4.FAILED.txt").write_text(f"MP4 not written: {err}\n", encoding="utf-8")
    logger.warning("Sphere MP4 not written: %s", err)
    return _stitch_gif(frame_pngs, output_dir / "streamlines_sphere.gif")


# ---------------------------------------------------------------------------
# HTML / PDF report
# ---------------------------------------------------------------------------


# Per-figure interpretation shown in the HTML/PDF report. One "what it shows /
# how to read it / what to conclude" note per generated PNG. Order is the order
# figures appear in the report (grouped by analysis family). Keep keys in sync
# with the savefig filenames in the plotting helpers; a unit test enforces that
# every generated plot has an entry here.
_PLOT_INTERPRETATIONS: dict[str, str] = {
    "msd.png": (
        "Mean squared displacement vs lag (log-log). The slope alpha classifies motion: "
        "alpha ~ 1 is diffusive (fluid-like), alpha < 1 is sub-diffusive (caged / jammed), "
        "and alpha ~ 2 is ballistic (directed). Conclusion: read alpha to judge fluid vs solid."
    ),
    "crmsd.png": (
        "Cage-relative MSD: displacement measured relative to each cell's neighbours, removing "
        "collective drift. A low plateau means cells rattle inside a stable cage (jammed); "
        "continued rise means cages break and the tissue flows."
    ),
    "fs_curve.png": (
        "Self-intermediate scattering function F_s(q*, lag). Its decay time tau_alpha is the "
        "structural-relaxation timescale; a long plateau before decay is a caging/glassy signature."
    ),
    "alpha2.png": (
        "Non-Gaussian parameter alpha2 of the displacement distribution. Values well above 0 indicate "
        "dynamical heterogeneity (coexisting fast and slow cells) -- a hallmark of glassy, near-jammed tissue."
    ),
    "velocity_pdf.png": (
        "Distribution of cell speeds. The peak is the typical speed; a long tail flags active outliers and "
        "a bimodal shape hints at two populations (e.g. dividing vs migratory)."
    ),
    "vel_autocorr.png": (
        "Velocity autocorrelation C_v(lag). The area under the positive part is the persistence time: "
        "fast decay to 0 = random reorientation; a slow decay = persistent directed motion."
    ),
    "vac_variants.png": (
        "Velocity autocorrelation computed several ways (raw vs drift-removed, with/without a minimum "
        "track-length filter). Agreement between curves indicates the persistence estimate is robust to drift and short tracks."
    ),
    "Q_curve.png": (
        "Self-overlap order parameter Q(a, lag). The lag at which Q falls to 1/e is the relaxation time "
        "tau_alpha; longer tau_alpha = slower structural rearrangement = more jammed/solid-like."
    ),
    "chi4_curve.png": (
        "Four-point susceptibility chi4(lag). Its peak height scales with the size of cooperatively "
        "rearranging regions; a larger peak means more spatially correlated (heterogeneous) dynamics."
    ),
    "spatial_vel_corr.png": (
        "Spatial velocity correlation C_vv(r) vs Euclidean separation. The decay length xi_v is how far "
        "coordinated motion extends; larger xi_v = more collective, flow-like (solid-like) motion."
    ),
    "velocity_orientation_correlation.png": (
        "Magnitude-free alignment <cos(theta_ij)> vs separation. Isolates directional coordination from speed: "
        "1 = perfectly aligned neighbours, 0 = isotropic, negative = anti-aligned."
    ),
    "polarization_over_time.png": (
        "Per-frame polarization (net alignment of cell velocities). Near 1 = coherent collective migration; "
        "near 0 = disordered motion. Note rigid rotation gives low polarization despite being ordered."
    ),
    "t1_rate_over_time.png": (
        "Rate of neighbour exchanges (T1-like events) per frame. Higher = more topological remodelling = more "
        "fluid tissue; near zero = neighbours fixed = jammed."
    ),
    "shape_index_over_time.png": (
        "Dimensionless cell shape index p0 over time. Above ~3.81 the vertex model predicts an unjammed (fluid) "
        "tissue; below ~3.81 predicts jammed (solid). Crossing this threshold marks a fluid-solid transition."
    ),
    "spheroid_eccentricity.png": (
        "PCA eccentricity of the cell cloud (0 = sphere, 1 = needle). Quantifies departure from a spherical "
        "lumenoid and any elongation/collapse over time."
    ),
    "sphere_radius_vs_N.png": (
        "Fitted shell radius and diameter (= 2x radius, dashed) plus cell count over time. Read the diameter "
        "curve directly against a known spheroid size. Context for the other metrics: growth, compaction, or "
        "loss of cells that could drive apparent (un)jamming. Count dropping while the shell keeps growing points "
        "to a segmentation/tracking artefact rather than real cell loss (see the volume and raw-vs-tracked plots)."
    ),
    "nuclei_volume_over_time.png": (
        "Mean / median nucleus volume (from the tracked voxel counts) and cell count over time. A dip in nucleus "
        "volume mid-timelapse -- e.g. G1 enrichment or mechanical compression as the shell crowds -- can explain a "
        "tracked-count dip: smaller / dimmer nuclei are more easily merged or missed by segmentation while the true "
        "cell number and the shell radius keep rising."
    ),
    "cell_count_raw_vs_tracked.png": (
        "Raw segmentation label count vs tracked-cell count per timepoint. If both dip together the mid-timelapse "
        "count drop is a segmentation artefact (merges / misses); if only the tracked count dips it is a tracking "
        "gap. Requires nuclei masks."
    ),
    "cumulative_translation.png": (
        "Cumulative matched-cell mean translation = the bulk drift removed before analysis. A smooth curve "
        "confirms the drift-removal step behaved; large jumps flag tracking/registration problems."
    ),
    "apparent_drift_fraction.png": (
        "Fraction of total motion that is bulk translation rather than internal rearrangement. High values mean "
        "the spheroid is mostly being carried/rotated rigidly; low values mean genuine internal flow."
    ),
    "Cvv_geodesic.png": (
        "Spatial velocity correlation using geodesic (on-surface) distance instead of straight-line distance. "
        "The surface-aware correlation length is the honest measure of collective motion on a curved lumenoid."
    ),
    "g_of_r_geodesic.png": (
        "Pair-correlation g(s) along the sphere surface. Peaks reveal preferred cell-cell spacing / packing order; "
        "a flat g(s) means a disordered (liquid-like) arrangement."
    ),
    "C_long_geodesic.png": (
        "Longitudinal velocity correlation on the surface (velocities projected onto the great-circle direction). "
        "Positive at short range = compressive/extensional flow; structure distinguishes shear from dilation."
    ),
    "spherical_flow_field.png": (
        "Tangent flow magnitude and direction unwrapped onto the lumenoid surface (equirectangular latitude x "
        "longitude). Shows where and how fast cells stream over the whole surface; coherent bands = organised flow."
    ),
    "helmholtz_decomposition.png": (
        "Helmholtz decomposition of the surface flow: divergence (left) marks expansion sources / contraction sinks; "
        "curl (right) marks rotation. Strong localized curl = surface vortices; strong divergence = growth/collapse zones."
    ),
}


def _finite(v: Any) -> float | None:
    """Coerce ``v`` to a finite float, or ``None`` if missing / non-finite."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _classify_alpha(alpha: float | None) -> str:
    """Map an MSD scaling exponent to a motion regime phrase."""
    if alpha is None:
        return "indeterminate"
    if alpha < 0.85:
        return "sub-diffusive (caged / jammed)"
    if alpha <= 1.15:
        return "diffusive (fluid-like)"
    if alpha < 1.85:
        return "super-diffusive (persistent, directed)"
    return "ballistic (strongly directed)"


def _build_findings(summary: dict[str, Any]) -> list[str]:
    """Turn the computed summary scalars into plain-language conclusions.

    Each returned string is a self-contained finding ("the data says X")
    rather than a description of what a plot type means. Only findings whose
    underlying number is present and finite are emitted.
    """
    units = summary.get("velocity_units", "um/min")
    findings: list[str] = []

    alpha = _finite(summary.get("alpha_from_MSD"))
    if alpha is not None:
        findings.append(
            f"Motion is {_classify_alpha(alpha)}: the MSD scaling exponent alpha = {alpha:.2f} "
            f"({'jammed/solid-like' if alpha < 0.85 else 'fluid-like or flowing' if alpha >= 0.85 else ''})."
        )

    mean_speed = _finite(summary.get("mean_speed"))
    if mean_speed is not None:
        findings.append(f"Typical cell speed is {mean_speed:.3g} {units}.")

    xi_v = _finite(summary.get("xi_v_correlation_length"))
    nn = _finite(summary.get("median_nn_distance"))
    if xi_v is not None:
        if nn is not None and nn > 0:
            ratio = xi_v / nn
            scale = "many cell diameters" if ratio >= 3 else "a few cells" if ratio >= 1.2 else "sub-cellular"
            findings.append(
                f"Coordinated motion spans {xi_v:.3g} um (~{ratio:.1f}x the {nn:.2g} um median "
                f"cell spacing) -- collective over {scale}."
            )
        else:
            findings.append(f"Velocity correlation length xi_v = {xi_v:.3g} um.")

    p_time = _finite(summary.get("persistence_time"))
    p_len = _finite(summary.get("persistence_length"))
    if p_time is not None or p_len is not None:
        bits = []
        if p_time is not None:
            bits.append(f"{p_time:.3g} {summary.get('time_units', 'min')}")
        if p_len is not None:
            bits.append(f"{p_len:.3g} um")
        findings.append("Directional persistence: " + " / ".join(bits) + " before cells reorient.")

    si = _finite(summary.get("mean_shape_index"))
    p0 = _finite(summary.get("p0_threshold"))
    cls = summary.get("jamming_classification")
    if si is not None and p0 is not None:
        findings.append(
            f"Mean cell shape index p0 = {si:.3f} vs the {p0:.2f} fluid/solid threshold -> "
            f"vertex-model prediction: {cls or ('fluid' if si >= p0 else 'solid')}."
        )

    drift = _finite(summary.get("mean_apparent_drift_fraction"))
    if drift is not None:
        mode = "mostly rigid body motion" if drift > 0.5 else "mostly genuine internal rearrangement"
        findings.append(f"{drift * 100:.0f}% of motion is bulk translation/rotation -> {mode}.")

    curl = _finite(summary.get("tangent_curl_rms"))
    div = _finite(summary.get("tangent_divergence_rms"))
    if curl is not None and div is not None:
        dom = "rotational (surface vortices)" if curl > div else "expansive/contractile (growth or collapse)"
        findings.append(f"Surface flow is predominantly {dom}: RMS curl = {curl:.2g} vs RMS divergence = {div:.2g}.")

    ecc = _finite(summary.get("mean_eccentricity"))
    if ecc is not None:
        shape = "near-spherical" if ecc < 0.3 else "moderately elongated" if ecc < 0.6 else "strongly elongated"
        findings.append(f"The cell cloud is {shape} (mean PCA eccentricity {ecc:.2f}).")

    rep_a2 = summary.get("representative_alpha2") or {}
    a2_vals = [f for f in (_finite(v) for v in rep_a2.values()) if f is not None]
    if a2_vals:
        peak = max(a2_vals)
        het = (
            "marked dynamical heterogeneity"
            if peak > 0.5
            else "modest heterogeneity"
            if peak > 0.1
            else "near-homogeneous dynamics"
        )
        findings.append(f"Non-Gaussian parameter peaks at alpha2 = {peak:.2f} -> {het}.")

    return findings


def _dynamic_plot_notes(summary: dict[str, Any]) -> dict[str, str]:
    """Per-figure 'this run' data lines keyed by figure filename.

    Complements the static :data:`_PLOT_INTERPRETATIONS` descriptions with the
    actual numbers this run produced, so the report interprets the data rather
    than only explaining the plot type.
    """
    units = summary.get("velocity_units", "um/min")
    notes: dict[str, str] = {}

    alpha = _finite(summary.get("alpha_from_MSD"))
    if alpha is not None:
        notes["msd.png"] = f"This run: alpha = {alpha:.2f} -> {_classify_alpha(alpha)}."

    mean_speed = _finite(summary.get("mean_speed"))
    if mean_speed is not None:
        notes["velocity_pdf.png"] = f"This run: mean cell speed = {mean_speed:.3g} {units}."

    xi_v = _finite(summary.get("xi_v_correlation_length"))
    if xi_v is not None:
        notes["spatial_vel_corr.png"] = f"This run: correlation length xi_v = {xi_v:.3g} um."

    si = _finite(summary.get("mean_shape_index"))
    p0 = _finite(summary.get("p0_threshold"))
    if si is not None and p0 is not None:
        notes["shape_index_over_time.png"] = (
            f"This run: mean p0 = {si:.3f} vs {p0:.2f} threshold -> "
            f"{summary.get('jamming_classification') or ('fluid' if si >= p0 else 'solid')}."
        )

    curl = _finite(summary.get("tangent_curl_rms"))
    div = _finite(summary.get("tangent_divergence_rms"))
    if curl is not None and div is not None:
        dom = "rotation-dominated" if curl > div else "divergence-dominated"
        notes["helmholtz_decomposition.png"] = f"This run: RMS curl = {curl:.2g}, RMS divergence = {div:.2g} -> {dom}."

    drift = _finite(summary.get("mean_apparent_drift_fraction"))
    if drift is not None:
        notes["apparent_drift_fraction.png"] = f"This run: {drift * 100:.0f}% of motion is bulk translation."

    ecc = _finite(summary.get("mean_eccentricity"))
    if ecc is not None:
        notes["spheroid_eccentricity.png"] = f"This run: mean eccentricity = {ecc:.2f}."

    rep_a2 = summary.get("representative_alpha2") or {}
    a2_vals = [f for f in (_finite(v) for v in rep_a2.values()) if f is not None]
    if a2_vals:
        notes["alpha2.png"] = f"This run: peak alpha2 = {max(a2_vals):.2f}."

    return notes


def _generate_reports(
    plots_dir: Path,
    tables_dir: Path | None = None,
    metadata_dir: Path | None = None,
) -> dict[str, Path]:
    """Build a self-contained ``report.html`` (and ``report.pdf`` if matplotlib's
    PdfPages is available) bundling the summary scalars, CSV tables, and
    every PNG figure under ``plots_dir`` for one-click sharing.
    """
    import base64

    tables_dir = tables_dir if tables_dir is not None else plots_dir
    metadata_dir = metadata_dir if metadata_dir is not None else plots_dir

    summary_path = metadata_dir / "metrics_summary.json"
    # Report every generated figure, in interpretation-map order (grouped by
    # family), each with its "what to conclude" note.
    plots = [p for p in _PLOT_INTERPRETATIONS if (plots_dir / p).exists()]

    summary: dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Spheroid Fluidization Report</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:960px;margin:32px auto;"
        "line-height:1.4} h1,h2{margin-top:24px} img{max-width:100%;height:auto;"
        "border:1px solid #ddd;padding:4px}</style></head><body>",
        "<h1>Spheroid Fluidization Metrics</h1><h2>Key Numbers</h2><ul>",
    ]

    def _li(k: str, v: Any) -> str:
        """Format one ``<li>`` row for the HTML report; floats use 4 sig figs."""
        if v is None:
            return f"<li><b>{k}</b>: n/a</li>"
        if isinstance(v, float):
            return f"<li><b>{k}</b>: {v:.4g}</li>"
        return f"<li><b>{k}</b>: {v}</li>"

    for key in [
        "alpha_from_MSD",
        "c_from_MSD",
        "median_nn_distance",
        "a_length_for_Q",
        "xi_v_correlation_length",
    ]:
        parts.append(_li(key, summary.get(key)))

    rep_a2 = summary.get("representative_alpha2", {})
    if rep_a2:
        parts.append("<li><b>representative_alpha2</b>:<ul>")
        for k, v in rep_a2.items():
            parts.append(f"<li>{k}: {'n/a' if v is None else f'{v:.4g}'}</li>")
        parts.append("</ul></li>")
    parts.append("</ul>")

    # Data-driven interpretation: state what the numbers mean, not just what the
    # plots are.
    findings = _build_findings(summary)
    if findings:
        parts.append("<h2>Key Findings</h2><ul>")
        for finding in findings:
            parts.append(f"<li>{finding}</li>")
        parts.append("</ul>")

    csvs = [
        "tracks_corrected_with_velocities.csv",
        "polarization_timeseries.csv",
        "t1_rate_timeseries.csv",
        "cell_shape_metrics.csv",
        "shape_index_summary.csv",
    ]
    csvs = [c for c in csvs if (tables_dir / c).exists()]
    if csvs:
        parts.append("<h2>Data Tables</h2><ul>")
        tables_rel = "../tables" if tables_dir != plots_dir else "."
        for c in csvs:
            href = f"{tables_rel}/{c}"
            parts.append(f"<li><a href='{href}' download>{c}</a></li>")
        parts.append("</ul>")

    dynamic_notes = _dynamic_plot_notes(summary)

    parts.append("<h2>Figures</h2>")
    parts.append(
        "<p style='color:#555'>Each figure below includes a short interpretation: "
        "what it shows and what this run's numbers indicate.</p>"
    )
    for p in plots:
        img_path = plots_dir / p
        interp = _PLOT_INTERPRETATIONS.get(p, "")
        note = dynamic_notes.get(p, "")
        try:
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            note_html = f"<p style='color:#1a5; font-weight:bold; margin:4px 0'>{note}</p>" if note else ""
            interp_html = (
                f"<p style='color:#333;background:#f6f6f6;padding:8px;border-left:3px solid #888'>{interp}</p>"
                if interp
                else ""
            )
            parts.append(
                f"<div><h3>{p}</h3>{interp_html}{note_html}<img src='data:image/png;base64,{b64}' alt='{p}'/></div>"
            )
        except Exception as e:
            parts.append(f"<p>Could not embed {p}: {e}</p>")
    parts.append("</body></html>")

    html_path = plots_dir / "report.html"
    html_path.write_text("\n".join(parts), encoding="utf-8")

    result: dict[str, Path] = {"report_html": html_path}

    if plots:
        try:
            import matplotlib.image as mpimg
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages

            pdf_path = plots_dir / "report.pdf"
            with PdfPages(pdf_path) as pdf:
                fig, ax = plt.subplots()
                ax.axis("off")
                lines = ["Spheroid Fluidization Metrics"]
                for key in [
                    "alpha_from_MSD",
                    "c_from_MSD",
                    "median_nn_distance",
                    "a_length_for_Q",
                    "xi_v_correlation_length",
                ]:
                    v = summary.get(key)
                    lines.append(f"{key}: {'n/a' if v is None else f'{v:.4g}'}")
                ax.text(0.05, 0.95, "\n".join(lines), va="top", ha="left", wrap=True)
                # PdfPages buffers pages; the file is written on context exit and
                # the whole block is already guarded for PermissionError below.
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

                # Key Findings page: the data-driven conclusions for this run.
                findings = _build_findings(summary)
                if findings:
                    fig, ax = plt.subplots()
                    ax.axis("off")
                    ax.text(0.05, 0.97, "Key Findings", va="top", ha="left", fontsize=12, fontweight="bold")
                    body = "\n".join(f"• {f}" for f in findings)
                    ax.text(0.05, 0.90, body, va="top", ha="left", fontsize=8, wrap=True)
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)

                dynamic_notes = _dynamic_plot_notes(summary)
                for p in plots:
                    try:
                        img = mpimg.imread(str(plots_dir / p))
                        fig, ax = plt.subplots()
                        ax.imshow(img)
                        ax.axis("off")
                        ax.set_title(p)
                        interp = _PLOT_INTERPRETATIONS.get(p, "")
                        note = dynamic_notes.get(p, "")
                        caption = "\n".join(t for t in (note, interp) if t)
                        if caption:
                            fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=7, wrap=True)
                        pdf.savefig(fig, bbox_inches="tight")
                        plt.close(fig)
                    except Exception:
                        pass
            result["report_pdf"] = pdf_path
        except Exception:
            logger.warning("PDF generation failed (matplotlib PdfPages unavailable)")

    return result
