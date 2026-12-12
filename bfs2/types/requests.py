"""
API Request Dataclasses for BFS2.

These dataclasses define the input contracts for all pipeline operations.
They use standard library dataclasses for zero-dependency operation,
with optional Pydantic validation available at boundaries.

Design Principles:
- All fields have sensible defaults where possible
- Required fields (like paths) have sentinel defaults for IDE support
- run_id is auto-generated if not provided
- config_hash enables reproducibility tracking
"""

from __future__ import annotations

import math
import numbers
import uuid
from dataclasses import dataclass, field, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

from bfs2.utils.feature_families import validate_feature_families
from bfs2.utils.path_utils import is_url_path

__all__ = [
    "BaseRequest",
    "PreprocessRequest",
    "SegmentationRequest",
    "TrainingRequest",
    "LabelFreeTrainingRequest",
    "TrackingRequest",
    "FeatureRequest",
    "ClassificationRequest",
    "PluginsRequest",
    "DenoiseProfileRequest",
    "NullModelRequest",
    "BOUNDARY_MODES",
    "TILE_GRIDS",
    "PROJECTION_TYPES",
    "TRACK_COLOR_MODES",
    "MONTAGE_TYPES",
    "VisualizationExportRequest",
    "MaxProjectionExportRequest",
    "ZStackMovieExportRequest",
    "TrackOverlayExportRequest",
    "FeatureHeatmapExportRequest",
    "MontageExportRequest",
    "TimepointSeriesExportRequest",
    "PipelineRequest",
]


def _generate_run_id() -> str:
    """Generate a unique run identifier."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique = uuid.uuid4().hex[:8]
    return f"run_{timestamp}_{unique}"


def _generate_analysis_id() -> str:
    """Generate a unique analysis identifier."""
    return f"analysis_{uuid.uuid4().hex[:12]}"


#: How mask harmonization treats nuclear voxels outside their matched cell: keep
#: them, shave them off the nucleus, reassign them to the neighbouring cell's
#: nucleus, or grow the cell over them (``expand_cells``). CSV and CLI values are
#: checked against this tuple because the harmonizer used to skip any name it did
#: not know, so an unsupported mode ran as "none" while the log named the mode.
BoundaryMode = Literal["none", "shave", "reassign", "expand_cells"]
BOUNDARY_MODES: tuple[BoundaryMode, ...] = get_args(BoundaryMode)

#: The frame Cellpose segments in (``seg_tile_grid``): ``cellpose`` segments the ROI crop on its own (tiles spread
#: over it, zeros beyond it, its own statistics, normalised flow following), so where the crop is cut changes the
#: masks; ``anchored`` tiles the crop on a fixed lattice at absolute coordinates with whole-volume statistics and
#: pixel-unit flow following, so content that moves with its crop gets the same masks; ``seg_tile_grid_halo``
#: (anchored only) adds real context beyond the crop and a dynamics halo, so the masks no longer depend on where the
#: crop is cut (bfs2/segmentation/band_run3d.py).
TileGrid = Literal["cellpose", "anchored"]
TILE_GRIDS: tuple[TileGrid, ...] = get_args(TileGrid)

#: Reductions the Max Projection export can apply along Z. Each name is also the
#: numpy function the exporter calls, so the two cannot drift apart.
PROJECTION_TYPES = ("max", "mean", "sum", "std")

#: Frame-linking methods ``track_method`` accepts. Only ``overlap`` is implemented
#: (Hungarian assignment on an overlap + distance cost, NucleusTracker._track_overlap);
#: ``hungarian`` and ``hybrid`` are older spellings the tracker maps onto it, kept so an
#: existing project CSV (registered default ``hybrid`` until 2.35) still loads.
TrackingMethod = Literal["overlap", "hungarian", "hybrid"]
TRACKING_METHODS: tuple[TrackingMethod, ...] = get_args(TrackingMethod)

#: Cellpose 3 restoration models the denoise runner loads (``denoise_model``), each a name in
#: ``cellpose.denoise.MODEL_NAMES``: every denoise, deblur and one-click model (one-click models are
#: trained on noise, blur and downsampling together), for the cyto3, cyto2 and nuclei families and the
#: cyto2/nuclei loss variants (per = perceptual, seg = segmentation, rec = reconstruction). Of the upsampling models only the two this list carried
#: before are kept; the others, and the aniso models, resample the image to a different size than the
#: input, so they are not offered. Validated because Cellpose falls back to its default for a name it
#: does not know, so a typo would run another model while the CSV named this one.
DenoiseModel = Literal[
    "denoise_cyto3",
    "denoise_cyto2",
    "denoise_per_cyto2",
    "denoise_seg_cyto2",
    "denoise_rec_cyto2",
    "denoise_nuclei",
    "denoise_per_nuclei",
    "denoise_seg_nuclei",
    "denoise_rec_nuclei",
    "deblur_cyto3",
    "deblur_cyto2",
    "deblur_per_cyto2",
    "deblur_seg_cyto2",
    "deblur_rec_cyto2",
    "deblur_nuclei",
    "deblur_per_nuclei",
    "deblur_seg_nuclei",
    "deblur_rec_nuclei",
    "oneclick_cyto3",
    "oneclick_cyto2",
    "oneclick_per_cyto2",
    "oneclick_seg_cyto2",
    "oneclick_rec_cyto2",
    "oneclick_nuclei",
    "oneclick_per_nuclei",
    "oneclick_seg_nuclei",
    "oneclick_rec_nuclei",
    "upsample_cyto3",
    "upsample_nuclei",
]
DENOISE_MODELS: tuple[DenoiseModel, ...] = get_args(DenoiseModel)

#: Track-overlay coloring modes with an actual data source in the exporter.
TRACK_COLOR_MODES = ("track_id", "velocity")

#: What a Montage's panels are. Each name is a branch in ``export_montage``, so
#: an unlisted value would build an empty panel list and export nothing.
MONTAGE_TYPES = ("timepoints", "z_slices", "channels", "cells")

#: The single ``Path`` instance ``BaseRequest``'s default_factory hands out. A
#: subclass that derives its own output_dir tells "the caller passed one" from
#: "nobody did" by IDENTITY (``is``), never equality: an explicitly passed
#: ``Path("project")`` is a different object and must count as supplied.
_DEFAULT_OUTPUT_DIR = Path("project")

#: Lower bound and fix text for every whole-number visualization-export
#: parameter. One table, so the raw-cell check in ``from_params`` and the
#: coerced-field check in ``__post_init__`` cannot state different limits.
_EXPORT_INT_BOUNDS: dict[str, tuple[int, str]] = {
    "zstack_fps": (1, "the playback rate in frames per second"),
    "zstack_loops": (0, "the GIF loop count (0 to loop forever)"),
    "track_fps": (1, "the playback rate in frames per second"),
    "track_tail": (0, "how many previous frames of trail to draw (0 for none)"),
    "montage_cols": (1, "a positive whole number of columns"),
    "montage_spacing": (0, "the gap in pixels between panels (0 for no gap)"),
    "series_step": (1, "the number of timepoints to advance between frames"),
    "series_num": (0, "how many frames to export, or 0 to export all"),
}


def _require_at_least(request: BaseRequest, name: str) -> None:
    """Reject an out-of-range integer field, naming the fix.

    Every visualization-export bound is a lower bound, so one helper covers them
    all and keeps the message shape identical across parameters. This catches
    values that arrive already typed; a raw CSV cell is checked by
    ``_int_param`` before ``get_param`` can truncate it.
    """
    minimum, meaning = _EXPORT_INT_BOUNDS[name]
    value = getattr(request, name)
    # Whole-number, not merely "not below the bound": a value passed straight to
    # the constructor never met _int_param's raw-cell check, and a fractional
    # montage_cols would reach the grid arithmetic as a float. bool is an int in
    # Python, but True is not a column count.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{name} is {value!r}, but it must be a whole number {minimum} or greater. "
            f"Set {name} to {meaning} in configs/processing_parameters.csv."
        )
    if value < minimum:
        raise ValueError(
            f"{name} is {value}, but it must be {minimum} or greater. "
            f"Set {name} to {meaning} in configs/processing_parameters.csv."
        )


def _int_param(params: dict[str, str], name: str, default: int) -> int:
    """Read a whole-number export parameter from a ``processing_parameters.csv`` mapping.

    ``get_param`` coerces ints with ``int(float(val))``, which truncates TOWARD
    ZERO — and the truncated value is often a legal setting that means something
    else entirely: "-0.5" becomes 0, which passes ``series_num >= 0`` as "export
    ALL frames" and ``montage_spacing >= 0`` as "no gap", and "1.5" becomes a
    one-column montage. By the time the dataclass sees the field the original
    cell is gone, so the fractional value has to be rejected here, where the raw
    text still exists.

    A cell that is not a number at all keeps ``get_param``'s documented
    fall-back to the default.
    """
    from bfs2.config.params_io import get_param

    minimum, meaning = _EXPORT_INT_BOUNDS[name]
    # Not `params.get(name, "") or ""`: a numeric 0 is falsy and would read as
    # a blank cell. Absent/None is the only "nothing here" case.
    value = params.get(name)
    raw = "" if value is None else str(value).strip()
    if raw:
        try:
            numeric = float(raw)
        except ValueError:
            numeric = None
        if numeric is not None and not (math.isfinite(numeric) and numeric == int(numeric)):
            truncated = f", and it would be truncated to {int(numeric)}" if math.isfinite(numeric) else ""
            raise ValueError(
                f"{name} is {raw!r}, but it must be a whole number {minimum} or greater{truncated}. "
                f"Set {name} to {meaning} in configs/processing_parameters.csv."
            )
    return get_param(params, name, default)


def _optional_positive_float(params: dict[str, str], *names: str) -> float | None:
    """First positive, finite float among the named CSV cells, else None.

    Blank, absent, unparsable, non-finite, and non-positive cells all read as
    "unknown" rather than raising — these feed optional annotations (scale bar,
    timestamp) that are simply skipped when the metadata is missing.
    """
    for name in names:
        value = params.get(name)
        raw = "" if value is None else str(value).strip()
        if not raw:
            continue
        try:
            numeric = float(raw)
        except ValueError:
            continue
        if math.isfinite(numeric) and numeric > 0:
            return numeric
    return None


def as_literal[LiteralT: str](value: str, allowed: tuple[LiteralT, ...], *, field: str) -> LiteralT:
    """Narrow a CSV/CLI string to one of ``allowed``, or raise naming the options.

    The request dataclasses type these fields as ``Literal[...]``, but every
    caller reads them from a CSV cell, a CLI flag or a Streamlit widget -- all
    of which hand back a plain ``str``. Passing that through unchecked was not
    merely a typing gap: nothing validated the value at any layer, and
    SegmentationRequest.__post_init__ derives ``use_3d`` as
    ``nuclei_method == "3d_flows"``, so a typo like ``"3dflows"`` silently
    selected 2-D segmentation while every log line named the 3-D method.
    """
    if value not in allowed:
        raise ValueError(f"{field}={value!r} is not a recognised value. Expected one of: {', '.join(allowed)}.")
    return cast(LiteralT, value)


@dataclass
class BaseRequest:
    """
    Common fields for all API requests.

    Attributes:
        analysis_id: Unique identifier for the analysis session
        run_id: Unique identifier for this specific run
        config_path: Path to configuration file (for reproducibility)
        config_hash: Hash of configuration (auto-computed if config_path provided)
        output_dir: Root directory for outputs (must be absolute, or relative with project_root set)
        project_root: Project root used to anchor relative output_dir (required if output_dir is relative)
        dry_run: If True, validate inputs without processing
    """

    analysis_id: str = field(default_factory=_generate_analysis_id)
    run_id: str = field(default_factory=_generate_run_id)
    config_path: Path | None = None
    config_hash: str | None = None
    # Declared `Path`, not `Path | str`, because that is what these hold once
    # __post_init__ has run -- and every consumer reads them post-construction.
    # The isinstance coercion below stays: the CLI, the CSV loader and the
    # Streamlit pages all build requests from dynamic (unannotated) values, so
    # a str still arrives at runtime and is still accepted. Declaring the union
    # instead cost 38 union-attr errors across the tree, every one of them a
    # consumer being told `.mkdir` / `.glob` / `.suffix` might not exist on a
    # value that is always a Path by then.
    output_dir: Path = field(default_factory=lambda: _DEFAULT_OUTPUT_DIR)
    project_root: Path | None = None
    dry_run: bool = False

    def __post_init__(self):
        """Ensure paths are Path objects and resolve output_dir to absolute."""
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if isinstance(self.config_path, str):
            self.config_path = Path(self.config_path)
        if isinstance(self.project_root, str):
            self.project_root = Path(self.project_root)
        if self.project_root is not None and not self.project_root.is_absolute():
            # A relative project_root would re-introduce the CWD-fallback bug
            # this PR is removing. Require absolute up front.
            raise ValueError(
                f"project_root={self.project_root!r} is relative. "
                f"Pass an absolute project_root before constructing the request."
            )
        if not self.output_dir.is_absolute():
            if self.project_root is None:
                raise ValueError(
                    f"output_dir={self.output_dir!r} is relative and no project_root was provided. "
                    f"Pass an absolute output_dir or set project_root so relative paths can be anchored."
                )
            self.output_dir = (self.project_root / self.output_dir).resolve()


@dataclass
class PreprocessRequest(BaseRequest):
    """
    Request for preprocessing pipeline.

    Preprocessing includes:
    - Denoising (Cellpose 3 restoration)
    - Black reference subtraction
    - Z-attenuation correction
    - Cropping to ROI

    Attributes:
        input_path: Path to input file (ND2, CZI, TIFF)
        channels: List of channel names to process
        scenes: Scene indices to process (None = all)
        timepoints: Timepoint indices to process (None = all)
        denoise: Enable Cellpose 3 denoising
        denoise_model: Denoising model type
        black_reference: Enable black reference subtraction
        black_reference_mode: Mode for black reference (offset or image)
        black_reference_offset: Fixed pixel offset value for black reference
        black_reference_path: Path to black reference file
        z_attenuation: Enable z-attenuation correction
        z_attenuation_method: Method for z-attenuation correction
        crop_enabled: Enable cropping to ROI
        crop_percentage: Percentage of detected ROI to keep
        crop_roi_channel: Channel index for ROI detection
        crop_use_gpu: Use GPU for ROI detection
        save_intermediate: Save intermediate outputs
    """

    # input_path can be a local Path or a URL string (for cloud files)
    input_path: Path | str = field(default_factory=Path)
    channels: list[str] = field(default_factory=list)
    scenes: list[int] | None = None
    timepoints: list[int] | None = None

    # Denoising
    denoise: bool = True
    denoise_model: DenoiseModel = "denoise_cyto3"

    # Black reference
    black_reference: bool = True
    black_reference_mode: Literal["offset", "image"] = "offset"
    black_reference_offset: int = 100
    black_reference_path: Path | None = None

    # Z-attenuation
    z_attenuation: bool = True
    z_attenuation_method: Literal["exponential", "linear", "polynomial", "exp", "ma", "none"] = "exponential"

    # Cropping
    crop_enabled: bool = False
    crop_percentage: int = 100
    crop_roi_channel: int = 0
    crop_use_gpu: bool = True

    # Label-free prediction
    label_free_enabled: bool = False
    label_free_backend: Literal["pytorch", "tensorrt"] = "tensorrt"
    label_free_model_dir: str = "models/labelfree"
    label_free_model_variant: str = ""

    # Output options
    save_raw: bool = False
    save_intermediate: bool = False

    # GPU scheduling (applies to GPU-enabled preprocessing stages)
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int | None = None
    gpu_auto_tune: bool = True
    skip_existing: bool = False

    # Extra parameters from processing_parameters.csv (channel metadata, etc.)
    # This passes channel_count, ch0_name, ch1_name, etc. to z-attenuation
    extra_params: dict[str, Any] | None = None

    def __post_init__(self):
        super().__post_init__()
        # Only convert to Path if it's NOT a URL (URLs stay as strings)
        if isinstance(self.input_path, str) and not is_url_path(self.input_path):
            self.input_path = Path(self.input_path)
        if isinstance(self.black_reference_path, str):
            self.black_reference_path = Path(self.black_reference_path)
        self.denoise_model = as_literal(self.denoise_model, DENOISE_MODELS, field="denoise_model")


@dataclass
class SegmentationRequest(BaseRequest):
    """
    Request for segmentation pipeline.

    Segmentation uses Cellpose for 3D nuclei detection with optional
    merge detection and correction. Supports separate parameters for
    nuclei and cell segmentation.
    """

    input_path: Path = field(default_factory=Path)
    channel: str = ""
    scenes: list[int] | None = None
    timepoints: list[int] | None = None

    # Structure segmentation — runs alongside Cellpose.
    # ``seg_structure_model`` selects the engine: "nellie" (Frangi/organelle),
    # "megaseg" (CytoDL semantic structure segmentation) or "subcellseg"
    # (SubCellSeg semantic structure segmentation, released weights).
    seg_structure_enable: bool = False
    seg_structure_model: Literal["nellie", "megaseg", "subcellseg"] = "nellie"
    # MegaSeg (CytoDL DynUNet) structure segmentation
    megaseg_model_path: str = "models/megaseg"
    megaseg_threshold: float = 0.5
    megaseg_overlap: float = 0.25
    megaseg_sw_batch_size: int = 1
    megaseg_roi_size: str = ""  # optional "Z,Y,X" override; blank -> checkpoint value
    # SubCellSeg structure segmentation (defaults = the paper's inference settings)
    subcellseg_model_path: str = "models/subcellseg"
    subcellseg_threshold: float = 0.5
    subcellseg_overlap: float = 0.3
    subcellseg_sw_batch_size: int = 4
    # Selected real FL channels for structure segmentation (one mask per channel).
    seg_structure_channels: str = ""  # comma list, e.g. "2,3"
    nellie_track: bool = False
    nellie_features: bool = False
    nellie_device: Literal["auto", "cpu", "gpu"] = "auto"
    nellie_low_memory: bool = False
    nellie_max_chunk_voxels: int = int(1e6)
    nellie_filter_remove_edges: bool = False
    nellie_filter_min_radius_um: float = 0.25
    nellie_filter_max_radius_um: float = 1.75
    nellie_filter_alpha_sq: float = 0.5
    nellie_filter_beta_sq: float = 0.5
    nellie_filter_frob_thresh: float | None = None
    nellie_filter_frob_thresh_division: float = 4.0
    nellie_filter_max_threshold_samples: int = int(1e6)
    nellie_label_threshold: float | None = None
    nellie_label_otsu_thresh_intensity: bool = False
    nellie_label_chunk_z: int | None = None
    nellie_label_flush_interval: int = 1
    nellie_label_min_radius_um: float = 0.25
    nellie_label_threshold_sampling_pixels: int = 1_000_000
    nellie_label_histogram_nbins: int = 256
    nellie_network_min_radius_um: float = 0.20
    nellie_network_max_radius_um: float = 1.0

    # Segmentation targets
    run_nuclei: bool = True
    run_cyto: bool = False
    model_nuc: str = "cpsam"
    model_cyto: str = "cpsam"
    custom_nuc_model: str = ""
    custom_cyto_model: str = ""

    # Nuclei Cellpose parameters
    nuclei_method: Literal["2d_stitched", "3d_flows"] = "2d_stitched"
    nuclei_flow_threshold: float = 0.0
    nuclei_cellprob_threshold: float = 0.0
    nuclei_flow3d_smooth_z: float = 3.0  # Z-axis flow smoothing (fixes ring artifacts)
    nuclei_flow3d_smooth_xy: float = 0.0  # XY-axis flow smoothing
    nuclei_min_size: int = 1000
    nuclei_stitch_threshold: float = 0.5
    nuclei_normalize: bool = True  # Let Cellpose normalize; False if already preprocessed
    nuclei_niter: int = 0  # Flow dynamics iterations (0 = auto)

    # Cell Cellpose parameters
    cell_method: Literal["2d_stitched", "3d_flows"] = "2d_stitched"
    cell_flow_threshold: float = 0.0
    cell_cellprob_threshold: float = 0.0
    cell_flow3d_smooth_z: float = 3.0  # Z-axis flow smoothing (fixes ring artifacts)
    cell_flow3d_smooth_xy: float = 0.0  # XY-axis flow smoothing
    cell_min_size: int = 2000
    cell_stitch_threshold: float = 0.5
    cell_normalize: bool = True  # Let Cellpose normalize; False if already preprocessed
    cell_niter: int = 0  # Flow dynamics iterations (0 = auto)

    # Shared Cellpose parameters
    diameter: float | None = None
    anisotropy: float = 3.077

    # Legacy parameters (for backwards compatibility)
    model_type: str = "cpsam"
    flow_threshold: float = 0.0
    cellprob_threshold: float = 0.0
    stitch_threshold: float = 0.5
    min_size: int = 1000
    flow3d_smooth: float = 2.0
    seg_method: Literal["2d_stitched", "3d_flows", "both"] = "2d_stitched"
    # Alias for nuclei_method; always a bool after __post_init__. None derives it from
    # nuclei_method. True selects "3d_flows" even over nuclei_method="2d_stitched",
    # because a dataclass cannot tell an explicit "2d_stitched" from the default.
    # False with nuclei_method="3d_flows" is a conflict and raises.
    use_3d: bool | None = None
    # The use_3d that __post_init__ resolved. dataclasses.replace() copies use_3d with every
    # other field, so a copy that still equals this was not passed by the caller and is
    # re-derived from nuclei_method. An init field because replace() copies only those.
    _use_3d_resolved: bool | None = field(default=None, kw_only=True, repr=False, compare=False)

    # Processing options
    use_gpu: bool = True
    batch_size: int = 32
    downsample: int = 2
    num_workers: int = 4
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int | None = None
    gpu_auto_tune: bool = True

    # ROI Detection
    roi_enable: bool = True
    roi_mode: Literal["auto", "manual", "none"] = "auto"
    roi_path: Path | None = None
    roi_tile_size: int = 512
    roi_threshold: float = 0.1
    roi_min_area: int = 10000
    roi_expansion: int = 20
    edge_crop: int = 50
    multi_roi: bool = False
    max_rois: int = 5
    roi_threshold_method: str = "robust"
    roi_padding: str = "5,8,8"

    # Object filtering
    obj_filtering: bool = True
    min_z_slices: int = 4
    max_z_slices: int = 100
    min_object_volume: int = 5000
    max_object_volume: int = 1000000
    min_2d_area: int = 100
    remove_edge: bool = True
    remove_bright: bool = False
    bright_threshold: float = 99.0
    remove_dim: bool = False
    dim_threshold: float = 5.0

    # Merge detection
    do_merge_detection: bool = True
    merge_threshold: float = 0.5
    merged_volume_threshold: float = 2.0
    merged_z_peak_threshold: int = 2
    merged_score_threshold: float = 0.4
    merged_smoothing_sigma: float = 1.0
    merged_peak_height_ratio: float = 0.15
    merged_peak_prominence_ratio: float = 0.1
    merged_peak_distance: int = 4
    merged_padding: str = "1,1,1"
    merged_min_overlap_ratio: float = 0.5
    save_merged_analysis: bool = True
    save_merged_crops: bool = True
    reseg_batch_size: int = 16

    # Nuclei preprocessing
    nuclei_percentile_low: float = 1.0
    nuclei_percentile_high: float = 90.0
    nuclei_norm3d: bool = True
    nuclei_invert: bool = False
    nuclei_noise_floor_enable: bool = False

    # Cell preprocessing
    cell_percentile_low: float = 1.0
    cell_percentile_high: float = 90.0
    cell_norm3d: bool = True
    cell_invert: bool = False
    cell_noise_floor_enable: bool = False

    # Performance
    tile_processing: bool = False
    tile_size: int = 1024
    tile_overlap: float = 0.1
    clear_cache: bool = True
    mixed_precision: bool = False
    use_bfloat16: bool = False  # Cellpose bf16 weights; False (fp32) faster on Blackwell GPUs
    # Default ON: measured 3.2x (full-res) to 44x (with ROI+downsample) faster
    # than PyTorch with identical masks, and 31% less peak VRAM
    # (docs/performance-benchmark.md). Degrades to PyTorch if tensorrt is
    # absent or an engine build fails, so enabling it by default is safe.
    use_tensorrt: bool = True  # TensorRT optimization for Cellpose inference
    # Dino models only: build the exact engine (fp32 graph, fp16 attention), whose masks match
    # PyTorch fp32 on dim raw stacks, instead of the fast fp16 one (seg_tensorrt_exact).
    tensorrt_exact: bool = False
    generate_performance_report: bool = False  # Save timing CSV after segmentation
    # Opt-in bounded-memory segmentation (seg_memfix tokens, see bfs2/segmentation/memfix.py);
    # empty = off. The band settings only matter with the "band" token, the ooc ones with "ooc".
    memfix: str = ""
    band_ram_gb: float | None = None
    band_dir: str = ""
    ooc_ram_gb: float | None = None
    ooc_dir: str = ""
    # Cellpose tile placement for the 3-D flows evaluation (seg_tile_grid; see TILE_GRIDS)
    tile_grid: TileGrid = "anchored"
    # seg_tile_grid_halo: anchored only, the ROI grown by the dynamics halo over real context
    tile_grid_halo: bool = False

    # Input overrides (bypass auto-selection)
    nuclei_input_override: Path | None = None
    cyto_input_override: Path | None = None
    structure_input_override: Path | None = None

    # Mask harmonization
    relabel_mode: Literal["cell_by_nuclei", "nuclei_by_cell", "nuclei_by_cell_expand", "none"] = "cell_by_nuclei"
    boundary_mode: BoundaryMode = "none"
    keep_unmatched: bool = False  # Keep cells without nuclei overlap (assign new IDs)
    ensure_sequential: bool = True  # Relabel to sequential IDs for CellProfiler

    # Fragment fixing (corrects Cellpose flow artifacts)
    fix_fragments_before: bool = False  # Fix disconnected fragments before harmonization
    fix_fragments_after: bool = False  # Fix disconnected fragments after harmonization
    fragment_max_pct: float = 0.1  # Max fragment size as fraction of label volume (10%)

    # Load from saved crops (skip Cellpose for harmonization iteration)
    load_from_seg_crops: bool = False  # Load masks from PreprocessCrops instead of running Cellpose

    # Debug/Output
    debug_mode: bool = False
    save_individual_slices: bool = False
    verbose_logging: bool = True
    save_preprocess_crops: bool = False  # Save preprocessed image crops for debugging
    save_preprocess_seg_crops: bool = False  # Save segmentation masks at preprocessed resolution
    save_roi_visualization: bool = False  # Save ROI visualization images
    save_roi_binary_mask: bool = False  # Save ROI binary masks
    skip_existing: bool = False

    # Extra parameters from processing_parameters.csv (voxel sizes, channel metadata, etc.)
    extra_params: dict[str, Any] | None = None

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.input_path, str):
            self.input_path = Path(self.input_path)
        if isinstance(self.roi_path, str):
            self.roi_path = Path(self.roi_path)
        if isinstance(self.nuclei_input_override, str):
            self.nuclei_input_override = Path(self.nuclei_input_override)
        if isinstance(self.cyto_input_override, str):
            self.cyto_input_override = Path(self.cyto_input_override)
        if isinstance(self.structure_input_override, str):
            self.structure_input_override = Path(self.structure_input_override)
        if self.use_3d is not None and self.use_3d == self._use_3d_resolved:
            self.use_3d = None
        if self.use_3d is None:
            self.use_3d = self.nuclei_method == "3d_flows"
        elif self.use_3d and self.nuclei_method == "2d_stitched":
            self.nuclei_method = "3d_flows"
        elif not self.use_3d and self.nuclei_method == "3d_flows":
            raise ValueError(
                "SegmentationRequest got use_3d=False and nuclei_method='3d_flows', which disagree. "
                "Pass only nuclei_method ('2d_stitched' or '3d_flows'); use_3d is a legacy alias for it."
            )
        self._use_3d_resolved = self.use_3d
        # Sync legacy seg_method with nuclei_method
        self.seg_method = self.nuclei_method
        from bfs2.segmentation import memfix

        memfix.parse(self.memfix)  # an unknown token raises here, not after a long run
        self.band_ram_gb = memfix.parse_ram_gb(self.band_ram_gb)
        self.ooc_ram_gb = memfix.parse_ram_gb(self.ooc_ram_gb, "seg_ooc_ram_gb")
        self.tile_grid = as_literal(self.tile_grid, TILE_GRIDS, field="seg_tile_grid")
        if self.tile_grid_halo and self.tile_grid != "anchored":
            raise ValueError(
                "seg_tile_grid_halo=true needs seg_tile_grid=anchored (the halo grows the anchored output region); "
                "set tile_grid='anchored' or tile_grid_halo=False."
            )


@dataclass
class TrainingRequest(BaseRequest):
    """
    Request for fine-tuning a custom Cellpose model from 3D masks.

    Cellpose models are 2D; "3D training" slices 3D image+mask volumes into 2D
    crops (YX, YZ, XZ planes) and trains on those. The resulting model is used at
    inference with ``do_3D=True`` (or 2D stitching). Source (image, mask) pairs can
    be pooled across multiple project/dataset directories. For the ``cell``
    compartment, nuclei and cell channels are composited into a 2-channel input.
    """

    # Source data — one or more directories holding the IMAGE stacks.
    dataset_dirs: list[Path] = field(default_factory=list)
    # Optional separate directory tree holding the ground-truth masks (BFS layout:
    # images under preprocessed/<variant>/<scene>/, masks under
    # segmented/<variant>_3d_flows/<scene>/). When set, masks are discovered here and
    # each image is found in a dataset_dir at the same relative subpath + stem — so the
    # same GT masks pair against raw vs preprocessed images by only changing dataset_dirs.
    # None = images and masks are co-located in dataset_dirs.
    masks_dir: Path | None = None
    # Optional intrinsic-CNR reference image tree (e.g. the RAW acquisition). When set, the
    # volumetric eval also records, per object, the CNR measured on the matching reference
    # image (column ``intrinsic_cnr``) in addition to the CNR of the evaluated image (``cnr``).
    # This makes accuracy-vs-CNR comparable across conditions (raw vs preprocessed) because the
    # same nucleus then has the same CNR in every condition. None = intrinsic_cnr equals cnr.
    reference_image_dir: Path | None = None
    compartment: Literal["nuclei", "cell"] = "nuclei"
    recursive: bool = True  # search dataset_dirs recursively for pairs
    # Restrict discovery to one channel's files (matched by the ``_C<n>_`` filename
    # token) so a multi-channel export isn't pooled into one compartment. ``None`` =
    # auto-detect from each dataset dir's project (nuclei_channel_index /
    # cyto_channel_index); no project ⇒ no filter (original behavior).
    channel: int | None = None

    # Pairing conventions (stem + suffix). A mask ``<stem><mask_suffix>`` pairs with
    # an image ``<stem><image_suffix>`` (nuclei compartment) or with both
    # ``<stem><nuclei_suffix>`` and ``<stem><cell_suffix>`` (cell compartment).
    mask_suffix: str = "_masks.tif"
    image_suffix: str = ".tif"
    nuclei_suffix: str = "_nuclei.tif"
    cell_suffix: str = "_cell.tif"

    # Base model to fine-tune from (any cellpose 4.2 built-in or a custom path).
    base_model: str = "cpsam"
    model_name: str = "bfs_custom_model"

    # 3D -> 2D slicing
    anisotropy: float = 1.0
    planes: tuple[str, ...] = ("YX", "YZ", "XZ")
    crop_size: int = 0  # 0 = use full plane (no random cropping)
    # Per-slice filtering to keep only informative slices (cuts training time).
    # A slice is kept only if min <= object_count <= max, then up to
    # ``nimg_per_volume`` survivors are randomly retained per source volume/FOV.
    min_objects_per_slice: int = 2  # drop slices with fewer labels than this
    max_objects_per_slice: int = 0  # drop slices with more labels (0 = no upper bound)
    nimg_per_volume: int = 0  # max slices kept per source volume/FOV (0 = keep all)
    # Class-based filtering using BFS classification results
    # (project/classification/predictions.csv, joined by object_id + timepoint).
    # Rules are "class OP threshold" strings (e.g. "apoptosis>3").
    skip_class_rules: list[str] = field(default_factory=list)  # drop slices matching any
    boost_class_rules: list[str] = field(default_factory=list)  # sample matching slices first
    classification_csv: str = ""  # explicit predictions CSV (else auto-discovered)
    class_min_confidence: float = 0.0  # ignore predictions below this confidence
    # Volumetric-eval only: drop GT objects of these phenotype classes (e.g. ["apoptotic"])
    # from the per-object accuracy / IoU / CNR metrics, using classification_csv. Object-level
    # (vs the slice-level skip_class_rules used during training staging). Empty = keep all.
    eval_skip_classes: list[str] = field(default_factory=list)
    # Drop accuracy/IoU-vs-covariate bins with fewer than this many objects (suppresses a
    # noisy sparse tail, e.g. the few brightest nuclei). 0 = keep all bins.
    eval_min_bin_n: int = 0
    #: Drop predicted objects below this many voxels before scoring. Ground truth
    #: comes from the segmentation stage, which applies ``seg_cell_min_size``;
    #: scoring unfiltered predictions against filtered GT counts every speck as a
    #: false positive. 0 disables.
    eval_min_pred_size: int = 0
    #: Fixed CNR bin width for the accuracy-vs-CNR figures; 0 = 10 bins over the
    #: full range, which is too coarse where the curve actually bends.
    eval_cnr_bin_width: float = 0.0
    #: Whether saved eval masks may be reused instead of re-running inference.
    #: Only the caller knows the recorded input fingerprint matched; a mask being
    #: present on disk is not evidence of provenance, since these directories are
    #: deliberately never cleared on a mismatch.
    eval_reuse_saved_masks: bool = False
    # Global slice sampling across all FOVs (cuts training time; single source of truth
    # recorded to training_set.csv). total_slices<=0 keeps all slices that pass filters.
    total_slices: int = 0  # global training-slice budget across all volumes
    frac_xy: float = 0.0  # target fraction of selected slices from the YX plane
    frac_yz: float = 0.0  # target fraction from the YZ plane
    frac_xz: float = 0.0  # target fraction from the XZ plane
    # "class OP n:fraction" targets, e.g. "metaphase>=1:0.3" (>=30% contain metaphase).
    class_fraction_rules: list[str] = field(default_factory=list)
    test_split: float = 0.1  # fraction of source volumes held out for evaluation

    # Training hyperparameters (cellpose train.train_seg defaults)
    n_epochs: int = 100
    # Periodic checkpointing. Cellpose only returns the FINAL model, so without
    # this there is no way to select the epoch with the best test loss -- the run
    # can only be taken as-is, overfit or not. 0 means "final only".
    save_every: int = 0
    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    # Patches-per-forward during training. cpsam tiles are fixed at 256x256, but this
    # batch dimension is tunable and is the main lever for GPU utilization (batch_size=1
    # leaves a 48 GB GPU mostly idle). Lower it on small-VRAM machines if OOM.
    batch_size: int = 8

    # Evaluation
    # AP is computed at every threshold in one pass, so a fine sweep is ~free and gives
    # the Cellpose-paper-style AP-vs-IoU curve (0.5..0.95 step 0.05). Override via CLI.
    eval_iou_thresholds: tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    # "slice" = 2D AP on held-out slices (fast); "volume" = 3D AP via do_3D on
    # held-out whole volumes (real-world); "both" = report each.
    eval_mode: Literal["slice", "volume", "both"] = "slice"
    # Save the predicted 3D instance masks from volumetric eval, named with mask_suffix
    # (BFS pattern) so BFS's napari viewer pairs them with the source images, under
    # <out>/eval_masks/. The intensity image is NOT re-saved (only read for CNR).
    # Requires eval_mode "volume" or "both".
    save_eval_masks: bool = False
    # Also write per-object IoU-encoded masks under <out>/iou_masks/ (each GT nucleus'
    # voxels hold its detection IoU) so per-object accuracy can be inspected in napari.
    save_iou_masks: bool = False
    # Also write per-object CNR-encoded masks under <out>/cnr_masks/ (each GT nucleus'
    # voxels hold its CNR) to evaluate accuracy vs contrast per object in napari.
    save_cnr_masks: bool = False
    # Physical z voxel size (um/slice) so accuracy-vs-depth is plotted in microns, letting
    # volumes acquired at different z sampling be compared on one axis. 0 = auto-detect
    # from the project's processing_parameters.csv (voxel_z_um); falls back to slices.
    # Named to match the canonical voxel_z_um key used across config/voxel_sampling.
    voxel_z_um: float = 0.0
    # Tiles-per-forward for model.eval during evaluation (cpsam tiles are 256x256).
    eval_batch_size: int = 256
    # Run slice-eval mask dynamics at the rescaled (smaller) resolution. False is much
    # faster (the dominant slice-eval cost); True restores exact boundary accuracy.
    eval_resample: bool = False
    # Cap held-out slices used for the 2D slice AP (0 = all). 4178 slices ~= 13 min;
    # subsampling deterministically (by seed) keeps eval tractable.
    eval_max_slices: int = 2000
    # Cap held-out volumes run through 3D (do_3D) eval in volume/both mode (0 = all).
    # do_3D per stack is slow, so a small N keeps volume eval feasible for many stacks.
    eval_max_volumes: int = 2

    # Compute
    use_gpu: bool = True
    # GPU used for the TRAINING step (canonical gpu_device, shared with other requests).
    gpu_device: int = 0
    # GPUs to fan out the EVAL step across (subprocess per device); empty = [gpu_device].
    # Named eval_gpu_devices (vs gpu_device) so it is clear which step each targets.
    eval_gpu_devices: list[int] = field(default_factory=list)
    seed: int = 0
    # Per-source-volume staging concurrency (load + slice). 0 = auto (min(4, cpu)).
    num_workers: int = 0
    # Reuse already-staged train/test slices in output_dir instead of re-slicing.
    reuse_staged: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.channel is not None and self.channel < 0:
            raise ValueError(f"channel must be >= 0 or None, got {self.channel!r}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        # A negative bin width makes the CNR binning nonsensical rather than
        # disabled, and a negative size filter silently keeps everything; both
        # read as "off" at a glance, so reject them instead.
        for name in (
            "eval_batch_size",
            "eval_max_slices",
            "eval_max_volumes",
            "eval_min_pred_size",
            "eval_cnr_bin_width",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        # Coerce eval_gpu_devices entries to non-negative ints, dropping invalid/duplicate ids.
        coerced: list[int] = []
        seen: set[int] = set()
        for d in self.eval_gpu_devices or []:
            try:
                idev = int(d)
            except (TypeError, ValueError):
                continue
            if idev >= 0 and idev not in seen:
                seen.add(idev)
                coerced.append(idev)
        self.eval_gpu_devices = coerced
        if self.masks_dir is not None and not isinstance(self.masks_dir, Path):
            self.masks_dir = Path(self.masks_dir)
        if self.reference_image_dir is not None and not isinstance(self.reference_image_dir, Path):
            self.reference_image_dir = Path(self.reference_image_dir)
        validated: list[Path] = []
        for d in self.dataset_dirs:
            if not isinstance(d, (str, Path)):
                raise ValueError(f"dataset_dirs entry {d!r} is not a valid path (expected str or Path).")
            validated.append(Path(d))
        self.dataset_dirs = validated


@dataclass
class LabelFreeTrainingRequest(BaseRequest):
    """
    Request for fine-tuning a label-free (brightfield -> fluorescence) model.

    Label-free models are 3D image-to-image regressors: a MONAI ``DynUNet`` backbone
    that maps a transmitted-light volume to a predicted fluorescence volume. Training
    runs natively in 3D on random ``roi_size`` patches.

    Two ways to supply training data:

    - **Project mode** (recommended): set ``project_dirs`` (and/or ``training_csv``,
      a CSV of project paths). The brightfield input and the ``compartment``
      fluorescence target are autodiscovered from each project's
      ``processing_parameters.csv`` channel indices. ``fl_source`` selects the raw or
      preprocessed version of the target channel.
    - **Suffix mode**: set ``dataset_dirs`` and pair files by ``input_suffix`` /
      ``target_suffix``.

    Initialization: ``base_ckpt`` fine-tunes from a released checkpoint (architecture
    + weights read from the ckpt — no config.yaml needed). ``from_scratch=True``
    random-initializes the default label-free DynUNet instead.
    """

    # --- Project mode: autodiscover channels from each project's parameter CSV. ---
    project_dirs: list[Path] = field(default_factory=list)
    training_csv: Path | None = None  # CSV listing project folder paths (one per row)
    compartment: Literal["nuclei", "cell"] = "nuclei"  # which fluorescence channel is the target
    # Which version of the target fluorescence channel to learn against:
    # "raw" | "preprocessed" (deepest-correction folder) | an explicit folder name.
    # Train one model per source and compare to test whether z-attenuation is data-driven.
    fl_source: str = "preprocessed"
    # Bead channel-alignment provenance gate for the fluorescence TARGET folder.
    # "auto" trains on whatever the fl_source folder resolves to (logging its alignment state);
    # "aligned"/"unaligned" assert the target IS / IS NOT bead-aligned (dir-level provenance
    # marker) before training, so aligned-vs-unaligned A/B runs can't silently mix.
    use_aligned: Literal["auto", "aligned", "unaligned"] = "auto"
    # If set, resolve ALL gold masks from THIS fl_source instead of the training target: the
    # training boundary/footprint masks AND the seg-eval gold + intensity reference. Lets a
    # raw-target model be trained and scored against the SAME fully-denoised segmentation as the
    # preprocessed model, so raw-vs-preprocessed isolates the target (empty = use fl_source).
    gold_fl_source: str = ""
    # Fail up front if a gold-dependent loss (boundary loss or mask-gate footprint) can't resolve a
    # gold mask for every training stack, instead of silently falling back to uniform/intensity per
    # stack. Use for controlled sweeps where mixed gating would skew the comparison.
    require_gold_masks: bool = False

    # --- Suffix mode: directories of paired input/target TIFF volumes. ---
    dataset_dirs: list[Path] = field(default_factory=list)
    recursive: bool = True
    input_suffix: str = "_input.tif"  # transmitted-light / brightfield volume
    target_suffix: str = "_target.tif"  # ground-truth fluorescence volume

    # Initialization: fine-tune from base_ckpt, or random-init when from_scratch.
    base_model: str = "acm_v2"  # cosmetic label (default derived from base_ckpt in the CLI)
    base_ckpt: Path | None = None
    from_scratch: bool = False
    model_name: str = "bfs_labelfree_custom"

    # 3D patch sampling / sliding-window inference. roi_size=() uses the registry
    # default for ``base_model``; an explicit value must be divisible by the DynUNet
    # downsampling factor (validated against the registry at train time).
    roi_size: tuple[int, ...] = ()
    overlap: float = 0.25
    sw_batch_size: int = 4
    # Brightfield frames on each side of t the model takes as extra input channels (t-k..t+k of
    # the same scene, edge frame repeated). Every stem needs its neighbouring timepoints in its
    # brightfield folder; a single-frame --init checkpoint is inflated (neighbour weights zero).
    # Prediction must run with the same lf_temporal_context. 0 = the frame alone.
    temporal_context: int = 0

    # Training hyperparameters.
    n_epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 8  # tile batch; 8 keeps torch.compile warm (drop_partial -> uniform shape)
    patches_per_volume: int = 4  # random patches drawn per source volume each epoch
    # L1/MAE matches cyto-dl convention; l1grad_boundary = rim-weighted (L1 + gradient) for edges.
    loss: Literal["l1", "mse", "l1_msssim", "l1_grad", "l1_boundary", "l1grad_boundary"] = "l1"
    msssim_weight: float = 0.1  # weight on the (1 - SSIM) term when loss="l1_msssim"
    msssim_warmup_epochs: float = 0.0  # ramp SSIM weight 0->target over N epochs (0 = constant)
    grad_weight: float = 0.5  # weight on the gradient-difference term when loss="l1_grad"/"l1grad_boundary"
    grad_z_weight: float = 0.5  # relative weight of the z-axis gradient term when loss uses gradients
    grad_clip_norm: float = 0.0  # clip global grad-norm before optimizer.step (0 = off)
    boundary_weight_alpha: float = 3.0  # boundary losses: rim up-weight strength (weight = 1 + alpha*blur)
    # Fraction of each epoch's crops CENTRED on a mitotic object instead of drawn from the tile
    # grid. Oversampling reorders tiles but cannot change what is inside one: a mitotic nucleus
    # is ~1.9% of a 64x160x160 tile either way, so every gradient step stays
    # interphase-dominated. Centring is what changes the composition of the step. 0.0 = off.
    mitotic_centered_fraction: float = 0.0
    mitotic_center_jitter: int = 8  # voxels of uniform jitter, so repeat visits differ
    mitotic_center_pad: bool = True  # let a centred crop overhang the volume; edges replicate
    # Fraction of each epoch's crops centred on objects within half an ROI of the coverslip,
    # regardless of phenotype. Independent of mitotic centring; both draw from the same gold masks.
    shallow_centered_fraction: float = 0.0
    # Per-VOXEL up-weight for mitotic-phase objects in the boundary losses. Tile oversampling
    # cannot reach this: mitotic nuclei are ~4% of objects but only ~2.4% of foreground voxels
    # (condensed chromatin is smaller), so drawing their tiles more often leaves the gradient
    # share unchanged. 1.0 = identity, which is why it defaults off.
    mitotic_weight: float = 1.0
    # Feature-space (perceptual) loss weight on the frozen pretrained encoder. 0.0 = off.
    # Exists because L1's conditional median renders condensed chromatin as a smooth blob and
    # no weighting lever can change what the objective rewards; feature distance can.
    perceptual_weight: float = 0.0
    # "mitotic": apply the perceptual term only to tiles CONTAINING mitotic voxels. The ungated
    # term failed because it is averaged over every tile, so the interphase-dominated gradient
    # dilutes it exactly as pixel weighting was diluted; gating removes the cross-tile share.
    perceptual_gate: str = "none"  # none | mitotic
    # High-pass L1 (labelfree_texture_loss.highpass_l1): charges for chromosome-scale detail the
    # base loss cannot see, because nearly all of a nucleus's L1 mass sits below the cutoff. 0 = off.
    hf_weight: float = 0.0
    hf_sigma: float = 2.0  # lateral cutoff in voxels; z uses half of it (anisotropic step)
    # Conditional 3D PatchGAN hinge term (labelfree_texture_loss.PatchDiscriminator3D). 0 = off.
    # Escapes the conditional-median blur that no per-voxel weighting can: a smooth blob is
    # separable from any real condensed nucleus, so the average stops being the cheapest answer.
    adv_weight: float = 0.0
    adv_lr: float = 1e-4  # critic Adam LR (betas 0, 0.9)
    adv_gate: str = "none"  # none | mitotic: critic + generator term only on tiles with mitotic voxels
    boundary_weight_sigma: float = 2.0  # boundary losses: Gaussian sigma (voxels) of the boundary falloff
    # Optional additive soft-Tversky footprint term (dice_weight>0) wrapped around ANY base loss:
    # pulls training toward the downstream segmentation objective. alpha<beta tightens rims.
    dice_weight: float = 0.0  # weight on the (1 - Tversky) footprint term; 0 = off
    # Default alpha<beta (0.3/0.7): the footprint punishes missed foreground (false-negatives)
    # harder than over-prediction, pulling the predicted nucleus out to the true gold-mask edge so
    # boundaries align -- a plain soft-Dice (alpha==beta==0.5) region term instead reverts toward a
    # smooth, L1-like fill. dice_weight defaults to 0, so this only bites once the footprint is on.
    tversky_alpha: float = 0.3  # false-positive weight
    tversky_beta: float = 0.7  # false-negative weight; > alpha punishes missed rim / tightens edges
    dice_foreground_pctl: float = 70.0  # target percentile that defines the soft foreground gate
    # Footprint target gate: "intensity" thresholds the target; "mask" uses the gold instance
    # masks (the annotated footprint). "mask" needs gold masks and degrades to intensity per
    # stack when a mask is missing. Kept a knob so intensity vs mask can be A/B'd on held-out AP.
    tversky_gate: Literal["intensity", "mask"] = "intensity"
    test_split: float = 0.2  # fraction of source volumes held out for evaluation
    # Explicit held-out set: substrings matched against each pair's stem. When non-empty this
    # PINS the test set (those pairs are test, all others train), overriding the random test_split
    # fraction. Required for a valid learning curve -- the held-out set must stay identical as the
    # training set grows, which a fractional split cannot guarantee. Empty = fractional split.
    holdout_stems: list[str] = field(default_factory=list)
    # Restrict the discovered pool to pairs whose stem contains one of these substrings (applied
    # before the split). Empty = keep all. Pairs with holdout_stems among `include_stems` become
    # the fixed test set; the rest of `include_stems` trains. Used by the data-scaling harness so
    # excluded stacks are in neither train nor eval (the learning-curve fixed-test invariant).
    include_stems: list[str] = field(default_factory=list)

    # --- Low-CNR crop rejection gate (drop crops whose high-z slices attenuate below CNR). ---
    # When True, before the train/test split each crop's per-z-slice CNR (masked foreground vs a
    # fixed background-noise floor, mirroring volumetric_eval.compute_object_cnr) is measured and a
    # crop is dropped when too small a fraction of its mask-bearing slices clear cnr_gate_min -- so
    # the model does not learn the fluorescence z-attenuation of faded top slices. A per-crop
    # crop_cnr_gate.csv is always written; set cnr_gate_min_good_fraction=0 for a report-only dry run.
    cnr_gate: bool = True
    cnr_gate_min: float = 5.0  # per-slice CNR a mask-bearing slice must clear to count as "good"
    cnr_gate_min_good_fraction: float = 0.3  # min fraction of mask-bearing slices >= cnr_gate_min to keep a crop
    # Fluorescence source the gate MEASURES on: "raw" (intrinsic, condition-invariant -- recommended,
    # so attenuation correction cannot hide faded slices), "" = the training fl_source, or a folder
    # name. The gold mask is still resolved from the corrected source (gold_fl_source or fl_source).
    cnr_gate_fl_source: str = "raw"
    # Also gate on the OTHER compartment's mask + fluorescence (the cell mask fades first); reject a
    # crop when EITHER resolvable compartment's high-z tail fails. A compartment whose channel/mask
    # cannot be resolved is skipped (the crop is kept, recorded as evaluated=0 in crop_cnr_gate.csv).
    cnr_gate_require_both: bool = False

    # --- Per-TILE local-CNR gate (independent of the stack gate above; both may be on). ---
    # The stack gate keeps or drops a whole volume against a WHOLE-VOLUME background. That
    # discards good data -- the bottom tens of microns of a thick CAAX stack can be excellent
    # while its top is unusable -- and the global background is depth-biased: background SD
    # falls from ~17 near the coverslip to ~5 at 95 um, so global CNR varies ~5x across depth
    # where the local measure varies by a quarter. This gate scores each training TILE against
    # the background of its OWN z-planes (the local_object_cnr / local_cnr definition) and drops
    # only the tiles whose z-range is attenuated. A tile straddling the transition needs no
    # special rule: its signal falls while its local background SD is set by the brighter
    # planes, so it lands between the two regimes.
    # The two normalisations are on DIFFERENT scales, so tile_cnr_min is NOT comparable to
    # cnr_gate_min and needs its own threshold. tile_cnr_min <= 0 rejects nothing and still
    # writes tile_cnr_gate.csv -- the report-only pass for finding that threshold.
    tile_cnr_gate: bool = False
    tile_cnr_min: float = 0.0  # local-CNR floor a tile must clear; <= 0 = report-only
    # Fluorescence the tile gate MEASURES on (the gold mask still comes from the corrected
    # source). "raw" matches the stack gate: intrinsic, so an upstream correction cannot hide
    # a faded tile. "" = the training fl_source, or a folder name.
    tile_cnr_fl_source: str = "raw"

    # --- Deep supervision (DynUNet backbones): multi-scale training heads for sharper edges. ---
    deep_supervision: bool = False  # add DynUNet deep-supervision heads during training only
    deep_supr_num: int = 2  # number of extra heads (clamped to len(strides)-2 at train time)

    # --- Efficiency: free throughput wins (no effect on the trained model). ---
    torch_compile: bool = True  # torch.compile the training forward (CUDA, single-device)
    channels_last: bool = True  # channels_last_3d memory format for faster cuDNN 3D convs
    cache_normalized_stacks: bool = True  # cache z-scored stacks as fp16 to skip re-decode+zscore
    # Evaluate the held-out loss every N epochs instead of every epoch (1 = every epoch). The
    # per-epoch eval tiles + forwards the held-out volumes, a sizable between-epoch gap on large
    # volumes; every-5 keeps the loss curve readable while reclaiming most of that time. The final
    # epoch is always evaluated. Only affects the monitoring loss curve, not the trained model.
    eval_every_n_epochs: int = 5

    # --- High-performance tiled training (GPU-resident full-coverage z-stack tiling). ---
    # "tile" tiles each stack to full coverage and trains on batches of its tiles;
    # "random" preserves the legacy per-epoch random-crop resample for A/B comparison.
    patch_sampling: Literal["tile", "random"] = "tile"
    tile_overlap: float = 0.5  # tile-start overlap fraction; 0 <= x < 1
    gpu_resident_stacks: bool = True  # keep the whole stack on GPU, slice tiles there
    prefetch: bool = True  # background-load the next stack while training the current

    # --- On-GPU augmentation (spatial augs to input+target; intensity augs to input only). ---
    augment: bool = True
    aug_gamma: tuple[float, float] | None = (0.9, 1.5)  # gamma range; None disables
    aug_flip: bool = True
    aug_rot90: bool = True
    aug_noise_std: float = 0.0
    # Simulated dim transmitted light (labelfree_noise_aug, a camera model on the raw counts): each training tile is
    # dimmed with probability noise_aug_prob by an f log-uniform in noise_aug_f_range. Needs the camera's measured
    # (offset, gain, read noise) in noise_aug_camera, and the native-grid recorded stack of every training input in
    # noise_aug_native_dirs (same file name). Off by default.
    noise_aug: bool = False
    noise_aug_prob: float = 0.5
    noise_aug_f_range: tuple[float, float] = (0.025, 1.0)
    noise_aug_camera: tuple[float, float, float] | None = None
    noise_aug_native_dirs: list[Path] = field(default_factory=list)
    # Project dirs holding copies of the held-out frames (e.g. their transmitted light dimmed). The mean of the
    # held-out loss and each copy's then stands in for the held-out loss: checkpoint selection, early stopping and
    # the loss curve all read it. Empty = the held-out loss alone.
    holdout_copy_dirs: list[Path] = field(default_factory=list)
    # EMA of the weights (labelfree_ema): 0 = off; d in (0, 1) keeps ema <- d*ema + (1-d)*weights after every optimizer
    # step. The held-out loss is then measured on the EMA weights, and the checkpoint selection, the epoch snapshots
    # and the saved checkpoint use them.
    ema_decay: float = 0.0

    # --- LR schedule. ---
    lr_schedule: Literal["cosine", "plateau", "constant", "exponential"] = "cosine"
    warmup_frac: float = 0.04  # fraction of total steps used for cosine warmup; 0 <= x < 1
    lr_peak: float = 2e-4  # cosine/exponential peak LR; constant uses learning_rate
    min_lr_ratio: float = 0.005  # cosine floor = lr_peak * min_lr_ratio
    exponential_gamma: float = 0.995  # cyto-dl style per-epoch decay (schedule="exponential")
    grad_accum_steps: int = 1

    # Compute
    use_gpu: bool = True
    gpu_device: int = 0
    # >1 entry trains with nn.DataParallel across these cards (batch split per card);
    # None/single uses gpu_device. __post_init__ pins gpu_device to gpu_devices[0].
    gpu_devices: list[int] | None = None
    use_amp: bool = True
    seed: int = 0

    # --- Held-out segmentation eval (project mode only) ---------------------------------
    # After training, synthesize the channel from brightfield, segment with the project's
    # Cellpose model, and benchmark vs ground-truth masks (accuracy vs IoU/depth/CNR).
    seg_eval: bool = True
    seg_eval_save_predictions: bool = True  # write rescaled uint16 predicted stacks
    seg_eval_save_float32: bool = False  # also write raw float32 predictions (for histogram/clip tuning)
    # Cell eval only: segment a (real-nuclei + predicted-cyto) COMPOSITE, matching how the gold cell
    # masks were made (2-channel), instead of the single predicted cyto channel. Only the cyto is the
    # label-free prediction, so the eval stays honest while being apples-to-apples with the gold.
    # No effect on the nuclei compartment (already single-channel gold == single-channel eval).
    seg_eval_cell_composite: bool = True
    # float32 -> uint16 contrast stretch (mirrors the GUI label-free inference tab). When
    # out_min/out_max are None they are sampled once off the first held-out volume (modal
    # floor + ``seg_eval_out_max_percentile``) and held constant across the dataset.
    seg_eval_out_min: float | None = None
    seg_eval_out_max: float | None = None
    seg_eval_out_max_percentile: float = 99.0
    seg_eval_out_min_mode_offset_bins: int = 0

    # --- Mitotic / phenotype oversampling (crop-level; needs gold masks + classifier). ---
    # Mirrors the cellpose fine-tune's class-oversampling. The non-interphase fraction is a
    # convenience knob; class_fraction_rules give cellpose-style per-class targets.
    oversample_fraction: float = 0.0  # 0 = off; target fraction of crops/epoch with a non-interphase object
    interphase_class: str = "interphase"  # the "common" class; every OTHER class is oversampled
    class_fraction_rules: list[str] = field(default_factory=list)  # e.g. ["mitotic>=1:0.3"] (cellpose-style)
    class_min_confidence: float = 0.0  # drop classifier predictions below this confidence
    predictions_csv: Path | None = None  # explicit predictions.csv; else newest under classifier_predictions/
    # Phenotype classes to drop from the seg-eval per-object aggregates (e.g. ["apoptotic"]) when a
    # classifier LUT tagged the objects. Empty = keep all. The mitotic-subset recall + per-class
    # curves still report every kept class. Named to match TrainingRequest.eval_skip_classes.
    eval_skip_classes: list[str] = field(default_factory=list)

    # --- Early stop (default off) + snapshots. ---
    early_stop_patience: int = 12  # 0 = off; stop if test loss hasn't improved for N epochs
    early_stop_min_delta: float = 1e-4  # min test-loss improvement to reset patience
    snapshot_every_n_epochs: int = 5  # 0 = off; save a timestamped model snapshot every N epochs

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.base_ckpt, str):
            self.base_ckpt = Path(self.base_ckpt)
        if isinstance(self.training_csv, str):
            self.training_csv = Path(self.training_csv)
        if isinstance(self.predictions_csv, str):
            self.predictions_csv = Path(self.predictions_csv)
        self.project_dirs = [Path(d) for d in self.project_dirs]
        self.dataset_dirs = [Path(d) for d in self.dataset_dirs]
        self.roi_size = tuple(int(x) for x in self.roi_size)
        # Drop blank stem tokens so a stray comma ("a,,b") or "" never substring-matches every pair.
        self.holdout_stems = [s.strip() for s in self.holdout_stems if s and s.strip()]
        self.include_stems = [s.strip() for s in self.include_stems if s and s.strip()]
        self.eval_skip_classes = [c.strip() for c in self.eval_skip_classes if c and c.strip()]
        self.noise_aug_native_dirs = [Path(d) for d in self.noise_aug_native_dirs]
        self.holdout_copy_dirs = [Path(d) for d in self.holdout_copy_dirs]
        if len(self.noise_aug_f_range) != 2:
            raise ValueError(f"noise_aug_f_range must be (lo, hi), got {self.noise_aug_f_range!r}.")
        self.noise_aug_f_range = (float(self.noise_aug_f_range[0]), float(self.noise_aug_f_range[1]))
        if self.noise_aug:
            lo, hi = self.noise_aug_f_range
            if not (0.0 < lo <= hi <= 1.0):
                raise ValueError(f"noise_aug_f_range must satisfy 0 < lo <= hi <= 1, got {self.noise_aug_f_range}.")
            if not (0.0 < self.noise_aug_prob <= 1.0):
                raise ValueError(f"noise_aug_prob must be in (0, 1], got {self.noise_aug_prob}.")
            if not self.noise_aug_native_dirs:
                raise ValueError(
                    "noise_aug needs noise_aug_native_dirs: the native-grid recorded stacks the training inputs were "
                    "resampled from (the dimming acts on the recorded camera counts)."
                )
            if self.noise_aug_camera is None:
                raise ValueError(
                    "noise_aug needs noise_aug_camera: the measured offset (counts), gain (counts per electron) and "
                    "read noise (counts) of the camera that recorded the training stacks, as offset,gain,read_noise."
                )
            if self.patch_sampling != "tile" or self.temporal_context:
                raise ValueError(
                    "noise_aug needs patch_sampling='tile' and temporal_context 0: it dims the grid tile of a single "
                    f"frame. Got patch_sampling={self.patch_sampling!r}, temporal_context={self.temporal_context}."
                )
        if self.noise_aug_camera is not None:
            from bfs2.training.labelfree_noise_aug import parse_camera

            camera = parse_camera(self.noise_aug_camera)
            self.noise_aug_camera = (camera.offset, camera.gain, camera.read_noise)
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be 0 (off) or in (0, 1), got {self.ema_decay}.")
        if self.eval_every_n_epochs < 1:
            raise ValueError(
                f"eval_every_n_epochs must be >= 1 (1 = evaluate every epoch), got {self.eval_every_n_epochs}."
            )
        tc = self.temporal_context
        if isinstance(tc, bool) or not isinstance(tc, (int, float)) or not math.isfinite(tc) or tc != int(tc) or tc < 0:
            raise ValueError(
                f"temporal_context must be a whole number >= 0 (brightfield frames on each side of t; "
                f"0 = the frame alone), got {tc!r}."
            )
        self.temporal_context = int(tc)

        if not (self.project_dirs or self.training_csv or self.dataset_dirs):
            raise ValueError(
                "No training data source: set project_dirs and/or training_csv (project mode) "
                "or dataset_dirs (suffix mode)."
            )
        if self.compartment not in ("nuclei", "cell"):
            raise ValueError(f"compartment must be 'nuclei' or 'cell', got {self.compartment!r}.")
        self.cnr_gate_fl_source = (self.cnr_gate_fl_source or "").strip()
        self.tile_cnr_fl_source = (self.tile_cnr_fl_source or "").strip()
        if self.cnr_gate:
            if self.cnr_gate_min < 0:
                raise ValueError(f"cnr_gate_min must be >= 0, got {self.cnr_gate_min}.")
            if not (0.0 <= self.cnr_gate_min_good_fraction <= 1.0):
                raise ValueError(
                    f"cnr_gate_min_good_fraction must be in [0, 1], got {self.cnr_gate_min_good_fraction}."
                )
        if not self.from_scratch and self.base_ckpt is None:
            raise ValueError(
                "base_ckpt is required unless from_scratch=True. Pass a released checkpoint to "
                "fine-tune (architecture + weights are read from it), or set from_scratch to "
                "random-initialize the default label-free DynUNet."
            )
        if self.patch_sampling not in ("tile", "random"):
            raise ValueError(f"patch_sampling must be 'tile' or 'random', got {self.patch_sampling!r}.")
        if self.loss in ("l1_boundary", "l1grad_boundary") and self.patch_sampling == "random":
            raise ValueError(
                f"loss={self.loss!r} requires patch_sampling='tile'; the legacy random sampler does "
                f"not produce the per-voxel rim-weight tiles these boundary losses need."
            )
        if self.tile_cnr_gate and self.patch_sampling == "random":
            raise ValueError(
                "tile_cnr_gate=True requires patch_sampling='tile'. The per-tile keep flags are "
                "indexed by tile_starts position, and the legacy random sampler draws fresh random "
                "crops each epoch, so there is no stable tile index to gate."
            )
        if not (0.0 <= self.tile_overlap < 1.0):
            raise ValueError(f"tile_overlap must be in [0, 1), got {self.tile_overlap}.")
        if self.lr_schedule not in ("cosine", "plateau", "constant", "exponential"):
            raise ValueError(
                f"lr_schedule must be one of 'cosine', 'plateau', 'constant', 'exponential', got {self.lr_schedule!r}."
            )
        if not (0.0 <= self.warmup_frac < 1.0):
            raise ValueError(f"warmup_frac must be in [0, 1), got {self.warmup_frac}.")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}.")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}.")
        if self.dice_weight < 0.0:
            raise ValueError(f"dice_weight must be >= 0 (0 = off), got {self.dice_weight}.")
        if self.tversky_alpha < 0.0 or self.tversky_beta < 0.0:
            raise ValueError(f"tversky_alpha/tversky_beta must be >= 0, got {self.tversky_alpha}/{self.tversky_beta}.")
        if self.dice_weight > 0.0 and self.tversky_alpha + self.tversky_beta == 0.0:
            raise ValueError(
                "tversky_alpha + tversky_beta must be > 0 when dice_weight is enabled "
                "(both zero makes Tversky degenerate to 1, silently disabling the footprint term)."
            )
        if not (0.0 < self.dice_foreground_pctl < 100.0):
            raise ValueError(f"dice_foreground_pctl must be in (0, 100), got {self.dice_foreground_pctl}.")
        if self.tversky_gate not in ("intensity", "mask"):
            raise ValueError(f"tversky_gate must be 'intensity' or 'mask', got {self.tversky_gate!r}.")
        if self.deep_supr_num < 1:
            raise ValueError(f"deep_supr_num must be >= 1, got {self.deep_supr_num}.")
        if self.aug_gamma is not None:
            self.aug_gamma = (float(self.aug_gamma[0]), float(self.aug_gamma[1]))
        # Multi-GPU (DataParallel) training: dedupe, keep order, anchor gpu_device to the primary.
        if self.gpu_devices:
            seen: list[int] = []
            for d in self.gpu_devices:
                di = int(d)
                if di not in seen:
                    seen.append(di)
            self.gpu_devices = seen
            self.gpu_device = self.gpu_devices[0]

        # --- Phenotype oversampling + early-stop + snapshots. ---
        if not (0.0 <= self.oversample_fraction <= 1.0):
            raise ValueError(f"oversample_fraction must be in [0, 1], got {self.oversample_fraction}.")
        if not (0.0 <= self.class_min_confidence <= 1.0):
            raise ValueError(f"class_min_confidence must be in [0, 1], got {self.class_min_confidence}.")
        if self.early_stop_patience < 0:
            raise ValueError(f"early_stop_patience must be >= 0, got {self.early_stop_patience}.")
        # --- Centred-crop / texture / perceptual controls. NaN passes every comparison below and
        # inf passes the one-sided ones, so finiteness is checked first. ---
        for name in (
            "early_stop_min_delta",
            "mitotic_centered_fraction",
            "shallow_centered_fraction",
            "mitotic_weight",
            "perceptual_weight",
            "hf_weight",
            "adv_weight",
            "hf_sigma",
            "adv_lr",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}.")
        if self.early_stop_min_delta < 0:
            raise ValueError(f"early_stop_min_delta must be >= 0, got {self.early_stop_min_delta}.")
        for name in ("mitotic_centered_fraction", "shallow_centered_fraction"):
            frac = getattr(self, name)
            if not (0.0 <= frac <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {frac}.")
        if self.mitotic_centered_fraction + self.shallow_centered_fraction > 1.0:
            raise ValueError(
                "mitotic_centered_fraction + shallow_centered_fraction must be <= 1, got "
                f"{self.mitotic_centered_fraction} + {self.shallow_centered_fraction}."
            )
        if self.mitotic_center_jitter < 0:
            raise ValueError(f"mitotic_center_jitter must be >= 0, got {self.mitotic_center_jitter}.")
        for name in ("mitotic_weight", "perceptual_weight", "hf_weight", "adv_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}.")
        for name in ("hf_sigma", "adv_lr"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}.")
        for name in ("perceptual_gate", "adv_gate"):
            gate = getattr(self, name)
            if gate not in ("none", "mitotic"):
                raise ValueError(f"{name} must be 'none' or 'mitotic', got {gate!r}.")
        if self.snapshot_every_n_epochs < 0:
            raise ValueError(f"snapshot_every_n_epochs must be >= 0, got {self.snapshot_every_n_epochs}.")
        # Each class-fraction rule must parse via the cellpose-style "<class><op><int>:<frac>" grammar.
        if self.class_fraction_rules:
            from bfs2.training.sampling import parse_class_fraction_rule

            for spec in self.class_fraction_rules:
                parse_class_fraction_rule(spec)


@dataclass
class TrackingRequest(BaseRequest):
    """
    Request for tracking pipeline.

    Tracking links segmented objects across timepoints using
    IoU-based matching with optional gap closing.
    """

    masks_dir: Path = field(default_factory=Path)
    raw_dir: Path | None = None
    channel: str = ""

    # Channel filtering - to select only nuclei masks when both nuclei and cyto masks exist
    nuclei_channel_index: int | None = None  # e.g., 1 for C1 channel masks

    # Linking parameters. Every default below equals its registry row (track_*): a request
    # built with no CSV must track the way a fresh project does, and
    # test_tracking_defaults_parity pins the whole family so the layers cannot drift.
    tracking_method: TrackingMethod = "overlap"  # track_method; see TRACKING_METHODS
    search_radius: float | str = "auto"  # "auto" estimates the radius from the masks
    gap_frames: int = 2
    min_track_length: int = 1
    physical_units: bool = False
    search_radius_um: float = 25.0

    # Anisotropy
    anisotropy_enabled: bool = True
    anisotropy_ratio: float = 1.0  # Z/XY voxel ratio; populated from metadata
    auto_anisotropy: bool = True

    # Physical calibration (for anisotropy-corrected statistics)
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None

    # Plausibility gates (used by overlap matcher)
    max_jump_factor: float = 1.5  # Max displacement as factor of search_radius
    max_z_step: float | None = 5.0  # Max Z movement per frame in µm (converted to voxels using voxel_z_um)
    z_scale: float = 1.0  # Mirrors anisotropy_ratio; populated from metadata
    dist_weight_in_cost: float = 0.10  # Distance weight in overlap cost function
    min_overlap_fraction: float = 0.03  # Minimum overlap to consider a match

    # Cost function
    cost_function: Literal["iou", "centroid", "hybrid"] = "iou"
    iou_threshold: float = 0.1

    # Cost weights
    size_weight: float = 0.3
    shape_weight: float = 0.0
    overlap_weight: float = 0.0
    motion_weight: float = 0.0
    #: Weight of the intensity appearance term (cost_functions.appearance_cost_matrix),
    #: justified by measured intensity changes on the CTC training data. Acts only when
    #: intensity images are found; 0 disables it.
    appearance_weight: float = 0.03
    #: Learned scorer that may veto a division the gates admitted (tracking.learned_scorer):
    #: "default" for the shipped model, a model JSON path, or "none" to switch it off.
    link_model: str = "default"
    #: Folder holding the intensity volumes the masks were segmented from, matched to the
    #: masks by name. Empty uses the project's preprocessed folder for these masks when the
    #: masks sit in the project layout (segmented/<P>_<method> -> preprocessed/<P>).
    intensity_image_folder: str = ""
    normalize_costs: bool = True

    # Division handling
    allow_division: bool = True
    min_division_interval: int = 5
    max_daughters: int = 2
    division_size_ratio: float = 0.3
    division_distance_factor: float = 1.5
    use_intensity_drop: bool = False
    # Mitosis-precision gates (consumed by the tracker/orchestrator per-frame mitosis
    # detection). Previously hardcoded defaults in the orchestrator; exposed here so
    # they are tunable via the CSV (track_mitosis_cost_threshold, etc.) and the GUI.
    mitosis_cost_threshold: float = 0.7  # both parent→daughter costs must be < this to call a division
    daughter_max_distance_factor: float = 2.0  # max daughter-from-parent distance (× base)
    daughter_volume_ratio_max: float = 3.0  # max daughter/daughter volume ratio
    mitosis_volume_percentile: float = 25.0  # percentile defining the "normal" parent volume
    min_track_length_for_mitosis: int = 3  # parent must persist ≥ N frames before it may divide
    # Opt-in orthogonal phenotype validation of divisions (WS1 Tier 1): the parent's
    # pre-division phenotype (from the mitotic classifier) softens/tightens the daughter
    # volume gates. Reuses phenotype_split_predictions when its own path is empty.
    mitosis_phenotype_validation: bool = False
    mitosis_phenotype_predictions: str = ""

    # Post-tracking division recovery: link a vanished parent to the two orphan
    # tracks that are its daughters. The per-frame detectors both need the parent to
    # survive into the next frame, so a division where the matcher issued two fresh
    # ids and ENDED the parent is invisible to them -- 19 of 92 on the validated
    # lattice H2B series, a ~21% miss. Writes lineage links only: no track is
    # created, deleted or renumbered.
    division_recovery: bool = False
    division_recovery_max_dist_um: float = 11.0  # max daughter-from-parent centroid distance
    division_recovery_conservation_lo: float = 0.60  # min (d1+d2)/parent volume
    division_recovery_conservation_hi: float = 1.25  # max (d1+d2)/parent volume
    division_recovery_ratio_max: float = 1.5  # max daughter/daughter volume ratio

    # Mitosis cleanup: a mother left with more than two daughters first loses those born
    # while she was still alive, instead of keeping the two longest (which can keep one
    # daughter from each of two events and break the real division).
    division_birth_order: bool = False

    # Mitosis cleanup: a daughter of up to this many frames that fuses back into its own
    # sister was half of a mother cut in two by segmentation, and its division is removed.
    sister_refusion_max_frames: int = 1
    # Mitosis repair: a neighbour that kept its own size gives back the second daughter it
    # took from a dividing mother, so the mother divides and no daughter keeps her id.
    reclaim_stolen_daughters: bool = False
    # Mitosis repair: let the stolen-daughter evidence (the true mother's volume drop) sit this
    # many frames off the division, with volumes read as 3-frame medians. 0 = exact frame only.
    reclaim_lag_frames: int = 0
    # Merge-hidden rejoin: a nucleus fused into a neighbour for up to this many frames gets its
    # own track back when it re-emerges ...
    merge_hidden_max_frames: int = 2
    # ... also when it was a newborn daughter of another mother, which a host's own piece never is.
    merge_hidden_newborn_daughters: bool = False

    # Post-hoc continuation-relabel merge: fold single-child, volume-conserving
    # relabels (fragmentation) back into one track. Volume-conservation band
    # (ratio_lo..ratio_hi) leaves real ~0.5 half-divisions alone.
    # Gap closing. `max_gap_length` is distinct from `gap_frames`: the CSV
    # registers both `track_gap_closing` and `track_max_gap`, and neither reached
    # the tracker on this path -- max_gap_length silently fell back to gap_frames,
    # so a project asking for a 6-frame gap ran a 2-frame one.
    gap_closing: bool = True
    max_gap_length: int = 3

    # Track-informed fragment correction: a SECOND tracking pass that merges
    # over-segmented pieces the first pass's track durations reveal. Volume alone
    # cannot separate a piece from a real mitotic nucleus (both 150-600 um3);
    # duration can, and only a completed tracking pass knows it.
    fragment_correction: bool = False
    fragment_max_frames: int = 5
    fragment_max_um3: float = 600.0
    fragment_union_max_um3: float = 1600.0
    #: Renumber tracks to a contiguous 1..N after every deletion (orchestrator reads
    #: ``track_compact_ids``). Off by default: it shifts the label space under saved annotations.
    compact_ids: bool = False
    # Track-informed corrective passes, each a SECOND tracking pass keyed on evidence
    # only a completed pass has. These reach the orchestrator through the params dict;
    # a field missing here is silently unreachable from both the CLI and the GUI.
    fragment_rejoin: bool = False
    merge_split: bool = False
    merge_split_min_history: int = 5
    #: A merged object is only split when its volume reaches this multiple of the merged
    #: track's OWN median volume over its whole life. A dip and a rebound is not a fusion,
    #: and the 3-frame baseline cannot tell them apart -- it is the thing that dipped.
    #: 0 disables the guard.
    merge_split_min_own_median: float = 1.4
    #: When the previous frame cannot divide a planned merge, divide it with the next frame's two
    #: nuclei if the merged volume is at least 0.9x theirs (merge_split.plan_next_frame_seeds).
    merge_split_next_frame: bool = False
    #: Split a neighbour swollen by a newborn daughter backward, from the frame it comes apart in
    #: (merge_split.plan_backward_splits).
    merge_split_backward: bool = False
    #: Give back the plane pieces a merge split's cut leaves on the wrong side (plane_bleed).
    merge_split_clean_cut: bool = False
    #: Also write the corrected segmentation masks (segmentation ids) to segmented/<folder>_corrected.
    write_corrected_masks: bool = False
    #: Give a mitotic nucleus back the chromatin the segmentation handed to a touching
    #: neighbour (the neighbour swells, the mitotic track shrinks, volume is conserved),
    #: re-dividing their masks on the image. Reads the image the masks were segmented from:
    #: ``mitotic_resplit_image_folder``, else ``intensity_image_folder``, else the project's
    #: preprocessed folder for these masks. On in the ``mouse_organoid`` profile only.
    mitotic_resplit: bool = False
    mitotic_resplit_image_folder: str = ""
    #: A curated ``object_id_to_track_id.csv`` (BFS's own format). When set, the tracker's
    #: assignment and parents are replaced by it after the corrective passes and every output is
    #: rebuilt from it. "" = off.
    lineage_override_csv: str = ""
    bead_filter: bool = False
    bead_image_folder: str = ""
    bead_min_intensity: float = 0.0
    bead_max_um3: float = 600.0
    bead_min_run: int = 3
    bead_min_track_frames: int = 10
    bead_max_motion_um: float = 2.5
    #: Beads KEPT as stage-drift references instead of erased. Deleting every bead
    #: destroys the fixed markers downstream drift correction depends on.
    bead_keep_fiducials: int = 5
    #: Upper limit on a fiducial's PEAK per-frame displacement. Not "never moves": the
    #: stage drifts and that drift is the signal. Measured on the AICS61 lattice series,
    #: the fiducials peak at 2.51-2.77 um per frame while averaging only 0.46-0.50, so a
    #: limit applied to the mean would delete every marker on a drifting stage.
    bead_fiducial_max_drift_um: float = 3.0
    #: How far a fiducial must stay from every nucleus. A phagocytosed bead travels with
    #: the cell: the three taken up on that series came within 7.8-8.6 um of a nucleus,
    #: while every usable fiducial stayed at least 14.9 um away.
    bead_fiducial_min_nucleus_dist_um: float = 10.0
    merge_continuations: bool = False
    continuation_max_gap: int = 2  # max frame gap between parent end and child start
    continuation_ratio_lo: float = 0.7  # min child/parent volume ratio to treat as a relabel
    continuation_ratio_hi: float = 1.4  # max child/parent volume ratio to treat as a relabel
    continuation_max_dist_um: float = 15.0  # max parent-child centroid distance (µm)

    # Merge handling
    max_merge_parents: int = 2

    # Post-filtering
    min_volume_um3: float = 0.0  # drop nuclei below this volume at extraction (0 = off); lineage-safe noise filter
    max_track_length: int = 0  # 0 = unlimited
    min_displacement: float = 0.0
    max_displacement_filter: float = 0.0  # 0 = unlimited
    must_start_before: int = 0  # 0 = disabled
    must_end_after: int = 0  # 0 = disabled
    max_gap_fraction: float = 1.0  # >= 1.0 = disabled (no-op)
    remove_edge: bool = False
    remove_incomplete: bool = False
    remove_division_artifacts: bool = False

    # Post-processing (global linking + outlier-step splitting)
    global_window: int = 6
    split_on_outlier_step: bool = True
    outlier_k_sigma: float = 3.0

    # Processing options
    use_gpu: bool = True
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int | None = None
    gpu_auto_tune: bool = True
    #: Out-of-core tracking (``track_ooc``): frames held as object tables and read a z-slab at a time
    #: (tracking.ooc_frames), so host memory follows the object count instead of the voxel count.
    #: The tracking result is the same; ``ooc_ram_gb`` (``track_ooc_ram_gb``) bounds the slabs in flight.
    ooc: bool = False
    ooc_ram_gb: float = 8.0
    use_ortools: bool = False
    num_workers: int = 8
    chunk_frames: int = 100
    prefetch: int = 2

    # Validation
    max_objects_per_frame: int = 10000

    # Mitosis detection
    detect_mitosis: bool = False
    mitosis_min_area_ratio: float = 0.3
    mitosis_max_area_ratio: float = 0.7

    # Output options
    output_format: Literal["parquet", "csv", "hdf5"] = "csv"
    save_lineage: bool = True
    save_cost_matrix: bool = False
    # Per-timepoint *_tracked.tif label masks. On by default; set False for fast
    # param-tuning iterations where only the lineage (tracking_data.json / geff) is needed.
    save_tracked_masks: bool = True
    skip_existing: bool = False
    export_geff: bool = True  # Write tracking_graph.geff (geff spatial-graph format); off if geff pkg absent

    # Debug mask export
    save_merged_masks: bool = False  # Write isolated merged-object masks to subfolder
    save_mitosis_masks: bool = False  # Write isolated mitosis-detection masks to subfolder

    # Debug logging (UI Debug toggle). Forwarded to the orchestrator's debug_mode read.
    debug: bool = False

    # Phenotype-based track splitting (uses classification predictions)
    phenotype_split: bool = False
    phenotype_split_predictions: str | None = None  # Auto-detected from classify stage output
    phenotype_split_transitions: str = ""  # e.g. "mitotic:interphase"
    phenotype_split_confidence: float = 0.5

    # Filelist scene selection: when set, the orchestrator processes only
    # position groups whose full_position is in this list. None = all.
    selected_scene_keys: list[str] | None = None

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.masks_dir, str):
            self.masks_dir = Path(self.masks_dir)
        if isinstance(self.raw_dir, str):
            self.raw_dir = Path(self.raw_dir)
        self.tracking_method = as_literal(self.tracking_method, TRACKING_METHODS, field="track_method")
        if not math.isfinite(self.appearance_weight) or self.appearance_weight < 0:
            raise ValueError(
                f"appearance_weight={self.appearance_weight!r} must be a finite value >= 0 "
                "(track_appearance_weight; 0 disables the intensity appearance term)."
            )
        if self.merge_continuations and self.continuation_ratio_lo >= self.continuation_ratio_hi:
            raise ValueError(
                f"continuation_ratio_lo ({self.continuation_ratio_lo}) must be < "
                f"continuation_ratio_hi ({self.continuation_ratio_hi}); the volume-conservation "
                "band is empty/inverted, so no relabels would merge."
            )


@dataclass
class FeatureRequest(BaseRequest):
    """
    Request for feature extraction pipeline.

    Extracts morphological and intensity features from segmented objects.
    """

    masks_dir: Path = field(default_factory=Path)
    raw_dir: Path = field(default_factory=Path)
    channels: list[str] = field(default_factory=list)
    compartments: list = field(default_factory=lambda: ["nuclei"])

    # Structure-mask (megaseg/nellie) feature toggles. The masks are discovered in
    # segmented/<input>_<kind>/<scene>/ by their ``_megaseg_masks`` /
    # ``_nellie_organelle_masks`` / ``_nellie_branch_masks`` suffix and the real FL channel.
    struct_volume_per_compartment: bool = True
    struct_intensity_stats: bool = True
    struct_instance_counts: bool = True

    # Mask patterns for each compartment type
    mask_pattern_nuclei: str = "*_tracked.tif"
    mask_pattern_nuclei_seg: str = "*_cp_masks.tif"
    mask_pattern_cyto: str = "*_cyto.tif"
    mask_pattern_cyto_seg: str = "*_cyto.tif"

    # Measurements to compute
    measurements: list[str] = field(
        default_factory=lambda: [
            "intensity",
            "shape",
            "texture",
            "granularity",
        ]
    )

    # GPU basic measurements toggle
    gpu_basic_enabled: bool = True

    # Detailed measurement categories. The shape/percentile lists are computed
    # by CellProfiler and therefore default EMPTY (opt-in): a non-empty default
    # trips the auto-enable in batch_processor (needs_cp_sizeshape/intensity)
    # and silently force-enables CellProfiler with cp_enabled=False — matching
    # the registry's empty feat_shape_basic/feat_shape_advanced/feat_percentiles.
    basic_metrics: str = "voxels,int_mean,int_std"
    position_metrics: str = "centroid,bbox"
    percentiles: str = ""
    shape_basic: str = ""
    shape_advanced: str = ""

    # CellProfiler measurements
    cp_enabled: bool = False
    cp_use_gpu: bool = True
    # Individual measurement enable flags (from UI checkboxes)
    cp_enable_intensity: bool = False
    cp_enable_sizeshape: bool = False
    #: 3D image moments, inertia tensor and eigenvalues (192 extra features).
    #: OFF by default: they roughly triple the size/shape cost, and most analyses
    #: never touch them. Turning it on is what makes the GPU path emit the same
    #: feature set as the CPU fallback -- with it off the two still differ, which
    #: is issue #654.
    cp_enable_sizeshape_moments: bool = False
    cp_enable_texture: bool = False
    cp_enable_granularity: bool = False
    cp_enable_neighbors: bool = False
    cp_enable_overlap: bool = False
    cp_enable_zernike: bool = False
    cp_enable_ferret: bool = False
    cp_enable_radial_distribution: bool = False
    cp_enable_radial_zernikes: bool = False
    # Colocalization enable flags
    cp_enable_pearson: bool = False
    cp_enable_manders: bool = False
    cp_enable_costes: bool = False
    cp_enable_rwc: bool = False
    cp_enable_coloc_overlap: bool = False
    # Feature list strings (legacy/alternative way to specify). Empty opt-in
    # like the cp_enable_* flags: a non-empty default forces the intensity and
    # sizeshape suites into every CP config regardless of the checkboxes.
    cp_intensity: str = ""
    cp_areashape: str = ""
    cp_texture: str = ""
    cp_neighbors: str = ""

    # CellProfiler advanced parameters
    cp_texture_scale: int | str = 3  # single scale or comma-separated multi-scale string ("2,3,4,5")
    cp_texture_gray_levels: int = 256
    cp_granularity_subsample: float = 0.25
    cp_granularity_image_sample: float = 0.25
    cp_granularity_element_size: int = 10
    cp_granularity_spectrum_length: int = 16
    cp_sizeshape_advanced: bool = True
    cp_sizeshape_new_features: bool = True
    cp_zernike_degree: int = 9
    cp_zernike_3d_mode: str = "projections"  # "projections" or "full3d"
    # Radial distribution parameters
    cp_radial_scaled: bool = True
    cp_radial_bin_count: int = 4
    cp_radial_max_radius: int = 100
    # Colocalization parameters
    cp_coloc_threshold: int = 15

    # Neighbor configuration
    cp_neighbor_distance_method: str = "Adjacent (touching)"
    cp_neighbor_expand_distance: int = 5
    cp_neighbor_mask_path: str = ""
    cp_neighbor_mask_pattern: str = ""

    # Additional measurements
    calc_neighbors: bool = False
    n_neighbors: int = 5
    calc_radial: bool = False
    n_rings: int = 5

    # Channel settings
    all_channels: bool = True
    selected_channels: str = ""
    selected_channel_indices: str = ""  # Comma-separated actual channel indices (e.g., "1,2")
    normalize_channel: bool = True
    channel_prefix: bool = True

    # Timepoint range
    all_timepoints: bool = True
    start_timepoint: int = 0
    end_timepoint: int = -1  # -1 = last
    timepoint_step: int = 1

    # Physical calibration
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None
    physical_units: bool = True

    # Processing options
    use_gpu: bool = True
    gpu_device: int = 0
    gpu_devices: list[int] | None = None
    gpu_slots_per_device: int | None = None
    gpu_auto_tune: bool = True
    gpu_batch_size: int = 10000
    clear_cache: bool = True
    batch_size: int = 1000
    max_concurrent_timepoints: int = 4
    io_workers: int = 4
    compute_workers: int = 8
    chunk_size: int = 1000
    prefetch: int = 16
    memory_limit_gb: int = 16

    # Output options
    output_format: Literal["parquet", "csv", "hdf5"] = "parquet"
    csv_compression: Literal["none", "gzip", "bz2"] = "none"
    split_by_timepoint: bool = False
    split_by_scene: bool = False
    compartment_encoding: str = "Column prefix (nuclei_Area, cyto_Area)"
    include_metadata: bool = True
    include_tracking: bool = True
    tracks_path: Path | None = None
    skip_existing: bool = False

    # Filename options
    input_source: str = ""  # Input source name for output filename prefix
    add_timestamp: bool = False  # Append timestamp to output filename

    # Filelist scene selection: when set, the pipeline processes only
    # scene subdirectories whose name is in this list. None = all.
    selected_scene_keys: list[str] | None = None

    # Plate metadata (bfs2.io.plate_metadata): a site table mapping scene_id to
    # Metadata_Source/Batch/Plate/Well/Site, and an optional per-well perturbation
    # table joined on plate + well. Empty = no plate columns.
    plate_metadata_csv: str = ""
    plate_annotations: str = ""
    plate_annotation_columns: str = ""
    # Opt-in features/batch_metadata.csv (per-scene acquisition metadata for batch QC, read
    # from each source file's header; bfs2.io.batch_metadata).
    write_batch_metadata: bool = False

    # --- embeddings (W5): bfs2.features.embeddings. Off unless emb_enabled. ---
    emb_enabled: bool = False
    emb_model_dir: str = "models/embeddings"
    emb_models: str = ""
    emb_level: Literal["fov", "object"] = "fov"
    emb_batch_size: int = 64
    emb_crop_size: int = 0
    emb_channel_order: str = ""
    # --- end embeddings (W5) ---

    def __post_init__(self):
        super().__post_init__()
        self.emb_level = as_literal(self.emb_level, ("fov", "object"), field="emb_level")
        if isinstance(self.masks_dir, str):
            self.masks_dir = Path(self.masks_dir)
        if isinstance(self.raw_dir, str):
            self.raw_dir = Path(self.raw_dir)
        if isinstance(self.tracks_path, str):
            self.tracks_path = Path(self.tracks_path)


@dataclass
class ClassificationRequest(BaseRequest):
    """
    Request for classification pipeline.

    Classifies cells based on extracted features using trained models.

    Attributes:
        features_path: Path to features (Parquet or CSV)
        model_path: Path to trained model (None = train new)
        annotations_path: Path to annotations (for training)
        classes: List of class names
        classifier_type: Type of classifier to use
        train_test_split: Fraction for test set
    """

    features_path: Path = field(default_factory=Path)
    model_path: Path | None = None
    annotations_path: Path | None = None
    output_predictions_path: Path | None = None

    # Classes
    classes: list[str] = field(default_factory=list)

    # Classifier options
    classifier_type: Literal["random_forest", "gradient_boost", "svm", "ridge", "logistic"] = "random_forest"
    use_gpu: bool = True
    # Training-time column filter: a union of gpu / cp / emb / emb:<model> (CSV row
    # ``cls_feature_families``); blank trains on every feature column. Prediction with an
    # existing model ignores it, since the model's own feature_names select the columns.
    feature_families: str = ""

    # Training options
    train_test_split: float = 0.2
    cross_validation_folds: int = 5
    feature_selection: bool = True
    normalize_features: bool = True

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.features_path, str):
            self.features_path = Path(self.features_path)
        if isinstance(self.model_path, str):
            self.model_path = Path(self.model_path)
        if isinstance(self.annotations_path, str):
            self.annotations_path = Path(self.annotations_path)
        if isinstance(self.output_predictions_path, str):
            self.output_predictions_path = Path(self.output_predictions_path)
        if self.feature_families:
            validate_feature_families(self.feature_families)


PROFILING_FEATURE_FAMILIES = ("all", "cp", "gpu", "emb")
PROFILING_CORRECTIONS = ("sphering", "mad", "harmony")
PROFILING_TASKS = ("PNSB", "PNSBW", "NSCB")
PROFILING_EMBEDDINGS = ("umap", "tsne")


def _check_members(values: tuple[str, ...], allowed: tuple[str, ...], *, field: str) -> None:
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(f"{field} has unrecognised values {unknown}. Expected any of: {', '.join(allowed)}.")


@dataclass
class ProfilingRequest(BaseRequest):
    """
    Request for the profiling stage (well-level Cell Painting profiles and retrieval metrics).

    Reads a BFS feature table carrying the plate columns, aggregates objects to sites and wells,
    corrects batch effects and scores the copairs retrieval tasks of Abdelmoula et al. (Nature
    Methods 2026). Outputs go to ``<output_dir>/profiling/``.

    Attributes:
        feature_table: Feature table to profile (None = ``<output_dir>/features/features.parquet``)
        feature_families: Feature columns by prefix: ``cp`` (cp_*), ``gpu`` (gpu_*), ``emb`` (emb_*), or ``all``
        aggregation_level: Profiles per ``site`` or per ``well``
        aggregation_statistic: ``median`` or ``mean``, for objects -> sites -> wells and for the
            per-task aggregation before retrieval
        corrections: Batch-correction steps to run, in the paper's order whatever the order given
        feature_selection: pycytominer feature selection on the hand-crafted (non-``emb_``) columns
        batch_column: Experimental batch column (Harmony variable, retrieval "different batch")
        control_column / control_label: Negative-control profiles (sphering reference, not retrieved)
        perturbation_columns: Columns naming the perturbation; the first non-empty one per profile wins
        annotation_column: Annotation NSCB retrieves by (the gene target)
        tasks: Retrieval tasks to score
        null_size / fdr_threshold / seed: copairs mAP null size, Benjamini-Hochberg level, RNG seed
        map_thresholds: mAP levels at which retrieved groups are counted in the summary
        engine: ``dense`` (exact AP, scales to whole screens) or ``copairs`` (identical numbers)
        embedding_methods: 2-D maps to compute (UMAP, t-SNE)
    """

    feature_table: Path | None = None
    feature_families: tuple[str, ...] = ("all",)
    aggregation_level: Literal["site", "well"] = "well"
    aggregation_statistic: Literal["median", "mean"] = "median"
    corrections: tuple[str, ...] = ("mad",)
    feature_selection: bool = True
    batch_column: str = "Metadata_Batch"
    control_column: str = "Metadata_control_type"
    control_label: str = "negcon"
    perturbation_columns: tuple[str, ...] = ("Metadata_broad_sample",)
    annotation_column: str = "Metadata_paper_target"
    tasks: tuple[str, ...] = PROFILING_TASKS
    null_size: int = 100_000
    fdr_threshold: float = 0.05
    map_thresholds: tuple[float, ...] = (0.25, 0.5, 0.75, 0.95)
    engine: Literal["dense", "copairs"] = "dense"
    embedding_methods: tuple[str, ...] = PROFILING_EMBEDDINGS
    seed: int = 0

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.feature_table, str):
            self.feature_table = Path(self.feature_table) if self.feature_table else None
        self.aggregation_level = as_literal(self.aggregation_level, ("site", "well"), field="prof_aggregation_level")
        self.aggregation_statistic = as_literal(
            self.aggregation_statistic, ("median", "mean"), field="prof_aggregation_statistic"
        )
        self.engine = as_literal(self.engine, ("dense", "copairs"), field="prof_engine")
        _check_members(self.feature_families, PROFILING_FEATURE_FAMILIES, field="prof_feature_families")
        _check_members(self.corrections, PROFILING_CORRECTIONS, field="prof_corrections")
        _check_members(self.tasks, PROFILING_TASKS, field="prof_tasks")
        _check_members(self.embedding_methods, PROFILING_EMBEDDINGS, field="prof_embedding_methods")
        if not self.feature_families:
            raise ValueError("prof_feature_families is empty; use 'all' or any of cp, gpu, emb")
        if not self.perturbation_columns:
            raise ValueError("prof_perturbation_column is empty; name the column(s) holding the perturbation")
        if self.null_size < 1:
            raise ValueError(f"prof_null_size={self.null_size} must be 1 or greater")
        if not 0 < self.fdr_threshold < 1:
            raise ValueError(f"prof_fdr_threshold={self.fdr_threshold} must be between 0 and 1")


@dataclass
class PluginsRequest(BaseRequest):
    """
    Request for the plugins stage.

    Runs a list of selected BFS2 plugins so their outputs land on disk
    (under ``<output_dir>/plugin_output/<plugin_id>/``) before the
    postprocess stage discovers and packages them into OME-Zarr + the
    project manifest.

    Attributes:
        plugin_names: Plugin slugs to run, in order
        plugin_params: Per-plugin widget kwargs, keyed by plugin_id
        project_plugins_dir: Project-local plugin override dir; defaults to
            ``<output_dir>/plugins`` if None
        input_images: Pre-collected canonical input image paths keyed by
            stage label ("raw", "preprocessed", "segmented", ...). Plugins
            consume this dict via their ``run()`` method.
        stop_on_error: If True, halt the loop on the first plugin failure.
            Defaults to False (current behaviour: run all, then report).
    """

    plugin_names: list[str] = field(default_factory=list)
    plugin_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    project_plugins_dir: Path | None = None
    input_images: dict[str, Path] = field(default_factory=dict)
    stop_on_error: bool = False

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.project_plugins_dir, str):
            self.project_plugins_dir = Path(self.project_plugins_dir)
        self.input_images = {k: Path(v) if isinstance(v, str) else v for k, v in self.input_images.items()}


@dataclass
class DenoiseProfileRequest(BaseRequest):
    """Request for the cross-project denoise profile (:mod:`bfs2.preprocessing.denoise_profile`).

    Attributes:
        project_roots: One project root per plate (scope filelist/scenes: just this project).
        scope: ``filelist`` (every scene row), ``scenes`` (the ``scenes`` indices) or ``projects``.
        scenes: Scene indices for scope=scenes, e.g. ``"0-11"``.
        timepoints: ``first`` or a count N spread across each time-lapse.
        reference: A project root among ``project_roots``, ``median``, or empty (the first root).
        anchor: ``percentile`` or ``control`` (each plate's denoise_profile_control_scenes).
        anchor_pct: Percentile of the debris-masked foreground used as the anchor.
        shared_json: Where the shared report goes (default: first root's configs/denoise_profile.json).
        write_csv: Write each plate's matched const_ch recast into its processing CSV.
    """

    project_roots: list[Path] = field(default_factory=list)
    scope: Literal["filelist", "scenes", "projects"] = "filelist"
    scenes: str = ""
    timepoints: str = "first"
    reference: str = ""
    anchor: Literal["percentile", "control"] = "percentile"
    anchor_pct: float = 99.0
    shared_json: Path | None = None
    write_csv: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.project_roots = [Path(p) for p in self.project_roots]
        if isinstance(self.shared_json, str):
            self.shared_json = Path(self.shared_json) if self.shared_json else None
        self.scope = as_literal(str(self.scope), ("filelist", "scenes", "projects"), field="scope")
        self.anchor = as_literal(str(self.anchor), ("percentile", "control"), field="anchor")
        if not self.project_roots:
            raise ValueError("DenoiseProfileRequest needs at least one project root")
        if self.scope != "projects" and len(self.project_roots) != 1:
            raise ValueError(f"scope={self.scope!r} profiles one project; got {len(self.project_roots)} roots")
        if not 0.0 < float(self.anchor_pct) <= 100.0:
            raise ValueError(f"anchor_pct={self.anchor_pct}: expected a percentile in (0, 100]")


@dataclass
class NullModelRequest(BaseRequest):
    """
    Request for the ABP-on-sphere migration null model.

    Simulates cells migrating on a hollow acinar spheroid as active Brownian
    particles constrained to a sphere: soft Hertzian steric exclusion,
    short-range Morse adhesion, and self-propulsion with tunable persistence.
    The output ``(T, N, 3)`` ``(z, y, x)`` micrometer trajectory is scored
    against empirical tracks with the spheroid-fluidization metrics.

    Attributes:
        n_particles: Number of cells (overridden by the fitted median count when
            ``fit_from_tracks_path`` is set and this is left at its default).
        radius_um: Spheroid radius in micrometers (ignored if fitting from tracks).
        fit_from_tracks_path: Optional tracking JSON to fit radius/centre/count from.
        seeding: Initial placement ("fibonacci" near-uniform or "random").
        v0_um_per_min: Self-propulsion speed.
        tau_min: Directional persistence time (rotational diffusion Dr = 1/tau).
        sigma_um: Contact diameter (Hertzian cutoff); display radius is sigma/2.
        k_rep: Hertzian repulsion stiffness.
        morse_depth: Adhesion well depth D_e (0 disables adhesion).
        morse_range_um: Adhesion tail range (Morse a = 1/range); keep short.
        morse_r_e_um: Adhesion equilibrium separation (~sigma).
        r_cut_um: Adhesion cutoff (0 -> auto = r_e + 4*range).
        mobility_mu: Force mobility coefficient.
        trans_noise_D: Translational diffusion (0 = athermal/active-only).
        dt_min: Integration timestep in minutes.
        n_steps: Number of integration steps.
        record_stride: Record a frame every this many steps (T = n_steps//stride).
        seed: RNG seed (deterministic, CPU/GPU-reproducible).
        use_gpu: Array backend selector ("auto", "on", "off").
        write_simularium: Emit a .simularium viewer file if simulariumio is present.
        frame_interval_min: Minutes per recorded frame (Simularium/metrics time axis).
        voxel_xy_um: XY voxel spacing (scales tracking centroids to um when fitting).
        voxel_z_um: Z voxel spacing (canonical name; used when fitting from tracks).
    """

    n_particles: int = 200
    radius_um: float = 50.0
    fit_from_tracks_path: Path | None = None
    seeding: Literal["fibonacci", "random"] = "fibonacci"
    v0_um_per_min: float = 1.0
    tau_min: float = 10.0
    sigma_um: float = 10.0
    k_rep: float = 10.0
    morse_depth: float = 1.0
    morse_range_um: float = 3.0
    morse_r_e_um: float = 10.0
    r_cut_um: float = 0.0
    mobility_mu: float = 1.0
    trans_noise_D: float = 0.0
    dt_min: float = 0.1
    n_steps: int = 2000
    record_stride: int = 10
    seed: int = 0
    use_gpu: str = "auto"
    write_simularium: bool = True
    frame_interval_min: float = 1.0
    voxel_xy_um: float = 1.0
    voxel_z_um: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.fit_from_tracks_path, str):
            self.fit_from_tracks_path = Path(self.fit_from_tracks_path) if self.fit_from_tracks_path else None
        for name in ("n_particles", "radius_um", "sigma_um", "dt_min", "n_steps", "record_stride"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value!r}.")
        if self.record_stride > self.n_steps:
            raise ValueError(
                f"record_stride ({self.record_stride}) must be <= n_steps ({self.n_steps}); "
                f"otherwise n_steps // record_stride == 0 yields an empty trajectory."
            )
        if self.tau_min <= 0:
            raise ValueError(f"tau_min must be positive (Dr = 1/tau); got {self.tau_min!r}.")


@dataclass
class VisualizationExportRequest(BaseRequest):
    """
    Base contract for the Visualize page's export operations.

    Every exporter writes into one project tree, so the base carries the
    destination and inherits ``project_root`` from ``BaseRequest``.
    ``output_dir`` is bound to the destination's parent so the inherited
    absolute-path rule applies to the directory actually written to.

    Attributes:
        export_type: The Export Type label the UI dispatched on
        output_file: Full destination path, including name and extension. Five
            of the six exports write exactly this file; Timepoint Series uses
            it as the base for a ``<stem>/`` directory of frames.
    """

    export_type: str = ""
    # There is no usable default: a dataclass cannot declare a required field
    # after BaseRequest's defaulted ones, so the Path() sentinel stays and
    # __post_init__ rejects it rather than deriving output_dir from the CWD.
    # `Path`, not `Path | str` -- see the note on BaseRequest.output_dir.
    # __post_init__ coerces below; consumers only ever see the Path.
    output_file: Path = field(default_factory=Path)

    def __post_init__(self):
        if self.project_root is None:
            raise ValueError(
                "project_root is required for a visualization export: it is the project tree the "
                "exporter reads images, masks and features from. Pass the active project root."
            )
        if isinstance(self.output_file, str):
            self.output_file = Path(self.output_file)
        if self.output_file == Path():
            # The dataclass sentinel (``Path()`` -> ".") is not a destination:
            # its parent is the CWD's parent, a directory outside the project.
            raise ValueError(
                "output_file is required for a visualization export: it is the destination file, "
                "including name and extension. Pass output_file=<directory>/<name>.<extension>."
            )
        # An export writes at output_file, so output_dir IS the file's parent.
        # Reject a caller-supplied directory that says otherwise rather than
        # silently discarding it. ``is`` and not ``==``: a caller that spells
        # out Path("project") passed a value and deserves the check.
        supplied_output_dir = self.output_dir is not _DEFAULT_OUTPUT_DIR
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if supplied_output_dir and self.output_dir != self.output_file.parent:
            raise ValueError(
                f"output_dir={str(self.output_dir)!r} does not contain "
                f"output_file={str(self.output_file)!r}. An export writes at output_file, so output_dir "
                f"is derived from it: pass output_file alone, or an output_dir that is its parent."
            )
        self.output_dir = self.output_file.parent
        # BaseRequest validates project_root (a relative one re-introduces the
        # CWD fallback #613 closed) and anchors a relative output_dir to it.
        super().__post_init__()
        self.output_dir = Path(self.output_dir).resolve()
        self.output_file = self.output_dir / self.output_file.name

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> VisualizationExportRequest:
        """Build a concrete export request from CSV parameters.

        Every concrete subclass overrides this. It is declared here because the
        UI dispatches through a `request_type` variable holding one of them, and
        without a base declaration that call site cannot be checked.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement from_params(). Every concrete "
            f"VisualizationExportRequest subclass must override it."
        )


@dataclass
class MaxProjectionExportRequest(VisualizationExportRequest):
    """
    Request for the Max Projection export.

    Attributes:
        proj_type: Reduction applied along Z ("max", "mean", "sum", "std")
        proj_z_range: Inclusive (start, end) Z indices, or None for the full stack
        proj_overlay_masks: Blend the segmentation label projection over the image
        proj_opacity: Overlay blend opacity in [0, 1] (used when proj_overlay_masks)
        export_scalebar: Burn a scale bar into the exported image
        scalebar_um_per_px: XY pixel size in micrometers for the scale bar, or
            None when unknown (the bar is skipped with a warning)
    """

    proj_type: str = "max"
    proj_z_range: tuple[int, int] | None = None
    proj_overlay_masks: bool = False
    proj_opacity: float = 0.3
    export_scalebar: bool = False
    scalebar_um_per_px: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 <= float(self.proj_opacity) <= 1.0:
            raise ValueError(
                f"proj_opacity is {self.proj_opacity!r}, but it must be between 0 and 1. "
                f"Set proj_opacity in configs/processing_parameters.csv."
            )
        if self.scalebar_um_per_px is not None and self.scalebar_um_per_px <= 0:
            raise ValueError(
                f"scalebar_um_per_px is {self.scalebar_um_per_px!r}, but a pixel size must be positive. "
                f"Set voxel_xy_um in configs/processing_parameters.csv, or leave it blank to skip the scale bar."
            )
        if self.proj_type not in PROJECTION_TYPES:
            raise ValueError(
                f"proj_type is {self.proj_type!r}, but it must be one of "
                f"{', '.join(PROJECTION_TYPES)}. Set proj_type to one of those in "
                f"configs/processing_parameters.csv."
            )
        if self.proj_z_range is not None:
            # Shape and integrality first: int() on a directly-passed (0.9, 1.1)
            # silently truncates to (0, 1) -- a different slice -- and a
            # one-element tuple raised a bare IndexError. from_params gets this
            # from parse_z_range, which already refuses anything else.
            try:
                bounds = tuple(self.proj_z_range)
            except TypeError:
                # A bare number is not a range; say so instead of letting
                # tuple() raise "'int' object is not iterable" at the caller.
                bounds = ()
            if len(bounds) != 2 or any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in bounds):
                raise ValueError(
                    f"proj_z_range is {self.proj_z_range!r}, but it must be exactly two whole-number Z "
                    f"indices as (start, end). Set proj_z_range to a range like '10-50' in "
                    f"configs/processing_parameters.csv."
                )
            start, end = (int(bounds[0]), int(bounds[1]))
            if start < 0:
                raise ValueError(
                    f"proj_z_range starts at {start}, but Z indices must be 0 or greater. "
                    f"Set proj_z_range to a range like '10-50' in configs/processing_parameters.csv."
                )
            if start > end:
                raise ValueError(
                    f"proj_z_range start {start} is after end {end}, which selects no Z slices. "
                    f"Set proj_z_range to a range like '10-50' (start first) in "
                    f"configs/processing_parameters.csv."
                )
            self.proj_z_range = (start, end)

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> MaxProjectionExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        from bfs2.config.params_io import get_param, parse_z_range

        return cls(
            export_type="Max Projection",
            output_file=output_file,
            project_root=project_root,
            proj_type=str(params.get("proj_type", "max") or "max").lower(),
            proj_z_range=parse_z_range(str(params.get("proj_z_range", "") or "")),
            proj_overlay_masks=get_param(params, "proj_overlay_masks", False),
            proj_opacity=get_param(params, "proj_opacity", 0.3),
            export_scalebar=get_param(params, "export_scalebar", False),
            scalebar_um_per_px=_optional_positive_float(params, "voxel_xy_um", "pixel_size_xy"),
        )


@dataclass
class ZStackMovieExportRequest(VisualizationExportRequest):
    """
    Request for the Z-Stack Movie export.

    Attributes:
        zstack_fps: Playback rate in frames per second
        zstack_bounce: Append the reversed frames so playback ping-pongs
        zstack_loops: GIF loop count (0 = loop forever)
        export_scale: Per-frame resize factor (1.0 = native resolution)
    """

    zstack_fps: int = 10
    zstack_bounce: bool = False
    zstack_loops: int = 0
    export_scale: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        _require_at_least(self, "zstack_fps")
        _require_at_least(self, "zstack_loops")
        # A real number, finite, and > 0. get_scale_factor already delivers one
        # from a CSV cell; this covers a value passed straight to the
        # constructor, where "1x" would otherwise raise TypeError out of
        # math.isfinite, True would pass as 1, and float("nan")/float("inf")
        # would pass a bare `<= 0` check and reach the frame resize as a
        # meaningless factor.
        scale_is_real = not isinstance(self.export_scale, bool) and isinstance(self.export_scale, numbers.Real)
        if not scale_is_real or not math.isfinite(self.export_scale) or self.export_scale <= 0:
            raise ValueError(
                f"export_scale is {self.export_scale!r}, but it must be a finite number greater than 0. "
                f"Set export_scale to a positive resize factor such as '1x' or '0.5x' in "
                f"configs/processing_parameters.csv."
            )

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> ZStackMovieExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        from bfs2.config.params_io import get_param, get_scale_factor

        return cls(
            export_type="Z-Stack Movie",
            output_file=output_file,
            project_root=project_root,
            zstack_fps=_int_param(params, "zstack_fps", 10),
            zstack_bounce=get_param(params, "zstack_bounce", False),
            zstack_loops=_int_param(params, "zstack_loops", 0),
            export_scale=get_scale_factor(get_param(params, "export_scale", "1x")),
        )


@dataclass
class TrackOverlayExportRequest(VisualizationExportRequest):
    """
    Request for the Track Overlay Video export.

    Attributes:
        track_fps: Playback rate in frames per second
        track_tail: How many previous frames of each track to draw behind it
        track_color_by: Track coloring — "track_id" (distinct color per track)
            or "velocity" (colormapped by mean step speed)
        track_show_ids: Draw each track's id beside its current-position marker
        export_timestamp: Burn a timestamp into each frame
        frame_interval_min: Minutes per frame for the timestamp, or None to
            label frames by index
    """

    track_fps: int = 10
    track_tail: int = 10
    track_color_by: str = "track_id"
    track_show_ids: bool = False
    export_timestamp: bool = False
    frame_interval_min: float | None = None

    def __post_init__(self):
        super().__post_init__()
        _require_at_least(self, "track_fps")
        _require_at_least(self, "track_tail")
        if self.track_color_by not in TRACK_COLOR_MODES:
            raise ValueError(
                f"track_color_by is {self.track_color_by!r}, but it must be one of "
                f"{', '.join(TRACK_COLOR_MODES)}. Set track_color_by in configs/processing_parameters.csv."
            )
        if self.frame_interval_min is not None and self.frame_interval_min <= 0:
            raise ValueError(
                f"frame_interval_min is {self.frame_interval_min!r}, but minutes per frame must be positive. "
                f"Set frame_interval_min in configs/processing_parameters.csv, or leave it blank to "
                f"label frames by index."
            )

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> TrackOverlayExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        from bfs2.config.params_io import get_param

        # Older CSVs may carry retired coloring modes ("class", "custom") that
        # never had a data source; read them as the default rather than failing
        # the whole export.
        color_by = str(params.get("track_color_by", "track_id") or "track_id").strip().lower()
        if color_by not in TRACK_COLOR_MODES:
            color_by = "track_id"
        return cls(
            export_type="Track Overlay Video",
            output_file=output_file,
            project_root=project_root,
            track_fps=_int_param(params, "track_fps", 10),
            track_tail=_int_param(params, "track_tail", 10),
            track_color_by=color_by,
            track_show_ids=get_param(params, "track_show_ids", False),
            export_timestamp=get_param(params, "export_timestamp", False),
            frame_interval_min=_optional_positive_float(params, "frame_interval_min"),
        )


@dataclass
class FeatureHeatmapExportRequest(VisualizationExportRequest):
    """
    Request for the Feature Heatmap export.

    Attributes:
        heatmap_feature: Feature column to paint onto the mask ("" = first numeric)
        heatmap_cmap: Matplotlib colormap name
        heatmap_normalize: Rescale values to the 2nd-98th percentile before colouring
    """

    heatmap_feature: str = ""
    heatmap_cmap: str = "viridis"
    heatmap_normalize: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not self.heatmap_cmap:
            # Not reachable from the CSV: get_param substitutes the default for
            # a blank cell, so only a direct construction can land here. Name
            # that cause rather than sending the user to a CSV cell that cannot
            # produce it.
            raise ValueError(
                "heatmap_cmap is empty, but it must name a matplotlib colormap such as 'viridis'. "
                "This request was constructed with heatmap_cmap=''; pass a colormap name "
                "(from_params already substitutes 'viridis' for a blank CSV cell)."
            )

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> FeatureHeatmapExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        from bfs2.config.params_io import get_param

        return cls(
            export_type="Feature Heatmap",
            output_file=output_file,
            project_root=project_root,
            heatmap_feature=get_param(params, "heatmap_feature", ""),
            heatmap_cmap=get_param(params, "heatmap_cmap", "viridis"),
            heatmap_normalize=get_param(params, "heatmap_normalize", True),
        )


@dataclass
class MontageExportRequest(VisualizationExportRequest):
    """
    Request for the Montage export.

    Attributes:
        montage_cols: Panels per row in the grid
        montage_spacing: Gap in pixels between panels
        montage_type: What the panels are ("timepoints", "z_slices", "channels", "cells")
    """

    montage_cols: int = 4
    montage_spacing: int = 5
    montage_type: str = "timepoints"

    def __post_init__(self):
        super().__post_init__()
        # A mistyped CSV value would otherwise reach the grid math as 0 or
        # negative: (n_panels + n_cols - 1) // n_cols raises ZeroDivisionError,
        # and a negative spacing builds a bad canvas.
        _require_at_least(self, "montage_cols")
        _require_at_least(self, "montage_spacing")
        if self.montage_type not in MONTAGE_TYPES:
            # An unlisted value matches no branch in export_montage, so it
            # collects no panels and the export writes nothing at all.
            raise ValueError(
                f"montage_type is {self.montage_type!r}, but it must be one of "
                f"{', '.join(MONTAGE_TYPES)}. Set montage_type to one of those in "
                f"configs/processing_parameters.csv."
            )

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> MontageExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        from bfs2.config.params_io import get_param

        return cls(
            export_type="Montage",
            output_file=output_file,
            project_root=project_root,
            montage_cols=_int_param(params, "montage_cols", 4),
            montage_spacing=_int_param(params, "montage_spacing", 5),
            montage_type=str(get_param(params, "montage_type", "timepoints")).lower(),
        )


@dataclass
class TimepointSeriesExportRequest(VisualizationExportRequest):
    """
    Request for the Timepoint Series export.

    Attributes:
        series_step: Timepoints to advance between exported frames
        series_num: How many frames to export (0 = all)
    """

    series_step: int = 1
    series_num: int = 0

    def __post_init__(self):
        super().__post_init__()
        # A step below 1 breaks range().
        _require_at_least(self, "series_step")
        _require_at_least(self, "series_num")

    @classmethod
    def from_params(cls, params: dict[str, str], output_file: Path, project_root: Path) -> TimepointSeriesExportRequest:
        """Build the request from a ``processing_parameters.csv`` mapping."""
        return cls(
            export_type="Timepoint Series",
            output_file=output_file,
            project_root=project_root,
            series_step=_int_param(params, "series_step", 1),
            series_num=_int_param(params, "series_num", 0),
        )


@dataclass
class PipelineRequest(BaseRequest):
    """
    Request for full analysis pipeline.

    Runs multiple stages in sequence with optional stage skipping.

    Attributes:
        input_path: Path to input file
        stages: List of stages to run
        preprocess: Preprocessing request (or None to skip)
        segmentation: Segmentation request (or None to skip)
        tracking: Tracking request (or None to skip)
        features: Feature extraction request (or None to skip)
        classification: Classification request (or None to skip)
        plugins: Plugins request (or None to skip)
    """

    input_path: Path | str = field(default_factory=Path)

    # Stages to run (order matters)
    stages: list[str] = field(default_factory=lambda: ["preprocess", "segment", "track", "features"])

    # Stage-specific requests (None = use defaults or skip)
    preprocess: PreprocessRequest | None = None
    segmentation: SegmentationRequest | None = None
    tracking: TrackingRequest | None = None
    features: FeatureRequest | None = None
    classification: ClassificationRequest | None = None
    plugins: PluginsRequest | None = None

    # Pipeline options
    stop_on_error: bool = True
    resume_from_stage: str | None = None

    def __post_init__(self):
        super().__post_init__()
        # Only convert to Path if it's NOT a URL (URLs stay as strings), as
        # PreprocessRequest does. Converting turns "s3://bucket/x.nd2" into
        # "s3:/bucket/x.nd2", which run_pipeline then records in the run manifest
        # and the pipeline log, and no reader can fetch.
        if isinstance(self.input_path, str) and not is_url_path(self.input_path):
            self.input_path = Path(self.input_path)

    def get_stage_request(self, stage: str) -> BaseRequest | None:
        """Get the request for a specific stage."""
        stage_map = {
            "preprocess": self.preprocess,
            "segment": self.segmentation,
            "track": self.tracking,
            "features": self.features,
            "classify": self.classification,
            "plugins": self.plugins,
        }
        return stage_map.get(stage)


#: Per-well readouts of a dose-response run (``bfs2.analytics.dose_response``): a statistic of an
#: object feature (``median``/``mean``/``sum``), the object count, or the fraction of positive objects.
DoseReadout = Literal["median", "mean", "sum", "count", "fraction_positive"]
DOSE_READOUTS: tuple[DoseReadout, ...] = get_args(DoseReadout)

#: How each per-well readout is scaled before fitting, against the vehicle (dose 0 / negcon) wells
#: and, for ``percent_inhibition``, the positive-control wells.
DoseNormalization = Literal["none", "percent_of_vehicle", "percent_inhibition", "robust_z_vehicle"]
DOSE_NORMALIZATIONS: tuple[DoseNormalization, ...] = get_args(DoseNormalization)

#: What makes an object "positive" for the ``fraction_positive`` readout: its class equals a label,
#: a feature passes a fixed threshold, or a feature passes a percentile of the vehicle objects.
PositiveKind = Literal["class", "threshold", "vehicle_percentile"]
POSITIVE_KINDS: tuple[PositiveKind, ...] = get_args(PositiveKind)

#: Aggregation level of the fitted points: one per site (scene) or one per well.
DoseAggregationLevel = Literal["site", "well"]
DOSE_AGGREGATION_LEVELS: tuple[DoseAggregationLevel, ...] = get_args(DoseAggregationLevel)


def _name_tuple(value: str | tuple[object, ...] | list[object]) -> tuple[str, ...]:
    """A tuple of names; a CSV/CLI string is split on commas (``"hill4,hill3"``), not into characters."""
    items = value.split(",") if isinstance(value, str) else value
    return tuple(name for name in (str(v).strip() for v in items) if name)


@dataclass
class DoseResponseRequest(BaseRequest):
    """
    Request for a dose-response analysis (:func:`bfs2.analytics.dose_response.run_dose_response`).

    Objects are aggregated to sites and wells first (fitting individual objects is pseudoreplication),
    normalised against the control wells, then fitted per group with ``bfs2.analytics.curve_fits``.
    The viewer passes its store; a headless caller reads ``feature_table`` (default
    ``<output_dir>/features/features.parquet`` or ``.csv``) joined with the plate map.

    Attributes:
        feature: Object feature the readout summarises (median/mean/sum; default column of threshold rules)
        dose_column: Column holding the concentration (text such as ``"10 uM"`` or numbers)
        dose_unit_column: Column holding the unit of bare numbers (None: ``<dose_column>Unit`` when present)
        dose_unit: Unit of bare numbers when there is no unit column (e.g. ``"uM"``)
        display_unit: Unit the doses are converted to (None: uM, ug/mL or % by unit family)
        group_column: One curve per value of this column (None or ``""``: one curve)
        readout: Per-well statistic: median, mean, sum, count or fraction_positive
        positive_column / positive_kind / positive_value / positive_above: the fraction_positive rule:
            class label, fixed threshold or vehicle percentile on ``positive_column`` (empty column:
            ``predicted_class`` for class rules, ``feature`` otherwise); ``positive_above=False`` counts
            values below the threshold
        aggregation_level: Fitted points per ``site`` or per ``well`` (well needs ``Metadata_Well``)
        normalization: none, percent_of_vehicle, percent_inhibition or robust_z_vehicle
        normalize_per_plate: Normalise each ``Metadata_Plate`` against its own controls
        control_column / negcon_label / poscon_label: Control wells (same defaults as profiling)
        batch_columns: Columns checked for dose/batch confounding
        classes / classes_column: Keep only objects of these classes (empty: all objects)
        models / criterion: Candidate curve models and the selection criterion
        robust ... confidence: Fit options (``bfs2.analytics.curve_fits.FitOptions``); ``include_zero_dose``
            uses the vehicle wells as the zero-dose asymptote of the Hill models
        feature_table: Feature table for a headless run (ignored when a store is passed)
        plate_map: Plate-map CSV (``scene_id`` + ``Metadata_*``) joined onto a headless run's objects
            (None: ``<output_dir>/.data_viewer/plate_map.csv`` when it exists)
        write_outputs: Write ``wells.csv`` and ``fits.csv`` under ``<output_dir>/dose_response/``
    """

    feature: str = ""
    dose_column: str = "Metadata_Concentration"
    dose_unit_column: str | None = None
    dose_unit: str | None = None
    display_unit: str | None = None
    group_column: str | None = "Metadata_Compound"
    readout: DoseReadout = "median"
    positive_column: str = ""
    positive_kind: PositiveKind = "class"
    positive_value: str | float = ""
    positive_above: bool = True
    aggregation_level: DoseAggregationLevel = "well"
    normalization: DoseNormalization = "none"
    normalize_per_plate: bool = True
    control_column: str = "Metadata_control_type"
    negcon_label: str = "negcon"
    poscon_label: str = "poscon"
    batch_columns: tuple[str, ...] = ("Metadata_Plate", "Metadata_Batch", "project")
    classes: tuple[str, ...] = ()
    classes_column: str = "predicted_class"
    models: tuple[str, ...] = ("constant", "hill4", "hill3")
    criterion: Literal["aicc", "bic"] = "aicc"
    robust: bool = False
    weighting: Literal["none", "inverse_variance", "relative", "binomial"] = "none"
    fixed: dict[str, float] = field(default_factory=dict)
    include_zero_dose: bool = True
    ci_method: Literal["wald", "bootstrap"] = "wald"
    n_bootstrap: int = 200
    seed: int = 0
    exclude_outliers: bool = False
    confidence: float = 0.95
    feature_table: Path | None = None
    plate_map: Path | None = None
    write_outputs: bool = True

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.feature_table, str):
            self.feature_table = Path(self.feature_table) if self.feature_table else None
        if isinstance(self.plate_map, str):
            self.plate_map = Path(self.plate_map) if self.plate_map else None
        self.group_column = self.group_column or None
        self.readout = as_literal(str(self.readout), DOSE_READOUTS, field="readout")
        self.positive_kind = as_literal(str(self.positive_kind), POSITIVE_KINDS, field="positive_kind")
        self.aggregation_level = as_literal(
            str(self.aggregation_level), DOSE_AGGREGATION_LEVELS, field="aggregation_level"
        )
        self.normalization = as_literal(str(self.normalization), DOSE_NORMALIZATIONS, field="normalization")
        self.criterion = as_literal(str(self.criterion), ("aicc", "bic"), field="criterion")
        self.weighting = as_literal(
            str(self.weighting), ("none", "inverse_variance", "relative", "binomial"), field="weighting"
        )
        self.ci_method = as_literal(str(self.ci_method), ("wald", "bootstrap"), field="ci_method")
        self.models = _name_tuple(self.models)
        self.batch_columns = _name_tuple(self.batch_columns)
        self.classes = _name_tuple(self.classes)
        if not self.dose_column:
            raise ValueError("dose_column is empty; name the column holding the concentration.")
        if self.normalization == "percent_inhibition" and not self.poscon_label:
            raise ValueError(
                "normalization='percent_inhibition' needs poscon_label (the positive-control label in "
                f"{self.control_column!r}); set it or choose percent_of_vehicle."
            )
        # Models, fit options, units and the readout rule are validated by
        # bfs2.analytics.dose_response.validate_request when the run starts: that module owns those
        # vocabularies, and bfs2.types may not import bfs2.analytics (tach.toml).


# =============================================================================
# Data Viewer contracts: embeddings, QC report, batch correction
# =============================================================================

#: Dimensionality-reduction methods the embedding panel offers. PCA runs in every
#: install; UMAP needs ``umap-learn`` (the ``[analytics]`` extra), PaCMAP the
#: opt-in ``[pacmap]`` extra, and t-SNE uses scikit-learn.
EmbeddingMethod = Literal["pca", "umap", "pacmap", "tsne"]
EMBEDDING_METHODS: tuple[EmbeddingMethod, ...] = get_args(EmbeddingMethod)

#: What one point of an embedding is: an object, a track (per-track medians) or
#: a site/well (per-scene medians).
EmbeddingUnit = Literal["object", "track", "site"]
EMBEDDING_UNITS: tuple[EmbeddingUnit, ...] = get_args(EmbeddingUnit)

#: How missing feature values are handled. ``auto`` keeps columns with at most
#: ``max_nan_frac`` missing, then drops incomplete rows when that loses at most a
#: quarter of them and median-imputes otherwise.
EmbeddingNanPolicy = Literal["auto", "drop_rows", "drop_columns", "impute_median"]
EMBEDDING_NAN_POLICIES: tuple[EmbeddingNanPolicy, ...] = get_args(EmbeddingNanPolicy)

#: Per-column scaling before the embedding: robust z ((x - median) / (1.4826 * MAD)),
#: plain z-score, or none.
EmbeddingScaling = Literal["robust_z", "zscore", "none"]
EMBEDDING_SCALINGS: tuple[EmbeddingScaling, ...] = get_args(EmbeddingScaling)

#: Objects embedded per method: (default cap, hard maximum, or None for no maximum).
#: Measured on a 64-core box (PCA < 2 s at 323k; UMAP 3.2 s at 80k warm; PaCMAP 60 s
#: at 117k; t-SNE 34 s at 30k) and expected 4-8x slower on a laptop. The embedding
#: core samples down to the default when ``max_objects`` is None, and the request
#: refuses anything above the maximum, so one table states both limits.
EMBEDDING_OBJECT_CAPS: dict[EmbeddingMethod, tuple[int, int | None]] = {
    "pca": (1_000_000, None),
    "umap": (100_000, 500_000),
    "pacmap": (50_000, 200_000),
    "tsne": (20_000, 50_000),
}

#: Compartment suffixes the features stage writes (``..._C0_nuclei``, ``..._C1_cell``); ``cyto`` is the
#: label ``batch_processor._derive_compartment_label`` gives a ``*_cyto`` mask folder.
FEATURE_COMPARTMENTS = ("nuclei", "cell", "cyto", "cytoplasm")

#: Feature-level batch corrections (``bfs2.analytics.batch_qc.corrections``). ComBat
#: is the in-house BSD implementation; Harmony is GPL and needs the opt-in
#: ``[harmony]`` extra.
CorrectionMethod = Literal[
    "robust_z",
    "control_robust_z",
    "ratio_median",
    "ratio_control",
    "quantile",
    "combat",
    "sphering",
    "harmony",
]
CORRECTION_METHODS: tuple[CorrectionMethod, ...] = get_args(CorrectionMethod)

#: Corrections defined against negative-control rows, so they need
#: ``control_column`` and ``control_label``.
CONTROL_CORRECTIONS: tuple[CorrectionMethod, ...] = ("control_robust_z", "ratio_control", "sphering")

#: How the QC report fingerprints its input tables: ``fast`` (size, mtime and the
#: first and last MiB), ``full`` (sha256 of the whole file) or ``none``.
QCHashInputs = Literal["fast", "full", "none"]
QC_HASH_INPUTS: tuple[QCHashInputs, ...] = get_args(QCHashInputs)

#: Files the QC report can write. The PDF is printed from the HTML.
QCReportFormat = Literal["html", "json", "csv", "pdf"]
QC_REPORT_FORMATS: tuple[QCReportFormat, ...] = get_args(QCReportFormat)

#: Placeholder in ``batch_columns``/``biology_columns`` asking BFS to choose.
_AUTO = "auto"


def _str_tuple(value: str | tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    """A CSV cell (``"a, b"``), a CLI tuple or a JSON list as a tuple of non-blank names.

    Iterating a bare string would split it into characters, so ``"pca"`` would
    be validated as ``('p', 'c', 'a')``; a string is split on commas instead.
    """
    if value is None:
        return ()
    parts = value.split(",") if isinstance(value, str) else [str(v) for v in value]
    return tuple(part.strip() for part in parts if part.strip())


def _whole_number(value: Any, *, field: str, minimum: int) -> int:
    """``value`` as an int of at least ``minimum``; bools and fractions are refused."""
    # bool is an int in Python, but True is not a neighbour count.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field}={value!r} must be a whole number {minimum} or greater.")
    if value < minimum:
        raise ValueError(f"{field}={value} must be {minimum} or greater.")
    return int(value)


def _real(value: Any, *, field: str) -> float:
    """``value`` as a float; bools, non-numbers and NaN are refused (infinity passes)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or math.isnan(value):
        raise ValueError(f"{field}={value!r} must be a number.")
    return float(value)


def _severity_cutoffs(value: Any, *, field: str) -> tuple[float, float, float]:
    """Three increasing cut-offs in [0, 1] (mild, moderate, severe).

    Every graded metric here (epsilon-squared, unit omega-squared, classifier
    skill) is at most 1, so a cut-off above 1 would leave its grade unreachable
    without saying so.
    """
    try:
        cutoffs = [_real(v, field=field) for v in value]
    except (TypeError, ValueError):
        cutoffs = []  # not a sequence of numbers: report the whole value below
    if len(cutoffs) != 3 or not 0.0 <= cutoffs[0] < cutoffs[1] < cutoffs[2] <= 1.0:
        raise ValueError(
            f"{field}={value!r} must be three increasing cut-offs between 0 and 1 "
            f"(mild, moderate, severe), for example (0.01, 0.06, 0.14)."
        )
    return (cutoffs[0], cutoffs[1], cutoffs[2])


def _project_roots(value: Any, *, request: str) -> list[Path]:
    """One or more absolute, distinct project roots."""
    raw = [value] if isinstance(value, (str, Path)) else list(value)
    roots = [Path(p) for p in raw]
    if not roots:
        raise ValueError(f"{request} needs at least one project root. Pass project_roots=[<project folder>, ...].")
    relative = [str(p) for p in roots if not p.is_absolute()]
    if relative:
        raise ValueError(
            f"{request}.project_roots holds relative paths {relative}. Pass absolute project folders, "
            f"so the result does not depend on the working directory."
        )
    # Path equality is case-insensitive on Windows, which is what "the same folder" means there.
    duplicates = sorted({str(p) for i, p in enumerate(roots) if p in roots[:i]})
    if duplicates:
        raise ValueError(
            f"{request}.project_roots lists {duplicates} more than once; every object would be counted twice. "
            f"Give each project once."
        )
    return roots


def _refuse_features_dir(output_dir: Path, roots: list[Path], *, request: str) -> None:
    """Refuse an output folder inside any project's ``features/``.

    The Data Viewer adopts a table it finds under ``features/`` as the project's
    measurements (``track_data._resolve_features`` prefers parquet there), so a
    cached or batch-corrected table written into it would silently replace them.
    """
    resolved = output_dir.resolve()
    for root in roots:
        features = (root / "features").resolve()
        if resolved.is_relative_to(features):
            raise ValueError(
                f"{request}: output_dir={str(output_dir)!r} is inside {str(features)!r}. The Data Viewer reads "
                f"any table under features/ as the project's measurements, so writing there would replace them. "
                f"Choose an output_dir outside features/."
            )


def _require_control_pair(control_column: str, control_label: str, *, request: str) -> None:
    """Controls are the rows where ``control_column == control_label``: both are needed, or neither."""
    if bool(control_column) != bool(control_label):
        raise ValueError(
            f"{request}: control_column={control_column!r} and control_label={control_label!r} must be set "
            f"together (controls are the rows where control_column equals control_label), or both left empty."
        )


def _require_controls_for(methods: tuple[str, ...], control_column: str, *, field: str) -> None:
    """Refuse a control-based correction when no control rows are defined."""
    needs_controls = [m for m in methods if m in CONTROL_CORRECTIONS]
    if needs_controls and not control_column:
        raise ValueError(
            f"{field} names {needs_controls}, which are computed against negative-control rows, but no "
            f"control_column is set. Set control_column and control_label, or choose a correction that needs "
            f"no controls ({', '.join(m for m in CORRECTION_METHODS if m not in CONTROL_CORRECTIONS)})."
        )


def _batch_columns(value: Any, *, request: str) -> tuple[str, ...]:
    """``("auto",)`` or the columns whose combined value defines a batch."""
    columns = _str_tuple(value)
    if not columns:
        raise ValueError(
            f"{request}.batch_columns is empty. Use ('auto',) to let BFS choose, or name the columns that "
            f"define a batch, e.g. ('Metadata_Instrument', 'Metadata_AcquisitionDate')."
        )
    if _AUTO in columns and len(columns) > 1:
        raise ValueError(
            f"{request}.batch_columns={columns!r} mixes 'auto' with column names. Use ('auto',) alone, "
            f"or list only the columns that define a batch."
        )
    return columns


@dataclass
class EmbeddingRequest(BaseRequest):
    """
    Request for a Data Viewer embedding: a PCA, UMAP, PaCMAP or t-SNE map of objects.

    ``output_dir`` defaults to ``<project_root>/.data_viewer/embeddings``, the
    cache the viewer reuses across sessions; it may never sit inside the
    project's ``features/``.

    Attributes:
        method: ``pca`` (computed automatically), ``umap``, ``pacmap`` or ``tsne``
        unit: One point per ``object``, ``track`` (per-track medians) or ``site`` (per-scene medians)
        scene: Restrict to one scene; None embeds every scene (the whole plate)
        feature_families: The feature-family grammar (``gpu``, ``cp``, ``emb``, ``emb:<model>``, ``all``)
        categories: Feature categories to keep (Intensity, Texture, Zernike, ...); empty keeps all
        channels: Channels to keep (``C0``, ``C1``, ...); empty keeps all
        compartments: Compartments to keep (``nuclei``, ``cell``, ``cytoplasm``); empty keeps all
        exclude_position: Drop centroid, bounding-box and location columns
        nan_policy / max_nan_frac: Missing-value handling (see ``EmbeddingNanPolicy``)
        corr_threshold: Greedy pruning of columns correlated above this |r| (1.0 disables it)
        scaling / clip: Per-column scaling, then clipping to +/- ``clip``
        balance_categories: Weight each column by 1/sqrt(columns in its category), so an
            84-column Zernike block counts like one category
        batch_column: Normalize per value of this column first (None: no per-batch normalization)
        max_objects: Objects to embed; None uses the method's default cap in ``EMBEDDING_OBJECT_CAPS``
        stratify_by: Columns the sample keeps proportional (each stratum keeps a floor of rows)
        filtered_only: Embed only the objects ``filter_spec`` keeps (otherwise filters only grey points)
        filter_spec: The viewer's ``bfs2.analytics.track_data.FilterSpec``. Typed ``Any``
            because ``bfs2.types`` may not import ``bfs2.analytics`` (tach.toml): the
            embedding core imports this request, so the reverse edge would be a cycle.
        n_neighbors / min_dist: UMAP parameters
        perplexity: t-SNE perplexity (the core lowers it to (n - 1) / 3 for small n)
        pca_components: PCA dimensions (also the input of the nonlinear methods)
        deterministic: Seed the nonlinear layout; about 9x slower for UMAP, so off by default
            (results are cached, so a map stays stable when re-viewed)
        seed: Sampling and layout seed
    """

    method: EmbeddingMethod = "pca"
    unit: EmbeddingUnit = "object"
    scene: str | None = None
    feature_families: tuple[str, ...] = ("all",)
    categories: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    compartments: tuple[str, ...] = ()
    exclude_position: bool = True
    nan_policy: EmbeddingNanPolicy = "auto"
    max_nan_frac: float = 0.2
    corr_threshold: float = 0.9
    scaling: EmbeddingScaling = "robust_z"
    clip: float = 5.0
    balance_categories: bool = True
    batch_column: str | None = None
    max_objects: int | None = None
    stratify_by: tuple[str, ...] = ("scene_key",)
    filtered_only: bool = False
    filter_spec: Any = None
    n_neighbors: int = 15
    min_dist: float = 0.1
    perplexity: float = 30.0
    pca_components: int = 50
    deterministic: bool = False
    seed: int = 0

    def __post_init__(self):
        # ``is``, not ``==``: an explicitly passed Path("project") was supplied.
        if self.output_dir is _DEFAULT_OUTPUT_DIR:
            if self.project_root is None:
                raise ValueError(
                    "EmbeddingRequest needs project_root (maps are cached under "
                    "<project_root>/.data_viewer/embeddings) or an absolute output_dir."
                )
            self.output_dir = Path(self.project_root) / ".data_viewer" / "embeddings"
        super().__post_init__()
        if self.project_root is not None:
            _refuse_features_dir(self.output_dir, [self.project_root], request="EmbeddingRequest")

        self.method = as_literal(self.method, EMBEDDING_METHODS, field="method")
        self.unit = as_literal(self.unit, EMBEDDING_UNITS, field="unit")
        self.nan_policy = as_literal(self.nan_policy, EMBEDDING_NAN_POLICIES, field="nan_policy")
        self.scaling = as_literal(self.scaling, EMBEDDING_SCALINGS, field="scaling")
        # A blank CSV cell or widget means "no restriction", the same as None.
        self.scene = self.scene or None
        self.batch_column = self.batch_column or None

        self.feature_families = tuple(validate_feature_families(self.feature_families))
        self.categories = _str_tuple(self.categories)
        self.channels = _str_tuple(self.channels)
        malformed = [c for c in self.channels if not (c[:1] == "C" and c[1:].isascii() and c[1:].isdigit())]
        if malformed:
            raise ValueError(f"channels has {malformed}; name channels as they appear in columns: C0, C1, ...")
        self.compartments = _str_tuple(self.compartments)
        _check_members(self.compartments, FEATURE_COMPARTMENTS, field="compartments")
        self.stratify_by = _str_tuple(self.stratify_by)

        self.max_nan_frac = _real(self.max_nan_frac, field="max_nan_frac")
        if not 0.0 <= self.max_nan_frac <= 1.0:
            raise ValueError(f"max_nan_frac={self.max_nan_frac} is a fraction of rows; use a value from 0 to 1.")
        self.corr_threshold = _real(self.corr_threshold, field="corr_threshold")
        if not 0.0 < self.corr_threshold <= 1.0:
            raise ValueError(
                f"corr_threshold={self.corr_threshold} is an |r| cut-off; use a value above 0 and at most 1 "
                f"(1.0 turns correlation pruning off)."
            )
        self.clip = _real(self.clip, field="clip")
        if self.clip <= 0:
            raise ValueError(f"clip={self.clip} must be positive (scaled values are clipped to +/- clip).")
        self.min_dist = _real(self.min_dist, field="min_dist")
        if not 0.0 <= self.min_dist <= 1.0:
            raise ValueError(f"min_dist={self.min_dist}: UMAP needs 0 <= min_dist <= 1 (its spread).")
        self.perplexity = _real(self.perplexity, field="perplexity")
        if not 0.0 < self.perplexity < math.inf:
            raise ValueError(f"perplexity={self.perplexity} must be a positive, finite number.")
        self.n_neighbors = _whole_number(self.n_neighbors, field="n_neighbors", minimum=2)
        # Two components at least: the map is drawn from the first two.
        self.pca_components = _whole_number(self.pca_components, field="pca_components", minimum=2)
        self.seed = _whole_number(self.seed, field="seed", minimum=0)

        if self.max_objects is not None:
            self.max_objects = _whole_number(self.max_objects, field="max_objects", minimum=1)
            hard_max = EMBEDDING_OBJECT_CAPS[self.method][1]
            if hard_max is not None and self.max_objects > hard_max:
                raise ValueError(
                    f"max_objects={self.max_objects:,} is above the {self.method} limit of {hard_max:,} objects. "
                    f"Lower max_objects, or use PCA, which has no limit."
                )

        if self.filter_spec is not None and (not is_dataclass(self.filter_spec) or isinstance(self.filter_spec, type)):
            raise TypeError(
                f"filter_spec must be a FilterSpec instance (bfs2.analytics.track_data), "
                f"got {type(self.filter_spec).__name__}."
            )
        if self.filtered_only and self.filter_spec is None:
            raise ValueError(
                "filtered_only=True embeds only the objects the viewer's filters keep, but no filter_spec was "
                "given. Pass the viewer's FilterSpec, or set filtered_only=False to embed every object."
            )


@dataclass
class QCReportRequest(BaseRequest):
    """
    Request for a batch-effect QC report over one or more projects (``bfs qc_report``).

    One project gives a per-scene QC; several give a cross-project batch QC.
    The report grades each feature group with effect sizes, never p-values, and
    always prints the cut-offs next to the grade. ``output_dir`` defaults to
    ``<first project root>/qc_reports`` and may never sit inside a
    project's ``features/``; the inputs are only read.

    Attributes:
        project_roots: One or more absolute project folders
        chain: Preprocessing chain of the features table to read in every project
            (e.g. ``BROffsetCorrected_Crop``); empty picks each project's main table.
            Projects measured on different chains are a processing batch by
            construction, so the report flags them.
        predictions_name: Classifier run whose ``predicted_class`` is used; empty picks the newest
        batch_columns: Columns whose combined value defines a batch, or ``("auto",)``:
            harvested instrument + acquisition date when present, else one batch per
            project, and per scene for a single project
        batch_map: CSV of ``project,batch`` grouping projects into batches (use with ``("auto",)``)
        biology_columns: Columns holding the biology a correction must keep (treatment,
            ``predicted_class``); ``("auto",)`` picks them, ``()`` turns the confounding check off
        control_column / control_label: Negative-control rows, both or neither
        unit_column: Unit for unit-level statistics (scene or well medians)
        bridge_column: Column whose values imaged in two or more batches are bridges, the
            only evidence that separates a technical shift from a biological one
        feature_families: The feature-family grammar (``gpu``, ``cp``, ``emb``, ``emb:<model>``, ``all``)
        max_cells_per_batch: Seeded per-batch sample for cell-level and multivariate metrics
        eps2_thresholds: Kruskal-Wallis epsilon-squared cut-offs (mild, moderate, severe)
        unit_omega2_thresholds: Unit-level omega-squared cut-offs
        classifier_skill_thresholds: Chance-rescaled batch-classifier skill cut-offs
        embedding_methods: Maps drawn in the report (``EMBEDDING_METHODS``); a method whose
            package is missing becomes a skipped section with its reason
        candidate_corrections: Corrections tried on the QC sample and re-scored before one is
            recommended (``CORRECTION_METHODS``); empty recommends without trying any
        run_classifier_gap: Score classifier transfer between batches when annotations allow
        hash_inputs: How input tables are fingerprinted in the provenance section
        formats: Files to write (``html``, ``json``, ``csv``, ``pdf``; the PDF needs the HTML)
        seed: Sampling seed
        title: Report title; empty derives one from the projects
    """

    project_roots: list[Path] = field(default_factory=list)
    chain: str = ""
    predictions_name: str = ""
    batch_columns: tuple[str, ...] = (_AUTO,)
    batch_map: Path | None = None
    biology_columns: tuple[str, ...] = (_AUTO,)
    control_column: str = ""
    control_label: str = ""
    unit_column: str = "scene_key"
    bridge_column: str = "Metadata_Well"
    feature_families: tuple[str, ...] = ("all",)
    max_cells_per_batch: int = 3000
    eps2_thresholds: tuple[float, float, float] = (0.01, 0.06, 0.14)
    unit_omega2_thresholds: tuple[float, float, float] = (0.10, 0.25, 0.50)
    classifier_skill_thresholds: tuple[float, float, float] = (0.10, 0.30, 0.60)
    embedding_methods: tuple[str, ...] = ("pca",)
    candidate_corrections: tuple[str, ...] = ("robust_z", "ratio_median", "quantile", "combat")
    run_classifier_gap: bool = True
    hash_inputs: QCHashInputs = "fast"
    formats: tuple[str, ...] = ("html", "json", "csv")
    seed: int = 0
    title: str = ""

    def __post_init__(self):
        self.project_roots = _project_roots(self.project_roots, request="QCReportRequest")
        if self.output_dir is _DEFAULT_OUTPUT_DIR:
            self.output_dir = self.project_roots[0] / "qc_reports"
        super().__post_init__()
        _refuse_features_dir(self.output_dir, self.project_roots, request="QCReportRequest")

        if isinstance(self.batch_map, str):
            self.batch_map = Path(self.batch_map) if self.batch_map else None
        self.batch_columns = _batch_columns(self.batch_columns, request="QCReportRequest")
        if self.batch_map is not None and self.batch_columns != (_AUTO,):
            raise ValueError(
                f"QCReportRequest: batch_map={str(self.batch_map)!r} and batch_columns={self.batch_columns!r} "
                f"both define the batch. Give one: the map with batch_columns=('auto',), or the columns alone."
            )
        self.biology_columns = _str_tuple(self.biology_columns)
        if _AUTO in self.biology_columns and len(self.biology_columns) > 1:
            raise ValueError(
                f"QCReportRequest.biology_columns={self.biology_columns!r} mixes 'auto' with column names. "
                f"Use ('auto',) alone, list the biology columns, or () for none."
            )
        _require_control_pair(self.control_column, self.control_label, request="QCReportRequest")

        self.feature_families = tuple(validate_feature_families(self.feature_families))
        self.embedding_methods = _str_tuple(self.embedding_methods)
        _check_members(self.embedding_methods, EMBEDDING_METHODS, field="embedding_methods")
        self.candidate_corrections = _str_tuple(self.candidate_corrections)
        _check_members(self.candidate_corrections, CORRECTION_METHODS, field="candidate_corrections")
        _require_controls_for(self.candidate_corrections, self.control_column, field="candidate_corrections")

        self.formats = _str_tuple(self.formats)
        _check_members(self.formats, QC_REPORT_FORMATS, field="formats")
        if not self.formats:
            raise ValueError("formats is empty, so the report would write nothing. Use any of html, json, csv, pdf.")
        if "pdf" in self.formats and "html" not in self.formats:
            raise ValueError(f"formats={self.formats!r}: the PDF is printed from the HTML report, so add 'html'.")
        self.hash_inputs = as_literal(self.hash_inputs, QC_HASH_INPUTS, field="hash_inputs")

        self.eps2_thresholds = _severity_cutoffs(self.eps2_thresholds, field="eps2_thresholds")
        self.unit_omega2_thresholds = _severity_cutoffs(self.unit_omega2_thresholds, field="unit_omega2_thresholds")
        self.classifier_skill_thresholds = _severity_cutoffs(
            self.classifier_skill_thresholds, field="classifier_skill_thresholds"
        )
        # Below ~100 cells a batch's effect sizes and 5-fold classifier are noise.
        self.max_cells_per_batch = _whole_number(self.max_cells_per_batch, field="max_cells_per_batch", minimum=100)
        self.seed = _whole_number(self.seed, field="seed", minimum=0)


@dataclass
class BatchCorrectionRequest(BaseRequest):
    """
    Request to write a batch-corrected copy of the features of one or more projects
    (``bfs batch_correct``).

    The corrected table is for the Data Viewer and the QC report only.
    ``output_dir`` defaults to
    ``~/.bfs2/data_viewer/workspaces/<workspace>/batch_corrected`` and may never
    sit inside a project's ``features/``, where the viewer would read the
    corrected table as the raw measurements. Each run writes its own
    ``<timestamp>_<method>/`` folder there with a provenance file.

    Attributes:
        project_roots: One or more absolute project folders
        method: The correction (``CORRECTION_METHODS``)
        chain: Preprocessing chain of the features table to read; empty picks each project's main table
        predictions_name: Classifier run whose ``predicted_class`` is available as a covariate
        batch_columns: Columns whose combined value defines a batch, or ``("auto",)`` (see QCReportRequest)
        batch_map: CSV of ``project,batch`` (use with ``("auto",)``)
        feature_families: Feature columns to correct (the feature-family grammar)
        group: Correct only this QC feature group (e.g. ``intensity:C0``); empty corrects every column
        exclude_columns: Columns left uncorrected (e.g. the zero-inflated ones a recommendation names)
        control_column / control_label: Negative-control rows; required by ``CONTROL_CORRECTIONS``
        covariates: Biology columns ComBat protects; only ``combat`` takes them
        reference_batch: Batch the others are matched to; empty lets the method choose
        workspace: Viewer workspace whose folder holds the default output_dir
    """

    project_roots: list[Path] = field(default_factory=list)
    method: CorrectionMethod = "robust_z"
    chain: str = ""
    predictions_name: str = ""
    batch_columns: tuple[str, ...] = (_AUTO,)
    batch_map: Path | None = None
    feature_families: tuple[str, ...] = ("all",)
    group: str = ""
    exclude_columns: tuple[str, ...] = ()
    control_column: str = ""
    control_label: str = ""
    covariates: tuple[str, ...] = ()
    reference_batch: str = ""
    workspace: str = "default"

    def __post_init__(self):
        self.project_roots = _project_roots(self.project_roots, request="BatchCorrectionRequest")
        if not self.workspace or self.workspace in (".", "..") or Path(self.workspace).name != self.workspace:
            raise ValueError(
                f"workspace={self.workspace!r} must be a plain folder name (no slashes), e.g. 'default' or "
                f"'laser_power_set'."
            )
        if self.output_dir is _DEFAULT_OUTPUT_DIR:
            self.output_dir = Path.home() / ".bfs2" / "data_viewer" / "workspaces" / self.workspace / "batch_corrected"
        super().__post_init__()
        _refuse_features_dir(self.output_dir, self.project_roots, request="BatchCorrectionRequest")

        self.method = as_literal(self.method, CORRECTION_METHODS, field="method")
        if isinstance(self.batch_map, str):
            self.batch_map = Path(self.batch_map) if self.batch_map else None
        self.batch_columns = _batch_columns(self.batch_columns, request="BatchCorrectionRequest")
        if self.batch_map is not None and self.batch_columns != (_AUTO,):
            raise ValueError(
                f"BatchCorrectionRequest: batch_map={str(self.batch_map)!r} and "
                f"batch_columns={self.batch_columns!r} both define the batch. Give one: the map with "
                f"batch_columns=('auto',), or the columns alone."
            )
        self.feature_families = tuple(validate_feature_families(self.feature_families))
        _require_control_pair(self.control_column, self.control_label, request="BatchCorrectionRequest")
        _require_controls_for((self.method,), self.control_column, field="method")
        self.covariates = _str_tuple(self.covariates)
        self.exclude_columns = _str_tuple(self.exclude_columns)
        if self.covariates and self.method != "combat":
            raise ValueError(
                f"covariates={self.covariates!r} are protected only by ComBat, but method={self.method!r}. "
                f"Use method='combat', or drop the covariates."
            )


__all__ += [
    "EmbeddingRequest",
    "QCReportRequest",
    "BatchCorrectionRequest",
]
