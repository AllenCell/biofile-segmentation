"""
Complete parameter schema for BFS 2.0 pipeline.
Every parameter from every script, fully typed and documented.

Usage:
    config = BFS2Configuration.from_defaults()
    config.segmentation.nuclei_seg_model = "my_model.pth"
    config.to_csv("processing_parameters.csv")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

# ============================================================================
# INPUT/OUTPUT PARAMETERS
# ============================================================================


@dataclass
class InputParameters:
    """
    Input data parameters.
    Supports by default: ND2, CZI, OME-TIFF, TIFF, TIFF folders, OME-Zarr and
    DeltaVision. Via opt-in extras: Leica LIF, Slidebook and the Bio-Formats
    family. See bfs2/io/formats.py for the authoritative list.
    """

    # Primary input
    input_path: str = ""  # Single file or directory
    # 'auto', 'tiff_folder', or a bfs2.io.formats.detect_file_type() value:
    # 'nd2', 'czi', 'ome_tiff', 'tiff', 'ome_zarr', 'zarr', 'lif', 'dv',
    # 'sldy', 'bioformats'. detect_file_type also returns 'unknown' for
    # unrecognised paths; that is a detector sentinel, not a valid setting.
    # Informational either way: nothing dispatches on this value.
    input_type: str = "auto"

    # ND2 reader mode
    nd2_reader_mode: str = "nd2_direct"  # 'auto' (bioio for local), 'nd2_direct' (faster)

    # For directory inputs (TIFF folders)
    raw_pattern: str | None = None  # e.g., "pos_{p}_C{c}_T{t:03d}.tif"

    # TIFF-folder scene parsing (used by bfs2.io.tiff_folder)
    tiff_scene_layout: Literal["auto", "single_scene", "flat_multi_scene", "subdir_per_scene"] = "auto"
    tiff_filename_regex: str | None = None  # None ⇒ tiff_folder.DEFAULT_REGEX_PRESETS default

    # Scene/Position selection (for multi-scene files like ND2)
    scene: str | int | None = None  # Scene name or index (None = current/first)

    # Timepoint selection
    timepoint_range: str = "all"  # "all", "1-10", "1,3,5-10", etc.
    start_timepoint: int | None = None  # Alternative: explicit start
    end_timepoint: int | None = None  # Alternative: explicit end

    # Channel selection
    channels: list[int] = field(default_factory=lambda: [0])  # [0], [0,1], etc.
    channel_names: list[str] | None = None  # ['EGFP', 'mCherry'], optional

    # Physical dimensions — must be supplied via params CSV, GUI widget,
    # CLI flag, or read from image metadata. Silent defaults were removed
    # because they corrupt Cellpose anisotropy and tracking z_scale while
    # making the pipeline appear to succeed. Route reads through
    # bfs2.config.voxel_sampling.resolve_voxel_sampling().
    voxel_size_xy_um: float | None = None
    voxel_size_z_um: float | None = None

    # Output
    output_base_dir: str = "output"  # Base output directory
    project_name: str | None = None  # Subdirectory name (auto-generated if None)


# ============================================================================
# PREPROCESSING STAGE 1: DENOISING (Cellpose 3 environment)
# ============================================================================


@dataclass
class DenoiseParameters:
    """
    Denoising parameters.
    Runs in separate Cellpose 3 environment via subprocess.
    """

    enable_denoise: bool = True

    # Normalization mode
    denoise_mode: Literal["none", "percentile", "minmax"] = "percentile"
    denoise_p_low: float = 1.0
    denoise_p_high: float = 99.0

    # Channel to denoise (typically nuclear channel)
    denoise_channel: int = 0

    # Denoising strength
    denoise_max: float = 2.0  # Max intensity cap before denoising

    # Sequential rescale (for very dim images)
    denoise_sequential_rescale: bool = False
    denoise_p99_target: float = 20000.0  # Target P99 after rescale

    # Subprocess environment
    cellpose3_env: str = "cp3_env"  # Conda/venv name with Cellpose 3

    # Output naming
    denoise_output_suffix: str = "_denoised"

    # Save pipeline (network-share friendly tunables)
    denoise_compression: Literal["zstd", "zlib", "none"] = "zstd"
    denoise_save_queue_depth: int = 0  # 0 = auto (file_workers * 2)
    # In-flight task depth = GPU slots + prefetch buffer. Threads beyond the
    # GPU slots pre-read and rescale upcoming timepoints so a ready volume is
    # always queued when a slot frees (keeps the GPU from idling on imread).
    # 0 = auto (gpu_slots + 4). Raise on fast storage + ample RAM to deepen
    # prefetch; each in-flight task holds one Z-stack in host RAM.
    denoise_max_inflight: int = 0  # 0 = auto (gpu_slots + 4)

    # Multi-GPU dispatch. False uses a single subprocess with the fair slot
    # queue across both GPUs (workaround for the per-GPU-subprocess stall
    # where one GPU stays idle).
    denoise_force_device_sharding: bool = True

    # Subprocess watchdog. A denoise subprocess is killed only after this many
    # seconds of zero new completed timepoints (a genuine hang) — never just
    # because a large 3D volume is slow to evaluate. `denoise_max_runtime_s` is
    # an optional absolute wall-clock ceiling (0 = disabled).
    denoise_stall_timeout_s: float = 1800.0
    denoise_max_runtime_s: float = 0.0

    # Estimated VRAM per concurrent model slot, used by the autotuner to drop
    # gpu_slots_per_device when the device can't hold that many models at once.
    # A second slot overlaps GPU eval of one model with the inter-timepoint I/O
    # of the other (keeps the GPU from idling between evals), so slots are kept
    # unless free VRAM actually can't support them.
    denoise_vram_per_slot_gb: float = 8.0

    # Inference perf knobs (validate per-dataset before flipping defaults).
    # cudnn.benchmark=True pays a one-time ~50s autotune on Blackwell first
    # inference but each subsequent call is materially faster.
    denoise_cudnn_benchmark: bool = True
    denoise_use_bfloat16: bool = False
    denoise_compile_model: bool = False
    # ONNX→TensorRT engine for the denoise net (cached .plan, built once). Takes
    # priority over denoise_compile_model and, unlike torch.compile, needs no
    # Triton — so it is the accelerator that actually works on Windows.
    denoise_use_tensorrt: bool = True
    # Optional override for the .plan cache location. Default (empty):
    # $BFS2_TRT_CACHE_DIR/denoise when set (the Docker image sets it), else the
    # Cellpose model dir (<cellpose_models>/<model>_trt), shared across datasets.
    # That model dir honors the CELLPOSE_LOCAL_MODELS_PATH env var (it is not
    # always a fixed ~/.cellpose/models).
    denoise_trt_cache_dir: str = ""

    # Cross-project denoise normalisation (bfs2.preprocessing.denoise_profile): profile plates,
    # match each to a reference, write its const_ch recast. See the registry rows for each value.
    denoise_profile_scope: Literal["filelist", "scenes", "projects"] = "filelist"
    denoise_profile_scenes: str = ""
    denoise_profile_project_roots: str = ""
    denoise_profile_reference: str = ""
    denoise_profile_anchor: Literal["percentile", "control"] = "percentile"
    denoise_profile_anchor_pct: float = 99.0
    denoise_profile_control_scenes: str = ""
    denoise_profile_timepoints: str = "first"
    denoise_profile_json: str = ""
    # Dynamic recast on a baseline: none keeps the per-stack dynamic recast.
    denoise_dynamic_baseline: Literal["none", "selfcal", "constant"] = "none"
    denoise_dynamic_max_adjust: float = 0.10
    denoise_dynamic_smoothing: float = 0.3


# ============================================================================
# PREPROCESSING STAGE 2: BLACK REFERENCE SUBTRACTION
# ============================================================================


@dataclass
class BlackReferenceParameters:
    """
    Black reference (dark frame) subtraction parameters.
    From: black_ref_subtract_zstacks.py
    """

    enable_black_ref: bool = False

    # Black reference file paths
    black_ref_dir: str | None = None  # Directory containing black refs
    black_ref_488: str | None = None  # Path to 488nm black ref
    black_ref_640: str | None = None  # Path to 640nm black ref

    # If black ref is 3D stack, median project it
    black_ref_median_project_if_3d: bool = True

    # Processing
    black_ref_workers: int = 8
    black_ref_overwrite: bool = False

    # Output options
    black_ref_compression: str = "zlib"
    black_ref_compression_level: int = 6
    black_ref_predictor: int = 2
    black_ref_bigtiff: bool = True


# ============================================================================
# PREPROCESSING STAGE 3: Z ATTENUATION CORRECTION
# ============================================================================


@dataclass
class AttenuationParameters:
    """
    Z attenuation (depth-dependent intensity loss) correction.
    From: z_norm_timebleach_gpu_cursor_v7.2...py
    """

    enable_z_correction: bool = True

    # Fitting model
    z_model: Literal["exp", "linear", "auto"] = "exp"

    # Gain limits
    max_gain: float = 10.0  # Maximum intensity boost factor

    # Processing
    z_chunk: int = 32  # Z-slices per chunk for GPU processing
    z_apply_chunk: int = 16  # Chunk size for applying correction

    # Fitting strategy
    z_fit_auto: str = "max_hi"  # 'max_hi', 'median', 'mean'
    z_boost_min_auto: str = "fit_start"  # Where to start boosting

    # Prepass options (for fitting)
    prepass_fast: bool = True
    xy_stride: int = 16  # XY sampling stride for fast prepass
    nz_samples: int = 5  # Number of Z samples for prepass
    full_xy_stride: int = 2  # Full-resolution XY stride

    # Target intensity
    target_percentile: float = 60.0  # Target percentile for normalization

    # Boost mode (apply gain only, don't normalize)
    boost_only_z: bool = True

    # Memory options
    stream_write: bool = False  # Stream output to disk
    read_memmap: bool = True  # Memory-map input files

    # Output options
    save_fits: bool = True  # Save fit parameters
    save_z_fits: bool = True  # Save per-timepoint Z fits
    save_plots: bool = True  # Save diagnostic plots


# ============================================================================
# PREPROCESSING STAGE 4: TIME BLEACH CORRECTION
# ============================================================================


@dataclass
class BleachParameters:
    """
    Time-dependent photobleaching correction.
    From: z_norm_timebleach_gpu_cursor_v7.2...py
    """

    enable_time_correction: bool = True

    # Fitting model — values match the widget options and the runtime
    # strings accepted by _run_z_normalization (z_attenuation.py).
    time_model: Literal["exp", "ma", "auto", "none"] = "auto"

    # Auto-detection parameters
    time_edge_trim: int = 3  # Exclude first/last N timepoints from fit
    time_auto_exp_margin: float = 0.98  # Exponential vs linear threshold

    # Boost mode: True only boosts (legacy), False also attenuates,
    # "auto" picks True for falling stats_model (photobleach) and False
    # for rising/mixed series. Matches the selectbox in pages/preprocessing
    # and the runtime resolver _resolve_boost_only_t.
    boost_only_t: bool | Literal["auto"] = "auto"

    # Reuse previous fits (for batch processing)
    reuse_time_params: str | None = None  # Path to time_model_params.csv
    reuse_time_series: str | None = None  # Path to time_model_series.csv


# ============================================================================
# PREPROCESSING STAGE 5: 3D BOUNDING BOX CROP (ROI DETECTION)
# ============================================================================


@dataclass
class CropParameters:
    """
    3D bounding box crop / ROI detection parameters for preprocessing.
    Used to crop volumes to region of interest before processing.
    """

    # Enable/disable crop
    crop_enabled: bool = False

    # Crop percentage (% of detected ROI to keep)
    crop_percentage: int = 115

    # Crop mode
    crop_xy_only: bool = True  # Only crop XY, keep full Z

    # GPU acceleration
    crop_use_gpu: bool = True

    # ROI detection settings
    crop_roi_channel: int = 0  # Channel to use for ROI detection
    crop_min_component_pct: float = 5.0  # Min component size (% of image)

    # Zero-padding removal
    crop_remove_zero_padding: bool = False

    # Timepoint selection for ROI detection
    crop_use_specific_timepoint: bool = False
    crop_timepoint: int = 0

    # Threshold mode for ROI detection
    crop_threshold_mode: str = "Auto (robust)"  # "Auto (robust)", "Percentile", "Manual"
    crop_threshold_percentile: float = 97.0  # Used if mode is "Percentile"
    crop_threshold_manual: float = 150.0  # Used if mode is "Manual"

    def to_legacy_dict(self) -> dict[str, str]:
        """Stringified dict for ``calculate_test_crop_coords`` consumption.

        That function reads every value via ``str(roi_params.get(key, default)).lower()``
        and friends, so booleans must round-trip as ``"true"``/``"false"`` rather than
        Python ``True``/``False`` (which would still work, but explicit is safer).
        """
        from dataclasses import asdict

        out: dict[str, str] = {}
        for key, value in asdict(self).items():
            if isinstance(value, bool):
                out[key] = "true" if value else "false"
            else:
                out[key] = str(value)
        return out


# ============================================================================
# PREPROCESSING STAGE 6: BEAD CHANNEL ALIGNMENT (POST-DENOISE)
# ============================================================================


@dataclass
class AlignParameters:
    """Post-denoise bead channel-alignment parameters for preprocessing.

    Warps the moving FL channels (e.g. 488) onto the shared reference/brightfield
    using the per-barcode transforms computed by ``bfs2/tools/align_channels.py`` and
    saved to the canonical ``configs/channel_alignment.json``.
    """

    # Enable/disable the post-denoise align stage
    align_enabled: bool = False

    # Per-barcode transforms JSON (canonical filename, relative to project root)
    align_transform_path: str = "configs/channel_alignment.json"

    # Transform model fit from the bead stack: "affine" (full 3D, also corrects rotation/scale/
    # shear) or "translation" (rigid only). Affine is the default; on per-scene cropped stacks its
    # matrix is rebased by each scene's crop origin.
    align_transform_kind: str = "affine"

    # Channel names sharing the reference camera — never warped (they are co-registered by
    # construction). Empty = auto-derive from the channel-role table.
    align_ref_camera_channels: str = ""

    # Which reference-camera channel is the fixed volume the fit registers against. Must be a
    # fluorescence channel (beads are point sources there). Empty = auto-derive.
    align_ref_channel: str = ""

    # Interpolation order for the warp (1 = linear)
    align_interp_order: int = 1

    # Crop all channels to their common valid FOV after warping (no zero rim)
    align_edge_crop: bool = True

    # Propagate the edge-crop to the other preprocessing outputs (Raw, BROffsetCorrected,
    # AttenuationCorrected, LabelFree, ...) so every preprocessing output shares the same dims
    align_crop_siblings: bool = True


# ============================================================================
# SEGMENTATION PARAMETERS
# ============================================================================


@dataclass
class SegmentationParameters:
    """
    Cellpose 3D segmentation with merge detection.
    From: run_cellpose_custom_model...v18Final.py
    """

    # ===== Structure Segmentation (Nellie / MegaSeg / SubCellSeg) =====
    seg_structure_enable: bool = False
    # Engine selector: "nellie" (Frangi/organelle), "megaseg" (CytoDL semantic) or "subcellseg" (SubCellSeg semantic).
    seg_structure_model: str = "nellie"
    # MegaSeg (CytoDL DynUNet) structure segmentation
    megaseg_model_path: str = "models/megaseg"
    megaseg_threshold: float = 0.5
    megaseg_overlap: float = 0.25
    megaseg_sw_batch_size: int = 1
    megaseg_roi_size: str = ""
    # SubCellSeg (fixed DynUNet, released weights) structure segmentation
    subcellseg_model_path: str = "models/subcellseg"
    subcellseg_threshold: float = 0.5
    subcellseg_overlap: float = 0.3
    subcellseg_sw_batch_size: int = 4
    seg_structure_channels: str = ""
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
    # ===== Models =====
    nuclei_seg_model: str = ""  # Path to Cellpose model (REQUIRED)
    cyto_seg_model: str | None = None  # Optional cytoplasm model

    # ===== Cellpose Core Settings =====
    diameter: float | None = None  # Expected diameter (None = auto-detect)
    flow_threshold: float = 0.0
    cellprob_threshold: float = 0.0
    anisotropy: float = 2.0  # Z/XY anisotropy ratio
    stitch_threshold: float = 0.3  # For 2D+stitch method

    # ===== Method =====
    seg_method: Literal["3d", "2d_stitch"] = "3d"

    # ===== Channel & Processing =====
    seg_channel: int = 0  # Which channel to segment (0-based)
    seg_workers: int = 6  # CPU workers for parallel processing
    seg_downsample: float = 1.0  # Downsample factor (1.0 = no downsampling)
    seg_gpu: bool = True  # Use GPU for Cellpose

    # ===== Normalization (before Cellpose) =====
    seg_normalize: bool = False
    seg_norm_percentile_low: float = 1.0
    seg_norm_percentile_high: float = 95.0
    seg_smooth_radius: float = 2.0  # Gaussian smoothing
    seg_sharpen_radius: float = 0.0  # Sharpening (0 = off)

    # ===== ROI Detection (crop around tissue) =====
    seg_roi_enable: bool = True
    seg_gpu_roi: bool = True
    seg_roi_padding: tuple[int, int, int] = (1, 1, 1)  # Z, Y, X padding
    seg_roi_min_size: int = 100  # Min voxels for ROI
    seg_roi_threshold_method: str = "otsu"  # 'otsu', 'triangle', 'manual'
    seg_roi_manual_threshold: float | None = None
    seg_roi_top_include: int = 0  # Include top N slices unconditionally
    seg_roi_temporal: bool = False  # Use temporal ROI (multi-timepoint)
    seg_roi_window: int = 5  # Temporal window size

    # ===== ROI Modal Stretch (removes camera offset for better thresholding) =====
    seg_roi_modal_stretch: bool = True  # Enable modal contrast stretch
    seg_roi_modal_stretch_high_pct: float = 99.9  # High percentile for stretch

    # ===== Merge Detection & Resegmentation =====
    seg_enable_merged: bool = True

    # Volume threshold
    seg_merge_vol_thr: float = 2.5  # Merged if volume > threshold × median

    # Z-profile peak detection
    seg_merge_z_peaks: bool = True
    seg_merge_score_thr: float = 0.5  # Peak score threshold
    seg_merge_sigma: float = 1.0  # Gaussian smoothing for Z profile
    seg_merge_peak_height: float = 0.3  # Min peak height (fraction of max)
    seg_merge_peak_prom: float = 0.2  # Min prominence
    seg_merge_peak_dist: int = 3  # Min distance between peaks (slices)

    # Re-segmentation settings
    seg_merge_padding: tuple[int, int, int] = (1, 1, 1)  # Padding around merged nucleus
    seg_merge_min_overlap: float = 0.5  # Min overlap to keep split nucleus

    # 3D flows parameters for re-segmentation
    seg_merge_3dflow_smooth: float = 1.5  # Smoothing for 3D flows
    seg_merge_norm_low: float = 1.0  # Percentile normalization
    seg_merge_norm_high: float = 95.0

    # ===== Post-filtering =====
    seg_object_filter: bool = False
    seg_min_z_slices: int = 3  # Min Z slices for valid nucleus
    seg_min_volume: int = 50  # Min volume (voxels)
    seg_gpu_filter: bool = True  # Use GPU for filtering

    # ===== Output Options =====
    seg_save_merged_nuclei: bool = True  # Save images of merged nuclei
    seg_async_io: bool = True  # Async I/O for faster throughput
    seg_use_bfloat16: bool = False  # bf16 PyTorch weights; off so PyTorch and TensorRT runs give the same masks

    # ===== Model Compilation (Performance) =====
    seg_use_tensorrt: bool = True  # TensorRT optimization (~1.5-2x speedup, requires torch-tensorrt)
    seg_tensorrt_exact: bool = False  # dino engines as fp32 + fp16 attention: PyTorch-identical counts, slower
    seg_generate_performance_report: bool = False  # Generate timing report CSV after segmentation

    # ===== Bounded-memory segmentation (opt-in, exact; bfs2/segmentation/memfix.py) =====
    seg_memfix: str = ""  # comma-separated: pct, lean, input, read, alloc, upsample, band, block, block_cuda, ooc
    seg_band_ram_gb: float | None = None  # band: GiB per block; None = a quarter of the available RAM
    seg_band_dir: str = ""  # band: where a disk-backed yf lives ("" = automatic, "ram" = in RAM)
    seg_ooc_ram_gb: float | None = None  # ooc: GiB for buffers; None = a quarter of available RAM, >= 16
    seg_ooc_dir: str = ""  # ooc: scratch directory ("" = automatic: a local disk with room)
    # Cellpose 3-D flows tiles: "cellpose" (make_tiles) or "anchored" (absolute lattice)
    seg_tile_grid: str = "anchored"
    seg_tile_grid_halo: bool = False  # anchored only: ROI + halo over real context (crop-independent masks)

    # ===== Cytoplasm Segmentation (Optional) =====
    cyto_seg_enable: bool = False
    cyto_channels: str = "0,1"  # Two channels for cyto (nuc, membrane)
    cyto_filter_by_nuclei: bool = False  # Filter cyto by nuclear masks
    cyto_roi_padding: tuple[int, int, int] = (2, 2, 2)


# ============================================================================
# TRACKING PARAMETERS
# ============================================================================


@dataclass
class TrackingParameters:
    """
    3D nucleus tracking with IoU bipartite matching.
    From: track_pre_segmented_masks_gpu_optimized_async_9.py
    """

    # ===== Input Selection =====
    track_masks_folder: str | None = None  # Path to masks folder (e.g., "segmented/FixedOffsetCorrected_3d_flows")
    track_input_source: str = "Raw_Denoised_2d_stitched"  # Legacy: folder name for backwards compatibility

    # ===== Core Tracking =====
    search_radius: float | Literal["auto"] = "auto"  # Max search distance (pixels)
    tracking_method: Literal["overlap", "legacy"] = "overlap"

    # ===== Cost Function =====
    cost_weights: list[float] = field(default_factory=lambda: [0.7, 0.2, 0.1])  # [distance, area, shape]
    dist_weight_in_cost: float = 0.03  # Distance term weight in IoU cost

    # ===== Global Optimization =====
    global_window: int = 6  # Sliding window size (0 = local matching only)
    solver_time_limit: float = 0.1  # CP-SAT time limit (seconds)

    # ===== Plausibility Gates =====
    max_jump_factor: float = 1.8  # Max displacement per frame (× avg diameter)
    max_z_step: float | None = 6.0  # Max Z-index change per frame
    # Must be set explicitly (= voxel_z_um / voxel_xy_um). Silent default removed
    # because incorrect z_scale silently corrupts tracking results.
    z_scale: float | None = None

    # ===== Gap Closing =====
    enable_gap_closing: bool = True
    max_gap_length: int = 3  # Max frames to bridge

    # ===== Mitosis Detection =====
    enable_mitosis: bool = True
    mitosis_cost_threshold: float = 0.7  # Max cost for mitosis link
    mitosis_volume_percentile: float = 25.0  # Volume percentile threshold for condensation
    daughter_max_distance_factor: float = 2.0  # Max daughter distance (× avg diameter)
    daughter_volume_ratio_max: float = 2.5  # Max volume ratio between daughters
    min_track_length_for_mitosis: int = 5  # Min track frames before mitosis can be detected

    # ===== Pre-tracking Volume Filter =====
    min_volume_um3: float = 0.0  # Min nucleus volume in µm³ (0 = no filter)

    # ===== Mitosis Validation =====
    max_daughter_parent_ratio: float = 0.80  # Max daughter/parent volume ratio
    min_daughter_track_length: int = 2  # Min frames for daughter track to survive cleanup

    # ===== Post-processing: Outlier Step Splitting =====
    split_on_outlier_step: bool = False
    outlier_k_sigma: float = 4.0  # Threshold for outlier detection (std devs)

    # ===== Post-processing: Track Filtering =====
    post_filter: bool = False
    post_filter_batch_size: int = 1000
    post_filter_min_track_len: int = 3  # Min length for late tracks
    post_filter_early_tp: int = 10  # Timepoints ≤ this get lenient filtering
    post_filter_max_dpf: float = 30.0  # Max displacement per frame (pixels)
    post_filter_max_total: float = 150.0  # Max total displacement
    post_filter_max_area_cv: float = 0.5  # Max area coefficient of variation
    post_filter_max_disp_cv: float = 2.5  # Max displacement CV

    # ===== Post-processing: Phenotype-Based Track Splitting =====
    phenotype_split: bool = False  # Enable phenotype-based track splitting
    phenotype_split_predictions: str = ""  # Path to predictions CSV (auto-detected from classify stage)
    phenotype_split_transitions: str = ""  # Transitions that trigger splits (e.g. "mitotic:interphase")
    phenotype_split_confidence: float = 0.5  # Minimum prediction confidence for splitting

    # ===== Performance =====
    max_workers: int = 4  # Parallel position processing
    async_io: bool = True
    io_workers: int = 2
    # Out-of-core tracking: frames held as object tables, read a z-slab at a time (same result).
    track_ooc: bool = False
    track_ooc_ram_gb: float = 8.0  # host memory for the slabs in flight

    # ===== Output =====
    save_tracking_data: bool = True
    save_tracking_csv: bool = True
    save_tracking_visualization: bool = False
    min_track_length: int = 2  # Min length to save

    # ===== Debugging =====
    debug_mode: bool = False
    verbose_logging: bool = True
    # When True, the tracker writes a per-link `track_link_diagnostics.parquet`
    # (the verbatim cost matrix it solved + chosen assignment) alongside the
    # tracked masks, which the lineage-QC export prefers over its post-hoc
    # reconstruction. Off by default; no behavior change to tracking when off.
    track_dump_diagnostics: bool = False

    # Continuation-relabel merge (post-tracking cleanup): collapse single-child track
    # relabels the division detector emits (fragmentation) back into one track. Only clean
    # relabels are merged (small gap, volume ratio near 1, child close to parent); ratio~0.5
    # half-divisions are left alone so real mitoses are preserved. Off by default.
    track_merge_continuations: bool = False
    track_continuation_max_gap: int = 2  # max frame gap between parent end and child start
    track_continuation_ratio_lo: float = 0.7  # min child/parent volume ratio to treat as relabel
    track_continuation_ratio_hi: float = 1.4  # max child/parent volume ratio to treat as relabel
    track_continuation_max_dist_um: float = 15.0  # max parent-child centroid distance (um)


# ============================================================================
# FEATURE EXTRACTION PARAMETERS
# ============================================================================


@dataclass
class FeatureExtractionParameters:
    """
    GPU-accelerated feature extraction from masks.
    Includes both custom GPU metrics and CellProfiler measurements via cp_measure.
    """

    # ===== GPU Metrics to Compute =====
    gpu_metrics: list[str] = field(default_factory=lambda: ["voxels", "int_mean"])
    # Options: 'voxels', 'int_mean', 'int_std', 'min', 'max', 'centroid', 'bbox'

    # ===== Normalization (usually 'none' to preserve raw intensities) =====
    norm: Literal["none", "percentile", "minmax"] = "none"
    p_low: float = 1.0
    p_high: float = 99.0

    # ===== Channels to Measure =====
    measure_channels: list[int] = field(default_factory=lambda: [0])

    # ===== Performance =====
    workers: int = 8
    gpu_slots: int = 4  # Max concurrent GPU operations
    channels_threads: int = 1  # Threads for multi-channel per timepoint
    prefetch: int = 16  # Prefetch queue size
    free_gpu_between_tp: bool = False  # Free GPU memory between timepoints

    # ===== Memory Management =====
    mem_budget_gb: float | None = None  # Auto-detect if None

    # ===== Output =====
    features_output_file: str = "features.csv"
    features_append: bool = False  # Append to existing CSV

    # ===== CellProfiler Measurements (cp_measure) =====
    # Core measurements (Type 1: 1 image + 1 mask)
    cp_enable_intensity: bool = False  # Intensity statistics
    cp_enable_sizeshape: bool = False  # Size and shape morphology
    cp_enable_texture: bool = False  # Haralick texture features
    cp_enable_granularity: bool = False  # Granular spectrum
    cp_enable_radial_distribution: bool = False  # Radial intensity bins
    cp_enable_radial_zernikes: bool = False  # Zernike intensity distribution
    cp_enable_zernike: bool = False  # Zernike shape descriptors
    cp_enable_ferret: bool = False  # Feret diameter

    # Colocalization measurements (Type 2: 2 images + 1 mask)
    cp_enable_pearson: bool = False  # Pearson correlation
    cp_enable_manders: bool = False  # Manders coefficients
    cp_enable_costes: bool = False  # Costes correlation
    cp_enable_rwc: bool = False  # Rank-weighted colocalization
    cp_enable_coloc_overlap: bool = False  # Overlap coefficient and K1/K2

    # Multi-mask measurements (Type 3: 2 masks)
    cp_enable_overlap: bool = False  # Object overlap metrics
    cp_enable_neighbors: bool = False  # Neighbor relationships

    # CellProfiler channel configuration
    cp_intensity_channel: int = 0  # Primary channel for measurements
    cp_second_channel: int = 1  # Second channel for colocalization

    # CellProfiler mask configuration
    cp_primary_mask: str = "tracked"  # 'tracked', 'nuclei', 'cytoplasm'
    cp_secondary_mask: str = "cytoplasm"  # For multi-mask measurements

    # Texture parameters
    cp_texture_scale: int = 3  # Distance scale (pixels)
    cp_texture_gray_levels: int = 256  # Gray level quantization

    # Granularity parameters
    cp_granularity_subsample: float = 0.25  # Subsampling factor
    cp_granularity_image_sample: float = 0.25  # Background subsampling
    cp_granularity_element_size: int = 10  # Structuring element radius
    cp_granularity_spectrum_length: int = 16  # Number of bins

    # Radial distribution parameters
    cp_radial_scaled: bool = True  # Scale bins to object size
    cp_radial_bin_count: int = 4  # Number of radial bins
    cp_radial_max_radius: int = 100  # Max radius (unscaled mode)

    # Zernike parameters
    cp_zernike_degree: int = 9  # Maximum Zernike degree
    cp_zernike_3d_mode: str = "projections"  # "projections" or "full3d"

    # Colocalization parameters
    cp_coloc_threshold: int = 15  # Threshold percentile

    # Size/shape parameters
    cp_sizeshape_advanced: bool = True  # Calculate moment-based features
    cp_sizeshape_new_features: bool = True  # Include non-CP4 features
    # Emit the 192 moment/inertia features the CPU path always returns. Off by
    # default because they roughly triple the size/shape cost; ON is what makes
    # the GPU and CPU feature sets identical (#654).
    cp_enable_sizeshape_moments: bool = False

    # ===== Plate metadata (bfs2.io.plate_metadata) =====
    feat_plate_metadata_csv: str = ""  # Site table: scene_id -> Metadata_Source/Batch/Plate/Well/Site
    feat_plate_annotations: str = ""  # Per-well perturbation table joined on plate + well
    feat_plate_annotation_columns: str = ""  # Annotation columns to carry (empty = all)
    feat_write_batch_metadata: bool = False  # features/batch_metadata.csv for batch QC (bfs2.io.batch_metadata)

    # --- embeddings (W5): bfs2.features.embeddings ---
    emb_enabled: bool = False
    emb_model_dir: str = "models/embeddings"
    emb_models: str = ""  # Comma-separated model names (empty = every model in emb_model_dir)
    emb_level: str = "fov"  # fov | object
    emb_batch_size: int = 64
    emb_crop_size: int = 0  # Object-level crop size (0 = the model's own)
    emb_channel_order: str = ""  # Channel indices fed to the model (empty = 0..n-1)
    # --- end embeddings (W5) ---


# ============================================================================
# VISUALIZATION PARAMETERS
# ============================================================================


@dataclass
class VisualizationParameters:
    """
    Napari 3D visualization parameters.
    From: view_tracked_nuclei_magicgui...py
    """

    enable_visualization: bool = False

    # ===== Display =====
    colormap: str = "gray"
    contrast_limits: tuple[float, float] | None = None  # Auto if None

    # ===== 3D Rendering =====
    rendering: Literal["mip", "translucent", "iso", "attenuated_mip"] = "mip"
    blending: Literal["opaque", "translucent", "additive"] = "additive"

    # ===== Tracks =====
    track_tail_length: int = 10
    track_tail_width: int = 2
    track_head_length: int = 0

    # ===== Dask/Performance =====
    enable_caching: bool = False  # Dask caching
    preload_frames: int = 0  # Number of frames to preload (0 = fully lazy)


# ============================================================================
# CLASSIFICATION PARAMETERS
# ============================================================================


# --- profiling (W6)
@dataclass
class ProfilingParameters:
    """Cell Painting profiling: aggregation, batch correction, retrieval metrics, 2-D maps."""

    prof_feature_table: str = ""
    prof_feature_families: str = "all"
    prof_aggregation_level: str = "well"
    prof_aggregation_statistic: str = "median"
    prof_corrections: str = "mad"
    prof_feature_selection: bool = True
    prof_batch_column: str = "Metadata_Batch"
    prof_control_column: str = "Metadata_control_type"
    prof_control_label: str = "negcon"
    prof_perturbation_column: str = "Metadata_broad_sample"
    prof_annotation_column: str = "Metadata_paper_target"
    prof_tasks: str = "PNSB,PNSBW,NSCB"
    prof_null_size: int = 100_000
    prof_fdr_threshold: float = 0.05
    prof_map_thresholds: str = "0.25,0.5,0.75,0.95"
    prof_engine: str = "dense"
    prof_embedding_methods: str = "umap,tsne"
    prof_seed: int = 0


@dataclass
class QCReportParameters:
    """Batch-effect QC report (``bfs qc_report``): batch definition, sampling, rubric, outputs."""

    qc_chain: str = ""
    qc_predictions_name: str = ""
    qc_batch_columns: str = "auto"
    qc_batch_map: str = ""
    qc_biology_columns: str = "auto"
    qc_control_column: str = ""
    qc_control_label: str = ""
    qc_unit_column: str = "scene_key"
    qc_bridge_column: str = "Metadata_Well"
    qc_feature_families: str = "all"
    qc_max_cells_per_batch: int = 3000
    qc_eps2_thresholds: str = "0.01,0.06,0.14"
    qc_unit_omega2_thresholds: str = "0.1,0.25,0.5"
    qc_classifier_skill_thresholds: str = "0.1,0.3,0.6"
    qc_embedding_methods: str = "pca"
    qc_candidate_corrections: str = "robust_z,ratio_median,quantile,combat"
    qc_run_classifier_gap: bool = True
    qc_hash_inputs: str = "fast"
    qc_report_formats: str = "html,json,csv"
    qc_seed: int = 0
    qc_title: str = ""


@dataclass
class ClassificationParameters:
    """Classification parameters for cell state / mitotic stage prediction."""

    # Core classifier settings
    cls_model_type: str = "random_forest"
    cls_cv_folds: int = 5
    cls_normalize: str = "standard"  # standard, minmax, none
    cls_custom_classes: str = ""
    cls_use_top_features: bool = False
    cls_n_top_features: int = 50
    # Semicolon-separated, so one CSV cell records exactly which projects a
    # pooled model was built from.
    cls_pool_project_roots: str = ""
    cls_pool_search_dir: str = ""
    cls_use_balanced_weights: bool = False
    cls_min_samples_leaf: int = 1
    cls_compare_leaf_sizes: bool = False
    cls_min_confidence: float = 0.5
    # Union of gpu / cp / emb / emb:<model> a classifier trains on; blank = every feature column.
    cls_feature_families: str = ""

    # Classifier benchmark (Classify page, Benchmark tab)
    cls_bench_feature_sets: str = "gpu+cp,gpu,cp"
    cls_bench_extra_tables: str = ""
    cls_bench_gold_model: str = ""
    cls_bench_model_type: str = "random_forest"
    cls_bench_folds: int = 5
    cls_bench_repeats: int = 5
    cls_bench_seed: int = 0
    cls_bench_merge_classes: str = ""
    cls_bench_output_dir: str = "reports/classifier_benchmark"

    # Annotation settings
    cls_template_source: str = "Mitotic Stages (Default)"
    cls_annotation_save_name: str = "annotations"
    cls_ann_add_timestamp: bool = True
    cls_ann_file_mode: str = "New annotation file"
    cls_ann_existing_file: str = ""

    # File paths
    cls_model_file: str = ""
    cls_features_file: str = ""
    cls_annotations_file: str = ""
    cls_annotation_image_sources: str = ""
    cls_annotation_mask_sources: str = ""


# ============================================================================
# PLUGINS PARAMETERS
# ============================================================================


@dataclass
class PluginsParameters:
    """Plugins stage parameters.

    Per-plugin widget values are stored separately under
    ``plugin_<plugin_id>_<widget_key>`` keys (managed by the plugin classes
    themselves). This dataclass owns only the stage-level selection.
    """

    plugin_selected: str = ""  # comma-separated plugin names to run


# ============================================================================
# POSTPROCESSING PARAMETERS
# ============================================================================


@dataclass
class PostprocessParameters:
    """Postprocessing parameters for OME-Zarr conversion, network copy, and manifest generation."""

    # Manifest settings
    post_manifest: bool = True
    post_manifest_params: bool = True
    post_manifest_metadata: bool = True
    post_manifest_provenance: bool = True
    post_manifest_checksums: bool = False
    post_manifest_format: str = "yaml"  # json, yaml, csv
    post_manifest_output: str = ""
    post_manifest_name: str = ""

    # OME-Zarr export
    post_zarr_export: bool = True
    post_zarr_chunk: str = "auto"  # auto, 64, 128, 256, 512
    post_zarr_compression: str = "blosc"  # blosc, zlib, none
    post_zarr_pyramid: int = 4
    post_export_raw: bool = True
    post_export_preprocessed: bool = True
    post_export_masks: bool = True

    # Conversion settings
    post_xy_chunk: int = 1024
    post_z_chunk: int = 8
    post_clevel: int = 1  # Compression level 0-5
    post_threads: int = 8
    post_workers: int = 4
    post_zarr_format: int = 2  # Zarr format version (2 or 3)
    post_output_dir_name: str = "ZarrOut"

    # Network copy
    post_network_base: str = ""
    post_copy_workers: int = 8
    post_overwrite: bool = False

    # Folder filters
    post_include_image_folders: bool = True
    post_include_mask_folders: bool = True
    post_include_image_zarrs: bool = True
    post_include_mask_zarrs: bool = True


@dataclass
class AnalyticsParameters:
    """Analytics catalog and training-set parameters."""

    analytics_catalog_dir: str = ""  # empty -> resolve via env / ~/.bfs2/catalog
    analytics_auto_register: bool = True
    analytics_default_union_mode: Literal["all", "by_name", "intersect"] = "by_name"


# ============================================================================
# COMPLETE CONFIGURATION
# ============================================================================


@dataclass
class BFS2Configuration:
    """
    Complete BFS 2.0 pipeline configuration.
    Contains all parameters for all stages.
    """

    # ===== Metadata =====
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    bfs2_version: str = "2.0.0"
    pipeline_stages_run: list[str] = field(default_factory=list)

    # ===== User Info (Optional) =====
    user: str | None = None
    notes: str | None = None

    # ===== All Stage Parameters =====
    input: InputParameters = field(default_factory=InputParameters)
    denoise: DenoiseParameters = field(default_factory=DenoiseParameters)
    black_ref: BlackReferenceParameters = field(default_factory=BlackReferenceParameters)
    attenuation: AttenuationParameters = field(default_factory=AttenuationParameters)
    bleach: BleachParameters = field(default_factory=BleachParameters)
    crop: CropParameters = field(default_factory=CropParameters)
    align: AlignParameters = field(default_factory=AlignParameters)
    segmentation: SegmentationParameters = field(default_factory=SegmentationParameters)
    tracking: TrackingParameters = field(default_factory=TrackingParameters)
    features: FeatureExtractionParameters = field(default_factory=FeatureExtractionParameters)
    visualization: VisualizationParameters = field(default_factory=VisualizationParameters)
    classification: ClassificationParameters = field(default_factory=ClassificationParameters)
    profiling: ProfilingParameters = field(default_factory=ProfilingParameters)  # W6
    qc: QCReportParameters = field(default_factory=QCReportParameters)
    plugins: PluginsParameters = field(default_factory=PluginsParameters)
    postprocess: PostprocessParameters = field(default_factory=PostprocessParameters)
    analytics: AnalyticsParameters = field(default_factory=AnalyticsParameters)

    @classmethod
    def from_defaults(cls, config_name: str = "standard") -> BFS2Configuration:
        """
        Create configuration from named preset.

        Parameters
        ----------
        config_name : str
            'standard', 'high_quality', 'fast', 'minimal'
        """
        config = cls()

        if config_name == "high_quality":
            # High quality settings
            config.segmentation.seg_method = "3d"
            config.segmentation.flow_threshold = 0.3
            config.segmentation.seg_enable_merged = True
            config.tracking.global_window = 8
            config.features.gpu_metrics = ["voxels", "int_mean", "int_std", "centroid", "bbox"]

        elif config_name == "fast":
            # Fast processing settings
            config.denoise.enable_denoise = False
            config.attenuation.enable_z_correction = False
            config.bleach.enable_time_correction = False
            config.segmentation.seg_method = "2d_stitch"
            config.segmentation.seg_enable_merged = False
            config.tracking.global_window = 0  # Local matching only
            config.features.gpu_metrics = ["voxels", "int_mean"]

        elif config_name == "minimal":
            # Minimal processing (segmentation + tracking only)
            config.denoise.enable_denoise = False
            config.black_ref.enable_black_ref = False
            config.attenuation.enable_z_correction = False
            config.bleach.enable_time_correction = False
            config.segmentation.seg_roi_enable = False
            config.segmentation.seg_enable_merged = False

        return config

    def validate(self) -> list[str]:
        """
        Validate configuration and return list of errors/warnings.

        Returns
        -------
        List[str]
            List of validation messages (empty = valid)
        """
        messages = []

        # Check required fields
        if not self.input.input_path:
            messages.append("ERROR: input.input_path is required")

        if not self.segmentation.nuclei_seg_model:
            messages.append("ERROR: segmentation.nuclei_seg_model is required")

        # Check path existence
        if self.input.input_path and not Path(self.input.input_path).exists():
            messages.append(f"WARNING: input_path does not exist: {self.input.input_path}")

        if self.segmentation.nuclei_seg_model and not Path(self.segmentation.nuclei_seg_model).exists():
            messages.append(f"WARNING: nuclei_seg_model does not exist: {self.segmentation.nuclei_seg_model}")

        # Check logical constraints
        if self.tracking.max_z_step is not None and self.tracking.max_z_step < 1:
            messages.append("WARNING: tracking.max_z_step should be >= 1")

        if self.segmentation.seg_method not in ["3d", "2d_stitch"]:
            messages.append(f"ERROR: Invalid seg_method: {self.segmentation.seg_method}")

        if not 0.0 <= self.tracking.phenotype_split_confidence <= 1.0:
            messages.append(
                f"ERROR: tracking.phenotype_split_confidence={self.tracking.phenotype_split_confidence} is out of range. "
                "Set a value between 0.0 and 1.0 inclusive."
            )

        valid_union_modes = {"all", "by_name", "intersect"}
        if self.analytics.analytics_default_union_mode not in valid_union_modes:
            messages.append(
                f"ERROR: analytics.analytics_default_union_mode={self.analytics.analytics_default_union_mode!r} "
                f"is invalid. Set it to one of: {sorted(valid_union_modes)}."
            )

        valid_denoise_compression = {"zstd", "zlib", "none"}
        if self.denoise.denoise_compression not in valid_denoise_compression:
            messages.append(
                f"ERROR: denoise.denoise_compression={self.denoise.denoise_compression!r} is invalid. "
                f"Set it to one of: {sorted(valid_denoise_compression)}."
            )
        # bool is a subclass of int in Python, so isinstance(True, int) is True —
        # exclude it explicitly so True/False don't pass the numeric guard.
        if (
            not isinstance(self.denoise.denoise_save_queue_depth, int)
            or isinstance(self.denoise.denoise_save_queue_depth, bool)
            or self.denoise.denoise_save_queue_depth < 0
        ):
            messages.append(
                f"ERROR: denoise.denoise_save_queue_depth={self.denoise.denoise_save_queue_depth!r} is invalid. "
                "Set it to an integer >= 0 (0 = auto: file_workers * 2)."
            )
        if (
            not isinstance(self.denoise.denoise_max_inflight, int)
            or isinstance(self.denoise.denoise_max_inflight, bool)
            or self.denoise.denoise_max_inflight < 0
        ):
            messages.append(
                f"ERROR: denoise.denoise_max_inflight={self.denoise.denoise_max_inflight!r} is invalid. "
                "Set it to an integer >= 0 (0 = auto: gpu_slots + 2)."
            )
        if isinstance(self.denoise.denoise_stall_timeout_s, bool) or self.denoise.denoise_stall_timeout_s <= 0:
            messages.append(
                f"ERROR: denoise.denoise_stall_timeout_s={self.denoise.denoise_stall_timeout_s!r} is invalid. "
                "Set it to a number > 0 (seconds of no progress before a subprocess is treated as hung)."
            )
        if isinstance(self.denoise.denoise_max_runtime_s, bool) or self.denoise.denoise_max_runtime_s < 0:
            messages.append(
                f"ERROR: denoise.denoise_max_runtime_s={self.denoise.denoise_max_runtime_s!r} is invalid. "
                "Set it to a number >= 0 (0 = disabled; otherwise an absolute wall-clock ceiling in seconds)."
            )
        if isinstance(self.denoise.denoise_vram_per_slot_gb, bool) or self.denoise.denoise_vram_per_slot_gb <= 0:
            messages.append(
                f"ERROR: denoise.denoise_vram_per_slot_gb={self.denoise.denoise_vram_per_slot_gb!r} is invalid. "
                "Set it to a number > 0 (estimated GB of VRAM per concurrent model slot)."
            )

        return messages


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================


def create_default_config(preset: str = "standard") -> BFS2Configuration:
    """Create a default configuration with sensible presets."""
    return BFS2Configuration.from_defaults(preset)


def validate_config(config: BFS2Configuration) -> bool:
    """
    Validate configuration and print errors.

    Returns
    -------
    bool
        True if valid, False otherwise
    """
    messages = config.validate()

    if not messages:
        print("Configuration is valid")
        return True

    print("Configuration validation:")
    for msg in messages:
        print(f"  {msg}")

    errors = [m for m in messages if m.startswith("ERROR")]
    return len(errors) == 0
