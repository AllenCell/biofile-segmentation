"""
Pre-configured parameter sets for common use cases.
"""

from .parameter_schema import BFS2Configuration


def get_config_40x_widefield_h2b() -> BFS2Configuration:
    """
    Standard config for 40x widefield H2B-GFP imaging.

    Use case: Nuclear tracking in 3D organoids/spheroids.
    Voxel size: 0.16 µm XY, 0.5 µm Z
    """
    config = BFS2Configuration.from_defaults("standard")

    # Input
    config.input.voxel_size_xy_um = 0.16
    config.input.voxel_size_z_um = 0.5

    # Segmentation
    config.segmentation.anisotropy = 2.0  # 0.5/0.16 ≈ 3.1, but 2.0 works well
    config.segmentation.seg_method = "3d"
    config.segmentation.flow_threshold = 0.4
    config.segmentation.seg_enable_merged = True

    # Tracking
    config.tracking.z_scale = 3.125  # 0.5/0.16
    config.tracking.max_z_step = 6.0
    config.tracking.global_window = 6

    return config


def get_config_lattice_isotropic_h2b() -> BFS2Configuration:
    """Lattice light-sheet H2B config with isotropic voxels.

    Use case: nuclear tracking + automated lineage trees in 3D organoids/lumenoids
    imaged on a lattice light-sheet (near-isotropic sampling).
    Voxel size: ~0.145 µm isotropic (XY == Z), so ``z_scale = 1.0``.

    Tracking defaults were re-measured 2026-09 on AICS61 H2B (200 tp, denoised +
    3d_flows + cpdino, 5.16 min measured cadence) and scored against the number of
    divisions implied by the object count rather than the track count. The optimum
    is a SMALL radius — 9.5 µm — and zero size/motion weighting; the earlier r80
    values came from the pre-denoise 2d_stitched pipeline and measured harmful or
    inert here. Measured p95 per-frame nuclear motion on this data is 2.83 µm, so
    9.5 µm is ~3x the real motion. A dataset with a faster cadence or a more motile
    line will need more; re-measure rather than assuming this transfers.

    This factory sets the schema-representable subset of the tuned preset
    (``search_radius``, ``max_jump_factor``, ``z_scale``, ``max_z_step``,
    ``dist_weight_in_cost``, ``global_window``). The remaining validated knobs —
    ``size_weight`` (0.0), ``motion_weight`` (0.0), ``min_overlap_fraction``
    (0.03) — are CSV-level parameters with no dedicated ``TrackingParameters``
    field, so the **authoritative, complete** lattice default is the ``"lattice"``
    entry in :data:`bfs2.tracking.auto_tuner.TRACKING_PROFILES`; prefer it to
    reproduce the exact validated run.
    """
    config = get_config_40x_widefield_h2b()

    voxel_um = 0.145
    config.input.voxel_size_xy_um = voxel_um
    config.input.voxel_size_z_um = voxel_um  # isotropic

    # Segmentation: isotropic, so anisotropy = 1.0
    config.segmentation.anisotropy = 1.0

    # Tracking — re-measured 2026-09 (see TRACKING_PROFILES["lattice"] for the full
    # per-parameter evidence). search_radius is in PIXELS; 9.5 µm / 0.145 ≈ 66.
    config.tracking.z_scale = 1.0  # isotropic: voxel_z_um / voxel_xy_um == 1
    config.tracking.max_z_step = 10.0
    config.tracking.search_radius = round(9.5 / voxel_um)  # 9.5 µm ≈ 66 px
    config.tracking.max_jump_factor = 1.8
    config.tracking.dist_weight_in_cost = 0.03
    config.tracking.global_window = 5

    return config


def get_config_fast_2d() -> BFS2Configuration:
    """
    Fast 2D processing (slice-by-slice).

    Use case: Quick preview, 2D epithelia.
    """
    config = BFS2Configuration.from_defaults("fast")

    # Minimal preprocessing
    config.denoise.enable_denoise = False
    config.attenuation.enable_z_correction = False
    config.bleach.enable_time_correction = False

    # 2D segmentation
    config.segmentation.seg_method = "2d_stitch"
    config.segmentation.seg_enable_merged = False
    config.segmentation.seg_roi_enable = False

    # Fast tracking
    config.tracking.tracking_method = "overlap"
    config.tracking.global_window = 0  # Local only

    return config


def get_config_dual_channel() -> BFS2Configuration:
    """
    Dual-channel config (nuclear + cytoplasmic).

    Use case: H2B + CAAX, simultaneous nuclear and cyto tracking.
    """
    config = get_config_40x_widefield_h2b()

    # Enable both channels
    config.input.channels = [0, 1]
    config.input.channel_names = ["H2B", "CAAX"]

    # Enable cytoplasm segmentation
    config.segmentation.cyto_seg_enable = True
    config.segmentation.cyto_channels = "0,1"
    config.segmentation.cyto_filter_by_nuclei = True

    # Measure both channels
    config.features.measure_channels = [0, 1]

    return config


def get_config_high_quality() -> BFS2Configuration:
    """
    High-quality processing (all corrections, full metrics).

    Use case: Publication-quality analysis.
    """
    config = get_config_40x_widefield_h2b()

    # Full preprocessing
    config.denoise.enable_denoise = True
    config.black_ref.enable_black_ref = True
    config.attenuation.enable_z_correction = True
    config.bleach.enable_time_correction = True

    # Best segmentation
    config.segmentation.seg_method = "3d"
    config.segmentation.flow_threshold = 0.3  # More stringent
    config.segmentation.seg_enable_merged = True
    config.segmentation.seg_merge_3dflow_smooth = 1.5

    # Global tracking
    config.tracking.global_window = 8
    config.tracking.post_filter = True

    # Full feature set
    config.features.gpu_metrics = ["voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"]

    return config
