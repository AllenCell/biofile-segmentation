"""Unit tests for bfs2.config.parameter_schema module.

Tests cover:
- BFS2Configuration creation and defaults
- Configuration presets (standard, high_quality, fast, minimal)
- Configuration validation
- Individual parameter dataclasses
- Convenience functions
"""

from dataclasses import fields

import pytest

from bfs2.config.parameter_schema import (
    AlignParameters,
    AttenuationParameters,
    BFS2Configuration,
    BlackReferenceParameters,
    BleachParameters,
    CropParameters,
    DenoiseParameters,
    FeatureExtractionParameters,
    InputParameters,
    SegmentationParameters,
    TrackingParameters,
    VisualizationParameters,
    create_default_config,
    validate_config,
)

# ============================================================================
# InputParameters Tests
# ============================================================================


class TestInputParameters:
    """Tests for InputParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        """Test default values for InputParameters."""
        params = InputParameters()
        assert params.input_path == ""
        assert params.input_type == "auto"
        assert params.raw_pattern is None
        assert params.scene is None
        assert params.timepoint_range == "all"
        assert params.channels == [0]
        # Voxel sampling defaults removed — must be supplied via params CSV,
        # GUI widget, CLI flag, or image metadata. See bfs2.config.voxel_sampling.
        assert params.voxel_size_xy_um is None
        assert params.voxel_size_z_um is None
        assert params.output_base_dir == "output"

    @pytest.mark.unit
    def test_custom_values(self):
        """Test custom values for InputParameters."""
        params = InputParameters(
            input_path="/data/experiment.nd2",
            input_type="nd2",
            scene=2,
            channels=[0, 1],
            voxel_size_xy_um=0.163,
        )
        assert params.input_path == "/data/experiment.nd2"
        assert params.input_type == "nd2"
        assert params.scene == 2
        assert params.channels == [0, 1]
        assert params.voxel_size_xy_um == 0.163


# ============================================================================
# DenoiseParameters Tests
# ============================================================================


class TestDenoiseParameters:
    """Tests for DenoiseParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        """Test default values for DenoiseParameters."""
        params = DenoiseParameters()
        assert params.enable_denoise is True
        assert params.denoise_mode == "percentile"
        assert params.denoise_p_low == 1.0
        assert params.denoise_p_high == 99.0
        assert params.denoise_channel == 0
        assert params.denoise_max == 2.0

    @pytest.mark.unit
    def test_custom_values(self):
        """Test custom values for DenoiseParameters."""
        params = DenoiseParameters(
            enable_denoise=False,
            denoise_mode="minmax",
            denoise_channel=1,
        )
        assert params.enable_denoise is False
        assert params.denoise_mode == "minmax"
        assert params.denoise_channel == 1

    @pytest.mark.unit
    def test_perf_defaults(self):
        """Performance/dispatch flags default to safe, observable values."""
        params = DenoiseParameters()
        assert params.denoise_compression == "zstd"
        assert params.denoise_save_queue_depth == 0  # 0 = auto
        assert params.denoise_max_inflight == 0  # 0 = auto
        assert params.denoise_force_device_sharding is True
        assert params.denoise_cudnn_benchmark is True
        assert params.denoise_use_bfloat16 is False
        assert params.denoise_compile_model is False
        assert params.denoise_stall_timeout_s == 1800.0
        assert params.denoise_max_runtime_s == 0.0  # 0 = disabled
        assert params.denoise_vram_per_slot_gb == 8.0

    @pytest.mark.unit
    def test_perf_custom_values(self):
        """Performance flags accept overrides."""
        params = DenoiseParameters(
            denoise_compression="none",
            denoise_save_queue_depth=32,
            denoise_max_inflight=12,
            denoise_force_device_sharding=False,
            denoise_cudnn_benchmark=False,
            denoise_use_bfloat16=True,
            denoise_compile_model=True,
        )
        assert params.denoise_compression == "none"
        assert params.denoise_save_queue_depth == 32
        assert params.denoise_max_inflight == 12
        assert params.denoise_force_device_sharding is False
        assert params.denoise_cudnn_benchmark is False
        assert params.denoise_use_bfloat16 is True
        assert params.denoise_compile_model is True


# ============================================================================
# CropParameters Tests
# ============================================================================


class TestCropParameters:
    """Tests for CropParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        params = CropParameters()
        assert params.crop_enabled is False
        assert params.crop_percentage == 115
        assert params.crop_xy_only is True
        assert params.crop_use_gpu is True
        assert params.crop_roi_channel == 0
        assert params.crop_threshold_mode == "Auto (robust)"

    @pytest.mark.unit
    def test_to_legacy_dict_stringifies_bools(self):
        params = CropParameters(crop_enabled=True, crop_xy_only=False, crop_use_gpu=False)
        d = params.to_legacy_dict()
        assert d["crop_enabled"] == "true"
        assert d["crop_xy_only"] == "false"
        assert d["crop_use_gpu"] == "false"

    @pytest.mark.unit
    def test_to_legacy_dict_keeps_numeric_values_as_strings(self):
        params = CropParameters(crop_percentage=33, crop_min_component_pct=2.5)
        d = params.to_legacy_dict()
        assert d["crop_percentage"] == "33"
        assert d["crop_min_component_pct"] == "2.5"

    @pytest.mark.unit
    def test_to_legacy_dict_includes_all_dataclass_fields(self):
        params = CropParameters()
        d = params.to_legacy_dict()
        # Sanity-check a few keys consumed by calculate_test_crop_coords.
        for key in (
            "crop_enabled",
            "crop_percentage",
            "crop_xy_only",
            "crop_use_gpu",
            "crop_roi_channel",
            "crop_min_component_pct",
            "crop_threshold_mode",
            "crop_threshold_percentile",
            "crop_threshold_manual",
        ):
            assert key in d


# ============================================================================
# AlignParameters Tests
# ============================================================================


class TestAlignParameters:
    """Tests for AlignParameters dataclass (post-denoise bead channel alignment)."""

    @pytest.mark.unit
    def test_default_values(self):
        params = AlignParameters()
        assert params.align_enabled is False
        assert params.align_transform_path == "configs/channel_alignment.json"
        assert params.align_interp_order == 1
        assert params.align_edge_crop is True
        # Affine is the default transform: it corrects rotation/scale/shear, and on cropped stacks
        # its matrix is rebased per scene. Translation stays selectable.
        assert params.align_transform_kind == "affine"
        assert params.align_crop_siblings is True
        # Blank = auto-derive the reference camera from the role table; set per dataset otherwise.
        assert params.align_ref_camera_channels == ""
        assert params.align_ref_channel == ""

    @pytest.mark.unit
    def test_registered_on_bfs2_configuration(self):
        config = BFS2Configuration()
        assert isinstance(config.align, AlignParameters)
        assert config.align.align_enabled is False

    @pytest.mark.unit
    def test_default_params_carries_align_rows(self):
        """Headless bfs batch reads DEFAULT_PARAMS, so the align rows must be present."""
        from bfs2.config._default_params import DEFAULT_PARAMS

        rows = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
        assert rows["align_enabled"] == "False"
        assert rows["align_transform_path"] == "configs/channel_alignment.json"
        assert rows["align_interp_order"] == "1"
        assert rows["align_edge_crop"] == "True"
        assert rows["align_transform_kind"] == "affine"
        assert rows["align_crop_siblings"] == "True"
        assert rows["align_ref_camera_channels"] == ""
        assert rows["align_ref_channel"] == ""

    @pytest.mark.unit
    def test_processing_parameters_csv_carries_every_align_row(self):
        """Scientists edit the shipped CSV in Excel/Sheets, so every align_* knob must be visible
        there — not only in DEFAULT_PARAMS."""
        import csv
        from pathlib import Path

        import bfs2.config as config_pkg

        csv_path = Path(config_pkg.__file__).parent / "processing_parameters.csv"
        with open(csv_path, newline="") as fh:
            names = {row["Parameter"] for row in csv.DictReader(fh)}
        assert {f.name for f in fields(AlignParameters)} <= names


# ============================================================================
# SegmentationParameters Tests
# ============================================================================


class TestSegmentationParameters:
    """Tests for SegmentationParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        """Test default values for SegmentationParameters."""
        params = SegmentationParameters()
        assert params.nuclei_seg_model == ""
        assert params.diameter is None
        assert params.flow_threshold == 0.0
        assert params.cellprob_threshold == 0.0
        assert params.anisotropy == 2.0
        assert params.seg_method == "3d"
        assert params.seg_enable_merged is True

    @pytest.mark.unit
    def test_custom_values(self):
        """Test custom values for SegmentationParameters."""
        params = SegmentationParameters(
            nuclei_seg_model="/path/to/model.pth",
            diameter=40.0,
            seg_method="2d_stitch",
            seg_enable_merged=False,
        )
        assert params.nuclei_seg_model == "/path/to/model.pth"
        assert params.diameter == 40.0
        assert params.seg_method == "2d_stitch"
        assert params.seg_enable_merged is False

    @pytest.mark.unit
    def test_roi_parameters(self):
        """Test ROI detection parameters."""
        params = SegmentationParameters()
        assert params.seg_roi_enable is True
        assert params.seg_gpu_roi is True
        assert params.seg_roi_padding == (1, 1, 1)

    @pytest.mark.unit
    def test_merge_detection_parameters(self):
        """Test merge detection parameters."""
        params = SegmentationParameters()
        assert params.seg_merge_vol_thr == 2.5
        assert params.seg_merge_z_peaks is True
        assert params.seg_merge_score_thr == 0.5
        assert params.seg_merge_sigma == 1.0


# ============================================================================
# TrackingParameters Tests
# ============================================================================


class TestTrackingParameters:
    """Tests for TrackingParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        """Test default values for TrackingParameters."""
        params = TrackingParameters()
        assert params.search_radius == "auto"
        assert params.tracking_method == "overlap"
        assert params.cost_weights == [0.7, 0.2, 0.1]
        assert params.global_window == 6
        assert params.max_jump_factor == 1.8
        assert params.max_z_step == 6.0
        # z_scale default removed — must be supplied (= voxel_z_um / voxel_xy_um).
        assert params.z_scale is None

    @pytest.mark.unit
    def test_gap_closing_parameters(self):
        """Test gap closing parameters."""
        params = TrackingParameters()
        assert params.enable_gap_closing is True
        assert params.max_gap_length == 3

    @pytest.mark.unit
    def test_mitosis_parameters(self):
        """Test mitosis detection parameters."""
        params = TrackingParameters()
        assert params.enable_mitosis is True
        assert params.mitosis_cost_threshold == 0.7

    @pytest.mark.unit
    def test_post_processing_parameters(self):
        """Test post-processing parameters."""
        params = TrackingParameters()
        assert params.post_filter is False
        assert params.post_filter_min_track_len == 3
        assert params.split_on_outlier_step is False


# ============================================================================
# FeatureExtractionParameters Tests
# ============================================================================


class TestFeatureExtractionParameters:
    """Tests for FeatureExtractionParameters dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        """Test default values for FeatureExtractionParameters."""
        params = FeatureExtractionParameters()
        assert params.gpu_metrics == ["voxels", "int_mean"]
        assert params.norm == "none"
        assert params.workers == 8
        assert params.features_output_file == "features.csv"

    @pytest.mark.unit
    def test_cellprofiler_measurements(self):
        """Test CellProfiler measurement flags."""
        params = FeatureExtractionParameters()
        assert params.cp_enable_intensity is False
        assert params.cp_enable_sizeshape is False
        assert params.cp_enable_texture is False
        assert params.cp_enable_granularity is False

    @pytest.mark.unit
    def test_texture_parameters(self):
        """Test texture measurement parameters."""
        params = FeatureExtractionParameters()
        assert params.cp_texture_scale == 3
        assert params.cp_texture_gray_levels == 256


# ============================================================================
# BFS2Configuration Tests
# ============================================================================


class TestBFS2Configuration:
    """Tests for BFS2Configuration dataclass."""

    @pytest.mark.unit
    def test_default_creation(self):
        """Test default BFS2Configuration creation."""
        config = BFS2Configuration()
        assert config.bfs2_version == "2.0.0"
        assert isinstance(config.input, InputParameters)
        assert isinstance(config.denoise, DenoiseParameters)
        assert isinstance(config.segmentation, SegmentationParameters)
        assert isinstance(config.tracking, TrackingParameters)
        assert isinstance(config.features, FeatureExtractionParameters)

    @pytest.mark.unit
    def test_from_defaults_standard(self):
        """Test standard preset configuration."""
        config = BFS2Configuration.from_defaults("standard")
        # Standard uses defaults
        assert config.segmentation.seg_method == "3d"
        assert config.tracking.global_window == 6

    @pytest.mark.unit
    def test_from_defaults_high_quality(self):
        """Test high_quality preset configuration."""
        config = BFS2Configuration.from_defaults("high_quality")
        assert config.segmentation.seg_method == "3d"
        assert config.segmentation.flow_threshold == 0.3
        assert config.segmentation.seg_enable_merged is True
        assert config.tracking.global_window == 8
        assert "voxels" in config.features.gpu_metrics
        assert "centroid" in config.features.gpu_metrics

    @pytest.mark.unit
    def test_from_defaults_fast(self):
        """Test fast preset configuration."""
        config = BFS2Configuration.from_defaults("fast")
        assert config.denoise.enable_denoise is False
        assert config.attenuation.enable_z_correction is False
        assert config.bleach.enable_time_correction is False
        assert config.segmentation.seg_method == "2d_stitch"
        assert config.segmentation.seg_enable_merged is False
        assert config.tracking.global_window == 0

    @pytest.mark.unit
    def test_from_defaults_minimal(self):
        """Test minimal preset configuration."""
        config = BFS2Configuration.from_defaults("minimal")
        assert config.denoise.enable_denoise is False
        assert config.black_ref.enable_black_ref is False
        assert config.attenuation.enable_z_correction is False
        assert config.bleach.enable_time_correction is False
        assert config.segmentation.seg_roi_enable is False
        assert config.segmentation.seg_enable_merged is False


# ============================================================================
# Configuration Validation Tests
# ============================================================================


class TestBFS2ConfigurationValidation:
    """Tests for BFS2Configuration.validate()."""

    @pytest.mark.unit
    def test_validate_missing_input_path(self):
        """Test validation fails for missing input path."""
        config = BFS2Configuration()
        messages = config.validate()
        assert any("input.input_path is required" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_missing_model(self):
        """Test validation fails for missing segmentation model."""
        config = BFS2Configuration()
        config.input.input_path = "/path/to/input.nd2"
        messages = config.validate()
        assert any("nuclei_seg_model is required" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_nonexistent_paths(self, tmp_path):
        """Test validation warns for nonexistent paths."""
        config = BFS2Configuration()
        config.input.input_path = "/nonexistent/path/input.nd2"
        config.segmentation.nuclei_seg_model = "/nonexistent/path/model.pth"
        messages = config.validate()
        assert any("does not exist" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_invalid_seg_method(self):
        """Test validation fails for invalid segmentation method."""
        config = BFS2Configuration()
        config.input.input_path = "/path/to/input.nd2"
        config.segmentation.nuclei_seg_model = "/path/to/model.pth"
        config.segmentation.seg_method = "invalid_method"
        messages = config.validate()
        assert any("Invalid seg_method" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_small_z_step(self):
        """Test validation warns for small z_step."""
        config = BFS2Configuration()
        config.input.input_path = "/path/to/input.nd2"
        config.segmentation.nuclei_seg_model = "/path/to/model.pth"
        config.tracking.max_z_step = 0.5
        messages = config.validate()
        assert any("max_z_step should be >= 1" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_phenotype_split_confidence_too_high(self):
        """Test validation fails for phenotype_split_confidence > 1.0."""
        config = BFS2Configuration()
        config.tracking.phenotype_split_confidence = 1.5
        messages = config.validate()
        assert any("phenotype_split_confidence" in msg and "out of range" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_phenotype_split_confidence_negative(self):
        """Test validation fails for negative phenotype_split_confidence."""
        config = BFS2Configuration()
        config.tracking.phenotype_split_confidence = -0.1
        messages = config.validate()
        assert any("phenotype_split_confidence" in msg and "out of range" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_phenotype_split_confidence_boundary_values(self):
        """Test validation passes for phenotype_split_confidence at 0.0 and 1.0."""
        config = BFS2Configuration()
        for boundary in (0.0, 1.0):
            config.tracking.phenotype_split_confidence = boundary
            messages = config.validate()
            assert not any("phenotype_split_confidence" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_compression_invalid(self):
        """Validation fails for an unknown denoise_compression value."""
        config = BFS2Configuration()
        config.denoise.denoise_compression = "lzma"  # type: ignore[assignment]
        messages = config.validate()
        assert any("denoise_compression" in msg and "lzma" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_save_queue_depth_negative(self):
        """Validation fails for a negative denoise_save_queue_depth."""
        config = BFS2Configuration()
        config.denoise.denoise_save_queue_depth = -1
        messages = config.validate()
        assert any("denoise_save_queue_depth" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_save_queue_depth_non_int_reports_message(self):
        """A non-int value must produce a validation message, not raise TypeError."""
        config = BFS2Configuration()
        config.denoise.denoise_save_queue_depth = "abc"  # type: ignore[assignment]
        messages = config.validate()  # must not raise
        assert any("denoise_save_queue_depth" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_save_queue_depth_bool_rejected(self):
        """bool is a subclass of int but should not satisfy the numeric guard."""
        config = BFS2Configuration()
        config.denoise.denoise_save_queue_depth = True  # type: ignore[assignment]
        messages = config.validate()
        assert any("denoise_save_queue_depth" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_max_inflight_negative(self):
        """Validation fails for a negative denoise_max_inflight."""
        config = BFS2Configuration()
        config.denoise.denoise_max_inflight = -5
        messages = config.validate()
        assert any("denoise_max_inflight" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_stall_timeout_non_positive(self):
        """Validation fails for a non-positive denoise_stall_timeout_s."""
        config = BFS2Configuration()
        config.denoise.denoise_stall_timeout_s = 0
        messages = config.validate()
        assert any("denoise_stall_timeout_s" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_max_runtime_negative(self):
        """Validation fails for a negative denoise_max_runtime_s."""
        config = BFS2Configuration()
        config.denoise.denoise_max_runtime_s = -1
        messages = config.validate()
        assert any("denoise_max_runtime_s" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_vram_per_slot_non_positive(self):
        """Validation fails for a non-positive denoise_vram_per_slot_gb."""
        config = BFS2Configuration()
        config.denoise.denoise_vram_per_slot_gb = 0
        messages = config.validate()
        assert any("denoise_vram_per_slot_gb" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_denoise_perf_defaults_pass(self):
        """Default denoise perf values must not produce validation messages."""
        config = BFS2Configuration()
        messages = config.validate()
        assert not any("denoise_compression" in msg for msg in messages)
        assert not any("denoise_save_queue_depth" in msg for msg in messages)
        assert not any("denoise_max_inflight" in msg for msg in messages)
        assert not any("denoise_stall_timeout_s" in msg for msg in messages)
        assert not any("denoise_max_runtime_s" in msg for msg in messages)
        assert not any("denoise_vram_per_slot_gb" in msg for msg in messages)

    @pytest.mark.unit
    def test_validate_valid_config(self, tmp_path):
        """Test validation passes for valid config."""
        # Create temp files
        input_path = tmp_path / "input.nd2"
        model_path = tmp_path / "model.pth"
        input_path.touch()
        model_path.touch()

        config = BFS2Configuration()
        config.input.input_path = str(input_path)
        config.segmentation.nuclei_seg_model = str(model_path)

        messages = config.validate()
        errors = [m for m in messages if "ERROR" in m]
        assert len(errors) == 0


# ============================================================================
# Convenience Functions Tests
# ============================================================================


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    @pytest.mark.unit
    def test_create_default_config(self):
        """Test create_default_config function."""
        config = create_default_config("standard")
        assert isinstance(config, BFS2Configuration)

    @pytest.mark.unit
    def test_create_default_config_fast(self):
        """Test create_default_config with fast preset."""
        config = create_default_config("fast")
        assert config.denoise.enable_denoise is False

    @pytest.mark.unit
    def test_validate_config_invalid(self, capsys):
        """Test validate_config with invalid config."""
        config = BFS2Configuration()
        result = validate_config(config)
        assert result is False  # Has errors

    @pytest.mark.unit
    def test_validate_config_valid(self, tmp_path, capsys):
        """Test validate_config with valid config."""
        input_path = tmp_path / "input.nd2"
        model_path = tmp_path / "model.pth"
        input_path.touch()
        model_path.touch()

        config = BFS2Configuration()
        config.input.input_path = str(input_path)
        config.segmentation.nuclei_seg_model = str(model_path)

        result = validate_config(config)
        assert result is True


# ============================================================================
# Metadata Tests
# ============================================================================


class TestConfigMetadata:
    """Tests for configuration metadata fields."""

    @pytest.mark.unit
    def test_timestamp_auto_generated(self):
        """Test that timestamp is auto-generated."""
        config = BFS2Configuration()
        assert config.timestamp is not None
        assert len(config.timestamp) > 0

    @pytest.mark.unit
    def test_version_is_set(self):
        """Test that version is set correctly."""
        config = BFS2Configuration()
        assert config.bfs2_version == "2.0.0"

    @pytest.mark.unit
    def test_pipeline_stages_empty(self):
        """Test that pipeline_stages_run starts empty."""
        config = BFS2Configuration()
        assert config.pipeline_stages_run == []

    @pytest.mark.unit
    def test_user_notes_optional(self):
        """Test that user and notes are optional."""
        config = BFS2Configuration()
        assert config.user is None
        assert config.notes is None

        config.user = "test_user"
        config.notes = "Test notes"
        assert config.user == "test_user"
        assert config.notes == "Test notes"


# ============================================================================
# Edge Cases Tests
# ============================================================================


class TestParameterSchemaEdgeCases:
    """Tests for edge cases in parameter schema."""

    @pytest.mark.unit
    def test_empty_list_defaults(self):
        """Test that empty list defaults work correctly."""
        config1 = BFS2Configuration()
        config2 = BFS2Configuration()

        # Modifying one should not affect the other
        config1.features.gpu_metrics.append("new_metric")
        assert "new_metric" not in config2.features.gpu_metrics

    @pytest.mark.unit
    def test_tuple_parameters(self):
        """Test tuple parameters."""
        params = SegmentationParameters()
        assert params.seg_roi_padding == (1, 1, 1)
        assert params.seg_merge_padding == (1, 1, 1)

    @pytest.mark.unit
    def test_literal_types(self):
        """Test Literal type parameters."""
        config = BFS2Configuration()

        # Valid values
        config.segmentation.seg_method = "3d"
        config.segmentation.seg_method = "2d_stitch"

        config.denoise.denoise_mode = "none"
        config.denoise.denoise_mode = "percentile"
        config.denoise.denoise_mode = "minmax"

    @pytest.mark.unit
    def test_nested_dataclass_independence(self):
        """Test that nested dataclasses are independent."""
        config1 = BFS2Configuration()
        config2 = BFS2Configuration()

        config1.tracking.z_scale = 5.0
        # Default removed: TrackingParameters.z_scale starts as None.
        assert config2.tracking.z_scale is None  # Default unchanged


@pytest.mark.unit
def test_seg_compile_model_is_fully_deregistered():
    """torch.compile was removed as a segmentation option — no layer may keep it.

    Inductor cannot lower Cellpose's ViT patch-embed (a dynamic weight slice)
    and falls back to eager, so the knob only ever added warmup cost: 129.4s vs
    105.8s for plain PyTorch at otherwise identical settings
    (docs/performance-benchmark.md). A stale entry in ANY layer resurrects a
    dead code path — the registry, the schema, the request dataclass, and the
    orchestrator's runtime read must all agree it is gone.
    """
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.parameter_schema import BFS2Configuration
    from bfs2.types.requests import SegmentationRequest

    registry_names = {row["Parameter"] for row in DEFAULT_PARAMS}
    assert "seg_compile_model" not in registry_names
    # Assert against SegmentationParameters, NOT BFS2Configuration: the field
    # lived on the nested dataclass, so a hasattr check on the parent passes
    # whether or not it was restored — the assertion would prove nothing.
    from bfs2.config.parameter_schema import SegmentationParameters

    assert "seg_compile_model" not in SegmentationParameters.__dataclass_fields__
    assert not hasattr(BFS2Configuration, "seg_compile_model")
    assert "compile_model" not in SegmentationRequest.__dataclass_fields__


def test_performance_defaults_are_the_benchmarked_optimum():
    """A new project must start on the measured-optimal GPU settings.

    docs/performance-benchmark.md (RTX PRO 5000, driver 610.47): TensorRT +
    ROI crop + 2x downsample runs 44x faster than the Cellpose default with
    identical masks and 31% less peak VRAM, and denoise TRT is 2.1x. Users
    should not have to discover those flags. slots=1 is deliberate: each extra
    slot costs ~3.5 GB for no gain on per-stack work.

    label_free_backend is "tensorrt": the 4.3 s vs 9.7 s per timepoint that once
    kept it on PyTorch came from single-pass norm kernels, fixed in #804
    (_SplitStatInstanceNorm: 27 ms per batch against 79 ms eager).
    """
    from bfs2.config._default_params import DEFAULT_PARAMS

    d = {row["Parameter"]: str(row["Value"]).lower() for row in DEFAULT_PARAMS}
    assert d["seg_use_tensorrt"] == "true"
    assert d["denoise_use_tensorrt"] == "true"
    assert d["seg_roi_enable"] == "true"
    assert d["seg_downsample"] == "2"
    assert d["seg_gpu_slots_per_device"] == "1"
    assert d["label_free_backend"] == "tensorrt"
