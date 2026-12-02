"""
Tests for parameter adapters that bridge legacy CSV parameters to typed requests.
"""

from pathlib import Path

import pytest


class TestParamsAdapter:
    """Tests for the params_adapter module."""

    def test_params_to_segmentation_request(self, tmp_path):
        """Test converting legacy params to SegmentationRequest."""
        from bfs2.adapters import params_to_segmentation_request

        params = {
            "cellpose_model": "cpsam",
            "cellpose_diameter": "30.0",
            "cellpose_flow_threshold": "0.4",
            "cellpose_cellprob_threshold": "0.0",
            "cellpose_min_size": "100",
            "cellpose_use_gpu": "True",
            "cellpose_3d": "True",
            "seg_gpu_devices": "0,1",
            "seg_gpu_slots_per_device": "2",
            "seg_gpu_auto_tune": "True",
            # Pixel sampling is required (silent defaults removed); supply
            # explicitly so the resolver doesn't raise.
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
        }

        request = params_to_segmentation_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
            channel="DAPI",
        )

        assert request.model_type == "cpsam"
        assert request.diameter == 30.0
        assert request.flow_threshold == 0.4
        assert request.use_gpu is True
        assert request.seg_method == "3d_flows"
        assert request.channel == "DAPI"
        assert request.gpu_devices == [0, 1]
        assert request.gpu_slots_per_device == 2
        assert request.gpu_auto_tune is True

    def test_params_to_tracking_request(self, tmp_path):
        """Test converting legacy params to TrackingRequest."""
        from bfs2.adapters import params_to_tracking_request

        params = {
            "track_search_radius": "50.0",
            "track_gap_frames": "2",
            "track_min_length": "3",
            "track_use_gpu": "True",
            "track_allow_division": "True",
            "track_gpu_devices": "0,1",
            "track_gpu_slots_per_device": "3",
            "track_gpu_auto_tune": "False",
        }

        request = params_to_tracking_request(
            params,
            masks_dir=Path("masks"),
            output_dir=tmp_path,
        )

        assert request.search_radius == 50.0
        assert request.gap_frames == 2
        assert request.min_track_length == 3
        assert request.use_gpu is True
        assert request.allow_division is True
        assert request.gpu_devices == [0, 1]
        assert request.gpu_slots_per_device == 3
        assert request.gpu_auto_tune is False

    def test_params_to_feature_request(self, tmp_path):
        """The single-source mapper reads CSV keys and builds measurements the
        GUI way (concatenated feat_* groups), not the legacy feature_measurements."""
        from bfs2.adapters import params_to_feature_request

        params = {
            "feat_basic_metrics": "voxels,int_mean",
            "feature_use_gpu": "True",
            "feature_output_format": "parquet",
            "feat_gpu_device": "0,1",
            "feat_gpu_slots": "3",
            "feat_gpu_auto_tune": "False",
            "feat_cp_enabled": "True",
            "feat_n_rings": "7",
        }

        request = params_to_feature_request(
            params,
            masks_dir=Path("masks"),
            raw_dir=Path("raw"),
            output_dir=tmp_path,
            channels=["DAPI", "GFP"],
        )

        assert request.use_gpu is True
        assert request.output_format == "parquet"
        # measurements = feat_basic_metrics + position + shape_basic + shape_advanced
        assert request.measurements[:2] == ["voxels", "int_mean"]
        assert "centroid" in request.measurements  # feat_position_metrics default
        assert request.channels == ["DAPI", "GFP"]
        assert request.gpu_devices == [0, 1]
        assert request.gpu_slots_per_device == 3
        assert request.gpu_auto_tune is False
        assert request.cp_enabled is True
        assert request.n_rings == 7

    def test_params_to_feature_request_uses_gui_canonical_defaults(self, tmp_path):
        """The 8 fields that diverged between CLI and GUI now default to the GUI
        canonical values, so headless and GUI match on an incomplete CSV."""
        from bfs2.adapters import params_to_feature_request

        r = params_to_feature_request({}, Path("m"), Path("r"), tmp_path, ["C0"])
        assert r.start_timepoint == 0  # was CLI 1
        assert r.end_timepoint == -1  # was CLI 999999
        assert r.n_rings == 5  # was CLI 3
        assert r.cp_neighbor_expand_distance == 5  # was CLI 0
        # CP-computed metric lists are empty opt-in (audit Track D / #686 canon):
        # a non-empty default force-enabled CellProfiler with cp_enabled=False.
        assert r.cp_intensity == ""
        assert r.cp_areashape == ""
        assert r.basic_metrics == "voxels,int_mean,int_std"  # was CLI volume,surface_area,sphericity

    def test_params_to_feature_request_empty_csv_does_not_force_cellprofiler(self, tmp_path):
        """A defaults-only CSV must leave every CP auto-enable trigger empty:
        batch_processor enables CP when shape_basic/shape_advanced/percentiles
        are non-empty, which made feat_cp_enabled=False ineffective."""
        from bfs2.adapters import params_to_feature_request

        r = params_to_feature_request({}, Path("m"), Path("r"), tmp_path, ["C0"])
        assert r.cp_enabled is False
        assert r.shape_basic == ""
        assert r.shape_advanced == ""
        assert r.percentiles == ""
        # explicit CSV opt-in still flows through
        r = params_to_feature_request({"feat_shape_basic": "volume,sphericity"}, Path("m"), Path("r"), tmp_path, ["C0"])
        assert r.shape_basic == "volume,sphericity"

    def test_params_to_preprocess_request_single_source(self, tmp_path):
        """The preprocess mapper reads black_reference_path from CSV 'br_path'
        (not session state), fills save_raw/label_free/extra_params, and defaults
        blackref_mode to the GUI-canonical 'offset'."""
        from bfs2.adapters import params_to_preprocess_request

        # empty CSV -> GUI-canonical defaults
        r = params_to_preprocess_request({}, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path)
        assert r.black_reference_mode == "offset"  # was adapter 'image'
        assert r.black_reference is False and r.denoise is False and r.z_attenuation is False
        assert r.black_reference_path is None
        assert r.save_raw is False
        assert r.label_free_enabled is False

        # populated CSV -> br_path becomes black_reference_path; extra_params is the CSV
        p = {"br_path": "/data/ref.tif", "save_raw": "true", "blackref_enabled": "true", "crop_use_gpu": "false"}
        r2 = params_to_preprocess_request(p, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path)
        assert r2.black_reference_path == Path("/data/ref.tif")
        assert r2.save_raw is True
        assert r2.crop_use_gpu is False
        assert r2.extra_params is p

    def test_params_to_preprocess_request_scenes_override(self, tmp_path):
        """A caller-supplied scenes list (GUI per-row selection) wins over CSV."""
        from bfs2.adapters import params_to_preprocess_request

        r = params_to_preprocess_request(
            {"scene": "0,1"}, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path, scenes=[5]
        )
        assert r.scenes == [5]

    @pytest.mark.parametrize("model", ["denoise_nuclei", "deblur_nuclei", "upsample_nuclei", "oneclick_cyto3"])
    def test_params_to_preprocess_request_denoise_model_maps_csv_value(self, tmp_path, model):
        """A nuclei model in the CSV reaches the request; it was not even an allowed value before."""
        from bfs2.adapters import params_to_preprocess_request

        r = params_to_preprocess_request(
            {"denoise_model": f" {model} "}, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path
        )
        assert r.denoise_model == model

    def test_params_to_preprocess_request_denoise_model_blank_is_default(self, tmp_path):
        from bfs2.adapters import params_to_preprocess_request

        r = params_to_preprocess_request(
            {"denoise_model": ""}, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path
        )
        assert r.denoise_model == "denoise_cyto3"

    def test_params_to_preprocess_request_denoise_model_rejects_unknown_name(self, tmp_path):
        """A typo must raise, not run Cellpose's default model while the CSV names another."""
        from bfs2.adapters import params_to_preprocess_request

        with pytest.raises(ValueError, match="denoise_model='denoise_nucleus'"):
            params_to_preprocess_request(
                {"denoise_model": "denoise_nucleus"}, tmp_path / "in.nd2", tmp_path / "out", project_root=tmp_path
            )

    def test_preprocess_request_rejects_unknown_denoise_model(self, tmp_path):
        from bfs2.types import PreprocessRequest

        with pytest.raises(ValueError, match="denoise_model"):
            PreprocessRequest(input_path=tmp_path / "in.nd2", output_dir=tmp_path, denoise_model="cyto3")  # type: ignore[arg-type]

    def test_params_to_feature_request_use_gpu_flag_gates_gpu(self, tmp_path):
        """use_gpu_flag=False (CLI --no-gpu) overrides a CSV feature_use_gpu=True."""
        from bfs2.adapters import params_to_feature_request

        p = {"feature_use_gpu": "True"}
        assert params_to_feature_request(p, Path("m"), Path("r"), tmp_path, ["C0"], use_gpu_flag=True).use_gpu is True
        assert params_to_feature_request(p, Path("m"), Path("r"), tmp_path, ["C0"], use_gpu_flag=False).use_gpu is False

    def test_params_to_pipeline_request(self, tmp_path):
        """Test converting legacy params to PipelineRequest."""
        from bfs2.adapters import params_to_pipeline_request

        params = {
            "pipeline_run_preprocess": "True",
            "pipeline_run_segment": "True",
            "pipeline_run_track": "True",
            "pipeline_run_features": "True",
            "pipeline_run_classify": "False",
            "nuclei_channel_index": "0",
            "channel_count": "2",
            "ch0_name": "DAPI",
            "ch1_name": "GFP",
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
        }

        request = params_to_pipeline_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert "preprocess" in request.stages
        assert "segment" in request.stages
        assert "track" in request.stages
        assert "features" in request.stages
        assert "classify" not in request.stages
        assert "plugins" not in request.stages

    @pytest.mark.unit
    def test_params_to_pipeline_request_includes_plugins_when_enabled(self, tmp_path):
        """Verify plugins stage is appended and ordered between track and postprocess."""
        from bfs2.adapters import params_to_pipeline_request

        params = {
            "pipeline_run_plugins": "True",
            "pipeline_run_postprocess": "True",
            "channel_count": "1",
            "ch0_name": "DAPI",
            # Pixel sampling is required (silent defaults removed in this PR);
            # the adapter raises ValueError if neither voxel sizes nor
            # anisotropy_ratio is supplied.
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
        }

        request = params_to_pipeline_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert "plugins" in request.stages
        assert request.stages.index("track") < request.stages.index("plugins")
        assert request.stages.index("plugins") < request.stages.index("postprocess")

    @pytest.mark.unit
    def test_params_to_pipeline_request_omits_plugins_when_disabled(self, tmp_path):
        """Verify plugins stage is omitted when pipeline_run_plugins is False."""
        from bfs2.adapters import params_to_pipeline_request

        params = {
            "pipeline_run_plugins": "False",
            "channel_count": "1",
            "ch0_name": "DAPI",
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
        }

        request = params_to_pipeline_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert "plugins" not in request.stages

    @pytest.mark.unit
    def test_params_to_pipeline_request_omits_plugins_when_missing(self, tmp_path):
        """Verify plugins stage is omitted when pipeline_run_plugins is absent from params."""
        from bfs2.adapters import params_to_pipeline_request

        params = {
            "channel_count": "1",
            "ch0_name": "DAPI",
            "voxel_xy_um": "0.16",
            "voxel_z_um": "0.5",
        }

        request = params_to_pipeline_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert "plugins" not in request.stages

    def test_result_to_legacy_output(self):
        """Test converting typed result to legacy output dict."""
        from bfs2.adapters import result_to_legacy_output
        from bfs2.types import SegmentationResult

        result = SegmentationResult(
            run_id="test_run",
            success=True,
            masks_dir=Path("output/masks"),
            num_objects=100,
            num_timepoints=10,
        )

        output = result_to_legacy_output(result)

        assert output["success"] is True
        assert output["run_id"] == "test_run"
        assert output["num_objects"] == 100
        assert "masks_dir" in output

    def test_get_param_type_conversion(self):
        """Test parameter type conversion."""
        from bfs2.adapters.params_adapter import _get_param

        params = {
            "bool_true": "True",
            "bool_false": "false",
            "int_val": "42",
            "float_val": "3.14",
            "string_val": "hello",
        }

        assert _get_param(params, "bool_true", False) is True
        assert _get_param(params, "bool_false", True) is False
        assert _get_param(params, "int_val", 0) == 42
        assert _get_param(params, "float_val", 0.0) == 3.14
        assert _get_param(params, "string_val", "") == "hello"

    def test_get_param_default_values(self):
        """Test parameter defaults when key missing."""
        from bfs2.adapters.params_adapter import _get_param

        params = {}

        assert _get_param(params, "missing_bool", True) is True
        assert _get_param(params, "missing_int", 42) == 42
        assert _get_param(params, "missing_float", 3.14) == 3.14
        assert _get_param(params, "missing_string", "default") == "default"


class TestParamsToPreprocessRequest:
    """Tests for preprocessing request conversion."""

    def test_basic_conversion(self, tmp_path):
        """Test basic preprocessing request conversion."""
        from bfs2.adapters import params_to_preprocess_request

        params = {
            "blackref_enabled": "True",
            "blackref_mode": "offset",
            "blackref_pixel_offset": "100",
            "zatt_enabled": "True",
            "denoise_enabled": "True",
            "crop_enabled": "False",
            "gpu_devices": "0,1",
            "gpu_slots_per_device": "2",
            "gpu_auto_tune": "False",
        }

        request = params_to_preprocess_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert request.black_reference is True
        assert request.black_reference_mode == "offset"
        assert request.z_attenuation is True
        assert request.denoise is True
        assert request.crop_enabled is False
        assert request.gpu_devices == [0, 1]
        assert request.gpu_slots_per_device == 2
        assert request.gpu_auto_tune is False

    def test_channel_parsing(self, tmp_path):
        """Test channel string parsing."""
        from bfs2.adapters import params_to_preprocess_request

        params = {
            "channels_to_process": "DAPI, GFP, mCherry",
        }

        request = params_to_preprocess_request(
            params,
            input_path=Path("test.nd2"),
            output_dir=tmp_path,
        )

        assert request.channels == ["DAPI", "GFP", "mCherry"]


class TestPreprocessGpuDeviceResolution:
    """The preprocess adapter expands the ``"auto"`` GPU sentinel to all devices."""

    @pytest.fixture
    def _two_gpus(self, monkeypatch):
        import bfs2.utils.gpu_scheduler as gs

        monkeypatch.setattr(gs, "detect_available_gpu_count", lambda: 2)

    def _request(self, params, tmp_path):
        from bfs2.adapters import params_to_preprocess_request

        return params_to_preprocess_request(params, input_path=Path("x.nd2"), output_dir=tmp_path)

    def test_auto_expands_to_all_detected_gpus(self, _two_gpus, tmp_path):
        """'auto' (the default) selects every detected GPU, not just device 0."""
        req = self._request({"gpu_devices": "auto", "gpu_device": "0"}, tmp_path)
        assert req.gpu_devices == [0, 1]
        assert req.gpu_device == 0

    def test_missing_params_default_to_all_gpus(self, _two_gpus, tmp_path):
        """Absent gpu keys behave like 'auto' (all detected GPUs)."""
        assert self._request({}, tmp_path).gpu_devices == [0, 1]

    def test_blank_values_treated_as_auto(self, _two_gpus, tmp_path):
        """Empty gpu_devices/gpu_device strings fall through to all GPUs, not [0]."""
        assert self._request({"gpu_devices": "", "gpu_device": ""}, tmp_path).gpu_devices == [0, 1]

    def test_auto_with_no_gpus_falls_back_to_zero(self, monkeypatch, tmp_path):
        """With no detected GPUs, 'auto' resolves to [0]."""
        import bfs2.utils.gpu_scheduler as gs

        monkeypatch.setattr(gs, "detect_available_gpu_count", lambda: 0)
        assert self._request({"gpu_devices": "auto"}, tmp_path).gpu_devices == [0]

    def test_explicit_ids_are_respected(self, _two_gpus, tmp_path):
        """An explicit single GPU overrides auto-detection."""
        req = self._request({"gpu_devices": "1"}, tmp_path)
        assert req.gpu_devices == [1]
        assert req.gpu_device == 1


class TestFeatureAdapterRuntimeFields:
    """PR #523 adversarial-review regressions: the feature adapter must carry the
    GUI runtime-only fields (per-job source, compartments, scene filter) and the
    compartment-encoding / multi-scale-texture CSV fields — not drop them to
    dataclass defaults."""

    def test_runtime_overrides_applied(self, tmp_path):
        from bfs2.adapters import params_to_feature_request

        r = params_to_feature_request(
            {"feat_compartment_encoding": "Separate tables per compartment", "cp_texture_scales": "2,3,4,5"},
            Path("m"),
            Path("r"),
            tmp_path,
            ["C0"],
            input_source="srcA",
            compartments=[
                {"dir": "nuc", "pattern": "*_cp_masks*.tif", "label": "nuclei"},
                {"dir": "cyto", "pattern": "*_cell*.tif", "label": "cyto"},
            ],
            selected_scene_keys=["s1", "s2"],
        )
        assert r.input_source == "srcA"  # F2
        assert [c["label"] for c in r.compartments] == ["nuclei", "cyto"]  # F4
        assert r.compartment_encoding == "Separate tables per compartment"  # F9
        assert r.selected_scene_keys == ["s1", "s2"]  # F1
        assert r.cp_texture_scale == "2,3,4,5"  # D3: multi-scale string preserved, not int-truncated

    def test_defaults_when_no_overrides(self, tmp_path):
        from bfs2.adapters import params_to_feature_request

        r = params_to_feature_request({}, Path("m"), Path("r"), tmp_path, ["C0"])
        # Nuclei only; without a nuclei channel the pattern cannot name one.
        assert r.compartments == [{"dir": "m", "pattern": "*_cp_masks*.tif", "label": "nuclei"}]
        assert r.input_source == ""
        assert r.selected_scene_keys is None


@pytest.mark.unit
def test_preprocessing_steps_enabled_counts_a_dual_nuclei_merge_as_a_step():
    """A run with only the dual nuclei merge on writes a merged channel; Claude must not hear "skipped"."""
    from bfs2.adapters.params_adapter import preprocessing_steps_enabled
    from bfs2.ui.assistant.tools import preprocessing_report

    steps = preprocessing_steps_enabled({"nuclei_merge_enabled": "True"})
    assert steps == ["dual nuclei merge"]
    assert "skipped" not in preprocessing_report(steps)
    note = preprocessing_report(preprocessing_steps_enabled({}))["note"]
    assert "dual nuclei merge" in note, "the note names every step that was off"
