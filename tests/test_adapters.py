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
        """Test converting legacy params to FeatureRequest."""
        from bfs2.adapters import params_to_feature_request

        params = {
            "feature_measurements": "intensity,shape,texture",
            "feature_use_gpu": "True",
            "feature_output_format": "parquet",
            "feat_gpu_device": "0,1",
            "feat_gpu_slots": "3",
            "feat_gpu_auto_tune": "False",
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
        assert "intensity" in request.measurements
        assert request.channels == ["DAPI", "GFP"]
        assert request.gpu_devices == [0, 1]
        assert request.gpu_slots_per_device == 3
        assert request.gpu_auto_tune is False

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
