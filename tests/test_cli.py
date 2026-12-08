"""
Tests for BFS2 CLI Module.
"""

import csv
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestCLIBasics:
    """Basic CLI functionality tests."""

    def test_cli_import(self):
        """Test that CLI module imports successfully."""
        from bfs2.cli import BFS2CLI

        assert BFS2CLI is not None


@pytest.mark.unit
class TestCoerceInputPath:
    """_coerce_input_path keeps cloud URLs verbatim, wraps local paths in Path."""

    @pytest.mark.parametrize(
        "url",
        [
            "https://allencell.s3.amazonaws.com/aics/x.ome.zarr",
            "http://example.com/x.nd2",
            "s3://bucket/key.ome.zarr",
            "gs://bucket/obj.czi",
        ],
    )
    def test_url_preserved_verbatim(self, url):
        """A URL is returned unchanged — the `//` must not collapse to `/`."""
        from bfs2.cli import _coerce_input_path

        result = _coerce_input_path(url)
        assert result == url
        assert "://" in str(result)  # regression: Path(url) would mangle to ":/"

    def test_local_path_wrapped(self):
        from bfs2.cli import _coerce_input_path

        assert _coerce_input_path("/data/x.nd2") == Path("/data/x.nd2")


@pytest.mark.unit
class TestSceneFileStem:
    """_scene_file_stem matches the preprocessing scene-dir naming."""

    def test_ome_zarr_url_strips_double_extension(self):
        """URL OME-Zarr stem strips `.ome` to match extraction's URL branch."""
        from bfs2.cli import _scene_file_stem

        url = "https://allencell.s3.amazonaws.com/aics/3500006256_19_raw_converted.ome.zarr"
        assert _scene_file_stem(url) == "3500006256_19_raw_converted"

    def test_local_ome_zarr_keeps_infix(self):
        """LOCAL OME-Zarr keeps `.ome` — extraction names the folder `foo.ome_S0`."""
        from bfs2.cli import _scene_file_stem

        # `Path("/data/foo.ome.zarr").stem` == "foo.ome" and the extractor keeps
        # it for local inputs; stripping here would miss the `foo.ome_S0` folder.
        assert _scene_file_stem("/data/foo.ome.zarr") == "foo.ome"

    def test_matches_scene_stem_namer(self):
        """Stem must equal the shared scene_stem namer exactly."""
        from bfs2.cli import _scene_file_stem
        from bfs2.utils.path_utils import scene_stem

        for p in (
            "/data/foo.ome.zarr",
            "/data/bar.nd2",
            "s3://b/baz.ome.zarr",
        ):
            assert _scene_file_stem(p) == scene_stem(p)

    def test_cli_version(self, capsys):
        """Test version command output."""
        from bfs2.cli import BFS2CLI

        cli = BFS2CLI()
        cli.version()
        captured = capsys.readouterr()
        assert "BFS2" in captured.out or "bfs2" in captured.out.lower()

    def test_cli_info(self, capsys):
        """Test info command output."""
        from bfs2.cli import BFS2CLI

        cli = BFS2CLI()
        cli.info()
        captured = capsys.readouterr()
        # Should contain system info
        assert captured.out  # Non-empty output


class TestCLISegmentCommand:
    """Tests for segment command."""

    def test_segment_missing_input(self):
        """Test segment command fails without input."""
        from bfs2.cli import BFS2CLI

        cli = BFS2CLI()

        with pytest.raises(SystemExit):
            cli.segment(input_path=None, channel="DAPI")

    @patch("bfs2.cli.run_segmentation")
    def test_segment_with_valid_input(self, mock_run_seg, tmp_path):
        """Test segment command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import SegmentationResult

        # Create test input file
        test_file = tmp_path / "test.tif"
        test_file.touch()

        # Mock the API call
        mock_run_seg.return_value = SegmentationResult(
            run_id="test",
            success=True,
            num_objects=100,
        )

        cli = BFS2CLI()
        # This should not raise
        cli.segment(
            input_path=str(test_file),
            channel="DAPI",
            output_dir=str(tmp_path / "output"),
        )

        mock_run_seg.assert_called_once()


class TestCLITrackCommand:
    """Tests for track command."""

    def test_track_missing_masks_dir(self):
        """Test track command fails without masks directory."""
        from bfs2.cli import BFS2CLI

        cli = BFS2CLI()

        with pytest.raises(SystemExit):
            cli.track(masks_dir=None)

    @patch("bfs2.cli.run_tracking")
    def test_track_with_valid_input(self, mock_run_track, tmp_path):
        """Test track command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        # Create test masks directory
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        (masks_dir / "mask_t0.tif").touch()

        # Mock the API call
        mock_run_track.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=50,
        )

        cli = BFS2CLI()
        cli.track(
            masks_dir=str(masks_dir),
            output_dir=str(tmp_path / "output"),
        )

        mock_run_track.assert_called_once()


class TestCLIFeaturesCommand:
    """Tests for features command."""

    @patch("bfs2.cli.run_features")
    def test_features_with_valid_input(self, mock_run_feat, tmp_path):
        """Test features command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import FeatureResult

        # Create test directories
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # Mock the API call
        mock_run_feat.return_value = FeatureResult(
            run_id="test",
            success=True,
            num_objects=100,
            num_features=50,
        )

        cli = BFS2CLI()
        cli.features(
            masks_dir=str(masks_dir),
            raw_dir=str(raw_dir),
            output_dir=str(tmp_path / "output"),
            channels="DAPI,GFP",
        )

        mock_run_feat.assert_called_once()

    @patch("bfs2.cli.run_features")
    def test_features_cli_forwards_cellprofiler_flags(self, mock_run_feat, tmp_path):
        """The CLI must expose the CellProfiler flags the GUI/config path has (parity)."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import FeatureResult

        (tmp_path / "masks").mkdir()
        (tmp_path / "raw").mkdir()
        mock_run_feat.return_value = FeatureResult(run_id="t", success=True, num_objects=1, num_features=1)

        BFS2CLI().features(
            masks_dir=str(tmp_path / "masks"),
            raw_dir=str(tmp_path / "raw"),
            output_dir=str(tmp_path / "out"),
            channels="1",
            cp_enabled=True,
            cp_enable_sizeshape=True,
            cp_enable_texture=True,
            cp_texture_gray_levels=64,
            gpu_slots_per_device=3,
        )

        req = mock_run_feat.call_args[0][0]
        assert req.cp_enabled is True
        assert req.cp_enable_sizeshape is True
        assert req.cp_enable_texture is True
        assert req.cp_texture_gray_levels == 64
        assert req.gpu_slots_per_device == 3

    @patch("bfs2.features.batch_processor.run_feature_extraction_pipeline")
    def test_features_flags_and_gpu_slots_reach_cp_batch(self, mock_batch, tmp_path):
        """CLI flags + gpu_slots must reach the CP batch's params (full CLI->api->batch path).

        Guards the run_features key-mapping fix: batch_processor reads feat_gpu_slots, not
        gpu_slots_per_device, so the request slot count must be aliased or the CP step is
        stuck at 1 slot (one GPU idle).
        """
        from bfs2.cli import BFS2CLI
        from bfs2.types import FeatureResult

        (tmp_path / "m").mkdir()
        (tmp_path / "r").mkdir()
        mock_batch.return_value = FeatureResult(run_id="t", success=True, num_objects=1, num_features=1)

        BFS2CLI().features(
            masks_dir=str(tmp_path / "m"),
            raw_dir=str(tmp_path / "r"),
            output_dir=str(tmp_path / "out"),
            channels="1",
            cp_enabled=True,
            cp_enable_texture=True,
            gpu_slots_per_device=4,
        )

        params = mock_batch.call_args.kwargs["params"]
        assert params["cp_enabled"] is True
        assert params["cp_enable_texture"] is True
        assert params["feat_gpu_slots"] == 4  # the key batch_processor actually reads
        assert params["gpu_slots"] == 4


class TestCLIPipelineCommand:
    """Tests for pipeline command."""

    @patch("bfs2.cli.run_pipeline")
    def test_pipeline_with_valid_input(self, mock_run_pipe, tmp_path):
        """Test pipeline command with valid input."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import PipelineResult

        # Create test input
        test_file = tmp_path / "test.nd2"
        test_file.touch()

        # Mock the API call
        mock_run_pipe.return_value = PipelineResult(
            run_id="test",
            success=True,
            stages_completed=["segment", "track"],
        )

        cli = BFS2CLI()
        cli.pipeline(
            input_path=str(test_file),
            output_dir=str(tmp_path / "output"),
            stages="segment,track",
        )

        mock_run_pipe.assert_called_once()


class TestCLIParameterParsing:
    """Tests for CLI parameter parsing."""

    def test_parse_channels_string(self):
        """Test parsing comma-separated channels."""
        # Test parsing logic (assuming _parse_list exists or similar)
        channels_str = "DAPI,GFP,mCherry"
        channels = [c.strip() for c in channels_str.split(",")]

        assert channels == ["DAPI", "GFP", "mCherry"]

    def test_parse_stages_string(self):
        """Test parsing comma-separated stages."""
        stages_str = "preprocess,segment,track"
        stages = [s.strip() for s in stages_str.split(",")]

        assert stages == ["preprocess", "segment", "track"]
        assert "segment" in stages

    def test_parse_boolean_flags(self):
        """Test boolean flag parsing."""
        # True values
        assert "True".lower() in ("true", "1", "yes")
        assert "1".lower() in ("true", "1", "yes")
        assert "yes".lower() in ("true", "1", "yes")

        # False values
        assert "False".lower() not in ("true", "1", "yes")
        assert "0".lower() not in ("true", "1", "yes")
        assert "no".lower() not in ("true", "1", "yes")

    def test_tracking_params_csv_matches_gui_defaults(self):
        _repo_root = Path(__file__).resolve().parents[1]
        # DEFAULT_PARAMS literal lives in bfs2.config._default_params (canonical
        # leaf module imported by both the streamlit UI and the streamlit-free
        # bfs2.config.params_io helpers).
        params_py = (_repo_root / "bfs2/config/_default_params.py").read_text(encoding="utf-8")
        csv_path = _repo_root / "bfs2/config/processing_parameters.csv"
        removed_gui_params = {
            "track_chunk_frames",
            "track_prefetch",
            "track_save_lineage",
            "track_save_costs",
        }

        gui_track_params = {
            param: {"value": value, "stage": stage}
            for param, value, stage in re.findall(
                r'"Parameter":\s*"(track_[^"]+)"\s*,\s*"Value":\s*"([^"]*)"\s*,\s*"Stage":\s*"([^"]+)"',
                params_py,
            )
        }

        with csv_path.open(encoding="utf-8", newline="") as handle:
            csv_track_params = {
                row["Parameter"]: {"value": row["Value"], "stage": row["Stage"]}
                for row in csv.DictReader(handle)
                if row["Parameter"].startswith("track_")
            }

        assert csv_track_params == gui_track_params
        assert removed_gui_params.isdisjoint(gui_track_params)
        assert removed_gui_params.isdisjoint(csv_track_params)


class TestCLIBatchLayout:
    """Tests for headless batch layout behavior."""

    @staticmethod
    def _load_default_params() -> dict[str, str]:
        csv_path = Path(__file__).resolve().parents[1] / "bfs2/config/processing_parameters.csv"
        with csv_path.open(encoding="utf-8", newline="") as handle:
            return {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}

    def test_resolve_batch_scene_inputs_filters_by_file_and_scene(self, tmp_path):
        from bfs2.cli import BFS2CLI

        parent = tmp_path / "preprocessed" / "Raw_Crop"
        parent.mkdir(parents=True)
        wanted = parent / "fileA_S1"
        wanted.mkdir()
        (parent / "fileA_S0").mkdir()
        (parent / "fileB_S1").mkdir()

        resolved = BFS2CLI._resolve_batch_scene_inputs(parent, "fileA", "1")

        assert resolved == [wanted]

    @patch("bfs2.cli.run_preprocessing")
    def test_batch_preprocess_uses_shared_project_root(self, mock_run_preprocessing, tmp_path):
        from bfs2.cli import BFS2CLI

        input_file = tmp_path / "fileA.czi"
        input_file.touch()
        project_root = tmp_path / "project"

        mock_run_preprocessing.return_value = MagicMock(success=True)

        params = {
            "label_free_enabled": "false",
            "denoise_enabled": "false",
            "blackref_enabled": "false",
            "blackref_mode": "offset",
            "blackref_pixel_offset": "100",
            "zatt_enabled": "false",
            "zatt_z_model": "exp",
            "crop_enabled": "true",
            "crop_percentage": "100",
            "save_raw": "true",
            "scene": "2",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(input_file),
            output_dir=str(project_root),
            stages=["preprocess"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert isinstance(result, dict) and result.get("success") is True
        request = mock_run_preprocessing.call_args.args[0]
        assert request.output_dir == project_root
        assert request.scenes == [2]

    @patch("bfs2.cli.run_segmentation")
    def test_batch_segment_skips_existing_scene_output(self, mock_run_segmentation, tmp_path):
        from bfs2.cli import BFS2CLI

        project_root = tmp_path / "project"
        scene_dir = project_root / "preprocessed" / "LabelFree_Crop" / "sample_S0"
        scene_dir.mkdir(parents=True)
        (scene_dir / "sample_S0_C1_T0001.tif").touch()

        existing_output_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows" / "sample_S0"
        existing_output_dir.mkdir(parents=True)
        (existing_output_dir / "sample_S0_C1_T0001_cp_masks.tif").touch()  # the mask of the one input file

        params = self._load_default_params()
        params.update(
            {
                "seg_nuclei_input_source": "Label-Free",
                "seg_skip_if_exists": "true",
                "seg_use_cropped": "true",
                "crop_enabled": "true",
                "seg_structure_enable": "false",
                "anisotropy_ratio": "1.0",
                "scene": "0",
                "lf_nuclei_channel_index": "1",
                "seg_nuclei_flow_threshold": "0.0",
                "seg_nuclei_cellprob_threshold": "0.0",
                "seg_nuclei_min_size": "100",
                "seg_nuclei_stitch_threshold": "0.0",
                "seg_anisotropy_override": "true",
                "seg_anisotropy_override_value": "1.0",
                "seg_gpu_slots_per_device": "1",
                "seg_gpu_auto_tune": "false",
            }
        )

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(project_root),
            stages=["segment"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        mock_run_segmentation.assert_not_called()

    @patch("bfs2.cli.run_segmentation")
    def test_batch_segment_honors_legacy_seg_skip_existing_key(self, mock_run_segmentation, tmp_path):
        from bfs2.cli import BFS2CLI

        project_root = tmp_path / "project"
        scene_dir = project_root / "preprocessed" / "LabelFree_Crop" / "sample_S0"
        scene_dir.mkdir(parents=True)
        (scene_dir / "sample_S0_C1_T0001.tif").touch()

        existing_output_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows" / "sample_S0"
        existing_output_dir.mkdir(parents=True)
        (existing_output_dir / "sample_S0_C1_T0001_cp_masks.tif").touch()  # the mask of the one input file

        params = self._load_default_params()
        params.update(
            {
                "seg_nuclei_input_source": "Label-Free",
                "seg_skip_existing": "true",
                "seg_use_cropped": "true",
                "crop_enabled": "true",
                "seg_structure_enable": "false",
                "anisotropy_ratio": "1.0",
                "scene": "0",
                "lf_nuclei_channel_index": "1",
                "seg_nuclei_flow_threshold": "0.0",
                "seg_nuclei_cellprob_threshold": "0.0",
                "seg_nuclei_min_size": "100",
                "seg_nuclei_stitch_threshold": "0.0",
                "seg_anisotropy_override": "true",
                "seg_anisotropy_override_value": "1.0",
            }
        )
        params.pop("seg_skip_if_exists", None)

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(project_root),
            stages=["segment"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        mock_run_segmentation.assert_not_called()

    @pytest.mark.unit
    @patch("bfs2.utils.stop_flag.is_stop_requested", return_value=False)
    @patch("bfs2.utils.stop_flag.clear_stop")
    @patch("bfs2.cli.load_params_csv")
    @patch("bfs2.ui.streamlit_app.params.migrate_params_csv")
    def test_batch_per_row_float_columns_normalized_to_int(
        self,
        _mock_migrate,
        mock_load_params,
        _mock_clear_stop,
        _mock_is_stop_requested,
        tmp_path,
    ):
        """Per-row integer columns stored as float by pandas must become int strings.

        When a dataset CSV has ``tp_start`` / ``scene`` columns and some rows
        contain NaN, pandas up-casts the column to float64. The batch method must
        convert integer-valued floats like 1.0 → "1" so that downstream
        _parse_scene_indices and int(tp_start) don't fail on "1.0".
        """
        import pandas as pd

        from bfs2.cli import BFS2CLI

        params_csv = tmp_path / "processing_parameters.csv"
        params_csv.write_text("Parameter,Value,Stage,Description\n", encoding="utf-8")
        dataset_csv = tmp_path / "dataset.csv"
        # Mix of integer-valued floats and NaN in per-row columns (realistic pandas output)
        pd.DataFrame(
            {
                "scene_path": [
                    str(tmp_path / "fileA.nd2"),
                    str(tmp_path / "fileB.nd2"),
                ],
                "tp_start": [1.0, float("nan")],
                "scene": [2.0, 0.0],
            }
        ).to_csv(dataset_csv, index=False)

        mock_load_params.return_value = {"input_mode": "Single Path", "raw": "stale.nd2"}

        cli = BFS2CLI()
        captured: list[dict] = []

        def _fake_run(*, input_path, output_dir, stages, params, **kwargs):
            captured.append(dict(params))
            return True

        cli._run_batch_pipeline = _fake_run  # type: ignore[method-assign]

        result = cli.batch(
            params_csv=str(params_csv),
            dataset_csv=str(dataset_csv),
            stages="preprocess",
            output_dir=str(tmp_path / "project"),
            gpu=False,
            verbose=False,
        )

        assert result == 0
        assert len(captured) == 2
        # Integer-valued float 1.0 must be "1", not "1.0"
        assert captured[0]["tp_start"] == "1", f"Expected '1', got {captured[0].get('tp_start')!r}"
        assert captured[0]["scene"] == "2", f"Expected '2', got {captured[0].get('scene')!r}"
        # NaN tp_start for row 1 should be absent (skipped)
        assert "tp_start" not in captured[1], "NaN tp_start should be skipped"
        # 0.0 scene for row 1 should be "0", not "0.0"
        assert captured[1]["scene"] == "0", f"Expected '0', got {captured[1].get('scene')!r}"

    @patch("bfs2.utils.stop_flag.is_stop_requested", return_value=False)
    @patch("bfs2.utils.stop_flag.clear_stop")
    @patch("bfs2.cli.load_params_csv")
    @patch("bfs2.ui.streamlit_app.params.migrate_params_csv")
    def test_batch_cli_dataset_csv_overrides_saved_file_list(
        self,
        _mock_migrate,
        mock_load_params,
        _mock_clear_stop,
        _mock_is_stop_requested,
        tmp_path,
    ):
        import pandas as pd

        from bfs2.cli import BFS2CLI

        params_csv = tmp_path / "processing_parameters.csv"
        params_csv.write_text("Parameter,Value,Stage,Description\n", encoding="utf-8")
        dataset_csv = tmp_path / "dataset.csv"
        pd.DataFrame({"path": [str(tmp_path / "fileA.czi")]}).to_csv(dataset_csv, index=False)

        mock_load_params.return_value = {
            "input_mode": "Single Path",
            "raw": "stale_input.czi",
            "file_list_csv": "stale_file_list.csv",
        }

        cli = BFS2CLI()
        captured: dict[str, dict] = {}

        def _fake_run_batch_pipeline(*, input_path, output_dir, stages, params, gpu, verbose, **kwargs):
            captured["params"] = dict(params)
            return True

        cli._run_batch_pipeline = _fake_run_batch_pipeline  # type: ignore[method-assign]

        result = cli.batch(
            params_csv=str(params_csv),
            dataset_csv=str(dataset_csv),
            stages="preprocess",
            output_dir=str(tmp_path / "project"),
            gpu=False,
            verbose=False,
        )

        assert result == 0
        assert captured["params"]["input_mode"] == "CSV File of Paths"
        assert captured["params"]["file_list_csv"] == str(dataset_csv)
        assert captured["params"]["raw"] == str(dataset_csv)

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_accepts_auto_search_radius(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "masks"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=7,
        )

        params = {
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "track_gap_frames": "2",
            "track_min_length": "3",
            "track_anisotropy": "true",
            "anisotropy_ratio": "1.0",
            "track_max_jump_factor": "1.8",
            "track_dist_weight_in_cost": "0.03",
            "track_min_overlap_fraction": "0.05",
            "track_size_weight": "0.0",
            "track_motion_weight": "0.0",
            "track_allow_division": "true",
            "track_max_length": "0",
            "track_min_displacement": "0.0",
            "track_max_displacement": "0.0",
            "track_start_before": "0",
            "track_end_after": "0",
            "track_max_gap_frac": "0.2",
            "track_remove_edge": "true",
            "track_remove_incomplete": "false",
            "track_remove_div_artifacts": "true",
            "track_use_gpu": "false",
            "track_gpu_device": "0",
            "track_gpu_slots_per_device": "1",
            "track_gpu_auto_tune": "true",
            "track_workers": "1",
            "track_chunk_frames": "32",
            "track_prefetch": "2",
            # "csv", not "json": json is not a supported tracking output format
            # (the CSV parameter and api.py both list parquet/csv/hdf5), and it
            # used to fall through to CSV silently. This test is about the
            # search radius; the format is incidental.
            "track_output_format": "csv",
            "track_save_lineage": "true",
            "track_save_costs": "false",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.search_radius == "auto"

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_uses_defaults_for_missing_optional_tracking_params(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "masks"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=3,
        )

        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.search_radius == "auto"
        assert request.appearance_weight == 0.03
        assert request.intensity_image_folder == ""
        assert request.num_workers == 8
        assert request.output_format == "csv"  # the registry's track_output_format, not the old parquet fallback
        assert request.save_lineage is True
        assert request.save_cost_matrix is False

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_uses_explicit_track_masks_folder(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=4,
        )

        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "track_masks_folder": "segmented/LabelFree_Crop_3d_flows",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.masks_dir == masks_dir

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_falls_back_to_saved_seg_output_folder(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=4,
        )

        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "seg_output_folder": "LabelFree_Crop_3d_flows",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.masks_dir == masks_dir

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_ignores_placeholder_labelfree_folder_and_uses_seg_output_folder(
        self, mock_run_tracking, tmp_path
    ):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=4,
        )

        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "track_masks_folder": "segmented/LabelFree",
            "track_mask_channel_index": "2",
            "seg_output_folder": "LabelFree_Crop_3d_flows",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.masks_dir == masks_dir
        assert request.nuclei_channel_index == 2

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_uses_gui_tracking_output_dir(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        masks_dir.mkdir(parents=True)

        mock_run_tracking.return_value = TrackingResult(
            run_id="test",
            success=True,
            num_tracks=4,
        )

        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "seg_output_folder": "LabelFree_Crop_3d_flows",
            "track_skip_existing": "false",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.output_dir == project_root / "tracked" / "LabelFree_Crop_3d_flows_tracked"

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_skips_existing_tracking_output(self, mock_run_tracking, tmp_path):
        from bfs2.cli import BFS2CLI

        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        masks_dir.mkdir(parents=True)
        tracked_dir = project_root / "tracked" / "LabelFree_Crop_3d_flows_tracked" / "sample_S0_C2"
        tracked_dir.mkdir(parents=True)
        (tracked_dir / "tracking_data.json").write_text("{}", encoding="utf-8")

        params = {
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "seg_output_folder": "LabelFree_Crop_3d_flows",
            "track_skip_existing": "true",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        mock_run_tracking.assert_not_called()

    @staticmethod
    def _project_with_tracked_positions(tmp_path, tracked: tuple[str, ...]):
        """Masks for two positions; ``tracked`` are the ones that already have tracking output."""
        project_root = tmp_path / "project"
        masks_dir = project_root / "segmented" / "LabelFree_Crop_3d_flows"
        for scene in ("sample_S0", "sample_S1"):
            (masks_dir / scene).mkdir(parents=True)
            (masks_dir / scene / f"{scene}_C2_T0001_cp_masks.tif").touch()
        for scene in tracked:
            position_dir = project_root / "tracked" / "LabelFree_Crop_3d_flows_tracked" / scene
            position_dir.mkdir(parents=True)
            for name in ("tracking_data.json", "object_id_to_track_id.csv"):
                (position_dir / name).write_text("{}", encoding="utf-8")
        params = {
            "anisotropy_ratio": "1.0",  # tracking requires a defined z-scale (no silent 1.0)
            "track_physical_units": "false",
            "track_search_radius": "auto",
            "seg_output_folder": "LabelFree_Crop_3d_flows",
            "track_skip_existing": "true",
        }
        return project_root, params

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_tracks_the_positions_without_output(self, mock_run_tracking, tmp_path, capsys):
        """Skip if exists is per position: one tracked position used to skip the stage for all of them."""
        from bfs2.cli import BFS2CLI
        from bfs2.types import TrackingResult

        project_root, params = self._project_with_tracked_positions(tmp_path, tracked=("sample_S0",))
        mock_run_tracking.return_value = TrackingResult(run_id="test", success=True, num_tracks=4)

        result = BFS2CLI()._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_tracking.call_args.args[0]
        assert request.skip_existing is True  # run_tracking leaves sample_S0 as it is
        assert "1 position(s) already have tracking output" in capsys.readouterr().out

    @patch("bfs2.cli.run_tracking")
    def test_batch_track_skips_when_every_position_has_output(self, mock_run_tracking, tmp_path, capsys):
        from bfs2.cli import BFS2CLI

        project_root, params = self._project_with_tracked_positions(tmp_path, tracked=("sample_S0", "sample_S1"))

        result = BFS2CLI()._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        mock_run_tracking.assert_not_called()
        assert "Tracking output exists" in capsys.readouterr().out

    @patch("bfs2.cli.run_features")
    def test_batch_features_skips_existing_output(self, mock_run_features, tmp_path):
        from bfs2.cli import BFS2CLI

        project_root = tmp_path / "project"
        features_dir = project_root / "features"
        features_dir.mkdir(parents=True)
        existing_features = features_dir / "LabelFree_Crop_features_20260320_150000.parquet"
        existing_features.write_text("stub", encoding="utf-8")

        params = {
            "feat_input_source": "preprocessed/LabelFree_Crop",
            "feat_skip_if_exists": "true",
            "feature_output_format": "parquet",
        }

        cli = BFS2CLI()
        result = cli._run_batch_pipeline(
            input_path=str(tmp_path / "dummy_input.nd2"),
            output_dir=str(project_root),
            stages=["features"],
            params=params,
            gpu=False,
            verbose=False,
        )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        mock_run_features.assert_not_called()

    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_expands_container_target_into_all_tiff_subdirs(self, mock_convert_folder, tmp_path):
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_crop = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        denoised_crop = project / "preprocessed" / "FixedOffsetCorrected_Denoised_Crop" / "fileA_S0"
        foc_crop = project / "preprocessed" / "FixedOffsetCorrected_Crop" / "fileA_S0"
        lf_crop = project / "preprocessed" / "LabelFree_Crop" / "fileA_S0"
        raw_crop.mkdir(parents=True)
        denoised_crop.mkdir(parents=True)
        foc_crop.mkdir(parents=True)
        lf_crop.mkdir(parents=True)
        (raw_crop / "img_C0_T0001.tif").touch()
        (denoised_crop / "img_C0_T0001.tif").touch()
        (foc_crop / "img_C0_T0001.tif").touch()
        (lf_crop / "img_C2_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            selected_tiff_targets=["preprocessed"],
        )

        assert ok is True
        converted_inputs = {Path(call.kwargs["input_dir"]).name for call in mock_convert_folder.call_args_list}
        assert converted_inputs == {
            "FixedOffsetCorrected_Crop",
            "FixedOffsetCorrected_Denoised_Crop",
            "LabelFree_Crop",
            "Raw_Crop",
        }

    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_treats_label_free_as_image_folder(self, mock_convert_folder, tmp_path):
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_crop = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        lf_crop = project / "preprocessed" / "LabelFree_Crop" / "fileA_S0"
        raw_crop.mkdir(parents=True)
        lf_crop.mkdir(parents=True)
        (raw_crop / "img_C0_T0001.tif").touch()
        (lf_crop / "img_C2_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=True,
            include_mask_folders=False,
        )

        assert ok is True
        converted_inputs = {Path(call.kwargs["input_dir"]).name for call in mock_convert_folder.call_args_list}
        assert converted_inputs == {"Raw_Crop", "LabelFree_Crop"}

    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_auto_discovers_tracked_mask_folder(self, mock_convert_folder, tmp_path):
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        tracked_scene = project / "tracked" / "LabelFree_Crop_3d_flows_tracked" / "fileA_S0_C2"
        tracked_scene.mkdir(parents=True)
        (tracked_scene / "fileA_S0_C2_tracked.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=False,
            include_mask_folders=True,
        )

        assert ok is True
        converted_inputs = {
            Path(call.kwargs["input_dir"]).relative_to(project).as_posix()
            for call in mock_convert_folder.call_args_list
        }
        assert converted_inputs == {"tracked/LabelFree_Crop_3d_flows_tracked"}

    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_warns_when_saved_selection_omits_preprocessed_children(
        self,
        mock_convert_folder,
        tmp_path,
        capsys,
    ):
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_crop = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        denoised_crop = project / "preprocessed" / "FixedOffsetCorrected_Denoised_Crop" / "fileA_S0"
        lf_crop = project / "preprocessed" / "LabelFree_Crop" / "fileA_S0"
        raw_crop.mkdir(parents=True)
        denoised_crop.mkdir(parents=True)
        lf_crop.mkdir(parents=True)
        (raw_crop / "img_C0_T0001.tif").touch()
        (denoised_crop / "img_C0_T0001.tif").touch()
        (lf_crop / "img_C2_T0001.tif").touch()

        cli = BFS2CLI()
        # Use include_mask_folders=False to force the explicit tiff targets path
        # (when both include flags are True, auto-discovery is used instead).
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            selected_tiff_targets=["preprocessed/Raw_Crop"],
            include_mask_folders=False,
        )

        captured = capsys.readouterr()

        assert ok is True
        assert "saved TIFF target selection under preprocessed omits 2 TIFF folder(s)" in captured.out
        assert "FixedOffsetCorrected_Denoised_Crop" in captured.out
        assert "LabelFree_Crop" in captured.out

    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_selected_zarr_dirs_do_not_narrow_conversion(self, mock_convert_folder, tmp_path):
        """``selected_zarr_dirs`` lists stores that already exist, so letting it
        pick conversion targets meant a project converted only what some earlier
        run had converted — silently, and headlessly."""
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_crop = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        denoised_crop = project / "preprocessed" / "FixedOffsetCorrected_Denoised_Crop" / "fileA_S0"
        pre_lf_crop = project / "preprocessed" / "LabelFree_Crop" / "fileA_S0"
        seg_lf_crop = project / "segmented" / "LabelFree_Crop_3d_flows" / "fileA_S0"
        raw_crop.mkdir(parents=True)
        denoised_crop.mkdir(parents=True)
        pre_lf_crop.mkdir(parents=True)
        seg_lf_crop.mkdir(parents=True)
        (raw_crop / "img_C0_T0001.tif").touch()
        (denoised_crop / "img_C0_T0001.tif").touch()
        (pre_lf_crop / "img_C2_T0001.tif").touch()
        (seg_lf_crop / "mask_C2_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            selected_zarr_dirs=["ZarrOut/preprocessed/FixedOffsetCorrected_Denoised_Crop"],
        )

        assert ok is True
        converted_inputs = {
            Path(call.kwargs["input_dir"]).relative_to(project).as_posix()
            for call in mock_convert_folder.call_args_list
        }
        assert converted_inputs == {
            "preprocessed/Raw_Crop",
            "preprocessed/FixedOffsetCorrected_Denoised_Crop",
            "preprocessed/LabelFree_Crop",
            "segmented/LabelFree_Crop_3d_flows",
        }


class TestDiscoverProjectArtifacts:
    """Tests for _discover_project_artifacts static method."""

    @pytest.mark.unit
    def test_finds_features_parquet_files(self, tmp_path):
        """Test that features parquet files are discovered."""
        from bfs2.cli import BFS2CLI

        features_dir = tmp_path / "FEATURES"
        features_dir.mkdir()
        (features_dir / "morphology.parquet").touch()
        (features_dir / "intensity.parquet").touch()

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        parquet_names = {a["name"] for a in artifacts if a["artifact_group"] == "features"}
        assert "morphology" in parquet_names
        assert "intensity" in parquet_names

    @pytest.mark.unit
    def test_finds_classification_outputs(self, tmp_path):
        """Test that classification CSV/outputs are discovered."""
        from bfs2.cli import BFS2CLI

        cls_dir = tmp_path / "CLASSIFICATION"
        cls_dir.mkdir()
        (cls_dir / "predictions.csv").touch()

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        cls_artifacts = [a for a in artifacts if a["artifact_group"] == "classification"]
        assert len(cls_artifacts) == 1
        assert cls_artifacts[0]["name"] == "predictions"

    @pytest.mark.unit
    def test_finds_tracking_csvs(self, tmp_path):
        """Test that tracking CSV files are discovered."""
        from bfs2.cli import BFS2CLI

        track_dir = tmp_path / "tracked"
        track_dir.mkdir()
        (track_dir / "track_results.csv").touch()

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        track_artifacts = [a for a in artifacts if a["artifact_group"] == "tracking"]
        assert len(track_artifacts) == 1
        assert track_artifacts[0]["name"] == "track_results"

    @pytest.mark.unit
    def test_ignores_zarr_files(self, tmp_path):
        """Test that files inside .zarr directories are excluded."""
        from bfs2.cli import BFS2CLI

        zarr_dir = tmp_path / "FEATURES" / "output.zarr"
        zarr_dir.mkdir(parents=True)
        (zarr_dir / ".zarray").touch()
        (zarr_dir / "0").touch()

        # Also add a real file so the function has something to find
        features_dir = tmp_path / "FEATURES"
        (features_dir / "summary.csv").touch()

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        zarr_paths = [a for a in artifacts if ".zarr" in a["path"]]
        assert len(zarr_paths) == 0

        csv_artifacts = [a for a in artifacts if a["name"] == "summary"]
        assert len(csv_artifacts) == 1

    @pytest.mark.unit
    def test_empty_project_returns_empty_list(self, tmp_path):
        """Test that an empty project directory returns no artifacts."""
        from bfs2.cli import BFS2CLI

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        assert artifacts == []

    @pytest.mark.unit
    def test_deduplicates_across_groups(self, tmp_path):
        """Test that the same file is not listed twice (e.g., features/ and FEATURES/)."""
        from bfs2.cli import BFS2CLI

        # Both lowercase and uppercase feature dirs with same file
        for dirname in ("features", "FEATURES"):
            d = tmp_path / dirname
            d.mkdir(exist_ok=True)
            (d / "stats.parquet").touch()

        artifacts = BFS2CLI._discover_project_artifacts(tmp_path)

        # Each physical file should appear exactly once
        paths = [a["path"] for a in artifacts]
        assert len(paths) == len(set(paths))


class TestAutoDiscoveryFlag:
    """Tests for _use_auto_discovery logic in _do_postprocess."""

    @pytest.mark.unit
    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_auto_discovery_when_both_include_flags_and_no_zarr_dirs(self, mock_convert_folder, tmp_path):
        """When include_image_folders=True, include_mask_folders=True, and no
        selected_zarr_dirs, auto-discovery should be used even if
        selected_tiff_targets is non-empty."""
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_dir = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        raw_dir.mkdir(parents=True)
        (raw_dir / "fileA_S0_C0_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=True,
            include_mask_folders=True,
            selected_zarr_dirs=None,
            # Even with tiff targets, auto-discovery should take precedence
            selected_tiff_targets=["preprocessed/Raw_Crop/fileA_S0"],
        )

        assert ok is True
        # convert_folder should have been called (auto-discovery found the dir)
        assert mock_convert_folder.call_count >= 1

    @pytest.mark.unit
    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_auto_discovery_still_runs_when_zarr_dirs_are_selected(self, mock_convert_folder, tmp_path):
        """A packaging selection must not switch conversion off auto-discovery."""
        from bfs2.cli import BFS2CLI

        project = tmp_path / "project"
        raw_dir = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        other_dir = project / "preprocessed" / "LabelFree_Crop" / "fileA_S0"
        raw_dir.mkdir(parents=True)
        other_dir.mkdir(parents=True)
        (raw_dir / "fileA_S0_C0_T0001.tif").touch()
        (other_dir / "fileA_S0_C2_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=True,
            include_mask_folders=True,
            selected_zarr_dirs=["ZarrOut/preprocessed/Raw_Crop"],
        )

        assert ok is True
        converted_inputs = {
            Path(call.kwargs["input_dir"]).relative_to(project).as_posix()
            for call in mock_convert_folder.call_args_list
        }
        assert converted_inputs == {"preprocessed/Raw_Crop", "preprocessed/LabelFree_Crop"}


class TestPostprocessReportsConversionFailures:
    """``convert_folder`` reports per-item failures in its summary, not by raising."""

    @pytest.mark.unit
    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_fails_when_convert_folder_reports_failures(self, mock_convert_folder, tmp_path, capsys):
        """Test that a folder whose conversion partly failed is not reported as converted.

        The CLI discarded the summary, so a run where every position failed still
        printed "<folder> converted" and returned success — and ``bfs postprocess``
        exited 0.
        """
        from bfs2.cli import BFS2CLI

        mock_convert_folder.return_value = {
            "status": "failed",
            "total": 3,
            "success": 1,
            "failed": 2,
            "failed_positions": [("Position_S1", "FAILED: boom"), ("Position_S2", "FAILED: boom")],
        }

        project = tmp_path / "project"
        raw_dir = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        raw_dir.mkdir(parents=True)
        (raw_dir / "fileA_S0_C0_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=True,
            include_mask_folders=True,
            selected_zarr_dirs=None,
        )

        assert mock_convert_folder.call_count >= 1
        assert ok is False, "a conversion that reported status='failed' was accepted as success"
        out = capsys.readouterr().out
        assert "Conversion failed for" in out
        assert "2 failed, 1 succeeded" in out
        # "<label> converted" is the success line; it must not appear alongside it.
        assert not re.search(r"^\s+\S+ converted$", out, re.MULTILINE), (
            f"the folder was reported as converted despite status='failed':\n{out}"
        )

    @pytest.mark.unit
    @patch("bfs2.postprocessing.omezarr_converter.convert_folder")
    def test_do_postprocess_succeeds_when_convert_folder_reports_completed(self, mock_convert_folder, tmp_path):
        """Test that a clean summary still reports success."""
        from bfs2.cli import BFS2CLI

        mock_convert_folder.return_value = {"status": "completed", "total": 3, "success": 3, "failed": 0}

        project = tmp_path / "project"
        raw_dir = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
        raw_dir.mkdir(parents=True)
        (raw_dir / "fileA_S0_C0_T0001.tif").touch()

        cli = BFS2CLI()
        ok = cli._do_postprocess(
            project_path=project,
            output_dir_name="ZarrOut",
            include_image_folders=True,
            include_mask_folders=True,
            selected_zarr_dirs=None,
        )

        assert ok is True


class TestTimepointClamping:
    """Tests for timepoint clamping logic in _run_batch_pipeline."""

    _BASE_PREPROCESS_PARAMS = {
        "label_free_enabled": "false",
        "denoise_enabled": "false",
        "blackref_enabled": "false",
        "blackref_mode": "offset",
        "blackref_pixel_offset": "100",
        "zatt_enabled": "false",
        "zatt_z_model": "exp",
        "crop_enabled": "false",
        "crop_percentage": "100",
        "save_raw": "true",
    }

    @pytest.mark.unit
    @patch("bfs2.cli.run_preprocessing")
    def test_tp_end_clamped_to_file_timepoint_count(self, mock_run_preprocess, tmp_path):
        """Test that tp_end is clamped when it exceeds the file's actual timepoints."""
        from bfs2.cli import BFS2CLI

        input_file = tmp_path / "sample.nd2"
        input_file.touch()
        project_root = tmp_path / "project"

        mock_run_preprocess.return_value = MagicMock(success=True)

        mock_meta = MagicMock()
        mock_meta.num_timepoints = 5

        params = {**self._BASE_PREPROCESS_PARAMS, "tp_start": "1", "tp_end": "20"}

        cli = BFS2CLI()

        with patch("bfs2.io.metadata_extractor.extract_metadata", return_value=mock_meta):
            result = cli._run_batch_pipeline(
                input_path=str(input_file),
                output_dir=str(project_root),
                stages=["preprocess"],
                params=params,
                gpu=False,
                verbose=False,
            )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_preprocess.call_args.args[0]
        # Timepoints should be clamped to 1..5
        assert request.timepoints == [1, 2, 3, 4, 5]

    @pytest.mark.unit
    @patch("bfs2.cli.run_preprocessing")
    def test_tp_end_not_clamped_when_within_range(self, mock_run_preprocess, tmp_path):
        """Test that tp_end is not clamped when it's within the file's range."""
        from bfs2.cli import BFS2CLI

        input_file = tmp_path / "sample.nd2"
        input_file.touch()
        project_root = tmp_path / "project"

        mock_run_preprocess.return_value = MagicMock(success=True)

        mock_meta = MagicMock()
        mock_meta.num_timepoints = 100

        params = {**self._BASE_PREPROCESS_PARAMS, "tp_start": "1", "tp_end": "10"}

        cli = BFS2CLI()

        with patch("bfs2.io.metadata_extractor.extract_metadata", return_value=mock_meta):
            result = cli._run_batch_pipeline(
                input_path=str(input_file),
                output_dir=str(project_root),
                stages=["preprocess"],
                params=params,
                gpu=False,
                verbose=False,
            )

        assert (isinstance(result, dict) and result.get("success")) or result is True
        request = mock_run_preprocess.call_args.args[0]
        assert request.timepoints == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


class TestResolvePredictionsPath:
    """Tests for _resolve_predictions_path helper."""

    @pytest.mark.unit
    def test_resolve_predictions_path_explicit_absolute(self, tmp_path):
        """Explicit absolute path that exists is returned as-is."""
        from bfs2.cli import _resolve_predictions_path

        pred_file = tmp_path / "predictions.csv"
        pred_file.write_text("label,pred\n")
        params = {"phenotype_split_predictions": str(pred_file)}
        assert _resolve_predictions_path(tmp_path, params) == str(pred_file)

    @pytest.mark.unit
    def test_resolve_predictions_path_explicit_relative_to_project_root(self, tmp_path):
        """Explicit relative path is resolved against project_root, not CWD."""
        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()
        pred_file = cls_dir / "predictions.csv"
        pred_file.write_text("label,pred\n")

        params = {"phenotype_split_predictions": "classification/predictions.csv"}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(pred_file)

    @pytest.mark.unit
    def test_resolve_predictions_path_artifact_takes_priority_over_auto_detect(self, tmp_path):
        """predictions_artifact from classify stage is used over auto-detected newest file."""
        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()
        # Auto-detect candidate (would be picked without artifact)
        auto_file = cls_dir / "predictions_fileB.csv"
        auto_file.write_text("label,pred\n")

        # Artifact from this file's classify run
        artifact_file = cls_dir / "predictions_fileA.csv"
        artifact_file.write_text("label,pred\n")

        params = {}
        result = _resolve_predictions_path(tmp_path, params, predictions_artifact=artifact_file)
        assert result == str(artifact_file)

    @pytest.mark.unit
    def test_resolve_predictions_path_auto_detect_fallback(self, tmp_path):
        """Auto-detect fallback finds newest predictions*.csv when no explicit param or artifact."""
        import time

        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()
        old_file = cls_dir / "predictions_old.csv"
        old_file.write_text("label,pred\n")
        time.sleep(0.01)
        new_file = cls_dir / "predictions_new.csv"
        new_file.write_text("label,pred\n")

        result = _resolve_predictions_path(tmp_path, {})
        assert result == str(new_file)

    @pytest.mark.unit
    def test_resolve_predictions_path_returns_none_when_nothing_found(self, tmp_path):
        """Returns None when no explicit path, no artifact, and no classification dir."""
        from bfs2.cli import _resolve_predictions_path

        result = _resolve_predictions_path(tmp_path, {})
        assert result is None


class TestParseGpuDevicesParamRaw:
    """Unit tests for _parse_gpu_devices_param_raw."""

    @pytest.mark.unit
    def test_none_and_empty_return_none(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        assert _parse_gpu_devices_param_raw(None) is None
        assert _parse_gpu_devices_param_raw("") is None
        assert _parse_gpu_devices_param_raw("   ") is None

    @pytest.mark.unit
    def test_numeric_list(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        assert _parse_gpu_devices_param_raw("0") == [0]
        assert _parse_gpu_devices_param_raw("0,1") == [0, 1]
        assert _parse_gpu_devices_param_raw("0, 1, 2") == [0, 1, 2]

    @pytest.mark.unit
    def test_fire_tuple_and_int_inputs(self):
        """Fire parses --gpu-devices 0,1 into a tuple and 0 into an int."""
        from bfs2.cli import _parse_gpu_devices_param_raw

        assert _parse_gpu_devices_param_raw((0, 1)) == [0, 1]
        assert _parse_gpu_devices_param_raw([1, 2]) == [1, 2]
        assert _parse_gpu_devices_param_raw(0) == [0]

    @pytest.mark.unit
    def test_auto_expands_to_all_gpus(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        with patch("bfs2.utils.gpu_scheduler.detect_available_gpu_count", return_value=3):
            assert _parse_gpu_devices_param_raw("auto") == [0, 1, 2]
            assert _parse_gpu_devices_param_raw("AUTO") == [0, 1, 2]
            assert _parse_gpu_devices_param_raw(" auto ") == [0, 1, 2]

    @pytest.mark.unit
    def test_auto_with_no_gpus_falls_back_to_zero(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        with patch("bfs2.utils.gpu_scheduler.detect_available_gpu_count", return_value=0):
            assert _parse_gpu_devices_param_raw("auto") == [0]

    @pytest.mark.unit
    def test_invalid_string_raises_valueerror(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        with pytest.raises(ValueError, match="expected comma-separated integers or 'auto'"):
            _parse_gpu_devices_param_raw("bogus")

    @pytest.mark.unit
    def test_negative_id_raises_valueerror(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        with pytest.raises(ValueError, match="device ids must be >= 0"):
            _parse_gpu_devices_param_raw("-1")
        with pytest.raises(ValueError, match="device ids must be >= 0"):
            _parse_gpu_devices_param_raw("0, -1")
        with pytest.raises(ValueError, match="device ids must be >= 0"):
            _parse_gpu_devices_param_raw(" -2 ")

    @pytest.mark.unit
    def test_duplicate_ids_deduplicated_preserving_order(self):
        from bfs2.cli import _parse_gpu_devices_param_raw

        assert _parse_gpu_devices_param_raw("0,0") == [0]
        assert _parse_gpu_devices_param_raw("0, 0, 1") == [0, 1]
        assert _parse_gpu_devices_param_raw("1, 0, 1, 0") == [1, 0]


class TestResolveLabelfreeOutputDir:
    """Tests for the label-free output-dir sentinel resolution."""

    @pytest.mark.unit
    def test_sentinel_with_projects_uses_first_project(self, tmp_path):
        from bfs2.cli import _resolve_labelfree_output_dir

        proj_a = tmp_path / "proj_a"
        proj_b = tmp_path / "proj_b"
        result = _resolve_labelfree_output_dir("project", [proj_a, proj_b], [])

        assert result == proj_a.resolve()

    @pytest.mark.unit
    def test_sentinel_with_only_dataset_dirs_uses_first_dataset_dir(self, tmp_path):
        from bfs2.cli import _resolve_labelfree_output_dir

        ds_a = tmp_path / "ds_a"
        ds_b = tmp_path / "ds_b"
        result = _resolve_labelfree_output_dir("project", [], [ds_a, ds_b])

        assert result == ds_a.resolve()

    @pytest.mark.unit
    def test_sentinel_with_neither_falls_back_to_cwd(self):
        from bfs2.cli import _resolve_labelfree_output_dir

        result = _resolve_labelfree_output_dir("project", [], [])

        assert result == Path.cwd().resolve()

    @pytest.mark.unit
    def test_sentinel_training_csv_only_uses_first_csv_project(self, tmp_path):
        from bfs2.cli import _resolve_labelfree_output_dir

        proj_a = tmp_path / "proj_a"
        proj_b = tmp_path / "proj_b"
        csv_path = tmp_path / "train.csv"
        csv_path.write_text(f"project_path\n{proj_a}\n{proj_b}\n")

        # No project_dirs / dataset_dirs: must anchor on the first CSV project, not cwd.
        result = _resolve_labelfree_output_dir("project", [], [], training_csv=csv_path)

        assert result == proj_a.resolve()

    @pytest.mark.unit
    def test_sentinel_explicit_projects_win_over_training_csv(self, tmp_path):
        from bfs2.cli import _resolve_labelfree_output_dir

        explicit_proj = tmp_path / "explicit_proj"
        csv_path = tmp_path / "train.csv"
        csv_path.write_text(f"project_path\n{tmp_path / 'csv_proj'}\n")

        result = _resolve_labelfree_output_dir("project", [explicit_proj], [], training_csv=csv_path)

        assert result == explicit_proj.resolve()

    @pytest.mark.unit
    def test_explicit_path_is_resolved_unchanged(self, tmp_path):
        from bfs2.cli import _resolve_labelfree_output_dir

        explicit = tmp_path / "custom_out"
        result = _resolve_labelfree_output_dir(str(explicit), [tmp_path / "proj"], [tmp_path / "ds"])

        assert result == explicit.resolve()
