"""
Tests for I/O Modules (Parquet schemas, feature writers, manifests).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class TestFeatureSchema:
    """Tests for PyArrow feature schemas."""

    def test_object_schema_exists(self):
        """Test OBJECT_SCHEMA is defined."""
        from bfs2.io.feature_schema import OBJECT_SCHEMA

        assert OBJECT_SCHEMA is not None
        # Should have expected fields
        field_names = [f.name for f in OBJECT_SCHEMA]
        assert "object_id" in field_names or "track_id" in field_names

    def test_track_schema_exists(self):
        """Test TRACK_SCHEMA is defined."""
        from bfs2.io.feature_schema import TRACK_SCHEMA

        assert TRACK_SCHEMA is not None

    def test_event_schema_exists(self):
        """Test EVENT_SCHEMA is defined."""
        from bfs2.io.feature_schema import EVENT_SCHEMA

        assert EVENT_SCHEMA is not None


class TestFeatureWriter:
    """Tests for feature table writers."""

    def test_feature_writer_init(self, tmp_path):
        """Test FeatureTableWriter is abstract base class."""
        import abc

        from bfs2.io.feature_writer import FeatureTableWriter, ParquetDatasetWriter

        # FeatureTableWriter is an abstract base class
        assert issubclass(FeatureTableWriter, abc.ABC)

        # Can create ParquetDatasetWriter
        writer = ParquetDatasetWriter(output_dir=tmp_path)
        assert writer is not None

    def test_parquet_dataset_writer(self, tmp_path):
        """Test ParquetDatasetWriter basic operations."""
        from bfs2.io.feature_writer import ParquetDatasetWriter

        output_dir = tmp_path / "features"
        writer = ParquetDatasetWriter(output_dir=output_dir)

        # Create test data
        df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "timepoint": [0, 0, 0],
                "area": [100.0, 150.0, 200.0],
                "intensity_mean": [50.0, 60.0, 70.0],
            }
        )

        writer.write_chunk(df)
        writer.finalize()

        # Verify directory was created
        assert output_dir.exists()

    def test_csv_chunk_writer(self, tmp_path):
        """Test CsvChunkWriter basic operations."""
        from bfs2.io.feature_writer import CsvChunkWriter

        output_path = tmp_path / "features.csv"
        writer = CsvChunkWriter(output_path=output_path)

        # Create test data
        df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "timepoint": [0, 0, 0],
                "area": [100.0, 150.0, 200.0],
            }
        )

        writer.write_chunk(df)
        writer.finalize()

        # Verify file was created
        assert output_path.exists()

        # Verify content
        result = pd.read_csv(output_path)
        assert len(result) == 3


class TestRunManifest:
    """Tests for run manifest generation."""

    def test_run_manifest_creation(self):
        """Test RunManifest dataclass creation."""
        from bfs2.io.manifest import RunManifest

        manifest = RunManifest(
            run_id="test_run_001",
            analysis_id="analysis_001",
            stage="segmentation",
            started_at="2024-01-01T10:00:00",
            completed_at="2024-01-01T10:30:00",
        )

        assert manifest.run_id == "test_run_001"
        assert manifest.stage == "segmentation"

    def test_write_run_manifest(self, tmp_path):
        """Test writing run manifest to file."""
        from bfs2.io.manifest import write_run_manifest
        from bfs2.types import SegmentationRequest, SegmentationResult

        request = SegmentationRequest(
            input_path=tmp_path / "input.tif",
            channel="DAPI",
            output_dir=tmp_path,
        )

        result = SegmentationResult(
            run_id="test_run",
            success=True,
            num_objects=100,
        )

        manifest_path = write_run_manifest(request, result)

        # Verify manifest was created
        assert manifest_path is None or manifest_path.exists()

    def test_get_git_info(self):
        """Test getting git repository info."""
        from bfs2.io.manifest import get_git_info

        info = get_git_info()
        # Should return dict even if not in git repo
        assert isinstance(info, dict)

    def test_get_gpu_info(self):
        """Test getting GPU info."""
        from bfs2.io.manifest import get_gpu_info

        info = get_gpu_info()
        assert isinstance(info, dict)
        # Should have cuda_available key
        assert "cuda_available" in info or "available" in info or info == {}


class TestMetadataExtractor:
    """Tests for file metadata extraction."""

    def test_metadata_extractor_import(self):
        """Test metadata extractor imports correctly."""
        from bfs2.io.metadata_extractor import extract_metadata

        assert extract_metadata is not None

    @pytest.mark.unit
    def test_get_bioimage_class_bioio_available_returns_class(self, monkeypatch):
        """Test that _get_bioimage_class returns the BioImage class when bioio is available."""
        import sys
        import types

        from bfs2.io.metadata_extractor import _get_bioimage_class

        # Create a fake bioio module with a BioImage class
        fake_bioio = types.ModuleType("bioio")

        class FakeBioImage:
            pass

        fake_bioio.BioImage = FakeBioImage  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

        cls, err = _get_bioimage_class()
        assert cls is FakeBioImage
        assert err is None

    @pytest.mark.unit
    def test_get_bioimage_class_import_fails_returns_none_and_error(self, monkeypatch):
        """Test that _get_bioimage_class returns None and ImportError when bioio import fails."""
        import builtins
        import sys

        from bfs2.io.metadata_extractor import _get_bioimage_class

        # Remove cached bioio module so import is retried
        monkeypatch.delitem(sys.modules, "bioio", raising=False)
        monkeypatch.delitem(sys.modules, "bioio_base", raising=False)

        real_import = builtins.__import__

        def fail_import(name, *args, **kwargs):
            if name == "bioio":
                raise ImportError("no bioio")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_import)
        cls, err = _get_bioimage_class()
        assert cls is None
        assert isinstance(err, ImportError)

    @pytest.mark.unit
    def test_get_bioimage_class_attribute_error_returns_none_and_error(self, monkeypatch):
        """Test that _get_bioimage_class returns None and the original exception when bioio raises non-ImportError."""
        import builtins
        import sys

        from bfs2.io.metadata_extractor import _get_bioimage_class

        monkeypatch.delitem(sys.modules, "bioio", raising=False)
        monkeypatch.delitem(sys.modules, "bioio_base", raising=False)

        real_import = builtins.__import__

        def fail_import(name, *args, **kwargs):
            if name == "bioio":
                raise AttributeError("'LoadedDL' object has no attribute 'found_via'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_import)
        cls, err = _get_bioimage_class()
        assert cls is None
        assert isinstance(err, AttributeError)


_CZI_SCENE_XML = """<ImageDocument><Metadata><Information><Image><Dimensions>
  <Channels>
    <Channel Name="EGFP"/>
    <Channel Name="mScarlet3"/>
  </Channels>
  <S><Scenes>
    <Scene Index="65" Name="P1"><Shape Name="D9"/></Scene>
    <Scene Index="66" Name="P2"/>
  </Scenes></S>
</Dimensions></Image></Information></Metadata></ImageDocument>"""


def _install_fake_czi_reader(monkeypatch, **overrides):
    """Install a fake ``bfs2.io.czi_reader`` (pylibczirw is absent in CI)."""
    import sys
    import types

    attrs = {
        "num_channels": 2,
        "num_timepoints": 3,
        "num_z": 4,
        "num_scenes": 2,
        "scene_indices": [65, 66],
        "pixel_size_xy": 0.325,
        "pixel_size_y": 0.325,
        "pixel_size_z": 1.0,
    }
    attrs.update(overrides)

    class _FakeCZIReader:
        def __init__(self, _path):
            for key, value in attrs.items():
                setattr(self, key, value)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scene_shape(self, _s=0):
            return 128, 256

        def get_xml_metadata(self):
            return _CZI_SCENE_XML

    fake = types.ModuleType("bfs2.io.czi_reader")
    fake.CZIReader = _FakeCZIReader
    monkeypatch.setitem(sys.modules, "bfs2.io.czi_reader", fake)


@pytest.mark.unit
class TestExtractMetadataCzi:
    """The CZI fast path reads via pylibczirw, never the GPL bioio-czi plugin."""

    def test_czi_metadata_read_without_bioio(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_czi

        _install_fake_czi_reader(monkeypatch)
        meta = _extract_metadata_czi("sample.czi")

        assert meta.file_type == "czi"
        assert meta.dims == "TCZYX"
        assert meta.shape == (3, 2, 4, 128, 256)
        assert (meta.n_timepoints, meta.n_channels, meta.n_scenes) == (3, 2, 2)
        assert meta.voxel_size_z_um == 1.0
        assert meta.channel_names == ["EGFP", "mScarlet3"]
        # Scene 65 carries a well-plate Shape name; 66 does not.
        assert meta.scene_names == ["P1-D9", "P2"]

    def test_czi_metadata_scene_selection_narrows_scene_names(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_czi

        _install_fake_czi_reader(monkeypatch)
        meta = _extract_metadata_czi("sample.czi", scene=1)
        assert meta.scene_names == ["P2"]

    def test_czi_metadata_rejects_out_of_range_scene(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_czi

        _install_fake_czi_reader(monkeypatch)
        with pytest.raises(ValueError, match="out of range"):
            _extract_metadata_czi("sample.czi", scene=7)

    def test_czi_metadata_missing_voxel_size_raises(self, monkeypatch):
        """Silent 1.0 um defaults corrupt anisotropy — fail loudly like ND2 does."""
        from bfs2.io.metadata_extractor import _extract_metadata_czi

        _install_fake_czi_reader(monkeypatch, pixel_size_z=None)
        with pytest.raises(ValueError, match="missing physical voxel size"):
            _extract_metadata_czi("sample.czi")

    def test_czi_metadata_falls_back_to_indexed_channel_names(self, monkeypatch):
        """Fewer names in the XML than channels means the XML can't be trusted."""
        from bfs2.io.metadata_extractor import _extract_metadata_czi

        _install_fake_czi_reader(monkeypatch, num_channels=3)
        meta = _extract_metadata_czi("sample.czi")
        assert meta.channel_names == ["Channel_0", "Channel_1", "Channel_2"]


@pytest.mark.unit
class TestRemoteND2DimensionInference:
    """Tests for RemoteND2Reader dimension inference from sequence_count."""

    def _make_reader(
        self, *, num_timepoints=1, num_z=1, num_scenes=1, num_channels=1, component_count=1, sequence_count=0
    ):
        """Create a RemoteND2Reader with bypassed __init__ for testing _parse_experiment_loops."""
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader.num_timepoints = num_timepoints
        reader.num_z = num_z
        reader.num_scenes = num_scenes
        reader.num_channels = num_channels
        reader.component_count = component_count
        reader.sequence_count = sequence_count
        reader._chunkmap = {}
        reader._file = None
        reader.scene_positions = []
        reader.time_interval_ms = 0.0
        return reader

    def _call_parse_experiment_loops(self, reader, loop_info_json=None, position_arrays=(None, None)):
        """Call _parse_experiment_loops with file-access methods mocked."""
        from unittest.mock import MagicMock

        reader._parse_loop_info_json = MagicMock(return_value=loop_info_json)
        reader._parse_position_arrays = MagicMock(return_value=position_arrays)
        reader._parse_time_interval = MagicMock()
        reader._parse_experiment_loops()

    def _call_with_fake_loop_chunk(self, reader, loop_dict):
        """Call _parse_experiment_loops with a fake ImageMetadataLV! chunk returning loop_dict."""
        from unittest.mock import MagicMock, patch

        reader._chunkmap = {b"ImageMetadataLV!": (0, 100)}
        reader._file = MagicMock()
        reader._parse_loop_info_json = MagicMock(return_value=None)
        reader._parse_position_arrays = MagicMock(return_value=(None, None))
        reader._parse_time_interval = MagicMock()

        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake_data"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": loop_dict},
            ),
        ):
            reader._parse_experiment_loops()

    def test_infer_timepoints_2d_single_scene_interleaved(self):
        """Test T inferred for 2D timelapse, single scene, channels interleaved."""
        reader = self._make_reader(num_z=1, num_scenes=1, num_channels=4, component_count=4, sequence_count=61)
        self._call_parse_experiment_loops(reader)
        assert reader.num_timepoints == 61

    def test_infer_timepoints_2d_single_scene_separate_channels(self):
        """Test T inferred for 2D timelapse, single scene, channels as separate frames."""
        reader = self._make_reader(num_z=1, num_scenes=1, num_channels=4, component_count=1, sequence_count=61 * 4)
        self._call_parse_experiment_loops(reader)
        assert reader.num_timepoints == 61

    def test_infer_timepoints_3d_single_scene(self):
        """Test T inferred for 3D timelapse with single scene (Z>1, S=1)."""
        reader = self._make_reader(num_z=41, num_scenes=1, num_channels=4, component_count=4, sequence_count=41 * 61)
        self._call_parse_experiment_loops(reader)
        assert reader.num_timepoints == 61

    def test_infer_timepoints_3d_multi_scene(self):
        """Test T inferred for 3D timelapse with multiple scenes."""
        reader = self._make_reader(
            num_z=41, num_scenes=4, num_channels=4, component_count=4, sequence_count=41 * 61 * 4
        )
        self._call_parse_experiment_loops(reader)
        assert reader.num_timepoints == 61

    def test_infer_z_from_known_timepoints(self):
        """Test Z inferred when T is known but Z=1."""
        reader = self._make_reader(
            num_timepoints=61, num_z=1, num_channels=4, component_count=4, sequence_count=61 * 41
        )
        self._call_parse_experiment_loops(reader)
        assert reader.num_z == 41

    def test_no_inference_when_dimensions_match(self):
        """Test no change when dimensions already match sequence_count."""
        reader = self._make_reader(
            num_timepoints=61, num_z=41, num_channels=4, component_count=4, sequence_count=61 * 41
        )
        self._call_parse_experiment_loops(reader)
        assert reader.num_timepoints == 61
        assert reader.num_z == 41

    def test_loop_info_json_sets_timepoints(self):
        """Test that _parse_loop_info_json result takes priority for timepoints."""
        reader = self._make_reader(num_timepoints=1, sequence_count=0)
        self._call_parse_experiment_loops(reader, loop_info_json=61)
        assert reader.num_timepoints == 61

    def test_position_arrays_set_z_and_scenes(self):
        """Test that _parse_position_arrays result sets Z and scene count."""
        reader = self._make_reader(num_z=1, num_scenes=1, sequence_count=0)
        self._call_parse_experiment_loops(reader, position_arrays=(41, 4))
        assert reader.num_z == 41
        assert reader.num_scenes == 4

    def test_parse_loops_recursive_etype_1_timeloop(self):
        """Test parse_loops_recursive: eType=1 (TimeLoop) sets num_timepoints."""
        reader = self._make_reader(num_timepoints=1, sequence_count=0)
        loop_dict = {"eType": 1, "uLoopPars": {"uiCount": 61}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_timepoints == 61

    def test_parse_loops_recursive_etype_4_zstack(self):
        """Test parse_loops_recursive: eType=4 (ZStackLoop) sets num_z."""
        reader = self._make_reader(num_z=1, sequence_count=0)
        loop_dict = {"eType": 4, "uLoopPars": {"uiCount": 41}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_z == 41

    def test_parse_loops_recursive_etype_2_xypos(self):
        """Test parse_loops_recursive: eType=2 (XYPosLoop) sets num_scenes."""
        reader = self._make_reader(num_scenes=1, sequence_count=0)
        loop_dict = {"eType": 2, "uLoopPars": {"uiCount": 4}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_scenes == 4

    def test_parse_loops_recursive_string_timeloop(self):
        """Test parse_loops_recursive: string 'TimeLoop' type sets num_timepoints."""
        reader = self._make_reader(num_timepoints=1, sequence_count=0)
        loop_dict = {"Type": "TimeLoop", "uLoopPars": {"uiCount": 30}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_timepoints == 30

    def test_parse_loops_recursive_nested_ppnextlevelex(self):
        """Test parse_loops_recursive: nested ppNextLevelEx structure is parsed."""
        reader = self._make_reader(num_timepoints=1, num_z=1, sequence_count=0)
        # Outer loop is XYPos (eType=2), inner is TimeLoop nested under ppNextLevelEx
        loop_dict = {
            "eType": 2,
            "uLoopPars": {"uiCount": 4},
            "ppNextLevelEx": {
                "0": {"eType": 1, "uLoopPars": {"uiCount": 61}},
            },
        }
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_timepoints == 61
        assert reader.num_scenes == 4

    def test_correct_num_scenes_when_overestimated(self):
        """Test num_scenes is corrected down when sequence_count implies fewer scenes."""
        reader = self._make_reader(
            num_timepoints=10, num_z=5, num_scenes=4, num_channels=1, component_count=1, sequence_count=50
        )
        # sequence_count=50 = 10*5*1 scene, so num_scenes should be corrected to 1
        self._call_parse_experiment_loops(reader)
        assert reader.num_scenes == 1

    def test_parse_loops_recursive_non_dict_level_skipped(self):
        """Test parse_loops_recursive: non-dict ppNextLevelEx value is skipped (guard at line 1022)."""
        reader = self._make_reader(num_timepoints=1, sequence_count=0)
        # ppNextLevelEx has a string value instead of a dict — must not crash
        loop_dict = {
            "eType": 2,
            "uLoopPars": {"uiCount": 4},
            "ppNextLevelEx": {"0": "not_a_dict"},
        }
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert reader.num_scenes == 4  # XYPosLoop still processed

    def test_parse_loops_recursive_spect_loop_etype6(self):
        """Test parse_loops_recursive: eType=6 (SpectLoop) is recorded in loop_order."""
        reader = self._make_reader(sequence_count=0)
        loop_dict = {"eType": 6, "uLoopPars": {"uiCount": 3}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        assert "W" in reader._loop_order

    def test_parse_loops_recursive_unknown_loop_type(self):
        """Test parse_loops_recursive: unknown eType does not crash."""
        reader = self._make_reader(sequence_count=0)
        loop_dict = {"eType": 99, "uLoopPars": {"uiCount": 5}}
        self._call_with_fake_loop_chunk(reader, loop_dict)
        # Should not raise, num_timepoints and num_z stay at 1
        assert reader.num_timepoints == 1
        assert reader.num_z == 1

    def test_exception_in_imagemetadatalv_decode_swallowed(self):
        """Test that error decoding ImageMetadataLV! payload does not propagate."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader(sequence_count=0)
        reader._chunkmap = {b"ImageMetadataLV!": (0, 100)}
        reader._file = MagicMock()
        reader._parse_loop_info_json = MagicMock(return_value=None)
        reader._parse_position_arrays = MagicMock(return_value=(None, None))
        reader._parse_time_interval = MagicMock()
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake_data"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                side_effect=ValueError("bad decode"),
            ),
        ):
            reader._parse_experiment_loops()  # must not raise

    def test_infer_z_with_multiple_scenes(self):
        """Test Z inferred when T is known but Z=1 and num_scenes > 1."""
        reader = self._make_reader(
            num_timepoints=5, num_z=1, num_scenes=4, num_channels=1, component_count=1, sequence_count=80
        )
        # sequence_count=80 = 5 * Z * 4 → Z=4
        self._call_parse_experiment_loops(reader)
        assert reader.num_z == 4

    def test_scene_list_trimming_when_corrected(self):
        """Test scene_names/scene_positions/well_ids trimmed when num_scenes corrected."""
        from unittest.mock import MagicMock

        reader = self._make_reader(
            num_timepoints=5, num_z=2, num_scenes=4, num_channels=1, component_count=1, sequence_count=10
        )
        reader.scene_names = ["S0", "S1", "S2", "S3"]
        reader.scene_positions = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
        reader.estimated_well_ids = ["A1", "A2", "A3", "A4"]
        reader._parse_loop_info_json = MagicMock(return_value=None)
        reader._parse_position_arrays = MagicMock(return_value=(None, None))
        reader._parse_time_interval = MagicMock()
        reader._estimate_well_ids = MagicMock()  # prevent overwrite of estimated_well_ids
        reader._parse_experiment_loops()
        # sequence_count=10 = 5*2 → 1 scene
        assert reader.num_scenes == 1
        assert reader.scene_names == ["S0"]
        assert reader.scene_positions == [(0.0, 0.0)]
        assert reader.estimated_well_ids == ["A1"]


@pytest.mark.unit
class TestParseLoopInfoJson:
    """Tests for RemoteND2Reader._parse_loop_info_json."""

    def _make_reader(self, chunkmap=None):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader._chunkmap = chunkmap or {}
        reader._file = None
        return reader

    def test_returns_none_when_chunk_missing(self):
        """Returns None when JobrunFrameLoopInfoZJSON not in chunkmap."""
        reader = self._make_reader()
        assert reader._parse_loop_info_json() is None

    def test_returns_count_from_plain_json(self):
        """Extracts timepoint count from uncompressed JSON."""
        import json
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|JobrunFrameLoopInfoZJSON!": (0, 100)})
        payload = {
            "frameLoops": [
                {"loopIndexes": {"0": 0}},
                {"loopIndexes": {"0": 1}},
                {"loopIndexes": {"0": 60}},
            ]
        }
        raw = json.dumps(payload).encode()
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=raw):
            result = reader._parse_loop_info_json()
        assert result == 61  # max index 60 → count = 61

    def test_returns_count_from_zlib_compressed_json(self):
        """Extracts timepoint count from zlib-compressed JSON."""
        import json
        import zlib
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|JobrunFrameLoopInfoZJSON!": (0, 100)})
        payload = {"frameLoops": [{"loopIndexes": {"0": 9}}]}
        raw = zlib.compress(json.dumps(payload).encode())
        # Zlib data starts with 0x78
        assert raw[0] == 0x78
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=raw):
            result = reader._parse_loop_info_json()
        assert result == 10

    def test_returns_none_for_empty_frame_loops(self):
        """Returns None when frameLoops list is empty."""
        import json
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|JobrunFrameLoopInfoZJSON!": (0, 100)})
        raw = json.dumps({"frameLoops": []}).encode()
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=raw):
            result = reader._parse_loop_info_json()
        assert result is None

    def test_returns_none_on_exception(self):
        """Returns None when read_nd2_chunk raises."""
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|JobrunFrameLoopInfoZJSON!": (0, 100)})
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("bad")):
            result = reader._parse_loop_info_json()
        assert result is None

    def test_ignores_non_zero_loop_ids(self):
        """Only loop_id '0' contributes to timepoint count."""
        import json
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|JobrunFrameLoopInfoZJSON!": (0, 100)})
        payload = {
            "frameLoops": [
                {"loopIndexes": {"1": 99, "0": 4}},  # loop '1' should be ignored
            ]
        }
        raw = json.dumps(payload).encode()
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=raw):
            result = reader._parse_loop_info_json()
        assert result == 5  # max loop '0' index = 4 → count = 5


@pytest.mark.unit
class TestParseTimeInterval:
    """Tests for RemoteND2Reader._parse_time_interval."""

    def _make_reader(self, chunkmap=None, num_timepoints=1, num_scenes=1, num_z=1):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader._chunkmap = chunkmap or {}
        reader._file = None
        reader.time_interval_ms = 0.0
        reader.num_timepoints = num_timepoints
        reader.num_scenes = num_scenes
        reader.num_z = num_z
        reader.num_channels = 1
        reader.component_count = 1
        return reader

    def test_reads_dperiod_from_ulooppars(self):
        """Reads dPeriod from top-level uLoopPars in ImageMetadataLV!."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)}, num_timepoints=5)
        exp = {"uLoopPars": {"dPeriod": 60000.0}}
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 60000.0

    def test_reads_dperiod_from_nested_timeloop_etype1(self):
        """Reads dPeriod from nested ppNextLevelEx TimeLoop (eType=1)."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)}, num_timepoints=5)
        exp = {
            "ppNextLevelEx": {
                "0": {"eType": 1, "uLoopPars": {"dPeriod": 30000.0}},
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 30000.0

    def test_reads_dperiod_from_nested_timeloop_string_type(self):
        """Reads dPeriod from nested ppNextLevelEx TimeLoop (string eType)."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)}, num_timepoints=5)
        exp = {
            "ppNextLevelEx": {
                "0": {"eType": "TimeLoop", "uLoopPars": {"dPeriod": 10000.0}},
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 10000.0

    def test_does_not_read_zstack_as_timeloop(self):
        """ZStackLoop (eType=4) is NOT treated as TimeLoop."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)}, num_timepoints=5)
        exp = {
            "ppNextLevelEx": {
                "0": {"eType": 4, "uLoopPars": {"dPeriod": 99999.0}},
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 0.0  # unchanged

    def test_reads_interval_from_acqtimescache(self):
        """Reads time interval from AcqTimesCache when ImageMetadataLV! absent."""
        from unittest.mock import patch

        times = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float64)
        reader = self._make_reader(
            {b"CustomData|AcqTimesCache!": (0, 100)},
            num_timepoints=3,
            num_z=2,
        )
        with patch(
            "nd2._parse._chunk_decode.read_nd2_chunk",
            return_value=times.tobytes(),
        ):
            reader._parse_time_interval()
        # frames_per_t = num_z=2, interval = times[2] - times[0] = 200.0
        assert reader.time_interval_ms == 200.0

    def test_no_change_when_no_chunks(self):
        """Leaves time_interval_ms unchanged when no relevant chunks exist."""
        reader = self._make_reader(num_timepoints=5)
        reader._parse_time_interval()
        assert reader.time_interval_ms == 0.0

    def test_skips_acqtimescache_when_single_timepoint(self):
        """Does not parse AcqTimesCache when num_timepoints == 1."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader(
            {b"CustomData|AcqTimesCache!": (0, 100)},
            num_timepoints=1,
        )
        mock_read = MagicMock()
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", mock_read):
            reader._parse_time_interval()
        mock_read.assert_not_called()
        assert reader.time_interval_ms == 0.0

    def test_exception_in_imagemetadatalv_swallowed(self):
        """OSError reading ImageMetadataLV! is caught; time_interval_ms unchanged."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)}, num_timepoints=5)
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("bad")):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 0.0

    def test_exception_in_acqtimescache_swallowed(self):
        """OSError reading AcqTimesCache is caught; time_interval_ms unchanged."""
        from unittest.mock import patch

        reader = self._make_reader({b"CustomData|AcqTimesCache!": (0, 100)}, num_timepoints=5)
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("bad")):
            reader._parse_time_interval()
        assert reader.time_interval_ms == 0.0


@pytest.mark.unit
class TestRebuildSceneListsFromPositions:
    """Tests for RemoteND2Reader._rebuild_scene_lists_from_positions."""

    def _make_reader(self, *, num_z=1, num_timepoints=1, num_scenes=2, num_channels=1, component_count=1):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader.num_z = num_z
        reader.num_timepoints = num_timepoints
        reader.num_scenes = num_scenes
        reader.num_channels = num_channels
        reader.component_count = component_count
        reader._chunkmap = {}
        reader._file = None
        reader.scene_positions = []
        reader.scene_names = []
        reader.estimated_well_ids = []
        return reader

    def test_returns_early_when_no_xy_chunks(self):
        """Does nothing when CustomData|X! or Y! not in chunkmap."""
        reader = self._make_reader()
        reader._rebuild_scene_lists_from_positions()
        assert reader.scene_positions == []

    def test_basic_two_scene_rebuild(self):
        """Rebuilds two scene positions from non-overlapping position arrays."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=2)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        # 4 frames: scene0 at x=100, scene1 at x=500
        x_data = np.array([100.0, 100.0, 500.0, 500.0], dtype=np.float64)
        y_data = np.array([200.0, 200.0, 600.0, 600.0], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        assert len(reader.scene_positions) == 2
        assert reader.scene_positions[0] == (100.0, 200.0)
        assert reader.scene_positions[1] == (500.0, 600.0)
        assert len(reader.scene_names) == 2

    def test_filters_phantom_scenes_beyond_position_data(self):
        """Filters out planned-but-not-acquired scenes when position data is shorter."""
        from unittest.mock import MagicMock, patch

        # 3 planned scenes (XYPosLoop) but only data for 1
        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=3)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array([100.0, 100.0], dtype=np.float64)  # only 1 scene worth of data
        y_data = np.array([200.0, 200.0], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        # Only 1 acquired scene, phantom scenes filtered out
        assert len(reader.scene_positions) == 1
        assert len(reader.scene_names) == 1
        assert reader.num_scenes == 1
        assert reader.scene_positions[0] == (100.0, 200.0)

    def test_filters_nan_position_scenes(self):
        """Filters out scenes where position data is all NaN (unchecked in NIS-Elements)."""
        from unittest.mock import MagicMock, patch

        # 3 planned scenes, 2 with data, 1 with NaN positions
        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=3)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array([100.0, 100.0, 500.0, 500.0, np.nan, np.nan], dtype=np.float64)
        y_data = np.array([200.0, 200.0, 600.0, 600.0, np.nan, np.nan], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        # Only 2 acquired scenes, NaN scene filtered out
        assert len(reader.scene_positions) == 2
        assert len(reader.scene_names) == 2
        assert reader.num_scenes == 2

    def test_handles_partial_nan_within_scene_chunk(self):
        """Retains scenes with mixed valid/NaN positions and computes mean from valid values."""
        from unittest.mock import MagicMock, patch

        # 1 scene, 2 frames (num_z=2), but one frame has NaN position
        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=1)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array([100.0, np.nan], dtype=np.float64)
        y_data = np.array([200.0, np.nan], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        # Scene should be retained with position computed from the valid frame only
        assert len(reader.scene_positions) == 1
        assert reader.scene_positions[0] == (100.0, 200.0)
        assert reader.num_scenes == 1

    def test_filters_nan_scenes_in_middle(self):
        """Finds acquired scenes even when they are sandwiched between NaN scenes."""
        from unittest.mock import MagicMock, patch

        # 5 planned scenes: first 1 NaN, middle 2 acquired, last 2 NaN
        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=5)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array(
            [np.nan, np.nan, 300.0, 300.0, 700.0, 700.0, np.nan, np.nan, np.nan, np.nan],
            dtype=np.float64,
        )
        y_data = np.array(
            [np.nan, np.nan, 400.0, 400.0, 800.0, 800.0, np.nan, np.nan, np.nan, np.nan],
            dtype=np.float64,
        )

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        # Only 2 acquired scenes, NaN scenes at start and end filtered out
        assert len(reader.scene_positions) == 2
        assert len(reader.scene_names) == 2
        assert reader.num_scenes == 2
        assert reader.scene_positions[0] == (300.0, 400.0)
        assert reader.scene_positions[1] == (700.0, 800.0)

    def test_uses_channel_factor_for_separate_channels(self):
        """frames_per_scene accounts for separate-channel layout."""
        from unittest.mock import MagicMock, patch

        # 2 channels stored as separate frames, 2 scenes, 1 z, 1 t
        # frames_per_scene = 1 * 1 * 2 = 2
        reader = self._make_reader(num_z=1, num_timepoints=1, num_scenes=2, num_channels=2, component_count=1)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array([100.0, 100.0, 500.0, 500.0], dtype=np.float64)
        y_data = np.array([200.0, 200.0, 600.0, 600.0], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        assert len(reader.scene_positions) == 2

    def test_uses_point_name_when_within_tolerance(self):
        """Uses matched point name when scene position is within 500 µm."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader(num_z=1, num_timepoints=1, num_scenes=1)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}

        x_data = np.array([100.0], dtype=np.float64)
        y_data = np.array([200.0], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={(100.0, 200.0): "D9_1"})
        reader._estimate_well_ids = MagicMock()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        assert reader.scene_names[0] == "D9_1"

    def test_returns_early_on_empty_x_arr(self):
        """Returns early when x_arr is empty."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader()
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}
        empty = np.array([], dtype=np.float64)

        def mock_read_chunk(file, offset):
            return empty.tobytes()

        reader._parse_multipoint_names = MagicMock(return_value={})

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read_chunk):
            reader._rebuild_scene_lists_from_positions()

        assert reader.scene_positions == []

    def test_exception_swallowed_in_rebuild(self):
        """OSError during position array read is caught; scene lists unchanged."""
        from unittest.mock import patch

        reader = self._make_reader(num_z=2, num_timepoints=1, num_scenes=2)
        reader._chunkmap = {b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)}
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("io")):
            reader._rebuild_scene_lists_from_positions()
        assert reader.scene_positions == []

    def test_estimate_well_ids_populates_from_positions(self):
        """_estimate_well_ids fills estimated_well_ids from scene_positions."""
        from unittest.mock import MagicMock

        reader = self._make_reader(num_scenes=2)
        reader.scene_positions = [(100.0, 200.0), (-50000.0, -40000.0)]
        reader._estimate_well_id_from_position = MagicMock(return_value="D9")
        reader._estimate_well_ids()
        assert len(reader.estimated_well_ids) == 2
        assert all(w == "D9" for w in reader.estimated_well_ids)


@pytest.mark.unit
class TestParseMultipointNames:
    """Tests for RemoteND2Reader._parse_multipoint_names."""

    def _make_reader(self, chunkmap=None):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader._chunkmap = chunkmap or {}
        reader._file = None
        return reader

    def test_returns_empty_when_no_chunk(self):
        """Returns empty dict when ImageMetadataLV! not in chunkmap."""
        reader = self._make_reader()
        assert reader._parse_multipoint_names() == {}

    def test_returns_point_names_from_xyposloop(self):
        """Parses point names from XYPosLoop (eType=2)."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)})
        exp = {
            "ppNextLevelEx": {
                "0": {
                    "eType": 2,
                    "uLoopPars": {
                        "uiCount": 2,
                        "Points": {
                            "0": {"dPosX": 100.871989, "dPosY": 200.123456, "dPosName": "D9_1"},
                            "1": {"dPosX": 500.456789, "dPosY": 600.987654, "dPosName": "E10_1"},
                        },
                    },
                }
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            result = reader._parse_multipoint_names()

        assert len(result) == 2
        assert any(v == "D9_1" for v in result.values())
        assert any(v == "E10_1" for v in result.values())

    def test_returns_empty_on_non_xypos_loop(self):
        """Returns empty when loop type is not eType=2."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)})
        exp = {
            "ppNextLevelEx": {
                "0": {
                    "eType": 1,  # TimeLoop, not XYPosLoop
                    "uLoopPars": {"uiCount": 5},
                }
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            result = reader._parse_multipoint_names()
        assert result == {}

    def test_returns_empty_on_exception(self):
        """Returns empty dict when read_nd2_chunk raises."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)})
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("bad")):
            result = reader._parse_multipoint_names()
        assert result == {}

    def test_returns_empty_when_exp_not_dict(self):
        """Returns empty dict when decoded SLxExperiment is not a dict."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)})
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": "not_a_dict"},
            ),
        ):
            result = reader._parse_multipoint_names()
        assert result == {}

    def test_skips_stale_rounded_positions(self):
        """Points with rounded positions (only 1 decimal digit) are skipped."""
        from unittest.mock import patch

        reader = self._make_reader({b"ImageMetadataLV!": (0, 100)})
        exp = {
            "ppNextLevelEx": {
                "0": {
                    "eType": 2,
                    "uLoopPars": {
                        "uiCount": 2,
                        "Points": {
                            # Stale: pos rounded to 1 decimal → x_decimals len == 1
                            "0": {"dPosX": 100.1, "dPosY": 200.1, "dPosName": "stale_pt"},
                            # Active: precise coords
                            "1": {"dPosX": 100.871989, "dPosY": 200.123456, "dPosName": "active_pt"},
                        },
                    },
                }
            }
        }
        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch(
                "nd2._parse._clx_lite.json_from_clx_lite_variant",
                return_value={"SLxExperiment": exp},
            ),
        ):
            result = reader._parse_multipoint_names()

        # stale_pt should be excluded (rounded coords), active_pt should be present
        names = list(result.values())
        assert "active_pt" in names
        assert "stale_pt" not in names


@pytest.mark.unit
class TestParsePositionArrays:
    """Tests for RemoteND2Reader._parse_position_arrays."""

    def _make_reader(self, chunkmap=None, num_timepoints=1, num_scenes=1, num_channels=1, component_count=1):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader._chunkmap = chunkmap or {}
        reader._file = None
        reader.num_timepoints = num_timepoints
        reader.num_scenes = num_scenes
        reader.num_channels = num_channels
        reader.component_count = component_count
        reader.sequence_count = 0
        reader.scene_positions = []
        reader.scene_names = []
        reader.estimated_well_ids = []
        return reader

    def test_returns_none_none_when_no_xy_keys(self):
        """Returns (None, None) when CustomData|X! / Y! not in chunkmap."""
        reader = self._make_reader()
        result = reader._parse_position_arrays()
        assert result == (None, None)

    def test_returns_none_none_when_empty_arrays(self):
        """Returns (None, None) when position arrays are empty."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={})
        empty = np.array([], dtype=np.float64)
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=empty.tobytes()):
            result = reader._parse_position_arrays()
        assert result == (None, None)

    def test_multi_scene_with_transitions(self):
        """Detects Z-slices (num_z) from scene transitions in multi-scene data."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        # 2 scenes, 3 z-slices each: positions alternate S0/S1 in blocks of 3
        x_data = np.array([100.0, 100.0, 100.0, 500.0, 500.0, 500.0], dtype=np.float64)
        y_data = np.array([200.0, 200.0, 200.0, 600.0, 600.0, 600.0], dtype=np.float64)

        def mock_read(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read):
            num_z, num_scenes = reader._parse_position_arrays()

        assert num_z == 3
        assert num_scenes == 2
        assert len(reader.scene_positions) == 2
        assert len(reader.scene_names) == 2

    def test_single_scene_no_transitions(self):
        """Single scene with no transitions returns (None, 1)."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        # All frames at same XY position
        x_data = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        y_data = np.array([200.0, 200.0, 200.0], dtype=np.float64)

        def mock_read(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read):
            num_z, num_scenes = reader._parse_position_arrays()

        assert num_z is None
        assert num_scenes == 1

    def test_uses_point_name_when_within_tolerance(self):
        """Scene name is taken from point_names dict when within 500 µm."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={(100.0, 200.0): "D9_1"})
        reader._estimate_well_ids = MagicMock()

        x_data = np.array([100.0], dtype=np.float64)
        y_data = np.array([200.0], dtype=np.float64)

        def mock_read(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read):
            reader._parse_position_arrays()

        assert reader.scene_names[0] == "D9_1"

    def test_uses_generic_name_when_no_point_match(self):
        """Falls back to generic 'Scene_N (X=..., Y=...)' name when no point match."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={})
        reader._estimate_well_ids = MagicMock()

        x_data = np.array([999.0], dtype=np.float64)
        y_data = np.array([888.0], dtype=np.float64)

        def mock_read(file, offset):
            return x_data.tobytes() if offset == 0 else y_data.tobytes()

        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=mock_read):
            reader._parse_position_arrays()

        assert reader.scene_names[0].startswith("Scene_0")
        assert "999" in reader.scene_names[0]

    def test_exception_swallowed(self):
        """OSError during read is caught; returns (None, None)."""
        from unittest.mock import MagicMock, patch

        reader = self._make_reader({b"CustomData|X!": (0, 100), b"CustomData|Y!": (100, 100)})
        reader._parse_multipoint_names = MagicMock(return_value={})
        with patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=OSError("io")):
            result = reader._parse_position_arrays()
        assert result == (None, None)


@pytest.mark.unit
class TestEstimateWellIdFromPosition:
    """Tests for RemoteND2Reader._estimate_well_id_from_position."""

    def _make_reader(self):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        return object.__new__(RemoteND2Reader)

    def test_returns_string_well_id(self):
        """Returns a non-empty well ID string for valid stage coordinates."""
        reader = self._make_reader()
        well_id = reader._estimate_well_id_from_position(0.0, 0.0)
        assert isinstance(well_id, str)
        assert len(well_id) >= 2  # e.g. "A1"

    def test_clamps_out_of_range_position(self):
        """Extreme positions are clamped to valid well range."""
        reader = self._make_reader()
        # Far outside the 96-well plate — should not raise, should return a valid well
        well_id = reader._estimate_well_id_from_position(1_000_000.0, 1_000_000.0)
        row = well_id[0]
        col = int(well_id[1:])
        assert row in "ABCDEFGH"
        assert 1 <= col <= 12

    def test_different_positions_give_different_wells(self):
        """Two widely separated positions produce different well IDs."""
        reader = self._make_reader()
        # 9 mm spacing between wells — use 20 mm offset to ensure different well
        w1 = reader._estimate_well_id_from_position(-14300.0, -11360.0)
        w2 = reader._estimate_well_id_from_position(-14300.0 - 20000.0, -11360.0)
        assert w1 != w2


class TestArtifactManifest:
    """Tests for ArtifactManifest class."""

    def test_artifact_manifest_creation(self):
        """Test ArtifactManifest initialization."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()
        assert manifest is not None
        assert manifest.outputs == {}

    def test_add_artifact(self, tmp_path):
        """Test adding artifacts to manifest."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()

        # Create test artifact
        test_file = tmp_path / "artifact.txt"
        test_file.write_text("test content")

        manifest.add_artifact("test_artifact", test_file)

        assert "test_artifact" in manifest.outputs
        assert manifest.outputs["test_artifact"] == test_file

    def test_artifact_manifest_to_dict(self, tmp_path):
        """Test serializing artifact manifest."""
        from bfs2.types.results import ArtifactManifest

        manifest = ArtifactManifest()

        test_file = tmp_path / "data.csv"
        test_file.touch()
        manifest.add_artifact("data", test_file)

        d = manifest.to_dict()
        assert isinstance(d, dict)
        assert "outputs" in d
        assert "data" in d["outputs"]


@pytest.mark.unit
class TestManifestHashHelpers:
    """Tests for manifest hash utility functions."""

    def test_hash_dict_deterministic(self):
        """Test that hash_dict produces same hash for same dict content."""
        from bfs2.io.manifest import hash_dict

        config = {"model": "cyto3", "batch_size": 8, "diameter": 30}
        assert hash_dict(config) == hash_dict(config)

    def test_hash_dict_order_independent(self):
        """Test that hash_dict is order-independent (sorted keys)."""
        from bfs2.io.manifest import hash_dict

        config1 = {"a": 1, "b": 2}
        config2 = {"b": 2, "a": 1}
        assert hash_dict(config1) == hash_dict(config2)

    def test_hash_dict_different_dicts_differ(self):
        """Test that different dicts produce different hashes."""
        from bfs2.io.manifest import hash_dict

        assert hash_dict({"a": 1}) != hash_dict({"a": 2})

    def test_hash_dict_returns_16_char_string(self):
        """Test that hash_dict returns a 16-character hex string."""
        from bfs2.io.manifest import hash_dict

        result = hash_dict({"key": "value"})
        assert isinstance(result, str)
        assert len(result) == 16

    def test_hash_config_missing_path_returns_empty(self):
        """Test that hash_config returns empty string for nonexistent file."""
        from bfs2.io.manifest import hash_config

        result = hash_config(Path("/nonexistent/config.yaml"))
        assert result == ""

    def test_hash_config_existing_file(self, tmp_path):
        """Test that hash_config returns 16-char hash for existing file."""
        from bfs2.io.manifest import hash_config

        cfg = tmp_path / "params.csv"
        cfg.write_text("param,value\nmodel,cyto3\n")
        result = hash_config(cfg)
        assert len(result) == 16
        assert result == hash_config(cfg)  # deterministic

    def test_hash_file_returns_sha256(self, tmp_path):
        """Test that hash_file returns full 64-char SHA256 hash."""
        from bfs2.io.manifest import hash_file

        f = tmp_path / "data.bin"
        f.write_bytes(b"hello world")
        result = hash_file(f)
        assert len(result) == 64
        assert result == hash_file(f)  # deterministic

    def test_hash_file_differs_for_different_content(self, tmp_path):
        """Test that different file contents produce different hashes."""
        from bfs2.io.manifest import hash_file

        f1 = tmp_path / "a.bin"
        f2 = tmp_path / "b.bin"
        f1.write_bytes(b"content_a")
        f2.write_bytes(b"content_b")
        assert hash_file(f1) != hash_file(f2)


@pytest.mark.unit
class TestWriteRunManifestPaths:
    """Tests for write_run_manifest path-extraction logic (lines 414, 421, 427)."""

    def _make_request(self, input_path, output_dir):
        """Build a minimal mock request."""
        from unittest.mock import MagicMock

        req = MagicMock()
        req.input_path = input_path
        req.output_dir = output_dir
        req.run_id = "test_run"
        req.analysis_id = "test_analysis"
        req.config_path = None
        req.__class__.__name__ = "SegmentationRequest"
        req.__dataclass_fields__ = {}
        return req

    def _make_result(self):
        from unittest.mock import MagicMock

        res = MagicMock()
        res.started_at = ""
        res.completed_at = ""
        res.duration_seconds = 0.0
        res.success = True
        res.error_message = None
        res.artifacts = None
        res.summary_metrics = {}
        return res

    def test_zarr_resolution_suffix_stripped(self, tmp_path):
        """Test that trailing numeric zarr resolution suffixes are stripped from input_path (line 414)."""
        from bfs2.io.manifest import write_run_manifest

        output_dir = tmp_path / "output"
        # input_path looks like sample_S1.zarr/0 — digit suffix under a .zarr parent
        input_path = str(tmp_path / "sample_S1.zarr" / "0")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        # Should write provenance under a scene-named subfolder (from sample_S1)
        assert result is not None
        assert result.exists()
        assert "sample_S1" in str(result)

    def test_timepoint_tag_extracted(self, tmp_path):
        """Test that _T<n> tag is extracted from input_path stem (line 421)."""
        from bfs2.io.manifest import write_run_manifest

        output_dir = tmp_path / "output_tp"
        input_path = str(tmp_path / "sample_S2_T5.nd2")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        assert result is not None
        # Manifest filename should include _T5 tag
        assert "_T5" in result.name

    def test_filename_names_the_stage(self, tmp_path):
        """provenance_segmentation_T5_<run>.json: a folder of these must say
        which step wrote each file without opening it."""
        from bfs2.io.manifest import write_run_manifest

        output_dir = tmp_path / "output_stage"
        req = self._make_request(str(tmp_path / "sample_S2_T5.nd2"), output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        assert result is not None
        assert result.name.startswith("provenance_segmentation_T5_")
        assert result.name.endswith(".json")

    def test_output_dir_name_equals_scene_name_uses_parent(self, tmp_path):
        """Test that when output_dir.name == scene_name, base uses parent (line 427)."""
        from bfs2.io.manifest import write_run_manifest

        # output_dir ends with the scene name so reports go to parent
        output_dir = tmp_path / "output" / "sample_S3"
        input_path = str(tmp_path / "sample_S3.nd2")
        req = self._make_request(input_path, output_dir)
        result = write_run_manifest(req, self._make_result(), output_dir=output_dir)
        assert result is not None
        assert result.exists()
        # performance_reports should be at output_dir.parent level
        assert (tmp_path / "output" / "performance_reports").exists()


@pytest.mark.unit
class TestGetNd2MetadataRemote:
    """Tests for get_nd2_metadata_remote function."""

    def _make_mock_context(self, chunkmap=None, attr_data=None, meta_data=None, text_data=None, exp_data=None):
        """Build the patch context and side_effect for read_nd2_chunk."""
        from unittest.mock import patch

        if chunkmap is None:
            chunkmap = {}

        chunk_responses = {}
        if b"ImageAttributesLV!" in chunkmap and attr_data is not None:
            chunk_responses[chunkmap[b"ImageAttributesLV!"][0]] = attr_data
        if b"ImageMetadataSeqLV|0!" in chunkmap and meta_data is not None:
            chunk_responses[chunkmap[b"ImageMetadataSeqLV|0!"][0]] = meta_data
        if b"ImageTextInfoLV!" in chunkmap and text_data is not None:
            chunk_responses[chunkmap[b"ImageTextInfoLV!"][0]] = text_data
        if b"ImageMetadataLV!" in chunkmap and exp_data is not None:
            chunk_responses[chunkmap[b"ImageMetadataLV!"][0]] = exp_data

        def read_chunk_side_effect(f, offset):
            return chunk_responses.get(offset, b"unknown")

        return chunkmap, read_chunk_side_effect

    def _call_with_local_file(self, tmp_path, chunkmap, read_chunk_side_effect, decode_return):
        """Call get_nd2_metadata_remote with a local tmp file, mocking nd2 internals."""
        from unittest.mock import patch

        import bfs2.io.remote_file_utils as rfu

        fake_file = tmp_path / "test.nd2"
        fake_file.write_bytes(b"fake_nd2_content")

        with (
            patch("nd2._parse._chunk_decode.get_version", return_value=(3, 0)),
            patch("nd2._parse._chunk_decode.get_chunkmap", return_value=chunkmap),
            patch("nd2._parse._chunk_decode.read_nd2_chunk", side_effect=read_chunk_side_effect),
            patch("nd2._parse._clx_lite.json_from_clx_lite_variant", side_effect=decode_return),
            patch("nd2._parse._clx_xml.json_from_clx_variant", side_effect=decode_return),
        ):
            return rfu.get_nd2_metadata_remote(str(fake_file))

    def test_returns_nd2_version_when_no_chunks(self, tmp_path):
        """Returns at minimum the nd2_version when chunkmap is empty."""
        from unittest.mock import patch

        import bfs2.io.remote_file_utils as rfu

        fake_file = tmp_path / "test.nd2"
        fake_file.write_bytes(b"fake")

        with (
            patch("nd2._parse._chunk_decode.get_version", return_value=(3, 1)),
            patch("nd2._parse._chunk_decode.get_chunkmap", return_value={}),
        ):
            result = rfu.get_nd2_metadata_remote(str(fake_file))

        assert result["nd2_version"] == (3, 1)

    def test_parses_attributes_chunk(self, tmp_path):
        """Extracts width, height, component_count and sequence_count from ImageAttributesLV!."""
        chunkmap = {b"ImageAttributesLV!": (0, 100)}
        attrs_dict = {
            "SLxImageAttributes": {
                "uiWidth": 512,
                "uiHeight": 256,
                "uiBpcSignificant": 16,
                "uiComp": 2,
                "uiSequenceCount": 100,
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, attr_data=b"fake_attrs")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: attrs_dict)

        assert result["width_px"] == 512
        assert result["height_px"] == 256
        assert result["component_count"] == 2
        assert result["sequence_count"] == 100
        assert result["size_x"] == 512
        assert result["size_y"] == 256

    def test_parses_metadata_seq_chunk_channels_and_calibration(self, tmp_path):
        """Extracts channel names and XY voxel size from ImageMetadataSeqLV|0!."""
        chunkmap = {b"ImageMetadataSeqLV|0!": (200, 100)}
        meta_dict = {
            "SLxPictureMetadata": {
                "dCalibration": 0.065,
                "sPicturePlanes": {
                    "sPlaneNew": {
                        "0": {"sDescription": "DAPI"},
                        "1": {"sDescription": "GFP"},
                    }
                },
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, meta_data=b"fake_meta")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: meta_dict)

        assert result["voxel_size_x_um"] == pytest.approx(0.065)
        assert result["voxel_size_y_um"] == pytest.approx(0.065)
        assert result["channels"] == ["DAPI", "GFP"]
        assert result["num_channels"] == 2

    def test_parses_text_info_chunk(self, tmp_path):
        """Extracts text_info dict from ImageTextInfoLV!."""
        chunkmap = {b"ImageTextInfoLV!": (300, 100)}
        text_dict = {
            "SLxImageTextInfo": {
                "description": "Experiment A",
                "capturing": "2025-01-01",
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, text_data=b"fake_text")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: text_dict)

        assert result["text_info"]["description"] == "Experiment A"

    def test_parses_experiment_timeloop(self, tmp_path):
        """Extracts num_timepoints from ImageMetadataLV! with a TimeLoop (eType=1)."""
        chunkmap = {b"ImageMetadataLV!": (400, 100)}
        exp_dict = {
            "SLxExperiment": {
                "eType": 1,
                "uLoopPars": {"uiCount": 61},
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: exp_dict)

        assert result["num_timepoints"] == 61

    def test_parses_experiment_zstack_with_dZStep(self, tmp_path):
        """Extracts num_z and voxel_size_z_um from ZStackLoop (eType=4) with dZStep."""
        chunkmap = {b"ImageMetadataLV!": (400, 100)}
        exp_dict = {
            "SLxExperiment": {
                "eType": 4,
                "uLoopPars": {"uiCount": 41, "dZStep": 0.5},
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: exp_dict)

        assert result["num_z"] == 41
        assert result["voxel_size_z_um"] == pytest.approx(0.5)

    def test_parses_experiment_zstack_fallback_dZLow_dZHigh(self, tmp_path):
        """Uses dZLow/dZHigh fallback when dZStep is 0."""
        chunkmap = {b"ImageMetadataLV!": (400, 100)}
        exp_dict = {
            "SLxExperiment": {
                "eType": 4,
                "uLoopPars": {"uiCount": 11, "dZStep": 0.0, "dZLow": 0.0, "dZHigh": 10.0},
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: exp_dict)

        assert result["num_z"] == 11
        assert result["voxel_size_z_um"] == pytest.approx(1.0)

    def test_parses_nested_ppnextlevelex_zstack_inside_timeloop(self, tmp_path):
        """Extracts T and Z from nested loops (TimeLoop containing ZStackLoop)."""
        chunkmap = {b"ImageMetadataLV!": (400, 100)}
        exp_dict = {
            "SLxExperiment": {
                "eType": 1,
                "uLoopPars": {"uiCount": 61},
                "ppNextLevelEx": {
                    "0": {
                        "eType": 4,
                        "uLoopPars": {"uiCount": 41, "dZStep": 0.3},
                    }
                },
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: exp_dict)

        assert result["num_timepoints"] == 61
        assert result["num_z"] == 41
        assert result["voxel_size_z_um"] == pytest.approx(0.3)

    def test_computes_anisotropy_ratio(self, tmp_path):
        """Computes anisotropy_ratio when both XY and Z voxel sizes are present."""
        chunkmap = {
            b"ImageMetadataSeqLV|0!": (200, 100),
            b"ImageMetadataLV!": (400, 100),
        }
        decode_calls = []

        def decode_side_effect(data, **kw):
            call_n = len(decode_calls)
            decode_calls.append(call_n)
            if call_n == 0:
                return {"SLxPictureMetadata": {"dCalibration": 0.1}}
            return {
                "SLxExperiment": {
                    "eType": 4,
                    "uLoopPars": {"uiCount": 10, "dZStep": 0.3},
                }
            }

        _, side_effect = self._make_mock_context(chunkmap, meta_data=b"fake_meta", exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, decode_side_effect)

        assert "anisotropy_ratio" in result
        assert result["anisotropy_ratio"] == pytest.approx(0.3 / 0.1)

    def test_attributes_exception_is_swallowed(self, tmp_path):
        """Exception decoding ImageAttributesLV! is caught and parsing continues."""
        from unittest.mock import patch

        import bfs2.io.remote_file_utils as rfu

        chunkmap = {b"ImageAttributesLV!": (0, 100)}
        fake_file = tmp_path / "test.nd2"
        fake_file.write_bytes(b"fake")

        with (
            patch("nd2._parse._chunk_decode.get_version", return_value=(3, 0)),
            patch("nd2._parse._chunk_decode.get_chunkmap", return_value=chunkmap),
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch("nd2._parse._clx_lite.json_from_clx_lite_variant", side_effect=RuntimeError("decode fail")),
            patch("nd2._parse._clx_xml.json_from_clx_variant", side_effect=RuntimeError("decode fail")),
        ):
            result = rfu.get_nd2_metadata_remote(str(fake_file))

        # Should succeed without raising, just missing the attributes
        assert "nd2_version" in result
        assert "width_px" not in result

    def test_string_timeloop_type_is_recognized(self, tmp_path):
        """String 'TimeLoop' type in eType is recognized."""
        chunkmap = {b"ImageMetadataLV!": (400, 100)}
        exp_dict = {
            "SLxExperiment": {
                "Type": "TimeLoop",
                "uLoopPars": {"uiCount": 10},
            }
        }
        _, side_effect = self._make_mock_context(chunkmap, exp_data=b"fake_exp")

        result = self._call_with_local_file(tmp_path, chunkmap, side_effect, lambda d, **kw: exp_dict)

        assert result.get("num_timepoints") == 10


class TestIOIntegration:
    """Integration tests for I/O operations."""

    def test_full_feature_write_read_cycle(self, tmp_path):
        """Test complete write/read cycle for features."""
        from bfs2.io.feature_writer import ParquetDatasetWriter

        output_dir = tmp_path / "features"

        # Write
        writer = ParquetDatasetWriter(output_dir=output_dir)
        df = pd.DataFrame(
            {
                "object_id": range(100),
                "timepoint": [i // 10 for i in range(100)],
                "area": np.random.rand(100) * 1000,
                "intensity": np.random.rand(100) * 255,
            }
        )
        writer.write_chunk(df)
        writer.finalize()

        # Read back - directory contains chunk files
        chunk_files = list(output_dir.glob("*.parquet"))
        assert len(chunk_files) >= 1
        result = pd.read_parquet(chunk_files[0])
        assert len(result) == 100
        assert "area" in result.columns
        assert "intensity" in result.columns


@pytest.mark.unit
class TestCZIReaderStreamClass:
    """Remote CZI must select libCZI's curl stream, not the local-file reader.

    ``czi_reader(path, cache)`` is the local-file overload: handed an http(s)
    URL it fails with ``Error opening the file "<url>"`` without ever
    attempting a fetch. Since bioio-czi became opt-in, that failure is
    terminal for remote CZI rather than falling back to the plugin, so the
    stream class has to be named explicitly.
    """

    @staticmethod
    def _reader_with_recording_backend(monkeypatch, path):
        """Build a CZIReader bypassing __init__ and record the open call."""
        import sys
        import threading
        import types

        calls = []

        class _RecordingReader:
            def __init__(self, *args):
                calls.append(args)

        fake = types.ModuleType("_pylibCZIrw")
        fake.czi_reader = _RecordingReader
        fake.SubBlockCacheOptions = type(
            "SubBlockCacheOptions",
            (),
            {"__init__": lambda self: setattr(self, "pruneOptions", types.SimpleNamespace())},
        )
        fake.CacheType = type("CacheType", (), {"Standard": "Standard"})
        fake.PixelType = type("PixelType", (), {"Gray8": 0, "Gray16": 1, "Gray32": 2, "Gray32Float": 3})
        fake.RgbFloatColor = type("RgbFloatColor", (), {"r": 0.0, "g": 0.0, "b": 0.0})
        fake.IntRect = type("IntRect", (), {})
        fake.DimensionIndex = type("DimensionIndex", (), {})
        monkeypatch.setitem(sys.modules, "_pylibCZIrw", fake)
        monkeypatch.delitem(sys.modules, "bfs2.io.czi_reader", raising=False)

        from bfs2.io.czi_reader import CZIReader, _is_remote_path

        reader = object.__new__(CZIReader)
        reader.path = path
        reader._cache_size_mb = 64
        # The production predicate, not a copy: this test exists to prove a
        # remote path picks the curl stream, so it must not decide "remote" itself.
        reader._is_remote = _is_remote_path(path)
        reader._stream_url = path
        # __del__ -> close() touches these, so a bypassed __init__ must set them.
        reader._pool_readers = []
        reader._pool_lock = threading.Lock()
        reader._reader_urls = {}
        reader._reader = None
        reader._open_reader()
        return calls

    @pytest.mark.parametrize("url", ["http://host/x.czi", "https://s3.us-west-2.amazonaws.com/b/x.czi"])
    def test_http_url_opens_with_the_curl_stream(self, monkeypatch, url):
        calls = self._reader_with_recording_backend(monkeypatch, url)
        assert calls[0][0] == "curl", f"remote CZI must use the curl stream, got {calls[0][0]!r}"
        assert calls[0][1] == url

    def test_local_path_opens_with_the_standard_stream(self, monkeypatch):
        calls = self._reader_with_recording_backend(monkeypatch, "/data/sample.czi")
        assert calls[0][0] == "standard"
        assert calls[0][1] == "/data/sample.czi"

    def test_only_compressed_subblocks_are_cached_on_every_transport(self, monkeypatch):
        """Caching uncompressed blocks is slower for a first read, remote included.

        0f9f28f set this False for remote, following pylibCZIrw's own reader on
        the theory that the connection dominates. Measured on a warm page cache,
        best-of-3: w=4 took 0.063s with False against 0.037s with True, and it
        scaled worst of the cache configurations tried. It only pays when the
        same subblocks are re-read, which single-pass extraction never does.
        """
        remote = self._reader_with_recording_backend(monkeypatch, "https://host/x.czi")
        local = self._reader_with_recording_backend(monkeypatch, "/data/x.czi")
        assert remote[0][2].cacheOnlyCompressed is True
        assert local[0][2].cacheOnlyCompressed is True


@pytest.mark.unit
def test_parquet_dataset_writer_partitions_only_when_asked(tmp_path):
    """Test that chunks stay at the dataset root by default, where its readers glob, and nest only on request."""
    pytest.importorskip("pyarrow")
    import pandas as pd

    from bfs2.io.feature_writer import ParquetDatasetWriter

    df = pd.DataFrame({"object_id": [1, 2], "gpu_voxels": [3, 4]})
    flat = ParquetDatasetWriter(tmp_path / "flat").write_chunk(df, {"position": "P0", "timepoint": 1})
    assert flat.parent == tmp_path / "flat" and list((tmp_path / "flat").glob("*.parquet")) == [flat]
    nested = ParquetDatasetWriter(tmp_path / "hive", partition_cols=["position"]).write_chunk(df, {"position": "P0"})
    assert nested.parent == tmp_path / "hive" / "position=P0"
