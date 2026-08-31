"""Focused regression tests for Phase 1 / Workstream 1C IO correctness fixes.

Covers code-review findings I5, I6, I7, I16, and I17. All tests are pure-logic
(CPU only) and rely on small fakes / monkeypatching rather than real microscope
files.
"""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _install_fake_pylibczirw(monkeypatch):
    """Install a minimal fake ``_pylibCZIrw`` so ``bfs2.io.czi_reader`` imports.

    The real package needs a compiled C extension (and CMake) that is not
    available in this environment, but ``_parse_czi_pixel_sizes`` only depends
    on ``xml.etree``. This stub satisfies the module-level imports/annotations.
    """
    fake = types.ModuleType("_pylibCZIrw")

    class _PixelType:
        Gray8 = "Gray8"
        Gray16 = "Gray16"
        Gray32 = "Gray32"
        Gray32Float = "Gray32Float"

    class _RgbFloatColor:
        r = g = b = 0.0

    fake.PixelType = _PixelType
    fake.RgbFloatColor = _RgbFloatColor
    fake.IntRect = type("IntRect", (), {})
    fake.czi_reader = type("czi_reader", (), {})
    fake.SubBlockCacheOptions = type("SubBlockCacheOptions", (), {})
    fake.CacheType = type("CacheType", (), {"Standard": "Standard"})
    fake.DimensionIndex = type("DimensionIndex", (), {})
    monkeypatch.setitem(sys.modules, "_pylibCZIrw", fake)
    monkeypatch.delitem(sys.modules, "bfs2.io.czi_reader", raising=False)


# ---------------------------------------------------------------------------
# I7 — metadata_extractor: safe_glob args were swapped in the legacy dir branch
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI7SafeGlobArgOrder:
    """The legacy directory branch must locate ND2/CZI files inside a folder.

    Before the fix it called ``safe_glob(path, "*.nd2")`` (args reversed), so
    the glob never matched and the directory path itself was handed to BioImage.
    """

    def test_directory_with_nd2_resolves_to_the_nd2_file(self, tmp_path, monkeypatch):
        import bfs2.io.metadata_extractor as me

        nd2_file = tmp_path / "sample.nd2"
        nd2_file.write_bytes(b"not a real nd2")

        captured = {}

        class FakeBioImage:
            def __init__(self, path, **kwargs):
                captured["path"] = path
                raise RuntimeError("stop here — we only care about the resolved path")

        monkeypatch.setattr(me, "_get_bioimage_class", lambda: (FakeBioImage, None))

        with pytest.raises(ValueError) as excinfo:
            me.extract_metadata(str(tmp_path))

        # The resolved path handed to BioImage must be the ND2 file, not the dir.
        assert captured["path"].endswith("sample.nd2")
        assert "sample.nd2" in str(excinfo.value)

    def test_directory_with_czi_resolves_to_the_czi_file(self, tmp_path, monkeypatch):
        """CZI now resolves into the pylibczirw fast path, not BioImage — but still to the file."""
        import bfs2.io.metadata_extractor as me

        czi_file = tmp_path / "sample.czi"
        czi_file.write_bytes(b"not a real czi")

        captured = {}

        class FakeCZIReader:
            def __init__(self, path):
                captured["path"] = path
                raise RuntimeError("stop here")

        fake = types.ModuleType("bfs2.io.czi_reader")
        fake.CZIReader = FakeCZIReader
        monkeypatch.setitem(sys.modules, "bfs2.io.czi_reader", fake)

        with pytest.raises(ValueError):
            me.extract_metadata(str(tmp_path))

        assert captured["path"].endswith("sample.czi")


# ---------------------------------------------------------------------------
# I16 — _extract_dimensions must re-raise instead of returning a dummy shape
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI16ExtractDimensionsReRaises:
    def test_raises_instead_of_returning_dummy_shape(self):
        from bfs2.io.metadata_extractor import _extract_dimensions

        class BrokenBio:
            @property
            def dask_data(self):
                raise RuntimeError("cannot read dims")

        with pytest.raises(ValueError) as excinfo:
            _extract_dimensions(BrokenBio(), scene=None)

        # Must not silently return the old (1, 1, 1, 512, 512) placeholder.
        assert "dimensions" in str(excinfo.value).lower()

    def test_happy_path_still_returns_dims(self):
        from bfs2.io.metadata_extractor import _extract_dimensions

        class FakeData:
            dims = ("T", "C", "Z", "Y", "X")
            sizes = {"T": 3, "C": 2, "Z": 5, "Y": 64, "X": 64, "S": 1}

        class FakeBio:
            dask_data = FakeData()
            scenes = ["S0"]

        info = _extract_dimensions(FakeBio(), scene=None)
        assert info["n_timepoints"] == 3
        assert info["n_channels"] == 2
        assert info["shape"] == (3, 2, 5, 64, 64)


# ---------------------------------------------------------------------------
# I17 — CZI Y voxel size parsed independently of X
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI17CziYPixelSize:
    @staticmethod
    def _xml(distances):
        items = "".join(f'<Distance Id="{axis}"><Value>{val}</Value></Distance>' for axis, val in distances)
        return f"<ImageDocument><Metadata><Scaling><Items>{items}</Items></Scaling></Metadata></ImageDocument>"

    def test_anisotropic_xy_parsed_separately(self, monkeypatch):
        _install_fake_pylibczirw(monkeypatch)
        from bfs2.io.czi_reader import _parse_czi_pixel_sizes

        # X = 0.1 µm, Y = 0.2 µm, Z = 0.5 µm (values in meters in the XML).
        xml = self._xml([("X", 0.1e-6), ("Y", 0.2e-6), ("Z", 0.5e-6)])
        x, y, z = _parse_czi_pixel_sizes(xml)
        assert x == pytest.approx(0.1)
        assert y == pytest.approx(0.2)
        assert z == pytest.approx(0.5)
        # The whole point of the fix: Y must not be silently reused from X.
        assert y != x

    def test_missing_y_falls_back_to_x(self, monkeypatch):
        _install_fake_pylibczirw(monkeypatch)
        from bfs2.io.czi_reader import _parse_czi_pixel_sizes

        xml = self._xml([("X", 0.1e-6), ("Z", 0.5e-6)])
        x, y, z = _parse_czi_pixel_sizes(xml)
        assert x == pytest.approx(0.1)
        assert y == pytest.approx(0.1)  # fallback to X
        assert z == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# I5 — RemoteND2Reader parses voxel sizes itself (no second file open)
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI5ReaderParsesVoxelSizes:
    def _bare_reader(self):
        from bfs2.io.remote_file_utils import RemoteND2Reader

        reader = object.__new__(RemoteND2Reader)
        reader._chunkmap = {}
        reader._file = MagicMock()
        reader.voxel_size_x_um = None
        reader.voxel_size_y_um = None
        reader.voxel_size_z_um = None
        reader.num_timepoints = 1
        reader.num_z = 1
        reader.num_scenes = 1
        reader.num_channels = 1
        reader.component_count = 1
        reader.sequence_count = 0
        reader.scene_positions = []
        reader.scene_names = []
        reader.estimated_well_ids = []
        reader.time_interval_ms = 0.0
        reader._loop_order = []
        reader._loop_counts = {}
        reader.channels = []
        reader._channel_to_component = []
        return reader

    def test_parse_metadata_extracts_xy_calibration(self):
        reader = self._bare_reader()
        reader._chunkmap = {b"ImageMetadataSeqLV|0!": (0, 100)}
        meta = {"SLxPictureMetadata": {"dCalibration": 0.065, "sPicturePlanes": {}}}

        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch("nd2._parse._clx_lite.json_from_clx_lite_variant", return_value=meta),
        ):
            reader._parse_metadata()

        assert reader.voxel_size_x_um == pytest.approx(0.065)
        assert reader.voxel_size_y_um == pytest.approx(0.065)

    def test_parse_experiment_loops_extracts_z_step(self):
        reader = self._bare_reader()
        reader._chunkmap = {b"ImageMetadataLV!": (0, 100)}
        reader._parse_loop_info_json = MagicMock(return_value=None)
        reader._parse_position_arrays = MagicMock(return_value=(None, None))
        reader._parse_time_interval = MagicMock()
        exp = {"SLxExperiment": {"eType": 4, "uLoopPars": {"uiCount": 41, "dZStep": 0.5}}}

        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch("nd2._parse._clx_lite.json_from_clx_lite_variant", return_value=exp),
        ):
            reader._parse_experiment_loops()

        assert reader.num_z == 41
        assert reader.voxel_size_z_um == pytest.approx(0.5)

    def test_z_step_fallback_from_low_high(self):
        reader = self._bare_reader()
        reader._chunkmap = {b"ImageMetadataLV!": (0, 100)}
        reader._parse_loop_info_json = MagicMock(return_value=None)
        reader._parse_position_arrays = MagicMock(return_value=(None, None))
        reader._parse_time_interval = MagicMock()
        exp = {
            "SLxExperiment": {
                "eType": 4,
                "uLoopPars": {"uiCount": 11, "dZStep": 0.0, "dZLow": 0.0, "dZHigh": 10.0},
            }
        }

        with (
            patch("nd2._parse._chunk_decode.read_nd2_chunk", return_value=b"fake"),
            patch("nd2._parse._clx_lite.json_from_clx_lite_variant", return_value=exp),
        ):
            reader._parse_experiment_loops()

        assert reader.voxel_size_z_um == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# I6 — remote ND2 metadata must raise instead of defaulting to 1.0 µm,
#       and I5 — it must not reopen the file via get_nd2_metadata_remote.
# ---------------------------------------------------------------------------
@pytest.mark.unit
class TestI6RemoteNd2VoxelHandling:
    class _FakeReader:
        """Minimal stand-in for RemoteND2Reader as a context manager."""

        def __init__(self, *, voxel):
            self.width = 64
            self.height = 64
            self.num_z = 5
            self.num_channels = 2
            self.num_timepoints = 3
            self.num_scenes = 1
            self.channels = ["DAPI", "GFP"]
            self.scene_names = ["Scene_0"]
            self.scene_positions = None
            self.estimated_well_ids = None
            self.time_interval_ms = None
            self.voxel_size_x_um, self.voxel_size_y_um, self.voxel_size_z_um = voxel

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _patch(self, monkeypatch, *, voxel):
        import bfs2.io.remote_file_utils as rfu

        fake_reader = self._FakeReader(voxel=voxel)
        monkeypatch.setattr(rfu, "RemoteND2Reader", lambda url: fake_reader)

        # If the code reopens the file for voxel sizes, fail loudly.
        def _boom(url):
            raise AssertionError("get_nd2_metadata_remote should not be called (I5 dedupe)")

        monkeypatch.setattr(rfu, "get_nd2_metadata_remote", _boom)

    def test_missing_voxel_sizes_raise(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_remote_nd2

        self._patch(monkeypatch, voxel=(None, None, None))
        with pytest.raises(ValueError):
            _extract_metadata_remote_nd2("https://example.com/sample.nd2")

    def test_partial_missing_voxel_raises(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_remote_nd2

        # X/Y present, Z missing must still fail rather than default Z to 1.0.
        self._patch(monkeypatch, voxel=(0.1, 0.1, None))
        with pytest.raises(ValueError):
            _extract_metadata_remote_nd2("https://example.com/sample.nd2")

    def test_present_voxel_sizes_used_without_reopen(self, monkeypatch):
        from bfs2.io.metadata_extractor import _extract_metadata_remote_nd2

        self._patch(monkeypatch, voxel=(0.1, 0.12, 0.5))
        meta = _extract_metadata_remote_nd2("https://example.com/sample.nd2")

        assert meta.voxel_size_x_um == pytest.approx(0.1)
        assert meta.voxel_size_y_um == pytest.approx(0.12)
        assert meta.voxel_size_z_um == pytest.approx(0.5)
        assert meta.n_timepoints == 3
        assert meta.n_channels == 2
        assert meta.shape == (3, 2, 5, 64, 64)
