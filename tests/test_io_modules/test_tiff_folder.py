"""Unit tests for ``bfs2.io.tiff_folder``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.io.tiff_folder import (
    DEFAULT_REGEX_NAME,
    DEFAULT_REGEX_PRESETS,
    TiffFolderLayout,
    load_zstack_from_tiff_folder,
    parse_filename,
    read_tiff_axis_sizes,
    read_tiff_channel_names,
    read_tiff_time_interval_ms,
    read_tiff_voxel_sizes,
    scan_tiff_folder,
    tiff_folder_to_image_metadata,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_zstack(
    path: Path,
    z: int = 4,
    y: int = 16,
    x: int = 16,
    *,
    ome: bool = False,
    ome_meta: dict | None = None,
    imagej: bool = False,
    imagej_meta: dict | None = None,
) -> Path:
    """Write a synthetic 3D TIFF and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vol = np.random.randint(0, 4096, (z, y, x), dtype=np.uint16)
    if ome:
        tifffile.imwrite(str(path), vol, ome=True, metadata=ome_meta or {"axes": "ZYX"})
    elif imagej:
        tifffile.imwrite(str(path), vol, imagej=True, metadata=imagej_meta or {})
    else:
        tifffile.imwrite(str(path), vol)
    return path


# ---------------------------------------------------------------------------
# parse_filename
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParseFilename:
    def test_default_regex_extracts_S_T_C(self):
        regex = DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
        out = parse_filename("D9_1_T001_C0.tif", regex)
        assert out == {"S": "D9_1", "T": 1, "C": 0, "Z": None}

    def test_default_regex_extracts_T_C_with_no_scene(self):
        regex = DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
        out = parse_filename("T001_C2.tif", regex)
        assert out == {"S": None, "T": 1, "C": 2, "Z": None}

    def test_default_regex_extracts_Z_when_present(self):
        regex = DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
        out = parse_filename("Pos5_T010_C1_Z03.tiff", regex)
        assert out == {"S": "Pos5", "T": 10, "C": 1, "Z": 3}

    def test_micromanager_preset(self):
        regex = DEFAULT_REGEX_PRESETS["micromanager"]
        out = parse_filename("img_channel000_position002_time000005_z003.tif", regex)
        assert out == {"S": "002", "T": 5, "C": 0, "Z": 3}

    def test_tc_only_preset(self):
        regex = DEFAULT_REGEX_PRESETS["TC_only"]
        out = parse_filename("T7_C1.tif", regex)
        assert out == {"S": None, "T": 7, "C": 1, "Z": None}

    def test_regex_miss_returns_all_none(self):
        regex = DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
        out = parse_filename("not_a_match.png", regex)
        assert out == {"S": None, "T": None, "C": None, "Z": None}


# ---------------------------------------------------------------------------
# read_tiff_voxel_sizes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReadTiffVoxelSizes:
    def test_reads_ome_xml_physical_sizes(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ome.tif",
            ome=True,
            ome_meta={
                "axes": "ZYX",
                "PhysicalSizeX": 0.325,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": 0.325,
                "PhysicalSizeYUnit": "µm",
                "PhysicalSizeZ": 1.0,
                "PhysicalSizeZUnit": "µm",
            },
        )
        out = read_tiff_voxel_sizes(p)
        assert out["x"] == pytest.approx(0.325)
        assert out["y"] == pytest.approx(0.325)
        assert out["z"] == pytest.approx(1.0)
        assert out["source"] == "ome_xml"

    def test_reads_imagej_spacing(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ij.tif",
            imagej=True,
            imagej_meta={"spacing": 0.5, "unit": "um"},
        )
        out = read_tiff_voxel_sizes(p)
        # ImageJ spacing is z spacing
        assert out["z"] == pytest.approx(0.5)

    def test_reads_imagej_xy_from_resolution_tags(self, tmp_path: Path):
        """ImageJ writes ResolutionUnit=none and carries the unit itself."""
        p = tmp_path / "ij_xy.tif"
        vol = np.zeros((4, 16, 16), dtype=np.uint16)
        tifffile.imwrite(
            str(p),
            vol,
            imagej=True,
            resolution=(1 / 0.325, 1 / 0.325),
            metadata={"spacing": 1.46, "unit": "micron"},
        )
        out = read_tiff_voxel_sizes(p)
        assert out["x"] == pytest.approx(0.325, rel=1e-4)
        assert out["y"] == pytest.approx(0.325, rel=1e-4)
        assert out["z"] == pytest.approx(1.46)

    def test_converts_ome_nanometer_units_to_um(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ome_nm.tif",
            ome=True,
            ome_meta={
                "axes": "ZYX",
                "PhysicalSizeX": 325.0,
                "PhysicalSizeXUnit": "nm",
                "PhysicalSizeZ": 1.0,
                "PhysicalSizeZUnit": "µm",
            },
        )
        out = read_tiff_voxel_sizes(p)
        assert out["x"] == pytest.approx(0.325)
        assert out["z"] == pytest.approx(1.0)

    def test_uncalibrated_resolution_tags_are_rejected(self, tmp_path: Path):
        """XResolution=1/1 with no unit is a writer default, not a pixel size."""
        p = tmp_path / "plain.tif"
        tifffile.imwrite(str(p), np.zeros((4, 16, 16), dtype=np.uint16))
        out = read_tiff_voxel_sizes(p)
        assert out["x"] is None and out["y"] is None

    def test_unreadable_returns_all_none(self, tmp_path: Path):
        p = tmp_path / "broken.tif"
        p.write_bytes(b"not a tiff")
        out = read_tiff_voxel_sizes(p)
        assert out["x"] is None and out["y"] is None and out["z"] is None


# ---------------------------------------------------------------------------
# read_tiff_time_interval_ms
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReadTiffTimeIntervalMs:
    def test_reads_imagej_finterval_as_seconds(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ij_t.tif",
            imagej=True,
            imagej_meta={"finterval": 420.0, "unit": "micron"},
        )
        assert read_tiff_time_interval_ms(p) == pytest.approx(420_000.0)

    def test_reads_ome_time_increment_with_unit(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ome_t.tif",
            ome=True,
            ome_meta={"axes": "ZYX", "TimeIncrement": 7.0, "TimeIncrementUnit": "min"},
        )
        assert read_tiff_time_interval_ms(p) == pytest.approx(420_000.0)

    def test_returns_none_when_absent(self, tmp_path: Path):
        p = _write_zstack(tmp_path / "no_t.tif")
        assert read_tiff_time_interval_ms(p) is None


# ---------------------------------------------------------------------------
# read_tiff_channel_names
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReadTiffChannelNames:
    def test_reads_ome_channel_names(self, tmp_path: Path):
        p = tmp_path / "ome_ch.tif"
        vol = np.zeros((2, 3, 4, 4), dtype=np.uint16)
        tifffile.imwrite(
            str(p),
            vol,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "CZYX", "Channel": {"Name": ["EGFP", "mCherry"]}},
        )
        assert read_tiff_channel_names(p, 2) == ["EGFP", "mCherry"]

    def test_reads_bioformats_info_block_names(self, tmp_path: Path):
        """ZEN/CZI exports flatten channel names into the ImageJ Info block."""
        info = "\n".join(
            [
                "SizeC = 3",
                "DisplaySetting|Channel|Name = T-PMT-T4",  # single-valued decoy
                "Information|Image|Channel|Name #1 = mCher-T3",
                "Information|Image|Channel|Name #2 = AF647-T4",
                "Information|Image|Channel|Name #3 = T-PMT-T4",
            ]
        )
        p = _write_zstack(tmp_path / "ij_info.tif", imagej=True, imagej_meta={"Info": info})
        assert read_tiff_channel_names(p, 3) == ["mCher-T3", "AF647-T4", "T-PMT-T4"]

    def test_unsuffixed_info_key_maps_to_first_channel(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ij_one.tif",
            imagej=True,
            imagej_meta={"Info": "Information|Image|Channel|Name = DAPI"},
        )
        assert read_tiff_channel_names(p, 1) == ["DAPI"]

    def test_partial_names_are_padded_not_dropped(self, tmp_path: Path):
        p = _write_zstack(
            tmp_path / "ij_partial.tif",
            imagej=True,
            imagej_meta={"Info": "Information|Image|Channel|Name #2 = AF647-T4"},
        )
        assert read_tiff_channel_names(p, 3) == ["Channel_0", "AF647-T4", "Channel_2"]

    def test_returns_none_when_no_names_embedded(self, tmp_path: Path):
        p = _write_zstack(tmp_path / "plain_ch.tif")
        assert read_tiff_channel_names(p, 3) is None

    def test_zero_channels_returns_none(self, tmp_path: Path):
        p = _write_zstack(tmp_path / "zero_ch.tif")
        assert read_tiff_channel_names(p, 0) is None


# ---------------------------------------------------------------------------
# read_tiff_axis_sizes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReadTiffAxisSizes:
    def test_maps_hyperstack_axes_to_sizes(self, tmp_path: Path):
        p = tmp_path / "hyper.tif"
        vol = np.zeros((3, 20, 2, 16, 16), dtype=np.uint16)
        tifffile.imwrite(str(p), vol, imagej=True, metadata={"axes": "TZCYX"})
        out = read_tiff_axis_sizes(p)
        assert out["T"] == 3
        assert out["Z"] == 20
        assert out["C"] == 2
        assert out["Y"] == 16 and out["X"] == 16

    def test_unreadable_returns_empty(self, tmp_path: Path):
        p = tmp_path / "broken.tif"
        p.write_bytes(b"not a tiff")
        assert read_tiff_axis_sizes(p) == {}


# ---------------------------------------------------------------------------
# scan_tiff_folder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScanTiffFolder:
    def test_subdir_per_scene_layout(self, tmp_path: Path):
        for scene in ("D9_1", "E10_1"):
            for t in (1, 2):
                for c in (0, 1):
                    _write_zstack(tmp_path / scene / f"T{t:03d}_C{c}.tif")
        layout = TiffFolderLayout(kind="subdir_per_scene")
        df = scan_tiff_folder(tmp_path, layout)
        assert sorted(df["scene_key"].unique().tolist()) == ["D9_1", "E10_1"]
        assert sorted(df["scene_idx"].unique().tolist()) == [0, 1]
        # Each scene has 4 files (2 T × 2 C).
        assert len(df) == 8
        # Verify T and C extraction worked.
        assert sorted(df["t"].unique().tolist()) == [1, 2]
        assert sorted(df["c"].unique().tolist()) == [0, 1]

    def test_flat_multi_scene_layout(self, tmp_path: Path):
        for scene in ("D9_1", "E10_1"):
            for t in (1, 2):
                _write_zstack(tmp_path / f"{scene}_T{t:03d}_C0.tif")
        layout = TiffFolderLayout(kind="flat_multi_scene")
        df = scan_tiff_folder(tmp_path, layout)
        assert sorted(df["scene_key"].unique().tolist()) == ["D9_1", "E10_1"]
        assert len(df) == 4

    def test_single_scene_layout(self, tmp_path: Path):
        for t in (1, 2, 3):
            _write_zstack(tmp_path / f"T{t:03d}_C0.tif")
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(tmp_path, layout)
        assert df["scene_idx"].nunique() == 1
        assert len(df) == 3

    def test_auto_detects_subdir(self, tmp_path: Path):
        for scene in ("a", "b"):
            _write_zstack(tmp_path / scene / "T001_C0.tif")
        layout = TiffFolderLayout(kind="auto")
        df = scan_tiff_folder(tmp_path, layout)
        assert df["scene_idx"].nunique() == 2

    def test_auto_detects_flat_multi_scene(self, tmp_path: Path):
        for scene in ("D9_1", "E10_1"):
            _write_zstack(tmp_path / f"{scene}_T001_C0.tif")
        layout = TiffFolderLayout(kind="auto")
        df = scan_tiff_folder(tmp_path, layout)
        assert df["scene_idx"].nunique() == 2

    def test_auto_falls_back_to_single_scene(self, tmp_path: Path):
        for t in (1, 2):
            _write_zstack(tmp_path / f"T{t:03d}_C0.tif")
        layout = TiffFolderLayout(kind="auto")
        df = scan_tiff_folder(tmp_path, layout)
        assert df["scene_idx"].nunique() == 1

    def test_empty_directory_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="No TIFF files"):
            scan_tiff_folder(tmp_path, TiffFolderLayout(kind="single_scene"))

    def test_no_matches_for_regex_raises(self, tmp_path: Path):
        _write_zstack(tmp_path / "garbage.tif")
        layout = TiffFolderLayout(kind="flat_multi_scene", regex=r"^MUST_NOT_MATCH$")
        with pytest.raises(ValueError, match="matched layout"):
            scan_tiff_folder(tmp_path, layout)


# ---------------------------------------------------------------------------
# tiff_folder_to_image_metadata
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTiffFolderToImageMetadata:
    def test_returns_scene_count_and_voxel_from_ome(self, tmp_path: Path):
        for scene in ("D9_1", "E10_1"):
            for t in (1, 2):
                for c in (0, 1):
                    _write_zstack(
                        tmp_path / scene / f"T{t:03d}_C{c}.tif",
                        z=5,
                        y=32,
                        x=32,
                        ome=True,
                        ome_meta={
                            "axes": "ZYX",
                            "PhysicalSizeX": 0.108,
                            "PhysicalSizeY": 0.108,
                            "PhysicalSizeZ": 0.29,
                        },
                    )
        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(kind="auto"))
        assert meta.n_scenes == 2
        assert meta.n_timepoints == 2
        assert meta.n_channels == 2
        assert meta.scene_names == ["D9_1", "E10_1"]
        assert meta.voxel_size_x_um == pytest.approx(0.108)
        assert meta.voxel_size_z_um == pytest.approx(0.29)
        assert meta.file_type == "tiff_folder"
        # shape = (T, C, Z, Y, X)
        assert meta.shape[2:] == (5, 32, 32)

    def test_explicit_voxel_override_wins(self, tmp_path: Path):
        _write_zstack(
            tmp_path / "T001_C0.tif",
            ome=True,
            ome_meta={"axes": "ZYX", "PhysicalSizeX": 0.5, "PhysicalSizeZ": 1.0},
        )
        layout = TiffFolderLayout(kind="single_scene", voxel_xy_um=0.2, voxel_z_um=0.4)
        meta = tiff_folder_to_image_metadata(tmp_path, layout)
        assert meta.voxel_size_x_um == pytest.approx(0.2)
        assert meta.voxel_size_z_um == pytest.approx(0.4)

    def test_raises_when_no_metadata_and_no_overrides(self, tmp_path: Path):
        """Silent defaults removed — must fail loudly with actionable text."""
        _write_zstack(tmp_path / "T001_C0.tif")
        with pytest.raises(ValueError, match="Voxel sampling could not be determined"):
            tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(kind="single_scene"))

    def test_single_imagej_hyperstack_file_maps_tczyx(self, tmp_path: Path):
        """A whole TZCYX hyperstack in one file: T/C/Z come from its axes.

        The filename carries no T/C/Z tokens, so the axis string is the only
        source. Slicing the trailing three dimensions would report C (2) as
        the z-depth.
        """
        vol = np.zeros((3, 20, 2, 32, 32), dtype=np.uint16)
        tifffile.imwrite(
            str(tmp_path / "stack.tif"),
            vol,
            imagej=True,
            resolution=(1 / 0.829, 1 / 0.829),
            metadata={"axes": "TZCYX", "spacing": 1.46, "unit": "micron", "finterval": 420.0},
        )
        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(kind="single_scene"))
        assert meta.shape == (3, 2, 20, 32, 32)
        assert meta.dims == "TCZYX"
        assert meta.n_timepoints == 3
        assert meta.n_channels == 2
        assert meta.voxel_size_x_um == pytest.approx(0.829, rel=1e-3)
        assert meta.voxel_size_z_um == pytest.approx(1.46)
        assert meta.time_interval_ms == pytest.approx(420_000.0)


# ---------------------------------------------------------------------------
# load_zstack_from_tiff_folder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadZstackFromTiffFolder:
    def test_slices_tc_out_of_a_hyperstack_file(self, tmp_path: Path):
        """One TZCYX file: (t, c) must select the matching sub-volume.

        Without axis-aware indexing the whole 5D array came back for every
        (t, c), so every timepoint and channel saw identical pixels.
        """
        vol = np.arange(2 * 5 * 3 * 4 * 4, dtype=np.uint16).reshape(2, 5, 3, 4, 4)
        tifffile.imwrite(str(tmp_path / "stack.tif"), vol, imagej=True, metadata={"axes": "TZCYX"})
        layout = TiffFolderLayout(kind="single_scene")
        for t in (1, 2):
            for c in (0, 1, 2):
                out = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=t, c=c, layout=layout)
                assert out is not None
                assert out.shape == (5, 4, 4)
                np.testing.assert_array_equal(out, vol[t - 1, :, c])

    def test_loads_single_zstack_file(self, tmp_path: Path):
        _write_zstack(tmp_path / "T001_C0.tif", z=7, y=8, x=8)
        layout = TiffFolderLayout(kind="single_scene")
        vol = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=layout)
        assert vol is not None
        assert vol.shape == (7, 8, 8)

    def test_stacks_per_z_files(self, tmp_path: Path):
        for z in (0, 1, 2):
            _write_zstack(tmp_path / f"T001_C0_Z{z:02d}.tif", z=1, y=8, x=8)
        layout = TiffFolderLayout(kind="single_scene")
        vol = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=layout)
        assert vol is not None
        # 3 files × 1 z slice each, but synthetic helper writes them as z=1 stacks.
        # The stacker squeezes single-z files; expect shape (3, 8, 8).
        assert vol.shape == (3, 8, 8)

    def test_no_match_returns_none(self, tmp_path: Path):
        _write_zstack(tmp_path / "T001_C0.tif")
        layout = TiffFolderLayout(kind="single_scene")
        vol = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=99, c=0, layout=layout)
        assert vol is None


# ---------------------------------------------------------------------------
# _is_placeholder_channel_name
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestIsPlaceholderChannelName:
    @pytest.mark.parametrize(
        "name",
        [
            "Channel_0",
            "Channel:1",
            "Channel 2",
            "channel_10",
            "Channel",
            "",
            "   ",
            "Channel:0:0",  # bioio's generated OME identifier
            "Channel:1:2",
        ],
    )
    def test_generic_names_are_placeholders(self, name: str):
        from bfs2.io.metadata_extractor import _is_placeholder_channel_name

        assert _is_placeholder_channel_name(name) is True

    @pytest.mark.parametrize("name", ["EGFP", "mCher-T3", "488", "640", "Ch2", "0"])
    def test_real_names_are_not_placeholders(self, name: str):
        """Bare wavelengths like "488" are real names — BR matching keys on them."""
        from bfs2.io.metadata_extractor import _is_placeholder_channel_name

        assert _is_placeholder_channel_name(name) is False


@pytest.mark.unit
class TestHyperstackOutOfRangeReturnsNone:
    """Out-of-range (t, c) must report "no data", never the nearest frame.

    Clamping handed back the last existing timepoint, so a tp_range that
    overshot the file silently produced duplicate frames. It must match the
    multi-file branch, which returns None when nothing matches.
    """

    def _write(self, tmp_path: Path, n_t: int, n_c: int) -> Path:
        vol = np.arange(n_t * 3 * n_c * 4 * 4, dtype=np.uint16).reshape(n_t, 3, n_c, 4, 4)
        tifffile.imwrite(str(tmp_path / "stack.tif"), vol, imagej=True, metadata={"axes": "TZCYX"})
        return tmp_path

    def test_timepoint_past_end_returns_none(self, tmp_path: Path):
        root = self._write(tmp_path, n_t=3, n_c=2)
        layout = TiffFolderLayout(kind="single_scene")
        assert load_zstack_from_tiff_folder(root, scene_idx=0, t=4, c=0, layout=layout) is None

    def test_channel_past_end_returns_none(self, tmp_path: Path):
        root = self._write(tmp_path, n_t=3, n_c=2)
        layout = TiffFolderLayout(kind="single_scene")
        assert load_zstack_from_tiff_folder(root, scene_idx=0, t=1, c=5, layout=layout) is None

    def test_in_range_still_returns_the_right_volume(self, tmp_path: Path):
        root = self._write(tmp_path, n_t=3, n_c=2)
        ref = tifffile.imread(str(root / "stack.tif"))
        layout = TiffFolderLayout(kind="single_scene")
        got = load_zstack_from_tiff_folder(root, scene_idx=0, t=3, c=1, layout=layout)
        assert got is not None
        np.testing.assert_array_equal(got, ref[2, :, 1])

    def test_plain_zstack_still_falls_back_to_whole_file(self, tmp_path: Path):
        """No in-file T/C axes: the plain reader path must be unaffected."""
        tifffile.imwrite(str(tmp_path / "plain.tif"), np.zeros((5, 4, 4), dtype=np.uint16))
        layout = TiffFolderLayout(kind="single_scene")
        got = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=layout)
        assert got is not None and got.shape == (5, 4, 4)


@pytest.mark.unit
class TestUnlabeledDepthAxisFallback:
    """The bare-3D depth fallback must not claim a C or T axis as z-depth."""

    def test_cyx_file_has_depth_one_and_keeps_its_channels(self, tmp_path: Path):
        vol = np.zeros((3, 8, 8), dtype=np.uint16)
        tifffile.imwrite(str(tmp_path / "cyx.tif"), vol, imagej=True, metadata={"axes": "CYX"})
        meta = tiff_folder_to_image_metadata(
            tmp_path, TiffFolderLayout(kind="single_scene", voxel_xy_um=0.5, voxel_z_um=1.0)
        )
        # shape is (T, C, Z, Y, X)
        assert meta.n_channels == 3
        assert meta.shape[2] == 1, "C must not be reported as z-depth"
        assert meta.shape[-2:] == (8, 8)

    def test_truly_unlabeled_3d_still_uses_that_axis_as_depth(self, tmp_path: Path):
        # No axes metadata: tifffile labels the leading axis Q/I/S.
        tifffile.imwrite(str(tmp_path / "plain.tif"), np.zeros((6, 8, 8), dtype=np.uint16))
        meta = tiff_folder_to_image_metadata(
            tmp_path, TiffFolderLayout(kind="single_scene", voxel_xy_um=0.5, voxel_z_um=1.0)
        )
        assert meta.shape[2] == 6


@pytest.mark.unit
class TestHyperstackReadFailureDoesNotFallBack:
    """A read failure AFTER the T/C axes are confirmed must not use the plain reader.

    The plain reader returns the whole 5D array as if it were one Z-stack, so
    every (t, c) would get identical data -- the defect this function prevents.
    """

    def test_confirmed_hyperstack_read_error_returns_none(self, tmp_path: Path, monkeypatch):
        import tifffile as _tf

        from bfs2.io import tiff_folder as tfmod

        vol = np.arange(2 * 3 * 2 * 4 * 4, dtype=np.uint16).reshape(2, 3, 2, 4, 4)
        tifffile.imwrite(str(tmp_path / "stack.tif"), vol, imagej=True, metadata={"axes": "TZCYX"})

        real_asarray = _tf.TiffPageSeries.asarray

        def _boom(self, *a, **kw):
            if "key" in kw:  # the page-selection read, after axes are confirmed
                raise OSError("simulated truncated read")
            return real_asarray(self, *a, **kw)

        monkeypatch.setattr(_tf.TiffPageSeries, "asarray", _boom)

        out = tfmod.load_zstack_from_tiff_folder(
            tmp_path, scene_idx=0, t=1, c=0, layout=TiffFolderLayout(kind="single_scene")
        )
        assert out is None, "must report no data, not the whole 5D array"

    def test_plain_zstack_read_error_still_uses_plain_reader(self, tmp_path: Path):
        """Not a hyperstack: the plain reader remains the correct path."""
        tifffile.imwrite(str(tmp_path / "plain.tif"), np.zeros((5, 4, 4), dtype=np.uint16))
        out = load_zstack_from_tiff_folder(
            tmp_path, scene_idx=0, t=1, c=0, layout=TiffFolderLayout(kind="single_scene")
        )
        assert out is not None and out.shape == (5, 4, 4)


@pytest.mark.unit
class TestUnreadableFileDoesNotRaiseFromHandler:
    """A failure BEFORE the axis checks must still return, not raise.

    ``confirmed_hyperstack`` is read by the exception handler for every
    failure. Binding it only after the axis checks made an unreadable file
    raise UnboundLocalError out of the handler, so staging failed with that
    instead of the actionable ValueError.
    """

    def test_unreadable_file_returns_sentinel(self, tmp_path: Path):
        from bfs2.io.tiff_folder import _NOT_HYPERSTACK, _load_zyx_from_hyperstack

        bad = tmp_path / "notatiff.tif"
        bad.write_bytes(b"this is not a tiff at all")
        assert _load_zyx_from_hyperstack(str(bad), t=1, c=0) is _NOT_HYPERSTACK

    def test_unreadable_file_via_public_loader_falls_back(self, tmp_path: Path):
        """The caller may then try the plain reader, which reports its own error.

        Asserting only ``Exception`` would also pass on the UnboundLocalError
        this guards against, so exclude that type explicitly.
        """
        bad = tmp_path / "notatiff.tif"
        bad.write_bytes(b"this is not a tiff at all")
        with pytest.raises(Exception) as exc_info:  # noqa: B017 - narrowed below
            load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=TiffFolderLayout(kind="single_scene"))
        assert not isinstance(exc_info.value, UnboundLocalError), (
            "the unbound-local regression is back; the reader should surface a TIFF read error"
        )
