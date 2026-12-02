"""Unit tests for ``bfs2.io.tiff_folder``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.io.tiff_folder import (
    AUTO_REGEX,
    DEFAULT_REGEX_NAME,
    DEFAULT_REGEX_PRESETS,
    TiffFolderLayout,
    infer_timepoint_regex,
    load_zstack_from_tiff_folder,
    parse_filename,
    read_tiff_axis_sizes,
    read_tiff_channel_names,
    read_tiff_ome_summary,
    read_tiff_time_interval_ms,
    read_tiff_voxel_sizes,
    resolve_absolute_timepoint,
    resolve_regex,
    scan_tiff_folder,
    summarize_ome_xml,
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

    def test_per_z_files_clamp_a_negative_z_stop_like_the_hyperstack_path(self, tmp_path: Path):
        """A negative z stop selects nothing, as it does for a hyperstack.

        Unclamped, pandas read the stop from the end: (0, -1) returned the first
        two of three planes, where the hyperstack branch returns no planes.
        """
        for z in (0, 1, 2):
            _write_zstack(tmp_path / f"T001_C0_Z{z:02d}.tif", z=1, y=8, x=8)
        layout = TiffFolderLayout(kind="single_scene")
        vol = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=layout, z_range=(0, -1))
        assert vol is None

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


class TestInferTimepointRegex:
    """Filename-pattern inference — the fix for the silent 200 -> 1 collapse.

    The shipped presets matched none of the externally stitched lattice exports,
    and ``scan_tiff_folder`` kept the unmatched files under ``single_scene``, so a
    200-timepoint acquisition was reported as one timepoint with nothing logged.
    """

    @pytest.mark.unit
    def test_infers_the_pattern_of_stitched_lattice_exports(self):
        """Test that the real stitched filenames yield a working T pattern."""
        names = [f"stitched_TP{tp}_stitched.ome.tif" for tp in range(100, 105)]

        regex = infer_timepoint_regex(names)

        assert regex == r"^stitched_TP(?P<T>\d+)_stitched\.ome\.tif$"
        assert [parse_filename(n, regex)["T"] for n in names] == [100, 101, 102, 103, 104]

    @pytest.mark.unit
    def test_infers_a_pattern_with_no_axis_token_at_all(self):
        """Test that a plain numbered series is read as one file per timepoint."""
        regex = infer_timepoint_regex(["frame_0001.tif", "frame_0002.tif", "frame_0003.tif"])

        assert regex is not None
        assert parse_filename("frame_0002.tif", regex)["T"] == 2

    @pytest.mark.unit
    def test_refuses_a_per_z_slice_folder(self):
        """Test that a varying Z run is never mistaken for the time axis.

        ``T001_C0_Z00.tif`` ... varies only its Z number. Claiming it as T turns
        one z-stack into a three-timepoint series.
        """
        names = [f"T001_C0_Z{z:02d}.tif" for z in range(3)]

        assert infer_timepoint_regex(names) is None

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "names",
        [
            pytest.param(["a_C0.tif", "a_C1.tif"], id="channel_token"),
            pytest.param(["Pos0_x.tif", "Pos1_x.tif"], id="position_token"),
            pytest.param(["well01.tif", "well02.tif"], id="well_token"),
            pytest.param(["plate_S0_C0_T0001.tif", "plate_S1_C0_T0001.tif"], id="scene_token"),
            pytest.param(["stackZ01.tif", "stackZ02.tif"], id="camel_case_z_token"),
        ],
    )
    def test_refuses_runs_labelled_as_another_axis(self, names):
        """Test that channel, position and well tokens are never read as time."""
        assert infer_timepoint_regex(names) is None

    @pytest.mark.unit
    @pytest.mark.parametrize("stem", ["frames_", "sync_", "plates_"])
    def test_a_word_ending_in_an_axis_letter_is_not_an_axis_token(self, stem):
        """Test that only a whole token, not a word's last letter, names an axis."""
        regex = infer_timepoint_regex([f"{stem}0001.tif", f"{stem}0002.tif"])

        assert regex is not None
        assert parse_filename(f"{stem}0002.tif", regex)["T"] == 2

    @pytest.mark.unit
    def test_picks_the_time_hinted_run_when_two_vary(self):
        """Test that a time token disambiguates two independently varying numbers."""
        names = ["scan_T001_off0.tif", "scan_T002_off1.tif", "scan_T003_off2.tif"]

        regex = infer_timepoint_regex(names)

        assert regex is not None
        assert parse_filename("scan_T002_off1.tif", regex)["T"] == 2

    @pytest.mark.unit
    def test_refuses_when_two_runs_vary_with_no_time_hint(self):
        """Test that an ambiguous folder yields None rather than a guessed axis."""
        names = ["a1_b1.tif", "a2_b2.tif", "a3_b3.tif"]

        assert infer_timepoint_regex(names) is None

    @pytest.mark.unit
    def test_refuses_mixed_naming(self):
        """Test that filenames of different shapes are not forced into one pattern."""
        assert infer_timepoint_regex(["stitched_TP100.tif", "other_file_2.ome.tif"]) is None

    @pytest.mark.unit
    def test_refuses_a_single_file(self):
        """Test that one filename cannot establish which number varies."""
        assert infer_timepoint_regex(["stitched_TP100_stitched.ome.tif"]) is None

    @pytest.mark.unit
    def test_refuses_names_with_no_digits(self):
        """Test that names carrying no number yield None."""
        assert infer_timepoint_regex(["alpha.tif", "beta.tif"]) is None


class TestResolveRegex:
    """``auto`` resolution, including its fallback."""

    @pytest.mark.unit
    def test_resolves_auto_from_the_filenames(self):
        """Test that AUTO_REGEX becomes the inferred pattern."""
        names = ["stitched_TP100_x.ome.tif", "stitched_TP101_x.ome.tif"]

        assert resolve_regex(AUTO_REGEX, names) == r"^stitched_TP(?P<T>\d+)_x\.ome\.tif$"

    @pytest.mark.unit
    def test_falls_back_to_the_default_preset_when_inference_declines(self):
        """Test that an un-inferable folder keeps the previous default behaviour."""
        names = [f"T001_C0_Z{z:02d}.tif" for z in range(3)]

        assert resolve_regex(AUTO_REGEX, names) == DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]

    @pytest.mark.unit
    def test_passes_an_explicit_regex_through_untouched(self):
        """Test that a user-supplied pattern is never second-guessed."""
        explicit = r"^my_(?P<T>\d+)\.tif$"

        assert resolve_regex(explicit, ["anything.tif"]) == explicit


class TestCollapsedTimelapseIsRejected:
    """A many-file folder must never be reported as a single timepoint."""

    @pytest.mark.unit
    def test_many_files_that_match_nothing_raise_with_a_working_pattern(self, tmp_path: Path):
        """Test that the old default preset now fails loudly and suggests the fix."""
        for tp in range(100, 105):
            _write_zstack(tmp_path / f"stitched_TP{tp}_stitched.ome.tif", z=2, y=4, x=4)
        layout = TiffFolderLayout(regex=DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME])

        with pytest.raises(ValueError, match="resolved to a single timepoint"):
            tiff_folder_to_image_metadata(tmp_path, layout)

    @pytest.mark.unit
    def test_the_error_names_the_pattern_that_would_work(self, tmp_path: Path):
        """Test that the message hands the user a copy-and-paste regex."""
        for tp in range(100, 103):
            _write_zstack(tmp_path / f"stitched_TP{tp}_stitched.ome.tif", z=2, y=4, x=4)
        layout = TiffFolderLayout(regex=DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME])

        with pytest.raises(ValueError) as excinfo:
            tiff_folder_to_image_metadata(tmp_path, layout)

        assert repr(r"^stitched_TP(?P<T>\d+)_stitched\.ome\.tif$") in str(excinfo.value)

    @pytest.mark.unit
    def test_the_default_layout_reads_the_series_instead_of_collapsing_it(self, tmp_path: Path):
        """Test that the default layout now reports every timepoint.

        Before the fix this returned ``n_timepoints == 1`` for any number of
        files, with no warning.
        """
        for tp in range(100, 106):
            _write_zstack(tmp_path / f"stitched_TP{tp}_stitched.ome.tif", z=2, y=4, x=4)

        # Voxel sizes are supplied because the synthetic files carry none and
        # tiff_folder_to_image_metadata refuses to invent them.
        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(voxel_xy_um=0.1, voxel_z_um=0.5))

        assert meta.n_timepoints == 6

    @pytest.mark.unit
    def test_a_single_unmatched_file_is_still_allowed(self, tmp_path: Path):
        """Test that a genuine one-file folder is not rejected as a collapsed series."""
        _write_zstack(tmp_path / "just_one_stack.tif", z=3, y=4, x=4)

        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(voxel_xy_um=0.1, voxel_z_um=0.5))

        assert meta.n_timepoints == 1


class TestSummarizeOmeXml:
    """The Load Data metadata table's data source.

    A caption saying "voxel autodetected from ome_xml" names the source but not
    the contents, so an embedded value nobody can see cannot be checked against
    the acquisition it claims to describe.
    """

    #: Trimmed from a real patched lattice timepoint.
    OME = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
        'Creator="BFS2 embed_czi_metadata_in_tiffs.py 1.0">'
        '<Instrument ID="Instrument:0">'
        '<Microscope Model="Lattice Lightsheet"/>'
        '<Objective Model="Objective Observation" ID="Objective:0" Immersion="Water" '
        'LensNA="1.0" NominalMagnification="44.83"/>'
        "</Instrument>"
        '<Image ID="Image:0">'
        "<AcquisitionDate>2026-06-27T00:06:56.490252Z</AcquisitionDate>"
        '<ObjectiveSettings ID="Objective:0" Medium="Water" RefractiveIndex="1.33"/>'
        '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="1426" SizeY="1400" '
        'SizeZ="951" SizeC="2" SizeT="1" PhysicalSizeX="0.145" PhysicalSizeXUnit="&#181;m" '
        'PhysicalSizeZ="0.145" PhysicalSizeZUnit="&#181;m" TimeIncrement="309.487" TimeIncrementUnit="s">'
        '<Channel ID="Channel:0:0" Name="TL" EmissionWavelength="597.0" AcquisitionMode="Other"/>'
        '<Channel ID="Channel:0:1" Name="EGFP" EmissionWavelength="524.0"/>'
        '<TiffData IFD="0" PlaneCount="1902"/>'
        '<Plane TheZ="0" TheT="0" TheC="0" DeltaT="299.8" ExposureTime="10.0"/>'
        "</Pixels></Image>"
        '<StructuredAnnotations><MapAnnotation ID="Annotation:0"><Value>'
        '<M K="Channel0.ZenAcquisitionMode">LatticeLightsheet</M>'
        '<M K="MeasuredIntervalMeanSeconds">309.4872</M>'
        "</Value></MapAnnotation></StructuredAnnotations></OME>"
    )

    @pytest.mark.unit
    def test_reports_calibration_and_timing(self):
        """Test that voxel size and time increment appear with their units."""
        summary = summarize_ome_xml(self.OME)

        assert summary["Voxel X"] == "0.145 µm"
        assert summary["Voxel Z"] == "0.145 µm"
        assert summary["Time increment"] == "309.487 s"
        assert summary["Size"] == "X=1426, Y=1400, Z=951, C=2, T=1"

    @pytest.mark.unit
    def test_reports_channels_objective_and_acquisition_date(self):
        """Test that identity fields reach the table, not just geometry."""
        summary = summarize_ome_xml(self.OME)

        assert "Name=TL" in summary["Channel 0"]
        assert "Name=EGFP" in summary["Channel 1"]
        assert "NominalMagnification=44.83" in summary["Objective"]
        assert summary["Microscope"] == "Lattice Lightsheet"
        assert summary["Refractive index"] == "1.33"
        assert summary["Acquisition date"].startswith("2026-06-27")

    @pytest.mark.unit
    def test_reports_per_plane_timing(self):
        """Test that the measured DeltaT of this timepoint is shown."""
        summary = summarize_ome_xml(self.OME)

        assert "DeltaT=299.8" in summary["Plane C0"]
        assert "ExposureTime=10.0" in summary["Plane C0"]

    @pytest.mark.unit
    def test_reports_the_provenance_annotation(self):
        """Test that MapAnnotation entries surface, including what OME could not express.

        ``LatticeLightsheet`` is not an OME AcquisitionMode and is written to the
        Channel as ``Other``; the annotation is the only place it survives.
        """
        summary = summarize_ome_xml(self.OME)

        assert summary["Channel0.ZenAcquisitionMode"] == "LatticeLightsheet"
        assert summary["MeasuredIntervalMeanSeconds"] == "309.4872"
        assert summary["Creator"].startswith("BFS2 embed_czi_metadata_in_tiffs.py")

    @pytest.mark.unit
    def test_unparseable_xml_yields_an_empty_summary(self):
        """Test that a malformed description cannot take the page down."""
        assert summarize_ome_xml("<not<valid>") == {}

    @pytest.mark.unit
    def test_read_tiff_ome_summary_returns_empty_for_a_plain_tiff(self, tmp_path: Path):
        """Test that a TIFF with no OME-XML yields an empty summary, not an error."""
        path = tmp_path / "plain.tif"
        tifffile.imwrite(path, np.zeros((4, 4), dtype=np.uint16))

        assert read_tiff_ome_summary(path) == {}


class TestResolveAbsoluteTimepoint:
    """Logical 1..N timepoints mapped onto whatever the filenames number.

    The preview/crop and filelist paths count 1..N. A stitched series numbered
    TP100..TP299 has no ``T=1``, so passing the logical index straight through
    matched nothing: ``load_zstack_from_tiff_folder`` logged "no files match
    scene=0 t=1 c=1" and the histogram reported "Could not load volume".
    """

    @staticmethod
    def _folder(tmp_path: Path, first: int, count: int) -> Path:
        for tp in range(first, first + count):
            _write_zstack(tmp_path / f"stitched_TP{tp}_stitched.ome.tif", z=2, y=4, x=4)
        return tmp_path

    @pytest.mark.unit
    def test_maps_logical_one_to_the_first_filename_timepoint(self, tmp_path: Path):
        """Test that logical 1 resolves to TP100, not to a non-existent T=1."""
        df = scan_tiff_folder(self._folder(tmp_path, 100, 5), TiffFolderLayout())

        assert resolve_absolute_timepoint(df, 0, 1) == 100
        assert resolve_absolute_timepoint(df, 0, 2) == 101
        assert resolve_absolute_timepoint(df, 0, 5) == 104

    @pytest.mark.unit
    def test_is_a_no_op_when_filenames_already_start_at_one(self, tmp_path: Path):
        """Test that the existing T001.. convention is unchanged."""
        for tp in range(1, 4):
            _write_zstack(tmp_path / f"T{tp:03d}_C0.tif", z=2, y=4, x=4)
        df = scan_tiff_folder(tmp_path, TiffFolderLayout(kind="single_scene"))

        assert [resolve_absolute_timepoint(df, 0, t) for t in (1, 2, 3)] == [1, 2, 3]

    @pytest.mark.unit
    def test_out_of_range_yields_a_value_that_matches_nothing(self, tmp_path: Path):
        """Test that overshooting returns no volume rather than clamping to the last frame.

        Clamping would silently hand back the final timepoint repeated, which is
        exactly the failure the hyperstack reader documents as unacceptable.
        """
        df = scan_tiff_folder(self._folder(tmp_path, 100, 3), TiffFolderLayout())

        resolved = resolve_absolute_timepoint(df, 0, 99)

        assert resolved not in set(df["t"].dropna().astype(int))

    @pytest.mark.unit
    def test_passes_through_when_filenames_carry_no_timepoint(self, tmp_path: Path):
        """Test that a folder whose files hold T internally keeps the logical index.

        The hyperstack reader applies its own 1-based convention to that value.
        """
        _write_zstack(tmp_path / "only_one_stack.tif", z=3, y=4, x=4)
        df = scan_tiff_folder(tmp_path, TiffFolderLayout(kind="single_scene"))

        assert resolve_absolute_timepoint(df, 0, 7) == 7

    @pytest.mark.unit
    def test_loading_the_first_timepoint_through_the_mapping_returns_a_volume(self, tmp_path: Path):
        """Test the end-to-end path the histogram uses: logical 0 -> a real volume."""
        folder = self._folder(tmp_path, 100, 4)
        layout = TiffFolderLayout()
        df = scan_tiff_folder(folder, layout)

        # What _load_tiff_folder_zstack now does: 0-based preview index -> 1-based
        # logical -> absolute filename T.
        absolute = resolve_absolute_timepoint(df, 0, 0 + 1)
        volume = load_zstack_from_tiff_folder(folder, scene_idx=0, t=absolute, c=0, layout=layout, df=df)

        assert volume is not None
        assert volume.shape[-2:] == (4, 4)


class TestTimepointLabels:
    """The timepoint numbers the filenames encode, reported alongside the count.

    ``tp_range`` and the filelist's tp_start/tp_end count 1..N positionally, so a
    correct "1-200" looks wrong next to files named TP100..TP299. Reporting the
    encoded labels makes the two schemes visible instead of implicit.
    """

    @pytest.mark.unit
    def test_labels_report_the_encoded_timepoint_numbers(self, tmp_path: Path):
        """Test that a TP100.. series reports its real numbering, not 1..N."""
        for tp in range(100, 105):
            _write_zstack(tmp_path / f"stitched_TP{tp}_stitched.ome.tif", z=2, y=4, x=4)

        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(voxel_xy_um=0.1, voxel_z_um=0.5))

        assert meta.n_timepoints == 5
        assert meta.timepoint_labels == [100, 101, 102, 103, 104]

    @pytest.mark.unit
    def test_labels_are_none_when_filenames_carry_no_timepoint(self, tmp_path: Path):
        """Test that a folder with no timepoint token reports None, not [0]."""
        _write_zstack(tmp_path / "single_stack.tif", z=3, y=4, x=4)

        meta = tiff_folder_to_image_metadata(tmp_path, TiffFolderLayout(voxel_xy_um=0.1, voxel_z_um=0.5))

        assert meta.timepoint_labels is None


class TestZRangeRead:
    """Decode only the crop's Z planes instead of the whole stack.

    Staging read all 951 planes and then sliced to 702, decompressing a quarter
    of the volume purely to discard it — and the read is ~80% of a staged file's
    cost. The restricted read must be byte-identical to the slice it replaces.
    """

    @staticmethod
    def _hyperstack(tmp_path: Path, n_z: int = 10, n_c: int = 2) -> Path:
        folder = tmp_path / "stitched"
        folder.mkdir()
        rng = np.random.default_rng(5)
        vol = rng.integers(0, 500, size=(n_c, n_z, 6, 7), dtype=np.uint16)
        tifffile.imwrite(
            folder / "stitched_TP100_stitched.ome.tif",
            vol,
            photometric="minisblack",
            metadata={"axes": "CZYX"},
            ome=True,
        )
        return folder

    @pytest.mark.unit
    def test_z_range_matches_reading_everything_then_slicing(self, tmp_path: Path):
        """Test that the restricted read equals full[z0:z1], exactly."""
        folder = self._hyperstack(tmp_path)
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(folder, layout)

        full = load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df)
        sub = load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df, z_range=(2, 7))

        assert sub.shape == (5, 6, 7)
        np.testing.assert_array_equal(sub, full[2:7])

    @pytest.mark.unit
    def test_z_range_selects_the_right_channel(self, tmp_path: Path):
        """Test that restricting Z does not disturb channel selection."""
        folder = self._hyperstack(tmp_path)
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(folder, layout)

        c0 = load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=0, layout=layout, df=df, z_range=(1, 4))
        c1 = load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df, z_range=(1, 4))

        assert c0.shape == c1.shape == (3, 6, 7)
        assert not np.array_equal(c0, c1)

    @pytest.mark.unit
    def test_a_z_range_beyond_the_stack_is_clamped(self, tmp_path: Path):
        """Test that an over-long range yields the available planes, not an error."""
        folder = self._hyperstack(tmp_path, n_z=10)
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(folder, layout)

        sub = load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df, z_range=(5, 999))

        assert sub.shape == (5, 6, 7)

    @pytest.mark.unit
    def test_an_empty_z_range_returns_none(self, tmp_path: Path):
        """Test that a range selecting no planes reports no data rather than an empty array."""
        folder = self._hyperstack(tmp_path)
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(folder, layout)

        assert (
            load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df, z_range=(50, 60))
            is None
        )

    @pytest.mark.unit
    def test_no_z_range_is_unchanged(self, tmp_path: Path):
        """Test that omitting z_range still returns the whole stack."""
        folder = self._hyperstack(tmp_path, n_z=10)
        layout = TiffFolderLayout(kind="single_scene")
        df = scan_tiff_folder(folder, layout)

        assert load_zstack_from_tiff_folder(folder, scene_idx=0, t=100, c=1, layout=layout, df=df).shape == (10, 6, 7)


@pytest.mark.unit
def test_scan_exposes_the_resolved_pattern_not_the_auto_sentinel(tmp_path):
    """The collapse error is the user's only diagnostic, and `auto` is not a
    pattern they can inspect or correct. scan_tiff_folder resolves AUTO_REGEX to a
    concrete pattern but kept it local, so the message read
    "the filename pattern 'auto' captured no T, C or Z"."""
    from bfs2.io.tiff_folder import AUTO_REGEX, TiffFolderLayout, scan_tiff_folder

    for t in range(3):
        (tmp_path / f"stitched_TP{100 + t}_stitched.ome.tif").write_bytes(b"")

    df = scan_tiff_folder(tmp_path, TiffFolderLayout(regex=AUTO_REGEX))
    resolved = df.attrs.get("resolved_regex")
    assert resolved is not None, "the resolved pattern must be exposed to callers"
    assert resolved != AUTO_REGEX, f"still the sentinel: {resolved!r}"


@pytest.mark.unit
def test_require_channel_select_refuses_the_whole_file_fallback(tmp_path):
    """A declared multi-channel file the hyperstack reader cannot index must not
    fall through to the plain reader.

    `_load_plain_tiff_zyx_local` reads the file WHOLE -- it honours neither `c`
    nor `z_range`. The staging path then wrote every channel under one C label
    AND kept the full Z extent, with the result indistinguishable downstream from
    a correctly channel-selected, Z-cropped stack.
    """
    import numpy as np
    import tifffile

    from bfs2.io.tiff_folder import TiffFolderLayout, load_zstack_from_tiff_folder, scan_tiff_folder

    # 6 pages, written as a plain stack (no axes metadata), while the FILENAME
    # declares two channels -- the shape the hyperstack reader declines.
    path = tmp_path / "sample_S0_C0_T0001.tif"
    tifffile.imwrite(path, np.zeros((6, 4, 5), dtype=np.uint16), photometric="minisblack")

    layout = TiffFolderLayout(regex=r"^(?P<scene>.+_S\d+)_C(?P<c>\d+)_T(?P<t>\d+)")
    df = scan_tiff_folder(tmp_path, layout)

    lenient = load_zstack_from_tiff_folder(tmp_path, scene_idx=0, t=1, c=0, layout=layout, df=df, z_range=(0, 2))
    assert lenient is not None and lenient.shape[0] == 6, "the fallback reads the file whole, ignoring z_range"

    strict = load_zstack_from_tiff_folder(
        tmp_path,
        scene_idx=0,
        t=1,
        c=0,
        layout=layout,
        df=df,
        z_range=(0, 2),
        require_channel_select=True,
    )
    assert strict is None, "a caller that needs a real channel selection must get a read failure, not a guess"
