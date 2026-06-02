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

    def test_unreadable_returns_all_none(self, tmp_path: Path):
        p = tmp_path / "broken.tif"
        p.write_bytes(b"not a tiff")
        out = read_tiff_voxel_sizes(p)
        assert out["x"] is None and out["y"] is None and out["z"] is None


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


# ---------------------------------------------------------------------------
# load_zstack_from_tiff_folder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadZstackFromTiffFolder:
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
