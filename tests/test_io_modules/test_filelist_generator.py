"""Unit tests for bfs2.io.filelist_generator."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from bfs2.config.parameter_schema import CropParameters
from bfs2.io.filelist_generator import (
    CSV_COLUMN_ORDER,
    FilelistInputRow,
    _coerce_bool_or_none,
    _coerce_crop_coords,
    _coerce_int_or_none,
    _coerce_str_or_none,
    _is_blank,
    _read_skeleton_csv,
    generate_filelist_from_paths_csv,
    generate_filelist_from_single_path,
)
from bfs2.io.metadata_extractor import ImageMetadata
from bfs2.io.scene_resolver import SceneSelectionError


def _fake_metadata(n_scenes: int, scene_names: list[str] | None = None) -> ImageMetadata:
    return ImageMetadata(
        voxel_size_x_um=0.1,
        voxel_size_y_um=0.1,
        voxel_size_z_um=0.5,
        shape=(1, 1, 10, 256, 256),
        dims="TCZYX",
        n_timepoints=1,
        n_channels=1,
        n_scenes=n_scenes,
        channel_names=["ch0"],
        scene_names=scene_names or [f"Scene_{i}" for i in range(n_scenes)],
        file_type="czi",
    )


@pytest.mark.unit
class TestCoercionHelpers:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, True),
            ("", True),
            ("   ", True),
            (float("nan"), True),
            ("foo", False),
            (0, False),
            (False, False),
        ],
    )
    def test_is_blank(self, value, expected):
        assert _is_blank(value) is expected

    def test_coerce_int_or_none(self):
        assert _coerce_int_or_none("5") == 5
        assert _coerce_int_or_none(7.0) == 7
        assert _coerce_int_or_none("") is None
        assert _coerce_int_or_none(None) is None
        assert _coerce_int_or_none("not-an-int") is None

    def test_coerce_str_or_none(self):
        assert _coerce_str_or_none("  abc  ") == "abc"
        assert _coerce_str_or_none("") is None
        assert _coerce_str_or_none(None) is None

    def test_coerce_bool_or_none(self):
        assert _coerce_bool_or_none(True) is True
        assert _coerce_bool_or_none("FALSE") is False
        assert _coerce_bool_or_none("yes") is True
        assert _coerce_bool_or_none("") is None

    def test_coerce_crop_coords_full(self):
        row = {
            "crop_z_min": 0,
            "crop_z_max": 10,
            "crop_y_min": 50,
            "crop_y_max": 200,
            "crop_x_min": 50,
            "crop_x_max": 200,
        }
        assert _coerce_crop_coords(row) == (0, 10, 50, 200, 50, 200)

    def test_coerce_crop_coords_partial_returns_none(self):
        row = {
            "crop_z_min": 0,
            "crop_z_max": 10,
            "crop_y_min": "",
            "crop_y_max": 200,
            "crop_x_min": 50,
            "crop_x_max": 200,
        }
        assert _coerce_crop_coords(row) is None

    def test_coerce_crop_coords_empty_returns_none(self):
        assert _coerce_crop_coords({}) is None


@pytest.mark.unit
class TestReadSkeletonCsv:
    def test_path_only(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text("path\n/a.czi\n/b.nd2\n")
        rows = _read_skeleton_csv(csv)
        assert [r.path for r in rows] == ["/a.czi", "/b.nd2"]
        assert all(r.br_path is None for r in rows)
        assert all(r.crop_coords is None for r in rows)

    def test_with_extra_columns(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text("path,br_path,tp_start,channels\n/a.czi,/bg.czi,5,0\n/b.nd2,,,\n")
        rows = _read_skeleton_csv(csv)
        assert rows[0].br_path == "/bg.czi"
        assert rows[0].tp_start == 5
        assert rows[0].channels == "0"
        assert rows[1].br_path is None
        assert rows[1].tp_start is None
        assert rows[1].channels is None

    def test_with_full_crop_coords_pulled_through(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text(
            "path,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n/a.czi,0,10,50,200,50,200\n"
        )
        rows = _read_skeleton_csv(csv)
        assert rows[0].crop_coords == (0, 10, 50, 200, 50, 200)

    def test_partial_crop_coords_dropped(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text(
            "path,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n/a.czi,0,10,,200,50,200\n"
        )
        rows = _read_skeleton_csv(csv)
        assert rows[0].crop_coords is None

    def test_missing_path_column_raises(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text("not_path\n/a.czi\n")
        with pytest.raises(ValueError, match="missing required 'path' column"):
            _read_skeleton_csv(csv)

    def test_blank_path_rows_dropped(self, tmp_path: Path):
        csv = tmp_path / "skel.csv"
        csv.write_text("path\n/a.czi\n\n/b.nd2\n")
        rows = _read_skeleton_csv(csv)
        assert [r.path for r in rows] == ["/a.czi", "/b.nd2"]


@pytest.mark.unit
class TestGenerateFilelistFromSinglePath:
    def test_writes_csv_with_gui_schema(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")  # presence is the only thing checked
        meta = _fake_metadata(3, ["A", "B", "C"])

        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
            )

        assert result.csv_path.exists()
        assert result.csv_path.parent.name == "paths_csv"
        df = pd.read_csv(result.csv_path)
        assert list(df.columns) == CSV_COLUMN_ORDER
        assert len(df) == 3
        assert df["scenes"].tolist() == ["A", "B", "C"]
        assert df["selected"].tolist() == [True, True, True]  # default = all
        assert df["valid"].tolist() == [True, True, True]
        assert df["scene_index"].tolist() == [0, 1, 2]

    def test_default_filename_pattern(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(1)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(path=fake_path, output_dir=tmp_path / "out")
        import re

        assert re.match(r"file_list_\d{8}_\d{6}\.csv", result.csv_path.name)

    def test_custom_filename(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(1)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                csv_filename="custom.csv",
            )
        assert result.csv_path.name == "custom.csv"

    def test_selected_filter_marks_only_specified_scenes(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(4, ["A", "B", "C", "D"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                selected="0,2",
            )
        assert result.dataframe["selected"].tolist() == [True, False, True, False]
        assert result.n_selected_scenes == 2

    def test_selected_by_name(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(3, ["D9_1", "E10_1", "F11_1"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                selected="E10_1",
            )
        assert result.dataframe["selected"].tolist() == [False, True, False]

    def test_selected_unknown_name_raises(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(2, ["A", "B"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            with pytest.raises(SceneSelectionError):
                generate_filelist_from_single_path(
                    path=fake_path,
                    output_dir=tmp_path / "out",
                    selected="ZZZ",
                )

    def test_crop_disabled_leaves_columns_null(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(2)
        params = CropParameters(crop_enabled=False)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                crop_params=params,
            )
        for col in ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"):
            assert result.dataframe[col].isna().all()
        assert result.n_crop_computed == 0

    def test_crop_enabled_only_computes_for_selected_scenes(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(3)
        params = CropParameters(crop_enabled=True)
        fake_volume = np.zeros((10, 256, 256), dtype=np.uint16)

        with (
            patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta),
            patch("bfs2.io.filelist_generator._load_zstack_for_scene", return_value=fake_volume) as load_mock,
            patch(
                "bfs2.io.filelist_generator._compute_crop_for_scene",
                return_value=(0, 10, 50, 200, 50, 200),
            ) as compute_mock,
        ):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                crop_params=params,
                selected="1",
            )

        assert load_mock.call_count == 1
        assert compute_mock.call_count == 1
        df = result.dataframe
        assert pd.isna(df.loc[0, "crop_z_min"])
        assert df.loc[1, "crop_z_min"] == 0
        assert df.loc[1, "crop_x_max"] == 200
        assert pd.isna(df.loc[2, "crop_z_min"])
        assert result.n_crop_computed == 1

    def test_crop_failure_recorded_other_scenes_succeed(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(2)
        params = CropParameters(crop_enabled=True)

        side_effects = [(0, 10, 50, 200, 50, 200), RuntimeError("boom")]
        fake_volume = np.zeros((10, 256, 256), dtype=np.uint16)

        with (
            patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta),
            patch("bfs2.io.filelist_generator._load_zstack_for_scene", return_value=fake_volume),
            patch(
                "bfs2.io.filelist_generator._compute_crop_for_scene",
                side_effect=side_effects,
            ),
        ):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                crop_params=params,
            )

        assert result.n_crop_computed == 1
        assert result.n_crop_failed == 1
        assert result.crop_errors[0][2] == "boom"

    def test_br_path_threaded_into_every_row(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(3)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                br_path="/data/bg.czi",
            )
        assert (result.dataframe["br_path"] == "/data/bg.czi").all()

    def test_tp_start_and_tp_end_propagated(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(2)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(
                path=fake_path,
                output_dir=tmp_path / "out",
                tp_start=3,
                tp_end=7,
            )
        df = result.dataframe
        assert (df["tp_start"] == 3).all()
        assert (df["tp_end"] == 7).all()

    def test_output_dir_auto_created(self, tmp_path: Path):
        fake_path = tmp_path / "movie.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(1)
        out = tmp_path / "deeply" / "nested" / "out"
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(path=fake_path, output_dir=out)
        assert result.csv_path.parent == out / "paths_csv"
        assert result.csv_path.exists()

    def test_missing_input_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            generate_filelist_from_single_path(
                path=tmp_path / "nope.czi",
                output_dir=tmp_path / "out",
            )

    def test_single_scene_file(self, tmp_path: Path):
        fake_path = tmp_path / "solo.czi"
        fake_path.write_bytes(b"")
        meta = _fake_metadata(1)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_single_path(path=fake_path, output_dir=tmp_path / "out")
        assert len(result.dataframe) == 1
        assert result.n_selected_scenes == 1


@pytest.mark.unit
class TestGenerateFilelistFromPathsCsv:
    def _write_skel(self, dir: Path, content: str) -> Path:
        skel = dir / "skel.csv"
        skel.write_text(content)
        return skel

    def test_two_files_three_scenes_each(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path\n{a}\n{b}\n")
        meta = _fake_metadata(3)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
            )
        assert result.n_input_files == 2
        assert result.n_total_scenes == 6
        assert result.n_selected_scenes == 6
        df = result.dataframe
        assert df.iloc[0]["path"] == str(a)
        assert df.iloc[3]["path"] == str(b)

    def test_plate_columns_copied_onto_every_scene_row(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,Metadata_Plate,Metadata_Well\n{a},0012345,E9\n{b},,\n")
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=_fake_metadata(1)):
            result = generate_filelist_from_paths_csv(paths_csv=skel, output_dir=tmp_path / "out")
        df = result.dataframe
        assert (df.loc[0, "Metadata_Plate"], df.loc[0, "Metadata_Well"]) == ("0012345", "E09")  # zeros kept
        assert df.loc[1, ["Metadata_Plate", "Metadata_Well"]].isna().all()

    def test_a_blank_plate_cell_never_becomes_the_string_na(self, tmp_path: Path):
        """Plate columns read as ``string`` dtype, so a blank cell is ``pd.NA``.

        It was stringified to ``"<NA>"`` and carried onto every scene row; a CSV round
        trip read it back as missing, which hid it from the test above.
        """
        assert _is_blank(pd.NA)
        assert _coerce_str_or_none(pd.NA) is None
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,Metadata_Plate,Metadata_Well\n{a},P1,\n")
        (row,) = _read_skeleton_csv(skel)
        assert row.plate_metadata == {"Metadata_Plate": "P1"}

    def test_plate_barcode_spans_scenes_but_one_well_for_many_scenes_raises(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,Metadata_Plate\n{a},P1\n")
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=_fake_metadata(3)):
            result = generate_filelist_from_paths_csv(paths_csv=skel, output_dir=tmp_path / "out")
        assert result.dataframe["Metadata_Plate"].tolist() == ["P1"] * 3
        skel = self._write_skel(tmp_path, f"path,Metadata_Plate,Metadata_Well\n{a},P1,A1\n")
        with (
            patch("bfs2.io.filelist_generator.extract_metadata", return_value=_fake_metadata(3)),
            pytest.raises(ValueError, match="3 scenes"),
        ):
            generate_filelist_from_paths_csv(paths_csv=skel, output_dir=tmp_path / "out")

    def test_input_row_br_path_overrides_cli(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,br_path\n{a},/per/file/bg.czi\n{b},\n")
        meta = _fake_metadata(1)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                br_path="/cli/fallback.czi",
            )
        df = result.dataframe
        assert df.iloc[0]["br_path"] == "/per/file/bg.czi"
        assert df.iloc[1]["br_path"] == "/cli/fallback.czi"

    def test_selected_applies_per_file(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path\n{a}\n{b}\n")
        meta = _fake_metadata(3, ["s0", "s1", "s2"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                selected="0,2",
            )
        df = result.dataframe
        assert df["selected"].tolist() == [True, False, True, True, False, True]

    def test_pre_supplied_crop_coords_short_circuit_crop(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = self._write_skel(
            tmp_path,
            f"path,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n{a},0,10,50,200,50,200\n",
        )
        meta = _fake_metadata(2)
        params = CropParameters(crop_enabled=True)

        with (
            patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta),
            patch("bfs2.io.filelist_generator._load_zstack_for_scene") as load_mock,
            patch("bfs2.io.filelist_generator._compute_crop_for_scene") as compute_mock,
        ):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                crop_params=params,
            )

        load_mock.assert_not_called()
        compute_mock.assert_not_called()
        df = result.dataframe
        assert df.loc[0, "crop_z_min"] == 0
        assert df.loc[0, "crop_x_max"] == 200
        assert df.loc[1, "crop_z_min"] == 0  # both rows reuse the file-level coords
        assert df.loc[1, "crop_x_max"] == 200

    def test_missing_path_in_skeleton_skipped(self, tmp_path: Path):
        good = tmp_path / "good.czi"
        good.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path\n{good}\n{tmp_path / 'missing.czi'}\n")
        meta = _fake_metadata(2)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
            )
        assert result.n_input_files == 1
        assert result.n_total_scenes == 2

    def test_all_files_missing_raises(self, tmp_path: Path):
        skel = self._write_skel(tmp_path, "path\n/nope/a.czi\n/nope/b.czi\n")
        with pytest.raises(ValueError, match="were skipped"):
            generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
            )

    def test_missing_path_column_raises(self, tmp_path: Path):
        skel = self._write_skel(tmp_path, "not_path\n/a.czi\n")
        with pytest.raises(ValueError, match="missing required 'path' column"):
            generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
            )

    def test_skeleton_not_found_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            generate_filelist_from_paths_csv(
                paths_csv=tmp_path / "missing.csv",
                output_dir=tmp_path / "out",
            )

    def test_per_row_tp_start_falls_back_to_cli(self, tmp_path: Path):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,tp_start\n{a},5\n{b},\n")
        meta = _fake_metadata(1)
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                tp_start=99,
            )
        df = result.dataframe
        assert df.iloc[0]["tp_start"] == 5
        assert df.iloc[1]["tp_start"] == 99

    def test_per_file_pre_selected_false_deselects_all_scenes(self, tmp_path: Path):
        """Skeleton CSV row marked selected=False keeps all scenes deselected even with --selected."""
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,selected\n{a},True\n{b},False\n")
        meta = _fake_metadata(3, ["s0", "s1", "s2"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
            )
        df = result.dataframe
        # File a (selected=True): all three scenes selected.
        assert df.iloc[0]["selected"] is True or df.iloc[0]["selected"]  # numpy/python bool
        assert bool(df.loc[df["path"] == str(a), "selected"].all())
        # File b (selected=False): all three scenes deselected.
        assert not bool(df.loc[df["path"] == str(b), "selected"].any())

    def test_per_file_pre_selected_false_overrides_explicit_selected(self, tmp_path: Path):
        """Even with --selected naming a scene, a row marked selected=False stays deselected."""
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,selected\n{a},False\n")
        meta = _fake_metadata(3, ["s0", "s1", "s2"])
        with patch("bfs2.io.filelist_generator.extract_metadata", return_value=meta):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                selected="0,2",
            )
        assert not bool(result.dataframe["selected"].any())

    def test_pre_selected_false_skips_selected_name_resolution(self, tmp_path: Path):
        """Deselected files must not run --selected name resolution.

        Regression: --selected referencing a scene name that exists in some files
        but not in a deselected file would previously raise SceneSelectionError
        before the per-file deselection gate had a chance to short-circuit.
        """
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        b = tmp_path / "b.czi"
        b.write_bytes(b"")
        skel = self._write_skel(tmp_path, f"path,selected\n{a},True\n{b},False\n")

        # File A has the scene name the user requested; file B does not.
        meta_a = _fake_metadata(2, ["wanted_scene", "other"])
        meta_b = _fake_metadata(2, ["completely_different", "scene"])

        def _meta_for(path, *args, **kwargs):
            return meta_a if str(a) in str(path) else meta_b

        with patch("bfs2.io.filelist_generator.extract_metadata", side_effect=_meta_for):
            result = generate_filelist_from_paths_csv(
                paths_csv=skel,
                output_dir=tmp_path / "out",
                selected="wanted_scene",
            )
        df = result.dataframe
        # File A: the named scene is selected.
        assert bool(df.loc[(df["path"] == str(a)) & (df["scenes"] == "wanted_scene"), "selected"].iloc[0])
        # File B: every row deselected — no SceneSelectionError raised.
        assert not bool(df.loc[df["path"] == str(b), "selected"].any())

    def test_input_row_dataclass_fields(self):
        row = FilelistInputRow(path="/a.czi", br_path="/bg.czi", tp_start=1)
        assert row.path == "/a.czi"
        assert row.br_path == "/bg.czi"
        assert row.tp_start == 1
        assert row.crop_coords is None
        assert row.tiff_layout_json is None


def _write_tif_folder(root: Path, scenes: list[str], n_t: int, n_c: int) -> None:
    """Synthesize a subdir-per-scene TIFF acquisition layout for tests."""
    import tifffile

    for scene in scenes:
        for t in range(1, n_t + 1):
            for c in range(n_c):
                p = root / scene / f"T{t:03d}_C{c}.tif"
                p.parent.mkdir(parents=True, exist_ok=True)
                vol = np.zeros((3, 8, 8), dtype=np.uint16)
                tifffile.imwrite(
                    str(p),
                    vol,
                    ome=True,
                    metadata={
                        "axes": "ZYX",
                        "PhysicalSizeX": 0.108,
                        "PhysicalSizeY": 0.108,
                        "PhysicalSizeZ": 0.29,
                    },
                )


@pytest.mark.unit
class TestTiffFolderInputs:
    def test_generate_filelist_for_tiff_folder_subdir_per_scene(self, tmp_path: Path):
        from bfs2.io.tiff_folder import TiffFolderLayout

        acq = tmp_path / "acq"
        _write_tif_folder(acq, ["D9_1", "E10_1"], n_t=2, n_c=2)

        layout = TiffFolderLayout(kind="subdir_per_scene")
        result = generate_filelist_from_single_path(
            path=acq,
            output_dir=tmp_path / "out",
            tiff_layout=layout,
        )
        df = result.dataframe
        # Two scenes from subdir layout.
        assert len(df) == 2
        assert sorted(df["scenes"].tolist()) == ["D9_1", "E10_1"]
        assert all(df["selected"])
        # Layout JSON round-trips through the CSV column.
        assert df["tiff_layout_json"].notna().all()

    def test_layout_from_json_invalid_raises(self):
        """Malformed tiff_layout_json must surface as ValueError naming the column."""
        from bfs2.io.filelist_generator import _layout_from_json

        with pytest.raises(ValueError, match="tiff_layout_json"):
            _layout_from_json("not json {{")

    def test_layout_from_json_blank_returns_none(self):
        """Blank cells are valid: no override → None."""
        from bfs2.io.filelist_generator import _layout_from_json

        assert _layout_from_json("") is None
        assert _layout_from_json(None) is None

    def test_tiff_layout_json_round_trips_via_skeleton(self, tmp_path: Path):
        from bfs2.io.filelist_generator import _layout_from_json, _layout_to_json
        from bfs2.io.tiff_folder import TiffFolderLayout

        acq = tmp_path / "acq"
        _write_tif_folder(acq, ["s1", "s2"], n_t=1, n_c=1)

        layout = TiffFolderLayout(kind="subdir_per_scene", voxel_xy_um=0.5, voxel_z_um=2.0)
        layout_json = _layout_to_json(layout)
        skel = tmp_path / "skel.csv"
        # Use pandas to handle CSV quoting of the JSON column properly.
        pd.DataFrame([{"path": str(acq), "tiff_layout_json": layout_json}]).to_csv(skel, index=False)

        result = generate_filelist_from_paths_csv(
            paths_csv=skel,
            output_dir=tmp_path / "out",
        )
        df = result.dataframe
        # Each row carries the same layout JSON we put in the skeleton.
        roundtripped = _layout_from_json(df["tiff_layout_json"].iloc[0])
        assert roundtripped is not None
        assert roundtripped.kind == "subdir_per_scene"
        assert roundtripped.voxel_xy_um == pytest.approx(0.5)
        assert roundtripped.voxel_z_um == pytest.approx(2.0)


@pytest.mark.unit
def test_blank_plate_cells_read_as_string_dtype_na_stay_missing():
    """``read_csv(dtype="string")`` yields ``pd.NA`` for a blank cell; it must not become the text "<NA>"."""
    from bfs2.io.filelist_generator import _coerce_str_or_none, _is_blank

    assert _is_blank(pd.NA) and _is_blank(float("nan")) and _is_blank(None) and _is_blank("  ")
    assert not _is_blank("0012345") and not _is_blank(0)
    assert _coerce_str_or_none(pd.NA) is None
