"""Unit tests for the new ``bfs run`` console command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from bfs2.cli_entry import BFS2Console


def _make_params_csv(tmp_path: Path, **overrides) -> Path:
    rows = [
        {"Parameter": "input_mode", "Value": "Single Path", "Stage": "input", "Description": ""},
        {"Parameter": "raw", "Value": "", "Stage": "input", "Description": ""},
        {"Parameter": "crop_enabled", "Value": "false", "Stage": "preprocess", "Description": ""},
    ]
    for key, value in overrides.items():
        rows.append({"Parameter": key, "Value": value, "Stage": "preprocess", "Description": ""})
    path = tmp_path / "params.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _stub_filelist_result(csv_path: Path, n_total: int, n_selected: int) -> MagicMock:
    df = pd.DataFrame([{"path": "/x.czi", "scene_index": i, "selected": i < n_selected} for i in range(n_total)])
    df.to_csv(csv_path, index=False)
    res = MagicMock()
    res.csv_path = csv_path
    res.dataframe = df
    res.n_input_files = 1
    res.n_total_scenes = n_total
    res.n_selected_scenes = n_selected
    res.n_crop_computed = 0
    res.n_crop_failed = 0
    res.crop_errors = []
    return res


@pytest.mark.unit
class TestRunCommandModeDispatch:
    def test_neither_mode_returns_error(self, tmp_path: Path, capsys):
        params = _make_params_csv(tmp_path)
        rc = BFS2Console().run(params_csv=str(params))
        assert rc == 1
        assert "Provide exactly one" in capsys.readouterr().out

    def test_both_modes_returns_error(self, tmp_path: Path, capsys):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = tmp_path / "skel.csv"
        skel.write_text(f"path\n{a}\n")
        rc = BFS2Console().run(
            path=str(a),
            paths_csv=str(skel),
            params_csv=str(params),
        )
        assert rc == 1
        assert "Provide exactly one" in capsys.readouterr().out

    def test_path_dispatches_to_single_path_generator(self, tmp_path: Path):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=3, n_selected=2)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result) as gen,
            patch("bfs2.cli_entry.generate_filelist_from_paths_csv") as gen_csv,
            patch.object(BFS2Console, "batch", return_value=0) as batch_mock,
        ):
            rc = BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
            )
        assert rc == 0
        gen.assert_called_once()
        gen_csv.assert_not_called()
        batch_mock.assert_called_once()

    def test_paths_csv_dispatches_to_paths_csv_generator(self, tmp_path: Path):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        skel = tmp_path / "skel.csv"
        skel.write_text(f"path\n{a}\n")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=2, n_selected=2)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path") as gen_single,
            patch("bfs2.cli_entry.generate_filelist_from_paths_csv", return_value=result) as gen_csv,
            patch.object(BFS2Console, "batch", return_value=0) as batch_mock,
        ):
            rc = BFS2Console().run(
                paths_csv=str(skel),
                params_csv=str(params),
                output_dir=str(out),
            )
        assert rc == 0
        gen_single.assert_not_called()
        gen_csv.assert_called_once()
        batch_mock.assert_called_once()


@pytest.mark.unit
class TestRunCommandValidation:
    def test_missing_params_csv_returns_error(self, tmp_path: Path, capsys):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        rc = BFS2Console().run(path=str(a))
        assert rc == 1
        assert "--params-csv is required" in capsys.readouterr().out

    def test_nonexistent_params_csv_returns_error(self, tmp_path: Path, capsys):
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        rc = BFS2Console().run(path=str(a), params_csv=str(tmp_path / "nope.csv"))
        assert rc == 1
        assert "Parameters file not found" in capsys.readouterr().out

    def test_missing_input_path(self, tmp_path: Path, capsys):
        params = _make_params_csv(tmp_path)
        rc = BFS2Console().run(
            path=str(tmp_path / "missing.czi"),
            params_csv=str(params),
        )
        assert rc == 1
        assert "Input file not found" in capsys.readouterr().out

    def test_missing_skeleton_csv(self, tmp_path: Path, capsys):
        params = _make_params_csv(tmp_path)
        rc = BFS2Console().run(
            paths_csv=str(tmp_path / "missing.csv"),
            params_csv=str(params),
        )
        assert rc == 1
        assert "Skeleton CSV not found" in capsys.readouterr().out

    def test_invalid_selected_returns_error(self, tmp_path: Path, capsys):
        from bfs2.io.scene_resolver import SceneSelectionError

        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")

        with patch(
            "bfs2.cli_entry.generate_filelist_from_single_path",
            side_effect=SceneSelectionError("Unknown scene name(s): ['ZZZ']"),
        ):
            rc = BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                selected="ZZZ",
            )
        assert rc == 1
        assert "ZZZ" in capsys.readouterr().out


@pytest.mark.unit
class TestRunCommandDryRunAndFilter:
    def test_dry_run_does_not_invoke_batch(self, tmp_path: Path):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=3, n_selected=2)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result),
            patch.object(BFS2Console, "batch") as batch_mock,
        ):
            rc = BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
                dry_run=True,
            )
        assert rc == 0
        batch_mock.assert_not_called()

    def test_filtered_csv_passed_to_batch(self, tmp_path: Path):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=3, n_selected=2)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result),
            patch.object(BFS2Console, "batch", return_value=0) as batch_mock,
        ):
            BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
            )

        kwargs = batch_mock.call_args.kwargs
        passed_csv = Path(kwargs["dataset_csv"])
        assert passed_csv.name.endswith("__filtered.csv")
        df = pd.read_csv(passed_csv)
        assert len(df) == 2  # only the 2 selected rows
        assert bool(df["selected"].all())

    def test_zero_selected_returns_error(self, tmp_path: Path, capsys):
        params = _make_params_csv(tmp_path)
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=3, n_selected=0)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result),
            patch.object(BFS2Console, "batch") as batch_mock,
        ):
            rc = BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
            )
        assert rc == 1
        assert "No scenes selected" in capsys.readouterr().out
        batch_mock.assert_not_called()


@pytest.mark.unit
class TestRunCommandCropParamResolution:
    def test_crop_flag_overrides_params_csv_false(self, tmp_path: Path):
        params = _make_params_csv(tmp_path, crop_enabled="false")
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=1, n_selected=1)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result) as gen,
            patch.object(BFS2Console, "batch", return_value=0),
        ):
            BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
                crop=True,
            )
        crop_params = gen.call_args.kwargs["crop_params"]
        assert crop_params.crop_enabled is True

    def test_no_crop_flag_overrides_params_csv_true(self, tmp_path: Path):
        params = _make_params_csv(tmp_path, crop_enabled="true")
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=1, n_selected=1)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result) as gen,
            patch.object(BFS2Console, "batch", return_value=0),
        ):
            BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
                crop=False,
            )
        crop_params = gen.call_args.kwargs["crop_params"]
        assert crop_params.crop_enabled is False

    def test_crop_unset_honors_params_csv(self, tmp_path: Path):
        params = _make_params_csv(tmp_path, crop_enabled="true", crop_percentage="33")
        a = tmp_path / "a.czi"
        a.write_bytes(b"")
        out = tmp_path / "out"
        out_csv = out / "paths_csv" / "file_list.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        result = _stub_filelist_result(out_csv, n_total=1, n_selected=1)

        with (
            patch("bfs2.cli_entry.generate_filelist_from_single_path", return_value=result) as gen,
            patch.object(BFS2Console, "batch", return_value=0),
        ):
            BFS2Console().run(
                path=str(a),
                params_csv=str(params),
                output_dir=str(out),
            )
        crop_params = gen.call_args.kwargs["crop_params"]
        assert crop_params.crop_enabled is True
        assert crop_params.crop_percentage == 33
