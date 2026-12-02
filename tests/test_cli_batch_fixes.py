"""Unit tests for `bfs batch` CLI fixes surfaced by the training-recipe run.

- `_needs_cublas_warmup`: the Windows+Blackwell cuBLAS warmup must fire for the
  subcommands that run Cellpose PyTorch inference after CuPy is imported
  (train/batch/pipeline/segment), not just training — otherwise `bfs batch`
  segmentation dies with CUBLAS_STATUS_NOT_INITIALIZED.
- `_batch_scene_selection`: batch scene selection reads a `scene` param, but
  GUI-generated file lists carry `scene_index` — without deriving `scene` a
  one-scene file list extracts every scene in a multi-scene ND2.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.cli import (
    _batch_scene_selection,
    _launches_segmentation,
    _needs_cublas_warmup,
    _segmentation_memfix_flag,
    _segmentation_params_csv,
    _write_crops_to_source_filelist,
    _write_processed_filelist,
)


@pytest.mark.unit
class TestNeedsCublasWarmup:
    @pytest.mark.parametrize("sub", ["train", "train_sweep", "batch", "pipeline", "segment"])
    def test_true_for_torch_inference_subcommands(self, sub):
        assert _needs_cublas_warmup([sub, "params.csv", "data.csv"]) is True

    @pytest.mark.parametrize("argv", [["preprocess"], ["features"], ["track"], ["--help"], []])
    def test_false_for_other_commands(self, argv):
        assert _needs_cublas_warmup(argv) is False

    def test_detects_subcommand_anywhere_in_argv(self):
        assert _needs_cublas_warmup(["--gpu", "batch", "p.csv"]) is True


@pytest.mark.unit
class TestLaunchesSegmentation:
    """main() sets PyTorch's expandable segments for these, before the cuBLAS warmup initialises CUDA."""

    @pytest.mark.parametrize("sub", ["batch", "pipeline", "segment"])
    def test_true_for_segmenting_subcommands(self, sub):
        assert _launches_segmentation([sub, "params.csv"]) is True

    @pytest.mark.parametrize("argv", [["train"], ["preprocess"], ["track"], ["--help"], []])
    def test_false_for_other_commands(self, argv):
        assert _launches_segmentation(argv) is False

    @pytest.mark.parametrize(
        "memfix,expected", [("alloc", ["alloc_conf", "warmup", "dispatch"]), ("", ["warmup", "dispatch"])]
    )
    def test_main_sets_expandable_segments_before_the_cublas_warmup(self, monkeypatch, memfix, expected):
        """seg_memfix alloc (from BFS_SEG_MEMFIX: the CSV is not read yet); without it main() leaves the env alone."""
        import sys

        import bfs2.cli as cli
        import bfs2.cli_entry as cli_entry
        from bfs2.utils import torch_memory

        order: list[str] = []
        monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
        monkeypatch.setattr(sys, "argv", ["bfs", "segment", "params.csv"])
        monkeypatch.setattr(torch_memory, "ensure_expandable_segments", lambda: order.append("alloc_conf"))
        monkeypatch.setattr(cli, "_needs_cublas_warmup", lambda _argv: order.append("warmup") or False)
        monkeypatch.setattr(cli_entry, "main", lambda: order.append("dispatch"))
        monkeypatch.setattr(cli, "_install_signal_handlers", lambda: None)
        from bfs2.utils import console_guard

        monkeypatch.setattr(console_guard, "install_console_guards", lambda: {})
        cli.main()
        assert order == expected

    @pytest.mark.parametrize(
        "argv,expected",
        [
            (["batch", "p.csv", "d.csv"], "p.csv"),
            (["--verbose", "batch", "p.csv", "d.csv"], "p.csv"),
            (["batch", "--params_csv", "p.csv", "--dataset_csv", "d.csv"], "p.csv"),
            (["batch", "--dataset-csv=d.csv", "--params-csv=p.csv"], "p.csv"),
            (["batch", "--stages=segment"], None),
            (["batch"], None),
            (["segment", "p.csv"], None),
            (["segment", "in_dir", "--params_csv", "p.csv"], "p.csv"),
            (["segment", "--params-csv=p.csv"], "p.csv"),
            (["pipeline", "in.nd2", "--stages", "segment", "--params_csv", "p.csv"], "p.csv"),
            (["pipeline", "in.nd2"], None),
            (["train", "--params_csv", "p.csv"], None),
        ],
    )
    def test_segmentation_params_csv_finds_the_params_argument(self, argv, expected):
        assert _segmentation_params_csv(argv) == expected

    @pytest.mark.parametrize(
        "csv_token,expected", [("alloc", ["alloc_conf", "warmup", "dispatch"]), ("", ["warmup", "dispatch"])]
    )
    def test_main_reads_the_batch_csv_token_before_the_cublas_warmup(self, monkeypatch, tmp_path, csv_token, expected):
        """bfs batch: seg_memfix from the params CSV turns on expandable segments before CUDA is initialised."""
        import sys

        import bfs2.cli as cli
        import bfs2.cli_entry as cli_entry
        from bfs2.segmentation import memfix
        from bfs2.utils import console_guard, torch_memory

        params = tmp_path / "processing_parameters.csv"
        params.write_text(f"Parameter,Value,Stage,Description\nseg_memfix,{csv_token},segment,\n")
        order: list[str] = []
        monkeypatch.delenv("BFS_SEG_MEMFIX", raising=False)
        monkeypatch.setattr(memfix, "_config", memfix._config)  # restored after the test
        monkeypatch.setattr(sys, "argv", ["bfs", "batch", str(params), str(tmp_path / "data.csv")])
        monkeypatch.setattr(torch_memory, "ensure_expandable_segments", lambda: order.append("alloc_conf"))
        monkeypatch.setattr(cli, "_needs_cublas_warmup", lambda _argv: order.append("warmup") or False)
        monkeypatch.setattr(cli_entry, "main", lambda: order.append("dispatch"))
        monkeypatch.setattr(cli, "_install_signal_handlers", lambda: None)
        monkeypatch.setattr(console_guard, "install_console_guards", lambda: {})
        cli.main()
        assert order == expected

    @pytest.mark.parametrize(
        "command",
        [
            ["segment", "--params_csv", "{csv}"],
            ["segment", "--params-csv={csv}"],
            ["pipeline", "--params_csv", "{csv}", "--stages", "segment"],
            ["segment", "--params_csv", "~/processing_parameters.csv"],
        ],
        ids=["segment", "segment-dash", "pipeline", "segment-home"],
    )
    def test_main_reads_the_segment_and_pipeline_csv_token_before_the_cublas_warmup(
        self, monkeypatch, tmp_path, command
    ):
        """bfs segment / pipeline: the params CSV's seg_memfix alloc applies before CUDA, as for bfs batch.

        Dispatched through the real console (Fire), so the argv shape parsed here is one the command accepts.
        """
        import sys

        import bfs2.cli as cli
        from bfs2.cli_parity import CSVParityBFS2CLI
        from bfs2.segmentation import memfix
        from bfs2.utils import console_guard, torch_memory

        params = tmp_path / "processing_parameters.csv"
        params.write_text("Parameter,Value,Stage,Description\nseg_memfix,alloc,segment,\n")
        order: list[str] = []

        def _dispatched(_self, **kwargs):
            order.append(f"dispatch:{Path(kwargs['params_csv']).name}")
            return 0

        monkeypatch.delenv("BFS_SEG_MEMFIX", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setattr(memfix, "_config", memfix._config)  # restored after the test
        monkeypatch.setattr(sys, "argv", ["bfs", *(arg.format(csv=params) for arg in command)])
        monkeypatch.setattr(torch_memory, "ensure_expandable_segments", lambda: order.append("alloc_conf"))
        monkeypatch.setattr(cli, "_needs_cublas_warmup", lambda _argv: order.append("warmup") or False)
        monkeypatch.setattr(CSVParityBFS2CLI, "_run_from_params_csv", _dispatched)
        monkeypatch.setattr(cli, "_install_signal_handlers", lambda: None)
        monkeypatch.setattr(console_guard, "install_console_guards", lambda: {})
        cli.main()
        assert order == ["alloc_conf", "warmup", "dispatch:processing_parameters.csv"]

    @pytest.mark.parametrize(
        "argv,expected",
        [
            (["segment", "in_dir", "--channel", "0", "--seg_memfix", "alloc"], "alloc"),
            (["segment", "in_dir", "--seg-memfix=alloc,band"], "alloc,band"),
            (["pipeline", "in.nd2", "--seg_memfix=alloc"], "alloc"),
            (["segment", "in_dir"], None),
            (["train", "--seg_memfix", "alloc"], None),
        ],
    )
    def test_segmentation_memfix_flag_finds_the_direct_mode_flag(self, argv, expected):
        assert _segmentation_memfix_flag(argv) == expected

    @pytest.mark.parametrize(
        "command,csv_token,expected",
        [
            (
                ["segment", "in_dir", "--channel", "0", "--seg_memfix", "alloc"],
                None,
                ["alloc_conf", "warmup", "dispatch"],
            ),
            (["pipeline", "in.nd2", "--seg-memfix=alloc"], None, ["alloc_conf", "warmup", "dispatch"]),
            (["segment", "in_dir", "--channel", "0"], None, ["warmup", "dispatch"]),
            # with a params CSV the run uses the CSV's row and ignores the flag, so main() does too
            (["segment", "--params_csv", "{csv}", "--seg_memfix", "alloc"], "", ["warmup", "dispatch"]),
        ],
        ids=["segment", "pipeline-dash", "no-flag", "csv-wins"],
    )
    def test_main_reads_the_direct_mode_memfix_flag_before_the_cublas_warmup(
        self, monkeypatch, tmp_path, command, csv_token, expected
    ):
        """bfs segment / pipeline with --seg_memfix alloc and no params CSV: expandable segments go in before CUDA."""
        import sys

        import bfs2.cli as cli
        import bfs2.cli_entry as cli_entry
        from bfs2.segmentation import memfix
        from bfs2.utils import console_guard, torch_memory

        params = tmp_path / "processing_parameters.csv"
        if csv_token is not None:
            params.write_text(f"Parameter,Value,Stage,Description\nseg_memfix,{csv_token},segment,\n")
        order: list[str] = []
        monkeypatch.delenv("BFS_SEG_MEMFIX", raising=False)
        monkeypatch.setattr(memfix, "_config", memfix._config)  # restored after the test
        monkeypatch.setattr(sys, "argv", ["bfs", *(arg.format(csv=params) for arg in command)])
        monkeypatch.setattr(torch_memory, "ensure_expandable_segments", lambda: order.append("alloc_conf"))
        monkeypatch.setattr(cli, "_needs_cublas_warmup", lambda _argv: order.append("warmup") or False)
        monkeypatch.setattr(cli_entry, "main", lambda: order.append("dispatch"))
        monkeypatch.setattr(cli, "_install_signal_handlers", lambda: None)
        monkeypatch.setattr(console_guard, "install_console_guards", lambda: {})
        cli.main()
        assert order == expected


@pytest.mark.unit
class TestBatchSceneSelection:
    def test_explicit_scene_column_used(self):
        row = pd.Series({"path": "a.nd2", "scene": "2"})
        assert _batch_scene_selection(row) == "2"

    def test_scene_index_int(self):
        row = pd.Series({"path": "a.nd2", "scene_index": 3})
        assert _batch_scene_selection(row) == "3"

    def test_scene_index_integer_valued_float_formats_without_decimal(self):
        # pandas reads a 0 in a mixed column as 0.0; must become "0", not "0.0".
        row = pd.Series({"path": "a.nd2", "scene_index": 0.0})
        assert _batch_scene_selection(row) == "0"

    def test_explicit_scene_wins_over_scene_index(self):
        row = pd.Series({"path": "a.nd2", "scene": "5", "scene_index": 0})
        assert _batch_scene_selection(row) == "5"

    def test_none_when_neither_present(self):
        row = pd.Series({"path": "a.nd2", "channels": "0,1"})
        assert _batch_scene_selection(row) is None

    def test_none_when_scene_index_is_nan(self):
        row = pd.Series({"path": "a.nd2", "scene_index": float("nan")})
        assert _batch_scene_selection(row) is None


@pytest.mark.unit
def test_write_processed_filelist_merges_detected_crops(tmp_path):
    """The processed file list lands at the project root with detected crop dims merged in."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,3,40,10,500,20,600\n"
    )
    dataset_path = tmp_path / "plate.csv"
    df = pd.DataFrame({"path": ["/data/img.nd2"], "scene_index": [0]})

    out = _write_processed_filelist(tmp_path, dataset_path, df, "path")

    assert out == tmp_path / "plate.processed.csv"
    written = pd.read_csv(out)
    assert int(written.loc[0, "crop_z_min"]) == 3
    assert int(written.loc[0, "crop_x_max"]) == 600
    assert written.loc[0, "path"] == "/data/img.nd2"


@pytest.mark.unit
def test_write_processed_filelist_fills_preexisting_float_crop_columns(tmp_path):
    """Real file lists ship crop_* as all-NaN float64; filling them must not raise on the
    string detected values (the bug the first cut missed)."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,3,40,10,500,20,600\n"
    )
    dataset_path = tmp_path / "plate.csv"
    # crop_* present but empty -> read as float64 NaN, exactly like the generated file list
    df = pd.DataFrame(
        {
            "path": ["/data/img.nd2"],
            "scene_index": [0],
            "crop_z_min": [float("nan")],
            "crop_z_max": [float("nan")],
            "crop_y_min": [float("nan")],
            "crop_y_max": [float("nan")],
            "crop_x_min": [float("nan")],
            "crop_x_max": [float("nan")],
        }
    )
    out = _write_processed_filelist(tmp_path, dataset_path, df, "path")
    written = pd.read_csv(out)
    assert int(written.loc[0, "crop_z_min"]) == 3
    assert int(written.loc[0, "crop_x_max"]) == 600


@pytest.mark.unit
def test_write_processed_filelist_no_crops_still_writes(tmp_path):
    """With no detected_crops.csv the file list is still written (the processing record)."""
    dataset_path = tmp_path / "plate.csv"
    df = pd.DataFrame({"scene_path": ["/data/a.nd2", "/data/b.nd2"]})
    out = _write_processed_filelist(tmp_path, dataset_path, df, "scene_path")
    assert out == tmp_path / "plate.processed.csv"
    assert len(pd.read_csv(out)) == 2


@pytest.mark.unit
def test_write_processed_filelist_keeps_explicit_row_crop(tmp_path):
    """An explicit per-row crop in the input list is not overwritten by the detected box."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,3,40,10,500,20,600\n"
    )
    dataset_path = tmp_path / "plate.csv"
    df = pd.DataFrame({"path": ["/data/img.nd2"], "scene_index": [0], "crop_z_min": [7]})
    out = _write_processed_filelist(tmp_path, dataset_path, df, "path")
    written = pd.read_csv(out)
    assert int(written.loc[0, "crop_z_min"]) == 7  # explicit wins
    assert int(written.loc[0, "crop_z_max"]) == 40  # blank filled from detected


def _make_source_project(tmp_path, detected_body: str, filelist_rows: str) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "detected_crops.csv").write_text(detected_body)
    (tmp_path / "paths_csv").mkdir()
    (tmp_path / "paths_csv" / "file_list.csv").write_text(filelist_rows)


@pytest.mark.unit
def test_write_crops_to_source_filelist_fills_blank_cells(tmp_path):
    """The applied crop box is frozen into the SOURCE paths_csv/file_list.csv so a GUI rerun
    reuses it; only blank crop_* cells are filled and every other field is preserved verbatim."""
    _make_source_project(
        tmp_path,
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,0,305,10,900,20,880\n",
        "path,scene_index,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n/data/img.nd2,0,,,,,,\n",
    )
    out = _write_crops_to_source_filelist(tmp_path / "preprocessed", "path")
    assert out == tmp_path / "paths_csv" / "file_list.csv"
    written = pd.read_csv(out)
    assert int(written.loc[0, "crop_z_max"]) == 305
    assert int(written.loc[0, "crop_x_max"]) == 880
    assert written.loc[0, "path"] == "/data/img.nd2"
    assert "\r" not in out.read_text()  # LF preserved


@pytest.mark.unit
def test_write_crops_to_source_filelist_keeps_explicit_crop(tmp_path):
    """An explicit crop already in the source file list is NOT overwritten (saved coords win)."""
    _make_source_project(
        tmp_path,
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\nimg,0,305,10,900,20,880\n",
        "path,scene_index,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n/data/img.nd2,0,0,270,,,,\n",
    )
    _write_crops_to_source_filelist(tmp_path / "preprocessed", "path")
    written = pd.read_csv(tmp_path / "paths_csv" / "file_list.csv")
    assert int(written.loc[0, "crop_z_max"]) == 270  # explicit preserved, not 305
    assert int(written.loc[0, "crop_y_max"]) == 900  # blank still filled


@pytest.mark.unit
def test_write_crops_to_source_filelist_last_detected_row_wins(tmp_path):
    """detected_crops.csv appends a fresh row per run; the SOURCE gets the LAST (latest) box."""
    _make_source_project(
        tmp_path,
        "file_stem,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n"
        "img,0,201,10,900,20,880\n"  # stale first run
        "img,0,305,10,900,20,880\n",  # latest run
        "path,scene_index,crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max\n/data/img.nd2,0,,,,,,\n",
    )
    _write_crops_to_source_filelist(tmp_path / "preprocessed", "path")
    written = pd.read_csv(tmp_path / "paths_csv" / "file_list.csv")
    assert int(written.loc[0, "crop_z_max"]) == 305  # latest, not the stale 201


@pytest.mark.unit
class TestPerRowConstChColumns:
    """Per-position optimize-contrast writes const_ch{ch}_* per filelist row; `bfs batch` must forward
    them so each position denoises with its own recast (else denoise falls back to the cleared plate
    config -> blown-out output). Regression for the per-position parallel-denoiser bug."""

    def test_selects_all_const_ch_recast_columns(self):
        from bfs2.cli import _per_row_const_ch_columns

        cols = [
            "path",
            "scene_index",
            "channels",
            "crop_z_min",
            "const_ch0_out_min",
            "const_ch0_out_max",
            "const_ch0_raw_max",
            "const_ch1_out_min",
            "const_ch1_out_max",
            "const_ch1_raw_max",
            "const_ch3_out_min",
            "const_ch3_out_max",
            "const_ch3_raw_max",
        ]
        got = _per_row_const_ch_columns(cols)
        assert got == [c for c in cols if c.startswith("const_ch")]  # all 9, order preserved

    def test_excludes_non_recast_and_unrelated_columns(self):
        from bfs2.cli import _per_row_const_ch_columns

        cols = ["path", "channels", "const_ch0_foo", "const_chX_out_min", "denoise_method", "const_ch0_out_min"]
        assert _per_row_const_ch_columns(cols) == ["const_ch0_out_min"]

    def test_empty_when_plate_mode_filelist(self):
        from bfs2.cli import _per_row_const_ch_columns

        assert _per_row_const_ch_columns(["path", "scene_index", "channels"]) == []

    def test_per_row_value_overrides_cleared_plate_default(self):
        """The forwarded per-row value must override the plate config's (cleared/default) const_ch."""
        import pandas as pd

        from bfs2.cli import _per_row_const_ch_columns

        df = pd.DataFrame(
            {
                "path": ["a.nd2"],
                "const_ch1_raw_max": [632.0],
                "const_ch1_out_max": [1.11144],
                "const_ch1_out_min": [0.0983],
            }
        )
        # cleared/default plate config
        params = {"const_ch1_raw_max": "2000", "const_ch1_out_max": "1.0", "const_ch1_out_min": "0.0"}
        file_params = params.copy()
        for col in _per_row_const_ch_columns(df.columns):
            v = df.iloc[0][col]
            file_params[col] = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        assert file_params["const_ch1_raw_max"] == "632"  # int-valued float -> "632", not "2000"
        assert file_params["const_ch1_out_max"] == "1.11144"
        assert file_params["const_ch1_out_min"] == "0.0983"  # per-row overrides the cleared "0.0"

    def test_batch_actually_forwards_const_ch_columns(self):
        """Integration guard: BFS2CLI.batch must forward the per-row const_ch columns. The unit tests
        above exercise the helper + the copy semantics in isolation, so this asserts the real call site
        still exists — it FAILS if the `per_row_columns += _per_row_const_ch_columns(...)` line is
        dropped (the exact regression this fix repairs)."""
        import inspect

        from bfs2.cli import BFS2CLI

        src = inspect.getsource(BFS2CLI.batch)
        assert "_per_row_const_ch_columns(" in src, "batch() must forward per-row const_ch recast columns"
