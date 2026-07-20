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

import pandas as pd
import pytest

from bfs2.cli import _batch_scene_selection, _needs_cublas_warmup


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
