"""Unit tests for label-free model-selection helpers (no torch/GPU)."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.training.labelfree_sweep import (
    SELECTION_COLUMNS,
    assign_devices,
    default_candidates,
    summarize_selection,
    write_selection_report,
)


def _record(model, *, pearson, ssim=None, mse=None, from_scratch=False, base_ckpt=""):
    """Build one synthetic candidate result row."""
    return {
        "model": model,
        "base_ckpt": base_ckpt,
        "from_scratch": from_scratch,
        "n_train_volumes": 8,
        "n_test_volumes": 2,
        "psnr": 20.0,
        "pearson": pearson,
        "ssim": ssim,
        "mse": mse,
        "nrmse": None,
        "mae": None,
    }


@pytest.mark.unit
def test_assign_devices_round_robin():
    """Test that candidates are assigned round-robin across devices."""
    assert assign_devices(5, [0, 1, 2]) == [0, 1, 2, 0, 1]


@pytest.mark.unit
def test_assign_devices_no_devices():
    """Test that an empty device list falls back to device 0."""
    assert assign_devices(3, []) == [0, 0, 0]


@pytest.mark.unit
def test_default_candidates_includes_provided_and_scratch(tmp_path):
    """Test that default_candidates emits a row per provided ckpt plus scratch."""
    nuclei = tmp_path / "anm.ckpt"
    cell = tmp_path / "acm_v2.ckpt"
    cands = default_candidates(nuclei_ckpt=nuclei, cell_ckpt=cell, include_scratch=True)
    names = [c["name"] for c in cands]
    assert names == ["acm_v2", "anm", "scratch"]
    assert cands[-1]["from_scratch"] is True and cands[-1]["base_ckpt"] is None


@pytest.mark.unit
def test_default_candidates_skips_missing_and_scratch():
    """Test that None checkpoints and include_scratch=False are dropped."""
    cands = default_candidates(nuclei_ckpt=None, cell_ckpt=None, include_scratch=False)
    assert cands == []


@pytest.mark.unit
def test_summarize_selection_ranks_by_pearson():
    """Test that the best candidate is the one with highest Pearson."""
    df = summarize_selection(
        [
            _record("anm", pearson=0.70, ssim=0.5, mse=0.20),
            _record("acm_v2", pearson=0.90, ssim=0.6, mse=0.10),
            _record("scratch", pearson=0.50, ssim=0.4, mse=0.30, from_scratch=True),
        ]
    )
    assert list(df["model"]) == ["acm_v2", "anm", "scratch"]
    assert list(df["rank"]) == [1, 2, 3]
    assert list(df["best"]) == [True, False, False]


@pytest.mark.unit
def test_summarize_selection_tiebreak_ssim_then_mse():
    """Test that equal Pearson tie-breaks on higher SSIM, then lower MSE."""
    df = summarize_selection(
        [
            _record("a", pearson=0.80, ssim=0.50, mse=0.10),
            _record("b", pearson=0.80, ssim=0.70, mse=0.20),  # wins on ssim
            _record("c", pearson=0.80, ssim=0.50, mse=0.05),  # beats a on mse
        ]
    )
    assert list(df["model"]) == ["b", "c", "a"]
    assert bool(df.iloc[0]["best"]) is True


@pytest.mark.unit
def test_summarize_selection_empty_has_columns():
    """Test that no records yield an empty frame with all expected columns."""
    df = summarize_selection([])
    assert df.empty
    for col in [*SELECTION_COLUMNS, "rank", "best"]:
        assert col in df.columns


@pytest.mark.unit
def test_summarize_selection_unknown_criterion_falls_back_to_pearson():
    """Test that an unknown criterion column falls back to ranking by Pearson."""
    df = summarize_selection(
        [
            _record("low", pearson=0.10, ssim=0.9, mse=0.5),
            _record("high", pearson=0.90, ssim=0.1, mse=0.5),
        ],
        criterion="does_not_exist",
    )
    assert df.iloc[0]["model"] == "high"


@pytest.mark.unit
def test_write_selection_report_csv_columns_and_lf_endings(tmp_path):
    """Test that the report CSV has the expected columns and LF line endings."""
    df = summarize_selection(
        [
            _record("acm_v2", pearson=0.90, ssim=0.6, mse=0.10),
            _record("scratch", pearson=0.50, ssim=0.4, mse=0.30, from_scratch=True),
        ]
    )
    csv_path, _plot_path = write_selection_report(df, tmp_path)
    assert csv_path.exists()

    raw = csv_path.read_bytes()
    assert b"\r\n" not in raw  # LF-only per repo policy

    loaded = pd.read_csv(csv_path)
    for col in [*SELECTION_COLUMNS, "rank", "best"]:
        assert col in loaded.columns
    assert loaded.iloc[0]["model"] == "acm_v2"
    assert bool(loaded.iloc[0]["best"]) is True
