"""Unit tests for label-free model-selection helpers (no torch/GPU)."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.training.labelfree_sweep import (
    LOSS_CANDIDATE_SPECS,
    SELECTION_COLUMNS,
    assign_devices,
    cross_loss_candidates,
    default_candidates,
    parse_loss_candidates,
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


# ---------------------------------------------------------------------------
# Per-candidate loss sweep
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_loss_candidates_empty_returns_empty():
    """Test that an empty/whitespace spec yields no loss-specs (single shared loss)."""
    assert parse_loss_candidates("") == []
    assert parse_loss_candidates("  ;  ,  ") == []


@pytest.mark.unit
def test_parse_loss_candidates_l1_exact_dict():
    """Test that the 'l1' token maps to exactly {loss: l1, dice_weight: 0.0} plus tag."""
    specs = parse_loss_candidates("l1")
    assert specs == [{"tag": "l1", "loss": "l1", "dice_weight": 0.0}]


@pytest.mark.unit
def test_parse_loss_candidates_l1grad_boundary_exact_dict():
    """Test that 'l1grad_boundary' maps to exactly the boundary loss with no tversky."""
    specs = parse_loss_candidates("l1grad_boundary")
    assert specs == [{"tag": "l1grad_boundary", "loss": "l1grad_boundary", "dice_weight": 0.0}]


@pytest.mark.unit
def test_parse_loss_candidates_tversky_exact_dict():
    """Test that the tversky token maps to the exact boundary+tversky override dict."""
    specs = parse_loss_candidates("l1grad_boundary+tversky")
    assert specs == [
        {
            "tag": "l1grad_boundary_tversky",
            "loss": "l1grad_boundary",
            "dice_weight": 0.5,
            "tversky_alpha": 0.3,
            "tversky_beta": 0.7,
            "tversky_gate": "intensity",
        }
    ]


@pytest.mark.unit
def test_parse_loss_candidates_all_three_comma_and_semicolon():
    """Test that comma/semicolon lists parse all three variants in order."""
    specs = parse_loss_candidates("l1, l1grad_boundary ; l1grad_boundary+tversky")
    assert [s["tag"] for s in specs] == ["l1", "l1grad_boundary", "l1grad_boundary_tversky"]
    assert len(specs) == 3


@pytest.mark.unit
def test_parse_loss_candidates_unknown_token_raises():
    """Test that an unknown token raises ValueError instead of silently falling back."""
    with pytest.raises(ValueError, match="Unknown loss candidate 'mse'"):
        parse_loss_candidates("l1,mse")


@pytest.mark.unit
def test_parse_loss_candidates_excludes_unstable_variants():
    """Test that the offered tokens are exactly the three stable variants."""
    assert set(LOSS_CANDIDATE_SPECS) == {"l1", "l1grad_boundary", "l1grad_boundary+tversky"}
    for bad in ("mse", "l1_msssim"):
        with pytest.raises(ValueError):
            parse_loss_candidates(bad)


@pytest.mark.unit
def test_cross_loss_candidates_empty_specs_passthrough():
    """Test that no loss-specs leaves candidates unchanged (single shared loss)."""
    base = [{"name": "epoch_590", "base_ckpt": "e.ckpt", "from_scratch": False}]
    crossed = cross_loss_candidates(base, [])
    assert crossed == base
    assert crossed is not base  # returns copies


@pytest.mark.unit
def test_cross_loss_candidates_produces_n_ckpt_times_n_losses_unique_names():
    """Test that crossing yields N_ckpt * N_losses candidates with unique tagged names."""
    base = [
        {"name": "epoch_590", "base_ckpt": "e.ckpt", "from_scratch": False},
        {"name": "scratch", "base_ckpt": None, "from_scratch": True},
    ]
    loss_specs = parse_loss_candidates("l1,l1grad_boundary,l1grad_boundary+tversky")
    crossed = cross_loss_candidates(base, loss_specs)

    assert len(crossed) == len(base) * len(loss_specs)  # 2 * 3 == 6
    names = [c["name"] for c in crossed]
    assert len(set(names)) == len(names)  # all unique
    assert "epoch_590__l1grad_boundary" in names
    assert "scratch__l1grad_boundary_tversky" in names


@pytest.mark.unit
def test_cross_loss_candidates_carries_loss_spec_overrides():
    """Test that each crossed candidate carries its loss_spec overrides + loss_tag."""
    base = [{"name": "scratch", "base_ckpt": None, "from_scratch": True}]
    loss_specs = parse_loss_candidates("l1grad_boundary+tversky")
    crossed = cross_loss_candidates(base, loss_specs)

    cand = crossed[0]
    assert cand["loss_tag"] == "l1grad_boundary_tversky"
    assert cand["from_scratch"] is True  # base fields preserved
    assert "tag" not in cand["loss_spec"]  # tag stripped from the override dict
    assert cand["loss_spec"] == {
        "loss": "l1grad_boundary",
        "dice_weight": 0.5,
        "tversky_alpha": 0.3,
        "tversky_beta": 0.7,
        "tversky_gate": "intensity",
    }


@pytest.mark.unit
def test_loss_spec_keys_are_valid_request_fields():
    """Test that every loss-spec override key is a real LabelFreeTrainingRequest field.

    The sweep applies the loss-spec via ``dataclasses.replace(request, **loss_spec)``, which
    raises on an unknown field — so a typo would only surface on GPU. Guard it here.
    """
    from dataclasses import fields

    from bfs2.types.requests import LabelFreeTrainingRequest

    valid = {f.name for f in fields(LabelFreeTrainingRequest)}
    for spec in LOSS_CANDIDATE_SPECS.values():
        assert set(spec).issubset(valid), f"unknown request field(s): {set(spec) - valid}"


@pytest.mark.unit
def test_summarize_selection_includes_loss_column():
    """Test that the selection frame carries a `loss` column from the records."""
    df = summarize_selection(
        [
            {**_record("epoch_590__l1", pearson=0.9), "loss": "l1"},
            {**_record("epoch_590__l1grad_boundary", pearson=0.8), "loss": "l1grad_boundary"},
        ]
    )
    assert "loss" in df.columns
    assert set(df["loss"]) == {"l1", "l1grad_boundary"}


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
