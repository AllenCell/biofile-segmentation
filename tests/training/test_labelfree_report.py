"""Unit tests for the label-free training run report (WI-3)."""

from __future__ import annotations

import json

import pytest

from bfs2.training.labelfree_report import (
    LFRunReport,
    StackStat,
    render_run_report_md,
    write_run_report,
)


def _make_report() -> LFRunReport:
    return LFRunReport(
        n_stacks=2,
        stacks=[
            StackStat(stem="S0_T0001", n_z_slices=32, n_tiles=10, n_oversample_tiles=3, n_trained_tiles=8),
            StackStat(stem="S1_T0002", n_z_slices=40, n_tiles=12, n_oversample_tiles=0),
        ],
        roi=(16, 128, 128),
        tile_overlap=0.25,
        crops_per_epoch=22,
        oversample_fraction_target=0.3,
        oversample_fraction_achieved=0.28,
        n_epochs_run=5,
        early_stopped=True,
        plateau_epoch=3,
        crops_seen_total=110,
        crops_seen_at_plateau=66,
        stacks_seen_per_epoch=2,
        train_losses=[0.9, 0.7, 0.55, 0.54, 0.53],
        test_losses=[1.0, 0.8, 0.6, 0.61, 0.62],
        total_runtime_s=123.4,
        per_epoch_s=[30.0, 20.0, 25.0, 24.0, 24.4],
    )


@pytest.mark.unit
def test_stackstat_builder_holds_fields():
    """Test that StackStat stores its tiling counts."""
    s = StackStat(stem="abc", n_z_slices=20, n_tiles=5, n_oversample_tiles=2)
    assert (s.stem, s.n_z_slices, s.n_tiles, s.n_oversample_tiles) == ("abc", 20, 5, 2)


@pytest.mark.unit
def test_lfrunreport_builder_defaults_losses_empty():
    """Test that LFRunReport loss lists default to empty."""
    r = LFRunReport(
        n_stacks=0,
        stacks=[],
        roi=(8, 8, 8),
        tile_overlap=0.0,
        crops_per_epoch=0,
        oversample_fraction_target=0.0,
        oversample_fraction_achieved=0.0,
        n_epochs_run=0,
        early_stopped=False,
        plateau_epoch=None,
        crops_seen_total=0,
        crops_seen_at_plateau=0,
        stacks_seen_per_epoch=0,
    )
    assert r.train_losses == [] and r.test_losses == []


@pytest.mark.unit
def test_render_run_report_md_contains_stack_lines():
    """Test that the markdown reports stack count and per-stack z-slices/tiles."""
    md = render_run_report_md(_make_report())
    assert "Stacks used: 2" in md
    # Per-stack z-slices and tiles (crops) row present.
    assert "| S0_T0001 | 32 | 10 | 8 | 3 |" in md  # z | tiles | trained/epoch | oversample
    assert "| S1_T0002 | 40 | 12 | 12 | 0 |" in md  # n_trained_tiles None -> falls back to raw tiles
    assert "Total crops per epoch: 22" in md


@pytest.mark.unit
def test_render_run_report_md_preserves_real_zero_trained_tiles():
    """A legitimate n_trained_tiles=0 (a <1-batch stack dropped under drop_partial) is shown as 0,
    not masked by the raw tile count via a falsy `or` fallback."""
    r = _make_report()
    r.stacks = [StackStat(stem="S0_T0001", n_z_slices=8, n_tiles=3, n_oversample_tiles=0, n_trained_tiles=0)]
    md = render_run_report_md(r)
    assert "| S0_T0001 | 8 | 3 | 0 | 0 |" in md  # trained/epoch preserved as 0, not 3


@pytest.mark.unit
def test_render_run_report_md_contains_oversample_lines():
    """Test that the markdown reports oversample target vs achieved fractions."""
    md = render_run_report_md(_make_report())
    assert "Target non-interphase fraction: 0.300" in md
    assert "Achieved non-interphase fraction: 0.280" in md


@pytest.mark.unit
def test_render_run_report_md_contains_plateau_and_earlystop():
    """Test that the markdown reports plateau epoch, crops seen at plateau, early-stop, final epoch."""
    md = render_run_report_md(_make_report())
    assert "Plateau epoch (best test loss): 3" in md
    assert "Crops seen at plateau: 66" in md
    assert "Stacks seen at plateau: 6" in md  # stacks_seen_per_epoch(2) * plateau_epoch(3)
    assert "Early stopped: yes" in md
    assert "Final epoch: 5" in md


@pytest.mark.unit
def test_render_run_report_md_plateau_none_reads_na():
    """Test that a None plateau_epoch renders as n/a, not a crash."""
    report = _make_report()
    report.plateau_epoch = None
    md = render_run_report_md(report)
    assert "Plateau epoch (best test loss): n/a" in md


@pytest.mark.unit
def test_render_run_report_md_loss_table_rows():
    """Test that the loss table has a row per epoch with train and test losses."""
    md = render_run_report_md(_make_report())
    assert "| epoch | train loss | test loss |" in md
    assert "| 1 | 0.9000 | 1.0000 |" in md
    assert "| 5 | 0.5300 | 0.6200 |" in md


@pytest.mark.unit
def test_render_run_report_md_omits_cnr_gate_when_off():
    """With no CNR-gate rejections the report omits the gate section (backward compatible)."""
    md = render_run_report_md(_make_report())
    assert "Low-CNR crop gate" not in md


@pytest.mark.unit
def test_render_run_report_md_reports_cnr_gate_when_active():
    """When the CNR gate ran, the report records rejected count and the per-crop CSV path."""
    report = _make_report()
    report.n_rejected_cnr = 3
    report.cnr_gate_csv = "out/crop_cnr_gate.csv"
    md = render_run_report_md(report)
    assert "### Low-CNR crop gate" in md
    assert "Crops rejected (attenuated high-z): 3" in md
    assert "out/crop_cnr_gate.csv" in md


@pytest.mark.unit
def test_lfrunreport_carries_timing_fields():
    """Test that LFRunReport stores total runtime and per-epoch seconds (default empty/zero)."""
    r = _make_report()
    assert r.total_runtime_s == 123.4
    assert r.per_epoch_s == [30.0, 20.0, 25.0, 24.0, 24.4]
    bare = LFRunReport(
        n_stacks=0,
        stacks=[],
        roi=(8, 8, 8),
        tile_overlap=0.0,
        crops_per_epoch=0,
        oversample_fraction_target=0.0,
        oversample_fraction_achieved=0.0,
        n_epochs_run=0,
        early_stopped=False,
        plateau_epoch=None,
        crops_seen_total=0,
        crops_seen_at_plateau=0,
        stacks_seen_per_epoch=0,
    )
    assert bare.total_runtime_s == 0.0 and bare.per_epoch_s == []


@pytest.mark.unit
def test_render_run_report_md_contains_timing_line():
    """Test that the markdown reports total runtime and mean/median seconds per epoch."""
    md = render_run_report_md(_make_report())
    assert "## Timing" in md
    assert "Total runtime: 123.4 s" in md
    # mean of [30,20,25,24,24.4] = 24.68 -> 24.7; sorted median = 24.4
    assert "Seconds per epoch (mean / median): 24.7 / 24.4" in md
    assert "(5 epoch(s) timed)" in md


@pytest.mark.unit
def test_render_run_report_md_timing_zero_epochs():
    """Test that timing renders 0.0 (not a crash) when no epochs were timed."""
    report = _make_report()
    report.per_epoch_s = []
    report.total_runtime_s = 0.0
    md = render_run_report_md(report)
    assert "Seconds per epoch (mean / median): 0.0 / 0.0" in md


@pytest.mark.unit
def test_write_run_report_json_serializes_timing(tmp_path):
    """Test that the JSON twin serializes the timing fields."""
    report = _make_report()
    _, json_path = write_run_report(report, tmp_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["total_runtime_s"] == 123.4
    assert data["per_epoch_s"] == [30.0, 20.0, 25.0, 24.0, 24.4]


@pytest.mark.unit
def test_mean_and_median_epoch_helpers():
    """Test the mean/median per-epoch-seconds helpers, including the empty case."""
    from bfs2.training.labelfree_report import _mean_epoch_s, _median_epoch_s

    assert _mean_epoch_s([10.0, 20.0, 30.0]) == 20.0
    assert _median_epoch_s([10.0, 30.0, 20.0]) == 20.0  # sorted median of odd-length
    assert _median_epoch_s([10.0, 20.0, 30.0, 40.0]) == 25.0  # even-length averages the middle two
    assert _mean_epoch_s([]) == 0.0 and _median_epoch_s([]) == 0.0


@pytest.mark.unit
def test_write_run_report_creates_both_files(tmp_path):
    """Test that write_run_report writes training_report.md and .json."""
    md_path, json_path = write_run_report(_make_report(), tmp_path)
    assert md_path.name == "training_report.md"
    assert json_path.name == "training_report.json"
    assert md_path.exists() and json_path.exists()


@pytest.mark.unit
def test_write_run_report_json_round_trips(tmp_path):
    """Test that the JSON twin round-trips the report fields."""
    report = _make_report()
    _, json_path = write_run_report(report, tmp_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["n_stacks"] == 2
    assert data["plateau_epoch"] == 3
    assert data["early_stopped"] is True
    assert data["roi"] == [16, 128, 128]
    assert data["stacks"][0]["stem"] == "S0_T0001"
    assert data["stacks"][0]["n_oversample_tiles"] == 3
    assert data["train_losses"] == report.train_losses
    assert data["test_losses"] == report.test_losses


@pytest.mark.unit
def test_write_run_report_uses_lf_line_endings(tmp_path):
    """Test that both artifacts use LF (not CRLF) line endings."""
    md_path, json_path = write_run_report(_make_report(), tmp_path)
    md_bytes = md_path.read_bytes()
    json_bytes = json_path.read_bytes()
    assert b"\r\n" not in md_bytes
    assert b"\r\n" not in json_bytes
    assert b"\n" in md_bytes


@pytest.mark.unit
def test_loss_table_shows_dash_for_skipped_eval_epochs():
    """A NaN test loss (epoch skipped by eval_every_n_epochs) renders as an em-dash, not 'nan'."""
    from bfs2.training.labelfree_report import _loss_table

    lines = _loss_table([0.5, 0.4, 0.3], [0.6, float("nan"), 0.5])
    body = "\n".join(lines)
    assert "nan" not in body.lower()
    assert "—" in body  # the skipped epoch's test cell
    assert "0.6000" in body and "0.5000" in body  # evaluated epochs keep their values


@pytest.mark.unit
def test_render_run_report_md_names_the_checkpoint_and_its_epoch():
    """The report must name the checkpoint file and say which epoch's weights it holds.

    The trainer restores the BEST test-loss epoch before saving, which is rarely the final
    epoch and is not any snapshots/ file, so neither is guessable from the filename alone.
    """
    md = render_run_report_md(
        LFRunReport(
            n_stacks=1,
            stacks=[StackStat(stem="s", n_z_slices=10, n_tiles=8, n_oversample_tiles=0)],
            roi=(16, 256, 256),
            tile_overlap=0.0,
            crops_per_epoch=8,
            oversample_fraction_target=0.0,
            oversample_fraction_achieved=0.0,
            n_epochs_run=100,
            early_stopped=False,
            plateau_epoch=90,
            crops_seen_total=800,
            crops_seen_at_plateau=720,
            stacks_seen_per_epoch=1,
            checkpoint_name="n_l1gb_nogate_epoch090.ckpt",
            checkpoint_is_best=True,
        )
    )
    assert "n_l1gb_nogate_epoch090.ckpt" in md
    assert "best test loss, epoch 90" in md


@pytest.mark.unit
def test_render_run_report_md_marks_final_epoch_weights_when_no_holdout():
    """With no held-out set there is nothing to select on, so the report must not claim 'best'."""
    md = render_run_report_md(
        LFRunReport(
            n_stacks=1,
            stacks=[],
            roi=(16, 256, 256),
            tile_overlap=0.0,
            crops_per_epoch=8,
            oversample_fraction_target=0.0,
            oversample_fraction_achieved=0.0,
            n_epochs_run=42,
            early_stopped=False,
            plateau_epoch=None,
            crops_seen_total=0,
            crops_seen_at_plateau=0,
            stacks_seen_per_epoch=1,
            checkpoint_name="n_run_epoch042.ckpt",
            checkpoint_is_best=False,
        )
    )
    weights = next(ln for ln in md.splitlines() if ln.startswith("- Weights:"))
    assert "final epoch 42" in weights
    # The Convergence section says "Plateau epoch (best test loss): n/a" regardless, so the
    # claim has to be checked on the Weights line rather than anywhere in the document.
    assert "best test loss" not in weights
