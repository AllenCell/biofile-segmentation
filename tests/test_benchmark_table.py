"""Unit tests for the paper benchmark-table builder (scripts/benchmark_table.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_table.py"
_spec = importlib.util.spec_from_file_location("benchmark_table", _SCRIPT)
bt = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_table"] = bt
assert _spec and _spec.loader
_spec.loader.exec_module(bt)


@pytest.mark.unit
def test_read_ap50_returns_volume_threshold_half(tmp_path):
    """Test that read_ap50 extracts the volume-mode AP at IoU 0.5."""
    p = tmp_path / "eval_metrics.csv"
    p.write_text("mode,iou_threshold,average_precision\nvolume,0.5,0.812\nvolume,0.75,0.7\nslice,0.5,0.9\n")
    assert bt.read_ap50(p) == pytest.approx(0.812)


@pytest.mark.unit
def test_read_ap50_missing_file_returns_none(tmp_path):
    """Test that a missing eval_metrics.csv yields None (model not finished)."""
    assert bt.read_ap50(tmp_path / "nope.csv") is None


@pytest.mark.unit
def test_format_ours_full_set_shows_range_and_best():
    """Test that a complete model set renders min-max and names the best model."""
    ap = {"cpsam": 0.81, "cpsam_v2": 0.79, "cpdino": 0.814, "cpdino-vitb": 0.789}
    cell = bt.format_ours(ap)
    assert "0.789-0.814" in cell and "cpdino 0.814" in cell
    assert "/" not in cell  # no "N/4 pending" annotation when complete


@pytest.mark.unit
def test_format_ours_partial_flags_pending():
    """Test that an incomplete set is flagged with finished-model count."""
    cell = bt.format_ours({"cpsam": 0.712})
    assert "[1/4: cpsam]" in cell


@pytest.mark.unit
def test_format_ours_empty_is_pending():
    """Test that no finished models renders 'pending'."""
    assert bt.format_ours({}) == "pending"


@pytest.mark.unit
def test_build_rows_appends_two_ours_rows():
    """Test that the published rows are kept and the two 'Ours' rows are appended."""
    rows = bt.build_rows({"cpsam": 0.81}, {})
    assert rows[: len(bt.PUBLISHED)] == bt.PUBLISHED
    assert rows[-2].source == "Ours - preprocessed"
    assert rows[-1].source == "Ours - raw" and rows[-1].ap50 == "pending"


@pytest.mark.unit
def test_to_markdown_has_header_and_one_line_per_row():
    """Test that markdown has the header plus a row per Row."""
    rows = bt.build_rows({"cpsam": 0.81}, {"cpsam": 0.71})
    md = bt.to_markdown(rows)
    assert md.startswith("| source | AP@0.5 |")
    assert md.count("\n") == len(rows) + 2  # header + separator + rows


@pytest.mark.unit
def test_to_latex_is_wrapped_in_table_env():
    """Test that LaTeX output is a complete booktabs table."""
    tex = bt.to_latex(bt.build_rows({}, {}))
    assert tex.startswith("\\begin{table}") and "\\bottomrule" in tex and tex.rstrip().endswith("\\end{table}")


@pytest.mark.unit
def test_to_csv_roundtrips(tmp_path):
    """Test that the CSV writes a header and one line per row."""
    import csv

    rows = bt.build_rows({"cpsam": 0.81}, {})
    out = tmp_path / "t.csv"
    bt.to_csv(rows, out)
    parsed = list(csv.DictReader(open(out)))
    assert len(parsed) == len(rows)
    assert parsed[0]["source"] == rows[0].source
