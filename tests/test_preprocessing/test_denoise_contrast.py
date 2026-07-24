"""Tests for bfs2.preprocessing.denoise_contrast — the canonical per-plate denoise-contrast recast.

This is the ONE implementation shared by scripts/batch_norm.py, scripts/process_and_train.py and the
Streamlit GUI. These tests pin the float_stats formula: out_max = OUTPUT P99.99 x (1+headroom),
raw_max = mult x median-per-slice-p99, out_min = modal background, denoise_method = Constant Rescaling.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.preprocessing import denoise_contrast as dc

pytestmark = pytest.mark.unit


def _write_float_stats(
    project_dir: Path,
    ch: int,
    samples,
    *,
    with_input: bool = True,
    msp99: float | None = None,
    histogram: dict | None = None,
) -> None:
    """Write per-scene denoise ``float_stats_ch{ch}.json`` sidecars (one per (p99, mode, in999)).

    ``msp99`` adds ``input_stats.median_slice_p99`` (the debris-robust raw_max base);
    ``histogram`` adds the OUTPUT histogram that drives the P99.99 out_max override."""
    dn = project_dir / "preprocessed" / dc.STEP_FOLDERS["denoise"]
    for i, (p99, mode, in999) in enumerate(samples):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True, exist_ok=True)
        d: dict = {"p99": p99, "mode": mode}
        if with_input:
            d["input_stats"] = {"p99.9": in999}
            if msp99 is not None:
                d["input_stats"]["median_slice_p99"] = msp99
        if histogram is not None:
            d["histogram"] = histogram
        (scene / f"float_stats_ch{ch}.json").write_text(json.dumps({str(ch): d}))


def test_compute_optimize_contrast_edits_from_sidecars(tmp_path):
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 3, [(0.4, 0.02, 684.0), (0.6, 0.04, 720.0)])
    edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2)
    assert edits["const_ch3_out_min"] == "0.03"  # median(0.02, 0.04) — the modal background
    # No histogram -> out_max falls back to OUTPUT p99 x (1 + headroom): median(0.4, 0.6) * 1.2.
    assert edits["const_ch3_out_max"] == f"{0.5 * 1.2:.6g}"
    # raw_max = nuclei mult (3.13) x input base; no median_slice_p99 -> p99.9 base median(684, 720).
    assert edits["const_ch3_raw_max"] == str(round(3.13 * 702.0))
    assert edits["denoise_method"] == "Constant Rescaling"


def test_compute_optimize_contrast_edits_out_max_from_p9999_histogram(tmp_path):
    """out_max = OUTPUT P99.99 (from the histogram) x (1+headroom), and raw_max = mult x
    median-per-slice-p99 — the recast 7_batch_norm.bat produces, NOT the P99/input-p99.9 recast."""
    proj = tmp_path / "3500008771"
    # counts put 99.98% of mass in the low bin so the 99.99th percentile lands on the high bin (0.9).
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    _write_float_stats(proj, 3, [(0.3, 0.02, 900.0)], msp99=500.0, histogram=hist)
    edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2)
    assert edits["const_ch3_out_max"] == f"{0.9 * 1.2:.6g}"  # P99.99 (0.9), NOT p99 (0.3)
    assert edits["const_ch3_raw_max"] == str(round(3.13 * 500.0))  # mult x median_slice_p99, NOT p99.9
    assert edits["const_ch3_out_min"] == f"{0.02:.6g}"  # modal background
    assert edits["denoise_method"] == "Constant Rescaling"


def test_compute_optimize_contrast_edits_cyto_uses_higher_mult(tmp_path):
    """The cyto role gets the larger raw_max multiplier (5.87), matching the per-role default."""
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 0, [(0.4, 0.02, 300.0)], msp99=500.0)
    edits = dc.compute_optimize_contrast_edits(proj, {"cyto": 0}, headroom=0.2)
    assert edits["const_ch0_raw_max"] == str(round(5.87 * 500.0))


def test_fl_channels_includes_extra_fl_channel_excludes_brightfield():
    """fl_channels covers ANY non-brightfield role (not just nuclei/cyto), so a 3rd FL channel is
    not silently dropped. Brightfield and negative/unset indices are excluded."""
    roles = {"nuclei": 1, "cyto": 0, "membrane": 2, "brightfield": 3}
    assert dc.fl_channels(roles) == {0, 1, 2}
    assert dc.fl_channels({"nuclei": 1, "cyto": -1, "brightfield": 3}) == {1}


def test_compute_optimize_contrast_edits_third_fl_channel_gets_default_mult(tmp_path):
    """A 3rd FL channel (role 'membrane') receives a const_ch recast using the default raw_max mult
    (3.13) via role_of->DEFAULT_RAW_MAX_MULT_DEFAULT — previously it was silently skipped."""
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 2, [(0.4, 0.02, 300.0)], msp99=500.0)
    edits = dc.compute_optimize_contrast_edits(proj, {"membrane": 2, "brightfield": 3}, headroom=0.2)
    assert edits["const_ch2_raw_max"] == str(round(dc.DEFAULT_RAW_MAX_MULT_DEFAULT * 500.0))
    assert "const_ch2_out_max" in edits and edits["denoise_method"] == "Constant Rescaling"


def test_compute_optimize_contrast_edits_no_sidecars_is_empty(tmp_path):
    assert dc.compute_optimize_contrast_edits(tmp_path / "nope", {"nuclei": 3}, headroom=0.2) == {}


def test_compute_optimize_contrast_edits_defaults_match_shared_constants(tmp_path):
    """With no explicit args the function uses DEFAULT_HEADROOM/OUT_MAX_PERCENTILE/RAW_MAX_MULT."""
    proj = tmp_path / "3500008771"
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    _write_float_stats(proj, 3, [(0.3, 0.02, 900.0)], msp99=500.0, histogram=hist)
    edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3})  # all defaults
    assert edits["const_ch3_out_max"] == f"{0.9 * (1.0 + dc.DEFAULT_HEADROOM):.6g}"
    assert edits["const_ch3_raw_max"] == str(round(dc.DEFAULT_RAW_MAX_MULT["nuclei"] * 500.0))


def test_read_float_stats_sidecars_medians(tmp_path):
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 0, [(0.4, 0.02, 684.0), (0.6, 0.04, 720.0)], msp99=500.0)
    fs = dc.read_float_stats_sidecars(proj, 0)
    assert fs is not None
    assert fs["out_p99"] == pytest.approx(0.5)
    assert fs["out_mode"] == pytest.approx(0.03)
    assert fs["in_p99_9"] == pytest.approx(702.0)
    assert fs["in_median_slice_p99"] == pytest.approx(500.0)
    assert dc.read_float_stats_sidecars(proj, 9) is None  # no sidecar for ch9


def test_float_stats_recast_formula():
    fs = {"out_mode": 0.05, "out_p99": 0.4, "in_p99_9": 700.0, "in_median_slice_p99": 500.0}
    recast = dc.float_stats_recast(fs, headroom=0.2, raw_max_val=1565.0)
    assert recast["out_min"] == pytest.approx(0.05)
    assert recast["out_max"] == pytest.approx(0.4 * 1.2)
    assert recast["raw_max"] == pytest.approx(1565.0)


def test_float_stats_out_max_base_reads_p9999_from_histogram(tmp_path):
    proj = tmp_path / "3500008771"
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    _write_float_stats(proj, 3, [(0.3, 0.02, 900.0)], histogram=hist)
    assert dc.float_stats_out_max_base(proj, 3, dc.DEFAULT_OUT_MAX_PERCENTILE) == pytest.approx(0.9)
    _write_float_stats(proj, 5, [(0.3, 0.02, 900.0)])  # no histogram
    assert dc.float_stats_out_max_base(proj, 5, dc.DEFAULT_OUT_MAX_PERCENTILE) is None


def test_const_ch_edits_shape():
    edits = dc.const_ch_edits(2, {"raw_max": 1565.0, "out_min": 0.05, "out_max": 0.48})
    assert edits == {
        "const_ch2_raw_max": "1565",
        "const_ch2_out_min": "0.05",
        "const_ch2_out_max": "0.48",
        "denoise_method": "Constant Rescaling",
    }


def test_role_of_and_fl_channels():
    roles = {"nuclei": 3, "cyto": 0, "brightfield": 1}
    assert dc.role_of(3, roles) == "nuclei"
    assert dc.role_of(0, roles) == "cyto"
    assert dc.role_of(7, roles) == "other"
    assert dc.fl_channels(roles) == {0, 3}  # brightfield excluded
