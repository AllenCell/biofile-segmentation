"""Tests for scripts/cnr_report.py — cross-batch CNR / intensity QC pure metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import cnr_report as cr  # noqa: E402

pytestmark = pytest.mark.unit


def test_compute_cnr_higher_for_higher_contrast():
    rng = np.random.default_rng(0)
    bg = rng.normal(100, 5, size=(4, 64, 64))
    low_contrast = bg.copy()
    low_contrast[:, 20:40, 20:40] += 20
    high_contrast = bg.copy()
    high_contrast[:, 20:40, 20:40] += 200
    assert cr.compute_cnr(high_contrast) > cr.compute_cnr(low_contrast) > 0


def test_compute_cnr_flat_volume_is_nan():
    assert np.isnan(cr.compute_cnr(np.full((2, 8, 8), 42.0)))


def test_intensity_stats_range_and_percentiles():
    vol = np.arange(0, 100, dtype=np.float64)
    s = cr.intensity_stats(vol)
    assert s["p1"] < s["p50"] < s["p99"]
    assert s["range_p1_p99"] == pytest.approx(s["p99"] - s["p1"])


def test_cross_batch_cv_zero_for_identical_batches():
    assert cr.cross_batch_cv([5.0, 5.0, 5.0]) == pytest.approx(0.0)


def test_cross_batch_cv_nan_for_single_value():
    assert np.isnan(cr.cross_batch_cv([5.0]))


def test_batch_norm_recommended_threshold():
    assert cr.batch_norm_recommended(0.4, threshold=0.25) is True
    assert cr.batch_norm_recommended(0.1, threshold=0.25) is False
    assert cr.batch_norm_recommended(float("nan")) is False


def test_role_of_maps_indices():
    roles = {"nuclei": 3, "cyto": 2, "brightfield": 1}
    assert cr.role_of(3, roles) == "nuclei"
    assert cr.role_of(1, roles) == "brightfield"
    assert cr.role_of(0, roles) == "other"


def test_read_roles_parses_params(tmp_path):
    p = tmp_path / "processing_parameters.csv"
    p.write_text(
        "Parameter,Value,Stage,Desc\nnuclei_channel_index,3,io,x\ncyto_channel_index,2,io,x\nbf_channel_index,1,io,x\n"
    )
    assert cr.read_roles(p) == {"nuclei": 3, "cyto": 2, "brightfield": 1}


def test_summarize_flags_inconsistent_batches():
    # Two batches with very different denoise-step CNR for nuclei -> high CV -> flagged.
    rows = [
        {"barcode": "A", "step": "denoise", "role": "nuclei", "cnr": 10.0, "range_p1_p99": 100.0},
        {"barcode": "B", "step": "denoise", "role": "nuclei", "cnr": 1.0, "range_p1_p99": 5.0},
    ]
    summ = {(s["step"], s["role"]): s for s in cr.summarize(rows, cv_threshold=0.25)}
    assert summ[("denoise", "nuclei")]["batch_norm_recommended"] is True
