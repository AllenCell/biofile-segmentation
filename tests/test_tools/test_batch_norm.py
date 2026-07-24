"""Tests for scripts/batch_norm.py — per-plate denoise batch-normalization metrics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import batch_norm as bn  # noqa: E402

pytestmark = pytest.mark.unit


def test_compute_mode_finds_dominant_value():
    rng = np.random.default_rng(0)
    vol = np.concatenate([np.full(9000, 100.0), rng.uniform(200, 4000, 1000)])
    assert bn.compute_mode(vol) == pytest.approx(100.0, abs=30.0)


def test_percentile_above_ignores_below_threshold():
    vol = np.array([1, 1, 1, 10, 20, 30, 40], dtype=float)
    # only voxels > 1 considered: [10,20,30,40]
    assert bn.percentile_above(vol, 1.0, 50.0) == pytest.approx(25.0, abs=5.0)


def test_percentile_above_falls_back_when_none_above():
    assert bn.percentile_above(np.array([5.0, 5.0]), 5.0, 1.0) == 5.0


def test_batch_norm_params_headroom_lifts_out_max_above_p99():
    p = bn.batch_norm_params(out_min=100.0, p_high=1000.0, raw_max=1234.6, headroom=0.20)
    assert p["out_min"] == 100.0
    assert p["out_max"] == pytest.approx(1200.0)  # P99 * 1.20
    assert p["raw_max"] == 1235.0  # rounded, positive


def test_batch_norm_params_zero_headroom_is_p99():
    assert bn.batch_norm_params(0.0, 500.0, 10.0, 0.0)["out_max"] == pytest.approx(500.0)


def test_uint16_to_float_scale_inverts_recast():
    # recast: uint16 = (f - old_min)/(old_max - old_min) * 65535
    old_min, old_max = 0.02, 1.0
    f = 0.29
    u = (f - old_min) / (old_max - old_min) * 65535.0
    assert bn.uint16_to_float_scale(u, old_min, old_max) == pytest.approx(f, abs=1e-4)


def test_batch_norm_params_backconverts_uint16_to_float_scale():
    # a plate denoised with old recast out_min=0.02, out_max=1.0; measured uint16 p99=18347
    # must become a FLOAT out_max (~0.29 * 1.2), not a uint16 value, so it actually stretches.
    p = bn.batch_norm_params(
        out_min=200.0, p_high=18347.0, raw_max=684.0, headroom=0.20, old_out_min=0.02, old_out_max=1.0
    )
    assert 0.2 < p["out_max"] < 0.6  # float scale, NOT ~22000 (uint16 scale bug)
    assert p["out_min"] < p["out_max"]
    assert p["raw_max"] == 684.0  # input scale unchanged (histogram-derived)


def test_read_float_stats_sidecars_medians(tmp_path):
    import json

    dn = tmp_path / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    for i, (p99, mode, in999) in enumerate([(0.4, 0.02, 684.0), (0.6, 0.04, 720.0)]):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True)
        (scene / "float_stats_ch0.json").write_text(
            json.dumps({"0": {"p99": p99, "mode": mode, "input_stats": {"p99.9": in999}}})
        )
    fs = bn.read_float_stats_sidecars(tmp_path, 0)
    assert fs["out_p99"] == pytest.approx(0.5)  # median(0.4,0.6)
    assert fs["out_mode"] == pytest.approx(0.03)
    assert fs["in_p99_9"] == pytest.approx(702.0)
    assert bn.read_float_stats_sidecars(tmp_path, 9) is None  # no sidecar for ch9


def test_compute_and_write_prefers_float_stats_sidecar(tmp_path):
    # FL ch0; sidecar present -> out_max from float p99 directly (no back-conversion)
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 0,
            "role": "cyto",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        },
        {
            "barcode": "A",
            "stage": "attenuation",
            "channel": 0,
            "role": "cyto",
            "p99": 500.0,
            "p99_9": 600.0,
            "mode": 5.0,
            "out_min": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "mean": 1.0,
            "std": 1.0,
            "p_high": 500.0,
            "range_p1_p99": 500.0,
        },
    ]
    # raw_max base = median-per-slice-p99 of the denoise input (debris-robust), x role mult.
    fsb = {"A": {0: {"out_p99": 0.45, "out_mode": 0.02, "in_median_slice_p99": 200.0, "in_p99_9": 684.0}}}
    rep = bn.compute_and_write(
        rows,
        {"A": {"cyto": 0}},
        {},
        headroom=0.20,
        raw_max_source="attenuation",
        apply=False,
        float_stats_by_barcode=fsb,
        raw_max_mult_by_role={"cyto": 5.87},
        raw_max_mult_default=3.13,
    )
    r = rep[0]
    assert r["recast_source"] == "float_stats"
    assert r["out_max"] == pytest.approx(0.45 * 1.2)  # float p99 * headroom, NOT uint16
    assert r["out_min"] == pytest.approx(0.02)
    assert r["raw_max"] == round(5.87 * 200.0)  # cyto mult x median-per-slice-p99 base


def test_compute_volume_stats_raw_max_at_pct():
    # a ramp 0..999; p99.99 sits near the top, well above p99.9
    v = np.arange(1000, dtype=np.float64)
    s999 = bn.compute_volume_stats(v, raw_max_pct=99.9)
    s9999 = bn.compute_volume_stats(v, raw_max_pct=99.99)
    assert s9999["raw_max_at_pct"] > s999["raw_max_at_pct"]  # higher percentile -> higher clamp
    assert s9999["raw_max_at_pct"] == pytest.approx(np.percentile(v, 99.99))


def test_compute_volume_stats_median_slice_p99_robust_to_debris():
    # A 3D ZYX volume of dim interphase signal; a few bright debris slices must NOT move the
    # median-per-slice-p99 base (which the debris-inflated whole-volume p99.9/raw_max_at_pct does).
    rng = np.random.default_rng(1)
    clean = rng.uniform(50, 150, size=(20, 32, 32)).astype(np.float64)
    debris = clean.copy()
    debris[0] = 60000.0  # apoptotic/mitotic bright-outlier slices
    debris[1] = 60000.0
    debris[2] = 60000.0
    s_clean = bn.compute_volume_stats(clean)
    s_debris = bn.compute_volume_stats(debris)
    # median-per-slice-p99 barely moves (3/20 debris slices don't shift the median)...
    assert s_debris["median_slice_p99"] == pytest.approx(s_clean["median_slice_p99"], rel=0.05)
    # ...while the whole-volume raw_max_at_pct is badly inflated by the same debris.
    assert s_debris["raw_max_at_pct"] > 5 * s_clean["raw_max_at_pct"]


def test_compute_volume_stats_median_slice_p99_nan_for_non_3d():
    # median-per-slice-p99 only defined on a ZYX volume; a raveled/1D input yields NaN.
    s = bn.compute_volume_stats(np.arange(1000, dtype=np.float64))
    assert np.isnan(s["median_slice_p99"])


def test_read_float_stats_sidecars_surfaces_median_slice_p99(tmp_path):
    import json

    dn = tmp_path / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    for i, (p99, mode, msp99) in enumerate([(0.4, 0.02, 180.0), (0.6, 0.04, 220.0)]):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True)
        (scene / "float_stats_ch0.json").write_text(
            json.dumps({"0": {"p99": p99, "mode": mode, "input_stats": {"median_slice_p99": msp99}}})
        )
    fs = bn.read_float_stats_sidecars(tmp_path, 0)
    assert fs["in_median_slice_p99"] == pytest.approx(200.0)  # median(180,220)
    assert np.isnan(fs["in_p99_9"])  # no p99.9 in these sidecars -> NaN fallback


def test_compute_and_write_falls_back_to_p99_9_when_no_median(tmp_path):
    # No median-per-slice-p99 anywhere -> raw_max base falls back to sidecar in_p99_9.
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 0,
            "role": "nuclei",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        },
    ]
    fsb = {"A": {0: {"out_p99": 0.45, "out_mode": 0.02, "in_p99_9": 500.0}}}
    rep = bn.compute_and_write(
        rows,
        {"A": {"nuclei": 0}},
        {},
        headroom=0.20,
        raw_max_source="attenuation",
        apply=False,
        float_stats_by_barcode=fsb,
        raw_max_mult_by_role={"nuclei": 3.13},
        raw_max_mult_default=3.13,
    )
    assert rep[0]["raw_max"] == round(3.13 * 500.0)  # nuclei mult x p99.9 fallback base


def test_compute_and_write_raw_max_from_full_z_scan():
    # When the attenuation full-Z scan supplies median_slice_p99, it is used for the raw_max
    # base (x role mult) instead of the sidecar's sampled median-per-slice-p99.
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 0,
            "role": "cyto",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        },
        {
            "barcode": "A",
            "stage": "attenuation",
            "channel": 0,
            "role": "cyto",
            "p99": 500.0,
            "p99_9": 600.0,
            "median_slice_p99": 900.0,
            "mode": 5.0,
            "out_min": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "mean": 1.0,
            "std": 1.0,
            "p_high": 500.0,
            "range_p1_p99": 500.0,
        },
    ]
    # sidecar median-per-slice-p99 = 200; full-Z scan = 900 (wins).
    fsb = {"A": {0: {"out_p99": 0.45, "out_mode": 0.02, "in_median_slice_p99": 200.0, "in_p99_9": 684.0}}}
    rep = bn.compute_and_write(
        rows,
        {"A": {"cyto": 0}},
        {},
        headroom=0.20,
        raw_max_source="attenuation",
        apply=False,
        float_stats_by_barcode=fsb,
        raw_max_mult_by_role={"cyto": 5.87},
        raw_max_mult_default=3.13,
    )
    assert rep[0]["raw_max"] == round(5.87 * 900.0)  # full-Z median-per-slice-p99 (900), NOT sidecar 200


def test_full_percentile_from_hist():
    counts = [10] * 10
    centers = list(range(10))
    assert bn.full_percentile_from_hist(counts, centers, 50) == pytest.approx(5, abs=1)
    assert bn.full_percentile_from_hist(counts, centers, 99) == 9  # near the top bin
    assert bn.full_percentile_from_hist([0] * 10, centers, 50) is None


def test_compute_and_write_out_max_percentile_lifts_out_max(tmp_path):
    import json

    dn = tmp_path / "A" / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    scene = dn / "000_x_S0"
    scene.mkdir(parents=True)
    centers = [i / 100 for i in range(100)]  # 0.00 .. 0.99
    (scene / "float_stats_ch0.json").write_text(
        json.dumps({"0": {"mode": 0.02, "histogram": {"counts": [100] * 100, "bin_centers": centers}}})
    )
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 0,
            "role": "cyto",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        }
    ]
    fsb = {"A": {0: {"out_p99": 0.45, "out_mode": 0.02, "in_p99_9": 684.0}}}
    kw = {
        "headroom": 0.20,
        "raw_max_source": "attenuation",
        "apply": False,
        "float_stats_by_barcode": fsb,
        "project_dirs_by_barcode": {"A": tmp_path / "A"},
    }
    # explicit 99 -> legacy behavior: out_max from fs out_p99 (0.45 * 1.2)
    rep99 = bn.compute_and_write(rows, {"A": {"cyto": 0}}, {}, out_max_percentile=99.0, **kw)
    assert rep99[0]["out_max"] == pytest.approx(0.45 * 1.2)
    # 99.9 -> out_max from the histogram p99.9 (~0.99) * 1.2, well above the p99-based value
    rep = bn.compute_and_write(rows, {"A": {"cyto": 0}}, {}, out_max_percentile=99.9, **kw)
    assert rep[0]["out_max"] > 0.45 * 1.2
    assert rep[0]["out_max_percentile"] == 99.9
    # default is now 99.99 -> also lifts out_max above the p99 value
    repd = bn.compute_and_write(rows, {"A": {"cyto": 0}}, {}, **kw)
    assert repd[0]["out_max"] > 0.45 * 1.2


def test_compute_and_write_out_min_black_point_sets_uniform_uint16(tmp_path):
    import json

    dn = tmp_path / "A" / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    scene = dn / "000_x_S0"
    scene.mkdir(parents=True)
    centers = [i / 100 for i in range(100)]
    (scene / "float_stats_ch0.json").write_text(
        json.dumps({"0": {"mode": 0.02, "histogram": {"counts": [100] * 100, "bin_centers": centers}}})
    )
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 0,
            "role": "cyto",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        }
    ]
    fsb = {"A": {0: {"out_p99": 0.45, "out_mode": 0.02, "in_p99_9": 684.0}}}
    kw = {
        "headroom": 0.0,
        "raw_max_source": "attenuation",
        "apply": False,
        "float_stats_by_barcode": fsb,
        "project_dirs_by_barcode": {"A": tmp_path / "A"},
    }
    rep = bn.compute_and_write(rows, {"A": {"cyto": 0}}, {}, out_min_black_point=5000.0, **kw)
    r = rep[0]
    mode = 0.02  # out_mode from the sidecar (out_min at low_pct 0)
    expected = mode + (5000.0 / 65535.0) * (r["out_max"] - mode)
    assert r["out_min"] == pytest.approx(expected)
    # the recorded out_min maps uint16 5000 to 0 (uniform black point)
    u16 = (r["out_min"] - mode) / (r["out_max"] - mode) * 65535
    assert u16 == pytest.approx(5000, abs=1)
    assert r["out_min_black_point"] == 5000.0


def test_percentile_above_from_hist_basic():
    counts = [10] * 10
    centers = list(range(10))
    # pct<=0 returns the threshold itself (out_min = mode)
    assert bn.percentile_above_from_hist(counts, centers, 2.5, 0) == pytest.approx(2.5)
    # 50th pct of the bins above 2.5 (centers 3..9) -> the middle
    v = bn.percentile_above_from_hist(counts, centers, 2.5, 50)
    assert 5 <= v <= 7
    # nothing above the threshold -> None
    assert bn.percentile_above_from_hist(counts, centers, 100, 20) is None


def test_float_stats_out_min_above_mode_reads_histogram(tmp_path):
    import json

    dn = tmp_path / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    centers = [i / 10 for i in range(10)]  # 0.0 .. 0.9
    counts = [10] * 10
    for i in range(2):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True)
        (scene / "float_stats_ch1.json").write_text(
            json.dumps({"1": {"mode": 0.25, "histogram": {"counts": counts, "bin_centers": centers}}})
        )
    assert bn.float_stats_out_min_above_mode(tmp_path, 1, 0) == pytest.approx(0.25)  # pct 0 -> mode
    v = bn.float_stats_out_min_above_mode(tmp_path, 1, 50)
    assert v is not None and v > 0.25  # lifted above the mode
    assert bn.float_stats_out_min_above_mode(tmp_path, 9, 20) is None  # no sidecar


def test_compute_and_write_nuclei_low_pct_lifts_out_min(tmp_path):
    import json

    dn = tmp_path / "A" / "preprocessed" / bn.STEP_FOLDERS["denoise"]
    scene = dn / "000_x_S0"
    scene.mkdir(parents=True)
    centers = [i / 100 for i in range(100)]  # 0.00 .. 0.99
    (scene / "float_stats_ch1.json").write_text(
        json.dumps({"1": {"mode": 0.06, "histogram": {"counts": [100] * 100, "bin_centers": centers}}})
    )
    rows = [
        {
            "barcode": "A",
            "stage": "denoise",
            "channel": 1,
            "role": "nuclei",
            "mode": 5.0,
            "out_min": 100.0,
            "p99": 18000.0,
            "p_high": 18000.0,
            "mean": 1.0,
            "std": 1.0,
            "p1": 0.0,
            "p50": 1.0,
            "p99_9": 3.0,
            "range_p1_p99": 1.0,
        }
    ]
    fsb = {"A": {1: {"out_p99": 0.45, "out_mode": 0.06, "in_p99_9": 684.0}}}
    kw = {
        "headroom": 0.2,
        "raw_max_source": "attenuation",
        "apply": False,
        "float_stats_by_barcode": fsb,
        "project_dirs_by_barcode": {"A": tmp_path / "A"},
    }
    # baseline: nuclei_low_pct=0 (the default) -> out_min = mode
    rep0 = bn.compute_and_write(rows, {"A": {"nuclei": 1}}, {}, nuclei_low_pct=0, **kw)
    assert rep0[0]["out_min"] == pytest.approx(0.06)
    # lifted: nuclei_low_pct=50 -> out_min above the mode (biliverdin clip)
    rep = bn.compute_and_write(rows, {"A": {"nuclei": 1}}, {}, nuclei_low_pct=50, **kw)
    assert rep[0]["out_min"] > 0.06
    assert rep[0]["out_min_low_pct"] == 50


def test_read_recast_reads_const_ch_thresholds(tmp_path):
    csv_path = tmp_path / "processing_parameters.csv"
    csv_path.write_text(
        "Parameter,Value,Stage,Description\n"
        "const_ch0_out_min,0.02,denoise,x\n"
        "const_ch0_out_max,1.0,denoise,x\n"
        "const_ch1_out_max,0.5,denoise,x\n"
    )
    assert bn.read_recast(csv_path, 0) == (0.02, 1.0)
    assert bn.read_recast(csv_path, 1) == (0.0, 0.5)  # out_min absent -> default 0.0
    assert bn.read_recast(csv_path, 2) == (0.0, 65535.0)  # both absent -> recast defaults


def test_cross_plate_cv_zero_for_identical():
    assert bn.cross_plate_cv([3.0, 3.0, 3.0]) == pytest.approx(0.0)


def test_cross_plate_cv_nan_for_single():
    assert np.isnan(bn.cross_plate_cv([3.0]))


def test_compute_volume_stats_keys_and_range():
    s = bn.compute_volume_stats(np.arange(0, 1000, dtype=float))
    assert set(s) >= {"mean", "std", "mode", "p1", "p99", "p99_9", "p_high", "out_min", "range_p1_p99"}
    assert s["range_p1_p99"] == pytest.approx(s["p99"] - s["p1"])


def test_role_of_maps_and_defaults():
    roles = {"nuclei": 3, "cyto": 2, "brightfield": 1}
    assert bn.role_of(3, roles) == "nuclei" and bn.role_of(0, roles) == "other"


def test_set_params_value_updates_and_appends(tmp_path):
    p = tmp_path / "processing_parameters.csv"
    p.write_text("Parameter,Value,Stage,Desc\ndenoise_method,Dynamic Rescaling,denoise,x\n")
    bn.set_params_value(p, "denoise_method", "Constant Rescaling")
    bn.set_params_value(p, "const_ch3_out_max", "1200")
    d = {r[0]: r[1] for r in csv.reader(p.open()) if r}
    assert d["denoise_method"] == "Constant Rescaling"
    assert d["const_ch3_out_max"] == "1200"


def test_compute_and_write_applies_fl_and_reports_bf(tmp_path):
    # One plate, nuclei=3 (FL) + brightfield=1 (report-only).
    params = tmp_path / "3500008771" / "configs" / "processing_parameters.csv"
    params.parent.mkdir(parents=True)
    params.write_text("Parameter,Value,Stage,Desc\nnuclei_channel_index,3,io,x\nbf_channel_index,1,io,x\n")
    rows = [
        {
            "barcode": "3500008771",
            "stage": "denoise",
            "channel": 3,
            "role": "nuclei",
            "mode": 100.0,
            "out_min": 120.0,
            "p_high": 1000.0,
            "p99": 1000.0,
            "p99_9": 1500.0,
            "p1": 90.0,
            "range_p1_p99": 910.0,
            "mean": 300.0,
            "std": 50.0,
            "p50": 150.0,
        },
        {
            "barcode": "3500008771",
            "stage": "attenuation",
            "channel": 3,
            "role": "nuclei",
            "p99_9": 4000.0,
            "p_high": 3500.0,
            "out_min": 110.0,
            "mode": 100.0,
            "p99": 3400.0,
            "p1": 90.0,
            "range_p1_p99": 3310.0,
            "mean": 900.0,
            "std": 200.0,
            "p50": 300.0,
        },
        {
            "barcode": "3500008771",
            "stage": "attenuation",
            "channel": 1,
            "role": "brightfield",
            "p1": 500.0,
            "p99": 2000.0,
            "range_p1_p99": 1500.0,
            "p99_9": 2100.0,
            "p_high": 1900.0,
            "out_min": 520.0,
            "mode": 510.0,
            "p50": 1000.0,
            "mean": 1000.0,
            "std": 100.0,
        },
    ]
    roles = {"3500008771": {"nuclei": 3, "brightfield": 1}}
    report = bn.compute_and_write(
        rows, roles, {"3500008771": params}, headroom=0.20, raw_max_source="attenuation", apply=True
    )
    by_ch = {r["channel"]: r for r in report}
    assert by_ch[3]["batch_normed"] is True
    assert by_ch[3]["out_max"] == pytest.approx(1200.0)  # denoise p_high(1000)*1.2
    assert by_ch[3]["raw_max"] == 4000.0  # attenuation p99.9
    assert by_ch[1]["batch_normed"] is False  # brightfield report-only
    assert by_ch[1]["range_p1_p99"] == 1500.0
    # both configs saved for comparison
    no_bn = params.with_name("processing_parameters_no_batch_norm.csv")
    bn_csv = params.with_name("processing_parameters_batch_norm.csv")
    assert no_bn.exists() and bn_csv.exists()
    base = {r[0]: r[1] for r in csv.reader(no_bn.open()) if r}
    assert "const_ch3_out_max" not in base and "denoise_method" not in base  # untouched baseline
    normed = {r[0]: r[1] for r in csv.reader(bn_csv.open()) if r}
    assert normed["const_ch3_out_max"] == "1200" and normed["denoise_method"] == "Constant Rescaling"
    assert "const_ch1_out_max" not in normed  # brightfield not written
    # canonical points at the batch-norm version
    canonical = {r[0]: r[1] for r in csv.reader(params.open()) if r}
    assert canonical["const_ch3_out_max"] == "1200"


def test_write_batch_norm_variants_idempotent(tmp_path):
    p = tmp_path / "processing_parameters.csv"
    p.write_text("Parameter,Value,Stage,Desc\ndenoise_method,Dynamic Rescaling,denoise,x\n")
    bn.write_batch_norm_variants(p, {"const_ch3_out_max": "1200", "denoise_method": "Constant Rescaling"})
    # second run with different values must apply onto the preserved baseline, not the edited canonical
    bn.write_batch_norm_variants(p, {"const_ch3_out_max": "1500", "denoise_method": "Constant Rescaling"})
    base = {r[0]: r[1] for r in csv.reader((tmp_path / "processing_parameters_no_batch_norm.csv").open()) if r}
    normed = {r[0]: r[1] for r in csv.reader((tmp_path / "processing_parameters_batch_norm.csv").open()) if r}
    assert base["denoise_method"] == "Dynamic Rescaling"  # baseline preserved across runs
    assert normed["const_ch3_out_max"] == "1500"  # latest edits


def test_zscore_verification_cross_plate_cv():
    rows = [
        {"barcode": "A", "stage": "denoise", "channel": 3, "role": "nuclei", "mean": 100.0, "std": 10.0},
        {"barcode": "B", "stage": "denoise", "channel": 3, "role": "nuclei", "mean": 100.0, "std": 10.0},
    ]
    z = {(r["stage"], r["role"]): r for r in bn.zscore_verification(rows)}
    assert z[("denoise", "nuclei")]["mean_cross_plate_cv"] == pytest.approx(0.0)
    assert z[("denoise", "nuclei")]["n_plates"] == 2


def test_zscore_verification_pools_across_channel_layouts():
    # same role (nuclei) at DIFFERENT physical channel indices across plates must pool
    # into one group (grouped by role, not channel index).
    rows = [
        {"barcode": "Nikon2", "stage": "denoise", "channel": 0, "role": "nuclei", "mean": 100.0, "std": 10.0},
        {"barcode": "Nikon0", "stage": "denoise", "channel": 1, "role": "nuclei", "mean": 120.0, "std": 12.0},
        {"barcode": "Nikon1", "stage": "denoise", "channel": 3, "role": "nuclei", "mean": 110.0, "std": 11.0},
    ]
    z = {(r["stage"], r["role"]): r for r in bn.zscore_verification(rows)}
    row = z[("denoise", "nuclei")]
    assert row["n_plates"] == 3  # all three layouts pooled, not scattered into singletons
    assert row["channels"] == "0,1,3"
    assert row["mean_cross_plate_cv"] > 0  # a real cross-plate CV, not nan


def test_cli_defaults_match_shared_contrast_constants():
    """The CLI defaults (7_batch_norm.bat) must equal the shared constants that
    process_and_train's --optimize-contrast (3/5) also reads, so both paths recast identically."""
    args = bn._parser().parse_args(["--project-root", "x"])
    assert args.headroom == bn.DEFAULT_HEADROOM
    assert args.out_max_percentile == bn.DEFAULT_OUT_MAX_PERCENTILE
    assert args.raw_max_mult_nuclei == bn.DEFAULT_RAW_MAX_MULT["nuclei"]
    assert args.raw_max_mult_cyto == bn.DEFAULT_RAW_MAX_MULT["cyto"]
    assert args.raw_max_mult_default == bn.DEFAULT_RAW_MAX_MULT_DEFAULT


def _write_params(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    p = tmp_path / "processing_parameters.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Parameter", "Value", "Stage", "Description"])
        for k, v in rows:
            w.writerow([k, v, "denoise", ""])
    return p


def test_read_denoise_method_returns_value(tmp_path):
    p = _write_params(tmp_path, [("denoise_method", "Constant (self-calibrated)")])
    assert bn.read_denoise_method(p) == "Constant (self-calibrated)"


def test_read_denoise_method_missing_returns_empty(tmp_path):
    p = _write_params(tmp_path, [("nuclei_channel_index", "0")])
    assert bn.read_denoise_method(p) == ""
