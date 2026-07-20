"""Tests for scripts/compare_processing.py — GUI vs headless output comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import compare_processing as cp  # noqa: E402

pytestmark = pytest.mark.unit


def test_image_diff_stats_identical():
    a = np.arange(100, dtype=np.uint16).reshape(10, 10)
    s = cp.image_diff_stats(a, a.copy())
    assert s["max_abs"] == 0.0 and s["identical"] == 1.0 and s["mse"] == 0.0


def test_image_diff_stats_differs():
    a = np.zeros((4, 4), dtype=float)
    b = a.copy()
    b[0, 0] = 10.0
    s = cp.image_diff_stats(a, b)
    assert s["max_abs"] == 10.0 and s["identical"] == 0.0 and s["mse"] > 0


def test_image_diff_stats_shape_mismatch():
    s = cp.image_diff_stats(np.zeros((2, 2)), np.zeros((3, 3)))
    assert s["shape_mismatch"] == 1.0 and s["identical"] == 0.0


def test_normalize_log_line_strips_volatile():
    a = "2026-07-10T16:31:17.118780 [info] Starting: input=C:\\dev\\x\\a.nd2 analysis_id=analysis_abc run_id=run_123 (took 1.20s)"
    b = "2026-07-11T09:00:00.000000 [info] Starting: input=C:\\other\\b.nd2 analysis_id=analysis_zzz run_id=run_999 (took 5.55s)"
    assert cp.normalize_log_line(a) == cp.normalize_log_line(b)


def test_logs_equal_true_when_only_volatile_differs():
    a = ["2026-07-10T16:31:17 denoise=True z_attenuation=True", "channels_to_process = 1,2,3"]
    b = ["2026-07-11T09:00:00 denoise=True z_attenuation=True", "channels_to_process = 1,2,3"]
    eq, diffs = cp.logs_equal(a, b)
    assert eq is True and diffs == []


def test_logs_equal_false_when_params_differ():
    a = ["denoise=True", "channels_to_process = 1,2,3"]
    b = ["denoise=True", "channels_to_process = 0,1"]
    eq, diffs = cp.logs_equal(a, b)
    assert eq is False and diffs
