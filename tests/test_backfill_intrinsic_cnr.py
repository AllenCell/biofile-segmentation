"""Unit tests for the intrinsic_cnr backfill helpers (scripts/backfill_intrinsic_cnr.py)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backfill_intrinsic_cnr.py"
_spec = importlib.util.spec_from_file_location("backfill_intrinsic_cnr", _SCRIPT)
bf = importlib.util.module_from_spec(_spec)
sys.modules["backfill_intrinsic_cnr"] = bf
assert _spec and _spec.loader
_spec.loader.exec_module(bf)


@pytest.mark.unit
def test_scene_extracts_bfs_token():
    """Test that the BFS scene token is extracted regardless of dataset-dir prefix."""
    assert bf.scene("Raw_Crop_3500008161_x_S0_C1_T0001") == "S0_C1_T0001"
    assert bf.scene("BROffsetCorrected_..._S12_C1_T0001") == "S12_C1_T0001"


@pytest.mark.unit
def test_scene_identity_when_no_token():
    """Test that a name without a scene token returns unchanged (no crash)."""
    assert bf.scene("plain_volume") == "plain_volume"


@pytest.mark.unit
def test_build_lut_keys_by_scene_and_label():
    """Test that the lookup is keyed by (scene, gt_label) with float CNR values."""
    rows = [
        {"volume": "Raw_Crop_x_S0_C1_T0001", "gt_label": "1", "cnr": "3.5"},
        {"volume": "Raw_Crop_x_S0_C1_T0001", "gt_label": "2", "cnr": "7.0"},
    ]
    lut = bf.build_lut(rows)
    assert lut[("S0_C1_T0001", 1)] == pytest.approx(3.5)
    assert lut[("S0_C1_T0001", 2)] == pytest.approx(7.0)


@pytest.mark.unit
def test_build_lut_skips_malformed_rows():
    """Test that rows missing cnr/label are skipped rather than raising."""
    rows = [{"volume": "x_S0_C1_T0001", "gt_label": "1", "cnr": "n/a"}, {"volume": "x_S0_C1_T0001"}]
    assert bf.build_lut(rows) == {}


@pytest.mark.unit
def test_intrinsic_cnr_for_maps_and_nans_missing():
    """Test that known objects map to their CNR and unknown ones become NaN."""
    lut = {("S0_C1_T0001", 1): 3.5, ("S0_C1_T0001", 2): 7.0}
    vols = ["BR_..._S0_C1_T0001", "BR_..._S0_C1_T0001", "BR_..._S0_C1_T0001"]
    out = bf.intrinsic_cnr_for(vols, [1, 2, 99], lut)
    assert out[0] == pytest.approx(3.5)
    assert out[1] == pytest.approx(7.0)
    assert math.isnan(out[2])  # label 99 absent -> NaN
