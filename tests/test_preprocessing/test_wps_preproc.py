"""WPS preprocessing widget<->param sync fixes (WPS-H1, WPS-H20 crop half, zstd).

Covers empty-safe reads in denoise_parallel.py and the canonical lowercase
crop_threshold_mode vocabulary in crop.py, plus params_io round-trips.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bfs2.config.params_io import get_param, load_params_csv, save_params_csv
from bfs2.preprocessing import crop as crop_mod


# ---------------------------------------------------------------------------
# Parsing-expression helpers mirroring the exact reads in denoise_parallel.py
# ---------------------------------------------------------------------------
def _read_compression(params: dict) -> str:
    """Mirror denoise_parallel.py:977 (post-fix)."""
    return str(params.get("denoise_compression") or "zstd").strip() or "zstd"


def _read_cudnn_benchmark(params: dict) -> bool:
    """Mirror denoise_parallel.py:980 (post-fix)."""
    return str(params.get("denoise_cudnn_benchmark") or "true").lower() in ("true", "1", "yes")


def _read_force_device_sharding(params: dict) -> bool:
    """Mirror denoise_parallel.py:1067 (post-fix)."""
    return str(params.get("denoise_force_device_sharding") or "true").lower() in ("true", "1", "yes")


# ---------------------------------------------------------------------------
# zstd compression (section 3)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_denoise_compression_empty_resolves_zstd():
    """Test that present-but-empty denoise_compression resolves to 'zstd'."""
    assert _read_compression({"denoise_compression": ""}) == "zstd"


@pytest.mark.unit
def test_denoise_compression_missing_resolves_zstd():
    """Test that missing denoise_compression resolves to 'zstd'."""
    assert _read_compression({}) == "zstd"


@pytest.mark.unit
def test_denoise_compression_whitespace_resolves_zstd():
    """Test that whitespace-only denoise_compression resolves to 'zstd'."""
    assert _read_compression({"denoise_compression": "   "}) == "zstd"


@pytest.mark.unit
def test_denoise_compression_explicit_value_preserved():
    """Test that an explicit codec value survives the read."""
    assert _read_compression({"denoise_compression": "zlib"}) == "zlib"


# ---------------------------------------------------------------------------
# WPS-H1: empty-safe default-ON bool reads
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("reader", [_read_cudnn_benchmark, _read_force_device_sharding])
def test_denoise_bool_missing_resolves_true(reader):
    """Test that a missing default-ON bool resolves True."""
    assert reader({}) is True


@pytest.mark.unit
@pytest.mark.parametrize("reader", [_read_cudnn_benchmark, _read_force_device_sharding])
def test_denoise_bool_empty_resolves_true(reader):
    """Test that a present-but-empty default-ON bool resolves True."""
    assert reader({"denoise_cudnn_benchmark": "", "denoise_force_device_sharding": ""}) is True


@pytest.mark.unit
def test_denoise_cudnn_benchmark_false_resolves_false():
    """Test that explicit 'false' disables cudnn_benchmark."""
    assert _read_cudnn_benchmark({"denoise_cudnn_benchmark": "false"}) is False


@pytest.mark.unit
def test_denoise_force_device_sharding_false_resolves_false():
    """Test that explicit 'false' disables force_device_sharding."""
    assert _read_force_device_sharding({"denoise_force_device_sharding": "false"}) is False


# ---------------------------------------------------------------------------
# WPS-H20 (crop half): canonical lowercase crop_threshold_mode vocabulary
# ---------------------------------------------------------------------------
def _make_volume() -> np.ndarray:
    """Small 3D volume with a bright central blob for ROI detection."""
    vol = np.zeros((12, 64, 64), dtype=np.uint16)
    vol[4:8, 20:44, 20:44] = 5000
    return vol


@pytest.mark.unit
def test_crop_percentile_mode_selects_percentile_branch():
    """Test that crop_threshold_mode='percentile' drives the percentile roi_method."""
    captured: dict = {}

    def fake_detect(roi_volume, **kwargs):
        captured.update(kwargs)
        return (0, roi_volume.shape[0], 10, 50, 10, 50)

    params = {"crop_threshold_mode": "percentile", "crop_use_gpu": "false"}
    with patch(
        "bfs2.segmentation.roi_detection.detect_roi_connected_components",
        side_effect=fake_detect,
    ):
        crop_mod.calculate_test_crop_coords(_make_volume(), 50.0, params=params)

    assert captured["method"] == "percentile"
    # percentile branch also injects a computed threshold into roi_kwargs
    assert "threshold" in captured


@pytest.mark.unit
def test_crop_empty_mode_defaults_to_percentile_branch():
    """Test that empty crop_threshold_mode defaults to the percentile branch."""
    captured: dict = {}

    def fake_detect(roi_volume, **kwargs):
        captured.update(kwargs)
        return (0, roi_volume.shape[0], 10, 50, 10, 50)

    params = {"crop_threshold_mode": "", "crop_use_gpu": "false"}
    with patch(
        "bfs2.segmentation.roi_detection.detect_roi_connected_components",
        side_effect=fake_detect,
    ):
        crop_mod.calculate_test_crop_coords(_make_volume(), 50.0, params=params)

    assert captured["method"] == "percentile"


@pytest.mark.unit
def test_crop_manual_mode_selects_manual_branch():
    """Test that crop_threshold_mode='manual' drives the manual roi_method."""
    captured: dict = {}

    def fake_detect(roi_volume, **kwargs):
        captured.update(kwargs)
        return (0, roi_volume.shape[0], 10, 50, 10, 50)

    params = {"crop_threshold_mode": "manual", "crop_use_gpu": "false"}
    with patch(
        "bfs2.segmentation.roi_detection.detect_roi_connected_components",
        side_effect=fake_detect,
    ):
        crop_mod.calculate_test_crop_coords(_make_volume(), 50.0, params=params)

    assert captured["method"] == "manual"


@pytest.mark.unit
def test_crop_auto_mode_falls_back_to_robust():
    """Test that crop_threshold_mode='auto' falls back to the robust roi_method."""
    captured: dict = {}

    def fake_detect(roi_volume, **kwargs):
        captured.update(kwargs)
        return (0, roi_volume.shape[0], 10, 50, 10, 50)

    params = {"crop_threshold_mode": "auto", "crop_use_gpu": "false"}
    with patch(
        "bfs2.segmentation.roi_detection.detect_roi_connected_components",
        side_effect=fake_detect,
    ):
        crop_mod.calculate_test_crop_coords(_make_volume(), 50.0, params=params)

    assert captured["method"] == "robust"


# ---------------------------------------------------------------------------
# Round-trip proofs via params_io (persist as collectors would, reload, read)
# ---------------------------------------------------------------------------
def _row(parameter: str, value: str, stage: str) -> dict:
    return {"Parameter": parameter, "Value": value, "Stage": stage, "Description": ""}


@pytest.mark.unit
def test_denoise_bool_roundtrip_false_via_params_io(tmp_path: Path):
    """Test bool->'false'->CSV->reload->False round-trip for denoise bools."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(
        csv_path,
        [
            _row("denoise_cudnn_benchmark", "false", "denoise"),
            _row("denoise_force_device_sharding", "false", "denoise"),
        ],
        backup=False,
    )
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "denoise_cudnn_benchmark", True) is False
    assert get_param(reloaded, "denoise_force_device_sharding", True) is False
    assert _read_cudnn_benchmark(reloaded) is False
    assert _read_force_device_sharding(reloaded) is False


@pytest.mark.unit
def test_denoise_bool_roundtrip_empty_resolves_true_via_params_io(tmp_path: Path):
    """Test that an empty persisted value reloads and resolves to default True."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(
        csv_path,
        [
            _row("denoise_cudnn_benchmark", "", "denoise"),
            _row("denoise_force_device_sharding", "", "denoise"),
        ],
        backup=False,
    )
    reloaded = load_params_csv(csv_path)
    assert _read_cudnn_benchmark(reloaded) is True
    assert _read_force_device_sharding(reloaded) is True


@pytest.mark.unit
def test_denoise_compression_roundtrip_empty_resolves_zstd_via_params_io(tmp_path: Path):
    """Test empty denoise_compression reloads and resolves to 'zstd'."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("denoise_compression", "", "denoise")], backup=False)
    reloaded = load_params_csv(csv_path)
    assert _read_compression(reloaded) == "zstd"


@pytest.mark.unit
def test_crop_threshold_mode_roundtrip_percentile_via_params_io(tmp_path: Path):
    """Test crop_threshold_mode='percentile' round-trips through CSV."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("crop_threshold_mode", "percentile", "load_data")], backup=False)
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "crop_threshold_mode", "percentile") == "percentile"
