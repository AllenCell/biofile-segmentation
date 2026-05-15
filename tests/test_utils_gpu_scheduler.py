"""Tests for shared GPU scheduler helpers."""

from __future__ import annotations

import pytest

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    format_gpu_runtime_summary,
    normalize_gpu_devices,
    parse_gpu_devices,
)


def test_parse_gpu_devices_variants():
    assert parse_gpu_devices(None) == []
    assert parse_gpu_devices(0) == [0]
    assert parse_gpu_devices("0,1,2") == [0, 1, 2]
    assert parse_gpu_devices("0, bad, 2") == [0, 2]
    assert parse_gpu_devices([0, "1", None, "x", 2]) == [0, 1, 2]


def test_normalize_gpu_devices():
    assert normalize_gpu_devices([], fallback=1, use_gpu=True) == [1]
    assert normalize_gpu_devices([0, 0, 1, -1], fallback=0, use_gpu=True) == [0, 1]
    assert normalize_gpu_devices([2], fallback=0, use_gpu=False) == []


def test_gpu_device_scheduler_round_robin():
    scheduler = GPUDeviceScheduler(devices=[0, 1], slots_per_device=1, use_gpu=True, label="test")

    assert scheduler.enabled is True
    assert scheduler.next_device() == 0
    assert scheduler.next_device() == 1
    assert scheduler.next_device() == 0

    summary = scheduler.summary()
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=1" in summary


def test_format_gpu_runtime_summary():
    assert format_gpu_runtime_summary(False, None, None) == "gpu=False"
    summary = format_gpu_runtime_summary(True, [0, 1], 2, auto_tune=True)
    assert "gpu=True" in summary
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=2" in summary
    assert "auto_tune=True" in summary


# ---------------------------------------------------------------------------
# Tests for autotune_gpu_slots_per_device validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_zero():
    """vram_per_slot_gb=0 should raise ValueError."""
    with pytest.raises(ValueError, match="must be a finite number > 0"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb=0)


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_negative():
    """Negative vram_per_slot_gb should raise ValueError."""
    with pytest.raises(ValueError, match="must be a finite number > 0"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb=-5.0)


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_non_numeric():
    """Non-numeric vram_per_slot_gb should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid vram_per_slot_gb"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb="not_a_number")


@pytest.mark.unit
def test_autotune_none_slots_defaults_to_one():
    """None requested_slots should default to 1 slot."""
    result = autotune_gpu_slots_per_device(None, vram_per_slot_gb=8.0)
    assert result >= 1


@pytest.mark.unit
def test_autotune_respects_worker_limit():
    """Slots should not exceed n_workers."""
    result = autotune_gpu_slots_per_device(8, n_workers=2, vram_per_slot_gb=8.0)
    assert result <= 2


@pytest.mark.unit
def test_autotune_without_cupy_returns_slots():
    """Without CuPy, should return requested slots (bounded by workers)."""
    from unittest.mock import patch

    with patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", False):
        result = autotune_gpu_slots_per_device(3, vram_per_slot_gb=8.0)
    assert result == 3


@pytest.mark.unit
def test_autotune_returns_at_least_one():
    """Result should always be >= 1."""
    result = autotune_gpu_slots_per_device(1, vram_per_slot_gb=8.0)
    assert result >= 1
