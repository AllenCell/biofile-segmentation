"""Tests for shared GPU scheduler helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    format_gpu_runtime_summary,
    normalize_gpu_devices,
    parse_gpu_devices,
    resolve_gpu_devices,
)


@pytest.mark.unit
def test_parse_gpu_devices_variants():
    assert parse_gpu_devices(None) == []
    assert parse_gpu_devices(0) == [0]
    assert parse_gpu_devices("0,1,2") == [0, 1, 2]
    assert parse_gpu_devices("0, bad, 2") == [0, 2]
    assert parse_gpu_devices([0, "1", None, "x", 2]) == [0, 1, 2]


@pytest.mark.unit
def test_normalize_gpu_devices():
    assert normalize_gpu_devices([], fallback=1, use_gpu=True) == [1]
    assert normalize_gpu_devices([0, 0, 1, -1], fallback=0, use_gpu=True) == [0, 1]
    assert normalize_gpu_devices([2], fallback=0, use_gpu=False) == []


@pytest.mark.unit
def test_gpu_device_scheduler_round_robin():
    scheduler = GPUDeviceScheduler(devices=[0, 1], slots_per_device=1, use_gpu=True, label="test")

    assert scheduler.enabled is True
    assert scheduler.next_device() == 0
    assert scheduler.next_device() == 1
    assert scheduler.next_device() == 0

    summary = scheduler.summary()
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=1" in summary


@pytest.mark.unit
def test_format_gpu_runtime_summary():
    assert format_gpu_runtime_summary(False, None, None) == "gpu=False"
    summary = format_gpu_runtime_summary(True, [0, 1], 2, auto_tune=True)
    assert "gpu=True" in summary
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=2" in summary
    assert "auto_tune=True" in summary


# --- New multi-GPU scheduling tests ---


@pytest.mark.unit
def test_scheduler_multi_device_round_robin():
    """Round-robin across 3+ devices cycles correctly."""
    scheduler = GPUDeviceScheduler(devices=[0, 1, 2], slots_per_device=1, use_gpu=True, label="multi")

    sequence = [scheduler.next_device() for _ in range(9)]
    assert sequence == [0, 1, 2, 0, 1, 2, 0, 1, 2]


@pytest.mark.unit
def test_scheduler_slot_limiting():
    """Verify semaphore limits per-device concurrency."""
    scheduler = GPUDeviceScheduler(devices=[0], slots_per_device=2, use_gpu=True, label="slots")

    # Should have a semaphore for device 0 with value 2
    assert 0 in scheduler._semaphores
    sem = scheduler._semaphores[0]

    # Acquire both slots
    assert sem.acquire(timeout=0)
    assert sem.acquire(timeout=0)

    # Third acquire should fail (non-blocking)
    assert not sem.acquire(timeout=0)

    # Release restores a slot
    sem.release()
    assert sem.acquire(timeout=0)

    # Cleanup
    sem.release()
    sem.release()


@pytest.mark.unit
def test_resolve_gpu_devices_single():
    """Single GPU resolution with mocked availability."""
    with patch("bfs2.utils.gpu_scheduler.detect_available_gpu_count", return_value=1):
        result = resolve_gpu_devices("0", fallback=0, use_gpu=True)
    assert result == [0]


@pytest.mark.unit
def test_resolve_gpu_devices_multi():
    """Multi-GPU resolution filters invalid device IDs."""
    with patch("bfs2.utils.gpu_scheduler.detect_available_gpu_count", return_value=2):
        result = resolve_gpu_devices("0,1,5", fallback=0, use_gpu=True)
    assert result == [0, 1]  # Device 5 filtered out


@pytest.mark.unit
def test_autotune_slots_caps_by_vram():
    """Auto-tuning caps slots by free VRAM (8GB per slot)."""
    mock_cp = MagicMock()
    # 20 GB free → max 2 slots
    mock_cp.cuda.runtime.memGetInfo.return_value = (20 * 1024**3, 24 * 1024**3)

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", True),
        patch("bfs2.utils.gpu_scheduler.cp", mock_cp),
    ):
        result = autotune_gpu_slots_per_device(requested_slots=4, device=0)

    assert result == 2  # 20GB / 8GB = 2 slots


@pytest.mark.unit
def test_scheduler_disabled_when_no_gpu():
    """Scheduler returns None for next_device when GPU disabled."""
    scheduler = GPUDeviceScheduler(devices=[0, 1], slots_per_device=1, use_gpu=False, label="off")

    assert scheduler.enabled is False
    assert scheduler.next_device() is None
    assert scheduler.summary() == "GPU scheduler disabled"
