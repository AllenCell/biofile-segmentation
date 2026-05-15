"""Tests for shared GPU scheduler helpers."""

from __future__ import annotations

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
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
