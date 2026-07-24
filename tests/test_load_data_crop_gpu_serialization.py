"""Crop ROI detection must never run concurrent CuPy on one shared CUDA context.

Regression guard for the `cudaErrorIllegalAddress` crash seen when cropping ~100
positions: the crop GPU sub-detectors share the process-global CuPy memory pool and
each call free_all_blocks(), so >1 worker per physical device races those frees
against in-flight kernels and poisons the context (all positions then fail).
"""

import pytest

from bfs2.ui.streamlit_app.pages.load_data import (
    _build_crop_gpu_scheduler,
    _get_effective_crop_parallel_workers,
)


class _FakeScheduler:
    def __init__(self, *, enabled: bool, total_slots: int):
        self.enabled = enabled
        self.total_slots = total_slots


@pytest.mark.unit
def test_effective_workers_gpu_off_keeps_requested():
    """CPU crop keeps full parallelism (no shared CUDA context to race)."""
    workers = _get_effective_crop_parallel_workers(4, crop_use_gpu=False, crop_gpu_scheduler=None)
    assert workers == 4


@pytest.mark.unit
def test_effective_workers_gpu_on_no_scheduler_serializes():
    """GPU crop with no scheduler falls back to serial rather than unguarded parallel."""
    workers = _get_effective_crop_parallel_workers(4, crop_use_gpu=True, crop_gpu_scheduler=None)
    assert workers == 1


@pytest.mark.unit
def test_effective_workers_gpu_on_disabled_scheduler_serializes():
    """A disabled scheduler is treated the same as no scheduler: serialize."""
    sched = _FakeScheduler(enabled=False, total_slots=4)
    workers = _get_effective_crop_parallel_workers(4, crop_use_gpu=True, crop_gpu_scheduler=sched)
    assert workers == 1


@pytest.mark.unit
def test_effective_workers_clamped_to_total_slots():
    """With an enabled scheduler, workers clamp to total GPU slots."""
    sched = _FakeScheduler(enabled=True, total_slots=2)
    workers = _get_effective_crop_parallel_workers(4, crop_use_gpu=True, crop_gpu_scheduler=sched)
    assert workers == 2


@pytest.mark.unit
def test_build_crop_gpu_scheduler_pins_one_slot_per_device():
    """Crop scheduler ignores gpu_slots_per_device and pins to 1 slot/device."""
    params = {"gpu_devices": "0", "gpu_slots_per_device": "4", "gpu_auto_tune": "true"}
    sched = _build_crop_gpu_scheduler(params, use_gpu=True)
    assert sched is not None
    assert sched.slots_per_device == 1
    # One slot per device => same-device work serializes via acquire_any().
    assert sched.total_slots == len(sched.devices)


@pytest.mark.unit
def test_build_crop_gpu_scheduler_returns_none_when_gpu_off():
    """No scheduler is built when GPU crop is disabled."""
    assert _build_crop_gpu_scheduler({}, use_gpu=False) is None
