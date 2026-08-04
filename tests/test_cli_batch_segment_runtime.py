"""Segmentation runtime reuse across scenes in one `bfs batch` process.

`batch` calls `_run_batch_pipeline` once per file and `preload_segmentation_models` has
no cache of its own, so every scene paid a fresh Cellpose load + `.to(device)` (plus any
torch.compile / TensorRT build). The GUI builds the pool and scheduler ONCE for all
scenes (pages/segment.py), which is why headless was slower on the same data.

Re-running the slot autotune per file made it worse: it reads live free VRAM, and the
previous pool is still held by torch's caching allocator, so the slot count ratcheted
down as the run progressed.
"""

from __future__ import annotations

import pytest

from bfs2.cli import (
    _SEG_RUNTIME_CACHE,
    _segmentation_batch_workers,
    _segmentation_runtime_key,
    _segmentation_worker_count,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    _SEG_RUNTIME_CACHE.clear()
    yield
    _SEG_RUNTIME_CACHE.clear()


def _params(**overrides) -> dict[str, str]:
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_model_nuc": "cpsam",
        "seg_model_cyto": "cpsam",
        "seg_use_bfloat16": "True",
        "seg_compile_model": "False",
        "seg_use_tensorrt": "False",
        "seg_batch_size": "64",
    }
    params.update(overrides)
    return params


@pytest.mark.unit
def test_same_settings_produce_the_same_key():
    a = _segmentation_runtime_key(_params(), [0, 1], 2, True)
    b = _segmentation_runtime_key(_params(), [0, 1], 2, True)
    assert a == b


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"seg_model_nuc": "other_model"},
        {"seg_model_cyto": "other_model"},
        {"seg_run_nuclei": "False"},
        {"seg_run_cyto": "True"},
        {"seg_use_bfloat16": "False"},
        # preload_segmentation_models hands params to _maybe_compile_model, so a
        # TensorRT engine / compiled graph is baked into the pooled instance.
        {"seg_compile_model": "True"},
        {"seg_use_tensorrt": "True"},
        {"seg_batch_size": "32"},
    ],
)
def test_every_model_defining_param_changes_the_key(override):
    """A run whose model, precision or compilation differs must never reuse another's
    pool."""
    base = _segmentation_runtime_key(_params(), [0], 1, True)
    assert _segmentation_runtime_key(_params(**override), [0], 1, True) != base


@pytest.mark.unit
def test_devices_slots_and_gpu_flag_change_the_key():
    base = _segmentation_runtime_key(_params(), [0], 1, True)
    assert _segmentation_runtime_key(_params(), [0, 1], 1, True) != base
    assert _segmentation_runtime_key(_params(), [0], 2, True) != base
    assert _segmentation_runtime_key(_params(), [0], 1, False) != base


@pytest.mark.unit
def test_key_is_hashable_so_it_can_index_the_cache():
    key = _segmentation_runtime_key(_params(), [0, 1], 2, True)
    _SEG_RUNTIME_CACHE[key] = ("scheduler", "pool")
    assert _SEG_RUNTIME_CACHE[key] == ("scheduler", "pool")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("batch_workers", "slots", "n_gpus", "expected"),
    [
        (8, 1, 1, 1),  # capped by pool size, not by the worker request
        (8, 2, 2, 4),
        (2, 4, 2, 2),  # capped by the worker request
        (1, 1, 1, 1),
        (8, 1, 1, 1),
    ],
)
def test_worker_count_is_capped_to_total_gpu_slots(batch_workers, slots, n_gpus, expected):
    """Surplus workers block in _borrow_model_from_pool, which POLLS every 30s — so
    over-subscribing turns contention into stalls. Headless previously used a flat
    3 * n_gpus and ignored seg_batch_workers entirely."""
    assert _segmentation_worker_count(batch_workers, slots, n_gpus, use_gpu=True) == expected


@pytest.mark.unit
def test_worker_count_is_one_on_cpu():
    assert _segmentation_worker_count(8, 4, 2, use_gpu=False) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seg_batch_workers", "use_gpu", "n_gpus", "expected"),
    [
        (1, True, 2, 2),  # default on a 2-GPU box scales up
        (1, True, 1, 1),
        (4, True, 2, 4),  # an explicit choice is respected
        (1, False, 2, 1),  # CPU run
    ],
)
def test_batch_workers_auto_scales_to_the_gpu_count(seg_batch_workers, use_gpu, n_gpus, expected):
    assert _segmentation_batch_workers(seg_batch_workers, n_gpus, use_gpu) == expected
