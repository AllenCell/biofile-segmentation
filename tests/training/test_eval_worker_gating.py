"""Volumetric GPU eval must run in a worker subprocess on ONE GPU as well as several.

``_volumetric_eval`` used to gate the worker path on ``len(devices) > 1``. A
single-GPU workstation therefore fell through to the in-process path, which runs
inside an interpreter that has already imported CuPy (``bfs2.training`` pulls in
the preprocessing chain). On Windows + Blackwell that poisons PyTorch's cuBLAS —
the documented ``bfs train`` failure — and the eval falls off the GPU entirely.

Measured on a 305x994x916 stack before the fix: ~22 min with the GPU at 0%
utilisation, versus GPU-resident execution (99% util) through a worker.
``eval_worker`` is CuPy-free and warms cuBLAS first, which is what makes it safe.
"""

from __future__ import annotations

import pytest

from bfs2.training.trainer import use_eval_workers


@pytest.mark.unit
@pytest.mark.parametrize(
    ("devices", "expected", "why"),
    [
        ([0], True, "a single-GPU workstation must still use the CuPy-free worker"),
        ([1], True, "device id is irrelevant; any GPU needs the worker"),
        ([0, 1], True, "the multi-GPU case was always correct"),
        ([], False, "no GPU requested means CPU, which needs no worker"),
    ],
)
def test_gpu_eval_uses_a_worker_for_one_or_more_devices(devices, expected, why):
    """Test the gate that decides between worker subprocesses and in-process eval."""
    assert use_eval_workers(devices) is expected, why
