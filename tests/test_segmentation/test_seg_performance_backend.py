"""Segmentation timings are attributed to the backend the models RAN, not the one requested.

TensorRT is on by default, so a CPU run -- or any run whose engine failed to build and fell
back to PyTorch -- still requested it. The performance record took its ``backend`` from that
request, so PyTorch timings were filed under TensorRT.
"""

from __future__ import annotations

import contextlib
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest


class TRTEngineModule:
    """Stand-in carrying the real engine module's class name (trt_compile.TRTEngineModule)."""


def _pool(*nets):
    q: Queue = Queue()
    for net in nets:
        q.put(SimpleNamespace(net=net))
    return {-1: q}


@pytest.mark.unit
def test_pools_report_the_backend_their_models_run():
    from bfs2.segmentation.orchestrator import _pools_backend

    assert _pools_backend(_pool(TRTEngineModule()), _pool(TRTEngineModule())) == "tensorrt"
    assert _pools_backend(_pool(object()), {}) == "pytorch"
    assert _pools_backend(_pool(TRTEngineModule(), object())) == "mixed"
    assert _pools_backend(None, None) == "unknown"


@pytest.mark.unit
def test_a_pytorch_run_that_requested_tensorrt_is_recorded_as_pytorch(tmp_path):
    """The scene path's record: backend = what ran, requested_backend = what was asked."""
    import bfs2.segmentation.orchestrator as orch

    input_base = tmp_path / "preprocessed" / "Denoised"
    (input_base / "plate_S0").mkdir(parents=True)
    records: list[tuple[str, dict]] = []

    @contextlib.contextmanager
    def recording_timer(operation, **metadata):
        records.append((operation, metadata))
        yield SimpleNamespace(metadata=metadata)

    params = {
        "seg_use_gpu": "False",
        "seg_use_tensorrt": "True",  # the default: asked for, never built on the CPU
        "seg_nuclei_method": "3d_flows",
        "project_root": str(tmp_path),
    }
    with (
        patch.object(orch, "preload_segmentation_models", return_value=(_pool(object()), {})),
        patch.object(orch, "run_segmentation_batch", return_value=1),
        patch.object(orch, "performance_timer", recording_timer),
    ):
        orch.segment_batch_from_csv(
            pd.DataFrame({"path": [str(tmp_path / "plate.nd2")], "valid": [True]}),
            output_base_dir=tmp_path / "segmented" / "out",
            input_base_dir=input_base,
            params=params,
        )

    scene_records = [meta for op, meta in records if op == "segmentation_all_scenes"]
    assert scene_records, records
    assert scene_records[0]["backend"] == "pytorch"
    assert scene_records[0]["requested_backend"] == "tensorrt"
