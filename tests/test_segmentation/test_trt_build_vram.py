"""The segmentation/denoise TensorRT build is sized to free VRAM and remembers a failure.

A fixed 12 GB workspace ran an 8 GB GPU out of memory mid-build (cpsam at 6.4 GB free,
cpdino at 5.5 GB), and the failed build was repeated on every run.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="trt_compile imports torch at module load")

from bfs2.segmentation import trt_compile  # noqa: E402
from bfs2.utils import trt_build_policy  # noqa: E402


def _fake_environment(monkeypatch, *, free_mb: int) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trt_compile, "_free_vram_mb", lambda _device: free_mb)
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)


def _model():
    return types.SimpleNamespace(net=torch.nn.Identity(), backbone="dinov2")


@pytest.mark.unit
def test_a_failed_build_is_recorded_and_the_next_run_skips_it(tmp_path: Path, monkeypatch):
    _fake_environment(monkeypatch, free_mb=5000)
    builds: list[bool] = []

    def failing_build(*_args, bf16, **_kw):
        builds.append(bf16)
        raise RuntimeError("TRT engine build failed (returned empty blob)")

    monkeypatch.setattr(trt_compile, "_export_and_build", failing_build)
    model = _model()
    net = model.net

    for _ in range(2):
        assert trt_compile.compile_model_trt(model, tmp_path, batch_size=8, bsize=64, in_channels=1) is model
        assert model.net is net  # left on PyTorch

    assert builds == [False]  # the second run never reached the builder
    plan = tmp_path / trt_compile._gpu_cache_subdir(0) / trt_compile._plan_filename(8, 64, False, "cpsam", 1)
    assert trt_build_policy.failed_marker_path(plan).exists()


@pytest.mark.unit
def test_a_failed_bf16_retry_is_recorded_too(tmp_path: Path, monkeypatch):
    _fake_environment(monkeypatch, free_mb=5000)
    builds: list[bool] = []

    def failing_build(*_args, bf16, **_kw):
        builds.append(bf16)
        raise RuntimeError("out of memory")

    monkeypatch.setattr(trt_compile, "_export_and_build", failing_build)
    model = _model()
    trt_compile.compile_model_trt(
        model, tmp_path, use_bfloat16=True, prefer_bf16_engine=True, batch_size=8, bsize=64, in_channels=1
    )
    trt_compile.compile_model_trt(
        model, tmp_path, use_bfloat16=True, prefer_bf16_engine=True, batch_size=8, bsize=64, in_channels=1
    )

    assert builds == [True, False]  # bf16, its fp16 retry, then nothing on the next run


@pytest.mark.unit
def test_a_successful_build_clears_an_old_failure(tmp_path: Path, monkeypatch):
    _fake_environment(monkeypatch, free_mb=9000)  # well above 1.25x the recorded failure
    plan = tmp_path / trt_compile._gpu_cache_subdir(0) / trt_compile._plan_filename(8, 64, False, "cpsam", 1)
    trt_build_policy.record_failed_build(plan, 3000, 2100, RuntimeError("oom"))

    class _Engine(torch.nn.Module):
        dtype = torch.float16

    monkeypatch.setattr(trt_compile, "_export_and_build", lambda *_a, bf16, **_kw: plan)
    monkeypatch.setattr(trt_compile, "TRTEngineModule", lambda _plan, _device: _Engine())
    model = _model()

    trt_compile.compile_model_trt(model, tmp_path, batch_size=8, bsize=64, in_channels=1)

    assert isinstance(model.net, _Engine)
    assert not trt_build_policy.failed_marker_path(plan).exists()


@pytest.mark.unit
def test_the_workspace_follows_free_vram_after_the_export(tmp_path: Path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(trt_compile, "_free_vram_mb", lambda _device: 6000)
    monkeypatch.setattr(trt_compile, "_export_onnx", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(trt_compile, "_build_trt_engine", lambda onnx, plan, b, s, vram_mb: calls.append(vram_mb))

    trt_compile._export_and_build(torch.nn.Identity(), tmp_path, 8, 64, "cpdino", 1, torch.device("cpu"), bf16=False)

    assert calls == [trt_build_policy.pick_workspace_mb(6000)] == [4200]
