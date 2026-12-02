"""Lazy, VRAM-aware TensorRT engine builds for label-free prediction.

* ``LabelFreePredictor`` loads a cached engine at construction but defers a missing one
  to the first ``predict()`` instead of building during model load.
* A failed build is recorded, so the next call skips a rebuild that cannot succeed.

The torch-free parts (workspace sizing, the failure marker, the shared logger and the
brightfield-channel check) are tested in ``tests/test_utils/test_trt_build_policy.py``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Requires PyTorch")
nn = torch.nn

from bfs2.preprocessing import lf_trt_compile  # noqa: E402
from bfs2.utils import trt_build_policy  # noqa: E402
from bfs2.preprocessing.label_free_prediction import LabelFreePredictor  # noqa: E402

_SMALL_DYNUNET = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2],
    "kernel_size": [3, 3, 3],
    "upsample_kernel_size": [2, 2],
    "res_block": True,
}


class _TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 1, 1)

    def forward_single(self, x):
        return self.conv(x)


def _patch_compile_environment(monkeypatch, *, build) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(lf_trt_compile, "_free_vram_mb", lambda _device: 5000)
    monkeypatch.setattr(lf_trt_compile, "_should_use_torch_tensorrt", lambda: False)
    monkeypatch.setattr(lf_trt_compile, "_prepare_model_for_export", lambda m: m)
    monkeypatch.setattr(lf_trt_compile, "_export_onnx_3d", lambda *a, **k: None)
    monkeypatch.setattr(lf_trt_compile, "_build_trt_engine_3d", build)


@pytest.mark.unit
def test_build_failure_writes_a_marker_and_the_next_call_skips_the_build(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)
    builds: list[int] = []

    def failing_build(onnx_path, plan_path, roi_size, max_batch_size, vram_mb=12000):
        builds.append(vram_mb)
        raise RuntimeError("TRT engine build failed (returned empty blob)")

    _patch_compile_environment(monkeypatch, build=failing_build)
    roi = [4, 8, 8]

    first = lf_trt_compile.compile_lf_model_trt(_TinyUNet(), ["nuclei"], {"roi_size": roi}, tmp_path)
    second = lf_trt_compile.compile_lf_model_trt(_TinyUNet(), ["nuclei"], {"roi_size": roi}, tmp_path)

    assert first is None and second is None
    assert builds == [3500]  # 70% of 5000 MB free; the second call never reached the builder
    plan = tmp_path / lf_trt_compile._gpu_cache_subdir(0) / lf_trt_compile._plan_filename(roi, "fp16", "dynunet", 1)
    marker = json.loads(trt_build_policy.failed_marker_path(plan).read_text(encoding="utf-8"))
    assert marker["free_mb"] == 5000 and marker["workspace_mb"] == 3500


@pytest.mark.unit
def test_allow_build_false_loads_nothing_and_never_builds(tmp_path: Path, monkeypatch):
    def forbidden_build(*_a, **_k):
        raise AssertionError("must not build")

    _patch_compile_environment(monkeypatch, build=forbidden_build)

    engine = lf_trt_compile.compile_lf_model_trt(
        _TinyUNet(), ["nuclei"], {"roi_size": [4, 8, 8]}, tmp_path, allow_build=False
    )

    assert engine is None


# --- predictor builds lazily -----------------------------------------------------------


def _small_checkpoint(tmp_path: Path) -> Path:
    pytest.importorskip("monai")
    from monai.networks.nets.dynunet import DynUNet

    kwargs = {k: v for k, v in _SMALL_DYNUNET.items() if k != "_target_"}
    ckpt = tmp_path / "models" / "nucleus" / "epoch_090.ckpt"
    ckpt.parent.mkdir(parents=True)
    torch.save(
        {
            "state_dict": {f"backbone.{k}": v for k, v in DynUNet(**kwargs).state_dict().items()},
            "hyper_parameters": {"backbone": dict(_SMALL_DYNUNET), "inference_args": {"roi_size": [8, 16, 16]}},
        },
        str(ckpt),
    )
    return ckpt


def _keep_cuda_moves_on_cpu(monkeypatch) -> None:
    """The predictor runs TensorRT only on a CUDA device, so these tests ask for ``cuda:0``;
    redirect the model and tensor moves to the CPU so no GPU is needed."""
    for cls in (torch.nn.Module, torch.Tensor):
        original = cls.to

        def to(self, *args, _original=original, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if isinstance(target, (str, torch.device)) and torch.device(target).type == "cuda":
                return self
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "to", to)


@pytest.mark.unit
def test_predictor_defers_a_missing_engine_to_the_first_prediction(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_CACHE_DIR", raising=False)
    ckpt = _small_checkpoint(tmp_path)
    calls: list[bool] = []

    def fake_compile(**kwargs):
        calls.append(kwargs["allow_build"])
        return None

    monkeypatch.setattr(lf_trt_compile, "compile_lf_model_trt", fake_compile)
    _keep_cuda_moves_on_cpu(monkeypatch)

    predictor = LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cuda:0", backend="tensorrt", use_amp=False)
    assert calls == [False]  # loading only looked for a cached engine

    volume = np.random.default_rng(0).random((8, 16, 16)).astype(np.float32)
    predictor.predict(volume, return_float=True)
    predictor.predict(volume, return_float=True)

    assert calls == [False, True]  # built once, on the first prediction; a failure is not retried per volume


@pytest.mark.unit
def test_predictor_with_a_cached_engine_never_builds(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_CACHE_DIR", raising=False)
    ckpt = _small_checkpoint(tmp_path)
    calls: list[bool] = []

    def fake_compile(**kwargs):
        calls.append(kwargs["allow_build"])
        return lambda x: torch.zeros_like(x)

    monkeypatch.setattr(lf_trt_compile, "compile_lf_model_trt", fake_compile)
    _keep_cuda_moves_on_cpu(monkeypatch)

    predictor = LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cuda:0", backend="tensorrt", use_amp=False)
    predictor.predict(np.random.default_rng(0).random((8, 16, 16)).astype(np.float32), return_float=True)

    assert calls == [False]
