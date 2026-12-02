"""Label-free TensorRT on TensorRT 11 / torch-tensorrt 2.14 (strongly typed only).

The raw builder created its network with ``EXPLICIT_BATCH`` and set
``BuilderFlag.FP16`` plus per-layer fp32 pins, none of which TensorRT 11's bindings
have, so every build raised ``AttributeError`` and label-free fell back to PyTorch.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from bfs2.preprocessing import lf_trt_compile  # noqa: E402


def _fake_trt11(created_flags: list[int]) -> types.ModuleType:
    """A ``tensorrt`` module with TensorRT 11's surface: no EXPLICIT_BATCH, no FP16 flag."""
    trt = types.ModuleType("tensorrt")

    class _Input:
        shape = (-1, 1, 4, 8, 8)
        name = "input"
        dtype = "DataType.HALF"

    class _Config:
        builder_optimization_level = 0
        timing_cache = None

        def create_timing_cache(self, data):
            return types.SimpleNamespace(serialize=lambda: data or b"timings")

        def set_timing_cache(self, cache, ignore_mismatch):
            self.timing_cache = cache
            return True

        def get_timing_cache(self):
            return self.timing_cache

        def set_flag(self, flag):
            # The only flag a build may set: strict replay of a saved timing cache.
            assert flag == "ERROR_ON_TIMING_CACHE_MISS"

        def clear_flag(self, flag):
            pass

        def set_memory_pool_limit(self, pool, size):
            pass

        def add_optimization_profile(self, profile):
            pass

    class _Builder:
        def __init__(self, logger):
            pass

        def create_network(self, flags=0):
            created_flags.append(flags)
            return types.SimpleNamespace(get_input=lambda i: _Input(), num_layers=0)

        def create_builder_config(self):
            return _Config()

        def create_optimization_profile(self):
            return types.SimpleNamespace(set_shape=lambda *a: None)

        def build_serialized_network(self, network, config):
            return b"plan"

    trt.Logger = type("Logger", (), {"WARNING": 2, "__init__": lambda self, level: None})
    trt.Builder = _Builder
    trt.OnnxParser = lambda network, logger: types.SimpleNamespace(parse_from_file=lambda p: True, num_errors=0)
    trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)
    trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(STRONGLY_TYPED=1)
    trt.BuilderFlag = types.SimpleNamespace(TF32=5, ERROR_ON_TIMING_CACHE_MISS="ERROR_ON_TIMING_CACHE_MISS")
    return trt


@pytest.mark.unit
def test_build_trt_engine_3d_creates_a_strongly_typed_network(tmp_path: Path, monkeypatch):
    """Test that the 3D builder runs on the TensorRT 11 binding surface."""
    created: list[int] = []
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_trt11(created))
    plan = tmp_path / "lf.plan"

    lf_trt_compile._build_trt_engine_3d(tmp_path / "lf.onnx", plan, [4, 8, 8], max_batch_size=2)

    assert created == [1 << 1]
    assert plan.read_bytes() == b"plan"


class _TinyUNet(nn.Module):
    """DynUNet-shaped: conv, norm, transposed-conv upsampling; exposes forward_single."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 4, 3, padding=1)
        self.norm = nn.GroupNorm(4, 4)
        self.up = nn.ConvTranspose3d(4, 1, 2, stride=2)

    def forward_single(self, x):
        return self.up(self.norm(self.conv(x)))


@pytest.mark.unit
def test_fp16_export_keeps_deconv_and_norm_in_fp32_and_leaves_the_model_alone(tmp_path: Path):
    """Test that precision lives in the ONNX graph: fp16 I/O, fp32 islands around deconv/norm."""
    onnx = pytest.importorskip("onnx")
    tp = onnx.TensorProto
    model = _TinyUNet().eval()
    path = tmp_path / "lf.onnx"

    lf_trt_compile._export_onnx_3d(model, path, [4, 8, 8], torch.device("cpu"), "fp16")

    graph = onnx.load(str(path)).graph
    producers = {out: node for node in graph.node for out in node.output}
    assert graph.input[0].type.tensor_type.elem_type == tp.FLOAT16
    assert graph.output[0].type.tensor_type.elem_type == tp.FLOAT16
    kept = [n for n in graph.node if n.op_type in ("ConvTranspose", "InstanceNormalization", "GroupNormalization")]
    assert sorted(n.op_type for n in kept) == ["ConvTranspose", "InstanceNormalization"]
    for node in kept:
        upstream = node.input[0]
        # GroupNorm exports as Cast -> Reshape -> InstanceNormalization; walk back to the Cast.
        while producers[upstream].op_type == "Reshape":
            upstream = producers[upstream].input[0]
        cast = producers[upstream]
        assert cast.op_type == "Cast" and next(a.i for a in cast.attribute if a.name == "to") == tp.FLOAT
    # The caller reuses the model for the fp32 candidate: it must not be rounded to fp16.
    assert model.conv.weight.dtype == torch.float32


@pytest.mark.unit
def test_export_rejects_an_unknown_precision(tmp_path: Path):
    """Test that a precision with no export dtype is refused with the valid choices."""
    with pytest.raises(ValueError, match="fp16"):
        lf_trt_compile._export_onnx_3d(_TinyUNet(), tmp_path / "x.onnx", [4, 8, 8], torch.device("cpu"), "int8")


_STATS = ("patch_max_diff", "patch_mean_diff", "volume_max_diff", "volume_mean_diff")


class _FakeLFEngine(nn.Module):
    """Stand-in for LFTRTEngineModule; a plan holding b"stale" fails to deserialize."""

    def __init__(self, plan_path, device):
        super().__init__()
        if Path(plan_path).read_bytes() == b"stale":
            raise RuntimeError(f"Failed to deserialize TRT engine from {plan_path}")
        self.plan_path = Path(plan_path)


@pytest.mark.unit
def test_compile_rebuilds_a_cached_plan_this_tensorrt_cannot_load(tmp_path: Path, monkeypatch):
    """Test that a stale plan (e.g. from TensorRT 10) is rebuilt instead of disabling TensorRT."""
    builds: list[Path] = []

    def fake_build(onnx_path, plan_path, roi_size, max_batch_size, vram_mb=12000):
        builds.append(plan_path)
        plan_path.write_bytes(b"new")

    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(lf_trt_compile, "_should_use_torch_tensorrt", lambda: False)
    monkeypatch.setattr(lf_trt_compile, "_prepare_model_for_export", lambda m: m)
    monkeypatch.setattr(lf_trt_compile, "_export_onnx_3d", lambda *a, **k: None)
    monkeypatch.setattr(lf_trt_compile, "_build_trt_engine_3d", fake_build)
    monkeypatch.setattr(lf_trt_compile, "LFTRTEngineModule", _FakeLFEngine)
    monkeypatch.setattr(lf_trt_compile, "_verify_trt_engine_3d", lambda *a, **k: (True, dict.fromkeys(_STATS, 0.0)))

    roi = [4, 8, 8]
    plan = tmp_path / lf_trt_compile._gpu_cache_subdir(0) / lf_trt_compile._plan_filename(roi, "fp16", "dynunet", 1)
    plan.parent.mkdir(parents=True)
    plan.write_bytes(b"stale")

    engine = lf_trt_compile.compile_lf_model_trt(_TinyUNet(), ["nuclei"], {"roi_size": roi}, tmp_path)

    assert isinstance(engine, _FakeLFEngine)
    assert builds == [plan] and plan.read_bytes() == b"new"


@pytest.mark.unit
def test_compile_falls_back_to_onnx_builder_when_torch_tensorrt_fails_to_load(tmp_path: Path, monkeypatch):
    """Test that a torch_tensorrt whose binary cannot load (OSError) falls back to the ONNX/TRT builder.

    A torch-tensorrt 2.14 left in a torch 2.15 env raises OSError (undefined symbol
    in libtorchtrt.so) on import, not ImportError.
    """
    import builtins

    builds: list[Path] = []
    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "torch_tensorrt":
            raise OSError("libtorchtrt.so: undefined symbol: _ZN3c1015report_overflowEPKc")
        return real_import(name, *args, **kwargs)

    def fake_build(onnx_path, plan_path, roi_size, max_batch_size, vram_mb=12000):
        builds.append(plan_path)
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(b"new")

    monkeypatch.delitem(sys.modules, "torch_tensorrt", raising=False)
    monkeypatch.setattr(builtins, "__import__", failing_import)
    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(lf_trt_compile, "_should_use_torch_tensorrt", lambda: True)
    monkeypatch.setattr(lf_trt_compile, "_prepare_model_for_export", lambda m: m)
    monkeypatch.setattr(lf_trt_compile, "_export_onnx_3d", lambda *a, **k: None)
    monkeypatch.setattr(lf_trt_compile, "_build_trt_engine_3d", fake_build)
    monkeypatch.setattr(lf_trt_compile, "LFTRTEngineModule", _FakeLFEngine)
    monkeypatch.setattr(lf_trt_compile, "_verify_trt_engine_3d", lambda *a, **k: (True, dict.fromkeys(_STATS, 0.0)))

    roi = [4, 8, 8]
    plan = tmp_path / lf_trt_compile._gpu_cache_subdir(0) / lf_trt_compile._plan_filename(roi, "fp16", "dynunet", 1)

    engine = lf_trt_compile.compile_lf_model_trt(_TinyUNet(), ["nuclei"], {"roi_size": roi}, tmp_path)

    assert isinstance(engine, _FakeLFEngine)
    assert builds == [plan]


@pytest.mark.unit
def test_torch_tensorrt_compile_passes_only_options_2_14_still_has(tmp_path: Path, monkeypatch):
    """Test that the Dynamo path drops options torch-tensorrt 2.14 no longer accepts.

    2.14 removed ``use_explicit_typing`` (always strongly typed) and deprecated
    ``use_python_runtime``; both land in ``**kwargs`` and are silently ignored.
    """
    seen: dict[str, object] = {}
    fake = types.ModuleType("torch_tensorrt")
    fake.Input = lambda **kw: kw

    def fake_compile(module, **kwargs):
        seen.update(kwargs)
        return module

    fake.compile = fake_compile
    fake.save = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fake)
    monkeypatch.setenv("BFS2_LF_USE_TORCH_TENSORRT", "1")
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    lf_trt_compile._compile_with_torch_tensorrt(
        _TinyUNet(), tmp_path, [4, 8, 8], "fp32", torch.device("cpu"), "dynunet", max_batch_size=1
    )

    assert seen["ir"] == "dynamo"
    assert "use_explicit_typing" not in seen
    assert "use_python_runtime" not in seen


class _InstanceNormNet(nn.Module):
    """DynUNet-shaped: conv followed by an affine InstanceNorm3d."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 4, 3, padding=1)
        self.norm = nn.InstanceNorm3d(4, affine=True)

    def forward_single(self, x):
        return self.norm(self.conv(x))


@pytest.mark.unit
def test_prepare_for_export_rewrites_instancenorm_to_an_equivalent_split_stat_norm():
    """Test that the export rewrite keeps InstanceNorm's output while replacing the module."""
    torch.manual_seed(0)
    model = _InstanceNormNet().eval()
    with torch.no_grad():
        model.norm.weight.uniform_(0.5, 1.5)
        model.norm.bias.uniform_(-0.5, 0.5)
    x = torch.randn(2, 1, 4, 8, 8) * 3 + 5

    exported = lf_trt_compile._prepare_model_for_export(model)

    assert isinstance(exported.norm, lf_trt_compile._SplitStatInstanceNorm)
    assert isinstance(model.norm, nn.InstanceNorm3d)
    with torch.no_grad():
        torch.testing.assert_close(exported.forward_single(x), model.forward_single(x), atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_split_stat_norm_applies_weight_and_bias_independently():
    """Test that an affine norm whose bias was removed still exports (scale only)."""
    torch.manual_seed(0)
    norm = nn.InstanceNorm3d(4, affine=True)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    norm.bias = None
    x = torch.randn(2, 4, 4, 8, 8)

    with torch.no_grad():
        y = lf_trt_compile._SplitStatInstanceNorm(norm)(x)

    expected = torch.nn.functional.instance_norm(x, eps=norm.eps) * norm.weight.reshape(1, -1, 1, 1, 1)
    torch.testing.assert_close(y, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_fp16_export_writes_instancenorm_statistics_as_split_fp32_reductions(tmp_path: Path):
    """Test that the exported norm is explicit fp32 ReduceMeans over chunks, not a fused norm op.

    TensorRT 11 builds an fp32 InstanceNormalization island as one slow single-pass kernel.
    """
    onnx = pytest.importorskip("onnx")
    tp = onnx.TensorProto
    path = tmp_path / "lf.onnx"

    lf_trt_compile._export_onnx_3d(
        lf_trt_compile._prepare_model_for_export(_InstanceNormNet()), path, [4, 8, 8], torch.device("cpu"), "fp16"
    )

    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path))).graph
    assert not [n for n in graph.node if n.op_type in ("InstanceNormalization", "GroupNormalization")]
    dtypes = {v.name: v.type.tensor_type.elem_type for v in graph.value_info}
    producers = {out: node for node in graph.node for out in node.output}
    reduces = [n for n in graph.node if n.op_type == "ReduceMean"]
    assert len(reduces) == 4
    assert all(dtypes[n.input[0]] == tp.FLOAT for n in reduces)
    # 4*8*8 = 256 voxels per channel, so the first stage reshapes to (n, c, 256, -1).
    reshape = producers[reduces[0].input[0]]
    shape_parts = [producers[i] for i in producers[reshape.input[1]].input]
    constants = [onnx.numpy_helper.to_array(n.attribute[0].t).tolist() for n in shape_parts if n.op_type == "Constant"]
    assert [256] in constants
