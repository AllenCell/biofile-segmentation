"""TensorRT 11 is strongly typed only: precision is carried by the exported ONNX dtype.

TensorRT 11 removed ``BuilderFlag.FP16/BF16``, the precision-constraint flags and
per-layer ``precision``. The old builder probed for the flags with ``getattr``, found
none, and silently built an fp32/TF32 engine. These tests use a fake ``tensorrt``
with the TensorRT 11 surface (no GPU or tensorrt in CI).
"""

from __future__ import annotations

import ctypes
import sys
import threading
import types
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bfs2.segmentation import trt_compile  # noqa: E402


def _fake_trt11(created_flags: list[int]) -> types.ModuleType:
    """A ``tensorrt`` module exposing only what TensorRT 11's bindings expose."""
    trt = types.ModuleType("tensorrt")

    class _Logger:
        WARNING = 2

        def __init__(self, level):
            self.level = level

    class _Input:
        shape = (-1, 3, 8, 8)
        name = "input"
        dtype = "DataType.HALF"

    class _Network:
        def get_input(self, index):
            return _Input()

    class _Config:
        """No set_flag: a strongly typed build must not need one."""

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
            return _Network()

        def create_builder_config(self):
            return _Config()

        def create_optimization_profile(self):
            return types.SimpleNamespace(set_shape=lambda *a: None)

        def build_serialized_network(self, network, config):
            return b"plan"

    class _Parser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            return True

    trt.Logger = _Logger
    trt.Builder = _Builder
    trt.OnnxParser = _Parser
    trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)
    # TensorRT 11: STRONGLY_TYPED (deprecated, always on) but no EXPLICIT_BATCH;
    # BuilderFlag has no FP16/BF16/INT8/precision-constraint members.
    trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(STRONGLY_TYPED=1)
    trt.BuilderFlag = types.SimpleNamespace(TF32=5, REFIT=4, ERROR_ON_TIMING_CACHE_MISS="ERROR_ON_TIMING_CACHE_MISS")
    return trt


@pytest.mark.unit
def test_build_trt_engine_creates_a_strongly_typed_network(tmp_path: Path, monkeypatch, caplog):
    """Test that the builder sets STRONGLY_TYPED and logs the graph's real input dtype."""
    created: list[int] = []
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_trt11(created))
    plan = tmp_path / "engine.plan"

    with caplog.at_level("INFO", logger=trt_compile.__name__):
        trt_compile._build_trt_engine(tmp_path / "model.onnx", plan, batch_size=4, bsize=8)

    assert created == [1 << 1]
    assert plan.read_bytes() == b"plan"
    assert "input dtype=DataType.HALF" in caplog.text


@pytest.mark.unit
def test_build_trt_engine_saves_its_timing_cache_and_a_rebuild_replays_it(tmp_path: Path, monkeypatch):
    """Test that a rebuilt engine reuses the first build's kernel choices (same output)."""
    monkeypatch.setitem(sys.modules, "tensorrt", _fake_trt11([]))
    plan = tmp_path / "engine.plan"
    trt_compile._build_trt_engine(tmp_path / "model.onnx", plan, batch_size=4, bsize=8)
    assert (tmp_path / "engine.timing").read_bytes() == b"timings"

    # The fake serializes an empty cache as b"timings", so only a replay writes these bytes back.
    (tmp_path / "engine.timing").write_bytes(b"first build")
    trt_compile._build_trt_engine(tmp_path / "model.onnx", plan, batch_size=4, bsize=8)
    assert (tmp_path / "engine.timing").read_bytes() == b"first build"


@pytest.mark.unit
def test_keep_ops_in_fp32_runs_listed_ops_in_fp32_and_returns_the_caller_dtype():
    """Test that a listed op computes in fp32 and an unlisted op is untouched."""
    torch.manual_seed(0)
    x = torch.randn(1, 2, 4, 4).to(torch.bfloat16)
    w = torch.randn(2, 1, 2, 2).to(torch.bfloat16)

    with trt_compile.KeepOpsInFp32(trt_compile.CONV_TRANSPOSE_FUNCS):
        kept = F.conv_transpose2d(x, w, stride=2)
        untouched = F.conv2d(x, w.transpose(0, 1))

    expected = F.conv_transpose2d(x.float(), w.float(), stride=2).to(torch.bfloat16)
    assert kept.dtype == torch.bfloat16
    assert torch.equal(kept, expected)
    assert torch.equal(untouched, F.conv2d(x, w.transpose(0, 1)))


@pytest.mark.unit
def test_keep_ops_in_fp32_returns_non_tensor_results_uncast():
    """Test that a listed op returning a tuple comes back as-is instead of raising on ``.to``."""
    x = torch.arange(6.0).to(torch.float16)

    with trt_compile.KeepOpsInFp32({torch.split}):
        parts = torch.split(x, 3)

    assert isinstance(parts, tuple)
    assert [p.dtype for p in parts] == [torch.float32, torch.float32]


class _DeconvNet(nn.Module):
    """Cellpose-shaped net: a functional ConvTranspose readout and a (y, style) tuple."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.W2 = nn.Parameter(torch.randn(4, 1, 2, 2), requires_grad=False)

    def forward(self, x):
        y = F.conv_transpose2d(self.conv(x), self.W2, stride=2)
        return y, y.mean(dim=(1, 2, 3)).unsqueeze(1)


def _export(tmp_path: Path, dtype: torch.dtype):
    onnx = pytest.importorskip("onnx")
    net = _DeconvNet()
    path = tmp_path / "net.onnx"
    trt_compile._export_onnx(net, path, batch_size=1, bsize=8, device=torch.device("cpu"), dtype=dtype, in_channels=1)
    return net, onnx.load(str(path)).graph, onnx.TensorProto


@pytest.mark.unit
def test_bf16_export_keeps_conv_transpose_in_fp32_inside_the_graph(tmp_path: Path):
    """Test that a bf16 graph casts around its ConvTranspose and leaves the caller's net fp32."""
    net, graph, tp = _export(tmp_path, torch.bfloat16)

    assert graph.input[0].type.tensor_type.elem_type == tp.BFLOAT16
    producers = {out: node for node in graph.node for out in node.output}
    initializers = {i.name: i.data_type for i in graph.initializer}
    deconv = next(n for n in graph.node if n.op_type == "ConvTranspose")
    cast_in = producers[deconv.input[0]]
    assert cast_in.op_type == "Cast"
    assert next(a.i for a in cast_in.attribute if a.name == "to") == tp.FLOAT
    assert initializers[deconv.input[1]] == tp.FLOAT
    assert net.W2.dtype == torch.float32 and net.conv.weight.dtype == torch.float32


@pytest.mark.unit
def test_fp16_export_carries_the_engine_precision_and_leaves_the_caller_net_alone(tmp_path: Path):
    """Test that the default engine precision is in the ONNX dtype, not a builder flag."""
    net, graph, tp = _export(tmp_path, torch.float16)

    assert graph.input[0].type.tensor_type.elem_type == tp.FLOAT16
    assert all(n.op_type != "Cast" for n in graph.node), "fp16 keeps no fp32 islands"
    assert net.conv.weight.dtype == torch.float32


class _FakeEngine(nn.Module):
    """Stand-in for TRTEngineModule; a plan holding b"stale" fails to deserialize."""

    def __init__(self, plan_path, device):
        super().__init__()
        if Path(plan_path).read_bytes() == b"stale":
            raise RuntimeError(f"Failed to deserialize TRT engine from {plan_path}")
        self.plan_path = Path(plan_path)

    @property
    def dtype(self):
        return torch.float16


@pytest.fixture
def compile_harness(monkeypatch, tmp_path: Path):
    """Run compile_model_trt with export/build/engine faked; returns the recorded calls."""
    calls: dict[str, list] = {"export": [], "build": []}
    fail_bf16 = {"on": False}

    def fake_export(net, onnx_path, batch_size, bsize, device, dtype, in_channels=3):
        calls["export"].append(dtype)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        onnx_path.write_bytes(b"onnx")

    def fake_build(onnx_path, plan_path, batch_size, bsize, vram_mb=12000):
        if fail_bf16["on"] and "_bf16_" in plan_path.name:
            raise RuntimeError("Error Code 10: Could not find any implementation")
        calls["build"].append(plan_path)
        plan_path.write_bytes(b"new")

    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trt_compile, "_export_onnx", fake_export)
    monkeypatch.setattr(trt_compile, "_build_trt_engine", fake_build)
    monkeypatch.setattr(trt_compile, "TRTEngineModule", _FakeEngine)
    model = types.SimpleNamespace(net=_DeconvNet(), backbone="sam_vitl")
    return model, calls, fail_bf16, tmp_path


@pytest.mark.unit
def test_compile_exports_fp16_when_only_bf16_fallback_is_requested(compile_harness):
    """Test that use_bfloat16 alone builds an fp16 engine, exported in fp16."""
    model, calls, _, cache = compile_harness

    out = trt_compile.compile_model_trt(model, cache, use_bfloat16=True, batch_size=4)

    assert calls["export"] == [torch.float16]
    assert isinstance(out.net, _FakeEngine)
    assert out.net.plan_path.name.endswith(f"_fp16_v{trt_compile.TRT_ENGINE_VERSION}.plan")


@pytest.mark.unit
def test_compile_retries_a_failed_bf16_build_with_an_fp16_export(compile_harness):
    """Test that the bf16 fallback re-exports in fp16 (the dtype lives in the ONNX)."""
    model, calls, fail_bf16, cache = compile_harness
    fail_bf16["on"] = True

    out = trt_compile.compile_model_trt(model, cache, use_bfloat16=True, prefer_bf16_engine=True, batch_size=4)

    assert calls["export"] == [torch.bfloat16, torch.float16]
    assert isinstance(out.net, _FakeEngine)
    assert out.net.plan_path.name.endswith(f"_fp16_v{trt_compile.TRT_ENGINE_VERSION}.plan")
    assert not list(cache.rglob("*.onnx")), "intermediate ONNX files must be cleaned up"


@pytest.mark.unit
def test_compile_rebuilds_a_cached_plan_this_tensorrt_cannot_load(compile_harness):
    """Test that a stale plan (e.g. built by TensorRT 10) is rebuilt, not a permanent fallback."""
    model, calls, _, cache = compile_harness
    plan = cache / trt_compile._gpu_cache_subdir(0) / trt_compile._plan_filename(4, 256, False, "cpsam", 3)
    plan.parent.mkdir(parents=True)
    plan.write_bytes(b"stale")

    out = trt_compile.compile_model_trt(model, cache, use_bfloat16=False, batch_size=4)

    assert calls["build"] == [plan]
    assert plan.read_bytes() == b"new"
    assert isinstance(out.net, _FakeEngine)


class _RecordingContext:
    """Fake IExecutionContext: reads the bytes the engine would see at the bound input address."""

    def __init__(self, out_shape):
        self.out_shape = out_shape
        self.input_bytes = b""

    def set_input_shape(self, name, shape):
        self.input_nbytes = 2 * int(torch.Size(shape).numel())
        return True

    def set_tensor_address(self, name, ptr):
        if name == "input":
            self.input_bytes = ctypes.string_at(ptr, self.input_nbytes)

    def get_tensor_shape(self, name):
        return self.out_shape

    def execute_async_v3(self, stream):
        return True


@pytest.mark.unit
def test_engine_forward_feeds_the_engine_dtype_and_returns_fp32(monkeypatch):
    """Test that fp32 input reaches an fp16 binding as fp16 bytes and outputs come back fp32.

    The denoise GPU tiler feeds fp32; without the cast the engine read fp32 bytes as
    fp16 and produced garbage.
    """
    mod = trt_compile.TRTEngineModule.__new__(trt_compile.TRTEngineModule)
    nn.Module.__init__(mod)
    mod._device = torch.device("cpu")
    mod._input_name = "input"
    mod._input_dtype = torch.float16
    mod._output_names = ["y", "style"]
    mod._output_dtypes = [torch.float16, torch.float16]
    mod._inference_lock = threading.Lock()
    mod._context = _RecordingContext((1, 3, 2, 2))
    mod._stream = types.SimpleNamespace(cuda_stream=0, wait_stream=lambda s: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)

    x = torch.full((1, 1, 2, 2), 1.5, dtype=torch.float32)
    y, style = mod(x)

    assert mod._context.input_bytes == torch.full((4,), 1.5, dtype=torch.float16).numpy().tobytes()
    assert y.dtype == torch.float32 and style.dtype == torch.float32


@pytest.mark.unit
def test_engine_forward_names_a_rejected_input_shape(monkeypatch):
    """Test that a shape the engine's profile rejects raises with that shape.

    TensorRT reports a rejected shape only through set_input_shape's return value;
    ignoring it left the output dims at -1 and the run died on "Trying to create
    tensor with negative dimension -1: [-1, 3, 256, 256]".
    """
    mod = trt_compile.TRTEngineModule.__new__(trt_compile.TRTEngineModule)
    nn.Module.__init__(mod)
    mod._device = torch.device("cpu")
    mod._input_name = "input"
    mod._input_dtype = torch.float16
    mod._output_names = ["y", "style"]
    mod._output_dtypes = [torch.float16, torch.float16]
    mod._inference_lock = threading.Lock()
    mod._context = types.SimpleNamespace(set_input_shape=lambda name, shape: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)

    with pytest.raises(RuntimeError, match=r"rejected input shape \(4, 2, 8, 8\)"):
        mod(torch.zeros(4, 2, 8, 8))


class _ExportOnlyNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone


@pytest.mark.unit
@pytest.mark.parametrize(
    ("backbone", "bf16", "expected"),
    [
        ("sam_vitl", False, (torch.float32, torch.float16)),
        ("dino_vitl", False, (torch.float16, None)),
        ("sam_vitl", True, (torch.bfloat16, None)),
    ],
)
def test_export_and_build_exports_cpsam_fp16_under_autocast(tmp_path, monkeypatch, backbone, bf16, expected):
    """Test that a cpsam fp16 engine is exported as an fp32 graph under fp16 autocast.

    An all-fp16 cpsam engine flipped the cellprob sign on 3.5% of pixels against eager
    fp32 (masks at mean IoU 0.83-0.89); the autocast export kept that to 0.020%.
    cpdino and bf16 engines keep the plain export, which already matched eager.
    """
    seen = []

    def fake_export(net, onnx_path, batch_size, bsize, device, dtype, in_channels=3):
        autocast = torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
        seen.append((dtype, autocast))

    monkeypatch.setattr(trt_compile, "_export_onnx", fake_export)
    monkeypatch.setattr(trt_compile, "_build_trt_engine", lambda *a, **k: None)

    trt_compile._export_and_build(
        _ExportOnlyNet(backbone), tmp_path, 4, 256, "cpsam", 1, torch.device("cpu"), bf16=bf16
    )

    assert seen == [expected]
