"""TensorRT export precision: fp16 with fp32 islands, an exact dino layout on request, fp32 source weights.

Measured on the H2B Figure 2 models against eager fp32 (see trt_compile): an fp16 SAM neck
LayerNorm2d overflowed on TensorRT 11.1 and 11.4 alike (66 nuclei where fp32 finds 9; 118 where it
finds 20), an fp16 GELU and attention softmax biased cellprob, a dino fp16 engine still shifts 1-2
borderline nuclei on dim raw stacks, which only an fp32 graph with fp16 attention matmuls removes,
and an engine exported from a bf16-loaded net carried bf16-rounded weights. No GPU or tensorrt is
needed here.
"""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bfs2.segmentation import trt_compile  # noqa: E402


class LayerNorm2d(nn.Module):
    """segment_anything.modeling.common.LayerNorm2d, verbatim."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


LayerNorm2d.__module__ = "segment_anything.modeling.common"


class _OtherLayerNorm2d(LayerNorm2d):
    """Same name, another library: not SAM's layer, so it must be left alone."""


_OtherLayerNorm2d.__name__ = "LayerNorm2d"
_OtherLayerNorm2d.__module__ = "timm.layers.norm"


def _neck_input() -> torch.Tensor:
    """A 4-channel token whose deviation from the channel mean squares past fp16's 65504 (434^2)."""
    x = torch.zeros(1, 4, 2, 2)
    x[0, :, 0, 0] = torch.tensor([434.0, -434.0, 10.0, -10.0])
    x[0, :, 1, 1] = torch.tensor([1.0, -1.0, 0.5, -0.5])
    return x


@pytest.mark.unit
def test_layernorm2d_overflows_in_fp16_and_the_export_patch_computes_it_in_fp32():
    """Test that an fp16 LayerNorm2d collapses an overflowing token and the patched one matches fp32."""
    ln = LayerNorm2d(4)
    with torch.no_grad():
        ln.bias.copy_(torch.tensor([0.5, -0.5, 0.25, -0.25]))
    x = _neck_input()
    expected = ln(x)
    half = copy.deepcopy(ln).half()

    broken = half(x.half())
    assert torch.equal(broken[0, :, 0, 0].float(), ln.bias.detach()), "the fp16 token collapses to the bias"

    assert trt_compile._keep_layernorm2d_in_fp32(half) == 1
    fixed = half(x.half())
    assert fixed.dtype == torch.float16
    assert torch.allclose(fixed.float(), expected, atol=2e-3)


@pytest.mark.unit
def test_layernorm2d_patch_follows_a_deepcopy_and_skips_other_libraries():
    """Test that a copied patched net reads its own weights and a non-SAM LayerNorm2d is untouched."""
    net = nn.Sequential(LayerNorm2d(4), _OtherLayerNorm2d(4))
    assert trt_compile._keep_layernorm2d_in_fp32(net) == 1
    assert "forward" in vars(net[0]) and "forward" not in vars(net[1])

    clone = copy.deepcopy(net)
    with torch.no_grad():
        clone[0].weight.mul_(2.0)
    x = _neck_input()
    assert torch.allclose(clone[0](x), 2.0 * net[0](x))


class _IslandNet(nn.Module):
    """Every op class an fp16 Cellpose 4 engine keeps in fp32, plus a plain matmul."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.neck_norm = LayerNorm2d(8)
        self.gelu = nn.GELU()

    def forward(self, x):
        b = x.shape[0]
        t = self.proj(x.reshape(b, 1, 8, 8).flatten(2).transpose(1, 2).reshape(b, 8, 8))
        t = self.gelu(self.norm(t))
        q = t.reshape(b, 2, 8, 4)
        attn = F.scaled_dot_product_attention(q, q, q).reshape(b, 8, 8)
        sam_attn = (t @ t.transpose(-2, -1)).softmax(dim=-1) @ t
        y = self.neck_norm((attn + sam_attn).transpose(1, 2).reshape(b, 8, 8, 1))
        y = y.reshape(b, 1, 8, 8)
        return y, y.mean(dim=(1, 2, 3)).unsqueeze(1)


@pytest.mark.unit
def test_fp16_export_keeps_norms_softmax_and_gelu_in_fp32_inside_the_graph(tmp_path: Path):
    """Test that the fp16 graph computes every LayerNorm, Softmax, GELU and SAM norm Pow in fp32."""
    onnx = pytest.importorskip("onnx")
    path = tmp_path / "net.onnx"
    trt_compile._export_onnx(
        _IslandNet(), path, batch_size=1, bsize=8, device=torch.device("cpu"), dtype=torch.float16, in_channels=1
    )
    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path))).graph
    declared = {i.name: i.data_type for i in graph.initializer}
    declared.update({v.name: v.type.tensor_type.elem_type for v in [*graph.input, *graph.value_info]})
    types_in: dict[str, set[int]] = {}
    for node in graph.node:
        if node.input:
            types_in.setdefault(node.op_type, set()).add(declared.get(node.input[0], -1))
    tp = onnx.TensorProto

    assert graph.input[0].type.tensor_type.elem_type == tp.FLOAT16
    for op in ("LayerNormalization", "Softmax", "Pow", "Sqrt"):
        assert types_in[op] == {tp.FLOAT}, f"{op} runs on {types_in[op]}"
    gelu = types_in.get("Gelu") or types_in.get("Erf")
    assert gelu == {tp.FLOAT}, f"GELU runs on {gelu}"
    assert types_in["MatMul"] == {tp.FLOAT16}, "matmuls stay in the engine dtype"


class _AttentionNet(nn.Module):
    """A Linear, an F.scaled_dot_product_attention (dino) and an explicit SAM-style attention."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        b = x.shape[0]
        t = self.proj(x.reshape(b, 8, 8))
        q = t.reshape(b, 2, 8, 4)
        attn = F.scaled_dot_product_attention(q, q, q).reshape(b, 8, 8)
        sam_attn = (t @ t.transpose(-2, -1)).softmax(dim=-1) @ t
        y = (attn + sam_attn).reshape(b, 1, 8, 8)
        return y, y.mean(dim=(1, 2, 3)).unsqueeze(1)


@pytest.mark.unit
def test_exact_export_keeps_only_the_attention_matmuls_in_fp16(tmp_path: Path):
    """Test the exact dino layout: an fp32 graph whose fp16 ops are the attention matmuls, softmax fp32."""
    onnx = pytest.importorskip("onnx")
    path = tmp_path / "net.onnx"
    trt_compile._export_onnx(
        _AttentionNet(),
        path,
        batch_size=1,
        bsize=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        in_channels=1,
        attention_matmul_dtype=torch.float16,
    )
    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path))).graph
    declared = {i.name: i.data_type for i in graph.initializer}
    declared.update({v.name: v.type.tensor_type.elem_type for v in [*graph.input, *graph.value_info]})
    tp = onnx.TensorProto
    matmul_in = [declared.get(n.input[0], -1) for n in graph.node if n.op_type == "MatMul"]
    softmax_in = {declared.get(n.input[0], -1) for n in graph.node if n.op_type == "Softmax"}

    assert graph.input[0].type.tensor_type.elem_type == tp.FLOAT
    assert matmul_in.count(tp.FLOAT16) == 2, "the two scaled_dot_product_attention matmuls run in fp16"
    assert matmul_in.count(tp.FLOAT) >= 1, "the Linear and the explicit SAM-style attention stay fp32"
    assert softmax_in == {tp.FLOAT}


@pytest.mark.unit
def test_attention_softmax_mode_matches_the_fused_op_and_falls_back_for_masks():
    """Test that the traced attention equals SDPA, also with fp16 matmuls, and a masked call runs in fp32."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))
    mask = torch.rand(5, 5) > 0.3

    with trt_compile._Fp32AttentionSoftmax():
        plain = F.scaled_dot_product_attention(q, k, v)
        scaled = F.scaled_dot_product_attention(q, k, v, scale=0.3)
    with trt_compile._Fp32AttentionSoftmax(torch.float16):
        fp16_matmuls = F.scaled_dot_product_attention(q, k, v)
        masked = F.scaled_dot_product_attention(q.half(), k.half(), v.half(), attn_mask=mask)

    reference = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(plain, reference, atol=1e-5)
    assert torch.allclose(scaled, F.scaled_dot_product_attention(q, k, v, scale=0.3), atol=1e-5)
    assert fp16_matmuls.dtype == torch.float32 and torch.allclose(fp16_matmuls, reference, atol=1e-2)
    assert masked.dtype == torch.float16
    masked_ref = F.scaled_dot_product_attention(q.half().float(), k.half().float(), v.half().float(), attn_mask=mask)
    assert torch.allclose(masked.float(), masked_ref, atol=1e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("bf16", "exact", "expected"),
    [
        (False, False, (torch.float16, None)),
        (False, True, (torch.float32, torch.float16)),
        (True, False, (torch.bfloat16, None)),
    ],
)
def test_export_and_build_exports_the_engine_layout(tmp_path, monkeypatch, bf16, exact, expected):
    """Test that the default export is fp16 (no autocast) and exact is fp32 with fp16 attention."""
    seen = []

    def fake_export(net, onnx_path, batch_size, bsize, device, dtype, in_channels=3, attention_matmul_dtype=None):
        assert not (torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"))
        seen.append((dtype, attention_matmul_dtype))

    monkeypatch.setattr(trt_compile, "_export_onnx", fake_export)
    monkeypatch.setattr(trt_compile, "_build_trt_engine", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(trt_compile, "_free_vram_mb", lambda device_id: None)

    trt_compile._export_and_build(
        nn.Linear(1, 1), tmp_path, 4, 256, "m", 1, torch.device("cuda", 0), bf16=bf16, exact=exact
    )

    assert seen == [expected]


@pytest.mark.unit
def test_plan_filename_keeps_fast_and_exact_engines_apart():
    """Test that an exact engine never shares a cached plan with the fast one of the same model."""
    fast = trt_compile._plan_filename(32, 384, False, "m", 1)
    exact = trt_compile._plan_filename(32, 384, False, "m", 1, exact=True)

    assert fast.endswith(f"_fp16_v{trt_compile.TRT_ENGINE_VERSION}.plan")
    assert exact.endswith(f"_exact_v{trt_compile.TRT_ENGINE_VERSION}.plan")
    assert fast != exact


class _CheckpointNet(nn.Module):
    """Cellpose 4 net surface: a `dtype` property that casts, and load_model from an fp32 file."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self._dtype = torch.float32

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, value):
        if self._dtype != value:
            self.to(value)
            self._dtype = value

    def load_model(self, path, device):
        self.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        if self.dtype != torch.float32:
            self.to(self.dtype)

    def forward(self, x):
        return self.lin(x), x.mean(1, keepdim=True)


@pytest.fixture
def compile_harness(monkeypatch, tmp_path: Path):
    """compile_model_trt with export, build and engine faked; returns the recorded calls."""
    calls: dict[str, list] = {"export": [], "plans": []}
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "11.4.0.106"

    def fake_export(net, onnx_path, batch_size, bsize, device, dtype, in_channels=3, attention_matmul_dtype=None):
        calls["export"].append((dtype, attention_matmul_dtype, net.lin.weight.detach().clone()))
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        onnx_path.write_bytes(b"onnx")

    def fake_build(onnx_path, plan_path, batch_size, bsize, vram_mb=12000):
        calls["plans"].append(plan_path.name)
        plan_path.write_bytes(b"plan")

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(trt_compile, "_free_vram_mb", lambda device_id: None)
    monkeypatch.setattr(trt_compile, "_export_onnx", fake_export)
    monkeypatch.setattr(trt_compile, "_build_trt_engine", fake_build)
    monkeypatch.setattr(trt_compile, "TRTEngineModule", lambda plan, device: types.SimpleNamespace(dtype=torch.float16))
    return calls


def _model(tmp_path: Path, backbone: str, bf16: bool = False):
    torch.manual_seed(0)
    net = _CheckpointNet()
    with torch.no_grad():
        net.lin.weight.add_(1e-3)  # values bf16 cannot hold exactly
    ckpt = tmp_path / f"{backbone}.pt"
    torch.save(net.state_dict(), ckpt)
    exact = net.lin.weight.detach().clone()
    if bf16:
        net.dtype = torch.bfloat16  # what CellposeModel(use_bfloat16=True) does at load
    return types.SimpleNamespace(net=net, pretrained_model=str(ckpt), backbone=backbone), exact


@pytest.mark.unit
@pytest.mark.parametrize(
    ("backbone", "exact", "plan_label", "attention"),
    [
        ("dino_vitb", False, "fp16", None),
        ("dino_vitl", True, "exact", torch.float16),
        ("sam_vitl", True, "fp16", None),  # cpsam's fp16 engine with its islands matches; exact is ignored
    ],
)
def test_compile_builds_the_exact_layout_only_for_dino(
    tmp_path, compile_harness, backbone, exact, plan_label, attention
):
    """Test that exact selects the fp32-with-fp16-attention export and its own plan, for dino only."""
    calls = compile_harness
    model, _ = _model(tmp_path, backbone)

    trt_compile.compile_model_trt(model, tmp_path / "cache", batch_size=4, in_channels=1, exact=exact)

    assert [(d, a) for d, a, _ in calls["export"]] == [(torch.float32 if attention else torch.float16, attention)]
    assert calls["plans"][0].endswith(f"_{plan_label}_v{trt_compile.TRT_ENGINE_VERSION}.plan")


@pytest.mark.unit
def test_fp32_export_source_reloads_a_bf16_net_from_its_checkpoint(tmp_path: Path):
    """Test that the export source has the checkpoint's exact fp32 weights and the eager net stays bf16."""
    model, exact = _model(tmp_path, "dino_vitb", bf16=True)

    source = trt_compile._fp32_export_source(model)

    assert source is not model.net
    assert source.lin.weight.dtype == torch.float32 and source.dtype == torch.float32
    assert torch.equal(source.lin.weight, exact)
    assert not torch.equal(model.net.lin.weight.float(), exact), "bf16 rounding is what the reload undoes"
    assert model.net.lin.weight.dtype == torch.bfloat16
    fp32_model = types.SimpleNamespace(net=_CheckpointNet())
    assert trt_compile._fp32_export_source(fp32_model) is fp32_model.net


@pytest.mark.unit
def test_compile_builds_the_engine_from_fp32_weights_when_the_eager_net_is_bf16(tmp_path, compile_harness):
    """Test that seg_use_bfloat16=True no longer bakes bf16-rounded weights into the cached plan."""
    calls = compile_harness
    model, exact = _model(tmp_path, "dino_vitb", bf16=True)

    out = trt_compile.compile_model_trt(model, tmp_path / "cache", use_bfloat16=True, batch_size=4, in_channels=1)

    assert isinstance(out.net, types.SimpleNamespace)
    assert len(calls["export"]) == 1
    weights = calls["export"][0][2]
    assert weights.dtype == torch.float32 and torch.equal(weights, exact)
