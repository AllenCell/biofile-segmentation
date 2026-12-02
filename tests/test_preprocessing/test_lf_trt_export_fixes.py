"""Label-free TensorRT export on TensorRT 11.4, and a Torch-TensorRT build that must not touch the caller's weights.

TensorRT 11.4 cannot build the fp32 ConvTranspose island inside an fp16 graph, so every fp16
label-free build failed and ran on eager AMP; >= 11.4 exports ConvTranspose in fp16. Separately,
the Torch-TensorRT path wrapped the caller's model itself and cast it to fp16, rounding its weights
for verification, the fp32 fallback and the eager predictor. No GPU or tensorrt is needed here.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bfs2.preprocessing import lf_trt_compile  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "fp32_conv_transpose"), [("11.1.0.106", True), ("11.4.0.106", False), (None, True)]
)
def test_conv_transpose_stays_fp32_only_below_tensorrt_11_4(monkeypatch, version, fp32_conv_transpose):
    """Test that the fp16 export keeps ConvTranspose fp32 for TensorRT < 11.4 (or unknown) and fp16 from 11.4."""
    fake = types.ModuleType("tensorrt")
    if version is not None:
        fake.__version__ = version
    monkeypatch.setitem(sys.modules, "tensorrt", fake)

    funcs = lf_trt_compile._fp32_export_funcs()

    assert (F.conv_transpose3d in funcs) is fp32_conv_transpose
    assert {F.group_norm, F.instance_norm, F.layer_norm} <= funcs, "norm statistics stay fp32 on every version"


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 4, 3, padding=1)

    def forward_single(self, x):
        return self.conv(x)


@pytest.mark.unit
def test_torch_tensorrt_build_leaves_the_callers_weights_untouched(tmp_path: Path, monkeypatch):
    """Test that compiling through Torch-TensorRT casts a copy, not the caller's model."""
    fake = types.ModuleType("torch_tensorrt")
    fake.Input = lambda **kw: kw
    fake.compile = lambda wrapper, **kw: wrapper
    fake.save = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fake)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(lf_trt_compile, "_free_vram_mb", lambda i: 8000, raising=False)
    monkeypatch.setattr(lf_trt_compile, "_device_index", lambda d: 0, raising=False)
    torch.manual_seed(0)
    model = _Toy().eval()
    with torch.no_grad():
        model.conv.weight[0, 0, 0, 0, 0] = 1.0001234567  # not representable in fp16
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    lf_trt_compile._compile_with_torch_tensorrt(model, tmp_path, [8, 8, 8], "fp16", torch.device("cpu"), "toy", 1)

    after = model.state_dict()
    assert all(after[k].dtype == torch.float32 and torch.equal(after[k], before[k]) for k in before)
