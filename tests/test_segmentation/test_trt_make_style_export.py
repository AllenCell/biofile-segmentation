"""Tests for the export-friendly make_style used during ONNX/TensorRT export."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch", reason="trt_compile imports torch at module load")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from bfs2.segmentation import trt_compile  # noqa: E402
from bfs2.segmentation.trt_compile import (  # noqa: E402
    _copy_cellpose_runtime_attrs,
    _export_friendly_make_style,
    _export_onnx,
    _network_creation_flags,
    _set_precision_flag,
)


class _FlagEnum:
    """Stand-in for trt.NetworkDefinitionCreationFlag with EXPLICIT_BATCH."""

    EXPLICIT_BATCH = 0


class _TrtWithExplicitBatch:
    NetworkDefinitionCreationFlag = _FlagEnum


class _FlagEnumNoBatch:
    """TensorRT 10+ enum: EXPLICIT_BATCH was removed."""


class _TrtWithoutExplicitBatch:
    NetworkDefinitionCreationFlag = _FlagEnumNoBatch


@pytest.mark.unit
def test_network_creation_flags_sets_explicit_batch_on_old_trt():
    """On TRT <10 (EXPLICIT_BATCH present), the flag bit must be set."""
    assert _network_creation_flags(_TrtWithExplicitBatch) == (1 << 0)


@pytest.mark.unit
def test_network_creation_flags_zero_on_trt10_plus():
    """On TRT 10+ (EXPLICIT_BATCH removed), create_network takes no flags."""
    assert _network_creation_flags(_TrtWithoutExplicitBatch) == 0


class _Config:
    def __init__(self):
        self.flags: list[object] = []

    def set_flag(self, flag):
        self.flags.append(flag)


class _BuilderFlagWithBF16:
    BF16 = "BF16"
    FP16 = "FP16"


class _TrtWithBF16:
    BuilderFlag = _BuilderFlagWithBF16


class _BuilderFlagNoBF16:
    FP16 = "FP16"  # BF16 absent, FP16 present


class _TrtWithoutBF16:
    BuilderFlag = _BuilderFlagNoBF16


class _BuilderFlagNoPrecision:
    """tensorrt-cu13 11.x binding: neither BF16 nor FP16 exposed."""


class _TrtWithoutPrecisionFlags:
    BuilderFlag = _BuilderFlagNoPrecision


@pytest.mark.unit
def test_set_precision_flag_uses_bf16_when_available():
    cfg = _Config()
    assert _set_precision_flag(_TrtWithBF16, cfg, use_bfloat16=True) == "bf16"
    assert cfg.flags == ["BF16"]


@pytest.mark.unit
def test_set_precision_flag_falls_back_to_fp16_when_bf16_missing():
    """bf16 requested but the binding has no BuilderFlag.BF16 -> build FP16, don't crash."""
    cfg = _Config()
    assert _set_precision_flag(_TrtWithoutBF16, cfg, use_bfloat16=True) == "fp16"
    assert cfg.flags == ["FP16"]


@pytest.mark.unit
def test_set_precision_flag_fp16_when_not_requested():
    cfg = _Config()
    assert _set_precision_flag(_TrtWithBF16, cfg, use_bfloat16=False) == "fp16"
    assert cfg.flags == ["FP16"]


class _DstWithDeviceProperty(nn.Module):
    """Replacement module exposing a read-only `device` property (like TRTEngineModule)."""

    @property
    def device(self):
        return "cuda:0"


@pytest.mark.unit
def test_copy_cellpose_runtime_attrs_copies_nout_and_scalars():
    """Plain config attrs (nout, etc.) are copied onto the TRT replacement so
    Cellpose's run_net can read net.nout."""

    class _SrcNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.nout = 3
            self.sz = 3
            self.residual_on = True
            self.conv = nn.Conv2d(1, 1, 1)  # submodule -> must NOT be copied
            self.register_buffer("diam_mean", torch.tensor([30.0]))  # buffer -> skipped

    src = _SrcNet()
    dst = nn.Module()
    copied = _copy_cellpose_runtime_attrs(src, dst)

    assert dst.nout == 3
    assert dst.sz == 3
    assert dst.residual_on is True
    assert "nout" in copied
    # Submodule and buffer must not have been copied as plain attrs.
    assert "conv" not in copied
    assert "diam_mean" not in copied


@pytest.mark.unit
def test_copy_cellpose_runtime_attrs_skips_destination_properties():
    """A source attr that collides with a read-only property on dst is skipped
    (no AttributeError from trying to set a property without a setter)."""

    class _SrcNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.nout = 2
            self.device = "cpu"  # collides with dst's device property

    src = _SrcNet()
    dst = _DstWithDeviceProperty()
    copied = _copy_cellpose_runtime_attrs(src, dst)

    assert dst.nout == 2
    assert "nout" in copied
    assert "device" not in copied
    assert dst.device == "cuda:0"  # property intact


@pytest.mark.unit
def test_set_precision_flag_default_when_no_precision_flags():
    """Binding exposes neither BF16 nor FP16 -> build default precision, set no flag, don't crash."""
    cfg = _Config()
    assert _set_precision_flag(_TrtWithoutPrecisionFlags, cfg, use_bfloat16=True) == "default"
    assert cfg.flags == []
    # Same when bf16 not requested.
    cfg2 = _Config()
    assert _set_precision_flag(_TrtWithoutPrecisionFlags, cfg2, use_bfloat16=False) == "default"
    assert cfg2.flags == []


@pytest.mark.unit
def test_export_friendly_make_style_matches_cellpose_formula():
    """The static replacement must be numerically identical to Cellpose's
    make_style (full-extent avg_pool2d -> flatten -> L2 normalize)."""
    torch.manual_seed(0)
    x0 = torch.randn(3, 16, 7, 5)

    ref = torch.nn.functional.avg_pool2d(x0, kernel_size=(x0.shape[-2], x0.shape[-1]))
    ref = ref.flatten(start_dim=1)
    ref = ref / (torch.sum(ref**2, dim=1, keepdim=True) ** 0.5)

    out = _export_friendly_make_style(x0)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-6)


class _MakeStyleModule(nn.Module):
    """Stand-in for Cellpose's make_style submodule (dynamic kernel size)."""

    def forward(self, x0):
        return torch.nn.functional.avg_pool2d(x0, kernel_size=(x0.shape[-2], x0.shape[-1])).flatten(start_dim=1)


class _NetWithMakeStyleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)
        self.make_style = _MakeStyleModule()  # registered submodule, like Cellpose

    def forward(self, x):
        return x, self.make_style(x)


@pytest.mark.unit
def test_export_onnx_swaps_make_style_submodule_forward_and_restores(tmp_path: Path, monkeypatch):
    """When make_style is an nn.Module submodule, _export_onnx overrides its
    forward for the export and restores the class method afterward."""
    net = _NetWithMakeStyleModule()
    class_forward = _MakeStyleModule.forward
    seen: dict[str, object] = {}

    def fake_export(wrapper, dummy, path, **kwargs):
        seen["during"] = net.make_style.forward

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    _export_onnx(
        net,
        tmp_path / "model.onnx",
        batch_size=1,
        bsize=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        in_channels=1,
    )

    # During export the submodule's forward was the static helper...
    assert seen["during"] is trt_compile._export_friendly_make_style
    # ...and afterward the override is gone (class method restored).
    assert "forward" not in net.make_style.__dict__
    assert net.make_style.forward.__func__ is class_forward


@pytest.mark.unit
def test_export_onnx_swaps_make_style_method_and_restores(tmp_path: Path, monkeypatch):
    """Fallback: a plain-method make_style is swapped via the attribute and restored."""

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1)

        def make_style(self, x0):  # plain method variant
            return x0.mean()

        def forward(self, x):
            return x, x

    net = _Net()
    original_func = _Net.make_style
    seen: dict[str, object] = {}

    def fake_export(wrapper, dummy, path, **kwargs):
        seen["during"] = net.make_style

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    _export_onnx(
        net,
        tmp_path / "model.onnx",
        batch_size=1,
        bsize=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        in_channels=1,
    )

    assert seen["during"] is trt_compile._export_friendly_make_style
    assert net.make_style is not trt_compile._export_friendly_make_style
    assert getattr(net.make_style, "__func__", None) is original_func


@pytest.mark.unit
def test_export_onnx_without_make_style_does_not_crash(tmp_path: Path, monkeypatch):
    """A net lacking make_style (defensive path) still exports without error."""

    class _Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1)

        def forward(self, x):
            return x, x

    net = _Plain()
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: None)

    # Should not raise even though there is no make_style to swap.
    _export_onnx(
        net,
        tmp_path / "model.onnx",
        batch_size=1,
        bsize=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        in_channels=1,
    )
    assert not hasattr(net, "make_style")
