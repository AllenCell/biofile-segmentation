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
)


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


@pytest.mark.unit
def test_export_friendly_make_style_does_not_overflow_in_fp16():
    """In an fp16 export, sum(style**2) over 256 channels passes fp16's max (65504) once a
    tile's mean activation reaches ~16. The norm must be computed in fp32 so a bright tile
    keeps a finite, unit-length style instead of collapsing to zeros/NaN."""
    x0 = torch.full((2, 256, 8, 8), 20.0)
    x0[1] *= 0.01  # a dim tile alongside the bright one
    ref = _export_friendly_make_style(x0)

    out = _export_friendly_make_style(x0.half())
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref, atol=1e-3)
    assert torch.allclose(out.float().norm(dim=1), torch.ones(2), atol=1e-2)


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
    forward on the exported copy and leaves the caller's net untouched."""
    net = _NetWithMakeStyleModule()
    class_forward = _MakeStyleModule.forward
    seen: dict[str, object] = {}

    def fake_export(wrapper, dummy, path, **kwargs):
        seen["during"] = wrapper.net.make_style.forward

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
        seen["during"] = wrapper.net.make_style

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
