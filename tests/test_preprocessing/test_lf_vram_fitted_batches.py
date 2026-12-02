"""Label-free GPU passes run at a batch that fits the free VRAM.

The full engine check at sliding-window batch 4 (fp32, 5.8 GB peak for the 64x160x160
nuclei net) did not fit an 8 GB GPU and took 28-70 s on every engine load; at batch 1
it takes 0.3 s with the same result.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")
nn = torch.nn

from bfs2.preprocessing import lf_trt_compile  # noqa: E402

ROI = [4, 8, 8]


class _TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 1, 1)

    def forward_single(self, x):
        return self.conv(x)


@pytest.mark.unit
@pytest.mark.parametrize(("usable_mb", "expected_batch"), [(100_000, 4), (2_000, 1)])
def test_the_volume_check_runs_at_a_batch_that_fits(monkeypatch, usable_mb, expected_batch):
    batches: list[int] = []
    real_window = lf_trt_compile._run_sliding_window_3d

    def recording_window(*args, sw_batch_size, **kwargs):
        batches.append(sw_batch_size)
        return real_window(*args, sw_batch_size=sw_batch_size, **kwargs)

    monkeypatch.setattr(lf_trt_compile, "_run_sliding_window_3d", recording_window)
    monkeypatch.setattr(lf_trt_compile, "_peak_mb", lambda fn, _device: (fn(), 1456.0))
    monkeypatch.setattr(lf_trt_compile, "_usable_vram_mb", lambda _device: usable_mb)
    model = _TinyUNet()

    ok, stats = lf_trt_compile._verify_trt_engine_3d(
        model, lf_trt_compile._DynUNetWrapper(model), ROI, torch.device("cpu"), "fp16", 0.25, 4
    )

    assert ok and "volume_max_diff" in stats
    assert batches == [expected_batch, expected_batch]  # PyTorch and TensorRT passes alike


@pytest.mark.unit
def test_peak_and_usable_memory_are_not_measured_off_cuda():
    assert lf_trt_compile._peak_mb(lambda: 7, torch.device("cpu")) == (7, None)
    assert lf_trt_compile._usable_vram_mb(torch.device("cpu")) is None


@pytest.mark.unit
def test_torch_tensorrt_workspace_follows_free_vram(tmp_path: Path, monkeypatch):
    compiled: dict = {}
    fake = types.ModuleType("torch_tensorrt")
    fake.Input = lambda **kw: kw  # type: ignore[attr-defined]
    fake.compile = lambda module, **kw: compiled.update(kw) or module  # type: ignore[attr-defined]
    fake.save = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fake)
    monkeypatch.setattr(lf_trt_compile, "_should_use_torch_tensorrt", lambda: True)
    monkeypatch.setattr(lf_trt_compile, "_free_vram_mb", lambda _d: 6000)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    module = lf_trt_compile._compile_with_torch_tensorrt(
        _TinyUNet(), tmp_path, ROI, "fp32", torch.device("cpu"), "dynunet", 1
    )

    assert module is not None
    assert compiled["workspace_size"] == 4200 << 20  # 70% of 6000 MB, not a fixed 12 GB


def _pytorch_predictor(device: str = "cuda:0", batch: int = 4):
    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

    predictor = LabelFreePredictor.__new__(LabelFreePredictor)
    predictor.device = torch.device(device)
    predictor.use_amp = False
    predictor.head_names = ["nuclei"]
    predictor.inference_args = {"roi_size": ROI, "sw_batch_size": batch, "overlap": 0.25}
    predictor._pytorch_patch_mb = None
    predictor._pytorch_batch_logged = None
    predictor.in_channels = 1
    return predictor


@pytest.mark.unit
def test_pytorch_batch_is_measured_once_and_refitted_to_free_vram_each_prediction(monkeypatch):
    predictor = _pytorch_predictor()
    probes: list[int] = []

    def fake_peak(fn, _device):
        probes.append(1)
        return None, 1456.0

    free = iter([5000, 50_000])
    monkeypatch.setattr(lf_trt_compile, "_peak_mb", fake_peak)
    monkeypatch.setattr(lf_trt_compile, "_usable_vram_mb", lambda _d: next(free))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)  # no CUDA device needed
    windows: list[int] = []
    monkeypatch.setattr(
        "bfs2.preprocessing.label_free_prediction._sliding_window_inference",
        lambda inputs, predictor, run_heads, sw_batch_size, **kw: windows.append(sw_batch_size) or inputs,
    )

    for _ in range(2):
        predictor._predict_pytorch_tensor(torch.zeros(1, 1, *ROI))

    assert windows == [2, 4]  # 80% of 5000 MB holds two 1456 MB patches; later, all four fit
    assert probes == [1]  # the one-patch peak is measured once


@pytest.mark.unit
@pytest.mark.parametrize(("device", "batch"), [("cpu", 4), ("cuda:0", 1)])
def test_pytorch_batch_is_left_alone_off_cuda_or_at_one(device, batch):
    assert _pytorch_predictor(device, batch)._fit_pytorch_sw_batch() == batch


@pytest.mark.unit
def test_a_probe_that_runs_out_of_memory_falls_back_to_batch_one(monkeypatch):
    predictor = _pytorch_predictor()

    def oom(_fn, _device):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(lf_trt_compile, "_peak_mb", oom)
    monkeypatch.setattr(lf_trt_compile, "_usable_vram_mb", lambda _d: 50_000)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

    assert predictor._fit_pytorch_sw_batch() == 1
    assert predictor._fit_pytorch_sw_batch() == 1  # remembered; not probed again


@pytest.mark.unit
def test_a_bare_cuda_device_means_the_current_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert lf_trt_compile._device_index(torch.device("cuda")) == 1
    assert lf_trt_compile._device_index(torch.device("cuda:0")) == 0
