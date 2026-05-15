"""Tests that percentile_stretch preprocessing honors the multi-GPU scheduler.

The public functions in ``bfs2.segmentation.percentile_stretch`` used to hardcode
``torch.device("cuda")`` inside calls to ``cellpose.transforms.smooth_sharpen_img``,
which meant every preprocessing step routed to ``cuda:0`` regardless of the
round-robin GPU assigned by ``GPUDeviceScheduler``. These tests pin down the fix:

1. ``_resolve_torch_device`` uses an explicit ``gpu_device`` when provided.
2. Otherwise it honors ``torch.cuda.current_device()`` (what the scheduler sets
   via ``bind_gpu_device``).
3. Callers forward ``gpu_device`` down to the actual ``smooth_sharpen_img`` call.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from bfs2.segmentation.percentile_stretch import (
    _resolve_torch_device,
    normalize_then_filter,
    preprocess_flow_volume,
    preprocess_stitched_volume,
)


def _make_fake_torch() -> types.ModuleType:
    """Minimal torch stub for CI where torch is not installed."""

    class FakeDevice:
        def __init__(self, device_str: str) -> None:
            self._str = device_str

        def __str__(self) -> str:
            return self._str

        def __repr__(self) -> str:
            return f"device('{self._str}')"

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        synchronize=lambda device=None: None,
    )

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda
    fake_torch.device = FakeDevice
    return fake_torch


@pytest.fixture(autouse=True)
def _ensure_torch_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject a fake torch stub when torch is not installed (CI environment)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        fake = _make_fake_torch()
        monkeypatch.setitem(sys.modules, "torch", fake)
        monkeypatch.setitem(sys.modules, "torch.cuda", fake.cuda)


@pytest.mark.unit
class TestResolveTorchDevice:
    def test_explicit_device_wins(self):
        with patch("torch.cuda.is_available", return_value=True):
            dev = _resolve_torch_device(gpu_device=1)
        assert str(dev) == "cuda:1"

    def test_explicit_device_zero(self):
        with patch("torch.cuda.is_available", return_value=True):
            dev = _resolve_torch_device(gpu_device=0)
        assert str(dev) == "cuda:0"

    def test_none_falls_back_to_current_device(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=1),
        ):
            dev = _resolve_torch_device(gpu_device=None)
        # The scheduler binds cuda via torch.cuda.set_device, so current_device()
        # returns the scheduler's assigned GPU. We must not hardcode cuda:0.
        assert str(dev) == "cuda:1"

    def test_cpu_when_cuda_unavailable(self):
        with patch("torch.cuda.is_available", return_value=False):
            dev = _resolve_torch_device(gpu_device=1)
        assert str(dev) == "cpu"


def _install_fake_cellpose_transforms(monkeypatch, recorder: dict) -> None:
    """Inject a stand-in ``cellpose.transforms`` module that records calls."""
    fake_transforms = types.ModuleType("cellpose.transforms")

    def normalize_img(vol, **kwargs):
        return vol.astype(np.float32)

    def smooth_sharpen_img(vol, **kwargs):
        recorder["device"] = kwargs.get("device")
        recorder["called"] = True
        return vol

    fake_transforms.normalize_img = normalize_img
    fake_transforms.smooth_sharpen_img = smooth_sharpen_img

    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.transforms = fake_transforms

    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.transforms", fake_transforms)


@pytest.mark.unit
class TestDeviceThreading:
    def _fake_volume(self) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.integers(0, 10000, size=(4, 16, 16), dtype=np.uint16)

    def test_normalize_then_filter_forwards_gpu_device(self, monkeypatch):
        recorder: dict = {}
        _install_fake_cellpose_transforms(monkeypatch, recorder)

        with patch("torch.cuda.is_available", return_value=True):
            normalize_then_filter(
                self._fake_volume(),
                percentile=(1.0, 99.0),
                smooth_radius=2.0,
                gpu_device=1,
            )

        assert recorder.get("called"), "smooth_sharpen_img was not invoked"
        assert str(recorder["device"]) == "cuda:1"

    def test_preprocess_flow_volume_forwards_gpu_device(self, monkeypatch):
        recorder: dict = {}
        _install_fake_cellpose_transforms(monkeypatch, recorder)

        with patch("torch.cuda.is_available", return_value=True):
            preprocess_flow_volume(
                self._fake_volume(),
                enable=True,
                percentile=(1.0, 90.0),
                smooth_radius=2.0,
                gpu_device=1,
            )

        assert str(recorder["device"]) == "cuda:1"

    def test_preprocess_stitched_volume_forwards_gpu_device(self, monkeypatch):
        recorder: dict = {}
        _install_fake_cellpose_transforms(monkeypatch, recorder)

        with patch("torch.cuda.is_available", return_value=True):
            preprocess_stitched_volume(
                self._fake_volume(),
                enable=True,
                percentile=(1.0, 90.0),
                smooth_radius=2.0,
                gpu_device=1,
            )

        assert str(recorder["device"]) == "cuda:1"

    def test_gpu_device_none_uses_current_device(self, monkeypatch):
        """When ``gpu_device=None`` (legacy callers), we must honor the
        scheduler-bound current device, not silently default to cuda:0."""
        recorder: dict = {}
        _install_fake_cellpose_transforms(monkeypatch, recorder)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=1),
        ):
            normalize_then_filter(
                self._fake_volume(),
                percentile=(1.0, 99.0),
                smooth_radius=2.0,
                gpu_device=None,
            )

        assert str(recorder["device"]) == "cuda:1"


@pytest.mark.unit
def test_orchestrator_threads_gpu_device_to_preprocess():
    """Every ``preprocess_{flow,stitched}_volume`` call in
    ``segmentation/orchestrator.py`` must forward ``gpu_device=gpu_device``.

    This is the invariant that guarantees multi-GPU round-robin scheduling is
    honored. A grep-style check keeps future call sites honest without
    requiring the full orchestrator to be importable under test.
    """
    orchestrator_path = Path(__file__).parent.parent.parent / "bfs2" / "segmentation" / "orchestrator.py"
    source = orchestrator_path.read_text(encoding="utf-8")

    def _match_close_paren(s: str, open_idx: int) -> int:
        depth = 0
        for j in range(open_idx, len(s)):
            ch = s[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return j
        return -1

    call_sites = 0
    i = 0
    while True:
        idx = source.find("preprocess_", i)
        if idx == -1:
            break
        trailing = source[idx : idx + 32]
        if not (trailing.startswith("preprocess_flow_volume(") or trailing.startswith("preprocess_stitched_volume(")):
            i = idx + 1
            continue
        open_paren = source.find("(", idx)
        close = _match_close_paren(source, open_paren)
        assert close != -1, "unterminated preprocess_*_volume call"
        call_body = source[idx:close]
        line_no = source[:idx].count("\n") + 1
        assert "gpu_device=gpu_device" in call_body or "gpu_device=_cyto_device" in call_body, (
            f"preprocess call at orchestrator.py:{line_no} does not forward "
            f"the expected GPU binding into preprocessing"
        )
        call_sites += 1
        i = close

    assert call_sites >= 12, f"expected at least 12 preprocess call sites to audit, found {call_sites}"
