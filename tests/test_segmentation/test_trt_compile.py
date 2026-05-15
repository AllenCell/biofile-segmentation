"""Tests for TensorRT and torch.compile model optimization (mock-based, no GPU required)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bfs2.segmentation.trt_compile import (
    _gpu_cache_subdir,
    _plan_filename,
    compile_model_torch,
    compile_model_trt,
)


@pytest.mark.unit
def test_gpu_cache_subdir_format():
    """Test cache subdir encodes compute capability and GPU name."""
    mock_props = MagicMock()
    mock_props.name = "NVIDIA RTX 5090"
    mock_props.major = 12
    mock_props.minor = 0

    with patch("bfs2.segmentation.trt_compile.torch") as mock_torch:
        mock_torch.cuda.get_device_properties.return_value = mock_props
        result = _gpu_cache_subdir(0)

    assert result == "trt_engines_NVIDIA_RTX_5090_sm120"


@pytest.mark.unit
def test_gpu_cache_subdir_fallback():
    """Test fallback when CUDA properties unavailable."""
    with patch("bfs2.segmentation.trt_compile.torch") as mock_torch:
        mock_torch.cuda.get_device_properties.side_effect = RuntimeError("no GPU")
        result = _gpu_cache_subdir(0)

    assert result == "trt_engines_unknown"


@pytest.mark.unit
def test_plan_filename_bf16():
    """Test .plan filename with bf16 precision."""
    result = _plan_filename(batch_size=64, bsize=256, use_bfloat16=True, model_name="cpsam")
    assert result == "cpsam_b64_256x256_bf16.plan"


@pytest.mark.unit
def test_plan_filename_fp16():
    """Test .plan filename with fp16 precision."""
    result = _plan_filename(batch_size=32, bsize=512, use_bfloat16=False, model_name="cyto3")
    assert result == "cyto3_b32_512x512_fp16.plan"


@pytest.mark.unit
def test_compile_model_trt_no_tensorrt(tmp_path):
    """Test graceful fallback when tensorrt package not installed."""
    model = MagicMock()
    model.net = MagicMock()

    with (
        patch.dict("sys.modules", {"tensorrt": None}),
        patch("builtins.__import__", side_effect=ImportError("No module named 'tensorrt'")),
    ):
        result = compile_model_trt(model, cache_dir=tmp_path)

    # Model returned unchanged
    assert result is model


@pytest.mark.unit
def test_compile_model_trt_no_cuda(tmp_path):
    """Test fallback when CUDA is not available."""
    model = MagicMock()
    model.net = MagicMock()

    with patch("bfs2.segmentation.trt_compile.torch") as mock_torch:
        # tensorrt import succeeds
        mock_torch.cuda.is_available.return_value = False
        result = compile_model_trt(model, cache_dir=tmp_path)

    assert result is model


@pytest.mark.unit
def test_compile_model_trt_no_net_attr(tmp_path):
    """Test warning when model lacks .net attribute."""
    model = MagicMock(spec=[])  # No attributes at all

    result = compile_model_trt(model, cache_dir=tmp_path)
    assert result is model


@pytest.mark.unit
def test_compile_model_torch_success():
    """Test torch.compile wrapper with mock model."""
    model = MagicMock()
    original_net = MagicMock()
    model.net = original_net

    compiled_net = MagicMock()
    with (
        patch("bfs2.segmentation.trt_compile._HAVE_TORCH", True),
        patch("bfs2.segmentation.trt_compile.torch") as mock_torch,
    ):
        mock_torch.compile.return_value = compiled_net
        result = compile_model_torch(model)

    assert result is model
    mock_torch.compile.assert_called_once_with(original_net, mode="max-autotune")
    assert model.net == compiled_net


@pytest.mark.unit
def test_compile_model_torch_no_net():
    """Test torch.compile warning for missing .net attribute."""
    model = MagicMock(spec=[])  # No .net attribute

    result = compile_model_torch(model)
    assert result is model
