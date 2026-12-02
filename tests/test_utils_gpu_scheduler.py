"""Tests for shared GPU scheduler helpers."""

from __future__ import annotations

import pytest

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    cuda_visible_devices_for,
    format_gpu_runtime_summary,
    normalize_gpu_devices,
    parse_gpu_devices,
    warmup_torch_device,
)


def test_parse_gpu_devices_variants():
    assert parse_gpu_devices(None) == []
    assert parse_gpu_devices(0) == [0]
    assert parse_gpu_devices("0,1,2") == [0, 1, 2]
    assert parse_gpu_devices("0, bad, 2") == [0, 2]
    assert parse_gpu_devices([0, "1", None, "x", 2]) == [0, 1, 2]


def test_normalize_gpu_devices():
    assert normalize_gpu_devices([], fallback=1, use_gpu=True) == [1]
    assert normalize_gpu_devices([0, 0, 1, -1], fallback=0, use_gpu=True) == [0, 1]
    assert normalize_gpu_devices([2], fallback=0, use_gpu=False) == []


def test_gpu_device_scheduler_round_robin():
    scheduler = GPUDeviceScheduler(devices=[0, 1], slots_per_device=1, use_gpu=True, label="test")

    assert scheduler.enabled is True
    assert scheduler.next_device() == 0
    assert scheduler.next_device() == 1
    assert scheduler.next_device() == 0

    summary = scheduler.summary()
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=1" in summary


def test_gpu_device_scheduler_device_slots_override_slots_per_device():
    # GPU 1 loaded one of its two model copies: it may run one item at a time, GPU 0 two.
    scheduler = GPUDeviceScheduler(devices=[0, 1], slots_per_device=2, use_gpu=True, device_slots={1: 1})

    assert scheduler.total_slots == 3
    with scheduler.acquire(1):
        assert scheduler._available_slots == {0: 2, 1: 0}
    assert scheduler._available_slots == {0: 2, 1: 1}, "a release never raises a device past its own slots"
    assert GPUDeviceScheduler(devices=[0, 1], slots_per_device=2, use_gpu=True).total_slots == 4


def test_format_gpu_runtime_summary():
    assert format_gpu_runtime_summary(False, None, None) == "gpu=False"
    summary = format_gpu_runtime_summary(True, [0, 1], 2, auto_tune=True)
    assert "gpu=True" in summary
    assert "devices=[0, 1]" in summary
    assert "slots_per_device=2" in summary
    assert "auto_tune=True" in summary


# ---------------------------------------------------------------------------
# Tests for autotune_gpu_slots_per_device validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_zero():
    """vram_per_slot_gb=0 should raise ValueError."""
    with pytest.raises(ValueError, match="must be a finite number > 0"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb=0)


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_negative():
    """Negative vram_per_slot_gb should raise ValueError."""
    with pytest.raises(ValueError, match="must be a finite number > 0"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb=-5.0)


@pytest.mark.unit
def test_autotune_invalid_vram_per_slot_non_numeric():
    """Non-numeric vram_per_slot_gb should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid vram_per_slot_gb"):
        autotune_gpu_slots_per_device(1, vram_per_slot_gb="not_a_number")


@pytest.mark.unit
def test_autotune_none_slots_defaults_to_one():
    """None requested_slots should default to 1 slot."""
    result = autotune_gpu_slots_per_device(None, vram_per_slot_gb=8.0)
    assert result >= 1


@pytest.mark.unit
def test_autotune_respects_worker_limit():
    """Slots should not exceed n_workers."""
    result = autotune_gpu_slots_per_device(8, n_workers=2, vram_per_slot_gb=8.0)
    assert result <= 2


@pytest.mark.unit
def test_autotune_without_cupy_returns_slots():
    """Without CuPy, should return requested slots (bounded by workers)."""
    from unittest.mock import patch

    with patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", False):
        result = autotune_gpu_slots_per_device(3, vram_per_slot_gb=8.0)
    assert result == 3


@pytest.mark.unit
def test_autotune_returns_at_least_one():
    """Result should always be >= 1."""
    result = autotune_gpu_slots_per_device(1, vram_per_slot_gb=8.0)
    assert result >= 1


# ---------------------------------------------------------------------------
# Tests for warmup_torch_device (cuBLAS Lt initialization)
# ---------------------------------------------------------------------------


@pytest.fixture
def reset_warmed_devices():
    """Reset the module-level warmed-device cache before/after each test."""
    import bfs2.utils.gpu_scheduler as gs

    prev = set(gs._warmed_devices)
    gs._warmed_devices.clear()
    try:
        yield gs._warmed_devices
    finally:
        gs._warmed_devices.clear()
        gs._warmed_devices.update(prev)


@pytest.mark.unit
def test_warmup_torch_device_none_is_noop(reset_warmed_devices):
    """device=None must return immediately without touching torch."""
    from unittest.mock import patch

    with patch("bfs2.utils.gpu_scheduler.torch") as mock_torch:
        warmup_torch_device(None)
        mock_torch.cuda.is_available.assert_not_called()


@pytest.mark.unit
def test_warmup_torch_device_no_torch_is_noop(reset_warmed_devices):
    """Without torch installed, must no-op silently."""
    from unittest.mock import patch

    with patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", False):
        warmup_torch_device(0)
    assert 0 not in reset_warmed_devices


@pytest.mark.unit
def test_warmup_torch_device_cuda_unavailable_is_noop(reset_warmed_devices):
    """When torch reports no CUDA, must no-op and not cache the device."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0)
    assert 0 not in reset_warmed_devices
    mock_torch.matmul.assert_not_called()


@pytest.mark.unit
def test_warmup_torch_device_runs_matmul_once_per_device(reset_warmed_devices):
    """First call performs matmul; subsequent calls for the same device are cached."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_bf16_supported.return_value = False

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0)
        warmup_torch_device(0)
        warmup_torch_device(0)

    assert mock_torch.matmul.call_count == 1
    assert 0 in reset_warmed_devices


@pytest.mark.unit
def test_warmup_torch_device_bf16_matmul_when_supported(reset_warmed_devices):
    """bf16=True runs an additional matmul when hardware supports it."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_bf16_supported.return_value = True

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0, use_bfloat16=True)

    assert mock_torch.matmul.call_count == 2


@pytest.mark.unit
def test_warmup_torch_device_bf16_skipped_when_unsupported(reset_warmed_devices):
    """bf16=True but hardware unsupported: only the fp32 matmul runs."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_bf16_supported.return_value = False

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0, use_bfloat16=True)

    assert mock_torch.matmul.call_count == 1


@pytest.mark.unit
def test_warmup_torch_device_swallows_errors_and_allows_retry(reset_warmed_devices):
    """A failing matmul must not raise and must NOT mark the device warmed
    (so a later attempt can retry)."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_bf16_supported.return_value = False
    mock_torch.matmul.side_effect = RuntimeError("CUBLAS_STATUS_NOT_INITIALIZED")

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0)
        warmup_torch_device(0)

    # Exception swallowed; device NOT added to cache; second call retries.
    assert 0 not in reset_warmed_devices
    assert mock_torch.matmul.call_count == 2


@pytest.mark.unit
def test_warmup_torch_device_per_device_cache(reset_warmed_devices):
    """Different devices are warmed independently."""
    from unittest.mock import MagicMock, patch

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_bf16_supported.return_value = False

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        warmup_torch_device(0)
        warmup_torch_device(1)
        warmup_torch_device(0)  # cached
        warmup_torch_device(1)  # cached

    assert mock_torch.matmul.call_count == 2
    assert {0, 1} <= reset_warmed_devices


class _FakeDeviceProperties:
    """Mimics ``torch._C._CudaDeviceProperties``: has ``total_memory``, not ``total_mem``."""

    def __init__(self, total_memory: int) -> None:
        self.total_memory = total_memory


@pytest.mark.unit
def test_detect_gpus_torch_fallback_reports_name_and_memory():
    """The torch fallback must read ``total_memory`` (not the nonexistent ``total_mem``)."""
    from unittest.mock import MagicMock, patch

    from bfs2.utils.gpu_scheduler import detect_gpus

    mock_torch = MagicMock()
    mock_torch.cuda.device_count.return_value = 2
    mock_torch.cuda.get_device_name.side_effect = lambda i: f"RTX PRO 500{i}"
    mock_torch.cuda.get_device_properties.side_effect = lambda i: _FakeDeviceProperties(51311607808 + i)

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", False),
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        assert detect_gpus() == [
            (0, "RTX PRO 5000", 51311607808),
            (1, "RTX PRO 5001", 51311607809),
        ]


@pytest.mark.unit
def test_detect_gpus_torch_fallback_keeps_memory_when_name_lookup_fails():
    """A failing ``get_device_name`` must not discard the memory reading."""
    from unittest.mock import MagicMock, patch

    from bfs2.utils.gpu_scheduler import detect_gpus

    mock_torch = MagicMock()
    mock_torch.cuda.device_count.return_value = 1
    mock_torch.cuda.get_device_name.side_effect = RuntimeError("no name")
    mock_torch.cuda.get_device_properties.side_effect = lambda i: _FakeDeviceProperties(1024)

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", False),
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        assert detect_gpus() == [(0, "CUDA Device 0", 1024)]


@pytest.mark.unit
def test_detect_gpus_torch_fallback_keeps_name_when_properties_lookup_fails():
    """A failing ``get_device_properties`` must not discard the device name."""
    from unittest.mock import MagicMock, patch

    from bfs2.utils.gpu_scheduler import detect_gpus

    mock_torch = MagicMock()
    mock_torch.cuda.device_count.return_value = 1
    mock_torch.cuda.get_device_name.return_value = "RTX PRO 5000 Blackwell"
    mock_torch.cuda.get_device_properties.side_effect = RuntimeError("no properties")

    with (
        patch("bfs2.utils.gpu_scheduler._HAVE_CUPY", False),
        patch("bfs2.utils.gpu_scheduler._HAVE_TORCH", True),
        patch("bfs2.utils.gpu_scheduler.torch", mock_torch),
    ):
        assert detect_gpus() == [(0, "RTX PRO 5000 Blackwell", 0)]


def test_cuda_visible_devices_for_unset_device_is_none():
    assert cuda_visible_devices_for(None) is None
    assert cuda_visible_devices_for(None, "2,3") is None


@pytest.mark.parametrize("device", [1, "1", " 1 "])
def test_cuda_visible_devices_for_unrestricted_parent_is_identity(device):
    """With no inherited restriction logical and physical numbering agree."""
    assert cuda_visible_devices_for(device) == "1"


@pytest.mark.parametrize(
    ("device", "inherited", "expected"),
    [
        (0, "1", "1"),
        (0, "2,3", "2"),
        (1, "2,3", "3"),
        ("1", "2, 3", "3"),
        (1, "GPU-aaaa,GPU-bbbb", "GPU-bbbb"),
    ],
    ids=["single-gpu-parent", "first-of-two", "second-of-two", "whitespace", "uuid"],
)
def test_cuda_visible_devices_for_maps_through_the_inherited_restriction(device, inherited, expected):
    """A child's CUDA_VISIBLE_DEVICES is not relative to its parent's, so the id must be mapped."""
    assert cuda_visible_devices_for(device, inherited) == expected


@pytest.mark.parametrize(("device", "inherited"), [(1, "1"), (2, "2,3"), (-1, "2,3"), (0, "")])
def test_cuda_visible_devices_for_device_outside_the_restriction_raises(device, inherited):
    with pytest.raises(ValueError, match="not visible to this process"):
        cuda_visible_devices_for(device, inherited)
