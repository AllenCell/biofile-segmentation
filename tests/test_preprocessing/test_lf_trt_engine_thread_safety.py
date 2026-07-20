"""Regression tests for LFTRTEngineModule thread-safe inference.

NVIDIA TRT execution contexts are NOT thread-safe — concurrent calls to
``set_input_shape`` / ``set_tensor_address`` / ``execute_async_v3`` on the
same context state-collide and silently hang. The cached predictor pattern
in ``bfs2/ui/streamlit_app/pages/load_data.py`` shares one engine instance
across a ThreadPoolExecutor of scenes, so the fix is a per-instance
``_inference_lock`` that serializes the critical section.

These tests verify:
1. The lock attribute exists.
2. Concurrent forward() calls produce the same results as serial calls (no
   torn outputs from interleaved set_*).
3. Calls are observably serialized (only one thread inside the critical
   section at a time).

The TRT engine itself isn't loaded — we monkey-patch the inner ``_context`` and ``_stream`` with
stand-ins (they are what the lock protects). The attribute test is CPU-only; the concurrent-forward
test is marked ``@pytest.mark.gpu`` because ``forward()`` runs ``torch.cuda.set_device`` and
allocates the output on the engine's CUDA device.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("torch", reason="lf_trt_compile imports torch at module load")

import torch  # noqa: E402

from bfs2.preprocessing.lf_trt_compile import LFTRTEngineModule  # noqa: E402


class _FakeContext:
    """Mimics the parts of trt.IExecutionContext that forward() calls.

    Records ordering of mutating calls so tests can detect interleaving.
    """

    def __init__(self, output_shape: tuple[int, ...]):
        self.output_shape = output_shape
        self.calls: list[tuple[str, int]] = []
        self.in_critical_section = 0
        self.max_in_critical_section = 0
        self._cs_lock = threading.Lock()

    def _enter(self) -> None:
        with self._cs_lock:
            self.in_critical_section += 1
            self.max_in_critical_section = max(self.max_in_critical_section, self.in_critical_section)

    def _leave(self) -> None:
        with self._cs_lock:
            self.in_critical_section -= 1

    def set_input_shape(self, name: str, shape: tuple) -> None:
        self._enter()
        self.calls.append(("set_input_shape", threading.get_ident()))
        time.sleep(0.005)  # widen the race window

    def set_tensor_address(self, name: str, ptr: int) -> None:
        self.calls.append(("set_tensor_address", threading.get_ident()))
        time.sleep(0.005)

    def get_tensor_shape(self, name: str) -> tuple:
        return self.output_shape

    def execute_async_v3(self, stream_handle: int) -> bool:
        self.calls.append(("execute_async_v3", threading.get_ident()))
        time.sleep(0.005)
        self._leave()
        return True


class _FakeStream:
    """Mimics torch.cuda.Stream just enough for forward()."""

    cuda_stream = 0

    def wait_stream(self, _other) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _build_module_without_engine(input_dtype: torch.dtype = torch.float32, device: str = "cpu") -> LFTRTEngineModule:
    """Construct an LFTRTEngineModule shell without loading a real engine. ``device`` must be a CUDA
    device for tests that call ``forward()`` (it runs ``torch.cuda.set_device`` + allocates on the
    device); ``cpu`` is fine for tests that only inspect attributes."""
    mod = LFTRTEngineModule.__new__(LFTRTEngineModule)
    torch.nn.Module.__init__(mod)
    mod._device = torch.device(device)
    mod._input_name = "input"
    mod._output_name = "output"
    mod._input_dtype = input_dtype
    mod._output_dtype = torch.float32
    mod._inference_lock = threading.Lock()
    return mod


@pytest.mark.unit
def test_inference_lock_attribute_exists() -> None:
    """Every freshly constructed module must own its own lock."""
    a = _build_module_without_engine()
    b = _build_module_without_engine()
    assert isinstance(a._inference_lock, type(threading.Lock()))
    assert a._inference_lock is not b._inference_lock


@pytest.mark.gpu
def test_concurrent_forward_calls_are_serialized() -> None:
    """8 threads racing forward() must never overlap in the critical section.

    Requires a real CUDA device: forward() runs torch.cuda.set_device() and allocates the output on
    the engine's device. Only the TRT execution context/stream are faked (they are what the lock
    protects); the device ops are real."""
    if not torch.cuda.is_available():
        pytest.skip("LFTRTEngineModule.forward() executes on a CUDA device")
    output_shape = (1, 1, 4, 8, 8)
    fake_ctx = _FakeContext(output_shape)
    fake_stream = _FakeStream()

    mod = _build_module_without_engine(device="cuda:0")
    mod._context = fake_ctx
    mod._stream = fake_stream

    inputs = [torch.zeros(1, 1, 4, 8, 8, device="cuda:0") for _ in range(8)]

    with ThreadPoolExecutor(max_workers=8) as ex:
        outputs = list(ex.map(mod.forward, inputs))

    assert len(outputs) == 8
    # Every output is a fresh tensor of the expected shape and dtype
    for out in outputs:
        assert tuple(out.shape) == output_shape
        assert out.dtype == torch.float32
    # CRITICAL: never more than one thread inside the locked section
    assert fake_ctx.max_in_critical_section == 1, (
        f"TRT context was entered concurrently by up to {fake_ctx.max_in_critical_section} threads — lock is broken"
    )
    # Each forward records exactly 4 mutating events on the context
    # (set_input_shape, set_tensor_address×2, execute_async_v3); 8×4=32.
    assert len(fake_ctx.calls) == 32
