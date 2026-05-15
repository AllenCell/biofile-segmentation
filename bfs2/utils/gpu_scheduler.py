"""
Shared GPU scheduling helpers for BFS pipelines.

This module centralizes:
- GPU device parsing/normalization
- Lightweight auto-tuning of slots per device
- Per-device round-robin assignment
- Optional per-device concurrency semaphores
- Scoped device binding for CuPy / torch workloads
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

try:
    import cupy as cp  # type: ignore

    _HAVE_CUPY = True
except Exception:
    cp = None  # type: ignore
    _HAVE_CUPY = False

try:
    import torch  # type: ignore

    _HAVE_TORCH = True
except Exception:
    torch = None  # type: ignore
    _HAVE_TORCH = False


def parse_gpu_devices(value: Any) -> list[int]:
    """
    Parse GPU device configuration from mixed input types.

    Accepted forms:
    - ``None`` -> []
    - ``int`` -> [int]
    - ``"0,1,2"`` -> [0, 1, 2]
    - iterable of ints/strings
    """
    if value is None:
        return []

    if isinstance(value, int):
        return [int(value)]

    if isinstance(value, str):
        items = [x.strip() for x in value.split(",")]
        out: list[int] = []
        for item in items:
            if not item:
                continue
            try:
                out.append(int(item))
            except ValueError:
                continue
        return out

    out: list[int] = []
    try:
        for item in value:  # type: ignore[assignment]
            if item is None:
                continue
            try:
                out.append(int(item))
            except Exception:
                continue
    except Exception:
        return []
    return out


def detect_available_gpu_count() -> int:
    """Return detected CUDA device count (0 if unavailable)."""
    if _HAVE_CUPY:
        try:
            return int(cp.cuda.runtime.getDeviceCount())
        except Exception:
            pass
    if _HAVE_TORCH:
        try:
            return int(torch.cuda.device_count())
        except Exception:
            pass
    return 0


def detect_gpus() -> list[tuple[int, str, int]]:
    """Detect available CUDA GPUs with names and memory.

    Returns
    -------
    list of (device_id, name, total_memory_bytes)
        Empty list if no GPUs found or CuPy unavailable.
    """
    if _HAVE_CUPY:
        try:
            count = cp.cuda.runtime.getDeviceCount()
            gpus: list[tuple[int, str, int]] = []
            for i in range(count):
                try:
                    props = cp.cuda.runtime.getDeviceProperties(i)
                    name = props["name"]
                    name = name.decode() if isinstance(name, bytes) else str(name)
                    total_mem = props["totalGlobalMem"]
                except Exception:
                    name = f"CUDA Device {i}"
                    total_mem = 0
                gpus.append((i, name, total_mem))
            return gpus
        except Exception:
            pass
    if _HAVE_TORCH:
        try:
            count = torch.cuda.device_count()
            gpus = []
            for i in range(count):
                try:
                    name = torch.cuda.get_device_name(i)
                    total_mem = torch.cuda.get_device_properties(i).total_mem
                except Exception:
                    name = f"CUDA Device {i}"
                    total_mem = 0
                gpus.append((i, name, total_mem))
            return gpus
        except Exception:
            pass
    return []


def normalize_gpu_devices(
    devices: list[int] | tuple[int, ...] | None,
    fallback: int = 0,
    use_gpu: bool = True,
) -> list[int]:
    """
    Normalize GPU device list.

    Rules:
    - If GPU disabled, return []
    - Empty input falls back to [fallback]
    - Non-integer entries are dropped
    - Duplicates are removed preserving first-seen order
    - Negative device IDs are dropped
    """
    if not use_gpu:
        return []

    if not devices:
        normalized = [int(fallback)]
    else:
        normalized = []
        seen: set[int] = set()
        for dev in devices:
            try:
                idev = int(dev)
            except Exception:
                continue
            if idev < 0 or idev in seen:
                continue
            normalized.append(idev)
            seen.add(idev)

    if not normalized:
        normalized = [int(fallback)]
    return normalized


def resolve_gpu_devices(
    requested: Any,
    fallback: int = 0,
    use_gpu: bool = True,
) -> list[int]:
    """
    Resolve requested devices against local availability.

    Invalid IDs (> max available index) are dropped.
    If all requested IDs are invalid, falls back to [fallback] when possible.
    """
    parsed = parse_gpu_devices(requested)
    devices = normalize_gpu_devices(parsed, fallback=fallback, use_gpu=use_gpu)
    if not use_gpu:
        return []

    n_available = detect_available_gpu_count()
    if n_available <= 0:
        return devices

    valid = [d for d in devices if 0 <= int(d) < n_available]
    if valid:
        return valid

    if 0 <= int(fallback) < n_available:
        return [int(fallback)]

    return [0]


def make_torch_device(device_id: int | None, use_gpu: bool = True) -> Any:
    """Convert integer device ID to ``torch.device`` for Cellpose.

    Cellpose ``CellposeModel.__init__`` accesses ``device.type``, so a raw
    ``int`` crashes.  This helper produces a proper ``torch.device`` object
    or ``None`` (which lets Cellpose fall back to ``assign_device``).
    """
    if device_id is None or not use_gpu:
        return None
    if _HAVE_TORCH:
        return torch.device(f"cuda:{int(device_id)}")
    return None


def autotune_gpu_slots_per_device(
    requested_slots: int | None,
    n_workers: int | None = None,
    device: int | None = None,
) -> int:
    """
    Tune slots per device using a conservative free-memory heuristic.

    This keeps behavior simple and predictable:
    - base default when unspecified: 1 slot/device
    - bounded by worker count (if provided)
    - bounded by current free VRAM / 8GB
    """
    slots = 1 if requested_slots is None else max(1, int(requested_slots))
    if n_workers is not None:
        slots = min(slots, max(1, int(n_workers)))

    if not _HAVE_CUPY:
        return slots

    try:
        dev_id = 0 if device is None else int(device)
        with cp.cuda.Device(dev_id):
            free_bytes, _total_bytes = cp.cuda.runtime.memGetInfo()
        mem_limited = max(1, int(free_bytes / float(8 * 1024**3)))
        return max(1, min(slots, mem_limited))
    except Exception:
        return slots


@contextlib.contextmanager
def bind_gpu_device(device: int | None):
    """
    Bind CuPy/torch to ``device`` for the current context.

    No-op when ``device is None``.
    """
    if device is None:
        yield
        return

    prev_cp: int | None = None
    prev_torch: int | None = None

    try:
        if _HAVE_CUPY:
            try:
                prev_cp = int(cp.cuda.runtime.getDevice())
            except Exception:
                prev_cp = None
            cp.cuda.Device(int(device)).use()

        if _HAVE_TORCH and torch.cuda.is_available():
            try:
                prev_torch = int(torch.cuda.current_device())
            except Exception:
                prev_torch = None
            torch.cuda.set_device(int(device))
        yield
    finally:
        if _HAVE_CUPY and prev_cp is not None:
            try:
                cp.cuda.Device(int(prev_cp)).use()
            except Exception:
                pass
        if _HAVE_TORCH and prev_torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_device(int(prev_torch))
            except Exception:
                pass


@dataclass
class GPUDeviceScheduler:
    """
    Round-robin GPU scheduler with optional per-device concurrency limits.
    """

    devices: list[int] = field(default_factory=list)
    slots_per_device: int = 1
    use_gpu: bool = True
    label: str = ""
    stop_check: callable | None = None

    _index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _semaphores: dict[int, threading.BoundedSemaphore] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.use_gpu:
            self.devices = []
            self._semaphores = {}
            return

        self.devices = normalize_gpu_devices(self.devices, fallback=0, use_gpu=True)
        self.slots_per_device = max(1, int(self.slots_per_device))
        self._semaphores = {int(dev): threading.BoundedSemaphore(self.slots_per_device) for dev in self.devices}

    @property
    def enabled(self) -> bool:
        return self.use_gpu and bool(self.devices)

    def next_device(self) -> int | None:
        """Return next device in round-robin order."""
        if not self.enabled:
            return None
        with self._lock:
            dev = self.devices[self._index % len(self.devices)]
            self._index += 1
            return int(dev)

    @contextlib.contextmanager
    def acquire(self, device: int | None = None, stop_check: callable | None = None):
        """
        Acquire per-device slot and bind device context.

        If no device is given, uses round-robin selection.
        *stop_check*: optional callable returning True when the caller should
        abort.  Falls back to ``self.stop_check`` when not provided.
        The semaphore is polled every 0.5 s so threads unblock promptly
        when the user clicks "Stop Processing".
        """
        checker = stop_check or self.stop_check
        dev = device if device is not None else self.next_device()
        sem = self._semaphores.get(int(dev)) if dev is not None else None
        if sem is None:
            with bind_gpu_device(dev):
                yield dev
            return

        # Poll with timeout so threads can be interrupted by stop flags
        while not sem.acquire(timeout=0.5):
            if checker is not None and checker():
                raise RuntimeError("GPU slot acquisition cancelled by stop request")

        try:
            with bind_gpu_device(dev):
                yield dev
        finally:
            sem.release()

    def summary(self) -> str:
        """Human-readable scheduler summary for logs."""
        if not self.enabled:
            return "GPU scheduler disabled"
        label = f"{self.label}: " if self.label else ""
        return (
            f"{label}devices={self.devices}, slots_per_device={self.slots_per_device}, "
            f"total_slots={self.slots_per_device * len(self.devices)}"
        )


def format_gpu_runtime_summary(
    use_gpu: bool,
    devices: list[int] | None,
    slots_per_device: int | None,
    auto_tune: bool | None = None,
) -> str:
    """Format consistent runtime summary string for logs."""
    if not use_gpu:
        return "gpu=False"
    parts = [
        "gpu=True",
        f"devices={devices or []}",
        f"slots_per_device={slots_per_device if slots_per_device is not None else 1}",
    ]
    if auto_tune is not None:
        parts.append(f"auto_tune={bool(auto_tune)}")
    return ", ".join(parts)


def cuda_visible_devices_for(device: int | None) -> str | None:
    """
    Return a CUDA_VISIBLE_DEVICES string for subprocess pinning.

    Returns ``None`` when device is not specified.
    """
    if device is None:
        return None
    return str(int(device))


@contextlib.contextmanager
def scoped_cuda_visible_devices(device: int | None):
    """
    Temporarily set CUDA_VISIBLE_DEVICES for subprocess-based GPU tools.
    """
    if device is None:
        yield
        return
    key = "CUDA_VISIBLE_DEVICES"
    prev = os.environ.get(key)
    os.environ[key] = str(int(device))
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
