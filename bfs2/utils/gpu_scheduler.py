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
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# The shared probe, not the import: cupy imports fine on a host with no usable
# device and only fails on the first kernel launch, which made every scheduler
# entry point attempt a device call and fall through its except clause.
from bfs2.utils.xp import HAS_CUPY as _HAVE_CUPY

logger = logging.getLogger(__name__)

try:
    import cupy as cp  # type: ignore
except Exception:
    cp = None  # type: ignore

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
        # Strip brackets from Python list repr e.g. "[1, 2]" -> "1, 2"
        value = value.strip("[] ")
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

    out = []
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
                except Exception:
                    name = f"CUDA Device {i}"
                try:
                    # torch exposes ``total_memory``; there is no ``total_mem`` attribute.
                    total_mem = int(torch.cuda.get_device_properties(i).total_memory)
                except Exception:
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

    Pass ``"auto"`` to auto-detect and use **all** available GPUs.
    Invalid IDs (> max available index) are dropped.
    If all requested IDs are invalid, falls back to [fallback] when possible.
    """
    if not use_gpu:
        return []

    # "auto" means use all available GPUs
    if isinstance(requested, str) and requested.strip().lower() == "auto":
        n_available = detect_available_gpu_count()
        return list(range(n_available)) if n_available > 0 else [0]

    parsed = parse_gpu_devices(requested)
    devices = normalize_gpu_devices(parsed, fallback=fallback, use_gpu=use_gpu)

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
    vram_per_slot_gb: float = 8.0,
) -> int:
    """
    Tune slots per device using a conservative free-memory heuristic.

    This keeps behavior simple and predictable:
    - base default when unspecified: 1 slot/device
    - bounded by worker count (if provided)
    - bounded by current free VRAM / vram_per_slot_gb

    Parameters
    ----------
    vram_per_slot_gb : float
        Estimated VRAM per concurrent slot. Default 8 GB (Cellpose segmentation).
        Use ~3 GB for lightweight models like label-free DynUNet.
    """
    try:
        vram_per_slot = float(vram_per_slot_gb)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid vram_per_slot_gb={vram_per_slot_gb!r}. "
            "Provide a numeric value > 0 (e.g., 8.0 for Cellpose, 3.0 for label-free)."
        ) from exc
    if not math.isfinite(vram_per_slot) or vram_per_slot <= 0:
        raise ValueError(
            f"Invalid vram_per_slot_gb={vram_per_slot}. Value must be a finite number > 0 (GB per concurrent slot)."
        )

    slots = 1 if requested_slots is None else max(1, int(requested_slots))
    if n_workers is not None:
        slots = min(slots, max(1, int(n_workers)))

    if not _HAVE_CUPY:
        return slots

    try:
        dev_id = 0 if device is None else int(device)
        with cp.cuda.Device(dev_id):
            free_bytes, _total_bytes = cp.cuda.runtime.memGetInfo()
        mem_limited = max(1, int(free_bytes / (vram_per_slot * 1024**3)))
        return max(1, min(slots, mem_limited))
    except Exception:
        return slots


def set_gpu_device(device: int | None) -> None:
    """Pin CuPy and PyTorch to *device* for the calling thread.

    Unlike :func:`bind_gpu_device` (a context manager that restores the
    previous device on exit), this simply sets the device and returns.
    Use it at the top of a worker function so that **all** subsequent
    GPU operations in that thread target the correct device.
    """
    if device is None:
        return
    if _HAVE_CUPY:
        try:
            cp.cuda.Device(int(device)).use()
        except Exception:
            pass
    if _HAVE_TORCH and torch.cuda.is_available():
        try:
            torch.cuda.set_device(int(device))
        except Exception:
            pass


_warmed_devices: set[int] = set()
_warmup_lock = threading.Lock()


def warmup_torch_device(device: int | None, use_bfloat16: bool = False) -> None:
    """Force eager cuBLAS / cuBLAS-Lt initialization on ``device``.

    ``torch.cuda.set_device()`` is lazy and does not create the cuBLAS-Lt
    handle. In headless CLI runs (no prior Streamlit ``_detect_gpu_status``
    probe) the first Cellpose ``model.eval()`` then calls
    ``cublasLtMatmulAlgoGetHeuristic`` with no handle and fails with
    ``CUBLAS_STATUS_NOT_INITIALIZED``. Running one small matmul up front
    forces the handle to be created.

    Idempotent per (process, device), thread-safe, and silent on failure
    so the caller can still surface the real error from Cellpose if the
    GPU is genuinely unusable.
    """
    if device is None or not _HAVE_TORCH or not torch.cuda.is_available():
        return
    dev = int(device)
    with _warmup_lock:
        if dev in _warmed_devices:
            return
        try:
            with torch.cuda.device(dev):
                a = torch.empty((8, 8), device=f"cuda:{dev}", dtype=torch.float32)
                b = torch.empty((8, 8), device=f"cuda:{dev}", dtype=torch.float32)
                torch.matmul(a, b)
                if use_bfloat16 and torch.cuda.is_bf16_supported():
                    torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16))
                torch.cuda.synchronize(dev)
            _warmed_devices.add(dev)
            logger.info("cuBLAS warmup complete on cuda:%d (bf16=%s)", dev, use_bfloat16)
        except Exception as exc:
            logger.warning("cuBLAS warmup on cuda:%d failed: %s", dev, exc)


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
            try:
                cp.cuda.Device(int(device)).use()
            except Exception:
                # Device not available — fall back to CPU silently.
                pass

        if _HAVE_TORCH and torch.cuda.is_available():
            try:
                prev_torch = int(torch.cuda.current_device())
            except Exception:
                prev_torch = None
            try:
                torch.cuda.set_device(int(device))
            except Exception:
                # Device not available — fall back to CPU silently.
                pass
            warmup_torch_device(device)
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
    stop_check: Callable[[], bool] | None = None
    #: Optional per-device slot counts, overriding ``slots_per_device`` for the devices listed
    #: (e.g. a GPU on which only some of its model copies loaded).
    device_slots: dict[int, int] | None = None

    _index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _semaphores: dict[int, threading.BoundedSemaphore] = field(default_factory=dict)
    _available_slots: dict[int, int] = field(default_factory=dict)
    _condition: threading.Condition = field(default_factory=threading.Condition)

    def __post_init__(self) -> None:
        if not self.use_gpu:
            self.devices = []
            self._semaphores = {}
            return

        self.devices = normalize_gpu_devices(self.devices, fallback=0, use_gpu=True)
        self.slots_per_device = max(1, int(self.slots_per_device))
        self._semaphores = {int(dev): threading.BoundedSemaphore(self._slots(dev)) for dev in self.devices}
        self._available_slots = {int(dev): self._slots(dev) for dev in self.devices}

    def _slots(self, dev: int) -> int:
        """Concurrent slots on ``dev``: its ``device_slots`` entry, else ``slots_per_device``."""
        if self.device_slots and int(dev) in self.device_slots:
            return max(1, int(self.device_slots[int(dev)]))
        return self.slots_per_device

    @property
    def enabled(self) -> bool:
        return self.use_gpu and bool(self.devices)

    @property
    def total_slots(self) -> int:
        """Total concurrent GPU work slots across all configured devices."""
        if not self.enabled:
            return 0
        return sum(self._slots(dev) for dev in self.devices)

    def next_device(self) -> int | None:
        """Return next device in round-robin order."""
        if not self.enabled:
            return None
        with self._lock:
            dev = self.devices[self._index % len(self.devices)]
            self._index += 1
            return int(dev)

    def _reserve_specific_device(self, dev: int | None, checker: Callable[[], bool] | None = None) -> int | None:
        """Wait for a slot on a specific device and reserve it."""
        if dev is None or not self.enabled:
            return dev

        dev = int(dev)
        sem = self._semaphores.get(dev)
        if sem is None:
            return dev

        while True:
            with self._condition:
                while self._available_slots.get(dev, 0) <= 0:
                    if checker is not None and checker():
                        raise RuntimeError("GPU slot acquisition cancelled by stop request")
                    self._condition.wait(timeout=0.5)
                if checker is not None and checker():
                    raise RuntimeError(f"GPU slot acquisition cancelled before reserving device {dev}")
                self._available_slots[dev] -= 1

            if sem.acquire(blocking=False):
                return dev

            with self._condition:
                self._available_slots[dev] += 1
                self._condition.notify_all()

    def _reserve_any_device(self, checker: Callable[[], bool] | None = None) -> int | None:
        """Reserve a slot on the least-loaded currently available device."""
        if not self.enabled:
            return None

        while True:
            with self._condition:
                with self._lock:
                    start = self._index % len(self.devices)
                    ordered_devices = self.devices[start:] + self.devices[:start]
                    self._index += 1

                chosen_dev = None
                chosen_free_slots = -1
                for dev in ordered_devices:
                    free_slots = self._available_slots.get(int(dev), 0)
                    if free_slots > chosen_free_slots and free_slots > 0:
                        chosen_dev = int(dev)
                        chosen_free_slots = free_slots

                if chosen_dev is None:
                    if checker is not None and checker():
                        raise RuntimeError("GPU slot acquisition cancelled by stop request")
                    self._condition.wait(timeout=0.5)
                    continue

                if checker is not None and checker():
                    raise RuntimeError("GPU slot acquisition cancelled before reserving any device")
                self._available_slots[chosen_dev] -= 1

            sem = self._semaphores.get(chosen_dev)
            if sem is None or sem.acquire(blocking=False):
                return chosen_dev

            with self._condition:
                self._available_slots[chosen_dev] += 1
                self._condition.notify_all()

    def _release_device(self, dev: int | None) -> None:
        """Release a previously reserved slot."""
        if dev is None or not self.enabled:
            return

        dev = int(dev)
        sem = self._semaphores.get(dev)
        if sem is not None:
            sem.release()
        with self._condition:
            if dev in self._available_slots:
                self._available_slots[dev] = min(self._slots(dev), self._available_slots[dev] + 1)
            self._condition.notify_all()

    @contextlib.contextmanager
    def acquire(self, device: int | None = None, stop_check: Callable[[], bool] | None = None):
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
        reserved_dev = self._reserve_specific_device(dev, checker=checker)
        if reserved_dev is None:
            with bind_gpu_device(dev):
                yield dev
            return

        try:
            with bind_gpu_device(reserved_dev):
                yield reserved_dev
        finally:
            self._release_device(reserved_dev)

    @contextlib.contextmanager
    def acquire_any(self, stop_check: Callable[[], bool] | None = None):
        """
        Acquire any currently available GPU slot, preferring the least-loaded device.

        This avoids pinning work to a preassigned device while another configured GPU
        is idle, which is especially important for bursty mixed IO/GPU workloads.
        """
        checker = stop_check or self.stop_check
        dev = self._reserve_any_device(checker=checker)
        try:
            with bind_gpu_device(dev):
                yield dev
        finally:
            self._release_device(dev)

    def summary(self) -> str:
        """Human-readable scheduler summary for logs."""
        if not self.enabled:
            return "GPU scheduler disabled"
        label = f"{self.label}: " if self.label else ""
        return (
            f"{label}devices={self.devices}, slots_per_device={self.slots_per_device}, total_slots={self.total_slots}"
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


def cuda_visible_devices_for(device: int | str | None, inherited: str | None = None) -> str | None:
    """
    Return the CUDA_VISIBLE_DEVICES string that pins a subprocess to ``device``.

    ``device`` is an id in this process's own numbering. A child's
    ``CUDA_VISIBLE_DEVICES`` is resolved against the machine, not against its
    parent's, so when this process already runs under a restriction
    (``inherited``, usually ``os.environ.get("CUDA_VISIBLE_DEVICES")``) the id is
    mapped through it: logical ``1`` under ``"2,3"`` is physical ``3``. Entries are
    passed through verbatim, so GPU UUIDs and MIG ids map the same way.

    Returns ``None`` when device is not specified. Raises ``ValueError`` when
    ``device`` is not one of the devices this process can see.
    """
    if device is None:
        return None
    index = int(device)
    if inherited is None:
        return str(index)
    visible = [entry.strip() for entry in inherited.split(",") if entry.strip()]
    if not 0 <= index < len(visible):
        numbered = f"numbered 0-{len(visible) - 1}" if visible else "so none can be used"
        raise ValueError(
            f"GPU {index} is not visible to this process: CUDA_VISIBLE_DEVICES={inherited!r} "
            f"exposes {len(visible)} device(s), {numbered}. "
            f"Choose a gpu_device inside that range, or unset CUDA_VISIBLE_DEVICES."
        )
    return visible[index]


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
