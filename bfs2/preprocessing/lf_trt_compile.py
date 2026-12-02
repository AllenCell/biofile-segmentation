"""TensorRT compilation for label-free DynUNet models.

Mirrors the Cellpose TRT pipeline (``bfs2/segmentation/trt_compile.py``) but
adapted for 3D DynUNet models used in label-free prediction:
- 5D tensors (N, C, D, H, W) instead of 4D (N, C, H, W)
- Single output tensor instead of (y, style) tuple
- ConvTranspose3d and normalization statistics kept in fp32 inside an otherwise
  fp16 graph (TensorRT 11 is strongly typed only, so precision is set at ONNX export)
- Metadata JSON saved alongside .plan for cache-first loading

First run exports ONNX and builds a TRT engine (~2-5 min).
Subsequent runs load the cached .plan file instantly, without needing
hydra/omegaconf to reconstruct the model.
"""

from __future__ import annotations

import copy
import gc
import json
import logging
import math
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from bfs2.utils.trt_build_policy import (
    MAX_WORKSPACE_MB,
    failed_marker_path,
    fit_batch_to_free_vram,
    pick_workspace_mb,
    record_failed_build,
    should_skip_failed_build,
    warn_if_low_vram,
)

logger = logging.getLogger(__name__)

# TRT dtype -> torch dtype mapping (populated at import time if tensorrt available)
_TRT_DTYPE_MAP: dict[int, torch.dtype] = {}
# v6: strongly typed engines (TensorRT 11) with fp16 I/O; v5 plans are TensorRT 10
# builds that TensorRT 11 cannot deserialize. Also keys the Torch-TensorRT .pt2
# cache, whose embedded engines have the same problem.
# v7: InstanceNorm exported as _SplitStatInstanceNorm (explicit two-stage fp32
# statistics); v6 engines ran ~5x slower than eager PyTorch.
# v8: TensorRT >= 11.4 exports ConvTranspose in fp16 (see _fp32_export_funcs).
LF_TRT_ENGINE_VERSION = 8

_EXPORT_DTYPES = {"fp16": torch.float16, "fp32": torch.float32}

# Ops kept in fp32 inside an fp16 export -- the strongly typed replacement for the
# per-layer fp32 pins TensorRT 10 allowed. ConvTranspose3d has known TRT precision
# issues; norm mean/variance in fp16 has too few mantissa bits and produced
# noisy/smeary output (the REDUCE layers pinned before were those statistics).
# InstanceNorm never reaches these: _prepare_model_for_export rewrites it to
# _SplitStatInstanceNorm, which writes its fp32 statistics out explicitly.
_FP32_EXPORT_FUNCS: frozenset[Callable[..., Any]] = frozenset(
    {F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d, F.group_norm, F.instance_norm, F.layer_norm}
)
_CONV_TRANSPOSE_FUNCS = frozenset({F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d})
# TensorRT 11.4 cannot build the fp32 ConvTranspose island inside an fp16 graph ("Autotuner: no
# tactics to implement operation for layer .../transp_conv/conv/ConvTranspose ... Cast", then
# "Could not find any implementation for node"), so every fp16 label-free build failed and ran on
# eager AMP. An fp16 ConvTranspose builds there, matches the 11.1 engine (nuclei slope 0.99911 vs
# 0.99909 against eager fp32, p99 83 vs 84 of 65535) and is 6-8% faster per forward.
_MIN_TRT_FOR_FP16_CONV_TRANSPOSE: tuple[int, int] = (11, 4)


def _fp32_export_funcs() -> frozenset[Callable[..., Any]]:
    """The ops an fp16 export keeps in fp32 for the installed TensorRT (see _MIN_TRT_FOR_FP16_CONV_TRANSPOSE)."""
    try:
        from bfs2.utils.trt_import import import_tensorrt

        trt = import_tensorrt()

        major, minor = (int(v) for v in str(trt.__version__).split(".")[:2])
    except (ImportError, AttributeError, ValueError):
        return _FP32_EXPORT_FUNCS
    if (major, minor) >= _MIN_TRT_FOR_FP16_CONV_TRANSPOSE:
        return _FP32_EXPORT_FUNCS - _CONV_TRANSPOSE_FUNCS
    return _FP32_EXPORT_FUNCS


# Chunks per channel for the first stage of _SplitStatInstanceNorm's statistics.
_NORM_STAT_SPLIT = 256

# One engine build at a time per process. ONNX export uses
# torch.onnx._globals.GLOBALS.in_onnx_export, a process-wide flag that gets
# trampled when threads export concurrently — surfacing as
# "GLOBALS.in_onnx_export must be False/True" errors and partially-written
# .plan files that hang on load. Builds now happen lazily on first prediction, so
# several predictors (nuclei and cell, or several slots) can ask at once; on an
# 8 GB GPU two builds at the same time would also not fit in memory. Whoever
# waits re-checks the plan cache after acquiring the lock.
_build_lock = threading.Lock()


def _should_use_torch_tensorrt() -> bool:
    """Return True when Torch-TensorRT is allowed for label-free models."""
    forced = os.environ.get("BFS2_LF_USE_TORCH_TENSORRT")
    if forced is not None:
        return forced.strip().lower() in ("1", "true", "yes", "on")

    if os.name == "nt":
        logger.info(
            "Disabling Torch-TensorRT for label-free inference on Windows; "
            "using explicit ONNX/TensorRT engine path instead."
        )
        return False

    return True


def _gpu_cache_subdir(device_id: int = 0) -> str:
    """Build a cache subdirectory name encoding the GPU signature.

    Engines are NOT portable across GPU architectures, so the cache path
    includes compute capability and GPU name to prevent stale engine reuse.
    """
    try:
        props = torch.cuda.get_device_properties(device_id)
        name = props.name.replace(" ", "_").replace("/", "_")
        cc = f"sm{props.major}{props.minor}"
        return f"trt_engines_{name}_{cc}"
    except Exception:
        return "trt_engines_unknown"


def _plan_filename(
    roi_size: list[int], precision: str, model_name: str, max_batch_size: int, in_channels: int = 1
) -> str:
    """Build a unique .plan filename encoding roi_size, precision and (past one) the input channels."""
    roi_str = "x".join(str(s) for s in roi_size)
    channels = f"_c{in_channels}" if in_channels != 1 else ""
    return f"lf_{model_name}_{roi_str}{channels}_{precision}_b{max_batch_size}_v{LF_TRT_ENGINE_VERSION}.plan"


class _DynUNetWrapper(nn.Module):
    """Wrap _CombinedModel to expose single-tensor output for ONNX export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_single(x)


class _TorchTRTModuleWrapper(nn.Module):
    """Normalize Torch-TensorRT invocation for multi-GPU verification/inference."""

    def __init__(self, module: nn.Module, device: torch.device, input_dtype: torch.dtype):
        super().__init__()
        self.module = module
        self._device = device
        self._input_dtype = input_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        torch.cuda.set_device(self._device)
        if x.dtype != self._input_dtype:
            x = x.to(dtype=self._input_dtype)
        y = self.module(x)
        if isinstance(y, tuple):
            y = y[0]
        if isinstance(y, torch.Tensor) and y.dtype != torch.float32:
            y = y.float()
        return y

    def close(self) -> None:
        """Release module references so CUDA resources can be reclaimed promptly."""
        try:
            if torch.cuda.is_available() and self._device.type == "cuda":
                torch.cuda.set_device(self._device)
                torch.cuda.synchronize(self._device)
        except Exception:
            pass
        self.module = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _SplitStatInstanceNorm(nn.Module):
    """Export-only InstanceNorm: fp32 statistics in two reduction stages, normalization in the input dtype.

    An fp32 GroupNorm island (``KeepOpsInFp32``) builds in TensorRT 11 as one fused
    Myelin kernel per norm that reduces each channel in a single pass. On a batch of
    four 16x256x256 label-free patches the five full-resolution norms took 355 of
    441 ms (eager PyTorch: 79 ms for the whole batch). Splitting each channel into
    up to ``_NORM_STAT_SPLIT`` chunks and averaging twice built a 27 ms engine with
    the same verification error; the same explicit statistics without the split ran
    36 ms. An fp16 norm is not an alternative: that build failed with an NVRTC error.
    """

    def __init__(self, norm: nn.InstanceNorm1d | nn.InstanceNorm2d | nn.InstanceNorm3d):
        super().__init__()
        self.eps = norm.eps
        self.weight = norm.weight
        self.bias = norm.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c = x.shape[0], x.shape[1]
        # Shapes are concrete at export (the engine profile fixes the spatial size).
        k = math.gcd(math.prod(x.shape[2:]), _NORM_STAT_SPLIT)
        x32 = x.float().reshape(n, c, k, -1)
        mean = x32.mean(-1, keepdim=True).mean(-2, keepdim=True)
        var = (x32 * x32).mean(-1, keepdim=True).mean(-2, keepdim=True) - mean * mean
        inv_std = torch.rsqrt(var.clamp_min(0) + self.eps)
        shape = (n, c) + (1,) * (x.dim() - 2)
        y = (x - mean.reshape(shape).to(x.dtype)) * inv_std.reshape(shape).to(x.dtype)
        param_shape = (1, -1) + (1,) * (x.dim() - 2)
        if self.weight is not None:
            y = y * self.weight.reshape(param_shape).to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.reshape(param_shape).to(x.dtype)
        return y


def _replace_instancenorm_for_export(module: nn.Module) -> tuple[nn.Module, int]:
    """Rewrite InstanceNorm layers to :class:`_SplitStatInstanceNorm` for export.

    ONNX exports ``InstanceNorm`` with ``track_running_stats=False`` as a training-mode
    op, which TensorRT does not reproduce closely enough for these models, and an fp32
    norm island builds a slow engine (see :class:`_SplitStatInstanceNorm`).
    """
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
            if child.track_running_stats:
                logger.warning(
                    "Skipping InstanceNorm replacement for %s because track_running_stats=True; "
                    "export will use the original module.",
                    name,
                )
                continue
            setattr(module, name, _SplitStatInstanceNorm(child))
            replaced += 1
            continue
        child_replaced = _replace_instancenorm_for_export(child)[1]
        replaced += child_replaced
    return module, replaced


def _prepare_model_for_export(model: nn.Module) -> nn.Module:
    """Create an export-only model variant with normalization rewritten for ONNX/TRT."""
    export_model = copy.deepcopy(model).cpu().eval()
    _, replaced = _replace_instancenorm_for_export(export_model)
    if replaced:
        logger.info("Rewrote %d InstanceNorm layer(s) to split-statistics norms for ONNX/TRT export", replaced)
    return export_model


def _torchtrt_module_path(
    cache_dir: Path,
    roi_size: list[int],
    precision: str,
    model_name: str,
    max_batch_size: int,
    in_channels: int = 1,
) -> Path:
    stem = _plan_filename(roi_size, precision, f"{model_name}_torchtrt", max_batch_size, in_channels).replace(
        ".plan", ""
    )
    return cache_dir / f"{stem}.pt2"


def _remove_cached_torchtrt_module(module_path: Path) -> None:
    try:
        module_path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove invalid Torch-TensorRT cache: %s", module_path)


def _load_cached_torchtrt_module(
    module_path: Path,
    device: torch.device,
    input_dtype: torch.dtype,
) -> nn.Module | None:
    try:
        import torch.export
    except ImportError:
        return None

    if not module_path.exists():
        return None

    try:
        logger.info("Loading cached Torch-TensorRT module: %s", module_path)
        loaded = torch.export.load(str(module_path))
        return _TorchTRTModuleWrapper(loaded.module(), device=device, input_dtype=input_dtype)
    except Exception as e:
        logger.warning("Cached Torch-TensorRT module is invalid, rebuilding: %s", e)
        _remove_cached_torchtrt_module(module_path)
        return None


def _compile_with_torch_tensorrt(
    model: nn.Module,
    cache_dir: Path,
    roi_size: list[int],
    precision: str,
    device: torch.device,
    model_name: str,
    max_batch_size: int,
    in_channels: int = 1,
) -> nn.Module | None:
    """Compile with Torch-TensorRT Dynamo and cache the exported program."""
    if not _should_use_torch_tensorrt():
        return None

    try:
        import torch_tensorrt
    except ImportError:
        return None
    except OSError as exc:
        # A torch-tensorrt built for another torch (2.14 under torch 2.15) fails
        # to load libtorchtrt.so with OSError, not ImportError.
        logger.warning("torch_tensorrt is installed but cannot load (%s); using the ONNX/TensorRT builder.", exc)
        return None

    torch.cuda.set_device(device)
    input_dtype = torch.float16 if precision == "fp16" else torch.float32
    module_path = _torchtrt_module_path(cache_dir, roi_size, precision, model_name, max_batch_size, in_channels)
    cached_module = _load_cached_torchtrt_module(module_path, device=device, input_dtype=input_dtype)
    if cached_module is not None:
        return cached_module

    logger.info("No cached Torch-TensorRT %s module found — compiling with ir=dynamo...", precision)
    # Cast a copy: `.to()` on a wrapper of `model` itself rounded the caller's weights through
    # fp16, so verification, the fp32 fallback and the eager predictor all ran degraded weights.
    wrapper = _DynUNetWrapper(copy.deepcopy(model)).to(device=device, dtype=input_dtype).eval()
    input_spec = [
        torch_tensorrt.Input(
            min_shape=(1, in_channels, *roi_size),
            opt_shape=(max_batch_size, in_channels, *roi_size),
            max_shape=(max_batch_size, in_channels, *roi_size),
            dtype=input_dtype,
        )
    ]
    compiled = torch_tensorrt.compile(
        wrapper,
        ir="dynamo",
        inputs=input_spec,
        device=device,
        workspace_size=pick_workspace_mb(_free_vram_mb(_device_index(device))) << 20,
        min_block_size=1,
        require_full_compilation=True,
        cache_built_engines=False,
        reuse_cached_engines=False,
        use_fp32_acc=False,
        truncate_double=True,
        immutable_weights=True,
    )
    dummy_input = torch.randn(1, in_channels, *roi_size, device=device, dtype=input_dtype)
    try:
        module_path.parent.mkdir(parents=True, exist_ok=True)
        torch_tensorrt.save(
            compiled,
            str(module_path),
            output_format="exported_program",
            arg_inputs=[dummy_input],
            retrace=False,
        )
        logger.info("Saved Torch-TensorRT module cache: %s", module_path)
    except Exception as e:
        logger.warning("Could not persist Torch-TensorRT module cache: %s", e)
        _remove_cached_torchtrt_module(module_path)

    return _TorchTRTModuleWrapper(compiled, device=device, input_dtype=input_dtype)


class LFTRTEngineModule(nn.Module):
    """Wraps a TensorRT .plan engine as a torch.nn.Module.

    Implements forward(x) -> Tensor for 5D (N, C, D, H, W) label-free models.
    Single output tensor (not the (y, style) tuple used by Cellpose).
    """

    def __init__(self, plan_path: str | Path, device: torch.device):
        super().__init__()
        from bfs2.utils.trt_import import import_tensorrt

        trt = import_tensorrt()

        from bfs2.utils.trt_logger import get_trt_logger

        self._device = device
        self._logger = get_trt_logger()

        # Set CUDA device before deserializing — TRT allocates engine memory
        # on the current device, so it must match the target device.
        torch.cuda.set_device(device)

        plan_path = str(plan_path)
        with open(plan_path, "rb") as f, trt.Runtime(self._logger) as runtime:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine from {plan_path}")

        self._context = self._engine.create_execution_context()
        self._stream = torch.cuda.Stream(device=device)
        # TRT execution contexts are NOT thread-safe (NVIDIA docs). Multiple
        # threads sharing this LFTRTEngineModule (e.g. ThreadPoolExecutor across
        # scenes during 3D crop) all mutate set_input_shape / set_tensor_address
        # on the shared context and call execute_async_v3 on the shared stream.
        # The calls collide, producing wrong outputs at best and silent hangs at
        # worst. Per-instance lock serializes inference within one engine while
        # leaving different engines (cell on cuda:0, nuclei on cuda:1) free to
        # run in parallel.
        self._inference_lock = threading.Lock()

        # Build dtype map
        global _TRT_DTYPE_MAP
        if not _TRT_DTYPE_MAP:
            _TRT_DTYPE_MAP = {
                int(trt.bfloat16): torch.bfloat16,
                int(trt.float16): torch.float16,
                int(trt.float32): torch.float32,
                int(trt.int32): torch.int32,
                int(trt.int8): torch.int8,
                int(trt.bool): torch.bool,
            }

        # Discover I/O tensor names and dtypes
        self._input_name: str = ""
        self._input_dtype: torch.dtype = torch.float32
        self._output_name: str = ""
        self._output_dtype: torch.dtype = torch.float32
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self._input_name = name
                trt_in_dtype = int(self._engine.get_tensor_dtype(name))
                self._input_dtype = _TRT_DTYPE_MAP.get(trt_in_dtype, torch.float32)
            else:
                self._output_name = name
                trt_dtype = int(self._engine.get_tensor_dtype(name))
                self._output_dtype = _TRT_DTYPE_MAP.get(trt_dtype, torch.float32)

        logger.info(
            f"LF TRT engine loaded: input={self._input_name} ({self._input_dtype}), "
            f"output={self._output_name} ({self._output_dtype}), device={device}"
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._input_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure correct CUDA device context for this engine (critical in
        # multi-GPU ThreadPoolExecutor workers).
        torch.cuda.set_device(self._device)

        # Cast input to engine's expected dtype (critical: a strongly typed fp16
        # engine has an fp16 input binding, and passing fp32 bytes to it produces
        # noise/garbage output). The engine reads raw memory at data_ptr(), so a
        # strided view (a sliding-window patch) must be made contiguous too.
        x = x.to(dtype=self._input_dtype).contiguous()

        # Serialize the context-mutation + execute + synchronize sequence.
        # See _inference_lock comment in __init__.
        with self._inference_lock:
            ctx = self._context

            # Set input shape and bind memory
            ctx.set_input_shape(self._input_name, tuple(x.shape))
            ctx.set_tensor_address(self._input_name, x.data_ptr())

            # Allocate output tensor
            out_shape = tuple(ctx.get_tensor_shape(self._output_name))
            output = torch.empty(out_shape, dtype=self._output_dtype, device=self._device)
            ctx.set_tensor_address(self._output_name, output.data_ptr())

            # Execute on dedicated CUDA stream
            self._stream.wait_stream(torch.cuda.current_stream(self._device))
            if not ctx.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("TRT execute_async_v3 failed")
            self._stream.synchronize()

        # Cast output back to float32 for downstream processing
        if output.dtype != torch.float32:
            output = output.float()

        return output

    def close(self) -> None:
        """Release TensorRT execution objects deterministically."""
        try:
            if torch.cuda.is_available() and self._device.type == "cuda":
                torch.cuda.set_device(self._device)
                stream = getattr(self, "_stream", None)
                if stream is not None:
                    try:
                        stream.synchronize()
                    except Exception:
                        pass
                try:
                    torch.cuda.synchronize(self._device)
                except Exception:
                    pass
        except Exception:
            pass

        self._context = None
        self._engine = None
        self._stream = None
        self._logger = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _export_onnx_3d(
    model: nn.Module,
    onnx_path: Path,
    roi_size: list[int],
    device: torch.device,
    precision: str,
    in_channels: int = 1,
) -> None:
    """Export label-free model to ONNX in the engine precision, dynamic spatial axes.

    TensorRT 11 builds strongly typed networks only, so ``precision`` is the dtype
    of the exported graph; :func:`_fp32_export_funcs` stay fp32 inside it.
    """
    # Function-local: a module-level import of bfs2.segmentation from
    # bfs2.preprocessing reintroduces a package import cycle.
    from bfs2.segmentation.trt_compile import KeepOpsInFp32

    dtype = _EXPORT_DTYPES.get(precision)
    if dtype is None:
        raise ValueError(f"Unsupported TensorRT precision: {precision}. Use one of {sorted(_EXPORT_DTYPES)}")
    # Cast a copy: the caller reuses `model` for the next (fp32) candidate.
    wrapper = _DynUNetWrapper(copy.deepcopy(model)).to(device=device, dtype=dtype).eval()
    dummy = torch.randn(1, in_channels, *roi_size, device=device, dtype=dtype)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(), KeepOpsInFp32(_fp32_export_funcs()):
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            opset_version=20,
            dynamo=False,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "depth", 3: "height", 4: "width"},
                "output": {0: "batch", 2: "depth", 3: "height", 4: "width"},
            },
            do_constant_folding=True,
            training=torch.onnx.TrainingMode.EVAL,
        )
    logger.info(f"Exported ONNX ({precision}): {onnx_path}")


def _free_vram_mb(device_id: int) -> int | None:
    """Free VRAM on ``device_id`` in MB, or None if it cannot be queried."""
    try:
        free, _total = torch.cuda.mem_get_info(device_id)
        return int(free // (1 << 20))
    except Exception:
        return None


def _device_index(device: torch.device) -> int:
    """The CUDA ordinal ``device`` means; a bare ``cuda`` is the current device, not GPU 0."""
    return device.index if device.index is not None else torch.cuda.current_device()


def _usable_vram_mb(device: torch.device) -> int | None:
    """Free VRAM plus what PyTorch has cached but not in use, which it can hand out again."""
    if device.type != "cuda":
        return None
    free = _free_vram_mb(_device_index(device))
    if free is None:
        return None
    return free + int((torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) // (1 << 20))


def _peak_mb(fn: Callable[[], Any], device: torch.device) -> tuple[Any, float | None]:
    """Run ``fn`` and return its result and the peak VRAM it allocated, in MB (None off CUDA)."""
    if device.type != "cuda":
        return fn(), None
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = fn()
    torch.cuda.synchronize(device)
    return result, (torch.cuda.max_memory_allocated(device) - base) / (1 << 20)


def _build_trt_engine_3d(
    onnx_path: Path,
    plan_path: Path,
    roi_size: list[int],
    max_batch_size: int,
    vram_mb: int = MAX_WORKSPACE_MB,
) -> None:
    """Parse ONNX and build a strongly typed TensorRT engine for a 3D label-free model.

    Precision comes from the ONNX dtypes (:func:`_export_onnx_3d`); TensorRT 11 has
    no precision builder flags or per-layer precision.
    """
    from bfs2.utils.trt_import import import_tensorrt

    trt = import_tensorrt()

    from bfs2.utils.trt_cache import build_with_timing_cache
    from bfs2.utils.trt_logger import get_trt_logger

    trt_logger = get_trt_logger()
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, trt_logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {errors}")

    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, vram_mb * (1 << 20))

    # Validate input tensor (expect 5D: N, C, D, H, W)
    inp = network.get_input(0)
    if inp.shape is None or len(inp.shape) != 5:
        raise ValueError(f"Expected NCDHW input, got {inp.shape}")

    _, C, _, _, _ = tuple(inp.shape)

    # Dynamic batch profile with fixed spatial dims
    profile = builder.create_optimization_profile()
    min_shape = (1, C, *roi_size)
    opt_shape = (max_batch_size, C, *roi_size)
    max_shape = (max_batch_size, C, *roi_size)
    profile.set_shape(inp.name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    logger.info(
        "Building strongly typed LF TRT engine: roi=%s, input dtype=%s, max_batch=%s, workspace=%sMB",
        roi_size,
        inp.dtype,
        max_batch_size,
        vram_mb,
    )

    engine_blob = build_with_timing_cache(trt, builder, network, config, plan_path)
    if engine_blob is None:
        raise RuntimeError("TRT engine build failed (returned empty blob)")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "wb") as f:
        f.write(bytes(engine_blob))

    logger.info(f"Saved LF TRT engine: {plan_path} ({plan_path.stat().st_size / 1e6:.1f} MB)")


def _load_cached_lf_engine(plan_path: Path, device: torch.device) -> LFTRTEngineModule | None:
    """Load a cached plan; delete it (and its metadata) and return None if this TensorRT cannot.

    A plan only deserializes on the TensorRT version that built it, and a failure
    here used to abort to PyTorch on every run instead of rebuilding.
    """
    if not plan_path.exists():
        return None
    logger.info(f"Loading cached LF TRT engine: {plan_path}")
    try:
        return LFTRTEngineModule(plan_path, device)
    except RuntimeError as exc:
        logger.warning("Cached LF TRT engine %s cannot be loaded (%s); deleting it and rebuilding", plan_path, exc)
        plan_path.unlink(missing_ok=True)
        (plan_path.parent / f"{plan_path.stem}_meta.json").unlink(missing_ok=True)
        return None


def _run_sliding_window_3d(
    inputs: torch.Tensor,
    roi_size: list[int],
    predictor,
    overlap: float = 0.25,
    sw_batch_size: int = 1,
) -> torch.Tensor:
    """Small local sliding-window runner for TRT verification."""
    steps = [max(1, int(r * (1.0 - overlap))) for r in roi_size]
    ranges = []
    for dim_size, roi, step in zip(inputs.shape[2:], roi_size, steps, strict=False):
        starts = list(range(0, max(dim_size - roi, 0) + 1, step))
        if not starts or starts[-1] + roi < dim_size:
            starts.append(max(0, dim_size - roi))
        ranges.append(starts)

    coords = [torch.arange(r, device=inputs.device, dtype=torch.float32) - (r - 1) / 2.0 for r in roi_size]
    grids = torch.meshgrid(*coords, indexing="ij")
    gaussian = torch.zeros(roi_size, device=inputs.device, dtype=torch.float32)
    for grid, sigma in zip(grids, [r / 4.0 for r in roi_size], strict=False):
        gaussian += (grid / max(sigma, 1e-8)) ** 2
    importance = torch.exp(-0.5 * gaussian).clamp(min=1e-3).unsqueeze(0).unsqueeze(0)

    output_sum = torch.zeros((inputs.shape[0], 1, *inputs.shape[2:]), device=inputs.device, dtype=torch.float32)
    weight_sum = torch.zeros_like(output_sum)

    import itertools

    slices_list = [
        tuple(slice(st, st + roi_size[idx]) for idx, st in enumerate(combo)) for combo in itertools.product(*ranges)
    ]
    for batch_start in range(0, len(slices_list), sw_batch_size):
        batch_slices = slices_list[batch_start : batch_start + sw_batch_size]
        patches = [inputs[(slice(None), slice(None)) + sl] for sl in batch_slices]
        batch_input = torch.cat(patches, dim=0) if len(patches) > 1 else patches[0]
        batch_output = predictor(batch_input)
        for idx, sl in enumerate(batch_slices):
            full_sl = (slice(None), slice(None)) + sl
            single_pred = batch_output[idx : idx + 1] if len(batch_slices) > 1 else batch_output
            output_sum[full_sl] += single_pred.float() * importance
            weight_sum[full_sl] += importance

    return output_sum / weight_sum.clamp(min=1e-8)


def _verify_trt_engine_3d(
    reference_model: nn.Module,
    trt_module: nn.Module,
    roi_size: list[int],
    device: torch.device,
    precision: str,
    overlap: float,
    sw_batch_size: int,
    in_channels: int = 1,
) -> tuple[bool, dict[str, float]]:
    """Compare TRT and PyTorch on both a single patch and a stitched volume.

    The volume pass runs at the largest batch, up to ``sw_batch_size``, that fits in the
    free VRAM, measured from the single-patch pass. At the full batch the fp32 pass of the
    64x160x160 nuclei net peaks at 5.8 GB; on an 8 GB GPU that did not fit and the check
    took 28-70 s on every engine load instead of 0.3 s.
    """
    wrapper = _DynUNetWrapper(reference_model).to(device=device, dtype=torch.float32).eval()
    torch.manual_seed(0)

    patch_input = torch.randn(1, in_channels, *roi_size, device=device, dtype=torch.float32)
    volume_shape = [r + max(4, r // 2) for r in roi_size]
    volume_input = torch.randn(1, in_channels, *volume_shape, device=device, dtype=torch.float32)

    with torch.no_grad():
        pytorch_patch, patch_peak_mb = _peak_mb(lambda: wrapper(patch_input), device)
        trt_patch = trt_module(patch_input)
        batch = fit_batch_to_free_vram(sw_batch_size, patch_peak_mb, _usable_vram_mb(device))
        if batch < sw_batch_size:
            logger.info(
                "LF TRT verification: volume pass at batch %d instead of %d to fit free GPU memory "
                "(one patch peaks at %.0f MB)",
                batch,
                sw_batch_size,
                patch_peak_mb,
            )
        pytorch_volume = _run_sliding_window_3d(
            volume_input,
            roi_size=roi_size,
            predictor=wrapper,
            overlap=overlap,
            sw_batch_size=batch,
        )
        trt_volume = _run_sliding_window_3d(
            volume_input,
            roi_size=roi_size,
            predictor=trt_module,
            overlap=overlap,
            sw_batch_size=batch,
        )

    patch_diff = (pytorch_patch.float() - trt_patch.float()).abs()
    volume_diff = (pytorch_volume.float() - trt_volume.float()).abs()
    stats = {
        "patch_max_diff": patch_diff.max().item(),
        "patch_mean_diff": patch_diff.mean().item(),
        "volume_max_diff": volume_diff.max().item(),
        "volume_mean_diff": volume_diff.mean().item(),
    }

    if precision == "fp32":
        ok = stats["patch_max_diff"] <= 0.10 and stats["volume_max_diff"] <= 0.25 and stats["volume_mean_diff"] <= 0.01
    else:
        ok = stats["patch_max_diff"] <= 0.50 and stats["volume_max_diff"] <= 1.00 and stats["volume_mean_diff"] <= 0.03
    return ok, stats


def _save_metadata(
    plan_path: Path,
    inference_args: dict[str, Any],
    head_names: list[str],
    roi_size: list[int],
    precision: str,
    device_id: int = 0,
    in_channels: int = 1,
) -> None:
    """Save metadata JSON alongside the .plan file for cache-first loading."""
    meta = {
        "inference_args": inference_args,
        "head_names": head_names,
        "roi_size": roi_size,
        "in_channels": in_channels,
        "precision": precision,
        "engine_version": LF_TRT_ENGINE_VERSION,
        "gpu": _gpu_cache_subdir(device_id),
        "created": datetime.now(tz=UTC).isoformat(),
    }
    meta_path = plan_path.parent / f"{plan_path.stem}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    logger.info(f"Saved TRT metadata: {meta_path}")


def _load_metadata(meta_path: Path) -> dict[str, Any]:
    """Load metadata JSON for a cached TRT engine."""
    return json.loads(meta_path.read_text())


def compile_lf_model_trt(
    model: nn.Module,
    head_names: list[str],
    inference_args: dict[str, Any],
    cache_dir: Path,
    device_id: int = 0,
    precision: str = "fp16",
    model_name: str = "dynunet",
    allow_build: bool = True,
    in_channels: int = 1,
) -> nn.Module | None:
    """Build or load a cached TRT engine for a label-free DynUNet model.

    On first run, exports to ONNX and builds a TRT engine (~2-5 min).
    On subsequent runs, loads the cached .plan file (instant).
    Returns None on failure (caller falls back to PyTorch). A failed build is
    recorded next to the plan and not retried until more VRAM is free.

    Parameters
    ----------
    model : _CombinedModel
        The backbone+head model to compile.
    head_names : list[str]
        Task head names (used in metadata).
    inference_args : dict
        MONAI sliding_window_inference args (roi_size, sw_batch_size, etc.).
    cache_dir : Path
        Root directory for TRT engine cache.
    device_id : int
        CUDA device ID.
    precision : str
        Preferred engine precision ("fp16" or "fp32").
    model_name : str
        Model name for .plan filename.
    allow_build : bool
        When False, only load an already-cached engine; never export/build one
        (returns None, so the caller can use PyTorch). ``LabelFreePredictor`` loads
        with False and calls again with True on the first prediction, so loading a
        model never blocks on a multi-minute build.
    in_channels : int
        Input channels of the model: 2k+1 brightfield frames for temporal context k.
    """
    from bfs2.segmentation.trt_compile import warn_trt_unavailable_once

    try:
        from bfs2.utils.trt_import import import_tensorrt

        import_tensorrt()
    except ImportError as exc:
        warn_trt_unavailable_once(f"cannot import tensorrt ({type(exc).__name__}: {exc})")
        return None

    if not torch.cuda.is_available():
        warn_trt_unavailable_once("torch.cuda.is_available() is False")
        return None

    try:
        device = torch.device(f"cuda:{device_id}")
        roi_size = inference_args.get("roi_size", [32, 128, 128])
        if isinstance(roi_size, int):
            roi_size = [roi_size] * 3
        overlap = float(inference_args.get("overlap", 0.25))
        sw_batch_size = int(inference_args.get("sw_batch_size", 1))
        max_batch_size = max(1, sw_batch_size)
        engine_dir = cache_dir / _gpu_cache_subdir(device_id)
        precision_order = [precision] if precision == "fp32" else ["fp16", "fp32"]
        export_model = _prepare_model_for_export(model) if allow_build else model
        cache_dir = engine_dir

        for candidate_precision in precision_order:
            plan_path = engine_dir / _plan_filename(
                roi_size,
                candidate_precision,
                model_name,
                max_batch_size,
                in_channels,
            )
            if not allow_build and not plan_path.exists():
                logger.info(
                    "No cached %s TRT engine (%s) and building is disabled here; using PyTorch.",
                    candidate_precision,
                    plan_path.name,
                )
                continue

            torchtrt_module = _compile_with_torch_tensorrt(
                model,
                cache_dir=cache_dir,
                roi_size=roi_size,
                precision=candidate_precision,
                device=device,
                model_name=model_name,
                max_batch_size=max_batch_size,
                in_channels=in_channels,
            )
            if torchtrt_module is not None:
                ok, stats = _verify_trt_engine_3d(
                    model,
                    torchtrt_module,
                    roi_size=roi_size,
                    device=device,
                    precision=candidate_precision,
                    overlap=overlap,
                    sw_batch_size=sw_batch_size,
                    in_channels=in_channels,
                )
                logger.info(
                    "Torch-TensorRT verification (%s): patch_max=%.4f patch_mean=%.6f volume_max=%.4f volume_mean=%.6f",
                    candidate_precision,
                    stats["patch_max_diff"],
                    stats["patch_mean_diff"],
                    stats["volume_max_diff"],
                    stats["volume_mean_diff"],
                )
                if ok:
                    return torchtrt_module
                logger.warning(
                    "Torch-TensorRT module failed verification at precision=%s; falling back to ONNX/TRT builder.",
                    candidate_precision,
                )
                del torchtrt_module
                module_path = _torchtrt_module_path(
                    cache_dir,
                    roi_size,
                    candidate_precision,
                    model_name,
                    max_batch_size,
                    in_channels,
                )
                _remove_cached_torchtrt_module(module_path)

            built_this_run = False
            trt_module = _load_cached_lf_engine(plan_path, device)
            if trt_module is None:
                if not allow_build:
                    # A cached plan existed but could not be loaded (now deleted).
                    continue
                with _build_lock:
                    # Another thread may have built it while we waited.
                    trt_module = _load_cached_lf_engine(plan_path, device)
                    if trt_module is None:
                        free_mb = _free_vram_mb(device_id)
                        if should_skip_failed_build(plan_path, free_mb):
                            # Not `continue`: a failed build raises out of this loop (see the
                            # except below), so fp32 was never tried after it either, and an
                            # fp32 build needs more memory than the fp16 one that ran out.
                            return None
                        workspace_mb = pick_workspace_mb(free_mb)
                        warn_if_low_vram(free_mb)
                        logger.info(
                            f"No cached LF {candidate_precision} engine found — building TRT engine "
                            f"(this takes ~2-5 minutes on first run; workspace={workspace_mb} MB, "
                            f"free VRAM={free_mb} MB)..."
                        )
                        onnx_path = engine_dir / plan_path.name.replace(".plan", ".onnx")
                        try:
                            _export_onnx_3d(export_model, onnx_path, roi_size, device, candidate_precision, in_channels)
                            # Return the ONNX-export copy's cached blocks to the driver
                            # so the builder can use them.
                            gc.collect()
                            torch.cuda.empty_cache()
                            _build_trt_engine_3d(onnx_path, plan_path, roi_size, max_batch_size, vram_mb=workspace_mb)
                        except Exception as build_err:
                            record_failed_build(plan_path, free_mb, workspace_mb, build_err)
                            onnx_path.unlink(missing_ok=True)
                            raise
                        built_this_run = True
                        failed_marker_path(plan_path).unlink(missing_ok=True)
                        if onnx_path.exists():
                            onnx_path.unlink()
                            logger.info("Cleaned up intermediate ONNX file")
                        trt_module = LFTRTEngineModule(plan_path, device)
            ok, stats = _verify_trt_engine_3d(
                model,
                trt_module,
                roi_size=roi_size,
                device=device,
                precision=candidate_precision,
                overlap=overlap,
                sw_batch_size=sw_batch_size,
                in_channels=in_channels,
            )
            logger.info(
                "LF TRT verification (%s): patch_max=%.4f patch_mean=%.6f volume_max=%.4f volume_mean=%.6f",
                candidate_precision,
                stats["patch_max_diff"],
                stats["patch_mean_diff"],
                stats["volume_max_diff"],
                stats["volume_mean_diff"],
            )
            if ok:
                if built_this_run:
                    try:
                        _save_metadata(
                            plan_path, inference_args, head_names, roi_size, candidate_precision, device_id, in_channels
                        )
                    except Exception as meta_err:
                        logger.warning("TRT engine verified but metadata write failed: %s", meta_err)
                return trt_module

            logger.warning(
                "LF TRT engine failed verification at precision=%s; trying a safer precision or falling back to PyTorch.",
                candidate_precision,
            )
            try:
                plan_path.unlink(missing_ok=True)
                meta_path = plan_path.parent / f"{plan_path.stem}_meta.json"
                meta_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove invalid TRT cache: %s", plan_path)
            del trt_module
            torch.cuda.empty_cache()

        if allow_build:
            logger.warning("No verified TensorRT engine could be built for this label-free model")
        return None

    except Exception as e:
        logger.warning(f"TensorRT optimization failed, falling back to PyTorch: {e}")
        return None
