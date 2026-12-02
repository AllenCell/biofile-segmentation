"""TensorRT optimization for Cellpose models.

Provides optional model compilation for faster inference:
- ``compile_model_trt``: ONNX export → TRT engine build → cached .plan (requires tensorrt)

TRT approach follows Cellpose PR #1356 pattern: export model.net to ONNX,
build a TensorRT engine via the Builder API, cache the .plan file to disk.
First run builds the engine (~2 min), subsequent runs load instantly.

TensorRT 11 builds **strongly typed** networks only: ``BuilderFlag.FP16/BF16``,
``OBEY/PREFER_PRECISION_CONSTRAINTS`` and per-layer ``precision`` are gone from
the bindings, so every tensor runs in the dtype the ONNX graph gives it. The
engine's precision is therefore chosen at EXPORT time: the net is exported in
fp16 (or bf16 on request), with any op that must stay fp32 cast around inside
the graph (:class:`KeepOpsInFp32`).
"""

from __future__ import annotations

import contextlib
import copy
import gc
import logging
import threading
from collections.abc import Callable, Collection
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from bfs2.utils.trt_build_policy import (
    MAX_WORKSPACE_MB,
    failed_marker_path,
    pick_workspace_mb,
    record_failed_build,
    should_skip_failed_build,
    warn_if_low_vram,
)

logger = logging.getLogger(__name__)

# TRT dtype → torch dtype mapping (populated at import time if tensorrt available)
_TRT_DTYPE_MAP: dict[int, torch.dtype] = {}

# Bumped whenever an engine built by this module stops being interchangeable with
# one built before. v2: strongly typed engines (TensorRT 11) whose I/O bindings are
# fp16/bf16, where the v1 TensorRT 10 plans took fp32 I/O and cannot be
# deserialized by TensorRT 11 anyway. v3: the style L2 normalization is fp32
# inside the graph (see _export_friendly_make_style); a v2 fp16 engine of a net
# with a computed style can carry the overflow. v4: cpsam fp16 engines are
# exported under autocast (see _export_and_build); a v3 cpsam plan is all-fp16.
# v5: an fp16 export keeps its normalizations (SAM's LayerNorm2d included), attention softmax and
# GELU in fp32 (FP32_ISLAND_FUNCS, _keep_layernorm2d_in_fp32, _Fp32AttentionSoftmax); a dino engine
# built with ``exact=True`` is an fp32 graph with fp16 attention matmuls (_export_and_build); every
# engine is exported from the fp32 checkpoint (_fp32_export_source). A v4 plan may carry
# bf16-rounded weights and runs its GELU, and a v4 dino plan its softmax, in fp16.
TRT_ENGINE_VERSION = 5

CONV_TRANSPOSE_FUNCS: frozenset[Callable[..., Any]] = frozenset(
    {F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d}
)

# Ops a reduced-precision engine computes in fp32 inside the graph. Measured on the H2B Figure 2
# models against eager fp32, on raw low-irradiance stacks (the exact published inputs):
# - Normalizations. cpdino-vitb's residual stream carries activations up to 1842, so a LayerNorm's
#   (x - mean)^2 reaches 3.4e6, 50x fp16's 65504; PyTorch's F.layer_norm accumulates in fp32, a graph
#   op typed fp16 need not. SAM's LayerNorm2d is written out by hand: see _keep_layernorm2d_in_fp32.
# - Softmax. DINOv3 attention concentrates on a few tokens. A TensorRT 10 fp16 engine computing that
#   softmax in fp16 segmented 125 and 28 nuclei where fp32 finds 113 and 20; pinning only the 12
#   softmax layers to fp32 gave 115 and 20.
# - GELU. With norms and softmax in fp32, cpsam's fp16 engine still lifted cellprob just below the
#   threshold by +0.012 to +0.020 logits (PyTorch's fp16 GELU computes in fp32 internally); GELU in
#   fp32 took it to -0.002..+0.000, the spread of eager fp32 with TF32 on and off, for 305 -> 310 ms
#   per batch of 32.
# These islands are needed on TensorRT 11.4 as on 11.1: without them, an 11.4 fp16 cpsam_v2 engine
# segmented 118 and 88 nuclei where fp32 finds 20 and 35, although 11.4's builder logs that it
# forces "Reduce or Pow Layers in FP32".
FP32_ISLAND_FUNCS: frozenset[Callable[..., Any]] = frozenset(
    {F.layer_norm, F.group_norm, F.softmax, torch.softmax, torch.Tensor.softmax, F.gelu}
)


# Per-engine locks for concurrent compile_model_trt calls. ONNX export uses
# torch.onnx._globals.GLOBALS.in_onnx_export, a process-wide flag that gets
# trampled when threads export concurrently. Keyed on
# (engine_dir, model_name, batch_size, bsize) — *without* the precision flag —
# so a thread building bf16 and a thread building fp16 of the same model
# serialize (preventing the bf16→fp16 fallback path from racing fp16 builds).
_compile_locks: dict[str, threading.Lock] = {}
_compile_locks_dict_lock = threading.Lock()

# TensorRT is on by default, so a machine without it reaches the fallback once per model
# instance (every slot on every GPU). Say why once per process instead of once per model.
_unavailable_reasons_logged: set[str] = set()


def warn_trt_unavailable_once(reason: str) -> None:
    """Log at WARNING, once per process and reason, that inference runs on PyTorch."""
    if reason not in _unavailable_reasons_logged:
        _unavailable_reasons_logged.add(reason)
        logger.warning("TensorRT unavailable, running on PyTorch: %s", reason)


def _lock_for_compile(
    engine_dir: Path, model_name: str, batch_size: int, bsize: int, in_channels: int = 3
) -> threading.Lock:
    """Return the lock for a (model, in_channels, batch_size, bsize) build, creating it on first use."""
    key = f"{engine_dir}|{model_name}|c{in_channels}|b{batch_size}|s{bsize}"
    with _compile_locks_dict_lock:
        lock = _compile_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _compile_locks[key] = lock
        return lock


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
    batch_size: int,
    bsize: int,
    use_bfloat16: bool,
    model_name: str = "cpsam",
    in_channels: int = 3,
    exact: bool = False,
) -> str:
    """Build a unique .plan filename encoding the engine configuration.

    ``in_channels`` is appended only when it differs from the cpsam default (3),
    so single-channel denoise engines get a distinct key. ``exact`` (a dino engine
    built as an fp32 graph, see :func:`_export_and_build`) is its own precision label,
    so a fast and an exact engine of one model never share a plan.
    ``TRT_ENGINE_VERSION`` keeps plans from an incompatible earlier build out of the lookup.
    """
    precision = "exact" if exact else ("bf16" if use_bfloat16 else "fp16")
    chan = "" if in_channels == 3 else f"_c{in_channels}"
    return f"{model_name}{chan}_b{batch_size}_{bsize}x{bsize}_{precision}_v{TRT_ENGINE_VERSION}.plan"


def _export_friendly_make_style(x0: torch.Tensor) -> torch.Tensor:
    """Static, ONNX-exportable replacement for Cellpose's ``make_style``.

    Cellpose computes the style vector with
    ``F.avg_pool2d(x0, kernel_size=(x0.shape[-2], x0.shape[-1]))`` — reading the
    kernel size from the tensor shape produces a data-dependent
    ``aten::size -> onnx::Gather`` that ``torch.onnx.export`` rejects
    ("... is not constant"), which is why the denoise/cpsam TRT engine build
    fails and falls back to eager. A full-extent average pool is exactly a
    global average, so ``adaptive_avg_pool2d(x0, 1)`` is numerically identical
    but exports to a static ``GlobalAveragePool``. The L2-style normalization
    below matches Cellpose's ``make_style`` (flatten -> divide by sqrt(sum(sq))).

    The normalization runs in fp32 (a ``Cast -> ... -> Cast`` island in the graph).
    In an fp16 export ``sum(style**2)`` over the 256 style channels exceeds fp16's
    65504 once a tile's mean activation reaches ~16; the style then becomes 0 and
    the whole tile is predicted with the wrong style. That is the suspected cause
    of bright, tile-shaped regions differing by up to ~20000/65535 between a CP3
    denoise TensorRT engine and eager on a real lattice stack.
    """
    style = torch.nn.functional.adaptive_avg_pool2d(x0, 1)
    style = style.flatten(start_dim=1).float()
    style = style / (torch.sum(style**2, dim=1, keepdim=True) ** 0.5)
    return style.to(x0.dtype)


class KeepOpsInFp32(TorchFunctionMode):
    """Run selected torch functions in fp32 while tracing a reduced-precision net.

    A strongly typed TensorRT network has no per-layer precision override, so an op
    that must not run in fp16/bf16 has to be fp32 *in the ONNX graph*. Inside this
    mode each listed function gets its floating-point arguments upcast to fp32 and
    its result cast back to the caller's dtype. Under ``torch.onnx.export`` that
    traces as ``Cast -> Op(fp32) -> Cast``, and the upcast of a parameter is
    constant-folded into an fp32 initializer. It intercepts functional calls too
    (Cellpose's readout calls ``F.conv_transpose2d`` directly, not a module), and
    a torch function mode is thread-local, so a concurrent eager run elsewhere in
    the process is unaffected.
    """

    def __init__(self, funcs: Collection[Callable[..., Any]]):
        super().__init__()
        self._funcs = frozenset(funcs)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in self._funcs:
            return func(*args, **kwargs)

        def _up(value: Any) -> Any:
            return value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value

        out_dtype = args[0].dtype if args and isinstance(args[0], torch.Tensor) else None
        result = func(*(_up(a) for a in args), **{k: _up(v) for k, v in kwargs.items()})
        if out_dtype is None or not isinstance(result, torch.Tensor):
            return result
        return result.to(out_dtype)


class _Fp32AttentionSoftmax(TorchFunctionMode):
    """Trace ``F.scaled_dot_product_attention`` with its softmax in fp32.

    The ONNX exporter decomposes the fused op inside its symbolic function, where
    :class:`KeepOpsInFp32` cannot reach the softmax. This mode writes the same math out
    as ``(q * scale) @ k^T -> softmax(fp32) -> @ v`` so the softmax is an fp32 island.
    The two matmuls run in ``matmul_dtype``: the export dtype by default, or fp16 inside
    an otherwise fp32 graph (the dino backbones, see :func:`_export_and_build`). A call
    with a mask, dropout, causal or grouped-query attention, which no Cellpose 4 backbone
    makes, runs the whole op in fp32 instead.
    """

    def __init__(self, matmul_dtype: torch.dtype | None = None):
        super().__init__()
        self._matmul_dtype = matmul_dtype

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        query, key, value, *rest = args
        options = dict(
            zip(("attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"), rest, strict=False), **kwargs
        )
        if (
            options.get("attn_mask") is not None
            or options.get("dropout_p")
            or options.get("is_causal")
            or options.get("enable_gqa")
        ):
            return func(query.float(), key.float(), value.float(), *rest, **kwargs).to(query.dtype)
        scale = options.get("scale")
        if scale is None:
            scale = query.shape[-1] ** -0.5
        matmul = self._matmul_dtype or query.dtype
        logits = (query * scale).to(matmul) @ key.to(matmul).transpose(-2, -1)
        probs = torch.softmax(logits.float(), dim=-1)
        return (probs.to(matmul) @ value.to(matmul)).to(query.dtype)


def _layernorm2d_fp32_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    """segment_anything's ``LayerNorm2d.forward`` computed in fp32, returned in ``x``'s dtype."""
    h = x.float()
    mean = h.mean(1, keepdim=True)
    var = (h - mean).pow(2).mean(1, keepdim=True)
    h = (h - mean) / torch.sqrt(var + self.eps)
    return (self.weight.float()[:, None, None] * h + self.bias.float()[:, None, None]).to(x.dtype)


def _keep_layernorm2d_in_fp32(net: nn.Module) -> int:
    """Make every segment_anything ``LayerNorm2d`` in ``net`` compute in fp32; return how many.

    cpsam's SAM encoder neck normalizes with ``LayerNorm2d``, written out as
    ``mean`` / ``pow(2)`` / ``sqrt`` rather than ``F.layer_norm``, so neither
    :class:`KeepOpsInFp32` nor PyTorch's fp32 accumulation covers it. On raw
    low-irradiance tiles its input deviates from the channel mean by up to 434, the square
    reaches 188,356 (fp16 max 65504) and becomes ``inf``, and every such token collapses to
    the layer's bias: 50-64% of tokens overflowed, cellprob just below the threshold rose by
    5.8 logits, and the H2B cpsam model segmented 66 and 24 nuclei where fp32 finds 9 and 0.

    Bound with ``MethodType`` so a ``deepcopy`` rebinds it to the copy's own parameters (a
    closure over the module would trace the original's as constants).
    """
    patched = 0
    for module in net.modules():
        cls = type(module)
        if cls.__name__ == "LayerNorm2d" and cls.__module__.startswith("segment_anything"):
            module.forward = MethodType(_layernorm2d_fp32_forward, module)  # type: ignore[method-assign]
            patched += 1
    return patched


def _patch_make_style_for_export(net: nn.Module):
    """Temporarily make ``net.make_style`` ONNX-export-friendly.

    Returns a zero-arg ``restore`` callable that undoes the patch. Handles two
    shapes of Cellpose ``make_style``:

    * a registered **submodule** (an ``nn.Module``) — we override its
      ``forward`` (an instance attribute) and ``del`` it on restore so the
      class method comes back. ``net.make_style = <fn>`` can't be used here
      because ``nn.Module.__setattr__`` only allows Modules/None for a name
      already registered in ``_modules``.
    * a plain **method/attribute** (older variants) — we swap the attribute and
      restore the original reference.

    If ``net`` has no ``make_style``, this is a no-op.
    """
    make_style = getattr(net, "make_style", None)

    if isinstance(make_style, nn.Module):
        make_style.forward = _export_friendly_make_style  # type: ignore[method-assign]

        def _restore() -> None:
            # Remove the instance-level forward override -> class method restored.
            try:
                del make_style.forward  # type: ignore[misc]
            except AttributeError:
                pass

        return _restore

    if callable(make_style):
        net.make_style = _export_friendly_make_style  # type: ignore[assignment, method-assign]

        def _restore() -> None:
            net.make_style = make_style  # type: ignore[method-assign]

        return _restore

    return lambda: None


def _copy_cellpose_runtime_attrs(src_net: nn.Module, dst: nn.Module) -> list[str]:
    """Copy Cellpose's plain scalar net attributes onto the TRT replacement.

    Cellpose's ``run_net`` (and friends) read config attributes straight off
    ``model.net`` — notably ``net.nout`` to size the output array. The TRT
    engine module only implements ``forward``, so those reads raise
    ``AttributeError: 'TRTEngineModule' object has no attribute 'nout'``.

    Copy the source net's simple instance attributes (ints/bools/strings/etc.)
    onto the replacement so the Cellpose call path keeps working. Skips dunder/
    private names, ``nn.Module``/``Tensor`` values (params, buffers, submodules
    — the engine has those baked in), and any name that resolves to a property
    on the destination class (e.g. ``device``/``dtype``). Returns the list of
    copied attribute names (for logging/tests).
    """
    copied: list[str] = []
    for name, value in vars(src_net).items():
        if name.startswith("_"):
            continue
        if isinstance(value, (nn.Module, torch.Tensor)):
            continue
        if isinstance(getattr(type(dst), name, None), property):
            continue
        try:
            setattr(dst, name, value)
        except (AttributeError, TypeError):
            continue
        copied.append(name)
    return copied


class _CPNetWrapper(nn.Module):
    """Wrap Cellpose net to expose exactly (y, style) for ONNX export.

    The style output of Cellpose's ViT backbones is
    ``torch.randn((x.shape[0], 256), dtype=self._dtype)`` — a placeholder the code
    itself labels "maintain the second output of feature size 256 for backwards
    compatibility". It is pure noise that nothing reads. Tracing it emits an ONNX
    ``RandomNormalLike``, which TensorRT rejects outright in bf16
    (``Unsupported data type in randomNormal``) and cannot assign a tactic to even
    in fp16 (``Could not find any implementation for node
    {ForeignNode[...RandomNormalLike_random_generate]}``).

    Replacing a *constant-valued* style with zeros of the same shape/dtype is
    therefore behaviour-preserving — random noise and zeros are equally
    meaningless to every consumer — and removes the node from the graph. A style
    that actually carries information (the Cellpose 3 denoise CPnet computes one
    via ``make_style``) is passed through untouched.
    """

    def __init__(self, net: nn.Module, zero_style: bool = False):
        super().__init__()
        self.net = net
        self.zero_style = zero_style

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, style = self.net(x)[:2]
        if self.zero_style:
            style = torch.zeros_like(style)
        return y, style


def _emits_placeholder_style(net: nn.Module, bsize: int, in_channels: int) -> bool:
    """True when ``net``'s style output is Cellpose's random placeholder.

    Detected behaviourally, not by class name: run the net twice on identical
    input and see whether the style changes. A computed style is deterministic; a
    ``torch.randn`` placeholder is not.

    ``bsize`` must be the tile size the export itself uses. A hardcoded 64 was
    not merely imprecise: ``cpsam``'s position embeddings are fixed at 256x256
    and reject any other input size, so the probe raised, the broad ``except``
    answered ``False``, and the export shipped the ``RandomNormalLike`` node
    TensorRT cannot compile -- silently turning the engine build back into the
    eager fallback this whole helper exists to avoid. ``in_channels`` is the
    export's channel count for the same reason: ``net.nchan`` is not set on every
    backbone, and a probe with the wrong channel count fails the same way.

    ``torch.inference_mode()`` does not disable dropout or batch-norm's running
    statistics, so a net left in training mode can make a *computed* style look
    non-deterministic and get zeroed. Probe in eval mode and restore whatever
    mode the caller had it in.
    """
    was_training = net.training
    try:
        device = next(net.parameters()).device
        probe = torch.zeros(1, in_channels, bsize, bsize, device=device, dtype=next(net.parameters()).dtype)
        net.eval()
        with torch.inference_mode():
            first = net(probe)[1]
            second = net(probe)[1]
        return not torch.equal(first, second)
    except Exception:  # pragma: no cover - probe must never block an export
        # A probe failure is NOT evidence of a computed style -- it is the case
        # that produced an uncompilable engine, so say so rather than failing
        # silently.
        logger.debug("Placeholder-style probe failed at bsize=%d; exporting the style unchanged", bsize, exc_info=True)
        return False
    finally:
        net.train(was_training)


class TRTEngineModule(nn.Module):
    """Wraps a TensorRT .plan engine as a torch.nn.Module.

    Implements the same forward(x) → (y, style) interface as Cellpose's net.
    """

    def __init__(self, plan_path: str | Path, device: torch.device):
        super().__init__()
        from bfs2.utils.trt_import import import_tensorrt

        trt = import_tensorrt()

        self._device = device
        from bfs2.utils.trt_logger import get_trt_logger

        self._logger = get_trt_logger()

        plan_path = str(plan_path)
        with open(plan_path, "rb") as f, trt.Runtime(self._logger) as runtime:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine from {plan_path}")

        self._context = self._engine.create_execution_context()
        self._stream = torch.cuda.Stream(device=device)
        # TRT execution contexts are NOT thread-safe (NVIDIA docs). Multiple
        # threads sharing this TRTEngineModule mutate set_input_shape /
        # set_tensor_address on the shared context and call execute_async_v3
        # on the shared stream — calls collide and hang. Per-instance lock
        # serializes inference within one engine; different engines on
        # different GPUs still run in parallel.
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
        self._output_names: list[str] = []
        self._output_dtypes: list[torch.dtype] = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self._input_name = name
                trt_in_dtype = int(self._engine.get_tensor_dtype(name))
                self._input_dtype = _TRT_DTYPE_MAP.get(trt_in_dtype, torch.float32)
            else:
                self._output_names.append(name)
                trt_dtype = int(self._engine.get_tensor_dtype(name))
                self._output_dtypes.append(_TRT_DTYPE_MAP.get(trt_dtype, torch.float32))

        logger.info(
            f"TRT engine loaded: input={self._input_name} ({self._input_dtype}), "
            f"outputs={self._output_names} ({self._output_dtypes}), device={device}"
        )

    @property
    def device(self) -> torch.device:
        """Expose device so Cellpose internals can access model.net.device."""
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        """Expose input dtype so Cellpose internals can access model.net.dtype."""
        return self._input_dtype

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The engine reads raw bytes at the bound address in ITS input dtype
        # (fp16/bf16 for a strongly typed engine), whatever the caller sends:
        # Cellpose feeds `net.dtype`, but the denoise GPU tiler feeds fp32.
        x = x.to(dtype=self._input_dtype).contiguous()

        # Serialize the context-mutation + execute + synchronize sequence.
        # See _inference_lock comment in __init__.
        with self._inference_lock:
            ctx = self._context

            # Set input shape and bind memory. A rejected shape leaves every
            # dynamic output dim at -1, which otherwise surfaces two lines later as
            # "negative dimension -1" with no hint of the real mismatch.
            if not ctx.set_input_shape(self._input_name, tuple(x.shape)):
                raise RuntimeError(
                    f"TensorRT engine rejected input shape {tuple(x.shape)} for '{self._input_name}': "
                    "its channel count, tile size or batch is outside what the engine was built for"
                )
            ctx.set_tensor_address(self._input_name, x.data_ptr())

            # Allocate output tensors
            outputs = []
            for name, dtype in zip(self._output_names, self._output_dtypes, strict=False):
                shape = tuple(ctx.get_tensor_shape(name))
                out = torch.empty(shape, dtype=dtype, device=self._device)
                ctx.set_tensor_address(name, out.data_ptr())
                outputs.append(out)

            # Execute on dedicated CUDA stream (avoids TRT default-stream overhead)
            self._stream.wait_stream(torch.cuda.current_stream(self._device))
            if not ctx.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError("TRT execute_async_v3 failed")
            self._stream.synchronize()

        # Return (y, style) matching Cellpose interface, in fp32: NumPy has no
        # bfloat16, and every consumer accumulates in fp32 anyway.
        outputs = [out.float() for out in outputs]
        if len(outputs) >= 2:
            return outputs[0], outputs[1]
        return outputs[0], torch.empty(0, device=self._device)


@contextlib.contextmanager
def _net_export_dtype(net: nn.Module, dtype: torch.dtype):
    """Hold ``net`` at ``dtype`` for the duration of an ONNX export, then restore.

    Two things go wrong without this, both only on a bf16 model:

    1. Cellpose's ViT backbones keep the active precision in a plain ``_dtype``
       attribute and emit a placeholder style vector as
       ``torch.randn(..., dtype=self._dtype)`` (``cellpose/vit.py``). ``nn.Module.to()``
       converts parameters and buffers but never touches that attribute, so the
       export traced a **bfloat16** ``RandomNormal`` and TensorRT refused the graph
       with ``INVALID_VALUE: Unsupported data type in randomNormal`` -- i.e.
       ``seg_use_bfloat16=True`` silently disabled TensorRT entirely.
    2. ``_CPNetWrapper(net).to(dtype=...)`` mutates the *caller's* net in place, so a
       failed build left the weights at fp32 while Cellpose kept feeding bf16 inputs
       (``Input type (struct c10::BFloat16) and bias type (float) should be the same``).
       The fallback path was broken by the attempt to optimize it.

    Cellpose exposes a ``dtype`` property whose setter does ``self.to(value)`` and
    updates ``_dtype`` together; use it when present so both stay consistent.
    """
    original = getattr(net, "_dtype", None)
    # getattr on the TYPE, not type(net).__dict__: Cellpose declares the `dtype`
    # property on the CPSAM base and CPDINO inherits it, so a __dict__ lookup
    # misses it and the switch silently no-ops (the export then still traces a
    # bf16 RandomNormal and TensorRT still refuses the graph).
    switched = original is not None and original != dtype and isinstance(getattr(type(net), "dtype", None), property)
    if switched:
        net.dtype = dtype  # type: ignore[assignment]
    try:
        yield
    finally:
        if switched:
            net.dtype = original  # type: ignore[assignment]


def _export_onnx(
    net: nn.Module,
    onnx_path: Path,
    batch_size: int,
    bsize: int,
    device: torch.device,
    dtype: torch.dtype,
    in_channels: int = 3,
    *,
    attention_matmul_dtype: torch.dtype | None = None,
) -> None:
    """Export Cellpose net to ONNX in ``dtype`` with a dynamic batch axis.

    ``dtype`` IS the engine precision: TensorRT 11 builds strongly typed networks
    only, so the engine runs in whatever dtype the ONNX graph carries. A bf16
    export keeps ConvTranspose in fp32 (see :func:`_export_onnx_inner`).
    ``attention_matmul_dtype`` runs the attention matmuls of an fp32 graph in that
    dtype (see :class:`_Fp32AttentionSoftmax`).

    ``in_channels`` is 3 for the segmentation cpsam net and 1 for the
    Cellpose 3 denoise net (``DenoiseModel(nchan=1)``); both share the same
    ``(y, style)`` output interface so the rest of the pipeline is identical.
    """
    # Export from a copy: casting the caller's net to fp16 and back would leave the
    # eager fallback with rounded weights, and a failed build would leave it at the
    # export dtype (the bf16/fp32 mismatch _net_export_dtype's docstring describes).
    # _net_export_dtype keeps Cellpose's own `_dtype` attribute in step with the cast.
    export_net = copy.deepcopy(net).to(device=device, dtype=dtype)
    with _net_export_dtype(export_net, dtype):
        _export_onnx_inner(export_net, onnx_path, batch_size, bsize, device, dtype, in_channels, attention_matmul_dtype)


def _export_onnx_inner(
    net: nn.Module,
    onnx_path: Path,
    batch_size: int,
    bsize: int,
    device: torch.device,
    dtype: torch.dtype,
    in_channels: int,
    attention_matmul_dtype: torch.dtype | None,
) -> None:
    """Body of :func:`_export_onnx`, run inside the dtype scope."""
    zero_style = _emits_placeholder_style(net, bsize, in_channels)
    if zero_style:
        logger.info("Net emits a random placeholder style; exporting it as zeros so TensorRT can compile the graph")
    wrapper = _CPNetWrapper(net, zero_style=zero_style).to(device=device, dtype=dtype).eval()
    dummy = torch.randn(batch_size, in_channels, bsize, bsize, device=device, dtype=dtype)

    # Swap Cellpose's make_style for an export-friendly (static) version during
    # export so the global-average-pool doesn't emit a data-dependent
    # aten::size -> onnx::Gather that torch.onnx.export rejects. Restore the
    # original afterward so eager inference is untouched.
    #
    # In Cellpose, `make_style` is a registered *submodule* (an nn.Module), so
    # `net.make_style = <function>` is rejected by nn.Module.__setattr__. We
    # therefore override the submodule's `forward` (an instance attribute) and
    # delete the override afterward to restore the class method. A plain-method
    # `make_style` (older variants) is handled via the attribute-swap fallback.
    restore_export_patch = _patch_make_style_for_export(net)

    # bf16 only: keep ConvTranspose in fp32. TensorRT/Myelin cannot type a bf16
    # ConvTranspose sitting between Casts ("No matching rules found for input
    # operand types" -> empty engine blob, measured on sm_120 / TensorRT 10.14);
    # NVIDIA's workaround is to run the deconv itself in fp32. On TensorRT 10 that
    # was a per-layer precision pin, which TensorRT 11 no longer has, so the fp32
    # island now lives in the graph. UNVERIFIED on TensorRT 11: strongly typed
    # bf16 was reported to segfault in Myelin on sm_120 under TensorRT 10.x, and
    # nothing here has been built on a GPU -- which is why fp16 stays the default
    # engine precision and bf16 needs `prefer_bf16_engine=True`.
    # A reduced-precision engine computes its normalizations, attention softmax and GELU in fp32
    # (FP32_ISLAND_FUNCS). `net` is the export's own copy, so patching its LayerNorm2d modules
    # leaves the eager model untouched.
    reduced = dtype != torch.float32
    fp32_funcs = set(FP32_ISLAND_FUNCS) if reduced else set()
    if dtype == torch.bfloat16:
        fp32_funcs |= CONV_TRANSPOSE_FUNCS
    if reduced and (patched := _keep_layernorm2d_in_fp32(net)):
        logger.info("Exporting %d LayerNorm2d layer(s) in fp32", patched)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.no_grad(), contextlib.ExitStack() as precision_modes:
            if fp32_funcs:
                precision_modes.enter_context(KeepOpsInFp32(fp32_funcs))
            if reduced or attention_matmul_dtype is not None:
                precision_modes.enter_context(_Fp32AttentionSoftmax(attention_matmul_dtype))
            torch.onnx.export(
                wrapper,
                dummy,
                str(onnx_path),
                opset_version=20,
                dynamo=False,
                input_names=["input"],
                output_names=["y", "style"],
                dynamic_axes={
                    "input": {0: "batch"},
                    "y": {0: "batch"},
                    "style": {0: "batch"},
                },
                do_constant_folding=True,
            )
    finally:
        restore_export_patch()
    logger.info(f"Exported ONNX: {onnx_path}")


def _build_trt_engine(
    onnx_path: Path,
    plan_path: Path,
    batch_size: int,
    bsize: int,
    vram_mb: int = MAX_WORKSPACE_MB,
) -> None:
    """Parse ONNX and build a strongly typed TensorRT engine.

    No precision flags: TensorRT 11 removed them, and the engine runs in the dtypes
    the ONNX graph carries (:func:`_export_onnx`). STRONGLY_TYPED is always on in
    TensorRT 11 (the flag is kept as a deprecated no-op) and is set explicitly so the
    same graph is not silently re-typed by an older TensorRT.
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

    # Validate input tensor
    inp = network.get_input(0)
    if inp.shape is None or len(inp.shape) != 4:
        raise ValueError(f"Expected NCHW input, got {inp.shape}")

    _, C, _, _ = tuple(inp.shape)

    # Dynamic batch profile: [1, batch_size]
    profile = builder.create_optimization_profile()
    min_shape = (1, C, bsize, bsize)
    opt_shape = (batch_size, C, bsize, bsize)
    max_shape = (batch_size, C, bsize, bsize)
    profile.set_shape(inp.name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    logger.info(
        f"Building strongly typed TRT engine: batch=[1,{batch_size}], spatial={bsize}x{bsize}, "
        f"input dtype={inp.dtype}, workspace={vram_mb}MB"
    )

    engine_blob = build_with_timing_cache(trt, builder, network, config, plan_path)
    if engine_blob is None:
        raise RuntimeError("TRT engine build failed (returned empty blob)")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "wb") as f:
        f.write(bytes(engine_blob))

    logger.info(f"Saved TRT engine: {plan_path} ({plan_path.stat().st_size / 1e6:.1f} MB)")


def _export_and_build(
    net: nn.Module,
    engine_dir: Path,
    batch_size: int,
    bsize: int,
    model_name: str,
    in_channels: int,
    device: torch.device,
    bf16: bool,
    exact: bool = False,
) -> Path:
    """Export ``net`` in the engine dtype with its fp32 islands (or, ``exact``, as below), build the plan."""
    plan_path = engine_dir / _plan_filename(batch_size, bsize, bf16, model_name, in_channels, exact)
    onnx_path = plan_path.with_suffix(".onnx")
    try:
        if exact:
            # Dino backbones only (compile_model_trt). DINOv3 carries activations up to 1842
            # in its residual stream, where fp16's step is 1-2, so an fp16 engine moves
            # cellprob just below the threshold on dim raw stacks: +0.022 to +0.136 logits and
            # 1-2 extra nuclei per scene (cpdino 57 vs 56, cpdino-vitb 114 vs 113 and 72 vs
            # 70) on TensorRT 11.1 and 11.4 alike, while denoised stacks match. No fp32 island
            # in an fp16 graph fixed it (norms, softmax, GELU, every Linear). An fp32 graph whose
            # only fp16 ops are the two attention matmuls matched eager fp32 on every tested
            # stack (shift -0.010..+0.008, the spread of eager fp32 with TF32 on and off).
            # Measured on TensorRT 11.4, F2-L-S00 (96x342x351): cpdino 15.9 -> 26.8 s per
            # stack (395 -> 739 ms per batch of 32), cpdino-vitb 8.3 -> 10.1 s (142 -> 236 ms).
            _export_onnx(
                net,
                onnx_path,
                batch_size,
                bsize,
                device,
                torch.float32,
                in_channels,
                attention_matmul_dtype=torch.float16,
            )
        else:
            # v4 exported cpsam under fp16 autocast, which fixed the LayerNorm2d overflow only
            # because `pow` is on autocast's fp32 list, and left GELU in fp16 (+0.012 to +0.017
            # logits on TensorRT 11.1 and 11.4). The islands in _export_onnx_inner cover all of it.
            _export_onnx(
                net, onnx_path, batch_size, bsize, device, torch.bfloat16 if bf16 else torch.float16, in_channels
            )
        # Return the export's cached blocks to the driver, then size the workspace from what
        # is actually free: a fixed 12 GB limit ran 8 GB GPUs out of memory mid-build.
        gc.collect()
        torch.cuda.empty_cache()
        # A bare ``cuda`` is the current device, not GPU 0.
        free_mb = _free_vram_mb(device.index if device.index is not None else torch.cuda.current_device())
        warn_if_low_vram(free_mb)
        _build_trt_engine(onnx_path, plan_path, batch_size, bsize, vram_mb=pick_workspace_mb(free_mb))
    finally:
        # Only the .plan is needed at runtime.
        onnx_path.unlink(missing_ok=True)
    return plan_path


def _fp32_export_source(model: Any) -> nn.Module:
    """``model.net`` with the checkpoint's own fp32 weights, as the source of an engine export.

    ``CellposeModel(use_bfloat16=True)`` casts its net to bf16 when it loads, so exporting
    ``model.net`` baked bf16-rounded weights into the engine, under a plan name that does
    not record it; a later fp32 run then loaded that plan from the cache. Cellpose saves
    checkpoints in fp32, so a net that is not fp32 is reloaded from its checkpoint into a
    copy, and every engine of a checkpoint comes from the same weights.
    """
    net = model.net
    if all(p.dtype == torch.float32 for p in net.parameters()):
        return net
    checkpoint = getattr(model, "pretrained_model", None)
    if not checkpoint or not hasattr(net, "load_model"):
        raise RuntimeError(
            f"The {next(net.parameters()).dtype} net has no checkpoint to reload in fp32 "
            f"(pretrained_model={checkpoint!r}); load the model with use_bfloat16=False to build its engine."
        )
    source = copy.deepcopy(net)
    if isinstance(getattr(type(source), "dtype", None), property):
        source.dtype = torch.float32  # Cellpose's setter also updates its `_dtype`
    else:
        source.float()
    source.load_model(checkpoint, device=next(source.parameters()).device)
    logger.info(
        "Exporting %s from its fp32 checkpoint (the loaded net is %s)", checkpoint, next(net.parameters()).dtype
    )
    return source


def _free_vram_mb(device_id: int) -> int | None:
    """Free VRAM on ``device_id`` in MB, or None if it cannot be queried."""
    try:
        return int(torch.cuda.mem_get_info(device_id)[0] // (1 << 20))
    except Exception:
        return None


def _load_cached_engine(plan_path: Path, device: torch.device) -> TRTEngineModule | None:
    """Load a cached plan; delete it and return None if this TensorRT cannot.

    A plan only deserializes on the TensorRT version that built it (TensorRT 10
    plans fail on 11). Failing here used to abort the whole TRT path to the eager
    fallback on every run, so an unloadable plan is discarded and rebuilt instead.
    """
    if not plan_path.exists():
        return None
    logger.info(f"Loading cached TRT engine: {plan_path}")
    try:
        return TRTEngineModule(plan_path, device)
    except RuntimeError as exc:
        logger.warning("Cached TRT engine %s cannot be loaded (%s); deleting it and rebuilding", plan_path, exc)
        plan_path.unlink(missing_ok=True)
        return None


def _trt_shapes_for_backbone(backbone: str | None) -> tuple[int, int]:
    """(bsize, in_channels) an engine must match for a Cellpose 4 backbone.

    Mirrors cellpose 4.2's own tiling rule (models.py: ``bsize = 256 if
    self.backbone == "sam_vitl" else 384``). cpsam tiles are 3-channel
    256x256; the dino backbones tile at 384x384 and receive the image's own
    channel count — grayscale (1) for every BFS segmentation input. An engine
    built with the wrong static dims fails at runtime with a TRT
    "Static dimension mismatch" error, e.g. cpdino fed [N,1,384,384] into an
    engine expecting [-1,3,256,256].
    """
    if backbone is None or backbone == "sam_vitl":
        return 256, 3
    return 384, 1


def compile_model_trt(
    model: Any,
    cache_dir: Path,
    device_id: int = 0,
    use_bfloat16: bool = True,
    batch_size: int = 64,
    bsize: int | None = None,
    model_name: str = "cpsam",
    in_channels: int | None = None,
    prefer_bf16_engine: bool = False,
    exact: bool = False,
) -> Any:
    """Build or load a TRT engine and replace ``model.net``.

    The engine is fp16 unless ``prefer_bf16_engine=True`` (and ``use_bfloat16``).
    ``use_bfloat16`` alone does NOT produce a bf16 engine. Measured on an RTX PRO
    5000 Blackwell with cpdino, identical real tiles (TensorRT 10, FP16/BF16
    builder flags):

        PyTorch fp32   47.228 ms/tile   1.00x
        PyTorch bf16   24.204 ms/tile   1.95x
        TRT fp16       12.267 ms/tile   3.85x
        TRT bf16       12.365 ms/tile   3.82x

    bf16 engines were 0.8-2.0% SLOWER than fp16 across engine-level, end-to-end
    and net-level runs. So under TensorRT the flag buys nothing; it only sets the
    precision of the **eager fallback**, which Cellpose applies from
    ``CellposeModel(use_bfloat16=...)``. That speed is not free: on a raw
    low-irradiance H2B stack eager bf16 segmented 100 nuclei where fp32 and the fp16
    engine find 113, which is why ``seg_use_bfloat16`` defaults to False. The engine
    itself is always exported from the checkpoint's fp32 weights
    (:func:`_fp32_export_source`), whatever precision the eager net was loaded in.

    The precision is carried by the exported ONNX dtype (TensorRT 11 is strongly
    typed only); the measurements above predate that and have not been repeated
    on a strongly typed engine.

    On first run, exports model.net to ONNX and builds a TRT engine (~2 min).
    On subsequent runs, loads the cached .plan file (instant); a plan this
    TensorRT cannot deserialize is deleted and rebuilt.
    Falls back to unmodified model on any failure.

    Parameters
    ----------
    model : CellposeModel
        Cellpose model instance with ``.net`` attribute.
    cache_dir : Path
        Root directory for TRT engine cache files.
    device_id : int
        CUDA device ID the model runs on.
    use_bfloat16 : bool
        The eager-fallback precision; selects a bf16 engine only together with
        ``prefer_bf16_engine``.
    batch_size : int
        Maximum batch size for the TRT engine (dynamic range [1, batch_size]).
    bsize : int | None
        Tile size (spatial dimensions are fixed at bsize × bsize).
        None (default) derives it from ``model.backbone`` — 256 for cpsam,
        384 for the dino backbones — matching cellpose 4.2's tiling.
    in_channels : int | None
        Input channels for the ONNX dummy input. None (default) derives it
        from ``model.backbone`` (3 for cpsam, 1 for dino). Pass explicitly
        for non-Cellpose-4 nets (Cellpose 3 denoise passes 1). The cache key
        is disambiguated by ``model_name``.
    prefer_bf16_engine : bool
        Build a bf16 engine when ``use_bfloat16`` is also set (unverified on
        TensorRT 11, see :func:`_export_onnx_inner`).
    exact : bool
        For a dino backbone, build an fp32 graph with fp16 attention matmuls whose
        masks match eager fp32 on dim raw stacks too, at about 1.7x the fp16 engine's
        time (``seg_tensorrt_exact``, see :func:`_export_and_build`). Ignored for
        cpsam, whose fp16 engine with its fp32 islands already matches, and for bf16.
    """
    if bsize is None or in_channels is None:
        auto_bsize, auto_channels = _trt_shapes_for_backbone(getattr(model, "backbone", None))
        bsize = auto_bsize if bsize is None else bsize
        in_channels = auto_channels if in_channels is None else in_channels
    try:
        from bfs2.utils.trt_import import import_tensorrt

        import_tensorrt()
    except ImportError as exc:
        warn_trt_unavailable_once(f"cannot import tensorrt ({type(exc).__name__}: {exc})")
        return model

    if not hasattr(model, "net"):
        logger.warning("Model has no .net attribute — cannot apply TensorRT")
        return model

    if not torch.cuda.is_available():
        warn_trt_unavailable_once("torch.cuda.is_available() is False")
        return model

    backbone = str(getattr(model, "backbone", None) or "")
    engine_bf16 = bool(use_bfloat16 and prefer_bf16_engine)

    try:
        device = torch.device(f"cuda:{device_id}")
        engine_dir = cache_dir / _gpu_cache_subdir(device_id)
        # The ENGINE's precision, decided once (engine_bf16 above, engine_exact here):
        # `use_bfloat16` governs the eager fallback, not the engine (see the docstring).
        # Everything below -- the cache key, the export, the log line -- follows these
        # values, so a cached plan can never be mislabelled.
        engine_exact = bool(exact and backbone.startswith("dino") and not engine_bf16)
        plan_path = engine_dir / _plan_filename(batch_size, bsize, engine_bf16, model_name, in_channels, engine_exact)
        # A bf16 request may have fallen back to fp16 on a previous run.
        fp16_plan = engine_dir / _plan_filename(batch_size, bsize, False, model_name, in_channels)

        engine_module = _load_cached_engine(plan_path, device)
        if engine_module is None and engine_bf16:
            engine_module = _load_cached_engine(fp16_plan, device)
        if engine_module is None:
            with _lock_for_compile(engine_dir, model_name, batch_size, bsize, in_channels):
                # Re-check both precision variants — another thread may have built
                # one while we were waiting on the lock.
                engine_module = _load_cached_engine(plan_path, device)
                if engine_module is None and engine_bf16:
                    engine_module = _load_cached_engine(fp16_plan, device)
                if engine_module is None:
                    free_mb = _free_vram_mb(device_id)
                    if should_skip_failed_build(plan_path, free_mb):
                        return model
                    logger.info(
                        "No cached engine found — building TRT engine (this takes ~2 minutes on first run; "
                        "free VRAM=%s MB)...",
                        free_mb,
                    )
                    build_args = (
                        _fp32_export_source(model),
                        engine_dir,
                        batch_size,
                        bsize,
                        model_name,
                        in_channels,
                        device,
                    )
                    try:
                        built_plan = _export_and_build(*build_args, bf16=engine_bf16, exact=engine_exact)
                    except RuntimeError as exc:
                        if not engine_bf16:
                            record_failed_build(plan_path, free_mb, pick_workspace_mb(free_mb), exc)
                            raise
                        # NOT a hardware limitation: Blackwell runs bf16
                        # ConvTranspose natively on its Tensor Cores (cuDNN/CUTLASS
                        # map it to a dgrad matmul). Known TensorRT 10.x compiler
                        # (Myelin) failures on sm_120 are the bf16 deconv+cast typing
                        # error and, for strongly typed bf16, reported segfaults.
                        # Log the REAL error: an earlier message blamed the GPU and
                        # sent readers looking for missing hardware support.
                        logger.warning(
                            "TRT bf16 build failed, retrying with fp16. This is a TensorRT "
                            "compiler (Myelin) limitation on this architecture, not a missing "
                            "GPU capability — fp16 engines are unaffected and equally fast "
                            "here. Underlying error: %s",
                            exc,
                        )
                        try:
                            built_plan = _export_and_build(*build_args, bf16=False)
                        except RuntimeError as fp16_exc:
                            record_failed_build(plan_path, free_mb, pick_workspace_mb(free_mb), fp16_exc)
                            raise
                    failed_marker_path(plan_path).unlink(missing_ok=True)
                    engine_module = TRTEngineModule(built_plan, device)

        # Replace model.net. Carry over Cellpose's plain net config attributes
        # (e.g. nout) so run_net keeps working.
        original_net = model.net
        copied_attrs = _copy_cellpose_runtime_attrs(original_net, engine_module)
        model.net = engine_module
        logger.info(
            f"TRT engine active ({engine_module.dtype} I/O{', exact' if engine_exact else ''}) — model.net "
            f"replaced with TRTEngineModule (carried {len(copied_attrs)} net attr(s): {sorted(copied_attrs)})"
        )
        return model

    except Exception as e:
        logger.warning(f"TensorRT optimization failed, falling back to standard PyTorch: {e}")
        return model
