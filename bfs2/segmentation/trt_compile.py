"""TensorRT and torch.compile optimization for Cellpose models.

Provides optional model compilation for faster inference:
- ``compile_model_trt``: ONNX export → TRT engine build → cached .plan (requires tensorrt)
- ``compile_model_torch``: Standard torch.compile with max-autotune (no extra deps)

TRT approach follows Cellpose PR #1356 pattern: export model.net to ONNX,
build a BF16 TensorRT engine via the Builder API, cache the .plan file to disk.
First run builds the engine (~2 min), subsequent runs load instantly.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# TRT dtype → torch dtype mapping (populated at import time if tensorrt available)
_TRT_DTYPE_MAP: dict[int, torch.dtype] = {}

# Per-engine locks for concurrent compile_model_trt calls. ONNX export uses
# torch.onnx._globals.GLOBALS.in_onnx_export, a process-wide flag that gets
# trampled when threads export concurrently. Keyed on
# (engine_dir, model_name, batch_size, bsize) — *without* the precision flag —
# so a thread building bf16 and a thread building fp16 of the same model
# serialize (preventing the bf16→fp16 fallback path from racing fp16 builds).
_compile_locks: dict[str, threading.Lock] = {}
_compile_locks_dict_lock = threading.Lock()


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
    batch_size: int, bsize: int, use_bfloat16: bool, model_name: str = "cpsam", in_channels: int = 3
) -> str:
    """Build a unique .plan filename encoding the engine configuration.

    ``in_channels`` is appended only when it differs from the cpsam default (3)
    so existing 3-channel segmentation engine caches keep their filenames (no
    needless rebuild), while single-channel denoise engines get a distinct key.
    """
    precision = "bf16" if use_bfloat16 else "fp16"
    chan = "" if in_channels == 3 else f"_c{in_channels}"
    return f"{model_name}{chan}_b{batch_size}_{bsize}x{bsize}_{precision}.plan"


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
    """
    style = torch.nn.functional.adaptive_avg_pool2d(x0, 1)
    style = style.flatten(start_dim=1)
    style = style / (torch.sum(style**2, dim=1, keepdim=True) ** 0.5)
    return style


def _network_creation_flags(trt_module: Any) -> int:
    """Return the ``create_network`` flags for the installed TensorRT version.

    ``EXPLICIT_BATCH`` was removed in TensorRT 10+ (explicit batch is now the
    only mode), so the flag no longer exists on ``NetworkDefinitionCreationFlag``
    there and ``create_network()`` takes no flags. On older TRT (<10) implicit
    batch was still the default, so the flag must be set. Returns the integer
    flag mask to pass to ``builder.create_network``.
    """
    explicit_batch = getattr(trt_module.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    return (1 << int(explicit_batch)) if explicit_batch is not None else 0


def _set_precision_flag(trt_module: Any, config: Any, use_bfloat16: bool) -> str:
    """Set a builder precision flag if the binding exposes one; never fail.

    Precision flags are NOT required to build a valid engine — they are hints.
    Different TensorRT bindings expose different members on ``BuilderFlag``:
    the tensorrt-cu13 11.x wheel observed here exposes neither ``BF16`` nor
    ``FP16`` (recent TensorRT favors strongly-typed networks where precision is
    carried by the ONNX dtypes, not builder flags). Requesting a missing flag
    raised ``AttributeError`` and dropped the whole build back to eager.

    Strategy: prefer BF16 (if requested and present), else FP16 (if present),
    else set nothing and let TensorRT build a default-precision (FP32/TF32)
    engine — still faster than eager via fusion/tactic selection, and it
    actually builds. Returns the precision label selected for logging.
    """
    builder_flag = trt_module.BuilderFlag

    if use_bfloat16:
        bf16_flag = getattr(builder_flag, "BF16", None)
        if bf16_flag is not None:
            config.set_flag(bf16_flag)
            return "bf16"

    fp16_flag = getattr(builder_flag, "FP16", None)
    if fp16_flag is not None:
        config.set_flag(fp16_flag)
        if use_bfloat16:
            logger.warning("TensorRT BuilderFlag.BF16 unavailable in this binding; building FP16 engine instead.")
        return "fp16"

    logger.warning(
        "TensorRT BuilderFlag.BF16/FP16 unavailable in this binding; "
        "building a default-precision (FP32/TF32) engine. Precision is taken "
        "from the ONNX graph (strongly-typed network)."
    )
    return "default"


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
    """Wrap Cellpose net to expose exactly (y, style) for ONNX export."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, style = self.net(x)[:2]
        return y, style


class TRTEngineModule(nn.Module):
    """Wraps a TensorRT .plan engine as a torch.nn.Module.

    Implements the same forward(x) → (y, style) interface as Cellpose's net.
    """

    def __init__(self, plan_path: str | Path, device: torch.device):
        super().__init__()
        import tensorrt as trt

        self._device = device
        self._logger = trt.Logger(trt.Logger.WARNING)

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

        logger.info(f"TRT engine loaded: input={self._input_name}, outputs={self._output_names}, device={device}")

    @property
    def device(self) -> torch.device:
        """Expose device so Cellpose internals can access model.net.device."""
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        """Expose input dtype so Cellpose internals can access model.net.dtype."""
        return self._input_dtype

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Serialize the context-mutation + execute + synchronize sequence.
        # See _inference_lock comment in __init__.
        with self._inference_lock:
            ctx = self._context

            # Set input shape and bind memory
            ctx.set_input_shape(self._input_name, tuple(x.shape))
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

        # Return (y, style) matching Cellpose interface
        if len(outputs) >= 2:
            return outputs[0], outputs[1]
        return outputs[0], torch.empty(0, device=self._device)


def _export_onnx(
    net: nn.Module,
    onnx_path: Path,
    batch_size: int,
    bsize: int,
    device: torch.device,
    dtype: torch.dtype,
    in_channels: int = 3,
) -> None:
    """Export Cellpose net to ONNX with dynamic batch axis.

    ``in_channels`` is 3 for the segmentation cpsam net and 1 for the
    Cellpose 3 denoise net (``DenoiseModel(nchan=1)``); both share the same
    ``(y, style)`` output interface so the rest of the pipeline is identical.
    """
    # Cast model to export dtype (float32) to avoid mismatch when weights are bf16
    wrapper = _CPNetWrapper(net).to(device=device, dtype=dtype).eval()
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

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.no_grad():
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
    use_bfloat16: bool,
    vram_mb: int = 12000,
) -> None:
    """Parse ONNX and build a TensorRT engine with BF16/FP16 precision."""
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(_network_creation_flags(trt))
    parser = trt.OnnxParser(network, trt_logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {errors}")

    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, vram_mb * (1 << 20))

    selected_precision = _set_precision_flag(trt, config, use_bfloat16)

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
        f"Building TRT engine: batch=[1,{batch_size}], spatial={bsize}x{bsize}, "
        f"precision={selected_precision}, vram={vram_mb}MB"
    )

    engine_blob = builder.build_serialized_network(network, config)
    if engine_blob is None:
        raise RuntimeError("TRT engine build failed (returned empty blob)")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "wb") as f:
        f.write(bytes(engine_blob))

    logger.info(f"Saved TRT engine: {plan_path} ({plan_path.stat().st_size / 1e6:.1f} MB)")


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
) -> Any:
    """Build or load a TRT engine and replace ``model.net``.

    On first run, exports model.net to ONNX and builds a TRT engine (~2 min).
    On subsequent runs, loads the cached .plan file (instant).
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
        If True, build BF16 engine; else FP16.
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
    """
    if bsize is None or in_channels is None:
        auto_bsize, auto_channels = _trt_shapes_for_backbone(getattr(model, "backbone", None))
        bsize = auto_bsize if bsize is None else bsize
        in_channels = auto_channels if in_channels is None else in_channels
    try:
        import tensorrt as trt  # noqa: F401
    except ImportError:
        logger.warning("tensorrt not installed — TensorRT optimization disabled. Install with: pip install tensorrt")
        return model

    if not hasattr(model, "net"):
        logger.warning("Model has no .net attribute — cannot apply TensorRT")
        return model

    if not torch.cuda.is_available():
        logger.warning("CUDA not available — TensorRT optimization disabled")
        return model

    try:
        device = torch.device(f"cuda:{device_id}")

        # Build cache path — check both bf16 and fp16 plan files (bf16 may have
        # fallen back to fp16 on a previous run due to unsupported ops)
        engine_dir = cache_dir / _gpu_cache_subdir(device_id)
        plan_name = _plan_filename(batch_size, bsize, use_bfloat16, model_name, in_channels)
        plan_path = engine_dir / plan_name

        # Check for fp16 fallback cache when bf16 was requested
        if not plan_path.exists() and use_bfloat16:
            fp16_plan = engine_dir / _plan_filename(batch_size, bsize, False, model_name, in_channels)
            if fp16_plan.exists():
                logger.info(f"bf16 engine not found but fp16 fallback exists — using {fp16_plan}")
                plan_path = fp16_plan

        if plan_path.exists():
            logger.info(f"Loading cached TRT engine: {plan_path}")
        else:
            with _lock_for_compile(engine_dir, model_name, batch_size, bsize, in_channels):
                # Re-check both precision variants — another thread may have built
                # one while we were waiting on the lock.
                if not plan_path.exists() and use_bfloat16:
                    fp16_plan = engine_dir / _plan_filename(batch_size, bsize, False, model_name, in_channels)
                    if fp16_plan.exists():
                        logger.info(f"TRT engine built by another thread (fp16): {fp16_plan}")
                        plan_path = fp16_plan
                if plan_path.exists():
                    logger.info(f"TRT engine built by another thread, loading: {plan_path}")
                else:
                    logger.info("No cached engine found — building TRT engine (this takes ~2 minutes on first run)...")

                    onnx_path = engine_dir / plan_name.replace(".plan", ".onnx")

                    # Step 1: Export ONNX (use float32 for max compatibility; TRT handles precision)
                    _export_onnx(model.net, onnx_path, batch_size, bsize, device, torch.float32, in_channels)

                    # Step 2: Build TRT engine (try bf16, auto-fallback to fp16)
                    build_bf16 = use_bfloat16
                    try:
                        _build_trt_engine(onnx_path, plan_path, batch_size, bsize, build_bf16)
                    except RuntimeError:
                        if build_bf16:
                            logger.warning(
                                "TRT bf16 build failed (GPU may lack bf16 ConvTranspose support), retrying with fp16..."
                            )
                            build_bf16 = False
                            plan_path = engine_dir / _plan_filename(
                                batch_size, bsize, build_bf16, model_name, in_channels
                            )
                            _build_trt_engine(onnx_path, plan_path, batch_size, bsize, build_bf16)
                        else:
                            raise

                    # Clean up ONNX file (only .plan needed at runtime)
                    if onnx_path.exists():
                        onnx_path.unlink()
                        logger.info("Cleaned up intermediate ONNX file")

        # Step 3: Load engine and replace model.net. Carry over Cellpose's
        # plain net config attributes (e.g. nout) so run_net keeps working.
        original_net = model.net
        engine_module = TRTEngineModule(plan_path, device)
        copied_attrs = _copy_cellpose_runtime_attrs(original_net, engine_module)
        model.net = engine_module
        logger.info(
            f"TRT engine active — model.net replaced with TRTEngineModule "
            f"(carried {len(copied_attrs)} net attr(s): {sorted(copied_attrs)})"
        )
        return model

    except Exception as e:
        logger.warning(f"TensorRT optimization failed, falling back to standard PyTorch: {e}")
        return model


def compile_model_torch(model: Any) -> Any:
    """Wrap ``model.net`` with ``torch.compile(mode='max-autotune')``.

    No extra dependencies required — uses PyTorch's built-in Inductor backend.
    Provides ~1.5× inference speedup via kernel fusion and memory optimization.

    Parameters
    ----------
    model : CellposeModel
        Cellpose model instance with ``.net`` attribute.

    Returns
    -------
    model
        Same model with ``model.net`` replaced by compiled version.
        On failure, returns the original model unchanged.
    """
    if not hasattr(model, "net"):
        logger.warning("Model has no .net attribute — cannot apply torch.compile")
        return model

    try:
        # torch.compile is lazy: Inductor lowering happens on the first forward
        # pass inside Cellpose's eval, NOT here — so a LoweringException would
        # escape this try/except and hard-abort segmentation. Cellpose-SAM's ViT
        # patch-embed (vit.py: F.conv2d(x, proj.weight.data[:, :x.shape[1]])) is a
        # dynamic weight slice that Inductor cannot lower under max-autotune
        # ("TypeError: object() takes no arguments" on aten.convolution.default).
        # suppress_errors makes dynamo fall back to eager on that subgraph instead
        # of raising, so inference still completes.
        import torch._dynamo as _dynamo

        _dynamo.config.suppress_errors = True
        logger.info("Compiling Cellpose model with torch.compile(mode='max-autotune')")
        model.net = torch.compile(model.net, mode="max-autotune")
        logger.info("torch.compile configured — compilation will occur on first inference")
        return model
    except Exception as e:
        logger.warning(f"torch.compile failed, falling back to standard PyTorch: {e}")
        return model
