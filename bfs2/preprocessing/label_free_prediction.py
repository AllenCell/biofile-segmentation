"""
Label-Free Prediction Module for BFS 2.0
=========================================

Loads CytoDL-trained MONAI DynUNet checkpoints for brightfield-to-fluorescence
prediction (nuclei and cell membrane). Supports PyTorch and TensorRT backends.

Integration point: preprocessing step in BFS, runs on raw brightfield BEFORE
denoise/attenuation correction (which only apply to real fluorescence channels).

Directory layout expected:
    models/
      labelfree/
        nuclei/
          config.yaml      # Hydra config from CytoDL training run
          model.ckpt        # Lightning checkpoint
        cell/
          config.yaml
          model.ckpt

Usage in BFS Streamlit UI:
    from label_free_prediction import LabelFreePredictor, label_free_ui, run_label_free_step

Architecture reference (from cyto-dl source):
    - cyto_dl.models.im2im.MultiTaskIm2Im wraps a backbone (monai.networks.nets.DynUNet)
      and task_heads (cyto_dl.nn.BaseHead or cyto_dl.nn.ResBlocksHead)
    - forward(): z = backbone(x); return {task: task_heads[task](z) for task in run_heads}
    - BaseHead.forward() is nn.Identity() for label-free (backbone output IS the prediction)
    - ResBlocksHead.forward() adds conv layers + optional upsampling after backbone
    - Inference uses monai.inferers.sliding_window_inference with roi_size from config
    - Lightning checkpoint state_dict keys: "backbone.*", "task_heads.{head_name}.*"
    - Input normalization: z-score (NormalizeIntensityd channel_wise=True)
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from bfs2.preprocessing.lf_trt_compile import LFTRTEngineModule

import numpy as np
import torch
import torch.nn as nn

from bfs2.utils.trt_cache import label_free_trt_cache_dir

# Used by preload_lf_models and re-exported for back-compat; this torch-heavy
# module is not importable in CI, so the line is excluded from coverage.
from .label_free_selection import (  # pragma: no cover
    _checkpoint_state_dict,
    _derive_dynunet_config_from_ckpt,
    _embedded_dynunet_config,
    select_models_to_run,
)
from .label_free_temporal import (
    TemporalContextMismatchError,
    check_temporal_context,
    n_input_frames,
    resolve_lf_temporal_context,
)
from .label_free_tta import LfTta, predict_d4_xy, resolve_lf_tta
from .label_free_z_resample import pad_z_to, resample_z, resolve_lf_z_resample_factor, to_model_z_grid

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class LabelFreeConfig:
    """Configuration for a single label-free model (nuclei or cell)."""

    config_path: Path | None
    ckpt_path: Path
    # Populated after loading the hydra config
    inference_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LabelFreeSettings:
    """Top-level settings exposed in the BFS UI."""

    enabled: bool = False
    # TensorRT is the default (label_free_backend). An engine is used only once it
    # passes post-build verification against PyTorch; without TensorRT, CUDA or a
    # verified engine, inference runs on PyTorch with AMP.
    backend: Literal["pytorch", "tensorrt"] = "tensorrt"
    model_dir: Path = Path("models/labelfree")
    device: str = "cuda:0"
    # fp16 autocast for PyTorch path
    use_amp: bool = True
    # TensorRT precision
    trt_precision: Literal["fp16", "fp32"] = "fp16"
    # Optional: override roi_size from config (None = use config value)
    roi_size_override: list | None = None
    # Sliding window overlap ratio (0.0-0.5 typical)
    overlap: float = 0.25
    # Number of tiles to batch together during sliding-window inference.
    # TensorRT benefits substantially from values >1 when the engine is built
    # with matching batch support.
    sw_batch_size: int = 4
    # Model variant (e.g., "ZSD_20x_air") — when set, models are loaded
    # from model_dir/{name}/{variant}/ instead of model_dir/{name}/
    model_variant: str = ""
    # voxel_z_um / lf_model_voxel_z_um; None runs the model at the stack's own z spacing
    z_resample_factor: float | None = None
    # lf_temporal_context: brightfield frames on each side of t the model takes (0 = the frame alone)
    temporal_context: int = 0
    # lf_tta: test-time augmentation ("none", or "d4_xy": the mean over the 8 in-plane dihedral transforms)
    tta: LfTta = "none"


def engine_only_model_error(
    config_path: str | Path | None,
    ckpt_path: str | Path,
    device: torch.device | str,
    backend: str,
) -> str | None:
    """Why an engine-only model folder cannot run on ``device`` with ``backend``, else ``None``.

    discover_models hands a folder holding only a TensorRT engine (no checkpoint) to the
    predictor as ``ckpt_path``. Its engine is the only model there, and it runs only through
    the TensorRT backend on a CUDA device; anywhere else there is nothing to load.
    """
    if config_path is not None or not Path(ckpt_path).is_dir():
        return None
    run_device = torch.device(device)
    if run_device.type == "cuda" and backend == "tensorrt":
        return None
    if run_device.type != "cuda":
        need = f"a TensorRT engine runs only on a CUDA GPU, and this run uses {run_device}"
        fix = "or run on a GPU (use_gpu=TRUE) with label_free_backend=tensorrt"
    else:
        need = f"it runs only with label_free_backend=tensorrt, and this run asks for {backend}"
        fix = "or set label_free_backend=tensorrt"
    return (
        f"Label-free model folder {ckpt_path} holds only a TensorRT engine and no checkpoint: {need}. "
        f"Put the model's .ckpt (and config.yaml) in {ckpt_path}, {fix}."
    )


def _trained_temporal_context(ckpt: dict[str, Any], model_cfg: Any = None) -> int:
    """The temporal context a checkpoint was trained with: its hyper_parameters, else its config's, else 0."""
    value = (ckpt.get("hyper_parameters") or {}).get("temporal_context")
    if value is None and model_cfg is not None:
        value = model_cfg.get("temporal_context")
    return int(value or 0)


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


class _CombinedModel(nn.Module):
    """Thin wrapper combining backbone + task_heads for clean forward pass.

    This mirrors MultiTaskIm2Im.forward() (multi_task.py line 122-124):
        z = self.backbone(x)
        return {task: self.task_heads[task](z) for task in run_heads}

    For ONNX/TRT export we flatten to single-head since each label-free
    model (nuclei, cell) has exactly one task head.
    """

    def __init__(self, backbone: nn.Module, task_heads: nn.ModuleDict):
        super().__init__()
        self.backbone = backbone
        self.task_heads = task_heads

    def forward(self, x: torch.Tensor, run_heads: list[str] | None = None):
        z = self.backbone(x)
        heads = run_heads or list(self.task_heads.keys())
        return {task: self.task_heads[task](z) for task in heads}

    def forward_single(self, x: torch.Tensor) -> torch.Tensor:
        """Single-head forward for ONNX export. Returns raw tensor, not dict."""
        z = self.backbone(x)
        head = list(self.task_heads.values())[0]
        return head(z)


class LabelFreePredictor:
    """Loads a CytoDL label-free checkpoint and runs inference.

    Handles:
      - Hydra config parsing to reconstruct DynUNet backbone + task head
      - Lightning checkpoint weight loading (key prefix stripping)
      - Z-score normalization matching CytoDL's NormalizeIntensityd
      - MONAI sliding_window_inference for memory-safe whole-volume prediction
      - Optional TensorRT engine compilation and inference
    """

    tta: LfTta = "none"  # lf_tta; set per instance by __init__

    def __init__(
        self,
        config_path: str | Path | None,
        ckpt_path: str | Path,
        device: torch.device | str = "cuda:0",
        backend: Literal["pytorch", "tensorrt"] = "pytorch",
        trt_precision: str = "fp16",
        roi_size_override: list[int] | None = None,
        overlap: float = 0.25,
        sw_batch_size: int = 4,
        use_amp: bool = True,
        z_resample_factor: float | None = None,
        temporal_context: int = 0,
        tta: LfTta = "none",
    ):
        self.device = torch.device(device)
        self.z_resample_factor = z_resample_factor
        self.tta = tta
        # The checkpoint must have been trained with this many frames on each side of t.
        self.temporal_context = temporal_context
        self.in_channels = n_input_frames(temporal_context)
        engine_only_problem = engine_only_model_error(config_path, ckpt_path, self.device, backend)
        if engine_only_problem:
            raise FileNotFoundError(engine_only_problem)
        if backend == "tensorrt" and self.device.type != "cuda":
            # A TensorRT engine runs only on CUDA. Building one here would target cuda:0
            # while this model and its inputs stay on the CPU.
            logger.info("Label-free on %s: TensorRT needs a CUDA device; using PyTorch.", self.device)
            backend = "pytorch"
        self.backend = backend
        self.use_amp = use_amp
        # TensorRT engines are built lazily on the first predict() when no cached
        # engine exists, so loading a predictor never blocks on a multi-minute build.
        self._trt_build_pending = False
        self._trt_ckpt_path: str | Path | None = None
        self._trt_precision = trt_precision
        # One-patch VRAM peak of the PyTorch path, measured on first use (inf: even that ran
        # out of memory). The batch is re-fitted to the free VRAM on every prediction.
        self._pytorch_patch_mb: float | None = None
        self._pytorch_batch_logged: int | None = None
        self.model: _CombinedModel | None = None
        self.trt_engine: LFTRTEngineModule | None = None
        self.head_names: list[str] = []
        self.inference_args: dict[str, Any] = {}

        # ---- Cache-only TensorRT loading ----
        # Only for an engine-only model folder (discover_models' "TRT cache only"
        # case). A checkpoint file goes through compile_lf_model_trt below, which
        # loads the same cached plan but matches it to the patch size and batch and
        # verifies it against the PyTorch model.
        if backend == "tensorrt" and config_path is None and Path(ckpt_path).is_dir():
            from bfs2.preprocessing.lf_trt_compile import (
                LF_TRT_ENGINE_VERSION,
                LFTRTEngineModule,
                _gpu_cache_subdir,
                _load_metadata,
            )

            device_id = self.device.index or 0
            cache_dir = label_free_trt_cache_dir(ckpt_path) / _gpu_cache_subdir(device_id)
            meta_files = sorted(cache_dir.glob("*_meta.json"), reverse=True)
            other_frame_counts: set[int] = set()
            for meta_path in meta_files:
                meta = _load_metadata(meta_path)
                if meta.get("engine_version") != LF_TRT_ENGINE_VERSION:
                    continue
                if meta.get("precision") != trt_precision:
                    continue
                engine_channels = int(meta.get("in_channels", 1))
                if engine_channels != self.in_channels:
                    other_frame_counts.add(engine_channels)
                    continue
                plan_path = cache_dir / f"{meta_path.stem.replace('_meta', '')}.plan"
                if not plan_path.exists():
                    continue
                self.trt_engine = LFTRTEngineModule(plan_path, self.device)
                self.inference_args = meta.get("inference_args", {})
                self.head_names = meta.get("head_names", [])
                logger.info(f"Label-free model loaded from TRT cache: {plan_path}")
                return
            if other_frame_counts:
                check_temporal_context((min(other_frame_counts) - 1) // 2, temporal_context, ckpt_path)
            raise FileNotFoundError(
                f"Label-free model folder {ckpt_path} has no checkpoint and no usable TensorRT "
                f"engine: none in {cache_dir} matches precision={trt_precision} and engine "
                f"version {LF_TRT_ENGINE_VERSION}. Put the model's .ckpt (and config.yaml) in "
                f"{ckpt_path} so the engine can be rebuilt."
            )

        # ---- Parse hydra config (or auto-derive from checkpoint) ----
        if config_path is None:
            self._load_from_ckpt_only(
                ckpt_path=ckpt_path,
                roi_size_override=roi_size_override,
                overlap=overlap,
                sw_batch_size=sw_batch_size,
                backend=backend,
                trt_precision=trt_precision,
            )
            return

        from omegaconf import OmegaConf

        # Register CytoDL's custom resolver if not already present
        if not OmegaConf.has_resolver("kv_to_dict"):
            OmegaConf.register_new_resolver(
                "kv_to_dict",
                lambda lst: {item[0]: item[1] for item in lst},
            )

        cfg = OmegaConf.load(str(config_path))

        # Handle both full experiment config (has model key) and model-only config
        model_cfg = cfg.model if "model" in cfg else cfg

        # Resolve interpolations only on the model subtree to avoid
        # errors from Lightning logger keys like "model/params/total"
        try:
            OmegaConf.resolve(model_cfg)
        except Exception:
            logger.debug("Could not fully resolve config interpolations, continuing with partial resolution")

        # ---- Extract inference args ----
        # to_container's return is a union (dict | list | str | None | Any), so the
        # dict operations below are unchecked without narrowing it. A config whose
        # inference_args is a scalar or list would otherwise fail on the first
        # subscript with a bare TypeError naming neither the config nor the key.
        raw_inf_args = OmegaConf.to_container(model_cfg.get("inference_args", {}), resolve=True)
        if not isinstance(raw_inf_args, dict):
            raise TypeError(
                f"Label-free config 'inference_args' must be a mapping, got "
                f"{type(raw_inf_args).__name__} ({raw_inf_args!r:.60}). Fix the "
                f"inference_args block in the model config."
            )
        inf_args: dict[str, Any] = dict(raw_inf_args)
        # Apply user overrides from UI (always take precedence)
        if roi_size_override is not None:
            inf_args["roi_size"] = roi_size_override
        inf_args["sw_batch_size"] = max(1, sw_batch_size)
        inf_args["overlap"] = overlap
        inf_args.setdefault("mode", "gaussian")
        inf_args.setdefault("progress", False)
        # Remove 'overlap' default of 0 from config if we want a real overlap
        if "overlap" in inf_args and inf_args["overlap"] == 0 and overlap > 0:
            inf_args["overlap"] = overlap
        self.inference_args = inf_args
        logger.info(
            f"Label-free inference args: roi_size={inf_args.get('roi_size')}, "
            f"sw_batch_size={inf_args.get('sw_batch_size')}, "
            f"overlap={inf_args.get('overlap')}, backend={backend}"
        )

        # ---- Instantiate backbone + heads from config ----
        from hydra.utils import instantiate

        backbone = instantiate(model_cfg.backbone)

        # task_heads in config may be wrapped via kv_to_dict resolver
        # Handle both dict-of-dicts and already-instantiated forms
        raw_heads = model_cfg.get("task_heads", {})
        if hasattr(raw_heads, "items"):
            task_heads_cfg = raw_heads
        else:
            # kv_to_dict format: list of [key, value] pairs
            task_heads_cfg = {item[0]: item[1] for item in raw_heads}

        task_heads = {}
        for name, head_cfg in task_heads_cfg.items():
            try:
                task_heads[name] = instantiate(head_cfg)
            except Exception:
                # If head_cfg is nested (has 'head' subkey from _aux resolution)
                try:
                    if hasattr(head_cfg, "head"):
                        task_heads[name] = instantiate(head_cfg.head)
                        continue
                except Exception:
                    pass
                # Fallback: CytoDL BaseHead is nn.Identity for forward pass
                # (loss/postprocess are training-only). Weights are loaded
                # from checkpoint, so this placeholder gets overwritten.
                task_heads[name] = nn.Identity()
                logger.warning(
                    f"Could not instantiate head '{name}' from config "
                    f"(cyto_dl not installed?), using nn.Identity placeholder. "
                    f"Checkpoint weights will be loaded on top."
                )

        self.model = _CombinedModel(backbone, nn.ModuleDict(task_heads))
        self.head_names = list(task_heads.keys())

        # ---- Load Lightning checkpoint weights ----
        logger.info(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = _checkpoint_state_dict(ckpt, ckpt_path, config_path=config_path)
        # An epoch snapshot carries no hyper_parameters; the config.yaml written beside it does.
        check_temporal_context(_trained_temporal_context(ckpt, model_cfg), temporal_context, ckpt_path)

        # State dict keys from MultiTaskIm2Im are "backbone.*" and
        # "task_heads.{name}.*" directly (no extra model. prefix), because
        # MultiTaskIm2Im assigns self.backbone and self.task_heads as direct
        # attributes of the LightningModule.
        #
        # Our _CombinedModel has the same attribute names, so keys should
        # match directly. But we handle a possible "model." prefix just in case
        # a different training setup was used.
        cleaned = {}
        for k, v in state_dict.items():
            # Skip optimizer states, metric states, etc.
            if not (k.startswith("backbone.") or k.startswith("task_heads.")):
                # Check for model. prefix wrapper
                if k.startswith("model.backbone.") or k.startswith("model.task_heads."):
                    cleaned[k.replace("model.", "", 1)] = v
                # else: skip non-model keys (metrics, optimizer states, etc.)
            else:
                cleaned[k] = v

        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if missing and "state_dict" not in ckpt:
            # A snapshot carries nothing to check the config against, and a layer it does not fill stays random.
            raise ValueError(
                f"Epoch snapshot {ckpt_path} does not supply {len(missing)} weight(s) of the model that "
                f"{config_path} describes (e.g. {missing[:3]!r}); those would be randomly initialised. Load it "
                f"with the config.yaml its own training run wrote."
            )
        if missing:
            logger.warning(f"Missing keys in checkpoint: {missing[:10]}...")
        if unexpected:
            logger.warning(f"Unexpected keys in checkpoint: {unexpected[:10]}...")

        # Cross-check inference_args with checkpoint hyper_parameters.
        # The config.yaml may be from a different training run than the
        # checkpoint — the checkpoint's embedded hparams are authoritative.
        ckpt_hparams = ckpt.get("hyper_parameters", {})
        ckpt_inf = ckpt_hparams.get("inference_args", {})
        if ckpt_inf:
            ckpt_roi = ckpt_inf.get("roi_size")
            cfg_roi = self.inference_args.get("roi_size")
            if ckpt_roi and cfg_roi and list(ckpt_roi) != list(cfg_roi):
                if roi_size_override is not None:
                    # User explicitly set roi_size — keep it
                    logger.info(f"Using user roi_size_override={cfg_roi} (checkpoint has {ckpt_roi})")
                else:
                    # No user override — checkpoint is authoritative
                    logger.warning(
                        f"Config roi_size={cfg_roi} differs from checkpoint "
                        f"hyper_parameters roi_size={ckpt_roi}. "
                        f"Using checkpoint value (authoritative)."
                    )
                    self.inference_args["roi_size"] = list(ckpt_roi)
            # Also prefer checkpoint overlap if present
            ckpt_overlap = ckpt_inf.get("overlap")
            if ckpt_overlap is not None:
                self.inference_args["overlap"] = ckpt_overlap

        self.model.eval().to(self.device)
        logger.info(
            f"Label-free model loaded: backbone={type(backbone).__name__}, "
            f"heads={self.head_names}, device={self.device}, backend={backend}"
        )

        if backend == "tensorrt":
            self._init_trt_engine(ckpt_path, trt_precision)

    def _compile_trt(self, allow_build: bool) -> Any:
        from bfs2.preprocessing.lf_trt_compile import compile_lf_model_trt

        assert self.model is not None and self._trt_ckpt_path is not None
        return compile_lf_model_trt(
            model=self.model,
            head_names=self.head_names,
            inference_args=self.inference_args,
            cache_dir=label_free_trt_cache_dir(self._trt_ckpt_path),
            device_id=self.device.index or 0,
            precision=self._trt_precision,
            model_name=Path(self._trt_ckpt_path).parent.name,
            allow_build=allow_build,
            in_channels=self.in_channels,
        )

    def _init_trt_engine(self, ckpt_path: str | Path, trt_precision: str) -> None:
        """Load a cached engine now; otherwise defer the build to the first predict()."""
        self._trt_ckpt_path = ckpt_path
        self._trt_precision = trt_precision
        self.trt_engine = self._compile_trt(allow_build=False)
        if self.trt_engine is None:
            self._trt_build_pending = True
            logger.info("No cached TensorRT engine yet; it will be built on first prediction (cached afterwards).")

    def _build_trt_engine_on_demand(self) -> None:
        """Build (or load) the engine at first use. A failure falls back to PyTorch for good."""
        self._trt_build_pending = False
        self.trt_engine = self._compile_trt(allow_build=True)
        if self.trt_engine is None:
            # compile_lf_model_trt already logged the reason at WARNING.
            logger.info("No verified TensorRT engine for this label-free model; using PyTorch.")

    def _load_from_ckpt_only(
        self,
        ckpt_path: str | Path,
        roi_size_override: list[int] | None,
        overlap: float,
        sw_batch_size: int,
        backend: Literal["pytorch", "tensorrt"],
        trt_precision: str,
    ) -> None:
        """Load a DynUNet backbone from a checkpoint that has no config.yaml.

        The checkpoint must contain only backbone.* weights (no task_heads.*). An epoch snapshot (weights
        only) is refused: it loads with the config.yaml of its run.

        The architecture comes from ``hyper_parameters.backbone`` when the checkpoint carries it
        (exact), and is derived from the weight tensor shapes otherwise (inferred). Prefer the
        embedded config: **strides are invisible in a state_dict** -- two DynUNets differing only
        in ``strides`` have identical keys AND identical tensor shapes, so ``load_state_dict``
        accepts a wrong guess and the mismatch only surfaces later as an opaque size error inside
        ``forward``. ``_derive_dynunet_config_from_ckpt`` has to assume ``[1] + [2] * (n - 1)``,
        which is right for the released label-free models and wrong for anything else.

        Inference args come from ``hyper_parameters.inference_args``.
        """
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = _checkpoint_state_dict(ckpt, ckpt_path, config_path=None)
        check_temporal_context(_trained_temporal_context(ckpt), self.temporal_context, ckpt_path)

        task_head_keys = [k for k in state_dict if k.startswith("task_heads.")]
        if task_head_keys:
            raise ValueError(
                f"config_path is required: checkpoint contains task_heads weights "
                f"({task_head_keys[:3]!r}…) whose architecture cannot be auto-derived. "
                f"Provide the config.yaml from the training run."
            )

        dynunet_cfg = _embedded_dynunet_config(ckpt)
        if dynunet_cfg is not None:
            logger.info(f"Using the architecture embedded in the checkpoint: {ckpt_path}")
        else:
            logger.info(f"No config.yaml and no embedded architecture — deriving from weights: {ckpt_path}")
            dynunet_cfg = _derive_dynunet_config_from_ckpt(state_dict)
        from monai.networks.nets.dynunet import DynUNet

        backbone = DynUNet(**dynunet_cfg)
        task_heads: dict[str, nn.Module] = {"seg": nn.Identity()}
        self.model = _CombinedModel(backbone, nn.ModuleDict(task_heads))
        self.head_names = ["seg"]

        ckpt_inf: dict[str, Any] = dict(ckpt.get("hyper_parameters", {}).get("inference_args", {}))
        if roi_size_override is not None:
            ckpt_inf["roi_size"] = roi_size_override
        ckpt_inf["sw_batch_size"] = max(1, sw_batch_size)
        ckpt_inf["overlap"] = overlap
        ckpt_inf.setdefault("mode", "gaussian")
        ckpt_inf.setdefault("progress", False)
        self.inference_args = ckpt_inf
        logger.info(
            f"Label-free inference args (ckpt): roi_size={ckpt_inf.get('roi_size')}, "
            f"sw_batch_size={ckpt_inf.get('sw_batch_size')}, "
            f"overlap={ckpt_inf.get('overlap')}, backend={backend}"
        )

        cleaned = {k: v for k, v in state_dict.items() if k.startswith("backbone.")}
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if unexpected:
            logger.warning(f"Unexpected keys in ckpt-only load: {unexpected[:5]!r}…")
        # MISSING keys mean the architecture we built has parameters the checkpoint does not,
        # so torch left them randomly initialised. That silently produces a model that runs and
        # returns plausible-looking garbage, which is strictly worse than refusing to load.
        # (The Identity task head is parameter-free, so nothing legitimately goes missing here.)
        if missing:
            raise ValueError(
                f"Checkpoint {ckpt_path} does not supply {len(missing)} weight(s) required by the "
                f"architecture it was loaded with (e.g. {missing[:3]!r}); those would be randomly "
                f"initialised. The architecture is wrong for these weights -- pass the config.yaml "
                f"from the training run."
            )

        self.model.eval().to(self.device)
        logger.info(
            f"Label-free model loaded (ckpt-only): DynUNet{dynunet_cfg}, heads={self.head_names}, device={self.device}"
        )

        if backend == "tensorrt":
            self._init_trt_engine(ckpt_path, trt_precision)

    # ------------------------------------------------------------------
    # PyTorch inference
    # ------------------------------------------------------------------

    def _forward_for_sliding_window(self, x: torch.Tensor, run_heads: list[str]):
        """Matches the signature expected by monai.inferers.sliding_window_inference
        when called as predictor(inputs, run_heads=run_heads).

        See multi_task.py line 134:
            sliding_window_inference(
                inputs=..., predictor=self.forward, run_heads=run_heads, ...
            )
        """
        assert self.model is not None
        return self.model(x, run_heads)

    @staticmethod
    def _rescale_to_uint16(volume: np.ndarray) -> np.ndarray:
        """Rescale z-score model output to uint16 range.

        Uses percentile clipping (0.1%-99.9%) to avoid outlier stretching,
        then linearly maps to [0, 65535]. Matches the effect of CytoDL's
        ActThreshLabel(rescale_dtype=numpy.uint16) postprocessing.
        """
        lo = np.percentile(volume, 0.1)
        hi = np.percentile(volume, 99.9)
        if hi - lo < 1e-8:
            return np.zeros_like(volume, dtype=np.uint16)
        clipped = np.clip(volume, lo, hi)
        scaled = (clipped - lo) / (hi - lo) * 65535.0
        return scaled.astype(np.uint16)

    def _autocast(self):
        return (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp and self.device.type == "cuda"
            else _nullcontext()
        )

    def _measure_pytorch_patch_mb(self) -> float:
        """VRAM peak of one PyTorch patch forward, in MB; inf if even that runs out of memory."""
        from bfs2.preprocessing.lf_trt_compile import _peak_mb

        roi = self.inference_args.get("roi_size", [32, 128, 128])
        roi = [roi] * 3 if isinstance(roi, int) else list(roi)
        try:
            probe = torch.zeros(1, self.in_channels, *roi).to(self.device)  # moved like predict()'s own input
            with torch.no_grad(), self._autocast():
                _, per_patch_mb = _peak_mb(
                    lambda: self._forward_for_sliding_window(probe, self.head_names), self.device
                )
        except torch.cuda.OutOfMemoryError:
            logger.warning("Label-free probe patch ran out of GPU memory; using sliding-window batch 1.")
            torch.cuda.empty_cache()
            return float("inf")
        return per_patch_mb if per_patch_mb is not None else 0.0

    def _fit_pytorch_sw_batch(self) -> int:
        """The PyTorch sliding-window batch: ``sw_batch_size``, reduced if it does not fit in VRAM.

        The one-patch peak is measured once per predictor; the batch is re-fitted to the free
        VRAM on every prediction, since other work on the GPU changes it. On an 8 GB GPU a
        batch that does not fit does not fail, it thrashes, and per-patch inference gives the
        same result.
        """
        from bfs2.preprocessing.lf_trt_compile import _usable_vram_mb
        from bfs2.utils.trt_build_policy import fit_batch_to_free_vram

        requested = max(1, int(self.inference_args.get("sw_batch_size", 1)))
        if self.device.type != "cuda" or requested == 1:
            return requested
        if self._pytorch_patch_mb is None:
            self._pytorch_patch_mb = self._measure_pytorch_patch_mb()
        batch = fit_batch_to_free_vram(requested, self._pytorch_patch_mb, _usable_vram_mb(self.device))
        if batch < requested and batch != self._pytorch_batch_logged:
            logger.info(
                "Label-free PyTorch inference at sliding-window batch %d instead of %d to fit free GPU memory "
                "(one patch peaks at %.0f MB)",
                batch,
                requested,
                self._pytorch_patch_mb,
            )
        self._pytorch_batch_logged = batch
        return batch

    def _predict_pytorch_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        batch = self._fit_pytorch_sw_batch()
        with self._autocast():
            return _sliding_window_inference(
                inputs=tensor,
                predictor=self._forward_for_sliding_window,
                run_heads=self.head_names,
                **{**self.inference_args, "sw_batch_size": batch},
            )

    @torch.no_grad()
    def predict(self, brightfield: np.ndarray, *, return_float: bool = False) -> np.ndarray:
        """Run label-free prediction on a raw brightfield volume.

        Parameters
        ----------
        brightfield : np.ndarray
            Raw brightfield z-stack, shape (Z, Y, X); with ``temporal_context`` k > 0 the frames
            t-k..t+k stacked oldest first, shape (2k+1, Z, Y, X). No preprocessing needed -
            this method z-scores each frame on its own to match the
            NormalizeIntensityd(channel_wise=True) transform from CytoDL's
            data config (labelfree.yaml predict transforms).
        return_float : bool
            If True, return raw float32 output (skip uint16 rescaling).
            Useful for constant rescaling where the user sets out_min/out_max.

        Returns
        -------
        np.ndarray
            Predicted fluorescence volume, shape (Z, Y, X) -- the input's own planes, also
            when ``z_resample_factor`` runs the model on a resampled z grid.
            float32 if return_float=True, else uint16.
        """
        frames = brightfield[None] if brightfield.ndim == 3 else brightfield
        if frames.ndim != 4 or frames.shape[0] != self.in_channels:
            raise ValueError(
                f"This label-free model takes {self.in_channels} brightfield frame(s) (temporal context "
                f"{self.temporal_context}), got an input of shape {brightfield.shape}. Pass one (Z, Y, X) stack, "
                f"or with temporal context k the frames t-k..t+k stacked oldest first as (2k+1, Z, Y, X)."
            )
        # Build the TensorRT engine now, before this volume occupies GPU memory.
        if self._trt_build_pending:
            self._build_trt_engine_on_demand()

        n_z = frames.shape[1]
        channels = []
        own_planes = slice(None)
        for frame in frames:
            x = frame.astype(np.float32)
            if self.z_resample_factor is not None:
                x = to_model_z_grid(x, self.z_resample_factor)

            # Z-score normalize (matches NormalizeIntensityd channel_wise=True)
            mean = x.mean()
            std = x.std()
            if std < 1e-8:
                logger.warning("Input brightfield has near-zero std, skipping normalization")
                std = 1.0
            x = (x - mean) / std
            if self.z_resample_factor is not None:
                # A coarser model grid can leave the stack shallower than the patch; the window does not pad.
                roi = self.inference_args.get("roi_size", 1)
                x, own_planes = pad_z_to(x, roi if isinstance(roi, int) else int(roi[0]))
            channels.append(x)
        x = channels[0][None] if len(channels) == 1 else np.stack(channels)

        # Shape: (1, C, Z, Y, X) - batch dim + one channel per brightfield frame
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)

        use_engine = self.backend == "tensorrt" and self.trt_engine is not None

        def infer(t: torch.Tensor) -> torch.Tensor:
            nonlocal use_engine
            if use_engine:
                try:
                    return _sliding_window_inference(
                        inputs=t,
                        predictor=lambda x, **_kw: self.trt_engine(x),
                        **self.inference_args,
                    )
                except Exception as e:
                    logger.warning(f"TensorRT inference failed for this volume, falling back to PyTorch: {e}")
                    use_engine = False  # the rest of this volume's passes (lf_tta) run on PyTorch too
            return self._predict_pytorch_tensor(t)

        if self.tta == "d4_xy":
            # The mean over the 8 in-plane dihedral transforms, each mapped back (label_free_tta). Odd rotations swap
            # Y and X, and a TensorRT engine takes one patch shape, so the patch has to be square in the plane.
            roi = self.inference_args.get("roi_size")
            if roi is not None and len(roi) == 3 and roi[1] != roi[2]:
                raise ValueError(
                    f"lf_tta=d4_xy rotates the stack by 90 degrees in Y/X and needs a patch that is square in Y and "
                    f"X; the patch is {tuple(roi)}. Set lf_roi_size to a square patch (e.g. {roi[0]},{roi[1]},{roi[1]})"
                    f", or lf_tta=none."
                )
            pred = predict_d4_xy(infer, tensor)
        else:
            pred = infer(tensor)

        # Use explicit indexing to remove only batch/channel dims (0, 1),
        # preserving the Z axis for single-slice inputs (avoids over-squeeze).
        result = pred[0, 0].cpu().float().numpy()
        if self.z_resample_factor is not None:
            result = resample_z(result[own_planes], n_z)

        if return_float:
            return result

        # Model outputs z-score normalized values (training normalizes both
        # source and target with NormalizeIntensityd). Rescale to uint16 to
        # match CytoDL's ActThreshLabel postprocessing.
        return self._rescale_to_uint16(result)

    def close(self) -> None:
        """Release CUDA-backed model state deterministically."""
        engine = self.trt_engine
        self.trt_engine = None
        if engine is not None:
            try:
                close = getattr(engine, "close", None)
                if callable(close):
                    close()
            except Exception as e:
                logger.warning(f"Failed to close label-free TensorRT engine cleanly: {e}")

        self.model = None
        self.head_names = []
        self.inference_args = {}

        try:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.set_device(self.device)
                torch.cuda.synchronize(self.device)
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def rescale_float_to_uint16(
        volume: np.ndarray,
        out_min: float,
        out_max: float,
        *,
        transfer: str = "linear",
        gamma: float = 1.0,
        log_k: float = 10.0,
    ) -> np.ndarray:
        """Rescale a float32 volume to uint16 between constant ``out_min``/``out_max``.

        The default ``transfer="linear"`` is the historical behaviour and is what the
        preprocessing path uses.

        A linear stretch is a poor fit when the model output has a long, thin high tail, which
        the label-free cell predictions do: measured on a held-out CAAX stack the in-mask median
        is 0.583 while the maximum is 7.99 (a 13.7x spread), so a white point high enough to stop
        clipping cell interiors pushes the bulk of the structure into the bottom eighth of the
        uint16 range -- and Cellpose's flow field is driven by gradient ACROSS the interior, not
        by unclipped peaks. The non-linear transfers let you raise the white point without paying
        that: they expand the low/mid range where the structure actually lives.

        Parameters
        ----------
        volume : np.ndarray
            Float32 model output.
        out_min : float
            Values at or below this become 0.
        out_max : float
            Values at or above this become 65535.
        transfer : str
            ``"linear"`` (default), ``"gamma"`` or ``"log"``. Applied to the normalized
            ``[0, 1]`` value, so ``out_min``/``out_max`` keep their meaning in every mode.
        gamma : float
            Exponent for ``transfer="gamma"``. **Below 1 brightens** (expands the dark end):
            0.5 is a square root, mapping a normalized 0.12 to 0.35. Ignored otherwise.
        log_k : float
            Curvature for ``transfer="log"``: ``log1p(log_k * t) / log1p(log_k)``. Larger is a
            stronger low-end expansion. Ignored otherwise.

        Returns
        -------
        np.ndarray
            uint16 volume.

        Raises
        ------
        ValueError
            On an unknown ``transfer``, a non-positive ``gamma``, or a non-positive ``log_k`` --
            silently falling back to linear would report a curve that never ran.
        """
        if out_max - out_min < 1e-8:
            return np.zeros_like(volume, dtype=np.uint16)
        clipped = np.clip(volume, out_min, out_max)
        t = (clipped - out_min) / (out_max - out_min)
        # clip() maps +/-inf into range but passes NaN through, and a NaN cast to
        # uint16 is undefined (platform-dependent garbage), so pin it to 0.
        np.nan_to_num(t, copy=False, nan=0.0)
        if transfer == "linear":
            curved = t
        elif transfer == "gamma":
            if gamma <= 0:
                raise ValueError(f"gamma must be > 0 for transfer='gamma', got {gamma}.")
            curved = np.power(t, gamma)
        elif transfer == "log":
            if log_k <= 0:
                raise ValueError(f"log_k must be > 0 for transfer='log', got {log_k}.")
            curved = np.log1p(log_k * t) / np.log1p(log_k)
        else:
            raise ValueError(f"Unknown transfer {transfer!r}; expected 'linear', 'gamma' or 'log'.")
        return (curved * 65535.0).astype(np.uint16)


# ---------------------------------------------------------------------------
# Null context manager for Python < 3.10 compat
# ---------------------------------------------------------------------------


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


# ---------------------------------------------------------------------------
# Sliding window inference (replaces monai.inferers.sliding_window_inference)
# ---------------------------------------------------------------------------


def tile_starts(spatial_shape: tuple[int, ...], roi: tuple[int, ...], overlap: float) -> list[tuple[int, ...]]:
    """Deterministic per-dim tile start coords covering the volume.

    Uses the same step/end-cover rule as sliding-window inference:
    ``step = max(1, int(r * (1 - overlap)))`` per dim, and always appends
    ``max(0, d - r)`` so the far edge is covered. Returns the
    ``itertools.product`` of the per-dim start lists.
    """
    ranges: list[list[int]] = []
    for dim_size, r in zip(spatial_shape, roi, strict=False):
        s = max(1, int(r * (1.0 - overlap)))
        starts = list(range(0, max(dim_size - r, 0) + 1, s))
        # Ensure last window covers the end
        if not starts or starts[-1] + r < dim_size:
            starts.append(max(0, dim_size - r))
        ranges.append(starts)

    return [tuple(combo) for combo in itertools.product(*ranges)]


def _sliding_window_inference(
    inputs: torch.Tensor,
    roi_size: list[int] | tuple[int, ...],
    predictor,
    overlap: float = 0.25,
    sw_batch_size: int = 1,
    mode: str = "gaussian",
    progress: bool = False,
    **predictor_kwargs,
) -> torch.Tensor:
    """Tile-based inference with overlap averaging.

    Slides a window of ``roi_size`` over ``inputs`` (shape B,C,D,H,W),
    runs ``predictor`` on each patch, and stitches results using either
    constant or Gaussian weighting in the overlap regions.

    Parameters match monai.inferers.sliding_window_inference so this is
    a drop-in replacement for our use case.
    """
    spatial_dims = inputs.ndim - 2  # exclude B, C
    spatial_shape = inputs.shape[2:]

    # Ensure roi_size matches spatial dims
    roi = list(roi_size)
    while len(roi) < spatial_dims:
        roi.append(roi[-1])
    roi = roi[:spatial_dims]

    # Generate all window start positions (shared with tiled training)
    starts = tile_starts(tuple(spatial_shape), tuple(roi), overlap)
    slices_list: list[tuple[slice, ...]] = [
        tuple(slice(st, st + roi[i]) for i, st in enumerate(combo)) for combo in starts
    ]

    # Build importance map for weighting
    if mode == "gaussian":
        importance = _gaussian_importance_map(roi, inputs.device, inputs.dtype)
    else:
        importance = torch.ones([1, 1] + roi, device=inputs.device, dtype=inputs.dtype)

    # Accumulate predictions
    output_shape = None
    output_sum = None
    weight_sum = None

    # Process windows in batches of sw_batch_size
    for batch_start in range(0, len(slices_list), sw_batch_size):
        batch_slices = slices_list[batch_start : batch_start + sw_batch_size]

        # Extract patches
        patches = []
        for sl in batch_slices:
            full_sl = (slice(None), slice(None)) + sl  # B, C, spatial...
            patches.append(inputs[full_sl])

        # Stack into batch and run predictor
        if len(patches) > 1:
            batch_input = torch.cat(patches, dim=0)
        else:
            batch_input = patches[0]

        batch_output = predictor(batch_input, **predictor_kwargs)

        # Handle dict output (multi-head models)
        if isinstance(batch_output, dict):
            batch_output = list(batch_output.values())[0]

        # Initialize output accumulator on first pass
        if output_sum is None:
            out_channels = batch_output.shape[1]
            output_shape = [inputs.shape[0], out_channels] + list(spatial_shape)
            output_sum = torch.zeros(output_shape, device=inputs.device, dtype=torch.float32)
            weight_sum = torch.zeros(output_shape, device=inputs.device, dtype=torch.float32)

        # Split batch back into individual predictions and accumulate
        # (output_sum / weight_sum are None only before first iteration)
        assert output_sum is not None and weight_sum is not None
        for idx, sl in enumerate(batch_slices):
            full_sl = (slice(None), slice(None)) + sl
            single_pred = batch_output[idx : idx + 1] if len(batch_slices) > 1 else batch_output
            # Crop importance map if patch was smaller than roi (edge case)
            imp = importance
            actual_shape = single_pred.shape[2:]
            if list(actual_shape) != roi:
                imp_sl = (slice(None), slice(None)) + tuple(slice(0, s) for s in actual_shape)
                imp = importance[imp_sl]
            output_sum[full_sl] += single_pred.float() * imp
            weight_sum[full_sl] += imp

    # Normalize by weights
    if output_sum is not None and weight_sum is not None:
        weight_sum = torch.clamp(weight_sum, min=1e-8)
        return output_sum / weight_sum

    # Fallback: no windows processed (shouldn't happen)
    return inputs


def _gaussian_importance_map(
    roi_size: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a Gaussian importance map for overlap blending."""
    sigmas = [r / 4.0 for r in roi_size]
    coords = [torch.arange(r, device=device, dtype=torch.float32) - (r - 1) / 2.0 for r in roi_size]
    grids = torch.meshgrid(*coords, indexing="ij")
    gaussian = torch.zeros(roi_size, device=device, dtype=torch.float32)
    for g, s in zip(grids, sigmas, strict=False):
        gaussian += (g / max(s, 1e-8)) ** 2
    gaussian = torch.exp(-0.5 * gaussian)
    # Clamp minimum to avoid zero weights
    gaussian = torch.clamp(gaussian, min=1e-3)
    # Shape: (1, 1, *roi_size)
    return gaussian.unsqueeze(0).unsqueeze(0).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Model discovery & factory
# ---------------------------------------------------------------------------


def _find_config_file(directory: Path) -> Path | None:
    """Find a Hydra/CytoDL config file in a directory tree.

    Searches for (in priority order):
    1. config.yaml at root (flat layout)
    2. hparams.yaml (CytoDL Lightning logger output - pre-resolved, preferred)
    3. .hydra/config.yaml (has unresolved interpolations, less reliable)

    We prefer hparams.yaml over .hydra/config.yaml because hparams is
    fully resolved by Lightning, while .hydra/config.yaml contains
    unresolved interpolations (${source_col}, ${kv_to_dict:...}) that
    require CytoDL's custom OmegaConf resolvers.
    """
    # Flat layout
    if (directory / "config.yaml").exists():
        return directory / "config.yaml"
    # CytoDL output: prefer hparams.yaml (pre-resolved by Lightning)
    hparams = sorted(directory.rglob("hparams.yaml"))
    if hparams:
        # If multiple runs exist, use the latest (last sorted)
        return hparams[-1]
    # Fallback: .hydra/config.yaml (may have unresolved interpolations)
    hydra_configs = sorted(directory.rglob(".hydra/config.yaml"))
    if hydra_configs:
        return hydra_configs[-1]
    return None


def _find_checkpoint_file(directory: Path) -> Path | None:
    """Find a model checkpoint in a directory tree.

    Searches for (in priority order):
    1. model.ckpt / model.pt (flat layout, preferred names)
    2. Any .ckpt file at root (flat layout, any name)
    3. checkpoints/last.ckpt (CytoDL Lightning output)
    4. Any .ckpt file in checkpoints/ subdirectory

    If multiple runs exist, uses the latest (last sorted by path).
    """
    # Flat layout: preferred names first
    for name in ("model.ckpt", "model.pt"):
        if (directory / name).exists():
            return directory / name
    # Flat layout: any .ckpt file at root
    root_ckpts = sorted(directory.glob("*.ckpt"))
    if root_ckpts:
        return root_ckpts[-1]
    # CytoDL output: search for checkpoints dirs, prefer last.ckpt from latest run
    ckpt_dirs = sorted(directory.rglob("checkpoints"))
    for ckpt_dir in reversed(ckpt_dirs):  # Latest run first
        if ckpt_dir.is_dir():
            last = ckpt_dir / "last.ckpt"
            if last.exists():
                return last
            ckpts = sorted(ckpt_dir.glob("*.ckpt"))
            if ckpts:
                return ckpts[-1]
    return None


def discover_model_variants(model_dir: Path) -> list[str]:
    """Scan model_dir for variant subdirectories.

    A variant is any subdirectory that contains at least one model subdirectory
    (nuclei/ or cell/) with a config.yaml or model checkpoint. Variants may
    have only nuclei, only cell, or both.

    Expected layout:
        model_dir/{variant}/{model_name}/config.yaml + model.ckpt

    Returns list of variant names (e.g., ["Nikon_40x_WI_case0", "ZSD_20x_air"]).
    Returns empty list if no variant subdirectories are found (flat layout).
    """
    variants: list[str] = []
    if not model_dir.exists():
        return variants

    for candidate in sorted(model_dir.iterdir()):
        if not candidate.is_dir():
            continue
        # A variant dir contains model subdirs (nuclei/, cell/) with model files
        has_model_subdir = False
        for model_subdir in candidate.iterdir():
            if not model_subdir.is_dir():
                continue
            if model_subdir.name.startswith("trt_engines_"):
                continue
            # Accept if the subdir has config.yaml OR a checkpoint file
            # (discover_models handles detailed validation and CytoDL fallback)
            has_config = (model_subdir / "config.yaml").exists()
            has_ckpt = (
                (model_subdir / "model.ckpt").exists()
                or (model_subdir / "model.pt").exists()
                or any(model_subdir.rglob("*.ckpt"))
            )
            if has_config or has_ckpt:
                has_model_subdir = True
                break
        if has_model_subdir:
            variants.append(candidate.name)

    return variants


def discover_models(model_dir: Path, variant: str = "") -> dict[str, LabelFreeConfig]:
    """Scan model_dir for label-free model subdirectories.

    Supports three layouts:

    Variant layout (when variant is set):
        model_dir/{variant}/{name}/config.yaml + model.ckpt

    Flat layout (preferred):
        model_dir/{name}/config.yaml + model.ckpt

    CytoDL training output layout (fallback):
        model_dir/{name}/.../hparams.yaml + checkpoints/last.ckpt

    If any flat-layout models are found, only those are returned.
    CytoDL training output directories are only used when no
    flat-layout models exist (avoids duplicate-loading raw training
    outputs alongside curated model entries).

    Parameters
    ----------
    model_dir : Path
        Root model directory (e.g., models/labelfree)
    variant : str
        When set, scan model_dir/{variant}/ instead of model_dir/.

    Returns dict mapping model name -> LabelFreeConfig.
    """

    def _safe_exists(p: Path) -> bool:
        """Check if path exists, handling Windows symlink/access errors."""
        try:
            return p.exists()
        except OSError:
            logger.debug(f"Cannot access path (symlink or permission issue): {p}")
            return False

    models: dict[str, LabelFreeConfig] = {}
    fallback_models: dict[str, LabelFreeConfig] = {}
    if not _safe_exists(model_dir):
        return models

    # When a variant is specified, scan model_dir/{variant}/ instead of model_dir/
    scan_root = model_dir / variant if variant else model_dir
    if not _safe_exists(scan_root):
        return models

    for subdir in sorted(scan_root.iterdir()):
        if not subdir.is_dir():
            continue

        search_dir = subdir

        # Check flat layout first: config.yaml + checkpoint at root
        flat_config = (
            _find_config_file(search_dir) if not (search_dir / "config.yaml").exists() else search_dir / "config.yaml"
        )
        flat_ckpt = _find_checkpoint_file(search_dir)

        if flat_config and _safe_exists(flat_config) and flat_ckpt and _safe_exists(flat_ckpt):
            models[subdir.name] = LabelFreeConfig(
                config_path=flat_config,
                ckpt_path=flat_ckpt,
            )
            logger.info(f"Discovered model '{subdir.name}': config={flat_config}, ckpt={flat_ckpt}")
        elif flat_ckpt and _safe_exists(flat_ckpt):
            # Checkpoint found but no config.yaml — load from checkpoint metadata alone.
            models[subdir.name] = LabelFreeConfig(
                config_path=None,
                ckpt_path=flat_ckpt,
            )
            logger.info(f"Discovered model '{subdir.name}' (ckpt only, no config.yaml): ckpt={flat_ckpt}")
        elif flat_config and _safe_exists(flat_config):
            logger.warning(
                f"Model '{subdir.name}': config found at {flat_config} but no checkpoint. "
                f"Place a .ckpt file in {search_dir}"
            )
        else:
            # CytoDL layout: search recursively (fallback only)
            config_path = _find_config_file(search_dir)
            ckpt_path = _find_checkpoint_file(search_dir)
            if config_path and ckpt_path:
                fallback_models[subdir.name] = LabelFreeConfig(
                    config_path=config_path,
                    ckpt_path=ckpt_path,
                )
            elif ckpt_path:
                fallback_models[subdir.name] = LabelFreeConfig(
                    config_path=None,
                    ckpt_path=ckpt_path,
                )
            else:
                # Check for TRT-only cached models (no config.yaml needed)
                trt_cache_dirs = list(subdir.glob("trt_engines_*"))
                for trt_dir in trt_cache_dirs:
                    meta_files = list(trt_dir.glob("*_meta.json"))
                    if meta_files:
                        import json

                        meta = json.loads(meta_files[-1].read_text())
                        models[subdir.name] = LabelFreeConfig(
                            config_path=None,
                            ckpt_path=subdir,
                            inference_args=meta.get("inference_args", {}),
                        )
                        logger.info(f"Discovered model '{subdir.name}' (TRT cache only): cache={trt_dir}")
                        break  # One TRT cache per model is enough

    # Auto-detect variant layout: if nothing found and no variant was specified,
    # each top-level subdir may itself be a variant dir containing role subdirs
    # (e.g., model_dir/Nikon_40x_WI/nuclei/epoch.ckpt with label_free_model_variant="").
    # This handles the case where the UI selected a variant but the param was never
    # persisted, or where the user places models in variant layout without configuring
    # the variant in BFS settings.
    if not models and not fallback_models and not variant:
        for variant_subdir in sorted(scan_root.iterdir()):
            if not variant_subdir.is_dir():
                continue
            for role_subdir in sorted(variant_subdir.iterdir()):
                if not role_subdir.is_dir() or role_subdir.name.startswith("trt_engines_"):
                    continue
                role_ckpt = _find_checkpoint_file(role_subdir)
                role_config = _find_config_file(role_subdir)
                if role_config and _safe_exists(role_config) and role_ckpt and _safe_exists(role_ckpt):
                    models[role_subdir.name] = LabelFreeConfig(
                        config_path=role_config,
                        ckpt_path=role_ckpt,
                    )
                    logger.info(
                        f"Discovered model '{role_subdir.name}' in auto-detected variant "
                        f"'{variant_subdir.name}': config={role_config}, ckpt={role_ckpt}"
                    )
                elif role_ckpt and _safe_exists(role_ckpt):
                    models[role_subdir.name] = LabelFreeConfig(
                        config_path=None,
                        ckpt_path=role_ckpt,
                    )
                    logger.info(
                        f"Discovered model '{role_subdir.name}' (ckpt only) in auto-detected variant "
                        f"'{variant_subdir.name}': ckpt={role_ckpt}"
                    )

    # Use flat-layout models if any found, otherwise fall back to CytoDL layout
    if models:
        return models
    if fallback_models:
        for name, cfg in fallback_models.items():
            logger.info(f"Discovered model '{name}' (CytoDL layout): config={cfg.config_path}, ckpt={cfg.ckpt_path}")
    return fallback_models


@dataclass
class LabelFreeTuning:
    """Validated patch size / sliding-window batch / overlap / z resampling / temporal context from the params CSV.

    Shared by the preprocessing run and "Generate Float Stats" so both run the
    model with the same settings. Defaults match ``LabelFreeSettings``.
    """

    roi_size_override: list[int] | None = None
    sw_batch_size: int = 4
    overlap: float = 0.25
    z_resample_factor: float | None = None
    temporal_context: int = 0
    tta: LfTta = "none"


def _is_blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def parse_lf_tuning_params(params: dict) -> LabelFreeTuning:
    """Parse ``lf_roi_size``, ``lf_sw_batch_size``, ``lf_overlap``, ``lf_model_voxel_z_um`` and ``lf_temporal_context``.

    A blank value keeps the default; an invalid one keeps the default and logs
    a warning naming the parameter, so a typo cannot reach sliding-window
    inference (a NaN overlap breaks tiling, an overlap of 1 steps one voxel).
    ``lf_model_voxel_z_um`` and ``lf_temporal_context`` instead raise ``ValueError`` when
    invalid: silently running at the native z spacing or with another frame count would
    change every prediction.
    """
    tuning = LabelFreeTuning(
        z_resample_factor=resolve_lf_z_resample_factor(params),
        temporal_context=resolve_lf_temporal_context(params),
        tta=resolve_lf_tta(params),
    )

    roi_str = "" if _is_blank(params.get("lf_roi_size")) else str(params.get("lf_roi_size")).strip()
    if roi_str:
        try:
            roi = [int(x.strip()) for x in roi_str.split(",")]
        except ValueError:
            roi = []
        if len(roi) == 3 and all(r > 0 for r in roi):
            tuning.roi_size_override = roi
        else:
            logger.warning(
                f"Ignoring lf_roi_size={roi_str!r}: expected three positive integers 'Z,Y,X' "
                f"(e.g. 32,256,256). Using the model config's patch size."
            )

    raw_batch = params.get("lf_sw_batch_size")
    if not _is_blank(raw_batch):
        try:
            batch = int(float(raw_batch))
        except (ValueError, TypeError, OverflowError):
            batch = 0
        if batch >= 1:
            tuning.sw_batch_size = batch
        else:
            logger.warning(
                f"Ignoring lf_sw_batch_size={raw_batch!r}: expected an integer >= 1. Using {tuning.sw_batch_size}."
            )

    raw_overlap = params.get("lf_overlap")
    if not _is_blank(raw_overlap):
        try:
            overlap = float(raw_overlap)
        except (ValueError, TypeError):
            overlap = float("nan")
        if math.isfinite(overlap) and 0.0 <= overlap < 1.0:
            tuning.overlap = overlap
        else:
            logger.warning(
                f"Ignoring lf_overlap={raw_overlap!r}: expected a number in [0, 1) (typically 0-0.5). "
                f"Using {tuning.overlap}."
            )

    return tuning


def load_predictors(
    settings: LabelFreeSettings,
) -> dict[str, LabelFreePredictor]:
    """Load all discovered label-free models as LabelFreePredictor instances."""
    configs = discover_models(settings.model_dir, variant=settings.model_variant)
    predictors = {}
    for name, cfg in configs.items():
        logger.info(f"Loading label-free model: {name}")
        predictors[name] = LabelFreePredictor(
            config_path=cfg.config_path,
            ckpt_path=cfg.ckpt_path,
            device=settings.device,
            backend=settings.backend,
            trt_precision=settings.trt_precision,
            roi_size_override=settings.roi_size_override,
            overlap=settings.overlap,
            sw_batch_size=settings.sw_batch_size,
            use_amp=settings.use_amp,
            z_resample_factor=settings.z_resample_factor,
            temporal_context=settings.temporal_context,
            tta=settings.tta,
        )
    return predictors


# ---------------------------------------------------------------------------
# BFS pipeline integration
# ---------------------------------------------------------------------------


def preload_lf_models(
    settings: LabelFreeSettings,
    devices: list[int],
    slots_per_device: int = 1,
    models_to_run: str = "both",
) -> dict[str, dict[int, Any]]:
    """Pre-load label-free model pool for concurrent prediction.

    Creates ``slots_per_device`` predictor instances per device per model,
    stored in thread-safe ``queue.Queue`` objects.

    Returns
    -------
    dict[str, dict[int, queue.Queue]]
        ``{model_name: {device_key: Queue[LabelFreePredictor]}}``.
        Device key is ``-1`` for CPU.
    """
    from queue import Queue

    from ._env_diagnostic import log_label_free_env

    log_label_free_env(logger)

    configs = discover_models(settings.model_dir, variant=settings.model_variant)
    configs = select_models_to_run(configs, models_to_run)  # pragma: no cover
    model_pool: dict[str, dict[int, Any]] = {}
    device_list: list[int | None] = list(devices) if devices else [None]

    def _dev_str(dev: int | None) -> str:
        return "cpu" if dev is None else f"cuda:{dev}"

    # Refuse before any build: a per-model build failure is only logged and drops the model,
    # so this one would surface per file as an empty pool with an unrelated install hint.
    for cfg in configs.values():
        problem = engine_only_model_error(cfg.config_path, cfg.ckpt_path, _dev_str(device_list[0]), settings.backend)
        if problem:
            raise FileNotFoundError(problem)

    def _build_predictor(name: str, cfg, dev):
        dev_str = _dev_str(dev)
        logger.info(f"Pre-loading label-free model '{name}' on {dev_str} ({slots_per_device} instance(s))")
        return LabelFreePredictor(
            config_path=cfg.config_path,
            ckpt_path=cfg.ckpt_path,
            device=dev_str,
            backend=settings.backend,
            trt_precision=settings.trt_precision,
            roi_size_override=settings.roi_size_override,
            overlap=settings.overlap,
            sw_batch_size=settings.sw_batch_size,
            use_amp=settings.use_amp,
            z_resample_factor=settings.z_resample_factor,
            temporal_context=settings.temporal_context,
            tta=settings.tta,
        )

    # Initialize empty queues
    for name in configs:
        model_pool[name] = {}
        for dev in device_list:
            key = -1 if dev is None else int(dev)
            model_pool[name][key] = Queue()

    # Phase 1: Build first instance of each model on first device SEQUENTIALLY.
    # ONNX export uses global state (torch.onnx internals) and cannot run in
    # parallel. The first build exports ONNX + compiles TRT engine + caches .plan.
    first_dev = device_list[0]
    for name, cfg in configs.items():
        key = -1 if first_dev is None else int(first_dev)
        try:
            predictor = _build_predictor(name, cfg, first_dev)
            model_pool[name][key].put(predictor)
        except TemporalContextMismatchError:
            # Not a build failure: every instance of this model would refuse the same way.
            close_lf_model_pool(model_pool)
            raise
        except Exception as e:
            logger.error(f"Failed to build LF model '{name}' on device {first_dev}: {e}")

    # Phase 2: Load cached engines on remaining devices in parallel.
    # After Phase 1, .plan files are cached so these are just engine loads (~1s each).
    remaining_tasks = []
    for name, cfg in configs.items():
        for dev in device_list[1:]:
            for _ in range(slots_per_device):
                remaining_tasks.append((name, cfg, dev))
        # Also add extra slots for first device (slot 0 was built in Phase 1)
        for _ in range(slots_per_device - 1):
            remaining_tasks.append((name, cfg, first_dev))

    if remaining_tasks:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=max(1, len(device_list))) as executor:
            futures = {
                executor.submit(_build_predictor, name, cfg, dev): (name, dev) for name, cfg, dev in remaining_tasks
            }
            for future in as_completed(futures):
                name, dev = futures[future]
                key = -1 if dev is None else int(dev)
                try:
                    predictor = future.result()
                    model_pool[name][key].put(predictor)
                except Exception as e:
                    logger.error(f"Failed to load LF model '{name}' on device {dev}: {e}")

    for name in list(model_pool.keys()):
        total = sum(q.qsize() for q in model_pool[name].values())
        if total == 0:
            logger.error(
                f"Label-free model '{name}' pool is empty — every build failed. "
                f"Disabling this model. Check earlier 'Failed to build LF model' errors "
                f"(common cause: missing 'label-free' extra — install with "
                f'`uv pip install -e ".[label-free]"`).'
            )
            del model_pool[name]
        else:
            logger.info(f"Label-free model '{name}' pool ready ({total} predictor(s))")

    return model_pool


def borrow_lf_model(
    model_pool: dict[str, dict[int, Any]],
    model_name: str,
    device_id: int | None,
    timeout: float = 600,
    poll_interval: float = 30,
) -> LabelFreePredictor | None:
    """Borrow a pre-loaded label-free model from the pool."""
    if model_name not in model_pool:
        return None
    key = -1 if device_id is None else int(device_id)
    pool = model_pool[model_name]
    if key not in pool:
        return None

    import time

    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        wait = min(poll_interval, remaining)
        try:
            model = pool[key].get(timeout=wait)
            if attempt > 0:
                logger.info(f"borrow_lf_model: got '{model_name}' for device {key} after {attempt} retries")
            return model
        except Exception:
            attempt += 1
            logger.info(f"borrow_lf_model: waiting for '{model_name}' on device {key} (attempt {attempt})")

    logger.error(f"borrow_lf_model: timed out waiting for '{model_name}' on device {key}")
    return None


def return_lf_model(
    model_pool: dict[str, dict[int, Any]],
    model_name: str,
    device_id: int | None,
    model: LabelFreePredictor,
) -> None:
    """Return a borrowed label-free model to the pool."""
    if model_name not in model_pool:
        return
    key = -1 if device_id is None else int(device_id)
    if key in model_pool[model_name]:
        model_pool[model_name][key].put(model)


def close_lf_model_pool(model_pool: dict[str, dict[int, Any]] | None) -> list[int]:
    """Drain and close all predictors in a preloaded label-free pool."""
    if not model_pool:
        return []

    from queue import Empty

    used_devices: set[int] = set()
    for model_queues in model_pool.values():
        for key, queue in model_queues.items():
            if key >= 0:
                used_devices.add(int(key))
            while True:
                try:
                    predictor = queue.get_nowait()
                except Empty:
                    break
                try:
                    predictor.close()
                except Exception as e:
                    logger.warning(f"Failed to close label-free predictor cleanly: {e}")
        model_queues.clear()

    model_pool.clear()
    return sorted(used_devices)


def run_label_free_step(
    brightfield_volume: np.ndarray,
    predictors: dict[str, LabelFreePredictor],
) -> dict[str, np.ndarray]:
    """Run label-free prediction as a BFS preprocessing step.

    Parameters
    ----------
    brightfield_volume : np.ndarray
        Raw brightfield z-stack, shape (Z, Y, X). This is the raw acquisition
        data BEFORE any preprocessing (no denoise, no attenuation correction).
    predictors : dict[str, LabelFreePredictor]
        Loaded predictors keyed by name ("nuclei", "cell", etc.)

    Returns
    -------
    dict[str, np.ndarray]
        Predicted synthetic fluorescence volumes keyed by model name.
        Each value has shape (Z, Y, X), float32.
    """
    results = {}
    for name, predictor in predictors.items():
        logger.info(f"Running label-free prediction: {name}")
        results[name] = predictor.predict(brightfield_volume)
        logger.info(
            f"  {name} prediction complete: "
            f"shape={results[name].shape}, "
            f"range=[{results[name].min():.3f}, {results[name].max():.3f}]"
        )
    return results


# ---------------------------------------------------------------------------
# Streamlit UI widgets
# ---------------------------------------------------------------------------


def label_free_ui(default_model_dir: str = "models/labelfree"):
    """Streamlit UI for label-free prediction settings.

    Call this in your BFS preprocessing section. Returns a LabelFreeSettings
    instance (or None if disabled).

    Example:
        import streamlit as st
        from label_free_prediction import label_free_ui, load_predictors, run_label_free_step

        # In your preprocessing UI section:
        lf_settings = label_free_ui()

        # Later, when running the pipeline:
        if lf_settings and lf_settings.enabled:
            predictors = load_predictors(lf_settings)
            synthetic = run_label_free_step(raw_brightfield, predictors)
            # synthetic["nuclei"] and synthetic["cell"] are now available
            # for downstream Cellpose segmentation
    """
    import streamlit as st

    st.divider()
    st.subheader("Label-Free Prediction")

    model_dir = Path(default_model_dir)

    # Check for model variants (e.g., ZSD_20x_air, Nikon_40x_WI)
    variants = discover_model_variants(model_dir)
    selected_variant = ""

    if variants:
        selected_variant = st.selectbox(
            "Model variant",
            options=variants,
            help="Select the microscope/objective variant for label-free models.",
        )

    available = discover_models(model_dir, variant=selected_variant)

    enabled = st.checkbox(
        "Enable label-free prediction",
        value=False,
        help="Generate synthetic fluorescence channels from raw brightfield using CytoDL-trained models.",
    )

    if not enabled:
        return LabelFreeSettings(enabled=False, model_dir=model_dir, model_variant=selected_variant)

    if not available:
        st.warning(
            f"No models found in `{model_dir}`. "
            f"Place `config.yaml` + `model.ckpt` in "
            f"`{model_dir}/nuclei/` and `{model_dir}/cell/`."
        )
        return LabelFreeSettings(enabled=False, model_dir=model_dir, model_variant=selected_variant)

    st.success(f"Found models: {', '.join(available.keys())}")

    backend = st.radio(
        "Inference backend",
        ["PyTorch", "TensorRT"],
        index=1,  # label_free_backend defaults to tensorrt
        horizontal=True,
        help="TensorRT compiles an optimized engine on first run (cached for reuse) and uses it only "
        "after it matches PyTorch in a verification pass; otherwise, and without a CUDA GPU, "
        "inference runs on PyTorch.",
    )

    return LabelFreeSettings(
        enabled=True,
        backend="pytorch" if backend == "PyTorch" else "tensorrt",
        model_dir=model_dir,
        model_variant=selected_variant,
    )


# ---------------------------------------------------------------------------
# Checkpoint inspection utility
# ---------------------------------------------------------------------------


def inspect_checkpoint(ckpt_path: str | Path):
    """Print checkpoint state dict keys and shapes for debugging.

    Run this to verify:
      1. Key prefix pattern (backbone.* vs model.backbone.*)
      2. Whether task heads use BaseHead (Identity) or ResBlocksHead
      3. Architecture dimensions from weight tensor shapes

    Usage:
        python -c "from label_free_prediction import inspect_checkpoint; inspect_checkpoint('model.ckpt')"
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    print(f"\n{'=' * 60}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Top-level keys: {list(ckpt.keys())}")
    print(f"{'=' * 60}")

    sd = ckpt.get("state_dict", {})
    print(f"\nState dict: {len(sd)} keys")
    print(f"{'-' * 60}")

    # Group by prefix
    prefixes: dict[str, list] = {}
    for k, v in sorted(sd.items()):
        prefix = k.split(".")[0]
        if prefix not in prefixes:
            prefixes[prefix] = []
        prefixes[prefix].append((k, v.shape))

    for prefix, keys in prefixes.items():
        print(f"\n[{prefix}] ({len(keys)} keys)")
        for k, shape in keys[:8]:
            print(f"  {k}: {list(shape)}")
        if len(keys) > 8:
            print(f"  ... and {len(keys) - 8} more")

    # Check for head type
    head_keys = [k for k in sd if "task_heads" in k]
    if head_keys:
        has_model_subkey = any(".model." in k for k in head_keys)
        has_upsample = any(".upsample." in k for k in head_keys)
        if has_model_subkey or has_upsample:
            print("\n>>> Head type: ResBlocksHead (has conv layers)")
        else:
            # BaseHead only has model.0.* which is Identity
            identity_only = all(".model.0." in k or ".loss." in k or ".postprocess." in k for k in head_keys)
            if identity_only:
                print("\n>>> Head type: BaseHead (Identity pass-through)")
            else:
                print(f"\n>>> Head type: Unknown, inspect keys: {head_keys[:5]}")

    # Extract inference-relevant hparams if available
    hparams = ckpt.get("hyper_parameters", {})
    if hparams:
        print(f"\nHyper-parameters: {list(hparams.keys())}")
        inf = hparams.get("inference_args", {})
        if inf:
            print(f"  inference_args: {inf}")


# ---------------------------------------------------------------------------
# CLI entry point for inspection
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python label_free_prediction.py <checkpoint.ckpt>")
        print("  Inspects a CytoDL checkpoint for BFS integration.")
        sys.exit(1)

    inspect_checkpoint(sys.argv[1])
