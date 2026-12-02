"""
Reconstruct a label-free model's architecture from its checkpoint alone.

The released label-free checkpoints (``acm_v2``/``acm_v3``/``acm_v4`` = cell,
``anm`` = nuclei, ``megaseg`` = segmentation) are self-describing: their Lightning
``hyper_parameters`` embed the full ``backbone`` config (a hydra ``_target_`` + kwargs),
the ``task_heads`` config, and the sliding-window ``inference_args``. So the trainable
model can be rebuilt from the ``.ckpt`` with no external hydra ``config.yaml`` — which
is exactly what fine-tuning needs.

``acm_v2``/``anm``/``megaseg`` use ``monai.networks.nets.DynUNet`` and rebuild with only
``monai`` + ``torch``. ``acm_v3`` (``cyto_dl.nn.attention.ZAwareDynUNet``) and ``acm_v4``
(``cyto_dl.nn.vits.mae.HieraMAE``) rebuild only when ``cyto_dl`` is importable; otherwise
:func:`reconstruct_backbone` raises an actionable error.

The label-free task head is CytoDL's ``BaseHead`` — an identity passthrough with zero
learnable parameters — so the entire trainable capacity is the backbone. BFS trains the
bare backbone and re-emits a ``backbone.``-prefixed checkpoint plus a ``config.yaml`` that
reconstructs the same backbone with a ``torch.nn.Identity`` head, making the trained model
drop-in for the inference path (:class:`LabelFreePredictor`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

#: Prefix the released checkpoints use for backbone weights (MultiTaskIm2Im assigns
#: ``self.backbone``). BFS trains a bare backbone, so weights are stripped of this
#: prefix on load and re-added on save.
BACKBONE_PREFIX = "backbone."

#: Head name used in the emitted inference config (matches CytoDL's ``target_col``).
HEAD_NAME = "signal"

#: Default label-free DynUNet architecture for training-from-scratch. Mirrors the
#: released acm_v2/anm backbone config (cytodl_mini MODEL_DEFAULTS) so a scratch model
#: is drop-in compatible with the inference path and comparable to fine-tuned models.
DEFAULT_LF_DYNUNET: dict = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2, 2, 2],
    "kernel_size": [3, 3, 3, 3, 3],
    "upsample_kernel_size": [2, 2, 2, 2],
    "dropout": 0.0,
    "res_block": True,
}

#: Default sliding-window inference args for a scratch model (matches the released models).
DEFAULT_LF_INFERENCE_ARGS: dict = {"roi_size": [16, 128, 128], "overlap": 0.25, "sw_batch_size": 4, "mode": "gaussian"}


@dataclass
class CheckpointArch:
    """Architecture extracted from a label-free checkpoint's hyper_parameters."""

    backbone_cfg: dict
    inference_args: dict = field(default_factory=dict)
    task_heads_cfg: dict = field(default_factory=dict)
    # Brightfield frames on each side of t the model takes (hyper_parameters.temporal_context).
    temporal_context: int = 0


def _register_resolvers() -> None:
    """Register CytoDL's custom OmegaConf resolver if absent (harmless if unused)."""
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("kv_to_dict"):
        OmegaConf.register_new_resolver("kv_to_dict", lambda lst: {item[0]: item[1] for item in lst})


def _to_container(obj):
    """Convert an OmegaConf node to a plain dict; pass through plain dicts."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=True)
    return obj


def read_checkpoint_arch(ckpt_path: str | Path) -> CheckpointArch:
    """Extract the backbone/head/inference config from a checkpoint's hyper_parameters.

    Raises:
        ValueError: If the checkpoint has no ``hyper_parameters.backbone`` config
            (not a self-describing label-free checkpoint).
    """
    import torch

    # weights_only=True avoids the pickle RCE vector; the released label-free checkpoints
    # store only tensors + primitive hyper_parameters, so this loads them fine.
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    hp = ckpt.get("hyper_parameters", {}) or {}
    backbone_cfg = _to_container(hp.get("backbone"))
    if not isinstance(backbone_cfg, dict) or "_target_" not in backbone_cfg:
        raise ValueError(
            f"Checkpoint {ckpt_path} has no 'hyper_parameters.backbone' architecture config; "
            f"cannot reconstruct the model from the checkpoint alone."
        )
    return CheckpointArch(
        backbone_cfg=backbone_cfg,
        inference_args=_to_container(hp.get("inference_args", {})) or {},
        task_heads_cfg=_to_container(hp.get("task_heads", {})) or {},
        temporal_context=int(hp.get("temporal_context") or 0),
    )


def reconstruct_backbone(backbone_cfg: dict):
    """Instantiate the backbone ``nn.Module`` from its checkpoint config.

    Raises:
        NotImplementedError: If the backbone class cannot be imported/instantiated
            (e.g. a ``cyto_dl.*`` custom backbone when ``cyto_dl`` is not installed).
    """
    from hydra.utils import instantiate

    _register_resolvers()
    target = backbone_cfg.get("_target_", "<unknown>")
    try:
        return instantiate(backbone_cfg)
    except Exception as e:
        hint = ""
        if target.startswith("cyto_dl."):
            hint = (
                f" Backbone {target!r} is a custom cyto_dl module — fine-tuning it requires "
                f"`cyto_dl` (or CytoDL-Mini) importable in this environment, plus its deps "
                f"(e.g. timm/positional-encodings/einops for HieraMAE)."
            )
        raise NotImplementedError(
            f"Could not reconstruct backbone {target!r} from the checkpoint config: {e}.{hint}"
        ) from e


def emit_inference_config(
    backbone_cfg: dict,
    output_path: Path,
    *,
    roi_size: tuple[int, int, int],
    overlap: float,
    sw_batch_size: int,
    mode: str = "gaussian",
    temporal_context: int = 0,
) -> Path:
    """Write a hydra-style ``config.yaml`` reconstructing the trained model for inference.

    Reuses the backbone config from the source checkpoint and uses a ``torch.nn.Identity``
    task head (the label-free head has no learnable params), so ``LabelFreePredictor`` can
    load the model with only ``monai`` + ``torch`` (or ``cyto_dl`` for custom backbones).
    ``temporal_context`` k > 0 is written as ``model.temporal_context``, which is what an epoch
    snapshot (weights only) loaded beside this config is checked against.
    """
    from omegaconf import OmegaConf

    model: dict = {
        "backbone": dict(backbone_cfg),
        "task_heads": {HEAD_NAME: {"_target_": "torch.nn.Identity"}},
        "inference_args": {
            "roi_size": list(roi_size),
            "overlap": overlap,
            "sw_batch_size": sw_batch_size,
            "mode": mode,
        },
    }
    if temporal_context:
        model["temporal_context"] = int(temporal_context)
    cfg = {"model": model}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), str(output_path))
    return output_path


def resolve_roi_size(backbone_cfg: dict, inference_args: dict, override: tuple[int, ...]) -> tuple[int, int, int]:
    """Resolve the patch/ROI size: explicit ``override``, else the checkpoint's inference_args.

    Raises:
        ValueError: If neither a valid override nor a checkpoint roi_size is available, or
            if the size is not divisible by the DynUNet downsampling factor.
    """
    if override:
        if len(override) != 3:
            raise ValueError(f"roi_size must have 3 dims (Z, Y, X), got {override!r}.")
        roi = (int(override[0]), int(override[1]), int(override[2]))
    else:
        ckpt_roi = inference_args.get("roi_size")
        if not ckpt_roi or len(ckpt_roi) != 3:
            raise ValueError(
                "No roi_size override given and the checkpoint inference_args has no usable "
                "roi_size; pass roi_size explicitly."
            )
        roi = (int(ckpt_roi[0]), int(ckpt_roi[1]), int(ckpt_roi[2]))

    if any(d <= 0 for d in roi):
        raise ValueError(f"roi_size dims must be positive (Z, Y, X), got {roi}.")

    # DynUNet strides are a per-level list; each entry is an int (same stride for all
    # spatial dims) or a per-dim list/tuple. Anisotropic strides (e.g. Z=1 while Y/X=2)
    # mean each axis can have a different total downsampling factor, so check per-axis.
    strides = backbone_cfg.get("strides")
    if strides:
        factors = [1, 1, 1]
        for s in strides:
            step = (s, s, s) if isinstance(s, int) else tuple(s)
            for i in range(3):
                factors[i] *= step[i]
        bad = [(d, f) for d, f in zip(roi, factors, strict=False) if d % f != 0]
        if bad:
            raise ValueError(
                f"roi_size {roi} not divisible by the backbone per-axis downsampling factors "
                f"{tuple(factors)}; each dim (Z, Y, X) must be a multiple of its factor."
            )
    return roi


def plan_input_inflation(
    have: Mapping[str, Sequence[int]], want: Mapping[str, Sequence[int]], n_frames: int
) -> list[str]:
    """Weights of a single-frame checkpoint that read the input and must widen to ``n_frames`` channels.

    ``have`` and ``want`` map state-dict keys to shapes: the checkpoint's and the ``n_frames``-input
    model's. A key needs inflating when its shape is ``(out, 1, ...)`` and the model's is
    ``(out, n_frames, ...)`` -- for a residual DynUNet the input block's first convolution and its
    1x1 residual projection; every other weight sees features, not frames, and keeps its shape.

    Raises:
        ValueError: When a weight differs in any other way, or no weight reads the input: the
            checkpoint is not a single-frame model of the same architecture.
    """
    keys: list[str] = []
    for key, shape in have.items():
        target = want.get(key)
        if target is None or tuple(target) == tuple(shape):
            continue
        if (
            len(shape) == len(target) >= 2
            and shape[1] == 1
            and target[1] == n_frames
            and shape[0] == target[0]
            and tuple(shape[2:]) == tuple(target[2:])
        ):
            keys.append(key)
            continue
        raise ValueError(
            f"Cannot initialize a {n_frames}-frame label-free model from this checkpoint: weight {key} has shape "
            f"{tuple(shape)}, the model needs {tuple(target)}. Initialize from a single-frame checkpoint of the "
            f"same architecture, or from one trained with the same --temporal-context."
        )
    if not keys:
        raise ValueError(
            f"Cannot initialize a {n_frames}-frame label-free model from this checkpoint: none of its weights "
            f"reads a single input channel. Initialize from a single-frame checkpoint of the same architecture."
        )
    return keys


def inflate_input_weights(state: dict, keys: Sequence[str], temporal_context: int) -> None:  # pragma: no cover - torch
    """Widen ``keys`` in place to ``2k+1`` input channels: the weights in the centre (frame t), zeros elsewhere.

    The inflated model's output equals the single-frame model's at initialization: the frames
    around t start with zero weight, and training learns to use them.
    """
    for key in keys:
        weight = state[key]
        shape = list(weight.shape)
        shape[1] = 2 * temporal_context + 1
        inflated = weight.new_zeros(shape)
        inflated[:, temporal_context] = weight[:, 0]
        state[key] = inflated
