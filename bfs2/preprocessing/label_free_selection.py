"""Pure label-free model-selection helpers.

Kept free of torch/monai imports so the selection logic can be unit-tested
in CI (which installs a lightweight, torch-less environment). ``label_free_prediction``
re-exports :func:`select_models_to_run` for backward-compatible imports.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from .label_free_prediction import LabelFreeConfig

logger = logging.getLogger(__name__)


def select_models_to_run(models: dict[str, LabelFreeConfig], selection: str | None) -> dict[str, LabelFreeConfig]:
    """Filter discovered label-free models by user selection.

    ``selection`` is ``"both"`` (or falsey/``"all"``) to run every discovered
    model, or ``"nuclei"``/``"cell"`` to run only that compartment. Any other
    value raises ``ValueError`` so a typo or stale config fails fast instead of
    silently re-enabling both compartments.
    """
    sel = (selection or "both").strip().lower()
    if sel in ("both", "all"):
        return models
    if sel in ("nuclei", "cell"):
        return {name: cfg for name, cfg in models.items() if name == sel}
    raise ValueError(f"Invalid label-free model selection '{selection}'. Valid values: both (or all), nuclei, cell.")


def _as_plain_container(obj):
    """Convert an OmegaConf node to plain Python containers; pass anything else through.

    Returns None when an OmegaConf node cannot be converted at all, so callers treat it as
    "no usable config" rather than crashing. ``to_container(resolve=True)`` raises
    ``InterpolationResolutionError`` on an unresolvable interpolation (missing key, cycle, failed
    resolver), which must not take down a model load -- an unresolved config is still worth
    reading, and if even that fails the caller can derive the architecture from the weights.
    """
    try:
        from omegaconf import OmegaConf
    except ImportError:  # pragma: no cover - omegaconf ships with the label-free extra
        return obj
    if not OmegaConf.is_config(obj):
        return obj
    for resolve in (True, False):
        try:
            return OmegaConf.to_container(obj, resolve=resolve)
        except Exception as e:  # noqa: BLE001 - any resolution failure, not just interpolation
            logger.warning("Could not convert checkpoint config (resolve=%s): %s: %s", resolve, type(e).__name__, e)
    return None


def _checkpoint_state_dict(ckpt: dict, ckpt_path: str | Path, *, config_path: str | Path | None) -> dict:
    """The weights in a loaded label-free checkpoint file: its ``state_dict``, or all of an epoch snapshot.

    The label-free trainer writes an epoch snapshot as the weights alone: ``backbone.*`` tensors, with no
    ``state_dict`` entry around them and no ``hyper_parameters``. Its architecture, patch size and temporal
    context are recorded only in the ``config.yaml`` the run wrote, so a snapshot without that config is refused.
    Built from its tensor shapes it would run with assumed strides, a default patch and an unchecked frame count.
    """
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    if not any(str(key).startswith("backbone.") for key in ckpt):
        raise ValueError(
            f"{ckpt_path} is not a label-free checkpoint: it has no 'state_dict' entry and no 'backbone.*' "
            f"weights (its first keys: {list(ckpt)[:5]}). Use a checkpoint or an epoch snapshot written by "
            f"`bfs train_labelfree`."
        )
    if config_path is None:
        raise ValueError(
            f"{ckpt_path} is an epoch snapshot: it holds weights only, without the architecture, patch size and "
            f"temporal context a checkpoint records. Put the config.yaml its training run wrote in the same "
            f"folder, or pass that file as config_path."
        )
    return ckpt


def _embedded_dynunet_config(ckpt: dict) -> dict | None:
    """DynUNet kwargs from ``hyper_parameters.backbone``, or None when absent / not a DynUNet.

    This is the EXACT architecture the weights were saved with, so it beats deriving from tensor
    shapes wherever it exists: **strides are invisible in a state_dict**. Two DynUNets differing
    only in ``strides`` have identical keys AND identical tensor shapes, so ``load_state_dict``
    accepts a wrong guess and the mismatch surfaces later as an opaque size error inside
    ``forward``. :func:`_derive_dynunet_config_from_ckpt` must assume ``[1] + [2] * (n - 1)``,
    correct for the released label-free models and wrong for anything else.

    The released checkpoints carry this config, and the label-free trainer embeds it. Returns None
    rather than raising so the caller can fall back to derivation for checkpoints predating it.

    ``deep_supervision`` is dropped: those heads are training-only and are stripped from the saved
    weights, so honouring it would build parameters the checkpoint cannot fill.
    """
    # Normalize `hyper_parameters` ITSELF before indexing it: a Lightning/hydra checkpoint can
    # store it as a DictConfig, and `isinstance(DictConfig, dict)` is False -- so testing the
    # container type first would silently skip an embedded config that is present, which is the
    # exact failure this function exists to prevent.
    hp = _as_plain_container(ckpt.get("hyper_parameters")) or {}
    if not isinstance(hp, dict):
        return None
    cfg = _as_plain_container(hp.get("backbone"))
    if not isinstance(cfg, dict):
        return None
    # Compare the CLASS NAME exactly, not a suffix: "cyto_dl...ZAwareDynUNet".endswith("DynUNet")
    # is True, which would build a different architecture as a plain DynUNet from its kwargs.
    if str(cfg.get("_target_", "")).rsplit(".", 1)[-1] != "DynUNet":
        # Another backbone (e.g. a cyto_dl ZAwareDynUNet); shape-derivation cannot help either,
        # so fall through and let the caller fail with its own clearer message.
        return None
    return {k: v for k, v in cfg.items() if k not in ("_target_", "deep_supervision")}


def _derive_dynunet_config_from_ckpt(state_dict: dict) -> dict:
    """Derive MONAI DynUNet constructor kwargs from a ckpt-only state_dict.

    Works when all keys are backbone.* (no task_heads.*) — i.e. checkpoints
    trained with CytoDL's MultiTaskIm2Im where the head is a parameter-free
    Identity (BaseHead with no conv layers). The architecture is fully encoded
    in the weight tensor shapes, so this needs only ``.shape``/``.ndim`` on the
    values (torch-free — testable in CI).
    """
    ib_w = state_dict["backbone.input_block.conv1.conv.weight"]
    ob_w = state_dict["backbone.output_block.conv.conv.weight"]

    spatial_dims = ib_w.ndim - 2
    in_channels = int(ib_w.shape[1])
    out_channels = int(ob_w.shape[0])

    n_downsamples = len(
        {
            k.split("backbone.downsamples.")[1].split(".")[0]
            for k in state_dict
            if k.startswith("backbone.downsamples.") and "conv1.conv.weight" in k
        }
    )
    # input_block (stride 1) + n_downsamples (stride 2 each) + bottleneck (stride 2)
    n_stages = 1 + n_downsamples + 1
    strides = [1] + [2] * (n_stages - 1)
    kernel_size = [3] * n_stages
    upsample_kernel_size = [2] * (n_stages - 1)
    res_block = any(k.startswith("backbone.input_block.conv3") for k in state_dict)

    return {
        "spatial_dims": spatial_dims,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "strides": strides,
        "kernel_size": kernel_size,
        "upsample_kernel_size": upsample_kernel_size,
        "dropout": 0.0,
        "res_block": res_block,
    }
