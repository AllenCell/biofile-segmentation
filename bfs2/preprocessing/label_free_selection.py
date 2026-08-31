"""Pure label-free model-selection helpers.

Kept free of torch/monai imports so the selection logic can be unit-tested
in CI (which installs a lightweight, torch-less environment). ``label_free_prediction``
re-exports :func:`select_models_to_run` for backward-compatible imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .label_free_prediction import LabelFreeConfig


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
