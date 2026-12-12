"""Exponential moving average (EMA) of the label-free model's weights.

With ``ema_decay`` d > 0 the trainer keeps a shadow copy of the model, updated after every optimizer step taken as

    ema <- d * ema + (1 - d) * weights

(the first update copies the weights). The shadow never feeds training: it is what the held-out loss is measured on,
what the checkpoint is selected by, and what the saved checkpoint holds.
"""

from __future__ import annotations

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


def make_ema(model: torch.nn.Module, decay: float) -> AveragedModel:
    """A shadow of ``model`` (deep copy, same device) whose ``update_parameters(model)`` applies one EMA step.

    Raises:
        ValueError: If ``decay`` is not in (0, 1).
    """
    if not 0.0 < decay < 1.0:
        raise ValueError(f"ema_decay must be in (0, 1), got {decay}.")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)
    ema.eval()
    return ema


def update_ema_after_step(
    ema: AveragedModel, model: torch.nn.Module, scaler: torch.amp.GradScaler, scale_before: float
) -> None:
    """Update ``ema`` from ``model`` unless the scaler skipped this optimizer step.

    With fp16 autocast ``scaler.step`` leaves the weights alone when a gradient is not finite, and ``scaler.update``
    then lowers the scale. So a scale below ``scale_before`` (read before ``scaler.step``) means the weights did not
    move, and averaging them again would weight the last real step twice. A disabled scaler (bf16 autocast, CPU) keeps
    its scale at 1 and never skips.
    """
    if scaler.get_scale() >= scale_before:
        ema.update_parameters(model)
