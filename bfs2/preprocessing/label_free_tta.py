"""Test-time augmentation (TTA) for label-free prediction: the ``lf_tta`` CSV parameter.

``none`` predicts once. ``d4_xy`` predicts under each of the 8 dihedral transforms g of the (Y, X) plane
(g = rot90^k o flipX^m, k = 0..3, m = 0, 1; z is never flipped), maps each prediction back by g's inverse and averages
the 8 in float32. The global z-score normalisation that precedes prediction is invariant under g, so only the
sliding-window tiling and the network see the transformed volume.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, get_args

from bfs2.types.requests import as_literal

if TYPE_CHECKING:
    import torch

LfTta = Literal["none", "d4_xy"]
LF_TTA_MODES: tuple[LfTta, ...] = get_args(LfTta)
# (flip X first?, then rot90 k times in (Y, X)); the identity first. Fixed order: flip outer, k inner.
D4_XY: tuple[tuple[bool, int], ...] = tuple((flip, k) for flip in (False, True) for k in range(4))


def resolve_lf_tta(params: Mapping[str, Any]) -> LfTta:
    """``lf_tta`` from the params CSV; blank means ``none``.

    The value is taken as written (surrounding spaces aside): the app's control shows a saved value only when it is
    one of the modes exactly, so anything else is refused here, not run under another spelling.

    Raises:
        ValueError: If the value is not one of ``LF_TTA_MODES``.
    """
    raw = params.get("lf_tta")
    text = "" if raw is None else str(raw).strip()
    return as_literal(text or "none", LF_TTA_MODES, field="lf_tta")


def predict_d4_xy(predict_fn: Callable[[torch.Tensor], torch.Tensor], tensor: torch.Tensor) -> torch.Tensor:
    """Mean over the 8 in-plane dihedral transforms g of ``g^-1(predict_fn(g(tensor)))``, in float32.

    ``tensor`` is ``(B, C, Z, Y, X)``; ``predict_fn`` must return ``(B, C', Z, Y', X')`` with the spatial shape of its
    input (Y and X swap under an odd rotation, and the inverse rotation swaps them back).
    """
    import torch

    acc = predict_fn(tensor).to(torch.float32, copy=True)  # a copy: predict_fn may hand back its input
    for flip, k in D4_XY[1:]:
        x = tensor.flip(-1) if flip else tensor
        y = predict_fn(torch.rot90(x, k, dims=(-2, -1)).contiguous())
        y = torch.rot90(y, -k, dims=(-2, -1))
        acc += (y.flip(-1) if flip else y).float()
    return acc / float(len(D4_XY))
