"""Cellpose training flow targets that stay inside their own nucleus.

Cellpose 4.2.1 builds training targets in ``dynamics._extend_centers_gpu``: it diffuses heat from
each mask centre (masked to the mask) and then takes the heat gradient from the four neighbours of
every pixel -- WITHOUT that mask. On a pixel where two nuclei touch, the gradient therefore reads
the neighbouring nucleus's heat, and roughly a fifth of contact pixels get a target pointing more
than 90 degrees away from the one the same nucleus gets on its own (MouseLand/cellpose#1486; the
fix proposed upstream is MouseLand/cellpose#1487). Masking the gradient reads makes every nucleus's
flows identical to those computed with that nucleus alone.

``finetune`` hands ``train_seg`` the ``[labels, labels > 0.5, dy, dx]`` stacks built here, which
sends Cellpose's ``labels_to_flows`` down its "flows precomputed" branch. Delete this module once
the upstream fix ships in the pinned Cellpose.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import find_objects
from skimage.segmentation import relabel_sequential

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

# (dy, dx) of each neighbour, in Cellpose's order: centre, y-1, y+1, x-1, x+1, then the diagonals.
_NEIGHBOR_OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
# Rows of the neighbour table giving y+1, y-1, x+1, x-1 for the central differences. A list, not a
# tuple: numpy and torch both read a tuple index as one index per axis.
_GRADIENT_ROWS = [2, 1, 4, 3]


def _cell_centers(masks: np.ndarray, slices: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-mask diffusion source and extent, as ``cellpose.dynamics.get_centers`` computes them.

    The source is the pixel nearest the mask's mean position, so it always lies inside the mask.
    Labels absent from the image (``None`` slices) get no source.
    """
    present = [(i, s) for i, s in enumerate(slices) if s is not None]
    centers = np.zeros((len(present), 2), dtype=np.int64)
    exts = np.zeros(len(present), dtype=np.int64)
    for k, (i, (sy, sx)) in enumerate(present):
        yi, xi = np.nonzero(masks[sy, sx] == i + 1)
        ymean = int(np.round(yi.sum() / len(yi)))
        xmean = int(np.round(xi.sum() / len(xi)))
        if not ((yi == ymean) & (xi == xmean)).any():
            imin = ((xi - xmean) ** 2 + (yi - ymean) ** 2).argmin()
            ymean, xmean = int(yi[imin]), int(xi[imin])
        centers[k] = (ymean + sy.start, xmean + sx.start)
        exts[k] = (sy.stop - sy.start) + (sx.stop - sx.start) + 2
    return centers, exts


def _diffuse_gradients(T: Any, flat_neighbors: Any, flat_centers: Any, isneighbor: Any, n_iter: int) -> tuple[Any, Any]:
    """Diffuse heat from the mask centres, then take its gradient within each mask.

    Works on NumPy arrays or torch tensors alike (indexing, arithmetic and ``.sum(0)`` only).
    ``T`` is a zeroed flat heat buffer over the padded image, ``flat_neighbors`` the (9, N) flat
    indices of every foreground pixel's neighbours, and ``isneighbor`` (9, N) whether each
    neighbour belongs to the same mask.
    """
    n_neighbors = flat_neighbors.shape[0]
    for _ in range(n_iter):
        T[flat_centers] += 1
        T[flat_neighbors[0]] = (T[flat_neighbors] * isneighbor).sum(0) / n_neighbors
    # The masking below is the fix: an out-of-mask neighbour reads 0, as background already does.
    grads = T[flat_neighbors[_GRADIENT_ROWS]] * isneighbor[_GRADIENT_ROWS]
    return grads[0] - grads[1], grads[2] - grads[3]


def masks_to_flows_2d(masks: np.ndarray, device: Any = None, niter: int | None = None) -> np.ndarray:
    """Unit flow field (2, Ly, Lx) for a 2-D label image (positive labels; gaps are allowed).

    Same diffusion, centres, iteration count and precision as Cellpose's ``masks_to_flows_gpu``,
    except that no gradient reads a neighbouring mask. ``device`` is a torch device to run the
    diffusion on; ``None`` runs it in NumPy.
    """
    masks = np.asarray(masks, dtype=np.int64)
    flows = np.zeros((2, *masks.shape))
    if masks.max() <= 0:
        return flows

    padded = np.pad(masks, 1)
    Lx = padded.shape[1]
    y, x = np.nonzero(padded)
    flat_neighbors = np.stack([(y + dy) * Lx + (x + dx) for dy, dx in _NEIGHBOR_OFFSETS])
    labels_flat = padded.ravel()
    isneighbor = labels_flat[flat_neighbors] == labels_flat[flat_neighbors[0]]

    centers, exts = _cell_centers(masks, find_objects(masks))
    flat_centers = (centers[:, 0] + 1) * Lx + (centers[:, 1] + 1)
    n_iter = 2 * int(exts.max()) if niter is None else niter

    # Cellpose's precision rule, so targets match its own wherever no masks touch.
    use_float32 = padded.size > 4e7 or getattr(device, "type", None) == "mps"
    if device is None:
        T = np.zeros(padded.size, dtype=np.float32 if use_float32 else np.float64)
        dy, dx = _diffuse_gradients(T, flat_neighbors, flat_centers, isneighbor, n_iter)
    else:
        import torch

        T_device = torch.zeros(padded.size, dtype=torch.float32 if use_float32 else torch.float64, device=device)
        dy, dx = _diffuse_gradients(
            T_device,
            torch.from_numpy(flat_neighbors).to(device),
            torch.from_numpy(flat_centers).to(device),
            torch.from_numpy(isneighbor).to(device),
            n_iter,
        )
        dy, dx = dy.cpu().numpy(), dx.cpu().numpy()

    mu = np.stack((dy, dx)).astype(np.float64)
    mu /= 1e-60 + (mu**2).sum(axis=0) ** 0.5
    flows[:, y - 1, x - 1] = mu
    return flows


def labels_to_training_flows(labels: list[np.ndarray], device: Any = None) -> list[np.ndarray]:
    """``[labels, labels > 0.5, dy, dx]`` float32 stacks, the layout ``train_seg`` accepts as precomputed.

    Labels are renumbered to 1..N first (Cellpose renumbers too); the flows do not depend on the order.
    """
    logger.info("Computing training flows for %d label image(s) (neighbour-masked gradients)", len(labels))
    out = []
    for i, label in enumerate(labels):
        label = np.asarray(label)
        if label.ndim != 2:
            raise ValueError(
                f"Training label {i} has shape {label.shape}; expected a 2-D label image. "
                "Fine-tuning stages 2-D slices, so re-run staging if this came from an older layout."
            )
        label = relabel_sequential(label.astype(np.int64))[0]
        out.append(
            np.concatenate((label[None], (label > 0.5)[None], masks_to_flows_2d(label, device=device))).astype(
                np.float32
            )
        )
    return out
