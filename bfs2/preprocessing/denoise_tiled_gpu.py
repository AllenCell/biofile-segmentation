"""GPU-resident reimplementation of Cellpose 3's tiled inference loop.

Cellpose's ``core.run_net`` tiles every plane into ``bsize`` patches, runs them
through the net in ``batch_size`` chunks, and reassembles the result with
``transforms.average_tiles`` -- all in NumPy, on the CPU, one plane at a time.
On a real lattice volume (970x1014x702) that is 36 tiles and 5 separate
host->device->host round trips per plane, and a cProfile of the shipping path
(TensorRT + bf16) attributes ~43% of eval wall time to the NumPy tiling and
averaging rather than to the network:

    Stream.synchronize   0.577s   (GPU)
    average_tiles        0.177s   (NumPy)
    resize / make_tiles / pad / reshape  0.15s  (NumPy + cv2)

Because that work holds the GIL, extra ``gpu_slots`` scale poorly: four slots on
one device measured 1.06x (eager) / 1.41x (TensorRT) over a single slot.

This module keeps the identical tiling geometry, taper mask and averaging
arithmetic but does all of it in torch on the device: one upload and one
download per chunk of planes, no per-plane NumPy. Outputs match
``core.run_net`` to float32 rounding (see
``tests/test_preprocessing/test_denoise_tiled_gpu.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["pad_yx", "tile_starts", "taper_mask", "run_net_tiled_gpu"]


def pad_yx(Ly: int, Lx: int, div: int = 16, extra: int = 1) -> tuple[int, int, int, int]:
    """Port of ``cellpose.transforms.get_pad_yx`` for the ``min_size=None`` case.

    Inlined so this module (and its CPU unit tests) do not need Cellpose
    installed; ``test_pad_yx_matches_cellpose`` pins it against upstream.
    """
    ypad = int(div * np.ceil(Ly / div) - Ly)
    xpad = int(div * np.ceil(Lx / div) - Lx)
    half = extra * div // 2
    return half + ypad // 2, half + ypad - ypad // 2, half + xpad // 2, half + xpad - xpad // 2


def tile_starts(length: int, bsize: int, tile_overlap: float) -> tuple[np.ndarray, int]:
    """Return the tile start offsets along one axis, and the tile extent.

    Mirrors the non-augment branch of ``cellpose.transforms.make_tiles``
    exactly, including its ``min(0.5, max(0.05, tile_overlap))`` clamp and the
    ``np.linspace(...).astype(int)`` truncation.
    """
    tile_overlap = min(0.5, max(0.05, tile_overlap))
    extent = int(min(bsize, length))
    n = 1 if length <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * length / bsize))
    return np.linspace(0, length - extent, n).astype(int), extent


def taper_mask(ly: int = 224, lx: int = 224, sig: float = 7.5) -> np.ndarray:
    """Port of ``cellpose.transforms._taper_mask`` (float64, as upstream)."""
    bsize = max(224, max(ly, lx))
    xm = np.arange(bsize)
    xm = np.abs(xm - xm.mean())
    mask = 1 / (1 + np.exp((xm - (bsize / 2 - 20)) / sig))
    mask = mask * mask[:, np.newaxis]
    return mask[
        bsize // 2 - ly // 2 : bsize // 2 + ly // 2 + ly % 2,
        bsize // 2 - lx // 2 : bsize // 2 + lx // 2 + lx % 2,
    ]


def run_net_tiled_gpu(
    net: Any,
    imgi: np.ndarray,
    *,
    device: Any,
    batch_size: int = 32,
    tile_overlap: float = 0.1,
    bsize: int = 224,
    plane_chunk: int = 8,
    amp_dtype: Any = None,
) -> np.ndarray:
    """Run ``net`` over a Z-stack with Cellpose's tiling, keeping tiles on the GPU.

    Parameters
    ----------
    net
        Cellpose network (``model.net``) or any module returning ``(y, style)``.
    imgi
        ``(Lz, Ly, Lx, nchan)`` float32 stack, already normalized/rescaled.
    device
        Torch device the net lives on.
    batch_size
        Tiles per forward pass. Unlike Cellpose's default of 8 (which is *less*
        than the 36 tiles one plane produces here), this is a true batch.
    plane_chunk
        Planes uploaded per iteration. Device memory is
        ``plane_chunk * ntiles * bsize**2 * 4`` bytes for the tiles.
    amp_dtype
        ``torch.bfloat16``/``torch.float16`` to run the forward under autocast,
        or ``None`` for the net's native precision.

    Returns
    -------
    np.ndarray
        ``(Lz, Ly, Lx, nout)`` float32, matching ``cellpose.core.run_net``'s
        first return value.
    """
    import torch

    if imgi.ndim != 4:
        raise ValueError(f"run_net_tiled_gpu expects a (Lz, Ly, Lx, nchan) stack; got shape {imgi.shape}")

    Lz, Ly0, Lx0, nchan = imgi.shape
    nout = int(getattr(net, "nout", 3))

    ypad1, ypad2, xpad1, xpad2 = pad_yx(Ly0, Lx0)
    Ly, Lx = Ly0 + ypad1 + ypad2, Lx0 + xpad1 + xpad2

    ystart, ly = tile_starts(Ly, bsize, tile_overlap)
    xstart, lx = tile_starts(Lx, bsize, tile_overlap)
    ntiles = len(ystart) * len(xstart)

    mask = torch.as_tensor(taper_mask(ly=ly, lx=lx), dtype=torch.float32, device=device)

    # Navg is the same for every plane, so build it once.
    navg = torch.zeros((Ly, Lx), dtype=torch.float32, device=device)
    for y0 in ystart:
        for x0 in xstart:
            navg[y0 : y0 + ly, x0 : x0 + lx] += mask

    out = np.empty((Lz, Ly0, Lx0, nout), dtype=np.float32)
    net.eval()
    with torch.inference_mode():
        for k in range(0, Lz, plane_chunk):
            planes = imgi[k : k + plane_chunk]
            nz = planes.shape[0]
            # (nz, nchan, Ly, Lx) padded, on device.
            x = torch.from_numpy(np.ascontiguousarray(planes.transpose(0, 3, 1, 2))).to(device, torch.float32)
            x = torch.nn.functional.pad(x, (xpad1, xpad2, ypad1, ypad2))

            tiles = torch.empty((nz * ntiles, nchan, ly, lx), dtype=torch.float32, device=device)
            t = 0
            for y0 in ystart:
                for x0 in xstart:
                    tiles[t * nz : (t + 1) * nz] = x[:, :, y0 : y0 + ly, x0 : x0 + lx]
                    t += 1

            ya = torch.empty((nz * ntiles, nout, ly, lx), dtype=torch.float32, device=device)
            for j in range(0, tiles.shape[0], batch_size):
                chunk = tiles[j : j + batch_size]
                if amp_dtype is not None:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        y = net(chunk)[0]
                else:
                    y = net(chunk)[0]
                ya[j : j + batch_size] = y[:, :nout].float()

            yf = torch.zeros((nz, nout, Ly, Lx), dtype=torch.float32, device=device)
            t = 0
            for y0 in ystart:
                for x0 in xstart:
                    yf[:, :, y0 : y0 + ly, x0 : x0 + lx] += ya[t * nz : (t + 1) * nz] * mask
                    t += 1
            yf /= navg

            yf = yf[:, :, ypad1 : Ly - ypad2, xpad1 : Lx - xpad2]
            out[k : k + nz] = yf.permute(0, 2, 3, 1).cpu().numpy()

    return out
