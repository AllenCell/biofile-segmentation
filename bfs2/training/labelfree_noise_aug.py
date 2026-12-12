"""Simulated dim transmitted light for label-free training (``--noise-aug``) and for held-out copies.

A label-free model trained on bright transmitted light (TL) fails on a dim acquisition: at a tenth of the light the
photon noise is three times larger relative to the signal, and the model has never seen it. This module dims recorded
TL with a camera model, so a model can be trained on, and selected on, the light levels it will meet.

The camera model, applied to RAW camera counts x:

    y = offset + gain * Poisson(max(x - offset, 0) * f / gain) + Normal(0, read_noise^2)

rounded and clipped to uint16. ``f`` is the dim factor (1 = the recorded light level), ``offset`` the camera's dark
level in counts, ``gain`` its counts per electron and ``read_noise`` its read noise in counts. The three camera values
are measured, not defaults: the offset from a dark frame, the gain from a photon-transfer fit (temporal variance
against mean of a flat background), the read noise from the dark frame's standard deviation. The recorded stack's
own noise is carried through, scaled by f, so the result is slightly noisier than a real acquisition at that level.

Where it is applied in training. The model's input may be the recorded stack resampled along z onto the model's
grid (``bfs make_labelfree_project --model-voxel-z-um``). The camera model describes the recorded counts, so a tile is
dimmed on the NATIVE grid and then put onto the model grid with the same linear resampling the project build and
prediction use. Dimming the resampled stack instead would add noise that is white along z at a variance the model
never meets: after 2x resampling, the noise of a real dim stack is correlated between adjacent planes (0.6 / 0.9) at
0.625x its native variance.

Normalisation. The trainer z-scores each volume with its own global mean and std. A dimmed tile is z-scored with the
statistics its whole dimmed volume would have, computed from the native stack in closed form:

    mean = offset + f * mean(A c)
    var  = f^2 * var(A c) + gain * f * mean_i(sum_j A_ij^2 c_j) + read_noise^2 * mean_i(sum_j A_ij^2) + 1/12

where c = max(x - offset, 0) on the native grid and A is the resampling matrix (rows sum to 1); 1/12 is the rounding.
These are expectations over the noise; a realised ~2e8-voxel volume differs from them by ~1e-4 relative. The clip to
uint16 is not in them. It acts only on pixels at the camera's ceiling dimmed by less than ~2%, where it cuts the upper
half of the photon noise and lowers the pixel by about sqrt(gain * 65535 / (2 * pi)) counts (0.3% at gain 4.4).

Nothing here touches the trainer's own random streams: all draws come from a separate generator, so with the
augmentation off the trainer is unchanged and with it on every other draw (tile order, flips, gamma) is the same.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import tifffile

if TYPE_CHECKING:
    import torch

    from bfs2.training.labelfree_trainer import LFSourcePair

# The augmentation's generator is seeded with request.seed + this, apart from the trainer's numpy rng and torch
# generator.
SEED_OFFSET = 0x4E41


class Camera(NamedTuple):
    """The values the camera model needs, all measured on the camera that recorded the stacks."""

    offset: float  # dark level, counts
    gain: float  # counts per electron
    read_noise: float  # counts (standard deviation)


def parse_camera(values: Sequence[float]) -> Camera:
    """``(offset, gain, read_noise)`` as a :class:`Camera`.

    Raises:
        ValueError: If there are not three values, or one is out of range.
    """
    if len(values) != 3:
        raise ValueError(
            f"the camera is three values, offset,gain,read_noise (counts, counts per electron, counts); got {values!r}."
        )
    camera = Camera(*(float(v) for v in values))
    if not all(math.isfinite(v) for v in camera) or camera.offset < 0 or camera.gain <= 0 or camera.read_noise < 0:
        raise ValueError(f"the camera needs finite offset >= 0, gain > 0 and read_noise >= 0; got {tuple(camera)}.")
    return camera


def dim_factor_for_mean(raw: np.ndarray, target_mean: float, camera: Camera) -> float:
    """The factor that brings ``raw``'s mid-plane mean (plane Z // 2) to ``target_mean`` counts.

    Raises:
        ValueError: If the target is not between the camera offset and the stack's mid-plane mean.
    """
    mid_mean = float(raw[raw.shape[0] // 2].astype(np.float64).mean())
    if not camera.offset < target_mean < mid_mean:
        raise ValueError(
            f"the dim target {target_mean} must lie between the camera offset {camera.offset} and the stack's "
            f"mid-plane mean {mid_mean:.1f}: dimming only removes light."
        )
    return (target_mean - camera.offset) / (mid_mean - camera.offset)


def dim_volume(raw: np.ndarray, f: float, rng: np.random.Generator, camera: Camera) -> np.ndarray:
    """A whole recorded uint16 stack dimmed by ``f`` under the camera model, as uint16 (see the module docstring)."""
    x = raw.astype(np.float64)
    electrons = rng.poisson(np.maximum(x - camera.offset, 0.0) * f / camera.gain)
    y = camera.offset + camera.gain * electrons + rng.normal(0.0, camera.read_noise, size=x.shape)
    return np.clip(np.rint(y), 0, 65535).astype(np.uint16)


def z_resample_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lo, hi, w)`` with plane i of ``resample_z(v, n_out)`` = ``(1 - w[i]) * v[lo[i]] + w[i] * v[hi[i]]``.

    ``resample_z`` is ``scipy.ndimage.zoom(order=1, mode="nearest", grid_mode=True)``: output plane i sits at input
    coordinate ``(i + 0.5) * n_in / n_out - 0.5``, clamped to the stack (nearest extension).
    """
    c = np.clip((np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5, 0.0, n_in - 1)
    lo = np.floor(c).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo, hi, c - lo


@dataclass
class NativeStack:
    """One training stack's native-grid raw TL and the quantities its dimmed volume statistics need."""

    raw: np.ndarray  # (Z_native, Y, X) uint16 camera counts
    n_out: int  # planes on the model grid (the training input's depth)
    lo: np.ndarray
    hi: np.ndarray
    w: np.ndarray
    mean_ac: float  # mean(A c)
    var_ac: float  # var(A c)
    shot_coef: float  # mean_i sum_j A_ij^2 c_j
    read_coef: float  # mean_i sum_j A_ij^2


def build_native_stack(raw: np.ndarray, model_input: np.ndarray, camera: Camera) -> NativeStack:
    """Check that ``model_input`` is ``raw`` resampled onto the model grid, and precompute the dimmed-volume terms.

    Raises:
        ValueError: If ``model_input`` is not exactly ``clip(rint(resample_z(raw, Z)), 0, 65535)`` -- the native file
            found for a training stack is not the one its model-grid input was built from.
    """
    from bfs2.preprocessing.label_free_z_resample import resample_z

    n_out = int(model_input.shape[0])
    if raw.shape[1:] != model_input.shape[1:]:
        raise ValueError(f"native stack is {raw.shape}, model-grid input is {model_input.shape}: different crops")
    rebuilt = np.clip(np.rint(resample_z(raw, n_out)), 0, 65535).astype(np.uint16)
    if rebuilt.shape != model_input.shape or not np.array_equal(rebuilt, model_input):
        raise ValueError(
            "the native stack does not resample to the training input (clip(rint(resample_z(native, Z))) differs); "
            "pass the recorded stack the model-grid project was built from"
        )
    del rebuilt
    offset = camera.offset
    lo, hi, w = z_resample_taps(raw.shape[0], n_out)
    c_sum = np.empty(raw.shape[0], dtype=np.float64)  # per native plane: sum over (y, x) of c
    for j in range(raw.shape[0]):
        c_sum[j] = np.maximum(raw[j].astype(np.float64) - offset, 0.0).sum()

    def ac_plane(i: int) -> np.ndarray:
        a = np.maximum(raw[lo[i]].astype(np.float64) - offset, 0.0)
        b = np.maximum(raw[hi[i]].astype(np.float64) - offset, 0.0)
        return (1.0 - w[i]) * a + w[i] * b

    n_vox = n_out * raw.shape[1] * raw.shape[2]
    mean_ac = sum(float(ac_plane(i).sum()) for i in range(n_out)) / n_vox
    var_ac = sum(float(((ac_plane(i) - mean_ac) ** 2).sum()) for i in range(n_out)) / n_vox
    sq = np.zeros(raw.shape[0], dtype=np.float64)  # sum_i A_ij^2 per native plane j
    np.add.at(sq, lo, (1.0 - w) ** 2)
    np.add.at(sq, hi, w**2)
    shot_coef = float((sq * c_sum).sum()) / n_vox
    read_coef = float(((1.0 - w) ** 2 + w**2).mean())
    return NativeStack(raw, n_out, lo, hi, w.astype(np.float32), mean_ac, var_ac, shot_coef, read_coef)


def dimmed_volume_stats(ns: NativeStack, f: float, camera: Camera) -> tuple[float, float]:
    """Expected global (mean, std) of the whole model-grid volume dimmed by ``f`` (see the module docstring)."""
    mean = camera.offset + f * ns.mean_ac
    var = f * f * ns.var_ac + camera.gain * f * ns.shot_coef + camera.read_noise**2 * ns.read_coef + 1.0 / 12.0
    return mean, math.sqrt(var)


def dim_counts(x: torch.Tensor, f: float, gen: torch.Generator, camera: Camera) -> torch.Tensor:
    """The camera model on a float tensor of raw counts, unrounded (see the module docstring)."""
    import torch

    lam = (x - camera.offset).clamp_min(0.0) * (f / camera.gain)
    return (
        camera.offset
        + camera.gain * torch.poisson(lam, generator=gen)
        + camera.read_noise * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    )


def dimmed_crop(
    native: torch.Tensor,
    ns: NativeStack,
    start: Sequence[int],
    roi: Sequence[int],
    f: float,
    gen: torch.Generator,
    camera: Camera,
) -> torch.Tensor:
    """The ``(1, *roi)`` z-scored model-grid tile at ``start`` of the stack dimmed by ``f``.

    ``native`` is ``ns.raw`` as a float32 tensor on the training device. The native planes under the tile are dimmed,
    resampled onto the model grid, rounded and clipped like a uint16 stack, and z-scored with
    :func:`dimmed_volume_stats`. A tile reaching past the stack is replicate-padded after normalisation, as the
    trainer's ``_crop_padded`` pads the z-scored stack.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    dims = (ns.n_out, int(native.shape[1]), int(native.shape[2]))
    first = [int(v) for v in start]
    size = [int(v) for v in roi]
    lo = [max(0, first[i]) for i in range(3)]
    hi = [min(dims[i], first[i] + size[i]) for i in range(3)]
    if any(hi[i] <= lo[i] for i in range(3)):
        raise ValueError(f"crop start {tuple(start)} roi {tuple(roi)} misses volume {dims}")
    j0, j1 = int(ns.lo[lo[0]]), int(ns.hi[hi[0] - 1]) + 1
    sub = dim_counts(native[j0:j1, lo[1] : hi[1], lo[2] : hi[2]], f, gen, camera)
    li = torch.as_tensor(ns.lo[lo[0] : hi[0]] - j0, device=sub.device)
    hj = torch.as_tensor(ns.hi[lo[0] : hi[0]] - j0, device=sub.device)
    w = torch.as_tensor(ns.w[lo[0] : hi[0]], device=sub.device)[:, None, None]
    out = (sub[li] * (1.0 - w) + sub[hj] * w).round_().clamp_(0.0, 65535.0)
    mean, std = dimmed_volume_stats(ns, f, camera)
    core = ((out - mean) / std)[None]
    pad_lo = [lo[i] - first[i] for i in range(3)]
    pad_hi = [size[i] - (hi[i] - lo[i]) - pad_lo[i] for i in range(3)]
    if any(pad_lo) or any(pad_hi):
        spec = (pad_lo[2], pad_hi[2], pad_lo[1], pad_hi[1], pad_lo[0], pad_hi[0])
        core = F.pad(core.unsqueeze(0), spec, mode="replicate").squeeze(0)
    return core


def apply_noise_aug(
    x: torch.Tensor,
    coords: Sequence[Sequence[int]],
    native: torch.Tensor,
    ns: NativeStack,
    roi: Sequence[int],
    gen: torch.Generator,
    *,
    prob: float,
    f_range: tuple[float, float],
    camera: Camera,
) -> tuple[torch.Tensor, list[float | None]]:
    """Replace each tile of the ``(B, 1, Z, Y, X)`` batch ``x`` by its dimmed version with probability ``prob``.

    ``coords`` are the batch's tile starts (model grid), in batch order. Returns ``(x, fs)``: ``fs[b]`` is the factor
    tile b was dimmed by, or None when it was left as is. ``x`` is modified in place.
    """
    import torch

    if len(coords) != x.shape[0]:
        raise ValueError(f"{len(coords)} tile starts for a batch of {x.shape[0]}")
    log_lo, log_hi = math.log(f_range[0]), math.log(f_range[1])
    fs: list[float | None] = []
    for b, start in enumerate(coords):
        if float(torch.rand((), generator=gen, device=gen.device)) >= prob:
            fs.append(None)
            continue
        f = math.exp(log_lo + (log_hi - log_lo) * float(torch.rand((), generator=gen, device=gen.device)))
        x[b] = dimmed_crop(native, ns, start, roi, f, gen, camera).to(x.dtype)
        fs.append(f)
    return x, fs


def find_native_file(input_path: Path, native_dirs: Sequence[Path]) -> Path:
    """The native-grid recorded stack for a training input: same file name, in exactly one of ``native_dirs``.

    Raises:
        FileNotFoundError: If no directory, or more than one, holds that name.
    """
    hits = [p for p in (Path(d) / input_path.name for d in native_dirs) if p.is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(
            f"noise augmentation needs the native-grid raw TL of {input_path.name} in exactly one of "
            f"--noise-aug-native-dirs {[str(d) for d in native_dirs]}; found {len(hits)}"
        )
    return hits[0]


def load_native_stacks(
    pairs: Sequence[LFSourcePair], native_dirs: Sequence[Path], camera: Camera, workers: int = 4
) -> dict[Path, NativeStack]:
    """:func:`build_native_stack` for every training pair, keyed by ``pair.input_path`` (read once, kept on the host)."""

    def one(pair: LFSourcePair) -> tuple[Path, NativeStack]:
        native = find_native_file(Path(pair.input_path), native_dirs)
        raw, model_input = tifffile.imread(str(native)), tifffile.imread(str(pair.input_path))
        return pair.input_path, build_native_stack(raw, model_input, camera)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return dict(pool.map(one, pairs))
