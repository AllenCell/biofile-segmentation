"""Bead-based camera/channel alignment (registration math + pipeline apply).

On a dual-camera microscope some channels share one camera — they are co-registered by
construction and must never be warped — while the rest sit on a second camera, offset/rotated
relative to them. That misregistration degrades label-free membrane training and any measurement
combining channels. Every channel on the second camera is warped onto the reference camera's frame,
each with its own fit (chromatic aberration differs per wavelength).

The fit registers against a FLUORESCENCE channel on the reference camera: beads are bright point
sources there, whereas in brightfield they are rings/dark spots the fit would chase.

Channel names come from image metadata and differ per microscope, so nothing here assumes a naming
convention — :func:`resolve_alignment_channels` derives the split from configured names, falling
back to :data:`CHANNEL_ROLE_SETS` only when nothing is configured. The bead calibration image and
the dataset must use matching channel names.

This module holds the pure, backend-agnostic registration math (bead detection, transform
estimation, warping) shared by the ``bfs2/tools/align_channels.py`` CLI and the preprocessing pipeline,
plus the pipeline-side apply helper that warps the denoised TIFFs of every scene in place.

Heavy/optional deps (numpy/scipy/cupy/tifffile) are imported inside the functions that use
them so this module imports cleanly on a CI runner without them (mirroring the other
``bfs2/preprocessing`` modules). Volume-touching ops run on GPU (CuPy) when a device is
available, else NumPy; point-cloud ops (matching, least-squares) stay on the CPU.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.path_utils import atomic_replace

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Channel-role classification (canonical source of truth; the FMS filelist tool
# re-imports these). ``other:*`` roles only ever map onto an identical name so an
# unknown channel (a dual-camera ``Cam1 left``) never silently absorbs another
# channel's index.
# ---------------------------------------------------------------------------

# Roles keyed by the channel names that fill them (case-insensitive). Empty
# channels share the "empty" role so they map onto whatever the target plate's
# empty channel is called ("Dummy" here, "EM B525/50" there).
CHANNEL_ROLE_SETS: dict[str, set[str]] = {
    "nuclei": {"640"},
    "cyto": {"488"},
    "brightfield": {"tl", "cam1 left"},
    "empty": {"dummy", "em b525/50", "cam2 back"},
}


def classify_channel(name: str, role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS) -> str:
    """Map a channel name to a canonical role, or ``other:<name>`` if unrecognized.

    ``other:*`` roles only ever map onto an identical name (so unknown channels
    like a dual-camera ``Cam1 left`` never silently absorb another channel's index).
    """
    n = (name or "").strip().lower()
    for role, names in role_sets.items():
        if n in names:
            return role
    return f"other:{n}"


def parse_channel_list(value: str | list[str] | None) -> list[str]:
    """Comma-separated channel names (or an already-split list) -> stripped, non-empty names."""
    if value is None:
        return []
    items = value if isinstance(value, list) else str(value).split(",")
    return [str(c).strip() for c in items if str(c).strip()]


def _match_channel(name: str, available: list[str]) -> str | None:
    """``available`` entry matching ``name`` case-insensitively / whitespace-stripped."""
    key = name.strip().lower()
    return next((n for n in available if n.strip().lower() == key), None)


def resolve_alignment_channels(
    channel_names: list[str],
    *,
    ref_channel: str = "",
    ref_camera_channels: str | list[str] = "",
) -> tuple[str, list[str], list[str]]:
    """``(reference, reference_camera, moving)`` for a dataset's channel names.

    Channel names come from image metadata and differ per microscope, so nothing here assumes a
    naming convention — the partition is:

    * ``reference_camera``: the channels sharing the reference camera. They are NEVER warped (they
      are co-registered by construction). Given explicitly via ``ref_camera_channels``.
    * ``reference``: which of those is the fixed volume the fit registers against. It must be a
      fluorescence channel — beads are bright point sources there, whereas in brightfield they are
      rings/dark spots that the fit would chase.
    * ``moving``: everything else, minus ``empty``-roled blank channels (which carry no beads). Each
      moving channel gets its OWN transform — chromatic aberration differs per wavelength.

    Taking ``moving`` as the complement is what makes this general: a channel the role table has
    never heard of (``other:405``) is included without being enumerated anywhere.

    When a parameter is unset the value is auto-derived from :data:`CHANNEL_ROLE_SETS` — reference
    camera = brightfield-roled plus nuclei-roled, reference = the nuclei-roled channel else the
    brightfield-roled one. That reproduces the conventional layout without hardcoding it as the only
    option. If auto-derivation finds nothing (custom naming), this raises rather than guessing.

    Matching is case-insensitive and whitespace-stripped; returned names are the caller's spellings.
    """
    available = [c for c in (n.strip() for n in channel_names) if c]
    if not available:
        raise ValueError("resolve_alignment_channels: no channel names given.")

    requested_camera = parse_channel_list(ref_camera_channels)
    if requested_camera:
        camera: list[str] = []
        for name in requested_camera:
            hit = _match_channel(name, available)
            if hit is None:
                raise ValueError(
                    f"Reference-camera channel {name!r} is not in this dataset (channels: {available}). "
                    f"Set align_ref_camera_channels to names from that list."
                )
            if hit not in camera:
                camera.append(hit)
    else:
        camera = [c for c in available if classify_channel(c) in ("brightfield", "nuclei")]

    if ref_channel.strip():
        reference = _match_channel(ref_channel, available)
        if reference is None:
            raise ValueError(
                f"Reference channel {ref_channel!r} is not in this dataset (channels: {available}). "
                f"Set align_ref_channel to a name from that list."
            )
        if reference not in camera:
            raise ValueError(
                f"Reference channel {reference!r} is not among the reference-camera channels {camera}. "
                f"The fit reference must sit on the reference camera, or it would be warped onto itself. "
                f"Add it to align_ref_camera_channels."
            )
    else:
        reference = next(
            (c for c in camera if classify_channel(c) == "nuclei"),
            next((c for c in camera if classify_channel(c) == "brightfield"), ""),
        )

    if not camera or not reference:
        raise ValueError(
            f"Could not work out which channels share the reference camera from {available}. "
            f"These names are not in the built-in role table, so set align_ref_camera_channels "
            f"(the channels that must never be warped) and align_ref_channel (the fluorescence "
            f"channel among them to register against) explicitly."
        )

    moving = [c for c in available if c not in camera and classify_channel(c) != "empty"]
    if not moving:
        raise ValueError(
            f"No moving channels left to align: every channel in {available} is either on the "
            f"reference camera ({camera}) or an empty/blank channel. Nothing to do."
        )
    return reference, camera, moving


# ---------------------------------------------------------------------------
# Array-backend helpers — the volume-touching ops run on GPU (CuPy) when a device
# is available, else fall back to NumPy. Point-cloud ops (matching, least-squares)
# stay on the CPU: they operate on a few hundred centroids and moving them to the
# GPU would cost more than it saves. Set BFS_ALIGN_CPU=1 to force the CPU path.
# ---------------------------------------------------------------------------


def align_backend() -> tuple[Any, bool]:
    """(array module, on_gpu). CuPy if a CUDA device is visible and BFS_ALIGN_CPU is
    unset, else NumPy."""
    import os

    import numpy as np

    if os.environ.get("BFS_ALIGN_CPU"):
        return np, False
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp, True
    except Exception:  # noqa: BLE001 - any CuPy/CUDA failure -> CPU
        pass
    return np, False


def _module_of(arr: Any) -> Any:
    """The array module (cupy/numpy) backing ``arr``."""
    try:
        from bfs2.utils.xp import get_array_module_from_array

        return get_array_module_from_array(arr)
    except Exception:  # noqa: BLE001
        if hasattr(arr, "__cuda_array_interface__"):
            import cupy as cp

            return cp
        import numpy as np

        return np


def _ndimage_of(arr: Any) -> Any:
    """cupyx.scipy.ndimage for a CuPy array, else scipy.ndimage."""
    try:
        from bfs2.utils.xp import get_scipy_ndimage

        return get_scipy_ndimage(arr)
    except Exception:  # noqa: BLE001
        if hasattr(arr, "__cuda_array_interface__"):
            from cupyx.scipy import ndimage as cndi

            return cndi
        from scipy import ndimage as ndi

        return ndi


def as_numpy(arr: Any) -> Any:
    """Pull an array to the CPU as a NumPy array (``.get()`` for CuPy)."""
    import numpy as np

    return arr.get() if hasattr(arr, "get") else np.asarray(arr)


# ---------------------------------------------------------------------------
# Pure registration math — backend-agnostic (runs on whichever module backs the
# input array); unit-tested on the CPU (NumPy) path.
# ---------------------------------------------------------------------------


def detect_beads(volume: Any, min_distance: int = 5, threshold_rel: float = 0.2, max_beads: int = 2000) -> Any:
    """(N,3) bead centroids (z,y,x) via local-maxima detection. Backend-agnostic and fully
    vectorized: a single ``maximum_filter`` pass finds every voxel that equals the max of its
    (2*min_distance+1) neighbourhood and clears the relative threshold. Runs on GPU when the
    input is a CuPy array; returns CPU (NumPy) centroids either way (the point cloud is tiny)."""
    import numpy as np

    xp = _module_of(volume)
    ndi = _ndimage_of(volume)
    v = xp.asarray(volume, dtype=xp.float32)
    vmin = float(v.min())
    vmax = float(v.max())
    if vmax <= vmin:
        return np.empty((0, 3), dtype=np.float64)
    thresh = vmin + threshold_rel * (vmax - vmin)
    # size=2*min_distance+1 enforces the minimum separation; mode="nearest" keeps edge beads
    # (Z is often shallow) — matching the old exclude_border=False behaviour.
    mx = ndi.maximum_filter(v, size=2 * min_distance + 1, mode="nearest")
    mask = (v == mx) & (v > thresh)
    coords = xp.argwhere(mask)
    if int(coords.shape[0]) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if int(coords.shape[0]) > max_beads:  # keep the brightest max_beads peaks
        vals = v[mask]
        order = xp.argsort(vals)[::-1][:max_beads]
        coords = coords[order]
    return as_numpy(coords).astype(np.float64)


def coarse_shift(moving_vol: Any, fixed_vol: Any, downsample: int = 2) -> Any:
    """Coarse (dz,dy,dx) translation to add to ``moving`` so it matches ``fixed``, via phase
    cross-correlation (manual FFT so it runs on GPU or CPU). Pre-aligns before bead matching so
    large camera offsets don't mismatch beads. ``downsample`` strides the volumes before the FFT
    (a coarse integer shift needs no full resolution) — the dominant memory saver: an 8x-smaller
    grid at downsample=2, 64x at downsample=4."""
    import numpy as np

    xp = _module_of(fixed_vol)
    f = xp.asarray(fixed_vol, dtype=xp.float32)
    m = xp.asarray(moving_vol, dtype=xp.float32)
    if downsample > 1:
        f = f[::downsample, ::downsample, ::downsample]
        m = m[::downsample, ::downsample, ::downsample]
    # cross-power spectrum F_fixed * conj(F_moving) peaks at the shift to add to moving->fixed.
    ff = xp.fft.fftn(f)
    fm = xp.fft.fftn(m)
    r = ff * xp.conj(fm)
    r /= xp.abs(r) + 1e-8
    corr = xp.fft.ifftn(r).real
    peak = int(as_numpy(xp.argmax(corr)))
    idx = np.unravel_index(peak, tuple(int(s) for s in f.shape))
    shape = np.asarray(f.shape)
    shift = np.asarray(idx, dtype=np.float64)
    shift = np.where(shift > shape // 2, shift - shape, shift)  # wrap to [-N/2, N/2]
    return (shift * downsample).astype(np.float64)


def match_beads(moving_pts: Any, fixed_pts: Any, max_dist: float = 8.0, pre_shift: Any = None) -> tuple[Any, Any]:
    """Nearest-neighbour match moving->fixed within ``max_dist`` (voxels). ``pre_shift`` (e.g.
    from :func:`coarse_shift`) is added to the moving points ONLY for the nearest-neighbour
    search, so matching is robust to a large offset; the returned matched arrays are the
    ORIGINAL (unshifted) moving centroids and their matched fixed centroids."""
    import numpy as np
    from scipy.spatial import cKDTree

    m = np.asarray(moving_pts, dtype=np.float64)
    f = np.asarray(fixed_pts, dtype=np.float64)
    if m.size == 0 or f.size == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    query = m + np.asarray(pre_shift, dtype=np.float64) if pre_shift is not None else m
    tree = cKDTree(f)
    dist, idx = tree.query(query, distance_upper_bound=max_dist)
    keep = np.isfinite(dist)
    return m[keep], f[idx[keep]]


def match_channels_guided(
    moving_vol: Any,
    fixed_pts: Any,
    coarse: Any = (0.0, 0.0, 0.0),
    search_radius: int = 6,
    min_rel: float = 0.08,
) -> tuple[Any, Any]:
    """Seed moving-channel bead detection from the SENSITIVE reference channel: for each
    reference (fixed) bead, take the brightest voxel in the moving volume within ``search_radius``
    of the coarse-predicted location and keep it if it clears ``min_rel`` of the moving intensity
    range. Because every kept bead exists in BOTH channels, cross-channel counts match and
    unmatched beads are dropped. Returns ``(moving_pts, fixed_pts_kept)`` matched pairs.
    Backend-agnostic (the volume can be a CuPy array); the point clouds come back on the CPU."""
    import numpy as np

    xp = _module_of(moving_vol)
    v = xp.asarray(moving_vol, dtype=xp.float32)
    fx = np.asarray(fixed_pts, dtype=np.float64)
    if fx.size == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin:
        return np.empty((0, 3)), np.empty((0, 3))
    thresh = vmin + min_rel * (vmax - vmin)
    zmax, ymax, xmax = (int(s) for s in v.shape)
    pred = fx - np.asarray(coarse, dtype=np.float64)  # moving ≈ fixed - coarse
    r = int(search_radius)
    mv: list[list[float]] = []
    keep: list[Any] = []
    for (pz, py, px), fpt in zip(pred, fx, strict=False):
        z, y, x = int(round(pz)), int(round(py)), int(round(px))
        z0, z1 = max(0, z - r), min(zmax, z + r + 1)
        y0, y1 = max(0, y - r), min(ymax, y + r + 1)
        x0, x1 = max(0, x - r), min(xmax, x + r + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        win = as_numpy(v[z0:z1, y0:y1, x0:x1])
        flat = int(win.argmax())
        if float(win.flat[flat]) <= thresh:
            continue
        dz, dy, dx = np.unravel_index(flat, win.shape)
        # float(): np.unravel_index yields numpy signedinteger, and `mv` is declared
        # list[list[float]]. The array below is float64 either way, so this only
        # makes the declared element type true.
        mv.append([float(z0 + dz), float(y0 + dy), float(x0 + dx)])
        keep.append(fpt)
    return (np.asarray(mv, dtype=np.float64).reshape(-1, 3), np.asarray(keep, dtype=np.float64).reshape(-1, 3))


def reject_outlier_pairs(moving_pts: Any, fixed_pts: Any, tol: float = 5.0) -> tuple[Any, Any]:
    """Drop matched pairs whose offset (fixed - moving) deviates from the median offset by more
    than ``tol`` voxels — removes cross-channel mismatches (a guided search grabbing noise)
    before fitting the transform, while keeping genuine field-distortion at the edges."""
    import numpy as np

    m = np.asarray(moving_pts, dtype=np.float64)
    f = np.asarray(fixed_pts, dtype=np.float64)
    if m.shape[0] == 0:
        return m, f
    offset = f - m
    dev = np.linalg.norm(offset - np.median(offset, axis=0), axis=1)
    keep = dev <= tol
    return m[keep], f[keep]


def inlier_pairs(moving_pts: Any, fixed_pts: Any, tol_mad: float = 3.0, min_tol: float = 1.5) -> Any:
    """Boolean inlier mask via iterative affine-residual rejection: fit an affine, keep pairs
    whose residual is within ``max(min_tol, median + tol_mad*MAD)``, refit, repeat. Removes
    extended/saturated 'beads' whose centroid is imprecise (they don't warp cleanly and drag the
    least-squares fit) so the transform is estimated from genuine point beads. Returns an
    all-True mask when there are too few pairs to fit robustly."""
    import numpy as np

    m = np.asarray(moving_pts, dtype=np.float64)
    f = np.asarray(fixed_pts, dtype=np.float64)
    n = m.shape[0]
    mask = np.ones(n, dtype=bool)
    if n < 8:  # too few to spare any — fit on all
        return mask
    for _ in range(3):
        transform = estimate_affine(m[mask], f[mask])
        res = residuals_voxels(m, f, transform, "affine")
        med = float(np.median(res[mask]))
        mad = float(np.median(np.abs(res[mask] - med))) or 1.0
        thr = max(min_tol, med + tol_mad * 1.4826 * mad)
        new = res <= thr
        if int(new.sum()) < 8 or bool(np.array_equal(new, mask)):
            break
        mask = new
    return mask


def intensity_summary(volume: Any, max_samples: int = 8_000_000) -> dict[str, float]:
    """mean/p1/p50/p99 of a channel volume — a per-scope intensity record. Backend-agnostic;
    percentiles are computed on a strided subsample (capped at ``max_samples`` voxels) so a
    huge volume doesn't force a full-array sort/copy — mean stays over the whole volume."""
    xp = _module_of(volume)
    v = xp.asarray(volume, dtype=xp.float32).ravel()
    if int(v.size) == 0:
        return {k: float("nan") for k in ("mean", "p1", "p50", "p99")}
    mean = float(v.mean())
    stride = max(1, int(v.size) // max_samples)
    sample = v[::stride]
    p1, p50, p99 = (float(x) for x in as_numpy(xp.percentile(sample, xp.asarray([1, 50, 99], dtype=xp.float32))))
    return {"mean": mean, "p1": p1, "p50": p50, "p99": p99}


def estimate_translation(moving_pts: Any, fixed_pts: Any) -> Any:
    """Rigid translation (dz,dy,dx) = robust median offset that maps moving onto fixed."""
    import numpy as np

    m, f = np.asarray(moving_pts, dtype=np.float64), np.asarray(fixed_pts, dtype=np.float64)
    if m.shape[0] == 0:
        return np.zeros(3)
    return np.median(f - m, axis=0)


def estimate_affine(moving_pts: Any, fixed_pts: Any) -> Any:
    """3x4 affine ``T`` mapping FIXED voxel coords -> MOVING voxel coords (the convention
    ``scipy.ndimage.affine_transform`` needs to warp moving onto the fixed grid). Solved by
    least squares from matched centroids: ``moving = T @ [fixed, 1]``."""
    import numpy as np

    m, f = np.asarray(moving_pts, dtype=np.float64), np.asarray(fixed_pts, dtype=np.float64)
    if m.shape[0] < 4:  # under-determined -> fall back to translation as a 3x4
        t = estimate_translation(moving_pts, fixed_pts)
        return np.hstack([np.eye(3), -t.reshape(3, 1)])
    fixed_aug = np.hstack([f, np.ones((f.shape[0], 1))])  # N x 4
    sol, *_ = np.linalg.lstsq(fixed_aug, m, rcond=None)  # 4 x 3
    return sol.T  # 3 x 4  (moving = T @ [fixed,1])


def rebase_affine_to_crop(matrix3x4: Any, origin: Any) -> Any:
    """The same 3x4 affine expressed in crop-local voxel coordinates.

    :func:`estimate_affine` is fit in FULL-FOV bead-image coordinates (``moving = A @ fixed + b``).
    A per-scene 3D-bbox crop shifts BOTH channels by the same origin ``o`` (the crop box is
    computed once per scene and applied to every channel), so ``fixed_full = fixed_crop + o`` and
    ``moving_full = moving_crop + o``, giving ``moving_crop = A @ fixed_crop + (b + (A - I) @ o)``.
    Only the translation column changes — the linear part is crop-invariant.
    """
    import numpy as np

    m = np.asarray(matrix3x4, dtype=np.float64)
    a, b = m[:, :3], m[:, 3]
    o = np.asarray(origin, dtype=np.float64)
    return np.hstack([a, (b + (a - np.eye(3)) @ o).reshape(3, 1)])


def apply_translation(volume: Any, shift: Any, order: int = 1) -> Any:
    """Shift ``volume`` by (dz,dy,dx), staying on the input's backend (GPU via cupyx, else scipy)."""
    xp = _module_of(volume)
    ndi = _ndimage_of(volume)
    v = xp.asarray(volume, dtype=xp.float32)
    return ndi.shift(v, xp.asarray(shift, dtype=xp.float32), order=order, mode="constant")


def apply_affine(volume: Any, matrix3x4: Any, order: int = 1) -> Any:
    """Warp ``volume`` by a 3x4 affine (fixed->moving) via ``affine_transform``, on-backend."""
    xp = _module_of(volume)
    ndi = _ndimage_of(volume)
    v = xp.asarray(volume, dtype=xp.float32)
    m = xp.asarray(matrix3x4, dtype=xp.float32)
    return ndi.affine_transform(v, m[:, :3], offset=m[:, 3], order=order, mode="constant")


def transform_points(fixed_pts: Any, matrix3x4: Any) -> Any:
    """Map fixed centroids through a 3x4 affine into moving space (for residuals)."""
    import numpy as np

    f = np.asarray(fixed_pts, dtype=np.float64)
    m = np.asarray(matrix3x4, dtype=np.float64)
    return np.hstack([f, np.ones((f.shape[0], 1))]) @ m.T


def residuals_voxels(moving_pts: Any, fixed_pts: Any, transform: Any, kind: str) -> Any:
    """Per-bead residual magnitude (voxels) after the transform. For ``translation`` the
    moving points are mapped forward by the shift (``m + shift``) and compared to ``fixed``;
    for ``affine`` the fixed points are mapped into moving space and compared to ``moving``.
    Both give ~0 when perfectly aligned; identity (zero transform) gives the raw offset."""
    import numpy as np

    m, f = np.asarray(moving_pts, dtype=np.float64), np.asarray(fixed_pts, dtype=np.float64)
    if m.shape[0] == 0:
        return np.empty(0)
    if kind == "translation":
        return np.linalg.norm((m + np.asarray(transform)) - f, axis=1)
    return np.linalg.norm(transform_points(f, transform) - m, axis=1)


def alignment_stats(residuals: Any, voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> dict[str, float]:
    """median/p95/max/rms residual (voxels and approx µm using mean XY spacing)."""
    import numpy as np

    r = np.asarray(residuals, dtype=np.float64)
    if r.size == 0:
        return {k: float("nan") for k in ("n", "median", "p95", "max", "rms", "median_um")}
    xy_um = float((voxel_um[1] + voxel_um[2]) / 2.0)
    return {
        "n": float(r.size),
        "median": float(np.median(r)),
        "p95": float(np.percentile(r, 95)),
        "max": float(r.max()),
        "rms": float(np.sqrt((r**2).mean())),
        "median_um": float(np.median(r) * xy_um),
    }


def ncc(a: Any, b: Any) -> float:
    """Normalized cross-correlation between two arrays (whole-image alignment confirmation).
    Backend-agnostic (GPU reduction for CuPy inputs)."""
    xp = _module_of(a)
    x = xp.asarray(a, dtype=xp.float32).ravel()
    y = xp.asarray(b, dtype=xp.float32).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = float(xp.linalg.norm(x)) * float(xp.linalg.norm(y))
    return float(as_numpy(xp.dot(x, y)) / denom) if denom > 0 else float("nan")


def radial_profile(
    residuals: Any, fixed_pts: Any, shape_yx: tuple[int, int], n_bins: int = 6
) -> list[dict[str, float]]:
    """Residual vs radius from the FOV centre (optical axis). Rotation/field distortion makes
    residual grow with radius -> a rising profile means translation isn't enough (use affine)."""
    import numpy as np

    r = np.asarray(residuals, dtype=np.float64)
    f = np.asarray(fixed_pts, dtype=np.float64)
    if r.size == 0:
        return []
    cy, cx = shape_yx[0] / 2.0, shape_yx[1] / 2.0
    radius = np.sqrt((f[:, 1] - cy) ** 2 + (f[:, 2] - cx) ** 2)
    rmax = float(radius.max()) or 1.0
    out: list[dict[str, float]] = []
    edges = np.linspace(0, rmax, n_bins + 1)
    for i in range(n_bins):
        m = (radius >= edges[i]) & (radius <= edges[i + 1] if i == n_bins - 1 else radius < edges[i + 1])
        if not m.any():
            continue
        out.append(
            {
                "r_bin_lo": float(edges[i]),
                "r_bin_hi": float(edges[i + 1]),
                "n": float(m.sum()),
                "median_residual": float(np.median(r[m])),
                "max_residual": float(r[m].max()),
            }
        )
    return out


def transform_to_json(
    kind: str,
    transform: Any,
    channel: str,
    voxel_um: tuple[float, float, float],
    reference: str = "",
) -> dict[str, Any]:
    """One ``channel_alignment.json`` entry.

    ``reference`` records the channel this transform was fit against, so the apply stage can skip a
    reference-camera channel without re-deriving the partition, and so each entry is
    self-describing. Omitted (empty) only for a legacy caller.
    """
    import numpy as np

    t = np.asarray(transform).tolist()
    entry: dict[str, Any] = {
        "channel": channel,
        "type": kind,
        ("shift" if kind == "translation" else "matrix"): t,
        "voxel_um": list(voxel_um),
    }
    if reference:
        entry["reference"] = reference
    return entry


# ---------------------------------------------------------------------------
# Bead-image loading + config generation (bead_path -> channel_alignment.json)
# — the orchestration an in-app / headless caller uses without importing scripts/.
# ---------------------------------------------------------------------------


def load_channels(path: str, channel_names: list[str] | None = None) -> dict[str, Any]:  # pragma: no cover - I/O
    """Load channels as (Z,Y,X) volumes from any format (nd2/czi/tiff/zarr). ``channel_names``
    filters case-insensitively; ``None`` loads ALL channels (keys = the file's channel names).

    Uses RemoteND2Reader for every ND2 (local or remote) and BioImage for other formats.
    Heavy readers (bioio/nd2) are imported here so the module still imports on a CI runner without
    them (matching the other function-scoped imports in this file)."""
    import numpy as np

    want = None if channel_names is None else {c.strip().lower(): c.strip() for c in channel_names if c.strip()}
    out: dict[str, Any] = {}
    from bfs2.io.remote_file_utils import get_file_extension

    if get_file_extension(str(path)) == "nd2":
        # EVERY ND2, local or remote -- the local half used to fall through to
        # BioImage, which routes ND2 through the `nd2` package and raises
        # NotImplementedError on a file whose experiment record never finalized.
        # get_file_extension, not .endswith: it strips a presigned URL's query
        # string, which would otherwise hide the extension.
        from bfs2.io.remote_file_utils import RemoteND2Reader

        with RemoteND2Reader(str(path)) as r:
            names = list(r.channels)
            for i, nm in enumerate(names):
                key = nm.strip().lower()
                if want is None or key in want:
                    out[nm.strip() if want is None else want[key]] = np.asarray(r.read_zstack(t=0, c=i, s=0))
        return out
    from bioio import BioImage

    img = BioImage(str(path))
    names = list(img.channel_names)
    for i, nm in enumerate(names):
        key = nm.strip().lower()
        if want is None or key in want:
            out[nm.strip() if want is None else want[key]] = np.asarray(img.get_image_data("ZYX", C=i, T=0))
    return out


def generate_channel_alignment(
    bead_path: str | Path,
    out_json_path: str | Path,
    *,
    moving_channels: list[str] | None = None,
    channel_names: list[str] | None = None,
    transform_kind: str = "affine",
    voxel_um: tuple[float, float, float] | None = None,
    ref_channel: str | None = None,
    ref_camera_channels: str | list[str] = "",
    skip_missing_channels: bool = False,
    min_distance: int = 5,
    threshold_rel: float = 0.2,
    max_match_dist: float = 8.0,
) -> dict[str, Any]:
    """Load a bead calibration image and write ``channel_alignment.json`` (the full bead_path ->
    config orchestration, so an in-app / headless caller doesn't import from ``scripts/``).

    Loads the bead volume via :func:`load_channels` (all channels when ``channel_names`` is
    ``None``, else that case-insensitive subset), resolves the reference channel, then for each
    moving channel registers it onto that reference with :func:`compute_channel_alignment` and
    records its :func:`transform_to_json` entry. The assembled ``{channel: transform}`` dict is
    written to ``out_json_path`` with the shape the apply stage consumes (``type`` +
    ``shift``/``matrix`` keyed by channel name). Volume-touching work runs on the backend
    :func:`align_backend` picks.

    ``ref_channel``: the fixed volume every moving channel is registered against — a FLUORESCENCE
    channel on the reference camera (beads are bright point sources there; in brightfield they are
    rings/dark spots the fit would chase). Matched case-insensitively. When ``None``, resolved by
    role: the nuclei-roled channel, else the brightfield-roled one.

    ``ref_camera_channels``: names sharing the reference camera. They are co-registered by
    construction, so they are never warped even if passed in ``moving_channels``. The reference
    itself is always included.

    ``moving_channels``: leave empty to derive the moving set from the bead image's own channel
    names via :func:`resolve_alignment_channels` — everything not on the reference camera. Pass an
    explicit list only to narrow that.

    ``skip_missing_channels``: when ``True`` (the headless batch behaviour), a moving channel absent
    from the bead image is logged and skipped and the channels that WERE found are still aligned +
    written; when ``False`` (the default, e.g. an interactive request), an absent channel raises.
    Either way, if NO moving channel could be aligned a ``ValueError`` is raised and nothing is
    written.

    Fails loud: ``FileNotFoundError`` if a local bead file is missing, and ``ValueError`` if no
    reference can be resolved, ``ref_channel`` is not in the bead image, a moving channel is absent
    (unless ``skip_missing_channels``), or no channel could be aligned. The channel-name errors show
    the bead image's names alongside the dataset's, because the scheme requires the two to match.

    Returns a summary dict: ``out_path``, ``ref_channel``, ``transform_kind``, ``voxel_um``,
    ``channels`` (aligned moving channels), ``transforms`` (the written JSON), ``n_beads`` and
    ``residuals`` (pre/post median µm) per channel, plus ``volumes`` (loaded per-channel arrays)
    and ``per_channel`` (each channel's full ``result`` dict, ``aligned`` volume, and ``moving``
    volume) so a CLI caller can render its report/QC without reloading.
    """
    import json

    bead = Path(bead_path)
    is_remote = str(bead_path).lower().startswith(("http://", "https://", "s3://"))
    if not is_remote and not bead.exists():
        raise FileNotFoundError(f"Bead calibration image not found: {bead_path}")
    # Rebuilt element-wise: tuple(seq) is tuple[float, ...] and the consumers
    # below take a (z, y, x) triple.
    voxel: tuple[float, float, float] = (
        (float(voxel_um[0]), float(voxel_um[1]), float(voxel_um[2])) if voxel_um is not None else (1.0, 1.0, 1.0)
    )
    moving = parse_channel_list(moving_channels)

    vols = load_channels(str(bead_path), channel_names)
    if not vols:
        raise ValueError(f"No channels loaded from bead image {bead_path} (channel_names={channel_names}).")

    if not moving:
        # No explicit list: derive the partition from the bead image's own channel names, so a
        # caller only has to say which channels share the reference camera (or nothing at all).
        ref_channel, ref_camera_channels, moving = resolve_alignment_channels(
            list(vols), ref_channel=ref_channel or "", ref_camera_channels=ref_camera_channels
        )

    # The reference must exist in the BEAD image — that is the one hard requirement of the scheme:
    # bead and dataset must use matching channel names, or a reference resolved on one is
    # meaningless on the other. Fail loud showing both name sets rather than guessing a mapping.
    ref_name = _match_channel(ref_channel, list(vols)) if ref_channel and ref_channel.strip() else None
    if ref_name is None and ref_channel and ref_channel.strip():
        raise ValueError(
            f"Reference channel {ref_channel!r} is not in bead image {bead_path}.\n"
            f"  bead image channels: {list(vols)}\n"
            f"  requested reference: {ref_channel!r}\n"
            f"The bead image and the dataset must use matching channel names."
        )
    if ref_name is None:
        ref_name = next((n for n in vols if classify_channel(n) == "nuclei"), None) or next(
            (n for n in vols if classify_channel(n) == "brightfield"), None
        )
        if ref_name is None:
            raise ValueError(
                f"No reference channel could be resolved from bead image {bead_path} "
                f"(channels: {list(vols)}). These names are not in the built-in role table — pass "
                f"ref_channel explicitly (align_ref_channel)."
            )
    ref_vol = vols[ref_name]
    never_warp = {c.strip().lower() for c in parse_channel_list(ref_camera_channels)} | {ref_name.strip().lower()}

    transforms: dict[str, dict[str, Any]] = {}
    per_channel: dict[str, dict[str, Any]] = {}
    for ch in moving:
        if ch.strip().lower() in never_warp:
            continue  # on the reference camera — co-registered already, never warp it
        mv = vols.get(ch)
        if mv is None:
            mv = next((v for n, v in vols.items() if n.strip().lower() == ch.lower()), None)
        if mv is None:
            if skip_missing_channels:
                logger.warning("channel %r not in bead image %s; skipping.", ch, bead_path)
                continue
            raise ValueError(
                f"Channel {ch!r} is in the dataset but not in bead image {bead_path}, so no "
                f"transform can be fit for it.\n"
                f"  bead image channels: {list(vols)}\n"
                f"  channels to align:   {moving}\n"
                f"The bead image and the dataset must use matching channel names."
            )
        result, aligned = compute_channel_alignment(
            mv,
            ref_vol,
            ch,
            transform_kind=transform_kind,
            voxel_um=voxel,
            min_distance=min_distance,
            threshold_rel=threshold_rel,
            max_match_dist=max_match_dist,
        )
        transforms[ch] = transform_to_json(transform_kind, result["transform"], ch, voxel, reference=ref_name)
        per_channel[ch] = {"result": result, "aligned": aligned, "moving": mv}

    if not transforms:
        raise ValueError(
            f"No moving channels aligned for bead image {bead_path} "
            f"(requested {moving}, reference resolved to {ref_name!r})."
        )

    out = Path(out_json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(transforms, indent=2))

    return {
        "out_path": str(out),
        "ref_channel": ref_name,
        "transform_kind": transform_kind,
        "voxel_um": list(voxel),
        "channels": sorted(transforms),
        "transforms": transforms,
        "n_beads": {ch: per_channel[ch]["result"]["n_beads_matched"] for ch in per_channel},
        "residuals": {
            ch: {
                "pre_median_um": per_channel[ch]["result"]["pre"]["median_um"],
                "post_median_um": per_channel[ch]["result"]["post"]["median_um"],
            }
            for ch in per_channel
        },
        "volumes": vols,
        "per_channel": per_channel,
    }


# ---------------------------------------------------------------------------
# Scene-TIFF resolution + dual/single-transform registration
# ---------------------------------------------------------------------------


def _scene_channel_tifs(denoise_dir: Path, ch_index: int) -> list[Path]:
    tifs: list[Path] = []
    for scene in sorted(p for p in denoise_dir.iterdir() if p.is_dir()) if denoise_dir.is_dir() else []:
        for tif in sorted(scene.glob("*.tif")):
            if parse_channel_index(tif.name) == ch_index:
                tifs.append(tif)
    return tifs


def align_channel_dual(
    moving_vol: Any,
    fixed_vol: Any,
    channel: str,
    *,
    kinds: tuple[str, ...] = ("translation",),
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_distance: int = 5,
    threshold_rel: float = 0.2,
    max_match_dist: float = 8.0,
    guided: bool = True,
    guided_min_rel: float = 0.08,
) -> tuple[dict[str, tuple[dict[str, Any], Any]], Any, Any]:
    """Register an FL channel onto the reference for EACH transform in ``kinds`` while doing the
    expensive, transform-independent work exactly once: move both volumes to the GPU (if
    available), detect beads, phase-correlate, match, and summarise intensity + pre-alignment
    NCC. Only the per-transform estimate/apply/residuals differ.

    ``guided`` (default) seeds the dim moving channel from the SENSITIVE reference: beads are
    detected in the reference, and each is looked up in the moving channel (so cross-channel
    counts match and only beads present in BOTH survive), then obvious mismatches are rejected.
    Set guided=False to fall back to independent detection + nearest-neighbour matching.

    Returns ``({kind: (result_dict, aligned_cpu)}, moving_points, fixed_points)`` — aligned
    volumes come back as CPU NumPy (uint16-ready for TIFFs); the MATCHED point clouds are
    returned for the detection + zoom QC so they needn't re-detect."""
    import numpy as np

    xp, on_gpu = align_backend()
    fixed = xp.asarray(fixed_vol, dtype=xp.float32)
    moving = xp.asarray(moving_vol, dtype=xp.float32)
    fx_all = detect_beads(fixed, min_distance, threshold_rel)  # sensitive reference master list
    # Phase-correlation coarse pre-alignment so a large camera offset doesn't mismatch beads.
    try:
        coarse = coarse_shift(moving, fixed)
    except Exception:  # noqa: BLE001
        coarse = np.zeros(3)
    if guided:
        mm, ff = match_channels_guided(
            moving, fx_all, coarse, search_radius=max(6, min_distance + 1), min_rel=guided_min_rel
        )
        mm, ff = reject_outlier_pairs(mm, ff)
    else:
        mv_all = detect_beads(moving, min_distance, threshold_rel)
        mm, ff = match_beads(mv_all, fx_all, max_match_dist, pre_shift=coarse)
    n_fixed = int(fx_all.shape[0])
    n_matched = int(mm.shape[0])
    # Fit the transform on point-like inliers (drop extended/saturated blobs whose centroid is
    # imprecise); all matched beads are still returned for QC so the blobs remain visible.
    inliers = inlier_pairs(mm, ff)
    mmf, fff = mm[inliers], ff[inliers]
    # Transform-independent summaries (computed once, shared by every kind), over the fit inliers:
    shape_yx = (int(fixed.shape[-2]), int(fixed.shape[-1]))
    intensity_fl = intensity_summary(moving)
    intensity_bf = intensity_summary(fixed)
    ncc_pre = ncc(moving, fixed)
    pre = residuals_voxels(mmf, fff, np.zeros(3), "translation")  # identity => raw offset
    pre_stats = alignment_stats(pre, voxel_um)
    radial_pre = radial_profile(pre, fff, shape_yx)

    out: dict[str, tuple[dict[str, Any], Any]] = {}
    for kind in kinds:
        transform = estimate_affine(mmf, fff) if kind == "affine" else estimate_translation(mmf, fff)
        post = residuals_voxels(mmf, fff, transform, kind)
        aligned = apply_affine(moving, transform) if kind == "affine" else apply_translation(moving, transform)
        result = {
            "channel": channel,
            "transform_type": kind,
            "transform": np.asarray(transform).tolist(),
            "n_beads_matched": n_matched,
            "n_beads_used": int(mmf.shape[0]),
            "n_beads_moving": n_matched,
            "n_beads_fixed": n_fixed,
            "coarse_shift": np.asarray(coarse).tolist(),
            "intensity_fl": intensity_fl,
            "intensity_bf": intensity_bf,
            "pre": pre_stats,
            "post": alignment_stats(post, voxel_um),
            "ncc_pre": ncc_pre,
            "ncc_post": ncc(aligned, fixed),
            "radial_pre": radial_pre,
            "radial_post": radial_profile(post, fff, shape_yx),
            "voxel_um": list(voxel_um),
        }
        out[kind] = (result, as_numpy(aligned))
    if on_gpu:  # release the GPU volumes before the next channel/dataset
        try:
            from bfs2.utils.xp import free_gpu_memory

            free_gpu_memory()
        except Exception:  # noqa: BLE001
            pass
    return out, mm, ff  # matched moving + fixed centroids (for detection + zoom QC)


def compute_channel_alignment(
    moving_vol: Any,
    fixed_vol: Any,
    channel: str,
    *,
    transform_kind: str = "translation",
    voxel_um: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_distance: int = 5,
    threshold_rel: float = 0.2,
    max_match_dist: float = 8.0,
) -> tuple[dict[str, Any], Any]:
    """Register ``moving_vol`` (an FL channel) onto ``fixed_vol`` (reference) for a single
    transform. Thin wrapper over :func:`align_channel_dual`. Returns ``(result_dict, aligned)``."""
    out, _mv, _fx = align_channel_dual(
        moving_vol,
        fixed_vol,
        channel,
        kinds=(transform_kind,),
        voxel_um=voxel_um,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
        max_match_dist=max_match_dist,
    )
    return out[transform_kind]


# ---------------------------------------------------------------------------
# Pipeline apply — warp the denoised FL TIFFs of every scene in place, idempotently
# ---------------------------------------------------------------------------

ALIGNED_SENTINEL = ".aligned"
#: Dir-level provenance marker (written alongside the per-scene ``.aligned`` sentinels) so a
#: downstream consumer — e.g. label-free training target selection — can tell a denoise folder
#: has been bead-aligned without walking every scene. See :func:`is_aligned_folder`.
ALIGNED_MANIFEST = "alignment.json"
#: Per-scene marker written into each SIBLING preprocessing dir's scene folder after its TIFFs are
#: cropped to the bead-aligned FOV, so the crop is applied exactly once (independent of the
#: denoise dir's ``.aligned`` sentinel). See :func:`_atomic_crop_scene`.
CROP_ALIGNED_SENTINEL = ".crop_aligned"
#: Written immediately BEFORE a scene's staged rename loop and removed once its sentinel
#: lands. A rename is atomic per FILE, never across a scene, so an interrupt part-way through
#: the loop leaves some TIFFs warped, some not, and no sentinel -- and a re-run (the documented
#: recovery for a failed align) would warp the already-warped ones a second time. Silent, and
#: invisible in the output. A leftover journal marks that scene indeterminate so the re-run refuses
#: it by name instead of double-warping. See :func:`_commit_journal`.
COMMIT_JOURNAL = ".aligning.journal"

#: The stage-by-stage orchestrator dispatches the folder-wide ``align`` stage once per scene ROW
#: on a ``ThreadPoolExecutor`` (width ``parallel_scenes``), so several threads can enter
#: :func:`apply_channel_alignment_to_denoise_dir` on the SAME denoise dir at once. The per-scene
#: ``.aligned`` sentinel check is then check-then-act (TOCTOU): two threads both see a scene
#: un-aligned and both warp it (colliding on the shared ``.aligning`` temp and double-warping).
#: Serialize same-dir alignment with an in-process lock (threads, one process) so the first thread
#: aligns every scene and the rest find the sentinels already written and no-op.
_ALIGN_DIR_LOCKS: dict[str, threading.Lock] = {}
_ALIGN_DIR_LOCKS_GUARD = threading.Lock()


def _align_dir_lock(denoise_dir: Path) -> threading.Lock:
    key = str(denoise_dir.resolve())
    with _ALIGN_DIR_LOCKS_GUARD:
        return _ALIGN_DIR_LOCKS.setdefault(key, threading.Lock())


def write_alignment_manifest(denoise_dir: Path, *, channels: list[str], crop_applied: bool) -> dict[str, Any]:
    """Write the dir-level ``alignment.json`` provenance marker into ``denoise_dir``.

    Records that the folder's fluorescence channels were warped onto the reference (``aligned:
    true``), which channels moved, and whether the common-FOV edge crop was applied. Overwrites
    any prior marker so it reflects the latest alignment run. Returns the written manifest dict.
    """
    import json

    manifest = {"aligned": True, "channels": list(channels), "crop_applied": bool(crop_applied)}
    (Path(denoise_dir) / ALIGNED_MANIFEST).write_text(json.dumps(manifest, indent=2))
    return manifest


def is_aligned_folder(folder: Path) -> bool:
    """True when ``folder`` carries bead-alignment provenance.

    Reads the dir-level :data:`ALIGNED_MANIFEST` (``aligned: true``) when present. Folders aligned
    before the manifest existed are still recognized via any per-scene :data:`ALIGNED_SENTINEL`, so
    the check works on legacy projects too. Returns False for an unaligned or missing folder.
    """
    import json

    folder = Path(folder)
    manifest = folder / ALIGNED_MANIFEST
    if manifest.is_file():
        try:
            return bool(json.loads(manifest.read_text()).get("aligned", False))
        except (json.JSONDecodeError, OSError):
            return False
    if folder.is_dir():
        return any((scene / ALIGNED_SENTINEL).exists() for scene in folder.iterdir() if scene.is_dir())
    return False


def _scene_tif_indices(scene: Path, ch_index: int) -> list[Path]:
    """The ``*_C{ch_index}_*.tif`` files directly inside a single scene dir."""
    out: list[Path] = []
    for tif in sorted(scene.glob("*.tif")):
        if parse_channel_index(tif.name) == ch_index:
            out.append(tif)
    return out


def _warp_validity_mask(shape: tuple[int, ...], transform_json: dict[str, Any]) -> Any:
    """Boolean (Z,Y,X) mask of voxels that receive real data (not the ``constant`` zero border)
    under ``transform_json`` — obtained by warping an all-ones volume with the SAME transform
    (order=0 so the mask stays a clean 0/1). Works for both translation and affine warps."""
    import numpy as np

    def _warp(xp: Any) -> Any:
        ones = xp.ones(shape, dtype=xp.float32)
        if transform_json["type"] == "translation":
            return apply_translation(ones, transform_json["shift"], order=0)
        return apply_affine(ones, transform_json["matrix"], order=0)

    xp, on_gpu = align_backend()
    try:
        warped = _warp(xp)
    except Exception:  # pragma: no cover - GPU-only (e.g. VRAM exhausted)
        if not on_gpu:
            raise
        warped = _warp(np)  # the mask is a cheap full-volume temp; CPU is a fine fallback
    return as_numpy(warped) >= 0.5


def _valid_interior_slices(mask: Any) -> tuple[slice, ...] | None:
    """Per-axis slices spanning an all-valid box inside ``mask``.

    Starts from the bounding box of the valid region. For a TRANSLATION warp that region is a solid
    box, so the bounding box IS the exact no-zero-rim crop and it is returned unchanged. An AFFINE
    warp with rotation/shear leaves a rotated parallelepiped whose bounding box still contains
    zero-filled corners, so the box is shrunk about its centre until it fits, then each face is
    pushed back out as far as it can go (recovering the volume a centred shrink gives up when the
    valid region sits off-centre).

    Containment is decided from the box's 2**ndim CORNERS: an affine image of a box is convex and a
    box is the convex hull of its corners, so all-corners-valid means all-voxels-valid. That makes
    each test 8 lookups instead of an O(N) pass over a multi-GB stack, and it is what makes the
    search viable; a final full check still guards against a non-convex mask.

    Returns ``None`` — the caller then skips the crop rather than writing a partially-invalid one —
    if the mask has no valid voxel on some axis or no valid box could be found.
    """
    from itertools import product

    import numpy as np

    ndim = mask.ndim
    bb_lo: list[int] = []
    bb_hi: list[int] = []
    for ax in range(ndim):
        other = tuple(a for a in range(ndim) if a != ax)
        idx = np.nonzero(mask.any(axis=other))[0]  # indices holding any valid voxel
        if idx.size == 0:
            return None
        bb_lo.append(int(idx[0]))
        bb_hi.append(int(idx[-1]) + 1)

    def corners_valid(lo: list[int], hi: list[int]) -> bool:
        """Whether the box ``[lo, hi)`` lies entirely inside the valid region.

        Testing the 8 corners is sufficient, not just cheap: a box is the convex hull of its
        corners and the affine image of a box is convex, so if every corner is valid the whole box
        is. A degenerate box (any axis of zero width) is not valid.
        """
        if any(b <= a for a, b in zip(lo, hi, strict=False)):
            return False
        return all(bool(mask[c]) for c in product(*[(a, b - 1) for a, b in zip(lo, hi, strict=False)]))

    lo, hi = list(bb_lo), list(bb_hi)
    if not corners_valid(lo, hi):
        # Bisect a uniform shrink about a centre known to be inside the valid region. The bbox
        # centre is the natural choice, but a big rotation combined with a large shift can put it
        # OUTSIDE the region — then no candidate box would ever pass and the crop would be skipped
        # entirely. Fall back to the centroid of the valid voxels (per-axis marginals, so no
        # N x ndim index array is materialized for a multi-GB mask).
        centre = [(a + b - 1) / 2.0 for a, b in zip(bb_lo, bb_hi, strict=False)]
        if not bool(mask[tuple(int(round(c)) for c in centre)]):
            for ax in range(ndim):
                other = tuple(a for a in range(ndim) if a != ax)
                weights = mask.sum(axis=other).astype(np.float64)
                centre[ax] = float((np.arange(weights.size) * weights).sum() / weights.sum())
        # Keep the shrinking box inside the bbox even when the centre is off-centre.
        half = [min(c - a, (b - 1) - c) for a, b, c in zip(bb_lo, bb_hi, centre, strict=False)]
        # Round the candidate box OUTWARD. Rounding inward collapses it to zero width at small t
        # (for a non-integer centre ``ceil(c) == floor(c) + 1``), which makes the box invalid at
        # BOTH ends of the range and breaks the bisection's monotonicity: once the first midpoint
        # failed, every smaller t failed too and the search returned None even though a large valid
        # box existed. Outward rounding keeps t=0 a real 1-2 voxel box around the centre, so
        # validity is monotonically decreasing in t as the bisection assumes.
        best: tuple[list[int], list[int]] | None = None
        t_lo, t_hi = 0.0, 1.0
        for _ in range(24):
            t = (t_lo + t_hi) / 2.0
            cand_lo = [max(a, int(np.floor(c - h * t))) for a, c, h in zip(bb_lo, centre, half, strict=False)]
            cand_hi = [min(b, int(np.ceil(c + h * t)) + 1) for b, c, h in zip(bb_hi, centre, half, strict=False)]
            if corners_valid(cand_lo, cand_hi):
                best = (cand_lo, cand_hi)
                t_lo = t
            else:
                t_hi = t
        if best is None:
            logger.warning(
                "No valid interior box found for mask shape %s; skipping the edge crop for this "
                "scene so no partially-invalid box is written.",
                tuple(mask.shape),
            )
            return None
        lo, hi = best
        # Push each face back out as far as it will go (the valid region need not be centred).
        for ax in range(ndim):
            low, high = bb_lo[ax], lo[ax]  # smallest lo[ax] that still fits
            while low < high:
                mid = (low + high) // 2
                trial = list(lo)
                trial[ax] = mid
                if corners_valid(trial, hi):
                    high = mid
                else:
                    low = mid + 1
            lo[ax] = low
            low, high = hi[ax], bb_hi[ax]  # largest hi[ax] that still fits
            while low < high:
                mid = (low + high + 1) // 2
                trial = list(hi)
                trial[ax] = mid
                if corners_valid(lo, trial):
                    low = mid
                else:
                    high = mid - 1
            hi[ax] = low

    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=False))
    if not mask[sl].all():  # final guard: the corner test assumes a convex valid region
        logger.warning("Valid-interior box %s still contains invalid voxels; skipping the edge crop.", sl)
        return None
    return sl


# ---------------------------------------------------------------------------
# Streaming the warp in z-slabs (a scene too large to warp whole)
# ---------------------------------------------------------------------------
#: Host bytes per voxel of the whole-volume warp: the input, its float32 copy, the
#: float32 result and the recast output.
_WARP_INRAM_BYTES_PER_VOXEL = 14
#: Input planes read either side of a slab's footprint; order 0/1 sample at most one
#: plane past floor(coordinate), so 2 keeps every sample inside the sub-volume.
_WARP_HALO = 2
#: > 0 forces the planes per streamed slab (tests); 0 sizes slabs from the host-RAM budget.
_WARP_SLAB_PLANES = 0
#: "auto" streams a scene whose whole-volume warp does not fit the host-RAM budget;
#: "always"/"never" force it.
_WARP_STREAM = "auto"


def _warp_affine_parts(transform_json: dict[str, Any]) -> tuple[Any, Any]:
    """``(A, b)`` with input coordinate ``A @ out + b``, in float64 from the float32 values scipy is given."""
    import numpy as np

    if transform_json["type"] == "translation":
        shift = np.asarray(transform_json["shift"], dtype=np.float32).astype(np.float64)
        return np.eye(3), -shift
    m = np.asarray(transform_json["matrix"], dtype=np.float32).astype(np.float64)
    return m[:, :3], m[:, 3]


def _frac_bits(value: float) -> int:
    """Bits after the binary point of a finite double (0 for integers)."""
    import math

    if value == 0 or float(value).is_integer():
        return 0
    m, e = math.frexp(abs(value))  # value = m * 2**e, 0.5 <= m < 1
    bits = 0
    while m != int(m):
        m *= 2
        bits += 1
    return max(0, bits - e)


def _warp_coordinates_exact(a: Any, b: Any, shape: tuple[int, int, int]) -> bool:
    """Whether every input coordinate ``b + A @ out`` is exact in float64, whole or slab by slab.

    Every term is a multiple of ``2**-k`` (``k`` = the most fractional bits among the matrix
    entries and offsets; indices are integers) bounded by ``|b| + sum |A| * (dim - 1)`` plus the
    slab's integer re-basing. When that bound times ``2**k`` is under ``2**52`` every partial sum
    is representable, so the slab coordinate equals the whole-volume coordinate minus an integer
    and order-0/1 interpolation reads the same samples with the same weights.
    """
    import numpy as np

    k = max(_frac_bits(float(v)) for v in (*np.ravel(a), *np.ravel(b)))
    dims = np.asarray(shape, dtype=np.float64) - 1.0
    bound = float(np.max(np.abs(b) + np.abs(a) @ dims + np.abs(a[:, 0]) * dims[0] + dims[0] + 2 * _WARP_HALO))
    return bound * float(2**k) < float(2**52)


def _input_z_range(a: Any, b: Any, z0: int, z1: int, shape: tuple[int, int, int]) -> tuple[int, int]:
    """Input planes ``[zin0, zin1)`` that output planes ``[z0, z1)`` sample (plus halo), clamped."""
    import math
    from itertools import product

    n_z, n_y, n_x = shape
    zs = [
        float(b[0] + a[0, 0] * z + a[0, 1] * y + a[0, 2] * x)
        for z, y, x in product((z0, z1 - 1), (0, n_y - 1), (0, n_x - 1))
    ]
    zin0 = max(0, math.floor(min(zs)) - _WARP_HALO)
    zin1 = min(n_z, math.ceil(max(zs)) + 1 + _WARP_HALO)
    if zin1 <= zin0:  # the slab samples nothing inside the volume: any one plane gives the zero border
        zin0, zin1 = (0, 1) if zin0 <= 0 else (n_z - 1, n_z)
    return zin0, zin1


def _warp_slab(xp: Any, ndi: Any, sub: Any, a: Any, b: Any, z0: int, zin0: int, out_shape, order: int) -> Any:
    """Output planes ``[z0, z0 + out_shape[0])`` of the warp, from input planes ``[zin0, ...)`` (``sub``)."""
    import numpy as np

    offset = np.asarray(b, dtype=np.float64) + np.asarray(a, dtype=np.float64)[:, 0] * float(z0)
    offset[0] -= float(zin0)
    v = xp.asarray(sub, dtype=xp.float32)
    return ndi.affine_transform(
        v,
        xp.asarray(a, dtype=xp.float64),
        offset=xp.asarray(offset),
        output_shape=tuple(out_shape),
        order=order,
        mode="constant",
    )


def _warp_slab_planes(plane_bytes: int) -> int:
    from bfs2.utils.memory import host_ram_budget_bytes, planes_per_slab

    if _WARP_SLAB_PLANES > 0:
        return int(_WARP_SLAB_PLANES)
    return planes_per_slab(
        plane_bytes, host_ram_budget_bytes() // 4, bytes_per_plane_byte=_WARP_INRAM_BYTES_PER_VOXEL / 2
    )


def _warp_streams(shape: tuple[int, ...], itemsize: int, interp_order: int) -> bool:
    """Whether a scene of this volume shape is warped in z-slabs instead of whole."""
    import numpy as np

    from bfs2.utils.memory import host_ram_budget_bytes

    if _WARP_STREAM == "never" or len(shape) != 3 or shape[0] < 5:
        return False
    voxels = int(np.prod(shape, dtype=np.int64))
    if _WARP_STREAM != "always" and voxels * _WARP_INRAM_BYTES_PER_VOXEL <= host_ram_budget_bytes():
        return False
    if interp_order > 1:
        raise ValueError(
            f"Channel alignment with interp_order={interp_order} needs the whole {tuple(shape)} volume in RAM "
            f"(the spline prefilter couples every plane), which does not fit the host-RAM budget. Use "
            f"interp_order 0 or 1, which warp exactly in z-slabs, or run on a machine with more RAM."
        )
    return True


class _RowIntervalMask:
    """A (Z, Y, X) validity mask stored as one run ``[start, stop)`` per (z, y) row.

    The valid region of an affine warp is convex, so each row of it is a single run; this
    keeps 8 bytes per row instead of a bool per voxel and answers exactly what
    :func:`_valid_interior_slices` asks of a mask (marginal any/sum, voxel and box lookups).
    """

    ndim = 3

    def __init__(self, start: Any, stop: Any, width: int) -> None:
        import numpy as np

        self.start = np.asarray(start, dtype=np.int64)
        self.stop = np.maximum(np.asarray(stop, dtype=np.int64), self.start)
        self.shape = (int(self.start.shape[0]), int(self.start.shape[1]), int(width))

    def __and__(self, other: _RowIntervalMask) -> _RowIntervalMask:
        import numpy as np

        if other.shape != self.shape:
            raise ValueError(f"mask shapes differ: {self.shape} vs {other.shape}")
        return _RowIntervalMask(np.maximum(self.start, other.start), np.minimum(self.stop, other.stop), self.shape[2])

    def _x_coverage(self) -> Any:
        import numpy as np

        diff = np.zeros(self.shape[2] + 1, dtype=np.int64)
        np.add.at(diff, self.start.ravel(), 1)
        np.add.at(diff, self.stop.ravel(), -1)
        return np.cumsum(diff[:-1])

    def sum(self, axis: tuple[int, int]) -> Any:
        lengths = self.stop - self.start
        keep = ({0, 1, 2} - set(axis)).pop()
        if keep == 0:
            return lengths.sum(axis=1)
        if keep == 1:
            return lengths.sum(axis=0)
        return self._x_coverage()

    def any(self, axis: tuple[int, int]) -> Any:
        return self.sum(axis) > 0

    def __getitem__(self, key: Any) -> Any:
        if all(isinstance(k, slice) for k in key):
            return _RowIntervalBox(self, key)
        z, y, x = (int(k) for k in key)
        return bool(self.start[z, y] <= x < self.stop[z, y])


class _RowIntervalBox:
    def __init__(self, mask: _RowIntervalMask, key: tuple[slice, ...]) -> None:
        self.mask, self.key = mask, key

    def all(self) -> bool:
        zs, ys, xs = (range(n)[k] for n, k in zip(self.mask.shape, self.key, strict=True))
        if not (len(zs) and len(ys) and len(xs)):
            return True
        rows = (slice(zs.start, zs.stop), slice(ys.start, ys.stop))
        return bool((self.mask.start[rows] <= xs.start).all() and (self.mask.stop[rows] >= xs.stop).all())


def _ones_warp_slab(mod: Any, a: Any, b: Any, z0: int, z1: int, zin0: int, zin1: int, n_y: int, n_x: int) -> Any:
    """Output planes ``[z0, z1)`` of the order-0 warp of an all-ones volume (input planes ``[zin0, zin1)``)."""
    ndi = _ndimage_of(mod.ones(1, dtype=mod.float32))
    ones = mod.ones((zin1 - zin0, n_y, n_x), dtype=mod.float32)
    return _warp_slab(mod, ndi, ones, a, b, z0, zin0, (z1 - z0, n_y, n_x), 0)


def _warp_validity_mask_streamed(shape: tuple[int, ...], transform_json: dict[str, Any]) -> _RowIntervalMask:
    """:func:`_warp_validity_mask` built slab by slab, as one valid run per row."""
    import numpy as np

    n_z, n_y, n_x = (int(d) for d in shape)
    shape3 = (n_z, n_y, n_x)
    a, b = _warp_affine_parts(transform_json)
    if not _warp_coordinates_exact(a, b, shape3):
        raise ValueError(
            f"The alignment transform {transform_json} cannot be applied exactly in z-slabs to a "
            f"{shape3} volume (its coordinates are not exact in float64)."
        )
    xp, on_gpu = align_backend()
    start = np.zeros((n_z, n_y), dtype=np.int64)
    stop = np.zeros((n_z, n_y), dtype=np.int64)
    planes = _warp_slab_planes(n_y * n_x * 4)
    for z0 in range(0, n_z, planes):
        z1 = min(n_z, z0 + planes)
        zin0, zin1 = _input_z_range(a, b, z0, z1, shape3)
        try:
            warped = _ones_warp_slab(xp, a, b, z0, z1, zin0, zin1, n_y, n_x)
        except Exception:  # pragma: no cover - GPU-only (e.g. VRAM exhausted)
            if not on_gpu:
                raise
            warped = _ones_warp_slab(np, a, b, z0, z1, zin0, zin1, n_y, n_x)
        valid = as_numpy(warped) >= 0.5
        any_row = valid.any(axis=2)
        first = np.argmax(valid, axis=2)
        last = n_x - np.argmax(valid[:, :, ::-1], axis=2)
        count = valid.sum(axis=2)
        if not np.array_equal(np.where(any_row, last - first, 0), count):
            raise ValueError("the warp's valid region is not one run per row; warp this scene whole")
        start[z0:z1] = np.where(any_row, first, 0)
        stop[z0:z1] = np.where(any_row, last, 0)
    return _RowIntervalMask(start, stop, n_x)


def _write_warped_streamed(
    tif: Path, tmp: Path, transform_json: dict[str, Any] | None, interp_order: int, crop: tuple[slice, ...] | None
) -> None:
    """Warp (and/or crop) one TIFF in z-slabs straight to ``tmp`` -- the bytes of the whole-volume path."""
    import numpy as np
    import tifffile

    from bfs2.io.tiff_zstack import TiffZStack
    from bfs2.utils.tiff_writer import needs_bigtiff

    with TiffZStack(tif) as stack:
        n_z, n_y, n_x = stack.shape
        zs, ys, xs = crop if crop is not None else (slice(0, n_z), slice(0, n_y), slice(0, n_x))
        zr = range(n_z)[zs]
        out_shape = (len(zr), len(range(n_y)[ys]), len(range(n_x)[xs]))
        if transform_json is not None:
            a, b = _warp_affine_parts(transform_json)
            if not _warp_coordinates_exact(a, b, stack.shape):
                raise ValueError(
                    f"The alignment transform for {tif.name} cannot be applied exactly in z-slabs "
                    f"(its coordinates are not exact in float64)."
                )
            import scipy.ndimage as sndi
        planes = _warp_slab_planes(n_y * n_x * 4)

        def _planes():
            for z0 in range(zr.start, zr.stop, planes):
                z1 = min(zr.stop, z0 + planes)
                if transform_json is None:
                    slab = stack[z0:z1]
                else:
                    zin0, zin1 = _input_z_range(a, b, z0, z1, stack.shape)
                    warped = _warp_slab(np, sndi, stack[zin0:zin1], a, b, z0, zin0, (z1 - z0, n_y, n_x), interp_order)
                    slab = warped.astype(stack.dtype)
                yield from slab[:, ys, xs]

        nbytes = int(np.prod(out_shape, dtype=np.int64)) * stack.dtype.itemsize
        with tifffile.TiffWriter(str(tmp), bigtiff=needs_bigtiff(nbytes)) as tw:
            tw.write(_planes(), shape=out_shape, dtype=stack.dtype, metadata={"axes": "ZYX"})


def _atomic_crop_scene(scene_dir: Path, sl: tuple[slice, ...], ref_shape: tuple[int, ...]) -> tuple[int, int]:
    """Crop every ``ref_shape`` TIFF in ``scene_dir`` to ``sl`` (atomic per file), so a sibling
    preprocessing crop dir ends up with the SAME dims as the bead-aligned denoise output.

    Independently idempotent via a per-scene :data:`CROP_ALIGNED_SENTINEL` — a re-run skips an
    already-cropped scene, so the crop is never applied twice (which would shrink the stack
    further).

    Returns ``(n_cropped, n_skipped_shape)``. A TIFF whose shape differs from ``ref_shape`` (a
    channel at another resolution) is left untouched and counted as skipped + logged, so a scene
    that silently keeps mismatched dims is visible instead of being reported as fully cropped.
    ``(0, 0)`` when the scene was already done or is missing.

    The sentinel is written only when something was actually cropped: marking an empty (or
    entirely mismatched) scene as done would permanently exclude TIFFs written into it afterwards,
    leaving them at full size while the rest of the outputs are cropped.
    """
    import numpy as np
    import tifffile

    if not scene_dir.is_dir():
        return 0, 0
    sentinel = scene_dir / CROP_ALIGNED_SENTINEL
    _assert_scene_committable(scene_dir)
    if sentinel.exists():
        return 0, 0
    staged: list[tuple[Path, Path]] = []
    skipped = 0
    for tif in sorted(scene_dir.glob("*.tif")):
        with tifffile.TiffFile(str(tif)) as tf:
            shape = tuple(int(d) for d in tf.series[0].shape)
            itemsize = int(np.dtype(tf.series[0].dtype).itemsize)
        if shape != tuple(ref_shape):
            skipped += 1
            logger.warning(
                "Not cropping %s: shape %s does not match the aligned reference shape %s, so this "
                "file keeps different dims from the rest of the scene.",
                tif,
                shape,
                ref_shape,
            )
            continue
        tmp = tif.with_name(tif.name + ".aligning")
        if _warp_streams(shape, itemsize, 0):
            _write_warped_streamed(tif, tmp, None, 0, sl)  # crop only, a slab at a time
        else:
            data = np.asarray(tifffile.imread(str(tif)))
            tifffile.imwrite(str(tmp), data[sl], metadata={"axes": "ZYX"})
        staged.append((tif, tmp))
    if staged:
        with _commit_journal(scene_dir, staged):
            for final_path, tmp in staged:
                atomic_replace(tmp, final_path)
            sentinel.write_text("")
    return len(staged), skipped


@contextlib.contextmanager
def _commit_journal(scene_dir: Path, staged: list[tuple[Path, Path]]) -> Iterator[None]:
    """Guard a staged rename loop so an interrupted commit cannot be silently retried.

    Writes :data:`COMMIT_JOURNAL` listing the files about to be replaced, yields, then removes it.
    If the process dies inside the loop the journal survives, and :func:`_assert_scene_committable`
    turns the next run's re-entry into a named error rather than a second warp.
    """
    journal = scene_dir / COMMIT_JOURNAL
    journal.write_text("\n".join(str(final) for final, _ in staged), encoding="utf-8")
    yield
    # Removed ONLY on the success path -- deliberately not in a `finally`. If an exception
    # propagates out of the rename loop the commit really was interrupted, so the journal must
    # survive to block the retry. (A hard kill leaves it behind for the same reason.)
    journal.unlink(missing_ok=True)


def _assert_scene_committable(scene_dir: Path) -> None:
    """Refuse a scene whose previous commit was interrupted part-way through.

    The files named in the journal may or may not already carry the warp, and nothing on disk
    distinguishes them, so re-running would double-warp an unknown subset. Fail loud with the
    recovery step rather than guess.
    """
    journal = scene_dir / COMMIT_JOURNAL
    if not journal.exists():
        return
    listed = [ln for ln in journal.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raise RuntimeError(
        f"Scene {scene_dir.name} has an interrupted alignment commit ({journal.name} is present), "
        f"so {len(listed)} file(s) may be half-warped and re-running would warp some of them "
        f"twice:\n  " + "\n  ".join(listed[:8]) + ("\n  ..." if len(listed) > 8 else "") + "\n"
        f"Restore this scene from the previous pipeline stage (re-run extraction/denoise for it), "
        f"then delete {journal} and re-run alignment."
    )


def _scene_transforms(
    scene_name: str,
    moving: dict[str, tuple[int, dict[str, Any]]],
    *,
    is_crop_layout: bool,
    scene_origins: dict[str, tuple[int, int, int]] | None,
    denoise_dir: Path,
) -> dict[int, dict[str, Any]]:
    """``{channel TIFF index: transform}`` for ONE scene, with affine matrices rebased into that
    scene's crop-local coordinates via :func:`rebase_affine_to_crop`.

    Translation transforms are crop-invariant and pass through untouched. An affine on a crop
    layout needs the scene's crop origin; raises a fail-loud ``ValueError`` naming the scene when
    it wasn't supplied, rather than warping with a wrong absolute offset.
    """
    origin = (scene_origins or {}).get(scene_name)
    out: dict[int, dict[str, Any]] = {}
    for ch, (idx, tj) in moving.items():
        if tj.get("type") == "affine" and is_crop_layout:
            if origin is None:
                raise ValueError(
                    f"Affine channel-alignment transform for {ch!r} cannot be applied to scene "
                    f"{scene_name!r} under {denoise_dir}: folder {denoise_dir.name!r} is a crop "
                    f"layout, so the full-FOV affine matrix must be rebased by that scene's crop "
                    f"origin, but no origin was supplied for it. Pass scene_origins={{scene_name: "
                    f"(crop_z_min, crop_y_min, crop_x_min)}} — the orchestrator reads these from the "
                    f"filelist CSV / configs/detected_crops.csv — or re-run alignment with "
                    f"--transform translation, which is crop-invariant."
                )
            tj = {**tj, "matrix": rebase_affine_to_crop(tj["matrix"], origin).tolist()}
        out[idx] = tj
    return out


def apply_channel_alignment_to_denoise_dir(
    denoise_dir: Path,
    transforms: dict[str, dict[str, Any]],
    name_to_idx: dict[str, int],
    *,
    interp_order: int = 1,
    edge_crop: bool = True,
    also_crop_dirs: list[Path] | None = None,
    scene_origins: dict[str, tuple[int, int, int]] | None = None,
    reference_channels: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Warp the moving-channel TIFFs of every scene under ``denoise_dir`` in place onto the
    (untouched) reference, then crop all channels to their common valid FOV.

    ``transforms`` is keyed by moving-channel NAME (as written by :func:`transform_to_json`);
    ``name_to_idx`` maps a lower-cased channel name to its ``_C{idx}_`` TIFF index. For each
    moving channel we resolve its per-scene TIFFs via the ``_C{idx}_`` tag and warp them with
    :func:`apply_translation` / :func:`apply_affine` (``order=interp_order``), recasting to the
    original dtype.

    Reference-camera channels are never warped — they are co-registered by construction and the
    fit's fixed target. They are recognized from each entry's ``reference`` field (written by
    :func:`transform_to_json`), so no naming convention is assumed. ``reference_channels`` supplies
    the same information for a LEGACY JSON written before that field existed: any entry naming one
    of those channels is skipped with a warning telling the user to regenerate. The brightfield role
    is also always skipped, for legacy files with neither.

    Idempotency: a scene is skipped when a ``.aligned`` sentinel file already exists inside it,
    and the sentinel is written once the scene is aligned — so re-running never double-warps.

    Fail-loud: if a moving channel maps to ZERO TIFFs across all scenes, a ``ValueError`` is
    raised naming the channel + what was searched (instead of silently no-op'ing).

    Affine crop-origin safety (``scene_origins``): an affine matrix is fit in full-FOV bead-image
    coordinates, so its translation column is wrong on per-scene 3D-bbox-cropped stacks. Pass
    ``scene_origins`` — ``{scene folder name: (z0, y0, x0)}``, the crop box origin that scene was
    cut at — and each scene's matrix is rebased into crop-local coordinates via
    :func:`rebase_affine_to_crop` before warping. When ``denoise_dir`` is a crop layout (its folder
    name contains "crop"), an affine transform for a scene with NO origin raises a clear error
    rather than warping with a wrong offset. Translation transforms are crop-invariant and never
    need an origin.

    Edge-crop (``edge_crop=True``): after warping the moving channels, the common valid interior
    (intersection of the non-zero-border regions the ``constant`` warp introduces across every
    warped channel) is computed and ALL channel TIFFs in the scene — moving AND reference — are
    cropped to it, so the brightfield input and FL target keep the same FOV with no zero rim.

    ``also_crop_dirs``: sibling preprocessing dirs (e.g. ``Raw_Crop``, ``BROffsetCorrected_Crop``)
    whose same-named scene folders are cropped to the SAME slice, so every preprocessing output
    shares the bead-aligned Z/XY dims. Crop-only (the intermediates are not re-warped),
    independently idempotent per scene (:data:`CROP_ALIGNED_SENTINEL`).

    Returns ``{"scenes_aligned": int, "channels": list[str], "crop_applied": bool,
    "sibling_scenes_cropped": int, "tifs_skipped_shape": int}`` — the last counting TIFFs left
    uncropped because their shape didn't match the aligned reference (they keep different dims).
    """
    import numpy as np
    import tifffile

    denoise_dir = Path(denoise_dir)
    is_crop_layout = "crop" in denoise_dir.name.lower()

    # Channels that must never be warped: the reference each entry was fit against (self-describing,
    # no naming convention assumed), plus any legacy-supplied reference-camera names.
    never_warp = {str(tj["reference"]).strip().lower() for tj in transforms.values() if tj.get("reference")}
    legacy_refs = {str(c).strip().lower() for c in (reference_channels or []) if str(c).strip()}

    # Resolve the moving channels and validate upfront so we never partially warp a scene before
    # discovering a bad channel.
    moving: dict[str, tuple[int, dict[str, Any]]] = {}
    for ch, tj in transforms.items():
        key = ch.strip().lower()
        # The brightfield fallback is for LEGACY transforms only (no "reference"
        # field), which predate the reference-camera change and assumed every
        # brightfield sat on the reference camera. A transform that names its
        # reference is self-describing: if align_ref_camera_channels put a
        # brightfield channel in `moving`, it must be warped like any other, and
        # skipping it shipped a mis-registered scene with no error.
        if key in never_warp or (not tj.get("reference") and classify_channel(ch) == "brightfield"):
            continue  # on the reference camera — the fixed target, never warp it
        if key in legacy_refs:
            logger.warning(
                "Transforms file has an entry for reference-camera channel %r but no 'reference' "
                "field — it predates the reference-camera change. Skipping it (that channel is "
                "co-registered already); regenerate channel_alignment.json to silence this.",
                ch,
            )
            continue
        idx = name_to_idx.get(ch.lower())
        if idx is None:
            raise ValueError(
                f"Channel {ch!r} has no index in name_to_idx (keys: {sorted(name_to_idx)}). "
                f"Cannot resolve its _C<idx>_ TIFFs under {denoise_dir}."
            )
        if not _scene_channel_tifs(denoise_dir, idx):
            raise ValueError(
                f"Channel {ch!r} (index _C{idx}_) matched ZERO TIFFs under {denoise_dir} "
                f"(searched every scene subdir for '*_C{idx}_*.tif'). Nothing to align — check "
                f"the channel-name->index map and that the denoise directory is correct."
            )
        moving[ch] = (idx, tj)

    scenes = sorted(p for p in denoise_dir.iterdir() if p.is_dir()) if denoise_dir.is_dir() else []
    # Resolve each scene's transforms (affine rebased to its crop origin) BEFORE any write, so a
    # scene missing the origin an affine needs fails loud instead of partially warping the folder.
    # Already-aligned scenes are skipped: a re-run must stay a clean no-op even if the crop origins
    # are no longer resolvable.
    scene_tf: dict[str, dict[int, dict[str, Any]]] = {}
    for scene in scenes:
        if (scene / ALIGNED_SENTINEL).exists():
            continue
        if any(_scene_tif_indices(scene, idx) for idx, _ in moving.values()):
            scene_tf[scene.name] = _scene_transforms(
                scene.name,
                moving,
                is_crop_layout=is_crop_layout,
                scene_origins=scene_origins,
                denoise_dir=denoise_dir,
            )

    sibling_dirs = [Path(d) for d in (also_crop_dirs or [])]
    scenes_aligned = 0
    sibling_scenes_cropped = 0
    tifs_skipped_shape = 0
    crop_applied = False
    # Serialize concurrent same-dir callers (the align stage is dispatched once per scene row on a
    # ThreadPoolExecutor): the first thread aligns every scene; the rest find the sentinels written
    # and no-op. Without this the per-scene ``.aligned`` check below is a TOCTOU race that would
    # double-warp a scene and collide on its shared ``.aligning`` temp path.
    with _align_dir_lock(denoise_dir):
        for scene in scenes:
            sentinel = scene / ALIGNED_SENTINEL
            if sentinel.exists():
                continue  # already aligned — do not double-warp
            # A leftover journal means a previous commit died inside the rename loop, so an
            # unknown subset of this scene is already warped. Refuse rather than warp it again.
            _assert_scene_committable(scene)

            # Map each scene TIF a moving channel warps to its transform, and build the common
            # validity mask from shapes + transforms alone (no pixel read of a warped result).
            tj_by_path: dict[Path, dict[str, Any]] = {}
            valid = None  # intersection validity mask across warped channels
            moving_shapes: list[tuple[dict[str, Any], tuple[int, ...]]] = []
            stream_scene = False  # warp in z-slabs: the scene does not fit in RAM whole
            for idx, tj in scene_tf.get(scene.name, {}).items():
                ch_tifs = _scene_tif_indices(scene, idx)
                for tif in ch_tifs:
                    tj_by_path[tif] = tj
                if ch_tifs:
                    with tifffile.TiffFile(str(ch_tifs[0])) as tf:
                        shp = tuple(int(d) for d in tf.series[0].shape)
                        itemsize = int(np.dtype(tf.series[0].dtype).itemsize)
                    stream_scene = stream_scene or _warp_streams(shp, itemsize, interp_order)
                    moving_shapes.append((tj, shp))
            for tj, shp in moving_shapes if edge_crop else []:
                vmask = _warp_validity_mask_streamed(shp, tj) if stream_scene else _warp_validity_mask(shp, tj)
                if valid is not None and vmask.shape != valid.shape:
                    raise ValueError(
                        f"Moving channels in scene {scene.name} under {denoise_dir} have "
                        f"different shapes ({tuple(valid.shape)} vs {tuple(vmask.shape)}), so "
                        f"no common valid FOV can be computed. Align channels that share a "
                        f"resolution, or exclude the odd channel from the transforms JSON."
                    )
                valid = vmask if valid is None else (valid & vmask)
            if not tj_by_path:
                continue  # no moving-channel TIFFs in this scene — leave it (no sentinel)

            sl = None
            if edge_crop and valid is not None:
                sl0 = _valid_interior_slices(valid)
                if sl0 is not None and any(s != slice(0, d) for s, d in zip(sl0, valid.shape, strict=False)):
                    sl = sl0

            # Stage every changed TIF (warped and/or edge-cropped) to a sibling temp, then
            # atomically replace it over the original and drop the sentinel LAST. An interrupted
            # run leaves the originals intact (a re-run redoes the scene cleanly), so the in-place
            # warp can never be applied twice — the destructive window shrinks to the rename loop.
            # The rename goes through ``atomic_replace``, not bare ``os.replace``: on Windows the
            # rename fails outright with PermissionError [WinError 5] while any other handle holds
            # the temp or the destination open — a virus scanner reading the just-written temp is
            # enough — and here that lands INSIDE the journal, so a transient lock would leave the
            # scene needing manual recovery instead of just retrying a few milliseconds later.
            tifs = sorted(scene.glob("*.tif")) if sl is not None else list(tj_by_path)
            staged: list[tuple[Path, Path]] = []
            for tif in tifs:
                tj = tj_by_path.get(tif)
                if stream_scene:
                    with tifffile.TiffFile(str(tif)) as tf:
                        tif_shape = tuple(int(d) for d in tf.series[0].shape)
                    will_crop = sl is not None and tif_shape == tuple(valid.shape)
                    if sl is not None and not will_crop:
                        tifs_skipped_shape += 1
                        logger.warning(
                            "Not cropping %s: shape %s does not match the aligned reference shape %s, "
                            "so this file keeps different dims from the rest of the scene.",
                            tif,
                            tif_shape,
                            tuple(valid.shape),
                        )
                    if tj is None and not will_crop:
                        continue
                    tmp = tif.with_name(tif.name + ".aligning")
                    _write_warped_streamed(tif, tmp, tj, interp_order, sl if will_crop else None)
                    staged.append((tif, tmp))
                    continue
                vol = np.asarray(tifffile.imread(str(tif)))
                will_crop = sl is not None and vol.shape == valid.shape
                if sl is not None and not will_crop:
                    # A channel at another resolution: it cannot take the common crop, so it keeps
                    # different dims from the rest of the scene. Surface it instead of hiding it.
                    tifs_skipped_shape += 1
                    logger.warning(
                        "Not cropping %s: shape %s does not match the aligned reference shape %s, "
                        "so this file keeps different dims from the rest of the scene.",
                        tif,
                        vol.shape,
                        tuple(valid.shape),
                    )
                if tj is None and not will_crop:
                    continue  # non-moving TIF the crop doesn't touch — leave unchanged
                out = vol
                if tj is not None:
                    if tj["type"] == "translation":
                        out = as_numpy(apply_translation(out, tj["shift"], order=interp_order)).astype(vol.dtype)
                    else:
                        out = as_numpy(apply_affine(out, tj["matrix"], order=interp_order)).astype(vol.dtype)
                if will_crop:
                    out = out[sl]
                tmp = tif.with_name(tif.name + ".aligning")
                tifffile.imwrite(str(tmp), out, metadata={"axes": "ZYX"})
                staged.append((tif, tmp))
            # The journal must stay live until the SENTINEL exists, not merely until the
            # replaces finish: between the two the scene has warped TIFFs and no marker
            # at all, so an interrupt there (including inside sibling cropping) would let
            # a retry warp it a second time. Sentinel write is the commit point.
            with _commit_journal(scene, staged):
                for final_path, tmp in staged:
                    atomic_replace(tmp, final_path)
                if sl is not None:
                    crop_applied = True
                    # Propagate the exact same crop to the matching scene folder in every
                    # sibling preprocessing crop dir, so all preprocessing outputs share
                    # the bead-aligned dims.
                    for sib in sibling_dirs:
                        n_cropped, n_skipped = _atomic_crop_scene(sib / scene.name, sl, valid.shape)
                        tifs_skipped_shape += n_skipped
                        if n_cropped:
                            sibling_scenes_cropped += 1
                sentinel.write_text("")
            scenes_aligned += 1

    # Record dir-level provenance when this run aligned any scene, so downstream (label-free
    # training target selection) can distinguish an aligned denoise folder from an unaligned one.
    if scenes_aligned > 0:
        write_alignment_manifest(denoise_dir, channels=sorted(moving), crop_applied=crop_applied)

    return {
        "scenes_aligned": scenes_aligned,
        "channels": sorted(moving),
        "crop_applied": crop_applied,
        "sibling_scenes_cropped": sibling_scenes_cropped,
        "tifs_skipped_shape": tifs_skipped_shape,
    }
