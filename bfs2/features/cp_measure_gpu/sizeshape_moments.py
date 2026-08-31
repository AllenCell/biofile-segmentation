"""3D image moments, inertia tensor and eigenvalues, computed on GPU.

``cp_measure``'s CPU size/shape returns 212 features for a 3D mask; the GPU port
implemented 20, and the 192 it skipped are all here: spatial, central and
normalised moments plus the inertia tensor and its eigenvalues. Because the CPU
fallback returned the full set, whether a feature table had 712 or 976 columns
depended on how much GPU memory happened to be free -- see issue #654.

Two properties of ``cp_measure``'s convention drive the implementation:

* Moments are taken over each object's CROPPED mask, so coordinates are local to
  its bounding box. A 4x6x6 box gives ``SpatialMoment_1_0_0 / Volume`` = 1.5,
  the mean of ``z - zmin``, not the mean of ``z``.
* They are unweighted by intensity: ``SpatialMoment_0_0_0`` equals the voxel
  count.

Everything is accumulated PLANE BY PLANE. The routine this supports previously
materialised ``cp.flatnonzero`` over the whole volume plus four per-voxel int64
coordinate arrays -- about 7.5 GB of live temporaries on a 483 M-voxel stack,
which is what exhausted a 48 GB card. Per plane the working set is one image,
and the accumulators are per-label, so memory is O(planes) rather than O(volume).
"""

from __future__ import annotations

import itertools
from math import comb

_MAX_ORDER = 4

#: Every order computed INTERNALLY. The full grid is required even though four
#: of its entries are never emitted: the binomial expansion for a central moment
#: mu_pqr needs every raw moment M_ijk with i<=p, j<=q, k<=r, so omitting
#: (0, 3, *) here silently drops a term and leaves mu_1_3_0 equal to the raw
#: moment instead of zero.
_ALL_ORDERS: tuple[tuple[int, int, int], ...] = tuple(
    (int(a), int(b), int(c)) for a, b, c in itertools.product(range(_MAX_ORDER), repeat=3)
)

#: The subset cp_measure EMITS: all of 0..3 per axis except (0, 3, *). Matching
#: it exactly matters because these become column names a trained classifier is
#: keyed on.
MOMENT_ORDERS: tuple[tuple[int, int, int], ...] = tuple(
    t for t in _ALL_ORDERS if not (t[0] == 0 and t[1] == 3)
)


def moment_feature_names() -> list[str]:
    """Every feature name this module produces, in cp_measure's naming."""
    names = []
    for fam in ("SpatialMoment", "CentralMoment", "NormalizedMoment"):
        names += [f"{fam}_{p}_{q}_{r}" for p, q, r in MOMENT_ORDERS]
    names += [f"InertiaTensor_{i}_{j}" for i in range(3) for j in range(3)]
    names += [f"InertiaTensorEigenvalues_{i}" for i in range(3)]
    return names


def _spatial_moments_by_plane(masks_gpu, bbox_min, max_label, xp):
    """Raw moments ``M[p,q,r][label] = sum (z-zmin)^p (y-ymin)^q (x-xmin)^r``.

    One pass over z. Within a plane the per-voxel offsets depend on the LABEL
    (each object has its own bounding box), so they are gathered per voxel --
    but only for that plane's foreground, never for the volume.

    The 4x4x4 power grid is built once per plane and reused across all 60
    orders, so the cost is 60 weighted bincounts over ~half a million voxels
    rather than 60 passes over the stack.
    """
    zmin, ymin, xmin = bbox_min
    nz, ny, nx = masks_gpu.shape
    n_lab = max_label + 1
    moments = {t: xp.zeros(n_lab, dtype=xp.float64) for t in _ALL_ORDERS}

    y_row = xp.arange(ny, dtype=xp.float64).reshape(ny, 1)
    x_col = xp.arange(nx, dtype=xp.float64).reshape(1, nx)

    for z in range(nz):
        plane = masks_gpu[z]
        sel = plane > 0
        if not bool(sel.any()):
            continue
        lab = plane[sel].astype(xp.int64)
        dz = (float(z) - zmin[lab]).astype(xp.float64)
        dy = (xp.broadcast_to(y_row, plane.shape)[sel] - ymin[lab]).astype(xp.float64)
        dx = (xp.broadcast_to(x_col, plane.shape)[sel] - xmin[lab]).astype(xp.float64)

        # powers[axis][k] = offset**k, computed once and shared by every order.
        zp = [xp.ones_like(dz)]
        yq = [xp.ones_like(dy)]
        xr = [xp.ones_like(dx)]
        for _ in range(1, _MAX_ORDER):
            zp.append(zp[-1] * dz)
            yq.append(yq[-1] * dy)
            xr.append(xr[-1] * dx)

        for p, q, r in _ALL_ORDERS:
            w = zp[p]
            if q:
                w = w * yq[q]
            if r:
                w = w * xr[r]
            moments[(p, q, r)] += xp.bincount(lab, weights=w, minlength=n_lab)
    return moments


def _central_from_spatial(moments, xp):
    """Central moments by binomial expansion of the raw moments.

    ``mu_pqr = sum_ijk C(p,i)C(q,j)C(r,k) (-zc)^(p-i)(-yc)^(q-j)(-xc)^(r-k) M_ijk``

    Algebraic rather than a second pass over the voxels: the raw moments already
    contain everything needed, and re-reading the stack to subtract a centroid
    would double the I/O for no additional information.
    """
    m000 = moments[(0, 0, 0)]
    safe = xp.where(m000 > 0, m000, 1.0)
    zc = moments[(1, 0, 0)] / safe
    yc = moments[(0, 1, 0)] / safe
    xc = moments[(0, 0, 1)] / safe

    central = {}
    for p, q, r in _ALL_ORDERS:
        acc = xp.zeros_like(m000)
        for i in range(p + 1):
            for j in range(q + 1):
                for k in range(r + 1):
                    src = moments[(i, j, k)]
                    coef = comb(p, i) * comb(q, j) * comb(r, k)
                    acc = acc + coef * ((-zc) ** (p - i)) * ((-yc) ** (q - j)) * ((-xc) ** (r - k)) * src
        central[(p, q, r)] = acc
    return central


def _normalized_from_central(central, xp):
    """``eta_pqr = mu_pqr / mu_000 ** (1 + (p+q+r)/3)`` -- scale-invariant moments.

    Orders below 2 are NaN, not computed. scikit-image does the same: a
    normalised moment is a scale-invariant SHAPE descriptor, and at total order
    0 or 1 it degenerates to a constant (1) or to zero-by-construction, carrying
    no shape information. Returning the arithmetic value instead would put four
    columns of 1.0 and 0.0 into every feature table and silently diverge from
    the CPU path this exists to match.
    """
    m000 = central[(0, 0, 0)]
    safe = xp.where(m000 > 0, m000, 1.0)
    out = {}
    for p, q, r in _ALL_ORDERS:
        if p + q + r < 2:
            out[(p, q, r)] = xp.full_like(m000, xp.nan)
        else:
            out[(p, q, r)] = central[(p, q, r)] / (safe ** (1.0 + (p + q + r) / 3.0))
    return out


def _inertia_from_central(central, xp):
    """Inertia tensor and its eigenvalues from the second central moments.

    Eigenvalues come from a BATCHED ``eigvalsh`` over an ``(N, 3, 3)`` stack, so
    N objects cost one call rather than N. The tensor is symmetric by
    construction, so the Hermitian routine is the correct and cheaper one.
    """
    m000 = central[(0, 0, 0)]
    safe = xp.where(m000 > 0, m000, 1.0)
    mu200 = central[(2, 0, 0)] / safe
    mu020 = central[(0, 2, 0)] / safe
    mu002 = central[(0, 0, 2)] / safe
    mu110 = central[(1, 1, 0)] / safe
    mu101 = central[(1, 0, 1)] / safe
    mu011 = central[(0, 1, 1)] / safe

    tensor = xp.empty((m000.shape[0], 3, 3), dtype=xp.float64)
    tensor[:, 0, 0] = mu020 + mu002
    tensor[:, 1, 1] = mu200 + mu002
    tensor[:, 2, 2] = mu200 + mu020
    tensor[:, 0, 1] = tensor[:, 1, 0] = -mu110
    tensor[:, 0, 2] = tensor[:, 2, 0] = -mu101
    tensor[:, 1, 2] = tensor[:, 2, 1] = -mu011

    finite = xp.isfinite(tensor).all(axis=(1, 2))
    eig = xp.zeros((m000.shape[0], 3), dtype=xp.float64)
    if bool(finite.any()):
        vals = xp.linalg.eigvalsh(tensor[finite])
        # Descending, matching skimage's inertia_tensor_eigvals.
        eig[finite] = vals[:, ::-1]
    return tensor, eig


def compute_moments_3d(masks_gpu, bbox_min, unique_labels, max_label, xp) -> dict:
    """All 192 moment/inertia features, as ``{feature_name: array_over_objects}``.

    ``bbox_min`` is ``(zmin, ymin, xmin)`` per label, which the caller already
    accumulates for the bounding-box features -- moments are local to each
    object's box, so they are needed here too and are not recomputed.
    """
    moments = _spatial_moments_by_plane(masks_gpu, bbox_min, max_label, xp)
    central = _central_from_spatial(moments, xp)
    normalized = _normalized_from_central(central, xp)
    tensor, eig = _inertia_from_central(central, xp)

    idx = unique_labels
    out: dict = {}
    for p, q, r in MOMENT_ORDERS:
        out[f"SpatialMoment_{p}_{q}_{r}"] = moments[(p, q, r)][idx]
        out[f"CentralMoment_{p}_{q}_{r}"] = central[(p, q, r)][idx]
        out[f"NormalizedMoment_{p}_{q}_{r}"] = normalized[(p, q, r)][idx]
    for i in range(3):
        for j in range(3):
            out[f"InertiaTensor_{i}_{j}"] = tensor[idx, i, j]
        out[f"InertiaTensorEigenvalues_{i}"] = eig[idx, i]
    return out
