"""
Sphere geometry helpers for the Spheroid Fluidization plugin.

Provides:
  * Per-frame least-squares sphere fit -> (centre, radius, distance residuals).
  * Outlier filtering by signed distance to the fitted sphere.
  * Conversion between Cartesian (z, y, x) and (latitude, longitude) on the
    fitted sphere.
  * Tangent basis (e_lat, e_lon) at any point on the sphere.
  * Geodesic distance s = R * theta between two points on the sphere.
  * Helmholtz decomposition of a discrete tangent vector field on a
    lat/lon grid -> (divergence, curl) maps via finite differences.
  * Kabsch least-squares rotation for rigid-body drift removal (single + batched).

All routines are *backend-agnostic*: they detect whether the inputs are
numpy or cupy arrays and dispatch to the matching backend's linalg /
trigonometry primitives. The plugin therefore gets GPU acceleration for
free when ``use_gpu='auto'`` and CuPy is installed; CPU numpy paths are
unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bfs2.utils.xp import asnumpy, get_array_module_from_array


def _xp_for(arr: Any) -> Any:
    """Return the numpy / cupy module matching the input array's backend."""
    return get_array_module_from_array(arr)


# ---------------------------------------------------------------------------
# Sphere fitting
# ---------------------------------------------------------------------------


def fit_sphere(points_zyx: Any) -> tuple[Any, float, Any]:
    """Least-squares sphere fit to a set of 3D points.

    Solves the linear system from the algebraic form
    ``x^2 + y^2 + z^2 = 2 cz z + 2 cy y + 2 cx x + (R^2 - cz^2 - cy^2 - cx^2)``
    for ``(cz, cy, cx, k)`` then recovers ``R = sqrt(k + cz^2 + cy^2 + cx^2)``.

    Returns ``(centre_zyx, radius, signed_residuals)`` where
    ``signed_residuals[i] = ||p_i - centre|| - R`` (negative = inside).
    Returns ``(zeros, NaN, NaN array)`` for fewer than 4 points. Backend
    follows the input array (numpy in, numpy out; cupy in, cupy out).
    """
    xp = _xp_for(points_zyx)
    P = xp.asarray(points_zyx, dtype=float)
    n = int(P.shape[0])
    if n < 4:
        return xp.zeros(3, dtype=float), float("nan"), xp.full(n, xp.nan, dtype=float)
    A = xp.column_stack([2.0 * P, xp.ones(n)])
    b = (P * P).sum(axis=1)
    sol, *_ = xp.linalg.lstsq(A, b, rcond=None)
    centre = sol[:3]
    k = sol[3]
    R2 = k + (centre * centre).sum()
    if float(asnumpy(R2)) <= 0:
        return centre, float("nan"), xp.full(n, xp.nan, dtype=float)
    R = float(asnumpy(xp.sqrt(R2)))
    residuals = xp.linalg.norm(P - centre[None, :], axis=1) - R
    return centre, R, residuals


def fit_sphere_batched(points_zyx_batched: Any, mask: Any | None = None) -> tuple[Any, Any, Any]:
    """Vectorized least-squares sphere fit across a batch of frames.

    Inputs:
      * ``points_zyx_batched``: shape ``(B, N, 3)``
      * ``mask``: optional shape ``(B, N)`` boolean; rows where mask is
        False are excluded from the per-frame fit (their ``b`` and ``A``
        rows are zeroed out -- equivalent to dropping them from the
        normal equations).

    Returns ``(centres, radii, residuals)``:
      * ``centres``: ``(B, 3)``
      * ``radii``: ``(B,)``
      * ``residuals``: ``(B, N)`` with NaN where ``mask`` is False.
    """
    xp = _xp_for(points_zyx_batched)
    P = xp.asarray(points_zyx_batched, dtype=float)
    B, N, _ = P.shape
    if mask is None:
        mask = xp.ones((B, N), dtype=bool)
    else:
        mask = xp.asarray(mask).astype(bool)
    weight = mask.astype(P.dtype)[..., None]  # (B, N, 1)
    # Per-frame design matrices: A[b, n] = [2z, 2y, 2x, 1]; targets
    # b[b, n] = z^2 + y^2 + x^2. Multiply by weight to drop excluded rows.
    A = xp.concatenate([2.0 * P, xp.ones((B, N, 1), dtype=P.dtype)], axis=-1) * weight
    rhs = (P * P).sum(axis=-1, keepdims=True) * weight  # (B, N, 1)
    # Solve normal equations: (A^T A) sol = A^T b for each frame.
    AtA = xp.einsum("bni,bnj->bij", A, A)  # (B, 4, 4)
    Atb = xp.einsum("bni,bnj->bij", A, rhs)  # (B, 4, 1)
    counts = mask.sum(axis=-1)
    # Cells with too few points: mark as singular by adding tiny ridge,
    # we'll overwrite their outputs to NaN below.
    ridge = xp.eye(4, dtype=P.dtype)[None, ...] * 1e-12
    sol = xp.linalg.solve(AtA + ridge, Atb)[..., 0]  # (B, 4)
    centres = sol[:, :3]
    k = sol[:, 3]
    R2 = k + (centres * centres).sum(axis=-1)
    radii = xp.where(R2 > 0, xp.sqrt(xp.maximum(R2, 0)), xp.nan)
    # Frames with fewer than 4 points → NaN.
    bad = counts < 4
    radii = xp.where(bad, xp.nan, radii)
    centres = xp.where(bad[:, None], xp.nan, centres)
    diff = P - centres[:, None, :]
    residuals = xp.linalg.norm(diff, axis=-1) - radii[:, None]
    residuals = xp.where(mask, residuals, xp.nan)
    return centres, radii, residuals


# ---------------------------------------------------------------------------
# Lat / lon conversion
# ---------------------------------------------------------------------------


def cartesian_to_latlon(points_zyx: Any, centre: Any) -> tuple[Any, Any]:
    """Convert Cartesian points to (latitude, longitude) in degrees.

    Convention: latitude in [-90, 90] (0 = equator, +90 = +z pole),
    longitude in [-180, 180] (0 = +x axis, +90 = +y axis). Backend
    follows the input.
    """
    xp = _xp_for(points_zyx)
    centre_arr = xp.asarray(centre)
    v = xp.asarray(points_zyx, dtype=float) - centre_arr[None, :]
    r = xp.linalg.norm(v, axis=1)
    safe_r = xp.where(r > 0, r, 1.0)
    lat = xp.degrees(xp.arcsin(xp.clip(v[:, 0] / safe_r, -1.0, 1.0)))
    lon = xp.degrees(xp.arctan2(v[:, 1], v[:, 2]))
    lat = xp.where(r > 0, lat, xp.nan)
    lon = xp.where(r > 0, lon, xp.nan)
    return lat, lon


def tangent_basis(points_zyx: Any, centre: Any) -> tuple[Any, Any]:
    """Return ``(e_lat, e_lon)`` unit vectors tangent to the sphere at each point.

    ``e_lat`` points toward the +z pole (increasing latitude).
    ``e_lon`` points east (increasing longitude). Both shape ``(N, 3)`` in
    ``(z, y, x)`` Cartesian coordinates. Undefined at the poles where
    ``r_xy == 0``; returns zero vectors there. Backend follows input.
    """
    xp = _xp_for(points_zyx)
    centre_arr = xp.asarray(centre)
    v = xp.asarray(points_zyx, dtype=float) - centre_arr[None, :]
    z = v[:, 0]
    y = v[:, 1]
    x = v[:, 2]
    r_xy = xp.sqrt(x * x + y * y)
    safe_r_xy = xp.where(r_xy > 0, r_xy, 1.0)
    r = xp.linalg.norm(v, axis=1)
    safe_r = xp.where(r > 0, r, 1.0)
    # In (z, y, x) ordering: e_lon = (0, x/r_xy, -y/r_xy).
    e_lon = xp.stack([xp.zeros_like(z), x / safe_r_xy, -y / safe_r_xy], axis=1)
    e_lon = xp.where((r_xy > 0)[:, None], e_lon, 0.0)
    # In (z, y, x): e_lat = (r_xy/r, -z*y/(r*r_xy), -z*x/(r*r_xy)).
    e_lat = xp.stack(
        [
            r_xy / safe_r,
            -(z * y) / (safe_r * safe_r_xy),
            -(z * x) / (safe_r * safe_r_xy),
        ],
        axis=1,
    )
    e_lat = xp.where(((r > 0) & (r_xy > 0))[:, None], e_lat, 0.0)
    return e_lat, e_lon


def project_to_tangent(
    vectors_zyx: Any,
    points_zyx: Any,
    centre: Any,
) -> tuple[Any, Any]:
    """Project 3D vectors onto the tangent plane at each point.

    Returns ``(v_lat, v_lon)`` shape ``(N,)`` each. Backend follows input.
    """
    xp = _xp_for(points_zyx)
    e_lat, e_lon = tangent_basis(points_zyx, centre)
    v_lat = (xp.asarray(vectors_zyx) * e_lat).sum(axis=1)
    v_lon = (xp.asarray(vectors_zyx) * e_lon).sum(axis=1)
    return v_lat, v_lon


def geodesic_distance_matrix(
    points_zyx: Any,
    centre: Any,
    radius: float,
) -> Any:
    """Pairwise great-circle distance ``s_ij = R * theta_ij``.

    Returns shape ``(N, N)``. Falls back to NaN if radius is non-finite.
    Backend follows input.
    """
    xp = _xp_for(points_zyx)
    if not np.isfinite(radius) or radius <= 0:
        n = int(points_zyx.shape[0])
        return xp.full((n, n), xp.nan, dtype=float)
    centre_arr = xp.asarray(centre)
    v = xp.asarray(points_zyx, dtype=float) - centre_arr[None, :]
    r = xp.linalg.norm(v, axis=1, keepdims=True)
    safe_r = xp.where(r > 0, r, 1.0)
    u = v / safe_r
    cos_theta = xp.clip(u @ u.T, -1.0, 1.0)
    return radius * xp.arccos(cos_theta)


# ---------------------------------------------------------------------------
# Helmholtz decomposition on a (lat, lon) grid
# ---------------------------------------------------------------------------


def helmholtz_decompose_latlon(
    v_lat: Any,
    v_lon: Any,
    lats_deg: Any,
    lons_deg: Any,
    radius: float,
) -> tuple[Any, Any]:
    """Surface divergence and (z-component of) curl on a regular (lat, lon) grid.

    Inputs ``v_lat``, ``v_lon`` shape ``(L_lat, L_lon)`` are the tangent
    components on the grid. ``lats_deg`` shape ``(L_lat,)`` and
    ``lons_deg`` shape ``(L_lon,)`` are the grid centres in degrees.

    Returns ``(div, curl)`` with the same shape as the inputs. Backend
    follows ``v_lat``.
    """
    xp = _xp_for(v_lat)
    if radius <= 0 or not np.isfinite(radius):
        return xp.full_like(v_lat, xp.nan), xp.full_like(v_lat, xp.nan)
    lat_r = xp.radians(xp.asarray(lats_deg))
    lon_r = xp.radians(xp.asarray(lons_deg))
    cos_lat = xp.cos(lat_r)[:, None]
    tan_lat = xp.tan(lat_r)[:, None]
    dlat = xp.gradient(lat_r)[:, None]
    dlon = xp.gradient(lon_r)[None, :]
    dvlon_dlon = xp.gradient(v_lon, axis=1) / dlon
    dvlat_dlat = xp.gradient(v_lat, axis=0) / dlat
    dvlat_dlon = xp.gradient(v_lat, axis=1) / dlon
    dvlon_dlat = xp.gradient(v_lon, axis=0) / dlat
    safe_cos = xp.where(xp.abs(cos_lat) > 1e-3, cos_lat, xp.nan)
    div = (1.0 / (radius * safe_cos)) * dvlon_dlon + (1.0 / radius) * dvlat_dlat - (tan_lat / radius) * v_lat
    curl = (1.0 / radius) * dvlat_dlon - (1.0 / radius) * dvlon_dlat
    return div, curl


# ---------------------------------------------------------------------------
# Kabsch rigid-body rotation (single + batched)
# ---------------------------------------------------------------------------


def kabsch_rotation(P: Any, Q: Any) -> Any:
    """Best-fit rotation matrix R such that ``R @ P^T ~ Q^T`` (least-squares).

    Both inputs shape ``(N, 3)`` and assumed already centred (or with
    matching centres). Returns shape ``(3, 3)``. Backend follows input.
    """
    xp = _xp_for(P)
    P_arr = xp.asarray(P, dtype=float)
    Q_arr = xp.asarray(Q, dtype=float)
    H = P_arr.T @ Q_arr
    U, _, Vt = xp.linalg.svd(H)
    d = xp.sign(xp.linalg.det(Vt.T @ U.T))
    # Reflection-correction diagonal: (1, 1, sign(det)).
    diag = xp.array([1.0, 1.0, 1.0], dtype=P_arr.dtype)
    diag = xp.where(xp.arange(3) == 2, d, diag)
    D = xp.diag(diag)
    return Vt.T @ D @ U.T


def kabsch_rotation_batched(P: Any, Q: Any, mask: Any | None = None) -> Any:
    """Batched best-fit rotation between paired point clouds.

    Inputs ``P`` and ``Q`` are shape ``(B, N, 3)`` and assumed centred per
    batch (or share a centre). ``mask`` of shape ``(B, N)`` zeroes out
    rows that should be excluded (for missing cells). Returns ``(B, 3, 3)``
    rotation matrices. Each batch slot is computed via SVD of
    ``H = sum_i mask[i] * (P_i ⊗ Q_i)``.
    """
    xp = _xp_for(P)
    P_arr = xp.asarray(P, dtype=float)
    Q_arr = xp.asarray(Q, dtype=float)
    if mask is None:
        mask = xp.ones(P_arr.shape[:2], dtype=bool)
    weight = xp.asarray(mask).astype(P_arr.dtype)[..., None]  # (B, N, 1)
    Pw = P_arr * weight
    Qw = Q_arr * weight
    H = xp.einsum("bni,bnj->bij", Pw, Qw)  # (B, 3, 3)
    U, _, Vt = xp.linalg.svd(H)
    # Reflection correction per batch.
    det = xp.linalg.det(xp.einsum("bij,bjk->bik", xp.transpose(Vt, (0, 2, 1)), xp.transpose(U, (0, 2, 1))))
    d = xp.sign(det)
    eye = xp.broadcast_to(xp.eye(3, dtype=P_arr.dtype), H.shape).copy()
    # Replace [...,2,2] with d.
    sel = xp.zeros((3, 3), dtype=P_arr.dtype)
    sel[2, 2] = 1.0
    Dmat = eye + (d[:, None, None] - 1.0) * sel[None, ...]
    return xp.einsum(
        "bij,bjk,bkl->bil",
        xp.transpose(Vt, (0, 2, 1)),
        Dmat,
        xp.transpose(U, (0, 2, 1)),
    )


def rigid_body_rotation_drift(
    pos_t: Any,
    pos_tplus: Any,
    centre: Any,
) -> Any:
    """Per-cell displacement attributable to spheroid rigid-body rotation.

    Given matched cell positions at time t and t+1 (both shape ``(N, 3)``),
    fit the best rotation R of the cell cloud about ``centre`` and return
    the displacement ``rot_disp_i = R @ (pos_t_i - centre) + centre - pos_t_i``
    for each cell. Subtracting this from ``pos_tplus_i - pos_t_i`` removes
    the rigid-body component of motion. Backend follows input.
    """
    xp = _xp_for(pos_t)
    centre_arr = xp.asarray(centre)
    Pc = xp.asarray(pos_t) - centre_arr[None, :]
    Qc = xp.asarray(pos_tplus) - centre_arr[None, :]
    R = kabsch_rotation(Pc, Qc)
    rotated = (R @ Pc.T).T
    return rotated - Pc


def rigid_body_rotation_drift_batched(
    pos_t: Any,
    pos_tplus: Any,
    centres: Any,
    mask: Any | None = None,
) -> Any:
    """Batched per-cell rigid-body rotation displacement.

    Inputs:
      * ``pos_t``, ``pos_tplus``: shape ``(B, N, 3)``
      * ``centres``: shape ``(B, 3)``
      * ``mask``: optional ``(B, N)`` boolean

    Returns shape ``(B, N, 3)`` rotation displacements. Designed to wire
    directly into the cumulative-Kabsch drift correction without a Python
    loop over consecutive frames.
    """
    xp = _xp_for(pos_t)
    Pc = xp.asarray(pos_t) - xp.asarray(centres)[:, None, :]
    Qc = xp.asarray(pos_tplus) - xp.asarray(centres)[:, None, :]
    R = kabsch_rotation_batched(Pc, Qc, mask=mask)  # (B, 3, 3)
    rotated = xp.einsum("bij,bnj->bni", R, Pc)
    return rotated - Pc


__all__ = [
    "cartesian_to_latlon",
    "fit_sphere",
    "fit_sphere_batched",
    "geodesic_distance_matrix",
    "helmholtz_decompose_latlon",
    "kabsch_rotation",
    "kabsch_rotation_batched",
    "project_to_tangent",
    "rigid_body_rotation_drift",
    "rigid_body_rotation_drift_batched",
    "tangent_basis",
]
