"""
Active Brownian Particle (ABP) null-model physics on a spherical surface.

This module simulates cells migrating on a hollow acinar spheroid as
self-propelled particles constrained to a sphere. It is the physically
motivated replacement for a Lennard-Jones null model: cell steric exclusion is
a *soft* finite Hertzian repulsion (not a stiff ``r^-12`` core) and cell-cell
adhesion is a *short-ranged* Morse potential (not LJ's long ``r^-6`` tail whose
liquid-gas phase separation produces the spurious clumps-and-voids artifact).
Migration is modelled by active self-propulsion with tunable directional
persistence rather than passive thermal equilibrium.

The simulator emits a ``(T, N, 3)`` trajectory in ``(z, y, x)`` micrometers --
the exact tensor layout consumed by ``_fluidization_kernels`` -- so the null can
be scored against empirical tracks with the metrics already in the repo.

Conventions:
    * Coordinates are ``(z, y, x)`` in micrometers, matching the tracking and
      fluidization code (``bfs2/plugins/_fluidization_geometry.py``).
    * Pairwise potential helpers infer their backend (numpy / cupy) from the
      input array (``get_array_module_from_array``); array-*creating* helpers
      take an explicit ``xp``.
    * Random noise is drawn host-side from ``numpy.random.default_rng(seed)`` and
      transferred to ``xp`` so a given seed is bit-reproducible on CPU and GPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins._fluidization_geometry import fit_sphere
from bfs2.utils.xp import asnumpy, get_array_module_from_array


def _xp_for(arr: Any) -> Any:
    """Return the numpy / cupy module matching the input array's backend."""
    return get_array_module_from_array(arr)


# ---------------------------------------------------------------------------
# Pairwise potentials: soft Hertzian repulsion + short-range Morse adhesion
# ---------------------------------------------------------------------------


def hertzian_energy_pair(r: Any, sigma: float, k_rep: float) -> Any:
    """Hertzian contact energy ``U = (2/5) k (sigma - r)^{5/2}`` for ``r < sigma``.

    Zero at and beyond contact (``r >= sigma``). This is the soft, finite
    steric-exclusion energy for deformable cells; unlike an LJ ``r^-12`` core it
    tolerates small overlaps and stays numerically well behaved. Backend follows
    the input array.
    """
    xp = _xp_for(r)
    overlap = xp.clip(sigma - r, 0.0, None)
    return 0.4 * k_rep * overlap**2.5


def hertzian_force_pair(r: Any, sigma: float, k_rep: float) -> Any:
    """Repulsive Hertzian force magnitude ``f = -dU/dr = k (sigma - r)^{3/2}``.

    Non-negative; zero for ``r >= sigma``. Backend follows the input array.
    """
    xp = _xp_for(r)
    overlap = xp.clip(sigma - r, 0.0, None)
    return k_rep * overlap**1.5


def _morse_raw_energy(r: Any, D_e: float, a: float, r_e: float, xp: Any) -> Any:
    """Untruncated Morse energy ``U = D_e[(1 - e^{-a(r-r_e)})^2 - 1]``."""
    x = xp.exp(-a * (r - r_e))
    return D_e * ((1.0 - x) ** 2 - 1.0)


def morse_energy_pair(r: Any, D_e: float, a: float, r_e: float, r_cut: float) -> Any:
    """Truncated-and-shifted Morse adhesion energy.

    ``U(r) - U(r_cut)`` for ``r < r_cut`` else 0, so the energy is continuous at
    the cutoff. ``D_e`` is the adhesion well depth (``U = -D_e`` at ``r = r_e``);
    ``a = 1/range`` sets the (short) interaction range. Backend follows input.
    """
    xp = _xp_for(r)
    shifted = _morse_raw_energy(r, D_e, a, r_e, xp) - _morse_raw_energy(xp.asarray(float(r_cut)), D_e, a, r_e, xp)
    return xp.where(r < r_cut, shifted, 0.0)


def morse_force_pair(r: Any, D_e: float, a: float, r_e: float, r_cut: float) -> Any:
    """Signed Morse radial force ``-dU/dr = -2 a D_e e^{-a(r-r_e)}(1 - e^{-a(r-r_e)})``.

    Negative (attractive) for ``r_e < r < r_cut``, positive (repulsive) for
    ``r < r_e``, exactly 0 at ``r = r_e`` and for ``r >= r_cut`` (truncation).
    Backend follows the input array.
    """
    xp = _xp_for(r)
    x = xp.exp(-a * (r - r_e))
    force = -2.0 * a * D_e * x * (1.0 - x)
    return xp.where(r < r_cut, force, 0.0)


# ---------------------------------------------------------------------------
# Sphere geometry (vector-form complements to _fluidization_geometry)
# ---------------------------------------------------------------------------


def outward_normals(positions: Any, centre: Any) -> Any:
    """Unit radial normals ``n_i = (p_i - centre) / ||p_i - centre||``. ``(N, 3)``."""
    xp = _xp_for(positions)
    v = positions - xp.asarray(centre, dtype=float)[None, :]
    r = xp.linalg.norm(v, axis=1, keepdims=True)
    safe = xp.where(r > 0, r, 1.0)
    return v / safe


def project_ambient_to_tangent(vectors: Any, positions: Any, centre: Any) -> Any:
    """Remove the radial component: ``v - (v . n) n``. Returns tangent ``(N, 3)``.

    Vector form (the existing ``_fluidization_geometry.project_to_tangent``
    returns lat/lon *components* instead).
    """
    n = outward_normals(positions, centre)
    radial = (vectors * n).sum(axis=1, keepdims=True)
    return vectors - radial * n


def project_points_to_sphere(positions: Any, centre: Any, radius: float) -> Any:
    """Renormalize each point to lie exactly on the sphere of ``radius``. ``(N, 3)``."""
    xp = _xp_for(positions)
    c = xp.asarray(centre, dtype=float)[None, :]
    v = positions - c
    r = xp.linalg.norm(v, axis=1, keepdims=True)
    safe = xp.where(r > 0, r, 1.0)
    return c + v / safe * radius


def parallel_transport(vectors: Any, pos_old: Any, pos_new: Any, centre: Any) -> Any:
    """Parallel-transport tangent vectors along the geodesic ``pos_old -> pos_new``.

    Uses the closed-form sphere transport ``v - (v . n_new)/(1 + n_old . n_new)
    (n_old + n_new)``, which equals rotating ``v`` by the minimal rotation taking
    ``n_old`` to ``n_new`` and is a norm-preserving isometry for tangent ``v``.
    Coincident points (``n_old . n_new ~ 1``) transport as the identity;
    antipodal / degenerate points (denominator ~ 0) fall back to re-projecting
    onto the tangent plane at ``pos_new``. Backend follows the input array.
    """
    xp = _xp_for(pos_old)
    n_old = outward_normals(pos_old, centre)
    n_new = outward_normals(pos_new, centre)
    cos = (n_old * n_new).sum(axis=1, keepdims=True)
    denom = 1.0 + cos
    safe_denom = xp.where(denom > 1e-8, denom, 1.0)
    v_dot_new = (vectors * n_new).sum(axis=1, keepdims=True)
    transported = vectors - (v_dot_new / safe_denom) * (n_old + n_new)
    fallback = project_ambient_to_tangent(vectors, pos_new, centre)
    return xp.where(denom > 1e-8, transported, fallback)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def fibonacci_sphere(n: int, radius: float, centre: Any, xp: Any) -> Any:
    """Deterministic near-uniform Fibonacci seeding. ``(N, 3)`` in ``(z, y, x)`` um.

    The ``(z, y, x)`` z-axis is used as the Fibonacci height axis. All points lie
    exactly at ``radius`` from ``centre``.
    """
    c = xp.asarray(centre, dtype=float)
    i = xp.arange(n, dtype=float)
    golden_angle = float(np.pi * (3.0 - np.sqrt(5.0)))
    z = 1.0 - 2.0 * (i + 0.5) / float(n)
    ring = xp.sqrt(xp.clip(1.0 - z * z, 0.0, None))
    theta = golden_angle * i
    y = ring * xp.sin(theta)
    x = ring * xp.cos(theta)
    unit = xp.stack([z, y, x], axis=1)
    return c[None, :] + radius * unit


def random_on_sphere(n: int, radius: float, centre: Any, rng: Any, xp: Any) -> Any:
    """Uniform random points on the 2-sphere (normalized Gaussians). ``(N, 3)``.

    ``rng`` is a ``numpy.random.Generator`` (host-side for reproducibility).
    """
    g = xp.asarray(rng.standard_normal((n, 3)))
    norm = xp.linalg.norm(g, axis=1, keepdims=True)
    safe = xp.where(norm > 0, norm, 1.0)
    unit = g / safe
    return xp.asarray(centre, dtype=float)[None, :] + radius * unit


def init_headings(positions: Any, centre: Any, rng: Any, xp: Any) -> Any:
    """Random unit heading in each particle's tangent plane. ``(N, 3)``."""
    g = xp.asarray(rng.standard_normal(tuple(int(s) for s in positions.shape)))
    tang = project_ambient_to_tangent(g, positions, centre)
    norm = xp.linalg.norm(tang, axis=1, keepdims=True)
    safe = xp.where(norm > 0, norm, 1.0)
    return tang / safe


# ---------------------------------------------------------------------------
# Forces, reorientation, integrator
# ---------------------------------------------------------------------------


def pairwise_forces(
    positions: Any,
    *,
    sigma: float,
    k_rep: float,
    morse_depth: float,
    morse_a: float,
    morse_re: float,
    r_cut: float,
) -> Any:
    """Net interaction force per particle in ambient ``(z, y, x)`` space. ``(N, 3)``.

    Sums soft Hertzian repulsion (``r < sigma``) and short-range Morse adhesion
    (``r < r_cut``) along unit separation vectors; self-pairs are masked. Uses a
    dense ``(N, N)`` distance tensor -- fine for the O(100-1000) particles on a
    single spheroid. Forces are translation-invariant so no centre is needed.
    """
    xp = _xp_for(positions)
    n = int(positions.shape[0])
    diff = positions[:, None, :] - positions[None, :, :]  # (N, N, 3) = p_i - p_j
    r = xp.linalg.norm(diff, axis=-1)  # (N, N)
    safe_r = xp.where(r > 0, r, 1.0)
    unit = diff / safe_r[..., None]
    fmag = hertzian_force_pair(r, sigma, k_rep)
    if morse_depth > 0 and morse_a > 0:
        fmag = fmag + morse_force_pair(r, morse_depth, morse_a, morse_re, r_cut)
    eye = xp.eye(n, dtype=bool)
    fmag = xp.where(eye, 0.0, fmag)
    return (fmag[..., None] * unit).sum(axis=1)


def rotate_heading_rotational_diffusion(
    heading: Any,
    positions: Any,
    centre: Any,
    Dr: float,
    dt: float,
    rng: Any,
    xp: Any,
) -> Any:
    """Rotate each heading in its tangent plane by ``sqrt(2 Dr dt) * xi`` about ``n``.

    ``xi ~ N(0, 1)`` per particle; ``Dr = 1/tau`` is the rotational diffusion
    coefficient. Since ``heading`` is tangent (``heading . n = 0``) the Rodrigues
    rotation about the local normal ``n`` reduces to
    ``h cos(d) + (n x h) sin(d)``.
    """
    n_hat = outward_normals(positions, centre)
    angle = xp.asarray(rng.standard_normal(int(heading.shape[0]))) * float(np.sqrt(2.0 * Dr * dt))
    cos = xp.cos(angle)[:, None]
    sin = xp.sin(angle)[:, None]
    rotated = heading * cos + xp.cross(n_hat, heading) * sin
    norm = xp.linalg.norm(rotated, axis=1, keepdims=True)
    safe = xp.where(norm > 0, norm, 1.0)
    return rotated / safe


def integrate_step(
    positions: Any,
    heading: Any,
    centre: Any,
    radius: float,
    *,
    v0: float,
    mu: float,
    dt: float,
    Dr: float,
    sigma: float,
    k_rep: float,
    morse_depth: float,
    morse_a: float,
    morse_re: float,
    r_cut: float,
    trans_noise_D: float,
    rng: Any,
    xp: Any,
    max_step: float = 0.0,
) -> tuple[Any, Any]:
    """One overdamped Langevin step on the sphere.

    ``F = tangent(pairwise_forces)``; ``x' = project_to_sphere(x + dt(v0*h + mu*F)
    + tangent_noise)``; ``h' = rotate(parallel_transport(h, x, x'))``.
    Returns ``(positions', heading')``.

    ``max_step`` (> 0) caps the per-particle displacement magnitude: an
    explosion guard so a too-stiff ``k_rep`` / too-large ``dt`` can never make a
    particle teleport across the sphere (the overdamped scheme is only stable
    while ``mu*k_rep*dt*sqrt(sigma) << sigma``). Correctly-scaled parameters
    never reach the cap.
    """
    force = pairwise_forces(
        positions,
        sigma=sigma,
        k_rep=k_rep,
        morse_depth=morse_depth,
        morse_a=morse_a,
        morse_re=morse_re,
        r_cut=r_cut,
    )
    force_t = project_ambient_to_tangent(force, positions, centre)
    disp = dt * (v0 * heading + mu * force_t)
    if trans_noise_D > 0:
        g = xp.asarray(rng.standard_normal(tuple(int(s) for s in positions.shape)))
        g_t = project_ambient_to_tangent(g, positions, centre)
        disp = disp + float(np.sqrt(2.0 * trans_noise_D * dt)) * g_t
    if max_step > 0:
        norm = xp.linalg.norm(disp, axis=1, keepdims=True)
        scale = xp.where(norm > max_step, max_step / xp.where(norm > 0, norm, 1.0), 1.0)
        disp = disp * scale
    new_pos = project_points_to_sphere(positions + disp, centre, radius)
    h_trans = parallel_transport(heading, positions, new_pos, centre)
    norm = xp.linalg.norm(h_trans, axis=1, keepdims=True)
    h_trans = h_trans / xp.where(norm > 0, norm, 1.0)
    h_new = rotate_heading_rotational_diffusion(h_trans, new_pos, centre, Dr, dt, rng, xp)
    return new_pos, h_new


def resolve_r_cut(r_cut: float, morse_re: float, morse_range: float, sigma: float) -> float:
    """Resolve the adhesion cutoff: explicit value if > 0, else ``r_e + 4*range``.

    Falls back to ``sigma`` when adhesion is disabled (no Morse range).
    """
    if r_cut and r_cut > 0:
        return float(r_cut)
    if morse_range and morse_range > 0:
        return float(morse_re + 4.0 * morse_range)
    return float(sigma)


def simulate_abp_sphere(
    *,
    n_particles: int,
    radius_um: float,
    centre_zyx: Any,
    v0: float,
    tau: float,
    sigma: float,
    k_rep: float,
    morse_depth: float,
    morse_range: float,
    morse_re: float,
    r_cut: float,
    mu: float,
    trans_noise_D: float,
    dt: float,
    n_steps: int,
    record_stride: int,
    seed: int,
    seeding: str = "fibonacci",
    max_step_frac: float = 0.5,
    xp: Any | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run the ABP-on-sphere simulation and return a host-numpy result dict.

    Records a frame every ``record_stride`` steps (``T = n_steps //
    record_stride``). ``max_step_frac`` caps each per-step displacement to that
    fraction of ``sigma`` as an explosion guard. Returns ``{trajectory_zyx
    (T, N, 3), radii_um (N,), centre_zyx (3,), radius_um, headings_final (N, 3),
    r_cut_um}`` -- all numpy.
    """
    xp = np if xp is None else xp
    rng = np.random.default_rng(int(seed))
    centre = xp.asarray(centre_zyx, dtype=float)
    max_step = max_step_frac * sigma if max_step_frac > 0 else 0.0

    if seeding == "random":
        positions = random_on_sphere(n_particles, radius_um, centre, rng, xp)
    else:
        positions = fibonacci_sphere(n_particles, radius_um, centre, xp)
    heading = init_headings(positions, centre, rng, xp)

    Dr = 1.0 / tau if tau > 0 else 0.0
    morse_a = 1.0 / morse_range if morse_range > 0 else 0.0
    r_cut = resolve_r_cut(r_cut, morse_re, morse_range, sigma)

    frames: list[np.ndarray] = []
    for step in range(int(n_steps)):
        positions, heading = integrate_step(
            positions,
            heading,
            centre,
            radius_um,
            v0=v0,
            mu=mu,
            dt=dt,
            Dr=Dr,
            sigma=sigma,
            k_rep=k_rep,
            morse_depth=morse_depth,
            morse_a=morse_a,
            morse_re=morse_re,
            r_cut=r_cut,
            trans_noise_D=trans_noise_D,
            rng=rng,
            xp=xp,
            max_step=max_step,
        )
        if record_stride > 0 and (step + 1) % record_stride == 0:
            frames.append(asnumpy(positions).copy())
            if progress is not None:
                progress(step + 1, int(n_steps))

    if frames:
        trajectory = np.stack(frames, axis=0)
    else:
        trajectory = np.empty((0, int(n_particles), 3), dtype=float)
    radii = np.full(int(n_particles), sigma / 2.0, dtype=float)
    return {
        "trajectory_zyx": trajectory,
        "radii_um": radii,
        "centre_zyx": np.asarray(asnumpy(centre), dtype=float),
        "radius_um": float(radius_um),
        "headings_final": np.asarray(asnumpy(heading), dtype=float),
        "r_cut_um": float(r_cut),
    }


# ---------------------------------------------------------------------------
# Fit sphere geometry from an empirical tracking JSON (optional input)
# ---------------------------------------------------------------------------


def _read_track_frames(path: Path) -> dict[int, list[list[float]]]:
    """Read ``tracking_data.json`` into ``{timepoint: [[z, y, x], ...]}`` (voxels)."""
    with open(path) as f:
        data = json.load(f)
    frames: dict[int, list[list[float]]] = {}
    for points in data.get("tracks", {}).values():
        for p in points:
            centroid = p.get("centroid")
            if centroid is None:
                continue
            try:
                t = int(p["timepoint"])
                z, y, x = float(centroid[0]), float(centroid[1]), float(centroid[2])
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            frames.setdefault(t, []).append([z, y, x])
    return frames


def fit_sphere_from_tracks(
    path: Path,
    voxel_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, float, int]:
    """Fit ``(centre_zyx_um, radius_um, median_cell_count)`` from a tracking JSON.

    Centroids (voxels, ``(z, y, x)``) are scaled to micrometers by ``voxel_zyx``
    before the least-squares :func:`fit_sphere`. The median per-frame cell count
    seeds the null model's particle number when the user does not override it.
    """
    frames = _read_track_frames(Path(path))
    all_points: list[list[float]] = []
    counts: list[int] = []
    vz, vy, vx = (float(voxel_zyx[0]), float(voxel_zyx[1]), float(voxel_zyx[2]))
    for pts in frames.values():
        counts.append(len(pts))
        for z, y, x in pts:
            all_points.append([z * vz, y * vy, x * vx])
    if len(all_points) < 4:
        raise ValueError(
            f"Tracking JSON {path} has {len(all_points)} usable centroids; "
            f"need at least 4 to fit a sphere. Provide radius/centre explicitly."
        )
    centre, radius, _ = fit_sphere(np.asarray(all_points, dtype=float))
    median_count = int(np.median(counts)) if counts else 0
    return np.asarray(asnumpy(centre), dtype=float), float(radius), median_count


__all__ = [
    "fibonacci_sphere",
    "fit_sphere_from_tracks",
    "hertzian_energy_pair",
    "hertzian_force_pair",
    "init_headings",
    "integrate_step",
    "morse_energy_pair",
    "morse_force_pair",
    "outward_normals",
    "pairwise_forces",
    "parallel_transport",
    "project_ambient_to_tangent",
    "project_points_to_sphere",
    "random_on_sphere",
    "resolve_r_cut",
    "rotate_heading_rotational_diffusion",
    "simulate_abp_sphere",
]
