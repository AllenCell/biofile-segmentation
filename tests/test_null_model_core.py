"""Unit tests for the ABP-on-sphere null-model physics (bfs2/plugins/_null_model_core)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.plugins._null_model_core import (
    fibonacci_sphere,
    fit_sphere_from_tracks,
    hertzian_energy_pair,
    hertzian_force_pair,
    init_headings,
    morse_energy_pair,
    morse_force_pair,
    outward_normals,
    parallel_transport,
    project_ambient_to_tangent,
    project_points_to_sphere,
    random_on_sphere,
    resolve_r_cut,
    simulate_abp_sphere,
)

# ---------------------------------------------------------------------------
# Hertzian repulsion
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_hertzian_energy_matches_closed_form_at_half_overlap():
    """U = (2/5) k (sigma - r)^{5/2} at r = sigma/2."""
    sigma, k = 10.0, 100.0
    r = np.array([sigma / 2.0])
    expected = 0.4 * k * (sigma / 2.0) ** 2.5
    assert hertzian_energy_pair(r, sigma, k)[0] == pytest.approx(expected)


@pytest.mark.unit
def test_hertzian_force_matches_closed_form_and_is_repulsive():
    """f = k (sigma - r)^{3/2}, non-negative."""
    sigma, k = 10.0, 100.0
    r = np.array([sigma / 2.0])
    expected = k * (sigma / 2.0) ** 1.5
    force = hertzian_force_pair(r, sigma, k)[0]
    assert force == pytest.approx(expected)
    assert force > 0


@pytest.mark.unit
def test_hertzian_zero_at_and_beyond_contact():
    """Energy and force vanish for r >= sigma."""
    sigma, k = 10.0, 100.0
    r = np.array([sigma, sigma + 2.0])
    assert np.allclose(hertzian_energy_pair(r, sigma, k), 0.0)
    assert np.allclose(hertzian_force_pair(r, sigma, k), 0.0)


# ---------------------------------------------------------------------------
# Morse adhesion
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_morse_energy_is_minus_depth_at_equilibrium():
    """With a far cutoff, U(r_e) ~ -D_e and force(r_e) ~ 0."""
    D_e, a, r_e, r_cut = 2.0, 1.0, 10.0, 50.0
    r = np.array([r_e])
    assert morse_energy_pair(r, D_e, a, r_e, r_cut)[0] == pytest.approx(-D_e, abs=1e-9)
    assert morse_force_pair(r, D_e, a, r_e, r_cut)[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.unit
def test_morse_force_is_attractive_beyond_equilibrium():
    """For r_e < r < r_cut the signed force is attractive (negative)."""
    D_e, a, r_e, r_cut = 2.0, 1.0, 10.0, 50.0
    r = np.array([11.0])
    assert morse_force_pair(r, D_e, a, r_e, r_cut)[0] < 0


@pytest.mark.unit
def test_morse_truncated_to_zero_beyond_cutoff():
    """Energy and force are exactly zero for r >= r_cut."""
    D_e, a, r_e, r_cut = 2.0, 1.0, 10.0, 14.0
    r = np.array([r_cut, r_cut + 5.0])
    assert np.allclose(morse_energy_pair(r, D_e, a, r_e, r_cut), 0.0)
    assert np.allclose(morse_force_pair(r, D_e, a, r_e, r_cut), 0.0)


@pytest.mark.unit
def test_forces_equal_negative_energy_gradient():
    """f(r) == -dU/dr for both potentials (central finite difference)."""
    h = 1e-5
    # Hertzian, inside the contact range.
    sigma, k = 10.0, 100.0
    for r0 in (3.0, 6.5, 9.0):
        r = np.array([r0])
        num = -(hertzian_energy_pair(r + h, sigma, k)[0] - hertzian_energy_pair(r - h, sigma, k)[0]) / (2 * h)
        assert hertzian_force_pair(r, sigma, k)[0] == pytest.approx(num, rel=1e-4)
    # Morse, inside (r_e context), below the cutoff.
    D_e, a, r_e, r_cut = 2.0, 1.0, 10.0, 50.0
    for r0 in (8.0, 11.0, 15.0):
        r = np.array([r0])
        num = -(morse_energy_pair(r + h, D_e, a, r_e, r_cut)[0] - morse_energy_pair(r - h, D_e, a, r_e, r_cut)[0]) / (
            2 * h
        )
        assert morse_force_pair(r, D_e, a, r_e, r_cut)[0] == pytest.approx(num, rel=1e-4)


@pytest.mark.unit
def test_resolve_r_cut_auto_and_explicit():
    assert resolve_r_cut(0.0, 10.0, 3.0, 8.0) == pytest.approx(22.0)  # r_e + 4*range
    assert resolve_r_cut(30.0, 10.0, 3.0, 8.0) == pytest.approx(30.0)  # explicit wins
    assert resolve_r_cut(0.0, 10.0, 0.0, 8.0) == pytest.approx(8.0)  # adhesion disabled -> sigma


# ---------------------------------------------------------------------------
# Sphere geometry / tangency
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_project_ambient_to_tangent_removes_radial_component():
    centre = np.zeros(3)
    positions = np.array([[3.0, 0.0, 4.0], [0.0, 5.0, 0.0]])
    vectors = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    tangent = project_ambient_to_tangent(vectors, positions, centre)
    normals = outward_normals(positions, centre)
    radial = (tangent * normals).sum(axis=1)
    assert np.allclose(radial, 0.0, atol=1e-12)


@pytest.mark.unit
def test_parallel_transport_is_identity_for_coincident_points():
    centre = np.zeros(3)
    pos = np.array([[1.0, 0.0, 0.0]])
    heading = np.array([[0.0, 1.0, 0.0]])
    out = parallel_transport(heading, pos, pos, centre)
    assert np.allclose(out, heading, atol=1e-12)


@pytest.mark.unit
def test_parallel_transport_preserves_norm():
    centre = np.zeros(3)
    theta = 0.4
    pos_old = np.array([[1.0, 0.0, 0.0]])
    pos_new = np.array([[np.cos(theta), 0.0, np.sin(theta)]])
    heading = np.array([[0.0, 0.0, 1.0]])  # tangent at pos_old
    out = parallel_transport(heading, pos_old, pos_new, centre)
    assert np.linalg.norm(out) == pytest.approx(1.0)
    # transported heading is tangent at the new point
    n_new = outward_normals(pos_new, centre)
    assert float((out * n_new).sum()) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fibonacci_sphere_points_on_radius():
    centre = np.array([5.0, -2.0, 3.0])
    pts = fibonacci_sphere(50, 10.0, centre, np)
    radii = np.linalg.norm(pts - centre[None, :], axis=1)
    assert pts.shape == (50, 3)
    assert np.allclose(radii, 10.0)


@pytest.mark.unit
def test_random_on_sphere_reproducible_and_on_radius():
    centre = np.zeros(3)
    a = random_on_sphere(30, 7.0, centre, np.random.default_rng(1), np)
    b = random_on_sphere(30, 7.0, centre, np.random.default_rng(1), np)
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 7.0)


@pytest.mark.unit
def test_init_headings_are_unit_and_tangent():
    centre = np.zeros(3)
    pos = fibonacci_sphere(20, 5.0, centre, np)
    headings = init_headings(pos, centre, np.random.default_rng(0), np)
    assert np.allclose(np.linalg.norm(headings, axis=1), 1.0)
    normals = outward_normals(pos, centre)
    assert np.allclose((headings * normals).sum(axis=1), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Integrator invariants
# ---------------------------------------------------------------------------


def _sim_kwargs(**overrides):
    base = {
        "n_particles": 40,
        "radius_um": 30.0,
        "centre_zyx": np.zeros(3),
        "v0": 1.0,
        "tau": 5.0,
        "sigma": 10.0,
        "k_rep": 50.0,
        "morse_depth": 1.0,
        "morse_range": 3.0,
        "morse_re": 10.0,
        "r_cut": 0.0,
        "mu": 1.0,
        "trans_noise_D": 0.0,
        "dt": 0.05,
        "n_steps": 40,
        "record_stride": 4,
        "seed": 0,
    }
    base.update(overrides)
    return base


@pytest.mark.unit
def test_particles_stay_on_sphere():
    out = simulate_abp_sphere(**_sim_kwargs())
    traj = out["trajectory_zyx"]
    centre = out["centre_zyx"]
    radius = out["radius_um"]
    assert traj.shape == (40 // 4, 40, 3)
    dev = np.abs(np.linalg.norm(traj - centre[None, None, :], axis=-1) - radius)
    assert dev.max() < 1e-6 * radius


@pytest.mark.unit
def test_simulation_reproducible_with_seed():
    a = simulate_abp_sphere(**_sim_kwargs(seed=7))
    b = simulate_abp_sphere(**_sim_kwargs(seed=7))
    c = simulate_abp_sphere(**_sim_kwargs(seed=8))
    assert np.array_equal(a["trajectory_zyx"], b["trajectory_zyx"])
    assert not np.array_equal(a["trajectory_zyx"], c["trajectory_zyx"])


@pytest.mark.unit
def test_no_net_drift_for_non_interacting_passive_particles():
    """v0=0, no noise, no interactions -> positions are static (no spurious drift)."""
    out = simulate_abp_sphere(
        **_sim_kwargs(
            n_particles=2,
            v0=0.0,
            morse_depth=0.0,
            k_rep=50.0,
            sigma=1.0,
            trans_noise_D=0.0,
            n_steps=20,
            record_stride=2,
        )
    )
    traj = out["trajectory_zyx"]
    # every recorded frame equals the first frame (particles never moved)
    assert np.allclose(traj - traj[0][None, :, :], 0.0, atol=1e-9)


@pytest.mark.unit
def test_max_step_cap_prevents_explosion_with_stiff_forces():
    """A pathologically stiff k_rep stays finite and on-sphere (displacement cap)."""
    out = simulate_abp_sphere(**_sim_kwargs(k_rep=1e6, dt=1.0, max_step_frac=0.5))
    traj = out["trajectory_zyx"]
    assert np.isfinite(traj).all()
    dev = np.abs(np.linalg.norm(traj - out["centre_zyx"][None, None, :], axis=-1) - out["radius_um"])
    assert dev.max() < 1e-6 * out["radius_um"]


@pytest.mark.unit
def test_stable_defaults_give_persistent_migration():
    """Well-scaled params: no overlap collapse and short-lag super-diffusion."""
    out = simulate_abp_sphere(
        **_sim_kwargs(n_particles=120, radius_um=40.0, sigma=8.0, k_rep=10.0, dt=0.1, n_steps=300)
    )
    traj = out["trajectory_zyx"]
    # particles keep ~sigma spacing (no LJ-style collapse into a clump)
    last = traj[-1]
    dmat = np.linalg.norm(last[:, None] - last[None, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    assert dmat.min() > 0.5 * 8.0
    # short-lag MSD is super-diffusive (active persistent motion), alpha > 1.2
    lags = np.arange(1, 8)
    msd = np.array([((traj[lag:] - traj[:-lag]) ** 2).sum(-1).mean() for lag in lags])
    alpha = np.polyfit(np.log(lags), np.log(msd), 1)[0]
    assert alpha > 1.2


@pytest.mark.unit
def test_simulation_returns_finite_numpy():
    out = simulate_abp_sphere(**_sim_kwargs())
    assert isinstance(out["trajectory_zyx"], np.ndarray)
    assert np.isfinite(out["trajectory_zyx"]).all()
    assert out["radii_um"].shape == (40,)
    assert np.allclose(out["radii_um"], 10.0 / 2.0)


# ---------------------------------------------------------------------------
# Sphere fit from a tracking JSON
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fit_sphere_from_tracks(tmp_path):
    """Points sampled on a known sphere recover its centre and radius."""
    centre = np.array([10.0, 20.0, 30.0])
    radius = 25.0
    pts = fibonacci_sphere(60, radius, centre, np)
    tracks = {
        str(i): [{"timepoint": 0, "track_id": i, "centroid": [float(z), float(y), float(x)]}]
        for i, (z, y, x) in enumerate(pts)
    }
    path = tmp_path / "tracking_data.json"
    path.write_text(json.dumps({"tracks": tracks}))
    fit_centre, fit_radius, median_count = fit_sphere_from_tracks(path)
    assert fit_radius == pytest.approx(radius, rel=1e-3)
    assert np.allclose(fit_centre, centre, atol=1e-2)
    assert median_count == 60


@pytest.mark.unit
def test_fit_sphere_from_tracks_too_few_points(tmp_path):
    path = tmp_path / "tracking_data.json"
    path.write_text(json.dumps({"tracks": {"0": [{"timepoint": 0, "track_id": 0, "centroid": [1.0, 2.0, 3.0]}]}}))
    with pytest.raises(ValueError, match="at least 4"):
        fit_sphere_from_tracks(path)
