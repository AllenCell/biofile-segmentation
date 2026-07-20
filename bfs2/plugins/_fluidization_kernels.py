"""
Vectorized kernels for new spheroid fluidization metrics.

Houses the helpers for:
  * F_s(q*, lag), tau_alpha extraction, Van Hove distribution, xi_4
  * D_eff, tau_cage, persistence time/length
  * g(r) pair correlation, Q_l Steinhardt bond-orientational order,
    neighbour survival, local density
  * per-cell velocity gradient L (least-squares from kNN), strain rate D,
    vorticity W, divergence, shear rate
  * shape-index distribution width, p0 classification, aspect ratio,
    nematic order S

The existing displacement/lag/MSD/etc. kernels remain in
``plugin_spheroid_fluidization.py`` so the test imports there are
unaffected. Helpers in this module accept already-built ``(T, N, 3)``
position / velocity tensors and a backend module ``xp`` (numpy or cupy).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bfs2.utils.xp import asnumpy, get_array_module_from_array

# Peak-memory budget for the (chunk, N, N, 3) pairwise-difference tensors built
# by the batched kernels below. At large N (thousands of cells) the full
# (T, N, N, 3) tensor is tens of GB and overflows GPU memory; chunking the time
# axis to this budget bounds peak usage while preserving results exactly.
_PAIRWISE_TENSOR_BUDGET_BYTES = 1_000_000_000


def _t_chunk_size(n_cells: int, budget_bytes: int = _PAIRWISE_TENSOR_BUDGET_BYTES) -> int:
    """Number of timepoints to process at once so a (chunk, N, N, 3) float64
    difference tensor stays under ``budget_bytes``. Always at least 1."""
    if n_cells < 1:
        return 1
    per_frame = n_cells * n_cells * 3 * 8  # one frame's (N, N, 3) float64 tensor
    return max(1, int(budget_bytes // max(per_frame, 1)))


# ---------------------------------------------------------------------------
# Self-intermediate scattering function and tau_alpha
# ---------------------------------------------------------------------------


def fs_curve(
    pos_xp: Any,
    mask_xp: Any,
    lags: np.ndarray,
    q_star: float,
    xp: Any,
) -> np.ndarray:
    """Rotationally averaged self-intermediate scattering function.

    F_s(q, t) = <sin(q |Delta r|) / (q |Delta r|)> over valid (t, i),
    which is the angular average of <exp(i q . Delta r)> for an isotropic
    system (= spherical Bessel j_0). For 3D Brownian motion this gives the
    canonical exp(-q^2 sigma^2 t / 2) decay. The point r = 0 is handled by
    the limit j_0(0) = 1.
    """
    T = pos_xp.shape[0]
    out = np.full(len(lags), np.nan, dtype=float)
    for i, lag in enumerate(lags):
        lag = int(lag)
        if lag < 1 or lag >= T:
            continue
        d = pos_xp[lag:] - pos_xp[:-lag]
        valid = mask_xp[lag:] & mask_xp[:-lag]
        if not bool(valid.any()):
            continue
        x = q_star * xp.linalg.norm(d, axis=-1)
        # j_0(x) = sin(x) / x, with limit 1 at x = 0.
        small = xp.abs(x) < 1e-8
        safe_x = xp.where(small, xp.asarray(1.0, dtype=x.dtype), x)
        j0 = xp.where(small, xp.asarray(1.0, dtype=x.dtype), xp.sin(safe_x) / safe_x)
        out[i] = float(asnumpy(j0[valid].mean()))
    return out


def crossing_lag(curve_lags: np.ndarray, curve_vals: np.ndarray, threshold: float) -> float:
    """Lag at which ``curve_vals`` first drops below ``threshold``.

    Linear interpolation between the bracketing samples. Returns NaN if
    the curve never crosses (or is empty). Both inputs must be CPU numpy.
    """
    if curve_lags.size < 2 or curve_vals.size < 2:
        return float("nan")
    finite = np.isfinite(curve_vals)
    if not finite.any():
        return float("nan")
    lags = curve_lags[finite].astype(float)
    vals = curve_vals[finite].astype(float)
    below = vals < threshold
    if not below.any():
        return float("nan")
    first_below = int(np.argmax(below))
    if first_below == 0:
        return float(lags[0])
    x0, x1 = lags[first_below - 1], lags[first_below]
    y0, y1 = vals[first_below - 1], vals[first_below]
    if y0 == y1:
        return float(x1)
    # Linear interp to threshold.
    return float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0))


# ---------------------------------------------------------------------------
# Van Hove distribution
# ---------------------------------------------------------------------------


def van_hove_histogram(
    pos_xp: Any,
    mask_xp: Any,
    lag: int,
    bins: np.ndarray,
) -> np.ndarray:
    """Normalised histogram of ||Delta r|| at fixed lag."""
    T = pos_xp.shape[0]
    if lag < 1 or lag >= T:
        return np.zeros(len(bins) - 1, dtype=float)
    d = pos_xp[lag:] - pos_xp[:-lag]
    valid = mask_xp[lag:] & mask_xp[:-lag]
    if not bool(valid.any()):
        return np.zeros(len(bins) - 1, dtype=float)
    # ``xp.linalg.norm`` works on cupy too; convert result to numpy for
    # histogramming (numpy.histogram is CPU-only).
    xp = get_array_module_from_array(pos_xp)
    dr = asnumpy(xp.linalg.norm(d, axis=-1))
    valid_np = asnumpy(valid)
    drv = dr[valid_np]
    if drv.size == 0:
        return np.zeros(len(bins) - 1, dtype=float)
    counts, _ = np.histogram(drv, bins=bins, density=True)
    return counts


# ---------------------------------------------------------------------------
# Four-point spatial correlator G_4(r, lag) and xi_4
# ---------------------------------------------------------------------------


def g4_curve_and_xi(
    pos_xp: Any,
    mask_xp: Any,
    lag: int,
    a: float,
    bins: np.ndarray,
    xp: Any,
) -> tuple[np.ndarray, float]:
    """Spatial four-point correlator G_4(r, lag) and fitted xi_4.

    G_4(r, lag) = <delta q_i * delta q_j> over pairs at separation r,
    where q_i = Theta(a - |Delta r_i(lag)|) and delta q_i = q_i - <q>.

    Returns ``(G4_per_bin, xi4)`` with G4 length = len(bins)-1.
    """
    T = pos_xp.shape[0]
    nb = len(bins) - 1
    if lag < 1 or lag >= T:
        return np.full(nb, np.nan, dtype=float), float("nan")
    d = pos_xp[lag:] - pos_xp[:-lag]
    valid = mask_xp[lag:] & mask_xp[:-lag]
    if not bool(valid.any()):
        return np.full(nb, np.nan, dtype=float), float("nan")
    dr2 = (d * d).sum(axis=-1)
    a2 = float(a) * float(a)
    q = (dr2 < a2).astype(d.dtype)  # (T-lag, N)

    # Use frame at t=0 for spatial pairing; standard convention is to bin
    # by ||r_i(t) - r_j(t)|| at the *same* time origin used for q.
    # We average G_4 across all valid time origins.
    bins_xp = xp.asarray(bins)
    accum_sum = np.zeros(nb, dtype=float)
    accum_cnt = np.zeros(nb, dtype=float)
    Trange = pos_xp.shape[0] - lag
    for t in range(Trange):
        v = valid[t]
        if not bool(v.any()):
            continue
        idx = xp.where(v)[0]
        n = int(idx.size)
        if n < 2:
            continue
        X = pos_xp[t][idx]
        qt = q[t][idx]
        delta = qt - qt.mean()
        # Pair products + distances.
        prod = delta[:, None] * delta[None, :]
        diff = X[:, None, :] - X[None, :, :]
        D = xp.sqrt((diff * diff).sum(axis=-1))
        iu = xp.triu_indices(n, k=1)
        dvals = D[iu]
        pvals = prod[iu]
        binned = xp.digitize(dvals, bins_xp) - 1
        inside = (binned >= 0) & (binned < nb)
        if not bool(inside.any()):
            continue
        b_in = binned[inside].astype(xp.int64)
        sums = xp.bincount(b_in, weights=pvals[inside], minlength=nb)
        cnts = xp.bincount(b_in, minlength=nb)
        accum_sum += asnumpy(sums)
        accum_cnt += asnumpy(cnts)

    G4 = np.where(accum_cnt > 0, accum_sum / np.maximum(accum_cnt, 1), np.nan)
    xi4 = _fit_exponential_decay(0.5 * (bins[:-1] + bins[1:]), G4)
    return G4, xi4


def _fit_exponential_decay(rs: np.ndarray, vals: np.ndarray) -> float:
    """Fit ``vals = A * exp(-r / xi)`` and return xi.

    Uses log-linear least-squares on the positive-tail samples. Returns
    NaN when the data is too sparse or the fit is not decreasing.
    """
    finite = np.isfinite(vals) & (vals > 0)
    if finite.sum() < 3:
        return float("nan")
    r = rs[finite]
    y = np.log(vals[finite])
    A = np.vstack([r, np.ones_like(r)]).T
    try:
        slope, _intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    except Exception:
        return float("nan")
    if slope >= 0:
        return float("nan")
    return float(-1.0 / slope)


# ---------------------------------------------------------------------------
# D_eff, tau_cage from MSD curve
# ---------------------------------------------------------------------------


def d_eff_from_msd(lags: np.ndarray, msd: np.ndarray, tau_cage: float) -> float:
    """Effective diffusion: linear fit to MSD(lag) for lag > tau_cage.

    Falls back to the upper half of the lag range when tau_cage is NaN.
    Uses MSD = 2*d*D*t with d=3 (3D motion) -> D = slope / 6.
    """
    finite = np.isfinite(lags) & np.isfinite(msd) & (msd > 0)
    if finite.sum() < 3:
        return float("nan")
    lf = lags[finite].astype(float)
    mf = msd[finite].astype(float)
    if np.isfinite(tau_cage):
        keep = lf > tau_cage
        if keep.sum() < 3:
            keep = lf >= np.median(lf)
    else:
        keep = lf >= np.median(lf)
    if keep.sum() < 2:
        return float("nan")
    A = np.vstack([lf[keep], np.ones(int(keep.sum()))]).T
    slope, _intercept = np.linalg.lstsq(A, mf[keep], rcond=None)[0]
    if slope <= 0:
        return float("nan")
    return float(slope / (2.0 * 3.0))


def tau_cage_from_msd(lags: np.ndarray, msd: np.ndarray) -> float:
    """First lag at which the local log-log MSD slope drops below 1.5."""
    finite = np.isfinite(lags) & np.isfinite(msd) & (msd > 0)
    if finite.sum() < 3:
        return float("nan")
    lf = np.log(lags[finite].astype(float))
    mf = np.log(msd[finite].astype(float))
    # Local slope via central differences on log-log axes.
    slopes = np.gradient(mf, lf)
    below = slopes < 1.5
    if not below.any():
        return float("nan")
    first = int(np.argmax(below))
    return float(lags[finite][first])


# ---------------------------------------------------------------------------
# Persistence time / length from velocity autocorrelation
# ---------------------------------------------------------------------------


def persistence_from_vac(
    vac_lags: np.ndarray,
    vac: np.ndarray,
    mean_speed: float,
) -> tuple[float, float]:
    """tau_p = integral of C_v(tau) up to first zero crossing; L_p = <v> * tau_p."""
    if vac_lags.size < 2:
        return float("nan"), float("nan")
    finite = np.isfinite(vac)
    if not finite.any():
        return float("nan"), float("nan")
    # Find first zero crossing (or use the full range).
    zero_idx = np.where(vac < 0)[0]
    cutoff = int(zero_idx[0]) if zero_idx.size > 0 else int(vac.size)
    if cutoff < 2:
        return float("nan"), float("nan")
    tau_p = float(np.trapezoid(vac[:cutoff], vac_lags[:cutoff]))
    L_p = float(mean_speed * tau_p) if np.isfinite(mean_speed) else float("nan")
    return tau_p, L_p


# ---------------------------------------------------------------------------
# Pair correlation g(r)
# ---------------------------------------------------------------------------


def pair_correlation_per_time(
    pos_xp: Any,
    mask_xp: Any,
    bins: np.ndarray,
    xp: Any,
) -> np.ndarray:
    """Radial distribution function g(r) averaged over timepoints.

    Builds the pairwise-distance tensor in time-axis chunks (bounded by
    :data:`_PAIRWISE_TENSOR_BUDGET_BYTES`) and accumulates per-frame histograms
    via ``xp.bincount`` on encoded ``(frame, bin)`` keys. Volume normalisation
    uses each frame's bounding box. Returns shape ``(nb,)`` numpy array.
    """
    T, N, _ = pos_xp.shape
    nb = len(bins) - 1
    if T == 0 or N < 2 or nb < 1:
        return np.full(nb, np.nan, dtype=float)
    bins_xp = xp.asarray(bins)
    bin_widths = np.diff(bins)
    bin_centres = 0.5 * (bins[:-1] + bins[1:])
    upper = xp.triu(xp.ones((N, N), dtype=bool), k=1)[None, ...]  # (1, N, N)

    # Per-frame (frame, bin) counts, accumulated over time-axis chunks so the
    # (chunk, N, N, 3) difference tensor never exceeds the memory budget.
    cnts = np.zeros((T, nb), dtype=float)
    chunk = _t_chunk_size(N)
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        tc = t1 - t0
        pc = pos_xp[t0:t1]
        mc = mask_xp[t0:t1]
        diff = pc[:, :, None, :] - pc[:, None, :, :]
        D = xp.sqrt((diff * diff).sum(axis=-1))  # (tc, N, N)
        pair_mask = mc[:, :, None] & mc[:, None, :] & upper
        binned = xp.digitize(D, bins_xp) - 1
        in_range = (binned >= 0) & (binned < nb) & pair_mask
        t_idx = xp.arange(tc)[:, None, None]
        encoded = xp.where(in_range, t_idx * nb + binned, tc * nb)  # sentinel slot
        counts_flat = xp.bincount(encoded.reshape(-1).astype(xp.int64), minlength=tc * nb + 1)
        cnts[t0:t1] = asnumpy(counts_flat[: tc * nb]).reshape(tc, nb).astype(float)
        del diff, D, pair_mask, binned, in_range, encoded, counts_flat

    if cnts.sum() == 0:
        return np.full(nb, np.nan, dtype=float)

    # Per-frame counts of present cells and bounding-box volumes.
    n_per_t = asnumpy(mask_xp.sum(axis=-1)).astype(float)
    # SP13: compute the per-frame bbox extent on the active backend and copy only
    # the small (T, 3) result to host, instead of pulling the whole (T, N, 3)
    # position tensor (+ (T, N) mask) back to the host. Cast to float64 first so
    # the nan-aware min/max + subtraction are bit-identical to the old host path.
    # Cells where mask is False become NaN so they don't bias min/max.
    pos64 = pos_xp.astype(xp.float64)
    pos_with_nan = xp.where(mask_xp[..., None], pos64, xp.asarray(np.nan, dtype=xp.float64))
    with np.errstate(invalid="ignore"):
        extent_dev = xp.nanmax(pos_with_nan, axis=1) - xp.nanmin(pos_with_nan, axis=1)
    extent = asnumpy(extent_dev).astype(float)
    extent = np.where(np.isfinite(extent), extent, 1.0)
    extent = np.maximum(extent, 1.0)
    volumes = np.maximum(np.prod(extent, axis=-1), 1.0)  # (T,)

    # Ideal-gas reference density per (T, nb).
    ideal_shape = (n_per_t * n_per_t / volumes)[:, None] * (4.0 * np.pi * bin_centres**2 * bin_widths)[None, :] / 2.0
    valid_frame = n_per_t >= 2
    ideal_safe = np.where(ideal_shape > 0, ideal_shape, np.nan)
    g_per_frame = cnts / ideal_safe  # (T, nb)
    g_per_frame = np.where(valid_frame[:, None], g_per_frame, np.nan)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(g_per_frame, axis=0)
    return out.astype(float)


# ---------------------------------------------------------------------------
# Steinhardt Q_l bond-orientational order
# ---------------------------------------------------------------------------


def steinhardt_ql_per_cell(
    pos_xp: Any,
    mask_xp: Any,
    nbr_idx: Any,
    nbr_valid: Any,
    ell: int,
    xp: Any,
) -> np.ndarray:
    """Per-cell Steinhardt Q_l averaged over time.

    Fully batched on the active backend:

      * Spherical coordinates (theta, phi) for every (T, N, K) bond direction
        are computed via ``xp`` trig functions.
      * The 2*ell + 1 spherical harmonic moments q_lm are evaluated with
        a vectorized expression based on associated Legendre polynomials --
        ``cupyx.scipy.special.lpmv`` when available, otherwise the same
        ``scipy.special.lpmv`` (CPU) called once on the full flat array.
      * Per-cell q_lm averages, |q|² sum, and the time mean all reduce on
        ``xp``; only the final ``(N,)`` output transits to host.

    Returns shape ``(N,)`` numpy array; cells whose neighbour counts are
    too low at every timepoint are NaN.
    """
    T, N, K = pos_xp.shape[0], pos_xp.shape[1], nbr_idx.shape[2]
    if T == 0 or N == 0 or K == 0:
        return np.full(N, np.nan, dtype=float)

    # Combined per-bond validity: kNN slot valid AND neighbour cell present
    # AND centre cell present.
    n_idx_safe = xp.where(nbr_valid, nbr_idx, 0)  # (T, N, K)
    t_arr = xp.arange(T)[:, None, None]
    nbr_present = mask_xp[t_arr, n_idx_safe]
    centre_present = mask_xp[..., None]
    valid = nbr_valid & nbr_present & centre_present  # (T, N, K)

    # Bond vectors and spherical coords. Axes: (z, y, x) -> theta from +z,
    # phi in xy.
    nbr_pos = pos_xp[t_arr, n_idx_safe, :]  # (T, N, K, 3)
    centre_pos = pos_xp[..., None, :]
    v = nbr_pos - centre_pos
    r = xp.sqrt((v * v).sum(axis=-1))
    safe_r = xp.where(r > 0, r, 1.0)
    theta = xp.arccos(xp.clip(v[..., 0] / safe_r, -1.0, 1.0))  # (T, N, K)
    phi = xp.arctan2(v[..., 1], v[..., 2])  # (T, N, K)
    cos_theta = xp.cos(theta)

    # Real spherical harmonic moments via associated Legendre polynomials:
    # Y_l^m(theta, phi) = N_lm * P_l^m(cos theta) * exp(i m phi).
    ms = xp.arange(-ell, ell + 1)  # (2l+1,)
    # The Legendre / harmonic moments are evaluated on the host: the inputs are
    # moved to host (``asnumpy``) below and the factors are built with numpy, so
    # we use scipy's CPU ``lpmv``. (cupyx's ``lpmv`` is a CUDA ufunc that rejects
    # the host numpy arrays we pass here -- mixing the two raised
    # ``TypeError: Unsupported type <class 'numpy.ndarray'>`` on GPU runs.)
    from scipy import special as _sp

    lpmv = _sp.lpmv

    # Normalisation N_lm = sqrt((2l+1)/(4 pi) * (l-|m|)! / (l+|m|)!), with
    # Condon-Shortley phase (-1)^m for m>0. These per-m factors are constant
    # across all bonds, so build them once (SP12) rather than per element.
    import math as _math

    ms_host = asnumpy(ms)
    abs_m = np.abs(ms_host)
    fact = np.array([_math.factorial(ell - int(am)) / _math.factorial(ell + int(am)) for am in abs_m])
    norm = np.sqrt((2 * ell + 1) / (4.0 * np.pi) * fact)
    cs = np.where(ms_host > 0, (-1.0) ** ms_host, 1.0)
    coef = (norm * cs).astype(complex)[:, None]  # (2l+1, 1)
    m_list = ms_host.tolist()

    # SP12/SP25: scipy's CPU ``lpmv`` requires host arrays (cupyx's ufunc rejects
    # numpy input), so the harmonics are built on the host either way. Process T
    # in chunks and write each chunk straight into the device ``Y`` buffer so the
    # host-side ``(2l+1, T*N*K)`` complex allocation never materialises in full --
    # only ``(2l+1, chunk*N*K)`` at a time. The per-element values are unchanged.
    Y = xp.empty((2 * ell + 1, T, N, K), dtype=complex)  # (2l+1, T, N, K)
    chunk = _t_chunk_size(N)
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        tc = t1 - t0
        flat_cos = asnumpy(cos_theta[t0:t1]).reshape(-1)
        flat_phi = asnumpy(phi[t0:t1]).reshape(-1)
        Plm_host = np.stack([np.asarray(lpmv(int(abs(m)), ell, flat_cos)) for m in m_list], axis=0)
        exp_host = np.exp(1j * ms_host[:, None] * flat_phi[None, :])  # (2l+1, tc*N*K)
        Y_chunk = (coef * Plm_host * exp_host).reshape(2 * ell + 1, tc, N, K)
        Y[:, t0:t1] = xp.asarray(Y_chunk)

    # Per-cell q_lm = (1/k_eff) sum_neighbours Y_lm; mask absent bonds.
    valid_f = valid.astype(Y.dtype)
    k_eff = valid_f.sum(axis=-1)  # (T, N)
    safe_k = xp.where(k_eff.real > 0, k_eff, 1.0 + 0j)
    qlm = (Y * valid_f[None, ...]).sum(axis=-1) / safe_k[None, ...]  # (2l+1, T, N)
    Q = xp.sqrt((4.0 * np.pi / (2 * ell + 1)) * (xp.abs(qlm) ** 2).sum(axis=0))  # (T, N)

    has_bond = xp.real(k_eff) > 0
    Q_masked = xp.where(has_bond, Q, 0.0)
    cnt = has_bond.astype(Q.dtype).sum(axis=0)  # (N,)
    accum = Q_masked.sum(axis=0)
    safe_cnt = xp.where(cnt > 0, cnt, 1.0)
    out = xp.where(cnt > 0, accum / safe_cnt, xp.nan)
    return asnumpy(out).astype(float)


# ---------------------------------------------------------------------------
# Neighbour survival probability
# ---------------------------------------------------------------------------


def neighbour_survival_curve(
    nbr_idx: Any,
    nbr_valid: Any,
    mask_xp: Any,
    lags: np.ndarray,
    xp: Any,
) -> np.ndarray:
    """Per-lag fraction of edges from time t that persist to t+lag.

    Averaged over all valid time origins. Edges encoded as
    ``min(i, j) * (N+1) + max(i, j)`` for set arithmetic via xp.unique.
    """
    T, N, _ = nbr_idx.shape
    rows = xp.arange(N)[:, None]

    def _edges(t: int) -> Any:
        """Return a deduplicated 1D array of packed-edge keys at timepoint ``t``."""
        valid = nbr_valid[t]
        if not bool(valid.any()):
            return xp.zeros(0, dtype=xp.int64)
        row_idx = xp.broadcast_to(rows, nbr_idx[t].shape)
        a_idx = xp.minimum(row_idx, nbr_idx[t])
        b_idx = xp.maximum(row_idx, nbr_idx[t])
        enc = a_idx.astype(xp.int64) * xp.int64(N + 1) + b_idx.astype(xp.int64)
        return xp.unique(enc[valid])

    edges_per_t = [_edges(t) for t in range(T)]

    out = np.full(len(lags), np.nan, dtype=float)
    for li, lag in enumerate(lags):
        lag = int(lag)
        if lag < 1 or lag >= T:
            continue
        ratios: list[float] = []
        for t in range(T - lag):
            e0 = edges_per_t[t]
            e1 = edges_per_t[t + lag]
            if int(e0.size) == 0:
                continue
            cat = xp.concatenate([e0, e1])
            _u, c = xp.unique(cat, return_counts=True)
            shared = int(asnumpy((c == 2).sum()))
            ratios.append(shared / float(int(e0.size)))
        if ratios:
            out[li] = float(np.mean(ratios))
    return out


# ---------------------------------------------------------------------------
# Local density per cell
# ---------------------------------------------------------------------------


def local_density_per_time(
    pos_xp: Any,
    mask_xp: Any,
    k: int,
    xp: Any,
) -> np.ndarray:
    """Per-cell local density ``rho = k / (4*pi/3 * r_k^3)`` averaged over time.

    Builds the pair-distance tensor in time-axis chunks (bounded by
    :data:`_PAIRWISE_TENSOR_BUDGET_BYTES`), masks out absent cells with +inf,
    then takes the (k+1)-th smallest distance (1st is the self-distance 0) and
    accumulates the per-cell mean over time. Returns shape ``(N,)`` numpy array
    with NaN for cells that never have ``k`` valid neighbours.
    """
    T, N, _ = pos_xp.shape
    if T == 0 or N <= k:
        return np.full(N, np.nan, dtype=float)
    rho_sum_np = np.zeros(N, dtype=float)
    cnt_np = np.zeros(N, dtype=float)
    chunk = _t_chunk_size(N)
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        pc = pos_xp[t0:t1]
        mc = mask_xp[t0:t1]
        diff = pc[:, :, None, :] - pc[:, None, :, :]
        D = xp.sqrt((diff * diff).sum(axis=-1))  # (tc, N, N)
        # Cells absent at this frame can't be valid neighbours: send their
        # column distances to +inf so they're never picked.
        inf_mask = (~mc)[:, None, :]  # (tc, 1, N)
        D = xp.where(inf_mask, xp.asarray(np.inf, dtype=D.dtype), D)
        # Self-distance is 0 (smallest); pick element k after sort to skip it.
        D_sorted = xp.sort(D, axis=-1)
        r_k = D_sorted[:, :, k]  # (tc, N)
        valid = mc & xp.isfinite(r_k) & (r_k > 0)
        rho = xp.where(valid, k / ((4.0 / 3.0) * np.pi * r_k**3), 0.0)
        rho_sum_np += asnumpy(rho.sum(axis=0)).astype(float)
        cnt_np += asnumpy(valid.astype(rho.dtype).sum(axis=0)).astype(float)
        del diff, D, inf_mask, D_sorted, r_k, valid, rho
    out = np.full(N, np.nan, dtype=float)
    nz = cnt_np > 0
    out[nz] = rho_sum_np[nz] / cnt_np[nz]
    return out


# ---------------------------------------------------------------------------
# Per-cell velocity gradient L (least-squares from kNN); decompose into
# strain rate D, vorticity W, divergence, shear rate, vorticity_z.
# ---------------------------------------------------------------------------


def velocity_gradient_per_cell(
    pos_xp: Any,
    vel_xp: Any,
    mask_xp: Any,
    nbr_idx: Any,
    nbr_valid: Any,
    xp: Any,
) -> dict[str, np.ndarray]:
    """Batched fit of local velocity model v(r_j) ~ v_i + L (r_j - r_i).

    Solves the per-cell normal equations
    ``L^T = (dr^T dr)^-1 (dr^T dv)``
    simultaneously for every (t, i) on the active backend (numpy or cupy)
    via ``xp.einsum`` + ``xp.linalg.solve``. Cells with fewer than 4 valid
    neighbours produce NaN. Returns ``(T, N)`` numpy arrays:

      - divergence_per_cell : tr(D)
      - shear_rate_per_cell : ||D - tr(D)/3 * I||_F
      - vorticity_magnitude_per_cell : ||W||_F
      - vorticity_z_per_cell : L_xy - L_yx (z-component of curl)
    """
    T, N, _ = pos_xp.shape
    K = nbr_idx.shape[2]
    if T == 0 or N == 0 or K == 0:
        empty = np.full((T, N), np.nan, dtype=float)
        return {
            "divergence_per_cell": empty.copy(),
            "shear_rate_per_cell": empty.copy(),
            "vorticity_magnitude_per_cell": empty.copy(),
            "vorticity_z_per_cell": empty.copy(),
        }

    # Replace NaN-from-absent slots in pos / vel with 0 before any
    # arithmetic; the kNN ``valid`` mask drops them anyway, but NaN * 0
    # propagates so we sanitise upfront.
    pos_safe = xp.where(mask_xp[..., None], pos_xp, 0.0)
    vel_safe = xp.where(mask_xp[..., None], vel_xp, 0.0)

    # Combined validity mask: kNN slot is valid AND the neighbour cell is
    # itself present at this timepoint AND the centre cell is present.
    n_idx_safe = xp.where(nbr_valid, nbr_idx, 0)  # (T, N, K) clamp
    t_arr = xp.arange(T)[:, None, None]  # (T, 1, 1)
    nbr_present = mask_xp[t_arr, n_idx_safe]  # (T, N, K)
    centre_present = mask_xp[..., None]  # (T, N, 1)
    valid = nbr_valid & nbr_present & centre_present  # (T, N, K)

    counts = valid.sum(axis=-1)  # (T, N)
    has_fit = counts >= 4  # at least k=4

    weight = valid.astype(pos_xp.dtype)[..., None]  # (T, N, K, 1)
    nbr_pos = pos_safe[t_arr, n_idx_safe, :]  # (T, N, K, 3)
    nbr_vel = vel_safe[t_arr, n_idx_safe, :]  # (T, N, K, 3)
    centre_pos = pos_safe[..., None, :]  # (T, N, 1, 3)
    centre_vel = vel_safe[..., None, :]  # (T, N, 1, 3)
    dr = (nbr_pos - centre_pos) * weight  # (T, N, K, 3)
    dv = (nbr_vel - centre_vel) * weight  # (T, N, K, 3)

    # Normal equations per (t, i): A = dr^T dr (3x3); b = dr^T dv (3x3).
    A = xp.einsum("tnki,tnkj->tnij", dr, dr)  # (T, N, 3, 3)
    b = xp.einsum("tnki,tnkj->tnij", dr, dv)  # (T, N, 3, 3)

    # Add tiny ridge on every (t, i) so xp.linalg.solve doesn't choke on
    # singular cells; we'll overwrite their outputs to NaN below.
    eye3 = xp.eye(3, dtype=A.dtype)
    A_safe = A + eye3[None, None, ...] * 1e-12
    L_T = xp.linalg.solve(A_safe, b)  # (T, N, 3, 3)
    L = xp.swapaxes(L_T, -1, -2)  # L = (L^T)^T

    sym = 0.5 * (L + xp.swapaxes(L, -1, -2))  # D
    asym = 0.5 * (L - xp.swapaxes(L, -1, -2))  # W
    tr = sym[..., 0, 0] + sym[..., 1, 1] + sym[..., 2, 2]
    D_dev = sym - (tr / 3.0)[..., None, None] * eye3[None, None, ...]
    shear_per_cell = xp.sqrt((D_dev * D_dev).sum(axis=(-1, -2)))
    vort_mag_per_cell = xp.sqrt((asym * asym).sum(axis=(-1, -2)))
    vort_z_per_cell = L[..., 1, 2] - L[..., 2, 1]

    # Mask out cells without enough neighbours.
    has_fit_np = asnumpy(has_fit).astype(bool)
    div_np = asnumpy(tr).astype(float)
    shear_np = asnumpy(shear_per_cell).astype(float)
    vort_mag_np = asnumpy(vort_mag_per_cell).astype(float)
    vort_z_np = asnumpy(vort_z_per_cell).astype(float)
    div_np = np.where(has_fit_np, div_np, np.nan)
    shear_np = np.where(has_fit_np, shear_np, np.nan)
    vort_mag_np = np.where(has_fit_np, vort_mag_np, np.nan)
    vort_z_np = np.where(has_fit_np, vort_z_np, np.nan)
    return {
        "divergence_per_cell": div_np,
        "shear_rate_per_cell": shear_np,
        "vorticity_magnitude_per_cell": vort_mag_np,
        "vorticity_z_per_cell": vort_z_np,
    }


# ---------------------------------------------------------------------------
# Vertex / shape physics: aspect ratio + nematic Q-tensor
# ---------------------------------------------------------------------------


def cell_axes_from_label(
    lbl: np.ndarray,
    label_id: int,
    voxel_size: tuple[float, float, float],
    bbox: tuple[slice, ...] | None = None,
) -> tuple[np.ndarray, float]:
    """Return (long_axis_unit_vector, aspect_ratio) for one labeled cell.

    Computed from a PCA on the cell's voxel cloud, scaled by voxel size to
    micrometers. Returns (None-shaped vector, NaN) when the cell has fewer
    than 3 voxels.

    SP7: pass ``bbox`` (the label's ``scipy.ndimage.find_objects`` slice) to scan
    only the label's bounding box instead of the full volume. The local
    coordinates are shifted back by the bbox origin, so the resulting voxel cloud
    -- and therefore the PCA axes / aspect ratio -- is bit-identical to scanning
    the whole array.
    """
    if bbox is not None:
        local = np.argwhere(lbl[bbox] == label_id)
        if local.shape[0] < 3:
            return np.zeros(3, dtype=float), float("nan")
        coords = local + np.array([s.start for s in bbox], dtype=local.dtype)
    else:
        coords = np.argwhere(lbl == label_id)
        if coords.shape[0] < 3:
            return np.zeros(3, dtype=float), float("nan")
    # Scale to physical units; coords are in (z, y, x).
    scaled = coords * np.array(voxel_size)
    cov = np.cov(scaled, rowvar=False)
    try:
        evals, evecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return np.zeros(3, dtype=float), float("nan")
    evals = np.clip(evals, 0.0, None)
    if evals.max() <= 0:
        return np.zeros(3, dtype=float), float("nan")
    long_idx = int(np.argmax(evals))
    short_idx = int(np.argmin(evals))
    aspect = float(np.sqrt(evals[long_idx] / max(evals[short_idx], 1e-12)))
    u = evecs[:, long_idx]
    n = float(np.linalg.norm(u))
    if n > 0:
        u = u / n
    return u, aspect


def nematic_order_from_axes(axes: np.ndarray) -> float:
    """Leading eigenvalue of Q = <u_i u_j - delta_ij/3>.

    ``axes`` shape (N, 3). Returns S in [0, 1] with NaN for empty input.
    """
    if axes.size == 0:
        return float("nan")
    # Drop zero-vectors (cells with PCA failure).
    norms = np.linalg.norm(axes, axis=1)
    keep = norms > 0
    if keep.sum() == 0:
        return float("nan")
    u = axes[keep] / norms[keep, None]
    Q = np.einsum("ni,nj->ij", u, u) / u.shape[0] - np.eye(3) / 3.0
    evals = np.linalg.eigvalsh(Q)
    # Convention: S is the largest eigenvalue (uniaxial nematic order
    # parameter); equals 0 for isotropic, 2/3 for perfectly aligned 3D.
    return float(np.max(evals))


# ---------------------------------------------------------------------------
# Shape index distribution width and p0 classification
# ---------------------------------------------------------------------------


# 3D vertex-model critical shape index (Merkel & Manning 2018).
P0_3D_THRESHOLD: float = 5.413


def shape_index_summary(shape_metrics_df: Any) -> dict[str, Any]:
    """Summarise the shape index distribution.

    Expects a pandas DataFrame with at least 'shape_index' and 'timepoint'
    columns. Returns mean, std, IQR, fraction above p0, and a fluid/solid
    classification based on the per-timepoint mean of the per-cell shape
    index.
    """
    import pandas as pd

    if shape_metrics_df is None or len(shape_metrics_df) == 0:
        return {
            "p0_threshold": P0_3D_THRESHOLD,
            "mean_shape_index": None,
            "shape_index_std": None,
            "shape_index_iqr": None,
            "fraction_above_p0": None,
            "jamming_classification": None,
        }
    df = shape_metrics_df
    if "shape_index" not in df.columns:
        return {
            "p0_threshold": P0_3D_THRESHOLD,
            "mean_shape_index": None,
            "shape_index_std": None,
            "shape_index_iqr": None,
            "fraction_above_p0": None,
            "jamming_classification": None,
        }
    si = pd.to_numeric(df["shape_index"], errors="coerce").dropna()
    if si.empty:
        return {
            "p0_threshold": P0_3D_THRESHOLD,
            "mean_shape_index": None,
            "shape_index_std": None,
            "shape_index_iqr": None,
            "fraction_above_p0": None,
            "jamming_classification": None,
        }
    mean = float(si.mean())
    std = float(si.std(ddof=0))
    q1, q3 = float(si.quantile(0.25)), float(si.quantile(0.75))
    iqr = q3 - q1
    frac_above = float((si >= P0_3D_THRESHOLD).mean())
    classification = "fluid" if mean >= P0_3D_THRESHOLD else "solid"
    return {
        "p0_threshold": P0_3D_THRESHOLD,
        "mean_shape_index": mean,
        "shape_index_std": std,
        "shape_index_iqr": iqr,
        "fraction_above_p0": frac_above,
        "jamming_classification": classification,
    }


__all__ = [
    "P0_3D_THRESHOLD",
    "cell_axes_from_label",
    "crossing_lag",
    "d_eff_from_msd",
    "fs_curve",
    "g4_curve_and_xi",
    "local_density_per_time",
    "neighbour_survival_curve",
    "nematic_order_from_axes",
    "pair_correlation_per_time",
    "persistence_from_vac",
    "persistence_ratio_per_cell",
    "shape_index_summary",
    "steinhardt_ql_per_cell",
    "tau_cage_from_msd",
    "van_hove_histogram",
    "velocity_gradient_per_cell",
    # Collab additions (v3.1):
    "apparent_drift_fraction_per_time",
    "binned_pair_curve",
    "c_long_geodesic",
    "cumulative_matched_translation",
    "geodesic_correlation",
    "spheroid_eccentricity_per_time",
    "spherical_flow_field",
    "velocity_orientation_correlation",
    "velocity_pdf",
]


# =============================================================================
# Collab additions (v3.1)
# =============================================================================


def velocity_pdf(
    df_vel: Any,
    bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of cell speeds (column ``v``) over all (cell, time) rows.

    Returns ``(bin_centres, density)``. Density-normalised (integral = 1).
    """
    speeds = df_vel["v"].to_numpy(dtype=float) if "v" in df_vel.columns else np.array([])
    speeds = speeds[np.isfinite(speeds) & (speeds >= 0)]
    if speeds.size == 0:
        return 0.5 * (bins[:-1] + bins[1:]), np.zeros(len(bins) - 1, dtype=float)
    counts, _ = np.histogram(speeds, bins=bins, density=True)
    return 0.5 * (bins[:-1] + bins[1:]), counts


def persistence_ratio_per_cell(
    pos_xp: Any,
    mask_xp: Any,
) -> np.ndarray:
    """Per-cell persistence ratio = path_length / |R_end - R_start|.

    Path length = sum over consecutive present-pair displacements;
    end-to-end displacement = ||last_pos - first_pos|| using the cell's
    earliest and latest *present* frames.

    Range:
      * 1.0 = perfectly straight motion (purely ballistic).
      * Large = highly tortuous (random-walk-like; >> 1).
      * NaN  = cell present in fewer than 2 frames.
    """
    pos = asnumpy(pos_xp)
    mask = asnumpy(mask_xp).astype(bool)
    T, N, _ = pos.shape
    out = np.full(N, np.nan, dtype=float)
    for i in range(N):
        present = np.flatnonzero(mask[:, i])
        if present.size < 2:
            continue
        Xi = pos[present, i, :]
        steps = np.linalg.norm(np.diff(Xi, axis=0), axis=1)
        path_length = float(steps.sum())
        end_to_end = float(np.linalg.norm(Xi[-1] - Xi[0]))
        if end_to_end <= 0:
            # Cell returned to its starting point: persistence ratio is
            # ill-defined (formally infinite). Encode as NaN.
            continue
        out[i] = path_length / end_to_end
    return out


def cumulative_matched_translation(
    pos_xp: Any,
    mask_xp: Any,
) -> np.ndarray:
    """Per-frame running sum of mean displacement of cells matched between t and t+1.

    Fully vectorized: builds the per-frame mean displacement on the active
    backend then takes a cumulative sum on the host. Returns shape
    ``(T, 3)`` numpy with row t holding ``(cum_dz, cum_dy, cum_dx)``.
    """
    xp = get_array_module_from_array(pos_xp)
    T = pos_xp.shape[0]
    if T < 2:
        return np.zeros((T, 3), dtype=float)
    common = mask_xp[1:] & mask_xp[:-1]  # (T-1, N)
    weight = common.astype(pos_xp.dtype)[..., None]  # (T-1, N, 1)
    diff = (pos_xp[1:] - pos_xp[:-1]) * weight  # (T-1, N, 3)
    counts = common.sum(axis=1).astype(pos_xp.dtype)  # (T-1,)
    safe_counts = xp.where(counts > 0, counts, 1.0)
    mean_disp = diff.sum(axis=1) / safe_counts[:, None]  # (T-1, 3)
    mean_disp = xp.where((counts > 0)[:, None], mean_disp, 0.0)
    mean_disp_np = asnumpy(mean_disp)
    cum = np.zeros((T, 3), dtype=float)
    cum[1:] = np.cumsum(mean_disp_np, axis=0)
    return cum


def apparent_drift_fraction_per_time(vel_xp: Any, mask_xp: Any, xp: Any) -> np.ndarray:
    """Per-frame ``||sum v|| / sum ||v||`` -- vectorized over T.

    1.0 = perfectly coherent translation; 0.0 = no net flow. Single
    expression on the active backend; no Python loop over frames.
    """
    T = vel_xp.shape[0]
    if T == 0:
        return np.full(0, np.nan, dtype=float)
    speeds = xp.linalg.norm(vel_xp, axis=-1)  # (T, N)
    weight = mask_xp.astype(vel_xp.dtype)[..., None]  # (T, N, 1)
    masked_v = vel_xp * weight  # (T, N, 3)
    masked_speed = speeds * mask_xp.astype(speeds.dtype)  # (T, N)
    sum_v = masked_v.sum(axis=1)  # (T, 3)
    num = xp.linalg.norm(sum_v, axis=-1)  # (T,)
    denom = masked_speed.sum(axis=-1)  # (T,)
    safe_denom = xp.where(denom > 0, denom, xp.nan)
    return asnumpy(num / safe_denom).astype(float)


def spheroid_eccentricity_per_time(pos_xp: Any, mask_xp: Any) -> np.ndarray:
    """Per-frame eccentricity of the cell cloud from batched PCA covariance.

    Vectorized over the time axis: builds the per-frame mean and centred
    covariance via ``xp.einsum`` then runs a single batched
    ``xp.linalg.eigvalsh`` over the (T, 3, 3) covariance stack. Frames
    with fewer than 4 present cells are written as NaN. Returns shape
    ``(T, 4)`` numpy array with columns ``(lambda1, lambda2, lambda3,
    eccentricity)`` (eigenvalues descending; sphere -> 0, needle -> 1).
    """
    xp = get_array_module_from_array(pos_xp)
    T, N, _ = pos_xp.shape
    if T == 0 or N == 0:
        return np.full((T, 4), np.nan, dtype=float)
    # Position tensor has NaN where the cell isn't present at this frame;
    # zero those out before any arithmetic (NaN * 0 = NaN).
    pos_safe = xp.where(mask_xp[..., None], pos_xp, 0.0)
    weight = mask_xp.astype(pos_xp.dtype)[..., None]  # (T, N, 1)
    counts = mask_xp.sum(axis=-1).astype(pos_xp.dtype)  # (T,)
    safe_counts = xp.where(counts > 0, counts, 1.0)
    mean = (pos_safe * weight).sum(axis=1) / safe_counts[:, None]  # (T, 3)
    centred = (pos_safe - mean[:, None, :]) * weight  # (T, N, 3)
    # Sample covariance with denominator (n - 1) per frame (matches np.cov).
    denom = xp.where(counts > 1, counts - 1, 1.0)
    cov = xp.einsum("tni,tnj->tij", centred, centred) / denom[:, None, None]
    evals = xp.linalg.eigvalsh(cov)  # (T, 3) ascending
    evals = xp.clip(evals, 0.0, None)
    evals_desc = evals[:, ::-1]  # descending
    lam_max = evals_desc[:, 0]
    lam_min = evals_desc[:, 2]
    safe_max = xp.where(lam_max > 0, lam_max, xp.nan)
    eccentricity = xp.sqrt(xp.maximum(1.0 - lam_min / safe_max, 0.0))
    valid = counts >= 4
    out = xp.stack(
        [evals_desc[:, 0], evals_desc[:, 1], evals_desc[:, 2], eccentricity],
        axis=-1,
    )
    out = xp.where(valid[:, None], out, xp.nan)
    return asnumpy(out).astype(float)


def velocity_orientation_correlation(
    pos_xp: Any,
    vel_xp: Any,
    mask_xp: Any,
    bins: np.ndarray,
    xp: Any,
    distance_fn: Any = None,
) -> np.ndarray:
    """Magnitude-free alignment correlation ``<cos(theta_ij)>`` binned by separation.

    Processes the time axis in chunks (bounded by
    :data:`_PAIRWISE_TENSOR_BUDGET_BYTES`), building the per-chunk ``(tc, N, N)``
    cosine and distance tensors and accumulating per-bin sums/counts via
    ``xp.bincount``. ``distance_fn`` (if provided) must accept a host ``(N, 3)``
    array and return ``(N, N)``; it is applied per frame on the host then
    re-uploaded.
    """
    T, N, _ = pos_xp.shape
    nb = len(bins) - 1
    if T == 0 or N < 2 or nb < 1:
        return np.full(nb, np.nan, dtype=float)
    bins_xp = xp.asarray(bins)
    upper = xp.triu(xp.ones((N, N), dtype=bool), k=1)[None, ...]
    sums_np = np.zeros(nb, dtype=float)
    cnts_np = np.zeros(nb, dtype=float)
    chunk = _t_chunk_size(N)
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        pc = pos_xp[t0:t1]
        vc = vel_xp[t0:t1]
        mc = mask_xp[t0:t1]
        speeds = xp.linalg.norm(vc, axis=-1)  # (tc, N)
        movers = (speeds > 0) & mc
        safe = xp.where(speeds > 0, speeds, 1.0)
        Vhat = xp.where(movers[..., None], vc / safe[..., None], 0.0)
        cos_mat = xp.einsum("tni,tmi->tnm", Vhat, Vhat)  # (tc, N, N)
        if distance_fn is None:
            diff = pc[:, :, None, :] - pc[:, None, :, :]
            D = xp.sqrt((diff * diff).sum(axis=-1))
        else:
            # Per-frame host call; result re-uploaded. Keeps the CPU-only
            # geodesic helper compatible.
            pos_host = asnumpy(pc)
            D_host = np.stack([distance_fn(pos_host[t]) for t in range(t1 - t0)], axis=0)
            D = xp.asarray(D_host)
        pair_mask = movers[:, :, None] & movers[:, None, :] & upper & ~xp.isnan(D)
        binned = xp.digitize(D, bins_xp) - 1
        in_range = (binned >= 0) & (binned < nb) & pair_mask
        flat_b = xp.where(in_range, binned, nb).reshape(-1).astype(xp.int64)
        flat_w = xp.where(in_range, cos_mat, 0.0).reshape(-1)
        sums_np += asnumpy(xp.bincount(flat_b, weights=flat_w, minlength=nb + 1)[:nb]).astype(float)
        cnts_np += asnumpy(xp.bincount(flat_b, minlength=nb + 1)[:nb]).astype(float)
        del speeds, movers, safe, Vhat, cos_mat, D, pair_mask, binned, in_range, flat_b, flat_w
    return np.where(cnts_np > 0, sums_np / np.maximum(cnts_np, 1.0), np.nan)


def binned_pair_curve(
    distance_matrix: np.ndarray,
    weights: np.ndarray,
    bins: np.ndarray,
    counts_only: bool = False,
) -> np.ndarray:
    """Bin pairwise weights by distance using the upper triangle.

    Generic helper used by geodesic Cvv / g(r). Returns mean of ``weights``
    per bin (or counts if ``counts_only=True``). Pairs with NaN distance
    are dropped.
    """
    nb = len(bins) - 1
    if distance_matrix.shape[0] < 2:
        return np.full(nb, np.nan, dtype=float)
    n = distance_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    dvals = distance_matrix[iu]
    wvals = weights[iu] if not counts_only else None
    finite = np.isfinite(dvals)
    binned = np.digitize(dvals, bins) - 1
    inside = (binned >= 0) & (binned < nb) & finite
    if not bool(inside.any()):
        return np.full(nb, np.nan, dtype=float)
    b_in = binned[inside]
    if counts_only:
        return np.bincount(b_in, minlength=nb).astype(float)
    sums = np.bincount(b_in, weights=wvals[inside], minlength=nb)
    cnts = np.bincount(b_in, minlength=nb)
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)


def geodesic_correlation(
    pos_per_time: list[np.ndarray],
    vel_per_time: list[np.ndarray],
    centres_per_time: list[np.ndarray],
    radii_per_time: list[float],
    bins: np.ndarray,
    mode: str = "Cvv",
) -> np.ndarray:
    """Velocity correlation Cvv(s) or pair correlation g(s) using geodesic distance.

    Inputs are lists of length T, one entry per timepoint:
      * pos_per_time[t]    : (n_t, 3) present cell positions
      * vel_per_time[t]    : (n_t, 3) corresponding velocities
      * centres_per_time[t]: (3,) sphere centre at time t
      * radii_per_time[t]  : float sphere radius at time t

    ``mode`` is ``"Cvv"`` (velocity dot-product correlation) or ``"g"``
    (pair correlation).

    Returns shape ``(B,)`` averaged over time.
    """
    from bfs2.plugins._fluidization_geometry import geodesic_distance_matrix

    nb = len(bins) - 1
    accum_sum = np.zeros(nb, dtype=float)
    accum_cnt = np.zeros(nb, dtype=float)
    for X, V, C, R in zip(pos_per_time, vel_per_time, centres_per_time, radii_per_time, strict=False):
        if X.shape[0] < 2 or not np.isfinite(R) or R <= 0:
            continue
        D = geodesic_distance_matrix(X, C, R)
        if mode == "Cvv":
            v2 = (V * V).sum(axis=-1).mean()
            if v2 <= 0 or not np.isfinite(v2):
                continue
            VV = (V @ V.T) / v2
            sums = binned_pair_curve(D, VV, bins)
            cnts = binned_pair_curve(D, np.ones_like(D), bins, counts_only=True)
            accum_sum += np.where(np.isfinite(sums), sums * cnts, 0.0)
            accum_cnt += cnts
        elif mode == "g":
            cnts = binned_pair_curve(D, np.ones_like(D), bins, counts_only=True)
            # Ideal-gas reference on a sphere surface: a band of geodesic
            # distance s spans area 2*pi*R*sin(s/R)*ds.
            centres = 0.5 * (bins[:-1] + bins[1:])
            widths = np.diff(bins)
            ideal = (X.shape[0] / (4.0 * np.pi * R * R)) * (2.0 * np.pi * R * np.sin(centres / R) * widths)
            ideal = np.where(ideal > 0, ideal, np.nan)
            ratio = cnts / ideal / max(X.shape[0] - 1, 1)
            accum_sum += np.where(np.isfinite(ratio), ratio, 0.0)
            accum_cnt += np.where(np.isfinite(ratio), 1.0, 0.0)
        else:
            raise ValueError(f"unknown mode: {mode}")
    return np.where(accum_cnt > 0, accum_sum / np.maximum(accum_cnt, 1), np.nan)


def c_long_geodesic(
    pos_per_time: list[np.ndarray],
    vel_per_time: list[np.ndarray],
    centres_per_time: list[np.ndarray],
    radii_per_time: list[float],
    bins: np.ndarray,
) -> np.ndarray:
    """Longitudinal velocity correlation C_L(s) on the sphere.

    For each pair (i, j), project velocities onto the unit vector e_ij
    along the great-circle direction from i to j (initial tangent vector),
    then average ``(v_i . e_ij)(v_j . e_ji)`` binned by geodesic distance.
    Sign convention: parallel projections give positive correlation.

    Returns shape ``(B,)`` averaged over time.
    """
    nb = len(bins) - 1
    accum_sum = np.zeros(nb, dtype=float)
    accum_cnt = np.zeros(nb, dtype=float)
    for X, V, C, R in zip(pos_per_time, vel_per_time, centres_per_time, radii_per_time, strict=False):
        n = X.shape[0]
        if n < 2 or not np.isfinite(R) or R <= 0:
            continue
        v = X - C[None, :]
        rs = np.linalg.norm(v, axis=1, keepdims=True)
        safe_r = np.where(rs > 0, rs, 1.0)
        u = v / safe_r  # (N, 3) unit radial vectors
        # Initial tangent direction from i toward j along great circle:
        # e_ij = normalise(u_j - (u_i.u_j) u_i).
        dot = u @ u.T  # (N, N) cosines
        cos_clip = np.clip(dot, -1.0, 1.0)
        theta = np.arccos(cos_clip)  # (N, N)
        D = R * theta
        # Build (N, N, 3) tangent directions; expensive for big N (memory
        # ~8*N^2*3 bytes), suitable for spheroid sizes.
        # e_ij = u_j - cos_ij * u_i, normalised.
        # Vectorised: u_j[None,:,:] - cos[:,:,None] * u[:,None,:]
        e = u[None, :, :] - cos_clip[..., None] * u[:, None, :]
        e_norm = np.linalg.norm(e, axis=-1, keepdims=True)
        safe_en = np.where(e_norm > 0, e_norm, 1.0)
        e_unit = e / safe_en  # (N, N, 3)
        # v_i . e_ij and v_j . e_ji.  e_ji = -e_ij + ... but on the great
        # circle the initial tangent at j toward i is just -reflection;
        # for nearly collinear cases the sign is tricky. The cleanest
        # convention: project v_i along e_ij and v_j along (-e_ij);
        # multiplied product gives ``(v_i . e_ij)(v_j . -e_ij)`` which is
        # ``-(v_i . e_ij)(v_j . e_ij)``. The standard literature uses the
        # opposite sign so that aligned co-flow gives +1; we therefore
        # define C_L via ``+(v_i . e_ij)(v_j . e_ji)`` with both projections
        # taken along the same physical great-circle direction.
        proj_i = np.einsum("nd,mnd->nm", V, e_unit)  # (N, N): row i, col j
        # e_ji as initial tangent at j toward i: same construction with
        # roles swapped -> e_ji = u_i - cos_ji * u_j; equals
        # transpose of e under the swap.
        # We reuse the (N, N, 3) array but with axes reversed:
        e_unit_T = np.transpose(e_unit, (1, 0, 2))  # e_ji[i, j] = e_unit[j, i]
        proj_j = np.einsum("nd,nmd->nm", V, e_unit_T)
        prod = proj_i * proj_j
        v2 = (V * V).sum(axis=-1).mean()
        if v2 <= 0 or not np.isfinite(v2):
            continue
        prod = prod / v2
        sums = binned_pair_curve(D, prod, bins)
        cnts = binned_pair_curve(D, np.ones_like(D), bins, counts_only=True)
        accum_sum += np.where(np.isfinite(sums), sums * cnts, 0.0)
        accum_cnt += cnts
    return np.where(accum_cnt > 0, accum_sum / np.maximum(accum_cnt, 1), np.nan)


def spherical_flow_field(
    pos_per_time: list[np.ndarray],
    vel_per_time: list[np.ndarray],
    centres_per_time: list[np.ndarray],
    n_lat: int = 18,
    n_lon: int = 36,
) -> dict[str, np.ndarray]:
    """Time-averaged tangent flow field binned on a (lat, lon) grid.

    Fully batched: pads the per-frame variable-length cell lists to a
    common ``(T, N_max, 3)`` tensor on the active backend, computes
    latitude / longitude and the tangent-basis projection in one pass, and
    accumulates the (lat, lon) histograms via a single ``xp.bincount`` on
    encoded keys. Each frame may use a different sphere centre.
    """

    lat_edges = np.linspace(-90.0, 90.0, n_lat + 1)
    lon_edges = np.linspace(-180.0, 180.0, n_lon + 1)
    lats = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lons = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    nbins = n_lat * n_lon

    if not pos_per_time:
        empty = np.full((n_lat, n_lon), np.nan, dtype=float)
        return {
            "lats": lats,
            "lons": lons,
            "v_lat_mean": empty.copy(),
            "v_lon_mean": empty.copy(),
            "magnitude": empty.copy(),
            "speed_mean": empty.copy(),
            "angle_rad": empty.copy(),
        }

    xp = get_array_module_from_array(pos_per_time[0])
    T = len(pos_per_time)
    n_max = max(int(X.shape[0]) for X in pos_per_time)
    if n_max == 0:
        empty = np.full((n_lat, n_lon), np.nan, dtype=float)
        return {
            "lats": lats,
            "lons": lons,
            "v_lat_mean": empty.copy(),
            "v_lon_mean": empty.copy(),
            "magnitude": empty.copy(),
            "speed_mean": empty.copy(),
            "angle_rad": empty.copy(),
        }

    # Pad to (T, N_max, 3) with a presence mask.
    pos_pad_h = np.zeros((T, n_max, 3), dtype=float)
    vel_pad_h = np.zeros((T, n_max, 3), dtype=float)
    centres_h = np.zeros((T, 3), dtype=float)
    mask_h = np.zeros((T, n_max), dtype=bool)
    for ti, (X, V, C) in enumerate(zip(pos_per_time, vel_per_time, centres_per_time, strict=False)):
        n = int(X.shape[0])
        if n == 0:
            continue
        pos_pad_h[ti, :n] = asnumpy(X)
        vel_pad_h[ti, :n] = asnumpy(V)
        centres_h[ti] = asnumpy(C)
        mask_h[ti, :n] = True

    pos = xp.asarray(pos_pad_h)  # (T, N, 3)
    vel = xp.asarray(vel_pad_h)
    centres = xp.asarray(centres_h)
    mask = xp.asarray(mask_h)

    # Per-frame lat/lon and tangent projection across all (T*N) rows in
    # a single dispatch, with frame-specific centres broadcast.
    flat_pos = pos.reshape(-1, 3)
    flat_vel = vel.reshape(-1, 3)
    flat_centre = xp.repeat(centres, n_max, axis=0)
    diff = flat_pos - flat_centre
    r = xp.linalg.norm(diff, axis=1)
    safe_r = xp.where(r > 0, r, 1.0)
    lat = xp.degrees(xp.arcsin(xp.clip(diff[:, 0] / safe_r, -1.0, 1.0)))
    lon = xp.degrees(xp.arctan2(diff[:, 1], diff[:, 2]))

    # Tangent basis: reuse helper on each row's centre. tangent_basis takes
    # a single centre, so call cartesian_to_latlon already gave us lat/lon;
    # build basis vectors directly here for the flat (T*N) array.
    z, y, x = diff[:, 0], diff[:, 1], diff[:, 2]
    r_xy = xp.sqrt(x * x + y * y)
    safe_r_xy = xp.where(r_xy > 0, r_xy, 1.0)
    e_lon_xyz = xp.stack([xp.zeros_like(z), x / safe_r_xy, -y / safe_r_xy], axis=1)
    e_lon_xyz = xp.where((r_xy > 0)[:, None], e_lon_xyz, 0.0)
    e_lat_xyz = xp.stack(
        [
            r_xy / safe_r,
            -(z * y) / (safe_r * safe_r_xy),
            -(z * x) / (safe_r * safe_r_xy),
        ],
        axis=1,
    )
    e_lat_xyz = xp.where(((r > 0) & (r_xy > 0))[:, None], e_lat_xyz, 0.0)
    v_lat = (flat_vel * e_lat_xyz).sum(axis=1).reshape(T, n_max)
    v_lon = (flat_vel * e_lon_xyz).sum(axis=1).reshape(T, n_max)
    # Per-instance tangential speed |v_t| (the actual tracked velocity magnitude
    # on the surface). The mean of this over a bin is the true mean speed, unlike
    # |mean tangent vector| which cancels when directions vary.
    speed = xp.sqrt(v_lat * v_lat + v_lon * v_lon)
    lat = lat.reshape(T, n_max)
    lon = lon.reshape(T, n_max)

    finite = mask & xp.isfinite(lat) & xp.isfinite(lon)
    edges_lat = xp.asarray(lat_edges)
    edges_lon = xp.asarray(lon_edges)
    i_lat = xp.clip(xp.digitize(lat, edges_lat) - 1, 0, n_lat - 1)
    i_lon = xp.clip(xp.digitize(lon, edges_lon) - 1, 0, n_lon - 1)
    bin_idx = i_lat * n_lon + i_lon
    bin_idx = xp.where(finite, bin_idx, nbins)  # sentinel slot
    bin_flat = bin_idx.reshape(-1).astype(xp.int64)
    sums_lat = xp.bincount(bin_flat, weights=v_lat.reshape(-1), minlength=nbins + 1)[:nbins]
    sums_lon = xp.bincount(bin_flat, weights=v_lon.reshape(-1), minlength=nbins + 1)[:nbins]
    sums_speed = xp.bincount(bin_flat, weights=speed.reshape(-1), minlength=nbins + 1)[:nbins]
    counts = xp.bincount(bin_flat, minlength=nbins + 1)[:nbins]
    sum_lat_2d = asnumpy(sums_lat).reshape(n_lat, n_lon)
    sum_lon_2d = asnumpy(sums_lon).reshape(n_lat, n_lon)
    sum_speed_2d = asnumpy(sums_speed).reshape(n_lat, n_lon)
    cnt_2d = asnumpy(counts).reshape(n_lat, n_lon).astype(float)

    safe = np.where(cnt_2d > 0, cnt_2d, 1.0)
    v_lat_mean = np.where(cnt_2d > 0, sum_lat_2d / safe, np.nan)
    v_lon_mean = np.where(cnt_2d > 0, sum_lon_2d / safe, np.nan)
    # |mean tangent vector| (coherent flow strength).
    magnitude = np.sqrt(np.nan_to_num(v_lat_mean) ** 2 + np.nan_to_num(v_lon_mean) ** 2)
    magnitude = np.where(cnt_2d > 0, magnitude, np.nan)
    # Mean per-cell tangential speed (true velocity magnitude; >= magnitude).
    speed_mean = np.where(cnt_2d > 0, sum_speed_2d / safe, np.nan)
    angle_rad = np.where(cnt_2d > 0, np.arctan2(v_lat_mean, v_lon_mean) % (2 * np.pi), np.nan)
    return {
        "lats": lats,
        "lons": lons,
        "v_lat_mean": v_lat_mean,
        "v_lon_mean": v_lon_mean,
        "magnitude": magnitude,
        "speed_mean": speed_mean,
        "angle_rad": angle_rad,
    }
