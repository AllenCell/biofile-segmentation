"""Empirical-Bayes ComBat with protected covariates.

Written from the published method, not adapted from any implementation:

- Johnson, Li and Rabinovic (2007), "Adjusting batch effects in microarray
  expression data using empirical Bayes methods", Biostatistics 8(1):118-127
  -- the location/scale model, the standardization, the parametric and
  non-parametric empirical-Bayes estimators.
- Zhang, Jenkins, Manimaran and Johnson (2018), "Alternative empirical Bayes
  models for adjusting for batch effects in genomic studies", BMC
  Bioinformatics 19:262 -- the reference-batch and mean-only variants.

The GPL implementations (inmoose/pyComBat, combat, sva) were neither read nor
copied, so this module stays BSD like the rest of BFS2.

Model, for feature ``g``, batch ``i``, row ``j`` with protected covariates
``x_ij``::

    Y_ijg = alpha_g + x_ij . beta_g + gamma_ig + delta_ig * eps_ijg,
    eps_ijg ~ N(0, sigma_g^2)

1. Ordinary least squares on ``[batch indicators | covariates]`` gives the
   per-batch intercepts and ``beta_g``. ``alpha_g`` is their row-weighted mean
   (or the reference batch's intercept), ``sigma_g^2`` the mean squared
   residual (over the reference batch only, when there is one).
2. Each row is standardized: ``Z = (Y - alpha_g - x . beta_g) / sigma_g``.
   Within batch ``i`` the sample mean and variance of ``Z`` are
   ``gamma_hat_ig`` and ``delta_hat_ig`` (the latter a variance).
3. Across features, ``gamma_ig ~ N(gamma_bar_i, tau2_i)`` and
   ``delta_ig ~ InvGamma(lambda_i, theta_i)``, with the hyperparameters set by
   the method of moments over that batch's features.
4. Each feature's batch effect is shrunk towards its batch's prior: the
   parametric posterior is solved by fixed-point iteration; the
   non-parametric one averages the other features' estimates weighted by the
   likelihood of this feature's data under them.
5. ``Y* = sigma_g * (Z - gamma*_ig) / sqrt(delta*_ig) + alpha_g + x . beta_g``,
   so the covariate effects ``x . beta_g`` are put back untouched.

Caveats a caller must surface:

- ComBat assumes the batches image comparable samples, apart from what the
  protected covariates describe. A difference in biology between batches that
  no covariate captures is removed as if it were technical; when batch is
  confounded with biology, do not correct.
- The covariate effect is assumed equal in every batch.
- On cell-level data, with thousands of rows per batch, shrinkage is weak and
  the parametric fit is close to a per-batch location/scale alignment. The
  non-parametric estimate then concentrates its weight on the one feature
  whose batch statistics are closest, so prefer the parametric default there.

Missing values: rows where a feature is not finite are ignored when that
feature is fitted and are returned unchanged (NaN stays NaN, inf stays inf).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

EB_TOLERANCE = 1e-8
EB_MAX_ITERATIONS = 1000
_DEGENERATE_RTOL = 1e-10
_NONPARAMETRIC_CHUNK = 512
_MAX_NAMES_IN_MESSAGE = 8


@dataclass(frozen=True, eq=False)
class CombatResult:
    """The adjusted matrix plus everything fitted, for provenance.

    Arrays indexed by batch follow :attr:`batches` (first-appearance order);
    arrays indexed by feature follow :attr:`features`. ``gamma_*`` are batch
    locations and ``delta_*`` batch *variances*, both on the standardized
    scale (units of ``sigma``). Features that could not be adjusted (no
    residual variance) are NaN in every fitted array and listed in
    :attr:`unadjusted_features`.
    """

    adjusted: np.ndarray
    features: tuple[str, ...]
    batches: tuple[str, ...]
    batch_n: dict[str, int]
    covariate_terms: tuple[str, ...]
    parametric: bool
    mean_only: bool
    ref_batch: str | None
    alpha: np.ndarray
    beta: np.ndarray
    sigma: np.ndarray
    gamma_hat: np.ndarray
    delta_hat: np.ndarray
    gamma_star: np.ndarray
    delta_star: np.ndarray
    priors: dict[str, dict[str, float | None]]
    iterations: dict[str, int]
    unadjusted_features: tuple[str, ...]
    warnings: tuple[str, ...]

    def per_batch_stats(self) -> dict[str, dict[str, Any]]:
        """Per-batch fitted values, JSON-ready (non-finite numbers are None).

        Shaped for :attr:`CorrectionOutcome.per_batch_stats`.
        """
        stats: dict[str, dict[str, Any]] = {}
        for i, name in enumerate(self.batches):
            stats[name] = {
                "n": self.batch_n[name],
                "iterations": self.iterations[name],
                "prior": dict(self.priors.get(name, {})),
                "gamma_hat": _by_feature(self.features, self.gamma_hat[i]),
                "delta_hat": _by_feature(self.features, self.delta_hat[i]),
                "gamma_star": _by_feature(self.features, self.gamma_star[i]),
                "delta_star": _by_feature(self.features, self.delta_star[i]),
            }
        return stats

    def to_dict(self) -> dict[str, Any]:
        """Provenance for the fit, without the adjusted matrix."""
        return {
            "method": "combat",
            "parametric": self.parametric,
            "mean_only": self.mean_only,
            "ref_batch": self.ref_batch,
            "features": list(self.features),
            "batches": list(self.batches),
            "covariate_terms": list(self.covariate_terms),
            "alpha": _by_feature(self.features, self.alpha),
            "sigma": _by_feature(self.features, self.sigma),
            "beta": {term: _by_feature(self.features, self.beta[k]) for k, term in enumerate(self.covariate_terms)},
            "per_batch": self.per_batch_stats(),
            "unadjusted_features": list(self.unadjusted_features),
            "warnings": list(self.warnings),
        }


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def _by_feature(features: Sequence[str], values: np.ndarray) -> dict[str, float | None]:
    return {name: _finite_or_none(v) for name, v in zip(features, values, strict=True)}


def _names(items: Sequence[str]) -> str:
    shown = ", ".join(repr(s) for s in items[:_MAX_NAMES_IN_MESSAGE])
    more = len(items) - _MAX_NAMES_IN_MESSAGE
    return f"{shown} and {more} more" if more > 0 else shown


# ---------------------------------------------------------------------------- inputs


def _as_matrix(X: np.ndarray | pd.DataFrame) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(X, pd.DataFrame):
        values = X.to_numpy(dtype=float, na_value=np.nan)
        features = tuple(str(c) for c in X.columns)
    else:
        values = np.array(X, dtype=float)
        features = tuple(f"feature_{j}" for j in range(values.shape[1])) if values.ndim == 2 else ()
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(
            f"ComBat expects a 2-D rows x features matrix with at least one feature, got shape {values.shape}."
        )
    return values, features


def _batch_codes(batch: Any, n_rows: int) -> tuple[np.ndarray, tuple[str, ...]]:
    raw = np.asarray(batch, dtype=object).ravel()
    if raw.size != n_rows:
        raise ValueError(f"batch has {raw.size} labels but X has {n_rows} rows; pass one batch label per row.")
    missing = int(pd.isna(raw).sum())
    if missing:
        raise ValueError(
            f"{missing} row(s) have no batch label. ComBat cannot place them in a batch; "
            "drop those rows or fill their batch label first."
        )
    labels = [str(v) for v in raw]
    batches = tuple(dict.fromkeys(labels))
    index = {name: i for i, name in enumerate(batches)}
    return np.array([index[v] for v in labels], dtype=np.intp), batches


def _covariate_frame(covariates: Any, n_rows: int) -> pd.DataFrame:
    if covariates is None:
        return pd.DataFrame(index=range(n_rows))
    if isinstance(covariates, pd.Series):
        frame = covariates.to_frame(name=str(covariates.name) if covariates.name is not None else "covariate")
    elif isinstance(covariates, pd.DataFrame):
        frame = covariates
    elif isinstance(covariates, Mapping):
        frame = pd.DataFrame({str(k): np.asarray(v).ravel() for k, v in covariates.items()})
    else:
        array = np.asarray(covariates)
        if array.ndim == 1:
            array = array[:, None]
        frame = pd.DataFrame(array, columns=[f"covariate_{k}" for k in range(array.shape[1])])
    if len(frame) != n_rows:
        raise ValueError(f"covariates have {len(frame)} rows but X has {n_rows}; pass one covariate row per X row.")
    return frame.reset_index(drop=True)


def _covariate_design(covariates: Any, n_rows: int) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Encode covariates: numeric as-is, anything else one-hot without its first level.

    Returns the term matrix, term names, the covariate each term came from,
    and warnings.
    """
    frame = _covariate_frame(covariates, n_rows)
    columns: list[np.ndarray] = []
    terms: list[str] = []
    sources: list[str] = []
    warnings: list[str] = []
    for name in frame.columns:
        series = frame[name]
        label = str(name)
        if series.isna().any():
            raise ValueError(
                f"Covariate {label!r} is missing for {int(series.isna().sum())} row(s). ComBat needs a value "
                "for every row to protect its effect; impute it or drop those rows first."
            )
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Covariate {label!r} has non-finite values; replace them before running ComBat.")
            if np.ptp(values) == 0:
                raise ValueError(
                    f"Covariate {label!r} is constant ({values[0]:g} on every row), so it has no effect to "
                    "protect. Drop it from the covariates."
                )
            columns.append(values)
            terms.append(label)
            sources.append(label)
            continue
        text = np.array([str(v) for v in series], dtype=object)
        levels = sorted(set(text))
        if len(levels) < 2:
            warnings.append(f"Covariate {label!r} has a single level ({levels[0]!r}); there is nothing to protect.")
            continue
        for level in levels[1:]:
            columns.append((text == level).astype(float))
            terms.append(f"{label}[{level}]")
            sources.append(label)
    matrix = np.column_stack(columns) if columns else np.empty((n_rows, 0))
    return matrix, terms, sources, warnings


def _check_identifiable(batch_rows: list[np.ndarray], terms_matrix: np.ndarray, sources: list[str]) -> None:
    """Raise when a covariate is determined by batch, or by batch and the covariates before it.

    A term is in the span of the batch indicators exactly when it is constant
    within every batch; the rest of the design is identifiable when the
    within-batch-centred terms have full column rank.
    """
    if not sources:
        return
    within = terms_matrix.copy()
    for rows in batch_rows:
        within[rows] -= within[rows].mean(axis=0)
    confounded: list[str] = []
    for k, source in enumerate(sources):
        tolerance = 1e-12 * max(float(np.max(np.abs(terms_matrix[:, k]))), 1.0)
        if float(np.max(np.abs(within[:, k]))) <= tolerance and source not in confounded:
            confounded.append(source)
    if confounded:
        raise ValueError(
            f"Covariate(s) {_names(confounded)} are confounded with batch: each is fully determined by the "
            "batch label (for example constant within every batch), so ComBat cannot tell their effect from "
            "the batch effect. Drop them from the covariates; if one of them is the technical factor you want "
            "removed, use it as the batch instead."
        )
    if np.linalg.matrix_rank(within) == len(sources):
        return
    gram = within.T @ within
    redundant: list[str] = []
    rank = 0
    for k, source in enumerate(sources):
        new_rank = int(np.linalg.matrix_rank(gram[: k + 1, : k + 1], hermitian=True))
        if new_rank <= rank:
            if source not in redundant:
                redundant.append(source)
            continue
        rank = new_rank
    raise ValueError(
        f"Covariate(s) {_names(redundant)} are linear combinations of the batch and the covariates listed "
        "before them, so their effects cannot be estimated separately. Drop the redundant covariate(s)."
    )


# ---------------------------------------------------------------------------- fit


def _fit_design(values: np.ndarray, finite: np.ndarray, design: np.ndarray, features: tuple[str, ...]) -> np.ndarray:
    """OLS coefficients per feature over that feature's finite rows.

    Features sharing a missing-value pattern share one least-squares solve.
    """
    n_terms = design.shape[1]
    coef = np.full((n_terms, values.shape[1]), np.nan)
    patterns: dict[bytes, list[int]] = {}
    packed = np.packbits(finite, axis=0)
    for g in range(values.shape[1]):
        patterns.setdefault(packed[:, g].tobytes(), []).append(g)
    for cols in patterns.values():
        rows = finite[:, cols[0]]
        solution, _, rank, _ = np.linalg.lstsq(design[rows], values[np.ix_(rows, cols)], rcond=None)
        if rank < n_terms:
            raise ValueError(
                f"Among the rows where feature(s) {_names([features[g] for g in cols])} have values, a covariate "
                "is confounded with batch, so the fit is not identifiable. Drop those features or that covariate."
            )
        coef[:, cols] = solution
    return coef


def _hyperpriors(gamma_hat: np.ndarray, delta_hat: np.ndarray, mean_only: bool) -> dict[str, float | None]:
    """Method-of-moments prior: N(gamma_bar, tau2) and InvGamma(lambda, theta) over features.

    The inverse-gamma moments match the mean ``v_bar`` and variance ``s2`` of
    the batch variances: mean ``theta / (lambda - 1)``, variance
    ``theta^2 / ((lambda - 1)^2 (lambda - 2))``.
    """
    gamma_bar = float(np.mean(gamma_hat))
    tau2 = float(np.var(gamma_hat, ddof=1))
    if mean_only:
        return {"gamma_bar": gamma_bar, "tau2": tau2}
    v_bar = float(np.mean(delta_hat))
    s2 = float(np.var(delta_hat, ddof=1))
    if s2 > 0:
        lam: float | None = (v_bar**2 + 2 * s2) / s2
        theta: float | None = (v_bar**3 + v_bar * s2) / s2
    else:  # every feature has the same batch variance: the prior is a point mass at v_bar
        lam = theta = None
    return {"gamma_bar": gamma_bar, "tau2": tau2, "v_bar": v_bar, "s2": s2, "lambda": lam, "theta": theta}


def _posterior_mean(gamma_hat: np.ndarray, gamma_bar: float, n: np.ndarray, delta2: Any, tau2: float) -> np.ndarray:
    numerator = n * tau2 * gamma_hat + delta2 * gamma_bar
    denominator = n * tau2 + delta2
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, numerator / safe, gamma_hat)


def _parametric_posterior(
    gamma_hat: np.ndarray, delta_hat: np.ndarray, n: np.ndarray, prior: Mapping[str, float | None], mean_only: bool
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Posterior gamma*, delta* (variance); returns iterations and whether it converged."""
    gamma_bar, tau2 = float(prior["gamma_bar"]), float(prior["tau2"])
    if mean_only:
        return _posterior_mean(gamma_hat, gamma_bar, n, 1.0, tau2), np.ones_like(delta_hat), 1, True
    lam, theta = prior["lambda"], prior["theta"]
    if lam is None or theta is None:
        delta_star = np.full_like(delta_hat, float(prior["v_bar"]))
        return _posterior_mean(gamma_hat, gamma_bar, n, delta_star, tau2), delta_star, 1, True
    gamma_old, delta_old = gamma_hat, delta_hat
    for iteration in range(1, EB_MAX_ITERATIONS + 1):
        gamma_new = _posterior_mean(gamma_hat, gamma_bar, n, delta_old, tau2)
        # sum_j (Z_j - gamma*)^2 from the batch's sufficient statistics
        squares = (n - 1) * delta_hat + n * (gamma_hat - gamma_new) ** 2
        delta_new = (theta + squares / 2) / (n / 2 + lam - 1)
        change = max(
            float(np.max(np.abs(gamma_new - gamma_old) / np.maximum(np.abs(gamma_old), 1.0))),
            float(np.max(np.abs(delta_new - delta_old) / np.maximum(np.abs(delta_old), 1.0))),
        )
        gamma_old, delta_old = gamma_new, delta_new
        if change <= EB_TOLERANCE:
            return gamma_new, delta_new, iteration, True
    return gamma_old, delta_old, EB_MAX_ITERATIONS, False


def _nonparametric_posterior(
    gamma_hat: np.ndarray, delta_hat: np.ndarray, n: np.ndarray, mean_only: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means under the empirical prior formed by the batch's other features.

    Feature ``g``'s batch effect is the average of every other feature's
    ``(gamma_hat, delta_hat)`` weighted by the normal likelihood of ``g``'s data
    under it, evaluated from ``g``'s sufficient statistics in log space.
    """
    n_features = gamma_hat.size
    pool = np.flatnonzero(np.ones(n_features, dtype=bool) if mean_only else delta_hat > 0)
    pool_gamma = gamma_hat[pool]
    pool_delta = np.ones(pool.size) if mean_only else delta_hat[pool]
    gamma_star = gamma_hat.copy()
    delta_star = np.ones_like(delta_hat) if mean_only else delta_hat.copy()
    for start in range(0, n_features, _NONPARAMETRIC_CHUNK):
        rows = np.arange(start, min(start + _NONPARAMETRIC_CHUNK, n_features))
        n_g = n[rows][:, None]
        squares = (n_g - 1) * delta_hat[rows][:, None] + n_g * (gamma_hat[rows][:, None] - pool_gamma[None, :]) ** 2
        loglik = -0.5 * n_g * np.log(pool_delta)[None, :] - squares / (2 * pool_delta[None, :])
        loglik[rows[:, None] == pool[None, :]] = -np.inf  # a feature is not its own prior
        peak = np.max(loglik, axis=1, keepdims=True)
        usable = np.isfinite(peak[:, 0])
        weights = np.exp(loglik - np.where(np.isfinite(peak), peak, 0.0))
        total = weights.sum(axis=1)
        usable &= total > 0
        safe_total = np.where(usable, total, 1.0)
        gamma_star[rows] = np.where(usable, weights @ pool_gamma / safe_total, gamma_hat[rows])
        if not mean_only:
            delta_star[rows] = np.where(usable, weights @ pool_delta / safe_total, delta_hat[rows])
    return gamma_star, delta_star


def combat(
    X: np.ndarray | pd.DataFrame,
    batch: Any,
    covariates: pd.DataFrame | pd.Series | Mapping[str, Any] | np.ndarray | None = None,
    parametric: bool = True,
    mean_only: bool = False,
    ref_batch: str | None = None,
) -> CombatResult:
    """Remove per-batch location (and scale) effects while protecting covariates.

    Args:
        X: rows x features. A DataFrame's columns name the features; rows are
            matched to ``batch`` and ``covariates`` by position.
        batch: one batch label per row (compared as strings).
        covariates: biology to protect (for example ``predicted_class`` or a
            treatment). Numeric columns enter the design as they are; any
            other column is one-hot encoded with its first sorted level as the
            reference. Must not be confounded with batch.
        parametric: parametric (normal / inverse-gamma) priors; False uses the
            non-parametric empirical prior.
        mean_only: adjust only the batch location and leave every batch's
            spread as it is.
        ref_batch: align every other batch to this batch, which is returned
            unchanged.

    Returns:
        :class:`CombatResult` with the adjusted matrix and the fitted values.

    Raises:
        ValueError: fewer than two batches, a batch with fewer than two rows,
            a feature with fewer than two finite values in some batch, an
            unknown ``ref_batch``, or a covariate that is missing, constant or
            confounded with batch.
    """
    values, features = _as_matrix(X)
    n_rows, n_features = values.shape
    codes, batches = _batch_codes(batch, n_rows)
    n_batches = len(batches)
    if n_batches < 2:
        raise ValueError(
            f"ComBat needs at least two batches; every row is in batch {batches[0]!r}, "
            "so there is no batch effect to remove."
        )
    batch_n = {name: int(np.sum(codes == i)) for i, name in enumerate(batches)}
    small = [f"{name!r} ({n})" for name, n in batch_n.items() if n < 2]
    if small:
        raise ValueError(
            f"ComBat needs at least 2 rows per batch to estimate a batch variance; too few in batch(es) "
            f"{', '.join(small)}. Merge these into a neighbouring batch or drop them."
        )
    ref_index: int | None = None
    if ref_batch is not None:
        if str(ref_batch) not in batches:
            raise ValueError(f"Reference batch {ref_batch!r} is not one of the batches: {_names(list(batches))}.")
        ref_index = batches.index(str(ref_batch))

    finite = np.isfinite(values)
    batch_rows = [np.flatnonzero(codes == i) for i in range(n_batches)]
    counts = np.stack([finite[rows].sum(axis=0) for rows in batch_rows]).astype(float)
    short = [features[g] for g in np.flatnonzero((counts < 2).any(axis=0))]
    if short:
        raise ValueError(
            f"ComBat needs at least 2 finite values per batch for every feature; {len(short)} feature(s) fall "
            f"short: {_names(short)}. Drop these features (or the batches that lack them) before correcting."
        )

    terms_matrix, terms, sources, warnings = _covariate_design(covariates, n_rows)
    _check_identifiable(batch_rows, terms_matrix, sources)
    onehot = (codes[:, None] == np.arange(n_batches)[None, :]).astype(float)
    design = np.column_stack([onehot, terms_matrix])
    coef = _fit_design(values, finite, design, features)
    intercepts, beta = coef[:n_batches], coef[n_batches:]

    variance_rows: slice | np.ndarray = slice(None)
    if ref_index is None:
        alpha = (counts * intercepts).sum(axis=0) / counts.sum(axis=0)
    else:
        alpha = intercepts[ref_index].copy()
        variance_rows = batch_rows[ref_index]
    residual = design @ coef
    np.subtract(values, residual, out=residual)
    residual[~finite] = np.nan
    in_scope = finite[variance_rows]
    sigma = np.sqrt(np.nansum(residual[variance_rows] ** 2, axis=0) / in_scope.sum(axis=0))
    spread = np.nanstd(np.where(in_scope, values[variance_rows], np.nan), axis=0)
    adjustable = (spread > 0) & (sigma > _DEGENERATE_RTOL * spread)
    unadjusted = tuple(features[g] for g in np.flatnonzero(~adjustable))
    if unadjusted:
        where = "" if ref_index is None else f" within reference batch {batches[ref_index]!r}"
        warnings.append(
            f"{len(unadjusted)} feature(s) have no residual variance{where} and were left unchanged: "
            f"{_names(list(unadjusted))}."
        )
    cols = np.flatnonzero(adjustable)

    # standardized data for the adjustable features
    z = residual[:, cols]
    del residual
    for i, rows in enumerate(batch_rows):
        z[rows] += intercepts[i, cols]
    z -= alpha[cols]
    z /= sigma[cols]

    shape = (n_batches, n_features)
    gamma_hat, delta_hat = np.full(shape, np.nan), np.full(shape, np.nan)
    gamma_star, delta_star = np.full(shape, np.nan), np.full(shape, np.nan)
    for i, rows in enumerate(batch_rows):
        gamma_hat[i, cols] = np.nanmean(z[rows], axis=0)
        delta_hat[i, cols] = np.nanvar(z[rows], axis=0, ddof=1)

    priors: dict[str, dict[str, float | None]] = {name: {} for name in batches}
    iterations = dict.fromkeys(batches, 0)
    shrink = cols.size >= 2
    if cols.size == 1:
        warnings.append(
            "Only one adjustable feature: empirical-Bayes shrinkage pools across features, so the batch "
            "estimates of that feature were used unshrunk."
        )
    for i, name in enumerate(batches):
        if i == ref_index:
            gamma_star[i, cols], delta_star[i, cols] = 0.0, 1.0
            continue
        g_hat, d_hat, n = gamma_hat[i, cols], delta_hat[i, cols], counts[i, cols]
        if not shrink:
            g_star, d_star = g_hat, (np.ones_like(d_hat) if mean_only else d_hat)
        elif parametric:
            priors[name] = _hyperpriors(g_hat, d_hat, mean_only)
            g_star, d_star, iterations[name], converged = _parametric_posterior(
                g_hat, d_hat, n, priors[name], mean_only
            )
            if not converged:
                warnings.append(
                    f"Empirical-Bayes estimates for batch {name!r} did not converge in {EB_MAX_ITERATIONS} "
                    "iterations; the last iterate was used."
                )
        elif not mean_only and not (d_hat > 0).any():
            # Every feature is constant within this batch: no feature has a variance to weight the others by.
            g_star, d_star = g_hat, d_hat
            warnings.append(
                f"Batch {name!r} has no spread in any adjustable feature, so the non-parametric prior is empty; "
                "its batch estimates were used unshrunk."
            )
        else:
            g_star, d_star = _nonparametric_posterior(g_hat, d_hat, n, mean_only)
            iterations[name] = 1
        gamma_star[i, cols], delta_star[i, cols] = g_star, d_star

    adjusted = values.copy()
    for i, rows in enumerate(batch_rows):
        if i == ref_index or cols.size == 0:
            continue
        scale = np.sqrt(delta_star[i, cols])
        block = (z[rows] - gamma_star[i, cols]) / np.where(scale > 0, scale, 1.0)
        block *= sigma[cols]
        block += alpha[cols]
        if terms:
            block += terms_matrix[rows] @ beta[:, cols]
        keep = finite[np.ix_(rows, cols)]
        adjusted[np.ix_(rows, cols)] = np.where(keep, block, values[np.ix_(rows, cols)])

    nan_features = np.full(n_features, np.nan)
    return CombatResult(
        adjusted=adjusted,
        features=features,
        batches=batches,
        batch_n=batch_n,
        covariate_terms=tuple(terms),
        parametric=parametric,
        mean_only=mean_only,
        ref_batch=None if ref_index is None else batches[ref_index],
        alpha=np.where(adjustable, alpha, nan_features),
        beta=np.where(adjustable[None, :], beta, np.nan),
        sigma=np.where(adjustable, sigma, nan_features),
        gamma_hat=gamma_hat,
        delta_hat=delta_hat,
        gamma_star=gamma_star,
        delta_star=delta_star,
        priors=priors,
        iterations=iterations,
        unadjusted_features=unadjusted,
        warnings=tuple(warnings),
    )


__all__ = ["EB_MAX_ITERATIONS", "EB_TOLERANCE", "CombatResult", "combat"]
