"""Unit tests for bfs2.analytics.batch_qc.combat (empirical-Bayes ComBat)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.batch_qc.combat import CombatResult, combat
from bfs2.analytics.batch_qc.metrics import epsilon_squared

pytestmark = pytest.mark.unit


def _shifted(
    *,
    n_batches: int = 3,
    rows: int = 300,
    n_features: int = 30,
    shift: float = 1.0,
    scale: float = 1.5,
    feature_jitter: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch ``i`` moves every feature by ``~shift * i`` SDs and scales its noise by ``scale ** i``."""
    rng = np.random.default_rng(seed)
    mean = rng.uniform(50, 150, n_features)
    sd = rng.uniform(5, 20, n_features)
    blocks, labels = [], []
    for i in range(n_batches):
        gamma = shift * i + rng.normal(0, feature_jitter, n_features)
        noise = rng.normal(size=(rows, n_features)) * scale**i
        blocks.append(mean + sd * (gamma + noise))
        labels += [f"B{i}"] * rows
    return np.vstack(blocks), np.array(labels, dtype=object)


def _batch_eps2(values: np.ndarray, labels: np.ndarray) -> float:
    """Median over features of Kruskal-Wallis eps2 between batches."""
    batches = list(dict.fromkeys(labels))
    return float(
        np.median([epsilon_squared(*(values[labels == b, g] for b in batches)) for g in range(values.shape[1])])
    )


def _class_design(*, balanced: bool, rows: int = 2000, n_features: int = 20, effect: float = 3.0, seed: int = 3):
    """Two batches, a class effect of ``effect`` SDs on every feature, batch B1 shifted and rescaled.

    Balanced: both batches 50% class 1. Unbalanced: B0 80% class 1, B1 20%.
    """
    rng = np.random.default_rng(seed)
    mean = rng.uniform(50, 150, n_features)
    sd = rng.uniform(5, 20, n_features)
    blocks, labels, classes = [], [], []
    for i, share in enumerate((0.5, 0.5) if balanced else (0.8, 0.2)):
        cls = (np.arange(rows) < int(share * rows)).astype(int)
        noise = rng.normal(size=(rows, n_features)) * (1.0 if i == 0 else 1.6)
        blocks.append(mean + sd * (effect * cls[:, None] + 1.5 * i + noise))
        labels += [f"B{i}"] * rows
        classes += ["mitotic" if c else "interphase" for c in cls]
    return np.vstack(blocks), np.array(labels, dtype=object), pd.Series(classes, name="predicted_class"), effect * sd


def _class_difference(values: np.ndarray, classes: pd.Series, mask: np.ndarray | None = None) -> np.ndarray:
    cls = classes.to_numpy()
    rows = np.ones(len(cls), dtype=bool) if mask is None else mask
    return values[rows & (cls == "mitotic")].mean(axis=0) - values[rows & (cls == "interphase")].mean(axis=0)


def _assert_interphase_aligned(adjusted: np.ndarray, labels: np.ndarray, classes: pd.Series, effect: np.ndarray):
    """The batch shift is gone: the same class has the same mean in both batches (sampling noise aside)."""
    interphase = (classes == "interphase").to_numpy()
    b0 = adjusted[interphase & (labels == "B0")].mean(axis=0)
    b1 = adjusted[interphase & (labels == "B1")].mean(axis=0)
    gap = np.abs(b0 - b1) / effect
    assert np.median(gap) < 0.03
    assert gap.max() < 0.08


def _reference_combat(values: np.ndarray, labels: np.ndarray, covariate: np.ndarray | None = None) -> np.ndarray:
    """Johnson et al. (2007) parametric ComBat transcribed term by term, one feature at a time.

    Deliberately unvectorized: explicit per-feature least squares on the
    feature's finite rows, explicit sums of squares inside the fixed-point
    iteration, iterated to 1e-13, so it shares no shortcut with the module.
    """
    batches = list(dict.fromkeys(labels))
    n_batches = len(batches)
    onehot = np.column_stack([(labels == b).astype(float) for b in batches])
    design = onehot if covariate is None else np.column_stack([onehot, covariate])
    n_rows, n_features = values.shape
    z = np.full_like(values, np.nan)
    alpha, sigma = np.empty(n_features), np.empty(n_features)
    covariate_part = np.zeros_like(values)
    for g in range(n_features):
        ok = np.isfinite(values[:, g])
        coef = np.linalg.lstsq(design[ok], values[ok, g], rcond=None)[0]
        n_b = np.array([np.sum(ok & (labels == b)) for b in batches])
        alpha[g] = np.sum(n_b * coef[:n_batches]) / np.sum(n_b)
        covariate_part[:, g] = design[:, n_batches:] @ coef[n_batches:]
        sigma[g] = np.sqrt(np.mean((values[ok, g] - design[ok] @ coef) ** 2))
        z[ok, g] = (values[ok, g] - alpha[g] - covariate_part[ok, g]) / sigma[g]
    out = values.copy()
    for b in batches:
        in_batch = labels == b
        samples = [z[in_batch & np.isfinite(z[:, g]), g] for g in range(n_features)]
        gamma_hat = np.array([s.mean() for s in samples])
        delta_hat = np.array([s.var(ddof=1) for s in samples])
        gamma_bar, tau2 = gamma_hat.mean(), gamma_hat.var(ddof=1)
        v_bar, s2 = delta_hat.mean(), delta_hat.var(ddof=1)
        lam, theta = (v_bar**2 + 2 * s2) / s2, (v_bar**3 + v_bar * s2) / s2
        for g, sample in enumerate(samples):
            n = sample.size
            gamma_star, delta_star = gamma_hat[g], delta_hat[g]
            for _ in range(10_000):
                gamma_new = (n * tau2 * gamma_hat[g] + delta_star * gamma_bar) / (n * tau2 + delta_star)
                delta_new = (theta + 0.5 * np.sum((sample - gamma_new) ** 2)) / (n / 2 + lam - 1)
                done = abs(gamma_new - gamma_star) < 1e-13 and abs(delta_new - delta_star) < 1e-13
                gamma_star, delta_star = gamma_new, delta_new
                if done:
                    break
            rows = in_batch & np.isfinite(values[:, g])
            out[rows, g] = (
                sigma[g] * (z[rows, g] - gamma_star) / np.sqrt(delta_star) + alpha[g] + covariate_part[rows, g]
            )
    return out


# ---------------------------------------------------------------------------- location / scale


def test_combat_removes_location_and_scale_shifts():
    values, labels = _shifted()
    result = combat(values, labels)

    assert isinstance(result, CombatResult)
    assert result.adjusted.shape == values.shape
    assert _batch_eps2(values, labels) >= 0.14
    assert _batch_eps2(result.adjusted, labels) < 0.01
    pooled_sd = result.adjusted.std(axis=0)
    for b in ("B0", "B1", "B2"):
        rows = labels == b
        gap = np.abs(result.adjusted[rows].mean(axis=0) - result.adjusted.mean(axis=0)) / pooled_sd
        ratio = result.adjusted[rows].std(axis=0) / pooled_sd
        assert gap.max() < 0.1
        assert np.all((ratio > 0.9) & (ratio < 1.1))
    assert result.batches == ("B0", "B1", "B2")
    assert result.batch_n == {"B0": 300, "B1": 300, "B2": 300}
    assert result.warnings == ()


def test_combat_estimates_track_the_injected_batch_effects():
    values, labels = _shifted(shift=1.0, scale=1.5, feature_jitter=0.0)
    result = combat(values, labels)

    # batch i sits i feature-SDs up (B0 has the unscaled SD) and its variance grows 1.5**2 per batch
    feature_sd = values[labels == "B0"].std(axis=0)
    location_steps = np.median(np.diff(result.gamma_star, axis=0) * result.sigma / feature_sd, axis=1)
    variance_ratios = np.median(result.delta_star[1:] / result.delta_star[:-1], axis=1)
    np.testing.assert_allclose(location_steps, 1.0, atol=0.1)
    np.testing.assert_allclose(variance_ratios, 1.5**2, rtol=0.1)


def test_combat_parametric_matches_a_term_by_term_transcription_with_nans_and_a_covariate():
    values, labels = _shifted(n_features=12, rows=80, seed=5)
    rng = np.random.default_rng(5)
    covariate = rng.normal(size=values.shape[0])
    values = values + 4.0 * covariate[:, None]
    holes = rng.random(values.shape) < 0.08
    values[holes] = np.nan

    result = combat(values, labels, covariates={"dose": covariate})
    expected = _reference_combat(values, labels, covariate[:, None])

    finite = np.isfinite(values)
    np.testing.assert_array_equal(np.isfinite(result.adjusted), finite)
    np.testing.assert_allclose(result.adjusted[finite], expected[finite], rtol=0, atol=1e-6)
    assert result.covariate_terms == ("dose",)


def test_combat_matches_neurocombat_when_installed():
    neuro = pytest.importorskip("neuroCombat")
    values, labels = _shifted(n_features=15, rows=120, seed=11)
    numeric_batch = np.array([int(label[1:]) + 1 for label in labels])
    expected = neuro.neuroCombat(dat=values.T, covars=pd.DataFrame({"batch": numeric_batch}), batch_col="batch")[
        "data"
    ].T

    result = combat(values, numeric_batch)

    np.testing.assert_allclose(result.adjusted, expected, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------- empirical Bayes


def test_combat_hyperpriors_match_the_moments_of_the_batch_variances():
    values, labels = _shifted(n_features=60, rows=40, seed=2)
    result = combat(values, labels)

    for i, name in enumerate(result.batches):
        prior = result.priors[name]
        lam, theta = prior["lambda"], prior["theta"]
        np.testing.assert_allclose(theta / (lam - 1), result.delta_hat[i].mean(), rtol=1e-10)
        np.testing.assert_allclose(theta**2 / ((lam - 1) ** 2 * (lam - 2)), result.delta_hat[i].var(ddof=1), rtol=1e-10)
        np.testing.assert_allclose(prior["gamma_bar"], result.gamma_hat[i].mean(), rtol=1e-10)
        np.testing.assert_allclose(prior["tau2"], result.gamma_hat[i].var(ddof=1), rtol=1e-10)


def test_combat_posterior_shrinks_towards_the_batch_prior_and_is_a_fixed_point():
    values, labels = _shifted(n_features=80, rows=6, feature_jitter=0.4, seed=4)
    result = combat(values, labels)

    for i, name in enumerate(result.batches):
        prior = result.priors[name]
        g_hat, d_hat = result.gamma_hat[i], result.delta_hat[i]
        g_star, d_star = result.gamma_star[i], result.delta_star[i]
        n = result.batch_n[name]
        # shrinkage: gamma* lies between gamma_hat and the batch mean gamma_bar
        low = np.minimum(g_hat, prior["gamma_bar"]) - 1e-12
        high = np.maximum(g_hat, prior["gamma_bar"]) + 1e-12
        assert np.all((g_star >= low) & (g_star <= high))
        assert np.any(np.abs(g_star - g_hat) > 1e-3)
        # fixed point of the posterior equations
        expected_gamma = (n * prior["tau2"] * g_hat + d_star * prior["gamma_bar"]) / (n * prior["tau2"] + d_star)
        expected_delta = (prior["theta"] + 0.5 * ((n - 1) * d_hat + n * (g_hat - g_star) ** 2)) / (
            n / 2 + prior["lambda"] - 1
        )
        np.testing.assert_allclose(g_star, expected_gamma, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(d_star, expected_delta, rtol=1e-6)
        assert result.iterations[name] >= 1


def test_combat_nonparametric_removes_shifts_and_stays_close_to_parametric():
    values, labels = _shifted(seed=7)
    parametric = combat(values, labels)
    result = combat(values, labels, parametric=False)

    assert not result.parametric
    assert _batch_eps2(result.adjusted, labels) < 0.01
    gap = np.abs(result.adjusted - parametric.adjusted) / values.std(axis=0)
    assert np.median(gap) < 0.05
    assert all(prior == {} for prior in result.priors.values())


def test_combat_nonparametric_posterior_is_the_likelihood_weighted_average_of_the_other_features():
    stats = pytest.importorskip("scipy.stats")
    values, labels = _shifted(n_features=6, rows=5, feature_jitter=0.5, seed=13)
    result = combat(values, labels, parametric=False)

    z = (values - result.alpha) / result.sigma
    for i, name in enumerate(result.batches):
        in_batch = z[labels == name]
        for g in range(values.shape[1]):
            others = [h for h in range(values.shape[1]) if h != g]
            loglik = np.array(
                [
                    stats.norm.logpdf(in_batch[:, g], result.gamma_hat[i, h], np.sqrt(result.delta_hat[i, h])).sum()
                    for h in others
                ]
            )
            weights = np.exp(loglik - loglik.max())
            weights /= weights.sum()
            np.testing.assert_allclose(result.gamma_star[i, g], weights @ result.gamma_hat[i, others], rtol=1e-9)
            np.testing.assert_allclose(result.delta_star[i, g], weights @ result.delta_hat[i, others], rtol=1e-9)
        # a feature is never its own prior: the most extreme feature is pulled inwards
        top = int(np.argmax(result.gamma_hat[i]))
        assert result.gamma_star[i, top] < result.gamma_hat[i, top]


# ---------------------------------------------------------------------------- variants


def test_combat_mean_only_aligns_means_and_leaves_within_batch_spread():
    values, labels = _shifted(scale=1.5)
    result = combat(values, labels, mean_only=True)

    assert result.mean_only
    np.testing.assert_array_equal(result.delta_star, np.ones_like(result.delta_star))
    for b in ("B0", "B1", "B2"):
        rows = labels == b
        np.testing.assert_allclose(result.adjusted[rows].std(axis=0), values[rows].std(axis=0), rtol=1e-10)
        gap = np.abs(result.adjusted[rows].mean(axis=0) - result.adjusted.mean(axis=0)) / values.std(axis=0)
        assert gap.max() < 0.1
    assert set(next(iter(result.priors.values()))) == {"gamma_bar", "tau2"}


def test_combat_nonparametric_mean_only_leaves_within_batch_spread():
    values, labels = _shifted(scale=1.5, seed=8)
    result = combat(values, labels, parametric=False, mean_only=True)

    for b in ("B0", "B1", "B2"):
        rows = labels == b
        np.testing.assert_allclose(result.adjusted[rows].std(axis=0), values[rows].std(axis=0), rtol=1e-10)


def test_combat_ref_batch_is_returned_unchanged_and_others_align_to_it():
    values, labels = _shifted(scale=1.5)
    result = combat(values, labels, ref_batch="B1")

    ref = labels == "B1"
    np.testing.assert_array_equal(result.adjusted[ref], values[ref])
    np.testing.assert_array_equal(result.gamma_star[1], np.zeros(values.shape[1]))
    np.testing.assert_array_equal(result.delta_star[1], np.ones(values.shape[1]))
    ref_mean, ref_sd = values[ref].mean(axis=0), values[ref].std(axis=0)
    for b in ("B0", "B2"):
        rows = labels == b
        assert np.max(np.abs(result.adjusted[rows].mean(axis=0) - ref_mean) / ref_sd) < 0.1
        np.testing.assert_allclose(result.adjusted[rows].std(axis=0) / ref_sd, 1.0, atol=0.1)
    assert result.ref_batch == "B1"
    assert result.priors["B1"] == {}
    assert result.iterations["B1"] == 0


# ---------------------------------------------------------------------------- protected covariates


def test_combat_preserves_a_balanced_protected_covariate():
    values, labels, classes, effect = _class_design(balanced=True)
    result = combat(values, labels, covariates=classes)

    assert result.covariate_terms == ("predicted_class[mitotic]",)
    np.testing.assert_allclose(result.beta[0], effect, rtol=0.05)
    for b in ("B0", "B1"):
        rows = labels == b
        before = _class_difference(values, classes, rows)
        after = _class_difference(result.adjusted, classes, rows)
        np.testing.assert_allclose(after, before, rtol=0.05)
    # the batch effect itself is gone: interphase cells line up across batches
    _assert_interphase_aligned(result.adjusted, labels, classes, effect)


def test_combat_protects_an_unbalanced_covariate_that_unprotected_combat_erodes():
    values, labels, classes, effect = _class_design(balanced=False)

    protected = combat(values, labels, covariates=classes)
    unprotected = combat(values, labels)

    np.testing.assert_allclose(_class_difference(protected.adjusted, classes), effect, rtol=0.05)
    _assert_interphase_aligned(protected.adjusted, labels, classes, effect)
    # without protection the composition difference is read as batch and removed with it
    assert np.all(_class_difference(unprotected.adjusted, classes) < 0.8 * effect)


def test_combat_accepts_a_dataframe_with_nullable_values_and_a_series_batch():
    values, labels = _shifted(n_features=4, rows=50)
    frame = pd.DataFrame(values, columns=["a", "b", "c", "d"]).astype("Float64")
    frame.loc[3, "b"] = pd.NA
    result = combat(frame, pd.Series(labels, dtype="category"), covariates=pd.DataFrame({"z": np.arange(150.0)}))

    assert result.features == ("a", "b", "c", "d")
    assert np.isnan(result.adjusted[3, 1])
    assert np.isfinite(np.delete(result.adjusted.ravel(), 3 * 4 + 1)).all()
    assert set(result.to_dict()["beta"]) == {"z"}


# ---------------------------------------------------------------------------- missing and degenerate data


def test_combat_passes_non_finite_values_through_and_still_corrects_the_rest():
    values, labels = _shifted(seed=9)
    values[5, 0] = np.inf
    values[10:40, 1] = np.nan
    result = combat(values, labels)

    assert result.adjusted[5, 0] == np.inf
    assert np.isnan(result.adjusted[10:40, 1]).all()
    finite = np.isfinite(values)
    assert np.isfinite(result.adjusted[finite]).all()
    assert _batch_eps2(result.adjusted, labels) < 0.01


def test_combat_leaves_constant_features_unchanged_with_a_warning():
    values, labels = _shifted(n_features=6)
    values[:, 2] = 7.0
    result = combat(values, labels)

    np.testing.assert_array_equal(result.adjusted[:, 2], values[:, 2])
    assert result.unadjusted_features == ("feature_2",)
    assert any("feature_2" in w and "left unchanged" in w for w in result.warnings)
    assert np.isnan(result.gamma_star[:, 2]).all()
    assert _batch_eps2(np.delete(result.adjusted, 2, axis=1), labels) < 0.01
    payload = result.to_dict()
    assert payload["per_batch"]["B1"]["gamma_star"]["feature_2"] is None
    json.dumps(payload, allow_nan=False)


def test_combat_nonparametric_uses_unshrunk_estimates_for_a_batch_constant_in_every_feature():
    # Batch A is all zeros in both features (a channel that failed there), B varies: every
    # batch-A variance is zero, so the empirical prior of the other features is empty.
    values = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 5.0], [2.0, 9.0]])
    labels = np.array(["A", "A", "B", "B", "B"], dtype=object)
    result = combat(values, labels, parametric=False)

    np.testing.assert_array_equal(result.delta_hat[0], [0.0, 0.0])
    np.testing.assert_array_equal(result.gamma_star[0], result.gamma_hat[0])
    np.testing.assert_array_equal(result.delta_star[0], result.delta_hat[0])
    assert result.iterations["A"] == 0 and result.iterations["B"] == 1
    assert any("Batch 'A'" in w and "unshrunk" in w for w in result.warnings)
    assert np.isfinite(result.adjusted).all()


def test_combat_single_feature_is_adjusted_without_shrinkage():
    values, labels = _shifted(n_features=1)
    result = combat(values, labels)

    np.testing.assert_allclose(result.gamma_star, result.gamma_hat)
    np.testing.assert_allclose(result.delta_star, result.delta_hat)
    means = [result.adjusted[labels == b, 0].mean() for b in result.batches]
    np.testing.assert_allclose(means, means[0], rtol=1e-12)
    assert any("Only one adjustable feature" in w for w in result.warnings)


def test_combat_is_equivariant_to_row_order():
    values, labels = _shifted(n_features=8, rows=60, seed=12)
    order = np.random.default_rng(1).permutation(values.shape[0])
    result = combat(values, labels)
    shuffled = combat(values[order], labels[order])

    np.testing.assert_allclose(shuffled.adjusted, result.adjusted[order], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda v, b, c: (v, np.where(np.arange(len(b)) == 0, "B9", b), None), "at least 2 rows per batch"),
        (lambda v, b, c: (v, np.full(len(b), "B0", dtype=object), None), "at least two batches"),
        (lambda v, b, c: (v, np.where(np.arange(len(b)) == 0, None, b), None), "no batch label"),
        (lambda v, b, c: (v, b[:-1], None), "one batch label per row"),
        (lambda v, b, c: (v, b, pd.Series(b, name="plate")), "confounded with batch"),
        (
            lambda v, b, c: (v, b, {"laser_power": np.where(b == "B0", 3.15, np.where(b == "B1", 6.3, 25.0))}),
            "confounded with batch",
        ),
        (lambda v, b, c: (v, b, {"dose": np.full(len(b), 2.0)}), "is constant"),
        (lambda v, b, c: (v, b, {"dose": np.where(np.arange(len(b)) == 4, np.nan, c)}), "missing for 1 row"),
        (lambda v, b, c: (v, b, {"dose": c, "dose_again": 2 * c}), "linear combinations"),
        (lambda v, b, c: (v, b, np.zeros((len(b) - 1, 1))), "one covariate row per X row"),
        (lambda v, b, c: (v[:, 0], b, None), "2-D rows x features"),
    ],
)
def test_combat_refuses_unusable_inputs(mutate, message):
    values, labels = _shifted(n_features=4, rows=30)
    dose = np.random.default_rng(0).normal(size=len(labels))
    X, batch, covariates = mutate(values, labels, dose)

    with pytest.raises(ValueError, match=message):
        combat(X, batch, covariates=covariates)


def test_combat_refuses_an_unknown_reference_batch():
    values, labels = _shifted(n_features=3, rows=20)
    with pytest.raises(ValueError, match="Reference batch 'B7' is not one of the batches"):
        combat(values, labels, ref_batch="B7")


def test_combat_refuses_a_feature_missing_from_a_batch_and_names_it():
    values, labels = _shifted(n_features=3, rows=20)
    frame = pd.DataFrame(values, columns=["gpu_int_mean_C0", "cp_Contrast_C0", "volume"])
    frame.loc[labels == "B2", "cp_Contrast_C0"] = np.nan
    frame.loc[np.flatnonzero(labels == "B2")[1:], "volume"] = np.nan

    with pytest.raises(ValueError, match=r"2 feature\(s\) fall short: 'cp_Contrast_C0', 'volume'"):
        combat(frame, labels)


def test_combat_single_level_categorical_covariate_is_a_warning_not_a_term():
    values, labels = _shifted(n_features=3, rows=20)
    result = combat(values, labels, covariates=pd.Series(["interphase"] * len(labels), name="predicted_class"))

    assert result.covariate_terms == ()
    assert any("single level" in w for w in result.warnings)


def test_combat_per_batch_stats_are_keyed_by_batch_and_json_ready():
    values, labels = _shifted(n_features=5, rows=40)
    result = combat(values, labels, ref_batch="B0")
    stats = result.per_batch_stats()

    assert list(stats) == ["B0", "B1", "B2"]
    assert stats["B1"]["n"] == 40
    assert set(stats["B1"]["gamma_star"]) == set(result.features)
    assert stats["B0"]["delta_star"]["feature_0"] == 1.0
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["method"] == "combat"
    assert payload["ref_batch"] == "B0"
    assert payload["per_batch"]["B2"]["prior"]["lambda"] > 2
