"""Unit tests for bfs2.analytics.batch_qc.mixing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import INTENSITY_C0, INTENSITY_C1, make_batches

pytest.importorskip("sklearn")

from bfs2.analytics.batch_qc import metrics, mixing  # noqa: E402

pytestmark = pytest.mark.unit

FEATURES = list(INTENSITY_C0 + INTENSITY_C1)


def _by_metric(stats) -> dict:
    return {s.metric: s for s in stats}


def test_well_mixed_batches_have_low_skill_and_high_ilisi():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=300, seed=1)
    stats = _by_metric(mixing.mixing_metrics(frame, FEATURES, "batch", group="intensity"))
    assert stats["classifier_skill"].value < 0.1
    assert stats["ilisi"].value > 0.8
    assert stats["pca_batch_r2"].value < 0.02
    assert {s.group for s in stats.values()} == {"intensity"}


def test_separated_batches_have_high_skill_and_low_ilisi():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=300, shift=3.0, seed=1)
    stats = _by_metric(mixing.mixing_metrics(frame, FEATURES, "batch"))
    assert stats["classifier_skill"].value > 0.6
    assert stats["ilisi"].value < 0.3
    assert stats["pca_batch_r2"].value > 0.5


@pytest.mark.parametrize("n_batches", [2, 4])
def test_classifier_skill_is_chance_rescaled(n_batches):
    noise = make_batches(n_batches=n_batches, units_per_batch=2, cells_per_unit=300, seed=2)
    separated = make_batches(n_batches=n_batches, units_per_batch=2, cells_per_unit=300, shift=8.0, seed=2)
    at_chance = mixing.batch_classifier_skill(noise, FEATURES, "batch")
    perfect = mixing.batch_classifier_skill(separated, FEATURES, "batch")
    assert abs(at_chance.value) < 0.1
    assert perfect.value > 0.95
    assert at_chance.details["chance"] == pytest.approx(1 / n_batches)
    assert at_chance.details["balanced_accuracy"] == pytest.approx(
        at_chance.value * (1 - 1 / n_batches) + 1 / n_batches
    )


def test_fewer_features_than_requested_components_is_handled():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=200, shift=2.0, seed=3)
    stats = _by_metric(mixing.mixing_metrics(frame, list(INTENSITY_C1), "batch", n_pcs=10))
    assert stats["pca_batch_r2"].details["n_components"] == 2
    assert "2 principal components" in stats["ilisi"].note
    assert stats["classifier_skill"].value > 0.6
    single = mixing.ilisi_scaled(frame, [INTENSITY_C1[0]], "batch")
    assert single.n_features == 1 and single.value is not None


def test_metrics_are_deterministic_for_a_seed_and_match_the_single_functions():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=800, shift=0.5, seed=4)
    first = _by_metric(mixing.mixing_metrics(frame, FEATURES, "batch", seed=7))
    again = _by_metric(mixing.mixing_metrics(frame, FEATURES, "batch", seed=7))
    for metric in ("pca_batch_r2", "ilisi", "classifier_skill"):
        assert first[metric].value == again[metric].value
        assert first[metric].n_cells == 3 * 1500  # capped per batch
    assert mixing.pca_batch_variance(frame, FEATURES, "batch", seed=7).value == first["pca_batch_r2"].value
    assert mixing.ilisi_scaled(frame, FEATURES, "batch", seed=7).value == first["ilisi"].value
    assert mixing.batch_classifier_skill(frame, FEATURES, "batch", seed=7).value == first["classifier_skill"].value


def test_robust_pooled_z_imputes_and_survives_degenerate_scales():
    values = np.array(
        [
            [1.0, 0.0, 5.0, 1.0],
            [2.0, 0.0, 5.0, 2.0],
            [3.0, 0.0, 5.0, np.nan],
            [4.0, 0.0, 5.0, 4.0],
            [1000.0, 10.0, 5.0, 3.0],
        ]
    )
    z = mixing.robust_pooled_z(values)
    assert np.isfinite(z).all()
    assert z[:, 2].tolist() == [0.0] * 5  # constant column -> 0, not NaN
    assert z[4, 0] == mixing.CLIP_Z  # clipped
    assert z[4, 1] == pytest.approx(10.0 / np.std(values[:, 1]))  # zero MAD -> SD
    assert z[2, 3] == 0.0  # NaN imputed with the median
    with pytest.raises(ValueError, match="2-D"):
        mixing.robust_pooled_z(np.ones(3))


def test_silhouette_profiles_on_unit_medians():
    frame = make_batches(n_batches=2, units_per_batch=8, cells_per_unit=30, shift=3.0, unit_sd=0.3, seed=5)
    profiles = metrics.unit_profiles(frame, FEATURES, "batch", "scene_key")
    separated = mixing.silhouette_profiles(profiles, FEATURES, "batch")
    assert separated.metric == "silhouette" and separated.n_cells == 16
    assert separated.value > 0.5
    mixed = make_batches(n_batches=2, units_per_batch=8, cells_per_unit=30, unit_sd=1.0, seed=5)
    flat = mixing.silhouette_profiles(metrics.unit_profiles(mixed, FEATURES, "batch", "scene_key"), FEATURES, "batch")
    assert flat.value < 0.2
    tiny = make_batches(n_batches=2, units_per_batch=1, cells_per_unit=30)
    too_few = mixing.silhouette_profiles(metrics.unit_profiles(tiny, FEATURES, "batch", "scene_key"), FEATURES, "batch")
    assert too_few.value is None and "need more units" in too_few.note


def test_classifier_skill_is_none_when_a_batch_has_one_cell():
    frame = make_batches(n_batches=2, units_per_batch=1, cells_per_unit=50)
    frame = pd.concat([frame, frame.iloc[[0]].assign(batch="B9")], ignore_index=True)
    stat = mixing.batch_classifier_skill(frame, FEATURES, "batch")
    assert stat.value is None and "cross-validation needs 2" in stat.note


def test_mixing_rejects_one_batch_empty_and_missing_columns():
    frame = make_batches(n_batches=1, units_per_batch=1, cells_per_unit=50)
    with pytest.raises(ValueError, match="at least two batches"):
        mixing.ilisi_scaled(frame, FEATURES, "batch")
    two = make_batches(n_batches=2, units_per_batch=1, cells_per_unit=50)
    with pytest.raises(ValueError, match="at least one feature"):
        mixing.pca_batch_variance(two, [], "batch")
    with pytest.raises(KeyError, match="not_there"):
        mixing.pca_batch_variance(two, ["not_there"], "batch")
