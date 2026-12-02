"""Unit tests for bfs2.analytics.batch_qc.corrections."""

from __future__ import annotations

import json
import re
import sys
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import INTENSITY_C0, INTENSITY_C1, MORPHOLOGY, make_batches

from bfs2.analytics.batch_qc import corrections, design, metrics
from bfs2.analytics.batch_qc.corrections import (
    CORRECTED_TABLE_NAME,
    PROVENANCE_NAME,
    CorrectionProvenance,
    InputFile,
    correct,
    default_corrected_dir,
    write_corrected_table,
)
from bfs2.analytics.batch_qc.types import CorrectionOutcome, SeverityRubric
from bfs2.classification.batch_normalization import (
    MIN_ROWS_FOR_BATCH_STATS,
    compute_batch_stats,
    normalize_per_batch,
)

pytestmark = pytest.mark.unit

INTENSITY = list(INTENSITY_C0 + INTENSITY_C1)


def _eps2(frame: pd.DataFrame, column: str, batch_column: str = "batch") -> float:
    labels = frame[batch_column].to_numpy()
    values = frame[column].to_numpy(dtype=float)
    return metrics.epsilon_squared(*(values[labels == b] for b in pd.unique(labels)))


def _medians(frame: pd.DataFrame, column: str, batch_column: str = "batch") -> dict[str, float]:
    return frame.groupby(batch_column, sort=False)[column].median().to_dict()


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import stats

    return float(stats.ks_2samp(a, b).statistic)


# ---------------------------------------------------------------------------- robust z


def test_correct_robust_z_removes_location_and_scale_shift():
    frame = make_batches(n_batches=3, cells_per_unit=200, shift=1.5, scale=1.5)
    assert min(_eps2(frame, c) for c in INTENSITY) >= 0.14
    outcome = correct(frame, INTENSITY, "robust_z", "batch")
    assert outcome.method == "robust_z"
    assert outcome.columns == tuple(INTENSITY)
    assert max(_eps2(outcome.frame, c) for c in INTENSITY) < 0.01
    for column in INTENSITY:
        assert all(abs(m) < 1e-9 for m in _medians(outcome.frame, column).values())


def test_correct_robust_z_wraps_normalize_per_batch_and_keeps_other_columns():
    frame = make_batches(n_batches=2, cells_per_unit=100, shift=1.0)
    outcome = correct(frame, INTENSITY, "robust_z", "batch")
    expected, stats, _ = normalize_per_batch(frame, INTENSITY, "batch")
    pd.testing.assert_frame_equal(outcome.frame, expected)
    assert outcome.per_batch_stats["B1"]["median"] == pytest.approx(stats["B1"].median)
    assert outcome.per_batch_stats["B1"]["n_rows"] == 400
    assert outcome.per_batch_stats["B1"]["n_rows_corrected"] == 400
    untouched = [c for c in frame.columns if c not in INTENSITY]
    pd.testing.assert_frame_equal(outcome.frame[untouched], frame[untouched])
    # The input is never modified.
    assert frame[INTENSITY[0]].median() > 50


def test_correct_with_duplicate_index_labels_matches_a_unique_index():
    """normalize_per_batch assigns through .loc; duplicate labels must not cross-write rows."""
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=2.0)
    duplicated = frame.set_axis(np.arange(len(frame)) % 7, axis=0)
    outcome = correct(duplicated, INTENSITY, "robust_z", "batch")
    reference = correct(frame, INTENSITY, "robust_z", "batch")
    assert list(outcome.frame.index) == list(duplicated.index)
    np.testing.assert_allclose(outcome.frame[INTENSITY].to_numpy(), reference.frame[INTENSITY].to_numpy())


def test_correct_robust_z_with_reference_batch_maps_into_reference_units():
    frame = make_batches(n_batches=3, cells_per_unit=200, shift=1.5, scale=1.5)
    outcome = correct(frame, INTENSITY, "robust_z", "batch", reference_batch="B0")
    ref_rows = frame["batch"] == "B0"
    pd.testing.assert_frame_equal(outcome.frame.loc[ref_rows, INTENSITY], frame.loc[ref_rows, INTENSITY])
    for column in INTENSITY:
        medians = _medians(outcome.frame, column)
        assert medians["B1"] == pytest.approx(medians["B0"], abs=1e-6)
        assert medians["B2"] == pytest.approx(medians["B0"], abs=1e-6)
    assert outcome.params["reference_batch"] == "B0"
    assert outcome.params["units"] == "reference batch 'B0'"


def test_correct_control_robust_z_estimates_from_control_rows_only():
    frame = make_batches(n_batches=2, cells_per_unit=200, shift=1.0)
    controls = (frame["scene_key"] == "S0").to_numpy()
    # A biological offset in the treated wells of B1 must not move B1's statistics.
    frame.loc[(frame["batch"] == "B1") & ~controls, INTENSITY] += 500.0
    outcome = correct(frame, INTENSITY, "control_robust_z", "batch", control_mask=controls)
    for batch in ("B0", "B1"):
        rows = (frame["batch"] == batch).to_numpy()
        expected = compute_batch_stats(frame[rows & controls], INTENSITY, batch)
        assert outcome.per_batch_stats[batch]["median"] == pytest.approx(expected.median)
        assert outcome.per_batch_stats[batch]["n_rows"] == int((rows & controls).sum())
        corrected_controls = outcome.frame.loc[rows & controls, INTENSITY]
        assert corrected_controls.median().abs().max() < 1e-9
    assert outcome.params["estimated_from"] == "control rows"
    assert outcome.params["n_control_rows"] == int(controls.sum())
    # The treated wells keep their offset (about 500 / sd 10 = 50 robust z).
    treated_b1 = outcome.frame.loc[(frame["batch"] == "B1").to_numpy() & ~controls, INTENSITY[0]]
    assert treated_b1.median() > 30


def test_control_robust_z_refuses_a_column_without_control_values_in_a_batch():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    controls = (frame["scene_key"] == "S0").to_numpy()
    frame.loc[(frame["batch"] == "B1").to_numpy() & controls, INTENSITY[0]] = np.nan
    with pytest.raises(ValueError, match=r"No control values.*gpu_int_mean_C0_nuclei in B1"):
        correct(frame, INTENSITY, "control_robust_z", "batch", control_mask=controls)


def test_correct_refuses_a_batch_below_min_rows():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    small = frame.drop(frame.index[(frame["batch"] == "B1").to_numpy()][MIN_ROWS_FOR_BATCH_STATS - 5 :])
    for method in ("robust_z", "ratio_median", "quantile"):
        with pytest.raises(ValueError, match=rf"fewer than {MIN_ROWS_FOR_BATCH_STATS} rows.*'B1': 25"):
            correct(small, INTENSITY, method, "batch")


def test_correct_refuses_a_batch_with_too_few_control_rows():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    in_b1 = (frame["batch"] == "B1").to_numpy()
    limit = np.where(in_b1, 10, 40)
    controls = (frame["scene_key"] == "S0").to_numpy() & (frame["object_id"].to_numpy() <= limit)
    with pytest.raises(ValueError, match=r"control rows.*'B1': 10.*Label more control cells"):
        correct(frame, INTENSITY, "ratio_control", "batch", control_mask=controls)


def test_correct_warns_when_a_column_has_few_values_in_a_batch():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    b1 = (frame["batch"] == "B1").to_numpy()
    frame.loc[np.flatnonzero(b1)[10:], INTENSITY[0]] = np.nan
    outcome = correct(frame, INTENSITY, "robust_z", "batch")
    assert outcome.warnings == (f"{INTENSITY[0]} in B1: estimated from 10 values",)


# ---------------------------------------------------------------------------- ratio


def test_correct_ratio_median_removes_a_multiplicative_gain():
    frame = make_batches(n_batches=3, cells_per_unit=200, gain=2.0)
    before = _medians(frame, INTENSITY[0])
    assert before["B2"] / before["B0"] == pytest.approx(4.0, rel=0.05)
    outcome = correct(frame, INTENSITY, "ratio_median", "batch")
    for column in INTENSITY:
        assert _medians(outcome.frame, column) == pytest.approx({"B0": 1.0, "B1": 1.0, "B2": 1.0})
        assert _eps2(outcome.frame, column) < 0.01
    assert outcome.per_batch_stats["B2"]["median"][INTENSITY[0]] == pytest.approx(before["B2"])
    assert outcome.params["target"] == "1 (ratio to batch median)"


def test_correct_ratio_median_to_a_reference_keeps_its_units():
    frame = make_batches(n_batches=2, cells_per_unit=200, gain=2.0)
    outcome = correct(frame, INTENSITY, "ratio_median", "batch", reference_batch="B0")
    ref_rows = (frame["batch"] == "B0").to_numpy()
    pd.testing.assert_frame_equal(outcome.frame.loc[ref_rows, INTENSITY], frame.loc[ref_rows, INTENSITY])
    medians = _medians(outcome.frame, INTENSITY[0])
    assert medians["B1"] == pytest.approx(medians["B0"])
    assert outcome.per_batch_stats["B1"]["factor"][INTENSITY[0]] == pytest.approx(0.5, rel=0.05)
    assert outcome.per_batch_stats["B0"]["factor"] == {}


def test_correct_ratio_control_divides_by_the_control_median():
    frame = make_batches(n_batches=2, cells_per_unit=200, gain=1.5)
    controls = (frame["scene_key"] == "S1").to_numpy()
    outcome = correct(frame, INTENSITY, "ratio_control", "batch", control_mask=controls)
    for batch in ("B0", "B1"):
        rows = (frame["batch"] == batch).to_numpy()
        expected = frame.loc[rows & controls, INTENSITY[0]].median()
        assert outcome.per_batch_stats[batch]["median"][INTENSITY[0]] == pytest.approx(expected)
        assert outcome.frame.loc[rows & controls, INTENSITY[0]].median() == pytest.approx(1.0)
    assert outcome.params["estimated_from"] == "control rows"


def test_correct_ratio_refuses_a_non_positive_median():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    frame[INTENSITY[0]] -= 1000.0
    with pytest.raises(ValueError, match=r"not positive.*gpu_int_mean_C0_nuclei in B0.*robust_z"):
        correct(frame, INTENSITY, "ratio_median", "batch")


# ---------------------------------------------------------------------------- quantile


def test_correct_quantile_aligns_distributions_of_different_shape():
    frame = make_batches(n_batches=2, cells_per_unit=200, shape=True, shift=1.0)
    column = INTENSITY[0]
    b0 = (frame["batch"] == "B0").to_numpy()
    assert _ks(frame.loc[b0, column].to_numpy(), frame.loc[~b0, column].to_numpy()) > 0.3
    outcome = correct(frame, INTENSITY, "quantile", "batch")
    corrected = outcome.frame[column].to_numpy()
    assert _ks(corrected[b0], corrected[~b0]) < 0.02
    assert outcome.params["target"].startswith("pooled")


def test_correct_quantile_to_a_reference_leaves_the_reference_unchanged():
    frame = make_batches(n_batches=3, cells_per_unit=200, shift=1.0, scale=2.0)
    frame.loc[3, INTENSITY[0]] = np.nan
    outcome = correct(frame, INTENSITY, "quantile", "batch", reference_batch="B1")
    ref_rows = (frame["batch"] == "B1").to_numpy()
    pd.testing.assert_frame_equal(outcome.frame.loc[ref_rows, INTENSITY], frame.loc[ref_rows, INTENSITY])
    for column in INTENSITY:
        values = outcome.frame[column].to_numpy()
        for other in ("B0", "B2"):
            rows = (frame["batch"] == other).to_numpy()
            assert _ks(values[rows & np.isfinite(values)], values[ref_rows]) < 0.02
    assert np.isnan(outcome.frame.loc[3, INTENSITY[0]])


def test_correct_quantile_leaves_a_batch_identical_to_its_target_unchanged():
    # Two identical batches, 2999 zeros and one 1000: mapping B onto reference A must keep B as it is.
    # The midpoint grid (rank - 0.5) / n read on the linear quantile grid mapped the 1000 to ~500.
    values = np.zeros(3000)
    values[-1] = 1000.0
    frame = pd.DataFrame({"batch": ["A"] * 3000 + ["B"] * 3000, INTENSITY[0]: np.concatenate([values, values])})
    b_rows = (frame["batch"] == "B").to_numpy()
    for reference in ("A", None):
        outcome = correct(frame, [INTENSITY[0]], "quantile", "batch", reference_batch=reference)
        np.testing.assert_array_equal(outcome.frame.loc[b_rows, INTENSITY[0]].to_numpy(), values)
    assert outcome.params["ranks"] == "average ranks, probability (rank - 1) / (n - 1), linear interpolation"


def test_correct_quantile_maps_a_single_finite_value_to_the_target_median():
    n = MIN_ROWS_FOR_BATCH_STATS
    b_values = np.full(n, np.nan)
    b_values[0] = 50.0
    frame = pd.DataFrame({"batch": ["A"] * n + ["B"] * n, INTENSITY[0]: np.concatenate([np.arange(n), b_values])})
    outcome = correct(frame, [INTENSITY[0]], "quantile", "batch", reference_batch="A")
    corrected = outcome.frame[INTENSITY[0]].to_numpy()
    assert corrected[n] == np.median(np.arange(n)) and np.isnan(corrected[n + 1 :]).all()
    assert any("estimated from 1 values" in w for w in outcome.warnings)


def test_correct_quantile_maps_ties_to_one_value():
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=1.0)
    b1 = np.flatnonzero((frame["batch"] == "B1").to_numpy())
    frame.loc[b1[:5], INTENSITY[0]] = 123.0
    outcome = correct(frame, INTENSITY, "quantile", "batch")
    assert outcome.frame.loc[b1[:5], INTENSITY[0]].nunique() == 1


# ---------------------------------------------------------------------------- bridge residual (the acceptance check)


def test_robust_z_brings_the_bridge_residual_below_none():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=200, shift=1.0, bridge=True, unit_sd=0.5)
    groups = {"intensity:C0": list(INTENSITY_C0)}
    info = design.detect_design(frame, "batch")
    before = design.bridge_residuals(frame, groups, "batch", info.bridges)
    assert min(b.eps2_median for b in before) >= 0.06
    outcome = correct(frame, list(INTENSITY_C0), "robust_z", "batch")
    after = design.bridge_residuals(outcome.frame, groups, "batch", info.bridges)
    assert max(b.eps2_median for b in after) < 0.01


# ---------------------------------------------------------------------------- combat (delegated)


def _fake_combat(monkeypatch, calls: list, *, bad_shape: bool = False):
    def combat(x, batch, covariates=None, parametric=True, mean_only=False, ref_batch=None):
        calls.append(
            {
                "x": x,
                "batch": batch,
                "covariates": covariates,
                "parametric": parametric,
                "mean_only": mean_only,
                "ref_batch": ref_batch,
            }
        )
        adjusted = x.copy()
        for label in np.unique(batch):
            rows = batch == label
            adjusted[rows] = x[rows] - x[rows].mean(axis=0) + x.mean(axis=0)
        if bad_shape:
            adjusted = adjusted.T
        fit = {"gamma": np.array([[1.0, np.nan]]), "delta": {"B0": 1.0}}
        # Shaped like the real CombatResult: the matrix plus a to_dict() provenance without it.
        return types.SimpleNamespace(adjusted=adjusted, to_dict=lambda: fit)

    module = types.ModuleType("bfs2.analytics.batch_qc.combat")
    module.combat = combat
    monkeypatch.setitem(sys.modules, "bfs2.analytics.batch_qc.combat", module)


def test_correct_combat_delegates_to_the_combat_module(monkeypatch):
    calls: list = []
    _fake_combat(monkeypatch, calls)
    frame = make_batches(n_batches=3, cells_per_unit=50, shift=1.0)
    outcome = correct(
        frame,
        INTENSITY,
        "combat",
        "batch",
        covariates=("predicted_class",),
        reference_batch="B1",
        parametric=False,
        mean_only=True,
    )
    (call,) = calls
    assert call["x"].shape == (len(frame), len(INTENSITY))
    assert list(call["batch"]) == list(frame["batch"])
    assert list(call["covariates"].columns) == ["predicted_class"]
    assert (call["parametric"], call["mean_only"], call["ref_batch"]) == (False, True, "B1")
    for column in INTENSITY:
        medians = outcome.frame.groupby("batch")[column].mean()
        assert medians.max() - medians.min() < 1e-9
    assert outcome.params["fit"] == {"gamma": [[1.0, None]], "delta": {"B0": 1.0}}
    assert outcome.params["covariates"] == ["predicted_class"]
    json.dumps(outcome.to_dict(), allow_nan=False)


def test_correct_combat_checks_the_adjusted_shape(monkeypatch):
    calls: list = []
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=1.0)
    _fake_combat(monkeypatch, calls, bad_shape=True)
    with pytest.raises(ValueError, match=r"combat returned shape"):
        correct(frame, INTENSITY, "combat", "batch")


def test_correct_combat_runs_the_real_combat_module():
    # Regression: correct() treated combat()'s CombatResult as an array, so every ComBat
    # candidate raised (float() of a CombatResult) and batch QC dropped it silently.
    frame = make_batches(n_batches=3, cells_per_unit=50, shift=1.0)
    outcome = correct(frame, INTENSITY, "combat", "batch")
    for column in INTENSITY:
        # Empirical-Bayes shrinkage pulls the batch means together but not to exact equality.
        before = frame.groupby("batch")[column].mean()
        after = outcome.frame.groupby("batch")[column].mean()
        assert after.max() - after.min() < 0.1 * (before.max() - before.min())
    fit = outcome.params["fit"]
    assert fit["method"] == "combat"
    assert sorted(fit["batches"]) == sorted(frame["batch"].unique())
    assert "adjusted" not in fit
    json.dumps(outcome.to_dict(), allow_nan=False)


def test_correct_combat_refuses_missing_values(monkeypatch):
    _fake_combat(monkeypatch, [])
    frame = make_batches(n_batches=2, cells_per_unit=50)
    frame.loc[0, INTENSITY[1]] = np.nan
    with pytest.raises(ValueError, match=r"combat needs a value in every row.*cp_Intensity_MedianIntensity_C0_nuclei"):
        correct(frame, INTENSITY, "combat", "batch")
    frame = make_batches(n_batches=2, cells_per_unit=50)
    frame["Metadata_Treatment"] = None
    with pytest.raises(ValueError, match=r"protected covariate.*Metadata_Treatment"):
        correct(frame, INTENSITY, "combat", "batch", covariates=["Metadata_Treatment"])
    with pytest.raises(KeyError, match=r"Covariate columns not in the table"):
        correct(frame, INTENSITY, "combat", "batch", covariates=["nope"])


# ---------------------------------------------------------------------------- sphering and harmony


def test_correct_sphering_whitens_the_control_rows_with_the_vendored_spherize():
    from bfs2.profiling.vendored.postprocess import spherize

    frame = make_batches(n_batches=2, cells_per_unit=100, shift=1.0)
    controls = (frame["scene_key"] == "S0").to_numpy()
    columns = list(INTENSITY_C0)
    outcome = correct(frame, columns, "sphering", "batch", control_mask=controls, sphering_epsilon=1e-9)
    whitened = outcome.frame.loc[controls, columns].to_numpy()
    np.testing.assert_allclose(np.cov(whitened, rowvar=False), np.eye(len(columns)), atol=1e-6)
    expected = spherize(frame, frame[controls], columns, "ZCA", 1e-9)
    np.testing.assert_allclose(outcome.frame[columns].to_numpy(), expected[columns].to_numpy())
    assert outcome.per_batch_stats["B1"]["n_reference_rows"] == 100
    assert outcome.params["n_reference_rows"] == 200


def test_correct_sphering_needs_more_control_rows_than_columns():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    controls = (frame["object_id"] <= 1).to_numpy() & (frame["scene_key"] == "S0").to_numpy()
    with pytest.raises(ValueError, match=r"more control rows than columns.*: 2 control rows, 5 columns"):
        correct(frame, INTENSITY, "sphering", "batch", control_mask=controls)


def test_correct_harmony_names_the_gpl_extra_when_harmonypy_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "harmonypy", None)
    frame = make_batches(n_batches=2, cells_per_unit=50)
    with pytest.raises(ImportError, match=r"GPL-3\.0.*pip install 'bfs2\[harmony\]'"):
        correct(frame, INTENSITY, "harmony", "batch")


def test_correct_harmony_rotates_corrected_scores_back_onto_the_feature_axes(monkeypatch):
    calls: list = []

    def run_harmony(data, meta, vars_use, random_state=0, verbose=True):
        calls.append((data.shape, list(meta.columns), vars_use, random_state, verbose))
        labels = meta[vars_use[0]].to_numpy()
        corrected = data.copy()
        for label in np.unique(labels):
            rows = labels == label
            corrected[rows] -= data[rows].mean(axis=0)
        # harmonypy returns Z_corr as (components, cells).
        return types.SimpleNamespace(Z_corr=corrected.T)

    monkeypatch.setitem(sys.modules, "harmonypy", types.SimpleNamespace(run_harmony=run_harmony))
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=1.0)
    outcome = correct(frame, INTENSITY, "harmony", "batch", seed=7)
    assert calls == [((len(frame), len(INTENSITY)), ["batch"], ["batch"], 7, False)]
    x = frame[INTENSITY].to_numpy()
    batch = frame["batch"].to_numpy()
    expected = x.copy()
    for label in ("B0", "B1"):
        expected[batch == label] = x[batch == label] - x[batch == label].mean(axis=0) + x.mean(axis=0)
    np.testing.assert_allclose(outcome.frame[INTENSITY].to_numpy(), expected, atol=1e-8)
    assert outcome.params["n_components"] == len(INTENSITY)


# ---------------------------------------------------------------------------- argument validation


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"method": "zscore"}, ValueError, r"method='zscore'.*Expected one of: robust_z"),
        ({"columns": []}, ValueError, r"No columns to correct"),
        ({"columns": ["missing"]}, KeyError, r"Columns not in the table: missing"),
        ({"columns": ["predicted_class"]}, ValueError, r"Only numeric.*predicted_class"),
        ({"columns": ["batch"]}, ValueError, r"cannot also be a column to correct"),
        ({"batch_column": "Metadata_Plate"}, KeyError, r"Batch column 'Metadata_Plate'"),
        ({"reference_batch": "B9"}, ValueError, r"Reference batch 'B9' is not one of the batches"),
        ({"covariates": ("predicted_class",)}, ValueError, r"cannot protect covariates.*only combat"),
        ({"control_mask": np.ones(300, dtype=bool)}, ValueError, r"does not use control rows"),
        ({"method": "control_robust_z"}, ValueError, r"pass control_mask"),
        ({"method": "control_robust_z", "control_mask": np.ones(5, dtype=bool)}, ValueError, r"one entry per row"),
        ({"method": "control_robust_z", "control_mask": np.ones(300)}, ValueError, r"must be boolean"),
        (
            {"method": "sphering", "control_mask": np.ones(300, dtype=bool), "reference_batch": "B0"},
            ValueError,
            r"no reference batch",
        ),
    ],
)
def test_correct_rejects_invalid_arguments(kwargs, error, match):
    frame = make_batches(n_batches=2, units_per_batch=3, cells_per_unit=50)
    call = {"columns": INTENSITY, "method": "robust_z", "batch_column": "batch", **kwargs}
    columns, method, batch_column = call.pop("columns"), call.pop("method"), call.pop("batch_column")
    with pytest.raises(error, match=match):
        correct(frame, columns, method, batch_column, **call)


def test_correct_refuses_rows_without_a_batch_and_a_single_batch():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    frame.loc[[0, 1], "batch"] = None
    with pytest.raises(ValueError, match=r"2 rows have no 'batch' value"):
        correct(frame, INTENSITY, "robust_z", "batch")
    single = make_batches(n_batches=1, cells_per_unit=50)
    with pytest.raises(ValueError, match=r"at least two batches.*\['B0'\]"):
        correct(single, INTENSITY, "robust_z", "batch")


def test_outcome_serializes_without_the_frame_and_round_trips():
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=1.0)
    outcome = correct(frame, INTENSITY + list(MORPHOLOGY), "robust_z", "batch")
    data = json.loads(json.dumps(outcome.to_dict(), allow_nan=False))
    assert "frame" not in data
    restored = CorrectionOutcome.from_dict(data)
    assert restored.frame is None
    assert restored.to_dict() == outcome.to_dict()


# ---------------------------------------------------------------------------- writer


@pytest.fixture
def outcome() -> CorrectionOutcome:
    frame = make_batches(n_batches=2, cells_per_unit=50, shift=1.0)
    frame["dataset_id"] = frame["batch"]
    frame["scene_id"] = frame["scene_key"]
    frame["timepoint"] = 0
    return correct(frame, INTENSITY, "robust_z", "batch")


def test_default_corrected_dir_is_timestamped_under_batch_corrected(tmp_path):
    path = default_corrected_dir(tmp_path, "robust_z", now=datetime(2026, 11, 12, 13, 4, 5))
    assert path == tmp_path / "batch_corrected" / "20261112_130405_robust_z"


def test_write_corrected_table_writes_parquet_and_provenance(tmp_path, outcome):
    pytest.importorskip("pyarrow")
    source = tmp_path / "project" / "features" / "features.csv"
    source.parent.mkdir(parents=True)
    source.write_text("a\n1\n", encoding="utf-8")
    inputs = (InputFile.from_path(source, chain="BROffsetCorrected_Crop", dataset_id="L3.15"),)
    provenance = CorrectionProvenance(
        inputs=inputs,
        batch_columns=("Metadata_Instrument", "Metadata_AcquisitionDate"),
        metrics_before={"intensity:C0": {"bridge_residual": 0.3, "skill": np.float64(np.nan)}},
        metrics_after={"intensity:C0": {"bridge_residual": np.array([0.004])}},
        rubric=SeverityRubric(eps2=(0.02, 0.06, 0.14)),
        notes=("laser set",),
    )
    out_dir = default_corrected_dir(tmp_path / "home", "robust_z")
    table_path = write_corrected_table(
        outcome, ("dataset_id", "scene_id", "timepoint", "object_id"), out_dir, provenance
    )

    assert table_path == out_dir / CORRECTED_TABLE_NAME
    table = pd.read_parquet(table_path)
    assert list(table.columns[:4]) == ["dataset_id", "scene_id", "timepoint", "object_id"]
    assert set(table.columns) == set(outcome.frame.columns)
    np.testing.assert_allclose(table[INTENSITY].to_numpy(), outcome.frame[INTENSITY].to_numpy())

    record = json.loads((out_dir / PROVENANCE_NAME).read_text(encoding="utf-8"))
    assert record["output"]["n_rows"] == len(outcome.frame)
    assert record["output"]["corrected_columns"] == INTENSITY
    assert record["correction"]["method"] == "robust_z"
    assert record["correction"]["per_batch_stats"]["B1"]["median"][INTENSITY[0]] == pytest.approx(
        outcome.per_batch_stats["B1"]["median"][INTENSITY[0]]
    )
    assert record["inputs"][0]["mtime_ns"] == source.stat().st_mtime_ns
    assert record["inputs"][0]["size"] == source.stat().st_size
    assert record["inputs"][0]["chain"] == "BROffsetCorrected_Crop"
    assert record["metrics_before"]["intensity:C0"]["skill"] is None
    assert record["metrics_after"]["intensity:C0"]["bridge_residual"] == [0.004]
    assert record["bfs2_version"]
    assert set(record["git"]) == {"commit", "branch", "dirty"}
    restored = CorrectionProvenance.from_dict({k: record[k] for k in CorrectionProvenance.__dataclass_fields__})
    assert restored.inputs == inputs
    assert restored.rubric == provenance.rubric
    assert restored.batch_columns == provenance.batch_columns
    # The source table is untouched.
    assert source.read_text(encoding="utf-8") == "a\n1\n"


def test_write_corrected_table_refuses_an_existing_directory(tmp_path, outcome):
    out_dir = tmp_path / "home" / "batch_corrected" / "run"
    out_dir.mkdir(parents=True)
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"never overwritten"):
        write_corrected_table(outcome, ("object_id",), out_dir)
    assert [p.name for p in out_dir.iterdir()] == ["keep.txt"]


def test_write_corrected_table_refuses_a_features_directory(tmp_path, outcome):
    for target in (tmp_path / "project" / "features" / "corrected", tmp_path / "project" / "Features"):
        with pytest.raises(ValueError, match=r"under a 'features' directory"):
            write_corrected_table(outcome, ("object_id",), target)
        assert not target.exists()


def test_write_corrected_table_needs_the_frame_and_the_id_columns(tmp_path, outcome):
    restored = CorrectionOutcome.from_dict(outcome.to_dict())
    with pytest.raises(ValueError, match=r"has no frame"):
        write_corrected_table(restored, ("object_id",), tmp_path / "a")
    with pytest.raises(KeyError, match=r"Id columns \['track_id'\]"):
        write_corrected_table(outcome, ("object_id", "track_id"), tmp_path / "b")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_write_corrected_table_removes_its_directory_when_writing_fails(tmp_path, outcome, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    out_dir = tmp_path / "home" / "run"
    with pytest.raises(OSError, match="disk full"):
        write_corrected_table(outcome, ("object_id",), out_dir)
    assert not out_dir.exists()


def test_input_file_from_path_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"does not exist"):
        InputFile.from_path(tmp_path / "missing.csv")


def test_method_tables_are_consistent():
    assert set(corrections.CONTROL_METHODS) <= set(corrections.CORRECTION_METHODS)
    assert set(corrections.REFERENCE_METHODS) <= set(corrections.CORRECTION_METHODS)


def test_module_docstring_names_the_methods_that_refuse_a_small_batch():
    frame = make_batches(n_batches=2, cells_per_unit=50)
    small = frame.drop(frame.index[(frame["batch"] == "B1").to_numpy()][MIN_ROWS_FOR_BATCH_STATS - 5 :])
    controls = np.ones(len(small), dtype=bool)
    refusing = set()
    for method in corrections.CORRECTION_METHODS:
        if method == "harmony":  # GPL opt-in; it calls no batch-size check either
            continue
        mask = controls if method in corrections.CONTROL_METHODS else None
        try:
            correct(small, list(INTENSITY_C0), method, "batch", control_mask=mask)
        except ValueError as exc:
            if f"fewer than {MIN_ROWS_FOR_BATCH_STATS}" in str(exc):
                refusing.add(method)
    assert refusing == {"robust_z", "control_robust_z", "ratio_median", "ratio_control", "quantile"}

    def named(text: str) -> set[str]:
        return {m for m in corrections.CORRECTION_METHODS if re.search(rf"\b{m}\b", text)}

    doc = " ".join((corrections.__doc__ or "").split())
    claim = doc[doc.index("refuse a batch too small") : doc.index("take smaller batches")]
    refuse, take = claim.rsplit(".", 1)
    assert named(refuse) == refusing
    assert named(take) == set(corrections.CORRECTION_METHODS) - refusing
