"""Stage 4: leave-one-plate-out, the measurement that gates Stage 3.

Ordinary k-fold over a pooled set puts rows from every plate in every fold, so
the model has seen each plate's batch signature and the score flatters it.
Holding a whole plate out is the real deployment case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# sklearn is in requirements-ci today, but the guard is one line and the
# alternative is a collection ERROR rather than a skip if that changes.
pytest.importorskip("sklearn")

from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from bfs2.classification.cross_validation import (
    MIN_ROWS_PER_FOLD,
    batch_effect_report,
    feature_group_comparison,
    leave_one_batch_out,
    random_split_baseline,
)


def _factory():
    return DecisionTreeClassifier(random_state=0)


def _separable(n_per_plate=40, plates=("A", "B", "C"), offset=0.0, seed=0):
    """Plates where the class is learnable; `offset` shifts each plate apart."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, plate in enumerate(plates):
        shift = i * offset
        for label in (0, 1):
            values = rng.normal(10 + 5 * label + shift, 0.5, n_per_plate // 2)
            rows.append(pd.DataFrame({"dataset_id": plate, "f0": values, "y": label}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.unit
def test_features_that_travel_score_well_on_a_held_out_plate():
    frame = _separable(offset=0.0, seed=1)

    result = leave_one_batch_out(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"], _factory)

    assert result["n_batches_scored"] == 3
    assert result["mean_accuracy"] > 0.9
    assert set(result["per_batch"]) == {"A", "B", "C"}
    assert all("confusion_matrix" in r for r in result["per_batch"].values())


@pytest.mark.unit
def test_a_batch_effect_shows_up_as_a_gap_not_a_bad_baseline():
    """The whole point: random-split looks fine while LOPO collapses."""
    frame = _separable(offset=40.0, seed=2)
    X, y, batches = frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"]

    report = batch_effect_report(X, y, batches, _factory)

    assert report["random_split"]["accuracy"] > 0.9, "shuffled folds hide the plate offset"
    assert report["leave_one_plate_out"]["mean_accuracy"] < report["random_split"]["accuracy"]
    assert report["accuracy_gap"] > 0.1


@pytest.mark.unit
def test_no_gap_when_the_plates_agree():
    frame = _separable(offset=0.0, seed=3)
    X, y, batches = frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"]

    report = batch_effect_report(X, y, batches, _factory)

    assert abs(report["accuracy_gap"]) < 0.1, "features that travel need no Stage 3"


@pytest.mark.unit
def test_one_plate_cannot_be_held_out_of_itself():
    frame = _separable(plates=("A",))

    with pytest.raises(ValueError, match="at least 2 datasets"):
        leave_one_batch_out(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"], _factory)


@pytest.mark.unit
def test_a_plate_too_small_to_score_is_skipped_not_averaged_in():
    frame = _separable(plates=("A", "B"), seed=4)
    tiny = pd.DataFrame({"dataset_id": ["tiny"] * 4, "f0": [1.0, 2, 3, 4], "y": [0, 1, 0, 1]})
    frame = pd.concat([frame, tiny], ignore_index=True)

    result = leave_one_batch_out(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"], _factory)

    assert "tiny" not in result["per_batch"]
    assert "tiny" in result["skipped"]
    assert str(MIN_ROWS_PER_FOLD) in result["skipped"]["tiny"]


@pytest.mark.unit
def test_balanced_accuracy_is_reported_because_plates_differ_in_balance():
    frame = _separable(seed=5)

    result = leave_one_batch_out(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"], _factory)

    assert "mean_balanced_accuracy" in result
    assert all("balanced_accuracy" in r for r in result["per_batch"].values())


@pytest.mark.unit
def test_feature_groups_localise_which_features_fail_to_travel():
    frame = _separable(offset=40.0, seed=6)
    # A second feature carrying the class with no plate offset at all.
    rng = np.random.default_rng(7)
    frame["shape_f"] = frame["y"] * 5 + rng.normal(0, 0.5, len(frame))

    results = feature_group_comparison(
        frame,
        frame["y"].to_numpy(),
        frame["dataset_id"],
        _factory,
        {"intensity": ["f0"], "morphology": ["shape_f"]},
    )

    assert results["morphology"]["mean_accuracy"] > results["intensity"]["mean_accuracy"], (
        "this is the comparison that says feature selection may be enough"
    )


@pytest.mark.unit
def test_a_feature_group_whose_columns_are_absent_is_reported():
    frame = _separable(seed=8)

    results = feature_group_comparison(
        frame, frame["y"].to_numpy(), frame["dataset_id"], _factory, {"missing": ["not_a_column"]}
    )

    assert "error" in results["missing"], "scoring on whatever remained would be a silent wrong answer"


@pytest.mark.unit
def test_the_baseline_reduces_folds_to_fit_the_rarest_class():
    frame = _separable(seed=9)
    rare = frame[frame["y"] == 1].head(3)
    frame = pd.concat([frame[frame["y"] == 0], rare], ignore_index=True)

    baseline = random_split_baseline(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), _factory, cv_folds=5)

    assert baseline["n_folds"] == 3


@pytest.mark.unit
def test_a_single_class_holdout_is_skipped_not_scored():
    """balanced_accuracy over single-class truth is degenerate and moves the mean."""
    frame = _separable(plates=("A", "B"), seed=30)
    lopsided = pd.DataFrame({"dataset_id": ["C"] * 20, "f0": np.linspace(9, 11, 20), "y": 0})
    frame = pd.concat([frame, lopsided], ignore_index=True)

    result = leave_one_batch_out(frame[["f0"]].to_numpy(), frame["y"].to_numpy(), frame["dataset_id"], _factory)

    assert "C" not in result["per_batch"]
    assert result["skipped"]["C"] == "held-out plate has a single class"
