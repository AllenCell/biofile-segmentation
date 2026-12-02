"""Leave-one-plate-out validation: does a pooled model travel?

Stage 4 of ``docs/plans/multi-project-training-sets.md``, and the measurement
§4 says to run *before* building any normalisation machinery.

Ordinary k-fold over a pooled set shuffles rows from every plate into every
fold, so the model sees each plate during training and the score answers a
question nobody asked. Leave-one-plate-out holds an entire plate out, which is
the real deployment case: classify a plate the model has never seen.

The gap between the two is the number that decides whether per-batch
normalisation is worth building:

* **LOPO ≈ random-split** → the features already travel. Pool them and skip
  Stage 3 entirely.
* **LOPO materially worse** → the batch effect is real, and now quantified
  rather than assumed.

:func:`feature_group_comparison` localises the cause: if morphology-only holds
up while intensity-only collapses, the cheapest fix is feature selection, not
normalisation.

Nothing here decides the threshold for "materially worse" — that is a
judgement about the experiment, and inventing a cutoff would dress it up as a
fact.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

logger = logging.getLogger(__name__)

# Below this, a held-out plate's score is noise: a plate with 3 labelled cells
# can read 0.0 or 1.0 on one cell's luck and would drag the mean around.
MIN_ROWS_PER_FOLD = 10


def leave_one_batch_out(
    X: np.ndarray,
    y: np.ndarray,
    batches,
    model_factory: Callable[[], Any],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Train on every batch but one, test on the holdout; rotate.

    Returns per-batch accuracy, balanced accuracy, confusion matrix, row
    counts and class counts, plus the means across batches and the pooled
    held-out score. Balanced accuracy is reported alongside plain accuracy
    because class balance shifts between plates — a plate that is 95%
    interphase scores 0.95 by predicting one class.

    ``pooled_accuracy`` scores every held-out prediction in one go, so each
    row counts once regardless of how big its plate is. That is the number
    :func:`batch_effect_report` compares against the random-split baseline;
    ``mean_accuracy`` weights every plate equally instead, which answers a
    different question and is not comparable with a row-weighted score.

    Batches too small to score (< ``MIN_ROWS_PER_FOLD`` rows) or holding a
    single class are skipped and listed in ``skipped``, rather than being
    folded into the mean where a coin-flip result would move it.
    """
    batches = np.asarray(batches)
    unique = list(pd.unique(batches))
    if len(unique) < 2:
        raise ValueError(
            f"Leave-one-plate-out needs at least 2 datasets; got {len(unique)} ({unique}). "
            "Pool a second project, or use ordinary cross-validation."
        )

    per_batch: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    pooled_truth: list[np.ndarray] = []
    pooled_predicted: list[np.ndarray] = []
    for holdout in unique:
        test_mask = batches == holdout
        train_mask = ~test_mask
        n_test = int(test_mask.sum())

        if n_test < MIN_ROWS_PER_FOLD:
            skipped[str(holdout)] = f"only {n_test} rows (< {MIN_ROWS_PER_FOLD})"
            continue
        if len(np.unique(y[train_mask])) < 2:
            skipped[str(holdout)] = "training split has a single class"
            continue
        if len(np.unique(y[test_mask])) < 2:
            # balanced_accuracy_score over single-class truth is degenerate —
            # it collapses to 0 or 1 on whether that one class was predicted —
            # and folding that into the mean moves it for no real reason. The
            # docstring already promised this was skipped; the code only
            # checked the training side.
            skipped[str(holdout)] = "held-out plate has a single class"
            continue

        model = model_factory()
        model.fit(X[train_mask], y[train_mask])
        predicted = model.predict(X[test_mask])
        truth = y[test_mask]

        labels = sorted(set(np.unique(truth)) | set(np.unique(predicted)))
        truth_labels, truth_counts = np.unique(truth, return_counts=True)
        per_batch[str(holdout)] = {
            "n_train": int(train_mask.sum()),
            "n_test": n_test,
            "accuracy": float(accuracy_score(truth, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
            "labels": [str(label) for label in labels],
            # The prevalence behind the accuracy: two plates with different
            # class mixes score differently on identical predictions.
            "class_counts": {str(label): int(count) for label, count in zip(truth_labels, truth_counts, strict=True)},
        }
        pooled_truth.append(np.asarray(truth))
        pooled_predicted.append(np.asarray(predicted))

    if not per_batch:
        raise ValueError(f"No dataset could be held out and scored. Reasons: {skipped}")

    accuracies = [r["accuracy"] for r in per_batch.values()]
    balanced = [r["balanced_accuracy"] for r in per_batch.values()]
    all_truth = np.concatenate(pooled_truth)
    all_predicted = np.concatenate(pooled_predicted)
    result = {
        "per_batch": per_batch,
        "skipped": skipped,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_balanced_accuracy": float(np.mean(balanced)),
        "std_balanced_accuracy": float(np.std(balanced)),
        "pooled_accuracy": float(accuracy_score(all_truth, all_predicted)),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(all_truth, all_predicted)),
        "n_rows_scored": int(all_truth.size),
        "n_batches_scored": len(per_batch),
    }
    if class_names:
        result["class_names"] = list(class_names)
    logger.info(
        f"Leave-one-plate-out over {len(per_batch)} plate(s): "
        f"accuracy {result['mean_accuracy']:.3f} ± {result['std_accuracy']:.3f}"
    )
    return result


def random_split_baseline(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], Any],
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Ordinary stratified k-fold over the pooled set — the optimistic number.

    This is the score the current training report already shows. It is the
    comparison point, not a result: every fold contains rows from every plate,
    so the model has seen each plate's batch signature during training.
    """
    folds = min(cv_folds, int(np.min(np.bincount(pd.factorize(y)[0]))))
    if folds < 2:
        raise ValueError("The rarest class has fewer than 2 members; stratified CV is not possible.")

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    predicted = cross_val_predict(model_factory(), X, y, cv=cv)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "n_folds": int(folds),
    }


def batch_effect_report(
    X: np.ndarray,
    y: np.ndarray,
    batches,
    model_factory: Callable[[], Any],
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run both and report the gap. This is the §4 measurement.

    ``accuracy_gap`` is random-split minus leave-one-plate-out, both scored
    the same way: row-weighted over the same rows. Subtracting the *mean of
    per-plate accuracies* from a row-weighted baseline mixes two weightings,
    and on plates of different size and class prevalence that alone produces
    a gap — a constant predictor that cannot learn any batch effect scored
    0.32 that way. The baseline therefore runs on the rows
    :func:`leave_one_batch_out` actually scored (a skipped plate is in
    neither number), and the held-out side is its pooled accuracy.

    Per-plate accuracies, row counts and class counts stay in
    ``leave_one_plate_out``: they are what says whether the plates differ,
    and they are not a generalization gap.

    A gap near zero means the features already travel across plates; a large
    gap means the batch effect is real and now has a number attached.

    No verdict is returned. What counts as "material" depends on how the model
    is used, and a hard-coded threshold would present a judgement as a fact.
    """
    lopo = leave_one_batch_out(X, y, batches, model_factory)
    scored = np.array([str(batch) in lopo["per_batch"] for batch in np.asarray(batches)])
    baseline = random_split_baseline(X[scored], y[scored], model_factory, cv_folds=cv_folds, random_state=random_state)
    return {
        "leave_one_plate_out": lopo,
        "random_split": baseline,
        "accuracy_gap": float(baseline["accuracy"] - lopo["pooled_accuracy"]),
        "balanced_accuracy_gap": float(baseline["balanced_accuracy"] - lopo["pooled_balanced_accuracy"]),
    }


def feature_group_comparison(
    frame: pd.DataFrame,
    y: np.ndarray,
    batches,
    model_factory: Callable[[], Any],
    feature_groups: dict[str, list[str]],
) -> dict[str, Any]:
    """Leave-one-plate-out per feature group, to localise a batch effect.

    §3 of the plan predicts morphology travels and intensity/texture does not.
    Running the groups separately turns that prediction into a measurement: if
    morphology-only holds up while intensity-only collapses, dropping the
    intensity features is a configuration change and Stage 3's normalisation
    machinery never needs to exist.

    A group whose columns are missing from ``frame`` is reported rather than
    silently scored on whatever remains.
    """
    results: dict[str, Any] = {}
    for group, columns in feature_groups.items():
        present = [c for c in columns if c in frame.columns]
        missing = [c for c in columns if c not in frame.columns]
        if not present:
            results[group] = {"error": f"none of the {len(columns)} columns are in the table"}
            continue
        try:
            results[group] = leave_one_batch_out(frame.loc[:, present].to_numpy(), y, batches, model_factory)
        except ValueError as exc:
            results[group] = {"error": str(exc)}
        if missing:
            results[group]["missing_columns"] = missing
    return results
