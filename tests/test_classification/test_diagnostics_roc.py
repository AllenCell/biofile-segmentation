"""Tests for ``bfs2.classification.diagnostics.plot_roc_curves``."""

from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from bfs2.classification.diagnostics import ClassifierDiagnostics, plot_roc_curves  # noqa: E402


def _roc_labels(ax) -> list[str]:
    """Legend labels of the ROC curves, excluding the dashed chance line."""
    return [line.get_label() for line in ax.get_lines() if line.get_label() != "Random"]


def _diagnostics(y_true: np.ndarray, y_proba: np.ndarray, class_names: list[str]) -> ClassifierDiagnostics:
    n = len(class_names)
    return ClassifierDiagnostics(
        confusion_matrix=np.eye(n, dtype=int),
        accuracy=1.0,
        precision=dict.fromkeys(class_names, 1.0),
        recall=dict.fromkeys(class_names, 1.0),
        f1_scores=dict.fromkeys(class_names, 1.0),
        class_names=class_names,
        y_true=y_true,
        y_proba=y_proba,
    )


@pytest.mark.unit
def test_plot_roc_curves_binary_draws_one_curve_labelled_with_the_positive_class():
    """Test that two classes yield a single curve named for the positive class.

    ``label_binarize`` collapses two classes into one positive-class column, so
    iterating over the class names drew that one curve once per name and labelled
    a copy of the positive curve with the negative class.
    """
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]])

    fig = plot_roc_curves(_diagnostics(y_true, y_proba, ["neg", "pos"]))
    try:
        labels = _roc_labels(fig.axes[0])
    finally:
        plt.close(fig)

    assert len(labels) == 1, f"binary ROC must draw one curve, got {labels}"
    assert labels[0].startswith("pos "), f"the curve must be named for the positive class, got {labels[0]!r}"
    assert not any("neg" in label for label in labels), f"the positive curve was labelled 'neg': {labels}"


@pytest.mark.unit
def test_plot_roc_curves_multiclass_draws_one_curve_per_class():
    """Test that three classes still yield one one-vs-rest curve per class."""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_proba = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
            [0.2, 0.1, 0.7],
        ]
    )

    fig = plot_roc_curves(_diagnostics(y_true, y_proba, ["a", "b", "c"]))
    try:
        labels = _roc_labels(fig.axes[0])
    finally:
        plt.close(fig)

    assert len(labels) == 3, f"expected one curve per class, got {labels}"
    for name, label in zip(["a", "b", "c"], labels, strict=True):
        assert label.startswith(f"{name} "), f"curve {label!r} is not labelled for class {name!r}"
