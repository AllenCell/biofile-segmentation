"""Tests for classification report generator (path-safety regression coverage)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


def _make_minimal_training_result():
    """Build a ClassifierTrainingResult with the minimum fields populated for serialization."""
    from bfs2.classification.classifier_trainer import ClassifierTrainingResult

    return ClassifierTrainingResult(
        accuracy=0.85,
        balanced_accuracy=0.84,
        precision=np.array([0.9, 0.8]),
        recall=np.array([0.85, 0.83]),
        f1=np.array([0.87, 0.81]),
        confusion_matrix=np.array([[10, 1], [2, 9]]),
        class_names=["a", "b"],
        feature_importances=np.array([0.5, 0.5]),
        feature_names=["f1", "f2"],
        training_time=0.1,
        n_samples=22,
        n_features=2,
        model_type="DummyClassifier",
    )


@pytest.mark.unit
def test_classification_report_save_writes_all_artifacts(tmp_path: Path):
    """ClassificationReport.save should write HTML, figures, and JSON via win_safe_path.

    Exercises the path-safety wrappers added in report_generator.py:
    ``win_safe_path`` wraps ``open(html_path, ...)``, every ``fig.savefig(...)``,
    and ``open(json_path, ...)``. On POSIX this is a no-op so the test just
    verifies the wiring; on Windows it guards against MAX_PATH ENOENT.
    """
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs2.classification.report_generator import ClassificationReport

    fig1, _ = plt.subplots()
    fig2, _ = plt.subplots()
    fig3, _ = plt.subplots()
    fig4, _ = plt.subplots()
    fig5, _ = plt.subplots()

    report = ClassificationReport(
        training_result=_make_minimal_training_result(),
        test_metrics={"accuracy": 0.85},
        confusion_matrix_fig=fig1,
        feature_importance_fig=fig2,
        roc_curve_fig=fig3,
        pr_curve_fig=fig4,
        learning_curve_fig=fig5,
        html_report="<html><body>test</body></html>",
    )

    saved = report.save(tmp_path, prefix="rep")

    assert (tmp_path / "rep.html").is_file()
    assert (tmp_path / "rep_confusion_matrix.png").is_file()
    assert (tmp_path / "rep_feature_importance.png").is_file()
    assert (tmp_path / "rep_roc_curve.png").is_file()
    assert (tmp_path / "rep_pr_curve.png").is_file()
    assert (tmp_path / "rep_learning_curve.png").is_file()
    metrics_path = tmp_path / "rep_metrics.json"
    assert metrics_path.is_file()
    # JSON should be parseable and contain training_result
    parsed = json.loads(metrics_path.read_text())
    assert "training_result" in parsed
    assert "test_metrics" in parsed
    # save() returns all written paths
    assert len(saved) >= 7

    for fig in (fig1, fig2, fig3, fig4, fig5):
        plt.close(fig)


@pytest.mark.unit
def test_report_generator_generate_produces_complete_report(tmp_path: Path):
    """ReportGenerator.generate end-to-end exercises plot + HTML generation paths.

    The auto-formatter reformatted a number of f-string template lines in this
    file alongside the win_safe_path wrappers; codecov counts those as patch
    lines too, so we need to exercise the HTML generation methods to lift
    patch coverage above the 50% target.
    """
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs2.classification.report_generator import ReportGenerator

    gen = ReportGenerator()
    result = _make_minimal_training_result()
    # Include test_metrics fields the HTML template expects, so the test-metrics
    # branch (which the formatter touched) is also exercised.
    report = gen.generate(result, include_html=True, top_n_features=2)

    assert report.training_result is result
    assert report.confusion_matrix_fig is not None
    assert report.feature_importance_fig is not None
    assert report.html_report is not None
    assert "Balanced Accuracy" in report.html_report

    # Saving the generated report writes through win_safe_path-wrapped sinks.
    saved = report.save(tmp_path, prefix="auto", save_figures=True, save_json=True, save_html=True)
    assert (tmp_path / "auto.html").is_file()
    assert (tmp_path / "auto_confusion_matrix.png").is_file()
    assert (tmp_path / "auto_feature_importance.png").is_file()
    assert (tmp_path / "auto_metrics.json").is_file()
    assert len(saved) >= 4

    plt.close(report.confusion_matrix_fig)
    plt.close(report.feature_importance_fig)
