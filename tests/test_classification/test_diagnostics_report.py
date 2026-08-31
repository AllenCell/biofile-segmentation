"""Tests for ``bfs2.classification.diagnostics.generate_diagnostic_report``."""

from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from bfs2.classification.diagnostics import (  # noqa: E402
    ClassifierDiagnostics,
    generate_diagnostic_report,
)
from bfs2.types.results import DiagnosticReportResult  # noqa: E402


def _minimal_diagnostics() -> ClassifierDiagnostics:
    """Diagnostics with no optional plot inputs (no importances/labels/proba)."""
    return ClassifierDiagnostics(
        confusion_matrix=np.array([[2, 0], [1, 3]]),
        accuracy=0.83,
        precision={"a": 1.0, "b": 1.0},
        recall={"a": 1.0, "b": 0.75},
        f1_scores={"a": 1.0, "b": 0.86},
        class_names=["a", "b"],
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "prefix",
    [
        "../escaped",
        "..",
        ".",
        "sub/escaped",
        "sub\\escaped",
        "/tmp/escaped",
        "C:\\escaped",
        "",
    ],
)
def test_generate_diagnostic_report_rejects_prefix_outside_output_dir(tmp_path, prefix):
    """Test that a prefix which is not one filename component is rejected.

    The prefix is interpolated into every report filename, so a separator or a
    ``..`` component wrote the plots and the summary text file outside
    ``output_dir``.
    """
    output_dir = tmp_path / "report"

    with pytest.raises(ValueError, match="single filename component"):
        generate_diagnostic_report(_minimal_diagnostics(), output_dir=output_dir, prefix=prefix)

    # Nothing may be written anywhere under tmp_path, inside output_dir or out.
    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert written == [], f"report files written despite a rejected prefix: {written}"


@pytest.mark.unit
def test_generate_diagnostic_report_returns_typed_result_with_none_for_skipped_plots(tmp_path):
    """Test that the report returns a typed result, None for skipped plots."""
    output_dir = tmp_path / "report"

    result = generate_diagnostic_report(_minimal_diagnostics(), output_dir=output_dir, prefix="classifier")

    assert isinstance(result, DiagnosticReportResult), f"expected a typed result, got {type(result)!r}"
    assert result.output_dir == output_dir
    assert result.confusion_matrix_path == output_dir / "classifier_confusion_matrix.png"
    assert result.summary_path == output_dir / "classifier_summary.txt"
    assert result.confusion_matrix_path.exists()
    assert result.summary_path.exists()

    # Optional plots had no inputs, so they stay None rather than being absent.
    assert result.feature_importance_path is None
    assert result.class_distribution_path is None
    assert result.roc_curves_path is None

    # Manifests carry the serialized form, so paths must become strings and
    # skipped plots must stay present as explicit None rather than vanish.
    serialized = result.to_dict()
    assert serialized["output_dir"] == str(output_dir)
    assert serialized["confusion_matrix_path"] == str(result.confusion_matrix_path)
    assert serialized["summary_path"] == str(result.summary_path)
    assert serialized["feature_importance_path"] is None
    assert serialized["class_distribution_path"] is None
    assert serialized["roc_curves_path"] is None


@pytest.mark.unit
def test_generate_diagnostic_report_records_optional_plots_when_available(tmp_path):
    """Test that optional plot paths are populated when their inputs exist."""
    diagnostics = _minimal_diagnostics()
    diagnostics.feature_importances = np.array([0.6, 0.4])
    diagnostics.feature_names = ["f0", "f1"]
    diagnostics.y_true = np.array([0, 0, 1, 1, 1])

    result = generate_diagnostic_report(diagnostics, output_dir=tmp_path, prefix="clf")

    assert result.feature_importance_path == tmp_path / "clf_feature_importance.png"
    assert result.class_distribution_path == tmp_path / "clf_class_distribution.png"
    assert result.feature_importance_path.exists()
    assert result.class_distribution_path.exists()
    assert result.roc_curves_path is None


@pytest.mark.unit
def test_generate_diagnostic_report_writes_roc_curves_when_probabilities_available(tmp_path):
    """Test that the ROC artifact is rendered and recorded when y_proba exists.

    ``generate_diagnostic_report`` swallows any ROC rendering error and leaves
    ``roc_curves_path`` None, so a broken ROC path is indistinguishable from
    "no probabilities supplied" unless the successful path is asserted.
    """
    pytest.importorskip("sklearn")

    diagnostics = _minimal_diagnostics()
    diagnostics.y_true = np.array([0, 0, 1, 1, 1])
    diagnostics.y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]])

    result = generate_diagnostic_report(diagnostics, output_dir=tmp_path, prefix="clf")

    assert result.roc_curves_path == tmp_path / "clf_roc_curves.png"
    assert result.roc_curves_path.exists()
    assert result.to_dict()["roc_curves_path"] == str(tmp_path / "clf_roc_curves.png")
