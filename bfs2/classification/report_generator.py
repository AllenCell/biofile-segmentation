"""
Diagnostic report generator for classifier evaluation.

This module generates comprehensive classification reports including:
- Confusion matrix visualization
- Per-class precision, recall, F1 scores
- Feature importance analysis
- Cross-validation results
- ROC curves (binary classification)
- Learning curves

Inspired by CellProfiler Analyst's classifier performance reporting.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Import for type hints
from ..utils.path_utils import win_safe_path
from .classifier_trainer import ClassifierTrainingResult

logger = logging.getLogger(__name__)


@dataclass
class ClassificationReport:
    """
    Complete classification report with all metrics and visualizations.

    Attributes
    ----------
    training_result : ClassifierTrainingResult
        Training results from classifier
    test_metrics : dict, optional
        Metrics from test set evaluation
    confusion_matrix_fig : Any, optional
        Confusion matrix figure (matplotlib)
    feature_importance_fig : Any, optional
        Feature importance figure
    roc_curve_fig : Any, optional
        ROC curve figure (binary classification)
    learning_curve_fig : Any, optional
        Learning curve figure
    leaf_comparison : pd.DataFrame, optional
        Held-out score per ``min_samples_leaf`` (``compare_min_samples_leaf``)
    html_report : str, optional
        Generated HTML report
    """

    training_result: ClassifierTrainingResult
    test_metrics: dict[str, Any] | None = None
    confusion_matrix_fig: Any = None
    feature_importance_fig: Any = None
    roc_curve_fig: Any = None
    learning_curve_fig: Any = None
    pr_curve_fig: Any = None
    leaf_comparison: pd.DataFrame | None = None
    html_report: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def save(
        self,
        output_dir: str | Path,
        prefix: str = "classification_report",
        save_html: bool = True,
        save_figures: bool = True,
        save_json: bool = True,
    ) -> list[Path]:
        """
        Save report to files.

        Parameters
        ----------
        output_dir : str or Path
            Output directory
        prefix : str
            Filename prefix
        save_html : bool
            Save HTML report
        save_figures : bool
            Save figure images
        save_json : bool
            Save JSON metrics

        Returns
        -------
        list[Path]
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_files = []

        # Save HTML report
        if save_html and self.html_report:
            html_path = output_dir / f"{prefix}.html"
            with open(win_safe_path(html_path), "w") as f:
                f.write(self.html_report)
            saved_files.append(html_path)
            logger.info(f"Saved HTML report: {html_path}")

        # Save figures
        if save_figures:
            if self.confusion_matrix_fig is not None:
                fig_path = output_dir / f"{prefix}_confusion_matrix.png"
                self.confusion_matrix_fig.savefig(win_safe_path(fig_path), dpi=150, bbox_inches="tight")
                saved_files.append(fig_path)

            if self.feature_importance_fig is not None:
                fig_path = output_dir / f"{prefix}_feature_importance.png"
                self.feature_importance_fig.savefig(win_safe_path(fig_path), dpi=150, bbox_inches="tight")
                saved_files.append(fig_path)

            if self.roc_curve_fig is not None:
                fig_path = output_dir / f"{prefix}_roc_curve.png"
                self.roc_curve_fig.savefig(win_safe_path(fig_path), dpi=150, bbox_inches="tight")
                saved_files.append(fig_path)

            if self.pr_curve_fig is not None:
                fig_path = output_dir / f"{prefix}_pr_curve.png"
                self.pr_curve_fig.savefig(win_safe_path(fig_path), dpi=150, bbox_inches="tight")
                saved_files.append(fig_path)

            if self.learning_curve_fig is not None:
                fig_path = output_dir / f"{prefix}_learning_curve.png"
                self.learning_curve_fig.savefig(win_safe_path(fig_path), dpi=150, bbox_inches="tight")
                saved_files.append(fig_path)

        # Full ranked importance table, so it does not have to be exported from the GUI. The
        # figure and report summary stop at the top rows; the table lists every feature.
        importances = self.training_result.feature_importances
        csv_path = output_dir / f"{prefix}_feature_importance.csv"
        if importances is None:
            # A CSV from an earlier save with this prefix would read as this model's ranking.
            Path(win_safe_path(csv_path)).unlink(missing_ok=True)
        else:
            table = pd.DataFrame(
                {"feature": self.training_result.feature_names, "importance": np.asarray(importances)}
            ).sort_values("importance", ascending=False)
            table.insert(0, "rank", np.arange(1, len(table) + 1))
            table.to_csv(win_safe_path(csv_path), index=False)
            saved_files.append(csv_path)

        if self.leaf_comparison is not None:
            leaf_path = output_dir / f"{prefix}_leaf_comparison.csv"
            self.leaf_comparison.to_csv(win_safe_path(leaf_path), index=False)
            saved_files.append(leaf_path)

        # Save JSON metrics
        if save_json:
            json_path = output_dir / f"{prefix}_metrics.json"
            metrics = {
                "training_result": self.training_result.to_dict(),
                "test_metrics": self.test_metrics,
                "timestamp": self.timestamp,
            }
            with open(win_safe_path(json_path), "w") as f:
                json.dump(metrics, f, indent=2)
            saved_files.append(json_path)
            logger.info(f"Saved JSON metrics: {json_path}")

        return saved_files


class ReportGenerator:
    """
    Generator for classification diagnostic reports.

    Creates comprehensive reports with metrics visualizations, suitable for
    evaluating classifier performance and understanding feature contributions.

    Inspired by CellProfiler Analyst's classifier performance reporting.

    Examples
    --------
    >>> generator = ReportGenerator()
    >>> report = generator.generate(trainer.training_result)
    >>> report.save("reports/", prefix="my_classifier")
    """

    def __init__(
        self,
        figsize: tuple[float, float] = (10, 8),
        cmap: str = "Blues",
        style: str = "seaborn-v0_8-whitegrid",
    ):
        """
        Initialize report generator.

        Parameters
        ----------
        figsize : tuple
            Default figure size
        cmap : str
            Colormap for heatmaps
        style : str
            Matplotlib style
        """
        self.figsize = figsize
        self.cmap = cmap
        self.style = style

    def generate(
        self,
        training_result: ClassifierTrainingResult,
        test_X: np.ndarray | None = None,
        test_y: np.ndarray | None = None,
        model: Any = None,
        include_html: bool = True,
        top_n_features: int = 20,
        leaf_comparison: pd.DataFrame | None = None,
    ) -> ClassificationReport:
        """
        Generate complete classification report.

        Parameters
        ----------
        training_result : ClassifierTrainingResult
            Training results from classifier
        test_X : np.ndarray, optional
            Test feature matrix
        test_y : np.ndarray, optional
            Test labels
        model : classifier, optional
            Trained model for additional evaluations
        include_html : bool
            Generate HTML report
        top_n_features : int
            Number of top features to show in importance plot

        Returns
        -------
        ClassificationReport
            Complete report with metrics and visualizations
        """
        try:
            import matplotlib

            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available, skipping visualizations")
            return ClassificationReport(
                training_result=training_result,
                html_report=self._generate_text_report(training_result) if include_html else None,
            )

        # Apply style
        try:
            plt.style.use(self.style)
        except Exception:
            pass

        # Generate confusion matrix
        cm_fig = self._plot_confusion_matrix(training_result)

        # Generate feature importance
        fi_fig = None
        if training_result.feature_importances is not None:
            fi_fig = self._plot_feature_importance(training_result, top_n=top_n_features)

        # Evaluate on test set if provided
        test_metrics = None
        if test_X is not None and test_y is not None and model is not None:
            test_metrics = self._evaluate_test_set(model, test_X, test_y, training_result.class_names)

        # Generate HTML report
        html_report = None
        if include_html:
            html_report = self._generate_html_report(
                training_result,
                test_metrics,
                cm_fig,
                fi_fig,
                leaf_comparison,
            )

        return ClassificationReport(
            training_result=training_result,
            test_metrics=test_metrics,
            confusion_matrix_fig=cm_fig,
            feature_importance_fig=fi_fig,
            leaf_comparison=leaf_comparison,
            html_report=html_report,
        )

    def _plot_confusion_matrix(self, result: ClassifierTrainingResult) -> Any:
        """Plot confusion matrix heatmap."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=self.figsize)

        cm = result.confusion_matrix
        n_classes = len(result.class_names)

        # Normalize confusion matrix
        cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_normalized = np.nan_to_num(cm_normalized)

        # Plot heatmap
        im = ax.imshow(cm_normalized, interpolation="nearest", cmap=self.cmap)
        ax.grid(False)  # the whitegrid style draws lines through the cells and over the counts
        ax.figure.colorbar(im, ax=ax)

        # Labels
        ax.set(
            xticks=np.arange(n_classes),
            yticks=np.arange(n_classes),
            xticklabels=result.class_names,
            yticklabels=result.class_names,
            ylabel="True Label",
            xlabel="Predicted Label",
            title=f"Confusion Matrix\nAccuracy: {result.accuracy:.3f}, "
            f"Balanced Accuracy: {result.balanced_accuracy:.3f}",
        )

        # Rotate tick labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add text annotations
        thresh = cm_normalized.max() / 2.0
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_normalized[i, j]:.1%})",
                    ha="center",
                    va="center",
                    color="white" if cm_normalized[i, j] > thresh else "black",
                    fontsize=9,
                )

        fig.tight_layout()
        return fig

    def _plot_feature_importance(
        self,
        result: ClassifierTrainingResult,
        top_n: int = 20,
    ) -> Any:
        """Plot feature importance bar chart."""
        import matplotlib.pyplot as plt

        if result.feature_importances is None:
            return None

        # Get top N features
        indices = np.argsort(result.feature_importances)[::-1][:top_n]
        importances = result.feature_importances[indices]
        names = [result.feature_names[i] for i in indices]

        fig, ax = plt.subplots(figsize=(self.figsize[0], max(6, top_n * 0.4)))

        # Horizontal bar chart
        y_pos = np.arange(len(names))
        ax.barh(y_pos, importances, align="center", color="steelblue")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.invert_yaxis()  # Top features at top
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"Top {len(names)} Feature Importances ({result.model_type})")

        fig.tight_layout()
        return fig

    def _evaluate_test_set(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        class_names: list[str],
    ) -> dict[str, Any]:
        """Evaluate model on test set."""
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )

        y_pred = model.predict(X)

        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
            "precision_macro": float(precision_score(y, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
            "classification_report": classification_report(
                y, y_pred, target_names=class_names, zero_division=0, output_dict=True
            ),
            "n_samples": len(y),
        }

        return metrics

    def _generate_html_report(
        self,
        result: ClassifierTrainingResult,
        test_metrics: dict | None,
        cm_fig: Any,
        fi_fig: Any,
        leaf_comparison: pd.DataFrame | None = None,
    ) -> str:
        """Generate HTML report."""
        import base64

        # Convert figures to base64
        def fig_to_base64(fig) -> str:
            if fig is None:
                return ""
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            buf.seek(0)
            return base64.b64encode(buf.read()).decode("utf-8")

        cm_b64 = fig_to_base64(cm_fig)
        fi_b64 = fig_to_base64(fi_fig) if fi_fig else ""

        # Build per-class metrics table
        class_metrics_rows = []
        for i, name in enumerate(result.class_names):
            row = f"""
            <tr>
                <td>{name}</td>
                <td>{result.precision[i]:.3f}</td>
                <td>{result.recall[i]:.3f}</td>
                <td>{result.f1[i]:.3f}</td>
            </tr>
            """
            class_metrics_rows.append(row)

        # CV scores section
        cv_section = ""
        if result.cv_scores is not None:
            cv_section = f"""
            <h3>Cross-Validation Results</h3>
            <table class="metrics-table">
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Mean CV Accuracy</td><td>{result.cv_scores.mean():.3f}</td></tr>
                <tr><td>Std CV Accuracy</td><td>{result.cv_scores.std():.3f}</td></tr>
                <tr><td>Min CV Accuracy</td><td>{result.cv_scores.min():.3f}</td></tr>
                <tr><td>Max CV Accuracy</td><td>{result.cv_scores.max():.3f}</td></tr>
            </table>
            """

        # Test metrics section
        test_section = ""
        if test_metrics:
            test_section = f"""
            <h3>Test Set Results</h3>
            <table class="metrics-table">
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Test Accuracy</td><td>{test_metrics["accuracy"]:.3f}</td></tr>
                <tr><td>Balanced Accuracy</td><td>{test_metrics["balanced_accuracy"]:.3f}</td></tr>
                <tr><td>Macro Precision</td><td>{test_metrics["precision_macro"]:.3f}</td></tr>
                <tr><td>Macro Recall</td><td>{test_metrics["recall_macro"]:.3f}</td></tr>
                <tr><td>Macro F1</td><td>{test_metrics["f1_macro"]:.3f}</td></tr>
                <tr><td>Test Samples</td><td>{test_metrics["n_samples"]}</td></tr>
            </table>
            """

        # Feature importance section
        fi_section = ""
        if fi_b64:
            fi_section = f"""
            <h3>Feature Importance</h3>
            <div class="figure">
                <img src="data:image/png;base64,{fi_b64}" alt="Feature Importance">
            </div>
            """

        leaf_section = ""
        if leaf_comparison is not None and len(leaf_comparison):
            from .classifier_trainer import LEAF_GUIDANCE

            rows = "".join(
                f"<tr><td>{int(r.min_samples_leaf)}</td><td>{r.accuracy:.3f}</td>"
                f"<td>{r.balanced_accuracy:.3f}</td><td>{r.macro_false_positive_rate:.3f}</td>"
                f"<td>{r.macro_auroc:.3f}</td></tr>"
                for r in leaf_comparison.itertuples()
            )
            leaf_section = (
                "<h3>Minimum samples per leaf</h3>"
                f"<p>{LEAF_GUIDANCE}</p>"
                '<table class="metrics-table"><tr><th>Leaf</th><th>Accuracy</th><th>Balanced accuracy</th>'
                "<th>Macro false-positive rate</th><th>Macro AUROC</th></tr>"
                f"{rows}</table>"
            )

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Classification Report - {result.model_type}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #4a90d9;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #4a90d9;
            margin-top: 30px;
        }}
        h3 {{
            color: #666;
        }}
        .summary-box {{
            background-color: #e8f4f8;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .summary-item {{
            text-align: center;
        }}
        .summary-value {{
            font-size: 2em;
            font-weight: bold;
            color: #4a90d9;
        }}
        .summary-label {{
            color: #666;
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        .metrics-table th, .metrics-table td {{
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        .metrics-table th {{
            background-color: #4a90d9;
            color: white;
        }}
        .metrics-table tr:hover {{
            background-color: #f5f5f5;
        }}
        .figure {{
            text-align: center;
            margin: 20px 0;
        }}
        .figure img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Classification Report</h1>

        <div class="summary-box">
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-value">{result.accuracy:.1%}</div>
                    <div class="summary-label">Accuracy</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value">{result.balanced_accuracy:.1%}</div>
                    <div class="summary-label">Balanced Accuracy</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value">{result.n_samples:,}</div>
                    <div class="summary-label">Training Samples</div>
                </div>
                <div class="summary-item">
                    <div class="summary-value">{result.n_features}</div>
                    <div class="summary-label">Features</div>
                </div>
            </div>
        </div>

        <h2>Model Information</h2>
        <table class="metrics-table">
            <tr><th>Property</th><th>Value</th></tr>
            <tr><td>Model Type</td><td>{result.model_type}</td></tr>
            <tr><td>Classes</td><td>{", ".join(result.class_names)}</td></tr>
            <tr><td>Training Time</td><td>{result.training_time:.2f} seconds</td></tr>
            <tr><td>Timestamp</td><td>{result.timestamp}</td></tr>
            {"<tr><td>Annotations File</td><td>" + result.annotations_file + "</td></tr>" if result.annotations_file else ""}
            {"<tr><td>Features File</td><td>" + result.features_file + "</td></tr>" if result.features_file else ""}
        </table>

        <h2>Performance Metrics</h2>

        <h3>Confusion Matrix</h3>
        <div class="figure">
            <img src="data:image/png;base64,{cm_b64}" alt="Confusion Matrix">
        </div>

        <h3>Per-Class Metrics</h3>
        <table class="metrics-table">
            <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1 Score</th>
            </tr>
            {"".join(class_metrics_rows)}
        </table>

        {cv_section}
        {test_section}
        {fi_section}
        {leaf_section}

        <div class="footer">
            <p>Generated by BFS Classification Module | {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        </div>
    </div>
</body>
</html>
        """

        return html

    def _generate_text_report(self, result: ClassifierTrainingResult) -> str:
        """Generate simple text report when matplotlib unavailable."""
        lines = [
            "=" * 60,
            "CLASSIFICATION REPORT",
            "=" * 60,
            "",
            f"Model Type: {result.model_type}",
            f"Timestamp: {result.timestamp}",
            "",
            "SUMMARY",
            "-" * 40,
            f"Accuracy: {result.accuracy:.3f}",
            f"Balanced Accuracy: {result.balanced_accuracy:.3f}",
            f"Training Samples: {result.n_samples}",
            f"Features: {result.n_features}",
            "",
            "PER-CLASS METRICS",
            "-" * 40,
            f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1':<12}",
        ]

        for i, name in enumerate(result.class_names):
            lines.append(f"{name:<20} {result.precision[i]:<12.3f} {result.recall[i]:<12.3f} {result.f1[i]:<12.3f}")

        if result.cv_scores is not None:
            lines.extend(
                [
                    "",
                    "CROSS-VALIDATION",
                    "-" * 40,
                    f"Mean CV Accuracy: {result.cv_scores.mean():.3f} (+/- {result.cv_scores.std() * 2:.3f})",
                ]
            )

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    def generate_comparison_report(
        self,
        results: list[ClassifierTrainingResult],
        names: list[str] | None = None,
    ) -> str:
        """
        Generate comparison report for multiple classifiers.

        Parameters
        ----------
        results : list[ClassifierTrainingResult]
            Training results from different classifiers
        names : list[str], optional
            Names for each classifier

        Returns
        -------
        str
            HTML comparison report
        """
        if names is None:
            names = [r.model_type for r in results]

        # Build comparison table
        rows = []
        if len(names) != len(results):
            raise ValueError(
                f"Got {len(names)} comparison names for {len(results)} results. "
                f"Pass one name per result, or omit names to use each model_type."
            )
        for name, result in zip(names, results, strict=True):
            cv_acc = (
                f"{result.cv_scores.mean():.3f} (+/- {result.cv_scores.std():.3f})"
                if result.cv_scores is not None
                else "N/A"
            )
            rows.append(f"""
            <tr>
                <td>{name}</td>
                <td>{result.accuracy:.3f}</td>
                <td>{result.balanced_accuracy:.3f}</td>
                <td>{cv_acc}</td>
                <td>{result.training_time:.2f}s</td>
            </tr>
            """)

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Classifier Comparison Report</title>
    <style>
        body {{ font-family: sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #4a90d9; color: white; }}
        tr:hover {{ background-color: #f5f5f5; }}
        h1 {{ color: #333; }}
    </style>
</head>
<body>
    <h1>Classifier Comparison Report</h1>
    <table>
        <tr>
            <th>Classifier</th>
            <th>Accuracy</th>
            <th>Balanced Acc.</th>
            <th>CV Accuracy</th>
            <th>Training Time</th>
        </tr>
        {"".join(rows)}
    </table>
    <p>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
</body>
</html>
        """

        return html
