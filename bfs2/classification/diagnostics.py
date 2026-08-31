"""
Classifier diagnostic plots and performance metrics.

Provides visualization tools for evaluating classification performance:
- Confusion matrix
- Feature importance
- Class distribution
- ROC curves
- Precision-recall curves
"""

from __future__ import annotations

import logging
import ntpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.types.results import DiagnosticReportResult

logger = logging.getLogger(__name__)


@dataclass
class ClassifierDiagnostics:
    """
    Container for classifier diagnostic results.

    Attributes
    ----------
    confusion_matrix : ndarray
        Confusion matrix (n_classes x n_classes)
    accuracy : float
        Overall accuracy
    precision : dict
        Per-class precision
    recall : dict
        Per-class recall
    f1_scores : dict
        Per-class F1 scores
    feature_importances : ndarray
        Feature importance values
    feature_names : list
        Feature names
    class_names : list
        Class names
    """

    confusion_matrix: np.ndarray
    accuracy: float
    precision: dict[str, float]
    recall: dict[str, float]
    f1_scores: dict[str, float]
    feature_importances: np.ndarray | None = None
    feature_names: list[str] | None = None
    class_names: list[str] | None = None
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_proba: np.ndarray | None = None

    @classmethod
    def from_predictions(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None = None,
        class_names: list[str] | None = None,
        feature_importances: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> ClassifierDiagnostics:
        """
        Create diagnostics from predictions.

        Parameters
        ----------
        y_true : ndarray
            True labels
        y_pred : ndarray
            Predicted labels
        y_proba : ndarray, optional
            Class probabilities
        class_names : list, optional
            Class names
        feature_importances : ndarray, optional
            Feature importance values
        feature_names : list, optional
            Feature names

        Returns
        -------
        diagnostics : ClassifierDiagnostics
            Diagnostic results
        """
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )

        # Get unique classes
        classes = np.unique(np.concatenate([y_true, y_pred]))
        if class_names is None:
            class_names = [str(c) for c in classes]

        # Compute metrics
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        acc = accuracy_score(y_true, y_pred)

        # Per-class metrics
        precision = {}
        recall = {}
        f1 = {}

        prec_vals = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        rec_vals = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        f1_vals = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

        for i, name in enumerate(class_names):
            precision[name] = prec_vals[i]
            recall[name] = rec_vals[i]
            f1[name] = f1_vals[i]

        return cls(
            confusion_matrix=cm,
            accuracy=acc,
            precision=precision,
            recall=recall,
            f1_scores=f1,
            feature_importances=feature_importances,
            feature_names=feature_names,
            class_names=class_names,
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
        )

    def summary(self) -> str:
        """Generate text summary of diagnostics."""
        lines = [
            "=" * 50,
            "CLASSIFIER DIAGNOSTICS",
            "=" * 50,
            f"Overall Accuracy: {self.accuracy:.3f}",
            "",
            "Per-Class Metrics:",
            "-" * 50,
            f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10}",
            "-" * 50,
        ]

        for name in self.class_names or []:
            lines.append(
                f"{name:<20} {self.precision.get(name, 0):>10.3f} "
                f"{self.recall.get(name, 0):>10.3f} "
                f"{self.f1_scores.get(name, 0):>10.3f}"
            )

        lines.append("-" * 50)
        lines.append(
            f"{'Macro Average':<20} {np.mean(list(self.precision.values())):>10.3f} "
            f"{np.mean(list(self.recall.values())):>10.3f} "
            f"{np.mean(list(self.f1_scores.values())):>10.3f}"
        )

        return "\n".join(lines)


def plot_confusion_matrix(
    diagnostics: ClassifierDiagnostics | np.ndarray,
    class_names: list[str] | None = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "Blues",
    save_path: str | Path | None = None,
) -> Any:
    """
    Plot confusion matrix.

    Parameters
    ----------
    diagnostics : ClassifierDiagnostics or ndarray
        Diagnostics object or confusion matrix array
    class_names : list, optional
        Class names (required if passing array)
    normalize : bool
        Normalize by row (true class)
    title : str
        Plot title
    figsize : tuple
        Figure size
    cmap : str
        Colormap name
    save_path : Path, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib Figure
        The figure object
    """
    import matplotlib.pyplot as plt

    if isinstance(diagnostics, ClassifierDiagnostics):
        cm = diagnostics.confusion_matrix
        class_names = class_names or diagnostics.class_names
    else:
        cm = diagnostics

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    if normalize:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(cm_display, interpolation="nearest", cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    fmt = ".2f" if normalize else "d"
    thresh = cm_display.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm_display[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm_display[i, j] > thresh else "black",
            )

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved confusion matrix to {save_path}")

    return fig


def plot_feature_importance(
    diagnostics: ClassifierDiagnostics | np.ndarray,
    feature_names: list[str] | None = None,
    top_n: int = 20,
    title: str = "Feature Importance",
    figsize: tuple[int, int] = (12, 8),
    color: str = "#3498db",
    save_path: str | Path | None = None,
) -> Any:
    """
    Plot feature importance.

    Parameters
    ----------
    diagnostics : ClassifierDiagnostics or ndarray
        Diagnostics object or feature importance array
    feature_names : list, optional
        Feature names (required if passing array)
    top_n : int
        Number of top features to show
    title : str
        Plot title
    figsize : tuple
        Figure size
    color : str
        Bar color
    save_path : Path, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib Figure
        The figure object
    """
    import matplotlib.pyplot as plt

    if isinstance(diagnostics, ClassifierDiagnostics):
        importances = diagnostics.feature_importances
        feature_names = feature_names or diagnostics.feature_names
    else:
        importances = diagnostics

    if importances is None:
        raise ValueError("No feature importances available")

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(importances))]

    # Sort by importance
    indices = np.argsort(importances)[::-1][:top_n]
    top_importances = importances[indices]
    top_names = [feature_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=figsize)

    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top_importances, color=color, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names)
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(title)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved feature importance to {save_path}")

    return fig


def plot_class_distribution(
    y: np.ndarray | dict[str, int],
    class_names: list[str] | None = None,
    title: str = "Class Distribution",
    figsize: tuple[int, int] = (10, 6),
    colors: list[str] | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """
    Plot class distribution.

    Parameters
    ----------
    y : ndarray or dict
        Labels array or class counts dictionary
    class_names : list, optional
        Class names
    title : str
        Plot title
    figsize : tuple
        Figure size
    colors : list, optional
        Bar colors
    save_path : Path, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib Figure
        The figure object
    """
    from collections import Counter

    import matplotlib.pyplot as plt

    if isinstance(y, dict):
        counts = y
    else:
        counts = dict(Counter(y))

    if class_names is None:
        class_names = list(counts.keys())

    values = [counts.get(name, 0) for name in class_names]

    fig, ax = plt.subplots(figsize=figsize)

    x_pos = np.arange(len(class_names))

    if colors:
        bars = ax.bar(x_pos, values, color=colors, alpha=0.8)
    else:
        bars = ax.bar(x_pos, values, alpha=0.8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(title)

    # Add value labels on bars
    for bar, val in zip(bars, values, strict=False):
        height = bar.get_height()
        ax.annotate(
            f"{val}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved class distribution to {save_path}")

    return fig


def plot_roc_curves(
    diagnostics: ClassifierDiagnostics,
    title: str = "ROC Curves",
    figsize: tuple[int, int] = (10, 8),
    save_path: str | Path | None = None,
) -> Any:
    """
    Plot ROC curves for multi-class classification.

    Parameters
    ----------
    diagnostics : ClassifierDiagnostics
        Diagnostics object with y_proba
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : Path, optional
        Path to save figure

    Returns
    -------
    fig : matplotlib Figure
        The figure object
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    if diagnostics.y_proba is None:
        raise ValueError("No probability predictions available")

    y_true = diagnostics.y_true
    y_proba = diagnostics.y_proba
    class_names = diagnostics.class_names or [str(i) for i in range(y_proba.shape[1])]

    # Binarize labels
    classes = np.unique(y_true)
    y_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots(figsize=figsize)

    # Plot ROC for each class
    colors = plt.cm.Set1(np.linspace(0, 1, len(class_names)))

    if y_bin.shape[1] == 1:
        # ``label_binarize`` collapses two classes into a single positive-class
        # column, so there is exactly one curve to draw. Iterating over
        # ``class_names`` would draw that same curve once per name and label a
        # copy of the positive curve with the negative class.
        positive = 1 if len(class_names) > 1 else 0
        fpr, tpr, _ = roc_curve(y_bin.ravel(), y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=colors[positive],
            lw=2,
            label=f"{class_names[positive]} (AUC = {roc_auc:.2f})",
        )
    else:
        for i, (name, color) in enumerate(zip(class_names, colors, strict=False)):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=2, label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved ROC curves to {save_path}")

    return fig


def validate_report_prefix(prefix: str) -> str:
    """Check that ``prefix`` names files inside the report directory.

    The prefix is interpolated straight into the report filenames, so a value
    carrying a path separator, a drive letter or a ``..`` component would place
    the plots and the summary text file outside ``output_dir``.

    Parameters
    ----------
    prefix : str
        Candidate filename prefix.

    Returns
    -------
    str
        The prefix, unchanged, when it is a single filename component.

    Raises
    ------
    ValueError
        If the prefix is empty or is not a single filename component.
    """
    drive, _ = ntpath.splitdrive(prefix)
    if not prefix or drive or prefix in {".", ".."} or "/" in prefix or "\\" in prefix:
        raise ValueError(
            f"Invalid report prefix {prefix!r}: the prefix only names files inside the "
            "report directory, so it must be a single filename component. Drop any path "
            "separators, drive letters and '.'/'..' components (e.g. pass prefix='classifier' "
            "and point output_dir at the directory you want the report written to)."
        )
    return prefix


def generate_diagnostic_report(
    diagnostics: ClassifierDiagnostics,
    output_dir: str | Path,
    prefix: str = "classifier",
) -> DiagnosticReportResult:
    """
    Generate a complete diagnostic report with all plots.

    Parameters
    ----------
    diagnostics : ClassifierDiagnostics
        Diagnostics object
    output_dir : str or Path
        Output directory
    prefix : str
        Filename prefix. Must be a single filename component.

    Returns
    -------
    result : DiagnosticReportResult
        Paths to the generated artifacts. Optional plots are None when the
        diagnostics lacked the inputs for them or when rendering failed.

    Raises
    ------
    ValueError
        If ``prefix`` is not a single filename component.
    """
    validate_report_prefix(prefix)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = DiagnosticReportResult(output_dir=output_dir)

    # Confusion matrix
    cm_path = output_dir / f"{prefix}_confusion_matrix.png"
    plot_confusion_matrix(diagnostics, save_path=cm_path)
    result.confusion_matrix_path = cm_path

    # Feature importance
    if diagnostics.feature_importances is not None:
        fi_path = output_dir / f"{prefix}_feature_importance.png"
        plot_feature_importance(diagnostics, save_path=fi_path)
        result.feature_importance_path = fi_path

    # Class distribution
    if diagnostics.y_true is not None:
        cd_path = output_dir / f"{prefix}_class_distribution.png"
        plot_class_distribution(diagnostics.y_true, class_names=diagnostics.class_names, save_path=cd_path)
        result.class_distribution_path = cd_path

    # ROC curves
    if diagnostics.y_proba is not None:
        try:
            roc_path = output_dir / f"{prefix}_roc_curves.png"
            plot_roc_curves(diagnostics, save_path=roc_path)
            result.roc_curves_path = roc_path
        except Exception as e:
            logger.warning(f"Could not generate ROC curves: {e}")

    # Save text summary
    summary_path = output_dir / f"{prefix}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(diagnostics.summary())
    result.summary_path = summary_path

    logger.info(f"Generated diagnostic report in {output_dir}")

    return result
