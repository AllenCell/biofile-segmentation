"""
Classifier trainer for supervised cell phenotype classification.

This module provides training and evaluation of scikit-learn classifiers for
cell phenotype classification based on extracted features and user annotations.

Supported classifiers:
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)
- Logistic Regression
- K-Nearest Neighbors
- Extra Trees
- XGBoost (if installed)
- LightGBM (if installed)
- RidgeClassifierCV with GPU support (scikit-learn 1.8+, requires CuPy)

Inspired by CellProfiler Analyst's classification approach.
"""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfs2.utils.xp import HAS_CUPY

logger = logging.getLogger(__name__)

# Check for sklearn availability
try:
    import sklearn
    from sklearn.base import BaseEstimator
    from sklearn.ensemble import (
        AdaBoostClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import (
        GridSearchCV,
        StratifiedGroupKFold,
        StratifiedKFold,
        cross_val_predict,
        cross_val_score,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    HAS_SKLEARN = True
    SKLEARN_VERSION = tuple(map(int, sklearn.__version__.split(".")[:2]))
except ImportError:
    HAS_SKLEARN = False
    SKLEARN_VERSION = (0, 0)
    BaseEstimator = object
    RandomForestClassifier = None
    ExtraTreesClassifier = None
    GradientBoostingClassifier = None
    AdaBoostClassifier = None
    LogisticRegression = None
    RidgeClassifierCV = None
    KNeighborsClassifier = None
    SVC = None

# Check for CuPy availability (for GPU-accelerated Ridge classifier). HAS_CUPY
# is the shared probe, not the import: on a host with no usable device the
# import alone made "ridge_gpu" the ONLY Ridge entry in AVAILABLE_CLASSIFIERS
# (the CPU "ridge" is registered in the elif below) and then failed at fit().
try:
    import cupy as cp
except ImportError:
    cp = None

# Check if GPU Ridge classifier is available (sklearn 1.8+ with CuPy)
HAS_GPU_RIDGE = HAS_SKLEARN and HAS_CUPY and SKLEARN_VERSION >= (1, 8)


class GPURidgeClassifierCV:
    """
    Wrapper for RidgeClassifierCV with GPU acceleration via CuPy.

    Uses sklearn 1.8+ Array API support to run computations on GPU.
    Falls back to CPU if GPU is not available or fails.

    Parameters
    ----------
    alphas : array-like, optional
        Array of alpha values to try. Default: (0.1, 1.0, 10.0)
    cv : int, optional
        Number of cross-validation folds. Default: 5
    **kwargs : dict
        Additional arguments passed to RidgeClassifierCV
    """

    def __init__(self, alphas: tuple = (0.1, 1.0, 10.0), cv: int = 5, device: str = "auto", **kwargs):
        self.alphas = alphas
        self.cv = cv
        self.device = device
        self.kwargs = kwargs
        self._model = None
        self._use_gpu = False
        self._classes = None
        self._label_encoder = None  # For encoding string labels on GPU
        self.coef_ = None
        self.alpha_ = None

    def _detect_device(self) -> bool:
        """Detect if GPU should be used."""
        if self.device == "cpu":
            return False
        if self.device == "gpu":
            return HAS_GPU_RIDGE
        # auto: use GPU if available
        return HAS_GPU_RIDGE

    def fit(self, X, y):
        """Fit the model, using GPU if available."""
        self._use_gpu = self._detect_device()
        self._classes = np.unique(y)

        if self._use_gpu:
            try:
                return self._fit_gpu(X, y)
            except Exception as e:
                logger.warning(f"GPU training failed, falling back to CPU: {e}")
                self._use_gpu = False

        return self._fit_cpu(X, y)

    def _fit_gpu(self, X, y):
        """Fit using GPU via CuPy and sklearn Array API."""
        logger.info("Training RidgeClassifierCV on GPU via CuPy")

        # Encode string labels to integers if necessary
        # CuPy doesn't support string arrays, so we need to convert labels
        y_arr = np.asarray(y)
        if y_arr.dtype.kind in ("U", "S", "O"):  # Unicode, byte string, or object
            from sklearn.preprocessing import LabelEncoder

            self._label_encoder = LabelEncoder()
            y_encoded = self._label_encoder.fit_transform(y_arr)
        else:
            self._label_encoder = None
            y_encoded = y_arr

        # Convert to CuPy arrays
        X_gpu = cp.asarray(X, dtype=cp.float32)
        y_gpu = cp.asarray(y_encoded, dtype=cp.int32)

        # Create model
        self._model = RidgeClassifierCV(alphas=self.alphas, cv=self.cv, **self.kwargs)

        # Enable Array API dispatch and fit
        with sklearn.config_context(array_api_dispatch=True):
            self._model.fit(X_gpu, y_gpu)

        # Store coefficients (convert back to numpy for compatibility)
        self.coef_ = cp.asnumpy(self._model.coef_) if hasattr(self._model.coef_, "get") else self._model.coef_
        self.alpha_ = self._model.alpha_

        logger.info(f"GPU training complete, best alpha: {self.alpha_}")
        return self

    def _fit_cpu(self, X, y):
        """Fit using CPU."""
        logger.info("Training RidgeClassifierCV on CPU")

        self._model = RidgeClassifierCV(alphas=self.alphas, cv=self.cv, **self.kwargs)
        self._model.fit(X, y)

        self.coef_ = self._model.coef_
        self.alpha_ = self._model.alpha_

        return self

    def predict(self, X):
        """Predict class labels."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if self._use_gpu:
            try:
                X_gpu = cp.asarray(X, dtype=cp.float32)
                with sklearn.config_context(array_api_dispatch=True):
                    pred = self._model.predict(X_gpu)
                pred = cp.asnumpy(pred) if hasattr(pred, "get") else pred
                # Inverse transform if labels were encoded
                if self._label_encoder is not None:
                    pred = self._label_encoder.inverse_transform(pred)
                return pred
            except Exception as e:
                logger.warning(f"GPU predict failed, using CPU: {e}")

        pred = self._model.predict(X)
        # Inverse transform if labels were encoded (shouldn't happen for CPU, but be safe)
        if self._label_encoder is not None:
            pred = self._label_encoder.inverse_transform(pred)
        return pred

    def decision_function(self, X):
        """Compute decision function (confidence scores)."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if self._use_gpu:
            try:
                X_gpu = cp.asarray(X, dtype=cp.float32)
                with sklearn.config_context(array_api_dispatch=True):
                    scores = self._model.decision_function(X_gpu)
                return cp.asnumpy(scores) if hasattr(scores, "get") else scores
            except Exception:
                pass

        return self._model.decision_function(X)

    def predict_proba(self, X):
        """
        Estimate class probabilities using softmax on decision function.

        Note: RidgeClassifierCV doesn't have native predict_proba,
        so we use softmax on decision_function scores.
        """
        from scipy.special import softmax

        scores = self.decision_function(X)
        if scores.ndim == 1:
            # Binary classification
            proba = np.column_stack([-scores, scores])
        else:
            proba = scores

        return softmax(proba, axis=1)

    @property
    def classes_(self):
        """Return class labels."""
        return self._classes

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        return {"alphas": self.alphas, "cv": self.cv, "device": self.device, **self.kwargs}

    def set_params(self, **params):
        """Set parameters for this estimator."""
        for key, value in params.items():
            if key in ("alphas", "cv", "device"):
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        return self


def check_gpu_ridge_available() -> bool:
    """Check if GPU-accelerated Ridge classifier is available."""
    return HAS_GPU_RIDGE


# Available classifier configurations (only populated if sklearn is available)
AVAILABLE_CLASSIFIERS: dict[str, dict] = {}

if HAS_SKLEARN:
    AVAILABLE_CLASSIFIERS = {
        "random_forest": {
            "class": RandomForestClassifier,
            "default_params": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "n_jobs": -1,
                "random_state": 42,
            },
            "param_grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 3, 5],
            },
            "description": "Random Forest - Ensemble of decision trees, robust and interpretable",
        },
        "extra_trees": {
            "class": ExtraTreesClassifier,
            "default_params": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "n_jobs": -1,
                "random_state": 42,
            },
            "param_grid": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5, 10],
            },
            "description": "Extra Trees - Extremely randomized trees, faster than Random Forest",
        },
        "gradient_boosting": {
            "class": GradientBoostingClassifier,
            "default_params": {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 3,
                "random_state": 42,
            },
            "param_grid": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.1, 0.2],
                "max_depth": [3, 5, 7],
            },
            "description": "Gradient Boosting - Sequential tree boosting, highly accurate",
        },
        "adaboost": {
            "class": AdaBoostClassifier,
            "default_params": {
                "n_estimators": 50,
                "learning_rate": 1.0,
                "random_state": 42,
            },
            "param_grid": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.5, 1.0, 2.0],
            },
            "description": "AdaBoost - Adaptive boosting with weak learners",
        },
        "svm": {
            "class": SVC,
            "default_params": {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "probability": True,
                "random_state": 42,
            },
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "gamma": ["scale", "auto", 0.1, 0.01],
                "kernel": ["rbf", "linear", "poly"],
            },
            "description": "Support Vector Machine - Good for high-dimensional data",
        },
        "logistic_regression": {
            "class": LogisticRegression,
            "default_params": {
                "C": 1.0,
                "max_iter": 1000,
                "solver": "lbfgs",
                "random_state": 42,
            },
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0],
                "solver": ["lbfgs", "newton-cg", "saga"],
            },
            "description": "Logistic Regression - Simple, interpretable linear model",
        },
        "knn": {
            "class": KNeighborsClassifier,
            "default_params": {
                "n_neighbors": 5,
                "weights": "uniform",
                "metric": "minkowski",
                "n_jobs": -1,
            },
            "param_grid": {
                "n_neighbors": [3, 5, 7, 11],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan", "minkowski"],
            },
            "description": "K-Nearest Neighbors - Instance-based learning",
        },
    }

# Add XGBoost if available
try:
    from xgboost import XGBClassifier

    AVAILABLE_CLASSIFIERS["xgboost"] = {
        "class": XGBClassifier,
        "default_params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 6,
            "use_label_encoder": False,
            "eval_metric": "mlogloss",
            "random_state": 42,
        },
        "param_grid": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 6, 9],
        },
        "description": "XGBoost - High-performance gradient boosting",
    }
except ImportError:
    pass

# Add LightGBM if available
try:
    from lightgbm import LGBMClassifier

    AVAILABLE_CLASSIFIERS["lightgbm"] = {
        "class": LGBMClassifier,
        "default_params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": -1,
            "num_leaves": 31,
            "random_state": 42,
            "verbose": -1,
        },
        "param_grid": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "num_leaves": [15, 31, 63],
        },
        "description": "LightGBM - Fast gradient boosting for large datasets",
    }
except ImportError:
    pass

# Add GPU-accelerated Ridge classifier if sklearn 1.8+ and CuPy are available
if HAS_GPU_RIDGE:
    AVAILABLE_CLASSIFIERS["ridge_gpu"] = {
        "class": GPURidgeClassifierCV,
        "default_params": {
            "alphas": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
            "cv": 5,
            "device": "auto",
        },
        "param_grid": {
            "alphas": [
                (0.1, 1.0, 10.0),
                (0.01, 0.1, 1.0, 10.0, 100.0),
                (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
            ],
        },
        "description": "Ridge Classifier (GPU) - Linear model with L2 regularization, GPU-accelerated via CuPy (sklearn 1.8+)",
    }
    logger.debug(f"GPU Ridge classifier available (sklearn {'.'.join(map(str, SKLEARN_VERSION))}, CuPy installed)")
elif HAS_SKLEARN and SKLEARN_VERSION >= (1, 8):
    # sklearn 1.8+ but no CuPy - add CPU-only Ridge
    AVAILABLE_CLASSIFIERS["ridge"] = {
        "class": RidgeClassifierCV,
        "default_params": {
            "alphas": (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
            "cv": 5,
        },
        "param_grid": {
            "alphas": [
                (0.1, 1.0, 10.0),
                (0.01, 0.1, 1.0, 10.0, 100.0),
            ],
        },
        "description": "Ridge Classifier (CPU) - Linear model with L2 regularization (install CuPy for GPU acceleration)",
    }


# Models whose sklearn constructor accepts class_weight="balanced"
SUPPORTS_CLASS_WEIGHT: set[str] = {
    "random_forest",
    "extra_trees",
    "svm",
    "logistic_regression",
    "lightgbm",
    "ridge",
    "ridge_gpu",
}


def inject_balanced_class_weight(
    model_type: str,
    model_params: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Inject class_weight='balanced' for models that support it.

    Returns (updated_params, info_message).
    info_message is None if class_weight was injected, or a string
    explaining why it was skipped.
    """
    if model_type in SUPPORTS_CLASS_WEIGHT:
        params = dict(model_params) if model_params else {}
        params["class_weight"] = "balanced"
        return params, None
    return model_params, (
        f"{model_type} does not support class_weight. Training will proceed without balanced class weights."
    )


def _predict_is_argmax_of_proba(model) -> bool:
    """True when ``model.predict(X)`` is literally ``classes_.take(argmax(predict_proba(X)))``.

    Only scikit-learn's single-output forests: ForestClassifier.predict computes
    exactly that. Every other supported model derives its label differently --
    from a decision function (gradient boosting, AdaBoost, logistic regression,
    ridge: a probability can round to a tie the decision does not have), from
    one-vs-one votes (SVC, whose Platt probabilities can disagree outright), or
    from neighbour votes -- so for them the label still comes from predict().
    """
    if not HAS_SKLEARN:
        return False
    return type(model) in (RandomForestClassifier, ExtraTreesClassifier) and getattr(model, "n_outputs_", 1) == 1


def check_sklearn_available() -> bool:
    """Check if sklearn is available for CPU classification."""
    return HAS_SKLEARN


def make_cv_splitter(cv_folds: int, random_state: int, groups: np.ndarray | None = None):
    """Stratified k-fold, grouped by scene when ``groups`` is given.

    Objects from one scene share imaging conditions, so an object-level split puts
    near-neighbours in both train and test folds and every score is optimistic. With
    groups, a whole scene is held out together. Falls back (with a warning) to the
    object-level split when there is a single scene, since no grouped split exists.
    """
    if groups is None:
        return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        logger.warning("Only %d scene in the training data; CV falls back to an object-level split", n_groups)
        return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    if n_groups < cv_folds:
        logger.warning("Only %d scenes for %d CV folds; using %d folds", n_groups, cv_folds, n_groups)
        cv_folds = n_groups
    return StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)


LEAF_GRID = (1, 2, 3, 5, 8, 12, 20)

LEAF_GUIDANCE = (
    "Larger leaves smooth the forest's probabilities, so more objects cross the decision threshold: "
    "recall rises, but so do false positives, and ranking quality (AUROC) is flat or falls. Pick the "
    "smallest leaf whose false-positive rate you can accept; do not pick the leaf with the best "
    "recall or balanced accuracy alone. Leaf 1 is the scikit-learn default."
)


def supports_min_samples_leaf(model_type: str) -> bool:
    """True when the model type's estimator takes ``min_samples_leaf`` (tree ensembles)."""
    import inspect

    cls = AVAILABLE_CLASSIFIERS.get(model_type, {}).get("class")
    return cls is not None and "min_samples_leaf" in inspect.signature(cls).parameters


def compare_min_samples_leaf(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "random_forest",
    model_params: dict | None = None,
    leaves: Sequence[int] = LEAF_GRID,
    cv_folds: int = 5,
    groups: np.ndarray | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Held-out score of each ``min_samples_leaf`` so the leaf size is a choice, not a default.

    Out-of-fold predictions (whole scenes held out when ``groups`` is given) give, per leaf size,
    accuracy, balanced accuracy (mean recall), the macro-averaged one-vs-rest false-positive rate
    and the macro one-vs-rest AUROC. A larger leaf typically raises recall and the false-positive
    rate together while AUROC stays flat; see ``LEAF_GUIDANCE``.
    """
    classes = np.unique(y)
    cv = make_cv_splitter(cv_folds, random_state, groups)
    rows = []
    for leaf in leaves:
        trainer = ClassifierTrainer(
            model_type=model_type,
            model_params={**(model_params or {}), "min_samples_leaf": int(leaf)},
            random_state=random_state,
        )
        proba = cross_val_predict(trainer._create_model(), X, y, cv=cv, groups=groups, method="predict_proba")
        pred = classes[proba.argmax(1)]
        cm = confusion_matrix(y, pred, labels=classes)
        tp = np.diag(cm).astype(float)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        tn = cm.sum() - tp - fp - fn
        try:
            if len(classes) == 2:
                auroc = float(roc_auc_score(y == classes[1], proba[:, 1]))
            else:
                auroc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))
        except ValueError:
            auroc = float("nan")
        rows.append(
            {
                "min_samples_leaf": int(leaf),
                "accuracy": float((pred == y).mean()),
                "balanced_accuracy": float(np.mean(tp / np.maximum(tp + fn, 1))),
                "macro_false_positive_rate": float(np.mean(fp / np.maximum(fp + tn, 1))),
                "macro_auroc": auroc,
            }
        )
    return pd.DataFrame(rows)


def validate_class_distribution(
    y: np.ndarray,
    class_names: list[str] | None = None,
    min_samples_per_class: int = 1,
    min_samples_for_cv: int = 5,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """
    Validate class distribution and warn about insufficient examples.

    Parameters
    ----------
    y : np.ndarray
        Class labels
    class_names : list[str], optional
        Names for each class
    min_samples_per_class : int
        Minimum samples required per class to include in training
    min_samples_for_cv : int
        Minimum samples per class for cross-validation
    cv_folds : int
        Number of CV folds (affects minimum samples warning)

    Returns
    -------
    dict with keys:
        - valid_classes: list of class labels with sufficient samples
        - excluded_classes: list of class labels with insufficient samples
        - class_counts: dict mapping class to count
        - warnings: list of warning messages
        - can_train: bool indicating if training is possible
        - can_cv: bool indicating if cross-validation is possible
    """
    from collections import Counter

    class_counts = Counter(y)
    unique_classes = sorted(class_counts.keys())

    if class_names is None:
        class_names = [f"class_{i}" for i in unique_classes]

    # Create mapping from class ID to name
    class_id_to_name = {}
    for i, cls_id in enumerate(unique_classes):
        if i < len(class_names):
            class_id_to_name[cls_id] = class_names[i]
        else:
            class_id_to_name[cls_id] = f"class_{cls_id}"

    valid_classes = []
    excluded_classes = []
    warnings = []

    for cls_id, count in class_counts.items():
        cls_name = class_id_to_name.get(cls_id, f"class_{cls_id}")

        if count < min_samples_per_class:
            excluded_classes.append(cls_id)
            warnings.append(
                f"Class '{cls_name}' has {count} sample(s), "
                f"need at least {min_samples_per_class} to train. Excluding from training."
            )
        elif count < min_samples_for_cv:
            valid_classes.append(cls_id)
            warnings.append(
                f"Class '{cls_name}' has only {count} sample(s). "
                f"Recommend at least {min_samples_for_cv} for {cv_folds}-fold CV."
            )
        elif count < cv_folds:
            valid_classes.append(cls_id)
            warnings.append(
                f"Class '{cls_name}' has {count} sample(s), less than CV folds ({cv_folds}). "
                f"CV may fail or be unreliable."
            )
        else:
            valid_classes.append(cls_id)

    can_train = len(valid_classes) >= 2
    can_cv = all(class_counts[c] >= cv_folds for c in valid_classes) if can_train else False

    if not can_train:
        warnings.append(
            f"Cannot train: need at least 2 classes with sufficient samples. "
            f"Found {len(valid_classes)} valid class(es)."
        )

    return {
        "valid_classes": valid_classes,
        "excluded_classes": excluded_classes,
        "class_counts": dict(class_counts),
        "class_id_to_name": class_id_to_name,
        "warnings": warnings,
        "can_train": can_train,
        "can_cv": can_cv,
    }


@dataclass
class ClassifierTrainingResult:
    """Results from classifier training.

    Attributes
    ----------
    accuracy : float
        Overall classification accuracy (cross-validated if available)
    balanced_accuracy : float
        Balanced accuracy (average of class recalls, cross-validated if available)
    precision : np.ndarray
        Per-class precision scores (cross-validated if available)
    recall : np.ndarray
        Per-class recall scores (cross-validated if available)
    f1 : np.ndarray
        Per-class F1 scores (cross-validated if available)
    confusion_matrix : np.ndarray
        Confusion matrix (from cross-validated predictions if available)
    class_names : list[str]
        Class names in order
    feature_importances : Optional[np.ndarray]
        Feature importance scores (if available)
    feature_names : list[str]
        Feature names
    cv_scores : Optional[np.ndarray]
        Cross-validation scores per fold
    cv_predictions : Optional[np.ndarray]
        Cross-validated predictions (out-of-fold)
    cv_probabilities : Optional[np.ndarray]
        Cross-validated class probabilities (for ROC curves)
    y_true : Optional[np.ndarray]
        True labels (for evaluation plots)
    training_time : float
        Training time in seconds
    n_samples : int
        Number of training samples
    n_features : int
        Number of features
    model_type : str
        Classifier type name
    model_params : dict
        Classifier parameters
    roc_auc : Optional[dict]
        ROC AUC scores per class (one-vs-rest)
    """

    accuracy: float
    balanced_accuracy: float
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    confusion_matrix: np.ndarray
    class_names: list[str]
    feature_importances: np.ndarray | None
    feature_names: list[str]
    cv_scores: np.ndarray | None = None
    cv_predictions: np.ndarray | None = None
    cv_probabilities: np.ndarray | None = None
    y_true: np.ndarray | None = None
    training_time: float = 0.0
    n_samples: int = 0
    n_features: int = 0
    model_type: str = ""
    model_params: dict = field(default_factory=dict)
    roc_auc: dict | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    annotations_file: str = ""  # Path to annotations file used for training
    features_file: str = ""  # Path to features file used for training

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "accuracy": float(self.accuracy),
            "balanced_accuracy": float(self.balanced_accuracy),
            "precision": self.precision.tolist(),
            "recall": self.recall.tolist(),
            "f1": self.f1.tolist(),
            "confusion_matrix": self.confusion_matrix.tolist(),
            "class_names": self.class_names,
            "feature_importances": (
                self.feature_importances.tolist() if self.feature_importances is not None else None
            ),
            "feature_names": self.feature_names,
            "cv_scores": (self.cv_scores.tolist() if self.cv_scores is not None else None),
            "roc_auc": self.roc_auc,
            "training_time": self.training_time,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "model_type": self.model_type,
            "model_params": self.model_params,
            "timestamp": self.timestamp,
            "annotations_file": self.annotations_file,
            "features_file": self.features_file,
        }


class ClassifierTrainer:
    """
    Trainer for cell phenotype classifiers.

    Provides training, evaluation, and prediction with scikit-learn classifiers.
    Supports multiple classifier types, cross-validation, hyperparameter tuning,
    and feature importance analysis.

    Attributes
    ----------
    model_type : str
        Name of classifier type
    model : BaseEstimator
        Trained classifier model
    class_names : list[str]
        Class names in order
    feature_names : list[str]
        Feature names
    training_result : ClassifierTrainingResult
        Results from last training

    Examples
    --------
    >>> trainer = ClassifierTrainer(model_type="random_forest")
    >>> trainer.fit(X_train, y_train, class_names=["healthy", "apoptotic"])
    >>> predictions = trainer.predict(X_test)
    >>> report = trainer.generate_report()
    """

    def __init__(
        self,
        model_type: str = "random_forest",
        model_params: dict[str, Any] | None = None,
        random_state: int = 42,
    ):
        """
        Initialize classifier trainer.

        Parameters
        ----------
        model_type : str
            Classifier type. Available: random_forest, extra_trees,
            gradient_boosting, adaboost, svm, logistic_regression, knn,
            xgboost (if installed), lightgbm (if installed)
        model_params : dict, optional
            Override default model parameters
        random_state : int
            Random seed for reproducibility
        """
        if model_type not in AVAILABLE_CLASSIFIERS:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(AVAILABLE_CLASSIFIERS.keys())}")

        self.model_type = model_type
        self.random_state = random_state

        # Get classifier configuration
        config = AVAILABLE_CLASSIFIERS[model_type]
        params = config["default_params"].copy()
        if model_params:
            params.update(model_params)
        if "random_state" in params:
            params["random_state"] = random_state

        self.model_params = params
        self.model: BaseEstimator | None = None
        self.class_names: list[str] = []
        self.feature_names: list[str] = []
        # Part of the model's CONTRACT, not a hyperparameter: a model trained
        # on per-batch normalized features must have the same transform
        # applied at predict time, derived from the plate being predicted.
        # It lives here rather than on LabelClassifier because BatchClassifier
        # holds a ClassifierTrainer — putting it on the other class made the
        # inference check `getattr(trainer, "batch_normalized", False)` read
        # False forever, silently disabling the correction.
        self.batch_normalized: bool = False
        self.training_manifest: dict | None = None
        self.training_result: ClassifierTrainingResult | None = None
        self.scaler: Any = None
        self.normalize_method: str = "none"

        logger.info(f"Initialized {model_type} classifier")

    def _create_model(self) -> BaseEstimator:
        """Create new model instance with current parameters."""
        config = AVAILABLE_CLASSIFIERS[self.model_type]
        return config["class"](**self.model_params)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_names: list[str] | None = None,
        feature_names: list[str] | None = None,
        cv_folds: int = 5,
        compute_cv: bool = True,
        groups: np.ndarray | None = None,
    ) -> ClassifierTrainingResult:
        """
        Train the classifier.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Class labels (n_samples,)
        class_names : list[str], optional
            Names for each class (in order of class IDs)
        feature_names : list[str], optional
            Names for each feature
        cv_folds : int
            Number of cross-validation folds
        compute_cv : bool
            Whether to compute cross-validation metrics
        groups : np.ndarray, optional
            Scene id of each row (``FeatureLoader.last_training_groups``). Cross-validation
            then holds out whole scenes, so the reported accuracy, confusion matrix and ROC
            describe unseen scenes rather than neighbours of training objects.

        Returns
        -------
        ClassifierTrainingResult
            Training results with metrics
        """
        import time
        import warnings

        start_time = time.time()

        # Validate inputs
        if len(X) != len(y):
            raise ValueError(f"X and y must have same length: {len(X)} vs {len(y)}")

        if len(X) < cv_folds:
            cv_folds = max(2, len(X) // 2)
            logger.warning(f"Reduced CV folds to {cv_folds} due to small sample size")

        # Validate class distribution and filter out classes with insufficient samples
        validation = validate_class_distribution(y, class_names=class_names, cv_folds=cv_folds)

        # Log warnings about class distribution
        for warn_msg in validation["warnings"]:
            logger.warning(warn_msg)
            warnings.warn(warn_msg, UserWarning, stacklevel=2)

        if not validation["can_train"]:
            raise ValueError(
                "Cannot train classifier: need at least 2 classes with samples. "
                f"Class distribution: {validation['class_counts']}"
            )

        # Filter data to only include valid classes
        valid_classes = validation["valid_classes"]
        excluded_classes = validation["excluded_classes"]

        if excluded_classes:
            logger.info(f"Excluding {len(excluded_classes)} class(es) with insufficient samples: {excluded_classes}")
            # Create mask for valid samples
            valid_mask = np.isin(y, valid_classes)
            X = X[valid_mask]
            y = y[valid_mask]
            logger.info(f"Filtered to {len(X)} samples from {len(valid_classes)} classes")

        # Disable CV if not enough samples per class
        if not validation["can_cv"] and compute_cv:
            logger.warning("Disabling cross-validation due to insufficient samples per class")
            compute_cv = False

        # Store metadata
        unique_y = sorted(np.unique(y))
        n_classes = len(unique_y)
        if class_names is None:
            class_names = [f"class_{i}" for i in unique_y]
        elif len(class_names) != n_classes:
            # class_names length doesn't match unique classes in y
            # This can happen if some classes have 0 samples
            # Fall back to using class_id_to_name from validation
            logger.warning(
                f"class_names length ({len(class_names)}) doesn't match "
                f"unique classes in y ({n_classes}). Using auto-generated names."
            )
            class_id_to_name = validation.get("class_id_to_name", {}) if validation else {}
            class_names = [class_id_to_name.get(c, f"class_{c}") for c in unique_y]
        # else: use class_names as provided (length matches)
        self.class_names = class_names

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        self.feature_names = feature_names

        logger.info(f"Training {self.model_type} on {len(X)} samples, {X.shape[1]} features, {n_classes} classes")

        # Cross-validation FIRST to get out-of-fold predictions for metrics
        # This provides realistic performance estimates (not overfitting to training data)
        cv_scores = None
        cv_predictions = None
        cv_probabilities = None
        roc_auc_scores = None
        unique_labels = sorted(np.unique(y))

        if compute_cv and len(X) >= cv_folds * 2:
            try:
                cv = make_cv_splitter(cv_folds, self.random_state, groups)
                cv_scores = cross_val_score(self._create_model(), X, y, cv=cv, groups=groups, scoring="accuracy")
                cv_predictions = cross_val_predict(self._create_model(), X, y, cv=cv, groups=groups)
                # Get cross-validated probabilities for ROC curves
                try:
                    cv_probabilities = cross_val_predict(
                        self._create_model(), X, y, cv=cv, groups=groups, method="predict_proba"
                    )
                except Exception:
                    # Some models don't support predict_proba
                    cv_probabilities = None

                logger.info(f"CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
            except Exception as e:
                if groups is not None:
                    raise ValueError(
                        f"Scene-grouped cross-validation failed: {e}. With few scenes a training fold can "
                        f"hold only one class (a scene missing a class the others have). Annotate every "
                        f"class in more scenes, or train without scene groups; metrics are not reported "
                        f"from training-set predictions because they would not be an evaluation estimate."
                    ) from e
                logger.warning(f"Cross-validation failed: {e}")

        # Create and train FINAL model on ALL data
        self.model = self._create_model()
        self.model.fit(X, y)

        # Feature importances (from final model trained on all data)
        feature_importances = None
        if hasattr(self.model, "feature_importances_"):
            feature_importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            # For linear models, use absolute coefficient magnitudes
            coef = self.model.coef_
            if coef.ndim > 1:
                feature_importances = np.mean(np.abs(coef), axis=0)
            else:
                feature_importances = np.abs(coef)

        # Compute metrics using CROSS-VALIDATED predictions (not training predictions!)
        # This gives realistic performance estimates
        if cv_predictions is not None:
            # Use CV predictions for metrics - these are out-of-fold predictions
            y_pred = cv_predictions
            logger.info("Computing metrics from cross-validated predictions (realistic estimate)")
        else:
            # Fall back to training predictions if CV failed
            y_pred = self.model.predict(X)
            logger.warning("Using training predictions for metrics (may be overly optimistic)")

        accuracy = accuracy_score(y, y_pred)
        balanced_acc = balanced_accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        recall = recall_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        f1 = f1_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        cm = confusion_matrix(y, y_pred, labels=unique_labels)

        # Compute ROC AUC scores if we have probabilities
        if cv_probabilities is not None and len(unique_labels) >= 2:
            try:
                from sklearn.preprocessing import label_binarize

                # Binarize labels for one-vs-rest ROC
                y_bin = label_binarize(y, classes=unique_labels)
                if y_bin.shape[1] == 1:
                    # Binary classification - use column directly
                    y_bin = np.hstack([1 - y_bin, y_bin])

                roc_auc_scores = {}
                for i, cls_id in enumerate(unique_labels):
                    if i < cv_probabilities.shape[1]:
                        try:
                            auc = roc_auc_score(y_bin[:, i], cv_probabilities[:, i])
                            cls_name = class_names[i] if i < len(class_names) else f"class_{cls_id}"
                            roc_auc_scores[cls_name] = float(auc)
                        except Exception:
                            pass

                # Compute macro average
                if roc_auc_scores:
                    roc_auc_scores["macro_avg"] = float(np.mean(list(roc_auc_scores.values())))
            except Exception as e:
                logger.warning(f"ROC AUC computation failed: {e}")

        training_time = time.time() - start_time

        # Create result with all evaluation data
        self.training_result = ClassifierTrainingResult(
            accuracy=accuracy,
            balanced_accuracy=balanced_acc,
            precision=precision,
            recall=recall,
            f1=f1,
            confusion_matrix=cm,
            class_names=class_names,
            feature_importances=feature_importances,
            feature_names=feature_names,
            cv_scores=cv_scores,
            cv_predictions=cv_predictions,
            cv_probabilities=cv_probabilities,
            y_true=y,  # Store true labels for evaluation plots
            training_time=training_time,
            n_samples=len(X),
            n_features=X.shape[1],
            model_type=self.model_type,
            model_params=self.model_params,
            roc_auc=roc_auc_scores,
        )

        logger.info(
            f"Training complete: accuracy={accuracy:.3f}, "
            f"balanced_accuracy={balanced_acc:.3f}, time={training_time:.2f}s"
        )

        return self.training_result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)

        Returns
        -------
        np.ndarray
            Predicted class labels
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)

        Returns
        -------
        np.ndarray
            Class probabilities (n_samples, n_classes)
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        if not hasattr(self.model, "predict_proba"):
            raise RuntimeError(f"Model {self.model_type} does not support predict_proba")

        return self.model.predict_proba(X)

    def predict_with_confidence(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with confidence scores.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix

        Returns
        -------
        predictions : np.ndarray
            Predicted class labels
        confidences : np.ndarray
            Confidence scores (max probability)
        probabilities : np.ndarray
            Full probability matrix
        """
        if _predict_is_argmax_of_proba(self.model):
            # One pass: these models' predict() *is* classes_.take(argmax(
            # predict_proba)), so computing the probabilities once gives the
            # identical labels (ties resolve to the first class either way).
            probabilities = self.predict_proba(X)
            predictions = self.model.classes_.take(np.argmax(probabilities, axis=1), axis=0)
            return predictions, probabilities.max(axis=1), probabilities

        predictions = self.predict(X)

        if hasattr(self.model, "predict_proba"):
            # A genuine predict_proba failure propagates: only the absence of the
            # method means "this model cannot estimate probabilities".
            probabilities = self.predict_proba(X)
            confidences = probabilities.max(axis=1)
        else:
            # Fall back to a one-hot matrix with uniform confidence. Columns follow
            # ``model.classes_`` -- the order predict_proba would use, and the order
            # ``class_names`` was built in -- so a prediction is mapped through its
            # label instead of being used as a column index. Class ids need not be
            # zero-based (CellAnnotationManager numbers classes from 1), and indexing
            # by the label ran off the end of the matrix.
            model_classes = getattr(self.model, "classes_", np.arange(len(self.class_names)))
            column_of_class: dict[Any, int] = {cls: col for col, cls in enumerate(model_classes)}
            confidences = np.ones(len(predictions))
            probabilities = np.zeros((len(predictions), len(model_classes)))
            for i, pred in enumerate(predictions):
                probabilities[i, column_of_class[pred]] = 1.0

        return predictions, confidences, probabilities

    def tune_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: dict | None = None,
        cv_folds: int = 5,
        scoring: str = "accuracy",
        n_jobs: int = -1,
        groups: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Tune hyperparameters using grid search.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix
        y : np.ndarray
            Class labels
        param_grid : dict, optional
            Parameters to search. Uses default grid if None.
        cv_folds : int
            Number of CV folds
        scoring : str
            Scoring metric
        n_jobs : int
            Number of parallel jobs
        groups : np.ndarray, optional
            Scene id of each row. When given, whole scenes are held out together, so the
            chosen parameters are not tuned on leakage between neighbouring objects.

        Returns
        -------
        dict
            Best parameters found
        """
        if param_grid is None:
            param_grid = AVAILABLE_CLASSIFIERS[self.model_type].get("param_grid", {})

        if not param_grid:
            logger.warning("No parameter grid defined for hyperparameter tuning")
            return self.model_params

        logger.info(f"Starting hyperparameter search with {cv_folds}-fold CV")

        cv = make_cv_splitter(cv_folds, self.random_state, groups)

        grid_search = GridSearchCV(
            self._create_model(),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=True,
            verbose=1,
        )

        grid_search.fit(X, y, groups=groups)

        # Update model with best parameters
        self.model_params.update(grid_search.best_params_)
        self.model = grid_search.best_estimator_

        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

        return grid_search.best_params_

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, Any]:
        """
        Evaluate model on test data.

        Parameters
        ----------
        X : np.ndarray
            Test feature matrix
        y : np.ndarray
            True class labels

        Returns
        -------
        dict
            Evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        y_pred = self.predict(X)

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y, y_pred),
            "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
            "classification_report": classification_report(y, y_pred, target_names=self.class_names, zero_division=0),
        }

        # Add ROC AUC for binary or multiclass with probability support
        try:
            y_proba = self.predict_proba(X)
            if len(self.class_names) == 2:
                metrics["roc_auc"] = roc_auc_score(y, y_proba[:, 1])
            else:
                metrics["roc_auc_ovr"] = roc_auc_score(y, y_proba, multi_class="ovr", average="macro")
        except Exception:
            pass

        return metrics

    def get_feature_importance_df(self) -> pd.DataFrame | None:
        """
        Get feature importances as DataFrame.

        Returns
        -------
        pd.DataFrame or None
            DataFrame with feature names and importance scores, sorted by importance
        """
        if self.training_result is None or self.training_result.feature_importances is None:
            return None

        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": self.training_result.feature_importances,
            }
        )

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def get_top_features(self, n_features: int) -> list[str]:
        """
        Get names of top N most important features.

        Parameters
        ----------
        n_features : int
            Number of top features to return

        Returns
        -------
        list[str]
            Names of top N features sorted by importance
        """
        importance_df = self.get_feature_importance_df()
        if importance_df is None:
            # Fallback: return first n feature names (or empty list if none)
            return list(self.feature_names[:n_features]) if self.feature_names else []

        return importance_df.head(n_features)["feature"].tolist()

    def get_roc_curve_data(self) -> dict[str, dict] | None:
        """
        Get ROC curve data for plotting.

        Returns dict with FPR, TPR, and AUC for each class (one-vs-rest).

        Returns
        -------
        dict or None
            ROC curve data per class: {class_name: {"fpr": [], "tpr": [], "auc": float}}
        """
        if self.training_result is None:
            return None

        result = self.training_result
        if result.cv_probabilities is None or result.y_true is None:
            return None

        try:
            from sklearn.metrics import auc, roc_curve
            from sklearn.preprocessing import label_binarize

            y_true = result.y_true
            y_proba = result.cv_probabilities
            unique_labels = sorted(np.unique(y_true))

            # Binarize labels for one-vs-rest
            y_bin = label_binarize(y_true, classes=unique_labels)
            if y_bin.shape[1] == 1:
                # Binary classification
                y_bin = np.hstack([1 - y_bin, y_bin])

            roc_data = {}
            for i, _cls_id in enumerate(unique_labels):
                if i < y_proba.shape[1] and i < len(result.class_names):
                    cls_name = result.class_names[i]
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    roc_data[cls_name] = {
                        "fpr": fpr.tolist(),
                        "tpr": tpr.tolist(),
                        "auc": float(roc_auc),
                    }

            return roc_data

        except Exception as e:
            logger.warning(f"Failed to compute ROC curves: {e}")
            return None

    def get_evaluation_summary(self) -> dict[str, Any] | None:
        """
        Get comprehensive evaluation summary for display.

        Returns
        -------
        dict or None
            Summary including metrics, confusion matrix, ROC data, feature importance
        """
        if self.training_result is None:
            return None

        result = self.training_result
        summary = {
            "accuracy": result.accuracy,
            "balanced_accuracy": result.balanced_accuracy,
            "cv_accuracy_mean": float(result.cv_scores.mean()) if result.cv_scores is not None else None,
            "cv_accuracy_std": float(result.cv_scores.std()) if result.cv_scores is not None else None,
            "class_names": result.class_names,
            "per_class_metrics": [],
            "confusion_matrix": result.confusion_matrix.tolist(),
            "n_samples": result.n_samples,
            "n_features": result.n_features,
            "model_type": result.model_type,
            "roc_auc": result.roc_auc,
            "roc_curves": self.get_roc_curve_data(),
        }

        # Per-class metrics table
        for i, cls_name in enumerate(result.class_names):
            if i < len(result.precision):
                summary["per_class_metrics"].append(
                    {
                        "class": cls_name,
                        "precision": float(result.precision[i]),
                        "recall": float(result.recall[i]),
                        "f1": float(result.f1[i]),
                        "auc": result.roc_auc.get(cls_name) if result.roc_auc else None,
                    }
                )

        # Ranked features. Every feature the model was actually trained on,
        # not a fixed 20 — training with "top 50" used to produce a report
        # naming 20 of them, so the record of which features the model used
        # was incomplete precisely when feature selection made it matter.
        importance_df = self.get_feature_importance_df()
        if importance_df is not None:
            summary["top_features"] = importance_df.to_dict("records")
            summary["n_features"] = int(len(importance_df))

        return summary

    def export_feature_importance(
        self,
        path: str | Path,
        selected_features: list[str] | None = None,
    ) -> Path | None:
        """Write the full ranked feature list to CSV. Returns the path written.

        Columns: ``rank``, ``feature``, ``importance``, ``selected``.

        The ranking lives in the model pickle but nothing wrote it out, and
        both the report summary and the GUI table stopped at 20 rows — so a
        model trained on the top 50 features had no artifact recording which
        50, which is what a methods section and any cross-run comparison need.

        When feature selection ran, call this on the PRELIMINARY trainer and
        pass the chosen names as ``selected_features``. That trainer ranked
        every candidate, so the CSV shows what was rejected and by how little;
        the final trainer only ever saw the survivors. With
        ``selected_features`` omitted every row is marked selected, which is
        correct for a run that used all its features.

        Returns None when the model exposes no importances (some estimators
        do not), rather than writing a misleading empty file.

        Call this during the training run. ``ClassifierTrainer.load`` does not
        restore ``training_result``, so a reloaded trainer has no importances
        to export and this returns None — which reads as "this model type has
        none" rather than "the ranking was not saved".
        """
        importance_df = self.get_feature_importance_df()
        if importance_df is None:
            logger.warning("No feature importances available; skipping feature_importance.csv")
            return None

        df = importance_df.copy()
        if selected_features is None:
            df["selected"] = True
        else:
            chosen = set(selected_features)
            df["selected"] = df["feature"].isin(chosen)

        df.insert(0, "rank", range(1, len(df) + 1))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Wrote {len(df)} ranked features ({int(df['selected'].sum())} selected) to {path}")
        return path

    def compute_feature_selection_curve(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_counts: list[int] | None = None,
        cv_folds: int = 5,
        progress_callback: Callable[..., None] | None = None,
        groups: np.ndarray | None = None,
    ) -> dict[str, list]:
        """
        Compute CV accuracy for different numbers of top features.

        This helps identify the optimal number of features where accuracy saturates.

        Parameters
        ----------
        X : np.ndarray
            Full feature matrix
        y : np.ndarray
            Class labels
        feature_counts : list[int], optional
            Numbers of features to test. If None, uses logarithmic spacing.
        cv_folds : int
            Number of CV folds
        progress_callback : callable, optional
            Function(current, total, message) for progress updates
        groups : np.ndarray, optional
            Scene id of each row; whole scenes are held out together in every fold.

        Returns
        -------
        dict with keys:
            - n_features: list of feature counts tested
            - cv_accuracy_mean: list of mean CV accuracies
            - cv_accuracy_std: list of CV accuracy standard deviations
            - balanced_accuracy: list of balanced accuracies
        """
        n_total_features = X.shape[1]

        # Default feature counts: logarithmic spacing from 5 to all features
        if feature_counts is None:
            # Create roughly 10-15 points
            feature_counts = sorted(
                {
                    5,
                    10,
                    15,
                    20,
                    30,
                    50,
                    75,
                    100,
                    150,
                    200,
                    300,
                    n_total_features // 4,
                    n_total_features // 2,
                    n_total_features,
                }
            )
            feature_counts = [n for n in feature_counts if 5 <= n <= n_total_features]

        # First train on all features to get importance ranking
        if self.model is None or self.training_result is None:
            logger.info("Training initial model to get feature importances...")
            self.fit(X, y, cv_folds=cv_folds, compute_cv=False)

        importance_df = self.get_feature_importance_df()
        if importance_df is None:
            logger.warning("Cannot compute feature selection curve - no feature importances")
            return {"n_features": [], "cv_accuracy_mean": [], "cv_accuracy_std": [], "balanced_accuracy": []}

        # Get feature ranking by importance
        ranked_features = importance_df["feature"].tolist()

        results: dict[str, list[float]] = {
            "n_features": [],
            "cv_accuracy_mean": [],
            "cv_accuracy_std": [],
            "balanced_accuracy": [],
        }

        cv = make_cv_splitter(cv_folds, self.random_state, groups)

        for i, n_features in enumerate(feature_counts):
            if progress_callback:
                progress_callback(i + 1, len(feature_counts), f"Testing {n_features} features...")

            # Select top N features
            selected_features = ranked_features[:n_features]
            feature_indices = [self.feature_names.index(f) for f in selected_features if f in self.feature_names]

            if len(feature_indices) == 0:
                continue

            X_subset = X[:, feature_indices]

            try:
                # Compute CV scores
                cv_scores = cross_val_score(self._create_model(), X_subset, y, cv=cv, groups=groups, scoring="accuracy")
                cv_predictions = cross_val_predict(self._create_model(), X_subset, y, cv=cv, groups=groups)
                balanced_acc = balanced_accuracy_score(y, cv_predictions)

                results["n_features"].append(n_features)
                results["cv_accuracy_mean"].append(float(cv_scores.mean()))
                results["cv_accuracy_std"].append(float(cv_scores.std()))
                results["balanced_accuracy"].append(float(balanced_acc))

                logger.info(f"  {n_features} features: CV accuracy = {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

            except Exception as e:
                logger.warning(f"Failed for {n_features} features: {e}")
                continue

        return results

    def save(self, path: str | Path) -> None:
        """
        Save trained model to file.

        Parameters
        ----------
        path : str or Path
            Output file path (pickle format)
        """
        if self.model is None:
            raise RuntimeError("No trained model to save")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            "model": self.model,
            "model_type": self.model_type,
            "model_params": self.model_params,
            "class_names": self.class_names,
            "feature_names": self.feature_names,
            "training_result": (self.training_result.to_dict() if self.training_result else None),
            "scaler": self.scaler,
            "normalize_method": self.normalize_method,
            "batch_normalized": self.batch_normalized,
            "training_manifest": self.training_manifest,
            "version": "1.0",
            "timestamp": datetime.now().isoformat(),
        }

        with open(path, "wb") as f:
            pickle.dump(save_data, f)

        logger.info(f"Saved model to {path}")

    @classmethod
    def load(cls, path: str | Path) -> ClassifierTrainer:
        """
        Load trained model from file.

        Parameters
        ----------
        path : str or Path
            Input file path

        Returns
        -------
        ClassifierTrainer
            Loaded trainer with model
        """
        path = Path(path)

        with open(path, "rb") as f:
            data = pickle.load(f)

        trainer = cls(
            model_type=data["model_type"],
            model_params=data["model_params"],
        )
        trainer.model = data["model"]
        trainer.class_names = data["class_names"]
        trainer.feature_names = data["feature_names"]
        trainer.scaler = data.get("scaler")
        trainer.normalize_method = data.get("normalize_method", "none")
        # Absent in bundles written before pooling existed; False is what they
        # meant and the only safe default — applying a transform the model was
        # not trained with is the worse error.
        trainer.batch_normalized = bool(data.get("batch_normalized", False))
        trainer.training_manifest = data.get("training_manifest")

        logger.info(f"Loaded {data['model_type']} model from {path}")
        return trainer

    def save_metadata(self, path: str | Path) -> None:
        """
        Save training metadata and results to JSON.

        Parameters
        ----------
        path : str or Path
            Output file path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "model_type": self.model_type,
            "model_params": self.model_params,
            "class_names": self.class_names,
            "feature_names": self.feature_names,
            "training_result": (self.training_result.to_dict() if self.training_result else None),
            "timestamp": datetime.now().isoformat(),
        }

        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved metadata to {path}")

    @staticmethod
    def list_available_classifiers() -> dict[str, str]:
        """
        List available classifier types with descriptions.

        Returns
        -------
        dict
            Mapping of classifier name to description
        """
        return {name: config["description"] for name, config in AVAILABLE_CLASSIFIERS.items()}

    def __repr__(self) -> str:
        """String representation."""
        trained = "trained" if self.model is not None else "untrained"
        return f"ClassifierTrainer(model_type='{self.model_type}', {trained})"
