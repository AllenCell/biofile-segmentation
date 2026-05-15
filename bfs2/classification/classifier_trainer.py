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

Inspired by CellProfiler Analyst's classification approach.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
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
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


# Available classifier configurations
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
            "min_samples_leaf": [1, 2, 4],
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
            "multi_class": "multinomial",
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


@dataclass
class TrainingResult:
    """Results from classifier training.

    Attributes
    ----------
    accuracy : float
        Overall classification accuracy
    balanced_accuracy : float
        Balanced accuracy (average of class recalls)
    precision : np.ndarray
        Per-class precision scores
    recall : np.ndarray
        Per-class recall scores
    f1 : np.ndarray
        Per-class F1 scores
    confusion_matrix : np.ndarray
        Confusion matrix
    class_names : list[str]
        Class names in order
    feature_importances : Optional[np.ndarray]
        Feature importance scores (if available)
    feature_names : list[str]
        Feature names
    cv_scores : Optional[np.ndarray]
        Cross-validation scores
    cv_predictions : Optional[np.ndarray]
        Cross-validated predictions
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
    training_time: float = 0.0
    n_samples: int = 0
    n_features: int = 0
    model_type: str = ""
    model_params: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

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
                self.feature_importances.tolist()
                if self.feature_importances is not None
                else None
            ),
            "feature_names": self.feature_names,
            "cv_scores": (
                self.cv_scores.tolist() if self.cv_scores is not None else None
            ),
            "training_time": self.training_time,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "model_type": self.model_type,
            "model_params": self.model_params,
            "timestamp": self.timestamp,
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
    training_result : TrainingResult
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
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available: {list(AVAILABLE_CLASSIFIERS.keys())}"
            )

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
        self.training_result: TrainingResult | None = None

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
    ) -> TrainingResult:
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

        Returns
        -------
        TrainingResult
            Training results with metrics
        """
        import time

        start_time = time.time()

        # Validate inputs
        if len(X) != len(y):
            raise ValueError(f"X and y must have same length: {len(X)} vs {len(y)}")

        if len(X) < cv_folds:
            cv_folds = max(2, len(X) // 2)
            logger.warning(f"Reduced CV folds to {cv_folds} due to small sample size")

        # Store metadata
        n_classes = len(np.unique(y))
        if class_names is None:
            class_names = [f"class_{i}" for i in range(n_classes)]
        self.class_names = class_names

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        self.feature_names = feature_names

        logger.info(
            f"Training {self.model_type} on {len(X)} samples, "
            f"{X.shape[1]} features, {n_classes} classes"
        )

        # Create and train model
        self.model = self._create_model()
        self.model.fit(X, y)

        # Predictions on training data
        y_pred = self.model.predict(X)

        # Compute metrics
        accuracy = accuracy_score(y, y_pred)
        balanced_acc = balanced_accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, average=None, zero_division=0)
        recall = recall_score(y, y_pred, average=None, zero_division=0)
        f1 = f1_score(y, y_pred, average=None, zero_division=0)
        cm = confusion_matrix(y, y_pred)

        # Feature importances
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

        # Cross-validation
        cv_scores = None
        cv_predictions = None
        if compute_cv and len(X) >= cv_folds * 2:
            try:
                cv = StratifiedKFold(
                    n_splits=cv_folds, shuffle=True, random_state=self.random_state
                )
                cv_scores = cross_val_score(
                    self._create_model(), X, y, cv=cv, scoring="accuracy"
                )
                cv_predictions = cross_val_predict(
                    self._create_model(), X, y, cv=cv
                )
                logger.info(
                    f"CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})"
                )
            except Exception as e:
                logger.warning(f"Cross-validation failed: {e}")

        training_time = time.time() - start_time

        # Create result
        self.training_result = TrainingResult(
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
            training_time=training_time,
            n_samples=len(X),
            n_features=X.shape[1],
            model_type=self.model_type,
            model_params=self.model_params,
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

    def predict_with_confidence(
        self,
        X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        predictions = self.predict(X)

        try:
            probabilities = self.predict_proba(X)
            confidences = probabilities.max(axis=1)
        except Exception:
            # Fall back to uniform confidence for models without proba
            confidences = np.ones(len(predictions))
            probabilities = np.zeros((len(predictions), len(self.class_names)))
            for i, pred in enumerate(predictions):
                probabilities[i, pred] = 1.0

        return predictions, confidences, probabilities

    def tune_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: dict | None = None,
        cv_folds: int = 5,
        scoring: str = "accuracy",
        n_jobs: int = -1,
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

        cv = StratifiedKFold(
            n_splits=cv_folds, shuffle=True, random_state=self.random_state
        )

        grid_search = GridSearchCV(
            self._create_model(),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=True,
            verbose=1,
        )

        grid_search.fit(X, y)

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
            "classification_report": classification_report(
                y, y_pred, target_names=self.class_names, zero_division=0
            ),
        }

        # Add ROC AUC for binary or multiclass with probability support
        try:
            y_proba = self.predict_proba(X)
            if len(self.class_names) == 2:
                metrics["roc_auc"] = roc_auc_score(y, y_proba[:, 1])
            else:
                metrics["roc_auc_ovr"] = roc_auc_score(
                    y, y_proba, multi_class="ovr", average="macro"
                )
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

        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.training_result.feature_importances,
        })

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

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
            "training_result": (
                self.training_result.to_dict() if self.training_result else None
            ),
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
            "training_result": (
                self.training_result.to_dict() if self.training_result else None
            ),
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
        return {
            name: config["description"]
            for name, config in AVAILABLE_CLASSIFIERS.items()
        }

    def __repr__(self) -> str:
        """String representation."""
        trained = "trained" if self.model is not None else "untrained"
        return f"ClassifierTrainer(model_type='{self.model_type}', {trained})"
