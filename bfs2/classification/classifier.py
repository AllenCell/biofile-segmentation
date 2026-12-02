"""
GPU-accelerated classifier for multi-class label prediction.

Uses cuML RandomForest when available, falls back to sklearn.
Designed to keep entire pipeline on GPU when used with GPU-accelerated
cp_measure features. Works with any annotation template for flexible
supervised classification tasks.

Trust boundary for saved models
-------------------------------
``LabelClassifier.save``/``load`` use ``pickle``, which executes arbitrary code
on load. The trust boundary is therefore the **filesystem path**: a ``.pkl``
that reaches ``load`` is trusted to the same degree as the code in this repo.

That is acceptable here because these artifacts are produced by this pipeline
(``train_classifier`` -> ``save``) and read back from the operator's own
project tree; nothing accepts a model over the network or from an untrusted
upload. If that ever changes — a model registry, a download URL, a
service-uploaded model — this call must move to a non-executing format
(skl2onnx, or a JSON/NPZ dump of the forest) before the feature ships.

``load`` still validates the bundle's shape so a *wrong* file (the common real
failure: ``cls_model_file`` pointed at some other pickle) fails with a message
naming the path, not an opaque ``TypeError`` from a later subscript.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.xp import HAS_CUPY

logger = logging.getLogger(__name__)

# Check for cuML availability
try:
    import cupy as cp
    from cuml.ensemble import RandomForestClassifier as cuMLRandomForest
    from cuml.preprocessing import LabelEncoder as cuMLLabelEncoder

    # cuML is GPU-only, and importing it does not prove a device is usable, so
    # require the shared probe too rather than failing later inside fit().
    HAS_CUML = HAS_CUPY
    CUML_UNAVAILABLE_REASON: str | None = (
        None if HAS_CUPY else "CuPy is installed but no usable CUDA device was found; using the CPU backend."
    )
except ImportError as exc:
    HAS_CUML = False
    CUML_UNAVAILABLE_REASON = (
        f"{exc}. Install cuml-cu13 (Linux only; it needs cupy) to enable the GPU RandomForest backend."
    )
    cp = None
    cuMLRandomForest = None
    cuMLLabelEncoder = None

# sklearn fallback
try:
    from sklearn.ensemble import RandomForestClassifier as sklearnRandomForest
    from sklearn.preprocessing import LabelEncoder as sklearnLabelEncoder

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    sklearnRandomForest = None
    sklearnLabelEncoder = None


# Rows uploaded to the GPU per prediction call, as float32 bytes.
GPU_PREDICT_BLOCK_BYTES = 256 << 20


def check_cuml_available() -> bool:
    """Check if cuML is available for GPU-accelerated classification.

    This is the only answer any caller may use: a partial install whose
    ``cuml`` imports but whose estimators do not is False here, and
    ``CUML_UNAVAILABLE_REASON`` names the import that actually failed.
    """
    return HAS_CUML


def check_sklearn_available() -> bool:
    """Check if sklearn is available for CPU classification."""
    return HAS_SKLEARN


@dataclass
class ClassifierConfig:
    """Configuration for the label classifier."""

    # Model parameters
    n_estimators: int = 100
    max_depth: int = 16
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: str | float = "sqrt"
    random_state: int = 42

    # Training parameters
    test_size: float = 0.2
    stratify: bool = True

    # GPU settings
    use_gpu: bool = True
    n_streams: int = 4  # cuML parallel streams

    # Feature selection
    feature_columns: list[str] = field(default_factory=list)
    exclude_columns: list[str] = field(
        default_factory=lambda: [
            "object_id",
            "track_id",
            "timepoint",
            "label",
            "annotation",
            "class",
            "predicted_class",
            "prediction_confidence",
        ]
    )


class LabelClassifier:
    """
    GPU-accelerated random forest classifier for multi-class label prediction.

    Automatically uses cuML (GPU) when available, falls back to sklearn (CPU).
    Designed to work with CuPy arrays from GPU-accelerated feature extraction.
    Works with any annotation template for flexible supervised classification.

    Parameters
    ----------
    config : ClassifierConfig, optional
        Classifier configuration
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode. If None, auto-detect.
    class_names : list[str], optional
        List of class names (from annotation template)

    Examples
    --------
    >>> classifier = LabelClassifier()
    >>> classifier.fit(features_df, labels)
    >>> predictions = classifier.predict(new_features)
    >>> probabilities = classifier.predict_proba(new_features)
    """

    def __init__(
        self,
        config: ClassifierConfig | None = None,
        use_gpu: bool | None = None,
        class_names: list[str] | None = None,
    ):
        self.config = config or ClassifierConfig()
        self._class_names = class_names or []

        # Determine backend
        if use_gpu is None:
            use_gpu = self.config.use_gpu and HAS_CUML

        self._use_gpu = use_gpu and HAS_CUML
        self._model = None
        self._label_encoder = None
        self._feature_columns: list[str] = []
        self._is_fitted = False
        self._feature_importances = None
        self.scaler: Any = None
        self.normalize_method: str = "none"

        # Initialize backend
        if self._use_gpu:
            logger.info("Using cuML GPU backend for classification")
            self._init_cuml()
        elif HAS_SKLEARN:
            logger.info("Using sklearn CPU backend for classification")
            self._init_sklearn()
        else:
            raise ImportError("No classification backend available. Install cuml-cu13 (GPU) or scikit-learn (CPU).")

    def _init_cuml(self):
        """Initialize cuML GPU model."""
        self._model = cuMLRandomForest(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            min_samples_leaf=self.config.min_samples_leaf,
            max_features=self.config.max_features,
            random_state=self.config.random_state,
            n_streams=self.config.n_streams,
        )
        self._label_encoder = cuMLLabelEncoder()

    def _init_sklearn(self):
        """Initialize sklearn CPU model."""
        self._model = sklearnRandomForest(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            min_samples_leaf=self.config.min_samples_leaf,
            max_features=self.config.max_features,
            random_state=self.config.random_state,
            n_jobs=-1,  # Use all CPU cores
        )
        self._label_encoder = sklearnLabelEncoder()

    @property
    def is_gpu(self) -> bool:
        """Check if using GPU backend."""
        return self._use_gpu

    @property
    def is_fitted(self) -> bool:
        """Check if model is trained."""
        return self._is_fitted

    @property
    def feature_importances(self) -> np.ndarray | None:
        """Get feature importances after fitting."""
        return self._feature_importances

    @property
    def feature_columns(self) -> list[str]:
        """Get feature column names used for training."""
        return self._feature_columns

    @property
    def classes(self) -> np.ndarray | None:
        """Get class labels."""
        if self._label_encoder is None:
            return None
        if self._use_gpu:
            return cp.asnumpy(self._label_encoder.classes_)
        return self._label_encoder.classes_

    @property
    def class_names(self) -> list[str]:
        """Get class names from template or encoder."""
        if self._class_names:
            return self._class_names
        if self.classes is not None:
            return list(self.classes)
        return []

    def _prepare_features(
        self,
        X: np.ndarray | Any,  # Any for cupy array or DataFrame
        fit_columns: bool = False,
    ) -> np.ndarray:
        """
        Prepare features for training/prediction.

        Handles pandas DataFrame, numpy array, and cupy array inputs.
        """
        import pandas as pd

        # Handle DataFrame
        if isinstance(X, pd.DataFrame):
            if fit_columns or not self._feature_columns:
                # Determine feature columns
                if self.config.feature_columns:
                    self._feature_columns = [c for c in self.config.feature_columns if c in X.columns]
                else:
                    self._feature_columns = [
                        c
                        for c in X.columns
                        if c not in self.config.exclude_columns
                        and X[c].dtype in [np.float32, np.float64, np.int32, np.int64]
                    ]

            X = X[self._feature_columns].values.astype(np.float32)

        # Handle cupy array
        if HAS_CUML and hasattr(X, "__cuda_array_interface__"):
            if not self._use_gpu:
                X = cp.asnumpy(X)
        elif self._use_gpu:
            X = cp.asarray(X.astype(np.float32))
        else:
            X = np.asarray(X, dtype=np.float32)

        # Handle NaN/Inf
        if self._use_gpu:
            X = cp.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Apply normalization if model was trained with normalized features
        if not fit_columns and self.scaler is not None:
            if self._use_gpu:
                X = cp.asarray(self.scaler.transform(cp.asnumpy(X)))
            else:
                X = self.scaler.transform(X)

        return X

    def _prepare_labels(self, y: np.ndarray | list, fit: bool = False) -> np.ndarray:
        """Prepare labels for training."""
        assert self._label_encoder is not None, "Classifier not initialized"
        y = np.asarray(y)

        if fit:
            y_encoded = self._label_encoder.fit_transform(y)
        else:
            y_encoded = self._label_encoder.transform(y)

        if self._use_gpu:
            return cp.asarray(y_encoded)
        return y_encoded

    def fit(
        self, X: np.ndarray | Any, y: np.ndarray | list, sample_weight: np.ndarray | None = None
    ) -> LabelClassifier:
        """
        Train the classifier.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix (n_samples, n_features)
        y : array-like
            Target labels (n_samples,)
        sample_weight : array-like, optional
            Sample weights for training

        Returns
        -------
        self : LabelClassifier
            Fitted classifier
        """
        X_prepared = self._prepare_features(X, fit_columns=True)
        y_prepared = self._prepare_labels(y, fit=True)

        logger.info(
            f"Training classifier with {X_prepared.shape[0]} samples, "
            f"{X_prepared.shape[1]} features, {len(np.unique(y))} classes"
        )

        assert self._model is not None, "Classifier model not initialized"

        if sample_weight is not None:
            if self._use_gpu:
                sample_weight = cp.asarray(sample_weight)
            self._model.fit(X_prepared, y_prepared, sample_weight=sample_weight)
        else:
            self._model.fit(X_prepared, y_prepared)

        # Store feature importances
        importances = self._model.feature_importances_
        if self._use_gpu:
            importances = cp.asnumpy(importances)
        self._feature_importances = importances

        self._is_fitted = True
        logger.info("Classifier training complete")

        return self

    def predict(self, X: np.ndarray | Any) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix (n_samples, n_features)

        Returns
        -------
        y_pred : ndarray
            Predicted class labels
        """
        if not self._is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")

        assert self._model is not None, "Classifier model not initialized"
        assert self._label_encoder is not None, "Label encoder not initialized"

        y_pred_encoded = self._model_output(X, "predict")
        y_pred = self._label_encoder.inverse_transform(y_pred_encoded.astype(int))

        return y_pred

    def predict_proba(self, X: np.ndarray | Any) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix (n_samples, n_features)

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities
        """
        if not self._is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")

        assert self._model is not None, "Classifier model not initialized"

        return self._model_output(X, "predict_proba")

    def _model_output(self, X: np.ndarray | Any, method: str) -> np.ndarray:
        """``self._model.<method>`` of the prepared ``X``, as a host array.

        On the GPU the rows are uploaded in blocks of ``GPU_PREDICT_BLOCK_BYTES``
        (float32) rather than all at once, so a table of any length fits the
        device; each row's output does not depend on its neighbours. The CPU
        backend predicts in one call, as it always has.
        """
        assert self._model is not None, "Classifier model not initialized"
        if not self._use_gpu:
            return getattr(self._model, method)(self._prepare_features(X))
        n_columns = len(self._feature_columns) or (X.shape[1] if len(getattr(X, "shape", ())) > 1 else 1)
        rows = max(1, GPU_PREDICT_BLOCK_BYTES // (4 * max(1, n_columns)))
        pieces = []
        for start in range(0, len(X), rows):
            block = X.iloc[start : start + rows] if hasattr(X, "iloc") else X[start : start + rows]
            pieces.append(cp.asnumpy(getattr(self._model, method)(self._prepare_features(block))))
        if not pieces:
            return cp.asnumpy(getattr(self._model, method)(self._prepare_features(X)))
        return np.concatenate(pieces)

    def predict_with_confidence(self, X: np.ndarray | Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict class labels with confidence scores.

        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix

        Returns
        -------
        y_pred : ndarray
            Predicted class labels
        confidence : ndarray
            Confidence scores (max probability)
        """
        proba = self.predict_proba(X)
        y_pred = self.predict(X)
        confidence = np.max(proba, axis=1)

        return y_pred, confidence

    def save(self, path: str | Path) -> None:
        """
        Save the classifier to disk.

        Parameters
        ----------
        path : str or Path
            Output path (will create .pkl and .json files)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = path.with_suffix(".pkl")
        with open(model_path, "wb") as f:
            if self._use_gpu:
                import warnings

                warnings.warn("Saving cuML model - will load as sklearn for compatibility", stacklevel=2)
            pickle.dump(
                {
                    "model": self._model,
                    "label_encoder": self._label_encoder,
                    "feature_columns": self._feature_columns,
                    "feature_importances": self._feature_importances,
                    "is_fitted": self._is_fitted,
                    "use_gpu": self._use_gpu,
                    "class_names": self._class_names,
                    "scaler": self.scaler,
                    "normalize_method": self.normalize_method,
                },
                f,
            )

        # Save config as JSON
        config_path = path.with_suffix(".json")
        config_dict = {
            "n_estimators": self.config.n_estimators,
            "max_depth": self.config.max_depth,
            "min_samples_split": self.config.min_samples_split,
            "min_samples_leaf": self.config.min_samples_leaf,
            "max_features": self.config.max_features,
            "random_state": self.config.random_state,
            "feature_columns": self._feature_columns,
            "class_names": self._class_names,
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        logger.info(f"Saved classifier to {model_path}")

    @classmethod
    def load(cls, path: str | Path, use_gpu: bool | None = None) -> LabelClassifier:
        """
        Load a classifier from disk.

        Parameters
        ----------
        path : str or Path
            Path to saved classifier
        use_gpu : bool, optional
            Force GPU or CPU mode

        Returns
        -------
        classifier : LabelClassifier
            Loaded classifier
        """
        path = Path(path)
        model_path = path.with_suffix(".pkl")
        config_path = path.with_suffix(".json")

        # Load config
        if config_path.exists():
            with open(config_path) as f:
                config_dict = json.load(f)
            config = ClassifierConfig(**{k: v for k, v in config_dict.items() if hasattr(ClassifierConfig, k)})
            class_names = config_dict.get("class_names", [])
        else:
            config = ClassifierConfig()
            class_names = []

        # Create instance
        classifier = cls(config=config, use_gpu=use_gpu, class_names=class_names)

        # Load model. See the module docstring for the pickle trust boundary:
        # the path is trusted, but the *contents* are validated so a wrong or
        # damaged file reports which file and what to do about it.
        try:
            with open(model_path, "rb") as f:
                saved = pickle.load(f)  # noqa: S301 - pipeline-produced artifact; see module docstring
        except OSError as exc:
            # Missing/unreadable file, not a bad bundle. Worth its own message
            # because `load` derives the .pkl from `path` — an operator who
            # passed a directory, a .joblib, or the .json half sees a path they
            # never typed in a bare FileNotFoundError.
            raise ValueError(
                f"Could not open classifier model {model_path}: {type(exc).__name__}: {exc}. "
                f"LabelClassifier.load() reads <path>.pkl (given path: {path}), alongside an "
                f"optional <path>.json config. Check the file exists and is readable, or point "
                f"cls_model_file at the .pkl produced by classifier training."
            ) from exc
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, IndexError, ValueError) as exc:
            raise ValueError(
                f"Could not read classifier model {model_path}: {type(exc).__name__}: {exc}. "
                f"The file is not a readable BFS2 classifier bundle (truncated, written by a "
                f"different environment, or not a model at all). Re-train the classifier, or "
                f"point cls_model_file at a .pkl written by LabelClassifier.save()."
            ) from exc

        required = {"model", "label_encoder", "feature_columns", "feature_importances", "is_fitted"}
        if not isinstance(saved, dict) or not required.issubset(saved):
            if isinstance(saved, dict):
                problem = f"it is a dict missing {sorted(required - set(saved))}"
            else:
                problem = f"it unpickled to a {type(saved).__name__}, not a dict"
            raise ValueError(
                f"{model_path} is not a BFS2 classifier bundle: {problem}. "
                f"A bundle written by LabelClassifier.save() contains {sorted(required)}. "
                f"Point cls_model_file at the .pkl produced by classifier training."
            )

        classifier._model = saved["model"]
        classifier._label_encoder = saved["label_encoder"]
        classifier._feature_columns = saved["feature_columns"]
        classifier._feature_importances = saved["feature_importances"]
        classifier._is_fitted = saved["is_fitted"]
        classifier._class_names = saved.get("class_names", [])
        classifier.scaler = saved.get("scaler")
        classifier.normalize_method = saved.get("normalize_method", "none")

        logger.info(f"Loaded classifier from {model_path}")

        return classifier


def train_classifier(
    features_df,  # pandas DataFrame
    label_column: str = "annotation",
    config: ClassifierConfig | None = None,
    use_gpu: bool | None = None,
    validation_split: float = 0.2,
    class_names: list[str] | None = None,
) -> tuple[LabelClassifier, dict[str, Any]]:
    """
    Train a label classifier from annotated data.

    Parameters
    ----------
    features_df : DataFrame
        Features DataFrame with annotation column
    label_column : str
        Column name containing class labels
    config : ClassifierConfig, optional
        Classifier configuration
    use_gpu : bool, optional
        Force GPU or CPU mode
    validation_split : float
        Fraction of data for validation
    class_names : list[str], optional
        List of class names from annotation template

    Returns
    -------
    classifier : LabelClassifier
        Trained classifier
    metrics : dict
        Training metrics (accuracy, f1, etc.)
    """
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import train_test_split

    # Filter to annotated samples
    annotated = features_df[features_df[label_column].notna()].copy()

    if len(annotated) < 10:
        raise ValueError(f"Not enough annotated samples ({len(annotated)}). Need at least 10 samples.")

    # Split data
    X = annotated.drop(columns=[label_column])
    y = annotated[label_column].values

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_split,
        stratify=y if (config and config.stratify) else None,
        random_state=config.random_state if config else 42,
    )

    # Train classifier
    classifier = LabelClassifier(config=config, use_gpu=use_gpu, class_names=class_names)
    classifier.fit(X_train, y_train)

    # Evaluate
    y_pred = classifier.predict(X_val)

    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "f1_macro": f1_score(y_val, y_pred, average="macro"),
        "f1_weighted": f1_score(y_val, y_pred, average="weighted"),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_classes": len(np.unique(y)),
        "classification_report": classification_report(y_val, y_pred),
    }

    logger.info(f"Training complete. Validation accuracy: {metrics['accuracy']:.3f}")

    return classifier, metrics


def predict_labels(
    features_df,  # pandas DataFrame
    classifier: LabelClassifier,
    output_column: str = "predicted_class",
    confidence_column: str = "prediction_confidence",
) -> Any:  # Returns DataFrame
    """
    Predict labels for all objects in a features DataFrame.

    Parameters
    ----------
    features_df : DataFrame
        Features DataFrame
    classifier : LabelClassifier
        Trained classifier
    output_column : str
        Column name for predictions
    confidence_column : str
        Column name for confidence scores

    Returns
    -------
    df : DataFrame
        Input DataFrame with prediction columns added
    """
    df = features_df.copy()

    # Get predictions
    predictions, confidence = classifier.predict_with_confidence(df)

    df[output_column] = predictions
    df[confidence_column] = confidence

    return df
