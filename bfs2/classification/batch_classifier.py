"""
Batch classifier for applying trained models to full datasets.

This module provides functionality to:
- Apply trained classifiers to full feature datasets
- Generate predictions with confidence scores
- Export predictions to CSV for downstream analysis
- Update tracking data with predicted phenotypes
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.path_utils import win_safe_path
from .annotation_manager import CellAnnotationManager
from .classifier_trainer import ClassifierTrainer
from .feature_loader import FeatureLoader
from .model_paths import resolve_classification_model

logger = logging.getLogger(__name__)


def _build_class_id_to_name(trainer) -> dict[int, str]:
    """Map each class id the model was fitted on to its display name.

    Positional naming is used only when the model cannot report ``classes_``
    at all, which preserves the old behaviour for an already-saved model that
    has no fitted estimator. When the model does report ids but their count
    disagrees with ``class_names``, the two cannot be aligned: pairing them by
    position is exactly the silent mislabelling this helper exists to prevent
    (fitted ids ``[1, 3]`` against names ``["A", "B", "C"]`` would label id 1
    as "B"), so it raises instead.
    """
    class_names = list(getattr(trainer, "class_names", []) or [])
    model = getattr(trainer, "model", None)
    class_ids = getattr(model, "classes_", None)

    if class_ids is None:
        return dict(enumerate(class_names))

    if len(class_ids) != len(class_names):
        raise ValueError(
            f"Model was fitted on {len(class_ids)} class ids {list(class_ids)} but the "
            f"trainer carries {len(class_names)} class names {class_names}; predictions "
            f"cannot be labelled without guessing. Retrain the classifier so every named "
            f"class has training samples, or load a model whose class names match the ids "
            f"it was fitted on."
        )

    return {int(cid): class_names[i] for i, cid in enumerate(class_ids)}


class BatchClassifier:
    """
    Batch classifier for applying trained models to full datasets.

    Applies a trained classifier to all cells in a feature dataset,
    generating predictions with confidence scores.

    Attributes
    ----------
    trainer : ClassifierTrainer
        Trained classifier
    feature_loader : FeatureLoader
        Feature loader for preprocessing

    Examples
    --------
    >>> trainer = ClassifierTrainer.load("model.pkl")
    >>> batch = BatchClassifier(trainer)
    >>> predictions = batch.predict("features.csv")
    >>> predictions.to_csv("predictions.csv")
    """

    def __init__(
        self,
        trainer: ClassifierTrainer,
        feature_loader: FeatureLoader | None = None,
    ):
        """
        Initialize batch classifier.

        Parameters
        ----------
        trainer : ClassifierTrainer
            Trained classifier
        feature_loader : FeatureLoader, optional
            Feature loader with preprocessing settings
        """
        self.trainer = trainer
        self.feature_loader = feature_loader

    @classmethod
    def from_model_file(
        cls,
        model_path: str | Path,
        classification_model_dir: str | Path | None = None,
    ) -> BatchClassifier:
        """
        Create batch classifier from saved model file.

        Parameters
        ----------
        model_path : str or Path
            Absolute path to a .pkl file, or a bare classifier name that will
            be resolved against ``classification_model_dir``.
        classification_model_dir : str or Path, optional
            Bundle root used when ``model_path`` is a bare name. Defaults to
            ``models/classification`` relative to the current working directory.
        """
        if classification_model_dir is None:
            classification_model_dir = "models/classification"
        resolved = resolve_classification_model(str(model_path), classification_model_dir)
        trainer = ClassifierTrainer.load(resolved)
        return cls(trainer)

    def predict(
        self,
        features: FeatureLoader | pd.DataFrame | str | Path,
        id_col: str = "auto",
        timepoint_col: str = "timepoint",
        scene_id_col: str = "scene_id",
        min_confidence: float = 0.0,
    ) -> pd.DataFrame:
        """
        Predict phenotypes for all cells in dataset.

        Parameters
        ----------
        features : FeatureLoader, DataFrame, or path
            Feature data to classify
        id_col : str
            Column name for object identifier. Use "auto" to auto-detect
            (tries track_id, object_id, label_id in order)
        timepoint_col : str
            Column name for timepoint
        scene_id_col : str
            Column name for scene/position identifier
        min_confidence : float
            Minimum confidence threshold (predictions below are marked as "uncertain")

        Returns
        -------
        pd.DataFrame
            Predictions with columns: scene_id, object_id, timepoint, predicted_class,
            predicted_class_id, confidence, and probabilities for each class.
            Note: object_id column preserves the original ID column name semantics
            (track_id for tracked data, object_id/label_id for non-tracked)
        """
        # Load features if needed
        if isinstance(features, (str, Path)):
            loader = FeatureLoader.from_csv(features)
            features_df = loader.data
            feature_cols = loader.feature_columns
        elif isinstance(features, FeatureLoader):
            loader = features
            features_df = features.data
            feature_cols = features.feature_columns
        else:
            features_df = features
            # Detect feature columns
            loader = FeatureLoader(features_df)
            feature_cols = loader.feature_columns

        # Auto-detect ID column if needed
        if id_col == "auto":
            id_col = loader.get_primary_id_column()
            logger.info(f"Auto-detected ID column: {id_col}")

        # Ensure feature columns match training
        missing_cols = set(self.trainer.feature_names) - set(feature_cols)
        if missing_cols:
            logger.warning(f"Missing features: {missing_cols}")
            # Add missing columns with zeros
            for col in missing_cols:
                if col not in features_df.columns:
                    features_df[col] = 0.0

        # Per-batch normalisation, when the model was trained with it. This
        # runs BEFORE the global scaler and before the column extraction, and
        # it is computed from the plate being predicted — never from the
        # training plates. Using training statistics here would reintroduce
        # exactly the offset the training-time transform removed, and nothing
        # would fail: the inputs would just be shifted and the predictions
        # wrong in a way that reads as a mediocre model.
        if getattr(self.trainer, "batch_normalized", False):
            from bfs2.classification.batch_normalization import normalize_new_batch

            feature_names = list(self.trainer.feature_names)
            features_df = features_df.copy()
            batch_col = "dataset_id" if "dataset_id" in features_df.columns else None
            if batch_col is None:
                features_df, _ = normalize_new_batch(features_df, feature_names, dataset_id="(predicted batch)")
            else:
                # Widened to float BEFORE the assignment below. Writing float
                # z-scores into an integer-typed feature column through .loc is
                # deprecated in pandas ("Setting an item of incompatible dtype")
                # and will raise in a future version; batch_normalization guards
                # the same trap on its own columns for the same reason. The
                # ungrouped branch above is unaffected — it replaces the frame
                # wholesale and inherits the normalised dtypes.
                for column in feature_names:
                    if column in features_df.columns:
                        features_df[column] = pd.to_numeric(features_df[column], errors="coerce").astype(float)
                # Predicting several plates at once: each gets its own stats.
                for dataset_id, group in features_df.groupby(batch_col, sort=False):
                    normalized, _ = normalize_new_batch(group, feature_names, dataset_id=str(dataset_id))
                    features_df.loc[group.index, feature_names] = normalized[feature_names].to_numpy()

        # Extract features in correct order
        X = features_df[self.trainer.feature_names].values

        # Handle missing values
        if np.isnan(X).any():
            logger.warning("Found NaN values, filling with 0")
            X = np.nan_to_num(X, nan=0.0)

        # Apply normalization if the model was trained with normalized features
        if self.trainer.scaler is not None:
            X = self.trainer.scaler.transform(X)

        # Get predictions
        predictions, confidences, probabilities = self.trainer.predict_with_confidence(X)

        # Build results DataFrame
        result_df = pd.DataFrame()

        # Include scene_id first (check both scene_id and position columns)
        if scene_id_col in features_df.columns:
            result_df["scene_id"] = features_df[scene_id_col].values
        elif "position" in features_df.columns:
            result_df["scene_id"] = features_df["position"].values

        # Include object ID - use generic "object_id" column name for consistency
        # but store the actual ID values from the detected column
        if id_col in features_df.columns:
            result_df["object_id"] = features_df[id_col].values
            # Also store which type of ID this is (for downstream processing)
            result_df.attrs["id_column_source"] = id_col

        if timepoint_col in features_df.columns:
            result_df["timepoint"] = features_df[timepoint_col].values

        # Map predictions to class names
        # Map class ids to names through the ids the model was actually fitted on.
        #
        # This used to index class_names positionally by the predicted id
        # (`class_names[p]`). CellAnnotationManager numbers classes from 1
        # (0 means unlabeled) while class_names is compact, so every name shifted
        # by one: id 1 reported as class_names[1], and the highest id ran off the
        # end as "class_N". Model quality was unaffected — metrics are computed on
        # ids — but the human-readable label on every prediction was wrong.
        #
        # ``model.classes_`` is the sorted set of ids seen during fit and is part
        # of the fitted estimator, so it survives save/load.
        _id_to_name = _build_class_id_to_name(self.trainer)

        result_df["predicted_class_id"] = predictions
        result_df["predicted_class"] = [_id_to_name.get(int(p), f"class_{p}") for p in predictions]
        result_df["confidence"] = confidences

        # Add probability columns (only for classes that exist in the model)
        n_prob_classes = probabilities.shape[1] if len(probabilities.shape) > 1 else 1
        for i, class_name in enumerate(self.trainer.class_names):
            if i < n_prob_classes:
                result_df[f"prob_{class_name}"] = probabilities[:, i]
            else:
                # Class exists in class_names but not in model (had 0 training samples)
                result_df[f"prob_{class_name}"] = 0.0

        # Mark low-confidence predictions (update both class and class_id for consistency)
        if min_confidence > 0:
            low_conf_mask = result_df["confidence"] < min_confidence
            result_df.loc[low_conf_mask, "predicted_class"] = "uncertain"
            result_df.loc[low_conf_mask, "predicted_class_id"] = -1

        logger.info(f"Generated predictions for {len(result_df)} samples, mean confidence: {confidences.mean():.3f}")

        return result_df

    def predict_to_annotations(
        self,
        features: FeatureLoader | pd.DataFrame | str | Path,
        id_col: str = "auto",
        timepoint_col: str = "timepoint",
        min_confidence: float = 0.5,
    ) -> CellAnnotationManager:
        """
        Predict and convert to CellAnnotationManager format.

        Parameters
        ----------
        features : FeatureLoader, DataFrame, or path
            Feature data to classify
        id_col : str
            Column name for object identifier. Use "auto" to auto-detect
            (tries track_id, object_id, label_id in order)
        timepoint_col : str
            Column name for timepoint
        min_confidence : float
            Minimum confidence to include prediction

        Returns
        -------
        CellAnnotationManager
            Annotations from predictions
        """
        predictions_df = self.predict(
            features,
            id_col=id_col,
            timepoint_col=timepoint_col,
            min_confidence=0.0,  # We'll filter later
        )

        # Create annotation manager
        manager = CellAnnotationManager(class_names=["unlabeled"] + self.trainer.class_names)

        # Filter by confidence and add annotations
        for _, row in predictions_df.iterrows():
            if row["confidence"] >= min_confidence and row["predicted_class"] != "uncertain":
                manager.annotate(
                    object_id=int(row.get("object_id", 0)),
                    timepoint=int(row.get("timepoint", -1)),
                    class_label=row["predicted_class"],
                    confidence=float(row["confidence"]),
                    source="predicted",
                )

        logger.info(f"Created {len(manager)} annotations from predictions (confidence >= {min_confidence})")

        return manager

    def update_tracking_data(
        self,
        tracking_json_path: str | Path,
        features: FeatureLoader | pd.DataFrame | str | Path,
        output_path: str | Path | None = None,
        phenotype_field: str = "phenotype",
        confidence_field: str = "phenotype_confidence",
    ) -> dict[str, Any]:
        """
        Update tracking data JSON with phenotype predictions.

        Parameters
        ----------
        tracking_json_path : str or Path
            Path to tracking_data.json
        features : FeatureLoader, DataFrame, or path
            Feature data to classify
        output_path : str or Path, optional
            Output path (defaults to input path with _classified suffix)
        phenotype_field : str
            Field name for phenotype in tracking data
        confidence_field : str
            Field name for confidence in tracking data

        Returns
        -------
        dict
            Updated tracking data
        """
        tracking_path = Path(tracking_json_path)

        # Load tracking data
        with open(tracking_path) as f:
            tracking_data = json.load(f)

        # Get predictions
        predictions_df = self.predict(features)

        # Create lookup for predictions
        # Note: predict() outputs 'object_id' column, which contains the ID values
        pred_lookup = {}
        for _, row in predictions_df.iterrows():
            key = (int(row.get("object_id", 0)), int(row.get("timepoint", 0)))
            pred_lookup[key] = {
                "class": row["predicted_class"],
                "class_id": int(row["predicted_class_id"]),
                "confidence": float(row["confidence"]),
            }

        # Update tracking data
        updated_count = 0
        for track_id_str, nuclei in tracking_data.get("tracks", {}).items():
            track_id = int(track_id_str)
            for nucleus in nuclei:
                timepoint = nucleus.get("timepoint", 0)
                key = (track_id, timepoint)

                if key in pred_lookup:
                    pred = pred_lookup[key]
                    nucleus[phenotype_field] = pred["class"]
                    nucleus[f"{phenotype_field}_id"] = pred["class_id"]
                    nucleus[confidence_field] = pred["confidence"]
                    updated_count += 1

        # Add classification metadata
        tracking_data["classification_metadata"] = {
            "model_type": self.trainer.model_type,
            "class_names": self.trainer.class_names,
            "classified_at": datetime.now().isoformat(),
            "n_predictions": updated_count,
        }

        # Save updated tracking data
        if output_path is None:
            output_path = tracking_path.parent / f"{tracking_path.stem}_classified.json"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(tracking_data, f, indent=2)

        logger.info(f"Updated {updated_count} nuclei in tracking data, saved to {output_path}")

        return tracking_data

    def predict_batch(
        self,
        feature_paths: list[str | Path],
        output_dir: str | Path,
        id_col: str = "auto",
        timepoint_col: str = "timepoint",
        position_col: str = "position",
    ) -> pd.DataFrame:
        """
        Process multiple feature files and combine predictions.

        Parameters
        ----------
        feature_paths : list
            Paths to feature CSV files
        output_dir : str or Path
            Output directory
        id_col : str
            Column name for object identifier. Use "auto" to auto-detect
            (tries track_id, object_id, label_id in order)
        timepoint_col : str
            Column name for timepoint
        position_col : str
            Column name for position identifier

        Returns
        -------
        pd.DataFrame
            Combined predictions from all files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        all_predictions = []

        for path in feature_paths:
            path = Path(path)
            logger.info(f"Processing {path.name}...")

            try:
                predictions_df = self.predict(
                    path,
                    id_col=id_col,
                    timepoint_col=timepoint_col,
                )

                # Add position identifier
                if position_col not in predictions_df.columns:
                    predictions_df[position_col] = path.stem

                all_predictions.append(predictions_df)

                # Save individual predictions
                output_path = output_dir / f"{path.stem}_predictions.csv"
                predictions_df.to_csv(win_safe_path(output_path), index=False)
                logger.info(f"Saved {len(predictions_df)} predictions to {output_path}")

            except Exception as e:
                logger.error(f"Failed to process {path}: {e}")
                continue

        # Combine all predictions
        if all_predictions:
            combined = pd.concat(all_predictions, ignore_index=True)
            combined_path = output_dir / "all_predictions.csv"
            combined.to_csv(win_safe_path(combined_path), index=False)
            logger.info(f"Saved {len(combined)} combined predictions to {combined_path}")
            return combined

        return pd.DataFrame()

    def get_class_distribution(
        self,
        predictions: pd.DataFrame,
        group_by: str | None = None,
    ) -> pd.DataFrame:
        """
        Get distribution of predicted classes.

        Parameters
        ----------
        predictions : pd.DataFrame
            Predictions from predict()
        group_by : str, optional
            Column to group by (e.g., "position", "timepoint")

        Returns
        -------
        pd.DataFrame
            Class distribution table
        """
        if group_by is not None and group_by in predictions.columns:
            dist = predictions.groupby([group_by, "predicted_class"]).size().unstack(fill_value=0)
            # Add percentage columns
            totals = dist.sum(axis=1)
            for col in dist.columns:
                dist[f"{col}_pct"] = dist[col] / totals * 100
        else:
            dist = predictions["predicted_class"].value_counts().to_frame("count")
            dist["percentage"] = dist["count"] / dist["count"].sum() * 100

        return dist

    def __repr__(self) -> str:
        """String representation."""
        return f"BatchClassifier(model_type='{self.trainer.model_type}')"
