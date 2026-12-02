"""
Feature loader for loading extracted features from CP measure or GPU feature extraction.

This module provides functionality to:
- Load features from CSV files (from feature extraction step)
- Normalize and preprocess features for classification
- Join features with annotations for training
- Handle missing values and outliers
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfs2.utils import feature_families as _families

logger = logging.getLogger(__name__)

# The family grammar lives in bfs2.utils (bfs2.types validates requests with it); bound here because
# this module is where the classifier's callers look for it.
FEATURE_FAMILIES = _families.FEATURE_FAMILIES
parse_feature_families = _families.parse_feature_families
feature_family_columns = _families.feature_family_columns
validate_feature_families = _families.validate_feature_families
select_feature_families = _families.select_feature_families
embedding_model_families = _families.embedding_model_families

# Check for sklearn availability
try:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    SimpleImputer = None
    MinMaxScaler = None
    RobustScaler = None
    StandardScaler = None


# Default feature columns to exclude from classification
DEFAULT_EXCLUDE_PATTERNS = [
    r".*_label_id$",
    r".*_track_id$",
    r".*_timepoint$",
    r".*_position$",
    r".*_channel$",
    r".*_file.*",
    r"^Unnamed.*",
    # Plate position and perturbation (bfs2.io.plate_metadata): annotations, never features.
    r"^Metadata_",
]

# Feature groups for organization
FEATURE_GROUPS = {
    "intensity": [
        "int_mean",
        "int_std",
        "int_min",
        "int_max",
        "int_median",
        "gpu_int_mean",
        "gpu_int_std",
        "gpu_int_min",
        "gpu_int_max",
    ],
    "morphology": [
        "voxels",
        "area",
        "volume",
        "gpu_voxels",
        "sphericity",
        "eccentricity",
        "compactness",
    ],
    "location": [
        "centroid_z",
        "centroid_y",
        "centroid_x",
        "gpu_centroid_z_um",
        "gpu_centroid_y_um",
        "gpu_centroid_x_um",
        "gpu_centroid_z",
        "gpu_centroid_y",
        "gpu_centroid_x",
    ],
    "bounding_box": [
        "bbox_zmin",
        "bbox_zmax",
        "bbox_ymin",
        "bbox_ymax",
        "bbox_xmin",
        "bbox_xmax",
        "gpu_bbox_zmin_um",
        "gpu_bbox_zmax_um",
        "gpu_bbox_ymin_um",
        "gpu_bbox_ymax_um",
        "gpu_bbox_xmin_um",
        "gpu_bbox_xmax_um",
        "gpu_bbox_zmin",
        "gpu_bbox_zmax",
        "gpu_bbox_ymin",
        "gpu_bbox_ymax",
        "gpu_bbox_xmin",
        "gpu_bbox_xmax",
    ],
    "texture": [
        "texture_asm",
        "texture_contrast",
        "texture_correlation",
        "texture_entropy",
        "texture_homogeneity",
    ],
    # Per-compartment structure metrics from megaseg/nellie masks
    # (struct_<method>_C<ch>_<metric>_<compartment>).
    "structure": [
        "struct_",
    ],
}


# Substrings that mark an identifier column (matched case-insensitively).
ID_COLUMN_PATTERNS = [
    "track_id",
    "lineage_id",  # structure tracking: the root track of an organelle's splits
    "object_id",
    "label_id",
    "timepoint",
    "position",
    "scene_id",
    "dataset_id",
    "channel",
    "file",
    "source",
    "image",
]


def detect_id_columns(columns) -> list[str]:
    """Identifier columns among ``columns``, by name.

    ``parent_<compartment>_id`` (structure tables) names the nucleus/cell enclosing a
    structure object. A prefix, not a substring: "apparent_" is a feature.
    """
    return [
        col for col in columns if any(p in col.lower() for p in ID_COLUMN_PATTERNS) or col.lower().startswith("parent_")
    ]


def primary_id_column(columns) -> str:
    """The object identifier column: object_id (mask label) > label_id (legacy) > track_id."""
    columns = list(columns)
    for col in ["object_id", "label_id", "track_id"]:
        if col in columns:
            return col
    # Fallback - look for any column containing these patterns
    for col in columns:
        col_lower = col.lower()
        if "object_id" in col_lower:
            return col
        if "label_id" in col_lower:
            return col
        if "track_id" in col_lower:
            return col
    raise ValueError("No object identifier column found (object_id, label_id, or track_id)")


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """A text column as numbers: unparseable tokens and infinities become NaN.

    pd.to_numeric parses "inf"/"-inf" into real np.inf, which would pass the
    validity gate of the feature detection but then break sklearn's imputer /
    scaler, so infinities are treated as missing, like the bad tokens.
    """
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def plan_feature_columns(
    columns,
    id_columns: list[str],
    is_numeric: Callable[[str], bool],
    counts: Callable[[str], tuple[int, int]],
) -> tuple[list[str], list[str]]:
    """``(feature_columns, coerced_columns)`` by FeatureLoader's detection rules.

    A non-identifier column not matching ``DEFAULT_EXCLUDE_PATTERNS`` is a
    feature when it is numeric, or when ``counts(column)`` -- ``(present,
    parseable)`` cells -- says at least half of its non-empty values parse as
    numbers; the latter are returned in ``coerced_columns`` and must be read
    through ``_coerce_numeric``. Genuine text columns (all-NaN once coerced) are
    skipped.
    """
    feature_cols: list[str] = []
    coerced: list[str] = []
    for col in columns:
        if col in id_columns:
            continue
        if any(re.match(pattern, col, re.IGNORECASE) for pattern in DEFAULT_EXCLUDE_PATTERNS):
            continue
        if is_numeric(col):
            feature_cols.append(col)
            continue
        n_present, n_valid = counts(col)
        if n_present > 0 and n_valid >= 0.5 * n_present:
            feature_cols.append(col)
            coerced.append(col)
    return feature_cols, coerced


class FeatureLoader:
    """
    Loader for extracted cell/nucleus features.

    Handles loading features from CSV files generated by BFS feature extraction
    (CP measure or GPU-accelerated extraction), preprocessing, and joining
    with annotations for classifier training.

    Attributes
    ----------
    data : pd.DataFrame
        Raw feature data
    feature_columns : list[str]
        Names of feature columns to use for classification
    id_columns : list[str]
        Names of identifier columns (track_id, timepoint, etc.)
    scaler : sklearn scaler or None
        Fitted feature scaler

    Examples
    --------
    >>> loader = FeatureLoader.from_csv("features.csv")
    >>> loader.normalize(method="standard")
    >>> X, y = loader.get_training_data(annotations)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        feature_columns: list[str] | None = None,
        id_columns: list[str] | None = None,
        feature_families: str | Sequence[str] | None = None,
    ):
        """
        Initialize feature loader.

        Parameters
        ----------
        data : pd.DataFrame
            Feature data with one row per cell/timepoint
        feature_columns : list[str], optional
            Columns to use as features. If None, auto-detected.
        id_columns : list[str], optional
            Columns containing identifiers (track_id, timepoint, etc.)
        feature_families : str or list of str, optional
            Restrict the (detected or given) feature columns to these families
            (see :func:`select_feature_families`); blank keeps them all.
        """
        self.data = data.copy()
        self.scaler: Any | None = None
        # Scene of each row of the last get_training_data() result, for grouped CV.
        self.last_training_groups: np.ndarray | None = None
        # Columns whose values impute_missing()/normalize() rewrote in place; an
        # identifier column that was still a feature then is no longer joinable,
        # even if feature selection later dropped it from feature_columns.
        self._transformed_columns: set[str] = set()
        self._imputer: SimpleImputer | None = None

        # Detect or use provided ID columns
        if id_columns is None:
            self.id_columns = self._detect_id_columns()
        else:
            self.id_columns = id_columns

        # Detect or use provided feature columns
        if feature_columns is None:
            self.feature_columns = self._detect_feature_columns()
        else:
            self.feature_columns = [c for c in feature_columns if c in self.data.columns]
        self.feature_columns = select_feature_families(self.feature_columns, feature_families)

        logger.info(f"Loaded {len(self.data)} samples with {len(self.feature_columns)} features")

    def _detect_id_columns(self) -> list[str]:
        """Auto-detect identifier columns."""
        return detect_id_columns(self.data.columns)

    def get_primary_id_column(self) -> str:
        """Get the primary object identifier column name.

        Returns 'object_id' (the mask label ID) which is the primary identifier.
        Falls back to 'label_id' for legacy data. Note: 'track_id' is now only
        available via a separate LUT from the tracking step.

        Returns
        -------
        str
            Column name to use as primary object identifier
        """
        return primary_id_column(self.data.columns)

    def _detect_feature_columns(self) -> list[str]:
        """Auto-detect feature columns (numeric, non-ID).

        Columns that are already numeric are used as-is. Object-dtype columns
        are coerced with ``pd.to_numeric(errors="coerce")`` and kept when at
        least half of their non-empty values parse as numbers. This rescues
        genuine feature columns that pandas read as text because a few of the
        rows held a token it could not parse as a float -- e.g. ``inf``, empty
        cells, or the Windows non-finite serializations ``1.#INF`` /
        ``-1.#IND`` / ``1.#QNAN`` emitted by the feature-extraction step.
        Without this, a single poisoned row dropped the whole column, so a
        384-feature table collapsed to ~59 detected features.
        """

        def counts(column: str) -> tuple[int, int]:
            series = self.data[column]
            return int(series.notna().sum()), int(_coerce_numeric(series).notna().sum())

        feature_cols, coerced = plan_feature_columns(
            self.data.columns,
            self.id_columns,
            lambda column: pd.api.types.is_numeric_dtype(self.data[column]),
            counts,
        )
        for column in coerced:
            self.data[column] = _coerce_numeric(self.data[column])
        return feature_cols

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        feature_columns: list[str] | None = None,
        exclude_columns: list[str] | None = None,
        **read_kwargs,
    ) -> FeatureLoader:
        """
        Load features from CSV file.

        Parameters
        ----------
        path : str or Path
            Path to CSV file
        feature_columns : list[str], optional
            Specific columns to use as features
        exclude_columns : list[str], optional
            Columns to exclude from features
        **read_kwargs
            Additional arguments passed to pd.read_csv

        Returns
        -------
        FeatureLoader
            Initialized feature loader
        """
        path = Path(path)
        logger.info(f"Loading features from {path}")

        data = pd.read_csv(path, **read_kwargs)

        if exclude_columns:
            data = data.drop(columns=exclude_columns, errors="ignore")

        return cls(data, feature_columns=feature_columns)

    @classmethod
    def from_multiple_csv(
        cls,
        paths: list[str | Path],
        position_column: str = "position",
        **kwargs,
    ) -> FeatureLoader:
        """
        Load and concatenate features from multiple CSV files.

        Parameters
        ----------
        paths : list of paths
            Paths to CSV files
        position_column : str
            Column name to store position identifier
        **kwargs
            Additional arguments passed to from_csv

        Returns
        -------
        FeatureLoader
            Combined feature loader
        """
        dfs = []
        for path in paths:
            path = Path(path)
            df = pd.read_csv(path)
            # Add position identifier from filename if not present
            if position_column not in df.columns:
                df[position_column] = path.stem
            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)
        return cls(combined, **kwargs)

    def get_feature_matrix(self, copy: bool = True) -> np.ndarray:
        """
        Get feature matrix as numpy array.

        Parameters
        ----------
        copy : bool
            Return copy of data

        Returns
        -------
        np.ndarray
            Feature matrix of shape (n_samples, n_features)
        """
        X = self.data[self.feature_columns].values
        return X.copy() if copy else X

    def get_features_df(self) -> pd.DataFrame:
        """Get features as DataFrame."""
        return self.data[self.feature_columns].copy()

    def impute_missing(
        self,
        strategy: str = "median",
        fill_value: float | None = None,
    ) -> FeatureLoader:
        """
        Impute missing values in features.

        Parameters
        ----------
        strategy : str
            Imputation strategy: "mean", "median", "most_frequent", "constant"
        fill_value : float, optional
            Fill value when strategy="constant"

        Returns
        -------
        self
            For method chaining
        """
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for imputation. Install with: pip install scikit-learn")

        logger.info(f"Imputing missing values with strategy='{strategy}'")

        self._imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)
        X = self.data[self.feature_columns].values
        X_imputed = self._imputer.fit_transform(X)
        self.data[self.feature_columns] = X_imputed
        self._transformed_columns.update(self.feature_columns)

        n_missing = np.isnan(X).sum()
        logger.info(f"Imputed {n_missing} missing values")

        return self

    def normalize(
        self,
        method: str = "standard",
        **kwargs,
    ) -> FeatureLoader:
        """
        Normalize features.

        Parameters
        ----------
        method : str
            Normalization method:
            - "standard": StandardScaler (zero mean, unit variance)
            - "robust": RobustScaler (uses median and IQR, robust to outliers)
            - "minmax": MinMaxScaler (scale to [0, 1])
        **kwargs
            Additional arguments passed to scaler

        Returns
        -------
        self
            For method chaining
        """
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for normalization. Install with: pip install scikit-learn")

        logger.info(f"Normalizing features with method='{method}'")

        if method == "standard":
            self.scaler = StandardScaler(**kwargs)
        elif method == "robust":
            self.scaler = RobustScaler(**kwargs)
        elif method == "minmax":
            self.scaler = MinMaxScaler(**kwargs)
        else:
            raise ValueError(f"Unknown normalization method: {method}")

        X = self.data[self.feature_columns].values
        X_scaled = self.scaler.fit_transform(X)
        self.data[self.feature_columns] = X_scaled
        self._transformed_columns.update(self.feature_columns)

        return self

    def remove_outliers(
        self,
        method: str = "iqr",
        threshold: float = 3.0,
    ) -> FeatureLoader:
        """
        Remove outlier samples.

        Parameters
        ----------
        method : str
            Outlier detection method:
            - "iqr": Interquartile range
            - "zscore": Z-score
        threshold : float
            Threshold for outlier detection (IQR multiplier or Z-score)

        Returns
        -------
        self
            For method chaining
        """
        X = self.data[self.feature_columns].values
        n_before = len(self.data)

        if method == "iqr":
            Q1 = np.percentile(X, 25, axis=0)
            Q3 = np.percentile(X, 75, axis=0)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            mask = np.all((X >= lower) & (X <= upper), axis=1)
        elif method == "zscore":
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            std[std == 0] = 1  # Avoid division by zero
            z = np.abs((X - mean) / std)
            mask = np.all(z <= threshold, axis=1)
        else:
            raise ValueError(f"Unknown outlier method: {method}")

        self.data = self.data[mask].reset_index(drop=True)
        n_removed = n_before - len(self.data)
        logger.info(f"Removed {n_removed} outlier samples ({n_removed / n_before * 100:.1f}%)")

        return self

    def select_features_by_group(
        self,
        groups: list[str],
    ) -> FeatureLoader:
        """
        Select features by predefined groups.

        Parameters
        ----------
        groups : list[str]
            Feature groups to include: "intensity", "morphology", "location",
            "bounding_box", "texture"

        Returns
        -------
        self
            For method chaining
        """
        selected = []
        for group in groups:
            if group not in FEATURE_GROUPS:
                logger.warning(f"Unknown feature group: {group}")
                continue

            patterns = FEATURE_GROUPS[group]
            for col in self.feature_columns:
                col_lower = col.lower()
                if any(p in col_lower for p in patterns):
                    if col not in selected:
                        selected.append(col)

        self.feature_columns = selected
        logger.info(f"Selected {len(selected)} features from groups: {groups}")
        return self

    def select_features_by_variance(
        self,
        threshold: float = 0.01,
    ) -> FeatureLoader:
        """
        Remove low-variance features.

        Parameters
        ----------
        threshold : float
            Minimum variance threshold (after normalization)

        Returns
        -------
        self
            For method chaining
        """
        X = self.data[self.feature_columns].values
        variances = np.var(X, axis=0)

        mask = variances >= threshold
        selected = [c for c, keep in zip(self.feature_columns, mask, strict=False) if keep]

        n_removed = len(self.feature_columns) - len(selected)
        self.feature_columns = selected
        logger.info(f"Removed {n_removed} low-variance features (threshold={threshold})")

        return self

    def get_training_data(
        self,
        annotations,  # AnnotationManager or DataFrame
        object_id_col: str = None,
        timepoint_col: str = "timepoint",
        scene_id_col: str = "scene_id",
        dataset_id_col: str = "dataset_id",
        exclude_unlabeled: bool = True,
        timepoint_offset: int | None = None,
        # Backwards compatibility alias
        track_id_col: str = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get training data by joining features with annotations.

        Parameters
        ----------
        annotations : AnnotationManager or DataFrame
            Annotations with class labels
        object_id_col : str
            Column name for object ID in features (auto-detect if None)
        timepoint_col : str
            Column name for timepoint in features
        scene_id_col : str
            Column name for scene identifier (used if present in both)
        dataset_id_col : str
            Column name for the dataset/project identifier (used if present in
            both and the annotations name a dataset)
        exclude_unlabeled : bool
            Exclude samples with "unlabeled" class
        timepoint_offset : int, optional
            Offset to add to annotation timepoints to match feature timepoints.
            If None, auto-detect based on min timepoint difference.
            Use 1 if features are 1-based and annotations are 0-based.
        track_id_col : str, optional
            Deprecated alias for object_id_col

        Returns
        -------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Class labels (n_samples,)
        sample_ids : np.ndarray
            Sample identifiers (n_samples, 2) with [object_id, timepoint]
        """
        return _join_training_data(
            self,
            _FrameFeatures(self),
            annotations,
            object_id_col=object_id_col,
            timepoint_col=timepoint_col,
            scene_id_col=scene_id_col,
            dataset_id_col=dataset_id_col,
            exclude_unlabeled=exclude_unlabeled,
            timepoint_offset=timepoint_offset,
            track_id_col=track_id_col,
        )

    def get_feature_names(self) -> list[str]:
        """Get list of feature column names."""
        return self.feature_columns.copy()

    def get_training_class_names(self) -> list[str]:
        """Get class names in class_id order from last get_training_data call.

        Must be called after get_training_data(). Returns class names
        in the order corresponding to class_id values 0, 1, 2, etc.
        """
        if not hasattr(self, "_training_class_names"):
            raise RuntimeError("get_training_class_names() must be called after get_training_data()")
        return self._training_class_names.copy()

    def describe(self) -> pd.DataFrame:
        """Get descriptive statistics for features."""
        return self.data[self.feature_columns].describe()

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Get feature correlation matrix."""
        return self.data[self.feature_columns].corr()

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.data)

    def __repr__(self) -> str:
        """String representation."""
        return f"FeatureLoader({len(self.data)} samples, {len(self.feature_columns)} features)"


# --- The training join, shared by FeatureLoader and StreamingFeatureLoader ----
#
# One implementation of "which feature rows are labelled, and with what",
# written against a small feature-side interface: _FrameFeatures answers it
# from an in-memory DataFrame, _TableFeatures from a FeatureTable read in row
# blocks. Both give the same answers, so both loaders train on the same rows.


def _object_timepoints(
    frame: pd.DataFrame, object_id_col: str, timepoint_col: str, scene_id_col: str | None, object_ids
):
    """Timepoints of each object (and scene) in order of first appearance, keyed like the annotations.

    Only rows of ``object_ids`` are looked at. NaN scenes never match, as
    ``==`` never matched them.
    """
    keys = [object_id_col] + ([scene_id_col] if scene_id_col else []) + [timepoint_col]
    rows = frame.loc[frame[object_id_col].isin(object_ids), keys].drop_duplicates()
    found: dict[Any, list[Any]] = {}
    if scene_id_col:
        for obj, scene, tp in zip(*(rows[c].tolist() for c in keys), strict=True):
            if not pd.isna(scene):
                found.setdefault((obj, scene), []).append(tp)
    else:
        for obj, tp in zip(rows[object_id_col].tolist(), rows[timepoint_col].tolist(), strict=True):
            found.setdefault(obj, []).append(tp)
    return found


def _merge_timepoints(parts: list[pd.DataFrame], object_id_col: str, timepoint_col: str, scene_id_col: str | None):
    """_object_timepoints over row blocks: the blocks' rows, deduplicated in table order."""
    if not parts:
        return {}
    frame = pd.concat(parts, ignore_index=True)
    return _object_timepoints(frame, object_id_col, timepoint_col, scene_id_col, frame[object_id_col].unique())


def _expand_object_level(
    object_level: pd.DataFrame, timepoints_of, object_id_col, timepoint_col, scene_id_col, use_scene_id
):
    """Object-level annotations (timepoint -1), one row per timepoint their object has.

    Built the way the per-row loop it replaces built it -- each row's values as
    ``iterrows`` sees them (``object_level.values``), the timepoint written into
    them, the rows rebuilt with pandas' record inference -- so the columns get
    the dtypes that loop gave them. Returns None when no object has a
    timepoint.
    """
    values = object_level.values
    obj_pos = object_level.columns.get_loc(object_id_col)
    scene_pos = object_level.columns.get_loc(scene_id_col) if use_scene_id else None
    positions: list[int] = []
    timepoints: list[Any] = []
    for i, row in enumerate(values):
        if use_scene_id:
            scene = row[scene_pos]
            found = [] if pd.isna(scene) else timepoints_of.get((row[obj_pos], scene), [])
        else:
            found = timepoints_of.get(row[obj_pos], [])
        positions.extend([i] * len(found))
        timepoints.extend(found)
    if not positions:
        return None
    rows = values[positions]
    rows[:, object_level.columns.get_loc(timepoint_col)] = timepoints
    index = object_level.index[positions]
    if rows.dtype == object:
        return pd.DataFrame.from_records([tuple(r) for r in rows], columns=object_level.columns, index=index)
    return pd.DataFrame(rows, columns=object_level.columns, index=index)


class _FrameFeatures:
    """The feature side of the training join for an in-memory FeatureLoader."""

    def __init__(self, loader: FeatureLoader):
        self.data = loader.data

    @property
    def columns(self) -> list[str]:
        return list(self.data.columns)

    @property
    def n_rows(self) -> int:
        return len(self.data)

    def cast_ids(self, object_id_col: str, timepoint_col: str, candidates, candidate_scene_col) -> None:
        if object_id_col in self.data.columns:
            self.data[object_id_col] = self.data[object_id_col].astype(int)
        if timepoint_col in self.data.columns:
            self.data[timepoint_col] = self.data[timepoint_col].astype(int)

    def min(self, column: str):
        return self.data[column].min()

    def max(self, column: str):
        return self.data[column].max()

    def head(self, column: str) -> list[Any]:
        return self.data[column].head().tolist()

    def unique(self, column: str) -> list[Any]:
        return self.data[column].unique().tolist()

    def unique_dataset_ids(self, column: str) -> list[Any]:
        return self.data[column].fillna("").astype(str).unique().tolist()

    def object_timepoints(self, object_id_col, timepoint_col, scene_id_col, object_ids):
        return _object_timepoints(self.data, object_id_col, timepoint_col, scene_id_col, object_ids)

    def merge(self, ann_merge: pd.DataFrame, join_cols: list[str], dataset_id_col: str | None, feature_columns):
        features = self.data
        if dataset_id_col is not None:
            features = self.data.assign(**{dataset_id_col: self.data[dataset_id_col].fillna("").astype(str)})
        return features.merge(ann_merge, on=join_cols, how="inner")


def _join_training_data(
    owner,
    features,
    annotations,
    object_id_col: str | None = None,
    timepoint_col: str = "timepoint",
    scene_id_col: str = "scene_id",
    dataset_id_col: str = "dataset_id",
    exclude_unlabeled: bool = True,
    timepoint_offset: int | None = None,
    track_id_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FeatureLoader.get_training_data for either feature side; see that method."""
    columns = features.columns
    # Convert annotations to DataFrame if needed
    if hasattr(annotations, "to_dataframe"):
        ann_df = annotations.to_dataframe()
    else:
        ann_df = annotations

    # Determine object_id column - handle backwards compatibility
    if object_id_col is None and track_id_col is not None:
        object_id_col = track_id_col
    elif object_id_col is None:
        # Auto-detect from feature data
        if "object_id" in columns:
            object_id_col = "object_id"
        elif "track_id" in columns:
            object_id_col = "track_id"
        else:
            object_id_col = primary_id_column(columns)

    # Determine which column is in annotation data
    ann_id_col = "object_id" if "object_id" in ann_df.columns else "track_id"

    # The dataset discriminator is an identifier, never a feature. The default
    # name is excluded by detect_id_columns; a custom name (a barcode column,
    # say) would otherwise be trained on and, after normalize(), no longer join.
    if dataset_id_col in owner._transformed_columns:
        raise ValueError(
            f"'{dataset_id_col}' was treated as a feature and has already been imputed or normalized, "
            "so it can no longer be matched against the annotations' dataset ids. Construct the "
            f"FeatureLoader with id_columns=[..., '{dataset_id_col}'] (or exclude it from "
            "feature_columns) before calling impute_missing() or normalize()."
        )
    if dataset_id_col in owner.feature_columns:
        owner.feature_columns.remove(dataset_id_col)
        logger.info(f"Excluded '{dataset_id_col}' from feature columns: it identifies the dataset")

    # Ensure column types match. The candidates are the objects (with their
    # scene, when the join will use scenes) any object-level annotation could
    # name once the timepoint offset is applied (-1 before it, -1 - offset
    # after): a streaming feature side collects their timepoints in the same
    # pass that casts the ids.
    scenes_joined = bool(
        scene_id_col in columns
        and scene_id_col in ann_df.columns
        and ann_df[scene_id_col].notna().any()
        and (ann_df[scene_id_col] != "").any()
    )
    candidates: set[Any] = set()
    if ann_id_col in ann_df.columns and timepoint_col in ann_df.columns:
        raw_tp = pd.to_numeric(ann_df[timepoint_col], errors="coerce")
        levels = {-1, -2} if timepoint_offset is None else {-1 - int(timepoint_offset)}
        rows = ann_df.loc[raw_tp.isin(levels)]
        ids = pd.to_numeric(rows[ann_id_col], errors="coerce")
        if scenes_joined:
            candidates = {(i, sc) for i, sc in zip(ids.tolist(), rows[scene_id_col].tolist(), strict=True) if i == i}
        else:
            candidates = set(ids.dropna().tolist())
    features.cast_ids(object_id_col, timepoint_col, candidates, scene_id_col if scenes_joined else None)
    if ann_id_col in ann_df.columns:
        ann_df[ann_id_col] = ann_df[ann_id_col].astype(int)
    if timepoint_col in ann_df.columns:
        ann_df[timepoint_col] = ann_df[timepoint_col].astype(int)

    # Auto-detect timepoint offset if not specified
    if timepoint_offset is None:
        feature_min_tp = features.min(timepoint_col)
        ann_min_tp = ann_df[timepoint_col].min()
        # If features start at 1 and annotations start at 0, offset by 1
        if feature_min_tp == 1 and ann_min_tp == 0:
            timepoint_offset = 1
            logger.info(
                f"Auto-detected timepoint offset: {timepoint_offset} "
                f"(features start at {feature_min_tp}, annotations at {ann_min_tp})"
            )
        else:
            timepoint_offset = 0

    # Apply timepoint offset to annotations
    if timepoint_offset != 0:
        ann_df = ann_df.copy()
        ann_df[timepoint_col] = ann_df[timepoint_col] + timepoint_offset
        logger.debug(f"Applied timepoint offset {timepoint_offset} to annotations")

    # Determine join columns - include scene_id if available in both
    # Need to rename annotation ID column to match feature ID column for join
    if ann_id_col != object_id_col and ann_id_col in ann_df.columns:
        ann_df = ann_df.rename(columns={ann_id_col: object_id_col})

    join_cols = [object_id_col, timepoint_col]
    use_scene_id = (
        scene_id_col in columns
        and scene_id_col in ann_df.columns
        and ann_df[scene_id_col].notna().any()
        and (ann_df[scene_id_col] != "").any()
    )
    if use_scene_id:
        join_cols.append(scene_id_col)
        logger.debug(f"Including scene_id column '{scene_id_col}' in join")

    # dataset_id extends the same logic one level out: two pooled projects
    # routinely hold the same (scene_id, object_id, timepoint), so joining
    # without it labels one project's cells from the other project's
    # annotations and multiplies every colliding example. Only join on it
    # when both sides carry it and the annotations actually name a dataset,
    # so a single-project table joins exactly as it did before. Both sides
    # are normalized to strings because a blank cell reads as NaN on the
    # feature side and "" on the annotation side. The feature side is
    # normalized on a copy: writing it back would change the dtype of the
    # loader's own data (int64 barcode -> object), which then breaks
    # BatchClassifier.predict's np.isnan on a reused loader.
    ann_dataset = ann_df[dataset_id_col].fillna("").astype(str) if dataset_id_col in ann_df.columns else None
    use_dataset_id = dataset_id_col in columns and ann_dataset is not None and bool((ann_dataset != "").any())
    if use_dataset_id:
        ann_df = ann_df.copy()
        ann_df[dataset_id_col] = ann_dataset
        join_cols.append(dataset_id_col)
        logger.debug(f"Including dataset_id column '{dataset_id_col}' in join")

    # Handle object-level annotations (timepoint=-1)
    # Expand to all timepoints for that object
    object_level = ann_df[ann_df[timepoint_col] == -1].copy()
    timepoint_level = ann_df[ann_df[timepoint_col] != -1].copy()

    if len(object_level) > 0:
        # One lookup of every annotated object's timepoints (optionally per
        # scene), instead of a full scan of the features per annotation.
        timepoints_of = features.object_timepoints(
            object_id_col, timepoint_col, scene_id_col if use_scene_id else None, object_level[object_id_col].unique()
        )
        expanded_df = _expand_object_level(
            object_level, timepoints_of, object_id_col, timepoint_col, scene_id_col, use_scene_id
        )
        if expanded_df is not None:
            if len(timepoint_level) > 0:
                # A timepoint-specific annotation wins over the object-level
                # fallback, as CellAnnotationManager.get_annotation resolves
                # it; without this the two collide on the join key and the
                # ambiguity check below rejects a legal annotation set.
                covered = pd.MultiIndex.from_frame(timepoint_level[join_cols])
                expanded_df = expanded_df[~pd.MultiIndex.from_frame(expanded_df[join_cols]).isin(covered)]
            ann_df = pd.concat([timepoint_level, expanded_df], ignore_index=True)
        else:
            ann_df = timepoint_level
    else:
        ann_df = timepoint_level

    # Handle column name differences between annotation formats
    # annotations.py uses "label", annotation_manager.py uses "class_label"
    if "class_label" not in ann_df.columns and "label" in ann_df.columns:
        ann_df = ann_df.rename(columns={"label": "class_label"})

    # Ensure class_id exists (may be missing from annotations.py format)
    if "class_id" not in ann_df.columns:
        # Create class_id from unique class labels (sorted for deterministic ordering)
        unique_labels = sorted(ann_df["class_label"].unique())
        label_to_id = {label: i for i, label in enumerate(unique_labels)}
        ann_df["class_id"] = ann_df["class_label"].map(label_to_id)
        # Store class names for later retrieval (in class_id order)
        owner._training_class_names = unique_labels
    else:
        # Build class names from existing class_id mapping
        id_to_label = ann_df.groupby("class_id")["class_label"].first().to_dict()
        owner._training_class_names = [id_to_label[i] for i in sorted(id_to_label.keys())]

    # Debug logging
    logger.debug(f"Feature columns: {columns[:10]}...")
    logger.debug(f"Annotation columns: {list(ann_df.columns)}")
    logger.debug(f"Feature object_ids sample: {features.head(object_id_col)}")
    logger.debug(f"Annotation object_ids sample: {ann_df[object_id_col].head().tolist()}")
    logger.debug(f"Join columns: {join_cols}")

    # More detailed debug: show actual values being joined
    logger.info(f"Attempting join on columns: {join_cols}")
    logger.info(
        f"Feature timepoint range (after any adjustments): {features.min(timepoint_col)}-{features.max(timepoint_col)}"
    )
    logger.info(
        f"Annotation timepoint range (after offset): {ann_df[timepoint_col].min()}-{ann_df[timepoint_col].max()}"
    )
    if use_scene_id:
        logger.info(f"Feature scene_ids: {features.unique(scene_id_col)}")
        logger.info(f"Annotation scene_ids: {ann_df[scene_id_col].unique().tolist()}")

    # Select columns for merge - include scene_id if using it
    merge_cols = join_cols + ["class_label", "class_id"]
    # Filter to only columns that exist in ann_df
    merge_cols = [c for c in merge_cols if c in ann_df.columns]

    # One label per join key. Exact duplicates are harmless (the same cell
    # annotated twice), but a key carrying two different labels is
    # ambiguous, and merging it multiplies every feature row it touches
    # into several training examples with contradictory labels.
    ann_merge = ann_df[merge_cols].drop_duplicates()
    ambiguous = ann_merge[ann_merge.duplicated(subset=join_cols, keep=False)]
    if len(ambiguous) > 0:
        example = ambiguous[(ambiguous[join_cols] == ambiguous.iloc[0][join_cols]).all(axis=1)]
        # Naming dataset_id only helps when the conflicting annotations come
        # from different projects; inside one dataset it is wrong advice.
        if dataset_id_col in join_cols:
            spans_datasets = False
        elif dataset_id_col in ann_df.columns:
            conflicting = ann_df.merge(ambiguous[join_cols].drop_duplicates(), on=join_cols)
            spans_datasets = bool(conflicting.groupby(join_cols, dropna=False)[dataset_id_col].nunique().max() > 1)
        else:
            spans_datasets = True
        remedy = (
            f"Pooled annotations from several projects need a '{dataset_id_col}' column on both the features "
            f"table and the annotations so each project's cells stay distinct; otherwise drop the conflicting "
            f"annotations or train each project separately."
            if spans_datasets
            else "Drop or correct the conflicting annotations so each key carries one class_label/class_id."
        )
        raise ValueError(
            f"{len(ambiguous)} annotations share a join key {join_cols} but carry conflicting class "
            f"labels/ids, e.g. {example.to_dict('records')}. {remedy}"
        )

    # Merge features with annotations
    merged = features.merge(ann_merge, join_cols, dataset_id_col if use_dataset_id else None, owner.feature_columns)
    logger.info(f"Merge result: {len(merged)} rows")

    # Exclude unlabeled if requested
    if exclude_unlabeled:
        merged = merged[merged["class_label"] != "unlabeled"]

    if len(merged) == 0:
        logger.warning("No matching samples found between features and annotations")
        logger.warning(
            f"Feature data has {features.n_rows} rows with {object_id_col} "
            f"range [{features.min(object_id_col)}-{features.max(object_id_col)}]"
        )
        logger.warning(
            f"Annotation data has {len(ann_df)} rows with {object_id_col} "
            f"range [{ann_df[object_id_col].min()}-{ann_df[object_id_col].max()}]"
        )
        if use_scene_id:
            logger.warning(f"Feature scene_ids: {features.unique(scene_id_col)}")
            logger.warning(f"Annotation scene_ids: {ann_df[scene_id_col].unique().tolist()}")
        if use_dataset_id:
            logger.warning(f"Feature dataset_ids: {features.unique_dataset_ids(dataset_id_col)}")
            logger.warning(f"Annotation dataset_ids: {ann_df[dataset_id_col].unique().tolist()}")
        return np.array([]), np.array([]), np.array([])

    X = merged[owner.feature_columns].values
    y = merged["class_id"].values.astype(int)
    sample_ids = merged[[object_id_col, timepoint_col]].values
    # Scene of each row, for scene-grouped cross-validation (ClassifierTrainer.fit(groups=...)).
    # A scene name is only unique within a dataset, so pooled datasets key on both.
    if use_scene_id and use_dataset_id:
        owner.last_training_groups = (
            merged[dataset_id_col].astype(str) + "/" + merged[scene_id_col].astype(str)
        ).to_numpy()
    else:
        owner.last_training_groups = merged[scene_id_col].to_numpy() if use_scene_id else None

    logger.info(f"Created training data: {len(X)} samples, {len(np.unique(y))} classes")

    return X, y, sample_ids


class _TableFeatures:
    """The feature side of the training join for a FeatureTable read in row blocks.

    ``cast_ids`` makes one pass over the key columns (casting them as the
    in-memory loader casts its data, and collecting the ranges, the scene and
    dataset ids, and the timepoints of every object an object-level annotation
    may name); ``merge`` makes one pass over the keys and features, keeping
    only the labelled rows.
    """

    def __init__(self, loader: StreamingFeatureLoader, scene_id_col: str, dataset_id_col: str):
        self.loader = loader
        self.scene_id_col = scene_id_col
        self.dataset_id_col = dataset_id_col
        self._casts: list[str] = []
        self._stats: dict[Any, Any] = {}

    @property
    def columns(self) -> list[str]:
        return self.loader.table.columns

    @property
    def n_rows(self) -> int:
        return self.loader.table.num_rows

    def _apply_casts(self, frame: pd.DataFrame) -> pd.DataFrame:
        for column in self._casts:
            frame[column] = frame[column].astype(int)
        return frame

    def cast_ids(self, object_id_col: str, timepoint_col: str, candidates, candidate_scene_col) -> None:
        columns = self.columns
        self._casts = [c for c in (object_id_col, timepoint_col) if c in columns]
        keys = list(
            dict.fromkeys(
                self._casts + [c for c in (self.scene_id_col, self.dataset_id_col, candidate_scene_col) if c in columns]
            )
        )
        lows: dict[str, list[Any]] = {c: [] for c in keys}
        highs: dict[str, list[Any]] = {c: [] for c in keys}
        heads: dict[str, list[Any]] = {c: [] for c in keys}
        uniques: dict[str, dict[Any, None]] = {c: {} for c in keys}
        timepoint_rows: list[pd.DataFrame] = []
        by_scene = candidate_scene_col is not None and candidate_scene_col in columns
        candidate_ids = sorted({c[0] for c in candidates} if by_scene else candidates)
        candidate_pairs = list(candidates) if by_scene else []
        rows_kept = [c for c in (object_id_col, candidate_scene_col if by_scene else None, timepoint_col) if c]
        for frame in self.loader.table.iter_frames(keys):
            frame = self._apply_casts(frame)
            for column in keys:
                series = frame[column]
                if column in self._casts:
                    lows[column].append(series.min())
                    highs[column].append(series.max())
                if len(heads[column]) < 5:
                    heads[column].extend(series.head(5 - len(heads[column])).tolist())
                if column in (self.scene_id_col,):
                    uniques[column].update(dict.fromkeys(series.unique().tolist()))
            if candidate_ids and object_id_col in frame.columns and timepoint_col in frame.columns:
                hit = frame.loc[frame[object_id_col].isin(candidate_ids), rows_kept]
                if by_scene and len(hit):
                    pairs = pd.MultiIndex.from_arrays([hit[object_id_col], hit[candidate_scene_col]])
                    hit = hit[pairs.isin(candidate_pairs)]
                if len(hit):
                    timepoint_rows.append(hit.drop_duplicates())
        for column in keys:
            if column in self._casts:
                empty = pd.Series([], dtype=int)
                self._stats[("min", column)] = min(lows[column]) if lows[column] else empty.min()
                self._stats[("max", column)] = max(highs[column]) if highs[column] else empty.max()
            self._stats[("head", column)] = heads[column]
            self._stats[("unique", column)] = list(uniques[column])
        self._timepoint_rows = timepoint_rows
        self._timepoint_keys = rows_kept

    def _stat(self, kind: str, column: str):
        if (kind, column) not in self._stats:
            raise KeyError(column)
        return self._stats[(kind, column)]

    def min(self, column: str):
        return self._stat("min", column)

    def max(self, column: str):
        return self._stat("max", column)

    def head(self, column: str) -> list[Any]:
        return self._stat("head", column)

    def unique(self, column: str) -> list[Any]:
        return self._stat("unique", column)

    def unique_dataset_ids(self, column: str) -> list[Any]:
        # Only the no-match warning asks, so it gets its own pass rather than
        # every run normalising the column (which a categorical refuses).
        found: dict[Any, None] = {}
        for frame in self.loader.table.iter_frames([column]):
            found.update(dict.fromkeys(frame[column].fillna("").astype(str).unique().tolist()))
        return list(found)

    def object_timepoints(self, object_id_col, timepoint_col, scene_id_col, object_ids):
        wanted = set(pd.Series(object_ids).tolist())
        parts = [p[p[object_id_col].isin(wanted)] for p in self._timepoint_rows]
        return _merge_timepoints([p for p in parts if len(p)], object_id_col, timepoint_col, scene_id_col)

    def merge(self, ann_merge: pd.DataFrame, join_cols: list[str], dataset_id_col: str | None, feature_columns):
        # Feature-table columns that also exist in ann_merge are read too, so
        # pandas suffixes them exactly as it did when the whole table was merged.
        clashes = [c for c in ann_merge.columns if c in self.columns and c not in join_cols]
        wanted = list(dict.fromkeys([*join_cols, *self._casts, *clashes, *feature_columns]))
        parts = []
        for frame in self.loader.frames(wanted):
            frame = self._apply_casts(frame)
            if dataset_id_col is not None:
                frame = frame.assign(**{dataset_id_col: frame[dataset_id_col].fillna("").astype(str)})
            merged = frame.merge(ann_merge, on=join_cols, how="inner")
            if len(merged):
                parts.append(self.loader._transform_features(merged))
        if not parts:
            return ann_merge.iloc[:0]
        return pd.concat(parts, ignore_index=True)


class StreamingFeatureLoader:
    """FeatureLoader's training path for a features table read in row blocks.

    The table is never held in memory: feature detection, ``normalize`` and
    ``get_training_data`` each stream it, and only the labelled rows are ever
    materialised. Every result -- the detected columns, the fitted scaler, and
    ``X, y, sample_ids`` -- is what :class:`FeatureLoader` gives for the same
    table read whole (``tests/test_classification/test_streaming_feature_loader.py``).
    """

    def __init__(
        self,
        table,
        feature_columns: list[str] | None = None,
        id_columns: list[str] | None = None,
        feature_families: str | Sequence[str] | None = None,
    ):
        from bfs2.classification.feature_table import FeatureTable

        self.table = table if isinstance(table, FeatureTable) else FeatureTable.open(table)
        self.scaler: Any | None = None
        self.last_training_groups: np.ndarray | None = None
        self._transformed_columns: set[str] = set()
        self._coerced: list[str] = []
        self.id_columns = detect_id_columns(self.table.columns) if id_columns is None else id_columns
        if feature_columns is None:
            # Detection streams every eligible text column once; with a family filter only the
            # requested families' columns are candidates, so an embeddings-only loader never
            # scans the cp_* text columns it is about to drop.
            self.feature_columns = self._detect_feature_columns(
                select_feature_families(list(self.table.columns), feature_families)
            )
        else:
            self.feature_columns = [c for c in feature_columns if c in self.table.columns]
        self.feature_columns = select_feature_families(self.feature_columns, feature_families)
        logger.info(f"Loaded {len(self)} samples with {len(self.feature_columns)} features")

    def _detect_feature_columns(self, candidates: Sequence[str] | None = None) -> list[str]:
        """FeatureLoader's detection, with the text columns' parse counts taken in one pass."""
        columns = list(self.table.columns) if candidates is None else list(candidates)
        dtypes = self.table.dtypes()

        def is_numeric(column: str) -> bool:
            return pd.api.types.is_numeric_dtype(dtypes[column])

        text = [
            c
            for c in columns
            if c not in self.id_columns
            and not any(re.match(p, c, re.IGNORECASE) for p in DEFAULT_EXCLUDE_PATTERNS)
            and not is_numeric(c)
        ]
        tallies = dict.fromkeys(text, (0, 0))
        if text:
            for frame in self.table.iter_frames(text):
                for column in text:
                    present, valid = tallies[column]
                    tallies[column] = (
                        present + int(frame[column].notna().sum()),
                        valid + int(_coerce_numeric(frame[column]).notna().sum()),
                    )
        feature_cols, self._coerced = plan_feature_columns(
            columns, self.id_columns, is_numeric, lambda column: tallies[column]
        )
        return feature_cols

    def frames(self, columns: Sequence[str]) -> Iterator[pd.DataFrame]:
        """Row blocks of ``columns``, with the detected text features coerced to numbers."""
        coerced = [c for c in self._coerced if c in columns]
        for frame in self.table.iter_frames(columns):
            for column in coerced:
                frame[column] = _coerce_numeric(frame[column])
            yield frame

    def _transform_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted scaler to the feature columns, as normalize() rewrites them in memory."""
        if self.scaler is not None:
            frame[self.feature_columns] = self.scaler.transform(frame[self.feature_columns].values)
        return frame

    def get_primary_id_column(self) -> str:
        """See FeatureLoader.get_primary_id_column."""
        return primary_id_column(self.table.columns)

    def normalize(self, method: str = "standard") -> StreamingFeatureLoader:
        """Fit a StandardScaler / RobustScaler / MinMaxScaler over the whole table (see FeatureLoader.normalize)."""
        from bfs2.classification import exact_stats

        if not HAS_SKLEARN:
            raise ImportError("scikit-learn is required for normalization. Install with: pip install scikit-learn")

        logger.info(f"Normalizing features with method='{method}'")
        # The fits differ in their optional arguments, so the dict needs its value type spelled out.
        fits: dict[str, Callable[..., Any]] = {
            "standard": exact_stats.fit_standard_scaler,
            "robust": exact_stats.fit_robust_scaler,
            "minmax": exact_stats.fit_minmax_scaler,
        }
        if method not in fits:
            raise ValueError(f"Unknown normalization method: {method}")

        def blocks():
            for frame in self.frames(self.feature_columns):
                yield frame[self.feature_columns].values

        self.scaler = fits[method](blocks, self.table.num_rows, len(self.feature_columns))
        self._transformed_columns.update(self.feature_columns)
        return self

    def get_training_data(
        self,
        annotations,
        object_id_col: str | None = None,
        timepoint_col: str = "timepoint",
        scene_id_col: str = "scene_id",
        dataset_id_col: str = "dataset_id",
        exclude_unlabeled: bool = True,
        timepoint_offset: int | None = None,
        track_id_col: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """See FeatureLoader.get_training_data; the same rows, in the same order."""
        return _join_training_data(
            self,
            _TableFeatures(self, scene_id_col, dataset_id_col),
            annotations,
            object_id_col=object_id_col,
            timepoint_col=timepoint_col,
            scene_id_col=scene_id_col,
            dataset_id_col=dataset_id_col,
            exclude_unlabeled=exclude_unlabeled,
            timepoint_offset=timepoint_offset,
            track_id_col=track_id_col,
        )

    def get_feature_names(self) -> list[str]:
        """Get list of feature column names."""
        return self.feature_columns.copy()

    def get_training_class_names(self) -> list[str]:
        """See FeatureLoader.get_training_class_names."""
        if not hasattr(self, "_training_class_names"):
            raise RuntimeError("get_training_class_names() must be called after get_training_data()")
        return self._training_class_names.copy()

    def __len__(self) -> int:
        return self.table.num_rows

    def __repr__(self) -> str:
        return f"StreamingFeatureLoader({self.table!r}, {len(self.feature_columns)} features)"
