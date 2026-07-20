"""Tests for feature loader."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotationManager as AnnotationManager
from bfs2.classification.feature_loader import FeatureLoader


class TestFeatureLoader:
    """Tests for FeatureLoader."""

    @pytest.fixture
    def sample_features_df(self):
        """Create sample feature DataFrame."""
        np.random.seed(42)
        return pd.DataFrame(
            {
                "track_id": [1, 1, 2, 2, 3, 3],
                "timepoint": [1, 2, 1, 2, 1, 2],
                "int_mean": np.random.randn(6),
                "int_std": np.random.randn(6) + 1,
                "voxels": np.random.randint(100, 1000, 6),
                "centroid_x": np.random.randn(6) * 100,
                "centroid_y": np.random.randn(6) * 100,
                "centroid_z": np.random.randn(6) * 10,
            }
        )

    @pytest.fixture
    def sample_annotations(self):
        """Create sample annotations."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=1, timepoint=2, class_label="healthy")
        manager.annotate(track_id=2, timepoint=1, class_label="apoptotic")
        manager.annotate(track_id=2, timepoint=2, class_label="apoptotic")
        return manager

    def test_create_loader(self, sample_features_df):
        """Test creating feature loader."""
        loader = FeatureLoader(sample_features_df)
        assert len(loader) == 6
        assert len(loader.feature_columns) > 0

    def test_auto_detect_id_columns(self, sample_features_df):
        """Test auto-detection of ID columns."""
        loader = FeatureLoader(sample_features_df)
        assert "track_id" in loader.id_columns
        assert "timepoint" in loader.id_columns

    def test_auto_detect_feature_columns(self, sample_features_df):
        """Test auto-detection of feature columns."""
        loader = FeatureLoader(sample_features_df)
        assert "int_mean" in loader.feature_columns
        assert "int_std" in loader.feature_columns
        assert "voxels" in loader.feature_columns
        # ID columns should not be in features
        assert "track_id" not in loader.feature_columns

    def test_auto_detect_rescues_object_column_with_bad_tokens(self):
        """Test that a numeric feature poisoned by non-finite tokens is kept.

        Feature extraction can serialize non-finite values as text the CSV
        parser won't read as float (e.g. Windows '1.#INF'/'-1.#IND', or
        'inf'/empty cells), making pandas read the whole column as object
        dtype. Such columns must still be detected as features (coerced),
        not silently dropped.
        """
        df = pd.DataFrame(
            {
                "track_id": [1, 2, 3, 4, 5, 6, 7],
                "timepoint": [1, 1, 1, 1, 1, 1, 1],
                # Object dtype: majority numeric, poisoned by both Windows
                # tokens and standard inf/-inf strings.
                "cp_feature": ["1.5", "2.5", "3.5", "4.5", "inf", "-inf", "1.#INF"],
                "clean_feature": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            }
        )
        loader = FeatureLoader(df)
        assert "cp_feature" in loader.feature_columns
        assert "clean_feature" in loader.feature_columns
        # The rescued column is now numeric with every bad token -- including
        # 'inf'/'-inf' -- coerced to NaN (not np.inf, which would break the
        # downstream sklearn imputer/scaler).
        assert pd.api.types.is_numeric_dtype(loader.data["cp_feature"])
        assert not np.isinf(loader.data["cp_feature"]).any()
        assert loader.data["cp_feature"].notna().sum() == 4

    def test_auto_detect_skips_genuine_text_column(self):
        """Test that a real text column (no numeric content) is not a feature."""
        df = pd.DataFrame(
            {
                "track_id": [1, 2, 3],
                "timepoint": [1, 1, 1],
                "notes": ["good", "bad", "ok"],
                "int_mean": [0.1, 0.2, 0.3],
            }
        )
        loader = FeatureLoader(df)
        assert "notes" not in loader.feature_columns
        assert "int_mean" in loader.feature_columns

    def test_explicit_feature_columns(self, sample_features_df):
        """Test explicit feature columns."""
        loader = FeatureLoader(
            sample_features_df,
            feature_columns=["int_mean", "int_std"],
        )
        assert loader.feature_columns == ["int_mean", "int_std"]

    def test_from_csv(self, sample_features_df):
        """Test loading from CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "features.csv"
            sample_features_df.to_csv(path, index=False)

            loader = FeatureLoader.from_csv(path)
            assert len(loader) == 6

    def test_get_feature_matrix(self, sample_features_df):
        """Test getting feature matrix."""
        loader = FeatureLoader(sample_features_df)
        X = loader.get_feature_matrix()
        assert isinstance(X, np.ndarray)
        assert X.shape[0] == 6
        assert X.shape[1] == len(loader.feature_columns)

    def test_normalize_standard(self, sample_features_df):
        """Test standard normalization."""
        loader = FeatureLoader(sample_features_df)
        loader.normalize(method="standard")

        X = loader.get_feature_matrix()
        # After standard scaling, each column should have mean ~0 and std ~1
        assert np.abs(X.mean(axis=0)).max() < 0.1
        assert np.abs(X.std(axis=0) - 1).max() < 0.1

    def test_normalize_robust(self, sample_features_df):
        """Test robust normalization."""
        loader = FeatureLoader(sample_features_df)
        loader.normalize(method="robust")
        assert loader.scaler is not None

    def test_normalize_minmax(self, sample_features_df):
        """Test minmax normalization."""
        loader = FeatureLoader(sample_features_df)
        loader.normalize(method="minmax")

        X = loader.get_feature_matrix()
        # Values should be in [0, 1]
        assert X.min() >= 0
        assert X.max() <= 1

    def test_impute_missing(self, sample_features_df):
        """Test imputing missing values."""
        # Add some NaN values
        sample_features_df.loc[0, "int_mean"] = np.nan
        sample_features_df.loc[2, "int_std"] = np.nan

        loader = FeatureLoader(sample_features_df)
        loader.impute_missing(strategy="median")

        X = loader.get_feature_matrix()
        assert not np.isnan(X).any()

    def test_select_features_by_variance(self, sample_features_df):
        """Test selecting features by variance."""
        # Add a constant column (zero variance)
        sample_features_df["constant"] = 1.0

        loader = FeatureLoader(sample_features_df)
        n_features_before = len(loader.feature_columns)

        loader.select_features_by_variance(threshold=0.01)
        assert "constant" not in loader.feature_columns
        assert len(loader.feature_columns) < n_features_before

    def test_get_training_data(self, sample_features_df, sample_annotations):
        """Test getting training data."""
        loader = FeatureLoader(sample_features_df)
        X, y, sample_ids = loader.get_training_data(sample_annotations)

        assert len(X) == 4  # 4 annotated samples
        assert len(y) == 4
        assert len(sample_ids) == 4
        assert X.shape[1] == len(loader.feature_columns)

    def test_get_training_data_excludes_unlabeled(self, sample_features_df):
        """Test that unlabeled samples are excluded."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=1, class_label="unlabeled")

        loader = FeatureLoader(sample_features_df)
        X, y, _ = loader.get_training_data(manager, exclude_unlabeled=True)

        assert len(X) == 1  # Only the healthy one

    def test_get_training_data_track_level(self, sample_features_df):
        """Test training data with track-level annotations."""
        manager = AnnotationManager()
        manager.annotate_track(track_id=1, class_label="healthy")
        manager.annotate_track(track_id=2, class_label="apoptotic")

        loader = FeatureLoader(sample_features_df)
        X, y, _ = loader.get_training_data(manager)

        # Should expand to all timepoints for tracks 1 and 2
        assert len(X) == 4  # 2 tracks * 2 timepoints

    def test_describe(self, sample_features_df):
        """Test feature description."""
        loader = FeatureLoader(sample_features_df)
        desc = loader.describe()
        assert isinstance(desc, pd.DataFrame)
        assert "mean" in desc.index

    def test_get_correlation_matrix(self, sample_features_df):
        """Test correlation matrix."""
        loader = FeatureLoader(sample_features_df)
        corr = loader.get_correlation_matrix()
        assert isinstance(corr, pd.DataFrame)
        assert corr.shape[0] == len(loader.feature_columns)

    def test_method_chaining(self, sample_features_df):
        """Test method chaining."""
        loader = (
            FeatureLoader(sample_features_df)
            .impute_missing(strategy="median")
            .normalize(method="standard")
            .select_features_by_variance(threshold=0.001)
        )
        assert loader is not None
        assert len(loader.feature_columns) > 0
