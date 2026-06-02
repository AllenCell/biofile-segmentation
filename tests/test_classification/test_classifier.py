"""Tests for bfs2.classification.classifier module."""

import numpy as np
import pytest

from bfs2.classification.classifier import (
    ClassifierConfig,
    LabelClassifier,
    check_cuml_available,
    check_sklearn_available,
)


class TestClassifierConfig:
    """Tests for ClassifierConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = ClassifierConfig()
        assert config.n_estimators == 100
        assert config.max_depth == 16
        assert config.test_size == 0.2
        assert config.use_gpu is True
        assert config.random_state == 42

    def test_custom_values(self):
        """Test custom configuration values."""
        config = ClassifierConfig(
            n_estimators=200,
            max_depth=20,
            test_size=0.3,
            use_gpu=False
        )
        assert config.n_estimators == 200
        assert config.max_depth == 20
        assert config.test_size == 0.3
        assert config.use_gpu is False

    def test_exclude_columns_default(self):
        """Test that default exclude columns are set."""
        config = ClassifierConfig()
        assert "object_id" in config.exclude_columns
        assert "track_id" in config.exclude_columns
        assert "timepoint" in config.exclude_columns
        assert "label" in config.exclude_columns

    def test_feature_columns_empty_by_default(self):
        """Test that feature columns are empty by default."""
        config = ClassifierConfig()
        assert config.feature_columns == []

    def test_feature_columns_custom(self):
        """Test setting custom feature columns."""
        config = ClassifierConfig(feature_columns=["area", "perimeter", "circularity"])
        assert len(config.feature_columns) == 3
        assert "area" in config.feature_columns


class TestModuleAvailability:
    """Tests for availability check functions."""

    def test_check_sklearn_available(self):
        """Test sklearn availability check."""
        # sklearn should be available in test environment
        result = check_sklearn_available()
        assert isinstance(result, bool)
        # In test environment, sklearn is usually available
        assert result is True

    def test_check_cuml_available(self):
        """Test cuML availability check."""
        # cuML may or may not be available depending on environment
        result = check_cuml_available()
        assert isinstance(result, bool)


@pytest.mark.unit
class TestLabelClassifier:
    """Tests for LabelClassifier."""

    @pytest.fixture
    def sample_data(self):
        """Create sample classification data."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 3, 100)  # 3 classes
        return X, y

    @pytest.fixture
    def binary_data(self):
        """Create binary classification data."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)  # 2 classes
        return X, y

    def test_create_classifier_default(self):
        """Test creating classifier with default config."""
        classifier = LabelClassifier()
        assert classifier.config is not None
        assert isinstance(classifier.config, ClassifierConfig)

    def test_create_classifier_custom_config(self):
        """Test creating classifier with custom config."""
        config = ClassifierConfig(n_estimators=50, max_depth=10)
        classifier = LabelClassifier(config=config)
        assert classifier.config.n_estimators == 50
        assert classifier.config.max_depth == 10

    def test_force_cpu_mode(self):
        """Test forcing CPU mode."""
        classifier = LabelClassifier(use_gpu=False)
        assert classifier.is_gpu is False

    def test_with_class_names(self):
        """Test creating classifier with class names."""
        class_names = ["healthy", "diseased", "dead"]
        classifier = LabelClassifier(class_names=class_names)
        assert classifier.class_names == class_names

    @pytest.mark.skipif(not check_sklearn_available(), reason="sklearn not available")
    def test_fit_basic(self, binary_data):
        """Test basic fit operation."""
        X, y = binary_data
        classifier = LabelClassifier(use_gpu=False)  # Force CPU for testing
        classifier.fit(X, y)
        assert classifier.is_fitted is True

    @pytest.mark.skipif(not check_sklearn_available(), reason="sklearn not available")
    def test_predict_after_fit(self, binary_data):
        """Test prediction after fitting."""
        X, y = binary_data
        classifier = LabelClassifier(use_gpu=False)
        classifier.fit(X, y)
        predictions = classifier.predict(X)
        assert len(predictions) == len(X)
        assert predictions.min() >= 0
        assert predictions.max() <= 1

    @pytest.mark.skipif(not check_sklearn_available(), reason="sklearn not available")
    def test_predict_proba_after_fit(self, binary_data):
        """Test probability prediction after fitting."""
        X, y = binary_data
        classifier = LabelClassifier(use_gpu=False)
        classifier.fit(X, y)
        probas = classifier.predict_proba(X)
        assert probas.shape == (len(X), 2)
        # Probabilities should sum to 1
        assert np.allclose(probas.sum(axis=1), 1.0)

    def test_predict_before_fit_raises_error(self, binary_data):
        """Test that prediction before fit raises error."""
        X, y = binary_data
        classifier = LabelClassifier(use_gpu=False)
        with pytest.raises((RuntimeError, AttributeError)):
            classifier.predict(X)

    @pytest.mark.skipif(not check_sklearn_available(), reason="sklearn not available")
    def test_multiclass_classification(self, sample_data):
        """Test multiclass classification."""
        X, y = sample_data
        classifier = LabelClassifier(use_gpu=False)
        classifier.fit(X, y)
        predictions = classifier.predict(X)
        assert len(predictions) == len(X)
        # Check all predictions are valid classes
        assert set(predictions).issubset(set(y))

    @pytest.mark.skipif(not check_sklearn_available(), reason="sklearn not available")
    def test_feature_importances(self, binary_data):
        """Test that feature importances are available after fit."""
        X, y = binary_data
        classifier = LabelClassifier(use_gpu=False)
        classifier.fit(X, y)
        importances = classifier.feature_importances
        assert importances is not None
        assert len(importances) == X.shape[1]
        # Importances should sum to approximately 1
        assert np.isclose(importances.sum(), 1.0, atol=0.1)

    def test_config_access(self):
        """Test that config is accessible."""
        config = ClassifierConfig(n_estimators=50)
        classifier = LabelClassifier(config=config)
        assert classifier.config.n_estimators == 50
        assert classifier.config.max_depth == 16  # default

    @pytest.mark.unit
    def test_init_raises_when_no_backend_available(self, monkeypatch):
        """LabelClassifier should raise ImportError naming cuml-cu13 when
        neither cuML nor sklearn is importable."""
        from bfs2.classification import classifier as clf

        monkeypatch.setattr(clf, "HAS_CUML", False)
        monkeypatch.setattr(clf, "HAS_SKLEARN", False)

        with pytest.raises(ImportError, match="cuml-cu13.*scikit-learn"):
            clf.LabelClassifier(use_gpu=False)
