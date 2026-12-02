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
        config = ClassifierConfig(n_estimators=200, max_depth=20, test_size=0.3, use_gpu=False)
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
    def test_check_cuml_available_records_the_import_that_failed(self):
        """The UI status line shows this reason, so it must name the import and the fix."""
        from bfs2.classification import classifier as clf

        if clf.check_cuml_available():
            assert clf.CUML_UNAVAILABLE_REASON is None
        else:
            reason = clf.CUML_UNAVAILABLE_REASON
            assert reason is not None
            assert "Install cuml-cu13" in reason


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


class TestLoadRejectsNonBundlePickles:
    """`load` must name the offending file instead of failing opaquely.

    The pickle trust boundary is the path (see the module docstring), but the
    common real failure is an operator pointing `cls_model_file` at some other
    `.pkl`. That used to surface as `TypeError: list indices must be integers
    or slices, not str` from the first subscript, with no mention of the file.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "payload,expected_fragment",
        [
            ([1, 2, 3], "unpickled to a list, not a dict"),
            ({"model": None}, "missing ["),
            ("just a string", "unpickled to a str, not a dict"),
        ],
    )
    def test_wrong_pickle_contents_raise_actionable_error(self, tmp_path, payload, expected_fragment):
        import pickle

        (tmp_path / "m.pkl").write_bytes(pickle.dumps(payload))
        with pytest.raises(ValueError) as excinfo:
            LabelClassifier.load(tmp_path / "m", use_gpu=False)
        message = str(excinfo.value)
        assert expected_fragment in message
        assert "m.pkl" in message
        assert "LabelClassifier.save()" in message

    @pytest.mark.unit
    def test_truncated_pickle_raises_actionable_error(self, tmp_path):
        import pickle

        (tmp_path / "m.pkl").write_bytes(pickle.dumps({"model": 1})[:5])
        with pytest.raises(ValueError) as excinfo:
            LabelClassifier.load(tmp_path / "m", use_gpu=False)
        message = str(excinfo.value)
        assert "Could not read classifier model" in message
        assert "m.pkl" in message
        assert "Re-train the classifier" in message

    @pytest.mark.unit
    def test_pickle_raising_index_error_raises_actionable_error(self, tmp_path):
        """A malformed stream can blow up inside the reconstruction it asks for.

        A REDUCE opcode whose callable indexes out of range surfaces as
        IndexError, not UnpicklingError, so it escaped the guard as a bare
        `IndexError: list index out of range` naming no file.
        """
        import operator
        import pickle

        class _IndexesOutOfRange:
            def __reduce__(self):
                # The stream references only `_operator.getitem`, never this
                # class, so it unpickles the same way from any process.
                return (operator.getitem, ([], 0))

        (tmp_path / "m.pkl").write_bytes(pickle.dumps(_IndexesOutOfRange()))
        with pytest.raises(ValueError) as excinfo:
            LabelClassifier.load(tmp_path / "m", use_gpu=False)
        message = str(excinfo.value)
        assert "Could not read classifier model" in message
        assert "IndexError" in message
        assert "m.pkl" in message
        assert "Re-train the classifier" in message

    @pytest.mark.unit
    def test_missing_model_file_raises_actionable_error(self, tmp_path):
        """`open()` raises OSError subclasses that the unpickling handler does
        not cover, so a missing (or unreadable) file escaped as a bare
        FileNotFoundError naming a `.pkl` the operator never typed."""
        with pytest.raises(ValueError) as excinfo:
            LabelClassifier.load(tmp_path / "nope", use_gpu=False)
        message = str(excinfo.value)
        assert "Could not open classifier model" in message
        assert "nope.pkl" in message
        assert "classifier training" in message

    @pytest.mark.unit
    def test_unreadable_model_file_raises_actionable_error(self, tmp_path, monkeypatch):
        """PermissionError is the other common OSError here (a model on a share
        the run user cannot read); it must not escape untranslated either."""
        model = tmp_path / "m.pkl"
        model.write_bytes(b"")
        real_open = open

        def deny(file, *args, **kwargs):
            if str(file) == str(model):
                raise PermissionError(13, "Permission denied")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", deny)
        with pytest.raises(ValueError) as excinfo:
            LabelClassifier.load(tmp_path / "m", use_gpu=False)
        message = str(excinfo.value)
        assert "Could not open classifier model" in message
        assert "PermissionError" in message

    @pytest.mark.unit
    def test_valid_bundle_still_loads(self, tmp_path):
        """The guard must not reject a real bundle — including the optional
        keys (`class_names`, `scaler`, `normalize_method`) being absent."""
        import pickle

        (tmp_path / "m.pkl").write_bytes(
            pickle.dumps(
                {
                    "model": "sentinel-model",
                    "label_encoder": "sentinel-encoder",
                    "feature_columns": ["a", "b"],
                    "feature_importances": None,
                    "is_fitted": True,
                }
            )
        )
        clf = LabelClassifier.load(tmp_path / "m", use_gpu=False)
        assert clf._model == "sentinel-model"
        assert clf._feature_columns == ["a", "b"]
        assert clf._is_fitted is True
        assert clf._class_names == []
        assert clf.normalize_method == "none"
