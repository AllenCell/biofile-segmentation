"""Tests for classifier trainer."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification

from bfs2.classification.classifier_trainer import (
    AVAILABLE_CLASSIFIERS,
    SUPPORTS_CLASS_WEIGHT,
    ClassifierTrainer,
    ClassifierTrainingResult,
    inject_balanced_class_weight,
)


class TestTrainingResult:
    """Tests for ClassifierTrainingResult dataclass."""

    def test_training_result_to_dict(self):
        """Test converting training result to dict."""
        result = ClassifierTrainingResult(
            accuracy=0.95,
            balanced_accuracy=0.94,
            precision=np.array([0.9, 0.95]),
            recall=np.array([0.92, 0.96]),
            f1=np.array([0.91, 0.955]),
            confusion_matrix=np.array([[45, 5], [3, 47]]),
            class_names=["class_a", "class_b"],
            feature_importances=np.array([0.3, 0.5, 0.2]),
            feature_names=["f1", "f2", "f3"],
            n_samples=100,
            n_features=3,
            model_type="random_forest",
        )

        d = result.to_dict()
        assert d["accuracy"] == 0.95
        assert len(d["precision"]) == 2
        assert len(d["feature_importances"]) == 3


class TestClassifierTrainer:
    """Tests for ClassifierTrainer."""

    @pytest.fixture
    def sample_data(self):
        """Create sample classification data."""
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=42,
        )
        return X, y

    @pytest.fixture
    def binary_data(self):
        """Create sample binary classification data."""
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            n_classes=2,
            random_state=42,
        )
        return X, y

    def test_list_available_classifiers(self):
        """Test listing available classifiers."""
        classifiers = ClassifierTrainer.list_available_classifiers()
        assert "random_forest" in classifiers
        assert "svm" in classifiers
        assert "logistic_regression" in classifiers

    def test_create_trainer(self):
        """Test creating trainer."""
        trainer = ClassifierTrainer(model_type="random_forest")
        assert trainer.model_type == "random_forest"
        assert trainer.model is None

    def test_create_trainer_with_params(self):
        """Test creating trainer with custom parameters."""
        trainer = ClassifierTrainer(
            model_type="random_forest",
            model_params={"n_estimators": 50},
        )
        assert trainer.model_params["n_estimators"] == 50

    def test_invalid_model_type(self):
        """Test error on invalid model type."""
        with pytest.raises(ValueError, match="Unknown model type"):
            ClassifierTrainer(model_type="invalid_model")

    @pytest.mark.parametrize("model_type", ["random_forest", "logistic_regression", "knn"])
    def test_fit_multiple_models(self, sample_data, model_type):
        """Test training multiple model types."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type=model_type)
        result = trainer.fit(
            X,
            y,
            class_names=["class_0", "class_1", "class_2"],
            cv_folds=3,
        )

        assert result.accuracy > 0.3  # Better than random
        assert trainer.model is not None

    def test_fit_with_feature_names(self, sample_data):
        """Test training with feature names."""
        X, y = sample_data
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

        trainer = ClassifierTrainer(model_type="random_forest")
        result = trainer.fit(X, y, feature_names=feature_names)

        assert trainer.feature_names == feature_names
        assert result.feature_names == feature_names

    def test_predict(self, sample_data):
        """Test prediction."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X, y)

        predictions = trainer.predict(X)
        assert len(predictions) == len(X)
        assert set(predictions).issubset(set(y))

    def test_predict_before_fit(self, sample_data):
        """Test error when predicting before fit."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")

        with pytest.raises(RuntimeError, match="not trained"):
            trainer.predict(X)

    def test_predict_proba(self, sample_data):
        """Test probability prediction."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X, y)

        proba = trainer.predict_proba(X)
        assert proba.shape == (len(X), len(np.unique(y)))
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_with_confidence(self, sample_data):
        """Test prediction with confidence scores."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X, y)

        predictions, confidences, proba = trainer.predict_with_confidence(X)
        assert len(predictions) == len(X)
        assert len(confidences) == len(X)
        assert all(0 <= c <= 1 for c in confidences)

    @pytest.mark.unit
    def test_predict_with_confidence_non_zero_based_ids_maps_through_classes(self):
        """Test that the no-proba fallback maps predictions through model.classes_."""
        from sklearn.linear_model import RidgeClassifierCV

        X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
        trainer = ClassifierTrainer(model_type="random_forest")
        # Class ids from CellAnnotationManager start at 1, and RidgeClassifierCV
        # has no predict_proba, so this exercises the one-hot fallback.
        trainer.model = RidgeClassifierCV(cv=2).fit(X, np.array([1, 1, 1, 2, 2, 2]))
        trainer.class_names = ["healthy", "apoptotic"]

        predictions, confidences, probabilities = trainer.predict_with_confidence(X)

        assert probabilities.shape == (6, 2)
        assert np.array_equal(trainer.model.classes_[probabilities.argmax(axis=1)], predictions)
        assert np.array_equal(probabilities.sum(axis=1), np.ones(6))
        assert np.array_equal(confidences, np.ones(6))

    @pytest.mark.unit
    def test_predict_with_confidence_propagates_predict_proba_failure(self, sample_data):
        """Test that a real predict_proba failure is not disguised as no-proba support."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="logistic_regression")
        trainer.fit(X, y)

        def boom(_X):
            raise ValueError("synthetic predict_proba failure")

        trainer.model.predict_proba = boom

        with pytest.raises(ValueError, match="synthetic predict_proba failure"):
            trainer.predict_with_confidence(X)

    def test_feature_importance(self, sample_data):
        """Test feature importance extraction."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        result = trainer.fit(X, y)

        assert result.feature_importances is not None
        assert len(result.feature_importances) == X.shape[1]

        # Test importance DataFrame
        df = trainer.get_feature_importance_df()
        assert df is not None
        assert "feature" in df.columns
        assert "importance" in df.columns

    def test_cross_validation(self, sample_data):
        """Test cross-validation scores."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        result = trainer.fit(X, y, cv_folds=5, compute_cv=True)

        assert result.cv_scores is not None
        assert len(result.cv_scores) == 5
        assert result.cv_predictions is not None

    def test_evaluate(self, sample_data):
        """Test model evaluation on test data."""
        X, y = sample_data

        # Split data
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]

        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X_train, y_train)

        metrics = trainer.evaluate(X_test, y_test)
        assert "accuracy" in metrics
        assert "balanced_accuracy" in metrics
        assert "f1_macro" in metrics
        assert "confusion_matrix" in metrics

    def test_save_and_load(self, sample_data):
        """Test saving and loading model."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X, y, class_names=["a", "b", "c"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.pkl"
            trainer.save(path)

            loaded = ClassifierTrainer.load(path)
            assert loaded.model_type == "random_forest"
            assert loaded.class_names == ["a", "b", "c"]

            # Predictions should match
            pred_original = trainer.predict(X)
            pred_loaded = loaded.predict(X)
            np.testing.assert_array_equal(pred_original, pred_loaded)

    def test_save_metadata(self, sample_data):
        """Test saving metadata to JSON."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="random_forest")
        trainer.fit(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "metadata.json"
            trainer.save_metadata(path)
            assert path.exists()

    def test_training_result_metrics(self, binary_data):
        """Test training result contains correct metrics."""
        X, y = binary_data
        trainer = ClassifierTrainer(model_type="random_forest")
        result = trainer.fit(X, y, class_names=["negative", "positive"])

        assert 0 <= result.accuracy <= 1
        assert 0 <= result.balanced_accuracy <= 1
        assert len(result.precision) == 2
        assert len(result.recall) == 2
        assert len(result.f1) == 2
        assert result.confusion_matrix.shape == (2, 2)

    def test_svm_probability(self, sample_data):
        """Test SVM with probability estimates."""
        X, y = sample_data
        trainer = ClassifierTrainer(model_type="svm")
        trainer.fit(X, y)

        # SVM should support probability (set in default params)
        proba = trainer.predict_proba(X)
        assert proba.shape[1] == len(np.unique(y))

    def test_small_dataset(self):
        """Test handling of small dataset."""
        X = np.random.randn(10, 5)
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

        trainer = ClassifierTrainer(model_type="random_forest")
        # Should reduce CV folds automatically
        result = trainer.fit(X, y, cv_folds=5)
        assert result.accuracy is not None


class TestBalancedClassWeight:
    """Tests for balanced class weight support."""

    @pytest.mark.unit
    def test_inject_balanced_class_weight_supported_model(self):
        """Test inject_balanced_class_weight adds class_weight for supported models."""
        params, msg = inject_balanced_class_weight("random_forest", None)
        assert params["class_weight"] == "balanced"
        assert msg is None

    @pytest.mark.unit
    def test_inject_balanced_class_weight_unsupported_model(self):
        """Test inject_balanced_class_weight skips for unsupported models."""
        params, msg = inject_balanced_class_weight("knn", None)
        assert params is None
        assert "does not support" in msg

    @pytest.mark.unit
    def test_inject_balanced_class_weight_preserves_existing_params(self):
        """Test inject_balanced_class_weight preserves existing model params."""
        existing = {"n_estimators": 200}
        params, msg = inject_balanced_class_weight("random_forest", existing)
        assert params["class_weight"] == "balanced"
        assert params["n_estimators"] == 200
        assert msg is None

    @pytest.mark.unit
    def test_supports_class_weight_known_models(self):
        """Test that known models are in the support set."""
        assert "random_forest" in SUPPORTS_CLASS_WEIGHT
        assert "extra_trees" in SUPPORTS_CLASS_WEIGHT
        assert "svm" in SUPPORTS_CLASS_WEIGHT
        assert "logistic_regression" in SUPPORTS_CLASS_WEIGHT

    @pytest.mark.unit
    def test_supports_class_weight_excludes_unsupported(self):
        """Test that unsupported models are NOT in the support set."""
        assert "gradient_boosting" not in SUPPORTS_CLASS_WEIGHT
        assert "adaboost" not in SUPPORTS_CLASS_WEIGHT
        assert "knn" not in SUPPORTS_CLASS_WEIGHT

    @pytest.mark.unit
    def test_trainer_with_balanced_class_weight(self):
        """Test ClassifierTrainer works with class_weight='balanced'."""
        X, y = make_classification(n_samples=100, n_features=10, n_classes=3, n_informative=5, random_state=42)
        trainer = ClassifierTrainer(
            model_type="random_forest",
            model_params={"class_weight": "balanced"},
        )
        result = trainer.fit(X, y, class_names=["c0", "c1", "c2"], cv_folds=3)
        assert result.accuracy > 0
        assert result.balanced_accuracy > 0


class TestClassificationParameterDefaults:
    """Tests for new classification parameter schema defaults."""

    @pytest.mark.unit
    def test_balanced_weights_default(self):
        """Test cls_use_balanced_weights defaults to False."""
        from bfs2.config.parameter_schema import ClassificationParameters

        p = ClassificationParameters()
        assert p.cls_use_balanced_weights is False

    @pytest.mark.unit
    def test_annotation_mode_default(self):
        """Test cls_ann_file_mode defaults to 'New annotation file'."""
        from bfs2.config.parameter_schema import ClassificationParameters

        p = ClassificationParameters()
        assert p.cls_ann_file_mode == "New annotation file"
        assert p.cls_ann_existing_file == ""
