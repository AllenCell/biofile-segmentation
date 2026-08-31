"""Unit tests for the classification training path in ``bfs2.api``.

C13: the classify stage constructed ``BatchClassifier(classifier_type=..., use_gpu=...)``
and then called ``.train()`` / ``.save()``. ``BatchClassifier`` takes
``(trainer, feature_loader)`` and has none of those methods, so every training
run raised TypeError before any model was fitted.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")  # to_parquet(); optional under the analytics extra

from bfs2.classification.annotation_manager import CellAnnotationManager  # noqa: E402
from bfs2.classification.batch_classifier import BatchClassifier  # noqa: E402
from bfs2.classification.classifier_trainer import ClassifierTrainer  # noqa: E402


def _features(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "object_id": np.arange(1, n + 1),
            "timepoint": 0,
            "scene_id": 0,
            "area": rng.normal(100, 10, n),
            "intensity_mean": rng.normal(50, 5, n),
            "eccentricity": rng.random(n),
            "solidity": rng.random(n),
        }
    )


def _annotations(n_labelled: int = 40) -> CellAnnotationManager:
    m = CellAnnotationManager()
    for i in range(1, n_labelled + 1):
        m.annotate(object_id=i, timepoint=0, class_label="A" if i <= n_labelled // 2 else "B")
    return m


@pytest.mark.unit
def test_batch_classifier_takes_a_trainer_not_a_classifier_type():
    """Test the constructor contract the old call violated.

    Pins the signature so a future edit cannot silently reintroduce
    ``BatchClassifier(classifier_type=..., use_gpu=...)``.
    """
    import inspect

    params = inspect.signature(BatchClassifier.__init__).parameters
    assert "trainer" in params
    assert "classifier_type" not in params
    assert "use_gpu" not in params


@pytest.mark.unit
def test_batch_classifier_has_no_train_or_save():
    """Test that training and saving are not BatchClassifier's responsibility.

    The old code called both; neither exists, so the failure was unavoidable.
    """
    assert not hasattr(BatchClassifier, "train")
    assert not hasattr(BatchClassifier, "save")
    assert hasattr(ClassifierTrainer, "fit")
    assert hasattr(ClassifierTrainer, "save")


@pytest.mark.integration
def test_classification_trains_and_writes_a_model(tmp_path):
    """Test that the classify stage trains, predicts and saves end to end.

    This is the case that previously raised TypeError on every call.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    _features().to_parquet(features_path)
    annotations_path = tmp_path / "annotations.json"
    _annotations().save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )

    assert result.success, f"training failed: {result.error_message}"
    assert result.model_path is not None and result.model_path.exists()
    assert result.num_classified == 60, "every row should get a prediction, not only the labelled ones"

    predictions = pd.read_csv(result.predictions_path)
    assert len(predictions) == 60
    assert "predicted_class" in predictions.columns


@pytest.mark.integration
def test_trained_model_can_be_loaded_back_for_prediction(tmp_path):
    """Test that the saved model round-trips through the predict-only path.

    Saving via the trainer must produce a file BatchClassifier.from_model_file
    can read, or training and prediction would use incompatible formats.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    features = _features()
    features.to_parquet(features_path)
    annotations_path = tmp_path / "annotations.json"
    _annotations().save(annotations_path)

    trained = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert trained.success

    reloaded = BatchClassifier.from_model_file(trained.model_path)
    predictions = reloaded.predict(features)
    assert len(predictions) == len(features)


@pytest.mark.integration
def test_missing_annotations_are_reported_clearly(tmp_path):
    """Test that training without annotations fails with a usable message."""
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    _features().to_parquet(features_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=None,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert not result.success
    assert "annotation" in (result.error_message or "").lower()


@pytest.mark.integration
def test_no_overlap_between_features_and_annotations_is_explained(tmp_path):
    """Test that a failed join says so rather than raising deep in sklearn.

    An empty training set previously reached ``fit`` and produced an opaque
    error; the message now names both files and the columns that must line up.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    _features().to_parquet(features_path)

    # annotate object ids that do not exist in the feature table
    m = CellAnnotationManager()
    for i in range(9000, 9010):
        m.annotate(object_id=i, timepoint=0, class_label="A")
    annotations_path = tmp_path / "annotations.json"
    m.save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert not result.success
    msg = (result.error_message or "").lower()
    assert "no samples matched" in msg or "match" in msg


@pytest.mark.integration
def test_use_gpu_true_still_trains_on_a_cpu_model_type(tmp_path):
    """Test that requesting GPU with a CPU model type trains rather than crashing.

    use_gpu defaults to True, so this is the DEFAULT path — a mistake in the
    branch that reports the mismatch would break almost every training run.
    Every other test here passes use_gpu=False and would not reach it.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    _features().to_parquet(features_path)
    annotations_path = tmp_path / "annotations.json"
    _annotations().save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=True,
        )
    )
    assert result.success, f"the default use_gpu=True path failed: {result.error_message}"
    assert result.model_path is not None and result.model_path.exists()


@pytest.mark.unit
def test_gpu_is_selected_by_model_type_not_by_a_flag():
    """Test that a GPU classifier is named, not toggled.

    ClassifierTrainer has no use_gpu switch, so a caller passing use_gpu=True
    with a CPU model type must be told rather than silently trained on CPU.
    """
    import inspect

    from bfs2 import api

    assert "use_gpu" not in inspect.signature(ClassifierTrainer.__init__).parameters

    # Assert the STATIC alias map, not the runtime registry: GPU classifiers only
    # register when CuPy is importable, so `list_available_classifiers()` has no
    # gpu entry in CI and the old assertion failed there for environmental
    # reasons rather than behavioural ones.
    assert any(
        "gpu" in candidate.lower() for candidates in api._CLASSIFIER_TYPE_ALIASES.values() for candidate in candidates
    ), "selection by name requires at least one gpu variant in the alias map"

    src = inspect.getsource(api.run_classification)
    assert "has no effect for classifier_type" in src, "a GPU request must not be silently ignored"


# ------------------------------------------------- review follow-ups (lane 06)
def _separable_features(n: int = 60) -> pd.DataFrame:
    """Features where the two classes are trivially separable by area."""
    rng = np.random.default_rng(0)
    area = np.concatenate([rng.normal(50, 2, n // 2), rng.normal(200, 2, n // 2)])
    return pd.DataFrame(
        {
            "object_id": np.arange(1, n + 1),
            "timepoint": 0,
            "scene_id": 0,
            "area": area,
            "intensity_mean": rng.normal(50, 5, n),
            "eccentricity": rng.random(n),
            "solidity": rng.random(n),
        }
    )


@pytest.mark.integration
def test_predicted_labels_are_the_annotated_class_names(tmp_path):
    """Test that predictions carry the real class names.

    CellAnnotationManager numbers classes from 1 (0 = unlabeled) while
    get_training_class_names() returns a compact list, and predict() indexes
    that list with the model's output. Fitting on the raw ids shifted every
    label by one: "A" came back as "B" and "B" ran off the end as "class_2",
    so NOT ONE prediction carried a correct label — while CV accuracy read
    1.000, because the model itself was fine.

    Asserting column names and row counts does not catch this. Assert values.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features = _separable_features()
    features_path = tmp_path / "features.parquet"
    features.to_parquet(features_path)

    m = CellAnnotationManager()
    for i in range(1, 21):  # small area -> A
        m.annotate(object_id=i, timepoint=0, class_label="A")
    for i in range(31, 51):  # large area -> B
        m.annotate(object_id=i, timepoint=0, class_label="B")
    annotations_path = tmp_path / "annotations.json"
    m.save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert result.success, result.error_message

    predictions = pd.read_csv(result.predictions_path)
    labels = set(predictions["predicted_class"].unique())
    assert labels <= {"A", "B"}, f"predictions contain labels that were never annotated: {labels}"
    assert labels == {"A", "B"}, f"expected both classes to be predicted, got {labels}"

    # and the labels must track the feature that separates them
    small = predictions.merge(features[["object_id", "area"]], on="object_id")
    assert small[small["area"] < 100]["predicted_class"].eq("A").all(), "small objects should be A"
    assert small[small["area"] > 100]["predicted_class"].eq("B").all(), "large objects should be B"


@pytest.mark.integration
def test_class_distribution_is_populated(tmp_path):
    """Test that the result carries a class distribution.

    It was keyed on a "class" column, but predict() emits "predicted_class",
    so every successful run returned an empty distribution.
    """
    from bfs2.api import run_classification
    from bfs2.types.requests import ClassificationRequest

    features_path = tmp_path / "features.parquet"
    _separable_features().to_parquet(features_path)
    annotations_path = tmp_path / "annotations.json"
    _annotations().save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
        )
    )
    assert result.success, result.error_message
    assert result.class_distribution, "class_distribution must not be empty on a successful run"
    assert sum(result.class_distribution.values()) == result.num_classified
    # ClassificationResult declares dict[str, int] and to_dict() feeds the
    # manifest, so the counts must be built-in ints, not numpy scalars.
    assert all(type(name) is str for name in result.class_distribution)
    assert all(type(count) is int for count in result.class_distribution.values())
    json.dumps(result.to_dict()["class_distribution"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "requested",
    ["random_forest", "gradient_boost", "svm", "ridge", "logistic"],
)
def test_every_contract_classifier_type_resolves(requested: str):
    """Test that all five Literal values map onto a registered trainer key.

    Three of them ("gradient_boost", "logistic", "ridge") are registered under
    different names, and "ridge" is "ridge_gpu" when CuPy is present. The old
    code crashed before reaching the trainer, so this never surfaced.
    """
    from bfs2.api import _resolve_classifier_type

    resolved = _resolve_classifier_type(requested)
    assert resolved in ClassifierTrainer.list_available_classifiers()


@pytest.mark.unit
def test_unknown_classifier_type_lists_what_is_available():
    """Test that an unusable classifier_type fails with an actionable message."""
    from bfs2.api import _resolve_classifier_type

    with pytest.raises(ValueError, match="not available"):
        _resolve_classifier_type("definitely_not_a_classifier")


@pytest.mark.unit
def test_requested_cv_folds_reach_the_trainer():
    """Test that cross_validation_folds is forwarded rather than defaulted."""
    import inspect

    from bfs2 import api

    src = inspect.getsource(api.run_classification)
    assert "cv_folds=request.cross_validation_folds" in src


# ---------------------------------------- central id->name fix (all callers)
@pytest.mark.integration
def test_batch_classifier_labels_predictions_correctly(tmp_path):
    """Test that predict() maps class ids to names via the ids the model saw.

    This is the sequence the Streamlit page uses (classification.py:2226), NOT
    the API path. It indexed class_names positionally by predicted id, and
    CellAnnotationManager numbers classes from 1 (0 = unlabeled) while
    class_names is compact — so every name shifted by one and the highest id ran
    off the end as "class_N".

    Model quality was never affected (metrics are computed on ids); only the
    human-readable label was wrong. Fixing it in api.py alone would have left
    every UI batch-prediction export mislabeled.
    """
    from bfs2.classification.feature_loader import FeatureLoader

    features = _separable_features()
    m = CellAnnotationManager()
    for i in range(1, 21):
        m.annotate(object_id=i, timepoint=0, class_label="A")
    for i in range(31, 51):
        m.annotate(object_id=i, timepoint=0, class_label="B")

    loader = FeatureLoader(features)
    X, y, _ = loader.get_training_data(m)
    assert min(y) == 1, "precondition: annotation class ids start at 1, not 0"

    trainer = ClassifierTrainer(model_type="random_forest")
    trainer.fit(X, y, class_names=loader.get_training_class_names(), feature_names=loader.feature_columns, cv_folds=3)

    predictions = BatchClassifier(trainer).predict(features)
    labels = set(predictions["predicted_class"].unique())
    assert labels <= {"A", "B"}, f"invented labels: {labels - {'A', 'B'}}"

    merged = predictions.merge(features[["object_id", "area"]], on="object_id")
    assert merged[merged["area"] < 100]["predicted_class"].eq("A").all()
    assert merged[merged["area"] > 100]["predicted_class"].eq("B").all()


@pytest.mark.integration
def test_labels_survive_a_model_save_and_reload(tmp_path):
    """Test that a reloaded model still labels predictions correctly.

    The mapping relies on ``model.classes_``, which is part of the fitted
    estimator; if that did not survive pickling, predictions from a saved model
    would silently revert to the shifted names.
    """
    from bfs2.classification.feature_loader import FeatureLoader

    features = _separable_features()
    m = CellAnnotationManager()
    for i in range(1, 21):
        m.annotate(object_id=i, timepoint=0, class_label="A")
    for i in range(31, 51):
        m.annotate(object_id=i, timepoint=0, class_label="B")

    loader = FeatureLoader(features)
    X, y, _ = loader.get_training_data(m)
    trainer = ClassifierTrainer(model_type="random_forest")
    trainer.fit(X, y, class_names=loader.get_training_class_names(), feature_names=loader.feature_columns, cv_folds=3)

    model_path = tmp_path / "model.pkl"
    trainer.save(model_path)

    reloaded = BatchClassifier.from_model_file(model_path)
    predictions = reloaded.predict(features)
    merged = predictions.merge(features[["object_id", "area"]], on="object_id")
    assert merged[merged["area"] < 100]["predicted_class"].eq("A").all()
    assert merged[merged["area"] > 100]["predicted_class"].eq("B").all()


@pytest.mark.unit
def test_zero_based_class_ids_are_unchanged():
    """Test that a model already trained on 0-based ids behaves as before.

    The fix must not perturb callers whose ids already line up positionally.
    """
    import numpy as np

    from bfs2.classification.batch_classifier import _build_class_id_to_name

    trainer = ClassifierTrainer(model_type="random_forest")
    X = np.random.default_rng(0).random((40, 4))
    y = np.array([0] * 20 + [1] * 20)
    trainer.fit(X, y, class_names=["first", "second"], feature_names=list("abcd"), cv_folds=2)

    assert _build_class_id_to_name(trainer) == {0: "first", 1: "second"}


@pytest.mark.unit
def test_mapping_falls_back_when_the_model_cannot_supply_ids():
    """Test the fallback for a trainer with no fitted model.

    An already-saved model that cannot report classes_ must still produce names
    rather than raising.
    """
    from types import SimpleNamespace

    from bfs2.classification.batch_classifier import _build_class_id_to_name

    assert _build_class_id_to_name(SimpleNamespace(class_names=["x", "y"], model=None)) == {0: "x", 1: "y"}


@pytest.mark.unit
def test_non_contiguous_fitted_ids_refuse_to_be_named_positionally():
    """Test that an unalignable id/name pairing raises rather than mislabelling.

    A class with no training samples leaves fitted ids [1, 3] against names
    ["A", "B", "C"]. Falling back to positional naming there labels id 1 as "B"
    -- the very defect this helper exists to prevent -- so it must fail loudly.
    """
    from types import SimpleNamespace

    from bfs2.classification.batch_classifier import _build_class_id_to_name

    trainer = SimpleNamespace(
        class_names=["A", "B", "C"],
        model=SimpleNamespace(classes_=np.array([1, 3])),
    )
    with pytest.raises(ValueError, match="class ids"):
        _build_class_id_to_name(trainer)
