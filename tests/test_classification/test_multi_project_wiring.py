"""The pooled path must be reachable from every surface, with one implementation.

Two surfaces (CLI, Streamlit) calling two copies of "what pooling means" is
how they drift. Both go through run_multi_project_training.
"""

from __future__ import annotations

import inspect

import pytest

# scikit-learn is in requirements-ci.txt today, but these modules FIT a model
# rather than monkeypatching one, so without the guard an environment that
# lacks it errors instead of skipping. Same pattern as test_cross_validation.
pytest.importorskip("sklearn")


@pytest.mark.unit
def test_the_cli_exposes_pooled_training():
    from bfs2.cli_entry import BFS2Console

    assert hasattr(BFS2Console, "classify_multi")
    source = inspect.getsource(BFS2Console.classify_multi)
    assert "run_multi_project_training" in source


@pytest.mark.unit
def test_the_cli_can_measure_without_training():
    from bfs2.cli_entry import BFS2Console

    params = inspect.signature(BFS2Console.classify_multi).parameters
    assert "measure_only" in params, "answering 'can these pool at all' must not require training a model"
    assert params["batch_normalize"].default == "auto"


@pytest.mark.unit
def test_a_prerequisite_problem_is_a_non_zero_exit():
    """A script must not treat a confounded pooling as a clean run."""
    from bfs2.cli_entry import BFS2Console

    source = inspect.getsource(BFS2Console.classify_multi)
    assert 'result["prerequisites"]["problems"]' in source
    assert "return 2" in source


@pytest.mark.unit
def test_the_streamlit_tab_uses_the_same_entry_point():
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification.render_pool_projects_tab)
    assert "run_multi_project_training" in source, "a second implementation would drift from the CLI's"


@pytest.mark.unit
def test_the_pool_tab_is_registered_in_the_page():
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification)
    assert '"Pool Projects"' in source
    assert "render_pool_projects_tab(params, project_root)" in source


@pytest.mark.unit
def test_the_ui_surfaces_the_measurement_not_just_a_score():
    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification._render_pool_result)
    assert "Leave-one-plate-out" in source
    assert "Random-split accuracy" in source
    assert 'result["prerequisites"]["problems"]' in source, "a confound must be shown, not buried in a log"


@pytest.mark.unit
def test_the_batch_normalization_flag_travels_with_the_model():
    """Losing it produces no error, just systematically shifted inputs.

    It must be on ClassifierTrainer: that is what BatchClassifier holds and
    what the prediction path loads.
    """
    from bfs2.classification.classifier_trainer import ClassifierTrainer

    save_source = inspect.getsource(ClassifierTrainer.save)
    load_source = inspect.getsource(ClassifierTrainer.load)
    assert '"batch_normalized": self.batch_normalized' in save_source
    assert 'data.get("batch_normalized", False)' in load_source


@pytest.mark.unit
def test_inference_normalises_against_the_predicted_plate_not_the_training_plates():
    from bfs2.classification import batch_classifier

    source = inspect.getsource(batch_classifier.BatchClassifier.predict)
    assert "normalize_new_batch" in source
    # The transform must precede the global scaler and the column extraction.
    assert source.index("normalize_new_batch") < source.index("self.trainer.scaler.transform")


@pytest.mark.unit
def test_predicting_several_plates_at_once_normalises_each_separately():
    from bfs2.classification import batch_classifier

    source = inspect.getsource(batch_classifier.BatchClassifier.predict)
    assert "groupby(batch_col" in source, "one set of stats across plates would defeat the correction"


@pytest.mark.unit
def test_a_pooled_model_can_actually_be_loaded_for_prediction(tmp_path):
    """The bundle must satisfy ClassifierTrainer.load, which is what predicts.

    A hand-rolled {model, feature_columns} dict loads as nothing usable, and a
    pooled model that cannot predict is not a feature.
    """
    import numpy as np

    from bfs2.classification.batch_classifier import BatchClassifier
    from bfs2.classification.classifier_trainer import ClassifierTrainer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = np.array(["a", "b"] * 30)
    trainer = ClassifierTrainer(model_type="random_forest", model_params={"n_estimators": 5})
    trainer.fit(X, y, class_names=["a", "b"], feature_names=[f"f{i}" for i in range(4)], compute_cv=False)
    trainer.batch_normalized = True

    path = tmp_path / "pooled.pkl"
    trainer.save(path)
    loaded = BatchClassifier.from_model_file(path)

    assert loaded.trainer.feature_names == [f"f{i}" for i in range(4)]
    assert loaded.trainer.batch_normalized is True, "the contract must survive save/load"


@pytest.mark.unit
def test_the_flag_lives_on_the_class_the_inference_path_holds():
    """BatchClassifier holds a ClassifierTrainer, not a LabelClassifier.

    Putting it on the other class made `getattr(trainer, "batch_normalized",
    False)` read False forever, silently disabling the correction.
    """
    from bfs2.classification.classifier import LabelClassifier
    from bfs2.classification.classifier_trainer import ClassifierTrainer

    assert hasattr(ClassifierTrainer(model_type="random_forest"), "batch_normalized")
    assert not hasattr(LabelClassifier(), "batch_normalized"), "two homes for one flag invites the same confusion"


@pytest.mark.unit
def test_the_pooled_run_returns_a_saveable_trainer():
    import inspect

    from bfs2.classification import multi_project

    source = inspect.getsource(multi_project.run_multi_project_training)
    assert "trainer.batch_normalized = normalize" in source
    assert '"trainer": trainer' in source


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [
        ("off", False),
        ("false", False),
        ("no", False),
        ("0", False),
        ("on", True),
        ("true", True),
        (True, True),
        (False, False),
    ],
)
def test_explicit_batch_normalize_strings_are_parsed_not_bool_coerced(value, expected):
    """bool("off") is True — every non-empty string used to enable it."""
    from bfs2.classification.multi_project import _coerce_batch_normalize

    assert _coerce_batch_normalize(value) is expected


@pytest.mark.unit
def test_an_unrecognised_batch_normalize_value_raises():
    from bfs2.classification.multi_project import _coerce_batch_normalize

    with pytest.raises(ValueError, match="batch_normalize must be"):
        _coerce_batch_normalize("maybe")


@pytest.mark.unit
def test_the_pool_tab_survives_a_streamlit_rerun():
    """A bare `if not st.button(): return` erased results on every rerun.

    That made the Save button below it unreachable: clicking Save reran the
    script, Run was False, and the whole result vanished.
    """
    import inspect

    from bfs2.ui.streamlit_app.pages import classification

    source = inspect.getsource(classification.render_pool_projects_tab)
    assert 'get_state("cls_pool_result")' in source
    assert 'set_state("cls_pool_result"' in source
