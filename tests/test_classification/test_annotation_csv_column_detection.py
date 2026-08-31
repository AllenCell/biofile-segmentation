"""`Train Classifier` must read whichever class column a CSV happens to use.

Four tools in this repo write that column under four different names — the
annotator's own CSV export uses ``label``, the contact sheet uses
``annotation_class``, the classifier uses ``predicted_class`` — while
``load_csv`` demanded ``class_label``. Training therefore died on a bare
pandas ``KeyError: 'class_label'`` against a CSV this codebase had just
written itself.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotationManager


def _write(tmp_path, **columns):
    path = tmp_path / "annotations.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


@pytest.mark.unit
@pytest.mark.parametrize("class_column", ["class_label", "label", "annotation_class", "predicted_class"])
def test_every_producers_class_column_is_accepted(tmp_path, class_column):
    path = _write(tmp_path, object_id=[5, 9], timepoint=[1, 1], **{class_column: ["interphase", "anaphase"]})

    manager = CellAnnotationManager.load_csv(path)

    assert len(manager.annotations) == 2


@pytest.mark.unit
def test_the_annotators_own_csv_export_round_trips(tmp_path):
    """`label` is exactly what AnnotationManager.to_dataframe writes."""
    from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

    source = AnnotationManager(AnnotationTemplate())
    source.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="s0")
    source.add_annotation(object_id=9, timepoint=2, label="anaphase", scene_id="s0")
    path = tmp_path / "round_trip.csv"
    source.to_dataframe().to_csv(path, index=False)

    assert len(CellAnnotationManager.load_csv(path).annotations) == 2


@pytest.mark.unit
def test_class_label_still_wins_when_several_columns_are_present(tmp_path):
    path = _write(
        tmp_path,
        object_id=[5],
        timepoint=[1],
        class_label=["hand_corrected"],
        predicted_class=["model_guess"],
    )

    manager = CellAnnotationManager.load_csv(path)

    labels = [a.class_label for a in manager.annotations.values()]
    assert labels == ["hand_corrected"], "a human correction must outrank the prediction it corrects"


@pytest.mark.unit
def test_a_missing_timepoint_column_defaults_rather_than_raising(tmp_path):
    path = _write(tmp_path, object_id=[5], class_label=["interphase"])

    manager = CellAnnotationManager.load_csv(path)

    assert [a.timepoint for a in manager.annotations.values()] == [1]


@pytest.mark.unit
def test_a_file_with_no_class_column_says_what_it_looked_for(tmp_path):
    path = _write(tmp_path, object_id=[5], timepoint=[1], something_else=["x"])

    with pytest.raises(ValueError, match="No class column found") as excinfo:
        CellAnnotationManager.load_csv(path)

    message = str(excinfo.value)
    assert "class_label" in message, "the error must name the candidates it tried"
    assert "something_else" in message, "and the columns the file actually has"


@pytest.mark.unit
def test_blank_labels_never_become_a_class_named_nan(tmp_path):
    """`str(nan)` is the string "nan" — it would enter the template as a class."""
    path = _write(tmp_path, object_id=[5, 9], timepoint=[1, 1], class_label=["interphase", None])

    manager = CellAnnotationManager.load_csv(path)

    assert len(manager.annotations) == 1
    assert "nan" not in manager.class_names


@pytest.mark.unit
def test_uncertain_predictions_are_not_imported_as_training_data(tmp_path):
    """The classifier writes "uncertain" below its threshold. It is a placeholder."""
    path = _write(
        tmp_path,
        object_id=[5, 9, 12],
        timepoint=[1, 1, 1],
        predicted_class=["interphase", "uncertain", "Uncertain"],
    )

    manager = CellAnnotationManager.load_csv(path)

    labels = [a.class_label for a in manager.annotations.values()]
    assert labels == ["interphase"], "case-insensitively, uncertain is not a class"


@pytest.mark.unit
def test_rows_missing_an_object_id_are_skipped_not_crashed_on(tmp_path):
    path = _write(tmp_path, object_id=[5, None], timepoint=[1, 1], class_label=["interphase", "anaphase"])

    manager = CellAnnotationManager.load_csv(path)

    assert len(manager.annotations) == 1


@pytest.mark.unit
def test_a_partial_import_is_reported_not_silent(tmp_path, caplog):
    path = _write(tmp_path, object_id=[5, 9], timepoint=[1, 1], class_label=["interphase", "uncertain"])

    with caplog.at_level("WARNING"):
        CellAnnotationManager.load_csv(path)

    assert "Skipped 1 of 2 rows" in caplog.text, "12 of 400 rows landing must not look like success"
