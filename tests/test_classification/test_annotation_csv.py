"""Reading annotations back from whichever CSV produced them.

Correcting labels in a spreadsheet beside a contact sheet is much faster than
re-clicking cells in napari, and a classifier's predictions.csv is the natural
seed for adapting a model to a new dataset. Three producers spell the class
column three different ways, so the importer has to normalise them — and has
to be loud about what it dropped, since silently importing a fraction of a
file looks identical to success.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.annotation_csv import (
    apply_rows_to_manager,
    describe_import,
    detect_column,
    load_annotation_rows,
    normalize_annotation_frame,
)

# The annotation tool holds THIS manager, not CellAnnotationManager. They are
# different classes with different APIs; testing the wrong one is exactly how
# a save_csv/merge call that does not exist shipped looking fine.
from bfs2.classification.annotations import AnnotationManager


def _manager_csv():
    """What CellAnnotationManager.save_csv writes."""
    return pd.DataFrame(
        {
            "scene_id": ["S1", "S1"],
            "object_id": [3, 7],
            "timepoint": [1, 2],
            "class_label": ["mitotic", "interphase"],
        }
    )


def _contact_sheet_csv():
    """What the contact-sheet export writes: BOTH annotation and prediction."""
    return pd.DataFrame(
        {
            "scene_id": ["S1", "S1"],
            "object_id": [3, 7],
            "track_id": [3, 7],
            "timepoint": [1, 2],
            "annotation_class": ["metaphase", "interphase"],
            "prediction_class": ["anaphase", "anaphase"],
            "probability": [0.9, 0.4],
        }
    )


def _predictions_csv():
    """What the classifier writes."""
    return pd.DataFrame(
        {
            "scene_id": ["S1", "S1", "S1"],
            "object_id": [3, 7, 9],
            "timepoint": [1, 2, 3],
            "predicted_class": ["mitotic", "uncertain", "interphase"],
            "confidence": [0.95, 0.2, 0.55],
        }
    )


@pytest.mark.unit
def test_detect_column_is_case_insensitive():
    """Test that a spreadsheet retitling the column still lands."""
    assert detect_column(["Scene_ID", "Class_Label"], ("class_label",)) == "Class_Label"
    assert detect_column(["a", "b"], ("class_label",)) is None


@pytest.mark.unit
def test_manager_csv_uses_class_label():
    """Test the round trip from our own save_csv output."""
    out, report = normalize_annotation_frame(_manager_csv())

    assert report["class_column"] == "class_label"
    assert list(out["class_label"]) == ["mitotic", "interphase"]


@pytest.mark.unit
def test_contact_sheet_csv_prefers_the_human_edited_column():
    """Test that annotation_class beats prediction_class.

    A contact-sheet CSV carries both. Importing prediction_class would import
    the very predictions the user opened the sheet to correct.
    """
    out, report = normalize_annotation_frame(_contact_sheet_csv())

    assert report["class_column"] == "annotation_class"
    assert list(out["class_label"]) == ["metaphase", "interphase"]


@pytest.mark.unit
def test_predictions_csv_is_accepted():
    """Test that a classifier predictions.csv can seed a training set."""
    out, report = normalize_annotation_frame(_predictions_csv())

    assert report["class_column"] == "predicted_class"
    assert "mitotic" in list(out["class_label"])


@pytest.mark.unit
def test_uncertain_rows_are_dropped():
    """Test that the classifier's placeholder never enters a training set."""
    out, report = normalize_annotation_frame(_predictions_csv())

    assert "uncertain" not in list(out["class_label"])
    assert report["n_dropped_uncertain"] == 1
    assert report["n_imported"] == 2


@pytest.mark.unit
def test_blank_labels_are_dropped():
    """Test that unlabelled rows in a hand-edited sheet are skipped.

    A third, still-labelled row keeps this about *rows*: blanking every row of a
    two-row sheet leaves a column that is empty throughout, which is the
    predictions-sheet signature and is refused as a wrong-column import instead.
    """
    df = pd.concat([_contact_sheet_csv(), _contact_sheet_csv().iloc[[0]]], ignore_index=True)
    df.loc[0, "annotation_class"] = ""
    df.loc[1, "annotation_class"] = None

    out, report = normalize_annotation_frame(df)

    assert report["n_dropped_blank"] == 2
    assert list(out["class_label"]) == ["metaphase"]


@pytest.mark.unit
def test_an_entirely_blank_annotation_column_is_refused_not_silently_empty():
    """The predictions-sheet bug: a present-but-empty column imported nothing."""
    df = _contact_sheet_csv()
    df["annotation_class"] = ""

    with pytest.raises(ValueError, match="prediction_class"):
        normalize_annotation_frame(df)


@pytest.mark.unit
def test_min_confidence_filters_predictions():
    """Test the confidence gate for seeding from classifier output."""
    _, report = normalize_annotation_frame(_predictions_csv(), min_confidence=0.9)

    assert report["confidence_column"] == "confidence"
    assert report["n_dropped_low_confidence"] == 1  # the 0.55 row; 0.2 was already uncertain
    assert report["n_imported"] == 1


@pytest.mark.unit
def test_blank_confidence_is_kept_under_a_threshold():
    """Test that hand-edited rows without a confidence survive the gate.

    A spreadsheet correction usually leaves confidence empty; dropping those
    would quietly discard exactly the user's own work.
    """
    df = _predictions_csv()
    df.loc[2, "confidence"] = None

    _, report = normalize_annotation_frame(df, min_confidence=0.9)

    assert report["n_imported"] == 2, "a blank confidence was treated as low confidence"


@pytest.mark.unit
def test_missing_class_column_raises():
    """Test that the wrong file fails loudly instead of importing nothing."""
    df = pd.DataFrame({"scene_id": ["S1"], "object_id": [1], "timepoint": [1]})

    with pytest.raises(ValueError, match="No class column"):
        normalize_annotation_frame(df)


@pytest.mark.unit
def test_describe_import_reports_every_drop_reason():
    """Test that the summary names what was discarded, not just the total."""
    _, report = normalize_annotation_frame(_predictions_csv(), min_confidence=0.9)

    summary = describe_import(report)

    assert "1/3 rows imported" in summary
    assert "uncertain" in summary
    assert "below confidence" in summary


@pytest.mark.unit
def test_the_widget_manager_lacks_merge_and_save_csv():
    """Test the assumption this module is built on.

    AnnotationManager is not CellAnnotationManager; if it ever grows these,
    the indirection here can be simplified — and if this test fails the other
    way, the importer is calling methods that do not exist.
    """
    assert not hasattr(AnnotationManager, "merge")
    assert not hasattr(AnnotationManager, "save_csv")
    assert hasattr(AnnotationManager, "add_annotation")
    assert hasattr(AnnotationManager, "to_dataframe")


@pytest.mark.unit
def test_round_trip_save_edit_append(tmp_path):
    """Test the real workflow: save CSV, correct it, append it back."""
    manager = AnnotationManager()
    manager.add_annotation(object_id=3, timepoint=1, label="interphase", scene_id="S1")
    manager.add_annotation(object_id=7, timepoint=2, label="interphase", scene_id="S1")

    csv_path = tmp_path / "annotations.csv"
    manager.to_dataframe().to_csv(csv_path, index=False)

    edited = pd.read_csv(csv_path)
    edited.loc[edited["object_id"] == 3, "label"] = "metaphase"
    edited.to_csv(csv_path, index=False)

    rows, report = load_annotation_rows(csv_path)
    assert report["class_column"] == "label"
    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 2
    assert len(manager) == 2, "a correction added a duplicate instead of updating"
    assert manager.get_annotation(object_id=3, timepoint=1, scene_id="S1") == "metaphase"


@pytest.mark.unit
def test_predictions_csv_seeds_an_empty_training_set(tmp_path):
    """Test adapting a classifier to a new dataset from its own output."""
    csv_path = tmp_path / "predictions.csv"
    _predictions_csv().to_csv(csv_path, index=False)

    rows, report = load_annotation_rows(csv_path, min_confidence=0.5)
    manager = AnnotationManager()
    counts = apply_rows_to_manager(manager, rows)

    assert report["n_imported"] == 2
    assert counts["applied"] == 2
    assert len(manager) == 2


@pytest.mark.unit
def test_appending_adds_new_rows_without_touching_others(tmp_path):
    """Test that a partial CSV corrects its rows and leaves the rest alone."""
    manager = AnnotationManager()
    manager.add_annotation(object_id=1, timepoint=1, label="interphase", scene_id="S1")
    manager.add_annotation(object_id=2, timepoint=1, label="interphase", scene_id="S1")

    partial = pd.DataFrame(
        {"scene_id": ["S1", "S1"], "object_id": [2, 99], "timepoint": [1, 1], "label": ["metaphase", "anaphase"]}
    )
    apply_rows_to_manager(manager, normalize_annotation_frame(partial)[0])

    assert manager.get_annotation(object_id=1, timepoint=1, scene_id="S1") == "interphase", "untouched row changed"
    assert manager.get_annotation(object_id=2, timepoint=1, scene_id="S1") == "metaphase", "correction did not apply"
    assert manager.get_annotation(object_id=99, timepoint=1, scene_id="S1") == "anaphase", "new row not added"
    assert len(manager) == 3


@pytest.mark.unit
def test_malformed_rows_are_skipped_not_fatal():
    """Test that one bad line does not cost the rest of a hand-edited file."""
    manager = AnnotationManager()
    rows = pd.DataFrame(
        {
            "scene_id": ["S1", "S1"],
            "object_id": [5, None],  # second row has no object id
            "timepoint": [1, 1],
            "class_label": ["mitotic", "mitotic"],
        }
    )

    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 1
    assert counts["skipped"] == 1
    assert len(manager) == 1


@pytest.mark.unit
def test_unknown_classes_are_registered_and_reported():
    """Test that a CSV with new class names imports rather than silently failing.

    add_annotation validates against the template and raises for unknown
    labels, so a classifier trained with different names would otherwise
    import zero rows.
    """
    manager = AnnotationManager()
    rows = pd.DataFrame(
        {
            "scene_id": ["S1"],
            "object_id": [1],
            "timepoint": [1],
            "class_label": ["blebbing"],  # not in the default template
        }
    )

    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 1
    assert counts["new_classes"] == ["blebbing"]
    assert "blebbing" in manager.class_names


@pytest.mark.unit
def test_unknown_classes_can_be_refused():
    """Test the opt-out: without registration, unknown labels are reported.

    A caller that wants a strict template still learns which labels were
    rejected instead of just seeing a low import count.
    """
    manager = AnnotationManager()
    rows = pd.DataFrame({"scene_id": ["S1"], "object_id": [1], "timepoint": [1], "class_label": ["blebbing"]})

    counts = apply_rows_to_manager(manager, rows, add_missing_classes=False)

    assert counts["applied"] == 0
    assert counts["rejected_labels"] == ["blebbing"]
    assert counts["new_classes"] == []


@pytest.mark.unit
def test_bulk_apply_writes_the_file_once_not_per_row(tmp_path):
    """Test that a bulk import does not rewrite the JSON on every row.

    add_annotation auto-saves the WHOLE set whenever save_path is set, so a
    400-row import would otherwise perform 400 full writes.
    """
    save_path = tmp_path / "annotations.json"
    manager = AnnotationManager(save_path=save_path)

    writes = {"n": 0}
    real_save = manager.save

    def counting_save(path=None):
        writes["n"] += 1
        return real_save(path)

    manager.save = counting_save  # type: ignore[method-assign]

    rows = pd.DataFrame(
        {
            "scene_id": ["S1"] * 5,
            "object_id": [1, 2, 3, 4, 5],
            "timepoint": [1] * 5,
            "class_label": ["interphase"] * 5,
        }
    )
    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 5
    assert writes["n"] == 1, f"expected one write for the batch, got {writes['n']}"
    assert manager.save_path == save_path, "save_path was not restored"
    assert save_path.exists()


@pytest.mark.unit
def test_bulk_apply_restores_save_path_even_when_nothing_applies(tmp_path):
    """Test that suspending autosave is undone on the no-op path too."""
    save_path = tmp_path / "annotations.json"
    manager = AnnotationManager(save_path=save_path)

    rows = pd.DataFrame({"scene_id": ["S1"], "object_id": [None], "timepoint": [1], "class_label": ["interphase"]})
    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 0
    assert manager.save_path == save_path, "save_path left suspended after a no-op import"


@pytest.mark.unit
def test_probability_column_is_exposed_as_confidence():
    """Test that a contact-sheet CSV's probability reaches the manager.

    apply_rows_to_manager reads 'confidence'; without normalisation a sheet
    that spells it 'probability' would silently import without any.
    """
    out, report = normalize_annotation_frame(_contact_sheet_csv())

    assert report["confidence_column"] == "probability"
    assert "confidence" in out.columns
    assert list(out["confidence"]) == [0.9, 0.4]


@pytest.mark.unit
def test_pandas_nulls_do_not_crash_or_become_the_string_nan():
    """Test that nullable columns are handled as blanks, not truth-tested.

    `pd.NA or ""` raises TypeError, and `str(float("nan") or "")` returns the
    literal "nan" — which as a scene_id would key annotations under a scene
    that never matches anything.
    """
    manager = AnnotationManager()
    rows = pd.DataFrame(
        {
            "scene_id": [None, float("nan")],
            "object_id": [1, 2],
            "timepoint": [1, 1],
            "class_label": pd.array(["interphase", pd.NA], dtype="string"),
        }
    )

    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 1, "a null label crashed or was imported"
    assert counts["skipped"] == 1
    # The surviving row must be keyed under the empty scene, not "nan"/"None".
    assert manager.get_annotation(object_id=1, timepoint=1, scene_id="") == "interphase"


@pytest.mark.unit
def test_whitespace_only_label_is_skipped():
    """Test that a spreadsheet cell containing only spaces is not a class."""
    manager = AnnotationManager()
    rows = pd.DataFrame({"scene_id": ["S1"], "object_id": [1], "timepoint": [1], "class_label": ["   "]})

    counts = apply_rows_to_manager(manager, rows)

    assert counts["applied"] == 0
    assert counts["skipped"] == 1


@pytest.mark.unit
class TestExcludedRowsInACorrectionsCsv:
    """A corrections CSV records the examples its reviewer REJECTED as well as
    the ones it relabelled -- 39 of 42 decisions were invisible without them,
    and they are the informative half of any QC-threshold analysis."""

    def _manager(self):
        from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

        manager = AnnotationManager(template=AnnotationTemplate())
        manager.add_annotation(object_id=1, timepoint=1, label="interphase", scene_id="P1")
        manager.add_annotation(object_id=2, timepoint=1, label="interphase", scene_id="P1")
        return manager

    def _rows(self):
        return pd.DataFrame(
            [
                {
                    "scene_id": "P1",
                    "object_id": 1,
                    "timepoint": 1,
                    "class_label": "metaphase",
                    "exclude_from_training": False,
                },
                {
                    "scene_id": "P1",
                    "object_id": 2,
                    "timepoint": 1,
                    "class_label": "metaphase",
                    "exclude_from_training": True,
                },
            ]
        )

    def test_an_excluded_row_is_never_applied_as_a_label(self):
        """Its class was read off a mask the reviewer did not trust."""
        from bfs2.classification.annotation_csv import apply_rows_to_manager

        manager = self._manager()
        counts = apply_rows_to_manager(manager, self._rows())
        assert counts["applied"] == 1
        assert manager.get_annotation(object_id=2, timepoint=1, scene_id="P1") == "interphase"

    def test_it_is_removed_when_asked(self):
        from bfs2.classification.annotation_csv import apply_rows_to_manager

        manager = self._manager()
        counts = apply_rows_to_manager(manager, self._rows(), remove_excluded=True)
        assert counts["removed"] == 1
        assert manager.get_annotation(object_id=2, timepoint=1, scene_id="P1") is None
        assert manager.get_annotation(object_id=1, timepoint=1, scene_id="P1") == "metaphase"

    def test_removal_is_off_by_default(self):
        """An unrelated CSV must not delete annotations by carrying the column."""
        from bfs2.classification.annotation_csv import apply_rows_to_manager

        manager = self._manager()
        assert apply_rows_to_manager(manager, self._rows())["removed"] == 0
        assert len(manager) == 2

    def test_a_csv_round_trip_keeps_the_flag(self, tmp_path):
        """A CSV has no booleans; "False" must not read as True."""
        from bfs2.classification.annotation_csv import apply_rows_to_manager, load_annotation_rows

        path = tmp_path / "corrections.csv"
        self._rows().to_csv(path, index=False)
        rows, _report = load_annotation_rows(path)
        manager = self._manager()
        counts = apply_rows_to_manager(manager, rows, remove_excluded=True)
        assert (counts["applied"], counts["removed"]) == (1, 1)

    def test_a_csv_without_the_column_behaves_as_before(self):
        from bfs2.classification.annotation_csv import apply_rows_to_manager

        rows = self._rows().drop(columns=["exclude_from_training"])
        manager = self._manager()
        assert apply_rows_to_manager(manager, rows, remove_excluded=True)["applied"] == 2
