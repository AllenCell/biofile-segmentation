"""Which column a contact-sheet CSV's labels are read from.

A predictions contact sheet lists the least-confident, not-yet-annotated objects,
so it carries an `annotation_class` column that is empty on every row while
`prediction_class` holds all the labels. Detection keys on column *presence*, so
it picked the empty one and the import silently yielded nothing — reaching the
user as an "Append from CSV" button that appeared to do nothing at all.

The fix has to hold both directions at once: a predictions sheet must be
importable, and on an annotation sheet the human's column must still win over the
model's.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.annotation_csv import (
    candidate_class_columns,
    describe_import,
    load_annotation_rows,
    normalize_annotation_frame,
    suggest_class_column,
)


def _sheet(annotation_class, prediction_class):
    """A contact-sheet index frame with the export's real column spellings."""
    n = len(prediction_class)
    return pd.DataFrame(
        {
            "scene_id": ["P1"] * n,
            "object_id": list(range(1, n + 1)),
            "timepoint": [1] * n,
            "annotation_class": annotation_class,
            "prediction_class": prediction_class,
            "probability": [0.4] * n,
        }
    )


@pytest.mark.unit
class TestCandidateClassColumns:
    def test_it_counts_values_not_presence(self):
        counts = candidate_class_columns(_sheet(["", "", ""], ["interphase"] * 3))
        assert counts == {"annotation_class": 0, "prediction_class": 3}

    def test_a_column_the_frame_lacks_is_absent(self):
        assert "class_label" not in candidate_class_columns(_sheet(["a"], ["b"]))


@pytest.mark.unit
class TestPredictionsSheet:
    def test_it_raises_and_names_the_column_to_use(self):
        """The reported symptom was a silent no-op; it must become an instruction."""
        df = _sheet([""] * 3, ["interphase", "metaphase", "anaphase"])
        with pytest.raises(ValueError, match="prediction_class"):
            normalize_annotation_frame(df)

    def test_the_message_says_how_many_rows_were_lost(self):
        df = _sheet([""] * 3, ["interphase"] * 3)
        with pytest.raises(ValueError, match="Imported 0 of 3 rows"):
            normalize_annotation_frame(df)

    def test_the_explicit_column_imports_it(self):
        df = _sheet([""] * 3, ["interphase", "metaphase", "anaphase"])
        rows, report = normalize_annotation_frame(df, class_column="prediction_class")
        assert report["class_column"] == "prediction_class"
        assert list(rows["class_label"]) == ["interphase", "metaphase", "anaphase"]

    def test_a_sheet_with_no_annotation_column_at_all_needs_no_override(self):
        """Ordering alone handles this one: prediction_class is now a candidate."""
        df = _sheet([""] * 2, ["interphase", "metaphase"]).drop(columns="annotation_class")
        rows, report = normalize_annotation_frame(df)
        assert report["class_column"] == "prediction_class"
        assert len(rows) == 2


@pytest.mark.unit
class TestAnnotationSheet:
    def test_annotation_class_still_wins_over_prediction_class(self):
        """The regression that matters most: never import the model over the human.

        This is what CLASS_COLUMNS' ordering exists for, and why the zero-import
        rule had to be a raise rather than "pick whichever column has more data".
        """
        df = _sheet(["interphase", "metaphase"], ["anaphase", "anaphase"])
        rows, report = normalize_annotation_frame(df)
        assert report["class_column"] == "annotation_class"
        assert list(rows["class_label"]) == ["interphase", "metaphase"]

    def test_a_mostly_blank_annotation_sheet_is_not_hijacked(self):
        """One annotated row of three: import that one, do not switch columns."""
        df = _sheet(["", "metaphase", ""], ["anaphase"] * 3)
        rows, report = normalize_annotation_frame(df)
        assert report["class_column"] == "annotation_class"
        assert list(rows["class_label"]) == ["metaphase"]

    def test_a_disagreement_sheet_uses_the_human_column(self):
        df = _sheet(["interphase", "metaphase"], ["metaphase", "anaphase"])
        rows, _report = normalize_annotation_frame(df)
        assert list(rows["class_label"]) == ["interphase", "metaphase"]


@pytest.mark.unit
class TestNoBetterColumnAvailable:
    def test_an_all_blank_file_still_imports_zero_without_raising(self):
        """Nothing anywhere to import is a legitimate empty result, not a mistake."""
        df = _sheet(["", ""], ["", ""])
        rows, report = normalize_annotation_frame(df)
        assert len(rows) == 0
        assert report["n_dropped_blank"] == 2

    def test_an_all_uncertain_predictions_file_does_not_raise(self):
        """'uncertain' is dropped by design; the other column is blank, so no advice."""
        df = _sheet(["", ""], ["uncertain", "uncertain"])
        rows, report = normalize_annotation_frame(df, class_column="prediction_class")
        assert len(rows) == 0
        assert report["n_dropped_uncertain"] == 2

    def test_an_empty_file_does_not_raise(self):
        rows, report = normalize_annotation_frame(_sheet([], []))
        assert len(rows) == 0 and report["n_rows"] == 0


@pytest.mark.unit
class TestExplicitColumnErrors:
    def test_a_column_the_file_lacks_raises(self):
        with pytest.raises(ValueError, match="not in the CSV"):
            normalize_annotation_frame(_sheet(["a"], ["b"]), class_column="nope")


@pytest.mark.unit
class TestReportAndDescription:
    def test_the_report_lists_every_candidate_with_counts(self):
        _rows, report = normalize_annotation_frame(_sheet(["interphase"], ["anaphase"]))
        assert report["candidate_columns"] == {"annotation_class": 1, "prediction_class": 1}

    def test_describe_import_names_the_other_columns_that_had_data(self):
        _rows, report = normalize_annotation_frame(_sheet(["interphase"], ["anaphase"]))
        assert "also available: prediction_class (1)" in describe_import(report)

    def test_describe_import_stays_quiet_when_there_is_nothing_to_add(self):
        df = _sheet(["interphase"], [""])
        _rows, report = normalize_annotation_frame(df)
        assert "also available" not in describe_import(report)


@pytest.mark.unit
class TestLoadAnnotationRows:
    def test_the_class_column_override_reaches_the_file_reader(self, tmp_path):
        path = tmp_path / "contact_sheet_index.csv"
        _sheet([""] * 2, ["interphase", "metaphase"]).to_csv(path, index=False)

        with pytest.raises(ValueError, match="prediction_class"):
            load_annotation_rows(path)

        rows, report = load_annotation_rows(path, class_column="prediction_class")
        assert len(rows) == 2
        assert report["path"] == str(path)


@pytest.mark.unit
class TestSuggestClassColumn:
    def test_it_names_the_populated_column(self, tmp_path):
        path = tmp_path / "sheet.csv"
        _sheet([""] * 3, ["interphase"] * 3).to_csv(path, index=False)
        assert suggest_class_column(path) == ("prediction_class", 3)

    def test_it_prefers_the_column_with_more_values(self, tmp_path):
        path = tmp_path / "sheet.csv"
        _sheet(["metaphase", "", ""], ["anaphase"] * 3).to_csv(path, index=False)
        assert suggest_class_column(path) == ("prediction_class", 3)

    def test_a_file_with_no_labels_anywhere_suggests_nothing(self, tmp_path):
        path = tmp_path / "sheet.csv"
        _sheet(["", ""], ["", ""]).to_csv(path, index=False)
        assert suggest_class_column(path) is None

    def test_an_unreadable_file_suggests_nothing(self, tmp_path):
        assert suggest_class_column(tmp_path / "missing.csv") is None
