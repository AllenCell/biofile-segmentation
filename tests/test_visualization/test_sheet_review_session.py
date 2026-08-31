"""The contact-sheet review session: stepping, correcting, flagging, writing back.

The GUI is a thin shell over this, so nearly all of the feature's behaviour is
pinned here without Qt or napari.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from bfs2.classification.annotations import AnnotationManager
from bfs2.visualization.sheet_review import (
    FLAVOUR_ANNOTATIONS,
    FLAVOUR_DISAGREEMENTS,
    FLAVOUR_PREDICTIONS,
    MASK_QC_BAD_MASK,
    MASK_QC_MISSING_NUCLEUS,
    MASK_QC_NONE,
    MASK_QC_OK,
    MASK_QC_PARTIAL_NUCLEUS,
    MASK_QC_RESEGMENTED,
    ReviewItem,
    ReviewSession,
    append_corrections_to_annotations,
    detect_sheet_flavour,
    index_class_column,
    items_from_index,
    load_review_sidecar,
    review_sidecar_path,
    save_review_sidecar,
    suggest_mask_qc,
)

WHEN = datetime(2026, 8, 17, 15, 4, 5)


def _index_frame(n=6, annotation=None, prediction=None, cols=3, sheet_class="interphase"):
    """A contact-sheet index frame laid out over pages of `cols` columns."""
    rows = []
    for i in range(n):
        page, within = divmod(i, cols * 2)
        row, col = divmod(within, cols)
        rows.append(
            {
                "scene_id": "P1",
                "object_id": i + 1,
                "track_id": i + 100,
                "timepoint": 1,
                "annotation_class": (annotation[i] if annotation else "interphase"),
                "prediction_class": (prediction[i] if prediction else ""),
                "probability": 0.5,
                "n_voxels": 900,
                "n_voxels_overlay": 100,
                "n_voxels_nucleus": 100,
                "relative_nucleus_volume": 1.0,
                "nucleus_side": "overlay",
                "sheet_class": sheet_class,
                "sheet_file": f"{sheet_class}/{sheet_class}_sheet_{page:03d}.png",
                "sheet_page": page,
                "tile_row": row,
                "tile_col": col,
            }
        )
    return pd.DataFrame(rows)


def _session(**kwargs):
    df = _index_frame(**kwargs)
    return ReviewSession(version_dir="/tmp/v", items=items_from_index(df), flavour=detect_sheet_flavour(df))


@pytest.mark.unit
class TestFlavourDetection:
    def test_an_annotation_sheet(self):
        df = _index_frame(annotation=["interphase"] * 6)
        assert detect_sheet_flavour(df) == FLAVOUR_ANNOTATIONS
        assert index_class_column(df) == "annotation_class"

    def test_a_predictions_sheet_seeds_from_the_model_column(self):
        """Otherwise every tile opens blank and there is nothing to correct."""
        df = _index_frame(annotation=[""] * 6, prediction=["metaphase"] * 6)
        assert detect_sheet_flavour(df) == FLAVOUR_PREDICTIONS
        assert index_class_column(df) == "prediction_class"

    def test_a_disagreements_sheet_has_both_and_they_differ(self):
        df = _index_frame(annotation=["interphase"] * 6, prediction=["anaphase"] * 6)
        assert detect_sheet_flavour(df) == FLAVOUR_DISAGREEMENTS

    def test_both_columns_agreeing_is_an_annotation_sheet(self):
        df = _index_frame(annotation=["interphase"] * 6, prediction=["interphase"] * 6)
        assert detect_sheet_flavour(df) == FLAVOUR_ANNOTATIONS

    def test_the_human_column_wins_even_when_both_are_present(self):
        df = _index_frame(annotation=["interphase"] * 6, prediction=["anaphase"] * 6)
        assert index_class_column(df) == "annotation_class"


@pytest.mark.unit
class TestItemsFromIndex:
    def test_a_row_without_an_object_key_is_dropped(self):
        """Nothing could ever be written back for it, so carrying it misleads."""
        df = _index_frame(n=3)
        df.loc[1, "object_id"] = None
        assert len(items_from_index(df)) == 2

    def test_the_original_class_is_kept_apart_from_the_editable_one(self):
        item = items_from_index(_index_frame(n=1))[0]
        assert item.original_class == "interphase" and item.class_label == "interphase"
        assert not item.class_changed

    def test_a_nan_scene_does_not_become_the_string_nan(self):
        df = _index_frame(n=1)
        df.loc[0, "scene_id"] = None
        assert items_from_index(df)[0].scene_id == ""


@pytest.mark.unit
class TestNavigation:
    def test_stepping_follows_reading_order(self):
        session = _session(n=6, cols=3)
        assert [(session.step(1).tile_row, session.current.tile_col) for _ in range(3)] == [
            (0, 1),
            (0, 2),
            (1, 0),
        ]

    def test_stepping_clamps_rather_than_wraps(self):
        """An arrow key at the end should stop, not silently jump to the start."""
        session = _session(n=4)
        session.select(3)
        assert session.step(1).object_id == 4
        session.select(0)
        assert session.step(-1).object_id == 1

    def test_step_row_moves_by_whole_rows(self):
        session = _session(n=6, cols=3)
        assert session.step_row(1, cols=3).tile_row == 1

    def test_step_row_crosses_a_page_boundary(self):
        """The eye does, so the keyboard should too."""
        session = _session(n=12, cols=3)
        session.select(3)  # last row of page 0
        assert session.step_row(1, cols=3).sheet_page == 1

    def test_step_page_lands_on_the_first_tile_of_the_next_sheet(self):
        session = _session(n=12, cols=3)
        item = session.step_page(1)
        assert item.sheet_page == 1 and (item.tile_row, item.tile_col) == (0, 0)

    def test_step_page_clamps_at_the_last_sheet(self):
        session = _session(n=12, cols=3)
        session.step_page(1)
        assert session.step_page(1).sheet_page == 1

    def test_select_tile_finds_the_clicked_cell(self):
        session = _session(n=6, cols=3)
        item = session.select_tile("interphase/interphase_sheet_000.png", 1, 2)
        assert item is not None and item.object_id == 6

    def test_clicking_an_empty_cell_keeps_the_selection(self):
        """A partly-filled last page has real cells with no tile in them."""
        session = _session(n=4, cols=3)
        session.select(1)
        assert session.select_tile("interphase/interphase_sheet_000.png", 1, 2) is None
        assert session.current.object_id == 2

    def test_an_empty_session_navigates_without_raising(self):
        session = ReviewSession(version_dir="/tmp/v", items=[])
        assert session.current is None
        assert session.step(1) is None
        assert session.step_page(1) is None


@pytest.mark.unit
class TestEdits:
    def test_setting_a_class_marks_it_changed_and_reviewed(self):
        session = _session(n=2)
        item = session.set_class("metaphase")
        assert item.class_label == "metaphase"
        assert item.original_class == "interphase"
        assert item.class_changed and item.reviewed

    def test_setting_the_same_class_still_counts_as_reviewed(self):
        """Confirming a label is a decision; it just is not a change."""
        session = _session(n=2)
        item = session.set_class("interphase")
        assert item.reviewed and not item.class_changed
        assert session.n_changed == 0

    def test_an_unknown_qc_value_is_refused(self):
        session = _session(n=2)
        with pytest.raises(ValueError, match="Unknown mask QC"):
            session.set_mask_qc("looks_a_bit_off")

    def test_clearing_qc_leaves_the_class_alone(self):
        session = _session(n=2)
        session.set_class("metaphase")
        session.set_mask_qc(MASK_QC_BAD_MASK)
        session.clear_mask_qc()
        assert session.current.mask_qc == MASK_QC_NONE
        assert session.current.class_label == "metaphase"

    def test_revert_undoes_everything_on_one_tile(self):
        session = _session(n=2)
        session.set_class("metaphase")
        session.set_mask_qc(MASK_QC_BAD_MASK)
        session.set_notes("hmm")
        item = session.revert()
        assert item.class_label == "interphase"
        assert item.mask_qc == MASK_QC_NONE
        assert not item.reviewed and item.notes == ""
        assert not item.is_dirty

    def test_edits_can_target_an_index_other_than_the_current_one(self):
        session = _session(n=3)
        session.set_class("metaphase", index=2)
        assert session.items[2].class_label == "metaphase"
        assert session.index == 0

    def test_counts_track_the_edits(self):
        session = _session(n=4)
        session.set_class("metaphase", index=0)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=1)
        session.set_mask_qc(MASK_QC_OK, index=2)
        assert session.n_changed == 1
        assert session.n_flagged == 1  # "ok" is a verdict, not a problem
        assert session.n_reviewed == 3


@pytest.mark.unit
class TestSuggestMaskQc:
    def _item(self, **kwargs):
        base = {"scene_id": "P", "object_id": 1, "timepoint": 1}
        return ReviewItem(**{**base, **kwargs})

    def test_a_missing_nucleus_is_suggested(self):
        item = self._item(nucleus_side="overlay", n_voxels=900, n_voxels_nucleus=None)
        assert suggest_mask_qc(item) == MASK_QC_MISSING_NUCLEUS

    def test_a_small_nucleus_is_suggested_as_partial(self):
        item = self._item(n_voxels_nucleus=30, relative_nucleus_volume=0.2)
        assert suggest_mask_qc(item) == MASK_QC_PARTIAL_NUCLEUS

    def test_nothing_is_suggested_without_a_recorded_side(self):
        """A blank nucleus count means 'no cell' when the primary holds the nuclei."""
        item = self._item(nucleus_side="", n_voxels=900, n_voxels_nucleus=None)
        assert suggest_mask_qc(item) == MASK_QC_NONE

    def test_a_primary_side_stack_does_not_suggest_a_missing_nucleus(self):
        item = self._item(nucleus_side="primary", n_voxels=900, n_voxels_nucleus=None)
        assert suggest_mask_qc(item) == MASK_QC_NONE

    def test_a_normal_nucleus_suggests_nothing(self):
        item = self._item(nucleus_side="overlay", n_voxels=900, n_voxels_nucleus=100, relative_nucleus_volume=1.0)
        assert suggest_mask_qc(item) == MASK_QC_NONE


@pytest.mark.unit
class TestCorrectionsFrame:
    def test_only_reviewed_tiles_are_written(self):
        """Re-writing every row would restate the model's guesses as human labels."""
        session = _session(n=4)
        session.set_class("metaphase", index=1)
        frame = session.to_corrections_frame()
        assert list(frame["object_id"]) == [2]

    def test_it_writes_class_label(self):
        """First in CLASS_COLUMNS, so this file is never column-ambiguous."""
        session = _session(n=2)
        session.set_class("metaphase")
        assert "class_label" in session.to_corrections_frame().columns

    def test_qc_flagged_objects_are_marked_excluded_by_default(self):
        """Both rows are written; the flag is what separates them.

        Dropping the flagged one made the file a record of the corrections
        that changed a label and nothing else -- a reviewer who flagged 39 of
        42 saw a 3-row file with no trace of the other 39.
        """
        session = _session(n=3)
        session.set_class("metaphase", index=0)
        session.set_class("anaphase", index=1)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=1)
        frame = session.to_corrections_frame()
        assert list(frame["object_id"]) == [1, 2]
        assert list(frame["exclude_from_training"]) == [False, True]

    def test_qc_flagged_objects_can_be_included(self):
        session = _session(n=2)
        session.set_class("metaphase", index=0)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)
        assert list(session.to_corrections_frame(include_qc_flagged=True)["object_id"]) == [1]

    def test_a_resegmented_object_is_held_out_too(self):
        """Its features were measured from the mask that was just rejected.

        Written to the file and MARKED rather than dropped: the row is the
        record of the rejection, and its metrics are what a QC threshold gets
        chosen from. `exclude_from_training` is what keeps it from being
        applied as a label.
        """
        session = _session(n=2)
        session.set_class("metaphase", index=0)
        session.set_mask_qc(MASK_QC_RESEGMENTED, index=0)
        frame = session.to_corrections_frame()
        assert len(frame) == 1
        assert bool(frame["exclude_from_training"].iloc[0]) is True

    def test_an_ok_flag_does_not_exclude(self):
        session = _session(n=2)
        session.set_class("metaphase", index=0)
        session.set_mask_qc(MASK_QC_OK, index=0)
        assert len(session.to_corrections_frame()) == 1

    def test_an_empty_frame_still_has_its_columns(self):
        assert "class_label" in _session(n=2).to_corrections_frame().columns


@pytest.mark.unit
class TestSidecar:
    def test_the_path_is_stable_across_restamps(self, tmp_path):
        """The bug this guards: a save renames the annotations file.

        A sidecar named after the current file would be orphaned by the very save
        that recorded the corrections, so every flag would vanish on next open.
        """
        first = review_sidecar_path(tmp_path / "annotations_20260817_120000.json")
        second = review_sidecar_path(tmp_path / "annotations_20260817_161500.json")
        third = review_sidecar_path(tmp_path / "annotations.json")
        assert first == second == third == tmp_path / "annotations_review.csv"

    def test_it_round_trips_flags_and_notes(self, tmp_path):
        annotations = tmp_path / "annotations.json"
        session = _session(n=4)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=1)
        session.set_notes("two nuclei in one mask", index=1)
        save_review_sidecar(session, annotations, when=WHEN)

        reopened = _session(n=4)
        assert load_review_sidecar(reopened, annotations) == 1
        assert reopened.items[1].mask_qc == MASK_QC_BAD_MASK
        assert reopened.items[1].notes == "two nuclei in one mask"
        assert reopened.items[1].reviewed

    def test_only_touched_tiles_are_recorded(self, tmp_path):
        session = _session(n=5)
        session.set_mask_qc(MASK_QC_OK, index=0)
        assert len(session.to_sidecar_frame()) == 1

    def test_it_matches_on_the_annotation_key_not_row_order(self, tmp_path):
        """So a disagreements sheet and the full sheet share review state."""
        annotations = tmp_path / "annotations.json"
        session = _session(n=6)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=4)
        save_review_sidecar(session, annotations, when=WHEN)

        subset_df = _index_frame(n=6).iloc[[4, 5]].reset_index(drop=True)
        subset = ReviewSession(version_dir="/tmp/v", items=items_from_index(subset_df))
        assert load_review_sidecar(subset, annotations) == 1
        assert subset.items[0].mask_qc == MASK_QC_BAD_MASK

    def test_a_missing_sidecar_restores_nothing(self, tmp_path):
        assert load_review_sidecar(_session(n=2), tmp_path / "annotations.json") == 0

    def test_an_unknown_qc_value_in_the_file_is_ignored(self, tmp_path):
        annotations = tmp_path / "annotations.json"
        pd.DataFrame(
            [
                {
                    "dataset_id": "",
                    "scene_id": "P1",
                    "object_id": 1,
                    "timepoint": 1,
                    "mask_qc": "bogus",
                    "reviewed": True,
                    "notes": "",
                }
            ]
        ).to_csv(review_sidecar_path(annotations), index=False)
        session = _session(n=2)
        load_review_sidecar(session, annotations)
        assert session.items[0].mask_qc == MASK_QC_NONE


@pytest.mark.unit
class TestAppendCorrections:
    def _annotations(self, tmp_path):
        path = tmp_path / "annotations.json"
        manager = AnnotationManager()
        for i in range(1, 5):
            manager.add_annotation(object_id=i, timepoint=1, label="interphase", scene_id="P1")
        manager.save(path)
        return path

    def test_it_writes_a_new_stamped_file_and_leaves_the_original(self, tmp_path):
        annotations = self._annotations(tmp_path)
        before = annotations.read_bytes()
        session = _session(n=4)
        session.set_class("metaphase", index=0)

        result = append_corrections_to_annotations(session, annotations, when=WHEN)

        assert result["json_path"].name == "annotations_20260817_150405.json"
        assert annotations.read_bytes() == before
        assert result["applied"] == 1

    def test_the_correction_is_in_the_new_file(self, tmp_path):
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_class("metaphase", index=0)

        result = append_corrections_to_annotations(session, annotations, when=WHEN)

        reloaded = AnnotationManager.load(result["json_path"])
        assert reloaded.get_annotation(object_id=1, timepoint=1, scene_id="P1") == "metaphase"
        # Untouched objects survive rather than being dropped.
        assert len(reloaded) == 4

    def test_flagged_objects_are_held_out_and_counted(self, tmp_path):
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_class("metaphase", index=0)
        session.set_class("anaphase", index=1)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=1)

        result = append_corrections_to_annotations(session, annotations, when=WHEN)

        assert result["applied"] == 1
        assert result["n_excluded_qc"] == 1
        reloaded = AnnotationManager.load(result["json_path"])
        # Removed, not left at its old label. Holding the correction back only
        # means "do not update this one" -- the object would keep training the
        # classifier off the very mask that was flagged as bad.
        assert result["n_removed_qc"] == 1
        assert reloaded.get_annotation(object_id=2, timepoint=1, scene_id="P1") is None

    def test_an_unknown_label_is_rejected_not_registered(self, tmp_path):
        """A spreadsheet typo must not widen the template and misalign class ids."""
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_class("metaphse", index=0)

        result = append_corrections_to_annotations(session, annotations, when=WHEN)

        assert result["applied"] == 0
        assert result["rejected_labels"] == ["metaphse"]
        assert result["new_classes"] == []

    def test_unknown_labels_can_be_registered_on_request(self, tmp_path):
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_class("mystery", index=0)

        result = append_corrections_to_annotations(session, annotations, add_missing_classes=True, when=WHEN)

        assert result["applied"] == 1
        assert result["new_classes"] == ["mystery"]

    def test_the_sidecar_is_written_alongside(self, tmp_path):
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)

        result = append_corrections_to_annotations(session, annotations, when=WHEN)

        assert result["sidecar_path"] == tmp_path / "annotations_review.csv"
        assert result["sidecar_path"].exists()

    def test_appending_twice_does_not_duplicate(self, tmp_path):
        annotations = self._annotations(tmp_path)
        session = _session(n=4)
        session.set_class("metaphase", index=0)

        first = append_corrections_to_annotations(session, annotations, when=WHEN)
        second = append_corrections_to_annotations(session, first["json_path"], when=datetime(2026, 8, 17, 17, 0, 0))

        assert len(AnnotationManager.load(second["json_path"])) == 4


@pytest.mark.unit
class TestSidecarReviewedCoercion:
    """A blank 'reviewed' cell must not restore as reviewed.

    Found by CodeRabbit: pandas reads an empty cell as NaN, which is truthy as a
    bool and stringifies to "nan", so the old check marked untouched objects as
    decided — and a decided object is one the reviewer never looks at again.
    """

    def _restore(self, tmp_path, value):
        annotations = tmp_path / "annotations.json"
        pd.DataFrame(
            [
                {
                    "dataset_id": "",
                    "scene_id": "P1",
                    "object_id": 1,
                    "timepoint": 1,
                    "mask_qc": "",
                    "reviewed": value,
                    "notes": "",
                }
            ]
        ).to_csv(review_sidecar_path(annotations), index=False)
        session = _session(n=2)
        load_review_sidecar(session, annotations)
        return session.items[0].reviewed

    @pytest.mark.parametrize("value", ["", None, float("nan"), "false", "False", 0, "0", 0.0, "no"])
    def test_falsy_values_restore_as_not_reviewed(self, tmp_path, value):
        assert self._restore(tmp_path, value) is False

    @pytest.mark.parametrize("value", [True, "True", "true", 1, "1"])
    def test_truthy_values_restore_as_reviewed(self, tmp_path, value):
        assert self._restore(tmp_path, value) is True

    def test_a_real_round_trip_preserves_both_states(self, tmp_path):
        """The case that matters: some tiles reviewed, some not."""
        annotations = tmp_path / "annotations.json"
        session = _session(n=3)
        session.mark_reviewed(index=0)
        session.set_notes("look again", index=1)  # dirty but NOT reviewed
        save_review_sidecar(session, annotations, when=WHEN)

        reopened = _session(n=3)
        load_review_sidecar(reopened, annotations)
        assert [i.reviewed for i in reopened.items[:3]] == [True, False, False]


@pytest.mark.unit
class TestLowCnrQcFlag:
    """A cell the intensity cannot distinguish from its surroundings has shape
    features measured off noise, whatever class it is labelled."""

    def _item(self, **kwargs):
        from bfs2.visualization.sheet_review import ReviewItem

        base = {"scene_id": "P1", "object_id": 1, "timepoint": 1}
        return ReviewItem(**{**base, **kwargs})

    def test_low_cnr_is_suggested(self):
        from bfs2.visualization.sheet_review import MASK_QC_LOW_CNR, suggest_mask_qc

        assert suggest_mask_qc(self._item(nucleus_cnr=1.2, cell_cnr=9.0), min_cnr=3.0) == MASK_QC_LOW_CNR

    def test_the_worse_compartment_decides(self):
        """Either compartment being indistinguishable makes it unsafe."""
        from bfs2.visualization.sheet_review import MASK_QC_LOW_CNR, suggest_mask_qc

        assert suggest_mask_qc(self._item(nucleus_cnr=9.0, cell_cnr=0.5), min_cnr=3.0) == MASK_QC_LOW_CNR

    def test_good_contrast_is_not_flagged(self):
        from bfs2.visualization.sheet_review import MASK_QC_NONE, suggest_mask_qc

        assert suggest_mask_qc(self._item(nucleus_cnr=12.0, cell_cnr=9.0), min_cnr=3.0) == MASK_QC_NONE

    def test_an_unmeasured_cnr_is_not_a_low_one(self):
        """None means "not measurable", which must not read as zero contrast."""
        from bfs2.visualization.sheet_review import MASK_QC_NONE, suggest_mask_qc

        assert suggest_mask_qc(self._item(), min_cnr=3.0) == MASK_QC_NONE

    def test_the_threshold_is_configurable(self):
        from bfs2.visualization.sheet_review import MASK_QC_NONE, suggest_mask_qc

        item = self._item(nucleus_cnr=2.5)
        assert suggest_mask_qc(item, min_cnr=3.0) != MASK_QC_NONE
        assert suggest_mask_qc(item, min_cnr=2.0) == MASK_QC_NONE

    def test_it_is_held_out_of_training(self):
        from bfs2.visualization.sheet_review import MASK_QC_LOW_CNR, QC_EXCLUDED_FROM_TRAINING

        assert MASK_QC_LOW_CNR in QC_EXCLUDED_FROM_TRAINING

    def test_the_default_threshold_matches_the_exporter(self):
        """One number, so the sheet and the suggestion cannot disagree."""
        from bfs2.visualization import contact_sheet as cs
        from bfs2.visualization.sheet_review import DEFAULT_MIN_CNR

        assert DEFAULT_MIN_CNR is cs.DEFAULT_MIN_CNR


@pytest.mark.unit
class TestCorrectionsCarryTheQcMetrics:
    """The labels beside these numbers are what a defensible threshold is
    chosen from; recovering them later means re-joining the index by hand."""

    def _session(self, tmp_path):
        import pandas as pd

        from bfs2.visualization.sheet_review import ReviewSession

        frame = pd.DataFrame(
            [
                {
                    "scene_id": "P1",
                    "object_id": 3,
                    "timepoint": 1,
                    "annotation_class": "metaphase",
                    "sheet_file": "s.png",
                    "tile_row": 0,
                    "tile_col": 0,
                    "relative_nucleus_volume": 1.1,
                    "nucleus_cell_volume_ratio": 0.42,
                    "nucleus_cnr": 12.5,
                    "cell_cnr": 7.25,
                }
            ]
        )
        path = tmp_path / "contact_sheet_index.csv"
        frame.to_csv(path, index=False)
        return ReviewSession.from_index_csv(path)

    def test_all_four_metrics_are_written(self, tmp_path):
        session = self._session(tmp_path)
        session.set_class("anaphase", index=0)
        row = session.to_corrections_frame().iloc[0]
        assert row["relative_nucleus_volume"] == 1.1
        assert row["nucleus_cell_volume_ratio"] == 0.42
        assert row["nucleus_cnr"] == 12.5
        assert row["cell_cnr"] == 7.25

    def test_the_class_column_still_comes_first_among_labels(self, tmp_path):
        """The extra columns must not disturb the append contract."""
        session = self._session(tmp_path)
        session.set_class("anaphase", index=0)
        assert "class_label" in session.to_corrections_frame().columns


@pytest.mark.unit
class TestFlaggedExamplesLeaveTheTrainingSet:
    """Flagging a bad mask has to REMOVE the example, not merely skip it.

    Omitting a flagged object from the corrections only means "do not update
    this one" -- it keeps its old label in the appended set and goes on
    training the classifier, which is the opposite of what flagging it is for.
    """

    def _setup(self, tmp_path):
        import pandas as pd

        from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate
        from bfs2.visualization.sheet_review import ReviewSession

        frame = pd.DataFrame(
            [
                {
                    "scene_id": "P1",
                    "object_id": 3,
                    "timepoint": 1,
                    "annotation_class": "metaphase",
                    "sheet_file": "s.png",
                    "tile_row": 0,
                    "tile_col": 0,
                },
                {
                    "scene_id": "P1",
                    "object_id": 4,
                    "timepoint": 1,
                    "annotation_class": "interphase",
                    "sheet_file": "s.png",
                    "tile_row": 0,
                    "tile_col": 1,
                },
            ]
        )
        index = tmp_path / "contact_sheet_index.csv"
        frame.to_csv(index, index=False)

        manager = AnnotationManager(template=AnnotationTemplate())
        manager.add_annotation(object_id=3, timepoint=1, label="metaphase", scene_id="P1")
        manager.add_annotation(object_id=4, timepoint=1, label="interphase", scene_id="P1")
        annotations = tmp_path / "annotations.json"
        manager.save(annotations)
        return ReviewSession.from_index_csv(index), annotations

    def _labels(self, path):
        from bfs2.classification.annotations import AnnotationManager

        reloaded = AnnotationManager.load(path)
        return {(a["scene_id"], a["object_id"]): a["label"] for a in reloaded.get_all_annotations()}

    def test_a_flagged_example_is_gone_from_the_appended_set(self, tmp_path):
        from bfs2.visualization.sheet_review import MASK_QC_BAD_MASK, append_corrections_to_annotations

        session, annotations = self._setup(tmp_path)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)  # object 3
        result = append_corrections_to_annotations(session, annotations)

        assert result["n_removed_qc"] == 1
        assert ("P1", 3) not in self._labels(result["json_path"]), "the flagged example is still training"
        assert ("P1", 4) in self._labels(result["json_path"]), "the unflagged one must survive"

    def test_the_original_file_is_untouched(self, tmp_path):
        from bfs2.visualization.sheet_review import MASK_QC_BAD_MASK, append_corrections_to_annotations

        session, annotations = self._setup(tmp_path)
        before = annotations.read_bytes()
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)
        append_corrections_to_annotations(session, annotations)
        assert annotations.read_bytes() == before

    def test_including_them_keeps_them(self, tmp_path):
        """The checkbox has to mean something in both positions."""
        from bfs2.visualization.sheet_review import MASK_QC_BAD_MASK, append_corrections_to_annotations

        session, annotations = self._setup(tmp_path)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)
        result = append_corrections_to_annotations(session, annotations, include_qc_flagged=True)
        assert result["n_removed_qc"] == 0
        assert ("P1", 3) in self._labels(result["json_path"])

    def test_a_relabel_and_a_flag_on_the_same_object_removes_it(self, tmp_path):
        """The flag wins: a corrected label on a mask you do not trust is still
        measured off that mask."""
        from bfs2.visualization.sheet_review import MASK_QC_BAD_MASK, append_corrections_to_annotations

        session, annotations = self._setup(tmp_path)
        session.set_class("anaphase", index=0)
        session.set_mask_qc(MASK_QC_BAD_MASK, index=0)
        result = append_corrections_to_annotations(session, annotations)
        assert ("P1", 3) not in self._labels(result["json_path"])

    def test_low_cnr_leaves_the_set_too(self, tmp_path):
        from bfs2.visualization.sheet_review import MASK_QC_LOW_CNR, append_corrections_to_annotations

        session, annotations = self._setup(tmp_path)
        session.set_mask_qc(MASK_QC_LOW_CNR, index=0)
        assert append_corrections_to_annotations(session, annotations)["n_removed_qc"] == 1
