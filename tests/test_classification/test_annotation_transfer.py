"""Carrying a training set across a re-segmentation.

Re-segmenting renumbers every object, and get_training_data inner-joins on
object_id — so a stale training set does not error, it silently stops matching.
These pin what transfers automatically and, more importantly, what does not:
a split, a merge or a loss is a judgement a machine cannot make, and guessing
puts a wrong label into the very training set this feature exists to clean.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.classification.annotation_transfer import (
    KIND_LOST,
    KIND_MERGE,
    KIND_ONE_TO_ONE,
    KIND_SPLIT,
    label_intersections,
    match_labels,
    transfer_annotations,
    write_worklist,
)
from bfs2.classification.annotations import AnnotationManager


def _blob(mask, label, z, y, x, size=4):
    mask[z, y : y + size, x : x + size] = label
    return mask


def _old_mask():
    """Two well-separated objects: 1 at (2,2) and 2 at (12,12)."""
    mask = np.zeros((3, 20, 20), dtype=np.int32)
    _blob(mask, 1, 1, 2, 2)
    _blob(mask, 2, 1, 12, 12)
    return mask


@pytest.mark.unit
class TestLabelIntersections:
    def test_it_finds_the_overlapping_pairs(self):
        old = _old_mask()
        new = np.zeros_like(old)
        _blob(new, 7, 1, 2, 2)
        _blob(new, 9, 1, 12, 12)

        result = label_intersections(old, new)
        assert result is not None
        old_labels, new_labels, counts = result
        assert set(zip(old_labels.tolist(), new_labels.tolist(), strict=True)) == {(1, 7), (2, 9)}
        assert counts.tolist() == [16, 16]

    def test_no_overlap_at_all_is_none(self):
        """The CPU fallback short-circuits here too, so None is cheap and correct."""
        assert label_intersections(_old_mask(), np.zeros((3, 20, 20), dtype=np.int32)) is None


@pytest.mark.unit
class TestMatchLabels:
    def test_a_renumbered_object_transfers(self):
        """The common case: same object, new id."""
        old = _old_mask()
        new = np.zeros_like(old)
        _blob(new, 101, 1, 2, 2)
        _blob(new, 102, 1, 12, 12)

        matches = match_labels(old, new, [1, 2])
        assert matches[1].kind == KIND_ONE_TO_ONE and matches[1].new_ids == (101,)
        assert matches[2].kind == KIND_ONE_TO_ONE and matches[2].new_ids == (102,)
        assert matches[1].transferable

    def test_a_slightly_shifted_object_still_matches(self):
        """Re-segmentation moves boundaries a voxel or two; that is not a new object."""
        old = _old_mask()
        new = np.zeros_like(old)
        _blob(new, 101, 1, 2, 3)  # one voxel across
        matches = match_labels(old, new, [1])
        assert matches[1].kind == KIND_ONE_TO_ONE

    def test_a_split_is_not_transferred(self):
        """A merged object separating is why you re-segment — and why the class
        may no longer apply to both halves."""
        old = np.zeros((3, 20, 20), dtype=np.int32)
        old[1, 2:10, 2:6] = 1  # one tall object
        new = np.zeros_like(old)
        new[1, 2:6, 2:6] = 101  # upper half
        new[1, 6:10, 2:6] = 102  # lower half

        match = match_labels(old, new, [1])[1]
        assert match.kind == KIND_SPLIT
        assert set(match.new_ids) == {101, 102}
        assert not match.transferable
        assert match.covered == pytest.approx(1.0)

    def test_a_merge_is_not_transferred(self):
        """The object is now part of something bigger; its label is not that thing's."""
        old = _old_mask()
        new = np.zeros((3, 20, 20), dtype=np.int32)
        new[1, 0:18, 0:18] = 101  # swallows both old objects

        match = match_labels(old, new, [1])[1]
        assert match.kind == KIND_MERGE
        assert not match.transferable

    def test_a_deleted_object_is_lost(self):
        old = _old_mask()
        new = np.zeros_like(old)
        _blob(new, 101, 1, 2, 2)  # only object 1 survives

        matches = match_labels(old, new, [1, 2])
        assert matches[1].kind == KIND_ONE_TO_ONE
        assert matches[2].kind == KIND_LOST and matches[2].new_ids == ()

    def test_an_object_absent_from_the_old_mask_is_lost(self):
        assert match_labels(_old_mask(), _old_mask(), [99])[99].kind == KIND_LOST

    def test_only_the_requested_labels_are_classified(self):
        """A mask holds hundreds of objects; a training set names a handful."""
        assert set(match_labels(_old_mask(), _old_mask(), [1])) == {1}

    def test_all_labels_are_classified_when_none_are_named(self):
        assert set(match_labels(_old_mask(), _old_mask())) == {1, 2}

    def test_mismatched_shapes_raise(self):
        """Comparing different grids would produce confident nonsense."""
        with pytest.raises(ValueError, match="same voxel grid"):
            match_labels(_old_mask(), np.zeros((3, 10, 10), dtype=np.int32), [1])

    def test_a_stricter_iou_refuses_a_marginal_match(self):
        old = np.zeros((3, 20, 20), dtype=np.int32)
        old[1, 2:8, 2:8] = 1
        new = np.zeros_like(old)
        new[1, 2:6, 2:6] = 101  # covers under half

        assert match_labels(old, new, [1], min_iou=0.9)[1].kind != KIND_ONE_TO_ONE
        assert match_labels(old, new, [1], min_iou=0.2)[1].kind == KIND_ONE_TO_ONE


@pytest.mark.unit
class TestTransferAnnotations:
    def _manager(self):
        manager = AnnotationManager()
        manager.add_annotation(object_id=1, timepoint=1, label="interphase", scene_id="P1", track_id=55)
        manager.add_annotation(object_id=2, timepoint=1, label="metaphase", scene_id="P1", track_id=56)
        return manager

    def _pairs(self, new_mask):
        old = _old_mask()
        return lambda scene, timepoint: (old, new_mask)

    def test_clean_matches_are_rewritten_to_the_new_ids(self):
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 2, 2)
        _blob(new, 102, 1, 12, 12)

        transferred, report = transfer_annotations(self._manager(), self._pairs(new))

        assert report.transferred == 2
        assert transferred.get_annotation(object_id=101, timepoint=1, scene_id="P1") == "interphase"
        assert transferred.get_annotation(object_id=102, timepoint=1, scene_id="P1") == "metaphase"

    def test_the_original_manager_is_untouched(self):
        manager = self._manager()
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 2, 2)
        transfer_annotations(manager, self._pairs(new))
        assert manager.get_annotation(object_id=1, timepoint=1, scene_id="P1") == "interphase"

    def test_stale_track_ids_are_dropped(self):
        """Tracking has not been re-run, so the old lineage no longer exists."""
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 2, 2)
        transferred, _report = transfer_annotations(self._manager(), self._pairs(new))
        annotation = transferred.get_annotation_full(object_id=101, timepoint=1, scene_id="P1")
        assert annotation.track_id is None

    def test_ambiguous_cases_go_to_the_report_not_the_training_set(self):
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 2, 2)  # object 1 fine, object 2 gone

        transferred, report = transfer_annotations(self._manager(), self._pairs(new))

        assert report.transferred == 1
        assert len(transferred) == 1
        assert report.needs_review == 1
        assert report.count(KIND_LOST) == 1

    def test_a_missing_mask_pair_transfers_nothing_for_that_stack(self):
        """Silently keeping the old ids would leave a set that matches nothing."""
        transferred, report = transfer_annotations(self._manager(), lambda scene, tp: None)
        assert len(transferred) == 0
        assert report.needs_review == 2

    def test_the_class_survives_the_transfer(self):
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 12, 12)  # matches old object 2, the metaphase one
        transferred, _report = transfer_annotations(self._manager(), self._pairs(new))
        assert transferred.get_annotation(object_id=101, timepoint=1, scene_id="P1") == "metaphase"


@pytest.mark.unit
class TestReport:
    def _report(self):
        manager = AnnotationManager()
        manager.add_annotation(object_id=1, timepoint=1, label="interphase", scene_id="P1")
        old = np.zeros((3, 20, 20), dtype=np.int32)
        old[1, 2:10, 2:6] = 1
        new = np.zeros_like(old)
        new[1, 2:6, 2:6] = 101
        new[1, 6:10, 2:6] = 102
        _transferred, report = transfer_annotations(manager, lambda s, t: (old, new))
        return report

    def test_the_worklist_is_in_contact_sheet_index_shape(self):
        """So the review window opens it directly instead of needing a second one."""
        frame = self._report().to_frame()
        for column in ("scene_id", "object_id", "timepoint", "annotation_class", "prediction_class"):
            assert column in frame.columns

    def test_it_records_what_the_old_object_became(self):
        frame = self._report().to_frame()
        assert frame["kind"].iloc[0] == KIND_SPLIT
        assert frame["old_object_id"].iloc[0] == 1
        assert frame["new_object_ids"].iloc[0] == "101,102"

    def test_the_summary_names_every_category(self):
        summary = self._report().summary()
        for word in ("transferred", "split", "merged", "lost", "need review"):
            assert word in summary

    def test_write_worklist_excludes_the_clean_matches(self, tmp_path):
        """The worklist is what needs a human, not a log of everything."""
        import pandas as pd

        manager = AnnotationManager()
        manager.add_annotation(object_id=1, timepoint=1, label="interphase", scene_id="P1")
        manager.add_annotation(object_id=2, timepoint=1, label="metaphase", scene_id="P1")
        new = np.zeros((3, 20, 20), dtype=np.int32)
        _blob(new, 101, 1, 2, 2)  # 1 transfers cleanly, 2 is lost
        _transferred, report = transfer_annotations(manager, lambda s, t: (_old_mask(), new))

        path = write_worklist(report, tmp_path / "transfer_worklist.csv")
        rows = pd.read_csv(path)
        assert len(rows) == 1
        assert rows["kind"].iloc[0] == KIND_LOST
