"""
Tests for the annotation lookups that back the color-by-annotation-class
toggle and the Track ID column back-fill.

- get_annotations_for_scene_timepoint: scene+timepoint filtering used to color
  every annotated mask by its class. Must not collide across scenes (object 5
  in Pos0 is a different cell than object 5 in Pos1).
- backfill_track_ids: auto-populate missing track_id values from the
  object_id_to_track_id LUT so the Track ID column fills in for existing/loaded
  annotations (e.g. bulk-assigned or reopened files) when the record exists.
"""

from __future__ import annotations

import pytest

from bfs2.classification.annotations import (
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
)


def _template() -> AnnotationTemplate:
    return AnnotationTemplate(
        classes=[
            AnnotationClass(name="interphase", shortcut="q", color="#808080"),
            AnnotationClass(name="metaphase", shortcut="h", color="#FF4500"),
        ]
    )


@pytest.mark.unit
class TestGetAnnotationsForSceneTimepoint:
    def test_filters_by_scene(self):
        """Same (object_id, timepoint) in two scenes returns each scene's own label."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")
        mgr.add_annotation(object_id=5, timepoint=1, label="metaphase", scene_id="Pos1")

        assert mgr.get_annotations_for_scene_timepoint("Pos0", 1) == {5: "interphase"}
        assert mgr.get_annotations_for_scene_timepoint("Pos1", 1) == {5: "metaphase"}

    def test_filters_by_timepoint(self):
        """Only annotations at the requested timepoint are returned."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")
        mgr.add_annotation(object_id=5, timepoint=2, label="metaphase", scene_id="Pos0")

        assert mgr.get_annotations_for_scene_timepoint("Pos0", 1) == {5: "interphase"}
        assert mgr.get_annotations_for_scene_timepoint("Pos0", 2) == {5: "metaphase"}

    def test_empty_scene_falls_back_to_all_scenes(self):
        """Empty/None scene_id returns every scene's annotations at the timepoint."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")
        mgr.add_annotation(object_id=6, timepoint=1, label="metaphase", scene_id="Pos1")

        for scene in ("", None):
            result = mgr.get_annotations_for_scene_timepoint(scene, 1)
            assert result == {5: "interphase", 6: "metaphase"}

    def test_unknown_scene_returns_empty(self):
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")

        assert mgr.get_annotations_for_scene_timepoint("PosX", 1) == {}

    def test_str_coercion_matches_numeric_scene_ids(self):
        """A scene_id stored as an int matches a string query (and vice versa)."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id=0)

        assert mgr.get_annotations_for_scene_timepoint("0", 1) == {5: "interphase"}


@pytest.mark.unit
class TestBackfillTrackIds:
    def test_fills_missing_track_ids(self):
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")
        # LUT keyed (scene_id, timepoint, object_id) -> track_id
        lut = {("Pos0", 1, 5): 42}

        filled = mgr.backfill_track_ids(lut)

        assert filled == 1
        assert mgr.get_annotation_full(object_id=5, timepoint=1, scene_id="Pos0").track_id == 42

    def test_leaves_existing_track_ids_untouched(self):
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0", track_id=7)
        lut = {("Pos0", 1, 5): 42}

        filled = mgr.backfill_track_ids(lut)

        assert filled == 0
        assert mgr.get_annotation_full(object_id=5, timepoint=1, scene_id="Pos0").track_id == 7

    def test_respects_scene_timepoint_object_keying(self):
        """The LUT must match on (scene, timepoint, object); wrong scene is ignored."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos1")
        lut = {("Pos0", 1, 5): 42}  # same object/timepoint, different scene

        filled = mgr.backfill_track_ids(lut)

        assert filled == 0
        assert mgr.get_annotation_full(object_id=5, timepoint=1, scene_id="Pos1").track_id is None

    def test_no_op_when_lut_empty(self):
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="Pos0")

        assert mgr.backfill_track_ids({}) == 0
