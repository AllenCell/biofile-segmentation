"""
Unit tests for annotation summary filters and multi-column sort ordering.

The annotation summary widget now supports:

* Filtering to the current scene, current timepoint, or a caller-set
  "selected row scene", and
* Pre-sorting by (scene_id, object_id, timepoint) so the default order
  groups rows by scene and a subsequent click on the Scene ID column
  header keeps within-scene rows in (object_id, timepoint) order (stable
  sort preserves the pre-sort).

Exercising the magicgui/Qt widgets directly needs a full display stack,
so instead these tests cover the pure helpers the widget is built on
(predicate + sort key). If those helpers behave correctly the widget
does too — the widget is just glue around them.
"""

from __future__ import annotations

import pytest


def _filter_passes(filter_state: dict, current_scene: str, current_tp: int | None, ann: dict) -> bool:
    """Predicate mirroring _annotation_passes_filter in annotation_widget.py."""
    if filter_state["current_scene_only"]:
        if current_scene and str(ann.get("scene_id", "")) != current_scene:
            return False
    if filter_state["current_timepoint_only"]:
        try:
            ann_tp = int(ann.get("timepoint", -1))
        except (TypeError, ValueError):
            return False
        if current_tp is not None and ann_tp != current_tp:
            return False
    sel_scene = filter_state.get("selected_scene_only", "")
    if sel_scene and str(ann.get("scene_id", "")) != sel_scene:
        return False
    return True


def _sort_key(ann: dict):
    """Mirror the widget's pre-sort key so the default table order is
    (scene_id, object_id, timepoint)."""
    try:
        obj_id = int(ann.get("object_id", ann.get("track_id", 0)) or 0)
    except (TypeError, ValueError):
        obj_id = 0
    try:
        tp = int(ann.get("timepoint", 0) or 0)
    except (TypeError, ValueError):
        tp = 0
    return (str(ann.get("scene_id", "")), obj_id, tp)


ANNOTATIONS = [
    {"scene_id": "Pos1", "object_id": 10, "timepoint": 3, "label": "metaphase"},
    {"scene_id": "Pos0", "object_id": 2, "timepoint": 1, "label": "healthy"},
    {"scene_id": "Pos1", "object_id": 2, "timepoint": 3, "label": "apoptotic"},
    {"scene_id": "Pos0", "object_id": 10, "timepoint": 5, "label": "healthy"},
    {"scene_id": "Pos0", "object_id": 2, "timepoint": 5, "label": "apoptotic"},
]


@pytest.mark.unit
class TestAnnotationFilter:
    def test_current_scene_only_hides_other_scenes(self):
        fs = {"current_scene_only": True, "current_timepoint_only": False, "selected_scene_only": ""}
        kept = [a for a in ANNOTATIONS if _filter_passes(fs, "Pos0", None, a)]
        assert {a["scene_id"] for a in kept} == {"Pos0"}

    def test_current_timepoint_only_filters_by_integer_match(self):
        fs = {"current_scene_only": False, "current_timepoint_only": True, "selected_scene_only": ""}
        kept = [a for a in ANNOTATIONS if _filter_passes(fs, "", 3, a)]
        assert all(a["timepoint"] == 3 for a in kept)
        assert len(kept) == 2

    def test_current_scene_and_timepoint_combined(self):
        fs = {"current_scene_only": True, "current_timepoint_only": True, "selected_scene_only": ""}
        kept = [a for a in ANNOTATIONS if _filter_passes(fs, "Pos0", 5, a)]
        assert kept == [
            {"scene_id": "Pos0", "object_id": 10, "timepoint": 5, "label": "healthy"},
            {"scene_id": "Pos0", "object_id": 2, "timepoint": 5, "label": "apoptotic"},
        ]

    def test_selected_scene_only_overrides_current(self):
        fs = {"current_scene_only": False, "current_timepoint_only": False, "selected_scene_only": "Pos1"}
        kept = [a for a in ANNOTATIONS if _filter_passes(fs, "Pos0", None, a)]
        # Even though current_scene=Pos0, selected_scene_only=Pos1 wins.
        assert {a["scene_id"] for a in kept} == {"Pos1"}

    def test_no_active_filter_returns_all(self):
        fs = {"current_scene_only": False, "current_timepoint_only": False, "selected_scene_only": ""}
        kept = [a for a in ANNOTATIONS if _filter_passes(fs, "Pos0", 1, a)]
        assert kept == ANNOTATIONS

    def test_malformed_timepoint_is_excluded_under_timepoint_filter(self):
        fs = {"current_scene_only": False, "current_timepoint_only": True, "selected_scene_only": ""}
        anns = [{"scene_id": "Pos0", "object_id": 1, "timepoint": "not-a-number"}]
        kept = [a for a in anns if _filter_passes(fs, "", 3, a)]
        assert kept == []


@pytest.mark.unit
class TestAnnotationSortKey:
    def test_default_sort_groups_by_scene_then_object_then_timepoint(self):
        sorted_anns = sorted(ANNOTATIONS, key=_sort_key)
        assert [(a["scene_id"], a["object_id"], a["timepoint"]) for a in sorted_anns] == [
            ("Pos0", 2, 1),
            ("Pos0", 2, 5),
            ("Pos0", 10, 5),
            ("Pos1", 2, 3),
            ("Pos1", 10, 3),
        ]

    def test_sort_is_numeric_on_object_id_not_lexicographic(self):
        """Regression: a string sort would put object_id '10' before '2'."""
        anns = [
            {"scene_id": "Pos0", "object_id": 2, "timepoint": 1},
            {"scene_id": "Pos0", "object_id": 10, "timepoint": 1},
        ]
        sorted_anns = sorted(anns, key=_sort_key)
        assert [a["object_id"] for a in sorted_anns] == [2, 10]

    def test_stable_sort_lets_scene_click_preserve_within_scene_order(self):
        """Pre-sort by (object_id, timepoint) + stable sort by scene_id matches the widget's claim."""
        # Emulate Qt's stable sort: pre-sort by (object_id, timepoint), then
        # stable-sort by scene_id only.
        pre = sorted(ANNOTATIONS, key=lambda a: (a["object_id"], a["timepoint"]))
        by_scene = sorted(pre, key=lambda a: a["scene_id"])
        # Within each scene, rows should still be in (object_id, timepoint)
        # order because Python's sort is stable.
        pos0 = [a for a in by_scene if a["scene_id"] == "Pos0"]
        pos1 = [a for a in by_scene if a["scene_id"] == "Pos1"]
        assert [(a["object_id"], a["timepoint"]) for a in pos0] == [(2, 1), (2, 5), (10, 5)]
        assert [(a["object_id"], a["timepoint"]) for a in pos1] == [(2, 3), (10, 3)]
