"""
Regression tests for strict (scene_id, timepoint, object_id) matching.

Previously this module defined its own ``_strict_row_match`` predicate,
which CodeRabbit correctly flagged: a cloned predicate can stay green
while the real handler in annotation_widget.py drifts. We now import the
production matcher ``annotation_matches_mask_click`` directly so these
tests exercise the exact function the canvas-click sync handler calls.

An annotation only matches the clicked mask when **all three** of
scene_id, timepoint, and object_id are exactly equal. "" == "" counts
(legacy / single-scene data) but "" vs a loaded scene never does — that
was the cross-scene leak this module is locked to prevent.
"""

from __future__ import annotations

import pytest

from bfs2.visualization.annotation_widget import annotation_matches_mask_click


@pytest.mark.unit
class TestStrictSceneMatch:
    def test_same_object_timepoint_different_scene_does_not_match(self):
        """The exact bug reported: scene B's class label shown on scene A's mask click."""
        ann_pos1 = {"scene_id": "Pos1", "object_id": 5, "timepoint": 3, "label": "metaphase"}
        assert annotation_matches_mask_click(ann_pos1, selected_id=5, storage_t=3, current_scene="Pos0") is False

    def test_exact_three_way_match_wins(self):
        ann = {"scene_id": "Pos0", "object_id": 5, "timepoint": 3, "label": "healthy"}
        assert annotation_matches_mask_click(ann, selected_id=5, storage_t=3, current_scene="Pos0") is True

    def test_timepoint_mismatch_blocks_match(self):
        ann = {"scene_id": "Pos0", "object_id": 5, "timepoint": 3, "label": "healthy"}
        assert annotation_matches_mask_click(ann, selected_id=5, storage_t=7, current_scene="Pos0") is False

    def test_object_id_mismatch_blocks_match(self):
        ann = {"scene_id": "Pos0", "object_id": 5, "timepoint": 3, "label": "healthy"}
        assert annotation_matches_mask_click(ann, selected_id=7, storage_t=3, current_scene="Pos0") is False

    def test_legacy_empty_scene_annotation_does_not_leak_into_loaded_scene(self):
        ann_no_scene = {"scene_id": "", "object_id": 5, "timepoint": 3, "label": "metaphase"}
        assert annotation_matches_mask_click(ann_no_scene, selected_id=5, storage_t=3, current_scene="Pos0") is False

    def test_empty_scene_matches_empty_scene(self):
        ann_no_scene = {"scene_id": "", "object_id": 5, "timepoint": 3, "label": "metaphase"}
        assert annotation_matches_mask_click(ann_no_scene, selected_id=5, storage_t=3, current_scene="") is True

    def test_malformed_values_do_not_match(self):
        ann = {"scene_id": "Pos0", "object_id": "not-a-number", "timepoint": 3}
        assert annotation_matches_mask_click(ann, selected_id=5, storage_t=3, current_scene="Pos0") is False
