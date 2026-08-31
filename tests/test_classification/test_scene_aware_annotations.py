"""
Scene-aware annotation keying tests.

These tests exercise the composite (scene_id, object_id, timepoint) key
structure of both AnnotationManager implementations and the scene-aware
merge with features used to build classifier training data. Without scene
in the key, annotating the same (object_id, timepoint) across scenes
silently overwrites the earlier annotation and collapses training rows
that belong to different cells.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotationManager
from bfs2.classification.annotations import (
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
)


def _template() -> AnnotationTemplate:
    return AnnotationTemplate(
        classes=[
            AnnotationClass(name="unlabeled", shortcut="u", color="#808080"),
            AnnotationClass(name="healthy", shortcut="h", color="#00FF00"),
            AnnotationClass(name="apoptotic", shortcut="a", color="#FF0000"),
        ]
    )


@pytest.mark.unit
class TestAnnotationsSceneKey:
    """annotations.py AnnotationManager: scene_id must be part of the key."""

    def test_same_object_timepoint_different_scenes_coexist(self):
        """Two annotations with identical (object_id, timepoint) but different scene_id must both be stored."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="Pos0")
        mgr.add_annotation(object_id=5, timepoint=1, label="apoptotic", scene_id="Pos1")

        assert len(mgr) == 2, "scene_id must disambiguate identical (object_id, timepoint)"
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos0") == "healthy"
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos1") == "apoptotic"

    def test_remove_respects_scene_id(self):
        """remove_annotation with scene_id must only remove that scene's entry."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="Pos0")
        mgr.add_annotation(object_id=5, timepoint=1, label="apoptotic", scene_id="Pos1")

        mgr.remove_annotation(object_id=5, timepoint=1, scene_id="Pos0")

        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos0") is None
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos1") == "apoptotic"

    def test_backwards_compatible_lookup_without_scene(self):
        """Callers that don't know the scene still get a value for unique (object_id, timepoint)."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=7, timepoint=2, label="healthy", scene_id="Pos0")

        # scene_id omitted -> fallback search, returns the only matching entry
        assert mgr.get_annotation(object_id=7, timepoint=2) == "healthy"

    def test_save_load_roundtrip_preserves_scene_keys(self, tmp_path):
        """After save/load the two scene-distinct annotations remain distinct."""
        save_path = tmp_path / "annotations.json"
        mgr = AnnotationManager(template=_template(), save_path=save_path)
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="Pos0")
        mgr.add_annotation(object_id=5, timepoint=1, label="apoptotic", scene_id="Pos1")

        loaded = AnnotationManager.load(save_path)
        assert len(loaded) == 2
        assert loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos0") == "healthy"
        assert loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos1") == "apoptotic"


@pytest.mark.unit
class TestMergeWithFeaturesScene:
    """merge_with_features must join on scene_id when both sides provide it."""

    def test_scene_id_prevents_cross_scene_label_leakage(self):
        """Features in Pos1 must not inherit Pos0's annotation for the same (object_id, timepoint)."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="Pos0")

        features = pd.DataFrame(
            {
                "scene_id": ["Pos0", "Pos1"],
                "object_id": [5, 5],
                "timepoint": [1, 1],
                "feature_a": [0.1, 0.9],
            }
        )

        merged = mgr.merge_with_features(features)

        # Pos0 row gets the label, Pos1 row remains unlabeled.
        pos0_row = merged[merged["scene_id"] == "Pos0"].iloc[0]
        pos1_row = merged[merged["scene_id"] == "Pos1"].iloc[0]
        assert pos0_row["annotation"] == "healthy"
        assert pos1_row["annotation"] is None

    def test_merge_falls_back_when_scene_missing_from_features(self):
        """If features lack scene_id, join on (object_id, timepoint) only (legacy behavior)."""
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="Pos0")

        features = pd.DataFrame(
            {
                "object_id": [5],
                "timepoint": [1],
                "feature_a": [0.1],
            }
        )
        merged = mgr.merge_with_features(features)
        assert merged.iloc[0]["annotation"] == "healthy"


@pytest.mark.unit
class TestCellAnnotationManagerSceneKey:
    """annotation_manager.py AnnotationManager: scene_id must be part of the key."""

    def test_scene_disambiguates_annotations(self):
        mgr = CellAnnotationManager()
        mgr.annotate(object_id=5, timepoint=1, class_label="healthy", scene_id="Pos0")
        mgr.annotate(object_id=5, timepoint=1, class_label="apoptotic", scene_id="Pos1")

        assert len(mgr.annotations) == 2
        pos0 = mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos0")
        pos1 = mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos1")
        assert pos0 is not None and pos0.class_label == "healthy"
        assert pos1 is not None and pos1.class_label == "apoptotic"

    def test_remove_respects_scene_id(self):
        mgr = CellAnnotationManager()
        mgr.annotate(object_id=5, timepoint=1, class_label="healthy", scene_id="Pos0")
        mgr.annotate(object_id=5, timepoint=1, class_label="apoptotic", scene_id="Pos1")

        removed = mgr.remove_annotation(object_id=5, timepoint=1, scene_id="Pos0")
        assert removed is True
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos0") is None
        remaining = mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos1")
        assert remaining is not None and remaining.class_label == "apoptotic"

    def test_save_load_roundtrip_preserves_scene_keys(self, tmp_path):
        save_path = tmp_path / "annotations.json"
        mgr = CellAnnotationManager()
        mgr.annotate(object_id=5, timepoint=1, class_label="healthy", scene_id="Pos0")
        mgr.annotate(object_id=5, timepoint=1, class_label="apoptotic", scene_id="Pos1")
        mgr.save(save_path)

        loaded = CellAnnotationManager.load(save_path)
        assert len(loaded.annotations) == 2
        pos0 = loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos0")
        pos1 = loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos1")
        assert pos0 is not None and pos0.class_label == "healthy"
        assert pos1 is not None and pos1.class_label == "apoptotic"

    def test_csv_roundtrip_preserves_scene_id(self, tmp_path):
        """CSV export → load must keep (scene_id, object_id, timepoint) distinct.

        CodeRabbit flagged that `from_dataframe()` / `load_csv()` used to
        call `annotate()` without threading scene_id through, collapsing
        ("Pos0", 5, 1) and ("Pos1", 5, 1) onto the same key and silently
        losing annotations on import. Regression test for the thread-through.
        """
        save_path = tmp_path / "annotations.csv"
        mgr = CellAnnotationManager()
        mgr.annotate(object_id=5, timepoint=1, class_label="healthy", scene_id="Pos0")
        mgr.annotate(object_id=5, timepoint=1, class_label="apoptotic", scene_id="Pos1")
        mgr.save_csv(save_path)

        loaded = CellAnnotationManager.load_csv(save_path)
        assert len(loaded.annotations) == 2
        pos0 = loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos0")
        pos1 = loaded.get_annotation(object_id=5, timepoint=1, scene_id="Pos1")
        assert pos0 is not None and pos0.class_label == "healthy"
        assert pos1 is not None and pos1.class_label == "apoptotic"

    def test_from_dataframe_preserves_scene_id(self):
        """from_dataframe() must read scene_id from the DataFrame."""
        import pandas as pd

        df = pd.DataFrame(
            [
                {"object_id": 5, "timepoint": 1, "class_label": "healthy", "scene_id": "Pos0"},
                {"object_id": 5, "timepoint": 1, "class_label": "apoptotic", "scene_id": "Pos1"},
            ]
        )
        mgr = CellAnnotationManager()
        count = mgr.from_dataframe(df)
        assert count == 2
        assert len(mgr.annotations) == 2
        pos0 = mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos0")
        pos1 = mgr.get_annotation(object_id=5, timepoint=1, scene_id="Pos1")
        assert pos0 is not None and pos0.class_label == "healthy"
        assert pos1 is not None and pos1.class_label == "apoptotic"


@pytest.mark.unit
class TestFalseyScenesPreserved:
    """Falsey-but-not-None scene IDs (0, False) must not collide with "".

    The previous ``str(scene_id or "")`` form silently mapped ``0`` to ""
    so an integer-scene dataset would lose every ``scene_id=0`` row to the
    legacy/empty bucket (CodeRabbit feedback on PR #161). Only ``None``
    should collapse to "".
    """

    def test_integer_scene_zero_does_not_collide_with_empty(self):
        mgr = AnnotationManager(template=_template())
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id=0)
        mgr.add_annotation(object_id=5, timepoint=1, label="apoptotic", scene_id="")
        assert len(mgr) == 2, "scene_id=0 must be a distinct key from scene_id=''"
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id=0) == "healthy"
        assert mgr.get_annotation(object_id=5, timepoint=1, scene_id="") == "apoptotic"

    def test_cell_manager_integer_scene_zero_distinct(self):
        mgr = CellAnnotationManager()
        mgr.annotate(object_id=5, timepoint=1, class_label="healthy", scene_id=0)
        mgr.annotate(object_id=5, timepoint=1, class_label="apoptotic", scene_id="")
        assert len(mgr.annotations) == 2
        zero = mgr.get_annotation(object_id=5, timepoint=1, scene_id=0)
        empty = mgr.get_annotation(object_id=5, timepoint=1, scene_id="")
        assert zero is not None and zero.class_label == "healthy"
        assert empty is not None and empty.class_label == "apoptotic"


@pytest.mark.unit
class TestMergeWithFeaturesEmptySceneNoWildcard:
    """Empty scene_id must not behave like a wildcard in merge_with_features.

    CodeRabbit caught that ``if features_has_scene and ann_scene:`` skipped
    scene filtering when the annotation carried ``scene_id=""``, which
    labeled every feature row with the matching (object_id, timepoint)
    across every scene — exactly the cross-scene leak this feature set out
    to prevent.
    """

    def test_empty_ann_scene_does_not_leak_across_scenes(self):
        import pandas as pd

        mgr = AnnotationManager(template=_template())
        # Legacy annotation saved without a scene_id.
        mgr.add_annotation(object_id=5, timepoint=1, label="healthy", scene_id="")

        features = pd.DataFrame(
            {
                "scene_id": ["Pos0", "Pos1"],
                "object_id": [5, 5],
                "timepoint": [1, 1],
                "feature_a": [0.1, 0.9],
            }
        )
        merged = mgr.merge_with_features(features)
        # With strict scene filtering, the empty-scene annotation matches
        # no real-scene row in features → nothing is labeled.
        assert merged["annotation"].isna().all(), "empty scene_id must not wildcard-match loaded-scene features"


@pytest.mark.unit
class TestFourPartKeyDestructuring:
    """The annotation key is (dataset_id, scene_id, object_id, timepoint).

    Any lookup that destructures it has to consume all four parts. These two
    getters unpacked three and raised ``ValueError`` for every populated
    manager — with no test invoking them, that shipped twice.
    """

    def _manager(self) -> AnnotationManager:
        manager = AnnotationManager(template=_template())
        manager.add_annotation(object_id=1, timepoint=1, label="healthy", scene_id="S0", dataset_id="plate_a")
        manager.add_annotation(object_id=1, timepoint=2, label="apoptotic", scene_id="S0", dataset_id="plate_a")
        manager.add_annotation(object_id=2, timepoint=1, label="healthy", scene_id="S1", dataset_id="plate_b")
        return manager

    def test_get_annotations_for_object_returns_every_timepoint(self):
        assert self._manager().get_annotations_for_object(1) == {1: "healthy", 2: "apoptotic"}

    def test_get_annotations_for_timepoint_returns_every_object(self):
        assert self._manager().get_annotations_for_timepoint(1) == {1: "healthy", 2: "healthy"}
