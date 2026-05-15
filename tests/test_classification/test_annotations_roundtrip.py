"""
Tests for bfs2.classification.annotations save/load roundtrip.

These tests cover the underlying mechanism used by the annotation widget
to restore existing annotations when launching Napari with
"Continue existing annotation file" mode. Without a working save/load
roundtrip, the annotation summary table remains empty after launching
against an existing JSON file, hiding previously-made annotations from
the user.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.classification.annotations import (
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
)


def _make_template() -> AnnotationTemplate:
    return AnnotationTemplate(
        classes=[
            AnnotationClass(name="unlabeled", description="", color="#808080", shortcut="u"),
            AnnotationClass(name="healthy", description="healthy cell", color="#00FF00", shortcut="h"),
            AnnotationClass(name="apoptotic", description="apoptotic cell", color="#FF0000", shortcut="a"),
        ]
    )


@pytest.mark.unit
class TestAnnotationManagerRoundtrip:
    """Verify save/load roundtrip preserves annotations (used by 'Continue existing' mode)."""

    def test_load_restores_annotations(self, tmp_path: Path):
        """Annotations saved to disk must reappear when loaded by path."""
        template = _make_template()
        save_path = tmp_path / "annotations.json"

        manager = AnnotationManager(template=template, save_path=save_path)
        manager.add_annotation(object_id=1, timepoint=5, label="healthy", scene_id="pos1")
        manager.add_annotation(object_id=2, timepoint=5, label="apoptotic", scene_id="pos1")
        manager.add_annotation(object_id=3, timepoint=6, label="healthy", scene_id="pos1")

        # add_annotation auto-saves when save_path is set
        assert save_path.exists(), "Expected AnnotationManager to auto-save on add_annotation"

        loaded = AnnotationManager.load(save_path)

        assert len(loaded) == 3
        assert loaded.get_annotation(object_id=1, timepoint=5) == "healthy"
        assert loaded.get_annotation(object_id=2, timepoint=5) == "apoptotic"
        assert loaded.get_annotation(object_id=3, timepoint=6) == "healthy"

    def test_load_sets_save_path(self, tmp_path: Path):
        """Loaded manager must track the source file so subsequent saves return to it."""
        template = _make_template()
        save_path = tmp_path / "annotations.json"

        manager = AnnotationManager(template=template, save_path=save_path)
        manager.add_annotation(object_id=1, timepoint=0, label="healthy")

        loaded = AnnotationManager.load(save_path)

        assert loaded.save_path == save_path

    def test_load_preserves_class_names(self, tmp_path: Path):
        """Class names from the template must survive the roundtrip so the dropdown is consistent."""
        template = _make_template()
        save_path = tmp_path / "annotations.json"

        manager = AnnotationManager(template=template, save_path=save_path)
        manager.add_annotation(object_id=1, timepoint=0, label="healthy")

        loaded = AnnotationManager.load(save_path)

        assert "healthy" in loaded.class_names
        assert "apoptotic" in loaded.class_names

    def test_load_empty_file_returns_empty_manager(self, tmp_path: Path):
        """Loading a file containing just the template with no annotations yields an empty manager."""
        template = _make_template()
        save_path = tmp_path / "annotations.json"

        manager = AnnotationManager(template=template, save_path=save_path)
        manager.save(save_path)  # save without adding annotations

        loaded = AnnotationManager.load(save_path)

        assert len(loaded) == 0
        assert "healthy" in loaded.class_names
