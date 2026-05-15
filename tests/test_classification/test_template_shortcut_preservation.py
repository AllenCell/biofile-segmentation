"""
Tests for annotation template shortcut preservation across save/load.

Regression coverage: when launching napari with "Continue existing
annotation file" mode, the launcher previously used
``annotation_manager.AnnotationManager.load`` (which keeps only
class_names + class_colors) and then called
``create_template_from_classes`` to rebuild shortcuts from scratch.
That regenerated mapping drifts from whatever was saved in the template
block of the JSON file, so keyboard shortcuts in napari no longer match
what the Streamlit UI showed.

The fix parses the raw JSON's ``template`` section with
``AnnotationTemplate.from_dict`` so saved shortcut assignments survive
the round trip. These tests lock that contract in place.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.classification.annotations import (
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
)


def _write_annotations_file(tmp_path: Path, classes: list[AnnotationClass]) -> Path:
    """Save a minimal annotations JSON matching the on-disk format."""
    template = AnnotationTemplate(classes=classes)
    manager = AnnotationManager(template=template)
    save_path = tmp_path / "annotations.json"
    manager.save(save_path)
    return save_path


@pytest.mark.unit
class TestTemplateShortcutPreservation:
    """Saved shortcut-to-class bindings must survive load."""

    def test_from_dict_roundtrip_preserves_shortcuts(self, tmp_path: Path):
        """AnnotationTemplate.from_dict must recover shortcuts from JSON."""
        classes = [
            AnnotationClass(name="interphase", color="#808080", shortcut="c"),
            AnnotationClass(name="metaphase", color="#FF0000", shortcut="g"),
            AnnotationClass(name="anaphase", color="#00FF00", shortcut="h"),
        ]
        save_path = _write_annotations_file(tmp_path, classes)

        with open(save_path) as f:
            data = json.load(f)
        template = AnnotationTemplate.from_dict(data["template"])

        assert template.shortcuts == {"c": "interphase", "g": "metaphase", "h": "anaphase"}

    def test_custom_shortcut_mapping_survives(self, tmp_path: Path):
        """Non-default shortcut assignments must survive round trip."""
        # User customized shortcuts: interphase -> 'n', metaphase -> 'w'
        classes = [
            AnnotationClass(name="interphase", color="#808080", shortcut="n"),
            AnnotationClass(name="metaphase", color="#FF0000", shortcut="w"),
        ]
        save_path = _write_annotations_file(tmp_path, classes)

        with open(save_path) as f:
            data = json.load(f)
        template = AnnotationTemplate.from_dict(data["template"])

        assert template.shortcuts == {"n": "interphase", "w": "metaphase"}

    def test_class_order_matches_template_file(self, tmp_path: Path):
        """Class list order must be preserved so the Edit Class Colors
        widget shows classes in the same order their shortcuts were saved."""
        classes = [
            AnnotationClass(name="zeta", color="#111111", shortcut="c"),
            AnnotationClass(name="alpha", color="#222222", shortcut="g"),
            AnnotationClass(name="kappa", color="#333333", shortcut="h"),
        ]
        save_path = _write_annotations_file(tmp_path, classes)

        with open(save_path) as f:
            data = json.load(f)
        template = AnnotationTemplate.from_dict(data["template"])

        assert [c.name for c in template.classes] == ["zeta", "alpha", "kappa"]

    def test_empty_shortcut_field_is_tolerated(self, tmp_path: Path):
        """Classes without a shortcut must not break the load."""
        classes = [
            AnnotationClass(name="a_class", color="#808080", shortcut="c"),
            AnnotationClass(name="b_class", color="#FF0000", shortcut=""),
        ]
        save_path = _write_annotations_file(tmp_path, classes)

        with open(save_path) as f:
            data = json.load(f)
        template = AnnotationTemplate.from_dict(data["template"])

        # Only classes with a shortcut appear in the mapping
        assert template.shortcuts == {"c": "a_class"}
        # But both classes are present
        assert [c.name for c in template.classes] == ["a_class", "b_class"]

    def test_launcher_read_path_matches_saved_template(self, tmp_path: Path):
        """Simulate launch_annotator's second-pass JSON read for template
        preservation: a raw json.load followed by AnnotationTemplate.from_dict
        must recover the exact mapping the user saw at save time."""
        classes = [
            AnnotationClass(name="apoptotic", color="#FF0000", shortcut="c"),
            AnnotationClass(name="necrotic", color="#0000FF", shortcut="n"),
        ]
        save_path = _write_annotations_file(tmp_path, classes)

        # Replicate the launcher's preservation pass
        with open(save_path) as f:
            raw = json.load(f)
        template_block = raw.get("template")
        assert isinstance(template_block, dict)
        assert template_block.get("classes")

        preserved = AnnotationTemplate.from_dict(template_block)
        # Must carry the exact shortcut-to-class bindings
        assert preserved.shortcuts["c"] == "apoptotic"
        assert preserved.shortcuts["n"] == "necrotic"


@pytest.mark.unit
class TestShortcutButtonTextFormat:
    """Button label format used by the Edit Class Colors widget."""

    @staticmethod
    def _button_text_for(shortcut_by_class: dict[str, str], cls_name: str) -> str:
        """Exact logic from annotation_widget.create_annotation_widgets.

        Kept here so the format contract is unit-testable without
        requiring napari / magicgui / Qt.
        """
        shortcut = shortcut_by_class.get(cls_name, "")
        return f"[{shortcut}] {cls_name}" if shortcut else f"[ ] {cls_name}"

    def test_shortcut_prefix_shown(self):
        """A bound shortcut renders as '[key] class_name'."""
        mapping = {"interphase": "c", "metaphase": "g"}
        assert self._button_text_for(mapping, "interphase") == "[c] interphase"
        assert self._button_text_for(mapping, "metaphase") == "[g] metaphase"

    def test_missing_shortcut_shows_blank_placeholder(self):
        """An unbound class still shows an aligned placeholder prefix."""
        assert self._button_text_for({}, "unbound_class") == "[ ] unbound_class"

    def test_template_shortcuts_reverse_lookup(self):
        """The shortcut-to-class map from the template must invert cleanly
        into the class-to-shortcut map used for button labels."""
        template = AnnotationTemplate(
            classes=[
                AnnotationClass(name="interphase", shortcut="c"),
                AnnotationClass(name="metaphase", shortcut="g"),
                AnnotationClass(name="anaphase", shortcut="h"),
            ]
        )
        # template.shortcuts is {shortcut: class_name}
        # Invert to {class_name: shortcut} as the widget does
        inverted = {name: key for key, name in template.shortcuts.items()}
        assert inverted == {"interphase": "c", "metaphase": "g", "anaphase": "h"}

        # Render buttons
        rendered = [self._button_text_for(inverted, c.name) for c in template.classes]
        assert rendered == ["[c] interphase", "[g] metaphase", "[h] anaphase"]
