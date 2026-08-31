"""Datetime-stamped annotation saves.

An annotation set is a training set, so a save must never overwrite the previous
one, and a stamp must never accumulate onto an already-stamped name. These also
guard the two bugs the extraction fixed: colors were written to an attribute
nothing read, and a missing save path silently discarded the save.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from bfs2.classification.annotation_versioning import (
    apply_class_colors,
    destamp_stem,
    save_annotations_stamped,
    stamped_path,
    template_from_annotations_json,
)
from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

WHEN = datetime(2026, 8, 17, 15, 4, 5)


def _manager(save_path: Path | None = None) -> AnnotationManager:
    manager = AnnotationManager(save_path=save_path)
    manager.add_annotation(object_id=3, timepoint=1, label="interphase", scene_id="P1")
    manager.add_annotation(object_id=7, timepoint=2, label="metaphase", scene_id="P1")
    return manager


@pytest.mark.unit
class TestDestampStem:
    def test_a_stamp_is_removed(self):
        assert destamp_stem("annotations_20260817_120000") == "annotations"

    def test_it_is_idempotent(self):
        """Called on an unstamped stem it must be a no-op, or the first save differs."""
        assert destamp_stem("annotations") == "annotations"
        assert destamp_stem(destamp_stem("annotations_20260817_120000")) == "annotations"

    def test_digits_that_are_not_a_stamp_survive(self):
        """A plate barcode is not a timestamp."""
        assert destamp_stem("plate_3500001234") == "plate_3500001234"
        assert destamp_stem("run_2026_08") == "run_2026_08"

    def test_only_a_trailing_stamp_is_stripped(self):
        assert destamp_stem("20260817_120000_annotations") == "20260817_120000_annotations"


@pytest.mark.unit
class TestStampedPath:
    def test_the_stamp_replaces_rather_than_accumulates(self, tmp_path):
        """Saving a stamped file again must not chain a second stamp onto it."""
        first = stamped_path(tmp_path / "annotations.json", when=WHEN)
        assert first.name == "annotations_20260817_150405.json"
        second = stamped_path(first, when=datetime(2026, 8, 17, 16, 0, 0))
        assert second.name == "annotations_20260817_160000.json"

    def test_the_suffix_and_parent_are_preserved(self, tmp_path):
        out = stamped_path(tmp_path / "sub" / "my_set.csv", when=WHEN)
        assert out.parent == tmp_path / "sub"
        assert out.suffix == ".csv"


@pytest.mark.unit
class TestApplyClassColors:
    def test_colors_land_on_the_template_classes(self):
        template = AnnotationTemplate()
        applied = apply_class_colors(template, {"interphase": "#123456"})
        assert applied == 1
        assert template.colors["interphase"] == "#123456"

    def test_an_unknown_class_is_ignored(self):
        template = AnnotationTemplate()
        assert apply_class_colors(template, {"not_a_class": "#123456"}) == 0

    def test_no_colors_is_a_no_op(self):
        assert apply_class_colors(AnnotationTemplate(), None) == 0
        assert apply_class_colors(None, {"interphase": "#123456"}) == 0


@pytest.mark.unit
class TestSaveAnnotationsStamped:
    def test_it_writes_json_and_a_sibling_csv(self, tmp_path):
        manager = _manager(tmp_path / "annotations.json")
        json_path, csv_path = save_annotations_stamped(manager, when=WHEN)

        assert json_path.name == "annotations_20260817_150405.json"
        assert csv_path is not None and csv_path.name == "annotations_20260817_150405.csv"
        assert json_path.exists() and csv_path.exists()

    def test_the_original_file_is_left_alone(self, tmp_path):
        """The whole point: a save is a new version, never an overwrite.

        Built with save_path=None on purpose. add_annotation auto-saves whenever
        save_path is set, so a manager wired to the original file rewrites it on
        every annotation regardless — what this asserts is that the *stamped save
        itself* does not touch it.
        """
        original = tmp_path / "annotations.json"
        manager = _manager(save_path=None)
        manager.save(original)
        before = original.read_bytes()

        manager.add_annotation(object_id=9, timepoint=1, label="anaphase", scene_id="P1")
        json_path, _ = save_annotations_stamped(manager, original, when=WHEN)

        assert json_path != original
        assert original.read_bytes() == before
        assert len(AnnotationManager.load(json_path)) == 3

    def test_it_repoints_save_path_so_the_next_save_stamps_from_the_new_file(self, tmp_path):
        manager = _manager(tmp_path / "annotations.json")
        json_path, _ = save_annotations_stamped(manager, when=WHEN)
        assert manager.save_path == json_path

    def test_repoint_false_leaves_save_path_alone(self, tmp_path):
        original = tmp_path / "annotations.json"
        manager = _manager(original)
        save_annotations_stamped(manager, when=WHEN, repoint=False)
        assert manager.save_path == original

    def test_class_colors_reach_the_saved_json(self, tmp_path):
        """Regression: colors were assigned to an attribute save() never read.

        AnnotationManager has no class_colors attribute, so the annotator's
        `manager.class_colors = state._class_colors` set a stray instance
        attribute and every recoloured class was silently lost on save.
        """
        manager = _manager(tmp_path / "annotations.json")
        json_path, _ = save_annotations_stamped(manager, when=WHEN, class_colors={"interphase": "#ABCDEF"})
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        colors = {c["name"]: c["color"] for c in saved["template"]["classes"]}
        assert colors["interphase"] == "#ABCDEF"

    def test_the_saved_json_reloads_through_annotation_manager(self, tmp_path):
        """The near-twin guard.

        Annotation.from_dict requires a `label` key and rejects `class_label`, so
        a file written by CellAnnotationManager can never be reopened by the
        annotator. Round-tripping proves we wrote the format the annotator reads.
        """
        manager = _manager(tmp_path / "annotations.json")
        json_path, _ = save_annotations_stamped(manager, when=WHEN)

        reloaded = AnnotationManager.load(json_path)
        assert len(reloaded) == 2
        assert reloaded.get_annotation(object_id=7, timepoint=2, scene_id="P1") == "metaphase"

    def test_an_explicit_path_overrides_save_path(self, tmp_path):
        manager = _manager(tmp_path / "annotations.json")
        json_path, _ = save_annotations_stamped(manager, tmp_path / "elsewhere.json", when=WHEN)
        assert json_path.name == "elsewhere_20260817_150405.json"

    def test_write_csv_false_skips_the_csv(self, tmp_path):
        manager = _manager(tmp_path / "annotations.json")
        json_path, csv_path = save_annotations_stamped(manager, when=WHEN, write_csv=False)
        assert csv_path is None
        assert not json_path.with_suffix(".csv").exists()

    def test_no_path_anywhere_raises_instead_of_discarding_the_save(self, tmp_path):
        """The old code printed a warning and dropped the annotations on the floor."""
        manager = _manager(save_path=None)
        with pytest.raises(ValueError, match="no path given"):
            save_annotations_stamped(manager)


@pytest.mark.unit
class TestTemplateFromAnnotationsJson:
    def test_shortcuts_are_preserved(self, tmp_path):
        """CellAnnotationManager.load drops shortcuts; this second pass is why."""
        manager = _manager(tmp_path / "annotations.json")
        json_path, _ = save_annotations_stamped(manager, when=WHEN)

        template = template_from_annotations_json(json_path)
        assert template is not None
        assert template.shortcuts == manager.template.shortcuts

    def test_a_missing_file_returns_none(self, tmp_path):
        assert template_from_annotations_json(tmp_path / "nope.json") is None

    def test_malformed_json_returns_none(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json")
        assert template_from_annotations_json(path) is None

    def test_a_file_without_classes_returns_none(self, tmp_path):
        """Falling back to the default template is correct here, not an error."""
        path = tmp_path / "empty.json"
        path.write_text(json.dumps({"template": {"name": "x", "classes": []}}))
        assert template_from_annotations_json(path) is None


@pytest.mark.unit
def test_the_annotator_no_longer_inlines_the_restamp_logic():
    """Proves the extraction took, rather than adding a second copy.

    Two implementations of "strip the stamp and restamp" drift, and the drift is
    invisible until a file lands with two stamps or a sidecar is orphaned.
    """
    repo_root = Path(__file__).resolve().parents[2]
    widget_src = (repo_root / "bfs2/visualization/annotation_widget.py").read_text(encoding="utf-8")
    assert r"_\d{8}_\d{6}$" not in widget_src
    assert "save_annotations_stamped" in widget_src

    launcher_src = (repo_root / "bfs2/scripts/launch_annotator.py").read_text(encoding="utf-8")
    assert "template_from_annotations_json" in launcher_src
    assert "AnnotationTemplate.from_dict(_template_block)" not in launcher_src


@pytest.mark.unit
class TestStampCollisions:
    """Two saves in the same second must not overwrite each other.

    Found by CodeRabbit: a second-resolution stamp is an identifier only by luck,
    and the file lost would be exactly the version someone saved twice to keep.
    open_new_log_file already guards this for logs, with the same reasoning.
    """

    def test_a_second_save_in_the_same_second_gets_its_own_file(self, tmp_path):
        # repoint=False and save_path=None together: a repointed manager
        # auto-saves each later add_annotation into the file it was repointed at,
        # so the assertion below would measure autosave rather than the collision.
        manager = _manager(save_path=None)
        first, _ = save_annotations_stamped(manager, tmp_path / "annotations.json", when=WHEN, repoint=False)
        manager.add_annotation(object_id=9, timepoint=1, label="anaphase", scene_id="P1")
        second, _ = save_annotations_stamped(manager, tmp_path / "annotations.json", when=WHEN, repoint=False)

        assert first != second
        assert first.exists() and second.exists()
        assert len(AnnotationManager.load(first)) == 2
        assert len(AnnotationManager.load(second)) == 3

    def test_the_first_save_keeps_the_unsuffixed_name(self, tmp_path):
        """The common case is unchanged; the counter only appears on a clash."""
        manager = _manager(tmp_path / "annotations.json")
        first, _ = save_annotations_stamped(manager, when=WHEN)
        assert first.name == "annotations_20260817_150405.json"

    def test_a_third_save_keeps_counting(self, tmp_path):
        manager = _manager(save_path=None)
        paths = [
            save_annotations_stamped(manager, tmp_path / "annotations.json", when=WHEN, repoint=False)[0]
            for _ in range(3)
        ]
        assert len(set(paths)) == 3
