"""Key bindings for the review window.

Two bindings on one key is not cosmetic: it silently assigns the wrong class or
flags a tile the reviewer meant to label. Class shortcuts come from the
annotation template, which knows nothing about this window's own keys, so the
collision handling is the only thing keeping them apart.
"""

from __future__ import annotations

import pytest

from bfs2.classification.annotations import DEFAULT_MITOTIC_STAGES, AnnotationTemplate
from bfs2.visualization.sheet_review import (
    MASK_QC_BAD_MASK,
    MASK_QC_MISSING_NUCLEUS,
    MASK_QC_OK,
    MASK_QC_PARTIAL_NUCLEUS,
)
from bfs2.visualization.sheet_review_keys import (
    FALLBACK_QC_KEYS,
    PREFERRED_QC_KEYS,
    resolve_shortcuts,
)


@pytest.mark.unit
class TestResolveShortcuts:
    def test_the_default_template_keeps_every_preferred_qc_key(self):
        """q w g h j k n were chosen to dodge napari; the QC keys dodge them."""
        resolved = resolve_shortcuts(AnnotationTemplate().shortcuts)
        assert set(resolved.qc) == {key for key, _ in PREFERRED_QC_KEYS}
        assert resolved.displaced == ()
        assert resolved.unbound == ()

    def test_a_class_shortcut_wins_the_key(self):
        """Classes are pressed hundreds of times and carry muscle memory."""
        resolved = resolve_shortcuts({"x": "mystery_phase"})
        assert resolved.classes["x"] == "mystery_phase"
        assert resolved.qc.get("x") != MASK_QC_BAD_MASK

    def test_the_displaced_flag_moves_to_a_fallback_and_is_reported(self):
        resolved = resolve_shortcuts({"x": "mystery_phase"})
        moved = [key for key, value in resolved.qc.items() if value == MASK_QC_BAD_MASK]
        assert moved and moved[0] in FALLBACK_QC_KEYS
        assert ("x", MASK_QC_BAD_MASK) in resolved.displaced
        assert "moved off 'x'" in resolved.describe()

    def test_every_qc_value_still_has_exactly_one_key(self):
        resolved = resolve_shortcuts({key: f"class_{key}" for key, _ in PREFERRED_QC_KEYS})
        assert sorted(resolved.qc.values()) == sorted(value for _, value in PREFERRED_QC_KEYS)
        assert len(set(resolved.qc)) == len(resolved.qc)
        assert len(resolved.displaced) == len(PREFERRED_QC_KEYS)

    def test_no_key_is_bound_twice(self):
        resolved = resolve_shortcuts({"v": "a", "m": "b", "1": "c", "2": "d"})
        assert not (set(resolved.classes) & set(resolved.qc))

    def test_a_flag_with_nowhere_left_to_go_is_reported_not_dropped_silently(self):
        """Exhausting every fallback is absurd but must not bind the wrong key."""
        crowded = {key: f"class_{key}" for key, _ in PREFERRED_QC_KEYS}
        crowded.update({key: f"class_{key}" for key in FALLBACK_QC_KEYS})
        resolved = resolve_shortcuts(crowded)
        assert resolved.qc == {}
        assert set(resolved.unbound) == {value for _, value in PREFERRED_QC_KEYS}
        assert "no key available for" in resolved.describe()

    def test_keys_are_normalised_to_lowercase(self):
        resolved = resolve_shortcuts({"Q": "interphase", " W ": "prophase"})
        assert resolved.classes == {"q": "interphase", "w": "prophase"}

    def test_no_template_still_binds_the_qc_keys(self):
        resolved = resolve_shortcuts(None)
        assert resolved.classes == {}
        assert set(resolved.qc.values()) == {
            MASK_QC_OK,
            MASK_QC_MISSING_NUCLEUS,
            MASK_QC_PARTIAL_NUCLEUS,
            MASK_QC_BAD_MASK,
        }

    def test_a_blank_shortcut_is_ignored(self):
        """A template class with no shortcut must not claim the empty string."""
        resolved = resolve_shortcuts({"": "nameless", "q": "interphase"})
        assert resolved.classes == {"q": "interphase"}

    def test_describe_counts_both_families(self):
        # Count DEFAULT_MITOTIC_STAGES, not template.shortcuts. describe() is
        # computed from those same shortcuts, so counting them moves in lockstep
        # with any bug that loses one: give two stages the same key and the dict
        # (keyed by shortcut) collapses to 6 entries for 7 stages, leaving a
        # stage unreachable by keyboard -- and a shortcuts-derived expectation
        # asserts 6 == 6 and passes. Anchoring to the canonical list is the
        # single-source-of-truth invariant #649 established.
        n_classes = len(DEFAULT_MITOTIC_STAGES)
        text = resolve_shortcuts(AnnotationTemplate().shortcuts).describe()
        assert f"{n_classes} class key(s)" in text and "4 QC key(s)" in text
