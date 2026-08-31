"""
Tests for the default mitotic-stage annotation template.

The default template is the single source of truth for the class list shown
by the Classify tab's "Mitotic Stages (Default)" template source, the
Visualize tab's annotator launcher, and the bare ``AnnotationTemplate()``
used by the napari annotator. These tests lock the class list in place and
keep the two Streamlit helpers from drifting back into private copies.
"""

from __future__ import annotations

import pytest

from bfs2.classification.annotations import DEFAULT_MITOTIC_STAGES, AnnotationTemplate

EXPECTED_STAGES = [
    "interphase",
    "prophase",
    "prometaphase",
    "metaphase",
    "anaphase",
    "telophase",
    "apoptosis",
]


@pytest.mark.unit
def test_default_template_has_expected_seven_stages():
    """Test that the default template lists the seven mitotic stages in order."""
    assert AnnotationTemplate().class_names == EXPECTED_STAGES


@pytest.mark.unit
def test_default_template_excludes_cytokinesis_and_artifact():
    """Test that removed classes are absent from the default stage list."""
    names = {c["name"] for c in DEFAULT_MITOTIC_STAGES}
    assert "cytokinesis" not in names
    assert "artifact" not in names


@pytest.mark.unit
def test_default_template_shortcuts_are_unique():
    """Test that every default class keeps a distinct keyboard shortcut."""
    assert len(AnnotationTemplate().shortcuts) == len(EXPECTED_STAGES)


@pytest.mark.unit
def test_ui_default_mitotic_classes_match_template():
    """Test that both Streamlit helpers derive their names from the template."""
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app.pages import classification, visualize

    assert classification.get_default_mitotic_classes() == EXPECTED_STAGES
    assert visualize.get_default_mitotic_classes() == EXPECTED_STAGES
