"""Tests for the Label-Free source-string normalization in the Segment page.

Legacy CSVs may still carry ``"Label Free"`` (space) in ``seg_nuclei_input_source``
or ``seg_cell_input_source``. The Segment page's ``folder_map`` already carries
a legacy alias that resolves both spellings to the ``LabelFree/`` folder, but
the LF-mode flags (``_using_lf_nuclei``, ``_using_lf_cell``) used to key off an
exact ``== "Label-Free"`` comparison. That silently routed legacy values down
the FL branch even when folder resolution found the right files, so
``lf_nuclei_channel_index`` / ``lf_cell_channel_index`` were ignored.

``_is_label_free_source()`` is the canonical predicate that treats both
spellings (and case/whitespace variants) as equivalent.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
class TestIsLabelFreeSource:
    def test_canonical_hyphen_form_matches(self):
        from bfs2.ui.streamlit_app.pages.segment import _is_label_free_source

        assert _is_label_free_source("Label-Free") is True

    def test_legacy_space_form_matches(self):
        """Older persisted params use the space variant — must still trigger LF."""
        from bfs2.ui.streamlit_app.pages.segment import _is_label_free_source

        assert _is_label_free_source("Label Free") is True

    def test_case_and_whitespace_insensitive(self):
        from bfs2.ui.streamlit_app.pages.segment import _is_label_free_source

        assert _is_label_free_source("label-free") is True
        assert _is_label_free_source("  Label Free  ") is True
        assert _is_label_free_source("LABEL-FREE") is True

    def test_fluorescent_sources_do_not_match(self):
        from bfs2.ui.streamlit_app.pages.segment import _is_label_free_source

        assert _is_label_free_source("Raw Denoised") is False
        assert _is_label_free_source("Fixed Offset Corrected") is False
        assert _is_label_free_source("Raw (no preprocessing)") is False

    def test_none_and_empty_do_not_match(self):
        """Missing or empty values must route through the FL fallback."""
        from bfs2.ui.streamlit_app.pages.segment import _is_label_free_source

        assert _is_label_free_source(None) is False
        assert _is_label_free_source("") is False
        assert _is_label_free_source("   ") is False


@pytest.mark.unit
class TestIsLabelFreeSourceShared:
    """Issue #245: the shared matcher normalizes by lowercasing + stripping all
    non-alphanumeric chars, so variants beyond the original two exact spellings
    ({"label-free", "label free"}) route through LF logic instead of mis-routing
    to fluorescent-channel logic. The GUI helper and CLI both delegate here.
    """

    @pytest.mark.parametrize(
        "value",
        [
            "labelfree",
            "Label_Free",
            "LABEL-FREE",
            "label free",
            "label-free",
            "Label-Free",
            "  Label Free  ",
        ],
    )
    def test_label_free_variants_match(self, value: str) -> None:
        from bfs2.utils.folder_naming import is_label_free_source

        assert is_label_free_source(value) is True

    @pytest.mark.parametrize(
        "value",
        ["raw", "brightfield", "", "   ", "Fixed Offset Corrected"],
    )
    def test_non_label_free_values_do_not_match(self, value: str) -> None:
        from bfs2.utils.folder_naming import is_label_free_source

        assert is_label_free_source(value) is False

    def test_none_does_not_match(self) -> None:
        from bfs2.utils.folder_naming import is_label_free_source

        assert is_label_free_source(None) is False
