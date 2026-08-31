"""The Classify page's sheet-reviewer panel.

Found by using the app: selecting an export, navigating to another page and
coming back reverted the selection to the first option. Streamlit garbage-
collects the state of widgets that were not rendered on the last run, so a bare
`st.selectbox(key=...)` does not survive leaving the page — and the reviewer
would then launch on whichever export happened to be newest rather than the one
that was picked.

The app already solves this with `sm.*`, whose on_change writes the value into
the params dict, which is how the page's own `cls_annotations_file` and
`cls_annotation_image_sources` persist. `sm.selectbox` additionally validates the
stored value against the current options, which is the guard CLAUDE.md requires
so a deleted export cannot raise InvalidOptionValue.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# Resolved from this file, so the guards do not depend on pytest's working directory.
PAGE = Path(__file__).resolve().parents[2] / "bfs2/ui/streamlit_app/pages/classification.py"


def _panel_source() -> str:
    """Just the reviewer panel, so the rest of the page is not asserted on."""
    source = PAGE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_render_sheet_reviewer_panel":
            return ast.get_source_segment(source, node) or ""
    raise AssertionError("_render_sheet_reviewer_panel is missing from the Classify page")


@pytest.mark.unit
class TestPanelUsesPersistingWidgets:
    def test_the_selectboxes_persist_across_page_navigation(self):
        """A bare st.selectbox here reverts to its first option on every visit."""
        source = _panel_source()
        assert "sm.selectbox(" in source
        assert "st.selectbox(" not in source

    def test_the_checkbox_persists_too(self):
        source = _panel_source()
        assert "sm.checkbox(" in source
        assert "st.checkbox(" not in source

    def test_both_selections_are_keyed(self):
        """Without a key there is nothing to persist at all."""
        source = _panel_source()
        for key in ("cls_review_sheet", "cls_review_annotations", "cls_review_napari"):
            assert key in source, f"{key} is not bound to a widget"

    def test_the_values_are_read_back_through_sm(self):
        """sm widgets return None; reading the widget call's result gets nothing."""
        source = _panel_source()
        assert 'sm.get("cls_review_sheet")' in source
        assert 'sm.get("cls_review_annotations")' in source
        assert 'sm.get("cls_review_napari")' in source


@pytest.mark.unit
class TestPanelBehaviour:
    """Driven with a stub st, so the branches are exercised without a browser."""

    def _stub(self, monkeypatch):
        import types

        import bfs2.ui.streamlit_app.pages.classification as page

        captured: dict[str, list] = {"info": [], "warning": [], "selectbox": [], "button": []}

        class _Col:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        stub = types.SimpleNamespace(
            markdown=lambda *a, **k: None,
            caption=lambda *a, **k: None,
            code=lambda *a, **k: None,
            info=lambda *a, **k: captured["info"].append(a[0] if a else ""),
            warning=lambda *a, **k: captured["warning"].append(a[0] if a else ""),
            error=lambda *a, **k: None,
            success=lambda *a, **k: None,
            columns=lambda n: [_Col() for _ in range(n)],
            button=lambda label, **k: (captured["button"].append(label), False)[1],
        )
        monkeypatch.setattr(page, "st", stub)

        fake_sm = types.SimpleNamespace(
            selectbox=lambda label, key, **k: captured["selectbox"].append((label, list(k.get("options", [])))),
            checkbox=lambda *a, **k: None,
            get=lambda key, default=None: None,
        )
        monkeypatch.setattr(page, "sm", fake_sm)
        return page, captured

    def test_no_exports_says_how_to_make_one(self, tmp_path, monkeypatch):
        page, captured = self._stub(monkeypatch)
        page._render_sheet_reviewer_panel(tmp_path)
        assert any("Export contact sheets" in msg for msg in captured["info"])
        assert not captured["button"], "nothing to launch, so no button"

    def test_exports_without_annotations_warn_rather_than_offer_a_launch(self, tmp_path, monkeypatch):
        """The reviewer appends to an annotation file; there has to be one."""
        page, captured = self._stub(monkeypatch)
        index = tmp_path / "contact_sheets" / "setA" / "contact_sheet_index.csv"
        index.parent.mkdir(parents=True)
        index.write_text("scene_id\n")

        page._render_sheet_reviewer_panel(tmp_path)
        assert captured["warning"]
        assert not captured["button"]

    def test_a_complete_project_offers_both_pickers_and_the_button(self, tmp_path, monkeypatch):
        page, captured = self._stub(monkeypatch)
        index = tmp_path / "contact_sheets" / "setA" / "contact_sheet_index.csv"
        index.parent.mkdir(parents=True)
        index.write_text("scene_id\n")
        annotations = tmp_path / "annotations" / "annotations_20260817_120000.json"
        annotations.parent.mkdir(parents=True)
        annotations.write_text("{}")

        page._render_sheet_reviewer_panel(tmp_path)

        labels = [label for label, _ in captured["selectbox"]]
        assert labels == ["Exported sheet", "Append corrections to"]
        assert captured["button"] == ["Launch Sheet Reviewer"]

    def test_exports_are_listed_newest_first(self, tmp_path, monkeypatch):
        """The export just made is the one being reviewed."""
        import os
        import time

        page, captured = self._stub(monkeypatch)
        for name in ("older", "newer"):
            index = tmp_path / "contact_sheets" / name / "contact_sheet_index.csv"
            index.parent.mkdir(parents=True)
            index.write_text("scene_id\n")
        os.utime(
            tmp_path / "contact_sheets" / "older" / "contact_sheet_index.csv",
            (time.time() - 500, time.time() - 500),
        )
        annotations = tmp_path / "annotations" / "a.json"
        annotations.parent.mkdir(parents=True)
        annotations.write_text("{}")

        page._render_sheet_reviewer_panel(tmp_path)

        sheet_options = captured["selectbox"][0][1]
        assert sheet_options[0].startswith("newer")
