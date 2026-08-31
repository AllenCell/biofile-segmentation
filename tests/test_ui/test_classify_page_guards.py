"""Two guards on the Classify page, both found by CodeRabbit.

The model-save name is free text that becomes a filesystem path, and two
file-backed selectboxes restore a stored value Streamlit will reject if the
file has since gone. Both are the kind that only fire on a real project.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGE = REPO_ROOT / "bfs2/ui/streamlit_app/pages/classification.py"


@pytest.mark.unit
class TestPrune:
    """The helper itself — the page's use of it is asserted separately."""

    def _session_state(self, monkeypatch, initial):
        import streamlit as st

        from bfs2.ui.streamlit_app import _analytics_pool

        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.session_state.update(initial)
        return st.session_state, _analytics_pool.prune_stale_selection

    def test_a_stale_value_is_dropped(self, monkeypatch):
        """The deleted-file case: Streamlit raises InvalidOptionValue on render."""
        state, prune = self._session_state(monkeypatch, {"k": "gone.json"})
        prune("k", ["a.json", "b.json"])
        assert "k" not in state

    def test_a_live_value_is_kept(self, monkeypatch):
        state, prune = self._session_state(monkeypatch, {"k": "a.json"})
        prune("k", ["a.json", "b.json"])
        assert state["k"] == "a.json"

    def test_an_absent_key_is_untouched(self, monkeypatch):
        state, prune = self._session_state(monkeypatch, {})
        prune("k", ["a.json"])
        assert "k" not in state

    def test_it_deletes_rather_than_substituting(self, monkeypatch):
        """So the widget re-seeds from its own default, not a guessed one."""
        state, prune = self._session_state(monkeypatch, {"k": "gone.json"})
        prune("k", ["a.json"])
        assert state.get("k") is None


@pytest.mark.unit
class TestModelNameIsConstrainedToModelsDir:
    """`name` is free text and becomes a path under models/."""

    def _save_block(self) -> str:
        source = PAGE.read_text(encoding="utf-8")
        start = source.index('st.button("Save pooled model"')
        return source[start : start + 900]

    def test_the_name_is_rejected_unless_it_is_a_bare_pkl_filename(self):
        block = self._save_block()
        assert "requested.name != name" in block, "a name with a directory part must be refused"
        assert '.suffix.lower() != ".pkl"' in block, "the extension must be checked"

    def test_the_path_is_built_from_the_basename_only(self):
        """`models_dir / name` with name='../../x.pkl' writes outside models_dir."""
        block = self._save_block()
        assert "models_dir / requested.name" in block
        assert "models_dir / name" not in block

    @pytest.mark.parametrize(
        "bad", ["../evil.pkl", "../../evil.pkl", "/tmp/evil.pkl", "sub/evil.pkl", "model.txt", "model"]
    )
    def test_the_rule_the_page_applies_rejects_these(self, bad):
        """The predicate itself, exercised directly."""
        requested = Path(bad.strip())
        accepted = requested.name == bad.strip() and requested.suffix.lower() == ".pkl"
        assert not accepted, f"{bad!r} would have been accepted"

    @pytest.mark.parametrize("good", ["pooled_classifier_20260819_120000.pkl", "my model.pkl", "a.PKL"])
    def test_the_rule_accepts_ordinary_names(self, good):
        requested = Path(good.strip())
        assert requested.name == good.strip() and requested.suffix.lower() == ".pkl"


@pytest.mark.unit
class TestFileSelectboxesAreGuarded:
    """Both file-backed selectboxes must prune before rendering."""

    def _calls(self) -> list[str]:
        """Every st.selectbox key on the page, with whether a prune precedes it."""
        source = PAGE.read_text(encoding="utf-8")
        tree = ast.parse(source)
        found = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "selectbox"):
                continue
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Constant):
                    found.append(kw.value.value)
        return found

    @pytest.mark.parametrize("key", ["cls_load_ann_file", "cls_annotations_file"])
    def test_the_file_backed_selectboxes_are_pruned_first(self, key):
        source = PAGE.read_text(encoding="utf-8")
        prune_at = source.index(f'_prune_stale_selection("{key}"')
        widget_at = source.index(f'key="{key}"')
        assert prune_at < widget_at, f"{key} must be pruned before the widget renders"

    def test_those_keys_really_are_selectboxes_on_this_page(self):
        """Guards the guard: a renamed key would make the assertions vacuous."""
        keys = self._calls()
        assert "cls_load_ann_file" in keys
        assert "cls_annotations_file" in keys
