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


@pytest.mark.unit
class TestCumlCapabilityComesFromTheEngine:
    """The page must not answer "GPU available?" with its own `import cuml`.

    A partial cuML install (top-level module imports, its RandomForest does
    not) satisfied the page's probe while `LabelClassifier` refused the
    backend, so the page advertised a GPU option that training fell back from.
    """

    def _modules(self):
        from bfs2.classification import classifier as clf
        from bfs2.ui.streamlit_app.pages import classification as page

        return clf, page

    def test_a_partial_cuml_install_is_not_reported_as_available(self, monkeypatch):
        import sys
        import types

        clf, page = self._modules()
        monkeypatch.setitem(sys.modules, "cuml", types.ModuleType("cuml"))
        monkeypatch.setattr(clf, "HAS_CUML", False)

        assert page.check_cuml_available() is False
        assert page.check_cuml_available() == clf.check_cuml_available()

    def test_it_reports_available_when_the_engine_does(self, monkeypatch):
        """Guards the guard: a hardcoded False would pass the test above."""
        clf, page = self._modules()
        monkeypatch.setattr(clf, "HAS_CUML", True)

        assert page.check_cuml_available() is True

    def test_the_reason_is_the_engines_failing_import(self, monkeypatch):
        clf, page = self._modules()
        monkeypatch.setattr(clf, "CUML_UNAVAILABLE_REASON", "No module named 'cuml.ensemble'. Install cuml-cu13.")

        assert page.cuml_unavailable_reason() == "No module named 'cuml.ensemble'. Install cuml-cu13."

    def test_the_status_line_shows_that_reason(self):
        """The capability text is what an operator sees; it must carry the cause."""
        source = PAGE.read_text(encoding="utf-8")
        start = source.index('st.success("GPU RandomForest (cuML)")')
        block = source[start : start + 400]
        assert "cuml_unavailable_reason()" in block

    def test_the_page_imports_no_cuml_of_its_own(self):
        """The delegating helper is the only route to the answer."""
        tree = ast.parse(PAGE.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "cuml" not in imported

    def test_the_page_imports_no_gpu_stack_at_module_level(self):
        """Importing the page must not pull CuPy in before a GPU is asked for."""
        tree = ast.parse(PAGE.read_text(encoding="utf-8"))
        top_level = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level.add(node.module.split(".")[0])
        assert "cupy" not in top_level
        assert "cuml" not in top_level


@pytest.mark.unit
def test_label_classifier_prediction_on_an_empty_table_writes_nothing(tmp_path):
    """Test that an empty features table raises a clear error and leaves no predictions.csv."""
    from types import SimpleNamespace

    from bfs2.ui.streamlit_app.pages import classification as page

    table = SimpleNamespace(num_rows=0, columns=["object_id", "timepoint", "a"], path=tmp_path / "features.csv")
    loader = SimpleNamespace(
        table=table,
        feature_columns=["a"],
        get_primary_id_column=lambda: "object_id",
        frames=lambda cols: iter(()),
    )
    out = tmp_path / "predictions.csv"
    with pytest.raises(ValueError, match="has no rows"):
        page._predict_with_label_classifier(SimpleNamespace(feature_columns=["a"]), loader, 0.0, out)
    assert not out.exists()
