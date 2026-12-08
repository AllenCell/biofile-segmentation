"""Tests for scripts/gen_readme_stats.py — the README/docs count refresher."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO / "scripts" / "gen_readme_stats.py"

_spec = importlib.util.spec_from_file_location("gen_readme_stats", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

STATS = {
    "params": "900+",
    "test_functions": "17,000+",
    "test_files": "800+",
    "plugins": "7",
    "recipes": "10",
    "recipes_validated": "4",
    "recipes_draft": "6",
}


@pytest.mark.unit
class TestRoundDown:
    def test_round_down_floors_to_step_with_thousands_separator(self):
        """17,278 at a step of 1,000 reads 17,000+."""
        assert gen.round_down(17278, 1000) == "17,000+"

    def test_round_down_exact_multiple_keeps_value(self):
        """A count on the threshold is not rounded below it."""
        assert gen.round_down(900, 100) == "900+"


@pytest.mark.unit
class TestRender:
    def test_render_replaces_marked_value(self):
        """A stale value between markers is replaced and the markers kept."""
        text = "All <!-- stat:params -->800+<!-- /stat --> parameters"
        assert gen.render(text, STATS) == "All <!-- stat:params -->900+<!-- /stat --> parameters"

    def test_render_replaces_several_markers_on_one_line(self):
        """Two markers on a line are each rewritten with their own stat."""
        text = "<!-- stat:test_functions -->1<!-- /stat --> in <!-- stat:test_files -->2<!-- /stat -->"
        expected = "<!-- stat:test_functions -->17,000+<!-- /stat --> in <!-- stat:test_files -->800+<!-- /stat -->"
        assert gen.render(text, STATS) == expected

    def test_render_leaves_unmarked_text_alone(self):
        """Numbers outside markers are never touched."""
        text = "800+ parameters, measured by hand\n"
        assert gen.render(text, STATS) == text

    def test_render_unknown_stat_raises(self):
        """A misspelled stat name fails instead of being left stale."""
        with pytest.raises(KeyError, match="unknown stat 'parms'"):
            gen.render("<!-- stat:parms -->1<!-- /stat -->", STATS)


@pytest.mark.unit
class TestCounts:
    def test_count_tests_counts_functions_and_test_modules_only(self, monkeypatch, tmp_path):
        """Only test_*.py / *_test.py modules count; helpers and conftest do not."""
        (tmp_path / "sub").mkdir()
        (tmp_path / "test_a.py").write_text("def test_one():\n    pass\n\n\nasync def test_two():\n    pass\n")
        (tmp_path / "sub" / "b_test.py").write_text("class TestB:\n    def test_three(self):\n        pass\n")
        (tmp_path / "conftest.py").write_text("def test_not_a_test_module():\n    pass\n")
        monkeypatch.setattr(gen, "TESTS_DIR", tmp_path)
        assert gen.count_tests() == (3, 2)

    def test_count_recipes_splits_validated_from_the_rest(self, monkeypatch, tmp_path):
        """Any status other than 'validated' is not counted as validated."""
        for name, status in [("a", "validated"), ("b", "draft"), ("c", "validated")]:
            (tmp_path / name).mkdir()
            (tmp_path / name / "recipe.json").write_text(json.dumps({"status": status}))
        monkeypatch.setattr(gen, "RECIPES_DIR", tmp_path)
        assert gen.count_recipes() == (3, 2)

    def test_count_params_reads_default_params(self, monkeypatch, tmp_path):
        """The parameter count is the length of DEFAULT_PARAMS."""
        path = tmp_path / "_default_params.py"
        path.write_text("DEFAULT_PARAMS = [{'Parameter': 'a'}, {'Parameter': 'b'}]\n")
        monkeypatch.setattr(gen, "DEFAULTS_PATH", path)
        assert gen.count_params() == 2

    def test_collect_stats_recipe_counts_add_up(self):
        """Validated plus draft recipes equals the recipe total, on the real tree."""
        stats = gen.collect_stats()
        assert int(stats["recipes_validated"]) + int(stats["recipes_draft"]) == int(stats["recipes"])
        assert set(stats) == set(STATS)


@pytest.mark.unit
class TestMain:
    def _doc(self, monkeypatch, tmp_path, text: str) -> Path:
        doc = tmp_path / "README.md"
        doc.write_bytes(text.encode("utf-8"))
        monkeypatch.setattr(gen, "REPO", tmp_path)
        monkeypatch.setattr(gen, "DOC_PATHS", [doc])
        monkeypatch.setattr(gen, "collect_stats", lambda: STATS)
        return doc

    def test_main_check_fails_on_stale_value_without_writing(self, monkeypatch, tmp_path, capsys):
        """--check exits 1, names the file and leaves it unchanged."""
        doc = self._doc(monkeypatch, tmp_path, "<!-- stat:plugins -->6<!-- /stat -->\n")
        assert gen.main(["--check"]) == 1
        assert "README.md" in capsys.readouterr().err
        assert doc.read_text(encoding="utf-8") == "<!-- stat:plugins -->6<!-- /stat -->\n"

    def test_main_rewrites_stale_value_and_keeps_lf(self, monkeypatch, tmp_path):
        """A plain run rewrites the value and does not introduce CRLF."""
        doc = self._doc(monkeypatch, tmp_path, "a\n<!-- stat:plugins -->6<!-- /stat -->\n")
        assert gen.main([]) == 0
        assert doc.read_bytes() == b"a\n<!-- stat:plugins -->7<!-- /stat -->\n"
        assert gen.main(["--check"]) == 0

    def test_main_unknown_stat_exits_2(self, monkeypatch, tmp_path, capsys):
        """A misspelled marker is reported as an error, not skipped."""
        self._doc(monkeypatch, tmp_path, "<!-- stat:nope -->1<!-- /stat -->\n")
        assert gen.main(["--check"]) == 2
        assert "unknown stat 'nope'" in capsys.readouterr().err


@pytest.mark.unit
def test_committed_readme_and_docs_counts_are_up_to_date():
    """The counts committed in README.md and the docs match the tree.

    Fails when a change crosses a rounding threshold or adds a plugin or recipe:
    run ``python scripts/gen_readme_stats.py`` and commit the result.
    """
    stats = gen.collect_stats()
    for path in gen.DOC_PATHS:
        with path.open(encoding="utf-8", newline="") as handle:
            text = handle.read()
        assert gen.render(text, stats) == text, f"{path.name} is stale: run python scripts/gen_readme_stats.py"


@pytest.mark.unit
def test_every_doc_path_carries_a_marker():
    """Each listed file has at least one marker, so the list cannot rot silently."""
    for path in gen.DOC_PATHS:
        assert gen.STAT_RE.search(path.read_text(encoding="utf-8")), path.name
