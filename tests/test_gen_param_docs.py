"""Tests for scripts/gen_param_docs.py — the parameter-guide regen script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO / "scripts" / "gen_param_docs.py"

_spec = importlib.util.spec_from_file_location("gen_param_docs", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


@pytest.mark.unit
class TestEscapeMd:
    def test_escape_md_escapes_pipes(self):
        """Pipe characters are escaped with a backslash for markdown table safety."""
        assert gen.escape_md("a|b") == "a\\|b"

    def test_escape_md_trims_whitespace(self):
        """Leading and trailing whitespace is stripped from the value."""
        assert gen.escape_md("  hello  ") == "hello"

    def test_escape_md_handles_non_string(self):
        """Non-string inputs are coerced to their string representation."""
        assert gen.escape_md(42) == "42"


@pytest.mark.unit
class TestLoadDefaultParams:
    def _patch_defaults(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str) -> None:
        path = tmp_path / "_default_params.py"
        path.write_text(body, encoding="utf-8")
        monkeypatch.setattr(gen, "DEFAULTS_PATH", path)

    def test_load_default_params_normalizes_fields(self, monkeypatch, tmp_path):
        """Whitespace is trimmed, values stringified, and Stage lowercased."""
        self._patch_defaults(
            monkeypatch,
            tmp_path,
            'DEFAULT_PARAMS = [{"Parameter": " foo ", "Value": 5, "Stage": "Segment", "Description": " desc "}]',
        )
        rows = gen.load_default_params()
        assert rows == [{"Parameter": "foo", "Value": "5", "Stage": "segment", "Description": "desc"}]

    def test_load_default_params_skips_blank_names(self, monkeypatch, tmp_path):
        """Entries with blank Parameter names are filtered out."""
        self._patch_defaults(
            monkeypatch,
            tmp_path,
            'DEFAULT_PARAMS = [{"Parameter": "", "Stage": "io"}, {"Parameter": "real"}]',
        )
        rows = gen.load_default_params()
        assert [r["Parameter"] for r in rows] == ["real"]

    def test_load_default_params_raises_when_missing(self, monkeypatch, tmp_path):
        """A missing DEFAULT_PARAMS attribute raises a clear RuntimeError."""
        self._patch_defaults(monkeypatch, tmp_path, "# no DEFAULT_PARAMS here\n")
        with pytest.raises(RuntimeError, match="missing DEFAULT_PARAMS"):
            gen.load_default_params()

    def test_load_default_params_raises_when_wrong_type(self, monkeypatch, tmp_path):
        """A non-list DEFAULT_PARAMS raises a RuntimeError naming the bad type."""
        self._patch_defaults(monkeypatch, tmp_path, 'DEFAULT_PARAMS = {"foo": "bar"}')
        with pytest.raises(RuntimeError, match="must be a list, got dict"):
            gen.load_default_params()


@pytest.mark.unit
class TestRenderTables:
    def test_render_tables_orders_stages(self):
        """Stages are emitted in STAGE_ORDER regardless of input row order."""
        rows = [
            {"Parameter": "b", "Value": "2", "Stage": "segment", "Description": ""},
            {"Parameter": "a", "Value": "1", "Stage": "io", "Description": ""},
        ]
        out = gen.render_tables(rows)
        assert out.index("I/O & Input Selection") < out.index("Segmentation (Cellpose 4)")

    def test_render_tables_fills_empty_value_and_desc(self):
        """Empty Value and Description fields render readable fallback markers."""
        rows = [{"Parameter": "p", "Value": "", "Stage": "io", "Description": ""}]
        out = gen.render_tables(rows)
        assert "_(empty)_" in out
        assert "_(no description)_" in out

    def test_render_tables_escapes_pipes(self):
        """Pipes inside Value or Description cells are escaped in the rendered table."""
        rows = [{"Parameter": "p", "Value": "a|b", "Stage": "io", "Description": "x|y"}]
        out = gen.render_tables(rows)
        assert "a\\|b" in out and "x\\|y" in out

    def test_render_tables_includes_unknown_stage_after_known(self):
        """Unknown stages are appended after all known stages in STAGE_ORDER."""
        rows = [
            {"Parameter": "a", "Value": "", "Stage": "io", "Description": ""},
            {"Parameter": "b", "Value": "", "Stage": "custom", "Description": ""},
        ]
        out = gen.render_tables(rows)
        assert out.index("I/O & Input Selection") < out.index("Custom")


@pytest.mark.unit
class TestRenderDoc:
    def test_render_doc_inserts_into_empty_doc(self):
        """When no existing doc is given, a full guide with markers is emitted."""
        rows = [{"Parameter": "p", "Value": "v", "Stage": "io", "Description": "d"}]
        out = gen.render_doc(rows, existing=None)
        assert "# BFS2 Parameter Guide" in out
        assert gen.BEGIN_MARK in out and gen.END_MARK in out

    def test_render_doc_replaces_existing_block(self):
        """Only the BEGIN/END marker block is replaced; surrounding prose is preserved."""
        rows = [{"Parameter": "p", "Value": "v", "Stage": "io", "Description": "d"}]
        existing = (
            "# Custom intro\n\nSome narrative.\n\n"
            f"{gen.BEGIN_MARK}\n\nold table content\n\n{gen.END_MARK}\n\nTrailing text.\n"
        )
        out = gen.render_doc(rows, existing)
        assert out.startswith("# Custom intro")
        assert "old table content" not in out
        assert "Trailing text." in out
        assert "# BFS2 Parameter Guide" not in out

    def test_render_doc_strips_leading_blank_after_end_mark(self):
        """Trailing blank lines after END_MARK are collapsed to a single newline."""
        rows = [{"Parameter": "p", "Value": "v", "Stage": "io", "Description": "d"}]
        existing = f"H\n\n{gen.BEGIN_MARK}\nold\n{gen.END_MARK}\n\n\nTail\n"
        out = gen.render_doc(rows, existing)
        assert f"{gen.END_MARK}\nTail\n" in out


@pytest.mark.unit
class TestMain:
    def _setup(self, monkeypatch, tmp_path, *, defaults_body: str, doc_text: str | None = None):
        defaults = tmp_path / "_default_params.py"
        defaults.write_text(defaults_body, encoding="utf-8")
        doc = tmp_path / "guide.md"
        if doc_text is not None:
            doc.write_text(doc_text, encoding="utf-8")
        monkeypatch.setattr(gen, "DEFAULTS_PATH", defaults)
        monkeypatch.setattr(gen, "DOC_PATH", doc)
        monkeypatch.setattr(gen, "REPO", tmp_path)
        return defaults, doc

    def test_main_missing_defaults_returns_2(self, monkeypatch, tmp_path):
        """main() exits with code 2 when DEFAULTS_PATH does not exist."""
        monkeypatch.setattr(gen, "DEFAULTS_PATH", tmp_path / "nope.py")
        monkeypatch.setattr(gen, "DOC_PATH", tmp_path / "doc.md")
        monkeypatch.setattr(gen, "REPO", tmp_path)
        assert gen.main([]) == 2

    def test_main_no_rows_returns_2(self, monkeypatch, tmp_path):
        """main() exits with code 2 when DEFAULT_PARAMS is empty."""
        self._setup(monkeypatch, tmp_path, defaults_body="DEFAULT_PARAMS = []")
        assert gen.main([]) == 2

    def test_main_writes_when_doc_missing(self, monkeypatch, tmp_path):
        """main() generates the guide on disk when no existing doc is present."""
        _, doc = self._setup(
            monkeypatch,
            tmp_path,
            defaults_body='DEFAULT_PARAMS = [{"Parameter": "p", "Stage": "io"}]',
        )
        assert gen.main([]) == 0
        assert doc.exists()
        assert "p" in doc.read_text(encoding="utf-8")

    def test_main_check_mode_succeeds_when_up_to_date(self, monkeypatch, tmp_path):
        """--check returns 0 when the doc on disk already matches the generated output."""
        self._setup(
            monkeypatch,
            tmp_path,
            defaults_body='DEFAULT_PARAMS = [{"Parameter": "p", "Stage": "io"}]',
        )
        # First write to generate the doc; then --check should pass.
        assert gen.main([]) == 0
        assert gen.main(["--check"]) == 0

    def test_main_check_mode_fails_when_drifted(self, monkeypatch, tmp_path):
        """--check returns 1 when the doc on disk has drifted from the canonical source."""
        _, doc = self._setup(
            monkeypatch,
            tmp_path,
            defaults_body='DEFAULT_PARAMS = [{"Parameter": "p", "Stage": "io"}]',
            doc_text="stale content\n",
        )
        assert gen.main(["--check"]) == 1


def teardown_module(_module):
    """Drop the dynamically loaded script from sys.modules to avoid bleed-over."""
    sys.modules.pop("gen_param_docs", None)
