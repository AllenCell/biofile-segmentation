"""CLI tests for `bfs analytics ...` subcommands.

These exercise BFS2CLI.analytics.* methods directly (no subprocess) to keep
them fast and to give patch coverage to bfs2/cli.py:AnalyticsCommands.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

pytest.importorskip("duckdb")
pytest.importorskip("fire")

from bfs2.cli import BFS2CLI, AnalyticsCommands  # noqa: E402


def _write_parquet_run(directory: Path, df: pd.DataFrame) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "chunk_000000.parquet"
    df.to_parquet(out, index=False)
    manifest = {
        "format": "parquet",
        "total_rows": len(df),
        "chunks": [{"columns": list(df.columns)}],
    }
    with open(directory / "_manifest.json", "w") as f:
        json.dump(manifest, f)
    return directory


@pytest.fixture
def cli_catalog_dir(tmp_path, monkeypatch):
    """Isolated catalog dir; the CLI resolves it via BFS2_CATALOG_DIR."""
    cat_dir = tmp_path / "cat"
    monkeypatch.setenv("BFS2_CATALOG_DIR", str(cat_dir))
    return cat_dir


@pytest.fixture
def two_runs(tmp_path):
    df = pd.DataFrame({"object_id": [1, 2], "area": [10.0, 20.0], "intensity_mean": [5.0, 6.0]})
    a = _write_parquet_run(tmp_path / "run_a", df)
    b = _write_parquet_run(tmp_path / "run_b", df.copy())
    return a, b


class TestAnalyticsCLI:
    def test_bfs2cli_initializes_analytics_attribute_successfully(self):
        """Verifies BFS2CLI wires the analytics subcommand group on init."""
        cli = BFS2CLI()
        assert isinstance(cli.analytics, AnalyticsCommands)

    def test_analytics_list_when_empty_prints_no_runs(self, cli_catalog_dir, capsys):
        """Verifies `bfs analytics list` reports "No runs registered" on an empty catalog."""
        AnalyticsCommands().list()
        captured = capsys.readouterr()
        assert "No runs registered" in captured.out

    def test_analytics_register_creates_entry_and_list_shows_it(self, cli_catalog_dir, two_runs, capsys):
        """Verifies `bfs analytics register` persists the run and `list` then surfaces it."""
        a, _ = two_runs
        cmds = AnalyticsCommands()
        cmds.register("run_a", str(a))
        out = capsys.readouterr().out
        assert "Registered run_a" in out
        cmds.list()
        out = capsys.readouterr().out
        assert "run_a" in out

    def test_analytics_list_with_json_output_contains_run_id(self, cli_catalog_dir, two_runs, capsys):
        """Verifies `bfs analytics list --output json` emits a JSON array including registered run_ids."""
        a, _ = two_runs
        AnalyticsCommands().register("run_a", str(a))
        capsys.readouterr()
        AnalyticsCommands().list(output="json")
        out = capsys.readouterr().out
        data = json.loads(out)
        assert isinstance(data, list)
        assert any(r["run_id"] == "run_a" for r in data)

    def test_analytics_tag_untag_and_list_with_tag_filter_behave_correctly(self, cli_catalog_dir, two_runs, capsys):
        """Verifies tag/untag/tags + tag-filtered list across two registered runs."""
        a, b = two_runs
        cmds = AnalyticsCommands()
        cmds.register("run_a", str(a))
        cmds.register("run_b", str(b))
        capsys.readouterr()
        cmds.tag("run_a", "cohort:hela")
        cmds.tag("run_b", "cohort:hek,batch:1")
        capsys.readouterr()
        cmds.tags()
        out = capsys.readouterr().out
        assert "cohort:hela" in out
        assert "cohort:hek" in out
        cmds.list(tag="cohort:hela")
        out = capsys.readouterr().out
        assert "run_a" in out
        assert "run_b" not in out
        cmds.untag("run_b", "batch:1")
        out = capsys.readouterr().out
        assert "cohort:hek" in out

    def test_analytics_unregister_existing_run_succeeds(self, cli_catalog_dir, two_runs, capsys):
        """Verifies `bfs analytics unregister` reports success for a registered run."""
        a, _ = two_runs
        cmds = AnalyticsCommands()
        cmds.register("run_a", str(a))
        capsys.readouterr()
        cmds.unregister("run_a")
        assert "Unregistered run_a" in capsys.readouterr().out

    def test_analytics_unregister_unknown_run_exits_nonzero(self, cli_catalog_dir):
        """Verifies `bfs analytics unregister` exits with non-zero status on unknown run_id."""
        with pytest.raises(SystemExit):
            AnalyticsCommands().unregister("missing")

    def test_analytics_export_training_set_by_tag_writes_file(self, cli_catalog_dir, two_runs, tmp_path, capsys):
        """Verifies `bfs analytics export-training-set --tag ml` writes the pooled parquet."""
        a, b = two_runs
        cmds = AnalyticsCommands()
        cmds.register("run_a", str(a), tags="ml")
        cmds.register("run_b", str(b), tags="ml")
        capsys.readouterr()
        out_path = tmp_path / "train.parquet"
        cmds.export_training_set(output=str(out_path), tag="ml")
        msg = capsys.readouterr().out
        assert "Exported" in msg
        assert out_path.exists()

    def test_analytics_export_training_set_with_invalid_union_mode_exits(self, cli_catalog_dir, tmp_path):
        """Verifies an invalid `--union-mode` causes a SystemExit before any work."""
        with pytest.raises(SystemExit):
            AnalyticsCommands().export_training_set(output=str(tmp_path / "x.parquet"), tag="ml", union_mode="weird")

    def test_analytics_export_training_set_with_invalid_format_exits(self, cli_catalog_dir, tmp_path):
        """Verifies an invalid `--format` causes a SystemExit before any work."""
        with pytest.raises(SystemExit):
            AnalyticsCommands().export_training_set(output=str(tmp_path / "x.h5"), tag="ml", format="hdf5")

    def test_analytics_export_training_set_requires_exactly_one_selector_exits(self, cli_catalog_dir, tmp_path):
        """Verifies `bfs analytics export-training-set` rejects both-missing and both-provided selectors."""
        with pytest.raises(SystemExit):
            AnalyticsCommands().export_training_set(output=str(tmp_path / "x.parquet"))
        with pytest.raises(SystemExit):
            AnalyticsCommands().export_training_set(output=str(tmp_path / "x.parquet"), tag="t", run_ids="r1")

    def test_analytics_list_exits_when_duckdb_missing(self, cli_catalog_dir):
        """Verifies `bfs analytics list` exits cleanly when DuckDB is not installed."""
        with patch("bfs2.analytics.catalog.HAS_DUCKDB", False), pytest.raises(SystemExit):
            AnalyticsCommands().list()
