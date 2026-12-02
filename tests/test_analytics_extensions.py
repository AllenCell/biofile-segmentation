"""Tests for the analytics extensions: global catalog, tags, union modes,
training-set export, auto-register hook, and classification pooling helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

duckdb = pytest.importorskip("duckdb")

from bfs2.analytics.catalog import (  # noqa: E402
    CATALOG_VERSION,
    DEFAULT_CATALOG_HOME,
    ENV_CATALOG_DIR,
    FeatureCatalog,
    _normalize_tags,
    resolve_catalog_dir,
)
from bfs2.analytics.query import FeatureQuery, TrainingSetExportResult  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
def two_runs_matched_schemas(tmp_path: Path):
    df = pd.DataFrame(
        {
            "object_id": range(5),
            "track_id": [1, 1, 2, 2, 3],
            "timepoint": [0, 1, 0, 1, 0],
            "position": ["P0"] * 5,
            "channel": ["DAPI"] * 5,
            "area": np.linspace(100, 200, 5),
            "intensity_mean": np.linspace(50, 90, 5),
        }
    )
    p_a = _write_parquet_run(tmp_path / "run_a", df)
    p_b = _write_parquet_run(tmp_path / "run_b", df * 1.1 if False else df.copy())
    return p_a, p_b


@pytest.fixture
def two_runs_mismatched_schemas(tmp_path: Path):
    df_a = pd.DataFrame(
        {
            "object_id": range(4),
            "track_id": [1, 1, 2, 2],
            "timepoint": [0, 1, 0, 1],
            "position": ["P0"] * 4,
            "channel": ["DAPI"] * 4,
            "area": [100.0, 110.0, 120.0, 130.0],
            "intensity_mean": [55.0, 60.0, 65.0, 70.0],
        }
    )
    df_b = pd.DataFrame(
        {
            "object_id": range(3),
            "track_id": [1, 2, 3],
            "timepoint": [0, 0, 0],
            "position": ["P0"] * 3,
            "channel": ["DAPI"] * 3,
            "area": [80.0, 90.0, 100.0],
            "sphericity": [0.8, 0.7, 0.9],
        }
    )
    p_a = _write_parquet_run(tmp_path / "run_a", df_a)
    p_b = _write_parquet_run(tmp_path / "run_b", df_b)
    return p_a, p_b


# ---------------------------------------------------------------------------
# resolve_catalog_dir / from_global
# ---------------------------------------------------------------------------


class TestCatalogResolution:
    def test_resolve_catalog_dir_when_no_sources_set_returns_default(self, monkeypatch):
        """Verifies resolve_catalog_dir falls back to DEFAULT_CATALOG_HOME with no inputs."""
        monkeypatch.delenv(ENV_CATALOG_DIR, raising=False)
        assert resolve_catalog_dir() == DEFAULT_CATALOG_HOME

    def test_resolve_catalog_dir_when_env_set_returns_env_path(self, tmp_path, monkeypatch):
        """Verifies BFS2_CATALOG_DIR env overrides the default location."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path))
        assert resolve_catalog_dir() == tmp_path

    def test_resolve_catalog_dir_when_csv_set_overrides_env(self, tmp_path, monkeypatch):
        """Verifies CSV analytics_catalog_dir wins over the env var."""
        monkeypatch.setenv(ENV_CATALOG_DIR, "/should/not/win")
        cfg = MagicMock()
        cfg.analytics.analytics_catalog_dir = str(tmp_path)
        assert resolve_catalog_dir(config=cfg) == tmp_path

    def test_resolve_catalog_dir_when_explicit_arg_overrides_csv_and_env(self, tmp_path, monkeypatch):
        """Verifies explicit arg wins over CSV and env (highest precedence)."""
        monkeypatch.setenv(ENV_CATALOG_DIR, "/should/not/win")
        cfg = MagicMock()
        cfg.analytics.analytics_catalog_dir = "/also/should/not/win"
        assert resolve_catalog_dir(explicit=tmp_path, config=cfg) == tmp_path

    def test_from_global_when_dir_missing_creates_lazily_on_save(self, tmp_path, monkeypatch):
        """Verifies FeatureCatalog.from_global does not eagerly create the dir."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "nested"))
        cat = FeatureCatalog.from_global()
        assert not (tmp_path / "nested").exists()  # not created until save
        cat.project_dir.mkdir(parents=True, exist_ok=True)
        cat._save_catalog()  # noqa: SLF001
        assert (tmp_path / "nested" / "_catalog.json").exists()


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------


class TestTags:
    def test_normalize_tags_when_duplicates_present_dedupes_and_sorts(self):
        """Verifies _normalize_tags deduplicates and sorts both list and string inputs."""
        assert _normalize_tags(["b", "a", "a"]) == ["a", "b"]
        assert _normalize_tags("b,a,a") == ["a", "b"]

    def test_normalize_tags_when_invalid_chars_present_raises_value_error(self):
        """Verifies _normalize_tags rejects spaces and slashes."""
        with pytest.raises(ValueError):
            _normalize_tags(["bad tag"])
        with pytest.raises(ValueError):
            _normalize_tags(["with/slash"])

    def test_tag_run_when_persisted_and_reloaded_preserves_tags_and_filters(self, tmp_path, two_runs_matched_schemas):
        """Verifies tag_run persists to disk and list_runs(tag=...) filters correctly."""
        p_a, p_b = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)
        cat.tag_run("run_a", "cohort:hela")
        cat.tag_run("run_b", ["cohort:hek"])

        reloaded = FeatureCatalog(tmp_path / "cat")
        assert reloaded.get_run("run_a").tags == ["cohort:hela"]
        assert reloaded.get_run("run_b").tags == ["cohort:hek"]
        filtered = [r.run_id for r in reloaded.list_runs(tag="cohort:hela")]
        assert filtered == ["run_a"]

    def test_load_catalog_when_corrupt_value_error_backs_up_and_resets(self, tmp_path):
        """Verifies a malformed catalog (e.g., invalid datetime) is moved aside without partial state."""
        cat_dir = tmp_path / "cat"
        cat_dir.mkdir()
        bad = {
            "version": "1.1",
            "updated_at": "2026-01-01T00:00:00",
            "datasets": {
                "run_x": {
                    "run_id": "run_x",
                    "path": str(tmp_path),
                    "created_at": "not-a-date",  # triggers ValueError in fromisoformat
                    "num_files": 0,
                    "total_rows": 0,
                    "total_bytes": 0,
                    "columns": [],
                    "metadata": {},
                    "tags": [],
                }
            },
        }
        (cat_dir / "_catalog.json").write_text(json.dumps(bad))
        cat = FeatureCatalog(cat_dir)
        assert cat._datasets == {}  # no partial state
        backups = list(cat_dir.glob("_catalog.json.corrupt.*"))
        assert len(backups) == 1

    def test_from_dict_when_v10_catalog_missing_tags_returns_empty_list(self, tmp_path):
        """Verifies DatasetInfo.from_dict back-compat: v1.0 catalog without tags loads with tags=[]."""
        cat_dir = tmp_path / "cat"
        cat_dir.mkdir()
        legacy = {
            "version": "1.0",
            "updated_at": "2026-01-01T00:00:00",
            "datasets": {
                "run_x": {
                    "run_id": "run_x",
                    "path": str(tmp_path),
                    "created_at": "2026-01-01T00:00:00",
                    "num_files": 0,
                    "total_rows": 0,
                    "total_bytes": 0,
                    "columns": [],
                    "metadata": {},
                }
            },
        }
        (cat_dir / "_catalog.json").write_text(json.dumps(legacy))
        cat = FeatureCatalog(cat_dir)
        assert cat.get_run("run_x").tags == []

    def test_untag_run_and_list_tags_when_called_in_sequence_behaves_correctly(
        self, tmp_path, two_runs_matched_schemas
    ):
        """Verifies untag_run removes a tag and list_tags reports remaining tag->run mapping."""
        p_a, p_b = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a, tags="t1,t2")
        cat.register_run("run_b", p_b, tags=["t1"])
        cat.untag_run("run_a", "t1")
        assert cat.get_run("run_a").tags == ["t2"]
        tags_map = cat.list_tags()
        assert set(tags_map.keys()) == {"t1", "t2"}
        assert tags_map["t1"] == ["run_b"]

    def test_save_catalog_when_writing_uses_version_11(self, tmp_path, two_runs_matched_schemas):
        """Verifies _save_catalog writes the bumped version string '1.1'."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        data = json.loads((tmp_path / "cat" / "_catalog.json").read_text())
        assert data["version"] == CATALOG_VERSION == "1.1"


# ---------------------------------------------------------------------------
# register_run input validation + collision policy
# ---------------------------------------------------------------------------


class TestRegisterValidation:
    def test_register_run_with_empty_directory_raises_value_error(self, tmp_path):
        """Verifies registering an existing directory with zero parquet files fails fast."""
        empty = tmp_path / "empty"
        empty.mkdir()
        cat = FeatureCatalog(tmp_path / "cat")
        with pytest.raises(ValueError, match="No parquet files"):
            cat.register_run("run_e", empty)

    def test_register_run_with_parquet_file_uses_parent_dir(self, tmp_path, two_runs_matched_schemas):
        """Verifies passing a parquet file (not a directory) registers using the parent dir."""
        p_a, _ = two_runs_matched_schemas
        parquet_file = next(p_a.glob("*.parquet"))
        cat = FeatureCatalog(tmp_path / "cat")
        info = cat.register_run("run_a", parquet_file)
        assert info.path == parquet_file.parent

    def test_register_run_with_non_parquet_file_raises_value_error(self, tmp_path):
        """Verifies registering a non-parquet file raises with an actionable message."""
        bad = tmp_path / "x.csv"
        bad.write_text("a,b\n1,2\n")
        cat = FeatureCatalog(tmp_path / "cat")
        with pytest.raises(ValueError, match="Unsupported features file"):
            cat.register_run("run_bad", bad)

    def test_tag_run_with_unknown_id_raises_actionable_key_error(self, tmp_path, two_runs_matched_schemas):
        """Verifies tag_run/untag_run errors include valid run_ids in the message."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        with pytest.raises(KeyError, match="run_a"):
            cat.tag_run("nope", "t")
        with pytest.raises(KeyError, match="run_a"):
            cat.untag_run("nope", "t")


class TestRegisterCollision:
    def test_register_run_with_same_path_twice_succeeds_idempotent(self, tmp_path, two_runs_matched_schemas):
        """Verifies re-registering the same run_id at the same path is a no-op."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_a", p_a)  # no error

    def test_register_run_with_different_path_raises_unless_force(self, tmp_path, two_runs_matched_schemas):
        """Verifies a collision on run_id with a different path requires force=True to overwrite."""
        p_a, p_b = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        with pytest.raises(ValueError):
            cat.register_run("run_a", p_b)
        cat.register_run("run_a", p_b, force=True)
        assert cat.get_run("run_a").path == p_b

    def test_register_run_with_different_file_in_same_dir_raises_unless_force(self, tmp_path):
        """A different file scope under the same run_id is a conflict, not a silent re-scope."""
        d = tmp_path / "features"
        d.mkdir()
        pd.DataFrame({"signal": [1]}).to_parquet(d / "a.parquet", index=False)
        pd.DataFrame({"signal": [2]}).to_parquet(d / "b.parquet", index=False)
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run", d / "a.parquet")
        cat.register_run("run", d / "a.parquet")  # same file: idempotent
        with pytest.raises(ValueError, match="already registered with .*a.parquet"):
            cat.register_run("run", d / "b.parquet")
        with pytest.raises(ValueError, match="already registered"):
            cat.register_run("run", d)  # widening to the directory needs force too
        cat.register_run("run", d / "b.parquet", force=True)
        assert cat.get_run("run").files == [d / "b.parquet"]

    def test_register_run_narrows_a_directory_registration_to_one_file(self, tmp_path):
        """An entry without a file scope (directory, or pre-scope catalog) may narrow to its own file."""
        d = tmp_path / "features"
        d.mkdir()
        pd.DataFrame({"signal": [1]}).to_parquet(d / "a.parquet", index=False)
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run", d)
        cat.register_run("run", d / "a.parquet")  # no force needed
        assert cat.get_run("run").files == [d / "a.parquet"]


# ---------------------------------------------------------------------------
# Union modes on get_all_features
# ---------------------------------------------------------------------------


class TestUnionModes:
    def test_get_all_features_with_by_name_default_fills_missing_columns_with_null(
        self, tmp_path, two_runs_mismatched_schemas
    ):
        """Verifies the default by_name union fills NULLs for columns absent in some runs."""
        p_a, p_b = two_runs_mismatched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)

        df = cat.get_all_features(["run_a", "run_b"]).df()
        assert "area" in df.columns
        assert "intensity_mean" in df.columns
        assert "sphericity" in df.columns
        assert "_run_id" in df.columns
        b_rows = df[df["_run_id"] == "run_b"]
        assert b_rows["intensity_mean"].isna().all()
        a_rows = df[df["_run_id"] == "run_a"]
        assert a_rows["sphericity"].isna().all()

    def test_get_all_features_with_intersect_keeps_only_common_columns(self, tmp_path, two_runs_mismatched_schemas):
        """Verifies intersect mode drops columns missing from any selected run."""
        p_a, p_b = two_runs_mismatched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)

        df = cat.get_all_features(["run_a", "run_b"], union_mode="intersect").df()
        assert "intensity_mean" not in df.columns
        assert "sphericity" not in df.columns
        assert "area" in df.columns
        assert "_run_id" in df.columns

    def test_get_all_features_with_all_mode_on_column_count_mismatch_raises_duckdb_error(self, tmp_path):
        """Verifies positional UNION ALL fails fast when schemas differ in column count."""
        df_a = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        df_b = pd.DataFrame({"a": [10], "b": [20], "c": [30]})
        p_a = _write_parquet_run(tmp_path / "run_a", df_a)
        p_b = _write_parquet_run(tmp_path / "run_b", df_b)
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)

        with pytest.raises(duckdb.Error):
            cat.get_all_features(["run_a", "run_b"], union_mode="all").df()

    def test_get_all_features_with_invalid_union_mode_raises_value_error(self, tmp_path, two_runs_matched_schemas):
        """Verifies get_all_features rejects an unknown union_mode string."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        with pytest.raises(ValueError):
            cat.get_all_features(["run_a"], union_mode="weird")  # type: ignore[arg-type]

    def test_get_all_features_intersect_with_no_common_columns_raises_actionable_error(self, tmp_path):
        """Verifies intersect's no-common-columns error includes run_ids and a by_name suggestion."""
        df_a = pd.DataFrame({"a": [1]})
        df_b = pd.DataFrame({"b": [2]})
        p_a = _write_parquet_run(tmp_path / "run_a", df_a)
        p_b = _write_parquet_run(tmp_path / "run_b", df_b)
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)
        with pytest.raises(ValueError) as exc_info:
            cat.get_all_features(["run_a", "run_b"], union_mode="intersect")
        msg = str(exc_info.value)
        assert "by_name" in msg
        assert "run_a" in msg and "run_b" in msg


# ---------------------------------------------------------------------------
# Training-set export
# ---------------------------------------------------------------------------


class TestTrainingSetExport:
    def test_export_training_set_by_tag_writes_parquet_with_run_id_column(self, tmp_path, two_runs_matched_schemas):
        """Verifies FeatureQuery.export_training_set produces parquet with _run_id from tagged runs."""
        p_a, p_b = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a, tags="ml")
        cat.register_run("run_b", p_b, tags="ml")
        q = FeatureQuery(cat)
        out = tmp_path / "out" / "train.parquet"
        res = q.export_training_set(out, tag="ml")
        assert isinstance(res, TrainingSetExportResult)
        assert res.output_path == out
        assert res.num_rows == 10
        df = pd.read_parquet(out)
        assert "_run_id" in df.columns
        assert set(df["_run_id"].unique()) == {"run_a", "run_b"}

    def test_export_training_set_by_run_ids_csv_writes_only_selected_runs(self, tmp_path, two_runs_matched_schemas):
        """Verifies CSV export by explicit run_ids restricts the pooled output to those runs."""
        p_a, p_b = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)
        q = FeatureQuery(cat)
        out = tmp_path / "train.csv"
        res = q.export_training_set(out, run_ids=["run_a"], format="csv")
        assert res.format == "csv"
        df = pd.read_csv(out)
        assert set(df["_run_id"].unique()) == {"run_a"}

    def test_export_training_set_with_unknown_tag_raises_value_error(self, tmp_path, two_runs_matched_schemas):
        """Verifies export with a tag that has no associated runs raises ValueError."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        q = FeatureQuery(cat)
        with pytest.raises(ValueError):
            q.export_training_set(tmp_path / "x.parquet", tag="missing")

    def test_export_training_set_with_invalid_format_raises_value_error(self, tmp_path, two_runs_matched_schemas):
        """Verifies export rejects formats other than parquet/csv."""
        p_a, _ = two_runs_matched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a, tags="t")
        q = FeatureQuery(cat)
        with pytest.raises(ValueError):
            q.export_training_set(tmp_path / "x.h5", tag="t", format="hdf5")  # type: ignore[arg-type]

    def test_export_training_set_with_drop_na_removes_rows_with_null(self, tmp_path, two_runs_mismatched_schemas):
        """Verifies drop_na=True drops every row carrying at least one NaN from the by_name union."""
        p_a, p_b = two_runs_mismatched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a, tags="ml")
        cat.register_run("run_b", p_b, tags="ml")
        q = FeatureQuery(cat)
        out = tmp_path / "train.parquet"
        res = q.export_training_set(out, tag="ml", drop_na=True)
        assert res.num_rows == 0

    def test_export_training_set_with_no_selector_raises_value_error(self, tmp_path):
        """Verifies export_training_set requires either run_ids or tag."""
        cat = FeatureCatalog(tmp_path / "cat")
        q = FeatureQuery(cat)
        with pytest.raises(ValueError):
            q.export_training_set(tmp_path / "x.parquet")


# ---------------------------------------------------------------------------
# Auto-register hook
# ---------------------------------------------------------------------------


class TestAutoRegister:
    def _build_request_result(self, tmp_path: Path, success: bool = True):
        from types import SimpleNamespace

        features_dir = _write_parquet_run(
            tmp_path / "out" / "features",
            pd.DataFrame({"object_id": [1], "area": [10.0]}),
        )
        request = SimpleNamespace(
            run_id="auto_run",
            analysis_id="exp_001",
            output_dir=tmp_path / "out",
            channels=[0, 1],
        )
        result = SimpleNamespace(
            success=success,
            features_path=features_dir,
            manifest_path=None,
        )
        return request, result

    def test_auto_register_features_when_result_success_registers_run(self, tmp_path, monkeypatch):
        """Verifies _auto_register_features writes a successful run into the global catalog."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        request, result = self._build_request_result(tmp_path)

        from bfs2.api import _auto_register_features

        info = _auto_register_features(request, result, None)
        assert info is not None
        assert info.run_id == "auto_run"

        cat = FeatureCatalog.from_global()
        assert cat.get_run("auto_run") is not None

    def test_auto_register_features_with_single_file_result_queries_only_that_file(self, tmp_path, monkeypatch):
        """Verifies a parquet-file FeatureResult registers that file, not every parquet beside it."""
        from types import SimpleNamespace

        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        features_dir = tmp_path / "out" / "features"
        features_dir.mkdir(parents=True)
        named = features_dir / "Raw_Crop_features.parquet"
        pd.DataFrame({"object_id": [1, 2], "area": [10.0, 20.0]}).to_parquet(named, index=False)
        pd.DataFrame({"object_id": [3, 4], "area": [30.0, 40.0]}).to_parquet(
            features_dir / "Denoised_Crop_features.parquet", index=False
        )

        request = SimpleNamespace(
            run_id="single_file_run",
            analysis_id="exp_001",
            output_dir=tmp_path / "out",
            channels=[0],
        )
        result = SimpleNamespace(success=True, features_path=named, manifest_path=None)

        from bfs2.api import _auto_register_features

        info = _auto_register_features(request, result, None)
        assert info is not None
        assert info.num_files == 1
        assert info.files == [named]
        assert info.path == features_dir

        df = FeatureQuery(FeatureCatalog.from_global()).filter_features("single_file_run").to_dataframe()
        assert sorted(df["object_id"].tolist()) == [1, 2]
        assert df["area"].sum() == 30.0

    def test_auto_register_features_skips_a_run_that_wrote_no_rows(self, tmp_path, monkeypatch):
        """An earlier run's Parquet table in features/ must not be registered under a run that wrote nothing."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        request, result = self._build_request_result(tmp_path)
        result.num_objects = 0
        from bfs2.api import _auto_register_features

        assert _auto_register_features(request, result, None) is None
        assert FeatureCatalog.from_global().get_run("auto_run") is None

    def test_auto_register_features_when_result_failed_skips_and_returns_none(self, tmp_path, monkeypatch):
        """Verifies the hook is a no-op when result.success is False."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        request, result = self._build_request_result(tmp_path, success=False)
        from bfs2.api import _auto_register_features

        assert _auto_register_features(request, result, None) is None

    def test_auto_register_features_when_duckdb_missing_returns_none(self, tmp_path, monkeypatch):
        """Verifies the hook is a no-op when DuckDB is not installed."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        request, result = self._build_request_result(tmp_path)
        from bfs2.api import _auto_register_features

        with patch("bfs2.analytics.catalog.HAS_DUCKDB", False):
            assert _auto_register_features(request, result, None) is None

    def test_auto_register_features_when_register_raises_swallows_and_returns_none(self, tmp_path, monkeypatch):
        """Verifies registration failures don't propagate out of _auto_register_features."""
        monkeypatch.setenv(ENV_CATALOG_DIR, str(tmp_path / "cat"))
        request, result = self._build_request_result(tmp_path)
        from bfs2.api import _auto_register_features

        with patch(
            "bfs2.analytics.catalog.FeatureCatalog.register_run",
            side_effect=RuntimeError("boom"),
        ):
            assert _auto_register_features(request, result, None) is None


# ---------------------------------------------------------------------------
# Classification pooling helper
# ---------------------------------------------------------------------------


class TestClassificationPooling:
    def test_safe_multiselect_default_when_stale_values_present_filters_to_valid(self):
        """Verifies safe_multiselect_default drops entries not in options and preserves order."""
        from bfs2.ui.streamlit_app._analytics_pool import safe_multiselect_default

        assert safe_multiselect_default(["a", "b"], ["a", "c"]) == ["a"]
        assert safe_multiselect_default(["a", "b"], None) == []
        assert safe_multiselect_default(["a", "b"], []) == []
        assert safe_multiselect_default(["x", "y", "z"], ["z", "x"]) == ["z", "x"]

    def test_load_pooled_features_with_mismatched_schemas_returns_union_dataframe(
        self, tmp_path, two_runs_mismatched_schemas
    ):
        """Verifies load_pooled_features returns a DataFrame with _run_id and the union of columns."""
        from bfs2.ui.streamlit_app._analytics_pool import load_pooled_features

        p_a, p_b = two_runs_mismatched_schemas
        cat = FeatureCatalog(tmp_path / "cat")
        cat.register_run("run_a", p_a)
        cat.register_run("run_b", p_b)
        df = load_pooled_features(cat, ["run_a", "run_b"], union_mode="by_name")
        assert "_run_id" in df.columns
        assert set(df.columns) >= {"area", "intensity_mean", "sphericity"}

    def test_open_global_catalog_when_duckdb_missing_returns_actionable_error(self, monkeypatch):
        """Verifies open_global_catalog yields a None catalog and an actionable error string."""
        from bfs2.ui.streamlit_app import _analytics_pool

        with patch("bfs2.analytics.catalog.HAS_DUCKDB", False):
            catalog, err = _analytics_pool.open_global_catalog()
        assert catalog is None
        assert "DuckDB not installed" in err
