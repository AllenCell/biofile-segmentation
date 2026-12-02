"""
Tests for BFS2 Analytics Module.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_features_df():
    """Create a sample features DataFrame."""
    np.random.seed(42)
    n = 100

    return pd.DataFrame({
        "object_id": range(n),
        "timepoint": np.random.randint(0, 10, n),
        "track_id": np.random.randint(1, 20, n),
        "position": ["Pos0"] * n,
        "channel": ["DAPI"] * n,
        "centroid_x": np.random.uniform(0, 512, n),
        "centroid_y": np.random.uniform(0, 512, n),
        "centroid_z": np.random.uniform(0, 50, n),
        "area": np.random.uniform(100, 1000, n),
        "volume": np.random.uniform(500, 5000, n),
        "intensity_mean": np.random.uniform(50, 200, n),
        "intensity_std": np.random.uniform(10, 50, n),
    })


@pytest.fixture
def temp_project_dir(tmp_path, sample_features_df):
    """Create a temporary project with feature files."""
    features_dir = tmp_path / "features" / "run_001"
    features_dir.mkdir(parents=True)

    # Save as parquet
    sample_features_df.to_parquet(features_dir / "chunk_000000.parquet")

    # Create manifest
    manifest = {
        "format": "parquet",
        "total_rows": len(sample_features_df),
        "chunks": [{"columns": list(sample_features_df.columns)}],
    }
    with open(features_dir / "_manifest.json", "w") as f:
        json.dump(manifest, f)

    return tmp_path


class TestDatasetInfo:
    """Tests for DatasetInfo dataclass."""

    def test_dataset_info_creation(self):
        """Test DatasetInfo creation."""
        from datetime import datetime

        from bfs2.analytics.catalog import DatasetInfo

        info = DatasetInfo(
            run_id="test_run",
            path=Path("features/test_run"),
            created_at=datetime.now(),
            num_files=5,
            total_rows=1000,
        )

        assert info.run_id == "test_run"
        assert info.num_files == 5
        assert info.total_rows == 1000

    def test_dataset_info_to_dict(self):
        """Test DatasetInfo serialization."""
        from datetime import datetime

        from bfs2.analytics.catalog import DatasetInfo

        info = DatasetInfo(
            run_id="test_run",
            path=Path("features"),
            created_at=datetime(2024, 1, 1, 12, 0, 0),
            total_rows=500,
        )

        d = info.to_dict()
        assert d["run_id"] == "test_run"
        assert d["total_rows"] == 500

    def test_dataset_info_from_dict(self):
        """Test DatasetInfo deserialization."""
        from bfs2.analytics.catalog import DatasetInfo

        d = {
            "run_id": "test",
            "path": "features/test",
            "created_at": "2024-01-01T12:00:00",
            "num_files": 3,
            "total_rows": 100,
        }

        info = DatasetInfo.from_dict(d)
        assert info.run_id == "test"
        assert info.num_files == 3


class TestFeatureCatalog:
    """Tests for FeatureCatalog class."""

    def test_catalog_creation(self, tmp_path):
        """Test catalog creation."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog

        catalog = FeatureCatalog(tmp_path)
        assert catalog.project_dir == tmp_path

    def test_catalog_register_run(self, temp_project_dir):
        """Test registering a run."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog

        catalog = FeatureCatalog(temp_project_dir)
        features_dir = temp_project_dir / "features" / "run_001"

        info = catalog.register_run("run_001", features_dir)

        assert info.run_id == "run_001"
        assert info.num_files == 1

    def test_catalog_list_runs(self, temp_project_dir):
        """Test listing runs."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog

        catalog = FeatureCatalog(temp_project_dir)
        features_dir = temp_project_dir / "features" / "run_001"

        catalog.register_run("run_001", features_dir)

        runs = list(catalog.list_runs())
        assert len(runs) == 1
        assert runs[0].run_id == "run_001"

    def test_catalog_get_summary(self, temp_project_dir):
        """Test getting catalog summary."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog

        catalog = FeatureCatalog(temp_project_dir)
        features_dir = temp_project_dir / "features" / "run_001"

        catalog.register_run("run_001", features_dir)

        summary = catalog.get_summary()
        assert summary["num_runs"] == 1

    @pytest.mark.unit
    def test_catalog_register_run_with_single_file_queries_only_that_file(self, tmp_path):
        """Test that registering one parquet file ignores its neighbors in the same directory."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        features_dir = tmp_path / "features"
        features_dir.mkdir()
        pd.DataFrame({"object_id": [1, 2], "signal_a": [1.0, 2.0]}).to_parquet(features_dir / "a.parquet", index=False)
        pd.DataFrame({"object_id": [1, 2], "signal_b": [3.0, 4.0], "extra": ["x", "y"]}).to_parquet(
            features_dir / "b.parquet", index=False
        )

        catalog = FeatureCatalog(tmp_path / "catalog")
        info = catalog.register_run("a_only", features_dir / "a.parquet")
        df = FeatureQuery(catalog).filter_features("a_only").to_dataframe()

        assert info.num_files == 1
        assert sorted(df.columns) == ["object_id", "signal_a"]
        assert df["signal_a"].tolist() == [1.0, 2.0]

    @pytest.mark.unit
    def test_catalog_register_run_with_single_file_excludes_same_schema_neighbor(self, tmp_path):
        """Test that a same-schema neighbor is excluded instead of silently pooled into the run."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        features_dir = tmp_path / "features"
        features_dir.mkdir()
        pd.DataFrame({"object_id": [1, 2], "area": [10.0, 20.0]}).to_parquet(features_dir / "a.parquet", index=False)
        pd.DataFrame({"object_id": [3, 4], "area": [30.0, 40.0]}).to_parquet(features_dir / "b.parquet", index=False)

        catalog = FeatureCatalog(tmp_path / "catalog")
        catalog.register_run("a_only", features_dir / "a.parquet")
        df = FeatureQuery(catalog).filter_features("a_only").to_dataframe()

        assert len(df) == 2
        assert sorted(df["object_id"].tolist()) == [1, 2]
        assert df["area"].sum() == 30.0

    @pytest.mark.unit
    def test_catalog_register_run_with_single_file_keeps_scope_after_reopen(self, tmp_path):
        """Test that a single-file registration stays scoped when the catalog is reloaded."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        features_dir = tmp_path / "features"
        features_dir.mkdir()
        pd.DataFrame({"object_id": [1, 2], "signal_a": [1.0, 2.0]}).to_parquet(features_dir / "a.parquet", index=False)
        pd.DataFrame({"object_id": [1, 2], "signal_b": [3.0, 4.0]}).to_parquet(features_dir / "b.parquet", index=False)

        catalog = FeatureCatalog(tmp_path / "catalog")
        catalog.register_run("a_only", features_dir / "a.parquet")
        catalog.close()

        reopened = FeatureCatalog(tmp_path / "catalog")
        assert reopened.get_run("a_only").files == [features_dir / "a.parquet"]
        df = FeatureQuery(reopened).filter_features("a_only").to_dataframe()
        assert sorted(df.columns) == ["object_id", "signal_a"]

    @pytest.mark.unit
    def test_catalog_register_run_with_directory_includes_every_chunk(self, tmp_path):
        """Test that a directory registration still queries all chunks, including later ones."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        features_dir = tmp_path / "features"
        features_dir.mkdir()
        for i in range(3):
            pd.DataFrame({"object_id": [i], "signal_a": [float(i)]}).to_parquet(
                features_dir / f"chunk_{i:06d}.parquet", index=False
            )

        catalog = FeatureCatalog(tmp_path / "catalog")
        info = catalog.register_run("chunked", features_dir)
        assert info.num_files == 3
        assert info.files == []
        assert len(FeatureQuery(catalog).filter_features("chunked").to_dataframe()) == 3
        catalog.close()

        pd.DataFrame({"object_id": [3], "signal_a": [3.0]}).to_parquet(
            features_dir / "chunk_000003.parquet", index=False
        )
        reopened = FeatureCatalog(tmp_path / "catalog")
        assert len(FeatureQuery(reopened).filter_features("chunked").to_dataframe()) == 4


class TestFeatureQuery:
    """Tests for FeatureQuery class."""

    def test_query_creation(self, temp_project_dir):
        """Test query interface creation."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        catalog = FeatureCatalog(temp_project_dir)
        query = FeatureQuery(catalog)

        assert query.catalog == catalog

    def test_filter_features(self, temp_project_dir):
        """Test filtering features."""
        pytest.importorskip("duckdb")
        from bfs2.analytics import FeatureCatalog, FeatureQuery

        catalog = FeatureCatalog(temp_project_dir)
        features_dir = temp_project_dir / "features" / "run_001"
        catalog.register_run("run_001", features_dir)

        query = FeatureQuery(catalog)
        result = query.filter_features(
            "run_001",
            where="area > 500",
            limit=10,
        )

        df = result.to_dataframe()
        assert len(df) <= 10


class TestQueryResult:
    """Tests for QueryResult dataclass."""

    def test_query_result_creation(self):
        """Test QueryResult creation."""
        from bfs2.analytics.query import QueryResult

        df = pd.DataFrame({"a": [1, 2, 3]})
        result = QueryResult(
            data=df,
            sql="SELECT * FROM test",
            columns=["a"],
            row_count=3,
        )

        assert result.row_count == 3
        assert result.sql == "SELECT * FROM test"

    def test_query_result_to_dict(self):
        """Test QueryResult serialization."""
        from bfs2.analytics.query import QueryResult

        result = QueryResult(
            data=None,
            sql="SELECT 1",
            columns=["one"],
            row_count=1,
            execution_time_ms=5.0,
        )

        d = result.to_dict()
        assert d["row_count"] == 1
        assert d["execution_time_ms"] == 5.0
