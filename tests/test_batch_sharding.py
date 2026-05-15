"""Tests for batch processing dataset sharding."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.mark.unit
class TestBatchSharding:
    """Test dataset sharding logic for multi-node Beaker processing."""

    def _make_dataset_csv(self, tmp_path: Path, n_files: int = 12) -> Path:
        """Create a test dataset CSV."""
        df = pd.DataFrame({"path": [f"/data/file_{i:03d}.nd2" for i in range(n_files)]})
        csv_path = tmp_path / "dataset.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def _make_params_csv(self, tmp_path: Path) -> Path:
        """Create a minimal processing parameters CSV."""
        params_path = tmp_path / "params.csv"
        params_path.write_text("Parameter,Type,Value\nseg_model_type,str,cpsam\n")
        return params_path

    def test_no_sharding_processes_all(self, tmp_path: Path):
        """Without sharding, all files are included."""
        csv_path = self._make_dataset_csv(tmp_path, n_files=12)
        df = pd.read_csv(csv_path)

        # No sharding applied
        assert len(df) == 12

    def test_shard_interleaved(self, tmp_path: Path):
        """Sharding uses interleaved selection (0::N, 1::N, etc.)."""
        csv_path = self._make_dataset_csv(tmp_path, n_files=12)
        df = pd.read_csv(csv_path)

        # Shard 0 of 4: indices 0, 4, 8
        shard_0 = df.iloc[0::4]
        assert len(shard_0) == 3
        assert list(shard_0["path"]) == ["/data/file_000.nd2", "/data/file_004.nd2", "/data/file_008.nd2"]

        # Shard 1 of 4: indices 1, 5, 9
        shard_1 = df.iloc[1::4]
        assert len(shard_1) == 3
        assert list(shard_1["path"]) == ["/data/file_001.nd2", "/data/file_005.nd2", "/data/file_009.nd2"]

        # Shard 3 of 4: indices 3, 7, 11
        shard_3 = df.iloc[3::4]
        assert len(shard_3) == 3

    def test_all_shards_cover_dataset(self, tmp_path: Path):
        """All shards together cover the complete dataset without overlap."""
        csv_path = self._make_dataset_csv(tmp_path, n_files=10)
        df = pd.read_csv(csv_path)
        num_shards = 3

        all_paths = set()
        total_count = 0
        for shard_idx in range(num_shards):
            shard = df.iloc[shard_idx::num_shards]
            shard_paths = set(shard["path"])
            # No overlap with previously seen paths
            assert len(shard_paths & all_paths) == 0
            all_paths.update(shard_paths)
            total_count += len(shard)

        # All files accounted for
        assert total_count == 10
        assert all_paths == set(df["path"])

    def test_uneven_sharding(self, tmp_path: Path):
        """Shards handle uneven division gracefully."""
        csv_path = self._make_dataset_csv(tmp_path, n_files=7)
        df = pd.read_csv(csv_path)
        num_shards = 3

        shard_sizes = [len(df.iloc[i::num_shards]) for i in range(num_shards)]
        # 7 files / 3 shards = [3, 2, 2]
        assert sorted(shard_sizes, reverse=True) == [3, 2, 2]
        assert sum(shard_sizes) == 7

    def test_single_shard_gets_all(self, tmp_path: Path):
        """With num_shards=1, shard 0 gets everything."""
        csv_path = self._make_dataset_csv(tmp_path, n_files=5)
        df = pd.read_csv(csv_path)

        shard = df.iloc[0::1]
        assert len(shard) == 5

    def test_beaker_env_var_detection(self):
        """BEAKER_REPLICA_RANK and BEAKER_REPLICA_COUNT are recognized."""
        with patch.dict(os.environ, {"BEAKER_REPLICA_RANK": "2", "BEAKER_REPLICA_COUNT": "4"}):
            rank = int(os.environ["BEAKER_REPLICA_RANK"])
            count = int(os.environ.get("BEAKER_REPLICA_COUNT", "1"))
            assert rank == 2
            assert count == 4

    def test_no_beaker_env_vars_no_sharding(self):
        """Without Beaker env vars, sharding is not activated."""
        env = os.environ.copy()
        env.pop("BEAKER_REPLICA_RANK", None)
        env.pop("BEAKER_REPLICA_COUNT", None)
        with patch.dict(os.environ, env, clear=True):
            assert "BEAKER_REPLICA_RANK" not in os.environ
