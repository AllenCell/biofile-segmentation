"""Tests for the atomic checkpoint system."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.utils.checkpoint import (
    checkpoint_summary,
    clear_checkpoints,
    has_checkpoint,
    read_checkpoint,
    remove_checkpoint,
    write_checkpoint,
)


@pytest.mark.unit
class TestWriteCheckpoint:
    """Test atomic checkpoint writing."""

    def test_write_creates_file(self, tmp_path: Path):
        cp = write_checkpoint(tmp_path, "segment", "file_001")
        assert cp.exists()
        assert cp.name == "file_001.done"

    def test_write_creates_directory_structure(self, tmp_path: Path):
        write_checkpoint(tmp_path, "preprocess", "img")
        assert (tmp_path / ".checkpoints" / "preprocess").is_dir()

    def test_write_valid_json(self, tmp_path: Path):
        cp = write_checkpoint(tmp_path, "segment", "file_001", duration_seconds=12.5)
        with open(cp) as f:
            data = json.load(f)
        assert data["success"] is True
        assert data["stage"] == "segment"
        assert data["file_stem"] == "file_001"
        assert data["duration_seconds"] == 12.5
        assert "completed_at" in data

    def test_write_with_config_hash(self, tmp_path: Path):
        cp = write_checkpoint(tmp_path, "segment", "file_001", config_hash="abc123")
        with open(cp) as f:
            data = json.load(f)
        assert data["config_hash"] == "abc123"

    def test_write_with_extra_metadata(self, tmp_path: Path):
        cp = write_checkpoint(tmp_path, "segment", "f", extra={"objects": 42})
        with open(cp) as f:
            data = json.load(f)
        assert data["objects"] == 42

    def test_overwrite_existing_checkpoint(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "f", duration_seconds=1.0)
        write_checkpoint(tmp_path, "segment", "f", duration_seconds=2.0)
        with open(tmp_path / ".checkpoints" / "segment" / "f.done") as f:
            data = json.load(f)
        assert data["duration_seconds"] == 2.0


@pytest.mark.unit
class TestHasCheckpoint:
    """Test checkpoint existence checking."""

    def test_no_checkpoint(self, tmp_path: Path):
        assert has_checkpoint(tmp_path, "segment", "file_001") is False

    def test_valid_checkpoint(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "file_001")
        assert has_checkpoint(tmp_path, "segment", "file_001") is True

    def test_different_stage_not_found(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "file_001")
        assert has_checkpoint(tmp_path, "preprocess", "file_001") is False

    def test_different_file_not_found(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "file_001")
        assert has_checkpoint(tmp_path, "segment", "file_002") is False

    def test_corrupt_checkpoint_rejected(self, tmp_path: Path):
        """A truncated/corrupt .done file should not count as valid."""
        cp_dir = tmp_path / ".checkpoints" / "segment"
        cp_dir.mkdir(parents=True)
        (cp_dir / "file_001.done").write_text("not valid json{{{")
        assert has_checkpoint(tmp_path, "segment", "file_001") is False

    def test_checkpoint_without_success_field_rejected(self, tmp_path: Path):
        """A .done file missing success:true should not count."""
        cp_dir = tmp_path / ".checkpoints" / "segment"
        cp_dir.mkdir(parents=True)
        (cp_dir / "file_001.done").write_text('{"stage": "segment"}')
        assert has_checkpoint(tmp_path, "segment", "file_001") is False


@pytest.mark.unit
class TestReadCheckpoint:
    """Test checkpoint reading."""

    def test_read_existing(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "f", config_hash="abc")
        data = read_checkpoint(tmp_path, "segment", "f")
        assert data is not None
        assert data["config_hash"] == "abc"

    def test_read_missing(self, tmp_path: Path):
        assert read_checkpoint(tmp_path, "segment", "f") is None


@pytest.mark.unit
class TestClearCheckpoints:
    """Test checkpoint clearing."""

    def test_clear_specific_stage(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "f1")
        write_checkpoint(tmp_path, "segment", "f2")
        write_checkpoint(tmp_path, "track", "f1")

        count = clear_checkpoints(tmp_path, stage="segment")
        assert count == 2
        assert not has_checkpoint(tmp_path, "segment", "f1")
        assert has_checkpoint(tmp_path, "track", "f1")

    def test_clear_all_stages(self, tmp_path: Path):
        write_checkpoint(tmp_path, "segment", "f1")
        write_checkpoint(tmp_path, "track", "f1")
        write_checkpoint(tmp_path, "features", "f1")

        count = clear_checkpoints(tmp_path)
        assert count == 3
        assert not has_checkpoint(tmp_path, "segment", "f1")
        assert not has_checkpoint(tmp_path, "track", "f1")

    def test_clear_empty_dir(self, tmp_path: Path):
        assert clear_checkpoints(tmp_path) == 0


@pytest.mark.unit
class TestCheckpointSummary:
    """Test checkpoint summary reporting."""

    def test_empty_summary(self, tmp_path: Path):
        assert checkpoint_summary(tmp_path) == {}

    def test_summary_counts(self, tmp_path: Path):
        write_checkpoint(tmp_path, "preprocess", "f1")
        write_checkpoint(tmp_path, "preprocess", "f2")
        write_checkpoint(tmp_path, "preprocess", "f3")
        write_checkpoint(tmp_path, "segment", "f1")

        summary = checkpoint_summary(tmp_path)
        assert summary == {"preprocess": 3, "segment": 1}

    def test_summary_sorted(self, tmp_path: Path):
        write_checkpoint(tmp_path, "track", "f1")
        write_checkpoint(tmp_path, "preprocess", "f1")
        write_checkpoint(tmp_path, "segment", "f1")

        summary = checkpoint_summary(tmp_path)
        stages = list(summary.keys())
        assert stages == sorted(stages)


@pytest.mark.unit
class TestConfigHashStaleness:
    """A checkpoint recorded under different parameters must not skip the stage.

    Without this, a stage that once completed was skipped on every re-run no matter
    what the CSV now said, and the only recovery was deleting .checkpoints/ by hand.
    """

    def test_matching_hash_is_honoured(self, tmp_path: Path):
        write_checkpoint(tmp_path, "track", "f1", config_hash="abc123")
        assert has_checkpoint(tmp_path, "track", "f1", config_hash="abc123") is True

    def test_changed_hash_is_stale(self, tmp_path: Path):
        write_checkpoint(tmp_path, "track", "f1", config_hash="abc123")
        assert has_checkpoint(tmp_path, "track", "f1", config_hash="def456") is False

    def test_legacy_checkpoint_without_hash_still_resumes(self, tmp_path: Path):
        """Upgrading must not invalidate an in-flight resume."""
        write_checkpoint(tmp_path, "track", "f1")
        assert has_checkpoint(tmp_path, "track", "f1", config_hash="abc123") is True

    def test_caller_without_a_hash_ignores_the_recorded_one(self, tmp_path: Path):
        write_checkpoint(tmp_path, "track", "f1", config_hash="abc123")
        assert has_checkpoint(tmp_path, "track", "f1") is True


@pytest.mark.unit
class TestRemoveCheckpoint:
    """Removing one marker leaves its siblings alone."""

    def test_remove_existing(self, tmp_path: Path):
        write_checkpoint(tmp_path, "features", "f1", config_hash="abc")
        write_checkpoint(tmp_path, "features", "f2", config_hash="abc")
        write_checkpoint(tmp_path, "track", "f1", config_hash="abc")

        assert remove_checkpoint(tmp_path, "features", "f1") is True
        assert not has_checkpoint(tmp_path, "features", "f1")
        assert has_checkpoint(tmp_path, "features", "f2")
        assert has_checkpoint(tmp_path, "track", "f1")

    def test_remove_missing(self, tmp_path: Path):
        assert remove_checkpoint(tmp_path, "features", "f1") is False
