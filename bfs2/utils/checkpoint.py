"""Atomic checkpoint system for preemption-safe batch processing.

When running on preemptible clusters (Beaker low-priority, Slurm, etc.),
jobs can be killed and restarted at any time.  This module provides
atomic per-file-per-stage completion markers so that restarted jobs
resume exactly where they left off.

Checkpoint layout::

    {output_dir}/.checkpoints/
        preprocess/
            file_001.done    # JSON: timestamp, config_hash, duration
            file_002.done
        segment/
            file_001.done
        features/
        track/

Each ``.done`` file is written atomically (tempfile → os.replace) so a
crash during the write can never leave a corrupt marker.  On restart the
batch loop calls ``has_checkpoint()`` for each (file, stage) pair and
skips any that are already done.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def _checkpoint_dir(output_dir: str | Path, stage: str) -> Path:
    """Return the checkpoint directory for a given stage."""
    return Path(output_dir) / ".checkpoints" / stage


def _checkpoint_path(output_dir: str | Path, stage: str, file_stem: str) -> Path:
    """Return the checkpoint file path for a specific file and stage."""
    return _checkpoint_dir(output_dir, stage) / f"{file_stem}.done"


def has_checkpoint(output_dir: str | Path, stage: str, file_stem: str, *, config_hash: str = "") -> bool:
    """Check if a file has a completion checkpoint for a stage.

    Args:
        output_dir: Base output directory for the batch run.
        stage: Pipeline stage name (preprocess, segment, etc.).
        file_stem: Input file stem (e.g. "image_001" from "image_001.nd2").
        config_hash: Hash of the parameters this run will use. When given, a marker
            recorded under a *different* hash is stale and reported as absent, so
            editing a parameter re-runs the stage instead of skipping it forever.
            A marker with no recorded hash predates this check and is still honoured,
            so an in-flight resume is never invalidated by upgrading.

    Returns:
        True if a valid, current .done marker exists for this file+stage.
    """
    cp = _checkpoint_path(output_dir, stage, file_stem)
    if not cp.exists():
        return False
    # Validate that the file contains valid JSON (not corrupt/truncated)
    try:
        with open(cp) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    if data.get("success", False) is not True:
        return False
    recorded = data.get("config_hash") or ""
    if config_hash and recorded and recorded != config_hash:
        return False
    return True


def write_checkpoint(
    output_dir: str | Path,
    stage: str,
    file_stem: str,
    *,
    config_hash: str = "",
    duration_seconds: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write an atomic completion checkpoint for a file+stage.

    The checkpoint is written to a temp file first, then atomically
    renamed to the final path.  This guarantees that a partially-written
    checkpoint (from a crash/kill) is never mistaken for a valid one.

    Args:
        output_dir: Base output directory for the batch run.
        stage: Pipeline stage name.
        file_stem: Input file stem.
        config_hash: Hash of the processing parameters (for staleness detection).
        duration_seconds: How long the stage took for this file.
        extra: Additional metadata to store in the checkpoint.

    Returns:
        Path to the written checkpoint file.
    """
    cp_dir = _checkpoint_dir(output_dir, stage)
    cp_dir.mkdir(parents=True, exist_ok=True)
    cp_path = _checkpoint_path(output_dir, stage, file_stem)

    checkpoint_data = {
        "success": True,
        "stage": stage,
        "file_stem": file_stem,
        "config_hash": config_hash,
        "duration_seconds": duration_seconds,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        checkpoint_data.update(extra)

    # Atomic write: temp file → os.replace()
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp", dir=str(cp_dir))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(checkpoint_data, f, indent=2)
        os.replace(tmp_path, str(cp_path))
    except Exception:
        # Clean up temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return cp_path


def remove_checkpoint(output_dir: str | Path, stage: str, file_stem: str) -> bool:
    """Remove one file+stage marker. Returns True if a marker was removed."""
    try:
        _checkpoint_path(output_dir, stage, file_stem).unlink()
    except FileNotFoundError:
        return False
    return True


def read_checkpoint(output_dir: str | Path, stage: str, file_stem: str) -> dict[str, Any] | None:
    """Read a checkpoint's metadata, or None if it doesn't exist/is invalid."""
    cp = _checkpoint_path(output_dir, stage, file_stem)
    try:
        with open(cp) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError, FileNotFoundError):
        return None


def clear_checkpoints(output_dir: str | Path, stage: str | None = None) -> int:
    """Remove checkpoint files. Returns the number of files removed.

    Args:
        output_dir: Base output directory.
        stage: If given, only clear checkpoints for this stage.
               If None, clear all stages.
    """
    base = Path(output_dir) / ".checkpoints"
    if not base.exists():
        return 0

    count = 0
    if stage:
        stage_dir = base / stage
        if stage_dir.exists():
            for f in stage_dir.glob("*.done"):
                f.unlink()
                count += 1
    else:
        for stage_dir in base.iterdir():
            if stage_dir.is_dir():
                for f in stage_dir.glob("*.done"):
                    f.unlink()
                    count += 1
    return count


def checkpoint_summary(output_dir: str | Path) -> dict[str, int]:
    """Return a dict of {stage: completed_count} from checkpoints.

    Useful for progress reporting on restart.
    """
    base = Path(output_dir) / ".checkpoints"
    if not base.exists():
        return {}

    summary: dict[str, int] = {}
    for stage_dir in sorted(base.iterdir()):
        if stage_dir.is_dir():
            count = sum(1 for f in stage_dir.glob("*.done"))
            if count > 0:
                summary[stage_dir.name] = count
    return summary
