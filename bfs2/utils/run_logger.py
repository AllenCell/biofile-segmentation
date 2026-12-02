"""
Run Logger for BFS2 Pipeline.

Tracks execution times per step and per file for progress estimation
and performance analysis. Saves logs to performance_reports/timing_run/ subfolder.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    """Current local time as an ISO-8601 string *with* its UTC offset.

    Provenance records were written with a bare ``datetime.now().isoformat()``,
    so every ``start_time``/``end_time`` in a run manifest was ambiguous: two
    manifests from machines in different zones (or either side of a DST shift)
    could not be ordered, and the durations derived from them silently absorbed
    the DST jump. ``.astimezone()`` attaches the offset while keeping the
    wall-clock reading the operator expects, so existing reports stay readable.
    """
    return datetime.now().astimezone().isoformat()


def _parse_iso_aware(value: str) -> datetime:
    """Parse an ISO timestamp, treating a naive one as local time.

    Manifests written before timestamps carried an offset (and any caller that
    still supplies ``datetime.now().isoformat()``) parse as naive; subtracting
    those from an offset-aware ``end_time`` raises ``TypeError``. Assume local
    time for the naive case, which is what those values actually were.

    Ambiguity policy for legacy naive values
    ---------------------------------------
    A naive local time inside a DST *fall-back* repeated hour maps to two valid
    UTC instants (e.g. ``2026-11-01T01:45:00`` occurs at both -04:00 and -05:00
    in America/New_York) and the record carries nothing to choose between them.
    This resolves to the **first** occurrence — ``fold=0``, the pre-transition
    offset, which is what plain ``datetime.astimezone()`` already picked — so
    the choice is stable, and warns. A duration derived from such a value is an
    **upper bound**, not an exact figure: the first occurrence is the earlier
    UTC instant, so the derived duration is too long by the DST shift whenever
    the run actually started after the clocks went back. The warning names both
    readings so a reader can tell which applies.

    Timestamps written by this module carry an offset and are never ambiguous.
    """
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        return parsed

    first = parsed.replace(fold=0).astimezone()
    second = parsed.replace(fold=1).astimezone()
    if first.utcoffset() != second.utcoffset():
        shift = abs(second - first)
        logger.warning(
            "Legacy run timestamp %s is ambiguous: it occurs twice locally, at %s and again at %s "
            "(a DST fall-back repeated hour), and the record has no offset to choose between them. "
            "Reading it as the first occurrence, so any duration derived from it is an UPPER BOUND "
            "and is %s too long if the run actually started after the clocks went back. "
            "Subtract %s in that case, or take the duration from a manifest written by a current "
            "BFS2 version (timestamps now carry a UTC offset).",
            value,
            first.isoformat(),
            second.isoformat(),
            shift,
            shift,
        )
    return first


def _find_project_root(output_dir: Path) -> Path:
    """Walk up from output_dir to find the project root.

    Checks for ``configs/`` subdir first (definitive marker), then for
    stage directories (``segmented/``, ``tracked/``, ``preprocessed/``)
    as siblings (heuristic).
    """
    _STAGE_DIRS = {"segmented", "tracked", "preprocessed", "features"}

    d = output_dir
    for _ in range(5):
        # Walking up an output dir on a Windows drive can reach the drive root
        # (e.g. /mnt/c, C:\), whose listing includes locked system files
        # (DumpStack.log.tmp, $RECYCLE.BIN) that raise PermissionError on stat.
        # Guard BOTH probes (configs/ and iterdir): an unreadable ancestor is
        # treated as "no marker here" so the walk keeps going instead of crashing.
        try:
            if (d / "configs").is_dir():
                return d
            children = {c.name for c in d.iterdir() if c.is_dir()} if d.is_dir() else set()
        except OSError:
            children = set()
        if children & _STAGE_DIRS:
            return d
        parent = d.parent
        if parent == d:
            break
        d = parent
    if output_dir.parent.name in _STAGE_DIRS:
        return output_dir.parent.parent
    return output_dir


@dataclass
class FileRunInfo:
    """Information about a single file's processing."""

    filename: str
    start_time: float = 0.0
    end_time: float = 0.0
    duration_seconds: float = 0.0
    status: str = "pending"  # pending, running, completed, failed
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def start(self):
        """Mark file processing as started."""
        self.start_time = time.time()
        self.status = "running"

    def complete(self, metadata: dict | None = None):
        """Mark file processing as completed."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.status = "completed"
        if metadata:
            self.metadata.update(metadata)

    def fail(self, error: str):
        """Mark file processing as failed."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.status = "failed"
        self.error_message = error


@dataclass
class StepRunInfo:
    """Information about a pipeline step's execution."""

    step_name: str
    start_time: float = 0.0
    end_time: float = 0.0
    duration_seconds: float = 0.0
    status: str = "pending"
    files_processed: int = 0
    files_failed: int = 0
    file_runs: list[FileRunInfo] = field(default_factory=list)
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def start(self):
        """Mark step as started."""
        self.start_time = time.time()
        self.status = "running"

    def complete(self, metadata: dict | None = None):
        """Mark step as completed."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.status = "completed"
        self.files_processed = sum(1 for f in self.file_runs if f.status == "completed")
        self.files_failed = sum(1 for f in self.file_runs if f.status == "failed")
        if metadata:
            self.metadata.update(metadata)

    def fail(self, error: str):
        """Mark step as failed."""
        self.end_time = time.time()
        self.duration_seconds = self.end_time - self.start_time
        self.status = "failed"
        self.error_message = error

    def add_file_run(self, filename: str) -> FileRunInfo:
        """Add a file run tracker."""
        file_run = FileRunInfo(filename=filename)
        self.file_runs.append(file_run)
        return file_run

    def get_average_file_time(self) -> float:
        """Get average processing time per file."""
        completed = [f for f in self.file_runs if f.status == "completed"]
        if not completed:
            return 0.0
        return sum(f.duration_seconds for f in completed) / len(completed)


@dataclass
class RunLog:
    """Complete log of a pipeline run."""

    run_id: str
    analysis_id: str
    start_time: str
    end_time: str | None = None
    total_duration_seconds: float = 0.0
    status: str = "running"
    steps: list[StepRunInfo] = field(default_factory=list)
    config_hash: str | None = None
    config_csv_path: str | None = None
    input_file: str | None = None
    output_dir: str | None = None
    error_message: str | None = None

    def add_step(self, step_name: str) -> StepRunInfo:
        """Add a step tracker."""
        step = StepRunInfo(step_name=step_name)
        self.steps.append(step)
        return step

    def get_step(self, step_name: str) -> StepRunInfo | None:
        """Get a step by name."""
        for step in self.steps:
            if step.step_name == step_name:
                return step
        return None

    def complete(self):
        """Mark run as completed."""
        self.end_time = _now_iso()
        start = _parse_iso_aware(self.start_time)
        end = _parse_iso_aware(self.end_time)
        self.total_duration_seconds = (end - start).total_seconds()
        self.status = "completed"

    def fail(self, error: str):
        """Mark run as failed."""
        self.end_time = _now_iso()
        start = _parse_iso_aware(self.start_time)
        end = _parse_iso_aware(self.end_time)
        self.total_duration_seconds = (end - start).total_seconds()
        self.status = "failed"
        self.error_message = error

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "run_id": self.run_id,
            "analysis_id": self.analysis_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration_seconds": self.total_duration_seconds,
            "status": self.status,
            "config_hash": self.config_hash,
            "config_csv_path": self.config_csv_path,
            "input_file": self.input_file,
            "output_dir": self.output_dir,
            "error_message": self.error_message,
            "steps": [
                {
                    "step_name": s.step_name,
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "duration_seconds": s.duration_seconds,
                    "status": s.status,
                    "files_processed": s.files_processed,
                    "files_failed": s.files_failed,
                    "average_file_time": s.get_average_file_time(),
                    "error_message": s.error_message,
                    "metadata": s.metadata,
                    "file_runs": [
                        {
                            "filename": f.filename,
                            "duration_seconds": f.duration_seconds,
                            "status": f.status,
                            "error_message": f.error_message,
                            "metadata": f.metadata,
                        }
                        for f in s.file_runs
                    ],
                }
                for s in self.steps
            ],
            "summary": self.get_summary(),
        }

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of the run."""
        return {
            "total_steps": len(self.steps),
            "completed_steps": sum(1 for s in self.steps if s.status == "completed"),
            "failed_steps": sum(1 for s in self.steps if s.status == "failed"),
            "total_files_processed": sum(s.files_processed for s in self.steps),
            "total_files_failed": sum(s.files_failed for s in self.steps),
            "step_times": {s.step_name: s.duration_seconds for s in self.steps},
        }


class RunLogger:
    """Singleton run logger for tracking pipeline execution."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._current_run: RunLog | None = None
        self._log_dir: Path | None = None
        self._op_lock = threading.Lock()

    def start_run(
        self,
        run_id: str,
        analysis_id: str,
        output_dir: Path,
        input_file: str | None = None,
        config_hash: str | None = None,
        config_csv_path: str | None = None,
    ) -> RunLog:
        """Start a new run log.

        Timing logs are written under
        ``{project_root}/performance_reports/timing_run/{scene_name}/``.
        Falls back to ``{output_dir}/performance_reports/...`` if
        config_csv_path is not available.
        """
        with self._op_lock:
            # Derive scene name from input_file (e.g. "filename_S0")
            scene_name = ""
            _tp_tag = ""
            if input_file:
                stem = Path(input_file).stem
                # Sanitize for Windows
                stem = re.sub(r'[<>:"|?*\\]', "_", stem)
                scene_match = re.match(r"(.+_S\d+)", stem)
                scene_name = scene_match.group(1) if scene_match else stem
                tp_match = re.search(r"_T(\d+)", stem)
                if tp_match:
                    _tp_tag = f"_T{tp_match.group(1)}"

            # Place performance_reports at the project root.
            if config_csv_path:
                csv_parent = Path(config_csv_path).parent
                project_root = csv_parent.parent if csv_parent.name == "configs" else csv_parent
                base = project_root / "performance_reports"
            else:
                base = _find_project_root(Path(output_dir)) / "performance_reports"
            self._log_dir = base / "timing_run"
            if scene_name:
                self._log_dir = self._log_dir / scene_name
            self._log_dir.mkdir(parents=True, exist_ok=True)

            # Store timepoint tag for use in _save_log filename
            self._tp_tag = _tp_tag

            self._current_run = RunLog(
                run_id=run_id,
                analysis_id=analysis_id,
                start_time=_now_iso(),
                input_file=input_file,
                output_dir=str(output_dir),
                config_hash=config_hash,
                config_csv_path=config_csv_path,
            )
            return self._current_run

    def get_current_run(self) -> RunLog | None:
        """Get the current run log."""
        return self._current_run

    def has_active_run(self) -> bool:
        """Check if there is an active run in progress."""
        return self._current_run is not None and self._current_run.status == "running"

    def start_step(self, step_name: str) -> StepRunInfo | None:
        """Start tracking a new step."""
        with self._op_lock:
            if self._current_run is None:
                return None
            step = self._current_run.add_step(step_name)
            step.start()
            self._save_log()  # Save progress
            return step

    def complete_step(self, step_name: str, metadata: dict | None = None):
        """Mark a step as completed."""
        with self._op_lock:
            if self._current_run is None:
                return
            step = self._current_run.get_step(step_name)
            if step:
                step.complete(metadata)
                self._save_log()

    def fail_step(self, step_name: str, error: str):
        """Mark a step as failed."""
        with self._op_lock:
            if self._current_run is None:
                return
            step = self._current_run.get_step(step_name)
            if step:
                step.fail(error)
                self._save_log()

    def start_file(self, step_name: str, filename: str) -> FileRunInfo | None:
        """Start tracking a file in a step."""
        with self._op_lock:
            if self._current_run is None:
                return None
            step = self._current_run.get_step(step_name)
            if step is None:
                return None
            file_run = step.add_file_run(filename)
            file_run.start()
            return file_run

    def complete_file(self, step_name: str, filename: str, metadata: dict | None = None):
        """Mark a file as completed."""
        with self._op_lock:
            if self._current_run is None:
                return
            step = self._current_run.get_step(step_name)
            if step is None:
                return
            for file_run in step.file_runs:
                if file_run.filename == filename:
                    file_run.complete(metadata)
                    break
            self._save_log()  # Save after each file

    def fail_file(self, step_name: str, filename: str, error: str):
        """Mark a file as failed."""
        with self._op_lock:
            if self._current_run is None:
                return
            step = self._current_run.get_step(step_name)
            if step is None:
                return
            for file_run in step.file_runs:
                if file_run.filename == filename:
                    file_run.fail(error)
                    break
            self._save_log()

    def complete_run(self):
        """Mark the run as completed and save final log."""
        with self._op_lock:
            if self._current_run is None:
                return
            self._current_run.complete()
            self._save_log()

    def fail_run(self, error: str):
        """Mark the run as failed and save final log."""
        with self._op_lock:
            if self._current_run is None:
                return
            self._current_run.fail(error)
            self._save_log()

    def _save_log(self):
        """Save the current log to disk."""
        if self._current_run is None or self._log_dir is None:
            return

        tp_tag = getattr(self, "_tp_tag", "")
        # Name the run's first step: timing_segmentation_T0001_run_*.json instead
        # of a folder of files that only differ by run id. The tag must not
        # change as later steps are added -- _save_log runs after every step,
        # and a moving name would leave a partial file per step behind.
        steps = self._current_run.steps
        stage_tag = f"_{steps[0].step_name}" if steps else ""
        log_file = self._log_dir / f"timing{stage_tag}{tp_tag}_{self._current_run.run_id}.json"
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_file, "w") as f:
                json.dump(self._current_run.to_dict(), f, indent=2)
        except Exception as e:
            logger.warning("Failed to save run log: path=%s error=%s", log_file, e)

    def get_estimated_time(self, step_name: str, num_files: int) -> float:
        """Estimate time for a step based on historical data."""
        if self._log_dir is None:
            return 0.0

        # Look at recent logs for average times
        try:
            log_files = sorted(self._log_dir.glob("timing_*.json"), reverse=True)[:10]
            times = []

            for log_file in log_files:
                with open(log_file) as f:
                    log_data = json.load(f)

                for step in log_data.get("steps", []):
                    if step["step_name"] == step_name and step["status"] == "completed":
                        avg_time = step.get("average_file_time", 0)
                        if avg_time > 0:
                            times.append(avg_time)

            if times:
                avg_per_file = sum(times) / len(times)
                return avg_per_file * num_files

        except Exception:
            pass

        return 0.0


# Global logger instance
run_logger = RunLogger()


def get_run_logger() -> RunLogger:
    """Get the global run logger instance."""
    return run_logger
