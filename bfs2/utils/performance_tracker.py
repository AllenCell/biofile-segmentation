"""
Performance Tracking for BFS2.

This module provides centralized performance metrics collection and export.
It tracks operation durations, memory usage, and custom metadata.

Usage:
    from bfs2.utils.performance_tracker import PerformanceTracker, PerformanceEvent

    tracker = PerformanceTracker()
    tracker.record(PerformanceEvent(
        operation="segmentation",
        duration_s=45.2,
        metadata={"num_objects": 150}
    ))
    tracker.save_summary(Path("project/logs"))
"""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "PerformanceEvent",
    "PerformanceTracker",
    "get_tracker",
]


@dataclass
class PerformanceEvent:
    """Single performance measurement event."""

    operation: str
    duration_s: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    start_time: str = ""
    end_time: str = ""
    scene: str = ""
    timepoint: str = ""
    success: bool = True
    memory_mb: float | None = None
    gpu_memory_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "timestamp": self.timestamp,
            "scene": self.scene,
            "timepoint": self.timepoint,
            "operation": self.operation,
            "success": self.success,
            "duration_s": round(self.duration_s, 4),
            "start_time": self.start_time,
            "end_time": self.end_time,
        }
        if self.memory_mb is not None:
            result["memory_mb"] = round(self.memory_mb, 2)
        if self.gpu_memory_mb is not None:
            result["gpu_memory_mb"] = round(self.gpu_memory_mb, 2)
        if self.metadata:
            result["metadata"] = json.dumps(self.metadata, default=str)
        return result


class PerformanceTracker:
    """
    Thread-safe singleton for collecting performance metrics.

    This class follows the singleton pattern to ensure all performance
    data is collected in a single location regardless of where in the
    code the measurements are made.
    """

    _instance: PerformanceTracker | None = None
    _lock = threading.Lock()

    # Declared here rather than inline in __new__: an annotation is only allowed
    # on `self.x`, not on `instance.x`, so the inline forms were rejected and the
    # instance state went undeclared.
    _events: list[PerformanceEvent]
    _events_lock: threading.Lock
    _start_time: str | None
    _run_id: str

    def __new__(cls) -> PerformanceTracker:
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._events = []
                instance._events_lock = threading.Lock()
                instance._start_time = None
                instance._run_id = ""
                cls._instance = instance
            return cls._instance

    def start_run(self, run_id: str = "") -> None:
        """
        Mark the start of a new run.

        Args:
            run_id: Identifier for this run
        """
        self._start_time = datetime.now().isoformat()
        self._run_id = run_id

    def record(self, event: PerformanceEvent) -> None:
        """
        Record a performance event.

        Args:
            event: PerformanceEvent to record
        """
        with self._events_lock:
            self._events.append(event)

    def record_simple(
        self,
        operation: str,
        duration_s: float,
        **metadata: Any,
    ) -> None:
        """
        Convenience method to record a simple event.

        Args:
            operation: Name of the operation
            duration_s: Duration in seconds
            **metadata: Additional metadata
        """
        event = PerformanceEvent(
            operation=operation,
            duration_s=duration_s,
            metadata=metadata,
        )
        self.record(event)

    def get_events(self) -> list[PerformanceEvent]:
        """
        Get all recorded events.

        Returns:
            List of PerformanceEvent objects
        """
        with self._events_lock:
            return list(self._events)

    def get_summary(self) -> dict[str, Any]:
        """
        Get summary statistics for all recorded events.

        Returns:
            Dictionary with summary statistics
        """
        with self._events_lock:
            if not self._events:
                return {"total_events": 0, "total_duration_s": 0}

            total_duration = sum(e.duration_s for e in self._events)
            operations: dict[str, dict[str, Any]] = {}

            for event in self._events:
                op = event.operation
                if op not in operations:
                    operations[op] = {"count": 0, "total_s": 0, "durations": []}
                operations[op]["count"] += 1
                operations[op]["total_s"] += event.duration_s
                operations[op]["durations"].append(event.duration_s)

            # Calculate stats per operation
            for _op, stats in operations.items():
                durations: list[float] = stats.pop("durations")
                stats["avg_s"] = round(stats["total_s"] / stats["count"], 4)
                stats["min_s"] = round(min(durations), 4)
                stats["max_s"] = round(max(durations), 4)
                stats["total_s"] = round(stats["total_s"], 4)

            return {
                "run_id": self._run_id,
                "start_time": self._start_time,
                "end_time": datetime.now().isoformat(),
                "total_events": len(self._events),
                "total_duration_s": round(total_duration, 4),
                "operations": operations,
            }

    def save_summary(self, output_dir: Path) -> Path:
        """
        Export performance metrics to CSV and JSON.

        Args:
            output_dir: Directory to write output files

        Returns:
            Path to the CSV file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save CSV with individual events
        csv_path = output_dir / f"performance_metrics_{timestamp}.csv"
        with self._events_lock:
            if self._events:
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    fieldnames = [
                        "timestamp",
                        "scene",
                        "timepoint",
                        "operation",
                        "success",
                        "duration_s",
                        "start_time",
                        "end_time",
                        "memory_mb",
                        "gpu_memory_mb",
                        "metadata",
                    ]
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for event in self._events:
                        row = event.to_dict()
                        # Ensure all fields exist
                        for fieldname in fieldnames:
                            if fieldname not in row:
                                row[fieldname] = ""
                        writer.writerow(row)

        # Save JSON summary
        json_path = output_dir / f"performance_summary_{timestamp}.json"
        summary = self.get_summary()
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        return csv_path

    def clear(self) -> None:
        """Clear all recorded events."""
        with self._events_lock:
            self._events.clear()
            self._start_time = None
            self._run_id = ""

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (for testing)."""
        with cls._lock:
            cls._instance = None


def get_tracker() -> PerformanceTracker:
    """
    Get the global PerformanceTracker instance.

    Returns:
        PerformanceTracker singleton
    """
    return PerformanceTracker()
