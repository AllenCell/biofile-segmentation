"""Batch processing logging utility for tracking multi-file processing runs."""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class ProcessingRecord:
    """Record of a single file processing attempt."""

    filepath: str
    status: str  # "success", "failed", "skipped"
    step: str  # "denoise", "segment", "track", "features"
    timestamp: str
    error_message: Optional[str] = None
    output_dir: Optional[str] = None

    def to_dict(self):
        """Convert record to dictionary for CSV writing."""
        return {
            "filepath": self.filepath,
            "status": self.status,
            "step": self.step,
            "timestamp": self.timestamp,
            "error_message": self.error_message or "",
            "output_dir": self.output_dir or "",
        }


class BatchProcessingLogger:
    """
    Logger for tracking batch processing of multiple files.

    Keeps a running log of all files processed, their success/failure status,
    and generates summary reports and CSV logs.
    """

    def __init__(self, log_dir: str = "project/logs"):
        """
        Initialize the batch processing logger.

        Args:
            log_dir: Directory to save log files (default: "project/logs")
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique log filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"batch_processing_log_{timestamp}.csv"

        # In-memory records
        self.records: list[ProcessingRecord] = []

        # Statistics
        self.total_files = 0
        self.successful = 0
        self.failed = 0
        self.skipped = 0

    def add_record(
        self,
        filepath: str,
        status: str,
        step: str,
        error_message: Optional[str] = None,
        output_dir: Optional[str] = None,
    ):
        """
        Add a processing record to the log.

        Args:
            filepath: Path to the file being processed
            status: Processing status ("success", "failed", "skipped")
            step: Processing step ("denoise", "segment", "track", "features")
            error_message: Error message if failed (optional)
            output_dir: Output directory where results were saved (optional)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        record = ProcessingRecord(
            filepath=filepath,
            status=status,
            step=step,
            timestamp=timestamp,
            error_message=error_message,
            output_dir=output_dir,
        )

        self.records.append(record)

        # Update statistics
        self.total_files += 1
        if status == "success":
            self.successful += 1
        elif status == "failed":
            self.failed += 1
        elif status == "skipped":
            self.skipped += 1

    def save_to_csv(self):
        """Save all records to CSV file."""
        if not self.records:
            return

        fieldnames = ["filepath", "status", "step", "timestamp", "error_message", "output_dir"]

        with open(self.log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.records:
                writer.writerow(record.to_dict())

    def get_summary(self) -> str:
        """
        Generate a text summary of the batch processing run.

        Returns:
            Formatted summary string
        """
        summary_lines = [
            "=" * 60,
            "BATCH PROCESSING SUMMARY",
            "=" * 60,
            f"Total Files Processed: {self.total_files}",
            f"Successful: {self.successful} ({self._percentage(self.successful)}%)",
            f"Failed: {self.failed} ({self._percentage(self.failed)}%)",
            f"Skipped: {self.skipped} ({self._percentage(self.skipped)}%)",
            "",
            f"Log saved to: {self.log_file}",
            "=" * 60,
        ]

        if self.failed > 0:
            summary_lines.append("\nFailed Files:")
            summary_lines.append("-" * 60)
            for record in self.records:
                if record.status == "failed":
                    summary_lines.append(f"  {Path(record.filepath).name}")
                    summary_lines.append(f"    Step: {record.step}")
                    summary_lines.append(f"    Error: {record.error_message}")
                    summary_lines.append("")

        return "\n".join(summary_lines)

    def _percentage(self, count: int) -> float:
        """Calculate percentage of total."""
        if self.total_files == 0:
            return 0.0
        return round((count / self.total_files) * 100, 1)

    def get_failed_records(self) -> list[ProcessingRecord]:
        """Get list of all failed processing records."""
        return [r for r in self.records if r.status == "failed"]

    def get_successful_records(self) -> list[ProcessingRecord]:
        """Get list of all successful processing records."""
        return [r for r in self.records if r.status == "success"]
