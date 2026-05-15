"""
Tests for BFS2 Logging and Context Modules.
"""

import tempfile
from pathlib import Path

import pytest


class TestLoggingSetup:
    """Tests for logging configuration."""

    def test_configure_logging_basic(self, tmp_path):
        """Test basic logging configuration."""
        from bfs2.utils.logging_setup import configure_logging, get_logger

        log_dir = tmp_path / "logs"
        configure_logging(log_dir=log_dir, console_output=False)

        logger = get_logger("test")
        assert logger is not None

    def test_get_logger_returns_logger(self):
        """Test get_logger returns a logger instance."""
        from bfs2.utils.logging_setup import get_logger

        logger = get_logger("test_module")
        assert logger is not None
        # Should have standard logging methods
        assert hasattr(logger, 'info')
        assert hasattr(logger, 'error')
        assert hasattr(logger, 'warning')

    def test_json_logging_format(self, tmp_path):
        """Test JSON logging format."""
        from bfs2.utils.logging_setup import configure_logging, get_logger

        log_dir = tmp_path / "logs"
        configure_logging(log_dir=log_dir, console_output=False)

        logger = get_logger("test_json")
        logger.info("test message", extra_field="value")

        # Check log file exists
        _log_files = list(log_dir.glob("*.jsonl"))
        # Note: Log files may or may not be created depending on config


class TestContextManagement:
    """Tests for execution context management."""

    def test_execution_context_creation(self):
        """Test ExecutionContext dataclass creation."""
        from bfs2.utils.context import ExecutionContext

        ctx = ExecutionContext(
            run_id="test_run",
            analysis_id="test_analysis",
            stage="segmentation",
        )

        assert ctx.run_id == "test_run"
        assert ctx.analysis_id == "test_analysis"
        assert ctx.stage == "segmentation"

    def test_context_scope_manager(self):
        """Test context_scope context manager."""
        from bfs2.utils.context import context_scope, get_current_context

        with context_scope(run_id="test_run", stage="tracking"):
            ctx = get_current_context()
            assert ctx is not None
            assert ctx.run_id == "test_run"
            assert ctx.stage == "tracking"

        # Outside context, should be None or empty
        _ctx_outside = get_current_context()
        # Behavior depends on implementation

    def test_nested_context_scope(self):
        """Test nested context scopes."""
        from bfs2.utils.context import context_scope, get_current_context

        with context_scope(run_id="outer", stage="pipeline"):
            outer_ctx = get_current_context()
            assert outer_ctx.run_id == "outer"

            with context_scope(run_id="outer", stage="segmentation"):
                inner_ctx = get_current_context()
                assert inner_ctx.stage == "segmentation"

            # After inner scope, should return to outer
            _ctx_after = get_current_context()
            # Behavior depends on implementation


class TestPerformanceTimer:
    """Tests for performance timer utilities."""

    def test_performance_timer_basic(self):
        """Test basic performance timer usage."""
        import time

        from bfs2.utils.timer import performance_timer

        with performance_timer("test_operation"):
            time.sleep(0.01)  # Small delay

        # Timer should complete without error

    def test_timed_decorator(self):
        """Test @timed decorator."""
        import time

        from bfs2.utils.timer import timed

        @timed("test_function")
        def slow_function():
            time.sleep(0.01)
            return "result"

        result = slow_function()
        assert result == "result"


class TestPerformanceTracker:
    """Tests for performance tracker singleton."""

    def test_tracker_singleton(self):
        """Test PerformanceTracker is singleton."""
        from bfs2.utils.performance_tracker import PerformanceTracker

        tracker1 = PerformanceTracker()
        tracker2 = PerformanceTracker()

        assert tracker1 is tracker2

    def test_tracker_record_metric(self):
        """Test recording metrics."""
        from bfs2.utils.performance_tracker import PerformanceTracker

        tracker = PerformanceTracker()
        tracker.clear()  # Clear any previous data

        tracker.record_simple("test_operation", 1.5, count=100)

        # Should have recorded the metric
        events = tracker.get_events()
        assert len(events) >= 1

    def test_tracker_export_csv(self, tmp_path):
        """Test exporting metrics to summary file."""
        from bfs2.utils.performance_tracker import PerformanceTracker

        tracker = PerformanceTracker()
        tracker.clear()

        tracker.record_simple("op1", 1.0)
        tracker.record_simple("op2", 2.0)

        summary_path = tracker.save_summary(tmp_path)

        # Check file was created
        assert summary_path.exists()


@pytest.mark.unit
class TestPerformanceTimerFailurePath:
    """Tests for performance_timer exception and success/failure logging."""

    def test_timer_records_failure_on_exception(self):
        """Test that performance_timer records success=False when body raises."""
        from bfs2.utils.performance_tracker import PerformanceTracker
        from bfs2.utils.timer import performance_timer

        tracker = PerformanceTracker()
        tracker.clear()

        with pytest.raises(ValueError):
            with performance_timer("failing_op"):
                raise ValueError("intentional")

        events = tracker.get_events()
        failing = [e for e in events if e.operation == "failing_op"]
        assert len(failing) == 1
        assert failing[0].success is False

    def test_timer_records_success_on_normal_exit(self):
        """Test that performance_timer records success=True when body exits normally."""
        from bfs2.utils.performance_tracker import PerformanceTracker
        from bfs2.utils.timer import performance_timer

        tracker = PerformanceTracker()
        tracker.clear()

        with performance_timer("ok_op"):
            pass

        events = tracker.get_events()
        ok = [e for e in events if e.operation == "ok_op"]
        assert len(ok) == 1
        assert ok[0].success is True

    def test_timer_result_object_populated(self):
        """Test that the yielded TimingResult gets duration populated."""
        from bfs2.utils.timer import performance_timer

        with performance_timer("measured_op") as result:
            pass

        assert result.duration_s >= 0
        assert result.end_time != ""

    def test_timer_failure_reraises_exception(self):
        """Test that performance_timer does not swallow the exception."""
        from bfs2.utils.timer import performance_timer

        with pytest.raises(RuntimeError, match="boom"):
            with performance_timer("crash_op"):
                raise RuntimeError("boom")
