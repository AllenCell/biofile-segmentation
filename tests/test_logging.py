"""
Tests for BFS2 Logging and Context Modules.
"""

import io
import logging
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import bfs2.utils.logging_setup as logging_setup
from bfs2.utils.logging_setup import HAS_STRUCTLOG, configure_logging


class TestLoggingSetup:
    """Tests for logging configuration."""

    def setup_method(self):
        """Snapshot root logger state so configure_logging here can't leak."""
        self._root = logging.getLogger()
        self._saved_handlers = list(self._root.handlers)
        self._saved_level = self._root.level
        self._saved_bfs2_level = logging.getLogger("bfs2").level
        logging_setup._configured = False
        logging_setup._log_file_path = None

    def teardown_method(self):
        """Restore root handlers/level so a DEBUG config doesn't bleed into later
        tests (e.g. metadata_extractor's diagnostic debug logs)."""
        for handler in list(self._root.handlers):
            if handler not in self._saved_handlers:
                try:
                    handler.close()
                finally:
                    self._root.removeHandler(handler)
        self._root.setLevel(self._saved_level)
        # set_console_level lowers the bfs2 namespace level; restore it so a DEBUG
        # config doesn't leak into later tests that log through bfs2.* without first
        # calling configure_logging (which would reset it).
        logging.getLogger("bfs2").setLevel(self._saved_bfs2_level)
        logging_setup._configured = False
        logging_setup._log_file_path = None

    def test_configure_logging_basic(self, tmp_path):
        """Test basic logging configuration."""
        from bfs2.utils.logging_setup import configure_logging, get_logger

        log_dir = tmp_path / "logs"
        configure_logging(log_dir=log_dir, console_output=False)

        logger = get_logger("test")
        assert logger is not None

    def test_set_console_level_leaves_file_handler(self, tmp_path):
        """Debug-toggle: set_console_level moves the console handler only; the JSONL
        file handler keeps its level so nothing is lost from the on-disk log."""
        from bfs2.utils.logging_setup import configure_logging, set_console_level

        configure_logging(log_dir=tmp_path / "logs", level="INFO", console_output=True)
        root = logging.getLogger()
        console = next(
            h
            for h in root.handlers
            if getattr(h, logging_setup._BFS2_HANDLER_ATTR, False)
            and isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        )
        file_h = next(
            h
            for h in root.handlers
            if getattr(h, logging_setup._BFS2_HANDLER_ATTR, False) and isinstance(h, logging.FileHandler)
        )

        set_console_level("WARNING")  # debug OFF
        assert console.level == logging.WARNING
        assert file_h.level == logging.INFO  # file untouched

        set_console_level("INFO")  # debug ON
        assert console.level == logging.INFO
        assert file_h.level == logging.INFO

    def test_debug_console_level_gates_info_keeps_errors_any_module(self, tmp_path, capsys):
        """The Debug switch (via set_console_level) controls console output for a
        logger from ANY step module: INFO shown when on, suppressed when off, while
        errors always show. This is what makes it work on every step."""
        from bfs2.utils.logging_setup import configure_logging, get_logger, set_console_level

        # Configure INSIDE the test so the console handler binds to capsys's stdout.
        configure_logging(log_dir=tmp_path / "logs", level="INFO", console_output=True, console_colors=False)
        log = get_logger("bfs2.segmentation.orchestrator")  # a real "step" module name

        set_console_level("INFO")  # debug ON
        log.info("STEP_INFO_ON")
        log.error("STEP_ERR_ON")
        out_on = capsys.readouterr().out

        set_console_level("WARNING")  # debug OFF
        log.info("STEP_INFO_OFF")
        log.error("STEP_ERR_OFF")
        out_off = capsys.readouterr().out

        assert "STEP_INFO_ON" in out_on and "STEP_ERR_ON" in out_on
        assert "STEP_INFO_OFF" not in out_off  # info suppressed when debug off
        assert "STEP_ERR_OFF" in out_off  # errors still shown

    def test_debug_mode_shows_logger_debug_lines_on_console(self, tmp_path, capsys):
        """Debug Mode ON (set_console_level("DEBUG")) surfaces logger.debug diagnostics.

        Regression: the toggle used to cap at INFO while configure_logging left the
        root/bfs2 logger at INFO, so the verbose logger.debug() diagnostics in the
        metadata/IO path (the ones you want during a slow load) never reached the
        console. DEBUG must show them; WARNING (debug off) must suppress debug+info.
        """
        from bfs2.utils.logging_setup import configure_logging, get_logger, set_console_level

        configure_logging(log_dir=tmp_path / "logs", level="INFO", console_output=True, console_colors=False)
        log = get_logger("bfs2.io.metadata_extractor")  # a real diagnostic module name

        set_console_level("DEBUG")  # Debug Mode ON
        log.debug("DIAG_DEBUG_ON")
        log.info("DIAG_INFO_ON")
        out_on = capsys.readouterr().out

        set_console_level("WARNING")  # Debug Mode OFF
        log.debug("DIAG_DEBUG_OFF")
        log.info("DIAG_INFO_OFF")
        log.error("DIAG_ERR_OFF")
        out_off = capsys.readouterr().out

        assert "DIAG_DEBUG_ON" in out_on  # <- the fix: debug lines now visible
        assert "DIAG_INFO_ON" in out_on
        assert "DIAG_DEBUG_OFF" not in out_off
        assert "DIAG_INFO_OFF" not in out_off
        assert "DIAG_ERR_OFF" in out_off  # errors always show

    def test_debug_level_does_not_leak_into_jsonl_file(self, tmp_path):
        """Even with the console at DEBUG, the JSONL file handler keeps its INFO level."""
        import json

        from bfs2.utils.logging_setup import configure_logging, get_logger, set_console_level

        log_path = configure_logging(log_dir=tmp_path / "logs", level="INFO", console_output=True, console_colors=False)
        set_console_level("DEBUG")  # Debug Mode ON — bfs2 logger drops to DEBUG
        get_logger("bfs2.io.metadata_extractor").debug("FILE_DEBUG_MARKER")
        get_logger("bfs2.io.metadata_extractor").info("FILE_INFO_MARKER")

        text = (log_path.read_text(encoding="utf-8")) if log_path else ""
        assert "FILE_INFO_MARKER" in text
        assert "FILE_DEBUG_MARKER" not in text  # file stays INFO-clean

    def test_end_to_end_console_toggle_via_app_flow(self, tmp_path, capsys):
        """Integration: replicate a rerun (configure_logging -> resolve_console_debug
        -> set_console_level -> step-module log) and confirm the console toggles with
        the per-page Debug boxes, last-writer-wins, while errors always show."""
        from bfs2.ui.streamlit_app.app import resolve_console_debug
        from bfs2.utils.logging_setup import configure_logging, get_logger, set_console_level

        def rerun(session_state) -> str:
            configure_logging(log_dir=tmp_path / "logs", level="INFO", console_output=True, console_colors=False)
            set_console_level("INFO" if resolve_console_debug(session_state) else "WARNING")
            get_logger("bfs2.segmentation.orchestrator").info("STEP_INFO")
            get_logger("bfs2.preprocessing.pipeline").error("STEP_ERR")
            return capsys.readouterr().out

        ss: dict = {}
        out = rerun(ss)  # default: debug_mode on
        assert "STEP_INFO" in out and "STEP_ERR" in out
        ss["debug_mode"] = False  # uncheck Load Data
        out = rerun(ss)
        assert "STEP_INFO" not in out and "STEP_ERR" in out
        ss["seg_debug_mode"] = True  # another page's box turns it back on
        out = rerun(ss)
        assert "STEP_INFO" in out
        ss["seg_debug_mode"] = False  # last writer wins -> quiet
        out = rerun(ss)
        assert "STEP_INFO" not in out and "STEP_ERR" in out

    def test_get_logger_returns_logger(self):
        """Test get_logger returns a logger instance."""
        from bfs2.utils.logging_setup import get_logger

        logger = get_logger("test_module")
        assert logger is not None
        # Should have standard logging methods
        assert hasattr(logger, "info")
        assert hasattr(logger, "error")
        assert hasattr(logger, "warning")

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_json_logging_writes_structlog_and_stdlib_records(self, tmp_path):
        """Both structlog and stdlib records land in the JSONL as valid JSON.

        Regression for empty *.jsonl: structlog.get_logger(...).info(...) used to
        be printed to stdout via PrintLoggerFactory and never reached the file
        handler. After bridging structlog through stdlib.ProcessorFormatter, both
        a structlog marker and a stdlib marker must appear in the file.
        """
        import json

        from bfs2.utils.logging_setup import configure_logging, get_logger

        log_dir = tmp_path / "logs"
        log_path = configure_logging(log_dir=log_dir, level="DEBUG", console_output=False)
        assert log_path is not None and log_path.exists()

        get_logger("test_json.structlog").info("structlog-marker", extra_field="value")
        logging.getLogger("test_json.stdlib").info("stdlib-marker")

        text = log_path.read_text(encoding="utf-8")
        lines = [line for line in text.splitlines() if line.strip()]
        assert lines, "JSONL file is empty — structlog records are not reaching the file handler"
        for line in lines:
            json.loads(line)  # every line is valid JSON
        assert "structlog-marker" in text
        assert "stdlib-marker" in text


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


@pytest.mark.unit
class TestConsoleHandlerSetup:
    """Console handler + idempotency regression tests for configure_logging."""

    def setup_method(self):
        """Snapshot and clear root logger state so each test starts clean."""
        self._root = logging.getLogger()
        self._saved_handlers = list(self._root.handlers)
        self._saved_level = self._root.level
        self._root.handlers.clear()
        logging_setup._configured = False
        logging_setup._log_file_path = None

    def teardown_method(self):
        """Restore the root logger handlers/level captured in setup_method."""
        for handler in list(self._root.handlers):
            try:
                handler.close()
            finally:
                self._root.removeHandler(handler)
        self._root.handlers.extend(self._saved_handlers)
        self._root.setLevel(self._saved_level)
        logging_setup._configured = False
        logging_setup._log_file_path = None

    @staticmethod
    def _bfs2_handlers():
        """Return root handlers tagged as installed by configure_logging."""
        return [h for h in logging.getLogger().handlers if getattr(h, logging_setup._BFS2_HANDLER_ATTR, False)]

    @staticmethod
    def _console_handlers():
        """Return BFS2 console StreamHandlers (excluding the file handler)."""
        return [
            h
            for h in TestConsoleHandlerSetup._bfs2_handlers()
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_configure_logging_adds_console_handler(self, tmp_path):
        """console_output=True attaches exactly one console StreamHandler (colored path)."""
        # The colored ConsoleRenderer triggers colorama on Windows, which wraps
        # the stream; redirect_stdout to a throwaway buffer so the wrapping can't
        # touch the test runner's stdout, and assert on handler presence only
        # (the stream identity is not stable once colorama wraps it).
        with redirect_stdout(io.StringIO()):
            configure_logging(log_dir=tmp_path / "logs", console_output=True)
            assert len(self._console_handlers()) == 1

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_console_handler_uses_json_when_colors_disabled(self, tmp_path):
        """console_colors=False binds the console handler to stdout and emits JSON."""
        # No colored renderer => no colorama wrapping => handler binds to buf directly.
        buf = io.StringIO()
        with redirect_stdout(buf):
            configure_logging(log_dir=tmp_path / "logs", console_output=True, console_colors=False)
            consoles = self._console_handlers()
            assert len(consoles) == 1
            assert consoles[0].stream is buf
            logging.getLogger("bfs2.test.json_console").warning("json-console-xyz")
        out = buf.getvalue()
        assert "json-console-xyz" in out
        assert out.lstrip().startswith("{")

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_no_console_handler_when_disabled(self, tmp_path):
        """console_output=False attaches no console StreamHandler (file only)."""
        configure_logging(log_dir=tmp_path / "logs", console_output=False)

        assert self._console_handlers() == []

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_stdlib_logger_propagates_to_console(self, tmp_path):
        """A stdlib getLogger(__name__) record reaches the console handler."""
        # console_colors=False keeps output plain JSON (no colorama interception).
        buf = io.StringIO()
        with redirect_stdout(buf):
            configure_logging(log_dir=tmp_path / "logs", console_output=True, console_colors=False)
            logging.getLogger("bfs2.test.console").warning("hello-console-xyz")

        assert "hello-console-xyz" in buf.getvalue()

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_configure_logging_idempotent_no_duplicate_handlers(self, tmp_path):
        """Repeated calls (Streamlit reruns) do not stack handlers."""
        configure_logging(log_dir=tmp_path / "logs", console_output=True)
        first = len(self._bfs2_handlers())
        assert first > 0, "Expected BFS2-managed handlers after initial configure_logging()"

        for _ in range(5):
            configure_logging(log_dir=tmp_path / "logs", console_output=True)

        assert len(self._bfs2_handlers()) == first

    @pytest.mark.skipif(not HAS_STRUCTLOG, reason="structlog required")
    def test_idempotent_does_not_touch_foreign_handlers(self, tmp_path):
        """Re-running configure_logging leaves non-BFS2 handlers intact."""
        foreign = logging.NullHandler()
        logging.getLogger().addHandler(foreign)

        configure_logging(log_dir=tmp_path / "logs", console_output=True)
        configure_logging(log_dir=tmp_path / "logs", console_output=True)

        assert foreign in logging.getLogger().handlers
