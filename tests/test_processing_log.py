"""
Unit tests for bfs2.utils.processing_log.

Tests the processing log writing, completion, divergence detection,
and helper utilities introduced with the label-free prediction pipeline.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Minimal stub dataclasses (no bfs2 import needed for pure-unit tests)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _FakePreprocessRequest:
    run_id: str = "run_20260318T120000_abc123"
    analysis_id: str = "exp001"
    output_dir: Path = Path("/tmp/output")
    denoise: bool = True
    z_attenuation: bool = False
    gpu_device: int = 0
    gpu_slots_per_device: int = 2
    batch_size: int = 8
    extra_params: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _FakeResult:
    success: bool = True
    error_message: str | None = None
    num_objects: int = 42
    channels_processed: int = 2


# ---------------------------------------------------------------------------
# Tests for _format_duration
# ---------------------------------------------------------------------------


class TestFormatDuration:
    """Tests for the _format_duration helper."""

    @pytest.mark.unit
    def test_seconds_only(self):
        from bfs2.utils.processing_log import _format_duration

        assert _format_duration(5.0) == "5.0s"
        assert _format_duration(59.9) == "59.9s"

    @pytest.mark.unit
    def test_minutes_and_seconds(self):
        from bfs2.utils.processing_log import _format_duration

        result = _format_duration(90.0)  # 1m 30s
        assert result == "1m 30.0s"

    @pytest.mark.unit
    def test_hours_minutes_seconds(self):
        from bfs2.utils.processing_log import _format_duration

        result = _format_duration(3661.0)  # 1h 1m 1s
        assert "h" in result
        assert "m" in result

    @pytest.mark.unit
    def test_zero_seconds(self):
        from bfs2.utils.processing_log import _format_duration

        result = _format_duration(0.0)
        assert result == "0.0s"


# ---------------------------------------------------------------------------
# Tests for _values_match
# ---------------------------------------------------------------------------


class TestValuesMatch:
    """Tests for the loose value comparison helper."""

    @pytest.mark.unit
    def test_identical_values(self):
        from bfs2.utils.processing_log import _values_match

        assert _values_match(True, True)
        assert _values_match(42, 42)
        assert _values_match("hello", "hello")

    @pytest.mark.unit
    def test_bool_string_coercion(self):
        from bfs2.utils.processing_log import _values_match

        assert _values_match(True, "true")
        assert _values_match(True, "True")
        assert _values_match(False, "false")
        assert _values_match(True, "1")
        assert _values_match(False, "0")

    @pytest.mark.unit
    def test_numeric_coercion(self):
        from bfs2.utils.processing_log import _values_match

        assert _values_match(1, "1")
        assert _values_match(1.0, "1.0")
        assert _values_match("3.14", 3.14)

    @pytest.mark.unit
    def test_mismatch(self):
        from bfs2.utils.processing_log import _values_match

        assert not _values_match(True, "false")
        assert not _values_match(42, 99)
        assert not _values_match("abc", "xyz")


# ---------------------------------------------------------------------------
# Tests for _find_divergences
# ---------------------------------------------------------------------------


class TestFindDivergences:
    """Tests for divergence detection between request and CSV params."""

    @pytest.mark.unit
    def test_no_divergence_empty_extra(self):
        from bfs2.utils.processing_log import _find_divergences

        fields = {"denoise": True, "z_attenuation": False}
        result = _find_divergences(fields, {})
        assert result == []

    @pytest.mark.unit
    def test_matching_values_no_divergence(self):
        from bfs2.utils.processing_log import _find_divergences

        fields = {"denoise": True}
        extra_params = {"denoise": "true"}  # String "true" matches bool True
        result = _find_divergences(fields, extra_params)
        assert result == []

    @pytest.mark.unit
    def test_divergence_detected(self):
        from bfs2.utils.processing_log import _find_divergences

        fields = {"denoise": True}
        extra_params = {"denoise": "false"}  # Mismatch: True vs "false"
        result = _find_divergences(fields, extra_params)
        assert len(result) == 1
        assert "MISMATCH" in result[0]
        assert "denoise" in result[0]

    @pytest.mark.unit
    def test_csv_key_with_enabled_suffix(self):
        from bfs2.utils.processing_log import _find_divergences

        fields = {"denoise": True}
        extra_params = {"denoise_enabled": "false"}  # Checks _enabled variant
        result = _find_divergences(fields, extra_params)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Tests for _extract_performance_options
# ---------------------------------------------------------------------------


class TestExtractPerformanceOptions:
    """Tests for extracting performance-related options."""

    @pytest.mark.unit
    def test_gpu_fields_extracted(self):
        from bfs2.utils.processing_log import _extract_performance_options

        fields = {"gpu_device": 0, "batch_size": 8, "denoise": True}
        extra_params: dict[str, Any] = {}
        result = _extract_performance_options(fields, extra_params)
        keys = [name for name, _ in result]
        assert "gpu_device" in keys
        assert "batch_size" in keys
        # 'denoise' is not a performance keyword
        assert "denoise" not in keys

    @pytest.mark.unit
    def test_csv_performance_fields_extracted(self):
        from bfs2.utils.processing_log import _extract_performance_options

        fields: dict[str, Any] = {}
        extra_params = {"gpu_slots_per_device": "2", "seg_workers": "4"}
        result = _extract_performance_options(fields, extra_params)
        keys = [name for name, _ in result]
        assert any("gpu_slots_per_device" in k for k in keys)
        assert any("seg_workers" in k for k in keys)

    @pytest.mark.unit
    def test_empty_inputs(self):
        from bfs2.utils.processing_log import _extract_performance_options

        result = _extract_performance_options({}, {})
        assert result == []


# ---------------------------------------------------------------------------
# Tests for _extract_result_metrics
# ---------------------------------------------------------------------------


class TestExtractResultMetrics:
    """Tests for extracting metrics from result dataclasses."""

    @pytest.mark.unit
    def test_extracts_known_metrics(self):
        from bfs2.utils.processing_log import _extract_result_metrics

        result_obj = _FakeResult(success=True, num_objects=42, channels_processed=2)
        metrics = _extract_result_metrics(result_obj)
        metric_labels = [label for label, _ in metrics]
        assert "Objects detected" in metric_labels
        assert "Channels processed" in metric_labels

    @pytest.mark.unit
    def test_zero_values_excluded(self):
        from bfs2.utils.processing_log import _extract_result_metrics

        result_obj = _FakeResult(success=True, num_objects=0, channels_processed=3)
        metrics = _extract_result_metrics(result_obj)
        metric_labels = [label for label, _ in metrics]
        # Zero value should be excluded
        assert "Objects detected" not in metric_labels
        assert "Channels processed" in metric_labels

    @pytest.mark.unit
    def test_no_result_fields(self):
        from bfs2.utils.processing_log import _extract_result_metrics

        class EmptyResult:
            pass

        metrics = _extract_result_metrics(EmptyResult())
        assert metrics == []


# ---------------------------------------------------------------------------
# Tests for _detect_processing_mode
# ---------------------------------------------------------------------------


class TestDetectProcessingMode:
    """Tests for processing mode detection."""

    @pytest.mark.unit
    def test_unknown_mode_in_test(self):
        from bfs2.utils.processing_log import _detect_processing_mode

        # From a test file, should return 'unknown' (not CLI/GUI/API)
        mode = _detect_processing_mode()
        # In CI the call stack doesn't include cli.py, streamlit, or service
        assert isinstance(mode, str)
        assert len(mode) > 0

    @pytest.mark.unit
    def test_cli_mode_detected(self):
        """Test that CLI mode is detected when bfs2/cli.py is in the call stack."""
        from unittest.mock import MagicMock, patch

        from bfs2.utils.processing_log import _detect_processing_mode

        mock_frame = MagicMock()
        mock_frame.filename = "/path/to/bfs2/cli.py"
        with patch("inspect.stack", return_value=[mock_frame]):
            mode = _detect_processing_mode()
        assert mode == "CLI (headless)"

    @pytest.mark.unit
    def test_streamlit_mode_detected(self):
        from unittest.mock import MagicMock, patch

        from bfs2.utils.processing_log import _detect_processing_mode

        mock_frame = MagicMock()
        mock_frame.filename = "/path/to/bfs2/ui/streamlit_app/pages/preprocessing.py"
        with patch("inspect.stack", return_value=[mock_frame]):
            mode = _detect_processing_mode()
        assert mode == "GUI (Streamlit)"

    @pytest.mark.unit
    def test_api_mode_detected(self):
        from unittest.mock import MagicMock, patch

        from bfs2.utils.processing_log import _detect_processing_mode

        mock_frame = MagicMock()
        mock_frame.filename = "/path/to/bfs2/service/app.py"
        with patch("inspect.stack", return_value=[mock_frame]):
            mode = _detect_processing_mode()
        assert mode == "REST API (FastAPI)"


# ---------------------------------------------------------------------------
# Tests for write_processing_log
# ---------------------------------------------------------------------------


class TestWriteProcessingLog:
    """Integration tests for the write_processing_log function."""

    @pytest.mark.unit
    def test_creates_log_file(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest(output_dir=tmp_path)
        log_path = write_processing_log(request, "preprocessing", tmp_path)

        assert log_path is not None
        assert log_path.exists()
        assert log_path.suffix == ".log"

    @pytest.mark.unit
    def test_log_file_under_processing_logs_dir(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest(output_dir=tmp_path)
        log_path = write_processing_log(request, "segmentation", tmp_path)

        assert log_path is not None
        assert log_path.exists()
        assert "ProcessingLogs" in str(log_path)
        assert (tmp_path / "performance_reports" / "ProcessingLogs").is_dir()
        # Verify path is directly under ProcessingLogs (no scene) or one level deeper (with scene)
        assert log_path.parent.name == "ProcessingLogs" or log_path.parent.parent.name == "ProcessingLogs"

    @pytest.mark.unit
    def test_log_contains_stage_name(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "tracking", tmp_path)

        assert log_path is not None
        content = log_path.read_text()
        assert "TRACKING" in content

    @pytest.mark.unit
    def test_log_contains_run_id(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest(run_id="run_test_abc")
        log_path = write_processing_log(request, "features", tmp_path)

        assert log_path is not None
        content = log_path.read_text()
        assert "run_test_abc" in content

    @pytest.mark.unit
    def test_log_contains_request_fields(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest(denoise=True, z_attenuation=False)
        log_path = write_processing_log(request, "preprocessing", tmp_path)

        assert log_path is not None
        content = log_path.read_text()
        assert "denoise" in content
        assert "z_attenuation" in content

    @pytest.mark.unit
    def test_returns_none_for_non_dataclass(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        result = write_processing_log("not a dataclass", "preprocessing", tmp_path)
        assert result is None

    @pytest.mark.unit
    def test_log_filename_has_stage_prefix(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "segmentation", tmp_path)

        assert log_path is not None
        assert log_path.name.startswith("segmentation_")

    @pytest.mark.unit
    def test_unique_filenames_same_second(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest()
        paths = [write_processing_log(request, "preprocessing", tmp_path) for _ in range(5)]
        non_none = [p for p in paths if p is not None]
        assert len(set(non_none)) == len(non_none), "Expected unique filenames"

    @pytest.mark.unit
    def test_extra_params_logged(self, tmp_path):
        from bfs2.utils.processing_log import write_processing_log

        request = _FakePreprocessRequest(extra_params={"gpu_auto_tune": "True", "seg_workers": "4"})
        log_path = write_processing_log(request, "preprocessing", tmp_path)

        assert log_path is not None
        content = log_path.read_text()
        assert "gpu_auto_tune" in content
        assert "seg_workers" in content


# ---------------------------------------------------------------------------
# Tests for complete_processing_log
# ---------------------------------------------------------------------------


class TestCompleteProcessingLog:
    """Tests for appending runtime summary to logs."""

    @pytest.mark.unit
    def test_appends_duration(self, tmp_path):
        from bfs2.utils.processing_log import complete_processing_log, write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "preprocessing", tmp_path)
        assert log_path is not None

        complete_processing_log(log_path, 42.5)

        content = log_path.read_text()
        assert "42.5s" in content

    @pytest.mark.unit
    def test_appends_success_status(self, tmp_path):
        from bfs2.utils.processing_log import complete_processing_log, write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "segmentation", tmp_path)
        assert log_path is not None

        result = _FakeResult(success=True)
        complete_processing_log(log_path, 10.0, result)

        content = log_path.read_text()
        assert "SUCCESS" in content

    @pytest.mark.unit
    def test_appends_failure_status(self, tmp_path):
        from bfs2.utils.processing_log import complete_processing_log, write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "features", tmp_path)
        assert log_path is not None

        result = _FakeResult(success=False, error_message="Out of memory")
        complete_processing_log(log_path, 5.0, result)

        content = log_path.read_text()
        assert "FAILED" in content
        assert "Out of memory" in content

    @pytest.mark.unit
    def test_handles_none_log_path(self):
        from bfs2.utils.processing_log import complete_processing_log

        # Should not raise
        complete_processing_log(None, 10.0)

    @pytest.mark.unit
    def test_handles_nonexistent_log_path(self, tmp_path):
        from bfs2.utils.processing_log import complete_processing_log

        nonexistent = tmp_path / "nonexistent.log"
        # Should not raise
        complete_processing_log(nonexistent, 10.0)

    @pytest.mark.unit
    def test_appends_result_metrics(self, tmp_path):
        from bfs2.utils.processing_log import complete_processing_log, write_processing_log

        request = _FakePreprocessRequest()
        log_path = write_processing_log(request, "segmentation", tmp_path)
        assert log_path is not None

        result = _FakeResult(success=True, num_objects=123)
        complete_processing_log(log_path, 10.0, result)

        content = log_path.read_text()
        assert "123" in content
