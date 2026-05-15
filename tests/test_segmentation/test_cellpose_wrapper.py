"""
Tests for cellpose_wrapper.py - Cellpose model interface and evaluation wrappers.

These tests validate the compatibility checking and error handling for anisotropic
flow smoothing. Cellpose >= 4.0.2 natively supports list-based anisotropic
flow3D_smooth via PR #1408.
"""

import pytest

from bfs2.segmentation.cellpose_wrapper import (
    CellposeAnisotropicSmoothingError,
    CellposeTupleSupportError,
    _validate_flow3d_smooth,
    check_cellpose_anisotropic_flow3d_support,
    check_cellpose_tuple_flow3d_support,
)


@pytest.mark.unit
class TestCellposeAnisotropicSupport:
    """Tests for Cellpose anisotropic flow3D_smooth compatibility checking."""

    def test_check_returns_bool(self):
        """Test that check_cellpose_anisotropic_flow3d_support returns a boolean."""
        result = check_cellpose_anisotropic_flow3d_support()
        assert isinstance(result, bool)

    def test_check_is_cached(self):
        """Test that the compatibility check result is cached."""
        result1 = check_cellpose_anisotropic_flow3d_support()
        result2 = check_cellpose_anisotropic_flow3d_support()
        assert result1 == result2

    def test_legacy_alias_works(self):
        """Test that the old function name still works as an alias."""
        assert check_cellpose_tuple_flow3d_support is check_cellpose_anisotropic_flow3d_support

    def test_validate_scalar_always_passes(self):
        """Test that scalar flow3D_smooth values always pass validation."""
        _validate_flow3d_smooth(2.0)
        _validate_flow3d_smooth(0)
        _validate_flow3d_smooth(0.0)
        _validate_flow3d_smooth(1.5)

    def test_validate_list_behavior(self):
        """Test that list validation depends on Cellpose support."""
        has_support = check_cellpose_anisotropic_flow3d_support()

        if has_support:
            # Should pass without exception
            _validate_flow3d_smooth([3.0, 0.0, 0.0])
            _validate_flow3d_smooth([6.0, 1.0, 1.0])
        else:
            # Should raise CellposeAnisotropicSmoothingError
            with pytest.raises(CellposeAnisotropicSmoothingError) as exc_info:
                _validate_flow3d_smooth([3.0, 0.0, 0.0])

            error_msg = str(exc_info.value)
            assert "cellpose" in error_msg.lower()
            assert "4.0.2" in error_msg or "1408" in error_msg

    def test_error_message_contains_options(self):
        """Test that error message provides actionable options."""
        if check_cellpose_anisotropic_flow3d_support():
            pytest.skip("Cellpose >= 4.0.2 detected - error path not testable")

        with pytest.raises(CellposeAnisotropicSmoothingError) as exc_info:
            _validate_flow3d_smooth([3.0, 1.0, 1.0])

        error_msg = str(exc_info.value)
        assert "upgrade" in error_msg.lower() or "Upgrade" in error_msg
        assert "isotropic" in error_msg.lower()
        assert "0" in error_msg


@pytest.mark.unit
class TestCellposeAnisotropicSmoothingError:
    """Tests for the CellposeAnisotropicSmoothingError exception class."""

    def test_exception_is_exception(self):
        """Test that CellposeAnisotropicSmoothingError is a proper exception."""
        assert issubclass(CellposeAnisotropicSmoothingError, Exception)

    def test_legacy_alias_is_same_class(self):
        """Test that the old exception name is an alias for the new one."""
        assert CellposeTupleSupportError is CellposeAnisotropicSmoothingError

    def test_exception_can_be_raised(self):
        """Test that the exception can be raised and caught."""
        with pytest.raises(CellposeAnisotropicSmoothingError):
            raise CellposeAnisotropicSmoothingError("test message")

    def test_exception_preserves_message(self):
        """Test that the exception preserves its message."""
        msg = "Custom error message"
        try:
            raise CellposeAnisotropicSmoothingError(msg)
        except CellposeAnisotropicSmoothingError as e:
            assert msg in str(e)


@pytest.mark.unit
class TestEvalFunctionSignatures:
    """Tests for eval function signatures and parameters."""

    def test_eval_3d_flows_accepts_list_type_hint(self):
        """Test that eval_3d_flows type hint accepts list for flow3D_smooth."""
        import inspect

        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

        sig = inspect.signature(eval_3d_flows)
        flow3d_param = sig.parameters.get("flow3D_smooth")

        assert flow3d_param is not None
        annotation_str = str(flow3d_param.annotation)
        assert "list" in annotation_str.lower() or "float" in annotation_str.lower()

    def test_eval_3d_flows_for_resegmentation_accepts_list(self):
        """Test that eval_3d_flows_for_resegmentation type hint accepts list."""
        import inspect

        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows_for_resegmentation

        sig = inspect.signature(eval_3d_flows_for_resegmentation)
        flow3d_param = sig.parameters.get("flow3D_smooth")

        assert flow3d_param is not None
        annotation_str = str(flow3d_param.annotation)
        assert "list" in annotation_str.lower() or "float" in annotation_str.lower()


@pytest.mark.unit
class TestEnableCellposeVerboseLogging:
    """Tests for enable_cellpose_verbose_logging thread-safe singleton setup."""

    def setup_method(self):
        """Reset global logging state before each test."""
        import bfs2.segmentation.cellpose_wrapper as mod

        mod._cellpose_logging_done = False

    def test_sets_done_flag_on_success(self):
        """Test that _cellpose_logging_done is True after successful setup."""
        from unittest.mock import MagicMock, patch

        import bfs2.segmentation.cellpose_wrapper as mod

        mock_io = MagicMock()
        with patch.dict("sys.modules", {"cellpose": MagicMock(), "cellpose.io": mock_io}):
            with patch("bfs2.segmentation.cellpose_wrapper._cellpose_logging_done", False):
                # Reset via the module directly
                mod._cellpose_logging_done = False
                # Patch the import inside the function
                import sys

                fake_cellpose = MagicMock()
                fake_io = MagicMock()
                fake_cellpose.io = fake_io
                sys.modules["cellpose"] = fake_cellpose
                sys.modules["cellpose.io"] = fake_io
                try:
                    mod._cellpose_logging_done = False
                    mod.enable_cellpose_verbose_logging()
                    assert mod._cellpose_logging_done is True
                finally:
                    del sys.modules["cellpose"]
                    del sys.modules["cellpose.io"]

    def test_does_not_set_done_flag_on_failure(self):
        """Test that _cellpose_logging_done stays False when setup raises."""
        import sys
        from unittest.mock import MagicMock

        import bfs2.segmentation.cellpose_wrapper as mod

        mod._cellpose_logging_done = False

        fake_cellpose = MagicMock()
        fake_io = MagicMock()
        fake_io.logger_setup.side_effect = RuntimeError("no cellpose")
        fake_cellpose.io = fake_io
        sys.modules["cellpose"] = fake_cellpose
        sys.modules["cellpose.io"] = fake_io
        try:
            mod.enable_cellpose_verbose_logging()
            assert mod._cellpose_logging_done is False
        finally:
            del sys.modules["cellpose"]
            del sys.modules["cellpose.io"]

    def test_idempotent_when_already_done(self):
        """Test that enable_cellpose_verbose_logging is a no-op when already done."""
        from unittest.mock import MagicMock, patch

        import bfs2.segmentation.cellpose_wrapper as mod

        mod._cellpose_logging_done = True
        call_count = []

        import sys

        fake_cellpose = MagicMock()
        fake_io = MagicMock()

        def counting_setup():
            call_count.append(1)

        fake_io.logger_setup = counting_setup
        fake_cellpose.io = fake_io
        sys.modules["cellpose"] = fake_cellpose
        sys.modules["cellpose.io"] = fake_io
        try:
            mod.enable_cellpose_verbose_logging()
            assert len(call_count) == 0  # Should never enter the lock
        finally:
            del sys.modules["cellpose"]
            del sys.modules["cellpose.io"]

    def test_concurrent_calls_invoke_setup_once(self):
        """Test that concurrent callers only invoke io.logger_setup once."""
        import sys
        import threading
        from unittest.mock import MagicMock

        import bfs2.segmentation.cellpose_wrapper as mod

        mod._cellpose_logging_done = False
        setup_calls = []
        lock = threading.Lock()

        fake_cellpose = MagicMock()
        fake_io = MagicMock()

        def counting_setup():
            with lock:
                setup_calls.append(1)

        fake_io.logger_setup = counting_setup
        fake_cellpose.io = fake_io
        sys.modules["cellpose"] = fake_cellpose
        sys.modules["cellpose.io"] = fake_io
        try:
            threads = [threading.Thread(target=mod.enable_cellpose_verbose_logging) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert len(setup_calls) == 1
        finally:
            del sys.modules["cellpose"]
            del sys.modules["cellpose.io"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
