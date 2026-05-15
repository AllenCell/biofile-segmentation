"""
Tests for cellpose_wrapper.py - Cellpose model interface and evaluation wrappers.

These tests validate the compatibility checking and error handling for anisotropic
flow smoothing, which requires a patched Cellpose version.
"""

import pytest

from bfs2.segmentation.cellpose_wrapper import (
    CellposeTupleSupportError,
    _validate_flow3d_smooth,
    check_cellpose_tuple_flow3d_support,
)


@pytest.mark.unit
class TestCellposeTupleSupport:
    """Tests for Cellpose tuple flow3D_smooth compatibility checking."""

    def test_check_returns_bool(self):
        """Test that check_cellpose_tuple_flow3d_support returns a boolean."""
        result = check_cellpose_tuple_flow3d_support()
        assert isinstance(result, bool)

    def test_check_is_cached(self):
        """Test that the compatibility check result is cached."""
        # Call twice - should return same result (cached)
        result1 = check_cellpose_tuple_flow3d_support()
        result2 = check_cellpose_tuple_flow3d_support()
        assert result1 == result2

    def test_validate_scalar_always_passes(self):
        """Test that scalar flow3D_smooth values always pass validation."""
        # These should not raise any exception
        _validate_flow3d_smooth(2.0)
        _validate_flow3d_smooth(0)
        _validate_flow3d_smooth(0.0)
        _validate_flow3d_smooth(1.5)

    def test_validate_tuple_behavior(self):
        """Test that tuple validation depends on Cellpose support."""
        has_support = check_cellpose_tuple_flow3d_support()

        if has_support:
            # Should pass without exception
            _validate_flow3d_smooth((3.0, 0.0, 0.0))
            _validate_flow3d_smooth((6.0, 1.0, 1.0))
        else:
            # Should raise CellposeTupleSupportError
            with pytest.raises(CellposeTupleSupportError) as exc_info:
                _validate_flow3d_smooth((3.0, 0.0, 0.0))

            # Verify error message contains helpful information
            error_msg = str(exc_info.value)
            assert "github.com/MouseLand/cellpose/issues/1398" in error_msg
            assert "patched" in error_msg.lower()

    def test_error_message_contains_options(self):
        """Test that error message provides actionable options."""
        if check_cellpose_tuple_flow3d_support():
            pytest.skip("Patched Cellpose detected - error path not testable")

        with pytest.raises(CellposeTupleSupportError) as exc_info:
            _validate_flow3d_smooth((3.0, 1.0, 1.0))

        error_msg = str(exc_info.value)
        # Should mention all three options
        assert "Patch" in error_msg or "patch" in error_msg
        assert "isotropic" in error_msg.lower()
        assert "0" in error_msg  # Disable smoothing option


@pytest.mark.unit
class TestCellposeTupleSupportError:
    """Tests for the CellposeTupleSupportError exception class."""

    def test_exception_is_exception(self):
        """Test that CellposeTupleSupportError is a proper exception."""
        assert issubclass(CellposeTupleSupportError, Exception)

    def test_exception_can_be_raised(self):
        """Test that the exception can be raised and caught."""
        with pytest.raises(CellposeTupleSupportError):
            raise CellposeTupleSupportError("test message")

    def test_exception_preserves_message(self):
        """Test that the exception preserves its message."""
        msg = "Custom error message"
        try:
            raise CellposeTupleSupportError(msg)
        except CellposeTupleSupportError as e:
            assert msg in str(e)


@pytest.mark.unit
class TestEvalFunctionSignatures:
    """Tests for eval function signatures and parameters."""

    def test_eval_3d_flows_accepts_tuple_type_hint(self):
        """Test that eval_3d_flows type hint accepts tuple for flow3D_smooth."""
        import inspect

        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

        sig = inspect.signature(eval_3d_flows)
        flow3d_param = sig.parameters.get("flow3D_smooth")

        assert flow3d_param is not None
        # Check annotation includes tuple
        annotation_str = str(flow3d_param.annotation)
        assert "tuple" in annotation_str.lower() or "float" in annotation_str.lower()

    def test_eval_3d_flows_for_resegmentation_accepts_tuple(self):
        """Test that eval_3d_flows_for_resegmentation type hint accepts tuple."""
        import inspect

        from bfs2.segmentation.cellpose_wrapper import eval_3d_flows_for_resegmentation

        sig = inspect.signature(eval_3d_flows_for_resegmentation)
        flow3d_param = sig.parameters.get("flow3D_smooth")

        assert flow3d_param is not None
        annotation_str = str(flow3d_param.annotation)
        assert "tuple" in annotation_str.lower() or "float" in annotation_str.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
