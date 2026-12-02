"""
Tests for cellpose_wrapper.py - Cellpose model interface and evaluation wrappers.

These tests validate the compatibility checking and error handling for anisotropic
flow smoothing. Cellpose >= 4.0.2 natively supports list-based anisotropic
flow3D_smooth via PR #1408.
"""

import pytest

from bfs2.segmentation.cellpose_wrapper import (
    CellposeAnisotropicSmoothingError,
    _validate_flow3d_smooth,
    check_cellpose_anisotropic_flow3d_support,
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
        """Reset global logging state before each test, remembering the real value."""
        import bfs2.segmentation.cellpose_wrapper as mod

        self._saved_logging_done = mod._cellpose_logging_done
        mod._cellpose_logging_done = False

    def teardown_method(self):
        """Put the real flag back.

        Without this the last test's value outlived the class: a test that left it True made every
        later caller in the worker skip Cellpose's logging setup.
        """
        import bfs2.segmentation.cellpose_wrapper as mod

        mod._cellpose_logging_done = self._saved_logging_done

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


@pytest.mark.unit
@pytest.mark.parametrize("name", ["eval_3d_flows", "eval_2d_stitched", "eval_3d_flows_for_resegmentation"])
def test_every_eval_caps_its_batch_at_the_models_fitted_batch(name):
    """A model fitted to a small GPU (or to its engine's [1, batch] profile) never runs a larger batch."""
    import numpy as np

    from bfs2.segmentation import cellpose_wrapper
    from bfs2.utils.trt_build_policy import SEG_BATCH_ATTR

    seen = []

    class _Model:
        def eval(self, volume, **kwargs):
            seen.append(kwargs["batch_size"])
            return np.zeros(volume.shape, np.uint16), [np.zeros(1)] * 3, np.zeros(1)

    model = _Model()
    setattr(model, SEG_BATCH_ATTR, 4)
    getattr(cellpose_wrapper, name)(model, np.zeros((4, 8, 8), np.float32), batch_size=32, anisotropy=1.0)
    assert seen and set(seen) == {4}


@pytest.mark.unit
def test_eval_2d_stitched_single_plane_is_a_one_slice_stack():
    """A 2-D image as (1, Y, X): Z is still axis 0, and the masks come back (1, Y, X).

    Cellpose 4 rejects z_axis=None for a 3-D array ("z_axis must be specified"), and
    squeezes a one-slice stack to (Y, X), so every 2-D site of a plate failed.
    """
    import numpy as np

    from bfs2.segmentation import cellpose_wrapper

    seen = []

    class _Model:
        def eval(self, volume, **kwargs):
            seen.append(kwargs["z_axis"])
            return np.ones(volume.shape[1:], np.uint16), None, None  # Cellpose's squeezed masks

    masks, _, _ = cellpose_wrapper.eval_2d_stitched(_Model(), np.zeros((1, 8, 8), np.float32), anisotropy=1.0)
    assert seen == [0]
    assert masks.shape == (1, 8, 8)


@pytest.mark.unit
def test_eval_2d_stitched_single_plane_without_stitching_is_a_true_2d_eval():
    """With stitch_threshold=0 Cellpose takes its 2-D path, which rejects ANY z_axis: the plane goes in as (Y, X)."""
    import numpy as np

    from bfs2.segmentation import cellpose_wrapper

    seen = []

    class _Model:
        def eval(self, volume, **kwargs):
            seen.append((volume.ndim, kwargs["z_axis"], kwargs["channel_axis"]))
            return np.ones(volume.shape[-2:], np.uint16), None, None

    masks, _, _ = cellpose_wrapper.eval_2d_stitched(
        _Model(), np.zeros((1, 8, 8), np.float32), anisotropy=1.0, stitch_threshold=0.0
    )
    assert seen == [(2, None, None)]
    assert masks.shape == (1, 8, 8)
    seen.clear()
    cellpose_wrapper.eval_2d_stitched(
        _Model(), np.zeros((1, 2, 8, 8), np.float32), anisotropy=1.0, stitch_threshold=0.0, channel_axis=1
    )
    assert seen == [(3, None, 0)]  # (Z, C, Y, X) -> (C, Y, X)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
