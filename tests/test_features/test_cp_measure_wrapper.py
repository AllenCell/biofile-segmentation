"""Unit tests for cp_measure_wrapper gpu_device path."""

import numpy as np
import pytest


@pytest.mark.unit
def test_run_cp_measurements_pins_gpu_device_when_provided():
    """Test that run_cp_measurements calls set_gpu_device when gpu_device is specified."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    mock_set_device = MagicMock()

    # The function does a local import: "from bfs2.utils.gpu_scheduler import set_gpu_device"
    # so we patch the attribute on the gpu_scheduler module directly.
    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch("bfs2.utils.gpu_scheduler.set_gpu_device", mock_set_device),
    ):
        config = MagicMock()
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=0,
                )
            except Exception:
                pass  # We only care that set_gpu_device was called

    mock_set_device.assert_called_once_with(0)


@pytest.mark.unit
def test_run_cp_measurements_skips_set_gpu_device_when_not_provided():
    """Test that run_cp_measurements does not call set_gpu_device when gpu_device is None."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    mock_set_device = MagicMock()

    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch("bfs2.utils.gpu_scheduler.set_gpu_device", mock_set_device),
    ):
        config = MagicMock()
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=None,
                )
            except Exception:
                pass

    mock_set_device.assert_not_called()
