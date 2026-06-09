"""Issue #237: an empty label-free (LF) model pool must report FAILURE, not silent success.

When every predictor build fails (e.g. the 'label-free' extra is missing) the pool
is empty and ``borrow_lf_model`` returns ``None``. Previously two of the three LF
preprocessing paths fell through to ``(name, True, "")`` and the run reported success
with zero output. These tests assert the empty-pool case now surfaces as a failure with
an actionable error message.
"""

from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.orchestrator import _lf_empty_pool_error, _process_tiff_directory


@pytest.mark.unit
def test_lf_empty_pool_error_names_missing_extra():
    """The actionable message names the model and the missing 'label-free' extra."""
    msg = _lf_empty_pool_error("nuclei", 0)
    assert "nuclei" in msg
    assert "label-free" in msg
    assert "pip install" in msg


@pytest.mark.unit
def test_process_tiff_directory_empty_lf_pool_reports_failure(tmp_path):
    """Issue #237: empty LF pool -> success=False (not silent success) for the TIFF path."""
    # The LF path imports bfs2.preprocessing.label_free_prediction (requires torch),
    # which CI does not install — skip there, like tests/test_label_free_prediction.py.
    pytest.importorskip("torch")
    tiff_dir = tmp_path / "input"
    tiff_dir.mkdir()
    output_dir = tmp_path / "output"
    # Brightfield input TIFF matching bf_channel_index=0.
    bf = tiff_dir / "sample_C0_T0001.tif"
    tifffile.imwrite(str(bf), np.zeros((2, 4, 4), dtype=np.uint16))

    class _FakeScheduler:
        def __init__(self, *a, **k):
            pass

        def next_device(self):
            return 0

        def acquire(self, dev):
            from contextlib import nullcontext

            return nullcontext()

    with (
        patch("bfs2.preprocessing.label_free_prediction.discover_models", return_value=["nuclei"]),
        patch("bfs2.preprocessing.label_free_prediction.preload_lf_models", return_value={}),
        # Empty pool: borrow always yields None.
        patch("bfs2.preprocessing.label_free_prediction.borrow_lf_model", return_value=None),
        patch("bfs2.preprocessing.label_free_prediction.return_lf_model"),
        patch("bfs2.utils.gpu_scheduler.GPUDeviceScheduler", _FakeScheduler),
        patch("bfs2.utils.gpu_scheduler.resolve_gpu_devices", return_value=[0]),
        patch("bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device", return_value=1),
    ):
        result = _process_tiff_directory(
            tiff_dir=tiff_dir,
            output_dir=output_dir,
            params={"bf_channel_index": "0", "channel_count": 1, "use_gpu": False},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="",
            denoise=False,
            denoise_model="",
            label_free_enabled=True,
        )

    assert result["success"] is False
    assert "label-free" in result["error"].lower()
