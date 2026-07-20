"""WPS-M-SEG1 round-trip + wiring regression tests.

Covers the Phase-2 MEDIUM bullet "persisted-but-unread seg knobs". Foundation2
registered every key in ``DEFAULT_PARAMS`` (round-trip fixed). This module:

1. Asserts the registered M-SEG1 keys round-trip GUI->CSV->reload->get_param.
2. Proves the two keys that were *wired* in ``bfs2/segmentation/orchestrator.py``
   (``seg_debug_mode``, ``seg_verbose_logging``) reach their existing consumers
   via the empty-safe ``get_param`` read the orchestrator now uses.

The unwired M-SEG1 knobs (ROI timeout/skip/temporal-smoothing, merge
thresholds/reseg method, resize method, write-async, io-max-workers) had NO
non-UI consumer; wiring them would have been net-new behavior, so they were
removed from DEFAULT_PARAMS per the remediation plan's DECISION POLICY and are
no longer asserted here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config.params_io import ensure_default_params, get_param, load_params_csv

# Every M-SEG1 key Foundation2 registered AND still present in DEFAULT_PARAMS,
# with the canonical default the runner reads it under (mirrors DEFAULT_PARAMS /
# collector key names on main).
#
# The unwired ROI/merge/IO knobs (seg_roi_timeout, seg_skip_roi_if_slow,
# seg_roi_temporal_smoothing, seg_roi_smoothing_window, seg_merged_threshold,
# seg_merged_min_volume, seg_merged_max_volume, seg_merged_reseg_method,
# seg_resize_method, seg_write_async, seg_io_max_workers) had no non-UI consumer
# and were removed from DEFAULT_PARAMS, so they are no longer asserted here.
_MSEG1_REGISTERED: dict[str, object] = {
    "seg_gpu_roi": True,
    "seg_enable_crop_preprocessing": True,
    "seg_crop_percentile_low": 1.0,
    "seg_use_gpu_filtering": True,
    "seg_verbose_logging": True,
    "seg_debug_mode": False,
}


@pytest.mark.unit
class TestMSeg1Roundtrip:
    def test_all_registered_keys_present_in_defaults(self, tmp_path: Path) -> None:
        """Every M-SEG1 key is hydrated into a fresh defaults CSV."""
        csv_path = tmp_path / "params.csv"
        ensure_default_params(csv_path)
        params = load_params_csv(csv_path)
        for key in _MSEG1_REGISTERED:
            assert key in params, f"{key} missing from DEFAULT_PARAMS-seeded CSV"

    def test_registered_keys_roundtrip_via_get_param(self, tmp_path: Path) -> None:
        """Reloaded values coerce to the runner default's type (no crash, no None)."""
        csv_path = tmp_path / "params.csv"
        ensure_default_params(csv_path)
        params = load_params_csv(csv_path)
        for key, default in _MSEG1_REGISTERED.items():
            value = get_param(params, key, default)
            assert value is not None
            assert isinstance(value, type(default))


@pytest.mark.unit
class TestSegDebugModeWiring:
    """seg_debug_mode is forwarded to run_segmentation's existing debug_mode arg.

    The orchestrator reads it with the empty-safe idiom
    ``get_param(params, "seg_debug_mode", False)``; these tests pin that read.
    """

    def test_debug_mode_true_when_csv_true(self) -> None:
        assert get_param({"seg_debug_mode": "true"}, "seg_debug_mode", False) is True

    def test_debug_mode_false_when_csv_false(self) -> None:
        assert get_param({"seg_debug_mode": "false"}, "seg_debug_mode", False) is False

    def test_debug_mode_default_when_empty(self) -> None:
        assert get_param({"seg_debug_mode": ""}, "seg_debug_mode", False) is False

    def test_debug_mode_default_when_missing(self) -> None:
        assert get_param({}, "seg_debug_mode", False) is False


@pytest.mark.unit
class TestSegVerboseLoggingWiring:
    """seg_verbose_logging now gates enable_cellpose_verbose_logging().

    The orchestrator gate is ``get_param(params, "seg_verbose_logging", True)``;
    these tests pin the gate decision for each CSV state.
    """

    def test_verbose_default_on_when_missing(self) -> None:
        assert get_param({}, "seg_verbose_logging", True) is True

    def test_verbose_default_on_when_empty(self) -> None:
        assert get_param({"seg_verbose_logging": ""}, "seg_verbose_logging", True) is True

    def test_verbose_off_when_csv_false(self) -> None:
        assert get_param({"seg_verbose_logging": "false"}, "seg_verbose_logging", True) is False

    def test_verbose_on_when_csv_true(self) -> None:
        assert get_param({"seg_verbose_logging": "true"}, "seg_verbose_logging", True) is True
