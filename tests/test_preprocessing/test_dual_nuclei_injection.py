"""Tests for dual nuclei auto-injection into per-stage channel lists."""

from __future__ import annotations

import pytest

from bfs2.preprocessing.orchestrator import _ensure_dual_nuclei_stage_channels


@pytest.mark.unit
def test_ensure_dual_nuclei_noop_when_disabled() -> None:
    """When nuclei_merge_enabled is False, per-stage channel lists should be unchanged."""
    params = {
        "nuclei_merge_enabled": "False",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "denoise_channels": "0",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0"


@pytest.mark.unit
def test_ensure_dual_nuclei_noop_when_secondary_unset() -> None:
    """When secondary channel index is -1, per-stage channel lists should be unchanged."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "-1",
        "denoise_channels": "0",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0"


@pytest.mark.unit
def test_ensure_dual_nuclei_adds_missing_secondary_channel() -> None:
    """Missing secondary channel should be injected into every per-stage channel list."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "denoise_channels": "0",
        "zatt_channels": "0",
        "blackref_channels": "0",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0,2"
    assert params["zatt_channels"] == "0,2"
    assert params["blackref_channels"] == "0,2"


@pytest.mark.unit
def test_ensure_dual_nuclei_preserves_all_keyword() -> None:
    """When the user selected 'all', leave untouched — both channels are already in."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "denoise_channels": "all",
        "zatt_channels": "all",
        "blackref_channels": "all",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "all"
    assert params["zatt_channels"] == "all"
    assert params["blackref_channels"] == "all"


@pytest.mark.unit
def test_ensure_dual_nuclei_preserves_other_user_channels() -> None:
    """User-selected channel 3 should remain alongside injected 0 + 2."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "denoise_channels": "3",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0,2,3"


@pytest.mark.unit
def test_ensure_dual_nuclei_no_change_when_both_already_present() -> None:
    """When both nuclei channels are already in the stage list, nothing should change."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "denoise_channels": "0,2,4",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0,2,4"
