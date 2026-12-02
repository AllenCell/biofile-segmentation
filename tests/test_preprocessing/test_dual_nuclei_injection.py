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


@pytest.mark.unit
@pytest.mark.parametrize("selection", ["0,3", "C3", "C0,C3", "0;3", "[0,3]", "[0, 3]", "[9]", "3,9"])
def test_preflight_plans_the_channels_preprocessing_extracts_after_the_injection(selection) -> None:
    """The preflight and the injection read channels_to_process with extraction's rule, in every form.

    A selection extraction cannot parse ('C3', '0;3') means all channels; the preflight read it as a
    list. A bracketed list ('[0,3]') is a list to extraction; the injection skipped it, so the second
    nuclei channel was never extracted while the preflight reported the merge as ready. A channel the
    data does not have ('[9]') is dropped after the injection, so only the nuclei channels are left.
    """
    from bfs2.config._default_params import DEFAULT_PARAMS
    from bfs2.config.preflight import planned_preprocess_outputs
    from bfs2.preprocessing.raw_extraction import _resolve_channels_to_process

    params = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    params.update(
        channel_count="4",
        nuclei_merge_enabled="True",
        nuclei_channel_index="0",
        nuclei_channel_index_secondary="1",
        channels_to_process=selection,
    )
    injected = dict(params)
    _ensure_dual_nuclei_stage_channels(injected)
    extracted = _resolve_channels_to_process(injected["channels_to_process"], 4)
    assert {0, 1} <= set(extracted), "the merge needs both nuclei channels"
    (raw,) = planned_preprocess_outputs(params)
    assert raw.channels == (*extracted, 4)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("key", "value", "merges"),
    [
        ("nuclei_channel_index_secondary", "1", True),
        ("nuclei_channel_index_secondary", "1.0", True),
        ("nuclei_channel_index", "0.0", True),
        ("nuclei_channel_index_secondary", "1.5", False),
        ("nuclei_channel_index", "2.5", False),
        ("nuclei_channel_index_secondary", "abc", False),
        ("nuclei_channel_index_secondary", "-1", False),
    ],
)
def test_the_injection_the_merge_and_the_preflight_read_the_nuclei_channels_alike(tmp_path, key, value, merges):
    """A spreadsheet writes 1 as '1.0'. The preflight read it as C1 and planned the merged channel, while the
    injection and the merge rejected it, so nothing wrote the merged channel segmentation reads. '1.5' names no
    channel: nothing merges on it, where the preflight truncated it to C1."""
    import numpy as np
    import tifffile

    from bfs2.config.preflight import planned_preprocess_outputs
    from bfs2.preprocessing.orchestrator import _run_dual_nuclei_merge

    params = {
        "channel_count": "4",
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "1",
        "channels_to_process": "0,3",
        key: value,
    }
    injected = dict(params)
    _ensure_dual_nuclei_stage_channels(injected)
    assert (injected["channels_to_process"] == "0,1,3") is merges
    assert (4 in planned_preprocess_outputs(params)[-1].channels) is merges
    scene = tmp_path / "Raw" / "exp_S0"
    scene.mkdir(parents=True)
    for channel in range(4):
        tifffile.imwrite(str(scene / f"exp_S0_C{channel}_T0001.tif"), np.ones((2, 4, 4), dtype=np.uint16))
    assert (_run_dual_nuclei_merge(tmp_path / "Raw", params, [])[0] == 4) is merges


@pytest.mark.unit
def test_a_bracketed_list_holding_both_nuclei_channels_reaches_denoise_as_a_bare_list() -> None:
    """The preflight reads "[0,1]" as a list; denoise splits on commas and fails on "[0", so it must not see brackets."""
    from bfs2.preprocessing.denoise_parallel import resolve_channels_spec

    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "1",
        "denoise_channels": "[0,1]",
        "channels_to_process": "[0, 1, 2]",
    }
    _ensure_dual_nuclei_stage_channels(params)
    assert params["denoise_channels"] == "0,1"
    assert params["channels_to_process"] == "0,1,2"
    assert resolve_channels_spec(params["denoise_channels"], "unused.nd2") == [0, 1]
