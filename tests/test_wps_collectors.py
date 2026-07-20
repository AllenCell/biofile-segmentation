"""WPS collector key-canonicalization tests (WPS-H6, H9, H13, H19).

These tests assert that the widget collectors emit *canonical* registry keys
(the names the runners/orchestrator actually consume) rather than the derived
UI widget keys.  They also prove the full GUI->CSV->reload->get_param loop for
the renamed/added keys using bfs2.config.params_io.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bfs2.config.params_io import get_param, load_params_csv, update_params_in_csv
from bfs2.ui.streamlit_app import widget_collectors


class _FakeSessionState(dict):
    """Minimal stand-in for streamlit's SessionStateProxy (dict-like)."""


def _patched_collector(collect_fn, session: dict):
    fake = _FakeSessionState(session)
    fake.setdefault("params", {})
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        return collect_fn()


@pytest.mark.unit
def test_collect_segment_drops_seg_gpu_devices_select():
    """WPS-H6: collector must not persist the derived multiselect key."""
    session = {
        "seg_gpu_devices_select": ["GPU 0 (RTX)", "GPU 1 (RTX)"],
        "seg_gpu_devices": "0,1",
        "seg_gpu_device": "0",
    }
    values = _patched_collector(widget_collectors.collect_segment_widgets, session)
    assert "seg_gpu_devices_select" not in values
    assert values["seg_gpu_devices"] == "0,1"
    assert values["seg_gpu_device"] == "0"


@pytest.mark.unit
def test_collect_track_drops_pheno_split_emits_phenotype_split():
    """WPS-H9: collector emits canonical phenotype_split_* keys, not pheno_split_*."""
    session = {
        "pheno_split_preset": "Mitotic -> Interphase",
        "pheno_split_confidence": 0.75,
    }
    values = _patched_collector(widget_collectors.collect_track_widgets, session)
    # No orphan UI keys leak through.
    assert not any(k.startswith("pheno_split_") for k in values)
    # Canonical keys present and mapped.
    assert values["phenotype_split_confidence"] == "0.75"
    assert values["phenotype_split_transitions"] == (
        "late_anaphase:interphase,telophase:interphase,cytokinesis:interphase,mitotic:interphase"
    )


@pytest.mark.unit
def test_collect_track_phenotype_split_custom_labels():
    """WPS-H9: Custom preset derives the from:to transition string from labels."""
    session = {
        "pheno_split_preset": "Custom",
        "pheno_split_from_labels": ["mitotic"],
        "pheno_split_to_labels": ["interphase", "mitotic"],
        "pheno_split_confidence": 0.5,
    }
    values = _patched_collector(widget_collectors.collect_track_widgets, session)
    # f == t pair is dropped; only mitotic:interphase remains.
    assert values["phenotype_split_transitions"] == "mitotic:interphase"


@pytest.mark.unit
def test_collect_postprocessing_uses_canonical_tiff_targets_key():
    """WPS-H13: collector key is post_selected_tiff_targets, not _folders."""
    session = {
        "post_selected_tiff_targets": ["preprocessed/S0", "preprocessed/S1"],
    }
    values = _patched_collector(widget_collectors.collect_postprocessing_widgets, session)
    assert "post_selected_tiff_folders" not in values
    # Canonical key is pipe-delimited per _collect_from_session.
    assert values["post_selected_tiff_targets"] == "preprocessed/S0|preprocessed/S1"


@pytest.mark.unit
def test_collect_load_data_includes_h19_keys():
    """WPS-H19: the three Apply-set keys are collected so they don't go stale."""
    session = {
        "nuclei_channel_index_secondary": "2",
        "tiff_scene_layout": "single_file_per_scene",
        "tiff_filename_regex": r"S(?P<scene>\d+)_T(?P<t>\d+)",
    }
    values = _patched_collector(widget_collectors.collect_load_data_widgets, session)
    assert values["nuclei_channel_index_secondary"] == "2"
    assert values["tiff_scene_layout"] == "single_file_per_scene"
    assert values["tiff_filename_regex"] == r"S(?P<scene>\d+)_T(?P<t>\d+)"


@pytest.mark.unit
def test_phenotype_split_transitions_roundtrip(tmp_path):
    """WPS-H9 round-trip: persisted transition string reloads via get_param."""
    csv_path = tmp_path / "params.csv"
    transitions = "mitotic:interphase"
    update_params_in_csv(
        csv_path,
        {
            "phenotype_split_transitions": transitions,
            "phenotype_split_confidence": "0.75",
        },
        stage_hint="track",
    )
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "phenotype_split_transitions", "") == transitions
    assert get_param(reloaded, "phenotype_split_confidence", 0.5) == 0.75


@pytest.mark.unit
def test_post_selected_tiff_targets_roundtrip(tmp_path):
    """WPS-H13 round-trip: canonical key persists and reloads intact."""
    csv_path = tmp_path / "params.csv"
    value = "preprocessed/S0|preprocessed/S1"
    update_params_in_csv(csv_path, {"post_selected_tiff_targets": value}, stage_hint="postprocess")
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "post_selected_tiff_targets", "") == value


@pytest.mark.unit
def test_h19_keys_roundtrip(tmp_path):
    """WPS-H19 round-trip: the three load-data keys survive CSV reload."""
    csv_path = tmp_path / "params.csv"
    updates = {
        "nuclei_channel_index_secondary": "2",
        "tiff_scene_layout": "single_file_per_scene",
        "tiff_filename_regex": r"S(?P<scene>\d+)_T(?P<t>\d+)",
    }
    update_params_in_csv(csv_path, updates, stage_hint="io")
    reloaded = load_params_csv(csv_path)
    for key, expected in updates.items():
        assert get_param(reloaded, key, "") == expected
