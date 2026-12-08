"""WPS Phase-2 collector tests (WPS-M-S3, M-SEG2, M-TRK5, M-POST3).

These tests assert the Phase-2 collector remediation:

* M-S3  — `_collect_from_session` reconcile decision (mode E): a freshly-edited
          live widget must win over the stale params-dict value, while an
          un-edited (non-string mirror) value still hydrates from params.
* M-SEG2 — the legacy `seg_nuclei_2d_*` / `seg_cell_2d_*` collector entries are
          dropped (they have no widget producer and can stale-overwrite).
* M-TRK5 — the phantom `track_*` collector keys (no widget, no registry row) are
          removed; genuinely-consumed keys are kept.
* M-POST3 — the previously-omitted registered conversion/manifest keys are now
          collected so collect+save persists them.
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


def _collect(session: dict, params: dict, keys: list[str]) -> dict[str, str]:
    """Run _collect_from_session with an explicit session + params dict."""
    fake = _FakeSessionState(session)
    fake["params"] = params
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        return widget_collectors._collect_from_session(keys)


# ---------------------------------------------------------------------------
# M-S3 — sticky-override reconcile decision (mode E)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_reconcile_fresh_string_widget_wins_over_stale_params():
    """M-S3: a just-edited string widget must NOT be reverted to the old params value.

    String-typed session values are kept in sync by set_param(); a divergence
    therefore means the widget itself was freshly edited and is the fresher value.
    """
    session = {"seg_nuclei_method": "cyto3"}  # user just changed the dropdown
    params = {"seg_nuclei_method": "nuclei"}  # stale CSV-backed value
    values = _collect(session, params, ["seg_nuclei_method"])
    assert values["seg_nuclei_method"] == "cyto3"


@pytest.mark.unit
def test_reconcile_stale_nonstring_mirror_hydrates_from_params():
    """M-S3: a non-string mirror (bool/int) that set_param could not update is stale.

    For non-string session values the params dict is the fresher source (it is
    updated by an aliased widget's on_change even when the mirror is not), so the
    params value should win.
    """
    # bool mirror left stale by an aliased on_change; params has the fresh value
    session_bool = {"seg_run_cyto": False}
    params_bool = {"seg_run_cyto": "true"}
    values = _collect(session_bool, params_bool, ["seg_run_cyto"])
    assert values["seg_run_cyto"] == "true"

    # int mirror left stale; params holds the fresher value
    session_int = {"seg_nuclei_min_size": 100}
    params_int = {"seg_nuclei_min_size": "250"}
    values = _collect(session_int, params_int, ["seg_nuclei_min_size"])
    assert values["seg_nuclei_min_size"] == "250"


@pytest.mark.unit
def test_reconcile_unchanged_string_widget_matches_params():
    """M-S3: when string widget and params agree, the value hydrates unchanged."""
    session = {"seg_nuclei_method": "nuclei"}
    params = {"seg_nuclei_method": "nuclei"}
    values = _collect(session, params, ["seg_nuclei_method"])
    assert values["seg_nuclei_method"] == "nuclei"


@pytest.mark.unit
def test_reconcile_missing_session_falls_back_to_params():
    """M-S3: a key absent from session_state still hydrates from the params dict."""
    session: dict = {}
    params = {"seg_nuclei_method": "nuclei"}
    values = _collect(session, params, ["seg_nuclei_method"])
    assert values["seg_nuclei_method"] == "nuclei"


# ---------------------------------------------------------------------------
# M-SEG2 — drop legacy seg_*_2d_* collector entries
# ---------------------------------------------------------------------------

_SEG_2D_LEGACY_KEYS = [
    "seg_nuclei_2d_stretch_method",
    "seg_nuclei_2d_enable_percentile_stretch",
    "seg_nuclei_2d_percentile_low",
    "seg_nuclei_2d_percentile_high",
    "seg_nuclei_2d_norm3d",
    "seg_nuclei_2d_invert",
    "seg_cell_2d_stretch_method",
    "seg_cell_2d_enable_percentile_stretch",
    "seg_cell_2d_percentile_low",
    "seg_cell_2d_percentile_high",
    "seg_cell_2d_norm3d",
    "seg_cell_2d_invert",
    # The 3d generation is equally unreachable: select_compartment_preproc_prefix
    # only ever produces seg_stitch_/seg_flow_/seg_cell_stitch_/seg_cell_flow_.
    "seg_nuclei_3d_stretch_method",
    "seg_nuclei_3d_enable_percentile_stretch",
    "seg_nuclei_3d_percentile_low",
    "seg_nuclei_3d_percentile_high",
    "seg_nuclei_3d_norm3d",
    "seg_nuclei_3d_invert",
    "seg_cell_3d_stretch_method",
    "seg_cell_3d_enable_percentile_stretch",
    "seg_cell_3d_percentile_low",
    "seg_cell_3d_percentile_high",
    "seg_cell_3d_norm3d",
    "seg_cell_3d_invert",
]


@pytest.mark.unit
def test_collect_segment_drops_legacy_2d_keys():
    """M-SEG2: legacy seg_*_2d_* keys are not emitted even if present in session."""
    session = dict.fromkeys(_SEG_2D_LEGACY_KEYS, "stale")
    values = _patched_collector(widget_collectors.collect_segment_widgets, session)
    for key in _SEG_2D_LEGACY_KEYS:
        assert key not in values, f"legacy 2D key {key} should not be collected"


@pytest.mark.unit
def test_collect_segment_keeps_live_preprocessing_keys():
    """The live prefix families (seg_stitch_*/seg_flow_*) are still collected."""
    session = {
        "seg_stitch_stretch_method": "percentile",
        "seg_flow_invert": True,
        "seg_stitch_noise_floor_scale": "2.5",
        "seg_flow_smooth_radius": "1",
    }
    values = _patched_collector(widget_collectors.collect_segment_widgets, session)
    assert values["seg_stitch_stretch_method"] == "percentile"
    assert values["seg_flow_invert"] == "true"
    assert values["seg_stitch_noise_floor_scale"] == "2.5"
    assert values["seg_flow_smooth_radius"] == "1"
    # cell family too — the Save buttons rebuild params from this sweep
    session = {"seg_cell_stitch_noise_floor_min": "0.1", "seg_cell_flow_sharpen_radius": "2"}
    values = _patched_collector(widget_collectors.collect_segment_widgets, session)
    assert values["seg_cell_stitch_noise_floor_min"] == "0.1"
    assert values["seg_cell_flow_sharpen_radius"] == "2"


# ---------------------------------------------------------------------------
# M-TRK5 — remove phantom track collector keys (no widget, no registry row)
# ---------------------------------------------------------------------------

_TRACK_PHANTOM_KEYS = [
    "track_cost_weights",
    "track_shape_weight",
    "track_overlap_weight",
    "track_normalize_costs",
    "track_min_track_length",
    "track_max_workers",
    "track_solver_time_limit",
    "track_z_scale",
    "track_relabel_cyto",
    "track_nuc_cell_enforcement",
    "track_post_filter_enabled",
    "track_post_filter_min_length",
    "track_post_filter_max_gap",
    "track_post_filter_smooth",
    "track_post_filter_smooth_window",
    "track_min_div_interval",
    "track_max_daughters",
    "track_div_size_ratio",
    "track_div_dist_factor",
    "track_div_intensity_drop",
    "track_max_merge_parents",
    # Vestigial pre-2.0 Hungarian cost-model knobs. Their only reader was the
    # dead params_to_tracking_request adapter path; the live IoU-overlap cost
    # uses track_dist_weight_in_cost / track_size_weight / track_motion_weight.
    "track_distance_weight",
    "track_intensity_weight",
    "track_division_penalty",
    "track_allow_merge",
    "track_merge_penalty",
    # Dead widget keys with no live consumer (removed from collector + registry).
    # api base_params (a request-derived literal) never forwarded these, and no
    # orchestrator/adapter reads them: track_max_tracking_distance is unread;
    # the rest are save/logging flags. track_mitosis_detection is NOT here: it
    # stays registered because .claude/skills/tune-tracking reads it from the
    # params CSV, and save_params_csv_simple drops unregistered rows on save.
    "track_max_tracking_distance",
    "track_save_visualization",
    "track_save_data",
    "track_save_csv",
    "track_verbose_logging",
    "track_debug_mode",
    "track_async_io",
    "track_io_workers",
    # Gap-distance rows no tracking code read: gap closing gates on the search radius.
    "track_max_gap_dist",
    "track_max_gap_dist_um",
]


@pytest.mark.unit
def test_collect_track_drops_phantom_keys():
    """M-TRK5: phantom track keys are never emitted even when stale in session."""
    session = dict.fromkeys(_TRACK_PHANTOM_KEYS, "stale")
    values = _patched_collector(widget_collectors.collect_track_widgets, session)
    for key in _TRACK_PHANTOM_KEYS:
        assert key not in values, f"phantom track key {key} should not be collected"


@pytest.mark.unit
def test_track_phantom_keys_absent_from_registry():
    """M-TRK5: confirm the removed keys really have no DEFAULT_PARAMS row."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {entry["Parameter"] for entry in DEFAULT_PARAMS}
    for key in _TRACK_PHANTOM_KEYS:
        assert key not in registered, f"{key} is registered — do not treat as phantom"


# ---------------------------------------------------------------------------
# Param-audit B1 — dead registered keys removed (zero readers anywhere)
# ---------------------------------------------------------------------------

_B1_REMOVED_KEYS = [
    "crop_mode",  # was collected (preprocess + load_data) but nothing wrote or read it
    "pipeline_run_visualize",  # steps-tab toggle removed long ago; no reader
    "pipeline_scenes",  # pure widget-state key; pipeline_selected_scenes is the persisted one
    "seg_lf_nuclei",  # replaced by the unified input-source approach
    "seg_lf_cell",
]


@pytest.mark.unit
def test_collectors_drop_b1_removed_keys():
    """Stale session values for the removed keys are never collected."""
    session = dict.fromkeys(_B1_REMOVED_KEYS, "stale")
    for collector in (
        widget_collectors.collect_preprocess_widgets,
        widget_collectors.collect_load_data_widgets,
        widget_collectors.collect_segment_widgets,
    ):
        values = _patched_collector(collector, session)
        for key in _B1_REMOVED_KEYS:
            assert key not in values, f"removed key {key} still collected by {collector.__name__}"


@pytest.mark.unit
def test_b1_removed_keys_absent_from_registry():
    """Confirm the removed keys really have no DEFAULT_PARAMS row."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {entry["Parameter"] for entry in DEFAULT_PARAMS}
    for key in _B1_REMOVED_KEYS:
        assert key not in registered, f"{key} is registered — remove it or drop it from this list"


# ---------------------------------------------------------------------------
# Param-audit B2 — dead widgets deleted (their toggles mapped to nothing)
# ---------------------------------------------------------------------------

_B2_REMOVED_KEYS = [
    "seg_multi_roi_min_gap_vox",  # the multi-ROI API has no gap concept (only min_size)
    "seg_save_individual_slices",  # no writer support existed
    "seg_save_3d_masks",  # 3D masks are the core output; the writer is unconditional
    "pipeline_checkpoints",  # stage resume runs off pipeline_continue_from
    # Track D
    "feat_mask_type",  # zero readers; compartments/feat_compartment_encoding are the live concept
    "seg_custom_input_path",  # unreachable legacy input override; unified input-source replaced it
]


@pytest.mark.unit
def test_collect_segment_drops_b2_removed_keys():
    """Stale session values for the deleted widgets are never collected."""
    session = dict.fromkeys(_B2_REMOVED_KEYS, "stale")
    for collector in (
        widget_collectors.collect_segment_widgets,
        widget_collectors.collect_features_widgets,
    ):
        values = _patched_collector(collector, session)
        for key in _B2_REMOVED_KEYS:
            assert key not in values, f"removed key {key} still collected by {collector.__name__}"


@pytest.mark.unit
def test_b2_removed_keys_absent_from_registry():
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {entry["Parameter"] for entry in DEFAULT_PARAMS}
    for key in _B2_REMOVED_KEYS:
        assert key not in registered, f"{key} is registered — remove it or drop it from this list"


# ---------------------------------------------------------------------------
# M-POST3 — add missing registered conversion/manifest keys to the collector
# ---------------------------------------------------------------------------

_POST3_ADDED_KEYS = [
    "post_chunk_mode",
    "post_full_xy_chunk",
    "post_full_z_chunk",
    "post_compression_backend",
    "post_nvcomp_devices",
    "post_prefetch_readers",
    "post_pyramid_enabled",
    "post_pyramid_levels",
    "post_sharding_enabled",
    "post_shard_z_blocks",
    "post_manifest_grouping",
    "post_include_feature_artifacts",
    "post_include_tracking_artifacts",
    "post_include_classification_artifacts",
    "post_include_performance_report_artifacts",
    "post_include_config_artifacts",
    "post_selected_artifact_items",
    "post_selected_channel_indices",
    "post_layer_name_components",
]


@pytest.mark.unit
def test_collect_postprocessing_includes_conversion_manifest_keys():
    """M-POST3: the previously-omitted registered keys are now collected."""
    session = {
        "post_chunk_mode": "auto",
        "post_full_xy_chunk": True,
        "post_full_z_chunk": False,
        "post_compression_backend": "blosc",
        "post_nvcomp_devices": "0,1",
        "post_prefetch_readers": 4,
        "post_pyramid_enabled": True,
        "post_pyramid_levels": 3,
        "post_sharding_enabled": False,
        "post_shard_z_blocks": 8,
        "post_manifest_grouping": "per_scene",
        "post_include_feature_artifacts": True,
        "post_include_tracking_artifacts": True,
        "post_include_classification_artifacts": False,
        "post_include_performance_report_artifacts": False,
        "post_include_config_artifacts": True,
        "post_selected_channel_indices": "0,1",
        # pipe-delimited multiselects
        "post_selected_artifact_items": ["features.csv", "tracks.csv"],
        "post_layer_name_components": ["Subfolder", "Position"],
    }
    values = _patched_collector(widget_collectors.collect_postprocessing_widgets, session)
    for key in _POST3_ADDED_KEYS:
        assert key in values, f"M-POST3 key {key} should now be collected"
    # bool/value serialization
    assert values["post_full_xy_chunk"] == "true"
    assert values["post_include_config_artifacts"] == "true"
    assert values["post_compression_backend"] == "blosc"
    # pipe-delimited list serialization
    assert values["post_selected_artifact_items"] == "features.csv|tracks.csv"
    assert values["post_layer_name_components"] == "Subfolder|Position"


@pytest.mark.unit
def test_post3_keys_are_all_registered():
    """M-POST3: every added key has a DEFAULT_PARAMS row (no invented keys)."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {entry["Parameter"] for entry in DEFAULT_PARAMS}
    for key in _POST3_ADDED_KEYS:
        assert key in registered, f"M-POST3 key {key} must be registered"


@pytest.mark.unit
def test_post3_key_roundtrips(tmp_path):
    """M-POST3 round-trip: a newly-collected key persists and reloads intact."""
    csv_path = tmp_path / "params.csv"
    update_params_in_csv(
        csv_path,
        {
            "post_compression_backend": "blosc",
            "post_pyramid_levels": "3",
            "post_include_config_artifacts": "true",
        },
        stage_hint="postprocess",
    )
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "post_compression_backend", "") == "blosc"
    assert get_param(reloaded, "post_pyramid_levels", 0) == 3
    assert get_param(reloaded, "post_include_config_artifacts", False) is True


@pytest.mark.unit
def test_post3_pipe_delimited_roundtrip(tmp_path):
    """M-POST3 round-trip: pipe-delimited artifact selection persists intact."""
    csv_path = tmp_path / "params.csv"
    value = "features.csv|tracks.csv"
    update_params_in_csv(csv_path, {"post_selected_artifact_items": value}, stage_hint="postprocess")
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "post_selected_artifact_items", "") == value
