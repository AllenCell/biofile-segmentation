"""The GUI track page and ``bfs batch`` must build the same TrackingRequest from one CSV.

``run_tracking_action`` built its request inline and omitted ``max_gap_length`` and
``gap_closing``, so a CSV ``track_max_gap=6`` ran at the dataclass default of 3 from
the GUI while ``bfs batch`` (``params_to_tracking_request``) honoured it. On the Fig 5
lattice masks that was 395 tracks against 372 and one identity check lost.

These tests drive the real page action (Streamlit stubbed out) and compare EVERY
``TrackingRequest`` field against the adapter for CSVs carrying a non-default value
for every key the adapter reads. The key set is recorded from the adapter itself, not
hand-listed, so a key added there is covered here without editing this file.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bfs2.adapters import params_to_tracking_request
from bfs2.types import TrackingRequest

MASKS_FOLDER = "segmented/nuc_masks"

# Pixel-domain run. Voxel sizes are absent so `anisotropy_ratio` is the Z scale.
_PIXEL_CSV: dict[str, str] = {
    "anisotropy_ratio": "2.5",
    "phenotype_split": "TRUE",
    "phenotype_split_confidence": "0.8",
    "phenotype_split_predictions": "/tmp/preds.csv",
    "phenotype_split_transitions": "interphase->prophase",
    "track_allow_division": "FALSE",
    "track_anisotropy": "FALSE",
    "track_appearance_weight": "0.07",
    "track_bead_fiducial_max_drift_um": "2.5",
    "track_bead_fiducial_min_nucleus_dist_um": "12",
    "track_bead_filter": "TRUE",
    "track_bead_image_folder": "/tmp/beads",
    "track_bead_keep_fiducials": "8",
    "track_bead_max_motion_um": "3.0",
    "track_bead_max_um3": "550",
    "track_bead_min_intensity": "120",
    "track_bead_min_run": "4",
    "track_bead_min_track_frames": "40",
    "track_chunk_frames": "16",
    "track_compact_ids": "TRUE",
    "track_continuation_max_dist_um": "12.5",
    "track_continuation_max_gap": "3",
    "track_continuation_ratio_hi": "1.5",
    "track_continuation_ratio_lo": "0.6",
    "track_daughter_max_distance_factor": "2.5",
    "track_daughter_volume_ratio_max": "2.5",
    "track_debug": "TRUE",
    "track_dist_weight_in_cost": "0.11",
    "track_division_recovery": "TRUE",
    "track_division_recovery_conservation_hi": "1.3",
    "track_division_recovery_conservation_lo": "0.55",
    "track_division_recovery_max_dist_um": "12.5",
    "track_division_recovery_ratio_max": "1.6",
    "track_division_birth_order": "TRUE",
    "track_sister_refusion_max_frames": "10",
    "track_reclaim_stolen_daughters": "TRUE",
    "track_reclaim_lag_frames": "2",
    "track_merge_hidden_max_frames": "7",
    "track_merge_hidden_newborn_daughters": "TRUE",
    "track_end_after": "4",
    "track_export_geff": "FALSE",
    "track_fragment_correction": "TRUE",
    "track_fragment_max_frames": "6",
    "track_fragment_max_um3": "650",
    "track_fragment_rejoin": "TRUE",
    "track_fragment_union_max_um3": "1700",
    "track_gap_closing": "FALSE",
    "track_gap_frames": "4",
    "track_global_window": "9",
    "track_gpu_auto_tune": "FALSE",
    "track_gpu_devices": "0,1",
    "track_gpu_slots_per_device": "3",
    "track_intensity_image_folder": "/tmp/preprocessed",
    "track_link_model": "none",
    "track_mask_channel_index": "2",
    "track_masks_folder": MASKS_FOLDER,
    "track_max_displacement": "40.0",
    "track_max_gap": "6",
    "track_max_gap_dist": "150.0",
    "track_max_gap_frac": "0.4",
    "track_max_jump_factor": "2.2",
    "track_max_length": "150",
    "track_max_z_step": "7.5",
    "track_merge_continuations": "TRUE",
    "track_merge_split": "TRUE",
    "track_merge_split_min_history": "7",
    "track_merge_split_min_own_median": "1.6",
    "track_merge_split_next_frame": "TRUE",
    "track_merge_split_backward": "TRUE",
    "track_merge_split_clean_cut": "TRUE",
    "track_write_corrected_masks": "TRUE",
    "track_method": "hybrid",
    "track_mitotic_resplit": "TRUE",
    "track_mitotic_resplit_image_folder": "/tmp/mitotic",
    "track_lineage_override_csv": "/tmp/curated/object_id_to_track_id.csv",
    "track_min_displacement": "1.5",
    "track_min_division_separation": "9",
    "track_min_length": "3",
    "track_min_overlap_fraction": "0.09",
    "track_min_track_length_for_mitosis": "5",
    "track_min_volume_um3": "150",
    "track_mitosis_cost_threshold": "0.83",
    "track_mitosis_phenotype_validation": "TRUE",
    "track_mitosis_volume_percentile": "30",
    "track_motion_weight": "0.2",
    "track_ooc": "TRUE",
    "track_ooc_ram_gb": "2.5",
    "track_outlier_k_sigma": "4.5",
    "track_output_format": "hdf5",
    "track_physical_units": "FALSE",
    "track_prefetch": "5",
    "track_remove_div_artifacts": "TRUE",
    "track_remove_edge": "TRUE",
    "track_remove_incomplete": "TRUE",
    "track_save_costs": "TRUE",
    "track_save_lineage": "FALSE",
    "track_save_merged_masks": "TRUE",
    "track_save_mitosis_masks": "TRUE",
    "track_save_tracked_masks": "FALSE",
    "track_search_radius": "33.0",
    "track_size_weight": "0.45",
    "track_skip_existing": "TRUE",
    "track_split_on_outlier_step": "FALSE",
    "track_start_before": "11",
    "track_use_gpu": "FALSE",
    "track_workers": "3",
}

# Physical-units run: the micrometre keys, the voxel sizes and the single-device and
# nuclei-channel fallbacks are only read on this branch (or when their override is blank).
_PHYSICAL_CSV: dict[str, str] = {
    **{k: v for k, v in _PIXEL_CSV.items() if k not in ("track_mask_channel_index", "track_gpu_devices")},
    "track_physical_units": "TRUE",
    "track_search_radius_um": "9.5",
    "track_max_gap_dist_um": "44.0",
    "voxel_xy_um": "0.145",
    "voxel_z_um": "0.29",
    "nuclei_channel_index": "3",
    "track_gpu_device": "1",
    "track_use_gpu": "TRUE",
}

# Fields the page resolves from things a CSV cannot express (the file list), or that
# are not mapped from any CSV key at all. Everything else must come from the CSV.
_NOT_CSV_DRIVEN = {
    "analysis_id",
    "run_id",
    "config_path",
    "config_hash",
    "project_root",
    "dry_run",
    "raw_dir",
    "channel",
    "auto_anisotropy",
    "selected_scene_keys",
}


class _ReadRecorder(dict):
    """A params dict that records every key the adapter looks up."""

    def __init__(self, *args):
        super().__init__(*args)
        self.seen: set[str] = set()

    def __contains__(self, key):
        self.seen.add(key)
        return super().__contains__(key)

    def __getitem__(self, key):
        self.seen.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.seen.add(key)
        return super().get(key, default)


def _dirs(project_root: Path) -> tuple[Path, Path]:
    from bfs2.utils.folder_naming import get_track_folder_name

    masks_dir = project_root / MASKS_FOLDER
    return masks_dir, project_root / "tracked" / get_track_folder_name(MASKS_FOLDER.replace("segmented/", ""))


def _headless(csv: dict[str, str], project_root: Path) -> TrackingRequest:
    masks_dir, output_dir = _dirs(project_root)
    return params_to_tracking_request(dict(csv), masks_dir=masks_dir, output_dir=output_dir)


def _gui(csv: dict[str, str], project_root: Path, monkeypatch, *, refused: list | None = None) -> TrackingRequest:
    """Run the real Track page action with Streamlit and the job runner stubbed out.

    With ``refused`` given, a page that stops before run_tracking is not a failure: its
    st.error messages are appended there and None is returned."""
    import bfs2.api
    import bfs2.ui.streamlit_app.params as params_mod
    import bfs2.ui.streamlit_app.widget_collectors as collectors
    import bfs2.utils.scene_selection as scene_selection
    from bfs2.ui.streamlit_app.pages import track

    state = {"project_root": str(project_root), "seg_output_folder": "masks", "dataset_paths": None}
    monkeypatch.setattr(track, "st", MagicMock())
    monkeypatch.setattr(track, "get_state", lambda key, default=None: state.get(key, default))
    monkeypatch.setattr(track, "active_job", lambda *a, **k: None)
    monkeypatch.setattr(collectors, "collect_track_widgets", lambda: {})
    monkeypatch.setattr(params_mod, "batch_update_params", lambda *a, **k: None)
    monkeypatch.setattr(params_mod, "reload_params_from_csv", lambda: dict(csv))
    monkeypatch.setattr(scene_selection, "get_selected_scene_keys", lambda _df: None)

    captured: dict[str, object] = {}

    def _fake_run_tracking(request, **_kwargs):
        captured["request"] = request
        return SimpleNamespace(success=True, error_message=None, num_tracks=0, to_dict=dict)

    def _fake_start_or_attach(_stage, _root, worker, **_kwargs):
        worker(SimpleNamespace(update=lambda **k: None, log=lambda *a: None))

    monkeypatch.setattr(bfs2.api, "run_tracking", _fake_run_tracking)
    monkeypatch.setattr(track, "start_or_attach", _fake_start_or_attach)

    track.run_tracking_action({})
    if refused is not None and "request" not in captured:
        refused.extend(str(call.args[0]) for call in track.st.error.call_args_list)
        return None  # type: ignore[return-value]
    assert "request" in captured, "the page never reached run_tracking; its st.error calls: " + repr(
        track.st.error.call_args_list
    )
    return captured["request"]  # type: ignore[return-value]


def _differences(a: TrackingRequest, b: TrackingRequest) -> list[str]:
    skip = {"analysis_id", "run_id", "config_hash"}  # generated per instance
    return [
        f"{f.name}: headless={getattr(a, f.name)!r} gui={getattr(b, f.name)!r}"
        for f in dataclasses.fields(TrackingRequest)
        if f.name not in skip and getattr(a, f.name) != getattr(b, f.name)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("csv", [_PIXEL_CSV, _PHYSICAL_CSV], ids=["pixel", "physical_units"])
def test_gui_and_headless_tracking_requests_agree_on_every_field(csv, tmp_path, monkeypatch):
    """Every TrackingRequest field, not a hand-picked list: a gap here is a GUI run that
    silently differs from `bfs batch` on the same CSV."""
    headless = _headless(csv, tmp_path)
    gui = _gui(csv, tmp_path, monkeypatch)
    differing = _differences(headless, gui)
    assert not differing, "GUI track page and `bfs batch` disagree on:\n  " + "\n  ".join(differing)
    # The fields that started this: the CSV's gap settings must reach the GUI run.
    assert gui.max_gap_length == 6 and gui.gap_closing is False


@pytest.mark.unit
def test_parity_fixtures_cover_every_key_the_adapter_reads(tmp_path):
    """Guard on the guard: a key the adapter reads but no fixture sets would compare
    default against default and pass vacuously. The key set is recorded from the adapter."""
    masks_dir, output_dir = _dirs(tmp_path)
    read: set[str] = set()
    for csv in (_PIXEL_CSV, _PHYSICAL_CSV):
        recorder = _ReadRecorder(csv)
        params_to_tracking_request(recorder, masks_dir=masks_dir, output_dir=output_dir)
        read |= recorder.seen
    covered = set(_PIXEL_CSV) | set(_PHYSICAL_CSV)
    # Legacy spellings the shared voxel resolver also accepts; the fixtures set the
    # canonical voxel_xy_um / voxel_z_um, which win over them.
    read -= {
        "pixel_size_xy",
        "pixel_size_z",
        "pixel_xy",
        "pixel_z",
        "voxel_size_x_um",
        "voxel_size_xy_um",
        "voxel_size_z",
        "voxel_size_z_um",
    }
    assert not read - covered, f"adapter reads keys no parity fixture sets: {sorted(read - covered)}"


@pytest.mark.unit
def test_parity_fixtures_move_every_csv_driven_field_off_its_default(tmp_path):
    """Each CSV-driven TrackingRequest field must be non-default in at least one fixture,
    otherwise both builders could ignore the CSV for it and still agree."""
    defaults = {
        f.name: (f.default if f.default is not dataclasses.MISSING else f.default_factory())  # type: ignore[misc]
        for f in dataclasses.fields(TrackingRequest)
    }
    requests = [_headless(csv, tmp_path) for csv in (_PIXEL_CSV, _PHYSICAL_CSV)]
    path_fields = {"masks_dir", "output_dir"}
    stuck = [
        name
        for name, default in defaults.items()
        if name not in _NOT_CSV_DRIVEN | path_fields and all(getattr(r, name) == default for r in requests)
    ]
    # Fields no CSV key maps onto stay at their default by construction; list them
    # so a newly mapped one has to be added to a fixture rather than slip through.
    unmapped = {
        "cost_function",
        "iou_threshold",
        "shape_weight",
        "overlap_weight",
        "normalize_costs",
        "max_daughters",
        "division_size_ratio",
        "division_distance_factor",
        "use_intensity_drop",
        "mitosis_phenotype_predictions",
        "max_merge_parents",
        "use_ortools",
        "max_objects_per_frame",
        "detect_mitosis",
        "mitosis_min_area_ratio",
        "mitosis_max_area_ratio",
    }
    assert sorted(set(stuck) - unmapped) == [], "fixtures leave these CSV-driven fields at the default"
    assert sorted(unmapped - set(stuck)) == [], "now mapped from the CSV; remove from `unmapped`"


@pytest.mark.unit
def test_headless_tracking_request_reads_the_debug_mask_toggles(tmp_path):
    """The Track page's merged/mitosis debug-mask checkboxes are registered CSV keys;
    `bfs batch` must honour them too, not only the GUI."""
    request = _headless({"track_save_merged_masks": "TRUE", "track_save_mitosis_masks": "TRUE"}, tmp_path)
    assert request.save_merged_masks is True and request.save_mitosis_masks is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("csv", "expected"),
    [
        ({"track_gpu_devices": "auto"}, [0, 1]),
        ({"track_gpu_devices": "", "track_gpu_device": "auto"}, [0, 1]),
        ({}, [0, 1]),
        ({"track_gpu_devices": "1"}, [1]),
        ({"track_gpu_devices": "", "track_gpu_device": "1"}, [1]),
    ],
)
def test_headless_tracking_request_expands_auto_gpu_devices(csv, expected, tmp_path, monkeypatch):
    """`auto` (the registry default) means every detected GPU, as the Track page always
    did; the adapter collapsed it to device 0, so routing the page through the adapter
    would otherwise have cost GUI runs their second GPU."""
    import bfs2.utils.gpu_scheduler as gpu_scheduler

    monkeypatch.setattr(gpu_scheduler, "detect_available_gpu_count", lambda: 2)
    assert _headless(csv, tmp_path).gpu_devices == expected


@pytest.mark.unit
def test_gui_refuses_to_track_when_z_sampling_is_undefined(tmp_path, monkeypatch):
    """The adapter keeps an isotropic z_scale of 1.0 in pixel mode when neither voxel sizes
    nor anisotropy_ratio are set; the Track page always refused that run, and routing it
    through the adapter must not turn the refusal into a silent isotropic one."""
    csv = {k: v for k, v in _PIXEL_CSV.items() if k != "anisotropy_ratio"}
    errors: list[str] = []
    assert _gui(csv, tmp_path, monkeypatch, refused=errors) is None
    assert any("Pixel sampling is undefined" in message for message in errors), errors


# Registered tracking keys that are not TrackingRequest inputs: Visualize-page display
# settings, folder pickers the page resolves into masks_dir/output_dir, and keys the
# tracking orchestrator or the Track page widgets read from params directly.
# track_profile is resolved into the other tracking rows (bfs2/tracking/profiles.py)
# before the request is built, by the Track page and `bfs batch` alike.
_REGISTERED_NOT_REQUEST_FIELDS = {
    "track_profile",
    "track_color_by",
    "track_fps",
    "track_show_ids",
    "track_tail",
    "track_metrics",
    "track_input_source",
    "track_masks_folder",
    "track_output_folder",
    "track_dump_diagnostics",
    "track_mitosis_detection",
}


@pytest.mark.unit
def test_every_registered_tracking_key_reaches_the_request_builder(tmp_path):
    """Registry-derived: a registered tracking key that the shared builder never reads is
    dropped by BOTH the GUI and `bfs batch`, and the parity test above cannot see it
    (both sides agree on the default). New keys must be mapped or listed above."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {
        row["Parameter"]
        for row in DEFAULT_PARAMS
        if row["Parameter"].startswith("track_") or row["Stage"] == "tracking"
    }
    masks_dir, output_dir = _dirs(tmp_path)
    read: set[str] = set()
    for csv in (_PIXEL_CSV, _PHYSICAL_CSV):
        recorder = _ReadRecorder(csv)
        params_to_tracking_request(recorder, masks_dir=masks_dir, output_dir=output_dir)
        read |= recorder.seen
    unread = registered - read - _REGISTERED_NOT_REQUEST_FIELDS
    assert not unread, f"registered tracking keys the request builder ignores: {sorted(unread)}"
    assert not _REGISTERED_NOT_REQUEST_FIELDS - registered, "no longer registered; drop from the allowlist"
