from pathlib import Path

import pytest

from bfs2.ui.streamlit_app.pages.track import (
    _gpu_multiselect_defaults,
    _resolve_tracking_mask_selection,
    _scan_tracking_mask_options,
)

_TRACK_PY = Path(__file__).parent.parent / "bfs2" / "ui" / "streamlit_app" / "pages" / "track.py"


@pytest.mark.unit
def test_tracking_ui_omits_dead_controls():
    source = _TRACK_PY.read_text(encoding="utf-8")

    assert 'key="track_use_features"' not in source
    assert 'key="track_chunk_frames"' not in source
    assert 'key="track_prefetch"' not in source
    assert 'key="track_save_lineage"' not in source
    assert 'key="track_save_costs"' not in source


@pytest.mark.unit
def test_gpu_multiselect_defaults_restore_saved_ids():
    gpus = [
        (0, "RTX A6000", 48 * 1024**3),
        (2, "RTX 4090", 24 * 1024**3),
    ]

    default_labels, gpu_id_by_label = _gpu_multiselect_defaults(gpus, "2,0")

    assert gpu_id_by_label == {
        "GPU 0: RTX A6000 (48 GB)": 0,
        "GPU 2: RTX 4090 (24 GB)": 2,
    }
    assert default_labels == [
        "GPU 0: RTX A6000 (48 GB)",
        "GPU 2: RTX 4090 (24 GB)",
    ]


@pytest.mark.unit
def test_resolve_tracking_mask_selection_prefers_explicit_track_masks_folder():
    params = {
        "track_masks_folder": "segmented/FixedOffsetCorrected_Denoised_Crop_3d_flows",
        "track_mask_channel_index": "1",
        "seg_output_folder": "LabelFree_Crop_3d_flows",
    }

    selected_folder, channel_index = _resolve_tracking_mask_selection(params, session_seg_output_folder=None)

    assert selected_folder == "segmented/FixedOffsetCorrected_Denoised_Crop_3d_flows"
    assert channel_index == 1


@pytest.mark.unit
def test_resolve_tracking_mask_selection_falls_back_to_saved_seg_output_folder():
    params = {
        "seg_output_folder": "LabelFree_Crop_3d_flows",
        "lf_nuclei_channel_index": "4",
    }

    selected_folder, channel_index = _resolve_tracking_mask_selection(params, session_seg_output_folder=None)

    assert selected_folder == "segmented/LabelFree_Crop_3d_flows"
    assert channel_index == 4


@pytest.mark.unit
def test_resolve_tracking_mask_selection_honors_saved_track_masks_folder():
    # _is_placeholder_tracking_masks_folder always returns False — any saved
    # track_masks_folder value is treated as an explicit user selection and
    # returned unchanged (CSV values are never silently overwritten).
    params = {
        "track_masks_folder": "segmented/LabelFree",
        "track_mask_channel_index": "2",
        "seg_output_folder": "LabelFree_Crop_3d_flows",
    }

    selected_folder, channel_index = _resolve_tracking_mask_selection(params, session_seg_output_folder=None)

    assert selected_folder == "segmented/LabelFree"
    assert channel_index == 2


@pytest.mark.unit
def test_scan_tracking_mask_options_nuclei_before_cell(tmp_path):
    """Nuclei options should sort before Cell options so the default is nuclei."""
    seg_dir = tmp_path / "segmented" / "TestFolder_3d_flows"
    seg_dir.mkdir(parents=True)

    # Create mock mask files for two channels (nuclei=0, cyto=1)
    for tp in range(3):
        (seg_dir / f"t{tp:03d}_C0_cp_masks.tif").write_bytes(b"")
        (seg_dir / f"t{tp:03d}_C1_cp_masks.tif").write_bytes(b"")

    params = {"nuclei_channel_index": "0", "cyto_channel_index": "1"}
    options = _scan_tracking_mask_options(tmp_path, params)

    display_names = [name for name, _, _ in options]
    assert len(display_names) >= 2
    # Nuclei must appear before Cell
    nuclei_idx = next(i for i, n in enumerate(display_names) if "Nuclei" in n)
    cell_idx = next(i for i, n in enumerate(display_names) if "Cell" in n)
    assert nuclei_idx < cell_idx, f"Nuclei ({nuclei_idx}) should sort before Cell ({cell_idx}): {display_names}"


@pytest.mark.unit
def test_scan_tracking_mask_options_nuclei_channel_correct(tmp_path):
    """Nuclei option should have the nuclei channel index, not the cell channel."""
    seg_dir = tmp_path / "segmented" / "TestFolder_3d_flows"
    seg_dir.mkdir(parents=True)

    for tp in range(2):
        (seg_dir / f"t{tp:03d}_C0_cp_masks.tif").write_bytes(b"")
        (seg_dir / f"t{tp:03d}_C1_cp_masks.tif").write_bytes(b"")

    params = {"nuclei_channel_index": "0", "cyto_channel_index": "1"}
    options = _scan_tracking_mask_options(tmp_path, params)

    nuclei_opt = next((name, path, ch) for name, path, ch in options if "Nuclei" in name)
    cell_opt = next((name, path, ch) for name, path, ch in options if "Cell" in name)
    assert nuclei_opt[2] == 0, f"Nuclei channel should be 0, got {nuclei_opt[2]}"
    assert cell_opt[2] == 1, f"Cell channel should be 1, got {cell_opt[2]}"
