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
def test_every_corrective_gate_has_a_toggle():
    """A gate reachable only by hand-editing the CSV cannot be turned on or off by a user.

    `track_merge_split` shipped with registry rows and adapter wiring but NO widget anywhere
    in bfs2/ui, so the one gate that splits fused nuclei was invisible in the GUI while the
    other three had checkboxes.

    Asserting the gate string appears SOMEWHERE in the file is not enough, and that weakness
    had consequences: this test passed throughout the period when the GUI discarded all four
    gates, because the names were present as widget keys. A key is satisfied by a comment or
    a help string too. So parse the module and require each gate to be the key of a real
    sm.checkbox call.
    """
    import ast

    tree = ast.parse(_TRACK_PY.read_text(encoding="utf-8"))
    checkbox_keys = {
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "checkbox"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sm"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    }

    from bfs2.api import CORRECTIVE_PASSES

    # Every gate the corrective pass runs, not a hand-kept list: one added later is covered too.
    gates = [f"track_{flag}" for _stage, flag in CORRECTIVE_PASSES]
    assert {"track_fragment_correction", "track_bead_filter", "track_fragment_rejoin", "track_merge_split"} <= set(
        gates
    )
    for gate in gates:
        assert gate in checkbox_keys, (
            f"{gate} is not the key of any sm.checkbox call on the tracking page -- "
            "a bare mention in the source is not a control"
        )


@pytest.mark.unit
def test_the_fiducial_retention_controls_are_reachable_from_the_ui():
    """Keeping drift references is useless if the thresholds can only be set by editing a CSV.

    The displacement limit especially: it is deliberately loose (peak, not mean) because the
    stage drifts, and a user on a different stage has to be able to raise it.
    """
    source = _TRACK_PY.read_text(encoding="utf-8")

    for key in (
        "track_bead_keep_fiducials",
        "track_bead_fiducial_max_drift_um",
        "track_bead_fiducial_min_nucleus_dist_um",
    ):
        assert f'"{key}"' in source, f"{key} has no control on the tracking page"


@pytest.mark.unit
def test_the_bead_filter_help_does_not_still_claim_it_deletes_every_bead():
    """The default now RETAINS five beads; help text saying otherwise actively misleads."""
    source = _TRACK_PY.read_text(encoding="utf-8")

    assert "drop fiducial beads" not in source, "stale wording: the filter no longer drops all beads"


@pytest.mark.unit
def test_no_widget_calls_streamlit_directly_with_the_state_manager_convention():
    """`sm.text_input(label, key, default=...)` and `st.text_input(label, value, ...)` look
    alike and mean different things, so calling the wrong one is invisible on review.

    The bead intensity folder shipped as `st.text_input("...", "track_bead_image_folder",
    default="", help=...)`. Streamlit's own text_input takes no `default` kwarg, so ticking
    the bead-filter checkbox raised TypeError and took the whole page down -- and had it not
    raised, the key would have landed in `value` and rendered as the literal text
    "track_bead_image_folder". Every widget on this page goes through the state manager.
    """
    source = _TRACK_PY.read_text(encoding="utf-8")

    assert "st.text_input(" not in source, (
        "use sm.text_input: st.text_input takes (label, value, ...), not (label, key, default=...)"
    )


@pytest.mark.unit
def test_merge_split_min_history_is_reachable_from_the_ui():
    """The floor separating two real nuclei from one mitotic figure's pieces. Lower it and
    mitotic nuclei get cut in half, so it belongs on the page, not buried in the CSV."""
    source = _TRACK_PY.read_text(encoding="utf-8")

    assert '"track_merge_split_min_history"' in source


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
