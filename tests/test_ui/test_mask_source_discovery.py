"""Mask-source pickers must list a tracked folder whatever it is named.

`get_track_folder_name` appends `_tracked`, so the GUI and `bfs batch` write
`tracked/<seg>_tracked` and a name test finds them. But
`orchestrator.run_tracking(output_dir=...)` takes an explicit directory and
applies no naming rule, so a headless or tuning run writes `tracked/<whatever>`
full of `*_tracked.tif`. Those folders were invisible in the Visualize and
Classify mask pickers -- the tracked layer could not be selected alongside the
track layer -- purely because of the folder's name.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _make_tracked(root: Path, name: str) -> Path:
    d = root / "tracked" / name
    d.mkdir(parents=True)
    (d / "scene_C1_T0100_tracked.tif").touch()
    (d / "tracking_data.json").write_text("{}", encoding="utf-8")
    return d


@pytest.mark.unit
@pytest.mark.parametrize(
    "page_module",
    ["bfs2.ui.streamlit_app.pages.visualize", "bfs2.ui.streamlit_app.pages.classification"],
)
@pytest.mark.parametrize(
    "folder_name",
    [
        "Denoised_Crop_3d_flows_tracked",  # GUI / bfs batch naming
        "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop",  # headless output_dir
        "AttenuationCorrected_Crop",
    ],
)
def test_tracked_folders_are_listed_regardless_of_name(page_module, folder_name, tmp_path):
    """Test that a folder holding *_tracked.tif is offered as a mask source."""
    import importlib

    mod = importlib.import_module(page_module)
    _make_tracked(tmp_path, folder_name)

    scan = mod.scan_mask_directories
    entries = scan.__wrapped__(tmp_path) if hasattr(scan, "__wrapped__") else scan(tmp_path)

    paths = [rel for _label, rel in entries]
    assert f"tracked/{folder_name}" in paths, f"{folder_name} missing from {paths}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "page_module",
    ["bfs2.ui.streamlit_app.pages.visualize", "bfs2.ui.streamlit_app.pages.classification"],
)
def test_a_tracked_sibling_holding_no_masks_is_not_listed(page_module, tmp_path):
    """Test that content matching does not sweep in by-product folders."""
    import importlib

    mod = importlib.import_module(page_module)
    (tmp_path / "tracked" / "roi_viz").mkdir(parents=True)
    (tmp_path / "tracked" / "roi_viz" / "overlay.png").touch()

    scan = mod.scan_mask_directories
    entries = scan.__wrapped__(tmp_path) if hasattr(scan, "__wrapped__") else scan(tmp_path)

    assert "tracked/roi_viz" not in [rel for _label, rel in entries]


@pytest.mark.unit
def test_the_track_page_owns_every_corrective_pass_parameter():
    """A param the GUI does not render is DELETED from the project CSV on the next save.

    save_params_csv_simple writes only the keys the widgets own, so a headless run and a
    GUI run silently diverge the moment someone opens the Track page. These stages must be
    expressible in both surfaces, not just in the registry.
    """
    from pathlib import Path

    page = Path("bfs2/ui/streamlit_app/pages/track.py").read_text(encoding="utf-8")
    required = [
        "track_fragment_correction",
        "track_fragment_rejoin",
        "track_bead_filter",
        "track_bead_image_folder",
        "track_bead_min_intensity",
        "track_bead_max_um3",
        "track_bead_min_track_frames",
        "track_bead_max_motion_um",
    ]
    missing = [k for k in required if k not in page]
    assert not missing, f"Track page does not render: {missing}"
