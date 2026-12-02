"""The GUI Segment page and bfs batch segment the same staged files for a timepoint window.

Preprocessing applies the window where it reads the source, so the staged files carry the
source's own ``T`` numbers: a TIFF folder numbered ``stitched_TP100`` ... stages window 5-7
as T0104-T0106. bfs batch selected by those numbers (``staged_segmentation_window``); the
GUI compared the window as written against the staged names, so it selected T0005-T0007,
which a folder starting at T0100 does not hold, and failed every scene with "No files
match timepoint range". Both now select through the same function.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.segmentation.orchestrator import files_in_timepoint_window
from bfs2.ui.streamlit_app.pages.segment import _scene_timepoint_window


def _single_tiff(folder: Path) -> Path:
    """A TZYX hyperstack: staging numbers its timepoints T0001-T0004."""
    folder.mkdir(parents=True)
    path = folder / "movie.tif"
    tifffile.imwrite(path, np.ones((4, 3, 16, 16), np.uint16), imagej=True, metadata={"axes": "TZYX"})
    return path


def _stitched_folder(folder: Path) -> Path:
    """A folder numbered like an externally stitched lattice export (TP100 ... TP111)."""
    folder.mkdir(parents=True)
    for t in range(100, 112):
        tifffile.imwrite(
            folder / f"stitched_TP{t}_stitched.ome.tif",
            np.ones((3, 8, 8), np.uint16),
            ome=True,
            metadata={"axes": "ZYX"},
        )
    return folder


def _batch(tmp_path: Path, source: Path, stages: list[str], **row: str) -> list[str]:
    """bfs batch's per-file pipeline, Cellpose stubbed out; returns the nuclei files it segmented."""
    import bfs2.cli as cli
    import bfs2.segmentation.orchestrator as seg_orchestrator

    params = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    params.update({"nuclei_channel_index": "0", "voxel_xy_um": "0.2", "voxel_z_um": "0.5", **row})
    segmented: list[str] = []

    def _fake_run(request, *args, **kwargs):
        segmented.append(Path(request.nuclei_input_override).name)
        return SimpleNamespace(success=False, error_message="segmentation stubbed out", num_objects=0)

    with (
        patch.object(cli, "run_segmentation", _fake_run),
        patch.object(seg_orchestrator, "preload_segmentation_models", lambda **_: ({}, {})),
    ):
        cli.BFS2CLI()._run_batch_pipeline(
            input_path=str(source),
            output_dir=str(tmp_path / "project"),
            stages=stages,
            params=params,
            gpu=False,
            verbose=False,
        )
    return sorted(segmented)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("make_source", "window", "expected"),
    [
        (_single_tiff, ("2", "3"), ["T0002", "T0003"]),
        (_stitched_folder, ("5", "7"), ["T0104", "T0105", "T0106"]),
    ],
)
def test_gui_and_bfs_batch_segment_the_same_staged_files(tmp_path, make_source, window, expected):
    source = make_source(tmp_path / "data")
    # An earlier, wider run left every timepoint staged.
    _batch(tmp_path, source, ["preprocess"])
    (scene_dir,) = (tmp_path / "project" / "preprocessed" / "Raw").iterdir()
    staged = sorted(scene_dir.glob("*_C0_*.tif"))
    assert len(staged) > len(expected)

    batch_files = _batch(tmp_path, source, ["segment"], tp_start=window[0], tp_end=window[1])

    dataset_df = pd.DataFrame(
        [{"path": str(source), "scene_index": 0, "selected": True, "tp_start": float(window[0]), "tp_end": window[1]}]
    )
    gui_window = _scene_timepoint_window(dataset_df, scene_dir.name, {"raw": str(source)})
    gui_files = sorted(f.name for f in files_in_timepoint_window(staged, gui_window))

    assert gui_files == batch_files
    assert [name.rsplit("_", 1)[-1].removesuffix(".tif") for name in gui_files] == expected


@pytest.mark.unit
def test_gui_window_of_a_scene_less_row_is_its_own_file_not_the_first_row(tmp_path):
    """A file list with no scene column: bfs batch segments each row's ``{stem}_S*`` folders
    with that row's window, so the GUI must not hand file B's scenes file A's window."""
    dataset_df = pd.DataFrame(
        [
            {"path": str(tmp_path / "a.nd2"), "tp_start": 1, "tp_end": 2},
            {"path": str(tmp_path / "b.nd2"), "tp_start": 5, "tp_end": 9},
        ]
    )
    params = {"tp_range": "3-4", "raw": ""}
    assert _scene_timepoint_window(dataset_df, "a_S0", params) == (1, 2)
    assert _scene_timepoint_window(dataset_df, "b_S1", params) == (5, 9)
    # A scene no row owns (left by an earlier run) gets the project window, not row 0's.
    assert _scene_timepoint_window(dataset_df, "c_S0", params) == (3, 4)


@pytest.mark.unit
def test_gui_window_falls_back_to_tp_range_without_a_file_list():
    assert _scene_timepoint_window(None, "main", {"tp_range": "2-3", "raw": ""}) == (2, 3)
    assert _scene_timepoint_window(None, "main", {"tp_range": ""}) is None


@pytest.mark.unit
def test_the_segment_action_selects_through_the_shared_window():
    """The parity above holds only if run_segmentation_action calls these, not a copy."""
    import ast
    import inspect

    from bfs2.ui.streamlit_app.pages import segment

    tree = ast.parse(inspect.getsource(segment.run_segmentation_action))
    calls = {
        (node.func.id, ast.unparse(node.args[0]))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args
    }
    assert ("_scene_timepoint_window", "dataset_df") in calls
    assert ("files_in_timepoint_window", "channel_files") in calls
