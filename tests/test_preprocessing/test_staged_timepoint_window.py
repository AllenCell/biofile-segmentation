"""``tp_range`` is applied once, by the step that reads the source.

``tp_range`` counts 1..N over the source's timepoints. TIFF-folder staging and ND2/CZI
extraction apply it, so the staged copy holds only the window -- under the source's own
``T`` numbers (``stitched_TP100`` ... stage as T0100 ...; extraction writes the 1-based
index). Denoise then counted the same window 1..N again over the staged copy: window
97-108 asked for "the 97th to 108th of 12 staged files", selected nothing, and the
lattice preprocessing run failed with "Timepoint range 97-108 selects no timepoints".
A CZI or ND2 window not starting at 1 failed the same way.

The stages after staging now select by the staged files' own numbers, which also keeps
a timepoint staged by an earlier run out of this run's window.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.preprocessing.denoise import TP_RANGE_STAGED_KEY
from bfs2.preprocessing.denoise_parallel import timepoints_for_window
from bfs2.preprocessing.orchestrator import _params_for_staged_input, run_preprocessing_pipeline
from bfs2.preprocessing.raw_extraction import staged_timepoint_window

# Enough to reach the CP3 runner launch without a CP3 environment; the launch is faked.
_DENOISE_PARAMS = {
    "cp3_python": sys.executable,
    "cp3_env_type": "venv",
    "denoise_channels": "all",
    "denoise_method": "selfcal",
    "denoise_use_gpu": "False",
}


def _stitched_series(root: Path, first: int = 100, count: int = 12) -> Path:
    """A folder numbered like the externally stitched lattice export (TP100..)."""
    root.mkdir(parents=True, exist_ok=True)
    for t in range(first, first + count):
        tifffile.imwrite(
            str(root / f"stitched_TP{t}_stitched.ome.tif"),
            np.full((3, 8, 8), t, np.uint16),
            ome=True,
            metadata={"axes": "ZYX"},
        )
    return root


@pytest.fixture
def denoise_launches():
    """Record what the CP3 runner would be asked to denoise, and write its outputs."""
    import bfs2.preprocessing.denoise_parallel as denoise_parallel

    launches: list[dict] = []

    def _fake_task(**kwargs):
        launches.append(kwargs)
        out = Path(kwargs["output_dir"])
        for ch, tps in (kwargs.get("channel_tasks") or {}).items():
            for tp in tps:
                out.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(str(out / f"denoised_C{ch}_T{tp:04d}.tif"), np.zeros((2, 2), np.uint16))
        return 0, "", []

    with patch.object(denoise_parallel, "denoise_all_channels_task", _fake_task):
        yield launches


def _run(input_path: Path, output_dir: Path, **params) -> dict:
    return run_preprocessing_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        denoise=True,
        black_reference=False,
        z_attenuation=False,
        extra_params={**_DENOISE_PARAMS, **params},
    )


# --- staged_timepoint_window -------------------------------------------------


@pytest.mark.unit
def test_staged_timepoint_window_maps_a_tiff_folder_window_onto_its_own_numbering(tmp_path):
    acq = _stitched_series(tmp_path / "stitched")
    assert staged_timepoint_window(acq, {"tp_range": "5-7"}) == (104, 106)


@pytest.mark.unit
@pytest.mark.parametrize("tp_range", ["", "all", None])
def test_staged_timepoint_window_is_none_without_a_window(tmp_path, tp_range):
    acq = _stitched_series(tmp_path / "stitched", count=2)
    assert staged_timepoint_window(acq, {"tp_range": tp_range}) is None


@pytest.mark.unit
def test_staged_timepoint_window_keeps_the_window_for_a_raw_file(tmp_path):
    """Extraction names files by the 1-based index, so the window is already in their numbering."""
    assert staged_timepoint_window(tmp_path / "plate.czi", {"tp_range": "97-108"}) == (97, 108)


# --- timepoints_for_window -----------------------------------------------------


def _staged_scene(root: Path, timepoints: list[int]) -> Path:
    root.mkdir(parents=True)
    for t in timepoints:
        tifffile.imwrite(str(root / f"stitched_S0_C0_T{t:04d}.tif"), np.zeros((2, 2), np.uint16))
    return root


@pytest.mark.unit
def test_timepoints_for_window_matches_a_staged_window_literally(tmp_path):
    """T0100 is left over from an earlier run; it is not in this window."""
    scene = _staged_scene(tmp_path / "S0", [100, 104, 105, 106])
    assert timepoints_for_window(scene, (104, 106), {TP_RANGE_STAGED_KEY: True}) == [104, 105, 106]


@pytest.mark.unit
def test_timepoints_for_window_still_counts_an_unstaged_window_one_to_n(tmp_path):
    """An input that was not windowed upstream keeps the 1..N reading."""
    scene = _staged_scene(tmp_path / "S0", [100, 101, 102, 103])
    assert timepoints_for_window(scene, (2, 3), {}) == [101, 102]


# --- _params_for_staged_input ---------------------------------------------------


@pytest.mark.unit
def test_params_for_staged_input_rewrites_a_copy():
    params = {"tp_range": "97-108", "denoise_channels": "1"}
    staged = _params_for_staged_input(params, (196, 207))
    assert staged == {"tp_range": "196-207", "denoise_channels": "1", TP_RANGE_STAGED_KEY: True}
    assert params == {"tp_range": "97-108", "denoise_channels": "1"}


@pytest.mark.unit
def test_params_for_staged_input_leaves_params_alone_without_a_window_or_when_already_staged():
    params = {"tp_range": ""}
    assert _params_for_staged_input(params, None) is params
    staged = {"tp_range": "196-207", TP_RANGE_STAGED_KEY: True}
    assert _params_for_staged_input(staged, (1, 2)) is staged


# --- end to end through the orchestrator, one test per input route --------------------


@pytest.mark.integration
def test_a_tiff_folder_window_not_starting_at_one_is_denoised(tmp_path, denoise_launches):
    """The single-path route (API / `bfs batch`): window 5-7 of a TP100.. series."""
    acq = _stitched_series(tmp_path / "stitched")
    # A timepoint an earlier, wider run staged: it must stay out of this window.
    _staged_scene(tmp_path / "pre" / "Raw" / "stitched_S0", [100])

    result = _run(acq, tmp_path / "pre", tp_range="5-7")

    assert result["success"], result.get("error")
    assert [launch["channel_tasks"] for launch in denoise_launches] == [{0: [104, 105, 106]}]


@pytest.mark.integration
def test_a_filelist_row_window_is_denoised(tmp_path, denoise_launches):
    """The route of the failed lattice run: a file-list row with tp_start/tp_end."""
    acq = _stitched_series(tmp_path / "stitched")
    filelist = tmp_path / "filelist.csv"
    pd.DataFrame([{"file_path": str(acq), "scene_index": 0, "tp_start": 5, "tp_end": 7}]).to_csv(filelist, index=False)

    result = _run(filelist, tmp_path / "pre")

    assert result["success"], result.get("error")
    assert [launch["channel_tasks"] for launch in denoise_launches] == [{0: [104, 105, 106]}]


@pytest.mark.integration
def test_a_stage_by_stage_window_is_denoised(tmp_path, denoise_launches):
    """Several scenes of one source run stage by stage, with one batched denoise."""
    acq = tmp_path / "stitched"
    for position in ("posA", "posB"):
        _stitched_series(acq / position)
    filelist = tmp_path / "filelist.csv"
    pd.DataFrame([{"file_path": str(acq), "scene_index": s} for s in (0, 1)]).to_csv(filelist, index=False)

    result = _run(filelist, tmp_path / "pre", tp_range="5-7", tiff_scene_layout="subdir_per_scene")

    assert result["success"], result.get("error")
    assert [(launch["tp_start"], launch["tp_end"]) for launch in denoise_launches] == [(104, 106)]


@pytest.mark.integration
def test_a_czi_window_not_starting_at_one_is_denoised(tmp_path, denoise_launches):
    """Extraction names files T0005..; counting 5-7 again over three files found none."""
    pyczi = pytest.importorskip("pylibCZIrw.czi", reason="pylibczirw writes the fixture file")
    pytest.importorskip("bioio_czi", reason="bioio-czi reads the fixture file")
    path = tmp_path / "synthetic.czi"
    with pyczi.create_czi(str(path)) as writer:
        for t in range(8):
            for z in range(2):
                writer.write(data=np.full((8, 8), t, dtype=np.uint16), plane={"T": t, "Z": z, "C": 0}, scene=0)
        writer.write_metadata()

    result = _run(path, tmp_path / "pre", tp_range="5-7", voxel_xy_um="0.2", voxel_z_um="0.5")

    assert result["success"], result.get("error")
    assert [launch["channel_tasks"] for launch in denoise_launches] == [{0: [5, 6, 7]}]
