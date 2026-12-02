"""A single multi-timepoint TIFF as the raw input, in bfs batch and the file-list route.

Preprocessing coerced the file to its folder, so it staged every TIFF in that folder
under the FOLDER's name (``data_S0``), while bfs batch's segment stage looks the scene up
by the file's stem (``movie_S0``) and found nothing ("Could not resolve segmentation input
source"). And the segment stage took every staged file, so a timepoint window did not
limit a run whose scene folder already held more (from an earlier, wider run).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.preprocessing.orchestrator import run_preprocessing_pipeline
from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical, staged_timepoint_window


def _movie(folder: Path, name: str = "movie.tif", timepoints: int = 4) -> Path:
    """A TZYX ImageJ hyperstack whose voxel values carry their timepoint, beside a stranger file."""
    folder.mkdir(parents=True, exist_ok=True)
    arr = np.stack([np.full((3, 16, 16), t + 1, np.uint16) for t in range(timepoints)])
    path = folder / name
    tifffile.imwrite(path, arr, imagej=True, metadata={"axes": "TZYX"})
    tifffile.imwrite(folder / "notes_overview.tif", np.zeros((16, 16), np.uint16))
    return path


def _staged(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.tif"))


@pytest.mark.unit
def test_staging_a_single_tiff_stages_only_that_file_under_its_stem(tmp_path):
    movie = _movie(tmp_path / "data")
    out = tmp_path / "Raw"

    stage_tiff_folder_to_canonical(str(movie), out, {"tp_range": "2-3"})

    assert _staged(out) == ["movie_S0/movie_S0_C0_T0002.tif", "movie_S0/movie_S0_C0_T0003.tif"]
    assert int(tifffile.imread(out / "movie_S0" / "movie_S0_C0_T0003.tif").max()) == 3
    assert staged_timepoint_window(movie, {"tp_range": "2-3"}) == (2, 3)


@pytest.mark.unit
def test_preprocessing_a_single_tiff_keeps_the_file(tmp_path):
    movie = _movie(tmp_path / "data")
    result = run_preprocessing_pipeline(
        input_path=movie,
        output_dir=tmp_path / "project" / "preprocessed",
        timepoint_range=[2, 3],
        black_reference=False,
        z_attenuation=False,
        denoise=False,
    )
    assert result.get("success", True), result
    assert _staged(tmp_path / "project" / "preprocessed") == [
        "Raw/movie_S0/movie_S0_C0_T0002.tif",
        "Raw/movie_S0/movie_S0_C0_T0003.tif",
    ]


@pytest.mark.unit
def test_a_file_list_row_naming_a_single_tiff_stages_that_file(tmp_path):
    movie = _movie(tmp_path / "data")
    file_list = tmp_path / "file_list.csv"
    file_list.write_text(f"path\n{movie}\n", encoding="utf-8")
    run_preprocessing_pipeline(
        input_path=file_list,
        output_dir=tmp_path / "project" / "preprocessed",
        black_reference=False,
        z_attenuation=False,
        denoise=False,
    )
    staged = _staged(tmp_path / "project" / "preprocessed")
    assert staged == [f"Raw/movie_S0/movie_S0_C0_T000{t}.tif" for t in range(1, 5)], staged


def _batch(tmp_path: Path, movie: Path, stages: list[str], **row: str):
    """bfs batch's per-file pipeline on the registry defaults, Cellpose stubbed out."""
    import bfs2.cli as cli
    import bfs2.segmentation.orchestrator as seg_orchestrator

    params = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    params.update({"nuclei_channel_index": "0", "voxel_xy_um": "0.2", "voxel_z_um": "0.5", **row})

    # Each timepoint "fails" without running Cellpose; the tests read what the stage selected.
    def _fake_run(request, *args, **kwargs):
        return SimpleNamespace(success=False, error_message="segmentation stubbed out", num_objects=0)

    with (
        patch.object(cli, "run_segmentation", _fake_run),
        patch.object(seg_orchestrator, "preload_segmentation_models", lambda **_: ({}, {})),
    ):
        cli.BFS2CLI()._run_batch_pipeline(
            input_path=str(movie),
            output_dir=str(tmp_path / "project"),
            stages=stages,
            params=params,
            gpu=False,
            verbose=False,
        )


@pytest.mark.unit
def test_bfs_batch_segments_the_single_tiff_it_staged(tmp_path, capsys):
    movie = _movie(tmp_path / "data")
    _batch(tmp_path, movie, ["preprocess", "segment"], tp_start="2", tp_end="3")
    out = capsys.readouterr().out
    assert f"Segmentation input (Raw (no preprocessing)): {tmp_path / 'project/preprocessed/Raw/movie_S0'}" in out
    assert "Nuclei: C0 (2 files)" in out


@pytest.mark.unit
def test_bfs_batch_segments_only_the_window_of_a_wider_staged_copy(tmp_path, capsys):
    movie = _movie(tmp_path / "data")
    _batch(tmp_path, movie, ["preprocess"])
    assert len(_staged(tmp_path / "project" / "preprocessed")) == 4

    _batch(tmp_path, movie, ["segment"], tp_start="2", tp_end="3")
    out = capsys.readouterr().out
    assert "Nuclei: C0 (2 files)" in out
    assert "Timepoint window: staged T0002-T0003" in out


@pytest.mark.unit
def test_a_single_tiff_keeps_the_channel_and_timepoint_its_name_carries(tmp_path):
    """One ZYX stack named T0005_C1 is channel 1 at T5, as a folder scan of it would say, not C0 at T1."""
    folder = tmp_path / "data"
    folder.mkdir()
    stack = folder / "T0005_C1.tif"
    tifffile.imwrite(stack, np.full((3, 16, 16), 7, np.uint16))
    out = tmp_path / "Raw"

    stage_tiff_folder_to_canonical(str(stack), out, {"channels_to_process": "1", "tp_range": "1-1"})

    assert _staged(out) == ["T0005_C1_S0/T0005_C1_S0_C1_T0005.tif"]
    assert staged_timepoint_window(stack, {"tp_range": "1-1"}) == (5, 5)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_staging_rejects_a_non_finite_voxel_size(tmp_path, value):
    movie = _movie(tmp_path / "data")
    with pytest.raises(ValueError, match="Expected a positive number in microns"):
        stage_tiff_folder_to_canonical(str(movie), tmp_path / "Raw", {"voxel_xy_um": value})
