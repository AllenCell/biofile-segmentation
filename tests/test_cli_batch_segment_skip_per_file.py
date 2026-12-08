"""`bfs batch` decides "Skip if exists" for segmentation per file, by the rule of the Segment page.

Any TIFF in a scene's output folder used to skip the whole scene's segmentation. A scene that was
stopped part-way (masks for some timepoints) was then never finished, and the stages after it ran on
what was there. A file is now left out only when every mask its run writes exists: the nuclei mask,
and the cell mask when cells are segmented. Structure segmentation, which follows the Cellpose
files and has no skip check of its own, still runs when the scene's structure masks are missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2 import cli
from bfs2.cli import _SEG_RUNTIME_CACHE
from bfs2.segmentation import orchestrator, structure_segmentation
from bfs2.types.results import SegmentationResult
from tests.test_cli_batch_segment_runtime import _batch_segment_params

pytestmark = pytest.mark.unit

TIMEPOINTS = (1, 2, 3)


@pytest.fixture(autouse=True)
def _clear_cache():
    _SEG_RUNTIME_CACHE.clear()
    yield
    _SEG_RUNTIME_CACHE.clear()


def _scene(project: Path, folder: str = "Raw", channels: tuple[int, ...] = (0, 1)) -> Path:
    scene = project / "preprocessed" / folder / "sample_S0"
    scene.mkdir(parents=True)
    for channel in channels:
        for timepoint in TIMEPOINTS:
            tifffile.imwrite(scene / f"sample_S0_C{channel}_T{timepoint:04d}.tif", np.zeros((1, 8, 8), np.uint16))
    return scene


def _masks(project: Path, names: list[str]) -> Path:
    out = project / "segmented" / "Raw_2d_stitched" / "sample_S0"  # single-plane inputs segment with 2D+stitching
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        (out / f"{name}_cp_masks.tif").touch()
    return out


def _params(**overrides) -> dict[str, str]:
    settings = {
        "seg_nuclei_input_source": "Raw (no preprocessing)",
        "seg_cell_input_source": "Raw (no preprocessing)",
        "nuclei_channel_index": "0",
        "cyto_channel_index": "1",
        "seg_use_cropped": "false",
        "crop_enabled": "false",
        "seg_skip_if_exists": "true",
    }
    settings.update(overrides)
    return _batch_segment_params(**settings)


def _run(project: Path, monkeypatch, capsys, **overrides) -> tuple[list[str], list, str]:
    """Run the batch segment stage; the nuclei files that reached segmentation, the requests, and what it printed."""
    requests: list = []

    def fake_run_segmentation(request, **_kwargs):
        requests.append(request)
        return SegmentationResult(success=False, error_message="not run in this test")

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", lambda params, **_kw: ({}, {}))
    monkeypatch.setattr(cli, "run_segmentation", fake_run_segmentation)
    cli.BFS2CLI()._run_batch_pipeline(
        input_path=str(project.parent / "sample.nd2"),
        output_dir=str(project),
        stages=["segment"],
        params=_params(**overrides),
        gpu=False,
        verbose=False,
    )
    return sorted(Path(r.nuclei_input_override).name for r in requests), requests, capsys.readouterr().out


def test_a_scene_stopped_part_way_segments_the_files_without_masks(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    _scene(project)
    _masks(project, ["sample_S0_C0_T0001"])

    segmented, _requests, out = _run(project, monkeypatch, capsys)

    assert segmented == ["sample_S0_C0_T0002.tif", "sample_S0_C0_T0003.tif"]
    assert "Segmentation output exists, skipping" not in out
    assert "1 of 3 file(s) already have their masks and are skipped" in out


def test_a_scene_with_every_file_segmented_is_skipped_as_before(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    _scene(project)
    _masks(project, [f"sample_S0_C0_T{t:04d}" for t in TIMEPOINTS])

    segmented, _requests, out = _run(project, monkeypatch, capsys)

    assert segmented == []
    assert "Segmentation output exists, skipping" in out


def test_a_file_whose_cell_mask_is_missing_is_segmented_again_when_cells_are_segmented(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    _scene(project)
    nuclei = [f"sample_S0_C0_T{t:04d}" for t in TIMEPOINTS]
    _masks(project, nuclei + ["sample_S0_C1_T0001", "sample_S0_C1_T0003"])  # T0002 has no cell mask

    segmented, requests, _out = _run(project, monkeypatch, capsys, seg_run_cyto="true")
    assert segmented == ["sample_S0_C0_T0002.tif"]
    assert Path(requests[0].cyto_input_override).name == "sample_S0_C1_T0002.tif"

    # With cells off the run writes no cell mask, so the nuclei masks are all a file needs.
    segmented, _requests, out = _run(project, monkeypatch, capsys, seg_run_cyto="false")
    assert segmented == [] and "Segmentation output exists, skipping" in out


def test_a_cells_only_run_needs_only_the_cell_masks(tmp_path, monkeypatch, capsys):
    """With nuclei segmentation off the run writes no nuclei mask, so asking for one would redo every file each run."""
    project = tmp_path / "project"
    _scene(project)
    _masks(project, ["sample_S0_C1_T0001", "sample_S0_C1_T0003"])  # cell masks; T0002 has none
    cells_only = {"seg_run_nuclei": "false", "seg_run_cyto": "true"}

    segmented, _requests, out = _run(project, monkeypatch, capsys, **cells_only)
    assert segmented == ["sample_S0_C0_T0002.tif"]
    assert "2 of 3 file(s) already have their masks and are skipped" in out

    _masks(project, ["sample_S0_C1_T0002"])
    segmented, _requests, out = _run(project, monkeypatch, capsys, **cells_only)
    assert segmented == [] and "Segmentation output exists, skipping" in out


def test_without_skip_if_exists_every_file_is_segmented(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    _scene(project)
    _masks(project, [f"sample_S0_C0_T{t:04d}" for t in TIMEPOINTS])

    segmented, _requests, out = _run(project, monkeypatch, capsys, seg_skip_if_exists="false")

    assert segmented == [f"sample_S0_C0_T{t:04d}.tif" for t in TIMEPOINTS]
    assert "Segmentation output exists, skipping" not in out


def _structure_settings() -> dict[str, str]:
    return {
        "seg_structure_enable": "true",
        "seg_structure_model": "megaseg",
        "seg_structure_channels": "2",
        "seg_structure_input_source": "Raw (no preprocessing)",
    }


def _structure_calls(monkeypatch) -> list[Path]:
    calls: list[Path] = []

    def fake_batch(*, structure_input_dir, **_kwargs):
        calls.append(Path(structure_input_dir))
        return {"processed": 3, "failed": 0}

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)
    return calls


def test_structure_masks_are_made_when_every_cellpose_file_is_skipped(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    scene = _scene(project, channels=(0, 2))
    _masks(project, [f"sample_S0_C0_T{t:04d}" for t in TIMEPOINTS])
    calls = _structure_calls(monkeypatch)

    segmented, _requests, out = _run(project, monkeypatch, capsys, **_structure_settings())

    assert segmented == [] and "Segmentation output exists, skipping" in out
    assert calls == [scene]
    assert "3 structure mask(s) are missing for this scene; making them" in out


def test_structure_segmentation_is_left_alone_when_its_masks_exist_too(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    _scene(project, channels=(0, 2))
    _masks(project, [f"sample_S0_C0_T{t:04d}" for t in TIMEPOINTS])
    structure_out = project / "segmented" / "Raw_megaseg" / "sample_S0"
    structure_out.mkdir(parents=True)
    for timepoint in TIMEPOINTS:
        (structure_out / f"sample_S0_C2_T{timepoint:04d}_megaseg_masks.tif").touch()
    calls = _structure_calls(monkeypatch)

    segmented, _requests, out = _run(project, monkeypatch, capsys, **_structure_settings())

    assert segmented == [] and calls == []
    assert "Segmentation output exists, skipping" in out and "structure mask(s) are missing" not in out
