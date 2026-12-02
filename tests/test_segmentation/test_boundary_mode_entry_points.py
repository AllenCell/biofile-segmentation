"""seg_boundary_mode must mean the same thing on every entry point, and an unknown value must fail.

expand_cells shipped only on an unmerged branch. On main, harmonize_nuclei_cell_masks_fast
acted on shave/reassign alone, so run_segmentation -- the GUI's, the API's and every direct
caller's path -- ran "expand_cells" (or any typo) as "none" without a word, while the CLI's
own allowed set made `bfs batch` raise on the same CSV row.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import bfs2.segmentation.orchestrator as orch
from bfs2.config.params_io import ensure_default_params

pytestmark = pytest.mark.unit


def _protruding_pair() -> tuple[np.ndarray, np.ndarray]:
    """One nucleus whose right edge lies outside its cell, in background."""
    nuclei = np.zeros((4, 8, 12), dtype=np.uint16)
    cells = np.zeros_like(nuclei)
    nuclei[1:3, 2:5, 2:7] = 1
    cells[:, 1:6, 1:5] = 1
    return nuclei, cells


def _serve_saved_masks(monkeypatch, nuclei: np.ndarray, cells: np.ndarray) -> None:
    """Feed the pair through run_segmentation's load-from-saved-masks path, so no Cellpose runs."""
    monkeypatch.setattr(
        orch, "load_preprocess_crop", lambda _d, _b, suffix: (cells if "cyto" in suffix else nuclei).copy()
    )
    monkeypatch.setattr(orch, "load_segmentation_metadata", lambda *a, **k: None)
    monkeypatch.setattr(orch, "read_volume_shape", lambda *a, **k: None)


def _run_direct(tmp_path: Path, boundary_mode: str):
    return orch.run_segmentation(
        raw_path=str(tmp_path / "img.tif"),
        project_root=str(tmp_path),
        params={
            "seg_load_from_seg_crops": "True",
            "seg_run_nuclei": "True",
            "seg_run_cyto": "True",
            "seg_relabel_mode": "cell_by_nuclei",
            "seg_boundary_mode": boundary_mode,
            "voxel_xy_um": "0.145",
            "voxel_z_um": "0.145",
        },
        nuclei_input_override=tmp_path / "img_C1_T0001.tif",
        cyto_input_override=tmp_path / "img_C0_T0001.tif",
        output_dir_override=str(tmp_path),
    )


def _cell_contains_its_nucleus(nuclei: np.ndarray, cells: np.ndarray) -> bool:
    return bool(np.all(cells[nuclei > 0] == nuclei[nuclei > 0]))


# --------------------------------------------------------------------------- direct


def test_run_segmentation_expand_cells_grows_the_cell_over_its_nucleus(monkeypatch, tmp_path):
    _serve_saved_masks(monkeypatch, *_protruding_pair())

    nuclei_none, cells_none, _, _ = _run_direct(tmp_path, "none")
    nuclei, cells, _, _ = _run_direct(tmp_path, "expand_cells")

    assert not _cell_contains_its_nucleus(nuclei_none, cells_none), "fixture must protrude"
    assert _cell_contains_its_nucleus(nuclei, cells)
    np.testing.assert_array_equal(nuclei, nuclei_none)


def test_run_segmentation_unknown_boundary_mode_raises(monkeypatch, tmp_path):
    _serve_saved_masks(monkeypatch, *_protruding_pair())

    with pytest.raises(ValueError, match="boundary_mode='expand_cell'"):
        _run_direct(tmp_path, "expand_cell")


@pytest.mark.parametrize("blank", ["", "  "])
def test_run_segmentation_blank_boundary_mode_runs_as_none(monkeypatch, tmp_path, blank):
    """A blank CSV cell meant "none" before validation existed, and still does (as in the CLI)."""
    _serve_saved_masks(monkeypatch, *_protruding_pair())

    nuclei, cells, _, _ = _run_direct(tmp_path, blank)

    assert not _cell_contains_its_nucleus(nuclei, cells)


# --------------------------------------------------------------------------- API


def _api_request(tmp_path: Path, boundary_mode: str):
    from bfs2.types import SegmentationRequest

    scene = tmp_path / "preprocessed" / "img_S0"
    scene.mkdir(parents=True)
    nuclei_file = scene / "img_S0_C1_T0001.tif"
    cyto_file = scene / "img_S0_C0_T0001.tif"
    nuclei_file.touch()
    cyto_file.touch()
    return SegmentationRequest(
        input_path=scene,
        output_dir=tmp_path / "segmented" / "img_S0",
        channel="C1",
        run_cyto=True,
        load_from_seg_crops=True,
        relabel_mode="cell_by_nuclei",
        boundary_mode=boundary_mode,  # type: ignore[arg-type]
        use_gpu=False,
        nuclei_input_override=nuclei_file,
        cyto_input_override=cyto_file,
        extra_params={"voxel_xy_um": "0.145", "voxel_z_um": "0.145"},
    )


def test_api_run_segmentation_expand_cells_reaches_harmonization(monkeypatch, tmp_path):
    from bfs2.api import run_segmentation

    _serve_saved_masks(monkeypatch, *_protruding_pair())
    saved: dict = {}
    monkeypatch.setattr(orch, "save_segmentation_results", lambda **kwargs: saved.update(kwargs))

    result = run_segmentation(_api_request(tmp_path, "expand_cells"))

    assert result.success, result.error_message
    assert _cell_contains_its_nucleus(saved["nuclei_masks"], saved["cyto_masks"])


def test_api_run_segmentation_unknown_boundary_mode_fails_before_segmenting(tmp_path):
    from bfs2.api import run_segmentation

    with patch.object(orch, "run_segmentation_pipeline") as pipeline:
        result = run_segmentation(_api_request(tmp_path, "expand_cell"))

    assert not result.success
    assert "seg_boundary_mode='expand_cell'" in result.error_message
    pipeline.assert_not_called()


# --------------------------------------------------------------------------- config preflight


def _tiff_dir(tmp_path: Path) -> Path:
    (tmp_path / "img_C0_T0001.tif").touch()
    return tmp_path


def test_validate_segmentation_config_accepts_every_boundary_mode(tmp_path):
    from bfs2.types.requests import BOUNDARY_MODES

    assert "expand_cells" in BOUNDARY_MODES
    for mode in (*BOUNDARY_MODES, ""):
        orch.validate_segmentation_config({"seg_run_cyto": "False", "seg_boundary_mode": mode}, _tiff_dir(tmp_path))


def test_validate_segmentation_config_rejects_an_unknown_boundary_mode(tmp_path):
    with pytest.raises(ValueError, match="seg_boundary_mode='expand_cell'.*expand_cells"):
        orch.validate_segmentation_config(
            {"seg_run_cyto": "False", "seg_boundary_mode": "expand_cell"}, _tiff_dir(tmp_path)
        )


# --------------------------------------------------------------------------- CLI


def _cli_segment(tmp_path: Path, boundary_mode: str):
    from bfs2.cli import _SEG_RUNTIME_CACHE, BFS2CLI

    project_root = tmp_path / "project"
    scene = project_root / "preprocessed" / "Raw_AttenuationCorrected" / "sample_S0"
    scene.mkdir(parents=True)
    for channel in (0, 1):
        (scene / f"sample_S0_C{channel}_T0001.tif").touch()

    params = ensure_default_params(tmp_path / "configs" / "processing_parameters.csv")
    params.update(
        {
            "seg_nuclei_input_source": "Raw + Attenuation Corrected",
            "seg_skip_if_exists": "false",
            "seg_use_cropped": "false",
            "crop_enabled": "false",
            "seg_structure_enable": "false",
            "nuclei_channel_index": "0",
            "cyto_channel_index": "1",
            "scene": "0",
            "seg_anisotropy_override": "true",
            "seg_anisotropy_override_value": "3.125",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "false",
            "seg_run_nuclei": "true",
            "seg_run_cyto": "true",
            "seg_method": "3d_flows",
            "seg_relabel_mode": "cell_by_nuclei",
            "seg_boundary_mode": boundary_mode,
        }
    )
    requests: list = []

    def fake_run_segmentation(request, **_kwargs):
        requests.append(request)
        return MagicMock(success=True, num_objects=1, error_message=None)

    _SEG_RUNTIME_CACHE.clear()
    try:
        with (
            patch("bfs2.cli.run_segmentation", side_effect=fake_run_segmentation),
            patch.object(orch, "preload_segmentation_models", return_value=({}, {})),
        ):
            BFS2CLI()._run_batch_pipeline(
                input_path=str(tmp_path / "sample.nd2"),
                output_dir=str(project_root),
                stages=["segment"],
                params=params,
                gpu=False,
                verbose=False,
            )
    finally:
        _SEG_RUNTIME_CACHE.clear()
    return requests


def test_cli_batch_segment_passes_expand_cells_to_the_request(tmp_path):
    """The CLI's own allowed set lacked expand_cells, so `bfs batch` raised where the GUI ran."""
    requests = _cli_segment(tmp_path, "expand_cells")

    assert [r.boundary_mode for r in requests] == ["expand_cells"]


# --------------------------------------------------------------------------- re-segmentation review


def test_reseg_settings_from_params_reads_expand_cells_and_rejects_unknown_modes():
    from bfs2.segmentation.reseg_settings import ResegSettings

    assert ResegSettings.from_params({"seg_boundary_mode": "expand_cells"}).boundary_mode == "expand_cells"
    assert ResegSettings.from_params({"seg_boundary_mode": ""}).boundary_mode == "none"
    with pytest.raises(ValueError, match="boundary_mode='expand_cell'"):
        ResegSettings.from_params({"seg_boundary_mode": "expand_cell"})
