"""``params_to_segmentation_request`` must carry every registered segmentation CSV value.

``api.run_segmentation`` rebuilds the orchestrator's params from the SegmentationRequest
fields and lays them over the CSV. The adapter mapped legacy ``cellpose_*`` keys (none of
them registered) and almost no ``seg_*`` key, and passed no ``extra_params``, so a request
built from a project CSV through ``bfs2.adapters`` (the Python API, and
``params_to_pipeline_request``) ran ``seg_model_nuc=cpdino`` as cpsam and
``seg_nuclei_flow3d_smooth_z=2.0`` as 3.0 -- and ~110 other registered keys at the
dataclass default. ``bfs batch`` and the GUI build their own requests and were not affected.

The family under test is derived from ``api.run_segmentation`` itself: every registered
key it writes from a request field. The fixture is explicit, and a guard test fails if it
misses a family key or sets one to the value the API would write anyway.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2.adapters import params_to_segmentation_request
from bfs2.adapters.params_adapter import segmentation_params_from_csv
from bfs2.config._default_params import DEFAULT_PARAMS

REGISTERED = {row["Parameter"] for row in DEFAULT_PARAMS}

# A non-default value for every registered key api.run_segmentation writes from a
# request field (both compartments on 3d_flows, so the seg_*stitch_* keys are inactive).
_SEGMENTATION_CSV: dict[str, str] = {
    "voxel_xy_um": "0.2",
    "voxel_z_um": "0.5",
    "anisotropy_ratio": "2.5",
    "seg_structure_enable": "TRUE",
    "seg_structure_model": "megaseg",
    "megaseg_model_path": "/tmp/megaseg_model",
    "megaseg_threshold": "0.6",
    "megaseg_overlap": "0.3",
    "megaseg_sw_batch_size": "2",
    "megaseg_roi_size": "16,64,64",
    "subcellseg_model_path": "/tmp/subcellseg_model",
    "subcellseg_threshold": "0.4",
    "subcellseg_overlap": "0.5",
    "subcellseg_sw_batch_size": "8",
    "seg_structure_channels": "2,3",
    "seg_nellie_track": "TRUE",
    "seg_nellie_features": "TRUE",
    "seg_nellie_device": "cpu",
    "seg_nellie_low_memory": "TRUE",
    "seg_nellie_max_chunk_voxels": "2000000",
    "seg_nellie_filter_remove_edges": "TRUE",
    "seg_nellie_filter_min_radius_um": "0.3",
    "seg_nellie_filter_max_radius_um": "2.0",
    "seg_nellie_filter_alpha_sq": "0.6",
    "seg_nellie_filter_beta_sq": "0.7",
    "seg_nellie_filter_frob_thresh": "0.8",
    "seg_nellie_filter_frob_thresh_division": "5.0",
    "seg_nellie_filter_max_threshold_samples": "2000000",
    "seg_nellie_label_threshold": "0.9",
    "seg_nellie_label_otsu_thresh_intensity": "TRUE",
    "seg_nellie_label_chunk_z": "8",
    "seg_nellie_label_flush_interval": "2",
    "seg_nellie_label_min_radius_um": "0.35",
    "seg_nellie_label_threshold_sampling_pixels": "2000000",
    "seg_nellie_label_histogram_nbins": "128",
    "seg_nellie_network_min_radius_um": "0.3",
    "seg_nellie_network_max_radius_um": "1.5",
    "seg_run_nuclei": "FALSE",
    "seg_run_cyto": "TRUE",
    "seg_model_nuc": "cpdino",
    "seg_model_cyto": "cyto3",
    "seg_nuclei_method": "3d_flows",
    "seg_nuclei_flow_threshold": "0.4",
    "seg_nuclei_cellprob_threshold": "-1.0",
    "seg_nuclei_flow3d_smooth_z": "2.0",
    "seg_nuclei_flow3d_smooth_xy": "1.5",
    "seg_nuclei_min_size": "1500",
    "seg_nuclei_stitch_threshold": "0.3",
    "seg_nuclei_normalize": "FALSE",
    "seg_nuclei_niter": "200",
    "seg_cell_method": "3d_flows",
    "seg_cell_flow_threshold": "0.5",
    "seg_cell_cellprob_threshold": "-0.5",
    "seg_cell_flow3d_smooth_z": "1.0",
    "seg_cell_flow3d_smooth_xy": "0.5",
    "seg_cell_min_size": "2500",
    "seg_cell_stitch_threshold": "0.35",
    "seg_cell_normalize": "FALSE",
    "seg_cell_niter": "150",
    "seg_flow3d_smooth": "2.5",
    "seg_use_gpu": "FALSE",
    "seg_batch_size": "16",
    "seg_downsample": "1",
    "seg_gpu_device": "1",
    "seg_gpu_devices": "1",
    "seg_gpu_slots_per_device": "2",
    "seg_gpu_auto_tune": "FALSE",
    "seg_skip_if_exists": "TRUE",
    "seg_roi_enable": "FALSE",
    "seg_roi_threshold_method": "otsu",
    "seg_roi_min_size": "2500",
    "seg_roi_padding": "3,6,6",
    "seg_multi_roi_enable": "TRUE",
    "seg_multi_roi_max_components": "7",
    "seg_obj_filtering": "FALSE",
    "seg_min_z_slices": "6",
    "seg_min_object_volume": "6000",
    "seg_enable_merged": "FALSE",
    "seg_merged_volume_threshold": "2.5",
    "seg_merged_z_peak_threshold": "3",
    "seg_merged_score_threshold": "0.5",
    "seg_merged_smoothing_sigma": "1.5",
    "seg_merged_peak_height_ratio": "0.2",
    "seg_merged_peak_prominence_ratio": "0.15",
    "seg_merged_peak_distance": "5",
    "seg_merged_padding": "2,2,2",
    "seg_merged_min_overlap_ratio": "0.6",
    "seg_save_merged_analysis": "FALSE",
    "seg_save_merged_crops": "FALSE",
    "seg_reseg_batch_size": "8",
    "seg_relabel_mode": "nuclei_by_cell",
    "seg_boundary_mode": "shave",
    "seg_keep_unmatched": "TRUE",
    "seg_ensure_sequential": "FALSE",
    "seg_use_bfloat16": "TRUE",
    "seg_use_tensorrt": "FALSE",
    "seg_tensorrt_exact": "TRUE",
    "seg_memfix": "lean",
    "seg_band_ram_gb": "4",
    "seg_band_dir": "/tmp/band",
    "seg_ooc_ram_gb": "6",
    "seg_ooc_dir": "/tmp/ooc",
    "seg_tile_grid": "cellpose",
    "seg_tile_grid_halo": "FALSE",  # needs seg_tile_grid=anchored; round-tripped on its own below
    "seg_generate_performance_report": "TRUE",
    "seg_debug_mode": "TRUE",
    "seg_verbose_logging": "FALSE",
    "seg_save_preprocess_crops": "TRUE",
    "seg_save_preprocess_seg_crops": "TRUE",
    "seg_save_roi_visualization": "TRUE",
    "seg_save_roi_binary_mask": "TRUE",
    "seg_load_from_seg_crops": "TRUE",
    "seg_fix_fragments_before": "TRUE",
    "seg_fix_fragments_after": "TRUE",
    "seg_fragment_max_pct": "15",
    "seg_flow_percentile_low": "2.0",
    "seg_flow_percentile_high": "98.0",
    "seg_flow_norm3d": "FALSE",
    "seg_flow_invert": "TRUE",
    "seg_flow_noise_floor_enable": "TRUE",
    "seg_cell_flow_percentile_low": "3.0",
    "seg_cell_flow_percentile_high": "97.0",
    "seg_cell_flow_norm3d": "FALSE",
    "seg_cell_flow_invert": "TRUE",
    "seg_cell_flow_noise_floor_enable": "TRUE",
}

# api.run_segmentation writes each compartment's preprocessing field under BOTH method
# prefixes; only the prefix of the compartment's method is read, so the other is skipped.
_INACTIVE_PREFIXES = ("seg_stitch_", "seg_cell_stitch_")

# Family keys that cannot take a non-default value together with the rest of the fixture.
_ROUND_TRIPPED_SEPARATELY = {"seg_tile_grid_halo"}


class _Stop(Exception):
    """Raised by the stand-in orchestrator once it has seen its params."""


def _orchestrator_params(csv: dict[str, str], tmp_path: Path, *, with_csv: bool = True) -> dict:
    """The params dict api.run_segmentation hands the orchestrator for an adapter-built request."""
    import bfs2.segmentation.orchestrator as orchestrator
    from bfs2.api import run_segmentation

    scene = tmp_path / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(scene / "img_C0_T0001.tif"), np.zeros((2, 4, 4), np.uint16))
    request = params_to_segmentation_request(dict(csv), scene, tmp_path / "masks", "C0")
    if not with_csv:
        request = dataclasses.replace(request, extra_params=None)

    seen: dict = {}

    def _capture(**kwargs):
        seen.update(kwargs["params"])
        raise _Stop

    with (
        patch.object(orchestrator, "run_segmentation_pipeline", _capture),
        patch.object(orchestrator, "validate_segmentation_config", lambda *a, **k: None),
    ):
        run_segmentation(request)
    assert seen, "run_segmentation never reached the orchestrator"
    return seen


def _norm(value):
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in ("true", "false"):
        return text.lower()
    try:
        return float(text)
    except ValueError:
        return text


def _same(a, b) -> bool:
    a, b = _norm(a), _norm(b)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _family(tmp_path: Path) -> set[str]:
    """Registered keys api.run_segmentation writes from request fields (none from the CSV)."""
    written = _orchestrator_params(_SEGMENTATION_CSV, tmp_path, with_csv=False)
    return {k for k in written if k in REGISTERED and not k.startswith(_INACTIVE_PREFIXES)}


@pytest.mark.unit
def test_segmentation_request_carries_every_registered_csv_value(tmp_path):
    params = _orchestrator_params(_SEGMENTATION_CSV, tmp_path)
    differing = [
        f"{key}: CSV {_SEGMENTATION_CSV.get(key)!r} -> orchestrator {params[key]!r}"
        for key in sorted(params)
        if key in REGISTERED
        and not key.startswith(_INACTIVE_PREFIXES)
        and not _same(params[key], _SEGMENTATION_CSV.get(key))
    ]
    assert not differing, "the adapter-built request loses these CSV values:\n  " + "\n  ".join(differing)


@pytest.mark.unit
def test_the_segmentation_fixture_covers_the_family_with_non_default_values(tmp_path):
    """Guard on the guard: a family key the fixture omits, or sets to what the API would
    write with the CSV ignored, passes the round trip vacuously."""
    family = _family(tmp_path)
    assert family, "derived no family -- the capture is broken"
    assert not family - set(_SEGMENTATION_CSV), f"fixture misses: {sorted(family - set(_SEGMENTATION_CSV))}"

    ignored = _orchestrator_params({"voxel_xy_um": "0.3", "voxel_z_um": "0.3"}, tmp_path / "x", with_csv=False)
    vacuous = [key for key in sorted(family - _ROUND_TRIPPED_SEPARATELY) if _same(_SEGMENTATION_CSV[key], ignored[key])]
    assert not vacuous, f"fixture values equal to what the API writes anyway: {vacuous}"


@pytest.mark.unit
def test_segmentation_params_from_csv_leaves_blank_cells_at_the_default():
    kwargs = segmentation_params_from_csv(
        {"seg_model_nuc": "", "seg_nuclei_flow3d_smooth_z": "  ", "seg_cell_niter": "3.0"}
    )
    assert "model_nuc" not in kwargs and "nuclei_flow3d_smooth_z" not in kwargs
    assert kwargs["cell_niter"] == 3


@pytest.mark.unit
def test_segmentation_params_from_csv_rejects_an_unknown_literal():
    with pytest.raises(ValueError):
        segmentation_params_from_csv({"seg_relabel_mode": "cells_by_nuclei"})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gpus", "expected"),
    [
        ({"seg_gpu_devices": "auto"}, [0, 1]),
        ({"seg_gpu_devices": "", "seg_gpu_device": "auto"}, [0, 1]),
        ({}, [0, 1]),
        ({"seg_gpu_devices": "1"}, [1]),
        ({"seg_gpu_devices": "", "seg_gpu_device": "1"}, [1]),
    ],
)
def test_segmentation_request_expands_auto_gpu_devices(gpus, expected, tmp_path, monkeypatch):
    """`auto` (the registry default, and what a blank pair means on the Segment page) is
    every detected GPU, not device 0; the tracking adapter reads the pair the same way."""
    import bfs2.utils.gpu_scheduler as gpu_scheduler

    monkeypatch.setattr(gpu_scheduler, "detect_available_gpu_count", lambda: 2)
    request = params_to_segmentation_request(
        {**gpus, "voxel_xy_um": "0.2", "voxel_z_um": "0.5"}, tmp_path, tmp_path / "m", "C0"
    )
    assert request.gpu_devices == expected


@pytest.mark.unit
def test_segmentation_request_carries_the_tile_grid_halo(tmp_path):
    csv = {**_SEGMENTATION_CSV, "seg_tile_grid": "anchored", "seg_tile_grid_halo": "TRUE"}
    params = _orchestrator_params(csv, tmp_path)
    assert (params["seg_tile_grid"], params["seg_tile_grid_halo"]) == ("anchored", "true")
