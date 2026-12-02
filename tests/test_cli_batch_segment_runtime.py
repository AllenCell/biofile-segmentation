"""Segmentation runtime reuse across scenes in one `bfs batch` process.

`batch` calls `_run_batch_pipeline` once per file and `preload_segmentation_models` has
no cache of its own, so every scene paid a fresh Cellpose load + `.to(device)` (plus any
torch.compile / TensorRT build). The GUI builds the pool and scheduler ONCE for all
scenes (pages/segment.py), which is why headless was slower on the same data.

Re-running the slot autotune per file made it worse: it reads live free VRAM, and the
previous pool is still held by torch's caching allocator, so the slot count ratcheted
down as the run progressed.
"""

from __future__ import annotations

import pytest

from bfs2.cli import (
    _SEG_RUNTIME_CACHE,
    _segmentation_batch_workers,
    _segmentation_runtime_key,
    _segmentation_worker_count,
)
from bfs2.config._default_params import DEFAULT_PARAMS


@pytest.fixture(autouse=True)
def _clear_cache():
    _SEG_RUNTIME_CACHE.clear()
    yield
    _SEG_RUNTIME_CACHE.clear()


def _params(**overrides) -> dict[str, str]:
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_model_nuc": "cpsam",
        "seg_model_cyto": "cpsam",
        "seg_use_bfloat16": "True",
        "seg_use_tensorrt": "False",
        "seg_batch_size": "64",
    }
    params.update(overrides)
    return params


@pytest.mark.unit
def test_same_settings_produce_the_same_key():
    a = _segmentation_runtime_key(_params(), [0, 1], 2, True, "/project/.trt_cache")
    b = _segmentation_runtime_key(_params(), [0, 1], 2, True, "/project/.trt_cache")
    assert a == b


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"seg_model_nuc": "other_model"},
        {"seg_model_cyto": "other_model"},
        {"seg_run_nuclei": "False"},
        {"seg_run_cyto": "True"},
        {"seg_use_bfloat16": "False"},
        # preload_segmentation_models hands params to _maybe_compile_model, so a
        # TensorRT engine is baked into the pooled instance.
        {"seg_use_tensorrt": "True"},
        {"seg_batch_size": "32"},
    ],
)
def test_every_model_defining_param_changes_the_key(override):
    """A run whose model, precision or compilation differs must never reuse another's
    pool."""
    base = _segmentation_runtime_key(_params(), [0], 1, True, "/project/.trt_cache")
    assert _segmentation_runtime_key(_params(**override), [0], 1, True, "/project/.trt_cache") != base


@pytest.mark.unit
def test_devices_slots_and_gpu_flag_change_the_key():
    base = _segmentation_runtime_key(_params(), [0], 1, True, "/project/.trt_cache")
    assert _segmentation_runtime_key(_params(), [0, 1], 1, True, "/project/.trt_cache") != base
    assert _segmentation_runtime_key(_params(), [0], 2, True, "/project/.trt_cache") != base
    assert _segmentation_runtime_key(_params(), [0], 1, False, "/project/.trt_cache") != base


@pytest.mark.unit
def test_key_is_hashable_so_it_can_index_the_cache():
    key = _segmentation_runtime_key(_params(), [0, 1], 2, True, "/project/.trt_cache")
    _SEG_RUNTIME_CACHE[key] = ("scheduler", "pool")
    assert _SEG_RUNTIME_CACHE[key] == ("scheduler", "pool")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("batch_workers", "slots", "n_gpus", "expected"),
    [
        (8, 1, 1, 1),  # capped by pool size, not by the worker request
        (8, 2, 2, 4),
        (2, 4, 2, 2),  # capped by the worker request
        (1, 1, 1, 1),
        (8, 1, 1, 1),
    ],
)
def test_worker_count_is_capped_to_total_gpu_slots(batch_workers, slots, n_gpus, expected):
    """Surplus workers block in _borrow_model_from_pool, which POLLS every 30s — so
    over-subscribing turns contention into stalls. Headless previously used a flat
    3 * n_gpus and ignored seg_batch_workers entirely."""
    assert _segmentation_worker_count(batch_workers, slots, n_gpus, use_gpu=True) == expected


@pytest.mark.unit
def test_worker_count_is_one_on_cpu():
    assert _segmentation_worker_count(8, 4, 2, use_gpu=False) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seg_batch_workers", "use_gpu", "n_gpus", "expected"),
    [
        (1, True, 2, 2),  # default on a 2-GPU box scales up
        (1, True, 1, 1),
        (4, True, 2, 4),  # an explicit choice is respected
        (1, False, 2, 1),  # CPU run
    ],
)
def test_batch_workers_auto_scales_to_the_gpu_count(seg_batch_workers, use_gpu, n_gpus, expected):
    assert _segmentation_batch_workers(seg_batch_workers, n_gpus, use_gpu) == expected


@pytest.mark.unit
def test_batch_segment_preloads_models_with_the_output_dir_as_project_root(tmp_path, monkeypatch):
    """`bfs batch` passed no project_root to the model pool, so built-in TensorRT engines
    cached under the CWD (`/app/.trt_cache` in the container) instead of the project."""
    from bfs2.cli import BFS2CLI
    from bfs2.segmentation import orchestrator

    project_root = tmp_path / "project"
    _make_scene(project_root)
    params = _batch_segment_params()
    seen: dict[str, str] = {}

    def fake_preload(params, **_kwargs):
        seen["project_root"] = params.get("project_root", "")
        raise orchestrator.ModelDependencyError("stop after the pool is requested")

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", fake_preload)

    with pytest.raises(orchestrator.ModelDependencyError):
        BFS2CLI()._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(project_root),
            stages=["segment"],
            params=params,
            gpu=False,
            verbose=False,
        )
    assert seen["project_root"] == str(project_root)
    assert params["project_root"] == "", "the caller's params must not be mutated"


@pytest.mark.unit
def test_with_tensorrt_each_engine_cache_root_gets_its_own_pool():
    """The pool's TensorRT build saves its engine under the cache root, so one pool reused
    for a second root leaves that root with no saved engine."""
    trt = _params(seg_use_tensorrt="True")
    a = _segmentation_runtime_key(trt, [0], 1, True, "/project_a/.trt_cache")
    b = _segmentation_runtime_key(trt, [0], 1, True, "/project_b/.trt_cache")
    assert a != b


@pytest.mark.unit
def test_without_tensorrt_the_cache_root_does_not_split_the_pool():
    """Nothing is saved without TensorRT, so a second output dir keeps reusing the pool."""
    no_trt = _params(seg_use_tensorrt="False")
    a = _segmentation_runtime_key(no_trt, [0], 1, True, "/project_a/.trt_cache")
    b = _segmentation_runtime_key(no_trt, [0], 1, True, "/project_b/.trt_cache")
    assert a == b


def _batch_segment_params(**overrides) -> dict[str, str]:
    params = {row["Parameter"]: str(row["Value"]) for row in DEFAULT_PARAMS}
    params.update(
        {
            "project_root": "",
            "seg_nuclei_input_source": "Label-Free",
            "seg_skip_if_exists": "false",
            "seg_use_cropped": "true",
            "crop_enabled": "true",
            "seg_structure_enable": "false",
            "scene": "0",
            "lf_nuclei_channel_index": "1",
            "seg_nuclei_flow_threshold": "0.0",
            "seg_nuclei_cellprob_threshold": "0.0",
            "seg_nuclei_min_size": "100",
            "seg_nuclei_stitch_threshold": "0.0",
            "seg_anisotropy_override": "true",
            "seg_anisotropy_override_value": "1.0",
            "seg_gpu_slots_per_device": "1",
            "seg_gpu_auto_tune": "false",
        }
    )
    params.update(overrides)
    return params


def _make_scene(project_root) -> None:
    scene_dir = project_root / "preprocessed" / "LabelFree_Crop" / "sample_S0"
    scene_dir.mkdir(parents=True)
    (scene_dir / "sample_S0_C1_T0001.tif").touch()


@pytest.mark.unit
def test_batch_segment_preloads_again_for_a_second_output_dir_with_tensorrt(tmp_path, monkeypatch):
    """One process segmenting two output dirs with the same settings reused the first
    dir's pool, so with BFS2_TRT_CACHE_DIR unset the second dir never got a saved engine."""
    from bfs2 import cli
    from bfs2.segmentation import orchestrator
    from bfs2.types.results import SegmentationResult
    from bfs2.utils.trt_cache import TRT_CACHE_DIR_ENV

    monkeypatch.delenv(TRT_CACHE_DIR_ENV, raising=False)
    preloaded_for: list[str] = []

    def fake_preload(params, **_kwargs):
        preloaded_for.append(params["project_root"])
        return {}, {}

    def fake_run_segmentation(request, **_kwargs):
        return SegmentationResult(success=False, error_message="not run in this test")

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", fake_preload)
    monkeypatch.setattr(cli, "run_segmentation", fake_run_segmentation)

    roots = [tmp_path / "project_a", tmp_path / "project_b"]
    for root in roots:
        _make_scene(root)
        cli.BFS2CLI()._run_batch_pipeline(
            input_path=str(tmp_path / "sample.nd2"),
            output_dir=str(root),
            stages=["segment"],
            params=_batch_segment_params(seg_use_tensorrt="true"),
            gpu=False,
            verbose=False,
        )

    assert preloaded_for == [str(root) for root in roots]


@pytest.mark.unit
def test_batch_segment_reads_cells_from_their_source_and_a_2d_scene_with_2d_stitching(tmp_path, monkeypatch):
    """Two fixes on one headless run of a 2-D time-lapse.

    The cell channel was looked up beside the nuclei, in the denoised folder that holds
    only the nuclei channel, so cells were skipped with "Cyto: C1 (0 files)". And a
    single-plane input left at 3d_flows segmented nothing, since 3-D flows on one plane
    returns an empty mask; it now runs 2D+stitching and writes segmented/<x>_2d_stitched.
    """
    import numpy as np
    import tifffile

    from bfs2 import cli
    from bfs2.segmentation import orchestrator
    from bfs2.types.results import SegmentationResult

    project_root = tmp_path / "project"
    denoised = project_root / "preprocessed" / "Raw_Denoised" / "sample_S0"
    raw = project_root / "preprocessed" / "Raw" / "sample_S0"
    for folder, channels in ((denoised, (0,)), (raw, (0, 1))):
        folder.mkdir(parents=True)
        for c in channels:
            tifffile.imwrite(folder / f"sample_S0_C{c}_T0001.tif", np.zeros((1, 8, 8), dtype=np.uint16))
    requests = []

    def fake_run_segmentation(request, **_kwargs):
        requests.append(request)
        return SegmentationResult(success=False, error_message="not run in this test")

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", lambda params, **_kw: ({}, {}))
    monkeypatch.setattr(cli, "run_segmentation", fake_run_segmentation)

    cli.BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "sample.nd2"),
        output_dir=str(project_root),
        stages=["segment"],
        params=_batch_segment_params(
            seg_nuclei_input_source="Raw Denoised",
            seg_cell_input_source="Raw (no preprocessing)",
            seg_run_cyto="true",
            nuclei_channel_index="0",
            cyto_channel_index="1",
            seg_use_cropped="false",
            crop_enabled="false",
            seg_nuclei_method="3d_flows",
            seg_cell_method="3d_flows",
        ),
        gpu=False,
        verbose=False,
    )

    (request,) = requests
    assert request.cyto_input_override.parent == raw
    assert request.nuclei_method == "2d_stitched"
    assert request.cell_method == "2d_stitched"
    assert request.output_dir.parent.name == "Raw_Denoised_2d_stitched"
