"""A failed CellProfiler measurement must fail the run, not leave NaN columns behind.

Every CP measurement used to sit in an ``except Exception`` that logged a warning: the
measurement's columns were then missing for that timepoint, became NaN when timepoints
were combined, and ``run_feature_extraction_pipeline`` returned normally. An
out-of-memory error was indistinguishable from an object with nothing to measure.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("cp_measure")


def _write_tiny_project(root):
    masks_dir = root / "segmentation" / "nuclei"
    raw_dir = root / "preprocessed"
    scene = "exp_S00"
    (masks_dir / scene).mkdir(parents=True)
    (raw_dir / scene).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for t in range(2):
        lab = np.zeros((4, 16, 16), dtype=np.uint16)
        lab[1:3, 2:6, 2:6] = 5
        lab[1:3, 9:14, 8:12] = 9
        tifffile.imwrite(masks_dir / scene / f"{scene}_T{t:04d}_cp_masks.tif", lab)
        tifffile.imwrite(
            raw_dir / scene / f"{scene}_C0_T{t:04d}.tif", rng.integers(100, 4000, (4, 16, 16)).astype(np.uint16)
        )
    return masks_dir, raw_dir, root / "features"


def _params():
    return {
        "compartments": ["segmentation/nuclei"],
        "feat_mask_pattern_segmentation/nuclei": "*_cp_masks*.tif",
        "basic_metrics": "voxels,int_mean",
        "position_metrics": "centroid",
        "cp_enabled": True,
        "cp_use_gpu": False,
        "cp_enable_intensity": True,
        "cp_timing_logs": False,
        "feat_io_workers": 1,
        "feat_compute_workers": 1,
    }


def _out_of_memory(*_args, **_kwargs):
    raise MemoryError("injected: cannot allocate 48 GiB")


@pytest.mark.integration
def test_cp_measurement_failure_refuses_to_write_the_table(tmp_path, monkeypatch):
    """Test that an out-of-memory CP measurement fails the run instead of leaving NaN columns."""
    import bfs2.features.cp_measure_wrapper as wrapper
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    real_core = wrapper.get_core_measurements()
    monkeypatch.setattr(wrapper, "get_core_measurements", lambda: {**real_core, "intensity": _out_of_memory})

    masks_dir, raw_dir, out_dir = _write_tiny_project(tmp_path)
    with pytest.raises(RuntimeError, match=r"2 CellProfiler measurement task\(s\) failed") as err:
        run_feature_extraction_pipeline(masks_dir, raw_dir, out_dir, channels=["C0"], use_gpu=False, params=_params())

    message = str(err.value)
    assert "scene exp_S00" in message and "t=0" in message and "t=1" in message
    assert "'intensity' failed" in message and "MemoryError" in message
    assert not (out_dir / "features.csv").exists(), "a partial table must not be written"


@pytest.mark.integration
def test_cp_measurements_still_succeed_when_nothing_fails(tmp_path):
    """Test that the happy path still writes the table with the CP intensity columns."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir, raw_dir, out_dir = _write_tiny_project(tmp_path)
    result = run_feature_extraction_pipeline(
        masks_dir, raw_dir, out_dir, channels=["C0"], use_gpu=False, params=_params()
    )

    df = pd.read_csv(result["output_path"])
    assert len(df) == 4  # 2 objects x 2 timepoints
    cp_cols = [c for c in df.columns if c.startswith("cp_Intensity_MeanIntensity")]
    assert cp_cols and not df[cp_cols].isna().any().any()


@pytest.mark.unit
def test_gpu_3d_sizeshape_failure_raises_instead_of_a_silent_cpu_fallback(monkeypatch):
    """Test that a GPU 3D size/shape error is raised, not replaced by CPU results for one timepoint.

    The old fallback filled that timepoint from cp_measure's CPU implementation while every
    other timepoint came from the GPU one, visible only in an opt-in timing line.
    """
    import bfs2.features.cp_measure_gpu.measureobjectsizeshape as ss

    def _gpu_oom(**_kwargs):
        raise MemoryError("injected: Out of memory allocating 12 GiB")

    monkeypatch.setattr(ss, "GPU_AVAILABLE", True)
    monkeypatch.setattr(ss, "cp", np, raising=False)  # unique() is all the pre-dispatch code needs
    monkeypatch.setattr(ss, "to_gpu", lambda a: a)
    monkeypatch.setattr(ss, "_compute_sizeshape_3d_gpu", _gpu_oom)

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[1:3, 2:6, 2:6] = 1
    with pytest.raises(RuntimeError, match="GPU 3D size/shape measurement failed.*MemoryError") as err:
        ss.get_sizeshape_gpu(masks, np.ones_like(masks, dtype=np.float32), use_gpu=True)
    assert "cp_use_gpu=False" in str(err.value)


@pytest.mark.unit
def test_gpu_3d_sizeshape_fatal_cuda_error_still_aborts(monkeypatch):
    """Test that a destroyed CUDA context in GPU size/shape exits, not just raises RuntimeError.

    The wrapper's fatal-CUDA check sees only the RuntimeError that replaces the old CPU
    fallback, so get_sizeshape_gpu must run the check on the original error itself.
    """
    import sys

    import bfs2.features.cp_measure_gpu.measureobjectsizeshape as ss
    from tests.test_features.test_cp_measure_fatal_cuda import _FakeCUDARuntimeError, _make_cuda_mock_modules

    def _illegal_address(**_kwargs):
        raise _FakeCUDARuntimeError("cudaErrorIllegalAddress: an illegal memory access was encountered")

    for name, module in _make_cuda_mock_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(ss, "GPU_AVAILABLE", True)
    monkeypatch.setattr(ss, "cp", np, raising=False)
    monkeypatch.setattr(ss, "to_gpu", lambda a: a)
    monkeypatch.setattr(ss, "_compute_sizeshape_3d_gpu", _illegal_address)

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[1:3, 2:6, 2:6] = 1
    with pytest.raises(SystemExit):
        ss.get_sizeshape_gpu(masks, np.ones_like(masks, dtype=np.float32), use_gpu=True)
