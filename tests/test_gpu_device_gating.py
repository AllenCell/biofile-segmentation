"""GPU gating must follow the device probe, not a bare ``import cupy``.

CuPy and nvCOMP both import successfully on a host with no usable CUDA device
(``CUDA_VISIBLE_DEVICES=""``, a CPU-only machine, WSL without GPU passthrough);
the failure only surfaces on the first kernel launch. Modules that set their GPU
flag from the import alone therefore take the GPU path and raise
``cudaErrorNoDevice`` mid-run, which the tracking orchestrator swallows per
timepoint -- ``bfs batch --stages track --gpu=False`` exited 0 having written
zero tracks -- and which fails every OME-Zarr conversion outright.

These run in a subprocess with a stub ``cupy`` installed ahead of BFS2 so the
"imports but cannot launch a kernel" state is reproducible on any machine,
including CI, where CuPy is not installed at all and the bug is invisible.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

# A cupy whose pools construct but whose first kernel launch fails -- exactly
# what a real device-less host does, and what xp._probe_cupy_runtime catches.
_STUB_CUPY = """
import sys, types

cupy = types.ModuleType("cupy")
cupy.__version__ = "14.2.0"


class _NoDevice(RuntimeError):
    pass


class _Pool:
    def free_all_blocks(self):
        return None


def _no_device(*args, **kwargs):
    raise _NoDevice("cudaErrorNoDevice: no CUDA-capable device is detected")


cupy.get_default_memory_pool = lambda: _Pool()
cupy.get_default_pinned_memory_pool = lambda: _Pool()
cupy.asarray = _no_device
cupy.ndarray = type("ndarray", (), {})
cupy.cuda = types.ModuleType("cupy.cuda")
cupy.cuda.Device = _no_device
cupy.cuda.runtime = types.ModuleType("cupy.cuda.runtime")
cupy.cuda.runtime.getDeviceCount = _no_device
sys.modules["cupy"] = cupy
sys.modules["cupy.cuda"] = cupy.cuda
"""


def _probe(body: str) -> str:
    """Import BFS2 behind the stub cupy and report the resulting flags."""
    script = textwrap.dedent(_STUB_CUPY) + textwrap.dedent(body)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout.strip()


@pytest.mark.unit
def test_stub_cupy_makes_the_shared_probe_report_no_gpu():
    """The stub must reproduce the real failure, or every test below is vacuous."""
    assert _probe("from bfs2.utils.xp import HAS_CUPY; print(HAS_CUPY)") == "False"


@pytest.mark.unit
def test_tracking_modules_disable_gpu_when_cupy_has_no_device():
    """Every tracking module's USE_GPU must be False when no device is usable."""
    output = _probe(
        """
        from bfs2.tracking.gap_closing import USE_GPU as gap_closing
        from bfs2.tracking.iou_matching import GPU_HUNGARIAN_AVAILABLE, USE_GPU as iou_matching
        from bfs2.tracking.nucleus_tracker import USE_GPU as nucleus_tracker
        from bfs2.tracking.track_postprocessing import USE_GPU as track_postprocessing
        from bfs2.tracking.cost_functions import USE_GPU as cost_functions
        from bfs2.tracking.tracking_statistics import HAS_CUPY as tracking_statistics
        from bfs2.tracking.orchestrator import GPU_AVAILABLE as orchestrator
        print(gap_closing, iou_matching, nucleus_tracker, track_postprocessing, cost_functions)
        print(tracking_statistics, orchestrator)
        print(GPU_HUNGARIAN_AVAILABLE)
        """
    )
    flags, more_flags, hungarian = output.splitlines()
    assert flags == "False False False False False"
    # tracking_statistics feeds a hardcoded use_gpu=True call; orchestrator drives
    # the "GPU Status" banner and must not claim ENABLED on a device-less host.
    assert more_flags == "False False"
    assert hungarian == "False"


@pytest.mark.unit
def test_track_statistics_are_computed_on_cpu_when_cupy_has_no_device():
    """The orchestrator hardcodes use_gpu=True and swallows failures, so a stale
    flag here dropped every statistic with only a WARNING in the log."""
    output = _probe(
        """
        from bfs2.tracking.nucleus_tracker import Nucleus
        from bfs2.tracking.tracking_statistics import compute_track_statistics_gpu

        tracks = {
            1: [
                Nucleus(label_id=1, mask=None, timepoint=t, centroid=(0.0, float(t), 0.0), area=10)
                for t in range(1, 4)
            ]
        }
        compute_track_statistics_gpu(tracks, use_gpu=True, spacing_zyx=(1.0, 0.5, 0.5))
        second = tracks[1][1]
        print(second.trajectory_y, second.distance_traveled)
        """
    )
    # One voxel of Y travel at 0.5 um spacing.
    assert output == "0.5 0.5"


@pytest.mark.unit
def test_shared_helpers_report_no_gpu_when_cupy_has_no_device():
    """Timing, memory and scheduling helpers must not claim a GPU is present."""
    # Not asserted here: detect_available_gpu_count(), which deliberately falls
    # back to torch when CuPy is unusable and so still reports this host's real
    # GPUs under the stub.
    output = _probe(
        """
        from bfs2.utils.timer import HAS_CUPY as timer
        from bfs2.utils.memory import HAS_CUPY as memory
        from bfs2.utils.gpu_scheduler import _HAVE_CUPY as scheduler
        from bfs2.classification.classifier import HAS_CUML
        print(timer, memory, scheduler, HAS_CUML)
        """
    )
    assert output == "False False False False"


@pytest.mark.unit
def test_cpu_ridge_is_offered_when_cupy_has_no_device():
    """The GPU Ridge entry replaces the CPU one via an elif, so a stale flag left
    `ridge_gpu` as the only Ridge available -- and it failed at fit()."""
    output = _probe(
        """
        from bfs2.classification.classifier_trainer import AVAILABLE_CLASSIFIERS, HAS_GPU_RIDGE
        print(HAS_GPU_RIDGE)
        print(sorted(name for name in AVAILABLE_CLASSIFIERS if "ridge" in name))
        """
    )
    has_gpu_ridge, ridge_entries = output.splitlines()
    assert has_gpu_ridge == "False"
    assert ridge_entries == "['ridge']"


@pytest.mark.unit
def test_extract_nuclei_from_mask_measures_on_cpu_when_cupy_has_no_device():
    """The call that failed once per timepoint must return nuclei, not raise."""
    output = _probe(
        """
        import numpy as np
        from bfs2.tracking.nucleus_tracker import extract_nuclei_from_mask

        mask = np.zeros((4, 8, 8), dtype=np.uint16)
        mask[1:3, 2:5, 2:5] = 1
        mask[1:3, 5:7, 5:7] = 2
        nuclei = extract_nuclei_from_mask(mask, timepoint=1, voxel_size=(1.0, 0.5, 0.5))
        print(len(nuclei), sorted(n.label_id for n in nuclei))
        """
    )
    assert output == "2 [1, 2]"


@pytest.mark.unit
def test_nvcomp_error_names_the_device_not_the_package_when_it_is_installed():
    """HAVE_NVCOMP False now has two causes with completely different remedies,
    so "nvCOMP not installed" would send the user down the wrong path."""
    output = _probe(
        """
        import sys, types
        nvidia = sys.modules.setdefault("nvidia", types.ModuleType("nvidia"))
        nvidia.nvcomp = types.ModuleType("nvidia.nvcomp")
        sys.modules["nvidia.nvcomp"] = nvidia.nvcomp

        from bfs2.postprocessing.nvcomp_codec import get_nvcomp_codec
        try:
            get_nvcomp_codec(0)
        except RuntimeError as exc:
            print(exc)
        """
    )
    assert "no usable CUDA device" in output
    assert "not installed" not in output
    # Actionable: name what to check, not just what failed.
    assert "CUDA_VISIBLE_DEVICES" in output


@pytest.mark.unit
def test_nvcomp_is_unavailable_when_cupy_has_no_device():
    """HAVE_NVCOMP must mean "usable", so the converter picks the CPU zstd path."""
    output = _probe(
        """
        import sys, types
        # Stand in for the optional nvidia.nvcomp wheel so the probe, not the
        # missing package, is what decides.
        nvidia = sys.modules.setdefault("nvidia", types.ModuleType("nvidia"))
        nvidia.nvcomp = types.ModuleType("nvidia.nvcomp")
        sys.modules["nvidia.nvcomp"] = nvidia.nvcomp

        from bfs2.postprocessing.nvcomp_codec import HAVE_NVCOMP
        from bfs2.postprocessing import omezarr_converter
        print(HAVE_NVCOMP, omezarr_converter.HAVE_NVCOMP)
        """
    )
    assert output == "False False"
