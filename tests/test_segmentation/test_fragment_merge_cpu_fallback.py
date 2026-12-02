"""The fragment merge must run on a host with no CUDA device.

``apply_fragment_merge`` passed ``use_gpu=True`` unconditionally, and the merger only
fell back to NumPy when ``import cupy`` failed. CuPy imports fine on a CPU-only host, so
the first array raised ``cudaErrorNoDevice`` and segmentation with
``seg_merge_fragments`` on could not run there at all.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei
from bfs2.segmentation.orchestrator import apply_fragment_merge

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS = {"seg_merge_fragments": "true", "voxel_xy_um": "0.5", "voxel_z_um": "0.5"}


def _split_nucleus() -> np.ndarray:
    """A sphere cut into two halves (labels 1, 2) beside an intact sphere (3)."""
    zz, yy, xx = np.mgrid[:24, :48, :48]
    masks = np.zeros((24, 48, 48), np.uint16)
    first = (zz - 12) ** 2 + (yy - 14) ** 2 + (xx - 14) ** 2 <= 64
    masks[first & (xx < 14)] = 1
    masks[first & (xx >= 14)] = 2
    masks[(zz - 12) ** 2 + (yy - 34) ** 2 + (xx - 34) ** 2 <= 64] = 3
    return masks


def _reference_on_cpu() -> np.ndarray:
    merged, _audit = merge_oversegmented_nuclei(_split_nucleus(), use_gpu=False)
    return merged


@pytest.mark.unit
def test_the_fixture_is_a_real_merge():
    """Guard on the guards below: the halves must actually merge, or agreement is vacuous."""
    assert sorted(np.unique(_reference_on_cpu()).tolist()) == [0, 2, 3]


@pytest.mark.unit
def test_apply_fragment_merge_runs_on_cpu_without_a_cuda_device(monkeypatch, caplog):
    import bfs2.utils.xp as xp_module

    monkeypatch.setattr(xp_module, "HAS_CUPY", False)
    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.orchestrator"):
        merged = apply_fragment_merge(_split_nucleus(), PARAMS)

    assert np.array_equal(merged, _reference_on_cpu())
    assert "[fragment-merge] nuclei on CPU" in caplog.text


@pytest.mark.integration
def test_apply_fragment_merge_survives_a_host_where_cupy_imports_but_no_device_exists(tmp_path):
    """The real failure: cupy is installed, CUDA_VISIBLE_DEVICES hides every device."""
    pytest.importorskip("cupy", reason="the failure needs cupy installed with no visible device")
    out = tmp_path / "merged.npy"
    code = (
        "import sys, numpy as np\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import bfs2\n"
        "assert bfs2.__file__.startswith(sys.argv[1]), bfs2.__file__\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from test_fragment_merge_cpu_fallback import PARAMS, _split_nucleus\n"
        "from bfs2.segmentation.orchestrator import apply_fragment_merge\n"
        "np.save(sys.argv[3], apply_fragment_merge(_split_nucleus(), PARAMS))\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT), str(Path(__file__).parent), str(out)],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert np.array_equal(np.load(out), _reference_on_cpu())


@pytest.mark.gpu
def test_gpu_and_cpu_merges_agree():
    from bfs2.utils.xp import HAS_CUPY

    if not HAS_CUPY:
        pytest.skip("needs a usable CUDA device")
    merged_gpu, _audit = merge_oversegmented_nuclei(_split_nucleus(), use_gpu=True)
    assert np.array_equal(merged_gpu, _reference_on_cpu())
