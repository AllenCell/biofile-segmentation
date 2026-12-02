"""The selfcal recast must come from a defined timepoint, not from whichever finishes first.

``ThreadedDenoiser`` froze a position's recast (raw_max, then mode / noise sigma / out_max) from the
first task to reach each step, so with two GPU slots or a deep prefetch the result depended on
thread scheduling. The reference is now the first timepoint submitted (its lowest), and every other
timepoint of the position waits for it.

The fake model makes the reference's eval slow, so a later timepoint always finishes first.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import denoise_cp3_runner as runner

PARAMS = {"raw_max_mult": 3.13, "out_min_pct": 0.0, "out_max_pct": 99.99}
SLOW_MARKER = 60000  # a voxel this bright rescales to 1.0, which the fake model reads as "be slow"


class _MarkedModel:
    """Stands in for a Cellpose DenoiseModel: a smooth function of the input, slow when marked."""

    def __init__(self, delay_s: float = 0.6):
        self.delay_s = delay_s

    def eval(self, x, **_kwargs):
        if float(x[0, 0, 0]) >= 0.999:
            time.sleep(self.delay_s)
        return np.sqrt(np.asarray(x, dtype=np.float32)) * np.float32(0.8)


def _volume(seed: int, scale: float, *, slow: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = (rng.gamma(2.0, scale, size=(6, 48, 40))).astype(np.float32)
    vol[:, 10:20, 8:22] += 4 * scale  # a bright "nucleus" per plane
    vol[0, 0, 0] = SLOW_MARKER if slow else 0.0
    return vol


def _denoiser() -> runner.ThreadedDenoiser:
    return runner.ThreadedDenoiser(gpu_models=[(-1, _MarkedModel()), (-1, _MarkedModel())], max_workers=4)


def _task(out_dir: Path, t_idx: int, vol: np.ndarray | None) -> runner.DenoiseTask:
    return runner.DenoiseTask(
        t_idx=t_idx,
        channel=0,
        vol=None if vol is None else vol.copy(),
        output_path=out_dir / f"pos_C0_T{t_idx:04d}.tif",
        rescale_params=dict(PARAMS),
        input_path=None if vol is not None else out_dir / "missing_input.tif",
        scene_key=str(out_dir),
    )


def _run(out_dir: Path, vols: dict[int, np.ndarray | None]) -> dict:
    """Denoise ``vols`` (t -> volume, None = a task that fails) concurrently; return the sidecar."""
    out_dir.mkdir(parents=True)
    denoiser = _denoiser()
    try:
        done: list[int] = []

        def _go():
            done.append(
                denoiser.process_tasks_parallel([_task(out_dir, t, v) for t, v in vols.items()], "selfcal", "3d")
            )

        worker = threading.Thread(target=_go, daemon=True)
        worker.start()
        worker.join(timeout=60)
        assert not worker.is_alive(), "selfcal tasks deadlocked"
    finally:
        denoiser.shutdown()
    assert done == [sum(v is not None for v in vols.values())]
    return json.loads((out_dir / runner.SELFCAL_SIDECAR).read_text(encoding="utf-8"))["0"]


def _alone(out_dir: Path, t_idx: int, vol: np.ndarray) -> dict:
    """The recast ``vol`` freezes when it is the only timepoint of its position."""
    return _run(out_dir, {t_idx: vol})


@pytest.mark.unit
def test_selfcal_recast_comes_from_the_first_timepoint_when_a_later_one_finishes_first(tmp_path):
    """Test that T1's recast is frozen even though T2's eval finishes long before T1's."""
    t1 = _volume(1, 40.0, slow=True)
    t2 = _volume(2, 90.0, slow=False)  # different statistics -> a different recast of its own
    ref = _alone(tmp_path / "t1_alone", 1, t1)

    got = _run(tmp_path / "both", {1: t1, 2: t2})

    assert got["raw_max"] == ref["raw_max"]
    assert got["components"] == ref["components"]
    np.testing.assert_array_equal(
        tifffile.imread(tmp_path / "both" / "pos_C0_T0001.tif"),
        tifffile.imread(tmp_path / "t1_alone" / "pos_C0_T0001.tif"),
    )


@pytest.mark.unit
def test_selfcal_reference_that_fails_hands_the_recast_to_the_next_timepoint(tmp_path):
    """Test that when T1 fails, T2 (not the faster T3) measures the recast and nothing deadlocks."""
    t2 = _volume(2, 40.0, slow=True)
    t3 = _volume(3, 90.0, slow=False)
    ref = _alone(tmp_path / "t2_alone", 2, t2)

    got = _run(tmp_path / "three", {1: None, 2: t2, 3: t3})

    assert got["raw_max"] == ref["raw_max"]
    assert got["components"] == ref["components"]
    assert not (tmp_path / "three" / "pos_C0_T0001.tif").exists()
