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


def _denoise(out_dir: Path, vols: dict[int, np.ndarray | None], reference_tp: int | None = None) -> int:
    """Denoise ``vols`` (t -> volume, None = a task that fails) concurrently; return how many were written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    denoiser = _denoiser()
    denoiser.selfcal_reference_tp = reference_tp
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
    return done[0]


def _run(out_dir: Path, vols: dict[int, np.ndarray | None], reference_tp: int | None = None) -> dict:
    """Denoise ``vols`` like :func:`_denoise`, check every volume was written, and return the sidecar."""
    assert _denoise(out_dir, vols, reference_tp) == sum(v is not None for v in vols.values())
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


@pytest.mark.unit
def test_selfcal_reference_tp_measures_the_recast_even_when_queued_behind_every_other_timepoint(tmp_path):
    """Test that selfcal_reference_tp=8 freezes T8's recast, and that nothing deadlocks with more
    timepoints ahead of it (7) than the denoiser has in-flight slots (6)."""
    vols = {t: _volume(t, 30.0 + 10.0 * t, slow=False) for t in range(1, 9)}
    ref = _alone(tmp_path / "t8_alone", 8, vols[8])

    got = _run(tmp_path / "all", vols, reference_tp=8)

    assert got["raw_max"] == ref["raw_max"]
    assert got["components"] == ref["components"]
    assert got["settings"]["reference_tp"] == 8
    np.testing.assert_array_equal(
        tifffile.imread(tmp_path / "all" / "pos_C0_T0008.tif"),
        tifffile.imread(tmp_path / "t8_alone" / "pos_C0_T0008.tif"),
    )


@pytest.mark.unit
def test_selfcal_reference_tp_outside_the_run_fails_instead_of_measuring_another_timepoint(tmp_path, capsys):
    """Test that a reference timepoint the run leaves out, with no recorded recast, fails every task
    rather than freezing the first timepoint's recast under the reference's name."""
    out_dir = tmp_path / "pos"
    vols = {1: _volume(1, 40.0, slow=False), 2: _volume(2, 90.0, slow=False)}

    assert _denoise(out_dir, vols, reference_tp=5) == 0

    assert not list(out_dir.glob("*.tif"))
    assert not (out_dir / runner.SELFCAL_SIDECAR).exists()
    assert "selfcal_reference_tp=5" in capsys.readouterr().out


@pytest.mark.unit
def test_a_resumed_run_reuses_the_recast_recorded_for_its_reference_tp(tmp_path):
    """Test that a resumed run without its reference timepoint reuses the recast recorded with it, and
    that a recast recorded without a reference is not taken for it."""
    vols = {t: _volume(t, 30.0 + 20.0 * t, slow=False) for t in (1, 2, 3)}
    full = tmp_path / "full"
    _run(full, vols, reference_tp=2)
    expected = tifffile.imread(full / "pos_C0_T0003.tif")
    (full / "pos_C0_T0003.tif").unlink()

    _run(full, {3: vols[3]}, reference_tp=2)

    np.testing.assert_array_equal(tifffile.imread(full / "pos_C0_T0003.tif"), expected)

    plain = tmp_path / "plain"
    _run(plain, vols)  # T1's recast, recorded with no reference
    (plain / "pos_C0_T0003.tif").unlink()
    assert _denoise(plain, {3: vols[3]}, reference_tp=2) == 0


@pytest.mark.unit
def test_reference_first_submits_the_reference_timepoint_before_the_others():
    """Test that the reference leads the run's timepoints, and that one outside the range adds nothing."""

    def timepoints(tp_range):
        lo, hi = tp_range or (1, 5)
        return ((t, f"T{t}") for t in range(1, 6) if lo <= t <= hi)

    def order(tp_range, reference_tp):
        return [t for t, _ in runner._reference_first(timepoints, tp_range, reference_tp)]

    assert order(None, 3) == [3, 1, 2, 4, 5]
    assert order((2, 4), 4) == [4, 2, 3]
    assert order((1, 2), 3) == [1, 2]
    assert order(None, None) == [1, 2, 3, 4, 5]
