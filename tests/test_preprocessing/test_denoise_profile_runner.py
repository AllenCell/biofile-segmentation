"""The CP3 runner's cross-project profile statistics and the dynamic-baseline recast.

The profile measures, per denoised volume, the selfcal recast components (by the
selfcal formulas, bit for bit) and a foreground anchor. Dynamic mode on a baseline
moves the selfcal (or constant) recast by each timepoint's bounded, EMA-smoothed
drift from its scene's reference timepoint, in timepoint order whatever order the
evals finish in. A per-plane fake model stands in for Cellpose (CI has none).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import denoise_cp3_runner as runner

pytest.importorskip("scipy")


class _PlaneModel:
    def eval(self, x, **_kwargs):
        x = np.asarray(x, dtype=np.float32)
        return np.sqrt(x) * np.float32(0.8) - np.float32(0.01)


def _input(path: Path, rng, *, gain: float = 1.0, shape=(9, 40, 36)) -> np.ndarray:
    vol = rng.gamma(2.0, 60.0, size=shape)
    z, y, x = shape
    for _ in range(z * 3):
        cz, cy, cx = rng.integers(0, z), rng.integers(4, y - 4), rng.integers(4, x - 4)
        vol[cz, cy - 3 : cy + 4, cx - 3 : cx + 4] += rng.uniform(600, 1200)
        vol[cz, cy, cx] = 4000
    vol = np.clip(vol * gain, 0, 65535).astype(np.uint16)
    tifffile.imwrite(path, vol, compression="zstd", metadata={"axes": "ZYX"})
    return vol


def _denoised(rng, shape=(9, 40, 36)) -> np.ndarray:
    vol = rng.gamma(2.0, 0.012, size=shape).astype(np.float32)
    for _ in range(shape[0] * 3):
        cz, cy, cx = rng.integers(0, shape[0]), rng.integers(4, shape[1] - 4), rng.integers(4, shape[2] - 4)
        vol[cz, cy - 3 : cy + 4, cx - 3 : cx + 4] += np.float32(rng.uniform(0.2, 0.6))
        vol[cz, cy, cx] += np.float32(3.0)
    return vol


SETTINGS = {"black_k": 3.0, "black_point_frac": 0.10, "bright_k": 3.0, "headroom": 0.20, "out_max_pct": 99.99}


@pytest.mark.unit
@pytest.mark.parametrize("area_max", [0, 20])
def test_profile_stats_use_the_selfcal_formulas_and_a_foreground_anchor(area_max):
    """Test black point / out_max against the selfcal recast and the anchor against np.percentile."""
    rng = np.random.default_rng(1)
    for _ in range(6):
        out = _denoised(rng)
        stats = runner._profile_volume_stats(out, area_max=area_max, anchor_pct=99.0, histogram=True, **SETTINGS)
        mode = runner._fine_mode_below_p90(out)
        sigma = runner._bg_noise_sigma(out, mode)
        _, masked = runner._interphase_masked_percentile(out, 99.99, 3.0, area_max)
        omax = masked * 1.2
        assert stats["out_max"] == omax
        assert stats["black_point"] == min(mode + 3.0 * sigma, 0.10 * omax)
        fg = out[out > stats["black_point"]]
        assert stats["n_foreground"] == fg.size == sum(stats["fg_hist_counts"])
        if area_max == 0:
            assert stats["anchor"] == float(np.percentile(fg, 99.0))
        else:
            assert stats["anchor"] <= float(np.percentile(fg, 99.0))  # compact bright debris masked out


@pytest.mark.unit
def test_drift_step_bounds_and_smooths():
    """Test the raw drift, its bounds and the EMA from the previous timepoint."""
    ref = {"black_point": 0.1, "anchor": 0.5}
    assert runner._drift_raw(ref, {"black_point": 0.1, "anchor": 0.5}, 0.8) == (1.0, 0.0)
    scale, offset = runner._drift_raw(ref, {"black_point": 0.14, "anchor": 0.34}, 0.8)
    assert scale == pytest.approx(0.5) and offset == pytest.approx(0.05)
    step = runner._drift_step(None, (0.5, 0.05), 0.1, 0.5)
    assert (step["bounded_scale"], step["bounded_offset"]) == (0.9, 0.05)
    assert step["scale"] == pytest.approx(0.95) and step["offset"] == pytest.approx(0.025)
    nxt = runner._drift_step((step["scale"], step["offset"]), (2.0, -1.0), 0.1, 0.5)
    assert nxt["bounded_scale"] == 1.1 and nxt["bounded_offset"] == -0.1
    assert nxt["scale"] == pytest.approx(1.025) and nxt["offset"] == pytest.approx(-0.0375)


@pytest.mark.unit
def test_run_profile_reports_each_volumes_statistics_without_writing(tmp_path):
    """Test run_profile against the statistics of the same denoise done by hand."""
    rng = np.random.default_rng(2)
    src = tmp_path / "s_C0_T0001.tif"
    vol = _input(src, rng)
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False)
    try:
        (result,) = runner.run_profile(
            denoiser,
            [{"input": str(src), "channel": 0, "t": 1, "scene": "s", "raw_max": 900.0}],
            eval_mode="3d",
            anchor_pct=99.0,
        )
        rescaled, _ = denoiser._rescale_input_constant(vol.astype(np.float32), 900.0)
        out = denoiser._denoise_volume(rescaled, "3d", pre_normalized=True)
    finally:
        denoiser.shutdown()
    expected = runner._profile_volume_stats(
        out,
        black_k=denoiser.selfcal_black_k,
        black_point_frac=denoiser.selfcal_black_point_frac,
        bright_k=denoiser.selfcal_bright_k,
        area_max=denoiser.selfcal_area_max,
        headroom=denoiser.selfcal_headroom,
        out_max_pct=99.99,
        anchor_pct=99.0,
        histogram=True,
    )
    assert {k: result[k] for k in expected} == expected
    assert result["scene"] == "s" and sorted(p.name for p in tmp_path.iterdir()) == [src.name]


def _run_scene(
    tmp_path: Path, name: str, mode: str, baseline: str, gains, *, workers: int = 3, only=None, raw_max: int = 900
):
    rng = np.random.default_rng(3)
    srcs = []
    for t, gain in enumerate(gains, start=1):
        srcs.append(tmp_path / "in" / f"pos_C0_T{t:04d}.tif")
        srcs[-1].parent.mkdir(exist_ok=True)
        _input(srcs[-1], np.random.default_rng(100), gain=gain)
    del rng
    out_dir = tmp_path / name / "scene"
    out_dir.mkdir(parents=True, exist_ok=True)
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=workers, use_gpu=False, compression="zstd")
    denoiser.dynamic_baseline = baseline
    denoiser.dynamic_max_adjust = 0.10
    denoiser.dynamic_smoothing = 0.5
    params = {
        "raw_max": raw_max,
        "out_min": 0.05,
        "out_max": 0.7,
        "raw_max_mult": 3.13,
        "out_min_pct": 5.0,
        "out_max_pct": 99.99,
    }
    tasks = [
        runner.DenoiseTask(
            t_idx=t,
            channel=0,
            vol=None,
            output_path=out_dir / src.name,
            rescale_params=dict(params),
            input_path=src,
            scene_key=str(out_dir),
        )
        for t, src in enumerate(srcs, start=1)
        if only is None or t in only
    ]
    try:
        assert denoiser.process_tasks_parallel(tasks, mode, "3d") == len(tasks)
        assert denoiser.saver.wait_all() == 0
    finally:
        denoiser.shutdown()
    return out_dir


@pytest.mark.unit
def test_dynamic_baseline_tracks_bleaching_in_timepoint_order(tmp_path):
    """Test the selfcal baseline: reference timepoint unchanged, later ones bounded and smoothed in order."""
    gains = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]  # photobleaching
    dyn = _run_scene(tmp_path, "dyn", "dynamic", "selfcal", gains)
    rows = json.loads((dyn / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    assert [r["t"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert rows[0]["scale"] == 1.0 and rows[0]["offset"] == 0.0
    prev = (1.0, 0.0)
    for r in rows[1:]:
        assert abs(r["bounded_scale"] - 1.0) <= 0.1 + 1e-12 and abs(r["bounded_offset"]) <= 0.1 + 1e-12
        assert r["scale"] == pytest.approx(prev[0] + 0.5 * (r["bounded_scale"] - prev[0]))
        prev = (r["scale"], r["offset"])
    assert rows[-1]["scale"] < 1.0  # the dimming signal span is compensated

    # The reference timepoint is exactly the selfcal recast of the same scene.
    sc = _run_scene(tmp_path, "selfcal", "selfcal", "none", gains[:1], workers=1)
    assert (dyn / "pos_C0_T0001.tif").read_bytes() == (sc / "pos_C0_T0001.tif").read_bytes()
    sidecar = json.loads((dyn / runner.SELFCAL_SIDECAR).read_text())["0"]
    assert set(sidecar["drift_reference"]) == {"black_point", "out_max", "anchor"}
    loaded = runner._load_selfcal_recast(dyn / runner.SELFCAL_SIDECAR, 0, sidecar["settings"])
    assert loaded["drift_reference"] == sidecar["drift_reference"]


@pytest.mark.unit
def test_dynamic_constant_baseline_starts_from_the_csv_recast(tmp_path):
    """Test the constant baseline: the reference timepoint is the CSV recast itself."""
    dyn = _run_scene(tmp_path, "dyn", "dynamic", "constant", [1.0, 0.8])
    rows = json.loads((dyn / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    assert (rows[0]["out_min"], rows[0]["out_max"]) == (0.05, 0.7)
    const = _run_scene(tmp_path, "const", "constant", "none", [1.0], workers=1)
    assert (dyn / "pos_C0_T0001.tif").read_bytes() == (const / "pos_C0_T0001.tif").read_bytes()


@pytest.mark.unit
def test_a_resumed_dynamic_scene_continues_the_drift_from_its_recorded_adjustments(tmp_path):
    """Test a run resumed at T4 gives T4-T6 the drift and the bytes a run of all six gives."""
    gains = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    full = _run_scene(tmp_path, "full", "dynamic", "selfcal", gains)
    _run_scene(tmp_path, "resumed", "dynamic", "selfcal", gains, only={1, 2, 3})
    resumed = _run_scene(tmp_path, "resumed", "dynamic", "selfcal", gains, only={4, 5, 6})
    rows_full = json.loads((full / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    rows_resumed = json.loads((resumed / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    assert rows_resumed == rows_full and rows_full[3]["scale"] != pytest.approx(1.0)
    for t in range(1, 7):
        name = f"pos_C0_T{t:04d}.tif"
        assert (resumed / name).read_bytes() == (full / name).read_bytes(), name


@pytest.mark.unit
def test_new_constants_re_measure_the_constant_baselines_reference(tmp_path):
    """Test a constant-baseline scene re-run with new constants measures its reference again."""
    first = _run_scene(tmp_path, "dyn", "dynamic", "constant", [1.0, 0.8], raw_max=900)
    before = json.loads((first / runner.SELFCAL_SIDECAR).read_text())["0"]["drift_reference"]
    again = _run_scene(tmp_path, "dyn", "dynamic", "constant", [1.0, 0.8], raw_max=1400)
    after = json.loads((again / runner.SELFCAL_SIDECAR).read_text())["0"]["drift_reference"]
    rows = json.loads((again / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    assert after != before
    assert (rows[0]["scale"], rows[0]["offset"]) == (1.0, 0.0)  # the reference timepoint against itself


@pytest.mark.unit
@pytest.mark.parametrize("text", ["[]", "null", '{"0": [{"t": 1}]}', '{"0": [{"scale": 1.0}]}', "{not json"])
def test_a_damaged_adjustment_record_restarts_the_drift_instead_of_failing(tmp_path, text, capsys):
    """Test _recorded_drift returns None (and says so) for any malformed DYNAMIC_ADJUSTMENTS."""
    (tmp_path / runner.DYNAMIC_ADJUSTMENTS).write_text(text, encoding="utf-8")
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False)
    try:
        assert denoiser._recorded_drift(tmp_path, 0, 5) is None
    finally:
        denoiser.shutdown()
    assert "Ignoring unreadable" in capsys.readouterr().out


def _refuse_replace_of_adjustments(monkeypatch, refusals: int) -> list[int]:
    """Make ``os.replace`` onto DYNAMIC_ADJUSTMENTS raise ``PermissionError`` for its first ``refusals`` calls.

    Returns a one-element list holding the number of refused calls so far."""
    real_replace = os.replace
    refused = [0]

    def replace(src, dst, *args, **kwargs):
        if Path(dst).name == runner.DYNAMIC_ADJUSTMENTS and refused[0] < refusals:
            refused[0] += 1
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(runner, "DRIFT_RECORD_REPLACE_BACKOFF_S", 0.001)
    return refused


@pytest.mark.unit
def test_a_refused_replace_does_not_lose_a_timepoints_adjustment_record(tmp_path, monkeypatch, capsys):
    """Test every timepoint reaches DYNAMIC_ADJUSTMENTS, in an unbroken EMA chain, when os.replace is refused.

    The first record's replace is refused past the retry budget (it stays pending and must ride along
    with a later write); the next record's is refused twice and then goes through on a retry."""
    refused = _refuse_replace_of_adjustments(monkeypatch, runner.DRIFT_RECORD_REPLACE_ATTEMPTS + 2)
    gains = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    dyn = _run_scene(tmp_path, "dyn", "dynamic", "selfcal", gains)
    rows = json.loads((dyn / runner.DYNAMIC_ADJUSTMENTS).read_text())["0"]
    assert [r["t"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert refused[0] == runner.DRIFT_RECORD_REPLACE_ATTEMPTS + 2
    prev = (1.0, 0.0)
    for r in rows[1:]:
        assert r["scale"] == pytest.approx(prev[0] + 0.5 * (r["bounded_scale"] - prev[0]))
        assert r["offset"] == pytest.approx(prev[1] + 0.5 * (r["bounded_offset"] - prev[1]))
        prev = (r["scale"], r["offset"])
    out = capsys.readouterr().out
    assert out.count("Could not record the dynamic adjustment") == 1
    # The EMA posts in timepoint order, but the writers race to the record lock, so any one may be first.
    assert re.search(r"\(ch0 T[1-6] stay pending until the scene's next write\)", out), out
    assert not list(dyn.glob(f".{runner.DYNAMIC_ADJUSTMENTS}.*.tmp"))


@pytest.mark.unit
def test_recorded_drift_sees_a_pending_row_and_the_next_write_lands_it(tmp_path, monkeypatch):
    """Test a record whose replace is refused is read back by _recorded_drift and written by the next record."""
    monkeypatch.setattr(runner, "DRIFT_RECORD_REPLACE_BACKOFF_S", 0.001)
    real_replace = os.replace

    def refuse(src, dst, *args, **kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(os, "replace", refuse)
    # A malformed row already on disk must not hide the pending row from the reader.
    (tmp_path / runner.DYNAMIC_ADJUSTMENTS).write_text('{"0": [{"t": "x", "scale": 0.5}]}', encoding="utf-8")
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False)
    try:
        denoiser._record_dynamic_adjustment(tmp_path, 0, {"t": 2, "scale": 0.95, "offset": 0.01})
        assert json.loads((tmp_path / runner.DYNAMIC_ADJUSTMENTS).read_text()) == {"0": [{"t": "x", "scale": 0.5}]}
        assert denoiser._recorded_drift(tmp_path, 0, 3) == (0.95, 0.01)
        assert denoiser._drift_scene_lock(tmp_path) is not denoiser._drift_scene_lock(tmp_path / "other")
        monkeypatch.setattr(os, "replace", real_replace)
        denoiser._record_dynamic_adjustment(tmp_path, 1, {"t": 2, "scale": 0.9, "offset": 0.0})
    finally:
        denoiser.shutdown()
    data = json.loads((tmp_path / runner.DYNAMIC_ADJUSTMENTS).read_text())
    assert data == {"0": [{"t": 2, "scale": 0.95, "offset": 0.01}], "1": [{"t": 2, "scale": 0.9, "offset": 0.0}]}
    assert denoiser._drift_pending == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    "text", ["[]", "null", '{"0": [{"scale": 1.0}, 7, {"t": "1"}]}', '{"0": {"t": 1}}', "{not json"]
)
def test_a_damaged_adjustment_record_is_rebuilt_by_the_next_write_instead_of_failing(tmp_path, text):
    """Test _record_dynamic_adjustment replaces a malformed DYNAMIC_ADJUSTMENTS with the rows it holds."""
    (tmp_path / runner.DYNAMIC_ADJUSTMENTS).write_text(text, encoding="utf-8")
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False)
    try:
        denoiser._record_dynamic_adjustment(tmp_path, 0, {"t": 2, "scale": 0.9, "offset": 0.0})
    finally:
        denoiser.shutdown()
    data = json.loads((tmp_path / runner.DYNAMIC_ADJUSTMENTS).read_text())
    assert data == {"0": [{"t": 2, "scale": 0.9, "offset": 0.0}]}
