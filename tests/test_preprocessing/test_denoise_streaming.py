"""Streaming a denoise timepoint in z-slabs writes exactly what the in-RAM path writes.

Every whole-volume statistic the runner takes from a denoised volume is computed
both ways -- the real in-RAM function on the whole array, and the streamed version
fed slab by slab -- and must agree to the bit. The end-to-end tests run
``ThreadedDenoiser.process_task`` on odd-shaped volumes with a per-plane fake model
(CI has no Cellpose) and compare the written TIFF bytes, the selfcal sidecar and the
float statistics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import denoise_cp3_runner as runner

SHAPES = [(11, 37, 53), (6, 33, 17), (9, 64, 48)]


def _denoised_like(rng, shape, *, ties=False, specials=False):
    """A float32 volume shaped like a denoised output: a background lobe, nuclei, compact bright debris."""
    z, y, x = shape
    vol = rng.gamma(2.0, 0.012, size=shape).astype(np.float32) - np.float32(0.004)
    for _ in range(max(1, z * 2)):
        cz, cy, cx = rng.integers(0, z), rng.integers(4, y - 4), rng.integers(4, x - 4)
        vol[cz, cy - 3 : cy + 3, cx - 3 : cx + 3] += np.float32(rng.uniform(0.2, 0.6))  # "nucleus"
        vol[cz, cy, cx] += np.float32(3.0)  # compact very bright object
    if ties:
        vol = np.round(vol * 50) / np.float32(50)
    if specials:
        vol.ravel()[rng.integers(0, vol.size, 5)] = np.nan
        vol.ravel()[rng.integers(0, vol.size, 3)] = np.inf
    return vol.astype(np.float32)


def _splits(n, rng):
    cuts = np.sort(rng.choice(np.arange(1, n), size=int(rng.integers(0, min(4, n - 1) + 1)), replace=False))
    return [(a, b) for a, b in zip([0, *cuts], [*cuts, n], strict=True)]


def _run_passes(stats, vol, rng):
    """Feed ``stats`` the volume as random slabs per pass until it is done."""
    for z0, z1 in _splits(vol.shape[0], rng):
        stats.feed(vol[z0:z1])
    passes = 1
    while not stats.advance():
        for z0, z1 in _splits(vol.shape[0], rng):
            stats.feed(vol[z0:z1])
        passes += 1
        assert passes < 12, "statistics never finished"
    return passes


def _same(a, b) -> bool:
    return np.asarray(a).tobytes() == np.asarray(b).tobytes() or (np.isnan(a) and np.isnan(b))


@pytest.mark.unit
@pytest.mark.parametrize("ties", [False, True])
def test_streamed_dynamic_endpoints_match_the_in_ram_recast(ties):
    """Test that out_min/out_max equal the in-RAM dynamic recast (fine mode, P above mode, P of all)."""
    rng = np.random.default_rng(10)
    for trial in range(25):
        vol = _denoised_like(rng, SHAPES[trial % len(SHAPES)], ties=ties)
        lo_pct, hi_pct = float(rng.choice([0.0, 5.0, 65.0])), float(rng.choice([99.0, 99.99]))
        bg_mode = runner._fine_mode_below_p90(vol)
        above = vol[vol > bg_mode]
        ref_min = float(np.percentile(above, lo_pct)) if above.size else float(bg_mode)
        ref_max = float(np.percentile(vol, hi_pct))
        stats = runner._DynamicEndpoints(lo_pct, hi_pct)
        _run_passes(stats, vol, rng)
        assert stats.bg_mode == bg_mode, trial
        assert (stats.out_min, stats.out_max) == (ref_min, ref_max), trial


@pytest.mark.unit
@pytest.mark.parametrize("area_max", [0, 3, 757])
def test_streamed_selfcal_components_match_the_in_ram_functions(area_max):
    """Test that (mode, sigma, masked P) equal _fine_mode_below_p90/_bg_noise_sigma/_interphase_masked_percentile."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(11)
    for trial in range(12):
        vol = _denoised_like(rng, SHAPES[trial % len(SHAPES)], ties=bool(trial % 2))
        mode = runner._fine_mode_below_p90(vol)
        sigma = runner._bg_noise_sigma(vol, mode)
        unmasked, masked = runner._interphase_masked_percentile(vol, 99.99, 3.0, area_max)
        stats = runner._SelfcalComponents(99.99, 3.0, area_max, 0.2)
        _run_passes(stats, vol, rng)
        assert (stats.bg_mode, stats.sigma) == (mode, sigma), trial
        assert (stats.unmasked, stats.masked) == (unmasked, masked), trial
        assert stats.components == (mode, sigma, masked * 1.2)


@pytest.mark.unit
def test_streamed_statistics_handle_a_volume_with_no_positive_voxel():
    """Test the empty-background branches: mode 0, sigma 0, out_min falls back to the mode."""
    vol = -np.abs(np.random.default_rng(12).standard_normal((6, 20, 20))).astype(np.float32)
    stats = runner._SelfcalComponents(99.99, 3.0, 757, 0.2)
    _run_passes(stats, vol, np.random.default_rng(0))
    assert stats.components == (0.0, 0.0, 0.0)
    dyn = runner._DynamicEndpoints(0.0, 99.99)
    _run_passes(dyn, vol, np.random.default_rng(0))
    assert dyn.out_min == 0.0 and dyn.out_max == float(np.percentile(vol, 99.99))


@pytest.mark.unit
@pytest.mark.parametrize("specials", [False, True])
def test_streamed_tile_levels_match_tile_norm_levels(specials):
    """Test float tile levels (with NaN/inf excluded like the in-RAM idiom) and exact uint16 tile levels."""
    rng = np.random.default_rng(13)
    for trial, shape in enumerate(SHAPES + [(5, 15, 260), (7, 300, 9)]):
        vol = _denoised_like(rng, shape, specials=specials) if shape[1] > 8 and shape[2] > 8 else None
        if vol is None:
            vol = rng.standard_normal(shape).astype(np.float32)
        tiles = runner._TileLevels(shape[1], shape[2])
        for z0, z1 in _splits(shape[0], rng):
            tiles.add(vol[z0:z1])
        tiles.want()
        for z0, z1 in _splits(shape[0], rng):
            tiles.refine(vol[z0:z1])
        tiles.end_refine()
        assert tiles.levels() == runner._tile_norm_levels(vol), trial

        raw = rng.integers(0, 4096, size=shape).astype(np.uint16)
        itiles = runner._TileLevels(shape[1], shape[2], integer_dtype=np.uint16)
        for z0, z1 in _splits(shape[0], rng):
            itiles.add(raw[z0:z1])
        assert itiles.levels() == runner._tile_norm_levels(raw.astype(np.float32)), trial


@pytest.mark.unit
def test_streamed_subsample_equals_subsample_flat():
    """Test both branches: the whole volume when small, and flat[idx] for the same random draw."""
    rng = np.random.default_rng(14)
    vol = rng.standard_normal((7, 13, 11)).astype(np.float32)
    for max_values in (vol.size, vol.size + 5, 100):
        s = runner._StreamedSubsample(vol.size, max_values, np.random.default_rng(3))
        for z0, z1 in ((0, 2), (2, 3), (3, 7)):
            s.add(vol[z0:z1])
        ref = runner._subsample_flat(vol, max_values, np.random.default_rng(3))
        np.testing.assert_array_equal(s.sample(), ref)


@pytest.mark.unit
def test_cp3_plane_group_matches_run_net_batching():
    """Test the planes per forward batch for small and large planes (CP3 run_net: max(1, 8 // tiles))."""
    assert runner._cp3_plane_group(256, 256) == 2  # 2 x 2 tiles
    assert runner._cp3_plane_group(100, 100) == 8  # one tile per plane
    assert runner._cp3_plane_group(917, 958) == 1  # 30 tiles: a plane is its own batch
    cellpose = pytest.importorskip("cellpose.transforms")
    for height, width in [(256, 256), (100, 100), (917, 958), (33, 517), (225, 224)]:
        assert runner._cp3_pad_yx(height, width) == tuple(int(v) for v in cellpose.get_pad_yx(height, width))


@pytest.mark.unit
def test_float_spill_refuses_without_room(tmp_path, monkeypatch):
    """Test that a spill that cannot fit says how much it needs and where, instead of failing mid-write."""
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    with pytest.raises(OSError, match="needs .* GB of scratch space .* --spill_dir"):
        runner._FloatSpill(tmp_path / "out.tif", (4, 10, 10))


@pytest.mark.unit
def test_float_spill_round_trips_and_removes_itself(tmp_path):
    """Test that the spill reads back the appended slabs exactly and is deleted on close."""
    vol = np.random.default_rng(15).standard_normal((9, 7, 5)).astype(np.float32)
    spill = runner._FloatSpill(tmp_path / "out.tif", vol.shape)
    for z0, z1 in ((0, 4), (4, 5), (5, 9)):
        spill.append(vol[z0:z1])
    np.testing.assert_array_equal(np.concatenate(list(spill.slabs(2))), vol)
    path = spill.path
    spill.close()
    assert not path.exists()


# ---------------------------------------------------------------------------- end to end


class _PlaneModel:
    """Per-plane deterministic stand-in for a Cellpose DenoiseModel (slab-invariant like CP3 on CPU)."""

    def eval(self, x, **_kwargs):
        x = np.asarray(x, dtype=np.float32)
        out = np.sqrt(x) * np.float32(0.8) - np.float32(0.01)
        out += np.float32(0.002) * np.cos(np.arange(x.shape[-1], dtype=np.float32))
        return out


def _write_input(path: Path, shape, rng) -> np.ndarray:
    vol = rng.gamma(2.0, 60.0, size=shape).astype(np.uint16)
    z, y, x = shape
    for _ in range(z * 3):
        cz, cy, cx = rng.integers(0, z), rng.integers(3, y - 3), rng.integers(3, x - 3)
        vol[cz, cy - 2 : cy + 3, cx - 2 : cx + 3] = rng.integers(800, 1500)
        vol[cz, cy, cx] = 4000
    tifffile.imwrite(path, vol, compression="zstd", metadata={"axes": "ZYX"})
    return vol


def _denoise(tmp_path, name, src, mode, *, stream, slab_planes=0, t_idx=1, sweep=()):
    out_dir = tmp_path / name / "scene"  # a k-sweep writes beside the step dir: tmp_path / f"{name}_k{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner._reset_test_rng()
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False, compression="zstd")
    denoiser.stream_mode = stream
    denoiser.stream_slab_planes = slab_planes
    denoiser.selfcal_black_k_sweep = list(sweep)
    try:
        task = runner.DenoiseTask(
            t_idx=t_idx,
            channel=0,
            vol=None,
            output_path=out_dir / f"pos_C0_T{t_idx:04d}.tif",
            rescale_params={
                "raw_max": 900,
                "out_min": 0.05,
                "out_max": 0.7,
                "raw_max_mult": 3.13,
                "out_min_pct": 5.0,
                "out_max_pct": 99.9,
            },
            input_path=src,
            scene_key=str(out_dir),
        )
        assert denoiser.process_task(task, mode, "3d") == 1
        assert denoiser.saver.wait_all() == 0
        stats = (denoiser.channel_input_stats[0], denoiser.channel_float_stats[0])
    finally:
        denoiser.shutdown()
    return out_dir, stats


_REAL_DEFAULT_RNG = np.random.default_rng


@pytest.fixture(autouse=True)
def _seeded_rngs(monkeypatch):
    """The stats subsample draws from unseeded generators: seed them 0, 1, ... in creation order,
    restarting for every denoise run, so both paths draw the same samples."""
    state = {"next": 0}

    def _rng(*args):
        if args:
            return _REAL_DEFAULT_RNG(*args)
        state["next"] += 1
        return _REAL_DEFAULT_RNG(state["next"] - 1)

    monkeypatch.setattr(np.random, "default_rng", _rng)
    monkeypatch.setattr(runner, "_reset_test_rng", lambda: state.update(next=0), raising=False)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["constant", "dynamic", "selfcal"])
@pytest.mark.parametrize("shape", [(11, 37, 53), (7, 64, 20)])
@pytest.mark.parametrize("slab_planes", [1, 2, 3, 5])
def test_streamed_task_writes_the_bytes_the_in_ram_task_writes(tmp_path, capsys, monkeypatch, mode, shape, slab_planes):
    """Test that a streamed timepoint writes the same TIFF bytes, sidecar and statistics as in RAM."""
    pytest.importorskip("scipy")
    # A small per-volume sample exercises the random flat[idx] gather, not just "keep everything".
    monkeypatch.setattr(runner, "_FLOAT_STATS_PER_VOLUME_VALUES", 300)
    src = tmp_path / "in_C0_T0001.tif"
    _write_input(src, shape, np.random.default_rng(20))
    sweep = (0.0, 2.5) if mode == "selfcal" else ()

    ref_dir, ref_stats = _denoise(tmp_path, "ram", src, mode, stream="never", sweep=sweep)
    got_dir, got_stats = _denoise(tmp_path, "stream", src, mode, stream="always", slab_planes=slab_planes, sweep=sweep)
    assert "streams in z-slabs" in capsys.readouterr().out

    for kk in sweep:
        k_name = f"_k{int(kk) if float(kk).is_integer() else kk}"
        ref_k = tmp_path / f"ram{k_name}" / "scene" / "pos_C0_T0001.tif"
        got_k = tmp_path / f"stream{k_name}" / "scene" / "pos_C0_T0001.tif"
        assert got_k.read_bytes() == ref_k.read_bytes(), k_name
    ref_files = sorted(p.relative_to(ref_dir) for p in ref_dir.rglob("*.tif"))
    got_files = sorted(p.relative_to(got_dir) for p in got_dir.rglob("*.tif"))
    assert got_files == ref_files and len(ref_files) == 1
    for rel in ref_files:
        assert (got_dir / rel).read_bytes() == (ref_dir / rel).read_bytes(), rel
    assert not list(got_dir.glob(".*spill*")), "spill left behind"
    if mode == "selfcal":
        ref_side = json.loads((ref_dir / runner.SELFCAL_SIDECAR).read_text(encoding="utf-8"))
        got_side = json.loads((got_dir / runner.SELFCAL_SIDECAR).read_text(encoding="utf-8"))
        assert got_side == ref_side
    for ref_entry, got_entry in zip(ref_stats, got_stats, strict=True):
        for key in ("mins", "maxs", "tile_lows", "tile_highs", "slice_p99", "seen", "bytes"):
            assert got_entry.get(key) == ref_entry.get(key), key
        assert len(got_entry["flats"]) == len(ref_entry["flats"])
        for g, r in zip(got_entry["flats"], ref_entry["flats"], strict=True):
            assert g.tobytes() == r.tobytes()


@pytest.mark.unit
def test_auto_streams_only_a_volume_over_the_task_budget(tmp_path, capsys):
    """Test that auto keeps a volume that fits in RAM and streams one that does not (same output)."""
    src = tmp_path / "in_C0_T0001.tif"
    _write_input(src, (8, 30, 30), np.random.default_rng(21))
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=2, use_gpu=False)
    try:
        n = 8 * 30 * 30
        # One task evaluating, one waiting for the slot: exactly that much fits, one byte less does not.
        fits = n * (runner._INRAM_BYTES_PER_VOXEL + runner._QUEUED_BYTES_PER_VOXEL)
        denoiser.host_ram_budget = fits
        assert denoiser._streamable(src) is None
        denoiser.host_ram_budget = fits - 1
        stack = denoiser._streamable(src)
        assert stack is not None
        stack.close()
        denoiser.stream_mode = "never"
        assert denoiser._streamable(src) is None
    finally:
        denoiser.shutdown()


@pytest.mark.unit
def test_by_path_module_load_is_safe_from_many_threads():
    """Test that worker threads racing to the first use all get a fully loaded module."""
    import sys
    import threading

    name = "_bfs2_exact_quantiles_race_test"
    sys.modules.pop(name, None)
    got: list = []
    barrier = threading.Barrier(8)

    def load():
        barrier.wait()
        got.append(runner._load_bfs2_file("utils/exact_quantiles.py", name))

    threads = [threading.Thread(target=load) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert len({id(m) for m in got}) == 1
        assert all(hasattr(m, "CountSelect") and hasattr(m, "FloatSelect") for m in got)
    finally:
        sys.modules.pop(name, None)
