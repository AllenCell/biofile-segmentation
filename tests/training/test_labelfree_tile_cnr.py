"""Tests for the per-tile local-CNR gate."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from bfs2.training.labelfree_tile_cnr import (
    TILE_CNR_CSV_COLUMNS,
    filter_tiles,
    plane_signal_stats,
    tile_cnr_flags,
    tile_local_cnr,
    tile_local_cnr_batch,
    TileCnrRow,
    write_tile_cnr_csv,
)


def _planes(n_planes, bg_mean, bg_sd, sig_mean, n_bg=1000, n_sig=100):
    """Per-plane aggregates for a synthetic stack with constant per-plane statistics."""
    bg_n = np.full(n_planes, float(n_bg))
    bg_s = bg_n * bg_mean
    # E[x^2] = var + mean^2
    bg_sq = bg_n * (bg_sd**2 + bg_mean**2)
    sig_n = np.full(n_planes, float(n_sig))
    sig_s = sig_n * sig_mean
    return bg_n, bg_s, bg_sq, sig_n, sig_s


@pytest.mark.unit
def test_tile_local_cnr_matches_the_closed_form():
    """Test that local CNR is (signal_mean - bg_mean)/bg_sd over the tile's z-range."""
    bg_n, bg_s, bg_sq, sig_n, sig_s = _planes(32, bg_mean=100.0, bg_sd=10.0, sig_mean=250.0)
    cnr, n_sig, n_bg = tile_local_cnr(bg_n, bg_s, bg_sq, sig_n, sig_s, 0, 16)
    assert cnr == pytest.approx((250.0 - 100.0) / 10.0)  # 15.0
    assert n_sig == pytest.approx(16 * 100)
    assert n_bg == pytest.approx(16 * 1000)


@pytest.mark.unit
def test_tile_local_cnr_is_depth_local_not_global():
    """Test that two tiles of one stack get DIFFERENT CNR when depth changes the background.

    This is the whole point of the per-tile gate: the stack gate normalises every plane
    against one whole-volume SD, so an attenuated top and a clean bottom are scored on the
    same yardstick. Here the bottom 16 planes have a wide background (sd 20) and the top 16
    a narrow one (sd 4), and each tile must be judged on its own planes.
    """
    lo = _planes(16, bg_mean=100.0, bg_sd=20.0, sig_mean=300.0)
    hi = _planes(16, bg_mean=50.0, bg_sd=4.0, sig_mean=70.0)
    bg_n = np.concatenate([lo[0], hi[0]])
    bg_s = np.concatenate([lo[1], hi[1]])
    bg_sq = np.concatenate([lo[2], hi[2]])
    sig_n = np.concatenate([lo[3], hi[3]])
    sig_s = np.concatenate([lo[4], hi[4]])

    bottom, _, _ = tile_local_cnr(bg_n, bg_s, bg_sq, sig_n, sig_s, 0, 16)
    top, _, _ = tile_local_cnr(bg_n, bg_s, bg_sq, sig_n, sig_s, 16, 32)
    assert bottom == pytest.approx((300.0 - 100.0) / 20.0)  # 10.0 -- usable
    assert top == pytest.approx((70.0 - 50.0) / 4.0)  # 5.0  -- attenuated
    assert bottom > top


@pytest.mark.unit
def test_tile_local_cnr_undefined_without_signal_or_spread():
    """Test that an unmeasurable tile returns nan rather than 0.0."""
    bg_n, bg_s, bg_sq, sig_n, sig_s = _planes(8, bg_mean=100.0, bg_sd=10.0, sig_mean=200.0)
    no_signal = tile_local_cnr(bg_n, bg_s, bg_sq, np.zeros(8), np.zeros(8), 0, 8)[0]
    assert np.isnan(no_signal)
    flat_bg = _planes(8, bg_mean=100.0, bg_sd=0.0, sig_mean=200.0)
    assert np.isnan(tile_local_cnr(*flat_bg, 0, 8)[0])
    # empty / inverted z-range
    assert np.isnan(tile_local_cnr(bg_n, bg_s, bg_sq, sig_n, sig_s, 5, 5)[0])


@pytest.mark.unit
def test_tile_local_cnr_batch_agrees_with_the_scalar_reference():
    """Test that the vectorised many-tile path matches the scalar one tile at a time.

    The batch path cumsums the per-plane aggregates and takes two-index differences, so a
    fencepost error there would silently shift every tile's z-range. The scalar function is
    the readable reference; these two must stay in step.
    """
    rng = np.random.default_rng(7)
    nz = 40
    bg_n = rng.uniform(500, 1500, nz)
    bg_s = bg_n * rng.uniform(50, 150, nz)
    bg_sq = bg_n * (rng.uniform(5, 25, nz) ** 2 + (bg_s / bg_n) ** 2)
    sig_n = rng.uniform(50, 200, nz)
    sig_s = sig_n * rng.uniform(200, 400, nz)

    z0s = [0, 8, 16, 24, 32, 36]
    z1s = [z + 8 for z in z0s]
    cnr_a, n_sig_a, n_bg_a = tile_local_cnr_batch(bg_n, bg_s, bg_sq, sig_n, sig_s, z0s, z1s, xp=np)
    for i, (z0, z1) in enumerate(zip(z0s, z1s, strict=False)):
        cnr, n_sig, n_bg = tile_local_cnr(bg_n, bg_s, bg_sq, sig_n, sig_s, z0, z1)
        assert float(cnr_a[i]) == pytest.approx(cnr, rel=1e-9)
        assert float(n_sig_a[i]) == pytest.approx(n_sig, rel=1e-9)
        assert float(n_bg_a[i]) == pytest.approx(n_bg, rel=1e-9)


@pytest.mark.unit
def test_tile_local_cnr_batch_marks_unmeasurable_tiles_nan():
    """Test that the batch path returns nan (not 0.0) for tiles it cannot measure."""
    nz = 16
    bg_n = np.full(nz, 1000.0)
    bg_s = bg_n * 100.0
    bg_sq = bg_n * (10.0**2 + 100.0**2)
    sig_n = np.concatenate([np.full(8, 100.0), np.zeros(8)])  # no objects in the top half
    sig_s = sig_n * 250.0
    cnr, _, _ = tile_local_cnr_batch(bg_n, bg_s, bg_sq, sig_n, sig_s, [0, 8], [8, 16], xp=np)
    assert float(cnr[0]) == pytest.approx(15.0)
    assert np.isnan(float(cnr[1]))


@pytest.mark.unit
def test_plane_signal_stats_counts_only_masked_voxels():
    """Test that per-plane signal stats sum inside the mask only."""
    img = np.zeros((3, 4, 4), dtype=np.float32)
    mask = np.zeros((3, 4, 4), dtype=np.uint16)
    img[1] = 7.0
    mask[1, :2, :2] = 1  # 4 voxels on plane 1
    counts, sums = plane_signal_stats(img, mask)
    assert list(counts) == [0.0, 4.0, 0.0]
    assert list(sums) == [0.0, 28.0, 0.0]


@pytest.mark.unit
def test_tile_cnr_flags_report_only_rejects_nothing():
    """Test that cnr_min <= 0 keeps every tile but still reports a CNR."""
    rng = np.random.default_rng(0)
    img = rng.normal(100.0, 10.0, size=(8, 16, 16)).astype(np.float32)
    mask = np.zeros((8, 16, 16), dtype=np.uint16)
    mask[:, :4, :4] = 1
    img[mask > 0] += 200.0
    coords = [(0, 0, 0), (4, 0, 0)]
    keep, rows = tile_cnr_flags(img, mask, coords, (4, 16, 16), cnr_min=0.0, stem="s")
    assert keep == [True, True]
    assert [r.kept for r in rows] == [True, True]
    assert all(r.evaluated for r in rows)
    assert all(r.local_cnr > 5 for r in rows)


@pytest.mark.unit
def test_tile_cnr_flags_rejects_below_threshold_and_keeps_unmeasurable():
    """Test that a low-CNR tile is dropped while an object-free tile is kept."""
    img = np.full((8, 8, 8), 100.0, dtype=np.float32)
    rng = np.random.default_rng(1)
    img += rng.normal(0.0, 5.0, size=img.shape)
    mask = np.zeros((8, 8, 8), dtype=np.uint16)
    mask[:4, :2, :2] = 1  # objects only in the bottom half
    img[:4][mask[:4] > 0] += 100.0  # bottom tile: strong signal
    coords = [(0, 0, 0), (4, 0, 0)]
    keep, rows = tile_cnr_flags(img, mask, coords, (4, 8, 8), cnr_min=5.0, stem="s")
    assert keep[0] is True  # measurable and above threshold
    # the top tile has no mask voxels -> unmeasurable -> kept, flagged evaluated=0
    assert keep[1] is True
    assert rows[1].evaluated is False
    # The row keeps the raw NaN; "nan" is a CSV-boundary rendering, not the stored value.
    assert math.isnan(rows[1].local_cnr)
    assert rows[1].as_csv_row()["local_cnr"] == "nan"


@pytest.mark.unit
def test_tile_cnr_flags_shape_mismatch_keeps_everything():
    """Test that a signal/mask shape mismatch degrades to no filtering."""
    keep, rows = tile_cnr_flags(
        np.zeros((4, 4, 4), dtype=np.float32),
        np.zeros((4, 4, 5), dtype=np.uint16),
        [(0, 0, 0), (1, 0, 0)],
        (2, 4, 4),
        cnr_min=3.0,
    )
    assert keep == [True, True]
    assert rows == []


@pytest.mark.unit
def test_filter_tiles_keeps_oversample_flags_aligned():
    """Test that coords and oversample flags are filtered in lockstep."""
    coords = [(0, 0, 0), (4, 0, 0), (8, 0, 0), (12, 0, 0)]
    flags = [True, False, True, False]
    kept_coords, kept_flags = filter_tiles(coords, flags, [True, False, False, True])
    assert kept_coords == [(0, 0, 0), (12, 0, 0)]
    assert kept_flags == [True, False]  # the flags of exactly those two tiles


@pytest.mark.unit
def test_filter_tiles_noop_on_length_mismatch():
    """Test that a misaligned keep list filters nothing rather than mis-pairing."""
    coords = [(0, 0, 0), (4, 0, 0)]
    flags = [True, False]
    assert filter_tiles(coords, flags, [True]) == (coords, flags)
    assert filter_tiles(coords, flags, []) == (coords, flags)


@pytest.mark.unit
def test_filter_tiles_handles_missing_oversample_flags():
    """Test that coords still filter when there are no oversample flags."""
    coords = [(0, 0, 0), (4, 0, 0)]
    kept_coords, kept_flags = filter_tiles(coords, None, [False, True])
    assert kept_coords == [(4, 0, 0)]
    assert kept_flags is None


@pytest.mark.unit
def test_write_tile_cnr_csv_roundtrips(tmp_path):
    """Test that the per-tile report is written with the declared columns."""
    import csv

    rows = [
        TileCnrRow(
            stem="s",
            tile_index=0,
            z0=0,
            z1=4,
            local_cnr=7.1234,
            signal_voxels=10,
            background_voxels=20,
            evaluated=True,
            kept=True,
        )
    ]
    p = write_tile_cnr_csv(rows, tmp_path / "sub" / "tile_cnr_gate.csv")
    assert p.exists()
    back = list(csv.DictReader(p.open()))
    assert list(back[0].keys()) == list(TILE_CNR_CSV_COLUMNS)
    assert back[0]["local_cnr"] == "7.1234"


@pytest.mark.unit
def test_tile_cnr_gate_refused_with_random_patch_sampling(tmp_path):
    """Test that tile_cnr_gate + patch_sampling='random' is refused at request validation.

    The keep flags are indexed by tile_starts position; the random sampler draws fresh crops
    each epoch, so there is no stable index to gate. iter_tiles binds to one sampler or the
    other, so allowing this through would mean either a call-site TypeError or silently
    training on tiles the gate rejected.
    """
    from bfs2.types.requests import LabelFreeTrainingRequest

    ckpt = tmp_path / "base.ckpt"
    ckpt.write_bytes(b"x")
    common = {
        "project_dirs": [tmp_path],
        "compartment": "nuclei",
        "base_ckpt": ckpt,
        "output_dir": tmp_path / "out",
        "tile_cnr_gate": True,
    }
    with pytest.raises(ValueError, match="requires patch_sampling='tile'"):
        LabelFreeTrainingRequest(patch_sampling="random", **common)
    # the tile sampler is fine
    req = LabelFreeTrainingRequest(patch_sampling="tile", **common)
    assert req.tile_cnr_gate is True


@pytest.mark.unit
def test_filter_tiles_keeps_the_report_invariant_len_flags_equals_n_tiles():
    """Test that filtering coords and flags together preserves len(flags) == n_tiles.

    The trainer's report path counts n_tiles from the filtered coords and then, in a separate
    block, gates the oversample-boost calculation on `len(flags) == s.n_tiles`. If only one of
    the two were filtered the gate would fail silently and crops_per_epoch would fall back to
    the unboosted count -- a wrong number in training_report.json, which is what runs are
    budget-matched on.
    """
    coords = [(z, 0, 0) for z in range(0, 40, 4)]  # 10 tiles
    flags = [i % 3 == 0 for i in range(10)]
    keep = [i not in (2, 5, 7) for i in range(10)]

    kept_coords, kept_flags = filter_tiles(coords, flags, keep)
    assert len(kept_coords) == 7
    assert len(kept_flags) == len(kept_coords)  # the invariant the report depends on
    # and the surviving flags belong to the surviving tiles, not just the first N
    assert kept_flags == [flags[i] for i in range(10) if keep[i]]


@pytest.mark.unit
def test_tile_cnr_gate_result_counts_measurable_and_rejected():
    """Test the gate result's derived counts, which the trainer logs.

    These were computed at the call site with string keys (``r["evaluated"]``), so the log line
    and the CSV could drift apart. An unmeasurable tile counts as NOT measurable but IS kept --
    the gate never drops a tile it could not judge.
    """
    from bfs2.training.labelfree_tile_cnr import TileCnrGateResult

    def row(idx, cnr, evaluated, kept):
        return TileCnrRow(
            stem="s",
            tile_index=idx,
            z0=0,
            z1=4,
            local_cnr=cnr,
            signal_voxels=1,
            background_voxels=1,
            evaluated=evaluated,
            kept=kept,
        )

    result = TileCnrGateResult(
        flags_by_input_path={Path("a.tif"): [True, False, True]},
        rows=[
            row(0, 9.0, True, True),
            row(1, 1.0, True, False),
            row(2, float("nan"), False, True),
        ],
    )
    assert result.n_tiles == 3
    assert result.n_measurable == 2
    assert result.n_rejected == 1
    assert result.flags_by_input_path[Path("a.tif")] == [True, False, True]
