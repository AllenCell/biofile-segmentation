"""Unit tests for the tracking comparison viewer's pure parts (scripts/compare_tracking_napari.py); napari not needed."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_tracking_napari.py"
_spec = importlib.util.spec_from_file_location("compare_tracking_napari", _SCRIPT)
ct = importlib.util.module_from_spec(_spec)
sys.modules["compare_tracking_napari"] = ct
assert _spec and _spec.loader
_spec.loader.exec_module(ct)

SCALE = np.array([1.0, 1.0, 1.0])


def run(rows, parents=None, name="r"):
    return ct.Run(name, "bfs", {}, pd.DataFrame(rows, columns=ct.COLS), parents or {})


@pytest.mark.unit
def test_frame_of_reads_the_T_number_and_ignores_other_digits():
    assert ct.frame_of(Path("fused.ome_S0_C0_T0095_tracked.tif")) == 95
    assert ct.frame_of(Path("fused.ome_S0_C0_T0262_cp_masks.tif")) == 262
    assert ct.frame_of(Path("mask012.tif")) is None


@pytest.mark.unit
def test_lineage_readers_accept_ctc_txt_and_csv(tmp_path):
    (tmp_path / "res_track.txt").write_text("1 0 5 0\n2 6 9 1\n3 6 9 1\n")
    assert ct.read_lineage(tmp_path / "res_track.txt") == {1: 0, 2: 1, 3: 1}
    (tmp_path / "lin.csv").write_text("track,first,last,parent\n1,0,5,0\n2,6,9,1\n")
    assert ct.read_lineage(tmp_path / "lin.csv") == {1: 0, 2: 1}
    (tmp_path / "frame_map.txt").write_text("t000 T0095\nt001 T0096\n")
    assert ct.read_frame_map(tmp_path / "frame_map.txt") == {0: 95, 1: 96}


@pytest.mark.unit
def test_read_run_detects_bfs_ctc_and_plain_mask_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "CACHE", tmp_path / "cache")
    m = np.zeros((2, 4, 4), np.uint16)
    m[0, 1, 1] = 7
    bfs = tmp_path / "bfs"
    bfs.mkdir()
    tifffile.imwrite(bfs / "x_T0005_tracked.tif", m)
    track = [{"timepoint": 5, "centroid": [0.0, 1.0, 1.0], "parent_id": None}]
    (bfs / "tracking_data.json").write_text(json.dumps({"tracks": {"7": track}}))
    r = ct.read_run(f"BFS={bfs}")
    assert r.kind == "bfs" and list(r.masks) == [5] and r.table.track.tolist() == [7]

    ctc = tmp_path / "RES"
    ctc.mkdir()
    tifffile.imwrite(ctc / "mask000.tif", m)
    (ctc / "res_track.txt").write_text("7 0 0 0\n")
    (ctc / "frame_map.txt").write_text("t000 T0095\n")
    r = ct.read_run(f"HOCT={ctc}")
    assert (
        r.kind == "ctc"
        and list(r.masks) == [95]
        and r.table[["track", "t", "z", "y", "x"]].values.tolist() == [[7, 95, 0, 1, 1]]
    )

    plain = tmp_path / "gold"
    plain.mkdir()
    tifffile.imwrite(plain / "x_T0012_cp_masks.tif", m)
    assert ct.read_run(f"gold={plain}").kind == "masks"
    with pytest.raises(SystemExit):
        ct.read_run(f"none={tmp_path / 'cache'}")


@pytest.mark.unit
def test_divisions_need_two_daughters_and_use_the_mothers_last_position():
    rows = [(1, 1, 0, 0, 0), (1, 2, 0, 0, 1), (2, 3, 0, 0, 2), (3, 3, 0, 0, 3), (4, 3, 0, 0, 9), (5, 4, 0, 0, 9)]
    d = ct.divisions(
        pd.DataFrame(rows, columns=ct.COLS), {2: 1, 3: 1, 5: 4}
    )  # 4 -> 5 is a continuation, not a division
    assert d[["mother", "birth", "t", "x"]].values.tolist() == [[1, 3, 2, 1]]


@pytest.mark.unit
def test_link_differences_finds_a_swap_and_ignores_agreement():
    # Two nuclei at x=0 and x=10 in frames 1-2. Run a keeps them apart; run b swaps their ids at frame 2.
    a = run([(1, 1, 0, 0, 0), (2, 1, 0, 0, 10), (1, 2, 0, 0, 0), (2, 2, 0, 0, 10)], name="a")
    b = run([(1, 1, 0, 0, 0), (2, 1, 0, 0, 10), (2, 2, 0, 0, 0), (1, 2, 0, 0, 10)], name="b")
    d = ct.link_differences(a, b, SCALE, 4.0, range(1, 2))
    assert sorted(d.a_track) == [1, 2] and set(d.t) == {1}
    assert ct.link_differences(a, a, SCALE, 4.0, range(1, 2)).empty


@pytest.mark.unit
def test_link_differences_skips_successors_one_run_misses():
    a = run([(1, 1, 0, 0, 0), (1, 2, 0, 0, 0)], name="a")
    b = run([(1, 1, 0, 0, 0)], name="b")  # b loses the nucleus at frame 2: a detection difference, not a link
    assert ct.link_differences(a, b, SCALE, 4.0, range(1, 2)).empty


@pytest.mark.unit
def test_division_differences_matches_by_position_and_birth():
    cols = ["mother", "birth", "t", "z", "y", "x"]
    da = pd.DataFrame([(1, 10, 9, 0, 0, 0), (2, 30, 29, 0, 0, 50)], columns=cols)
    db = pd.DataFrame([(9, 11, 10, 0, 0, 3)], columns=cols)  # within 6 um and 2 frames of the first only
    assert ct.division_differences(da, db, SCALE, 6.0, 2).mother.tolist() == [2]
    assert ct.division_differences(da, db.iloc[:0], SCALE, 6.0, 2).mother.tolist() == [1, 2]
