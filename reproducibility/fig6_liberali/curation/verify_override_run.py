"""Check that a BFS run with track_lineage_override_csv reproduces the curated lineage exactly.

    python verify_override_run.py <override run> <base run> <override csv>
        e.g. sweeps/seg/B6_bfs_T1_600_override sweeps/seg/B4_bfs_T1_600 sweeps/seg/B4_bfs_T1_600/lineage_edits/final/lineage_override.csv

1. object_id_to_track_id.csv of the override run == the override (every (timepoint, object_id): same track; every
   track: same parent).
2. tracking_data.json: one track per override track, one detection per override row (a track can hold two
   objects in one frame), parent_id as the override.
3. every tracked mask == the base run's tracked mask relabelled through (base track at t -> override track).
4. the GEFF graph (tracking_graph.geff): its division edges are exactly the override's parent links.
"""

import os
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
RUN, BASE, OV = ROOT / sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3]
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"

ov = pd.read_csv(OV)
ov_parent = {int(k): (int(v) if v == v else None) for k, v in ov.groupby("track_id")["parent_id"].first().items()}
base = pd.read_csv(BASE / POS / "object_id_to_track_id.csv")
lut = base.merge(ov, on=["timepoint", "object_id"], suffixes=("_base", ""))
remap = {(int(t), int(b)): int(k) for t, b, k in zip(lut.timepoint, lut.track_id_base, lut.track_id)}


def check_frame(t: int) -> tuple[int, int]:
    b = tifffile.imread(BASE / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    r = tifffile.imread(RUN / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    want = np.zeros_like(b)
    for old in np.unique(b)[1:]:
        want[b == old] = remap.get((t, int(old)), -1)
    return t, int((want != r).sum())


if __name__ == "__main__":
    res = []
    run = pd.read_csv(RUN / POS / "object_id_to_track_id.csv")
    m = run.merge(ov, on=["timepoint", "object_id"], how="outer", suffixes=("_run", "_ov"), indicator=True)
    same_track = int((m["_merge"] == "both").sum()) and int((m.track_id_run == m.track_id_ov).sum())
    unmatched = int((m["_merge"] != "both").sum())
    res.append(
        f"1. LUT: {len(run)} run rows, {len(ov)} override rows, {unmatched} unmatched keys, "
        f"{len(m) - same_track} rows with a different track"
    )
    failed = bool(unmatched) or len(m) != same_track
    run_parent = {int(k): (int(v) if v == v else None) for k, v in run.groupby("track_id")["parent_id"].first().items()}
    parents_differ = sum(run_parent.get(k) != v for k, v in ov_parent.items())
    res.append(f"   parents: {parents_differ} of {len(ov_parent)} tracks differ")
    failed |= bool(parents_differ)
    tr = {int(k): v for k, v in json.load(open(RUN / POS / "tracking_data.json"))["tracks"].items()}
    frames_ok = sum(
        sorted(int(d["timepoint"]) for d in tr.get(k, [])) == sorted(g.timepoint.astype(int).tolist())
        for k, g in ov.groupby("track_id")
    )
    jpar = {k: min(v, key=lambda d: d["timepoint"]).get("parent_id") for k, v in tr.items()}
    jpar_differ = sum(jpar.get(k) != v for k, v in ov_parent.items())
    res.append(
        f"2. tracking_data.json: {len(tr)} tracks (override {ov.track_id.nunique()}); frames match on {frames_ok}; "
        f"parent_id differs on {jpar_differ}"
    )
    failed |= len(tr) != ov.track_id.nunique() or frames_ok != ov.track_id.nunique() or bool(jpar_differ)
    frames = sorted(ov.timepoint.unique().astype(int))
    with ProcessPoolExecutor(16) as ex:
        diffs = list(ex.map(check_frame, frames, chunksize=4))
    bad = [(t, n) for t, n in diffs if n]
    res.append(
        f"3. masks: {len(frames) - len(bad)} of {len(frames)} frames identical to the relabelled base"
        + (f"; differing: {bad[:5]}" if bad else "")
    )
    failed |= bool(bad)
    try:
        import geff

        g, _meta = geff.read(str(RUN / POS / "tracking_graph.geff"), backend="networkx")
    except Exception as exc:  # report, do not hide
        g = None
        res.append(f"4. GEFF: could not read ({type(exc).__name__}: {exc})")
        failed = True
    if g is not None:
        tid = {n: int(d.get("track_id", -1)) for n, d in g.nodes(data=True)}
        div = {(tid[u], tid[v]) for u, v in g.edges() if tid[u] != tid[v]}
        want = {(p, k) for k, p in ov_parent.items() if p is not None}
        res.append(
            f"4. GEFF: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges; division edges {len(div)} "
            f"(override parent links {len(want)}); missing {len(want - div)}, extra {len(div - want)}"
        )
        failed |= div != want
    print("\n".join(res))
    print("OVERRIDE RUN: FAILED" if failed else "OVERRIDE RUN: IDENTICAL")
    sys.exit(1 if failed else 0)
