"""Carry a finished lineage from one run onto another run's detections, by mask overlap; write it as a BFS lineage override.

    python transplant_lineage.py <source run> <target run> [T_FIG]
        e.g. sweeps/seg/B2_bfs_mitotic_group sweeps/seg/B4_bfs_T1_600 600

Source: <source>/lineage_edits/final/ (object_id_to_track_id.csv with old_track = the source run's own track, and
lineage.csv). Target: the target run's tracked masks and object_id_to_track_id.csv.
  T >= 7   a target detection takes the final track of the source detection it overlaps, when each holds at least
           half of the other; an unmatched one takes the identity its own target track holds at the nearest matched
           frame; failing that it keeps its target identity (numbered OWN + id) with its target parent.
  T1-T6    target detections take the hand-tree (progenitor block) identity of the same mask label, as in the source.
Writes <target>/lineage_edits/final/: object_id_to_track_id.csv and lineage.csv in the source's layout, and
lineage_override.csv -- exactly the columns of BFS's own object_id_to_track_id.csv (scene_id, timepoint, object_id,
track_id, parent_id), every target detection once -- for track_lineage_override_csv.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
SRC, DST = ROOT / sys.argv[1], ROOT / sys.argv[2]
T_FIG = int(sys.argv[3]) if len(sys.argv) > 3 else 600
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
OWN = 900000


def match(t: int) -> list[tuple[int, int, int]]:
    """(t, source run track, target run track) for mutually >= half-overlapping objects."""
    a = tifffile.imread(SRC / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    b = tifffile.imread(DST / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    both = (a > 0) & (b > 0)
    pairs, k = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
    na = dict(zip(*np.unique(a[a > 0], return_counts=True)))
    nb = dict(zip(*np.unique(b[b > 0], return_counts=True)))
    return [(t, int(x), int(y)) for x, y, n in zip(pairs[0], pairs[1], k) if n >= 0.5 * na[x] and n >= 0.5 * nb[y]]


if __name__ == "__main__":
    src = pd.read_csv(SRC / "lineage_edits/final/object_id_to_track_id.csv")
    src_lin = pd.read_csv(SRC / "lineage_edits/final/lineage.csv").set_index("track_id")
    final_of = {(int(t), int(o)): int(k) for t, o, k in zip(src.timepoint, src.old_track, src.track_id) if o >= 0}
    early_of = {(int(t), int(o)): int(k) for t, o, k in zip(src.timepoint, src.object_id, src.track_id) if t < 7}
    absorbed_src = {(int(t), int(o)) for t, o, a in zip(src.timepoint, src.old_track, src.absorbed_into) if a == a}

    dst = pd.read_csv(DST / POS / "object_id_to_track_id.csv")
    dst = dst[dst.timepoint <= T_FIG].copy()
    dst_parent = {int(k): (int(v) if v == v else None) for k, v in dst.groupby("track_id")["parent_id"].first().items()}
    with ProcessPoolExecutor(16) as ex:
        pairs = [x for part in ex.map(match, range(7, T_FIG + 1), chunksize=4) for x in part]
    to_final = {(t, y): final_of[(t, x)] for t, x, y in pairs if (t, x) in final_of}
    absorbed = {(t, y) for t, x, y in pairs if (t, x) in absorbed_src}
    dst["final"] = [
        early_of.get((int(t), int(o))) if t < 7 else to_final.get((int(t), int(k)))
        for t, o, k in zip(dst.timepoint, dst.object_id, dst.track_id)
    ]
    dst = dst.sort_values(["track_id", "timepoint"]).reset_index(drop=True)
    dst["final"] = dst.groupby("track_id")["final"].transform(lambda s: s.bfill().ffill())
    own = dst["final"].isna()
    dst.loc[own, "final"] = OWN + dst.loc[own, "track_id"]
    dst["final"] = dst["final"].astype(int)
    dst["absorbed_into"] = [
        "source" if (int(t), int(k)) in absorbed else pd.NA for t, k in zip(dst.timepoint, dst.track_id)
    ]
    # parents: the source lineage for source ids; a target-own track follows its target parent's final identity
    parent: dict[int, int | None] = {}
    last_final = dst.sort_values("timepoint").groupby("track_id")["final"].last().to_dict()
    for f, g in dst.groupby("final"):
        if f < OWN:
            p = src_lin["parent_id"].get(f) if f in src_lin.index else None
            parent[f] = int(p) if p == p and p is not None else None
        else:
            p = dst_parent.get(int(g["track_id"].iloc[0]))
            parent[f] = int(last_final[p]) if p in last_final else None
    # a target-own track whose mother is still alive after it appears is not a daughter: a short one (a blob the
    # source never had) is folded into the mother as a fragment, a long one starts as a root
    span = dst.groupby("final").timepoint.agg(["min", "max"])
    for f in [f for f in parent if f >= OWN]:
        p = parent[f]
        if p is None or span.loc[p, "max"] < span.loc[f, "min"]:
            continue
        frames = dst.loc[dst.final == f, "timepoint"]
        if len(frames) <= 5 and frames.isin(dst.loc[dst.final == p, "timepoint"]).all():
            dst.loc[dst.final == f, ["final", "absorbed_into"]] = [p, "source"]
            del parent[f]
            print(f"target-own track {f} (T{frames.min()}-{frames.max()}) folded into its mother {p}, which lives on")
        else:
            parent[f] = None
            print(f"target-own track {f} (T{frames.min()}-{frames.max()}): mother {p} lives on, so it starts as a root")
    out = dst.rename(columns={"track_id": "target_track"}).rename(columns={"final": "track_id"})
    out["parent_id"] = out["track_id"].map(parent)
    OUT = DST / "lineage_edits/final"
    OUT.mkdir(parents=True, exist_ok=True)
    out.assign(old_track=out["target_track"])[
        ["scene_id", "timepoint", "object_id", "track_id", "parent_id", "old_track", "absorbed_into"]
    ].to_csv(OUT / "object_id_to_track_id.csv", index=False)
    override = out[["scene_id", "timepoint", "object_id", "track_id", "parent_id"]].sort_values(
        ["timepoint", "object_id"]
    )
    override["parent_id"] = override["parent_id"].astype("Int64")
    override.to_csv(OUT / "lineage_override.csv", index=False)

    # lineage.csv in the source's layout
    first = out.groupby("track_id").timepoint.min().to_dict()
    last = out.groupby("track_id").timepoint.max().to_dict()

    def chain(k):
        c = [k]
        while parent.get(c[-1]) is not None and parent[c[-1]] not in c:
            c.append(parent[c[-1]])
        return c

    rows = []
    for k in first:
        c = chain(k)
        f = (
            int(src_lin.loc[k, "founder"])
            if k in src_lin.index
            else next((int(src_lin.loc[x, "founder"]) for x in c if x in src_lin.index), 5)
        )
        rows.append(
            dict(
                track_id=k,
                first=first[k],
                last=last[k],
                parent_id=parent.get(k),
                founder=f,
                generation=len(c) - 1,
                root=c[-1],
                source="source" if k < OWN else "target",
            )
        )
    lin = pd.DataFrame(rows)
    lin.to_csv(OUT / "lineage.csv", index=False)
    prog = lin.loc[lin["first"] == 1, "track_id"].tolist()
    lines = [
        f"transplanted {SRC.name} -> {DST.name}: {len(lin)} tracks; target-own tracks {int((lin.source == 'target').sum())}; "
        f"detections matched {int((dst.final < OWN).sum())} of {len(dst)}"
    ]
    li = lin.set_index("track_id")
    for tf in (7, 100, 200, 300, 400, 500, T_FIG):
        ks = out[(out.timepoint == tf) & out.absorbed_into.isna()].track_id.unique()
        lines.append(
            f"T{tf}: {len(ks)} nuclei; {li.loc[ks, 'root'].isin(prog).mean():.1%} trace to the progenitor; "
            f"founders {li.loc[ks, 'founder'].value_counts().sort_index().to_dict()}"
        )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
