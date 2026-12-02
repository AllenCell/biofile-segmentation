"""Undo fragment folds that are not fragments: a piece folded into a nucleus must touch it in that frame.

    python fix_fragment_folds.py <run>        e.g. sweeps/seg/B4_op

Reads <run>/lineage_edits/final/ (transplant_lineage.py, after apply_open_point_fixes.py) and the run's segmentation
masks, and rewrites object_id_to_track_id.csv, lineage.csv, lineage_override.csv and summary.txt there; the files it
replaces are kept in final_before_fragment_fix/ (once).

Why: apply_queue_answers.py let a piece the reviewer marked as a fragment follow its owner's lineage for the rest of the
movie. On W1-P11 1063 of 1411 folded rows did not touch the nucleus they were folded into (median 366 um3, 20 um away):
whole nuclei -- run track 241 sat inside 237 from T442 to T600, 28 um away -- hidden from every count and merged into
one label by the lineage override. A fold stands only where the piece shares a voxel face with one of its owner's whole
objects in that frame. Each other folded object returns to its run track's own identity (OWN + run track, as
transplant_lineage.py numbers a target-own track), with the run's parent link when that parent's final track ends
before it starts, else no parent.
"""

import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
RUN = ROOT / sys.argv[1]
FIN = RUN / "lineage_edits/final"
SEG = RUN / "segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0"
TRK = RUN / "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
OWN = 900000
HAND = 100000
FOUNDERS = (1, 2, 3, 4)


def touching_pairs(t: int) -> tuple[int, set[tuple[int, int]]]:
    m = tifffile.imread(SEG / f"fused.ome_S0_C0_T{t:04d}_cp_masks.tif").astype(np.int64)
    pairs: set[tuple[int, int]] = set()
    for ax in range(3):
        a = np.moveaxis(m, ax, 0)
        x, y = a[1:], a[:-1]
        s = (x != y) & (x > 0) & (y > 0)
        pairs.update(zip(np.minimum(x[s], y[s]).tolist(), np.maximum(x[s], y[s]).tolist()))
    return t, pairs


if __name__ == "__main__":
    o = pd.read_csv(FIN / "object_id_to_track_id.csv")
    lin = pd.read_csv(FIN / "lineage.csv").set_index("track_id")
    folded = o.absorbed_into.notna()
    # a frame where a nucleus has no whole object, only folded ones: the largest of them IS the nucleus there
    vol = pd.read_csv(TRK / "object_id_to_track_id.csv")
    vol_of = {(int(t), int(k)): 0.0 for t, k in zip(vol.timepoint, vol.object_id)}
    import json

    for k, ds in json.load(open(TRK / "tracking_data.json"))["tracks"].items():
        for d in ds:
            vol_of[(int(d["timepoint"]), int(d["object_id"]))] = float(d["volume_um3"])
    has_whole = set(zip(o.loc[~folded, "track_id"], o.loc[~folded, "timepoint"]))
    orphan_fold = o[folded & ~pd.Series([(k, t) in has_whole for k, t in zip(o.track_id, o.timepoint)], index=o.index)]
    promote = (
        orphan_fold.assign(v=[vol_of.get((int(t), int(b)), 0.0) for t, b in zip(orphan_fold.timepoint, orphan_fold.object_id)])
        .sort_values("v")
        .groupby(["track_id", "timepoint"])
        .tail(1)
        .index
    )
    o.loc[promote, "absorbed_into"] = pd.NA
    print(f"{len(promote)} frames held their nucleus only as a folded object: the largest becomes the whole one")
    folded = o.absorbed_into.notna()
    whole = o[~folded].groupby(["track_id", "timepoint"]).object_id.apply(list).to_dict()
    with ProcessPoolExecutor(14) as ex:
        contact = dict(ex.map(touching_pairs, sorted(o.loc[folded, "timepoint"].unique()), chunksize=4))
    keep = [
        any((min(obj, w), max(obj, w)) in contact[t] for w in whole.get((k, t), []))
        for t, k, obj in zip(o.loc[folded, "timepoint"], o.loc[folded, "track_id"], o.loc[folded, "object_id"])
    ]
    undo = o.index[folded][~np.array(keep, dtype=bool)]
    print(
        f"folded rows {int(folded.sum())}: {int(np.sum(keep))} touch their nucleus and stay; {len(undo)} return to their own track"
    )

    o.loc[undo, "track_id"] = OWN + o.loc[undo, "old_track"].astype(int)
    o.loc[undo, "absorbed_into"] = pd.NA
    # one whole nucleus per track and frame: an object its own run track already holds whole stays folded
    w = o[o.absorbed_into.isna()]
    dup_idx = w.index[w.duplicated(["track_id", "timepoint"], keep=False)].intersection(undo)
    if len(dup_idx):
        o.loc[dup_idx, "absorbed_into"] = "kept-overlap"
        print(f"{len(dup_idx)} returned rows share a frame with another whole object of the same track; left folded")

    # parents: existing tracks keep theirs; a returned track takes its run parent's final identity if it ended first
    run = pd.read_csv(TRK / "object_id_to_track_id.csv")
    run_parent = {int(k): (int(v) if v == v else None) for k, v in run.groupby("track_id")["parent_id"].first().items()}
    whole_rows = o[o.absorbed_into.isna()]
    first = whole_rows.groupby("track_id").timepoint.min().to_dict()
    last = whole_rows.groupby("track_id").timepoint.max().to_dict()
    final_of_run = whole_rows.sort_values("timepoint").groupby("old_track").track_id.last().to_dict()
    parent = {int(k): (int(p) if p == p else None) for k, p in lin["parent_id"].items()}
    for k in first:
        if k in parent:
            continue
        p = run_parent.get(k - OWN)
        fp = final_of_run.get(p) if p is not None else None
        parent[k] = fp if fp is not None and fp in last and last[fp] < first[k] else None
    parent = {k: parent.get(k) for k in first}
    # a returned track is a daughter only if its mother then still has at most two
    n_kids: dict[int, list[int]] = {}
    for k, p in parent.items():
        if p is not None:
            n_kids.setdefault(p, []).append(k)
    for p, ks in n_kids.items():
        if len(ks) > 2:
            for k in ks:
                if k >= OWN and k not in lin.index:
                    parent[k] = None
    # A daughter is born after her mother's last frame. A mother still holding a whole object on her daughter's
    # first frame (and at most LAG_MAX frames after) kept her id through the division: those rows are the sister
    # born one frame later. A mother that goes on beyond that did not divide into this "daughter": unlink it.
    LAG_MAX = 2
    whole_rows = o[o.absorbed_into.isna()]
    for c, p in sorted(parent.items(), key=lambda kv: first[kv[0]]):
        if p is None or last[p] < first[c]:
            continue
        sisters = [s for s, q in parent.items() if q == p and s != c and first[s] == last[p] + 1]
        lag = last[p] - first[c] + 1
        if lag <= LAG_MAX and len(sisters) == 1:
            moved = (o.track_id == p) & (o.timepoint >= first[c])
            o.loc[moved, "track_id"] = sisters[0]
            print(f"mother {p} kept her id through T{first[c]}-T{last[p]}: those rows are daughter {sisters[0]}")
        else:
            parent[c] = None
            print(f"mother {p} lives on to T{last[p]} past daughter {c} (born T{first[c]}): not her daughter, unlinked")
        whole_rows = o[o.absorbed_into.isna()]
        first = whole_rows.groupby("track_id").timepoint.min().to_dict()
        last = whole_rows.groupby("track_id").timepoint.max().to_dict()
    parent = {k: parent.get(k) for k in first}
    o["parent_id"] = o.track_id.map(parent)

    def chain(k: int) -> list[int]:
        c = [k]
        while parent.get(c[-1]) is not None and parent[c[-1]] not in c:
            c.append(parent[c[-1]])
        return c

    founder_ids = {HAND + f: f for f in FOUNDERS}
    rows = []
    for k in first:
        c = chain(k)
        rows.append(
            dict(
                track_id=k,
                first=first[k],
                last=last[k],
                parent_id=parent[k],
                founder=next((founder_ids[x] for x in c if x in founder_ids), 0 if first[c[-1]] < 7 else 5),
                generation=len(c) - 1,
                root=c[-1],
                source="target" if k >= OWN else "source",
            )
        )
    new_lin = pd.DataFrame(rows)

    backup = RUN / "lineage_edits/final_before_fragment_fix"
    if not backup.exists():
        backup.mkdir()
        for name in ("object_id_to_track_id.csv", "lineage.csv", "lineage_override.csv", "summary.txt"):
            shutil.copy2(FIN / name, backup / name)
    o.to_csv(FIN / "object_id_to_track_id.csv", index=False)
    new_lin.to_csv(FIN / "lineage.csv", index=False)
    ov = o[["scene_id", "timepoint", "object_id", "track_id", "parent_id"]].sort_values(["timepoint", "object_id"])
    ov["parent_id"] = ov["parent_id"].astype("Int64")
    ov.to_csv(FIN / "lineage_override.csv", index=False)

    kids: dict[int, int] = {}
    for k, p in parent.items():
        if p is not None:
            kids[p] = kids.get(p, 0) + 1
    prog = new_lin.loc[new_lin["first"] == 1, "track_id"].tolist()
    li = new_lin.set_index("track_id")
    lines = [
        f"fragment-fold fix on {RUN.name}: {len(undo)} folded rows returned to their own track; tracks {len(new_lin)}; "
        f"divisions {sum(v == 2 for v in kids.values())}; mothers with >2 daughters {sum(v > 2 for v in kids.values())}"
    ]
    for tf in (7, 100, 200, 300, 400, 500, 600):
        ks = whole_rows[whole_rows.timepoint == tf].track_id.unique()
        lines.append(
            f"T{tf}: {len(ks)} nuclei; {li.loc[ks, 'root'].isin(prog).mean():.1%} trace to the progenitor; "
            f"founders {li.loc[ks, 'founder'].value_counts().sort_index().to_dict()}"
        )
    (FIN / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
