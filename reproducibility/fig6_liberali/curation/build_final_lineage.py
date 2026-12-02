"""The figure's lineage: the hand-verified tree to T400, carried onto the BFS run's masks, then the BFS run with the
queue answers to T_FIG.

    python build_final_lineage.py [run] [T_FIG]     (default sweeps/seg/B2_bfs_mitotic_group 600)

Inputs:
  hand tree   H4_minv100/lineage_edits/corrected_t400/viewer_project (H4 + the 23 edits, with the T1-T6 progenitor
              graft): object_id_to_track_id.csv keyed on H4 detections
  run         <run>/lineage_edits/corrected/object_id_to_track_id.csv (apply_queue_answers.py: the BFS run plus the
              queue answers), and the run's tracked masks
Rule, per run detection at frame t <= 400: if it and one hand-tree nucleus each hold at least half of the other
(mask overlap), it takes that nucleus's hand-tree track. A run track alive after T400 continues as the hand-tree
track it held at its last matched frame <= T400. Everything else keeps its run identity and run parents, with a
parent that took a hand-tree identity followed to it. Hand-tree tracks are numbered HAND + id.

Writes <run>/lineage_edits/final/: object_id_to_track_id.csv (track_id, parent_id, source = hand|run), lineage.csv
(one row per track: first/last frame, parent, founder, generation) and summary.txt.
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
RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "sweeps/seg/B2_bfs_mitotic_group")
T_FIG = int(sys.argv[2]) if len(sys.argv) > 2 else 600
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
H4 = ROOT / "sweeps/seg/H4_minv100"
HANDP = (
    H4 / "lineage_edits/corrected_t400/viewer_project/tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
)
OUT = RUN / "lineage_edits/final"
T_HAND = 400
HAND = 100000
FOUNDERS = (1, 2, 3, 4)


def match(t: int) -> list[tuple[int, int, int]]:
    """(t, H4 track, run track) pairs where each object holds at least half of the other."""
    a = tifffile.imread(H4 / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    b = tifffile.imread(RUN / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    both = (a > 0) & (b > 0)
    pairs, k = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
    na = dict(zip(*np.unique(a[a > 0], return_counts=True)))
    nb = dict(zip(*np.unique(b[b > 0], return_counts=True)))
    return [(t, int(h), int(r)) for h, r, n in zip(pairs[0], pairs[1], k) if n >= 0.5 * na[h] and n >= 0.5 * nb[r]]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # hand tree: (t, H4 track) -> hand track, and its parents (T1-T6 rows have no H4 track)
    hand_csv = pd.read_csv(HANDP / "object_id_to_track_id.csv")
    h4_tracks = json.load(open(H4 / POS / "tracking_data.json"))["tracks"]
    h4_of_obj = {(int(d["timepoint"]), int(d["object_id"])): int(k) for k, v in h4_tracks.items() for d in v}
    hand_of = {}
    for r in hand_csv.itertuples():
        h = h4_of_obj.get((int(r.timepoint), int(r.object_id)))
        if h is not None and int(r.timepoint) >= 7:
            hand_of[(int(r.timepoint), h)] = int(r.track_id)
    hand_parent = {
        int(k): (int(v) if v == v else None) for k, v in hand_csv.groupby("track_id")["parent_id"].first().items()
    }
    hand_first = hand_csv.groupby("track_id")["timepoint"].min().to_dict()

    run = pd.read_csv(RUN / "lineage_edits/corrected/object_id_to_track_id.csv")
    run_parent = {int(k): (int(v) if v == v else None) for k, v in run.groupby("track_id")["parent_id"].first().items()}
    with ProcessPoolExecutor(16) as ex:
        pairs = [x for part in ex.map(match, range(7, T_HAND + 1), chunksize=4) for x in part]
    hand_at = {(t, r): hand_of[(t, h)] for t, h, r in pairs if (t, h) in hand_of}  # (t, run OLD track) -> hand track
    # T1-T6 (the progenitor block): a run that tracked those frames read the same G_seg_a masks the hand tree was
    # assigned on, so its detections there match the hand tree by mask label
    early_hand = {(int(r.timepoint), int(r.object_id)): int(r.track_id) for r in hand_csv[hand_csv.timepoint < 7].itertuples()}
    for r in run[run.timepoint < 7].itertuples():
        h = early_hand.get((int(r.timepoint), int(r.object_id)))
        if h is not None:
            hand_at[(int(r.timepoint), int(r.old_track))] = h

    # each row: its hand identity at t <= T_HAND, else its run track
    run["hand"] = [hand_at.get((int(t), int(o))) if t <= T_HAND else None for t, o in zip(run.timepoint, run.old_track)]
    # a detection that matched no hand nucleus (mostly the frame where the run splits a mitosis a frame before the
    # hand tree does) takes the hand identity its own run track holds at the nearest matched frame, later first
    run = run.sort_values(["track_id", "timepoint"]).reset_index(drop=True)
    early = run.timepoint <= T_HAND
    filled = run.loc[early].groupby("track_id")["hand"].transform(lambda s: s.bfill().ffill())
    run.loc[early, "hand"] = filled
    # a run track continues, after T_HAND, as the hand track it held at its last matched frame <= T_HAND -- but only
    # ONE run track may continue a given hand track: the one that held it latest (a second claimant is a fragment or
    # a sister that kept the identity a frame too long, and keeps its run identity)
    held = (
        run[run.hand.notna()]
        .sort_values("timepoint")
        .groupby("track_id")
        .agg(hand=("hand", "last"), at=("timepoint", "last"))
    )
    held = held.sort_values("at").groupby("hand").tail(1)
    last_hand = {int(k): int(v) for k, v in held["hand"].items()}

    def final_id(row) -> int:
        if row.hand == row.hand and row.hand is not None:
            return HAND + int(row.hand)
        if row.timepoint > T_HAND and int(row.track_id) in last_hand:
            return HAND + last_hand[int(row.track_id)]
        return int(row.track_id)

    run["final"] = [final_id(r) for r in run.itertuples()]
    run["source"] = np.where(run["final"] >= HAND, "hand", "run")

    # parents: hand tracks from the hand tree; run tracks from the run, following a parent into its hand identity
    parent: dict[int, int | None] = {}
    for f, g in run.groupby("final"):
        if f >= HAND:
            p = hand_parent.get(f - HAND)
            parent[f] = HAND + p if p is not None else None
        else:
            p = run_parent.get(int(g["track_id"].iloc[0]))
            parent[f] = (HAND + last_hand[p]) if p in last_hand else p
    # a hand-tree orphan (unresolved there) that the queue answers DID resolve takes the answered parent, followed
    # to whatever identity that parent holds the frame before
    final_at = {(int(t), int(k)): int(f) for t, k, f in zip(run.timepoint, run.track_id, run.final)}
    for f, g in run.groupby("final"):
        if f < HAND or parent.get(f) is not None or f - HAND in FOUNDERS:
            continue
        t0 = int(g.timepoint.min())
        for k in g.loc[g.timepoint == t0, "track_id"].astype(int):
            p = run_parent.get(k)
            if p is None:
                continue
            before = sorted(t for (t, kk) in final_at if kk == p and t < t0)
            if before:
                parent[f] = final_at[(before[-1], p)]
                print(f"hand-tree orphan {f - HAND} resolved by a queue answer: parent run track {p} -> {parent[f]}")
                break
    # the T1-T6 progenitor and its daughters exist only in the hand tree: add them as rows of their own
    early = hand_csv[hand_csv.timepoint < 7]
    have = set(zip(run.timepoint.astype(int), run.object_id.astype(int)))
    early = early[[(int(t), int(o)) not in have for t, o in zip(early.timepoint, early.object_id)]]
    early_rows = pd.DataFrame(
        dict(
            scene_id=early.scene_id,
            timepoint=early.timepoint,
            object_id=early.object_id,
            final=HAND + early.track_id,
            source="hand (T1-T6, G_seg_a masks)",
            old_track=-1,
            absorbed_into=pd.NA,
        )
    )
    for k in early.track_id.unique():
        p = hand_parent.get(int(k))
        parent[HAND + int(k)] = HAND + p if p is not None else None
    out = pd.concat(
        [early_rows, run[["scene_id", "timepoint", "object_id", "final", "source", "old_track", "absorbed_into"]]],
        ignore_index=True,
    )
    out = out.rename(columns={"final": "track_id"})
    out["parent_id"] = out["track_id"].map(parent)
    out = out[out.timepoint <= T_FIG]
    out.to_csv(OUT / "object_id_to_track_id.csv", index=False)

    # one row per track: founder (1-4 at T7), generation from the progenitor
    first = out.groupby("track_id").timepoint.min().to_dict()
    last = out.groupby("track_id").timepoint.max().to_dict()
    founder_ids = {HAND + f: f for f in FOUNDERS}

    def chain(k):
        c = [k]
        while parent.get(c[-1]) is not None and parent[c[-1]] not in c:
            c.append(parent[c[-1]])
        return c

    lin = []
    for k in first:
        c = chain(k)
        f = next((founder_ids[x] for x in c if x in founder_ids), 0 if first[c[-1]] < 7 else 5)
        lin.append(
            dict(
                track_id=k,
                first=first[k],
                last=last[k],
                parent_id=parent.get(k),
                founder=f,
                generation=len(c) - 1,
                root=c[-1],
                source="hand" if k >= HAND else "run",
            )
        )
    lin = pd.DataFrame(lin)
    lin.to_csv(OUT / "lineage.csv", index=False)
    progenitor = lin.loc[lin["first"] == 1, "track_id"]
    lines = [
        f"tracks {len(lin)}; divisions {int(lin.parent_id.notna().sum() // 2)} (daughter tracks {int(lin.parent_id.notna().sum())})",
        f"progenitor track(s) at T1: {progenitor.tolist()}",
    ]
    for tf in (7, 100, 200, 300, 400, 500, T_FIG):
        at = out[(out.timepoint == tf) & out.absorbed_into.isna()]
        ks = at.track_id.unique()
        roots = lin.set_index("track_id").loc[ks, "root"]
        from_prog = roots.isin(progenitor).mean()
        lines.append(
            f"T{tf}: {len(ks)} nuclei; {from_prog:.1%} trace to the T1 progenitor; "
            f"founders {lin.set_index('track_id').loc[ks, 'founder'].value_counts().sort_index().to_dict()}; "
            f"max generation {int(lin.set_index('track_id').loc[ks, 'generation'].max())}"
        )
    unmatched = run[(run.timepoint <= T_HAND) & run.hand.isna()]
    lines.append(
        f"run detections T7-{T_HAND} with no hand-tree match (kept their run identity): {len(unmatched)} of {int((run.timepoint <= T_HAND).sum())}"
    )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
