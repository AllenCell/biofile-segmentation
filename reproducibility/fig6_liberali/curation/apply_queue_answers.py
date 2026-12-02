"""Apply the hand-verified lineage to a run: the queue answers made on it, plus the 23 H4 edits (mapped by mask overlap).

    python apply_queue_answers.py [run]          (default sweeps/seg/B2_bfs_mitotic_group)

Writes <run>/lineage_edits/corrected/object_id_to_track_id.csv (old_track = the run's own track id) and
edits_applied.txt. Kinds:
  child     O is a daughter of P at its first frame t. If P still has detections at >= t they become a new track
            (the sister), which takes over P's children born after t.
  cont      O is P's nucleus picked up again. If P ended before O began, O's detections take P's id. If they
            overlap in time (a fragment beside its own nucleus), O's detections in the shared frames are absorbed
            into P (they stay as objects, labelled P) and the rest continue as P.
  fragment  O is a piece of the parent pieces listed: absorbed into the first of them, as for an overlapping cont.
  move      (H4 edit) detections of O in frames t..t_end are reassigned to P.
An answer whose parent is the orphan itself (a carried-over answer the run had already linked) is skipped. An edit
whose orphan the run already linked to a parent is skipped and reported: the run made its own call there.
"""

import os
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "sweeps/seg/B2_bfs_mitotic_group")
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
H4 = ROOT / "sweeps/seg/H4_minv100"
OUT = RUN / "lineage_edits/corrected"


def run_track_at(t: int, h4_id: int) -> int | None:
    a = tifffile.imread(H4 / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")
    b = tifffile.imread(RUN / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")
    sel = b[a == h4_id]
    if not sel.size:
        return None
    ids, k = np.unique(sel, return_counts=True)
    j = int(np.argmax(k))
    return int(ids[j]) if ids[j] and k[j] >= 0.5 * sel.size else None


def h4_edits() -> list[dict]:
    """The 23 edits made on H4, in this run's track ids."""
    h4 = {
        int(k): sorted(v, key=lambda d: d["timepoint"])
        for k, v in json.load(open(H4 / POS / "tracking_data.json"))["tracks"].items()
    }
    out = []
    for e in pd.read_csv(H4 / "lineage_edits/edits.csv").itertuples():
        o, p, t = int(e.orphan), int(e.parent), int(e.t)
        if e.kind == "move":
            ro, rp = run_track_at(t, o), run_track_at(t - 1, p) if any(d["timepoint"] == t - 1 for d in h4[p]) else None
            if rp is None:
                rp = run_track_at(max(d["timepoint"] for d in h4[p] if d["timepoint"] < t), p)
            tp = t - 1 if any(d["timepoint"] == t - 1 for d in h4[p]) else max(d["timepoint"] for d in h4[p] if d["timepoint"] < t)
            out.append(dict(kind="move", orphan=ro, parent=rp, t=t, tp=tp, t_end=int(e.t_end), src=f"H4 edit {o}<-{p}"))
            continue
        tb = h4[o][0]["timepoint"]
        before = [d["timepoint"] for d in h4[p] if d["timepoint"] < tb]
        rp = run_track_at(before[-1], p) if before else None
        # map the orphan at the first frame where it is its own object in this run: at a mitotic frame the run
        # may still hold both nuclei in one mask, and the orphan then maps onto the parent's own track
        ro, to = None, tb
        for s_ in range(tb, tb + 5):
            r_ = run_track_at(s_, o) if any(d["timepoint"] == s_ for d in h4[o]) else None
            if r_ is not None and r_ != rp:
                ro, to = r_, s_
                break
        out.append(dict(kind=e.kind, orphan=ro, parent=rp, t=to, tp=before[-1] if before else tb, src=f"H4 edit {o}<-{p}"))
    return out


def queue_answers() -> list[dict]:
    """The queue answers, with review/answer_overrides.csv taking precedence: answers read from the reviewer's own
    comment where the saved parent was wrong, or where only a comment was written."""
    a = pd.read_csv(RUN / "lineage_edits/review/queue_answers.csv", keep_default_na=False)
    ov_path = RUN / "lineage_edits/review/answer_overrides.csv"
    if ov_path.exists():
        ov = pd.read_csv(ov_path, keep_default_na=False)
        a = a[~a["orphan"].astype(int).isin(ov["orphan"].astype(int))]
        a = pd.concat([a, ov.assign(note=ov["reason"])[["kind", "orphan", "parent", "t", "note"]]], ignore_index=True)
    out = []
    for r in a.itertuples():
        if r.kind not in ("child", "cont", "fragment"):
            continue
        o = int(r.orphan)
        parents = [int(x) for x in str(r.parent).split()]
        if not parents or parents == [o]:
            continue
        out.append(dict(kind=r.kind, orphan=o, parent=parents[0], t=int(r.t), tp=None, src=f"queue answer ({r.note[:60]})"))
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    csv = pd.read_csv(RUN / POS / "object_id_to_track_id.csv")
    csv["old_track"] = csv["track_id"]
    csv["absorbed_into"] = pd.NA
    # centroids (um) from the run's own detections, for following a fragment through its nucleus's divisions
    det = {
        (int(d["timepoint"]), int(k)): d["centroid"]
        for k, v in json.load(open(RUN / POS / "tracking_data.json"))["tracks"].items()
        for d in v
    }
    cen = np.array([det.get((int(t), int(k)), (np.nan,) * 3) for t, k in zip(csv.timepoint, csv.old_track)], float)
    csv["cz"], csv["cy"], csv["cx"] = cen[:, 0] * 2.0, cen[:, 1] * 0.26, cen[:, 2] * 0.26
    csv["parent_id"] = pd.to_numeric(csv["parent_id"], errors="coerce")
    parent = {int(k): (int(v) if v == v else None) for k, v in csv.groupby("track_id")["parent_id"].first().items()}
    next_id = int(csv["track_id"].max()) + 1
    log, skipped = [], []

    def rows(tid):
        return csv["track_id"] == tid

    def frames(tid):
        return set(csv.loc[rows(tid), "timepoint"].astype(int))

    edits = sorted(h4_edits() + queue_answers(), key=lambda e: e["t"])
    done_orphans: set[int] = set()
    old_frames = {int(k): sorted(set(g.astype(int))) for k, g in csv.groupby("old_track")["timepoint"]}

    def current(old: int, t_ref: int) -> int | None:
        """The track that now holds the run's original track `old` at frame t_ref (its last frame before, if absent)."""
        fr = [f for f in old_frames.get(old, []) if f <= t_ref]
        if not fr:
            return None
        hit = csv.loc[(csv["old_track"] == old) & (csv["timepoint"] == fr[-1]), "track_id"]
        return int(hit.iloc[0]) if len(hit) else None

    for e in edits:
        kind, t = e["kind"], e["t"]
        if e["orphan"] is None or e["parent"] is None:
            skipped.append(f"{e['src']}: no matching object in this run")
            continue
        if e["tp"] is None:  # a queue answer: the parent as it is at the orphan's first frame (or its last before)
            e["tp"] = t
        o, p = current(e["orphan"], t), current(e["parent"], e["tp"])
        if o is None or p is None or o == p:
            skipped.append(f"{e['src']}: orphan and parent resolve to {o} and {p} here; nothing to do")
            continue
        if o in done_orphans:
            skipped.append(f"{e['src']}: orphan {o} already edited")
            continue
        if not rows(o).any() or not rows(p).any():
            skipped.append(f"{e['src']}: track {o} or {p} no longer exists (an earlier edit merged it)")
            continue
        if kind == "move":
            sel = rows(o) & csv["timepoint"].between(t, e["t_end"])
            csv.loc[sel, "track_id"] = p
            log.append(f"move {o} T{t}-{e['t_end']} -> {p} ({int(sel.sum())} detections) [{e['src']}]")
            continue
        if parent.get(o) is not None and not e["src"].startswith("H4"):
            skipped.append(f"{e['src']}: run already gives {o} the parent {parent[o]}")
            continue
        replaced = parent.get(o)  # a hand-verified H4 edit overrides the run's own link...
        if kind == "child" and replaced is not None and replaced in (p, parent.get(p)):
            # ...unless the run already has this division, timed a frame differently: the orphan is then already
            # p's daughter, or the sister of the track p's nucleus became
            skipped.append(f"{e['src']}: already satisfied, the run makes {o} a daughter of {replaced}")
            done_orphans.add(o)
            continue
        fo, fp = frames(o), frames(p)
        if kind == "child":
            late = rows(p) & (csv["timepoint"] >= min(fo))
            if late.any():
                n = next_id
                next_id += 1
                csv.loc[late, "track_id"] = n
                for k, v in list(parent.items()):
                    if v == p and min(frames(k) or {10**9}) >= min(fo):
                        parent[k] = n
                parent[n] = p
                log.append(f"child {o} <- {p} at T{min(fo)}; {p}'s later frames are now sister {n} [{e['src']}]")
            else:
                log.append(f"child {o} <- {p} at T{min(fo)} [{e['src']}]")
            parent[o] = p
            if replaced not in (None, p):
                log[-1] += f"; replaced the run's link {o}<-{replaced}"
        else:  # cont / fragment
            # Each of O's frames joins the nearest member of P's lineage alive then (P itself, or a daughter once P
            # has divided), so a fragment follows the nucleus it is part of through that nucleus's division; frames
            # where nothing of P's lineage is alive continue P (a resumed nucleus).
            shared = fo & fp
            kids_of: dict[int, list[int]] = {}
            for k, v in parent.items():
                if v is not None:
                    kids_of.setdefault(v, []).append(k)
            lineage, stack = set(), [p]
            while stack:
                x = stack.pop()
                if x not in lineage:
                    lineage.add(x)
                    stack.extend(kids_of.get(x, []))
            owners = csv[csv["track_id"].isin(lineage) & csv["absorbed_into"].isna()]
            last_owner = p
            n_split = 0
            for i in csv.index[rows(o)].tolist():
                t_o = int(csv.at[i, "timepoint"])
                here = owners[owners["timepoint"] == t_o]
                if len(here) and last_owner in set(here["track_id"].astype(int)):
                    owner = last_owner  # stay with the nucleus it joined while that nucleus lasts
                    csv.at[i, "absorbed_into"] = owner
                elif len(here):  # it divided or ended: join the nearest of its lineage alive now
                    d2 = ((here[["cz", "cy", "cx"]].to_numpy(float) - csv.loc[i, ["cz", "cy", "cx"]].to_numpy(float)) ** 2).sum(1)
                    owner = int(here["track_id"].iloc[int(np.argmin(d2))])
                    csv.at[i, "absorbed_into"] = owner
                else:  # nothing of the lineage is alive: this is the last nucleus it joined, continuing
                    owner = last_owner
                n_split += owner != last_owner
                csv.at[i, "track_id"] = owner
                last_owner = owner
            for k, v in list(parent.items()):
                if v == o:
                    parent[k] = last_owner
            was = parent.pop(o, None)
            log.append(
                f"{kind} {o} -> {p} ({len(shared)} shared frame(s) absorbed"
                + (f", following {p}'s lineage through {n_split} division(s)" if n_split else "")
                + ")"
                + (f"; dropped the run's link {o}<-{was}" if was not in (None, p) else "")
                + f" [{e['src']}]"
            )
        done_orphans.add(o)
    csv["parent_id"] = csv["track_id"].map(parent)
    csv.drop(columns=["cz", "cy", "cx"]).to_csv(OUT / "object_id_to_track_id.csv", index=False)
    (OUT / "edits_applied.txt").write_text("\n".join(log + [""] + [f"SKIPPED {s}" for s in skipped]) + "\n")
    print(f"{len(log)} applied, {len(skipped)} skipped -> {OUT}")
    for s in skipped:
        print("  skipped:", s)
