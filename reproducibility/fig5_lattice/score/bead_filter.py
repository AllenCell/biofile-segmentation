"""Remove bead tracks from a tracking_data.json with ONE rule applied identically to every arm.

Port of work/lathoct/bead_filter_arms.py (the filter that turned HOCT's 543 tracks into the 516
of Figure 5); the rule and the detach logic are unchanged, the paths are arguments and the 19
bead reference points come from truth/curated_checks.json instead of exec'ing the scorer.

Rule A (BFS's own fiducial criterion, bfs2.tracking.bead_filter.plan_bead_removals track test, with
         no fiducials kept): track >= 10 frames, >= 80% of its detections bead-like (< 600 um3 AND
         p99 >= 48000 on the Denoised_Crop image), mean step <= 2.5 um/frame.
Rule B (the scorer's 19 bead references): a track whose detection is the nearest within 3 um of a
         bead reference point at that T, removed when >= 50% of its detections are bead-like.
Rule C (bead-track fragments): track < 10 frames, >= 80% bead-like, mean step <= 2.5 um, whose
         first or last detection is within 5 um of a Rule A/B bead detection at +-3 frames.
Detach, never delete a cell: a removed track's children lose their parent; a removed daughter is
dropped from its parent's children, and a parent left with ONE child is continued by it under the
parent's id. Every detection keeps "mask_label" (the voxel value in the arm's label masks).

    python score/bead_filter.py --run <lattice_hoct>/hoct/conv --kind hoct --p99 beads/hoct_p99.json --out beadfilt/hoct
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g_score as g  # noqa: E402

V = g.V
V3 = V**3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="dir holding stitched_with_metadata_S0/tracking_data.json")
    ap.add_argument("--kind", choices=["hoct", "bfs"], required=True)
    ap.add_argument("--p99", type=Path, required=True, help="bead_measure.py output")
    ap.add_argument("--truth", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    T = g.load_truth(a.truth)
    p99 = json.loads(a.p99.read_text())
    raw = json.loads((a.run / "stitched_with_metadata_S0" / "tracking_data.json").read_text())["tracks"]
    tr = {int(k): sorted(v, key=lambda d: int(d["timepoint"])) for k, v in raw.items() if v}
    for tid, v in tr.items():
        for d in v:
            d["mask_label"] = int(d["label_id"]) if a.kind == "hoct" else tid

    def bead_like(d):
        if d["area"] * V3 >= 600:
            return False
        v = p99.get(f"{d['timepoint']}:{d['mask_label']}")
        return v is not None and v >= 48000

    def mean_step(v):
        c = np.asarray([d["centroid"] for d in v], float) * V
        return float(np.linalg.norm(np.diff(c, axis=0), axis=1).mean()) if len(c) > 1 else 0.0

    stat = {t: dict(n=len(v), frac=sum(map(bead_like, v)) / len(v), step=mean_step(v)) for t, v in tr.items()}
    removed = {}
    for t, s in stat.items():
        if s["n"] >= 10 and s["frac"] >= 0.8 and s["step"] <= 2.5:
            removed[t] = "A"
    by = g.index_by_tp(tr)
    ref_hits = {}
    for name, tp, c in T["BEADS"]:
        t = g.near(by, tp, c, 3.0)
        if t is not None:
            ref_hits.setdefault(t, []).append(name)
    kept_ref = {}
    for t, names in ref_hits.items():
        if t in removed:
            continue
        if stat[t]["frac"] >= 0.5:
            removed[t] = "B"
        else:
            kept_ref[t] = dict(refs=names, **{k: round(v, 2) for k, v in stat[t].items()})
    bead_pts = [(int(d["timepoint"]), g.c_um(d)) for t in removed for d in tr[t]]
    for t, s in stat.items():
        if t in removed or s["n"] >= 10 or s["frac"] < 0.8 or s["step"] > 2.5:
            continue
        ends = (tr[t][0], tr[t][-1])
        if any(
            abs(bt - int(e["timepoint"])) <= 3 and np.linalg.norm(bc - g.c_um(e)) <= 5.0
            for e in ends
            for bt, bc in bead_pts
        ):
            removed[t] = "C"

    kids = {
        t: sorted({int(k) for d in v for k in (d.get("children_ids") or []) if int(k) in tr}) for t, v in tr.items()
    }
    detached = []
    for t in removed:
        p = tr[t][0].get("parent_id")
        if p is not None and int(p) in tr and int(p) not in removed:
            detached.append(dict(bead=t, parent=int(p)))
        for k in kids[t]:
            if k not in removed:
                tr[k][0]["parent_id"] = None
                detached.append(dict(bead=t, child=k))
    out = {t: v for t, v in tr.items() if t not in removed}
    merged_single = []
    for t in sorted(out):
        if t not in out:
            continue
        ks = [k for k in kids[t] if k in out]
        if len(ks) == len(kids[t]):
            continue
        for d in out[t]:
            d["children_ids"] = []
        if len(ks) >= 2:
            out[t][-1]["children_ids"] = ks
        elif len(ks) == 1:  # the surviving daughter is the same cell continuing
            k = ks[0]
            for d in out[k]:
                d["track_id"] = t
            out[k][0]["parent_id"] = None
            out[t] = sorted(out[t] + out.pop(k), key=lambda d: int(d["timepoint"]))
            kids[t] = kids.get(k, [])
            if len(kids[t]) >= 2:
                out[t][-1]["children_ids"] = [x for x in kids[t] if x in out]
                for x in out[t][-1]["children_ids"]:
                    out[x][0]["parent_id"] = t
            merged_single.append(dict(parent=t, child=k))
    od = a.out / "stitched_with_metadata_S0"
    od.mkdir(parents=True, exist_ok=True)
    (od / "tracking_data.json").write_text(json.dumps({"tracks": {str(k): v for k, v in sorted(out.items())}}))
    info = dict(
        arm=a.out.name,
        tracks_before=len(tr),
        tracks_after=len(out),
        removed={
            str(t): dict(
                rule=r,
                first=int(tr[t][0]["timepoint"]),
                last=int(tr[t][-1]["timepoint"]),
                refs=ref_hits.get(t, []),
                **{k: round(v, 2) for k, v in stat[t].items()},
            )
            for t, r in sorted(removed.items())
        },
        rule_counts={r: sum(1 for x in removed.values() if x == r) for r in "ABC"},
        reference_tracks_kept_as_cells=kept_ref,
        detached=detached,
        single_child_continued=merged_single,
    )
    (a.out / "removed.json").write_text(json.dumps(info, indent=1))
    print(
        "before",
        len(tr),
        "after",
        len(out),
        "removed",
        info["rule_counts"],
        "detached",
        len(detached),
        "continued",
        len(merged_single),
    )


if __name__ == "__main__":
    main()
