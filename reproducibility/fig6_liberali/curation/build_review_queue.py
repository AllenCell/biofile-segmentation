"""Ranked review queue for the Liberali organoid orphans: candidate mothers per orphan, scored and ordered.

    python build_review_queue.py [project root]

Reads H4_minv100's tracking output, the tracked masks, the block-denoised C0 and the hand edits, and writes
sweeps/seg/H4_minv100/lineage_edits/review/:
  queue.csv            one row per (orphan, candidate), candidates ranked 1..3 per orphan, orphans ordered by
                       priority (how many last-frame nuclei a fix reconnects x the top candidate's score)
  queue_eval.txt       leave-one-out ranking accuracy on the hand edits (the honest measure of the ranking)
  track_intensity.parquet  per (frame, H4 track) C0 mean / p95 (cached; delete to recompute)
  [cell_counts.parquet]    per (frame, H4 track) number of cells covering the nucleus, if present (test 2)

Candidates for an orphan O born at t (O has no parent and starts after the first frame):
  child  a track H alive at t-1 and t within 15 um of O, that did not divide in [t-10, t]. H's pre-mitotic
         volume is the max of its 3-frame rolling median over [t-10, t-1], so a mother that shrank through
         mitosis frames before O appeared is still measured at full size.
  cont   a track that ENDED in [t-8, t-1] within 15 um of O, without children: O may be that nucleus
         resuming after hiding in a neighbour's mask.
Features: kind, distance, gap, volume drop and conservation, mitotic brightness (max C0 p95 over the window
relative to the track's own median), and, when cell counts exist, whether H's mask held two cells.
Scored by a logistic regression fitted on the hand edits (edits.csv) -- the only labels there are.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])
H4 = ROOT / "sweeps/seg/H4_minv100"
# RUN: the tracking run to queue (default H4). Any other run has its hand edits mapped from H4 track ids
# by mask overlap.
RUN = ROOT / os.environ.get("QUEUE_RUN", "sweeps/seg/H4_minv100")
TD = RUN / "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
C0 = ROOT / "sweeps/seg/H_trk7_v4/preprocessed/FixedOffsetCorrected_Crop/fused.ome_S0"
REVIEW = RUN / "lineage_edits/review"
# QUEUE_TMAX: the figure's last frame. Only orphans born by then are queued, ranked by how many nuclei alive
# at that frame they reconnect (default: the movie's last frame).
T_MAX = int(os.environ.get("QUEUE_TMAX", "0")) or None
SC = np.array([2.0, 0.26, 0.26])
W, GAP, D = 10, 8, 15.0
UNRESOLVED = {121, 129, 138, 161, 167}
FEATURES = ["is_cont", "dist", "gap", "drop", "cons_err", "bright"]  # two_cells (cell_counts.parquet) measured: LOO top-1 8 -> 7, so left out


def _intensity(t: int) -> pd.DataFrame:
    m = tifffile.imread(TD / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")
    c0 = tifffile.imread(C0 / f"fused.ome_S0_C0_T{t:04d}.tif").astype(np.float32)
    ids = np.unique(m)
    ids = ids[ids > 0]
    objs = ndi.find_objects(m)
    return pd.DataFrame(
        dict(
            t=t,
            track=ids,
            c0_mean=ndi.mean(c0, m, ids),
            c0_p95=[float(np.percentile(c0[objs[i - 1]][m[objs[i - 1]] == i], 95)) for i in ids],
        )
    )


def load_tracks():
    tr = {
        int(k): sorted(v, key=lambda d: d["timepoint"])
        for k, v in json.load(open(TD / "tracking_data.json"))["tracks"].items()
    }
    return tr


def run_track_at(t: int, h4_ids: set[int]) -> dict[int, int]:
    """H4 track id -> this run's track id at frame t: the run object holding most (>= half) of the H4 nucleus."""
    a = tifffile.imread(H4 / f"tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0/fused.ome_S0_C0_T{t:04d}_tracked.tif")
    b = tifffile.imread(TD / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")
    out = {}
    for h in h4_ids:
        sel = b[a == h]
        if sel.size:
            ids, k = np.unique(sel, return_counts=True)
            j = int(np.argmax(k))
            if ids[j] and k[j] >= 0.5 * sel.size:
                out[h] = int(ids[j])
    return out


def map_truth(truth: dict, tr: dict) -> dict:
    """Hand edits keyed on H4 track ids -> this run's track ids, by mask overlap.

    The orphan is the run track holding the H4 orphan's first detection; the parent is the run track
    holding the H4 parent at the frame before (its last frame, if it had ended). Edits the run already
    resolved (its orphan track has a parent) drop out."""
    h4 = {int(k): sorted(v, key=lambda d: d["timepoint"]) for k, v in json.load(open(H4 / "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0/tracking_data.json"))["tracks"].items()}
    out = {}
    for o, (p, kind) in truth.items():
        t = h4[o][0]["timepoint"]
        pt = [d["timepoint"] for d in h4[p] if d["timepoint"] < t]
        ro = run_track_at(t, {o}).get(o)
        rp = run_track_at(pt[-1], {p}).get(p) if pt else None
        if ro is not None and rp is not None and tr[ro][0].get("parent_id") is None:
            out[ro] = (rp, kind)
    return out


def main():
    tr = load_tracks()
    t0 = min(ds[0]["timepoint"] for ds in tr.values())
    t_last = max(d["timepoint"] for ds in tr.values() for d in ds)
    t_horizon = min(T_MAX or t_last, t_last)
    vol = {tid: {d["timepoint"]: d["volume_um3"] for d in ds} for tid, ds in tr.items()}
    cen = {tid: {d["timepoint"]: np.array(d["centroid"]) * SC for d in ds} for tid, ds in tr.items()}
    parent = {tid: ds[0].get("parent_id") for tid, ds in tr.items()}
    kid_births: dict[int, list[int]] = {}
    for tid, p in parent.items():
        if p is not None:
            kid_births.setdefault(int(p), []).append(tr[tid][0]["timepoint"])
    ends = {tid: ds[-1]["timepoint"] for tid, ds in tr.items()}
    # orphans already answered stay in the sheet whatever the horizon, so no annotation drops out of view
    answered_path = REVIEW / "queue_answers.csv"
    answered = (
        set(pd.read_csv(answered_path, keep_default_na=False)["orphan"].astype(int)) if answered_path.exists() else set()
    )
    orphans = [
        tid
        for tid, ds in tr.items()
        if parent[tid] is None and t0 < ds[0]["timepoint"] and (ds[0]["timepoint"] <= t_horizon or tid in answered)
    ]

    REVIEW.mkdir(parents=True, exist_ok=True)
    ipath = REVIEW / "track_intensity.parquet"
    if not ipath.exists():
        with ProcessPoolExecutor(16) as ex:
            pd.concat(ex.map(_intensity, range(t0, t_last + 1), chunksize=4)).to_parquet(ipath, index=False)
    inten = pd.read_parquet(ipath)
    inten["relp"] = inten.c0_p95 / inten.groupby("track").c0_p95.transform("median")
    relp = {(int(r.t), int(r.track)): float(r.relp) for r in inten.itertuples()}
    cpath = REVIEW / "cell_counts.parquet"
    cells = (
        {(int(r.t), int(r.track)): int(r.n_cells) for r in pd.read_parquet(cpath).itertuples()}
        if cpath.exists()
        else {}
    )

    def med(tid, ts):
        v = [vol[tid][t] for t in ts if t in vol[tid]]
        return float(np.median(v)) if v else None

    def window_max(table, tid, a, b, default=0.0):
        v = [table[(s, tid)] for s in range(a, b + 1) if (s, tid) in table]
        return max(v) if v else default

    # descendants alive at the last frame: what reconnecting this orphan's subtree is worth
    kids: dict[int, list[int]] = {}
    for tid, p in parent.items():
        if p is not None:
            kids.setdefault(int(p), []).append(tid)

    def alive_last(tid):
        return int(t_horizon in vol[tid]) + sum(alive_last(k) for k in kids.get(tid, []))

    rows = []
    for o in orphans:
        t = tr[o][0]["timepoint"]
        ov = med(o, range(t, t + 3))
        for h in tr:
            if h == o:
                continue
            if t in vol[h] and (t - 1) in vol[h]:
                d = float(np.linalg.norm(cen[h][t] - cen[o][t]))
                if d > D or any(t - W <= b <= t for b in kid_births.get(h, [])):
                    continue
                rolls = [r for r in (med(h, range(s - 1, s + 2)) for s in range(t - W, t)) if r]
                if not rolls:
                    continue
                pre, post = max(rolls), med(h, range(t, t + 3))
                rows.append(
                    dict(
                        orphan=o,
                        t=t,
                        cand=h,
                        kind="child",
                        is_cont=0,
                        dist=d,
                        gap=0,
                        drop=post / pre,
                        cons_err=abs((post + ov) / pre - 1),
                        bright=window_max(relp, h, t - W, t),
                        two_cells=int(window_max(cells, h, t - W, t, 0) >= 2),
                        cand_t=t - 1,
                    )
                )
            elif t - GAP <= ends[h] < t and not kids.get(h):
                e = ends[h]
                d = float(np.linalg.norm(cen[h][e] - cen[o][t]))
                if d > D or not 0.5 <= ov / vol[h][e] <= 2:
                    continue
                rows.append(
                    dict(
                        orphan=o,
                        t=t,
                        cand=h,
                        kind="cont",
                        is_cont=1,
                        dist=d,
                        gap=t - e,
                        drop=1.0,
                        cons_err=abs(np.log(ov / vol[h][e])),
                        bright=window_max(relp, h, e - W, e),
                        two_cells=0,
                        cand_t=e,
                    )
                )
    c = pd.DataFrame(rows)

    edits = pd.read_csv(H4 / "lineage_edits/edits.csv")
    truth = {int(e.orphan): (int(e.parent), e.kind) for e in edits.itertuples() if e.kind != "move"}
    unresolved = UNRESOLVED
    if RUN != H4:
        truth = map_truth(truth, tr)
        h4 = json.load(open(H4 / "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0/tracking_data.json"))["tracks"]
        unresolved = {run_track_at(t, {u}).get(u) for u in UNRESOLVED for t in [min(d["timepoint"] for d in h4[str(u)])]} - {None}
    c["label"] = [
        int(o in truth and truth[o][0] == h and truth[o][1] == k) for o, h, k in zip(c.orphan, c.cand, c.kind)
    ]
    labeled = sorted(o for o in truth if o in set(orphans))

    def fit(df):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(
            df[FEATURES], df["label"]
        )

    # leave-one-orphan-out over the hand edits: rank of the true candidate when its orphan was not trained on
    ranks = {}
    for o in labeled:
        train = c[c.orphan.isin([x for x in labeled if x != o])]
        test = c[c.orphan == o]
        if test.empty or not test.label.any():
            ranks[o] = None  # the true mother is not among the candidates
            continue
        s = fit(train).predict_proba(test[FEATURES])[:, 1]
        order = test.assign(s=s).sort_values("s", ascending=False)
        ranks[o] = int(np.flatnonzero(order.label.to_numpy())[0]) + 1
    found = [r for r in ranks.values() if r]
    lines = [
        f"hand-edited orphans scored: {len(labeled)}; true mother among candidates: {len(found)}",
        f"leave-one-out top-1: {sum(r == 1 for r in found)}  top-3: {sum(r <= 3 for r in found)}  (of {len(labeled)})",
        "per orphan (rank of the true mother, None = not a candidate): "
        + ", ".join(f"{o}:{ranks[o]}" for o in labeled),
        f"cell counts used: {bool(cells)}",
    ]

    model = fit(c[c.orphan.isin(labeled)])
    c["score"] = model.predict_proba(c[FEATURES])[:, 1]
    c["rank"] = c.groupby("orphan")["score"].rank(ascending=False, method="first").astype(int)
    q = c[c["rank"] <= 3].copy()
    status = {o: "hand-edited" if o in truth else "unresolved" if o in unresolved else "unreviewed" for o in orphans}
    worth = {o: alive_last(o) for o in orphans}
    top = q[q["rank"] == 1].set_index("orphan")["score"]
    q["status"] = q.orphan.map(status)
    q["reconnects"] = q.orphan.map(worth)
    q["orphan_len"] = q.orphan.map(lambda o: len(tr[o]))
    q["priority"] = q.orphan.map(lambda o: (worth[o] + 1) * top.get(o, 0))
    for col, src in (("z", 0), ("y", 1), ("x", 2)):
        q[col] = [round(tr[o][0]["centroid"][src], 1) for o in q.orphan]
        q["c" + col] = [
            round(next(d for d in tr[h] if d["timepoint"] == ct)["centroid"][src], 1) for h, ct in zip(q.cand, q.cand_t)
        ]
    q["truth"] = [
        ""
        if o not in truth
        else ("MATCH" if truth[o][0] == h and truth[o][1] == k else f"edit: {truth[o][1]} <- {truth[o][0]}")
        for o, h, k in zip(q.orphan, q.cand, q.kind)
    ]
    q = q.sort_values(["status", "priority", "orphan", "rank"], ascending=[True, False, True, True], key=None)
    q["status"] = pd.Categorical(q["status"], ["unreviewed", "unresolved", "hand-edited"])
    q = q.sort_values(["status", "priority", "orphan", "rank"], ascending=[True, False, True, True])
    cols = [
        "status",
        "orphan",
        "t",
        "orphan_len",
        "reconnects",
        "priority",
        "rank",
        "cand",
        "kind",
        "score",
        *FEATURES,
        "cand_t",
        "z",
        "y",
        "x",
        "cz",
        "cy",
        "cx",
        "truth",
    ]
    q[cols].round(3).to_csv(REVIEW / "queue.csv", index=False)
    no_cand = [o for o in orphans if o not in set(c.orphan)]
    lines.append(
        f"queue: {q.orphan.nunique()} orphans with candidates "
        f"({(q.drop_duplicates('orphan').status == 'unreviewed').sum()} unreviewed); {len(no_cand)} orphans have no candidate"
    )
    lines.append(
        "model coefficients (standardized): " + ", ".join(f"{f} {w:+.2f}" for f, w in zip(FEATURES, model[-1].coef_[0]))
    )
    (REVIEW / "queue_eval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
