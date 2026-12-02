"""Every arm against the gold lineage (v9, panels c and d), over the gold-mask frames T12-T262.

CTC metrics: the same majority-overlap mapping (>50% of a gold mask's voxels) and traccuracy AOGM metrics as 03b,
and the pinned CellTrackingChallenge biological routines (CT, TF, BC, CCA) as 05b, with the gold lineage
(03f) as the reference and each arm restricted to the same frames.
Founders: at GOLD_FOUNDER_FRAMES, each gold nucleus (founder from its own gold links to T12) is matched to the arm's
nuclei by centroid within MATCH_UM (objects of at least MIN_VOL_UM3), and counts as right when the matched nucleus
descends through the arm's own parent links from the same T7 founder.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.ctc_metrics import *
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(BASE / "vendor"))
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf
from ctc_metrics.metrics.biological.bc import raw_division_metrics, bc
from ctc_metrics.metrics.biological.cca import cca

lo, hi = GOLD_MASK_FRAMES
gold, gl = cached("gold")
GT = DATA / "cache/gold_tracked"
gt = graph_from_table(gold, gl, "gold")


def track_array(f, l):
    ll = make_lineage(f, parent_dict(l))
    active = set(ll.track)
    ll.loc[~ll.parent.isin(active), "parent"] = 0
    return ll[["track", "first", "last", "parent"]].to_numpy(dtype=int)


ref = track_array(gold, gl)
labels = [gold.loc[gold.t == t, "track"].astype(int).tolist() if lo <= t <= hi else [] for t in range(hi + 1)]
tru, _ = cached("truth")
t7 = tru[tru.t == 7]
results, founders = [], []
for arm in ARMS:
    full, l = cached(arm)
    f = full[full.t.between(lo, hi)]
    mapping_ctc = None
    if arm.startswith("hoct"):
        _, _, mapping_ctc, _ = ctc_mapping(arm_dir(arm) / "RES", arm_dir(arm) / "frame_map.txt")

    def one(t):
        a = tifffile.imread(GT / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")
        p = (
            trk_dir(arm) / f"fused.ome_S0_C0_T{t:04d}_tracked.tif"
            if arm.startswith("bfs")
            else arm_dir(arm) / "RES" / f"mask{t - 1:03d}.tif"
        )
        return [(t, k, mapping_ctc[v] if mapping_ctc else v) for k, v, n, sz in overlap_pairs(a, tifffile.imread(p))]

    with ThreadPoolExecutor(4) as ex:
        rows = [r for group in ex.map(one, range(lo, hi + 1)) for r in group]
    pred = graph_from_table(f, l, arm)
    mp = [(node(t, k), node(t, v)) for t, k, v in rows]
    assert all(a in gt and b in pred for a, b in mp)
    r = dict(
        arm=arm,
        first=lo,
        last=hi,
        n_gold_nodes=len(gt),
        n_pred_nodes=len(pred),
        **compute(gt.copy(), pred.copy(), mp, arm),
    )
    pa = track_array(f, l)
    mr = [[k for t2, k, v in rows if t2 == t] for t in range(hi + 1)]
    mc = [[v for t2, k, v in rows if t2 == t] for t in range(hi + 1)]
    r.update(CT=ct(pa, ref, labels, mr, mc), TF=tf(ref, labels, mr, mc), CCA=cca(pa, ref))
    for tol in [0, 1, 2]:
        tp, fp, fn = raw_division_metrics(pa, ref, mr, mc, tol)
        r.update({f"BC{tol}": bc(tp, fp, fn), f"BC{tol}_tp": tp, f"BC{tol}_fp": fp, f"BC{tol}_fn": fn})
    results.append(r)
    print(arm, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    # Founders through the arm's own links, anchored at T7 exactly as in 03_tracking.
    p = parent_dict(l)
    fa = full[full.t.between(7, 600)]
    anchors = {}
    for a, b, d in match_frame(t7, fa[fa.t == 7]):
        fd = int(t7.loc[t7.track == a, "founder"].iloc[0])
        if 1 <= fd <= 4:
            anchors[b] = fd
    anc = {int(k): ancestry(k, p, anchors) for k in l.track}
    for t in GOLD_FOUNDER_FRAMES:
        g = gold[(gold.t == t) & gold.track.map(dict(zip(gl.track, gl.founder))).between(1, 4)].copy()
        g["founder"] = g.track.map(dict(zip(gl.track, gl.founder)))
        b = fa[(fa.t == t) & (fa.volume_um3 >= MIN_VOL_UM3)]
        pairs = {x: y for x, y, d in match_frame(g, b)}
        right = sum(anc.get(pairs.get(k, 0), (0, -1, 0))[0] == fd for k, fd in zip(g.track, g.founder))
        founders.append(
            dict(arm=arm, t=t, n_gold=len(g), n_matched=len(pairs), n_correct=int(right), fraction=right / len(g))
        )
# Every metric must return 1 on the gold graph against itself.
self_r = compute(gt.copy(), gt.copy(), [(k, k) for k in gt], "gold_self")
assert all(abs(self_r[k] - 1) < 1e-12 for k in ["DET", "TRA", "LNK"])
write(pd.DataFrame(results), "gold_ctc.csv")
write(pd.DataFrame(founders), "gold_founders.csv")
print(pd.DataFrame(founders).pivot(index="arm", columns="t", values="fraction").round(3).to_string())
