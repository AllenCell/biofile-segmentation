"""Gold lineage (v9): the hand-painted gold masks (T12-T262) linked frame to frame, with the hand-clicked gold
divisions as the only mother-daughter links. It replaces the curated lineage as the reference for panels c-e.

Links: consecutive gold frames are matched one to one by mask overlap (Hungarian on IoU); an object left without a
partner is linked by centroid within MATCH_UM. Each gold division links the object under the mother click (birth-1)
to the objects under its two daughter clicks (birth), replacing any overlap link into or out of them. Everything
the rule could decide differently is written to gold_lineage_flags.csv (an object still unpaired after overlap and
centroid is linked to the object carrying its own label in the next frame when within DIV_MATCH_UM): an object with no predecessor or no
successor, an overlap link below IoU 0.3, a painter's label that continues across the frames but is linked
elsewhere, and a division click that lies on background.
Objects below MIN_VOL_UM3 are left out, as in the gold-mask detection score (03e).
Founders: the four T12 gold nuclei are matched to the four T7 founder nuclei by centroid (Hungarian).
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import *
from scipy.optimize import linear_sum_assignment

LOW_IOU = 0.3
lo, hi = GOLD_MASK_FRAMES
path = lambda t: GOLD_MASKS / f"fused.ome_S0_C0_T{t:04d}_cp_masks.tif"
voxel = float(np.prod(SCALE_UM))


def load(t):
    m = tifffile.imread(path(t))
    ids, n = np.unique(m, return_counts=True)
    small = ids[(ids > 0) & (n * voxel < MIN_VOL_UM3)]
    return np.where(np.isin(m, small), 0, m).astype(m.dtype) if len(small) else m


divs = {}
for d in json.loads(GOLD_DIVISIONS.read_text()):
    if d.get("mother") and len(d.get("daughters", [])) == 2:
        b = min(q[0] for q in d["daughters"])
        assert d["mother"][0] == b - 1 and all(q[0] == b for q in d["daughters"]), d
        if lo < b <= hi:
            divs.setdefault(b, []).append(d)
flags = []


def label_at(m, st, pt, t, what):
    z, y, x = (min(max(int(round(v)), 0), n - 1) for v, n in zip(pt, m.shape))
    v = int(m[z, y, x])
    if v:
        return v
    dist = np.linalg.norm(st[XYZ].to_numpy() - np.asarray(pt) * SCALE_UM, axis=1)
    i = int(dist.argmin())
    flags.append(
        dict(t=t, kind=f"{what} click on background", label=int(st.track.iloc[i]), other=0, value=float(dist[i]))
    )
    return int(st.track.iloc[i]) if dist[i] <= DIV_MATCH_UM else 0


stats = [mask_stats(load(lo), lo)]
succ = {}
division = {}
prev = load(lo)
for t in range(lo + 1, hi + 1):
    cur = load(t)
    sp, sc = stats[-1], mask_stats(cur, t)
    stats.append(sc)
    a, b = prev.ravel(), cur.ravel()
    fg = (a > 0) & (b > 0)
    pairs, n = np.unique(np.stack([a[fg], b[fg]]), axis=1, return_counts=True)
    ca = dict(zip(sp.track.astype(int), sp.volume_um3 / voxel))
    cb = dict(zip(sc.track.astype(int), sc.volume_um3 / voxel))
    la, lb = sorted(ca), sorted(cb)
    ia, ib = {k: i for i, k in enumerate(la)}, {k: i for i, k in enumerate(lb)}
    iou = np.zeros((len(la), len(lb)))
    for (x, y), c in zip(pairs.T, n):
        iou[ia[x], ib[y]] = c / (ca[x] + cb[y] - c)
    r, c = linear_sum_assignment(-iou)
    link = {la[i]: lb[j] for i, j in zip(r, c) if iou[i, j] > 0}
    # Centroid fallback for objects the overlap left unpaired.
    ua = [k for k in la if k not in link]
    ub = [k for k in lb if k not in link.values()]
    if ua and ub:
        pa = sp.set_index("track").loc[ua, XYZ].to_numpy()
        pb = sc.set_index("track").loc[ub, XYZ].to_numpy()
        dd = cdist(pa, pb)
        r, c = linear_sum_assignment(dd)
        for i, j in zip(r, c):
            if dd[i, j] <= MATCH_UM:
                link[ua[i]] = ub[j]
                flags.append(
                    dict(
                        t=t - 1, kind="linked by centroid, no overlap", label=ua[i], other=ub[j], value=float(dd[i, j])
                    )
                )
    # The painter's own label as the last evidence: an unpaired object whose label continues, within DIV_MATCH_UM.
    sa, sb = sp.set_index("track"), sc.set_index("track"); free = set(lb) - set(link.values())
    for k in [k for k in la if k not in link and k in free]:
        dist = float(np.linalg.norm(sa.loc[k, XYZ].to_numpy() - sb.loc[k, XYZ].to_numpy()))
        if dist <= DIV_MATCH_UM:
            link[k] = k
            flags.append(dict(t=t - 1, kind="linked by painter label", label=k, other=k, value=dist))
    for d in divs.get(t, []):
        m = label_at(prev, sp, d["mother"][1:], t - 1, "mother")
        ds = [label_at(cur, sc, q[1:], t, "daughter") for q in d["daughters"]]
        if not m or not all(ds):
            continue
        if ds[0] == ds[1]:
            flags.append(dict(t=t, kind="both daughter clicks in one mask", label=ds[0], other=m, value=np.nan))
            ds = ds[:1]
        link.pop(m, None)
        for k in [k for k, v in link.items() if v in ds]:
            link.pop(k)
        division[(t - 1, m)] = [(t, x) for x in ds]
    for k, v in link.items():
        if iou[ia[k], ib[v]] and iou[ia[k], ib[v]] < LOW_IOU:
            flags.append(
                dict(
                    t=t - 1, kind=f"overlap link below IoU {LOW_IOU}", label=k, other=v, value=float(iou[ia[k], ib[v]])
                )
            )
        succ[(t - 1, k)] = (t, v)
    # The painter kept a label across these frames but the overlap linked it elsewhere.
    daughters = {x for v in division.values() for x in v}
    for k in set(la) & set(lb):
        if link.get(k) != k and (t - 1, k) not in division and (t, k) not in daughters:
            flags.append(
                dict(
                    t=t - 1,
                    kind="painter label continues, linked elsewhere",
                    label=k,
                    other=link.get(k, 0),
                    value=np.nan,
                )
            )
    prev = cur

objs = pd.concat(stats, ignore_index=True)
objs["label"] = objs.track.astype(int)
has_pred = set(succ.values()) | {x for v in division.values() for x in v}
daughter_of = {x: m for m, v in division.items() for x in v}
track_of, rows, nid = {}, [], 0
for r in objs.sort_values(["t", "label"]).itertuples():
    key = (int(r.t), int(r.label))
    if key in track_of:
        continue
    nid += 1
    node = key
    parent = track_of[daughter_of[key]] if key in daughter_of else 0
    if key not in has_pred and r.t > lo:
        flags.append(dict(t=int(r.t), kind="appears without predecessor", label=int(r.label), other=0, value=np.nan))
    while True:
        track_of[node] = nid
        if node not in succ:
            break
        node = succ[node]
    if node not in division and node[0] < hi:
        flags.append(dict(t=node[0], kind="ends without successor", label=node[1], other=0, value=np.nan))
    rows.append(dict(track=nid, first=key[0], last=node[0], parent=parent))
lin = pd.DataFrame(rows)
objs["track"] = [track_of[(int(t), int(k))] for t, k in zip(objs.t, objs.label)]
# Founders: the four T12 roots against the four T7 founder nuclei (the same nuclei every arm is anchored to).
tru, _ = cached("truth")
t7 = tru[(tru.t == 7) & tru.founder.between(1, 4)]
roots = objs[(objs.t == lo) & objs.track.isin(lin.track[lin.parent == 0])]
dd = cdist(roots[XYZ].to_numpy(), t7[XYZ].to_numpy())
r, c = linear_sum_assignment(dd)
assert len(r) == len(roots) == len(t7) == 4, (len(roots), len(t7))
root_founder = {int(roots.track.iloc[i]): int(t7.founder.iloc[j]) for i, j in zip(r, c)}
anchor_dist = {root_founder[int(roots.track.iloc[i])]: float(dd[i, j]) for i, j in zip(r, c)}
par = dict(zip(lin.track, lin.parent))


def founder(k):
    while par.get(k):
        k = par[k]
    return root_founder.get(k, 0)


lin["founder"] = lin.track.map(founder)
assert lin.founder.gt(0).sum() >= 0.9 * len(lin), "most gold tracks should descend from a T12 founder"
fl = pd.DataFrame(flags, columns=["t", "kind", "label", "other", "value"])

out = DATA / "cache/gold_tracked"
out.mkdir(parents=True, exist_ok=True)
for t in range(lo, hi + 1):
    m = load(t)
    q = objs[objs.t == t]
    lut = np.zeros(int(m.max()) + 1, dtype=np.uint16)
    lut[q.label.to_numpy(int)] = q.track.to_numpy(int)
    tifffile.imwrite(
        out / f"fused.ome_S0_C0_T{t:04d}_tracked.tif", lut[m], compression="zlib", photometric="minisblack"
    )
objs[COLS].to_parquet(DATA / "cache/gold.parquet")
lin[["track", "first", "last", "parent", "founder"]].to_csv(DATA / "cache/gold_lineage.csv", index=False)
write(fl, "gold_lineage_flags.csv")
write(
    pd.DataFrame(
        [
            dict(
                arm="gold",
                track=k.track,
                parent=k.parent,
                first=k.first,
                last=k.last,
                founder=k.founder,
                root_T7=0,
                open_point=False,
            )
            for k in lin.itertuples()
        ]
    ),
    "gold_trees.csv",
)
write(
    pd.DataFrame(
        [dict(arm="gold", truth_track=0, founder=f, arm_track=k, matched=True) for k, f in root_founder.items()]
    ),
    "gold_founder_anchors.csv",
)
n_div = int((lin.parent > 0).sum() // 2)
expected = sum(len(v) for v in divs.values())
summary = dict(
    first=lo,
    last=hi,
    objects=len(objs),
    tracks=len(lin),
    divisions=n_div,
    gold_divisions=expected,
    **{f"flag: {k}": int(v) for k, v in fl.kind.value_counts().items()},
    **{f"founder {f} T12-T7 distance um": round(v, 2) for f, v in sorted(anchor_dist.items())},
)
write(pd.DataFrame([summary]), "gold_lineage_summary.csv")
print(json.dumps(summary, indent=1))
print(fl.to_string(index=False))

# Display only (panel e, never scored): continue the gold tree after the last gold frame with the BFS denoised
# tracking, the arm the gold masks were painted from. Each gold nucleus alive at the last gold frame is matched to a
# BFS denoised nucleus there (centroid within MATCH_UM); that BFS track's frames after it, and its descendants, are
# drawn as the gold track's continuation in the gold founder's colour. Ids of the borrowed tracks are offset.
OFFSET = 10_000_000
bf, bl = cached("bfs_dn")
bkids = {}
for r in bl.itertuples():
    bkids.setdefault(int(r.parent), []).append(int(r.track))
bspan = bl.set_index("track")
ends = lin[lin["last"] == hi]
pairs = match_frame(objs[(objs.t == hi) & objs.track.isin(ends.track)], bf[bf.t == hi])
disp = lin.copy()
disp["source"] = "gold"
extra = []
for g, k, _ in pairs:
    disp.loc[disp.track == g, "last"] = max(hi, int(bspan.loc[k, "last"]))
    fd = int(lin.loc[lin.track == g, "founder"].iloc[0])
    stack = [(c, g) for c in bkids.get(k, [])]
    while stack:
        c, p = stack.pop()
        extra.append(dict(track=OFFSET + c, first=int(bspan.loc[c, "first"]), last=int(bspan.loc[c, "last"]), parent=p, founder=fd, source="bfs_dn"))
        stack += [(cc, OFFSET + c) for cc in bkids.get(c, [])]
disp = pd.concat([disp, pd.DataFrame(extra)], ignore_index=True)
write(
    pd.DataFrame(
        [dict(arm="gold", track=k.track, parent=k.parent, first=k.first, last=k.last, founder=k.founder, root_T7=0, open_point=False, source=k.source) for k in disp.itertuples()]
    ),
    "gold_trees_display.csv",
)
print(f"display tree: {len(pairs)}/{len(ends)} gold nuclei at T{hi} continued with BFS denoised, {len(extra)} borrowed tracks")
