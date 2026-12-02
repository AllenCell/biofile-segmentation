"""Detection and segmentation of every arm's tracked output against the hand-painted gold masks (v8, option 1).

Gold masks: complete for T12-T262 (GOLD_MASK_FRAMES), one label per nucleus. Each arm is scored on the masks its
tracking wrote (BFS: tracked/*_tracked.tif; HOCT: its CTC RES masks), the objects it hands to lineage analysis.
Detection: centroid matching at MATCH_UM, one-to-one, objects of at least MIN_VOL_UM3 on both sides, as the
curated-lineage scorer does. SEG: the Cell Tracking Challenge measure -- a gold object is matched by the predicted
object holding more than half of it, scores the Jaccard index of the pair (0 when unmatched), averaged over gold
objects. Gold mask label ids came from the tracker, so they are used per frame only, never as a linking reference.
"""

import sys, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.core import *

lo, hi = GOLD_MASK_FRAMES
VOXEL_UM3 = float(np.prod(SCALE_UM))
gold_files = {t: GOLD_MASKS / f"fused.ome_S0_C0_T{t:04d}_cp_masks.tif" for t in range(lo, hi + 1)}
assert all(p.exists() for p in gold_files.values()), "gold masks missing"
write(
    pd.DataFrame(
        [dict(t=t, file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for t, p in gold_files.items()]
    ),
    "gold_mask_inputs.csv",
)


def arm_mask_paths(arm):
    if arm.startswith("bfs"):
        d = trk_dir(arm)
        return {t: d / f"fused.ome_S0_C0_T{t:04d}_tracked.tif" for t in range(lo, hi + 1)}
    fmap = {
        int(a[1:]): int(b[1:])
        for a, b in (line.split() for line in (arm_dir(arm) / "frame_map.txt").read_text().splitlines() if line.strip())
    }
    by_t = {fmap[int(p.stem[4:])]: p for p in (arm_dir(arm) / "RES").glob("mask*.tif")}
    return {t: by_t[t] for t in range(lo, hi + 1)}


def objects(m):
    ids, counts = np.unique(m[m > 0], return_counts=True)
    keep = ids[counts * VOXEL_UM3 >= MIN_VOL_UM3]
    return keep, dict(zip(ids.tolist(), counts.tolist()))


def score(arm, t, path):
    g = tifffile.imread(gold_files[t])
    p = tifffile.imread(path)
    assert g.shape == p.shape, (arm, t, g.shape, p.shape)
    gs, ps = mask_stats(gold_files[t], t), mask_stats(path, t)
    gs, ps = (
        gs[gs.volume_um3 >= MIN_VOL_UM3].reset_index(drop=True),
        ps[ps.volume_um3 >= MIN_VOL_UM3].reset_index(drop=True),
    )
    tp = len(assign_points(gs[XYZ], ps[XYZ]))
    fp, fn = len(ps) - tp, len(gs) - tp
    gold_ids, gold_size = objects(g)
    _, pred_size = objects(p)
    inside = g > 0
    keys, overlap = np.unique(g[inside].astype(np.int64) * 65536 + p[inside], return_counts=True)
    pairs = np.stack([keys // 65536, keys % 65536])
    best = {}
    for (gi, pi), n in zip(pairs.T.tolist(), overlap.tolist()):
        if pi and n > 0.5 * gold_size[gi]:
            best[gi] = n / (gold_size[gi] + pred_size[pi] - n)
    jaccard = [best.get(int(k), 0.0) for k in gold_ids]
    return dict(
        arm=arm,
        t=t,
        n_gold=len(gs),
        n_pred=len(ps),
        tp=tp,
        fp=fp,
        fn=fn,
        **prf(tp, fp, fn),
        seg_sum=float(np.sum(jaccard)),
        seg_n=len(jaccard),
        seg=float(np.mean(jaccard)) if jaccard else np.nan,
    )


rows = []
for arm in ARMS:
    paths = arm_mask_paths(arm)
    with ThreadPoolExecutor(6) as ex:
        rows += list(ex.map(lambda t: score(arm, t, paths[t]), range(lo, hi + 1)))
    print(arm, "scored", flush=True)
pf = pd.DataFrame(rows).sort_values(["arm", "t"])
write(pf, "goldmask_per_frame.csv")
summary = []
for arm, q in pf.groupby("arm", sort=False):
    tp, fp, fn = q[["tp", "fp", "fn"]].sum()
    summary.append(
        dict(
            arm=arm,
            first=lo,
            last=hi,
            frames=len(q),
            n_gold=int(q.n_gold.sum()),
            tp=int(tp),
            fp=int(fp),
            fn=int(fn),
            **prf(tp, fp, fn),
            seg=q.seg_sum.sum() / q.seg_n.sum(),
        )
    )
su = pd.DataFrame(summary).set_index("arm").loc[ARMS].reset_index()
write(su, "goldmask_summary.csv")
print(su.to_string(index=False))
