"""Segmentation decomposition for fig5_from_raw_v2's extra lineage events (see fig5_seg_engine_test.sh).

Mask sets, all raw Cellpose masks except the two tracked references:
  M    published masks the published trackers ran on (testing/ruleE_bridgefix_merged: old engine + 4b8f01e6,
       published denoise, then the rule-E + bridge-fix merge; v2 applies the same merge inside segmentation)
  V    fig5_from_raw_v2 (v2 engine + cf593eaf4, v2 denoise)
  Tp   v2 engine + cf593eaf4 on the PUBLISHED denoise   -> V vs Tp isolates the denoise, Tp vs M the segmentation
  Tc   v2 engine + cf593eaf4 on v2's own denoise        -> control, must equal V
Each event site is an object of a tracked mask (v2 or published track id); every mask set is read at its voxels.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "common"))
import repro_settings  # noqa: E402

# the published masks, read from their sha256-identical archive copy
PUB_MASKS = repro_settings.to_vast("/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/testing/ruleE_bridgefix_merged")
UM = 0.14499219272808386
UM3 = UM**3
S = Path(__file__).resolve().parent / "segtest"
SC = "stitched_with_metadata_S0"
V2 = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_v2")
SEGDIR = f"segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/{SC}"
PUB_TRK = Path(f"/mnt/d/BFS_tracking_figure/exp/pr777_lattice/{SC}")
V2_TRK = V2 / f"tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/{SC}"
SETS = {
    "M": lambda t: PUB_MASKS / f"{SC}_C1_T{t:04d}_cp_masks.tif",
    "V": lambda t: V2 / SEGDIR / f"{SC}_C1_T{t:04d}_cp_masks.tif",
    "Tp": lambda t: S / "pub" / SEGDIR / f"{SC}_C1_T{t:04d}_cp_masks.tif",
    "Tc": lambda t: S / "ctl" / SEGDIR / f"{SC}_C1_T{t:04d}_cp_masks.tif",
    "v2trk": lambda t: V2_TRK / f"{SC}_C1_T{t:04d}_tracked.tif",
    "pubtrk": lambda t: PUB_TRK / f"{SC}_C1_T{t:04d}_tracked.tif",
}
FRAMES = [120, 155, 156, 159, 160, 175, 209, 210, 289]
PAIRS = [("Tc", "V"), ("Tp", "V"), ("Tp", "M"), ("V", "M")]

pub_tracks = {int(k): v for k, v in json.load(open(PUB_TRK / "tracking_data.json"))["tracks"].items() if v}


def first(tid):
    return min(pub_tracks[tid], key=lambda d: int(d["timepoint"]))


def pub_children(tid):
    return sorted({int(c) for d in pub_tracks[tid] for c in (d.get("children_ids") or []) if c})


EVENTS = [
    (120, "v2trk", 164, "v2 false division 110->163,164: 1-frame daughter 164 (v2 only)"),
    (120, "v2trk", 163, "v2 daughter 163"),
    (120, "pubtrk", 165, "published continuation child 165 (gone in v2)"),
    (155, "pubtrk", int(first(207)["parent_id"]), "parent of published continuation 207, last frame"),
    (156, "pubtrk", 207, "published continuation child 207 (gone in v2)"),
    (159, "pubtrk", int(first(216)["parent_id"]), "parent of published continuation 216, last frame"),
    (160, "pubtrk", 216, "published continuation child 216 (gone in v2)"),
    (175, "v2trk", 246, "v2 1-frame object 246: start + end (v2 only)"),
    (209, "v2trk", 319, "v2 bead 319, the frame before it becomes a mother"),
    (209, "pubtrk", 136, "published 136, the frame before it divides"),
    (210, "v2trk", 334, "v2 fragment daughter 334 of bead 319 (v2 only)"),
    (210, "v2trk", 336, "v2 parentless start 336 (v2 only)"),
    *[(210, "pubtrk", c, f"published daughter {c} of 136") for c in pub_children(136)],
    (289, "v2trk", 465, "v2 small object 465 start (v2 and r2372, not win236)"),
]


def load(name, t):
    p = SETS[name](t)
    return tifffile.imread(p) if p.is_file() else None


def match(a, b):
    """Per-label volumes and every overlapping (a, b) pair with its IoU."""
    fg = (a != 0) | (b != 0)
    code = (a[fg].astype(np.uint64) << np.uint64(32)) | b[fg].astype(np.uint64)
    u, c = np.unique(code, return_counts=True)
    la, lb = (u >> np.uint64(32)).astype(np.int64), (u & np.uint64(0xFFFFFFFF)).astype(np.int64)
    va = pd.Series(c, index=la).groupby(level=0).sum().drop(0, errors="ignore")
    vb = pd.Series(c, index=lb).groupby(level=0).sum().drop(0, errors="ignore")
    k = (la > 0) & (lb > 0)
    pr = pd.DataFrame({"a": la[k], "b": lb[k], "inter": c[k]})
    pr["iou"] = pr.inter / (va.loc[pr.a].values + vb.loc[pr.b].values - pr.inter)
    return va, vb, pr


def centroid(m, lab, sl):
    z, y, x = np.nonzero(m[sl] == lab)
    return tuple(int(round((v.mean() + s.start) * UM)) for v, s in zip((z, y, x), sl))


def unmatched(m, vols, best, sls):
    rows = []
    for lab in vols.index:
        if best.get(lab, 0) < 0.5:
            rows.append(
                f"{lab}({vols[lab] * UM3:.0f}um3 @{centroid(m, lab, sls[lab - 1])} bestIoU {best.get(lab, 0):.2f})"
            )
    return rows


best_iou = {}
for t in FRAMES:
    vol = {n: load(n, t) for n in SETS}
    print(
        f"\n=== T{t:04d}  objects: "
        + ", ".join(f"{n} {len(np.unique(v)) - 1}" for n, v in vol.items() if v is not None)
    )
    sls = {n: ndimage.find_objects(v) for n, v in vol.items() if v is not None and n in ("M", "V", "Tp", "Tc")}
    counts = {n: np.bincount(v.ravel()) for n, v in vol.items() if v is not None}
    for x, y in PAIRS:
        if vol[x] is None or vol[y] is None:
            continue
        va, vb, pr = match(vol[x], vol[y])
        ident = int(((pr.inter.values == va.loc[pr.a].values) & (pr.inter.values == vb.loc[pr.b].values)).sum())
        ba, bb = pr.groupby("a").iou.max(), pr.groupby("b").iou.max()
        best_iou[(t, x, y)], best_iou[(t, y, x)] = ba, bb
        same = bool(np.array_equal(vol[x], vol[y]))
        print(
            f"  {x} vs {y}: voxel-identical {same}; identical objects {ident}; "
            f"IoU>=0.9 {int((ba >= 0.9).sum())}/{len(va)}, >=0.5 {int((ba >= 0.5).sum())}/{len(va)}; "
            f"changed fg voxels {1 - pr.inter[pr.iou > 0].sum() / max(va.sum(), vb.sum()):.4f}"
        )
        if not same:
            ua, ub = unmatched(vol[x], va, ba, sls[x]), unmatched(vol[y], vb, bb, sls[y])
            if ua:
                print(f"    only in {x}: " + "; ".join(ua))
            if ub:
                print(f"    only in {y}: " + "; ".join(ub))
    for et, ref, lab, what in EVENTS:
        if et != t or vol[ref] is None:
            continue
        site = vol[ref] == lab
        n = int(site.sum())
        if not n:
            print(f"  -- {what}: {ref} label {lab} not in T{t:04d}")
            continue
        sl = ndimage.find_objects(site.astype(np.uint8))[0]
        print(f"  -- {what}: {ref} {lab}, {n * UM3:.0f} um3 @{centroid(site.astype(np.uint8), 1, sl)}")
        for name in ("M", "V", "Tp", "Tc", "v2trk", "pubtrk"):
            m = vol[name]
            if m is None:
                continue
            labs, cnt = np.unique(m[site], return_counts=True)
            parts = []
            for lb, cn in sorted(zip(labs, cnt), key=lambda z: -z[1])[:3]:
                if lb == 0:
                    parts.append(f"background {cn / n:.0%}")
                    continue
                vlab = int(counts[name][lb])
                xref = ""
                if name == "Tp":
                    xref = " | best IoU in V {:.2f}, in M {:.2f}".format(
                        best_iou[(t, "Tp", "V")].get(lb, 0), best_iou[(t, "Tp", "M")].get(lb, 0)
                    )
                parts.append(f"{lb} ({vlab * UM3:.0f} um3, covers {cn / n:.0%}, IoU {cn / (n + vlab - cn):.2f}{xref})")
            print(f"     {name:2s}: " + "; ".join(parts))
    del vol
