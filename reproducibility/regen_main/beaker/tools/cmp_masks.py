"""Compare a Beaker run's TIFF outputs with a local run's, pair by pair.

    python cmp_masks.py images <A> <B> [--strip PREFIX]     # every *.tif under A paired by relative path with B
    python cmp_masks.py labels <A> <B> [--strip PREFIX]     # label masks: counts, IoU>0.5 matches, Dice
    python cmp_masks.py tracked <A> <B> [--strip PREFIX]    # tracked masks: per-frame ids, same-id IoU
    python cmp_masks.py pair <a.tif> <b.tif>                 # one label-mask pair (labels metrics)

A and B may be folders or single files. --strip removes PREFIX from B's file names before pairing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile


def pairs(a: Path, b: Path, strip: str):
    if a.is_file():
        return [(a.name, a, b)], [], []
    fa = {str(p.relative_to(a)): p for p in a.rglob("*.tif")}
    fb = {"/".join(c[len(strip):] if strip and c.startswith(strip) else c for c in p.relative_to(b).parts): p
          for p in b.rglob("*.tif")}
    common = sorted(set(fa) & set(fb))
    return [(k, fa[k], fb[k]) for k in common], sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))


def label_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """Object counts, one-to-one IoU>0.5 matches both ways, foreground Dice, identical-voxel fraction, and the voxels
    whose owner changed once B's labels are renamed to their matched A label (a pure renumbering counts 0).
    Counting is done with bincount over compacted label ids (O(voxels), no sort of the volume)."""
    x = x.ravel()
    y = y.ravel()
    differing = int(np.count_nonzero(x != y))
    sz_x_full = np.bincount(x.astype(np.intp, copy=False))
    sz_y_full = np.bincount(y.astype(np.intp, copy=False))
    ix = np.flatnonzero(sz_x_full)
    iy = np.flatnonzero(sz_y_full)
    if ix.size == 0 or ix[0] != 0:
        ix = np.concatenate([[0], ix])
    if iy.size == 0 or iy[0] != 0:
        iy = np.concatenate([[0], iy])
    nx, ny = len(ix) - 1, len(iy) - 1
    # compact ids: 0 stays 0
    cmap_x = np.zeros(len(sz_x_full), dtype=np.intp)
    cmap_x[ix] = np.arange(len(ix))
    cmap_y = np.zeros(len(sz_y_full), dtype=np.intp)
    cmap_y[iy] = np.arange(len(iy))
    sz_x = sz_x_full[ix]
    sz_y = sz_y_full[iy]
    fx_n, fy_n = int(sz_x[1:].sum()), int(sz_y[1:].sum())
    both = (x > 0) & (y > 0)
    inter_fg = int(np.count_nonzero(both))
    dice = 2 * inter_fg / max(fx_n + fy_n, 1)
    cx_b = cmap_x[x[both]]
    cy_b = cmap_y[y[both]]
    if len(ix) * len(iy) <= 2**27:
        cnt = np.bincount(cx_b * len(iy) + cy_b, minlength=len(ix) * len(iy))
        k = np.flatnonzero(cnt)
        inter = cnt[k]
    else:
        k, inter = np.unique(cx_b * len(iy) + cy_b, return_counts=True)
    ka, kb = k // len(iy), k % len(iy)
    iou = inter / (sz_x[ka] + sz_y[kb] - inter)
    m = iou > 0.5  # an object can have at most one partner above 0.5, so this is a one-to-one matching
    matched = int(m.sum())
    lut_full = np.full(len(sz_y_full), -1, dtype=np.int64)
    lut_full[iy[kb[m]]] = ix[ka[m]]
    lut_full[0] = 0
    owner_changed = int(np.count_nonzero(x != lut_full[y]))
    renumbered = int(np.count_nonzero(ix[ka[m]] != iy[kb[m]]))
    return {
        "n_a": nx,
        "n_b": ny,
        "matched": matched,
        "a_matched_frac": matched / max(nx, 1),
        "b_matched_frac": matched / max(ny, 1),
        "mean_matched_iou": float(iou[m].mean()) if matched else float("nan"),
        "min_matched_iou": float(iou[m].min()) if matched else float("nan"),
        "fg_dice": dice,
        "voxels": x.size,
        "differing_voxels": differing,
        "owner_changed_voxels": owner_changed,
        "renumbered_objects": renumbered,
    }


def same_id_iou(x: np.ndarray, y: np.ndarray):
    """For tracked masks (ids are track ids): id sets and the IoU of each id present in both."""
    ids_x = set(np.unique(x).tolist()) - {0}
    ids_y = set(np.unique(y).tolist()) - {0}
    out = []
    xs, ys = x.ravel(), y.ravel()
    common = sorted(ids_x & ids_y)
    if common:
        lut = np.zeros(int(max(xs.max(), ys.max())) + 1, dtype=bool)
        lut[common] = True
        sel = lut[xs] | lut[ys]
        xa, ya = xs[sel], ys[sel]
        for i in common:
            a, b = xa == i, ya == i
            out.append((i, np.count_nonzero(a & b) / np.count_nonzero(a | b)))
    return ids_x, ids_y, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("images", "labels", "tracked", "pair"))
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--strip", default="")
    a = ap.parse_args()
    if a.mode == "pair":
        s = label_stats(tifffile.imread(a.a), tifffile.imread(a.b))
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
        return 0
    ps, only_a, only_b = pairs(a.a, a.b, a.strip)
    print(f"# {a.mode}: A={a.a} B={a.b}: {len(ps)} pairs, {len(only_a)} only in A, {len(only_b)} only in B")
    for x in only_a[:5]:
        print("  only A:", x)
    for x in only_b[:5]:
        print("  only B:", x)
    tot_vox = tot_diff = n_ident = 0
    maxdiff = 0
    agg = {"n_a": 0, "n_b": 0, "matched": 0, "inter": 0}
    low = []
    same_count = same_ids = 0
    for k, pa, pb in ps:
        x, y = tifffile.imread(pa), tifffile.imread(pb)
        if x.shape != y.shape:
            print(f"  {k}: SHAPE {x.shape} vs {y.shape}")
            continue
        d = int(np.count_nonzero(x != y))
        tot_vox += x.size
        tot_diff += d
        n_ident += d == 0
        if a.mode == "images":
            md = int(np.abs(x.astype(np.int64) - y.astype(np.int64)).max()) if d else 0
            maxdiff = max(maxdiff, md)
            print(f"  {k}: differing voxels {d} of {x.size}, max |diff| {md}")
        elif a.mode == "labels":
            s = label_stats(x, y)
            for f in ("n_a", "n_b", "matched"):
                agg[f] += s[f]
            print(
                f"  {k}: objects {s['n_a']} vs {s['n_b']}, IoU>0.5 matched {s['matched']} "
                f"({s['a_matched_frac']:.4f} of A, {s['b_matched_frac']:.4f} of B), mean matched IoU "
                f"{s['mean_matched_iou']:.4f}, fg Dice {s['fg_dice']:.5f}, differing voxels {d} ({d / x.size:.2e}), "
                f"owner-changed voxels {s['owner_changed_voxels']}, renumbered objects {s['renumbered_objects']}"
            )
        else:
            ix, iy, ious = same_id_iou(x, y)
            same_count += len(ix) == len(iy)
            same_ids += ix == iy
            low += [(Path(k).name, i, round(float(v), 4)) for i, v in ious if v < 0.99]
            mn = min((v for _, v in ious), default=float("nan"))
            print(f"  {k}: ids {len(ix)} vs {len(iy)}, same set {ix == iy}, lowest same-id IoU {mn:.4f}, diff vox {d}")
    print(
        f"TOTAL {a.mode}: {n_ident}/{len(ps)} files identical, differing voxels {tot_diff:,} of {tot_vox:,} "
        f"({tot_diff / max(tot_vox, 1):.2e})" + (f", max |diff| {maxdiff}" if a.mode == "images" else "")
    )
    if a.mode == "labels":
        print(
            f"TOTAL objects {agg['n_a']} vs {agg['n_b']}, IoU>0.5 matched {agg['matched']} "
            f"({agg['matched'] / max(agg['n_a'], 1):.4f} of A, {agg['matched'] / max(agg['n_b'], 1):.4f} of B)"
        )
    if a.mode == "tracked":
        print(
            f"TOTAL tracked: same object count in {same_count}/{len(ps)} frames, same id set in {same_ids}/{len(ps)}; "
            f"same-id IoU < 0.99: {len(low)}, lowest {min((v for *_, v in low), default='n/a')}; {low[:8]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
