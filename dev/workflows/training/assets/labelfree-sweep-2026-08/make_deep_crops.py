#!/usr/bin/env python3
"""Crops of DEEP objects (z > 80 um) with FL-gold and label-free outlines overlaid.

Checks whether the accuracy roll-off past 80 um is a real model failure or an evaluation artefact.
Each row is one gold object: the FL target it was drawn from, and the label-free prediction
Cellpose actually segmented. Gold outline in GREEN, label-free prediction outline in MAGENTA.

    python3 deep_crops.py [stem] [--zmin-um 80] [--n 8]
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

ROOT = pathlib.Path("/mnt/f/no_batch_norm_trainingset")
RUN = ROOT / "loss_sweep_2026-08-24/training/n_l1gb_nogate"
FLSRC = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
VOXEL_Z_UM = 0.5
GOLD_CH = "C1"  # nuclei; C0 is the membrane channel (fg-IoU 0.34 vs 0.80)

GOLD_COLOR, PRED_COLOR = "#00e676", "#ff00ff"


def norm(a: np.ndarray) -> np.ndarray:
    """Percentile stretch for display only."""
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 1.0), np.percentile(a, 99.5)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def outline(mask2d: np.ndarray) -> np.ndarray:
    """Single-object boundary, as a boolean image."""
    return mask2d & ~ndi.binary_erosion(mask2d, iterations=1, border_value=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", nargs="?", default="004_3500008811_20260623_B2_4_S0")
    ap.add_argument("--zmin-um", type=float, default=80.0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--pad", type=int, default=45)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).with_name("deep-object-crops.png"))
    a = ap.parse_args()

    gold = tifffile.imread(ROOT / f"segmented/{FLSRC}_3d_flows/{a.stem}/{a.stem}_{GOLD_CH}_T0001_cp_masks.tif")
    pred = tifffile.imread(RUN / "predictions" / f"{a.stem}_T0001_pred_nuclei_masks.tif")
    fl = tifffile.imread(ROOT / f"preprocessed/{FLSRC}/{a.stem}/{a.stem}_{GOLD_CH}_T0001.tif")
    lf = tifffile.imread(RUN / "predictions" / f"{a.stem}_T0001_pred_nuclei.tif")
    assert gold.shape == pred.shape == fl.shape == lf.shape, (gold.shape, pred.shape, fl.shape, lf.shape)

    labels = np.unique(gold)
    labels = labels[labels > 0]
    zc = ndi.center_of_mass(gold > 0, gold, labels)
    deep = [(int(lb), c[0]) for lb, c in zip(labels, zc, strict=True) if c[0] * VOXEL_Z_UM >= a.zmin_um]
    deep.sort(key=lambda t: t[1])
    print(f"{a.stem}: {len(labels)} gold objects, {len(deep)} deeper than {a.zmin_um} um")
    if not deep:
        return 1

    # Best-overlapping prediction per deep gold object, and its IoU.
    rows = []
    for lb, z in deep:
        m = gold == lb
        cand, counts = np.unique(pred[m], return_counts=True)
        keep = cand > 0
        if keep.any():
            best = int(cand[keep][np.argmax(counts[keep])])
            inter = int(counts[keep].max())
            iou = inter / float(m.sum() + (pred == best).sum() - inter)
        else:
            best, iou = 0, 0.0
        rows.append({"label": lb, "z_um": z * VOXEL_Z_UM, "pred": best, "iou": iou})

    matched = [r for r in rows if r["iou"] >= 0.5]
    print(f"  matched at IoU>=0.5: {len(matched)}/{len(rows)} = {len(matched) / len(rows):.1%}")
    print(
        f"  IoU: min {min(r['iou'] for r in rows):.3f}  median "
        f"{sorted(r['iou'] for r in rows)[len(rows) // 2]:.3f}  max {max(r['iou'] for r in rows):.3f}"
    )

    # Show the worst cases -- if the roll-off is real, these are genuine misses.
    rows.sort(key=lambda r: r["iou"])
    show = rows[: a.n]
    fig, axes = plt.subplots(len(show), 2, figsize=(7.2, 3.5 * len(show)))
    if len(show) == 1:
        axes = axes[None, :]
    for i, r in enumerate(show):
        m3 = gold == r["label"]
        zi = int(round(ndi.center_of_mass(m3)[0]))
        ys, xs = np.where(m3[zi]) if m3[zi].any() else np.where(m3.any(0))
        y0, y1 = max(0, ys.min() - a.pad), min(gold.shape[1], ys.max() + a.pad + 1)
        x0, x1 = max(0, xs.min() - a.pad), min(gold.shape[2], xs.max() + a.pad + 1)
        g2 = m3[zi, y0:y1, x0:x1]
        p2 = (pred[zi, y0:y1, x0:x1] == r["pred"]) if r["pred"] else np.zeros_like(g2)
        for j, (img, name) in enumerate(
            ((fl, "FL target (gold drawn from this)"), (lf, "label-free prediction (Cellpose ran on this)"))
        ):
            ax = axes[i, j]
            ax.imshow(norm(img[zi, y0:y1, x0:x1]), cmap="gray", interpolation="nearest")
            go, po = outline(g2), outline(p2)
            ov = np.zeros((*g2.shape, 4))
            ov[go] = matplotlib.colors.to_rgba(GOLD_COLOR)
            ax.imshow(ov, interpolation="nearest")
            if po.any():
                ov2 = np.zeros((*g2.shape, 4))
                ov2[po] = matplotlib.colors.to_rgba(PRED_COLOR)
                ax.imshow(ov2, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(
                    f"z={r['z_um']:.0f} µm\nIoU={r['iou']:.2f}{'  MISS' if r['iou'] < 0.5 else ''}", fontsize=8
                )
    fig.legend(
        handles=[
            mpatches.Patch(color=GOLD_COLOR, label="FL gold outline"),
            mpatches.Patch(color=PRED_COLOR, label="label-free prediction outline"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(f"Deepest objects, worst IoU first — {a.stem}\nz > {a.zmin_um:.0f} µm", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(a.out, dpi=125)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
