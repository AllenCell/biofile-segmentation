#!/usr/bin/env python3
"""Regenerate the figures on the label-free fine-tune pages from the run outputs.

Reads only what a finished arm already writes -- accuracy_vs_iou.csv, accuracy_vs_zcentroid.csv,
training_report.json -- so the plots cannot drift from the published tables.

    python3 make_figures.py [--sweep DIR] [--stack-curve CSV] [--out DIR]

Defaults point at the 2026-08 sweep and the 2026-08-27 stack-count study.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SWEEP = pathlib.Path("/mnt/f/no_batch_norm_trainingset/loss_sweep_2026-08-24/training")
STACK_CURVE = pathlib.Path("/home/derekt/lf_sweep/stack_study/stack_curve.csv")
OUT = pathlib.Path(__file__).parent

NUC_BEST = "n_l1gb_nogate"
DEEP_STEM = "002_3500008807_20260616_B2-2_S0"  # supplies 90% of the >80um objects
FLSRC = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
VOXEL_Z_UM = 0.5
CELL_BEST = "c_l1gbdice_tilegate"
RESCORE = [
    ("95.0", "c_rescore_p950"),
    ("97.0", "c_rescore_p970"),
    ("98.0", "c_rescore_p980"),
    ("99.0", "c_rescore_p990"),
    ("99.5", "c_rescore_p995"),
    ("99.9", "c_rescore_p999"),
    ("99.99", "c_rescore_p9999"),
]

NUC, CELL, SCRATCH = "#1f77b4", "#d62728", "#7f7f7f"
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read_ap(run: pathlib.Path) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    with (run / "accuracy_vs_iou.csv").open() as fh:
        for r in csv.DictReader(fh):
            xs.append(float(r["iou_threshold"]))
            ys.append(float(r["average_precision"]))
    return xs, ys


def read_depth(run: pathlib.Path) -> tuple[list[float], list[float], list[int]]:
    z, iou, n = [], [], []
    p = run / "accuracy_vs_zcentroid.csv"
    if not p.exists():
        return z, iou, n
    with p.open() as fh:
        for r in csv.DictReader(fh):
            z.append(float(r["bin_center"]))
            iou.append(float(r["mean_iou"]))
            n.append(int(r["n"]))
    return z, iou, n


def fig_ap_curves(sweep: pathlib.Path, out: pathlib.Path) -> None:
    """AP across IoU thresholds -- where the two compartments actually differ."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for run, color, label in ((NUC_BEST, NUC, f"nuclei — {NUC_BEST}"), (CELL_BEST, CELL, f"cell — {CELL_BEST}")):
        d = sweep / run
        if not (d / "accuracy_vs_iou.csv").exists():
            continue
        xs, ys = read_ap(d)
        ax.plot(xs, ys, "-o", ms=3.5, color=color, label=label)
        for t in (0.5, 0.75):
            if t in xs:
                v = ys[xs.index(t)]
                ax.annotate(f"{v:.3f}", (t, v), textcoords="offset points", xytext=(4, 5), fontsize=8, color=color)
    ax.axvline(0.5, ls=":", lw=0.8, c="0.6")
    ax.axvline(0.75, ls=":", lw=0.8, c="0.6")
    ax.set(xlabel="IoU threshold", ylabel="average precision", title="Best run per compartment: AP vs IoU threshold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "ap-vs-iou-best.png")
    plt.close(fig)


def fig_convergence(sweep: pathlib.Path, out: pathlib.Path) -> None:
    """Train/test loss for the best nuclei arm, with the plateau epoch the checkpoint came from."""
    r = json.loads((sweep / NUC_BEST / "training_report.json").read_text())
    tr, te = r.get("train_losses") or [], r.get("test_losses") or []
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(range(1, len(tr) + 1), tr, lw=1.4, color=NUC, label="train")
    ep = [i + 1 for i, v in enumerate(te) if v == v]  # drop the NaN (skipped-eval) epochs
    ax.plot(ep, [te[i - 1] for i in ep], lw=1.4, color=CELL, label="held-out test")
    if r.get("plateau_epoch"):
        ax.axvline(r["plateau_epoch"], ls="--", lw=1, c="0.4")
        ax.annotate(
            f"best test loss @ epoch {r['plateau_epoch']}\n(this is the saved checkpoint)",
            (r["plateau_epoch"], max(tr)),
            textcoords="offset points",
            xytext=(-116, -6),
            fontsize=8,
        )
    ax.set(xlabel="epoch", ylabel="loss", title=f"Convergence — {NUC_BEST} ({r.get('n_stacks')} stacks)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence-nuclei-best.png")
    plt.close(fig)


def fig_whitepoint(sweep: pathlib.Path, out: pathlib.Path) -> None:
    """The cell white-point sweep: an inverted U that peaks at 97, not at the shipped 99."""
    xs, ap75, ap50 = [], [], []
    for label, run in RESCORE:
        p = sweep / run / "accuracy_vs_iou.csv"
        if not p.exists():
            continue
        t, a = read_ap(sweep / run)
        xs.append(label)
        ap75.append(a[t.index(0.75)] if 0.75 in t else float("nan"))
        ap50.append(a[t.index(0.5)] if 0.5 in t else float("nan"))
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(xs, ap75, "-o", ms=4, color=CELL, label="AP@0.75 (boundary fidelity)")
    ax.plot(xs, ap50, "-s", ms=4, color=NUC, label="AP@0.5 (detection)")
    best = ap75.index(max(ap75))
    ax.annotate(
        f"peak {xs[best]}", (best, ap75[best]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=CELL
    )
    ax.set(
        xlabel="--seg-eval-out-max-percentile",
        ylabel="average precision",
        title="Cell: re-scoring the white point (no retraining)",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "whitepoint-cell.png")
    plt.close(fig)


def fig_stack_curve(curve: pathlib.Path, out: pathlib.Path) -> None:
    """How AP@0.75 responds to training-stack count at a matched crop budget."""
    if not curve.exists():
        return
    rows = list(csv.DictReader(curve.open()))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for mode, color, mark in (("finetune", NUC, "o"), ("scratch", SCRATCH, "s")):
        pts = sorted((int(r["N"]), float(r["ap75"])) for r in rows if r["mode"] == mode)
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], f"-{mark}", ms=5, color=color, label=mode)
        for n, v in pts:
            ax.annotate(f"{v:.3f}", (n, v), textcoords="offset points", xytext=(5, 4), fontsize=7.5, color=color)
    ax.axvline(16, ls="--", lw=1, c="0.5")
    ax.annotate("knee ≈ 16 stacks\n(94% of N=200)", (16, 0.15), fontsize=8, color="0.35")
    ax.set(
        xscale="log",
        xlabel="training stacks (log scale)",
        ylabel="AP@0.75",
        title="Stack count at a matched ~100k-crop budget",
    )
    ax.set_xticks([4, 16, 64, 200])
    ax.set_xticklabels(["4", "16", "64", "200"])
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stack-count-curve.png")
    plt.close(fig)


def depth_bins(run: pathlib.Path) -> list[dict]:
    """Per-depth accuracy and MATCHED-only IoU, binned the way seg-eval bins.

    `accuracy_vs_zcentroid.csv` ships an accuracy column (fraction of objects matched -- the same
    quantity the FL validation figures plot) and a mean_iou column that averages over UNMATCHED
    objects too, scoring them 0. That second column therefore falls as detection fails and reads
    as boundary collapse when it is nothing of the kind: on the best nuclei arm it drops
    0.78 -> 0.22 across depth while matched-only IoU only goes 0.82 -> 0.56. Detection and
    delineation are different failures and are kept apart here.

    The depth axis comes from `accuracy_vs_zcentroid.csv`, which is already in micrometres. The
    per-object table has a `z_centroid_um` column but ships it EMPTY -- seg-eval derives it in
    memory (`z_centroid * voxel_z_um`) and never writes it back -- so the matched-only IoU is
    binned on the raw `z_centroid` slice index instead, with the same bin count, and the two are
    joined by position. The per-bin counts are asserted equal so a binning mismatch fails here
    rather than silently mislabelling the axis.
    """
    obj_p, pub_p = run / "volumetric_object_eval.csv", run / "accuracy_vs_zcentroid.csv"
    if not obj_p.exists() or not pub_p.exists():
        return []
    with pub_p.open() as fh:
        pub = [
            {"z": float(r["bin_center"]), "n": int(r["n"]), "accuracy": float(r["accuracy"])}
            for r in csv.DictReader(fh)
        ]
    objs = []
    with obj_p.open() as fh:
        for r in csv.DictReader(fh):
            try:
                z, iou = float(r["z_centroid"]), float(r["best_iou"])
            except (KeyError, ValueError):
                continue
            objs.append((z, iou, str(r.get("matched", "")).lower() == "true"))
    if not objs or not pub:
        return []

    zs = [o[0] for o in objs]
    lo, hi = min(zs), max(zs)
    width = (hi - lo) / len(pub) or 1.0
    out = []
    for b, row in enumerate(pub):
        left = lo + b * width
        last = b == len(pub) - 1
        sel = [o for o in objs if left <= o[0] < left + width or (last and o[0] == hi)]
        if len(sel) != row["n"]:  # binning drifted -- do not plot a mislabelled axis
            raise SystemExit(
                f"{run.name}: depth bin {b} holds {len(sel)} objects but "
                f"accuracy_vs_zcentroid.csv reports {row['n']}; binning no longer agrees"
            )
        matched = [o[1] for o in sel if o[2]]
        out.append(
            {
                "z": row["z"],
                "n": row["n"],
                "accuracy": row["accuracy"],
                "iou_matched": sum(matched) / len(matched) if matched else float("nan"),
            }
        )
    return out


def fig_depth(sweep: pathlib.Path, out: pathlib.Path) -> None:
    """Detection and delineation against depth, plotted the way the FL validation figures are."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), sharex=True)
    drew = False
    for run, color, label in ((NUC_BEST, NUC, f"nuclei — {NUC_BEST}"), (CELL_BEST, CELL, f"cell — {CELL_BEST}")):
        bins = depth_bins(sweep / run)
        if not bins:
            continue
        drew = True
        z = [b["z"] for b in bins]
        if run == NUC_BEST:  # object density, once, as context for the thin deep bins
            bg = ax.twinx()
            bg.bar(z, [b["n"] for b in bins], width=(z[1] - z[0]) * 0.85 if len(z) > 1 else 8, color="0.85", zorder=0)
            bg.set_ylabel("n objects per bin (nuclei)", color="0.55", fontsize=8)
            bg.tick_params(axis="y", colors="0.55", labelsize=7)
            bg.set_zorder(0)
            ax.set_zorder(1)
            ax.patch.set_visible(False)
        ax.plot(z, [b["accuracy"] for b in bins], "-o", ms=4, color=color, label=label, zorder=3)
        ax2.plot(z, [b["iou_matched"] for b in bins], "-o", ms=4, color=color, label=label)
    if not drew:
        plt.close(fig)
        return
    ax.set(
        xlabel="object z-centroid (µm)",
        ylabel="accuracy (fraction matched @ IoU 0.5)",
        ylim=(0, 1.02),
        title="Detection vs depth",
    )
    ax2.set(
        xlabel="object z-centroid (µm)",
        ylabel="mean IoU, matched objects only",
        ylim=(0, 1.02),
        title="Delineation vs depth (matched only)",
    )
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Depth splits into two different failures", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "iou-vs-depth.png")
    plt.close(fig)


def fig_volume_vs_depth(sweep: pathlib.Path, out: pathlib.Path, stem: str = DEEP_STEM) -> None:
    """Volume conservation vs depth, computed the way the CAAX FL diagnostics compute it.

    Matches `plot_depth_diagnostics.py` from the fluorescence validation so the two are readable
    against each other: the ratio is PER MATCHED OBJECT (predicted volume over its own gold
    object's volume, only where IoU >= 0.5 -- the same rule AP uses), binned by z-centroid and
    reduced with a median, with objects-per-bin drawn as background bars.

    The CAAX figure asks whether raw imaging shrinks the objects it still detects, and its curve
    falls. Here the same construction RISES, because it is the FL-derived reference that shrinks
    with depth while the label-free prediction holds its size -- so a correctly sized prediction
    is scored against a fragment.
    """
    import numpy as np
    import tifffile

    root = pathlib.Path("/mnt/f/no_batch_norm_trainingset")
    gp = root / f"segmented/{FLSRC}_3d_flows/{stem}/{stem}_C1_T0001_cp_masks.tif"
    pp = sweep / NUC_BEST / "predictions" / f"{stem}_T0001_pred_nuclei_masks.tif"
    if not gp.exists() or not pp.exists():
        return
    gold = tifffile.imread(gp).astype(np.int64)
    pred = tifffile.imread(pp).astype(np.int64)

    sel = gold > 0
    g_sel, p_sel = gold[sel], pred[sel]
    n_g, n_p = int(gold.max()) + 1, int(pred.max()) + 1
    g_size = np.bincount(gold.ravel(), minlength=n_g)
    p_size = np.bincount(pred.ravel(), minlength=n_p)

    # Best-overlapping prediction per gold object, via one pass over a packed (gold, pred) key.
    pack = g_sel * n_p + p_sel
    cnt = np.bincount(pack)
    nz = np.nonzero(cnt)[0]
    best_iou = np.zeros(n_g)
    best_pred = np.zeros(n_g, dtype=np.int64)
    for key in nz:
        gi, pi = divmod(int(key), n_p)
        if pi == 0 or gi == 0:
            continue
        inter = int(cnt[key])
        iou = inter / float(g_size[gi] + p_size[pi] - inter)
        if iou > best_iou[gi]:
            best_iou[gi], best_pred[gi] = iou, pi

    # z-centroid per gold object: z index of every selected voxel, without a full-volume z array.
    zc = np.nonzero(sel)[0]
    z_sum = np.bincount(g_sel, weights=zc, minlength=n_g)
    g_cnt = np.bincount(g_sel, minlength=n_g)

    rows = []
    for gi in range(1, n_g):
        if g_cnt[gi] == 0 or best_iou[gi] < 0.5:   # matched only, same rule AP uses
            continue
        rows.append((z_sum[gi] / g_cnt[gi] * VOXEL_Z_UM, p_size[best_pred[gi]] / g_size[gi]))
    if not rows:
        return

    zs = np.array([r[0] for r in rows])
    rt = np.array([r[1] for r in rows])
    edges = np.arange(0, 141, 20)
    xs, med, ns = [], [], []
    for lo in edges[:-1]:
        m = (zs >= lo) & (zs < lo + 20)
        if m.sum() < 5:
            continue
        xs.append(lo + 10)
        med.append(100 * float(np.median(rt[m])))
        ns.append(int(m.sum()))

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    bg = ax.twinx()
    bg.bar(xs, ns, width=17, color="0.88", zorder=0)
    bg.set_ylabel("n (matched objects per bin)", fontsize=8, color="0.55")
    bg.tick_params(axis="y", colors="0.55", labelsize=7)
    bg.set_zorder(0)
    ax.set_zorder(1)
    ax.patch.set_visible(False)
    ax.plot(xs, med, "-o", ms=5, color=NUC, zorder=3, label="label-free prediction / FL gold")
    ax.axhline(100, ls=":", lw=0.9, c="0.5")
    ax.axvline(80, ls="--", lw=1, c="0.6")
    ax.annotate("gold begins to fragment", (82, min(med) + 6), fontsize=8, color="0.35")
    ax.set(xlabel="object z-centroid (µm)", ylabel="predicted volume (% of matched gold object)",
           title="Volume conservation vs depth (matched objects)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "volume-vs-depth.png")
    plt.close(fig)


CROP_CURVE = pathlib.Path("/home/derekt/lf_sweep/stack_study/crop_curve.csv")


def fig_crop_curve(curve: pathlib.Path, out: pathlib.Path) -> None:
    """AP against crops seen at FIXED N=64 -- the crop axis, measured cleanly.

    One 68-epoch run snapshotted every ~103k crops and scored at each point, so retention and
    stack count are identical across the whole curve. The final point is the only one whose
    cosine schedule completed; the snapshots sit mid-anneal and therefore read slightly low.
    """
    if not curve.exists():
        return
    import csv as _csv

    rows = sorted((int(r["crops"]), float(r["ap50"]), float(r["ap75"]), float(r["mAP"]))
                  for r in _csv.DictReader(curve.open()))
    x = [r[0] / 1000 for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for idx, (lbl, col, mk) in ((1, ("AP@0.5", NUC, "o")), (2, ("AP@0.75", CELL, "s")), (3, ("mAP 0.5:0.9", "#2ca02c", "^"))):
        ax.plot(x, [r[idx] for r in rows], f"-{mk}", ms=4.5, color=col, label=lbl)
    ax.axvline(618, ls="--", lw=1, c="0.5")
    ax.annotate("knee ≈ 600k crops\n(best test loss @ 563k)", (630, 0.30), fontsize=8, color="0.35")
    ax.set(xlabel="crops seen (thousands)", ylabel="average precision",
           title="Crop budget at fixed N=64 stacks", ylim=(0.25, 0.62))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "crop-budget-curve.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=pathlib.Path, default=SWEEP)
    ap.add_argument("--stack-curve", type=pathlib.Path, default=STACK_CURVE)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_ap_curves(a.sweep, a.out)
    fig_convergence(a.sweep, a.out)
    fig_whitepoint(a.sweep, a.out)
    fig_stack_curve(a.stack_curve, a.out)
    fig_crop_curve(CROP_CURVE, a.out)
    fig_depth(a.sweep, a.out)
    fig_volume_vs_depth(a.sweep, a.out)
    for p in sorted(a.out.glob("*.png")):
        print(f"  wrote {p.name} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
