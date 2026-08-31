#!/usr/bin/env python
"""Depth diagnostics: object volume conservation and intensity falloff vs z.

Two questions the AP curves cannot answer:

*Volume conservation* -- does a segmentation keep an object's SIZE as it gets
deeper? Attenuation makes deep objects dimmer, and a model that still detects
them may still under-segment them. Plotting predicted volume as a percentage of
the matched ground-truth volume against depth shows that directly: a flat 100%
line means size is preserved, a downward slope means objects shrink with depth
even when they are found. Detection accuracy can look fine while this degrades.

*Intensity falloff* -- the mechanism. Mean object intensity against depth shows
the raw attenuation profile and how far the preprocessing corrects it.

Both are computed per ground-truth object and binned by z-centroid in
micrometres, for every (arm, condition) so raw and preprocessed sit on one axis.

Usage::

    python scripts/plot_depth_diagnostics.py \\
        --arm "high=/path/eval_high|/path/project_high" \\
        --arm "low=/path/eval_low|/path/project_low" \\
        --model cpsam --out-dir /path/figures [--max-stacks 6]
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import statistics
import sys
from pathlib import Path

_CONDITION_DIR = {
    "raw": "preprocessed/Raw_Crop",
    "preprocessed": "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
_GT_DIR = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
_STYLE = {"preprocessed": "-", "raw": "--"}
_MARKER = {"high": "o", "low": "^"}


def estimate_background(gt, image, stride: int = 7) -> float:
    """Median intensity of voxels belonging to no object, in THIS image.

    The pedestal has to be measured, not assumed. Raw frames here sit on a
    constant 103 counts while the object signal is 24 counts at the surface
    falling to 7 at depth, so a hardcoded 100 leaves a 3-count floor -- about
    43% of the remaining signal in the deepest bins. That floor does not
    attenuate, so it props the raw curve up at exactly the depths the figure is
    about. Preprocessed frames measure 0 here, black-reference subtraction
    having already removed theirs, so the same code is correct for both.

    Subsampled: this is a median over a background that is flat by construction,
    and reading every voxel of a 500 M-voxel volume to refine it is wasted work.
    """
    import numpy as np

    flat_gt = gt.ravel()[::stride]
    flat_img = image.ravel()[::stride]
    bg = flat_img[flat_gt == 0]
    return float(np.median(bg)) if bg.size else 0.0


def object_stats(gt, pred, image, voxel_z_um: float, stack: str = "", offset: float = 0.0):
    """Per-GT-object depth, volume, matched predicted volume and mean intensity.

    Matching is by best IoU, the same rule the AP uses, so "matched" here means
    the same objects the accuracy curves count.
    """
    import numpy as np

    gl, gc = np.unique(gt[gt > 0], return_counts=True)
    pl, pc = np.unique(pred[pred > 0], return_counts=True)
    gsz = dict(zip(gl.tolist(), gc.tolist(), strict=True))
    psz = dict(zip(pl.tolist(), pc.tolist(), strict=True))

    # Best-IoU partner for each GT label, from the joint histogram.
    # Shift width from the actual label range, not a fixed 20 bits: a volume with
    # more than ~1e6 objects would silently collide and mis-pair every object.
    shift = max(int(pred.max()), 1).bit_length()
    # Select first, then pack: building the packed array over the whole volume
    # allocates an int64 copy of it (~2 GB for a 305x894x1020 stack) when only the
    # voxels labelled in BOTH masks contribute to the histogram.
    both = (gt > 0) & (pred > 0)
    joint = (gt[both].astype(np.int64) << shift) | pred[both].astype(np.int64)
    vals, cnts = np.unique(joint, return_counts=True)
    mask_bits = (1 << shift) - 1
    best: dict[int, tuple[float, int]] = collections.defaultdict(lambda: (0.0, 0))
    for val, cnt in zip(vals.tolist(), cnts.tolist(), strict=True):
        gi, pi = val >> shift, val & mask_bits
        if gi in gsz and pi in psz:
            iou = cnt / (gsz[gi] + psz[pi] - cnt)
            if iou > best[gi][0]:
                best[gi] = (iou, pi)

    # z-centroid and mean intensity per GT object, accumulated by label.
    # The z coordinate is derived from the flat index of the FOREGROUND voxels
    # only: materialising a per-voxel z array over the whole volume cost ~2.2 GB
    # on a 305x894x1020 stack, for a few percent of it that is actually labelled.
    flat = gt.ravel()
    sel = flat > 0
    labels = flat[sel]
    n_lab = int(gt.max()) + 1
    voxels_per_plane = int(np.prod(gt.shape[1:]))
    z_of_sel = (np.flatnonzero(sel) // voxels_per_plane).astype(np.float64)
    counts = np.bincount(labels, minlength=n_lab).astype(np.float64)
    z_sum = np.bincount(labels, weights=z_of_sel, minlength=n_lab)
    # Camera offset: raw frames carry a constant pedestal that does NOT attenuate
    # with depth, so leaving it in flattens the intensity-vs-depth ratio and makes
    # raw look like it preserves signal better than the corrected data. The
    # preprocessed condition has already had it removed by black-reference
    # subtraction, so the offset applies to raw only.
    i_sum = np.bincount(
        labels,
        weights=np.clip(image.ravel()[sel].astype(np.float64) - offset, 0.0, None),
        minlength=n_lab,
    )

    rows = []
    for lab in gl.tolist():
        iou, pi = best.get(lab, (0.0, 0))
        n = counts[lab]
        rows.append(
            {
                "stack": stack,
                "gt_label": int(lab),
                "z_um": float(z_sum[lab] / n) * voxel_z_um,
                "gt_volume": gsz[lab],
                "pred_volume": psz.get(pi, 0) if iou >= 0.5 else None,
                "intensity": float(i_sum[lab] / n),
            }
        )
    return rows


def normalise_per_stack(rows, key: str, out_key: str, z_ref_um: float) -> None:
    """Express ``key`` relative to the shallowest cells OF THE SAME position.

    Raw and preprocessed intensities live on completely different scales (the
    correction rescales them), and brightness also varies position to position,
    so absolute curves cannot be read against each other. Dividing each object by
    the median of its OWN stack's cells above ``z_ref_um`` removes both, leaving
    only the shape of the depth dependence -- which is the thing being compared.

    Objects in a stack with no shallow reference are dropped rather than
    normalised against something arbitrary.
    """
    by_stack: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows:
        if r["z_um"] <= z_ref_um and r.get(key) is not None:
            by_stack[r["stack"]].append(float(r[key]))
    ref = {k: statistics.median(v) for k, v in by_stack.items() if v}
    for r in rows:
        base = ref.get(r["stack"])
        r[out_key] = (float(r[key]) / base) if (base and r.get(key) is not None and base > 0) else None


def draw_n_bars(ax, bin_totals: dict) -> None:
    """Objects per bin as faint background bars, as the CNR figures do.

    Without it a bin of 30 objects reads as confidently as one of 1200, and the
    deep bins -- where these curves bend most -- are the sparse ones.
    """
    if not bin_totals:
        return
    xs = sorted(bin_totals)
    ax2 = ax.twinx()
    width = ((xs[-1] - xs[0]) / max(1, len(xs)) * 0.85) if len(xs) > 1 else 1.0
    ax2.bar(xs, [bin_totals[x] for x in xs], width=width or 1.0, color="0.88", zorder=0)
    ax2.set_ylabel("n (objects per bin)", fontsize=8, color="0.55")
    ax2.tick_params(labelsize=7, colors="0.55")
    ax2.set_zorder(0)
    ax.set_zorder(1)
    ax.patch.set_visible(False)


def binned(rows, key, n_bins=10, min_n=30, agg="median"):
    """Aggregate ``key`` per depth bin, with counts; bins below ``min_n`` dropped.

    ``agg`` matters: a RATE encoded as 0/100 per object must be averaged, not
    medianed -- the median of a binary series is 100 whenever more than half the
    objects are found and 0 otherwise, which reported a detection rate of 100%
    for a condition that was actually missing most of its cells at depth.
    """
    vals = [(r["z_um"], r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return [], [], []
    zs = [z for z, _ in vals]
    lo, hi = min(zs), max(zs)
    if hi <= lo:
        return [], [], []
    width = (hi - lo) / n_bins
    buckets: dict[int, list[float]] = collections.defaultdict(list)
    for z, v in vals:
        buckets[min(int((z - lo) / width), n_bins - 1)].append(v)
    xs, ys, ns = [], [], []
    for b in sorted(buckets):
        if len(buckets[b]) < min_n:
            continue
        xs.append(lo + (b + 0.5) * width)
        ys.append(statistics.mean(buckets[b]) if agg == "mean" else statistics.median(buckets[b]))
        ns.append(len(buckets[b]))
    return xs, ys, ns


def object_loss_by_depth(rows_raw, rows_pre, n_bins=10, min_n=30):
    """Percentage of preprocessed-detected objects that raw FAILS to detect, by depth.

    Paired on the ground-truth object, so both conditions are scored against the
    same cells -- this is a like-for-like detection loss, not two independent
    rates differenced. Bins where preprocessed itself finds fewer than ``min_n``
    are dropped, since a percentage of a handful is noise.
    """
    pre = {(r["stack"], r["gt_label"]): r for r in rows_pre}
    paired = []
    for r in rows_raw:
        p = pre.get((r["stack"], r["gt_label"]))
        if p is None:
            continue
        paired.append((p["z_um"], p["pred_volume"] is not None, r["pred_volume"] is not None))
    if not paired:
        return [], [], []
    zs = [z for z, _, _ in paired]
    lo, hi = min(zs), max(zs)
    if hi <= lo:
        return [], [], []
    width = (hi - lo) / n_bins
    buckets: dict[int, list[tuple[bool, bool]]] = collections.defaultdict(list)
    for z, dp, dr in paired:
        buckets[min(int((z - lo) / width), n_bins - 1)].append((dp, dr))
    xs, ys, ns = [], [], []
    for b in sorted(buckets):
        got_pre = [x for x in buckets[b] if x[0]]
        if len(got_pre) < min_n:
            continue
        lost = sum(1 for _, dr in got_pre if not dr)
        xs.append(lo + (b + 0.5) * width)
        ys.append(100.0 * lost / len(got_pre))
        ns.append(len(got_pre))
    return xs, ys, ns


def parse_arm(spec: str) -> tuple[str, str, str]:
    """Split ``label=EVAL_ROOT|PROJECT_ROOT`` into its three parts.

    "|" rather than ":" because a Windows drive letter contains a colon:
    partitioning ``F:\\eval:F:\\project`` on ":" yielded an eval root of "F",
    which is not a directory, so every stack silently went missing and the run
    produced empty figures instead of an error. ":" is still accepted for POSIX
    paths, and a root that is not a directory is now a hard failure.
    """
    label, _, roots = spec.partition("=")
    eval_root, _, project = roots.partition("|") if "|" in roots else roots.partition(":")
    for name, root in (("eval root", eval_root), ("project root", project)):
        if not root or not Path(root).is_dir():
            raise SystemExit(
                f"--arm {label!r}: {name} {root!r} is not a directory. "
                f'Expected "label=EVAL_ROOT|PROJECT_ROOT" (use "|" for Windows paths).'
            )
    return label, eval_root, project


def shared_stacks(
    eval_root: Path,
    models: list[str],
    max_stacks: int,
    mask_suffix: str = "_C0_T0001_cp_masks.tif",
) -> list[str]:
    """Stems evaluated in EVERY condition, so comparisons are like-for-like.

    An in-progress run finishes different numbers of stacks per condition, and
    taking each condition's own first N silently compares raw on one set of
    positions against preprocessed on another -- which also breaks any per-object
    pairing between them.
    """
    sets = []
    for cond in _CONDITION_DIR:
        for model in models:
            d = eval_root / cond / f"model_{model}" / "eval_masks"
            sets.append({p.name[: -len(mask_suffix)] for p in d.glob(f"*{mask_suffix}")} if d.is_dir() else set())
    common = set.intersection(*sets) if sets else set()
    ordered = sorted(common)
    return ordered if max_stacks <= 0 else ordered[:max_stacks]


def _collect_stack(job):
    """Per-object rows for ONE stack, across every model. Runs in a worker process.

    Runs in a thread-pool worker: the volumes are ~0.5-1 GB each and reading them
    is the entire cost of these figures, so stacks are read in parallel rather
    than one at a time. TIFF decode releases the GIL, which is what makes threads
    effective here.
    """
    import numpy as np
    import tifffile

    (eval_root, project, models, cond, stem, voxel_z_um, offset, mask_suffix, image_suffix) = job
    eval_root, project = Path(eval_root), Path(project)
    # sorted: glob order is filesystem-dependent, so [0] could pick a different
    # file on a different machine or after the directory is rewritten.
    gt_files = sorted(glob.glob(str(project / _GT_DIR / stem / f"*{mask_suffix}")))
    img_files = sorted(glob.glob(str(project / _CONDITION_DIR[cond] / stem / f"*{image_suffix}")))
    if not gt_files or not img_files:
        return []
    gt = tifffile.imread(gt_files[0])
    image = np.asarray(tifffile.imread(img_files[0]))
    # offset < 0 means "measure it"; a caller can still pin a value explicitly.
    bg = estimate_background(gt, image) if offset < 0 else offset
    rows = []
    for model in models:
        p = eval_root / cond / f"model_{model}" / "eval_masks" / f"{stem}{mask_suffix}"
        if not p.exists():
            continue
        pred = tifffile.imread(str(p))
        if gt.shape != pred.shape or gt.shape != image.shape:
            print(f"    skipping {stem}/{model}: shape mismatch", flush=True)
            continue
        for r in object_stats(gt, pred, image, voxel_z_um, stack=stem, offset=bg):
            # Pair per (stack, model, label): a GT cell is a different
            # datapoint for each model, and must pair with ITS own raw run.
            r["stack"] = f"{stem}|{model}"
            r["model"] = model
            rows.append(r)
    return rows


def collect(
    eval_root: Path,
    project: Path,
    models: list[str],
    cond: str,
    stems: list[str],
    voxel_z_um: float,
    offset: float = 0.0,
    mask_suffix: str = "_C0_T0001_cp_masks.tif",
    image_suffix: str = "_C0_T0001.tif",
    jobs: int = 1,
):
    """Per-object rows for one (arm, condition), pooled over ``models``.

    Ground truth and the intensity image are read ONCE per stack and reused for
    every model's prediction -- these are ~0.5-1 GB volumes, and re-reading them
    per model was the dominant cost.

    Stacks are independent, so with ``jobs > 1`` they are read and reduced in
    parallel; only the small per-object dictionaries come back to the parent.
    """
    work = [
        (str(eval_root), str(project), models, cond, stem, voxel_z_um, offset, mask_suffix, image_suffix)
        for stem in stems
    ]
    if jobs > 1 and len(work) > 1:
        # Threads, not processes: the cost here is TIFF decode, which releases the
        # GIL in imagecodecs, so threads get the parallelism without pickling the
        # work items or holding a second copy of every volume. Processes also fall
        # over under Windows spawn, which is what these scripts run on.
        from concurrent.futures import ThreadPoolExecutor

        rows = []
        with ThreadPoolExecutor(max_workers=min(jobs, len(work))) as ex:
            for out in ex.map(_collect_stack, work):
                rows.extend(out)
        return rows
    rows = []
    for job in work:
        rows.extend(_collect_stack(job))
    return rows


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help='"label=EVAL_ROOT|PROJECT_ROOT"')
    ap.add_argument("--models", default="cpsam", help="comma-separated; objects are pooled across them")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-stacks", type=int, default=0, help="0 = every stack present in all conditions/models")
    ap.add_argument("--voxel-z-um", type=float, default=0.5)
    ap.add_argument(
        "--jobs",
        type=int,
        default=min(12, (os.cpu_count() or 2)),
        help="stacks read in parallel; reading the ~0.5-1 GB volumes is the entire cost here",
    )
    ap.add_argument(
        "--mask-suffix",
        default="_C0_T0001_cp_masks.tif",
        help="suffix of the mask files; the channel differs per compartment "
        "(cell/CAAX uses _C0_, nuclei/H2B uses _C1_)",
    )
    ap.add_argument("--image-suffix", default="_C0_T0001.tif", help="suffix of the intensity image files")
    ap.add_argument("--min-bin-n", type=int, default=30)
    ap.add_argument(
        "--camera-offset",
        type=float,
        default=-1.0,
        help="pedestal subtracted before normalising; negative (default) measures it per stack and "
        "condition from non-object voxels, which is what makes the deep bins honest -- the pedestal "
        "does not attenuate, so a wrong constant props the raw curve up exactly where it matters",
    )
    ap.add_argument(
        "--z-ref-um",
        type=float,
        default=15.0,
        help="objects shallower than this define each position's reference (the 'cells at 0 um')",
    )
    args = ap.parse_args(argv)

    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict[tuple[str, str], list] = {}
    for spec in args.arm:
        label, eval_root, project = parse_arm(spec)
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        stems = shared_stacks(Path(eval_root), models, args.max_stacks, args.mask_suffix)
        print(f"  {label}: {len(stems)} stack(s) present in every condition and model", flush=True)
        for cond in _CONDITION_DIR:
            rows = collect(
                Path(eval_root),
                Path(project),
                models,
                cond,
                stems,
                args.voxel_z_um,
                offset=args.camera_offset,
                mask_suffix=args.mask_suffix,
                image_suffix=args.image_suffix,
                jobs=args.jobs,
            )
            if rows:
                data[(label, cond)] = rows
                print(f"  {label}/{cond}: {len(rows)} objects", flush=True)

    if not data:
        print("no data collected", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for rows in data.values():
        # Detection rate as its own series, so every condition appears as a curve
        # like the other figures. object_loss below collapses raw-vs-preprocessed
        # into one number per power, which answers a different question and
        # cannot show a single condition's behaviour on its own.
        normalise_per_stack(rows, "intensity", "rel_intensity", args.z_ref_um)
        normalise_per_stack(rows, "pred_volume", "rel_pred_volume", args.z_ref_um)

    for key, ylabel, title, pct in (
        ("rel_volume", "predicted volume (% of GT)", "Volume conservation vs depth", True),
        ("rel_intensity", "intensity / shallow cells of same position", "Relative intensity vs depth", False),
        (
            "rel_pred_volume",
            "predicted volume / shallow cells of same position",
            "Relative object volume vs depth",
            False,
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        rows_out = []
        bin_totals: dict = {}
        for (arm, cond), rows in sorted(data.items()):
            if pct:
                for r in rows:
                    r["rel_volume"] = (
                        100.0 * r["pred_volume"] / r["gt_volume"] if r["pred_volume"] and r["gt_volume"] else None
                    )
            xs, ys, ns = binned(rows, key, min_n=args.min_bin_n)
            if not xs:
                continue
            ax.plot(
                xs,
                ys,
                color=f"C{sorted({a for a, _ in data}).index(arm)}",
                linestyle=_STYLE[cond],
                marker=_MARKER.get(arm, "o"),
                ms=4,
                label=f"{arm} / {cond}",
            )
            rows_out += [
                {"arm": arm, "condition": cond, "z_um": x, "value": y, "n": n}
                for x, y, n in zip(xs, ys, ns, strict=True)
            ]
            for x, n in zip(xs, ns, strict=True):
                bin_totals[x] = bin_totals.get(x, 0) + n
        if pct:
            ax.axhline(100.0, color="0.6", lw=1, ls=":", zorder=0)
            ax.set_ylim(0, 140)
        elif key.startswith("rel_"):
            # Normalised to 1.0 at the shallow reference, so the axis is shared
            # across conditions and a flat line means "no depth dependence".
            ax.axhline(1.0, color="0.6", lw=1, ls=":", zorder=0)
            ax.set_ylim(0, 1.4)
        ax.set_xlabel("object z-centroid (um)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nsolid = preprocessed, dashed = raw; circle = high power, triangle = low")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2, handlelength=3.2)
        # Before tight_layout: draw_n_bars adds a twin axis with its own label, and
        # laying the figure out first leaves that label clipped.
        draw_n_bars(ax, bin_totals)
        fig.tight_layout()
        out = out_dir / f"{key}_vs_zcentroid.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)

        # One panel per model: pooling hides which fine-tuned model holds up
        # best with depth, which is one of the things this comparison is for.
        models_seen = sorted({r.get("model", "") for rows in data.values() for r in rows} - {""})
        if len(models_seen) > 1:
            fig2, axes = plt.subplots(1, len(models_seen), figsize=(4.2 * len(models_seen), 4.2), sharey=True)
            for axm, mdl in zip(np.atleast_1d(axes), models_seen, strict=True):
                totals: dict = {}
                for (arm, cond), rows in sorted(data.items()):
                    sub = [r for r in rows if r.get("model") == mdl]
                    xs, ys, ns = binned(sub, key, min_n=args.min_bin_n)
                    if not xs:
                        continue
                    axm.plot(
                        xs,
                        ys,
                        color=f"C{sorted({a for a, _ in data}).index(arm)}",
                        linestyle=_STYLE[cond],
                        marker=_MARKER.get(arm, "o"),
                        ms=3,
                        label=f"{arm}/{cond}",
                    )
                    for x, n in zip(xs, ns, strict=True):
                        totals[x] = totals.get(x, 0) + n
                draw_n_bars(axm, totals)
                axm.set_title(mdl, fontsize=10)
                axm.set_xlabel("z-centroid (um)")
                axm.grid(alpha=0.3)
                if pct:
                    axm.set_ylim(0, 140)
                elif key.startswith("rel_"):
                    axm.set_ylim(0, 1.4)
            np.atleast_1d(axes)[0].set_ylabel(ylabel)
            np.atleast_1d(axes)[-1].legend(fontsize=6, handlelength=3.0)
            fig2.suptitle(f"{title} - per model", fontsize=11)
            fig2.tight_layout()
            out2 = out_dir / f"{key}_vs_zcentroid_per_model.png"
            fig2.savefig(out2, dpi=150)
            plt.close(fig2)
            written.append(out2)
        with out.with_suffix(".csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["arm", "condition", "z_um", "value", "n"])
            w.writeheader()
            w.writerows(rows_out)
        written.append(out)

    # Absolute intensity needs two scales: raw sits at a few hundred counts and
    # preprocessed at several thousand, so on one axis raw is a flat line on the
    # floor and its shape -- the thing being compared -- is unreadable.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax_raw = ax.twinx()
    for (arm, cond), rows in sorted(data.items()):
        xs, ys, ns = binned(rows, "intensity", min_n=args.min_bin_n)
        if not xs:
            continue
        target = ax if cond == "preprocessed" else ax_raw
        target.plot(
            xs,
            ys,
            color=f"C{sorted({a for a, _ in data}).index(arm)}",
            linestyle=_STYLE[cond],
            marker=_MARKER.get(arm, "o"),
            ms=4,
            label=f"{arm}/{cond}",
        )
    ax.set_xlabel("object z-centroid (um)")
    ax.set_ylabel("preprocessed intensity (solid, left)")
    ax_raw.set_ylabel("raw intensity (dashed, right)")
    ax.set_title("Object intensity vs depth (absolute, separate scales)")
    ax.grid(alpha=0.3)
    handles = ax.get_legend_handles_labels()[0] + ax_raw.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax_raw.get_legend_handles_labels()[1]
    ax.legend(handles, labels, fontsize=7, ncol=2, handlelength=3.0)
    fig.tight_layout()
    out = out_dir / "intensity_vs_zcentroid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    written.append(out)

    # Detection loss of raw relative to preprocessed, per arm.
    # Per-condition miss rate: every (power, condition) as its own curve, so each
    # can be read on its own rather than only as a ratio against preprocessed.
    fig, ax = plt.subplots(figsize=(8, 5))
    miss_rows = []
    miss_totals: dict = {}
    for (arm, cond), rows in sorted(data.items()):
        for r in rows:
            r["missed"] = 0.0 if r["pred_volume"] is not None else 100.0
        xs, ys, ns = binned(rows, "missed", min_n=args.min_bin_n, agg="mean")
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            color=f"C{sorted({a for a, _ in data}).index(arm)}",
            linestyle=_STYLE[cond],
            marker=_MARKER.get(arm, "o"),
            ms=4,
            label=f"{arm}/{cond}",
        )
        miss_rows += [
            {"arm": arm, "condition": cond, "z_um": x, "value": y, "n": n} for x, y, n in zip(xs, ys, ns, strict=True)
        ]
        for x, n in zip(xs, ns, strict=True):
            miss_totals[x] = miss_totals.get(x, 0) + n
    draw_n_bars(ax, miss_totals)
    ax.set_xlabel("object z-centroid (um)")
    ax.set_ylabel("% of GT objects missed")
    ax.set_title(
        "Objects missed vs depth, by condition\nsolid = preprocessed, dashed = raw; circle = high, triangle = low"
    )
    ax.set_ylim(0, 100)
    ax.set_yticks(list(range(0, 101, 10)))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, handlelength=3.0)
    fig.tight_layout()
    out = out_dir / "object_loss_vs_zcentroid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "condition", "z_um", "value", "n"])
        w.writeheader()
        w.writerows(miss_rows)
    written.append(out)

    # The paired statistic, kept separately: of the cells PREPROCESSED found,
    # what share did raw miss? One curve per power by construction.
    fig, ax = plt.subplots(figsize=(8, 5))
    loss_rows = []
    for arm in sorted({a for a, _ in data}):
        if (arm, "raw") not in data or (arm, "preprocessed") not in data:
            continue
        xs, ys, ns = object_loss_by_depth(data[(arm, "raw")], data[(arm, "preprocessed")], min_n=args.min_bin_n)
        if not xs:
            continue
        ax.plot(xs, ys, marker=_MARKER.get(arm, "o"), ms=5, label=f"{arm} laser power")
        loss_rows += [
            {"arm": arm, "condition": "raw_vs_preprocessed", "z_um": x, "value": y, "n": n}
            for x, y, n in zip(xs, ys, ns, strict=True)
        ]
    ax.set_xlabel("object z-centroid (um)")
    ax.set_ylabel("% of preprocessed-detected objects missed by raw")
    ax.set_title("Object detection loss in raw vs preprocessed, by depth\n(paired on the same ground-truth cells)")
    ax.set_ylim(0, 100)
    ax.set_yticks(list(range(0, 101, 10)))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = out_dir / "object_loss_paired_vs_zcentroid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "condition", "z_um", "value", "n"])
        w.writeheader()
        w.writerows(loss_rows)
    written.append(out)

    for p in written:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
