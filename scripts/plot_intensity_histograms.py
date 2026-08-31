#!/usr/bin/env python
"""Distribution of per-cell signal intensity, per preprocessing stage and depth slab.

CAAX labels the plasma membrane, so most voxels inside a cell mask are interior
carrying no signal: a voxel-level histogram is dominated by that population and
its mode, mean and SD describe cytoplasm rather than membrane. Each cell is
therefore summarised by a high percentile of its own in-mask voxels, and each
slab by the median across its cells -- robust without needing a threshold to
separate interior from membrane, and equally valid for a filled marker such as
H2B, where the percentile simply falls inside a bright nucleus.

Slabs default to 40 um, one attenuation half-depth for 488 nm in this specimen,
so each successive slab is one further halving of illumination and the shift
between them is directly interpretable.

Each stack is normalised by the median in-mask intensity of its OWN bottom slab
before pooling: stacks differ severalfold in brightness, and pooling raw counts
would smear the distribution by that variation rather than by depth. The lower
x axis is therefore labelled in measured counts (relative x the median bottom-slab
reference across stacks) and the upper axis in units of that reference.

Usage::

    python scripts/plot_intensity_histograms.py \\
        --arm "high=/path/project" --out-dir /path/figures
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import statistics
import sys
from pathlib import Path

#: Stages with the camera offset already removed by the acquired black reference.
#: Raw is excluded on purpose: its 103-count pedestal shifts the whole
#: distribution and would dominate a plot about distribution SHAPE.
_CONDITION_DIR = {
    "BR_only": "preprocessed/BROffsetCorrected_Crop",
    "BR_atten": "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop",
    "BR_atten_denoise": "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
_GT_DIR = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"


def slab_values(
    gt, image, voxel_z_um: float, bands, stride: int, percentile: float = 99.0, n_value_bins: int = 4096
):
    """Per-OBJECT signal intensity, grouped by depth slab.

    CAAX labels the membrane, so the voxels inside a cell mask are mostly cell
    interior carrying no signal: the modal peak near zero is the cytoplasm, not a
    detector artefact, and it dominates any voxel-level mean, mode or SD. The
    signal lives in the minority of voxels at the mask boundary.

    Each object is therefore summarised by a high percentile of its own voxels --
    the membrane -- and a slab by the median across its objects. Both are robust
    to the interior population without needing a threshold to separate it, and
    the same statistic is meaningful for a filled marker such as H2B, where the
    percentile simply falls inside a bright interior.

    NOT subsampled: striding would thin exactly the boundary voxels that carry
    the signal. Instead the percentile is computed by accumulation rather than by
    sorting, which is what makes the full-resolution version affordable.
    """
    import numpy as np

    flat_gt = gt.ravel()
    sel = np.flatnonzero(flat_gt)
    if sel.size == 0:
        return {}
    lab_at = flat_gt[sel]
    val_at = flat_im_view(image)[sel]

    # Dense 0..L-1 label index. Cellpose writes 1..L, and in that case the index
    # is just label-1; searchsorted over 105 M voxels cost 1.0 s to rediscover it.
    labels = np.unique(lab_at)
    n_lab = labels.size
    if int(labels[0]) == 1 and int(labels[-1]) == n_lab:
        dense = lab_at.astype(np.int64) - 1
    else:
        dense = np.searchsorted(labels, lab_at)

    # Per-object percentile WITHOUT sorting: bin the values, accumulate a
    # (label x value-bin) histogram with one bincount, and read the percentile
    # off the cumulative counts. Sorting the flattened mask cost 6.3 s of an
    # 8.3 s call on a 483 M-voxel volume, nearly all of it ordering voxels that
    # are not in any mask.
    vmin = float(val_at.min())
    vmax = float(val_at.max())
    if vmax <= vmin:
        per_obj = np.full(n_lab, vmin)
    else:
        # Integer arithmetic: these are uint16 counts, and promoting 105 M of them
        # to float64 to bin them cost 1.2 s against 0.3 s in ints.
        span = max(int(vmax) - int(vmin), 1)
        vbin = (val_at.astype(np.int64) - int(vmin)) * (n_value_bins - 1) // span
        counts = np.bincount(dense * n_value_bins + vbin, minlength=n_lab * n_value_bins)
        counts = counts.reshape(n_lab, n_value_bins)
        cum = np.cumsum(counts, axis=1)
        target = (percentile / 100.0) * cum[:, -1]
        idx = (cum >= target[:, None]).argmax(axis=1)
        per_obj = vmin + idx * ((vmax - vmin) / (n_value_bins - 1))

    # Mean depth per object, also by accumulation.
    plane = int(np.prod(gt.shape[1:]))
    n_vox = np.bincount(dense, minlength=n_lab).astype(np.float64)
    # float32 weights: a plane index needs 24 bits at most, and float64 doubled a
    # 105 M-element temporary for no precision that survives the mean.
    z_sum = np.bincount(dense, weights=(sel // plane).astype(np.float32), minlength=n_lab)
    z_um = (z_sum / n_vox) * voxel_z_um

    slab = np.full(n_lab, -1, dtype=np.int64)
    for b in range(len(bands) - 1):
        slab[(z_um >= bands[b]) & (z_um < bands[b + 1])] = b
    # Labels travel with the values: a class trellis then partitions the objects
    # already measured instead of re-reading the volume once per class.
    return {b: (labels[slab == b], per_obj[slab == b]) for b in range(len(bands) - 1) if (slab == b).any()}


def flat_im_view(image):
    """Flattened image, as a view where possible."""
    return image.reshape(-1)


def normalise_by_bottom_slab(per_stack):
    """Scale every stack by the median of its OWN bottom slab; returns (pooled, refs).

    Stacks differ severalfold in brightness, so pooling counts directly would
    describe that variation rather than the depth dependence being measured. A
    stack with no bottom slab has no reference and is dropped rather than scaled
    against something arbitrary.
    """
    pooled: dict[int, list[float]] = collections.defaultdict(list)
    refs: list[float] = []
    for slabs in per_stack:
        bottom = slabs.get(0)
        if bottom is None or len(bottom[1]) == 0:
            continue
        ref = float(statistics.median(bottom[1].tolist()))
        if ref <= 0:
            continue
        refs.append(ref)
        for b, (_labels, vals) in slabs.items():
            pooled[b].extend(v / ref for v in vals.tolist())
    return pooled, refs


def scene_number(stem: str) -> str:
    """Scene number from a stack stem, e.g. ``..._S12`` -> ``12``.

    Class predictions are keyed by scene number and a scene-local object id, so
    the stem's trailing scene token is what joins them to these measurements.
    """
    token = stem.rsplit("_S", 1)
    return token[1].split("_")[0] if len(token) == 2 and token[1][:1].isdigit() else ""


def filter_by_class(slabs, stem: str, class_lut, wanted: str):
    """Keep only objects whose predicted class matches ``wanted``.

    Stratifying by class matters wherever the label itself changes what the
    intensity means: an H2B nucleus roughly doubles its DNA content through S
    phase and a mitotic figure concentrates it further, so pooling phases
    compares a depth effect against a cell-cycle effect. A membrane marker such
    as CAAX carries no equivalent systematic term, which is why it is the safer
    place to establish the depth result first.
    """
    scene = scene_number(stem)
    out = {}
    for b, (labels, vals) in slabs.items():
        keep = [i for i, lab in enumerate(labels.tolist()) if class_lut.get((scene, int(lab)), "") == wanted]
        if keep:
            out[b] = (labels[keep], vals[keep])
    return out


def slab_stats(vals, edges):
    """Summary of one slab's per-cell signal values.

    ``vals`` holds one number per cell (a high percentile of that cell's in-mask
    voxels), so the signal-free membrane interior has already been excluded
    upstream and these statistics describe cells, not voxels. The median is the
    headline: it is robust to the handful of cells whose percentile lands on a
    bright neighbour or a segmentation error.

    A cell whose percentile is still zero recorded no membrane signal anywhere,
    which is reported separately -- a count of cells lost to attenuation rather
    than a value to average in.
    """
    import numpy as np

    vals = np.asarray(vals)
    n = int(vals.size)
    if n == 0:
        return None
    zero_frac = float((vals <= 0).mean())
    pos = vals[vals > 0]
    if pos.size < 10:
        return {
            "n": n,
            "zero_frac": zero_frac,
            "mode": float("nan"),
            "mean": float("nan"),
            "median": float("nan"),
            "sd": float("nan"),
            "cv": float("nan"),
        }
    counts, _ = np.histogram(pos, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    mean = float(pos.mean())
    sd = float(pos.std())
    return {
        "n": n,
        "zero_frac": zero_frac,
        "mode": float(centres[int(np.argmax(counts))]),
        "mean": mean,
        "median": float(np.median(pos)),
        "sd": sd,
        "cv": (sd / mean) if mean > 0 else float("nan"),
    }


def parse_arm(spec: str) -> tuple[str, str]:
    """Split ``label=PROJECT_ROOT``; "|" tolerated so arm specs match the other scripts."""
    label, _, root = spec.partition("=")
    root = root.partition("|")[2] or root.partition("|")[0]
    if not root or not Path(root).is_dir():
        raise SystemExit(f"--arm {label!r}: project root {root!r} is not a directory.")
    return label, root


def _job(args_tuple):
    import numpy as np
    import tifffile

    project, cond, stem, voxel_z_um, bands, mask_suffix, image_suffix, stride, pct = args_tuple
    project = Path(project)
    g = sorted(glob.glob(str(project / _GT_DIR / stem / f"*{mask_suffix}")))
    f = sorted(glob.glob(str(project / _CONDITION_DIR[cond] / stem / f"*{image_suffix}")))
    if not g or not f:
        return {}
    gt = tifffile.imread(g[0])
    img = np.asarray(tifffile.imread(f[0]))
    if gt.shape != img.shape:
        return {}
    return slab_values(gt, img, voxel_z_um, bands, stride, pct)


def _draw_panel(ax, tax, pooled, ref_counts, bands, colours, args, cond, cls, ci, arm, stats_rows, csv_rows, np, plt):
    """One histogram panel and its statistics table, for one (class, condition)."""
    hi = float(np.percentile(np.asarray(pooled[0]), 99.5)) if len(pooled.get(0, [])) else 2.0
    edges = np.linspace(0, max(hi, 1.5), args.bins + 1)
    for b in sorted(pooled):
        vals = np.asarray(pooled[b])
        ax.hist(
            vals, bins=edges, density=True, histtype="step", linewidth=1.6, color=colours[b],
            label=f"{bands[b]:g}-{bands[b + 1]:g} um  (n={len(vals)} cells)",
        )
        st_ = slab_stats(vals, edges)
        if st_:
            # A cell whose percentile sits at the container ceiling has been
            # clipped: its true value is unknown and at least this.
            st_["sat_frac"] = float((vals * ref_counts >= 65535 * 0.999).mean())
            stats_rows.append(
                {
                    "arm": arm, "condition": cond, "class": cls or "all",
                    "slab_um": f"{bands[b]:g}-{bands[b + 1]:g}", "n_cells": st_["n"],
                    "mode_rel": st_["mode"], "mean_rel": st_["mean"], "median_rel": st_["median"],
                    "sd_rel": st_["sd"], "cv": st_["cv"],
                    "pct_clipped_at_uint16": 100 * st_["sat_frac"],
                    "mean_counts": st_["mean"] * ref_counts, "sd_counts": st_["sd"] * ref_counts,
                    "bottom_slab_reference_counts": ref_counts,
                }
            )
        csv_rows.append(
            {
                "arm": arm, "condition": cond, "class": cls or "all",
                "slab_um": f"{bands[b]:g}-{bands[b + 1]:g}",
                "median_rel": float(np.median(vals)), "median_counts": float(np.median(vals)) * ref_counts,
                "n_cells": int(len(vals)),
            }
        )
    title = cond if not cls else f"{cond}  —  {cls}"
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(
        f"per-object signal, P{args.signal_percentile:g} of in-mask voxels\n"
        "relative to the bottom slab of the SAME stack"
    )
    # The uint16 container ceiling, where it falls inside the plotted range. Only
    # the denoised stage reaches it, and a cell there is clipped, not measured.
    ceiling_rel = 65535.0 / ref_counts
    if edges[0] < ceiling_rel < edges[-1]:
        ax.axvline(ceiling_rel, color="0.35", lw=1.1, ls=(0, (4, 2)))
        ax.text(ceiling_rel, ax.get_ylim()[1] * 0.97, " uint16 ceiling",
                fontsize=7.5, color="0.35", ha="left", va="top", rotation=90)
    if ci == 0:
        ax.set_ylabel("probability density")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, title="depth slab", title_fontsize=8)

    # Counts are the SECONDARY axis and labelled nominal: every stack was
    # normalised by its own reference and this converts with one median, so a
    # cell at 1.27x its stack's 51,468 -- exactly 65,535 -- would otherwise be
    # rendered as 74,756, a value uint16 cannot hold.
    ticks = [t for t in ax.get_xticks() if edges[0] <= t <= edges[-1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    sec = ax.secondary_xaxis("top")
    sec.set_xlabel(
        f"nominal counts (x median stack reference {ref_counts:.0f}; exact only for a stack at the median)",
        fontsize=8,
    )
    sec.set_xticks(ticks)
    sec.set_xticklabels([f"{t * ref_counts:.0f}" for t in ticks])

    tax.axis("off")
    rows = [r for r in stats_rows if r["condition"] == cond and r["class"] == (cls or "all") and r["arm"] == arm]
    if rows:
        tbl = tax.table(
            cellText=[
                [r["slab_um"], f"{r['pct_clipped_at_uint16']:.1f}%", f"{r['mode_rel']:.2f}",
                 f"{r['mean_rel']:.2f}", f"{r['median_rel']:.2f}", f"{r['sd_rel']:.2f}", f"{r['cv']:.2f}"]
                for r in rows
            ],
            colLabels=["slab (um)", "clipped at\nuint16", "mode", "mean", "median", "SD", "CV"],
            loc="upper center", cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1.0, 1.35)
        for (r_, _c), cell in tbl.get_celld().items():
            cell.set_linewidth(0.4)
            if r_ == 0:
                cell.set_text_props(weight="bold")
        tax.set_title("per-cell signal statistics (units of bottom slab); median is the robust one",
                      fontsize=8.5, pad=16)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help='"label=PROJECT_ROOT"')
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--depth-bands", default="0,40,80,120,160", help="slab edges in um; 40 um = one half-depth")
    ap.add_argument("--mask-suffix", default="_C0_T0001_cp_masks.tif")
    ap.add_argument("--image-suffix", default="_C0_T0001.tif")
    ap.add_argument("--voxel-z-um", type=float, default=0.5)
    ap.add_argument("--max-stacks", type=int, default=0)
    ap.add_argument("--stride", type=int, default=11, help="unused for per-object stats; kept for provenance")
    ap.add_argument(
        "--signal-percentile",
        type=float,
        default=99.0,
        help="per-object percentile taken as that cell's signal. CAAX is a membrane marker, so most "
        "in-mask voxels are signal-free interior and a high percentile is what isolates the membrane",
    )
    ap.add_argument("--bins", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument(
        "--class-csv",
        default="",
        help="BFS predictions CSV; when given, statistics are stratified by predicted class so a "
        "depth effect is not compared against a cell-cycle effect (an H2B nucleus doubles its DNA "
        "through S phase). Without it every object is pooled, as before",
    )
    ap.add_argument("--classes", default="", help="comma-separated classes to trellis; default = the most common")
    ap.add_argument("--class-min-confidence", type=float, default=0.0)
    ap.add_argument("--max-classes", type=int, default=3, help="cap on trellis rows")
    args = ap.parse_args(argv)

    bands = [float(b) for b in args.depth_bands.split(",") if b.strip()]
    if len(bands) < 2 or any(b <= a for a, b in zip(bands, bands[1:], strict=False)):
        ap.error(f"--depth-bands needs two or more increasing edges, got {bands}")

    import matplotlib

    matplotlib.use("Agg")
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib.pyplot as plt
    import numpy as np

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []

    class_lut: dict = {}
    if args.class_csv.strip():
        from bfs2.training.class_filter import load_object_class_lut

        class_lut = load_object_class_lut(args.class_csv, min_confidence=args.class_min_confidence)
        if not class_lut:
            ap.error(f"--class-csv {args.class_csv!r} yielded no usable labels")
        print(f"  class labels: {len(class_lut)} objects", flush=True)

    for spec in args.arm:
        arm, project = parse_arm(spec)
        stems = sorted(p.name for p in (Path(project) / _GT_DIR).iterdir() if p.is_dir())
        if args.max_stacks > 0:
            stems = stems[: args.max_stacks]

        conds = list(_CONDITION_DIR)
        stats_rows: list[dict] = []
        # One trellis row per class when labels are available, so a depth effect
        # is never compared against a cell-cycle effect.
        if class_lut:
            if args.classes.strip():
                class_rows = [c.strip().lower() for c in args.classes.split(",") if c.strip()]
            else:
                class_rows = [c for c, _ in collections.Counter(class_lut.values()).most_common(args.max_classes)]
        else:
            class_rows = [""]
        fig, axes = plt.subplots(
            2 * len(class_rows),
            len(conds),
            figsize=(5.2 * len(conds), 8.4 * len(class_rows)),
            squeeze=False,
            gridspec_kw={"height_ratios": [2.0, 1.25] * len(class_rows)},
        )
        colours = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, len(bands) - 1))

        for ci, cond in enumerate(conds):
            jobs = [
                (
                    project, cond, s, args.voxel_z_um, bands,
                    args.mask_suffix, args.image_suffix, args.stride, args.signal_percentile,
                )
                for s in stems
            ]
            per_stack = []
            with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as ex:
                per_stack.extend(ex.map(_job, jobs))
            measured = [(stem, sl) for stem, sl in zip(stems, per_stack, strict=True) if sl]

            for row, cls in enumerate(class_rows):
                if cls:
                    subset = [filter_by_class(sl, stem, class_lut, cls) for stem, sl in measured]
                    subset = [sl for sl in subset if sl]
                else:
                    subset = [sl for _stem, sl in measured]
                pooled, refs = normalise_by_bottom_slab(subset)
                if not pooled or not refs:
                    continue
                ref_counts = statistics.median(refs)
                _draw_panel(
                    axes[2 * row][ci], axes[2 * row + 1][ci], pooled, ref_counts, bands, colours,
                    args, cond, cls, ci, arm, stats_rows, csv_rows, np, plt,
                )
        fig.suptitle(
            f"Per-object signal by depth slab — {arm} laser power\n"
            f"each object summarised by P{args.signal_percentile:g} of its in-mask voxels; "
            f"slab width {bands[1] - bands[0]:g} um = one attenuation half-depth"
        )
        fig.tight_layout()
        out = out_dir / f"intensity_histograms_{arm}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}", flush=True)

        if stats_rows:
            sp = out_dir / f"intensity_stats_{arm}.csv"
            with sp.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(stats_rows[0]))
                w.writeheader()
                w.writerows(stats_rows)
            print(f"wrote {sp}", flush=True)

    if csv_rows:
        csv_path = out_dir / "intensity_histograms.csv"
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
