#!/usr/bin/env python
"""Object intensity versus radial position within an acinus, at matched depth.

The z-attenuation correction models signal loss as a function of depth alone.
That is geometrically incomplete for an acinar spheroid: illumination reaching a
cell depends on the tissue it has traversed, and a cell beneath the hollow lumen
is lit through the apical shell and then a void, while a cell at the rim of the
same optical section sits behind a long chord of cell layers. Depth cannot
distinguish the two.

This measures that directly. Objects are grouped into acini, each object is
given a radius normalised to its own acinus, and intensity is compared across
radius WITHIN a depth band -- so depth is held fixed and only the lateral
optical path varies. Plotting raw beside preprocessed shows whether the
correction removes the radial component; being a function of z, it cannot.

Usage::

    python scripts/plot_radial_attenuation.py \\
        --arm "high=/path/eval_high|/path/project_high" \\
        --out-dir /path/figures
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import statistics
import sys
from pathlib import Path

#: Default ladder. BR_only is the honest photometric baseline: the acquired black
#: reference removes the camera offset per pixel (measured background at the field
#: edge is exactly 0, against 102 counts in raw), so no pedestal has to be
#: estimated and the comparison does not depend on that estimate.
_CONDITION_DIR = {
    "raw": "preprocessed/Raw_Crop",
    "BR_only": "preprocessed/BROffsetCorrected_Crop",
    "BR_atten": "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop",
    "BR_atten_denoise": "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
_GT_DIR = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
# Distinct per stage: raw and BR_only sit on top of each other (the black
# reference removes an offset, it does not reshape the image), so they must not
# share a style or the agreement looks like a single curve.
_STYLE = {
    "raw": ":", "BR_only": "--", "BR_atten": "-.", "BR_atten_denoise": "-",
    "preprocessed": "-",
}
_MARKER = {"high": "o", "low": "^"}


def cluster_acini(ys, xs, link_px: float):
    """Group object centroids into acini by single linkage.

    Union-find rather than scipy: the only thing needed is "these centroids chain
    together within one cell diameter", the fields hold a couple of well-separated
    acini, and this keeps the figure scripts free of a clustering dependency.
    """
    n = len(ys)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    thr = link_px * link_px
    for i in range(n):
        for j in range(i + 1, n):
            if (ys[i] - ys[j]) ** 2 + (xs[i] - xs[j]) ** 2 <= thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def acinus_rows(gt, image, voxel_z_um: float, stack: str, link_px: float, min_cells: int):
    """Per-object radius (fraction of acinus extent), depth and background-corrected intensity."""
    import numpy as np

    labels = np.unique(gt[gt > 0])
    if labels.size < min_cells:
        return []
    n_lab = int(gt.max()) + 1
    flat = gt.ravel()
    sel = flat > 0
    lab_sel = flat[sel]
    idx = np.flatnonzero(sel)
    plane = int(np.prod(gt.shape[1:]))
    nx = gt.shape[2]

    counts = np.bincount(lab_sel, minlength=n_lab).astype(np.float64)
    safe = np.maximum(counts, 1)
    zc = np.bincount(lab_sel, weights=(idx // plane).astype(np.float64), minlength=n_lab) / safe
    yc = np.bincount(lab_sel, weights=((idx % plane) // nx).astype(np.float64), minlength=n_lab) / safe
    xc = np.bincount(lab_sel, weights=((idx % plane) % nx).astype(np.float64), minlength=n_lab) / safe

    # Pedestal from voxels belonging to no object, measured in THIS image.
    bg_pool = image.ravel()[::7][gt.ravel()[::7] == 0]
    bg = float(np.median(bg_pool)) if bg_pool.size else 0.0
    inten = (
        np.bincount(lab_sel, weights=np.clip(image.ravel()[sel].astype(np.float64) - bg, 0.0, None), minlength=n_lab)
        / safe
    )

    rows = []
    ly, lx = yc[labels], xc[labels]
    for gi, group in enumerate(cluster_acini(ly.tolist(), lx.tolist(), link_px)):
        if len(group) < min_cells:
            continue
        gl = labels[group]
        cy, cx = ly[group].mean(), lx[group].mean()
        rad = np.sqrt((ly[group] - cy) ** 2 + (lx[group] - cx) ** 2)
        rmax = float(rad.max())
        if rmax <= 0:
            continue
        for k, lab in enumerate(gl.tolist()):
            rows.append(
                {
                    "acinus": f"{stack}#{gi}",
                    "r_frac": float(rad[k]) / rmax,
                    "z_um": float(zc[lab]) * voxel_z_um,
                    "intensity": float(inten[lab]),
                }
            )
    return rows


def normalise_within_acinus(rows, bands, n_r_bins: int):
    """Express each object relative to the innermost radial bin of its OWN acinus and band.

    Acini differ in brightness and in how deep they sit, so absolute intensities
    cannot be pooled. Normalising within (acinus, depth band) removes both and
    leaves only the shape of the radial dependence, which is the comparison.
    """
    keyed = collections.defaultdict(list)
    for r in rows:
        b = next((i for i in range(len(bands) - 1) if bands[i] <= r["z_um"] < bands[i + 1]), None)
        if b is None:
            continue
        r["band"] = b
        keyed[(r["acinus"], b)].append(r)

    out = []
    for group in keyed.values():
        inner = [g["intensity"] for g in group if g["r_frac"] < 1.0 / n_r_bins]
        if not inner:
            continue
        ref = statistics.median(inner)
        if ref <= 0:
            continue
        for g in group:
            g["rel"] = g["intensity"] / ref
            out.append(g)
    return out


def radial_curve(rows, n_r_bins: int, min_n: int):
    """Median relative intensity per radial bin, sparse bins dropped."""
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[min(int(r["r_frac"] * n_r_bins), n_r_bins - 1)].append(r["rel"])
    xs, ys, ns = [], [], []
    for b in sorted(buckets):
        if len(buckets[b]) < min_n:
            continue
        xs.append((b + 0.5) / n_r_bins)
        ys.append(statistics.median(buckets[b]))
        ns.append(len(buckets[b]))
    return xs, ys, ns


def parse_arm(spec: str) -> tuple[str, str, str]:
    """Split ``label=EVAL_ROOT|PROJECT_ROOT``; "|" because a drive letter holds a colon."""
    label, _, roots = spec.partition("=")
    eval_root, _, project = roots.partition("|") if "|" in roots else roots.partition(":")
    for name, root in (("eval root", eval_root), ("project root", project)):
        if not root or not Path(root).is_dir():
            raise SystemExit(f"--arm {label!r}: {name} {root!r} is not a directory.")
    return label, eval_root, project


def _stack_job(job):
    """One stack, one condition -- runs in a thread-pool worker (TIFF decode releases the GIL)."""
    import numpy as np
    import tifffile

    project, cond, stem, voxel_z_um, mask_suffix, image_suffix, link_px, min_cells = job
    project = Path(project)
    gt_files = sorted(glob.glob(str(project / _GT_DIR / stem / f"*{mask_suffix}")))
    img_files = sorted(glob.glob(str(project / _CONDITION_DIR[cond] / stem / f"*{image_suffix}")))
    if not gt_files or not img_files:
        return []
    gt = tifffile.imread(gt_files[0])
    image = np.asarray(tifffile.imread(img_files[0]))
    if gt.shape != image.shape:
        return []
    return acinus_rows(gt, image, voxel_z_um, stem, link_px, min_cells)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help='"label=EVAL_ROOT|PROJECT_ROOT"')
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-stacks", type=int, default=0)
    ap.add_argument("--voxel-z-um", type=float, default=0.5)
    ap.add_argument("--mask-suffix", default="_C0_T0001_cp_masks.tif")
    ap.add_argument("--image-suffix", default="_C0_T0001.tif")
    ap.add_argument("--depth-bands", default="20,50,80,110")
    ap.add_argument("--r-bins", type=int, default=5)
    ap.add_argument("--min-bin-n", type=int, default=30)
    ap.add_argument("--link-px", type=float, default=120.0, help="centroids within this distance chain into one acinus")
    ap.add_argument("--min-cells", type=int, default=60, help="smallest acinus kept")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument(
        "--conditions",
        default="",
        help='"label=SUBDIR,label=SUBDIR" relative to the project root; empty uses the default ladder '
        "(raw, BR_only, BR_atten, BR_atten_denoise)",
    )
    args = ap.parse_args(argv)

    if args.conditions.strip():
        _CONDITION_DIR.clear()
        for entry in args.conditions.split(","):
            label, _, sub = entry.partition("=")
            if not label.strip() or not sub.strip():
                ap.error(f"--conditions entry {entry!r} must be label=SUBDIR")
            _CONDITION_DIR[label.strip()] = sub.strip()

    bands = [float(b) for b in args.depth_bands.split(",") if b.strip()]
    if len(bands) < 2 or any(b <= a for a, b in zip(bands, bands[1:], strict=False)):
        ap.error(f"--depth-bands needs two or more increasing edges, got {bands}")

    import matplotlib

    matplotlib.use("Agg")
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib.pyplot as plt

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data: dict[tuple[str, str], list] = {}
    for spec in args.arm:
        label, _eval_root, project = parse_arm(spec)
        stems = sorted(p.name for p in (Path(project) / _GT_DIR).iterdir() if p.is_dir())
        if args.max_stacks > 0:
            stems = stems[: args.max_stacks]
        for cond in _CONDITION_DIR:
            jobs = [
                (project, cond, s, args.voxel_z_um, args.mask_suffix, args.image_suffix, args.link_px, args.min_cells)
                for s in stems
            ]
            rows: list = []
            with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as ex:
                for out in ex.map(_stack_job, jobs):
                    rows.extend(out)
            rows = normalise_within_acinus(rows, bands, args.r_bins)
            if rows:
                data[(label, cond)] = rows
                acini = len({r["acinus"] for r in rows})
                print(f"  {label}/{cond}: {len(rows)} objects in {acini} acini", flush=True)

    if not data:
        print("no data collected", flush=True)
        return 2

    n_panels = len(bands) - 1
    fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 4.6), squeeze=False)
    csv_rows = []
    for b in range(n_panels):
        ax = axes[0][b]
        for (arm, cond), rows in sorted(data.items()):
            xs, ys, ns = radial_curve([r for r in rows if r["band"] == b], args.r_bins, args.min_bin_n)
            if not xs:
                continue
            ax.plot(
                xs,
                ys,
                color=f"C{sorted({a for a, _ in data}).index(arm)}",
                linestyle=_STYLE.get(cond, "-"),
                marker=_MARKER.get(arm, "o"),
                ms=4,
                label=f"{arm} / {cond}",
            )
            csv_rows += [
                {
                    "depth_band_um": f"{bands[b]:g}-{bands[b + 1]:g}",
                    "arm": arm,
                    "condition": cond,
                    "r_frac": x,
                    "rel_intensity": y,
                    "n": n,
                }
                for x, y, n in zip(xs, ys, ns, strict=True)
            ]
        ax.axhline(1.0, color="0.6", lw=1, ls=":", zorder=0)
        ax.set_title(f"{bands[b]:g}-{bands[b + 1]:g} um deep", fontsize=10)
        ax.set_xlabel("radial position in acinus\n(0 = lumen axis, 1 = rim)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.6)  # headroom: a stage that amplifies can exceed the inner reference
        ax.grid(alpha=0.3)
        if b == 0:
            ax.set_ylabel("intensity / innermost cells of same acinus")
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        h, ll = ax.get_legend_handles_labels()
        for hh, lab in zip(h, ll, strict=True):
            if lab not in labels:
                handles.append(hh)
                labels.append(lab)
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    # Below the panels: with a four-stage ladder on two arms an inset legend
    # covers the curves it describes.
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="lower center", ncol=min(4, len(labels)), fontsize=8, frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Object intensity vs radial position within an acinus, at matched depth\n"
        "preprocessing stages applied cumulatively; depth is held fixed within each panel"
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    out = out_dir / "radial_attenuation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    # Only when something survived the min-bin-n gate: with a sparse dataset every
    # bin can be dropped, and csv_rows[0] would then raise after the figure was
    # already written.
    if csv_rows:
        with out.with_suffix(".csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    else:
        print("  no radial bin met --min-bin-n; wrote the figure without a CSV", flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
