#!/usr/bin/env python
"""Combine per-(condition, model) eval outputs into the manuscript figures.

``eval_models.py`` writes one directory per (condition, model) holding
``eval_metrics.csv`` (AP vs IoU threshold), ``accuracy_vs_zcentroid.csv`` and
``accuracy_vs_intrinsic_cnr.csv``. Those single-curve plots answer "how did this
model do here"; the figures a reader needs put raw beside fully preprocessed on
ONE axis, so the gap between them is the thing being measured.

Two sets are produced:

*Per laser power* -- raw vs preprocessed, all models, one power per figure.
Line style encodes the condition, colour the model.

*All conditions combined* -- high and low laser power AND both preprocessing
states on a single axis (four curves per model). This is the one that shows
preprocessing recovering what an 8x power reduction costs, which is invisible
when the powers live in separate figures.

Usage::

    python scripts/plot_eval_comparison.py \\
        --arms "high=/path/CAAX_eval_25stacks_high,low=/path/CAAX_eval_25stacks_low" \\
        --out-dir /path/figures
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Condition -> line style, shared by every figure so a reader learns it once.
_STYLE = {"preprocessed": "-", "raw": "--"}
# Power -> marker, only used by the fully combined figures.
_MARKER = {"high": "o", "low": "^"}
_CURVES = {
    "accuracy_vs_zcentroid": ("z-centroid", "accuracy"),
    "accuracy_vs_intrinsic_cnr": ("intrinsic CNR (raw image)", "accuracy"),
}


def read_ap(path: Path) -> tuple[list[float], list[float]]:
    """IoU thresholds and AP from an ``eval_metrics.csv``."""
    xs: list[float] = []
    ys: list[float] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("mode", "volume") != "volume":
                continue
            xs.append(float(row["iou_threshold"]))
            ys.append(float(row["average_precision"]))
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    return [xs[i] for i in order], [ys[i] for i in order]


def read_binned(path: Path, ycol: str) -> tuple[list[float], list[float], list[int]]:
    """Bin centres, ``ycol`` and the per-bin object count from an accuracy_vs_* CSV."""
    xs: list[float] = []
    ys: list[float] = []
    ns: list[int] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            # TypeError too: csv leaves missing columns as None on a truncated
            # row, and float(None) raises TypeError rather than ValueError.
            try:
                y = float(row[ycol])
                x = float(row["bin_center"])
                n = int(float(row.get("n", 0) or 0))
            except (KeyError, TypeError, ValueError):
                continue
            xs.append(x)
            ys.append(y)
            ns.append(n)
    return xs, ys, ns


def zcentroid_unit(model_dir: Path) -> str:
    """Whether this combination's z bins are micrometres or slice indices.

    ``per_object_eval`` leaves ``z_centroid_um`` empty when the project's voxel
    size could not be read, and the binning then falls back to slice index. The
    axis must say which it is: labelling slice numbers as micrometres put points
    beyond 200 um on a 305-slice (152.5 um) stack.
    """
    csv_path = model_dir / "volumetric_object_eval.csv"
    if not csv_path.exists():
        return "slices"
    with csv_path.open(newline="") as fh:
        # Scan until a row actually carries the value: an object whose z_centroid_um
        # is blank says nothing about the file, and reading only the first row
        # labelled a whole micrometre axis as slices.
        for row in csv.DictReader(fh):
            if row.get("z_centroid_um"):
                return "um"
    return "slices"


def discover(arm_root: Path) -> dict[tuple[str, str], Path]:
    """Map (condition, model) -> directory for one evaluation arm."""
    found: dict[tuple[str, str], Path] = {}
    for cond_dir in sorted(p for p in arm_root.iterdir() if p.is_dir()):
        for model_dir in sorted(p for p in cond_dir.iterdir() if p.is_dir() and p.name.startswith("model_")):
            found[(cond_dir.name, model_dir.name.replace("model_", ""))] = model_dir
    return found


def _iou_axis(ax) -> None:
    """Fix the AP x axis to the full IoU-threshold range, 0.5 to 1.0.

    Autoscaling stopped wherever the evaluated thresholds happened to end (0.95),
    so panels from different runs started and ended at different places and could
    not be laid beside each other or beside the nuclei figures.
    """
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5 + i * 0.05 for i in range(11)])
    ax.tick_params(axis="x", labelsize=8)


def _score_axis(ax) -> None:
    """Full 0-1 score range with 0.1 gridlines, on every figure.

    Autoscaling zoomed some panels to 0.8-1.0, which exaggerates small
    differences and makes curves from different figures impossible to compare by
    eye. A fixed range is the honest presentation.
    """
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([i / 10 for i in range(11)])
    ax.grid(alpha=0.3, which="both")


def _ordered_legend(ax, ncol: int = 2) -> None:
    """Legend grouped so each model's raw entry sits level with its preprocessed one.

    Entries are emitted preprocessed-first then raw, in the same model order.
    Matplotlib fills legend columns top-to-bottom, so with ncol=2 that puts
    preprocessed in the left column and raw in the right, aligned row by row.

    ``handlelength`` is widened because the default sample is too short to show a
    dash pattern -- a dashed raw curve drew a legend key that read as solid.
    """
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    order = sorted(
        range(len(labels)),
        key=lambda i: (0 if "raw" not in labels[i] else 1, labels[i].replace(" raw", "").replace(" preprocessed", "")),
    )
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        fontsize=6,
        ncol=ncol,
        handlelength=3.2,
        columnspacing=1.2,
    )


def _colours(models: list[str]) -> dict[str, str]:
    import matplotlib.pyplot as plt

    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {m: cycle[i % len(cycle)] for i, m in enumerate(sorted(models))}


def plot_ap_per_power(arms: dict[str, dict], out_dir: Path) -> list[Path]:
    """AP vs IoU threshold, raw vs preprocessed, one figure per laser power."""
    import matplotlib.pyplot as plt

    written = []
    for power, combos in arms.items():
        models = sorted({m for _, m in combos})
        colour = _colours(models)
        fig, ax = plt.subplots(figsize=(7, 5))
        for (cond, model), d in sorted(combos.items()):
            csv_path = d / "eval_metrics.csv"
            if not csv_path.exists():
                continue
            xs, ys = read_ap(csv_path)
            ax.plot(
                xs,
                ys,
                color=colour[model],
                linestyle=_STYLE.get(cond, "-"),
                label=f"{model} ({cond})",
                marker="o",
                ms=3,
            )
        ax.set_xlabel("IoU matching threshold")
        ax.set_ylabel("average precision")
        _iou_axis(ax)
        ax.set_title(f"AP vs IoU threshold - {power} laser power\nsolid = fully preprocessed, dashed = raw")
        _score_axis(ax)
        _ordered_legend(ax)
        fig.tight_layout()
        out = out_dir / f"ap_vs_iou_raw_vs_preprocessed_{power}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        written.append(out)
    return written


def plot_ap_all_conditions(arms: dict[str, dict], out_dir: Path) -> Path | None:
    """AP vs IoU with every power AND condition on one axis."""
    import matplotlib.pyplot as plt

    models = sorted({m for combos in arms.values() for _, m in combos})
    if not models:
        return None
    colour = _colours(models)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    rows = []
    for power, combos in sorted(arms.items()):
        for (cond, model), d in sorted(combos.items()):
            csv_path = d / "eval_metrics.csv"
            if not csv_path.exists():
                continue
            xs, ys = read_ap(csv_path)
            ax.plot(
                xs,
                ys,
                color=colour[model],
                linestyle=_STYLE.get(cond, "-"),
                marker=_MARKER.get(power, "o"),
                ms=4,
                label=f"{model} {power}/{cond}",
            )
            rows.extend(
                {"power": power, "condition": cond, "model": model, "x": x, "y": y} for x, y in zip(xs, ys, strict=True)
            )
    ax.set_xlabel("IoU matching threshold")
    ax.set_ylabel("average precision")
    _iou_axis(ax)
    ax.set_title(
        "AP vs IoU threshold - all conditions\n"
        "solid = preprocessed, dashed = raw; circle = high power, triangle = low power"
    )
    _score_axis(ax)
    _ordered_legend(ax)
    fig.tight_layout()
    out = out_dir / "ap_vs_iou_all_conditions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _write_rows(rows, out.with_suffix(".csv"), ["power", "condition", "model", "x", "y"])
    return out


def plot_binned(
    arms: dict[str, dict], out_dir: Path, combined: bool, reference: str = "raw", min_bin_n: int = 30
) -> list[Path]:
    """Accuracy and mean IoU against depth and intrinsic CNR."""
    import matplotlib.pyplot as plt

    written = []
    for stem, (xlabel, _) in _CURVES.items():
        for ycol in ("accuracy", "mean_iou"):
            targets = [("all_conditions", arms)] if combined else [(p, {p: c}) for p, c in sorted(arms.items())]
            for tag, subset in targets:
                models = sorted({m for combos in subset.values() for _, m in combos})
                if not models:
                    continue
                colour = _colours(models)
                fig, ax = plt.subplots(figsize=(8, 5))
                rows = []
                any_curve = False
                bin_totals: dict[float, int] = {}
                for power, combos in sorted(subset.items()):
                    for (cond, model), d in sorted(combos.items()):
                        path = d / f"{stem}.csv"
                        if not path.exists() and stem == "accuracy_vs_intrinsic_cnr" and cond == reference:
                            # For the reference condition intrinsic CNR is measured
                            # on its OWN image, so it equals the per-condition cnr
                            # and eval_models does not write a separate file.
                            # Without this the raw curves vanish from every
                            # intrinsic-CNR figure, leaving only preprocessed.
                            path = d / "accuracy_vs_cnr.csv"
                        if not path.exists():
                            continue
                        xs, ys, ns = read_binned(path, ycol)
                        if not xs:
                            continue
                        any_curve = True
                        # Summed n across the curves on this axis, drawn as faint
                        # background bars -- the same convention as the per-model
                        # plots. Without it a 30-object bin reads as confidently
                        # as a 1200-object one.
                        for x, count in zip(xs, ns, strict=True):
                            bin_totals[x] = bin_totals.get(x, 0) + count
                        ax.plot(
                            xs,
                            ys,
                            color=colour[model],
                            linestyle=_STYLE.get(cond, "-"),
                            # Always mark the datapoints: without them a bin that
                            # survived min_n is indistinguishable from interpolation
                            # across a gap, which is exactly what a sparse tail is.
                            marker=_MARKER.get(power, "o"),
                            ms=3,
                            label=f"{model} {power}/{cond}" if combined else f"{model} ({cond})",
                        )
                        rows.extend(
                            {"power": power, "condition": cond, "model": model, "x": x, "y": y}
                            for x, y in zip(xs, ys, strict=True)
                        )
                if not any_curve:
                    plt.close(fig)
                    continue
                if bin_totals:
                    bx = sorted(bin_totals)
                    ax2 = ax.twinx()
                    width = ((bx[-1] - bx[0]) / max(1, len(bx)) * 0.85) if len(bx) > 1 else 1.0
                    ax2.bar(bx, [bin_totals[x] for x in bx], width=width or 1.0, color="0.88", zorder=0)
                    ax2.set_ylabel("n (objects per bin, all curves)", fontsize=8, color="0.55")
                    ax2.tick_params(labelsize=7, colors="0.55")
                    ax2.set_zorder(0)
                    ax.set_zorder(1)
                    ax.patch.set_visible(False)
                if stem == "accuracy_vs_zcentroid":
                    # Read the unit from the data rather than assuming: the bins
                    # silently fall back to slice index when the voxel size could
                    # not be resolved, and labelling those as micrometres put
                    # points past 200 um on a 152.5 um stack.
                    units = {zcentroid_unit(d) for combos in subset.values() for d in combos.values()}
                    unit = units.pop() if len(units) == 1 else "mixed units"
                    ax.set_xlabel(f"{xlabel} ({unit})")
                else:
                    ax.set_xlabel(xlabel)
                # Truncate at the last well-populated bin. The CNR tail holds a
                # handful of objects per bin and the curves wander there, which
                # reads as structure rather than as the sampling noise it is.
                if stem.endswith("_cnr") and bin_totals:
                    populated = [x for x, n in sorted(bin_totals.items()) if n >= max(1, min_bin_n)]
                    if populated:
                        ax.set_xlim(left=0, right=populated[-1] + 0.5)
                ax.set_ylabel(ycol.replace("_", " "))
                ax.set_title(f"{ycol.replace('_', ' ')} vs {xlabel} - {tag}\nsolid = preprocessed, dashed = raw")
                _score_axis(ax)
                _ordered_legend(ax)
                fig.tight_layout()
                out = out_dir / f"{stem.replace('accuracy_vs_', '')}_{ycol}_{tag}.png"
                fig.savefig(out, dpi=150)
                plt.close(fig)
                _write_rows(rows, out.with_suffix(".csv"), ["power", "condition", "model", "x", "y"])
                written.append(out)
    return written


def _write_rows(rows: list[dict], path: Path, fields: list[str]) -> None:
    """Every figure ships the numbers behind it, for the manuscript record."""
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_objects(model_dir: Path, cnr_col: str = "intrinsic_cnr"):
    """Per-object (CNR, depth, matched, IoU) rows for one combination.

    The binned accuracy_vs_* CSVs are already collapsed over depth, so a
    depth-matched comparison has to start from the objects themselves.

    ``cnr_col`` selects which CNR the objects are binned on. ``local_cnr``
    measures each object against the background of the planes it occupies rather
    than the whole volume; pooled over 25 stacks it reduces the depth swing from
    7.7x to 6.1x, so it removes part of the haze-driven bias but not the real
    attenuation underneath it.
    """
    rows = []
    csv_path = model_dir / "volumetric_object_eval.csv"
    if not csv_path.exists():
        return rows
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                cnr = float(r[cnr_col])
                z = float(r["z_centroid_um"])
                iou = float(r["best_iou"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((cnr, z, iou, r.get("matched") == "True"))
    return rows


def cnr_curve(rows, ycol: str, bin_width: float, min_n: int):
    """Accuracy or mean IoU per fixed-width CNR bin, dropping sparse bins."""
    import collections
    import math

    buckets = collections.defaultdict(list)
    for cnr, _z, iou, matched in rows:
        # floor, not int(): int() truncates toward zero, so a negative CNR (a
        # an object dimmer than its local background) would land one bin too high.
        buckets[math.floor(cnr / bin_width)].append(matched if ycol == "accuracy" else iou)
    xs, ys, ns = [], [], []
    for b in sorted(buckets):
        v = buckets[b]
        if len(v) < min_n:
            continue
        xs.append(b * bin_width + bin_width / 2)
        ys.append(sum(v) / len(v))
        ns.append(len(v))
    return xs, ys, ns


def plot_cnr_depth_matched(
    arms: dict[str, dict], out_dir: Path, bands: list[float], bin_width: float, min_n: int,
    cnr_col: str = "intrinsic_cnr",
) -> list[Path]:
    """Accuracy/IoU vs intrinsic CNR, one panel per DEPTH BAND.

    Comparing laser powers at matched CNR is confounded: 8x more light means a
    cell must be about twice as deep to fall to the same CNR, so at every x
    position the high-power curve is drawn from a much deeper population than the
    low-power one, and depth costs scattering and PSF blur on top of CNR. That
    made low power look more accurate than high, which is not physical.

    Holding depth fixed within a panel removes the confound: inside a band the
    two powers are compared on cells at comparable depth.
    """
    import matplotlib.pyplot as plt

    written = []
    for ycol, ylabel in (("accuracy", "accuracy"), ("mean_iou", "mean IoU")):
        models = sorted({m for combos in arms.values() for _, m in combos})
        if not models:
            continue
        colour = _colours(models)
        fig, axes = plt.subplots(1, len(bands) - 1, figsize=(4.2 * (len(bands) - 1), 4.6), squeeze=False)
        any_curve = False
        rows_out = []
        for i in range(len(bands) - 1):
            lo, hi = bands[i], bands[i + 1]
            ax = axes[0][i]
            for power, combos in sorted(arms.items()):
                for (cond, model), d in sorted(combos.items()):
                    band_rows = [r for r in read_objects(d, cnr_col) if lo <= r[1] < hi]
                    xs, ys, ns = cnr_curve(band_rows, ycol, bin_width, min_n)
                    if not xs:
                        continue
                    any_curve = True
                    ax.plot(
                        xs, ys, color=colour[model], linestyle=_STYLE.get(cond, "-"),
                        marker=_MARKER.get(power, "o"), ms=3,
                        label=f"{model} {power}/{cond}" if len(arms) > 1 else f"{model} ({cond})",
                    )
                    rows_out += [
                        {"depth_band_um": f"{lo:g}-{hi:g}", "power": power, "condition": cond,
                         "model": model, "bin_center": x, ycol: y, "n": n}
                        for x, y, n in zip(xs, ys, ns, strict=True)
                    ]
            ax.set_title(f"{lo:g}-{hi:g} um deep", fontsize=10)
            ax.set_xlabel(
                "local CNR (planes of the object)" if cnr_col == "local_cnr" else "intrinsic CNR (raw image)"
            )
            if i == 0:
                ax.set_ylabel(ylabel)
            _score_axis(ax)
        if not any_curve:
            plt.close(fig)
            continue
        # The last band can be empty (nothing that deep survived min_n), and an
        # empty panel carries no handles -- the figure would lose its legend.
        with_handles = [ax for ax in axes[0] if ax.get_legend_handles_labels()[0]]
        _ordered_legend(with_handles[-1] if with_handles else axes[0][-1], ncol=1)
        cnr_name = "local CNR" if cnr_col == "local_cnr" else "intrinsic CNR"
        fig.suptitle(
            f"{ylabel} vs {cnr_name}, DEPTH-MATCHED\n"
            "solid = preprocessed, dashed = raw; each panel holds depth fixed"
        )
        fig.tight_layout()
        stem_name = "local_cnr" if cnr_col == "local_cnr" else "intrinsic_cnr"
        out = out_dir / f"{stem_name}_{ycol}_depth_matched.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        with out.with_suffix(".csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
        written.append(out)
    return written


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help='"high=/path/to/high_eval,low=/path/to/low_eval"')
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--intrinsic-reference",
        default="raw",
        help="condition whose own CNR defines intrinsic CNR; its accuracy_vs_cnr is "
        "used for the intrinsic-CNR figures, since eval_models writes no separate file for it",
    )
    ap.add_argument(
        "--depth-bands",
        default="0,30,60,90,130",
        help="depth band edges in um for the depth-matched CNR figures; comparing "
        "laser powers at matched CNR is confounded because 8x more light means a cell "
        "must be ~2x deeper to reach the same CNR",
    )
    ap.add_argument("--cnr-bin-width", type=float, default=0.5)
    ap.add_argument("--min-bin-n", type=int, default=30, help="drop CNR bins with fewer objects than this")
    ap.add_argument(
        "--cnr-column",
        default="intrinsic_cnr",
        choices=["intrinsic_cnr", "local_cnr", "cnr"],
        help="which CNR the depth-matched panels bin on; local_cnr measures each object against the "
        "background of the planes it occupies rather than the whole volume",
    )
    args = ap.parse_args(argv)

    if args.cnr_bin_width <= 0:
        ap.error(f"--cnr-bin-width must be > 0, got {args.cnr_bin_width}")
    try:
        depth_bands = [float(b) for b in args.depth_bands.split(",") if b.strip()]
    except ValueError:
        ap.error(f"--depth-bands must be comma-separated numbers, got {args.depth_bands!r}")
    if len(depth_bands) < 2 or any(b <= a for a, b in zip(depth_bands, depth_bands[1:], strict=False)):
        ap.error(f"--depth-bands needs at least two strictly increasing edges, got {depth_bands}")

    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib is required for these figures", file=sys.stderr)
        return 2

    arms: dict[str, dict] = {}
    for spec in args.arms.split(","):
        label, _, root = spec.partition("=")
        root_path = Path(root)
        if not root_path.is_dir():
            print(f"arm {label!r}: {root} is not a directory", file=sys.stderr)
            return 2
        combos = discover(root_path)
        if not combos:
            print(f"arm {label!r}: no model directories under {root}", file=sys.stderr)
            return 2
        arms[label] = combos
        done = sum(1 for d in combos.values() if (d / "eval_metrics.csv").exists())
        print(f"arm {label}: {done}/{len(combos)} combinations have metrics", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = plot_ap_per_power(arms, out_dir)
    combined_ap = plot_ap_all_conditions(arms, out_dir)
    if combined_ap:
        written.append(combined_ap)
    written += plot_binned(arms, out_dir, combined=False, reference=args.intrinsic_reference, min_bin_n=args.min_bin_n)
    written += plot_binned(arms, out_dir, combined=True, reference=args.intrinsic_reference, min_bin_n=args.min_bin_n)
    written += plot_cnr_depth_matched(
        arms,
        out_dir,
        bands=depth_bands,
        bin_width=args.cnr_bin_width,
        min_n=args.min_bin_n,
        cnr_col=args.cnr_column,
    )

    for p in written:
        print(f"  wrote {p}")
    print(f"{len(written)} figure(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
