#!/usr/bin/env python3
"""Fit a label-free learning curve: held-out accuracy vs number of training stacks.

Reads each data-scaling run's seg-eval outputs (``accuracy_vs_iou.csv`` for global AP@0.5 and,
when a classifier tagged the eval objects, ``recall_vs_iou_by_class.csv`` for per-phenotype
recall@0.5), groups runs by their training-stack count N, and fits a saturating power-law
learning curve ``metric(N) = A - B * N**(-alpha)`` per metric. Reports, per metric:

  * the fitted asymptote A (best achievable with this pipeline),
  * N* = the smallest N reaching ``target_frac`` (default 0.95) of A -- the answer to "how many
    stacks to plateau", and
  * the per-N mean and spread across replicate subsets.

Run directories are named ``N<count>_r<replicate>`` under ``<out>/training/`` (the harness in
``run_data_scaling.sh`` writes them). The curve fit degrades gracefully: with < 3 distinct N it
reports the raw per-N means and skips the fit (a fit needs 3 points for 3 parameters).

Usage:
    python fit_learning_curve.py <out_root> [target_frac] [--metric=ap|mitotic]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

_RUN_RE = re.compile(r"^N(?P<n>\d+)_r(?P<r>\d+)$")


def ap_at_0_5(model_dir: Path) -> float:
    """Global held-out AP@0.5 from accuracy_vs_iou.csv, or NaN."""
    f = model_dir / "accuracy_vs_iou.csv"
    if not f.exists():
        return float("nan")
    df = pd.read_csv(f)
    m = df[df["iou_threshold"] == 0.5]
    return float(m["average_precision"].iloc[0]) if len(m) else float("nan")


def class_recall_at_0_5(model_dir: Path, gt_class: str) -> float:
    """Held-out recall@0.5 for one phenotype class from recall_vs_iou_by_class.csv, or NaN."""
    f = model_dir / "recall_vs_iou_by_class.csv"
    if not f.exists():
        return float("nan")
    df = pd.read_csv(f)
    m = df[(df["gt_class"] == gt_class) & (df["iou_threshold"] == 0.5)]
    return float(m["recall"].iloc[0]) if len(m) else float("nan")


def collect_points(out_root: Path, metric: str) -> pd.DataFrame:
    """Gather (N, replicate, value) rows for ``metric`` from every N<n>_r<r> run dir.

    ``metric`` is ``"ap"`` (global AP@0.5) or a phenotype class name (e.g. ``"mitotic"``,
    ``"interphase"``) read from the per-class recall CSV. Missing metrics yield NaN rows so a
    run that lacks a classifier CSV simply drops out of a per-class fit.
    """
    training = Path(out_root) / "training"
    rows = []
    for d in sorted(p for p in training.glob("N*_r*") if p.is_dir()):
        mm = _RUN_RE.match(d.name)
        if not mm:
            continue
        value = ap_at_0_5(d) if metric == "ap" else class_recall_at_0_5(d, metric)
        rows.append({"N": int(mm["n"]), "replicate": int(mm["r"]), "value": value})
    return pd.DataFrame(rows, columns=["N", "replicate", "value"])


def per_n_summary(points: pd.DataFrame) -> pd.DataFrame:
    """Mean / std / count of the metric per N (across replicate subsets), sorted by N."""
    valid = points.dropna(subset=["value"])
    if valid.empty:
        return pd.DataFrame(columns=["N", "mean", "std", "n_replicates"])
    g = valid.groupby("N")["value"]
    return (
        pd.DataFrame({"mean": g.mean(), "std": g.std().fillna(0.0), "n_replicates": g.count()})
        .reset_index()
        .sort_values("N")
        .reset_index(drop=True)
    )


def fit_power_law(n: list[float], y: list[float]) -> dict | None:
    """Fit ``y = A - B * N**(-alpha)`` (saturating power law). None if scipy/points insufficient.

    Returns ``{"A", "B", "alpha"}``. Needs >= 3 distinct N (3 free parameters). A is the
    asymptotic ceiling as N -> infinity; alpha > 0 controls how fast it saturates.
    """
    if len(set(n)) < 3:
        return None
    try:
        import numpy as np
        from scipy.optimize import curve_fit
    except Exception:
        return None

    na, ya = np.asarray(n, dtype=float), np.asarray(y, dtype=float)

    def model(nn, a, b, alpha):
        return a - b * np.power(nn, -alpha)

    # A near the best observed, B/alpha positive; bound A to [~max(y), 1] so the ceiling is sane.
    # Keep the A interval non-degenerate even at a perfect score (max==1): curve_fit rejects
    # equal lo/hi bounds, so nudge the lower bound just below the max.
    y_max = float(ya.max())
    a_lo = min(y_max * 0.999, y_max - 1e-6)
    p0 = [min(1.0, y_max + 0.05), 0.3, 0.5]
    bounds = ([a_lo, 0.0, 0.05], [1.0, 5.0, 3.0])
    try:
        popt, _ = curve_fit(model, na, ya, p0=p0, bounds=bounds, maxfev=20000)
    except Exception:
        return None
    return {"A": float(popt[0]), "B": float(popt[1]), "alpha": float(popt[2])}


def stacks_to_plateau(fit: dict, summary: pd.DataFrame, target_frac: float) -> float:
    """Smallest N reaching ``target_frac * A``. Solved from the fit; falls back to the observed Ns.

    From ``A - B*N**(-alpha) >= f*A``  ->  ``N >= (B / (A*(1-f)))**(1/alpha)``.
    """
    import math

    A, B, alpha = fit["A"], fit["B"], fit["alpha"]
    if not (0.0 < target_frac < 1.0) or A <= 0 or alpha <= 0:
        return float("nan")
    smallest_observed = int(summary["N"].min()) if not summary.empty else 1
    # B == 0 means the fit is already flat at the asymptote for all N, so the plateau is reached at
    # the smallest N we actually trained -- not N*=0, which would misreport "no data needed".
    if B <= 0:
        return float(smallest_observed)
    target = target_frac * A
    n_star = (B / (A * (1.0 - target_frac))) ** (1.0 / alpha)
    # At least the smallest N trained; report the observed plateau N if the fit undershoots data.
    n_ceil = max(smallest_observed, math.ceil(n_star))
    reached = summary[summary["mean"] >= target]
    observed = int(reached["N"].min()) if not reached.empty else None
    return float(observed) if observed is not None and observed < n_ceil else float(n_ceil)


def analyze(out_root: Path, metric: str, target_frac: float) -> dict:
    """Full pipeline for one metric: points -> per-N summary -> fit -> N*. Returns a report dict."""
    points = collect_points(out_root, metric)
    summary = per_n_summary(points)
    report = {"metric": metric, "summary": summary, "fit": None, "n_star": float("nan"), "target_frac": target_frac}
    if summary.empty:
        return report
    fit = fit_power_law(list(summary["N"]), list(summary["mean"]))
    report["fit"] = fit
    if fit is not None:
        report["n_star"] = stacks_to_plateau(fit, summary, target_frac)
    return report


def _print_report(report: dict) -> None:
    metric, summary, fit = report["metric"], report["summary"], report["fit"]
    print(f"\n===== learning curve: {metric} (held-out) =====")
    if summary.empty:
        print("  no valid runs for this metric (missing seg-eval CSVs).")
        return
    print(summary.to_string(index=False))
    if fit is None:
        print("  (fit skipped: need >= 3 distinct N and scipy; showing per-N means only)")
        return
    print(f"  fit: {metric}(N) = {fit['A']:.4f} - {fit['B']:.4f}*N^(-{fit['alpha']:.3f})  (asymptote A={fit['A']:.4f})")
    print(f"  N* to reach {report['target_frac']:.0%} of asymptote: {report['n_star']:.0f} stack(s)")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    out_root = Path(args[0])
    target_frac = float(args[1]) if len(args) > 1 else 0.95
    if not (0.0 < target_frac < 1.0):
        print(f"target_frac must be in (0, 1), got {target_frac}", file=sys.stderr)
        return 2
    which = next((f.split("=", 1)[1] for f in flags if f.startswith("--metric=")), "ap,mitotic,interphase")
    metrics = ["ap"] if which == "ap" else [m.strip() for m in which.split(",") if m.strip()]

    for metric in metrics:
        _print_report(analyze(out_root, metric, target_frac))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
